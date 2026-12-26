import { EventEmitter } from "node:events";
import { readFileSync } from "node:fs";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import ts from "typescript";
import {
  spawn,
  type ChildProcessWithoutNullStreams
} from "node:child_process";
import { describe, expect, it, vi } from "vitest";
import {
  BackgroundRequestDeferredError,
  ENGINE_REQUEST_NO_DEADLINE,
  EngineRequestError,
  EngineSupervisor,
  nativeOperationDeadlineMs,
  type ConnectedMiniLiveVisualOwner,
  type EngineActivityTransition,
  packagedEnginePath
} from "../src/main/engineSupervisor";
import { checkedIdleSpeechSteer, checkedIdleSpeechSteerAck } from "../src/main/idleSpeechHandoff";

const interruptSignal = process.platform === "win32" ? "SIGBREAK" : "SIGUSR1";

describe("native operation deadline policy", () => {
  it.each([
    "create", "load", "reload", "unload", "suspend_instance", "restore_snapshot", "update_config",
    "checkpoint", "snapshot", "export_ternary", "state", "export_state",
    "train", "ingest", "learn_action_result", "learn_tool_route_outcome", "learn_capability_pack", "teach_fact",
    "consolidate_chat_learning", "rebind_learning_source", "feedback", "fresh_attention", "admit_app_observation",
    "chat", "resume_chat", "resume_inherited_chat", "side_chat_turn", "side_chat_seal", "apply_connected_mini_side_context", "idle_cycle", "mcp_sample",
    "generate_modality", "generate_neural_speech", "continue_inherited_imagination", "observe_packet", "enqueue_live_observation",
    "evolution.propose", "evolution.evaluate", "evolution.promote", "evolution.reject", "evolution.rollback",
    "evolution_propose", "evolution_evaluate", "evolution_promote", "evolution_reject", "evolution_rollback",
    "connected_mini_nap", "connected_mini_factor", "connected_mini_evolution",
    "prepare_mini_factor_install", "install_mini_factor", "reconcile_mini_factor_install",
    "prepare_mini_connected_nap_install", "install_mini_connected_nap", "reconcile_mini_connected_nap",
    "prepare_mini_connected_factor_install", "install_mini_connected_factor", "reconcile_mini_connected_factor",
    "preview_overlay", "merge_overlay", "full_merge_assemble", "full_merge_verify", "full_merge_activate_ingestion",
    "stage_ultra_complete_rebind", "stage_mini_connected_pair_rebind",
    "weight_inspect", "weight_program", "weight_clear_context", "weight_unlearning_count_tokens", "weight_unlearning_sources",
    "weight_unlearning_prepare_sources", "weight_unlearning_apply", "weight_unlearning_begin",
    "query_substrate", "query_cortex", "query_whole_brain", "query_concept_id_view", "sparse_substrate_apply",
    "sparse_substrate_inspect", "sparse_substrate_export", "sparse_substrate_validate_bundle", "sparse_substrate_prepare", "sparse_substrate_prepare_rollback",
    "regional_execution_prepare", "regional_execution_activate", "regional_execution_deactivate",
    "decoder_execution_prepare", "decoder_execution_calibrate", "decoder_execution_apply",
    "cached_decoder_execution_prepare", "native_operation_auto_prepare"
  ])("does not impose a caller wall clock on legitimate native %s work", method => {
    expect(nativeOperationDeadlineMs(method, 120_000)).toBe(ENGINE_REQUEST_NO_DEADLINE);
    expect(nativeOperationDeadlineMs(method, 30 * 60_000)).toBe(ENGINE_REQUEST_NO_DEADLINE);
  });

  it.each(["health", "hardware_topology", "hardware_projection_profile", "instance_status", "cancel", "cancel_weight_inspection",
    "suspend_chat", "shutdown", "native_operation_auto_stop", "start_observation", "stop_observation", "authorize_inline_imagination",
    "connect_provider", "download_model", "slow-method"])("preserves the bounded control/probe/provider or unknown %s deadline", method => {
    expect(nativeOperationDeadlineMs(method, 17_000)).toBe(17_000);
    expect(nativeOperationDeadlineMs(method, ENGINE_REQUEST_NO_DEADLINE)).toBe(ENGINE_REQUEST_NO_DEADLINE);
  });
});

class FakeWorker extends EventEmitter {
  readonly pid = 4242;
  killed = false;
  exitCode: number | null = null;
  signalCode: NodeJS.Signals | null = null;
  readonly stdout = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  readonly stderr = Object.assign(new EventEmitter(), { setEncoding: vi.fn() });
  readonly stdin = {
    writable: true,
    write: vi.fn(
      (
        _contents: string,
        callback?: (error?: Error | null) => void
      ): boolean => {
        callback?.(null);
        return true;
      }
    )
  };
  readonly kill = vi.fn((_signal?: NodeJS.Signals): boolean => {
    this.killed = true;
    queueMicrotask(() => {
      if (this.exitCode !== null) return;
      this.exitCode = 0;
      this.emit("exit", 0, null);
      this.emit("close", 0, null);
    });
    return true;
  });
}

function fakeWorkerOptions() {
  return {
    appPath: process.cwd(),
    // A fixture PID can belong to an unrelated process on the runner.
    // Fixtures that exercise cooperative cancellation inject their own sender.
    sendSignal: () => { throw new Error("Fake worker has no OS signal transport"); }
  };
}

function supervisorWith(worker: FakeWorker): EngineSupervisor {
  const supervisor = new EngineSupervisor(fakeWorkerOptions());
  (
    supervisor as unknown as {
      child: ChildProcessWithoutNullStreams;
    }
  ).child = worker as unknown as ChildProcessWithoutNullStreams;
  return supervisor;
}

function supervisedSupervisorWith(worker: FakeWorker): EngineSupervisor {
  const supervisor = new EngineSupervisor(fakeWorkerOptions());
  (
    supervisor as unknown as {
      superviseChild(child: ChildProcessWithoutNullStreams): unknown;
    }
  ).superviseChild(worker as unknown as ChildProcessWithoutNullStreams);
  return supervisor;
}

function inspectionSupervisorWith(worker: FakeWorker): EngineSupervisor {
  const supervisor = new EngineSupervisor(
    fakeWorkerOptions(),
    "inspection"
  );
  (
    supervisor as unknown as {
      child: ChildProcessWithoutNullStreams;
    }
  ).child = worker as unknown as ChildProcessWithoutNullStreams;
  return supervisor;
}

it("preserves a packaged health resource pause instead of masking it with unrelated Python fallback errors", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-inert-launch-pause-"));
  const packaged = packagedEnginePath(root);
  await mkdir(dirname(packaged), { recursive: true }); await writeFile(packaged, "inert launch metadata only");
  for (const name of ["OMNI_PACKAGED_ENGINE_REQUIRED", "OMNI_PYTHON", "OMNI_AGI_PYTHON", "OMNI_ACCELERATOR_SDK_BACKEND", "OMNI_TORCH_ACCELERATOR_BACKEND"])
    vi.stubEnv(name, "");
  try {
    const file = ts.createSourceFile("engineSupervisor.ts", readFileSync("src/main/engineSupervisor.ts", "utf8"), ts.ScriptTarget.Latest, true);
    const supervisorClass = file.statements.find(node => ts.isClassDeclaration(node) && node.name?.text === "EngineSupervisor") as ts.ClassDeclaration;
    const spawnMethod = supervisorClass.members.find(node => ts.isMethodDeclaration(node) && node.name.getText(file) === "spawnCandidate") as ts.MethodDeclaration;
    const health = spawnMethod.body!.statements.find(ts.isTryStatement)!;
    const guard = file.statements.find(node => ts.isFunctionDeclaration(node) && node.name?.text === "isRecoverableWorkerResourcePause");
    const code = ts.transpileModule(`${guard?.getText(file) ?? ""}\nasync function handshake(child) { ${health.getText(file)} }`, {
      compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None }
    }).outputText;
    const handshake = new Function("EngineRequestError", "messageFromError", `${code}; return handshake;`)(
      EngineRequestError, (error: Error) => error.message) as (this: EngineSupervisor, child?: unknown) => Promise<void>;
    const options = { appPath: root, resourcesPath: root, workerPath: join(process.cwd(), "engine", "worker.py") };
    const supervisor = new EngineSupervisor(options);
    const pause = new EngineRequestError("Managed family custody is temporarily unavailable", -32010,
      { resourcePaused: true, recoverable: true, status: { ramAdmissionVerified: false } });
    vi.spyOn(supervisor as unknown as { rawRequest(): Promise<unknown> }, "rawRequest").mockRejectedValue(pause);
    const internal = supervisor as unknown as { spawnCandidate(candidate: { command: string }): Promise<void>; terminateChild(): Promise<void> };
    const terminate = vi.spyOn(internal, "terminateChild").mockResolvedValue(undefined);
    const launch = vi.spyOn(internal, "spawnCandidate").mockImplementation(async candidate => {
      if (candidate.command === packaged) return handshake.call(supervisor);
      throw new Error("spawn python ENOENT");
    });
    await expect(supervisor.start()).rejects.toBe(pause);
    expect(launch).toHaveBeenCalledOnce(); expect(terminate).toHaveBeenCalledOnce();

    // Genuine launch failures still use the established recovery candidates.
    const missing = new EngineSupervisor(options), missingInternal = missing as unknown as typeof internal;
    vi.spyOn(missingInternal, "terminateChild").mockResolvedValue(undefined);
    const fallback = vi.spyOn(missingInternal, "spawnCandidate").mockRejectedValueOnce(new Error("Packaged runtime unavailable")).mockResolvedValue(undefined);
    await expect(missing.start()).resolves.toBe(true);
    expect(fallback).toHaveBeenCalledTimes(2);
  } finally {
    vi.restoreAllMocks(); vi.unstubAllEnvs(); await rm(root, { recursive: true, force: true });
  }
});

describe("installation Acceleration policy", () => {
  it("leases and releases Mini CUDA only on enabled owned learner dispatch", async () => {
    const worker = new FakeWorker(), settle = vi.fn(() => true), issue = vi.fn(() => ({ settle }));
    let enabled = false;
    const supervisor = new EngineSupervisor({ appPath: process.cwd(), memoryOwnerMode: "brain-worker-family",
      memoryOwnerBrainId: "mini", readAccelerationEnabled: async () => enabled, issueMiniCudaTraining: issue });
    const transport = supervisor as unknown as { child: FakeWorker; activeRequest: object; miniSoloCudaChatReadyWorkers: WeakSet<FakeWorker>;
      rawRequest(method: string, params: Record<string, unknown>, timeout: number): Promise<unknown>; consumeLine(line: string): void };
    transport.child = worker;
    transport.miniSoloCudaChatReadyWorkers.add(worker);
    const send = async (method: string, sequence: number) => {
      transport.activeRequest = { method, brainId: "mini", dispatched: true };
      const response = transport.rawRequest(method, { brainId: "mini", storagePath: process.cwd() }, 3000);
      await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(sequence));
      const request = JSON.parse(String(worker.stdin.write.mock.calls[sequence - 1]?.[0]));
      transport.consumeLine(JSON.stringify({ jsonrpc: "2.0", id: request.id, result: true }));
      await expect(response).resolves.toBe(true);
    };
    await send("train", 1);
    enabled = true;
    await send("load", 2);
    expect(issue).not.toHaveBeenCalled();
    await send("ingest", 3);
    expect(issue).toHaveBeenCalledExactlyOnceWith("mini", process.cwd());
    expect(settle).toHaveBeenCalledExactlyOnceWith("terminal");
  });
  it("uses the latest trusted choice for new work without putting it in brain parameters or Stop controls", async () => {
    const worker = new FakeWorker();
    let enabled = false;
    const readAccelerationEnabled = vi.fn(async () => enabled);
    const supervisor = new EngineSupervisor({ appPath: process.cwd(), readAccelerationEnabled });
    const transport = supervisor as unknown as { child: ChildProcessWithoutNullStreams;
      rawRequest(method: string, params: Record<string, unknown>, timeout: number, signal?: AbortSignal, control?: boolean): Promise<unknown>;
      consumeLine(line: string): void };
    transport.child = worker as unknown as ChildProcessWithoutNullStreams;
    async function send(method: string, sequence: number, control = false) {
      const receipt = transport.rawRequest(method, { brainId: "fixture" }, 3000, undefined, control);
      await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(sequence));
      const request = JSON.parse(String(worker.stdin.write.mock.calls[sequence - 1]?.[0]));
      transport.consumeLine(JSON.stringify({ jsonrpc: "2.0", id: request.id, result: true }));
      await expect(receipt).resolves.toBe(true);
      return request;
    }
    const off = await send("chat", 1);
    expect(off.accelerationEnabled).toBe(false);
    expect(off.params).toEqual({ brainId: "fixture" });
    expect(await send("steer_chat", 2, true)).not.toHaveProperty("accelerationEnabled");
    expect(readAccelerationEnabled).toHaveBeenCalledTimes(1);
    enabled = true;
    expect(await send("resume_inherited_chat", 3)).not.toHaveProperty("accelerationEnabled");
    expect(readAccelerationEnabled).toHaveBeenCalledTimes(2);
  });
});

describe("private connected Mini Load transport", () => {
  it("binds the one-shot publication to the actual child and raw ID and retires its exact row after dispatch", async () => {
    const worker = new FakeWorker();
    const supervisor = new EngineSupervisor({ appPath: process.cwd(), memoryOwnerMode: "brain-worker-family",
      memoryOwnerBrainId: "joined-mini", memoryOwnerSession: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" });
    const transport = supervisor as unknown as { child: ChildProcessWithoutNullStreams; consumeLine(line: string): void };
    transport.child = worker as unknown as ChildProcessWithoutNullStreams;
    const retire = vi.fn();
    const storagePath = `${process.cwd()}/joined-mini`;
    const prepare = vi.fn(async (wire: import("../src/main/engineSupervisor").ConnectedMiniLoadWire) => {
      expect(worker.stdin.write).not.toHaveBeenCalled();
      expect(wire.supervisor).toBe(supervisor);
      expect(wire.workerPid).toBe(worker.pid);
      expect(wire.request).toEqual({ brainId: "joined-mini", storageDirectory: storagePath, requestId: "exact-load" });
      wire.requireCurrentBoundWire(worker.pid, wire.request);
      expect(() => wire.requireCurrentBoundWire(worker.pid + 1, wire.request)).toThrow(/exact.*[Ww]orker/);
      return retire;
    });
    const load = supervisor.request("load", { brainId: "joined-mini", storagePath }, 3000, undefined, "foreground", {
      requestId: "exact-load", brainId: "joined-mini", owner: "system", label: "Load owned connected Mini", beforeMiniConnectedLoad: prepare
    });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    expect(prepare).toHaveBeenCalledOnce();
    const wire = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0]));
    expect(wire).toMatchObject({ id: "exact-load", method: "load" });
    expect(wire.params).toEqual({ brainId: "joined-mini", storagePath });
    expect(retire).not.toHaveBeenCalled();
    transport.consumeLine(JSON.stringify({ jsonrpc: "2.0", id: wire.id, result: true }));
    await expect(load).resolves.toBe(true);
    expect(retire).toHaveBeenCalledOnce();
    await supervisor.stop();
  });

  it("retires a publication without writing if the original child is replaced during preparation", async () => {
    const worker = new FakeWorker(), replacement = new FakeWorker();
    const supervisor = new EngineSupervisor({ appPath: process.cwd(), memoryOwnerMode: "brain-worker-family",
      memoryOwnerBrainId: "joined-mini", memoryOwnerSession: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" });
    const transport = supervisor as unknown as { child: ChildProcessWithoutNullStreams };
    transport.child = worker as unknown as ChildProcessWithoutNullStreams;
    const retire = vi.fn();
    const load = supervisor.request("load", { brainId: "joined-mini", storagePath: `${process.cwd()}/joined-mini` },
      3000, undefined, "foreground", { requestId: "exact-load", brainId: "joined-mini", owner: "system",
        label: "Load owned connected Mini", beforeMiniConnectedLoad: async wire => {
          wire.requireCurrentBoundWire(wire.workerPid, wire.request);
          transport.child = replacement as unknown as ChildProcessWithoutNullStreams;
          return retire;
        } });
    await expect(load).rejects.toThrow(/exact Worker and bound wire/);
    expect(retire).toHaveBeenCalledOnce();
    expect(worker.stdin.write).not.toHaveBeenCalled();
    expect(replacement.stdin.write).not.toHaveBeenCalled();
    await supervisor.stop();
  });
});

describe("private Mini primary KV Load transport", () => {
  const owner = "solo-mini", config = { architectureChoice: "mini", nativeArchitecture: { formatVersion: 8 },
    workingMemoryMode: "extended", extendedWorkingMemory: true, contextWindowTokens: 4096,
    contextOffloadBudgetBytes: 65536, memoryOffloadBytes: 49152 };

  it("binds publication to the actual child and exact Load, without sending a disk authority object", async () => {
    const worker = new FakeWorker();
    const supervisor = new EngineSupervisor({ appPath: process.cwd(), memoryOwnerMode: "brain-worker-family",
      memoryOwnerBrainId: owner, memoryOwnerSession: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" });
    const transport = supervisor as unknown as { child: ChildProcessWithoutNullStreams; consumeLine(line: string): void };
    transport.child = worker as unknown as ChildProcessWithoutNullStreams;
    const retire = vi.fn(), storagePath = `${process.cwd()}/${owner}`;
    const publish = vi.fn(async (wire: import("../src/main/engineSupervisor").ConnectedMiniLoadWire) => {
      expect(worker.stdin.write).not.toHaveBeenCalled();
      expect(wire.request).toEqual({ brainId: owner, storageDirectory: storagePath, requestId: "primary-kv-load" });
      wire.requireCurrentBoundWire(worker.pid, wire.request);
      expect(() => wire.requireCurrentBoundWire(worker.pid + 1, wire.request)).toThrow(/exact.*[Ww]orker/);
      return retire;
    });
    try {
      const load = supervisor.request("load", { brainId: owner, storagePath, config }, 3000, undefined, "foreground", {
        requestId: "primary-kv-load", brainId: owner, owner: "system", label: "Load Mini", beforeMiniPrimaryKvLoad: publish,
      });
      await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
      const wire = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0]));
      transport.consumeLine(JSON.stringify({ jsonrpc: "2.0", id: wire.id, result: true }));
      await expect(load).resolves.toBe(true);
      expect(wire).toMatchObject({ id: "primary-kv-load", method: "load" });
      expect(wire.params).toEqual({ brainId: owner, storagePath, config });
      expect(publish).toHaveBeenCalledOnce();
      expect(retire).toHaveBeenCalledOnce();
    } finally { await supervisor.stop(); }
  });

  it("refuses raw positive Mini spill config before the Worker wire", async () => {
    const worker = new FakeWorker();
    const supervisor = new EngineSupervisor({ appPath: process.cwd(), memoryOwnerMode: "brain-worker-family",
      memoryOwnerBrainId: owner, memoryOwnerSession: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" });
    const transport = supervisor as unknown as { child: ChildProcessWithoutNullStreams; consumeLine(line: string): void };
    transport.child = worker as unknown as ChildProcessWithoutNullStreams;
    try {
      const load = supervisor.request("load", { brainId: owner, storagePath: `${process.cwd()}/${owner}`, config }, 3000);
      let settled = false;
      const actual = load.then(value => ({ value }), error => ({ error })).finally(() => { settled = true; });
      // If a regression emits the unchecked RPC, settle the fake pipe
      // immediately so the assertion sees the unsafe success, not a timeout.
      await vi.waitFor(() => expect(settled || worker.stdin.write.mock.calls.length > 0).toBe(true));
      if (worker.stdin.write.mock.calls.length) {
        const wire = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0]));
        transport.consumeLine(JSON.stringify({ jsonrpc: "2.0", id: wire.id, result: true }));
      }
      expect(await actual).toMatchObject({ error: { message: expect.stringMatching(/private Mini primary KV.*Load/i) } });
      expect(worker.stdin.write).not.toHaveBeenCalled();
    } finally { await supervisor.stop(); }
  });
});

describe("private connected Mini Merge transport", () => {
  it.each(["assemble", "verify"] as const)("publishes only the exact active %s child request before stdin", async operation => {
    const worker = new FakeWorker();
    const supervisor = new EngineSupervisor({ appPath: process.cwd(), memoryOwnerMode: "brain-worker-family",
      memoryOwnerBrainId: "joined-mini", memoryOwnerSession: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" });
    const transport = supervisor as unknown as { child: ChildProcessWithoutNullStreams; consumeLine(line: string): void };
    transport.child = worker as unknown as ChildProcessWithoutNullStreams;
    const method = `full_merge_${operation}`, requestId = `exact-${operation}`, storagePath = `${process.cwd()}/joined-mini`;
    const retire = vi.fn();
    const prepare = vi.fn(async (wire: import("../src/main/engineSupervisor").ConnectedMiniMergeWire) => {
      expect(wire.operation).toBe(operation);
      expect(wire.request.requestId).toBe(requestId);
      expect(wire.workerPid).toBe(worker.pid);
      expect(worker.stdin.write).not.toHaveBeenCalled();
      wire.requireCurrentBoundWire(worker.pid, wire.request);
      return retire;
    });
    const params = { brainId: "joined-mini", storagePath, ...(operation === "assemble" ? {
      config: { architectureChoice: "mini" }, parents: ["left", "right"].map(brainId => ({ brainId,
        enginePath: `merge/parents/${brainId}/engine`, generationSha256: "a".repeat(64) }))
    } : {}) };
    const result = supervisor.request(method, params, 3000, undefined, "foreground", {
      requestId, owner: "system", brainId: "joined-mini", label: "Assemble owned native parents", beforeMiniConnectedMerge: prepare });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    expect(prepare).toHaveBeenCalledOnce();
    expect(JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0]))).toMatchObject({ id: requestId, method, params });
    transport.consumeLine(JSON.stringify({ jsonrpc: "2.0", id: requestId, result: true }));
    await expect(result).resolves.toBe(true);
    expect(retire).toHaveBeenCalledOnce();
    await supervisor.stop();
  });
});

describe("EngineSupervisor interruption", () => {
  it("refuses a saved-idle projection ACK if its original loaded worker was replaced before completion", async () => {
    const worker = new FakeWorker(), replacement = new FakeWorker(), supervisor = supervisorWith(worker);
    const projection = supervisor.requestSavedIdleSpeechPresentation("idle-brain", process.cwd(), "main-display-owner", new AbortController().signal);
    const outcome = projection.catch(error => error);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const request = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as { id: string };
    (supervisor as unknown as { child: ChildProcessWithoutNullStreams }).child = replacement as unknown as ChildProcessWithoutNullStreams;
    (supervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({ jsonrpc: "2.0", id: request.id,
      result: { format: "omni-idle-speech-saved-presentation-ack", version: 1,
        brainId: "idle-brain", requestId: "main-display-owner", found: false } }));
    expect(await outcome).toBeInstanceOf(Error);
    expect((await outcome as Error).message).toMatch(/same explicitly loaded existing worker/);
    expect(worker.kill).not.toHaveBeenCalled();
    expect(replacement.stdin.write).not.toHaveBeenCalled();
    await supervisor.stop();
  });

  it("drains a dispatched saved-idle projection after UI cancellation without neural Stop or worker replacement", async () => {
    const worker = new FakeWorker(), supervisor = supervisorWith(worker), controller = new AbortController();
    const projection = supervisor.requestSavedIdleSpeechPresentation("idle-brain", process.cwd(), "main-display-read", controller.signal);
    const outcome = projection.catch(error => error);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const request = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as { id: string; method: string; params: unknown };
    expect(request).toMatchObject({ method: "idle_speech_saved_presentation", params: {
      brainId: "idle-brain", storagePath: process.cwd(), requestId: "main-display-read" } });
    controller.abort(new Error("Renderer closed"));
    await new Promise(resolve => setTimeout(resolve, 5));
    expect(worker.stdin.write).toHaveBeenCalledOnce();
    expect(worker.kill).not.toHaveBeenCalled();
    (supervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({ jsonrpc: "2.0", id: request.id,
      result: { format: "omni-idle-speech-saved-presentation-ack", version: 1,
        brainId: "idle-brain", requestId: "main-display-read", found: true } }));
    expect(await outcome).toMatchObject({ message: "Renderer closed" });
    expect(worker.kill).not.toHaveBeenCalled();
    await supervisor.stop();
    const cold = new EngineSupervisor({ appPath: process.cwd() }), startWorker = vi.spyOn(cold, "start");
    await expect(cold.requestSavedIdleSpeechPresentation("idle-brain", process.cwd(), "main-display-read", new AbortController().signal))
      .rejects.toThrow(/explicitly loaded existing worker/);
    expect(startWorker).not.toHaveBeenCalled();
  });

  it("requests idle presentation from only the exact existing dispatched flight without starting a worker", async () => {
    const worker = new FakeWorker(), supervisor = supervisorWith(worker);
    const idle = supervisor.request("idle_cycle", { brainId: "idle-brain" }, ENGINE_REQUEST_NO_DEADLINE,
      undefined, "background", { requestId: "actual-idle-display", brainId: "idle-brain", owner: "idle", label: "Inert idle display fixture" });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    await expect(supervisor.requestIdleSpeechPresentation("another-brain", "actual-idle-display")).rejects.toThrow(/exact existing/);
    expect(worker.stdin.write).toHaveBeenCalledOnce();
    const display = supervisor.requestIdleSpeechPresentation("idle-brain", "actual-idle-display");
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(2));
    const control = JSON.parse(String(worker.stdin.write.mock.calls[1]?.[0])) as { id: string; params: unknown };
    expect(control).toMatchObject({ method: "idle_speech_presentation", params: {
      format: "omni-idle-speech-presentation", version: 1, brainId: "idle-brain", requestId: "actual-idle-display" } });
    const consume = (id: string, result: unknown): void => (supervisor as unknown as { consumeLine(line: string): void })
      .consumeLine(JSON.stringify({ jsonrpc: "2.0", id, result }));
    consume(control.id, { format: "omni-idle-speech-presentation-ack", version: 1,
      brainId: "idle-brain", requestId: "actual-idle-display", requested: true });
    await expect(display).resolves.toEqual({ requested: true });
    expect(worker.kill).not.toHaveBeenCalled();
    const original = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as { id: string };
    consume(original.id, { ran: false, actions: [] }); await idle; await supervisor.stop();
    const cold = new EngineSupervisor({ appPath: process.cwd() }), startWorker = vi.spyOn(cold, "start");
    await expect(cold.requestIdleSpeechPresentation("idle-brain", "actual-idle-display")).rejects.toThrow(/exact existing/);
    expect(startWorker).not.toHaveBeenCalled();
  });

  it("reads idle handoff status beside a held chat without starting or replacing an owner", async () => {
    const worker = new FakeWorker(), supervisor = supervisorWith(worker);
    let chatSettled = false;
    const chat = supervisor.request("chat", { brainId: "idle-brain", streamId: "held-chat" }, ENGINE_REQUEST_NO_DEADLINE)
      .then(result => { chatSettled = true; return result; });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const query = { brainId: "idle-brain", successorTurnId: "human-successor", inputSha256: "a".repeat(64) };
    const lookup = supervisor.idleSpeechHandoffStatus(query, process.cwd());
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(2));
    const written = JSON.parse(String(worker.stdin.write.mock.calls[1]?.[0])) as { id: string; method: string; params: unknown };
    expect(written).toMatchObject({ method: "idle_speech_handoff_status", params: { ...query, storagePath: process.cwd() } });
    const result = { format: "omni-idle-handoff-status", version: 1, ...query, found: false };
    const consume = (id: string, value: unknown): void => (supervisor as unknown as { consumeLine(line: string): void })
      .consumeLine(JSON.stringify({ jsonrpc: "2.0", id, result: value }));
    consume(written.id, result); await expect(lookup).resolves.toEqual(result);
    expect(chatSettled).toBe(false); expect(worker.kill).not.toHaveBeenCalled();
    const original = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as { id: string };
    consume(original.id, { committed: true }); await chat; await supervisor.stop();
    const cold = new EngineSupervisor({ appPath: process.cwd() }), start = vi.spyOn(cold, "start");
    await expect(cold.idleSpeechHandoffStatus(query, process.cwd())).rejects.toThrow("existing loaded worker");
    expect(start).not.toHaveBeenCalled();
  });

  it("treats the worker's exact not-started idle control refusal as a cooperative fallback only", async () => {
    const worker = new FakeWorker(), supervisor = supervisorWith(worker);
    const idle = supervisor.request("idle_cycle", { brainId: "idle-brain" }, ENGINE_REQUEST_NO_DEADLINE,
      undefined, "background", { requestId: "starting-idle", brainId: "idle-brain", owner: "idle", label: "Starting idle fixture" });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const control = checkedIdleSpeechSteer({ format: "omni-idle-speech-steer", version: 1, brainId: "idle-brain",
      controlId: "a".repeat(32), successorTurnId: "human-successor", inputSha256: "b".repeat(64),
      target: { kind: "active-request", requestId: "starting-idle" } });
    const steering = supervisor.steerIdleSpeech(control);
    const refused = expect(steering).rejects.toThrow("exact existing prompt-free request owner");
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(2));
    const written = JSON.parse(String(worker.stdin.write.mock.calls[1]?.[0])) as { id: string };
    const consume = (frame: unknown): void => (supervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify(frame));
    consume({ jsonrpc: "2.0", id: written.id, error: { code: -32021, message: "idle request has not entered its handler",
      data: { idleOwnerUnavailable: true, recoverable: true, sourcePreserved: true } } });
    await refused;
    expect(worker.kill).not.toHaveBeenCalled();
    consume({ jsonrpc: "2.0", id: "starting-idle", result: { ran: false } }); await idle;
    await supervisor.stop();
  });

  it("binds idle steering to the actual main request without replacing the warm worker", async () => {
    const worker = new FakeWorker(), supervisor = supervisorWith(worker);
    let idleSettled = false;
    const idle = supervisor.request("idle_cycle", { brainId: "idle-brain" }, ENGINE_REQUEST_NO_DEADLINE,
      undefined, "background", { requestId: "main-idle-request", brainId: "idle-brain", owner: "idle", label: "Idle fixture" })
      .then(result => { idleSettled = true; return result; });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const request = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as { id: string };
    expect(request.id).toBe("main-idle-request");
    const control = checkedIdleSpeechSteer({ format: "omni-idle-speech-steer", version: 1, brainId: "idle-brain",
      controlId: "a".repeat(32), successorTurnId: "next-human-turn", inputSha256: "b".repeat(64),
      target: { kind: "active-request", requestId: request.id } });
    await expect(supervisor.steerIdleSpeech({ ...control, brainId: "another-brain" })).rejects.toThrow("exact existing");
    expect(worker.stdin.write).toHaveBeenCalledOnce();
    const steering = supervisor.steerIdleSpeech(control);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(2));
    const written = JSON.parse(String(worker.stdin.write.mock.calls[1]?.[0])) as { id: string; method: string; params: unknown };
    expect(written.method).toBe("idle_speech_steer");
    expect(written.params).toEqual(control);
    const ack = { ...control, format: "omni-idle-speech-steer-ack", status: "requested" };
    const consume = (id: string, result: unknown): void =>
      (supervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({ jsonrpc: "2.0", id, result }));
    consume(written.id, ack);
    await expect(steering).resolves.toEqual(ack);
    expect(worker.kill).not.toHaveBeenCalled();
    // A flag acknowledgement does not end or claim a commit for the original pass.
    expect(idleSettled).toBe(false);
    consume(request.id, { ran: true });
    await expect(idle).resolves.toEqual({ ran: true });
    expect(supervisor.pid).toBe(4242);
    await supervisor.stop();
  });

  it("rejects forged idle targets and acknowledgements without starting a cold worker", async () => {
    const supervisor = new EngineSupervisor({ appPath: process.cwd() });
    const start = vi.spyOn(supervisor, "start");
    const control = checkedIdleSpeechSteer({ format: "omni-idle-speech-steer", version: 1, brainId: "idle-brain",
      controlId: "a".repeat(32), successorTurnId: "next-human-turn", inputSha256: "b".repeat(64),
      target: { kind: "active-request", requestId: "absent-request" } });
    expect(Object.isFrozen(control)).toBe(true);
    expect(Object.isFrozen(control.target)).toBe(true);
    expect(() => checkedIdleSpeechSteer({ ...control, force: true })).toThrow("main-owned successor");
    await expect(supervisor.steerIdleSpeech(control)).rejects.toThrow("exact existing");
    expect(start).not.toHaveBeenCalled();
    const ack = { ...control, format: "omni-idle-speech-steer-ack", status: "requested" };
    expect(() => checkedIdleSpeechSteerAck({ ...ack, successorTurnId: "foreign-turn" }, control)).toThrow("another source or successor");
    expect(() => checkedIdleSpeechSteerAck({ ...ack, committed: true }, control)).toThrow("acknowledge");
    expect(() => checkedIdleSpeechSteerAck({ ...ack, target: { kind: "active-request", requestId: "foreign-request" } }, control)).toThrow("another source or successor");
  });

  it("delivers live capture on the exact held reply owner without early completion or a replacement worker", async () => {
    const worker = new FakeWorker(), supervisor = supervisorWith(worker);
    const consume = (result: unknown, index: number): void => {
      const request = JSON.parse(String(worker.stdin.write.mock.calls[index]?.[0])) as { id: string };
      (supervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({ jsonrpc: "2.0", id: request.id, result }));
    };
    let chatSettled = false, packetSettled = false;
    const chat = supervisor.request("chat", { brainId: "live-brain", streamId: "live-turn" }, ENGINE_REQUEST_NO_DEADLINE, undefined, "foreground", { requestId: "live-turn", owner: "chat", label: "Live capture fixture", turnId: "live-turn" })
      .then(result => { chatSettled = true; return result; });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const packet = supervisor.requestLiveObservation("observe_packet", {
      brainId: "live-brain", sessionId: "live-session", sequence: 2, mimeType: "image/png", dataBase64: "YWJj"
    }).then(result => { packetSettled = true; return result; });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(2));
    expect(JSON.parse(String(worker.stdin.write.mock.calls[1]?.[0]))).toMatchObject({ method: "enqueue_live_observation", params: {
      brainId: "live-brain", streamId: "live-turn", operation: "observe_packet", payload: { sessionId: "live-session", sequence: 2 }
    } });
    expect(packetSettled).toBe(false); expect(chatSettled).toBe(false);
    const stop = supervisor.requestLiveObservation("stop_observation", { brainId: "live-brain", sessionId: "live-session", retireOnly: true });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(3));
    consume({ state: "stopping" }, 2);
    await expect(stop).resolves.toMatchObject({ state: "stopping" });
    expect(packetSettled).toBe(false); expect(chatSettled).toBe(false);
    consume({ error: "inert retired packet" }, 1); await packet;
    consume({ committed: true }, 0); await chat;
    expect(worker.kill).not.toHaveBeenCalled();
  });

  it.each(["chat", "resume_chat"] as const)("routes only admitted encoded Windows Connected Mini microphone packets during %s", async method => {
    const worker = new FakeWorker(), brainId = "live-brain", turnId = "live-turn", sessionId = "windows-microphone";
    const supervisor = new EngineSupervisor({ appPath: process.cwd(), memoryOwnerMode: "brain-worker-family", memoryOwnerBrainId: brainId });
    const transport = supervisor as unknown as { child: ChildProcessWithoutNullStreams; consumeLine(line: string): void };
    transport.child = worker as unknown as ChildProcessWithoutNullStreams;
    const selection = method === "resume_chat" ? { checkpointId: "c".repeat(32), manifestSha256: "a".repeat(64), rootSha256: "b".repeat(64) } : undefined;
    const owner: ConnectedMiniLiveVisualOwner = { kind: "connected-mini-live-visual", brainId, sessionId, workerPid: worker.pid,
      architectureSha256: "d".repeat(64), regionCount: 2, activityWidth: 8, supportsActiveChat: true,
      requireCurrent() { throw new Error("The active route cannot use the idle owner."); }, requireRuntime() {},
      requireForActiveChat(askedTurn, askedCheckpoint) {
        if (askedTurn !== turnId || askedCheckpoint !== selection?.checkpointId) throw new Error("Wrong original reply.");
        return selection;
      } };
    const chat = supervisor.request(method, { brainId, streamId: turnId, ...(selection ? { checkpointId: selection.checkpointId } : {}) },
      ENGINE_REQUEST_NO_DEADLINE, undefined, "foreground", { requestId: "capture-reply", owner: "chat", label: "Live fixture", turnId });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const replyRequestId = JSON.parse(worker.stdin.write.mock.calls[0]![0]).id;
    const audio = { brainId, sessionId, modality: "audio", settings: { durationMs: 750 }, dataBase64: "YWJj" };
    const submit = (mimeType: string) => {
      const descriptor = Object.getOwnPropertyDescriptor(process, "platform")!;
      Object.defineProperty(process, "platform", { ...descriptor, value: "win32" });
      try { return supervisor.requestLiveObservation("observe_packet", { ...audio, mimeType }, 3000, owner); }
      finally { Object.defineProperty(process, "platform", descriptor); }
    };
    const consume = (id: string, result: unknown) => transport.consumeLine(JSON.stringify({ jsonrpc: "2.0", id, result }));
    try {
      await expect(submit("audio/pcm-f32le")).rejects.toThrow("Connected Mini active capture");
      expect(worker.stdin.write).toHaveBeenCalledOnce();
      const packet = submit("audio/webm");
      if (!worker.stdin.write.mock.calls[1]) await packet; // Report an admission refusal directly.
      const request = JSON.parse(worker.stdin.write.mock.calls[1]![0]);
      expect(request).toMatchObject({ method: "enqueue_live_observation", params: { brainId, streamId: turnId,
        operation: "observe_packet", payload: { ...audio, mimeType: "audio/webm" } } });
      const result = { connectedMiniCapture: { ...(selection ? { unchangedRootSha256: selection.rootSha256 } : {}), activeChat: {
        turnId, requestId: replyRequestId, generationStep: 2, replyConditioned: false, cursorChanged: false, verifiedLocalCodecReused: true,
        ...(selection ? { checkpointId: selection.checkpointId, manifestSha256: selection.manifestSha256, selectedRootSha256: selection.rootSha256 } : {})
      } } };
      consume(request.id, result);
      await expect(packet).resolves.toEqual(result);
      expect(worker.kill).not.toHaveBeenCalled();
    } finally {
      consume(replyRequestId, {});
      await chat;
    }
  });

  it("rejects live capture for stale or absent worker custody without starting or killing a worker", async () => {
    const worker = new FakeWorker(), supervisor = supervisorWith(worker);
    const chat = supervisor.request("chat", { brainId: "live-brain", streamId: "live-turn" }, ENGINE_REQUEST_NO_DEADLINE, undefined, "foreground", { requestId: "live-turn", owner: "chat", label: "Live capture fixture", turnId: "live-turn" });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    await expect(supervisor.requestLiveObservation("observe_packet", { brainId: "another-brain" }))
      .rejects.toThrow("exact loaded reply worker");
    expect(worker.stdin.write).toHaveBeenCalledOnce();
    const request = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as { id: string };
    (supervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({ jsonrpc: "2.0", id: request.id, result: {} }));
    await chat;
    const internals = supervisor as unknown as { child: unknown };
    internals.child = undefined;
    const normalRequest = vi.spyOn(supervisor, "request");
    await expect(supervisor.requestLiveObservation("stop_observation", { brainId: "live-brain" })).rejects.toThrow("existing loaded neural worker");
    expect(normalRequest).not.toHaveBeenCalled();
    expect(worker.kill).not.toHaveBeenCalled();
  });

  it("revalidates live capture ownership after preparing verified compressed-media runtime", async () => {
    const worker = new FakeWorker(), supervisor = supervisorWith(worker);
    const chat = supervisor.request("chat", { brainId: "live-brain", streamId: "live-turn" }, ENGINE_REQUEST_NO_DEADLINE, undefined, "foreground", { requestId: "live-turn", owner: "chat", label: "Live capture fixture", turnId: "live-turn" });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    let releasePreparation: (() => void) | undefined;
    const preparation = new Promise<void>(resolve => { releasePreparation = resolve; });
    const internals = supervisor as unknown as {
      activeRequest: unknown;
      prepareRequestedVideoRuntime(...args: unknown[]): Promise<void>;
    };
    const original = internals.activeRequest;
    const prepare = vi.spyOn(internals, "prepareRequestedVideoRuntime").mockImplementation(async (...args) => {
      await preparation;
      await (args[2] as (configuration: Record<string, unknown>) => Promise<void>)({ verified: "inert codec metadata" });
    });
    const packet = supervisor.requestLiveObservation("observe_packet", { brainId: "live-brain", mimeType: "audio/webm" });
    const outcome = expect(packet).rejects.toThrow("exact loaded reply worker");
    await vi.waitFor(() => expect(prepare).toHaveBeenCalledOnce());
    internals.activeRequest = undefined;
    releasePreparation?.();
    await outcome;
    internals.activeRequest = original;
    expect(worker.stdin.write).toHaveBeenCalledOnce();
    const request = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as { id: string };
    (supervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({ jsonrpc: "2.0", id: request.id, result: {} }));
    await chat;
    expect(worker.kill).not.toHaveBeenCalled();
  });

  it("uses flags-only lifecycle controls beside an active chat without releasing or cancelling that turn", async () => {
    const worker = new FakeWorker(), supervisor = supervisorWith(worker);
    const consume = (result: unknown, index: number) => {
      const request = JSON.parse(String(worker.stdin.write.mock.calls[index]?.[0])) as { id: string };
      (supervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({ jsonrpc: "2.0", id: request.id, result }));
    };
    let chatSettled = false;
    const chat = supervisor.request("chat", { brainId: "lifecycle-brain", streamId: "same-turn" }, ENGINE_REQUEST_NO_DEADLINE)
      .then((result) => { chatSettled = true; return result; });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const suspend = supervisor.suspendChat("lifecycle-brain", "same-turn");
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(2));
    consume({ requested: true, waitingFor: { kind: "native-boundary", label: "Waiting for token" } }, 1);
    await expect(suspend).resolves.toMatchObject({ requested: true });
    const status = supervisor.instanceStatus("lifecycle-brain", "/fixture/lifecycle-brain");
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(3));
    consume({ brainId: "lifecycle-brain", learnedRuntimeResident: true, minimumContextTokens: 8, reconnect: [] }, 2);
    await expect(status).resolves.toMatchObject({ learnedRuntimeResident: true });
    expect(chatSettled).toBe(false); expect(worker.kill).not.toHaveBeenCalled();
    expect(worker.stdin.write.mock.calls.map(([line]) => JSON.parse(String(line)).method)).toEqual(["chat", "suspend_chat", "instance_status"]);
    consume({ suspended: true, turnCommitted: false }, 0); await chat;
  });
  it("stages complete native identity copies on the no-model inspection worker", async () => {
    const neuralWorker = new FakeWorker(), inspectionWorker = new FakeWorker();
    const supervisor = supervisorWith(neuralWorker), inspection = inspectionSupervisorWith(inspectionWorker);
    (supervisor as unknown as { inspectionWorker: EngineSupervisor }).inspectionWorker = inspection;
    const params = { source_engine: "/fixture/source", destination_engine: "/fixture/private-target", new_brain_id: "target" };
    const pending = supervisor.request("stage_ultra_complete_rebind", params);
    await vi.waitFor(() => expect(inspectionWorker.stdin.write).toHaveBeenCalledOnce());
    expect(neuralWorker.stdin.write).not.toHaveBeenCalled();
    const request = JSON.parse(String(inspectionWorker.stdin.write.mock.calls[0]?.[0]));
    expect(request.method).toBe("stage_ultra_complete_rebind"); expect(request.params).toMatchObject(params);
    (inspection as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({ jsonrpc: "2.0", id: request.id,
      result: { modelConstructed: false, staged: true } }));
    await expect(pending).resolves.toEqual({ modelConstructed: false, staged: true });
    await supervisor.stop();
  });

  it("routes substrate inspection to a separate cancellable worker without blocking chat", async () => {
    const neuralWorker = new FakeWorker();
    const inspectionWorker = new FakeWorker();
    const supervisor = supervisorWith(neuralWorker);
    const inspection = inspectionSupervisorWith(inspectionWorker);
    (
      supervisor as unknown as {
        inspectionWorker: EngineSupervisor;
      }
    ).inspectionWorker = inspection;
    const controller = new AbortController();

    const query = supervisor.request(
      "query_substrate",
      { brainId: "large-brain" },
      ENGINE_REQUEST_NO_DEADLINE,
      controller.signal
    );
    await vi.waitFor(() => expect(inspectionWorker.stdin.write).toHaveBeenCalledOnce());
    expect(neuralWorker.stdin.write).not.toHaveBeenCalled();

    const chat = supervisor.request<{ text: string }>(
      "chat",
      { brainId: "large-brain" },
      ENGINE_REQUEST_NO_DEADLINE
    );
    await vi.waitFor(() => expect(neuralWorker.stdin.write).toHaveBeenCalledOnce());
    const chatRequest = JSON.parse(
      String(neuralWorker.stdin.write.mock.calls[0]?.[0])
    ) as { id: string };
    (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine(JSON.stringify({
      jsonrpc: "2.0",
      id: chatRequest.id,
      result: { text: "foreground stayed responsive" }
    }));
    await expect(chat).resolves.toEqual({ text: "foreground stayed responsive" });

    controller.abort();
    await expect(query).rejects.toThrow(/cancelled/i);
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(inspectionWorker.kill).toHaveBeenCalled();
    expect(neuralWorker.kill).not.toHaveBeenCalled();
    await supervisor.stop();
  });

  it("resolves the packaged worker executable for every desktop platform", () => {
    expect(packagedEnginePath("/resources", "win32")).toMatch(
      /engine-runtime[/\\]omni-engine\.exe$/
    );
    expect(packagedEnginePath("/resources", "darwin")).toMatch(
      /engine-runtime[/\\]omni-engine$/
    );
    expect(packagedEnginePath("/resources", "linux")).toMatch(
      /engine-runtime[/\\]omni-engine$/
    );
  });

  it("rejects an aborted request and terminates the serial worker", async () => {
    const worker = new FakeWorker();
    const supervisor = supervisorWith(worker);
    const controller = new AbortController();
    const request = supervisor.request("slow-method", {}, 60_000, controller.signal);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());

    controller.abort();

    await expect(request).rejects.toThrow(/cancelled/i);
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(worker.kill).toHaveBeenCalledWith("SIGKILL");
    await supervisor.stop();
  });

  it("force-stops an actual busy child on pre-commit cancellation", async () => {
    const child = spawn(process.execPath, ["-e", "while (true) {}"], {
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true,
      shell: false
    });
    await new Promise<void>((resolveSpawn, rejectSpawn) => {
      child.once("spawn", resolveSpawn);
      child.once("error", rejectSpawn);
    });
    const supervisor = new EngineSupervisor({
      appPath: process.cwd(),
      sendSignal: () => {
        throw new Error("fixture has no cooperative signal handler");
      }
    });
    (
      supervisor as unknown as { child: ChildProcessWithoutNullStreams }
    ).child = child;
    const closed = new Promise<void>((resolveClose) => {
      child.once("close", () => resolveClose());
    });
    const controller = new AbortController();
    const request = supervisor.request(
      "chat",
      { streamId: "pre-commit-cancel" },
      ENGINE_REQUEST_NO_DEADLINE,
      controller.signal
    );
    try {
      await new Promise<void>((resolveTurn) => setImmediate(resolveTurn));
      controller.abort();
      await expect(request).rejects.toThrow(/cancelled/i);
      await Promise.race([
        closed,
        new Promise<never>((_resolve, rejectClose) => {
          setTimeout(
            () => rejectClose(new Error("busy child survived cancellation")),
            3_000
          );
        })
      ]);
      expect(child.exitCode !== null || child.signalCode !== null).toBe(true);
    } finally {
      if (child.exitCode === null && child.signalCode === null) {
        child.kill("SIGKILL");
      }
      await supervisor.stop();
    }
  });

  it("keeps restart health concise while retaining raw diagnostics internally", async () => {
    const supervisor = new EngineSupervisor({ appPath: process.cwd() });
    const raw = [
      "Worker exited with code null and signal SIGKILL.",
      "Worker stderr:",
      "Traceback (most recent call last):",
      "  File /private/engine/worker.py, line 42",
      "RuntimeError: private diagnostic"
    ].join("\n");
    const internal = supervisor as unknown as {
      lastError: string;
      recentStderr: string[];
      start(): Promise<boolean>;
    };
    internal.lastError = raw;
    internal.recentStderr = [raw];
    vi.spyOn(internal, "start").mockResolvedValue(false);

    await expect(supervisor.health()).resolves.toEqual({
      ready: false,
      worker: "unavailable",
      protocolVersion: 1,
      detail: "Neural engine restarting…"
    });
    expect(internal.lastError).toBe(raw);
    expect(internal.recentStderr).toEqual([raw]);
  });

  it("terminates a worker whose request exceeded its deadline", async () => {
    const worker = new FakeWorker();
    const supervisor = supervisorWith(worker);

    await expect(supervisor.request("slow-method", {}, 20)).rejects.toThrow(
      /timed out/i
    );
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(worker.kill).toHaveBeenCalled();
    await supervisor.stop();
  });

  it("keeps native load alive beyond a caller's arbitrary 30-minute cutoff", async () => {
    vi.useFakeTimers();
    const longWorker = new FakeWorker();
    const expiredWorker = new FakeWorker();
    const longSupervisor = supervisorWith(longWorker);
    const expiredSupervisor = supervisorWith(expiredWorker);
    const largeLoadTimeoutMs = 30 * 60_000;
    try {
      const longLoad = longSupervisor.request<{ loaded: boolean }>(
        "load",
        {},
        largeLoadTimeoutMs
      );
      await vi.advanceTimersByTimeAsync(0);
      await vi.advanceTimersByTimeAsync(6 * 60_000);
      expect(longWorker.kill).not.toHaveBeenCalled();
      const longWritten = JSON.parse(
        String(longWorker.stdin.write.mock.calls[0]?.[0])
      ) as { id: string };
      (
        longSupervisor as unknown as { consumeLine(line: string): void }
      ).consumeLine(JSON.stringify({
        jsonrpc: "2.0",
        id: longWritten.id,
        result: { loaded: true }
      }));
      await expect(longLoad).resolves.toEqual({ loaded: true });

      const expiredLoad = expiredSupervisor.request(
        "load",
        {},
        largeLoadTimeoutMs
      );
      void expiredLoad.catch(() => undefined);
      await vi.advanceTimersByTimeAsync(0);
      await vi.advanceTimersByTimeAsync(48 * 60 * 60_000);
      expect(expiredWorker.kill).not.toHaveBeenCalled();
      const delayed = JSON.parse(String(expiredWorker.stdin.write.mock.calls[0]?.[0])) as { id: string };
      (expiredSupervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({
        jsonrpc: "2.0", id: delayed.id, result: { loaded: true }
      }));
      await expect(expiredLoad).resolves.toEqual({ loaded: true });
    } finally {
      vi.useRealTimers();
      await Promise.all([
        (
          longSupervisor as unknown as { terminateChild(): Promise<void> }
        ).terminateChild(),
        (
          expiredSupervisor as unknown as { terminateChild(): Promise<void> }
        ).terminateChild()
      ]);
    }
  });

  it("keeps native streamed training alive without requiring every caller to opt out", async () => {
    vi.useFakeTimers();
    const worker = new FakeWorker(), supervisor = supervisorWith(worker);
    const request = supervisor.requestStream("train", { brainId: "fixture" }, () => undefined, 20);
    void request.catch(() => undefined);
    try {
      await vi.advanceTimersByTimeAsync(0);
      await vi.advanceTimersByTimeAsync(48 * 60 * 60_000);
      expect(worker.kill).not.toHaveBeenCalled();
      const written = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as { id: string };
      (supervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({
        jsonrpc: "2.0", id: written.id, result: { complete: true }
      }));
      await expect(request).resolves.toEqual({ complete: true });
    } finally {
      vi.useRealTimers();
      await (supervisor as unknown as { terminateChild(): Promise<void> }).terminateChild();
    }
  });

  it("lets an explicit long job exceed 24 hours without a wall-clock timeout", async () => {
    vi.useFakeTimers();
    const worker = new FakeWorker();
    const supervisor = supervisorWith(worker);
    try {
      const request = supervisor.request<{ complete: boolean }>(
        "ingest",
        {},
        ENGINE_REQUEST_NO_DEADLINE
      );
      await vi.advanceTimersByTimeAsync(0);
      expect(worker.stdin.write).toHaveBeenCalledOnce();

      await vi.advanceTimersByTimeAsync(48 * 60 * 60 * 1_000);
      expect(worker.kill).not.toHaveBeenCalled();

      const written = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as {
        id: string;
      };
      (
        supervisor as unknown as { consumeLine(line: string): void }
      ).consumeLine(JSON.stringify({
        jsonrpc: "2.0",
        id: written.id,
        result: { complete: true }
      }));
      await expect(request).resolves.toEqual({ complete: true });
    } finally {
      vi.useRealTimers();
      await (
        supervisor as unknown as { terminateChild(): Promise<void> }
      ).terminateChild();
    }
  });

  it("does not let a background deadline restart a healthy worker", async () => {
    vi.useFakeTimers();
    const worker = new FakeWorker();
    const supervisor = supervisorWith(worker);
    try {
      const request = supervisor.request<{ ran: boolean }>(
        "idle_cycle",
        {},
        20,
        undefined,
        "background"
      );
      await vi.advanceTimersByTimeAsync(0);
      expect(worker.stdin.write).toHaveBeenCalledOnce();

      await vi.advanceTimersByTimeAsync(24 * 60 * 60 * 1_000);
      expect(worker.kill).not.toHaveBeenCalled();

      const written = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as {
        id: string;
      };
      (
        supervisor as unknown as { consumeLine(line: string): void }
      ).consumeLine(JSON.stringify({
        jsonrpc: "2.0",
        id: written.id,
        result: { ran: false }
      }));
      await expect(request).resolves.toEqual({ ran: false });
    } finally {
      vi.useRealTimers();
      await (
        supervisor as unknown as { terminateChild(): Promise<void> }
      ).terminateChild();
    }
  });

  it("still cancels an explicit no-deadline request and stops its worker", async () => {
    const worker = new FakeWorker();
    const supervisor = supervisorWith(worker);
    const controller = new AbortController();
    const request = supervisor.request(
      "ingest",
      {},
      ENGINE_REQUEST_NO_DEADLINE,
      controller.signal
    );
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());

    controller.abort();

    await expect(request).rejects.toThrow(/cancelled/i);
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(worker.kill).toHaveBeenCalledWith("SIGKILL");
    await supervisor.stop();
  });

  it("rejects a no-deadline request on worker exit and restarts after close", async () => {
    const worker = new FakeWorker();
    const replacement = new FakeWorker();
    const supervisor = supervisedSupervisorWith(worker);
    const internal = supervisor as unknown as {
      pending: Map<string, unknown>;
      startCandidates(): Promise<boolean>;
      superviseChild(child: ChildProcessWithoutNullStreams): unknown;
      terminateChild(): Promise<void>;
    };
    const startCandidates = vi
      .spyOn(internal, "startCandidates")
      .mockImplementation(async () => {
        internal.superviseChild(
          replacement as unknown as ChildProcessWithoutNullStreams
        );
        return true;
      });

    const chat = supervisor
      .request(
        "chat",
        { brainId: "crashed-recall" },
        ENGINE_REQUEST_NO_DEADLINE
      )
      .catch((error: unknown) => error);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());

    worker.exitCode = 17;
    worker.emit("exit", 17, null);

    await expect(chat).resolves.toEqual(
      expect.objectContaining({
        message: expect.stringMatching(/exited with code 17/i)
      })
    );
    expect(internal.pending.size).toBe(0);

    const recovered = supervisor.request<{ ready: boolean }>(
      "chat",
      { brainId: "crashed-recall" },
      ENGINE_REQUEST_NO_DEADLINE
    );
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(startCandidates).not.toHaveBeenCalled();
    expect(replacement.stdin.write).not.toHaveBeenCalled();

    worker.emit("close", 17, null);
    await vi.waitFor(() => expect(startCandidates).toHaveBeenCalledOnce());
    await vi.waitFor(() => expect(replacement.stdin.write).toHaveBeenCalledOnce());
    const written = JSON.parse(
      String(replacement.stdin.write.mock.calls[0]?.[0])
    ) as { id: string };
    (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine(JSON.stringify({
      jsonrpc: "2.0",
      id: written.id,
      result: { ready: true }
    }));

    await expect(recovered).resolves.toEqual({ ready: true });
    await internal.terminateChild();
  });

  it("keeps streamed chat alive past 30 minutes and still honors exact cancellation", async () => {
    vi.useFakeTimers();
    const worker = new FakeWorker();
    const cancelledWorker = new FakeWorker();
    const supervisor = supervisorWith(worker);
    const cancelledSupervisor = supervisorWith(cancelledWorker);
    try {
      const sequences: number[] = [];
      const chat = supervisor.requestStream<{ text: string }>(
        "chat",
        { brainId: "large-online-brain" },
        (event) => sequences.push(event.sequence!),
        ENGINE_REQUEST_NO_DEADLINE,
        undefined,
        "long-chat"
      );
      await vi.advanceTimersByTimeAsync(0);
      await vi.advanceTimersByTimeAsync(31 * 60_000);
      expect(worker.kill).not.toHaveBeenCalled();
      const written = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as {
        id: string;
      };
      const consume = (
        supervisor as unknown as { consumeLine(line: string): void }
      ).consumeLine.bind(supervisor);
      consume(JSON.stringify({
        jsonrpc: "2.0",
        method: "event",
        params: {
          type: "chat-token",
          streamId: "long-chat",
          brainId: "large-online-brain",
          sequence: 0,
          data: { delta: "hi" }
        }
      }));
      consume(JSON.stringify({
        jsonrpc: "2.0",
        id: written.id,
        result: { text: "hi" }
      }));
      await expect(chat).resolves.toEqual({ text: "hi" });
      expect(sequences).toEqual([0]);

      const controller = new AbortController();
      const cancelledChat = cancelledSupervisor.requestStream(
        "chat",
        { brainId: "large-online-brain" },
        () => undefined,
        ENGINE_REQUEST_NO_DEADLINE,
        controller.signal,
        "cancelled-chat"
      );
      const cancelledResult = cancelledChat.catch((error: unknown) => error);
      await vi.advanceTimersByTimeAsync(0);
      controller.abort();
      await expect(cancelledResult).resolves.toEqual(
        expect.objectContaining({
          message: expect.stringMatching(/cancelled/i)
        })
      );
      expect(cancelledWorker.kill).toHaveBeenCalledWith("SIGKILL");
    } finally {
      vi.useRealTimers();
      await Promise.all([
        (
          supervisor as unknown as { terminateChild(): Promise<void> }
        ).terminateChild(),
        (
          cancelledSupervisor as unknown as { terminateChild(): Promise<void> }
        ).terminateChild()
      ]);
    }
  });

  it("starts queued deadlines only when the serial worker can execute them", async () => {
    const worker = new FakeWorker();
    const supervisor = supervisorWith(worker);
    const long = supervisor.request<{ name: string }>("ingest", {}, 60_000);
    const interactive = supervisor.request<{ name: string }>(
      "workspace",
      {},
      20
    );
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(1));

    // This is longer than the interactive request's own deadline, but that
    // request has not entered the Python execution loop yet.
    await new Promise<void>((resolve) => setTimeout(resolve, 35));
    expect(worker.stdin.write).toHaveBeenCalledTimes(1);
    expect(worker.kill).not.toHaveBeenCalled();

    const consume = (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine.bind(supervisor);
    const first = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as {
      id: string;
    };
    consume(JSON.stringify({
      jsonrpc: "2.0",
      id: first.id,
      result: { name: "ingest" }
    }));
    await expect(long).resolves.toEqual({ name: "ingest" });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(2));

    const second = JSON.parse(String(worker.stdin.write.mock.calls[1]?.[0])) as {
      id: string;
    };
    consume(JSON.stringify({
      jsonrpc: "2.0",
      id: second.id,
      result: { name: "workspace" }
    }));
    await expect(interactive).resolves.toEqual({ name: "workspace" });
    expect(worker.kill).not.toHaveBeenCalled();
    await supervisor.stop();
  });

  it("does not queue optional background cognition behind foreground work", async () => {
    const worker = new FakeWorker();
    const supervisor = supervisorWith(worker);
    const foreground = supervisor.request<{ done: boolean }>(
      "create",
      {},
      60_000
    );
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());

    await expect(
      supervisor.request("idle_cycle", {}, 60_000, undefined, "background")
    ).rejects.toBeInstanceOf(BackgroundRequestDeferredError);
    expect(worker.stdin.write).toHaveBeenCalledOnce();

    const written = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as {
      id: string;
    };
    (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine(JSON.stringify({
      jsonrpc: "2.0",
      id: written.id,
      result: { done: true }
    }));
    await expect(foreground).resolves.toEqual({ done: true });
    await supervisor.stop();
  });

  it("preempts noncooperative background work for a foreground Build", async () => {
    const worker = new FakeWorker();
    const replacement = new FakeWorker();
    const supervisor = supervisorWith(worker);
    vi.spyOn(
      supervisor as unknown as { startCandidates(): Promise<boolean> },
      "startCandidates"
    ).mockImplementation(async () => {
      (
        supervisor as unknown as {
          child: ChildProcessWithoutNullStreams;
        }
      ).child = replacement as unknown as ChildProcessWithoutNullStreams;
      return true;
    });

    const background = supervisor
      .request("create", {}, 60_000, undefined, "background")
      .catch((error: unknown) => error);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());

    const build = supervisor.request<{ built: boolean }>("create", {}, 60_000);
    await vi.waitFor(() => expect(worker.kill).toHaveBeenCalledOnce());
    await vi.waitFor(() => expect(replacement.stdin.write).toHaveBeenCalledOnce());
    expect(await background).toBeInstanceOf(BackgroundRequestDeferredError);

    const written = JSON.parse(
      String(replacement.stdin.write.mock.calls[0]?.[0])
    ) as { id: string };
    (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine(JSON.stringify({
      jsonrpc: "2.0",
      id: written.id,
      result: { built: true }
    }));
    await expect(build).resolves.toEqual({ built: true });
    await supervisor.stop();
  });

  it("can claim foreground before a same-brain repository lock is available", async () => {
    const worker = new FakeWorker();
    const replacement = new FakeWorker();
    const supervisor = supervisorWith(worker);
    vi.spyOn(
      supervisor as unknown as { startCandidates(): Promise<boolean> },
      "startCandidates"
    ).mockImplementation(async () => {
      (
        supervisor as unknown as { child: ChildProcessWithoutNullStreams }
      ).child = replacement as unknown as ChildProcessWithoutNullStreams;
      return true;
    });
    const background = supervisor
      .request("create", {}, 20, undefined, "background")
      .catch((error: unknown) => error);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());

    await supervisor.claimForeground();

    expect(worker.kill).toHaveBeenCalledOnce();
    expect(await background).toBeInstanceOf(BackgroundRequestDeferredError);
    expect(replacement.stdin.write).not.toHaveBeenCalled();
    await (
      supervisor as unknown as { terminateChild(): Promise<void> }
    ).terminateChild();
  });

  it("delivers only correlated, strictly ordered stream notifications", async () => {
    const worker = new FakeWorker();
    const supervisor = supervisorWith(worker);
    const received: number[] = [];
    const request = supervisor.requestStream<{ done: boolean }>(
      "chat",
      { brainId: "brain-stream" },
      (event) => received.push(event.sequence!),
      60_000,
      undefined,
      "turn-stream"
    );
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const written = JSON.parse(
      String(worker.stdin.write.mock.calls[0]?.[0])
    ) as { id: string; params: { streamId: string } };
    expect(written.params.streamId).toBe("turn-stream");

    const consume = (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine.bind(supervisor);
    const notification = (
      streamId: string,
      sequence: number
    ): void => consume(JSON.stringify({
      jsonrpc: "2.0",
      method: "event",
      params: {
        type: "chat-token",
        brainId: "brain-stream",
        streamId,
        sequence,
        data: { delta: String(sequence) }
      }
    }));
    notification("another-turn", 0);
    notification("turn-stream", 0);
    notification("turn-stream", 0);
    notification("turn-stream", 2);
    notification("turn-stream", 1);
    consume(JSON.stringify({
      jsonrpc: "2.0",
      id: written.id,
      result: { done: true }
    }));

    await expect(request).resolves.toEqual({ done: true });
    expect(received).toEqual([0, 2]);
    await supervisor.stop();
  });

  it("keeps copied stream IDs brain-scoped and contains observer failures until the owned receipt", async () => {
    const worker = new FakeWorker(), supervisor = supervisorWith(worker), observed: number[] = [];
    const request = supervisor.requestStream("chat", { brainId: "copy" }, event => {
      observed.push(event.sequence!); throw new Error("Invalid owned presentation");
    }, 60_000, undefined, "shared-native-turn");
    const rejected = request.catch(error => error);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    supervisor.emit("event", { type: "chat-token", brainId: "original", streamId: "shared-native-turn", sequence: 100, data: { delta: "foreign" } });
    expect(() => supervisor.emit("event", { type: "chat-token", brainId: "copy", streamId: "shared-native-turn", sequence: 0, data: { delta: "owned" } })).not.toThrow();
    supervisor.emit("event", { type: "chat-token", brainId: "copy", streamId: "shared-native-turn", sequence: 1, data: { delta: "later" } });
    expect(observed).toEqual([0]); expect(worker.kill).not.toHaveBeenCalled();
    const sent = JSON.parse(String(worker.stdin.write.mock.calls[0]![0]));
    (supervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({ jsonrpc: "2.0", id: sent.id, result: { committed: true } }));
    expect(await rejected).toMatchObject({ message: "Invalid owned presentation" });
    await supervisor.stop();
  });

  it("shows the bounded measured-memory reason for transport and native resource pauses", async () => {
    const worker = new FakeWorker(), supervisor = supervisorWith(worker);
    const reason = "managed process family residency unavailable (process-observation; OSError); admission must pause";
    for (const [code, key] of [[-32010, "status"], [-32020, "resourcePause"]] as const) {
      const result = supervisor.request("health", {}, 60_000).catch(error => error);
      await vi.waitFor(() => expect(worker.stdin.write.mock.calls.length).toBeGreaterThan(0));
      const written = JSON.parse(String(worker.stdin.write.mock.calls.at(-1)?.[0])) as { id: string };
      (supervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({
        jsonrpc: "2.0", id: written.id, error: { code, message: "request allocation waits for selected RAM budget",
          data: { [key]: { managedMemoryError: reason } } }
      }));
      const error = await result;
      expect(error).toBeInstanceOf(EngineRequestError);
      if (!(error instanceof EngineRequestError)) throw error;
      expect(error.message).toContain(reason);
      worker.stdin.write.mockClear();
    }
    await supervisor.stop();
  });

  it("uses only request-correlated traceback data for an RPC failure", async () => {
    const worker = new FakeWorker();
    const supervisor = supervisorWith(worker);
    (
      supervisor as unknown as { recentStderr: string[] }
    ).recentStderr = ["stale warning from an earlier request"];
    const request = supervisor.request("chat", {}, 60_000);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const written = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as {
      id: string;
    };
    (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine(JSON.stringify({
      jsonrpc: "2.0",
      id: written.id,
      error: {
        code: -32000,
        message: "RuntimeError: exact failure",
        data: { traceback: "Traceback (most recent call last):\nexact sentinel" }
      }
    }));

    const error = await request.catch((value: unknown) => value);
    expect(error).toBeInstanceOf(EngineRequestError);
    expect(error).toMatchObject({
      code: -32000,
      data: {
        traceback: "Traceback (most recent call last):\nexact sentinel"
      }
    });
    expect((error as Error).message).toMatch(/exact sentinel/);
    expect((error as Error).message).not.toMatch(/stale warning/);
    await supervisor.stop();
  });

  it("waits for an exited worker to close before starting a replacement", async () => {
    const worker = new FakeWorker();
    const supervisor = supervisorWith(worker);
    const diagnostics: string[] = [];
    supervisor.on("diagnostic", (value) => diagnostics.push(String(value)));
    let resolveClosed!: () => void;
    const lifecycle = {
      child: worker as unknown as ChildProcessWithoutNullStreams,
      closed: new Promise<void>((resolve) => {
        resolveClosed = resolve;
      }),
      resolveClosed,
      stdoutBuffer: "",
      stdoutListener: vi.fn(),
      stderrListener: vi.fn(),
      stderr: ["complete old-worker diagnostic"],
      settled: false
    };
    (
      supervisor as unknown as { lifecycle: typeof lifecycle }
    ).lifecycle = lifecycle;
    const startCandidates = vi
      .spyOn(
        supervisor as unknown as { startCandidates(): Promise<boolean> },
        "startCandidates"
      )
      .mockResolvedValue(false);
    const oldRequest = supervisor.request(
      "old-request",
      {},
      ENGINE_REQUEST_NO_DEADLINE
    );
    const oldRejection = oldRequest.catch((error: unknown) => error);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());

    worker.exitCode = 9;
    worker.emit("exit", 9, null);
    const replacement = supervisor.start();
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(startCandidates).not.toHaveBeenCalled();

    (
      supervisor as unknown as {
        handleClose(
          state: typeof lifecycle,
          code: number | null,
          signal: NodeJS.Signals | null
        ): void;
      }
    ).handleClose(lifecycle, 9, null);

    await expect(oldRejection).resolves.toEqual(
      expect.objectContaining({
        message: expect.stringMatching(/complete old-worker diagnostic/)
      })
    );
    await expect(replacement).resolves.toBe(false);
    expect(startCandidates).toHaveBeenCalledOnce();
    expect(diagnostics).toHaveLength(1);
    expect(diagnostics[0]).toContain("complete old-worker diagnostic");
  });

  it("forces a missing close lifecycle to settle before replacement", async () => {
    vi.useFakeTimers();
    try {
      const worker = new FakeWorker();
      worker.kill.mockImplementation(() => {
        worker.killed = true;
        queueMicrotask(() => {
          worker.exitCode = 137;
          worker.emit("exit", 137, "SIGKILL");
        });
        return true;
      });
      const supervisor = supervisorWith(worker);
      let resolveClosed!: () => void;
      const lifecycle = {
        child: worker as unknown as ChildProcessWithoutNullStreams,
        closed: new Promise<void>((resolve) => {
          resolveClosed = resolve;
        }),
        resolveClosed,
        stdoutBuffer: "old partial JSON",
        stdoutListener: vi.fn(),
        stderrListener: vi.fn(),
        stderr: [],
        settled: false
      };
      (
        supervisor as unknown as { lifecycle: typeof lifecycle }
      ).lifecycle = lifecycle;
      const startCandidates = vi
        .spyOn(
          supervisor as unknown as { startCandidates(): Promise<boolean> },
          "startCandidates"
        )
        .mockResolvedValue(false);

      const termination = (
        supervisor as unknown as { terminateChild(): Promise<void> }
      ).terminateChild();
      const replacement = supervisor.start();
      await vi.advanceTimersByTimeAsync(3_100);

      await expect(termination).resolves.toBeUndefined();
      await expect(replacement).resolves.toBe(false);
      expect(lifecycle.settled).toBe(true);
      expect(startCandidates).toHaveBeenCalledOnce();
    } finally {
      vi.useRealTimers();
    }
  });

  it("escalates an in-flight graceful stop for an exact request cancel", async () => {
    const worker = new FakeWorker();
    const supervisor = supervisorWith(worker);
    const internal = supervisor as unknown as {
      terminateChild(force?: boolean): Promise<void>;
    };

    const graceful = internal.terminateChild();
    const forced = internal.terminateChild(true);

    expect(forced).toBe(graceful);
    expect(worker.kill.mock.calls).toEqual([[], ["SIGKILL"]]);
    await forced;
  });

  it("labels chat queued behind evolution and cancels only that queued turn", async () => {
    const worker = new FakeWorker();
    const supervisor = supervisorWith(worker);
    const evolutionTransitions: EngineActivityTransition[] = [];
    const chatTransitions: EngineActivityTransition[] = [];
    const evolution = supervisor.request<{ ready: boolean }>(
      "evolution.propose",
      { brainId: "brain-owned", jobId: "evolution-run" },
      ENGINE_REQUEST_NO_DEADLINE,
      undefined,
      "foreground",
      {
        requestId: "evolution-run",
        owner: "evolution",
        label: "Neural evolution",
        brainId: "brain-owned",
        jobId: "evolution-run",
        onTransition: (event) => evolutionTransitions.push(event)
      }
    );
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());

    const chat = supervisor.request(
      "load",
      { brainId: "brain-owned" },
      ENGINE_REQUEST_NO_DEADLINE,
      undefined,
      "foreground",
      {
        requestId: "chat-turn",
        owner: "chat",
        label: "Chat response",
        brainId: "brain-owned",
        turnId: "chat-turn",
        onTransition: (event) => chatTransitions.push(event)
      }
    );
    const chatResult = chat.catch((error: unknown) => error);
    await vi.waitFor(() => expect(chatTransitions).toContainEqual(
      expect.objectContaining({
        requestId: "chat-turn",
        state: "queued",
        queuePosition: 1,
        queuedBehind: expect.objectContaining({
          requestId: "evolution-run",
          owner: "evolution",
          label: "Neural evolution",
          jobId: "evolution-run"
        })
      })
    ));

    await expect(supervisor.cancelRequest("chat-turn")).resolves.toEqual({
      requestId: "chat-turn",
      acknowledged: true,
      phase: "queued",
      workerTerminationAcknowledged: false
    });
    await expect(chatResult).resolves.toEqual(
      expect.objectContaining({ message: expect.stringMatching(/cancelled/i) })
    );
    expect(worker.kill).not.toHaveBeenCalled();
    expect(worker.stdin.write).toHaveBeenCalledOnce();

    const request = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as {
      id: string;
    };
    (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine(JSON.stringify({
      jsonrpc: "2.0",
      id: request.id,
      result: { ready: true }
    }));
    await expect(evolution).resolves.toEqual({ ready: true });
    expect(evolutionTransitions).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ state: "running", requestId: "evolution-run" }),
        expect.objectContaining({ state: "complete", requestId: "evolution-run" })
      ])
    );
    await supervisor.stop();
  });

  it("acknowledges active cancellation only after the busy worker PID exits", async () => {
    const child = spawn(process.execPath, ["-e", "while (true) {}"], {
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true,
      shell: false
    });
    await new Promise<void>((resolveSpawn, rejectSpawn) => {
      child.once("spawn", resolveSpawn);
      child.once("error", rejectSpawn);
    });
    const pid = child.pid!;
    const supervisor = new EngineSupervisor({ appPath: process.cwd() });
    (
      supervisor as unknown as { child: ChildProcessWithoutNullStreams }
    ).child = child;
    const request = supervisor.request(
      "evolution.propose",
      { brainId: "brain-cpu", jobId: "evolution-cpu" },
      ENGINE_REQUEST_NO_DEADLINE,
      undefined,
      "foreground",
      {
        requestId: "evolution-cpu",
        owner: "evolution",
        label: "Neural evolution",
        brainId: "brain-cpu",
        jobId: "evolution-cpu"
      }
    );
    const result = request.catch((error: unknown) => error);
    try {
      await new Promise<void>((resolveTurn) => setImmediate(resolveTurn));
      await expect(supervisor.cancelRequest("evolution-cpu")).resolves.toEqual({
        requestId: "evolution-cpu",
        acknowledged: true,
        phase: "running",
        workerTerminationAcknowledged: true
      });
      await expect(result).resolves.toEqual(
        expect.objectContaining({ message: expect.stringMatching(/cancelled/i) })
      );
      expect(() => process.kill(pid, 0)).toThrow();
    } finally {
      if (child.exitCode === null && child.signalCode === null) child.kill("SIGKILL");
      await supervisor.stop();
    }
  });

  it("does not acknowledge cancellation when the worker never confirms exit", async () => {
    vi.useFakeTimers();
    try {
      const worker = new FakeWorker();
      worker.kill.mockImplementation(() => true);
      const supervisor = supervisorWith(worker);
      const transitions: EngineActivityTransition[] = [];
      const request = supervisor.request(
        "evolution.propose",
        { brainId: "brain-unacked", jobId: "unacked-run" },
        ENGINE_REQUEST_NO_DEADLINE,
        undefined,
        "foreground",
        {
          requestId: "unacked-run",
          owner: "evolution",
          label: "Neural evolution",
          onTransition: (event) => transitions.push(event)
        }
      );
      const result = request.catch((error: unknown) => error);
      await vi.advanceTimersByTimeAsync(0);
      const cancellation = supervisor.cancelRequest("unacked-run");
      await vi.advanceTimersByTimeAsync(1_300);

      await expect(cancellation).resolves.toEqual({
        requestId: "unacked-run",
        acknowledged: false,
        phase: "running",
        workerTerminationAcknowledged: false
      });
      await expect(result).resolves.toEqual(
        expect.objectContaining({ message: expect.stringMatching(/not acknowledged/i) })
      );
      expect(transitions.at(-1)).toMatchObject({
        state: "failed",
        cancellationPhase: "running",
        workerTerminationAcknowledged: false
      });
      await expect(supervisor.start()).rejects.toThrow(/will not be started/i);
    } finally {
      vi.useRealTimers();
    }
  });

  it("force-stops a stalled cold load after a short grace without cancelling queued work", async () => {
    vi.useFakeTimers();
    try {
      const coldWorker = new FakeWorker();
      const replacement = new FakeWorker();
      const sendSignal = vi.fn();
      const supervisor = new EngineSupervisor({ appPath: process.cwd(), sendSignal });
      const internal = supervisor as unknown as {
        child: ChildProcessWithoutNullStreams;
        startCandidates(): Promise<boolean>;
        consumeLine(line: string): void;
      };
      internal.child = coldWorker as unknown as ChildProcessWithoutNullStreams;
      vi.spyOn(internal, "startCandidates").mockImplementation(async () => {
        internal.child = replacement as unknown as ChildProcessWithoutNullStreams;
        return true;
      });
      const transitions: EngineActivityTransition[] = [];
      const load = supervisor.request(
        "load",
        { brainId: "brain-cold" },
        ENGINE_REQUEST_NO_DEADLINE,
        undefined,
        "foreground",
        {
          requestId: "cold-load",
          owner: "chat",
          label: "Chat response",
          brainId: "brain-cold",
          turnId: "cold-load",
          onTransition: (event) => transitions.push(event)
        }
      );
      const loadResult = load.catch((error: unknown) => error);
      await vi.advanceTimersByTimeAsync(0);
      expect(coldWorker.stdin.write).toHaveBeenCalledOnce();

      const queued = supervisor.request<{ ready: boolean }>(
        "health",
        {},
        ENGINE_REQUEST_NO_DEADLINE,
        undefined,
        "foreground",
        { requestId: "unrelated", owner: "system", label: "Health check" }
      );
      await vi.advanceTimersByTimeAsync(0);
      expect(replacement.stdin.write).not.toHaveBeenCalled();

      const cancellation = supervisor.cancelRequest("cold-load");
      await vi.advanceTimersByTimeAsync(4_999);
      expect(sendSignal).toHaveBeenCalledWith(4242, interruptSignal);
      expect(coldWorker.kill).not.toHaveBeenCalled();
      await vi.advanceTimersByTimeAsync(1);
      await expect(cancellation).resolves.toEqual({
        requestId: "cold-load",
        acknowledged: true,
        phase: "running",
        workerTerminationAcknowledged: true
      });
      await expect(loadResult).resolves.toEqual(
        expect.objectContaining({ message: expect.stringMatching(/cancelled/i) })
      );
      expect(coldWorker.kill).toHaveBeenCalledWith("SIGKILL");
      expect(transitions.at(-1)).toMatchObject({
        state: "cancelled",
        workerTerminationAcknowledged: true
      });

      await vi.advanceTimersByTimeAsync(0);
      expect(replacement.stdin.write).toHaveBeenCalledOnce();
      const request = JSON.parse(String(replacement.stdin.write.mock.calls[0]?.[0])) as {
        id: string;
      };
      internal.consumeLine(JSON.stringify({
        jsonrpc: "2.0",
        id: request.id,
        result: { ready: true }
      }));
      await expect(queued).resolves.toEqual({ ready: true });
      expect(replacement.kill).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it.each([false, true])(
    "force-stops a chat with no tokens or commit phase (action event: %s)",
    async (emitAction) => {
      vi.useFakeTimers();
      try {
        const worker = new FakeWorker();
        const sendSignal = vi.fn();
        const supervisor = new EngineSupervisor({ appPath: process.cwd(), sendSignal });
        const internal = supervisor as unknown as {
          child: ChildProcessWithoutNullStreams;
          consumeLine(line: string): void;
        };
        internal.child = worker as unknown as ChildProcessWithoutNullStreams;
        const chat = supervisor.requestStream(
          "chat",
          { brainId: "brain-cold-foundation" },
          vi.fn(),
          ENGINE_REQUEST_NO_DEADLINE,
          undefined,
          "turn-before-output",
          "foreground",
          {
            requestId: "turn-before-output",
            owner: "chat",
            label: "Chat response",
            brainId: "brain-cold-foundation",
            turnId: "turn-before-output"
          }
        );
        const chatResult = chat.catch((error: unknown) => error);
        await vi.advanceTimersByTimeAsync(0);
        expect(worker.stdin.write).toHaveBeenCalledOnce();

        const cancellation = supervisor.cancelRequest("turn-before-output");
        if (emitAction) {
          // Action proposals precede speech and do not commit fast experience.
          internal.consumeLine(JSON.stringify({
            jsonrpc: "2.0",
            method: "event",
            params: {
              type: "chat-action",
              brainId: "brain-cold-foundation",
              streamId: "turn-before-output",
              sequence: 0,
              data: { action: { kind: "ponder" } }
            }
          }));
        }
        await vi.advanceTimersByTimeAsync(4_999);
        expect(sendSignal).toHaveBeenCalledWith(4242, interruptSignal);
        expect(worker.kill).not.toHaveBeenCalled();
        await vi.advanceTimersByTimeAsync(1);
        await expect(cancellation).resolves.toEqual({
          requestId: "turn-before-output",
          acknowledged: true,
          phase: "running",
          workerTerminationAcknowledged: true
        });
        await expect(chatResult).resolves.toEqual(
          expect.objectContaining({ message: expect.stringMatching(/cancelled/i) })
        );
        expect(worker.kill).toHaveBeenCalledWith("SIGKILL");
      } finally {
        vi.useRealTimers();
      }
    }
  );

  it.each(["chat-token", "chat-phase"])(
    "keeps cooperative cancellation after correlated %s activity arrives",
    async (eventType) => {
      vi.useFakeTimers();
      try {
        const worker = new FakeWorker();
        const sendSignal = vi.fn();
        const supervisor = new EngineSupervisor({ appPath: process.cwd(), sendSignal });
        const internal = supervisor as unknown as {
          child: ChildProcessWithoutNullStreams;
          consumeLine(line: string): void;
        };
        internal.child = worker as unknown as ChildProcessWithoutNullStreams;
        const chat = supervisor.requestStream(
          "chat",
          { brainId: "brain-visible" },
          vi.fn(),
          ENGINE_REQUEST_NO_DEADLINE,
          undefined,
          "turn-visible",
          "foreground",
          {
            requestId: "turn-visible",
            owner: "chat",
            label: "Chat response",
            brainId: "brain-visible",
            turnId: "turn-visible"
          }
        );
        const chatResult = chat.catch((error: unknown) => error);
        await vi.advanceTimersByTimeAsync(0);
        const request = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as {
          id: string;
        };

        const cancellation = supervisor.cancelRequest("turn-visible");
        internal.consumeLine(JSON.stringify({
          jsonrpc: "2.0",
          method: "event",
          params: {
            type: eventType,
            brainId: "brain-visible",
            streamId: "turn-visible",
            sequence: 0,
            data: eventType === "chat-token"
              ? { delta: "A" }
              : {
                  phase: "reply-complete-learning",
                  replyComplete: true,
                  turnCommitted: false,
                  learning: true,
                  saving: true
                }
          }
        }));
        await vi.advanceTimersByTimeAsync(5_000);
        expect(sendSignal).toHaveBeenCalledWith(4242, interruptSignal);
        expect(worker.kill).not.toHaveBeenCalled();

        internal.consumeLine(JSON.stringify({
          jsonrpc: "2.0",
          id: request.id,
          error: {
            code: -32800,
            message: "chat generation was cancelled",
            data: { cancelled: true, safeBoundary: true }
          }
        }));
        await expect(chatResult).resolves.toBeInstanceOf(EngineRequestError);
        await expect(cancellation).resolves.toEqual({
          requestId: "turn-visible",
          acknowledged: true,
          phase: "running",
          workerTerminationAcknowledged: false
        });
        expect(worker.kill).not.toHaveBeenCalled();
      } finally {
        vi.useRealTimers();
      }
    }
  );

  it("cooperatively cancels chat at a safe boundary and reuses the same warm worker", async () => {
    const worker = new FakeWorker();
    const sendSignal = vi.fn();
    const supervisor = new EngineSupervisor({
      appPath: process.cwd(),
      sendSignal
    });
    (
      supervisor as unknown as { child: ChildProcessWithoutNullStreams }
    ).child = worker as unknown as ChildProcessWithoutNullStreams;
    const chat = supervisor.request(
      "chat",
      { brainId: "warm-brain", streamId: "warm-turn" },
      ENGINE_REQUEST_NO_DEADLINE,
      undefined,
      "foreground",
      {
        requestId: "warm-turn",
        owner: "chat",
        label: "Chat response",
        brainId: "warm-brain",
        turnId: "warm-turn"
      }
    );
    const chatResult = chat.catch((error: unknown) => error);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const written = JSON.parse(
      String(worker.stdin.write.mock.calls[0]?.[0])
    ) as { id: string };

    const cancellation = supervisor.cancelRequest("warm-turn");
    await vi.waitFor(() => expect(sendSignal).toHaveBeenCalledWith(4242, interruptSignal));
    expect(worker.kill).not.toHaveBeenCalled();
    (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine(JSON.stringify({
      jsonrpc: "2.0",
      id: written.id,
      error: {
        code: -32800,
        message: "chat generation was cancelled",
        data: { cancelled: true, safeBoundary: true }
      }
    }));

    await expect(chatResult).resolves.toBeInstanceOf(EngineRequestError);
    await expect(cancellation).resolves.toEqual({
      requestId: "warm-turn",
      acknowledged: true,
      phase: "running",
      workerTerminationAcknowledged: false
    });
    expect(supervisor.pid).toBe(4242);
    expect(worker.kill).not.toHaveBeenCalled();

    const health = supervisor.request<{ ready: boolean }>("health", {}, 5_000);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(2));
    const next = JSON.parse(
      String(worker.stdin.write.mock.calls[1]?.[0])
    ) as { id: string };
    (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine(JSON.stringify({
      jsonrpc: "2.0",
      id: next.id,
      result: { ready: true }
    }));
    await expect(health).resolves.toEqual({ ready: true });
    expect(supervisor.pid).toBe(4242);
    await supervisor.stop();
  });

  it.each(["consolidate_chat_learning", "hardware_projection_profile", "idle_cycle"] as const)("preempts optional %s cooperatively without replacing the warm worker", async (method) => {
    const worker = new FakeWorker();
    const sendSignal = vi.fn();
    const supervisor = new EngineSupervisor({
      appPath: process.cwd(),
      sendSignal
    });
    (
      supervisor as unknown as { child: ChildProcessWithoutNullStreams }
    ).child = worker as unknown as ChildProcessWithoutNullStreams;
    const replay = supervisor.request(
      method,
      method === "hardware_projection_profile"
        ? { device: "cpu", hardwareTier: "personal", ramBudgetBytes: 8 * 1024 ** 3 }
        : { brainId: "warm-brain", jobId: "slow-turn" },
      ENGINE_REQUEST_NO_DEADLINE,
      undefined,
      "background"
    );
    const replayResult = replay.catch((error: unknown) => error);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const replayRequest = JSON.parse(
      String(worker.stdin.write.mock.calls[0]?.[0])
    ) as { id: string };

    const foreground = supervisor.request<{ loaded: boolean }>(
      "load",
      { brainId: "warm-brain" },
      60_000
    );
    await vi.waitFor(() => expect(sendSignal).toHaveBeenCalledWith(4242, interruptSignal));
    expect(worker.kill).not.toHaveBeenCalled();
    (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine(JSON.stringify({
      jsonrpc: "2.0",
      id: replayRequest.id,
      error: {
        code: -32800,
        message: "optional background work was cancelled",
        data: { cancelled: true, safeBoundary: true }
      }
    }));
    await expect(replayResult).resolves.toBeInstanceOf(
      BackgroundRequestDeferredError
    );
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledTimes(2));
    const loadRequest = JSON.parse(
      String(worker.stdin.write.mock.calls[1]?.[0])
    ) as { id: string };
    (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine(JSON.stringify({
      jsonrpc: "2.0",
      id: loadRequest.id,
      result: { loaded: true }
    }));
    await expect(foreground).resolves.toEqual({ loaded: true });
    expect(supervisor.pid).toBe(4242);
    expect(worker.kill).not.toHaveBeenCalled();
    await supervisor.stop();
  });

  it("keeps an idle suspension owner alive beyond the diagnostic grace period", async () => {
    vi.useFakeTimers();
    const worker = new FakeWorker();
    const sendSignal = vi.fn();
    const supervisor = new EngineSupervisor({ appPath: process.cwd(), sendSignal });
    (supervisor as unknown as { child: ChildProcessWithoutNullStreams }).child =
      worker as unknown as ChildProcessWithoutNullStreams;
    const diagnostic = vi.fn();
    supervisor.on("diagnostic", diagnostic);
    let settled = false;
    try {
      const request = supervisor.request("idle_cycle", { brainId: "idle-brain" },
        ENGINE_REQUEST_NO_DEADLINE, undefined, "background").catch(error => error)
        .then(result => { settled = true; return result; });
      await vi.advanceTimersByTimeAsync(0);
      expect(worker.stdin.write).toHaveBeenCalledOnce();
      expect(supervisor.cancelBackgroundRequest("idle-brain", "idle_cycle")).toBe(true);
      expect(sendSignal).toHaveBeenCalledWith(4242, interruptSignal);
      await vi.advanceTimersByTimeAsync(24 * 60 * 60 * 1_000);
      expect(diagnostic).toHaveBeenCalledWith(expect.stringContaining("Idle cognition is still settling"));
      expect(worker.kill).not.toHaveBeenCalled();
      expect(settled).toBe(false);
      const written = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as { id: string };
      (supervisor as unknown as { consumeLine(line: string): void }).consumeLine(JSON.stringify({
        jsonrpc: "2.0", id: written.id,
        error: { code: -32800, message: "idle speech saved", data: { cancelled: true, safeBoundary: true } }
      }));
      await expect(request).resolves.toBeInstanceOf(BackgroundRequestDeferredError);
      expect(supervisor.pid).toBe(4242);
      expect(worker.kill).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
      await supervisor.stop();
    }
  });

  it("pauses only the selected brain's active background replay without waiting for its RPC", async () => {
    const worker = new FakeWorker();
    const sendSignal = vi.fn();
    const supervisor = new EngineSupervisor({ appPath: process.cwd(), sendSignal });
    (
      supervisor as unknown as { child: ChildProcessWithoutNullStreams }
    ).child = worker as unknown as ChildProcessWithoutNullStreams;
    const replay = supervisor.request(
      "consolidate_chat_learning",
      { brainId: "selected-brain" },
      ENGINE_REQUEST_NO_DEADLINE,
      undefined,
      "background"
    ).catch((error: unknown) => error);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    expect(supervisor.cancelBackgroundRequest("other-brain", "consolidate_chat_learning"))
      .toBe(false);
    expect(supervisor.cancelBackgroundRequest("selected-brain", "consolidate_chat_learning"))
      .toBe(true);
    expect(sendSignal).toHaveBeenCalledWith(4242, interruptSignal);
    expect(worker.kill).not.toHaveBeenCalled();
    const request = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0])) as { id: string };
    (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine(JSON.stringify({
      jsonrpc: "2.0",
      id: request.id,
      error: { code: -32800, message: "background chat learning was cancelled" }
    }));
    await expect(replay).resolves.toBeInstanceOf(BackgroundRequestDeferredError);
    expect(worker.kill).not.toHaveBeenCalled();
    await supervisor.stop();
  });

  it("restarts a clean worker for an unrelated request queued behind a cancelled owner", async () => {
    const worker = new FakeWorker();
    const replacement = new FakeWorker();
    const supervisor = supervisorWith(worker);
    vi.spyOn(
      supervisor as unknown as { startCandidates(): Promise<boolean> },
      "startCandidates"
    ).mockImplementation(async () => {
      (
        supervisor as unknown as { child: ChildProcessWithoutNullStreams }
      ).child = replacement as unknown as ChildProcessWithoutNullStreams;
      return true;
    });
    const evolution = supervisor.request(
      "evolution.propose",
      { brainId: "brain-restart", jobId: "restart-evolution" },
      ENGINE_REQUEST_NO_DEADLINE,
      undefined,
      "foreground",
      {
        requestId: "restart-evolution",
        owner: "evolution",
        label: "Neural evolution"
      }
    );
    const evolutionResult = evolution.catch((error: unknown) => error);
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const training = supervisor.request<{ trained: boolean }>(
      "train",
      { brainId: "brain-restart", jobId: "unrelated-training" },
      ENGINE_REQUEST_NO_DEADLINE
    );

    await expect(supervisor.cancelRequest("restart-evolution")).resolves.toMatchObject({
      acknowledged: true,
      phase: "running",
      workerTerminationAcknowledged: true
    });
    await expect(evolutionResult).resolves.toEqual(
      expect.objectContaining({ message: expect.stringMatching(/cancelled/i) })
    );
    await vi.waitFor(() => expect(replacement.stdin.write).toHaveBeenCalledOnce());
    const replacementRequest = JSON.parse(
      String(replacement.stdin.write.mock.calls[0]?.[0])
    ) as { id: string };
    (
      supervisor as unknown as { consumeLine(line: string): void }
    ).consumeLine(JSON.stringify({
      jsonrpc: "2.0",
      id: replacementRequest.id,
      result: { trained: true }
    }));

    await expect(training).resolves.toEqual({ trained: true });
    expect(replacement.kill).not.toHaveBeenCalled();
    await supervisor.stop();
  });
});

describe("Connected Mini rebind stage transport", () => {
  it("dispatches only its stage command, with a bound one-shot callback and acceleration off", async () => {
    const worker = new FakeWorker(), readAccelerationEnabled = vi.fn(async () => true);
    const supervisor = new EngineSupervisor({ appPath: process.cwd(), memoryOwnerMode: "brain-worker-family", memoryOwnerBrainId: "fresh-mini",
      readAccelerationEnabled }, "mini-rebind-stage");
    const transport = supervisor as unknown as { child: ChildProcessWithoutNullStreams; consumeLine(line: string): void };
    transport.child = worker as unknown as ChildProcessWithoutNullStreams;
    const backend = vi.fn(async () => ({}));
    supervisor.setTrustedBackendRequestProvider(backend);
    const params = { brainId: "fresh-mini", storagePath: `${process.cwd()}/.connected-mini-import-fixture/rebound/fresh-mini` };
    await expect(supervisor.request("load", params)).rejects.toThrow(/stage-only/i);
    await expect(supervisor.request("stage_mini_connected_pair_rebind", params)).rejects.toThrow(/one-shot|rebind transport/i);
    const retired = vi.fn(), prepare = vi.fn(async (wire: import("../src/main/engineSupervisor").ConnectedMiniLoadWire) => {
      expect(worker.stdin.write).not.toHaveBeenCalled();
      expect(wire.request).toEqual({ brainId: params.brainId, storageDirectory: params.storagePath, requestId: "exact-stage-rebind" });
      wire.requireCurrentBoundWire(worker.pid, wire.request);
      return retired;
    });
    const request = supervisor.request("stage_mini_connected_pair_rebind", params, 3_000, undefined, "foreground", {
      brainId: params.brainId, requestId: "exact-stage-rebind", owner: "system", label: "Rebind connected Mini", beforeMiniConnectedRebind: prepare
    });
    await vi.waitFor(() => expect(worker.stdin.write).toHaveBeenCalledOnce());
    const frame = JSON.parse(String(worker.stdin.write.mock.calls[0]?.[0]));
    expect(frame).toMatchObject({ id: "exact-stage-rebind", method: "stage_mini_connected_pair_rebind", accelerationEnabled: false, params });
    expect(readAccelerationEnabled).not.toHaveBeenCalled();
    expect(backend).not.toHaveBeenCalled();
    transport.consumeLine(JSON.stringify({ jsonrpc: "2.0", id: frame.id, result: true }));
    await expect(request).resolves.toBe(true);
    expect(retired).toHaveBeenCalledOnce();
    await supervisor.stop();
  });

  it("refuses rebind from an ordinary neural supervisor without opening a child", async () => {
    const engine = new EngineSupervisor({ appPath: "/no-worker-here", memoryOwnerMode: "brain-worker-family", memoryOwnerBrainId: "fresh-mini" });
    const prepare = vi.fn(async () => vi.fn());
    await expect(engine.request("stage_mini_connected_pair_rebind", { brainId: "fresh-mini", storagePath: "/fixture/fresh-mini" },
      1000, undefined, "foreground", { brainId: "fresh-mini", requestId: "not-stage", owner: "system", label: "Private rebind",
        beforeMiniConnectedRebind: prepare })).rejects.toThrow(/stage-only/i);
    expect(prepare).not.toHaveBeenCalled();
    expect(engine.pid).toBeUndefined();
  });
});
