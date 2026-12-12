import { mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService, type RuntimeJobManager } from "../src/main/brainService";
import {
  BrainWriteCoordinator,
  withBrainWrite
} from "../src/main/brainWriteCoordinator";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { ToolExecutor } from "../src/main/toolExecutor";
import { FileToolService } from "../src/main/fileToolService";
import { DEFAULT_CONFIG, type ToolPermissionRecord } from "../src/shared/types";
import { loadFixtureInstance } from "./fixtures/loadedInstance";

function deferred<T = void>(): {
  promise: Promise<T>;
  resolve(value?: T): void;
  reject(error: unknown): void;
} {
  let resolve!: (value?: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = (value) => resolvePromise(value as T);
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

async function eventLoopTurn(): Promise<void> {
  await new Promise<void>((resolve) => setImmediate(resolve));
}

function uncommittedReceiptRequest() {
  return vi.fn(async (method: string, params: Record<string, unknown>) => {
    if (method !== "chat_receipt") throw new Error(`Unexpected worker method: ${method}`);
    return { format: "omni-chat-turn-receipt-query", formatVersion: 1, brainId: params.brainId,
      turnId: params.turnId, inputSha256: params.inputSha256, inferenceCount: 0,
      committed: false, turnCommitted: false };
  });
}

describe("per-brain writer coordination", () => {
  const temporaryRoots: string[] = [];

  afterEach(async () => {
    await Promise.all(
      temporaryRoots.splice(0).map((root) => rm(root, { recursive: true, force: true }))
    );
  });

  it("runs one brain FIFO and lets a successor continue after failure", async () => {
    const coordinator = new BrainWriteCoordinator();
    const firstStarted = deferred();
    const releaseFirst = deferred();
    const order: string[] = [];

    const first = coordinator.run("brain-a", async () => {
      order.push("first-start");
      firstStarted.resolve();
      await releaseFirst.promise;
      order.push("first-fail");
      throw new Error("expected writer failure");
    });
    await firstStarted.promise;
    const second = coordinator.run("brain-a", async () => {
      order.push("second");
      return "saved";
    });

    await eventLoopTurn();
    expect(order).toEqual(["first-start"]);
    releaseFirst.resolve();
    await expect(first).rejects.toThrow("expected writer failure");
    await expect(second).resolves.toBe("saved");
    expect(order).toEqual(["first-start", "first-fail", "second"]);
  });

  it("cancels a queued writer without running it or bypassing its predecessor", async () => {
    const coordinator = new BrainWriteCoordinator();
    const firstStarted = deferred();
    const releaseFirst = deferred();
    const abort = new AbortController();
    let cancelledRan = false;
    let successorRan = false;

    const first = coordinator.run("brain-a", async () => {
      firstStarted.resolve();
      await releaseFirst.promise;
    });
    await firstStarted.promise;
    const cancelled = coordinator.run(
      "brain-a",
      async () => {
        cancelledRan = true;
      },
      abort.signal
    );
    abort.abort(new Error("cancel queued writer"));
    await expect(cancelled).rejects.toThrow("cancel queued writer");

    const successor = coordinator.run("brain-a", async () => {
      successorRan = true;
    });
    await eventLoopTurn();
    expect(cancelledRan).toBe(false);
    expect(successorRan).toBe(false);

    releaseFirst.resolve();
    await Promise.all([first, successor]);
    expect(cancelledRan).toBe(false);
    expect(successorRan).toBe(true);
  });

  it("keeps an acquired writer locked until its abort-aware operation unwinds", async () => {
    const coordinator = new BrainWriteCoordinator();
    const abort = new AbortController();
    const firstStarted = deferred();
    const finishUnwind = deferred();
    let secondRan = false;

    const first = coordinator.run(
      "brain-a",
      async () => {
        firstStarted.resolve();
        await finishUnwind.promise;
        abort.signal.throwIfAborted();
      },
      abort.signal
    );
    await firstStarted.promise;
    const second = coordinator.run("brain-a", async () => {
      secondRan = true;
    });
    abort.abort(new Error("cancel active writer"));
    await eventLoopTurn();
    expect(secondRan).toBe(false);

    finishUnwind.resolve();
    await expect(first).rejects.toThrow("cancel active writer");
    await second;
    expect(secondRan).toBe(true);
  });

  it("sorts multi-brain acquisitions so opposite caller order cannot deadlock", async () => {
    const coordinator = new BrainWriteCoordinator();
    const firstStarted = deferred();
    const releaseFirst = deferred();
    const order: string[] = [];

    const first = coordinator.run(["brain-b", "brain-a"], async () => {
      order.push("first");
      firstStarted.resolve();
      await releaseFirst.promise;
    });
    await firstStarted.promise;
    const second = coordinator.run(["brain-a", "brain-b"], async () => {
      order.push("second");
    });
    await eventLoopTurn();
    expect(order).toEqual(["first"]);

    releaseFirst.resolve();
    await Promise.all([first, second]);
    expect(order).toEqual(["first", "second"]);
  });

  it("coordinates repository-direct writers through the same singleton queue", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-brain-writer-repository-"));
    temporaryRoots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Before" });
    const writerStarted = deferred();
    const releaseWriter = deferred();
    let updateFinished = false;

    const writer = withBrainWrite(repository, brain.id, async () => {
      writerStarted.resolve();
      await releaseWriter.promise;
    });
    await writerStarted.promise;
    const update = repository
      .updateConfig(brain.id, { ...brain.config, name: "After" })
      .then((value) => {
        updateFinished = true;
        return value;
      });
    await eventLoopTurn();
    expect(updateFinished).toBe(false);

    releaseWriter.resolve();
    await writer;
    await expect(update).resolves.toMatchObject({ name: "After" });
  });

  it("serializes concurrent BrainService chat commits without losing either turn", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-brain-writer-chat-"));
    temporaryRoots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "FIFO chat" });
    const firstStarted = deferred();
    const releaseFirst = deferred();
    let chatCalls = 0;
    const requestStream = vi.fn(
      async (_method: string, params: Record<string, unknown>) => {
        chatCalls += 1;
        if (chatCalls === 1) {
          firstStarted.resolve();
          await releaseFirst.promise;
        }
        return {
          text: `answer:${String(params.input)}`,
          trace: { id: `trace-${chatCalls}` },
          metrics: {}
        };
      }
    );
    const service = new BrainService(
      repository,
      {
        request: vi.fn(async () => ({})),
        requestStream
      } as unknown as EngineSupervisor
    );

    await loadFixtureInstance(service, brain.id);
    const first = service.chat(brain.id, "first turn");
    await firstStarted.promise;
    const second = service.chat(brain.id, "second turn");
    await eventLoopTurn();
    expect(requestStream).toHaveBeenCalledTimes(1);

    releaseFirst.resolve();
    await Promise.all([first, second]);
    expect((await repository.conversationPage(brain.id)).entries.flatMap(
      (entry) => entry.message ? [entry.message.content] : []
    )).toEqual([
      "first turn",
      "answer:first turn",
      "second turn",
      "answer:second turn"
    ]);
  });

  it("changes host policy immediately while a neural writer is held and rejects its stale projection", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-brain-writer-permission-"));
    temporaryRoots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Permission order" });
    const writerStarted = deferred();
    const releaseWriter = deferred();
    const service = new BrainService(
      repository,
      {
        request: vi.fn(async () => ({})),
        requestStream: vi.fn(async () => ({ text: "unused", trace: { id: "unused" } }))
      } as unknown as EngineSupervisor
    );

    const writer = withBrainWrite(repository, brain.id, async () => {
      const stale = await repository.get(brain.id);
      writerStarted.resolve();
      await releaseWriter.promise;
      stale.journal = [...(stale.journal ?? []), {
        id: "held-writer-finished",
        createdAt: new Date().toISOString(),
        kind: "system",
        summary: "Held neural checkpoint committed."
      }];
      await repository.save(stale);
    });
    await writerStarted.promise;
    let permissionFinished = false;
    const permission = service
      .setToolPermission(brain.id, "system.files", "off", "held-writer-revoke")
      .then((records) => {
        permissionFinished = true;
        return records;
      });
    let policyTimeout: ReturnType<typeof setTimeout> | undefined;
    const boundedPermission = await Promise.race([
      permission,
      new Promise<never>((_resolve, reject) => {
        policyTimeout = setTimeout(
          () => reject(new Error("Host policy waited for the neural writer.")),
          2_000
        );
      })
    ]).finally(() => {
      if (policyTimeout) clearTimeout(policyTimeout);
    });
    expect(permissionFinished).toBe(true);
    expect(boundedPermission).toEqual(
      expect.arrayContaining([expect.objectContaining({ toolId: "system.files", level: "off" })])
    );

    releaseWriter.resolve();
    await writer;
    const saved = await repository.get(brain.id);
    expect(saved.journal?.at(-1)?.id).toBe("held-writer-finished");
    expect(
      saved.toolPermissions?.find((record) => record.toolId === "system.files")?.level
    ).toBe("off");
  });

  it("keeps a durable lost-ACK request idempotent after a later revocation", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-host-policy-ack-"));
    temporaryRoots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Permission ACK" });
    const service = new BrainService(repository, {
      request: vi.fn(async () => ({})),
      requestStream: vi.fn(async () => ({ text: "", trace: { id: "unused" } }))
    } as unknown as EngineSupervisor);

    const granted = await service.setToolPermission(
      brain.id,
      "system.files",
      "full",
      "lost-ack-grant"
    );
    const grantedRevision = granted.find((record) => record.toolId === "system.files")?.revision;
    expect(grantedRevision).toBeTypeOf("number");

    const restartedRepository = new BrainRepository(join(root, "brains"));
    await restartedRepository.initialize();
    const restarted = new BrainService(restartedRepository, {
      request: vi.fn(async () => ({})),
      requestStream: vi.fn(async () => ({ text: "", trace: { id: "unused" } }))
    } as unknown as EngineSupervisor);
    const replay = await restarted.setToolPermission(
      brain.id,
      "system.files",
      "full",
      "lost-ack-grant"
    );
    expect(replay.find((record) => record.toolId === "system.files")?.revision).toBe(grantedRevision);

    await restarted.setToolPermission(brain.id, "system.files", "off", "later-revocation");
    const staleRetry = await restarted.setToolPermission(
      brain.id,
      "system.files",
      "full",
      "lost-ack-grant"
    );
    expect(staleRetry.find((record) => record.toolId === "system.files")?.level).toBe("off");
  });

  it("bootstraps first-call list and set from a validated saved non-default policy", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-host-policy-bootstrap-"));
    temporaryRoots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const makeLegacySavedPolicy = async (name: string) => {
      const brain = await repository.create({
        ...DEFAULT_CONFIG,
        name,
        idleCognition: false
      });
      brain.toolPermissions = (brain.toolPermissions ?? []).map((permission) =>
        permission.toolId === "system.files"
          ? { ...permission, level: "full" as const, updatedAt: "2026-10-01T00:00:00.000Z" }
          : permission
      );
      await writeFile(
        join(repository.brainDirectory(brain.id), "brain.json"),
        JSON.stringify(brain, null, 2)
      );
      return brain;
    };
    const listedBrain = await makeLegacySavedPolicy("First list");
    const setBrain = await makeLegacySavedPolicy("First set");
    const service = new BrainService(repository, {
      request: vi.fn(async () => ({})),
      requestStream: vi.fn(async () => ({ text: "", trace: { id: "unused" } }))
    } as unknown as EngineSupervisor);

    expect((await service.listToolPermissions(listedBrain.id)).find(
      (record) => record.toolId === "system.files"
    )?.level).toBe("full");
    const changedOtherTool = await service.setToolPermission(
      setBrain.id,
      "system.shell",
      "off",
      "first-set-other-tool"
    );
    expect(changedOtherTool.find((record) => record.toolId === "system.files")?.level).toBe("full");
    expect(changedOtherTool.find((record) => record.toolId === "system.shell")?.level).toBe("off");
  });

  it("atomically defaults a discovered tool without overwriting a concurrent user choice", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-host-policy-ensure-"));
    temporaryRoots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Permission ensure" });
    const service = new BrainService(repository, {
      request: vi.fn(async () => ({})),
      requestStream: vi.fn(async () => ({ text: "", trace: { id: "unused" } }))
    } as unknown as EngineSupervisor);

    await service.ensureToolPermission(brain.id, "mcp.example.search", "ask", "discover-first");
    const beforeOff = await repository.toolPermissionSnapshot(brain.id);
    await service.setToolPermission(brain.id, "mcp.example.search", "off", "user-off");
    const ensuredAgain = await service.ensureToolPermission(
      brain.id,
      "mcp.example.search",
      "ask",
      "discover-after-off"
    );
    expect(ensuredAgain.find((record) => record.toolId === "mcp.example.search")?.level).toBe("off");
    await expect(service.setToolPermission(
      brain.id,
      "mcp.example.search",
      "full",
      "stale-settings-view",
      beforeOff.revision
    )).rejects.toThrow(/changed since this settings view/i);
    expect((await service.listToolPermissions(brain.id)).find(
      (record) => record.toolId === "mcp.example.search"
    )?.level).toBe("off");
  });

  it("atomically reconciles inherited ceilings without reviving a newer revocation", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-host-policy-ceiling-"));
    temporaryRoots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Permission ceiling" });
    const service = new BrainService(repository, {
      request: vi.fn(async () => ({})),
      requestStream: vi.fn(async () => ({ text: "", trace: { id: "unused" } }))
    } as unknown as EngineSupervisor);

    await service.setToolPermission(brain.id, "mcp.example.search", "full", "ceiling-full");
    const inspected = await service.listToolPermissions(brain.id);
    expect(inspected.find((record) => record.toolId === "mcp.example.search")?.level).toBe("full");
    await service.setToolPermission(brain.id, "mcp.example.search", "off", "ceiling-owner-off");
    const preserved = await service.reconcileToolPermissionCeiling(
      brain.id,
      "mcp.example.search",
      "auto",
      "ceiling-stale-reconcile"
    );
    expect(preserved.find((record) => record.toolId === "mcp.example.search")?.level).toBe("off");

    await service.setToolPermission(brain.id, "mcp.example.search", "full", "ceiling-owner-full");
    const narrowed = await service.reconcileToolPermissionCeiling(
      brain.id,
      "mcp.example.search",
      "auto",
      "ceiling-current-reconcile"
    );
    expect(narrowed.find((record) => record.toolId === "mcp.example.search")?.level).toBe("auto");
    const installed = await service.reconcileToolPermissionCeiling(
      brain.id,
      "extension.example.new",
      "ask",
      "ceiling-install-default",
      "Example inherited tool"
    );
    expect(installed.find((record) => record.toolId === "extension.example.new")).toMatchObject({
      label: "Example inherited tool",
      level: "ask"
    });
  });

  it("invalidates a single-use Ask token across an Off then Ask revision", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-host-policy-token-"));
    temporaryRoots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Approval revision" });
    const service = new BrainService(repository, {
      request: vi.fn(async () => ({})),
      requestStream: vi.fn(async () => ({ text: "", trace: { id: "unused" } }))
    } as unknown as EngineSupervisor);
    const executor = new ToolExecutor(service, {
      generate: vi.fn(() => { throw new Error("Unexpected modality job."); })
    } as unknown as RuntimeJobManager);
    await service.setToolPermission(brain.id, "system.files", "ask", "token-ask-one");
    const invocation = {
      brainId: brain.id,
      toolId: "system.files",
      action: "read",
      arguments: { path: join(root, "never-dispatched.txt") }
    };
    const first = await executor.execute(invocation);
    expect(first.state).toBe("approval-required");
    await service.setToolPermission(brain.id, "system.files", "off", "token-off");
    await service.setToolPermission(brain.id, "system.files", "ask", "token-ask-two");
    const retried = await executor.execute({ ...invocation, approvalToken: first.approvalToken });
    expect(retried.state).toBe("approval-required");
    expect(retried.approvalToken).not.toBe(first.approvalToken);
  });

  it("rechecks a concurrent revocation at the final pre-dispatch boundary", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-policy-dispatch-"));
    temporaryRoots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Dispatch revocation" });
    const service = new BrainService(repository, {
      request: vi.fn(async () => ({})),
      requestStream: vi.fn(async () => ({ text: "", trace: { id: "unused" } }))
    } as unknown as EngineSupervisor);
    await service.setToolPermission(brain.id, "system.files", "full", "dispatch-full");
    const reachedBoundary = deferred();
    const releaseBoundary = deferred();
    vi.spyOn(service, "authorizeInlineImagination").mockImplementation(async () => {
      reachedBoundary.resolve();
      await releaseBoundary.promise;
    });
    const executor = new ToolExecutor(service, {
      generate: vi.fn(() => { throw new Error("Unexpected modality job."); })
    } as unknown as RuntimeJobManager);
    const dispatch = vi.spyOn(
      executor as unknown as { dispatch(...args: unknown[]): Promise<unknown> },
      "dispatch"
    );
    vi.spyOn(
      executor as unknown as { audit(...args: unknown[]): Promise<void> },
      "audit"
    ).mockResolvedValue(undefined);
    const target = join(root, "must-not-read.txt");
    await writeFile(target, "revoked before dispatch");

    const execution = executor.execute({
      brainId: brain.id,
      toolId: "system.files",
      action: "read",
      arguments: { path: target }
    });
    await reachedBoundary.promise;
    await service.setToolPermission(brain.id, "system.files", "off", "dispatch-off");
    releaseBoundary.resolve();

    await expect(execution).resolves.toMatchObject({
      state: "failed",
      error: expect.stringMatching(/permission changed before dispatch/i)
    });
    expect(dispatch).not.toHaveBeenCalled();
  });

  it("preserves a neural chat failure and never commits a phantom turn", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-brain-writer-chat-error-"));
    temporaryRoots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Exact failure" });
    const service = new BrainService(
      repository,
      {
        request: uncommittedReceiptRequest(),
        requestStream: vi.fn(async () => {
          throw new Error("sentinel neural failure");
        })
      } as unknown as EngineSupervisor
    );

    await loadFixtureInstance(service, brain.id);
    await expect(service.chat(brain.id, "do not hide this error")).rejects.toThrow(
      "sentinel neural failure"
    );
    expect((await repository.get(brain.id)).messages).toEqual([]);
  });

  it("preserves an explicit cold-Load failure and gives a brain-sized timeout", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-brain-writer-load-error-"));
    temporaryRoots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Cold load" });
    const request = vi.fn(async (..._args: unknown[]) => {
      throw new Error("sentinel cold-load failure");
    });
    const requestStream = vi.fn();
    const service = new BrainService(
      repository,
      { request, requestStream, instanceStatus: vi.fn(async () => ({ brainId: brain.id,
        learnedRuntimeResident: false, minimumContextTokens: 0, reconnect: [] })) } as unknown as EngineSupervisor
    );

    await expect(service.loadInstance(brain.id)).resolves.toMatchObject({ phase: "error",
      error: { code: "LOAD_FAILED", message: "sentinel cold-load failure" } });
    await expect(service.chat(brain.id, "load before chat")).rejects.toThrow(/Load this instance/);
    expect(request).toHaveBeenCalledWith(
      "load",
      expect.objectContaining({
        brainId: brain.id,
        storagePath: repository.brainDirectory(brain.id)
      }),
      300_000
    );
    expect(requestStream).not.toHaveBeenCalled();
    expect((await repository.get(brain.id)).messages).toEqual([]);
  });

  it("distinguishes an empty neural response from an unavailable worker", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-brain-writer-empty-chat-"));
    temporaryRoots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Empty response" });
    const service = new BrainService(
      repository,
      {
        request: uncommittedReceiptRequest(),
        requestStream: vi.fn(async () => ({ text: "" }))
      } as unknown as EngineSupervisor
    );

    await loadFixtureInstance(service, brain.id);
    await expect(service.chat(brain.id, "return something")).rejects.toThrow(
      "OmniCortex returned an empty neural response."
    );
    expect((await repository.get(brain.id)).messages).toEqual([]);
  });

  it("shares the repository queue with ToolExecutor audit commits", async () => {
    const root = await realpath(await mkdtemp(join(tmpdir(), "omni-brain-writer-tool-")));
    temporaryRoots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "FIFO audit" });
    const target = join(root, "visible.txt");
    await writeFile(target, "visible result");
    const writerStarted = deferred();
    const releaseWriter = deferred();
    const originalGet = repository.get.bind(repository);
    const writer = withBrainWrite(repository, brain.id, async () => {
      const current = await originalGet(brain.id);
      writerStarted.resolve();
      await releaseWriter.promise;
      current.messages.push({
        id: "committed-pair",
        role: "human",
        content: "committed while tool ran",
        createdAt: new Date().toISOString(),
        status: "complete"
      });
      await repository.save(current);
    });
    await writerStarted.promise;

    const permissions: ToolPermissionRecord[] = [
      {
        toolId: "system.files",
        label: "Windows Files",
        level: "full",
        updatedAt: new Date().toISOString()
      }
    ];
    const service = new BrainService(repository, { request: vi.fn(async () => ({})) } as unknown as EngineSupervisor);
    vi.spyOn(service, "listToolPermissions").mockResolvedValue(permissions);
    const executor = new ToolExecutor(service, {} as RuntimeJobManager);
    const files = new FileToolService({ root: async () => repository.brainDirectory(brain.id),
      readTask: async () => { throw new Error("No task attachment is part of this file fixture."); },
      attachmentPermission: async () => { throw new Error("No task attachment permission was requested."); },
      assertTaskSource: async () => { throw new Error("No task attachment source was requested."); },
      checkResources: async () => undefined, reserveWrite: async () => undefined });
    executor.setFileToolService(files);
    const audited = vi.spyOn(executor as unknown as { audit(...args: unknown[]): Promise<void> }, "audit");
    const publicGet = vi.spyOn(repository, "get");
    const execution = executor.execute({
      brainId: brain.id,
      toolId: "system.files",
      action: "read",
      arguments: { path: target }
    });
    await eventLoopTurn();
    expect(publicGet).not.toHaveBeenCalled();

    releaseWriter.resolve();
    const [, result] = await Promise.all([writer, execution]);
    expect(result.state, result.error).toBe("complete");
    expect(result.output).toMatchObject({ content: "visible result" });
    await audited.mock.results[0]!.value;
    await files.close();
    const saved = await originalGet(brain.id);
    expect((await repository.conversationPage(brain.id)).entries.flatMap(
      (entry) => entry.message ? [entry.message.content] : []
    )).toContain(
      "committed while tool ran"
    );
    expect(saved.journal?.some((entry) => entry.summary === "system.files.read: complete.")).toBe(
      true
    );
  });
});
