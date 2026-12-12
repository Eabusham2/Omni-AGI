/** Actual Service/source/FS/SQLite/RAM owners with synthetic turn data and
 * controlled transport methods. No Worker/model/brain constructor or inference.
 * Downstream renderer/mobile sink retirement is intentionally not claimed. */
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { IpcMainInvokeEvent } from "electron";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainService, ChatOutputPendingContinuation } from "../src/main/brainService";
import { BrainRepository, DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { ConversationLedger } from "../src/main/conversationLedger";
import { EngineSupervisor, type EngineRequestContext } from "../src/main/engineSupervisor";
import { AdmittedChatOutputReceive, checkedChatOutputReceiveBegin } from "../src/main/chatOutputReceive";
import { ChatOutputReceiveExpectation, chatOutputCustodyFor, type ChatOutputReviewHold } from "../src/main/chatOutputCustody";
import { ChatActionController } from "../src/main/chatActionController";
import { acknowledgeDesktopChatCopy, publishDesktopChatResult, publishHostDesktopChatResultWithRecovery, type ChatOutputDesktopEnvelope } from "../src/main/chatOutputDesktopSink";
import { withBrainWrite } from "../src/main/brainWriteCoordinator";
import { DEFAULT_CONFIG, type ChatResult, type WorkingMemoryResourcePlan } from "../src/shared/types";
import type { ResourcePlanner } from "../src/main/resourcePlanner";
import * as diskSpace from "../src/main/diskSpace";
import type { ChatOutputDelivery } from "../src/shared/chatOutputDelivery";
import { consumeInternalChatOutput, NonDesktopChatOutputParticipant } from "../src/main/chatOutputNonDesktop";
import { chatReceiveFixture, chatCanonical, chatHash, transferChatFrames } from "./fixtures/chatOutputReceive";

const cleanups: Array<() => Promise<void>> = [];
const actors = vi.hoisted(() => ({ rows: new Map<number, unknown>() }));
vi.mock("electron", () => ({ webContents: { fromId: (id: number) => actors.rows.get(id) } }));
afterEach(async () => { for (const cleanup of cleanups.splice(0).reverse()) await cleanup(); actors.rows.clear(); });
async function fixture(mode: "body" | "finisher" | "read-pressure" = "body", options: { desktop?: boolean; streamFirstAction?: boolean } = {}) {
  const rendererPid = process.pid + 20000;
  const f = await chatReceiveFixture({ extraProcesses: options.desktop ? [{ pid: rendererPid, rssBytes: 16 * 1024 ** 2,
    birthToken: "darwin:1700000002:0" }] : [] }), repository = new BrainRepository(f.root);
  f.registry.observeSaved("brain", 1024 ** 3); f.registry.requireSynchronized();
  await repository.toolPermissionStore.initializeIdentity("brain", DEFAULT_TOOL_PERMISSIONS);
  const outerConversation = await ConversationLedger.open(f.brainDirectory, "brain"); outerConversation.close();
  const activity = await BrainActivityLedger.open(f.brainDirectory, "brain"); activity.close();
  const documentPath = join(f.brainDirectory, "brain.json"), time = "2026-10-29T00:00:00Z", inputHash = chatHash("hello");
  await writeFile(documentPath, JSON.stringify({ id: "brain", releaseFormat: "stable-1.0", name: "Current user name",
    createdAt: time, updatedAt: time, config: { ...DEFAULT_CONFIG, name: "Current user name", systemRamMode: "manual", systemRamSharePercent: 75 },
    readiness: { state: "ready" }, messages: [], traces: [], journal: [], trainingSources: [],
    provenance: { originKind: "ground-up", randomInitialization: false } }));
  const human = { id: "human", role: "human", turn_id: "logical-turn", content: "hello", created_at: time, attention_epoch: 0 };
  const message = { id: "reply", role: "brain", turn_id: "logical-turn", content: "exact\nreply\tend", created_at: time, attention_epoch: 0 };
  const trace = { id: "trace", turn_id: "logical-turn", input_sha256: inputHash, parameter_checksum_after: "b".repeat(64),
    created_at: time, attention_epoch: 0, steps: [], note: "synthetic completed presentation" };
  const receipt = { format: "omni-completed-chat-turn", formatVersion: 1, turnId: "logical-turn", inputSha256: inputHash,
    humanMessageId: human.id, brainMessageId: message.id, traceId: trace.id, inferenceCount: 1,
    parameterChecksumAfter: trace.parameter_checksum_after, committedAt: time };
  const native = new DatabaseSync(join(f.brainDirectory, "engine", "conversation.sqlite3")); native.exec("DELETE FROM entries");
  let head = "0".repeat(64);
  for (const [sequence, kind, value] of [[1, "message", human], [2, "message", message], [3, "trace", trace]] as const) {
    const payload = chatCanonical(value), payloadSha256 = chatHash(payload), entryKey = `${kind}:${value.id}`;
    const next = chatHash(chatCanonical({ attentionEpoch: 0, createdAt: time, entryKey, kind, payloadSha256, previousSha256: head, sequence }));
    native.prepare("INSERT INTO entries VALUES(?,?,?,?,?,?,?,?,?)").run(sequence, entryKey, kind, time, 0, payload, payloadSha256, head, next); head = next;
  }
  native.close();
  await writeFile(f.parentPath, chatCanonical({ brain_id: "brain", conversation: { headSequence: 3, headSha256: head }, completed_chat_turns: [receipt] }));
  const proposals = [{ kind: "tool", toolId: "system.files", action: "list", arguments: { path: "." }, actionId: "a".repeat(32) },
    { kind: "tool", toolId: "system.files", action: "list", arguments: { path: "." }, actionId: "b".repeat(32) },
    { kind: "tool", toolId: "system.files", action: "list", arguments: { path: "." } }];
  const original = { brainId: "brain", text: message.content, response: message.content, content: message.content,
    humanMessage: human, message, trace, turnReceipt: receipt, turnCommitted: true, idempotentCompletion: false, actions: proposals };
  const engine = new EngineSupervisor({ appPath: f.root }), service = new BrainService(repository, engine, undefined, undefined, f.registry);
  const internal = service as unknown as { liveChatTurns: Map<string, unknown>; pendingChatOutputs: Map<string, {
    owner: { settled: Promise<void> }; documentRead?: { close(): Promise<void> }; projectionLease?: { endAllocationPhase(): Promise<void> };
    source?: { target: ChatOutputDelivery }; core?: unknown; continuation?: ChatOutputPendingContinuation }>;
    requireInstanceLoaded(): void; preflightStart(): Promise<void>; waitUntilInstanceLoaded(): Promise<void>;
    settleIdleForHuman(brainId: string, turnId: string, inputSha256: string, signal?: AbortSignal,
      beforeSavedCursor?: () => void | Promise<void>): Promise<void>; selectCompletedActionLearningOwner(): void; instanceLifecycle: {
      isLoaded(): boolean; canRun(): boolean; completed(): void } };
  vi.spyOn(internal, "requireInstanceLoaded").mockImplementation(() => undefined);
  vi.spyOn(internal, "preflightStart").mockResolvedValue(); vi.spyOn(internal, "waitUntilInstanceLoaded").mockResolvedValue();
  vi.spyOn(internal, "settleIdleForHuman").mockImplementation(async (_brainId, _turnId, _hash, _signal, beforeSavedCursor) => {
    await beforeSavedCursor?.();
  });
  vi.spyOn(internal.instanceLifecycle, "isLoaded").mockReturnValue(true); vi.spyOn(internal.instanceLifecycle, "canRun").mockReturnValue(false);
  vi.spyOn(internal.instanceLifecycle, "completed").mockImplementation(() => undefined);
  vi.spyOn(engine, "claimForeground").mockResolvedValue(); vi.spyOn(engine, "pidForBrain").mockReturnValue(f.child.pid);
  const start = vi.spyOn(engine, "start").mockRejectedValue(new Error("no worker/model start"));
  const sources = new WeakMap<object, ReturnType<EngineSupervisor["chatOutputReceiveSource"]>>();
  const receivers = new WeakMap<object, AdmittedChatOutputReceive>();
  vi.spyOn(engine, "chatOutputReceiveSource").mockImplementation((_id, raw) => {
    const source = raw && typeof raw === "object" ? sources.get(raw) : undefined;
    if (!source) throw new Error("not an actual accepted source"); source.requireResult(raw); return source;
  });
  let expectation!: ChatOutputReceiveExpectation, target!: ChatOutputDelivery, readCalls = 0;
  let readHook: ((count: number) => Promise<void>) | undefined;
  service.setChatOutputSourceMemoryReading(async () => {
    readCalls++; await readHook?.(readCalls);
    if (readCalls === 2 && mode === "read-pressure") throw new Error("actual read quota denied");
    return f.measure();
  });
  const save = vi.spyOn(repository, "save"), ack = vi.spyOn(engine, "acknowledgeChatOutputDelivery").mockImplementation(async delivery => {
    expect(delivery).toEqual(target); expect(save).toHaveBeenCalledTimes(1);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM host_chat_results").get()!.n).toBe(1);
    expect(JSON.parse(await readFile(documentPath, "utf8")).config.systemRamSharePercent).toBe(75);
  });
  let receiveCount = 0;
  async function receive(method: "chat" | "chat_result_delivery" | "chat_output_resume" = "chat") {
    const requestId = method === "chat" ? "raw-original" : `raw-receive-${++receiveCount}`;
    if (method === "chat_result_delivery") expectation.bindRetryRequest(requestId, f.child, target);
    if (method === "chat_output_resume") expectation.bindResumeRequest(requestId, f.child, expectation.retainedResume()!);
    const raw = chatCanonical(original);
    target ??= { format: "omni-chat-result-delivery", version: 1, brainId: "brain", originalRequestId: "raw-original",
      originalMethod: "chat", turnId: "logical-turn", inputSha256: inputHash, executionId: null,
      turnReceiptSha256: chatHash(chatCanonical(receipt)), parentSha256: chatHash(await readFile(f.parentPath)), resultSha256: chatHash(raw) };
    const body = Buffer.from(`${raw.slice(0, -1)},"chatDelivery":${chatCanonical(target)}}`);
    const begin = checkedChatOutputReceiveBegin({ format: "omni-chat-output-receive", version: 1, phase: "begin", requestId,
      delivery: target, bodyBytes: body.length, bodyRawSha256: chatHash(body) });
    const proof = await expectation.require(target, requestId, method, f.child);
    const lease = await f.reserve(body.length), receiver = new AdmittedChatOutputReceive(begin, "9".repeat(32), lease, proof, () => undefined);
    f.track(async () => { receiver.fail(); await receiver.endAllocationPhase(); });
    const completed = transferChatFrames({ body, begin, delivery: target }, receiver.receiveId, row => receiver.consume(row)) as {
      complete: true; result: object; source: ReturnType<EngineSupervisor["chatOutputReceiveSource"]> };
    sources.set(completed.result, completed.source); receivers.set(completed.source, receiver); return completed.result;
  }
  const stream = vi.spyOn(engine, "requestStream").mockImplementation(async (_method, _params, _events, _timeout, _signal, _streamId, _priority, context) => {
    expectation = (context as EngineRequestContext).chatOutputReceive!; expectation.bindRequest("raw-original", "chat", f.child);
    if (options.streamFirstAction) _events({ type: "chat-action", brainId: "brain", streamId: "logical-turn", sequence: 0,
      actionId: proposals[0]!.actionId, data: { action: proposals[0] } });
    if (mode === "finisher") {
      expectation.noteOutputPending({ chatFinalizationPending: true, recoverable: true, sourcePreserved: true, committed: false,
        neuralWorkRepeated: false, brainId: "brain", originalRequestId: "raw-original", originalMethod: "chat", turnId: "logical-turn",
        inputSha256: inputHash, executionId: null, resumeId: "d".repeat(32) }, "raw-original", "chat", f.child);
      throw new Error("actual original finisher held");
    }
    return receive() as never;
  });
  const resume = vi.spyOn(engine, "requestChatOutputResume").mockImplementation(async () => receive("chat_output_resume"));
  const retry = vi.spyOn(engine, "requestChatOutputDelivery").mockImplementation(async () => receive("chat_result_delivery"));
  const reconcile = vi.spyOn(service as unknown as { reconcileCommittedChat(): Promise<undefined> }, "reconcileCommittedChat");
  vi.spyOn(engine, "retireFailedChatOutputReceive").mockImplementation(async delivery => {
    const pending = internal.pendingChatOutputs.get("brain");
    if (pending?.source?.target === delivery) {
      // Receiver retirement is exercised by the actual source capability.
      await receivers.get(pending.source)!.endAllocationPhase(); return true;
    }
    return false;
  });
  vi.spyOn(engine, "endChatOutputReceive").mockImplementation(async delivery => {
    const source = internal.pendingChatOutputs.get("brain")?.source;
    if (!source || source.target !== delivery) throw new Error("another actual receive target");
    await receivers.get(source)!.endAllocationPhase();
  });
  const frame: Record<string, unknown> = { frameToken: "service-actual-test-frame", processId: 7, osProcessId: rendererPid }; frame.top = frame;
  const sender = { id: 7, mainFrame: frame, isDestroyed: () => false, getOSProcessId: () => rendererPid };
  if (options.desktop) actors.rows.set(sender.id, sender);
  const desktopEvent = { sender, senderFrame: frame } as unknown as IpcMainInvokeEvent;
  cleanups.push(async () => {
    // These are test-only teardown of actual owners, NOT a claimed production
    // all-sink/no-future-copy proof.
    const pending = internal.pendingChatOutputs.get("brain");
    await pending?.documentRead?.close(); await pending?.projectionLease?.endAllocationPhase();
    if (pending?.source) await f.registry.retireFailedHostResultStorage(pending.source as never);
    await f.close();
  });
  return { f, repository, engine, service, internal, save, ack, start, stream, retry, resume, reconcile,
    desktopEvent, documentPath, onServiceRead(callback: (count: number) => Promise<void>) { readHook = callback; },
    get expectation() { return expectation; }, get target() { return target; } };
}

/** Only the new internal-header controls use this inert planner/Worker setup.
 * Native SQLite/source/copy/review leases remain real; no OS/adoption claim. */
async function internalHeaderReview(x: Awaited<ReturnType<typeof fixture>>) {
  x.f.registry.setRuntimeResidencyCollector(async () => {
    await new Promise<void>(resolve => setTimeout(resolve, 2)); return (await x.f.measure()).residency;
  });
  vi.spyOn(x.engine, "instanceStatus").mockResolvedValue({ brainId: "brain", learnedRuntimeResident: true,
    minimumContextTokens: 0, reconnect: [] } as never);
  const query = vi.spyOn(x.engine, "queryChatOutputRamSource").mockRejectedValue(new Error("retired Worker body"));
  const update = vi.spyOn(x.engine, "request").mockImplementation(async method => { expect(method).toBe("update_config"); return {} as never; });
  const config = (await x.repository.get("brain")).config, gib = 1024 ** 3, mib = 1024 ** 2;
  const native = JSON.parse(await readFile(x.f.parentPath, "utf8")); native.config = { working_memory_slots: config.workingMemorySlots };
  await writeFile(x.f.parentPath, chatCanonical(native));
  Object.defineProperty(x.service, "resourcePlanner", { value: { plan: vi.fn(async (input: { systemRamMode: string; systemRamSharePercent: number }) => ({ allowed: true,
    resources: { systemRamBudgetBytes: 9 * gib, systemRamMode: input.systemRamMode, systemRamSharePercent: input.systemRamSharePercent,
      configuredMemorySpillBytes: config.memoryOffloadBytes, storagePoolMode: config.storagePoolMode, sharedStoragePoolBytes: gib,
      runtimeOverheadBytes: 8 * mib, minimumLayerResidencyBytes: 8 * mib, fullFoundationRuntimeBytes: 32 * mib,
      safeRamPoolBytes: 32 * gib, availableSafeRamBytes: 24 * gib },
    context: { selectedTokens: config.contextWindowTokens, evidence: { contextOffloadBudgetBytes: config.contextOffloadBudgetBytes, selectedContextResidentBytes: mib } },
    offload: { residentMemoryItems: config.memoryResidentItems, estimatedSlowdownPercent: config.memoryOffloadSlowdownPercent,
      benchmark: { storageBytesPerSecond: config.storageBytesPerSecond } }
  } as WorkingMemoryResourcePlan)) } as unknown as ResourcePlanner });
  return { config, query, update };
}

describe("original Service output composition", () => {
  it("publishes an IDE-owned terminal result to the actual desktop actor without a fabricated IPC invocation or early source retirement", async () => {
    const x = await fixture("body", { desktop: true });
    const result = await x.service.chat("brain", "hello", undefined, undefined, "logical-turn");
    let envelope: ChatOutputDesktopEnvelope | undefined;
    Object.assign(x.desktopEvent.sender, { send(channel: string, value: ChatOutputDesktopEnvelope) {
      expect(channel).toBe("omni:chat:host-result"); envelope = value;
    } });
    await publishHostDesktopChatResultWithRecovery(() => x.desktopEvent.sender, result, x.service, () => undefined);
    expect(envelope?.result).toBe(result);
    expect(x.internal.liveChatTurns.size).toBe(1);
    await acknowledgeDesktopChatCopy(x.desktopEvent, envelope!.receipt);
    expect(x.internal.liveChatTurns.size).toBe(0);
    expect(x.stream).toHaveBeenCalledOnce(); expect(x.save).toHaveBeenCalledOnce();
  });

  it("publishes all proposals before ACK, preserves current config, and keeps real copy ownership after returning", async () => {
    const x = await fixture(), result = await x.service.chat("brain", "hello", undefined, undefined, "logical-turn");
    expect(result.brain.config.systemRamSharePercent).toBe(75); expect(result.proposedActions).toHaveLength(3);
    expect(result.proposedActions!.map(action => action.actionId)).toEqual(["a".repeat(32), "b".repeat(32), undefined]);
    expect(x.service.chatOutputActionDisposition(result, result.proposedActions![0]!)).toEqual({ state: "original-live" });
    expect(x.service.chatOutputActionDisposition(result, result.proposedActions![2]!)).toEqual({ state: "review",
      reason: "Review required · original native identity unavailable" });
    expect(() => x.service.chatOutputActionDisposition(result, { ...result.proposedActions![0]! })).toThrow(/original projected proposal/);
    const durable = x.f.db.prepare("SELECT path FROM host_chat_results").get()!;
    expect(JSON.parse(await readFile(String(durable.path), "utf8")).actions).toHaveLength(3);
    expect(x.ack).toHaveBeenCalledOnce(); expect(x.internal.liveChatTurns.size).toBe(1);
    expect(x.internal.instanceLifecycle.completed).toHaveBeenCalledOnce();
    expect(Number(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n)).toBeGreaterThan(0);
    const cap = x.service.holdChatOutputForPresentation(result, new Error("desktop copy pressure"));
    expect(cap).toBeInstanceOf(ChatOutputPendingContinuation);
    expect(await cap.continue()).toBe(result); expect(x.stream).toHaveBeenCalledOnce(); expect(x.save).toHaveBeenCalledOnce();
    expect(x.internal.instanceLifecycle.completed).toHaveBeenCalledOnce();
    expect(x.resume).not.toHaveBeenCalled(); expect(x.retry).not.toHaveBeenCalled(); expect(x.reconcile).not.toHaveBeenCalled();
    expect(chatOutputCustodyFor(result)).toBe(x.service.actualCoreForOutputBudget(x.expectation)); expect(x.start).not.toHaveBeenCalled();
  });

  it("keeps the original owner after Stop and continues only the retained finisher after a real recovery event", async () => {
    const x = await fixture("finisher"), abort = new AbortController();
    const error = await x.service.chat("brain", "hello", abort.signal, undefined, "logical-turn").catch(error => error);
    const cap = x.service.pendingChatOutputDisposition(error, "brain", "logical-turn")!;
    expect(cap).toBeInstanceOf(ChatOutputPendingContinuation); expect(x.service.pendingChatOutputDisposition(new Error(error.message), "brain", "logical-turn")).toBeUndefined();
    abort.abort(new Error("Stop original action signal")); cap.require();
    let woke = false; const wait = cap.waitForRecovery().then(() => { woke = true; }); await Promise.resolve(); expect(woke).toBe(false);
    x.service.notifyChatOutputRecovery(x.expectation); await wait;
    const result = await cap.continue(); expect(result.brainMessage.content).toBe("exact\nreply\tend");
    expect(x.stream).toHaveBeenCalledOnce(); expect(x.resume).toHaveBeenCalledOnce(); expect(x.retry).not.toHaveBeenCalled();
    expect(x.reconcile).not.toHaveBeenCalled(); expect(x.internal.liveChatTurns.size).toBe(1); expect(x.save).toHaveBeenCalledOnce();
    expect(x.internal.instanceLifecycle.completed).toHaveBeenCalledOnce();
  });

  it("retains the exact indexed body through denied document hydration and refetches only after actual failed-copy cleanup", async () => {
    const x = await fixture("read-pressure");
    const error = await x.service.chat("brain", "hello", undefined, undefined, "logical-turn").catch(error => error);
    const cap = x.service.pendingChatOutputDisposition(error, "brain", "logical-turn")!;
    expect(cap).toBeInstanceOf(ChatOutputPendingContinuation); expect(x.ack).not.toHaveBeenCalled(); expect(x.save).not.toHaveBeenCalled();
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM host_chat_results").get()!.n).toBe(1);
    const result: ChatResult = await cap.continue(); expect(result.proposedActions).toHaveLength(3);
    expect(x.stream).toHaveBeenCalledOnce(); expect(x.retry).toHaveBeenCalledOnce(); expect(x.resume).not.toHaveBeenCalled();
    expect(x.save).toHaveBeenCalledOnce(); expect(x.ack).toHaveBeenCalledOnce(); expect(x.reconcile).not.toHaveBeenCalled();
  });

  it("rejects a document replaced by the last projection-admission callback, then preserves that newer user config on exact source retry", async () => {
    const x = await fixture();
    x.onServiceRead(async count => {
      if (count !== 4) return;
      const current = JSON.parse(await readFile(x.documentPath, "utf8"));
      current.name = current.config.name = "New user name during pressure"; current.config.systemRamSharePercent = 85;
      await writeFile(x.documentPath, JSON.stringify(current));
    });
    const error = await x.service.chat("brain", "hello", undefined, undefined, "logical-turn").catch(error => error);
    const cap = x.service.pendingChatOutputDisposition(error, "brain", "logical-turn")!;
    expect(cap).toBeInstanceOf(ChatOutputPendingContinuation); expect(error.message).toMatch(/changed during.*admitted source read/);
    expect(x.save).not.toHaveBeenCalled(); expect(x.ack).not.toHaveBeenCalled();
    // This assertion is specific to the original fixture's 75% successful ACK.
    // Replace ONLY its test endpoint with the same exact durable index check.
    x.ack.mockImplementation(async target => { expect(target).toEqual(x.target);
      expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM host_chat_results").get()!.n).toBe(1); });
    const result = await cap.continue();
    expect(result.brain.name).toBe("New user name during pressure"); expect(result.brain.config.systemRamSharePercent).toBe(85);
    expect(x.retry).toHaveBeenCalledOnce(); expect(x.stream).toHaveBeenCalledOnce(); expect(x.save).toHaveBeenCalledOnce(); expect(x.ack).toHaveBeenCalledOnce();
  });

  it("ends the actual Service owner only after exact desktop adoption and retires leases inside the same real writer without reentry", async () => {
    const x = await fixture("body", { desktop: true }), result = await x.service.chat("brain", "hello", undefined, undefined, "logical-turn");
    const pending = x.internal.pendingChatOutputs.get("brain")!;
    let settled = false; void pending.owner.settled.then(() => { settled = true; });
    const envelope = await publishDesktopChatResult(x.desktopEvent, result) as ChatOutputDesktopEnvelope;
    expect(settled).toBe(false); expect(x.internal.liveChatTurns.size).toBe(1);
    const scope = x.service as unknown as { inChatOutputWriter<T>(pending: unknown, operation: () => Promise<T>): Promise<T> };
    await withBrainWrite(x.repository, "brain", () => scope.inChatOutputWriter(pending,
      () => acknowledgeDesktopChatCopy(x.desktopEvent, envelope.receipt)));
    await Promise.resolve(); expect(settled).toBe(true);
    expect(x.internal.liveChatTurns.size).toBe(0); expect(x.internal.pendingChatOutputs.size).toBe(0);
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM host_chat_results").get()!.n).toBe(1);
    expect(x.save).toHaveBeenCalledOnce(); expect(x.ack).toHaveBeenCalledOnce(); expect(x.stream).toHaveBeenCalledOnce();
  });

  it("joins the actual issued continuation to Controller Stop and reuses the original started action without dispatching later proposals", async () => {
    const x = await fixture("finisher", { streamFirstAction: true });
    const evidence = vi.spyOn(x.service, "queueCompletedActionEvidence").mockResolvedValue({} as never);
    vi.spyOn(x.service, "observeChatActionResult").mockResolvedValue({} as never);
    vi.spyOn(x.service, "recordConversationActions").mockResolvedValue();
    const learning = vi.spyOn(x.service, "learnStructuredExperience").mockRejectedValue(new Error("no post-Stop learning"));
    const tools = { execute: vi.fn(async () => ({ id: "actual-controlled-effect", toolId: "system.files", action: "list",
      state: "complete" as const, startedAt: "2026-10-29T00:00:00Z", finishedAt: "2026-10-29T00:00:00Z", output: { entries: [] } })),
      cancel: vi.fn(() => 0) };
    const controller = new ChatActionController(x.service, tools, { start: vi.fn() }), events: Array<{ type: string; state?: string }> = [];
    controller.on("stream", event => events.push(event));
    const output = controller.send("brain", "hello", undefined, "logical-turn");
    await vi.waitFor(() => expect(events.some(event => event.type === "chat-output-recovery" && event.state === "held")).toBe(true));
    expect(tools.execute).toHaveBeenCalledOnce();
    controller.cancel("brain", "logical-turn"); x.service.notifyChatOutputRecovery(x.expectation);
    const result = await output;
    expect(result.brainMessage.content).toBe("exact\nreply\tend"); expect(x.stream).toHaveBeenCalledOnce(); expect(x.resume).toHaveBeenCalledOnce();
    expect(tools.execute).toHaveBeenCalledOnce(); expect(tools.cancel).toHaveBeenCalledWith("brain", "logical-turn");
    expect(result.actionEvents?.find(event => event.action.actionId === "a".repeat(32))?.state).toBe("complete");
    expect(result.actionEvents?.find(event => event.action.actionId === "b".repeat(32))?.state).toBe("stopped");
    expect(learning).not.toHaveBeenCalled(); expect(evidence).toHaveBeenCalledOnce(); expect(x.save).toHaveBeenCalledOnce(); expect(x.ack).toHaveBeenCalledOnce();
  });

  it("retains exact Service/Core ownership on final task-scope retirement failure and retries only that no-copy completion", async () => {
    const x = await fixture("body", { desktop: true }), result = await x.service.chat("brain", "hello", undefined, undefined, "logical-turn");
    const pending = x.internal.pendingChatOutputs.get("brain")!, core = chatOutputCustodyFor(result)!;
    let settled = false; void pending.owner.settled.then(() => { settled = true; });
    let failures = 1;
    const retireTask = vi.fn(() => { if (failures-- > 0) throw new Error("task-scope retirement lost ACK"); });
    (x.service as unknown as { taskAttachmentService: unknown }).taskAttachmentService = { finishInheritedExecution: retireTask };
    const envelope = await publishDesktopChatResult(x.desktopEvent, result) as ChatOutputDesktopEnvelope;
    await expect(acknowledgeDesktopChatCopy(x.desktopEvent, envelope.receipt)).rejects.toThrow(/retirement lost ACK/);
    expect(x.internal.pendingChatOutputs.get("brain")).toBe(pending); expect(x.internal.liveChatTurns.size).toBe(1); expect(settled).toBe(false);
    expect(x.service.actualCoreForOutputBudget(x.expectation)).toBe(core);
    await acknowledgeDesktopChatCopy(x.desktopEvent, envelope.receipt); await Promise.resolve();
    expect(retireTask).toHaveBeenCalledTimes(2); expect(settled).toBe(true);
    expect(x.internal.pendingChatOutputs.size).toBe(0); expect(x.internal.liveChatTurns.size).toBe(0);
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
    expect(x.ack).toHaveBeenCalledOnce(); expect(x.save).toHaveBeenCalledOnce(); expect(x.stream).toHaveBeenCalledOnce();
    expect(x.retry).not.toHaveBeenCalled(); expect(x.resume).not.toHaveBeenCalled();
  });

  it("raises only Main RAM after actual Core Worker ACK without querying a retired Worker body or changing live native RAM tokens", async () => {
    // Explicit micro-fixture reserve ONLY: this few-KiB synthetic file check
    // does not qualify the production 20-GiB physical reserve or capacity.
    const reserve = vi.spyOn(diskSpace, "adaptiveDiskReserve").mockReturnValue(1024 ** 3);
    cleanups.push(async () => { reserve.mockRestore(); });
    const x = await fixture("body", { desktop: true }), result = await x.service.chat("brain", "hello", undefined, undefined, "logical-turn");
    const core = chatOutputCustodyFor(result)!; expect(core.outputBudgetNeedsWorker(x.expectation)).toBe(false);
    vi.spyOn(x.engine, "instanceStatus").mockResolvedValue({ brainId: "brain", learnedRuntimeResident: true,
      minimumContextTokens: 0, reconnect: [] } as never);
    const query = vi.spyOn(x.engine, "queryChatOutputRamSource").mockRejectedValue(new Error("Worker body already retired"));
    const apply = vi.spyOn(x.engine, "applyChatOutputRamReview").mockRejectedValue(new Error("no live Worker body mutation"));
    const update = vi.spyOn(x.engine, "request").mockImplementation(async method => {
      expect(method).toBe("update_config"); return {} as never;
    });
    const config = (await x.repository.get("brain")).config, gib = 1024 ** 3, mib = 1024 ** 2;
    // The synthetic completed parent predates any runtime-config operation.
    // Supply its actual minimal saved geometry after accepted body/receipt,
    // without relabelling that completed parent as an unmaterialized engine.
    const native = JSON.parse(await readFile(x.f.parentPath, "utf8"));
    native.config = { working_memory_slots: config.workingMemorySlots };
    await writeFile(x.f.parentPath, chatCanonical(native));
    // Inert planner/worker endpoints, actual Service/repository/Core/registry
    // and native SQL leases. This does not claim physical capacity/adoption.
    const planner = { plan: vi.fn(async (input: { systemRamMode: string; systemRamSharePercent: number }) => ({ allowed: true,
      resources: { systemRamBudgetBytes: 9 * gib, systemRamMode: input.systemRamMode, systemRamSharePercent: input.systemRamSharePercent,
        configuredMemorySpillBytes: config.memoryOffloadBytes, storagePoolMode: config.storagePoolMode, sharedStoragePoolBytes: gib,
        runtimeOverheadBytes: 8 * mib, minimumLayerResidencyBytes: 8 * mib, fullFoundationRuntimeBytes: 32 * mib,
        safeRamPoolBytes: 32 * gib, availableSafeRamBytes: 24 * gib },
      context: { selectedTokens: config.contextWindowTokens, evidence: { contextOffloadBudgetBytes: config.contextOffloadBudgetBytes, selectedContextResidentBytes: mib } },
      offload: { residentMemoryItems: config.memoryResidentItems, estimatedSlowdownPercent: config.memoryOffloadSlowdownPercent,
        benchmark: { storageBytesPerSecond: config.storageBytesPerSecond } }
    } as WorkingMemoryResourcePlan)) } as unknown as ResourcePlanner;
    Object.defineProperty(x.service, "resourcePlanner", { value: planner });
    const cap = x.service.holdChatOutputForPresentation(result, new Error("actual retained desktop allocation"));
    const leases = x.f.db.prepare("SELECT * FROM leases ORDER BY token"); leases.setReadBigInts(true);
    const before = leases.all(), oldEpoch = x.f.registry.activeRuntimeEpoch("brain")!;
    const saved = await x.service.updateConfig("brain", { ...config, systemRamMode: "manual", systemRamSharePercent: 85 });
    expect(saved.config.systemRamSharePercent).toBe(85); expect(x.f.registry.activeRuntimeEpoch("brain")).toBeGreaterThan(oldEpoch);
    const after = leases.all();
    // Every original token keeps its exact charge/state/owner. The corrected
    // settings header may own a separate genuine presentation-copy token.
    for (const row of before) expect(after.find(value => value.token === row.token)).toEqual(row);
    expect(query).not.toHaveBeenCalled(); expect(apply).not.toHaveBeenCalled(); expect(update).not.toHaveBeenCalled();
    core.requireResult(result); expect(await cap.continue()).toBe(result);
    const envelope = await publishDesktopChatResult(x.desktopEvent, result) as ChatOutputDesktopEnvelope;
    expect(envelope.result.brain.config.systemRamSharePercent).toBe(85);
    await acknowledgeDesktopChatCopy(x.desktopEvent, envelope.receipt);
    expect(x.internal.pendingChatOutputs.size).toBe(0); expect(x.internal.liveChatTurns.size).toBe(0);
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
    expect(x.stream).toHaveBeenCalledOnce(); expect(x.ack).toHaveBeenCalledOnce();
    expect(query).not.toHaveBeenCalled(); expect(apply).not.toHaveBeenCalled();
    expect(update).toHaveBeenCalledOnce();
    expect(update.mock.calls[0]![1]).toMatchObject({ brainId: "brain", config: { systemRamSharePercent: 85 } });
  });

  it("retains an accepted 85% choice across persistent header-copy denial and admits a higher 90% choice for the same reply", async () => {
    const reserve = vi.spyOn(diskSpace, "adaptiveDiskReserve").mockReturnValue(1024 ** 3);
    cleanups.push(async () => { reserve.mockRestore(); });
    const x = await fixture("body", { desktop: true }), result = await x.service.chat("brain", "hello", undefined, undefined, "logical-turn");
    // Collect a genuinely later wall-clock sample at retirement. The inert
    // process inventory is not OS proof; do not weaken the real freshness rule
    // or invent a future timestamp when this tiny path finishes within 1ms.
    x.f.registry.setRuntimeResidencyCollector(async () => {
      await new Promise<void>(resolve => setTimeout(resolve, 2)); return (await x.f.measure()).residency;
    });
    const core = chatOutputCustodyFor(result)!;
    vi.spyOn(x.engine, "instanceStatus").mockResolvedValue({ brainId: "brain", learnedRuntimeResident: true,
      minimumContextTokens: 0, reconnect: [] } as never);
    const query = vi.spyOn(x.engine, "queryChatOutputRamSource").mockRejectedValue(new Error("Worker body already retired"));
    const apply = vi.spyOn(x.engine, "applyChatOutputRamReview").mockRejectedValue(new Error("no live Worker body mutation"));
    const update = vi.spyOn(x.engine, "request").mockImplementation(async method => {
      expect(method).toBe("update_config"); return {} as never;
    });
    const config = (await x.repository.get("brain")).config, gib = 1024 ** 3, mib = 1024 ** 2;
    const native = JSON.parse(await readFile(x.f.parentPath, "utf8"));
    native.config = { working_memory_slots: config.workingMemorySlots };
    await writeFile(x.f.parentPath, chatCanonical(native));
    const planner = { plan: vi.fn(async (input: { systemRamMode: string; systemRamSharePercent: number }) => ({ allowed: true,
      resources: { systemRamBudgetBytes: (input.systemRamSharePercent > 85 ? 10 : 9) * gib,
        systemRamMode: input.systemRamMode, systemRamSharePercent: input.systemRamSharePercent,
        configuredMemorySpillBytes: config.memoryOffloadBytes, storagePoolMode: config.storagePoolMode, sharedStoragePoolBytes: gib,
        runtimeOverheadBytes: 8 * mib, minimumLayerResidencyBytes: 8 * mib, fullFoundationRuntimeBytes: 32 * mib,
        safeRamPoolBytes: 32 * gib, availableSafeRamBytes: 24 * gib },
      context: { selectedTokens: config.contextWindowTokens, evidence: { contextOffloadBudgetBytes: config.contextOffloadBudgetBytes, selectedContextResidentBytes: mib } },
      offload: { residentMemoryItems: config.memoryResidentItems, estimatedSlowdownPercent: config.memoryOffloadSlowdownPercent,
        benchmark: { storageBytesPerSecond: config.storageBytesPerSecond } }
    } as WorkingMemoryResourcePlan)) } as unknown as ResourcePlanner;
    Object.defineProperty(x.service, "resourcePlanner", { value: planner });
    const cap = x.service.holdChatOutputForPresentation(result, new Error("actual retained desktop allocation"));
    const leases = x.f.db.prepare("SELECT * FROM leases ORDER BY token"); leases.setReadBigInts(true);
    const before = leases.all(), oldEpoch = x.f.registry.activeRuntimeEpoch("brain")!, target = x.target;
    const path = String(x.f.db.prepare("SELECT path FROM host_chat_results").get()!.path), originalBody = await readFile(path);
    let headerDenials = 0;
    x.onServiceRead(async () => {
      const actual = x.internal.pendingChatOutputs.get("brain") as { headerRefresh?: unknown } | undefined;
      const budget = x.f.registry.status().activeRuntimeBudgets.find(row => row.brainId === "brain")?.budgetBytes;
      // Deny the actual registry memory-read phase ONLY while the real private
      // header obligation is installed under the 9-GiB reviewed declaration.
      if (actual?.headerRefresh && budget === 9 * gib) {
        headerDenials++; throw new Error("persistent actual header-copy admission denied");
      }
    });
    await expect(x.service.updateConfig("brain", { ...config, systemRamMode: "manual", systemRamSharePercent: 85 }))
      .rejects.toThrow(/header-copy admission denied/);
    expect((await x.repository.get("brain")).config.systemRamSharePercent).toBe(85);
    expect(x.f.registry.activeRuntimeEpoch("brain")).toBeGreaterThan(oldEpoch);
    await expect(cap.continue()).rejects.toThrow(/header-copy admission denied/);
    expect(headerDenials).toBeGreaterThanOrEqual(2); expect(result.brain.config.systemRamSharePercent).toBe(75);
    const accepted = (await x.repository.get("brain")).config;
    const saved = await x.service.updateConfig("brain", { ...accepted, systemRamMode: "manual", systemRamSharePercent: 90 });
    expect(saved.config.systemRamSharePercent).toBe(90); expect(await cap.continue()).toBe(result);
    expect(result.brain.config.systemRamSharePercent).toBe(90); expect(x.target).toEqual(target);
    const after = leases.all();
    for (const row of before) expect(after.find(value => value.token === row.token)).toEqual(row);
    expect(after.length).toBeGreaterThan(before.length); expect(update).not.toHaveBeenCalled();
    const envelope = await publishDesktopChatResult(x.desktopEvent, result) as ChatOutputDesktopEnvelope;
    expect(envelope.result.brain.config.systemRamSharePercent).toBe(90);
    await acknowledgeDesktopChatCopy(x.desktopEvent, envelope.receipt);
    expect(x.internal.pendingChatOutputs.size).toBe(0); expect(x.internal.liveChatTurns.size).toBe(0);
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM host_chat_results").get()!.n).toBe(1);
    expect((await readFile(path)).equals(originalBody)).toBe(true);
    expect(x.stream).toHaveBeenCalledOnce(); expect(x.ack).toHaveBeenCalledOnce();
    expect(x.retry).not.toHaveBeenCalled(); expect(x.resume).not.toHaveBeenCalled();
    expect(query).not.toHaveBeenCalled(); expect(apply).not.toHaveBeenCalled(); expect(update).toHaveBeenCalledOnce();
    expect(update.mock.calls[0]![1]).toMatchObject({ brainId: "brain", config: { systemRamSharePercent: 90 } });
  });

  it("retains a live review when the exact pending Service or turn registration is missing", async () => {
    const x = await fixture(), result = await x.service.chat("brain", "hello", undefined, undefined, "logical-turn");
    type ReviewStage = { coreReview?: { hold: ChatOutputReviewHold } };
    const reviews = x.service as unknown as {
      beginAgentParentOutputReview(expectation: ChatOutputReceiveExpectation): ReviewStage;
      prepareAgentParentOutputReview(stage: ReviewStage): void;
      acceptAgentParentOutputReview(stage: ReviewStage): void;
      completeAgentParentOutputReview(expectation: ChatOutputReceiveExpectation): Promise<void>;
      agentParentOutputReviewStages: Map<ChatOutputReceiveExpectation, ReviewStage>;
    };
    const stage = reviews.beginAgentParentOutputReview(x.expectation);
    reviews.prepareAgentParentOutputReview(stage); reviews.acceptAgentParentOutputReview(stage);
    expect(stage.coreReview!.hold.kind).toBe("live-review");
    const pending = x.internal.pendingChatOutputs.get("brain")!, [turnKey, owner] = [...x.internal.liveChatTurns][0]!;
    x.internal.pendingChatOutputs.delete("brain");
    await expect(reviews.completeAgentParentOutputReview(x.expectation)).rejects.toThrow(/original pending header\/publication/);
    expect(reviews.agentParentOutputReviewStages.get(x.expectation)).toBe(stage);
    x.internal.pendingChatOutputs.set("brain", { ...pending });
    await expect(reviews.completeAgentParentOutputReview(x.expectation)).rejects.toThrow(/original pending header\/publication/);
    expect(reviews.agentParentOutputReviewStages.get(x.expectation)).toBe(stage);
    x.internal.pendingChatOutputs.set("brain", pending); x.internal.liveChatTurns.delete(turnKey);
    await expect(reviews.completeAgentParentOutputReview(x.expectation)).rejects.toThrow(/original Main turn owner/);
    expect(reviews.agentParentOutputReviewStages.get(x.expectation)).toBe(stage);
    chatOutputCustodyFor(result)!.requireResult(result);
    x.internal.liveChatTurns.set(turnKey, owner);
    await reviews.completeAgentParentOutputReview(x.expectation);
    await consumeInternalChatOutput("clock", result, x.service, async () => ({ committed: true, detail: "original result retained" }));
    expect(x.internal.pendingChatOutputs.size).toBe(0);
    expect(() => chatOutputCustodyFor(result)!.requireEndedReviewCleanup(stage.coreReview!.hold, x.expectation))
      .toThrow(/actual ended review cleanup/);
  });

  it("retries only an exact retained non-desktop cleanup after an actual accepted RAM review", async () => {
    const reserve = vi.spyOn(diskSpace, "adaptiveDiskReserve").mockReturnValue(1024 ** 3);
    cleanups.push(async () => { reserve.mockRestore(); });
    const x = await fixture(), result = await x.service.chat("brain", "hello", undefined, undefined, "logical-turn");
    const core = chatOutputCustodyFor(result)!;
    x.f.registry.setRuntimeResidencyCollector(async () => {
      await new Promise<void>(resolve => setTimeout(resolve, 2)); return (await x.f.measure()).residency;
    });
    const applyPending = vi.spyOn(x.service as unknown as { applyReviewedOutputConfigurationUnlocked(): Promise<void> },
      "applyReviewedOutputConfigurationUnlocked").mockRejectedValueOnce(new Error("exact final configuration cleanup denied"));
    const consume = vi.fn(async () => ({ committed: true, detail: "one scalar consumption" }));
    await expect(consumeInternalChatOutput("clock", result, x.service, consume)).rejects.toThrow(/final configuration cleanup denied/);
    expect(consume).toHaveBeenCalledOnce(); expect(x.internal.pendingChatOutputs.size).toBe(1);
    core.requireBudgetResult(result, x.expectation); expect(core.outputBudgetNeedsWorker(x.expectation)).toBe(false);
    const cleanupHold = core.holdReviewedOutput(x.expectation);
    expect(cleanupHold.kind).toBe("ending-cleanup");
    expect(() => core.requireEndedReviewCleanup(cleanupHold, x.expectation)).toThrow(/actual ended review cleanup/);
    vi.spyOn(x.engine, "instanceStatus").mockResolvedValue({ brainId: "brain", learnedRuntimeResident: true,
      minimumContextTokens: 0, reconnect: [] } as never);
    const query = vi.spyOn(x.engine, "queryChatOutputRamSource").mockRejectedValue(new Error("retired Worker body"));
    const update = vi.spyOn(x.engine, "request").mockImplementation(async method => { expect(method).toBe("update_config"); return {} as never; });
    const config = (await x.repository.get("brain")).config, gib = 1024 ** 3, mib = 1024 ** 2;
    const native = JSON.parse(await readFile(x.f.parentPath, "utf8")); native.config = { working_memory_slots: config.workingMemorySlots };
    await writeFile(x.f.parentPath, chatCanonical(native));
    Object.defineProperty(x.service, "resourcePlanner", { value: { plan: vi.fn(async (input: { systemRamMode: string; systemRamSharePercent: number }) => ({ allowed: true,
      resources: { systemRamBudgetBytes: 9 * gib, systemRamMode: input.systemRamMode, systemRamSharePercent: input.systemRamSharePercent,
        configuredMemorySpillBytes: config.memoryOffloadBytes, storagePoolMode: config.storagePoolMode, sharedStoragePoolBytes: gib,
        runtimeOverheadBytes: 8 * mib, minimumLayerResidencyBytes: 8 * mib, fullFoundationRuntimeBytes: 32 * mib,
        safeRamPoolBytes: 32 * gib, availableSafeRamBytes: 24 * gib },
      context: { selectedTokens: config.contextWindowTokens, evidence: { contextOffloadBudgetBytes: config.contextOffloadBudgetBytes, selectedContextResidentBytes: mib } },
      offload: { residentMemoryItems: config.memoryResidentItems, estimatedSlowdownPercent: config.memoryOffloadSlowdownPercent,
        benchmark: { storageBytesPerSecond: config.storageBytesPerSecond } }
    } as WorkingMemoryResourcePlan)) } as unknown as ResourcePlanner });
    const saved = await x.service.updateConfig("brain", { ...config, systemRamMode: "manual", systemRamSharePercent: 85 });
    expect(saved.config.systemRamSharePercent).toBe(85); expect(consume).toHaveBeenCalledOnce();
    expect(applyPending).toHaveBeenCalledTimes(2); expect(update).toHaveBeenCalledOnce(); expect(query).not.toHaveBeenCalled();
    expect(x.internal.pendingChatOutputs.size).toBe(0); expect(x.internal.liveChatTurns.size).toBe(0);
    core.requireEndedReviewCleanup(cleanupHold, x.expectation);
    expect(() => core.requireEndedReviewCleanup({ kind: "ending-cleanup" } as ChatOutputReviewHold, x.expectation))
      .toThrow(/actual ended review cleanup/);
    expect(() => core.requireEndedReviewCleanup(cleanupHold, {} as ChatOutputReceiveExpectation))
      .toThrow(/actual ended review cleanup/);
    await core.releaseReviewedOutput(cleanupHold); await core.releaseReviewedOutput(cleanupHold);
    expect((x.service as unknown as { agentParentOutputReviewStages: Map<unknown, unknown> }).agentParentOutputReviewStages.size).toBe(0);
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM host_chat_results").get()!.n).toBe(1);
    expect(x.stream).toHaveBeenCalledOnce(); expect(x.ack).toHaveBeenCalledOnce();
    expect(x.retry).not.toHaveBeenCalled(); expect(x.resume).not.toHaveBeenCalled();
  });

  it("continues the same paused internal consumer once after an actual admitted header transition", async () => {
    const reserve = vi.spyOn(diskSpace, "adaptiveDiskReserve").mockReturnValue(1024 ** 3);
    cleanups.push(async () => { reserve.mockRestore(); });
    const x = await fixture(), result = await x.service.chat("brain", "hello", undefined, undefined, "logical-turn");
    const review = await internalHeaderReview(x), target = x.target, action = result.proposedActions![0];
    const path = String(x.f.db.prepare("SELECT path FROM host_chat_results").get()!.path), body = await readFile(path);
    let denied = false;
    x.onServiceRead(async () => { if (!denied) { denied = true; throw new Error("one actual internal scratch admission denied"); } });
    const consume = vi.fn(async (actual: ChatResult) => {
      expect(actual).toBe(result); expect(actual.brain.config.systemRamSharePercent).toBe(85);
      return { committed: true, detail: "one exact scalar consumption" };
    });
    const pending = consumeInternalChatOutput("clock", result, x.service, consume); void pending.catch(() => undefined);
    await vi.waitFor(() => expect((x.internal.pendingChatOutputs.get("brain") as { phase?: string })?.phase).toBe("held"));
    expect(consume).not.toHaveBeenCalled();
    await x.service.updateConfig("brain", { ...review.config, systemRamMode: "manual", systemRamSharePercent: 85 });
    await expect(pending).resolves.toEqual({ committed: true, detail: "one exact scalar consumption" });
    expect(consume).toHaveBeenCalledOnce(); expect(result.proposedActions![0]).toBe(action); expect(x.target).toEqual(target);
    expect((await readFile(path)).equals(body)).toBe(true); expect(review.query).not.toHaveBeenCalled(); expect(review.update).toHaveBeenCalledOnce();
    expect(x.internal.pendingChatOutputs.size).toBe(0); expect(x.internal.liveChatTurns.size).toBe(0);
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
    expect(x.stream).toHaveBeenCalledOnce(); expect(x.ack).toHaveBeenCalledOnce(); expect(x.retry).not.toHaveBeenCalled(); expect(x.resume).not.toHaveBeenCalled();
  });

  it("retains an interrupted header transition and refuses changed actions before the same consumer can continue", async () => {
    const reserve = vi.spyOn(diskSpace, "adaptiveDiskReserve").mockReturnValue(1024 ** 3);
    cleanups.push(async () => { reserve.mockRestore(); });
    const x = await fixture(), result = await x.service.chat("brain", "hello", undefined, undefined, "logical-turn");
    const review = await internalHeaderReview(x), core = chatOutputCustodyFor(result)!;
    let denied = false;
    x.onServiceRead(async () => { if (!denied) { denied = true; throw new Error("one actual internal scratch admission denied"); } });
    const consume = vi.fn(async () => ({ committed: true, detail: "one repaired scalar consumption" }));
    const pending = consumeInternalChatOutput("clock", result, x.service, consume); void pending.catch(() => undefined);
    await vi.waitFor(() => expect((x.internal.pendingChatOutputs.get("brain") as { phase?: string })?.phase).toBe("held"));
    const cap = x.internal.pendingChatOutputs.get("brain")?.continuation;
    if (!(cap instanceof ChatOutputPendingContinuation)) throw new Error("Actual internal scalar scope has no retained Service continuation.");
    const rebind = vi.spyOn(NonDesktopChatOutputParticipant.prototype, "rebindHeaderTransition")
      .mockImplementationOnce(() => { throw new Error("exact admitted header rebind interrupted"); });
    cleanups.push(async () => { rebind.mockRestore(); });
    await expect(x.service.updateConfig("brain", { ...review.config, systemRamMode: "manual", systemRamSharePercent: 85 }))
      .rejects.toThrow(/header rebind interrupted/);
    expect(result.brain.config.systemRamSharePercent).toBe(85); expect(consume).not.toHaveBeenCalled();
    expect(() => core.requireResult(result)).toThrow(/exact admitted header transition/);
    const action = result.proposedActions![0]!, original = action.arguments;
    action.arguments = { changedAfterInterruptedRebind: true };
    await expect(cap.continue()).rejects.toThrow(/source changed/); expect(consume).not.toHaveBeenCalled();
    // TEST-ONLY restoration of the exact original reference. Production never
    // resets a graph or repeats an effect to repair an unknown edited source.
    action.arguments = original;
    expect(await cap.continue()).toBe(result);
    await expect(pending).resolves.toEqual({ committed: true, detail: "one repaired scalar consumption" });
    expect(consume).toHaveBeenCalledOnce(); expect(review.update).toHaveBeenCalledOnce();
    expect(x.internal.pendingChatOutputs.size).toBe(0); expect(x.internal.liveChatTurns.size).toBe(0);
    expect(x.f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
    expect(x.stream).toHaveBeenCalledOnce(); expect(x.ack).toHaveBeenCalledOnce(); expect(x.retry).not.toHaveBeenCalled(); expect(x.resume).not.toHaveBeenCalled();
  });
});
