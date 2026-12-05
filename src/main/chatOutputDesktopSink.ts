import { createHmac, randomBytes, randomUUID, timingSafeEqual } from "node:crypto";
import type { IpcMainInvokeEvent, WebContents, WebFrameMain } from "electron";
import type { ChatResult, ChatReplyCommittedStreamEvent, ChatStreamEvent } from "../shared/types";
import { checkedChatOutputDesktopReceipt, type ChatOutputDesktopReceipt, type ChatOutputRecoveryNotice } from "../shared/chatOutputDesktop";
import { MainChatResultCustody, chatOutputCustodyFor } from "./chatOutputCustody";
import { HostReceiveRamLease } from "./sharedResourceRegistry";
import { publicMediaSelectionResult } from "./taskMediaPresentation";
import { IPC } from "../shared/ipc";

const issuance = {}, sinks = new WeakSet<ChatOutputDesktopSink>(), publications = new WeakSet<ChatOutputDesktopPublication>();
// Pending/uncertain copies remain strongly owned. Retired ACK retries use a
// process-private receipt authenticator, not a cache retaining full replies.
const pending = new Map<string, ChatOutputDesktopSink>();
const receiptKey = randomBytes(32);

class DesktopActor {
  readonly sender: WebContents;
  readonly frame: WebFrameMain;
  readonly pid: number;
  private readonly frameToken: string;
  private readonly frameProcess: number;
  constructor(sender: WebContents, frame: WebFrameMain | null, private readonly registry: typeof import("electron").webContents) {
    if (!sender || !frame || typeof registry?.fromId !== "function" || registry.fromId(sender.id) !== sender ||
        sender.isDestroyed() || sender.mainFrame !== frame || frame.top !== frame)
      throw new Error("Desktop chat copy requires its actual trusted top-level Electron sender.");
    this.sender = sender; this.frame = frame; this.pid = sender.getOSProcessId();
    this.frameToken = frame.frameToken; this.frameProcess = frame.processId;
    if (!Number.isSafeInteger(this.pid) || this.pid < 1 || this.pid === process.pid || !this.frameToken)
      throw new Error("Desktop chat copy requires its actual renderer process.");
    this.require();
  }
  require(event?: IpcMainInvokeEvent): void {
    if (this.sender.isDestroyed() || this.registry.fromId(this.sender.id) !== this.sender || this.sender.mainFrame !== this.frame ||
        this.frame.top !== this.frame || this.frame.frameToken !== this.frameToken || this.frame.processId !== this.frameProcess ||
        this.sender.getOSProcessId() !== this.pid || event && (event.sender !== this.sender || event.senderFrame !== this.frame))
      throw new Error("Desktop chat copy retains a disconnected or different renderer owner.");
  }
  binding(): readonly (string | number)[] {
    this.require(); return [this.sender.id, this.frameToken, this.frameProcess, this.pid];
  }
}
function receiptNonce(actor: DesktopActor, receipt: Omit<ChatOutputDesktopReceipt, "nonce">): string {
  return createHmac("sha256", receiptKey).update(JSON.stringify([actor.binding(), receipt.format, receipt.version,
    receipt.sinkId, receipt.brainId, receipt.turnId, receipt.resultSha256])).digest("hex");
}

export class ChatOutputDesktopSink {
  readonly #receipt: Readonly<ChatOutputDesktopReceipt>;
  #adopted = false;
  #leaseRetired = false;
  #retiring?: Promise<void>;
  private constructor(key: object, private readonly actor: DesktopActor, private readonly result: ChatResult,
    private readonly custody: MainChatResultCustody, private readonly lease: HostReceiveRamLease, private readonly processBirth: string) {
    if (key !== issuance || !(custody instanceof MainChatResultCustody) || !(lease instanceof HostReceiveRamLease) || !processBirth)
      throw new Error("Desktop sink requires its actual result/resource issuance.");
    const target = custody.delivery();
    const scalar = { format: "omni-desktop-chat-copy", version: 1, sinkId: randomUUID(),
      brainId: target.brainId, turnId: target.turnId, resultSha256: target.resultSha256 } as const;
    this.#receipt = checkedChatOutputDesktopReceipt({ ...scalar, nonce: receiptNonce(actor, scalar) });
    sinks.add(this);
  }
  static async issue(event: IpcMainInvokeEvent, result: ChatResult, custody: MainChatResultCustody): Promise<ChatOutputDesktopSink> {
    if (!(custody instanceof MainChatResultCustody)) throw new Error("Desktop copy has no actual result custodian.");
    const native = await import("electron");
    return this.issueActor(new DesktopActor(event.sender, event.senderFrame, native.webContents), result, custody);
  }
  static async issueStream(sender: WebContents, result: ChatResult, custody: MainChatResultCustody): Promise<ChatOutputDesktopSink> {
    const native = await import("electron");
    return this.issueActor(new DesktopActor(sender, sender.mainFrame, native.webContents), result, custody);
  }
  private static async issueActor(actor: DesktopActor, result: ChatResult, custody: MainChatResultCustody): Promise<ChatOutputDesktopSink> {
    custody.requireResult(result);
    const current = (): void => { actor.require(); custody.requireResult(result); };
    const lease = await custody.admitDesktopCopy(result, actor.pid, current);
    try {
      current();
      const sink = new ChatOutputDesktopSink(issuance, actor, result, custody, lease, custody.desktopCopyProcessBirth(lease, actor.pid));
      custody.attachDesktopSink(sink); pending.set(sink.#receipt.sinkId, sink);
      return sink;
    } catch (error) {
      // No payload or receipt has escaped this issuer. Retire only this real
      // allocation, through its actual newer global sample; failure remains
      // strongly retained by Core and must settle before another copy grant.
      try { await custody.retireUnusedDesktopCopy(lease); } catch { /* Retained cleanup is not successful delivery. */ }
      throw error;
    }
  }
  holdsAllocation(lease: HostReceiveRamLease, custody: MainChatResultCustody): boolean {
    if (!sinks.has(this) || this.custody !== custody) throw new Error("Desktop allocation has another issued sink owner.");
    return this.lease === lease;
  }
  requireResult(result: ChatResult, custody: MainChatResultCustody): void {
    if (!sinks.has(this) || this.#leaseRetired || this.result !== result || this.custody !== custody)
      throw new Error("Desktop copy has another actual result/custody owner.");
    this.actor.require(); custody.requireResult(result); this.lease.require();
    if (custody.desktopCopyProcessBirth(this.lease, this.actor.pid) !== this.processBirth)
      throw new Error("Desktop copy changed its actual observed process birth.");
  }
  requireRetired(custody: MainChatResultCustody): void {
    if (!sinks.has(this) || this.custody !== custody || !this.#adopted || !this.#leaseRetired)
      throw new Error("Desktop copy has not crossed its actual adoption/allocation boundary.");
  }
  receipt(): Readonly<ChatOutputDesktopReceipt> { this.requireResult(this.result, this.custody); return this.#receipt; }
  requireSender(sender: WebContents): void {
    if (this.actor.sender !== sender) throw new Error("Desktop stream has another actual renderer owner.");
    this.requireResult(this.result, this.custody);
  }
  requireActor(event: IpcMainInvokeEvent): void { this.actor.require(event); }
  async acknowledge(event: IpcMainInvokeEvent, value: unknown): Promise<void> {
    const receipt = checkedChatOutputDesktopReceipt(value); this.actor.require(event);
    if (Object.keys(this.#receipt).some(key => receipt[key as keyof ChatOutputDesktopReceipt] !== this.#receipt[key as keyof ChatOutputDesktopReceipt]))
      throw new Error("Desktop adoption belongs to another actual copy/turn.");
    this.#adopted = true;
    await this.retireAfterAdoption();
  }
  async retireAfterAdoption(): Promise<void> {
    if (!sinks.has(this) || !this.#adopted) throw new Error("Desktop copy awaits its actual renderer adoption/discard.");
    if (this.#retiring) return this.#retiring;
    const operation = (async () => {
      if (!this.#leaseRetired) { await this.lease.endAllocationPhase(); this.#leaseRetired = true; }
      // Core checks the actual typed sink and remembers an idempotent retired
      // owner if its later storage/config cleanup needs another finite retry.
      await this.custody.desktopSinkRetired(this);
      pending.delete(this.#receipt.sinkId);
    })();
    this.#retiring = operation;
    try { await operation; } finally { this.#retiring = undefined; }
  }
  static pendingAcknowledgement(value: unknown): ChatOutputDesktopSink | undefined {
    const receipt = checkedChatOutputDesktopReceipt(value), sink = pending.get(receipt.sinkId);
    if (sink && !sinks.has(sink)) throw new Error("No actual pending desktop copy matches this adoption.");
    return sink;
  }
}

export interface ChatOutputDesktopEnvelope {
  format: "omni-desktop-chat-result";
  version: 1;
  result: ChatResult;
  receipt: Readonly<ChatOutputDesktopReceipt>;
}
const terminalPreparations = new WeakMap<ChatResult, WeakMap<WebContents, Promise<ChatOutputDesktopPublication>>>();
export class ChatOutputDesktopPublication {
  #closed = false;
  #payloadReturned = false;
  #returning = false;
  #payload?: ChatOutputDesktopEnvelope;
  private constructor(key: object, private readonly result: ChatResult, private readonly custody: MainChatResultCustody,
    private readonly sink: ChatOutputDesktopSink, private readonly kind: "stream" | "terminal" | "host-terminal") {
    if (key !== issuance || !sinks.has(sink)) throw new Error("Desktop publication requires its actual admitted sink.");
    publications.add(this);
  }
  static async issue(event: IpcMainInvokeEvent, result: ChatResult, custody: MainChatResultCustody): Promise<ChatOutputDesktopPublication> {
    let entries = terminalPreparations.get(result);
    if (!entries) { entries = new WeakMap(); terminalPreparations.set(result, entries); }
    let operation = entries.get(event.sender);
    if (!operation) {
      operation = (async () => {
        const sink = await ChatOutputDesktopSink.issue(event, result, custody);
        const publication = new ChatOutputDesktopPublication(issuance, result, custody, sink, "terminal");
        custody.attachDesktopPublication(publication); return publication;
      })();
      entries.set(event.sender, operation);
    }
    let publication: ChatOutputDesktopPublication;
    try { publication = await operation; }
    catch (error) { if (entries.get(event.sender) === operation) entries.delete(event.sender); throw error; }
    if (publication.result !== result || publication.custody !== custody || publication.#payloadReturned)
      throw new Error("Desktop terminal publication cannot repeat an already returned or different copy.");
    publication.sink.requireActor(event); return publication;
  }
  static async issueStream(sender: WebContents, result: ChatResult, custody: MainChatResultCustody): Promise<ChatOutputDesktopPublication> {
    const sink = await ChatOutputDesktopSink.issueStream(sender, result, custody);
    const publication = new ChatOutputDesktopPublication(issuance, result, custody, sink, "stream");
    custody.attachDesktopPublication(publication); return publication;
  }
  /** Main-initiated chat has a real desktop actor but no renderer invocation. */
  static async issueHost(sender: WebContents, result: ChatResult, custody: MainChatResultCustody): Promise<ChatOutputDesktopPublication> {
    let entries = terminalPreparations.get(result);
    if (!entries) { entries = new WeakMap(); terminalPreparations.set(result, entries); }
    let operation = entries.get(sender);
    if (!operation) {
      operation = (async () => {
        const sink = await ChatOutputDesktopSink.issueStream(sender, result, custody);
        const publication = new ChatOutputDesktopPublication(issuance, result, custody, sink, "host-terminal");
        custody.attachDesktopPublication(publication); return publication;
      })();
      entries.set(sender, operation);
    }
    let publication: ChatOutputDesktopPublication;
    try { publication = await operation; }
    catch (error) { if (entries.get(sender) === operation) entries.delete(sender); throw error; }
    if (publication.kind !== "host-terminal" || publication.result !== result || publication.custody !== custody)
      throw new Error("Host terminal output belongs to another actual producer.");
    if (!publication.#closed) publication.sink.requireSender(sender);
    return publication;
  }
  async sendHost(sender: WebContents): Promise<void> {
    if (this.kind !== "host-terminal" || !publications.has(this)) throw new Error("No actual Main-initiated desktop publication.");
    if (!this.#closed) {
      this.requireResult(this.result, this.custody); this.sink.requireSender(sender);
      this.#payload ??= { format: "omni-desktop-chat-result", version: 1, result: publicMediaSelectionResult(this.result), receipt: this.sink.receipt() };
      // A synchronous failure has not emitted this publication. Retain this
      // exact admitted envelope for recovery; never generate/copy it again.
      sender.send(IPC.chat.hostResult, this.#payload);
      this.#payloadReturned = true; this.#closed = true;
    }
    await this.custody.closeDesktopPublication(this);
  }
  isTerminal(custody: MainChatResultCustody): boolean {
    if (!publications.has(this) || this.custody !== custody) throw new Error("Desktop producer has another actual custodian.");
    return this.kind === "terminal" || this.kind === "host-terminal";
  }
  streamReceipt(sender: WebContents): Readonly<ChatOutputDesktopReceipt> {
    if (this.kind !== "stream") throw new Error("Desktop producer is not an actual stream publication.");
    this.requireResult(this.result, this.custody); this.sink.requireSender(sender); return this.sink.receipt();
  }
  async streamEmitted(): Promise<void> {
    if (this.kind !== "stream") throw new Error("Desktop producer is not an actual stream publication.");
    if (!publications.has(this)) throw new Error("Desktop stream producer has another issuance.");
    // Its receiver may have acknowledged during the actual synchronous send;
    // adoption does not undo the producer's already-emitted boundary.
    if (!this.#closed) { this.custody.requireResult(this.result); this.#closed = true; }
    await this.custody.closeDesktopPublication(this);
  }
  requireResult(result: ChatResult, custody: MainChatResultCustody): void {
    if (!publications.has(this) || this.result !== result || this.custody !== custody || this.#closed)
      throw new Error("Desktop publication changed its actual result/producer owner.");
    this.sink.requireResult(result, custody);
  }
  requireClosed(custody: MainChatResultCustody): void {
    if (!publications.has(this) || this.custody !== custody || !this.#closed || this.isTerminal(custody) && !this.#payload)
      throw new Error("Desktop publication has not reached its actual terminal IPC return.");
  }
  async payload(): Promise<ChatOutputDesktopEnvelope> {
    if (this.kind !== "terminal") throw new Error("Stream publication cannot close the terminal result producer.");
    if (this.#payloadReturned) throw new Error("Desktop terminal publication has already returned its admitted copy.");
    if (this.#returning) throw new Error("Desktop terminal publication is already returning its one admitted copy.");
    this.#returning = true;
    try {
      if (!this.#closed) {
        this.requireResult(this.result, this.custody);
        this.#payload = { format: "omni-desktop-chat-result", version: 1, result: publicMediaSelectionResult(this.result), receipt: this.sink.receipt() };
        this.#closed = true;
      }
      await this.custody.closeDesktopPublication(this);
      this.#payloadReturned = true; return this.#payload!;
    } finally { this.#returning = false; }
  }
}

const streamTargets = new WeakMap<object, () => readonly WebContents[]>();
const streamCohorts = new WeakSet<DesktopChatReplyCopies>();
const streamEvents = new WeakMap<object, DesktopChatReplyCopies>();
const streamSourceViews = new WeakMap<object, ChatOutputStreamSource>();
const issuedStreamSources = new WeakSet<ChatOutputStreamSource>();
const streamPreparations = new WeakMap<object, WeakMap<ChatResult, DesktopChatReplyCopies>>();

/** Original Main event/result ownership only. This does not grant a copy,
 * serialization allocation, remote delivery, tool effect or terminal close. */
export class ChatOutputStreamSource {
  readonly #cohort: DesktopChatReplyCopies;
  readonly #event: ChatReplyCommittedStreamEvent;
  readonly #originalResult: ChatResult;
  readonly #originalCustody: MainChatResultCustody;
  readonly #brainId: string;
  readonly #turnId: string;
  private constructor(key: object, cohort: DesktopChatReplyCopies,
    event: ChatReplyCommittedStreamEvent, originalResult: ChatResult,
    originalCustody: MainChatResultCustody) {
    if (key !== issuance) throw new Error("Chat stream source requires its actual Main issuer.");
    this.#cohort = cohort; this.#event = event; this.#originalResult = originalResult; this.#originalCustody = originalCustody;
    const delivery = originalCustody.delivery(); this.#brainId = delivery.brainId; this.#turnId = delivery.turnId;
    issuedStreamSources.add(this); Object.freeze(this);
  }
  static issue(key: object, cohort: DesktopChatReplyCopies, event: ChatReplyCommittedStreamEvent,
    result: ChatResult, custody: MainChatResultCustody): ChatOutputStreamSource {
    if (key !== issuance || !streamCohorts.has(cohort) || streamEvents.get(event) !== cohort)
      throw new Error("Chat stream source has no actual bound event producer.");
    return new ChatOutputStreamSource(key, cohort, event, result, custody);
  }
  require(actualEvent: unknown): void {
    if (!issuedStreamSources.has(this) || actualEvent !== this.#event || streamEvents.get(this.#event) !== this.#cohort ||
        this.#event.humanMessage !== this.#originalResult.humanMessage || this.#event.brainMessage !== this.#originalResult.brainMessage ||
        this.#event.brainId !== this.#brainId || this.#event.turnId !== this.#turnId)
      throw new Error("Chat stream copy has another issued source/event projection.");
    this.#originalCustody.requireResult(this.#originalResult);
  }
  get result(): ChatResult { this.require(this.#event); return this.#originalResult; }
  get custody(): MainChatResultCustody { this.require(this.#event); return this.#originalCustody; }
}
export function chatOutputStreamSource(actualEvent: unknown): ChatOutputStreamSource | undefined {
  const view = actualEvent && typeof actualEvent === "object" ? streamSourceViews.get(actualEvent) : undefined;
  view?.require(actualEvent); return view;
}
/** Main registers the actual Studio inventory, never renderer-provided IDs. */
export function registerDesktopChatStreamTargets(controller: object, targets: () => readonly WebContents[]): () => void {
  if (streamTargets.has(controller)) throw new Error("Desktop chat stream targets are already registered.");
  streamTargets.set(controller, targets);
  return () => { if (streamTargets.get(controller) === targets) streamTargets.delete(controller); };
}

export class DesktopChatReplyCopies {
  #event?: ChatReplyCommittedStreamEvent;
  #preparing?: Promise<void>;
  readonly #copies = new Map<WebContents, ChatOutputDesktopPublication>();
  private constructor(key: object, private readonly result: ChatResult, private readonly custody: MainChatResultCustody,
    private readonly targets: readonly WebContents[]) {
    if (key !== issuance) throw new Error("Desktop reply cohort requires actual admitted publications.");
    streamCohorts.add(this);
  }
  static async issue(controller: object, result: ChatResult): Promise<DesktopChatReplyCopies | undefined> {
    const custody = chatOutputCustodyFor(result), targets = streamTargets.get(controller);
    if (!custody) return undefined;
    custody.requireResult(result);
    let entries = streamPreparations.get(controller);
    if (!entries) { entries = new WeakMap(); streamPreparations.set(controller, entries); }
    let cohort = entries.get(result);
    if (!cohort) {
      cohort = new DesktopChatReplyCopies(issuance, result, custody, [...new Set(targets?.() ?? [])]);
      // Keep the actual partially admitted cohort before the first await. A
      // later receiver's denial cannot strand earlier real publications.
      entries.set(result, cohort);
    }
    await cohort.prepare(); return cohort;
  }
  private async prepare(): Promise<void> {
    if (this.#preparing) return this.#preparing;
    if (this.#event) throw new Error("Desktop reply preparation cannot repeat an already published event.");
    const operation = (async () => {
      for (const sender of this.targets) {
        if (this.#copies.has(sender)) { this.#copies.get(sender)!.streamReceipt(sender); continue; }
        if (sender.isDestroyed()) continue;
        this.#copies.set(sender, await ChatOutputDesktopPublication.issueStream(sender, this.result, this.custody));
      }
      for (const [sender, publication] of this.#copies) publication.streamReceipt(sender);
    })();
    this.#preparing = operation;
    try { await operation; } finally { this.#preparing = undefined; }
  }
  bind(event: ChatStreamEvent): void {
    const delivery = this.custody.delivery();
    if (!streamCohorts.has(this) || this.#event || event.type !== "chat-reply-committed" ||
        event.brainId !== delivery.brainId || event.turnId !== delivery.turnId ||
        event.humanMessage !== this.result.humanMessage || event.brainMessage !== this.result.brainMessage)
      throw new Error("Desktop stream lost its actual admitted reply projection.");
    this.custody.requireResult(this.result);
    for (const [sender, publication] of this.#copies) publication.streamReceipt(sender);
    this.#event = event; streamEvents.set(event, this);
    streamSourceViews.set(event, ChatOutputStreamSource.issue(issuance, this, event, this.result, this.custody));
  }
  payload(event: unknown, sender: WebContents): ChatReplyCommittedStreamEvent | undefined {
    if (!streamCohorts.has(this) || event !== this.#event) throw new Error("Desktop stream changed its actual publication.");
    const publication = this.#copies.get(sender);
    // A window created during asynchronous admission has no allocation grant.
    if (!publication) return undefined;
    return { ...this.#event!, desktopOutputCopy: publication.streamReceipt(sender) };
  }
  async emitted(): Promise<void> {
    if (!streamCohorts.has(this) || !this.#event) throw new Error("Desktop stream was not published by its actual producer.");
    for (const publication of this.#copies.values()) await publication.streamEmitted();
  }
}
export function desktopChatStreamPayload(event: unknown, sender: WebContents): unknown {
  return event && typeof event === "object" && streamEvents.has(event) ? streamEvents.get(event)!.payload(event, sender) : event;
}

/** Called at the terminal trusted IPC boundary; legacy/disconnected results
 * have no native custody and gain no new capability from a shaped payload. */
export async function publishDesktopChatResult(event: IpcMainInvokeEvent, result: ChatResult): Promise<ChatResult | ChatOutputDesktopEnvelope> {
  const custody = chatOutputCustodyFor(result);
  if (!custody) return publicMediaSelectionResult(result);
  return (await ChatOutputDesktopPublication.issue(event, result, custody)).payload();
}
/** Terminal return can need more RAM than the earlier message-only event.
 * Hold the actual result/caller and retry only this publication, never send(),
 * action dispatch or neural generation. No serialized error flag issues it. */
export async function publishDesktopChatResultWithRecovery(event: IpcMainInvokeEvent, result: ChatResult,
  service: { holdChatOutputForPresentation(result: ChatResult, cause: unknown): {
    readonly brainId: string; readonly turnId: string; require(): void;
    waitForRecovery(): Promise<void>; continue(): Promise<ChatResult>;
  } },
  notify: (notice: ChatOutputRecoveryNotice) => void): Promise<ChatResult | ChatOutputDesktopEnvelope> {
  for (;;) {
    try { return await publishDesktopChatResult(event, result); }
    catch (error) {
      if (!chatOutputCustodyFor(result)) throw error;
      const cap = service.holdChatOutputForPresentation(result, error); cap.require();
      if (cap.brainId !== result.brain.id) throw new Error("Terminal delivery recovery changed its actual brain owner.");
      const notice = (state: "held" | "resuming", text: string) => {
        try { notify({ format: "omni-chat-output-recovery-notice", version: 1, brainId: cap.brainId, turnId: cap.turnId, state, notice: text }); }
        catch { /* A lost display is not successful delivery or permission to discard the source. */ }
      };
      notice("held", "Reply retained · review delivery status or increase allocated RAM to continue.");
      await cap.waitForRecovery(); cap.require();
      if (await cap.continue() !== result) throw new Error("Terminal recovery replaced its actual retained result.");
      notice("resuming", "Delivering the retained reply · no new generation.");
    }
  }
}
/** IDE sockets never receive rich results or own their terminal lifetime. The
 * exact source remains in the app when the actual desktop actor is absent. */
export async function publishHostDesktopChatResultWithRecovery(target: () => WebContents | undefined, result: ChatResult,
  service: Parameters<typeof publishDesktopChatResultWithRecovery>[2],
  notify: (notice: ChatOutputRecoveryNotice) => void): Promise<void> {
  for (;;) {
    try {
      const sender = target();
      if (!sender || sender.isDestroyed()) throw new Error("Open the desktop app to present this retained IDE reply.");
      const custody = chatOutputCustodyFor(result);
      if (custody) await (await ChatOutputDesktopPublication.issueHost(sender, result, custody)).sendHost(sender);
      else sender.send(IPC.chat.hostResult, { format: "omni-host-legacy-chat-result", version: 1, result: publicMediaSelectionResult(result) });
      return;
    } catch (error) {
      if (!chatOutputCustodyFor(result)) throw error;
      const cap = service.holdChatOutputForPresentation(result, error); cap.require();
      try { notify({ format: "omni-chat-output-recovery-notice", version: 1, brainId: cap.brainId, turnId: cap.turnId,
        state: "held", notice: "IDE reply retained in the app · open its chat or review delivery resources to continue." }); } catch { /* Not a delivery receipt. */ }
      await cap.waitForRecovery(); cap.require();
      if (await cap.continue() !== result) throw new Error("Host terminal recovery replaced its exact original result.");
    }
  }
}
export async function acknowledgeDesktopChatCopy(event: IpcMainInvokeEvent, receipt: unknown): Promise<void> {
  const sink = ChatOutputDesktopSink.pendingAcknowledgement(receipt);
  if (sink) { await sink.acknowledge(event, receipt); return; }
  // This can only acknowledge an already-issued scalar receipt for this exact
  // still-current native frame. It cannot allocate, retire an unknown lease,
  // obtain the body, issue a Worker ACK or authorize configuration changes.
  const checked = checkedChatOutputDesktopReceipt(receipt);
  if (!/^[a-f0-9]{64}$/.test(checked.nonce)) throw new Error("No actual pending or retired desktop copy matches this adoption.");
  const native = await import("electron");
  const actor = new DesktopActor(event.sender, event.senderFrame, native.webContents);
  const expected = Buffer.from(receiptNonce(actor, checked), "hex");
  if (!timingSafeEqual(Buffer.from(checked.nonce, "hex"), expected))
    throw new Error("No actual retired desktop copy matches this adoption.");
}
