import { createHash, randomUUID } from "node:crypto";
import type { EventEmitter } from "node:events";
import { readFile, rename, writeFile } from "node:fs/promises";
import type { IncomingMessage, ServerResponse } from "node:http";
import { join } from "node:path";
import { normalizeCognitionProgress } from "../shared/cognition";
import { checkedBestWorkSteeringRequest, type BestWorkSteeringRequest } from "../shared/bestWorkSteering";
import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";
import type { MobileToolReview, MobileToolReviewChoice } from "../shared/mobileToolReview";
import type { ActionEvent, BrainDocument, ChatStreamEvent, McpServerRegistrationRequest, McpServerSummary } from "../shared/types";
import type { IdeActionProjection, IdeActiveTurn, IdeCapabilities, IdeChatAcknowledgement, IdeChatRequest,
  IdeSessionEvent, IdeSessionSnapshot, IdeTurnState, IdeWorkspaceAcknowledgement, IdeWorkspaceRegistration } from "../shared/ideSession";

const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const MAX_BODY = 128 * 1024, MAX_REPLAY_BYTES = 512 * 1024, MAX_TEXT = 65_536;
const TERMINAL = new Set<IdeTurnState>(["completed", "cancelled", "failed", "paused"]);
type Projection = IdeSessionEvent extends infer T ? T extends IdeSessionEvent ? Omit<T, "protocolVersion" | "brainId" | "sequence" | "createdAt"> : never : never;
interface IdeActions extends EventEmitter {
  cancel(brainId: string, turnId?: string): number;
  ideActionReview?(brainId: string, turnId: string, actionEventId: string): MobileToolReview | undefined;
  resolveIdeActionReview?(brainId: string, turnId: string, actionEventId: string, reviewId: string,
    choice: MobileToolReviewChoice, origin?: HostActionOriginAuthority): Promise<ActionEvent["state"]>;
}
export interface IdeRequestAuthority { deviceId: string; deviceName: string; signal: AbortSignal; assertCurrent(): Promise<void>; }
interface WorkspaceOwner { deviceId: string; brainId: string; id: string; serverId: string; url: string; label: string; digest: string; }
export interface IdeSessionBridgeOptions {
  product: string; version: string; root: string; actions: IdeActions;
  readyBrain(brainId: string): Promise<BrainDocument>;
  /** Main owns this promise and the real terminal result publisher, never the socket. */
  dispatch(request: IdeChatRequest & { brainId: string }): Promise<void>;
  pause?(brainId: string, turnId: string): Promise<boolean>;
  bestWork?(request: BestWorkSteeringRequest): Promise<boolean>;
  workspaces?: {
    approve(review: { brainId: string; deviceName: string; label: string; url: string }, authority: IdeRequestAuthority): Promise<boolean>;
    list(brainId: string): Promise<McpServerSummary[]>;
    add(request: McpServerRegistrationRequest, assertCurrent: () => Promise<void>): Promise<McpServerSummary>;
    remove(brainId: string, serverId: string, assertCurrent: () => Promise<void>, expected?: { url: string; label: string }): Promise<boolean>;
    permissions(brainId: string): Promise<Array<{ toolId: string; level: string }>>;
  };
  replayLimit?: number;
}
interface Session {
  sequence: number; bytes: number;
  replay: Array<{ event: IdeSessionEvent; encoded: string; bytes: number }>;
  active: Map<string, IdeActiveTurn>;
  pendingActions: Map<string, IdeActionProjection>;
  requests: Map<string, string>;
  subscribers: Set<{ response: ServerResponse; close(): void }>;
}
export class IdeSessionError extends Error { constructor(readonly status: number, message: string) { super(message); } }
const id = (value: unknown, label: string): string => {
  if (typeof value !== "string" || !ID.test(value)) throw new IdeSessionError(400, `Invalid ${label}.`);
  return value;
};
const digest = (value: unknown) => createHash("sha256").update(JSON.stringify(value)).digest("hex");
const responseJson = (response: ServerResponse, status: number, value: unknown) => {
  response.writeHead(status, { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", "x-content-type-options": "nosniff" });
  response.end(JSON.stringify(value));
};
async function body(request: IncomingMessage): Promise<Record<string, unknown>> {
  let bytes = 0; const chunks: Buffer[] = [];
  for await (const chunk of request) { const data = Buffer.from(chunk); bytes += data.length;
    if (bytes > MAX_BODY) throw new IdeSessionError(413, "The IDE request is too large."); chunks.push(data); }
  try { const value = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(); return value;
  } catch { throw new IdeSessionError(400, "A JSON object is required."); }
}
function fields(value: Record<string, unknown>, allowed: readonly string[]): void {
  if (Object.keys(value).some(key => !allowed.includes(key))) throw new IdeSessionError(400, "Unsupported IDE request fields.");
}
function checkedChat(value: Record<string, unknown>): IdeChatRequest {
  fields(value, ["input", "turnId", "replacesTurnId"]);
  const input = typeof value.input === "string" ? value.input.trim() : "";
  if (!input || input.includes("\0") || Buffer.byteLength(input) > 65_536) throw new IdeSessionError(400, "Enter an IDE message of at most 64 KiB.");
  const turnId = id(value.turnId, "turn id"), replacesTurnId = value.replacesTurnId === undefined ? undefined : id(value.replacesTurnId, "replaced turn id");
  if (turnId === replacesTurnId) throw new IdeSessionError(400, "A Steer needs a distinct successor turn.");
  return { input, turnId, ...(replacesTurnId ? { replacesTurnId } : {}) };
}
function checkedWorkspace(value: Record<string, unknown>): IdeWorkspaceRegistration {
  fields(value, ["id", "label", "url", "bearerToken"]);
  const workspaceId = id(value.id, "workspace id");
  if (typeof value.label !== "string" || !value.label.trim() || /[\0\r\n]/.test(value.label))
    throw new IdeSessionError(400, "Invalid IDE workspace label.");
  let url: URL;
  try { url = new URL(typeof value.url === "string" ? value.url : ""); } catch { throw new IdeSessionError(400, "Invalid IDE workspace address."); }
  if (url.protocol !== "http:" || !["127.0.0.1", "[::1]"].includes(url.hostname) || !url.port ||
      url.pathname !== "/mcp" || url.search || url.hash || url.username || url.password || url.href !== value.url)
    throw new IdeSessionError(400, "The IDE workspace must use its exact loopback /mcp endpoint.");
  if (typeof value.bearerToken !== "string" || !/^[A-Za-z0-9_-]{40,256}$/.test(value.bearerToken))
    throw new IdeSessionError(400, "Invalid IDE workspace credential.");
  // Consent, ownership and the saved MCP row must use the same display label.
  const label = value.label.trim().slice(0, 120).replace(/[\uD800-\uDBFF]$/, "").trimEnd();
  if (!label) throw new IdeSessionError(400, "Invalid IDE workspace label.");
  return { id: workspaceId, label, url: url.href, bearerToken: value.bearerToken };
}
function wireState(state: string): IdeTurnState {
  if (state === "started" || state === "queued") return state;
  if (state === "complete" || state === "no-reply") return "completed";
  if (state === "suspended" || state === "detached") return "paused";
  if (state === "failed") return "failed";
  return "cancelled";
}

/** A bounded scalar observer of Main's existing session. No rich result is
 * retained, cloned or serialized here; committed bodies use the ledger route. */
export class IdeSessionBridge {
  private readonly sessions = new Map<string, Session>();
  private readonly committed = new WeakSet<IdeActiveTurn>();
  private readonly owners = new Map<string, WorkspaceOwner>();
  private readonly workspaceBusy = new Set<string>();
  private loadedOwners?: Promise<void>;
  private savingOwners: Promise<void> = Promise.resolve();
  private readonly observe = (event: ChatStreamEvent): void => { this.observeStream(event); };
  private readonly observeAction = (event: ActionEvent): void => {
    if (!event.chatTurnId) return;
    this.observeStream({ type: "chat-action", id: event.id, brainId: event.brainId, turnId: event.chatTurnId,
      sequence: 0, createdAt: event.updatedAt, actionEvent: event });
  };
  constructor(private readonly options: IdeSessionBridgeOptions) {
    options.actions.on("stream", this.observe); options.actions.on("event", this.observeAction);
  }
  dispose(): void {
    this.options.actions.off("stream", this.observe);
    this.options.actions.off("event", this.observeAction);
    for (const session of this.sessions.values()) for (const subscriber of session.subscribers) subscriber.close();
  }
  capabilities(): IdeCapabilities {
    return { protocolVersion: 1, product: this.options.product, version: this.options.version,
      capabilities: { session: true, events: true, chat: true, stop: true, steer: true, resume: false,
        pause: !!this.options.pause, bestWork: !!this.options.bestWork,
        approve: !!this.options.actions.ideActionReview && !!this.options.actions.resolveIdeActionReview, workspace: !!this.options.workspaces } };
  }
  private session(brainId: string): Session {
    let session = this.sessions.get(brainId);
    if (!session) {
      if (this.sessions.size >= 64) {
        const quiet = [...this.sessions].find(([, value]) => !value.active.size && !value.subscribers.size);
        if (quiet) this.sessions.delete(quiet[0]);
        else throw new IdeSessionError(503, "Too many active IDE sessions.");
      }
      session = { sequence: 0, bytes: 0, replay: [], active: new Map(), pendingActions: new Map(), requests: new Map(), subscribers: new Set() };
      this.sessions.set(brainId, session);
    }
    return session;
  }
  private publish(brainId: string, projection: Projection, createdAt = new Date().toISOString()): void {
    const session = this.session(brainId), event = { ...projection, protocolVersion: 1 as const, brainId, sequence: ++session.sequence, createdAt } as IdeSessionEvent;
    const encoded = JSON.stringify(event) + "\n", bytes = Buffer.byteLength(encoded);
    session.replay.push({ event, encoded, bytes }); session.bytes += bytes;
    while (session.replay.length > (this.options.replayLimit ?? 512) || session.bytes > MAX_REPLAY_BYTES) session.bytes -= session.replay.shift()!.bytes;
    for (const subscriber of session.subscribers) this.write(subscriber, encoded);
  }
  private write(subscriber: { response: ServerResponse; close(): void }, encoded: string): void {
    if (subscriber.response.destroyed || subscriber.response.writableLength + Buffer.byteLength(encoded) > MAX_REPLAY_BYTES) { subscriber.close(); return; }
    try { subscriber.response.write(encoded); } catch { subscriber.close(); }
  }
  private action(event: Extract<ChatStreamEvent, { type: "chat-action" }>): IdeActionProjection {
    const source = event.actionEvent, action = source.action;
    const projected: IdeActionProjection = { id: source.id, turnId: event.turnId, kind: action.kind, state: source.state,
      ...(typeof action.toolId === "string" ? { toolId: action.toolId } : {}),
      ...(typeof action.action === "string" ? { action: action.action } : {}),
      ...(typeof source.statusLabel === "string" ? { label: source.statusLabel.slice(0, 512) } : {}) };
    if (source.state === "approval-required") {
      const review = this.options.actions.ideActionReview?.(event.brainId, event.turnId, source.id);
      if (review && review.argumentDetails.length <= MAX_TEXT) projected.review = {
        actionEventId: review.actionEventId, reviewId: review.reviewId, toolId: review.toolId, action: review.action,
        argumentDetails: review.argumentDetails, expiresAt: review.expiresAt,
        ...(review.advisory && review.advisory.length <= 4096 ? { advisory: review.advisory } : {}) };
    }
    return projected;
  }
  private observeStream(event: ChatStreamEvent): void {
    if (!ID.test(event.brainId) || !ID.test(event.turnId)) return;
    let session: Session;
    try { session = this.session(event.brainId); } catch { return; } // This display observer cannot affect Main's work.
    const turn = session.active.get(event.turnId);
    try {
      if (event.type === "chat-state") {
        const state = wireState(event.state);
        if (TERMINAL.has(state)) session.active.delete(event.turnId);
        else if (turn) turn.state = state;
        else session.active.set(event.turnId, { turnId: event.turnId, state, createdAt: event.createdAt });
        this.publish(event.brainId, { type: "state", turnId: event.turnId, state, nativeState: event.state }, event.createdAt);
      } else if (event.type === "chat-token") {
        if (turn) {
          const combined = (turn.text ?? "") + event.delta;
          turn.textTruncated = turn.textTruncated === true || combined.length > MAX_TEXT;
          turn.text = combined.slice(-MAX_TEXT).replace(/^[\uDC00-\uDFFF]/, "");
        }
        for (let start = 0; start < event.delta.length; start += 8192) this.publish(event.brainId, { type: "token", turnId: event.turnId,
          delta: event.delta.slice(start, start + 8192),
          ...(event.outputTokens === undefined ? {} : { outputTokens: event.outputTokens }),
          ...(event.outputElapsedMs === undefined ? {} : { outputElapsedMs: event.outputElapsedMs }),
          ...(event.tokensPerSecond === undefined ? {} : { tokensPerSecond: event.tokensPerSecond }) }, event.createdAt);
      } else if (event.type === "chat-cognition") {
        const progress = normalizeCognitionProgress(event.progress);
        if (progress) { if (turn) turn.progress = progress; this.publish(event.brainId, { type: "cognition", turnId: event.turnId, progress }, event.createdAt); }
      } else if (event.type === "chat-input-accepted") {
        this.publish(event.brainId, { type: "input", turnId: event.turnId, input: event.humanMessage.content }, event.createdAt);
      } else if (event.type === "chat-action") {
        const action = this.action(event);
        if (action.review) {
          session.pendingActions.set(action.id, action);
          while (session.pendingActions.size > 64) session.pendingActions.delete(session.pendingActions.keys().next().value!);
        } else session.pendingActions.delete(action.id);
        if (turn) turn.actions = [...(turn.actions ?? []).filter(value => value.id !== action.id), action].slice(-64);
        this.publish(event.brainId, { type: "action", turnId: event.turnId, action }, event.createdAt);
      } else if (event.type === "chat-reply-committed") {
        // Stay busy until optional actions finish, but stop accepting directions.
        if (turn) this.committed.add(turn);
        // IDs only: reading or serializing the protected messages here would
        // create a new unadmitted native result/copy consumer.
        this.publish(event.brainId, { type: "commit", turnId: event.turnId,
          humanMessageId: event.humanMessage.id, brainMessageId: event.brainMessage.id }, event.createdAt);
      }
    } catch { /* An unavailable display projection never stops or retries a host effect. */ }
  }
  snapshot(brainId: string): IdeSessionSnapshot {
    const session = this.session(brainId);
    for (const [actionId, action] of session.pendingActions) {
      if (Date.parse(action.review?.expiresAt ?? "") <= Date.now() ||
          this.options.actions.ideActionReview?.(brainId, action.turnId, actionId)?.reviewId !== action.review?.reviewId) session.pendingActions.delete(actionId);
    }
    return { protocolVersion: 1, brainId, sequence: session.sequence, activeTurns: structuredClone([...session.active.values()]),
      pendingActions: structuredClone([...session.pendingActions.values()]), historyPath: `/v1/brains/${brainId}/messages` };
  }
  private requireActive(brainId: string, turnId: string): void {
    if (!this.session(brainId).active.has(turnId)) throw new IdeSessionError(409, "Refresh the active session before controlling this turn.");
  }
  private async send(brainId: string, request: IdeChatRequest, authority: IdeRequestAuthority): Promise<IdeChatAcknowledgement> {
    const brain = await this.options.readyBrain(brainId); await authority.assertCurrent();
    const session = this.session(brainId), hash = digest([request.input, request.replacesTurnId ?? null]);
    const previous = session.requests.get(request.turnId);
    if (previous && previous !== hash) throw new IdeSessionError(409, "This turn identity already belongs to different input.");
    if (previous) return { protocolVersion: 1, brainId, turnId: request.turnId, accepted: true, duplicate: true };
    if (session.active.has(request.turnId) || brain.messages.some(message => message.turnId === request.turnId))
      throw new IdeSessionError(409, "This turn is already present in the app. Refresh its history instead of sending it again.");
    if (request.replacesTurnId) {
      const previousTurn = session.active.get(request.replacesTurnId);
      if (!previousTurn || previousTurn.state !== "started" || this.committed.has(previousTurn))
        throw new IdeSessionError(409, "The original reply is no longer available to steer.");
    }
    if (session.active.size >= 64) throw new IdeSessionError(409, "Finish the existing queued turns first.");
    session.requests.set(request.turnId, hash);
    while (session.requests.size > 1024) {
      const retired = [...session.requests.keys()].find(turnId => !session.active.has(turnId));
      if (!retired) break; session.requests.delete(retired);
    }
    session.active.set(request.turnId, { turnId: request.turnId, state: "pending", createdAt: new Date().toISOString() });
    this.publish(brainId, { type: "state", turnId: request.turnId, state: "pending" });
    // No request/response/pairing abort signal crosses this handoff. Stop is
    // explicit and scoped; a disconnect only removes the observer below.
    void Promise.resolve().then(() => this.options.dispatch({ brainId, ...request })).catch(() => {
      if (session.active.delete(request.turnId)) this.publish(brainId, { type: "state", turnId: request.turnId, state: "failed", nativeState: "failed" });
    });
    return { protocolVersion: 1, brainId, turnId: request.turnId, accepted: true, duplicate: false };
  }
  private events(response: ServerResponse, brainId: string, after: number, authority: IdeRequestAuthority): void {
    const session = this.session(brainId);
    response.writeHead(200, { "content-type": "application/x-ndjson; charset=utf-8", "cache-control": "no-store", "x-content-type-options": "nosniff", connection: "keep-alive" });
    response.flushHeaders();
    const subscriber = { response, close: () => { session.subscribers.delete(subscriber); authority.signal.removeEventListener("abort", subscriber.close);
      response.off("close", subscriber.close); if (!response.writableEnded) response.end(); } };
    session.subscribers.add(subscriber); response.once("close", subscriber.close); authority.signal.addEventListener("abort", subscriber.close, { once: true });
    if (authority.signal.aborted) { subscriber.close(); return; }
    if (after > session.sequence || after < (session.replay[0]?.event.sequence ?? session.sequence + 1) - 1) {
      this.write(subscriber, JSON.stringify({ protocolVersion: 1, brainId, sequence: session.sequence, createdAt: new Date().toISOString(),
        type: "resync", reason: "replay-gap", sessionPath: `/v1/brains/${brainId}/ide/session` } satisfies IdeSessionEvent) + "\n");
    } else for (const item of session.replay) if (item.event.sequence > after) this.write(subscriber, item.encoded);
  }
  private async control(brainId: string, value: Record<string, unknown>, authority: IdeRequestAuthority): Promise<unknown> {
    const turnId = id(value.turnId, "turn id"), action = value.action;
    await this.options.readyBrain(brainId); await authority.assertCurrent();
    let requested = false, newTurnId: string | undefined;
    if (action === "stop" || action === "pause") {
      fields(value, ["action", "turnId"]); this.requireActive(brainId, turnId);
      if (action === "stop") requested = this.options.actions.cancel(brainId, turnId) > 0;
      else { if (!this.options.pause) throw new IdeSessionError(404, "Pause is unavailable."); requested = await this.options.pause(brainId, turnId); }
    } else if (action === "steer") {
      fields(value, ["action", "turnId", "newTurnId", "input"]);
      const request = checkedChat({ input: value.input, turnId: value.newTurnId, replacesTurnId: turnId });
      const ack = await this.send(brainId, request, authority); requested = ack.accepted; newTurnId = ack.turnId;
    } else if (action === "best-work") {
      fields(value, ["action", "turnId", "episodeId", "branchIndex", "text"]); this.requireActive(brainId, turnId);
      if (!this.options.bestWork) throw new IdeSessionError(404, "Best Work steering is unavailable.");
      let direction: BestWorkSteeringRequest;
      try { direction = checkedBestWorkSteeringRequest({ brainId, turnId, episodeId: value.episodeId, text: value.text,
        ...(value.branchIndex === undefined ? {} : { branchIndex: value.branchIndex }) }); }
      catch { throw new IdeSessionError(400, "Invalid Best Work direction."); }
      requested = await this.options.bestWork(direction);
    } else if (action === "approve") {
      fields(value, ["action", "turnId", "actionEventId", "reviewId", "choice"]);
      const actionEventId = id(value.actionEventId, "action event id"), reviewId = value.reviewId, choice = value.choice;
      const review = this.options.actions.ideActionReview?.(brainId, turnId, actionEventId);
      if (!this.options.actions.resolveIdeActionReview || typeof reviewId !== "string" || review?.reviewId !== reviewId ||
          !["approve", "decline"].includes(String(choice))) throw new IdeSessionError(409, "Review the exact current proposal before responding.");
      const origin: HostActionOriginAuthority = { revision: randomUUID(), signal: authority.signal, assertCurrent: authority.assertCurrent };
      try { await this.options.actions.resolveIdeActionReview(brainId, turnId, actionEventId, reviewId, choice as MobileToolReviewChoice, origin); requested = true; }
      catch { throw new IdeSessionError(409, "The app did not authorize this exact proposal. Refresh its permissions and review."); }
    } else throw new IdeSessionError(400, "Unsupported IDE control.");
    if (!requested) throw new IdeSessionError(409, "The app could not apply this control. Refresh the active session.");
    return { protocolVersion: 1, brainId, turnId, action, requested, ...(newTurnId ? { newTurnId } : {}) };
  }
  private ownerKey(deviceId: string, brainId: string, workspaceId: string): string { return digest([deviceId, brainId, workspaceId]); }
  private async loadOwners(): Promise<void> {
    this.loadedOwners ??= (async () => {
      try {
        const document = JSON.parse(await readFile(join(this.options.root, "ide-workspaces.json"), "utf8"));
        if (document.version !== 1 || !Array.isArray(document.owners) || document.owners.length > 128) throw new Error();
        for (const owner of document.owners as WorkspaceOwner[]) {
          if (!owner || !ID.test(owner.deviceId) || !ID.test(owner.brainId) || !ID.test(owner.id) || !ID.test(owner.serverId) ||
              typeof owner.url !== "string" || typeof owner.label !== "string" || !/^[a-f0-9]{64}$/.test(owner.digest)) throw new Error();
          // Older IDE registrations saved the full name even when MCP shortened it.
          owner.label = owner.label.slice(0, 120);
          this.owners.set(this.ownerKey(owner.deviceId, owner.brainId, owner.id), owner);
        }
      } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw new IdeSessionError(409, "The saved IDE workspace ownership needs review in the app."); }
    })();
    await this.loadedOwners;
  }
  private async saveOwners(): Promise<void> {
    const content = JSON.stringify({ version: 1, owners: [...this.owners.values()] });
    const save = this.savingOwners.catch(() => undefined).then(async () => {
      const destination = join(this.options.root, "ide-workspaces.json"), temporary = `${destination}.${randomUUID()}.tmp`;
      await writeFile(temporary, content, { mode: 0o600 }); await rename(temporary, destination);
    });
    this.savingOwners = save; await save;
  }
  private ownedSummary(owner: WorkspaceOwner, rows: McpServerSummary[]): McpServerSummary | undefined {
    const row = rows.find(item => item.id === owner.serverId);
    if (row && (row.scope !== "instance" || row.ownerBrainId !== owner.brainId || row.endpoint !== owner.url || row.label !== owner.label))
      throw new IdeSessionError(409, "This connection changed outside the IDE. Review it in the app before replacing it.");
    return row;
  }
  private async workspace(brainId: string, value: Record<string, unknown> | string, authority: IdeRequestAuthority): Promise<unknown> {
    const host = this.options.workspaces;
    if (!host) throw new IdeSessionError(404, "IDE workspace connections are unavailable.");
    await this.options.readyBrain(brainId); await authority.assertCurrent(); await this.loadOwners();
    const registration = typeof value === "string" ? undefined : checkedWorkspace(value);
    const workspaceId = registration?.id ?? id(value, "workspace id"), key = this.ownerKey(authority.deviceId, brainId, workspaceId);
    if (this.workspaceBusy.has(key)) throw new IdeSessionError(409, "This workspace connection is already being reviewed.");
    this.workspaceBusy.add(key);
    try {
      const owner = this.owners.get(key), rows = await host.list(brainId); await authority.assertCurrent();
      let existing = owner ? this.ownedSummary(owner, rows) : undefined;
      if (!registration) {
        if (!owner) throw new IdeSessionError(409, "This pairing does not own that IDE connection.");
        const removed = existing ? await host.remove(brainId, owner.serverId, authority.assertCurrent, owner) : false;
        this.owners.delete(key); await this.saveOwners();
        return { protocolVersion: 1, brainId, id: workspaceId, removed };
      }
      const hash = digest(registration);
      if (!owner || owner.digest !== hash || !existing) {
        if (!await host.approve({ brainId, deviceName: authority.deviceName, label: registration.label, url: registration.url }, authority))
          throw new IdeSessionError(403, "The app did not approve this IDE workspace connection.");
        await authority.assertCurrent();
        const serverId = `ide-${key.slice(0, 48)}`;
        if (!owner && rows.some(row => row.id === serverId)) throw new IdeSessionError(409, "An unowned connection already uses this IDE identity.");
        if (this.owners.size >= 128 && !owner) throw new IdeSessionError(409, "Remove an old IDE workspace connection first.");
        if (existing) { await host.remove(brainId, existing.id, authority.assertCurrent, owner); existing = undefined; }
        // Persist ownership before mutation. An uncertain save or handshake is
        // never permission to overwrite/delete another registry entry later.
        const next: WorkspaceOwner = { deviceId: authority.deviceId, brainId, id: workspaceId, serverId,
          url: registration.url, label: registration.label, digest: hash };
        this.owners.set(key, next); await this.saveOwners();
        existing = await host.add({ brainId, id: serverId, label: registration.label, transport: "http", url: registration.url,
          bearerToken: registration.bearerToken, scope: "instance", defaultEnabled: true }, authority.assertCurrent);
        this.ownedSummary(next, [existing]);
      }
      const toolIds = existing.tools.map(tool => tool.id), permissions = (await host.permissions(brainId)).filter(permission => toolIds.includes(permission.toolId));
      await authority.assertCurrent();
      return { protocolVersion: 1, brainId, id: workspaceId, serverId: existing.id, scope: "instance", toolIds,
        permissions: permissions.map(permission => ({ toolId: permission.toolId, level: permission.level })) } satisfies IdeWorkspaceAcknowledgement;
    } finally { this.workspaceBusy.delete(key); }
  }
  async handle(request: IncomingMessage, response: ServerResponse, url: URL, authority: IdeRequestAuthority): Promise<void> {
    const path = url.pathname.replace(/\/+$/, "");
    await authority.assertCurrent();
    if (request.method === "GET" && path === "/v1/ide/capabilities") { responseJson(response, 200, this.capabilities()); return; }
    const match = /^\/v1\/brains\/([^/]+)\/ide\/(session|events|chat|control|workspace)(?:\/([^/]+))?$/.exec(path);
    if (!match) throw new IdeSessionError(404, "IDE endpoint not found.");
    const brainId = id(match[1], "brain id"), route = match[2];
    if (route === "session" && request.method === "GET" && !match[3]) {
      await this.options.readyBrain(brainId); await authority.assertCurrent(); responseJson(response, 200, this.snapshot(brainId));
    } else if (route === "events" && request.method === "GET" && !match[3]) {
      await this.options.readyBrain(brainId); await authority.assertCurrent();
      const after = url.searchParams.get("after") ?? "0";
      if (!/^\d{1,15}$/.test(after) || !Number.isSafeInteger(Number(after)) || [...url.searchParams.keys()].some(key => key !== "after"))
        throw new IdeSessionError(400, "Invalid IDE replay cursor.");
      this.events(response, brainId, Number(after), authority);
    } else if (route === "chat" && request.method === "POST" && !match[3]) {
      responseJson(response, 202, await this.send(brainId, checkedChat(await body(request)), authority));
    } else if (route === "control" && request.method === "POST" && !match[3]) {
      responseJson(response, 200, await this.control(brainId, await body(request), authority));
    } else if (route === "workspace" && request.method === "POST" && !match[3]) {
      responseJson(response, 201, await this.workspace(brainId, await body(request), authority));
    } else if (route === "workspace" && request.method === "DELETE" && match[3]) {
      responseJson(response, 200, await this.workspace(brainId, match[3], authority));
    } else throw new IdeSessionError(404, "IDE endpoint not found.");
  }
}
