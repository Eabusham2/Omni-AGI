import { EventEmitter } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { MobileGateway } from "../src/main/mobileGateway";
import { IdeSessionBridge } from "../src/main/ideSessionBridge";
import type { BrainDocument, ChatStreamEvent, McpServerSummary } from "../src/shared/types";

const cleanups: Array<() => Promise<void>> = [];
afterEach(async () => { for (const close of cleanups.splice(0).reverse()) await close(); });
const when = async (predicate: () => boolean) => {
  for (let n = 0; n < 100 && !predicate(); n++) await new Promise(resolve => setTimeout(resolve, 5));
  expect(predicate()).toBe(true);
};

async function fixture(options: { approve?: boolean; replayLimit?: number; acceptControls?: boolean } = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-ide-session-"));
  const brain = { id: "brain", name: "Existing brain", readiness: { state: "ready" }, messages: [] } as unknown as BrainDocument;
  const actions = Object.assign(new EventEmitter(), {
    sendMobileTurn: async () => { throw new Error("IDE must not acquire a mobile socket owner."); },
    cancelled: [] as string[],
    cancel(_brain: string, turnId?: string) { this.cancelled.push(turnId!); return 1; },
    ideActionReview: (_brain: string, _turn: string, actionId: string) => actionId === "proposal" ? {
      actionEventId: "proposal", reviewId: "a".repeat(64), toolId: "mcp.ide.read", action: "call",
      argumentDetails: '{"path":"src/example.ts"}', expiresAt: new Date(Date.now() + 60_000).toISOString()
    } : undefined,
    resolved: [] as string[],
    async resolveIdeActionReview(_brain: string, _turn: string, id: string, reviewId: string, _choice: string,
      origin?: { assertCurrent(): Promise<void> }) {
      await origin?.assertCurrent();
      if (id !== "proposal" || reviewId !== "a".repeat(64)) throw new Error("Wrong review");
      this.resolved.push(id); return "complete" as const;
    }
  });
  const dispatched: Array<{ brainId: string; input: string; turnId: string; replacesTurnId?: string }> = [];
  let finish!: () => void;
  const generation = new Promise<void>(resolve => { finish = resolve; });
  const registered: McpServerSummary[] = [];
  const removed: string[] = [], prompts: string[] = [], pauses: string[] = [];
  let sourceSequence = 0;
  const emit = (event: Partial<ChatStreamEvent> & { type: ChatStreamEvent["type"]; turnId?: string }) => actions.emit("stream", {
    id: `source-${sourceSequence}`, brainId: "brain", turnId: "desktop-turn", sequence: sourceSequence++,
    createdAt: "2026-12-05T12:00:00.000Z", ...event
  } as ChatStreamEvent);
  const bridge = new IdeSessionBridge({
    product: "Omni AGI Studio", version: "3.0.8", root, actions,
    readyBrain: async id => { if (id !== brain.id) throw new Error("Wrong brain"); return brain; },
    dispatch: async request => { dispatched.push(request); emit({ type: "chat-state", state: "started", turnId: request.turnId }); await generation; },
    pause: async (_brain, turnId) => { pauses.push(turnId); return options.acceptControls ?? true; },
    bestWork: async () => options.acceptControls ?? true,
    workspaces: {
      approve: async review => { prompts.push(review.url); return options.approve !== false; },
      list: async () => registered,
      add: async request => {
        if (request.scope !== "instance" || request.brainId !== "brain" || request.transport !== "http") throw new Error("Unscoped registration");
        const row = { brainId: "brain", id: request.id, registryId: request.id, endpoint: request.url!,
          label: request.label.slice(0, 120), transport: "http", scope: "instance", ownerBrainId: "brain", connected: true,
          credentialConfigured: true, globallyEnabled: true, defaultEnabled: true, accessOverride: "inherit",
          effectiveEnabled: true, tools: [{ id: "mcp.ide.read", remoteName: "read", actions: ["call"], inputSchema: {} }]
        } satisfies McpServerSummary;
        registered.push(row); return row;
      },
      remove: async (_brain, id) => { removed.push(id); const at = registered.findIndex(row => row.id === id);
        if (at !== -1) registered.splice(at, 1); return at !== -1; },
      permissions: async () => [{ toolId: "mcp.ide.read", level: "ask" as const }]
    },
    ...(options.replayLimit ? { replayLimit: options.replayLimit } : {})
  });
  const gateway = new MobileGateway({ root, list: async () => [], get: async () => brain },
    { ingestPaths: async () => [] }, actions);
  gateway.attachIdeSessionBridge(bridge);
  const pairing = await gateway.startPairing({ allowLan: false });
  const base = pairing.baseUrls[0]!;
  const paired = await fetch(`${base}/v1/pair`, { method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify({ code: pairing.code, deviceName: "VS Code" }) });
  const { token, device } = await paired.json() as { token: string; device: { id: string } };
  const headers = { authorization: `Bearer ${token}`, "content-type": "application/json", connection: "close" };
  const request = (path: string, body?: unknown, method = body === undefined ? "GET" : "POST") =>
    fetch(`${base}${path}`, { method, headers, ...(body === undefined ? {} : { body: JSON.stringify(body) }) });
  cleanups.push(async () => { finish(); await gateway.stop(); bridge.dispose(); await rm(root, { recursive: true, force: true }); });
  return { root, base, brain, actions, bridge, gateway, token, device, headers, request, dispatched,
    generation, finish, emit, registered, removed, prompts, pauses };
}

describe("paired IDE session bridge", () => {
  it("authenticates the native capability handshake and excludes browser-companion credentials", async () => {
    const f = await fixture();
    expect((await fetch(`${f.base}/v1/ide/capabilities`)).status).toBe(401);
    expect((await f.request("/v1/ide/capabilities")).status).toBe(200);
    expect(await (await f.request("/v1/ide/capabilities")).json()).toMatchObject({ protocolVersion: 1,
      product: "Omni AGI Studio", capabilities: { chat: true, events: true, workspace: true } });
    expect((await fetch(`${f.base}/v1/ide/capabilities`, { headers: { ...f.headers, origin: f.base } })).status).toBe(403);
    expect((await fetch(`${f.base}/companion/api/v1/ide/capabilities`, { headers: { ...f.headers,
      origin: f.base, "sec-fetch-site": "same-origin" } })).status).not.toBe(200);
  });

  it("acknowledges before generation finishes, deduplicates reconnect retries and rejects changed reuse", async () => {
    const f = await fixture();
    expect(await (await f.request("/v1/brains/brain/ide/chat", { input: "Fix the selected code", turnId: "ide-turn" })).json())
      .toMatchObject({ accepted: true, duplicate: false, turnId: "ide-turn" });
    await when(() => f.dispatched.length === 1);
    expect(await (await f.request("/v1/brains/brain/ide/chat", { input: "Fix the selected code", turnId: "ide-turn" })).json())
      .toMatchObject({ duplicate: true });
    expect((await f.request("/v1/brains/brain/ide/chat", { input: "Different request", turnId: "ide-turn" })).status).toBe(409);
    expect(f.dispatched).toHaveLength(1);
  });

  it("observes desktop turns and replays only scalar/token/action data without rich reply or tool-output copies", async () => {
    const f = await fixture();
    f.emit({ type: "chat-state", state: "started" });
    f.emit({ type: "chat-token", delta: "live token" });
    const protectedReply = { id: "reply", get content(): string { throw new Error("Protected reply was read"); } };
    f.emit({ type: "chat-reply-committed", humanMessage: { id: "human" }, brainMessage: protectedReply } as unknown as Partial<ChatStreamEvent> & { type: "chat-reply-committed" });
    f.emit({ type: "chat-action", actionEvent: { id: "proposal", state: "approval-required", action: {
      kind: "tool", toolId: "mcp.ide.read", action: "call" }, execution: { get output(): never { throw new Error("Private output was read"); } } }
    } as unknown as Partial<ChatStreamEvent> & { type: "chat-action" });
    const session = await (await f.request("/v1/brains/brain/ide/session")).json() as { sequence: number; activeTurns: unknown[] };
    expect(session.activeTurns).toMatchObject([{ turnId: "desktop-turn", state: "started", createdAt: "2026-12-05T12:00:00.000Z", text: "live token" }]);
    const response = await f.request("/v1/brains/brain/ide/events?after=0");
    const reader = response.body!.getReader();
    let data = "";
    while (data.split("\n").length < 5) { const next = await reader.read(); data += new TextDecoder().decode(next.value); }
    await reader.cancel();
    expect(data).toContain('"delta":"live token"'); expect(data).toContain('"brainMessageId":"reply"');
    expect(data).toContain('"argumentDetails"'); expect(data).not.toContain('"content"'); expect(data).not.toContain('"execution"');
    expect(f.actions.cancelled).toEqual([]);
  });

  it("projects measured Best Work branches and exact terminal dispositions without treating commit as completion", async () => {
    const f = await fixture(); f.emit({ type: "chat-state", state: "started" });
    f.emit({ type: "chat-cognition", progress: { phase: "best-work", active: true, episodeId: "episode",
      admittedBranches: 1, branches: [{ index: 0, state: "running", text: "draft", tokens: 4, passes: 2 }], tokensPerSecond: 12 } });
    f.emit({ type: "chat-token", delta: "x".repeat(70_000), outputTokens: 4, tokensPerSecond: 12 });
    const snapshot = await (await f.request("/v1/brains/brain/ide/session")).json() as { sequence: number; activeTurns: Array<{ text: string; textTruncated: boolean; progress: unknown }> };
    expect(snapshot.activeTurns[0]!.text.length).toBeLessThanOrEqual(65_536);
    expect(snapshot.activeTurns[0]).toMatchObject({ textTruncated: true, progress: { episodeId: "episode", branches: [{ text: "draft", tokens: 4 }] } });
    f.emit({ type: "chat-state", state: "complete" });
    expect(await (await f.request("/v1/brains/brain/ide/session")).json()).toMatchObject({ activeTurns: [] });
    const stream = await f.request(`/v1/brains/brain/ide/events?after=${snapshot.sequence}`);
    const reader = stream.body!.getReader(); const first = await reader.read(); await reader.cancel();
    const wire = new TextDecoder().decode(first.value);
    expect(wire).toContain('"state":"completed"');
    expect(wire).toContain('"nativeState":"complete"');
  });

  it("stream disconnect only unsubscribes while the app-owned turn continues", async () => {
    const f = await fixture();
    await f.request("/v1/brains/brain/ide/chat", { input: "Continue my task", turnId: "ide-turn" });
    await when(() => f.dispatched.length === 1);
    const response = await f.request("/v1/brains/brain/ide/events?after=0");
    const reader = response.body!.getReader(); await reader.read(); await reader.cancel();
    expect(f.actions.cancelled).toEqual([]);
    const session = await (await f.request("/v1/brains/brain/ide/session")).json() as { activeTurns: { turnId: string }[] };
    expect(session.activeTurns.some(turn => turn.turnId === "ide-turn")).toBe(true);
  });

  it("retains exact pending action targets after generation and observes later action-only updates", async () => {
    const f = await fixture(); f.emit({ type: "chat-state", state: "started" });
    const actionEvent = { id: "proposal", brainId: "brain", chatTurnId: "desktop-turn", createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(),
      state: "approval-required", action: { kind: "tool", source: "brain", toolId: "mcp.ide.read", action: "call", arguments: {} } };
    f.emit({ type: "chat-action", actionEvent } as unknown as Partial<ChatStreamEvent> & { type: "chat-action" });
    f.emit({ type: "chat-state", state: "complete" });
    expect(await (await f.request("/v1/brains/brain/ide/session")).json()).toMatchObject({ activeTurns: [],
      pendingActions: [{ id: "proposal", turnId: "desktop-turn", state: "approval-required", review: { reviewId: "a".repeat(64) } }] });
    f.actions.emit("event", { ...actionEvent, state: "complete", execution: { get output(): never { throw new Error("Private output read"); } } });
    expect(await (await f.request("/v1/brains/brain/ide/session")).json()).toMatchObject({ pendingActions: [] });
  });

  it("signals replay gaps and cursor resets instead of silently losing reconnect events", async () => {
    const f = await fixture({ replayLimit: 2 });
    for (let n = 0; n < 4; n++) f.emit({ type: "chat-token", delta: `${n}` });
    for (const after of [0, 1000]) {
      const response = await f.request(`/v1/brains/brain/ide/events?after=${after}`);
      const reader = response.body!.getReader(); const first = await reader.read(); await reader.cancel();
      expect(new TextDecoder().decode(first.value)).toContain('"type":"resync"');
    }
  });

  it("allows authenticated same-session stop/pause but rejects unknown turns and revoked pairings", async () => {
    const f = await fixture(); f.emit({ type: "chat-state", state: "started" });
    expect((await f.request("/v1/brains/brain/ide/control", { action: "pause", turnId: "desktop-turn" })).status).toBe(200);
    expect(f.pauses).toEqual(["desktop-turn"]);
    expect((await f.request("/v1/brains/brain/ide/control", { action: "stop", turnId: "not-active" })).status).toBe(409);
    expect((await f.request("/v1/brains/brain/ide/control", { action: "stop", turnId: "desktop-turn" })).status).toBe(200);
    expect(f.actions.cancelled).toEqual(["desktop-turn"]);
    await f.gateway.revoke(f.device.id);
    expect((await f.request("/v1/brains/brain/ide/control", { action: "stop", turnId: "desktop-turn" })).status).toBe(401);
  });

  it("does not acknowledge rejected controls or steer after a reply commits while tools finish", async () => {
    const f = await fixture({ acceptControls: false });
    f.emit({ type: "chat-state", state: "started" });
    const control = (body: object) => f.request("/v1/brains/brain/ide/control", { turnId: "desktop-turn", ...body });
    expect((await control({ action: "pause" })).status).toBe(409);
    expect((await control({ action: "best-work", episodeId: "episode", text: "Try another path" })).status).toBe(409);
    f.emit({ type: "chat-reply-committed", humanMessage: { id: "h" }, brainMessage: { id: "b" } } as ChatStreamEvent);
    expect((await control({ action: "steer", newTurnId: "late", input: "Change course" })).status).toBe(409);
    expect(f.dispatched).toEqual([]);
    expect(f.bridge.snapshot("brain").activeTurns).toHaveLength(1);
  });

  it("binds steer to the active predecessor, exact pending review and unchanged tool permission checks", async () => {
    const f = await fixture(); f.emit({ type: "chat-state", state: "started" });
    expect((await f.request("/v1/brains/brain/ide/control", { action: "steer", turnId: "desktop-turn", newTurnId: "successor", input: "Use the other function" })).status).toBe(200);
    await when(() => f.dispatched.length === 1);
    expect(f.dispatched[0]).toEqual({ brainId: "brain", turnId: "successor", input: "Use the other function", replacesTurnId: "desktop-turn" });
    expect((await f.request("/v1/brains/brain/ide/control", { action: "approve", turnId: "desktop-turn", actionEventId: "proposal", reviewId: "b".repeat(64), choice: "approve" })).status).toBe(409);
    expect(f.actions.resolved).toEqual([]);
    expect((await f.request("/v1/brains/brain/ide/control", { action: "approve", turnId: "desktop-turn", actionEventId: "proposal", reviewId: "a".repeat(64), choice: "approve" })).status).toBe(200);
    expect(f.actions.resolved).toEqual(["proposal"]);
  });

  it("requires app consent before contacting a loopback MCP workspace and returns actual Ask-level permissions", async () => {
    const denied = await fixture({ approve: false });
    const body = { id: "workspace", label: "VS Code: " + "project, ".repeat(16), url: "http://127.0.0.1:43123/mcp", bearerToken: "x".repeat(43) };
    expect((await denied.request("/v1/brains/brain/ide/workspace", body)).status).toBe(403);
    expect(denied.registered).toEqual([]); expect(denied.prompts).toHaveLength(1);
    const f = await fixture();
    const response = await f.request("/v1/brains/brain/ide/workspace", body);
    expect(response.status).toBe(201);
    expect(await response.json()).toMatchObject({ id: "workspace", scope: "instance", toolIds: ["mcp.ide.read"],
      permissions: [{ toolId: "mcp.ide.read", level: "ask" }] });
    expect(f.prompts).toHaveLength(1);
    expect((await f.request("/v1/brains/brain/ide/workspace", body)).status).toBe(201);
    expect(f.prompts).toHaveLength(1); expect(f.registered).toHaveLength(1);
    const serverId = f.registered[0]!.id;
    expect((await f.request("/v1/brains/brain/ide/workspace/not-owned", undefined, "DELETE")).status).toBe(409);
    expect((await f.request("/v1/brains/brain/ide/workspace/workspace", undefined, "DELETE")).status).toBe(200);
    expect(f.removed).toEqual([serverId]);
    expect(f.registered).toHaveLength(0);
  });

  it("rejects remote, redirected, ambiguous and non-MCP workspace addresses before consent", async () => {
    const f = await fixture();
    for (const url of ["https://example.com/mcp", "http://localhost:43123/mcp", "http://127.0.0.1:43123/private", "http://127.0.0.1:43123/mcp?redirect=1", "http://user@127.0.0.1:43123/mcp"]) {
      expect((await f.request("/v1/brains/brain/ide/workspace", { id: "workspace", label: "IDE", url, bearerToken: "x".repeat(43) })).status).toBe(400);
    }
    expect(f.prompts).toEqual([]); expect(f.registered).toEqual([]);
  });
});
