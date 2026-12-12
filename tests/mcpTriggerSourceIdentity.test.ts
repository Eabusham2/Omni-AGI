import { createHash } from "node:crypto";
import { afterEach, describe, expect, it, vi } from "vitest";
import { McpClientService } from "../src/main/mcpClient";
import { McpOAuthService } from "../src/main/mcpOAuth";
import { SecureSecretStore } from "../src/main/secureSecretStore";
import type { McpRegistryDocument } from "../src/main/mcpRegistry";

// All account/credential values below are inert data. No provider, browser,
// actual credential file, MCP process, or brain is contacted/loaded.
const sha = (value: string): string => createHash("sha256").update(value).digest("hex");
const authKey = "mcp:oauth:fixture";
function credential(authorizationId: string | undefined = "fixture-account-a") {
  return { version: 1, ...(authorizationId ? { authorizationId } : {}), resource: "https://mcp.example/mcp",
    server: { issuer: "https://auth.example/tenant", authorizationEndpoint: "https://auth.example/authorize",
      tokenEndpoint: "https://auth.example/token", tokenAuthenticationMethods: ["none"] },
    clientId: "fixture-public-client", authMethod: "none", accessToken: "inert-access", refreshToken: "inert-refresh", expiresAt: 0 };
}
type ClientInternals = { document: McpRegistryDocument; syncRuntimes(): void;
  runtimes: Map<string, Record<string, unknown>>; oauth: McpOAuthService; oauthAccountChanges: Set<string> };
const clients: McpClientService[] = [];
afterEach(() => { clients.splice(0).forEach(client => client.dispose()); vi.restoreAllMocks(); });

function fixture() {
  const records = new Map<string, string>([[authKey, JSON.stringify(credential())]]);
  const revisions = new Map<string, string>([["mcp:registry:fixture", "inert-ciphertext-a"]]);
  const secrets = { get: vi.fn(async (id: string) => {
    if (!id.startsWith("mcp:oauth:")) throw new Error("Trigger metadata attempted to read a bearer/environment value");
    return records.get(id);
  }), revision: vi.fn(async (id: string) => revisions.get(id)), persistence: () => "session" as const,
    set: vi.fn(async (id: string, value: string) => { records.set(id, value); return "session" as const; }),
    remove: vi.fn(async (id: string) => records.delete(id)) };
  const brain = { registerExternalToolSchemas: vi.fn(), unregisterExternalToolSchemas: vi.fn(),
    learnStructuredExperience: vi.fn(), listToolPermissions: vi.fn(async () => []), setToolPermission: vi.fn() };
  const network = vi.fn(async () => { throw new Error("Trigger metadata must not make a network request"); });
  const browser = vi.fn(async () => { throw new Error("Trigger metadata must not launch login"); });
  const client = new McpClientService("/inert-fixture/never-read-registry.json", secrets as unknown as SecureSecretStore,
    brain as never, network as typeof fetch, { openBrowser: browser });
  clients.push(client);
  const internal = client as unknown as ClientInternals;
  internal.document = { format: "omni-mcp-registry", version: 2, enabled: true,
    instances: [{ brainId: "brain-a", enabled: true, overrides: {}, learnedSchemas: {} }],
    servers: [{ id: "fixture", label: "Fixture", transport: "http", url: "https://mcp.example/mcp", enabled: true,
      defaultEnabled: true, credentialId: "mcp:registry:fixture", namespaceByBrain: {},
      capabilities: { tools: { listChanged: true }, resources: { listChanged: true } },
      tools: [{ id: "registry-id", remoteName: "inspect", actions: ["call"],
        inputSchema: { type: "object", properties: { key: { type: "string" } }, required: ["key"] },
        outputSchema: { type: "object" }, annotations: { readOnlyHint: true } }] }] };
  internal.syncRuntimes();
  const tool = `mcp.${sha("brain-a").slice(0, 8)}.fixture.inspect-${sha("inspect").slice(0, 8)}`;
  return { client, internal, tool, records, revisions, secrets, brain, network, browser,
    server: internal.document.servers[0]!, runtime: internal.runtimes.get("brain-a:fixture")! };
}

describe("stable authenticated MCP event-trigger sources", () => {
  it("survives reconnect, unload, equivalent schema order, and same-account token refresh without connecting", async () => {
    const f = fixture(), first = await f.client.triggerSourceIdentity("brain-a", f.tool);
    expect(first).toMatch(/^[a-f0-9]{64}$/);
    Object.assign(f.runtime, { initialized: true, sessionId: "inert-session", hostConnectionId: "inert-connection",
      protocolVersion: "2025-11-25", capabilityRevision: 21, sessionEpoch: 17, toolRevision: 7 });
    expect(await f.client.triggerSourceIdentity("brain-a", f.tool)).toBe(first);
    f.client.suspendBrain("brain-a");
    expect(await f.client.triggerSourceIdentity("brain-a", f.tool)).toBe(first);
    f.runtime.toolsDirty = true; // Ordinary expired sessions also mark discovery dirty.
    f.server.tools[0]!.inputSchema = { required: ["key"], properties: { key: { type: "string" } }, type: "object" };
    f.records.set(authKey, JSON.stringify({ ...credential(), accessToken: "rotated-inert-access", refreshToken: "rotated-inert-refresh", expiresAt: 9e12 }));
    expect(await f.client.triggerSourceIdentity("brain-a", f.tool)).toBe(first);
    expect(f.network).not.toHaveBeenCalled(); expect(f.browser).not.toHaveBeenCalled();
    expect(f.brain.learnStructuredExperience).not.toHaveBeenCalled();
    expect(JSON.stringify([first])).not.toContain("inert-access");
  });

  it("binds endpoint, exact schema, account/config, bearer, and explicit stdio environment authority", async () => {
    const f = fixture(), first = await f.client.triggerSourceIdentity("brain-a", f.tool);
    const changed = async (mutate: () => void, restore: () => void): Promise<void> => {
      mutate(); expect(await f.client.triggerSourceIdentity("brain-a", f.tool)).not.toBe(first); restore();
      expect(await f.client.triggerSourceIdentity("brain-a", f.tool)).toBe(first);
    };
    await changed(() => { f.server.url = "https://other.example/mcp"; }, () => { f.server.url = "https://mcp.example/mcp"; });
    await changed(() => { f.server.tools[0]!.inputSchema = { type: "object" }; }, () => {
      f.server.tools[0]!.inputSchema = { type: "object", properties: { key: { type: "string" } }, required: ["key"] };
    });
    await changed(() => { f.records.set(authKey, JSON.stringify(credential("fixture-account-b"))); }, () => {
      f.records.set(authKey, JSON.stringify(credential()));
    });
    await changed(() => { f.revisions.set("mcp:registry:fixture", "inert-ciphertext-b"); }, () => {
      f.revisions.set("mcp:registry:fixture", "inert-ciphertext-a");
    });
    f.server.transport = "stdio"; delete f.server.url; f.server.command = "/inert-fixture/mcp-server";
    f.server.args = ["--mode", "first"]; f.server.environmentKeys = ["TOKEN"];
    f.revisions.set("mcp:environment:fixture", "inert-environment-a");
    const local = await f.client.triggerSourceIdentity("brain-a", f.tool);
    f.revisions.set("mcp:environment:fixture", "inert-environment-b");
    expect(await f.client.triggerSourceIdentity("brain-a", f.tool)).not.toBe(local);
    expect(f.secrets.get.mock.calls.every(([id]) => id.startsWith("mcp:oauth:"))).toBe(true);
    expect(f.network).not.toHaveBeenCalled();
  });

  it("returns undefined for non-MCP and fails closed for disabled, missing, foreign, or changing sources", async () => {
    const f = fixture();
    expect(await f.client.triggerSourceIdentity("brain-a", "files.read")).toBeUndefined();
    await expect(f.client.triggerSourceIdentity("foreign", f.tool)).rejects.toThrow(/not configured/);
    f.server.enabled = false;
    await expect(f.client.triggerSourceIdentity("brain-a", f.tool)).rejects.toThrow(/switched off/); f.server.enabled = true;
    f.runtime.credentialsUpdating = true;
    await expect(f.client.triggerSourceIdentity("brain-a", f.tool)).rejects.toThrow(/credentials are changing/);
    f.runtime.credentialsUpdating = false; f.internal.oauthAccountChanges.add("fixture");
    await expect(f.client.triggerSourceIdentity("brain-a", f.tool)).rejects.toThrow(/credentials are changing/);
    f.internal.oauthAccountChanges.clear(); f.server.tools = [];
    await expect(f.client.triggerSourceIdentity("brain-a", f.tool)).rejects.toThrow(/removed/);
  });

  it("revalidates configuration and credentials after asynchronous metadata reads", async () => {
    const f = fixture();
    f.secrets.revision.mockImplementationOnce(async id => {
      f.server.url = "https://changed-during-read.example/mcp"; return f.revisions.get(id);
    });
    await expect(f.client.triggerSourceIdentity("brain-a", f.tool)).rejects.toThrow(/configuration or schema changed/);
    f.server.url = "https://mcp.example/mcp";
    let reads = 0;
    f.secrets.revision.mockImplementation(async id => id === "mcp:registry:fixture" ? `changed-authority-${++reads}` : undefined);
    await expect(f.client.triggerSourceIdentity("brain-a", f.tool)).rejects.toThrow(/credential authority changed/);
    f.secrets.revision.mockImplementation(async id => { f.runtime.credentialsUpdating = true; return f.revisions.get(id); });
    await expect(f.client.triggerSourceIdentity("brain-a", f.tool)).rejects.toThrow(/credentials are changing/);
    expect(f.network).not.toHaveBeenCalled();
  });
});

describe("OAuth authorization identity without live accounts", () => {
  it("retains interactive and legacy identities through real refresh logic using only an inert credential double", async () => {
    for (const authorizationId of ["fixture-interactive-id", undefined]) {
      const f = fixture(); f.records.set(authKey, JSON.stringify({ ...credential(), authorizationId }));
      const fetcher = vi.fn(async (_url: string, _init: RequestInit) => new Response(JSON.stringify({ token_type: "Bearer", access_token: "inert-new-access",
        refresh_token: "inert-new-refresh", expires_in: 3600 }), { headers: { "content-type": "application/json" } }));
      const service = new McpOAuthService(f.secrets as unknown as SecureSecretStore, {
        protectedFetch: (url, init) => fetcher(url.href, init),
        validateNetwork: async () => undefined, openBrowser: async () => { throw new Error("Unexpected login"); } });
      const before = await service.authorizationIdentity("fixture");
      expect(await service.accessToken("fixture", "https://mcp.example/mcp", () => undefined)).toBe("inert-new-access");
      expect(await service.authorizationIdentity("fixture")).toBe(before);
      expect(JSON.parse(f.records.get(authKey)!).authorizationId).toBe(authorizationId);
      expect(fetcher).toHaveBeenCalledTimes(1); service.dispose();
    }
  });

  it("cannot read an authorization identity while removal is pending", async () => {
    const f = fixture(); let release!: () => void;
    f.secrets.remove.mockImplementation(async id => { await new Promise<void>(resolve => { release = resolve; }); return f.records.delete(id); });
    const pending = f.internal.oauth.forget("fixture");
    await expect(f.internal.oauth.authorizationIdentity("fixture")).rejects.toThrow(/changing/);
    release(); await pending;
    expect(await f.internal.oauth.authorizationIdentity("fixture")).toBeUndefined();
  });

  it("does not reflect malformed credential contents in metadata errors", async () => {
    const f = fixture(); f.records.set(authKey, "inert-private-malformed-credential");
    const error = await f.internal.oauth.authorizationIdentity("fixture").catch(value => value as Error);
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toBe("MCP authorization identity metadata is unavailable or invalid.");
    expect(String(error)).not.toContain("inert-private-malformed-credential");
    const store = new SecureSecretStore("/inert-fixture/never-read-invalid-store", {
      available: () => true, encrypt: vi.fn(), decrypt: vi.fn()
    });
    vi.spyOn(store as unknown as { readDocument(): Promise<unknown> }, "readDocument")
      .mockRejectedValue(new Error("inert-private-record-in-parser-error"));
    await expect(store.revision("mcp:fixture")).rejects.toThrow(/^Credential revision metadata is unavailable\.$/);
  });
});

describe("opaque secret record revisions", () => {
  it("hashes encrypted records without decrypting and stays stable across store instances", async () => {
    const protector = { available: () => true, encrypt: vi.fn(), decrypt: vi.fn(() => { throw new Error("No decryption permitted"); }) };
    const document = { format: "omni-encrypted-secrets" as const, version: 1 as const, records: { "mcp:fixture": "inert-encrypted-record" } };
    const stores = [new SecureSecretStore("/inert-fixture/never-read-secrets", protector), new SecureSecretStore("/inert-fixture/never-read-secrets", protector)];
    for (const store of stores) vi.spyOn(store as unknown as { readDocument(): Promise<typeof document> }, "readDocument").mockResolvedValue(document);
    const first = await stores[0]!.revision("mcp:fixture");
    expect(first).toMatch(/^[a-f0-9]{64}$/); expect(await stores[1]!.revision("mcp:fixture")).toBe(first);
    document.records["mcp:fixture"] = "different-inert-encrypted-record";
    expect(await stores[0]!.revision("mcp:fixture")).not.toBe(first);
    expect(await stores[0]!.revision("mcp:missing")).toBeUndefined();
    expect(protector.decrypt).not.toHaveBeenCalled(); expect(protector.encrypt).not.toHaveBeenCalled();
  });

  it("uses non-secret session nonces and changes identity on replacement/removal", async () => {
    const protector = { available: () => false, encrypt: vi.fn(), decrypt: vi.fn() };
    const store = new SecureSecretStore("/inert-fixture/never-read-session", protector);
    vi.spyOn(store as unknown as { readDocument(): Promise<unknown> }, "readDocument").mockResolvedValue({ records: {} });
    await store.set("mcp:fixture", "inert-session-value");
    const first = await store.revision("mcp:fixture");
    expect(await store.revision("mcp:fixture")).toBe(first);
    expect(first).not.toBe(sha("inert-session-value"));
    await store.set("mcp:fixture", "inert-session-value");
    expect(await store.revision("mcp:fixture")).not.toBe(first);
    await store.remove("mcp:fixture"); expect(await store.revision("mcp:fixture")).toBeUndefined();
    expect(protector.decrypt).not.toHaveBeenCalled(); expect(protector.encrypt).not.toHaveBeenCalled();
  });
});
