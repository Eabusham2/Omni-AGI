import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { McpClientService } from "../src/main/mcpClient";
import { SecureSecretStore } from "../src/main/secureSecretStore";

let root: string;
const clients: McpClientService[] = [];
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "omni-google-mcp-")); });
afterEach(async () => {
  clients.splice(0).forEach(client => client.dispose());
  await rm(root, { recursive: true, force: true });
});

function fixture({ configured = true, limited = false } = {}) {
  const registry = join(root, "registry.json");
  const secrets = new SecureSecretStore(join(root, "secrets.json"), {
    available: () => false, encrypt: Buffer.from, decrypt: value => value.toString()
  });
  const browsers: URL[] = [], connections: Array<{ endpoint: string; token: string | null }> = [];
  const exchanges: URLSearchParams[] = [], revoked: string[] = [];
  const brain = { registerExternalToolSchemas: vi.fn(), unregisterExternalToolSchemas: vi.fn(),
    learnStructuredExperience: vi.fn(), listToolPermissions: async () => [],
    setToolPermission: vi.fn() };
  const fetcher: typeof fetch = async (target, init) => {
    const endpoint = String(target), json = (result: unknown) => Response.json(result);
    if (endpoint === "https://oauth2.googleapis.com/token") {
      exchanges.push(new URLSearchParams(String(init?.body)));
      return json({ token_type: "Bearer", access_token: "private-google-access", refresh_token: "private-google-refresh",
        expires_in: 3600, ...(limited ? { scope: "https://www.googleapis.com/auth/gmail.readonly" } : {}) });
    }
    if (endpoint === "https://oauth2.googleapis.com/revoke") {
      revoked.push(new URLSearchParams(String(init?.body)).get("token") ?? "");
      return new Response(null, { status: 200 });
    }
    const request = JSON.parse(String(init?.body));
    if (request.method === "initialize") connections.push({ endpoint, token: new Headers(init?.headers).get("authorization") });
    if (request.method === "notifications/initialized") return new Response(null, { status: 202 });
    return json({ jsonrpc: "2.0", id: request.id, result: request.method === "initialize"
      ? { protocolVersion: "2025-11-25", capabilities: { tools: {} } } : { tools: [] } });
  };
  const client = new McpClientService(registry, secrets, brain, fetcher, {
    ...(configured ? { googleWorkspace: { clientId: "example.apps.googleusercontent.com", clientSecret: "test-only" } } : {}),
    openBrowser: async url => { browsers.push(new URL(url)); },
    validateNetwork: async () => undefined,
    protectedFetch: (url, init) => fetcher(url.href, init)
  });
  clients.push(client);
  async function consent() {
    const auth = browsers[0]!;
    const callback = new URL(auth.searchParams.get("redirect_uri")!);
    callback.searchParams.set("state", auth.searchParams.get("state")!);
    callback.searchParams.set("code", "google-test-code");
    expect((await fetch(callback)).status).toBe(200);
    await vi.waitFor(async () => expect((await client.authStatus("first", "google-workspace-gmail")).state).toBe("authorized"));
  }
  return { client, registry, browsers, connections, exchanges, revoked, consent };
}

it("uses one browser consent for six official MCP endpoints, isolates the token, and disconnects the group", async () => {
  const f = fixture();
  await f.client.initialize();
  expect(f.client.connectGoogleWorkspace).toBeTypeOf("function");
  await f.client.connectGoogleWorkspace("first");
  expect(f.browsers).toHaveLength(1);
  const url = f.browsers[0]!;
  expect(url.origin + url.pathname).toBe("https://accounts.google.com/o/oauth2/v2/auth");
  expect(url.searchParams.get("access_type")).toBe("offline");
  expect(url.searchParams.get("code_challenge_method")).toBe("S256");
  expect(url.searchParams.has("resource")).toBe(false);
  expect(url.searchParams.get("scope")?.split(" ")).toEqual(expect.arrayContaining([
    "https://www.googleapis.com/auth/gmail.readonly", "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/documents.readonly", "https://www.googleapis.com/auth/spreadsheets.readonly",
    "https://www.googleapis.com/auth/presentations.readonly", "https://www.googleapis.com/auth/calendar.events.readonly"
  ]));
  expect(url.href).not.toContain("test-only");
  await f.consent();
  expect(f.exchanges).toHaveLength(1);
  expect(f.exchanges[0]!.get("code_verifier")).toHaveLength(43);
  expect(f.exchanges[0]!.has("resource")).toBe(false);
  const servers = await f.client.list("first");
  expect(servers.filter(server => server.googleWorkspace)).toHaveLength(6);
  await vi.waitFor(() => expect(f.connections).toHaveLength(6));
  expect(f.connections.map(item => new URL(item.endpoint).hostname).sort()).toEqual([
    "calendarmcp.googleapis.com", "docsmcp.googleapis.com", "drivemcp.googleapis.com",
    "gmailmcp.googleapis.com", "sheetsmcp.googleapis.com", "slidesmcp.googleapis.com"
  ]);
  expect(f.connections.every(item => item.token === "Bearer private-google-access")).toBe(true);
  await f.client.add({ brainId: "first", id: "unrelated", label: "Unrelated", transport: "http", url: "https://mcp.example/mcp" });
  expect(f.connections.at(-1)).toEqual({ endpoint: "https://mcp.example/mcp", token: null });
  expect(await readFile(f.registry, "utf8")).not.toMatch(/private-google|test-only/);
  await f.client.disconnectAuthorization("first", "google-workspace-docs");
  expect(f.revoked).toEqual(["private-google-refresh"]);
  expect((await f.client.authStatus("first", "google-workspace-gmail")).state).toBe("none");
});

it("does not contact services the user declined on Google's permission screen", async () => {
  const f = fixture({ limited: true });
  await f.client.initialize();
  await f.client.connectGoogleWorkspace("first");
  await f.consent();
  await vi.waitFor(() => expect(f.connections).toHaveLength(1));
  await expect(f.client.refresh("first", "google-workspace-drive")).rejects.toThrow(/permission|scope/i);
  expect(f.connections.map(item => item.endpoint)).toEqual(["https://gmailmcp.googleapis.com/mcp/v1"]);
  expect((await f.client.list("first")).find(server => server.id === "google-workspace-drive")?.credentialConfigured).toBe(false);
});

it("does not mutate the registry or open a browser when the build has no Google client", async () => {
  const f = fixture({ configured: false });
  await f.client.initialize();
  await expect(f.client.connectGoogleWorkspace("first")).rejects.toThrow(/not configured/i);
  expect(f.browsers).toEqual([]);
  await expect(readFile(f.registry, "utf8")).rejects.toMatchObject({ code: "ENOENT" });
});
