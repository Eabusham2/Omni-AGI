import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import { McpClientService } from "../src/main/mcpClient";
import { SecureSecretStore } from "../src/main/secureSecretStore";
import { registerMcpLibraryIpc } from "../src/main/mcpLibraryIpc";
import { IPC } from "../src/shared/ipc";
import type { McpLibraryEntry } from "../src/shared/mcpLibrary";

const remote: McpLibraryEntry = { id: "official:example", label: "Public calendar", description: "Untrusted catalog description",
  source: "official", registryNames: ["io.example/calendar"], transport: "http", packages: [], canStage: true,
  url: "https://mcp.example.com/calendar" };

it("stages only an app-wide disabled definition without a brain, network call, tool grants, or training", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-public-mcp-"));
  const path = join(root, "registry.json");
  const fetcher = vi.fn(async () => { throw new Error("must not contact a connector while adding it"); });
  const brain = { registerExternalToolSchemas: vi.fn(), unregisterExternalToolSchemas: vi.fn(), learnStructuredExperience: vi.fn(),
    listToolPermissions: vi.fn(async () => []), setToolPermission: vi.fn() };
  const client = new McpClientService(path, new SecureSecretStore(join(root, "secrets.json"), {
    available: () => false, encrypt: Buffer.from, decrypt: value => value.toString()
  }), brain as never, fetcher);
  try {
    await client.initialize();
    for (const entry of [
      { ...remote, transport: "stdio" as const }, { ...remote, canStage: false },
      { ...remote, url: "https://admin:secret@mcp.example.com/calendar" }, { ...remote, url: "https://localhost/internal" },
      { ...remote, url: "https://mcp.example.com/{organization}" }
    ]) await expect(client.stageLibraryConnection(entry)).rejects.toThrow(/review|endpoint/i);
    const added = await client.stageLibraryConnection(remote);
    expect(added).toMatchObject({ state: "staged", serverId: expect.stringMatching(/^library-/) });
    await expect(client.stageLibraryConnection({ ...remote, id: "official:alias", url: remote.url + "/" }))
      .resolves.toEqual({ state: "already-added", serverId: added.serverId });
    const saved = JSON.parse(await readFile(path, "utf8"));
    expect(saved.instances).toEqual([]);
    expect(saved.servers).toEqual([expect.objectContaining({ id: added.serverId, tools: [], defaultEnabled: false, url: remote.url })]);
    expect(saved.servers[0]).not.toHaveProperty("onlyBrainId");
    expect(JSON.stringify(saved)).not.toContain(remote.description);
    expect(client.globalLibraryEntries()).toEqual([expect.objectContaining({ configured: true, canStage: false, url: remote.url })]);
    for (const brainId of ["first", "second"]) {
      const row = (await client.registry(brainId)).servers.find(row => row.id === added.serverId);
      expect(row).toMatchObject({ scope: "all", effectiveEnabled: false });
    }
    expect(fetcher).not.toHaveBeenCalled();
    expect(brain.registerExternalToolSchemas).not.toHaveBeenCalled();
    expect(brain.learnStructuredExperience).not.toHaveBeenCalled();
    expect(brain.setToolPermission).not.toHaveBeenCalled();
  } finally { client.dispose(); await rm(root, { recursive: true, force: true }); }
});

it("only stages the main-owned endpoint shown at confirmation, never an endpoint supplied by the renderer", async () => {
  const handlers = new Map<string, (event: Electron.IpcMainInvokeEvent, input: unknown) => unknown>();
  const event = {} as Electron.IpcMainInvokeEvent;
  let allowed = false, changed = false;
  const stage = vi.fn(async () => ({ state: "staged" as const, serverId: "library-server" }));
  const page = vi.fn(async () => ({ entries: [remote], total: 1, status: "ready" as const }));
  const confirm = vi.fn(async () => allowed);
  const entry = vi.fn(async () => changed && entry.mock.calls.length % 2 === 0
    ? { ...remote, url: "https://different.example.com/mcp" } : remote);
  const dispose = registerMcpLibraryIpc({
    ipc: { handle: (channel, handler) => { handlers.set(channel, handler); }, removeHandler: channel => { handlers.delete(channel); } },
    requireTrustedSender: caller => { if (caller !== event) throw new Error("untrusted window"); },
    page, entry, stage, confirm, browseM8ven: async () => undefined,
    suggest: async () => ({ suggestions: [] })
  });
  const search = handlers.get(IPC.mcpLibrary.search)!;
  const browse = handlers.get(IPC.mcpLibrary.browseM8ven)!;
  expect(() => browse(event, { query: "x".repeat(101) })).toThrow(/100 characters/);
  expect(() => browse(event, { query: "notes", url: "https://wrong.example" })).toThrow("Invalid MCP Library request");
  expect(() => browse({} as Electron.IpcMainInvokeEvent, { query: "" })).toThrow("untrusted window");
  await expect(handlers.get(IPC.mcpLibrary.checkM8ven)!(event, { id: remote.id, identifier: "other/package" }))
    .rejects.toThrow("Review the current listing");
  await expect(search(event, { view: "recommended", category: "developer" })).resolves.toMatchObject({ total: 1 });
  expect(page).toHaveBeenCalledExactlyOnceWith({ view: "recommended", category: "developer" });
  expect(() => search(event, { view: "recommended", category: "constructor" })).toThrow(/Invalid MCP Library page/);
  const add = handlers.get(IPC.mcpLibrary.stage)!;
  expect(() => add({} as Electron.IpcMainInvokeEvent, { id: remote.id })).toThrow("untrusted window");
  await expect(add(event, { id: remote.id, url: "https://unreviewed.example.com/mcp" })).rejects.toThrow("Invalid MCP Library request");
  await expect(add(event, { id: remote.id })).resolves.toEqual({ state: "cancelled" });
  expect(stage).not.toHaveBeenCalled();
  allowed = true; changed = true; entry.mockClear();
  await expect(add(event, { id: remote.id })).rejects.toThrow(/changed/);
  expect(stage).not.toHaveBeenCalled();
  changed = false;
  await expect(add(event, { id: remote.id })).resolves.toEqual({ state: "staged", serverId: "library-server" });
  expect(stage).toHaveBeenCalledExactlyOnceWith(remote, expect.any(Function));
  dispose(); expect(handlers.size).toBe(0);
});
