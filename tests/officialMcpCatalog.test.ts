import { setImmediate } from "node:timers/promises";
import { afterEach, expect, it, vi } from "vitest";
import { OfficialMcpCatalog } from "../src/main/officialMcpCatalog";
import { checkM8ven, m8venIdentifier } from "../src/main/m8venToolCheck";

afterEach(() => { vi.restoreAllMocks(); });

function page(name: string | null, nextCursor?: string) {
  return Response.json({ servers: name ? [{ server: { name: "io.fixture/" + name } }] : [], metadata: { nextCursor } });
}

function registry(serve: (cursor: string | null, signal: AbortSignal) => Response) {
  const cursors: (string | null)[] = [];
  const catalog = new OfficialMcpCatalog(async (input, init) => {
    const url = new URL(String(input));
    if (url.hostname === "desktop.docker.com") return Response.json({ registry: {} });
    if (url.hostname === "registry.mcp.azure.com") return page(null);
    if (url.hostname !== "registry.modelcontextprotocol.io") throw new Error("Unexpected fixture URL");
    const cursor = url.searchParams.get("cursor");
    cursors.push(cursor);
    return serve(cursor, init!.signal!);
  });
  const read = () => catalog.page({ query: "io.fixture/" });
  return { catalog, cursors, read };
}

it("indexes paged Microsoft entries without replacing reviewed Learn transport or staging unsafe addresses", async () => {
  const cursors: (string | null)[] = [];
  const catalog = new OfficialMcpCatalog(async input => {
    const url = new URL(String(input));
    if (url.hostname === "desktop.docker.com") return Response.json({ registry: {} });
    if (url.hostname !== "registry.mcp.azure.com") return Response.json({ servers: [{ server: {
      name: "com.microsoft/microsoft-learn-mcp", remotes: [{ type: "streamable-http", url: "https://learn.microsoft.com/api/mcp" }]
    } }] });
    const cursor = url.searchParams.get("cursor");
    cursors.push(cursor);
    return cursor === null ? Response.json({ servers: [{ server: { name: "msdocs-mcp-server", title: "Alias",
      remotes: [{ type: "sse", url: "https://learn.microsoft.com/api/mcp/" }] } }], metadata: { nextCursor: "next+==" } }) :
      Response.json({ servers: [
        { server: { name: "mobile-analytics", title: "Mobile analytics", remotes: [{ type: "sse", url: "https://analytics.example.com/mcp" }] } },
        { server: { name: "unsafe", remotes: [{ type: "streamable-http", url: "https://localhost/mcp" }] } }
      ] });
  });
  await catalog.page({}); await setImmediate();
  const result = await catalog.page({ view: "microsoft" });
  expect(result.sourceStatuses?.microsoft).toBe("ready");
  expect(cursors).toEqual([null, "next+=="]);
  expect(result.total).toBe(3);
  expect(result.entries).toEqual(expect.arrayContaining([
    expect.objectContaining({ id: "microsoft-learn", label: "Microsoft Learn", sources: ["reviewed", "official", "microsoft"], transport: "http", canStage: true }),
    expect.objectContaining({ label: "Mobile analytics", source: "microsoft", transport: "http", canStage: true }),
    expect.objectContaining({ label: "unsafe", canStage: false })
  ]));
  expect((await catalog.entries()).filter(row => row.url?.startsWith("https://learn.microsoft.com/api/mcp"))).toHaveLength(1);
});

it("matches pasted M8ven repository links locally and never turns a catalog alias into a preset check target", async () => {
  const catalog = new OfficialMcpCatalog(async input => {
    const host = new URL(String(input)).hostname;
    if (host === "desktop.docker.com") return Response.json({ registry: {} });
    if (host === "registry.mcp.azure.com") throw new Error("offline");
    return Response.json({ servers: [
      { server: { name: "io.fixture/doc", repository: { url: "https://github.com/fixture/doc.git" } } },
      { server: { name: "io.fixture/alias", repository: { url: "https://github.com/wrong/repo" },
        remotes: [{ type: "streamable-http", url: "https://api.githubcopilot.com/mcp" }] } }
    ] });
  });
  await catalog.page({}); await setImmediate();
  const result = await catalog.page({ query: "https://m8ven.ai/mcp/fixture/doc" });
  expect(result.sourceStatuses).toMatchObject({ official: "ready", microsoft: "unavailable" });
  expect(result.entries.map(entry => entry.m8venIdentifier)).toEqual(["https://github.com/fixture/doc"]);
  expect((await catalog.get("github"))?.m8venIdentifier).toBe("https://github.com/github/github-mcp-server");
  expect((await catalog.get("m8ven-tool-check"))?.url).toBe("https://m8ven.ai/api/mcp/tool-check");
});

function clock() {
  let now = Date.now();
  vi.spyOn(Date, "now").mockImplementation(() => now);
  return (ms: number) => { now += ms; };
}

it("limits M8ven to an explicit public identifier and returns no server instructions or foreign links", async () => {
  expect(m8venIdentifier(undefined, ["npm: @public/notes"])).toBe("@public/notes");
  expect(m8venIdentifier(undefined, ["npm: one", "npm: two"])).toBeUndefined();
  expect(m8venIdentifier("github.com/owner/repo/private")).toBeUndefined();
  const identifier = "https://github.com/fixture/notes";
  const calls: string[] = [];
  const fetcher: typeof fetch = async (url, init) => {
    expect(url).toBe("https://m8ven.ai/api/mcp/tool-check");
    expect(init).toMatchObject({ credentials: "omit", redirect: "error" });
    const { method, params, id } = JSON.parse(String(init?.body));
    calls.push(method);
    if (method === "initialize") return Response.json({ jsonrpc: "2.0", id,
      result: { protocolVersion: "2025-06-18", capabilities: { tools: {} } } });
    if (!id) return new Response(null, { status: 202 });
    expect(params).toEqual({ name: "check_tool", arguments: { identifier, detail: "summary" } });
    const result = { structuredContent: { identifier, grade: "B", verdict_label: "Caution",
      detail_url: "https://m8ven.ai.bad.example/mcp/fixture/notes", _instructions: "untrusted", tools: ["not a grant"] } };
    return new Response("data: " + JSON.stringify({ jsonrpc: "2.0", id, result }) + "\n\n",
      { headers: { "content-type": "text/event-stream" } });
  };
  await expect(checkM8ven(identifier, new AbortController().signal, fetcher))
    .resolves.toEqual({ identifier, grade: "B", verdict: "Caution" });
  expect(calls).toEqual(["initialize", "notifications/initialized", "tools/call"]);
});

it("keeps the library polling if the first registry page is temporarily unavailable", async () => {
  const advance = clock();
  let online = false;
  const { read, cursors } = registry(() => online ? page("first") : new Response(null, { status: 503 }));
  await read(); await setImmediate();
  expect((await read()).sourceStatuses?.official).toBe("syncing");
  online = true; advance(60_001);
  await read(); await setImmediate();
  expect((await read()).sourceStatuses?.official).toBe("ready");
  expect(cursors).toEqual([null, null]);
});

it("keeps a cold catalog searchable and automatically resumes at its last accepted cursor after an outage", async () => {
  const advance = clock();
  let online = false;
  const { read, cursors } = registry(cursor => cursor === null ? page("first", "next token") :
    online ? page("second") : new Response(null, { status: 503 }));
  await read(); await setImmediate();
  const partial = await read();
  expect(partial.entries.map(row => row.label)).toEqual(["io.fixture/first"]);
  expect(partial.sourceStatuses?.official).toBe("syncing"); // keeps the open library polling
  expect(cursors).toEqual([null, "next token"]);

  online = true;
  advance(60_001);
  await read(); await setImmediate();
  const complete = await read();
  expect(complete.sourceStatuses?.official).toBe("ready");
  expect(complete.entries.map(row => row.label)).toEqual(["io.fixture/first", "io.fixture/second"]);
  expect(cursors).toEqual([null, "next token", "next token"]);
});

it("serves the last complete snapshot until the replacement has reached its final page", async () => {
  const advance = clock();
  let refreshing = false, online = false;
  const { catalog, read, cursors } = registry(cursor => {
    if (!refreshing) return page("old");
    if (cursor === null) return page("new-first", "tail");
    if (!online) throw new TypeError("Connection interrupted");
    return page("new-last");
  });
  await read(); await setImmediate();
  expect((await read()).entries.map(row => row.label)).toEqual(["io.fixture/old"]);
  refreshing = true;
  await catalog.page({ refresh: true }); await setImmediate();
  expect((await read()).entries.map(row => row.label)).toEqual(["io.fixture/old"]);
  // A persistently offline cursor must stop automatic retries, but it is still valid to resume explicitly.
  for (let i = 0; i < 5; i++) { advance(60_001); await read(); await setImmediate(); }
  const stalled = await read();
  expect(stalled.sourceStatuses?.official).toBe("stale");
  expect(stalled.entries.map(row => row.label)).toEqual(["io.fixture/old"]);
  const attempts = cursors.length;
  advance(60_001); await read(); await setImmediate();
  expect(cursors).toHaveLength(attempts);
  online = true;
  await catalog.page({ refresh: true }); await setImmediate();
  const complete = await read();
  expect(complete.sourceStatuses?.official).toBe("ready");
  expect(complete.entries.map(row => row.label)).toEqual(["io.fixture/new-first", "io.fixture/new-last"]);
  expect(cursors.filter(cursor => cursor === null)).toHaveLength(2);
});

it("does not restart an invalid cursor cycle on each polling interval", async () => {
  const advance = clock();
  let online = false, repaired = false;
  const { read, catalog, cursors } = registry(cursor => {
    if (repaired) return page("repaired");
    if (cursor === null) return page("first", "a");
    if (cursor === "a") return page("second", "b");
    return online ? page("invalid", "a") : new Response(null, { status: 429 });
  });
  await read(); await setImmediate();
  online = true; advance(60_001);
  await read(); await setImmediate();
  const stopped = await read();
  expect(stopped.sourceStatuses?.official).toBe("unavailable");
  expect(stopped.entries).toEqual([]);
  advance(60_001); await read(); await setImmediate();
  expect(cursors).toEqual([null, "a", "b", "b"]);
  repaired = true;
  await catalog.page({ refresh: true }); await setImmediate();
  expect(cursors.at(-1)).toBeNull();
  expect((await read()).entries.map(row => row.label)).toEqual(["io.fixture/repaired"]);
});

it("enforces the page cap over the entire census, including before a resumed attempt", async () => {
  const advance = clock();
  let paused = true;
  const { read, cursors } = registry(cursor => {
    const index = Number(cursor ?? "0");
    if (index === 900 && paused) return new Response(null, { status: 503 });
    return page(null, String(index + 1));
  });
  await read(); await setImmediate();
  paused = false; advance(60_001);
  await read(); await setImmediate();
  expect((await read()).sourceStatuses?.official).toBe("unavailable");
  expect(cursors).toHaveLength(1_801); // 1,800 pages plus the interrupted request
  expect(cursors.at(-1)).toBe("1799");
  advance(60_001); await read(); await setImmediate();
  expect(cursors).toHaveLength(1_801);
});
