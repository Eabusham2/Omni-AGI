import { createHash } from "node:crypto";
import { mkdtemp, readFile, readdir, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { StarterMaterialsService, type StarterMaterialsDependencies } from "../src/main/starterMaterials";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import { detectDatasetFormat } from "../src/main/dataIngestion";
import { STARTER_MATERIAL_CATALOG, STARTER_MATERIAL_SOURCES, type StarterMaterialProgress } from "../src/shared/starterMaterials";

const roots: string[] = [];
afterEach(async () => { await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true }))); });
async function fixture(overrides: Partial<StarterMaterialsDependencies> = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-starter-material-test-")); roots.push(root);
  const storePath = join(root, "pending.json"), selections = new BuildResourceSelectionStore(storePath);
  const fetch = vi.fn<StarterMaterialsDependencies["fetch"]>(async (_url, _init, check) => {
    await check(_url);
    return new Response("Ordinary source text.\n", { headers: { "content-type": "text/plain", "content-length": "22" } });
  });
  const checkDisk = vi.fn(async (_path: string, _bytes: number) => undefined);
  const service = new StarterMaterialsService({ root: join(root, "sources"), selections, fetch, checkDisk, ...overrides });
  return { root, storePath, service, selections, fetch, checkDisk };
}
const request = { requestId: "request-1", materialId: "reading", tier: "small" as const };

describe("optional initial-learning starter source custody", () => {
  it("rejects malformed UltraChat downloads before publishing SFT and removes the temporary archive", async () => {
    const f = await fixture();
    const stage = vi.fn(async () => []);
    await expect(f.service.stageSftSample("small", { stageSftFiles: stage })).rejects.toThrow(/size|checksum/i);
    expect(f.fetch.mock.calls[0]![0].pathname).toMatch(/ultrachat-200k-small\.zip\.part00001$/);
    expect(stage).not.toHaveBeenCalled();
    expect(await f.selections.list()).toEqual([]);
    expect(await readdir(join(f.root, "sources"))).toEqual([]);
  });

  it("lists useful text/image/audio/video sizes without fetching or building anything", async () => {
    const f = await fixture();
    const catalog = await f.service.catalog();
    expect(new Set(catalog.flatMap(item => item.modalities))).toEqual(new Set(["text", "image", "audio", "video", "app"]));
    expect(catalog.filter(item => !item.included).every(item => item.tiers.length > 0)).toBe(true);
    expect(catalog.find(item => item.id === "hf-pile-00")?.tiers.map(tier => tier.id)).toEqual(["large"]);
    for (const item of catalog) for (const tier of item.tiers) {
      expect(tier.fileCount).toBe(tier.sourceIds.length);
      expect(tier.downloadBytes).toBe(tier.sourceIds.reduce((n, key) => n + STARTER_MATERIAL_SOURCES[key]!.observedBytes, 0));
      expect(tier.maxDownloadBytes).toBeGreaterThanOrEqual(tier.downloadBytes);
    }
    expect(f.fetch).not.toHaveBeenCalled(); expect(f.checkDisk).not.toHaveBeenCalled();
    expect(await f.selections.list()).toEqual([]);
    await expect(f.service.attach(1, { ...request, materialId: "studio" })).rejects.toThrow("already included once");
    expect(f.fetch).not.toHaveBeenCalled();
  });

  it("downloads actual source bytes, hashes them, retains attribution and restores normal Build selections", async () => {
    const f = await fixture(), events: StarterMaterialProgress[] = [];
    const result = await f.service.attach(1, request, event => events.push(event));
    expect(result.starterMaterial).toEqual({ id: "reading", tier: "small" });
    expect(result).not.toHaveProperty("paths");
    const stored = (await f.selections.get(result.id))!;
    expect(stored.state).toBe("selected"); expect(stored.paths).toHaveLength(2);
    expect(await readFile(stored.paths[0]!, "utf8")).toBe("Ordinary source text.\n");
    expect(await readFile(stored.paths[1]!, "utf8")).toContain("Project Gutenberg");
    const receipt = JSON.parse(await readFile(join(dirname(stored.paths[0]!), "receipt.json"), "utf8"));
    expect(receipt.sources[0].sha256).toBe(createHash("sha256").update("Ordinary source text.\n").digest("hex"));
    expect(receipt.sources[0]).not.toHaveProperty("upstreamSha256");
    expect((await new BuildResourceSelectionStore(f.storePath).list())[0]).toEqual(result);
    expect(events.at(-1)).toMatchObject({ ...request, phase: "ready", receivedBytes: 22, totalBytes: 22 });
    expect(f.checkDisk.mock.calls[0]![1]).toBeGreaterThan(174311);
    expect(f.fetch).toHaveBeenCalledExactlyOnceWith(new URL(STARTER_MATERIAL_SOURCES.alice!.url),
      expect.objectContaining({ credentials: "omit", signal: expect.any(AbortSignal) }), expect.any(Function));
    await expect(f.service.attach(1, { ...request, requestId: "again" })).rejects.toThrow("already attached");
    expect(f.fetch).toHaveBeenCalledTimes(1);
  });

  it("detaches only unclaimed downloaded sources and never deletes ordinary user files", async () => {
    const f = await fixture(), result = await f.service.attach(1, request), stored = (await f.selections.get(result.id))!;
    expect(await f.service.discard(result.id)).toBe(true);
    await expect(readFile(stored.paths[0]!)).rejects.toMatchObject({ code: "ENOENT" });
    expect(await f.selections.list()).toEqual([]);
    const path = join(f.root, "my.txt"), now = new Date().toISOString(); await writeFile(path, "user file");
    await f.selections.put({ id: "manual", kind: "files", label: "my file", itemCount: 1, paths: [path], state: "selected", createdAt: now, updatedAt: now });
    expect(await f.service.discard("manual")).toBe(true); expect(await readFile(path, "utf8")).toBe("user file");
  });

  it("prevents overlapping prefix samples and original shards from attaching as separate collections", async () => {
    const base = STARTER_MATERIAL_CATALOG.find(item => item.id === "reading")!;
    for (const pair of [["train-00", "hf-pile-00"], ["tinystories", "hf-tinystories"],
      ["ultrachat-200k", "hf-ultrachat-200k"], ["sample-10bt", "hf-fineweb-edu"]]) {
      for (const [selected, requested] of [pair, [...pair].reverse()]) {
        const f = await fixture({ catalog: pair.map(id => ({ ...base, id })) });
        const now = new Date().toISOString();
        await f.selections.put({ id: "existing", kind: "files", label: "Existing collection", itemCount: 1,
          paths: [join(f.root, "existing.jsonl")], createdAt: now, updatedAt: now, state: "selected",
          starterMaterial: { id: selected!, tier: "small" } });
        await expect(f.service.attach(1, { ...request, materialId: requested! })).rejects.toThrow(/collection is already attached/);
        expect(f.fetch).not.toHaveBeenCalled(); expect(f.checkDisk).not.toHaveBeenCalled();
        expect(await f.selections.list()).toHaveLength(1);
      }
    }
  });

  it("preserves a selection and its source bytes after initial learning claims it", async () => {
    const f = await fixture(), result = await f.service.attach(1, request);
    const stored = await f.selections.claim(result.id, "inert-owner");
    await expect(f.service.discard(result.id)).rejects.toThrow("Initial learning already owns");
    expect(await readFile(stored.paths[0]!, "utf8")).toBe("Ordinary source text.\n");
    expect((await f.selections.get(result.id))!.brainId).toBe("inert-owner");
  });

  it.each([
    ["size header", () => new Response("x", { headers: { "content-type": "text/plain", "content-length": "99999999" } }), /size/],
    ["actual size", () => new Response("x".repeat(200000), { headers: { "content-type": "text/plain" } }), /maximum size/],
    ["HTML error", () => new Response("<html>denied</html>", { headers: { "content-type": "text/html" } }), /instead of text/],
    ["truncated file", () => new Response("short", { headers: { "content-type": "text/plain", "content-length": "9" } }), /unexpected byte count/],
    ["empty response", () => new Response("", { headers: { "content-type": "text/plain" } }), /unexpected byte count/]
  ] as const)("fails closed on %s and cleans unpublished material", async (_name, response, error) => {
    const f = await fixture({ fetch: async () => response() });
    await expect(f.service.attach(1, request)).rejects.toThrow(error);
    expect(await f.selections.list()).toEqual([]); expect(await readdir(join(f.root, "sources"))).toEqual([]);
  });

  it("verifies upstream SHA256 for image bytes before attachment", async () => {
    const png = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10, 0, 0]);
    const f = await fixture({ fetch: async () => new Response(png, { headers: { "content-type": "image/png" } }) });
    await expect(f.service.attach(1, { ...request, materialId: "images" })).rejects.toThrow("checksum");
    expect(await f.selections.list()).toEqual([]); expect(await readdir(join(f.root, "sources"))).toEqual([]);
  });

  it("rejects undeclared redirects before request, and arbitrary URL operands", async () => {
    const f = await fixture({ fetch: async (_url, _init, check) => { await check(new URL("https://127.0.0.1/private")); throw new Error("unreachable"); } });
    await expect(f.service.attach(1, request)).rejects.toThrow("outside its declared");
    await expect(f.service.attach(1, { ...request, url: "https://evil.example/data" } as typeof request)).rejects.toThrow("Invalid starter");
    expect(await f.selections.list()).toEqual([]);
  });

  it("uses request-owner cancellation, closes a blocked body and removes partial files", async () => {
    let began!: () => void; const started = new Promise<void>(resolve => { began = resolve; });
    const canceled = vi.fn();
    const f = await fixture({ fetch: async () => new Response(new ReadableStream({ start(controller) { controller.enqueue(new TextEncoder().encode("first")); began(); }, cancel: canceled }),
      { headers: { "content-type": "text/plain" } }) });
    const promise = f.service.attach(1, request); const rejected = expect(promise).rejects.toThrow("canceled");
    await started;
    expect(f.service.cancel(2, request.requestId)).toBe(false); expect(f.service.cancel(1, request.requestId)).toBe(true);
    await rejected; expect(canceled).toHaveBeenCalled();
    expect(await f.selections.list()).toEqual([]); expect(await readdir(join(f.root, "sources"))).toEqual([]);
  });

  it("checks disk before any network and rejects symlink storage roots", async () => {
    const disk = await fixture({ checkDisk: async () => { throw new Error("reserve"); } });
    await expect(disk.service.attach(1, request)).rejects.toThrow("reserve"); expect(disk.fetch).not.toHaveBeenCalled();
    const f = await fixture(); await symlink(f.root, join(f.root, "sources"));
    await expect(f.service.attach(1, request)).rejects.toThrow("app-owned folder"); expect(f.fetch).not.toHaveBeenCalled();
  });

  it("registers only source formats supported by the existing complete initial-ingestion path", async () => {
    for (const source of Object.values(STARTER_MATERIAL_SOURCES)) {
      const preparedName = source.kind === "zstd" ? source.filename.replace(/\.zst$/, "") : source.filename;
      expect(["text", "jsonl", "parquet", "image", "archive", "video"]).toContain(detectDatasetFormat(preparedName));
      if (source.kind === "zstd") expect(source.expandedBytes).toBeGreaterThan(0);
      expect(source.url).toMatch(/^https:\/\//); expect(source.licenseUrl).toMatch(/^https:\/\//);
      expect(source.filename).not.toMatch(/\.(?:gguf|safetensors|pt|pth|bin|exe|js|py)$/);
    }
    const native = await readFile(join(process.cwd(), "engine/omni_core/datasets.py"), "utf8");
    expect(native).toContain('tarfile.open(path, mode="r:*")');
    expect(native).toContain('".flac"'); expect(native).toContain('".txt"');
    const service = await readFile(join(process.cwd(), "src/main/starterMaterials.ts"), "utf8");
    expect(service).not.toMatch(/engine\.request|createBrain\(|startBuildResource\(|generate_modality|\.train\(/);
    const coordinator = await readFile(join(process.cwd(), "src/main/buildInitializationCoordinator.ts"), "utf8");
    expect(coordinator).toContain("private readonly selections: BuildResourceSelectionStore");
    expect(coordinator).toContain("selection.paths");
    expect(STARTER_MATERIAL_CATALOG.find(item => item.id === "studio")!.included).toBe(true);
  });

  it("retires a selection when cancellation arrives during durable publication", async () => {
    const f = await fixture(), put = f.selections.put.bind(f.selections);
    vi.spyOn(f.selections, "put").mockImplementation(async selection => {
      await put(selection); f.service.cancel(1, request.requestId);
    });
    await expect(f.service.attach(1, request)).rejects.toThrow("canceled");
    expect(await new BuildResourceSelectionStore(f.storePath).list()).toEqual([]);
    expect(await readdir(join(f.root, "sources"))).toEqual([]);
  });

  it.runIf(process.env.OMNI_STARTER_NETWORK_SMOKE === "1")("bounded live HTTPS source -> normal selected files -> detach (no brain)", async () => {
    const { safeFetch } = await import("../src/main/brainService");
    const f = await fixture({ fetch: (url, init, beforeRequest) => safeFetch(url, init, 3, { beforeRequest }) });
    const result = await f.service.attach(1, { ...request, materialId: "images" });
    expect(result.bytes).toBeGreaterThan(380024); expect(result.bytes).toBeLessThan(400000);
    const stored = (await f.selections.get(result.id))!;
    expect(stored.paths).toHaveLength(3); expect(stored.state).toBe("selected");
    for (const [index, key] of ["camera", "cat"].entries()) {
      expect(createHash("sha256").update(await readFile(stored.paths[index]!)).digest("hex")).toBe(STARTER_MATERIAL_SOURCES[key]!.sha256);
    }
    expect(await f.service.discard(result.id)).toBe(true); expect(await f.selections.list()).toEqual([]);
  }, 30_000);
});
