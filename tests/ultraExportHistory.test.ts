/** Inert Store2 fixtures. No model, Python worker or live checkpoint is opened. */
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import { collectNativeUltraArchive } from "../src/main/ultraOmniArchive";
import { projectUltraExportHistory } from "../src/main/ultraExportHistory";
import { UltraNativeHostTreeWire } from "../src/main/ultraNativeTreeWire";
import { wholeBrainCatalogCanonical as canonical } from "../src/main/wholeBrainCatalogPortability";

const roots: string[] = [];
afterEach(async () => { for (const path of roots.splice(0)) await rm(path, { recursive: true, force: true }); });
const sha = (text: string) => createHash("sha256").update(text).digest("hex");
const options = { checkDisk: async () => {} };
const wire = (value: unknown) => canonical(value).replaceAll('"FLOAT"', "1.0");

async function store(engine: string, role: string, state: unknown) {
  const generation = "gen-" + "1".repeat(32), owner = role === "host" ? "brain-ultra-complete:" + sha("fixture") : role;
  const root = join(engine, "ultra-state", role), dir = join(root, generation);
  await mkdir(join(dir, "blobs"), { recursive: true });
  const blobs = new Map<string, string>();
  let nodeCount = 0;
  function node(value: unknown): unknown {
    nodeCount++;
    if (Buffer.isBuffer(value)) {
      const text = value.toString(); blobs.set(sha(text), text);
      return ["x", sha(text)];
    }
    if (value === null) return ["n"];
    if (Array.isArray(value)) return ["l", value.map(node)];
    if (typeof value === "object") return ["d", Object.entries(value).map(([key, item]) => [key, node(item)])];
    if (typeof value === "number") return ["i", String(value)];
    return [value === "FLOAT" ? "f" : typeof value === "boolean" ? "b" : "s", value];
  }
  const tree = node(state);
  for (const [key, data] of blobs) await writeFile(join(dir, "blobs", key + ".bin"), data);
  const manifest = wire({ format: "omni-ultra-state", version: 1, owner, generation, revision: 1, tree, nodeCount,
    payloadBytes: [...blobs.values()].reduce((sum, item) => sum + item.length, 0),
    blobs: [...blobs].map(([sha256, item]) => ({ sha256, size: item.length })) });
  await writeFile(join(root, "OWNER.json"), wire({ format: "omni-ultra-state-owner", version: 1, owner }));
  await writeFile(join(dir, "generation.json"), wire({ format: "omni-ultra-state-generation", version: 1, owner, generation, revision: 1 }));
  await writeFile(join(dir, "manifest.json"), manifest);
  return { format: "omni-ultra-state-pointer", version: 1, generation, owner, revision: 1, manifestSha256: sha(manifest) };
}

async function fixture(extra: Record<string, unknown> = {}) {
  const path = await realpath(await mkdtemp(join(tmpdir(), "ultra-history-")));
  roots.push(path);
  const engine = join(path, "live");
  const neural = await store(engine, "neural", { learned: Buffer.from("neural") });
  const memory = await store(engine, "memory", { learned: Buffer.from("memory") });
  const metadata = { brain_id: "fixture", config: { hardware_tier: "ultra-workstation", gain: "FLOAT" },
    mutable_state: { format: "omni-ultra-native-neural-component", version: 1, pointer: neural },
    substrate: { persistence: { format: "omni-ultra-native-memory-component", version: 1, pointer: memory,
      counts: { neurons: 0, assemblies: 0, synapses: 0 } } },
    attention_overlay: { epoch: 0, ids: ["retained"] }, ultraLiveBoundary: { previous: "PRIVATE" },
    conversation: { headSequence: 2 }, completed_chat_turns: [{ arguments: "PRIVATE", output: "PRIVATE" }],
    completed_idle_speech: [{ id: "PRIVATE" }], completed_idle_handoffs: [{ controlId: "PRIVATE" }],
    recent_token_context: [89, 90], recent_token_activity: { spans: ["PRIVATE"] },
    workspace_items: [{ source: "PRIVATE" }], current_context: { tokenCount: 2 }, ...extra };
  const reference = { count: 1, highWaterId: 2, allocationSequence: 2, rowSha256: sha("PRIVATE-row") };
  const pointer = await store(engine, "host", { format: "omni-ultra-complete-brain-state", version: 1, revision: 1,
    brainId: "fixture", metadata, neural, memory, binding: { working: reference, parameterChecksum: sha("learned") },
    activity: { working: [Buffer.from("PRIVATE-work")], workspaceItems: metadata.workspace_items, liquid: Buffer.from("kept") },
    acceptedWorking: { cache: Buffer.from("PRIVATE-cache") }, freshAttentionPendingClear: false,
    replay: { rows: Buffer.from("kept") }, working: { ...reference, kind: "working", format: "omni-ultra-host-sqlite-rows",
      version: 1, maxRowBytes: 4096, activityBaseline: null, rows: Buffer.from("PRIVATE-row") } });
  const raw = wire({ ...metadata, ultra_state: { format: "omni-ultra-complete-brain-state", version: 1, pointer, metadataSha256: sha(wire(metadata)) } });
  await writeFile(join(engine, "brain.json"), raw);
  const input = { engine, metadata: JSON.parse(raw) };
  return { path, engine, raw, input, source: await collectNativeUltraArchive({ current: input, origin: input }) };
}

it("re-seals both host trees without chat or private scratch bytes, preserving exact learned owners and live files", async () => {
  const { path, engine, raw, input, source } = await fixture();
  const projected = await projectUltraExportHistory(source, join(path, "private"), options);
  for (const scope of ["current", "origin"] as const) {
    const text = projected[scope].toString(), next = JSON.parse(text), archive = projected.capture.archives[scope];
    expect(text).not.toContain("PRIVATE");
    expect(next.conversation.headSequence).toBe(0);
    expect(next.recent_token_context).toEqual([]);
    expect(next.ultraLiveBoundary).toBeUndefined();
    expect(next.attention_overlay).toEqual(input.metadata.attention_overlay);
    expect(text).toContain('"gain":1.0');
    expect(next.mutable_state).toEqual(input.metadata.mutable_state);
    expect(next.substrate).toEqual(input.metadata.substrate);
    expect(archive.parent).toEqual(next.ultra_state);
    expect(archive.metadataSha256).toBe(sha(text));
    const manifest = await readFile(archive.files.get("ultra-state/host/" + next.ultra_state.pointer.generation + "/manifest.json")!, "utf8");
    const tree = new UltraNativeHostTreeWire(manifest);
    expect(sha(tree.json("metadata"))).toBe(next.ultra_state.metadataSha256);
    expect(tree.value("acceptedWorking")).toBeNull();
    expect(tree.value("binding").working).toEqual({ count: 0, highWaterId: 0, allocationSequence: 0, rowSha256: sha("") });
    expect([...archive.files.keys()]).toContain("ultra-state/host/" + next.ultra_state.pointer.generation + "/blobs/" + sha("kept") + ".bin");
    for (const file of archive.files.values()) expect(await readFile(file, "utf8")).not.toContain("PRIVATE");
  }
  expect(await readFile(join(engine, "brain.json"), "utf8")).toEqual(raw);
  await collectNativeUltraArchive({ current: input, origin: input });
});

it("rejects a working-page history sealed into an active source cursor", async () => {
  const { path, source } = await fixture({ ingestion_joint_generation: { bound: true } });
  await expect(projectUltraExportHistory(source, join(path, "private"), options)).rejects.toThrow(/ingestion|cursor/i);
});
