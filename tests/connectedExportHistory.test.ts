import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, beforeEach, expect, it } from "vitest";
import { BrainStorageOperationSession } from "../src/main/brainStorageOperations";
import { collectConnectedArchive, readConnectedArchiveDirectory, saveConnectedArchive, validateConnectedArchive } from "../src/main/connectedBrainArchive";
import { sqliteFilename } from "../src/main/sqliteFilename";

const sha = (text: string) => createHash("sha256").update(text).digest("hex");
let root: string;
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "connected-history-")); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

async function put(path: string, text: string) {
  const target = join(root, path);
  await mkdir(dirname(target), { recursive: true });
  if (!path.endsWith(".sqlite3")) return writeFile(target, text);
  const db = new DatabaseSync(sqliteFilename(target));
  try { db.exec(text); } finally { db.close(); }
}

// Two exact aliases of one tiny regional owner. No native worker or real model.
async function fixture() {
  const parents = ["a", "b"].map(parentId => ({ parentId, regionId: "one", generationSha256: sha(parentId) }));
  const native = '{"brain_id":"a","config":{"strength":1.0}}';
  const region = { ...parents[0], enginePath: "merge/parents/a/engine", metadataSha256: sha(native),
    neuralSha256: sha("neural"), coreSha256: sha("core"), plasticitySha256: sha("plastic") };
  const descriptor = { format: "omni-connected-native-regions", formatVersion: 1, parents, regions: [region], sha256: sha("descriptor") };
  const generationManifest = "generations/" + sha("state") + "/manifest.json";
  const generation = JSON.stringify({ contentSha256: sha("state"), shards: [] });
  const persistence = { generationManifest, activeGeneration: sha("state"), generationManifestSha256: sha(generation) };
  const enginePath = "engine/connected-state/one";
  const metadata = { connected_regions: descriptor, connected_graph_states: { format: "omni-connected-graph-states", formatVersion: 1,
    descriptorSha256: descriptor.sha256, sha256: sha("graph"), regions: { one: { enginePath, substrate: { persistence } } } } };
  await put("full-merge.json", '{"format":"omni-full-brain-merge","formatVersion":1}');
  await put("merge/parents.jsonl", JSON.stringify({ format: "omni-full-merge-parent-index", formatVersion: 1, parents }));
  await put("merge/host-history.sqlite3", "CREATE TABLE records(kind TEXT, payload_json TEXT); INSERT INTO records VALUES('file','{}')");
  for (const parent of parents) await put("merge/parents/" + parent.parentId + "/brain.json", JSON.stringify({ id: parent.parentId, messages: [] }));
  await put("merge/parents/a/engine/brain.json", native);
  await put("merge/parents/a/engine/core.safetensors", "core");
  await put("merge/parents/a/engine/plasticity.safetensors", "plastic");
  await put("merge/parents/a/conversation/ledger.sqlite3", "CREATE TABLE entries(payload_json TEXT)");
  await put("engine/connected-runtime.sqlite3", "CREATE TABLE conversation_payloads(payload_json TEXT)");
  await put(enginePath + "/substrate/" + generationManifest, generation);
  const scopes = [{ engine: "engine", sourceEngine: join(root, "engine"), metadata }];
  const collect = (includeRawHistory?: boolean) => collectConnectedArchive({
    instanceRoot: root, stagingDirectory: join(root, "stage"), scopes,
    operation: { ...new BrainStorageOperationSession("check", "export").hooks, includeRawHistory },
    collectSubstrate: async (_path, prefix) => ({ sources: [
      { name: prefix + "/manifest.json", contents: Buffer.from(JSON.stringify(persistence)) },
      { name: prefix + "/" + generationManifest, contents: Buffer.from(generation) }
    ] })
  });
  return { collect, scopes };
}

it("round-trips a merged archive with empty chat ledgers and unchanged native bytes", async () => {
  const { collect, scopes } = await fixture();
  await put("merge/parents/b/origin.json", '{"journal":[{"kind":"system","summary":"Immutable origin created."}]}');
  await put("merge/parents/b/engine/brain.json", '{"workspace_items":[{"id":"position","salience":0.9}]}');
  await put("merge/parents/b/engine/state/working-memory.sqlite3", "CREATE TABLE working_pages(metadata_json TEXT); INSERT INTO working_pages VALUES('{}')");
  await put("merge/blobs/" + sha("core"), "core");
  const archive = await collect(false);
  await saveConnectedArchive(archive!, join(root, "stage"));
  const restored = await readConnectedArchiveDirectory(join(root, "stage"));
  await validateConnectedArchive(restored, scopes);
  expect(await readFile(restored!.files.get("merge/parents/a/engine/brain.json")!.sourcePath!, "utf8")).toContain('"strength":1.0');
});

it.each([
  ["merge/host-history.sqlite3", "INSERT INTO records VALUES('action','private-output')"],
  ["engine/connected-runtime.sqlite3", "INSERT INTO conversation_payloads VALUES('private-chat')"],
  ["merge/parents/a/conversation/ledger.sqlite3", "INSERT INTO entries VALUES('private-message')"],
  ["merge/parents/a/engine/conversation.sqlite3", "CREATE TABLE entries(payload_json TEXT); INSERT INTO entries VALUES('private-action')"],
  ["merge/parents/a/activity/ledger.sqlite3", "CREATE TABLE training_source_versions(sequence INTEGER, payload_json TEXT); CREATE TABLE journal_entries(payload_json TEXT); INSERT INTO journal_entries VALUES('{\"kind\":\"tool\",\"detail\":\"private-output\"}')"],
  ["merge/parents/b/brain.json", '{"id":"b","traces":[{"text":"private-thought"}]}'],
  ["merge/parents/b/engine/brain.json", '{"runtime_card":{"workspace":{"items":[{"text":"private-chat"}]}}}'],
  ["merge/parents/b/engine/state/working-memory.sqlite3", "CREATE TABLE working_pages(metadata_json TEXT); INSERT INTO working_pages VALUES('{\"text\":\"private-chat\"}')"],
  ["merge/blobs/" + sha("private-orphan"), "private-orphan"],
  ["merge/parents/b/merge/parents/c/engine/origin/brain.json", '{"completed_chat_turns":[{"text":"private-turn"}]}'],
  ["merge/parents/b/merge/parents/c/engine/action-result-learning/evidence/row.jsonl", '{"arguments":"private-input"}'],
  ["merge/parents/b/engine/operational-mcp-tasks/payloads/row.json", '{"result":"private-output"}'],
  ["merge/parents/b/engine/.execution/checkpoint/manifest.json", '{"actions":["private-action"]}'],
  ["merge/parents/b/snapshots/old/connected/payloads/raw", "private-snapshot"]
])("refuses a history-free export with protected evidence at %s without touching its source", async (path, data) => {
  const { collect } = await fixture();
  await put(path, data);
  const original = await readFile(join(root, path));
  await expect(collect(false)).rejects.toThrow(/raw history/i);
  expect(await readFile(join(root, path))).toEqual(original);
  expect((await collect())!.files.has(path)).toBe(true);
});
