/** Project a private, standalone Ultra host. Its metadata is present twice:
 * once in brain.json and once in the typed host Store beside the actual
 * temporary caches. Never publish either copy without its other half. */
import { createHash, randomUUID } from "node:crypto";
import { mkdir } from "node:fs/promises";
import { dirname, join } from "node:path";
import { checkedUltraStore, checkedUltraStoreSourceText, ultraPointer } from "./executionCheckpointPortability";
import { withoutNativeHistory } from "./exportHistory";
import { writeMutableFileIsolated } from "./mutableFileIsolation";
import { canonicalNativeJsonMember, canonicalNativeJsonValues, omitNativeJsonObjectMember, rewriteNativeJsonValues } from "./nativeJsonValues";
import { UltraNativeHostTreeWire } from "./ultraNativeTreeWire";
import { collectNativeUltraArchive, type NativeUltraArchiveCapture } from "./ultraOmniArchive";
import { copyUltraStateFile, ultraStateFileNames, type NativeUltraStateArchive } from "./ultraStatePortability";
import { admitWholeBrainCatalogMemory, readWholeBrainCatalogMetadata, wholeBrainCatalogCanonical,
  type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

type Options = WholeBrainCatalogReadOptions & { checkDisk(bytes: number): Promise<void> };
const digest = (value: string) => createHash("sha256").update(value).digest("hex");
const emptySha = digest("");
const emptyRows = { allocationSequence: 0, count: 0, highWaterId: 0, rowSha256: emptySha };
const canonical = (text: string) => canonicalNativeJsonMember('{"root":' + text + '}', "root");

/** Store2 distinguishes integers, floats and tuples. Only the JSON metadata
 * subtree is rebuilt. Use the source lexeme even for integral floats (-0.0,
 * 1.0) and exponents; all other typed nodes stay on their original wire. */
function metadataTree(text: string): string {
  return JSON.parse(text, (_key, value, context?: { source?: string }) => {
    if (value === null) return '["n"]';
    if (typeof value === "number") {
      const numeric = context?.source;
      if (!numeric || !Number.isFinite(value)) throw new Error("Ultra export needs exact native number lexemes.");
      return /[.eE]/.test(numeric) ? '["f",' + numeric + ']' : '["i","' + numeric + '"]';
    }
    if (typeof value === "string") return '["s",' + JSON.stringify(value) + ']';
    if (typeof value === "boolean") return '["b",' + value + ']';
    if (Array.isArray(value)) return '["l",[' + value.join(",") + ']]';
    return '["d",[' + Object.entries(value).map(([name, node]) => '[' + JSON.stringify(name) + ',' + node + ']').join(",") + ']]';
  });
}

function projectRoot(raw: Buffer): string {
  const original = raw.toString("utf8"), state = JSON.parse(original);
  if (state.ingestion_joint_generation != null || Object.keys(state.ingestion_checkpoints ?? {}).length)
    throw new Error("Finish the Ultra ingestion cursor before exporting without history; it binds the original working pages.");
  if (state.ultra_connected || state.ultraMetadataPublication || state.ultra_metadata_identity_provenance ||
      state.ultra_execution_identity_provenance || state.ultra_idle_speech || state.connected_executions)
    throw new Error("Ultra cannot omit sealed connected or suspended history from this checkpoint.");
  let next = withoutNativeHistory(raw).toString("utf8");
  // Ultra restores this overlay from its learned memory component and checks
  // its epoch and ID sets. It holds no conversation text or action payloads.
  const retained = ["attention_overlay", "fresh_attention_boundary"].filter(key => Object.hasOwn(state, key));
  if (retained.length) next = rewriteNativeJsonValues(next, canonicalNativeJsonValues(original, retained.map(key => [key])));
  const remaining = JSON.parse(next);
  for (const key of ["ultraLiveBoundary", "ultra_replay_wave", "completed_idle_handoffs"])
    if (Object.hasOwn(remaining, key)) next = omitNativeJsonObjectMember(next, key);
  return canonical(next);
}

type Node = [string, any?];
function hostProjection(host: Record<string, any>, body: string, generation: string) {
  const edits = new Map<string, string>();
  const replace = (fields: string[], value: string): void => {
    let node: Node = host.tree;
    const path = ["tree"];
    for (const field of fields) {
      const index = node[0] === "d" ? node[1].findIndex(([name]: [string]) => name === field) : -1;
      if (index < 0) throw new Error("Ultra host history is missing its native " + field + " field.");
      path.push("1", String(index), "1");
      node = node[1][index][1];
    }
    edits.set(JSON.stringify(path), value);
  };
  replace(["metadata"], metadataTree(body));
  replace(["acceptedWorking"], '["n"]');
  replace(["freshAttentionPendingClear"], '["b",false]');
  replace(["activity", "working"], '["t",[]]');
  replace(["activity", "workspaceItems"], '["l",[]]');
  replace(["binding", "working"], metadataTree(JSON.stringify(emptyRows)));
  const working = JSON.parse(metadataTree(JSON.stringify({ ...emptyRows, format: "omni-ultra-host-sqlite-rows",
    version: 1, kind: "working", maxRowBytes: 1024 + 9 * 16, activityBaseline: null })));
  working[1].push(["rows", ["x", emptySha]]);
  replace(["working"], JSON.stringify(working));
  edits.set('["generation"]', JSON.stringify(generation));
  const projected = rewriteNativeJsonValues(checkedUltraStoreSourceText(host), edits);
  // Byte leaves may be shared. Include only leaves reachable from the new
  // typed tree, including the empty SQL stream used by restore_rows.
  const referenced = new Set<string>();
  let nodeCount = 0;
  const visit = ([tag, value]: Node): void => {
    nodeCount++;
    if (tag === "d") for (const [, child] of value) visit(child);
    else if (tag === "l" || tag === "t") for (const child of value) visit(child);
    else if (tag === "x") referenced.add(value);
  };
  visit(JSON.parse(projected).tree);
  const sizes = new Map<string, number>(host.blobs.map(({ sha256, size }: {sha256: string; size: number}) => [sha256, size]));
  sizes.set(emptySha, 0);
  const blobs = [...referenced].sort().map(sha256 => ({ sha256, size: sizes.get(sha256)! }));
  const payloadBytes = blobs.reduce((total, item) => total + item.size, 0);
  if (!Number.isSafeInteger(payloadBytes)) throw new Error("Ultra export lost a retained host blob.");
  const manifest = rewriteNativeJsonValues(projected, new Map([
    ['["blobs"]', JSON.stringify(blobs)], ['["payloadBytes"]', String(payloadBytes)], ['["nodeCount"]', String(nodeCount)]
  ]));
  if (new UltraNativeHostTreeWire(manifest).json("metadata") !== body)
    throw new Error("Ultra export lost exact metadata bytes while re-sealing its host.");
  return { manifest, referenced };
}

async function projectScope(source: NativeUltraStateArchive, engine: string, options: Options): Promise<Buffer> {
  const names = [...ultraStateFileNames(source)];
  if (names.some(name => !/^ultra-state\/(host|neural|memory)\//.test(name)))
    throw new Error("Ultra cannot exclude history from this checkpoint's nested or sealed data.");
  const expected = { bytes: Number(source.sourceBefore.bytes), sha256: source.metadataSha256 };
  const { raw } = await readWholeBrainCatalogMetadata(source.metadataSourcePath, options, expected);
  const projected = projectRoot(raw), body = omitNativeJsonObjectMember(projected, "ultra_state");
  const pointer = ultraPointer(JSON.parse(projected).ultra_state.pointer);
  const host = await checkedUltraStore(dirname(source.metadataSourcePath), "host", pointer);
  await admitWholeBrainCatalogMemory(options, raw.length * 32 + Buffer.byteLength(checkedUltraStoreSourceText(host)) * 32 +
    262144, "Ultra history-free host projection");
  const generation = "gen-" + randomUUID().replaceAll("-", "");
  const { manifest, referenced } = hostProjection(host, body, generation);
  const next = Buffer.from(rewriteNativeJsonValues(projected, new Map([
    ['["ultra_state","metadataSha256"]', JSON.stringify(digest(body))],
    ['["ultra_state","pointer","generation"]', JSON.stringify(generation)],
    ['["ultra_state","pointer","manifestSha256"]', JSON.stringify(digest(manifest))]
  ])));
  const marker = wholeBrainCatalogCanonical({ format: "omni-ultra-state-generation", version: 1, generation,
    owner: pointer.owner, revision: pointer.revision });
  await options.checkDisk(next.length + Buffer.byteLength(manifest) + Buffer.byteLength(marker));
  await mkdir(engine, { mode: 0o700 });
  for (const name of names) {
    options.signal?.throwIfAborted();
    if (name.startsWith("ultra-state/host/") && name !== "ultra-state/host/OWNER.json") continue;
    if (name.endsWith("/manifest.json")) await mkdir(join(engine, dirname(name), "blobs"), { recursive: true });
    await copyUltraStateFile(source, name, join(engine, name), options);
  }
  const target = join(engine, "ultra-state", "host", generation);
  for (const hash of referenced) {
    options.signal?.throwIfAborted();
    const file = join(target, "blobs", hash + ".bin");
    if (hash === emptySha) await writeMutableFileIsolated(file, Buffer.alloc(0));
    else await copyUltraStateFile(source, "ultra-state/host/" + pointer.generation + "/blobs/" + hash + ".bin", file, options);
  }
  await writeMutableFileIsolated(join(target, "generation.json"), Buffer.from(marker));
  await writeMutableFileIsolated(join(target, "manifest.json"), Buffer.from(manifest));
  await writeMutableFileIsolated(join(engine, "brain.json"), next);
  await readWholeBrainCatalogMetadata(source.metadataSourcePath, options, expected);
  return next;
}

export async function projectUltraExportHistory(source: NativeUltraArchiveCapture, stagingDirectory: string, options: Options):
    Promise<{ capture: NativeUltraArchiveCapture; current: Buffer; origin: Buffer }> {
  if (source.declaration.version !== 1 || source.sources.some(file => !file.name.startsWith("native/")))
    throw new Error("Ultra cannot omit history from a sealed connected birth or execution proof.");
  await mkdir(stagingDirectory, { mode: 0o700 });
  const currentEngine = join(stagingDirectory, "current"), originEngine = join(stagingDirectory, "origin");
  const current = await projectScope(source.archives.current, currentEngine, options);
  const origin = await projectScope(source.archives.origin, originEngine, options);
  const capture = await collectNativeUltraArchive({
    current: { engine: currentEngine, metadata: JSON.parse(current.toString("utf8")) },
    origin: { engine: originEngine, metadata: JSON.parse(origin.toString("utf8")) }
  }, { ...options, pendingMediaData: undefined });
  return { capture, current, origin };
}
