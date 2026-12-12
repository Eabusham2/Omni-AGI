/** Same-ID archive envelope only. Semantic native and host
 * validation, installation ownership and permissions belong to the repository. */
import { createHash } from "node:crypto";
import { constants, type BigIntStats } from "node:fs";
import { lstat, mkdir, open, opendir, realpath, type FileHandle } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, resolve, sep } from "node:path";
import { isDeepStrictEqual } from "node:util";
import { BRAIN_SCHEMA_VERSION, type BrainLineage } from "../shared/types";
import { canonicalNativeJsonMember, omitNativeJsonObjectMember, rewriteNativeJsonValues } from "./nativeJsonValues";
import { assertSafeArchivePath, ensureDiskReserve, writeStreamingZip, type ExtractedZipArchive, type StreamingZipOperationOptions,
  type StreamingZipSource } from "./streamingZip";
import { assertOmniBundleFeatures, NATIVE_CONNECTED_MINI_GRAPH_REQUIRED_FEATURE, OMNI_BUNDLE_REQUIRED_FEATURES,
  OMNI_BUNDLE_VERSION } from "./wholeBrainCatalogArchive";
import { admitWholeBrainCatalogMemory, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { requirePortableMiniConnectedPause, selectedMiniConnectedCapsuleFiles,
  selectedMiniConnectedDiagnosticFiles } from "./miniConnectedHistoricalExecution";
import { MINI_CONNECTED_NAP_EVALUATION, MINI_CONNECTED_NAP_MANIFESTS, checkedMiniConnectedNapEvaluation,
  requireMiniConnectedNapManifestFiles } from "./miniConnectedNapEvaluation";

type Row = Record<string, unknown>;
type Scope = "current" | "origin";
type Receipt = { bytes: number; sha256: string };
type BrainIdentity = { id: string; name: string; lineage: BrainLineage };
type Member = { storageDirectory: string; documentPath: string };
const SCOPES = ["current", "origin"] as const;
const ROOT = "omni-mini-connected-engine", STABLE = "stable-1.0", QUANTIZATION = "native-mini-littlebit-f16";
const FEATURES = Object.freeze([...OMNI_BUNDLE_REQUIRED_FEATURES, NATIVE_CONNECTED_MINI_GRAPH_REQUIRED_FEATURE]);
const MANIFEST = "manifest.json", CHECKSUMS = "checksums.sha256", CARD = "model-card.md";
const CONVERSATION = "conversation/ledger.sqlite3", ACTIVITY = "activity/ledger.sqlite3", WORKSPACE = "learning-workspace";
const SNAPSHOTS = "snapshots";
const NAP = "mini-connected-nap";
const PRIVATE_NAP_PAYLOAD = /^(?:mini-connected-nap-(?:candidates|installations)|\.mini-connected-nap(?:-.+)?|\.nap-(?:root-last|role|install-journal)-.+)$/i;
const INSTALLED_TOOL_AUTHORITY = /^(?:\.host-policy|tool-permissions\.sqlite3|operational-tool-intents|\.mini-connected-inline-receipts)$/i;
const ORIGIN_CONVERSATION = `origin/${CONVERSATION}`, ORIGIN_ACTIVITY = `origin/${ACTIVITY}`;
const LEARNING_INDEX = `${WORKSPACE}/inventory.sqlite3`;
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/, SHA = /^[a-f0-9]{64}$/;
const WINDOW = 64 * 1024;
const DATA_ONLY = /\.(?:exe|dll|com|bat|cmd|ps1|msi|scr|js|jse|vbs|vbe|wsf|wsh|lnk|app|dylib|so|pyc)$/i;
const PORTABLE_PART = /[<>:"|?*\x00-\x1f\x7f]|[ .]$|^(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³]|conin\$|conout\$)(?:\.|$)/iu;
const MODEL_CARD = Buffer.from("# Connected Mini native archive\n\nCurrent-portable, same-identity LittleBit graph and immutable origin.\n\nThis bundle contains unsanitized saved state and history. Keep it private.\n");
const ORIGIN_MODEL_CARD = Buffer.from("# Connected Mini native origin archive\n\nOrigin-portable, same-identity immutable LittleBit birth. Later learning workspace is not included.\n\nThis bundle contains unsanitized original state and history. Keep it private.\n");
const PRIVATE_MODEL_CARD = Buffer.from("# Connected Mini private archive\n\nSame-identity current state and immutable LittleBit birth, with portable Recovery Points when present. Eligible current and Recovery Point pauses retain their exact saved turns without transferring live permission.\n\nThis bundle contains unsanitized saved state and history. Keep it private.\n");
const REFERENCED_MODEL_CARD = Buffer.from("# Connected Mini local-reference archive\n\nSame-identity current state and immutable LittleBit birth. Native tensor bytes require the original local content store.\n\nThis bundle contains unsanitized saved state and history. Keep it private.\n");
const BANK_PATH = /^mini-connected-banks\/[a-f0-9]{32}\.safetensors$/;
const OVERLAY_PATH = /^mini-connected-live\/([a-f0-9]{32})\/(0|[1-9][0-9]*)-(core|activity)\.safetensors$/;
const RETAINED_TENSOR_PATH = /^mini-connected-sources\/regions\/(?:0|[1-9][0-9]*)\/engine\/(?:origin\/)?state\/blobs\/([a-f0-9]{64})\.safetensors$/;
const outerPath = (scope: Scope) => scope === "current" ? "state/brain.json" : "origin/state/brain.json";
const storageName = (scope: Scope, id: string) => `connected-mini/${scope}/${id}`;
const engineName = (scope: Scope, id: string) => `${storageName(scope, id)}/engine`;
const rootName = (scope: Scope, id: string) => `${engineName(scope, id)}/brain.json`;
const sha = (raw: Uint8Array) => createHash("sha256").update(raw).digest("hex");
const checkedSha = (value: unknown): value is string => typeof value === "string" && SHA.test(value);
const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const row = (value: unknown): Row => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid Connected Mini .omni record.");
  return value as Row;
};
const keys = (value: Row, names: readonly string[]) => Object.keys(value).length === names.length && names.every(name => Object.hasOwn(value, name));
const nodeIdentity = (info: BigIntStats) => `${info.dev}:${info.ino}:${info.mode}`;
const identity = (info: BigIntStats) => `${nodeIdentity(info)}:${info.size}:${info.mtimeNs}:${info.ctimeNs}`;
const safeId = (value: unknown): value is string => typeof value === "string" && ID.test(value) && !PORTABLE_PART.test(value);

export interface MiniConnectedOmniBinding {
  version: 1;
  architectureSha256: string;
  currentRootSha256: string;
  originRootSha256: string;
}

export type MiniConnectedOmniMode = "current-portable" | "origin-portable" | "private-archive" | "referenced-local";
const isMode = (value: unknown): value is MiniConnectedOmniMode => value === "current-portable" || value === "origin-portable" ||
  value === "private-archive" || value === "referenced-local";
export interface MiniConnectedOmniRecoveryPoint { id: string; brainId: string }

export interface MiniConnectedOmniArchiveOptions extends StreamingZipOperationOptions, WholeBrainCatalogReadOptions {
  /** The repository has already projected and verified the staged native and host copies. */
  includeRawHistory?: boolean;
  storeReference?(sourcePath: string, receipt: Receipt): Promise<void>;
}

export interface MiniConnectedOmniValidationOptions extends WholeBrainCatalogReadOptions, Pick<StreamingZipOperationOptions, "checkDisk"> {
  resolveReference?(receipt: Receipt): Promise<string>;
}

export interface MiniConnectedOmniArchiveSource {
  brain: BrainIdentity;
  connectedMini: MiniConnectedOmniBinding;
  mode?: MiniConnectedOmniMode;
  current: Member;
  origin: Member;
  conversationLedgerPath: string;
  activityLedgerPath: string;
  originConversationLedgerPath?: string;
  originActivityLedgerPath?: string;
  learningWorkspaceDirectory?: string;
  recoveryPointsDirectory?: string;
}

export interface MiniConnectedOmniManifest {
  format: "omni-brain";
  formatVersion: 2;
  requiredFeatures: readonly string[];
  releaseFormat: typeof STABLE;
  architecture: "OmniCortex";
  architectureSchemaVersion: typeof BRAIN_SCHEMA_VERSION;
  exportedAt: string;
  brain: BrainIdentity;
  mode: MiniConnectedOmniMode;
  engineMaterialized: true;
  quantization: typeof QUANTIZATION;
  savedInstance: { version: 1; content: "unsanitized" };
  connectedMini: MiniConnectedOmniBinding;
  recoveryPoints?: MiniConnectedOmniRecoveryPoint[];
  references?: Record<string, string>;
  files: Record<string, Receipt>;
}

export interface MiniConnectedOmniPayload extends Omit<MiniConnectedOmniArchiveSource, "brain" | "connectedMini" | "mode"> {
  manifest: MiniConnectedOmniManifest;
  /** Derived from actual archived Root selections, including Recovery Points; not a wire or install flag. */
  hasRegisteredNapEvidence?: true;
  /** A paused Recovery Point can be installed only under its exact original owner. */
  hasPausedRecoveryPoints?: true;
}

function lineage(value: unknown): BrainLineage {
  const r = row(value), { rootId, generation, parentId, parentIds } = r;
  if (!safeId(rootId) || !count(generation) || !Object.keys(r).every(key => ["rootId", "generation", "parentId", "parentIds"].includes(key)) ||
      parentId !== undefined && !safeId(parentId) || parentIds !== undefined &&
      (!Array.isArray(parentIds) || !parentIds.every(safeId) || new Set(parentIds).size !== parentIds.length)) {
    throw new Error("Connected Mini .omni has an invalid lineage identity.");
  }
  return { rootId, generation, ...(safeId(parentId) ? { parentId } : {}), ...(Array.isArray(parentIds) ? { parentIds: [...parentIds] } : {}) };
}

function brainIdentity(value: unknown): BrainIdentity {
  const r = row(value);
  if (!keys(r, ["id", "name", "lineage"]) || !safeId(r.id) || typeof r.name !== "string" || !r.name.trim() ||
      r.name.length > 120 || r.name.includes("\0")) throw new Error("Connected Mini .omni needs its exact original brain identity.");
  return { id: r.id, name: r.name, lineage: lineage(r.lineage) };
}

function binding(value: unknown): MiniConnectedOmniBinding {
  const r = row(value);
  if (!keys(r, ["version", "architectureSha256", "currentRootSha256", "originRootSha256"]) || r.version !== 1 ||
      !checkedSha(r.architectureSha256) || !checkedSha(r.currentRootSha256) || !checkedSha(r.originRootSha256)) {
    throw new Error("Connected Mini .omni needs its exact current and immutable origin Root commitments.");
  }
  return { version: 1, architectureSha256: r.architectureSha256, currentRootSha256: r.currentRootSha256, originRootSha256: r.originRootSha256 };
}

function portablePath(name: string): void {
  assertSafeArchivePath(name);
  if (name.split("/").some(part => PORTABLE_PART.test(part) || Buffer.byteLength(part, "utf8") > 255) || DATA_ONLY.test(name) ||
      /\.(?:sqlite3?|db)-(?:wal|shm|journal)$/i.test(name)) throw new Error("Connected Mini .omni contains a nonportable or live database namespace entry.");
}

function pointPaths(point: MiniConnectedOmniRecoveryPoint) {
  const prefix = `${SNAPSHOTS}/${point.id}`;
  return { document: `${prefix}.json`, metadata: `${prefix}.meta.json`, conversation: `${prefix}/${CONVERSATION}`,
    activity: `${prefix}/${ACTIVITY}`, root: `${prefix}/mini-connected/${point.brainId}/engine/brain.json` };
}

function recoveryPointsValue(value: unknown, id: string, mode: MiniConnectedOmniMode): MiniConnectedOmniRecoveryPoint[] {
  if (value === undefined) return [];
  if (mode !== "private-archive" || !Array.isArray(value)) throw new Error("Connected Mini Recovery Points are allowed only in a private archive.");
  const seen = new Set<string>();
  return value.map(item => {
    const selected = row(item);
    if (!keys(selected, ["id", "brainId"]) || !safeId(selected.id) || selected.brainId !== id || seen.has(selected.id.toUpperCase())) {
      throw new Error("Connected Mini Recovery Point declaration repeats or changes its exact owner/identity.");
    }
    seen.add(selected.id.toUpperCase());
    return { id: selected.id, brainId: id };
  });
}

function recoveryPayload(name: string, id: string): boolean {
  const [, selection, ...parts] = name.split("/");
  if (!selection) return false;
  if (!parts.length) return selection.endsWith(".json") && safeId(selection.slice(0, -5)) ||
    selection.endsWith(".meta.json") && safeId(selection.slice(0, -10));
  if (!safeId(selection)) return false;
  const relative = parts.join("/");
  return relative === CONVERSATION || relative === ACTIVITY || relative === LEARNING_INDEX ||
    /^learning-workspace\/blobs\/[a-f0-9]{64}\.data$/.test(relative) || relative.startsWith(`mini-connected/${id}/engine/`);
}

function portableNativeMember(relative: string): void {
  const parts = relative.split("/");
  if (parts.some(part => PRIVATE_NAP_PAYLOAD.test(part)) || INSTALLED_TOOL_AUTHORITY.test(parts[0] ?? "")) {
    throw new Error("Connected Mini .omni cannot carry a private Nap candidate, installation or local tool authority.");
  }
}

function payloadName(name: string, id: string, mode: MiniConnectedOmniMode): void {
  portablePath(name);
  if (name.startsWith(`${SNAPSHOTS}/`)) {
    if (mode !== "private-archive" || !recoveryPayload(name, id)) throw new Error(`Unexpected Connected Mini Recovery Point namespace: ${name}.`);
    const native = `${SNAPSHOTS}/${name.split("/")[1]}/mini-connected/${id}/engine/`;
    if (name.startsWith(native)) portableNativeMember(name.slice(native.length));
    return;
  }
  for (const scope of SCOPES) {
    const native = `${engineName(scope, id)}/`;
    if (name.startsWith(native)) { portableNativeMember(name.slice(native.length)); return; }
  }
  if (![CARD, CONVERSATION, ACTIVITY, ORIGIN_CONVERSATION, ORIGIN_ACTIVITY, LEARNING_INDEX, ...SCOPES.map(outerPath)].includes(name) &&
      !/^learning-workspace\/blobs\/[a-f0-9]{64}\.data$/.test(name)) {
    throw new Error(`Connected Mini .omni contains an unexpected namespace: ${name}.`);
  }
}

function checkInventory(names: readonly string[], id: string, mode: MiniConnectedOmniMode, recoveryPoints: readonly MiniConnectedOmniRecoveryPoint[]): void {
  const aliases = new Map<string, string>(), files = new Set(names);
  if (files.size !== names.length) throw new Error("Connected Mini .omni inventory contains a duplicate path.");
  const declared = new Set(recoveryPoints.map(point => point.id)), headers = new Set<string>();
  for (const point of recoveryPoints) {
    const expected = pointPaths(point);
    for (const header of [expected.document, expected.metadata]) {
      if (headers.has(header)) throw new Error("Connected Mini Recovery Point documents collide.");
      headers.add(header);
    }
    for (const name of Object.values(expected)) if (!files.has(name)) throw new Error(`Connected Mini Recovery Point inventory is missing ${name}.`);
  }
  for (const name of files) {
    payloadName(name, id, mode);
    if (name.startsWith(`${SNAPSHOTS}/`)) {
      const [, point, role] = name.split("/");
      if (role ? !declared.has(point!) : !headers.has(name)) throw new Error(`Undeclared Connected Mini Recovery Point payload: ${name}.`);
      if (role === WORKSPACE && !files.has(`${SNAPSHOTS}/${point}/${LEARNING_INDEX}`))
        throw new Error("Connected Mini Recovery Point learning workspace is missing its inventory.");
    }
    let prefix = "";
    for (const part of name.split("/")) {
      prefix = prefix ? `${prefix}/${part}` : part;
      const key = prefix.normalize("NFC").toUpperCase(), existing = aliases.get(key);
      if (existing !== undefined && existing !== prefix || prefix !== name && files.has(prefix))
        throw new Error("Connected Mini .omni inventory has a colliding namespace.");
      aliases.set(key, prefix);
    }
  }
  for (const required of [CARD, CONVERSATION, ACTIVITY, ...SCOPES.flatMap(scope => [outerPath(scope), rootName(scope, id)])]) {
    if (!files.has(required)) throw new Error(`Connected Mini .omni is missing ${required}.`);
  }
  const originalConversation = files.has(ORIGIN_CONVERSATION), originalActivity = files.has(ORIGIN_ACTIVITY);
  if (originalConversation !== originalActivity) throw new Error("Connected Mini .omni needs both files in the original host ledger pair.");
  if (mode === "origin-portable" && !originalConversation) throw new Error("Connected Mini origin-portable .omni is missing its original host ledger pair.");
  const hasLearning = names.some(name => name.startsWith(`${WORKSPACE}/`));
  if (mode === "origin-portable" && hasLearning) throw new Error("Connected Mini origin-only .omni cannot carry a later learning workspace.");
  if (hasLearning && !files.has(LEARNING_INDEX)) {
    throw new Error("Connected Mini .omni learning workspace is missing its inventory.");
  }
}

function checkBirthReceipts(manifest: MiniConnectedOmniManifest): void {
  if (manifest.mode !== "origin-portable") return;
  const { files, connectedMini, brain: { id } } = manifest;
  const same = (left: string, right: string) => {
    const a = files[left], b = files[right];
    return a !== undefined && b !== undefined && a.bytes === b.bytes && a.sha256 === b.sha256;
  };
  if (connectedMini.currentRootSha256 !== connectedMini.originRootSha256) throw new Error("Connected Mini origin-only .omni must bind both native Roots to the identical birth.");
  if (!same(outerPath("current"), outerPath("origin"))) throw new Error("Connected Mini origin-only .omni must retain the identical raw birth document.");
  if (!same(CONVERSATION, ORIGIN_CONVERSATION) || !same(ACTIVITY, ORIGIN_ACTIVITY))
    throw new Error("Connected Mini origin-only .omni top-level ledgers must equal its original host ledger pair.");
  const current = `${storageName("current", id)}/engine/`, origin = `${storageName("origin", id)}/engine/`;
  for (const name of Object.keys(files)) {
    if (name.startsWith(current) && !same(name, origin + name.slice(current.length)) ||
        name.startsWith(origin) && !same(name, current + name.slice(origin.length))) {
      throw new Error("Connected Mini origin-only .omni must bind identical native file inventories to the birth.");
    }
  }
}

interface Witness { path: string; info: BigIntStats; }
class ArchiveFiles {
  private readonly seen = new Map<string, Witness>();
  private window?: Buffer;
  private census = WINDOW;
  constructor(readonly options: WholeBrainCatalogReadOptions) {}

  async watch(path: string, directory = false, allowCreatedChildren = false): Promise<Witness> {
    this.options.signal?.throwIfAborted();
    const absolute = resolve(path), info = await lstat(absolute, { bigint: true });
    if (info.isSymbolicLink() || (directory ? !info.isDirectory() : !info.isFile()) ||
        info.size > BigInt(Number.MAX_SAFE_INTEGER) || await realpath(absolute) !== absolute) {
      throw new Error("Connected Mini .omni requires regular unlinked staged files and directories.");
    }
    const existing = this.seen.get(absolute);
    if (existing) {
      if (identity(existing.info) !== identity(info)) {
        // Only the private reference materializer may add children. Its
        // final census still demands the exact known set of file identities.
        if (!directory || !allowCreatedChildren || nodeIdentity(existing.info) !== nodeIdentity(info))
          throw new Error("Connected Mini .omni source changed after selection.");
        existing.info = info;
      }
      return existing;
    }
    this.census += 1024 + 8 * Buffer.byteLength(absolute);
    await admitWholeBrainCatalogMemory(this.options, this.census, "Connected Mini .omni file inventory");
    const witness = { path: absolute, info };
    this.seen.set(absolute, witness); return witness;
  }

  async current(selected?: Witness): Promise<void> {
    for (const original of selected ? [selected] : this.seen.values()) {
      this.options.signal?.throwIfAborted();
      if (identity(await lstat(original.path, { bigint: true })) !== identity(original.info) || await realpath(original.path) !== original.path)
        throw new Error("Connected Mini .omni source changed after its exact inventory was checked.");
    }
  }

  async walk(directory: string, put: (relative: string, file: Witness) => Promise<void>, prefix = "", allowCreatedChildren = false): Promise<void> {
    const owner = await this.watch(directory, true, allowCreatedChildren);
    for await (const entry of await opendir(owner.path)) {
      this.options.signal?.throwIfAborted();
      const relative = prefix ? `${prefix}/${entry.name}` : entry.name;
      portablePath(relative);
      const path = join(owner.path, entry.name);
      if (entry.isDirectory()) await this.walk(path, put, relative, allowCreatedChildren);
      else await put(relative, await this.watch(path));
    }
    await this.current(owner);
  }

  private async opened<T>(selected: Witness, read: (file: FileHandle, bytes: number) => Promise<T>): Promise<T> {
    this.options.signal?.throwIfAborted();
    await this.current(selected);
    const file = await open(selected.path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    try {
      if (identity(await file.stat({ bigint: true })) !== identity(selected.info)) throw new Error("Connected Mini .omni source changed before read.");
      const result = await read(file, Number(selected.info.size));
      if (identity(await file.stat({ bigint: true })) !== identity(selected.info)) throw new Error("Connected Mini .omni source changed during read.");
      await this.current(selected); return result;
    } finally { await file.close(); }
  }

  private async fill(file: FileHandle, view: Buffer, start: number): Promise<void> {
    for (let offset = 0; offset < view.length;) {
      this.options.signal?.throwIfAborted();
      const { bytesRead } = await file.read(view, offset, Math.min(WINDOW, view.length - offset), start + offset);
      if (bytesRead === 0) throw new Error("Connected Mini .omni source changed extent during read.");
      offset += bytesRead;
    }
  }

  private async buffer(): Promise<Buffer> {
    if (!this.window) {
      await admitWholeBrainCatalogMemory(this.options, this.census + WINDOW, "Connected Mini .omni checksum window");
      this.window = Buffer.alloc(WINDOW);
    }
    return this.window;
  }

  async digest(selected: Witness): Promise<Receipt> {
    const window = await this.buffer();
    return this.opened(selected, async (file, bytes) => {
      const sums = createHash("sha256");
      for (let offset = 0; offset < bytes;) {
        const view = window.subarray(0, Math.min(window.length, bytes - offset));
        await this.fill(file, view, offset); sums.update(view); offset += view.length;
      }
      return { bytes, sha256: sums.digest("hex") };
    });
  }

  async copyReference(selected: Witness, destination: string, receipt: Receipt, written: (bytes: number) => Promise<void>): Promise<Witness> {
    if (selected.info.size !== BigInt(receipt.bytes)) throw new Error("Connected Mini local reference has the wrong extent.");
    const window = await this.buffer();
    const copied = await this.opened(selected, async (source, bytes) => {
      const output = await open(destination, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600);
      try {
        const sums = createHash("sha256");
        for (let offset = 0; offset < bytes;) {
          const view = window.subarray(0, Math.min(window.length, bytes - offset));
          await this.fill(source, view, offset); sums.update(view);
          for (let at = 0; at < view.length;) {
            this.options.signal?.throwIfAborted();
            const { bytesWritten } = await output.write(view, at, view.length - at, offset + at);
            if (!bytesWritten) throw new Error("Connected Mini local reference destination did not accept its payload.");
            at += bytesWritten;
          }
          offset += view.length; await written(view.length);
        }
        if (sums.digest("hex") !== receipt.sha256) throw new Error("Connected Mini local reference checksum differs from its receipt.");
        return await output.stat({ bigint: true });
      } finally { await output.close(); }
    });
    const target = await this.watch(destination), observed = await this.digest(target);
    if (identity(target.info) !== identity(copied) || observed.bytes !== receipt.bytes || observed.sha256 !== receipt.sha256)
      throw new Error("Connected Mini materialized local reference differs from its exact receipt.");
    return target;
  }

  async text(selected: Witness): Promise<{ raw: Buffer; text: string }> {
    return this.opened(selected, async (file, bytes) => {
      await admitWholeBrainCatalogMemory(this.options, this.census + 16 * bytes + WINDOW, "Connected Mini .omni metadata decoding");
      const raw = Buffer.alloc(bytes);
      await this.fill(file, raw, 0);
      return { raw, text: new TextDecoder("utf-8", { fatal: true }).decode(raw) };
    });
  }
}

function json(text: string): Row {
  rewriteNativeJsonValues(text, new Map()); // Duplicate keys are not a second manifest or file receipt.
  return row(JSON.parse(text));
}

function manifestValue(text: string): MiniConnectedOmniManifest {
  const r = json(text), hasRecoveryPoints = Object.hasOwn(r, "recoveryPoints"), hasReferences = Object.hasOwn(r, "references");
  if (assertOmniBundleFeatures(r) !== 2 || !keys(r, ["format", "formatVersion", "requiredFeatures", "releaseFormat", "architecture",
    "architectureSchemaVersion", "exportedAt", "brain", "mode", "engineMaterialized", "quantization", "savedInstance", "connectedMini", "files",
    ...(hasRecoveryPoints ? ["recoveryPoints"] : []), ...(hasReferences ? ["references"] : [])]) ||
      !Array.isArray(r.requiredFeatures) || r.requiredFeatures.length !== FEATURES.length || !FEATURES.every(feature => (r.requiredFeatures as string[]).includes(feature)) ||
      r.releaseFormat !== STABLE || r.architecture !== "OmniCortex" || r.architectureSchemaVersion !== BRAIN_SCHEMA_VERSION ||
      typeof r.exportedAt !== "string" || !Number.isFinite(Date.parse(r.exportedAt)) ||
      !isMode(r.mode) ||
      r.engineMaterialized !== true || r.quantization !== QUANTIZATION) throw new Error("Invalid connected Mini portable format2 .omni manifest.");
  const saved = row(r.savedInstance);
  if (!keys(saved, ["version", "content"]) || saved.version !== 1 || saved.content !== "unsanitized")
    throw new Error("Connected Mini .omni requires the exact unsanitized saved-instance envelope.");
  const brain = brainIdentity(r.brain), connectedMini = binding(r.connectedMini), files = row(r.files);
  const recoveryPoints = recoveryPointsValue(r.recoveryPoints, brain.id, r.mode);
  checkInventory(Object.keys(files), brain.id, r.mode, recoveryPoints);
  for (const entry of Object.values(files)) {
    const spec = row(entry);
    if (!keys(spec, ["sha256", "bytes"]) || !checkedSha(spec.sha256) || !count(spec.bytes)) throw new Error("Connected Mini .omni has an invalid file receipt.");
  }
  if (hasReferences !== (r.mode === "referenced-local")) throw new Error("Connected Mini .omni has the wrong local reference profile.");
  if (hasReferences) {
    const references = Object.entries(row(r.references));
    if (!references.length || references.some(([name, value]) => !Object.hasOwn(files, name) || !checkedSha(value) ||
        value !== (files[name] as Receipt).sha256)) throw new Error("Connected Mini local references differ from their logical file receipts.");
  }
  const manifest = { ...(r as unknown as MiniConnectedOmniManifest), brain, connectedMini, ...(hasRecoveryPoints ? { recoveryPoints } : {}) };
  checkBirthReceipts(manifest);
  return manifest;
}

function collectNativeReferences(root: Row, prefix: string, manifest: MiniConnectedOmniManifest, selected: Set<string>): void {
  const add = (receipt: Row, relative: string) => {
    const path = prefix + relative, specification = manifest.files[path];
    if (!specification || !checkedSha(receipt.sha256) || !count(receipt.bytes) || !receipt.bytes ||
        specification.sha256 !== receipt.sha256 || specification.bytes !== receipt.bytes || selected.has(path))
      throw new Error("Connected Mini local reference differs from its selected native tensor receipt.");
    selected.add(path);
  };
  const bank = row(root.selectedLinkBank);
  if (typeof bank.path !== "string" || !BANK_PATH.test(bank.path) || bank.format !== "omni-mini-connected-link-bank-1" ||
      bank.descriptorSha256 !== manifest.connectedMini.architectureSha256) throw new Error("Connected Mini local references need the exact selected link bank.");
  add(bank, bank.path);
  const overlays = root.selectedRegions === undefined ? [] : root.selectedRegions;
  if (!Array.isArray(overlays)) throw new Error("Connected Mini local references need the exact selected regional overlays.");
  let cohort: string | undefined;
  for (const [index, entry] of overlays.entries()) {
    const region = row(entry);
    if (region.index !== index || !checkedSha(region.parentRootSha256)) throw new Error("Connected Mini local reference changed its selected region.");
    for (const kind of ["core", "activity"] as const) {
      const role = row(region[kind]), match = typeof role.path === "string" ? OVERLAY_PATH.exec(role.path) : null;
      if (!match || match[2] !== String(index) || match[3] !== kind || cohort !== undefined && match[1] !== cohort)
        throw new Error("Connected Mini local references need one exact selected overlay cohort.");
      cohort = match[1]; add(role, match[0]!);
    }
  }
  for (const name of Object.keys(manifest.files)) {
    if (!name.startsWith(prefix)) continue;
    const retained = RETAINED_TENSOR_PATH.exec(name.slice(prefix.length));
    if (!retained) continue;
    const receipt = manifest.files[name]!;
    if (retained[1] !== receipt.sha256 || !receipt.bytes) throw new Error("Connected Mini retained local reference differs from its native content address.");
    selected.add(name);
  }
}

async function checkArchivedMiniPause(files: ArchiveFiles, entries: Map<string, Witness>, archive: MiniConnectedOmniManifest,
  engine: string, root: Row, rootText: string, actual: Set<string> | undefined, allowPause: boolean): Promise<boolean> {
  if (!Object.hasOwn(root, "connectedExecution")) {
    if (actual?.size) throw new Error("Connected Mini .omni contains an unselected execution capsule.");
    return false;
  }
  const owner = archive.brain.id;
  const pointer = row(root.connectedExecution), { checkpointId, manifestSha256, bytes } = pointer;
  if (!allowPause || !actual ||
      !keys(pointer, ["format", "version", "checkpointId", "turnId", "sourceRootSha256", "manifestSha256", "bytes"]) ||
      pointer.format !== "omni-mini-connected-execution-selection" || pointer.version !== 1 ||
      typeof checkpointId !== "string" || !/^[a-f0-9]{32}$/.test(checkpointId) || !safeId(pointer.turnId) ||
      !checkedSha(manifestSha256) || !checkedSha(pointer.sourceRootSha256) || !count(bytes) || !bytes ||
      !Array.isArray(root.selectedRegions) || root.selectedRegions.length < 2)
    throw new Error("An archived Connected Mini pause requires its exact same-owner native capsule.");
  const baseRoot = canonicalNativeJsonMember(`{"root":${omitNativeJsonObjectMember(rootText, "connectedExecution")}}`, "root");
  if (sha(Buffer.from(baseRoot)) !== pointer.sourceRootSha256) throw new Error("Connected Mini .omni changed its paused native source Root.");
  const path = `${engine}/.execution/${checkpointId}/`, take = (relative: string, receipt: Receipt) => {
    const name = path + relative, saved = archive.files[name];
    if (!actual.delete(name) || !saved || saved.bytes !== receipt.bytes || saved.sha256 !== receipt.sha256 || !entries.has(name))
      throw new Error("Connected Mini .omni changed a selected execution file receipt.");
    return entries.get(name)!;
  };
  const selected = await files.text(take(`m-${manifestSha256}.json`, { bytes, sha256: manifestSha256 }));
  const saved = json(selected.text), cursor = row(saved.frontier), binding = row(saved.binding), worker = row(saved.worker), presentation = row(saved.presentation);
  if (sha(selected.raw) !== manifestSha256 || cursor.turnId !== pointer.turnId ||
      binding.connectedMiniSourceSha256 !== pointer.sourceRootSha256 || !Array.isArray(presentation.actions) ||
      !isDeepStrictEqual(presentation.actions, worker.actions) || presentation.publishedText !== worker.publishedText)
    throw new Error("Connected Mini .omni changed its selected execution identity.");
  const capsule = selectedMiniConnectedCapsuleFiles(selected.text, owner, checkpointId, root.selectedRegions.length);
  requirePortableMiniConnectedPause(saved);
  for (const [name, receipt] of capsule.files) take(name, receipt);
  const diagnosticRole = archive.files[`${path}diagnostic/manifest.json`];
  if (!diagnosticRole || diagnosticRole.sha256 !== capsule.diagnosticSha)
    throw new Error("Connected Mini .omni lost its selected diagnostic manifest.");
  const diagnostic = await files.text(take("diagnostic/manifest.json", diagnosticRole));
  if (sha(diagnostic.raw) !== capsule.diagnosticSha) throw new Error("Connected Mini .omni changed its diagnostic manifest.");
  let diagnosticBytes = BigInt(diagnostic.raw.length);
  for (const [name, receipt] of selectedMiniConnectedDiagnosticFiles(diagnostic.text, capsule.bindingId, capsule.diagnosticOwners)) {
    take(`diagnostic/${name}`, receipt);
    diagnosticBytes += BigInt(receipt.bytes);
  }
  if (diagnosticBytes !== BigInt(capsule.diagnosticBytes) || actual.size)
    throw new Error("Connected Mini .omni contains an extra or incomplete execution capsule.");
  return true;
}

async function checkArchivedMiniNap(files: ArchiveFiles, entries: Map<string, Witness>, archive: MiniConnectedOmniManifest,
  engine: string, root: Row, actual: ReadonlySet<string> | undefined, allowRegistration: boolean): Promise<boolean> {
  if (!Object.hasOwn(root, MINI_CONNECTED_NAP_EVALUATION)) {
    if (actual?.size) throw new Error("Connected Mini .omni contains an unselected Nap evaluation cohort.");
    return false;
  }
  if (!allowRegistration || !Object.hasOwn(root, "applicationState"))
    throw new Error("Connected Mini .omni birth cannot carry later Nap evidence, and current evidence needs its selected application state.");
  const selection = checkedMiniConnectedNapEvaluation(root[MINI_CONNECTED_NAP_EVALUATION], archive.brain.id, archive.connectedMini.architectureSha256);
  if (!actual || actual.size !== selection.files.length) throw new Error("Connected Mini .omni has an extra or incomplete registered Nap file set.");
  const manifests: unknown[] = [];
  for (const receipt of selection.files) {
    files.options.signal?.throwIfAborted();
    const name = `${engine}/${selection.directory}/${receipt.path}`, archived = archive.files[name], member = entries.get(name);
    if (!actual.has(name) || !member || member.info.nlink !== 1n || !archived || archived.bytes !== receipt.bytes || archived.sha256 !== receipt.sha256 ||
        Object.hasOwn(archive.references ?? {}, name)) {
      throw new Error("Connected Mini .omni changed or did not embed a selected Nap evaluation file.");
    }
    const index = MINI_CONNECTED_NAP_MANIFESTS.findIndex(path => path === receipt.path);
    if (index >= 0) {
      const selected = await files.text(member);
      if (selected.raw.length !== receipt.bytes || sha(selected.raw) !== receipt.sha256)
        throw new Error("Connected Mini .omni changed a selected Nap evaluation manifest.");
      manifests[index] = json(selected.text);
    }
  }
  requireMiniConnectedNapManifestFiles(selection, manifests[0], manifests[1]);
  return true;
}

function checkedRoot(manifest: MiniConnectedOmniManifest, scope: Scope, selected: { raw: Buffer; text: string }): Row {
  const digest = scope === "current" ? manifest.connectedMini.currentRootSha256 : manifest.connectedMini.originRootSha256;
  if (sha(selected.raw) !== digest) throw new Error(`Connected Mini .omni ${scope} Root checksum differs from its commitment.`);
  const root = json(selected.text);
  if (root.format !== ROOT || root.formatVersion !== 1 || root.brain_id !== manifest.brain.id ||
      root.architectureSha256 !== manifest.connectedMini.architectureSha256) {
    throw new Error(`Connected Mini .omni ${scope} Root has another original identity or architecture.`);
  }
  return root;
}

function checkOuter(manifest: MiniConnectedOmniManifest, scope: Scope, doc: Row): void {
  if (doc.id !== manifest.brain.id || doc.releaseFormat !== STABLE || doc.schemaVersion !== BRAIN_SCHEMA_VERSION ||
      scope === "current" && (doc.name !== manifest.brain.name || JSON.stringify(lineage(doc.lineage)) !== JSON.stringify(manifest.brain.lineage))) {
    throw new Error(`Connected Mini .omni ${scope} outer document has another original identity.`);
  }
}

async function checkHeaders(files: ArchiveFiles, entries: Map<string, Witness>, manifest: MiniConnectedOmniManifest) {
  const selectedReferences = new Set<string>();
  let hasRegisteredNapEvidence = false, hasPausedRecoveryPoints = false;
  const pointEngines = (manifest.recoveryPoints ?? []).map(point => `${SNAPSHOTS}/${point.id}/mini-connected/${point.brainId}/engine`);
  const engines = new Set([...SCOPES.map(scope => engineName(scope, manifest.brain.id)), ...pointEngines]);
  const evidenceByEngine = new Map<string, Set<string>>(), executionByEngine = new Map<string, Set<string>>();
  for (const name of Object.keys(manifest.files)) {
    files.options.signal?.throwIfAborted();
    const parts = name.split("/", 6), at = parts[0] === SNAPSHOTS ? 5 : 4;
    const member = parts[at]?.toLowerCase(), inventory = member === NAP ? evidenceByEngine : member === ".execution" ? executionByEngine : undefined;
    if (!inventory) continue;
    const engine = parts.slice(0, at).join("/");
    if (!engines.has(engine)) continue;
    const selected = inventory.get(engine) ?? new Set<string>();
    selected.add(name); inventory.set(engine, selected);
  }
  for (const scope of SCOPES) {
    const selected = await files.text(entries.get(rootName(scope, manifest.brain.id))!);
    const root = checkedRoot(manifest, scope, selected);
    const engine = engineName(scope, manifest.brain.id);
    await checkArchivedMiniPause(files, entries, manifest, engine, root, selected.text, executionByEngine.get(engine),
      scope === "current" && (manifest.mode === "private-archive" || manifest.mode === "current-portable"));
    if (await checkArchivedMiniNap(files, entries, manifest, engine, root, evidenceByEngine.get(engine),
      scope === "current" && manifest.mode !== "origin-portable")) hasRegisteredNapEvidence = true;
    if (manifest.mode === "referenced-local") collectNativeReferences(root, `${engine}/`, manifest, selectedReferences);
    checkOuter(manifest, scope, json((await files.text(entries.get(outerPath(scope))!)).text));
  }
  for (const [index, point] of (manifest.recoveryPoints ?? []).entries()) {
    const names = pointPaths(point), selected = await files.text(entries.get(names.root)!), root = json(selected.text);
    if (root.format !== ROOT || root.formatVersion !== 1 || root.brain_id !== point.brainId ||
        root.architectureSha256 !== manifest.connectedMini.architectureSha256) {
      throw new Error("Connected Mini Recovery Point Root has another owner or architecture.");
    }
    const engine = pointEngines[index]!;
    if (await checkArchivedMiniPause(files, entries, manifest, engine, root, selected.text, executionByEngine.get(engine), true)) hasPausedRecoveryPoints = true;
    if (await checkArchivedMiniNap(files, entries, manifest, engine, root, evidenceByEngine.get(engine), true)) hasRegisteredNapEvidence = true;
    const document = json((await files.text(entries.get(names.document)!)).text), native = row(row(document.config).nativeArchitecture);
    if (document.id !== point.brainId || document.releaseFormat !== STABLE || document.schemaVersion !== BRAIN_SCHEMA_VERSION ||
        native.formatVersion !== 9 || native.sha256 !== manifest.connectedMini.architectureSha256) {
      throw new Error("Connected Mini Recovery Point outer document has another owner or architecture.");
    }
    const meta = json((await files.text(entries.get(names.metadata)!)).text), checkpoint = row(meta.connectedMini), components = meta.checkpointComponentSha256;
    if (meta.id !== point.id || meta.brainId !== point.brainId || meta.checksum !== manifest.files[names.document]!.sha256 ||
        !keys(checkpoint, ["version", "metadataSha256", "architectureSha256"]) || checkpoint.version !== 1 ||
        checkpoint.metadataSha256 !== manifest.files[names.root]!.sha256 || checkpoint.architectureSha256 !== manifest.connectedMini.architectureSha256 ||
        !Array.isArray(components) || components.length < 3 || !components.every(checkedSha) || components[0] !== checkpoint.metadataSha256 ||
        meta.engineChecksum !== sha(Buffer.from(components.join(":")))) {
      throw new Error("Connected Mini Recovery Point metadata identity or checkpoint checksums differ.");
    }
  }
  return { references: selectedReferences, hasRegisteredNapEvidence, hasPausedRecoveryPoints };
}

const checksumBytes = (records: Record<string, Receipt>): Buffer => Buffer.from(
  Object.entries(records).map(([name, value]) => `${value.sha256}  ${name}`).sort().join("\n") + "\n");

function checkedLearningBlob(name: string, receipt: Receipt): void {
  if (name.startsWith(`${WORKSPACE}/blobs/`) && basename(name) !== `${receipt.sha256}.data`)
    throw new Error("Connected Mini .omni learning blob differs from its content address.");
  if (/^snapshots\/[^/]+\/learning-workspace\/blobs\//.test(name) && basename(name) !== `${receipt.sha256}.data`)
    throw new Error("Connected Mini Recovery Point learning workspace blob differs from its content address.");
}

export async function writeMiniConnectedOmniArchive(destination: string, source: MiniConnectedOmniArchiveSource,
  options: MiniConnectedOmniArchiveOptions = {}): Promise<void> {
  const files = new ArchiveFiles(options), entries = new Map<string, Witness>(), brain = brainIdentity(source.brain);
  const connectedMini = binding(source.connectedMini), roots = new Set<string>();
  const mode = source.mode === undefined ? "current-portable" : source.mode;
  if (!isMode(mode)) throw new Error("Connected Mini .omni needs a supported portable profile.");
  if (mode === "referenced-local" && !options.storeReference) throw new Error("Connected Mini referenced-local export needs its local blob store.");
  const { originConversationLedgerPath, originActivityLedgerPath } = source;
  if ((originConversationLedgerPath === undefined) !== (originActivityLedgerPath === undefined) ||
      mode === "origin-portable" && originConversationLedgerPath === undefined) {
    throw new Error("Connected Mini .omni needs both files in the original host ledger pair.");
  }
  if (mode === "origin-portable" && source.learningWorkspaceDirectory !== undefined)
    throw new Error("Connected Mini origin-only .omni cannot carry a later learning workspace.");
  if (mode !== "private-archive" && source.recoveryPointsDirectory !== undefined) throw new Error("Connected Mini Recovery Points require a private archive.");
  if (options.includeRawHistory === false && (source.recoveryPointsDirectory || source.learningWorkspaceDirectory))
    throw new Error("A history-free Connected Mini export cannot include a private workspace or Recovery Points.");
  const modelCard = options.includeRawHistory === false ? Buffer.from(
    "# Connected Mini native archive\n\nRaw chat logs, completed-action arguments and outputs, paused turns and Recovery Points were omitted. " +
    (mode === "referenced-local" ? "Native tensor bytes require the original local content store. " : "") +
    "Learned state and source metadata may still contain private information. Keep it private.\n") :
    mode === "origin-portable" ? ORIGIN_MODEL_CARD : mode === "private-archive" ? PRIVATE_MODEL_CARD :
    mode === "referenced-local" ? REFERENCED_MODEL_CARD : MODEL_CARD;
  const add = async (name: string, file: Witness) => {
    payloadName(name, brain.id, mode);
    if (entries.has(name)) throw new Error("Connected Mini .omni source contains a duplicate payload path.");
    entries.set(name, file);
  };
  for (const scope of SCOPES) {
    const storage = await files.watch(source[scope].storageDirectory, true);
    if (basename(storage.path) !== brain.id || [...roots].some(prior => storage.path === prior ? mode !== "origin-portable" :
      storage.path.startsWith(prior + sep) || prior.startsWith(storage.path + sep))) {
      throw new Error("Connected Mini .omni needs independently staged same-ID native owners or the one exact origin-only birth.");
    }
    roots.add(storage.path);
    await files.walk(join(storage.path, "engine"), (relative, file) => add(`${storageName(scope, brain.id)}/engine/${relative}`, file));
    await add(outerPath(scope), await files.watch(source[scope].documentPath));
  }
  await add(CONVERSATION, await files.watch(source.conversationLedgerPath));
  await add(ACTIVITY, await files.watch(source.activityLedgerPath));
  if (originConversationLedgerPath !== undefined && originActivityLedgerPath !== undefined) {
    await add(ORIGIN_CONVERSATION, await files.watch(originConversationLedgerPath));
    await add(ORIGIN_ACTIVITY, await files.watch(originActivityLedgerPath));
  }
  if (source.learningWorkspaceDirectory !== undefined) {
    const learning = await files.watch(source.learningWorkspaceDirectory, true);
    roots.add(learning.path);
    await files.walk(learning.path, (relative, file) => add(`${WORKSPACE}/${relative}`, file));
    if (!entries.has(LEARNING_INDEX)) throw new Error("Connected Mini .omni learning workspace is missing its inventory.");
  }
  const recoveryIds = new Set<string>();
  if (source.recoveryPointsDirectory !== undefined) {
    const snapshots = await files.watch(source.recoveryPointsDirectory, true);
    roots.add(snapshots.path);
    await files.walk(snapshots.path, async (relative, file) => {
      const boundary = relative.indexOf("/");
      if (boundary !== -1) recoveryIds.add(relative.slice(0, boundary));
      await add(`${SNAPSHOTS}/${relative}`, file);
    });
  }
  const recoveryPoints = recoveryPointsValue(recoveryIds.size ? [...recoveryIds].sort().map(id => ({ id, brainId: brain.id })) : undefined, brain.id, mode);
  const resolvedDestination = join(await realpath(dirname(resolve(destination))), basename(destination));
  if ([...entries.values()].some(file => file.path === resolvedDestination) ||
      [...roots].some(owner => resolvedDestination === owner || resolvedDestination.startsWith(owner + sep))) {
    throw new Error("Connected Mini .omni destination must be outside its original staged payload.");
  }
  checkInventory([CARD, ...entries.keys()], brain.id, mode, recoveryPoints);
  const receipts: Record<string, Receipt> = Object.create(null);
  const observedFiles = new Map<Witness, Receipt>();
  for (const [name, file] of entries) {
    let observed = observedFiles.get(file);
    if (!observed) { observed = await files.digest(file); observedFiles.set(file, observed); }
    checkedLearningBlob(name, observed); receipts[name] = observed;
  }
  receipts[CARD] = { bytes: modelCard.length, sha256: sha(modelCard) };
  const manifest: MiniConnectedOmniManifest = { format: "omni-brain", formatVersion: OMNI_BUNDLE_VERSION, requiredFeatures: FEATURES,
    releaseFormat: STABLE, architecture: "OmniCortex", architectureSchemaVersion: BRAIN_SCHEMA_VERSION, exportedAt: new Date().toISOString(),
    brain, mode, engineMaterialized: true, quantization: QUANTIZATION, savedInstance: { version: 1, content: "unsanitized" },
    connectedMini, ...(recoveryPoints.length ? { recoveryPoints } : {}), files: receipts };
  checkBirthReceipts(manifest);
  const { references } = await checkHeaders(files, entries, manifest);
  if (mode === "referenced-local") {
    manifest.references = Object.fromEntries([...references].sort().map(name => [name, receipts[name]!.sha256]));
    for (const name of Object.keys(manifest.references)) {
      const source = entries.get(name)!;
      await files.current(source);
      await options.storeReference!(source.path, Object.freeze({ ...receipts[name]! }));
      await files.current(source);
    }
  }
  const header = Buffer.from(JSON.stringify(manifest));
  const checksums = checksumBytes({ ...receipts, [MANIFEST]: { bytes: header.length, sha256: sha(header) } });
  const sources: StreamingZipSource[] = [{ name: MANIFEST, contents: header }, { name: CHECKSUMS, contents: checksums }, { name: CARD, contents: modelCard },
    ...[...entries].filter(([name]) => !references.has(name)).map(([name, witness]) => ({ name, sourcePath: witness.path }))];
  sources.sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
  await files.current();
  await writeStreamingZip(resolvedDestination, sources, { signal: options.signal, checkDisk: options.checkDisk,
    admitMetadata: (bytes, purpose) => admitWholeBrainCatalogMemory(options, bytes, purpose),
    checkpoint: async progress => {
      await options.checkpoint?.(progress);
      if (progress.filesCompleted === sources.length) return files.current();
      for (const index of [progress.filesCompleted - 1, progress.filesCompleted]) {
        const file = entries.get(sources[index]?.name ?? ""); if (file) await files.current(file);
      }
    } });
}

async function materializeReferences(root: string, files: ArchiveFiles, entries: Map<string, Witness>, manifest: MiniConnectedOmniManifest,
  names: readonly string[], options: MiniConnectedOmniValidationOptions): Promise<void> {
  const resolveReference = options.resolveReference;
  if (!resolveReference) throw new Error("Connected Mini referenced-local import needs its local blob resolver.");
  const total = names.reduce((sum, name) => sum + BigInt(manifest.files[name]!.bytes), 0n);
  if (total > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("Connected Mini local reference extent exceeds an exact byte count.");
  let remaining = Number(total), untilDiskCheck = 8 * 1024 * 1024;
  const checkDisk = async () => {
    options.signal?.throwIfAborted();
    if (options.checkDisk) await options.checkDisk(root, remaining);
    else await ensureDiskReserve(root, remaining);
    untilDiskCheck = 8 * 1024 * 1024;
    options.signal?.throwIfAborted();
  };
  await checkDisk();
  for (const name of names) {
    options.signal?.throwIfAborted();
    const receipt = manifest.files[name]!, sourcePath = await resolveReference(Object.freeze({ ...receipt }));
    if (typeof sourcePath !== "string" || !isAbsolute(sourcePath) || resolve(sourcePath) !== sourcePath ||
        sourcePath === root || sourcePath.startsWith(root + sep)) throw new Error("Connected Mini local reference needs a canonical path outside its extraction.");
    const source = await files.watch(sourcePath);
    const owner = await files.watch(root, true, true);
    const parts = name.split("/"), leaf = parts.pop()!;
    let directory = root;
    for (const part of parts) {
      directory = join(directory, part);
      await mkdir(directory, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
      if ((await files.watch(directory, true, true)).info.dev !== owner.info.dev)
        throw new Error("Connected Mini local reference destination escaped its owned extraction volume.");
    }
    const target = await files.copyReference(source, join(directory, leaf), receipt, async bytes => {
      remaining -= bytes;
      if ((untilDiskCheck -= bytes) <= 0) await checkDisk();
    });
    entries.set(name, target);
  }
  await checkDisk();
  let count = 0;
  await files.walk(root, (name, file) => {
    ++count;
    if (entries.get(name) !== file) throw new Error("Connected Mini reconstituted namespace differs from its exact logical inventory.");
    return Promise.resolve();
  }, "", true);
  if (count !== entries.size) throw new Error("Connected Mini reconstituted namespace is incomplete.");
}

/** The signed-off logical table includes local tensors absent from the physical
 * ZIP. Only a tensor selected by these exact embedded Roots may be absent.
 * Do not consult the local blob store or acquire any authority here. */
export async function inspectMiniConnectedOmniMetadata(header: Buffer, inventory: ReadonlyMap<string, number>,
  read: (name: string) => Promise<Buffer>): Promise<ReadonlyMap<string, string>> {
  const decode = (bytes: Buffer) => new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  const manifest = manifestValue(decode(header)), references = new Set(Object.keys(manifest.references ?? {}));
  const sums = new Map([[MANIFEST, sha(header)]]);
  for (const [name, receipt] of Object.entries(manifest.files)) {
    if (references.has(name)) continue;
    if (inventory.get(name) !== receipt.bytes || name === CARD && !receipt.bytes)
      throw new Error(`Connected Mini .omni file checksum or extent differs for ${name}.`);
    checkedLearningBlob(name, receipt);
    sums.set(name, receipt.sha256);
  }
  if (sums.size + 1 !== inventory.size || !inventory.has(CHECKSUMS))
    throw new Error("Connected Mini .omni manifest differs from its exact extracted file inventory.");
  const checksums = await read(CHECKSUMS);
  if (!checksums.equals(checksumBytes({ ...manifest.files, [MANIFEST]: { bytes: header.length, sha256: sums.get(MANIFEST)! } })))
    throw new Error("Connected Mini .omni checksums differ from their exact manifest receipts.");
  sums.set(CHECKSUMS, sha(checksums));
  const metadata = async (name: string) => {
    if (!sums.has(name)) throw new Error(`Connected Mini .omni is missing ${name}.`);
    const raw = await read(name);
    if (sha(raw) !== sums.get(name)) throw new Error(`Connected Mini .omni file checksum differs for ${name}.`);
    return { raw, text: decode(raw) };
  };
  const selected = new Set<string>();
  for (const scope of SCOPES) {
    checkOuter(manifest, scope, json((await metadata(outerPath(scope))).text));
    const root = checkedRoot(manifest, scope, await metadata(rootName(scope, manifest.brain.id)));
    if (references.size) collectNativeReferences(root, `${engineName(scope, manifest.brain.id)}/`, manifest, selected);
  }
  for (const name of references) if (!selected.has(name))
    throw new Error("Connected Mini local reference is outside its verified native tensor inventory.");
  return sums;
}

/** Return an exact bounded byte envelope, not a validated engine or install capability. */
export async function validateMiniConnectedOmniArchive(archive: ExtractedZipArchive,
  options: MiniConnectedOmniValidationOptions = {}): Promise<MiniConnectedOmniPayload> {
  const files = new ArchiveFiles(options), entries = new Map<string, Witness>();
  const requestedRoot = resolve(archive.root), root = await realpath(requestedRoot);
  if (!(await lstat(requestedRoot)).isDirectory()) throw new Error("Connected Mini .omni extraction is not an owned directory.");
  await files.walk(root, async (name, file) => {
    const entry = archive.entries.get(name);
    if (!entry || entry.name !== name || resolve(entry.path) !== join(requestedRoot, ...name.split("/")) ||
        !count(entry.uncompressedBytes) || BigInt(entry.uncompressedBytes) !== file.info.size) {
      throw new Error("Connected Mini .omni extracted namespace differs from its ZIP inventory.");
    }
    entries.set(name, file);
  });
  if (entries.size !== archive.entries.size || !entries.has(MANIFEST) || !entries.has(CHECKSUMS))
    throw new Error("Connected Mini .omni extraction is missing its exact archive inventory.");
  const header = await files.text(entries.get(MANIFEST)!);
  const manifest = manifestValue(header.text), referenced = new Set(Object.keys(manifest.references ?? {}));
  const names = Object.keys(manifest.files).filter(name => !referenced.has(name));
  if (names.length + 2 !== entries.size || names.some(name => !entries.has(name)))
    throw new Error("Connected Mini .omni manifest differs from its exact extracted file inventory.");
  const expected = checksumBytes({ ...manifest.files, [MANIFEST]: { bytes: header.raw.length, sha256: sha(header.raw) } });
  if (!(await files.text(entries.get(CHECKSUMS)!)).raw.equals(expected)) throw new Error("Connected Mini .omni checksums differ from their exact manifest receipts.");
  for (const name of names) {
    const specification = manifest.files[name]!, observed = await files.digest(entries.get(name)!);
    if (observed.bytes !== specification.bytes || observed.sha256 !== specification.sha256 || name === CARD && observed.bytes === 0)
      throw new Error(`Connected Mini .omni file checksum or extent differs for ${name}.`);
    checkedLearningBlob(name, observed);
  }
  const { references: selected, hasRegisteredNapEvidence, hasPausedRecoveryPoints } = await checkHeaders(files, entries, manifest);
  if (referenced.size) {
    if ([...referenced].some(name => !selected.has(name))) throw new Error("Connected Mini local reference is outside its verified native tensor inventory.");
    await files.current();
    await materializeReferences(root, files, entries, manifest, [...referenced], options);
    if (await realpath(requestedRoot) !== root) throw new Error("Connected Mini extraction changed its original owned path.");
  }
  await files.current();
  const absolute = (name: string) => join(root, ...name.split("/"));
  return { manifest,
    current: { storageDirectory: absolute(storageName("current", manifest.brain.id)), documentPath: absolute(outerPath("current")) },
    origin: { storageDirectory: absolute(storageName("origin", manifest.brain.id)), documentPath: absolute(outerPath("origin")) },
    conversationLedgerPath: absolute(CONVERSATION), activityLedgerPath: absolute(ACTIVITY),
    ...(hasRegisteredNapEvidence ? { hasRegisteredNapEvidence: true as const } : {}),
    ...(hasPausedRecoveryPoints ? { hasPausedRecoveryPoints: true as const } : {}),
    ...(entries.has(ORIGIN_CONVERSATION) ? { originConversationLedgerPath: absolute(ORIGIN_CONVERSATION), originActivityLedgerPath: absolute(ORIGIN_ACTIVITY) } : {}),
    ...(entries.has(LEARNING_INDEX) ? { learningWorkspaceDirectory: absolute(WORKSPACE) } : {}),
    ...(manifest.recoveryPoints?.length ? { recoveryPointsDirectory: absolute(SNAPSHOTS) } : {}) };
}
