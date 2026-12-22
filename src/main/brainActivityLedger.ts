import { createHash, randomBytes } from "node:crypto";
import { lstatSync, realpathSync } from "node:fs";
import { open as openFile } from "node:fs/promises";
import { access, copyFile, mkdir, rename, rm } from "node:fs/promises";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { isDeepStrictEqual } from "node:util";
import type {
  BrainActivityLedgerSummary,
  JournalEntry,
  JournalLedgerEntry,
  TrainingSource,
  TrainingSourceLedgerEntry
} from "../shared/types";
import { normalizeSourceMediaType } from "../shared/sourceMediaType";
import { sqliteFilename } from "./sqliteFilename";
import { ChatOutputDocumentRead } from "./chatOutputDocumentRead";
import { checkedConnectedMiniCsvCoverage, checkedConnectedMiniJsonlCoverage, checkedConnectedMiniParquetCoverage, checkedConnectedMiniTextCoverage,
  checkedConnectedMiniArrowCoverage, checkedConnectedMiniPdfCoverage, checkedConnectedMiniSqliteCoverage,
  isConnectedMiniArrowName, isConnectedMiniPdfName, isConnectedMiniSqliteName, isConnectedMiniDocumentKind,
  connectedMiniFileEncodeProfiles, isConnectedMiniJsonlName, isConnectedMiniParquetName, type ConnectedMiniFileKind,
  type ConnectedMiniJsonlReceipt, checkedConnectedMiniPreparedJsonl, type ConnectedMiniTextReceipt,
  checkedConnectedMiniParserAlias, type ConnectedMiniParserAlias, checkedConnectedMiniEmptyMediaParser } from "./miniConnectedFileEncode";
import { isSftFilename } from "./sftSelection";

type ConnectedMiniParserSourceIdentity = Readonly<Pick<TrainingSource, "parserBindingSha256" | "parserExecution">>;

const FORMAT = "omni-brain-activity-ledger";
const FORMAT_VERSION = 1;
const JOURNAL_EXPORT_FORMAT = "omni-journal-export";
const SOURCE_EXPORT_FORMAT = "omni-training-source-export";
const ZERO_HASH = "0".repeat(64);
const SAFE_BRAIN_ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;
const SAFE_ENTRY_ID = /^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,255}$/;
const CURSOR = /^([1-9][0-9]{0,15})\.([a-f0-9]{64})$/;
const JOURNAL_KINDS = new Set([
  "learning",
  "consolidation",
  "tool",
  "fork",
  "reflection",
  "system"
]);
const SOURCE_KINDS = new Set([
  "pdf",
  "text",
  "markdown",
  "code",
  "json",
  "csv",
  "parquet",
  "arrow",
  "archive",
  "sqlite",
  "dataset",
  "image",
  "audio",
  "video",
  "unknown"
]);
const SOURCE_POLICIES = new Set(["encode", "consolidate", "pretrain", "archive"]);
const CONNECTED_MINI_WEB_KINDS = new Set<TrainingSource["kind"]>(["text", "image", "audio", "video"]);
const CONNECTED_MINI_QUARANTINE_FIELDS = new Set(["id", "name", "kind", "bytes", "learnedIdeas", "learnedConcepts", "learnedSynapses", "parserBindingSha256",
  "learnedRecords", "learnedParameterSteps", "parametersChanged", "importedAt", "rawTextRetained", "contentHash", "blobHash", "policy",
  "requestedUrl", "provenanceUrl", "license", "licenseUrl"]);
const CONNECTED_MINI_SOURCE_PROOF_BYTES = 16_384;

export const ACTIVITY_LEDGER_DIRECTORY = "activity";
export const ACTIVITY_LEDGER_DATABASE = "ledger.sqlite3";

interface JournalRow {
  sequence: number;
  entry_id: string;
  created_at: string;
  journal_kind: JournalEntry["kind"];
  summary: string;
  lineage_marker: "" | "fork" | "import";
  payload_json: string;
  payload_sha256: string;
  previous_sha256: string;
  row_sha256: string;
}

interface SourceRow {
  sequence: number;
  source_id: string;
  imported_at: string;
  source_name: string;
  content_hash: string | null;
  learned_records: number;
  payload_json: string;
  payload_sha256: string;
  previous_sha256: string;
  row_sha256: string;
}

interface CurrentSourceRow extends SourceRow {
  evidence_fingerprint: string;
  bytes: number;
  learned_ideas: number;
  learned_concepts: number;
  learned_synapses: number;
  parameter_steps: number;
  parameters_changed: number;
}

export function trainingSourceEvidenceFingerprint(source: TrainingSource): string {
  if (source.contentHash && /^[a-f0-9]{64}$/i.test(source.contentHash)) {
    return `content:${source.parserBindingSha256
      ? sha256(`omni-parser-bound-source-v1\0${source.contentHash.toLocaleLowerCase()}\0${source.parserBindingSha256}`)
      : source.contentHash.toLocaleLowerCase()}`;
  }
  if (source.blobHash && /^[a-f0-9]{64}$/i.test(source.blobHash)) {
    return `blob:${source.blobHash.toLocaleLowerCase()}`;
  }
  return `metadata:${sha256(JSON.stringify({
    name: source.name,
    kind: source.kind,
    bytes: source.bytes,
    provenanceUrl: source.provenanceUrl ?? "",
    importedAt: source.importedAt
  }))}`;
}

export interface ActivityJournalPage {
  entries: JournalLedgerEntry[];
  totalEntries: number;
  nextCursor?: string;
  rowsRead: number;
}

export interface ActivityTrainingSourcePage {
  entries: TrainingSourceLedgerEntry[];
  totalEntries: number;
  nextCursor?: string;
  rowsRead: number;
}

interface PortableCollection<T> {
  format: string;
  formatVersion: 1;
  brainId: string;
  entries: T[];
  contentSha256: string;
}

function sha256(value: string): string {
  return createHash("sha256").update(value).digest("hex");
}

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null;
}

function safeConnectedMiniWebUrl(value: unknown): value is string {
  if (typeof value !== "string" || !/^https?:\/\//iu.test(value) || value.length > 4_096 || /[\s\\\u0000-\u001f\u007f]/u.test(value)) return false;
  try {
    const url = new URL(value);
    return (url.protocol === "http:" || url.protocol === "https:") && Boolean(url.hostname) && !url.username && !url.password;
  } catch { return false; }
}

function connectedMiniQuarantineSource(source: TrainingSource, brainId: string): boolean {
  const { provenanceUrl, contentHash, parserBindingSha256 } = source;
  return source.policy === "archive" && CONNECTED_MINI_WEB_KINDS.has(source.kind) && Number.isSafeInteger(source.bytes) && source.bytes > 0 &&
    source.name.trim().length > 0 && typeof contentHash === "string" && /^[a-f0-9]{64}$/.test(contentHash) && contentHash !== ZERO_HASH &&
    (source.blobHash === undefined || source.blobHash === contentHash) && source.rawTextRetained === false && source.rawText === undefined &&
    source.path === undefined && (parserBindingSha256 === undefined || /^[a-f0-9]{64}$/.test(parserBindingSha256)) &&
    source.parserExecution === undefined && source.parametersChanged === false &&
    source.learnedIdeas === 0 && source.learnedConcepts === 0 && source.learnedSynapses === 0 && source.learnedRecords === 0 && source.learnedParameterSteps === 0 &&
    safeConnectedMiniWebUrl(provenanceUrl) && (source.requestedUrl === undefined || safeConnectedMiniWebUrl(source.requestedUrl)) &&
    (source.licenseUrl === undefined || safeConnectedMiniWebUrl(source.licenseUrl)) &&
    source.id === connectedMiniWebQuarantineId(brainId, provenanceUrl, contentHash, source.kind, parserBindingSha256);
}

export function connectedMiniWebQuarantineId(brainId: string, url: string, contentHash: string, kind: TrainingSource["kind"],
  parserBindingSha256?: string): string {
  return sha256([parserBindingSha256 ? "omni-mini-web-quarantine-v2" : "omni-mini-web-quarantine-v1", brainId, url, contentHash, kind,
    ...(parserBindingSha256 ? [parserBindingSha256] : [])].join("\0"));
}

function connectedMiniQuarantineJournalId(source: TrainingSource): string {
  return sha256(`${source.id}\0host-quarantine-v1`);
}

function connectedMiniQuarantineJournal(source: TrainingSource, journal: JournalEntry): boolean {
  return journal.id === connectedMiniQuarantineJournalId(source) && journal.kind === "learning" && journal.createdAt === source.importedAt &&
    journal.summary.trim().length > 0 && Buffer.byteLength(JSON.stringify(journal), "utf8") <= CONNECTED_MINI_SOURCE_PROOF_BYTES;
}

function connectedMiniEncodedFileSource(source: TrainingSource): boolean {
  return source.policy === "encode" && Object.hasOwn(connectedMiniFileEncodeProfiles, source.kind) && /^[a-f0-9]{64}$/.test(source.id) &&
    source.rawTextRetained === false && source.rawText === undefined && source.blobHash === undefined &&
    source.parserBindingSha256 === undefined && source.parserExecution === undefined && typeof source.path === "string" && source.bytes > 0 &&
    source.parametersChanged === true && Number.isSafeInteger(source.learnedRecords) && Number(source.learnedRecords) > 0 &&
    Number.isSafeInteger(source.learnedParameterSteps) && Number(source.learnedParameterSteps) > 0;
}

function safeInteger(value: unknown, label: string): number {
  if (!Number.isSafeInteger(value) || Number(value) < 0) {
    throw new Error(`Brain activity ${label} is invalid.`);
  }
  return Number(value);
}

function optionalString(value: unknown, label: string): string | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== "string" || value.includes("\0")) {
    throw new Error(`Brain activity ${label} is invalid.`);
  }
  return value;
}

function normalizeJournal(value: unknown): JournalEntry {
  const entry = record(value);
  if (
    !entry ||
    typeof entry.id !== "string" ||
    !SAFE_ENTRY_ID.test(entry.id) ||
    typeof entry.createdAt !== "string" ||
    !Number.isFinite(Date.parse(entry.createdAt)) ||
    typeof entry.kind !== "string" ||
    !JOURNAL_KINDS.has(entry.kind) ||
    typeof entry.summary !== "string" ||
    entry.summary.includes("\0") ||
    (entry.detail !== undefined &&
      (typeof entry.detail !== "string" || entry.detail.includes("\0")))
  ) {
    throw new Error("Brain activity journal entry is invalid.");
  }
  return {
    id: entry.id,
    createdAt: entry.createdAt,
    kind: entry.kind as JournalEntry["kind"],
    summary: entry.summary,
    ...(typeof entry.detail === "string" ? { detail: entry.detail } : {})
  };
}

function normalizeSource(value: unknown): TrainingSource {
  const source = record(value);
  if (
    !source ||
    typeof source.id !== "string" ||
    !SAFE_ENTRY_ID.test(source.id) ||
    typeof source.name !== "string" ||
    source.name.includes("\0") ||
    typeof source.kind !== "string" ||
    !SOURCE_KINDS.has(source.kind) ||
    typeof source.importedAt !== "string" ||
    !Number.isFinite(Date.parse(source.importedAt)) ||
    typeof source.rawTextRetained !== "boolean" ||
    (source.parametersChanged !== undefined && typeof source.parametersChanged !== "boolean") ||
    (source.policy !== undefined &&
      (typeof source.policy !== "string" || !SOURCE_POLICIES.has(source.policy)))
  ) {
    throw new Error("Brain activity training source is invalid.");
  }
  const path = optionalString(source.path, "training source path");
  const rawText = optionalString(source.rawText, "training source raw text");
  const contentHash = optionalString(source.contentHash, "training source content hash");
  const parserBindingSha256 = optionalString(source.parserBindingSha256, "training source parser binding");
  if (parserBindingSha256 !== undefined && !/^[a-f0-9]{64}$/.test(parserBindingSha256)) {
    throw new Error("Brain activity training source parser binding is invalid.");
  }
  let parserExecution: TrainingSource["parserExecution"];
  if (source.parserExecution !== undefined) {
    const execution = record(source.parserExecution);
    const media = execution?.outputKind === "media-assets";
    if (!execution || Object.keys(execution).sort().join("\0") !== ["abi", "complete", "format", "formatId", "moduleId",
      "moduleSha256", "outputBytes", "outputRecords", "outputSha256", "packageSha256", "pluginId", "sourceBytes",
      "sourceSha256", "version", ...(execution.inputMediaType === undefined ? [] : ["inputMediaType"]),
      ...(media ? ["assetManifestSha256", "outputAssets", "outputKind", "outputModalityCounts"] : [])].sort().join("\0") || execution.format !== "omni-plugin-parser-execution" ||
      execution.version !== 1 || !["omni-wasm-record-stream-1", "omni-runtime-record-stream-1"].includes(String(execution.abi)) || execution.complete !== true ||
      (execution.inputMediaType !== undefined && normalizeSourceMediaType(execution.inputMediaType) !== execution.inputMediaType) ||
      typeof execution.pluginId !== "string" || !SAFE_ENTRY_ID.test(execution.pluginId) ||
      typeof execution.formatId !== "string" || !SAFE_ENTRY_ID.test(execution.formatId) ||
      typeof execution.moduleId !== "string" || !SAFE_ENTRY_ID.test(execution.moduleId) ||
      typeof execution.packageSha256 !== "string" || !/^[a-f0-9]{64}$/.test(execution.packageSha256) ||
      typeof execution.moduleSha256 !== "string" || !/^[a-f0-9]{64}$/.test(execution.moduleSha256) ||
      typeof execution.sourceSha256 !== "string" || !/^[a-f0-9]{64}$/.test(execution.sourceSha256) ||
      typeof execution.outputSha256 !== "string" || !/^[a-f0-9]{64}$/.test(execution.outputSha256) ||
      (media && (typeof execution.assetManifestSha256 !== "string" || !/^[a-f0-9]{64}$/.test(execution.assetManifestSha256) ||
        safeInteger(execution.outputAssets, "parser output assets") !== safeInteger(execution.outputRecords, "parser output records") ||
        !execution.outputModalityCounts || typeof execution.outputModalityCounts !== "object" || Array.isArray(execution.outputModalityCounts) ||
        Object.keys(execution.outputModalityCounts).sort().join("\0") !== ["audio", "image", "video"].join("\0")))) {
      throw new Error("Brain activity executable parser provenance is invalid.");
    }
    const outputModalityCounts = media ? execution.outputModalityCounts as Record<string, unknown> : undefined;
    const image = media ? safeInteger(outputModalityCounts!.image, "parser image assets") : 0;
    const audio = media ? safeInteger(outputModalityCounts!.audio, "parser audio assets") : 0;
    const video = media ? safeInteger(outputModalityCounts!.video, "parser video assets") : 0;
    if (media && image + audio + video !== safeInteger(execution.outputAssets, "parser output assets")) {
      throw new Error("Brain activity parser modality counts do not close to its asset count.");
    }
    parserExecution = { format: "omni-plugin-parser-execution", version: 1,
      pluginId: execution.pluginId, packageSha256: execution.packageSha256, formatId: execution.formatId,
      moduleId: execution.moduleId, moduleSha256: execution.moduleSha256,
      abi: execution.abi as "omni-wasm-record-stream-1" | "omni-runtime-record-stream-1",
      sourceSha256: execution.sourceSha256, sourceBytes: safeInteger(execution.sourceBytes, "parser source bytes"),
      ...(typeof execution.inputMediaType === "string" ? { inputMediaType: execution.inputMediaType } : {}),
      outputSha256: execution.outputSha256, outputBytes: safeInteger(execution.outputBytes, "parser output bytes"),
      outputRecords: safeInteger(execution.outputRecords, "parser output records"),
      ...(media ? { outputKind: "media-assets" as const, outputAssets: safeInteger(execution.outputAssets, "parser output assets"),
        assetManifestSha256: execution.assetManifestSha256 as string, outputModalityCounts: { image, audio, video } } : {}), complete: true };
  }
  const blobHash = optionalString(source.blobHash, "training source blob hash");
  const requestedUrl = optionalString(source.requestedUrl, "training source requested URL");
  const provenanceUrl = optionalString(
    source.provenanceUrl,
    "training source provenance URL"
  );
  const license = optionalString(source.license, "training source license");
  const licenseUrl = optionalString(source.licenseUrl, "training source license URL");
  return {
    id: source.id,
    name: source.name,
    ...(path !== undefined ? { path } : {}),
    kind: source.kind as TrainingSource["kind"],
    bytes: safeInteger(source.bytes, "training source bytes"),
    learnedIdeas: safeInteger(source.learnedIdeas, "learned ideas"),
    learnedConcepts: safeInteger(source.learnedConcepts, "learned concepts"),
    learnedSynapses: safeInteger(source.learnedSynapses, "learned synapses"),
    ...(source.learnedRecords !== undefined
      ? { learnedRecords: safeInteger(source.learnedRecords, "learned records") }
      : {}),
    ...(source.learnedParameterSteps !== undefined
      ? {
          learnedParameterSteps: safeInteger(
            source.learnedParameterSteps,
            "learned parameter steps"
          )
        }
      : {}),
    ...(typeof source.parametersChanged === "boolean"
      ? { parametersChanged: source.parametersChanged }
      : {}),
    importedAt: source.importedAt,
    rawTextRetained: source.rawTextRetained,
    ...(rawText !== undefined ? { rawText } : {}),
    ...(contentHash !== undefined ? { contentHash } : {}),
    ...(parserBindingSha256 !== undefined ? { parserBindingSha256 } : {}),
    ...(parserExecution ? { parserExecution } : {}),
    ...(blobHash !== undefined ? { blobHash } : {}),
    ...(typeof source.policy === "string"
      ? { policy: source.policy as TrainingSource["policy"] }
      : {}),
    ...(requestedUrl !== undefined ? { requestedUrl } : {}),
    ...(provenanceUrl !== undefined ? { provenanceUrl } : {}),
    ...(license !== undefined ? { license } : {}),
    ...(licenseUrl !== undefined ? { licenseUrl } : {})
  };
}

function journalRowHash(row: Omit<JournalRow, "payload_json" | "row_sha256">): string {
  return sha256(JSON.stringify({
    sequence: row.sequence,
    entryId: row.entry_id,
    createdAt: row.created_at,
    kind: row.journal_kind,
    payloadSha256: row.payload_sha256,
    previousSha256: row.previous_sha256
  }));
}

function sourceRowHash(row: Omit<SourceRow, "payload_json" | "row_sha256">): string {
  return sha256(JSON.stringify({
    sequence: row.sequence,
    sourceId: row.source_id,
    importedAt: row.imported_at,
    payloadSha256: row.payload_sha256,
    previousSha256: row.previous_sha256
  }));
}

function presentJournal(row: JournalRow): JournalLedgerEntry {
  if (
    sha256(row.payload_json) !== row.payload_sha256 ||
    journalRowHash(row) !== row.row_sha256
  ) {
    throw new Error("Brain activity journal row checksum failed.");
  }
  const entry = normalizeJournal(JSON.parse(row.payload_json) as unknown);
  if (
    entry.id !== row.entry_id ||
    entry.createdAt !== row.created_at ||
    entry.kind !== row.journal_kind ||
    entry.summary !== row.summary
  ) {
    throw new Error("Brain activity journal row identity failed.");
  }
  return {
    sequence: row.sequence,
    payloadSha256: row.payload_sha256,
    rowSha256: row.row_sha256,
    entry
  };
}

function presentSource(row: SourceRow): TrainingSourceLedgerEntry {
  if (
    sha256(row.payload_json) !== row.payload_sha256 ||
    sourceRowHash(row) !== row.row_sha256
  ) {
    throw new Error("Brain activity training-source row checksum failed.");
  }
  const source = normalizeSource(JSON.parse(row.payload_json) as unknown);
  if (
    source.id !== row.source_id ||
    source.importedAt !== row.imported_at ||
    source.name !== row.source_name ||
    (source.contentHash ?? null) !== row.content_hash ||
    (source.learnedRecords ?? 0) !== row.learned_records
  ) {
    throw new Error("Brain activity training-source row identity failed.");
  }
  const projectedFingerprint = (row as Partial<CurrentSourceRow>).evidence_fingerprint;
  if (
    projectedFingerprint !== undefined &&
    projectedFingerprint !== trainingSourceEvidenceFingerprint(source)
  ) {
    throw new Error("Brain activity training-source fingerprint failed.");
  }
  return {
    sequence: row.sequence,
    payloadSha256: row.payload_sha256,
    rowSha256: row.row_sha256,
    source
  };
}

function collectionDigest<T>(body: Omit<PortableCollection<T>, "contentSha256">): string {
  return sha256(JSON.stringify(body));
}

function parseCollection<T>(
  value: unknown,
  format: string,
  expectedBrainId: string,
  normalize: (entry: unknown) => T
): T[] {
  const source = record(value);
  if (
    !source ||
    source.format !== format ||
    source.formatVersion !== 1 ||
    source.brainId !== expectedBrainId ||
    !Array.isArray(source.entries) ||
    typeof source.contentSha256 !== "string" ||
    !/^[a-f0-9]{64}$/.test(source.contentSha256)
  ) {
    throw new Error("Portable brain activity collection is invalid.");
  }
  const entries = source.entries.map(normalize);
  const body = { format, formatVersion: 1 as const, brainId: expectedBrainId, entries };
  if (collectionDigest(body) !== source.contentSha256) {
    throw new Error("Portable brain activity collection checksum failed.");
  }
  return entries;
}

export function parseJournalExport(value: unknown, brainId: string): JournalEntry[] {
  return parseCollection(value, JOURNAL_EXPORT_FORMAT, brainId, normalizeJournal);
}

export function parseTrainingSourceExport(value: unknown, brainId: string): TrainingSource[] {
  return parseCollection(value, SOURCE_EXPORT_FORMAT, brainId, normalizeSource);
}

async function pathExists(path: string): Promise<boolean> {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

function checkedAdd(left: number, right: number, label: string): number {
  const value = left + right;
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`Brain activity ${label} exceeds safe integer storage.`);
  }
  return value;
}

function configure(database: DatabaseSync): void {
  database.exec(`
    PRAGMA journal_mode=DELETE;
    PRAGMA synchronous=FULL;
    PRAGMA busy_timeout=5000;
  `);
}

function migrateDerivedProjection(database: DatabaseSync): void {
  const columns = new Set(
    (
      database.prepare("PRAGMA table_info(training_source_current)").all() as unknown as Array<{
        name?: string;
      }>
    ).map((row) => String(row.name ?? ""))
  );
  const indices = new Set(
    (
      database.prepare("PRAGMA index_list(training_source_current)").all() as unknown as Array<{
        name?: string;
      }>
    ).map((row) => String(row.name ?? ""))
  );
  const currentVersion = Number((database.prepare("PRAGMA user_version").get() as {
    user_version?: number;
  } | undefined)?.user_version ?? 0);
  const blankFingerprint = columns.has("evidence_fingerprint")
    ? database.prepare(
        "SELECT 1 present FROM training_source_current " +
        "WHERE evidence_fingerprint='' LIMIT 1"
      ).get()
    : undefined;
  if (
    columns.has("evidence_fingerprint") &&
    indices.has("training_source_current_fingerprint") &&
    !blankFingerprint &&
    currentVersion >= 2
  ) return;
  database.exec("BEGIN IMMEDIATE");
  try {
    // `training_source_current` is a rebuildable projection over the immutable
    // hash chain. Older stable-v1 ledgers predate this lookup column, so add
    // and backfill it transactionally without renumbering or rewriting any
    // version row.
    if (!columns.has("evidence_fingerprint")) {
      database.exec(
        "ALTER TABLE training_source_current " +
          "ADD COLUMN evidence_fingerprint TEXT NOT NULL DEFAULT ''"
      );
    }
    const rows = database.prepare(`
      SELECT sequence,source_id,imported_at,source_name,content_hash,learned_records,
        payload_json,payload_sha256,previous_sha256,row_sha256
      FROM training_source_current
      WHERE evidence_fingerprint=''
      ORDER BY sequence
    `).iterate() as unknown as Iterable<SourceRow>;
    const update = database.prepare(
      "UPDATE training_source_current SET evidence_fingerprint=? " +
      "WHERE source_id=? AND sequence=? AND evidence_fingerprint=''"
    );
    for (const row of rows) {
      const source = presentSource(row).source;
      const result = update.run(
        trainingSourceEvidenceFingerprint(source),
        row.source_id,
        row.sequence
      );
      if (result.changes !== 1) {
        throw new Error("Brain activity fingerprint migration lost its row lock.");
      }
    }
    database.exec(
      "CREATE INDEX IF NOT EXISTS training_source_current_fingerprint " +
        "ON training_source_current(evidence_fingerprint)"
    );
    database.exec("PRAGMA user_version=2");
    database.exec("COMMIT");
  } catch (error) {
    database.exec("ROLLBACK");
    throw error;
  }
}

const INITIAL_META: Array<[string, string]> = [
  ["format", FORMAT],
  ["formatVersion", String(FORMAT_VERSION)],
  ["brainId", ""],
  ["journalCount", "0"],
  ["journalHeadSequence", "0"],
  ["journalHeadSha256", ZERO_HASH],
  ["trainingSourceCount", "0"],
  ["trainingSourceVersionCount", "0"],
  ["trainingSourceHeadSequence", "0"],
  ["trainingSourceHeadSha256", ZERO_HASH],
  ["trainingSourceBytes", "0"],
  ["learnedIdeas", "0"],
  ["learnedConcepts", "0"],
  ["learnedSynapses", "0"],
  ["learnedRecords", "0"],
  ["learnedParameterSteps", "0"],
  ["parametersChangedSources", "0"]
];

function createDatabase(path: string, brainId: string): DatabaseSync {
  const database = new DatabaseSync(sqliteFilename(path));
  configure(database);
  database.exec(`
    CREATE TABLE meta (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL
    );
    CREATE TABLE journal_entries (
      sequence INTEGER PRIMARY KEY,
      entry_id TEXT NOT NULL UNIQUE,
      created_at TEXT NOT NULL,
      journal_kind TEXT NOT NULL,
      summary TEXT NOT NULL,
      lineage_marker TEXT NOT NULL,
      payload_json TEXT NOT NULL,
      payload_sha256 TEXT NOT NULL,
      previous_sha256 TEXT NOT NULL,
      row_sha256 TEXT NOT NULL UNIQUE
    );
    CREATE INDEX journal_kind_sequence
      ON journal_entries(journal_kind, sequence DESC);
    CREATE INDEX journal_lineage_sequence
      ON journal_entries(lineage_marker, sequence DESC);
    CREATE TABLE training_source_versions (
      sequence INTEGER PRIMARY KEY,
      source_id TEXT NOT NULL,
      imported_at TEXT NOT NULL,
      source_name TEXT NOT NULL,
      content_hash TEXT,
      learned_records INTEGER NOT NULL,
      payload_json TEXT NOT NULL,
      payload_sha256 TEXT NOT NULL,
      previous_sha256 TEXT NOT NULL,
      row_sha256 TEXT NOT NULL UNIQUE
    );
    CREATE INDEX training_source_versions_id_sequence
      ON training_source_versions(source_id, sequence DESC);
    CREATE TABLE training_source_current (
      source_id TEXT PRIMARY KEY,
      sequence INTEGER NOT NULL UNIQUE,
      imported_at TEXT NOT NULL,
      source_name TEXT NOT NULL,
      content_hash TEXT,
      evidence_fingerprint TEXT NOT NULL,
      learned_records INTEGER NOT NULL,
      bytes INTEGER NOT NULL,
      learned_ideas INTEGER NOT NULL,
      learned_concepts INTEGER NOT NULL,
      learned_synapses INTEGER NOT NULL,
      parameter_steps INTEGER NOT NULL,
      parameters_changed INTEGER NOT NULL,
      payload_json TEXT NOT NULL,
      payload_sha256 TEXT NOT NULL,
      previous_sha256 TEXT NOT NULL,
      row_sha256 TEXT NOT NULL,
      FOREIGN KEY(sequence) REFERENCES training_source_versions(sequence)
    );
    CREATE INDEX training_source_current_content
      ON training_source_current(content_hash, sequence DESC);
    CREATE INDEX training_source_current_fingerprint
      ON training_source_current(evidence_fingerprint);
    CREATE INDEX training_source_current_sequence
      ON training_source_current(sequence DESC);
    CREATE INDEX training_source_current_adaptation
      ON training_source_current(learned_records DESC, imported_at DESC, sequence DESC);
    PRAGMA user_version=2;
  `);
  const insert = database.prepare("INSERT INTO meta(key,value) VALUES(?,?)");
  for (const [key, initial] of INITIAL_META) {
    insert.run(key, key === "brainId" ? brainId : initial);
  }
  return database;
}

function metaMap(database: DatabaseSync): Map<string, string> {
  const rows = database.prepare("SELECT key,value FROM meta").all() as unknown as Array<{
    key: string;
    value: string;
  }>;
  return new Map(rows.map((row) => [row.key, row.value]));
}

function metaInteger(meta: Map<string, string>, key: string): number {
  const value = Number(meta.get(key));
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error("Brain activity ledger summary is invalid.");
  }
  return value;
}

function summary(database: DatabaseSync, brainId: string): BrainActivityLedgerSummary {
  const meta = metaMap(database);
  if (
    meta.get("format") !== FORMAT ||
    meta.get("formatVersion") !== String(FORMAT_VERSION) ||
    meta.get("brainId") !== brainId ||
    !/^[a-f0-9]{64}$/.test(meta.get("journalHeadSha256") ?? "") ||
    !/^[a-f0-9]{64}$/.test(meta.get("trainingSourceHeadSha256") ?? "")
  ) {
    throw new Error("Brain activity ledger identity is invalid.");
  }
  const journalCount = metaInteger(meta, "journalCount");
  const journalHeadSequence = metaInteger(meta, "journalHeadSequence");
  const trainingSourceCount = metaInteger(meta, "trainingSourceCount");
  const trainingSourceVersionCount = metaInteger(meta, "trainingSourceVersionCount");
  const trainingSourceHeadSequence = metaInteger(meta, "trainingSourceHeadSequence");
  if (
    journalCount !== journalHeadSequence ||
    trainingSourceVersionCount !== trainingSourceHeadSequence ||
    trainingSourceCount > trainingSourceVersionCount
  ) {
    throw new Error("Brain activity ledger counts are inconsistent.");
  }
  const top = database.prepare(`
    SELECT source_id,source_name,learned_records
    FROM training_source_current
    WHERE learned_records > 0
    ORDER BY learned_records DESC, imported_at DESC, sequence DESC
    LIMIT 1
  `).get() as { source_id?: string; source_name?: string; learned_records?: number } | undefined;
  return {
    format: FORMAT,
    formatVersion: 1,
    journalCount,
    journalHeadSequence,
    journalHeadSha256: meta.get("journalHeadSha256")!,
    trainingSourceCount,
    trainingSourceVersionCount,
    trainingSourceHeadSequence,
    trainingSourceHeadSha256: meta.get("trainingSourceHeadSha256")!,
    trainingSourceBytes: metaInteger(meta, "trainingSourceBytes"),
    learnedIdeas: metaInteger(meta, "learnedIdeas"),
    learnedConcepts: metaInteger(meta, "learnedConcepts"),
    learnedSynapses: metaInteger(meta, "learnedSynapses"),
    learnedRecords: metaInteger(meta, "learnedRecords"),
    learnedParameterSteps: metaInteger(meta, "learnedParameterSteps"),
    parametersChangedSources: metaInteger(meta, "parametersChangedSources"),
    ...(top?.source_id && top.source_name && Number(top.learned_records) > 0
      ? {
          topAdaptation: {
            sourceId: top.source_id,
            sourceLabel: top.source_name,
            learnedRecords: Number(top.learned_records)
          }
        }
      : {})
  };
}

function openDatabase(path: string, brainId: string): DatabaseSync {
  let database: DatabaseSync | undefined;
  try {
    database = new DatabaseSync(sqliteFilename(path));
    configure(database);
    migrateDerivedProjection(database);
    summary(database, brainId);
    return database;
  } catch (error) {
    try {
      database?.close();
    } catch {
      // Best effort while unwinding a failed database open.
    }
    throw error;
  }
}

const pathLocks = new Map<string, Promise<void>>();

async function withPathLock<T>(path: string, operation: () => Promise<T>): Promise<T> {
  const previous = pathLocks.get(path) ?? Promise.resolve();
  const result = previous.catch(() => undefined).then(operation);
  const tail = result.then(() => undefined, () => undefined);
  pathLocks.set(path, tail);
  try {
    return await result;
  } finally {
    if (pathLocks.get(path) === tail) pathLocks.delete(path);
  }
}

function cursorValues(
  cursor: string | undefined,
  headSequence: number
): { beforeSequence: number; expectedFirstSha256?: string } {
  if (cursor === undefined) return { beforeSequence: headSequence + 1 };
  const match = CURSOR.exec(cursor);
  const beforeSequence = Number(match?.[1]);
  if (
    !match ||
    !Number.isSafeInteger(beforeSequence) ||
    beforeSequence < 1 ||
    beforeSequence > headSequence
  ) {
    throw new Error("Brain activity cursor is invalid.");
  }
  return { beforeSequence, expectedFirstSha256: match[2] };
}

function normalizedLimit(value: number): number {
  return Math.max(1, Math.min(100, Math.floor(value)));
}

export class BrainActivityLedger {
  private constructor(
    readonly brainDirectory: string,
    readonly brainId: string,
    readonly path: string,
    private readonly database: DatabaseSync
  ) {}

  static forChatOutputRead(read: ChatOutputDocumentRead): BrainActivityLedger {
    if (!(read instanceof ChatOutputDocumentRead)) throw new Error("Activity hydration needs its actual admitted output read.");
    read.requireAdmitted();
    const database = read.database("activity"), brainId = read.source.target.brainId;
    summary(database, brainId);
    return new BrainActivityLedger(read.source.brainDirectory, brainId, this.databasePath(read.source.brainDirectory), database);
  }

  static directory(brainDirectory: string): string {
    return join(brainDirectory, ACTIVITY_LEDGER_DIRECTORY);
  }

  static databasePath(brainDirectory: string): string {
    return join(this.directory(brainDirectory), ACTIVITY_LEDGER_DATABASE);
  }

  /** Inspect prior native-file projection without creating/migrating a ledger. */
  static openConnectedMiniFileEvidence(brainDirectory: string, brainId: string): BrainActivityLedger | undefined {
    if (!SAFE_BRAIN_ID.test(brainId)) throw new Error("Invalid Connected Mini prior activity identity.");
    const path = this.databasePath(brainDirectory);
    const owned = lstatSync(path, { bigint: true, throwIfNoEntry: false });
    if (!owned) return undefined;
    if (!owned.isFile() || owned.nlink !== 1n || realpathSync(path) !== path)
      throw new Error("Connected Mini prior activity needs its exact same-owner ledger.");
    const database = new DatabaseSync(sqliteFilename(path), { readOnly: true, allowExtension: false });
    try {
      database.exec("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; BEGIN");
      summary(database, brainId);
      const current = lstatSync(path, { bigint: true });
      if (!current.isFile() || current.nlink !== 1n || current.dev !== owned.dev || current.ino !== owned.ino ||
          current.size !== owned.size || current.ctimeNs !== owned.ctimeNs || current.mtimeNs !== owned.mtimeNs || realpathSync(path) !== path)
        throw new Error("Connected Mini prior activity changed during its exact read-only selection.");
      return new BrainActivityLedger(brainDirectory, brainId, path, database);
    } catch (error) {
      database.close();
      throw error;
    }
  }

  static async open(brainDirectory: string, brainId: string): Promise<BrainActivityLedger> {
    if (!SAFE_BRAIN_ID.test(brainId)) throw new Error("Invalid brain activity identity.");
    const directory = this.directory(brainDirectory);
    const path = this.databasePath(brainDirectory);
    await mkdir(directory, { recursive: true });
    await withPathLock(path, async () => {
      if (!await pathExists(path)) {
        await this.writeAtomic(brainDirectory, brainId, [], [], false);
      }
      const probe = openDatabase(path, brainId);
      probe.close();
    });
    return new BrainActivityLedger(brainDirectory, brainId, path, openDatabase(path, brainId));
  }

  static async clone(
    sourceBrainDirectory: string,
    targetBrainDirectory: string,
    sourceBrainId: string,
    targetBrainId: string
  ): Promise<void> {
    const source = await this.open(sourceBrainDirectory, sourceBrainId);
    try {
      source.integrity();
    } finally {
      source.close();
    }
    const targetDirectory = this.directory(targetBrainDirectory);
    const targetPath = this.databasePath(targetBrainDirectory);
    await mkdir(targetDirectory, { recursive: true });
    await withPathLock(targetPath, async () => {
      if (await pathExists(targetPath)) {
        throw new Error("Target brain activity ledger already exists.");
      }
      const temporary = join(
        targetDirectory,
        `.ledger.${randomBytes(12).toString("hex")}.sqlite3.tmp`
      );
      try {
        await copyFile(this.databasePath(sourceBrainDirectory), temporary);
        const database = openDatabase(temporary, sourceBrainId);
        try {
          database.prepare("UPDATE meta SET value=? WHERE key='brainId'").run(targetBrainId);
        } finally {
          database.close();
        }
        // Windows FlushFileBuffers requires a writable handle for fsync.
        const handle = await openFile(temporary, "r+");
        try {
          await handle.sync();
        } finally {
          await handle.close();
        }
        await rename(temporary, targetPath);
      } finally {
        await Promise.all([
          rm(temporary, { force: true }),
          rm(`${temporary}-journal`, { force: true })
        ]);
      }
    });
    const cloned = await this.open(targetBrainDirectory, targetBrainId);
    try {
      cloned.integrity();
    } finally {
      cloned.close();
    }
  }

  static async replace(
    brainDirectory: string,
    brainId: string,
    journals: JournalEntry[],
    sources: TrainingSource[]
  ): Promise<void> {
    if (!SAFE_BRAIN_ID.test(brainId)) throw new Error("Invalid brain activity identity.");
    await mkdir(this.directory(brainDirectory), { recursive: true });
    const path = this.databasePath(brainDirectory);
    await withPathLock(path, () =>
      this.writeAtomic(brainDirectory, brainId, journals, sources, true)
    );
  }

  static async project(
    sourceBrainDirectory: string,
    targetBrainDirectory: string,
    sourceBrainId: string,
    targetBrainId: string,
    transformJournal: (entry: JournalEntry) => JournalEntry | undefined,
    transformSource: (source: TrainingSource) => TrainingSource
  ): Promise<BrainActivityLedgerSummary> {
    const source = await this.open(sourceBrainDirectory, sourceBrainId);
    await this.replace(targetBrainDirectory, targetBrainId, [], []);
    const target = await this.open(targetBrainDirectory, targetBrainId);
    try {
      source.integrity();
      const journalBatch: JournalEntry[] = [];
      for (const entry of source.journals()) {
        const projected = transformJournal(entry);
        if (projected) journalBatch.push(projected);
        if (journalBatch.length >= 100) {
          target.appendJournals(journalBatch.splice(0));
        }
      }
      if (journalBatch.length) target.appendJournals(journalBatch);
      const sourceBatch: TrainingSource[] = [];
      for (const entry of source.trainingSources()) {
        sourceBatch.push(transformSource(entry));
        if (sourceBatch.length >= 100) {
          target.upsertTrainingSources(sourceBatch.splice(0));
        }
      }
      if (sourceBatch.length) target.upsertTrainingSources(sourceBatch);
      return target.integrity();
    } finally {
      source.close();
      target.close();
    }
  }

  private static async writeAtomic(
    brainDirectory: string,
    brainId: string,
    journals: JournalEntry[],
    sources: TrainingSource[],
    replaceExisting: boolean
  ): Promise<void> {
    const directory = this.directory(brainDirectory);
    const path = this.databasePath(brainDirectory);
    const nonce = randomBytes(12).toString("hex");
    const temporary = join(directory, `.ledger.${nonce}.sqlite3.tmp`);
    const backup = join(directory, `.ledger.${nonce}.sqlite3.bak`);
    let database: DatabaseSync | undefined;
    let movedExisting = false;
    let promoted = false;
    try {
      database = createDatabase(temporary, brainId);
      const ledger = new BrainActivityLedger(brainDirectory, brainId, temporary, database);
      ledger.appendJournals(journals);
      ledger.upsertTrainingSources(sources);
      ledger.integrity();
      ledger.close();
      database = undefined;
      const handle = await openFile(temporary, "r+");
      try {
        await handle.sync();
      } finally {
        await handle.close();
      }
      if (await pathExists(path)) {
        if (!replaceExisting) return;
        await rename(path, backup);
        movedExisting = true;
      }
      try {
        await rename(temporary, path);
        promoted = true;
      } catch (error) {
        if (movedExisting) await rename(backup, path).catch(() => undefined);
        throw error;
      }
      if (movedExisting) {
        await rm(backup, { force: true });
        movedExisting = false;
      }
    } finally {
      try {
        database?.close();
      } catch {
        // Best effort while unwinding a failed database initialization.
      }
      await Promise.all([
        rm(temporary, { force: true }),
        rm(`${temporary}-journal`, { force: true })
      ]);
      if (!promoted && movedExisting && await pathExists(backup)) {
        await rename(backup, path).catch(() => undefined);
      }
    }
  }

  close(): void {
    this.database.close();
  }

  getSummary(): BrainActivityLedgerSummary {
    return summary(this.database, this.brainId);
  }

  private activityWrite<T>(use: () => T): T {
    this.database.exec("BEGIN IMMEDIATE");
    try {
      const result = use();
      this.database.exec("COMMIT");
      return result;
    } catch (error) {
      this.database.exec("ROLLBACK");
      throw error;
    }
  }

  appendJournals(values: JournalEntry[]): BrainActivityLedgerSummary {
    if (!values.length) return this.getSummary();
    const entries = values.map(normalizeJournal);
    return this.activityWrite(() => this.appendJournalsInTransaction(entries));
  }

  private appendJournalsInTransaction(entries: JournalEntry[]): BrainActivityLedgerSummary {
    const current = this.getSummary();
    let sequence = current.journalHeadSequence;
    let previous = current.journalHeadSha256;
    let inserted = 0;
    const existing = this.database.prepare(
      "SELECT payload_sha256 FROM journal_entries WHERE entry_id=?"
    );
    const insert = this.database.prepare(`
      INSERT INTO journal_entries(
        sequence,entry_id,created_at,journal_kind,summary,lineage_marker,
        payload_json,payload_sha256,previous_sha256,row_sha256
      ) VALUES(?,?,?,?,?,?,?,?,?,?)
    `);
    const updateMeta = this.database.prepare("UPDATE meta SET value=? WHERE key=?");
    const hasCleanupTombstones = Boolean(this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='journal_cleanup_tombstones'").get());
    for (const entry of entries) {
      if (hasCleanupTombstones && this.database.prepare("SELECT 1 FROM journal_cleanup_tombstones WHERE entry_id=?").get(entry.id)) continue;
      const payloadJson = JSON.stringify(entry);
      const payloadSha256 = sha256(payloadJson);
      const prior = existing.get(entry.id) as { payload_sha256?: string } | undefined;
      if (prior) {
        if (prior.payload_sha256 !== payloadSha256) {
          throw new Error("Brain activity journal idempotency conflict.");
        }
        continue;
      }
      sequence += 1;
      const marker = entry.kind === "fork"
        ? "fork"
        : /^Imported from /i.test(entry.summary)
          ? "import"
          : "";
      const base: Omit<JournalRow, "row_sha256"> = {
        sequence,
        entry_id: entry.id,
        created_at: entry.createdAt,
        journal_kind: entry.kind,
        summary: entry.summary,
        lineage_marker: marker,
        payload_json: payloadJson,
        payload_sha256: payloadSha256,
        previous_sha256: previous
      };
      const digest = journalRowHash(base);
      insert.run(
        sequence,
        entry.id,
        entry.createdAt,
        entry.kind,
        entry.summary,
        marker,
        payloadJson,
        payloadSha256,
        previous,
        digest
      );
      previous = digest;
      inserted += 1;
    }
    if (inserted) {
      updateMeta.run(String(current.journalCount + inserted), "journalCount");
      updateMeta.run(String(sequence), "journalHeadSequence");
      updateMeta.run(previous, "journalHeadSha256");
    }
    return this.getSummary();
  }

  upsertTrainingSources(values: TrainingSource[]): BrainActivityLedgerSummary {
    if (!values.length) return this.getSummary();
    const sources = values.map(normalizeSource);
    return this.activityWrite(() => this.upsertTrainingSourcesInTransaction(sources));
  }

  private upsertTrainingSourcesInTransaction(sources: TrainingSource[]): BrainActivityLedgerSummary {
    const current = this.getSummary();
    let sequence = current.trainingSourceHeadSequence;
    let previous = current.trainingSourceHeadSha256;
    let sourceCount = current.trainingSourceCount;
    let versionCount = current.trainingSourceVersionCount;
    const totals = {
      trainingSourceBytes: current.trainingSourceBytes,
      learnedIdeas: current.learnedIdeas,
      learnedConcepts: current.learnedConcepts,
      learnedSynapses: current.learnedSynapses,
      learnedRecords: current.learnedRecords,
      learnedParameterSteps: current.learnedParameterSteps,
      parametersChangedSources: current.parametersChangedSources
    };
    const existing = this.database.prepare(
      "SELECT * FROM training_source_current WHERE source_id=?"
    );
    const insertVersion = this.database.prepare(`
      INSERT INTO training_source_versions(
        sequence,source_id,imported_at,source_name,content_hash,learned_records,
        payload_json,payload_sha256,previous_sha256,row_sha256
      ) VALUES(?,?,?,?,?,?,?,?,?,?)
    `);
    const upsertCurrent = this.database.prepare(`
      INSERT INTO training_source_current(
        source_id,sequence,imported_at,source_name,content_hash,evidence_fingerprint,learned_records,
        bytes,learned_ideas,learned_concepts,learned_synapses,parameter_steps,
        parameters_changed,payload_json,payload_sha256,previous_sha256,row_sha256
      ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
      ON CONFLICT(source_id) DO UPDATE SET
        sequence=excluded.sequence,
        imported_at=excluded.imported_at,
        source_name=excluded.source_name,
        content_hash=excluded.content_hash,
        evidence_fingerprint=excluded.evidence_fingerprint,
        learned_records=excluded.learned_records,
        bytes=excluded.bytes,
        learned_ideas=excluded.learned_ideas,
        learned_concepts=excluded.learned_concepts,
        learned_synapses=excluded.learned_synapses,
        parameter_steps=excluded.parameter_steps,
        parameters_changed=excluded.parameters_changed,
        payload_json=excluded.payload_json,
        payload_sha256=excluded.payload_sha256,
        previous_sha256=excluded.previous_sha256,
        row_sha256=excluded.row_sha256
    `);
    const updateMeta = this.database.prepare("UPDATE meta SET value=? WHERE key=?");
    for (const source of sources) {
      const payloadJson = JSON.stringify(source);
      const payloadSha256 = sha256(payloadJson);
      const prior = existing.get(source.id) as CurrentSourceRow | undefined;
      if (prior?.payload_sha256 === payloadSha256) continue;
      const valuesByField = {
        trainingSourceBytes: source.bytes,
        learnedIdeas: source.learnedIdeas,
        learnedConcepts: source.learnedConcepts,
        learnedSynapses: source.learnedSynapses,
        learnedRecords: source.learnedRecords ?? 0,
        learnedParameterSteps: source.learnedParameterSteps ?? 0,
        parametersChangedSources: source.parametersChanged ? 1 : 0
      };
      const priorByField = {
        trainingSourceBytes: Number(prior?.bytes ?? 0),
        learnedIdeas: Number(prior?.learned_ideas ?? 0),
        learnedConcepts: Number(prior?.learned_concepts ?? 0),
        learnedSynapses: Number(prior?.learned_synapses ?? 0),
        learnedRecords: Number(prior?.learned_records ?? 0),
        learnedParameterSteps: Number(prior?.parameter_steps ?? 0),
        parametersChangedSources: Number(prior?.parameters_changed ?? 0)
      };
      for (const key of Object.keys(totals) as Array<keyof typeof totals>) {
        totals[key] = checkedAdd(
          totals[key] - priorByField[key],
          valuesByField[key],
          key
        );
      }
      sequence += 1;
      versionCount += 1;
      if (!prior) sourceCount += 1;
      const base: Omit<SourceRow, "row_sha256"> = {
        sequence,
        source_id: source.id,
        imported_at: source.importedAt,
        source_name: source.name,
        content_hash: source.contentHash ?? null,
        learned_records: source.learnedRecords ?? 0,
        payload_json: payloadJson,
        payload_sha256: payloadSha256,
        previous_sha256: previous
      };
      const digest = sourceRowHash(base);
      insertVersion.run(
        sequence,
        source.id,
        source.importedAt,
        source.name,
        source.contentHash ?? null,
        source.learnedRecords ?? 0,
        payloadJson,
        payloadSha256,
        previous,
        digest
      );
      upsertCurrent.run(
        source.id,
        sequence,
        source.importedAt,
        source.name,
        source.contentHash ?? null,
        trainingSourceEvidenceFingerprint(source),
        source.learnedRecords ?? 0,
        source.bytes,
        source.learnedIdeas,
        source.learnedConcepts,
        source.learnedSynapses,
        source.learnedParameterSteps ?? 0,
        source.parametersChanged ? 1 : 0,
        payloadJson,
        payloadSha256,
        previous,
        digest
      );
      previous = digest;
    }
    updateMeta.run(String(sourceCount), "trainingSourceCount");
    updateMeta.run(String(versionCount), "trainingSourceVersionCount");
    updateMeta.run(String(sequence), "trainingSourceHeadSequence");
    updateMeta.run(previous, "trainingSourceHeadSha256");
    for (const [key, value] of Object.entries(totals)) {
      updateMeta.run(String(value), key);
    }
    return this.getSummary();
  }

  /** A new manifest must not silently write over another transaction's source. */
  private requireConnectedMiniFileContentOwner(kind: ConnectedMiniFileKind, contentHash: string, sourceId: string,
    previousEpochSourceId?: string, preparedPlugin?: ConnectedMiniParserSourceIdentity): void {
    const label = kind === "image" ? "image" : connectedMiniFileEncodeProfiles[kind].label;
    if (![contentHash, sourceId].every(value => /^[a-f0-9]{64}$/.test(value))) throw new Error(`Invalid Connected Mini ${label} source identity.`);
    if (previousEpochSourceId !== undefined) {
      const previous = /^[a-f0-9]{64}$/.test(previousEpochSourceId) && this.trainingSourceById(previousEpochSourceId);
      if (!previous || previous.id === sourceId || previous.contentHash !== contentHash || previous.kind !== kind || previous.policy !== "encode" ||
          previous.parserBindingSha256 !== preparedPlugin?.parserBindingSha256 ||
          !isDeepStrictEqual(previous.parserExecution, preparedPlugin?.parserExecution))
        throw new Error(`Connected Mini ${label} later pass has no exact projected previous pass.`);
      return;
    }
    for (const prior of this.connectedMiniContentSources(contentHash, sourceId)) {
      if (!prior || !this.isConnectedMiniWebQuarantinePair(prior))
        throw new Error(`Connected Mini ${label} content already belongs to a different training transaction.`);
    }
  }

  requireConnectedMiniFileUnprojected(kind: ConnectedMiniFileKind, contentHash: string, sourceId: string, journalId: string,
    previousEpochSourceId?: string, preparedPlugin?: ConnectedMiniParserSourceIdentity): void {
    this.requireConnectedMiniFileContentOwner(kind, contentHash, sourceId, previousEpochSourceId, preparedPlugin);
    this.requireConnectedMiniUnprojected(sourceId, journalId, kind === "image" ? "image" : connectedMiniFileEncodeProfiles[kind].label);
  }

  requireConnectedMiniTeachUnprojected(sourceId: string): void {
    if (!/^teach-[a-f0-9]{48}$/.test(sourceId)) throw new Error("Connected Mini Teach host identity is invalid.");
    this.requireConnectedMiniUnprojected(sourceId, sourceId, "Teach");
  }

  private requireConnectedMiniUnprojected(sourceId: string, journalId: string, label: string): void {
    if (this.database.prepare("SELECT 1 FROM training_source_versions WHERE source_id=? LIMIT 1").get(sourceId) ||
        this.database.prepare("SELECT 1 FROM training_source_current WHERE source_id=?").get(sourceId) ||
        this.database.prepare("SELECT 1 FROM journal_entries WHERE entry_id=?").get(journalId) ||
        this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='journal_cleanup_tombstones'").get() &&
          this.database.prepare("SELECT 1 FROM journal_cleanup_tombstones WHERE entry_id=?").get(journalId)) {
      throw new Error(`Connected Mini ${label} host history exists without the original selected native receipt.`);
    }
  }

  commitConnectedMiniTeachFact(rawSource: TrainingSource, rawJournal: JournalEntry, requireCurrent: () => void): BrainActivityLedgerSummary {
    const source = normalizeSource(rawSource), journal = normalizeJournal(rawJournal);
    if (!/^teach-[a-f0-9]{48}$/.test(source.id) || journal.id !== source.id || source.name !== "Taught fact" || source.kind !== "text" ||
        source.rawTextRetained || source.rawText !== undefined || source.path !== undefined || source.blobHash !== undefined ||
        source.parserBindingSha256 !== undefined || source.parserExecution !== undefined || source.policy !== undefined ||
        source.bytes < 1 || source.bytes > 2000 || !source.contentHash || !/^[a-f0-9]{64}$/.test(source.contentHash) ||
        typeof source.learnedParameterSteps !== "number" || source.learnedParameterSteps < 1 || source.learnedParameterSteps > source.bytes + 1 ||
        source.parametersChanged !== true || journal.kind !== "learning" || journal.createdAt !== source.importedAt) {
      throw new Error("Connected Mini Teach requires one hash-only source and journal pair.");
    }
    // An explicit new Teach request can reinforce a known fact. Only the same
    // owner-derived request identity is idempotent, not every equal digest.
    return this.commitConnectedMiniActivityPair(source, journal, "Teach", requireCurrent);
  }

  commitConnectedMiniWebQuarantine(rawSource: TrainingSource, rawJournal: JournalEntry, requireCurrent: () => void): BrainActivityLedgerSummary {
    const source = normalizeSource(rawSource), journal = normalizeJournal(rawJournal);
    if (Object.entries(rawSource).some(([key, value]) => value !== undefined && !CONNECTED_MINI_QUARANTINE_FIELDS.has(key)) ||
        !connectedMiniQuarantineSource(source, this.brainId) || !connectedMiniQuarantineJournal(source, journal) ||
        Buffer.byteLength(JSON.stringify(source), "utf8") > CONNECTED_MINI_SOURCE_PROOF_BYTES)
      throw new Error("Connected Mini web quarantine requires its exact same-owner host-only archive and zero-work journal pair.");
    return this.commitConnectedMiniActivityPair(source, journal, "web quarantine", requireCurrent);
  }

  commitConnectedMiniParserNoAssets(rawSource: TrainingSource, rawJournal: JournalEntry, requireCurrent: () => void,
    recovery = false): BrainActivityLedgerSummary {
    const source = normalizeSource(rawSource), journal = normalizeJournal(rawJournal);
    checkedConnectedMiniEmptyMediaParser(source.parserExecution, source.contentHash, source.bytes);
    if (source.kind !== "archive" || source.policy !== "encode" || source.blobHash !== undefined ||
        source.rawTextRetained || source.rawText !== undefined || !source.parserBindingSha256 ||
        !/^[a-f0-9]{64}$/.test(source.id) || journal.id !== sha256(`${source.id}\0zero-assets-host-journal-v1`) ||
        source.learnedRecords !== 0 || source.learnedParameterSteps !== 0 || source.parametersChanged !== false ||
        source.learnedIdeas !== 0 || source.learnedConcepts !== 0 || source.learnedSynapses !== 0 ||
        journal.createdAt !== source.importedAt || journal.kind !== "learning")
      throw new Error("Connected Mini zero-asset parser host receipt cannot claim native learning.");
    if (recovery) {
      requireCurrent();
      this.requireExactConnectedMiniActivityPair(source, journal, "zero-assets parser");
      requireCurrent();
      return this.getSummary();
    }
    return this.commitConnectedMiniActivityPair(source, journal, "zero-assets parser", requireCurrent);
  }

  requireConnectedMiniParserMediaUnprojected(sourceId: string): void {
    if (!/^[a-f0-9]{64}$/.test(sourceId)) throw new Error("Connected Mini parser media activity needs its exact native source.");
    this.requireConnectedMiniUnprojected(sourceId, sha256(`${sourceId}\0plugin-media-host-journal-v1`), "parser media");
  }

  commitConnectedMiniParserMedia(rawSource: TrainingSource, rawJournal: JournalEntry,
    requireCurrent: () => void): BrainActivityLedgerSummary {
    const source = normalizeSource(rawSource), journal = normalizeJournal(rawJournal);
    const execution = source.parserExecution, records = source.learnedRecords, steps = source.learnedParameterSteps;
    if (source.kind !== "archive" || source.policy !== "encode" || source.rawTextRetained || source.rawText !== undefined || source.blobHash !== undefined ||
        !source.contentHash || !source.parserBindingSha256 || execution?.outputKind !== "media-assets" ||
        execution.abi !== "omni-runtime-record-stream-1" || execution.outputBytes < 1 ||
        execution.sourceSha256 !== source.contentHash || execution.sourceBytes !== source.bytes ||
        typeof records !== "number" || records < 1 || execution.outputAssets !== records || execution.outputRecords !== records ||
        typeof steps !== "number" || steps < records || source.parametersChanged !== true ||
        source.learnedIdeas !== 0 || source.learnedConcepts !== 0 || source.learnedSynapses !== 0 ||
        !/^[a-f0-9]{64}$/.test(source.id) || journal.id !== sha256(`${source.id}\0plugin-media-host-journal-v1`) ||
        journal.createdAt !== source.importedAt || journal.kind !== "learning")
      throw new Error("Connected Mini parser media activity requires the original archive source and exact native work.");
    return this.commitConnectedMiniActivityPair(source, journal, "parser media", requireCurrent);
  }

  commitConnectedMiniImageIngest(rawSource: TrainingSource, rawJournal: JournalEntry, requireCurrent: () => void, previousEpochSourceId?: string): BrainActivityLedgerSummary {
    return this.commitConnectedMiniFileIngest("image", rawSource, rawJournal, requireCurrent, previousEpochSourceId);
  }

  commitConnectedMiniAudioIngest(rawSource: TrainingSource, rawJournal: JournalEntry, requireCurrent: () => void, previousEpochSourceId?: string): BrainActivityLedgerSummary {
    return this.commitConnectedMiniFileIngest("audio", rawSource, rawJournal, requireCurrent, previousEpochSourceId);
  }

  commitConnectedMiniVideoIngest(rawSource: TrainingSource, rawJournal: JournalEntry, requireCurrent: () => void, previousEpochSourceId?: string): BrainActivityLedgerSummary {
    return this.commitConnectedMiniFileIngest("video", rawSource, rawJournal, requireCurrent, previousEpochSourceId);
  }

  commitConnectedMiniTextIngest(rawSource: TrainingSource, rawJournal: JournalEntry, requireCurrent: () => void, previousEpochSourceId?: string): BrainActivityLedgerSummary {
    return this.commitConnectedMiniFileIngest("text", rawSource, rawJournal, requireCurrent, previousEpochSourceId);
  }

  commitConnectedMiniCsvIngest(rawSource: TrainingSource, rawJournal: JournalEntry, normalizedBytes: number,
    requireCurrent: () => void, previousEpochSourceId?: string): BrainActivityLedgerSummary {
    checkedConnectedMiniCsvCoverage({ sourceBytes: rawSource.bytes, normalizedBytes, records: rawSource.learnedRecords,
      windows: rawSource.learnedParameterSteps }, rawSource.bytes);
    return this.commitConnectedMiniFileIngest("csv", rawSource, rawJournal, requireCurrent, previousEpochSourceId);
  }

  commitConnectedMiniJsonlIngest(rawSource: TrainingSource, rawJournal: JournalEntry, coverage: ConnectedMiniJsonlReceipt,
    requireCurrent: () => void, previousEpochSourceId?: string): BrainActivityLedgerSummary {
    return this.commitConnectedMiniDialogueIngest("json", rawSource, rawJournal, coverage, requireCurrent, previousEpochSourceId);
  }

  commitConnectedMiniParquetIngest(rawSource: TrainingSource, rawJournal: JournalEntry, coverage: ConnectedMiniJsonlReceipt,
    requireCurrent: () => void, previousEpochSourceId?: string): BrainActivityLedgerSummary {
    return this.commitConnectedMiniDialogueIngest("parquet", rawSource, rawJournal, coverage, requireCurrent, previousEpochSourceId);
  }

  commitConnectedMiniArrowIngest(rawSource: TrainingSource, rawJournal: JournalEntry, coverage: ConnectedMiniJsonlReceipt,
    requireCurrent: () => void, previousEpochSourceId?: string): BrainActivityLedgerSummary {
    return this.commitConnectedMiniDialogueIngest("arrow", rawSource, rawJournal, coverage, requireCurrent, previousEpochSourceId);
  }

  commitConnectedMiniPdfIngest(rawSource: TrainingSource, rawJournal: JournalEntry, coverage: ConnectedMiniTextReceipt,
    requireCurrent: () => void, previousEpochSourceId?: string): BrainActivityLedgerSummary {
    const reviewed = checkedConnectedMiniPdfCoverage({ ...coverage }, rawSource.bytes);
    if (!isConnectedMiniPdfName(rawSource.name) || rawSource.learnedRecords !== reviewed.records || rawSource.learnedParameterSteps !== reviewed.windows)
      throw new Error("Connected Mini PDF activity does not match the original pages and native optimizer updates.");
    return this.commitConnectedMiniFileIngest("pdf", rawSource, rawJournal, requireCurrent, previousEpochSourceId);
  }

  commitConnectedMiniSqliteIngest(rawSource: TrainingSource, rawJournal: JournalEntry, coverage: ConnectedMiniTextReceipt,
    requireCurrent: () => void, previousEpochSourceId?: string): BrainActivityLedgerSummary {
    const reviewed = checkedConnectedMiniSqliteCoverage({ ...coverage }, rawSource.bytes);
    if (!isConnectedMiniSqliteName(rawSource.name) || rawSource.learnedRecords !== reviewed.records || rawSource.learnedParameterSteps !== reviewed.windows)
      throw new Error("Connected Mini SQLite activity does not match the original rows and native optimizer updates.");
    return this.commitConnectedMiniFileIngest("sqlite", rawSource, rawJournal, requireCurrent, previousEpochSourceId);
  }

  commitConnectedMiniAliasIngest(rawSource: TrainingSource, rawJournal: JournalEntry, coverage: ConnectedMiniTextReceipt | undefined,
    alias: ConnectedMiniParserAlias, requireCurrent: () => void, previousEpochSourceId?: string): BrainActivityLedgerSummary {
    const kind = rawSource.kind;
    if (!isConnectedMiniDocumentKind(kind) && kind !== "image" && kind !== "audio" && kind !== "video")
      throw new Error("Connected Mini alias activity requires the exact native document kind.");
    const checked = checkedConnectedMiniParserAlias(alias, kind);
    if (kind === "image" || kind === "audio" || kind === "video") {
      if (coverage !== undefined) throw new Error("Connected Mini media alias must preserve its native modality receipt.");
      return this.commitConnectedMiniFileIngest(kind, rawSource, rawJournal, requireCurrent, previousEpochSourceId, checked);
    }
    const validate = kind === "text" ? checkedConnectedMiniTextCoverage : kind === "csv" ? checkedConnectedMiniCsvCoverage
      : kind === "pdf" ? checkedConnectedMiniPdfCoverage : kind === "sqlite" ? checkedConnectedMiniSqliteCoverage : kind === "json" ? checkedConnectedMiniJsonlCoverage
        : kind === "arrow" ? checkedConnectedMiniArrowCoverage : checkedConnectedMiniParquetCoverage;
    const reviewed = validate({ ...coverage }, rawSource.bytes);
    const pairs = "dialoguePairs" in reviewed ? reviewed.dialoguePairs : 0;
    const steps = typeof pairs === "number" ? reviewed.windows + pairs : NaN;
    if (!Number.isSafeInteger(steps) || rawSource.learnedRecords !== reviewed.records || rawSource.learnedParameterSteps !== steps)
      throw new Error("Connected Mini alias activity differs from its original rows and native updates.");
    return this.commitConnectedMiniFileIngest(kind, rawSource, rawJournal, requireCurrent, previousEpochSourceId, checked);
  }

  private commitConnectedMiniDialogueIngest(kind: "json" | "parquet" | "arrow", rawSource: TrainingSource, rawJournal: JournalEntry,
    coverage: ConnectedMiniJsonlReceipt, requireCurrent: () => void, previousEpochSourceId?: string): BrainActivityLedgerSummary {
    const preparedPlugin = kind === "json" && (rawSource.parserBindingSha256 !== undefined || rawSource.parserExecution !== undefined)
      ? checkedConnectedMiniPreparedJsonl({ parserBindingSha256: rawSource.parserBindingSha256, parserExecution: rawSource.parserExecution },
          rawSource.contentHash, rawSource.bytes) : undefined;
    const check = kind === "parquet" ? checkedConnectedMiniParquetCoverage : kind === "arrow" ? checkedConnectedMiniArrowCoverage : checkedConnectedMiniJsonlCoverage;
    const supportedName = kind === "parquet" ? isConnectedMiniParquetName : kind === "arrow" ? isConnectedMiniArrowName : isConnectedMiniJsonlName;
    const reviewed = kind === "json" && !preparedPlugin && isSftFilename(rawSource.name) && coverage.windows === 0
      ? checkedConnectedMiniJsonlCoverage({ ...coverage }, rawSource.bytes, true)
      : check({ ...coverage }, preparedPlugin?.parserExecution.outputBytes ?? rawSource.bytes);
    if ((preparedPlugin ? preparedPlugin.parserExecution.outputRecords !== reviewed.records
      : !supportedName(rawSource.name)) || rawSource.learnedRecords !== reviewed.records ||
        rawSource.learnedParameterSteps !== reviewed.windows + reviewed.dialoguePairs)
      throw new Error(`Connected Mini ${connectedMiniFileEncodeProfiles[kind].label} activity does not match the original rows and native optimizer updates.`);
    return this.commitConnectedMiniFileIngest(kind, rawSource, rawJournal, requireCurrent, previousEpochSourceId, preparedPlugin);
  }

  /** One native file checkpoint projects exactly one source and learning
   * journal; they advance together, and a retry must observe the same pair. */
  private commitConnectedMiniFileIngest(kind: ConnectedMiniFileKind, rawSource: TrainingSource, rawJournal: JournalEntry,
    requireCurrent: () => void, previousEpochSourceId?: string, preparedPlugin?: ConnectedMiniParserSourceIdentity): BrainActivityLedgerSummary {
    const source = normalizeSource(rawSource), journal = normalizeJournal(rawJournal);
    const label = kind === "image" ? "image" : connectedMiniFileEncodeProfiles[kind].label;
    if (kind === "text") checkedConnectedMiniTextCoverage({ sourceBytes: source.bytes, records: source.learnedRecords,
      windows: source.learnedParameterSteps }, source.bytes);
    if (source.kind !== kind || source.policy !== "encode" || source.rawTextRetained || source.rawText !== undefined ||
        source.blobHash !== undefined || source.parserBindingSha256 !== preparedPlugin?.parserBindingSha256 ||
        !isDeepStrictEqual(source.parserExecution, preparedPlugin?.parserExecution) ||
        (!isConnectedMiniDocumentKind(kind) && source.learnedRecords !== 1) ||
        (kind === "image" ? source.learnedParameterSteps !== 1 : !(typeof source.learnedParameterSteps === "number" && source.learnedParameterSteps >= 1)) ||
        source.parametersChanged !== true ||
        source.bytes < 1 || !source.contentHash || journal.kind !== "learning" || journal.createdAt !== source.importedAt ||
        !/^[a-f0-9]{64}$/.test(journal.id)) throw new Error(`Connected Mini requires one exact encoded ${label} activity pair.`);
    const contentHash = source.contentHash;
    return this.commitConnectedMiniActivityPair(source, journal, label, requireCurrent, () => {
      this.requireConnectedMiniFileContentOwner(kind, contentHash, source.id, previousEpochSourceId, preparedPlugin);
    });
  }

  private commitConnectedMiniActivityPair(source: TrainingSource, journal: JournalEntry, label: string,
    requireCurrent: () => void, requireSourceOwner?: () => void): BrainActivityLedgerSummary {
    const sourceJson = JSON.stringify(source), journalJson = JSON.stringify(journal);
    return this.activityWrite(() => {
      requireCurrent();
      if (this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='journal_cleanup_tombstones'").get() &&
          this.database.prepare("SELECT 1 FROM journal_cleanup_tombstones WHERE entry_id=?").get(journal.id)) {
        throw new Error(`Connected Mini ${label} learning journal is excluded by current cleanup policy.`);
      }
      const priorSource = this.database.prepare(`SELECT sequence,payload_json=? AND payload_sha256=? AS same
        FROM training_source_current WHERE source_id=?`).get(sourceJson, sha256(sourceJson), source.id);
      const priorJournal = this.database.prepare(`SELECT payload_json=? AND payload_sha256=? AS same
        FROM journal_entries WHERE entry_id=?`).get(journalJson, sha256(journalJson), journal.id);
      if (Boolean(priorSource) !== Boolean(priorJournal) || priorSource && (priorSource.same !== 1 || priorJournal?.same !== 1)) {
        throw new Error(`Connected Mini ${label} activity conflicts with an existing or partial projection.`);
      }
      requireSourceOwner?.();
      if (priorSource) {
        const sequence = priorSource.sequence;
        if (typeof sequence !== "number" || !Number.isSafeInteger(sequence) || sequence < 1)
          throw new Error(`Connected Mini ${label} projection has an invalid source version.`);
        const version = this.database.prepare(`SELECT v.payload_json=? AND v.payload_sha256=? AND v.row_sha256=c.row_sha256 AS same
          FROM training_source_versions v JOIN training_source_current c USING(source_id,sequence) WHERE v.source_id=? AND v.sequence=?`)
          .get(sourceJson, sha256(sourceJson), source.id, sequence);
        if (version?.same !== 1 || !this.trainingSourceById(source.id) || !this.journalById(journal.id))
          throw new Error(`Connected Mini ${label} projection lost its exact activity rows.`);
      } else {
        if (this.database.prepare("SELECT 1 FROM training_source_versions WHERE source_id=? LIMIT 1").get(source.id))
          throw new Error(`Connected Mini ${label} projection conflicts with existing source history.`);
        this.upsertTrainingSourcesInTransaction([source]);
        this.appendJournalsInTransaction([journal]);
      }
      const summary = this.getSummary();
      requireCurrent();
      return summary;
    });
  }

  /** Source metadata only. Original files and learned training sources are
   * never traversed or deleted by chat cleanup. */
  unlearningInventory(beforeSequence?: number, limitValue = 80): {
    records: Array<{ id: string; logicalId: string; sha256: string; text: string; sequence: number }>; nextBeforeSequence?: number;
  } {
    const before = beforeSequence ?? Number.MAX_SAFE_INTEGER, limit = Math.max(1, Math.min(200, Math.floor(limitValue)));
    if (!Number.isSafeInteger(before) || before < 1) throw new Error("Journal cleanup cursor is invalid.");
    const rows = this.database.prepare("SELECT * FROM journal_entries WHERE sequence<? ORDER BY sequence DESC LIMIT ?")
      .all(before, limit) as unknown as JournalRow[];
    return { records: rows.reverse().map(row => { presentJournal(row); return { id: row.entry_id, logicalId: row.entry_id,
      sha256: row.payload_sha256, text: row.payload_json, sequence: row.sequence }; }),
      ...(rows.length ? { nextBeforeSequence: rows[0]!.sequence } : {}) };
  }
  unlearningMemoryBytes(): number {
    const row = this.database.prepare("SELECT COUNT(*) count,COALESCE(SUM(length(CAST(payload_json AS BLOB))),0) bytes FROM journal_entries")
      .get() as { count: number; bytes: number };
    return Number(row.bytes) * 12 + Number(row.count) * 2048 + 65536;
  }
  async applyUnlearning(selected: readonly { id: string; sha256: string }[], operationId: string,
    requireCurrent: () => Promise<void>): Promise<{ removedJournals: number; committed: true }> {
    if (!SAFE_ENTRY_ID.test(operationId) || selected.some(row => !SAFE_ENTRY_ID.test(row.id) || !/^[a-f0-9]{64}$/.test(row.sha256)) ||
        new Set(selected.map(row => row.id)).size !== selected.length) throw new Error("Journal cleanup needs exact source identities.");
    await requireCurrent(); this.integrity();
    this.database.exec("PRAGMA secure_delete=ON; BEGIN IMMEDIATE");
    try {
      const targets = new Map(selected.map(row => [row.id, row.sha256]));
      const rows = this.database.prepare("SELECT * FROM journal_entries ORDER BY sequence").all() as unknown as JournalRow[];
      for (const [id, hash] of targets) {
        const row = rows.find(value => value.entry_id === id);
        if (!row || row.payload_sha256 !== hash) throw new Error("Selected journal source changed before cleanup.");
      }
      this.database.exec("CREATE TABLE IF NOT EXISTS journal_cleanup_tombstones (entry_id TEXT PRIMARY KEY, operation_id TEXT NOT NULL, original_sha256 TEXT NOT NULL)");
      this.database.exec("DELETE FROM journal_entries"); let sequence = 0, previous = ZERO_HASH;
      const insert = this.database.prepare("INSERT INTO journal_entries VALUES(?,?,?,?,?,?,?,?,?,?)");
      for (const row of rows) {
        if (targets.has(row.entry_id)) continue;
        const base = { ...row, sequence: ++sequence, previous_sha256: previous }, digest = journalRowHash(base);
        insert.run(base.sequence, base.entry_id, base.created_at, base.journal_kind, base.summary, base.lineage_marker,
          base.payload_json, base.payload_sha256, base.previous_sha256, digest); previous = digest;
      }
      const update = this.database.prepare("UPDATE meta SET value=? WHERE key=?");
      update.run(String(sequence), "journalCount"); update.run(String(sequence), "journalHeadSequence"); update.run(previous, "journalHeadSha256");
      for (const row of selected) this.database.prepare("INSERT OR REPLACE INTO journal_cleanup_tombstones VALUES(?,?,?)")
        .run(row.id, operationId, row.sha256);
      this.database.exec("COMMIT");
    } catch (error) { this.database.exec("ROLLBACK"); throw error; }
    this.integrity(); return { removedJournals: selected.length, committed: true };
  }

  journalPage(cursor?: string, limitValue = 80): ActivityJournalPage {
    const state = this.getSummary();
    const limit = normalizedLimit(limitValue);
    const { beforeSequence, expectedFirstSha256 } = cursorValues(
      cursor,
      state.journalHeadSequence
    );
    const rows = this.database.prepare(`
      SELECT * FROM journal_entries
      WHERE sequence < ? ORDER BY sequence DESC LIMIT ?
    `).all(beforeSequence, limit + 1) as unknown as JournalRow[];
    if (cursor === undefined && rows[0] && (
      rows[0].sequence !== state.journalHeadSequence ||
      rows[0].row_sha256 !== state.journalHeadSha256
    )) {
      throw new Error("Brain activity journal head checksum failed.");
    }
    if (expectedFirstSha256 && rows[0]?.row_sha256 !== expectedFirstSha256) {
      throw new Error("Brain activity journal cursor checksum failed.");
    }
    for (let index = 0; index < rows.length - 1; index += 1) {
      if (
        rows[index]!.sequence !== rows[index + 1]!.sequence + 1 ||
        rows[index]!.previous_sha256 !== rows[index + 1]!.row_sha256
      ) {
        throw new Error("Brain activity journal page chain failed.");
      }
    }
    const selected = rows.slice(0, limit);
    const oldest = selected.at(-1);
    return {
      entries: selected.map(presentJournal).reverse(),
      totalEntries: state.journalCount,
      rowsRead: rows.length,
      ...(rows.length > limit && oldest
        ? { nextCursor: `${oldest.sequence}.${oldest.previous_sha256}` }
        : {})
    };
  }

  trainingSourcePage(cursor?: string, limitValue = 80): ActivityTrainingSourcePage {
    const state = this.getSummary();
    const limit = normalizedLimit(limitValue);
    const { beforeSequence, expectedFirstSha256 } = cursorValues(
      cursor,
      state.trainingSourceHeadSequence
    );
    const rows = this.database.prepare(`
      SELECT * FROM training_source_current
      WHERE sequence < ? ORDER BY sequence DESC LIMIT ?
    `).all(beforeSequence, limit + 1) as unknown as CurrentSourceRow[];
    if (cursor === undefined && rows[0] && (
      rows[0].sequence !== state.trainingSourceHeadSequence ||
      rows[0].row_sha256 !== state.trainingSourceHeadSha256
    )) {
      throw new Error("Brain activity training-source head checksum failed.");
    }
    if (expectedFirstSha256 && rows[0]?.row_sha256 !== expectedFirstSha256) {
      throw new Error("Brain activity training-source cursor checksum failed.");
    }
    const selected = rows.slice(0, limit);
    const oldest = selected.at(-1);
    const lookahead = rows[limit];
    return {
      entries: selected.map(presentSource).reverse(),
      totalEntries: state.trainingSourceCount,
      rowsRead: rows.length,
      ...(lookahead && oldest
        ? { nextCursor: `${oldest.sequence}.${lookahead.row_sha256}` }
        : {})
    };
  }

  /** Bounded one-row-at-a-time metadata; an oversized row cannot be treated as a verified archive. */
  private *connectedMiniContentSources(contentHash: string, exceptSourceId = ""): IterableIterator<TrainingSource | undefined> {
    const rows = this.database.prepare(`SELECT sequence,source_id,octet_length(payload_json) AS bytes
      FROM training_source_current WHERE content_hash=? AND source_id<>? ORDER BY sequence DESC`)
      .iterate(contentHash, exceptSourceId) as unknown as Iterable<{ source_id: string; sequence: number; bytes: number }>;
    const read = this.database.prepare(`SELECT * FROM training_source_current WHERE source_id=? AND sequence=?
      AND octet_length(payload_json) BETWEEN 2 AND ?`);
    for (const row of rows) {
      const selected = typeof row.source_id === "string" && Number.isSafeInteger(row.sequence) && Number.isSafeInteger(row.bytes) &&
        row.bytes >= 2 && row.bytes <= CONNECTED_MINI_SOURCE_PROOF_BYTES
        ? read.get(row.source_id, row.sequence, CONNECTED_MINI_SOURCE_PROOF_BYTES) as CurrentSourceRow | undefined : undefined;
      yield selected ? presentSource(selected).source : undefined;
    }
  }

  private isConnectedMiniWebQuarantinePair(source: TrainingSource): boolean {
    if (!connectedMiniQuarantineSource(source, this.brainId)) return false;
    const row = this.database.prepare("SELECT * FROM journal_entries WHERE entry_id=? AND octet_length(payload_json) BETWEEN 2 AND ?")
      .get(connectedMiniQuarantineJournalId(source), CONNECTED_MINI_SOURCE_PROOF_BYTES) as JournalRow | undefined;
    if (!row) return false;
    const journal = presentJournal(row).entry;
    if (!connectedMiniQuarantineJournal(source, journal)) return false;
    this.requireExactConnectedMiniActivityPair(source, journal, "web quarantine");
    return true;
  }

  connectedMiniPriorFileSource(contentHash: string, sourceId?: string): TrainingSource | undefined {
    if (!/^[a-f0-9]{64}$/.test(contentHash) || sourceId !== undefined && !/^[a-f0-9]{64}$/.test(sourceId))
      throw new Error("Invalid Connected Mini prior file proof.");
    if (sourceId !== undefined) {
      const source = this.trainingSourceById(sourceId);
      return source?.contentHash === contentHash && connectedMiniEncodedFileSource(source) ? source : undefined;
    }
    for (const source of this.connectedMiniContentSources(contentHash)) {
      if (!source) return undefined;
      if (connectedMiniEncodedFileSource(source)) return source;
      if (!this.isConnectedMiniWebQuarantinePair(source)) return undefined;
    }
    return undefined;
  }

  requireConnectedMiniPriorFilePair(rawSource: TrainingSource, rawJournal: JournalEntry): void {
    this.requireExactConnectedMiniActivityPair(rawSource, rawJournal, "prior native file");
  }

  private requireExactConnectedMiniActivityPair(rawSource: TrainingSource, rawJournal: JournalEntry, label: string): void {
    const source = normalizeSource(rawSource), journal = normalizeJournal(rawJournal);
    const sourceJson = JSON.stringify(source), journalJson = JSON.stringify(journal);
    const sourceSha = sha256(sourceJson), journalSha = sha256(journalJson);
    const selectedSource = this.database.prepare(`SELECT 1 FROM training_source_current c JOIN training_source_versions v USING(source_id,sequence)
      WHERE c.source_id=? AND c.payload_json=? AND c.payload_sha256=? AND v.payload_json=c.payload_json
      AND v.payload_sha256=c.payload_sha256 AND v.row_sha256=c.row_sha256`).get(source.id, sourceJson, sourceSha);
    const selectedJournal = this.database.prepare("SELECT 1 FROM journal_entries WHERE entry_id=? AND payload_json=? AND payload_sha256=?")
      .get(journal.id, journalJson, journalSha);
    if (!selectedSource || !selectedJournal || !this.trainingSourceById(source.id) || !this.journalById(journal.id) ||
        this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='journal_cleanup_tombstones'").get() &&
        this.database.prepare("SELECT 1 FROM journal_cleanup_tombstones WHERE entry_id=? LIMIT 1").get(journal.id))
      throw new Error(`Connected Mini ${label} lost its exact eligible activity source and journal pair.`);
  }

  journalById(id: string): JournalEntry | undefined {
    if (!SAFE_ENTRY_ID.test(id)) throw new Error("Invalid journal entry id.");
    const row = this.database.prepare(
      "SELECT * FROM journal_entries WHERE entry_id=?"
    ).get(id) as JournalRow | undefined;
    return row ? presentJournal(row).entry : undefined;
  }

  trainingSourceById(id: string): TrainingSource | undefined {
    if (!SAFE_ENTRY_ID.test(id)) throw new Error("Invalid training source id.");
    const row = this.database.prepare(
      "SELECT * FROM training_source_current WHERE source_id=?"
    ).get(id) as CurrentSourceRow | undefined;
    return row ? presentSource(row).source : undefined;
  }

  trainingSourceByContentHash(
    contentHash: string,
    parserBindingSha256?: string
  ): TrainingSource | undefined {
    if (!/^[a-f0-9]{64}$/i.test(contentHash)) return undefined;
    if (parserBindingSha256 !== undefined && !/^[a-f0-9]{64}$/.test(parserBindingSha256)) return undefined;
    const rows = this.database.prepare(`
      SELECT * FROM training_source_current
      WHERE content_hash=? ORDER BY sequence DESC
    `).all(contentHash.toLocaleLowerCase()) as unknown as CurrentSourceRow[];
    for (const row of rows) {
      const source = presentSource(row).source;
      if (parserBindingSha256 === undefined || source.parserBindingSha256 === parserBindingSha256) return source;
    }
    return undefined;
  }

  trainingSourceByFingerprint(fingerprint: string): TrainingSource | undefined {
    if (!/^(?:content|blob|metadata):[a-f0-9]{64}$/i.test(fingerprint)) {
      throw new Error("Invalid training source fingerprint.");
    }
    const row = this.database.prepare(`
      SELECT * FROM training_source_current
      WHERE evidence_fingerprint=? LIMIT 1
    `).get(fingerprint.toLocaleLowerCase()) as CurrentSourceRow | undefined;
    return row ? presentSource(row).source : undefined;
  }

  latestLineageJournal(): JournalEntry | undefined {
    const row = this.database.prepare(`
      SELECT * FROM journal_entries
      WHERE lineage_marker IN ('fork','import')
      ORDER BY sequence DESC LIMIT 1
    `).get() as JournalRow | undefined;
    return row ? presentJournal(row).entry : undefined;
  }

  *journals(): IterableIterator<JournalEntry> {
    const rows = this.database.prepare(
      "SELECT * FROM journal_entries ORDER BY sequence"
    ).iterate() as unknown as Iterable<JournalRow>;
    for (const row of rows) yield presentJournal(row).entry;
  }

  *trainingSources(): IterableIterator<TrainingSource> {
    const rows = this.database.prepare(
      "SELECT * FROM training_source_current ORDER BY sequence"
    ).iterate() as unknown as Iterable<CurrentSourceRow>;
    for (const row of rows) yield presentSource(row).source;
  }

  integrity(): BrainActivityLedgerSummary {
    const quick = this.database.prepare("PRAGMA quick_check").get() as
      { quick_check?: string } | undefined;
    if (quick?.quick_check !== "ok") {
      throw new Error("Brain activity SQLite integrity failed.");
    }
    const journals = this.database.prepare(
      "SELECT * FROM journal_entries ORDER BY sequence"
    ).iterate() as unknown as Iterable<JournalRow>;
    let journalPrevious = ZERO_HASH;
    let journalCount = 0;
    for (const row of journals) {
      journalCount += 1;
      if (row.sequence !== journalCount || row.previous_sha256 !== journalPrevious) {
        throw new Error("Brain activity journal hash chain failed.");
      }
      presentJournal(row);
      journalPrevious = row.row_sha256;
    }
    const versions = this.database.prepare(
      "SELECT * FROM training_source_versions ORDER BY sequence"
    ).iterate() as unknown as Iterable<SourceRow>;
    let sourcePrevious = ZERO_HASH;
    let sourceVersionCount = 0;
    for (const row of versions) {
      sourceVersionCount += 1;
      if (row.sequence !== sourceVersionCount || row.previous_sha256 !== sourcePrevious) {
        throw new Error("Brain activity training-source hash chain failed.");
      }
      presentSource(row);
      sourcePrevious = row.row_sha256;
    }
    const currentRows = this.database.prepare(
      "SELECT * FROM training_source_current ORDER BY sequence"
    ).iterate() as unknown as Iterable<CurrentSourceRow>;
    const totals = {
      trainingSourceBytes: 0,
      learnedIdeas: 0,
      learnedConcepts: 0,
      learnedSynapses: 0,
      learnedRecords: 0,
      learnedParameterSteps: 0,
      parametersChangedSources: 0
    };
    const latestVersion = this.database.prepare(`
      SELECT sequence,row_sha256,payload_sha256
      FROM training_source_versions
      WHERE source_id=? ORDER BY sequence DESC LIMIT 1
    `);
    let sourceCount = 0;
    for (const row of currentRows) {
      sourceCount += 1;
      const version = latestVersion.get(row.source_id) as {
        sequence?: number;
        row_sha256?: string;
        payload_sha256?: string;
      } | undefined;
      if (
        !version ||
        version.sequence !== row.sequence ||
        version.row_sha256 !== row.row_sha256 ||
        version.payload_sha256 !== row.payload_sha256
      ) {
        throw new Error("Brain activity training-source projection failed integrity.");
      }
      presentSource(row);
      totals.trainingSourceBytes = checkedAdd(
        totals.trainingSourceBytes,
        Number(row.bytes),
        "training source bytes"
      );
      totals.learnedIdeas = checkedAdd(totals.learnedIdeas, Number(row.learned_ideas), "ideas");
      totals.learnedConcepts = checkedAdd(
        totals.learnedConcepts,
        Number(row.learned_concepts),
        "concepts"
      );
      totals.learnedSynapses = checkedAdd(
        totals.learnedSynapses,
        Number(row.learned_synapses),
        "synapses"
      );
      totals.learnedRecords = checkedAdd(
        totals.learnedRecords,
        Number(row.learned_records),
        "records"
      );
      totals.learnedParameterSteps = checkedAdd(
        totals.learnedParameterSteps,
        Number(row.parameter_steps),
        "parameter steps"
      );
      totals.parametersChangedSources = checkedAdd(
        totals.parametersChangedSources,
        Number(row.parameters_changed),
        "parameters-changed sources"
      );
    }
    const state = this.getSummary();
    if (
      state.journalCount !== journalCount ||
      state.journalHeadSha256 !== journalPrevious ||
      state.trainingSourceVersionCount !== sourceVersionCount ||
      state.trainingSourceHeadSha256 !== sourcePrevious ||
      state.trainingSourceCount !== sourceCount ||
      (Object.keys(totals) as Array<keyof typeof totals>).some(
        (key) => state[key] !== totals[key]
      )
    ) {
      throw new Error("Brain activity ledger summary checksum failed.");
    }
    return state;
  }
}
