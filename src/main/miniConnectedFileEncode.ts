import type { FileHandle } from "node:fs/promises";
import { createHash } from "node:crypto";
import { isAbsolute, join } from "node:path";
import { PLUGIN_RUNTIME_PARSER_ABI, PLUGIN_WASM_PARSER_ABI, type PluginParserExecutionProvenance } from "../shared/plugins";
import { normalizeSourceMediaType } from "../shared/sourceMediaType";
import type { PluginTrainingFormatBinding } from "../shared/types";

export type ConnectedMiniDocumentKind = "text" | "csv" | "json" | "parquet" | "arrow" | "pdf" | "sqlite";
export type ConnectedMiniFileKind = "image" | "audio" | "video" | ConnectedMiniDocumentKind;
export function isConnectedMiniDocumentKind(value: unknown): value is ConnectedMiniDocumentKind {
  return value === "text" || value === "csv" || value === "json" || value === "parquet" || value === "arrow" || value === "pdf" || value === "sqlite";
}
export type ConnectedMiniWebSource = Readonly<{ provenanceUrl: string; requestedUrl: string }>;

export type ConnectedMiniPreparedJsonl = Readonly<{
  parserBindingSha256: string;
  parserExecution: Readonly<PluginParserExecutionProvenance>;
}>;

export function checkedConnectedMiniEmptyMediaParser(value: unknown, contentHash: unknown, sourceBytes: number): PluginParserExecutionProvenance {
  const error = () => new Error("Connected Mini zero-asset parser requires its exact empty output and original source evidence.");
  if (!value || typeof value !== "object" || Array.isArray(value)) throw error();
  const run = value as PluginParserExecutionProvenance;
  const hashes = [run.packageSha256, run.moduleSha256, run.sourceSha256];
  const ids = [run.pluginId, run.formatId, run.moduleId];
  const counts = run.outputModalityCounts;
  if (Object.keys(run).sort().join(",") !== ["abi", "assetManifestSha256", "complete", "format", "formatId", "moduleId",
      "moduleSha256", "outputAssets", "outputBytes", "outputKind", "outputModalityCounts", "outputRecords", "outputSha256",
      "packageSha256", "pluginId", "sourceBytes", "sourceSha256", "version", ...(run.inputMediaType === undefined ? [] : ["inputMediaType"])].sort().join(",") ||
      run.format !== "omni-plugin-parser-execution" || run.version !== 1 || run.abi !== PLUGIN_RUNTIME_PARSER_ABI || run.complete !== true ||
      !hashes.every(item => typeof item === "string" && /^[a-f0-9]{64}$/.test(item)) ||
      !ids.every(item => typeof item === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(item)) ||
      run.inputMediaType !== undefined && (typeof run.inputMediaType !== "string" || normalizeSourceMediaType(run.inputMediaType) !== run.inputMediaType) ||
      run.sourceSha256 !== contentHash || run.sourceBytes !== sourceBytes || !Number.isSafeInteger(sourceBytes) || sourceBytes < 0 ||
      run.outputKind !== "media-assets" || run.outputBytes !== 0 || run.outputRecords !== 0 || run.outputAssets !== 0 ||
      run.outputSha256 !== createHash("sha256").update("").digest("hex") ||
      run.assetManifestSha256 !== createHash("sha256").update("[]").digest("hex") ||
      !counts || typeof counts !== "object" || Array.isArray(counts) ||
      Object.keys(counts).sort().join(",") !== "audio,image,video" || Object.values(counts).some(count => count !== 0)) throw error();
  return Object.freeze({ ...run, outputModalityCounts: Object.freeze({ ...counts }) });
}

export type ConnectedMiniAliasFormat = Exclude<ConnectedMiniFileKind, "json"> | "jsonl";
export type ConnectedMiniParserAlias = Readonly<{
  parserBindingSha256: string;
  binding: Readonly<Omit<PluginTrainingFormatBinding, "executable" | "parserFormat"> & { parserFormat: ConnectedMiniAliasFormat }>;
}>;

export function connectedMiniAliasKind(format: unknown): ConnectedMiniFileKind | undefined {
  return format === "jsonl" ? "json" : format !== "json" && isConnectedMiniDocumentKind(format) ||
    format === "image" || format === "audio" || format === "video" ? format : undefined;
}

export function checkedConnectedMiniParserAlias(value: unknown, kind?: ConnectedMiniFileKind): ConnectedMiniParserAlias {
  const error = () => new Error("Connected Mini alias requires its exact reviewed built-in parser binding for a supported native format.");
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).sort().join(",") !== "binding,parserBindingSha256")
    throw error();
  const { binding, parserBindingSha256 } = value as ConnectedMiniParserAlias;
  const aliasKind = connectedMiniAliasKind(binding?.parserFormat);
  if (!binding || typeof binding !== "object" || Array.isArray(binding) || !aliasKind || kind && aliasKind !== kind ||
      Object.keys(binding).sort().join(",") !== ["catalogRevision", "contentSha256", "formatId",
        "instanceRevision", "parserFormat", "pluginId", ...(binding.inputMediaType === undefined ? [] : ["inputMediaType"])].sort().join(",") ||
      ![binding.pluginId, binding.formatId].every(item => typeof item === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(item)) ||
      typeof binding.contentSha256 !== "string" || !/^[a-f0-9]{64}$/.test(binding.contentSha256) ||
      ![binding.catalogRevision, binding.instanceRevision].every(item => Number.isSafeInteger(item) && item > 0) ||
      binding.inputMediaType !== undefined && (typeof binding.inputMediaType !== "string" || normalizeSourceMediaType(binding.inputMediaType) !== binding.inputMediaType))
    throw error();
  const expected = createHash("sha256").update([binding.inputMediaType ? "omni-plugin-parser-binding-v2" : "omni-plugin-parser-binding-v1",
    binding.pluginId, binding.contentSha256, binding.formatId, binding.parserFormat, ...(binding.inputMediaType ? [binding.inputMediaType] : [])].join("\0")).digest("hex");
  if (parserBindingSha256 !== expected) throw error();
  return Object.freeze({ parserBindingSha256, binding: Object.freeze({ ...binding }) });
}

export function checkedConnectedMiniPreparedJsonl(value: unknown, sourceHash: unknown, sourceBytes?: number): ConnectedMiniPreparedJsonl {
  const error = () => new Error("Connected Mini prepared JSON Lines needs exact reviewed parser provenance and nonempty output.");
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      Object.keys(value).sort().join(",") !== "parserBindingSha256,parserExecution") throw error();
  const { parserBindingSha256, parserExecution: run } = value as ConnectedMiniPreparedJsonl;
  const digest = (item: unknown) => typeof item === "string" && /^[a-f0-9]{64}$/.test(item);
  const identifier = (item: unknown) => typeof item === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(item);
  const count = (item: unknown): item is number => typeof item === "number" && Number.isSafeInteger(item) && item > 0;
  if (!run || typeof run !== "object" || Array.isArray(run) ||
      Object.keys(run).sort().join(",") !== [
        "abi", "complete", "format", "formatId", "moduleId", "moduleSha256", "outputBytes", "outputRecords", "outputSha256",
        "packageSha256", "pluginId", "sourceBytes", "sourceSha256", "version", ...(run.inputMediaType === undefined ? [] : ["inputMediaType"])
      ].sort().join(",") ||
      run.format !== "omni-plugin-parser-execution" || run.version !== 1 || run.complete !== true ||
      ![PLUGIN_RUNTIME_PARSER_ABI, PLUGIN_WASM_PARSER_ABI].includes(run.abi) ||
      run.inputMediaType !== undefined && (typeof run.inputMediaType !== "string" || normalizeSourceMediaType(run.inputMediaType) !== run.inputMediaType) ||
      ![run.pluginId, run.formatId, run.moduleId].every(identifier) ||
      ![parserBindingSha256, run.packageSha256, run.moduleSha256, run.outputSha256, run.sourceSha256].every(digest) ||
      run.sourceSha256 !== sourceHash || sourceBytes !== undefined && run.sourceBytes !== sourceBytes ||
      !count(run.sourceBytes) || !count(run.outputBytes) || !count(run.outputRecords) || run.outputRecords > run.outputBytes) throw error();
  const binding = createHash("sha256").update([
    run.inputMediaType ? "omni-plugin-parser-binding-v3" : "omni-plugin-parser-binding-v2", run.pluginId, run.packageSha256,
    run.formatId, "jsonl", ...(run.inputMediaType ? [run.inputMediaType] : []),
    run.abi === PLUGIN_WASM_PARSER_ABI ? "wasm-stream" : "runtime-stream", run.moduleId, run.moduleSha256, run.abi, "jsonl"
  ].join("\0")).digest("hex");
  if (parserBindingSha256 !== binding) throw error();
  return Object.freeze({ parserBindingSha256, parserExecution: Object.freeze({ ...run }) });
}

export function connectedMiniPreparedJsonlPath(storagePath: string, transactionKey: string, prepared: ConnectedMiniPreparedJsonl): string {
  return join(storagePath, "datasets", prepared.parserExecution.abi === PLUGIN_WASM_PARSER_ABI ? "plugin-parser" : "plugin-runtime-parser",
    `${transactionKey}.jsonl`);
}

export function isConnectedMiniTextName(name: string): boolean {
  return /\.(?:txt|md|markdown)$/i.test(name);
}

export function isConnectedMiniJsonlName(name: string): boolean {
  return /\.(?:jsonl|ndjson)$/i.test(name);
}

export function isConnectedMiniParquetName(name: string): boolean {
  return /\.parquet$/i.test(name);
}

export function isConnectedMiniArrowName(name: string): boolean {
  return /\.(?:arrow|feather|ipc)$/i.test(name);
}

export function isConnectedMiniPdfName(name: string): boolean {
  return /\.pdf$/i.test(name);
}

export function isConnectedMiniSqliteName(name: string): boolean {
  return /\.(?:sqlite3?|db)$/i.test(name);
}

/** A previously committed Desktop snapshot has one exact native owner path. */
export function isOwnedConnectedMiniSqliteSnapshot(storagePath: string, manifestId: string, path: string, digest: string): boolean {
  return isAbsolute(storagePath) && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(manifestId) && /^[a-f0-9]{64}$/.test(digest) &&
    path === join(storagePath, "datasets", manifestId, "snapshots", `${digest}.sqlite`);
}

export interface ConnectedMiniPcmWavGeometry {
  readonly sampleRate: 16_000;
  readonly processedSamples: number;
}

export interface ConnectedMiniPcmWavReceipt extends ConnectedMiniPcmWavGeometry {
  readonly windowSize: number;
  readonly windows: number;
  readonly tailSamples: number;
}

export interface ConnectedMiniGifCensus {
  readonly kind: "image" | "video";
  readonly width: number;
  readonly height: number;
  readonly frames: number;
}

export interface ConnectedMiniGifReceipt {
  readonly windowSize: number;
  readonly windows: number;
  readonly processedFrames: number;
  readonly tailFrames: number;
}

export interface ConnectedMiniTextReceipt {
  readonly sourceBytes: number;
  readonly records: number;
  readonly windows: number;
}

export interface ConnectedMiniCsvReceipt extends ConnectedMiniTextReceipt {
  readonly normalizedBytes: number;
}

export interface ConnectedMiniJsonlReceipt extends ConnectedMiniTextReceipt {
  readonly normalizedBytes: number;
  readonly dialogueRecords: number;
  readonly dialoguePairs: number;
  readonly targetWindows: number;
  readonly targetTokens: number;
}

export function checkedConnectedMiniJsonlCoverage(value: Record<string, unknown>, bytes: number, sft = false): ConnectedMiniJsonlReceipt {
  return checkedConnectedMiniDialogueCoverage(value, bytes, "JSON Lines", sft);
}

export function checkedConnectedMiniParquetCoverage(value: Record<string, unknown>, bytes: number): ConnectedMiniJsonlReceipt {
  return checkedConnectedMiniDialogueCoverage(value, bytes, "Parquet");
}

export function checkedConnectedMiniArrowCoverage(value: Record<string, unknown>, bytes: number): ConnectedMiniJsonlReceipt {
  return checkedConnectedMiniDialogueCoverage(value, bytes, "Arrow IPC");
}

export function checkedConnectedMiniPdfCoverage(value: Record<string, unknown>, bytes: number): ConnectedMiniCsvReceipt {
  return checkedConnectedMiniLiteralCoverage(value, bytes, "PDF", 11);
}

export function checkedConnectedMiniSqliteCoverage(value: Record<string, unknown>, bytes: number): ConnectedMiniCsvReceipt {
  return checkedConnectedMiniLiteralCoverage(value, bytes, "SQLite", 512);
}

function checkedConnectedMiniLiteralCoverage(value: Record<string, unknown>, bytes: number, label: string, minimum: number): ConnectedMiniCsvReceipt {
  const { records, windows, normalizedBytes } = value;
  const positive = (n: unknown): n is number => typeof n === "number" && Number.isSafeInteger(n) && n > 0;
  if (!positive(bytes) || bytes < minimum || value.sourceBytes !== bytes || !positive(records) || records > bytes ||
      !positive(normalizedBytes) || normalizedBytes < records || !positive(windows) || windows < records ||
      BigInt(windows) > BigInt(normalizedBytes) + 2n * BigInt(records)) {
    throw new Error(`Connected Mini ${label} receipt has inexact original, record, or native window coverage.`);
  }
  return Object.freeze({ sourceBytes: bytes, normalizedBytes, records, windows });
}

function checkedConnectedMiniDialogueCoverage(value: Record<string, unknown>, bytes: number,
  label: "JSON Lines" | "Parquet" | "Arrow IPC", sft = false): ConnectedMiniJsonlReceipt {
  const { records, windows, normalizedBytes, dialogueRecords, dialoguePairs, targetWindows, targetTokens } = value;
  const count = (n: unknown): n is number => typeof n === "number" && Number.isSafeInteger(n) && n >= 0;
  // Columnar frames and decoded rows are validated by the original Worker.
  // Compression breaks the raw-byte bound used for JSONL.
  if (!count(bytes) || bytes < (label === "Parquet" ? 12 : label === "Arrow IPC" ? 8 : 1) || value.sourceBytes !== bytes || !count(records) || records < 1 ||
      !count(normalizedBytes) || normalizedBytes < records ||
      (label === "JSON Lines" && (records > bytes || BigInt(normalizedBytes) > 16n * (BigInt(bytes) + BigInt(records)))) ||
      !count(windows) || (sft ? windows !== 0 || dialogueRecords !== records || dialoguePairs !== records : windows < records) ||
      BigInt(windows) > BigInt(normalizedBytes) + 2n * BigInt(records) ||
      !count(dialogueRecords) || dialogueRecords > records || !count(dialoguePairs) ||
      !count(targetWindows) || !count(targetTokens) || targetWindows < dialoguePairs || targetTokens < targetWindows ||
      !Number.isSafeInteger(windows + dialoguePairs) ||
      (dialoguePairs === 0 ? targetTokens !== 0 || targetWindows !== 0 : dialogueRecords === 0 ||
        BigInt(targetTokens) < 2n * BigInt(dialoguePairs) || BigInt(targetTokens) > BigInt(normalizedBytes) + BigInt(dialoguePairs))) {
    throw new Error(`Connected Mini ${label} receipt has inexact original, reading, or assistant-target coverage.`);
  }
  return Object.freeze({ sourceBytes: bytes, normalizedBytes, records, windows, dialogueRecords, dialoguePairs, targetWindows, targetTokens });
}

export function checkedConnectedMiniCsvCoverage(value: Record<string, unknown>, bytes: number): ConnectedMiniCsvReceipt {
  const { records, windows, normalizedBytes } = value;
  if (!Number.isSafeInteger(bytes) || bytes < 1 || value.sourceBytes !== bytes)
    throw new Error("Connected Mini CSV receipt differs from its exact verified source extent.");
  // The stock arrays repeat quoting/escaping, not headers. The normalized
  // UTF-8 therefore has its own extent, bounded by the physical input.
  if (typeof records !== "number" || !Number.isSafeInteger(records) || records < 1 || records > bytes ||
      typeof normalizedBytes !== "number" || !Number.isSafeInteger(normalizedBytes) ||
      BigInt(normalizedBytes) < 2n * BigInt(records) ||
      BigInt(normalizedBytes) > 8n * (BigInt(bytes) + BigInt(records)) ||
      typeof windows !== "number" || !Number.isSafeInteger(windows) || windows < records ||
      BigInt(windows) > BigInt(normalizedBytes) + 2n * BigInt(records)) {
    throw new Error("Connected Mini CSV receipt has inexact parsed-row or optimizer window coverage.");
  }
  return Object.freeze({ sourceBytes: bytes, normalizedBytes, records, windows });
}

export function checkedConnectedMiniTextCoverage(value: Record<string, unknown>, bytes: number): ConnectedMiniTextReceipt {
  const { records, windows } = value;
  if (!Number.isSafeInteger(bytes) || bytes < 1 || value.sourceBytes !== bytes)
    throw new Error("Connected Mini text receipt differs from its exact verified source extent.");
  // Each nonempty original text record occupies bytes and each emitted
  // tokenizer window visits at least one new byte or a boundary token.
  if (typeof records !== "number" || !Number.isSafeInteger(records) || records < 1 || records > bytes ||
      typeof windows !== "number" || !Number.isSafeInteger(windows) || windows < records ||
      BigInt(windows) > BigInt(bytes) + 2n * BigInt(records)) {
    throw new Error("Connected Mini text receipt has inexact record or optimizer window coverage.");
  }
  return Object.freeze({ sourceBytes: bytes, records, windows });
}

export const connectedMiniFileEncodeProfiles = Object.freeze({
  image: Object.freeze({ label: "still-image", traceSuffix: "still-image-v1", payload: "imageIngestion",
    traceKind: "connected-mini-file-image-ingestion", nativeFormat: "omni-mini-connected-file-image", hostJournalSuffix: "main-image-journal-v1" }),
  audio: Object.freeze({ label: "PCM WAV", traceSuffix: "pcm-wav-v1", payload: "audioIngestion",
    traceKind: "connected-mini-file-audio-ingestion", nativeFormat: "omni-mini-connected-file-audio", hostJournalSuffix: "main-audio-journal-v1" }),
  video: Object.freeze({ label: "animated GIF", traceSuffix: "animated-gif-v1", payload: "videoIngestion",
    traceKind: "connected-mini-file-video-ingestion", nativeFormat: "omni-mini-connected-file-video", hostJournalSuffix: "main-video-journal-v1" }),
  text: Object.freeze({ label: "plain text", traceSuffix: "plain-text-v1", payload: "textIngestion",
    traceKind: "connected-mini-file-text-ingestion", nativeFormat: "omni-mini-connected-file-text", hostJournalSuffix: "main-text-journal-v1" }),
  csv: Object.freeze({ label: "CSV", traceSuffix: "csv-rows-v1", payload: "csvIngestion",
    traceKind: "connected-mini-file-csv-ingestion", nativeFormat: "omni-mini-connected-file-csv", hostJournalSuffix: "main-csv-journal-v1" }),
  json: Object.freeze({ label: "JSON Lines", traceSuffix: "json-lines-v1", payload: "jsonlIngestion",
    traceKind: "connected-mini-file-jsonl-ingestion", nativeFormat: "omni-mini-connected-file-jsonl", hostJournalSuffix: "main-json-lines-journal-v1" }),
  parquet: Object.freeze({ label: "Parquet", traceSuffix: "parquet-rows-v1", payload: "parquetIngestion",
    traceKind: "connected-mini-file-parquet-ingestion", nativeFormat: "omni-mini-connected-file-parquet", hostJournalSuffix: "main-parquet-journal-v1" }),
  arrow: Object.freeze({ label: "Arrow IPC", traceSuffix: "arrow-ipc-rows-v1", payload: "arrowIngestion",
    traceKind: "connected-mini-file-arrow-ingestion", nativeFormat: "omni-mini-connected-file-arrow", hostJournalSuffix: "main-arrow-ipc-journal-v1" }),
  pdf: Object.freeze({ label: "PDF", traceSuffix: "pdf-text-pages-v1", payload: "pdfIngestion",
    traceKind: "connected-mini-file-pdf-ingestion", nativeFormat: "omni-mini-connected-file-pdf", hostJournalSuffix: "main-pdf-text-journal-v1" }),
  sqlite: Object.freeze({ label: "SQLite", traceSuffix: "sqlite-inline-rows-v1", payload: "sqliteIngestion",
    traceKind: "connected-mini-file-sqlite-ingestion", nativeFormat: "omni-mini-connected-file-sqlite", hostJournalSuffix: "main-sqlite-inline-journal-v1" }),
} as const);

const miniAliasAudio = new Map([["audio/wav", "wav"], ["audio/x-wav", "wav"], ["audio/vnd.wave", "wav"],
  ["audio/flac", "flac"], ["audio/x-flac", "flac"], ["audio/mpeg", "mp3"], ["audio/mp4", "m4a"], ["audio/aac", "aac"],
  ["audio/ogg", "ogg"], ["audio/opus", "opus"], ["audio/aiff", "aiff"], ["audio/x-aiff", "aiff"]]);
const miniAliasVideo = new Map([["image/gif", "gif"], ["video/mp4", "mp4"], ["video/quicktime", "mov"],
  ["video/webm", "webm"], ["video/x-matroska", "mkv"], ["video/x-msvideo", "avi"], ["video/mpeg", "mpeg"], ["video/ogg", "ogv"]]);
function connectedMiniMediaCodecName(kind: ConnectedMiniFileKind | "gif", name: string, alias?: ConnectedMiniParserAlias): string {
  const mime = alias?.binding.inputMediaType;
  const extension = mime && alias.binding.parserFormat === kind
    ? (kind === "audio" ? miniAliasAudio : kind === "video" ? miniAliasVideo : undefined)?.get(mime) : undefined;
  return extension ? `alias.${extension}` : name;
}

export function connectedMiniStockMediaProfile(kind: ConnectedMiniFileKind | "gif", name: string, alias?: ConnectedMiniParserAlias):
  "stock-audio-v1" | "stock-video-v1" | undefined {
  name = connectedMiniMediaCodecName(kind, name, alias);
  if (kind === "audio" && /\.(?:mp3|flac|m4a|aac|ogg|oga|opus|aiff|aif|wma|caf|alac|amr|au|snd|mka)$/i.test(name)) return "stock-audio-v1";
  if (kind === "video" && /\.(?:mp4|webm|mov|mkv|avi|m4v|mpeg|mpg|wmv|flv|3gp|3g2|ogv|mts|m2ts|vob)$/i.test(name)) return "stock-video-v1";
  return undefined;
}

export function isConnectedMiniMediaName(kind: "audio" | "video", name: string, alias?: ConnectedMiniParserAlias): boolean {
  return (kind === "audio" ? /\.wav$/i : /\.gif$/i).test(connectedMiniMediaCodecName(kind, name, alias)) || !!connectedMiniStockMediaProfile(kind, name, alias);
}

export function connectedMiniFileProfile(kind: ConnectedMiniFileKind, sourceName: string, alias?: ConnectedMiniParserAlias) {
  const original = connectedMiniFileEncodeProfiles[kind];
  const stock = connectedMiniStockMediaProfile(kind, sourceName, alias);
  return stock ? { ...original, label: kind === "audio" ? "audio" : "video", traceSuffix: stock } : original;
}

/** Decoded extents can exceed compressed bytes. The exact selected native
 * transaction proves complete decoder EOF; charge its row before parsing. */
export function checkedConnectedMiniStockMediaCoverage(kind: "audio" | "video", value: Record<string, unknown>,
  bytes: number, retainedWindowSize: number) {
  const profile = kind === "audio" ? "stock-audio-v1" : "stock-video-v1";
  const units = kind === "audio" ? value.processedSamples : value.processedFrames;
  if (!Number.isSafeInteger(bytes) || bytes < 1 || value.sourceBytes !== bytes || value.profile !== profile ||
      value.decoderEof !== true || typeof units !== "number" || !Number.isSafeInteger(units) || units < 1 ||
      !Number.isSafeInteger(retainedWindowSize) || retainedWindowSize < (kind === "audio" ? 4 : 2) ||
      value.windowSize !== retainedWindowSize || value.windows !== Math.ceil(units / retainedWindowSize) ||
      (kind === "audio" ? retainedWindowSize % 4 !== 0 || value.sampleRate !== 16_000 || value.tailSamples !== units % retainedWindowSize
        : value.tailFrames !== units % retainedWindowSize)) {
    throw new Error(`Connected Mini ${kind} did not seal exact source bytes and complete native windows.`);
  }
  return { profile, sourceBytes: bytes, decoderEof: true as const, units, windowSize: retainedWindowSize,
    windows: Math.ceil(units / retainedWindowSize), tail: units % retainedWindowSize };
}

const canonicalWaveHeaderBytes = 44;
export function connectedMiniPcmWavSamples(bytes: number): number {
  if (!Number.isSafeInteger(bytes) || bytes <= canonicalWaveHeaderBytes || bytes - 8 > 0xffffffff ||
      (bytes - canonicalWaveHeaderBytes) % 2 !== 0) throw new Error("Connected Mini requires exact original mono 16 kHz PCM16 WAV extent.");
  return (bytes - canonicalWaveHeaderBytes) / 2;
}

export function checkedConnectedMiniPcmWavCoverage(value: Record<string, unknown>, bytes: number, retainedWindowSize: number): ConnectedMiniPcmWavReceipt {
  const processedSamples = connectedMiniPcmWavSamples(bytes), windowSize = value.windowSize;
  if (typeof windowSize !== "number" || !Number.isSafeInteger(windowSize) || windowSize < 4 || windowSize % 4 !== 0 ||
      windowSize !== retainedWindowSize || value.sampleRate !== 16_000 ||
      value.processedSamples !== processedSamples || value.windows !== Math.ceil(processedSamples / windowSize) ||
      value.tailSamples !== processedSamples % windowSize) throw new Error("Connected Mini PCM WAV receipt has inexact sample or window coverage.");
  return Object.freeze({ sampleRate: 16_000, processedSamples, windowSize, windows: Math.ceil(processedSamples / windowSize),
    tailSamples: processedSamples % windowSize });
}

/** Read the already owned file's exact narrow PCM contract. No media decoder,
 * device, resampling, extensible formats, fallback, or unknown RIFF chunks. */
export async function readConnectedMiniPcmWavHeader(file: FileHandle, bytes: number): Promise<ConnectedMiniPcmWavGeometry> {
  const processedSamples = connectedMiniPcmWavSamples(bytes), header = Buffer.alloc(canonicalWaveHeaderBytes);
  const { bytesRead } = await file.read(header, 0, header.length, 0);
  if (bytesRead !== header.length || header.toString("latin1", 0, 4) !== "RIFF" || header.readUInt32LE(4) !== bytes - 8 ||
      header.toString("latin1", 8, 16) !== "WAVEfmt " || header.readUInt32LE(16) !== 16 ||
      header.readUInt16LE(20) !== 1 || header.readUInt16LE(22) !== 1 || header.readUInt32LE(24) !== 16_000 ||
      header.readUInt32LE(28) !== 32_000 || header.readUInt16LE(32) !== 2 || header.readUInt16LE(34) !== 16 ||
      header.toString("latin1", 36, 40) !== "data" || header.readUInt32LE(40) !== processedSamples * 2) {
    throw new Error("Connected Mini requires exact original mono 16 kHz PCM16 WAV without extra chunks or trailing bytes.");
  }
  return Object.freeze({ sampleRate: 16_000, processedSamples });
}

/** Conservative cold bound from the immutable extent, not a claimed frame
 * count. Each independent frame has a descriptor, code size, a nonempty
 * coded-data block and a terminator. Palettes/extensions only add bytes. */
export function connectedMiniGifMaximumFrames(bytes: number): number {
  if (!Number.isSafeInteger(bytes) || bytes < 14) throw new Error("Connected Mini GIF has no exact container extent.");
  return Math.floor((bytes - 14) / 14);
}

export function checkedConnectedMiniGifCoverage(value: Record<string, unknown>, bytes: number, retainedWindowSize: number,
  observedFrames?: number): ConnectedMiniGifReceipt {
  if (value.sourceBytes !== bytes) throw new Error("Connected Mini animated GIF receipt differs from the exact verified source byte extent.");
  const { windowSize, processedFrames } = value;
  if (typeof windowSize !== "number" || !Number.isSafeInteger(windowSize) || windowSize < 2 || windowSize !== retainedWindowSize ||
      typeof processedFrames !== "number" || !Number.isSafeInteger(processedFrames) || processedFrames < 2 ||
      processedFrames > connectedMiniGifMaximumFrames(bytes) || (observedFrames !== undefined && processedFrames !== observedFrames) ||
      value.windows !== Math.ceil(processedFrames / windowSize) || value.tailFrames !== processedFrames % windowSize) {
    throw new Error("Connected Mini animated GIF receipt has inexact frame or window coverage.");
  }
  return Object.freeze({ windowSize, windows: Math.ceil(processedFrames / windowSize), processedFrames, tailFrames: processedFrames % windowSize });
}

/** Census only the exact supported GIF container. Never decode LZW, allocate a
 * canvas, launch a parser or claim pixels have been learned from a descriptor. */
export async function readConnectedMiniGifCensus(file: FileHandle, bytes: number, signal?: AbortSignal): Promise<ConnectedMiniGifCensus> {
  const maximumFrames = connectedMiniGifMaximumFrames(bytes);
  const chunk = Buffer.allocUnsafe(64 * 1024);
  let position = 0, start = -1, end = -1;
  const requireExtent = (count: number) => {
    signal?.throwIfAborted();
    if (count > bytes - position) throw new Error("Connected Mini GIF ended before its exact container extent.");
  };
  const skip = (count: number) => { requireExtent(count); position += count; };
  const take = async (count: number): Promise<Buffer> => {
    requireExtent(count);
    if (position < start || position + count > end) {
      start = position;
      const capacity = Math.min(bytes - start, chunk.length);
      let received = 0;
      while (received < capacity) {
        signal?.throwIfAborted();
        const result = await file.read(chunk, received, capacity - received, start + received);
        if (!result.bytesRead) throw new Error("Connected Mini GIF ended before its exact container extent.");
        received += result.bytesRead;
      }
      end = start + received;
    }
    const value = chunk.subarray(position - start, position - start + count);
    position += count; return value;
  };
  const subblocks = async (): Promise<number> => {
    let blocks = 0;
    for (;;) {
      const length = (await take(1))[0]!;
      if (!length) return blocks;
      skip(length); blocks += 1;
    }
  };
  const header = (await take(6)).toString("latin1");
  if (header !== "GIF87a" && header !== "GIF89a") throw new Error("Connected Mini GIF requires its original GIF container.");
  const screen = await take(7), width = screen.readUInt16LE(0), height = screen.readUInt16LE(2), flags = screen[4]!;
  if (!width || !height) throw new Error("Connected Mini GIF has no actual canvas.");
  if (flags & 0x80) skip(3 * (2 << (flags & 7)));
  let frames = 0;
  for (;;) {
    const tag = (await take(1))[0];
    if (tag === 0x3b) {
      if (position !== bytes || frames < 1) throw new Error("Connected Mini GIF does not close over its exact container extent.");
      return Object.freeze({ width, height, frames, kind: frames === 1 ? "image" : "video" });
    }
    if (tag === 0x21) {
      const extension = (await take(1))[0];
      if (extension === 0xf9) {
        if ((await take(1))[0] !== 4 || (await take(5))[4] !== 0) throw new Error("Connected Mini GIF has invalid frame control extent.");
      } else if (extension === 0xfe || extension === 0xff) await subblocks();
      else throw new Error("Connected Mini GIF contains an unsupported rendering extension.");
      continue;
    }
    if (tag !== 0x2c) throw new Error("Connected Mini GIF has an unknown frame block.");
    const frame = await take(9), local = frame[8]!, frameWidth = frame.readUInt16LE(4), frameHeight = frame.readUInt16LE(6);
    if (!frameWidth || !frameHeight || frame.readUInt16LE(0) + frameWidth > width || frame.readUInt16LE(2) + frameHeight > height ||
        !(local & 0x80 || flags & 0x80)) throw new Error("Connected Mini GIF frame lies outside its original canvas or palette.");
    if (local & 0x80) skip(3 * (2 << (local & 7)));
    const codeBits = (await take(1))[0]!;
    if (codeBits < 2 || codeBits > 8 || !await subblocks()) throw new Error("Connected Mini GIF frame has no complete coded data.");
    frames += 1;
    if (frames > maximumFrames) throw new Error("Connected Mini GIF frame count exceeds its exact container extent.");
  }
}
