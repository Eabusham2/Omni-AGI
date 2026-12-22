import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { constants as bufferConstants } from "node:buffer";
import { createHash, createHmac, randomBytes } from "node:crypto";
import { constants, fstatSync, lstatSync, realpathSync, type BigIntStats } from "node:fs";
import { open, type FileHandle } from "node:fs/promises";
import { basename, isAbsolute, join, relative, resolve, sep } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { setImmediate as yieldMain } from "node:timers/promises";
import { isDeepStrictEqual } from "node:util";
import { checkedChatOutputDelivery, sameChatOutputDelivery, type ChatOutputDelivery } from "../shared/chatOutputDelivery";
import { checkedChatOutputResume, sameChatOutputResume, type ChatOutputResume } from "../shared/chatOutputResume";
import { canonicalArrayValueRanges, canonicalObjectFieldRange } from "./canonicalJsonRanges";
import { HostReceiveRamLease, HostResultStorageLease, SharedResourceRegistry, type HostReceiveMemoryReading,
  type HostReceiveEpochCarry, type SharedRamSelection } from "./sharedResourceRegistry";
import { chatOutputRamCanonical, checkedChatOutputRamAuthority, checkedChatOutputRamQuery,
  type ChatOutputRamQuery, type ChatOutputRamAuthorityData, type ChatOutputRamReviewBody } from "../shared/chatOutputRam";
import { sqliteFilename } from "./sqliteFilename";
import type { BrainDocument, ChatGenerationEnd, ChatMessage, ChatResult } from "../shared/types";
import { ChatOutputReceiveSource, hasAdmittedChatParse, type ChatOutputIntegrityWindow } from "./chatOutputReceive";
import { admittedChatRootSpans } from "./chatAdmittedRangeGuard";
import { EngineSupervisor, requireChatOutputSavedOriginDispatch, requireChatOutputSavedOriginRejection,
  requireChatOutputSavedOriginNotWritten, type RetainedMiniLiveObservationOwner } from "./engineSupervisor";
import { issueChatOutputSavedOrigin, type ChatOutputSavedOrigin, type ChatOutputSavedOriginOwnerContext } from "./chatOutputSavedOrigin";
import { checkedChatOutputSavedOriginRefusal, type ChatOutputSavedOriginAttempt, type ChatOutputSavedOriginRefusal } from "../shared/chatOutputSavedOrigin";
import { ChatOutputDesktopPublication, ChatOutputDesktopSink } from "./chatOutputDesktopSink";
import { NonDesktopChatOutputParticipant } from "./chatOutputNonDesktop";
import { requireIssuedGlobalResidency } from "./runtimeResidencyCollector";
import { captureBoundedChatOutputProjection } from "./chatOutputProjectionGuard";
import { requireAgentParentOutputScope, type AgentParentOutputScope } from "./agentOutputTransfer";
import { canonicalBasicData } from "./basicNativeArchitecture";
import type { TeachFactReceipt, TeachFactRequest } from "../shared/teaching";
import { checkedTeachFactReceipt } from "./teachFactContract";
import { readSavedMiniConnectedExecutionManifest, type SavedMiniConnectedSource } from "./miniConnectedRuntimePlan";
import type { InstanceResumeFrontier } from "../shared/instanceLifecycle";
import type { MiniConnectedVisualPauseFlight } from "./miniConnectedVisualPause";
import { MINI_CONNECTED_EXPERT_GROWTH_FIELD, checkedMiniConnectedExpertGrowth } from "./miniConnectedExpertGrowthState";
import { MINI_CONNECTED_ATTENTION_FIELD, checkedMiniConnectedFreshAttention } from "./miniConnectedFreshAttention";
import { MINI_CONNECTED_SOURCE_FENCE, checkedMiniConnectedSourceFence } from "./miniConnectedUnlearningFence";
import { MINI_CONNECTED_NAP_EVALUATION, checkedMiniConnectedNapEvaluation } from "./miniConnectedNapEvaluation";
import { observedChatInputHash, verifiedNativeAudioInput, verifiedNativeAudioReceipt } from "./nativeAudioIdentity";
import { receivedChatInputFromLedger, type ChatInputReceiptExpectation } from "./chatInputReceipt";
import { checkedChatInputProvenance } from "../shared/chatInputProvenance";
import { admitWholeBrainCatalogMemory, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { checkedConnectedMiniGifCoverage, checkedConnectedMiniPcmWavCoverage, checkedConnectedMiniStockMediaCoverage,
  connectedMiniFileProfile, connectedMiniStockMediaProfile, isConnectedMiniMediaName, connectedMiniGifMaximumFrames,
  connectedMiniPcmWavSamples, checkedConnectedMiniTextCoverage, checkedConnectedMiniCsvCoverage, checkedConnectedMiniJsonlCoverage,
  checkedConnectedMiniArrowCoverage, checkedConnectedMiniParquetCoverage, checkedConnectedMiniPdfCoverage, checkedConnectedMiniSqliteCoverage,
  isConnectedMiniDocumentKind, isConnectedMiniArrowName, isConnectedMiniPdfName, isConnectedMiniSqliteName,
  isConnectedMiniTextName, isConnectedMiniJsonlName, isConnectedMiniParquetName, type ConnectedMiniDocumentKind,
  checkedConnectedMiniPreparedJsonl, type ConnectedMiniPreparedJsonl,
  checkedConnectedMiniParserAlias, type ConnectedMiniParserAlias,
  type ConnectedMiniFileKind, type ConnectedMiniGifReceipt, type ConnectedMiniPcmWavReceipt, type ConnectedMiniTextReceipt,
  type ConnectedMiniCsvReceipt, type ConnectedMiniJsonlReceipt } from "./miniConnectedFileEncode";
import { checkedConnectedMiniPreparedMedia, connectedMiniParserMediaTraceId,
  type ConnectedMiniPreparedMedia, type ConnectedMiniParserMediaReceipt } from "./miniConnectedParserMedia";
import { requireReadUnresolvedNativeToolIntent, type UnresolvedNativeToolIntent } from "./toolIntentJournal";

const issuance = {}, expectations = new WeakSet<ChatOutputReceiveExpectation>(), proofs = new WeakSet<ChatOutputReceiveProof>();
const configurationPermits = new WeakSet<ChatOutputConfigurationApplyPermit>();
const ramAuthorities = new WeakSet<ChatOutputRamAuthority>();
const mainCustodians = new WeakSet<MainChatResultCustody>(), mainResults = new WeakMap<object, MainChatResultCustody>();
const headerTransitions = new WeakSet<ChatOutputHeaderTransition>();
const desktopIntegrityRecords = new WeakSet<DesktopAdmissionIntegrity>();
const reviewHoldRecords = new WeakMap<ChatOutputReviewHold, {
  core?: MainChatResultCustody;
  readonly originalCore: WeakRef<MainChatResultCustody>;
  readonly expectation: WeakRef<ChatOutputReceiveExpectation>;
  readonly originalResult: WeakRef<ChatResult>;
  readonly kind: "live-review" | "ending-cleanup";
  releasing: boolean;
  settled: boolean;
  attempt?: Promise<void>;
}>();
const id = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/, digest = /^[a-f0-9]{64}$/;
const chunkBytes = 32768;
type OriginalMethod = ChatOutputDelivery["originalMethod"];
type RecordValue = Record<string, unknown>;
const record = (value: unknown): RecordValue => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Committed chat output requires an actual object source.");
  return value as RecordValue;
};
const hash = (value: Buffer) => createHash("sha256").update(value).digest("hex");
const identifier = (value: unknown): string => {
  if (typeof value !== "string" || !id.test(value)) throw new Error("Committed chat output changed its saved scalar identity.");
  return value;
};
const sameFile = (left: BigIntStats, right: BigIntStats, directory = false) => left.dev === right.dev && left.ino === right.ino &&
  left.birthtimeNs === right.birthtimeNs && (directory || left.size === right.size && left.mtimeNs === right.mtimeNs && left.ctimeNs === right.ctimeNs);

/** This is the actual Main map entry, not a portable/renderer request record. */
export interface ChatOutputTurnOwner {
  readonly brainId: string; readonly turnId: string; readonly inputSha256: string;
  readonly inheritedExecutionId?: string; readonly detached?: unknown;
}
interface ExpectationInput {
  readonly owners: ReadonlyMap<string, ChatOutputTurnOwner>; readonly ownerKey: string; readonly owner: ChatOutputTurnOwner;
  readonly originalMethod: OriginalMethod; readonly brainDirectory: string; readonly registry: SharedResourceRegistry;
  readonly memoryReading: () => Promise<HostReceiveMemoryReading>;
}
interface HeldFile { readonly handle: FileHandle; readonly path: string; readonly stat: BigIntStats; readonly directory: boolean; closed: boolean }
interface LedgerBinding { readonly field: "humanMessage" | "message" | "trace"; readonly identifier: string; readonly sha256: string; readonly sequence: number }
const connectedMiniRootFormat = "omni-mini-connected-engine";
const sqliteHeader = Buffer.from("SQLite format 3\0");
type ConnectedMiniChatFact = Readonly<{ architectureSha256: string }>;

/** A secret source handshake issued only by the actual correlated Worker. */
export class ChatOutputRamAuthority {
  #data: Readonly<ChatOutputRamAuthorityData>;
  constructor(key: object, readonly expectation: ChatOutputReceiveExpectation, readonly child: ChildProcessWithoutNullStreams,
    readonly query: ChatOutputRamQuery, data: unknown) {
    if (key !== issuance || !expectations.has(expectation)) throw new Error("RAM authority has no actual Main source issuer.");
    this.#data = checkedChatOutputRamAuthority(data); ramAuthorities.add(this);
  }
  require(expectation: ChatOutputReceiveExpectation): void {
    if (!ramAuthorities.has(this) || this.expectation !== expectation) throw new Error("RAM authority has another original source owner.");
    expectation.requireRamAuthorityOwner(this);
  }
  sourceEpoch(): number { this.require(this.expectation); return this.#data.epoch; }
  sourceBudget(): number { this.require(this.expectation); return this.#data.budget; }
  signedReview(registry: SharedResourceRegistry, selection: SharedRamSelection, kind: "increase" | "restoration", ramPercent: number):
    { body: ChatOutputRamReviewBody; bodyJson: string; mac: string } {
    this.require(this.expectation);
    const selected = registry.requireOutputRamReviewSelection(this.expectation, selection, this.#data.epoch, this.#data.budget, kind);
    if (!Number.isFinite(ramPercent) || (kind === "increase" ? ramPercent < 30 || ramPercent > 100 : ramPercent !== 0 && (ramPercent < 30 || ramPercent > 100)))
      throw new Error("RAM review cannot sign an invalid or bundled memory setting.");
    const body: ChatOutputRamReviewBody = { kind, sourceSha256: this.#data.sourceSha256, policySha256: this.#data.policySha256,
      oldEpoch: this.#data.epoch, newEpoch: selected.epoch, oldBudget: this.#data.budget, newBudget: selected.budget,
      ramPercent, mainPid: this.#data.mainPid, mainSession: this.#data.mainSession, workerPid: this.#data.workerPid };
    const bodyJson = chatOutputRamCanonical(body);
    return { body, bodyJson, mac: createHmac("sha256", Buffer.from(this.#data.reviewKey, "hex")).update(bodyJson, "utf8").digest("hex") };
  }
}

/** Only the eventual actual host-receipt AND all-sink retirement owner may
 * issue this. A delivery/commit receipt alone cannot change Worker policy. */
export class ChatOutputConfigurationApplyPermit {
  constructor(key: object, private readonly expectation: ChatOutputReceiveExpectation, private readonly delivery: Readonly<ChatOutputDelivery>) {
    if (key !== issuance || !expectations.has(expectation)) throw new Error("Chat configuration permit needs its actual completed delivery custodian.");
    configurationPermits.add(this);
  }
  require(expectation: ChatOutputReceiveExpectation, delivery: Readonly<ChatOutputDelivery>): void {
    if (!configurationPermits.has(this) || expectation !== this.expectation || !sameChatOutputDelivery(this.delivery, checkedChatOutputDelivery(delivery)))
      throw new Error("Chat configuration change awaits its actual host-receipt and no-future-copy custodian.");
    expectation.requireCompletedDelivery(delivery);
  }
}

/** Retained before the first open/stat/admission, including uncertain cleanup. */
class ProofResources {
  readonly files: HeldFile[] = [];
  readonly absentPaths: string[] = [];
  lease?: HostReceiveRamLease;
  buffer?: Buffer;
  scratch?: Buffer;
  database?: DatabaseSync;
  closed = false;
  async file(path: string, directory = false): Promise<HeldFile> {
    const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (directory ? constants.O_DIRECTORY ?? 0 : 0));
    // Record the descriptor BEFORE its first fallible stat. A failed initial
    // stat must not strand an FD outside the retained retirement owner.
    const held = { handle, path, directory, closed: false } as HeldFile;
    this.files.push(held);
    const stat = fstatSync(handle.fd, { bigint: true });
    Object.defineProperty(held, "stat", { value: stat, enumerable: true });
    if (directory ? !stat.isDirectory() : !stat.isFile()) throw new Error("Committed chat source is not its actual regular file/directory.");
    this.requireFiles(); return held;
  }
  requireFiles(): void {
    if (this.closed) throw new Error("Committed chat source proof has retired.");
    for (const held of this.files) {
      if (held.closed || !held.stat) throw new Error("Committed chat source has an incomplete descriptor guard.");
      const named = lstatSync(held.path, { bigint: true }), actual = fstatSync(held.handle.fd, { bigint: true });
      if (named.isSymbolicLink() || !sameFile(held.stat, named, held.directory) || !sameFile(held.stat, actual, held.directory))
        throw new Error("Committed chat output lost its exact selected file/path identity.");
    }
    for (const path of this.absentPaths) if (lstatSync(path, { throwIfNoEntry: false }))
      throw new Error("Connected Mini selected conversation SQLite must be standalone, without sidecars.");
  }
  async close(): Promise<void> {
    if (this.closed) return;
    // Cleanup is deliberately not a semantic current-parent check. Once the
    // bytes are authenticated, a later legitimate turn may advance that file.
    if (this.database?.isOpen) this.database.close();
    for (const held of [...this.files].reverse()) {
      if (!held.closed) { await held.handle.close(); held.closed = true; }
    }
    await this.lease?.endAllocationPhase();
    this.buffer = undefined; this.scratch = undefined; this.closed = true;
  }
}

function exactFields(value: RecordValue, required: readonly string[], optional: readonly string[] = []): boolean {
  return required.every(key => Object.hasOwn(value, key)) && Object.keys(value).every(key => required.includes(key) || optional.includes(key));
}

type MiniConversationTarget = Readonly<Pick<ChatOutputDelivery, "brainId" | "executionId">>;
type MiniCommittedTurnTarget = Readonly<Pick<ChatOutputDelivery, "brainId" | "turnId" | "inputSha256">>;
type MiniPausedConversation = Readonly<{ checkpointId: string; turnId: string; manifestSha256: string; sourceSha256: string; manifestBytes: number }>;

function selectedMiniConversation(metadata: RecordValue, raw: string, target: MiniConversationTarget) {
  if (metadata.format !== connectedMiniRootFormat || metadata.formatVersion !== 1 || metadata.brain_id !== target.brainId ||
      target.executionId !== null || !exactFields(metadata, ["format", "formatVersion", "brain_id", "architectureSha256", "selectedLinkBank", "applicationState"],
        ["selectedRegions", MINI_CONNECTED_EXPERT_GROWTH_FIELD, MINI_CONNECTED_ATTENTION_FIELD, MINI_CONNECTED_NAP_EVALUATION, MINI_CONNECTED_SOURCE_FENCE]) ||
      Object.hasOwn(metadata, "selectedRegions") && !Array.isArray(metadata.selectedRegions) ||
      typeof metadata.architectureSha256 !== "string" || !digest.test(metadata.architectureSha256) || canonicalBasicData(metadata) !== raw) {
    throw new Error("Connected Mini chat output requires its exact selected format-9 Root.");
  }
  if (Object.hasOwn(metadata, MINI_CONNECTED_EXPERT_GROWTH_FIELD)) {
    if (!Array.isArray(metadata.selectedRegions) || metadata.selectedRegions.length < 2)
      throw new Error("Connected Mini chat Root growth needs its selected regional ancestors.");
    const parentRoots = metadata.selectedRegions.map((value, index) => {
      const region = record(value);
      if (region.index !== index || typeof region.parentRootSha256 !== "string" || !digest.test(region.parentRootSha256))
        throw new Error("Connected Mini chat Root growth has another regional ancestor.");
      return region.parentRootSha256;
    });
    checkedMiniConnectedExpertGrowth(metadata[MINI_CONNECTED_EXPERT_GROWTH_FIELD], parentRoots);
  }
  if (Object.hasOwn(metadata, MINI_CONNECTED_ATTENTION_FIELD)) {
    checkedMiniConnectedFreshAttention(metadata[MINI_CONNECTED_ATTENTION_FIELD]);
    if (!Array.isArray(metadata.selectedRegions) || metadata.selectedRegions.length < 2)
      throw new Error("Connected Mini Fresh Attention needs the actual selected regional state.");
  }
  if (Object.hasOwn(metadata, MINI_CONNECTED_SOURCE_FENCE)) {
    checkedMiniConnectedSourceFence(metadata[MINI_CONNECTED_SOURCE_FENCE]);
    if (!Object.hasOwn(metadata, MINI_CONNECTED_ATTENTION_FIELD)) throw new Error("Connected Mini source exclusions need their selected attention boundary.");
  }
  if (Object.hasOwn(metadata, MINI_CONNECTED_NAP_EVALUATION))
    checkedMiniConnectedNapEvaluation(metadata[MINI_CONNECTED_NAP_EVALUATION], target.brainId, metadata.architectureSha256);
  const bank = record(metadata.selectedLinkBank), selection = record(metadata.applicationState);
  if (!exactFields(bank, ["format", "descriptorSha256", "path", "sha256", "bytes"]) || bank.format !== "omni-mini-connected-link-bank-1" ||
      bank.descriptorSha256 !== metadata.architectureSha256 || typeof bank.path !== "string" || !/^mini-connected-banks\/[a-f0-9]{32}\.safetensors$/.test(bank.path) ||
      typeof bank.sha256 !== "string" || !digest.test(bank.sha256) || !Number.isSafeInteger(bank.bytes) || Number(bank.bytes) < 1 ||
      !exactFields(selection, ["conversation", "replay", "working"])) throw new Error("Connected Mini chat Root has a foreign selected application state.");
  let cohort: string | undefined, conversation: { sha256: string; bytes: number } | undefined;
  for (const role of ["conversation", "replay", "working"] as const) {
    const image = record(selection[role]);
    const matched = typeof image.path === "string" && /^mini-connected-state\/([a-f0-9]{32})\/(conversation|replay|working)\.sqlite3$/.exec(image.path);
    if (!exactFields(image, ["path", "bytes", "sha256"]) || !matched || matched[2] !== role || (cohort && matched[1] !== cohort) ||
        !Number.isSafeInteger(image.bytes) || Number(image.bytes) < 100 || typeof image.sha256 !== "string" || !digest.test(image.sha256))
      throw new Error("Connected Mini chat Root has a foreign selected SQLite role.");
    cohort = matched[1];
    if (role === "conversation") conversation = { sha256: image.sha256, bytes: Number(image.bytes) };
  }
  return { connected: { architectureSha256: metadata.architectureSha256 }, cohort: cohort!, image: conversation! };
}

/** The selected Root seals the entire standalone SQLite image. No mutable
 * table, receipt from the incoming body, or legacy sidecar is evidence. */
async function openSelectedMiniConversation(engine: string, raw: string, metadata: RecordValue, target: MiniConversationTarget,
  resources: ProofResources, current: () => void) {
  const { connected, cohort, image } = selectedMiniConversation(metadata, raw, target);
  const state = join(engine, "mini-connected-state"), selected = join(state, cohort), path = join(selected, "conversation.sqlite3");
  await resources.file(state, true); current(); await resources.file(selected, true); current();
  resources.absentPaths.push(...["-wal", "-shm", "-journal"].map(suffix => path + suffix)); current();
  const file = await resources.file(path); current();
  if (file.stat.size !== BigInt(image.bytes)) throw new Error("Connected Mini selected conversation SQLite has another exact extent.");
  const checksum = createHash("sha256"), chunk = resources.scratch = Buffer.allocUnsafeSlow(chunkBytes);
  for (let offset = 0; offset < image.bytes;) {
    current(); const part = await file.handle.read(chunk, 0, Math.min(chunk.length, image.bytes - offset), offset);
    current();
    if (!part.bytesRead) throw new Error("Connected Mini selected conversation SQLite ended before its exact extent.");
    if (offset === 0 && (part.bytesRead < 100 || !chunk.subarray(0, sqliteHeader.length).equals(sqliteHeader) || chunk[18] !== 1 || chunk[19] !== 1))
      throw new Error("Connected Mini selected conversation SQLite is not a standalone rollback image.");
    checksum.update(chunk.subarray(0, part.bytesRead)); offset += part.bytesRead;
  }
  if (checksum.digest("hex") !== image.sha256) throw new Error("Connected Mini selected conversation SQLite checksum differs.");
  current(); const database = resources.database = new DatabaseSync(sqliteFilename(path), { readOnly: true });
  database.exec("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256; BEGIN;"); current();
  const owner = database.prepare("SELECT 1 FROM meta WHERE key=? AND value=? LIMIT 2");
  if (owner.all("brain_id", target.brainId).length !== 1 || owner.all("format", "omni-neural-conversation-ledger").length !== 1)
    throw new Error("Connected Mini selected conversation SQLite belongs to another native owner.");
  return { connected, database, imageBytes: image.bytes, conversationSha256: image.sha256 };
}

function miniCompletionMarkerId(brainId: string, turnId: string): string {
  return hash(Buffer.from(`${brainId}\0${turnId}\0completed-turn-v1`, "utf8"));
}

function eligibleMiniLedgerRows(database: DatabaseSync, imageBytes: number, current: () => void) {
  // The previously authenticated complete file image anchors the numbered
  // rows, not a mutable SQL aggregate. Keep the native row's canonical hash
  // and unlearning fences; no row may resolve to a redacted/excluded source.
  const bounds = database.prepare(`SELECT sequence,attention_epoch,octet_length(created_at) AS time_bytes,
    octet_length(payload_sha256) AS payload_bytes,octet_length(previous_sha256) AS previous_bytes,octet_length(row_sha256) AS row_bytes,
    octet_length(payload_json) AS json_bytes FROM entries e WHERE entry_key=? AND kind=? AND typeof(payload_json)='text'
    AND NOT EXISTS(SELECT 1 FROM unlearning_redactions WHERE entry_key=e.entry_key)
    AND NOT EXISTS(SELECT 1 FROM unlearning_learning_exclusions WHERE entry_key=e.entry_key) LIMIT 2`);
  const headers = database.prepare("SELECT created_at,payload_sha256,previous_sha256,row_sha256 FROM entries WHERE sequence=? AND entry_key=? AND kind=?");
  return (kind: "message" | "trace", rowId: string) => {
    current(); const entryKey = `${kind}:${rowId}`, rows = bounds.all(entryKey, kind), extent = rows[0];
    if (rows.length !== 1 || !extent || !Number.isSafeInteger(extent.sequence) || Number(extent.sequence) < 1 ||
        !Number.isSafeInteger(extent.attention_epoch) || Number(extent.attention_epoch) < 0 || !Number.isSafeInteger(extent.time_bytes) ||
        Number(extent.time_bytes) < 1 || Number(extent.time_bytes) > 128 || extent.payload_bytes !== 64 || extent.previous_bytes !== 64 ||
        extent.row_bytes !== 64 || !Number.isSafeInteger(extent.json_bytes) || Number(extent.json_bytes) < 2 || Number(extent.json_bytes) > imageBytes)
      throw new Error("Connected Mini completion references no exact, eligible numbered native ledger row.");
    const sequence = Number(extent.sequence), attentionEpoch = Number(extent.attention_epoch), header = headers.get(sequence, entryKey, kind);
    if (!header || typeof header.created_at !== "string" || typeof header.payload_sha256 !== "string" || !digest.test(header.payload_sha256) ||
        typeof header.previous_sha256 !== "string" || !digest.test(header.previous_sha256) || typeof header.row_sha256 !== "string" ||
        hash(Buffer.from(JSON.stringify({ attentionEpoch, createdAt: header.created_at, entryKey, kind, payloadSha256: header.payload_sha256,
          previousSha256: header.previous_sha256, sequence }))) !== header.row_sha256)
      throw new Error("Connected Mini selected native ledger row checksum differs.");
    return { sequence, attentionEpoch, bytes: Number(extent.json_bytes), createdAt: header.created_at, sha256: header.payload_sha256 };
  };
}

function selectedMiniTurnBindings(database: DatabaseSync, imageBytes: number, target: MiniCommittedTurnTarget, current: () => void) {
  const numbered = eligibleMiniLedgerRows(database, imageBytes, current);
  const markerId = miniCompletionMarkerId(target.brainId, target.turnId), marker = numbered("trace", markerId);
  // Only this small marker is materialized before the real body grant. No
  // message or normal trace payload enters V8 before its ordinary receive.
  if (marker.bytes > chunkBytes) throw new Error("Connected Mini completed turn receipt exceeds its bounded native marker.");
  const value = database.prepare("SELECT CAST(payload_json AS BLOB) AS json FROM entries WHERE sequence=?").get(marker.sequence)?.json;
  if (!(value instanceof Uint8Array) || value.byteLength !== marker.bytes) throw new Error("Connected Mini completion lost its exact receipt marker.");
  const markerRaw = Buffer.from(value.buffer, value.byteOffset, value.byteLength);
  if (hash(markerRaw) !== marker.sha256) throw new Error("Connected Mini completed turn receipt marker checksum differs.");
  const completion = record(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(markerRaw)));
  const markerFields = ["id", "kind", "turn_id", "created_at", "attention_epoch", "turnCompleted"];
  if (!exactFields(completion, markerFields) || completion.id !== markerId || completion.kind !== "chat-turn-completed" ||
      completion.turn_id !== target.turnId || completion.created_at !== marker.createdAt || completion.attention_epoch !== marker.attentionEpoch ||
      markerFields.some(key => !canonicalObjectFieldRange(markerRaw, key))) throw new Error("Connected Mini has no actual selected completion trace.");
  const receiptSpan = canonicalObjectFieldRange(markerRaw, "turnCompleted")!, receipt = record(completion.turnCompleted);
  if (!exactFields(receipt, ["format", "formatVersion", "turnId", "inputSha256", "humanMessageId", "brainMessageId", "traceId",
      "inferenceCount", "parameterChecksumAfter", "committedAt"], ["generationEnd", "inputProvenance", "nativeAudioInput", "selfWaitId"]) ||
      receipt.format !== "omni-completed-chat-turn" || receipt.formatVersion !== 1 || receipt.turnId !== target.turnId || receipt.inputSha256 !== target.inputSha256 ||
      receipt.committedAt !== marker.createdAt || !Number.isSafeInteger(receipt.inferenceCount) || Number(receipt.inferenceCount) < 1 ||
      typeof receipt.parameterChecksumAfter !== "string" || !digest.test(receipt.parameterChecksumAfter) ||
      Object.keys(receipt).some(key => !canonicalObjectFieldRange(markerRaw, key, receiptSpan)))
    throw new Error("Connected Mini chat output changed its exact selected turn receipt.");
  const bindings: Array<LedgerBinding & { bytes: number }> = [], sequences = new Set([marker.sequence]);
  for (const [field, kind, receiptField] of [["humanMessage", "message", "humanMessageId"], ["message", "message", "brainMessageId"], ["trace", "trace", "traceId"]] as const) {
    const rowId = identifier(receipt[receiptField]), row = numbered(kind, rowId);
    if (sequences.has(row.sequence) || row.attentionEpoch !== marker.attentionEpoch) throw new Error("Connected Mini completion lost its original numbered turn rows.");
    sequences.add(row.sequence); bindings.push({ field, identifier: rowId, sha256: row.sha256, sequence: row.sequence, bytes: row.bytes });
  }
  current(); return { receipt, bindings, attentionEpoch: marker.attentionEpoch, numbered,
    turnReceiptSha256: hash(markerRaw.subarray(receiptSpan.start, receiptSpan.end)) };
}

function selectedMiniChatBindings(database: DatabaseSync, imageBytes: number, target: Readonly<ChatOutputDelivery>, current: () => void) {
  const selection = selectedMiniTurnBindings(database, imageBytes, target, current);
  if (selection.turnReceiptSha256 !== target.turnReceiptSha256) throw new Error("Connected Mini chat output changed its exact selected turn receipt.");
  return selection;
}

export interface ConnectedMiniCommittedChatExpectation {
  readonly turnId: string;
  readonly input: string;
  readonly inputSha256: string;
  readonly minimumInferenceCount: number;
}

export interface ConnectedMiniCommittedChatCandidate extends ConnectedMiniCommittedChatExpectation {
  readonly humanMessageId: string;
  readonly brainMessageId: string;
  readonly traceId: string;
}

export interface ConnectedMiniCommittedChatReceipt {
  readonly format: "omni-chat-turn-receipt-query";
  readonly formatVersion: 1;
  readonly brainId: string;
  readonly turnId: string;
  readonly inputSha256: string;
  readonly committed: true;
  readonly turnCommitted: true;
  readonly idempotentCompletion: true;
  readonly legacyMatched: false;
  readonly inferenceCount: number;
  readonly parameterChecksumAfter: string;
  readonly engineUpdatedAt: string;
  readonly connectedMini: Readonly<{ formatVersion: 9; architectureSha256: string; selectedRootSha256: string; conversationSha256: string }>;
  readonly humanMessage: Readonly<RecordValue>;
  readonly brainMessage: Readonly<RecordValue>;
  readonly trace: Readonly<RecordValue>;
  readonly noReply: boolean;
  readonly generationEnd?: ChatGenerationEnd;
  readonly selfWaitId?: string;
}

function freezeReceiptData<T>(value: T): Readonly<T> {
  if (value && typeof value === "object" && !Object.isFrozen(value)) {
    for (const item of Object.values(value)) freezeReceiptData(item);
    Object.freeze(value);
  }
  return value;
}

/** Read/host-image proof only, never a live reply, delivery or configuration capability. */
export class ConnectedMiniCommittedChatReceiptProof {
  readonly #current: () => void;
  constructor(key: object, readonly brainDirectory: string, readonly savedSource: SavedMiniConnectedSource,
    readonly receipt: ConnectedMiniCommittedChatReceipt, current: () => void) {
    if (key !== issuance) throw new Error("Connected Mini chat receipt proof needs its actual Main issuer.");
    this.#current = current;
    Object.freeze(this);
  }
  get brainId(): string { return this.receipt.brainId; }
  get architectureSha256(): string { return this.receipt.connectedMini.architectureSha256; }
  get selectedRootSha256(): string { return this.receipt.connectedMini.selectedRootSha256; }
  get inferenceCount(): number { return this.receipt.inferenceCount; }
  require(): void { this.#current(); }
  requireProjection(result: ChatResult): void {
    this.require();
    const { humanMessage: human, brainMessage: reply, trace, turnId } = this.receipt;
    const sameMessage = (actual: ChatResult["humanMessage"], saved: Readonly<RecordValue>) =>
      actual.id === saved.id && actual.role === saved.role && actual.content === saved.content && actual.turnId === turnId &&
      (actual.attentionEpoch ?? 0) === saved.attentionEpoch && Date.parse(actual.createdAt) === Date.parse(String(saved.createdAt));
    if (result.brain.id !== this.brainId || !sameMessage(result.humanMessage, human) || !sameMessage(result.brainMessage, reply) ||
        result.brainMessage.traceId !== trace.id || result.trace.id !== trace.id || result.trace.input !== human.content ||
        Date.parse(result.trace.createdAt) !== Date.parse(String(trace.created_at ?? trace.createdAt))) {
      throw new Error("Connected Mini recovery changed its exact saved host turn projection.");
    }
  }
}

function selectedMiniInferenceCount(database: DatabaseSync | undefined, brainId: string): number {
  if (!database) return 0;
  const schema = database.prepare("SELECT type FROM sqlite_schema WHERE lower(name)='mini_connected_controller_state' LIMIT 2").all();
  if (!schema.length) return 0;
  if (schema.length !== 1 || schema[0]?.type !== "table") throw new Error("Connected Mini recovery has no selected controller table.");
  const rows = database.prepare("SELECT slot,schema_version,brain_id=? AS own,max_seq_len,inference_count FROM mini_connected_controller_state LIMIT 2").all(brainId);
  const selected = rows[0];
  if (rows.length !== 1 || selected?.slot !== 1 || selected.schema_version !== 1 || selected.own !== 1 ||
      !Number.isSafeInteger(selected.max_seq_len) || Number(selected.max_seq_len) < 8 ||
      !Number.isSafeInteger(selected.inference_count) || Number(selected.inference_count) < 0)
    throw new Error("Connected Mini recovery has another selected controller owner or count.");
  return Number(selected.inference_count);
}

async function withSelectedMiniRecovery<T>(brainDirectory: string, source: SavedMiniConnectedSource, options: WholeBrainCatalogReadOptions,
  use: (selection: Awaited<ReturnType<typeof openSelectedMiniConversation>> | undefined, current: () => void, budget: number) => Promise<T>,
  paused?: MiniPausedConversation): Promise<T> {
  const owner = identifier(source.brainId), engine = join(brainDirectory, "engine");
  if (basename(brainDirectory) !== owner || realpathSync(brainDirectory) !== brainDirectory || source.descriptor.formatVersion !== 9 ||
      source.descriptor.graphId !== owner || !digest.test(source.selectedRootSha256)) throw new Error("Connected Mini receipt needs its verified saved owner.");
  const resources = new ProofResources();
  const current = () => { options.signal?.throwIfAborted(); resources.requireFiles(); };
  try {
    await resources.file(brainDirectory, true); current();
    await resources.file(engine, true); current();
    const parent = await resources.file(join(engine, "brain.json")); current();
    const stage = join(engine, "mini-connected-sources");
    await resources.file(stage, true); current();
    const manifest = await resources.file(join(stage, "mini-connected-sources.json")); current();
    const parentBytes = Number(parent.stat.size), manifestBytes = Number(manifest.stat.size), budget = 48 * (parentBytes + manifestBytes) + 2 * 1024 * 1024;
    if ([parentBytes, manifestBytes].some(bytes => !Number.isSafeInteger(bytes) || bytes < 2 ||
        bytes > bufferConstants.MAX_LENGTH || bytes > bufferConstants.MAX_STRING_LENGTH))
      throw new Error("Connected Mini committed Root exceeds the available exact read extent.");
    await admitWholeBrainCatalogMemory(options, budget, "Connected Mini committed Root, retained descriptor and SQLite window"); current();
    const readHeld = async (file: HeldFile, bytes: number) => {
      const buffer = Buffer.allocUnsafeSlow(bytes);
      for (let offset = 0; offset < bytes;) {
        const part = await file.handle.read(buffer, offset, Math.min(chunkBytes, bytes - offset), offset);
        current(); if (!part.bytesRead) throw new Error("Connected Mini committed metadata ended before its selected extent.");
        offset += part.bytesRead;
      }
      return buffer;
    };
    const buffer = resources.buffer = await readHeld(parent, parentBytes);
    if (hash(buffer) !== source.selectedRootSha256) throw new Error("Connected Mini recovery no longer selects its verified saved Root.");
    const decoder = new TextDecoder("utf-8", { fatal: true });
    if (decoder.decode(await readHeld(manifest, manifestBytes)) !== canonicalBasicData(source.descriptor))
      throw new Error("Connected Mini recovery no longer holds its verified retained source descriptor.");
    const raw = decoder.decode(buffer), metadata = record(JSON.parse(raw));
    if (metadata.format !== connectedMiniRootFormat || metadata.formatVersion !== 1 || metadata.brain_id !== owner ||
        metadata.architectureSha256 !== source.descriptor.sha256) throw new Error("Connected Mini recovery Root has another saved graph.");
    let conversationRoot = metadata, conversationRaw = raw;
    if (paused) {
      const { connectedExecution, ...base } = metadata, selector = record(connectedExecution), baseRaw = canonicalBasicData(base);
      if (source.suspendedCheckpointId !== paused.checkpointId || canonicalBasicData(metadata) !== raw ||
          !isDeepStrictEqual(selector, { format: "omni-mini-connected-execution-selection", version: 1,
            checkpointId: paused.checkpointId, turnId: paused.turnId, manifestSha256: paused.manifestSha256,
            bytes: paused.manifestBytes, sourceRootSha256: paused.sourceSha256 }) || hash(Buffer.from(baseRaw)) !== paused.sourceSha256)
        throw new Error("Connected Mini visual pause lost its exact Root-selected application state.");
      // Re-hold the same manifest alongside the SQLite image. A concurrent
      // replacement cannot preserve this ownership proof across the read.
      const scope = join(engine, ".execution"), capsule = join(scope, paused.checkpointId);
      await resources.file(scope, true); current(); await resources.file(capsule, true); current();
      const file = await resources.file(join(capsule, `m-${paused.manifestSha256}.json`)); current();
      if (file.stat.size !== BigInt(paused.manifestBytes)) throw new Error("Connected Mini visual pause changed its original manifest size.");
      const checksum = createHash("sha256"), chunk = Buffer.allocUnsafeSlow(chunkBytes);
      for (let offset = 0; offset < paused.manifestBytes;) {
        const part = await file.handle.read(chunk, 0, Math.min(chunk.length, paused.manifestBytes - offset), offset);
        current(); if (!part.bytesRead) throw new Error("Connected Mini visual pause changed its original manifest bytes.");
        checksum.update(chunk.subarray(0, part.bytesRead)); offset += part.bytesRead;
      }
      if (checksum.digest("hex") !== paused.manifestSha256) throw new Error("Connected Mini visual pause manifest checksum differs.");
      conversationRoot = base; conversationRaw = baseRaw;
    }
    const selection = Object.hasOwn(conversationRoot, "applicationState")
      ? await openSelectedMiniConversation(engine, conversationRaw, conversationRoot, { brainId: owner, executionId: null }, resources, current) : undefined;
    current(); const result = await use(selection, current, budget); current(); return result;
  } finally { await resources.close(); }
}

const miniInlineReceiptDirectory = ".mini-connected-inline-receipts";
const miniInlineOutputFields = ["shape", "seed", "randomlyInitialized", "initialization", "trainingSteps", "ideaSeed", "qualityNote",
  "mediaOutputPlan", "mediaOutput", "containerFallback", "synchronizedAudio", "mediaTimeline", "generationPerformance", "inlineExecutionDevice",
  "authoritativeAcceleratorIsolated"];

/** A local operational terminal receipt, never a new Worker request or grant. */
export async function readRecoveredMiniInlineArtifact(brainDirectory: string, source: SavedMiniConnectedSource,
  original: UnresolvedNativeToolIntent, modality: string, options: WholeBrainCatalogReadOptions): Promise<{
    readonly jobId: string; readonly finishedAt: string; readonly attentionEpoch: number; readonly output: RecordValue;
  } | undefined> {
  requireReadUnresolvedNativeToolIntent(original);
  const owner = identifier(source.brainId), engine = join(brainDirectory, "engine"), directory = join(engine, miniInlineReceiptDirectory);
  if (basename(brainDirectory) !== owner || realpathSync(brainDirectory) !== brainDirectory || source.descriptor.formatVersion !== 9 ||
      source.descriptor.graphId !== owner || original.binding.brainId !== owner || !digest.test(source.selectedRootSha256))
    throw new Error("Connected Mini inline recovery requires its original verified local owner.");
  const proof = new ProofResources();
  const current = () => { options.signal?.throwIfAborted(); proof.requireFiles(); };
  try {
    await proof.file(brainDirectory, true); await proof.file(engine, true); current();
    if (!lstatSync(directory, { throwIfNoEntry: false })) return undefined;
    await proof.file(directory, true); current();
    const receiptPath = join(directory, `${original.executionId}.json`);
    if (!lstatSync(receiptPath, { throwIfNoEntry: false })) return undefined;
    const receiptFile = await proof.file(receiptPath), parent = await proof.file(join(engine, "brain.json")); current();
    const receiptBytes = Number(receiptFile.stat.size), parentBytes = Number(parent.stat.size);
    if (!Number.isSafeInteger(receiptBytes) || receiptBytes < 2 || receiptBytes > 65536 || receiptFile.stat.nlink !== 1n ||
        !Number.isSafeInteger(parentBytes) || parentBytes < 2 || parentBytes > bufferConstants.MAX_STRING_LENGTH)
      throw new Error("Connected Mini inline recovery lost its bounded receipt or saved Root.");
    await admitWholeBrainCatalogMemory(options, 24 * (receiptBytes + parentBytes) + 2 * chunkBytes, "Connected Mini inline terminal file receipt"); current();
    const readHeld = async (source: HeldFile, bytes: number) => {
      const buffer = Buffer.allocUnsafeSlow(bytes);
      for (let offset = 0; offset < bytes;) {
        const part = await source.handle.read(buffer, offset, Math.min(chunkBytes, bytes - offset), offset);
        current(); if (!part.bytesRead) throw new Error("Connected Mini inline receipt changed while reading.");
        offset += part.bytesRead;
      }
      return buffer;
    };
    const decode = new TextDecoder("utf-8", { fatal: true }), rawParent = await readHeld(parent, parentBytes);
    if (hash(rawParent) !== source.selectedRootSha256) throw new Error("Connected Mini inline recovery lost its selected saved Root.");
    const metadata = record(JSON.parse(decode.decode(rawParent)));
    const receipt = record(JSON.parse(decode.decode(await readHeld(receiptFile, receiptBytes))));
    const attentionEpoch = Object.hasOwn(metadata, MINI_CONNECTED_ATTENTION_FIELD)
      ? checkedMiniConnectedFreshAttention(metadata[MINI_CONNECTED_ATTENTION_FIELD]).epoch : 0;
    if (metadata.format !== connectedMiniRootFormat || metadata.formatVersion !== 1 || metadata.brain_id !== owner ||
        metadata.architectureSha256 !== source.descriptor.sha256 || !exactFields(receipt,
          ["format", "version", "binding", "executionId", "intentSha256", "architectureSha256", "attentionEpoch", "jobId", "artifactPath", "artifactBytes", "artifactIdentity", "output", "finishedAt"]) ||
        receipt.format !== "omni-mini-connected-inline-artifact" || receipt.version !== 1 ||
        !isDeepStrictEqual(receipt.binding, original.binding) || receipt.executionId !== original.executionId || receipt.intentSha256 !== original.intentSha256 ||
        receipt.architectureSha256 !== source.descriptor.sha256 || receipt.attentionEpoch !== attentionEpoch)
      throw new Error("Connected Mini inline receipt changed its exact Main intent, graph, or attention epoch.");
    const jobId = identifier(receipt.jobId), output = record(receipt.output), finishedAt = receipt.finishedAt;
    const expectedSuffix = modality === "image" && output.mimeType === "image/png" || modality === "video" && output.mimeType === "image/apng" ? "png"
      : modality === "audio" && output.mimeType === "audio/wav" ? "wav" : modality === "video" && output.mimeType === "video/mp4" ? "mp4" : undefined;
    if (!exactFields(output, ["brainId", "modality", "mimeType", "artifactSha256", "neuralActionId", "generatedDuringChat"], miniInlineOutputFields) ||
        output.brainId !== owner || output.modality !== modality || output.neuralActionId !== original.binding.nativeActionId || output.generatedDuringChat !== true ||
        typeof output.artifactSha256 !== "string" || !digest.test(output.artifactSha256) || !expectedSuffix || typeof receipt.artifactPath !== "string" ||
        !new RegExp(`^artifacts/(?:[a-f0-9]{32}|[a-f0-9]{64})\\.${expectedSuffix}$`).test(receipt.artifactPath) ||
        typeof receipt.artifactBytes !== "number" || !Number.isSafeInteger(receipt.artifactBytes) || receipt.artifactBytes < 1 ||
        typeof finishedAt !== "string" || !Number.isFinite(Date.parse(finishedAt)) || !(Date.parse(finishedAt) >= Date.parse(original.startedAt)))
      throw new Error("Connected Mini inline receipt is not its original terminal file outcome.");
    await proof.file(join(engine, "artifacts"), true); current();
    const file = await proof.file(join(engine, receipt.artifactPath)); current();
    if (file.stat.size !== BigInt(receipt.artifactBytes) || file.stat.nlink !== 1n)
      throw new Error("Connected Mini inline receipt changed its original artifact extent.");
    const buffer = Buffer.allocUnsafeSlow(chunkBytes), checksum = createHash("sha256");
    for (let offset = 0; offset < receipt.artifactBytes;) {
      const part = await file.handle.read(buffer, 0, Math.min(buffer.length, receipt.artifactBytes - offset), offset);
      current(); if (!part.bytesRead) throw new Error("Connected Mini inline artifact ended before its exact extent.");
      checksum.update(buffer.subarray(0, part.bytesRead)); offset += part.bytesRead;
    }
    if (checksum.digest("hex") !== output.artifactSha256) throw new Error("Connected Mini terminal artifact checksum differs.");
    if (!isDeepStrictEqual(receipt.artifactIdentity, [file.stat.dev, file.stat.ino, file.stat.mtimeNs].map(String)))
      throw new Error("Connected Mini terminal artifact is not the original published file.");
    return Object.freeze({ jobId, finishedAt, attentionEpoch, output: Object.freeze({ ...output, path: file.path }) });
  } finally { await proof.close(); }
}

/** Selected native count only; host presentation does not rewrite outer Brain JSON. */
export async function readSelectedMiniInferenceCount(brainDirectory: string, source: SavedMiniConnectedSource,
  options: WholeBrainCatalogReadOptions = {}): Promise<number> {
  // Explicit cold reattachment after a visual pause still owes the original
  // selected inference counter. The paused Root, never old host counters,
  // authorizes the same database image and the exact current checkpoint.
  const paused = source.suspendedCheckpointId ? await readSavedMiniConnectedExecutionManifest(brainDirectory, source.descriptor,
    source.selectedRootSha256, options) : undefined;
  if (paused && paused.checkpointId !== source.suspendedCheckpointId)
    throw new Error("Connected Mini Resume lost its selected inference count source.");
  return withSelectedMiniRecovery(brainDirectory, source, options, async selection =>
    selectedMiniInferenceCount(selection?.database, source.brainId), paused);
}

export interface ConnectedMiniIdleSpeechProof {
  readonly message: ChatMessage;
  readonly jobId: string;
  readonly traceId: string;
  readonly outputTokens: number;
}

function selectedMiniIdleReader(database: DatabaseSync, imageBytes: number, budget: number,
  options: WholeBrainCatalogReadOptions, current: () => void, ignoreExcluded = false) {
  return async (entryKey: string, entryKind: "trace" | "message", limit: number) => {
    const extent = database.prepare(`SELECT sequence, attention_epoch, kind=? AS own,
      octet_length(created_at) AS time_bytes, octet_length(payload_sha256) AS payload_bytes,
      octet_length(previous_sha256) AS previous_bytes, octet_length(row_sha256) AS row_bytes,
      CASE typeof(payload_json) WHEN 'text' THEN octet_length(payload_json) END AS bytes,
      (EXISTS(SELECT 1 FROM unlearning_redactions WHERE entry_key=e.entry_key)
        OR EXISTS(SELECT 1 FROM unlearning_learning_exclusions WHERE entry_key=e.entry_key)) AS excluded
      FROM entries e WHERE entry_key=?`).get(entryKind, entryKey);
    if (extent?.excluded === 1 && ignoreExcluded) return undefined;
    if (!extent || extent.own !== 1 || extent.excluded !== 0 || typeof extent.sequence !== "number" ||
        !Number.isSafeInteger(extent.sequence) || extent.sequence < 1 || typeof extent.attention_epoch !== "number" ||
        !Number.isSafeInteger(extent.attention_epoch) || extent.attention_epoch < 0 ||
        typeof extent.time_bytes !== "number" || !Number.isSafeInteger(extent.time_bytes) ||
        extent.time_bytes < 1 || extent.time_bytes > 128 || extent.payload_bytes !== 64 || extent.previous_bytes !== 64 ||
        extent.row_bytes !== 64 || typeof extent.bytes !== "number" || !Number.isSafeInteger(extent.bytes) || extent.bytes < 2 ||
        extent.bytes > Math.min(limit, imageBytes, bufferConstants.MAX_STRING_LENGTH))
      throw new Error("Connected Mini idle output lost its exact eligible selected ledger row.");
    const { sequence, attention_epoch: attentionEpoch, bytes } = extent;
    await admitWholeBrainCatalogMemory(options, budget + 16 * bytes, "Connected Mini selected idle ledger row"); current();
    const row = database.prepare(`SELECT created_at, payload_sha256, previous_sha256, row_sha256, CAST(payload_json AS BLOB) AS payload
      FROM entries WHERE sequence=? AND entry_key=?`).get(sequence, entryKey);
    if (!row || typeof row.created_at !== "string" || !Number.isFinite(Date.parse(row.created_at)) ||
        typeof row.payload_sha256 !== "string" || !digest.test(row.payload_sha256) ||
        typeof row.previous_sha256 !== "string" || !digest.test(row.previous_sha256) ||
        !(row.payload instanceof Uint8Array) || row.payload.byteLength !== bytes ||
        hash(Buffer.from(JSON.stringify({ attentionEpoch, createdAt: row.created_at, entryKey, kind: entryKind,
          payloadSha256: row.payload_sha256, previousSha256: row.previous_sha256, sequence }))) !== row.row_sha256)
      throw new Error("Connected Mini idle output ledger row commitment differs.");
    const raw = Buffer.from(row.payload.buffer, row.payload.byteOffset, bytes);
    if (hash(raw) !== row.payload_sha256) throw new Error("Connected Mini idle output payload commitment differs.");
    return { value: record(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw))), createdAt: row.created_at, attentionEpoch, sequence };
  };
}

type SelectedMiniIdleRow = NonNullable<Awaited<ReturnType<ReturnType<typeof selectedMiniIdleReader>>>>;
function requireSelectedMiniIdleCue(rehearsal: SelectedMiniIdleRow, output: SelectedMiniIdleRow, receipt: RecordValue) {
  const origin = record(rehearsal.value.rehearsal);
  if (rehearsal.sequence >= output.sequence || rehearsal.attentionEpoch !== output.attentionEpoch ||
      rehearsal.value.id !== receipt.rehearsalId || rehearsal.value.kind !== "connected-mini-idle-rehearsal" ||
      rehearsal.value.attention_epoch !== output.attentionEpoch || origin.operationId !== receipt.rehearsalId ||
      origin.attentionEpoch !== output.attentionEpoch || origin.sourceRowSha256 !== receipt.sourceRowSha256 || origin.promptFree !== true ||
      (rehearsal.value.cueSha256 !== undefined && rehearsal.value.cueSha256 !== receipt.cueSha256))
    throw new Error("Connected Mini idle output lost its original selected latent cue.");
}

/** Idle output contains only a brain message. Read the canonical bytes from
 * the actual selected application ledger, including after a lost Worker ACK. */
export async function withSelectedMiniIdleSpeech<T>(brainDirectory: string, source: SavedMiniConnectedSource,
  expected: RecordValue | undefined, options: WholeBrainCatalogReadOptions,
  use: (proof: ConnectedMiniIdleSpeechProof | undefined, requireCurrent: () => void) => Promise<T>): Promise<T> {
  const kind = "connected-mini-idle-speech";
  if (source.suspendedCheckpointId || expected && (typeof expected.traceId !== "string" || !digest.test(expected.traceId)))
    throw new Error("Connected Mini idle speech requires its original quiescent selected source.");
  return withSelectedMiniRecovery(brainDirectory, source, options, async (selected, current, budget) => {
    if (!selected) return use(undefined, current);
    const { database, imageBytes } = selected;
    const latest = expected ? `trace:${expected.traceId}` : database.prepare(`SELECT entry_key FROM entries
      WHERE kind='trace' AND CASE WHEN octet_length(payload_json) BETWEEN 2 AND 4096 AND json_valid(payload_json)
      THEN json_extract(payload_json,'$.kind')=? ELSE 0 END ORDER BY sequence DESC LIMIT 1`).get(kind)?.entry_key;
    if (latest === undefined) return use(undefined, current);
    if (typeof latest !== "string" || !/^trace:[a-f0-9]{64}$/.test(latest))
      throw new Error("Connected Mini idle speech lost its exact native trace identity.");
    const read = selectedMiniIdleReader(database, imageBytes, budget, options, current, !expected);
    const trace = await read(latest, "trace", 4096);
    if (!trace) return use(undefined, current);
    const text = trace.value, receipt = record(text.idleSpeech);
    const checksumFields = ["jobId", "messageId", "traceId", "beforeRootSha256", "rehearsalId", "sourceRowSha256",
      "cueSha256", "textSha256", "parameterChecksum"];
    if (!exactFields(text, ["id", "kind", "created_at", "attention_epoch", "idleSpeech"]) || text.kind !== kind ||
        text.created_at !== trace.createdAt || text.attention_epoch !== trace.attentionEpoch ||
        !exactFields(receipt, ["format", "version", "brainId", "attentionEpoch", "outputTokens", "talkConfidence", "computeDemand", "promptFree", ...checksumFields]) ||
        receipt.format !== "omni-mini-connected-idle-speech" || receipt.version !== 1 || receipt.brainId !== source.brainId ||
        receipt.attentionEpoch !== trace.attentionEpoch || receipt.promptFree !== true ||
        checksumFields.some(key => typeof receipt[key] !== "string" || !digest.test(receipt[key])) ||
        !Number.isSafeInteger(receipt.outputTokens) || Number(receipt.outputTokens) < 1 ||
        ![receipt.talkConfidence, receipt.computeDemand].every(value => typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1))
      throw new Error("Connected Mini idle speech receipt differs from its actual source scope.");
    const jobId = hash(Buffer.from(`${source.brainId}\0${trace.attentionEpoch}\0${receipt.rehearsalId}\0mini-idle-speech-v1`));
    const traceId = hash(Buffer.from(`${source.brainId}\0${jobId}\0mini-idle-speech-trace-v1`));
    const outputTokens = Number(receipt.outputTokens);
    if (text.id !== traceId || latest !== `trace:${traceId}` || receipt.jobId !== jobId || receipt.messageId !== jobId ||
        receipt.traceId !== traceId || receipt.beforeRootSha256 === source.selectedRootSha256 ||
        expected && !isDeepStrictEqual(expected, { ...receipt, afterRootSha256: source.selectedRootSha256 }))
      throw new Error("Connected Mini idle speech changed its original message or selected Root.");
    const rehearsal = await read(`trace:${receipt.rehearsalId}`, "trace", 4096);
    if (!rehearsal) return use(undefined, current);
    requireSelectedMiniIdleCue(rehearsal, trace, receipt);
    const saved = await read(`message:${jobId}`, "message", imageBytes);
    if (!saved) return use(undefined, current);
    const row = saved.value, content = row.content;
    if (!exactFields(row, ["id", "role", "content", "created_at", "attention_epoch"]) || row.id !== jobId || row.role !== "brain" ||
        row.created_at !== trace.createdAt || row.attention_epoch !== trace.attentionEpoch || saved.createdAt !== trace.createdAt ||
        saved.attentionEpoch !== trace.attentionEpoch || saved.sequence >= trace.sequence || typeof content !== "string" || !content.trim() ||
        content.includes("\0") || Buffer.byteLength(content, "utf8") !== outputTokens || hash(Buffer.from(content, "utf8")) !== receipt.textSha256)
      throw new Error("Connected Mini idle speech differs from its selected native brain message.");
    current();
    return use(Object.freeze({ jobId, traceId, outputTokens, message: Object.freeze({ id: jobId, role: "brain", content,
      createdAt: trace.createdAt, attentionEpoch: trace.attentionEpoch, runtime: "adaptive-core", status: "complete" } satisfies ChatMessage) }), current);
  });
}

/** Never used on recovery: a persisted plan is evidence, not a second tool grant. */
export async function withSelectedMiniIdleTool<T>(brainDirectory: string, source: SavedMiniConnectedSource,
  expected: RecordValue, options: WholeBrainCatalogReadOptions,
  use: (action: RecordValue, requireCurrent: () => void) => Promise<T>): Promise<T> {
  const { traceId } = expected;
  if (source.suspendedCheckpointId || typeof traceId !== "string" || !digest.test(traceId))
    throw new Error("Connected Mini idle tool needs its original quiescent selected source.");
  return withSelectedMiniRecovery(brainDirectory, source, options, async (selected, current, budget) => {
    if (!selected) throw new Error("Connected Mini idle tool has no actual selected native ledger.");
    const read = selectedMiniIdleReader(selected.database, selected.imageBytes, budget, options, current);
    const trace = await read(`trace:${traceId}`, "trace", selected.imageBytes);
    if (!trace) throw new Error("Connected Mini idle tool has no selected native trace.");
    const text = trace.value, receipt = record(text.idleTool);
    const checksums = ["jobId", "traceId", "beforeRootSha256", "rehearsalId", "sourceRowSha256", "cueSha256", "parameterChecksum"];
    if (!exactFields(text, ["id", "kind", "created_at", "attention_epoch", "idleTool"]) || text.id !== traceId ||
        text.kind !== "connected-mini-idle-tool" || text.created_at !== trace.createdAt || text.attention_epoch !== trace.attentionEpoch ||
        !exactFields(receipt, ["format", "version", "brainId", "attentionEpoch", "promptFree", "action", ...checksums]) ||
        receipt.format !== "omni-mini-connected-idle-tool" || receipt.version !== 1 || receipt.brainId !== source.brainId ||
        receipt.attentionEpoch !== trace.attentionEpoch || receipt.promptFree !== true || receipt.traceId !== traceId ||
        checksums.some(key => typeof receipt[key] !== "string" || !digest.test(receipt[key])) ||
        receipt.beforeRootSha256 === source.selectedRootSha256 ||
        !isDeepStrictEqual(expected, { ...receipt, afterRootSha256: source.selectedRootSha256 }))
      throw new Error("Connected Mini idle tool differs from its exact selected native proposal.");
    const jobId = hash(Buffer.from(`${source.brainId}\0${trace.attentionEpoch}\0${receipt.rehearsalId}\0mini-idle-speech-v1`));
    if (receipt.jobId !== jobId || traceId !== hash(Buffer.from(`${source.brainId}\0${jobId}\0mini-idle-tool-trace-v1`)))
      throw new Error("Connected Mini idle tool lost its original same-cue identity.");
    const rehearsal = await read(`trace:${receipt.rehearsalId}`, "trace", 4096);
    if (!rehearsal) throw new Error("Connected Mini idle tool cannot use an excluded rehearsal cue.");
    requireSelectedMiniIdleCue(rehearsal, trace, receipt);
    current();
    return use(record(receipt.action), current);
  });
}

type MiniEffectFreeRecoveryTarget = Readonly<{
  turnId: string; inputSha256: string; checkpointId: string; pausedRootSha256: string; manifestSha256: string;
  settledReadOnlyTools?: true;
  /** Exact original Worker marker carried as passive evidence by a verified re-key. */
  historicalOwner?: string;
}>;

/** A new, actual Worker boundary proof; absence of actions in a final trace alone is not evidence. */
export async function selectedMiniEffectFreeRecovery(brainDirectory: string, source: SavedMiniConnectedSource,
  expected: MiniEffectFreeRecoveryTarget, options: WholeBrainCatalogReadOptions = {}): Promise<boolean> {
  if (source.suspendedCheckpointId !== undefined || !id.test(expected.turnId) || !/^[a-f0-9]{32}$/.test(expected.checkpointId) ||
      (expected.historicalOwner !== undefined && (!id.test(expected.historicalOwner) || expected.historicalOwner === source.brainId)) ||
      ![expected.inputSha256, expected.pausedRootSha256, expected.manifestSha256].every(value => digest.test(value))) return false;
  const markerOwner = expected.historicalOwner ?? source.brainId;
  const markerId = hash(Buffer.from(`${markerOwner}\0${expected.turnId}\0mini-pause-resume-recovery-v1`, "utf8"));
  return withSelectedMiniRecovery(brainDirectory, source, options, async (selection, current, budget) => {
    if (!selection) return false;
    const { database, imageBytes } = selection;
    if (!database.prepare("SELECT 1 FROM entries WHERE entry_key=? AND kind='trace'").get(`trace:${markerId}`)) return false;
    const { receipt, attentionEpoch, numbered } = selectedMiniTurnBindings(database, imageBytes,
      { brainId: source.brainId, turnId: expected.turnId, inputSha256: expected.inputSha256 }, current);
    if (receipt.inferenceCount !== selectedMiniInferenceCount(database, source.brainId) || receipt.selfWaitId !== undefined ||
        receipt.generationEnd === "no-reply") return false;
    const binding = numbered("trace", markerId);
    if (binding.attentionEpoch !== attentionEpoch || binding.bytes > 2048 || binding.createdAt !== receipt.committedAt) return false;
    if (expected.settledReadOnlyTools &&
        database.prepare("SELECT sequence FROM entries ORDER BY sequence DESC LIMIT 1").get()?.sequence !== binding.sequence) return false;
    await admitWholeBrainCatalogMemory(options, budget + 16 * binding.bytes, "Connected Mini effect-free completion proof"); current();
    const marker = selectedMiniRecoveryPayload(database, { ...binding, field: "trace", identifier: markerId }, expected.turnId, attentionEpoch);
    if (!exactFields(marker, ["id", "kind", "turn_id", "created_at", "attention_epoch", "recovery"]) ||
        marker.kind !== "mini-connected-effect-free-resume" || marker.created_at !== binding.createdAt) return false;
    const recovery = record(marker.recovery);
    return isDeepStrictEqual(recovery, { format: "omni-mini-effect-free-resume", version: 1, brainId: markerOwner,
      turnId: expected.turnId, inputSha256: expected.inputSha256, checkpointId: expected.checkpointId,
      pausedRootSha256: expected.pausedRootSha256, manifestSha256: expected.manifestSha256,
      ...(expected.settledReadOnlyTools ? { settledReadOnlyTools: true } : {}),
      inferenceCount: receipt.inferenceCount, completionTraceId: receipt.traceId });
  });
}

export interface ConnectedMiniTeachFactProof {
  readonly createdAt: string;
  readonly receipt: TeachFactReceipt;
}

/** Read exactly one eligible Teach marker from the held immutable selected application image. */
export async function withSelectedMiniTeachFactReceipt<T>(brainDirectory: string, source: SavedMiniConnectedSource,
  request: TeachFactRequest, options: WholeBrainCatalogReadOptions,
  use: (proof: ConnectedMiniTeachFactProof | undefined, requireCurrent: () => void) => Promise<T>): Promise<T> {
  if (request.brainId !== source.brainId || !id.test(request.requestId) || source.suspendedCheckpointId !== undefined)
    throw new Error("Connected Mini Teach needs its exact quiescent saved owner.");
  const traceId = hash(Buffer.from(`${request.brainId}\0${request.requestId}\0teach-fact-v1`, "utf8")), entryKey = `trace:${traceId}`;
  return withSelectedMiniRecovery(brainDirectory, source, options, async (selected, current, budget) => {
    if (!selected) return use(undefined, current);
    const { database, imageBytes } = selected, regions = source.descriptor.regions;
    const row = database.prepare(`SELECT sequence, attention_epoch, kind='trace' AS own_kind,
      octet_length(created_at) AS time_bytes, octet_length(payload_sha256) AS payload_bytes,
      octet_length(previous_sha256) AS previous_bytes, octet_length(row_sha256) AS row_bytes,
      CASE typeof(payload_json) WHEN 'text' THEN octet_length(payload_json) END AS json_bytes,
      (EXISTS(SELECT 1 FROM unlearning_redactions WHERE entry_key=e.entry_key)
        OR EXISTS(SELECT 1 FROM unlearning_learning_exclusions WHERE entry_key=e.entry_key)) AS excluded
      FROM entries e WHERE entry_key=?`).get(entryKey);
    if (!row) return use(undefined, current);
    const { sequence, attention_epoch: attentionEpoch, json_bytes: bytes } = row;
    if (row.own_kind !== 1 || row.excluded !== 0 || typeof sequence !== "number" || !Number.isSafeInteger(sequence) || sequence < 1 ||
        typeof attentionEpoch !== "number" || !Number.isSafeInteger(attentionEpoch) || attentionEpoch < 0 ||
        typeof row.time_bytes !== "number" || row.time_bytes < 1 || row.time_bytes > 128 || row.payload_bytes !== 64 ||
        row.previous_bytes !== 64 || row.row_bytes !== 64 || typeof bytes !== "number" || !Number.isSafeInteger(bytes) ||
        bytes < 2 || bytes > Math.min(imageBytes, 4096 + 512 * regions.length)) {
      throw new Error("Connected Mini Teach has no exact eligible native receipt row.");
    }
    await admitWholeBrainCatalogMemory(options, budget + 16 * bytes, "Connected Mini selected Teach receipt"); current();
    const header = database.prepare(`SELECT created_at, payload_sha256, previous_sha256, row_sha256, CAST(payload_json AS BLOB) AS payload
      FROM entries WHERE sequence=? AND entry_key=? AND kind='trace'`).get(sequence, entryKey);
    if (!header || typeof header.created_at !== "string" || !Number.isFinite(Date.parse(header.created_at)) ||
        typeof header.payload_sha256 !== "string" || !digest.test(header.payload_sha256) ||
        typeof header.previous_sha256 !== "string" || !digest.test(header.previous_sha256) ||
        !(header.payload instanceof Uint8Array) || header.payload.byteLength !== bytes ||
        hash(Buffer.from(JSON.stringify({ attentionEpoch, createdAt: header.created_at, entryKey, kind: "trace",
          payloadSha256: header.payload_sha256, previousSha256: header.previous_sha256, sequence }))) !== header.row_sha256) {
      throw new Error("Connected Mini Teach native receipt row checksum differs.");
    }
    const raw = Buffer.from(header.payload.buffer, header.payload.byteOffset, bytes);
    if (hash(raw) !== header.payload_sha256) throw new Error("Connected Mini Teach native payload checksum differs.");
    const traceJson = new TextDecoder("utf-8", { fatal: true }).decode(raw), trace = record(JSON.parse(traceJson));
    if (!exactFields(trace, ["id", "kind", "created_at", "attention_epoch", "teachFactReceipt", "regions"]) || trace.id !== traceId ||
        trace.kind !== "connected-mini-teach-fact" || trace.created_at !== header.created_at || trace.attention_epoch !== attentionEpoch ||
        canonicalBasicData(trace) !== traceJson || !Array.isArray(trace.regions) || trace.regions.length !== regions.length || trace.regions.some((value, index) => {
          const row = record(value), regionId = `mini-region-${index}`;
          return !exactFields(row, ["regionId", "assemblyId"]) || row.regionId !== regionId || typeof row.assemblyId !== "string" ||
            !row.assemblyId.startsWith(`${regionId}/`) || !/^[a-f0-9]{24}$/.test(row.assemblyId.slice(regionId.length + 1));
        })) throw new Error("Connected Mini Teach does not select its exact original regional associations.");
    const receipt = checkedTeachFactReceipt(trace.teachFactReceipt, request);
    const sourceBytes = Buffer.byteLength(request.text, "utf8");
    if (receipt.tokenCount !== sourceBytes + 2 || receipt.context.capacityTokens !== source.contextWindowTokens ||
        receipt.learning.parameterSteps > sourceBytes + 1)
      throw new Error("Connected Mini Teach receipt exceeds its bounded native context or training windows.");
    current(); return use({ createdAt: header.created_at, receipt }, current);
  });
}

export interface ConnectedMiniImageIngestTarget {
  readonly transactionKey: string;
  readonly contentSha256: string;
  readonly sourceName: string;
  /** Required for a fresh RPC acknowledgement; a cold retry may read a later Root. */
  readonly selectedRootSha256?: string;
}

interface ConnectedMiniImageIngestRegion {
  readonly regionId: string;
  readonly windowAssemblyId: string;
  readonly wholeRecordAssemblyId: string;
}

interface ConnectedMiniFileIngestProofBase {
  readonly id: string;
  readonly selectedRootSha256: string;
  readonly createdAt: string;
  readonly loss: number;
  readonly preparedPlugin?: ConnectedMiniPreparedJsonl;
  readonly parserAlias?: ConnectedMiniParserAlias;
}

export interface ConnectedMiniImageIngestProof extends ConnectedMiniFileIngestProofBase {
  readonly regions: readonly ConnectedMiniImageIngestRegion[];
  readonly audio?: never;
  readonly video?: never;
  readonly text?: never;
  readonly csv?: never;
  readonly jsonl?: never;
  readonly parquet?: never;
  readonly arrow?: never;
  readonly pdf?: never;
  readonly sqlite?: never;
}

interface ConnectedMiniWindowedIngestProof extends ConnectedMiniFileIngestProofBase {
  readonly regions: readonly Readonly<{ regionId: string; windowAssemblyIds: readonly string[]; wholeRecordAssemblyId: string }>[];
  readonly text?: never;
  readonly csv?: never;
  readonly jsonl?: never;
  readonly parquet?: never;
  readonly arrow?: never;
  readonly pdf?: never;
  readonly sqlite?: never;
}
export interface ConnectedMiniAudioIngestProof extends ConnectedMiniWindowedIngestProof {
  readonly audio: ConnectedMiniPcmWavReceipt;
  readonly video?: never;
}
export interface ConnectedMiniVideoIngestProof extends ConnectedMiniWindowedIngestProof {
  readonly audio?: never;
  readonly video: ConnectedMiniGifReceipt;
}
interface ConnectedMiniDocumentIngestProof extends ConnectedMiniFileIngestProofBase {
  readonly audio?: never;
  readonly video?: never;
  readonly regions: readonly Readonly<{ regionId: string; wholeRecordAssemblyId: string }>[];
}
export interface ConnectedMiniTextIngestProof extends ConnectedMiniDocumentIngestProof {
  readonly text: ConnectedMiniTextReceipt;
  readonly csv?: never;
  readonly jsonl?: never;
  readonly parquet?: never;
  readonly arrow?: never;
  readonly pdf?: never;
  readonly sqlite?: never;
}
interface ConnectedMiniCsvIngestProof extends ConnectedMiniDocumentIngestProof {
  readonly text?: never;
  readonly csv: ConnectedMiniCsvReceipt;
  readonly jsonl?: never;
  readonly parquet?: never;
  readonly arrow?: never;
  readonly pdf?: never;
  readonly sqlite?: never;
}
interface ConnectedMiniJsonlIngestProof extends ConnectedMiniDocumentIngestProof {
  readonly text?: never;
  readonly csv?: never;
  readonly jsonl: ConnectedMiniJsonlReceipt;
  readonly parquet?: never;
  readonly arrow?: never;
  readonly pdf?: never;
  readonly sqlite?: never;
}
interface ConnectedMiniParquetIngestProof extends ConnectedMiniDocumentIngestProof {
  readonly text?: never;
  readonly csv?: never;
  readonly jsonl?: never;
  readonly parquet: ConnectedMiniJsonlReceipt;
  readonly arrow?: never;
  readonly pdf?: never;
  readonly sqlite?: never;
}
interface ConnectedMiniArrowIngestProof extends ConnectedMiniDocumentIngestProof {
  readonly text?: never;
  readonly csv?: never;
  readonly jsonl?: never;
  readonly parquet?: never;
  readonly arrow: ConnectedMiniJsonlReceipt;
  readonly pdf?: never;
  readonly sqlite?: never;
}
interface ConnectedMiniPdfIngestProof extends ConnectedMiniDocumentIngestProof {
  readonly text?: never;
  readonly csv?: never;
  readonly jsonl?: never;
  readonly parquet?: never;
  readonly arrow?: never;
  readonly pdf: ConnectedMiniCsvReceipt;
  readonly sqlite?: never;
}
interface ConnectedMiniSqliteIngestProof extends ConnectedMiniDocumentIngestProof {
  readonly text?: never;
  readonly csv?: never;
  readonly jsonl?: never;
  readonly parquet?: never;
  readonly arrow?: never;
  readonly pdf?: never;
  readonly sqlite: ConnectedMiniCsvReceipt;
}
export type ConnectedMiniFileIngestProof = ConnectedMiniImageIngestProof | ConnectedMiniAudioIngestProof | ConnectedMiniVideoIngestProof |
  ConnectedMiniTextIngestProof | ConnectedMiniCsvIngestProof | ConnectedMiniJsonlIngestProof | ConnectedMiniParquetIngestProof |
  ConnectedMiniArrowIngestProof | ConnectedMiniPdfIngestProof | ConnectedMiniSqliteIngestProof;
export type ConnectedMiniFileIngestTarget = ConnectedMiniImageIngestTarget &
  Readonly<{ supervisedFineTuning?: true }> &
  Readonly<{ previousEpochTransactionKey?: string; preparedPlugin?: ConnectedMiniPreparedJsonl; parserAlias?: ConnectedMiniParserAlias }> & (Readonly<{ kind?: "image"; sourceBytes?: never }> |
  Readonly<{ kind: "audio" | "video" | "gif" | ConnectedMiniDocumentKind; sourceBytes: number }>);

export type ConnectedMiniParserMediaTarget = ConnectedMiniImageIngestTarget & Readonly<{
  originalBytes: number;
  preparedMedia: ConnectedMiniPreparedMedia;
  previousEpochTransactionKey?: string;
}>;
export type ConnectedMiniParserMediaProof = Readonly<{ id: string; createdAt: string; receipt: ConnectedMiniParserMediaReceipt }>;

export async function withSelectedMiniParserMediaReceipt<T>(brainDirectory: string, source: SavedMiniConnectedSource,
  target: ConnectedMiniParserMediaTarget, options: WholeBrainCatalogReadOptions & { rejectOtherTransaction?: true },
  use: (proof: ConnectedMiniParserMediaProof | undefined, requireCurrent: () => void) => Promise<T>): Promise<T> {
  const { transactionKey, contentSha256, sourceName, originalBytes, selectedRootSha256 } = target;
  const evidence = checkedConnectedMiniPreparedMedia(target.preparedMedia, contentSha256, originalBytes);
  const id = connectedMiniParserMediaTraceId(source.brainId, transactionKey), key = `trace:${id}`;
  if (!digest.test(transactionKey) || typeof sourceName !== "string" || !sourceName || sourceName.trim() !== sourceName ||
      sourceName.includes("\0") || Buffer.byteLength(sourceName) > 1024 || selectedRootSha256 !== undefined && selectedRootSha256 !== source.selectedRootSha256)
    throw new Error("Connected Mini parser media requires its exact selected transaction and Root.");
  return withSelectedMiniRecovery(brainDirectory, source, options, async (selection, current, budget) => {
    if (!selection) return use(undefined, current);
    const { database, imageBytes } = selection, bound = 8192;
    current();
    if (!database.prepare("SELECT 1 FROM entries WHERE entry_key=?").get(key)) {
      if (options.rejectOtherTransaction) {
        await admitWholeBrainCatalogMemory(options, budget + 16 * bound, "Connected Mini parser media replay exclusion");
        current();
        if (database.prepare(`SELECT 1 FROM entries WHERE kind='trace' AND entry_key<>? AND CASE
          WHEN typeof(payload_json)='text' AND octet_length(payload_json) BETWEEN 2 AND ? AND json_valid(payload_json)
          THEN json_extract(payload_json,'$.kind')='connected-mini-parser-media-ingestion'
            AND json_extract(payload_json,'$.mediaIngestion.contentSha256')=? ELSE 0 END LIMIT 1`).get(key, bound, contentSha256))
          throw new Error("Connected Mini parser media already selected another native transaction; resume its original dataset.");
      }
      current();
      return use(undefined, current);
    }
    const marker = eligibleMiniLedgerRows(database, imageBytes, current)("trace", id);
    if (marker.bytes > bound) throw new Error("Connected Mini selected parser media receipt exceeds its admitted extent.");
    await admitWholeBrainCatalogMemory(options, budget + 16 * marker.bytes, "Connected Mini parser media selected receipt");
    current();
    const row = database.prepare("SELECT CAST(payload_json AS BLOB) AS json FROM entries WHERE sequence=?").get(marker.sequence)?.json;
    if (!(row instanceof Uint8Array) || row.byteLength !== marker.bytes)
      throw new Error("Connected Mini parser media receipt lost its exact numbered native row.");
    const raw = Buffer.from(row.buffer, row.byteOffset, row.byteLength);
    const trace = record(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw)));
    const keys = ["id", "kind", "created_at", "attention_epoch", "mediaIngestion"];
    if (hash(raw) !== marker.sha256 || !exactFields(trace, keys) || trace.id !== id || trace.kind !== "connected-mini-parser-media-ingestion" ||
        trace.created_at !== marker.createdAt || !Number.isFinite(Date.parse(marker.createdAt)) || trace.attention_epoch !== marker.attentionEpoch ||
        raw.toString("utf8") !== canonicalBasicData(trace))
      throw new Error("Connected Mini parser media has no exact selected native trace.");
    const receipt = record(trace.mediaIngestion), sealed = checkedConnectedMiniPreparedMedia(receipt.preparedMedia, contentSha256, originalBytes);
    if (!exactFields(receipt, ["transactionKey", "contentSha256", "sourceNameSha256", "preparedMedia", "records", "parameterSteps", "assetReceiptsSha256"]) ||
        receipt.transactionKey !== transactionKey || receipt.contentSha256 !== contentSha256 || receipt.sourceNameSha256 !== hash(Buffer.from(sourceName, "utf8")) ||
        !isDeepStrictEqual(sealed, evidence) || receipt.records !== sealed.parserExecution.outputAssets ||
        typeof receipt.parameterSteps !== "number" || !Number.isSafeInteger(receipt.parameterSteps) || receipt.parameterSteps < Number(receipt.records) ||
        typeof receipt.assetReceiptsSha256 !== "string" || !digest.test(receipt.assetReceiptsSha256))
      throw new Error("Connected Mini parser media receipt changed its exact original archive or native member counters.");
    current();
    return use(Object.freeze({ id, createdAt: marker.createdAt, receipt: Object.freeze({ transactionKey, contentSha256,
      sourceNameSha256: receipt.sourceNameSha256 as string, preparedMedia: sealed, records: Number(receipt.records),
      parameterSteps: receipt.parameterSteps, assetReceiptsSha256: receipt.assetReceiptsSha256 }) }), current);
  });
}

/** Data receipt only. The FileHandle/SQLite selection stays held while Main
 * projects a matching source and journal; it does not grant Worker execution. */
export async function withSelectedMiniImageIngestReceipt<T>(brainDirectory: string, source: SavedMiniConnectedSource,
  target: ConnectedMiniImageIngestTarget, options: WholeBrainCatalogReadOptions & { rejectOtherImageTransaction?: true },
  use: (proof: ConnectedMiniImageIngestProof | undefined, requireCurrent: () => void) => Promise<T>): Promise<T> {
  return withSelectedMiniFileIngestReceipt(brainDirectory, source, { ...target, kind: "image" },
    { ...options, ...(options.rejectOtherImageTransaction ? { rejectOtherTransaction: true } : {}) }, async (proof, requireCurrent) => {
      if (proof?.audio || proof?.video || proof?.text || proof?.csv || proof?.jsonl || proof?.parquet || proof?.arrow || proof?.pdf || proof?.sqlite)
        throw new Error("Another file proof cannot project a still image.");
      return use(proof, requireCurrent);
    });
}

export async function withSelectedMiniFileIngestReceipt<T>(brainDirectory: string, source: SavedMiniConnectedSource,
  target: ConnectedMiniFileIngestTarget, options: WholeBrainCatalogReadOptions & { rejectOtherTransaction?: true; priorProjectedSourceId?: string },
  use: (proof: ConnectedMiniFileIngestProof | undefined, requireCurrent: () => void) => Promise<T>): Promise<T> {
  const { transactionKey, contentSha256, sourceName, selectedRootSha256 } = target;
  const priorProjectedSourceId = options.priorProjectedSourceId;
  const requested = target.kind ?? "image";
  const parserAlias = target.parserAlias === undefined ? undefined : checkedConnectedMiniParserAlias(target.parserAlias,
    requested === "gif" ? "image" : requested);
  const stockProfile = connectedMiniStockMediaProfile(requested, sourceName, parserAlias);
  const initialLabel = requested === "gif" ? "GIF" : requested === "image" ? "image" : connectedMiniFileProfile(requested, sourceName, parserAlias).label;
  const sourceBytes = target.kind && target.kind !== "image" ? target.sourceBytes : undefined;
  const preparedPlugin = target.preparedPlugin === undefined ? undefined
    : checkedConnectedMiniPreparedJsonl(target.preparedPlugin, contentSha256, sourceBytes);
  const unitsForAudio = requested === "audio" && !stockProfile ? connectedMiniPcmWavSamples(sourceBytes!) : 0;
  const unitsForVideo = (requested === "video" || requested === "gif") && !stockProfile ? connectedMiniGifMaximumFrames(sourceBytes!) : 0;
  const nativeWindowFor = (kind: ConnectedMiniFileKind): number => {
    if (kind !== "audio" && kind !== "video") return 1;
    const window = kind === "audio" ? source.pcmWavWindowSamples : source.animatedGifWindowFrames;
    if (typeof window !== "number" || !Number.isSafeInteger(window) || (kind === "audio" ? window < 4 || window % 4 !== 0 : window < 2))
      throw new Error(`Connected Mini ${connectedMiniFileProfile(kind, sourceName, parserAlias).label} requires its exact retained native window size and original enabled ${kind} codecs.`);
    return window;
  };
  if (requested !== "gif") nativeWindowFor(requested);
  else if (selectedRootSha256 !== undefined || options.rejectOtherTransaction) throw new Error("The GIF receipt lookup cannot dispatch or accept a fresh acknowledgement.");
  if (priorProjectedSourceId !== undefined && (!digest.test(priorProjectedSourceId) || requested === "gif" || selectedRootSha256 !== undefined ||
      options.rejectOtherTransaction || target.previousEpochTransactionKey !== undefined))
    throw new Error("Connected Mini prior file proof is read-only and cannot borrow a fresh acknowledgement or later-pass selection.");
  const name = Buffer.from(sourceName, "utf8");
  if (!digest.test(transactionKey) || !digest.test(contentSha256) || !name.length || name.length > 1024 ||
      (requested === "audio" || requested === "video") && !isConnectedMiniMediaName(requested, sourceName, parserAlias) ||
      (requested === "gif" && (parserAlias !== undefined || !/\.gif$/i.test(sourceName))) ||
      (stockProfile !== undefined && (!Number.isSafeInteger(sourceBytes) || sourceBytes! < 1)) ||
      (requested === "text" && (!parserAlias && !isConnectedMiniTextName(sourceName) || !Number.isSafeInteger(sourceBytes) || sourceBytes! < 1)) ||
      (requested === "csv" && (!parserAlias && !/\.csv$/i.test(sourceName) || !Number.isSafeInteger(sourceBytes) || sourceBytes! < 1)) ||
      (preparedPlugin !== undefined && (requested !== "json" || parserAlias !== undefined)) ||
      (requested === "json" && ((!parserAlias && !preparedPlugin && !isConnectedMiniJsonlName(sourceName)) || !Number.isSafeInteger(sourceBytes) || sourceBytes! < 1)) ||
      (requested === "parquet" && (!parserAlias && !isConnectedMiniParquetName(sourceName) || !Number.isSafeInteger(sourceBytes) || sourceBytes! < 12)) ||
      (requested === "arrow" && (!parserAlias && !isConnectedMiniArrowName(sourceName) || !Number.isSafeInteger(sourceBytes) || sourceBytes! < 8)) ||
      (requested === "pdf" && (!parserAlias && !isConnectedMiniPdfName(sourceName) || !Number.isSafeInteger(sourceBytes) || sourceBytes! < 11)) ||
      (requested === "sqlite" && (!parserAlias && !isConnectedMiniSqliteName(sourceName) || !Number.isSafeInteger(sourceBytes) || sourceBytes! < 512)) ||
      sourceName !== name.toString("utf8") || sourceName !== sourceName.trim() || sourceName.includes("\0"))
    throw new Error(`Connected Mini receipt needs its exact ${initialLabel} source and transaction identity.`);
  if (selectedRootSha256 !== undefined && selectedRootSha256 !== source.selectedRootSha256)
    throw new Error(`Connected Mini ${initialLabel} acknowledgement differs from its exact selected Root.`);
  const traceFor = (kind: ConnectedMiniFileKind, key = transactionKey) => hash(Buffer.from(
    `${source.brainId}\0${key}\0${connectedMiniFileProfile(kind, sourceName, parserAlias).traceSuffix}`, "utf8"));
  return withSelectedMiniRecovery(brainDirectory, source, options, async (selection, current, budget) => {
    if (!selection) return use(undefined, current);
    const { database, imageBytes } = selection;
    let kind: ConnectedMiniFileKind;
    if (requested === "gif") {
      // The stock Dataset manifest already calls .gif "image". A cold retry
      // identifies the committed route from exactly one sealed key, even if
      // the original is absent. Never settle either side of a mixed selection.
      const imageKey = `trace:${traceFor("image")}`, videoKey = `trace:${traceFor("video")}`;
      const found = database.prepare("SELECT entry_key FROM entries WHERE entry_key IN (?,?) LIMIT 2").all(imageKey, videoKey);
      if (!found.length) return use(undefined, current);
      if (found.length !== 1 || (found[0]?.entry_key !== imageKey && found[0]?.entry_key !== videoKey))
        throw new Error("Connected Mini GIF has ambiguous native file receipt ownership.");
      kind = found[0].entry_key === imageKey ? "image" : "video";
    } else kind = requested;
    const profile = connectedMiniFileProfile(kind, sourceName, parserAlias), label = kind === "image" ? "image" : profile.label;
    const traceId = priorProjectedSourceId ?? traceFor(kind), entryKey = `trace:${traceId}`, regionCount = source.descriptor.regions.length, nativeWindow = nativeWindowFor(kind);
    const units = kind === "audio" ? unitsForAudio : kind === "video" ? unitsForVideo : 0;
    const payloadBound = stockProfile ? BigInt(imageBytes)
      : 3072n +
        256n * BigInt(regionCount) + 64n * BigInt(Math.ceil(units / nativeWindow)) * BigInt(regionCount);
    const assembly = (suffix: string) => hash(Buffer.from(
      `assembly:${hash(Buffer.from(`sensory:${isConnectedMiniDocumentKind(kind) ? "document" : kind}:${contentSha256}:${suffix}`, "utf8"))}`, "utf8")).slice(0, 24);
    const maxPayloadBytes = Number(payloadBound < BigInt(imageBytes) ? payloadBound : BigInt(imageBytes));
    const rows = database.prepare(`SELECT sequence,attention_epoch,kind='trace' AS own_kind,
      octet_length(created_at) AS time_bytes,octet_length(payload_sha256) AS payload_bytes,
      octet_length(previous_sha256) AS previous_bytes,octet_length(row_sha256) AS row_bytes,
      CASE typeof(payload_json) WHEN 'text' THEN octet_length(payload_json) END AS json_bytes,
      (EXISTS(SELECT 1 FROM unlearning_redactions WHERE entry_key=e.entry_key)
        OR EXISTS(SELECT 1 FROM unlearning_learning_exclusions WHERE entry_key=e.entry_key)) AS excluded
      FROM entries e WHERE entry_key=? LIMIT 2`).all(entryKey);
    const extent = rows[0];
    if (!extent) {
      if (options.rejectOtherTransaction) {
        // A committed native update can precede the host pair (or even the
        // Dataset receipt). Do not let a different manifest retrain that same
        // content during this gap. SQLite materializes at most one bounded
        // trace payload at a time and returns only a scalar existence result.
        const pageSize = 128, page = database.prepare(`SELECT sequence,octet_length(payload_json) AS bytes FROM entries
          WHERE kind='trace' AND sequence>? AND entry_key<>? ORDER BY sequence LIMIT ?`);
        const matching = database.prepare(`SELECT 1 FROM entries WHERE kind='trace' AND sequence>? AND sequence<=? AND entry_key<>? AND CASE
          WHEN typeof(payload_json)='text' AND octet_length(payload_json) BETWEEN 2 AND ? AND json_valid(payload_json)
          THEN json_extract(payload_json,'$.kind')=? AND json_extract(payload_json,?)=? ELSE 0 END LIMIT 1`);
        let after = 0;
        for (;;) {
          current(); const pageRows = page.all(after, entryKey, pageSize);
          if (!pageRows.length) break;
          const through = Number(pageRows.at(-1)?.sequence);
          if (!Number.isSafeInteger(through) || through <= after) throw new Error(`Connected Mini ${label} replay scan lost its numbered native trace page.`);
          const candidateBytes = Math.max(0, ...pageRows.map(row => typeof row.bytes === "number" && row.bytes <= maxPayloadBytes ? row.bytes : 0));
          if (candidateBytes >= 2) {
            await admitWholeBrainCatalogMemory(options, budget + 16 * candidateBytes, `Connected Mini native ${label} replay exclusion`); current();
            if (matching.get(after, through, entryKey, candidateBytes, profile.traceKind, `$.${profile.payload}.contentSha256`, contentSha256)) {
              throw new Error(`Connected Mini ${label} already committed to another native transaction; recover the original manifest without replay.`);
            }
          }
          if (pageRows.length < pageSize) break;
          after = through; await yieldMain();
        }
        current();
      }
      return use(undefined, current);
    }
    const sequence = Number(extent.sequence), attentionEpoch = Number(extent.attention_epoch), bytes = Number(extent.json_bytes);
    if (rows.length !== 1 || extent.own_kind !== 1 || extent.excluded !== 0 || typeof extent.sequence !== "number" ||
        !Number.isSafeInteger(sequence) || sequence < 1 || typeof extent.attention_epoch !== "number" || !Number.isSafeInteger(attentionEpoch) ||
        attentionEpoch < 0 || !Number.isSafeInteger(extent.time_bytes) || Number(extent.time_bytes) < 1 ||
        Number(extent.time_bytes) > 128 || extent.payload_bytes !== 64 || extent.previous_bytes !== 64 || extent.row_bytes !== 64 ||
        !Number.isSafeInteger(bytes) || bytes < 2 || bytes > maxPayloadBytes) {
      throw new Error(`Connected Mini selected ${label} receipt has no exact eligible native trace row.`);
    }
    await admitWholeBrainCatalogMemory(options, budget + 16 * bytes, `Connected Mini sealed ${label} Encode receipt`); current();
    const header = database.prepare(`SELECT created_at,payload_sha256,previous_sha256,row_sha256,CAST(payload_json AS BLOB) AS payload
      FROM entries WHERE sequence=? AND entry_key=? AND kind='trace'`).get(sequence, entryKey);
    if (!header || typeof header.created_at !== "string" || !Number.isFinite(Date.parse(header.created_at)) ||
        typeof header.payload_sha256 !== "string" || !digest.test(header.payload_sha256) ||
        typeof header.previous_sha256 !== "string" || !digest.test(header.previous_sha256) || typeof header.row_sha256 !== "string" ||
        !(header.payload instanceof Uint8Array) || header.payload.byteLength !== bytes ||
        hash(Buffer.from(JSON.stringify({ attentionEpoch, createdAt: header.created_at, entryKey, kind: "trace",
          payloadSha256: header.payload_sha256, previousSha256: header.previous_sha256, sequence }))) !== header.row_sha256) {
      throw new Error(`Connected Mini selected ${label} receipt changed its numbered native trace checksum.`);
    }
    const raw = Buffer.from(header.payload.buffer, header.payload.byteOffset, bytes);
    if (hash(raw) !== header.payload_sha256) throw new Error(`Connected Mini selected ${label} receipt changed its payload checksum.`);
    const trace = record(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw)));
    const traceFields = ["id", "kind", "created_at", "attention_epoch", profile.payload];
    if (!exactFields(trace, traceFields) || trace.id !== traceId || trace.kind !== profile.traceKind ||
        trace.created_at !== header.created_at || trace.attention_epoch !== attentionEpoch ||
        traceFields.some(key => !canonicalObjectFieldRange(raw, key))) throw new Error(`Connected Mini has no exact selected ${label} ingestion trace.`);
    const span = canonicalObjectFieldRange(raw, profile.payload)!, receipt = record(trace[profile.payload]);
    const fields = ["transactionKey", "contentSha256", "sourceNameSha256", "loss", "regions",
      ...(preparedPlugin ? ["preparedPlugin"] : []),
      ...(parserAlias ? ["parserAlias"] : []),
      ...(stockProfile ? ["profile", "decoderEof", ...(kind === "audio" ? ["sourceBytes"] : [])] : []),
      ...(kind === "audio" ? ["sampleRate", "windowSize", "windows", "processedSamples", "tailSamples"]
        : kind === "video" ? ["windowSize", "windows", "processedFrames", "tailFrames", "sourceBytes"]
          : kind === "text" ? ["sourceBytes", "records", "windows"]
            : kind === "csv" || kind === "pdf" || kind === "sqlite" ? ["sourceBytes", "normalizedBytes", "records", "windows"]
              : kind === "json" || kind === "parquet" || kind === "arrow" ? ["sourceBytes", "normalizedBytes", "records", "windows",
                "dialogueRecords", "dialoguePairs", "targetWindows", "targetTokens"] : [])];
    const sealedKey = receipt.transactionKey;
    if (!exactFields(receipt, fields) || fields.some(key => !canonicalObjectFieldRange(raw, key, span)) ||
        (priorProjectedSourceId === undefined ? sealedKey !== transactionKey : typeof sealedKey !== "string" || !digest.test(sealedKey) ||
          sealedKey === transactionKey || traceFor(kind, sealedKey) !== priorProjectedSourceId) ||
        receipt.contentSha256 !== contentSha256 || receipt.sourceNameSha256 !== hash(name) || typeof receipt.loss !== "number" ||
        !Number.isFinite(receipt.loss) || receipt.loss <= 0 || !Array.isArray(receipt.regions) || receipt.regions.length !== regionCount) {
      throw new Error(`Connected Mini selected ${label} receipt differs from its exact source or transaction.`);
    }
    if (preparedPlugin) {
      const sealed = checkedConnectedMiniPreparedJsonl(receipt.preparedPlugin, contentSha256, sourceBytes);
      const preparedSpan = canonicalObjectFieldRange(raw, "preparedPlugin", span)!;
      const executionSpan = canonicalObjectFieldRange(raw, "parserExecution", preparedSpan)!;
      if (!isDeepStrictEqual(sealed, preparedPlugin) ||
          !canonicalObjectFieldRange(raw, "parserBindingSha256", preparedSpan) ||
          Object.keys(sealed.parserExecution).some(key => !canonicalObjectFieldRange(raw, key, executionSpan))) {
        throw new Error("Connected Mini selected JSON Lines receipt differs from its exact parser output or provenance.");
      }
    }
    if (parserAlias) {
      const sealed = checkedConnectedMiniParserAlias(receipt.parserAlias, kind);
      const aliasSpan = canonicalObjectFieldRange(raw, "parserAlias", span)!;
      const bindingSpan = canonicalObjectFieldRange(raw, "binding", aliasSpan)!;
      if (!isDeepStrictEqual(sealed, parserAlias) || !canonicalObjectFieldRange(raw, "parserBindingSha256", aliasSpan) ||
          Object.keys(sealed.binding).some(key => !canonicalObjectFieldRange(raw, key, bindingSpan))) {
        throw new Error("Connected Mini selected file receipt changed its reviewed built-in parser alias.");
      }
    }
    const ranges = [...canonicalArrayValueRanges(raw, canonicalObjectFieldRange(raw, "regions", span)!)];
    const wholeRecord = assembly(kind === "csv" ? "csv-record" : kind === "json" ? "json-lines-record"
      : kind === "parquet" || kind === "arrow" || kind === "pdf" || kind === "sqlite" ? `${kind}-record` : "record");
    const proof = { id: traceId, selectedRootSha256: source.selectedRootSha256, createdAt: header.created_at, loss: receipt.loss,
      ...(preparedPlugin ? { preparedPlugin } : {}), ...(parserAlias ? { parserAlias } : {}) };
    if (isConnectedMiniDocumentKind(kind)) {
      const sqlite = kind === "sqlite" ? checkedConnectedMiniSqliteCoverage(receipt, sourceBytes!) : undefined;
      const pdf = kind === "pdf" ? checkedConnectedMiniPdfCoverage(receipt, sourceBytes!) : undefined;
      const arrow = kind === "arrow" ? checkedConnectedMiniArrowCoverage(receipt, sourceBytes!) : undefined;
      const parquet = kind === "parquet" ? checkedConnectedMiniParquetCoverage(receipt, sourceBytes!) : undefined;
      const jsonl = kind === "json" ? checkedConnectedMiniJsonlCoverage(receipt, preparedPlugin?.parserExecution.outputBytes ?? sourceBytes!,
        target.supervisedFineTuning === true) : undefined;
      if (preparedPlugin && jsonl?.records !== preparedPlugin.parserExecution.outputRecords)
        throw new Error("Connected Mini selected JSON Lines receipt lost the complete prepared parser row count.");
      const csv = kind === "csv" ? checkedConnectedMiniCsvCoverage(receipt, sourceBytes!) : undefined;
      const document = sqlite ?? pdf ?? arrow ?? parquet ?? jsonl ?? csv ?? checkedConnectedMiniTextCoverage(receipt, sourceBytes!);
      for (const [key, value] of Object.entries(document)) {
        const range = canonicalObjectFieldRange(raw, key, span)!;
        if (raw.toString("latin1", range.start, range.end) !== String(value))
          throw new Error(`Connected Mini ${label} coverage lost its exact native integer encoding.`);
      }
      const lossRange = canonicalObjectFieldRange(raw, "loss", span)!;
      if (!/[.eE]/.test(raw.toString("latin1", lossRange.start, lossRange.end)))
        throw new Error(`Connected Mini ${label} loss lost its exact native float encoding.`);
      const keys = ["regionId", "wholeRecordAssemblyId"];
      const regions = receipt.regions.map((value, index) => {
        const found = record(value), regionId = `mini-region-${index}`, wholeRecordAssemblyId = `${regionId}/${wholeRecord}`;
        if (!exactFields(found, keys) || !ranges[index] || keys.some(key => !canonicalObjectFieldRange(raw, key, ranges[index])) ||
            found.regionId !== regionId || found.wholeRecordAssemblyId !== wholeRecordAssemblyId)
          throw new Error(`Connected Mini selected ${label} receipt lost its exact ordered document assemblies.`);
        return Object.freeze({ regionId, wholeRecordAssemblyId });
      });
      current();
      return use(Object.freeze({ ...proof, ...(sqlite ? { sqlite } : pdf ? { pdf } : arrow ? { arrow } : parquet ? { parquet } : jsonl ? { jsonl } : csv ? { csv } : { text: document }),
        regions: Object.freeze(regions) }), current);
    }
    if (kind !== "image") {
      const stock = stockProfile && (kind === "audio" || kind === "video")
        ? checkedConnectedMiniStockMediaCoverage(kind, receipt, sourceBytes!, nativeWindow) : undefined;
      const audio = kind !== "audio" ? undefined : stock ? { sampleRate: 16_000 as const, processedSamples: stock.units,
        windowSize: stock.windowSize, windows: stock.windows, tailSamples: stock.tail }
        : checkedConnectedMiniPcmWavCoverage(receipt, sourceBytes!, nativeWindow);
      const video = kind !== "video" ? undefined : stock ? { processedFrames: stock.units,
        windowSize: stock.windowSize, windows: stock.windows, tailFrames: stock.tail }
        : checkedConnectedMiniGifCoverage(receipt, sourceBytes!, nativeWindow);
      const geometry = (audio ?? video)!;
      for (const [key, value] of Object.entries(video || stock ? { ...geometry, sourceBytes } : geometry)) {
        const range = canonicalObjectFieldRange(raw, key, span)!;
        if (raw.toString("latin1", range.start, range.end) !== String(value))
          throw new Error(`Connected Mini ${label} coverage lost its exact native integer encoding.`);
      }
      const lossRange = canonicalObjectFieldRange(raw, "loss", span)!;
      if (!/[.eE]/.test(raw.toString("latin1", lossRange.start, lossRange.end)))
        throw new Error(`Connected Mini ${label} loss lost its exact native float encoding.`);
      const regionFields = ["regionId", "windowAssemblyIds", "wholeRecordAssemblyId"];
      // Count the actual bounded JSON arrays before allocating windows. A
      // malicious scalar count cannot turn a short receipt into a large array.
      if (receipt.regions.some(value => {
        const found = record(value);
        return !Array.isArray(found.windowAssemblyIds) || found.windowAssemblyIds.length !== geometry.windows;
      })) throw new Error(`Connected Mini selected ${label} receipt lost its exact regional window census.`);
      const windows = Array.from({ length: geometry.windows }, (_, index) => assembly(`window:${index + 1}`));
      const regions = receipt.regions.map((value, index) => {
        const found = record(value), regionId = `mini-region-${index}`, wholeRecordAssemblyId = `${regionId}/${wholeRecord}`;
        if (!exactFields(found, regionFields) || !ranges[index] || regionFields.some(key => !canonicalObjectFieldRange(raw, key, ranges[index])) ||
            found.regionId !== regionId || !Array.isArray(found.windowAssemblyIds) || found.windowAssemblyIds.length !== windows.length ||
            found.windowAssemblyIds.some((value, i) => value !== `${regionId}/${windows[i]}`) || found.wholeRecordAssemblyId !== wholeRecordAssemblyId) {
          throw new Error(`Connected Mini selected ${label} receipt lost its exact ordered window and whole-record assemblies.`);
        }
        return Object.freeze({ regionId, wholeRecordAssemblyId, windowAssemblyIds: Object.freeze(found.windowAssemblyIds as string[]) });
      });
      current(); return use(audio ? Object.freeze({ ...proof, audio, regions: Object.freeze(regions) })
        : Object.freeze({ ...proof, video: video!, regions: Object.freeze(regions) }), current);
    }
    const regionFields = ["regionId", "windowAssemblyId", "wholeRecordAssemblyId"], windowAssembly = assembly("window:1");
    const regions = receipt.regions.map((value, index) => {
      const found = record(value), regionId = `mini-region-${index}`;
      const windowAssemblyId = `${regionId}/${windowAssembly}`, wholeRecordAssemblyId = `${regionId}/${wholeRecord}`;
      if (!exactFields(found, regionFields) || !ranges[index] || regionFields.some(key => !canonicalObjectFieldRange(raw, key, ranges[index])) ||
          found.regionId !== regionId || found.windowAssemblyId !== windowAssemblyId || found.wholeRecordAssemblyId !== wholeRecordAssemblyId)
        throw new Error("Connected Mini selected image receipt lost its exact ordered regional assemblies.");
      return Object.freeze({ regionId, windowAssemblyId, wholeRecordAssemblyId });
    });
    current();
    return use(Object.freeze({ ...proof, regions: Object.freeze(regions) }), current);
  });
}

function recoveryMessage(value: RecordValue, turnId: string, traceId?: string): RecordValue {
  const presentation: RecordValue = { id: value.id, role: value.role, content: value.content,
    createdAt: value.created_at ?? value.createdAt ?? "", turnId, attentionEpoch: value.attention_epoch ?? 0 };
  for (const field of ["runtime", "generation_end", "self_wait_id", "ponder_self_reports", "native_audio_input", "input_provenance"] as const) {
    if (Object.hasOwn(value, field)) presentation[field] = value[field];
  }
  if (traceId !== undefined) presentation.traceId = traceId;
  return presentation;
}

function selectedMiniRecoveryPayload(database: DatabaseSync, binding: LedgerBinding & { bytes: number },
  turnId: string, epoch: number): RecordValue {
  const raw = database.prepare("SELECT CAST(payload_json AS BLOB) AS json FROM entries WHERE sequence=?").get(binding.sequence)?.json;
  if (!(raw instanceof Uint8Array) || raw.byteLength !== binding.bytes || hash(Buffer.from(raw.buffer, raw.byteOffset, raw.byteLength)) !== binding.sha256)
    throw new Error("Connected Mini recovery lost its exact saved payload.");
  const value = record(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw)));
  if (value.id !== binding.identifier || (value.turn_id ?? value.turnId) !== turnId || (value.attention_epoch ?? 0) !== epoch)
    throw new Error("Connected Mini recovery payload differs from its saved turn and attention owner.");
  return value;
}

/** An input ACK lost before a reply is still bound to the original App/capture,
 * numbered native rows and verified saved descriptor. It proves no reply. */
export async function readSelectedMiniAttributedInput(brainDirectory: string, source: SavedMiniConnectedSource,
  expected?: ChatInputReceiptExpectation, options: WholeBrainCatalogReadOptions = {}) {
  const expectedProvenance = expected?.inputProvenance === undefined ? undefined : checkedChatInputProvenance(expected.inputProvenance);
  const expectedAudio = expected?.nativeAudioInput === undefined ? undefined : verifiedNativeAudioInput(expected.nativeAudioInput);
  if (expected && (!id.test(expected.turnId) || !!expectedProvenance === !!expectedAudio ||
      expectedProvenance && (expected.turnId !== `app-${expectedProvenance.observationId}` || expectedProvenance.sourceBrainId !== source.brainId) ||
      expectedAudio && (expected.input !== "" || expectedAudio.attachment.brainId !== source.brainId || expectedAudio.attachment.turnId !== expected.turnId)))
    throw new Error("Connected Mini input recovery needs its original reviewed App or raw audio turn.");
  const regionIds = Object.freeze(source.descriptor.regions.map((_, index) => `mini-region-${index}`));
  const paused = source.suspendedCheckpointId ? await readSavedMiniConnectedExecutionManifest(brainDirectory,
    source.descriptor, source.selectedRootSha256, options) : undefined;
  if (paused && paused.checkpointId !== source.suspendedCheckpointId)
    throw new Error("Connected Mini input recovery lost its exact selected paused turn.");
  return withSelectedMiniRecovery(brainDirectory, source, options, async (selection, current, budget) => {
    if (!selection) return undefined;
    const { database, imageBytes } = selection;
    const markerFor = (turn: string) => hash(Buffer.from(`${source.brainId}\0${turn}\0accepted-input-v1`, "utf8"));
    let turnId = expected?.turnId;
    if (!turnId) {
      // A cold presentation may discover a recent attributed input marker,
      // never reactivate a queue or recover tools by rescanning raw messages.
      const recent = database.prepare(`SELECT sequence, octet_length(payload_json) AS bytes FROM entries
        WHERE kind='trace' ORDER BY sequence DESC LIMIT 128`).all();
      const candidate = database.prepare(`SELECT entry_key,json_extract(payload_json,'$.inputAccepted.turnId') AS turn_id
        FROM entries AS e WHERE sequence=? AND kind='trace' AND json_extract(payload_json,'$.kind')='chat-input-accepted'
        AND ((json_extract(payload_json,'$.inputAccepted.inputProvenance.kind')='mcp-app'
          AND json_extract(payload_json,'$.inputAccepted.inputProvenance.sourceBrainId')=?)
          OR (json_extract(payload_json,'$.inputAccepted.nativeAudioInput.input.format')='omni-native-audio-input'
          AND json_extract(payload_json,'$.inputAccepted.nativeAudioInput.input.attachment.brainId')=?))
        AND NOT EXISTS(SELECT 1 FROM unlearning_redactions WHERE entry_key=e.entry_key)
        AND NOT EXISTS(SELECT 1 FROM unlearning_learning_exclusions WHERE entry_key=e.entry_key)`);
      const completed = database.prepare("SELECT 1 FROM entries WHERE kind='trace' AND entry_key=?");
      for (const row of recent) {
        current();
        if (!Number.isSafeInteger(row.sequence) || Number(row.sequence) < 1 || !Number.isSafeInteger(row.bytes) ||
            Number(row.bytes) < 2 || Number(row.bytes) > Math.min(chunkBytes, imageBytes)) continue;
        const marker = candidate.get(Number(row.sequence), source.brainId, source.brainId);
        if (typeof marker?.turn_id === "string" && id.test(marker.turn_id) &&
            marker.entry_key === `trace:${markerFor(marker.turn_id)}` &&
            !completed.get(`trace:${miniCompletionMarkerId(source.brainId, marker.turn_id)}`)) {
          turnId = marker.turn_id; break;
        }
      }
      if (!turnId) return undefined;
    }
    const markerId = markerFor(turnId);
    if (!database.prepare("SELECT 1 FROM entries WHERE entry_key=? AND kind='trace'").get(`trace:${markerId}`)) return undefined;
    const numbered = eligibleMiniLedgerRows(database, imageBytes, current), marker = numbered("trace", markerId);
    if (marker.bytes > chunkBytes) throw new Error("Connected Mini input admission exceeds its bounded marker.");
    await admitWholeBrainCatalogMemory(options, budget + 16 * marker.bytes, "Connected Mini saved attributed input receipt"); current();
    const raw = database.prepare("SELECT CAST(payload_json AS BLOB) AS json FROM entries WHERE sequence=?").get(marker.sequence)?.json;
    if (!(raw instanceof Uint8Array) || raw.byteLength !== marker.bytes ||
        hash(Buffer.from(raw.buffer, raw.byteOffset, raw.byteLength)) !== marker.sha256)
      throw new Error("Connected Mini input marker differs from its selected bytes.");
    const trace = record(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw))), receipt = record(trace.inputAccepted);
    const inputProvenance = receipt.inputProvenance === undefined ? undefined : checkedChatInputProvenance(receipt.inputProvenance);
    const nativeAudioInput = receipt.nativeAudioInput === undefined ? undefined : verifiedNativeAudioReceipt(receipt.nativeAudioInput).input;
    const inputSha256 = inputProvenance?.inputSha256 ?? nativeAudioInput?.inputSha256;
    if (!exactFields(trace, ["id", "kind", "created_at", "attention_epoch", "inputAccepted"]) ||
        trace.id !== markerId || trace.kind !== "chat-input-accepted" || trace.created_at !== marker.createdAt ||
        trace.attention_epoch !== marker.attentionEpoch || receipt.turnId !== turnId ||
        !exactFields(receipt, ["committed", "turnId", "inputSha256", "humanMessageId", "afterimageId", "createdAt",
          "attentionEpoch", "miniRegionalAdmissions", inputProvenance ? "inputProvenance" : "nativeAudioInput"], inputProvenance ? ["slowJobId"] : []) ||
        !!inputProvenance === !!nativeAudioInput || receipt.inputSha256 !== inputSha256 || receipt.attentionEpoch !== marker.attentionEpoch ||
        inputProvenance && (inputProvenance.sourceBrainId !== source.brainId || turnId !== `app-${inputProvenance.observationId}`) ||
        nativeAudioInput && (nativeAudioInput.attachment.brainId !== source.brainId || nativeAudioInput.attachment.turnId !== turnId) ||
        expected && (!isDeepStrictEqual(inputProvenance, expectedProvenance) || !isDeepStrictEqual(nativeAudioInput, expectedAudio)))
      throw new Error("Connected Mini input has no exact selected admission.");
    const humanId = identifier(receipt.humanMessageId), humanRow = numbered("message", humanId);
    if (humanRow.sequence >= marker.sequence || humanRow.attentionEpoch !== marker.attentionEpoch || humanRow.createdAt !== marker.createdAt)
      throw new Error("Connected Mini input has no matching original human ledger row.");
    await admitWholeBrainCatalogMemory(options, budget + 16 * (marker.bytes + humanRow.bytes), "Connected Mini exact saved attributed task"); current();
    const human = selectedMiniRecoveryPayload(database, { ...humanRow, field: "humanMessage", identifier: humanId }, turnId, marker.attentionEpoch);
    if (typeof human.content !== "string") throw new Error("Connected Mini input lost its original ledger content.");
    return { ...receivedChatInputFromLedger(receipt, human, { turnId, input: expected?.input ?? human.content,
      inputProvenance, nativeAudioInput, miniRegionIds: regionIds }), miniRegionIds: regionIds };
  }, paused);
}

function miniExecutionMap(value: unknown): RecordValue {
  const map = record(value);
  if (map.kind !== "map" || !exactFields(map, ["kind", "entries"]) || !Array.isArray(map.entries) ||
      !map.entries.every(item => Array.isArray(item) && item.length === 2 && typeof item[0] === "string") ||
      new Set(map.entries.map(item => item[0])).size !== map.entries.length)
    throw new Error("Connected Mini visual pause lost its typed native cursor metadata.");
  return Object.fromEntries(map.entries);
}

/** Conservative UI/load gate on an already authenticated native manifest.
 * This is not a packet receipt or permission to run the saved cue. */
export function selectedMiniVisualRequiresExplicitResume(manifest: RecordValue): boolean {
  if (manifest.phase !== "single-pass") return false;
  const classifier = record(miniExecutionMap(manifest.payload).cursor);
  if (classifier.kind !== "generation") return false;
  const cursor = miniExecutionMap(classifier.fields);
  if (cursor.resumed_conditioning == null) return false;
  const bindings = record(miniExecutionMap(cursor.resumed_conditioning).observationBindings);
  return bindings.kind === "list" && Array.isArray(bindings.items) && bindings.items.some(value =>
    miniExecutionMap(value).observationKind === "live-sensory");
}

/** Only the exact saved effect-free text boundary can nominate warm capture. */
export function selectedMiniCaptureResumeIsEffectFree(manifest: RecordValue): boolean {
  if (manifest.phase !== "single-pass") return false;
  const worker = record(manifest.worker), inbox = record(worker.inbox);
  if (!Array.isArray(worker.actions) || worker.actions.length !== 0 || inbox.format !== "omni-chat-observation-frontier" || inbox.version !== 2 ||
      inbox.brainId !== worker.brainId || inbox.turnId !== worker.turnId ||
      !["awaiting", "pending", "seen"].every(field => Array.isArray(inbox[field]) && (inbox[field] as unknown[]).length === 0) ||
      !["expected", "receipts"].every(field => isDeepStrictEqual(inbox[field], {}))) return false;
  const selected = miniExecutionMap(manifest.payload), continuation = miniExecutionMap(selected.continuation);
  const ledger = miniExecutionMap(continuation.ledger), activity = miniExecutionMap(continuation.activity);
  const initial = record(continuation.initialActions);
  return continuation.phase === "single-pass" && ledger.turnId === worker.turnId && isDeepStrictEqual(miniExecutionMap(ledger.actions), {}) &&
    exactFields(activity, ["cue", "decisionIndex"]) && initial.kind === "list" && Array.isArray(initial.items) && initial.items.length === 0;
}

/** Verify the packet against both immutable selections, with no live media or renewed capture permission. */
export async function verifySelectedMiniNeuralVisualPause(brainDirectory: string, source: SavedMiniConnectedSource,
  paused: MiniPausedConversation & { manifest: RecordValue }, frontier: InstanceResumeFrontier,
  offered: MiniConnectedVisualPauseFlight, options: WholeBrainCatalogReadOptions): Promise<void> {
  const classifier = record(miniExecutionMap(paused.manifest.payload).cursor);
  const cursor = miniExecutionMap(classifier.fields), carried = miniExecutionMap(cursor.resumed_conditioning);
  const encodedBindings = record(carried.observationBindings), cue = record(carried.memoryBias);
  if (classifier.kind !== "generation" || cursor.cache !== null || cursor.pending_activity !== null ||
      cursor.exact_context_tokens !== null || cursor.exact_context_proof !== null || !exactFields(carried, ["memoryBias", "observationBindings"]) ||
      encodedBindings.kind !== "list" || !Array.isArray(encodedBindings.items) || encodedBindings.items.length !== 1 ||
      cue.kind !== "tensor" || typeof cue.file !== "string" || !/^t-[0-9]+\.safetensors$/.test(cue.file) ||
      paused.manifest.phase !== "single-pass" || paused.turnId !== offered.turnId || paused.checkpointId !== frontier.checkpointId ||
      source.brainId !== offered.brainId || frontier.inputSha256 !== offered.inputSha256 ||
      !isDeepStrictEqual(paused.manifest.frontier, frontier) || offered.previousSelection !== undefined &&
        (!selectedMiniCaptureResumeIsEffectFree(paused.manifest) || paused.checkpointId === offered.previousSelection.checkpointId ||
          source.selectedRootSha256 === offered.previousSelection.rootSha256 || frontier.sampledTokens <= offered.previousSelection.sampledTokens))
    throw new Error("Connected Mini visual pause did not retain the original unconditioned token/RNG frontier and its new cue.");
  const cueFile = record(record(paused.manifest.files)[cue.file]);
  if (cueFile.device !== "cpu" || cueFile.dtype !== "torch.float32" || typeof cueFile.sha256 !== "string" || !digest.test(cueFile.sha256) ||
      !(isDeepStrictEqual(cueFile.shape, [1, source.descriptor.shape.dModel]) || isDeepStrictEqual(cueFile.shape, [source.descriptor.shape.dModel])))
    throw new Error("Connected Mini visual pause has another retained native conditioning extent.");
  const { packet } = offered, binding = miniExecutionMap(encodedBindings.items[0]);
  await withSelectedMiniRecovery(brainDirectory, source, options, async (selected, current, budget) => {
    if (!selected) throw new Error("Connected Mini visual pause is missing its original selected conversation image.");
    const { database, imageBytes } = selected, regionCount = source.descriptor.regions.length;
    const header = eligibleMiniLedgerRows(database, imageBytes, current)("trace", offered.receiptId);
    if (header.bytes > 16_384 + 512 * regionCount || header.attentionEpoch !== record(paused.manifest.binding).attentionEpoch)
      throw new Error("Connected Mini selected visual trace exceeds its native frontier allowance.");
    await admitWholeBrainCatalogMemory(options, budget + 16 * header.bytes, "Connected Mini neural visual pause receipt"); current();
    const trace = selectedMiniRecoveryPayload(database, { ...header, field: "trace", identifier: offered.receiptId }, offered.turnId, header.attentionEpoch);
    const capture = record(trace.capture), observed = record(capture.observation), sensory = record(observed.perception);
    const audio = packet.modality === "audio";
    let exactPerception: boolean;
    if (packet.modality === "audio") {
      const { modelSamples: samples, windowSize: window } = sensory;
      exactPerception = isDeepStrictEqual(capture.pinnedAudio, packet.pinnedAudio) && sensory.sourceBytes === packet.packetBytes &&
        sensory.sourceSha256 === packet.packetSha256 && sensory.modelSampleRate === 16_000 && sensory.wholeInputTraversed === true &&
        sensory.nativeSensory === true && sensory.rawSourceRetained === false && sensory.transcriptUsed === false &&
        sensory.temporalBinding === "same-brain-position-and-duration" &&
        typeof samples === "number" && Number.isSafeInteger(samples) && samples > 0 && samples <= 32 * packet.pinnedAudio.durationMs &&
        typeof window === "number" && Number.isSafeInteger(window) && window > 0 && window === source.pcmWavWindowSamples &&
        sensory.decodedWindows === Math.ceil(samples / window) && sensory.tailSamples === samples % window;
    } else {
      exactPerception = sensory.rawTilesStored === false && sensory.sourceWidth === packet.width && sensory.sourceHeight === packet.height;
    }
    const expectedBinding = { observationId: offered.observationId, observationKind: "live-sensory", sessionId: offered.sessionId,
      sequence: packet.sequence, captureRevision: packet.captureRevision, packetSha256: packet.packetSha256,
      episodeAssemblyId: observed.assemblyId, generationStep: frontier.sampledTokens };
    if (!exactFields(trace, ["id", "kind", "turn_id", "created_at", "attention_epoch", "capture"]) ||
        trace.kind !== (audio ? "connected-mini-live-audio" : "connected-mini-live-visual") || trace.created_at !== header.createdAt ||
        !exactFields(capture, ["format", "formatVersion", "captureRevision", "permissionSha256", "packetSha256", "regionalAssemblies", "observation", "suspendedTurn",
          ...(audio ? ["pinnedAudio"] : [])]) ||
        capture.format !== offered.mediaFormat || capture.formatVersion !== 1 || capture.captureRevision !== packet.captureRevision ||
        capture.permissionSha256 !== packet.permissionSha256 || capture.packetSha256 !== packet.packetSha256 ||
        !isDeepStrictEqual(capture.suspendedTurn, { ...expectedBinding, turnId: offered.turnId, inputSha256: offered.inputSha256, requestId: offered.requestId,
          ...(offered.previousSelection === undefined ? {} : { previousSelection: offered.previousSelection }) }) ||
        !isDeepStrictEqual(binding, expectedBinding) || !Array.isArray(capture.regionalAssemblies) || capture.regionalAssemblies.length !== regionCount ||
        capture.regionalAssemblies.some((value, index) => {
          const row = record(value), regionId = `mini-region-${index}`;
          return !exactFields(row, ["regionId", "assemblyId"]) || row.regionId !== regionId || typeof row.assemblyId !== "string" ||
            !row.assemblyId.startsWith(`${regionId}/`) || !/^[a-f0-9]{24}$/.test(row.assemblyId.slice(regionId.length + 1));
        }) || record(capture.regionalAssemblies[0]).assemblyId !== observed.assemblyId ||
        observed.brainId !== offered.brainId || observed.sessionId !== offered.sessionId || observed.sequence !== packet.sequence ||
        observed.timestampMs !== packet.timestampMs || observed.packetBytes !== packet.packetBytes || observed.packetSha256 !== packet.packetSha256 ||
        observed.modality !== packet.modality || observed.retention !== "neural" || observed.rawPacketStored !== false ||
        observed.memoryAdmission !== (audio ? "regional-audio-episode" : "regional-visual-episode") ||
        observed.datasetCoverageCommitted !== false || observed.sameBrainSharedIdeaSpace !== true || observed.hiddenBehavioralPrompt !== false ||
        !exactPerception) {
      throw new Error("Connected Mini neural packet differs from the exact sensitized cursor or selected native receipt.");
    }
  }, paused);
}

/** Bind a load-free Worker quote to the existing saved-region proof and the
 * exact selected rows while Main projects it. Never authenticate wire hashes alone. */
export async function withConnectedMiniCommittedChatReceipt<T>(brainDirectory: string, source: SavedMiniConnectedSource,
  expected: ConnectedMiniCommittedChatExpectation, workerReply: unknown, use: (proof: ConnectedMiniCommittedChatReceiptProof) => Promise<T>,
  options: WholeBrainCatalogReadOptions = {}): Promise<T | undefined> {
  const value = record(workerReply), { turnId, input, inputSha256, minimumInferenceCount } = expected;
  const identityFields = ["format", "formatVersion", "brainId", "turnId", "inputSha256", "committed", "turnCommitted", "inferenceCount"];
  if (!id.test(turnId) || !digest.test(inputSha256) || typeof input !== "string" || !Number.isSafeInteger(minimumInferenceCount) ||
      minimumInferenceCount < 0 || minimumInferenceCount === Number.MAX_SAFE_INTEGER || value.format !== "omni-chat-turn-receipt-query" ||
      value.formatVersion !== 1 || value.brainId !== source.brainId || value.turnId !== turnId || value.inputSha256 !== inputSha256)
    throw new Error("Connected Mini committed chat receipt changed its requested identity.");

  return withSelectedMiniRecovery(brainDirectory, source, options, async (selection, current, budget) => {
    const database = selection?.database, inferenceCount = selectedMiniInferenceCount(database, source.brainId);
    if (value.inferenceCount !== inferenceCount) throw new Error("Connected Mini receipt differs from its selected inference count.");
    if (value.committed === false) {
      if (value.turnCommitted !== false || !exactFields(value, identityFields) || inferenceCount === minimumInferenceCount + 1 &&
          database?.prepare("SELECT 1 FROM entries WHERE entry_key=? AND kind='trace'").get(`trace:${miniCompletionMarkerId(source.brainId, turnId)}`))
        throw new Error("Connected Mini Worker absence differs from the exact selected receipt.");
      return undefined;
    }
    if (!selection || !database || value.committed !== true || value.turnCommitted !== true || value.legacyMatched !== false ||
        value.idempotentCompletion !== true || inferenceCount !== minimumInferenceCount + 1 ||
        !exactFields(value, [...identityFields, "legacyMatched", "idempotentCompletion", "parameterChecksumAfter", "engineUpdatedAt", "connectedMini",
          "humanMessage", "brainMessage", "trace", "noReply"], ["generationEnd", "selfWaitId"]))
      throw new Error("Connected Mini recovery requires its exact committed native receipt, without legacy counters or generations.");
    const connectedMini = { formatVersion: 9 as const, architectureSha256: selection.connected.architectureSha256,
      selectedRootSha256: source.selectedRootSha256, conversationSha256: selection.conversationSha256 };
    if (!isDeepStrictEqual(value.connectedMini, connectedMini)) throw new Error("Connected Mini Worker receipt names another selected Root or SQLite image.");

    const { receipt, bindings, attentionEpoch } = selectedMiniTurnBindings(database, selection.imageBytes,
      { brainId: source.brainId, turnId, inputSha256 }, current);
    if (receipt.inferenceCount !== inferenceCount || receipt.parameterChecksumAfter !== value.parameterChecksumAfter ||
        receipt.committedAt !== value.engineUpdatedAt || receipt.generationEnd !== value.generationEnd ||
        receipt.selfWaitId !== value.selfWaitId || value.noReply !== (receipt.generationEnd === "no-reply"))
      throw new Error("Connected Mini Worker receipt changed its selected completion marker.");
    const forecast = budget + bindings.reduce((total, binding) => total + 16 * binding.bytes, 0);
    await admitWholeBrainCatalogMemory(options, forecast, "Connected Mini saved committed turn rows"); current();
    const [human, assistant, trace] = bindings.map(binding => selectedMiniRecoveryPayload(database, binding, turnId, attentionEpoch));
    if (!human || !assistant || !trace) throw new Error("Connected Mini recovery lost its selected turn rows.");
    const humanMessage = recoveryMessage(human, turnId), brainMessage = recoveryMessage(assistant, turnId, String(receipt.traceId));
    if (human.role !== "human" || assistant.role !== "brain" || human.content !== input ||
        observedChatInputHash(input, human.native_audio_input ?? human.nativeAudioInput) !== inputSha256 ||
        typeof assistant.content !== "string" || trace.input_sha256 !== inputSha256 || trace.parameter_checksum_after !== receipt.parameterChecksumAfter ||
        !isDeepStrictEqual(human.input_provenance ?? human.inputProvenance, receipt.inputProvenance) ||
        !isDeepStrictEqual(human.native_audio_input ?? human.nativeAudioInput, receipt.nativeAudioInput) ||
        !isDeepStrictEqual(value.humanMessage, humanMessage) || !isDeepStrictEqual(value.brainMessage, brainMessage) || !isDeepStrictEqual(value.trace, trace))
      throw new Error("Connected Mini Worker receipt differs from its exact saved message or trace payload.");
    if (human.input_accepted_before_reply === true) humanMessage.input_accepted_before_reply = true;
    if (receipt.inputProvenance !== undefined) humanMessage.input_provenance = receipt.inputProvenance;
    const verified: ConnectedMiniCommittedChatReceipt = freezeReceiptData({
      format: "omni-chat-turn-receipt-query", formatVersion: 1, brainId: source.brainId, turnId, inputSha256,
      committed: true, turnCommitted: true, idempotentCompletion: true, legacyMatched: false, inferenceCount,
      parameterChecksumAfter: String(receipt.parameterChecksumAfter), engineUpdatedAt: String(receipt.committedAt),
      humanMessage, brainMessage, trace, connectedMini, noReply: value.noReply as boolean,
      ...(receipt.generationEnd === undefined ? {} : { generationEnd: receipt.generationEnd as ChatGenerationEnd }),
      ...(receipt.selfWaitId === undefined ? {} : { selfWaitId: String(receipt.selfWaitId) })
    });
    return use(new ConnectedMiniCommittedChatReceiptProof(issuance, brainDirectory, source, verified, current));
  });
}

/** Cold discovery of one next, still-unprojected completion. This does not
 * confer projection custody: Main still needs the exact Worker receipt. */
export async function latestConnectedMiniCommittedChat(brainDirectory: string, source: SavedMiniConnectedSource,
  minimumInferenceCount?: number, options: WholeBrainCatalogReadOptions = {}): Promise<ConnectedMiniCommittedChatCandidate | undefined> {
  if (minimumInferenceCount !== undefined && (!Number.isSafeInteger(minimumInferenceCount) || minimumInferenceCount < 0 ||
      minimumInferenceCount === Number.MAX_SAFE_INTEGER))
    throw new Error("Connected Mini committed chat discovery needs its observed host inference count.");
  return withSelectedMiniRecovery(brainDirectory, source, options, async (selection, current, budget) => {
    if (!selection) return undefined;
    const { database, imageBytes } = selection, count = selectedMiniInferenceCount(database, source.brainId);
    if (!count || minimumInferenceCount !== undefined && count !== minimumInferenceCount + 1) return undefined;
    // Bound scans, even if some adjacent original trace has a large payload.
    const recent = database.prepare(`SELECT sequence, octet_length(payload_json) AS bytes FROM entries
      WHERE kind='trace' ORDER BY sequence DESC LIMIT 128`).all();
    const markerId = database.prepare(`SELECT entry_key, json_extract(payload_json,'$.turn_id') AS turn_id,
      json_extract(payload_json,'$.turnCompleted.inputSha256') AS input_sha FROM entries WHERE sequence=? AND kind='trace'
      AND json_extract(payload_json,'$.kind')='chat-turn-completed' AND json_extract(payload_json,'$.turnCompleted.inferenceCount')=?
      AND octet_length(CAST(json_extract(payload_json,'$.turn_id') AS BLOB)) BETWEEN 1 AND 128
      AND octet_length(CAST(json_extract(payload_json,'$.turnCompleted.inputSha256') AS BLOB))=64`);
    let target: MiniCommittedTurnTarget | undefined;
    for (const { sequence, bytes } of recent) {
      current();
      if (!Number.isSafeInteger(sequence) || Number(sequence) < 1 || !Number.isSafeInteger(bytes) ||
          Number(bytes) < 2 || Number(bytes) > Math.min(chunkBytes, imageBytes)) continue;
      const row = markerId.get(Number(sequence), count);
      if (!row || typeof row.turn_id !== "string" || !id.test(row.turn_id) || typeof row.input_sha !== "string" || !digest.test(row.input_sha) ||
          row.entry_key !== `trace:${miniCompletionMarkerId(source.brainId, row.turn_id)}`) continue;
      if (target) throw new Error("Connected Mini has conflicting selected completion markers for the latest turn.");
      target = { brainId: source.brainId, turnId: row.turn_id, inputSha256: row.input_sha };
    }
    if (!target) return undefined;
    const { receipt, bindings, attentionEpoch } = selectedMiniTurnBindings(database, imageBytes, target, current);
    const entry = bindings[0]!;
    if (receipt.inferenceCount !== count || entry.field !== "humanMessage") throw new Error("Connected Mini selected completion changed its native count or input.");
    await admitWholeBrainCatalogMemory(options, budget + entry.bytes * 16, "Connected Mini saved input discovery"); current();
    const human = selectedMiniRecoveryPayload(database, entry, target.turnId, attentionEpoch);
    if (human.role !== "human" || typeof human.content !== "string" ||
        observedChatInputHash(human.content, human.native_audio_input ?? human.nativeAudioInput) !== target.inputSha256)
      throw new Error("Connected Mini completion discovery has another saved input.");
    return Object.freeze({ turnId: target.turnId, input: human.content, inputSha256: target.inputSha256,
      minimumInferenceCount: count - 1, humanMessageId: entry.identifier,
      brainMessageId: identifier(receipt.brainMessageId), traceId: identifier(receipt.traceId) });
  });
}

export class ChatOutputReceiveProof {
  readonly brainDirectory: string;
  readonly connectedMini?: ConnectedMiniChatFact;
  #closed = false;
  constructor(key: object, private readonly expectation: ChatOutputReceiveExpectation, private readonly target: Readonly<ChatOutputDelivery>,
    private readonly rawRequestId: string, private readonly resources: ProofResources, private readonly receipt: RecordValue,
    private readonly ledger: readonly LedgerBinding[], connected?: ConnectedMiniChatFact, private readonly connectedEpoch?: number) {
    if (key !== issuance || !expectations.has(expectation)) throw new Error("Chat output proof requires its actual Main-issued expectation.");
    this.brainDirectory = expectation.brainDirectory;
    Object.defineProperty(this, "brainDirectory", { writable: false, configurable: false });
    if (connected) this.connectedMini = Object.freeze({ ...connected });
    Object.defineProperty(this, "connectedMini", { writable: false, configurable: false });
    proofs.add(this); this.require(target, rawRequestId);
  }
  /** Callback-free selected-parent/FD/actual-map checks across quota awaits. */
  require(target: Readonly<ChatOutputDelivery>, rawRequestId: string): void {
    if (!proofs.has(this) || this.#closed || rawRequestId !== this.rawRequestId || !sameChatOutputDelivery(this.target, checkedChatOutputDelivery(target)))
      throw new Error("Chat output proof has another actual result/request owner.");
    this.expectation.requireBound(target, rawRequestId); this.resources.requireFiles(); this.resources.lease?.require();
  }
  verifyResult(body: Buffer, parsedResult: unknown, localAdmittedParse?: true): void {
    this.require(this.target, this.rawRequestId);
    const value = record(parsedResult), receipt = record(value.turnReceipt);
    const spans = localAdmittedParse === true && hasAdmittedChatParse(this, body, parsedResult)
      ? admittedChatRootSpans(body, value, receipt, this) : undefined;
    const receiptRange = spans?.turnReceipt ?? canonicalObjectFieldRange(body, "turnReceipt");
    if (!receiptRange || hash(body.subarray(receiptRange.start, receiptRange.end)) !== this.target.turnReceiptSha256 ||
        value.brainId !== this.target.brainId || value.turnCommitted !== true || value.suspended === true ||
        receipt.turnId !== this.target.turnId || receipt.inputSha256 !== this.target.inputSha256)
      throw new Error("Chat output body has no exact committed root turn receipt.");
    for (const binding of this.ledger) {
      const range = spans?.[binding.field] ?? canonicalObjectFieldRange(body, binding.field), payload = record(value[binding.field]);
      if (!range || hash(body.subarray(range.start, range.end)) !== binding.sha256 ||
          payload.id !== binding.identifier || (binding.field !== "humanMessage" || this.target.executionId === null) &&
          (payload.turn_id ?? payload.turnId) !== this.target.turnId ||
          this.connectedEpoch !== undefined && (payload.attention_epoch ?? 0) !== this.connectedEpoch)
        throw new Error("Chat output body diverged from its committed native ledger payload.");
    }
    const human = record(value.humanMessage), message = record(value.message), trace = record(value.trace);
    if (this.target.executionId !== null) {
      const alias = record(value.inheritedInputAlias);
      if (Object.keys(alias).sort().join(",") !== "attentionEpoch,humanMessageId,inputSha256,originalTurnId" ||
          alias.humanMessageId !== this.receipt.humanMessageId || alias.humanMessageId !== human.id ||
          typeof alias.originalTurnId !== "string" || !id.test(alias.originalTurnId) || alias.originalTurnId !== human.turn_id ||
          !Number.isSafeInteger(alias.attentionEpoch) || Number(alias.attentionEpoch) < 0 ||
          alias.attentionEpoch !== (human.attention_epoch ?? human.attentionEpoch ?? 0) || alias.inputSha256 !== this.target.inputSha256)
        throw new Error("Inherited chat output changed its authenticated historical human input alias.");
    }
    if (human.role !== "human" || message.role !== "brain" || typeof message.content !== "string" ||
        [value.text, value.response, value.content].some(text => text !== message.content) ||
        trace.input_sha256 !== this.target.inputSha256 || trace.parameter_checksum_after !== this.receipt.parameterChecksumAfter ||
        (this.target.executionId !== null && (value.executionId !== this.target.executionId || value.turnId !== this.target.turnId)))
      throw new Error("Chat output body changed its original aliases/input/root mapping.");
    this.require(this.target, this.rawRequestId);
  }
  async close(): Promise<void> {
    if (!proofs.has(this)) throw new Error("Chat proof cleanup has another actual owner.");
    if (this.#closed) return;
    await this.resources.close(); this.#closed = true; this.expectation.retired(this.resources);
  }
}

const nativeChatOutputVerifier = ChatOutputReceiveProof.prototype.verifyResult;
export function isCanonicalChatOutputVerifier(value: unknown): boolean { return value === nativeChatOutputVerifier; }

/** A Main-only request capability. BEGIN fields can never issue this object. */
export class ChatOutputReceiveExpectation {
  readonly brainDirectory: string;
  #request?: { id: string; method: OriginalMethod; child: ChildProcessWithoutNullStreams };
  #retry = new Map<string, Readonly<ChatOutputDelivery>>();
  #pendingResume?: Readonly<ChatOutputResume>;
  #savedOriginOwner?: Readonly<ChatOutputSavedOriginOwnerContext>;
  #savedOriginSelection?: Readonly<{ checkpointId: string }>;
  #savedOrigin?: ChatOutputSavedOrigin;
  #savedOriginDispatched = false;
  #savedOriginAttempt?: Readonly<ChatOutputSavedOriginAttempt>;
  #savedOriginRefusal?: Readonly<ChatOutputSavedOriginRefusal>;
  #savedOriginNotWritten = false;
  #resumeRequest?: { id: string; value: Readonly<ChatOutputResume> };
  #target?: Readonly<ChatOutputDelivery>;
  #epoch: number;
  #proving = false;
  #reviewedBudgetHandoff?: number;
  #receiveEpochCarry?: HostReceiveEpochCarry;
  #acceptedBudgetCarry?: { previousEpoch: number; newEpoch: number; carry: HostReceiveEpochCarry };
  #cancelledBudgetCarry?: { previousEpoch: number; carry?: HostReceiveEpochCarry };
  #metadataPressure?: { target: Readonly<ChatOutputDelivery>; rawId: string; resources: ProofResources; parent: HeldFile; ledger?: HeldFile };
  #resources = new Set<ProofResources>();
  #failedResources = new Set<ProofResources>();
  constructor(key: object, private readonly input: ExpectationInput) {
    if (key !== issuance || !(input.owners instanceof Map) || !(input.registry instanceof SharedResourceRegistry) ||
        !isAbsolute(input.brainDirectory) || !["chat", "resume_chat", "resume_inherited_chat"].includes(input.originalMethod))
      throw new Error("Chat output expectation requires its actual Main map, path and shared resource owner.");
    this.brainDirectory = resolve(input.brainDirectory);
    this.#epoch = input.registry.activeRuntimeEpoch(input.owner.brainId) ?? -1;
    Object.defineProperty(this, "brainDirectory", { writable: false, configurable: false });
    expectations.add(this); this.requireOwner();
  }
  private requireTurn(): void {
    const { owner, owners, ownerKey, originalMethod, registry } = this.input;
    if (!expectations.has(this) || owners.get(ownerKey) !== owner || owner.detached || !id.test(owner.brainId) || !id.test(owner.turnId) ||
        !digest.test(owner.inputSha256) || (originalMethod === "resume_inherited_chat") !== (owner.inheritedExecutionId !== undefined) ||
        owner.inheritedExecutionId !== undefined && !id.test(owner.inheritedExecutionId) || this.#epoch < 0)
      throw new Error("Chat output lost its actual Main turn/resource-epoch owner.");
  }
  private requireOwner(): void {
    this.requireTurn();
    if (this.input.registry.activeRuntimeEpoch(this.input.owner.brainId) !== this.#epoch)
      throw new Error("Chat output lost its actual Main turn/resource-epoch owner.");
  }
  bindRequest(rawId: string, method: OriginalMethod, child: ChildProcessWithoutNullStreams): void {
    this.requireOwner();
    if (!id.test(rawId) || this.#request || method !== this.input.originalMethod || !Number.isSafeInteger(child.pid) || child.pid === process.pid ||
        child.killed || child.exitCode !== null || !child.stdin.writable) throw new Error("Chat output cannot bind another actual raw RPC/worker.");
    this.#request = { id: rawId, method, child };
  }
  /** Exact live Main provenance for the separate saved-publication verifier.
   * Returning these data does not authenticate any selected file or cursor. */
  savedOriginOwner(child: ChildProcessWithoutNullStreams): Readonly<ChatOutputSavedOriginOwnerContext> {
    this.requireOwner();
    const request = this.#request, owner = this.input.owner;
    if (!request || request.child !== child || !["resume_chat", "resume_inherited_chat"].includes(request.method) ||
        child.killed || child.exitCode !== null || !child.stdin.writable)
      throw new Error("Saved chat origin requires its exact actual bound resume Worker.");
    this.#savedOriginOwner ??= Object.freeze({ brainDirectory: this.brainDirectory, brainId: owner.brainId,
      turnId: owner.turnId, inputSha256: owner.inputSha256, executionId: owner.inheritedExecutionId ?? null,
      registry: this.input.registry, memoryReading: this.input.memoryReading });
    return this.#savedOriginOwner;
  }
  requireSavedOriginOwner(context: Readonly<ChatOutputSavedOriginOwnerContext>, child: ChildProcessWithoutNullStreams): void {
    this.requireOwner();
    const owner = this.input.owner;
    if (!this.#savedOriginOwner || context !== this.#savedOriginOwner || this.savedOriginOwner(child) !== context ||
        context.brainDirectory !== this.brainDirectory || context.brainId !== owner.brainId || context.turnId !== owner.turnId ||
        context.inputSha256 !== owner.inputSha256 || context.executionId !== (owner.inheritedExecutionId ?? null) ||
        context.registry !== this.input.registry || context.memoryReading !== this.input.memoryReading)
      throw new Error("Saved chat origin changed its actual private Main context or loaded Worker.");
  }
  requireSavedOriginDispatch(context: Readonly<ChatOutputSavedOriginOwnerContext>, rawId: string,
    method: string, child: ChildProcessWithoutNullStreams): void {
    this.requireSavedOriginOwner(context, child);
    if (rawId !== this.#request?.id || method !== this.#request.method)
      throw new Error("Saved chat origin changed its current raw resume transport.");
    requireChatOutputSavedOriginDispatch(this, child, rawId, method);
  }
  /** Opt-in assertion of the already selected checkpoint, not a path/source
   * grant. No production caller enables cold finalization through this seam
   * until its separate Worker/Complete qualification is finished. */
  selectSavedOriginCheckpoint(checkpointId: string): void {
    this.requireOwner();
    if (this.#request || this.#savedOriginSelection || this.input.originalMethod !== "resume_chat" ||
        this.input.owner.inheritedExecutionId !== undefined || !/^[a-f0-9]{32}$/.test(checkpointId))
      throw new Error("Saved chat origin requires one unbound single-brain selected resume checkpoint.");
    this.#savedOriginSelection = Object.freeze({ checkpointId });
  }
  needsSavedOriginPreparation(): boolean { this.requireOwner(); return this.#savedOriginSelection !== undefined; }
  async prepareSavedOriginBeforeWrite(child: ChildProcessWithoutNullStreams): Promise<void> {
    if (!this.#savedOriginSelection) return;
    this.requireSavedOriginOwner(this.savedOriginOwner(child), child);
    if (this.#savedOrigin) throw new Error("Saved chat origin cannot repeat or rebaseline an earlier preparation attempt.");
    // Own descriptors, buffers and failed cleanup before the first await.
    this.#savedOrigin = issueChatOutputSavedOrigin(this, child);
    await this.#savedOrigin.prepare(this.#savedOriginSelection);
    this.#savedOrigin.require();
  }
  bindSavedOriginAtWrite(rawId: string, method: string, child: ChildProcessWithoutNullStreams): void {
    if (!this.#savedOriginSelection) return;
    if (!this.#savedOrigin || this.#savedOriginDispatched) throw new Error("Saved chat origin has no single prepared dispatch owner.");
    this.#savedOrigin.bindDispatch(rawId, method, child); this.#savedOriginDispatched = true;
  }
  savedOriginDispatchParameters(rawId: string, method: string, child: ChildProcessWithoutNullStreams): Readonly<ChatOutputSavedOriginAttempt> | undefined {
    if (!this.#savedOriginSelection) return;
    this.requireSavedOriginDispatch(this.savedOriginOwner(child), rawId, method, child);
    if (!this.#savedOrigin || !this.#savedOriginDispatched || this.#savedOriginAttempt || method !== "resume_chat")
      throw new Error("Saved-origin attempt requires its one exact private dispatched source.");
    this.#savedOrigin.requireBound(this, rawId, method, child);
    const source = this.#savedOrigin.sourceIdentity();
    this.#savedOriginAttempt = Object.freeze({ format: "omni-chat-saved-origin-attempt", version: 1,
      attemptNonce: randomBytes(32).toString("hex"), brainId: this.input.owner.brainId,
      checkpointId: this.#savedOriginSelection.checkpointId,
      sourceParentSha256: source.rootMetadataSha256, manifestSha256: source.capsuleSha256 });
    return this.#savedOriginAttempt;
  }
  /** Only the actual pending error-consumption scope may issue this narrow
   * failure disposition. It ends Main metadata reads, not the saved turn. */
  noteSavedOriginRefusal(value: unknown, rawId: string, method: string, child: ChildProcessWithoutNullStreams): void {
    requireChatOutputSavedOriginRejection(this, child, rawId, method);
    this.requireSavedOriginOwner(this.savedOriginOwner(child), child);
    const refusal = checkedChatOutputSavedOriginRefusal(value), attempt = this.#savedOriginAttempt;
    if (!attempt || !this.#savedOrigin || !this.#savedOriginDispatched || this.#savedOriginRefusal ||
        this.#target || this.#pendingResume || this.#metadataPressure || this.#proving ||
        this.#request?.id !== rawId || this.#request.method !== method || method !== "resume_chat" ||
        refusal.requestId !== rawId || refusal.method !== method ||
        ["attemptNonce", "brainId", "checkpointId", "sourceParentSha256", "manifestSha256"].some(field =>
          refusal[field as keyof ChatOutputSavedOriginRefusal] !== attempt[field as keyof ChatOutputSavedOriginAttempt]))
      throw new Error("Saved-origin refusal lost its actual current request/source/nonce.");
    this.#savedOrigin.requireBound(this, rawId, method, child);
    const source = this.#savedOrigin.sourceIdentity();
    if (source.rootMetadataSha256 !== refusal.sourceParentSha256 || source.capsuleSha256 !== refusal.manifestSha256)
      throw new Error("Saved-origin refusal changed its actual immutable selected source.");
    this.#savedOriginRefusal = refusal;
  }
  noteSavedOriginNotWritten(rawId: string, method: string, child: ChildProcessWithoutNullStreams): void {
    if (!this.#savedOrigin) return;
    requireChatOutputSavedOriginNotWritten(this, child, rawId, method);
    this.requireSavedOriginOwner(this.savedOriginOwner(child), child);
    this.#savedOriginNotWritten = true;
  }
  private originalRequestIdentity(): { id: string; method: OriginalMethod } {
    const request = this.#request;
    if (!request) throw new Error("Chat output has no actual dispatched request owner.");
    // This target exists only after the selected-parent AND native ledger
    // proof succeeded, never from a BEGIN or completion-shaped JSON record.
    // It outlives retirement of the now-unneeded saved-origin read buffers.
    if (this.#target) return { id: this.#target.originalRequestId, method: this.#target.originalMethod };
    if (this.#savedOriginDispatched) {
      if (!this.#savedOrigin) throw new Error("Saved chat publication lost its original dispatched proof.");
      this.#savedOrigin.requireBound(this, request.id, request.method, request.child);
      const publication = this.#savedOrigin.publication();
      return { id: publication.originalRequestId, method: publication.originalMethod };
    }
    return { id: request.id, method: request.method };
  }
  requireInitialReceive(target: Readonly<ChatOutputDelivery>, rawId: string, method: string,
    child: ChildProcessWithoutNullStreams): void {
    if (!this.#request || rawId !== this.#request.id || method !== this.#request.method || child !== this.#request.child)
      throw new Error("Initial chat receive changed its actual current transport.");
    this.requireBound(target, rawId);
  }
  requireNoUnfinishedSavedOrigin(): void {
    if (this.#savedOrigin) throw new Error("The actual saved chat origin still owns its read/dispatch lifetime.");
  }
  async retireSavedOrigin(custody: MainChatResultCustody): Promise<void> {
    if (!this.#savedOrigin) return;
    custody.requireSavedOriginRetirement(this);
    await this.#savedOrigin.close(); this.#savedOrigin = undefined;
  }
  bindRetryRequest(rawId: string, child: ChildProcessWithoutNullStreams, target: Readonly<ChatOutputDelivery>): void {
    if (this.#reviewedBudgetHandoff !== undefined) throw new Error("Chat receive awaits its finite reviewed budget transition.");
    this.requireBound(target, this.#request?.id ?? "");
    const retained = this.#target ?? this.#metadataPressure?.target;
    if (!id.test(rawId) || this.#retry.has(rawId) || child !== this.#request!.child || !retained || !sameChatOutputDelivery(retained, target))
      throw new Error("Chat output retry lost its exact original target/worker.");
    this.#retry.set(rawId, checkedChatOutputDelivery(target));
  }
  /** Called only for an actual correlated error on this originally issued
   * request/child. Its scalars grant no completion/body/parent authority. */
  noteOutputPending(data: unknown, rawId: string, method: string, child: ChildProcessWithoutNullStreams): void {
    this.requireOwner();
    const request = this.#request, row = record(data);
    const stageOne = row.chatFinalizationPending === true;
    const fields = stageOne ? ["chatFinalizationPending", "recoverable", "sourcePreserved", "committed", "neuralWorkRepeated",
      "brainId", "resumeId", "originalRequestId", "originalMethod", "turnId", "inputSha256", "executionId"] :
      ["chatOutputSourcePending", "recoverable", "sourcePreserved", "neuralWorkRepeated", "brainId", "resumeId",
        "originalRequestId", "originalMethod", "turnId", "inputSha256", "executionId", "stage"];
    if (!request || child !== request.child || child.killed || child.exitCode !== null || !child.stdin.writable ||
        !(rawId === request.id && method === request.method ||
          rawId === this.#resumeRequest?.id && method === "chat_output_resume") ||
        Object.keys(row).sort().join(",") !== fields.sort().join(",") || row.recoverable !== true || row.sourcePreserved !== true ||
        row.neuralWorkRepeated !== false || (stageOne ? row.committed !== false : row.chatOutputSourcePending !== true || row.stage !== "result-materialization"))
      throw new Error("Chat output pressure has no exact original pending Main request/child.");
    const value = checkedChatOutputResume({ format: "omni-chat-output-resume", version: 1, brainId: row.brainId,
      storagePath: this.brainDirectory, originalRequestId: row.originalRequestId, originalMethod: row.originalMethod,
      turnId: row.turnId, inputSha256: row.inputSha256, executionId: row.executionId, resumeId: row.resumeId });
    const owner = this.input.owner;
    const original = this.originalRequestIdentity();
    if (value.brainId !== owner.brainId || value.turnId !== owner.turnId || value.inputSha256 !== owner.inputSha256 ||
        value.executionId !== (owner.inheritedExecutionId ?? null) || value.originalRequestId !== original.id || value.originalMethod !== original.method ||
        this.#target || this.#pendingResume && !sameChatOutputResume(this.#pendingResume, value))
      throw new Error("Chat output pressure changed its original root/turn/input or private continuation identity.");
    this.#pendingResume ??= value;
  }
  /** One current resume binding, never an unbounded history of retry grants. */
  bindResumeRequest(rawId: string, child: ChildProcessWithoutNullStreams, params: Readonly<ChatOutputResume>): void {
    this.requireOwner();
    const value = checkedChatOutputResume(params), request = this.#request;
    if (!request || child !== request.child || child.killed || child.exitCode !== null || !child.stdin.writable ||
        this.#reviewedBudgetHandoff !== undefined || this.#target || !this.#pendingResume || !sameChatOutputResume(this.#pendingResume, value) ||
        !id.test(rawId) || rawId === request.id || rawId === this.#resumeRequest?.id || this.#retry.has(rawId))
      throw new Error("Chat output resume lost its exact retained invocation/source/child.");
    this.#resumeRequest = { id: rawId, value };
  }
  retainedResume(): Readonly<ChatOutputResume> | undefined {
    this.requireOwner();
    const request = this.#request;
    if (!request || request.child.killed || request.child.exitCode !== null || !request.child.stdin.writable)
      throw new Error("Chat output resume has no original loaded child owner.");
    return this.#target ? undefined : this.#pendingResume;
  }
  ramReviewParameters(): ChatOutputRamQuery {
    this.requireTurn();
    const recovery = this.#target ?? this.#metadataPressure?.target;
    const source = recovery ? { kind: "committed-body" as const, delivery: recovery } : this.#pendingResume ? {
      kind: "retained-output" as const, originalRequestId: this.#pendingResume.originalRequestId, originalMethod: this.#pendingResume.originalMethod,
      turnId: this.#pendingResume.turnId, inputSha256: this.#pendingResume.inputSha256, executionId: this.#pendingResume.executionId,
      resumeId: this.#pendingResume.resumeId } : undefined;
    if (!source || !this.#request) throw new Error("RAM review has no actual pending original request/result.");
    return checkedChatOutputRamQuery(Object.freeze({ format: "omni-chat-output-ram-source", version: 1,
      brainId: this.input.owner.brainId, storagePath: this.brainDirectory, source: Object.freeze(source) }));
  }
  acceptRamAuthority(data: unknown, child: ChildProcessWithoutNullStreams): ChatOutputRamAuthority {
    this.requireOwner();
    const value = checkedChatOutputRamAuthority(data), query = this.ramReviewParameters();
    if (!this.#request || this.#request.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable ||
        value.brainId !== query.brainId || value.workerPid !== child.pid || value.mainPid !== process.pid ||
        value.mainSession !== this.input.registry.inventorySession || value.epoch !== this.#epoch ||
        value.budget !== this.input.registry.status().activeRuntimeBudgets.find(row => row.brainId === query.brainId)?.budgetBytes ||
        value.sourceSha256 !== createHash("sha256").update(chatOutputRamCanonical(query), "utf8").digest("hex"))
      throw new Error("RAM authority changed its actual original child/source/ledger session.");
    return new ChatOutputRamAuthority(issuance, this, child, query, value);
  }
  requireRamQueryChild(child: ChildProcessWithoutNullStreams | undefined): void {
    this.requireTurn();
    if (!child || this.#request?.child !== child || child.killed || child.exitCode !== null || !child.stdin.writable)
      throw new Error("Reply RAM query requires its actual original loaded Worker child.");
    this.ramReviewParameters();
  }
  requireRamAuthorityOwner(authority: ChatOutputRamAuthority): void {
    this.requireTurn();
    if (!ramAuthorities.has(authority) || authority.expectation !== this || this.#request?.child !== authority.child ||
        authority.child.killed || authority.child.exitCode !== null || !authority.child.stdin.writable ||
        chatOutputRamCanonical(authority.query) !== chatOutputRamCanonical(this.ramReviewParameters()))
      throw new Error("RAM authority lost its actual original source/child custody.");
  }
  requireBound(target: Readonly<ChatOutputDelivery>, rawId: string): void {
    this.requireOwner();
    const checked = checkedChatOutputDelivery(target), request = this.#request, owner = this.input.owner;
    const original = this.originalRequestIdentity();
    const retry = this.#retry.get(rawId);
    const resumed = rawId === this.#resumeRequest?.id && this.#pendingResume &&
      sameChatOutputResume(this.#resumeRequest.value, this.#pendingResume);
    if (!request || checked.brainId !== owner.brainId || checked.turnId !== owner.turnId || checked.inputSha256 !== owner.inputSha256 ||
        checked.executionId !== (owner.inheritedExecutionId ?? null) || checked.originalRequestId !== original.id || checked.originalMethod !== original.method ||
        request.child.killed || request.child.exitCode !== null || !request.child.stdin.writable ||
        rawId !== request.id && !resumed && (!retry || !sameChatOutputDelivery(retry, checked)) ||
        this.#target && !sameChatOutputDelivery(this.#target, checked))
      throw new Error("Chat output changed its exact originally dispatched source.");
  }
  retired(resources: ProofResources): void { this.#resources.delete(resources); this.#failedResources.delete(resources); }
  private holdsMetadataPressure(resources: ProofResources): boolean { return this.#metadataPressure?.resources === resources; }
  async retryCleanup(): Promise<void> {
    for (const resources of [...this.#failedResources]) { await resources.close(); this.retired(resources); }
    if (this.#savedOrigin && (!this.#savedOriginDispatched || this.#savedOriginNotWritten || this.#savedOriginRefusal)) {
      await this.#savedOrigin.close(); this.#savedOrigin = undefined; this.#savedOriginSelection = undefined;
      this.#savedOriginAttempt = undefined; this.#savedOriginDispatched = false;
    }
  }
  /** Identity for a readonly re-delivery request, never a body/ACK grant. */
  retainedDeliveryTarget(): Readonly<ChatOutputDelivery> | undefined {
    this.requireOwner(); return this.#target ?? this.#metadataPressure?.target;
  }
  requireCompletedDelivery(delivery: Readonly<ChatOutputDelivery>): void {
    if (!this.#target || !this.#request || !sameChatOutputDelivery(this.#target, checkedChatOutputDelivery(delivery)))
      throw new Error("Chat configuration application awaits its actual authenticated completion target.");
    this.requireBound(delivery, this.#request.id);
  }
  requireConfigurationApplication(delivery: Readonly<ChatOutputDelivery>, permit?: ChatOutputConfigurationApplyPermit): void {
    if (!(permit instanceof ChatOutputConfigurationApplyPermit))
      throw new Error("Chat configuration change awaits its actual host-receipt and no-future-copy custodian.");
    permit.require(this, delivery);
  }
  /** The object, not these scalar diagnostics, is recovery authority. A
   * source-metadata pause authenticates NO completion target or host receipt. */
  requireBudgetRecovery(): Readonly<{ brainId: string; workerPid: number; previousEpoch: number } &
    ({ stage: "source-metadata" } | { stage: "committed-body"; delivery: Readonly<ChatOutputDelivery> } |
      { stage: "retained-output"; resume: Readonly<ChatOutputResume> })> {
    this.requireOwner();
    if (!this.#request) throw new Error("Chat receive budget recovery awaits its actual originally dispatched request.");
    const base = { brainId: this.input.owner.brainId, workerPid: this.#request.child.pid!, previousEpoch: this.#epoch };
    if (this.#target) {
      this.requireBound(this.#target, this.#request.id);
      return Object.freeze({ ...base, stage: "committed-body", delivery: this.#target });
    }
    if (this.#pendingResume) return Object.freeze({ ...base, stage: "retained-output", resume: this.#pendingResume });
    const pressure = this.#metadataPressure;
    if (!pressure || pressure.resources.lease || pressure.resources.buffer)
      throw new Error("Chat receive budget recovery awaits its actual held selected-file metadata pressure boundary.");
    this.requireBound(pressure.target, pressure.rawId); pressure.resources.requireFiles();
    return Object.freeze({ ...base, stage: "source-metadata" });
  }
  /** Registry-only runtime capability check; a shaped stage/epoch is not it. */
  requireRegistryBudgetCarry(registry: SharedResourceRegistry, brainId: string, previousEpoch: number): void {
    this.requireTurn();
    if (this.input.registry !== registry || this.input.owner.brainId !== brainId || this.#epoch !== previousEpoch ||
        this.#reviewedBudgetHandoff !== previousEpoch || !this.#request ||
        (!this.#target && !this.#metadataPressure && !this.#pendingResume))
      throw new Error("Reply RAM carry has no actual latched source/registry expectation.");
  }
  async prepareReviewedBudgetIncrease(): Promise<number> {
    if (this.#reviewedBudgetHandoff !== undefined || this.#proving) throw new Error("Chat receive already owns its finite proof/budget transition.");
    this.requireBudgetRecovery();
    // Set the latch BEFORE cleanup yields. No new proof/body allocation may
    // race selection/save, including an async cleanup callback.
    this.#reviewedBudgetHandoff = this.#epoch;
    try {
      await this.retryCleanup(); await this.input.registry.retryHostReceiveRetirements(); this.requireBudgetRecovery();
      this.#receiveEpochCarry = this.input.registry.prepareHostReceiveEpochCarry(this, this.input.owner.brainId, this.#epoch);
    } catch (error) { this.#reviewedBudgetHandoff = undefined; throw error; }
    return this.#epoch;
  }
  /** A factual read of this exact private preparation, not an epoch grant. */
  hasReviewedBudgetHandoff(previousEpoch: number): boolean {
    this.requireTurn();
    if (this.#epoch !== previousEpoch) throw new Error("Reply preparation belongs to another actual source epoch.");
    return this.#reviewedBudgetHandoff === previousEpoch;
  }
  cancelReviewedBudgetIncrease(previousEpoch: number): void {
    this.requireTurn();
    const cancelled = this.#cancelledBudgetCarry;
    if (this.#reviewedBudgetHandoff === undefined && this.#epoch === previousEpoch && cancelled?.previousEpoch === previousEpoch) {
      if (this.input.registry.activeRuntimeEpoch(this.input.owner.brainId) !== previousEpoch)
        throw new Error("Reply cancellation acknowledgement changed its actual original declaration.");
      if (cancelled.carry) this.input.registry.requireHostReceiveEpochCarryCancelled(cancelled.carry, this);
      return;
    }
    this.requireBudgetRecovery();
    if (this.#reviewedBudgetHandoff !== previousEpoch || this.#epoch !== previousEpoch)
      throw new Error("Chat receive cannot cancel another reviewed budget transition.");
    this.#cancelledBudgetCarry = { previousEpoch, carry: this.#receiveEpochCarry };
    if (this.#receiveEpochCarry) this.input.registry.cancelHostReceiveEpochCarry(this.#receiveEpochCarry, this);
    this.#receiveEpochCarry = undefined;
    this.#reviewedBudgetHandoff = undefined;
  }
  /** Only the existing reviewed RAM-selection caller uses this after commit.
   * Only the real registry carry may retain existing allocations unchanged. */
  acceptReviewedBudgetEpoch(previousEpoch: number, newEpoch: number): void {
    this.requireTurn();
    const accepted = this.#acceptedBudgetCarry;
    if (this.#reviewedBudgetHandoff === undefined && this.#epoch === newEpoch && accepted?.previousEpoch === previousEpoch &&
        accepted.newEpoch === newEpoch) {
      this.input.registry.requireHostReceiveEpochCarryAccepted(accepted.carry, this, newEpoch);
      return;
    }
    if ((!this.#target && !this.#metadataPressure && !this.#pendingResume) || !this.#request || previousEpoch !== this.#epoch ||
        this.#reviewedBudgetHandoff !== previousEpoch || !Number.isSafeInteger(newEpoch) || newEpoch <= previousEpoch ||
        this.input.registry.activeRuntimeEpoch(this.input.owner.brainId) !== newEpoch || this.#request.child.killed ||
        this.#request.child.exitCode !== null || !this.#request.child.stdin.writable)
      throw new Error("Reviewed chat budget handoff changed its exact source/epoch or still-live allocations.");
    this.#metadataPressure?.resources.requireFiles();
    if (!this.#receiveEpochCarry) throw new Error("Reply RAM increase has no actual retained lease epoch transition.");
    // Own the real receipt before its callback-free Registry mutation; a lost
    // return acknowledgement can only repeat this same transition.
    this.#acceptedBudgetCarry = { previousEpoch, newEpoch, carry: this.#receiveEpochCarry };
    this.input.registry.acceptHostReceiveEpochCarry(this.#receiveEpochCarry, this, newEpoch);
    this.#receiveEpochCarry = undefined;
    this.#epoch = newEpoch; this.#reviewedBudgetHandoff = undefined;
  }
  async require(targetValue: Readonly<ChatOutputDelivery>, rawId: string, method: string,
    child: ChildProcessWithoutNullStreams): Promise<ChatOutputReceiveProof> {
    if (this.#reviewedBudgetHandoff !== undefined || this.#proving) throw new Error("Chat receive awaits its finite proof/reviewed budget transition.");
    const target = checkedChatOutputDelivery(targetValue);
    this.requireBound(target, rawId);
    if (child !== this.#request!.child || method !== (rawId === this.#request!.id ? this.#request!.method :
        rawId === this.#resumeRequest?.id ? "chat_output_resume" : "chat_result_delivery"))
      throw new Error("Chat output proof request changed its actual child/method.");
    const pressure = this.#metadataPressure;
    if (pressure && !sameChatOutputDelivery(pressure.target, target))
      throw new Error("Metadata-pressure retry cannot substitute another original target/request.");
    this.#metadataPressure = undefined; this.#proving = true;
    const resources = pressure?.resources ?? new ProofResources(); this.#resources.add(resources);
    const current = () => { this.requireBound(target, rawId); resources.requireFiles(); };
    try {
      if (realpathSync(this.brainDirectory) !== this.brainDirectory) throw new Error("Chat output source directory cannot contain symlinks.");
      const engine = join(this.brainDirectory, "engine");
      let parent: HeldFile, ledgerFile: HeldFile | undefined;
      if (pressure) { current(); parent = pressure.parent; ledgerFile = pressure.ledger; }
      else {
        await resources.file(this.brainDirectory, true); current();
        await resources.file(engine, true); current();
        parent = await resources.file(join(engine, "brain.json")); current();
        // Only determine which file custody to hold before Root decode. A
        // stage is never substituted for the authenticated Root or receipt.
        const stage = join(engine, "mini-connected-sources");
        if (lstatSync(stage, { throwIfNoEntry: false })) await resources.file(stage, true);
        else ledgerFile = await resources.file(join(engine, "conversation.sqlite3"));
        current();
      }
      const bytes = Number(parent.stat.size), forecast = bytes * 48 + 2 * 1024 * 1024;
      if (!Number.isSafeInteger(bytes) || bytes < 2 || bytes > bufferConstants.MAX_LENGTH || bytes > bufferConstants.MAX_STRING_LENGTH || !Number.isSafeInteger(forecast))
        throw new Error("Committed chat parent is retained; this platform cannot admit its exact metadata proof.");
      try {
        resources.lease = await this.input.registry.reserveHostReceive(target.brainId, child.pid!, bytes, forecast, this.input.memoryReading, current);
      } catch (error) {
        // Only the actual stat-held, original Main invocation reaches this
        // pre-auth quota recovery. No JSON completion is authenticated yet.
        current(); this.#metadataPressure = { target, rawId, resources, parent, ledger: ledgerFile };
        if (error instanceof Error) Object.assign(error, { chatMetadataAdmissionPending: true, retirementOwner: this });
        throw error;
      }
      this.#metadataPressure = undefined;
      current(); resources.buffer = Buffer.allocUnsafeSlow(bytes); resources.lease.bindBacking(resources.buffer);
      for (let offset = 0; offset < bytes;) {
        current(); const read = await parent.handle.read(resources.buffer, offset, Math.min(chunkBytes, bytes - offset), offset);
        current(); if (!read.bytesRead) throw new Error("Committed chat selected parent ended before its exact stat size.");
        offset += read.bytesRead;
      }
      if (hash(resources.buffer) !== target.parentSha256) throw new Error("Chat output target does not name the actual selected root parent.");
      const raw = new TextDecoder("utf-8", { fatal: true }).decode(resources.buffer), metadata = record(JSON.parse(raw));
      if (metadata.format === connectedMiniRootFormat && !ledgerFile) {
        const { connected, database, imageBytes } = await openSelectedMiniConversation(engine, raw, metadata, target, resources, current);
        const { receipt, bindings, attentionEpoch } = selectedMiniChatBindings(database, imageBytes, target, current);
        const proof = new ChatOutputReceiveProof(issuance, this, target, rawId, resources, receipt, bindings, connected, attentionEpoch);
        this.#target ??= target;
        return proof;
      }
      if (!ledgerFile || metadata.format === connectedMiniRootFormat || metadata.brain_id !== target.brainId || !Array.isArray(metadata.completed_chat_turns))
        throw new Error("Chat output selected parent belongs to another root.");
      const receiptArray = canonicalObjectFieldRange(resources.buffer, "completed_chat_turns");
      let receipt: RecordValue | undefined;
      if (receiptArray) for (const range of canonicalArrayValueRanges(resources.buffer, receiptArray)) {
        const candidate = record(JSON.parse(resources.buffer.subarray(range.start, range.end).toString("utf8")));
        if (candidate.turnId === target.turnId && candidate.inputSha256 === target.inputSha256) {
          if (receipt || hash(resources.buffer.subarray(range.start, range.end)) !== target.turnReceiptSha256)
            throw new Error("Chat output changed or duplicated its exact root completion receipt.");
          receipt = candidate;
        }
      }
      if (!receipt || receipt.format !== "omni-completed-chat-turn" || receipt.formatVersion !== 1 ||
          !Number.isSafeInteger(receipt.inferenceCount) || Number(receipt.inferenceCount) < 1 ||
          typeof receipt.parameterChecksumAfter !== "string" || !digest.test(receipt.parameterChecksumAfter))
        throw new Error("Chat output has no actual committed turn receipt.");
      if (target.executionId !== null) {
        const entries = record(metadata.connected_executions).entries;
        const entry = Array.isArray(entries) ? entries.map(record).find(value => value.id === target.executionId) : undefined;
        const completion = record(entry?.completion);
        if (!entry || entry.status !== "complete" || entry.rootTurnId !== target.turnId || completion.turnId !== target.turnId ||
            entry.rootHumanMessageId !== receipt.humanMessageId ||
            typeof completion.resultPath !== "string" || typeof completion.sha256 !== "string" || !digest.test(completion.sha256))
          throw new Error("Inherited chat output has not committed its root completion fate.");
        const path = resolve(this.brainDirectory, completion.resultPath), rel = relative(this.brainDirectory, path);
        if (isAbsolute(completion.resultPath) || rel === "" || rel.startsWith(`..${sep}`) || rel === ".." || realpathSync(path) !== path)
          throw new Error("Inherited chat completion escaped its actual root-owned path.");
        const completionFile = await resources.file(path); current(); resources.scratch = Buffer.allocUnsafeSlow(chunkBytes);
        const checksum = createHash("sha256");
        for (let offset = 0; offset < Number(completionFile.stat.size);) {
          current(); const read = await completionFile.handle.read(resources.scratch, 0, Math.min(chunkBytes, Number(completionFile.stat.size) - offset), offset);
          current(); if (!read.bytesRead) throw new Error("Inherited completion ended before its selected file boundary.");
          checksum.update(resources.scratch.subarray(0, read.bytesRead)); offset += read.bytesRead;
        }
        if (checksum.digest("hex") !== completion.sha256) throw new Error("Inherited root completion receipt file checksum changed.");
      }
      resources.database = new DatabaseSync(sqliteFilename(ledgerFile.path), { readOnly: true });
      resources.database.exec("PRAGMA query_only=ON; PRAGMA cache_size=-256; BEGIN;"); current();
      const database = resources.database, conversation = record(metadata.conversation);
      const boundedHead = database.prepare("SELECT sequence,LENGTH(CAST(row_sha256 AS BLOB)) AS bytes FROM entries ORDER BY sequence DESC LIMIT 1").get();
      if (!boundedHead || !Number.isSafeInteger(boundedHead.sequence) || Number(boundedHead.sequence) < 1 || boundedHead.bytes !== 64)
        throw new Error("Chat output native ledger head has no bounded scalar identity.");
      const head = database.prepare("SELECT sequence,row_sha256 FROM entries WHERE sequence=?").get(Number(boundedHead.sequence));
      if (database.prepare("SELECT value FROM meta WHERE key='brain_id'").get()?.value !== target.brainId ||
          database.prepare("SELECT value FROM meta WHERE key='format'").get()?.value !== "omni-neural-conversation-ledger" ||
          !head || head.sequence !== conversation.headSequence || head.row_sha256 !== conversation.headSha256)
        throw new Error("Chat output has another saved root/native conversation head.");
      const bindings: LedgerBinding[] = [];
      for (const [field, kind, receiptField] of [["humanMessage", "message", "humanMessageId"], ["message", "message", "brainMessageId"], ["trace", "trace", "traceId"]] as const) {
        const messageId = identifier(receipt[receiptField]);
        // Never read/decode the potentially huge payload_json before the body
        // RAM grant. Indexed scalar digests/lengths suffice for this proof.
        const bounded = database.prepare("SELECT sequence,LENGTH(CAST(payload_sha256 AS BLOB)) AS bytes FROM entries WHERE entry_key=? AND kind=?")
          .get(`${kind}:${messageId}`, kind);
        if (!bounded || !Number.isSafeInteger(bounded.sequence) || Number(bounded.sequence) < 1 || bounded.bytes !== 64)
          throw new Error("Chat output completion references no exact native ledger payload.");
        const row = database.prepare("SELECT payload_sha256 FROM entries WHERE sequence=?").get(Number(bounded.sequence));
        if (!row || typeof row.payload_sha256 !== "string" || !digest.test(row.payload_sha256)) throw new Error("Chat output changed its bounded payload digest.");
        bindings.push({ field, identifier: messageId, sha256: row.payload_sha256, sequence: Number(bounded.sequence) });
      }
      // Bind every selected payload digest to the ACTUAL saved parent head,
      // not merely another mutable scalar in SQLite. Walk only the scalar
      // suffix down to the earliest selected receipt row; no payload JSON.
      const earliest = Math.min(...bindings.map(binding => binding.sequence));
      let expectedHash = conversation.headSha256, expectedSequence = conversation.headSequence;
      if (typeof expectedHash !== "string" || !digest.test(expectedHash) || !Number.isSafeInteger(expectedSequence) || Number(expectedSequence) < earliest)
        throw new Error("Chat output parent has no valid anchored native ledger head.");
      const boundedHeaders = database.prepare("SELECT sequence,LENGTH(CAST(entry_key AS BLOB)) AS key_bytes,LENGTH(CAST(kind AS BLOB)) AS kind_bytes,LENGTH(CAST(created_at AS BLOB)) AS time_bytes,LENGTH(CAST(payload_sha256 AS BLOB)) AS payload_bytes,LENGTH(CAST(previous_sha256 AS BLOB)) AS previous_bytes,LENGTH(CAST(row_sha256 AS BLOB)) AS row_bytes FROM entries WHERE sequence=?");
      const header = database.prepare("SELECT sequence,entry_key,kind,created_at,attention_epoch,payload_sha256,previous_sha256,row_sha256 FROM entries WHERE sequence=?");
      for (let sequence = Number(expectedSequence); sequence >= earliest; sequence--) {
        current(); const size = boundedHeaders.get(sequence);
        if (!size || !Number.isSafeInteger(size.key_bytes) || Number(size.key_bytes) < 1 || Number(size.key_bytes) > 2048 ||
            !Number.isSafeInteger(size.kind_bytes) || Number(size.kind_bytes) < 1 || Number(size.kind_bytes) > 16 ||
            !Number.isSafeInteger(size.time_bytes) || Number(size.time_bytes) < 1 || Number(size.time_bytes) > 128 ||
            size.payload_bytes !== 64 || size.previous_bytes !== 64 || size.row_bytes !== 64)
          throw new Error("Chat output native hash-chain header exceeds its bounded scalar proof.");
        const row = header.get(sequence)!;
        if (!Number.isSafeInteger(row.attention_epoch) || Number(row.attention_epoch) < 0 || typeof row.entry_key !== "string" ||
            typeof row.created_at !== "string" || !["message", "action", "trace"].includes(String(row.kind)) ||
            typeof row.payload_sha256 !== "string" || !digest.test(row.payload_sha256) || typeof row.previous_sha256 !== "string" ||
            !digest.test(row.previous_sha256) || row.row_sha256 !== expectedHash)
          throw new Error("Chat output native hash-chain scalar membership changed.");
        const canonicalHeader = JSON.stringify({ attentionEpoch: row.attention_epoch, createdAt: row.created_at, entryKey: row.entry_key,
          kind: row.kind, payloadSha256: row.payload_sha256, previousSha256: row.previous_sha256, sequence });
        if (createHash("sha256").update(canonicalHeader).digest("hex") !== expectedHash)
          throw new Error("Chat output native hash-chain no longer anchors its selected payload to the parent.");
        for (const binding of bindings) if (binding.sequence === sequence &&
            (row.entry_key !== `${binding.field === "trace" ? "trace" : "message"}:${binding.identifier}` || row.payload_sha256 !== binding.sha256))
          throw new Error("Chat output selected payload has another anchored ledger identity.");
        expectedHash = row.previous_sha256;
      }
      current();
      const proof = new ChatOutputReceiveProof(issuance, this, target, rawId, resources, receipt, bindings);
      this.#target ??= target;
      return proof;
    } catch (error) {
      if (this.holdsMetadataPressure(resources)) throw error;
      try { await resources.close(); this.#resources.delete(resources); }
      catch (cleanupError) {
        this.#failedResources.add(resources);
        if (error instanceof Error) Object.assign(error, { sourceCleanupPending: true, cleanupError, retirementOwner: this });
      }
      throw error;
    } finally { this.#proving = false; }
  }
}

export function issueChatOutputReceiveExpectation(input: ExpectationInput): ChatOutputReceiveExpectation {
  return new ChatOutputReceiveExpectation(issuance, input);
}

/** Size the ACTUAL closed full-result graph without stringifying or cloning
 * it first. Aliases are deliberately counted per occurrence; cycles refuse.
 * The iterator stack/ancestor set grows with depth, not reply/history length. */
export function chatResultCopyForecast(value: unknown): number {
  let bytes = 1048576;
  const add = (amount: number) => { bytes += amount; if (!Number.isSafeInteger(bytes) || bytes < 0) throw new Error("Full chat copy exceeds an exactly representable RAM forecast; original output is retained."); };
  const ancestors = new Set<object>();
  function* children(object: object): Generator<unknown> {
    for (const key in object) {
      if (!Object.prototype.hasOwnProperty.call(object, key)) continue;
      const property = Object.getOwnPropertyDescriptor(object, key)!;
      if (!property.enumerable) continue;
      if (!("value" in property)) throw new Error("Chat result copy cannot invoke a getter as source authority.");
      add(256 + key.length * 32); yield property.value;
    }
  }
  const stack: Array<{ iterator: Iterator<unknown>; owner?: object }> = [{ iterator: [value][Symbol.iterator]() }];
  while (stack.length) {
    const frame = stack[stack.length - 1]!, next = frame.iterator.next();
    if (next.done) { if (frame.owner) ancestors.delete(frame.owner); stack.pop(); continue; }
    const child = next.value;
    if (typeof child === "string") { add(256 + child.length * 32); continue; }
    if (child === null || child === undefined || typeof child === "boolean" || typeof child === "number" && Number.isFinite(child)) { add(64); continue; }
    if (typeof child !== "object" || ![Object.prototype, null, Array.prototype].includes(Object.getPrototypeOf(child)))
      throw new Error("Chat result copy requires its actual closed data graph.");
    if (ancestors.has(child)) throw new Error("Chat result copy cannot serialize a cyclic result; the original body is retained.");
    add(512 + (Array.isArray(child) ? child.length * 16 : 0)); ancestors.add(child);
    stack.push({ iterator: children(child), owner: child });
  }
  return bytes;
}

interface MainCustodyInput {
  readonly source: ChatOutputReceiveSource; readonly rawWorkerResult: unknown; readonly result: ChatResult;
  readonly storage: HostResultStorageLease; readonly expectation: ChatOutputReceiveExpectation;
  readonly engine: EngineSupervisor; readonly registry: SharedResourceRegistry;
  readonly memoryReading: () => Promise<HostReceiveMemoryReading>;
  readonly retainedMiniResumeOwner?: RetainedMiniLiveObservationOwner;
  readonly miniPrimaryKvResumeReceipt?: import("./miniPrimaryKvResumeReceipt").MiniPrimaryKvResumeReceipt;
  readonly finished: (custody: MainChatResultCustody, permit: ChatOutputConfigurationApplyPermit) => Promise<void>;
}

/** Process-local review custody only. Its diagnostic kind is selected by the
 * actual Core, never a renderer/epoch flag. It grants no copy or execution. */
export class ChatOutputReviewHold {
  readonly kind: "live-review" | "ending-cleanup";
  constructor(key: object, core: MainChatResultCustody, expectation: ChatOutputReceiveExpectation,
    result: ChatResult, kind: "live-review" | "ending-cleanup") {
    if (key !== issuance || !mainCustodians.has(core) || !expectations.has(expectation))
      throw new Error("Reply review hold has no actual private Core/expectation issuer.");
    this.kind = kind;
    reviewHoldRecords.set(this, { core, originalCore: new WeakRef(core), expectation: new WeakRef(expectation),
      originalResult: new WeakRef(result), kind, releasing: false, settled: false });
    Object.freeze(this);
  }
}

type OutputHeader = Pick<BrainDocument, "config" | "name" | "updatedAt">;
type HeaderParticipant = NonDesktopChatOutputParticipant | DesktopAdmissionIntegrity;
type ReadIntegrityGuard = { require(): void; close(): void };
interface HeaderAlias {
  result: ChatResult; brain: BrainDocument; old: OutputHeader;
  full: { require(): void }; header: { readonly signature: string; require(): void }; invariant: { require(): void };
}
interface HeaderTransitionState {
  scope: ChatOutputHeaderTransition; window: ChatOutputIntegrityWindow; lease: HostReceiveRamLease;
  result: ChatResult; expectation: ChatOutputReceiveExpectation; aliases: HeaderAlias[];
  participants: ReadonlySet<HeaderParticipant>; headerOwners: ReadonlySet<object>;
  saved: OutputHeader; next: OutputHeader; savedGuard: { require(): void }; nextGuard: { require(): void };
  requireSavedReview(): void; phase: "preparing" | "assigning" | "rebind" | "finishing";
}

/** This exact callback-free transition is issued only after its real header
 * copy was admitted. It is not a generic source-reset/rebaseline permission. */
export class ChatOutputHeaderTransition {
  constructor(key: object, private readonly core: MainChatResultCustody, private readonly lease: HostReceiveRamLease) {
    if (key !== issuance || !mainCustodians.has(core) || !(lease instanceof HostReceiveRamLease))
      throw new Error("Reply header transition has no actual admitted Core issuer.");
    headerTransitions.add(this); Object.freeze(this);
  }
  require(core: MainChatResultCustody, participant: HeaderParticipant): HeaderTransitionState["phase"] {
    if (!headerTransitions.has(this) || this.core !== core) throw new Error("Reply header transition has another actual Core.");
    this.lease.requireHeld(); return core.requireHeaderTransition(this, participant);
  }
  hasHeaderOwner(core: MainChatResultCustody, participant: HeaderParticipant, owner: object): boolean {
    this.require(core, participant); return core.headerTransitionOwnsHeader(this, participant, owner);
  }
}

/** Original-result integrity for an actual desktop admission, not a fabricated
 * non-desktop participant. Invalid signatures remain owned across retries. */
class DesktopAdmissionIntegrity {
  #active = true; #invalid = false; #attempts = 0;
  #leases = new Set<HostReceiveRamLease>();
  #guard: ReadIntegrityGuard;
  #ticket?: { scope: ChatOutputHeaderTransition; original: ReadIntegrityGuard; invariant: ReadIntegrityGuard;
    next?: ReadIntegrityGuard; originalClosed: boolean; invariantClosed: boolean };
  constructor(key: object, readonly core: MainChatResultCustody, readonly result: ChatResult, readonly pid: number,
    private readonly source: ChatOutputReceiveSource) {
    if (key !== issuance || !mainCustodians.has(core) || !(source instanceof ChatOutputReceiveSource))
      throw new Error("Desktop integrity requires its actual Core/result issuer.");
    desktopIntegrityRecords.add(this);
    this.#guard = this.#capture(); Object.freeze(this);
  }
  #owner(): void {
    if (!desktopIntegrityRecords.has(this) || !this.#active) throw new Error("Desktop integrity has no active original admission owner.");
    this.core.requireIntegrityResult(this.result);
  }
  #capture(scope?: ChatOutputHeaderTransition, invariant = false): ReadIntegrityGuard {
    this.#owner();
    if (scope) scope.require(this.core, this);
    const window = this.source.borrowIntegrityWindow();
    try {
      const headers = invariant && scope ? Object.freeze({ has: (owner: object) => scope.hasHeaderOwner(this.core, this, owner) }) : undefined;
      const guard = captureBoundedChatOutputProjection(this.result, window.workspaceBytes, () => {
        this.#owner(); window.require(this.source);
      }, headers);
      return Object.freeze({ require: () => guard.require(), close: () => window.close() });
    } catch (error) { window.close(); throw error; }
  }
  requireHeaderBaseline(core: MainChatResultCustody): void {
    if (core !== this.core) throw new Error("Desktop integrity has another header owner.");
    this.validate();
  }
  validate(): void {
    this.#owner();
    if (this.#ticket) throw new Error("Desktop copy awaits its exact retained header transition.");
    try { this.#guard.require(); this.#invalid = false; }
    catch (error) { this.#invalid = true; throw error; }
  }
  beginAttempt(key: object): void {
    if (key !== issuance) throw new Error("Desktop admission has another attempt issuer.");
    this.validate(); this.#attempts++;
  }
  endAttempt(key: object): void {
    if (key !== issuance || !this.#attempts) throw new Error("Desktop admission cannot retire another attempt.");
    this.#attempts--;
  }
  addLease(key: object, lease: HostReceiveRamLease): void {
    if (key !== issuance || !this.#attempts || !(lease instanceof HostReceiveRamLease)) throw new Error("Desktop integrity cannot bind an unissued copy lease.");
    this.#leases.add(lease);
  }
  removeLease(key: object, lease: HostReceiveRamLease): void {
    if (key !== issuance) throw new Error("Desktop integrity cannot retire another copy association.");
    this.#leases.delete(lease);
  }
  closeIfUnused(key: object): boolean {
    if (key !== issuance) throw new Error("Desktop integrity cleanup has another issuer.");
    if (this.#attempts || this.#leases.size || this.#ticket) return false;
    try { this.validate(); } catch { return false; } // Original invalid signature stays pinned, never reset.
    if (this.#invalid) return false;
    this.#guard.close(); this.#active = false; return true;
  }
  prepareHeaderTransition(scope: ChatOutputHeaderTransition): void {
    const phase = scope.require(this.core, this);
    if (this.#ticket) {
      if (this.#ticket.scope !== scope) throw new Error("Desktop integrity retains another header transition.");
      if (this.#ticket.invariantClosed) this.#ticket.next!.require(); else this.#ticket.invariant.require();
      return;
    }
    if (phase !== "preparing") throw new Error("Desktop integrity cannot rebaseline an unowned header assignment.");
    this.validate();
    this.#ticket = { scope, original: this.#guard, invariant: this.#capture(scope, true), originalClosed: false, invariantClosed: false };
  }
  rebindHeaderTransition(scope: ChatOutputHeaderTransition): void {
    if (scope.require(this.core, this) !== "rebind") throw new Error("Desktop integrity is outside its exact header rebind.");
    const ticket = this.#ticket;
    if (!ticket || ticket.scope !== scope) throw new Error("Desktop integrity has no exact retained header ticket.");
    if (!ticket.invariantClosed) ticket.invariant.require();
    ticket.next ??= this.#capture(scope); ticket.next.require(); this.#guard = ticket.next;
    if (!ticket.originalClosed) { ticket.original.close(); ticket.originalClosed = true; }
  }
  finishHeaderTransition(scope: ChatOutputHeaderTransition): void {
    if (scope.require(this.core, this) !== "finishing") throw new Error("Desktop integrity is outside its exact header finish.");
    const ticket = this.#ticket;
    if (!ticket || ticket.scope !== scope || !ticket.next || !ticket.originalClosed) throw new Error("Desktop integrity has not rebound its exact header.");
    ticket.next.require();
    if (!ticket.invariantClosed) { ticket.invariant.close(); ticket.invariantClosed = true; }
  }
  releaseHeaderTransition(scope: ChatOutputHeaderTransition): void {
    if (scope.require(this.core, this) !== "finishing") throw new Error("Desktop integrity cannot release another header phase.");
    const ticket = this.#ticket;
    if (!ticket || ticket.scope !== scope || !ticket.invariantClosed || !ticket.originalClosed || this.#guard !== ticket.next)
      throw new Error("Desktop integrity retains an unfinished header ticket.");
    this.#ticket = undefined; this.#invalid = false;
  }
}

function requireWritableOutputHeader(brain: BrainDocument, brainId: string): void {
  if (brain.id !== brainId || ![Object.prototype, null].includes(Object.getPrototypeOf(brain)))
    throw new Error("Reviewed reply header cannot replace a foreign or non-data brain.");
  for (const field of ["config", "name", "updatedAt"]) {
    const descriptor = Object.getOwnPropertyDescriptor(brain, field);
    if (descriptor ? !("value" in descriptor) || !descriptor.writable : !Object.isExtensible(brain))
      throw new Error("Reviewed reply header is not an actual writable data header.");
  }
}
const outputHeader = (brain: OutputHeader): OutputHeader => ({ config: brain.config, name: brain.name, updatedAt: brain.updatedAt });

/** Real Main body+intents/receive lifetime. No serialized target can issue it. */
export class MainChatResultCustody {
  #result: ChatResult;
  #known = new WeakSet<object>();
  #knownRefs = new Set<WeakRef<ChatResult>>();
  #headerTransition?: HeaderTransitionState;
  #desktopIntegrity = new Set<DesktopAdmissionIntegrity>();
  #desktopIntegrityByResult = new WeakMap<ChatResult, Map<number, DesktopAdmissionIntegrity>>();
  #desktopIntegrityLeases = new Map<HostReceiveRamLease, DesktopAdmissionIntegrity>();
  #desktopSinks = new Set<ChatOutputDesktopSink>();
  #desktopPublications = new Set<ChatOutputDesktopPublication>();
  #nonDesktopParticipants = new Set<NonDesktopChatOutputParticipant>();
  #closedNonDesktopParticipants = new WeakSet<NonDesktopChatOutputParticipant>();
  #mainCopies = new WeakMap<HostReceiveRamLease, NonDesktopChatOutputParticipant>();
  #retiredDesktopSinks = new WeakSet<ChatOutputDesktopSink>();
  #closedDesktopPublications = new WeakSet<ChatOutputDesktopPublication>();
  #copies = new Set<HostReceiveRamLease>();
  #retiredCopies = new WeakSet<HostReceiveRamLease>();
  #unusedCopies = new Set<HostReceiveRamLease>();
  #agentParentOutputs = new Map<AgentParentOutputScope, {
    readonly result: ChatResult;
    readonly binding: ReturnType<AgentParentOutputScope["adoption"]>;
    adopted: boolean;
  }>();
  #pendingAgentParentOutputs = new Map<AgentParentOutputScope, ChatResult>();
  #reviewLifetimes = new Set<ChatOutputReviewHold>();
  #agentParentOutputReceipts = new WeakMap<AgentParentOutputScope, {
    readonly result: WeakRef<ChatResult>;
    retired: boolean;
  }>();
  #agentParentLeaseOwners = new WeakMap<HostReceiveRamLease, AgentParentOutputScope>();
  #agentParentOutputRetiring?: AgentParentOutputScope;
  #workerReceipted = false;
  #receiveRetired = false;
  #storageClosed = false;
  #productionClosed = false;
  #terminalDesktopClosed = false;
  #ending = false;
  #ended = false;
  #workerPid: number;
  #replyIdentity: Readonly<{ messageId: string; content: string; traceId: string }>;
  #finish?: Promise<void>;
  #permit?: ChatOutputConfigurationApplyPermit;
  #desktopProcesses = new WeakMap<HostReceiveRamLease, { pid: number; birth: string }>();
  constructor(key: object, private readonly input: MainCustodyInput) {
    if (key !== issuance || !(input.source instanceof ChatOutputReceiveSource) || !(input.storage instanceof HostResultStorageLease) ||
        !(input.expectation instanceof ChatOutputReceiveExpectation) || !(input.engine instanceof EngineSupervisor) || !(input.registry instanceof SharedResourceRegistry))
      throw new Error("Main chat result requires its actual received/durable/root resource custodians.");
    input.source.requireResult(input.rawWorkerResult); input.storage.requirePublished(input.source);
    input.expectation.requireCompletedDelivery(input.source.target);
    input.source.requireReplyProjection(input.result.brainMessage.id, input.result.brainMessage.content, input.result.trace.id);
    if (input.result.brain.id !== input.source.target.brainId) throw new Error("Main chat projection changed its actual brain owner.");
    const pid = input.engine.pidForBrain(input.source.target.brainId);
    if (!Number.isSafeInteger(pid) || pid === process.pid) throw new Error("Main chat result lost its actual loaded Worker.");
    this.#workerPid = pid!; this.#result = input.result;
    this.#replyIdentity = Object.freeze({ messageId: input.result.brainMessage.id, content: input.result.brainMessage.content, traceId: input.result.trace.id });
    this.#known.add(input.result); this.#knownRefs.add(new WeakRef(input.result)); mainCustodians.add(this); mainResults.set(input.result, this);
  }
  delivery(): Readonly<ChatOutputDelivery> { this.require(); return this.input.source.target; }
  requireMainOnlyBudgetRecovery(expectation: ChatOutputReceiveExpectation): void {
    if (!mainCustodians.has(this) || this.#ended || this.input.expectation !== expectation || !this.#workerReceipted)
      throw new Error("Main-only reply RAM recovery awaits this exact custodian's actual Worker host receipt.");
  }
  requireBudgetResult(result: ChatResult, expectation: ChatOutputReceiveExpectation): void {
    if (!this.#ending) { this.requireIntegrityResult(result); if (this.input.expectation !== expectation) throw new Error("Reply RAM recovery has another actual source."); return; }
    this.requireMainOnlyBudgetRecovery(expectation);
    if (!this.#known.has(result) || mainResults.get(result) !== this || result.brainMessage.id !== this.#replyIdentity.messageId ||
        result.brainMessage.content !== this.#replyIdentity.content || result.trace.id !== this.#replyIdentity.traceId)
      throw new Error("Reply RAM cleanup cannot bind a copied or changed original result.");
  }
  outputBudgetNeedsWorker(expectation: ChatOutputReceiveExpectation): boolean {
    if (!mainCustodians.has(this) || this.#ended || this.input.expectation !== expectation)
      throw new Error("Reply RAM stage has no actual original custodian.");
    return !this.#workerReceipted;
  }
  /** Pin BEFORE the review's first asynchronous preparation. Each nested
   * accepted review has its own actual hold, not a shared boolean/reforged ID. */
  holdReviewedOutput(expectation: ChatOutputReceiveExpectation): ChatOutputReviewHold {
    if (!mainCustodians.has(this) || this.#ended || this.input.expectation !== expectation || !expectations.has(expectation))
      throw new Error("Reply review requires this actual Core's current issued expectation.");
    this.requireBudgetResult(this.#result, expectation);
    const kind = this.#ending ? "ending-cleanup" : "live-review";
    const hold = new ChatOutputReviewHold(issuance, this, expectation, this.#result, kind);
    if (kind === "live-review") this.#reviewLifetimes.add(hold);
    return hold;
  }
  /** Only this completed Core's exact already-ending review receipt may drain
   * after Service retired its live owner. No source, copy or epoch is reopened. */
  requireEndedReviewCleanup(hold: ChatOutputReviewHold, expectation: ChatOutputReceiveExpectation): void {
    const held = reviewHoldRecords.get(hold);
    if (!mainCustodians.has(this) || !this.#ended || !(hold instanceof ChatOutputReviewHold) || !held ||
        held.kind !== "ending-cleanup" || held.originalCore.deref() !== this || this.input.expectation !== expectation ||
        held.expectation.deref() !== expectation || held.originalResult.deref() !== this.#result)
      throw new Error("Reply cleanup has no actual ended review cleanup receipt.");
  }
  /** Exact same-hold ACK retry only: no source/lease/epoch read after resource
   * retirement. Live release awaits real finish; ending cleanup acknowledges
   * only its review receipt and never self-awaits the original writer waiter. */
  async releaseReviewedOutput(hold: ChatOutputReviewHold): Promise<void> {
    const held = reviewHoldRecords.get(hold);
    if (!(hold instanceof ChatOutputReviewHold) || !held || !mainCustodians.has(this) ||
        held.originalCore.deref() !== this || held.expectation.deref() !== this.input.expectation)
      throw new Error("Reply review release has another actual private hold/Core owner.");
    if (held.settled) return;
    if (held.attempt) return held.attempt;
    const attempt = (async () => {
      if (held.kind === "live-review") {
        if (!held.releasing && !this.#reviewLifetimes.has(hold))
          throw new Error("Reply review retains an unknown original live registration.");
        // Retain this fixed release intent before a deletion/finish ACK can
        // fail. Other actual holds still prevent every final-copy boundary.
        held.releasing = true; this.#reviewLifetimes.delete(hold);
        if (!this.#ended) await this.maybeFinish();
      } else {
        // Already-ending cleanup is NOT retroactive producer custody and is
        // NOT a promise that Core has finished. Its original caller owns that
        // separate existing completion, possibly queued on this brain writer.
        held.releasing = true;
      }
      held.settled = true; held.core = undefined;
    })();
    held.attempt = attempt;
    try { await attempt; }
    finally { if (held.attempt === attempt) held.attempt = undefined; }
  }
  private require(): void {
    if (!mainCustodians.has(this) || this.#ended || this.#ending) throw new Error("Main chat result has no open issued copy custody.");
    this.input.source.require();
    if (this.#headerTransition) throw new Error("Reply publication awaits its exact admitted header transition.");
  }
  requireResult(result: ChatResult): void {
    this.require();
    this.requireIntegrityResult(result);
  }
  /** Read-only known-result proof. This grants no copy/publication permission
   * while an exact header transition remains retained. */
  requireIntegrityResult(result: ChatResult): void {
    if (!mainCustodians.has(this) || this.#ended || this.#ending) throw new Error("Main chat integrity has no open issued source.");
    this.input.source.require();
    if (!this.#known.has(result) || mainResults.get(result) !== this) throw new Error("Main chat copy cannot bind a copied or different result object.");
    this.input.source.requireReplyProjection(result.brainMessage.id, result.brainMessage.content, result.trace.id);
  }
  private async reserveCopy(result: ChatResult, forecast: number, requireCurrent: () => void,
    measure = this.input.memoryReading, desktopIntegrity?: DesktopAdmissionIntegrity): Promise<HostReceiveRamLease> {
    this.requireResult(result);
    const current = () => {
      this.requireResult(result); requireCurrent();
      if (this.input.engine.pidForBrain(this.input.source.target.brainId) !== this.#workerPid)
        throw new Error("Main chat copy lost its actual original loaded Worker owner.");
    };
    current();
    const lease = await this.input.registry.reserveHostReceive(this.input.source.target.brainId, this.#workerPid, 0, forecast, measure, current);
    this.#copies.add(lease);
    if (desktopIntegrity) {
      desktopIntegrity.addLease(issuance, lease); this.#desktopIntegrityLeases.set(lease, desktopIntegrity);
    }
    try { current(); return lease; }
    catch (error) {
      this.#unusedCopies.add(lease);
      try { await this.retryUnusedCopies(); } catch { /* Exact unused allocation stays owned for a finite retry. */ }
      throw error;
    }
  }
  private async retryUnusedCopies(): Promise<void> {
    for (const lease of this.#unusedCopies) {
      await lease.endAllocationPhase();
      this.#unusedCopies.delete(lease); this.#copies.delete(lease); this.#desktopProcesses.delete(lease);
      const integrity = this.#desktopIntegrityLeases.get(lease);
      if (integrity) {
        integrity.removeLease(issuance, lease); this.#desktopIntegrityLeases.delete(lease); this.releaseDesktopIntegrityIfUnused(integrity);
      }
    }
  }
  /** A sink has not escaped its issuer: no rich payload/receipt was published.
   * Only the exact issued desktop allocation with no attached sink may retire. */
  async retireUnusedDesktopCopy(lease: HostReceiveRamLease): Promise<void> {
    if (!mainCustodians.has(this) || !this.#copies.has(lease) || !this.#desktopProcesses.has(lease) ||
        [...this.#desktopSinks].some(sink => sink.holdsAllocation(lease, this)))
      throw new Error("Desktop cleanup cannot retire another or already-published copy.");
    this.#unusedCopies.add(lease); await this.retryUnusedCopies();
  }
  async admitDesktopCopy(result: ChatResult, actualSenderPid: number, requireCurrent: () => void): Promise<HostReceiveRamLease> {
    this.requireResult(result);
    if (this.#productionClosed || !Number.isSafeInteger(actualSenderPid) || actualSenderPid < 1 || actualSenderPid === process.pid)
      throw new Error("Desktop copy requires its actual open publication and renderer process.");
    let byPid = this.#desktopIntegrityByResult.get(result);
    if (!byPid) { byPid = new Map(); this.#desktopIntegrityByResult.set(result, byPid); }
    let integrity = byPid.get(actualSenderPid);
    if (!integrity) {
      integrity = new DesktopAdmissionIntegrity(issuance, this, result, actualSenderPid, this.input.source);
      byPid.set(actualSenderPid, integrity); this.#desktopIntegrity.add(integrity);
    }
    // Original signature BEFORE even the unused-copy cleanup callback. A
    // rejected source is deliberately NOT freshly baselined on a retry.
    integrity.beginAttempt(issuance);
    let lease: HostReceiveRamLease | undefined;
    try {
    await this.retryUnusedCopies(); integrity.validate();
    // Graph values are already owned by this real projection/receive frame;
    // the new IPC/renderer copies receive their own allocation forecast.
    const forecast = chatResultCopyForecast(result);
    let birth: string | undefined;
    const current = () => {
      requireCurrent(); integrity!.validate();
      if (chatResultCopyForecast(result) > forecast) throw new Error("Desktop chat result grew during its actual copy admission.");
    };
    lease = await this.reserveCopy(result, forecast, current, async () => {
      const reading = await this.input.memoryReading();
      const actual = requireIssuedGlobalResidency(reading.residency).familyBirths[String(actualSenderPid)];
      if (!actual || birth !== undefined && actual !== birth) throw new Error("Desktop chat copy requires its actual observed renderer process birth.");
      birth = actual; return reading;
    }, integrity);
    if (!birth) throw new Error("Desktop chat copy has no actual renderer birth observation.");
    this.#desktopProcesses.set(lease, { pid: actualSenderPid, birth });
    // The real sink keeps this issued token through adoption/discard and a
    // newer global Main-inclusive RSS sample. No `delivered` flag ends it.
    return lease;
    } catch (error) {
      if (lease) {
        this.#unusedCopies.add(lease);
        try { await this.retryUnusedCopies(); } catch { /* Exact unused allocation remains owned. */ }
      }
      throw error;
    } finally {
      integrity.endAttempt(issuance); this.releaseDesktopIntegrityIfUnused(integrity);
    }
  }
  private releaseDesktopIntegrityIfUnused(integrity: DesktopAdmissionIntegrity): void {
    if (!this.#desktopIntegrity.has(integrity) || !integrity.closeIfUnused(issuance)) return;
    this.#desktopIntegrity.delete(integrity);
    const byPid = this.#desktopIntegrityByResult.get(integrity.result);
    if (byPid?.get(integrity.pid) === integrity) byPid.delete(integrity.pid);
  }
  desktopCopyProcessBirth(lease: HostReceiveRamLease, actualSenderPid: number): string {
    this.require(); lease.requireHeld();
    const actual = this.#desktopProcesses.get(lease);
    if (!actual || actual.pid !== actualSenderPid || !this.#copies.has(lease)) throw new Error("Desktop chat copy has another actual allocation/process source.");
    return actual.birth;
  }
  async replaceResultBrain(result: ChatResult, brain: BrainDocument): Promise<ChatResult> {
    this.requireResult(result);
    if (this.#productionClosed || brain.id !== this.input.source.target.brainId) throw new Error("Chat result replacement changed its actual open brain owner.");
    // This is only the actual shallow record/reference copy. The later full
    // graph IPC clone has a separate result-sized reservation above.
    await this.reserveCopy(result, 65536, () => { if (brain.id !== result.brain.id) throw new Error("Chat result brain replacement drifted during admission."); });
    const next = { ...result, brain };
    this.#known.add(next); this.#knownRefs.add(new WeakRef(next)); mainResults.set(next, this); this.#result = next;
    return next;
  }
  /** Final host action/turn metadata gets a new admitted Main record, under
   * this SAME source custodian. Already-published reply records stay intact. */
  async replaceResultPresentation(result: ChatResult, presentation: Pick<ChatResult, "actionEvents" | "turnMetadata">): Promise<ChatResult> {
    this.requireResult(result);
    if (this.#productionClosed) throw new Error("Chat result presentation has no open original producer.");
    const additions = { ...(presentation.actionEvents?.length ? { actionEvents: presentation.actionEvents } : {}),
      ...(presentation.turnMetadata !== undefined ? { turnMetadata: presentation.turnMetadata } : {}) };
    if (!Object.keys(additions).length) return result;
    // A new alias cannot bless a graph that an earlier actual copy rejected.
    for (const participant of this.headerParticipants()) participant.requireHeaderBaseline(this);
    const window = this.input.source.borrowIntegrityWindow();
    try {
      const current = (): void => {
        this.requireResult(result); window.require(this.input.source);
        if (this.#productionClosed) throw new Error("Chat result presentation producer closed during admission.");
      };
      const original = captureBoundedChatOutputProjection(result, window.workspaceBytes, current);
      const metadata = captureBoundedChatOutputProjection(additions, window.workspaceBytes, current);
      const unchanged = (): void => { current(); original.require(); metadata.require(); };
      // Final host metadata needs its own snapshot: an Ask action can change
      // later without changing this already-admitted reply. No neural body or
      // original result is cloned; renderer/network copies remain separate.
      await this.reserveCopy(result, Math.max(65536, chatResultCopyForecast(additions)), unchanged);
      unchanged();
      const copied = structuredClone(additions);
      unchanged();
      const next = { ...result, ...copied };
      this.#known.add(next); this.#knownRefs.add(new WeakRef(next)); mainResults.set(next, this); this.#result = next;
      return next;
    } finally { window.close(); }
  }
  /** A reviewed configuration changes only future presentation headers. The
   * original result identity/body/actions and already-sent IPC copies stay as
   * they were; only this newly admitted in-process header copy is assigned. */
  async refreshKnownResultConfiguration(result: ChatResult, expectation: ChatOutputReceiveExpectation,
    saved: Pick<BrainDocument, "id" | "config" | "name" | "updatedAt">, requireSavedReview: () => void): Promise<void> {
    if (!mainCustodians.has(this) || this.input.expectation !== expectation || !this.#known.has(result) || mainResults.get(result) !== this)
      throw new Error("Reply header refresh has another actual original custodian.");
    if (this.#headerTransition) {
      const held = this.#headerTransition;
      if (held.result !== result || held.expectation !== expectation || saved.id !== this.input.source.target.brainId)
        throw new Error("Reply header transition retains a different original source.");
      requireSavedReview();
      try { this.finishHeaderTransition(held); }
      finally { if (this.#headerTransition !== held) held.window.close(); }
      return;
    }
    // Cleanup is not a new producer. In particular, do not reopen the source
    // after its read workspace has begun retiring.
    if (this.#ending || this.#ended || this.#productionClosed) return;
    this.requireResult(result); requireSavedReview();
    // Never capture a new header invariant from a graph already rejected by
    // an existing desktop/internal owner. Restoration must match ORIGINAL
    // evidence before a reviewed header can be admitted/rebound.
    for (const participant of this.headerParticipants()) participant.requireHeaderBaseline(this);
    if (saved.id !== this.input.source.target.brainId) throw new Error("Reviewed reply header has another brain owner.");
    const window = this.input.source.borrowIntegrityWindow();
    try {
    const current = () => { this.requireIntegrityResult(result); requireSavedReview(); window.require(this.input.source); };
    // This bounded list contains borrowed references/digests only during the
    // read scan. Persistent alias registration uses WeakRefs, not rich docs.
    const aliases: HeaderAlias[] = [], headerOwners = new Set<object>();
    const aliasLimit = Math.floor((window.workspaceBytes - 262144) / 4096);
    const savedHeader = outputHeader(saved), guardBytes = Math.max(133120, window.workspaceBytes - 262144);
    const savedGuard = captureBoundedChatOutputProjection(savedHeader, guardBytes, current);
    for (const reference of this.#knownRefs) {
      const alias = reference.deref();
      if (!alias) { this.#knownRefs.delete(reference); continue; }
      if (aliases.length >= aliasLimit) throw new Error("Reply header aliases exceed the held bounded integrity workspace.");
      this.requireResult(alias); requireWritableOutputHeader(alias.brain, saved.id); headerOwners.add(alias.brain);
      const value = outputHeader(alias.brain);
      aliases.push({ result: alias, brain: alias.brain, old: value, header: captureBoundedChatOutputProjection(value, guardBytes, current),
        full: captureBoundedChatOutputProjection(alias, guardBytes, current), invariant: { require() { throw new Error("Header invariant has not been captured."); } } });
    }
    for (const alias of aliases) alias.invariant = captureBoundedChatOutputProjection(alias.result, guardBytes, current, headerOwners);
    const requireAliases = () => {
      current(); savedGuard.require();
      let index = 0;
      for (const reference of this.#knownRefs) {
        const alias = reference.deref(); if (!alias) continue;
        const old = aliases[index++];
        if (!old || old.result !== alias || alias.brain !== old.brain || alias.brain.config !== old.old.config || alias.brain.name !== old.old.name || alias.brain.updatedAt !== old.old.updatedAt)
          throw new Error("Actual reply header aliases changed during reviewed copy admission.");
        this.requireResult(alias); requireWritableOutputHeader(alias.brain, saved.id); old.header.require(); old.full.require();
      }
      if (index !== aliases.length) throw new Error("Actual reply header aliases changed during reviewed copy admission.");
    };
    requireAliases();
    if (aliases.every(alias => alias.header.signature === savedGuard.signature)) return;
    const forecast = chatResultCopyForecast(savedHeader);
    const lease = await this.reserveCopy(result, forecast, requireAliases);
    requireAliases();
    const next = { ...savedHeader, config: structuredClone(savedHeader.config) };
    requireAliases();
    if (this.#nonDesktopParticipants.size + this.#desktopIntegrity.size > aliasLimit)
      throw new Error("Reply participants exceed the actual bounded header-transition workspace.");
    const scope = new ChatOutputHeaderTransition(issuance, this, lease);
    const state: HeaderTransitionState = { scope, window, lease, result, expectation, aliases, headerOwners,
      participants: new Set(this.headerParticipants()), saved: savedHeader, next, savedGuard,
      nextGuard: captureBoundedChatOutputProjection(next, guardBytes, current), requireSavedReview, phase: "preparing" };
    this.#headerTransition = state;
    this.finishHeaderTransition(state);
    } finally { if (this.#headerTransition?.window !== window) window.close(); }
  }
  private *headerParticipants(): Generator<HeaderParticipant> { yield* this.#nonDesktopParticipants; yield* this.#desktopIntegrity; }
  requireHeaderTransition(scope: ChatOutputHeaderTransition, participant: HeaderParticipant): HeaderTransitionState["phase"] {
    const held = this.#headerTransition;
    if (!held || held.scope !== scope || !headerTransitions.has(scope) || !held.participants.has(participant) ||
        !(participant instanceof NonDesktopChatOutputParticipant ? this.#nonDesktopParticipants.has(participant) :
          desktopIntegrityRecords.has(participant) && this.#desktopIntegrity.has(participant)) || !this.#copies.has(held.lease))
      throw new Error("Reply header transition cannot bind another actual participant/copy lease.");
    this.requireIntegrityResult(participant.result); held.window.require(this.input.source); return held.phase;
  }
  headerTransitionOwnsHeader(scope: ChatOutputHeaderTransition, participant: HeaderParticipant, owner: object): boolean {
    this.requireHeaderTransition(scope, participant); return this.#headerTransition!.headerOwners.has(owner);
  }
  private finishHeaderTransition(held: HeaderTransitionState): void {
    if (this.#headerTransition !== held) throw new Error("Reply header transition lost its exact retained owner.");
    this.requireIntegrityResult(held.result); held.requireSavedReview(); held.window.require(this.input.source); held.lease.requireHeld();
    held.savedGuard.require(); held.nextGuard.require();
    if (this.#nonDesktopParticipants.size + this.#desktopIntegrity.size !== held.participants.size ||
        [...this.headerParticipants()].some(participant => !held.participants.has(participant)))
      throw new Error("Reply header transition changed its actual registered participants.");
    let index = 0;
    for (const reference of this.#knownRefs) {
      const actual = reference.deref(); if (!actual) continue;
      const alias = held.aliases[index++];
      if (!alias || alias.result !== actual || actual.brain !== alias.brain)
        throw new Error("Reply header transition changed its actual known aliases.");
      requireWritableOutputHeader(actual.brain, this.input.source.target.brainId); alias.invariant.require(); alias.header.require();
      for (const key of ["config", "name", "updatedAt"] as const) {
        if (actual.brain[key] !== alias.old[key] && actual.brain[key] !== held.next[key])
          throw new Error("Reply header transition found an unauthorized old/new header value.");
      }
      if (held.phase === "preparing") alias.full.require();
    }
    if (index !== held.aliases.length) throw new Error("Reply header transition changed its actual known aliases.");
    for (const participant of held.participants) participant.prepareHeaderTransition(held.scope);
    // No await or resource callback from here through assignment/rebind.
    held.phase = "assigning";
    for (const alias of held.aliases) {
      alias.brain.config = held.next.config; alias.brain.name = held.next.name; alias.brain.updatedAt = held.next.updatedAt;
    }
    held.phase = "rebind";
    for (const participant of held.participants) participant.rebindHeaderTransition(held.scope);
    held.phase = "finishing";
    for (const participant of held.participants) participant.finishHeaderTransition(held.scope);
    for (const participant of held.participants) participant.releaseHeaderTransition(held.scope);
    this.#headerTransition = undefined;
  }
  attachDesktopSink(sink: ChatOutputDesktopSink): void {
    this.require();
    if (!(sink instanceof ChatOutputDesktopSink) || this.#productionClosed || this.#terminalDesktopClosed) throw new Error("Chat copy has no actual current desktop sink.");
    sink.requireResult(this.#result, this);
    let bound = false;
    for (const [lease, integrity] of this.#desktopIntegrityLeases) if (sink.holdsAllocation(lease, this)) {
      integrity.validate(); bound = true; break;
    }
    if (!bound) throw new Error("Desktop sink has no exact retained original admission integrity owner.");
    this.#desktopSinks.add(sink);
  }
  attachDesktopPublication(publication: ChatOutputDesktopPublication): void {
    this.require();
    if (!(publication instanceof ChatOutputDesktopPublication) || this.#productionClosed || this.#terminalDesktopClosed) throw new Error("Chat copy has no actual open desktop publication.");
    publication.requireResult(this.#result, this); this.#desktopPublications.add(publication);
  }
  async closeDesktopPublication(publication: ChatOutputDesktopPublication): Promise<void> {
    if (!(publication instanceof ChatOutputDesktopPublication)) throw new Error("Chat result cannot close another publication.");
    publication.requireClosed(this);
    if (this.#closedDesktopPublications.has(publication)) {
      if (this.#ended) return;
      await this.maybeFinish(); return;
    }
    this.require();
    if (!this.#desktopPublications.has(publication))
      throw new Error("Chat result cannot close another publication.");
    this.#desktopPublications.delete(publication); this.#closedDesktopPublications.add(publication);
    if (publication.isTerminal(this)) this.#terminalDesktopClosed = true;
    // Adopting an early saved-reply event must not close the still-open
    // terminal result producer while action learning is finishing.
    if (this.#terminalDesktopClosed && !this.#desktopPublications.size) this.#productionClosed = true;
    await this.maybeFinish();
  }
  async desktopSinkRetired(sink: ChatOutputDesktopSink): Promise<void> {
    if (!(sink instanceof ChatOutputDesktopSink)) throw new Error("Chat result cannot retire another desktop sink.");
    sink.requireRetired(this);
    if (this.#retiredDesktopSinks.has(sink)) {
      if (this.#ended) return;
      await this.maybeFinish(); return;
    }
    this.require();
    if (!this.#desktopSinks.has(sink)) throw new Error("Chat result cannot retire another desktop sink.");
    this.#desktopSinks.delete(sink); this.#retiredDesktopSinks.add(sink);
    for (const [lease, integrity] of this.#desktopIntegrityLeases) if (sink.holdsAllocation(lease, this)) {
      integrity.removeLease(issuance, lease); this.#desktopIntegrityLeases.delete(lease); this.releaseDesktopIntegrityIfUnused(integrity);
    }
    await this.maybeFinish();
  }
  async acknowledgeWorker(): Promise<void> {
    this.require(); this.input.storage.requirePublished(this.input.source);
    if (!this.#workerReceipted) {
      const retained = this.input.retainedMiniResumeOwner, primary = this.input.miniPrimaryKvResumeReceipt;
      await this.input.engine.acknowledgeChatOutputDelivery(this.input.source.target, this.input.source.brainDirectory, new AbortController().signal,
        ...(retained ? [{ owner: retained, reply: this.input.source }] as const : primary ? [primary] as const : [] as const));
      this.#workerReceipted = true;
    }
    await this.maybeFinish();
  }
  attachNonDesktopParticipant(participant: NonDesktopChatOutputParticipant): void {
    this.require();
    if (!(participant instanceof NonDesktopChatOutputParticipant) || this.#productionClosed)
      throw new Error("Non-desktop output cannot attach to a closed or foreign producer.");
    participant.require(this); this.#nonDesktopParticipants.add(participant);
  }
  /** Integrity before FIRST new-copy admission, borrowing only the actual
   * still-held original read workspace. No copy or renderer grant is issued. */
  borrowIntegrityGuard(participant: NonDesktopChatOutputParticipant, value: unknown,
    transition?: ChatOutputHeaderTransition, nonHeaderInvariant = false): { require(): void; close(): void } {
    if (transition) transition.require(this, participant); else this.require();
    if (!(participant instanceof NonDesktopChatOutputParticipant) || !this.#nonDesktopParticipants.has(participant))
      throw new Error("Main integrity read has no registered private participant.");
    participant.requireIntegrityValue(this, value, transition);
    if (nonHeaderInvariant && (!transition || this.#headerTransition?.scope !== transition))
      throw new Error("Non-header integrity requires its exact private admitted transition.");
    const window = this.input.source.borrowIntegrityWindow();
    try {
      const guard = captureBoundedChatOutputProjection(value, window.workspaceBytes, () => {
        this.requireIntegrityResult(participant.result); participant.requireReadCustody(this); window.require(this.input.source);
      }, nonHeaderInvariant ? this.#headerTransition!.headerOwners : undefined);
      return Object.freeze({ require: () => guard.require(), close: () => window.close() });
    } catch (error) { window.close(); throw error; }
  }
  async admitMainCopy(participant: NonDesktopChatOutputParticipant): Promise<HostReceiveRamLease> {
    this.require();
    if (!(participant instanceof NonDesktopChatOutputParticipant) || !this.#nonDesktopParticipants.has(participant))
      throw new Error("Main output copy has no registered private participant.");
    const current = () => {
      this.requireResult(participant.result); participant.allocation(this);
      if (this.input.engine.pidForBrain(this.input.source.target.brainId) !== this.#workerPid)
        throw new Error("Main output copy changed its actual loaded Worker.");
    };
    const spec = participant.allocation(this);
    const lease = await this.input.registry.reserveHostReceive(this.input.source.target.brainId, this.#workerPid,
      0, spec.forecastBytes, this.input.memoryReading, current);
    // Issue actual cleanup ownership BEFORE the last fallible source check.
    this.#copies.add(lease); this.#mainCopies.set(lease, participant); participant.admitted(this, lease);
    current(); return lease;
  }
  async retireMainCopy(participant: NonDesktopChatOutputParticipant, lease: HostReceiveRamLease): Promise<void> {
    if (!(participant instanceof NonDesktopChatOutputParticipant) || this.#mainCopies.get(lease) !== participant)
      throw new Error("Main output cleanup cannot retire another participant's allocation.");
    participant.requireRetirement(this, lease);
    await lease.endAllocationPhase(); this.#copies.delete(lease);
  }
  async closeNonDesktopParticipant(participant: NonDesktopChatOutputParticipant): Promise<void> {
    if (!(participant instanceof NonDesktopChatOutputParticipant)) throw new Error("Main output producer has no issued participant.");
    participant.requireRetirement(this);
    if (this.#closedNonDesktopParticipants.has(participant)) { if (!this.#ended) await this.maybeFinish(); return; }
    this.require();
    if (!this.#nonDesktopParticipants.has(participant)) throw new Error("Main output producer cannot close a different participant.");
    this.#nonDesktopParticipants.delete(participant); this.#closedNonDesktopParticipants.add(participant);
    if (participant.terminal) this.#productionClosed = true;
    await this.maybeFinish();
  }
  /** A real tool producer must hold the parent BEFORE its first reservation.
   * Service installs its authentic pending/result binding before invoking this
   * callback-free attachment. No terminal tuple or allocation is fabricated. */
  attachAgentParentOutput(scope: AgentParentOutputScope): void {
    requireAgentParentOutputScope(scope);
    const result = scope.parentResult;
    this.requireResult(result); scope.requireAttachment(this, result);
    const pending = this.#pendingAgentParentOutputs.get(scope);
    if (pending && pending !== result) throw new Error("Agent producer changed its original attached parent result.");
    if (this.#agentParentOutputs.has(scope)) return; // The same producer already transferred its real tokens.
    if (this.#productionClosed && !pending)
      throw new Error("Agent producer cannot first attach after the actual parent production closed.");
    this.#pendingAgentParentOutputs.set(scope, result);
  }
  /** Transfer only already-admitted parent rows from the actual private tool
   * scope. This synchronously retains their existing tokens; it is NOT a new
   * copy, a second reservation, or a JSON receipt's allocation authority. */
  adoptAgentParentOutput(scope: AgentParentOutputScope, result: ChatResult): void {
    requireAgentParentOutputScope(scope);
    const receipt = this.#agentParentOutputReceipts.get(scope);
    if (receipt?.retired) {
      if (receipt.result.deref() !== result || !this.#known.has(result) || mainResults.get(result) !== this)
        throw new Error("Retired parent agent output has another exact result/Core acknowledgement.");
      return; // Fixed same-owner ACK only; all copy APIs remain closed.
    }
    const prior = this.#agentParentOutputs.get(scope);
    if (prior) {
      if (!mainCustodians.has(this) || this.#ended || prior.result !== result)
        throw new Error("Parent agent output changed its retained adoption identity.");
      if (prior.adopted) {
        // Its tokens/source may already be retiring. Only a pending-fence
        // deletion ACK remains; never re-read a retired lease or old epoch.
        this.#pendingAgentParentOutputs.delete(scope); return;
      }
      // Fixed registration/ACK cleanup only. No new source, epoch, copy or
      // carry-forward permission is inferred from this exact retained record.
      for (const lease of prior.binding.leases) {
        const owner = this.#agentParentLeaseOwners.get(lease);
        if (owner && owner !== scope || this.#copies.has(lease) && owner !== scope)
          throw new Error("Parent agent output found another registered token owner.");
        lease.requireHeld();
      }
      for (const lease of prior.binding.leases) {
        this.#agentParentLeaseOwners.set(lease, scope); this.#copies.add(lease);
      }
      scope.markAdopted(this, result); prior.adopted = true; this.#pendingAgentParentOutputs.delete(scope); return;
    }
    this.requireResult(result);
    if (this.#productionClosed && !this.#pendingAgentParentOutputs.has(scope))
      throw new Error("Parent agent output cannot first attach after the actual copy producer closed.");
    scope.requireAdoption(this, result);
    const binding = scope.adoption(this, result);
    if (!Object.isFrozen(binding) || !Object.isFrozen(binding.leases) || binding.registry !== this.input.registry ||
        binding.brainId !== this.input.source.target.brainId || binding.parentTurnId !== this.input.source.target.turnId ||
        binding.parentWorkerPid !== this.#workerPid || this.input.engine.pidForBrain(binding.brainId) !== this.#workerPid ||
        !Number.isSafeInteger(binding.parentRuntimeEpoch) || binding.parentRuntimeEpoch !== this.input.registry.activeRuntimeEpoch(binding.brainId))
      throw new Error("Parent agent output has another actual Core, Worker, registry or admitted RAM epoch.");
    // Scope's pre-admitted metadata envelope owns this bounded bookkeeping.
    // Validate the complete tuple before registering ANY extant token.
    const exact = new Set<HostReceiveRamLease>();
    for (const lease of binding.leases) {
      const owner = this.#agentParentLeaseOwners.get(lease);
      if (!(lease instanceof HostReceiveRamLease) || exact.has(lease) || owner || this.#copies.has(lease))
        throw new Error("Parent agent output cannot duplicate or adopt a foreign copy allocation.");
      lease.requireHeld(); exact.add(lease);
    }
    const held = { result, binding, adopted: false };
    // Prepare the tiny weak retirement identity while this actual scope's
    // metadata/tokens are still admitted, not after final resource retirement.
    this.#agentParentOutputReceipts.set(scope, { result: new WeakRef(result), retired: false });
    this.#agentParentOutputs.set(scope, held);
    for (const lease of binding.leases) {
      this.#agentParentLeaseOwners.set(lease, scope); this.#copies.add(lease);
    }
    // Keep the registration on an uncertain mark ACK. An exact same-scope
    // retry may settle it; no rollback can strand already transferred rows.
    scope.markAdopted(this, result); held.adopted = true; this.#pendingAgentParentOutputs.delete(scope);
  }
  /** Await only this actual adoption's existing completion work. Other live
   * producers are a no-op here, not a fabricated no-future-copy receipt. */
  async completeAgentParentOutputAdoption(scope: AgentParentOutputScope, result: ChatResult): Promise<void> {
    requireAgentParentOutputScope(scope);
    const held = this.#agentParentOutputs.get(scope), receipt = this.#agentParentOutputReceipts.get(scope);
    if (!mainCustodians.has(this) || !receipt || receipt.result.deref() !== result || !this.#known.has(result) ||
        mainResults.get(result) !== this || this.#pendingAgentParentOutputs.has(scope) ||
        (held ? !held.adopted || held.result !== result : !receipt.retired))
      throw new Error("Parent agent completion has no exact fully acknowledged adoption.");
    if (!this.#ended) await this.maybeFinish();
  }
  /** Exact already-registered ownership only; this permits a fixed mark ACK,
   * never another source read, copy, resource grant or epoch transition. */
  requireAgentParentOutputRegistration(scope: AgentParentOutputScope, result: ChatResult): void {
    requireAgentParentOutputScope(scope);
    const held = this.#agentParentOutputs.get(scope);
    if (!mainCustodians.has(this) || this.#ended || !held || held.result !== result || !this.#known.has(result) ||
        mainResults.get(result) !== this || held.binding.leases.some(lease =>
          this.#agentParentLeaseOwners.get(lease) !== scope || !this.#copies.has(lease)))
      throw new Error("Parent agent output has no exact retained Core/token registration.");
  }
  /** Called by the actual branded scope, solely in Core's lexical final
   * cleanup slot. A caller-held reference or portable receipt cannot end it. */
  requireAgentParentOutputRetirement(scope: AgentParentOutputScope): void {
    requireAgentParentOutputScope(scope);
    const held = this.#agentParentOutputs.get(scope);
    if (!mainCustodians.has(this) || this.#ended || !this.#ending || this.#agentParentOutputRetiring !== scope || !held || !held.adopted ||
        !this.#workerReceipted || !this.#productionClosed || this.#desktopSinks.size || this.#desktopPublications.size ||
        this.#nonDesktopParticipants.size || this.#pendingAgentParentOutputs.size || this.#reviewLifetimes.size ||
        !this.#storageClosed || !this.#receiveRetired ||
        held.binding.leases.some(lease => !this.#retiredCopies.has(lease)))
      throw new Error("Parent agent output retirement awaits its actual no-future-copy Core boundary.");
  }
  /** Exact cleanup/configuration retry after the real production ended. */
  async retryCompletion(): Promise<void> {
    if (!mainCustodians.has(this) || !this.#workerReceipted || !this.#productionClosed || this.#desktopSinks.size || this.#desktopPublications.size ||
        this.#nonDesktopParticipants.size || this.#pendingAgentParentOutputs.size || this.#reviewLifetimes.size)
      throw new Error("Chat completion retry has no actual ended copy/receipt boundary.");
    if (this.#ended) return;
    await this.maybeFinish();
  }
  requireSavedOriginRetirement(expectation: ChatOutputReceiveExpectation): void {
    if (!mainCustodians.has(this) || this.input.expectation !== expectation || !this.#ending || !this.#workerReceipted ||
        !this.#productionClosed || this.#desktopSinks.size || this.#desktopPublications.size || this.#nonDesktopParticipants.size ||
        this.#pendingAgentParentOutputs.size || this.#agentParentOutputs.size || this.#reviewLifetimes.size ||
        !this.#storageClosed || !this.#receiveRetired)
      throw new Error("Saved chat origin retirement awaits the actual no-future-copy Core boundary.");
  }
  private async maybeFinish(): Promise<void> {
    if (!this.#workerReceipted || !this.#productionClosed || this.#desktopSinks.size || this.#desktopPublications.size ||
        this.#nonDesktopParticipants.size || this.#pendingAgentParentOutputs.size || this.#reviewLifetimes.size) return;
    if (this.#finish) return this.#finish;
    this.#ending = true;
    const finish = (async () => {
      // A lost fixed-mark ACK is settled against the actual retained
      // registration BEFORE any of its extant tokens begin retirement.
      for (const [scope, held] of this.#agentParentOutputs) if (!held.adopted) {
        scope.markAdopted(this, held.result); held.adopted = true;
      }
      for (const lease of this.#copies) { await lease.endAllocationPhase(); this.#retiredCopies.add(lease); }
      if (!this.#storageClosed) { await this.input.storage.releaseOpenBacking(); this.#storageClosed = true; }
      if (!this.#receiveRetired) { await this.input.engine.endChatOutputReceive(this.input.source.target); this.#receiveRetired = true; }
      for (const scope of this.#agentParentOutputs.keys()) {
        this.#agentParentOutputRetiring = scope;
        try {
          await scope.retireAdopted(this);
          const receipt = this.#agentParentOutputReceipts.get(scope);
          if (!receipt) throw new Error("Parent agent retirement lost its prepared weak ACK identity.");
          receipt.retired = true; this.#agentParentOutputs.delete(scope);
        }
        finally { this.#agentParentOutputRetiring = undefined; }
      }
      await this.input.expectation.retireSavedOrigin(this);
      this.#permit ??= new ChatOutputConfigurationApplyPermit(issuance, this.input.expectation, this.input.source.target);
      await this.input.finished(this, this.#permit);
      this.#ended = true;
    })();
    this.#finish = finish;
    try { await finish; }
    catch (error) { this.#finish = undefined; throw error; }
  }
}

export function chatOutputCustodyFor(result: unknown): MainChatResultCustody | undefined {
  return result && typeof result === "object" ? mainResults.get(result) : undefined;
}
export function issueMainChatResultCustody(input: MainCustodyInput): MainChatResultCustody {
  return new MainChatResultCustody(issuance, input);
}
