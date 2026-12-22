import { createHash, randomUUID } from "node:crypto";
import { isDeepStrictEqual } from "node:util";
import { isSideChatForkId } from "../shared/sideChat";
import { safeNapEvaluationPath, savedNapEvaluationFiles } from "./napEvaluationArchive";
import type { UnlearningSourceFenceStore } from "./unlearningSourceFenceStore";
import type { ConversationLedgerEntry } from "../shared/types";
import type { NativeUnlearningSourceSelection } from "../shared/unlearningSources";
import { agentForkPolicy, AgentForkPolicyConflictError, requireAgentForkSettingsUpdate } from "./agentForkPolicy";
import type { AgentForkSettings, AgentForkSettingsUpdate } from "../shared/agentFork";
import { bestWorkDeferredAgentProtocol } from "./bestWorkDeferredProtocol";
import { AsyncLocalStorage } from "node:async_hooks";
import { BrainCloneCustody, BrainCloneTargetExistsError, requireBrainCloneHandle, type BrainCloneHandle,
  type BrainCloneRemovalIntent, type BrainCloneRemovalProof } from "./brainCloneCustody";
import { constants as fsConstants, createReadStream, lstatSync, realpathSync, renameSync, type BigIntStats } from "node:fs";
import { savedConceptIdViewFiles, validateConceptIdViewFile } from "./conceptIdViewFiles";
import { verifyPackedConnectionCompanions } from "./packedConnectionIntegrity";
import { assertSavedInferenceSidecarReady } from "./inferenceSidecarStatus";
import { validateDeviceResourceSettings } from "./deviceResourcePlan";
import { verifyConnectedNativeOrigin } from "./fullMergeHost";
import { brainArchitectureChoice, MINI_RUNTIME_UNAVAILABLE, requireNoMiniRuntimeEvidence } from "../shared/brainArchitecture";
import { miniBpwForArchitecture } from "../shared/miniBpw";
import { nativeExecutionFiles, safeNativeExecutionPath, snapshotNativeExecution, hasPassiveNativeExecutionHistory, type NativeExecutionArchive } from "./executionCheckpointPortability";
import { omitNativeJsonObjectMember, rewriteNativeJsonValues } from "./nativeJsonValues";
import { connectedExecutionEntries, connectedMetadataWithoutAgentTurn, requireInheritedAgentSpawnFrontier,
  rewriteConnectedAgentChildQueue } from "./connectedExecutionPortability";
import { collectUltraStateFiles, copyUltraStateFile, isUltraSavedState, requireUnsanitizedInheritedImaginationArchive, safeUltraStatePath, stageUltraStateFiles, ultraStateFileNames } from "./ultraStatePortability";
import { requireSpillPoolAuthority, type SpillPoolAuthority } from "./spillPoolAuthority";
import { pendingUltraStageRetirement, stageUltraCompleteRebind, verifiedUltraRebindFiles,
  type CommittedAgentForkBoundary, type UltraCompleteRebindTransport } from "./ultraCompleteRebind";
import { collectUltraExecutionIdentityProofs } from "./ultraIdentityProvenance";
import { collectUltraConnectedOrigin, verifiedUltraConnectedOriginFiles, verifyUltraConnectedOrigin } from "./ultraConnectedOrigin";
import { validateNeuralConversationLedger } from "./neuralConversationIntegrity";
import { collectNativeUltraArchive, prepareNativeUltraArchiveViews, type NativeUltraArchiveDeclaration } from "./ultraOmniArchive";
import { adoptLearningWorkspace, cloneLearningWorkspace, learningWorkspaceArchive, safeLearningWorkspacePath, snapshotLearningWorkspace } from "./learningWorkspacePortability";
import { mergeMcpAppArtifacts } from "./mcpAppArtifacts";
import { safeAppObservationAuditPath, savedAppObservationAuditFiles } from "./mcpAppObservationAudit";
import { mergeAutomationWorkspace } from "./automationPortability";
import { mergeAssemblyWorkspace } from "./assemblyPortability";
import { mergeEnvironmentWorkspace } from "./environmentPortability";
import { mergeClipboardWorkspace } from "./clipboardPortability";
import { mergeLocalTeacherWorkspace } from "./localTeacherPortability";
import { mergeExternalAdviceWorkspace } from "./externalAdvicePortability";
import { mergeApiTeacherWorkspace } from "./apiTeacherPortability";
import { mergeFileHandoffCustody } from "./fileToolHandoffCustody";
import { mergePluginRuntimeWorkspace } from "./pluginRuntimePortability";
import { mergeSparseSubstrateTransferWorkspace } from "./sparseSubstrateTransferPortability";
import { mergePanelReceiptWorkspace } from "./pluginPanelReceiptPortability";
import { projectMcpAppAction } from "./mcpAppPresentation";
import { assertFullMergeOriginSeeding, fullMergeTargetDirectory, withMiniMergeSqliteReadImage, type FullMergeAssemblyInput } from "./fullBrainMerge";
import { requireSoloMiniMergeParentConfig } from "./fullMergeArchitecture";
import {
  collectConnectedArchive, connectedArchiveSources, materializeConnectedArchive,
  readConnectedArchive, readConnectedArchiveDirectory, saveConnectedArchive,
  validateConnectedArchive, rewriteNativeIdentity
} from "./connectedBrainArchive";
import {
  access,
  cp,
  copyFile,
  link,
  lstat,
  mkdir,
  mkdtemp,
  open,
  opendir,
  readFile,
  readdir,
  realpath,
  rename,
  rm,
  stat,
  writeFile
} from "node:fs/promises";
import { tmpdir, freemem } from "node:os";
import { getHeapStatistics } from "node:v8";
import { DatabaseSync } from "node:sqlite";
import { basename, dirname, join, resolve } from "node:path";
import { validateNativeArchitectureDescriptor } from "./nativeCoreInventory";
import { validateStandardNativeArchitectureDescriptor } from "./standardNativeArchitecture";
import { validateBasicNativeArchitectureDescriptor } from "./basicNativeArchitecture";
import { validateMiniNativeArchitectureDescriptor } from "./miniNativeArchitecture";
import { assertSavedMiniConnectedRuntimePlanCurrent, miniConnectedImmediateMergeParents, readSavedMiniConnectedBirthCheckpoint, readSavedMiniConnectedExecutionManifest, readSavedMiniConnectedLearnedSelection, readSavedMiniConnectedRootStamp, readSavedMiniConnectedSource, stageSavedMiniConnectedBirthCheckpoint, stageHistoryFreeMiniConnectedExport,
  stageSavedMiniConnectedAgentForkCheckpoint, stageSavedMiniConnectedCheckpoint, stageSavedMiniConnectedPausedRecovery, stageSavedMiniConnectedLearnedReturn, verifySavedMiniConnectedReboundPair, type MiniConnectedNativeArchitectureDescriptor,
  type MiniConnectedPausedSelection, type SavedMiniConnectedLearnedSelection, type SavedMiniConnectedReboundPair, type SavedMiniConnectedRuntimePlan, type SavedMiniConnectedSource } from "./miniConnectedRuntimePlan";
import { inspectMiniConnectedOmniMetadata, validateMiniConnectedOmniArchive, writeMiniConnectedOmniArchive } from "./miniConnectedOmniArchive";
import { classifyLocalMiniConnectedPause, requirePortableMiniConnectedPause, requireQuiescentMiniConnectedHistory } from "./miniConnectedHistoricalExecution";
import { captureMiniConnectedBirthHost, MINI_CONNECTED_BIRTH_HOST_DIRECTORY, readMiniConnectedBirthHost } from "./miniConnectedBirthHost";
import { stageMiniConnectedHostRekey, type MiniConnectedHostLedgerPaths } from "./miniConnectedHostRekey";
import { planMiniConnectedForkLearnedDelta, readMiniConnectedForkBaseline, writeMiniConnectedForkBaseline } from "./miniConnectedForkBaseline";
import { installStagedMiniConnectedLearnedReturn, MiniConnectedLearnedReturnPublicationUncertain } from "./miniConnectedLearnedReturnInstall";
import { shapeMiniConnectedRekeyDocuments, type MiniConnectedForkControllerLineage } from "./miniConnectedOuterRekey";
import { readSavedMiniArchiveJournal, rebindMiniCopiedIdentity } from "./miniOmniArchive";
import { assertMiniArchiveBirth, miniArchiveClaimsBuiltOrigin } from "./miniOmniArchiveBirth";
import { readSavedMiniRuntimeShapeFromPaths, type SavedMiniRuntimeShape } from "./savedRuntimeShape";
import { validateBasicConnectedArchitectureDescriptor } from "./basicConnectedArchitecture";
import { basicConnectedSavedInventory } from "./basicConnectedSavedInventory";
import { assertBasicConnectedBirthData, verifyBasicConnectedRoleFile } from "./basicCheckpoint";
import { basicIdentityLinks, readBasicIdentityTransport, rebindBasicCopiedIdentity } from "./basicIdentityTransport";
import { validateUltraNativeArchitectureDescriptor } from "./ultraNativeArchitecture";
import { validateUltraConnectedNativeArchitectureDescriptor } from "./ultraConnectedArchitecture";
import { clearStagedConnectedWorkingPublication } from "./connectedWorkingPublicationStaging";
import { savedToolIntentFiles, validateSavedToolIntent } from "./savedToolIntents";
import { savedActionEvidenceFiles, rekeyActionEvidenceJobs, validateSavedActionEvidenceFiles } from "./completedActionEvidence";
import { projectBasicHistory, withoutHostHistory, withoutNativeHistory } from "./exportHistory";
import { projectUltraExportHistory } from "./ultraExportHistory";
import { savedAgentOperationFiles, safeAgentOperationPath, validateSavedAgentOperationFiles,
  associateSavedAgentOperations, AGENT_OPERATION_DATA_REQUIRED_FEATURE } from "./savedAgentOperationFiles";
import { readAgentOperationRecord } from "./agentOperationJournal";
import { savedEvolutionContinuationFiles, safeEvolutionContinuationPath, savedEvolutionArchive,
  validateEvolutionContinuationFiles, validateSavedEvolutionArchive } from "./savedEvolutionContinuation";
import { strToU8 } from "fflate";
import {
  BRAIN_SCHEMA_VERSION,
  DEFAULT_CONFIG,
  type BrainActivityLedgerSummary,
  type BrainActiveModeResult,
  type BrainConfig,
  type BrainDocument,
  type BrainExportMode,
  type BrainMetrics,
  type BrainProvenance,
  type BrainSnapshotSummary,
  type BrainSummary,
  type ActionEvent,
  type ChatDeliveryReceiptRequest,
  type ChatMessage,
  type ConversationLedgerPage,
  type DeleteInstanceRequest,
  type DeleteInstanceResult,
  type NeuralParameterAccounting,
  type PersistedSubstrateOverview,
  type JournalEntry,
  type JournalLedgerPage,
  type TrainingSource,
  type TrainingSourceLedgerPage,
  type ToolPermissionRecord
} from "../shared/types";
import {
  BrainActivityLedger,
  connectedMiniWebQuarantineId,
  parseJournalExport,
  parseTrainingSourceExport,
  trainingSourceEvidenceFingerprint
} from "./brainActivityLedger";
import { ConversationLedger } from "./conversationLedger";
import {
  assertSafeArchivePath,
  ensureDiskReserve,
  extractStreamingZip,
  streamFileSha256,
  writeStreamingZip,
  type ExtractedZipArchive,
  type StreamingZipSource
} from "./streamingZip";
import { withBrainWrite } from "./brainWriteCoordinator";
import { assertResourceConfiguration, requireConnectedMiniColdResourceConfig, requireOutputRamOnlyConfiguration, resourceConfigurationHash, type ResourceConfigurationGuard } from "./resourceConfigurationGuard";
import { verifyPortableReplaySqlite } from "./portableReplayIntegrity";
import { validatePortableWorkingActivity, validatePortableWorkingActivityMetadata } from "./portableWorkingActivity";
import {
  assertPortableWorkingMemoryCheckpoint,
  emptyPortableWorkingMemoryCheckpoint
} from "./portableWorkingMemory";
import type {
  BrainStorageOperationHooks,
  BrainStorageProgressUpdate
} from "./brainStorageOperations";
import {
  ArtifactIndexStore,
  parseArtifactIndex,
  serializeArtifactIndex,
  type PersistedArtifactIndex
} from "./mediaArtifactRegistry";
import {
  copyMutableFileIsolated,
  snapshotMutableSqliteIsolated,
  writeMutableFileIsolated
} from "./mutableFileIsolation";
import {
  ToolPermissionStore,
  type ToolPermissionMutationOptions,
  type ToolPermissionSnapshot
} from "./toolPermissionStore";
import { ChatOutputDocumentRead } from "./chatOutputDocumentRead";
import type { ChatOutputReceiveSource } from "./chatOutputReceive";
import { ConnectedMiniCommittedChatReceiptProof, selectedMiniEffectFreeRecovery, selectedMiniVisualRequiresExplicitResume,
  withSelectedMiniFileIngestReceipt, withSelectedMiniTeachFactReceipt,
  withSelectedMiniIdleSpeech, type ConnectedMiniFileIngestProof, type ConnectedMiniFileIngestTarget,
  type ConnectedMiniIdleSpeechProof, withSelectedMiniParserMediaReceipt, type ConnectedMiniParserMediaTarget,
  type ConnectedMiniParserMediaProof } from "./chatOutputCustody";
import { connectedMiniFileEncodeProfiles, connectedMiniFileProfile, connectedMiniStockMediaProfile,
  type ConnectedMiniFileKind, type ConnectedMiniWebSource } from "./miniConnectedFileEncode";
import { connectedMiniParserMediaTraceId } from "./miniConnectedParserMedia";
import type { CrawlSourceLease } from "./crawlSourceLease";
import { requireDiskWrite } from "./diskSpace";
import type { ChatResult } from "../shared/types";
import type { TeachFactReceipt, TeachFactRequest, TeachFactResult } from "../shared/teaching";
import type {
  PluginPortabilityDeclaration,
  PluginPortabilityExport,
  ValidatedPluginPortabilityArchive
} from "./pluginPortability";
import type { NativeVoiceParameterEvidence } from "../shared/voiceRouting";
import { initializeInstanceVoice } from "./voicePreferencesStore";
import { mergeSteerDirectionWorkspace } from "./steerDirectionPortability";
import { mergeImaginationWorkspace } from "./imaginationCaptureWorkspace";
import { mergeReplayWorkspace } from "./imaginationAssemblyWorkspace";
import { adoptWholeBrainCatalog, collectWholeBrainCatalog, collectWholeBrainCatalogLineage,
  safeWholeBrainCatalogPath, readWholeBrainCatalogMetadata, type WholeBrainCatalogAdoption,
  admitWholeBrainCatalogMemory, type WholeBrainCatalogFile, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { OMNI_BUNDLE_VERSION, OMNI_BUNDLE_REQUIRED_FEATURES, ULTRA_COMPLETE_PARENT_REQUIRED_FEATURE, BASIC_NATIVE_MSS_REQUIRED_FEATURE, MINI_NATIVE_MSS_REQUIRED_FEATURE,
  NATIVE_CONNECTED_MINI_GRAPH_REQUIRED_FEATURE, PASSIVE_EXECUTION_HISTORY_REQUIRED_FEATURE, assertOmniBundleFeatures,
  collectWholeBrainCatalogArchive, validateWholeBrainCatalogArchive, rewriteNativeCatalogFields } from "./wholeBrainCatalogArchive";
import { captureMcpTaskCustody, mcpTaskCustodyFiles, mergeMcpTaskCustody, safeMcpTaskCustodyPath,
  type McpTaskCustodyOptions } from "./mcpTaskCustody";
import { MCP_TASK_DIRECTORY, withMcpTaskSnapshot } from "./mcpTaskStore";
import { captureMcpTaskArchive, validateMcpTaskArchive, hasMcpTaskArchivePayload,
  validateEmbeddedMcpTaskSources, MCP_TASK_CUSTODY_REQUIRED_FEATURE } from "./mcpTaskArchive";
import { API_TEACHER_MEDIA_REQUIRED_FEATURE, type ApiTeacherMediaIo } from "./apiTeacherMedia";
import { validateApiTeacherMediaArchiveSources } from "./apiTeacherMediaArchive";
import { sqliteFilename } from "./sqliteFilename";
import { mergeAdobeWorkspace } from "./adobePortability";
import { mergeCalendarWorkspace } from "./calendarPortability";
import { mergeProcessMemoryWorkspace } from "./processMemoryWorkspacePortability";
import { assertNativeEvolutionSelectionCurrent, assertNativeEvolutionSuspended, issueNativeEvolutionSelection, nativeEvolutionInstalledRecord, nativeEvolutionSelectionCustody,
  type NativeEvolutionInstallOperation, type VerifiedNativeEvolutionSelection } from "./ultraNativeEvolution";
import { readUltraPersistedForestCensus, ultraPersistedCensusSource } from "./ultraPersistedResourceCensus";

const SAFE_ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;
const BUNDLE_FORMAT = "omni-brain";
const localBlobCustody = new Map<string, Promise<void>>();

/** Keep collection out of a reference archive's store/lease commit window. */
async function withLocalBlobCustody<T>(root: string, work: () => Promise<T>): Promise<T> {
  const key = await realpath(root), prior = localBlobCustody.get(key) ?? Promise.resolve();
  let release!: () => void;
  const held = new Promise<void>(resolve => { release = resolve; }), tail = prior.then(() => held);
  localBlobCustody.set(key, tail);
  await prior;
  try { return await work(); }
  finally {
    release();
    if (localBlobCustody.get(key) === tail) localBlobCustody.delete(key);
  }
}
const BUNDLE_VERSION = OMNI_BUNDLE_VERSION;
/** Must remain identical to engine/omni_core/vsa.py's store format. */
export const SUBSTRATE_STORE_FORMAT = "omni-substrate-shards";
const READABLE_SUBSTRATE_STORE_VERSIONS = new Set([1, 2, 3]);
/** Must remain identical to engine/omni_core/offload.py's store format. */
export const MUTABLE_STATE_STORE_FORMAT = "omni-mutable-state";
const STABLE_RELEASE_FORMAT = "stable-1.0";
const BETA_REVIEW_FILE = ".stable-v1-beta-review.json";
const MINI_OMNI_QUANTIZATION = "native-mini-littlebit-f16";

interface OmniManifest {
  format: typeof BUNDLE_FORMAT;
  formatVersion: number;
  requiredFeatures?: readonly string[];
  releaseFormat: typeof STABLE_RELEASE_FORMAT;
  architecture: "OmniCortex";
  architectureSchemaVersion: number;
  exportedAt: string;
  brain: {
    id: string;
    name: string;
    lineage: BrainDocument["lineage"];
  };
  mode: "current-portable" | "origin-portable" | "private-archive" | "referenced-local";
  engineMaterialized: boolean;
  memoryRecipe: string;
  rawEpisodesPresent: boolean;
  quantization: "ternary-effective" | "native-ultra26" | "native-basic-radix3-g128-f16" | typeof MINI_OMNI_QUANTIZATION;
  nativeUltra?: NativeUltraArchiveDeclaration;
  conversationProjection: {
    historyIncluded: boolean;
    omittedLedgerRows: number;
    omittedPendingReplayJobs: number;
  };
  packedTernary?: {
    format: "omni-packed-ternary";
    formatVersion: 1 | 2;
    currentManifestSha256: string;
    originManifestSha256: string;
    currentTensorCount: number;
    originTensorCount: number;
    references?: {
      current: Record<string, string>;
      origin: Record<string, string>;
    };
  };
  secretRedaction: {
    version: 1;
    replacements: number;
  };
  /** v1: saved content is preserved, not a sanitized sharing projection. */
  savedInstance?: { version: 1; content: "unsanitized" };
  recoveryPoints?: Array<{ id: string; brainId: string; missingPayloads: string[] }>;
  pluginPortability?: PluginPortabilityDeclaration;
  licenseLedger: {
    application: "PolyForm-Noncommercial-1.0.0-or-commercial-license";
    sourceCount?: number;
    sourceLedger?: "activity/ledger.sqlite3";
    sources: Array<{
      name: string;
      provenanceUrl?: string;
      license: string;
      licenseUrl?: string;
    }>;
  };
  references?: {
    currentCore: string;
    currentPlasticity: string;
    originCore: string;
    originPlasticity: string;
  };
  files: Record<string, { sha256: string; bytes: number }>;
}

interface SavedSnapshotSummary extends BrainSnapshotSummary {
  savedContinuation?: { version: 1; componentPaths: string[] };
  connectedMini?: { version: 1; metadataSha256: string; architectureSha256: string };
  /** Only the untouched, newly copied Root can use this original closed marker. */
  reboundMiniPause?: { version: 1; owner: string; copiedRootSha256: string; pausedRootSha256: string; manifestSha256: string };
  exportMissingPayloads?: string[];
}

/** Held only by one main native-install FIFO operation, never serialized. */
export interface NativeEvolutionInstallationWriter { readonly brainId: string; readonly operationId: string }

function safeUltraBirthPath(path: string): boolean {
  if (path === "engine/ultra-connected-origin.json") return true;
  if (!path.startsWith("ultra-origin/engine/")) return false;
  const relative = path.slice("ultra-origin/engine/".length);
  return relative === "brain.json" || relative === "conversation.sqlite3" || relative === "events.sqlite3" ||
    safeUltraStatePath(relative) || safeNativeExecutionPath(relative) || safeWholeBrainCatalogPath(relative) ||
    /^origin\/ultra-runtime-identities\/[a-f0-9]{64}\.json$/.test(relative);
}

function isUltraConnectedSavedState(metadata: unknown): boolean {
  if (!isUltraSavedState(metadata) || !isRecord(metadata) || !isRecord(metadata.config)) return false;
  return isRecord(metadata.config.native_architecture) && metadata.config.native_architecture.formatVersion === 4;
}

/** Basic's authoritative code/scale/activity streams are the selected MSS
 * roles, not the legacy sixteen-state packed inference sidecar. */
function isBasicSavedState(metadata: unknown): boolean {
  return isRecord(metadata) && isRecord(metadata.config) && isRecord(metadata.config.native_architecture) &&
    (metadata.config.native_architecture.formatVersion === 6 || metadata.config.native_architecture.formatVersion === 7);
}

function isMiniArchiveState(metadata: unknown): boolean {
  return isRecord(metadata) && (Object.hasOwn(metadata, "mini_application_checkpoint") ||
    isRecord(metadata.config) && isRecord(metadata.config.native_architecture) && metadata.config.native_architecture.formatVersion === 8);
}

function isConnectedBasicSavedState(metadata: unknown): boolean {
  return isRecord(metadata) && isRecord(metadata.config) && isRecord(metadata.config.native_architecture)
    && metadata.config.native_architecture.formatVersion === 7;
}

/** Actual Root FILE mapping for connected snapshot validation, not a proof
 * flag. The selected-MSS reader still verifies names, hashes and identities. */
async function basicMutableFileSource(engine: string, relativePath: string): Promise<StreamingZipSource | undefined> {
  const path = relativePath === "brain.json" ? join(engine, "brain.json")
    : relativePath.startsWith("state/") ? join(engine, "state", ...safeMutableStateRelativePath(relativePath.slice(6)).split("/"))
      : undefined;
  if (!path) throw new Error("Basic root snapshot requested an unsupported logical FILE path.");
  const info = await lstat(path).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
  if (!info) return undefined;
  if (!info.isFile() || info.isSymbolicLink()) throw new Error("Basic root snapshot is not an actual regular FILE source.");
  return { name: relativePath, sourcePath: path };
}

function assertBasicMutableGeneration(metadata: unknown, generation: unknown): void {
  if (!isBasicSavedState(metadata)) return;
  if (!isRecord(metadata) || !isRecord(metadata.config) || !isRecord(generation) || !isRecord(generation.metadata)) {
    throw new Error("Basic portability requires its actual Root-selected MSS generation.");
  }
  if (isRecord(metadata.config.native_architecture) && metadata.config.native_architecture.formatVersion === 7) {
    const descriptor = validateBasicConnectedArchitectureDescriptor(metadata.config.native_architecture);
    const { domain } = basicConnectedSavedInventory(descriptor, metadata.basicNativeDomain, metadata.connected_layout);
    assertBasicConnectedBirthData(metadata.basicBirth, descriptor);
    // An ancestral birth ID is valid only through the existing original-file
    // identity chain, verified by the actual snapshot readers below. Never
    // replace immutable birth pairs with this later current learning head.
    basicIdentityLinks(metadata);
    if (domain.sourceId !== metadata.brain_id || generation.brainId !== metadata.brain_id
      || canonicalJson(generation.metadata.basicNativeDomain) !== canonicalJson(domain)
      || canonicalJson(generation.metadata.basicLearning) !== canonicalJson(domain.learningHead)
      || canonicalJson(metadata.basicLearning) !== canonicalJson(domain.learningHead)
      || canonicalJson(generation.metadata.basicBirth) !== canonicalJson(metadata.basicBirth))
      throw new Error("Basic7 portable MSS lost its exact current domain/bank/head or immutable connected birth DATA.");
    return;
  }
  validateBasicNativeArchitectureDescriptor(metadata.config.native_architecture);
  const domain = metadata.basicNativeDomain;
  if (!isRecord(domain) || domain.format !== "omni-basic-native-domain-state" || domain.version !== 1 ||
      domain.sourceId !== metadata.brain_id || !isRecord(domain.learningHead) || domain.learningHead.sourceId !== metadata.brain_id ||
      generation.brainId !== metadata.brain_id || canonicalJson(generation.metadata.basicNativeDomain) !== canonicalJson(domain) ||
      canonicalJson(generation.metadata.basicLearning) !== canonicalJson(domain.learningHead) ||
      canonicalJson(metadata.basicLearning) !== canonicalJson(domain.learningHead) ||
      !isRecord(metadata.basicBirth) || canonicalJson(generation.metadata.basicBirth) !== canonicalJson(metadata.basicBirth)) {
    throw new Error("Basic portable MSS lost its exact original domain, private-RNG head or birth DATA.");
  }
}

async function assertSnapshotUltraBirth(engine: string, id: string, metadata: unknown,
  declaredPaths: readonly string[], options: WholeBrainCatalogReadOptions): Promise<void> {
  const declared = new Set(declaredPaths.filter(safeUltraBirthPath));
  if (!isUltraConnectedSavedState(metadata)) {
    if (declared.size) throw new Error("Recovery point declares an unrelated native merged origin.");
    return;
  }
  const origin = await collectUltraConnectedOrigin(engine, id, { ...options, allowAncestralIdentity: true });
  const current = await readWholeBrainCatalogMetadata(join(engine, "brain.json"), options);
  if (sha256(current.raw) !== origin.currentMetadataSha256) throw new Error("Native merged recovery parent changed during origin verification.");
  const expected = new Set<string>();
  for (const file of verifiedUltraConnectedOriginFiles(origin)) expected.add(file.relativePath);
  if (declared.size !== expected.size || [...expected].some(path => !declared.has(path))) {
    throw new Error("Recovery-point native birth differs from its exact complete origin declaration.");
  }
}

function safeSnapshotContinuationPath(path: string): string {
  if (path !== "connected/manifest.json" && path !== "engine/state/working-memory.sqlite3" &&
    !safeUltraBirthPath(path) &&
    !(path.startsWith("learning-workspace/") && safeLearningWorkspacePath(path.slice(19))) &&
    path !== "evolution/archive.json" &&
    !(path.startsWith("engine/") && safeNativeExecutionPath(path.slice(7))) &&
    !(path.startsWith("engine/") && safeUltraStatePath(path.slice(7))) &&
    !/^engine\/origin\/ultra-runtime-identities\/[a-f0-9]{64}\.json$/.test(path) &&
    !(path.startsWith("engine/") && safeEvolutionContinuationPath(path.slice(7))) &&
    !(path.startsWith("engine/") && safeAppObservationAuditPath(path.slice(7))) &&
    !(path.startsWith("engine/") && safeAgentOperationPath(path.slice(7))) &&
    !/^engine\/action-result-learning\/(?:jobs\/[a-f0-9]{64}\.json|evidence\/[a-f0-9]{64}\.jsonl|tombstones\/[a-f0-9]{64}\.json)$/.test(path) &&
    !/^engine\/evaluation\/(?:geometry-holdouts\.json|data\/[a-f0-9]{32}(?:\.[A-Za-z0-9_-]+)?)$/.test(path) &&
    !(path.startsWith("engine/") && safeNapEvaluationPath(path.slice(7))) &&
    !/^engine\/state\/concept-id-views\/[a-f0-9]{64}\.jsonl$/.test(path) &&
    !/^engine\/operational-tool-intents\/[a-f0-9-]{36}\.json$/i.test(path) &&
    !/^engine\/state\/ingestion-joint\/generations\/[a-f0-9]{32}\/(?:manifest\.json|packed-vector-index\.sqlite3)$/.test(path) &&
    !(path.startsWith("engine/") && (safeWholeBrainCatalogPath(path.slice(7)) || safeMcpTaskCustodyPath(path.slice(7))))) {
    throw new Error("Recovery point has an unsupported continuation path.");
  }
  return path;
}

async function savedTreeFiles(directory: string): Promise<Map<string, string>> {
  const files = new Map<string, string>();
  async function visit(path: string, prefix: string): Promise<void> {
    const info = await lstat(path);
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Recovery-point directory is unsafe.");
    for (const entry of await readdir(path, { withFileTypes: true })) {
      const relative = prefix ? `${prefix}/${entry.name}` : entry.name;
      assertAllowedBundlePath(relative);
      const source = join(path, entry.name);
      if (entry.isSymbolicLink()) throw new Error("Recovery-point payload is a filesystem link.");
      if (entry.isDirectory()) await visit(source, relative);
      else if (entry.isFile()) {
        if (/(?:-wal|-shm|-journal)$/.test(entry.name)) {
          if ((await lstat(source)).size > 0) throw new Error("Immutable recovery-point payload has a live SQLite sidecar.");
          continue;
        }
        files.set(relative, source);
      } else throw new Error("Recovery-point payload is not a regular file.");
    }
  }
  await visit(directory, "");
  return files;
}

async function snapshotComponentHashes(base: string, summary: SavedSnapshotSummary,
  catalogOptions: WholeBrainCatalogReadOptions = {}, expectedMiniArchitecture?: string): Promise<string[]> {
  const engine = join(base, "engine");
  const hashes: string[] = [];
  const metadataPath = join(engine, "brain.json");
  const taskCustody = await mcpTaskCustodyFiles(engine, catalogOptions);
  const materialized = await pathExists(metadataPath);
  if (expectedMiniArchitecture && !materialized) throw new Error("Mini Recovery Point has no actual selected native journal.");
  if (materialized) {
    const { raw: metadata, value: metadataValue } = await readWholeBrainCatalogMetadata(metadataPath, catalogOptions);
    const mini = isMiniArchiveState(metadataValue) ? await readSavedMiniArchiveJournal({ boundaryDirectory: base, metadataPath,
      stateDirectory: join(engine, "state") }, summary.brainId, catalogOptions) : undefined;
    if (expectedMiniArchitecture && (mini?.descriptor.sha256 !== expectedMiniArchitecture || !summary.savedContinuation)) {
      throw new Error("Mini Recovery Point differs from its owning archive's born native architecture or durable continuation.");
    }
    savedEngineState(metadata, mini);
    const state = metadataValue as Record<string, unknown>;
    if (state.brain_id !== summary.brainId) throw new Error("Recovery-point neural identity does not match its owner.");
    const appAudits = await savedAppObservationAuditFiles(state, engine);
    const declaredAppAudits = new Set((summary.savedContinuation?.componentPaths ?? [])
      .filter(path => path.startsWith("engine/app-observation-audits/")).map(path => path.slice(7)));
    if (appAudits.size !== declaredAppAudits.size || [...appAudits.keys()].some(path => !declaredAppAudits.has(path))) {
      throw new Error("Recovery-point current App audit differs from its native head declaration.");
    }
    const connected = await readConnectedArchiveDirectory(base);
    await validateConnectedArchive(connected, [{ engine: "engine", metadata: state,
      resolveBasicFile: path => basicMutableFileSource(engine, path) }], catalogOptions.signal, catalogOptions);
    if (connected && !summary.savedContinuation?.componentPaths.includes("connected/manifest.json")) {
      throw new Error("Recovery-point connected dependencies are not bound to its checkpoint.");
    }
    hashes.push(sha256(metadata));
    for (const name of ["core.safetensors", "plasticity.safetensors"]) {
      const path = join(engine, name);
      if (await pathExists(path)) {
        if (mini) throw new Error("Mini recovery point cannot include a legacy tensor mirror.");
        await assertSafeTensorsFile(path, `Recovery point ${name}`);
        hashes.push(await fileSha256(path));
      }
    }
    if (await pathExists(join(engine, "packed-ternary", "manifest.json"))) {
      if (mini) throw new Error("Mini recovery point cannot include a legacy ternary mirror.");
      hashes.push((await inspectPackedTernaryDirectory(join(engine, "packed-ternary"), "Recovery point")).manifestSha256);
    }
    const native = isUltraSavedState(state);
    if (native) {
      const closure = await collectUltraStateFiles(engine, summary.brainId, catalogOptions);
      const declared = new Set((summary.savedContinuation?.componentPaths ?? []).filter(path => path.startsWith("engine/") && safeUltraStatePath(path.slice(7))));
      if (declared.size !== closure.files.size || [...closure.files.keys()].some(path => !declared.has(`engine/${path}`))) {
        throw new Error("Recovery-point native continuation differs from its complete parent.");
      }
      const proofs = await collectUltraExecutionIdentityProofs(engine, state, catalogOptions);
      const declaredProofs = new Set((summary.savedContinuation?.componentPaths ?? []).filter(path => /^engine\/origin\/ultra-runtime-identities\/[a-f0-9]{64}\.json$/.test(path)));
      if (proofs.size !== declaredProofs.size || [...proofs.keys()].some(path => !declaredProofs.has(`engine/${path}`))) {
        throw new Error("Recovery-point original execution proofs differ from their exact parent references.");
      }
    }
    await assertSnapshotUltraBirth(engine, summary.brainId, state, summary.savedContinuation?.componentPaths ?? [], catalogOptions);
    const substrate = native ? undefined : await collectSubstrateSnapshot(engine, "substrate/snapshot", state);
    if (substrate) hashes.push(sha256(canonicalJson(substrate.pointer)));
    const mutable = native ? undefined : await collectMutableStateSnapshot(engine, "mutable/snapshot", state,
      catalogOptions.signal, undefined, undefined, catalogOptions);
    if (mutable) hashes.push(sha256(canonicalJson(mutable.pointer)));
    if (summary.durableState) {
      const artifactDirectory = join(engine, "artifacts");
      let artifacts: PersistedArtifactIndex["artifacts"] | undefined;
      const ledgerPath = ArtifactIndexStore.databasePath(artifactDirectory);
      if (await pathExists(ledgerPath)) {
        const database = new DatabaseSync(sqliteFilename(ledgerPath), { readOnly: true });
        try {
          if (database.prepare("PRAGMA quick_check").get()?.quick_check !== "ok" ||
            database.prepare("SELECT value FROM meta WHERE key='brainId'").get()?.value !== summary.brainId) {
            throw new Error("Recovery-point artifact ledger integrity failed.");
          }
          artifacts = parseArtifactIndex(JSON.parse(serializeArtifactIndex(summary.brainId,
            [...database.prepare("SELECT payload_json FROM artifacts ORDER BY sequence").iterate()]
              .map((row) => JSON.parse(String(row.payload_json)))
          )), summary.brainId).artifacts;
        } finally { database.close(); }
      } else if (await pathExists(join(artifactDirectory, "index.json"))) {
        artifacts = parseArtifactIndex(JSON.parse(await readFile(join(artifactDirectory, "index.json"), "utf8")), summary.brainId).artifacts;
      }
      if (summary.durableState.artifactIndex && artifacts === undefined) throw new Error("Recovery-point artifact index is missing.");
      if (artifacts !== undefined) {
        for (const artifact of artifacts) {
          const path = join(artifactDirectory, basename(artifact.relativePath));
          if ((await lstat(path)).size !== artifact.bytes || await fileSha256(path) !== artifact.sha256) {
            throw new Error("Recovery-point generated artifact checksum failed.");
          }
        }
        hashes.push(sha256(serializeArtifactIndex(summary.brainId, artifacts)));
      }
      const neural = join(engine, "conversation.sqlite3");
      if (await pathExists(neural)) {
        validateNeuralConversationLedger(neural, summary.brainId, state);
        hashes.push(await fileSha256(neural));
      } else if (summary.durableState.neuralConversationLedger) {
        throw new Error("Recovery-point neural conversation ledger is missing.");
      }
    }
    if (summary.savedContinuation) {
      if (summary.savedContinuation.version !== 1 || !Array.isArray(summary.savedContinuation.componentPaths)) {
        throw new Error("Recovery-point continuation declaration is invalid.");
      }
      const currentCatalog = await collectWholeBrainCatalog(engine, state, catalogOptions);
      const lineageCatalog = await collectWholeBrainCatalogLineage(engine, state, catalogOptions);
      const observedCatalog = new Set([...(currentCatalog?.files.keys() ?? []), ...lineageCatalog.files.keys()]);
      const declaredCatalog = new Set(summary.savedContinuation.componentPaths
        .filter(path => path.startsWith("engine/whole-brain-catalog/"))
        .map(path => path.slice(7)));
      if (observedCatalog.size !== declaredCatalog.size || [...observedCatalog].some(path => !declaredCatalog.has(path))) {
        throw new Error("Recovery-point whole-brain catalog differs from its committed closure.");
      }
      const declaredTasks = new Set(summary.savedContinuation.componentPaths.filter(path => path.startsWith(`engine/${MCP_TASK_DIRECTORY}/`)).map(path => path.slice(7)));
      if (declaredTasks.size !== taskCustody.size || [...taskCustody.keys()].some(path => !declaredTasks.has(path))) throw new Error("Recovery-point MCP task custody differs from its exact committed closure.");
      for (const relative of summary.savedContinuation.componentPaths) {
        if (relative.startsWith("engine/state/concept-id-views/")) {
          await validateConceptIdViewFile(join(base, ...relative.split("/")), basename(relative));
        }
        if (relative.startsWith("engine/operational-tool-intents/")) {
          await validateSavedToolIntent(join(base, ...relative.split("/")));
        }
        hashes.push(await fileSha256(join(base, ...safeSnapshotContinuationPath(relative).split("/"))));
      }
      const declaredIntents = new Set(summary.savedContinuation.componentPaths
        .filter(path => path.startsWith("engine/operational-tool-intents/"))
        .map(path => basename(path)));
      const observedIntents = await savedToolIntentFiles(engine);
      if (observedIntents.size !== declaredIntents.size ||
        [...observedIntents.keys()].some(name => !declaredIntents.has(name))) {
        throw new Error("Recovery-point operational journal differs from its committed declaration.");
      }
      const execution = await nativeExecutionFiles(engine, summary.brainId);
      if (mini) assertMiniOmniExecutionArchive(state, execution);
      const declaredExecution = new Set(summary.savedContinuation.componentPaths.filter(path => path.startsWith("engine/.execution/")).map(path => path.slice(7)));
      if (execution.files.size !== declaredExecution.size || [...execution.files.keys()].some(path => !declaredExecution.has(path))) throw new Error("Recovery-point native execution differs from its committed declaration.");
      const workspace = await learningWorkspaceArchive(join(base, "learning-workspace"));
      const declaredWorkspace = new Set(summary.savedContinuation.componentPaths.filter(path => path.startsWith("learning-workspace/")).map(path => path.slice(19)));
      if ((workspace?.files.size ?? 0) !== declaredWorkspace.size || workspace && [...workspace.files.keys()].some(path => !declaredWorkspace.has(path))) throw new Error("Recovery-point learning workspace differs from its committed declaration.");
      for (const [prefix, observed] of [
        ["engine/action-result-learning/", await savedActionEvidenceFiles(engine)],
        ["engine/", await savedEvolutionContinuationFiles(engine)]
      ] as const) {
        const declared = new Set(summary.savedContinuation.componentPaths.filter(path => prefix === "engine/"
          ? path.startsWith(prefix) && safeEvolutionContinuationPath(path.slice(prefix.length)) : path.startsWith(prefix))
          .map(path => path.slice(prefix.length)));
        if (declared.size !== observed.size || [...observed.keys()].some(path => !declared.has(path))) {
          throw new Error("Recovery-point inert continuation differs from its committed declaration.");
        }
      }
      const observedAgentData = await savedAgentOperationFiles(engine);
      const declaredAgentData = new Set(summary.savedContinuation.componentPaths
        .filter(path => path.startsWith("engine/") && safeAgentOperationPath(path.slice(7))).map(path => path.slice(7)));
      if (declaredAgentData.size !== observedAgentData.size || [...observedAgentData.keys()].some(path => !declaredAgentData.has(path)))
        throw new Error("Recovery-point retained agent data differs from its exact declared closure.");
      if (summary.savedContinuation.componentPaths.includes("evolution/archive.json")) {
        await validateSavedEvolutionArchive(join(base, "evolution", "archive.json"));
      }
      if (!native) validateSavedWorkingPages(await pathExists(join(engine, "state", "working-memory.sqlite3"))
        ? join(engine, "state", "working-memory.sqlite3") : undefined, state);
      if (!native) await savedJointGenerationFiles(state, (kind, relative) =>
        join(engine, "state", ...(kind === "joint" ? ["ingestion-joint"] : []), ...relative.split("/"))
      );
    }
  }
  if (summary.durableState) {
    for (const path of [join(base, "conversation", "ledger.sqlite3"), BrainActivityLedger.databasePath(base)]) {
      const database = new DatabaseSync(sqliteFilename(path), { readOnly: true });
      try {
        if (database.prepare("PRAGMA quick_check").get()?.quick_check !== "ok" ||
          database.prepare("SELECT value FROM meta WHERE key='brainId'").get()?.value !== summary.brainId) {
          throw new Error("Recovery-point host ledger integrity failed.");
        }
      } finally { database.close(); }
      hashes.push(await fileSha256(path));
    }
  }
  return hashes;
}

async function validateSavedSnapshot(base: string, id: string, brainId: string,
  catalogOptions: McpTaskCustodyOptions = {}, expectedMiniArchitecture?: string): Promise<{ summary: SavedSnapshotSummary; missingPayloads: string[]; mcpTasksPresent: boolean; embeddedTeacherMediaPresent: boolean }> {
  const [document, summaryText] = await Promise.all([readFile(`${base}.json`), readFile(`${base}.meta.json`, "utf8")]);
  const summary = JSON.parse(summaryText) as SavedSnapshotSummary;
  const brain = normalizeBrain(JSON.parse(document.toString("utf8")));
  if (summary.id !== id || summary.brainId !== brainId || brain.id !== brainId ||
    summary.checksum !== sha256(document)) throw new Error("Recovery-point document checksum or identity failed.");
  if (expectedMiniArchitecture && (brain.config.nativeArchitecture?.formatVersion !== 8 ||
      brain.config.nativeArchitecture.sha256 !== expectedMiniArchitecture || brain.config.architectureChoice !== "mini")) {
    throw new Error("Mini Recovery Point document differs from the owning archive's born architecture.");
  }
  const hashes = await snapshotComponentHashes(base, summary, catalogOptions, expectedMiniArchitecture);
  if (summary.engineChecksum && summary.engineChecksum !== sha256(hashes.join(":"))) {
    throw new Error("Recovery-point neural and ledger checksum failed.");
  }
  const missingPayloads: string[] = [];
  const metadataPath = join(base, "engine", "brain.json");
  if (await pathExists(metadataPath)) {
    const metadata = (await readWholeBrainCatalogMetadata(metadataPath, catalogOptions)).value as Record<string, unknown>;
    if (isRecord(metadata.paged_working_memory) && Number(metadata.paged_working_memory.count) > 0 &&
      !await pathExists(join(base, "engine", "state", "working-memory.sqlite3"))) {
      missingPayloads.push("engine/state/working-memory.sqlite3");
    }
    if (isRecord(metadata.ingestion_joint_generation) && typeof metadata.ingestion_joint_generation.relativeManifest === "string") {
      const reference = metadata.ingestion_joint_generation.relativeManifest;
      if (!/^generations\/[a-f0-9]{32}\/manifest\.json$/.test(reference)) {
        throw new Error("Recovery-point joint reference is unsafe.");
      }
      const relative = `engine/state/ingestion-joint/${reference}`;
      const manifestPath = join(base, ...relative.split("/"));
      if (!await pathExists(manifestPath)) missingPayloads.push(relative);
      else {
        const joint = JSON.parse(await readFile(manifestPath, "utf8")) as Record<string, unknown>;
        if (isRecord(joint.sqliteSnapshot)) {
          if (joint.sqliteSnapshot.file !== "packed-vector-index.sqlite3") throw new Error("Recovery-point joint SQLite path is unsafe.");
          const sqliteRelative = relative.replace(/manifest\.json$/, "packed-vector-index.sqlite3");
          if (!await pathExists(join(base, ...sqliteRelative.split("/")))) missingPayloads.push(sqliteRelative);
        }
        if (!missingPayloads.length) await savedJointGenerationFiles(metadata, (kind, path) =>
          join(base, "engine", "state", ...(kind === "joint" ? ["ingestion-joint"] : []), ...path.split("/"))
        );
      }
    }
  }
  let mcpTasksPresent = (await mcpTaskCustodyFiles(join(base, "engine"), catalogOptions)).size > 0;
  let embeddedTeacherMediaPresent = false;
  const embedded = await readConnectedArchiveDirectory(base, "connected", catalogOptions.signal);
  if (embedded) {
    const stage = await mkdtemp(join(dirname(base), ".mcp-task-history-validation-"));
    try { mcpTasksPresent = await validateEmbeddedMcpTaskSources(embedded.files, stage, {
      ...catalogOptions, checkDisk: catalogOptions.checkDisk ?? (async bytes => { await ensureDiskReserve(dirname(base), bytes); })
    }) || mcpTasksPresent; }
    finally { await rm(stage, { recursive: true, force: true }); }
    const teacherStage = await mkdtemp(join(dirname(base), ".teacher-media-history-validation-"));
    try { embeddedTeacherMediaPresent = await validateApiTeacherMediaArchiveSources(embedded.files, teacherStage, {
      signal: catalogOptions.signal, checkDisk: catalogOptions.checkDisk,
      admitMetadata: async (bytes, purpose, signal) => {
        signal?.throwIfAborted(); catalogOptions.signal?.throwIfAborted();
        await admitWholeBrainCatalogMemory(catalogOptions, bytes, purpose);
        signal?.throwIfAborted(); catalogOptions.signal?.throwIfAborted();
      }
    }); } finally { await rm(teacherStage, { recursive: true, force: true }); }
  }
  return { summary, missingPayloads, mcpTasksPresent, embeddedTeacherMediaPresent };
}

async function materializeCatalogFilesDirect(engine: string, files: Map<string, WholeBrainCatalogFile>): Promise<void> {
  for (const file of files.values()) {
    const target = join(engine, ...file.relativePath.split("/"));
    if (file.sourcePath && resolve(file.sourcePath) === resolve(target)) continue;
    await mkdir(dirname(target), { recursive: true });
    if (await pathExists(target)) {
      if ((await lstat(target)).size !== file.bytes || await streamFileSha256(target) !== file.sha256)
        throw new Error("Conflicting whole-brain catalog rekey destination.");
      continue;
    }
    if (file.sourcePath) await copyFile(file.sourcePath, target);
    else await writeFile(target, file.contents!, { flag: "wx", mode: 0o600 });
    if ((await lstat(target)).size !== file.bytes || await streamFileSha256(target) !== file.sha256)
      throw new Error("Whole-brain catalog rekey materialization failed.");
  }
}

async function rekeySavedSnapshot(base: string, brainId: string, missingPayloads: string[],
  catalogOptions: WholeBrainCatalogReadOptions = {}, extractedMiniBase?: string): Promise<void> {
  const summary = JSON.parse(await readFile(`${base}.meta.json`, "utf8")) as SavedSnapshotSummary;
  const document = JSON.parse(await readFile(`${base}.json`, "utf8")) as BrainDocument;
  const priorId = summary.brainId;
  document.id = brainId;
  const documentBytes = JSON.stringify(document, null, 2);
  await atomicWrite(`${base}.json`, documentBytes);
  const enginePath = join(base, "engine", "brain.json");
  if (await pathExists(enginePath)) {
    const { raw, value: sourceMetadata } = await readWholeBrainCatalogMetadata(enginePath, catalogOptions);
    const miniJournal = extractedMiniBase && isMiniArchiveState(sourceMetadata) ? { boundaryDirectory: extractedMiniBase,
      metadataPath: join(extractedMiniBase, "engine", "brain.json"), stateDirectory: join(extractedMiniBase, "engine", "state") } : undefined;
    const text = raw.toString("utf8"), rewrittenText = miniJournal
      ? await rebindMiniCopiedIdentity(miniJournal, join(base, "engine"), priorId, brainId, undefined, catalogOptions)
      : isBasicSavedState(sourceMetadata)
      ? await rebindBasicCopiedIdentity(join(base, "engine"), join(base, "engine"), raw, brainId, undefined, catalogOptions)
      : rewriteNativeIdentity(text, brainId);
    const rewrittenMetadata = JSON.parse(rewrittenText) as unknown;
    const catalog = await adoptWholeBrainCatalog(join(base, "engine"), sourceMetadata,
      rewrittenMetadata, brainId, { sameIdentity: false, ...catalogOptions });
    await materializeCatalogFilesDirect(join(base, "engine"), catalog.files);
    await rm(join(base, "engine", "whole-brain-catalog", "blobs"), { recursive: true, force: true });
    await rm(join(base, "engine", "whole-brain-catalog", "index"), { recursive: true, force: true });
    const temporary = join(base, `.execution-rekey-${randomUUID()}.json`);
    try {
      if (await pathExists(join(base, "engine", ".execution"))) await atomicWrite(temporary, text);
      await atomicWrite(enginePath, rewriteNativeCatalogFields(rewrittenText, catalog.metadata));
      if (await pathExists(temporary)) {
        const copied = await snapshotNativeExecution(join(base, "engine"), join(base, "engine"), {
          sourceBrainId: priorId, targetBrainId: brainId, metadataPath: temporary, ...(miniJournal ? { miniJournal } : {})
        });
        if (summary.savedContinuation) summary.savedContinuation.componentPaths = [
          ...summary.savedContinuation.componentPaths.filter(path => !path.startsWith("engine/.execution/")),
          ...[...copied.keys()].sort().map(path => `engine/${path}`)
        ];
      }
      // A historical incomplete capture may predate continuation declarations.
      // Its exact catalog custody is still adopted and outer-checksummed, but
      // inventing a new partial declaration would falsely require old absent
      // cold pages/workspaces to form a runnable recovery point.
      if (summary.savedContinuation) summary.savedContinuation.componentPaths = [
        ...summary.savedContinuation.componentPaths.filter(path => !path.startsWith("engine/whole-brain-catalog/")),
        ...[...catalog.files.keys()].sort((a, b) => a < b ? -1 : a > b ? 1 : 0).map(path => `engine/${path}`)
      ];
    } finally { await rm(temporary, { force: true }); }
  }
  await rekeyActionEvidenceJobs(join(base, "engine"), brainId);
  if (await pathExists(join(base, "engine"))) await associateSavedAgentOperations(join(base, "engine"), brainId);
  for (const [relative, key] of [
    ["conversation/ledger.sqlite3", "brainId"], ["activity/ledger.sqlite3", "brainId"],
    ["engine/conversation.sqlite3", "brain_id"], ["engine/artifacts/index.sqlite3", "brainId"]
  ] as const) {
    const path = join(base, ...relative.split("/"));
    if (!await pathExists(path)) continue;
    const database = new DatabaseSync(sqliteFilename(path));
    try {
      if (database.prepare("SELECT value FROM meta WHERE key=?").get(key)?.value !== priorId) {
        throw new Error("Imported recovery-point ledger identity failed.");
      }
      database.prepare("UPDATE meta SET value=? WHERE key=?").run(brainId, key);
    } finally { database.close(); }
  }
  const legacyArtifacts = join(base, "engine", "artifacts", "index.json");
  if (await pathExists(legacyArtifacts)) {
    const index = parseArtifactIndex(JSON.parse(await readFile(legacyArtifacts, "utf8")), priorId, brainId);
    await atomicWrite(legacyArtifacts, serializeArtifactIndex(brainId, index.artifacts));
  }
  summary.brainId = brainId;
  summary.checksum = sha256(documentBytes);
  if (missingPayloads.length) summary.exportMissingPayloads = missingPayloads;
  const hashes = await snapshotComponentHashes(base, summary, catalogOptions);
  if (summary.engineChecksum) summary.engineChecksum = sha256(hashes.join(":"));
  if (summary.checkpointComponentSha256) summary.checkpointComponentSha256 = hashes;
  await atomicWrite(`${base}.meta.json`, JSON.stringify(summary, null, 2));
}

interface StreamingPackedTernaryDirectory {
  formatVersion: 1 | 2;
  manifestSha256: string;
  tensorCount: number;
  files: Map<string, string>;
}

interface CloneMaterialization {
  sourcePath?: string;
  contents?: Uint8Array;
  destination: string;
  label: string;
  bytes: number;
  shareable?: boolean;
}

export interface ManagedBetaBrain {
  id: string;
  name: string;
  path: string;
  reason: "beta-document" | "beta-engine" | "invalid-document";
}

export interface ImmutableOriginStorageReport {
  files: number;
  logicalBytes: number;
  contentHashes: number;
  sharedFiles: number;
}

export const DEFAULT_TOOL_PERMISSIONS: ToolPermissionRecord[] = [
  "integration.calendar",
  "utility.calculate",
  "utility.convert",
  "system.location",
  "user.info",
  "user.vault",
  "system.time",
  "system.stats",
  "system.apps",
  "studio.stopwatch",
  "studio.schedule",
  "studio.tools",
  "studio.configure",
  "studio.activity",
  "studio.voice-transcript",
  "studio.side-chat",
  "studio.resources",
  "studio.merge",
  "studio.automation",
  "studio.artifact",
  "adobe.document",
  "adobe.creative-cloud",
  "data.learn",
  "data.distill-api",
  "data.fact-check",
  "system.files",
  "studio.clipboard",
  "system.clipboard",
  "system.memory",
  "system.shell",
  "system.elevation",
  "code.execute",
  "runtime.sandbox",
  "runtime.vm",
  "code.assembly",
  "task.attachments",
  "maps.search",
  "maps.display",
  "rag",
  "web.search",
  "web.fetch",
  "browser.automation",
  "device.input",
  "modality.imagine",
  "brain.history",
  "brain.weights",
  "brain.substrate",
  "agent.fork",
  "source.self-modify"
].map((toolId) => ({
  toolId,
label: toolId === "rag" ? "RAG" : toolId === "studio.voice-transcript" ? "Save voice transcript" : toolId === "studio.configure" ? "Omni interface settings" : toolId === "brain.weights" ? "Weight editing" : toolId === "integration.calendar" ? "Calendars" : toolId === "utility.calculate" ? "Calculator" : toolId === "utility.convert" ? "Unit & time conversions" : toolId === "system.time" ? "Date & time" : toolId === "studio.schedule" ? "Reminders & timers" : toolId === "studio.tools" ? "Tool maker" : toolId === "studio.stopwatch" ? "Stopwatch & laps" : toolId === "system.location" ? "Location / GPS" : toolId === "user.info" ? "About you" : toolId === "user.vault" ? "Linked Obsidian vault" : toolId === "system.elevation" ? "Administrator access" : toolId === "adobe.document" ? "Adobe PDF documents" : toolId === "adobe.creative-cloud" ? "Adobe Creative Cloud" : toolId
    .split(".")
    .map((part) => `${part.slice(0, 1).toUpperCase()}${part.slice(1)}`)
    .join(" "),
  level:
    toolId === "browser.automation" || toolId === "source.self-modify" || toolId === "system.memory" || toolId === "system.clipboard" || toolId === "system.elevation"
      ? ("off" as const)
      : toolId === "brain.weights" || toolId === "modality.imagine" || toolId === "brain.history" || toolId === "task.attachments" || toolId === "studio.artifact" || toolId === "studio.clipboard" || toolId === "studio.voice-transcript" || toolId === "studio.side-chat"
        ? ("auto" as const)
        : ("ask" as const),
  updatedAt: new Date(0).toISOString()
}));

function clone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

async function assertFileContainsValidJsonText(path: string, label: string): Promise<void> {
  const decoder = new TextDecoder("utf-8", { fatal: true });
  for await (const chunk of createReadStream(path)) {
    let text: string;
    try {
      text = decoder.decode(chunk as Buffer, { stream: true });
    } catch {
      throw new Error(`${label} is not valid UTF-8 text and cannot be safely exported.`);
    }
    if (text.includes("\0")) {
      throw new Error(`${label} is not valid JSON text and cannot be safely exported.`);
    }
  }
  try {
    decoder.decode();
  } catch {
    throw new Error(`${label} is not valid UTF-8 text and cannot be safely exported.`);
  }
}

function sha256(value: string | Buffer): string {
  return createHash("sha256").update(value).digest("hex");
}

async function fileSha256(path: string, signal?: AbortSignal): Promise<string> {
  signal?.throwIfAborted();
  const digest = createHash("sha256");
  await new Promise<void>((resolveHash, rejectHash) => {
    const stream = createReadStream(path);
    const abort = (): void => {
      const error = new Error("Recovery-point hashing was cancelled.");
      error.name = "AbortError";
      stream.destroy(error);
    };
    const cleanup = (): void => signal?.removeEventListener("abort", abort);
    stream.on("data", (chunk) => digest.update(chunk));
    stream.once("error", (error) => {
      cleanup();
      rejectHash(error);
    });
    stream.once("end", () => {
      cleanup();
      resolveHash();
    });
    signal?.addEventListener("abort", abort, { once: true });
    if (signal?.aborted) abort();
  });
  return digest.digest("hex");
}

function validEmptySafetensors(note: string): Uint8Array {
  const header = Buffer.from(
    JSON.stringify({ __metadata__: { format: "omni-empty", note } }).padEnd(256, " "),
    "utf8"
  );
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(header.byteLength));
  return new Uint8Array(Buffer.concat([prefix, header]));
}

function safeZipPath(path: string): boolean {
  if (
    !path ||
    path.includes("\0") ||
    path.includes("\\") ||
    path.startsWith("/") ||
    /^[a-zA-Z]:/.test(path)
  ) {
    return false;
  }
  const parts = path.split("/");
  return parts.every((part) => part !== "" && part !== "." && part !== "..");
}

function assertAllowedBundlePath(path: string): void {
  if (!safeZipPath(path)) throw new Error(`Unsafe path in .omni bundle: ${path}`);
  if (
    /\.(?:exe|dll|com|bat|cmd|ps1|msi|scr|js|jse|vbs|vbe|wsf|wsh|lnk|app|dylib|so|pyc)$/i.test(path)
  ) {
    throw new Error(`Executable content is not allowed in .omni bundles: ${path}`);
  }
}

function parseChecksumFile(value: string): Map<string, string> {
  const checksums = new Map<string, string>();
  for (const line of value.split(/\r?\n/)) {
    if (!line.trim()) continue;
    const match = /^([a-f0-9]{64})  ([^\r\n]+)$/i.exec(line);
    if (!match?.[1] || !match[2]) throw new Error("checksums.sha256 has an invalid record.");
    assertAllowedBundlePath(match[2]);
    if (checksums.has(match[2])) throw new Error(`Duplicate checksum for ${match[2]}.`);
    checksums.set(match[2], match[1].toLocaleLowerCase());
  }
  return checksums;
}

function archiveRecord(raw: Buffer, path: string): Record<string, unknown> {
  try {
    const text = new TextDecoder("utf-8", { fatal: true }).decode(raw);
    rewriteNativeJsonValues(text, new Map()); // Reject duplicate identity and receipt keys.
    const value: unknown = JSON.parse(text);
    if (isRecord(value)) return value;
  } catch { /* Report the member, never its private contents. */ }
  throw new Error(`${path} is missing or invalid.`);
}

function archiveHeader(raw: Buffer, initializing?: boolean) {
  const manifestValue = archiveRecord(raw, "manifest.json");
  const bundleVersion = assertOmniBundleFeatures(manifestValue);
  if (manifestValue.releaseFormat !== STABLE_RELEASE_FORMAT)
    throw new Error("Unsupported or beta .omni neural release; supported stable native state is required.");
  const connectedMini = (manifestValue.requiredFeatures as string[] | undefined)?.includes(NATIVE_CONNECTED_MINI_GRAPH_REQUIRED_FEATURE);
  if (connectedMini && initializing)
    throw new Error("An archived connected Mini is already learned and cannot be adopted as fresh training material.");
  return { manifestValue, bundleVersion, connectedMini };
}

/** A consistent private snapshot includes committed WAL rows, never sidecars. */
async function snapshotSavedSqlite(
  source: string,
  destination: string,
  operation?: BrainStorageOperationHooks
): Promise<void> {
  const info = await lstat(source);
  const wal = await lstat(`${source}-wal`).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return undefined;
    throw error;
  });
  if (!info.isFile() || info.isSymbolicLink() ||
    (wal && (!wal.isFile() || wal.isSymbolicLink()))) {
    throw new Error("Saved SQLite state is not a safe regular file.");
  }
  const bytes = info.size + (wal?.size ?? 0);
  if (!Number.isSafeInteger(bytes)) throw new Error("Saved SQLite state is too large.");
  operation?.signal.throwIfAborted();
  // Both disk guards measure the destination filesystem. The private export
  // directory can be new; create only its empty parent before statfs, never
  // the SQLite payload before either admission succeeds.
  await mkdir(dirname(destination), { recursive: true });
  operation?.signal.throwIfAborted();
  await operation?.checkDisk(dirname(destination), bytes);
  await ensureDiskReserve(dirname(destination), bytes);
  await snapshotMutableSqliteIsolated(source, destination);
  operation?.signal.throwIfAborted();
}

function validateSavedWorkingPages(path: string | undefined, state: unknown): void {
  if (!isRecord(state)) throw new Error("Saved working-memory state is invalid.");
  const checkpoint = state.paged_working_memory;
  const expected = checkpoint === undefined ? undefined : checkpoint;
  const shape = emptyPortableWorkingMemoryCheckpoint();
  if (expected !== undefined && (!isRecord(expected) ||
    Object.keys(expected).length !== Object.keys(shape).length ||
    expected.format !== shape.format || expected.formatVersion !== 1 ||
    !Number.isSafeInteger(expected.count) || Number(expected.count) < 0 ||
    !Number.isSafeInteger(expected.highWaterId) || Number(expected.highWaterId) < 0 ||
    typeof expected.contentSha256 !== "string" || !/^[a-f0-9]{64}$/.test(expected.contentSha256) ||
    ["temporary", "runtimeReadable", "learningReadable", "pageInSupported"].some(
      (key) => expected[key] !== true
    ))) throw new Error("Saved working-memory checkpoint is invalid.");
  if (!path) {
    if (expected !== undefined && canonicalJson(expected) !== canonicalJson(shape)) {
      throw new Error("Saved working-memory pages are missing from the bundle.");
    }
    return;
  }
  const database = new DatabaseSync(sqliteFilename(path), { readOnly: true });
  try {
    const quick = database.prepare("PRAGMA quick_check").get();
    const table = database.prepare("SELECT type FROM sqlite_master WHERE name='working_pages'").get();
    if (quick?.quick_check !== "ok" || table?.type !== "table") {
      throw new Error("Saved working-memory SQLite integrity failed.");
    }
    validatePortableWorkingActivity(database);
    const dtypeBytes: Record<string, number> = {
      "torch.bool": 1, "torch.uint8": 1, "torch.int8": 1,
      "torch.int16": 2, "torch.int32": 4, "torch.int64": 8,
      "torch.float16": 2, "torch.bfloat16": 2, "torch.float32": 4, "torch.float64": 8
    };
    const digest = createHash("sha256");
    let count = 0;
    let highWater = 0;
    let previous = 0;
    for (const row of database.prepare("SELECT * FROM working_pages ORDER BY sequence").iterate()) {
      const sequence = Number(row.sequence);
      const dtype = String(row.dtype);
      const payload = row.payload;
      const tensorShape = JSON.parse(String(row.shape_json)) as unknown;
      const metadata = JSON.parse(String(row.metadata_json)) as unknown;
      if (!Number.isSafeInteger(sequence) || sequence <= previous ||
        typeof row.page_id !== "string" || !/^[\x20-\x7e]+$/.test(row.page_id) ||
        typeof row.assembly_id !== "string" || !isRecord(metadata) ||
        (metadata.assemblyId !== undefined && metadata.assemblyId !== row.assembly_id) ||
        !Array.isArray(tensorShape) || tensorShape.length === 0 ||
        tensorShape.some((dimension) => !Number.isSafeInteger(dimension) || dimension < 0) ||
        !Object.hasOwn(dtypeBytes, dtype) || !(payload instanceof Uint8Array) ||
        !Number.isFinite(row.updated_at)) {
        throw new Error("Saved working-memory page schema is invalid.");
      }
      validatePortableWorkingActivityMetadata(metadata);
      const bytes = tensorShape.reduce((total: number, dimension: number) => total * dimension, 1) * dtypeBytes[dtype]!;
      const checksum = createHash("sha256").update(dtype).update("\0")
        .update(`[${tensorShape.join(", ")}]`).update("\0").update(payload).digest("hex");
      if (!Number.isSafeInteger(bytes) || bytes !== payload.byteLength || row.sha256 !== checksum) {
        throw new Error("Saved working-memory tensor checksum failed.");
      }
      if (!isRecord(expected) || sequence <= Number(expected.highWaterId)) {
        digest.update(String(sequence)).update("\0").update(row.page_id).update("\0")
          .update(checksum).update("\n");
        count += 1;
        highWater = sequence;
      }
      previous = sequence;
    }
    if (isRecord(expected) && (count !== expected.count || highWater !== expected.highWaterId ||
      digest.digest("hex") !== expected.contentSha256)) {
      throw new Error("Saved working-memory checkpoint checksum failed.");
    }
  } finally {
    database.close();
  }
}

function rekeyNeuralConversationLedger(path: string, brainId: string): void {
  const database = new DatabaseSync(sqliteFilename(path));
  try {
    database.prepare("UPDATE meta SET value=? WHERE key='brain_id'").run(brainId);
  } finally {
    database.close();
  }
}

function assertSafeTensors(contents: Uint8Array, label: string): void {
  const buffer = Buffer.from(contents.buffer, contents.byteOffset, contents.byteLength);
  if (buffer.byteLength < 10) throw new Error(`${label} is not a valid safetensors file.`);
  const headerLength = Number(buffer.readBigUInt64LE(0));
  if (
    !Number.isSafeInteger(headerLength) ||
    headerLength < 2 ||
    headerLength > buffer.byteLength - 8
  ) {
    throw new Error(`${label} has an invalid safetensors header length.`);
  }
  let header: unknown;
  try {
    header = JSON.parse(
      buffer
        .subarray(8, 8 + headerLength)
        .toString("utf8")
        .trim()
    );
  } catch {
    throw new Error(`${label} has an invalid safetensors JSON header.`);
  }
  if (!isRecord(header)) throw new Error(`${label} has an invalid safetensors header.`);
  const dataBytes = buffer.byteLength - 8 - headerLength;
  for (const [name, descriptor] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    if (!isRecord(descriptor) || !Array.isArray(descriptor.data_offsets)) {
      throw new Error(`${label} contains an invalid tensor descriptor.`);
    }
    const offsets = descriptor.data_offsets;
    if (
      offsets.length !== 2 ||
      !offsets.every((offset) => typeof offset === "number" && Number.isSafeInteger(offset)) ||
      (offsets[0] as number) < 0 ||
      (offsets[1] as number) < (offsets[0] as number) ||
      (offsets[1] as number) > dataBytes
    ) {
      throw new Error(`${label} contains out-of-bounds tensor data.`);
    }
  }
}

async function assertSafeTensorsFile(path: string, label: string): Promise<void> {
  const info = await stat(path);
  if (!info.isFile() || info.size < 10) {
    throw new Error(`${label} is not a valid safetensors file.`);
  }
  const handle = await open(path, "r");
  try {
    const prefix = Buffer.alloc(8);
    const prefixRead = await handle.read(prefix, 0, prefix.byteLength, 0);
    if (prefixRead.bytesRead !== prefix.byteLength) {
      throw new Error(`${label} is not a valid safetensors file.`);
    }
    const headerLength = Number(prefix.readBigUInt64LE(0));
    if (!Number.isSafeInteger(headerLength) || headerLength < 2 || headerLength > info.size - 8) {
      throw new Error(`${label} has an invalid safetensors header length.`);
    }
    const headerBytes = Buffer.allocUnsafe(headerLength);
    let cursor = 0;
    while (cursor < headerLength) {
      const result = await handle.read(headerBytes, cursor, headerLength - cursor, 8 + cursor);
      if (result.bytesRead <= 0) {
        throw new Error(`${label} has a truncated safetensors header.`);
      }
      cursor += result.bytesRead;
    }
    let header: unknown;
    try {
      header = JSON.parse(headerBytes.toString("utf8").trim());
    } catch {
      throw new Error(`${label} has an invalid safetensors JSON header.`);
    }
    if (!isRecord(header)) throw new Error(`${label} has an invalid safetensors header.`);
    const dataBytes = info.size - 8 - headerLength;
    for (const [name, descriptor] of Object.entries(header)) {
      if (name === "__metadata__") continue;
      if (!isRecord(descriptor) || !Array.isArray(descriptor.data_offsets)) {
        throw new Error(`${label} contains an invalid tensor descriptor.`);
      }
      const offsets = descriptor.data_offsets;
      if (
        offsets.length !== 2 ||
        !offsets.every((offset) => typeof offset === "number" && Number.isSafeInteger(offset)) ||
        (offsets[0] as number) < 0 ||
        (offsets[1] as number) < (offsets[0] as number) ||
        (offsets[1] as number) > dataBytes
      ) {
        throw new Error(`${label} contains out-of-bounds tensor data.`);
      }
    }
  } finally {
    await handle.close();
  }
}

function canonicalJson(value: unknown): string {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  return `{${Object.entries(value as Record<string, unknown>)
    // Python's json.dumps(sort_keys=True) compares Unicode code points.
    // localeCompare is locale-sensitive (and orders "+1" after "-1" on
    // some hosts), which would reject the worker's canonical manifests.
    .sort(([left], [right]) => (left < right ? -1 : left > right ? 1 : 0))
    .map(([key, entry]) => `${JSON.stringify(key)}:${canonicalJson(entry)}`)
    .join(",")}}`;
}

function normalizeCanonicalJsonNumbers(value: string): string {
  let normalized = "";
  let inString = false;
  let escaped = false;
  for (let index = 0; index < value.length;) {
    const character = value[index]!;
    if (inString) {
      normalized += character;
      index += 1;
      if (escaped) escaped = false;
      else if (character === "\\") escaped = true;
      else if (character === '"') inString = false;
      continue;
    }
    if (character === '"') {
      inString = true;
      normalized += character;
      index += 1;
      continue;
    }
    if (character === "-" || /[0-9]/.test(character)) {
      const token = value
        .slice(index)
        .match(/^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/)?.[0];
      if (!token) throw new Error("Canonical JSON contains an invalid number.");
      const number = Number(token);
      if (!Number.isFinite(number)) {
        throw new Error("Canonical JSON contains a non-finite number.");
      }
      normalized += JSON.stringify(number);
      index += token.length;
      continue;
    }
    normalized += character;
    index += 1;
  }
  return normalized;
}

function canonicalManifestContentBytes(
  manifestText: string,
  claimedContentHash: string
): Buffer {
  const field = `"contentSha256":${JSON.stringify(claimedContentHash)}`;
  const fieldStart = manifestText.indexOf(field);
  if (fieldStart < 0 || manifestText.indexOf(field, fieldStart + field.length) >= 0) {
    throw new Error("Canonical manifest content checksum field is ambiguous.");
  }
  let start = fieldStart;
  let end = fieldStart + field.length;
  if (manifestText[end] === ",") end += 1;
  else if (manifestText[start - 1] === ",") start -= 1;
  else throw new Error("Canonical manifest content checksum field is malformed.");
  return Buffer.from(manifestText.slice(0, start) + manifestText.slice(end), "utf8");
}

function safeSubstrateRelativePath(path: string): string {
  if (
    path !== "manifest.json" &&
    !/^generations\/[a-f0-9]{64}\/manifest\.json$/.test(path) &&
    !/^blobs\/[a-f0-9]{64}\.(?:json|safetensors)$/.test(path)
  ) {
    throw new Error("Neural substrate manifest contains an unsupported path.");
  }
  assertSafeArchivePath(path);
  return path;
}

interface SubstrateSnapshot {
  pointer: Record<string, unknown>;
  sources: StreamingZipSource[];
  relativePaths: Set<string>;
}

async function assertSubstrateSnapshotJsonText(
  snapshot: SubstrateSnapshot | undefined,
  signal?: AbortSignal
): Promise<void> {
  for (const source of snapshot?.sources ?? []) {
    if (!source.name.endsWith(".json")) continue;
    signal?.throwIfAborted();
    // Archive names are assembled only from fixed prefixes and validated
    // content-addressed paths. Never include the source JSON in diagnostics.
    const label = `Neural substrate shard ${source.name}`;
    if (source.sourcePath) {
      await assertFileContainsValidJsonText(source.sourcePath, label);
      continue;
    }
    if (source.contents === undefined) {
      throw new Error(`${label} is empty and cannot be safely exported.`);
    }
    let text: string;
    try {
      text = new TextDecoder("utf-8", { fatal: true }).decode(source.contents);
    } catch {
      throw new Error(`${label} is not valid UTF-8 text and cannot be safely exported.`);
    }
    if (text.includes("\0")) {
      throw new Error(`${label} is not valid JSON text and cannot be safely exported.`);
    }
  }
}

function persistedSubstrateCounts(value: unknown): PersistedSubstrateOverview["totals"] {
  if (!isRecord(value)) {
    throw new Error("Persisted neural substrate counts are invalid.");
  }
  const count = (field: "neurons" | "assemblies" | "synapses"): number => {
    const candidate = value[field];
    if (!Number.isSafeInteger(candidate) || Number(candidate) < 0) {
      throw new Error("Persisted neural substrate counts are invalid.");
    }
    return Number(candidate);
  };
  return {
    neurons: count("neurons"),
    assemblies: count("assemblies"),
    synapses: count("synapses")
  };
}

function persistedParameterAccounting(
  value: unknown,
  substrateSynapses: number
): NeuralParameterAccounting | undefined {
  if (!isRecord(value)) return undefined;
  const fields = [
    "mutableDenseParameters",
    "substrateDynamicSparseSynapses",
    "dynamicSparseSynapses",
    "totalNeuralParameters"
  ] as const;
  if (
    fields.some(
      (field) =>
        !Number.isSafeInteger(value[field]) || Number(value[field]) < 0
    ) ||
    ["foundationEffectiveParameters", "sequenceDynamicSparseSynapses", "fixedSequenceStatisticalCapacity"]
      .some((field) => Object.hasOwn(value, field)) ||
    typeof value.countingRule !== "string" ||
    !value.countingRule.trim() ||
    value.countingRule.includes("\0") ||
    value.countingRule.length > 512
  ) {
    throw new Error("Persisted neural parameter accounting is invalid.");
  }
  const mutableDenseParameters = Number(value.mutableDenseParameters);
  const substrateDynamicSparseSynapses = Number(value.substrateDynamicSparseSynapses);
  const dynamicSparseSynapses = Number(value.dynamicSparseSynapses);
  const totalNeuralParameters = Number(value.totalNeuralParameters);
  const substrateVectorParameters = value.substrateVectorParameters === undefined
    ? 0 : Number(value.substrateVectorParameters);
  if (
    (value.substrateVectorParameters !== undefined &&
      (!Number.isSafeInteger(value.substrateVectorParameters) || substrateVectorParameters < 0)) ||
    substrateDynamicSparseSynapses !== substrateSynapses ||
    dynamicSparseSynapses !== substrateSynapses ||
    mutableDenseParameters + substrateVectorParameters + dynamicSparseSynapses !== totalNeuralParameters
  ) {
    throw new Error("Persisted neural parameter accounting is invalid.");
  }
  return {
    mutableDenseParameters: Number(value.mutableDenseParameters),
    ...(value.substrateVectorParameters === undefined ? {} : { substrateVectorParameters }),
    substrateDynamicSparseSynapses,
    dynamicSparseSynapses,
    totalNeuralParameters,
    countingRule: value.countingRule.trim()
  };
}

/** Native worker measurement bound to the current committed checkpoint.
 * This validates metadata/manifests, not an advertised architecture size or a
 * new model run. It never loads tensors or independently recounts their bytes.
 */
export async function readCommittedVoiceParameterEvidence(
  engineDirectory: string, expectedBrainId: string
): Promise<NativeVoiceParameterEvidence> {
  const path = join(engineDirectory, "brain.json"), before = await lstat(path, { bigint: true });
  if (!before.isFile() || before.isSymbolicLink()) throw new Error("Native accounting metadata is not a regular file.");
  const bytes = Number(before.size), need = bytes * 12;
  if (!Number.isSafeInteger(need) || need > freemem() ||
      need > getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) throw new Error("Native accounting metadata awaits available transfer RAM.");
  const payload = await readFile(path), metadata: unknown = JSON.parse(payload.toString("utf8"));
  let inspectedBytes = bytes;
  const boundedRegular = async (source: string): Promise<Buffer> => {
    const info = await lstat(source);
    if (!info.isFile() || info.isSymbolicLink()) throw new Error("Native accounting manifest is not a regular managed file.");
    inspectedBytes += info.size;
    const needed = inspectedBytes * 12;
    if (!Number.isSafeInteger(needed) || needed > freemem() ||
        needed > getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) throw new Error("Native accounting manifest awaits physical transfer RAM.");
    return readFile(source);
  };
  if (!isRecord(metadata) || metadata.brain_id !== expectedBrainId || metadata.release_format !== STABLE_RELEASE_FORMAT ||
      !isRecord(metadata.config) || metadata.config.origin_kind !== "ground-up" ||
      ["foundation_model_id", "foundationModelId"].some(key => Object.hasOwn(metadata.config as object, key)) ||
      Object.hasOwn(metadata, "neural_sequence_memory")) throw new Error("Native accounting does not belong to a supported committed instance.");
  const card = isRecord(metadata.runtime_card) ? metadata.runtime_card : undefined;
  const workspace = card && isRecord(card.workspace) ? card.workspace : undefined;
  const accounting = card && isRecord(card.parameterAccounting) ? card.parameterAccounting : undefined;
  if (isRecord(metadata.mutable_state) && metadata.mutable_state.format === "omni-ultra-native-neural-component") {
    const { readUltraVoiceParameterEvidence } = await import("./ultraInspectionSource");
    return readUltraVoiceParameterEvidence(engineDirectory, expectedBrainId, metadata);
  }
  const mutable = isRecord(metadata.mutable_state) ? metadata.mutable_state : undefined;
  const substrate = isRecord(metadata.substrate) && isRecord(metadata.substrate.persistence) ? metadata.substrate.persistence : undefined;
  const sha = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
  const count = (value: unknown): value is number => Number.isSafeInteger(value) && Number(value) >= 0;
  if (!accounting || !workspace || workspace.brainId !== expectedBrainId ||
      typeof workspace.queriedAt !== "string" || !Number.isFinite(Date.parse(workspace.queriedAt)) ||
      !mutable || !substrate || !sha(substrate.activeGeneration) || substrate.contentSha256 !== substrate.activeGeneration ||
      !sha(substrate.generationManifestSha256) || substrate.generationManifest !== `generations/${substrate.activeGeneration}/manifest.json` ||
      substrate.format !== SUBSTRATE_STORE_FORMAT || substrate.formatVersion !== 3 ||
      !["mutableDenseParameters", "substrateVectorParameters", "dynamicSparseSynapses", "substrateDynamicSparseSynapses", "totalNeuralParameters"].every(key => count(accounting[key])) ||
      ["foundationEffectiveParameters", "sequenceDynamicSparseSynapses", "fixedSequenceStatisticalCapacity"].some(key => Object.hasOwn(accounting, key)) ||
      accounting.dynamicSparseSynapses !== accounting.substrateDynamicSparseSynapses ||
      Number(accounting.mutableDenseParameters) + Number(accounting.substrateVectorParameters) + Number(accounting.dynamicSparseSynapses) !== accounting.totalNeuralParameters ||
      typeof accounting.countingRule !== "string" || !accounting.countingRule.trim() || accounting.countingRule.length > 512 || accounting.countingRule.includes("\0")) {
    throw new Error("Committed native logical parameter accounting is unavailable or inconsistent.");
  }
  const stateRelative = safeMutableStateRelativePath(String(mutable.generationManifest ?? ""));
  const stateBytes = await boundedRegular(join(engineDirectory, "state", ...stateRelative.split("/")));
  if (sha256(stateBytes) !== mutable.generationManifestSha256) throw new Error("Native accounting mutable manifest checksum failed.");
  const state: unknown = JSON.parse(stateBytes.toString("utf8"));
  validateMutableGeneration(mutable, state, stateBytes.toString("utf8"));
  if (!isRecord(state) || !isRecord(state.metadata) || !sha(state.metadata.parameterChecksum) ||
      state.metadata.substrateContentSha256 !== substrate.activeGeneration) throw new Error("Native accounting lost its joint learned-generation binding.");
  const substrateBytes = await boundedRegular(join(engineDirectory, "substrate", ...String(substrate.generationManifest).split("/")));
  if (sha256(substrateBytes) !== substrate.generationManifestSha256) throw new Error("Native accounting substrate manifest checksum failed.");
  const generation: unknown = JSON.parse(substrateBytes.toString("utf8"));
  if (!isRecord(generation) || generation.format !== SUBSTRATE_STORE_FORMAT || generation.formatVersion !== 3 ||
      generation.schema !== "neural-substrate-2" || generation.contentSha256 !== substrate.activeGeneration ||
      !isRecord(generation.counts) || !["neurons", "assemblies", "synapses"].every(key => count((generation.counts as Record<string, unknown>)[key])) ||
      !Array.isArray(generation.shards) || generation.shards.length !== substrate.shardCount ||
      canonicalJson(generation.counts) !== canonicalJson(substrate.counts)) throw new Error("Native accounting substrate generation differs from its checkpoint.");
  const totals = { neurons: 0, assemblies: 0, synapses: 0 };
  for (const shard of generation.shards) {
    if (!isRecord(shard) || !["neurons", "assemblies", "synapses"].includes(String(shard.kind)) ||
        typeof shard.bucket !== "string" || !/^[a-f0-9]$/.test(shard.bucket) || !count(shard.part) || !count(shard.count)) {
      throw new Error("Native accounting source shard table is invalid.");
    }
    totals[shard.kind as keyof typeof totals] += Number(shard.count);
    if (!count(totals[shard.kind as keyof typeof totals])) throw new Error("Native accounting source count overflowed.");
  }
  if (canonicalJson(totals) !== canonicalJson(generation.counts)) throw new Error("Native accounting source shard coverage is inconsistent.");
  const body = { ...generation }; delete body.contentSha256;
  if (sha256(canonicalJson(body)) !== substrate.activeGeneration) throw new Error("Native accounting substrate content checksum failed.");
  const rootSynapses = Number(generation.counts.synapses), dynamic = Number(accounting.dynamicSparseSynapses);
  // A connected brain measures all distinct regional memories once. Do not
  // mistake the outer root's graph cardinality for the complete joined count.
  if (metadata.connected_regions ? dynamic < rootSynapses : dynamic !== rootSynapses) throw new Error("Native accounting sparse contacts disagree with the committed source.");
  for (const [store, embedded] of [["state", mutable], ["substrate", substrate]] as const) {
    const pointer = JSON.parse((await boundedRegular(join(engineDirectory, store, "manifest.json"))).toString("utf8"));
    if (canonicalJson(pointer) !== canonicalJson(embedded)) throw new Error("Native accounting checkpoint is still publishing; no route was assumed.");
  }
  const after = await lstat(path, { bigint: true });
  if (["dev", "ino", "size", "mtimeNs", "ctimeNs"].some(key => before[key as keyof typeof before] !== after[key as keyof typeof after])) {
    throw new Error("Native accounting changed during inspection; no route was assumed.");
  }
  return { source: "committed-native-parameter-accounting", totalNeuralParameters: Number(accounting.totalNeuralParameters),
    countingRule: accounting.countingRule, metadataSha256: sha256(payload), substrateGenerationSha256: substrate.activeGeneration,
    mutableGenerationSha256: String(mutable.activeGeneration), parameterChecksum: state.metadata.parameterChecksum,
    measuredAt: workspace.queriedAt };
}

async function readPersistedSubstrateOverview(
  engineDirectory: string,
  expectedBrainId: string
): Promise<PersistedSubstrateOverview | undefined> {
  const metadataPath = join(engineDirectory, "brain.json");
  try {
    const metadataInfo = await lstat(metadataPath);
    if (!metadataInfo.isFile() || metadataInfo.isSymbolicLink()) {
      throw new Error("Persisted neural engine metadata is not a safe regular file.");
    }
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw error;
  }
  const metadata = JSON.parse(await readFile(metadataPath, "utf8")) as unknown;
  if (!isRecord(metadata) || metadata.brain_id !== expectedBrainId) {
    throw new Error("Persisted neural engine metadata belongs to another brain.");
  }
  const substrate = isRecord(metadata.substrate) ? metadata.substrate : undefined;
  const embedded = substrate && isRecord(substrate.persistence)
    ? substrate.persistence
    : undefined;
  if (!embedded) return undefined;
  if (embedded.format === "omni-ultra-native-memory-component") {
    const { readUltraSubstrateOverview } = await import("./ultraInspectionSource");
    return readUltraSubstrateOverview(engineDirectory, expectedBrainId, metadata);
  }
  if (
    embedded.format !== SUBSTRATE_STORE_FORMAT ||
    !READABLE_SUBSTRATE_STORE_VERSIONS.has(embedded.formatVersion as number) ||
    typeof embedded.activeGeneration !== "string" ||
    !/^[a-f0-9]{64}$/.test(embedded.activeGeneration) ||
    embedded.contentSha256 !== embedded.activeGeneration ||
    typeof embedded.generationManifestSha256 !== "string" ||
    !/^[a-f0-9]{64}$/.test(embedded.generationManifestSha256) ||
    embedded.generationManifest !==
      `generations/${embedded.activeGeneration}/manifest.json` ||
    !Number.isSafeInteger(embedded.shardCount) ||
    Number(embedded.shardCount) < 0
  ) {
    throw new Error("Persisted neural substrate pointer is invalid.");
  }
  const totals = persistedSubstrateCounts(embedded.counts);
  const store = join(engineDirectory, "substrate");
  const pointerPath = join(store, "manifest.json");
  const pointerInfo = await lstat(pointerPath);
  if (!pointerInfo.isFile() || pointerInfo.isSymbolicLink()) {
    throw new Error("Persisted neural substrate pointer is not a safe regular file.");
  }
  const pointer = JSON.parse(await readFile(pointerPath, "utf8")) as unknown;
  if (!isRecord(pointer) || canonicalJson(pointer) !== canonicalJson(embedded)) {
    throw new Error("Persisted neural substrate pointer does not match engine state.");
  }
  const generationPath = join(
    store,
    "generations",
    embedded.activeGeneration,
    "manifest.json"
  );
  const generationInfo = await lstat(generationPath);
  if (!generationInfo.isFile() || generationInfo.isSymbolicLink()) {
    throw new Error(
      "Persisted neural substrate generation is not a safe regular file."
    );
  }
  const generationBytes = await readFile(generationPath);
  if (sha256(generationBytes) !== embedded.generationManifestSha256) {
    throw new Error("Persisted neural substrate generation checksum failed.");
  }
  const generation = JSON.parse(generationBytes.toString("utf8")) as unknown;
  if (
    !isRecord(generation) ||
    generation.format !== SUBSTRATE_STORE_FORMAT ||
    generation.formatVersion !== embedded.formatVersion ||
    (generation.formatVersion === 3 && generation.schema !== "neural-substrate-2") ||
    generation.contentSha256 !== embedded.activeGeneration ||
    !Array.isArray(generation.shards) ||
    generation.shards.length !== embedded.shardCount ||
    canonicalJson(persistedSubstrateCounts(generation.counts)) !==
      canonicalJson(totals)
  ) {
    throw new Error("Persisted neural substrate generation is incompatible.");
  }
  const summed = { neurons: 0, assemblies: 0, synapses: 0 };
  for (const shard of generation.shards) {
    if (
      !isRecord(shard) ||
      !["neurons", "assemblies", "synapses"].includes(String(shard.kind)) ||
      typeof shard.bucket !== "string" ||
      !/^[a-f0-9]$/.test(shard.bucket) ||
      !Number.isSafeInteger(shard.part) ||
      Number(shard.part) < 0 ||
      !Number.isSafeInteger(shard.count) ||
      Number(shard.count) < 0
    ) {
      throw new Error("Persisted neural substrate shard table is invalid.");
    }
    summed[shard.kind as keyof typeof summed] += Number(shard.count);
    if (!Number.isSafeInteger(summed[shard.kind as keyof typeof summed])) {
      throw new Error("Persisted neural substrate counts exceed safe integers.");
    }
  }
  if (canonicalJson(summed) !== canonicalJson(totals)) {
    throw new Error("Persisted neural substrate shard totals are inconsistent.");
  }
  const generationBody = { ...generation };
  delete generationBody.contentSha256;
  if (sha256(canonicalJson(generationBody)) !== generation.contentSha256) {
    throw new Error("Persisted neural substrate content checksum failed.");
  }
  const runtimeCard = isRecord(metadata.runtime_card)
    ? metadata.runtime_card
    : undefined;
  if (Object.hasOwn(metadata, "neural_sequence_memory")) {
    throw new Error("Persisted legacy sequence memory is not part of native OmniCortex state.");
  }
  const parameterAccounting = persistedParameterAccounting(
    runtimeCard?.parameterAccounting,
    totals.synapses
  );
  return {
    brainId: expectedBrainId,
    revision: embedded.activeGeneration,
    source: "validated-persisted-substrate",
    totals,
    ...(parameterAccounting ? { parameterAccounting } : {})
  };
}

async function collectSubstrateSnapshot(
  engineDirectory: string,
  archivePrefix: string,
  engineMetadata: unknown,
  signal?: AbortSignal,
  onBoundary?: (filesInspected: number) => Promise<void>
): Promise<SubstrateSnapshot | undefined> {
  signal?.throwIfAborted();
  if (!isRecord(engineMetadata) || !isRecord(engineMetadata.substrate)) return undefined;
  const embedded = engineMetadata.substrate.persistence;
  if (!isRecord(embedded)) return undefined;
  const store = join(engineDirectory, "substrate");
  // Engine metadata is the commit record. The root pointer may legitimately
  // name an orphaned newer generation after a process interruption, so export
  // follows the embedded record and synthesizes the matching portable pointer.
  if (
    embedded.format !== SUBSTRATE_STORE_FORMAT ||
    !READABLE_SUBSTRATE_STORE_VERSIONS.has(embedded.formatVersion as number) ||
    typeof embedded.generationManifest !== "string" ||
    typeof embedded.generationManifestSha256 !== "string" ||
    !/^[a-f0-9]{64}$/.test(embedded.generationManifestSha256)
  ) {
    throw new Error("Neural substrate pointer is invalid.");
  }
  const generationRelative = safeSubstrateRelativePath(embedded.generationManifest);
  if (!generationRelative.startsWith("generations/")) {
    throw new Error("Neural substrate generation path is invalid.");
  }
  const generationPath = join(store, ...generationRelative.split("/"));
  const generationBytes = await readFile(generationPath);
  if (sha256(generationBytes) !== embedded.generationManifestSha256) {
    throw new Error("Neural substrate generation manifest checksum failed.");
  }
  let generation: unknown;
  try {
    generation = JSON.parse(generationBytes.toString("utf8"));
  } catch {
    throw new Error("Neural substrate generation manifest is invalid.");
  }
  if (
    !isRecord(generation) ||
    generation.format !== SUBSTRATE_STORE_FORMAT ||
    generation.formatVersion !== embedded.formatVersion ||
    (generation.formatVersion === 3 && generation.schema !== "neural-substrate-2") ||
    !Array.isArray(generation.shards) ||
    typeof generation.contentSha256 !== "string" ||
    generation.contentSha256 !== embedded.activeGeneration ||
    embedded.contentSha256 !== embedded.activeGeneration ||
    !isRecord(embedded.counts) ||
    !isRecord(generation.counts) ||
    embedded.shardCount !== generation.shards.length ||
    canonicalJson(embedded.counts) !== canonicalJson(generation.counts)
  ) {
    throw new Error("Neural substrate generation manifest is incompatible.");
  }
  const content = { ...generation };
  delete content.contentSha256;
  if (sha256(canonicalJson(content)) !== generation.contentSha256) {
    throw new Error("Neural substrate generation content checksum failed.");
  }

  const declared = new Map<string, { sha256: string; bytes: number }>();
  for (const shard of generation.shards) {
    if (
      !isRecord(shard) ||
      !["neurons", "assemblies", "synapses"].includes(String(shard.kind)) ||
      typeof shard.bucket !== "string" ||
      !/^[a-f0-9]$/.test(shard.bucket) ||
      typeof shard.part !== "number" ||
      !Number.isSafeInteger(shard.part) ||
      shard.part < 0 ||
      typeof shard.count !== "number" ||
      !Number.isSafeInteger(shard.count) ||
      shard.count < 0
    ) {
      throw new Error("Neural substrate generation contains an invalid shard record.");
    }
    for (const key of ["records", "tensors"] as const) {
      const descriptor = shard[key];
      if (key === "tensors" && descriptor === null) continue;
      if (
        !isRecord(descriptor) ||
        typeof descriptor.path !== "string" ||
        typeof descriptor.sha256 !== "string" ||
        !/^[a-f0-9]{64}$/.test(descriptor.sha256) ||
        typeof descriptor.bytes !== "number" ||
        !Number.isSafeInteger(descriptor.bytes) ||
        descriptor.bytes < 0
      ) {
        throw new Error("Neural substrate generation contains an invalid blob descriptor.");
      }
      const relative = safeSubstrateRelativePath(descriptor.path);
      if (
        !relative.startsWith("blobs/") ||
        basename(relative).split(".")[0] !== descriptor.sha256
      ) {
        throw new Error("Neural substrate blob is not content-addressed by its checksum.");
      }
      const prior = declared.get(relative);
      const normalized = {
        sha256: descriptor.sha256,
        bytes: descriptor.bytes
      };
      if (prior && canonicalJson(prior) !== canonicalJson(normalized)) {
        throw new Error("Neural substrate generation contains conflicting blob descriptors.");
      }
      declared.set(relative, normalized);
    }
  }
  const sources: StreamingZipSource[] = [
    {
      name: `${archivePrefix}/manifest.json`,
      contents: Buffer.from(canonicalJson(embedded), "utf8")
    },
    {
      name: `${archivePrefix}/${generationRelative}`,
      sourcePath: generationPath
    }
  ];
  const relativePaths = new Set<string>(["manifest.json", generationRelative]);
  let filesInspected = 0;
  for (const [relative, descriptor] of [...declared].sort(([left], [right]) =>
    left.localeCompare(right)
  )) {
    signal?.throwIfAborted();
    if (filesInspected % 64 === 0) await onBoundary?.(filesInspected);
    const sourcePath = join(store, ...relative.split("/"));
    const info = await lstat(sourcePath);
    if (
      !info.isFile() ||
      info.isSymbolicLink() ||
      info.size !== descriptor.bytes ||
      (await streamFileSha256(sourcePath)) !== descriptor.sha256
    ) {
      throw new Error(`Neural substrate blob checksum failed: ${relative}`);
    }
    if (relative.endsWith(".safetensors")) {
      await assertSafeTensorsFile(sourcePath, `substrate shard ${relative}`);
    }
    sources.push({ name: `${archivePrefix}/${relative}`, sourcePath });
    relativePaths.add(relative);
    filesInspected += 1;
  }
  signal?.throwIfAborted();
  return { pointer: embedded, sources, relativePaths };
}

async function validateExtractedSubstrateSnapshot(
  archive: ExtractedZipArchive,
  archivePrefix: string,
  engineMetadata: unknown
): Promise<Set<string>> {
  const matching = [...archive.entries.keys()].filter((name) =>
    name.startsWith(`${archivePrefix}/`)
  );
  if (!isRecord(engineMetadata) || !isRecord(engineMetadata.substrate)) {
    if (matching.length > 0) throw new Error("The bundle contains undeclared substrate shards.");
    return new Set();
  }
  const embedded = engineMetadata.substrate.persistence;
  if (!isRecord(embedded)) {
    if (matching.length > 0) throw new Error("The bundle contains undeclared substrate shards.");
    return new Set();
  }
  const pointerEntry = archive.entries.get(`${archivePrefix}/manifest.json`);
  if (!pointerEntry) throw new Error("The bundle is missing its substrate pointer.");
  const pointer = JSON.parse(await readFile(pointerEntry.path, "utf8")) as unknown;
  if (!isRecord(pointer) || canonicalJson(pointer) !== canonicalJson(embedded)) {
    throw new Error("The bundled substrate pointer does not match engine state.");
  }
  if (
    embedded.format !== SUBSTRATE_STORE_FORMAT ||
    !READABLE_SUBSTRATE_STORE_VERSIONS.has(embedded.formatVersion as number) ||
    typeof embedded.generationManifest !== "string" ||
    typeof embedded.generationManifestSha256 !== "string" ||
    !/^[a-f0-9]{64}$/.test(embedded.generationManifestSha256) ||
    typeof embedded.activeGeneration !== "string" ||
    !/^[a-f0-9]{64}$/.test(embedded.activeGeneration)
  ) {
    throw new Error("The bundled substrate pointer is invalid.");
  }
  const generationRelative = safeSubstrateRelativePath(String(embedded.generationManifest ?? ""));
  const generationEntry = archive.entries.get(`${archivePrefix}/${generationRelative}`);
  if (
    !generationEntry ||
    (await streamFileSha256(generationEntry.path)) !== embedded.generationManifestSha256
  ) {
    throw new Error("The bundled substrate generation manifest checksum failed.");
  }
  const generation = JSON.parse(await readFile(generationEntry.path, "utf8")) as unknown;
  if (
    !isRecord(generation) ||
    generation.format !== SUBSTRATE_STORE_FORMAT ||
    generation.formatVersion !== embedded.formatVersion ||
    (generation.formatVersion === 3 && generation.schema !== "neural-substrate-2") ||
    !Array.isArray(generation.shards) ||
    generation.contentSha256 !== embedded.activeGeneration ||
    embedded.contentSha256 !== embedded.activeGeneration ||
    !isRecord(embedded.counts) ||
    !isRecord(generation.counts) ||
    embedded.shardCount !== generation.shards.length ||
    canonicalJson(embedded.counts) !== canonicalJson(generation.counts)
  ) {
    throw new Error("The bundled substrate generation manifest is invalid.");
  }
  const generationBody = { ...generation };
  delete generationBody.contentSha256;
  if (sha256(canonicalJson(generationBody)) !== generation.contentSha256) {
    throw new Error("The bundled substrate generation content checksum failed.");
  }
  const declared = new Map<string, { sha256: string; bytes: number }>();
  for (const shard of generation.shards) {
    if (
      !isRecord(shard) ||
      !["neurons", "assemblies", "synapses"].includes(String(shard.kind)) ||
      typeof shard.bucket !== "string" ||
      !/^[a-f0-9]$/.test(shard.bucket) ||
      typeof shard.part !== "number" ||
      !Number.isSafeInteger(shard.part) ||
      shard.part < 0 ||
      typeof shard.count !== "number" ||
      !Number.isSafeInteger(shard.count) ||
      shard.count < 0
    ) {
      throw new Error("The bundled substrate shard table is invalid.");
    }
    for (const key of ["records", "tensors"] as const) {
      const descriptor = shard[key];
      if (key === "tensors" && descriptor === null) continue;
      if (
        !isRecord(descriptor) ||
        typeof descriptor.path !== "string" ||
        typeof descriptor.sha256 !== "string" ||
        !/^[a-f0-9]{64}$/.test(descriptor.sha256) ||
        typeof descriptor.bytes !== "number" ||
        !Number.isSafeInteger(descriptor.bytes) ||
        descriptor.bytes < 0
      ) {
        throw new Error("The bundled substrate blob descriptor is invalid.");
      }
      const relative = safeSubstrateRelativePath(descriptor.path);
      if (
        !relative.startsWith("blobs/") ||
        basename(relative).split(".")[0] !== descriptor.sha256
      ) {
        throw new Error("The bundled substrate blob is not content-addressed.");
      }
      const normalized = {
        sha256: descriptor.sha256,
        bytes: descriptor.bytes
      };
      const prior = declared.get(relative);
      if (prior && canonicalJson(prior) !== canonicalJson(normalized)) {
        throw new Error("The bundled substrate contains conflicting blob descriptors.");
      }
      declared.set(relative, normalized);
    }
  }
  const expected = new Set(["manifest.json", generationRelative, ...declared.keys()]);
  for (const relative of expected) {
    const entry = archive.entries.get(`${archivePrefix}/${relative}`);
    if (!entry) throw new Error(`The bundle is missing substrate file ${relative}.`);
    if (relative.startsWith("blobs/")) {
      const descriptor = declared.get(relative)!;
      if (
        entry.uncompressedBytes !== descriptor.bytes ||
        (await streamFileSha256(entry.path)) !== descriptor.sha256
      ) {
        throw new Error(`The bundled substrate blob checksum failed: ${relative}`);
      }
      if (relative.endsWith(".safetensors")) {
        await assertSafeTensorsFile(entry.path, `substrate shard ${relative}`);
      }
    }
  }
  if (matching.some((name) => !expected.has(name.slice(`${archivePrefix}/`.length)))) {
    throw new Error("The bundle contains an unlisted substrate shard file.");
  }
  return expected;
}

function safeMutableStateRelativePath(path: string): string {
  assertSafeArchivePath(path);
  if (
    path !== "manifest.json" &&
    path !== "replay.sqlite3" &&
    !/^basic-identity\/[a-f0-9]{64}\.json$/.test(path) &&
    !/^generations\/[a-f0-9]{64}\/manifest\.json$/.test(path) &&
    !/^blobs\/[a-f0-9]{64}\.safetensors$/.test(path)
  ) {
    throw new Error(`Mutable neural state contains an unsupported path: ${path}`);
  }
  return path;
}

interface MutableStateSnapshot {
  pointer: Record<string, unknown>;
  sources: StreamingZipSource[];
  relativePaths: Set<string>;
}

function validateMutableGeneration(
  embedded: Record<string, unknown>,
  generation: unknown,
  generationText: string
): {
  generationRelative: string;
  blobs: Map<string, { sha256: string; bytes: number }>;
} {
  if (
    embedded.format !== MUTABLE_STATE_STORE_FORMAT ||
    embedded.formatVersion !== 1 ||
    typeof embedded.activeGeneration !== "string" ||
    !/^[a-f0-9]{64}$/.test(embedded.activeGeneration) ||
    embedded.contentSha256 !== embedded.activeGeneration ||
    typeof embedded.generationManifest !== "string" ||
    typeof embedded.generationManifestSha256 !== "string" ||
    !/^[a-f0-9]{64}$/.test(embedded.generationManifestSha256)
  ) {
    throw new Error("Mutable neural state pointer is invalid.");
  }
  const generationRelative = safeMutableStateRelativePath(embedded.generationManifest);
  if (generationRelative !== `generations/${embedded.activeGeneration}/manifest.json`) {
    throw new Error("Mutable neural state generation path is invalid.");
  }
  if (
    !isRecord(generation) ||
    generation.format !== MUTABLE_STATE_STORE_FORMAT ||
    generation.formatVersion !== 1 ||
    generation.contentSha256 !== embedded.activeGeneration ||
    typeof generation.brainId !== "string" ||
    generation.brainId.length < 1 ||
    !isRecord(generation.roles) ||
    !isRecord(generation.replay) ||
    generation.replay.format !== "omni-replay-sqlite" ||
    generation.replay.formatVersion !== 1 ||
    generation.replay.path !== "replay.sqlite3" ||
    typeof generation.replay.count !== "number" ||
    !Number.isSafeInteger(generation.replay.count) ||
    generation.replay.count < 0 ||
    typeof generation.replay.highWaterId !== "number" ||
    !Number.isSafeInteger(generation.replay.highWaterId) ||
    generation.replay.highWaterId < 0 ||
    typeof generation.replay.contentSha256 !== "string" ||
    !/^[a-f0-9]{64}$/.test(generation.replay.contentSha256)
  ) {
    throw new Error("Mutable neural state generation is incompatible.");
  }
  // The Python worker's canonical encoder preserves Python float lexemes such
  // as 1e-08, while JSON.parse followed by JSON.stringify emits 1e-8. Validate
  // canonical structure modulo that cross-runtime spelling difference, then
  // hash the original bytes with only the top-level checksum field removed.
  // Re-serializing the parsed object here would reject an otherwise valid
  // optimizer generation during Duplicate/Fork.
  if (normalizeCanonicalJsonNumbers(generationText) !== canonicalJson(generation)) {
    throw new Error("Mutable neural state generation manifest is not canonical.");
  }
  if (
    sha256(canonicalManifestContentBytes(generationText, generation.contentSha256)) !==
    generation.contentSha256
  ) {
    throw new Error("Mutable neural state generation content checksum failed.");
  }
  const blobs = new Map<string, { sha256: string; bytes: number }>();
  for (const role of ["core", "plasticity", "optimizer"] as const) {
    const descriptor = generation.roles[role];
    if (
      !isRecord(descriptor) ||
      typeof descriptor.path !== "string" ||
      typeof descriptor.sha256 !== "string" ||
      !/^[a-f0-9]{64}$/.test(descriptor.sha256) ||
      typeof descriptor.bytes !== "number" ||
      !Number.isSafeInteger(descriptor.bytes) ||
      descriptor.bytes < 0
    ) {
      throw new Error(`Mutable neural state ${role} descriptor is invalid.`);
    }
    const relative = safeMutableStateRelativePath(descriptor.path);
    if (relative !== `blobs/${descriptor.sha256}.safetensors`) {
      throw new Error("Mutable neural state blob is not content-addressed.");
    }
    const normalized = { sha256: descriptor.sha256, bytes: descriptor.bytes };
    const prior = blobs.get(relative);
    if (prior && canonicalJson(prior) !== canonicalJson(normalized)) {
      throw new Error("Mutable neural state has conflicting blob descriptors.");
    }
    blobs.set(relative, normalized);
  }
  return { generationRelative, blobs };
}

async function collectMutableStateSnapshot(
  engineDirectory: string,
  archivePrefix: string,
  engineMetadata: unknown,
  signal?: AbortSignal,
  onBoundary?: (filesInspected: number) => Promise<void>,
  replayStaging?: {
    destination: string;
    checkDisk?: (bytes: number) => Promise<void>;
  },
  catalogOptions: WholeBrainCatalogReadOptions = {}
): Promise<MutableStateSnapshot | undefined> {
  signal?.throwIfAborted();
  if (!isRecord(engineMetadata) || !isRecord(engineMetadata.mutable_state)) {
    return undefined;
  }
  const embedded = engineMetadata.mutable_state;
  const store = join(engineDirectory, "state");
  if (typeof embedded.generationManifest !== "string") {
    throw new Error("Mutable neural state pointer is invalid.");
  }
  const generationRelative = safeMutableStateRelativePath(embedded.generationManifest);
  const generationPath = join(store, ...generationRelative.split("/"));
  const generationRead = isConnectedBasicSavedState(engineMetadata)
    ? await readWholeBrainCatalogMetadata(generationPath, { ...catalogOptions, signal: signal ?? catalogOptions.signal },
      { bytes: (await lstat(generationPath)).size, sha256: String(embedded.generationManifestSha256) })
    : undefined;
  const generationBytes = generationRead?.raw ?? await readFile(generationPath);
  if (sha256(generationBytes) !== embedded.generationManifestSha256) {
    throw new Error("Mutable neural state generation manifest checksum failed.");
  }
  let generation: unknown;
  try {
    generation = generationRead?.value ?? JSON.parse(generationBytes.toString("utf8"));
  } catch {
    throw new Error("Mutable neural state generation manifest is invalid.");
  }
  const validated = validateMutableGeneration(
    embedded,
    generation,
    generationBytes.toString("utf8")
  );
  assertBasicMutableGeneration(engineMetadata, generation);
  const sources: StreamingZipSource[] = [
    {
      name: `${archivePrefix}/manifest.json`,
      contents: Buffer.from(canonicalJson(embedded), "utf8")
    },
    {
      name: `${archivePrefix}/${validated.generationRelative}`,
      sourcePath: generationPath
    }
  ];
  const relativePaths = new Set<string>(["manifest.json", validated.generationRelative]);
  const connectedProof = isConnectedBasicSavedState(engineMetadata)
    ? await readBasicIdentityTransport(engineDirectory, engineMetadata, generation,
      { ...catalogOptions, signal: signal ?? catalogOptions.signal }) : undefined;
  let filesInspected = 0;
  for (const [relative, descriptor] of [...validated.blobs].sort(([left], [right]) =>
    left.localeCompare(right)
  )) {
    signal?.throwIfAborted();
    await onBoundary?.(filesInspected);
    const sourcePath = join(store, ...relative.split("/"));
    const info = await lstat(sourcePath);
    if (
      !info.isFile() ||
      info.isSymbolicLink() ||
      info.size !== descriptor.bytes ||
      !connectedProof && (await streamFileSha256(sourcePath)) !== descriptor.sha256
    ) {
      throw new Error(`Mutable neural state blob checksum failed: ${relative}`);
    }
    if (connectedProof) {
      const selected = generation as Record<string, unknown>, roles = selected.roles as Record<string, Record<string, unknown>>;
      const matches = (["core", "plasticity", "optimizer"] as const).filter(role => roles[role]!.path === relative);
      if (!matches.length) throw new Error("Basic7 snapshot role has no actual selected generation association.");
      for (const role of matches) await verifyBasicConnectedRoleFile(engineDirectory, engineMetadata, selected, role, sourcePath,
        connectedProof.roleSourceIds[role]!, { ...catalogOptions, signal: signal ?? catalogOptions.signal });
    } else await assertSafeTensorsFile(sourcePath, `mutable state ${relative}`);
    sources.push({ name: `${archivePrefix}/${relative}`, sourcePath });
    relativePaths.add(relative);
    filesInspected += 1;
  }
  if (isBasicSavedState(engineMetadata)) {
    const provenance = await readBasicIdentityTransport(engineDirectory, engineMetadata, generation,
      isConnectedBasicSavedState(engineMetadata) ? { ...catalogOptions, signal: signal ?? catalogOptions.signal } : { signal });
    for (const [path, sourcePath] of provenance.files) {
      const relative = safeMutableStateRelativePath(path.slice("state/".length));
      if (!relativePaths.has(relative)) sources.push({ name: `${archivePrefix}/${relative}`, sourcePath });
      relativePaths.add(relative);
    }
  }
  const replaySourcePath = join(store, "replay.sqlite3");
  const replayInfo = await lstat(replaySourcePath);
  if (!replayInfo.isFile() || replayInfo.isSymbolicLink()) {
    throw new Error("Mutable neural replay is not a regular SQLite file.");
  }
  let replayPath = replaySourcePath;
  if (replayStaging) {
    signal?.throwIfAborted();
    const walInfo = await lstat(`${replaySourcePath}-wal`).catch(
      (error: NodeJS.ErrnoException) => {
        if (error.code === "ENOENT") return undefined;
        throw error;
      }
    );
    const snapshotBytes = replayInfo.size + (walInfo?.size ?? 0);
    if (!Number.isSafeInteger(snapshotBytes)) {
      throw new Error("Mutable neural replay snapshot exceeds safe file size.");
    }
    await replayStaging.checkDisk?.(snapshotBytes);
    await ensureDiskReserve(dirname(replayStaging.destination), snapshotBytes);
    await snapshotMutableSqliteIsolated(replaySourcePath, replayStaging.destination);
    replayPath = replayStaging.destination;
    signal?.throwIfAborted();
  }
  try {
    verifyPortableReplaySqlite(
      replayPath,
      isRecord(generation) ? generation.replay : undefined
    );
  } catch {
    throw new Error("Mutable neural replay failed SQLite and checkpoint verification.");
  }
  sources.push({
    name: `${archivePrefix}/replay.sqlite3`,
    sourcePath: replayPath
  });
  relativePaths.add("replay.sqlite3");
  signal?.throwIfAborted();
  return { pointer: embedded, sources, relativePaths };
}

async function validateExtractedMutableStateSnapshot(
  archive: ExtractedZipArchive,
  archivePrefix: string,
  engineMetadata: unknown,
  catalogOptions: WholeBrainCatalogReadOptions = {}
): Promise<Set<string>> {
  const matching = [...archive.entries.keys()].filter((name) =>
    name.startsWith(`${archivePrefix}/`)
  );
  if (!isRecord(engineMetadata) || !isRecord(engineMetadata.mutable_state)) {
    if (matching.length > 0) {
      throw new Error("The bundle contains undeclared mutable neural state.");
    }
    return new Set();
  }
  const embedded = engineMetadata.mutable_state;
  const pointerEntry = archive.entries.get(`${archivePrefix}/manifest.json`);
  if (!pointerEntry) throw new Error("The bundle is missing its mutable-state pointer.");
  const pointer = JSON.parse(await readFile(pointerEntry.path, "utf8")) as unknown;
  if (!isRecord(pointer) || canonicalJson(pointer) !== canonicalJson(embedded)) {
    throw new Error("The bundled mutable-state pointer does not match engine state.");
  }
  if (typeof embedded.generationManifest !== "string") {
    throw new Error("The bundled mutable-state pointer is invalid.");
  }
  const generationRelative = safeMutableStateRelativePath(embedded.generationManifest);
  const generationEntry = archive.entries.get(`${archivePrefix}/${generationRelative}`);
  if (
    !generationEntry ||
    (await streamFileSha256(generationEntry.path)) !== embedded.generationManifestSha256
  ) {
    throw new Error("The bundled mutable-state generation checksum failed.");
  }
  const generationRead = isConnectedBasicSavedState(engineMetadata)
    ? await readWholeBrainCatalogMetadata(generationEntry.path, catalogOptions,
      { bytes: generationEntry.uncompressedBytes, sha256: String(embedded.generationManifestSha256) })
    : undefined;
  const generationText = generationRead?.raw.toString("utf8") ?? await readFile(generationEntry.path, "utf8");
  const generation = generationRead?.value ?? JSON.parse(generationText) as unknown;
  const validated = validateMutableGeneration(embedded, generation, generationText);
  assertBasicMutableGeneration(engineMetadata, generation);
  const expected = new Set([
    "manifest.json",
    validated.generationRelative,
    "replay.sqlite3",
    ...validated.blobs.keys()
  ]);
  let connectedRoleSources: Readonly<Record<string, readonly string[]>> | undefined;
  if (isBasicSavedState(engineMetadata)) {
    const proof = await readBasicIdentityTransport(archive.root, engineMetadata, generation, {
      ...(isConnectedBasicSavedState(engineMetadata) ? catalogOptions : {}), resolvePath: path => {
      const relative = safeMutableStateRelativePath(path.slice("state/".length));
      const entry = archive.entries.get(`${archivePrefix}/${relative}`);
      if (!entry) throw new Error("Basic archive omits its exact immutable identity provenance.");
      return entry.path;
    } });
    if (isConnectedBasicSavedState(engineMetadata)) connectedRoleSources = proof.roleSourceIds;
    for (const path of proof.files.keys()) expected.add(path.slice("state/".length));
  }
  for (const relative of expected) {
    const entry = archive.entries.get(`${archivePrefix}/${relative}`);
    if (!entry) throw new Error(`The bundle is missing mutable-state file ${relative}.`);
    const descriptor = validated.blobs.get(relative);
    if (descriptor) {
      if (
        entry.uncompressedBytes !== descriptor.bytes ||
        !connectedRoleSources && (await streamFileSha256(entry.path)) !== descriptor.sha256
      ) {
        throw new Error(`The bundled mutable-state blob checksum failed: ${relative}`);
      }
      if (connectedRoleSources) {
        const selected = generation as Record<string, unknown>, roles = selected.roles as Record<string, Record<string, unknown>>;
        const matches = (["core", "plasticity", "optimizer"] as const).filter(role => roles[role]!.path === relative);
        if (!matches.length) throw new Error("Basic7 extracted role has no actual selected generation association.");
        for (const role of matches) await verifyBasicConnectedRoleFile(archive.root, engineMetadata, selected, role, entry.path,
          connectedRoleSources[role]!, catalogOptions);
      } else await assertSafeTensorsFile(entry.path, `mutable state ${relative}`);
    }
  }
  if (matching.some((name) => !expected.has(name.slice(`${archivePrefix}/`.length)))) {
    throw new Error("The bundle contains an unlisted mutable-state file.");
  }
  const replayEntry = archive.entries.get(`${archivePrefix}/replay.sqlite3`);
  if (!replayEntry) throw new Error("The bundle is missing mutable-state replay.");
  try {
    verifyPortableReplaySqlite(
      replayEntry.path,
      isRecord(generation) ? generation.replay : undefined
    );
  } catch {
    throw new Error("The bundled mutable replay failed SQLite and checkpoint verification.");
  }
  return expected;
}

function savedEngineState(contents: Buffer, mini?: SavedMiniRuntimeShape): Uint8Array {
  let state: unknown;
  try {
    state = JSON.parse(contents.toString("utf8"));
  } catch {
    throw new Error("The Python engine metadata is invalid.");
  }
  if (!isRecord(state)) throw new Error("The Python engine metadata is invalid.");
  if (state.release_format !== STABLE_RELEASE_FORMAT) {
    throw new Error(
      "Incompatible OmniCortex beta engine; stable v1 bundles require stable neural state."
    );
  }
  if (mini) assertMiniOmniEngineState(contents, state, "Exported neural state", mini);
  else assertNativeOmniEngineState(state, "Exported neural state");
  if (
    (state.pending_chat_slow_learning !== undefined &&
      !Array.isArray(state.pending_chat_slow_learning)) ||
    (state.ingestion_checkpoints !== undefined && !isRecord(state.ingestion_checkpoints))
  ) {
    throw new Error("The saved neural continuation metadata is invalid.");
  }
  // Preserve even source paths, private text, and workspace annotations. The
  // OS credential vault is external and is never traversed by this exporter.
  return contents;
}

/** Carry only the exact protected real-data references sealed in engine state. */
export function portableGeometryReference(relative: string): string {
  if (safeNapEvaluationPath(relative)) return relative;
  const match = /^evaluation\/data\/([a-f0-9]{32})(\.[^/\\\0]+)?$/.exec(relative);
  if (!match) {
    if (relative === "evaluation/geometry-holdouts.json") return relative;
    throw new Error("Saved geometry data is not a generated owned path.");
  }
  const suffix = match[2] ?? "";
  if (!suffix || /^\.[A-Za-z0-9_-]{1,128}$/.test(suffix)) return relative;
  return `evaluation/data/${match[1]}.legacy-${createHash("sha256").update(suffix, "utf8").digest("hex")}`;
}

async function savedGeometryHoldoutFiles(
  state: unknown,
  engineDirectory: string,
  signal?: AbortSignal
): Promise<Map<string, string>> {
  const files = await savedNapEvaluationFiles(state, engineDirectory, signal);
  if (!isRecord(state) || state.geometry_holdout_registration == null) return files;
  const registration = state.geometry_holdout_registration;
  if (!isRecord(registration) || registration.format !== "omni-geometry-holdout-registration" ||
    registration.formatVersion !== 1 || registration.manifestPath !== "evaluation/geometry-holdouts.json" ||
    typeof registration.manifestSha256 !== "string" || !/^[a-f0-9]{64}$/.test(registration.manifestSha256)) {
    throw new Error("Saved geometry holdout registration is invalid.");
  }
  const evaluation = join(engineDirectory, "evaluation");
  const data = join(evaluation, "data");
  for (const directory of [evaluation, data]) {
    signal?.throwIfAborted();
    const info = await lstat(directory);
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Saved geometry holdout directory is unsafe.");
  }
  const manifest = join(evaluation, "geometry-holdouts.json");
  const manifestInfo = await lstat(manifest);
  if (!manifestInfo.isFile() || manifestInfo.isSymbolicLink() ||
    await fileSha256(manifest, signal) !== registration.manifestSha256) {
    throw new Error("Saved geometry holdout manifest is missing or changed.");
  }
  const declaration: unknown = (await readWholeBrainCatalogMetadata(manifest, { signal },
    { bytes: manifestInfo.size, sha256: registration.manifestSha256 })).value;
  if (!isRecord(declaration) || declaration.format !== "omni-registered-geometry-holdouts" ||
    declaration.formatVersion !== 1 || !isRecord(declaration.categories) ||
    Object.keys(declaration.categories).sort().join(",") !== "modality,token,tool") {
    throw new Error("Saved geometry holdout manifest is invalid.");
  }
  files.set("evaluation/geometry-holdouts.json", manifest);
  for (const category of ["token", "modality", "tool"] as const) {
    const entries = declaration.categories[category];
    if (!Array.isArray(entries) || !entries.length) throw new Error("Saved geometry holdout category is empty.");
    for (const entry of entries) {
      signal?.throwIfAborted();
      if (!isRecord(entry) || typeof entry.path !== "string" ||
        typeof entry.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(entry.sha256) ||
        !Number.isSafeInteger(entry.records) || Number(entry.records) < 1 || files.has(entry.path)) {
        throw new Error("Saved geometry holdout file declaration is invalid.");
      }
      const portable = portableGeometryReference(entry.path);
      if (files.has(portable)) throw new Error("Saved geometry alias is repeated.");
      let source = join(engineDirectory, ...entry.path.split("/"));
      if (!(await pathExists(source))) source = join(engineDirectory, ...portable.split("/"));
      const info = await lstat(source);
      if (!info.isFile() || info.isSymbolicLink() || await fileSha256(source, signal) !== entry.sha256) {
        throw new Error("Saved geometry holdout file is missing or changed.");
      }
      files.set(portable, source);
    }
  }
  return files;
}

/** Preserve the active v3 cursor's committed joint generation, not orphan stages. */
async function savedJointGenerationFiles(
  state: unknown,
  filePath: (kind: "joint" | "mutable", relative: string) => string
): Promise<Map<string, string>> {
  const files = new Map<string, string>();
  if (!isRecord(state)) return files;
  const cursors = isRecord(state.ingestion_checkpoints) ? Object.values(state.ingestion_checkpoints) : [];
  const v3 = cursors.filter((cursor) => isRecord(cursor) && cursor.formatVersion === 3);
  const reference = state.ingestion_joint_generation;
  if (reference === undefined || reference === null) {
    if (v3.length) throw new Error("Saved v3 ingestion cursor has no committed joint generation.");
    return files;
  }
  if (!isRecord(reference) || reference.format !== "omni-joint-checkpoint-reference" ||
    reference.formatVersion !== 2 || typeof reference.generationId !== "string" ||
    !/^[a-f0-9]{32}$/.test(reference.generationId) ||
    reference.relativeManifest !== `generations/${reference.generationId}/manifest.json` ||
    typeof reference.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(reference.sha256) ||
    v3.length !== 1 || cursors.length !== 1) {
    throw new Error("Saved ingestion joint-generation reference is invalid.");
  }
  const relative = String(reference.relativeManifest);
  const manifestPath = filePath("joint", relative);
  const info = await lstat(manifestPath);
  if (!info.isFile() || info.isSymbolicLink() || info.size > 64 * 1024 ||
    await streamFileSha256(manifestPath) !== reference.sha256) {
    throw new Error("Saved ingestion joint manifest checksum failed.");
  }
  const manifest = JSON.parse(await readFile(manifestPath, "utf8")) as unknown;
  const cursor = v3[0] as Record<string, unknown>;
  const mutable = state.mutable_state;
  const substrate = isRecord(state.substrate) ? state.substrate.persistence : undefined;
  if (!isRecord(manifest) || manifest.format !== "omni-joint-checkpoint-generation" ||
    manifest.formatVersion !== 2 || manifest.generationId !== reference.generationId ||
    !isRecord(manifest.neuralState) || !isRecord(manifest.substrateState) ||
    !isRecord(mutable) || !isRecord(substrate) || !isRecord(manifest.cursor) ||
    !isRecord(manifest.coverage) ||
    manifest.neuralState.generationId !== mutable.activeGeneration ||
    manifest.neuralState.generationManifest !== mutable.generationManifest ||
    manifest.neuralState.generationManifestSha256 !== mutable.generationManifestSha256 ||
    manifest.neuralGenerationSha256 !== mutable.activeGeneration ||
    manifest.substrateState.generationId !== substrate.activeGeneration ||
    manifest.substrateState.generationManifest !== substrate.generationManifest ||
    manifest.substrateState.generationManifestSha256 !== substrate.generationManifestSha256 ||
    manifest.substrateGenerationSha256 !== substrate.activeGeneration ||
    canonicalJson(manifest.substrateState.counts) !== canonicalJson(substrate.counts) ||
    manifest.checkpointSequence !== cursor.commitSequence ||
    !Number.isSafeInteger(manifest.checkpointSequence) || Number(manifest.checkpointSequence) < 1 ||
    manifest.cursor.committedRecords !== cursor.committedRecords ||
    manifest.cursor.recordPrefixSha256 !== cursor.recordPrefixSha256 ||
    manifest.sourceManifestSha256 !== cursor.sourceManifestSha256 ||
    manifest.parserManifestSha256 !== cursor.parserManifestSha256 ||
    manifest.sourceContentSha256 !== cursor.contentHash ||
    manifest.sourceParserManifestSha256 !== sha256(canonicalJson({
      sourceManifestSha256: cursor.sourceManifestSha256,
      parserManifestSha256: cursor.parserManifestSha256
    }))) {
    throw new Error("Saved ingestion joint generation does not bind its cursor and neural state.");
  }
  for (const hash of [manifest.sourceManifestSha256, manifest.parserManifestSha256,
    manifest.sourceContentSha256, manifest.cursor.recordPrefixSha256,
    manifest.previousManifestSha256 ?? "0".repeat(64)]) {
    if (typeof hash !== "string" || !/^[a-f0-9]{64}$/.test(hash)) {
      throw new Error("Saved ingestion joint manifest contains an invalid hash.");
    }
  }
  const coverage = manifest.coverage;
  for (const number of [manifest.cursor.committedRecords, coverage.visitedRecords,
    coverage.processedRecords, coverage.rejectedRecords, coverage.processedBytes,
    coverage.expectedRecords ?? 0]) {
    if (!Number.isSafeInteger(number) || Number(number) < 0) {
      throw new Error("Saved ingestion joint coverage is invalid.");
    }
  }
  if (coverage.visitedRecords !== Number(coverage.processedRecords) + Number(coverage.rejectedRecords) ||
    Number(manifest.cursor.committedRecords) > Number(coverage.visitedRecords) ||
    (coverage.expectedRecords !== null && Number(coverage.visitedRecords) > Number(coverage.expectedRecords)) ||
    typeof coverage.sourceStreamExhausted !== "boolean" ||
    (coverage.sourceStreamExhausted
      ? ((coverage.expectedRecords !== null && coverage.visitedRecords !== coverage.expectedRecords) ||
        coverage.sourceContentReverifiedSha256 !== manifest.sourceContentSha256)
      : coverage.sourceContentReverifiedSha256 !== null)) {
    throw new Error("Saved ingestion joint coverage is incomplete.");
  }
  const neuralManifest = JSON.parse(await readFile(
    filePath("mutable", safeMutableStateRelativePath(String(mutable.generationManifest))), "utf8"
  )) as Record<string, unknown>;
  if (!isRecord(neuralManifest.roles) || !isRecord(manifest.neuralState.blobs)) {
    throw new Error("Saved ingestion joint neural roles are invalid.");
  }
  for (const role of ["core", "plasticity", "optimizer"]) {
    const descriptor = neuralManifest.roles[role];
    if (!isRecord(descriptor) || canonicalJson(manifest.neuralState.blobs[role]) !== canonicalJson({
      path: descriptor.path, sha256: descriptor.sha256, bytes: descriptor.bytes
    })) throw new Error("Saved ingestion joint neural blob binding failed.");
  }
  files.set(relative, manifestPath);
  if (manifest.sqliteSnapshot !== null) {
    const snapshot = manifest.sqliteSnapshot;
    if (!isRecord(snapshot) || snapshot.file !== "packed-vector-index.sqlite3" ||
      typeof snapshot.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(snapshot.sha256) ||
      !Number.isSafeInteger(snapshot.bytes) || Number(snapshot.bytes) < 1) {
      throw new Error("Saved ingestion joint SQLite descriptor is invalid.");
    }
    const snapshotRelative = `generations/${reference.generationId}/${snapshot.file}`;
    const path = filePath("joint", snapshotRelative);
    const snapshotInfo = await lstat(path);
    if (!snapshotInfo.isFile() || snapshotInfo.isSymbolicLink() || snapshotInfo.size !== snapshot.bytes ||
      await streamFileSha256(path) !== snapshot.sha256) {
      throw new Error("Saved ingestion joint SQLite checksum failed.");
    }
    const database = new DatabaseSync(sqliteFilename(path), { readOnly: true });
    try {
      if (database.prepare("PRAGMA quick_check").get()?.quick_check !== "ok") {
        throw new Error("Saved ingestion joint SQLite integrity failed.");
      }
    } finally { database.close(); }
    files.set(snapshotRelative, path);
  }
  return files;
}

function assertImportedNeuralConversationHead(
  engineState: unknown,
  label: string,
  hasLedger: boolean
): void {
  const state = isRecord(engineState) ? engineState : undefined;
  const summary = isRecord(state?.conversation) ? state.conversation : undefined;
  // Early stable checkpoints may omit an empty native ledger summary.
  if (state?.format === "omni-engine-unmaterialized" ||
    (summary === undefined && !hasLedger)) return;
  const countFields = [
    "totalEntries", "messageCount", "actionCount", "traceCount",
    "attentionEpoch", "headSequence"
  ] as const;
  if (
    summary?.format !== "omni-neural-conversation-ledger" ||
    summary.formatVersion !== 1 ||
    countFields.some((field) =>
      !Number.isSafeInteger(summary[field]) || Number(summary[field]) < 0
    ) ||
    typeof summary.headSha256 !== "string" ||
    !/^[a-f0-9]{64}$/.test(summary.headSha256)
  ) {
    throw new Error(`${label} has an invalid native conversation head.`);
  }
  if (!hasLedger && (
    countFields.some((field) => Number(summary[field]) !== 0) ||
    summary.headSha256 !== "0".repeat(64)
  )) {
    throw new Error(`${label} claims conversation rows but omits their neural ledger.`);
  }
}


function requireSafeId(id: string, label = "brain id"): string {
  if (!SAFE_ID.test(id)) {
    throw new Error(`Invalid ${label}.`);
  }
  return id;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function boundNumber(value: unknown, fallback: number, minimum: number, maximum: number): number {
  return typeof value === "number" && Number.isFinite(value)
    ? Math.max(minimum, Math.min(maximum, value))
    : fallback;
}

function roundedSafeNonnegativeInteger(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0
    ? Math.max(1, Math.min(Number.MAX_SAFE_INTEGER, Math.round(value)))
    : 0;
}

function connectedMiniConfig(value: unknown): boolean {
  return isRecord(value) && isRecord(value.nativeArchitecture) && value.nativeArchitecture.formatVersion === 9;
}

type ConnectedMiniHostPreference = "personalized" | "onlineLearning" | "idleCognition" | "bestWorkEnabled" | "bestWorkExplorationBranches";
type ConnectedMiniHostPatch = Partial<Pick<BrainConfig, ConnectedMiniHostPreference | keyof AgentForkSettings>>;

function normalizeConfig(value: unknown, miniSource?: SavedMiniConnectedSource): BrainConfig {
  const config = isRecord(value) ? value : {};
  if (isRecord(config.native_architecture) && (config.native_architecture.formatVersion === 9 || config.native_architecture.format_version === 9) ||
      isRecord(config.nativeArchitecture) && config.nativeArchitecture.format_version === 9 ||
      connectedMiniConfig(config) && miniSource === undefined) throw new Error(MINI_RUNTIME_UNAVAILABLE);
  if (miniSource) {
    if (!connectedMiniConfig(config) || config.architectureChoice !== "mini" || Object.hasOwn(config, "native_architecture") ||
        Object.hasOwn(config, "architecture_choice") ||
        canonicalJson(config.nativeArchitecture) !== canonicalJson(miniSource.descriptor)) {
      throw new Error("Connected Mini outer document differs from the actual selected format-9 descriptor.");
    }
    if (config.workingMemorySlots !== miniSource.workingMemorySlots || config.contextWindowTokens !== miniSource.contextWindowTokens) {
      throw new Error("Connected Mini outer document differs from the exact saved workspace and context.");
    }
  }
  const merged = { ...DEFAULT_CONFIG } as BrainConfig;
  for (const key of Object.keys(DEFAULT_CONFIG)) {
    if (config[key] !== undefined) {
      (merged as unknown as Record<string, unknown>)[key] = config[key];
    }
  }
  merged.runtime = "adaptive-core";
  if (config.personalized !== undefined) {
    if (typeof config.personalized !== "boolean") throw new Error("Personalized must be enabled or disabled.");
    merged.personalized = config.personalized;
  }
  if (typeof merged.agentForkEnabled !== "boolean" || typeof merged.agentBranchOverrideEnabled !== "boolean") {
    throw new Error("Agent forking and branch override must be enabled or disabled.");
  }
  if (!Number.isSafeInteger(merged.agentMaxConcurrent) || Number(merged.agentMaxConcurrent) < 1) {
    throw new Error("Maximum simultaneous agents must be a positive safe integer.");
  }
  if (typeof merged.bestWorkEnabled !== "boolean") {
    throw new Error("Best Work must be enabled or disabled.");
  }
  if (!Number.isSafeInteger(merged.bestWorkExplorationBranches) ||
    Number(merged.bestWorkExplorationBranches) < 1 || Number(merged.bestWorkExplorationBranches) > 16) {
    throw new Error("Best Work exploration must allow between 1 and 16 additional branches.");
  }
  if (config.deviceResources !== undefined) {
    merged.deviceResources = validateDeviceResourceSettings(config.deviceResources);
    const ram = merged.deviceResources.allocations.find((entry) => entry.deviceId === "ram:system");
    if (ram) {
      merged.systemRamMode = ram.mode;
      merged.systemRamSharePercent = ram.mode === "manual" ? ram.percent : 0;
    }
  }
  if (
    !["whole-brain", "ternary", "neuromorphic", "liquid", "symbolic", "custom"].includes(
      merged.preset
    )
  ) {
    merged.preset = "whole-brain";
  }
  if (!["summary", "standard", "research"].includes(merged.traceDetail)) {
    merged.traceDetail = "standard";
  }
  if (!["auto", "extended", "manual"].includes(merged.workingMemoryMode)) {
    merged.workingMemoryMode = "auto";
  }
  if (!["auto", "manual"].includes(merged.systemRamMode)) {
    merged.systemRamMode = "auto";
  }
  if (!["auto", "manual"].includes(merged.storagePoolMode)) {
    merged.storagePoolMode = "auto";
  }
  const importedMemoryRecipe = String(
    (merged as unknown as Record<string, unknown>).memoryRecipe ?? ""
  );
  if (["human", "human-consolidation"].includes(importedMemoryRecipe)) {
    // Read aliases remain accepted for stable-v1 bundles, but all newly
    // materialized public metadata uses the capability-oriented name.
    merged.memoryRecipe = "adaptive-retention";
  } else if (
    !["adaptive-retention", "total-recall", "synapses-only"].includes(
      importedMemoryRecipe
    )
  ) {
    merged.memoryRecipe = "adaptive-retention";
  }
  for (const key of [
    "onlineLearning",
    "extendedWorkingMemory",
    "recursiveImprovement",
    "idleCognition",
    "retainSourceText"
  ] as const) {
    if (typeof merged[key] !== "boolean") merged[key] = DEFAULT_CONFIG[key];
  }
  // Intrinsic adaptation is a native capability, not a user tool switch.
  // This does not grant host access, start work while Unloaded, or skip promotion checks.
  merged.recursiveImprovement = true;
  // This desktop field controls only optional prompt-free scheduling. The
  // engine keeps recurrent Ponder available regardless of this preference.
  merged.name =
    typeof merged.name === "string" && merged.name.trim()
      ? merged.name.trim().slice(0, 120)
      : DEFAULT_CONFIG.name;
  merged.description =
    typeof merged.description === "string"
      ? merged.description.replace(/\0/g, "").slice(0, 4_000)
      : DEFAULT_CONFIG.description;
  merged.workingMemorySlots =
    typeof merged.workingMemorySlots === "number" &&
    Number.isSafeInteger(merged.workingMemorySlots) &&
    merged.workingMemorySlots > 0
      ? merged.workingMemorySlots
      : DEFAULT_CONFIG.workingMemorySlots;
  if (config.nativeArchitecture !== undefined) {
    const descriptor = miniSource ? miniSource.descriptor : isRecord(config.nativeArchitecture) && config.nativeArchitecture.formatVersion === 8
      ? validateMiniNativeArchitectureDescriptor(config.nativeArchitecture)
      : isRecord(config.nativeArchitecture) && config.nativeArchitecture.formatVersion === 7
      ? validateBasicConnectedArchitectureDescriptor(config.nativeArchitecture)
      : isRecord(config.nativeArchitecture) && config.nativeArchitecture.formatVersion === 6
      ? validateBasicNativeArchitectureDescriptor(config.nativeArchitecture)
      : isRecord(config.nativeArchitecture) && config.nativeArchitecture.formatVersion === 4
        ? validateUltraConnectedNativeArchitectureDescriptor(config.nativeArchitecture)
      : isRecord(config.nativeArchitecture) && config.nativeArchitecture.formatVersion === 3
        ? validateUltraNativeArchitectureDescriptor(config.nativeArchitecture)
        : isRecord(config.nativeArchitecture) && config.nativeArchitecture.formatVersion === 5
          ? validateStandardNativeArchitectureDescriptor(config.nativeArchitecture)
          : validateNativeArchitectureDescriptor(config.nativeArchitecture);
    if (descriptor.formatVersion !== 6 && descriptor.formatVersion !== 7 && descriptor.formatVersion !== 9 &&
        descriptor.shape.workingMemoryItems !== merged.workingMemorySlots) {
      throw new Error("Saved native architecture does not match its neural workspace shape.");
    }
    merged.nativeArchitecture = descriptor;
    if (descriptor.formatVersion === 8 || descriptor.formatVersion === 9) {
      if (config.architectureChoice !== undefined && config.architectureChoice !== "mini") throw new Error("Saved Mini architecture cannot change through configuration choices.");
      merged.architectureChoice = "mini";
    }
    if (descriptor.formatVersion === 6 || descriptor.formatVersion === 7) {
      if (config.architectureChoice !== undefined && config.architectureChoice !== "basic") throw new Error("Saved Basic architecture cannot change through configuration choices.");
      merged.architectureChoice = "basic";
    }
    // Basic preserves its original learned latent table independently of
    // current operational capacity. The saved-MSS census validates all actual
    // current tensor widths/owners before issuing any resource plan.
  }
  merged.contextWindowTokens =
    typeof merged.contextWindowTokens === "number" &&
    Number.isSafeInteger(merged.contextWindowTokens) &&
    merged.contextWindowTokens >= 8
      ? merged.contextWindowTokens
      : DEFAULT_CONFIG.contextWindowTokens;
  merged.memoryOffloadBytes =
    typeof merged.memoryOffloadBytes === "number" &&
    Number.isSafeInteger(merged.memoryOffloadBytes) &&
    merged.memoryOffloadBytes >= 0
      ? merged.memoryOffloadBytes
      : 0;
  merged.memoryResidentItems =
    typeof merged.memoryResidentItems === "number" &&
    Number.isSafeInteger(merged.memoryResidentItems) &&
    merged.memoryResidentItems > 0
      ? Math.min(merged.memoryResidentItems, merged.workingMemorySlots)
      : Math.min(DEFAULT_CONFIG.memoryResidentItems, merged.workingMemorySlots);
  merged.memoryOffloadSlowdownPercent = boundNumber(
    merged.memoryOffloadSlowdownPercent,
    0,
    0,
    95
  );
  merged.systemRamSharePercent = merged.systemRamMode === "manual"
    ? boundNumber(merged.systemRamSharePercent, 65, 30, 100)
    : 0;
  merged.storagePoolBytes =
    typeof merged.storagePoolBytes === "number" &&
    Number.isSafeInteger(merged.storagePoolBytes) &&
    merged.storagePoolBytes >= 0
      ? merged.storagePoolBytes
      : 0;
  if (config.contextOffloadBudgetBytes !== undefined) {
    if (!Number.isSafeInteger(config.contextOffloadBudgetBytes) || Number(config.contextOffloadBudgetBytes) < 0) {
      throw new Error("Context offload budget must be a nonnegative exact byte count.");
    }
    merged.contextOffloadBudgetBytes = Number(config.contextOffloadBudgetBytes);
  }
  if (merged.storagePoolMode === "manual" && merged.storagePoolBytes < 1) {
    merged.storagePoolMode = "auto";
  }
  merged.storageBytesPerSecond = roundedSafeNonnegativeInteger(
    merged.storageBytesPerSecond
  );
  merged.learningRate = boundNumber(merged.learningRate, DEFAULT_CONFIG.learningRate, 0, 1);
  if (merged.memoryRecipe === "synapses-only") merged.retainSourceText = false;
  if (merged.memoryRecipe === "total-recall") merged.retainSourceText = true;
  return merged;
}

function normalizedBrainProvenance(value: unknown): BrainProvenance | undefined {
  if (!isRecord(value)) return undefined;
  const originKind = ["ground-up", "merged-native", "legacy-hybrid", "legacy"].includes(
    String(value.originKind)
  )
    ? value.originKind as BrainProvenance["originKind"]
    : undefined;
  if (!originKind) return undefined;
  if (originKind === "merged-native") {
    const merge = isRecord(value.merge) ? value.merge : undefined;
    if (!merge || !/^[a-f0-9]{64}$/.test(String(merge.descriptorSha256)) || merge.initialCurriculumRerun !== false ||
      !Array.isArray(merge.parentIds) || merge.parentIds.length < 2 || merge.parentIds.some((id) => typeof id !== "string" || !SAFE_ID.test(id))) {
      throw new Error("Invalid merged native origin provenance.");
    }
    return { originKind, merge: { descriptorSha256: String(merge.descriptorSha256), parentIds: merge.parentIds as string[], initialCurriculumRerun: false } };
  }
  const rawFoundation = isRecord(value.foundation) ? value.foundation : undefined;
  const modelId = typeof rawFoundation?.modelId === "string" &&
    /^[a-zA-Z0-9._-]{1,128}$/.test(rawFoundation.modelId)
      ? rawFoundation.modelId
      : undefined;
  const repository = typeof rawFoundation?.repository === "string"
    ? rawFoundation.repository.replace(/\0/g, "").trim().slice(0, 300)
    : undefined;
  const foundation = originKind === "legacy-hybrid" && modelId &&
    rawFoundation?.frozen === true
      ? {
          modelId,
          ...(repository ? { repository } : {}),
          frozen: true as const
        }
      : undefined;
  const rawInitialization = isRecord(value.randomInitialization)
    ? value.randomInitialization
    : undefined;
  const algorithm = typeof rawInitialization?.algorithm === "string"
    ? rawInitialization.algorithm.replace(/\0/g, "").trim().slice(0, 128)
    : "";
  const seed = Number.isSafeInteger(rawInitialization?.seed) &&
    Number(rawInitialization?.seed) >= 0
      ? Number(rawInitialization?.seed)
      : undefined;
  return {
    originKind: foundation ? "legacy-hybrid" : originKind === "legacy-hybrid" ? "legacy" : originKind,
    ...(foundation ? { foundation } : {}),
    ...(algorithm
      ? { randomInitialization: { algorithm, ...(seed === undefined ? {} : { seed }) } }
      : {})
  };
}

function brainProvenanceFromEngineMetadata(value: unknown): BrainProvenance | undefined {
  if (!isRecord(value)) return undefined;
  const config = isRecord(value.config) ? value.config : undefined;
  const runtime = isRecord(value.runtime_card) ? value.runtime_card : undefined;
  const origin = String(runtime?.origin_kind ?? config?.origin_kind ?? "");
  const cortex = isRecord(runtime?.pretrained_text_cortex)
    ? runtime.pretrained_text_cortex
    : undefined;
  const adapter = isRecord(cortex?.adapter) ? cortex.adapter : undefined;
  const configuredFoundation = [runtime?.foundationModelId, config?.foundation_model_id]
    .find((candidate) =>
      typeof candidate === "string" &&
      !["", "none", "auto"].includes(candidate.trim())
    );
  const modelId = typeof cortex?.id === "string" &&
    /^[a-zA-Z0-9._-]{1,128}$/.test(cortex.id)
      ? cortex.id
      : typeof configuredFoundation === "string" &&
          /^[a-zA-Z0-9._-]{1,128}$/.test(configuredFoundation.trim())
        ? configuredFoundation.trim()
        : undefined;
  const repository = typeof cortex?.repository === "string" ? cortex.repository : undefined;
  // Positive frozen-foundation evidence is stronger than a stale origin
  // label. Never allow a rewritten ground-up field to hide imported weights.
  if (
    modelId &&
    (adapter?.baseFrozen === true || runtime?.baseFrozen === true ||
      configuredFoundation !== undefined)
  ) {
    return normalizedBrainProvenance({
      originKind: "legacy-hybrid",
      foundation: { modelId, repository, frozen: true }
    });
  }
  if (origin === "ground-up") {
    if (runtime?.pretrained === true || runtime?.baseFrozen === true) {
      return { originKind: "legacy" };
    }
    const initialization = isRecord(runtime?.randomInitialization)
      ? runtime.randomInitialization
      : undefined;
    return normalizedBrainProvenance({
      originKind: "ground-up",
      randomInitialization: initialization
    });
  }
  if (origin === "starter" || origin === "blank") {
    return { originKind: "legacy" };
  }
  return undefined;
}

async function readEngineBrainProvenance(
  engineDirectory: string,
  expectedBrainId: string
): Promise<BrainProvenance | undefined> {
  const metadataPath = join(engineDirectory, "brain.json");
  let connected = false;
  try {
    const info = await lstat(metadataPath);
    if (!info.isFile() || info.isSymbolicLink()) return undefined;
    const metadata = JSON.parse(await readFile(metadataPath, "utf8")) as unknown;
    if (isRecord(metadata) && metadata.format === "omni-mini-connected-engine") {
      connected = true;
      throw new Error("Connected Mini needs its actual selected format-9 outer descriptor.");
    }
    if (!isRecord(metadata) || metadata.brain_id !== expectedBrainId) return undefined;
    if (metadata.connected_regions !== undefined) {
      connected = true;
      assertNativeOmniEngineState(metadata, "Merged native state");
      const origin = await verifyConnectedNativeOrigin(engineDirectory, expectedBrainId, { allowAncestralIdentity: true });
      const descriptor = isRecord(metadata.connected_regions) ? metadata.connected_regions : {};
      // parents includes all inputs even when identical neural owners are shared.
      const parents = descriptor.format === "omni-ultra-connected-regions"
        ? Array.isArray(descriptor.regions) ? descriptor.regions : []
        : Array.isArray(descriptor.parents) ? descriptor.parents : [];
      const ids = [...new Set(parents.flatMap((parent) => isRecord(parent)
        ? descriptor.format === "omni-ultra-connected-regions" && Array.isArray(parent.parentIds)
          ? parent.parentIds.map(String) : [String(parent.parentId ?? parent.brainId ?? "")]
        : [""]))];
      return normalizedBrainProvenance({ originKind: "merged-native", merge: {
        descriptorSha256: origin.descriptorSha256, parentIds: ids, initialCurriculumRerun: false
      } });
    }
    return brainProvenanceFromEngineMetadata(metadata);
  } catch (error) {
    if (connected) throw error;
    return undefined;
  }
}

function normalizedActivitySummary(value: unknown): BrainActivityLedgerSummary | undefined {
  if (!isRecord(value) || value.format !== "omni-brain-activity-ledger" || value.formatVersion !== 1) {
    return undefined;
  }
  const integerFields = [
    "journalCount",
    "journalHeadSequence",
    "trainingSourceCount",
    "trainingSourceVersionCount",
    "trainingSourceHeadSequence",
    "trainingSourceBytes",
    "learnedIdeas",
    "learnedConcepts",
    "learnedSynapses",
    "learnedRecords",
    "learnedParameterSteps",
    "parametersChangedSources"
  ] as const;
  if (
    integerFields.some((field) =>
      !Number.isSafeInteger(value[field]) || Number(value[field]) < 0
    ) ||
    value.journalCount !== value.journalHeadSequence ||
    value.trainingSourceVersionCount !== value.trainingSourceHeadSequence ||
    Number(value.trainingSourceCount) > Number(value.trainingSourceVersionCount) ||
    typeof value.journalHeadSha256 !== "string" ||
    !/^[a-f0-9]{64}$/.test(value.journalHeadSha256) ||
    typeof value.trainingSourceHeadSha256 !== "string" ||
    !/^[a-f0-9]{64}$/.test(value.trainingSourceHeadSha256)
  ) {
    return undefined;
  }
  const top = isRecord(value.topAdaptation) &&
    typeof value.topAdaptation.sourceId === "string" &&
    typeof value.topAdaptation.sourceLabel === "string" &&
    Number.isSafeInteger(value.topAdaptation.learnedRecords) &&
    Number(value.topAdaptation.learnedRecords) > 0
      ? {
          sourceId: value.topAdaptation.sourceId,
          sourceLabel: value.topAdaptation.sourceLabel,
          learnedRecords: Number(value.topAdaptation.learnedRecords)
        }
      : undefined;
  return {
    format: "omni-brain-activity-ledger",
    formatVersion: 1,
    journalCount: Number(value.journalCount),
    journalHeadSequence: Number(value.journalHeadSequence),
    journalHeadSha256: value.journalHeadSha256,
    trainingSourceCount: Number(value.trainingSourceCount),
    trainingSourceVersionCount: Number(value.trainingSourceVersionCount),
    trainingSourceHeadSequence: Number(value.trainingSourceHeadSequence),
    trainingSourceHeadSha256: value.trainingSourceHeadSha256,
    trainingSourceBytes: Number(value.trainingSourceBytes),
    learnedIdeas: Number(value.learnedIdeas),
    learnedConcepts: Number(value.learnedConcepts),
    learnedSynapses: Number(value.learnedSynapses),
    learnedRecords: Number(value.learnedRecords),
    learnedParameterSteps: Number(value.learnedParameterSteps),
    parametersChangedSources: Number(value.parametersChangedSources),
    ...(top ? { topAdaptation: top } : {})
  };
}

function normalizeBrain(value: unknown, miniSource?: SavedMiniConnectedSource): BrainDocument {
  if (!isRecord(value)) throw new Error("The bundle does not contain a brain document.");
  if (value.releaseFormat !== STABLE_RELEASE_FORMAT) {
    throw new Error("Incompatible Omni AGI Studio beta brain; create or import a stable v1 brain.");
  }
  const id = requireSafeId(String(value.id ?? ""));
  if (miniSource && (value.id !== miniSource.brainId || !isRecord(value.readiness) || value.readiness.state !== "ready")) {
    throw new Error("Connected Mini requires its own existing ready outer document.");
  }
  const now = new Date().toISOString();
  const lineageValue = isRecord(value.lineage) ? value.lineage : {};
  const countersValue = isRecord(value.counters) ? value.counters : {};
  const liquidValue = isRecord(value.liquidState) ? value.liquidState : {};
  const readinessValue = isRecord(value.readiness) ? value.readiness : undefined;
  const readinessState = readinessValue?.state === "initializing"
    ? "initializing"
    : readinessValue?.state === "failed"
      ? "failed"
      : "ready";
  const readinessStartedAt =
    typeof readinessValue?.startedAt === "string" &&
    Number.isFinite(Date.parse(readinessValue.startedAt))
      ? new Date(readinessValue.startedAt).toISOString()
      : typeof value.createdAt === "string" && Number.isFinite(Date.parse(value.createdAt))
        ? new Date(value.createdAt).toISOString()
        : now;
  const readinessCompletedAt =
    readinessState === "ready" &&
    typeof readinessValue?.completedAt === "string" &&
    Number.isFinite(Date.parse(readinessValue.completedAt))
      ? new Date(readinessValue.completedAt).toISOString()
      : readinessState === "ready"
        ? readinessStartedAt
        : undefined;
  const readinessFailureValue = isRecord(readinessValue?.failure)
    ? readinessValue.failure
    : undefined;
  const readinessFailedAt =
    readinessState === "failed" &&
    typeof readinessFailureValue?.failedAt === "string" &&
    Number.isFinite(Date.parse(readinessFailureValue.failedAt))
      ? new Date(readinessFailureValue.failedAt).toISOString()
      : readinessState === "failed"
        ? readinessStartedAt
        : undefined;
  const readinessFailure = readinessState === "failed"
    ? {
        phase: readinessFailureValue?.phase === "initial-learning"
          ? "initial-learning" as const
          : "foundation" as const,
        message:
          typeof readinessFailureValue?.message === "string"
            ? readinessFailureValue.message.replace(/\0/g, "").trim().slice(0, 2_000) ||
              "Initialization failed."
            : "Initialization failed.",
        failedAt: readinessFailedAt!,
        retryable: true as const
      }
    : undefined;
  const readinessRecoveryValue = isRecord(readinessValue?.recovery)
    ? readinessValue.recovery
    : undefined;
  const recoveryFoundation = isRecord(readinessRecoveryValue?.foundation)
    ? readinessRecoveryValue.foundation
    : undefined;
  const basicBirth = recoveryFoundation?.basicBirthArchitectureSha256;
  const recoveryResources = Array.isArray(readinessRecoveryValue?.resources)
    ? readinessRecoveryValue.resources
    : undefined;
  const readinessRecovery =
    recoveryFoundation &&
    ["micro", "personal", "gpu", "workstation", "ultra-workstation"].includes(
      String(recoveryFoundation.hardwareTier)
    ) &&
    Array.isArray(recoveryFoundation.modalities) &&
    recoveryFoundation.modalities.every((value) =>
      ["vision", "image", "audio", "video"].includes(String(value))
    ) &&
    recoveryFoundation.origin === "ground-up" &&
    !Object.hasOwn(recoveryFoundation, "foundationModelId") &&
    (basicBirth === undefined || (typeof basicBirth === "string" && /^[a-f0-9]{64}$/.test(basicBirth))) &&
    recoveryResources &&
    recoveryResources.every((resource) =>
      isRecord(resource) &&
      ((resource.kind === "selection" &&
        typeof resource.selectionId === "string" &&
        SAFE_ID.test(resource.selectionId)) ||
        (resource.kind === "web" &&
          typeof resource.url === "string" &&
          resource.url.length <= 8_192 &&
          !resource.url.includes("\0")))
    )
      ? {
          foundation: {
            hardwareTier: recoveryFoundation.hardwareTier as "micro" | "personal" | "gpu" | "workstation" | "ultra-workstation",
            modalities: [...new Set(recoveryFoundation.modalities.map(String))] as Array<"vision" | "image" | "audio" | "video">,
            origin: "ground-up" as const,
            ...(basicBirth === undefined ? {} : { basicBirthArchitectureSha256: basicBirth })
          },
          resources: recoveryResources.map((resource) =>
            resource.kind === "selection"
              ? { kind: "selection" as const, selectionId: String(resource.selectionId) }
              : { kind: "web" as const, url: String(resource.url) }
          )
        }
      : undefined;
  const provenance = normalizedBrainProvenance(value.provenance);
  const conversationValue = isRecord(value.conversation)
    ? value.conversation
    : undefined;
  const conversation = conversationValue &&
    conversationValue.format === "omni-conversation-ledger" &&
    conversationValue.formatVersion === 1 &&
    [
      conversationValue.totalEntries,
      conversationValue.messageCount,
      conversationValue.actionCount,
      conversationValue.traceCount,
      conversationValue.headSequence,
      conversationValue.attentionEpoch
    ].every((entry) => Number.isSafeInteger(entry) && Number(entry) >= 0) &&
    typeof conversationValue.headSha256 === "string" &&
    /^[a-f0-9]{64}$/.test(conversationValue.headSha256)
      ? conversationValue as unknown as NonNullable<BrainDocument["conversation"]>
      : undefined;
  const activity = normalizedActivitySummary(value.activity);

  const brain: BrainDocument = {
    schemaVersion: BRAIN_SCHEMA_VERSION,
    releaseFormat: STABLE_RELEASE_FORMAT,
    id,
    name:
      typeof value.name === "string"
        ? value.name.trim().slice(0, 120) || "Imported mind"
        : "Imported mind",
    createdAt: typeof value.createdAt === "string" ? value.createdAt : now,
    updatedAt: typeof value.updatedAt === "string" ? value.updatedAt : now,
    readiness: {
      state: readinessState,
      startedAt: readinessStartedAt,
      attempt: Math.max(
        1,
        Math.round(boundNumber(readinessValue?.attempt, 1, 1, 1_000_000))
      ),
      ...(readinessCompletedAt ? { completedAt: readinessCompletedAt } : {}),
      ...(readinessFailure ? { failure: readinessFailure } : {}),
      ...(readinessRecovery ? { recovery: readinessRecovery } : {})
    },
    ...(provenance ? { provenance } : {}),
    lineage: {
      ...(Array.isArray(lineageValue.parentIds) ? { parentIds: lineageValue.parentIds.filter((id): id is string => typeof id === "string" && SAFE_ID.test(id)) } : {}),
      parentId:
        typeof lineageValue.parentId === "string" && SAFE_ID.test(lineageValue.parentId)
          ? lineageValue.parentId
          : undefined,
      rootId:
        typeof lineageValue.rootId === "string" && SAFE_ID.test(lineageValue.rootId)
          ? lineageValue.rootId
          : id,
      generation: Math.max(0, Math.round(boundNumber(lineageValue.generation, 0, 0, 1_000_000)))
    },
    config: {
      ...normalizeConfig(value.config, miniSource),
      // Ordinary saved brains use chat learning. Private side-chat and
      // staging owners retain their separate execution policy.
      ...(readinessState === "ready" && !isSideChatForkId(id) ? { onlineLearning: true } : {})
    },
    concepts: isRecord(value.concepts) ? (value.concepts as BrainDocument["concepts"]) : {},
    synapses: isRecord(value.synapses) ? (value.synapses as BrainDocument["synapses"]) : {},
    ideas: Array.isArray(value.ideas) ? (value.ideas as BrainDocument["ideas"]) : [],
    workingMemory: Array.isArray(value.workingMemory)
      ? (value.workingMemory as BrainDocument["workingMemory"])
      : [],
    liquidState: {
      values: Array.isArray(liquidValue.values)
        ? liquidValue.values.filter(
            (entry): entry is number => typeof entry === "number" && Number.isFinite(entry)
          )
        : Array.from({ length: 16 }, () => 0),
      timeConstants: Array.isArray(liquidValue.timeConstants)
        ? liquidValue.timeConstants.filter(
            (entry): entry is number => typeof entry === "number" && Number.isFinite(entry)
          )
        : Array.from({ length: 16 }, (_, index) => 0.25 + index * 0.05),
      lastUpdatedAt: typeof liquidValue.lastUpdatedAt === "string" ? liquidValue.lastUpdatedAt : now
    },
    messages: Array.isArray(value.messages) ? (value.messages as BrainDocument["messages"]) : [],
    traces: Array.isArray(value.traces) ? (value.traces as BrainDocument["traces"]) : [],
    ...(conversation ? { conversation } : {}),
    ...(activity ? { activity } : {}),
    trainingSources: Array.isArray(value.trainingSources)
      ? (value.trainingSources as BrainDocument["trainingSources"])
      : [],
    counters: {
      plasticityEvents: Math.max(
        0,
        Math.round(boundNumber(countersValue.plasticityEvents, 0, 0, Number.MAX_SAFE_INTEGER))
      ),
      inferenceCount: Math.max(
        0,
        Math.round(boundNumber(countersValue.inferenceCount, 0, 0, Number.MAX_SAFE_INTEGER))
      ),
      consolidationCycles: Math.max(
        0,
        Math.round(boundNumber(countersValue.consolidationCycles, 0, 0, Number.MAX_SAFE_INTEGER))
      )
    },
    toolPermissions: Array.isArray(value.toolPermissions)
      ? (value.toolPermissions as ToolPermissionRecord[])
      : clone(DEFAULT_TOOL_PERMISSIONS),
    journal: Array.isArray(value.journal) ? (value.journal as BrainDocument["journal"]) : [],
    originChecksum: typeof value.originChecksum === "string" ? value.originChecksum : undefined
  };
  brain.config.name = brain.name;
  return brain;
}

function originChecksumFor(brain: BrainDocument | Record<string, unknown>): string {
  // Readiness is an operational launch gate, not ancestral neural identity.
  // Excluding it also preserves origin verification for stable-v1 brains that
  // were created before the durable gate field existed.
  const {
    readiness: _readiness,
    provenance: _provenance,
    ...originState
  } = brain;
  return sha256(JSON.stringify({ ...originState, originChecksum: undefined }));
}

function assertOriginChecksum(value: unknown, label: string): string {
  if (!isRecord(value)) {
    throw new Error(`${label} is not a valid immutable state document.`);
  }
  // Verify the serialized state before normalizeBrain() applies newer defaults
  // or migrates compatibility aliases. The checksum binds the immutable state
  // that was actually written, so schema evolution must not make a legitimate
  // legacy origin unverifiable.
  const expected = originChecksumFor(value);
  if (value.originChecksum !== expected) {
    throw new Error(`${label} checksum does not match its immutable state.`);
  }
  return expected;
}

function assertUiNeuralOriginIdentity(originBrain: Pick<BrainDocument, "id" | "name">, originEngine: unknown): void {
  if (
    !isRecord(originEngine) ||
    originEngine.format !== "omni-cortex-engine" ||
    originEngine.release_format !== STABLE_RELEASE_FORMAT
  ) {
    return;
  }
  const engineConfig = isRecord(originEngine.config) ? originEngine.config : undefined;
  if (
    originEngine.brain_id !== originBrain.id ||
    originEngine.name !== originBrain.name ||
    (engineConfig?.name !== undefined && engineConfig.name !== originBrain.name)
  ) {
    throw new Error("The immutable UI origin does not match the immutable neural origin.");
  }
}

/** Reject imported weights from every non-native origin before installing files. */
export function assertNativeOmniEngineState(value: unknown, label: string): void {
  requireNoMiniRuntimeEvidence(value);
  if (isMiniArchiveState(value)) throw new Error(MINI_RUNTIME_UNAVAILABLE);
  assertGroundUpOmniEngineState(value, label);
}

/** Private full merge only; normal import never accepts this as its proof. */
export function assertSoloMiniFullMergeParent(value: unknown, label: string): void {
  if (!isRecord(value) || !isMiniArchiveState(value) || value.packed_ternary_manifest != null ||
      value.connected_regions != null || value.ultra_connected != null || value.basicNativeDomain != null) {
    throw new Error(`${label} must be an original solo Mini saved state.`);
  }
  requireSoloMiniMergeParentConfig(value.config);
  assertGroundUpOmniEngineState(value, label);
}

function assertMiniOmniEngineState(contents: Buffer, value: unknown, label: string, proof: SavedMiniRuntimeShape): void {
  if (!isRecord(value) || !isRecord(value.config) || !isMiniArchiveState(value) || value.brain_id !== proof.brainId ||
      sha256(contents) !== proof.metadataSha256 || value.packed_ternary_manifest != null ||
      value.basicNativeDomain != null || value.ultra_connected != null ||
      isRecord(value.substrate) && value.substrate.persistence != null) {
    throw new Error(`${label} does not describe its checked native Mini MSS role/owner closure.`);
  }
  assertGroundUpOmniEngineState(value, label);
}

function assertMiniOmniArchitecture(current: SavedMiniRuntimeShape, origin: SavedMiniRuntimeShape,
  currentBrain: BrainDocument, originBrain: BrainDocument): void {
  if (current.brainId !== currentBrain.id || origin.brainId !== originBrain.id ||
      current.descriptor.sha256 !== origin.descriptor.sha256 || origin.currentContextTokens !== origin.descriptor.shape.maxSequenceLength ||
      [currentBrain, originBrain].some(brain => brain.config.architectureChoice !== "mini" || brain.config.nativeArchitecture?.formatVersion !== 8 ||
        brain.config.nativeArchitecture.sha256 !== origin.descriptor.sha256)) {
    throw new Error("Mini archive current and immutable origins do not share their authenticated born architecture.");
  }
}

function assertMiniOmniExecutionArchive(state: unknown, execution: NativeExecutionArchive): boolean {
  const root = isRecord(state) ? state.native_execution : undefined;
  if (root != null && (!isRecord(root) || !execution.ordinaryRoot || root.brainId !== execution.ordinaryRoot.brainId ||
      root.checkpointId !== execution.ordinaryRoot.checkpointId)) {
    throw new Error("The selected Mini Root has no exact native execution capsule closure.");
  }
  const active = execution.active;
  return active !== undefined && execution.manifests.some(item => item.name === `.execution/${active.checkpointId}/m-${active.manifestSha256}.json` &&
    item.value.status === "suspended");
}

function assertGroundUpOmniEngineState(value: unknown, label: string): void {
  const state = isRecord(value) ? value : undefined;
  const config = isRecord(state?.config) ? state.config : undefined;
  const runtime = isRecord(state?.runtime_card) ? state.runtime_card : undefined;
  const packed = isRecord(state?.packed_ternary_manifest)
    ? state.packed_ternary_manifest
    : undefined;
  if (
    state?.format !== "omni-cortex-engine" ||
    state?.release_format !== STABLE_RELEASE_FORMAT ||
    config?.origin_kind !== "ground-up" ||
    Object.hasOwn(config ?? {}, "foundation_model_id") ||
    Object.hasOwn(config ?? {}, "foundationModelId") ||
    runtime?.origin_kind !== "ground-up" ||
    runtime?.pretrained !== false ||
    runtime?.baseFrozen !== false ||
    Object.hasOwn(runtime ?? {}, "foundationModelId") ||
    Object.hasOwn(state ?? {}, "starter_training_manifest") ||
    Object.hasOwn(runtime ?? {}, "starter_training_manifest") ||
    Object.hasOwn(runtime ?? {}, "pretrained_text_cortex") ||
    Object.hasOwn(state ?? {}, "foundation_cortex") ||
    Object.hasOwn(state ?? {}, "neural_sequence_memory") ||
    (state?.messages !== undefined && (
      !Array.isArray(state.messages) || state.messages.length > 0
    )) ||
    (state?.traces !== undefined && (
      !Array.isArray(state.traces) || state.traces.length > 0
    )) ||
    (packed !== undefined && packed.baseFrozen !== false) ||
    Object.hasOwn(packed ?? {}, "foundationModelId") ||
    Boolean(packed?.pretrainedTextCortex)
  ) {
    throw new Error(`${label} must contain only a locally initialized OmniCortex origin.`);
  }
}

export function brainMetrics(brain: BrainDocument): BrainMetrics {
  const synapses = Object.values(brain.synapses);
  const estimatedBytes = Buffer.byteLength(JSON.stringify(brain), "utf8");
  return {
    concepts: Object.keys(brain.concepts).length,
    synapses: synapses.length,
    activeSynapses: synapses.filter((synapse) => synapse.effectiveWeight !== 0).length,
    ideas: brain.ideas.length,
    messages: brain.conversation?.messageCount ?? brain.messages.length,
    trainingSources: brain.activity?.trainingSourceCount ?? brain.trainingSources.length,
    averageStability:
      synapses.length === 0
        ? 0
        : synapses.reduce((sum, synapse) => sum + synapse.stability, 0) / synapses.length,
    plasticityEvents: brain.counters.plasticityEvents,
    inferenceCount: brain.counters.inferenceCount,
    estimatedBytes
  };
}

function recoveryPointMetrics(
  brain: BrainDocument,
  persisted: PersistedSubstrateOverview | undefined,
  estimatedBytes: number
): BrainMetrics {
  const fallback = brainMetrics(brain);
  if (!persisted) return { ...fallback, estimatedBytes };
  const synapses =
    persisted.parameterAccounting?.dynamicSparseSynapses ??
    persisted.totals.synapses;
  return {
    ...fallback,
    concepts: persisted.totals.neurons,
    ideas: persisted.totals.assemblies,
    synapses,
    activeSynapses: Math.min(fallback.activeSynapses, synapses),
    estimatedBytes,
    ...(persisted.parameterAccounting
      ? { parameterAccounting: persisted.parameterAccounting }
      : {})
  };
}

async function snapshotStorageUsage(
  root: string,
  signal?: AbortSignal
): Promise<{
  files: number;
  logicalBytes: number;
  sharedBytes: number;
  physicalBytesAdded: number;
}> {
  const queue = [root];
  let files = 0;
  let logicalBytes = 0;
  let sharedBytes = 0;
  let physicalBytesAdded = 0;
  while (queue.length > 0) {
    signal?.throwIfAborted();
    const current = queue.shift()!;
    for (const entry of await readdir(current, { withFileTypes: true })) {
      signal?.throwIfAborted();
      const path = join(current, entry.name);
      const info = await lstat(path);
      if (info.isSymbolicLink()) {
        throw new Error("Recovery point materialization contains a symbolic link.");
      }
      if (info.isDirectory()) {
        queue.push(path);
        continue;
      }
      if (!info.isFile()) continue;
      files += 1;
      logicalBytes += info.size;
      if (info.nlink > 1) sharedBytes += info.size;
      else physicalBytesAdded += info.size;
    }
  }
  return { files, logicalBytes, sharedBytes, physicalBytesAdded };
}

async function pathExists(path: string): Promise<boolean> {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

const TRANSIENT_FILESYSTEM_CODES = new Set(["EACCES", "EBUSY", "ENOTEMPTY", "EPERM"]);
const BLOB_PROMOTION_RETRY_CODES = new Set([...TRANSIENT_FILESYSTEM_CODES, "EEXIST"]);

function filesystemErrorCode(error: unknown): string | undefined {
  return (error as NodeJS.ErrnoException | undefined)?.code;
}

async function retryFilesystemOperation<T>(
  operation: () => Promise<T>,
  retryCodes: ReadonlySet<string> = TRANSIENT_FILESYSTEM_CODES,
  attempts = 8
): Promise<T> {
  for (let attempt = 0; ; attempt += 1) {
    try {
      return await operation();
    } catch (error) {
      const retryable = retryCodes.has(filesystemErrorCode(error) ?? "");
      if (!retryable || attempt + 1 >= attempts) throw error;
      await new Promise<void>((resolveDelay) => {
        setTimeout(resolveDelay, Math.min(250, 25 * (attempt + 1)));
      });
    }
  }
}

async function removeFileWithRetry(path: string): Promise<void> {
  await retryFilesystemOperation(() => rm(path, { force: true }));
}

async function removeTreeWithRetry(path: string): Promise<void> {
  await retryFilesystemOperation(() =>
    rm(path, {
      recursive: true,
      force: true,
      maxRetries: 4,
      retryDelay: 50
    })
  );
}

async function verifiedExistingBlob(path: string, expectedHash: string): Promise<boolean> {
  let info;
  try {
    info = await lstat(path);
  } catch (error) {
    if (filesystemErrorCode(error) === "ENOENT") return false;
    throw error;
  }
  if (!info.isFile() || info.isSymbolicLink() || (await fileSha256(path)) !== expectedHash) {
    throw new Error("Content-addressed blob checksum failed.");
  }
  return true;
}

async function awaitAllOrThrow(operations: readonly Promise<unknown>[]): Promise<void> {
  const settled = await Promise.allSettled(operations);
  const failed = settled.find(
    (result): result is PromiseRejectedResult => result.status === "rejected"
  );
  if (failed) throw failed.reason;
}

async function atomicWrite(path: string, contents: string | Buffer, beforeCommit?: () => Promise<void>): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  const temporary = `${path}.${randomUUID()}.next`;
  if (beforeCommit) {
    // Keep a reviewed agent policy tied to its live authority until the actual
    // publication. Do not retry through a delayed replacement after a refusal.
    try {
      await writeFile(temporary, contents, { flag: "wx", mode: 0o600, flush: true });
      await beforeCommit();
      renameSync(temporary, path);
    } finally { await rm(temporary, { force: true }); }
    return;
  }
  const handle = await open(temporary, "wx", 0o600);
  try {
    await handle.writeFile(contents);
    await handle.sync();
  } finally {
    await handle.close();
  }

  try {
    await rename(temporary, path);
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code !== "EEXIST" && code !== "EPERM") {
      await rm(temporary, { force: true });
      throw error;
    }

    const backup = `${path}.bak`;
    if (await pathExists(path)) await rename(path, backup);
    try {
      await rename(temporary, path);
      await rm(backup, { force: true });
    } catch (replacementError) {
      if (await pathExists(backup)) await rename(backup, path);
      await rm(temporary, { force: true });
      throw replacementError;
    }
  }
}

async function inspectPackedTernaryDirectory(
  directory: string,
  label: string,
  overrides: Map<string, string> = new Map()
): Promise<StreamingPackedTernaryDirectory> {
  const directoryEntries = await readdir(directory, { withFileTypes: true });
  if (directoryEntries.some((entry) => !entry.isFile())) {
    throw new Error(`${label} packed ternary directory contains a non-file entry.`);
  }
  const inventory = new Set(directoryEntries.map((entry) => entry.name));
  const filePath = (name: string): string => {
    if (!inventory.has(name)) {
      throw new Error(`${label} packed ternary directory is missing ${name}.`);
    }
    return overrides.get(name) ?? join(directory, name);
  };
  const manifestBytes = await readFile(filePath("manifest.json"));
  const expectedManifestHash = (await readFile(filePath("manifest.sha256"), "ascii")).trim();
  if (
    !/^[a-f0-9]{64}$/.test(expectedManifestHash) ||
    sha256(manifestBytes) !== expectedManifestHash
  ) {
    throw new Error(`${label} packed ternary manifest checksum failed.`);
  }
  let parsed: unknown;
  const manifestText = manifestBytes.toString("utf8");
  try {
    parsed = JSON.parse(manifestText);
  } catch {
    throw new Error(`${label} packed ternary manifest is invalid.`);
  }
  if (
    !isRecord(parsed) ||
    parsed.format !== "omni-packed-ternary" ||
    ![1, 2].includes(Number(parsed.formatVersion)) ||
    typeof parsed.formatVersion !== "number" ||
    parsed.architecture !== "OmniCortex" ||
    !isRecord(parsed.encoding) ||
    parsed.encoding.bitsPerValue !== 2 ||
    parsed.encoding.byteOrder !== "four-values-lsb-first" ||
    parsed.encoding.reservedCode !== 3 ||
    parsed.encoding.paddingValue !== 0 ||
    !isRecord(parsed.encoding.codes) ||
    parsed.encoding.codes["-1"] !== 0 ||
    parsed.encoding.codes["0"] !== 1 ||
    parsed.encoding.codes["+1"] !== 2 ||
    !isRecord(parsed.coverage) ||
    parsed.coverage.complete !== true ||
    !Array.isArray(parsed.coverage.eligibleTensorNames) ||
    !Array.isArray(parsed.tensors) ||
    !Array.isArray(parsed.shards)
  ) {
    throw new Error(`${label} packed ternary manifest is incompatible.`);
  }
  // Python deliberately preserves float identity (for example `1.0`) while
  // JavaScript JSON.parse represents it as the number `1`. Normalize only
  // numeric lexemes before comparing canonical structure so key ordering,
  // whitespace, string escaping, and duplicate keys remain strictly checked.
  if (normalizeCanonicalJsonNumbers(manifestText) !== canonicalJson(parsed)) {
    throw new Error(`${label} packed ternary manifest is not canonical.`);
  }
  const claimedContentHash = parsed.contentSha256;
  if (
    typeof claimedContentHash !== "string" ||
    !/^[a-f0-9]{64}$/.test(claimedContentHash) ||
    sha256(canonicalManifestContentBytes(manifestText, claimedContentHash)) !== claimedContentHash
  ) {
    throw new Error(`${label} packed ternary content checksum failed.`);
  }
  const expectedNames = parsed.coverage.eligibleTensorNames;
  if (
    expectedNames.some((name) => typeof name !== "string" || !name) ||
    new Set(expectedNames).size !== expectedNames.length ||
    parsed.coverage.eligibleTensorCount !== expectedNames.length ||
    parsed.tensors.length !== expectedNames.length
  ) {
    throw new Error(`${label} packed ternary coverage contract is invalid.`);
  }
  const shardTable = new Map<string, { byteLength: number; sha256: string; path: string }>();
  for (const descriptor of parsed.shards) {
    if (
      !isRecord(descriptor) ||
      typeof descriptor.file !== "string" ||
      !/^(?:ternary|connections|parallel)-[0-9]{5,}-[a-f0-9]{16}\.bin$/.test(descriptor.file) ||
      typeof descriptor.byteLength !== "number" ||
      !Number.isSafeInteger(descriptor.byteLength) ||
      descriptor.byteLength < 0 ||
      typeof descriptor.sha256 !== "string" ||
      !/^[a-f0-9]{64}$/.test(descriptor.sha256) ||
      shardTable.has(descriptor.file)
    ) {
      throw new Error(`${label} packed ternary shard table is invalid.`);
    }
    const path = filePath(descriptor.file);
    const info = await lstat(path);
    if (
      !info.isFile() ||
      info.isSymbolicLink() ||
      info.size !== descriptor.byteLength ||
      (await streamFileSha256(path)) !== descriptor.sha256
    ) {
      throw new Error(`${label} packed ternary shard checksum failed.`);
    }
    shardTable.set(descriptor.file, {
      byteLength: descriptor.byteLength,
      sha256: descriptor.sha256,
      path
    });
  }
  const tensorNames: string[] = [];
  const usedShards = new Set<string>();
  for (const tensor of parsed.tensors) {
    if (
      !isRecord(tensor) ||
      typeof tensor.name !== "string" ||
      typeof tensor.shard !== "string" ||
      !tensor.shard.startsWith("ternary-") ||
      !shardTable.has(tensor.shard) ||
      usedShards.has(tensor.shard) ||
      !["projection", "dynamic-synapse"].includes(String(tensor.kind)) ||
      tensor.dtype !== "int8" ||
      !Array.isArray(tensor.shape) ||
      tensor.shape.some(
        (dimension) =>
          typeof dimension !== "number" || !Number.isSafeInteger(dimension) || dimension < 0
      ) ||
      typeof tensor.numel !== "number" ||
      !Number.isSafeInteger(tensor.numel) ||
      tensor.numel < 0 ||
      tensor.byteOffset !== 0 ||
      typeof tensor.byteLength !== "number" ||
      !Number.isSafeInteger(tensor.byteLength) ||
      tensor.byteLength < 0 ||
      typeof tensor.scale !== "number" ||
      !Number.isFinite(tensor.scale) ||
      tensor.scale <= 0 ||
      typeof tensor.sourceDtype !== "string" ||
      typeof tensor.packedSha256 !== "string" ||
      !/^[a-f0-9]{64}$/.test(tensor.packedSha256) ||
      typeof tensor.tensorSha256 !== "string" ||
      !/^[a-f0-9]{64}$/.test(tensor.tensorSha256)
    ) {
      throw new Error(`${label} packed ternary tensor table is invalid.`);
    }
    const shapeProduct = tensor.shape.reduce(
      (total, dimension) => total * (dimension as number),
      1
    );
    const shard = shardTable.get(tensor.shard)!;
    const expectedByteLength = Math.ceil(tensor.numel / 4);
    if (
      !Number.isSafeInteger(shapeProduct) ||
      shapeProduct !== tensor.numel ||
      tensor.byteLength !== expectedByteLength ||
      shard.byteLength !== expectedByteLength ||
      tensor.packedSha256 !== shard.sha256
    ) {
      throw new Error(`${label} packed ternary tensor shape or length is invalid.`);
    }
    const decodedDigest = createHash("sha256");
    decodedDigest.update(
      Buffer.from(JSON.stringify({ dtype: "int8", shape: tensor.shape }), "utf8")
    );
    decodedDigest.update(Buffer.from([0]));
    let decoded = 0;
    for await (const chunk of createReadStream(shard.path)) {
      const value = chunk as Buffer;
      const decodedChunk = Buffer.allocUnsafe(
        Math.min(tensor.numel - decoded, value.byteLength * 4)
      );
      let chunkDecoded = 0;
      for (let byteIndex = 0; byteIndex < value.byteLength; byteIndex += 1) {
        for (let slot = 0; slot < 4; slot += 1) {
          const code = (value[byteIndex]! >> (slot * 2)) & 0x03;
          if (decoded + chunkDecoded >= tensor.numel) {
            if (code !== 1) {
              throw new Error(`${label} packed ternary padding is non-canonical.`);
            }
          } else {
            if (code === 3) {
              throw new Error(`${label} packed ternary data uses the reserved code.`);
            }
            decodedChunk[chunkDecoded] = code === 0 ? 0xff : code === 1 ? 0 : 1;
            chunkDecoded += 1;
          }
        }
      }
      decoded += chunkDecoded;
      decodedDigest.update(decodedChunk.subarray(0, chunkDecoded));
    }
    if (decoded !== tensor.numel || decodedDigest.digest("hex") !== tensor.tensorSha256) {
      throw new Error(`${label} packed ternary decoded tensor checksum failed.`);
    }
    tensorNames.push(tensor.name);
    usedShards.add(tensor.shard);
    await verifyPackedConnectionCompanions(tensor, parsed.formatVersion as 1 | 2, shardTable, usedShards, label);
  }
  if (
    tensorNames.length !== expectedNames.length ||
    tensorNames.some((name, index) => name !== expectedNames[index]) ||
    usedShards.size !== shardTable.size
  ) {
    throw new Error(`${label} packed ternary coverage is incomplete.`);
  }
  const allowed = new Set(["manifest.json", "manifest.sha256", ...shardTable.keys()]);
  if ([...inventory].some((name) => !allowed.has(name))) {
    throw new Error(`${label} packed ternary directory contains an unlisted file.`);
  }
  return {
    formatVersion: parsed.formatVersion as 1 | 2,
    manifestSha256: expectedManifestHash,
    tensorCount: expectedNames.length,
    files: new Map([...allowed].map((name) => [name, filePath(name)]))
  };
}

export function resolveBrainDataRoot(
  userDataPath: string,
  override = process.env.OMNI_AGI_DATA_DIR
): string {
  const windowsLocal =
    process.platform === "win32" && process.env.LOCALAPPDATA
      ? join(resolve(process.env.LOCALAPPDATA), "OmniAGI")
      : undefined;
  const base = override?.trim()
    ? resolve(override.trim())
    : (windowsLocal ?? resolve(userDataPath));
  return join(base, "brains");
}

export interface BrainRepositoryCommitObserver {
  saved?(declaration: { brainId: string; storagePoolBytes: number }): void | Promise<void>;
  removed?(brainId: string): void | Promise<void>;
  error?(operation: "saved" | "removed", brainId: string, error: unknown): void;
}

export interface BrainPluginPortabilityHooks {
  cloneTrusted(sourceBrainId: string, targetBrainId: string): Promise<void>;
  exportBrain(brainId: string, mode: BrainExportMode, destination: string): Promise<PluginPortabilityExport | undefined>;
  validateImport(
    files: Map<string, string>,
    declaration: PluginPortabilityDeclaration,
    sourceBrainId: string
  ): Promise<ValidatedPluginPortabilityArchive>;
  adoptExternal(targetBrainId: string, archive: ValidatedPluginPortabilityArchive): Promise<void>;
  removeBrain(brainId: string): Promise<void>;
}

// The desktop's single-instance lock owns cross-process startup. Also serialize
// migration across repository objects in that host, before any new choice writes.
const ACTIVE_MODE_POLICY_MIGRATIONS = new Map<string, Promise<BrainActiveModeResult | undefined>>();

export interface RepositoryAgentDataFile {
  readonly relativePath: string; readonly path: string; readonly bytes: number; readonly sha256: string;
}
export interface RepositoryAgentDataInstallationBinding {
  readonly repositoryRoot: string; readonly brainDirectory: string; readonly engineDirectory: string;
  readonly targetBrainId: string; readonly kind: "import" | "clone"; readonly sourceBrainId?: string;
  readonly custody: BrainCloneHandle;
  readonly currentLocalStorage?: Readonly<{ mode: "auto" | "manual"; poolBytes: number }>;
  readonly files: readonly RepositoryAgentDataFile[];
}
const repositoryAgentDataKey = {}, repositoryAgentDataInstallations = new WeakMap<RepositoryAgentDataInstallation,
  { repository: BrainRepository; binding: Readonly<RepositoryAgentDataInstallationBinding>;
    accountingReceipt?: import("./sharedResourceRegistry").RepositoryAgentDataAccountingReceipt }>();
/** Actual unpublished destination custody. Import metadata can describe data,
 * but cannot construct this process-local installation or select a pool. */
export class RepositoryAgentDataInstallation {
  constructor(key: object, repository: BrainRepository, binding: RepositoryAgentDataInstallationBinding) {
    if (key !== repositoryAgentDataKey) throw new Error("Agent data installation has no actual Repository issuer.");
    repositoryAgentDataInstallations.set(this, { repository, binding: Object.freeze({ ...binding,
      ...(binding.currentLocalStorage ? { currentLocalStorage: Object.freeze({ ...binding.currentLocalStorage }) } : {}),
      files: Object.freeze(binding.files.map(file => Object.freeze({ ...file }))) }) });
    Object.freeze(this);
  }
  binding(): Readonly<RepositoryAgentDataInstallationBinding> {
    requireRepositoryAgentDataInstallation(this); return repositoryAgentDataInstallations.get(this)!.binding;
  }
  requireCurrent(): void {
    requireRepositoryAgentDataInstallation(this);
    repositoryAgentDataInstallations.get(this)!.repository.requireAgentDataInstallation(this);
  }
  async admitMetadata(bytes: number, purpose: string): Promise<void> {
    this.requireCurrent();
    await repositoryAgentDataInstallations.get(this)!.repository.admitAgentDataInstallationMetadata(this, bytes, purpose);
    this.requireCurrent();
  }
}
export function requireRepositoryAgentDataInstallation(value: unknown): asserts value is RepositoryAgentDataInstallation {
  if (!(value instanceof RepositoryAgentDataInstallation) || !repositoryAgentDataInstallations.has(value))
    throw new Error("Agent data accounting requires its actual privately issued Repository installation.");
}

export interface MiniConnectedIdentityStageInput {
  readonly repositoryRoot: string;
  readonly currentDirectory: string;
  readonly originDirectory: string;
  readonly storageDirectory: string;
  readonly sourceBrainId: string;
  readonly brainId: string;
  readonly sourceCurrentRootSha256: string;
  readonly sourceOriginRootSha256: string;
  readonly sourcePause?: MiniConnectedPausedSelection;
  readonly originalDescriptor: MiniConnectedNativeArchitectureDescriptor;
  readonly config: BrainConfig;
  readonly signal?: AbortSignal;
  readonly admit?: WholeBrainCatalogReadOptions["admit"];
}
export type MiniConnectedIdentityStager = (input: MiniConnectedIdentityStageInput) => Promise<SavedMiniConnectedReboundPair>;

interface MiniConnectedIdentitySelection {
  readonly directory: string;
  readonly document: BrainDocument;
  readonly rootSha256: string;
  readonly ledgers: MiniConnectedHostLedgerPaths;
  readonly ledgerSha256?: readonly [string, string];
  readonly assetReceipt?: (path: string) => { bytes: number; sha256: string } | undefined;
}
interface MiniConnectedIdentitySeed {
  readonly current: MiniConnectedIdentitySelection;
  readonly origin: MiniConnectedIdentitySelection;
  readonly descriptor: MiniConnectedNativeArchitectureDescriptor;
  readonly workspace?: Awaited<ReturnType<typeof learningWorkspaceArchive>>;
  readonly recoveryPoints?: Readonly<{ directory: string; files: Readonly<Record<string, { bytes: number; sha256: string }>> }>;
  readonly live?: true;
  readonly forkPolicy?: ReturnType<ToolPermissionStore["captureInstalledForkPolicy"]>;
  readonly controllingParent?: MiniConnectedForkControllerLineage;
  readonly agentFork?: Readonly<{ rootSha256: string; checkpointId: string; manifestSha256: string }>;
  readonly requireCurrent: () => Promise<void>;
}

export class BrainRepository {
  private miniConnectedIdentityStager?: MiniConnectedIdentityStager;
  private readonly connectedMiniReadSources = new WeakMap<BrainDocument, SavedMiniConnectedSource>();
  private readonly connectedMiniImageOwners = new WeakMap<BrainDocument, Readonly<{ bytes: number; sha256: string; stat: BigIntStats }>>();
  private readonly issuedConnectedMiniReadSources = new WeakSet<SavedMiniConnectedSource>();
  private readonly connectedMiniOutputDocuments = new WeakMap<BrainDocument, ChatOutputReceiveSource>();
  private readonly agentDataInstallations = new Map<string, RepositoryAgentDataInstallation>();
  requireAgentDataInstallation(installation: RepositoryAgentDataInstallation): void {
    requireRepositoryAgentDataInstallation(installation);
    const state = repositoryAgentDataInstallations.get(installation)!;
    if (state.repository !== this || state.binding.repositoryRoot !== this.root ||
        state.binding.brainDirectory !== this.brainDirectory(state.binding.targetBrainId) ||
        this.agentDataInstallations.get(state.binding.targetBrainId) !== installation)
      throw new Error("Agent destination installation lost its actual unpublished Repository custody.");
  }
  async admitAgentDataInstallationMetadata(installation: RepositoryAgentDataInstallation, bytes: number, purpose: string): Promise<void> {
    this.requireAgentDataInstallation(installation);
    await this.admitMetadataTransfer(bytes, purpose);
    this.requireAgentDataInstallation(installation);
  }
  private async accountCopiedAgentData(document: BrainDocument, kind: "import" | "clone", source?: BrainDocument,
    operation?: BrainStorageOperationHooks, custody?: BrainCloneHandle): Promise<BrainDocument> {
    const brainDirectory = this.brainDirectory(document.id), engineDirectory = join(brainDirectory, "engine");
    if (!await pathExists(engineDirectory)) return document;
    const files = new Map<string, RepositoryAgentDataFile>(), engines = [{ path: engineDirectory, prefix: "engine" }];
    const visited = new Set<string>(), options = this.catalogReadOptions(operation?.signal);
    const add = async (relativePath: string, path: string, sha256: string) => {
      await this.admitMetadataTransfer(1024, "agent destination file index");
      const before = await lstat(path);
      if (!before.isFile() || before.isSymbolicLink() || !Number.isSafeInteger(before.size))
        throw new Error("Agent destination accounting has an unsafe physical file.");
      const named = join(brainDirectory, ...relativePath.split("/"));
      if (await realpath(named) !== await realpath(path)) throw new Error("Agent destination file escaped its actual copied namespace.");
      files.set(relativePath, Object.freeze({ relativePath, path: named, bytes: before.size, sha256 }));
    };
    const directories = async (path: string, pattern: RegExp): Promise<string[]> => {
      if (!await pathExists(path)) return [];
      const info = await lstat(path);
      if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Agent copied source tree contains an unsafe directory.");
      const result: string[] = [];
      for (const entry of await readdir(path, { withFileTypes: true })) {
        if (!pattern.test(entry.name)) continue;
        if (!entry.isDirectory() || entry.isSymbolicLink()) throw new Error("Agent copied source tree contains a non-directory source.");
        await this.admitMetadataTransfer(1024, "agent source directory index"); result.push(entry.name);
      }
      return result;
    };
    // Enumerate only managed engine namespaces, never uploaded file trees or
    // neural blob contents. All retained generations occupy real disk even
    // when they are historical, and must not disappear from accounting.
    for (let index = 0; index < engines.length; index++) {
      operation?.signal.throwIfAborted();
      const engine = engines[index]!, canonical = await realpath(engine.path);
      if (visited.has(canonical)) continue;
      const info = await lstat(engine.path);
      if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Agent accounting has an unsafe engine root.");
      visited.add(canonical);
      const data = await savedAgentOperationFiles(engine.path, options);
      for (const [relative, path] of data) {
        const digest = /([a-f0-9]{64})\.(?:json|jsonl|utf8)$/.exec(relative)?.[1];
        if (!digest) throw new Error("Agent destination file has no exact immutable digest.");
        await add(`${engine.prefix}/${relative}`, path, digest);
        if (/\/request-/.test(relative)) {
          const { record } = await readAgentOperationRecord(path, bytes => this.admitMetadataTransfer(bytes, "agent destination request"));
          if (record.format !== "omni-agent-operation-request") throw new Error("Agent destination request has another data kind.");
          await add(`${engine.prefix}/${record.intent.path}`, join(engine.path, ...record.intent.path.split("/")), record.intent.sha256);
        }
      }
      const origin = join(engine.path, "origin");
      if (await pathExists(origin)) engines.push({ path: origin, prefix: `${engine.prefix}/origin` });
      const connected = join(engine.path, "ultra-connected");
      for (const key of await directories(connected, /^[a-f0-9]{64}$/)) {
        const child = join(connected, key), prefix = `${engine.prefix}/ultra-connected/${key}`;
        if (await pathExists(join(child, "source", "engine"))) engines.push({ path: join(child, "source", "engine"), prefix: `${prefix}/source/engine` });
        for (const generation of await directories(join(child, "current"), /^gen-[a-f0-9]{32}$/)) {
          if (await pathExists(join(child, "current", generation, "engine"))) engines.push({
            path: join(child, "current", generation, "engine"), prefix: `${prefix}/current/${generation}/engine` });
        }
      }
      const publications = join(origin, "ultra-metadata-publications");
      for (const key of await directories(publications, /^[a-f0-9]{64}$/)) if (await pathExists(join(publications, key, "engine")))
        engines.push({ path: join(publications, key, "engine"), prefix: `${engine.prefix}/origin/ultra-metadata-publications/${key}/engine` });
    }
    if (!files.size) return document;
    requireBrainCloneHandle(custody);
    await custody.validate();
    const owned = custody.binding();
    if (owned.targetId !== document.id || owned.root !== await realpath(this.root) ||
        (kind === "import" ? owned.kind !== "import" : owned.kind !== "fork" && owned.kind !== "duplicate"))
      throw new Error("Agent data accounting belongs to another actual installation custody.");
    let installation = this.agentDataInstallations.get(document.id);
    if (!installation) {
      installation = new RepositoryAgentDataInstallation(repositoryAgentDataKey, this, {
        repositoryRoot: this.root, brainDirectory, engineDirectory, targetBrainId: document.id, kind, custody,
        ...(kind === "clone" && source ? { sourceBrainId: source.id, currentLocalStorage: {
          mode: source.config.storagePoolMode, poolBytes: source.config.storagePoolBytes } } : {}), files: [...files.values()]
      });
      // Keep the actual installation before any host policy or admission await.
      this.agentDataInstallations.set(document.id, installation);
    }
    installation.requireCurrent();
    if (!this.hostPolicyOptions.accountAgentData)
      throw new Error("Retained agent data installation awaits actual local RCC storage accounting before this identity can be published.");
    const receipt = await this.hostPolicyOptions.accountAgentData(installation);
    const accounting: typeof import("./sharedResourceRegistry") = await import("./sharedResourceRegistry");
    accounting.requireRepositoryAgentDataAccountingReceipt(receipt, installation);
    // This actual charge/alias commit is no longer an uncommitted copy. A
    // later ordinary cancellation, document-write failure or publication ACK
    // must preserve it even when that error did not originate in Registry.
    repositoryAgentDataInstallations.get(installation)!.accountingReceipt = receipt;
    const selected = receipt.require(installation);
    return { ...document, config: { ...document.config, storagePoolMode: selected.storagePoolMode,
      storagePoolBytes: selected.sharedStoragePoolBytes } };
  }
  private async retainsAgentDataAccounting(error: unknown, targetBrainId: string): Promise<boolean> {
    const current = this.agentDataInstallations.get(targetBrainId);
    const accepted = current ? repositoryAgentDataInstallations.get(current) : undefined;
    if (accepted?.repository === this && accepted.accountingReceipt) return true;
    const { repositoryAgentDataErrorInstallation } = await import("./sharedResourceRegistry");
    const installation = repositoryAgentDataErrorInstallation(error);
    if (!installation || this.agentDataInstallations.get(targetBrainId) !== installation) return false;
    const binding = installation.binding();
    return binding.repositoryRoot === this.root && binding.targetBrainId === targetBrainId &&
      binding.brainDirectory === this.brainDirectory(targetBrainId);
  }
  private readonly nativeEvolutionWriterContext = new AsyncLocalStorage<NativeEvolutionInstallationWriter>();
  private readonly nativeEvolutionWriters = new WeakMap<NativeEvolutionInstallationWriter, {
    selection: VerifiedNativeEvolutionSelection; active: boolean; pending?: Promise<unknown>; snapshotId?: string; suspension?: unknown;
  }>();
  readonly root: string;
  readonly toolPermissionStore: ToolPermissionStore;
  private unlearningSourceFences?: Pick<UnlearningSourceFenceStore, "read" | "assertSnapshotAllowed" | "sourceMatcher" | "filterModelSources">;

  setUnlearningSourceFenceStore(store: Pick<UnlearningSourceFenceStore, "read" | "assertSnapshotAllowed" | "sourceMatcher" | "filterModelSources">): void {
    this.unlearningSourceFences = store;
  }
  /** Source snapshots cannot roll the installation's negative learning policy back. */
  async assertUnlearningSnapshotAllowed(brainId: string, engineDirectory = join(this.brainDirectory(brainId), "engine")): Promise<void> {
    if (!this.unlearningSourceFences || !await this.unlearningSourceFences.read(brainId)) return;
    const { value } = await readWholeBrainCatalogMetadata(join(engineDirectory, "brain.json"), this.catalogReadOptions());
    await this.unlearningSourceFences.assertSnapshotAllowed(brainId, isRecord(value) ? value.unlearningSourceFence : undefined);
  }
  private async unlearningValues<T extends { id: string }>(brainId: string, kind: "message" | "trace" | "action", values: T[]): Promise<T[]> {
    if (!this.unlearningSourceFences || !values.length) return values;
    const permits = await this.unlearningSourceFences.sourceMatcher(brainId);
    return values.filter(value => {
      const row = value as unknown as Record<string, unknown>;
      const turn = row.turnId ?? row.chatTurnId ?? row.turn_id;
      return permits(`host-${kind}`, ConversationLedger.logicalId(kind, row, `${kind}:${value.id}`),
        ConversationLedger.payloadSha256(value), typeof turn === "string" ? turn : undefined);
    });
  }
  private async unlearningModelEntries(brainId: string, entries: ConversationLedgerEntry[]): Promise<ConversationLedgerEntry[]> {
    if (!this.unlearningSourceFences || !entries.length) return entries;
    return this.unlearningSourceFences.filterModelSources(brainId, entries, entry => {
      const value = (entry.message ?? entry.action ?? entry.trace) as unknown as Record<string, unknown> | undefined;
      if (!value) return undefined;
      const turn = value.turnId ?? value.chatTurnId ?? value.turn_id;
      const projection = entry.message ? [entry.message.content, entry.message.ponderSelfReports] : entry.trace ??
        (entry.action ? [entry.action.action, entry.action.execution?.output, entry.action.execution?.error, entry.action.error] : undefined);
      return { store: `host-${entry.kind}`, logicalId: ConversationLedger.logicalId(entry.kind, value, entry.id),
        payloadSha256: entry.payloadSha256, turnId: typeof turn === "string" ? turn : undefined, projection };
    });
  }
  private async unlearningJournals(brainId: string, entries: JournalEntry[], purpose: "storage" | "model" = "storage"): Promise<JournalEntry[]> {
    if (!this.unlearningSourceFences || !entries.length) return entries;
    const permits = await this.unlearningSourceFences.sourceMatcher(brainId, purpose);
    return entries.filter(entry => permits("activity-journal", entry.id, sha256(JSON.stringify(entry))));
  }
  /** Main-owned automatic producers use actual provenance, not model arguments. */
  async automaticLearningSourceAllowed(brainId: string, store: NativeUnlearningSourceSelection["store"], logicalId: string,
    payloadSha256: string, turnId?: string): Promise<boolean> {
    if (!this.unlearningSourceFences) return true;
    const permits = await this.unlearningSourceFences.sourceMatcher(brainId, "model");
    return permits(store, logicalId, payloadSha256, turnId);
  }
  async automaticLearningTurnAllowed(brainId: string, turnId?: string): Promise<boolean> {
    if (!this.unlearningSourceFences || !await this.unlearningSourceFences.read(brainId)) return true;
    if (!turnId) return false; // Old unattributed control answers are not new input proof.
    const permits = await this.unlearningSourceFences.sourceMatcher(brainId, "model");
    return permits("host-action", `derived-turn:${turnId}`, "0".repeat(64), turnId);
  }
  private pluginPortability?: BrainPluginPortabilityHooks;
  private ultraPortability?: UltraCompleteRebindTransport;
  private pendingMediaData?: SpillPoolAuthority;
  private readonly cloneCustody: BrainCloneCustody;
  private cloneRecovery?: Promise<void>;
  private activeModePolicyReady = false;
  private readonly cloneReadOwner = new AsyncLocalStorage<string>();

  constructor(root: string, private readonly commitObserver?: BrainRepositoryCommitObserver,
    private readonly hostPolicyOptions: { toolPermissionRoot?: string; bootstrapToolPermissions?: boolean;
      beforeSavedDataAccess?: () => void; catalogAdmission?: WholeBrainCatalogReadOptions["admit"];
      beforeRemoveBrain?: (brainId: string) => Promise<void>;
      accountAgentData?: (installation: RepositoryAgentDataInstallation) => Promise<import("./sharedResourceRegistry").RepositoryAgentDataAccountingReceipt>;
      beforeRemoveAgentData?: (intent: BrainCloneRemovalIntent) => Promise<boolean>;
      retireAgentData?: (proof: BrainCloneRemovalProof) => Promise<boolean> } = {}) {
    this.root = resolve(root);
    this.toolPermissionStore = new ToolPermissionStore(hostPolicyOptions.toolPermissionRoot ?? this.root);
    this.cloneCustody = new BrainCloneCustody(this.root, {
      beforeRemove: async intent => this.hostPolicyOptions.beforeRemoveAgentData
        ? this.hostPolicyOptions.beforeRemoveAgentData(intent) : intent.binding().accountingOperationId ? false : true,
      removedProof: async proof => this.hostPolicyOptions.retireAgentData
        ? this.hostPolicyOptions.retireAgentData(proof) : proof.binding().accountingOperationId ? false : true,
      removed: async id => {
        await this.toolPermissionStore.removeIdentity(id);
        // Bootstrap installs plugin hooks after the first repository scan.
        // Retain custody until those installation-private selections can also
        // be retired; a later scan never needs to touch another instance.
        if (!this.pluginPortability) return false;
        await this.pluginPortability.removeBrain(id); return true;
      },
      warning: error => console.warn("Incomplete copy preserved or cleanup pending:", error)
    });
  }

  configurePluginPortability(hooks: BrainPluginPortabilityHooks): void {
    this.pluginPortability = hooks;
    this.cloneRecovery = undefined;
  }

  configureUltraPortability(transport: UltraCompleteRebindTransport): void {
    this.ultraPortability = transport;
  }

  /** Only Main attaches its dedicated stage-only actor; saved data cannot. */
  attachMiniConnectedIdentityStager(stage: MiniConnectedIdentityStager): void {
    if (typeof stage !== "function" || this.miniConnectedIdentityStager && this.miniConnectedIdentityStager !== stage)
      throw new Error("Connected Mini identity staging needs its original attached Main actor.");
    this.miniConnectedIdentityStager = stage;
  }

  /** Trusted Main injection, not a saved setting or imported access token. */
  configurePendingMediaDataAccess(authority: SpillPoolAuthority): void {
    this.pendingMediaData = requireSpillPoolAuthority(authority);
  }

  async recoverIncompleteClones(): Promise<void> { await this.cloneCustody.recover(); }

  private catalogReadOptions(signal?: AbortSignal, includePendingMediaData = true): WholeBrainCatalogReadOptions {
    return { signal, admit: this.hostPolicyOptions.catalogAdmission,
      ...(includePendingMediaData && this.pendingMediaData ? { pendingMediaData: requireSpillPoolAuthority(this.pendingMediaData) } : {}) };
  }

  async admitMetadataTransfer(bytes: number, purpose: string): Promise<void> {
    await admitWholeBrainCatalogMemory({ admit: this.hostPolicyOptions.catalogAdmission }, bytes, purpose);
  }

  private teacherMetadataAdmission(signal?: AbortSignal): NonNullable<ApiTeacherMediaIo["admitMetadata"]> {
    return async (bytes, purpose, requestedSignal) => {
      signal?.throwIfAborted(); requestedSignal?.throwIfAborted();
      await this.admitMetadataTransfer(bytes, purpose);
      signal?.throwIfAborted(); requestedSignal?.throwIfAborted();
    };
  }

  private async validateTeacherArchiveSources(sources: Iterable<[string, StreamingZipSource]>, stagingParent: string,
    operation?: BrainStorageOperationHooks): Promise<boolean> {
    const stage = await mkdtemp(join(stagingParent, ".teacher-media-archive-validation-"));
    try { return await validateApiTeacherMediaArchiveSources(sources, stage, {
      signal: operation?.signal, admitMetadata: this.teacherMetadataAdmission(operation?.signal),
      checkDisk: async bytes => { operation?.signal.throwIfAborted(); await operation?.checkDisk(this.root, bytes); await ensureDiskReserve(this.root, bytes); operation?.signal.throwIfAborted(); }
    }); } finally { await rm(stage, { recursive: true, force: true }); }
  }

  private mcpTaskOptions(operation?: BrainStorageOperationHooks): McpTaskCustodyOptions {
    return { ...this.catalogReadOptions(operation?.signal), checkDisk: async bytes => {
      await operation?.checkDisk(this.root, bytes); await ensureDiskReserve(this.root, bytes);
    } };
  }

  private async copyMcpTaskSnapshot(sourceEngine: string, targetEngine: string,
    operation?: BrainStorageOperationHooks): Promise<Map<string, string>> {
    const stage = await mkdtemp(join(this.root, ".mcp-task-capture-"));
    try {
      const snapshot = await captureMcpTaskCustody(sourceEngine, join(stage, "engine"), this.mcpTaskOptions(operation));
      await rm(join(targetEngine, MCP_TASK_DIRECTORY), { recursive: true, force: true });
      for (const [local, source] of snapshot) {
        operation?.signal.throwIfAborted(); const bytes = (await lstat(source)).size;
        await this.mcpTaskOptions(operation).checkDisk?.(bytes);
        await copyMutableFileIsolated(source, join(targetEngine, ...local.split("/")), { expectedSha256: await streamFileSha256(source) });
      }
      return mcpTaskCustodyFiles(targetEngine, this.mcpTaskOptions(operation));
    } finally { await rm(stage, { recursive: true, force: true }); }
  }

  private async observeCommittedBrain(brain: BrainDocument): Promise<void> {
    try {
      await this.commitObserver?.saved?.({
        brainId: brain.id,
        storagePoolBytes: brain.config.storagePoolBytes
      });
    } catch (error) {
      this.observeCommitError("saved", brain.id, error);
    }
  }

  private async observeRemovedBrain(brainId: string): Promise<void> {
    try {
      await this.commitObserver?.removed?.(brainId);
    } catch (error) {
      this.observeCommitError("removed", brainId, error);
    }
  }

  private observeCommitError(operation: "saved" | "removed", brainId: string, error: unknown): void {
    // A resource observer is not checkpoint authority. The file has already
    // committed/been removed, so a handler failure must not make a caller retry
    // the neural mutation or mistake a confirmed deletion for an intact mind.
    try {
      this.commitObserver?.error?.(operation, brainId, error);
      console.warn(`Committed brain ${operation} observer pending for ${brainId}:`, error);
    } catch {
      // Even a diagnostic failure cannot roll back a completed filesystem fact.
    }
  }

  async initialize(): Promise<void> {
    await Promise.all([
      mkdir(this.root, { recursive: true }),
      mkdir(join(this.root, ".trash"), { recursive: true }),
      mkdir(join(this.root, ".blobs"), { recursive: true }),
      mkdir(join(this.root, ".blob-leases"), { recursive: true }),
      this.toolPermissionStore.initialize()
    ]);
    this.cloneRecovery ??= this.recoverIncompleteClones().catch(error => { this.cloneRecovery = undefined; throw error; });
    await this.cloneRecovery;
  }

  async toolPermissionSnapshot(
    brainId: string,
    bootstrap?: readonly ToolPermissionRecord[]
  ): Promise<ToolPermissionSnapshot> {
    const id = requireSafeId(brainId);
    const documentPath = this.documentPath(id);
    await access(documentPath);
    // On the first stable-host-policy read, preserve a validated locally saved
    // pre-store policy. Once the installation-private store exists, read()
    // ignores this projection, so later neural/snapshot bytes can never regain
    // authority. External imports/full merges establish policy explicitly.
    const savedProjection = this.hostPolicyOptions.bootstrapToolPermissions === false ? DEFAULT_TOOL_PERMISSIONS
      : bootstrap ?? (await this.readExistingBrainDocument(id, documentPath, await readFile(documentPath, "utf8"))).toolPermissions
        ?? DEFAULT_TOOL_PERMISSIONS;
    return this.toolPermissionStore.read(
      id,
      savedProjection
    );
  }

  async updateToolPermission(
    brainId: string,
    toolId: string,
    label: string,
    level: ToolPermissionRecord["level"],
    options: ToolPermissionMutationOptions
  ): Promise<ToolPermissionSnapshot> {
    const brain = await this.get(brainId);
    return this.toolPermissionStore.update(
      brain.id,
      toolId,
      label,
      level,
      brain.toolPermissions ?? DEFAULT_TOOL_PERMISSIONS,
      options
    );
  }

  async ensureToolPermission(
    brainId: string,
    toolId: string,
    label: string,
    level: ToolPermissionRecord["level"],
    requestId: string
  ): Promise<ToolPermissionSnapshot> {
    const brain = await this.get(brainId);
    return this.toolPermissionStore.ensure(
      brain.id,
      toolId,
      label,
      level,
      brain.toolPermissions ?? DEFAULT_TOOL_PERMISSIONS,
      requestId
    );
  }

  async reconcileToolPermissionCeiling(
    brainId: string,
    toolId: string,
    label: string,
    level: ToolPermissionRecord["level"],
    requestId: string
  ): Promise<ToolPermissionSnapshot> {
    const brain = await this.get(brainId);
    return this.toolPermissionStore.reconcileCeiling(
      brain.id,
      toolId,
      label,
      level,
      brain.toolPermissions ?? DEFAULT_TOOL_PERMISSIONS,
      requestId
    );
  }

  async betaReviewComplete(): Promise<boolean> {
    try {
      const value = JSON.parse(
        await readFile(join(this.root, BETA_REVIEW_FILE), "utf8")
      ) as unknown;
      return (
        isRecord(value) &&
        value.releaseFormat === STABLE_RELEASE_FORMAT &&
        typeof value.reviewedAt === "string"
      );
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return false;
      return false;
    }
  }

  async enumerateManagedBetaBrains(): Promise<ManagedBetaBrain[]> {
    await this.initialize();
    const entries = await readdir(this.root, { withFileTypes: true });
    const candidates: ManagedBetaBrain[] = [];
    for (const entry of entries) {
      if (!entry.isDirectory() || !SAFE_ID.test(entry.name)) continue;
      const directory = join(this.root, entry.name);
      const documentPath = join(directory, "brain.json");
      if (!(await pathExists(documentPath))) continue;
      let document: Record<string, unknown> | undefined;
      try {
        const parsed = JSON.parse(await readFile(documentPath, "utf8")) as unknown;
        document = isRecord(parsed) ? parsed : undefined;
      } catch {
        document = undefined;
      }
      const name =
        typeof document?.name === "string" && document.name.trim()
          ? document.name.trim().slice(0, 120)
          : entry.name;
      if (!document) {
        candidates.push({
          id: entry.name,
          name,
          path: directory,
          reason: "invalid-document"
        });
        continue;
      }
      if (document.releaseFormat !== STABLE_RELEASE_FORMAT) {
        candidates.push({
          id: entry.name,
          name,
          path: directory,
          reason: "beta-document"
        });
        continue;
      }
      const enginePath = join(directory, "engine", "brain.json");
      if (!(await pathExists(enginePath))) continue;
      try {
        const engineState = JSON.parse(await readFile(enginePath, "utf8")) as unknown;
        if (!isRecord(engineState) || engineState.release_format !== STABLE_RELEASE_FORMAT) {
          candidates.push({
            id: entry.name,
            name,
            path: directory,
            reason: "beta-engine"
          });
        }
      } catch {
        candidates.push({
          id: entry.name,
          name,
          path: directory,
          reason: "beta-engine"
        });
      }
    }
    return candidates.sort((left, right) => left.id.localeCompare(right.id));
  }

  async deleteManagedBetaBrains(ids: string[], explicitlyConfirmed: boolean): Promise<string[]> {
    if (!explicitlyConfirmed) {
      throw new Error("Permanent beta deletion requires explicit confirmation.");
    }
    const requested = [...new Set(ids.map((id) => requireSafeId(id)))];
    const candidates = new Map(
      (await this.enumerateManagedBetaBrains()).map((candidate) => [candidate.id, candidate])
    );
    const rootPath = await realpath(this.root);
    const deleted: string[] = [];
    for (const id of requested) {
      const candidate = candidates.get(id);
      if (!candidate) {
        throw new Error(`Managed beta brain "${id}" is no longer eligible for deletion.`);
      }
      const targetPath = await realpath(candidate.path);
      if (dirname(targetPath) !== rootPath || basename(targetPath) !== id) {
        throw new Error("Managed beta deletion escaped the app data root.");
      }
      const info = await stat(targetPath);
      if (!info.isDirectory()) {
        throw new Error(`Managed beta brain "${id}" is not a directory.`);
      }
      await this.hostPolicyOptions.beforeRemoveBrain?.(id);
      await rm(targetPath, { recursive: true, force: false });
      await this.observeRemovedBrain(id);
      deleted.push(id);
    }
    return deleted;
  }

  async completeBetaReview(disposition: "kept" | "deleted" | "none", ids: string[]): Promise<void> {
    await this.initialize();
    await atomicWrite(
      join(this.root, BETA_REVIEW_FILE),
      JSON.stringify(
        {
          releaseFormat: STABLE_RELEASE_FORMAT,
          reviewedAt: new Date().toISOString(),
          disposition,
          managedBrainIds: [...new Set(ids.map((id) => requireSafeId(id)))]
        },
        null,
        2
      )
    );
  }

  async storeBlob(contents: Buffer): Promise<string> {
    await this.initialize();
    const hash = sha256(contents);
    const destination = join(this.root, ".blobs", hash);
    const temporary = join(this.root, ".blobs", `.incoming-${randomUUID()}`);
    try {
      // Never write directly to the digest path. A concurrent loser can see an
      // EEXIST result while the winner's write is still in progress and would
      // otherwise return a pointer to a partial file. Fully materialize a
      // private temporary and atomically promote it, validating any winner.
      await writeFile(temporary, contents, { flag: "wx", mode: 0o600 });
      await retryFilesystemOperation(async () => {
        if (await verifiedExistingBlob(destination, hash)) return;
        try {
          await rename(temporary, destination);
        } catch (error) {
          if (await verifiedExistingBlob(destination, hash)) return;
          throw error;
        }
      }, BLOB_PROMOTION_RETRY_CODES);
      if (!(await verifiedExistingBlob(destination, hash))) {
        throw new Error("Content-addressed blob promotion failed.");
      }
      await removeFileWithRetry(temporary);
      return hash;
    } catch (error) {
      await removeFileWithRetry(temporary);
      throw error;
    }
  }

  async getBlob(hash: string): Promise<Buffer> {
    if (!/^[a-f0-9]{64}$/.test(hash)) throw new Error("Invalid content-addressed blob hash.");
    const contents = await readFile(join(this.root, ".blobs", hash));
    if (sha256(contents) !== hash) throw new Error("Content-addressed blob checksum failed.");
    return contents;
  }

  async storeFileAsBlob(
    path: string,
    operation?: BrainStorageOperationHooks
  ): Promise<string> {
    await this.initialize();
    operation?.signal.throwIfAborted();
    const sourceInfo = await lstat(path);
    if (!sourceInfo.isFile() || sourceInfo.isSymbolicLink()) {
      throw new Error("Content-addressed source is not a safe regular file.");
    }
    const hash = await fileSha256(path, operation?.signal);
    operation?.signal.throwIfAborted();
    const destination = join(this.root, ".blobs", hash);
    if (await verifiedExistingBlob(destination, hash)) return hash;
    await operation?.checkDisk(this.root, sourceInfo.size);
    const temporary = join(this.root, ".blobs", `.incoming-${randomUUID()}`);
    try {
      // App-managed source files remain mutable. Copy into the immutable blob
      // store; hard-linking the source here would let a later in-place write
      // corrupt every snapshot and bundle reference sharing that inode.
      // COPYFILE_FICLONE uses filesystem COW where available and safely falls
      // back to a copy elsewhere, avoiding a second physical allocation on
      // APFS/Btrfs without sharing the mutable inode.
      await copyFile(path, temporary, fsConstants.COPYFILE_FICLONE);
      if (await fileSha256(temporary, operation?.signal) !== hash) {
        throw new Error("Content-addressed source changed during snapshotting.");
      }
      await retryFilesystemOperation(async () => {
        // Concurrent copy-on-write operations often promote the same immutable
        // tensor. Windows reports that collision as EPERM rather than EEXIST,
        // so only accept it after validating the winner's type and digest.
        if (await verifiedExistingBlob(destination, hash)) return;
        try {
          await rename(temporary, destination);
        } catch (error) {
          if (await verifiedExistingBlob(destination, hash)) return;
          throw error;
        }
      }, BLOB_PROMOTION_RETRY_CODES);
      await removeFileWithRetry(temporary);
      return hash;
    } catch (error) {
      await removeFileWithRetry(temporary);
      throw error;
    }
  }

  private async adoptFileAsBlob(
    path: string,
    operation?: BrainStorageOperationHooks
  ): Promise<{ hash: string; bytes: number; physicalBytesAdded: number }> {
    await this.initialize();
    operation?.signal.throwIfAborted();
    const sourceInfo = await lstat(path);
    if (!sourceInfo.isFile() || sourceInfo.isSymbolicLink()) {
      throw new Error("Copy-on-write source is not a safe regular file.");
    }
    const hash = await fileSha256(path);
    operation?.signal.throwIfAborted();
    const destination = join(this.root, ".blobs", hash);
    let physicalBytesAdded = 0;
    if (!(await verifiedExistingBlob(destination, hash))) {
      const temporary = join(this.root, ".blobs", `.incoming-${randomUUID()}`);
      try {
        try {
          // The source is protected by its BrainWrite lock. Promoting a hard
          // link first consumes no second copy; future neural saves atomically
          // replace their live path and therefore preserve blob immutability.
          await link(path, temporary);
        } catch (error) {
          const code = (error as NodeJS.ErrnoException).code;
          if (![
            "EXDEV",
            "EPERM",
            "EACCES",
            "ENOTSUP"
          ].includes(code ?? "")) {
            throw error;
          }
          await operation?.checkDisk(this.root, sourceInfo.size);
          await copyFile(path, temporary);
          physicalBytesAdded = sourceInfo.size;
        }
        if ((await fileSha256(temporary)) !== hash) {
          throw new Error("Copy-on-write source changed during promotion.");
        }
        try {
          await rename(temporary, destination);
        } catch (error) {
          if (!(await verifiedExistingBlob(destination, hash))) throw error;
        }
      } finally {
        await removeFileWithRetry(temporary);
      }
    }
    if (!(await verifiedExistingBlob(destination, hash))) {
      throw new Error("Copy-on-write blob promotion failed.");
    }
    const [liveInfo, blobInfo] = await Promise.all([
      stat(path),
      stat(destination)
    ]);
    if (
      liveInfo.dev !== blobInfo.dev ||
      liveInfo.ino !== blobInfo.ino ||
      liveInfo.nlink < 2 ||
      blobInfo.nlink < 2
    ) {
      await this.linkBlobTo(hash, path);
    }
    const adopted = await stat(path);
    if (adopted.size !== sourceInfo.size || adopted.nlink < 2) {
      throw new Error("Copy-on-write source adoption failed.");
    }
    return { hash, bytes: sourceInfo.size, physicalBytesAdded };
  }

  async linkBlobTo(
    hash: string,
    destination: string,
    operation?: BrainStorageOperationHooks
  ): Promise<void> {
    const source = join(this.root, ".blobs", hash);
    if (!/^[a-f0-9]{64}$/.test(hash) || (await fileSha256(source)) !== hash) {
      throw new Error("Content-addressed blob checksum failed.");
    }
    const sourceInfo = await stat(source);
    await mkdir(dirname(destination), { recursive: true });
    const temporary = `${destination}.${randomUUID()}.next`;
    try {
      await link(source, temporary);
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (!["EXDEV", "EPERM", "EACCES", "ENOTSUP"].includes(code ?? "")) throw error;
      await operation?.checkDisk(this.root, sourceInfo.size);
      await copyFile(source, temporary);
    }
    if ((await stat(temporary)).size !== sourceInfo.size) {
      await rm(temporary, { force: true });
      throw new Error("Copy-on-write blob materialization failed.");
    }
    try {
      await rename(temporary, destination);
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (code !== "EEXIST" && code !== "EPERM") {
        await rm(temporary, { force: true });
        throw error;
      }
      const backup = `${destination}.bak`;
      if (await pathExists(destination)) await rename(destination, backup);
      try {
        await rename(temporary, destination);
        await rm(backup, { force: true });
      } catch (replacementError) {
        if (await pathExists(backup)) await rename(backup, destination);
        throw replacementError;
      }
    }
  }

  /**
   * Move an instance's immutable neural origin onto the repository-wide
   * content-addressed store. The live checkpoint is intentionally excluded:
   * it remains an independently writable identity. Identical origins from
   * separate builds therefore occupy one physical blob per content hash while
   * every instance keeps its own recoverable path.
   */
  async deduplicateImmutableOrigin(id: string): Promise<ImmutableOriginStorageReport> {
    await this.initialize();
    const origin = join(this.brainDirectory(id), "engine", "origin");
    const rootInfo = await lstat(origin).catch((error: NodeJS.ErrnoException) => {
      if (error.code === "ENOENT") return undefined;
      throw error;
    });
    if (!rootInfo) {
      return { files: 0, logicalBytes: 0, contentHashes: 0, sharedFiles: 0 };
    }
    if (!rootInfo.isDirectory() || rootInfo.isSymbolicLink()) {
      throw new Error("The immutable neural origin is not a safe directory.");
    }

    const files: string[] = [];
    const visit = async (directory: string): Promise<void> => {
      const entries = await readdir(directory, { withFileTypes: true });
      for (const entry of entries.sort((left, right) => left.name.localeCompare(right.name))) {
        const path = join(directory, entry.name);
        if (entry.isSymbolicLink()) {
          throw new Error("The immutable neural origin contains a symbolic link.");
        }
        if (entry.isDirectory()) {
          await visit(path);
          continue;
        }
        if (!entry.isFile()) {
          throw new Error("The immutable neural origin contains an unsupported filesystem entry.");
        }
        files.push(path);
      }
    };
    await visit(origin);

    let logicalBytes = 0;
    let sharedFiles = 0;
    const hashes = new Set<string>();
    // Process sequentially so a partial I/O failure never exposes a large fan
    // out of replacements. Each individual replacement remains atomic.
    for (const path of files) {
      const info = await lstat(path);
      if (!info.isFile() || info.isSymbolicLink()) {
        throw new Error("The immutable neural origin changed during deduplication.");
      }
      logicalBytes += info.size;
      const hash = await this.storeFileAsBlob(path);
      hashes.add(hash);
      await this.linkBlobTo(hash, path);
      const materialized = await stat(path);
      if (materialized.nlink > 1) sharedFiles += 1;
    }
    return {
      files: files.length,
      logicalBytes,
      contentHashes: hashes.size,
      sharedFiles
    };
  }

  private async recordReferencedBundleLease(
    destination: string,
    hashes: Iterable<string>
  ): Promise<void> {
    const unique = [...new Set(hashes)].sort();
    if (unique.some((hash) => !/^[a-f0-9]{64}$/.test(hash))) {
      throw new Error("A lightweight export contains an invalid local blob reference.");
    }
    const resolvedDestination = resolve(destination);
    const leaseId = sha256(resolvedDestination);
    await atomicWrite(
      join(this.root, ".blob-leases", `${leaseId}.json`),
      JSON.stringify(
        {
          format: "omni-local-blob-lease",
          formatVersion: 1,
          bundlePath: resolvedDestination,
          hashes: unique,
          createdAt: new Date().toISOString()
        },
        null,
        2
      )
    );
  }

  private async existingReferencedBundleHashes(destination: string): Promise<string[]> {
    const path = join(this.root, ".blob-leases", `${sha256(resolve(destination))}.json`);
    if (!await pathExists(path)) return [];
    const { value } = await readWholeBrainCatalogMetadata(path, this.catalogReadOptions());
    if (!isRecord(value) || value.format !== "omni-local-blob-lease" || value.formatVersion !== 1 ||
        value.bundlePath !== resolve(destination) || !Array.isArray(value.hashes) ||
        value.hashes.some((hash: unknown) => typeof hash !== "string" || !/^[a-f0-9]{64}$/.test(hash))) {
      throw new Error("Cannot replace an archive with an unverified existing local blob lease.");
    }
    return value.hashes as string[];
  }

  private async resolveConnectedMiniReference(receipt: { sha256: string; bytes: number }): Promise<string> {
    if (!/^[a-f0-9]{64}$/.test(receipt.sha256) || !Number.isSafeInteger(receipt.bytes) || receipt.bytes < 0)
      throw new Error("Connected Mini local blob receipt is invalid.");
    const requested = join(this.root, ".blobs"), owner = await lstat(requested);
    if (!owner.isDirectory()) throw new Error("Connected Mini local blob store is not an owned directory.");
    const root = await realpath(requested), path = join(root, receipt.sha256);
    const info = await lstat(path).catch((error: NodeJS.ErrnoException) => { if (error.code !== "ENOENT") throw error; });
    if (!info?.isFile() || info.size !== receipt.bytes || await realpath(path) !== path)
      throw new Error(`Connected Mini local blob is unavailable or changed: ${receipt.sha256}.`);
    return path;
  }

  private async activeLeaseHashes(): Promise<Set<string> | undefined> {
    const protectedHashes = new Set<string>();
    const leaseRoot = join(this.root, ".blob-leases");
    const entries = await readdir(leaseRoot, { withFileTypes: true });
    for (const entry of entries) {
      if (!entry.isFile() || !/^[a-f0-9]{64}\.json$/.test(entry.name)) {
        // An unknown entry could be a reference record from a newer version.
        // Disable collection instead of risking a still-needed blob.
        return undefined;
      }
      const path = join(leaseRoot, entry.name);
      let value: unknown;
      try {
        value = JSON.parse(await readFile(path, "utf8"));
      } catch {
        return undefined;
      }
      if (
        !isRecord(value) ||
        value.format !== "omni-local-blob-lease" ||
        value.formatVersion !== 1 ||
        typeof value.bundlePath !== "string" ||
        !Array.isArray(value.hashes) ||
        value.hashes.some((hash) => typeof hash !== "string" || !/^[a-f0-9]{64}$/.test(hash))
      ) {
        return undefined;
      }
      const bundleInfo = await lstat(value.bundlePath).catch(() => undefined);
      if (!bundleInfo?.isFile() || bundleInfo.isSymbolicLink()) {
        await rm(path, { force: true });
        continue;
      }
      for (const hash of value.hashes as string[]) protectedHashes.add(hash);
    }
    return protectedHashes;
  }

  private async collectUnreferencedBlobs(): Promise<{
    removedSharedBlobs: number;
    reclaimedBytes: number;
  }> {
    return withLocalBlobCustody(this.root, () => this.collectUnreferencedBlobsUnlocked());
  }

  private async collectUnreferencedBlobsUnlocked(): Promise<{ removedSharedBlobs: number; reclaimedBytes: number }> {
    const protectedHashes = await this.activeLeaseHashes();
    if (!protectedHashes) return { removedSharedBlobs: 0, reclaimedBytes: 0 };

    // Raw-source archives are referenced from stable brain documents rather
    // than hard-linked into every instance. Protect every exact digest found
    // in a live document in addition to filesystem link counts and export
    // leases.
    const collectStrings = (value: unknown): void => {
      if (typeof value === "string") {
        if (/^[a-f0-9]{64}$/.test(value)) protectedHashes.add(value);
        return;
      }
      if (Array.isArray(value)) {
        for (const entry of value) collectStrings(entry);
        return;
      }
      if (isRecord(value)) {
        for (const entry of Object.values(value)) collectStrings(entry);
      }
    };
    const entries = await readdir(this.root, { withFileTypes: true });
    for (const entry of entries) {
      if (!entry.isDirectory() || !SAFE_ID.test(entry.name)) continue;
      try {
        collectStrings(JSON.parse(await readFile(this.documentPath(entry.name), "utf8")));
        // Complete merges retain source references in parent histories, not
        // necessarily the compact current UI document. Their verified local
        // payload namespace keeps the common source resolver's CAS alive.
        const shared = join(this.brainDirectory(entry.name), "merge", "shared-blobs");
        if (await pathExists(shared)) {
          const info = await lstat(shared);
          if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Unsafe connected shared-blob directory.");
          for (const blob of await readdir(shared, { withFileTypes: true })) {
            if (!blob.isFile() || blob.isSymbolicLink() || !/^[a-f0-9]{64}$/.test(blob.name)) throw new Error("Invalid connected shared-blob reference.");
            if (await streamFileSha256(join(shared, blob.name)) !== blob.name) throw new Error("Connected shared-blob checksum failed.");
            protectedHashes.add(blob.name);
          }
        }
      } catch {
        // A live but unreadable instance is reason to collect nothing.
        return { removedSharedBlobs: 0, reclaimedBytes: 0 };
      }
    }

    const blobRoot = join(this.root, ".blobs");
    const blobRootPath = await realpath(blobRoot);
    let removedSharedBlobs = 0;
    let reclaimedBytes = 0;
    for (const entry of await readdir(blobRoot, { withFileTypes: true })) {
      if (!entry.isFile() || !/^[a-f0-9]{64}$/.test(entry.name)) continue;
      if (protectedHashes.has(entry.name)) continue;
      const path = join(blobRoot, entry.name);
      const info = await lstat(path);
      if (!info.isFile() || info.isSymbolicLink() || info.nlink > 1) continue;
      if (dirname(await realpath(path)) !== blobRootPath || basename(path) !== entry.name) {
        throw new Error("Shared-blob collection escaped its exact storage directory.");
      }
      await rm(path, { force: false });
      removedSharedBlobs += 1;
      reclaimedBytes += info.size;
    }
    return { removedSharedBlobs, reclaimedBytes };
  }

  private async copyPackedTernaryDirectory(
    source: string,
    destination: string,
    operation?: BrainStorageOperationHooks
  ): Promise<StreamingPackedTernaryDirectory | undefined> {
    operation?.signal.throwIfAborted();
    if (!(await pathExists(join(source, "manifest.json")))) return undefined;
    const packed = await inspectPackedTernaryDirectory(source, "Source");
    const temporary = `${destination}.${randomUUID()}.next`;
    const backup = `${destination}.${randomUUID()}.bak`;
    await mkdir(temporary, { recursive: true });
    try {
      for (const [name, sourcePath] of packed.files) {
        operation?.signal.throwIfAborted();
        await operation?.checkpoint({
          phase: "materializing",
          label: `Linking packed inference file ${name}`
        });
        const hash = await this.storeFileAsBlob(sourcePath, operation);
        await this.linkBlobTo(hash, join(temporary, name), operation);
      }
      if (await pathExists(destination)) await rename(destination, backup);
      try {
        await rename(temporary, destination);
        await rm(backup, { recursive: true, force: true });
      } catch (error) {
        if (await pathExists(backup)) await rename(backup, destination);
        throw error;
      }
    } finally {
      await rm(temporary, { recursive: true, force: true });
    }
    await inspectPackedTernaryDirectory(destination, "Copied");
    return packed;
  }

  private async copySubstrateSnapshot(
    sourceEngine: string,
    destinationEngine: string,
    metadata: unknown,
    operation?: BrainStorageOperationHooks
  ): Promise<string | undefined> {
    const prefix = "substrate/snapshot";
    const snapshot = await collectSubstrateSnapshot(
      sourceEngine,
      prefix,
      metadata,
      operation?.signal,
      operation
        ? (files) => operation.checkpoint({
            phase: "planning",
            label: `Validating persisted neural connections · ${files.toLocaleString()} files`
          })
        : undefined
    );
    if (!snapshot) return undefined;
    const destination = join(destinationEngine, "substrate");
    const temporary = `${destination}.${randomUUID()}.next`;
    const backup = `${destination}.${randomUUID()}.bak`;
    await mkdir(temporary, { recursive: true });
    try {
      for (const source of snapshot.sources) {
        operation?.signal.throwIfAborted();
        const relative = source.name.slice(`${prefix}/`.length);
        const target = join(temporary, ...relative.split("/"));
        if (relative === "manifest.json") {
          const bytes = source.sourcePath
            ? (await lstat(source.sourcePath)).size
            : source.contents!.byteLength;
          await operation?.checkDisk(this.root, bytes);
          await operation?.checkpoint({
            phase: "materializing",
            label: "Copying private neural substrate pointer"
          });
          if (source.sourcePath) {
            await copyMutableFileIsolated(source.sourcePath, target);
          } else {
            await writeMutableFileIsolated(target, source.contents!);
          }
          continue;
        }
        const hash = source.sourcePath
          ? await this.storeFileAsBlob(source.sourcePath, operation)
          : await this.storeBlob(Buffer.from(source.contents!));
        await operation?.checkpoint({
          phase: "materializing",
          label: `Linking neural substrate ${relative}`
        });
        await this.linkBlobTo(
          hash,
          target,
          operation
        );
      }
      if (await pathExists(destination)) await rename(destination, backup);
      try {
        await rename(temporary, destination);
        await rm(backup, { recursive: true, force: true });
      } catch (error) {
        if (await pathExists(backup)) await rename(backup, destination);
        throw error;
      }
    } finally {
      await rm(temporary, { recursive: true, force: true });
    }
    await collectSubstrateSnapshot(destinationEngine, prefix, metadata);
    return sha256(canonicalJson(snapshot.pointer));
  }

  private async copySavedContinuation(
    sourceEngine: string,
    destinationEngine: string,
    metadata: unknown,
    operation?: BrainStorageOperationHooks,
    destinationHost = dirname(destinationEngine),
    nativeSelection?: VerifiedNativeEvolutionSelection
  ): Promise<{ paths: string[]; hashes: string[] }> {
    const paths: string[] = [];
    const hashes: string[] = [];
    const native = isUltraSavedState(metadata);
    const selection = nativeSelection ? nativeEvolutionSelectionCustody(nativeSelection) : undefined;
    if (selection && (!native || selection.sourceEngine !== sourceEngine || !isRecord(metadata) ||
        canonicalJson(metadata.ultra_state) !== canonicalJson(selection.sourceParent))) {
      throw new Error("Native snapshot source differs from its main-issued candidate selection.");
    }
    if (native) {
      const archive = await collectUltraStateFiles(sourceEngine, String((metadata as Record<string, unknown>).brain_id), this.catalogReadOptions(operation?.signal));
      const installed = await stageUltraStateFiles(archive, destinationEngine, {
        ...this.catalogReadOptions(operation?.signal), checkDisk: async bytes => {
          if (operation) await operation.checkDisk(this.root, bytes);
          else await ensureDiskReserve(this.root, bytes);
        }
      });
      for (const [relative, source] of [...installed.files].sort(([left], [right]) => left.localeCompare(right))) {
        paths.push(`engine/${relative}`); hashes.push(await fileSha256(source));
      }
      for (const [relative, source] of await collectUltraExecutionIdentityProofs(sourceEngine, metadata, this.catalogReadOptions(operation?.signal))) {
        const target = join(destinationEngine, ...relative.split("/")), digest = await fileSha256(source);
        if (operation) await operation.checkDisk(this.root, (await lstat(source)).size);
        else await ensureDiskReserve(this.root, (await lstat(source)).size);
        await copyMutableFileIsolated(source, target, { expectedSha256: digest });
        paths.push(`engine/${relative}`); hashes.push(digest);
      }
      // A private candidate owns new neural bytes, not a newly authored birth.
      // Keep the current brain's exact immutable original and lineage proof.
      const origin = await this.copyUltraBirth(selection?.currentEngine ?? sourceEngine, destinationEngine, destinationHost,
        String((metadata as Record<string, unknown>).brain_id), selection?.currentMetadata ?? metadata, operation);
      paths.push(...origin.paths); hashes.push(...origin.hashes);
    }
    const working = join(sourceEngine, "state", "working-memory.sqlite3");
    const targetWorking = join(destinationEngine, "state", "working-memory.sqlite3");
    if (!native && await pathExists(working)) {
      await snapshotSavedSqlite(working, targetWorking, operation);
      validateSavedWorkingPages(targetWorking, metadata);
      paths.push("engine/state/working-memory.sqlite3");
      hashes.push(await fileSha256(targetWorking));
    } else if (!native) {
      validateSavedWorkingPages(undefined, metadata);
      await rm(targetWorking, { force: true });
    }
    const joint = native ? new Map<string, string>() : await savedJointGenerationFiles(metadata, (kind, relative) =>
      join(sourceEngine, "state", ...(kind === "joint" ? ["ingestion-joint"] : []), ...relative.split("/"))
    );
    for (const [relative, source] of [...joint].sort(([left], [right]) => left.localeCompare(right))) {
      operation?.signal.throwIfAborted();
      const hash = await this.storeFileAsBlob(source, operation);
      const target = join(destinationEngine, "state", "ingestion-joint", ...relative.split("/"));
      await this.linkBlobTo(hash, target, operation);
      paths.push(`engine/state/ingestion-joint/${relative}`);
      hashes.push(hash);
    }
    for (const [name, source] of await savedToolIntentFiles(sourceEngine)) {
      operation?.signal.throwIfAborted();
      const hash = await this.storeFileAsBlob(source, operation);
      await this.linkBlobTo(hash, join(destinationEngine, "operational-tool-intents", name), operation);
      paths.push(`engine/operational-tool-intents/${name}`);
      hashes.push(hash);
    }
    for (const [relative, source] of await savedActionEvidenceFiles(sourceEngine)) {
      operation?.signal.throwIfAborted();
      const hash = await this.storeFileAsBlob(source, operation);
      await this.linkBlobTo(hash, join(destinationEngine, "action-result-learning", ...relative.split("/")), operation);
      paths.push(`engine/action-result-learning/${relative}`); hashes.push(hash);
    }
    for (const [relative, source] of await savedAgentOperationFiles(sourceEngine, this.catalogReadOptions(operation?.signal))) {
      operation?.signal.throwIfAborted();
      const hash = await this.storeFileAsBlob(source, operation);
      await this.linkBlobTo(hash, join(destinationEngine, ...relative.split("/")), operation);
      paths.push(`engine/${relative}`); hashes.push(hash);
    }
    for (const [relative, source] of await savedEvolutionContinuationFiles(selection?.currentEngine ?? sourceEngine)) {
      operation?.signal.throwIfAborted();
      const hash = await this.storeFileAsBlob(source, operation);
      await this.linkBlobTo(hash, join(destinationEngine, ...relative.split("/")), operation);
      paths.push(`engine/${relative}`); hashes.push(hash);
    }
    const archive = await savedEvolutionArchive(dirname(selection?.currentEngine ?? sourceEngine));
    if (archive) {
      const hash = await this.storeFileAsBlob(archive, operation);
      await this.linkBlobTo(hash, join(destinationHost, "evolution", "archive.json"), operation);
      paths.push("evolution/archive.json"); hashes.push(hash);
    }
    for (const [relative, source] of await savedConceptIdViewFiles(sourceEngine)) {
      operation?.signal.throwIfAborted();
      const hash = await this.storeFileAsBlob(source, operation);
      await this.linkBlobTo(hash, join(destinationEngine, ...relative.split("/")), operation);
      paths.push(`engine/${relative}`);
      hashes.push(hash);
    }
    for (const [relative, source] of await savedGeometryHoldoutFiles(metadata, sourceEngine, operation?.signal)) {
      operation?.signal.throwIfAborted();
      const hash = await this.storeFileAsBlob(source, operation);
      await this.linkBlobTo(hash, join(destinationEngine, ...relative.split("/")), operation);
      paths.push(`engine/${relative}`);
      hashes.push(hash);
    }
    for (const [relative, source] of await savedAppObservationAuditFiles(metadata, sourceEngine, { signal: operation?.signal })) {
      operation?.signal.throwIfAborted();
      const hash = await this.storeFileAsBlob(source, operation);
      if (hash !== basename(relative, ".jsonl")) throw new Error("Current App audit changed while saving its continuation.");
      await this.linkBlobTo(hash, join(destinationEngine, ...relative.split("/")), operation);
      paths.push(`engine/${relative}`); hashes.push(hash);
    }
    if (!isRecord(metadata) || typeof metadata.brain_id !== "string") {
      throw new Error("Whole-brain catalog snapshot needs exact engine metadata.");
    }
    // Recovery selects an exact older inspection closure. Remove only the
    // private staged copy so later live, unreferenced shards cannot survive.
    await rm(join(destinationEngine, "whole-brain-catalog"), { recursive: true, force: true });
    const catalog = await adoptWholeBrainCatalog(sourceEngine, metadata, metadata,
      metadata.brain_id, { sameIdentity: true, ...this.catalogReadOptions(operation?.signal) });
    for (const file of catalog.files.values()) {
      operation?.signal.throwIfAborted();
      const hash = file.sourcePath ? await this.storeFileAsBlob(file.sourcePath, operation)
        : await this.storeBlob(Buffer.from(file.contents!));
      if (hash !== file.sha256) throw new Error("Whole-brain catalog changed during snapshot materialization.");
      await this.linkBlobTo(hash, join(destinationEngine, ...file.relativePath.split("/")), operation);
      paths.push(`engine/${file.relativePath}`); hashes.push(hash);
    }
    for (const [local, path] of await this.copyMcpTaskSnapshot(sourceEngine, destinationEngine, operation)) {
      paths.push(`engine/${local}`); hashes.push(await fileSha256(path));
    }
    const execution = await snapshotNativeExecution(sourceEngine, destinationEngine, {
      sourceBrainId: String((metadata as Record<string, unknown>).brain_id), targetMetadataPath: join(sourceEngine, "brain.json"),
      clearIfAbsent: true, signal: operation?.signal, checkDisk: async bytes => { await operation?.checkDisk(this.root, bytes); }
    });
    for (const [relative, source] of [...execution].sort(([a], [b]) => a.localeCompare(b))) {
      paths.push(`engine/${relative}`); hashes.push(await fileSha256(source));
    }
    return { paths, hashes };
  }

  private async copyMutableStateSnapshot(
    sourceEngine: string,
    destinationEngine: string,
    metadata: unknown,
    operation?: BrainStorageOperationHooks
  ): Promise<string | undefined> {
    const prefix = "mutable/snapshot";
    const snapshot = await collectMutableStateSnapshot(
      sourceEngine,
      prefix,
      metadata,
      operation?.signal,
      operation
        ? (files) => operation.checkpoint({
            phase: "planning",
            label: `Validating mutable neural state · ${files.toLocaleString()} files`
          })
        : undefined,
      undefined,
      this.catalogReadOptions(operation?.signal)
    );
    if (!snapshot) return undefined;
    const destination = join(destinationEngine, "state");
    const temporary = `${destination}.${randomUUID()}.next`;
    const backup = `${destination}.${randomUUID()}.bak`;
    await mkdir(temporary, { recursive: true });
    try {
      for (const source of snapshot.sources) {
        operation?.signal.throwIfAborted();
        const relative = source.name.slice(`${prefix}/`.length);
        const target = join(temporary, ...relative.split("/"));
        if (relative === "replay.sqlite3" && source.sourcePath) {
          await snapshotSavedSqlite(source.sourcePath, target, operation);
          continue;
        }
        if (relative === "manifest.json") {
          const bytes = source.sourcePath
            ? (await lstat(source.sourcePath)).size
            : source.contents!.byteLength;
          await operation?.checkDisk(this.root, bytes);
          await operation?.checkpoint({
            phase: "materializing",
            label: "Copying private mutable-state pointer"
          });
          if (source.sourcePath) {
            await copyMutableFileIsolated(source.sourcePath, target);
          } else {
            await writeMutableFileIsolated(target, source.contents!);
          }
          continue;
        }
        const hash = source.sourcePath
          ? await this.storeFileAsBlob(source.sourcePath, operation)
          : await this.storeBlob(Buffer.from(source.contents!));
        await operation?.checkpoint({
          phase: "materializing",
          label: `Linking mutable neural state ${relative}`
        });
        await this.linkBlobTo(
          hash,
          target,
          operation
        );
      }
      if (await pathExists(destination)) await rename(destination, backup);
      try {
        await rename(temporary, destination);
        await rm(backup, { recursive: true, force: true });
      } catch (error) {
        if (await pathExists(backup)) await rename(backup, destination);
        throw error;
      }
    } finally {
      await rm(temporary, { recursive: true, force: true });
    }
    await collectMutableStateSnapshot(destinationEngine, prefix, metadata, operation?.signal, undefined, undefined,
      this.catalogReadOptions(operation?.signal));
    return sha256(canonicalJson(snapshot.pointer));
  }

  private async copyArtifactSnapshot(
    sourceEngine: string,
    destinationEngine: string,
    brainId: string,
    operation?: BrainStorageOperationHooks
  ): Promise<string | undefined> {
    operation?.signal.throwIfAborted();
    const sourceDirectory = join(sourceEngine, "artifacts");
    const sourceStore = await ArtifactIndexStore.openExisting(
      sourceDirectory,
      brainId
    );
    if (!sourceStore) return undefined;
    let artifacts: ReturnType<ArtifactIndexStore["snapshot"]>["artifacts"];
    try {
      artifacts = sourceStore.snapshot().artifacts;
    } finally {
      sourceStore.close();
    }
    const destinationDirectory = join(destinationEngine, "artifacts");
    await rm(destinationDirectory, { recursive: true, force: true });
    await mkdir(destinationDirectory, { recursive: true });
    for (const artifact of artifacts) {
      operation?.signal.throwIfAborted();
      const name = basename(artifact.relativePath);
      const sourcePath = join(sourceDirectory, name);
      const info = await lstat(sourcePath);
      if (
        !info.isFile() ||
        info.isSymbolicLink() ||
        info.size !== artifact.bytes ||
        await fileSha256(sourcePath) !== artifact.sha256
      ) {
        throw new Error(`Generated artifact failed recovery-point integrity: ${name}`);
      }
      await operation?.checkpoint({
        phase: "materializing",
        label: `Linking generated artifact ${name}`
      });
      const hash = await this.storeFileAsBlob(sourcePath, operation);
      await this.linkBlobTo(
        hash,
        join(destinationDirectory, name),
        operation
      );
    }
    await ArtifactIndexStore.replace(
      destinationDirectory,
      brainId,
      artifacts
    );
    return sha256(serializeArtifactIndex(brainId, artifacts));
  }

  /** The worker seals native owner rebinding; this host preserves non-neural assets. */
  private async copyUltraBirth(sourceEngine: string, destinationEngine: string, destinationHost: string,
    brainId: string, metadata: unknown, operation?: BrainStorageOperationHooks): Promise<{ paths: string[]; hashes: string[] }> {
    if (!isUltraConnectedSavedState(metadata)) return { paths: [], hashes: [] };
    const options = this.catalogReadOptions(operation?.signal);
    const archive = await collectUltraConnectedOrigin(sourceEngine, brainId, { ...options, allowAncestralIdentity: true });
    const current = await readWholeBrainCatalogMetadata(join(sourceEngine, "brain.json"), options);
    if (sha256(current.raw) !== archive.currentMetadataSha256 || !isRecord(current.value) || !isRecord(metadata) ||
        canonicalJson(current.value.ultra_state) !== canonicalJson(metadata.ultra_state)) {
      throw new Error("Native merged source changed before immutable birth copying.");
    }
    const paths: string[] = [], hashes: string[] = [];
    for (const file of verifiedUltraConnectedOriginFiles(archive)) {
      operation?.signal.throwIfAborted();
      if (!safeUltraBirthPath(file.relativePath)) throw new Error("Native merged origin returned an unsupported storage path.");
      const target = file.relativePath.startsWith("engine/")
        ? join(destinationEngine, ...file.relativePath.slice(7).split("/"))
        : join(destinationHost, ...file.relativePath.split("/"));
      if (operation) await operation.checkDisk(this.root, file.bytes);
      else await ensureDiskReserve(this.root, file.bytes);
      await copyMutableFileIsolated(file.sourcePath, target, { expectedSha256: file.sha256 });
      paths.push(file.relativePath); hashes.push(file.sha256);
    }
    if (sha256((await readWholeBrainCatalogMetadata(join(sourceEngine, "brain.json"), options)).raw) !== archive.currentMetadataSha256) {
      throw new Error("Native merged source changed while its immutable birth was copied.");
    }
    return { paths, hashes };
  }

  private async cloneUltraEngineState(sourceBrainId: string, targetBrainId: string, targetName: string,
    sourceMetadata: Record<string, unknown>, operation?: BrainStorageOperationHooks,
    agentFork?: CommittedAgentForkBoundary): Promise<void> {
    if (!this.ultraPortability) throw new Error("Complete native brain copying is not connected to its supervised host.");
    const sourceEngine = join(this.brainDirectory(sourceBrainId), "engine");
    const finalEngine = join(this.brainDirectory(targetBrainId), "engine");
    const staged = join(this.brainDirectory(targetBrainId), `.engine-${randomUUID()}.clone-next`);
    if (await pathExists(finalEngine)) throw new Error("The target neural engine already exists.");
    const regularOrigin = join(sourceEngine, "origin");
    const hasRegularOrigin = await pathExists(join(regularOrigin, "brain.json"));
    const connectedBirth = Boolean(agentFork?.inheritedExecutionId && isUltraConnectedSavedState(sourceMetadata));
    if (agentFork && !hasRegularOrigin && !connectedBirth) {
      throw new Error("A native agent fork needs the independent immutable origin, not the parent's suspended current tree.");
    }
    const options = { ...this.catalogReadOptions(operation?.signal), targetName, agentFork,
      checkDisk: async (bytes: number): Promise<void> => {
        operation?.signal.throwIfAborted();
        if (operation) await operation.checkDisk(this.root, bytes);
        else await ensureDiskReserve(this.root, bytes);
      } };
    const copy = async (source: string, target: string): Promise<void> => {
      operation?.signal.throwIfAborted();
      const before = await lstat(source);
      if (!before.isFile() || before.isSymbolicLink()) throw new Error("Native copy asset is not a regular file.");
      await options.checkDisk(before.size);
      await copyMutableFileIsolated(source, target, { expectedSha256: await streamFileSha256(source) });
    };
    const auxiliary = async (source: string, target: string, metadata: Record<string, unknown>,
      oldId: string, newId: string): Promise<void> => {
      const files = new Map<string, string>();
      for (const [name, path] of await savedToolIntentFiles(source)) files.set(`operational-tool-intents/${name}`, path);
      for (const [name, path] of await savedActionEvidenceFiles(source)) files.set(`action-result-learning/${name}`, path);
      for (const entry of await savedAgentOperationFiles(source, this.catalogReadOptions(operation?.signal))) files.set(...entry);
      for (const entry of await savedEvolutionContinuationFiles(source)) files.set(...entry);
      for (const entry of await savedConceptIdViewFiles(source)) files.set(...entry);
      for (const entry of await savedGeometryHoldoutFiles(metadata, source, operation?.signal)) files.set(...entry);
      for (const entry of await savedAppObservationAuditFiles(metadata, source, { signal: operation?.signal })) files.set(...entry);
      for (const [relative, path] of files) {
        await operation?.checkpoint({ phase: "materializing", label: "Preserving native brain history and assets", targetBrainId });
        await copy(path, join(target, ...relative.split("/")));
      }
      if (oldId !== newId) await rekeyActionEvidenceJobs(target, newId);
      if (oldId !== newId) await associateSavedAgentOperations(target, newId, this.catalogReadOptions(operation?.signal));
      await this.copyMcpTaskSnapshot(source, target, operation);
      const events = join(source, "events.sqlite3");
      if (await pathExists(events)) await snapshotSavedSqlite(events, join(target, "events.sqlite3"), operation);
      const artifacts = await ArtifactIndexStore.openExisting(join(source, "artifacts"), oldId);
      if (artifacts) {
        let index: PersistedArtifactIndex;
        try { index = artifacts.snapshot(newId); } finally { artifacts.close(); }
        for (const artifact of index.artifacts) {
          const file = join(source, "artifacts", basename(artifact.relativePath));
          if ((await lstat(file)).size !== artifact.bytes || await streamFileSha256(file) !== artifact.sha256) {
            throw new Error("Native generated artifact changed from its saved index.");
          }
          await options.checkDisk(artifact.bytes);
          await copyMutableFileIsolated(file, join(target, "artifacts", basename(artifact.relativePath)), { expectedSha256: artifact.sha256 });
        }
        await options.checkDisk(Buffer.byteLength(serializeArtifactIndex(newId, index.artifacts)));
        await ArtifactIndexStore.replace(join(target, "artifacts"), newId, index.artifacts);
      }
      // Follow authenticated references only, never unrelated origin files.
      for (const [relative, proof] of await collectUltraExecutionIdentityProofs(source, metadata, this.catalogReadOptions(operation?.signal))) {
          const destination = join(target, ...relative.split("/"));
          if (await pathExists(destination)) {
            if (await streamFileSha256(destination) !== await streamFileSha256(proof)) {
              throw new Error("Native execution provenance collides with a different immutable proof.");
            }
          } else await copy(proof, destination);
      }
    };
    try {
      await operation?.checkpoint({ phase: "materializing", label: "Copying complete native owners and pending activity", targetBrainId });
      await stageUltraCompleteRebind(this.ultraPortability, sourceEngine, staged, sourceBrainId, targetBrainId, options);
      await auxiliary(sourceEngine, staged, sourceMetadata, sourceBrainId, targetBrainId);
      await this.copyUltraBirth(sourceEngine, staged, this.brainDirectory(targetBrainId), sourceBrainId, sourceMetadata, operation);
      // A merged native brain has its independently verified birth in the
      // sibling ultra-origin tree, not necessarily in engine/origin.
      const originSource = hasRegularOrigin ? regularOrigin : connectedBirth
        ? join(this.brainDirectory(sourceBrainId), "ultra-origin", "engine") : sourceEngine;
      const original = await readWholeBrainCatalogMetadata(join(originSource, "brain.json"), this.catalogReadOptions(operation?.signal));
      if (!isRecord(original.value) || !isUltraSavedState(original.value) || typeof original.value.brain_id !== "string") {
        throw new Error("Native copy requires its complete immutable native origin.");
      }
      if (agentFork && !agentFork.inheritedExecutionId && isRecord(original.value.ultra_execution) && original.value.ultra_execution.checkpointId === agentFork.checkpointId) {
        throw new Error("The immutable origin cannot alias the native agent parent's current suspended invocation.");
      }
      const targetOrigin = join(staged, "origin");
      await mkdir(targetOrigin, { recursive: true });
      const archive = await collectUltraStateFiles(originSource, original.value.brain_id, options);
      await stageUltraStateFiles(archive, targetOrigin, options);
      const catalog = await adoptWholeBrainCatalog(originSource, original.value, original.value, original.value.brain_id,
        { sameIdentity: true, ...this.catalogReadOptions(operation?.signal) });
      for (const file of catalog.files.values()) {
        const path = join(targetOrigin, ...file.relativePath.split("/"));
        if (file.sourcePath) await copy(file.sourcePath, path);
        else { await options.checkDisk(file.contents!.byteLength); await writeMutableFileIsolated(path, file.contents!); }
      }
      await snapshotNativeExecution(originSource, targetOrigin, { sourceBrainId: original.value.brain_id,
        signal: operation?.signal, checkDisk: options.checkDisk });
      await auxiliary(originSource, targetOrigin, original.value, original.value.brain_id, original.value.brain_id);
      const provenance = join(originSource, "provenance.json");
      if (await pathExists(provenance)) await copy(provenance, join(targetOrigin, "provenance.json"));
      await collectUltraStateFiles(staged, targetBrainId, options);
      await nativeExecutionFiles(staged, targetBrainId);
      await collectUltraStateFiles(targetOrigin, original.value.brain_id, options);
      if (isUltraConnectedSavedState(sourceMetadata)) {
        await verifyUltraConnectedOrigin(staged, targetBrainId, { ...this.catalogReadOptions(operation?.signal), allowAncestralIdentity: true });
      }
      await operation?.checkpoint({ phase: "promoting", label: "Promoting complete native brain copy", targetBrainId });
      operation?.signal.throwIfAborted();
      await rename(staged, finalEngine);
    } catch (error) {
      // This is only our fresh, unpublished stage. The outer clone custody
      // remains responsible for the instance and any external selections.
      if (pendingUltraStageRetirement(error) !== resolve(staged)) await removeTreeWithRetry(staged);
      throw error;
    }
  }

  private async cloneEngineState(
    sourceBrainId: string,
    targetBrainId: string,
    targetName: string,
    operation?: BrainStorageOperationHooks,
    agentFork?: CommittedAgentForkBoundary
  ): Promise<boolean> {
    const sourceEngine = join(this.brainDirectory(sourceBrainId), "engine");
    const metadataPath = join(sourceEngine, "brain.json");
    if (!(await pathExists(metadataPath))) return false;
    operation?.signal.throwIfAborted();
    const { raw: sourceMetadataBytes, value: sourceMetadata } = await readWholeBrainCatalogMetadata(metadataPath,
      this.catalogReadOptions(operation?.signal));
    if (!isRecord(sourceMetadata)) {
      throw new Error("The source engine metadata is invalid.");
    }
    if (isUltraSavedState(sourceMetadata)) {
      await this.cloneUltraEngineState(sourceBrainId, targetBrainId, targetName, sourceMetadata, operation, agentFork);
      return true;
    }
    const nativeMini = isMiniArchiveState(sourceMetadata);
    const metadata = clone(sourceMetadata);
    metadata.brain_id = targetBrainId;
    metadata.name = targetName;
    if (isRecord(metadata.config)) metadata.config.name = targetName;
    const finalTargetEngine = join(this.brainDirectory(targetBrainId), "engine");
    // Materialize the complete neural clone outside its final path. The worker
    // treats brain.json as a commit record whose substrate/mutable pointers
    // must already resolve, so exposing an engine directory incrementally can
    // make an approved agent fork race a half-copied COW generation.
    const targetEngine = join(
      this.brainDirectory(targetBrainId),
      `.engine-${randomUUID()}.clone-next`
    );
    const targetOrigin = join(targetEngine, "origin");
    const connectedStaging = join(this.brainDirectory(targetBrainId), `.connected-${randomUUID()}.clone-next`);
    const sourceOrigin = join(sourceEngine, "origin");
    const sourceOriginMetadataPath = join(sourceOrigin, "brain.json");
    const hasImmutableOrigin = await pathExists(sourceOriginMetadataPath);
    if (agentFork?.inheritedExecutionId && !hasImmutableOrigin) {
      throw new Error("Inherited agent fork requires the root's independent immutable origin.");
    }
    const originSourceEngine = hasImmutableOrigin ? sourceOrigin : sourceEngine;
    const originMetadata = hasImmutableOrigin
      ? (await readWholeBrainCatalogMetadata(sourceOriginMetadataPath, this.catalogReadOptions(operation?.signal))).value
      : sourceMetadata;
    if (!isRecord(originMetadata)) {
      throw new Error("The source verified origin metadata is invalid.");
    }
    if (nativeMini) {
      const origin = await readSavedMiniRuntimeShapeFromPaths({ boundaryDirectory: this.brainDirectory(sourceBrainId),
        metadataPath: join(originSourceEngine, "brain.json"), stateDirectory: join(originSourceEngine, "state") },
        String(originMetadata.brain_id), this.catalogReadOptions(operation?.signal));
      const config = isRecord(sourceMetadata.config) ? sourceMetadata.config : {};
      if (!isRecord(config.native_architecture) || origin.descriptor.sha256 !== config.native_architecture.sha256) {
        throw new Error("Mini fork needs its matching native ancestral origin.");
      }
    }
    if (await pathExists(finalTargetEngine)) {
      throw new Error("The target neural engine already exists.");
    }
    const materials: CloneMaterialization[] = [];
    const addPath = async (
      sourcePath: string,
      destination: string,
      label: string,
      required = false,
      shareable = true
    ): Promise<void> => {
      const info = await lstat(sourcePath).catch((error: NodeJS.ErrnoException) => {
        if (!required && error.code === "ENOENT") return undefined;
        throw error;
      });
      if (!info) return;
      if (!info.isFile() || info.isSymbolicLink()) {
        throw new Error(`Clone source is not a safe regular file: ${label}`);
      }
      materials.push({ sourcePath, destination, label, bytes: info.size, shareable });
    };
    const addContents = (
      contents: Uint8Array,
      destination: string,
      label: string,
      shareable = true
    ): void => {
      materials.push({
        contents,
        destination,
        label,
        bytes: contents.byteLength,
        shareable
      });
    };

    const liveCatalog = await adoptWholeBrainCatalog(sourceEngine, sourceMetadata,
      metadata, targetBrainId, { sameIdentity: false, ...this.catalogReadOptions(operation?.signal) });
    for (const key of Object.keys(metadata)) delete metadata[key];
    Object.assign(metadata, liveCatalog.metadata);
    const originCatalog = await adoptWholeBrainCatalog(originSourceEngine, originMetadata,
      originMetadata, String(originMetadata.brain_id), { sameIdentity: true, ...this.catalogReadOptions(operation?.signal) });
    const addCatalog = async (catalog: WholeBrainCatalogAdoption, destination: string, label: string): Promise<void> => {
      for (const file of catalog.files.values()) {
        const target = join(destination, ...file.relativePath.split("/"));
        if (file.sourcePath) await addPath(file.sourcePath, target, `${label} ${file.relativePath}`, true);
        else addContents(file.contents!, target, `${label} ${file.relativePath}`);
      }
    };
    await addCatalog(liveCatalog, targetEngine, "inherited whole-brain catalog");
    await addCatalog(originCatalog, targetOrigin, "origin whole-brain catalog");

    for (const [source, destination] of [[sourceEngine, targetEngine], [originSourceEngine, targetOrigin]]) {
      for (const [name, path] of await savedToolIntentFiles(source!)) {
        await addPath(path, join(destination!, "operational-tool-intents", name), `historical tool intent ${name}`, true);
      }
      for (const [relative, path] of await savedActionEvidenceFiles(source!)) {
        await addPath(path, join(destination!, "action-result-learning", ...relative.split("/")), "historical completed action evidence", true);
      }
      if (await pathExists(source!)) for (const [relative, path] of await savedAgentOperationFiles(source!, this.catalogReadOptions(operation?.signal))) {
        await addPath(path, join(destination!, ...relative.split("/")), "retained unresolved agent operation data", true);
      }
      for (const [relative, path] of await savedEvolutionContinuationFiles(source!)) {
        await addPath(path, join(destination!, ...relative.split("/")), "saved inert evolution lineage", true);
      }
      for (const [relative, path] of await savedConceptIdViewFiles(source!)) {
        await addPath(path, join(destination!, ...relative.split("/")), "historical structural argument view", true);
      }
      const sourceState = (await readWholeBrainCatalogMetadata(join(source!, "brain.json"), this.catalogReadOptions(operation?.signal))).value;
      for (const [relative, path] of await savedGeometryHoldoutFiles(sourceState, source!, operation?.signal)) {
        await addPath(path, join(destination!, ...relative.split("/")), "registered geometry holdout", true);
      }
      for (const [relative, path] of await savedAppObservationAuditFiles(sourceState, source!, { signal: operation?.signal })) {
        await addPath(path, join(destination!, ...relative.split("/")), "current native App observation audit", true);
      }
    }

    for (const name of nativeMini ? [] : ["core.safetensors", "plasticity.safetensors"] as const) {
      const sourcePath = join(sourceEngine, name);
      if (!(await pathExists(sourcePath))) continue;
      await addPath(
        sourcePath,
        join(targetEngine, name),
        `current ${name}`,
        true,
        false
      );
      await addPath(
        join(originSourceEngine, name),
        join(targetOrigin, name),
        `origin ${name}`,
        true,
        hasImmutableOrigin
      );
    }

    const addPacked = async (
      source: string,
      destination: string,
      label: string
    ): Promise<boolean> => {
      if (!(await pathExists(join(source, "manifest.json")))) return false;
      const packed = await inspectPackedTernaryDirectory(source, "Source");
      for (const [name, path] of packed.files) {
        await addPath(path, join(destination, name), `${label} ${name}`, true);
      }
      return true;
    };
    const livePacked = !nativeMini && await addPacked(
      join(sourceEngine, "packed-ternary"),
      join(targetEngine, "packed-ternary"),
      "current packed ternary"
    );
    const originPacked = !nativeMini && await addPacked(
      join(originSourceEngine, "packed-ternary"),
      join(targetOrigin, "packed-ternary"),
      "origin packed ternary"
    );

    const addSnapshot = async (
      snapshot: SubstrateSnapshot | MutableStateSnapshot | undefined,
      prefix: string,
      destination: string,
      label: string,
      privateLivePaths = false
    ): Promise<void> => {
      if (!snapshot) return;
      for (const source of snapshot.sources) {
        const relative = source.name.slice(`${prefix}/`.length);
        const target = join(destination, ...relative.split("/"));
        if (source.sourcePath) {
          await addPath(
            source.sourcePath,
            target,
            `${label} ${relative}`,
            true,
            !(
              privateLivePaths &&
              (relative === "manifest.json" || relative === "replay.sqlite3")
            )
          );
        } else if (source.contents) {
          addContents(
            source.contents,
            target,
            `${label} ${relative}`,
            !(privateLivePaths && relative === "manifest.json")
          );
        } else {
          throw new Error("Clone snapshot source has no materialization.");
        }
      }
    };
    const liveSubstrate = await collectSubstrateSnapshot(
      sourceEngine,
      "substrate/snapshot",
      metadata,
      operation?.signal,
      operation
        ? (files) => operation.checkpoint({
            phase: "planning",
            label: `Validating current substrate shards · ${files.toLocaleString()} files`
          })
        : undefined
    );
    operation?.signal.throwIfAborted();
    const originSubstrate = await collectSubstrateSnapshot(
      originSourceEngine,
      "substrate/snapshot",
      originMetadata,
      operation?.signal,
      operation
        ? (files) => operation.checkpoint({
            phase: "planning",
            label: `Validating origin substrate shards · ${files.toLocaleString()} files`
          })
        : undefined
    );
    const liveMutable = await collectMutableStateSnapshot(
      sourceEngine,
      "mutable/snapshot",
      metadata,
      operation?.signal,
      operation
        ? (files) => operation.checkpoint({
            phase: "planning",
            label: `Validating current mutable state · ${files.toLocaleString()} files`
          })
        : undefined,
      undefined,
      this.catalogReadOptions(operation?.signal)
    );
    operation?.signal.throwIfAborted();
    const originMutable = await collectMutableStateSnapshot(
      originSourceEngine,
      "mutable/snapshot",
      originMetadata,
      operation?.signal,
      operation
        ? (files) => operation.checkpoint({
            phase: "planning",
            label: `Validating origin mutable state · ${files.toLocaleString()} files`
          })
        : undefined,
      undefined,
      this.catalogReadOptions(operation?.signal)
    );
    await addSnapshot(
      liveSubstrate,
      "substrate/snapshot",
      join(targetEngine, "substrate"),
      "current substrate",
      true
    );
    await addSnapshot(
      originSubstrate,
      "substrate/snapshot",
      join(targetOrigin, "substrate"),
      "origin substrate"
    );
    await addSnapshot(
      liveMutable,
      "mutable/snapshot",
      join(targetEngine, "state"),
      "current mutable state",
      true
    );
    await addSnapshot(
      originMutable,
      "mutable/snapshot",
      join(targetOrigin, "state"),
      "origin mutable state",
      !hasImmutableOrigin
    );
    let sourceArtifactIndex: PersistedArtifactIndex | undefined;
    const sourceArtifactStore = await ArtifactIndexStore.openExisting(
      join(sourceEngine, "artifacts"),
      sourceBrainId
    );
    if (sourceArtifactStore) {
      try {
        sourceArtifactIndex = sourceArtifactStore.snapshot(targetBrainId);
      } finally {
        sourceArtifactStore.close();
      }
      for (const artifact of sourceArtifactIndex.artifacts) {
        const name = basename(artifact.relativePath);
        const sourcePath = join(sourceEngine, "artifacts", name);
        const info = await lstat(sourcePath);
        if (
          !info.isFile() ||
          info.isSymbolicLink() ||
          info.size !== artifact.bytes ||
          await streamFileSha256(sourcePath) !== artifact.sha256
        ) {
          throw new Error(`Generated artifact failed clone integrity: ${name}`);
        }
        await addPath(
          sourcePath,
          join(targetEngine, "artifacts", name),
          `generated artifact ${name}`,
          true
        );
      }
    }
    if (hasImmutableOrigin) {
      await addPath(
        sourceOriginMetadataPath,
        join(targetOrigin, "brain.json"),
        "origin engine metadata",
        true
      );
      await addPath(
        join(sourceOrigin, "provenance.json"),
        join(targetOrigin, "provenance.json"),
        "origin provenance"
      );
    } else {
      addContents(
        agentFork && sourceMetadata.native_execution !== undefined
          ? Buffer.from(omitNativeJsonObjectMember(sourceMetadataBytes.toString("utf8"), "native_execution")) : sourceMetadataBytes,
        join(targetOrigin, "brain.json"),
        "origin engine metadata"
      );
    }
    let currentMetadataBytes = Buffer.from(rewriteNativeCatalogFields(
      rewriteNativeIdentity(sourceMetadataBytes.toString("utf8"), targetBrainId, targetName), metadata));
    const logicalBytesTotal = materials.reduce(
      (sum, material) => sum + material.bytes,
      currentMetadataBytes.byteLength
    );
    const filesTotal = materials.length + 1;
    let filesCompleted = 0;
    let logicalBytesCompleted = 0;
    let physicalBytesAdded = 0;
    let sharedBytes = 0;
    const progress = async (
      update: Partial<BrainStorageProgressUpdate> = {}
    ): Promise<void> => {
      await operation?.checkpoint({
        phase: "materializing",
        label: "Materializing verified copy-on-write files",
        targetBrainId,
        filesCompleted,
        filesTotal,
        logicalBytesCompleted,
        logicalBytesTotal,
        physicalBytesAdded,
        sharedBytes,
        ...update
      });
    };
    try {
      await mkdir(targetEngine, { recursive: false });
      await mkdir(targetOrigin, { recursive: false });
      const connected = await collectConnectedArchive({
        instanceRoot: this.brainDirectory(sourceBrainId), repositoryRoot: this.root,
        scopes: [{ engine: "engine", sourceEngine, metadata: agentFork?.inheritedExecutionId
          ? connectedMetadataWithoutAgentTurn(sourceMetadata, agentFork.inheritedExecutionId) : sourceMetadata },
          { engine: "engine/origin", sourceEngine: originSourceEngine, metadata: originMetadata }],
        stagingDirectory: connectedStaging, collectSubstrate: collectSubstrateSnapshot, operation,
        catalogOptions: this.catalogReadOptions(operation?.signal)
      });
      if (connected) await materializeConnectedArchive(connected, this.brainDirectory(targetBrainId), {
        operation, engineDirectory: targetEngine
      });
      await progress({ phase: "materializing" });
      for (const material of materials) {
        await progress({ label: material.label });
        operation?.signal.throwIfAborted();
        let hash = "";
        if (material.shareable === false) {
          await operation?.checkDisk(this.root, material.bytes);
          if (material.sourcePath) {
            if (nativeMini && basename(material.destination) === "replay.sqlite3") {
              await snapshotSavedSqlite(material.sourcePath, material.destination, operation);
            } else await copyMutableFileIsolated(material.sourcePath, material.destination);
          } else {
            await writeMutableFileIsolated(
              material.destination,
              material.contents!
            );
          }
        } else if (material.sourcePath) {
            const adopted = await this.adoptFileAsBlob(
              material.sourcePath,
              operation
            );
            hash = adopted.hash;
            physicalBytesAdded += adopted.physicalBytesAdded;
        } else {
          await operation?.checkDisk(this.root, material.bytes);
          hash = await this.storeBlob(Buffer.from(material.contents!));
        }
        if (material.shareable !== false) {
          await this.linkBlobTo(hash, material.destination, operation);
        }
        const materialized = await stat(material.destination);
        if (materialized.nlink > 1) sharedBytes += material.bytes;
        else physicalBytesAdded += material.bytes;
        filesCompleted += 1;
        logicalBytesCompleted += material.bytes;
        await progress();
      }
      if (sourceArtifactIndex) {
        await operation?.checkDisk(
          this.root,
          Buffer.byteLength(serializeArtifactIndex(
            targetBrainId,
            sourceArtifactIndex.artifacts
          ))
        );
        await ArtifactIndexStore.replace(
          join(targetEngine, "artifacts"),
          targetBrainId,
          sourceArtifactIndex.artifacts
        );
      }
      await rekeyActionEvidenceJobs(targetEngine, targetBrainId);
      await associateSavedAgentOperations(targetEngine, targetBrainId, this.catalogReadOptions(operation?.signal));
      const neuralConversationPath = join(sourceEngine, "conversation.sqlite3");
      if (await pathExists(neuralConversationPath)) {
        validateNeuralConversationLedger(neuralConversationPath, sourceBrainId);
        const info = await lstat(neuralConversationPath);
        await operation?.checkDisk(this.root, info.size);
        const targetConversation = join(targetEngine, "conversation.sqlite3");
        if (nativeMini) await snapshotSavedSqlite(neuralConversationPath, targetConversation, operation);
        else await copyFile(neuralConversationPath, targetConversation);
        rekeyNeuralConversationLedger(targetConversation, targetBrainId);
        validateNeuralConversationLedger(targetConversation, targetBrainId);
      }
      if (nativeMini) {
        for (const [source, target, state] of [[sourceEngine, targetEngine, sourceMetadata],
          [originSourceEngine, targetOrigin, originMetadata]] as const) {
          const pages = join(source, "state", "working-memory.sqlite3"), copied = join(target, "state", "working-memory.sqlite3");
          if (await pathExists(pages)) {
            await snapshotSavedSqlite(pages, copied, operation);
            validateSavedWorkingPages(copied, state);
          } else validateSavedWorkingPages(undefined, state);
        }
      }
      if (livePacked) {
        await inspectPackedTernaryDirectory(
          join(targetEngine, "packed-ternary"),
          "Copied"
        );
      }
      if (originPacked) {
        await inspectPackedTernaryDirectory(
          join(targetOrigin, "packed-ternary"),
          "Copied"
        );
      }
      await savedAppObservationAuditFiles(sourceMetadata, targetEngine, { signal: operation?.signal });
      await savedAppObservationAuditFiles(originMetadata, targetOrigin, { signal: operation?.signal });
      await this.copyMcpTaskSnapshot(sourceEngine, targetEngine, operation);
      await this.copyMcpTaskSnapshot(originSourceEngine, targetOrigin, operation);
      if (isBasicSavedState(sourceMetadata)) {
        const rebound = await rebindBasicCopiedIdentity(sourceEngine, targetEngine, sourceMetadataBytes, targetBrainId, targetName,
          { ...this.catalogReadOptions(operation?.signal), checkDisk: async bytes => { if (operation) await operation.checkDisk(this.root, bytes); else await ensureDiskReserve(this.root, bytes); } });
        currentMetadataBytes = Buffer.from(rewriteNativeCatalogFields(rebound, metadata));
        Object.assign(metadata, JSON.parse(currentMetadataBytes.toString("utf8")));
      } else if (nativeMini) {
        const rebound = await rebindMiniCopiedIdentity({ boundaryDirectory: this.brainDirectory(sourceBrainId),
          metadataPath, stateDirectory: join(sourceEngine, "state") }, targetEngine, sourceBrainId, targetBrainId, targetName,
          { ...this.catalogReadOptions(operation?.signal), checkDisk: async bytes => {
            if (operation) await operation.checkDisk(this.root, bytes); else await ensureDiskReserve(this.root, bytes);
          } });
        currentMetadataBytes = Buffer.from(rewriteNativeCatalogFields(rebound, metadata));
        Object.assign(metadata, JSON.parse(currentMetadataBytes.toString("utf8")));
      }
      if (liveSubstrate) {
        await collectSubstrateSnapshot(
          targetEngine,
          "substrate/snapshot",
          metadata
        );
      }
      if (originSubstrate) {
        await collectSubstrateSnapshot(
          targetOrigin,
          "substrate/snapshot",
          originMetadata
        );
      }
      if (liveMutable) {
        await collectMutableStateSnapshot(
          targetEngine,
          "mutable/snapshot",
          metadata,
          operation?.signal, undefined, undefined, this.catalogReadOptions(operation?.signal)
        );
      }
      if (originMutable) {
        await collectMutableStateSnapshot(
          targetOrigin,
          "mutable/snapshot",
          originMetadata,
          operation?.signal, undefined, undefined, this.catalogReadOptions(operation?.signal)
        );
      }
      // The parent keeps the selected continuation. A native Spawn recipient
      // starts its own invocation from the committed neural snapshot, not at
      // the parent's unpublished sampling/permission cursor.
      if (agentFork && metadata.native_execution !== undefined) {
        currentMetadataBytes = Buffer.from(omitNativeJsonObjectMember(currentMetadataBytes.toString("utf8"), "native_execution"));
        delete metadata.native_execution;
      }
      if (agentFork?.inheritedExecutionId) {
        currentMetadataBytes = Buffer.from(rewriteConnectedAgentChildQueue(currentMetadataBytes.toString("utf8"), agentFork.inheritedExecutionId));
        metadata.connected_executions = connectedMetadataWithoutAgentTurn(metadata, agentFork.inheritedExecutionId).connected_executions;
        if (connectedExecutionEntries(metadata).some(entry => entry.status === "queued" || entry.status === "suspended")) {
          throw new Error("A fresh agent may not adopt the parent's pending inherited requests.");
        }
      }
      // Current metadata is the staged clone's commit record and therefore
      // moves last. Publishing the directory is one same-volume rename, so a
      // worker can observe either no clone or every referenced generation.
      await progress({
        phase: "committing",
        label: "Validating free space before atomic promotion"
      });
      await operation?.checkDisk(this.root, currentMetadataBytes.byteLength);
      operation?.signal.throwIfAborted();
      await atomicWrite(join(targetEngine, "brain.json"), currentMetadataBytes.toString("utf8"));
      filesCompleted += 1;
      logicalBytesCompleted += currentMetadataBytes.byteLength;
      physicalBytesAdded += currentMetadataBytes.byteLength;
      await progress({
        phase: "promoting",
        label: "Promoting complete copy-on-write engine"
      });
      operation?.signal.throwIfAborted();
      if (nativeMini && !(await readWholeBrainCatalogMetadata(metadataPath,
        this.catalogReadOptions(operation?.signal))).raw.equals(sourceMetadataBytes)) {
        throw new Error("Mini fork source changed before publication; retry from the new selected checkpoint.");
      }
      await rename(targetEngine, finalTargetEngine);
      await rm(connectedStaging, { recursive: true, force: true });
    } catch (error) {
      await rm(connectedStaging, { recursive: true, force: true }).catch(() => undefined);
      const stagingName = basename(targetEngine);
      const stagingParent = dirname(targetEngine);
      if (
        stagingParent !== this.brainDirectory(targetBrainId) ||
        !/^\.engine-[a-f0-9-]{36}\.clone-next$/.test(stagingName)
      ) {
        throw new Error("Refusing to clean an unvalidated clone staging path.");
      }
      await removeTreeWithRetry(targetEngine);
      throw error;
    }
    return false;
  }

  brainDirectory(id: string): string {
    return join(this.root, requireSafeId(id));
  }

  private documentPath(id: string): string {
    return join(this.brainDirectory(id), "brain.json");
  }

  private async compactConversationDocument(
    brain: BrainDocument,
    persistMigration = false,
    hydrateLatestTrace = false
  ): Promise<BrainDocument> {
    const ledger = await ConversationLedger.open(this.brainDirectory(brain.id), brain.id);
    try {
      const hadLegacyRows = brain.messages.length > 0 || brain.traces.length > 0;
      ledger.backfillRows(await this.unlearningValues(brain.id, "message", brain.messages), await this.unlearningValues(brain.id, "trace", brain.traces));
      const auditedActions: ActionEvent[] = (await this.unlearningJournals(brain.id, brain.journal ?? []))
        .filter((entry) => entry.kind === "tool")
        .map((entry) => {
          const protocol = entry.summary.split(":", 1)[0] ?? "tool.action";
          const separator = protocol.lastIndexOf(".");
          const toolId = separator > 0 ? protocol.slice(0, separator) : protocol;
          const action = separator > 0 ? protocol.slice(separator + 1) : "run";
          const state = /:\s*failed\.?$/i.test(entry.summary)
            ? "failed" as const
            : /:\s*(?:cancelled|stopped)\.?$/i.test(entry.summary)
              ? "stopped" as const
              : "complete" as const;
          return {
            id: entry.id,
            brainId: brain.id,
            action: {
              kind: "tool",
              source: "human",
              toolId,
              action,
              arguments: {
                auditSummary: entry.summary,
                auditDetail: entry.detail ?? ""
              }
            },
            state,
            createdAt: entry.createdAt,
            updatedAt: entry.createdAt,
            attentionEpoch: brain.conversation?.attentionEpoch ?? 0
          };
        });
      const allowedActions = await this.unlearningValues(brain.id, "action", auditedActions);
      if (allowedActions.length) {
        ledger.appendRows(
          allowedActions.map((value) => ({ kind: "action" as const, value }))
        );
      }
      const summary = ledger.summary();
      brain.messages = [];
      brain.traces = [];
      brain.conversation = summary;
      if (persistMigration && hadLegacyRows) {
        await atomicWrite(this.documentPath(brain.id), JSON.stringify(brain, null, 2));
      }
      if (hydrateLatestTrace) {
        const latestTrace = (await this.unlearningModelEntries(brain.id, ledger.recentEvidence(200)))
          .reverse()
          .find((entry) => entry.trace)?.trace;
        if (latestTrace) brain.traces = [latestTrace];
      }
      return brain;
    } finally {
      ledger.close();
    }
  }

  private async compactActivityDocument(
    brain: BrainDocument,
    persistMigration = false,
    hydrate = true
  ): Promise<BrainDocument> {
    const ledger = await BrainActivityLedger.open(
      this.brainDirectory(brain.id),
      brain.id
    );
    try {
      const hadLegacyRows =
        (brain.journal?.length ?? 0) > 0 || brain.trainingSources.length > 0;
      const priorSummary = JSON.stringify(brain.activity ?? null);
      const journals = await this.unlearningJournals(brain.id, brain.journal ?? []);
      ledger.appendJournals(journals);
      ledger.upsertTrainingSources(brain.trainingSources);
      brain.journal = [];
      brain.trainingSources = [];
      brain.activity = ledger.getSummary();
      if (
        persistMigration &&
        (hadLegacyRows || priorSummary !== JSON.stringify(brain.activity))
      ) {
        const persisted = clone(brain);
        persisted.messages = [];
        persisted.traces = [];
        persisted.journal = [];
        persisted.trainingSources = [];
        await atomicWrite(this.documentPath(brain.id), JSON.stringify(persisted, null, 2));
      }
      if (hydrate) {
        brain.journal = await this.unlearningJournals(brain.id, ledger.journalPage(undefined, 100).entries.map(
          (entry) => entry.entry
        ), "model");
        brain.trainingSources = ledger.trainingSourcePage(undefined, 100).entries.map(
          (entry) => entry.source
        );
      }
      return brain;
    } finally {
      ledger.close();
    }
  }

  async conversationPage(
    id: string,
    beforeSequence?: number,
    limit?: number
  ): Promise<ConversationLedgerPage> {
    await this.get(id);
    const ledger = await ConversationLedger.open(this.brainDirectory(id), id);
    try {
      const page = ledger.page(beforeSequence, limit);
      for (const entry of page.entries) if (entry.action) entry.action = await projectMcpAppAction(this.brainDirectory(id), id, entry.action);
      return page;
    } finally {
      ledger.close();
    }
  }

  async journalPage(
    id: string,
    cursor?: string,
    limit?: number
  ): Promise<JournalLedgerPage> {
    await this.get(id, false);
    const ledger = await BrainActivityLedger.open(this.brainDirectory(id), id);
    try {
      const page = ledger.journalPage(cursor, limit);
      return {
        brainId: id,
        entries: page.entries,
        totalEntries: page.totalEntries,
        ...(page.nextCursor ? { nextCursor: page.nextCursor } : {})
      };
    } finally {
      ledger.close();
    }
  }

  /** Append measured operational events without rewriting neural/document state. */
  async appendJournalProjection(id: string, entries: JournalEntry[]): Promise<void> {
    if (!entries.length) return;
    await access(this.documentPath(id));
    const estimatedBytes = Buffer.byteLength(JSON.stringify(entries)) * 4 + 64 * 1024;
    await this.admitMetadataTransfer(estimatedBytes, "training event log");
    await ensureDiskReserve(this.brainDirectory(id), estimatedBytes);
    const ledger = await BrainActivityLedger.open(this.brainDirectory(id), id);
    try { ledger.appendJournals(await this.unlearningJournals(id, entries)); } finally { ledger.close(); }
  }

  async trainingSourcePage(
    id: string,
    cursor?: string,
    limit?: number
  ): Promise<TrainingSourceLedgerPage> {
    await this.get(id, false);
    const ledger = await BrainActivityLedger.open(this.brainDirectory(id), id);
    try {
      const page = ledger.trainingSourcePage(cursor, limit);
      return {
        brainId: id,
        entries: page.entries,
        totalEntries: page.totalEntries,
        ...(page.nextCursor ? { nextCursor: page.nextCursor } : {})
      };
    } finally {
      ledger.close();
    }
  }

  async trainingSourceById(id: string, sourceId: string): Promise<TrainingSource | undefined> {
    await this.get(id, false);
    const ledger = await BrainActivityLedger.open(this.brainDirectory(id), id);
    try {
      return ledger.trainingSourceById(sourceId);
    } finally {
      ledger.close();
    }
  }

  async trainingSourceByContentHash(
    id: string,
    contentHash: string,
    parserBindingSha256?: string
  ): Promise<TrainingSource | undefined> {
    await this.get(id, false);
    const ledger = await BrainActivityLedger.open(this.brainDirectory(id), id);
    try {
      return ledger.trainingSourceByContentHash(contentHash, parserBindingSha256);
    } finally {
      ledger.close();
    }
  }

  async appendTrainingSourceProjection(
    id: string,
    sources: TrainingSource[]
  ): Promise<BrainActivityLedgerSummary> {
    if (!sources.length) {
      const brain = await this.get(id, false);
      return brain.activity!;
    }
    await access(this.documentPath(id));
    const ledger = await BrainActivityLedger.open(this.brainDirectory(id), id);
    try {
      return ledger.upsertTrainingSources(sources);
    } finally {
      ledger.close();
    }
  }

  async visitNovelTrainingSources(
    sourceBrainId: string,
    targetBrainId: string,
    visitor: (source: TrainingSource, fingerprint: string) => void | Promise<void>
  ): Promise<{ total: number; novel: number }> {
    await Promise.all([
      this.get(sourceBrainId, false),
      this.get(targetBrainId, false)
    ]);
    const sourceLedger = await BrainActivityLedger.open(
      this.brainDirectory(sourceBrainId),
      sourceBrainId
    );
    const targetLedger = await BrainActivityLedger.open(
      this.brainDirectory(targetBrainId),
      targetBrainId
    );
    let total = 0;
    let novel = 0;
    try {
      for (const source of sourceLedger.trainingSources()) {
        total += 1;
        const fingerprint = trainingSourceEvidenceFingerprint(source);
        if (targetLedger.trainingSourceByFingerprint(fingerprint)) continue;
        await visitor(source, fingerprint);
        novel += 1;
      }
      return { total, novel };
    } finally {
      sourceLedger.close();
      targetLedger.close();
    }
  }

  async journalById(id: string, journalId: string): Promise<JournalEntry | undefined> {
    await this.get(id, false);
    const ledger = await BrainActivityLedger.open(this.brainDirectory(id), id);
    try {
      return ledger.journalById(journalId);
    } finally {
      ledger.close();
    }
  }

  async searchConversation(
    id: string,
    query: string,
    beforeSequence?: number,
    limit?: number
  ): Promise<ConversationLedgerPage> {
    await this.get(id);
    const ledger = await ConversationLedger.open(this.brainDirectory(id), id);
    try {
      const page = ledger.search(query, beforeSequence, limit, false);
      return { ...page, entries: await this.unlearningModelEntries(id, page.entries) };
    } finally {
      ledger.close();
    }
  }

  async conversationMessage(id: string, messageId: string): Promise<ChatMessage | undefined> {
    let before: number | undefined;
    do {
      const page = await this.conversationPage(id, before, 200);
      const found = page.entries.find((entry) => entry.message?.id === messageId)?.message;
      if (found) return found;
      before = page.nextBeforeSequence;
    } while (before !== undefined);
    return undefined;
  }

  async recentConversationEvidence(id: string, limit = 500) {
    await this.get(id);
    const ledger = await ConversationLedger.open(this.brainDirectory(id), id);
    try {
      return (await this.unlearningModelEntries(id, ledger.recentEvidence(limit))).filter(
        (entry) => entry.message?.deliveryReceipt?.presentationOnly !== true
      );
    } finally {
      ledger.close();
    }
  }

  async appendConversationActions(id: string, actions: ActionEvent[]): Promise<void> {
    if (!actions.length) return;
    await this.get(id);
    const ledger = await ConversationLedger.open(this.brainDirectory(id), id);
    try {
      ledger.append((await this.unlearningValues(id, "action", actions)).map((value) => ({ kind: "action" as const, value })));
    } finally {
      ledger.close();
    }
  }

  /** Project only an actual native-admitted human row; never invent a reply. */
  async appendReceivedChatInput(id: string, message: ChatMessage): Promise<void> {
    if (message.role !== "human" || message.inputReceipt?.committed !== true || message.id !== message.inputReceipt.humanMessageId) {
      throw new Error("Received-input projection needs an authoritative human receipt.");
    }
    await access(this.documentPath(id));
    const ledger = await ConversationLedger.open(this.brainDirectory(id), id);
    try { ledger.append((await this.unlearningValues(id, "message", [message])).map(value => ({ kind: "message" as const, value }))); }
    finally { ledger.close(); }
  }

  /**
   * Persist a display-only human delivery receipt without touching brain.json
   * or the worker-owned neural conversation/replay state. Each state is an
   * append-only revision; the renderer collapses revisions by turnId.
   */
  async appendChatDeliveryReceipt(
    id: string,
    receipt: ChatDeliveryReceiptRequest
  ): Promise<void> {
    await access(this.documentPath(id));
    const updatedAt = new Date().toISOString();
    const message: ChatMessage = {
      id: `delivery-${receipt.turnId}-${receipt.state}`,
      role: "human",
      content: receipt.content,
      createdAt: receipt.createdAt,
      turnId: receipt.turnId,
      ...(receipt.attachmentIds?.length ? { taskAttachmentIds: [...receipt.attachmentIds] } : {}),
      deliveryReceipt: {
        schemaVersion: 1,
        presentationOnly: true,
        turnId: receipt.turnId,
        state: receipt.state,
        updatedAt,
        ...(receipt.attachmentIds?.length ? { attachmentIds: [...receipt.attachmentIds] } : {})
      }
    };
    const ledger = await ConversationLedger.open(this.brainDirectory(id), id);
    try {
      ledger.append((await this.unlearningValues(id, "message", [message])).map(value => ({ kind: "message" as const, value })));
    } finally {
      ledger.close();
    }
  }

  async create(
    config: BrainConfig,
    options: {
      initializing?: boolean;
      recovery?: NonNullable<BrainDocument["readiness"]["recovery"]>;
    } = {}
  ): Promise<BrainDocument> {
    await this.initialize();
    await this.migrateIndependentActiveMode();
    if (options.recovery && (
      options.recovery.foundation.origin !== "ground-up" ||
      Object.hasOwn(options.recovery.foundation, "foundationModelId")
    )) {
      throw new Error("Only locally initialized OmniCortex brains can be created.");
    }
    const id = randomUUID();
    const now = new Date().toISOString();
    const normalizedConfig = normalizeConfig(config);
    const provenance: BrainProvenance | undefined = options.recovery
      ? { originKind: "ground-up" }
      : undefined;
    const brain: BrainDocument = {
      schemaVersion: BRAIN_SCHEMA_VERSION,
      releaseFormat: STABLE_RELEASE_FORMAT,
      id,
      name: normalizedConfig.name,
      createdAt: now,
      updatedAt: now,
      readiness: options.initializing
        ? {
            state: "initializing",
            startedAt: now,
            attempt: 1,
            ...(options.recovery ? { recovery: clone(options.recovery) } : {})
          }
        : { state: "ready", startedAt: now, completedAt: now, attempt: 1 },
      ...(provenance ? { provenance } : {}),
      lineage: { rootId: id, generation: 0 },
      config: normalizedConfig,
      concepts: {},
      synapses: {},
      ideas: [],
      workingMemory: [],
      liquidState: {
        values: Array.from({ length: 16 }, () => 0),
        timeConstants: Array.from({ length: 16 }, (_, index) => 0.25 + index * 0.05),
        lastUpdatedAt: now
      },
      messages: [],
      traces: [],
      conversation: {
        format: "omni-conversation-ledger",
        formatVersion: 1,
        totalEntries: 0,
        messageCount: 0,
        actionCount: 0,
        traceCount: 0,
        headSequence: 0,
        headSha256: "0".repeat(64),
        attentionEpoch: 0
      },
      trainingSources: [],
      counters: {
        plasticityEvents: 0,
        inferenceCount: 0,
        consolidationCycles: 0
      },
      toolPermissions: clone(DEFAULT_TOOL_PERMISSIONS),
      journal: [
        {
          id: randomUUID(),
          createdAt: now,
          kind: "system",
          summary: "Immutable origin created."
        }
      ]
    };
    brain.originChecksum = originChecksumFor(brain);
    const originBrain = clone(brain);
    const directory = this.brainDirectory(id);
    await mkdir(join(directory, "snapshots"), { recursive: true });
    await this.compactActivityDocument(brain, false, false);
    // Initialize before the first discoverable document so legacy migration
    // cannot race a fresh-created instance's Auto output default.
    await initializeInstanceVoice(directory, id, "fresh-auto");
    await atomicWrite(this.documentPath(id), JSON.stringify(brain, null, 2));
    await writeFile(join(directory, "origin.json"), JSON.stringify(originBrain, null, 2), {
      encoding: "utf8",
      flag: "wx",
      mode: 0o600
    });
    const created = clone(await this.compactActivityDocument(brain, false, true));
    await this.observeCommittedBrain(created);
    return normalizedConfig.idleCognition
      ? (await this.setActiveMode(id, true)).brain
      : created;
  }

  /** Called only for the coordinator-owned unpublished directory. No create/train receipt is synthesized. */
  async createMergedDocument(input: FullMergeAssemblyInput, admittedConfig?: BrainConfig): Promise<BrainDocument> {
    const expected = fullMergeTargetDirectory(this.root, input.request, input.targetBrainId);
    if (resolve(input.targetDirectory) !== expected || !SAFE_ID.test(input.targetBrainId) ||
      !SAFE_ID.test(input.request.operationId) || !input.request.accessPolicy) throw new Error("Invalid staged full merge owner.");
    const mini = input.request.config.architectureChoice === "mini";
    if (mini) assertFullMergeOriginSeeding(input);
    const miniSource = mini ? await readSavedMiniConnectedSource(expected, input.targetBrainId, this.catalogReadOptions(input.signal)) : undefined;
    if (miniSource && (miniSource.descriptor.hardwareTier !== input.request.hardwareTier ||
        canonicalJson(miniConnectedImmediateMergeParents(miniSource.descriptor)) !==
        canonicalJson(input.parents.map(parent => parent.brainId)))) {
      throw new Error("Merged Mini host document does not match its actual reviewed native sources.");
    }
    if (miniSource) {
      // Only the actual unpublished assembly can seed an origin. Export or
      // recovery must never describe a later live selection as the birth.
      const options = this.catalogReadOptions(input.signal), engine = join(expected, "engine");
      const selection = await readWholeBrainCatalogMetadata(join(engine, "brain.json"), options);
      const value = selection.value;
      if (sha256(selection.raw) !== miniSource.selectedRootSha256 || !isRecord(value) || !isRecord(value.applicationState) ||
          value.selectedRegions !== undefined && (!Array.isArray(value.selectedRegions) ||
            !miniSource.descriptor.inheritedModalitySelectors && value.selectedRegions.length !== 0)) {
        throw new Error("Connected Mini must retain its actual first assembled native selection.");
      }
      const origin = join(engine, "mini-connected-origin.json");
      if (!await pathExists(origin)) {
        await input.reserve(selection.raw.length, "connected Mini immutable native birth Root");
        input.signal?.throwIfAborted();
        const file = await open(origin, "wx", 0o600).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
        if (file) {
          try { await file.writeFile(selection.raw); await file.sync(); }
          finally { await file.close(); }
        }
      }
      await readWholeBrainCatalogMetadata(origin, options, { bytes: selection.raw.length, sha256: miniSource.selectedRootSha256 });
    }
    const descriptorSha256 = miniSource?.descriptor.sha256 ??
      String((await verifyConnectedNativeOrigin(join(expected, "engine"), input.targetBrainId)).descriptorSha256);
    const now = new Date().toISOString();
    const config = miniSource
      ? normalizeConfig({ ...(admittedConfig ?? input.request.config), nativeArchitecture: miniSource.descriptor }, miniSource)
      : normalizeConfig(admittedConfig ?? input.request.config);
    if (config.nativeArchitecture?.formatVersion === 4) {
      const native = (await readWholeBrainCatalogMetadata(join(expected, "engine", "brain.json"), this.catalogReadOptions(input.signal))).value;
      const actual = isRecord(native) && isRecord(native.config) ? native.config.native_architecture : undefined;
      if (validateUltraConnectedNativeArchitectureDescriptor(actual).sha256 !== config.nativeArchitecture.sha256) throw new Error("Merged host document differs from its actual admitted native26 descriptor.");
    }
    const conversation = await ConversationLedger.open(expected, input.targetBrainId);
    const activity = await BrainActivityLedger.open(expected, input.targetBrainId);
    const selected = new Map(input.request.accessPolicy.toolPermissions.map((entry) => [entry.toolId, entry.level]));
    const permissions = new Map(DEFAULT_TOOL_PERMISSIONS.map((entry) => [entry.toolId, { ...entry, level: selected.get(entry.toolId) ?? "off" as const, updatedAt: now }]));
    for (const [toolId, level] of selected) permissions.set(toolId, { toolId, level, label: toolId, updatedAt: now });
    let brain: BrainDocument;
    try {
      brain = {
        schemaVersion: BRAIN_SCHEMA_VERSION, releaseFormat: STABLE_RELEASE_FORMAT,
        id: input.targetBrainId, name: input.request.name, createdAt: now, updatedAt: now,
        readiness: { state: "ready", startedAt: now, completedAt: now, attempt: 1 },
        provenance: { originKind: "merged-native", merge: { descriptorSha256,
          parentIds: input.parents.map((parent) => parent.brainId), initialCurriculumRerun: false } },
        lineage: { rootId: input.targetBrainId, parentIds: input.parents.map((parent) => parent.brainId), generation: 0 },
        config, concepts: {}, synapses: {}, ideas: [], workingMemory: [],
        liquidState: { values: [], timeConstants: [], lastUpdatedAt: now },
        messages: [], traces: [], conversation: conversation.integrity(), activity: activity.integrity(),
        trainingSources: [], counters: { plasticityEvents: 0, inferenceCount: 0, consolidationCycles: 0 },
        toolPermissions: [...permissions.values()], journal: []
      };
    } finally { conversation.close(); activity.close(); }
    brain.originChecksum = originChecksumFor(brain);
    await initializeInstanceVoice(expected, brain.id, "merged-auto");
    const birthDocumentPath = join(expected, "origin.json");
    if (miniSource) {
      let born = brain;
      if (await pathExists(birthDocumentPath)) {
        const existing = (await readWholeBrainCatalogMetadata(birthDocumentPath, this.catalogReadOptions(input.signal))).value;
        born = normalizeBrain(existing, miniSource);
        if (born.id !== brain.id || born.config.nativeArchitecture?.sha256 !== miniSource.descriptor.sha256)
          throw new Error("Connected Mini restart found another immutable outer birth.");
        brain.originChecksum = assertOriginChecksum(existing, "The connected Mini origin");
        brain.createdAt = born.createdAt;
      } else await atomicWrite(birthDocumentPath, JSON.stringify(brain, null, 2));
      await captureMiniConnectedBirthHost(expected, born, { signal: input.signal,
        checkDisk: bytes => input.reserve(bytes, "connected Mini immutable original host ledgers") });
      const bornEngine = join(expected, MINI_CONNECTED_BIRTH_HOST_DIRECTORY, "engine");
      if (!await pathExists(bornEngine)) {
        const temporary = await mkdtemp(join(expected, ".mini-origin-assets-"));
        try {
          const liveEngine = join(expected, "engine");
          await this.copyArtifactSnapshot(liveEngine, temporary, brain.id);
          await this.copyMcpTaskSnapshot(liveEngine, temporary);
          input.signal?.throwIfAborted();
          await rename(temporary, bornEngine);
        } finally { await removeTreeWithRetry(temporary); }
      }
    } else await atomicWrite(birthDocumentPath, JSON.stringify(brain, null, 2));
    await atomicWrite(join(expected, "brain.json"), JSON.stringify(brain, null, 2));
    await this.toolPermissionStore.replaceIdentity(
      brain.id,
      brain.toolPermissions ?? DEFAULT_TOOL_PERMISSIONS
    );
    return brain;
  }

  async completeInitialization(id: string, beforeReady?: (brain: BrainDocument) => Promise<void>): Promise<BrainDocument> {
    return withBrainWrite(this, id, async () => {
      const brain = await this.get(id);
      if (brain.readiness.state === "ready") return brain;
      if (brain.readiness.state === "failed") {
        throw new Error("Initialization failed and must be retried before chat can open.");
      }
      // The scoped Build owner may need to retire its exact already-committed
      // resident runtime. Failure must leave the durable readiness untouched.
      await beforeReady?.(brain);
      const completedAt = new Date().toISOString();
      brain.readiness = {
        ...brain.readiness,
        state: "ready",
        completedAt,
        failure: undefined,
        recovery: undefined
      };
      brain.journal = [
        ...(brain.journal ?? []),
        {
          id: randomUUID(),
          createdAt: completedAt,
          kind: "system",
          summary: "Initial neural learning completed; chat and organic cognition unlocked."
        }
      ];
      return this.save(brain);
    });
  }

  async failInitialization(
    id: string,
    phase: "foundation" | "initial-learning",
    error: unknown
  ): Promise<BrainDocument> {
    return withBrainWrite(this, id, async () => {
      const brain = await this.get(id);
      if (brain.readiness.state === "ready") return brain;
      const failedAt = new Date().toISOString();
      const message = String(error instanceof Error ? error.message : error)
        .replace(/\0/g, "")
        .replace(/\s+/g, " ")
        .trim()
        .slice(0, 2_000) || "Initialization failed.";
      const alreadyRecorded =
        brain.readiness.state === "failed" &&
        brain.readiness.failure?.phase === phase &&
        brain.readiness.failure.message === message;
      brain.readiness = {
        state: "failed",
        startedAt: brain.readiness.startedAt,
        attempt: brain.readiness.attempt ?? 1,
        failure: { phase, message, failedAt, retryable: true },
        ...(brain.readiness.recovery ? { recovery: brain.readiness.recovery } : {})
      };
      if (!alreadyRecorded) {
        brain.journal = [
          ...(brain.journal ?? []),
          {
            id: randomUUID(),
            createdAt: failedAt,
            kind: "system",
            summary: `Initial ${phase === "foundation" ? "foundation" : "learning"} paused: ${message}`
          }
        ];
      }
      return this.save(brain);
    });
  }

  async retryInitialization(id: string): Promise<BrainDocument> {
    return withBrainWrite(this, id, async () => {
      const brain = await this.get(id);
      if (brain.readiness.state === "ready") return brain;
      const retriedAt = new Date().toISOString();
      brain.readiness = {
        state: "initializing",
        startedAt: brain.readiness.startedAt,
        attempt: (brain.readiness.attempt ?? 1) + 1,
        ...(brain.readiness.recovery ? { recovery: brain.readiness.recovery } : {})
      };
      brain.journal = [
        ...(brain.journal ?? []),
        {
          id: randomUUID(),
          createdAt: retriedAt,
          kind: "system",
          summary: "Initial neural learning retry started."
        }
      ];
      return this.save(brain);
    });
  }

  private miniConnectedManifestPath(id: string): string {
    return join(this.brainDirectory(id), "engine", "mini-connected-sources", "mini-connected-sources.json");
  }

  private async reviewMiniConnectedDocument(id: string, value: unknown, signal?: AbortSignal, inspectSuspended = false) {
    if (!isRecord(value) || value.id !== id || !connectedMiniConfig(value.config) ||
        !isRecord(value.readiness) || value.readiness.state !== "ready") {
      throw new Error("Connected Mini requires its own existing ready format-9 outer document and descriptor.");
    }
    const source = await readSavedMiniConnectedSource(this.brainDirectory(id), id, { ...this.catalogReadOptions(signal),
      ...(inspectSuspended ? { inspectSuspended: true } : {}) })
      .catch((error: NodeJS.ErrnoException) => {
        if (error.code === "ENOENT") throw new Error("Connected Mini is missing its actual selected Root or retained files.", { cause: error });
        throw error;
      });
    const brain = normalizeBrain(value, source);
    const parentIds = miniConnectedImmediateMergeParents(source.descriptor);
    brain.provenance = { originKind: "merged-native", merge: { descriptorSha256: source.descriptor.sha256,
      parentIds, initialCurriculumRerun: false } };
    brain.lineage.parentIds = [...parentIds];
    return { brain, source };
  }

  /** Metadata-only inspection does not imply that the saved cursor can Load or execute. */
  async readConnectedMiniLifecycleSource(id: string, signal?: AbortSignal): Promise<SavedMiniConnectedSource | undefined> {
    this.hostPolicyOptions.beforeSavedDataAccess?.();
    if (!await pathExists(this.miniConnectedManifestPath(id))) return undefined;
    if (await this.cloneCustody.pending(id)) throw new Error("Connected Mini copy is still being completed.");
    const path = this.documentPath(id), options = this.catalogReadOptions(signal);
    const doc = await readWholeBrainCatalogMetadata(path, options);
    const { source } = await this.reviewMiniConnectedDocument(id, doc.value, signal, true);
    await this.assertConnectedMiniSnapshotFences(this.brainDirectory(id), source, signal);
    await readWholeBrainCatalogMetadata(path, options, { bytes: doc.raw.length, sha256: sha256(doc.raw) });
    return source;
  }

  /** Saved evidence for Main only. No ordinary creation, Worker grant or neural reopen. */
  async readMiniConnectedSource(id: string, signal?: AbortSignal): Promise<SavedMiniConnectedSource> {
    this.hostPolicyOptions.beforeSavedDataAccess?.();
    if (await this.cloneCustody.pending(id)) throw new Error("Connected Mini copy is still being completed.");
    const path = this.documentPath(id);
    const selected = await readWholeBrainCatalogMetadata(path, this.catalogReadOptions(signal));
    const { source } = await this.reviewMiniConnectedDocument(id, selected.value, signal);
    await readWholeBrainCatalogMetadata(path, this.catalogReadOptions(signal), { bytes: selected.raw.length, sha256: sha256(selected.raw) });
    return source;
  }

  /** Main's exact held-Start RAM review already owns the parent writer.
   * Change only the outer RAM controls, never the paused engine selection. */
  async saveConnectedMiniCheckpointRamConfig(id: string, previous: BrainConfig, requested: BrainConfig,
    expectedRootSha256: string, checkpointId: string, requireCurrent: () => void, signal?: AbortSignal): Promise<BrainDocument> {
    this.hostPolicyOptions.beforeSavedDataAccess?.();
    const current = () => { signal?.throwIfAborted(); requireCurrent(); };
    current();
    if (requested.systemRamMode !== "manual" || !Number.isFinite(requested.systemRamSharePercent) ||
        requested.systemRamSharePercent < 30 || requested.systemRamSharePercent > 100)
      throw new Error("Connected Mini checkpoint RAM review needs an explicit valid manual ceiling.");
    requireOutputRamOnlyConfiguration(previous, requested);
    if (await this.cloneCustody.pending(id)) throw new Error("An unpublished child cannot select checkpoint RAM.");
    const path = this.documentPath(id), options = this.catalogReadOptions(signal);
    const pin = (target: string) => {
      const identity = (stat: BigIntStats) => [stat.dev, stat.ino, stat.nlink, stat.size, stat.mtimeNs, stat.ctimeNs].join(":"),
        first = lstatSync(target, { bigint: true });
      return () => {
        const observed = lstatSync(target, { bigint: true });
        if (!observed.isFile() || observed.nlink !== 1n || realpathSync(target) !== target || identity(observed) !== identity(first))
          throw new Error("Connected Mini checkpoint RAM review lost its exact original document or native Root.");
      };
    };
    const directory = await realpath(this.brainDirectory(id));
    if (directory !== join(await realpath(this.root), id)) throw new Error("Connected Mini RAM review cannot use another saved owner.");
    const outer = join(directory, "brain.json"), requireOuter = pin(outer), requireRoot = pin(join(directory, "engine", "brain.json"));
    const doc = await readWholeBrainCatalogMetadata(outer, options);
    const { brain, source } = await this.reviewMiniConnectedDocument(id, doc.value, signal, true);
    if (source.selectedRootSha256 !== expectedRootSha256 || source.suspendedCheckpointId !== checkpointId ||
        resourceConfigurationHash(brain.config) !== resourceConfigurationHash(previous) || !isRecord(doc.value) || !isRecord(doc.value.config))
      throw new Error("Connected Mini checkpoint RAM review no longer owns the exact saved parent configuration.");
    const next = { ...doc.value, config: { ...doc.value.config, systemRamMode: requested.systemRamMode,
      systemRamSharePercent: requested.systemRamSharePercent,
      ...(requested.deviceResources === undefined ? {} : { deviceResources: requested.deviceResources }) } };
    if (resourceConfigurationHash(normalizeBrain(next, source).config) !== resourceConfigurationHash(requested))
      throw new Error("Connected Mini checkpoint RAM preview differs from its normalized requested controls.");
    const staging = `${outer}.${randomUUID()}.checkpoint-ram-next`, wire = JSON.stringify(next, null, 2);
    await ensureDiskReserve(directory, Buffer.byteLength(wire) + 65536);
    current(); requireRoot(); requireOuter();
    try {
      await writeFile(staging, wire, { flag: "wx", mode: 0o600, flush: true });
      current(); requireRoot(); requireOuter(); renameSync(staging, outer);
    } finally { await rm(staging, { force: true }); }
    return this.readExistingBrainDocument(id, path, wire);
  }

  /** The cold settings path publishes outer preferences only; it can never
   * write a runtime grant, a retained cursor, or the native selected Root. */
  async saveConnectedMiniColdResourceConfig(id: string, previous: BrainConfig, requested: BrainConfig,
    review: SavedMiniConnectedRuntimePlan, requireCold: () => void, guard?: ResourceConfigurationGuard): Promise<BrainDocument> {
    this.hostPolicyOptions.beforeSavedDataAccess?.();
    const selection = requireConnectedMiniColdResourceConfig(previous, requested);
    if (!review.eligible || review.brainId !== id || review.architectureSha256 !== previous.nativeArchitecture?.sha256 ||
        review.contextTokens !== previous.contextWindowTokens || review.workingMemoryItems !== previous.workingMemorySlots ||
        await this.cloneCustody.pending(id))
      throw new Error("Connected Mini cold resource settings need the original reviewed saved owner.");
    const directory = await realpath(this.brainDirectory(id)), path = this.documentPath(id), options = this.catalogReadOptions(guard?.signal);
    if (directory !== review.storageDirectory || directory !== join(await realpath(this.root), id))
      throw new Error("Connected Mini cold resource settings cannot use another storage owner.");
    const engineFile = join(directory, "engine", "brain.json"), outerFile = join(directory, "brain.json");
    const pin = (target: string) => {
      const witness = (info: BigIntStats) => [info.dev, info.ino, info.nlink, info.size, info.mtimeNs, info.ctimeNs].join(":");
      const original = witness(lstatSync(target, { bigint: true }));
      return () => {
        const info = lstatSync(target, { bigint: true });
        if (!info.isFile() || info.nlink !== 1n || realpathSync(target) !== target || witness(info) !== original)
          throw new Error("Connected Mini cold resource review lost its exact saved document or native Root.");
      };
    };
    const requireOuter = pin(outerFile), requireRoot = pin(engineFile);
    const doc = await readWholeBrainCatalogMetadata(outerFile, options);
    const { brain, source } = await this.reviewMiniConnectedDocument(id, doc.value, guard?.signal, true);
    if (source.selectedRootSha256 !== review.selectedRootSha256 || source.suspendedCheckpointId !== review.resume?.checkpointId ||
        resourceConfigurationHash(brain.config) !== resourceConfigurationHash(previous) || !isRecord(doc.value) || !isRecord(doc.value.config))
      throw new Error("Connected Mini cold resource review no longer matches the selected brain and original configuration.");
    const next = { ...doc.value, config: { ...doc.value.config, systemRamMode: selection.systemRamMode,
      systemRamSharePercent: selection.systemRamSharePercent, storagePoolMode: selection.storagePoolMode,
      storagePoolBytes: selection.storagePoolBytes, deviceResources: selection.deviceResources } };
    if (resourceConfigurationHash(normalizeBrain(next, source).config) !== resourceConfigurationHash(selection))
      throw new Error("Connected Mini cold resource settings changed during normalization.");
    const stage = `${outerFile}.${randomUUID()}.rcc-next`, wire = JSON.stringify(next, null, 2);
    await ensureDiskReserve(directory, Buffer.byteLength(wire) + 65536);
    await assertResourceConfiguration(brain.config, guard);
    requireCold(); requireOuter(); requireRoot();
    try {
      await writeFile(stage, wire, { flag: "wx", mode: 0o600, flush: true });
      await guard?.applying?.(); await assertResourceConfiguration(brain.config, guard);
      await assertSavedMiniConnectedRuntimePlanCurrent(review);
      requireCold(); requireOuter(); requireRoot(); renameSync(stage, outerFile);
    } finally { await rm(stage, { force: true }); }
    const saved = await this.readExistingBrainDocument(id, path, wire);
    await this.observeCommittedBrain(saved);
    return saved;
  }

  /** Read the actual format-9 owner without legacy activity migration or tool permission bootstrap. */
  async readConnectedMiniForImageIngest(id: string, signal?: AbortSignal): Promise<BrainDocument | undefined> {
    this.hostPolicyOptions.beforeSavedDataAccess?.();
    try { await lstat(this.miniConnectedManifestPath(id)); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined; throw error; }
    if (await this.cloneCustody.pending(id)) throw new Error("Connected Mini copy is still being completed.");
    const path = this.documentPath(id), initial = await lstat(path, { bigint: true }), options = this.catalogReadOptions(signal);
    const owned = await readWholeBrainCatalogMetadata(path, options);
    const { brain, source } = await this.reviewMiniConnectedDocument(id, owned.value, signal);
    const receipt = Object.freeze({ bytes: owned.raw.length, sha256: sha256(owned.raw), stat: initial });
    await readWholeBrainCatalogMetadata(path, options, receipt);
    this.requireConnectedMiniImageFile(path, initial);
    this.connectedMiniReadSources.set(brain, source);
    this.issuedConnectedMiniReadSources.add(source);
    this.connectedMiniImageOwners.set(brain, receipt);
    return brain;
  }

  private requireConnectedMiniImageFile(path: string, before: BigIntStats): void {
    const now = lstatSync(path, { bigint: true });
    if (!before.isFile() || !now.isFile() || before.dev !== now.dev || before.ino !== now.ino || before.size !== now.size ||
        before.mtimeNs !== now.mtimeNs || before.ctimeNs !== now.ctimeNs) throw new Error("Connected Mini image operation lost its exact saved Root or document.");
  }

  private async openConnectedMiniFileActivity(kind: ConnectedMiniFileKind | "teach", brainDirectory: string, brainId: string) {
    const path = BrainActivityLedger.databasePath(brainDirectory), owned = await lstat(path).catch((error: NodeJS.ErrnoException) => {
      if (error.code === "ENOENT") return undefined;
      throw error;
    });
    if (!owned?.isFile() || await realpath(path) !== path)
      throw new Error(`Connected Mini ${kind === "image" ? "image" : kind === "teach" ? "Teach" : connectedMiniFileEncodeProfiles[kind].label} requires its installed owned host activity ledger.`);
    return BrainActivityLedger.open(brainDirectory, brainId);
  }

  /** Reviewed parser reached source EOF with no outputs. No native Root or weights change. */
  async projectConnectedMiniParserNoAssets(owner: BrainDocument, source: TrainingSource, journal: JournalEntry,
    assertSource: (() => Promise<void>) | undefined, signal?: AbortSignal, recovery = false): Promise<{ brain: BrainDocument; source: TrainingSource }> {
    const document = this.connectedMiniImageOwners.get(owner), original = this.connectedMiniChatSource(owner);
    if (!document || !original || !recovery && !assertSource)
      throw new Error("Connected Mini zero-asset parser receipt requires its original selected owner and exact parser source.");
    const directory = this.brainDirectory(owner.id), outer = this.documentPath(owner.id);
    const root = join(directory, "engine", "brain.json"), descriptor = this.miniConnectedManifestPath(owner.id);
    const [rootStat, descriptorStat] = await Promise.all([lstat(root, { bigint: true }), lstat(descriptor, { bigint: true })]);
    const requireCurrent = () => {
      signal?.throwIfAborted();
      this.hostPolicyOptions.beforeSavedDataAccess?.();
      this.requireConnectedMiniImageFile(outer, document.stat);
      this.requireConnectedMiniImageFile(root, rootStat);
      this.requireConnectedMiniImageFile(descriptor, descriptorStat);
    };
    await readWholeBrainCatalogMetadata(root, this.catalogReadOptions(signal), { sha256: original.selectedRootSha256, bytes: Number(rootStat.size) });
    await this.assertConnectedMiniSnapshotFences(directory, original, signal);
    if ((await this.unlearningJournals(owner.id, [journal])).length !== 1)
      throw new Error("Connected Mini zero-asset parser history is excluded by current installation policy.");
    const bytes = Buffer.byteLength(JSON.stringify([source, journal]));
    await this.admitMetadataTransfer(65536 + 4 * bytes, "Connected Mini parser zero-asset receipt");
    if (!recovery) await ensureDiskReserve(directory, 65536 + bytes);
    await assertSource?.();
    requireCurrent();
    const ledger = await this.openConnectedMiniFileActivity("text", directory, owner.id);
    try {
      const activity = ledger.commitConnectedMiniParserNoAssets(source, journal, requireCurrent, recovery);
      return { brain: { ...owner, activity, trainingSources: [source], journal: [journal] }, source };
    } finally { ledger.close(); }
  }

  async requireConnectedMiniParserMediaDispatch(owner: BrainDocument, target: ConnectedMiniParserMediaTarget,
    signal?: AbortSignal): Promise<() => void> {
    const document = this.connectedMiniImageOwners.get(owner), selected = this.connectedMiniChatSource(owner), directory = this.brainDirectory(owner.id);
    if (!document || !selected || target.selectedRootSha256 !== undefined)
      throw new Error("Connected Mini media parser dispatch needs the original saved owner.");
    await this.assertConnectedMiniSnapshotFences(directory, selected, signal);
    await ensureDiskReserve(directory, 64 * 1024);
    const options = this.catalogReadOptions(signal), previous = target.previousEpochTransactionKey;
    if (previous !== undefined) {
      if (previous === target.transactionKey) throw new Error("Connected Mini media parser cannot reuse the same pass identity.");
      await withSelectedMiniParserMediaReceipt(directory, selected, { ...target, transactionKey: previous }, options, async prior => {
        if (!prior) throw new Error("Connected Mini media parser repeat needs the exact selected prior archive pass.");
      });
    }
    return withSelectedMiniParserMediaReceipt(directory, selected, target, { ...options, ...(!previous ? { rejectOtherTransaction: true } : {}) },
      async (prior, current) => {
        if (prior) throw new Error("Connected Mini media parser already has a selected native receipt; recover its original dataset.");
        const path = this.documentPath(owner.id), root = join(directory, "engine", "brain.json"), descriptor = this.miniConnectedManifestPath(owner.id);
        const rootStamp = lstatSync(root, { bigint: true }), descriptorStamp = lstatSync(descriptor, { bigint: true });
        const requireAtWire = () => {
          signal?.throwIfAborted();
          this.requireConnectedMiniImageFile(path, document.stat);
          this.requireConnectedMiniImageFile(root, rootStamp);
          this.requireConnectedMiniImageFile(descriptor, descriptorStamp);
        };
        const ledger = await this.openConnectedMiniFileActivity("image", directory, owner.id);
        try { current(); requireAtWire(); ledger.requireConnectedMiniParserMediaUnprojected(connectedMiniParserMediaTraceId(owner.id, target.transactionKey)); }
        finally { ledger.close(); }
        current(); requireAtWire();
        return requireAtWire;
      });
  }

  async projectConnectedMiniParserMedia<T>(owner: BrainDocument,
    target: ConnectedMiniParserMediaTarget & Readonly<{ path: string; webSource?: ConnectedMiniWebSource }>,
    retain: (proof: ConnectedMiniParserMediaProof, source: TrainingSource, journal: JournalEntry) => Promise<T>,
    signal?: AbortSignal): Promise<{ brain: BrainDocument; source: TrainingSource; retained: T } | undefined> {
    const document = this.connectedMiniImageOwners.get(owner), original = this.connectedMiniChatSource(owner);
    if (!document || !original || basename(target.path) !== target.sourceName)
      throw new Error("Connected Mini parser media projection requires its original saved owner and source name.");
    const directory = this.brainDirectory(owner.id), path = this.documentPath(owner.id), options = this.catalogReadOptions(signal);
    const selected = target.selectedRootSha256 === undefined ? original : await this.readMiniConnectedSource(owner.id, signal);
    if (selected.descriptor.sha256 !== original.descriptor.sha256)
      throw new Error("Connected Mini parser media changed its owned native graph.");
    await readWholeBrainCatalogMetadata(path, options, document);
    return withSelectedMiniParserMediaReceipt(directory, selected, target, options, async (proof, current) => {
      if (!proof) return undefined;
      const requireCurrent = () => { current(); this.requireConnectedMiniImageFile(path, document.stat); };
      await this.assertConnectedMiniSnapshotFences(directory, selected, signal);
      const { records, parameterSteps, preparedMedia } = proof.receipt;
      const source: TrainingSource = { id: proof.id, name: target.sourceName, path: target.path, kind: "archive", bytes: target.originalBytes,
        importedAt: proof.createdAt, policy: "encode", rawTextRetained: false, contentHash: target.contentSha256, learnedIdeas: 0,
        learnedConcepts: 0, learnedSynapses: 0, learnedRecords: records, learnedParameterSteps: parameterSteps, parametersChanged: true,
        parserBindingSha256: preparedMedia.parserBindingSha256, parserExecution: preparedMedia.parserExecution,
        ...(target.webSource ? { ...target.webSource, license: "Web source; verify the publisher's terms", licenseUrl: target.webSource.provenanceUrl } : {}) };
      const journal: JournalEntry = { id: sha256(`${proof.id}\0plugin-media-host-journal-v1`), kind: "learning", createdAt: proof.createdAt,
        summary: `Learned native media from ${source.name}.`, detail: `${records} exact parser assets, ${parameterSteps} parameter updates` };
      if ((await this.unlearningJournals(owner.id, [journal])).length !== 1)
        throw new Error("Connected Mini parser media history is excluded by current installation policy.");
      requireCurrent();
      const retained = await retain(proof, source, journal), bytes = Buffer.byteLength(JSON.stringify([source, journal]));
      await this.admitMetadataTransfer(65536 + 4 * bytes, "Connected Mini parser media activity projection");
      await ensureDiskReserve(directory, 65536 + bytes);
      const ledger = await this.openConnectedMiniFileActivity("image", directory, owner.id);
      try {
        const activity = ledger.commitConnectedMiniParserMedia(source, journal, requireCurrent);
        return { brain: { ...owner, activity, trainingSources: [source], journal: [journal] }, source, retained };
      } finally { ledger.close(); }
    });
  }

  /** Called only while the original web writer is held. Archive host
   * evidence and approved bytes without publishing a neural checkpoint. */
  async archiveConnectedMiniWebFile(owner: BrainDocument, lease: CrawlSourceLease, assertScope: () => Promise<void>,
    signal = new AbortController().signal, parserBindingSha256?: string): Promise<{ brain: BrainDocument; source: TrainingSource }> {
    const document = this.connectedMiniImageOwners.get(owner), original = this.connectedMiniChatSource(owner);
    const url = new URL(lease.url), urlIdentity = sha256(lease.url);
    const directory = this.brainDirectory(owner.id), cache = join(directory, "datasets", "web-cache"), parent = dirname(lease.path);
    if (!document || !original || lease.connectedMiniDataset !== undefined || url.toString() !== lease.url || url.username || url.password ||
        parserBindingSha256 !== undefined && !/^[a-f0-9]{64}$/.test(parserBindingSha256) ||
        !["https:", "http:"].includes(url.protocol) || !["text", "image", "audio", "video"].includes(lease.kind) ||
        !Number.isSafeInteger(lease.bytes) || lease.bytes < 1 || !/^[a-f0-9]{64}$/.test(lease.contentHash) ||
        (parent !== cache && (dirname(parent) !== cache || !SAFE_ID.test(basename(parent)))) ||
        lease.path !== join(parent, lease.file) || !new RegExp(`^${urlIdentity}\\.[a-z0-9]{1,12}$`).test(lease.file) ||
        lease.metadataPath !== join(parent, `${urlIdentity}.lease.json`))
      throw new Error("Connected Mini quarantine requires its exact original acquired web source and no pending Encode.");
    const outer = this.documentPath(owner.id), root = join(directory, "engine", "brain.json"), descriptor = this.miniConnectedManifestPath(owner.id);
    const [sourceStat, leaseStat, rootStat, descriptorStat] = await Promise.all([
      lstat(lease.path, { bigint: true }), lstat(lease.metadataPath, { bigint: true }), lstat(root, { bigint: true }), lstat(descriptor, { bigint: true })
    ]);
    if (!sourceStat.isFile() || sourceStat.nlink !== 1n || sourceStat.size !== BigInt(lease.bytes) ||
        !leaseStat.isFile() || leaseStat.nlink !== 1n ||
        await realpath(lease.path) !== lease.path || await realpath(lease.metadataPath) !== lease.metadataPath)
      throw new Error("Connected Mini quarantine source no longer has its original owned bytes.");
    const requireCurrent = () => {
      signal.throwIfAborted();
      this.hostPolicyOptions.beforeSavedDataAccess?.();
      this.requireConnectedMiniImageFile(outer, document.stat);
      this.requireConnectedMiniImageFile(root, rootStat);
      this.requireConnectedMiniImageFile(descriptor, descriptorStat);
      this.requireConnectedMiniImageFile(lease.path, sourceStat);
      this.requireConnectedMiniImageFile(lease.metadataPath, leaseStat);
    };
    await readWholeBrainCatalogMetadata(root, this.catalogReadOptions(signal), { sha256: original.selectedRootSha256, bytes: Number(rootStat.size) });
    await this.assertConnectedMiniSnapshotFences(directory, original, signal);
    requireCurrent();
    const ledger = await this.openConnectedMiniFileActivity(lease.kind, directory, owner.id);
    try {
      const sourceId = connectedMiniWebQuarantineId(owner.id, lease.url, lease.contentHash, lease.kind, parserBindingSha256);
      const previous = ledger.trainingSourceById(sourceId);
      let blobHash = previous?.blobHash;
      if (!previous && owner.config.memoryRecipe !== "synapses-only") {
        blobHash = await this.storeFileAsBlob(lease.path, { signal, checkpoint: async () => requireCurrent(),
          checkDisk: (path, operationWriteBytes) => requireDiskWrite(path, { operationWriteBytes }) });
      } else {
        if (await fileSha256(lease.path, signal) !== lease.contentHash)
          throw new Error("Connected Mini quarantine source differs from its acquired hash.");
        if (blobHash && !await verifiedExistingBlob(join(this.root, ".blobs", lease.contentHash), lease.contentHash))
          throw new Error("Connected Mini quarantine lost its previously selected archive bytes.");
      }
      if (blobHash !== undefined && blobHash !== lease.contentHash)
        throw new Error("Connected Mini quarantine did not retain the original acquired content.");
      const importedAt = previous?.importedAt ?? new Date().toISOString();
      const name = url.hostname + url.pathname;
      const source: TrainingSource = { id: sourceId, name, kind: lease.kind, bytes: lease.bytes, importedAt,
        policy: "archive", rawTextRetained: false, contentHash: lease.contentHash, ...(blobHash ? { blobHash } : {}),
        ...(parserBindingSha256 ? { parserBindingSha256 } : {}),
        learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedRecords: 0, learnedParameterSteps: 0, parametersChanged: false,
        provenanceUrl: lease.url, license: "Web source; verify the publisher's terms", licenseUrl: lease.url };
      const journal: JournalEntry = { id: sha256(`${sourceId}\0host-quarantine-v1`), createdAt: importedAt, kind: "learning",
        summary: `Quarantined web source ${name}.`, detail: "No native learning or parameter change." };
      await this.admitMetadataTransfer(65536 + 4 * Buffer.byteLength(JSON.stringify([source, journal])), "Connected Mini web quarantine receipt");
      await ensureDiskReserve(directory, 65536 + Buffer.byteLength(JSON.stringify([source, journal])));
      await assertScope();
      requireCurrent();
      const activity = ledger.commitConnectedMiniWebQuarantine(source, journal, requireCurrent);
      return { brain: { ...owner, activity, trainingSources: [source], journal: [journal] }, source };
    } finally { ledger.close(); }
  }

  /** Native proof and one atomic host activity pair, with no format-9 outer save. */
  async projectConnectedMiniTeachFact(owner: BrainDocument, request: TeachFactRequest,
    acknowledgement?: Readonly<{ rootSha256: string; receipt: TeachFactReceipt }>):
    Promise<{ result: TeachFactResult } | { requireUnchanged: () => void }> {
    const document = this.connectedMiniImageOwners.get(owner), original = this.connectedMiniChatSource(owner);
    if (!document || !original || owner.id !== request.brainId || owner.readiness.state !== "ready")
      throw new Error("Connected Mini Teach needs its originally reviewed ready owner.");
    const selected = acknowledgement ? await this.readMiniConnectedSource(owner.id) : original;
    if (selected.descriptor.sha256 !== original.descriptor.sha256 || acknowledgement &&
        (selected.selectedRootSha256 !== acknowledgement.rootSha256 || selected.selectedRootSha256 === original.selectedRootSha256))
      throw new Error("Connected Mini Teach acknowledgement differs from its exact advanced selected Root.");
    const directory = this.brainDirectory(owner.id), path = this.documentPath(owner.id), options = this.catalogReadOptions();
    await this.assertConnectedMiniSnapshotFences(directory, selected);
    await readWholeBrainCatalogMetadata(path, options, document);
    const sourceId = `teach-${sha256(`${request.brainId}\0${request.requestId}`).slice(0, 48)}`;
    return withSelectedMiniTeachFactReceipt(directory, selected, request, options, async (proof, current) => {
      const requireCurrent = () => { current(); this.requireConnectedMiniImageFile(path, document.stat); };
      requireCurrent();
      if (!proof) {
        if (acknowledgement) throw new Error("Connected Mini Teach acknowledgement has no exact receipt in its selected Root.");
        await ensureDiskReserve(directory, 64 * 1024);
        const rootPath = join(directory, "engine", "brain.json"), root = lstatSync(rootPath, { bigint: true });
        const descriptorPath = this.miniConnectedManifestPath(owner.id), descriptor = lstatSync(descriptorPath, { bigint: true });
        const requireUnchanged = () => {
          this.requireConnectedMiniImageFile(path, document.stat); this.requireConnectedMiniImageFile(rootPath, root);
          this.requireConnectedMiniImageFile(descriptorPath, descriptor);
        };
        const ledger = await this.openConnectedMiniFileActivity("teach", directory, owner.id);
        try { requireCurrent(); ledger.requireConnectedMiniTeachUnprojected(sourceId); }
        finally { ledger.close(); }
        requireCurrent(); requireUnchanged(); return { requireUnchanged };
      }
      const { createdAt, receipt } = proof;
      if (acknowledgement && !isDeepStrictEqual(acknowledgement.receipt, receipt))
        throw new Error("Connected Mini Teach acknowledgement differs from its sealed native receipt.");
      const source: TrainingSource = { id: sourceId, name: "Taught fact", kind: "text", bytes: Buffer.byteLength(request.text, "utf8"),
        contentHash: receipt.contentSha256, rawTextRetained: false, importedAt: createdAt, learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0,
        learnedRecords: 1, learnedParameterSteps: receipt.learning.parameterSteps, parametersChanged: true };
      const journal: JournalEntry = { id: sourceId, createdAt, kind: "learning", summary: "Taught a short fact into current context and neural weights.",
        detail: `requestId=${request.requestId}; contentHash=${receipt.contentSha256}; characters=${receipt.characters}; tokens=${receipt.tokenCount}` };
      if ((await this.unlearningJournals(owner.id, [journal])).length !== 1)
        throw new Error("Connected Mini Teach journal is excluded by current installation policy.");
      const activityBytes = 64 * 1024 + 4 * Buffer.byteLength(JSON.stringify([source, journal]));
      await admitWholeBrainCatalogMemory(options, activityBytes, "Connected Mini Teach activity projection");
      await ensureDiskReserve(directory, activityBytes);
      const ledger = await this.openConnectedMiniFileActivity("teach", directory, owner.id);
      try {
        const activity = ledger.commitConnectedMiniTeachFact(source, journal, requireCurrent);
        return { result: { brain: { ...owner, activity, trainingSources: [source], journal: [journal] }, receipt } };
      } finally { ledger.close(); }
    });
  }

  /** Take no Worker action if a different transaction already owns this source or an incomplete host pair exists. */
  async requireConnectedMiniFileDispatch(owner: BrainDocument, input: ConnectedMiniFileIngestTarget, signal?: AbortSignal): Promise<() => void> {
    const document = this.connectedMiniImageOwners.get(owner), source = this.connectedMiniChatSource(owner);
    const kind = input.kind ?? "image";
    if (kind === "gif") throw new Error("Connected Mini GIF receipt lookup is not a fresh dispatch profile.");
    const profile = connectedMiniFileProfile(kind, input.sourceName, input.parserAlias), label = kind === "image" ? "image" : profile.label;
    if (!document || !source || input.selectedRootSha256 !== undefined) throw new Error(`Connected Mini ${label} dispatch requires its actual saved owner.`);
    const directory = this.brainDirectory(owner.id);
    await this.assertConnectedMiniSnapshotFences(directory, source, signal);
    await ensureDiskReserve(directory, 64 * 1024);
    const previousEpochSource = await this.requireConnectedMiniFilePriorEpoch(directory, source, input, signal);
    return withSelectedMiniFileIngestReceipt(directory, source, input,
      { ...this.catalogReadOptions(signal), ...(previousEpochSource ? {} : { rejectOtherTransaction: true as const }) }, async (existing, current) => {
      current();
      const rootPath = join(directory, "engine", "brain.json"), root = lstatSync(rootPath, { bigint: true });
      const descriptorPath = this.miniConnectedManifestPath(owner.id), descriptor = lstatSync(descriptorPath, { bigint: true });
      const requireAtWire = () => {
        signal?.throwIfAborted();
        this.requireConnectedMiniImageFile(this.documentPath(owner.id), document.stat);
        this.requireConnectedMiniImageFile(rootPath, root);
        this.requireConnectedMiniImageFile(descriptorPath, descriptor);
      };
      requireAtWire();
      if (existing) throw new Error(`Connected Mini ${label} already has a selected native receipt; recover the original transaction.`);
      const traceId = sha256(`${owner.id}\0${input.transactionKey}\0${profile.traceSuffix}`);
      const ledger = await this.openConnectedMiniFileActivity(kind, directory, owner.id);
      try { current(); ledger.requireConnectedMiniFileUnprojected(kind, input.contentSha256, traceId,
        sha256(`${traceId}\0${profile.hostJournalSuffix}`), previousEpochSource, input.preparedPlugin ?? input.parserAlias); }
      finally { ledger.close(); }
      current(); requireAtWire(); return requireAtWire;
    });
  }

  private async requireConnectedMiniFilePriorEpoch(directory: string, source: SavedMiniConnectedSource,
    input: ConnectedMiniFileIngestTarget, signal?: AbortSignal): Promise<string | undefined> {
    const { previousEpochTransactionKey, ...target } = input;
    if (previousEpochTransactionKey === undefined) return undefined;
    if (previousEpochTransactionKey === input.transactionKey) throw new Error("Connected Mini dataset passes cannot reuse their previous transaction.");
    return withSelectedMiniFileIngestReceipt(directory, source, { ...target, selectedRootSha256: undefined,
      transactionKey: previousEpochTransactionKey }, this.catalogReadOptions(signal), async (proof, current) => {
      current();
      if (!proof) throw new Error("Connected Mini later passes require the exact previous pass's selected native receipt.");
      return proof.id;
    });
  }

  private connectedMiniFileActivity(proof: ConnectedMiniFileIngestProof, input: Readonly<{ path: string; sourceName: string; bytes: number;
    contentSha256: string; webSource?: ConnectedMiniWebSource }>) {
    const { audio, video, text, csv, jsonl, parquet, arrow, pdf, sqlite } = proof, dialogue = arrow ?? parquet ?? jsonl, document = dialogue ?? sqlite ?? pdf ?? csv ?? text;
    const kind: ConnectedMiniFileKind = audio ? "audio" : video ? "video" : sqlite ? "sqlite" : pdf ? "pdf" : arrow ? "arrow" : parquet ? "parquet" : jsonl ? "json" : csv ? "csv" : text ? "text" : "image";
    const profile = connectedMiniFileProfile(kind, input.sourceName, proof.parserAlias), label = kind === "image" ? "image" : profile.label;
    const stock = connectedMiniStockMediaProfile(kind, input.sourceName, proof.parserAlias);
    const source: TrainingSource = Object.freeze({ id: proof.id, name: input.sourceName, path: input.path, kind, bytes: input.bytes,
      learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedRecords: document?.records ?? 1,
      learnedParameterSteps: dialogue ? dialogue.windows + dialogue.dialoguePairs : audio?.windows ?? video?.windows ?? document?.windows ?? 1,
      parametersChanged: true, importedAt: proof.createdAt, rawTextRetained: false, contentHash: input.contentSha256,
      ...(proof.preparedPlugin ?? {}),
      ...(proof.parserAlias ? { parserBindingSha256: proof.parserAlias.parserBindingSha256 } : {}),
      ...(input.webSource ? { ...input.webSource, licenseUrl: input.webSource.provenanceUrl } : {}),
      policy: "encode", license: input.webSource ? "Web source; verify the publisher's terms" : "User-provided source; license not declared" });
    const journal: JournalEntry = Object.freeze({ id: sha256(`${proof.id}\0${profile.hostJournalSuffix}`), createdAt: proof.createdAt,
      kind: "learning", summary: `Learned from ${source.name}.`, detail: audio
        ? `${audio.processedSamples} ${stock ? "decoded audio" : "original PCM"} samples, ${audio.windows} native parameter update${audio.windows === 1 ? "" : "s"}, complete source traversal`
        : video ? `${video.processedFrames} ${stock ? "decoded video" : "original GIF"} frames, ${video.windows} native parameter update${video.windows === 1 ? "" : "s"}, complete source traversal`
        : dialogue ? `${dialogue.records} ${label} records, ${dialogue.windows} reading updates and ${dialogue.dialoguePairs} assistant-pair updates, complete source traversal`
        : document ? `${document.records} ${sqlite ? "SQLite row" : pdf ? "PDF text page" : csv ? "CSV row" : "text record"}${document.records === 1 ? "" : "s"}, ${document.windows} native parameter update${document.windows === 1 ? "" : "s"}, complete source traversal`
          : "1 still image, 1 native parameter update, complete source traversal" });
    return { kind, profile, source, journal };
  }

  /** Private profile-only read: prove native trace + prior host pair, never make a new activity projection. */
  async readConnectedMiniRepersonalizationFile<T>(owner: BrainDocument,
    input: Readonly<{ kind: ConnectedMiniFileKind; bytes: number; contentSha256: string; transactionKey: string; priorSourceId?: string }>,
    retain: (source: TrainingSource, journal: JournalEntry, requireCurrent: () => void) => Promise<T>, signal?: AbortSignal):
    Promise<{ brain: BrainDocument; source: TrainingSource; retained: T } | undefined> {
    const outer = this.connectedMiniImageOwners.get(owner), original = this.connectedMiniChatSource(owner);
    if (!outer || !original || original.suspendedCheckpointId || !Number.isSafeInteger(input.bytes) || input.bytes < 1)
      throw new Error("Connected Mini profile comparison needs its quiet saved native owner and exact file extent.");
    const directory = this.brainDirectory(owner.id), path = this.documentPath(owner.id), options = this.catalogReadOptions(signal);
    await readWholeBrainCatalogMetadata(path, options, outer);
    await this.assertConnectedMiniSnapshotFences(directory, original, signal);
    const ledger = BrainActivityLedger.openConnectedMiniFileEvidence(directory, owner.id);
    if (!ledger) return undefined;
    try {
      const activity = lstatSync(ledger.path, { bigint: true });
      const previous = ledger.connectedMiniPriorFileSource(input.contentSha256, input.priorSourceId);
      if (!previous || previous.kind !== input.kind || previous.bytes !== input.bytes || previous.policy !== "encode" ||
          typeof previous.path !== "string" || previous.name !== basename(previous.path) || !/^[a-f0-9]{64}$/.test(previous.id)) return undefined;
      const target: ConnectedMiniFileIngestTarget = { transactionKey: input.transactionKey, contentSha256: input.contentSha256,
        sourceName: previous.name, ...(input.kind === "image" ? { kind: input.kind } : { kind: input.kind, sourceBytes: input.bytes }) };
      return await withSelectedMiniFileIngestReceipt(directory, original, target, { ...options, priorProjectedSourceId: previous.id }, async (proof, current) => {
        if (!proof) return undefined;
        const { source, journal, kind } = this.connectedMiniFileActivity(proof, { ...target, path: previous.path!, bytes: input.bytes });
        if (kind !== input.kind) throw new Error("Connected Mini profile comparison changed the selected native file modality.");
        const requireCurrent = () => { current(); this.requireConnectedMiniImageFile(path, outer.stat); this.requireConnectedMiniImageFile(ledger.path, activity); };
        await this.assertConnectedMiniSnapshotFences(directory, original, signal);
        if ((await this.unlearningJournals(owner.id, [journal], "model")).length !== 1)
          throw new Error("Connected Mini profile comparison cannot reuse an excluded prior source.");
        requireCurrent(); ledger.requireConnectedMiniPriorFilePair(source, journal);
        const retained = await retain(source, journal, requireCurrent);
        requireCurrent();
        return { brain: { ...owner, activity: ledger.getSummary(), trainingSources: [source], journal: [journal] }, source, retained };
      });
    } finally { ledger.close(); }
  }

  /** Only a selected, same-owner native file trace can populate host activity. No Brain JSON write. */
  async projectConnectedMiniFileIngest<T>(owner: BrainDocument,
    input: ConnectedMiniFileIngestTarget & Readonly<{ path: string; bytes: number; webSource?: ConnectedMiniWebSource }>,
    retain: (proof: ConnectedMiniFileIngestProof, source: TrainingSource, journal: JournalEntry) => Promise<T>,
    signal?: AbortSignal): Promise<{ brain: BrainDocument; source: TrainingSource; retained: T } | undefined> {
    const document = this.connectedMiniImageOwners.get(owner), original = this.connectedMiniChatSource(owner);
    const requested = input.kind ?? "image", initialLabel = requested === "gif" ? "GIF" : requested === "image" ? "image" : connectedMiniFileProfile(requested, input.sourceName, input.parserAlias).label;
    if (!document || !original || input.sourceName !== basename(input.path) || !Number.isSafeInteger(input.bytes) || input.bytes < 1 ||
        (input.kind && input.kind !== "image" && input.sourceBytes !== input.bytes))
      throw new Error(`Connected Mini ${initialLabel} projection requires its actual saved owner and exact source extent.`);
    const directory = this.brainDirectory(owner.id), path = this.documentPath(owner.id), options = this.catalogReadOptions(signal);
    const selected = input.selectedRootSha256 === undefined ? original : await this.readMiniConnectedSource(owner.id, signal);
    if (selected.descriptor.sha256 !== original.descriptor.sha256) throw new Error(`Connected Mini ${initialLabel} receipt changed the owned native graph.`);
    await readWholeBrainCatalogMetadata(path, options, document);
    return withSelectedMiniFileIngestReceipt(directory, selected, input, options, async (proof, current) => {
      if (!proof) return undefined;
      const previousEpochSource = await this.requireConnectedMiniFilePriorEpoch(directory, selected, input, signal);
      const requireCurrent = () => { current(); this.requireConnectedMiniImageFile(path, document.stat); };
      requireCurrent();
      const { csv, jsonl, parquet, arrow, pdf, sqlite } = proof;
      const { kind, profile, source, journal } = this.connectedMiniFileActivity(proof, input);
      const label = kind === "image" ? "image" : profile.label;
      if (requested === "gif" ? kind !== "image" && kind !== "video" : kind !== requested) throw new Error("Connected Mini receipt changed its original file modality.");
      await this.assertConnectedMiniSnapshotFences(directory, selected, signal);
      if ((await this.unlearningJournals(owner.id, [journal])).length !== 1)
        throw new Error(`Connected Mini ${label} learning journal is excluded by current installation policy.`);
      requireCurrent();
      const retained = await retain(proof, source, journal);
      requireCurrent();
      const activityBytes = 64 * 1024 + 4 * Buffer.byteLength(JSON.stringify([source, journal]));
      await admitWholeBrainCatalogMemory(options, activityBytes, `Connected Mini ${profile.label} activity projection`);
      await ensureDiskReserve(directory, activityBytes);
      const ledger = await this.openConnectedMiniFileActivity(kind, directory, owner.id);
      try {
        const activity = proof.parserAlias ? ledger.commitConnectedMiniAliasIngest(source, journal,
          sqlite ?? pdf ?? arrow ?? parquet ?? jsonl ?? csv ?? proof.text, proof.parserAlias, requireCurrent, previousEpochSource)
          : kind === "audio" ? ledger.commitConnectedMiniAudioIngest(source, journal, requireCurrent, previousEpochSource)
          : kind === "video" ? ledger.commitConnectedMiniVideoIngest(source, journal, requireCurrent, previousEpochSource)
            : sqlite ? ledger.commitConnectedMiniSqliteIngest(source, journal, sqlite, requireCurrent, previousEpochSource)
            : pdf ? ledger.commitConnectedMiniPdfIngest(source, journal, pdf, requireCurrent, previousEpochSource)
            : arrow ? ledger.commitConnectedMiniArrowIngest(source, journal, arrow, requireCurrent, previousEpochSource)
            : parquet ? ledger.commitConnectedMiniParquetIngest(source, journal, parquet, requireCurrent, previousEpochSource)
              : jsonl ? ledger.commitConnectedMiniJsonlIngest(source, journal, jsonl, requireCurrent, previousEpochSource)
              : csv ? ledger.commitConnectedMiniCsvIngest(source, journal, csv.normalizedBytes, requireCurrent, previousEpochSource)
              : kind === "text" ? ledger.commitConnectedMiniTextIngest(source, journal, requireCurrent, previousEpochSource)
              : ledger.commitConnectedMiniImageIngest(source, journal, requireCurrent, previousEpochSource);
        const brain = { ...owner, activity, trainingSources: [source], journal: [journal] };
        return { brain, source, retained };
      } finally { ledger.close(); }
    });
  }

  private async readExistingBrainDocument(id: string, path: string, raw: string): Promise<BrainDocument> {
    const value = JSON.parse(raw) as unknown;
    if (isRecord(value) && connectedMiniConfig(value.config)) {
      if (path !== this.documentPath(id)) throw new Error("Connected Mini cannot substitute a backup for its current outer document.");
      const expected = { bytes: Buffer.byteLength(raw), sha256: sha256(raw) };
      const owned = await readWholeBrainCatalogMetadata(path, this.catalogReadOptions(), expected);
      const { brain, source } = await this.reviewMiniConnectedDocument(id, owned.value, undefined, true);
      await readWholeBrainCatalogMetadata(path, this.catalogReadOptions(), expected);
      this.connectedMiniReadSources.set(brain, source);
      this.issuedConnectedMiniReadSources.add(source);
      return brain;
    }
    if (await pathExists(this.miniConnectedManifestPath(id))) {
      throw new Error("Connected Mini outer document must preserve the actual format-9 descriptor.");
    }
    return normalizeBrain(value);
  }

  async get(id: string, hydrateActivity = true): Promise<BrainDocument> {
    this.hostPolicyOptions.beforeSavedDataAccess?.();
    if (this.cloneReadOwner.getStore() !== id && await this.cloneCustody.pending(id)) {
      throw new Error("This copy is still being completed; it is not available to load or edit yet.");
    }
    const documentPath = this.documentPath(id);
    const hydrateProvenance = async (brain: BrainDocument): Promise<BrainDocument> => {
      if (brain.config.nativeArchitecture?.formatVersion === 9) return brain; // Already derived from the owned exact files.
      const provenance = brain.provenance;
      if (provenance && !["ground-up", "merged-native"].includes(provenance.originKind)) {
        throw new Error("This saved instance has a non-native origin and is not supported.");
      }
      const needsEngineProvenance =
        !provenance ||
        ["ground-up", "merged-native"].includes(provenance.originKind);
      if (!needsEngineProvenance) return brain;
      const engineProvenance = await readEngineBrainProvenance(
        join(this.brainDirectory(id), "engine"),
        id
      );
      if (
        engineProvenance &&
        !(
          provenance?.originKind === "ground-up" &&
          engineProvenance.originKind === "ground-up" &&
          provenance.randomInitialization &&
          !engineProvenance.randomInitialization
        )
      ) {
        brain.provenance = engineProvenance;
      }
      if (brain.provenance && !["ground-up", "merged-native"].includes(brain.provenance.originKind)) {
        throw new Error("This saved instance has a non-native origin and is not supported.");
      }
      return brain;
    };
    try {
      const raw = await readFile(documentPath, "utf8");
      const document = await this.readExistingBrainDocument(id, documentPath, raw);
      const miniSource = this.connectedMiniReadSources.get(document);
      const compact = await this.compactConversationDocument(
        document,
        true,
        true
      );
      // Connected native activity has its own write authority. Hydrate its
      // current summary normally, but never cache it by rewriting the outer
      // selected document during a post-Encode (or other ordinary) read.
      const hydrated = await this.compactActivityDocument(compact, !miniSource, hydrateActivity);
      hydrated.toolPermissions = (
        await this.toolPermissionStore.read(hydrated.id, this.hostPolicyOptions.bootstrapToolPermissions === false ? DEFAULT_TOOL_PERMISSIONS : hydrated.toolPermissions ?? DEFAULT_TOOL_PERMISSIONS)
      ).records;
      if (miniSource) this.connectedMiniReadSources.set(hydrated, miniSource);
      return hydrateProvenance(hydrated);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
      const backup = `${documentPath}.bak`;
      if (!(await pathExists(backup))) throw new Error(`Brain "${id}" was not found.`);
      const recovered = await readFile(backup, "utf8");
      const brain = await this.compactConversationDocument(
        await this.readExistingBrainDocument(id, backup, recovered),
        true,
        true
      );
      const compact = await this.compactActivityDocument(brain, true, hydrateActivity);
      compact.toolPermissions = (
        await this.toolPermissionStore.read(compact.id, this.hostPolicyOptions.bootstrapToolPermissions === false ? DEFAULT_TOOL_PERMISSIONS : compact.toolPermissions ?? DEFAULT_TOOL_PERMISSIONS)
      ).records;
      const persisted = clone(compact);
      persisted.messages = [];
      persisted.traces = [];
      persisted.journal = [];
      persisted.trainingSources = [];
      await atomicWrite(documentPath, JSON.stringify(persisted, null, 2));
      return hydrateProvenance(compact);
    }
  }

  connectedMiniChatSource(brain: BrainDocument): SavedMiniConnectedSource | undefined {
    if (brain.config.nativeArchitecture?.formatVersion !== 9) return undefined;
    const proof = this.connectedMiniReadSources.get(brain);
    if (!proof || proof.brainId !== brain.id || proof.descriptor.sha256 !== brain.config.nativeArchitecture.sha256) {
      throw new Error("Connected Mini chat needs the originally verified saved document.");
    }
    return proof;
  }

  /** A retained reply reads CURRENT outer settings under its real scalar/stat
   * census allowance. It never reruns legacy migration or loads an engine. */
  async readForChatOutput(read: ChatOutputDocumentRead, sourceProvenance?: BrainProvenance,
    miniSource?: SavedMiniConnectedSource): Promise<BrainDocument> {
    if (!(read instanceof ChatOutputDocumentRead) || read.source.brainDirectory !== this.brainDirectory(read.source.target.brainId) ||
        read.permissions !== this.toolPermissionStore) throw new Error("Current output hydration belongs to another actual repository/policy owner.");
    read.requireAdmitted(); this.hostPolicyOptions.beforeSavedDataAccess?.();
    const terminal = read.source.connectedMini;
    if (Boolean(terminal) !== Boolean(miniSource) || miniSource && (!this.issuedConnectedMiniReadSources.has(miniSource) ||
        miniSource.brainId !== read.source.target.brainId || miniSource.descriptor.sha256 !== terminal?.architectureSha256)) {
      throw new Error("Connected Mini reply differs from its originally verified native graph.");
    }
    const brain = normalizeBrain(JSON.parse(await read.document()), miniSource);
    if (brain.id !== read.source.target.brainId || brain.messages.length || brain.traces.length || (brain.journal?.length ?? 0) || brain.trainingSources.length)
      throw new Error("Retained output requires the already migrated current outer document, not a replacement or legacy write.");
    const conversation = ConversationLedger.forChatOutputRead(read), activity = BrainActivityLedger.forChatOutputRead(read);
    brain.conversation = conversation.summary();
    const trace = conversation.recentEvidence(200).reverse().find(entry => entry.trace)?.trace;
    if (trace) brain.traces = [trace];
    brain.activity = activity.getSummary();
    brain.journal = activity.journalPage(undefined, 100).entries.map(entry => entry.entry);
    brain.trainingSources = activity.trainingSourcePage(undefined, 100).entries.map(entry => entry.source);
    brain.toolPermissions = this.toolPermissionStore.readChatOutputSnapshot(read).records;
    // Original verified provenance is identity-only fallback for older outer
    // documents; it never overwrites current config/name/access or ledgers.
    brain.provenance ??= sourceProvenance;
    if (miniSource) {
      const parentIds = miniConnectedImmediateMergeParents(miniSource.descriptor);
      brain.provenance = { originKind: "merged-native", merge: { descriptorSha256: miniSource.descriptor.sha256,
        parentIds, initialCurriculumRerun: false } };
      brain.lineage.parentIds = [...parentIds];
      this.connectedMiniOutputDocuments.set(brain, read.source);
    }
    read.requireAdmitted(); return brain;
  }

  /** Project one verified native pair and trace; never rewrite format-9 configuration. */
  async appendConnectedMiniChatOutput(document: BrainDocument, source: ChatOutputReceiveSource,
    original: unknown, result: ChatResult): Promise<BrainDocument> {
    if (!source.connectedMini || this.connectedMiniOutputDocuments.get(document) !== source ||
        document.id !== result.brain.id || result.brain.id !== source.target.brainId) {
      throw new Error("Connected Mini history append requires its actual admitted document and reply.");
    }
    const requireCurrent = () => {
      source.requireResult(original);
      source.requireReplyProjection(result.brainMessage.id, result.brainMessage.content, result.trace.id);
      const worker = isRecord(original) ? original : {}, human = isRecord(worker.humanMessage) ? worker.humanMessage : {};
      if (result.humanMessage.role !== "human" || result.brainMessage.role !== "brain" ||
          result.humanMessage.id !== human.id || result.humanMessage.content !== human.content ||
          result.humanMessage.turnId !== source.target.turnId || result.brainMessage.turnId !== source.target.turnId) {
        throw new Error("Connected Mini history append changed the original observed input/reply.");
      }
    };
    return this.appendConnectedMiniChatHistory(document.id, result, requireCurrent);
  }

  /** An exact cold receipt may restore the host pair but is never a live delivery/setting grant. */
  appendConnectedMiniRecoveredChat(document: BrainDocument, proof: ConnectedMiniCommittedChatReceiptProof,
    result: ChatResult): Promise<BrainDocument> {
    if (!(proof instanceof ConnectedMiniCommittedChatReceiptProof) || this.connectedMiniChatSource(document) !== proof.savedSource ||
        proof.brainDirectory !== this.brainDirectory(document.id) || proof.brainId !== document.id) {
      throw new Error("Connected Mini recovery requires its actual issued document and reply proof.");
    }
    return this.appendConnectedMiniChatHistory(document.id, result, () => proof.requireProjection(result));
  }

  async hasConnectedMiniChatProjection(document: BrainDocument, turnId: string,
    rows: { humanMessageId: string; brainMessageId: string; traceId: string }): Promise<boolean> {
    if (!this.connectedMiniChatSource(document)) throw new Error("Connected Mini history lookup needs its saved owner.");
    const ledger = await ConversationLedger.open(this.brainDirectory(document.id), document.id);
    try { return ledger.hasProjectedNativeTurn(turnId, rows); }
    finally { ledger.close(); }
  }

  /** Only a native-selected original brain message may enter host history.
   * A missed idle ACK never gives permission to generate another copy. */
  async projectConnectedMiniIdleSpeech(document: BrainDocument, expected?: Record<string, unknown>,
    signal?: AbortSignal): Promise<ConnectedMiniIdleSpeechProof | undefined> {
    const original = this.connectedMiniChatSource(document);
    if (!original) throw new Error("Connected Mini idle speech needs its actual admitted saved owner.");
    const selected = await this.readConnectedMiniLifecycleSource(document.id, signal);
    if (!selected || selected.suspendedCheckpointId) {
      if (expected) throw new Error("Connected Mini idle speech no longer has its selected quiescent Root.");
      return undefined;
    }
    if (selected.descriptor.sha256 !== original.descriptor.sha256)
      throw new Error("Connected Mini idle speech cannot project another graph's output.");
    const directory = this.brainDirectory(document.id);
    return withSelectedMiniIdleSpeech(directory, selected, expected, this.catalogReadOptions(signal), async (proof, current) => {
      if (!proof) {
        if (expected) throw new Error("Connected Mini idle speech acknowledgement has no exact saved message.");
        return undefined;
      }
      const allowed = await this.unlearningValues(document.id, "message", [proof.message]);
      current();
      if (allowed.length !== 1 || !isDeepStrictEqual(allowed[0], proof.message)) return undefined;
      const ledger = await ConversationLedger.open(directory, document.id);
      try {
        current();
        if (ledger.hasProjectedNativeIdleSpeech(proof.message)) return undefined;
        ledger.append([{ kind: "message", value: proof.message }]);
        if (!ledger.hasProjectedNativeIdleSpeech(proof.message))
          throw new Error("Connected Mini idle speech was not durably projected into its host history.");
        current();
        return proof;
      } finally { ledger.close(); }
    });
  }

  private async appendConnectedMiniChatHistory(brainId: string, result: ChatResult, requireCurrent: () => void): Promise<BrainDocument> {
    requireCurrent();
    const messages = await this.unlearningValues(brainId, "message", [result.humanMessage, result.brainMessage]);
    const traces = await this.unlearningValues(brainId, "trace", [result.trace]);
    const [trace] = traces;
    if (messages.length !== 2 || traces.length !== 1 || !trace) throw new Error("Connected Mini reply is excluded by current installation policy.");
    const ledger = await ConversationLedger.open(this.brainDirectory(brainId), brainId);
    try {
      requireCurrent();
      result.brain.conversation = ledger.append([...messages.map(value => ({ kind: "message" as const, value })),
        { kind: "trace", value: trace }]);
      result.brain.messages = [];
      result.brain.traces = [];
      return result.brain;
    } finally { ledger.close(); }
  }

  async persistedSubstrateOverview(
    id: string
  ): Promise<PersistedSubstrateOverview | undefined> {
    // Library hydration needs only the bounded, checksum-validated substrate
    // manifests. Avoid hydrating the full brain/activity ledgers for a card.
    await access(this.documentPath(id));
    return readPersistedSubstrateOverview(
      join(this.brainDirectory(id), "engine"),
      id
    );
  }

  async voiceParameterEvidence(id: string): Promise<NativeVoiceParameterEvidence> {
    await access(this.documentPath(id));
    return readCommittedVoiceParameterEvidence(join(this.brainDirectory(id), "engine"), id);
  }

  async save(brain: BrainDocument, touch = true, beforeCommit?: () => Promise<void>): Promise<BrainDocument> {
    this.hostPolicyOptions.beforeSavedDataAccess?.();
    if (await pathExists(this.miniConnectedManifestPath(brain.id))) throw new Error(MINI_RUNTIME_UNAVAILABLE);
    let normalized = await this.compactConversationDocument(
      normalizeBrain(brain)
    );
    normalized = await this.compactActivityDocument(normalized, false, false);
    // Neural/chat writers may hold an older BrainDocument while the user
    // changes access. The installation-private policy store always wins, so a
    // later checkpoint cannot resurrect a stale grant or revocation.
    normalized.toolPermissions = (
      await this.toolPermissionStore.read(
        normalized.id,
        this.hostPolicyOptions.bootstrapToolPermissions === false ? DEFAULT_TOOL_PERMISSIONS : normalized.toolPermissions ?? DEFAULT_TOOL_PERMISSIONS
      )
    ).records;
    if (touch) normalized.updatedAt = new Date().toISOString();
    normalized.name = normalized.config.name.trim() || normalized.name;
    await atomicWrite(this.documentPath(normalized.id), JSON.stringify(normalized, null, 2), beforeCommit);
    await this.observeCommittedBrain(normalized);
    return clone(await this.compactActivityDocument(normalized, false, true));
  }

  async list(): Promise<BrainSummary[]> {
    await this.initialize();
    const entries = await readdir(this.root, { withFileTypes: true });
    const brains = await Promise.all(
      entries
        .filter((entry) => entry.isDirectory() && SAFE_ID.test(entry.name) && !isSideChatForkId(entry.name))
        .map(async (entry): Promise<BrainDocument | undefined> => {
          try {
            if (await this.cloneCustody.pending(entry.name)) return undefined;
            return await this.get(entry.name, false);
          } catch {
            return undefined;
          }
        })
    );
    const documents = brains.filter((brain): brain is BrainDocument => brain !== undefined);
    const persistedById = new Map<string, PersistedSubstrateOverview>();
    let nextOverview = 0;
    await Promise.all(
      Array.from(
        { length: Math.min(4, documents.length) },
        async () => {
          while (nextOverview < documents.length) {
            const brain = documents[nextOverview++];
            if (!brain) continue;
            try {
              const overview = await readPersistedSubstrateOverview(
                join(this.brainDirectory(brain.id), "engine"),
                brain.id
              );
              if (overview) persistedById.set(brain.id, overview);
            } catch {
              // One corrupt/unavailable engine must not hide other local
              // identities. Its card remains on the outer-document fallback.
            }
          }
        }
      )
    );
    const originCounts = new Map<string, number>();
    for (const brain of documents) {
      const key = brain.originChecksum ?? brain.lineage.rootId;
      originCounts.set(key, (originCounts.get(key) ?? 0) + 1);
    }
    const latestLineageById = new Map<string, JournalEntry>();
    await Promise.all(documents.map(async (brain) => {
      const ledger = await BrainActivityLedger.open(this.brainDirectory(brain.id), brain.id);
      try {
        const entry = ledger.latestLineageJournal();
        if (entry) latestLineageById.set(brain.id, entry);
      } finally {
        ledger.close();
      }
    }));
    return documents
      .map((brain): BrainSummary => {
        const latestLineageEvent = latestLineageById.get(brain.id);
        let instanceKind: BrainSummary["instanceKind"] =
          brain.lineage.generation === 0 ? "original" : "fork";
        if (latestLineageEvent?.kind === "fork" && latestLineageEvent.detail) {
          try {
            const detail = JSON.parse(latestLineageEvent.detail) as unknown;
            if (isRecord(detail) && detail.operation === "duplicate") instanceKind = "duplicate";
          } catch {
            // An old journal detail is inspection metadata, never authoritative state.
          }
        } else if (latestLineageEvent && /^Imported from /i.test(latestLineageEvent.summary)) {
          instanceKind = "imported";
        }
        const adaptationSource = brain.activity?.topAdaptation;
        const originKey = brain.originChecksum ?? brain.lineage.rootId;
        const miniSource = this.connectedMiniReadSources.get(brain);
        const miniBpw = miniSource?.retainedMiniBpw ?? miniBpwForArchitecture(brain.config.nativeArchitecture);
        const miniBpwPresets = miniSource?.retainedMiniBpwPresets;
        return {
          id: brain.id,
          name: brain.name,
          architectureChoice: brainArchitectureChoice(brain.config),
          ...(miniBpw === undefined ? {} : { miniBpw }),
          ...(miniBpwPresets === undefined ? {} : { miniBpwPresets }),
          preset: brain.config.preset,
          runtime: brain.config.runtime,
          updatedAt: brain.updatedAt,
          concepts: Object.keys(brain.concepts).length,
          synapses: Object.keys(brain.synapses).length,
          neuralUpdates: brain.counters.plasticityEvents,
          inferenceCount: brain.counters.inferenceCount,
          trainingSources:
            brain.activity?.trainingSourceCount ?? brain.trainingSources.length,
          activeMode: brain.config.idleCognition,
          ...(persistedById.get(brain.id)
            ? { substrateTotals: persistedById.get(brain.id)!.totals }
            : {}),
          generation: brain.lineage.generation,
          rootId: brain.lineage.rootId,
          parentId: brain.lineage.parentId,
          originChecksum: brain.originChecksum,
          instanceKind,
          originInstanceCount: originCounts.get(originKey) ?? 1,
          ...(brain.provenance ? { provenance: clone(brain.provenance) } : {}),
          ...(adaptationSource
            ? {
                adaptation: {
                  sourceLabel: adaptationSource.sourceLabel,
                  learnedRecords: adaptationSource.learnedRecords
                }
              }
            : {})
        };
      })
      .sort((left, right) => right.updatedAt.localeCompare(left.updatedAt));
  }

  async updateConfig(id: string, config: BrainConfig): Promise<BrainDocument> {
    return withBrainWrite(this, id, () => this.updateConfigUnlocked(id, config));
  }

  /** A completed explicit facts lesson opts this identity into future update
   * reminders without replacing concurrent settings or learned/chat state. */
  async markPersonalized(id: string): Promise<BrainDocument> {
    return withBrainWrite(this, id, async () => {
      if (await pathExists(this.miniConnectedManifestPath(id))) return this.saveConnectedMiniHostPreference(id, "personalized", true);
      const current = await this.get(id);
      if (current.config.personalized === true) return current;
      return this.updateConfigUnlocked(id, { ...current.config, personalized: true });
    });
  }

  /** Called by the dedicated setting setters under the instance writer. Only
   * an exact outer preference changes; never republish the selected Mini Root. */
  async saveConnectedMiniHostPreference<K extends ConnectedMiniHostPreference>(
    id: string, key: K, value: NonNullable<BrainConfig[K]>, guard?: ResourceConfigurationGuard
  ): Promise<BrainDocument> {
    if (key === "personalized" ? value !== true : key === "bestWorkExplorationBranches"
      ? typeof value !== "number" || !Number.isSafeInteger(value) || value < 1 || value > 16
      : !["onlineLearning", "idleCognition", "bestWorkEnabled"].includes(key) || typeof value !== "boolean")
      throw new Error("Choose an exact Connected Mini host preference.");
    return this.saveConnectedMiniHostPatch(id, brain => brain.config[key] === value ? undefined : { [key]: value }, guard);
  }

  private async saveConnectedMiniHostPatch(id: string, select: (brain: BrainDocument) => ConnectedMiniHostPatch | undefined,
    guard?: ResourceConfigurationGuard): Promise<BrainDocument> {
    this.hostPolicyOptions.beforeSavedDataAccess?.();
    if (await this.cloneCustody.pending(id)) throw new Error("Connected Mini copy is still being completed.");
    const directory = this.brainDirectory(id), path = this.documentPath(id), options = this.catalogReadOptions(guard?.signal);
    const root = join(directory, "engine", "brain.json"), descriptor = this.miniConnectedManifestPath(id);
    const [outerStat, rootStat, descriptorStat] = await Promise.all([
      lstat(path, { bigint: true }), lstat(root, { bigint: true }), lstat(descriptor, { bigint: true })
    ]);
    const outer = await readWholeBrainCatalogMetadata(path, options);
    const { brain, source } = await this.reviewMiniConnectedDocument(id, outer.value, guard?.signal, true);
    if (!isRecord(outer.value) || !isRecord(outer.value.config))
      throw new Error("Connected Mini lost its exact host settings.");
    const current = () => {
      this.hostPolicyOptions.beforeSavedDataAccess?.();
      this.requireConnectedMiniImageFile(path, outerStat);
      this.requireConnectedMiniImageFile(root, rootStat);
      this.requireConnectedMiniImageFile(descriptor, descriptorStat);
    };
    await this.assertConnectedMiniSnapshotFences(directory, source, guard?.signal);
    await readWholeBrainCatalogMetadata(path, options, { bytes: outer.raw.length, sha256: sha256(outer.raw) });
    await assertResourceConfiguration(brain.config, guard);
    current();
    const patch = select(brain);
    if (!patch) return brain;
    const next = { ...outer.value, config: { ...outer.value.config, ...patch } };
    const wire = JSON.stringify(next, null, 2), staging = `${path}.${randomUUID()}.host-preference-next`;
    await ensureDiskReserve(directory, Buffer.byteLength(wire) + 65536);
    await guard?.applying?.(); await assertResourceConfiguration(brain.config, guard);
    current();
    try {
      await writeFile(staging, wire, { flag: "wx", mode: 0o600, flush: true });
      await assertResourceConfiguration(brain.config, guard);
      current();
      renameSync(staging, path);
    } finally { await rm(staging, { force: true }); }
    return this.readExistingBrainDocument(id, path, wire);
  }

  /** Host scheduling policy only; merge under the existing writer, never reconfigure neural state. */
  async updateAgentForkSettings(id: string, request: AgentForkSettingsUpdate, guard?: ResourceConfigurationGuard): Promise<BrainDocument> {
    const reviewed = requireAgentForkSettingsUpdate(request);
    const requirePolicy = (current: BrainDocument) => {
      if (current.id !== id || agentForkPolicy(current.config).revision !== reviewed.expectedRevision) throw new AgentForkPolicyConflictError();
      return reviewed.settings;
    };
    return withBrainWrite(this, id, async () => {
      const current = await this.get(id);
      await assertResourceConfiguration(current.config, guard);
      const patch = requirePolicy(current);
      if (current.config.nativeArchitecture?.formatVersion === 9) return this.saveConnectedMiniHostPatch(id, requirePolicy, guard);
      await guard?.applying?.(); await assertResourceConfiguration(current.config, guard);
      return this.updateConfigUnlocked(id, { ...current.config, ...patch }, guard ? () => assertResourceConfiguration(current.config, guard) : undefined);
    }, guard?.signal);
  }

  async setActiveMode(
    id: string,
    enabled: boolean,
    guard?: ResourceConfigurationGuard
  ): Promise<BrainActiveModeResult> {
    const brainId = requireSafeId(id);
    if (typeof enabled !== "boolean") {
      throw new Error("Active Mode must be enabled or disabled.");
    }
    await this.initialize();
    // A reviewed one-brain setting does not own an installation-wide legacy
    // migration. The existing ordinary initialization/UI path still does.
    if (!guard) await this.migrateIndependentActiveMode();
    return withBrainWrite(this, brainId, async () => {
      let target = await this.get(brainId);
      await assertResourceConfiguration(target.config, guard);
      if (target.config.idleCognition !== enabled) {
        if (target.config.nativeArchitecture?.formatVersion === 9) {
          target = await this.saveConnectedMiniHostPreference(brainId, "idleCognition", enabled, guard);
        } else {
          await guard?.applying?.(); await assertResourceConfiguration(target.config, guard);
          target = await this.save({ ...target, config: { ...target.config, idleCognition: enabled } });
        }
      }
      return {
        schemaVersion: 1,
        brain: clone(target),
        enabled,
        ...(enabled ? { activeBrainId: brainId } : {}),
        deactivated: [],
        updatedAt: new Date().toISOString()
      };
    }, guard?.signal);
  }

  /** One-time upgrade: never awaken ambiguous old default-true identities. */
  async migrateIndependentActiveMode(): Promise<BrainActiveModeResult | undefined> {
    if (this.activeModePolicyReady) return undefined;
    let migration = ACTIVE_MODE_POLICY_MIGRATIONS.get(this.root);
    if (!migration) {
      migration = this.migrateIndependentActiveModeUnlocked();
      ACTIVE_MODE_POLICY_MIGRATIONS.set(this.root, migration);
      void migration.then(() => ACTIVE_MODE_POLICY_MIGRATIONS.delete(this.root),
        () => ACTIVE_MODE_POLICY_MIGRATIONS.delete(this.root));
    }
    const result = await migration;
    this.activeModePolicyReady = true;
    return result;
  }

  private async migrateIndependentActiveModeUnlocked(): Promise<BrainActiveModeResult | undefined> {
    await this.initialize();
    const policyPath = join(this.root, ".active-mode-policy.json");
    try {
      const policy = JSON.parse(await readFile(policyPath, "utf8")) as { schemaVersion?: unknown; policy?: unknown };
      if (policy.schemaVersion !== 1 || policy.policy !== "independent-loaded-brains") {
        throw new Error("The saved Active Mode policy is not recognized; existing choices were left unchanged.");
      }
      return undefined;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }
    const active: BrainSummary[] = [];
    for (const brain of await this.list()) {
      // A saved Connected Mini document is inspectable, but the legacy
      // migration cannot rewrite its locked controller configuration.
      if (brain.activeMode && !await pathExists(this.miniConnectedManifestPath(brain.id))) active.push(brain);
    }
    let result: BrainActiveModeResult | undefined;
    if (active.length > 1) {
      result = await withBrainWrite(this, active.map(brain => brain.id), async () => {
        const current = await Promise.all(active.map(brain => this.get(brain.id)));
        const enabled = current.filter(brain => brain.config.idleCognition && brain.config.nativeArchitecture?.formatVersion !== 9)
          .sort((left, right) => right.updatedAt.localeCompare(left.updatedAt));
        const target = enabled[0];
        if (!target) return undefined;
        const deactivated: Array<{ id: string; name: string }> = [];
        for (const old of enabled.slice(1)) {
          old.config.idleCognition = false;
          await this.save(old);
          deactivated.push({ id: old.id, name: old.name });
        }
        return { schemaVersion: 1 as const, brain: clone(target), enabled: true, activeBrainId: target.id,
          deactivated, updatedAt: new Date().toISOString() };
      });
    }
    // Written only after the conservative legacy cleanup. Every subsequent
    // create/toggle waits for this commit, so a later restart cannot mistake
    // a new independent selection for an old installation-wide lease.
    await atomicWrite(policyPath, JSON.stringify({ schemaVersion: 1,
      policy: "independent-loaded-brains", updatedAt: new Date().toISOString() }));
    return result;
  }

  /** Normalize an untrusted renderer/import config without persisting it. */
  prepareConfig(config: unknown): BrainConfig {
    const normalized = normalizeConfig(config);
    // A reviewed destination can name Mini before it has an assembled
    // descriptor. Preserve the selection, not a native Create/Load grant.
    if (isRecord(config) && config.architectureChoice === "mini" && config.nativeArchitecture === undefined) {
      normalized.architectureChoice = "mini";
    }
    return clone(normalized);
  }

  private async updateConfigUnlocked(id: string, config: BrainConfig, beforeCommit?: () => Promise<void>): Promise<BrainDocument> {
    const brain = await this.get(id);
    brain.config = {
      ...normalizeConfig(config),
      // Active Mode is updated only through its explicit owner-scoped action.
      idleCognition: brain.config.idleCognition
    };
    brain.name = brain.config.name;
    return beforeCommit ? this.save(brain, true, beforeCommit) : this.save(brain);
  }

  async fork(
    id: string,
    name?: string,
    operation?: BrainStorageOperationHooks
  ): Promise<BrainDocument> {
    return withBrainWrite(this, id, async () => await pathExists(this.miniConnectedManifestPath(id))
      ? this.copyLocalConnectedMini(id, name, "fork", operation)
      : this.copyOnWriteClone(id, name, "fork", operation), operation?.signal);
  }

  async forkForSideChat(id: string, operation: BrainStorageOperationHooks): Promise<BrainDocument> {
    if (isSideChatForkId(id)) throw new Error("A side chat cannot fork another side chat.");
    return withBrainWrite(this, id, () => this.copyOnWriteClone(id, "Temporary side chat", "fork", operation, undefined, true), operation.signal);
  }

  /** Main-only staging for the dedicated read-only side-chat owner. The public
   * side-chat route must separately provide its managed Load and inference. */
  async forkConnectedMiniForSideChat(parentId: string, operation: BrainStorageOperationHooks): Promise<BrainDocument> {
    const id = requireSafeId(parentId);
    if (isSideChatForkId(id)) throw new Error("A side chat cannot fork another side chat.");
    const { signal } = operation;
    return withBrainWrite(this, id, async () => {
      this.hostPolicyOptions.beforeSavedDataAccess?.();
      if (!this.miniConnectedIdentityStager) throw new Error(MINI_RUNTIME_UNAVAILABLE);
      if (await this.cloneCustody.pending(id)) throw new Error("A side chat cannot use an unpublished parent.");
      const repositoryRoot = await realpath(this.root), input = this.brainDirectory(id), directory = join(repositoryRoot, id);
      const original = await lstat(input, { bigint: true }), options = this.catalogReadOptions(signal, false);
      const requireDirectory = async () => {
        signal.throwIfAborted();
        const current = await lstat(input, { bigint: true });
        if (!original.isDirectory() || !current.isDirectory() || current.dev !== original.dev || current.ino !== original.ino ||
            current.birthtimeNs !== original.birthtimeNs || await realpath(input) !== directory)
          throw new Error("Connected Mini side chat lost the exact saved parent directory.");
      };
      await requireDirectory();
      const livePath = join(directory, "brain.json"), birthPath = join(directory, "origin.json");
      const rootPath = join(directory, "engine", "brain.json"), firstPath = join(directory, "engine", "mini-connected-origin.json");
      const [live, birth] = await Promise.all([readWholeBrainCatalogMetadata(livePath, options), readWholeBrainCatalogMetadata(birthPath, options)]);
      const { brain: parent, source } = await this.reviewMiniConnectedDocument(id, live.value, signal);
      const origin = normalizeBrain(birth.value, source);
      const first = await readSavedMiniConnectedBirthCheckpoint(directory, id, options);
      if (origin.lineage.rootId !== parent.lineage.rootId || parent.lineage.generation >= 1_000_000 ||
          parent.originChecksum !== assertOriginChecksum(birth.value, "The connected Mini side-chat source origin") ||
          first.connectedMini.architectureSha256 !== source.descriptor.sha256)
        throw new Error("Connected Mini side chat needs the parent's matching native and outer birth.");
      const requireSource = async () => {
        await requireDirectory();
        await this.requireQuiescentConnectedMiniFork(directory, parent, signal);
        const root = await readWholeBrainCatalogMetadata(rootPath, options);
        if (!isRecord(root.value) || Object.hasOwn(root.value, "connectedExecution") || sha256(root.raw) !== source.selectedRootSha256 ||
            await this.hashConnectedMiniSnapshotFile(firstPath, signal) !== first.metadataSha256)
          throw new Error("Connected Mini side chat needs the same quiescent native Root and birth.");
        for (const [path, doc] of [[livePath, live], [birthPath, birth]] as const)
          await readWholeBrainCatalogMetadata(path, options, { bytes: doc.raw.length, sha256: sha256(doc.raw) });
        await this.assertConnectedMiniSnapshotFences(directory, source, signal);
      };
      await requireSource();

      // Only the authenticated native closures cross this boundary. No parent
      // host books, grants, plug-ins, artifacts, workspaces, or return baseline.
      const area = await mkdtemp(join(repositoryRoot, ".connected-mini-import-"));
      const areaOwner = await lstat(area, { bigint: true });
      const checkDisk = async (bytes: number) => {
        signal.throwIfAborted(); await operation.checkDisk(area, bytes); signal.throwIfAborted();
      };
      let targetId = "", custody: BrainCloneHandle | undefined, retainedStage = false;
      let prepared: BrainDocument | undefined;
      try {
        const currentDirectory = join(area, "current", id), originDirectory = join(area, "origin", id);
        await Promise.all(["current", "origin", "rebound"].map(scope => mkdir(join(area, scope), { mode: 0o700 })));
        const current = await stageSavedMiniConnectedCheckpoint(directory, id, currentDirectory, { ...options, checkDisk });
        const born = await stageSavedMiniConnectedBirthCheckpoint(directory, id, originDirectory, { ...options, checkDisk });
        if (current.metadataSha256 !== source.selectedRootSha256 || born.metadataSha256 !== first.metadataSha256)
          throw new Error("Connected Mini side chat cannot stage a different native checkpoint.");
        await this.assertConnectedMiniSnapshotFences(currentDirectory, source, signal);
        await this.assertConnectedMiniSnapshotFences(originDirectory, source, signal);
        for (;;) {
          signal.throwIfAborted(); targetId = `sidechat-${randomUUID()}`;
          try { custody = await this.cloneCustody.begin(id, targetId, "fork"); break; }
          catch (error) { if (!(error instanceof BrainCloneTargetExistsError)) throw error; }
        }
        const storageDirectory = join(area, "rebound", targetId), destination = this.brainDirectory(targetId);
        const name = "Temporary side chat";
        const sideConfig = (config: BrainConfig, descriptor: MiniConnectedNativeArchitectureDescriptor): BrainConfig => ({
          ...clone(config), nativeArchitecture: descriptor, name, onlineLearning: false, recursiveImprovement: false,
          idleCognition: false, bestWorkEnabled: false, agentForkEnabled: false, agentBranchOverrideEnabled: false
        });
        await operation.checkpoint({ phase: "materializing", label: "Staging the private Connected Mini side-chat checkpoint", targetBrainId: targetId });
        await custody.validate();
        const selected = await this.verifyFreshConnectedMiniStage({ repositoryRoot, currentDirectory, originDirectory, storageDirectory,
          brainId: targetId, sourceBrainId: id, sourceCurrentRootSha256: current.metadataSha256, sourceOriginRootSha256: born.metadataSha256,
          originalDescriptor: source.descriptor, config: sideConfig(parent.config, source.descriptor), signal, admit: options.admit }, options,
        () => { retainedStage = true; });
        await checkDisk(512 * 1024);
        await custody.validate();
        await rename(join(storageDirectory, "engine"), join(destination, "engine"));
        await mkdir(join(destination, "conversation"), { mode: 0o700 });
        await mkdir(BrainActivityLedger.directory(destination), { mode: 0o700 });
        const conversation = await ConversationLedger.open(destination, targetId);
        let conversationSummary: ReturnType<ConversationLedger["integrity"]>;
        try { conversationSummary = conversation.integrity(); } finally { conversation.close(); }
        const activity = await BrainActivityLedger.open(destination, targetId);
        let activitySummary: BrainActivityLedgerSummary;
        try { activitySummary = activity.integrity(); } finally { activity.close(); }
        if (conversationSummary.totalEntries || activitySummary.journalCount || activitySummary.trainingSourceVersionCount)
          throw new Error("Connected Mini side chat needs fresh child-owned host books.");
        const now = new Date().toISOString(), parentIds = miniConnectedImmediateMergeParents(selected.descriptor);
        const permissions = DEFAULT_TOOL_PERMISSIONS.map(permission => ({ ...permission, level: "off" as const, updatedAt: now }));
        const shape = (config: BrainConfig): BrainDocument => ({
          schemaVersion: BRAIN_SCHEMA_VERSION, releaseFormat: STABLE_RELEASE_FORMAT, id: targetId, name, createdAt: now, updatedAt: now,
          readiness: { state: "ready", startedAt: now, completedAt: now, attempt: 1 },
          lineage: { parentId: id, rootId: parent.lineage.rootId, parentIds: [...parentIds], generation: parent.lineage.generation + 1 },
          provenance: { originKind: "merged-native", merge: { descriptorSha256: selected.descriptor.sha256, parentIds: [...parentIds], initialCurriculumRerun: false } },
          config: sideConfig(config, selected.descriptor), concepts: {}, synapses: {}, ideas: [], workingMemory: [],
          liquidState: { values: [], timeConstants: [], lastUpdatedAt: now }, messages: [], traces: [], trainingSources: [], journal: [],
          conversation: conversationSummary, activity: activitySummary, toolPermissions: permissions,
          counters: { plasticityEvents: 0, inferenceCount: 0, consolidationCycles: 0 }
        });
        const child = shape(parent.config), originDocument = shape(origin.config);
        child.originChecksum = originDocument.originChecksum = originChecksumFor(originDocument);
        const childJson = JSON.stringify(child, null, 2), originJson = JSON.stringify(originDocument, null, 2);
        await checkDisk(Buffer.byteLength(childJson) + Buffer.byteLength(originJson) + 65536);
        await atomicWrite(join(destination, "origin.json"), originJson);
        await captureMiniConnectedBirthHost(destination, originDocument, { ...options, checkDisk });
        await initializeInstanceVoice(destination, targetId, "copy-auto");
        const installed = await this.toolPermissionStore.replaceIdentity(targetId, permissions);
        if (installed.records.length !== permissions.length || installed.records.some(record => record.level !== "off"))
          throw new Error("Connected Mini side-chat grants must all be off before publication.");
        const projected = await this.reviewMiniConnectedDocument(targetId, child, signal);
        if (projected.source.selectedRootSha256 !== selected.currentRootSha256 ||
            await this.hashConnectedMiniSnapshotFile(join(destination, "engine", "mini-connected-origin.json"), signal) !== selected.originRootSha256)
          throw new Error("Connected Mini side chat lost the exact staged child Root or birth.");
        prepared = projected.brain;
        prepared.toolPermissions = installed.records;
        this.connectedMiniReadSources.set(prepared, projected.source);
        this.issuedConnectedMiniReadSources.add(projected.source);
        await custody.expectPublication(sha256(childJson));
        await requireSource(); await custody.validate(); signal.throwIfAborted();
        await atomicWrite(this.documentPath(targetId), childJson);
        await custody.complete();
        await this.observeCommittedBrain(prepared);
        return prepared;
      } catch (error) {
        if (custody) {
          try {
            await custody.writerUnwound();
            if ((await custody.abort()).state === "published") {
              const result = prepared ?? await this.get(targetId, false);
              await this.observeCommittedBrain(result);
              return result;
            }
          } catch (cleanupError) { if (error instanceof Error) Object.assign(error, { recoverable: true, cleanupError }); }
        }
        throw error;
      } finally {
        const owned = !retainedStage && await lstat(area, { bigint: true }).catch(() => undefined);
        if (owned && owned.isDirectory() && owned.dev === areaOwner.dev && owned.ino === areaOwner.ino && await realpath(area).catch(() => undefined) === area)
          await removeTreeWithRetry(area).catch(error => console.warn("Connected Mini side-chat staging cleanup is pending:", error));
      }
    }, signal);
  }

  /** Read the exact native learned-role delta under both saved-owner locks.
   * This neither changes the active allocation nor hydrates either host book. */
  async readConnectedMiniForkLearnedDelta(parentId: string, childId: string, signal?: AbortSignal) {
    if (parentId === childId || isSideChatForkId(parentId) || isSideChatForkId(childId))
      throw new Error("Connected Mini learned return needs a genuine installed parent and child.");
    return withBrainWrite(this, [parentId, childId], async () => {
      this.hostPolicyOptions.beforeSavedDataAccess?.();
      const options = this.catalogReadOptions(signal, false);
      const read = async (id: string) => {
        if (await this.cloneCustody.pending(id)) throw new Error("Connected Mini learned return cannot use an unpublished owner.");
        const directory = this.brainDirectory(id), path = this.documentPath(id);
        const doc = await readWholeBrainCatalogMetadata(path, options);
        const brain = doc.value;
        if (!isRecord(brain) || brain.id !== id || !isRecord(brain.config) || brain.config.architectureChoice !== "mini" ||
            !isRecord(brain.config.nativeArchitecture) || brain.config.nativeArchitecture.formatVersion !== 9 ||
            !isRecord(brain.readiness) || brain.readiness.state !== "ready" || !isRecord(brain.lineage) || typeof brain.lineage.rootId !== "string")
          throw new Error("Connected Mini learned return needs ready, same-architecture saved owners.");
        return { directory, path, expected: { bytes: doc.raw.length, sha256: sha256(doc.raw) }, architecture: brain.config.nativeArchitecture,
          rootId: brain.lineage.rootId, parentId: brain.lineage.parentId };
      };
      const [parent, child] = await Promise.all([read(parentId), read(childId)]);
      if (child.parentId !== parentId || child.rootId !== parent.rootId)
        throw new Error("Connected Mini learned return needs its original controlling parent.");
      const baseline = await readMiniConnectedForkBaseline(child.directory, parentId, childId, options).catch((error: NodeJS.ErrnoException) => {
        if (error.code === "ENOENT") throw new Error("This saved Mini agent has no original learned baseline. Its learned changes cannot be returned without guessing what the parent already knew.");
        throw error;
      });
      // Serial admitted reads keep bounded verification scratch to one owner.
      const parentLearned = await readSavedMiniConnectedLearnedSelection(parent.directory, parentId, options);
      const childLearned = await readSavedMiniConnectedLearnedSelection(child.directory, childId, options);
      if (canonicalJson(parent.architecture) !== canonicalJson(parentLearned.descriptor) ||
          canonicalJson(child.architecture) !== canonicalJson(childLearned.descriptor))
        throw new Error("Connected Mini learned return lost its saved layout binding.");
      await this.assertConnectedMiniSnapshotFences(parent.directory, parentLearned, signal);
      await this.assertConnectedMiniSnapshotFences(child.directory, childLearned, signal);
      await Promise.all([parent, child].map(owner => readWholeBrainCatalogMetadata(owner.path, options, owner.expected)));
      return { parent, child, parentLearned, childLearned, delta: planMiniConnectedForkLearnedDelta(baseline, parentLearned, childLearned) };
    }, signal);
  }

  /** Publish only selected learned roles after the actual loaded parent retires. */
  async installConnectedMiniForkLearnedDelta(review: Awaited<ReturnType<BrainRepository["readConnectedMiniForkLearnedDelta"]>>,
    operation: BrainStorageOperationHooks, requireUnloaded: () => void): Promise<BrainDocument> {
    const { parent, child, parentLearned, childLearned, delta } = review;
    const parentId = parentLearned.brainId, childId = childLearned.brainId;
    return withBrainWrite(this, [parentId, childId], async () => {
      const options = this.catalogReadOptions(operation.signal, false);
      const requireCurrent = async () => {
        operation.signal.throwIfAborted(); requireUnloaded();
        await operation.checkpoint({ phase: "materializing", label: "Returning the agent's learned Mini regions to the parent", targetBrainId: parentId });
        await Promise.all([parent, child].map(owner => readWholeBrainCatalogMetadata(owner.path, options, owner.expected)));
        await this.assertConnectedMiniSnapshotFences(parent.directory, parentLearned, operation.signal);
        await this.assertConnectedMiniSnapshotFences(child.directory, childLearned, operation.signal);
        requireUnloaded();
      };
      await requireCurrent();
      let selected = false;
      if (delta.linkBank || delta.regionalCores.length) {
        const area = await mkdtemp(join(await realpath(this.root), ".connected-mini-return-"));
        const owner = await lstat(area, { bigint: true });
        const checkDisk = async (bytes: number) => { await operation.checkDisk(area, bytes); };
        let retain = false;
        try {
          const staged = await stageSavedMiniConnectedLearnedReturn(parent.directory, child.directory, join(area, parentId), {
            parent: parentLearned, child: childLearned, takeChildLinkBank: delta.linkBank !== undefined,
            takeChildRegions: delta.regionalCores.map(region => region.index)
          }, { ...options, checkDisk });
          await installStagedMiniConnectedLearnedReturn(staged, { ...options, checkDisk, requireCurrent, requireUnloaded });
          selected = true;
        } catch (error) {
          retain = error instanceof MiniConnectedLearnedReturnPublicationUncertain;
          throw error;
        } finally {
          const current = !retain && await lstat(area, { bigint: true }).catch(() => undefined);
          if (current && current.dev === owner.dev && current.ino === owner.ino && current.birthtimeNs === owner.birthtimeNs &&
              await realpath(area).catch(() => undefined) === area) await removeTreeWithRetry(area).catch(() => undefined);
        }
      }
      try {
        // A Stop after the observed Root swap cannot report it as rolled back.
        const doc = await readWholeBrainCatalogMetadata(parent.path, selected ? { ...options, signal: undefined } : options, parent.expected);
        const result = await this.readExistingBrainDocument(parentId, parent.path, doc.raw.toString("utf8"));
        await this.observeCommittedBrain(result);
        return result;
      } catch (error) {
        if (selected && error instanceof Error) Object.assign(error, { nativeInstallationCommitted: true, brainId: parentId });
        throw error;
      }
    }, operation.signal);
  }

  /** Use the selected child as the exact native context source while the
   * requesting parent owns the newly scheduled agent. */
  async forkAgentContext(parentId: string, sourceId: string, name: string, operation: BrainStorageOperationHooks,
    boundary?: CommittedAgentForkBoundary): Promise<BrainDocument> {
    if (parentId === sourceId || isSideChatForkId(sourceId) || boundary && sourceId.startsWith("sidechat-"))
      throw new Error("Choose a saved native agent as the fork source.");
    return withBrainWrite(this, [parentId, sourceId], async () => {
      const connected = await pathExists(this.miniConnectedManifestPath(sourceId));
      if (boundary && !connected) throw new Error("Selected Connected Mini Spawn needs a saved Connected Mini agent source.");
      const read = connected ? async (id: string) => {
        this.hostPolicyOptions.beforeSavedDataAccess?.();
        if (await this.cloneCustody.pending(id)) throw new Error("Connected Mini Start cannot read an unpublished owner.");
        const path = this.documentPath(id);
        // Start needs saved identity and lineage, not conversation hydration.
        // get() can migrate a host ledger even with hydrateActivity disabled.
        return this.readExistingBrainDocument(id, path, await readFile(path, "utf8"));
      } : (id: string) => this.get(id, false);
      const [parent, source] = await Promise.all([read(parentId), read(sourceId)]);
      if (source.lineage.parentId !== parentId || source.lineage.rootId !== parent.lineage.rootId)
        throw new Error("The selected fork source is not this parent's agent.");
      if (connected) {
        if (source.config.nativeArchitecture?.formatVersion !== 9 || parent.id !== parentId ||
            source.id !== sourceId || isSideChatForkId(parentId))
          throw new Error("Connected Mini Start needs its exact saved controller and child, not aliases.");
        if (boundary && parent.config.nativeArchitecture?.formatVersion !== 9)
          throw new Error("A selected Connected Mini agent fork needs its original format-9 controller.");
        return this.copyLocalConnectedMini(sourceId, name, "fork", operation, parent, boundary);
      }
      return this.copyOnWriteClone(sourceId, name, "fork", operation, undefined, false, parent);
    }, operation.signal);
  }

  async removeSideChatFork(id: string, parentId: string): Promise<void> {
    if (!isSideChatForkId(id) || id === parentId) throw new Error("Side chat cleanup requires its exact private owner.");
    const info = await lstat(this.brainDirectory(id)).catch((error: NodeJS.ErrnoException) => {
      if (error.code === "ENOENT") return undefined;
      throw error;
    });
    if (!info) return;
    const brain = await this.get(id, false);
    if (brain.lineage.parentId !== parentId || brain.name !== "Temporary side chat")
      throw new Error("Side chat cleanup refused a different saved brain.");
    await this.permanentlyDeleteInstance({ brainId: id, acknowledgedIrreversible: true,
      typedName: brain.name, finalConfirmation: `PERMANENTLY DELETE ${brain.name}` });
  }

  /** Main-only companion of an exact, auto-suspended Best Work native fork. */
  async forkCommittedForAgent(id: string, name: string | undefined,
    boundary: CommittedAgentForkBoundary, operation: BrainStorageOperationHooks): Promise<BrainDocument> {
    const { checkpointId, turnId, actionId, inheritedExecutionId } = boundary;
    if (!/^[a-f0-9]{32}$/.test(checkpointId) || !/^[a-f0-9]{32}$/.test(actionId) || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(turnId) ||
        inheritedExecutionId !== undefined && !/^[a-f0-9]{64}$/.test(inheritedExecutionId)) {
      throw new Error("Native agent fork requires its exact suspended parent checkpoint, turn, and action.");
    }
    const owned = Object.freeze({ checkpointId, turnId, actionId, ...(inheritedExecutionId === undefined ? {} : { inheritedExecutionId }) });
    return withBrainWrite(this, id, async () => {
      if (await pathExists(this.miniConnectedManifestPath(id))) {
        if (inheritedExecutionId !== undefined) throw new Error("Connected Mini agent handoff needs its own Root-selected parent turn, not a borrowed cursor.");
        return this.copyLocalConnectedMini(id, name, "fork", operation, undefined, owned);
      }
      const digest = await this.requireCommittedAgentFork(id, owned, operation.signal);
      return this.copyOnWriteClone(id, name, "fork", operation, { ...owned, digest });
    }, operation.signal);
  }

  private async requireConnectedMiniAgentFork(directory: string, source: SavedMiniConnectedSource,
    boundary: CommittedAgentForkBoundary, options: WholeBrainCatalogReadOptions, alternateSourceId?: string) {
    if (boundary.inheritedExecutionId !== undefined || source.suspendedCheckpointId !== boundary.checkpointId)
      throw new Error("Connected Mini agent fork no longer owns its exact paused parent checkpoint.");
    const selected = await readSavedMiniConnectedExecutionManifest(directory, source.descriptor, source.selectedRootSha256, options);
    const worker = selected.manifest.worker, frontier = selected.manifest.frontier;
    if (selected.checkpointId !== boundary.checkpointId || selected.turnId !== boundary.turnId ||
        !["single-pass", "selected-replay"].includes(String(selected.manifest.phase)) || !isRecord(frontier) ||
        frontier.phase !== "native-text-token-boundary" || !isRecord(worker) || !isRecord(worker.inbox) ||
        !Array.isArray(worker.actions) || !Array.isArray(worker.inbox.awaiting) || !isRecord(worker.inbox.expected)) {
      throw new Error("Connected Mini agent fork must use the original selected action and typed inbox.");
    }
    const pending: Record<string, unknown>[] = [];
    for (const action of worker.actions) {
      if (!isRecord(action) || action.bestWorkDeferredResult !== true) continue;
      const protocol = bestWorkDeferredAgentProtocol(action);
      if (!protocol || action.bestWorkInlineResult === true || typeof action.actionId !== "string" ||
          !/^[a-f0-9]{32}$/.test(action.actionId) || canonicalJson(worker.inbox.expected[action.actionId]) !== canonicalJson(protocol))
        throw new Error("Connected Mini agent fork lost its chosen action or its inbox ownership.");
      if (worker.inbox.awaiting.includes(action.actionId)) pending.push(action);
    }
    const action = pending[0];
    if (pending.length !== 1 || action?.actionId !== boundary.actionId || !isRecord(action.arguments) ||
        (alternateSourceId !== undefined
          ? action.action !== "spawn" || action.arguments.forkFromAgentId !== alternateSourceId
          : action.action !== "start" && (action.action !== "spawn" || Object.hasOwn(action.arguments, "forkFromAgentId")))) {
      throw new Error("Connected Mini can only fork for its exact pending native action and selected source.");
    }
    return selected;
  }

  private async requireCommittedAgentFork(id: string, boundary: CommittedAgentForkBoundary,
    signal: AbortSignal): Promise<string> {
    signal.throwIfAborted();
    if (boundary.inheritedExecutionId !== undefined) {
      const engine = join(this.brainDirectory(id), "engine"), head = join(engine, "brain.json");
      const metadata = await readWholeBrainCatalogMetadata(head, this.catalogReadOptions(signal));
      if (!isRecord(metadata.value) || metadata.value.native_execution != null || metadata.value.ultra_execution != null) {
        throw new Error("Native agent fork needs its committed root with no overlapping root cursor.");
      }
      await requireInheritedAgentSpawnFrontier(engine, metadata.value, id,
        { ...boundary, inheritedExecutionId: boundary.inheritedExecutionId }, signal);
      if (!(await readWholeBrainCatalogMetadata(head, this.catalogReadOptions(signal))).raw.equals(metadata.raw)) {
        throw new Error("Native agent inherited source changed during selected boundary validation.");
      }
      return sha256(metadata.raw);
    }
    const archive = await nativeExecutionFiles(join(this.brainDirectory(id), "engine"), id);
    signal.throwIfAborted();
    const pointer = archive.active;
    const raw = archive.manifests.find(item => item.name === `.execution/${boundary.checkpointId}/m-${pointer?.manifestSha256}.json`)?.value;
    const inbox = raw?.worker?.inbox;
    const pending: string[] = [];
    for (const action of Array.isArray(raw?.worker?.actions) ? raw!.worker.actions as unknown[] : []) {
      if (!isRecord(action) || action.bestWorkDeferredResult !== true) continue;
      const protocol = bestWorkDeferredAgentProtocol(action);
      if (!protocol || action.bestWorkInlineResult === true || typeof action.actionId !== "string" ||
          !/^[a-f0-9]{32}$/.test(action.actionId) || JSON.stringify(inbox?.expected?.[action.actionId]) !== JSON.stringify(protocol)) {
        throw new Error("Native agent fork's saved handoff lost its original selected action or inbox route.");
      }
      if (Array.isArray(inbox?.awaiting) && inbox.awaiting.includes(action.actionId)) pending.push(action.actionId);
    }
    if (!pointer || pointer.checkpointId !== boundary.checkpointId || raw?.status !== "suspended" ||
        raw.frontier?.turnId !== boundary.turnId || !["selected-replay", "single-pass"].includes(raw.phase) ||
        pending.length !== 1 || pending[0] !== boundary.actionId) {
      throw new Error("Native agent fork no longer owns the selected pending Spawn or Start frontier.");
    }
    return pointer.manifestSha256;
  }

  async duplicate(
    id: string,
    name?: string,
    operation?: BrainStorageOperationHooks
  ): Promise<BrainDocument> {
    return withBrainWrite(this, id, async () => await pathExists(this.miniConnectedManifestPath(id))
      ? this.copyLocalConnectedMini(id, name, "duplicate", operation)
      : this.copyOnWriteClone(id, name, "duplicate", operation), operation?.signal);
  }

  private async copyOnWriteClone(
    id: string,
    name: string | undefined,
    operation: "fork" | "duplicate",
    storageOperation?: BrainStorageOperationHooks,
    agentFork?: CommittedAgentForkBoundary & Readonly<{ digest: string }>,
    sideChat = false,
    controllingParent?: Pick<BrainDocument, "id" | "lineage">
  ): Promise<BrainDocument> {
    storageOperation?.signal.throwIfAborted();
    if (await pathExists(this.miniConnectedManifestPath(id))) throw new Error(MINI_RUNTIME_UNAVAILABLE);
    const source = await this.get(id);
    if (source.config.nativeArchitecture?.formatVersion === 9) throw new Error(MINI_RUNTIME_UNAVAILABLE);
    const sourceOriginPath = join(this.brainDirectory(id), "origin.json");
    const hasSourceOrigin = await pathExists(sourceOriginPath);
    let sourceOriginBlob: string | undefined;
    if (hasSourceOrigin) {
      const sourceOriginValue: unknown = JSON.parse(
        await readFile(sourceOriginPath, "utf8")
      );
      const inheritedChecksum = assertOriginChecksum(
        sourceOriginValue,
        "The source origin"
      );
      const sourceOrigin = normalizeBrain(sourceOriginValue);
      if (source.originChecksum !== inheritedChecksum) {
        throw new Error("The source brain does not reference its immutable origin checksum.");
      }
      const neuralOriginPath = join(this.brainDirectory(id), "engine", "origin", "brain.json");
      if (await pathExists(neuralOriginPath)) {
        assertUiNeuralOriginIdentity(
          sourceOrigin,
          JSON.parse(await readFile(neuralOriginPath, "utf8"))
        );
      }
      sourceOriginBlob = (
        await this.adoptFileAsBlob(sourceOriginPath, storageOperation)
      ).hash;
    }
    const fork = clone(source);
    const now = new Date().toISOString();
    fork.id = sideChat ? `sidechat-${randomUUID()}` : randomUUID();
    fork.name =
      name?.trim().slice(0, 120) ||
      `${source.name}${operation === "duplicate" ? " copy" : " fork"}`;
    fork.config.name = fork.name;
    // A copied identity never inherits the source's process-owning Active
    // Mode lease. It can be enabled explicitly after creation.
    fork.config.idleCognition = false;
    if (sideChat) {
      fork.messages = []; fork.traces = []; fork.journal = [];
      fork.config.agentForkEnabled = false; fork.config.bestWorkEnabled = false;
      fork.config.onlineLearning = false;
    }
    fork.createdAt = now;
    fork.updatedAt = now;
    fork.lineage = {
      parentId: controllingParent?.id ?? source.id,
      rootId: source.lineage.rootId,
      generation: (controllingParent?.lineage.generation ?? source.lineage.generation) + 1
    };
    await storageOperation?.checkpoint({
      phase: "planning",
      label: "Validating source lineage and neural generations",
      targetBrainId: fork.id
    });
    fork.journal = [
      ...(fork.journal ?? []),
      {
        id: randomUUID(),
        createdAt: now,
        kind: "fork",
        summary:
          operation === "duplicate"
            ? `Duplicated from ${source.name} with copy-on-write neural storage.`
            : `Forked from ${source.name}.`,
        detail: JSON.stringify({
          sourceBrainId: source.id,
          operation,
          copyOnWrite: true
        })
      }
    ];
    if (hasSourceOrigin) {
      // A duplicate/fork branches the mutable identity, not its ancestry.
      // Keep both the checksum pointer and immutable UI snapshot identical to
      // the source lineage, matching engine/origin's copy-on-write semantics.
      fork.originChecksum = source.originChecksum;
    } else {
      // Stable-v1 repositories always have origin.json. This fallback keeps a
      // recoverable behavior for an older hand-created document missing it.
      fork.originChecksum = undefined;
      fork.originChecksum = originChecksumFor(fork);
    }
    const directory = this.brainDirectory(fork.id);
    let custody: BrainCloneHandle | undefined;
    try {
      await storageOperation?.checkDisk(
        this.root,
        Buffer.byteLength(JSON.stringify(fork)) + 64 * 1024 // bounded durable clone custody and atomic-write scratch
      );
      storageOperation?.signal.throwIfAborted();
      custody = await this.cloneCustody.begin(source.id, fork.id, operation);
      await mkdir(join(directory, "snapshots"), { recursive: true });
      if (!sideChat) await ConversationLedger.clone(
        this.brainDirectory(source.id),
        directory,
        source.id,
        fork.id
      );
      if (!sideChat) await BrainActivityLedger.clone(
        this.brainDirectory(source.id),
        directory,
        source.id,
        fork.id
      );
      await this.compactActivityDocument(fork, false, false);
      await initializeInstanceVoice(directory, fork.id, "copy-auto");
      await atomicWrite(this.documentPath(fork.id), JSON.stringify(fork, null, 2));
      if (sourceOriginBlob) {
        await this.linkBlobTo(
          sourceOriginBlob,
          join(directory, "origin.json"),
          storageOperation
        );
      } else {
        await storageOperation?.checkDisk(
          this.root,
          Buffer.byteLength(JSON.stringify(fork))
        );
        await writeFile(join(directory, "origin.json"), JSON.stringify(fork, null, 2), {
          encoding: "utf8",
          flag: "wx",
          mode: 0o600
        });
      }
      const nativeCopy = await this.cloneEngineState(
        source.id,
        fork.id,
        fork.name,
        storageOperation,
        agentFork
      );
      if (!nativeCopy && !agentFork) await snapshotNativeExecution(join(this.brainDirectory(source.id), "engine"), join(directory, "engine"), {
        sourceBrainId: source.id, targetBrainId: fork.id, signal: storageOperation?.signal,
        checkDisk: async bytes => { await storageOperation?.checkDisk(this.root, bytes); }
      });
      if (!sideChat) await cloneLearningWorkspace(this.brainDirectory(source.id), directory, source.id, fork.id, {
        signal: storageOperation?.signal, checkDisk: async bytes => { await storageOperation?.checkDisk(this.root, bytes); },
        admitMetadata: this.teacherMetadataAdmission(storageOperation?.signal)
      });
      const evolutionArchive = sideChat ? undefined : await savedEvolutionArchive(this.brainDirectory(source.id));
      if (evolutionArchive) {
        const hash = await this.storeFileAsBlob(evolutionArchive, storageOperation);
        await this.linkBlobTo(hash, join(directory, "evolution", "archive.json"), storageOperation);
      }
      // Fork/duplicate is an explicit trusted local operation. Preserve the
      // selected parent policy, but give the new identity its own revision
      // history and receipts rather than sharing authorization state.
      await this.toolPermissionStore.initializeIdentity(
        fork.id,
        sideChat ? DEFAULT_TOOL_PERMISSIONS.map(permission => ({ ...permission, level: "off" as const })) : source.toolPermissions ?? DEFAULT_TOOL_PERMISSIONS
      );
      let completed = await this.cloneReadOwner.run(fork.id, async () => {
        if (!sideChat) await this.pluginPortability?.cloneTrusted(source.id, fork.id);
        return clone(await this.get(fork.id));
      });
      storageOperation?.signal.throwIfAborted();
      if (!sideChat) completed = await this.accountCopiedAgentData(completed, "clone", source, storageOperation, custody);
      // This fresh clone is still hidden by its actual custody. Only locally
      // reviewed storage fields may differ from the copied source settings.
      await atomicWrite(this.documentPath(completed.id), JSON.stringify(completed, null, 2));
      if (agentFork && await this.requireCommittedAgentFork(source.id, agentFork, storageOperation!.signal) !== agentFork.digest) {
        throw new Error("Native agent fork's suspended source changed before child publication.");
      }
      await custody.complete(operation === "fork" ? storageOperation?.beforeForkPublication : undefined);
      await this.observeCommittedBrain(completed);
      this.agentDataInstallations.delete(completed.id);
      return completed;
    } catch (error) {
      // Custody owns only this exact fresh target. A completed or replaced
      // directory can never be deleted by a late cancellation/error.
      if (custody && !pendingUltraStageRetirement(error)) {
        try {
          await custody.writerUnwound();
          const disposition = await custody.abort();
          if (disposition.state === "published") {
            const completed = clone(await this.get(fork.id));
            await this.observeCommittedBrain(completed); this.agentDataInstallations.delete(fork.id);
            return completed;
          }
          if (disposition.state === "removed") this.agentDataInstallations.delete(fork.id);
        } catch (cleanupError) {
          if (error instanceof Error) Object.assign(error, { recoverable: true, cleanupError });
        }
      }
      throw error;
    }
  }

  async remove(id: string): Promise<boolean> {
    return withBrainWrite(this, id, () => this.removeUnlocked(id));
  }

  async permanentlyDeleteInstance(
    request: DeleteInstanceRequest
  ): Promise<DeleteInstanceResult> {
    const id = requireSafeId(request.brainId);
    return withBrainWrite(this, id, async () => {
      const brain = await this.get(id);
      if (request.acknowledgedIrreversible !== true) {
        throw new Error("Permanent deletion requires accepting the irreversible warning.");
      }
      if (request.typedName !== brain.name) {
        throw new Error("The typed instance name does not match exactly.");
      }
      const requiredFinal = `PERMANENTLY DELETE ${brain.name}`;
      if (request.finalConfirmation !== requiredFinal) {
        throw new Error(`Final confirmation must exactly match: ${requiredFinal}`);
      }

      const rootPath = await realpath(this.root);
      const source = this.brainDirectory(id);
      const sourceInfo = await lstat(source).catch(() => undefined);
      if (!sourceInfo) throw new Error(`Instance "${id}" was not found.`);
      if (!sourceInfo.isDirectory() || sourceInfo.isSymbolicLink()) {
        throw new Error("The instance path is not a safe app-managed directory.");
      }
      const exactPath = await realpath(source);
      if (dirname(exactPath) !== rootPath || basename(exactPath) !== id) {
        throw new Error("Permanent deletion escaped the exact app-managed instance directory.");
      }

      await this.hostPolicyOptions.beforeRemoveBrain?.(id);
      await rm(exactPath, { recursive: true, force: false });
      // The identity deletion is already committed; policy cleanup cannot
      // make callers retry the destructive operation.
      await this.toolPermissionStore.removeIdentity(id).catch((error) =>
        this.observeCommitError("removed", id, error)
      );
      await this.pluginPortability?.removeBrain(id).catch((error) =>
        this.observeCommitError("removed", id, error)
      );
      await this.observeRemovedBrain(id);
      const reclaimed = await this.collectUnreferencedBlobs().catch(() => ({
        removedSharedBlobs: 0,
        reclaimedBytes: 0
      }));
      return {
        deleted: true,
        brainId: id,
        name: brain.name,
        recoverable: false,
        ...reclaimed
      };
    });
  }

  private async removeUnlocked(id: string): Promise<boolean> {
    const source = this.brainDirectory(id);
    if (!(await pathExists(source))) return false;
    const trashName = `${requireSafeId(id)}-${Date.now()}`;
    await this.hostPolicyOptions.beforeRemoveBrain?.(id);
    await rename(source, join(this.root, ".trash", trashName));
    await this.observeRemovedBrain(id);
    return true;
  }

  async snapshot(
    id: string,
    label?: string,
    operation?: BrainStorageOperationHooks,
    prepare?: () => Promise<void>
  ): Promise<BrainSnapshotSummary> {
    return withBrainWrite(
      this,
      id,
      async () => {
        operation?.signal.throwIfAborted();
        await prepare?.();
        operation?.signal.throwIfAborted();
        return this.snapshotUnlocked(id, label, operation);
      },
      operation?.signal
    );
  }

  /** Main-only registration. Publication still uses the ordinary exact snapshot
   * writer; installing it uses restoreSnapshot and its staged-host rollback. */
  async withNativeEvolutionInstallation<T>(selection: VerifiedNativeEvolutionSelection, operationId: string,
    operation: (writer: NativeEvolutionInstallationWriter) => Promise<T>, signal?: AbortSignal): Promise<T> {
    const custody = nativeEvolutionSelectionCustody(selection);
    const parent = this.nativeEvolutionWriterContext.getStore();
    if (parent && this.nativeEvolutionWriterHeld(parent, parent.brainId)) throw new Error("A native install callback cannot acquire another replacement writer.");
    if (resolve(this.brainDirectory(selection.brainId)) !== custody.brainDirectory || !SAFE_ID.test(operationId)) throw new Error("Native install writer belongs to another exact owner/operation.");
    return withBrainWrite(this, selection.brainId, async () => {
      const writer = Object.freeze({ brainId: selection.brainId, operationId });
      const state = { selection, active: true, pending: undefined as Promise<unknown> | undefined, snapshotId: undefined as string | undefined };
      this.nativeEvolutionWriters.set(writer, state);
      return this.nativeEvolutionWriterContext.run(writer, async () => {
        try { return await operation(writer); }
        finally {
          // An accidentally unawaited owned transfer cannot release FIFO while
          // it can still mutate files. No neural/user/network wait is retained.
          try { if (state.pending) await state.pending; }
          finally { state.active = false; this.nativeEvolutionWriters.delete(writer); }
        }
      });
    }, signal);
  }

  nativeEvolutionWriterHeld(writer: NativeEvolutionInstallationWriter, brainId: string): boolean {
    const state = this.nativeEvolutionWriters.get(writer);
    return !!state?.active && this.nativeEvolutionWriterContext.getStore() === writer && writer.brainId === brainId;
  }

  async runNativeEvolutionWriter<T>(writer: NativeEvolutionInstallationWriter, brainId: string,
    operation: () => Promise<T>): Promise<T> {
    if (!this.nativeEvolutionWriterHeld(writer, brainId)) throw new Error("Native installation has no actual same-async-scope FIFO writer.");
    const state = this.nativeEvolutionWriters.get(writer)!;
    if (state.pending) throw new Error("A native install resource callback cannot reenter its active file publication.");
    const pending = Promise.resolve().then(operation);
    state.pending = pending;
    try { return await pending; } finally { if (state.pending === pending) state.pending = undefined; }
  }

  async bindNativeEvolutionSuspension(writer: NativeEvolutionInstallationWriter, boundary: unknown,
    operation?: BrainStorageOperationHooks): Promise<void> {
    return this.runNativeEvolutionWriter(writer, writer.brainId, async () => {
      const state = this.nativeEvolutionWriters.get(writer)!;
      if (!state.snapshotId || state.suspension) throw new Error("Native suspension must bind once to its registered replacement recovery point.");
      const receipt = JSON.parse(JSON.stringify(boundary)) as unknown;
      await assertNativeEvolutionSuspended(state.selection, receipt, writer.operationId, this.catalogReadOptions(operation?.signal));
      state.suspension = receipt;
    });
  }

  async prepareNativeEvolutionSelection(id: string, candidateId: string, kind: NativeEvolutionInstallOperation,
    operation?: BrainStorageOperationHooks): Promise<VerifiedNativeEvolutionSelection> {
    return withBrainWrite(this, id, async () => {
      if ((await this.get(id)).config.nativeArchitecture?.formatVersion === 9) throw new Error(MINI_RUNTIME_UNAVAILABLE);
      return issueNativeEvolutionSelection(this.brainDirectory(id), id, candidateId, kind, this.catalogReadOptions(operation?.signal));
    }, operation?.signal);
  }

  async snapshotNativeEvolution(selection: VerifiedNativeEvolutionSelection,
    operation?: BrainStorageOperationHooks, writer?: NativeEvolutionInstallationWriter): Promise<BrainSnapshotSummary> {
    const custody = nativeEvolutionSelectionCustody(selection);
    if (resolve(this.brainDirectory(selection.brainId)) !== custody.brainDirectory) throw new Error("Native candidate custody belongs to another repository.");
    const snapshot = async (): Promise<BrainSnapshotSummary> => {
      if (writer && this.nativeEvolutionWriters.get(writer)?.selection !== selection) throw new Error("Native install writer selects another candidate.");
      const result = await this.snapshotUnlocked(selection.brainId, `Native ${selection.operation} · ${selection.candidateId.slice(0, 12)}`, operation, selection);
      if (writer) this.nativeEvolutionWriters.get(writer)!.snapshotId = result.id;
      return result;
    };
    return writer ? this.runNativeEvolutionWriter(writer, selection.brainId, snapshot)
      : withBrainWrite(this, selection.brainId, snapshot, operation?.signal);
  }

  private async assertConnectedMiniSnapshotFences(directory: string, source: Pick<SavedMiniConnectedSource, "brainId" | "descriptor">, signal?: AbortSignal): Promise<void> {
    const engine = join(directory, "engine");
    signal?.throwIfAborted(); await this.assertUnlearningSnapshotAllowed(source.brainId, engine);
    for (const region of source.descriptor.regions) {
      signal?.throwIfAborted();
      const saved = join(engine, "mini-connected-sources", ...region.path.split("/"));
      await this.assertUnlearningSnapshotAllowed(region.sourceId, saved);
      if (region.originRootSha256 !== null) await this.assertUnlearningSnapshotAllowed(region.sourceId, join(saved, "origin"));
    }
    signal?.throwIfAborted();
  }

  private async hashConnectedMiniSnapshotFile(path: string, signal?: AbortSignal): Promise<string> {
    signal?.throwIfAborted();
    const before = await lstat(path, { bigint: true });
    const identity = (info: typeof before) => [info.dev, info.ino, info.mode, info.size, info.mtimeNs, info.ctimeNs].join(":");
    if (!before.isFile() || await realpath(path) !== path) throw new Error("Connected Mini Recovery Point file is not owned.");
    const handle = await open(path, fsConstants.O_RDONLY | (process.platform === "win32" ? 0 : fsConstants.O_NOFOLLOW));
    try {
      const requireCurrent = async () => {
        signal?.throwIfAborted();
        if (identity(await handle.stat({ bigint: true })) !== identity(before) || identity(await lstat(path, { bigint: true })) !== identity(before))
          throw new Error("Connected Mini Recovery Point file changed while hashing.");
      };
      await requireCurrent();
      const hash = createHash("sha256");
      for await (const chunk of handle.createReadStream({ autoClose: false, highWaterMark: 65_536, signal })) hash.update(chunk);
      await requireCurrent(); return hash.digest("hex");
    } finally { await handle.close(); }
  }

  private async verifyConnectedMiniStandaloneLedger(path: string, id: string): Promise<void> {
    const info = await lstat(path, { bigint: true });
    if (!info.isFile() || await realpath(path) !== path) throw new Error("Connected Mini saved ledger is not an owned regular file.");
    for (const suffix of ["-wal", "-shm", "-journal"]) {
      const sidecar = await lstat(path + suffix).catch((error: NodeJS.ErrnoException) => { if (error.code !== "ENOENT") throw error; });
      if (sidecar) throw new Error("Connected Mini saved ledger must not have a live SQLite sidecar.");
    }
    const file = await open(path, fsConstants.O_RDONLY | (process.platform === "win32" ? 0 : fsConstants.O_NOFOLLOW));
    try {
      const header = Buffer.alloc(100), { bytesRead } = await file.read(header, 0, header.length, 0);
      if (bytesRead !== header.length || !header.subarray(0, 16).equals(Buffer.from("SQLite format 3\0")) || header[18] !== 1 || header[19] !== 1)
        throw new Error("Connected Mini saved ledger is not an immutable standalone SQLite image.");
    } finally { await file.close(); }
    const database = new DatabaseSync(sqliteFilename(path), { readOnly: true });
    try {
      database.exec("PRAGMA trusted_schema=OFF; PRAGMA query_only=ON; PRAGMA cache_size=-256;");
      if (database.prepare("SELECT value FROM meta WHERE key='brainId'").get()?.value !== id ||
          database.prepare("PRAGMA quick_check").get()?.quick_check !== "ok") throw new Error("Connected Mini saved ledger lost its exact owner or integrity.");
    } finally { database.close(); }
  }

  private async requireQuiescentConnectedMiniFork(directory: string, brain: BrainDocument, signal?: AbortSignal): Promise<void> {
    signal?.throwIfAborted();
    if (brain.readiness.state !== "ready") throw new Error("Connected Mini Fork requires a ready saved parent.");
    const engine = join(directory, "engine"), path = join(engine, ".execution");
    const architecture = brain.config.nativeArchitecture;
    if (architecture?.formatVersion === 9) {
      await requireQuiescentMiniConnectedHistory(engine, brain.id, architecture.sha256, architecture.regions.length,
        this.catalogReadOptions(signal, false));
      return;
    }
    const owned = await lstat(path).catch((cause: NodeJS.ErrnoException) => { if (cause.code !== "ENOENT") throw cause; });
    if (!owned) return;
    const refused = () => new Error("Connected Mini Fork needs a quiescent saved parent without a retained execution or continuation.");
    if (!owned.isDirectory() || await realpath(path) !== path) throw refused();
    // The ordinary controller keeps its original lifecycle guard. Its
    // execution markers are not the format-9 Root-selected protocol.
    for await (const entry of await opendir(path)) {
      signal?.throwIfAborted();
      if (entry.name !== "unloaded.json" || !entry.isFile()) throw refused();
    }
    const selected = await nativeExecutionFiles(engine, brain.id);
    if (selected.active || selected.ordinaryRoot || [...selected.files.keys()].some(key => key !== ".execution/unloaded.json")) throw refused();
    signal?.throwIfAborted();
  }

  private async selectConnectedMiniForkController(parent: BrainDocument, options: WholeBrainCatalogReadOptions,
    committed?: Readonly<{ boundary: CommittedAgentForkBoundary; sourceId: string }>) {
    const input = this.brainDirectory(parent.id), directory = await realpath(input), original = await lstat(input, { bigint: true });
    const selected = Object.freeze({ id: parent.id, rootId: requireSafeId(parent.lineage.rootId), generation: parent.lineage.generation });
    const checkOwner = async () => {
      options.signal?.throwIfAborted();
      const named = await lstat(input, { bigint: true });
      if (!original.isDirectory() || !named.isDirectory() || named.dev !== original.dev || named.ino !== original.ino ||
          named.birthtimeNs !== original.birthtimeNs || await realpath(input) !== directory || directory !== join(await realpath(this.root), parent.id))
        throw new Error("Connected Mini Start requires its same owned controller directory, not an alias.");
    };
    await checkOwner();
    if (parent.readiness.state !== "ready" || !Number.isSafeInteger(selected.generation) || selected.generation < 0 || selected.generation >= 1_000_000 ||
        ![8, 9].includes(parent.config.nativeArchitecture?.formatVersion ?? 0))
      throw new Error("Connected Mini Start needs an actual ready Mini controller and valid lineage.");
    const path = join(directory, "brain.json"), engine = join(directory, "engine"), metadataPath = join(engine, "brain.json");
    const doc = await readWholeBrainCatalogMetadata(path, options), wire = doc.value;
    if (!isRecord(wire) || wire.id !== selected.id || !isRecord(wire.readiness) || wire.readiness.state !== "ready" ||
        !isRecord(wire.lineage) || wire.lineage.rootId !== selected.rootId || wire.lineage.generation !== selected.generation)
      throw new Error("Connected Mini Start lost its exact saved controlling parent lineage.");
    const connected = this.connectedMiniChatSource(parent);
    const solo = parent.config.nativeArchitecture?.formatVersion === 8 ?
      await readSavedMiniRuntimeShapeFromPaths({ boundaryDirectory: directory, metadataPath, stateDirectory: join(engine, "state") }, parent.id, options) : undefined;
    const expectedRoot = connected?.selectedRootSha256 ?? solo?.metadataSha256;
    if (!expectedRoot || (connected?.descriptor ?? solo?.descriptor)?.sha256 !== parent.config.nativeArchitecture?.sha256)
      throw new Error("Connected Mini Start needs its actual saved controller architecture.");
    const root = await readWholeBrainCatalogMetadata(metadataPath, options);
    if (sha256(root.raw) !== expectedRoot || !isRecord(root.value) || root.value.brain_id !== parent.id || root.value.native_execution != null ||
        root.value.ultra_execution != null || connectedExecutionEntries(root.value).some(entry => ["queued", "suspended"].includes(entry.status)))
      throw new Error("Connected Mini agent fork needs the same owned controller Root without an overlapping cursor.");
    const requireCurrent = async () => {
      await checkOwner();
      await readWholeBrainCatalogMetadata(path, options, { bytes: doc.raw.length, sha256: sha256(doc.raw) });
      await readWholeBrainCatalogMetadata(metadataPath, options, { bytes: root.raw.length, sha256: expectedRoot });
      if (committed) {
        if (!connected) throw new Error("Selected Connected Mini Spawn lost the exact connected controller.");
        await this.assertConnectedMiniSnapshotFences(directory, connected, options.signal);
        await this.requireConnectedMiniAgentFork(directory, connected, committed.boundary, options, committed.sourceId);
      } else await this.requireQuiescentConnectedMiniFork(directory, parent, options.signal);
    };
    await requireCurrent();
    return { selected, requireCurrent };
  }

  private async copyLocalConnectedMini(id: string, name: string | undefined, kind: "fork" | "duplicate", operation?: BrainStorageOperationHooks,
    parent?: BrainDocument, agentBoundary?: CommittedAgentForkBoundary): Promise<BrainDocument> {
    this.hostPolicyOptions.beforeSavedDataAccess?.();
    if (!this.miniConnectedIdentityStager) throw new Error(MINI_RUNTIME_UNAVAILABLE);
    if (await this.cloneCustody.pending(id)) throw new Error(`This copy is still being completed; it cannot be ${kind === "fork" ? "forked" : "duplicated"} yet.`);
    const input = this.brainDirectory(id), directory = await realpath(input), options = this.catalogReadOptions(operation?.signal, false);
    const folder = kind === "fork" ? await lstat(input, { bigint: true }) : undefined;
    const requireForkOwner = async () => {
      if (!folder) return;
      const visible = await lstat(input, { bigint: true });
      if (!folder.isDirectory() || !visible.isDirectory() || visible.dev !== folder.dev || visible.ino !== folder.ino ||
          visible.birthtimeNs !== folder.birthtimeNs || await realpath(input) !== directory || directory !== join(await realpath(this.root), id))
        throw new Error("Connected Mini Fork requires the same owned saved parent directory, not an alias.");
    };
    await requireForkOwner();
    const currentPath = join(directory, "brain.json"), originPath = join(directory, "origin.json");
    const live = await readWholeBrainCatalogMetadata(currentPath, options), birth = await readWholeBrainCatalogMetadata(originPath, options);
    if (agentBoundary && (kind !== "fork" || !operation))
      throw new Error("Connected Mini committed agent fork needs its original parent and operation.");
    const ownPausedBoundary = parent ? undefined : agentBoundary;
    const { brain: current, source } = await this.reviewMiniConnectedDocument(id, live.value, operation?.signal, Boolean(ownPausedBoundary));
    const paused = ownPausedBoundary && await this.requireConnectedMiniAgentFork(directory, source, ownPausedBoundary, options);
    if (kind === "fork" && !paused) await this.requireQuiescentConnectedMiniFork(directory, current, options.signal);
    if (parent && (kind !== "fork" || parent.id.toUpperCase() === id.toUpperCase() || current.lineage.parentId !== parent.id ||
        current.lineage.rootId !== parent.lineage.rootId)) throw new Error("Connected Mini Start needs the selected child's exact controlling parent.");
    const controller = parent && await this.selectConnectedMiniForkController(parent, options,
      agentBoundary ? { boundary: agentBoundary, sourceId: id } : undefined);
    const forkPolicy = kind === "fork" ? this.toolPermissionStore.captureInstalledForkPolicy(id) : undefined;
    const first = await readSavedMiniConnectedBirthCheckpoint(directory, id, options);
    if (first.connectedMini.architectureSha256 !== source.descriptor.sha256 || current.originChecksum !== assertOriginChecksum(birth.value, "The connected Mini source origin"))
      throw new Error(`Connected Mini ${kind === "fork" ? "Fork" : "Duplicate"} needs the original owner's matching immutable birth.`);
    const origin = normalizeBrain(birth.value, source);
    const originBooks = await readMiniConnectedBirthHost(directory, origin, { ...options, checkDisk: async bytes => {
      if (operation) await operation.checkDisk(directory, bytes); else await ensureDiskReserve(directory, bytes);
    } });
    return this.installFreshConnectedMini({ live: true, descriptor: source.descriptor, ...(forkPolicy ? { forkPolicy } : {}),
      ...(controller ? { controllingParent: controller.selected } : {}),
      ...(paused ? { agentFork: { rootSha256: paused.rootSha256, checkpointId: paused.checkpointId, manifestSha256: paused.manifestSha256 } } : {}),
      current: { directory, document: current, rootSha256: paused?.sourceSha256 ?? source.selectedRootSha256,
        ledgers: { conversationLedgerPath: join(directory, "conversation", "ledger.sqlite3"), activityLedgerPath: BrainActivityLedger.databasePath(directory) } },
      origin: { directory, document: origin, rootSha256: first.metadataSha256, ledgers: originBooks },
      requireCurrent: async () => {
        await requireForkOwner();
        for (const [path, document] of [[currentPath, live], [originPath, birth]] as const)
          await readWholeBrainCatalogMetadata(path, options, { bytes: document.raw.length, sha256: sha256(document.raw) });
        for (const [path, expected] of [[join(directory, "engine", "brain.json"), source.selectedRootSha256],
          [join(directory, "engine", "mini-connected-origin.json"), first.metadataSha256]] as const) {
          if (await this.hashConnectedMiniSnapshotFile(path, operation?.signal) !== expected)
            throw new Error(`Connected Mini changed a selected original Root during ${kind === "fork" ? "Fork" : "Duplicate"}.`);
        }
        await this.assertConnectedMiniSnapshotFences(directory, source, operation?.signal);
        if (ownPausedBoundary) await this.requireConnectedMiniAgentFork(directory, source, ownPausedBoundary, options);
        else if (kind === "fork") await this.requireQuiescentConnectedMiniFork(directory, current, options.signal);
        await controller?.requireCurrent();
        forkPolicy?.requireCurrent();
      }
    }, kind, operation, name);
  }

  private async stageFreshConnectedMiniHost(selection: MiniConnectedIdentitySelection, area: string, scope: "current" | "origin", targetId: string,
    options: WholeBrainCatalogReadOptions, checkDisk: (bytes: number) => Promise<void>, verifyPointProjection = false) {
    const originalId = selection.document.id, input = join(area, `${scope}-host`), output = join(area, `${scope}-rekeyed-host`);
    const inputPaths = { conversationLedgerPath: join(input, "conversation", "ledger.sqlite3"), activityLedgerPath: BrainActivityLedger.databasePath(input) };
    const paths = [[selection.ledgers.conversationLedgerPath, inputPaths.conversationLedgerPath],
      [selection.ledgers.activityLedgerPath, inputPaths.activityLedgerPath]] as const;
    const pins: { path: string; sha256: string }[] = [];
    let total = 0;
    for (const [index, [source, destination]] of paths.entries()) {
      await this.verifyConnectedMiniStandaloneLedger(source, originalId);
      const digest = await this.hashConnectedMiniSnapshotFile(source, options.signal), bytes = (await lstat(source)).size;
      if (selection.ledgerSha256 && digest !== selection.ledgerSha256[index])
        throw new Error("Connected Mini changed an original archive host ledger receipt.");
      await checkDisk(bytes);
      await mkdir(dirname(destination), { recursive: true, mode: 0o700 });
      await copyFile(source, destination, fsConstants.COPYFILE_EXCL);
      if (await fileSha256(destination, options.signal) !== digest) throw new Error("Connected Mini changed an original host book while privately copying it.");
      total += bytes; pins.push({ path: source, sha256: digest });
    }
    // The rekey helper first validates the original ledger shape/owner and
    // then runs stock cloning on its own copies. Read the original summaries
    // only from *our* disposable copy after that validation, not from live files.
    const staged = await stageMiniConnectedHostRekey(inputPaths, originalId, output, targetId, { ...options, checkDisk });
    const census = new DatabaseSync(sqliteFilename(inputPaths.conversationLedgerPath), { readOnly: true });
    let rows: number;
    try {
      rows = Number(census.prepare("SELECT count(*) AS n FROM entries").get()?.n);
      if (verifyPointProjection) {
        const find = census.prepare("SELECT payload_json FROM entries WHERE entry_key=? AND kind=?");
        for (const [kind, objects] of [["message", selection.document.messages], ["trace", selection.document.traces]] as const) {
          for (const value of objects) {
            options.signal?.throwIfAborted();
            const json = find.get(`${kind}:${value.id}`, kind)?.payload_json;
            if (typeof json !== "string" || canonicalJson(JSON.parse(json)) !== canonicalJson(value))
              throw new Error("Connected Mini Recovery Point has inline conversation evidence outside its verified host book.");
          }
        }
      }
    }
    finally { census.close(); }
    await admitWholeBrainCatalogMemory(options, total * 16 + rows * 2048 + 2 * 1024 * 1024, "Connected Mini original host summary verification");
    const originalConversation = await ConversationLedger.open(input, originalId);
    let conversation: ReturnType<ConversationLedger["integrity"]>;
    try { conversation = originalConversation.integrity(); } finally { originalConversation.close(); }
    const originalActivity = await BrainActivityLedger.open(input, originalId);
    let activity: BrainActivityLedgerSummary;
    try {
      activity = originalActivity.integrity();
      if (verifyPointProjection && ((selection.document.journal ?? []).some(row => canonicalJson(row) !== canonicalJson(originalActivity.journalById(row.id))) ||
          selection.document.trainingSources.some(row => canonicalJson(row) !== canonicalJson(originalActivity.trainingSourceById(row.id))))) {
        throw new Error("Connected Mini Recovery Point has inline activity evidence outside its verified host book.");
      }
    } finally { originalActivity.close(); }
    if (scope === "origin" && (canonicalJson(conversation) !== canonicalJson(selection.document.conversation) ||
        canonicalJson(activity) !== canonicalJson(selection.document.activity))) {
      throw new Error("Connected Mini immutable birth host heads differ from its original document.");
    }
    // The ordinary snapshot producer may serialize hydrated presentation rows.
    // They were proved against the included originals above. Use the rekeyed
    // books as authority rather than re-append an old owner's inline rows.
    const document = { ...selection.document, conversation, activity,
      ...(verifyPointProjection ? { messages: [], traces: [], journal: [], trainingSources: [] } : {}) };
    return { directory: output, staged, document, requireCurrent: async () => {
      for (const pin of pins) {
        await this.verifyConnectedMiniStandaloneLedger(pin.path, originalId);
        if (await this.hashConnectedMiniSnapshotFile(pin.path, options.signal) !== pin.sha256)
          throw new Error("Connected Mini original host book changed before fresh identity publication.");
      }
    } };
  }

  /** Only stock committed host assets. Nothing here modifies the original
   * index or places host files inside either native Worker staging scope. */
  private async stageFreshConnectedMiniAssets(selection: MiniConnectedIdentitySelection, originalEngine: string, host: string,
    targetId: string, options: WholeBrainCatalogReadOptions, checkDisk: (bytes: number) => Promise<void>) {
    const sourceId = selection.document.id, engine = join(host, "engine"), sourceArtifacts = join(originalEngine, "artifacts"), outputArtifacts = join(engine, "artifacts");
    const sourceFiles = new Map<string, { bytes: number; sha256: string }>();
    const names = async (): Promise<string[]> => {
      const owner = await lstat(sourceArtifacts).catch((error: NodeJS.ErrnoException) => { if (error.code !== "ENOENT") throw error; });
      if (!owner) return [];
      if (!owner.isDirectory() || await realpath(sourceArtifacts) !== sourceArtifacts) throw new Error("Connected Mini source artifact directory is not owned.");
      const entries = await readdir(sourceArtifacts, { withFileTypes: true });
      const result: string[] = [];
      for (const entry of entries) {
        options.signal?.throwIfAborted();
        if (!entry.isFile() || /(?:-wal|-shm|-journal)$/.test(entry.name)) throw new Error("Connected Mini artifacts must be standalone committed files, without active output or SQLite sidecars.");
        assertAllowedBundlePath(`artifacts/${entry.name}`); result.push(entry.name);
      }
      return result.sort();
    };
    const remember = async (local: string, path: string) => {
      const info = await lstat(path), sha256 = await this.hashConnectedMiniSnapshotFile(path, options.signal);
      const archive = selection.assetReceipt?.(local);
      if (selection.assetReceipt && (!archive || archive.bytes !== info.size || archive.sha256 !== sha256))
        throw new Error("Connected Mini asset changed from its exact archive receipt.");
      const receipt = { bytes: info.size, sha256 }; sourceFiles.set(local, receipt); return receipt;
    };
    await mkdir(engine, { recursive: true, mode: 0o700 });
    const initial = await names();
    if (initial.length) {
      const originalDatabase = ArtifactIndexStore.databasePath(sourceArtifacts), originalLegacy = ArtifactIndexStore.legacyPath(sourceArtifacts);
      const indexNames = [basename(originalDatabase), basename(originalLegacy)].filter(name => initial.includes(name));
      if (indexNames.length !== 1) throw new Error("Connected Mini artifact files need one unambiguous committed index.");
      const indexName = indexNames[0]!, path = join(sourceArtifacts, indexName), database = ArtifactIndexStore.databasePath(outputArtifacts);
      if (path === originalDatabase) await this.verifyConnectedMiniStandaloneLedger(path, sourceId);
      const indexReceipt = await remember(`artifacts/${indexName}`, path);
      await admitWholeBrainCatalogMemory(options, 16 * indexReceipt.bytes + 2 * 1024 * 1024, "Connected Mini committed artifact index and row history");
      await checkDisk(indexReceipt.bytes * 3 + 65536);
      await copyMutableFileIsolated(path, join(outputArtifacts, indexName), { expectedSha256: indexReceipt.sha256, mode: 0o600 });
      // Legacy stock migration may only run on this disposable copy. A live
      // SQLite book is re-owned exactly as in ordinary archive import.
      if (path === originalLegacy) (await ArtifactIndexStore.open(outputArtifacts, sourceId)).close();
      const checkSchema = new DatabaseSync(sqliteFilename(database), { readOnly: true });
      try {
        checkSchema.exec("PRAGMA trusted_schema=OFF; PRAGMA query_only=ON; PRAGMA cache_size=-256;");
        const objects = checkSchema.prepare("SELECT name,type FROM sqlite_schema WHERE name NOT LIKE 'sqlite_autoindex_%' ORDER BY name").all();
        if (objects.length !== 2 || objects[0]?.name !== "artifacts" || objects[1]?.name !== "meta" || objects.some(row => row.type !== "table") ||
            checkSchema.prepare("SELECT COUNT(*) AS n FROM meta").get()?.n !== 6)
          throw new Error("Connected Mini artifact ledger has unsupported or live record kinds.");
      } finally { checkSchema.close(); }
      const original = await ArtifactIndexStore.open(outputArtifacts, sourceId);
      let expected: PersistedArtifactIndex, head: ReturnType<ArtifactIndexStore["integrity"]>;
      try { head = original.integrity(); expected = original.snapshot(targetId); } finally { original.close(); }
      const outputIndex = new DatabaseSync(sqliteFilename(database));
      try {
        outputIndex.exec("PRAGMA trusted_schema=OFF; PRAGMA synchronous=FULL;");
        let index = 0;
        for (const row of outputIndex.prepare("SELECT payload_json FROM artifacts ORDER BY sequence").iterate()) {
          options.signal?.throwIfAborted();
          if (row.payload_json !== JSON.stringify(expected.artifacts[index++]))
            throw new Error("Connected Mini artifact ledger has an unsupported or non-stock historical record.");
        }
        if (index !== expected.artifacts.length || outputIndex.prepare("UPDATE meta SET value=? WHERE key='brainId' AND value=?").run(targetId, sourceId).changes !== 1)
          throw new Error("Connected Mini artifact ledger lost its exact original owner.");
      } finally { outputIndex.close(); }
      const rebound = await ArtifactIndexStore.open(outputArtifacts, targetId);
      try {
        if (canonicalJson(rebound.integrity()) !== canonicalJson(head) || canonicalJson(rebound.snapshot()) !== canonicalJson(expected))
          throw new Error("Connected Mini re-key changed the original artifact ledger history.");
      } finally { rebound.close(); }
      const payloads = new Map<string, { bytes: number; sha256: string }>();
      for (const artifact of expected.artifacts) {
        const name = basename(artifact.relativePath), prior = payloads.get(name);
        if (name === basename(database) || name === basename(originalLegacy) || prior && (prior.bytes !== artifact.bytes || prior.sha256 !== artifact.sha256))
          throw new Error("Connected Mini artifact ledger contains colliding payload references.");
        payloads.set(name, artifact);
      }
      if (canonicalJson([indexName, ...payloads.keys()].sort()) !== canonicalJson(initial))
        throw new Error("Connected Mini artifact directory contains missing or unindexed media.");
      for (const [name, expected] of payloads) {
        const path = join(sourceArtifacts, name), observed = await remember(`artifacts/${name}`, path);
        if (observed.bytes !== expected.bytes || observed.sha256 !== expected.sha256) throw new Error("Connected Mini indexed artifact bytes changed.");
        await checkDisk(observed.bytes);
        await copyMutableFileIsolated(path, join(outputArtifacts, name), { expectedSha256: observed.sha256, mode: 0o600 });
      }
    }
    const taskScratch = join(host, "original-tasks");
    await mkdir(taskScratch, { mode: 0o700 });
    const taskEngine = join(taskScratch, "engine"), mcp = { ...options, checkDisk };
    const tasks = await captureMcpTaskCustody(originalEngine, taskEngine, mcp);
    for (const [local, path] of tasks) await remember(local, path);
    if (tasks.size) {
      await mergeMcpTaskCustody(taskEngine, engine, mcp);
      const history = await mcpTaskCustodyFiles(engine, mcp);
      if ([...history.keys()].some(name => !name.startsWith(`${MCP_TASK_DIRECTORY}/lineage/`)))
        throw new Error("Connected Mini copied MCP evidence outside its dormant historical namespace.");
    }
    const stamp = (info: BigIntStats) => [info.dev, info.ino, info.mode, info.size, info.mtimeNs, info.ctimeNs].join(":");
    const staged = new Map<string, string>();
    for (const [local, path] of await savedTreeFiles(engine)) staged.set(local, stamp(await lstat(path, { bigint: true })));
    return { engine, sourceFiles, requireStaged: async () => {
      const files = await savedTreeFiles(engine);
      if (files.size !== staged.size) throw new Error("Connected Mini staged asset scope changed before publication.");
      for (const [local, path] of files) if (stamp(await lstat(path, { bigint: true })) !== staged.get(local) || await realpath(path) !== path)
        throw new Error("Connected Mini staged artifact or MCP history changed before publication.");
    }, requireCurrent: async () => {
      if (canonicalJson(await names()) !== canonicalJson(initial)) throw new Error("Connected Mini original artifact inventory changed before publication.");
      for (const [local, receipt] of sourceFiles) if (local.startsWith("artifacts/")) {
        if (await this.hashConnectedMiniSnapshotFile(join(originalEngine, local), options.signal) !== receipt.sha256)
          throw new Error("Connected Mini original artifact bytes changed before publication.");
      }
      await withMcpTaskSnapshot(dirname(originalEngine), async () => {
        const current = await mcpTaskCustodyFiles(originalEngine, mcp);
        if (current.size !== tasks.size) throw new Error("Connected Mini original MCP history changed before publication.");
        for (const [local, path] of current) if (await this.hashConnectedMiniSnapshotFile(path, options.signal) !== sourceFiles.get(local)?.sha256)
          throw new Error("Connected Mini original MCP task receipt changed before publication.");
      }, options.signal);
    } };
  }

  private async verifyFreshConnectedMiniStage(input: MiniConnectedIdentityStageInput, options: WholeBrainCatalogReadOptions,
    retain: () => void, includeLearnedSelection = false): Promise<SavedMiniConnectedReboundPair> {
    const stage = this.miniConnectedIdentityStager;
    if (!stage) throw new Error(MINI_RUNTIME_UNAVAILABLE);
    let receipt: SavedMiniConnectedReboundPair;
    try { receipt = await stage(input); }
    catch (error) {
      if (error instanceof Error && error.name === "MiniConnectedRebindRetainedError") retain();
      throw error;
    }
    if (receipt.brainId !== input.brainId || receipt.storageDirectory !== input.storageDirectory || receipt.neuralEngineVerified !== false)
      throw new Error("Connected Mini actor returned a different private destination.");
    const selected = await verifySavedMiniConnectedReboundPair(input.storageDirectory, { brainId: input.brainId, originalDescriptor: input.originalDescriptor,
      currentRootSha256: receipt.currentRootSha256, originRootSha256: receipt.originRootSha256, architectureSha256: receipt.descriptor.sha256 },
      { ...options, ...(includeLearnedSelection ? { includeLearnedSelection: true } : {}),
        ...(input.sourcePause ? { reboundPauseCheckpointId: input.sourcePause.checkpointId } : {}) });
    await this.assertConnectedMiniSnapshotFences(input.storageDirectory, selected, options.signal);
    return selected;
  }

  private async moveFreshConnectedMiniAssets(sourceEngine: string, destinationEngine: string): Promise<void> {
    for (const role of ["artifacts", MCP_TASK_DIRECTORY]) {
      const source = join(sourceEngine, role);
      if (!await pathExists(source)) continue;
      await mkdir(destinationEngine, { recursive: true, mode: 0o700 });
      await rename(source, join(destinationEngine, role));
    }
  }

  private async rekeyConnectedMiniPointWorkspace(source: string, destination: string, scratch: string, sourceId: string, targetId: string,
    options: WholeBrainCatalogReadOptions, checkDisk: (bytes: number) => Promise<void>) {
    const workspace = await learningWorkspaceArchive(source, sourceId);
    if (!workspace) return undefined;
    if (workspace.nativeCoreSha256 || workspace.nativeBindingSha256)
      throw new Error("Connected Mini Recovery Point workspace selects an unsupported separate native generation.");
    const sourceIndex = workspace.files.get("inventory.sqlite3")!;
    const original = `blobs/${await this.hashConnectedMiniSnapshotFile(sourceIndex, options.signal)}.data`;
    const hooks = { signal: options.signal, checkDisk, admitMetadata: this.teacherMetadataAdmission(options.signal) };
    await mkdir(scratch, { mode: 0o700 });
    // The ordinary importer moves typed work to dormant new-owner records
    // and retains the source inventory + blobs as history. Serialize that
    // same standalone workspace for an ordinary future cold restore.
    await adoptLearningWorkspace(workspace, scratch, targetId, hooks);
    const rebound = await snapshotLearningWorkspace(scratch, destination, targetId, hooks);
    if (!rebound || !rebound.files.has(original) || [...workspace.files.keys()].some(name => name.startsWith("blobs/") && !rebound.files.has(name)))
      throw new Error("Connected Mini Recovery Point workspace lost exact archived source evidence during re-keying.");
    return rebound;
  }

  private async rekeyConnectedMiniRecoveryPoints(originalSnapshots: string, snapshots: string, seed: MiniConnectedIdentitySeed,
    originalBirth: string, originHost: { document: BrainDocument; staged: Awaited<ReturnType<typeof stageMiniConnectedHostRekey>> },
    owner: BrainDocument, repositoryRoot: string, copiedRootSha256: string, operation?: BrainStorageOperationHooks): Promise<void> {
    const sourceId = seed.current.document.id, targetId = owner.id, descriptor = owner.config.nativeArchitecture;
    if (!seed.recoveryPoints || descriptor?.formatVersion !== 9 || !owner.originChecksum)
      throw new Error("Connected Mini Recovery Points need their verified fresh saved graph and birth.");
    const options = this.catalogReadOptions(operation?.signal, false);
    await mkdir(snapshots, { mode: 0o700 });
    const metas = (await readdir(originalSnapshots, { withFileTypes: true })).filter(file => file.name.endsWith(".meta.json"))
      .sort((a, b) => a.name.localeCompare(b.name));
    if (!metas.length) throw new Error("Connected Mini private archive lost the declared Recovery Points.");
    for (const meta of metas) {
      options.signal?.throwIfAborted();
      if (!meta.isFile()) throw new Error("Connected Mini Recovery Point metadata is not an owned file.");
      const id = requireSafeId(meta.name.slice(0, -".meta.json".length), "snapshot id");
      const previous = await this.validateConnectedMiniSnapshot(sourceId, id, operation, undefined, originalSnapshots);
      const pause = previous.source.suspendedCheckpointId
        ? await this.connectedMiniPauseForRecovery(previous.nativeDirectory, previous.source, options, true) : undefined;
      if (previous.source.descriptor.sha256 !== seed.descriptor.sha256 || previous.summary.exportMissingPayloads?.length ||
          typeof previous.summary.label !== "string" || !Number.isFinite(Date.parse(previous.summary.createdAt))) {
        throw new Error("Connected Mini Recovery Point cannot re-key a foreign graph or incomplete saved point.");
      }
      const area = await mkdtemp(join(repositoryRoot, ".connected-mini-import-")), originalArea = await lstat(area, { bigint: true });
      let retained = false;
      const checkDisk = async (bytes: number) => {
        options.signal?.throwIfAborted();
        if (operation) await operation.checkDisk(area, bytes); else await ensureDiskReserve(area, bytes);
        options.signal?.throwIfAborted();
      };
      try {
        const currentDirectory = join(area, "current", sourceId), originDirectory = join(area, "origin", sourceId), storageDirectory = join(area, "rebound", targetId);
        await Promise.all(["current", "origin", "rebound"].map(scope => mkdir(join(area, scope), { mode: 0o700 })));
        const point = pause
          ? await stageSavedMiniConnectedPausedRecovery(previous.nativeDirectory, sourceId, currentDirectory, pause.selector, { ...options, checkDisk })
          : await stageSavedMiniConnectedCheckpoint(previous.nativeDirectory, sourceId, currentDirectory, { ...options, checkDisk });
        const birth = await stageSavedMiniConnectedCheckpoint(originalBirth, sourceId, originDirectory, { ...options, checkDisk });
        if (point.metadataSha256 !== previous.source.selectedRootSha256 || birth.metadataSha256 !== seed.origin.rootSha256 ||
            point.connectedMini.architectureSha256 !== seed.descriptor.sha256 || birth.connectedMini.architectureSha256 !== seed.descriptor.sha256)
          throw new Error("Connected Mini Recovery Point changed either source selection before native re-keying.");
        const originalBase = join(originalSnapshots, id), originals = seed.recoveryPoints.files;
        const host = { conversationLedgerPath: join(originalBase, "conversation", "ledger.sqlite3"), activityLedgerPath: BrainActivityLedger.databasePath(originalBase) };
        const selection: MiniConnectedIdentitySelection = { directory: previous.nativeDirectory, document: previous.document,
          rootSha256: point.metadataSha256, ledgers: host, ledgerSha256: [originals[`snapshots/${id}/conversation/ledger.sqlite3`]!.sha256,
            originals[`snapshots/${id}/activity/ledger.sqlite3`]!.sha256], assetReceipt: path => originals[`snapshots/${id}/mini-connected/${sourceId}/engine/${path}`] };
        const assets = await this.stageFreshConnectedMiniAssets(selection, join(previous.nativeDirectory, "engine"), join(area, "point-assets"), targetId, options, checkDisk);
        const selectedFiles = [...(await savedTreeFiles(join(currentDirectory, "engine"))).keys(), ...assets.sourceFiles.keys()].sort();
        if (canonicalJson([...(await savedTreeFiles(join(previous.nativeDirectory, "engine"))).keys()].sort()) !== canonicalJson(selectedFiles))
          throw new Error("Connected Mini Recovery Point includes unsupported continuation files.");
        const pointHost = await this.stageFreshConnectedMiniHost(selection, area, "current", targetId, options, checkDisk, true);
        await operation?.checkpoint({ phase: "materializing", label: `Re-keying saved Recovery Point ${previous.summary.label}`, targetBrainId: targetId });
        const rebound = await this.verifyFreshConnectedMiniStage({ repositoryRoot, currentDirectory, originDirectory, storageDirectory, brainId: targetId,
          sourceBrainId: sourceId, sourceCurrentRootSha256: point.metadataSha256, sourceOriginRootSha256: birth.metadataSha256,
          ...(pause ? { sourcePause: pause.selector } : {}),
          originalDescriptor: seed.descriptor, config: clone(previous.document.config), signal: options.signal, admit: options.admit }, options, () => { retained = true; });
        if (canonicalJson(rebound.descriptor) !== canonicalJson(descriptor) || Boolean(pause) !== Boolean(rebound.reboundPause))
          throw new Error("Connected Mini Recovery Point returned a different fresh born graph or paused selection.");

        const base = join(snapshots, id), nativeParent = join(base, "mini-connected"), nativeDirectory = join(nativeParent, targetId);
        await mkdir(nativeParent, { recursive: true, mode: 0o700 });
        // The separately rebound birth is only proof for the cold actor. A
        // point owns its selected current files; restore retains the single
        // exact birth already committed to the new installed identity.
        const selected = rebound.reboundPause
          ? await stageSavedMiniConnectedPausedRecovery(storageDirectory, targetId, nativeDirectory, rebound.reboundPause, { ...options, checkDisk })
          : await stageSavedMiniConnectedCheckpoint(storageDirectory, targetId, nativeDirectory, { ...options, checkDisk });
        if (selected.metadataSha256 !== rebound.currentRootSha256) throw new Error("Connected Mini Recovery Point lost its re-keyed Root.");
        await assets.requireStaged();
        await this.moveFreshConnectedMiniAssets(assets.engine, join(nativeDirectory, "engine"));
        for (const role of ["conversation", "activity"]) await rename(join(pointHost.directory, role), join(base, role));
        const workspace = await this.rekeyConnectedMiniPointWorkspace(join(originalBase, "learning-workspace"), join(base, "learning-workspace"),
          join(area, "workspace-host"), sourceId, targetId, options, checkDisk);
        const shaped = shapeMiniConnectedRekeyDocuments({ current: pointHost.document, origin: originHost.document, targetBrainId: targetId,
          descriptor, currentHost: pointHost.staged, originHost: originHost.staged, defaultToolPermissions: DEFAULT_TOOL_PERMISSIONS }).current;
        shaped.lineage = clone(owner.lineage);
        shaped.originChecksum = owner.originChecksum;
        const document = JSON.stringify(shaped, null, 2), { hashes, paths } = await this.connectedMiniSnapshotComponents(nativeDirectory, targetId, operation);
        for (const [name, path] of [...(workspace?.files ?? [])].sort(([a], [b]) => a.localeCompare(b))) {
          paths.push(`learning-workspace/${name}`); hashes.push(await this.hashConnectedMiniSnapshotFile(path, options.signal));
        }
        for (const path of [join(base, "conversation", "ledger.sqlite3"), BrainActivityLedger.databasePath(base)])
          hashes.push(await this.hashConnectedMiniSnapshotFile(path, options.signal));
        const storage = await snapshotStorageUsage(base, options.signal), documentBytes = Buffer.byteLength(document);
        let reboundMiniPause: SavedSnapshotSummary["reboundMiniPause"];
        if (pause) {
          const oldCurrent = await readSavedMiniConnectedSource(seed.current.directory, sourceId, { ...options, inspectSuspended: true });
          if (oldCurrent.selectedRootSha256 !== seed.current.rootSha256)
            throw new Error("Original Connected Mini advanced during Recovery Point re-keying.");
          if (await selectedMiniEffectFreeRecovery(seed.current.directory, oldCurrent,
            { turnId: pause.turnId, inputSha256: pause.inputSha256, checkpointId: pause.selector.checkpointId,
              pausedRootSha256: pause.selector.rootSha256, manifestSha256: pause.selector.manifestSha256,
              ...(pause.settledReadOnlyTools ? { settledReadOnlyTools: true as const } : {}) }, options)) {
            reboundMiniPause = { version: 1, owner: sourceId, copiedRootSha256,
              pausedRootSha256: pause.selector.rootSha256, manifestSha256: pause.selector.manifestSha256 };
          }
        }
        const summary: SavedSnapshotSummary = { id, brainId: targetId, label: previous.summary.label, createdAt: previous.summary.createdAt,
          checksum: sha256(document), engineChecksum: sha256(hashes.join(":")), checkpointComponentSha256: hashes,
          savedContinuation: { version: 1, componentPaths: paths }, connectedMini: { version: 1, metadataSha256: selected.metadataSha256, architectureSha256: descriptor.sha256 },
          ...(reboundMiniPause ? { reboundMiniPause } : {}),
          durableState: { conversationLedger: true, activityLedger: true, neuralConversationLedger: selected.connectedMini.applicationState !== undefined,
            artifactIndex: await pathExists(ArtifactIndexStore.databasePath(join(nativeDirectory, "engine", "artifacts"))) },
          metrics: recoveryPointMetrics(shaped, undefined, storage.logicalBytes + documentBytes), storage: { ...storage, files: storage.files + 2,
            logicalBytes: storage.logicalBytes + documentBytes, physicalBytesAdded: storage.physicalBytesAdded + documentBytes } };
        for (let pass = 0; pass < 4; pass++) {
          const metadataBytes = Buffer.byteLength(JSON.stringify(summary, null, 2)), total = storage.logicalBytes + documentBytes + metadataBytes;
          if (summary.storage!.logicalBytes === total) break;
          summary.storage!.logicalBytes = total; summary.storage!.physicalBytesAdded = storage.physicalBytesAdded + documentBytes + metadataBytes;
          summary.metrics.estimatedBytes = total;
        }
        const metadata = JSON.stringify(summary, null, 2);
        await checkDisk(documentBytes + Buffer.byteLength(metadata));
        await pointHost.requireCurrent(); await assets.requireCurrent();
        await writeFile(`${base}.json`, document, { flag: "wx", mode: 0o600 });
        await writeFile(`${base}.meta.json`, metadata, { flag: "wx", mode: 0o600 });
        await this.validateConnectedMiniSnapshot(targetId, id, operation, undefined, snapshots);
      } finally {
        const observed = !retained && await lstat(area, { bigint: true }).catch(() => undefined);
        if (observed && observed.isDirectory() && observed.dev === originalArea.dev && observed.ino === originalArea.ino && await realpath(area) === area)
          await removeTreeWithRetry(area);
      }
    }
  }

  private async installFreshConnectedMini(seed: MiniConnectedIdentitySeed, kind: "import" | "duplicate" | "fork", operation?: BrainStorageOperationHooks,
    name?: string): Promise<BrainDocument> {
    const sourceId = seed.current.document.id;
    if (!this.miniConnectedIdentityStager) throw new Error(MINI_RUNTIME_UNAVAILABLE);
    if ((kind === "fork") !== Boolean(seed.forkPolicy) || seed.forkPolicy && !seed.live || seed.controllingParent && kind !== "fork")
      throw new Error("Connected Mini Fork needs its original installed local parent policy.");
    if (seed.agentFork && (kind !== "fork" || !seed.live || seed.controllingParent || !operation))
      throw new Error("Connected Mini committed agent fork cannot substitute an ordinary copy, import or another agent source.");
    for (const { document } of [seed.current, seed.origin]) {
      if (document.id !== sourceId || document.messages.length || document.traces.length || document.trainingSources.length || document.journal?.length)
        throw new Error("Connected Mini fresh identity needs its exact compact original host documents and ledgers.");
    }
    const repositoryRoot = await realpath(this.root), area = await mkdtemp(join(repositoryRoot, ".connected-mini-import-"));
    const instance = await lstat(area, { bigint: true }), options = this.catalogReadOptions(operation?.signal, false);
    const checkDisk = async (bytes: number) => {
      options.signal?.throwIfAborted();
      if (operation) await operation.checkDisk(area, bytes); else await ensureDiskReserve(area, bytes);
      options.signal?.throwIfAborted();
    };
    let targetId = "", custody: BrainCloneHandle | undefined, retainedStage = false;
    try {
      const controller = seed.controllingParent;
      const priorBase = controller && await readMiniConnectedForkBaseline(seed.current.directory, controller.id, sourceId, options)
        .catch((error: NodeJS.ErrnoException) => { if (error.code !== "ENOENT") throw error; });
      const keepForkBaseline = kind === "fork" && (!controller || Boolean(priorBase?.learned));
      const currentDirectory = join(area, "current", sourceId), originDirectory = join(area, "origin", sourceId);
      const originalEngine = { current: join(seed.current.directory, "engine"), origin: join(seed.origin.directory,
        ...(seed.live ? [MINI_CONNECTED_BIRTH_HOST_DIRECTORY, "engine"] : ["engine"])) };
      const originalSnapshots = seed.recoveryPoints && join(area, "original-snapshots");
      if (originalSnapshots && !await this.copyConnectedMiniRecoveryPoints(seed.recoveryPoints!.directory, originalSnapshots, sourceId,
        seed.descriptor.sha256, operation, seed.recoveryPoints!.files)) throw new Error("Connected Mini private archive lost its declared Recovery Points.");
      await Promise.all(["current", "origin", "rebound"].map(scope => mkdir(join(area, scope), { mode: 0o700 })));
      let parentLearned: SavedMiniConnectedLearnedSelection | undefined;
      for (const [scope, source, target] of [["current", seed.current, currentDirectory], ["origin", seed.origin, originDirectory]] as const) {
        const stageSelection = seed.live && scope === "origin" ? stageSavedMiniConnectedBirthCheckpoint : stageSavedMiniConnectedCheckpoint;
        const stageOptions = { ...options, checkDisk,
          ...(keepForkBaseline && scope === "current" ? { includeLearnedSelection: true as const } : {}) };
        const checkpoint = scope === "current" && seed.agentFork
          ? await stageSavedMiniConnectedAgentForkCheckpoint(source.directory, sourceId, target, seed.agentFork, stageOptions)
          : await stageSelection(source.directory, sourceId, target, stageOptions);
        if (checkpoint.metadataSha256 !== source.rootSha256 || checkpoint.connectedMini.architectureSha256 !== seed.descriptor.sha256)
          throw new Error("Connected Mini changed its original Root or graph during fresh identity staging.");
        if (scope === "current") parentLearned = checkpoint.learnedSelection;
        await this.assertConnectedMiniSnapshotFences(target, { brainId: sourceId, descriptor: seed.descriptor }, operation?.signal);
      }
      const workspace = seed.live ? await snapshotLearningWorkspace(seed.current.directory, join(area, "learning-workspace"), sourceId,
        { signal: options.signal, checkDisk, readOnlyFileHandoffs: true, admitMetadata: this.teacherMetadataAdmission(options.signal),
          withPrivateVoiceSource: use => withMiniMergeSqliteReadImage(join(seed.current.directory, "voice", "workspace.sqlite3"),
            area, options.signal, checkDisk, options.admit, path => use(dirname(dirname(path))), true) }) : seed.workspace;
      for (;;) {
        options.signal?.throwIfAborted(); targetId = randomUUID();
        try { custody = await (kind === "import" ? this.cloneCustody.beginImport(sourceId, targetId) : this.cloneCustody.begin(sourceId, targetId, kind)); break; }
        catch (error) { if (!(error instanceof BrainCloneTargetExistsError)) throw error; }
      }
      const currentAssets = await this.stageFreshConnectedMiniAssets(seed.current, originalEngine.current, join(area, "current-assets"), targetId, options, checkDisk);
      const originAssets = await this.stageFreshConnectedMiniAssets(seed.origin, originalEngine.origin, join(area, "origin-assets"), targetId, options, checkDisk);
      if (!seed.live) {
        for (const [scope, assets, native] of [["current", currentAssets, currentDirectory], ["origin", originAssets, originDirectory]] as const) {
          const selected = [...(await savedTreeFiles(join(native, "engine"))).keys(), ...assets.sourceFiles.keys()].sort();
          if (canonicalJson([...(await savedTreeFiles(originalEngine[scope])).keys()].sort()) !== canonicalJson(selected))
            throw new Error("Connected Mini archive contains bytes outside the exact native rebind and checked host asset closure.");
        }
      }
      const currentHost = await this.stageFreshConnectedMiniHost(seed.current, area, "current", targetId, options, checkDisk);
      const originHost = await this.stageFreshConnectedMiniHost(seed.origin, area, "origin", targetId, options, checkDisk);
      const storageDirectory = join(area, "rebound", targetId), destination = this.brainDirectory(targetId);
      await operation?.checkpoint({ phase: "materializing", label: "Rebinding both verified Connected Mini selections", targetBrainId: targetId });
      await custody.validate(); options.signal?.throwIfAborted();
      if (seed.controllingParent || seed.agentFork) await seed.requireCurrent();
      seed.forkPolicy?.requireCurrent();
      const selected = await this.verifyFreshConnectedMiniStage({ repositoryRoot, currentDirectory, originDirectory, storageDirectory, brainId: targetId,
        sourceBrainId: sourceId, sourceCurrentRootSha256: seed.current.rootSha256, sourceOriginRootSha256: seed.origin.rootSha256,
        originalDescriptor: seed.descriptor, config: clone(seed.current.document.config), signal: options.signal, admit: options.admit }, options,
      () => { retainedStage = true; }, keepForkBaseline);
      // Direct Fork's baseline is the real live selection, not its retained birth.
      // Start keeps its earlier controller baseline while rekeying the current child.
      const forkBase = keepForkBaseline ? await Promise.all([
        readSavedMiniConnectedRootStamp(currentDirectory, seed.descriptor, seed.current.rootSha256, options),
        readSavedMiniConnectedRootStamp(storageDirectory, selected.descriptor, selected.currentRootSha256, options)
      ]) : undefined;
      const documents = shapeMiniConnectedRekeyDocuments({ current: currentHost.document, origin: originHost.document,
        targetBrainId: targetId, descriptor: selected.descriptor, currentHost: currentHost.staged, originHost: originHost.staged,
        defaultToolPermissions: DEFAULT_TOOL_PERMISSIONS, controllingParent: seed.controllingParent });
      if (kind !== "import") documents.current.config.name = documents.current.name =
        (name?.trim() || `${documents.current.name}${kind === "fork" ? " fork" : " copy"}`).slice(0, 120);
      const copiedAt = new Date().toISOString();
      if (kind === "fork") documents.current.createdAt = documents.current.updatedAt = copiedAt;
      // The old effective history was verified before this one deliberate
      // local lineage record; keep the installed birth book unchanged.
      const activity = await BrainActivityLedger.open(currentHost.directory, targetId);
      try {
        activity.appendJournals([{ id: randomUUID(), createdAt: copiedAt, kind: kind === "import" ? "system" : "fork",
          summary: kind === "fork" ? `Forked from ${seed.current.document.name}.`
            : kind === "duplicate" ? `Duplicated from ${seed.current.document.name}.` : "Imported from a Connected Mini archive.",
          detail: JSON.stringify({ sourceBrainId: sourceId, operation: kind }) }]);
        documents.current.activity = activity.integrity();
      } finally { activity.close(); }
      documents.current.originChecksum = documents.origin.originChecksum = originChecksumFor(documents.origin);
      const rekeyedSnapshots = originalSnapshots && join(area, "fresh-snapshots");
      if (originalSnapshots && rekeyedSnapshots) await this.rekeyConnectedMiniRecoveryPoints(originalSnapshots, rekeyedSnapshots, seed,
        originDirectory, originHost, documents.current, repositoryRoot, selected.currentRootSha256, operation);
      const currentJson = JSON.stringify(documents.current, null, 2), originJson = JSON.stringify(documents.origin, null, 2);
      await checkDisk(Buffer.byteLength(currentJson) + Buffer.byteLength(originJson));
      await currentAssets.requireStaged(); await originAssets.requireStaged();
      await custody.validate();
      await rename(join(storageDirectory, "engine"), join(destination, "engine"));
      for (const role of ["conversation", "activity"]) await rename(join(currentHost.directory, role), join(destination, role));
      await rename(originHost.directory, join(destination, MINI_CONNECTED_BIRTH_HOST_DIRECTORY));
      await this.moveFreshConnectedMiniAssets(currentAssets.engine, join(destination, "engine"));
      await this.moveFreshConnectedMiniAssets(originAssets.engine, join(destination, MINI_CONNECTED_BIRTH_HOST_DIRECTORY, "engine"));
      if (rekeyedSnapshots) await rename(rekeyedSnapshots, join(destination, "snapshots"));
      await atomicWrite(join(destination, "origin.json"), originJson);
      await readMiniConnectedBirthHost(destination, documents.origin, { ...options, checkDisk });
      if (workspace) await adoptLearningWorkspace(workspace, destination, targetId, { signal: options.signal, checkDisk,
        admitMetadata: this.teacherMetadataAdmission(options.signal) });
      await seed.requireCurrent(); await currentHost.requireCurrent(); await originHost.requireCurrent();
      await currentAssets.requireCurrent(); await originAssets.requireCurrent();
      await custody.validate(); options.signal?.throwIfAborted();
      if (forkBase) {
        if (!parentLearned || !selected.learnedSelection) throw new Error("Connected Mini Fork lost its exact learned baseline.");
        await writeMiniConnectedForkBaseline(destination, forkBase[0], forkBase[1], checkDisk, [parentLearned, selected.learnedSelection], priorBase || undefined);
      }
      // Fork installs only the captured parent policy, at a fresh child
      // revision. Portable/birth JSON remains off and cannot issue permission.
      await this.toolPermissionStore.replaceIdentity(targetId, seed.forkPolicy?.records ?? documents.current.toolPermissions!);
      await custody.expectPublication(sha256(currentJson));
      if (seed.forkPolicy) {
        const document = this.documentPath(targetId), unpublished = `${document}.${randomUUID()}.fork-next`, policy = seed.forkPolicy;
        try {
          await atomicWrite(unpublished, currentJson);
          await seed.requireCurrent(); await currentHost.requireCurrent(); await originHost.requireCurrent();
          await custody.validate(); options.signal?.throwIfAborted();
          if (operation?.beforeForkPublication) {
            await operation.beforeForkPublication();
            options.signal?.throwIfAborted();
          }
          policy.requireCurrent(() => { renameSync(unpublished, document); });
        } finally { await rm(unpublished, { force: true }); }
      } else await atomicWrite(this.documentPath(targetId), currentJson);
      await custody.complete();
      const result = await this.get(targetId);
      await this.observeCommittedBrain(result);
      return result;
    } catch (error) {
      if (custody) {
        try {
          await custody.writerUnwound();
          if ((await custody.abort()).state === "published") {
            const result = await this.get(targetId); await this.observeCommittedBrain(result); return result;
          }
        } catch (cleanupError) { if (error instanceof Error) Object.assign(error, { recoverable: true, cleanupError }); }
      }
      throw error;
    } finally {
      const observed = !retainedStage && await lstat(area, { bigint: true }).catch(() => undefined);
      if (observed && observed.isDirectory() && observed.dev === instance.dev && observed.ino === instance.ino && await realpath(area) === area)
        await removeTreeWithRetry(area);
    }
  }

  private async preserveConnectedMiniBirthForRecovery(live: string, staged: string, id: string,
    architectureSha256: string, operation?: BrainStorageOperationHooks): Promise<void> {
    const originalEngine = join(await realpath(live), "engine"), stagedEngine = join(await realpath(staged), "engine");
    const marker = "mini-connected-origin.json";
    if (!await pathExists(join(originalEngine, marker))) return; // Old connected checkpoints have no retained birth.
    const options = this.catalogReadOptions(operation?.signal), birth = await readSavedMiniConnectedBirthCheckpoint(live, id, options);
    if (birth.connectedMini.architectureSha256 !== architectureSha256) throw new Error("Connected Mini recovery cannot change its born graph.");
    // The retained region tree is shared by the current and first Root. Copy
    // only additional immutable link, application and grouped birth overlays.
    const receipt = (value: unknown): { path: string; sha256: string } => {
      if (!isRecord(value) || typeof value.path !== "string" || typeof value.sha256 !== "string") throw new Error("Malformed Connected Mini birth selection.");
      assertAllowedBundlePath(value.path);
      return { path: value.path, sha256: value.sha256 };
    };
    const overlays = (birth.connectedMini.selectedRegions ?? []).flatMap(region => {
      if (!isRecord(region)) throw new Error("Malformed Connected Mini birth regional selection.");
      return [receipt(region.core), receipt(region.activity)];
    });
    const files = [receipt(birth.connectedMini.selectedLinkBank), ...Object.values(birth.connectedMini.applicationState ?? {}).map(receipt), ...overlays,
      { path: marker, sha256: birth.metadataSha256 }];
    for (const file of files) {
      operation?.signal.throwIfAborted();
      const source = join(originalEngine, ...file.path.split("/")), destination = join(stagedEngine, ...file.path.split("/"));
      if (!await pathExists(destination)) {
        const info = await lstat(source);
        if (!info.isFile() || info.isSymbolicLink()) throw new Error("Connected Mini birth payload is not an owned file.");
        if (operation) await operation.checkDisk(this.root, info.size); else await ensureDiskReserve(this.root, info.size);
        await mkdir(dirname(destination), { recursive: true });
        await copyFile(source, destination, fsConstants.COPYFILE_EXCL);
      }
      if (await this.hashConnectedMiniSnapshotFile(destination, operation?.signal) !== file.sha256)
        throw new Error("Connected Mini recovery cannot replace its exact birth payload.");
    }
    const retained = await readSavedMiniConnectedBirthCheckpoint(staged, id, options);
    if (retained.metadataSha256 !== birth.metadataSha256 ||
        (await readSavedMiniConnectedBirthCheckpoint(live, id, options)).metadataSha256 !== birth.metadataSha256) {
      throw new Error("Connected Mini recovery lost its exact original selection.");
    }
  }

  /** Hash the actual materialized members, not paths declared by snapshot JSON. */
  private async connectedMiniSnapshotComponents(nativeDirectory: string, id: string, operation?: BrainStorageOperationHooks):
  Promise<{ hashes: string[]; paths: string[] }> {
    const files = await savedTreeFiles(await realpath(nativeDirectory)), metadata = files.get("engine/brain.json");
    if (!metadata || [...files.keys()].some(path => !path.startsWith("engine/")))
      throw new Error("Connected Mini Recovery Point has an invalid native file scope.");
    const prefix = `mini-connected/${id}/`, paths: string[] = [], hashes = [await this.hashConnectedMiniSnapshotFile(metadata, operation?.signal)];
    for (const relative of [...files.keys()].filter(path => path !== "engine/brain.json").sort()) {
      operation?.signal.throwIfAborted();
      paths.push(prefix + relative); hashes.push(await this.hashConnectedMiniSnapshotFile(files.get(relative)!, operation?.signal));
    }
    return { hashes, paths };
  }

  private async connectedMiniPauseForRecovery(directory: string, source: SavedMiniConnectedSource, options: WholeBrainCatalogReadOptions,
    portable = false) {
    const selected = await readSavedMiniConnectedExecutionManifest(directory, source.descriptor, source.selectedRootSha256, options);
    const { frontier } = selected.manifest;
    if (selected.checkpointId !== source.suspendedCheckpointId || !isRecord(frontier) ||
        typeof frontier.inputSha256 !== "string")
      throw new Error("Connected Mini Recovery Point lost its original selected pause.");
    const mode = portable ? requirePortableMiniConnectedPause(selected.manifest) :
      classifyLocalMiniConnectedPause(selected.manifest, source.brainId, selected.turnId);
    if (mode === "settled-readonly" && selectedMiniVisualRequiresExplicitResume(selected.manifest))
      throw new Error("A paused Connected Mini Recovery Point cannot combine settled tool history with live sensory capture.");
    return { selector: { rootSha256: selected.rootSha256, checkpointId: selected.checkpointId, manifestSha256: selected.manifestSha256 },
      turnId: selected.turnId, inputSha256: frontier.inputSha256, settledReadOnlyTools: mode === "settled-readonly" };
  }

  /** Same-owner validator for the producer's unpublished files and a later
   * restore. Never apply this layout to the legacy archive/restore parser. */
  private async validateConnectedMiniSnapshot(id: string, snapshotId: string, operation?: BrainStorageOperationHooks,
    staged?: { summary: SavedSnapshotSummary; document: string }, snapshots = join(this.brainDirectory(id), "snapshots")): Promise<{
      summary: SavedSnapshotSummary; document: BrainDocument; nativeDirectory: string; source: SavedMiniConnectedSource;
    }> {
    requireSafeId(snapshotId, "snapshot id");
    const base = join(snapshots, snapshotId), options = this.catalogReadOptions(operation?.signal);
    const canonicalBase = join(await realpath(snapshots), snapshotId);
    if (!(await lstat(snapshots)).isDirectory() || await realpath(base) !== canonicalBase ||
        !(await lstat(base)).isDirectory() || await pathExists(join(base, "engine")))
      throw new Error("Connected Mini Recovery Point has a linked or legacy snapshot owner.");
    const { summary, document: rawDocument } = staged ?? {
      summary: (await readWholeBrainCatalogMetadata(`${base}.meta.json`, options)).value as SavedSnapshotSummary,
      document: new TextDecoder("utf-8", { fatal: true }).decode((await readWholeBrainCatalogMetadata(`${base}.json`, options)).raw)
    };
    if (!isRecord(summary) || summary.brainId !== id || summary.id !== snapshotId || summary.checksum !== sha256(rawDocument) ||
        !isRecord(summary.connectedMini) || summary.connectedMini.version !== 1 || Object.keys(summary.connectedMini).length !== 3 ||
        !/^[a-f0-9]{64}$/.test(summary.connectedMini.metadataSha256) || !/^[a-f0-9]{64}$/.test(summary.connectedMini.architectureSha256) ||
        !summary.durableState || summary.durableState.conversationLedger !== true || summary.durableState.activityLedger !== true ||
        typeof summary.durableState.neuralConversationLedger !== "boolean" || typeof summary.durableState.artifactIndex !== "boolean" ||
        summary.savedContinuation?.version !== 1 || !Array.isArray(summary.savedContinuation.componentPaths) ||
        !Array.isArray(summary.checkpointComponentSha256)) throw new Error("Connected Mini Recovery Point metadata does not match its exact saved owner.");
    const nativeDirectory = join(canonicalBase, "mini-connected", id), engine = join(nativeDirectory, "engine");
    if (await realpath(nativeDirectory) !== nativeDirectory) throw new Error("Connected Mini Recovery Point escaped its actual owned native directory.");
    const source = await readSavedMiniConnectedSource(nativeDirectory, id, { ...options, inspectSuspended: true });
    if (source.selectedRootSha256 !== summary.connectedMini.metadataSha256 || source.descriptor.sha256 !== summary.connectedMini.architectureSha256)
      throw new Error("Connected Mini Recovery Point selected another native Root or architecture.");
    if (summary.reboundMiniPause !== undefined) {
      const proof = summary.reboundMiniPause;
      if (!isRecord(proof) || Object.keys(proof).sort().join(",") !== "copiedRootSha256,manifestSha256,owner,pausedRootSha256,version" ||
          proof.version !== 1 || !source.suspendedCheckpointId || proof.owner === id ||
          requireSafeId(proof.owner, "old pause owner") !== proof.owner ||
          ![proof.copiedRootSha256, proof.manifestSha256, proof.pausedRootSha256].every(hash => typeof hash === "string" && /^[a-f0-9]{64}$/.test(hash)))
        throw new Error("Connected Mini Recovery Point has an invalid original closed-pause receipt.");
    }
    const raw = JSON.parse(rawDocument) as unknown;
    if (!isRecord(raw) || raw.id !== id || !connectedMiniConfig(raw.config))
      throw new Error("Connected Mini Recovery Point has another outer document owner.");
    const document = normalizeBrain(raw, source);
    const { value: metadata, raw: rootBytes } = await readWholeBrainCatalogMetadata(join(engine, "brain.json"), options);
    if (sha256(rootBytes) !== source.selectedRootSha256 || !isRecord(metadata) ||
        Boolean(metadata.applicationState) !== summary.durableState.neuralConversationLedger)
      throw new Error("Connected Mini Recovery Point changed its selected controller state.");
    await this.assertConnectedMiniSnapshotFences(nativeDirectory, source, operation?.signal);
    await mcpTaskCustodyFiles(engine, this.mcpTaskOptions(operation));
    const artifact = ArtifactIndexStore.databasePath(join(engine, "artifacts"));
    if (await pathExists(artifact) !== summary.durableState.artifactIndex)
      throw new Error("Connected Mini Recovery Point artifact index differs from its committed state.");
    if (summary.durableState.artifactIndex) await this.verifyConnectedMiniStandaloneLedger(artifact, id);
    const { hashes, paths } = await this.connectedMiniSnapshotComponents(nativeDirectory, id, operation);
    const workspace = await learningWorkspaceArchive(join(canonicalBase, "learning-workspace"), id);
    for (const [name, path] of [...(workspace?.files ?? [])].sort(([a], [b]) => a.localeCompare(b))) {
      paths.push(`learning-workspace/${name}`); hashes.push(await this.hashConnectedMiniSnapshotFile(path, operation?.signal));
    }
    for (const ledger of [join(canonicalBase, "conversation", "ledger.sqlite3"), BrainActivityLedger.databasePath(canonicalBase)]) {
      operation?.signal.throwIfAborted(); await this.verifyConnectedMiniStandaloneLedger(ledger, id); hashes.push(await this.hashConnectedMiniSnapshotFile(ledger, operation?.signal));
    }
    if (hashes[0] !== source.selectedRootSha256 || canonicalJson(paths) !== canonicalJson(summary.savedContinuation.componentPaths) ||
        canonicalJson(hashes) !== canonicalJson(summary.checkpointComponentSha256) || sha256(hashes.join(":")) !== summary.engineChecksum)
      throw new Error("Connected Mini Recovery Point component checksums differ from its committed files.");
    operation?.signal.throwIfAborted();
    return { summary, document, nativeDirectory, source };
  }

  /** Private archives move the original closed Recovery Point, not a second
   * snapshot of the live model. Validate both physical ends before use. */
  private async copyConnectedMiniRecoveryPoints(source: string, target: string, id: string, architectureSha256: string,
    operation?: BrainStorageOperationHooks, fileTable?: Readonly<Record<string, { sha256: string; bytes: number }>>): Promise<boolean> {
    const info = await lstat(source).catch((error: NodeJS.ErrnoException) => { if (error.code !== "ENOENT") throw error; });
    if (!info) return false;
    if (!info.isDirectory()) throw new Error("Connected Mini Recovery Points need an owned snapshot directory.");
    const canonical = await realpath(source), entries = await readdir(canonical, { withFileTypes: true });
    const records = entries.filter(entry => entry.name.endsWith(".meta.json"));
    if (!records.length) return false;
    const staged = join(await realpath(dirname(target)), basename(target));
    let created: BigIntStats | undefined;
    const requireStage = async () => {
      const current = await lstat(target, { bigint: true });
      if (!created || !current.isDirectory() || current.dev !== created.dev || current.ino !== created.ino || await realpath(target) !== staged)
        throw new Error("Connected Mini Recovery Point staging lost its owned directory.");
    };
    const copy = async (relative: string, path: string) => {
      operation?.signal.throwIfAborted();
      const selected = await lstat(path), destination = join(staged, ...relative.split("/"));
      if (!selected.isFile() || selected.isSymbolicLink()) throw new Error("Connected Mini Recovery Point member must be an owned regular file.");
      if (operation) await operation.checkDisk(this.root, selected.size); else await ensureDiskReserve(this.root, selected.size);
      await requireStage();
      await mkdir(dirname(destination), { recursive: true });
      if (await realpath(dirname(destination)) !== dirname(destination)) throw new Error("Connected Mini Recovery Point staging has a linked member path.");
      await copyFile(path, destination, fsConstants.COPYFILE_EXCL);
      if (fileTable) {
        const expected = fileTable[`snapshots/${relative}`];
        if (!expected || expected.bytes !== selected.size || await this.hashConnectedMiniSnapshotFile(destination, operation?.signal) !== expected.sha256)
          throw new Error("Connected Mini archived Recovery Point bytes differ from the file table.");
      }
    };
    for (const entry of records.sort((left, right) => left.name.localeCompare(right.name))) {
      if (!entry.isFile()) throw new Error("Connected Mini Recovery Point metadata is not a regular file.");
      const snapshotId = requireSafeId(entry.name.slice(0, -".meta.json".length), "snapshot id");
      const before = await this.validateConnectedMiniSnapshot(id, snapshotId, operation, undefined, canonical);
      if (before.source.descriptor.sha256 !== architectureSha256) throw new Error("Connected Mini archive Recovery Point belongs to a different born graph.");
      if (before.source.suspendedCheckpointId) {
        // Never drop a selected point to make a private archive appear complete.
        await this.connectedMiniPauseForRecovery(before.nativeDirectory, before.source, this.catalogReadOptions(operation?.signal), true);
      }
      if (!created) {
        await mkdir(target, { mode: 0o700 });
        created = await lstat(target, { bigint: true });
      }
      await copy(`${snapshotId}.json`, join(canonical, `${snapshotId}.json`));
      for (const [relative, path] of await savedTreeFiles(join(canonical, snapshotId))) await copy(`${snapshotId}/${relative}`, path);
      await copy(`${snapshotId}.meta.json`, join(canonical, entry.name));
      const after = await this.validateConnectedMiniSnapshot(id, snapshotId, operation, undefined, staged);
      if (canonicalJson(after.summary) !== canonicalJson(before.summary) ||
          after.source.descriptor.sha256 !== before.source.descriptor.sha256 || after.source.selectedRootSha256 !== before.source.selectedRootSha256) {
        throw new Error("Connected Mini Recovery Point changed during archive staging.");
      }
    }
    if (!created) return false;
    await requireStage();
    return true;
  }

  /** Acknowledge only the actual installed parent, never an install intention. */
  async recordNativeEvolutionInstallation(selection: VerifiedNativeEvolutionSelection, snapshotId: string,
    operationId: string, operation?: BrainStorageOperationHooks, writer?: NativeEvolutionInstallationWriter): Promise<Record<string, unknown>> {
    const custody = nativeEvolutionSelectionCustody(selection);
    const acknowledge = async (): Promise<Record<string, unknown>> => {
      if (writer && (this.nativeEvolutionWriters.get(writer)?.selection !== selection ||
          this.nativeEvolutionWriters.get(writer)?.snapshotId !== snapshotId || writer.operationId !== operationId)) throw new Error("Native install acknowledgement belongs to another held selection.");
      if (resolve(this.brainDirectory(selection.brainId)) !== custody.brainDirectory) throw new Error("Native installation belongs to another repository owner.");
      const census = await readUltraPersistedForestCensus(join(custody.brainDirectory, "engine"), selection.brainId,
        undefined, this.catalogReadOptions(operation?.signal));
      const source = ultraPersistedCensusSource(census);
      const path = join(custody.brainDirectory, "engine", "candidates", selection.candidateId, "candidate.json");
      const current = await readWholeBrainCatalogMetadata(path, this.catalogReadOptions(operation?.signal));
      if (canonicalJson(current.value) !== canonicalJson(custody.record)) throw new Error("Native candidate history changed before its installation acknowledgement.");
      const installed = nativeEvolutionInstalledRecord(selection, { metadata: source.metadata,
        metadataSha256: source.metadataSha256, parameterChecksum: String(source.hostBinding.parameterChecksum) }, snapshotId, operationId);
      await atomicWrite(path, canonicalJson(installed.record));
      return installed.result;
    };
    return writer ? this.runNativeEvolutionWriter(writer, selection.brainId, acknowledge)
      : withBrainWrite(this, selection.brainId, acknowledge, operation?.signal);
  }

  private async snapshotUnlocked(
    id: string,
    label?: string,
    operation?: BrainStorageOperationHooks,
    nativeSelection?: VerifiedNativeEvolutionSelection
  ): Promise<BrainSnapshotSummary> {
    const brain = await this.get(id);
    const connectedSource = this.connectedMiniChatSource(brain);
    if (connectedSource && nativeSelection) throw new Error(MINI_RUNTIME_UNAVAILABLE);
    const snapshotId = randomUUID();
    const createdAt = new Date().toISOString();
    const document = JSON.stringify(brain, null, 2);
    const brainDirectory = this.brainDirectory(id);
    const selection = nativeSelection ? nativeEvolutionSelectionCustody(nativeSelection) : undefined;
    if (nativeSelection && (nativeSelection.brainId !== id || selection!.brainDirectory !== resolve(brainDirectory))) throw new Error("Native snapshot selection belongs to another repository owner.");
    if (nativeSelection) await assertNativeEvolutionSelectionCurrent(nativeSelection, this.catalogReadOptions(operation?.signal));
    const engineSource = selection?.sourceEngine ?? join(brainDirectory, "engine");
    const base = join(brainDirectory, "snapshots", snapshotId);
    const engineSnapshot = join(base, "engine");
    let engineChecksum: string | undefined;
    const checkpointHashes: string[] = [];
    let neuralConversationIncluded = false;
    let artifactIndexIncluded = false;
    let savedContinuation: SavedSnapshotSummary["savedContinuation"];
    let connectedMini: SavedSnapshotSummary["connectedMini"];
    try {
      await operation?.checkpoint({
        phase: "planning",
        label: "Validating the committed neural checkpoint"
      });
      const persisted = connectedSource ? undefined : await readPersistedSubstrateOverview(engineSource, brain.id);
      if (connectedSource) {
        const directory = join(base, "mini-connected"), nativeDirectory = join(directory, id), targetEngine = join(nativeDirectory, "engine");
        await this.assertConnectedMiniSnapshotFences(brainDirectory, connectedSource, operation?.signal);
        await mkdir(directory, { recursive: true });
        await operation?.checkpoint({ phase: "materializing", label: "Copying the exact connected Mini checkpoint" });
        const options = {
          ...this.catalogReadOptions(operation?.signal), checkDisk: async bytes => {
            if (operation) await operation.checkDisk(this.root, bytes); else await ensureDiskReserve(this.root, bytes);
          }
        } satisfies Parameters<typeof stageSavedMiniConnectedCheckpoint>[3];
        const pause = connectedSource.suspendedCheckpointId ? await this.connectedMiniPauseForRecovery(brainDirectory, connectedSource, options) : undefined;
        const proof = pause ? await stageSavedMiniConnectedPausedRecovery(brainDirectory, id, nativeDirectory, pause.selector, options) :
          await stageSavedMiniConnectedCheckpoint(brainDirectory, id, nativeDirectory, options);
        if (proof.metadataSha256 !== connectedSource.selectedRootSha256 || proof.connectedMini.architectureSha256 !== connectedSource.descriptor.sha256)
          throw new Error("Connected Mini changed its selected source before Recovery Point materialization.");
        connectedMini = { version: 1, metadataSha256: proof.metadataSha256, architectureSha256: proof.connectedMini.architectureSha256 };
        neuralConversationIncluded = proof.connectedMini.applicationState !== undefined;
        artifactIndexIncluded = (await this.copyArtifactSnapshot(engineSource, targetEngine, id, operation)) !== undefined;
        await this.copyMcpTaskSnapshot(engineSource, targetEngine, operation);
        const components = await this.connectedMiniSnapshotComponents(nativeDirectory, id, operation);
        checkpointHashes.push(...components.hashes);
        savedContinuation = { version: 1, componentPaths: components.paths };
      } else if (await pathExists(join(engineSource, "brain.json"))) {
        await mkdir(engineSnapshot, { recursive: true });
        const { raw: metadata, value: metadataValue } = await readWholeBrainCatalogMetadata(join(engineSource, "brain.json"),
          this.catalogReadOptions(operation?.signal));
        const hasNeuralConversation = await pathExists(join(engineSource, "conversation.sqlite3"));
        assertImportedNeuralConversationHead(metadataValue, "Recovery-point source", hasNeuralConversation);
        if (!hasNeuralConversation && isRecord(metadataValue) &&
          Array.isArray(metadataValue.pending_chat_slow_learning) && metadataValue.pending_chat_slow_learning.length) {
          throw new Error("Recovery-point pending chat replay is missing its neural conversation ledger.");
        }
        const hashes: string[] = [sha256(metadata)];
        const native = isUltraSavedState(metadataValue);
        for (const name of native ? [] : ["core.safetensors", "plasticity.safetensors"]) {
          operation?.signal.throwIfAborted();
          const sourcePath = join(engineSource, name);
          if (!(await pathExists(sourcePath))) continue;
          await operation?.checkpoint({
            phase: "materializing",
            label: `Linking ${name} into the recovery point`
          });
          const hash = await this.storeFileAsBlob(sourcePath, operation);
          await this.linkBlobTo(hash, join(engineSnapshot, name), operation);
          hashes.push(hash);
        }
        const packed = native ? undefined : await this.copyPackedTernaryDirectory(
          join(engineSource, "packed-ternary"),
          join(engineSnapshot, "packed-ternary"),
          operation
        );
        if (packed) hashes.push(packed.manifestSha256);
        const substrateHash = native ? undefined : await this.copySubstrateSnapshot(
          engineSource,
          engineSnapshot,
          metadataValue,
          operation
        );
        if (substrateHash) hashes.push(substrateHash);
        const mutableStateHash = native ? undefined : await this.copyMutableStateSnapshot(
          engineSource,
          engineSnapshot,
          metadataValue,
          operation
        );
        if (mutableStateHash) hashes.push(mutableStateHash);
        const artifactHash = await this.copyArtifactSnapshot(
          selection?.currentEngine ?? engineSource,
          engineSnapshot,
          brain.id,
          operation
        );
        if (artifactHash) {
          hashes.push(artifactHash);
          artifactIndexIncluded = true;
        }
        const neuralConversation = join(engineSource, "conversation.sqlite3");
        if (await pathExists(neuralConversation)) {
          operation?.signal.throwIfAborted();
          const info = await lstat(neuralConversation);
          if (!info.isFile() || info.isSymbolicLink()) {
            throw new Error("Neural conversation ledger is not a safe regular file.");
          }
          await operation?.checkDisk(this.root, info.size);
          await operation?.checkpoint({
            phase: "materializing",
            label: "Copying the exact neural conversation ledger"
          });
          const destination = join(engineSnapshot, "conversation.sqlite3");
          await snapshotSavedSqlite(neuralConversation, destination, operation);
          validateNeuralConversationLedger(destination, brain.id, metadataValue);
          hashes.push(await fileSha256(destination));
          neuralConversationIncluded = true;
        }
        const continuation = await this.copySavedContinuation(engineSource, engineSnapshot, metadataValue, operation, base, nativeSelection);
        const connectedStaging = join(base, ".connected-staging");
        try {
          const connected = await collectConnectedArchive({
            instanceRoot: brainDirectory, repositoryRoot: this.root,
            scopes: [{ engine: "engine", sourceEngine: engineSource, metadata: metadataValue }],
            stagingDirectory: connectedStaging, collectSubstrate: collectSubstrateSnapshot, operation,
            catalogOptions: this.catalogReadOptions(operation?.signal)
          });
          if (connected) {
            continuation.hashes.push(await saveConnectedArchive(connected, base, operation));
            continuation.paths.push("connected/manifest.json");
          }
        } finally { await rm(connectedStaging, { recursive: true, force: true }); }
        hashes.push(...continuation.hashes);
        savedContinuation = { version: 1, componentPaths: continuation.paths };
        operation?.signal.throwIfAborted();
        // Commit metadata after every referenced shard is durable.
        await atomicWrite(join(engineSnapshot, "brain.json"), metadata);
        checkpointHashes.push(...hashes);
      }

      for (const [path, label] of [
        [join(brainDirectory, "conversation", "ledger.sqlite3"), "conversation"],
        [BrainActivityLedger.databasePath(brainDirectory), "activity"]
      ] as const) {
        const info = await lstat(path);
        if (!info.isFile() || info.isSymbolicLink()) {
          throw new Error(`The ${label} ledger is not a safe regular file.`);
        }
        await operation?.checkDisk(this.root, info.size);
      }
      await operation?.checkpoint({
        phase: "materializing",
        label: "Copying exact conversation and activity ledgers"
      });
      await ConversationLedger.clone(brainDirectory, base, brain.id, brain.id);
      operation?.signal.throwIfAborted();
      await BrainActivityLedger.clone(brainDirectory, base, brain.id, brain.id);
      const learningWorkspace = await snapshotLearningWorkspace(brainDirectory, join(base, "learning-workspace"), brain.id, {
        signal: operation?.signal, checkDisk: async bytes => { await operation?.checkDisk(this.root, bytes); },
        admitMetadata: this.teacherMetadataAdmission(operation?.signal)
      });
      if (learningWorkspace) {
        savedContinuation ??= { version: 1, componentPaths: [] };
        for (const [name, path] of [...learningWorkspace.files].sort(([a], [b]) => a.localeCompare(b))) {
          savedContinuation.componentPaths.push(`learning-workspace/${name}`); checkpointHashes.push(await fileSha256(path));
        }
      }
      checkpointHashes.push(
        await fileSha256(join(base, "conversation", "ledger.sqlite3")),
        await fileSha256(BrainActivityLedger.databasePath(base))
      );
      engineChecksum = sha256(checkpointHashes.join(":"));

      const engineUsage = await snapshotStorageUsage(
        base,
        operation?.signal
      ).catch((error: NodeJS.ErrnoException) => {
        if (error.code === "ENOENT") {
          return {
            files: 0,
            logicalBytes: 0,
            sharedBytes: 0,
            physicalBytesAdded: 0
          };
        }
        throw error;
      });
      const documentBytes = Buffer.byteLength(document, "utf8");
      const fixedLogicalBytes = engineUsage.logicalBytes + documentBytes;
      const fixedPhysicalBytes = engineUsage.physicalBytesAdded + documentBytes;
      let summary: SavedSnapshotSummary = {
        id: snapshotId,
        brainId: brain.id,
        label: label?.replace(/\0/g, "").trim().slice(0, 120) ||
          `Snapshot ${createdAt}`,
        createdAt,
        checksum: sha256(document),
        metrics: recoveryPointMetrics(brain, persisted, fixedLogicalBytes),
        engineChecksum,
        checkpointComponentSha256: checkpointHashes,
        savedContinuation,
        ...(connectedMini ? { connectedMini } : {}),
        durableState: {
          conversationLedger: true,
          activityLedger: true,
          neuralConversationLedger: neuralConversationIncluded,
          artifactIndex: artifactIndexIncluded
        },
        storage: {
          files: engineUsage.files + 2,
          logicalBytes: fixedLogicalBytes,
          sharedBytes: engineUsage.sharedBytes,
          physicalBytesAdded: fixedPhysicalBytes
        }
      };
      let metadataText = "";
      for (let pass = 0; pass < 4; pass += 1) {
        metadataText = JSON.stringify(summary, null, 2);
        const metadataBytes = Buffer.byteLength(metadataText, "utf8");
        const logicalBytes = fixedLogicalBytes + metadataBytes;
        const physicalBytesAdded = fixedPhysicalBytes + metadataBytes;
        if (
          summary.storage?.logicalBytes === logicalBytes &&
          summary.storage.physicalBytesAdded === physicalBytesAdded &&
          summary.metrics.estimatedBytes === logicalBytes
        ) {
          break;
        }
        summary = {
          ...summary,
          metrics: recoveryPointMetrics(brain, persisted, logicalBytes),
          storage: {
            files: engineUsage.files + 2,
            logicalBytes,
            sharedBytes: engineUsage.sharedBytes,
            physicalBytesAdded
          }
        };
      }
      metadataText = JSON.stringify(summary, null, 2);
      await operation?.checkDisk(
        this.root,
        documentBytes + Buffer.byteLength(metadataText, "utf8")
      );
      operation?.signal.throwIfAborted();
      if (nativeSelection) await assertNativeEvolutionSelectionCurrent(nativeSelection, this.catalogReadOptions(operation?.signal));
      if (connectedSource) {
        await this.validateConnectedMiniSnapshot(id, snapshotId, operation, { summary, document });
        await this.assertConnectedMiniSnapshotFences(brainDirectory, connectedSource, operation?.signal);
        const live = await readWholeBrainCatalogMetadata(join(engineSource, "brain.json"), this.catalogReadOptions(operation?.signal));
        if (sha256(live.raw) !== connectedSource.selectedRootSha256)
          throw new Error("Connected Mini changed its selected generation before Recovery Point publication.");
      }
      await writeFile(`${base}.json`, document, {
        encoding: "utf8",
        flag: "wx",
        mode: 0o600
      });
      await writeFile(`${base}.meta.json`, metadataText, {
        encoding: "utf8",
        flag: "wx",
        mode: 0o600
      });
      const finalStorage = summary.storage!;
      await operation?.checkpoint({
        phase: "verifying",
        label: "Recovery point saved and verified",
        filesCompleted: finalStorage.files,
        filesTotal: finalStorage.files,
        logicalBytesCompleted: finalStorage.logicalBytes,
        logicalBytesTotal: finalStorage.logicalBytes,
        physicalBytesAdded: finalStorage.physicalBytesAdded,
        sharedBytes: finalStorage.sharedBytes
      });
      return summary;
    } catch (error) {
      // Remove only this newly allocated, uncommitted recovery point. Existing
      // recovery points and live neural files are never touched.
      await rm(base, { recursive: true, force: true }).catch(() => undefined);
      await rm(`${base}.json`, { force: true }).catch(() => undefined);
      await rm(`${base}.meta.json`, { force: true }).catch(() => undefined);
      throw error;
    }
  }

  async listSnapshots(id: string): Promise<BrainSnapshotSummary[]> {
    const directory = join(this.brainDirectory(id), "snapshots");
    await mkdir(directory, { recursive: true });
    const entries = await readdir(directory, { withFileTypes: true });
    const snapshots = await Promise.all(
      entries
        .filter((entry) => entry.isFile() && entry.name.endsWith(".meta.json"))
        .map(async (entry): Promise<BrainSnapshotSummary | undefined> => {
          try {
            const value = JSON.parse(
              await readFile(join(directory, entry.name), "utf8")
            ) as unknown;
            if (!isRecord(value) || value.brainId !== id || typeof value.id !== "string")
              return undefined;
            return value as unknown as BrainSnapshotSummary;
          } catch {
            return undefined;
          }
        })
    );
    return snapshots
      .filter((snapshot): snapshot is BrainSnapshotSummary => snapshot !== undefined)
      .sort((left, right) => right.createdAt.localeCompare(left.createdAt));
  }

  async restoreSnapshot(
    id: string,
    snapshotId: string,
    operation?: BrainStorageOperationHooks,
    afterPromotion?: () => Promise<void>,
    nativeWriter?: NativeEvolutionInstallationWriter
  ): Promise<BrainDocument> {
    if (nativeWriter) {
      return this.runNativeEvolutionWriter(nativeWriter, id, () => {
        const state = this.nativeEvolutionWriters.get(nativeWriter)!;
        if (state.snapshotId !== snapshotId) throw new Error("Native install writer cannot replace an unrelated recovery point.");
        return this.restoreSnapshotUnlocked(id, snapshotId, operation, afterPromotion, async () => {
          await operation?.checkpoint({ phase: "planning", label: "Revalidating the exact native replacement authority before publication" });
          if (state.suspension) await assertNativeEvolutionSuspended(state.selection, state.suspension,
            nativeWriter.operationId, this.catalogReadOptions(operation?.signal));
          else await assertNativeEvolutionSelectionCurrent(state.selection, this.catalogReadOptions(operation?.signal));
        });
      });
    }
    return withBrainWrite(
      this,
      id,
      () => this.restoreSnapshotUnlocked(
        id,
        snapshotId,
        operation,
        afterPromotion
      ),
      operation?.signal
    );
  }

  private async restoreSnapshotUnlocked(
    id: string,
    snapshotId: string,
    operation?: BrainStorageOperationHooks,
    afterPromotion?: () => Promise<void>,
    beforePromotion?: () => Promise<void>
  ): Promise<BrainDocument> {
    operation?.signal.throwIfAborted();
    requireSafeId(snapshotId, "snapshot id");
    await operation?.checkpoint({
      phase: "planning",
      label: "Validating recovery-point checksums and durable ledgers"
    });
    const current = await this.get(id);
    const liveMini = current.config.nativeArchitecture?.formatVersion === 9 ? this.connectedMiniChatSource(current) : undefined;
    const connectedMini = liveMini ? await this.validateConnectedMiniSnapshot(id, snapshotId, operation) : undefined;
    if (connectedMini && (!liveMini || connectedMini.source.descriptor.sha256 !== liveMini.descriptor.sha256)) {
      throw new Error("The connected Mini Recovery Point belongs to a different born graph.");
    }
    const pausedRecovery = connectedMini?.source.suspendedCheckpointId ? await this.connectedMiniPauseForRecovery(
      connectedMini.nativeDirectory, connectedMini.source, this.catalogReadOptions(operation?.signal)) : undefined;
    if (pausedRecovery && liveMini?.selectedRootSha256 !== pausedRecovery.selector.rootSha256) {
      if (!liveMini) throw new Error("The paused Recovery Point no longer has its installed owner.");
      const directory = await realpath(this.brainDirectory(id)), options = this.catalogReadOptions(operation?.signal);
      const expected = { turnId: pausedRecovery.turnId, inputSha256: pausedRecovery.inputSha256,
        checkpointId: pausedRecovery.selector.checkpointId, pausedRootSha256: pausedRecovery.selector.rootSha256,
        manifestSha256: pausedRecovery.selector.manifestSha256,
        ...(pausedRecovery.settledReadOnlyTools ? { settledReadOnlyTools: true as const } : {}) };
      const rebound = connectedMini?.summary.reboundMiniPause;
      const exactCurrent = await selectedMiniEffectFreeRecovery(directory, liveMini, expected, options);
      const exactHistorical = !exactCurrent && rebound &&
        liveMini.selectedRootSha256 === rebound.copiedRootSha256 &&
        await selectedMiniEffectFreeRecovery(directory, liveMini, { ...expected, historicalOwner: rebound.owner,
          pausedRootSha256: rebound.pausedRootSha256, manifestSha256: rebound.manifestSha256 }, options);
      if (!exactCurrent && !exactHistorical)
        throw new Error("That paused turn has advanced without an exact effect-free completion record. It was not restored.");
    }
    const base = join(this.brainDirectory(id), "snapshots", snapshotId);
    const verified = connectedMini ?? await (async () => {
      const [document, metadata] = await Promise.all([readFile(`${base}.json`, "utf8"), readFile(`${base}.meta.json`, "utf8")]);
      const summary = JSON.parse(metadata) as SavedSnapshotSummary;
      if (summary.brainId !== id || sha256(document) !== summary.checksum) throw new Error("Snapshot checksum validation failed.");
      return { summary, document: normalizeBrain(JSON.parse(document)) };
    })();
    const { summary } = verified;
    if (
      summary.durableState &&
      (summary.durableState.conversationLedger !== true ||
        summary.durableState.activityLedger !== true ||
        typeof summary.durableState.neuralConversationLedger !== "boolean" ||
        typeof summary.durableState.artifactIndex !== "boolean" ||
        !summary.engineChecksum ||
        !Array.isArray(summary.checkpointComponentSha256) ||
        summary.checkpointComponentSha256.some(
          (hash) => typeof hash !== "string" || !/^[a-f0-9]{64}$/.test(hash)
        ))
    ) {
      throw new Error("Recovery-point durable-state declaration is invalid.");
    }
    const restored = verified.document;
    restored.id = id;
    // Snapshot restore replaces neural/history state, not this identity's
    // current process-level Active Mode preference.
    restored.config.idleCognition = current.config.idleCognition;
    restored.lineage = current.lineage;
    restored.createdAt = current.createdAt;
    if (connectedMini) restored.originChecksum = current.originChecksum;
    restored.journal = [
      ...(restored.journal ?? []),
      {
        id: randomUUID(),
        createdAt: new Date().toISOString(),
        kind: "system",
        summary: `Restored snapshot ${summary.label}.`,
        detail: snapshotId
      }
    ];
    const engineSnapshot = join(connectedMini?.nativeDirectory ?? base, "engine");
    await this.assertUnlearningSnapshotAllowed(id, engineSnapshot);
    const connectedSnapshot = connectedMini ? undefined : await readConnectedArchiveDirectory(base, "connected", operation?.signal);
    await mcpTaskCustodyFiles(engineSnapshot, this.mcpTaskOptions(operation));
    if (!connectedMini && await pathExists(join(engineSnapshot, "brain.json"))) {
      const { raw: engineMetadata, value: engineMetadataValue } = await readWholeBrainCatalogMetadata(join(engineSnapshot, "brain.json"),
        this.catalogReadOptions(operation?.signal));
      await validateConnectedArchive(connectedSnapshot, [{ engine: "engine", metadata: engineMetadataValue,
        resolveBasicFile: path => basicMutableFileSource(engineSnapshot, path) }], operation?.signal, this.catalogReadOptions(operation?.signal));
      if (connectedSnapshot && !summary.savedContinuation?.componentPaths.includes("connected/manifest.json")) {
        throw new Error("Recovery-point connected dependencies are not bound to its checkpoint.");
      }
      const hashes = [sha256(engineMetadata)];
      for (const name of ["core.safetensors", "plasticity.safetensors"]) {
        const sourcePath = join(engineSnapshot, name);
        if (await pathExists(sourcePath)) hashes.push(await fileSha256(sourcePath));
      }
      if (await pathExists(join(engineSnapshot, "packed-ternary", "manifest.json"))) {
        const packed = await inspectPackedTernaryDirectory(
          join(engineSnapshot, "packed-ternary"),
          "Snapshot"
        );
        hashes.push(packed.manifestSha256);
      }
      const native = isUltraSavedState(engineMetadataValue);
      if (native) {
        const closure = await collectUltraStateFiles(engineSnapshot, id, this.catalogReadOptions(operation?.signal));
        const declared = new Set((summary.savedContinuation?.componentPaths ?? []).filter(path => path.startsWith("engine/") && safeUltraStatePath(path.slice(7))));
        if (declared.size !== closure.files.size || [...closure.files.keys()].some(path => !declared.has(`engine/${path}`))) {
          throw new Error("Recovery-point native continuation differs from its complete parent.");
        }
        const proofs = await collectUltraExecutionIdentityProofs(engineSnapshot, engineMetadataValue, this.catalogReadOptions(operation?.signal));
        const declaredProofs = new Set((summary.savedContinuation?.componentPaths ?? []).filter(path => /^engine\/origin\/ultra-runtime-identities\/[a-f0-9]{64}\.json$/.test(path)));
        if (proofs.size !== declaredProofs.size || [...proofs.keys()].some(path => !declaredProofs.has(`engine/${path}`))) {
          throw new Error("Recovery-point original execution proofs differ from their exact parent references.");
        }
      }
      await assertSnapshotUltraBirth(engineSnapshot, id, engineMetadataValue,
        summary.savedContinuation?.componentPaths ?? [], this.catalogReadOptions(operation?.signal));
      const substrate = native ? undefined : await collectSubstrateSnapshot(
        engineSnapshot,
        "substrate/snapshot",
        engineMetadataValue
      );
      if (substrate) hashes.push(sha256(canonicalJson(substrate.pointer)));
      const mutableState = native ? undefined : await collectMutableStateSnapshot(
        engineSnapshot,
        "mutable/snapshot",
        engineMetadataValue,
        operation?.signal, undefined, undefined, this.catalogReadOptions(operation?.signal)
      );
      if (mutableState) hashes.push(sha256(canonicalJson(mutableState.pointer)));
      if (summary.durableState) {
        const artifactStore = await ArtifactIndexStore.openExisting(
          join(engineSnapshot, "artifacts"),
          id
        );
        if (artifactStore) {
          let artifacts: ReturnType<ArtifactIndexStore["snapshot"]>["artifacts"];
          try {
            artifacts = artifactStore.snapshot().artifacts;
          } finally {
            artifactStore.close();
          }
          for (const artifact of artifacts) {
            const path = join(
              engineSnapshot,
              "artifacts",
              basename(artifact.relativePath)
            );
            const info = await lstat(path);
            if (
              !info.isFile() ||
              info.isSymbolicLink() ||
              info.size !== artifact.bytes ||
              await fileSha256(path) !== artifact.sha256
            ) {
              throw new Error("Recovery-point artifact checksum failed.");
            }
          }
          hashes.push(sha256(serializeArtifactIndex(id, artifacts)));
        }
        const neuralConversation = join(
          engineSnapshot,
          "conversation.sqlite3"
        );
        if (await pathExists(neuralConversation)) {
          hashes.push(await fileSha256(neuralConversation));
        }
        for (const relative of summary.savedContinuation?.componentPaths ?? []) {
          hashes.push(await fileSha256(join(base, ...safeSnapshotContinuationPath(relative).split("/"))));
        }
        hashes.push(
          await fileSha256(join(base, "conversation", "ledger.sqlite3")),
          await fileSha256(BrainActivityLedger.databasePath(base))
        );
      }
      const observedSnapshotChecksum = sha256(hashes.join(":"));
      if (summary.engineChecksum && observedSnapshotChecksum !== summary.engineChecksum) {
        const changedComponent = summary.checkpointComponentSha256?.findIndex(
          (hash, index) => hash !== hashes[index]
        );
        throw new Error(
          `Neural snapshot checksum validation failed${
            changedComponent !== undefined && changedComponent >= 0
              ? ` at component ${changedComponent + 1}`
              : ""
          }.`
        );
      }
    }
    if (!(await pathExists(join(engineSnapshot, "brain.json")))) {
      await this.save(restored);
      await afterPromotion?.();
      return this.get(id);
    }

    const brainDirectory = this.brainDirectory(id);
    const targetEngine = join(brainDirectory, "engine");
    const stagedEngine = join(brainDirectory, `.engine-${randomUUID()}.restore`);
    const previousEngine = join(brainDirectory, `.engine-${randomUUID()}.previous`);
    const failedEngine = join(brainDirectory, `.engine-${randomUUID()}.failed`);
    const stagedHost = join(brainDirectory, `.host-${randomUUID()}.restore`);
    const conversationPath = join(brainDirectory, "conversation", "ledger.sqlite3");
    const activityPath = BrainActivityLedger.databasePath(brainDirectory);
    const conversationBackup = `${conversationPath}.${randomUUID()}.previous`;
    const activityBackup = `${activityPath}.${randomUUID()}.previous`;
    const originalMiniDocument = connectedMini ? (await readWholeBrainCatalogMetadata(this.documentPath(id), this.catalogReadOptions(operation?.signal))).raw : undefined;
    const evolutionArchivePath = join(brainDirectory, "evolution", "archive.json");
    const evolutionArchiveBackup = `${evolutionArchivePath}.${randomUUID()}.previous`;
    let evolutionArchiveBackedUp = false;
    let evolutionArchivePromoted = false;
    let conversationBackedUp = false;
    let activityBackedUp = false;
    let conversationPromoted = false;
    let activityPromoted = false;
    let documentPromoted = false;
    let previousMoved = false;
    let promoted = false;
    const rollbackDocument = async () => {
      if (originalMiniDocument) {
        await atomicWrite(this.documentPath(id), originalMiniDocument);
        await this.observeCommittedBrain(current);
      } else await this.save(current);
    };
    const connectedHostPromotions: Array<{ path: string; backup: string; moved: boolean; promoted: boolean }> = [];
    const rollbackHostLedgers = async (): Promise<void> => {
      for (const item of [...connectedHostPromotions].reverse()) {
        if (item.promoted) { await rm(item.path, { recursive: true, force: true }); item.promoted = false; }
        if (item.moved) { await rename(item.backup, item.path); item.moved = false; }
      }
      if (evolutionArchivePromoted) {
        await rm(evolutionArchivePath, { force: true }).catch(() => undefined);
        evolutionArchivePromoted = false;
      }
      if (evolutionArchiveBackedUp && await pathExists(evolutionArchiveBackup)) {
        await rename(evolutionArchiveBackup, evolutionArchivePath); evolutionArchiveBackedUp = false;
      }
      if (conversationPromoted) {
        await rm(conversationPath, { force: true }).catch(() => undefined);
        conversationPromoted = false;
      }
      if (activityPromoted) {
        await rm(activityPath, { force: true }).catch(() => undefined);
        activityPromoted = false;
      }
      if (conversationBackedUp && await pathExists(conversationBackup)) {
        await rename(conversationBackup, conversationPath);
        conversationBackedUp = false;
      }
      if (activityBackedUp && await pathExists(activityBackup)) {
        await rename(activityBackup, activityPath);
        activityBackedUp = false;
      }
    };
    try {
      if (summary.durableState) {
        await mkdir(join(stagedHost, "conversation"), { recursive: true });
        await mkdir(join(stagedHost, "activity"), { recursive: true });
        await copyFile(
          join(base, "conversation", "ledger.sqlite3"),
          join(stagedHost, "conversation", "ledger.sqlite3")
        );
        await copyFile(
          BrainActivityLedger.databasePath(base),
          BrainActivityLedger.databasePath(stagedHost)
        );
        const stagedConversation = await ConversationLedger.open(
          stagedHost,
          id
        );
        try {
          stagedConversation.integrity();
        } finally {
          stagedConversation.close();
        }
        const stagedActivity = await BrainActivityLedger.open(stagedHost, id);
        try {
          stagedActivity.integrity();
        } finally {
          stagedActivity.close();
        }
      }
      const { raw: metadata, value: metadataValue } = await readWholeBrainCatalogMetadata(join(engineSnapshot, "brain.json"),
        this.catalogReadOptions(operation?.signal));
      const native = isUltraSavedState(metadataValue);
      if (connectedMini) {
        const temporary = await mkdtemp(join(brainDirectory, ".mini-recovery-native-"));
        try {
          const options = { ...this.catalogReadOptions(operation?.signal), checkDisk: async (bytes: number) => {
            if (operation) await operation.checkDisk(this.root, bytes); else await ensureDiskReserve(this.root, bytes);
          } };
          const selected = pausedRecovery ? await stageSavedMiniConnectedPausedRecovery(connectedMini.nativeDirectory, id, join(temporary, id), pausedRecovery.selector, options) :
            await stageSavedMiniConnectedCheckpoint(connectedMini.nativeDirectory, id, join(temporary, id), options);
          if (selected.metadataSha256 !== connectedMini.source.selectedRootSha256) throw new Error("Connected Mini staged recovery selected another Root.");
          await this.preserveConnectedMiniBirthForRecovery(brainDirectory, join(temporary, id), id,
            connectedMini.source.descriptor.sha256, operation);
          await rename(join(temporary, id, "engine"), stagedEngine);
        } finally { await rm(temporary, { recursive: true, force: true }); }
        // Preserve non-generation evidence but never copy an old/unselected
        // Mini state tree into the selected checkpoint being installed.
        const replaced = new Set(["brain.json", "mini-connected-origin.json", "mini-connected-sources", "mini-connected-banks",
          "mini-connected-live", "mini-connected-state", "mini-connected-nap", "artifacts", MCP_TASK_DIRECTORY]);
        for (const name of await readdir(targetEngine)) {
          if (replaced.has(name) || name.startsWith(".mini-connected-")) continue;
          if (pausedRecovery && name === ".execution") {
            // The selected immutable files are already staged. Keep original
            // unselected history and the explicit-unload marker without replacing that selection.
            const saved = await savedTreeFiles(join(targetEngine, name));
            for (const [relative, path] of saved) {
              operation?.signal.throwIfAborted();
              const destination = join(stagedEngine, name, ...relative.split("/"));
              if (await pathExists(destination)) {
                if (await this.hashConnectedMiniSnapshotFile(path, operation?.signal) !==
                    await this.hashConnectedMiniSnapshotFile(destination, operation?.signal))
                  throw new Error("Connected Mini Recovery Point and live history disagree on a selected execution file.");
                continue;
              }
              const extent = (await lstat(path)).size;
              if (operation) await operation.checkDisk(this.root, extent); else await ensureDiskReserve(this.root, extent);
              await mkdir(dirname(destination), { recursive: true });
              await cp(path, destination, { force: false, errorOnExist: true, preserveTimestamps: true });
            }
            continue;
          }
          await cp(join(targetEngine, name), join(stagedEngine, name), { recursive: true, force: false, errorOnExist: true, preserveTimestamps: true,
            filter: async path => {
              operation?.signal.throwIfAborted();
              const info = await lstat(path);
              if (!info.isDirectory() && !info.isFile()) throw new Error("Connected Mini recovery found a linked or special preserved file.");
              if (info.isFile()) await operation?.checkDisk(this.root, info.size);
              return true;
            } });
        }
      } else if (await pathExists(targetEngine)) {
        // Preserve append-only events, immutable origin, artifacts, and other
        // non-generation state while replacing the neural generation below.
        await cp(targetEngine, stagedEngine, {
          recursive: true,
          force: false,
          errorOnExist: true,
          preserveTimestamps: true,
          // Replace selected native generations directly from the snapshot;
          // do not first copy the current potentially huge native forest.
          ...(native ? { filter: (path: string) => path !== join(targetEngine, "ultra-state") && path !== join(targetEngine, "ultra-refinement") } : {})
        });
        operation?.signal.throwIfAborted();
        // The live engine may own a valid in-flight connected working-page
        // beforeimage. A recovery point selects another committed generation,
        // so validate and remove only the copied private-stage marker/backup
        // before installing that selected snapshot. Never clean the live,
        // source, selected-snapshot, or previous-engine paths here.
        await clearStagedConnectedWorkingPublication(stagedEngine);
      } else {
        await mkdir(stagedEngine, { recursive: true });
      }
      if (native) await rm(join(stagedEngine, "brain.json"), { force: true });
      for (const name of native || connectedMini ? [] : ["core.safetensors", "plasticity.safetensors"]) {
        operation?.signal.throwIfAborted();
        const sourcePath = join(engineSnapshot, name);
        if (!(await pathExists(sourcePath))) continue;
        const sourceInfo = await lstat(sourcePath);
        await operation?.checkDisk(this.root, sourceInfo.size);
        await copyMutableFileIsolated(
          sourcePath,
          join(stagedEngine, name)
        );
      }
      if (!native && !connectedMini) await this.copyPackedTernaryDirectory(
        join(engineSnapshot, "packed-ternary"),
        join(stagedEngine, "packed-ternary"),
        operation
      );
      if (!native && !connectedMini) await this.copySubstrateSnapshot(
        engineSnapshot,
        stagedEngine,
        metadataValue,
        operation
      );
      if (!native && !connectedMini) await this.copyMutableStateSnapshot(
        engineSnapshot,
        stagedEngine,
        metadataValue,
        operation
      );
      if (connectedMini) await captureMcpTaskCustody(engineSnapshot, stagedEngine, this.mcpTaskOptions(operation));
      else await this.copySavedContinuation(engineSnapshot, stagedEngine, metadataValue, operation, stagedHost);
      const laterTaskStage = await mkdtemp(join(this.root, ".mcp-task-recovery-"));
      try {
        await captureMcpTaskCustody(targetEngine, join(laterTaskStage, "engine"), this.mcpTaskOptions(operation));
        await mergeMcpTaskCustody(join(laterTaskStage, "engine"), stagedEngine, this.mcpTaskOptions(operation));
      } finally { await rm(laterTaskStage, { recursive: true, force: true }); }
      if (connectedSnapshot) await materializeConnectedArchive(connectedSnapshot, stagedHost, {
        operation, engineDirectory: stagedEngine,
        onSharedBlob: async (expected, path) => {
          if (await this.storeFileAsBlob(path, operation) !== expected) throw new Error("Recovered parent source blob checksum failed.");
        }
      });
      if (summary.durableState) {
        await rm(join(stagedEngine, "artifacts"), {
          recursive: true,
          force: true
        });
        await this.copyArtifactSnapshot(
          engineSnapshot,
          stagedEngine,
          id,
          operation
        );
        const neuralConversation = join(
          engineSnapshot,
          "conversation.sqlite3"
        );
        if (!connectedMini &&
          summary.durableState?.neuralConversationLedger &&
          !(await pathExists(neuralConversation))
        ) {
          throw new Error(
            "Recovery point is missing its neural conversation ledger."
          );
        }
        if (!connectedMini && await pathExists(neuralConversation)) {
          await copyFile(
            neuralConversation,
            join(stagedEngine, "conversation.sqlite3")
          );
        } else if (!connectedMini) {
          await rm(join(stagedEngine, "conversation.sqlite3"), {
            force: true
          });
        }
      }
      // Metadata is the staged generation's final commit record.
      if (!connectedMini) await atomicWrite(join(stagedEngine, "brain.json"), metadata);
      const recoveredLearningWorkspace = await learningWorkspaceArchive(join(base, "learning-workspace"));
      if (recoveredLearningWorkspace) await adoptLearningWorkspace(recoveredLearningWorkspace, stagedHost, id, {
        signal: operation?.signal, targetCorePath: join(stagedEngine, "core.safetensors"),
        checkDisk: async bytes => { await operation?.checkDisk(this.root, bytes); },
        admitMetadata: this.teacherMetadataAdmission(operation?.signal)
      });
      // Host effects cannot be undone by restoring an older neural snapshot.
      // Retain later actual automation receipts as dormant historical branches.
      await mergeAutomationWorkspace(brainDirectory, stagedHost, id, `recovery-${snapshotId}`);
      await mergeAssemblyWorkspace(brainDirectory, stagedHost, `recovery-${snapshotId}`, async bytes => { await operation?.checkDisk(this.root, bytes); });
      await mergeEnvironmentWorkspace(brainDirectory, stagedHost, id, id, `recovery-${snapshotId}`,
        async bytes => { await operation?.checkDisk(this.root, bytes); });
      await mergeClipboardWorkspace(brainDirectory, stagedHost, id, `recovery-${snapshotId}`,
        async bytes => { await operation?.checkDisk(this.root, bytes); });
      await mergeLocalTeacherWorkspace(brainDirectory, stagedHost, id, `recovery-${snapshotId}`,
        async bytes => { await operation?.checkDisk(this.root, bytes); }, undefined, undefined, "recovery-history");
      await mergeExternalAdviceWorkspace(brainDirectory, stagedHost, id, `recovery-${snapshotId}`,
        async bytes => { await operation?.checkDisk(this.root, bytes); }, operation?.signal);
      await mergeApiTeacherWorkspace(brainDirectory, stagedHost, id, `recovery-${snapshotId}`,
        async bytes => { await operation?.checkDisk(this.root, bytes); }, operation?.signal, this.teacherMetadataAdmission(operation?.signal));
      await mergeFileHandoffCustody(stagedHost, id, brainDirectory, id, { signal: operation?.signal,
        reserve: async (_root, bytes) => { await operation?.checkDisk(this.root, bytes); } });
      await mergePluginRuntimeWorkspace(brainDirectory, stagedHost, id, `recovery-${snapshotId}`,
        { signal: operation?.signal, mode: "history-only", checkDisk: async bytes => { await operation?.checkDisk(this.root, bytes); } });
      await mergePanelReceiptWorkspace(brainDirectory, stagedHost, id,
        { signal: operation?.signal, checkDisk: async bytes => { await operation?.checkDisk(this.root, bytes); } });
      await mergeAdobeWorkspace(brainDirectory, stagedHost, id,
        { signal: operation?.signal, checkDisk: async bytes => { await operation?.checkDisk(this.root, bytes); } });
      await mergeCalendarWorkspace(brainDirectory, stagedHost, id, id,
        { signal: operation?.signal, checkDisk: async bytes => { await operation?.checkDisk(this.root, bytes); } });
      await mergeProcessMemoryWorkspace(brainDirectory, stagedHost, id,
        { signal: operation?.signal, checkDisk: async bytes => { await operation?.checkDisk(this.root, bytes); } });
      await mergeSparseSubstrateTransferWorkspace(brainDirectory, stagedHost, id, `recovery-${snapshotId}`,
        { signal: operation?.signal, reserveWrite: async bytes => { await operation?.checkDisk(this.root, bytes); } });
      await mergeSteerDirectionWorkspace(brainDirectory, stagedHost, id, `recovery-${snapshotId}`, undefined,
        "recovered-history", async bytes => { await operation?.checkDisk(this.root, bytes); });
      const retainedRecordingAliases = await mergeImaginationWorkspace(brainDirectory, stagedHost, id, `recovery-${snapshotId}`, async bytes => { await operation?.checkDisk(this.root, bytes); });
      await mergeReplayWorkspace(brainDirectory, stagedHost, id, async bytes => { await operation?.checkDisk(this.root, bytes); }, retainedRecordingAliases);
      // Recovery does not erase later real UI artifacts. Retain them as inert
      // evidence, without restoring sessions, grants or completed effects.
      await mergeMcpAppArtifacts([{ root: brainDirectory, brainId: id }], stagedHost, id, {
        signal: operation?.signal, checkDisk: async bytes => { await operation?.checkDisk(this.root, bytes); }
      });

      await beforePromotion?.();
      await this.assertUnlearningSnapshotAllowed(id, engineSnapshot);
      if (connectedMini) {
        const reread = await this.validateConnectedMiniSnapshot(id, snapshotId, operation);
        if (reread.summary.checksum !== summary.checksum || reread.summary.engineChecksum !== summary.engineChecksum ||
            reread.source.selectedRootSha256 !== connectedMini.source.selectedRootSha256 ||
            (await this.readConnectedMiniLifecycleSource(id, operation?.signal))?.selectedRootSha256 !== liveMini?.selectedRootSha256) {
          throw new Error("The connected Mini live source or Recovery Point changed before promotion.");
        }
      }
      if (await pathExists(targetEngine)) {
        await rename(targetEngine, previousEngine);
        previousMoved = true;
      }
      await rename(stagedEngine, targetEngine);
      promoted = true;
      try {
        const retainedHostRoots = recoveredLearningWorkspace ? ["learning", "datasets", "questions", "clock", "voice", "attachments", "directions", "imagination", "imagination-assemblies", "automation", "environments", "clipboard", "local-teachers", "assembly", "mcp-apps", "html-artifacts", ...(await pathExists(join(stagedHost, "external-advice", "workspace.sqlite3")) ? ["external-advice"] : []), ...(await pathExists(join(stagedHost, "plugin-runtime", "workspace.sqlite3")) ? ["plugin-runtime"] : []), ...(await pathExists(join(stagedHost, "substrate-transfers")) ? ["substrate-transfers"] : [])]
          : [...(await pathExists(join(stagedHost, "mcp-apps")) ? ["mcp-apps"] : []), ...(await pathExists(join(stagedHost, "directions")) ? ["directions"] : []), ...(await pathExists(join(stagedHost, "imagination")) ? ["imagination"] : []), ...(await pathExists(join(stagedHost, "imagination-assemblies")) ? ["imagination-assemblies"] : []), ...(await pathExists(join(stagedHost, "environments")) ? ["environments"] : []), ...(await pathExists(join(stagedHost, "clipboard")) ? ["clipboard"] : []), ...(await pathExists(join(stagedHost, "local-teachers")) ? ["local-teachers"] : []), ...(await pathExists(join(stagedHost, "html-artifacts")) ? ["html-artifacts"] : []), ...(await pathExists(join(stagedHost, "external-advice", "workspace.sqlite3")) ? ["external-advice"] : []), ...(await pathExists(join(stagedHost, "plugin-runtime", "workspace.sqlite3")) ? ["plugin-runtime"] : []), ...(await pathExists(join(stagedHost, "substrate-transfers")) ? ["substrate-transfers"] : [])];
        if (await pathExists(join(stagedHost, "plugin-panels", "workspace.sqlite3"))) retainedHostRoots.push("plugin-panels");
        if (await pathExists(join(stagedHost, "adobe"))) retainedHostRoots.push("adobe");
        if (await pathExists(join(stagedHost, "calendar-operations"))) retainedHostRoots.push("calendar-operations");
        if (await pathExists(join(stagedHost, "process-memory", "workspace.sqlite3"))) retainedHostRoots.push("process-memory");
        if (await pathExists(join(stagedHost, "api-teachers", "workspace.sqlite3"))) retainedHostRoots.push("api-teachers");
        if (await pathExists(join(stagedHost, "ultra-origin"))) retainedHostRoots.push("ultra-origin");
        if (!retainedHostRoots.includes("attachments") && await pathExists(join(stagedHost, "attachments"))) retainedHostRoots.push("attachments");
        for (const name of retainedHostRoots) {
          const path = join(brainDirectory, name), backup = join(brainDirectory, `.learning-${randomUUID()}.previous`);
          const item = { path, backup, moved: false, promoted: false }; connectedHostPromotions.push(item);
          if (await pathExists(path)) { await rename(path, backup); item.moved = true; }
          // Absence is a valid optional workspace state. Do not invent an
          // empty clipboard/environment/teacher root without its owned DB.
          // A moved prior root stays rollbackable until the whole promotion
          // commits, even when the recovered state intentionally has no root.
          if (await pathExists(join(stagedHost, name))) {
            await rename(join(stagedHost, name), path); item.promoted = true;
          }
        }
        if (connectedSnapshot) {
          for (const name of ["merge", "full-merge.json"]) {
            const path = join(brainDirectory, name), backup = join(brainDirectory, `.connected-${randomUUID()}.previous`);
            const item = { path, backup, moved: false, promoted: false };
            connectedHostPromotions.push(item);
            if (await pathExists(path)) { await rename(path, backup); item.moved = true; }
            await rename(join(stagedHost, name), path); item.promoted = true;
          }
        }
        if (summary.savedContinuation?.componentPaths.includes("evolution/archive.json")) {
          await mkdir(dirname(evolutionArchivePath), { recursive: true });
          if (await pathExists(evolutionArchivePath)) {
            await rename(evolutionArchivePath, evolutionArchiveBackup); evolutionArchiveBackedUp = true;
          }
          await rename(join(stagedHost, "evolution", "archive.json"), evolutionArchivePath);
          evolutionArchivePromoted = true;
        }
        if (summary.durableState) {
          await rename(conversationPath, conversationBackup);
          conversationBackedUp = true;
          await rename(activityPath, activityBackup);
          activityBackedUp = true;
          await rename(
            join(stagedHost, "conversation", "ledger.sqlite3"),
            conversationPath
          );
          conversationPromoted = true;
          await rename(
            BrainActivityLedger.databasePath(stagedHost),
            activityPath
          );
          activityPromoted = true;
        }
        if (connectedMini) {
          operation?.signal.throwIfAborted();
          this.hostPolicyOptions.beforeSavedDataAccess?.();
          const { brain: normalized, source } = await this.reviewMiniConnectedDocument(id, restored, operation?.signal, !!pausedRecovery);
          if (source.selectedRootSha256 !== connectedMini.source.selectedRootSha256) throw new Error("Recovery did not install the exact selected Mini Root.");
          await this.compactConversationDocument(normalized);
          await this.compactActivityDocument(normalized, false, false);
          normalized.toolPermissions = (await this.toolPermissionStore.read(id, current.toolPermissions ?? DEFAULT_TOOL_PERMISSIONS)).records;
          normalized.updatedAt = new Date().toISOString();
          normalized.name = normalized.config.name.trim() || normalized.name;
          await atomicWrite(this.documentPath(id), JSON.stringify(normalized, null, 2));
          documentPromoted = true;
          await this.observeCommittedBrain(normalized);
        } else {
          await this.save(restored);
          documentPromoted = true;
        }
        await operation?.checkpoint({
          phase: "reloading",
          label: connectedMini ? "Checking the recovered Mini while keeping it unloaded" : "Reloading the exact recovered neural state"
        });
        await afterPromotion?.();
        const verifiedMini = connectedMini ? await this.get(id) : undefined;
        for (const item of connectedHostPromotions) {
          await rm(item.backup, { recursive: true, force: true }); item.moved = false; item.promoted = false;
        }
        await rm(previousEngine, { recursive: true, force: true }).catch(
          () => undefined
        );
        previousMoved = false;
        await Promise.all([
          rm(evolutionArchiveBackup, { force: true }).catch(() => undefined),
          rm(conversationBackup, { force: true }).catch(() => undefined),
          rm(activityBackup, { force: true }).catch(() => undefined)
        ]);
        conversationBackedUp = false;
        activityBackedUp = false;
        conversationPromoted = false;
        activityPromoted = false;
        documentPromoted = false;
        return verifiedMini ?? this.get(id);
      } catch (error) {
        await rollbackHostLedgers();
        await rename(targetEngine, failedEngine);
        promoted = false;
        if (previousMoved) {
          await rename(previousEngine, targetEngine);
          previousMoved = false;
        }
        await rm(failedEngine, { recursive: true, force: true });
        if (documentPromoted) {
          await rollbackDocument();
          documentPromoted = false;
        }
        throw error;
      }
    } catch (error) {
      await rollbackHostLedgers();
      if (promoted && (await pathExists(targetEngine))) {
        await rename(targetEngine, failedEngine).catch(() => undefined);
        promoted = false;
      }
      if (previousMoved && (await pathExists(previousEngine))) {
        await rename(previousEngine, targetEngine).catch(() => undefined);
        previousMoved = false;
      }
      if (documentPromoted) {
        await rollbackDocument();
        documentPromoted = false;
      }
      throw error;
    } finally {
      await Promise.all([
        rm(stagedEngine, { recursive: true, force: true }),
        rm(stagedHost, { recursive: true, force: true }),
        rm(failedEngine, { recursive: true, force: true }),
        conversationBackedUp
          ? Promise.resolve()
          : rm(conversationBackup, { force: true }),
        activityBackedUp
          ? Promise.resolve()
          : rm(activityBackup, { force: true }),
        previousMoved ? Promise.resolve() : rm(previousEngine, { recursive: true, force: true })
      ]);
    }
  }

  async exportBundle(
    id: string,
    destination: string,
    mode: BrainExportMode = "current",
    operation?: BrainStorageOperationHooks,
    beforeSnapshot?: () => void | Promise<void>
  ): Promise<void> {
    if (operation?.includeRawHistory !== undefined && typeof operation.includeRawHistory !== "boolean")
      throw new Error("Choose whether to include raw chat and action history.");
    return withBrainWrite(this, id, async () => {
      const connectedMini = await pathExists(this.miniConnectedManifestPath(id));
      await beforeSnapshot?.();
      if (connectedMini) return this.exportConnectedMiniBundle(id, destination, mode, operation);
      return this.exportBundleUnlocked(id, destination, mode, operation);
    }, operation?.signal);
  }

  private async exportConnectedMiniBundle(id: string, destination: string, mode: BrainExportMode,
    operation?: BrainStorageOperationHooks): Promise<void> {
    const originOnly = mode === "origin", includeHistory = operation?.includeRawHistory !== false;
    if (mode === "referenced") await this.initialize();
    const brainDirectory = this.brainDirectory(id);
    // A regular get can backfill the host books. A history-free export only
    // needs the read-only native selection and must not touch those books.
    const source = includeHistory ? this.connectedMiniChatSource(await this.get(id)) :
      await this.readConnectedMiniLifecycleSource(id, operation?.signal);
    if (!source) throw new Error("Connected Mini export needs its actual ready saved graph.");
    const options = this.catalogReadOptions(operation?.signal);
    if (includeHistory && !originOnly && source.suspendedCheckpointId && mode !== "current" && mode !== "private-archive")
      throw new Error("A paused Connected Mini needs a self-contained current or private .omni archive.");
    let pause: MiniConnectedPausedSelection | undefined;
    if (!originOnly && source.suspendedCheckpointId) {
      if (includeHistory) pause = (await this.connectedMiniPauseForRecovery(brainDirectory, source, options, true)).selector;
      else {
        const { rootSha256, checkpointId, manifestSha256 } = await readSavedMiniConnectedExecutionManifest(
          brainDirectory, source.descriptor, source.selectedRootSha256, options);
        pause = { rootSha256, checkpointId, manifestSha256 };
      }
    }
    const checkDisk = async (directory: string, bytes: number) => {
      if (operation) await operation.checkDisk(directory, bytes);
      else await ensureDiskReserve(directory, bytes);
    };
    await this.assertConnectedMiniSnapshotFences(brainDirectory, source, operation?.signal);
    await operation?.checkpoint({ phase: "planning", label: "Validating the current and original Mini selections" });
    const area = await mkdtemp(join(this.root, ".connected-mini-export-"));
    try {
      const stage = async (scope: "current" | "origin") => {
        const parent = join(area, scope), storageDirectory = join(parent, id);
        await mkdir(parent, { mode: 0o700 });
        const copy = scope === "current" ? stageSavedMiniConnectedCheckpoint : stageSavedMiniConnectedBirthCheckpoint;
        const stageOptions = { ...options, checkDisk: (bytes: number) => checkDisk(area, bytes) };
        const originalRoot = scope === "current" ? source.selectedRootSha256 :
          includeHistory ? undefined : (await readSavedMiniConnectedBirthCheckpoint(brainDirectory, id, options)).metadataSha256;
        const selected = !includeHistory ? await stageHistoryFreeMiniConnectedExport(brainDirectory, id, storageDirectory,
          scope, originalRoot!, stageOptions, scope === "current" ? pause : undefined) :
          scope === "current" && pause ? await stageSavedMiniConnectedPausedRecovery(brainDirectory, id, storageDirectory,
            pause, stageOptions) : await copy(brainDirectory, id, storageDirectory, stageOptions);
        const proof = await readSavedMiniConnectedSource(storageDirectory, id, { ...options, inspectSuspended: true });
        if (proof.selectedRootSha256 !== selected.metadataSha256 || proof.descriptor.sha256 !== selected.connectedMini.architectureSha256 ||
            includeHistory && (proof.descriptor.sha256 !== source.descriptor.sha256 ||
              scope === "current" && proof.selectedRootSha256 !== source.selectedRootSha256)) {
          throw new Error("Connected Mini export changed its selected source or original graph.");
        }
        await this.assertConnectedMiniSnapshotFences(storageDirectory, proof, operation?.signal);
        const raw = await readWholeBrainCatalogMetadata(join(brainDirectory, scope === "current" ? "brain.json" : "origin.json"), options);
        const original = normalizeBrain(raw.value, includeHistory ? proof : source);
        if (original.id !== id || original.readiness.state !== "ready" || original.config.nativeArchitecture?.sha256 !== source.descriptor.sha256)
          throw new Error("Connected Mini export could not bind its actual saved outer document.");
        const documentPath = join(parent, "brain.json");
        const owner = includeHistory ? original : withoutHostHistory(original);
        if (includeHistory) {
          await checkDisk(area, raw.raw.length);
          await writeFile(documentPath, raw.raw, { flag: "wx", mode: 0o600 });
        } else {
          const parentIds = miniConnectedImmediateMergeParents(proof.descriptor);
          owner.config = { ...owner.config, nativeArchitecture: proof.descriptor };
          owner.provenance = { originKind: "merged-native", merge: { descriptorSha256: proof.descriptor.sha256,
            parentIds, initialCurriculumRerun: false } };
          normalizeBrain(owner, proof);
        }
        return { storageDirectory, documentPath, selectedRootSha256: proof.selectedRootSha256,
          originalRoot: originalRoot ?? proof.selectedRootSha256, owner, original, architectureSha256: proof.descriptor.sha256 };
      };
      const origin = await stage("origin");
      let bornHost = await readMiniConnectedBirthHost(brainDirectory, origin.original, { ...options, checkDisk: bytes => checkDisk(area, bytes) })
        .catch((error: NodeJS.ErrnoException) => { if (error.code !== "ENOENT") throw error; });
      if (originOnly && !bornHost) throw new Error("This connected Mini has no retained original host history for an origin-only export.");
      if (includeHistory && bornHost) {
        const bornEngine = join(brainDirectory, MINI_CONNECTED_BIRTH_HOST_DIRECTORY, "engine");
        if (await pathExists(bornEngine)) {
          for (const [relative, path] of await savedTreeFiles(bornEngine)) {
            if (!relative.startsWith("artifacts/") && !relative.startsWith(`${MCP_TASK_DIRECTORY}/`))
              throw new Error("Connected Mini origin contains an unknown immutable host asset.");
            const target = join(origin.storageDirectory, "engine", ...relative.split("/"));
            await checkDisk(area, (await lstat(path)).size);
            await mkdir(dirname(target), { recursive: true });
            await copyFile(path, target, fsConstants.COPYFILE_EXCL);
          }
        }
      }
      const current = originOnly ? origin : await stage("current"), host = join(area, "host");
      if (current.architectureSha256 !== origin.architectureSha256)
        throw new Error("Connected Mini export did not preserve one graph across both selections.");
      if (!includeHistory) {
        const projectHost = async (item: typeof origin, target: string, activityPath?: string) => {
          // The original host ledgers may have recoverable SQLite pages. Build
          // both new books from scratch, retaining only source attribution.
          await checkDisk(area, 512 * 1024 + (activityPath ? (await lstat(activityPath)).size : 0));
          const books = { conversationLedgerPath: join(target, "conversation", "ledger.sqlite3"),
            activityLedgerPath: BrainActivityLedger.databasePath(target) };
          const ledger = await ConversationLedger.open(target, id);
          try { item.owner.conversation = ledger.integrity(); } finally { ledger.close(); }
          if (activityPath) {
            // project() can migrate its input. Give it only a disposable,
            // standalone copy, never the live or immutable original ledger.
            const input = join(dirname(item.documentPath), "activity-input");
            await snapshotSavedSqlite(activityPath, BrainActivityLedger.databasePath(input), operation);
            item.owner.activity = await BrainActivityLedger.project(input, target, id, id, () => undefined, value => value);
          } else {
            await BrainActivityLedger.replace(target, id, [], item.owner.trainingSources);
            const activity = await BrainActivityLedger.open(target, id);
            try { item.owner.activity = activity.integrity(); } finally { activity.close(); }
          }
          item.owner.originChecksum = item === origin ? originChecksumFor(item.owner) : origin.owner.originChecksum;
          const document = JSON.stringify(item.owner, null, 2);
          await checkDisk(area, Buffer.byteLength(document));
          await writeFile(item.documentPath, document, { flag: "wx", mode: 0o600 });
          return books;
        };
        bornHost = await projectHost(origin, join(area, "origin-host"), bornHost?.activityLedgerPath);
        if (!originOnly) await projectHost(current, host, BrainActivityLedger.databasePath(brainDirectory));
      } else if (!originOnly) {
        const liveEngine = join(brainDirectory, "engine"), stagedEngine = join(current.storageDirectory, "engine");
        await this.copyArtifactSnapshot(liveEngine, stagedEngine, id, operation);
        await this.copyMcpTaskSnapshot(liveEngine, stagedEngine, operation);
        for (const path of [join(brainDirectory, "conversation", "ledger.sqlite3"), BrainActivityLedger.databasePath(brainDirectory)]) {
          const info = await lstat(path);
          if (!info.isFile() || info.isSymbolicLink()) throw new Error("Connected Mini export needs its actual host ledgers.");
          await checkDisk(area, info.size);
        }
        await ConversationLedger.clone(brainDirectory, host, id, id);
        await BrainActivityLedger.clone(brainDirectory, host, id, id);
      }
      const workspace = !includeHistory || originOnly ? undefined : await snapshotLearningWorkspace(brainDirectory, join(area, "learning-workspace"), id, {
        signal: operation?.signal, checkDisk: async bytes => { await checkDisk(area, bytes); }, admitMetadata: this.teacherMetadataAdmission(operation?.signal)
      });
      const recoveryPointsDirectory = join(area, "snapshots");
      const includesRecoveryPoints = includeHistory && mode === "private-archive" && await this.copyConnectedMiniRecoveryPoints(join(brainDirectory, "snapshots"),
        recoveryPointsDirectory, id, source.descriptor.sha256, operation);
      const live = await this.readConnectedMiniLifecycleSource(id, operation?.signal);
      if (!live || !originOnly && live.selectedRootSha256 !== current.originalRoot ||
          (await readSavedMiniConnectedBirthCheckpoint(brainDirectory, id, options)).metadataSha256 !== origin.originalRoot) {
        throw new Error("Connected Mini changed its saved selection before export.");
      }
      await this.assertConnectedMiniSnapshotFences(brainDirectory, live, operation?.signal);
      if (origin.owner.originChecksum) operation?.onExportOriginChecksum?.(origin.owner.originChecksum);
      const { rootId, generation, parentId, parentIds } = current.owner.lineage;
      const lineage = { rootId, generation, ...(parentId === undefined ? {} : { parentId }), ...(parentIds === undefined ? {} : { parentIds }) };
      const profile = originOnly ? "origin-portable" : mode === "private-archive" ? mode : mode === "referenced" ? "referenced-local" : "current-portable";
      const bundle = { brain: { id, name: current.owner.name, lineage }, mode: profile,
        connectedMini: { version: 1, architectureSha256: current.architectureSha256,
          currentRootSha256: current.selectedRootSha256, originRootSha256: origin.selectedRootSha256 },
        current, origin, conversationLedgerPath: originOnly ? bornHost!.conversationLedgerPath : join(host, "conversation", "ledger.sqlite3"),
        activityLedgerPath: originOnly ? bornHost!.activityLedgerPath : BrainActivityLedger.databasePath(host),
        ...(bornHost ? { originConversationLedgerPath: bornHost.conversationLedgerPath, originActivityLedgerPath: bornHost.activityLedgerPath } : {}),
        ...(workspace ? { learningWorkspaceDirectory: join(area, "learning-workspace") } : {}),
        ...(includesRecoveryPoints ? { recoveryPointsDirectory } : {}) } as const;
      const write = (path: string, local?: { storeReference(source: string, receipt: { sha256: string; bytes: number }): Promise<void>;
        prepareLease(): Promise<void> }) => writeMiniConnectedOmniArchive(path, bundle, { ...options, checkDisk, includeRawHistory: includeHistory,
        ...(local ? { storeReference: local.storeReference } : {}),
        checkpoint: operation || local ? async progress => {
          await operation?.checkpoint({ phase: "writing", label: "Writing the verified Mini bundle", filesCompleted: progress.filesCompleted,
            filesTotal: progress.filesTotal, logicalBytesCompleted: progress.bytesCompleted, logicalBytesTotal: progress.bytesTotal });
          if (local && progress.filesCompleted === progress.filesTotal) await local.prepareLease();
        } : undefined });
      if (mode !== "referenced") await write(destination);
      else await withLocalBlobCustody(this.root, async () => {
        operation?.signal.throwIfAborted();
        const resolved = join(await realpath(dirname(resolve(destination))), basename(destination));
        const previous = await this.existingReferencedBundleHashes(resolved);
        const pins = await mkdtemp(join(this.root, ".blobs", ".mini-archive-pins-")), hashes = new Set<string>();
        let leasePrepared = false, published = false, leased = false;
        try {
          await write(resolved, {
            storeReference: async (path, receipt) => {
              if (hashes.has(receipt.sha256)) {
                await this.resolveConnectedMiniReference(receipt);
                return;
              }
              if (!await verifiedExistingBlob(join(this.root, ".blobs", receipt.sha256), receipt.sha256)) {
                await checkDisk(this.root, receipt.bytes);
                if (await this.storeFileAsBlob(path, operation) !== receipt.sha256)
                  throw new Error("Connected Mini local tensor changed during blob admission.");
              }
              await link(await this.resolveConnectedMiniReference(receipt), join(pins, receipt.sha256));
              hashes.add(receipt.sha256);
            },
            prepareLease: async () => {
              if (leasePrepared) return;
              if (!hashes.size) throw new Error("Connected Mini local archive has no admitted native blob.");
              // Until the atomic replacement succeeds either archive can be
              // the selected file. Protect both sets across that boundary.
              await this.recordReferencedBundleLease(resolved, [...previous, ...hashes]);
              leasePrepared = true;
            }
          });
          published = true;
          if (!leasePrepared) throw new Error("Connected Mini local archive lost its prepared retention lease.");
          await this.recordReferencedBundleLease(resolved, hashes);
          leased = true;
        } finally {
          // If final lease acknowledgement fails after publication, retain
          // the physical pins rather than risk making that bundle unreadable.
          if (!published || leased) await removeTreeWithRetry(pins);
        }
      });
    } finally { await removeTreeWithRetry(area); }
  }

  private async exportBundleUnlocked(
    id: string,
    destination: string,
    mode: BrainExportMode,
    operation?: BrainStorageOperationHooks
  ): Promise<void> {
    const includeHistory = operation?.includeRawHistory !== false;
    await operation?.checkpoint({
      phase: "planning",
      label: "Validating export sources and checksums"
    });
    const activityExportRoot = await mkdtemp(join(this.root, ".activity-export-"));
    try {
    const currentBrain = await this.get(id);
    const directory = this.brainDirectory(id);
    const liveEngine = join(directory, "engine");
    if (currentBrain.readiness.state !== "ready" || !await pathExists(join(liveEngine, "brain.json"))) {
      throw new Error("Finish initial learning before exporting this mind; a saved native checkpoint and its materialized origin are required.");
    }
    // Format2 requires real saved registries, including the immutable origin.
    // Refuse before cloning potentially large history; do not synthesize a
    // missing registry, rewrite an old origin, or start a model to obtain one.
    const catalogOptions = this.catalogReadOptions(operation?.signal);
    const liveMetadata = await readWholeBrainCatalogMetadata(join(liveEngine, "brain.json"), catalogOptions);
    const nativeBirth = isUltraSavedState(liveMetadata.value) && isRecord(liveMetadata.value) && liveMetadata.value.ultra_connected !== undefined
      ? await collectUltraConnectedOrigin(liveEngine, id, { ...catalogOptions, allowAncestralIdentity: true }) : undefined;
    const immutableEngine = nativeBirth?.originEngine ?? join(directory, "engine", "origin");
    const engineDirectory = mode === "origin" ? immutableEngine : liveEngine;
    if (!await pathExists(join(immutableEngine, "brain.json"))) throw new Error("A materialized immutable origin is required for export.");
    const { raw: catalogCurrentMetadataBytes, value: catalogCurrentMetadata } = await readWholeBrainCatalogMetadata(
      join(engineDirectory, "brain.json"), catalogOptions);
    const { raw: catalogOriginMetadataBytes, value: catalogOriginMetadata } = await readWholeBrainCatalogMetadata(
      join(immutableEngine, "brain.json"), catalogOptions);
    const nativeUltra = isUltraSavedState(catalogCurrentMetadata) || isUltraSavedState(catalogOriginMetadata);
    const nativeBasic = isBasicSavedState(catalogCurrentMetadata) || isBasicSavedState(catalogOriginMetadata);
    const nativeMini = isMiniArchiveState(liveMetadata.value) || isMiniArchiveState(catalogOriginMetadata);
    if (nativeBasic && (!isBasicSavedState(catalogCurrentMetadata) || !isBasicSavedState(catalogOriginMetadata) || nativeUltra)) {
      throw new Error("Basic export must preserve its actual Basic current and immutable origin MSS sources.");
    }
    if (nativeMini && (!isMiniArchiveState(liveMetadata.value) || !isMiniArchiveState(catalogOriginMetadata) || nativeBasic || nativeUltra)) {
      throw new Error("Mini export requires actual Mini current and immutable origin MSS sources.");
    }
    const nativeMss = nativeUltra || nativeBasic || nativeMini;
    const originalCapture = nativeUltra ? await collectNativeUltraArchive({
      current: { engine: engineDirectory, metadata: catalogCurrentMetadata },
      origin: { engine: immutableEngine, metadata: catalogOriginMetadata }
    }, catalogOptions, nativeBirth) : undefined;
    const projectedUltra = !includeHistory && originalCapture ? await projectUltraExportHistory(
      originalCapture, join(activityExportRoot, "history-ultra"), { ...catalogOptions, checkDisk: async bytes => {
        if (operation) await operation.checkDisk(activityExportRoot, bytes);
        else await ensureDiskReserve(activityExportRoot, bytes);
      } }) : undefined;
    const nativeCapture = projectedUltra?.capture ?? originalCapture;
    const requireNativeExportSource = (scope: "current" | "origin", name: string, source: StreamingZipSource): void => {
      if (!nativeCapture) throw new Error("Native export source has no actual selected archive.");
      const archive = nativeCapture.archives[scope], generated = archive.generatedFiles?.get(name);
      if (generated ? source.sourcePath !== undefined || source.contents !== generated.contents :
          source.contents !== undefined || !source.sourcePath || archive.files.get(name) !== source.sourcePath) {
        throw new Error("Native source changed its actual selected export inventory.");
      }
    };
    const copyNativeExportFile = async (scope: "current" | "origin", name: string, target: string): Promise<void> => {
      if (!nativeCapture) throw new Error("Native export copy has no actual selected archive.");
      const checkDisk = async (bytes: number): Promise<void> => {
        operation?.signal.throwIfAborted();
        await operation?.checkDisk(this.root, bytes);
        await ensureDiskReserve(this.root, bytes);
        operation?.signal.throwIfAborted();
      };
      // The actual archive copier forecasts physical/generated bytes and
      // rechecks external read custody after disk/admission callbacks. Do not
      // invent a physical path for generated pending-state DATA here.
      await copyUltraStateFile(nativeCapture.archives[scope], name, target, { ...catalogOptions, checkDisk });
    };
    const taskArchive = includeHistory ? await captureMcpTaskArchive({ current: engineDirectory, origin: immutableEngine },
      join(activityExportRoot, "mcp-task-capture"), this.mcpTaskOptions(operation)) : undefined;
    let embeddedMcpTasksPresent = false;
    let embeddedTeacherMediaPresent = false;
    const storedOriginBytes = await readFile(join(directory, "origin.json"));
    const storedOriginValue: unknown = JSON.parse(storedOriginBytes.toString("utf8"));
    const storedOriginChecksum = assertOriginChecksum(storedOriginValue, "The stored origin");
    const originBrain = normalizeBrain(storedOriginValue);
    const currentDocumentBytes = await readFile(this.documentPath(id));
    if (currentBrain.originChecksum !== storedOriginChecksum) {
      throw new Error("The current brain does not reference its immutable origin checksum.");
    }
    let portableBrain =
      mode === "origin"
        ? clone(storedOriginValue) as BrainDocument
        : clone(currentBrain);
    normalizeBrain(portableBrain);
    const exportedOrigin = includeHistory ? undefined : withoutHostHistory(originBrain);
    if (exportedOrigin) {
      exportedOrigin.originChecksum = originChecksumFor(exportedOrigin);
      portableBrain = withoutHostHistory(portableBrain);
    }
    const exportChecksum = exportedOrigin?.originChecksum ?? storedOriginChecksum;
    const readMiniSource = (engine: string, brainId: string) => readSavedMiniArchiveJournal({ boundaryDirectory: directory,
      metadataPath: join(engine, "brain.json"), stateDirectory: join(engine, "state") }, brainId, catalogOptions);
    const miniOrigin = nativeMini ? await readMiniSource(immutableEngine, originBrain.id) : undefined;
    const miniLive = nativeMini ? await readMiniSource(liveEngine, currentBrain.id) : undefined;
    const miniCurrent = mode === "origin" ? miniOrigin : miniLive;
    if (miniLive && miniOrigin) {
      assertMiniOmniArchitecture(miniLive, miniOrigin, currentBrain, originBrain);
      assertMiniArchiveBirth(liveMetadata.raw, catalogOriginMetadataBytes, miniLive, miniOrigin, miniArchiveClaimsBuiltOrigin(originBrain));
    }
    else { requireNoMiniRuntimeEvidence(currentBrain); requireNoMiniRuntimeEvidence(originBrain); }
    const catalogArchive = await collectWholeBrainCatalogArchive({
      current: { engineRoot: engineDirectory, metadata: catalogCurrentMetadata },
      origin: { engineRoot: immutableEngine, metadata: catalogOriginMetadata }
    }, catalogOptions);
    const activityExportBrainDirectory = join(activityExportRoot, "brain");
    let rawEpisodesPresent = false;
    let activitySummary: BrainActivityLedgerSummary;
    if (mode === "origin") {
      await BrainActivityLedger.replace(
        activityExportBrainDirectory,
        portableBrain.id,
        portableBrain.journal ?? [],
        portableBrain.trainingSources
      );
    } else if (!includeHistory) {
      // Build a new database, not a DELETE over the original pages. This keeps
      // source attribution but no journal text, WAL or recoverable free pages.
      const input = join(activityExportRoot, "activity-input");
      await snapshotSavedSqlite(BrainActivityLedger.databasePath(directory), BrainActivityLedger.databasePath(input), operation);
      await BrainActivityLedger.project(input, activityExportBrainDirectory, portableBrain.id, portableBrain.id,
        () => undefined, source => source);
    } else {
      await snapshotSavedSqlite(
        BrainActivityLedger.databasePath(directory),
        BrainActivityLedger.databasePath(activityExportBrainDirectory),
        operation
      );
    }
    const activity = await BrainActivityLedger.open(activityExportBrainDirectory, portableBrain.id);
    try {
      activitySummary = activity.integrity();
    } finally {
      activity.close();
    }
    portableBrain.activity = activitySummary;
    if (includeHistory && mode !== "origin") {
      await snapshotSavedSqlite(
        join(directory, "conversation", "ledger.sqlite3"),
        join(activityExportBrainDirectory, "conversation", "ledger.sqlite3"),
        operation
      );
    }
    const conversation = await ConversationLedger.open(activityExportBrainDirectory, portableBrain.id);
    try {
      if (includeHistory && mode === "origin") conversation.backfill(portableBrain.messages, portableBrain.traces);
      portableBrain.conversation = conversation.integrity();
    } finally {
      conversation.close();
    }
    const engineStatePath = join(engineDirectory, "brain.json");
    const engineMaterialized = true;
    const selectedPackedPath = join(engineDirectory, "packed-ternary");
    const selectedPacked =
      !nativeMss && engineMaterialized && (await pathExists(join(selectedPackedPath, "manifest.json")))
        ? await inspectPackedTernaryDirectory(selectedPackedPath, "Current")
        : undefined;
    const engineState = engineMaterialized
      ? savedEngineState((await readWholeBrainCatalogMetadata(engineStatePath, catalogOptions)).raw, miniCurrent)
      : strToU8(
          JSON.stringify(
            {
              format: "omni-engine-unmaterialized",
              brain_id: portableBrain.id,
              name: portableBrain.name
            },
            null,
            2
          )
        );
    if (engineMaterialized && !nativeMss && !selectedPacked) {
      throw new Error(
        "Materialized OmniCortex state is missing its verified packed ternary inference shards."
      );
    }
    if (engineMaterialized && !nativeMss) assertSavedInferenceSidecarReady(JSON.parse(Buffer.from(engineState).toString("utf8")));
    const corePath = join(engineDirectory, "core.safetensors");
    const plasticityPath = join(engineDirectory, "plasticity.safetensors");
    const coreExists = !nativeMss && await pathExists(corePath);
    const plasticityExists = !nativeMss && await pathExists(plasticityPath);
    const coreFallback = nativeMss || coreExists
      ? undefined
      : validEmptySafetensors("Neural core has not been materialized by the Python worker.");
    const plasticityFallback = nativeMss || plasticityExists
      ? undefined
      : validEmptySafetensors("Plastic state is represented by state/brain.json.");
    if (!nativeMss) {
    if (coreExists) await assertSafeTensorsFile(corePath, "core.safetensors");
    else assertSafeTensors(coreFallback!, "core.safetensors");
    if (plasticityExists) {
      await assertSafeTensorsFile(plasticityPath, "plastic.safetensors");
    } else assertSafeTensors(plasticityFallback!, "plastic.safetensors");
    }
    const exportedEngine = includeHistory ? engineState : projectedUltra?.current ?? withoutNativeHistory(engineState);
    const entries: Record<string, StreamingZipSource> = {
      "model-card.md": {
        name: "model-card.md",
        contents: strToU8(
          `# ${portableBrain.name}\n\nOmniCortex brain ${portableBrain.id}.\n\n` +
            `Preset: ${portableBrain.config.preset}\n\n` +
            `Memory recipe: ${portableBrain.config.memoryRecipe ?? "adaptive-retention"}\n\n` +
            (includeHistory ? "Unsanitized saved-instance export: chat, activity, action arguments and outputs, artifacts, workspace, pending replay jobs and ingestion cursors are preserved. " :
              "Raw chat and action history excluded. Conversation ledgers, chat replay jobs, tool evidence, activity journal, workspace, generated artifacts and recovery points are not included. Learned memory and other saved data may still contain private information. ") +
            `Share only with trusted recipients. ` +
            `OS-vault credentials are not included. Import starts dormant; a collision rekeys the live identity. ` +
            `Dataset continuation retains its original absolute-path/stat, content, kind/policy/epoch ` +
            `and parser bindings; relocated sources are not automatically remapped. ` +
            `Declared plugin packages, documentation, selections, semantic receipts and provenance may be included. ` +
            `External import keeps those selections dormant and never transfers credentials, approvals or grants. ` +
            `This is not an in-flight process clone.\n`
        )
      },
      "state/brain.json": {
        name: "state/brain.json",
        contents: strToU8(JSON.stringify(portableBrain, null, 2))
      },
      "state/engine.json": {
        name: "state/engine.json",
        contents: exportedEngine
      },
      "activity/ledger.sqlite3": {
        name: "activity/ledger.sqlite3",
        sourcePath: BrainActivityLedger.databasePath(activityExportBrainDirectory)
      },
      "conversation/ledger.sqlite3": {
        name: "conversation/ledger.sqlite3",
        sourcePath: join(activityExportBrainDirectory, "conversation", "ledger.sqlite3")
      },
      ...(!nativeMss ? { "tensors/core.safetensors": {
        name: "tensors/core.safetensors",
        ...(coreExists ? { sourcePath: corePath } : { contents: coreFallback })
      },
      "tensors/plastic.safetensors": {
        name: "tensors/plastic.safetensors",
        ...(plasticityExists ? { sourcePath: plasticityPath } : { contents: plasticityFallback })
      } } : {})
    };
    const currentGeometryState = JSON.parse(Buffer.from(engineState).toString("utf8")) as unknown;
    for (const [relative, sourcePath] of await savedGeometryHoldoutFiles(currentGeometryState, engineDirectory, operation?.signal)) {
      const name = `geometry/current/${relative}`;
      entries[name] = { name, sourcePath };
    }
    const includeSavedSourceBlob = async (source: TrainingSource): Promise<void> => {
      if (source.rawTextRetained || source.rawText !== undefined) rawEpisodesPresent = true;
      if (!source.blobHash || entries[`blobs/${source.blobHash}`]) return;
      if (!/^[a-f0-9]{64}$/.test(source.blobHash)) throw new Error("Saved source blob reference is invalid.");
      const blobPath = join(this.root, ".blobs", source.blobHash);
      if (await streamFileSha256(blobPath) !== source.blobHash) throw new Error("Saved source blob checksum failed.");
      const name = `blobs/${source.blobHash}`;
      entries[name] = { name, sourcePath: blobPath };
    };
    for (const source of originBrain.trainingSources) await includeSavedSourceBlob(source);
    if (includeHistory) for (const [artifactEngine, artifactBrainId, prefix] of [
      [engineDirectory, portableBrain.id, "artifacts"],
      [immutableEngine, originBrain.id, "origin/artifacts"]
    ] as const) {
      const artifactDirectory = join(artifactEngine, "artifacts");
      const artifactStore = await ArtifactIndexStore.openExisting(
        artifactDirectory,
        artifactBrainId
      );
      if (artifactStore) {
        let artifactIndex: PersistedArtifactIndex;
        try {
          artifactIndex = artifactStore.snapshot();
        } finally {
          artifactStore.close();
        }
        const artifactSnapshotDirectory = join(activityExportRoot, prefix);
        const artifactLedgerSnapshot = join(artifactSnapshotDirectory, "index.sqlite3");
        await snapshotSavedSqlite(
          ArtifactIndexStore.databasePath(artifactDirectory), artifactLedgerSnapshot, operation
        );
        const savedArtifacts = await ArtifactIndexStore.open(artifactSnapshotDirectory, artifactBrainId);
        try { artifactIndex = savedArtifacts.snapshot(); } finally { savedArtifacts.close(); }
        entries[`${prefix}/index.sqlite3`] = { name: `${prefix}/index.sqlite3`, sourcePath: artifactLedgerSnapshot };
        entries[`${prefix}/index.json`] = {
          name: `${prefix}/index.json`,
          contents: strToU8(
            serializeArtifactIndex(artifactIndex.brainId, artifactIndex.artifacts)
          )
        };
        for (const artifact of artifactIndex.artifacts) {
          const name = basename(artifact.relativePath);
          const sourcePath = join(artifactDirectory, name);
          const info = await lstat(sourcePath);
          if (
            !info.isFile() ||
            info.isSymbolicLink() ||
            info.size !== artifact.bytes ||
            await streamFileSha256(sourcePath) !== artifact.sha256
          ) {
            throw new Error(`Generated artifact failed export integrity: ${name}`);
          }
          entries[`${prefix}/files/${name}`] = {
            name: `${prefix}/files/${name}`,
            sourcePath
          };
        }
      }
    }
    if (selectedPacked) {
      for (const [name, sourcePath] of selectedPacked.files) {
        const archivePath = `packed/current/${name}`;
        entries[archivePath] = { name: archivePath, sourcePath };
      }
    }
    // Only the exported copy references the projected birth document.
    portableBrain.originChecksum = exportChecksum;
    entries["state/brain.json"] = {
      name: "state/brain.json",
      contents: strToU8(JSON.stringify(portableBrain, null, 2))
    };
    const immutableStatePath = join(immutableEngine, "brain.json");
    const immutableProvenancePath = join(immutableEngine, "provenance.json");
    const immutableStateExists = await pathExists(immutableStatePath);
    const immutableProvenanceExists = await pathExists(immutableProvenancePath);
    if (immutableProvenanceExists) {
      throw new Error("Legacy bundled foundation provenance is not supported.");
    }
    let immutableStateBytes: Buffer | undefined;
    let immutableStateMetadata: unknown;
    if (immutableStateExists) {
      const [originDirectoryInfo, stateInfo] = await Promise.all([
        lstat(immutableEngine),
        lstat(immutableStatePath)
      ]);
      if (
        !originDirectoryInfo.isDirectory() ||
        originDirectoryInfo.isSymbolicLink() ||
        !stateInfo.isFile() ||
        stateInfo.isSymbolicLink()
      ) {
        throw new Error("The immutable origin contains an unsafe filesystem link.");
      }
      const immutableMetadata = await readWholeBrainCatalogMetadata(immutableStatePath, catalogOptions);
      immutableStateBytes = immutableMetadata.raw;
      immutableStateMetadata = immutableMetadata.value;
      assertUiNeuralOriginIdentity(originBrain, immutableStateMetadata);
      if (!miniOrigin) assertNativeOmniEngineState(immutableStateMetadata, "Immutable origin");
    }
    const immutableCorePath = join(immutableEngine, "core.safetensors");
    const immutablePlasticPath = join(immutableEngine, "plasticity.safetensors");
    const immutableCoreExists = !nativeMss && await pathExists(immutableCorePath);
    const immutablePlasticExists = !nativeMss && await pathExists(immutablePlasticPath);
    if (immutableCoreExists) {
      await assertSafeTensorsFile(immutableCorePath, "origin core.safetensors");
    }
    if (immutablePlasticExists) {
      await assertSafeTensorsFile(immutablePlasticPath, "origin plastic.safetensors");
    }
    const immutablePackedPath = join(immutableEngine, "packed-ternary");
    const immutablePacked =
      !nativeMss && immutableStateExists && (await pathExists(join(immutablePackedPath, "manifest.json")))
        ? await inspectPackedTernaryDirectory(immutablePackedPath, "Origin")
        : mode === "origin"
          ? selectedPacked
          : undefined;
    if (engineMaterialized && !nativeMss && !immutablePacked) {
      throw new Error(
        "Materialized OmniCortex state is missing its verified packed ternary shards."
      );
    }
    const immutableState = immutableStateBytes
      ? savedEngineState(immutableStateBytes, miniOrigin)
      : mode === "origin"
        ? engineState
        : strToU8(
            JSON.stringify(
              {
                format: "omni-engine-unmaterialized",
                brain_id: originBrain.id,
                name: originBrain.name
              },
              null,
              2
            )
          );
    const references =
      mode === "referenced" && !nativeMss
        ? {
            currentCore: coreExists
              ? await this.storeFileAsBlob(corePath)
              : await this.storeBlob(Buffer.from(coreFallback!)),
            currentPlasticity: plasticityExists
              ? await this.storeFileAsBlob(plasticityPath)
              : await this.storeBlob(Buffer.from(plasticityFallback!)),
            originCore: immutableCoreExists
              ? await this.storeFileAsBlob(immutableCorePath)
              : coreExists
                ? await this.storeFileAsBlob(corePath)
                : await this.storeBlob(Buffer.from(coreFallback!)),
            originPlasticity: immutablePlasticExists
              ? await this.storeFileAsBlob(immutablePlasticPath)
              : plasticityExists
                ? await this.storeFileAsBlob(plasticityPath)
                : await this.storeBlob(Buffer.from(plasticityFallback!))
          }
        : undefined;
    if (references) {
      entries["tensors/core.safetensors"] = {
        name: "tensors/core.safetensors",
        contents: validEmptySafetensors(`Local content reference ${references.currentCore}`)
      };
      entries["tensors/plastic.safetensors"] = {
        name: "tensors/plastic.safetensors",
        contents: validEmptySafetensors(`Local content reference ${references.currentPlasticity}`)
      };
    }
    const exportedImmutable = includeHistory ? immutableState : projectedUltra?.origin ?? withoutNativeHistory(immutableState);
    entries["origin/state/brain.json"] = {
      name: "origin/state/brain.json",
      contents: exportedOrigin ? Buffer.from(JSON.stringify(exportedOrigin, null, 2)) : storedOriginBytes
    };
    entries["origin/state/engine.json"] = {
      name: "origin/state/engine.json",
      contents: exportedImmutable
    };
    const originGeometryEngine = immutableStateExists ? immutableEngine : engineDirectory;
    const originGeometryState = JSON.parse(Buffer.from(immutableState).toString("utf8")) as unknown;
    for (const [relative, sourcePath] of await savedGeometryHoldoutFiles(originGeometryState, originGeometryEngine, operation?.signal)) {
      const name = `geometry/origin/${relative}`;
      entries[name] = { name, sourcePath };
    }
    if (!nativeMss) {
    entries["origin/tensors/core.safetensors"] = {
      name: "origin/tensors/core.safetensors",
      ...(references
        ? {
            contents: validEmptySafetensors(`Local content reference ${references.originCore}`)
          }
        : immutableCoreExists
          ? { sourcePath: immutableCorePath }
          : coreExists
            ? { sourcePath: corePath }
            : { contents: coreFallback })
    };
    entries["origin/tensors/plastic.safetensors"] = {
      name: "origin/tensors/plastic.safetensors",
      ...(references
        ? {
            contents: validEmptySafetensors(
              `Local content reference ${references.originPlasticity}`
            )
          }
        : immutablePlasticExists
          ? { sourcePath: immutablePlasticPath }
          : plasticityExists
            ? { sourcePath: plasticityPath }
            : { contents: plasticityFallback })
    };
    }
    if (immutablePacked) {
      for (const [name, sourcePath] of immutablePacked.files) {
        const archivePath = `packed/origin/${name}`;
        entries[archivePath] = { name: archivePath, sourcePath };
      }
    }
    let packedReferences:
      | {
          current: Record<string, string>;
          origin: Record<string, string>;
        }
      | undefined;
    if (references && selectedPacked && immutablePacked) {
      packedReferences = { current: {}, origin: {} };
      for (const [scope, packed] of [
        ["current", selectedPacked],
        ["origin", immutablePacked]
      ] as const) {
        for (const [name, sourcePath] of packed.files) {
          const hash = await this.storeFileAsBlob(sourcePath);
          packedReferences[scope][name] = hash;
          const archivePath = `packed/${scope}/${name}`;
          entries[archivePath] = {
            name: archivePath,
            contents: strToU8(`Local content reference ${hash}\n`)
          };
        }
      }
    }
    const nativeReferences = nativeCapture && mode === "referenced"
      ? { current: {} as Record<string, string>, origin: {} as Record<string, string> } : undefined;
    if (nativeCapture) {
      if (nativeReferences) nativeCapture.declaration.references = nativeReferences;
      for (const source of nativeCapture.sources) {
        const match = /^native\/(current|origin)\/(.+)$/.exec(source.name);
        if (nativeReferences && match) {
          const scope = match[1] as "current" | "origin", name = match[2]!;
          requireNativeExportSource(scope, name, source);
          const staged = join(activityExportRoot, "native-reference-sources", scope, ...name.split("/"));
          await copyNativeExportFile(scope, name, staged);
          const hash = await this.storeFileAsBlob(staged);
          nativeReferences[scope][name] = hash;
          entries[source.name] = { name: source.name, contents: strToU8(`Local content reference ${hash}\n`) };
        } else entries[source.name] = source;
      }
    }
    {
      const portableActivity = new DatabaseSync(
        sqliteFilename(BrainActivityLedger.databasePath(activityExportBrainDirectory)), { readOnly: true }
      );
      try {
        // Historical source versions are saved state too, not merely the
        // latest training-source projection.
        for (const row of portableActivity.prepare(
          "SELECT payload_json FROM training_source_versions ORDER BY sequence"
        ).iterate()) {
          const source = JSON.parse(String(row.payload_json)) as TrainingSource;
          await includeSavedSourceBlob(source);
        }
      } finally {
        portableActivity.close();
      }
    }
    const currentEngineMetadata = engineMaterialized
      ? (JSON.parse(Buffer.from(engineState).toString("utf8")) as unknown)
      : undefined;
    const originEngineMetadata = Buffer.from(immutableState)
      .toString("utf8")
      .includes("omni-cortex-engine")
      ? (JSON.parse(Buffer.from(immutableState).toString("utf8")) as unknown)
      : undefined;
    if (!Buffer.from(engineState).equals(catalogCurrentMetadataBytes) || !Buffer.from(immutableState).equals(catalogOriginMetadataBytes)) {
      throw new Error("Saved catalog source metadata changed while preparing format2 export; no stale closure was archived.");
    }
    for (const source of catalogArchive.sources) entries[source.name] = source;
    for (const source of taskArchive?.sources ?? []) entries[source.name] = source;
    if (!nativeUltra && currentEngineMetadata && originEngineMetadata) {
      const connected = await collectConnectedArchive({
        instanceRoot: directory, repositoryRoot: this.root,
        scopes: [{ engine: "engine", sourceEngine: engineDirectory, metadata: currentEngineMetadata },
          { engine: "engine/origin", sourceEngine: immutableEngine, metadata: originEngineMetadata }],
        stagingDirectory: join(activityExportRoot, "connected-state"), collectSubstrate: collectSubstrateSnapshot, operation,
        catalogOptions
      });
      if (connected) {
        embeddedMcpTasksPresent = await validateEmbeddedMcpTaskSources(connected.files,
          join(activityExportRoot, "mcp-task-embedded"), this.mcpTaskOptions(operation));
        embeddedTeacherMediaPresent = await this.validateTeacherArchiveSources(connected.files, activityExportRoot, operation);
        for (const source of connectedArchiveSources(connected)) entries[source.name] = source;
      }
    }
    for (const [sourceEngine, metadata, scope, sourceBrainId, ledgerPrefix] of [
      [engineDirectory, currentEngineMetadata, "current", portableBrain.id, "conversation"],
      [immutableEngine, originEngineMetadata, "origin", originBrain.id, "origin/conversation"]
    ] as const) {
      if (!metadata) continue;
      for (const [relative, path] of await savedConceptIdViewFiles(sourceEngine)) {
        const name = `concept-views/${scope}/${relative.split("/").at(-1)}`;
        entries[name] = { name, sourcePath: path };
      }
      const joint = nativeUltra ? new Map<string, string>() : await savedJointGenerationFiles(metadata, (kind, relative) =>
        join(sourceEngine, "state", ...(kind === "joint" ? ["ingestion-joint"] : []), ...relative.split("/"))
      );
      for (const [relative, sourcePath] of joint) {
        const name = `joint/${scope}/${relative}`;
        entries[name] = { name, sourcePath };
      }
      if (!includeHistory) continue;
      const execution = await nativeExecutionFiles(sourceEngine, String((metadata as Record<string, unknown>).brain_id));
      if (nativeMini) assertMiniOmniExecutionArchive(metadata, execution);
      for (const [relative, path] of execution.files) {
        const name = `execution/${scope}/${relative}`;
        entries[name] = { name, sourcePath: path };
      }
      for (const [file, path] of await savedToolIntentFiles(sourceEngine)) {
        const name = `operational/${scope}/${file}`;
        entries[name] = { name, sourcePath: path };
      }
      for (const [relative, path] of await savedActionEvidenceFiles(sourceEngine)) {
        const name = `action-evidence/${scope}/${relative}`;
        entries[name] = { name, sourcePath: path };
      }
      for (const [relative, path] of await savedAgentOperationFiles(sourceEngine, catalogOptions)) {
        const name = `agent-data/${scope}/${relative}`;
        entries[name] = { name, sourcePath: path };
      }
      for (const [relative, path] of await savedEvolutionContinuationFiles(sourceEngine)) {
        const name = `evolution/${scope}/${relative}`;
        entries[name] = { name, sourcePath: path };
      }
      for (const [relative, path] of await savedAppObservationAuditFiles(metadata, sourceEngine, { signal: operation?.signal })) {
        const name = `app-audits/${scope}/${relative}`;
        entries[name] = { name, sourcePath: path };
      }
      const ledgerPath = join(sourceEngine, "conversation.sqlite3");
      const hasLedger = await pathExists(ledgerPath);
      assertImportedNeuralConversationHead(metadata, `Saved ${scope} state`, hasLedger);
      if (hasLedger) {
        const snapshot = join(activityExportRoot, `${scope}-neural-ledger.sqlite3`);
        await snapshotSavedSqlite(ledgerPath, snapshot, operation);
        validateNeuralConversationLedger(snapshot, sourceBrainId, metadata);
        const name = `${ledgerPrefix}/neural-ledger.sqlite3`;
        entries[name] = { name, sourcePath: snapshot };
      } else if (isRecord(metadata) && Array.isArray(metadata.pending_chat_slow_learning) &&
        metadata.pending_chat_slow_learning.length) {
        throw new Error("Pending chat replay is missing its saved neural conversation ledger.");
      }
      const workingPath = join(sourceEngine, "state", "working-memory.sqlite3");
      let snapshot: string | undefined;
      if (await pathExists(workingPath)) {
        snapshot = join(activityExportRoot, `${scope}-working-memory.sqlite3`);
        await snapshotSavedSqlite(workingPath, snapshot, operation);
        const name = `working/${scope}/working-memory.sqlite3`;
        entries[name] = { name, sourcePath: snapshot };
      }
      validateSavedWorkingPages(snapshot, metadata);
      if (nativeUltra && await pathExists(join(sourceEngine, "events.sqlite3"))) {
        const snapshot = join(activityExportRoot, `${scope}-native-events.sqlite3`);
        await snapshotSavedSqlite(join(sourceEngine, "events.sqlite3"), snapshot, operation);
        const name = `native-aux/${scope}/events.sqlite3`;
        entries[name] = { name, sourcePath: snapshot };
      }
    }
    const mainEvolutionArchive = includeHistory ? await savedEvolutionArchive(this.brainDirectory(portableBrain.id)) : undefined;
    if (mainEvolutionArchive) entries["evolution/host/archive.json"] = { name: "evolution/host/archive.json", sourcePath: mainEvolutionArchive };
    const [currentSubstrate, originSubstrate] = await Promise.all([
      nativeUltra ? undefined : collectSubstrateSnapshot(
        engineDirectory,
        "substrate/current",
        currentEngineMetadata,
        operation?.signal
      ),
      nativeUltra ? undefined : collectSubstrateSnapshot(
        immutableEngine,
        "substrate/origin",
        originEngineMetadata,
        operation?.signal
      )
    ]);
    // SQLite validation sees committed WAL pages, while ZIP streams sourcePath
    // bytes. Materialize each replay into a self-contained, stable SQLite file
    // before validation, manifest hashing, or ZIP streaming.
    const currentMutableState = nativeUltra ? undefined : await collectMutableStateSnapshot(
      engineDirectory,
      "mutable/current",
      currentEngineMetadata,
      operation?.signal,
      undefined,
      {
        destination: join(activityExportRoot, "mutable-current-replay.sqlite3"),
        ...(operation ? {
          checkDisk: async (bytes: number) => {
            await operation.checkDisk(this.root, bytes);
          }
        } : {})
      },
      catalogOptions
    );
    const originMutableState = nativeUltra ? undefined : await collectMutableStateSnapshot(
      immutableEngine,
      "mutable/origin",
      originEngineMetadata,
      operation?.signal,
      undefined,
      {
        destination: join(activityExportRoot, "mutable-origin-replay.sqlite3"),
        ...(operation ? {
          checkDisk: async (bytes: number) => {
            await operation.checkDisk(this.root, bytes);
          }
        } : {})
      },
      catalogOptions
    );
    if ((nativeBasic || nativeMini) && (!currentMutableState || !originMutableState)) {
      throw new Error("Native MSS export cannot omit either actual selected role/replay closure.");
    }
    // Content-addressed JSON must retain its exact bytes and generation
    // hashes. Validate text integrity without screening private saved content.
    await assertSubstrateSnapshotJsonText(currentSubstrate, operation?.signal);
    await assertSubstrateSnapshotJsonText(originSubstrate, operation?.signal);
    for (const snapshot of [
      currentSubstrate,
      originSubstrate,
      currentMutableState,
      originMutableState
    ]) {
      for (const source of snapshot?.sources ?? []) entries[source.name] = source;
    }
    if (nativeBasic && !includeHistory) {
      for (const scope of ["current", "origin"] as const) {
        await projectBasicHistory(entries, scope, activityExportRoot, catalogOptions, async bytes => {
          if (operation) await operation.checkDisk(activityExportRoot, bytes);
          else await ensureDiskReserve(activityExportRoot, bytes);
        });
      }
    }
    const recoveryPoints: NonNullable<OmniManifest["recoveryPoints"]> = [];
    const snapshotRoot = join(directory, "snapshots");
    const otherOwnerSnapshots = nativeMini && mode === "origin" && currentBrain.id !== originBrain.id;
    if (otherOwnerSnapshots) entries["model-card.md"]!.contents = strToU8(Buffer.from(entries["model-card.md"]!.contents!).toString("utf8") +
      "\nThis ancestor-only export excludes the descendant owner's recovery points. Export the current instance to transport them.\n");
    if (includeHistory && !otherOwnerSnapshots && await pathExists(snapshotRoot)) {
      for (const entry of await readdir(snapshotRoot, { withFileTypes: true })) {
        if (!entry.name.endsWith(".meta.json")) continue;
        if (!entry.isFile() || entry.isSymbolicLink()) throw new Error("Saved recovery-point record is unsafe.");
        const snapshotId = requireSafeId(entry.name.slice(0, -".meta.json".length), "recovery point id");
        const sourceBase = join(snapshotRoot, snapshotId);
        const stagedBase = join(activityExportRoot, "snapshots", snapshotId);
        const sourceFiles = await pathExists(sourceBase) ? await savedTreeFiles(sourceBase) : new Map<string, string>();
        sourceFiles.set("../document", `${sourceBase}.json`);
        sourceFiles.set("../summary", `${sourceBase}.meta.json`);
        for (const [relative, source] of sourceFiles) {
          const target = relative === "../document" ? `${stagedBase}.json`
            : relative === "../summary" ? `${stagedBase}.meta.json`
              : join(stagedBase, ...relative.split("/"));
          await operation?.checkDisk(this.root, (await lstat(source)).size);
          await copyMutableFileIsolated(source, target);
        }
        const checked = await validateSavedSnapshot(stagedBase, snapshotId, currentBrain.id, this.mcpTaskOptions(operation), miniLive?.descriptor.sha256);
        embeddedMcpTasksPresent ||= checked.mcpTasksPresent;
        embeddedTeacherMediaPresent ||= checked.embeddedTeacherMediaPresent;
        recoveryPoints.push({ id: snapshotId, brainId: currentBrain.id, missingPayloads: checked.missingPayloads });
        for (const relative of sourceFiles.keys()) {
          const name = relative === "../document" ? `snapshots/${snapshotId}.json`
            : relative === "../summary" ? `snapshots/${snapshotId}.meta.json`
              : `snapshots/${snapshotId}/${relative}`;
          const stagedPath = relative === "../document" ? `${stagedBase}.json`
            : relative === "../summary" ? `${stagedBase}.meta.json`
              : join(stagedBase, ...relative.split("/"));
          entries[name] = { name, sourcePath: stagedPath };
          // Historical activity can reference blobs absent from the live
          // activity generation after a restore. Preserve those references.
          if (relative === "../document") {
            for (const source of (JSON.parse(await readFile(stagedPath, "utf8")) as BrainDocument).trainingSources ?? []) {
              await includeSavedSourceBlob(source);
            }
          }
          if (relative === "activity/ledger.sqlite3") {
            const database = new DatabaseSync(sqliteFilename(stagedPath), { readOnly: true });
            try {
              for (const row of database.prepare("SELECT payload_json FROM training_source_versions ORDER BY sequence").iterate()) {
                await includeSavedSourceBlob(JSON.parse(String(row.payload_json)) as TrainingSource);
              }
            } finally { database.close(); }
          }
        }
      }
    }
    const missingHistory = recoveryPoints.filter((snapshot) => snapshot.missingPayloads.length);
    if (missingHistory.length) {
      const modelCard = Buffer.from(entries["model-card.md"]!.contents!).toString("utf8");
      entries["model-card.md"]!.contents = strToU8(modelCard + "\nAlready-missing historical recovery payloads (records retained, not claimed restorable):\n" +
        missingHistory.map((snapshot) => `${snapshot.id}: ${snapshot.missingPayloads.join(", ")}`).join("\n") + "\n");
    }
    const learningWorkspace = includeHistory ? await snapshotLearningWorkspace(directory, join(activityExportRoot, "learning-workspace"), id, {
      signal: operation?.signal, checkDisk: async bytes => { await operation?.checkDisk(this.root, bytes); },
      admitMetadata: this.teacherMetadataAdmission(operation?.signal)
    }) : undefined;
    if (learningWorkspace) for (const [relative, sourcePath] of learningWorkspace.files) {
      const name = `learning-workspace/${relative}`; entries[name] = { name, sourcePath };
    }
    const pluginExport = await this.pluginPortability?.exportBrain(
      id, mode, join(activityExportRoot, "plugins")
    );
    if (pluginExport) {
      for (const [relative, sourcePath] of pluginExport.files) {
        const name = `plugins/${relative}`;
        assertAllowedBundlePath(name);
        entries[name] = { name, sourcePath };
      }
    }
    const fileRecords: Record<string, { sha256: string; bytes: number }> = {};
    const stagedSourceRoot = join(activityExportRoot, "sources");
    for (const [path, source] of Object.entries(entries)) {
      operation?.signal.throwIfAborted();
      // Referenced native entries are already actor-copied and blobbed above;
      // preserve their reference placeholders. Every other native entry,
      // including generated DATA, must use the actual archive copy boundary
      // before any generic contents/path handling.
      const native = nativeCapture && !nativeReferences ? /^native\/(current|origin)\/(.+)$/.exec(path) : null;
      if (native && nativeCapture) {
        const scope = native[1] as "current" | "origin", name = native[2]!;
        requireNativeExportSource(scope, name, source);
        const staged = join(stagedSourceRoot, ...path.split("/"));
        await copyNativeExportFile(scope, name, staged);
        entries[path] = { name: source.name, sourcePath: staged };
        fileRecords[path] = { sha256: await streamFileSha256(staged), bytes: (await lstat(staged)).size };
      } else if (source.contents) {
        fileRecords[path] = {
          sha256: sha256(Buffer.from(source.contents)),
          bytes: source.contents.byteLength
        };
      } else if (source.sourcePath) {
        const info = await lstat(source.sourcePath);
        if (!info.isFile() || info.isSymbolicLink()) {
          throw new Error(`Bundle source ${path} is not a regular file.`);
        }
        // Streaming must read the same bytes that the manifest hashes. A
        // private reflink/byte copy pins mutable tensor mirrors and pointers
        // while preserving the content-addressed generation unchanged.
        if (!source.sourcePath.startsWith(`${activityExportRoot}/`)) {
          await operation?.checkDisk(this.root, info.size);
          await ensureDiskReserve(this.root, info.size);
          const staged = join(stagedSourceRoot, ...path.split("/"));
          await copyMutableFileIsolated(source.sourcePath, staged);
          source.sourcePath = staged;
        }
        fileRecords[path] = {
          sha256: await streamFileSha256(source.sourcePath),
          bytes: (await lstat(source.sourcePath)).size
        };
      } else throw new Error(`Bundle source ${path} is empty.`);
      const expectedCatalog = catalogArchive.files.get(path), observed = fileRecords[path]!;
      if (expectedCatalog && (observed.sha256 !== expectedCatalog.sha256 || observed.bytes !== expectedCatalog.bytes)) {
        throw new Error("Saved whole-brain catalog changed during export staging; no archive was published.");
      }
      const expectedTask = taskArchive?.files.get(path);
      if (expectedTask && (observed.sha256 !== expectedTask.sha256 || observed.bytes !== expectedTask.bytes)) throw new Error("MCP task capture changed during archive staging; no archive was published.");
      if (path === "native-birth/ultra-connected-origin.json" && nativeCapture?.declaration.immutableBirth?.markerSha256 !== observed.sha256) throw new Error("Native immutable birth marker changed during export staging.");
    }
    if (!Buffer.from(await readFile(join(directory, "origin.json"))).equals(storedOriginBytes) ||
      (mode !== "origin" && !Buffer.from(await readFile(this.documentPath(id))).equals(currentDocumentBytes)) ||
      (engineMaterialized && !(await readWholeBrainCatalogMetadata(engineStatePath, catalogOptions)).raw.equals(Buffer.from(engineState))) ||
      (immutableStateBytes && !(await readWholeBrainCatalogMetadata(immutableStatePath, catalogOptions)).raw.equals(immutableStateBytes))) {
      throw new Error("Saved instance changed during export; retry after its checkpoint finishes.");
    }
    if (miniCurrent && miniOrigin) {
      for (const [scope, bytes, proof] of [["current", exportedEngine, miniCurrent], ["origin", exportedImmutable, miniOrigin]] as const) {
        const metadataPath = join(stagedSourceRoot, `mini-${scope}.json`);
        await atomicWrite(metadataPath, Buffer.from(bytes));
        const checked = await readSavedMiniRuntimeShapeFromPaths({ boundaryDirectory: activityExportRoot, metadataPath,
          stateDirectory: join(stagedSourceRoot, "mutable", scope) }, proof.brainId, catalogOptions);
        if (checked.metadataSha256 !== (includeHistory ? proof.metadataSha256 : sha256(Buffer.from(bytes))) ||
            checked.stateGeneration !== proof.stateGeneration || checked.parameterChecksum !== proof.parameterChecksum) {
          throw new Error("Mini archive changed its native selection during independent byte staging.");
        }
      }
    }
    if (nativeCapture) {
      for (const [scope, bytes, owner] of [["current", exportedEngine, portableBrain.id], ["origin", exportedImmutable, originBrain.id]] as const) {
        const root = join(stagedSourceRoot, "native", scope);
        if (nativeReferences) {
          // Check the exact content-addressed bytes the reference archive
          // will resolve, not a second observation of the mutable source.
          // This is a private, never-loaded validation view; native Store
          // invariants still forbid shared mutable hardlinks.
          for (const [relative, hash] of Object.entries(nativeReferences[scope])) {
            if (!safeUltraStatePath(relative)) throw new Error("Native reference validation contains an unowned path.");
            const source = join(this.root, ".blobs", hash), size = (await lstat(source)).size;
            if (operation) await operation.checkDisk(this.root, size); else await ensureDiskReserve(this.root, size);
            await copyMutableFileIsolated(source, join(root, ...relative.split("/")), { expectedSha256: hash });
          }
        }
        await atomicWrite(join(root, "brain.json"), Buffer.from(bytes));
        const checked = await collectUltraStateFiles(root, owner, { ...catalogOptions, pendingMediaData: undefined });
        const expectedNames = [...ultraStateFileNames(nativeCapture.archives[scope])];
        const checkedNames = new Set(ultraStateFileNames(checked));
        if (checkedNames.size !== expectedNames.length || expectedNames.some(name => !checkedNames.has(name))) {
          throw new Error("Native export closure changed during its independent byte staging.");
        }
      }
    }
    const teacherMediaPresent = await this.validateTeacherArchiveSources(Object.entries(entries), activityExportRoot, operation) || embeddedTeacherMediaPresent;
    const manifest: OmniManifest = {
      format: BUNDLE_FORMAT,
      formatVersion: BUNDLE_VERSION,
      requiredFeatures: [...OMNI_BUNDLE_REQUIRED_FEATURES, ...(nativeCapture ? [ULTRA_COMPLETE_PARENT_REQUIRED_FEATURE] : []),
        ...(nativeBasic ? [BASIC_NATIVE_MSS_REQUIRED_FEATURE] : []),
        ...(nativeMini ? [MINI_NATIVE_MSS_REQUIRED_FEATURE] : []),
        ...(hasPassiveNativeExecutionHistory(Object.keys(entries)) ? [PASSIVE_EXECUTION_HISTORY_REQUIRED_FEATURE] : []),
        ...(embeddedMcpTasksPresent || hasMcpTaskArchivePayload(Object.keys(entries)) ? [MCP_TASK_CUSTODY_REQUIRED_FEATURE] : []),
        ...(teacherMediaPresent ? [API_TEACHER_MEDIA_REQUIRED_FEATURE] : []),
        ...(Object.keys(entries).some(name => name.startsWith("agent-data/") || /\/engine\/agent-(?:operations|observations)\//.test(name))
          ? [AGENT_OPERATION_DATA_REQUIRED_FEATURE] : [])],
      releaseFormat: STABLE_RELEASE_FORMAT,
      architecture: "OmniCortex",
      architectureSchemaVersion: portableBrain.schemaVersion,
      exportedAt: new Date().toISOString(),
      brain: {
        id: portableBrain.id,
        name: portableBrain.name,
        lineage: portableBrain.lineage
      },
      mode:
        mode === "origin"
          ? "origin-portable"
          : mode === "private-archive"
            ? "private-archive"
            : mode === "referenced"
              ? "referenced-local"
              : "current-portable",
      engineMaterialized,
      memoryRecipe: portableBrain.config.memoryRecipe ?? "adaptive-retention",
      rawEpisodesPresent,
      quantization: nativeCapture ? "native-ultra26" : nativeBasic ? "native-basic-radix3-g128-f16" : nativeMini ? MINI_OMNI_QUANTIZATION : "ternary-effective",
      ...(nativeCapture ? { nativeUltra: nativeCapture.declaration } : {}),
      conversationProjection: {
        historyIncluded: includeHistory,
        omittedLedgerRows: includeHistory ? 0 : Number((currentEngineMetadata as { conversation?: { totalEntries?: number } })?.conversation?.totalEntries ?? 0),
        omittedPendingReplayJobs: includeHistory ? 0 : ((currentEngineMetadata as { pending_chat_slow_learning?: unknown[] })?.pending_chat_slow_learning?.length ?? 0)
      },
      packedTernary:
        selectedPacked && immutablePacked
          ? {
              format: "omni-packed-ternary",
              formatVersion: Math.max(selectedPacked.formatVersion, immutablePacked.formatVersion) as 1 | 2,
              currentManifestSha256: selectedPacked.manifestSha256,
              originManifestSha256: immutablePacked.manifestSha256,
              currentTensorCount: selectedPacked.tensorCount,
              originTensorCount: immutablePacked.tensorCount,
              references: packedReferences
            }
          : undefined,
      secretRedaction: {
        version: 1,
        replacements: 0
      },
      savedInstance: { version: 1, content: "unsanitized" },
      recoveryPoints,
      ...(pluginExport ? { pluginPortability: pluginExport.declaration } : {}),
      licenseLedger: {
        application: "PolyForm-Noncommercial-1.0.0-or-commercial-license",
        sourceCount: activitySummary.trainingSourceCount,
        sourceLedger: "activity/ledger.sqlite3",
        sources: []
      },
      references,
      files: fileRecords
    };
    operation?.onExportOriginChecksum?.(exportChecksum);
    const manifestContents = strToU8(JSON.stringify(manifest, null, 2));
    entries["manifest.json"] = {
      name: "manifest.json",
      contents: manifestContents
    };
    const checksumRecords = {
      ...fileRecords,
      "manifest.json": {
        sha256: sha256(Buffer.from(manifestContents)),
        bytes: manifestContents.byteLength
      }
    };
    entries["checksums.sha256"] = {
      name: "checksums.sha256",
      contents: strToU8(
        Object.entries(checksumRecords)
          .map(([path, descriptor]) => `${descriptor.sha256}  ${path}`)
          .sort()
          .join("\n") + "\n"
      )
    };
    await writeStreamingZip(
      destination,
      Object.values(entries).sort((left, right) => left.name.localeCompare(right.name)),
      {
        signal: operation?.signal,
        admitMetadata: this.teacherMetadataAdmission(operation?.signal),
        checkDisk: operation
          ? (path, bytes) => operation.checkDisk(path, bytes)
          : undefined,
        checkpoint: operation
          ? (progress) => operation.checkpoint({
              phase: "writing",
              label:
                mode === "referenced"
                  ? "Writing verified local-reference archive"
                  : mode === "private-archive"
                    ? "Writing verified private archive"
                    : "Writing verified portable archive",
              filesCompleted: progress.filesCompleted,
              filesTotal: progress.filesTotal,
              logicalBytesCompleted: progress.bytesCompleted,
              logicalBytesTotal: progress.bytesTotal,
              physicalBytesAdded: progress.bytesCompleted,
              sharedBytes: 0
            })
          : undefined
      }
    );
    if (mode === "referenced" && (references || nativeReferences)) {
      await this.recordReferencedBundleLease(destination, [
        ...Object.values(references ?? {}),
        ...Object.values(packedReferences?.current ?? {}),
        ...Object.values(packedReferences?.origin ?? {}),
        ...Object.values(nativeReferences?.current ?? {}),
        ...Object.values(nativeReferences?.origin ?? {})
      ]);
    }
    } finally {
      await removeTreeWithRetry(activityExportRoot);
    }
  }

  async importBundle(
    path: string,
    options: { initializing?: boolean } = {},
    operation?: BrainStorageOperationHooks
  ): Promise<BrainDocument> {
    await this.initialize();
    const info = await lstat(path);
    if (!info.isFile() || info.isSymbolicLink()) {
      throw new Error("The selected .omni bundle is not a regular file.");
    }
    const extracted = await extractStreamingZip(
      path,
      join(this.root, ".imports"),
      {
        signal: operation?.signal,
        admitMetadata: this.teacherMetadataAdmission(operation?.signal),
        inspectBrain: (inventory, read) => this.inspectBrainMetadata(inventory, read, options.initializing),
        checkDisk: operation
          ? (directory, bytes) => operation.checkDisk(directory, bytes)
          : undefined,
        checkpoint: operation
          ? (progress) => operation.checkpoint({
              phase: "extracting",
              label: "Extracting and validating portable archive",
              filesCompleted: progress.filesCompleted,
              filesTotal: progress.filesTotal,
              logicalBytesCompleted: progress.bytesCompleted,
              logicalBytesTotal: progress.bytesTotal,
              physicalBytesAdded: progress.bytesCompleted,
              sharedBytes: 0
            })
          : undefined
      }
    );
    try {
      return await this.importExtractedBundle(
        extracted,
        basename(path),
        options,
        operation
      );
    } finally {
      await removeTreeWithRetry(extracted.root);
    }
  }

  async importBundleBuffer(
    contents: Buffer,
    sourceLabel = "download.omni",
    options: { initializing?: boolean } = {},
    operation?: BrainStorageOperationHooks
  ): Promise<BrainDocument> {
    await this.initialize();
    const temporary = await mkdtemp(join(this.root, ".omni-buffer-"));
    const bundlePath = join(temporary, "buffer.omni");
    try {
      await writeFile(bundlePath, contents, { flag: "wx", mode: 0o600 });
      const extracted = await extractStreamingZip(
        bundlePath,
        join(this.root, ".imports"),
        {
          signal: operation?.signal,
          admitMetadata: this.teacherMetadataAdmission(operation?.signal),
          inspectBrain: (inventory, read) => this.inspectBrainMetadata(inventory, read, options.initializing),
          checkDisk: operation
            ? (directory, bytes) => operation.checkDisk(directory, bytes)
            : undefined,
          checkpoint: operation
            ? (progress) => operation.checkpoint({
                phase: "extracting",
                label: "Extracting and validating portable archive",
                filesCompleted: progress.filesCompleted,
                filesTotal: progress.filesTotal,
                logicalBytesCompleted: progress.bytesCompleted,
                logicalBytesTotal: progress.bytesTotal,
                physicalBytesAdded: progress.bytesCompleted,
                sharedBytes: 0
              })
            : undefined
        }
      );
      try {
        return await this.importExtractedBundle(
          extracted,
          sourceLabel,
          options,
          operation
        );
      } finally {
        await removeTreeWithRetry(extracted.root);
      }
    } finally {
      await removeTreeWithRetry(temporary);
    }
  }

  private async importConnectedMiniBundle(archive: ExtractedZipArchive, operation?: BrainStorageOperationHooks, localReference = false): Promise<BrainDocument> {
    const options = this.catalogReadOptions(operation?.signal);
    const bundle = localReference ? await withLocalBlobCustody(this.root, () => validateMiniConnectedOmniArchive(archive, {
      ...options, resolveReference: receipt => this.resolveConnectedMiniReference(receipt),
      checkDisk: async (directory, bytes) => {
        if (operation) await operation.checkDisk(directory, bytes); else await ensureDiskReserve(directory, bytes);
      }
    })) : await validateMiniConnectedOmniArchive(archive, options);
    const id = requireSafeId(bundle.manifest.brain.id), binding = bundle.manifest.connectedMini;
    const checkDisk = async (bytes: number) => {
      if (operation) await operation.checkDisk(this.root, bytes); else await ensureDiskReserve(this.root, bytes);
    };
    const current = await readSavedMiniConnectedSource(bundle.current.storageDirectory, id, { ...options, inspectSuspended: true });
    const origin = await readSavedMiniConnectedSource(bundle.origin.storageDirectory, id, options);
    if (current.descriptor.sha256 !== binding.architectureSha256 || origin.descriptor.sha256 !== current.descriptor.sha256 ||
      current.selectedRootSha256 !== binding.currentRootSha256 || origin.selectedRootSha256 !== binding.originRootSha256) {
      throw new Error("Connected Mini archive did not preserve both exact saved selections.");
    }
    await this.assertConnectedMiniSnapshotFences(bundle.current.storageDirectory, current, operation?.signal);
    await this.assertConnectedMiniSnapshotFences(bundle.origin.storageDirectory, origin, operation?.signal);
    const pause = current.suspendedCheckpointId ? await this.connectedMiniPauseForRecovery(bundle.current.storageDirectory, current, options, true) : undefined;
    const [currentDocument, originDocument] = await Promise.all([
      readWholeBrainCatalogMetadata(bundle.current.documentPath, options),
      readWholeBrainCatalogMetadata(bundle.origin.documentPath, options)
    ]);
    if (sha256(currentDocument.raw) !== bundle.manifest.files["state/brain.json"]?.sha256 ||
      sha256(originDocument.raw) !== bundle.manifest.files["origin/state/brain.json"]?.sha256) {
      throw new Error("Connected Mini archive document changed after its file-table verification.");
    }
    const imported = normalizeBrain(currentDocument.value, current), born = normalizeBrain(originDocument.value, origin);
    if (imported.id !== id || born.id !== id || imported.name !== bundle.manifest.brain.name || imported.readiness.state !== "ready" || born.readiness.state !== "ready")
      throw new Error("Connected Mini archive changed its actual saved outer identity.");
    const ledgers = [bundle.conversationLedgerPath, bundle.activityLedgerPath];
    for (const ledger of ledgers) await this.verifyConnectedMiniStandaloneLedger(ledger, id);
    const originLedgers = bundle.originConversationLedgerPath && bundle.originActivityLedgerPath
      ? [bundle.originConversationLedgerPath, bundle.originActivityLedgerPath] as const : undefined;
    if (originLedgers) for (const ledger of originLedgers) await this.verifyConnectedMiniStandaloneLedger(ledger, id);
    const workspace = bundle.learningWorkspaceDirectory ? await learningWorkspaceArchive(bundle.learningWorkspaceDirectory, id) : undefined;

    return withBrainWrite(this, id, async () => {
      const directory = this.brainDirectory(id);
      const area = await mkdtemp(join(this.root, ".connected-mini-import-"));
      let custody: BrainCloneHandle | undefined, policyInstalled = false;
      try {
        try { custody = await this.cloneCustody.beginImport(id, id); }
        catch (error) {
          if (!(error instanceof BrainCloneTargetExistsError)) throw error;
          if (bundle.hasRegisteredNapEvidence || current.napEvaluationRegistered || origin.napEvaluationRegistered)
            throw new Error("Connected Mini archives with registered Nap evidence need their original unused identity. The installed brain was not overwritten.");
          if (pause || bundle.hasPausedRecoveryPoints)
            throw new Error("A Connected Mini archive with a paused turn or Recovery Point needs its original unused identity. The installed brain was not overwritten.");
          if (!this.miniConnectedIdentityStager) throw new Error("A brain with this connected Mini identity already exists. It was not overwritten.");
          if (!originLedgers || imported.originChecksum !== assertOriginChecksum(originDocument.value, "The connected Mini archived origin"))
            throw new Error("Connected Mini collision import needs its complete matching original birth and immutable host books.");
          const ledgerPair = ([conversationLedgerPath, activityLedgerPath]: readonly [string, string]) => ({ conversationLedgerPath, activityLedgerPath });
          const ledgerReceipt = (a: string, b: string) => [bundle.manifest.files[a]!.sha256, bundle.manifest.files[b]!.sha256] as const;
          const assetReceipt = (scope: "current" | "origin") => (path: string) => bundle.manifest.files[`connected-mini/${scope}/${id}/engine/${path}`];
          return await this.installFreshConnectedMini({ descriptor: current.descriptor, workspace,
            ...(bundle.recoveryPointsDirectory ? { recoveryPoints: { directory: bundle.recoveryPointsDirectory, files: bundle.manifest.files } } : {}),
            current: { directory: bundle.current.storageDirectory, document: imported, rootSha256: binding.currentRootSha256,
              ledgers: ledgerPair([ledgers[0]!, ledgers[1]!]), ledgerSha256: ledgerReceipt("conversation/ledger.sqlite3", "activity/ledger.sqlite3"),
              assetReceipt: assetReceipt("current") },
            origin: { directory: bundle.origin.storageDirectory, document: born, rootSha256: binding.originRootSha256,
              ledgers: ledgerPair(originLedgers), ledgerSha256: ledgerReceipt("origin/conversation/ledger.sqlite3", "origin/activity/ledger.sqlite3"),
              assetReceipt: assetReceipt("origin") },
            requireCurrent: async () => {
              for (const [scope, document, expected] of [["current", currentDocument, binding.currentRootSha256],
                ["origin", originDocument, binding.originRootSha256]] as const) {
                await readWholeBrainCatalogMetadata(bundle[scope].documentPath, options, { bytes: document.raw.length, sha256: sha256(document.raw) });
                if (await this.hashConnectedMiniSnapshotFile(join(bundle[scope].storageDirectory, "engine", "brain.json"), operation?.signal) !== expected)
                  throw new Error("Connected Mini archive changed a selected original Root during collision import.");
                await this.assertConnectedMiniSnapshotFences(bundle[scope].storageDirectory, { brainId: id, descriptor: current.descriptor }, operation?.signal);
              }
            }
          }, "import", operation);
        }
        const copy = async (scope: "current" | "origin") => {
          const parent = join(area, scope), staged = join(parent, id);
          await mkdir(parent, { mode: 0o700 });
          const archiveEngine = join(bundle[scope].storageDirectory, "engine"), engine = join(staged, "engine");
          const proof = scope === "current" && pause ? await stageSavedMiniConnectedPausedRecovery(bundle.current.storageDirectory, id, staged,
            pause.selector, { ...options, checkDisk }) : await stageSavedMiniConnectedCheckpoint(bundle[scope].storageDirectory, id, staged, { ...options, checkDisk });
          if (proof.metadataSha256 !== (scope === "current" ? binding.currentRootSha256 : binding.originRootSha256)) throw new Error("Connected Mini archive changed during staging.");
          if (scope === "current" || originLedgers) {
            const artifacts = ArtifactIndexStore.databasePath(join(archiveEngine, "artifacts"));
            if (await pathExists(artifacts)) await this.verifyConnectedMiniStandaloneLedger(artifacts, id);
            await this.copyArtifactSnapshot(archiveEngine, engine, id, operation);
            await this.copyMcpTaskSnapshot(archiveEngine, engine, operation);
          }
          const declared = [...(await savedTreeFiles(archiveEngine)).keys()].sort();
          if (canonicalJson(declared) !== canonicalJson([...(await savedTreeFiles(engine)).keys()].sort()))
            throw new Error("Connected Mini archive contains files outside its exact selected native and host artifact closure.");
          return engine;
        };
        const currentEngine = await copy("current"), originEngine = await copy("origin");
        for (const [relative, path] of await savedTreeFiles(originEngine)) {
          operation?.signal.throwIfAborted();
          if (relative.startsWith("artifacts/") || relative.startsWith(`${MCP_TASK_DIRECTORY}/`)) continue;
          const target = join(currentEngine, ...(relative === "brain.json" ? ["mini-connected-origin.json"] : relative.split("/")));
          if (await pathExists(target)) {
            if (await fileSha256(target) !== await fileSha256(path)) throw new Error("Connected Mini archive has different bytes at a shared native path.");
          } else {
            await checkDisk((await lstat(path)).size);
            await mkdir(dirname(target), { recursive: true });
            await copyFile(path, target, fsConstants.COPYFILE_EXCL);
          }
        }
        if ((await readSavedMiniConnectedBirthCheckpoint(dirname(currentEngine), id, options)).metadataSha256 !== binding.originRootSha256)
          throw new Error("Connected Mini archive is missing its actual immutable origin.");
        await custody.validate();
        await rename(currentEngine, join(directory, "engine"));
        for (const [source, target, relative] of [[ledgers[0]!, join(directory, "conversation", "ledger.sqlite3"), "conversation/ledger.sqlite3"],
          [ledgers[1]!, BrainActivityLedger.databasePath(directory), "activity/ledger.sqlite3"]] as const) {
          await checkDisk((await lstat(source)).size);
          await mkdir(dirname(target), { recursive: true });
          await copyFile(source, target, fsConstants.COPYFILE_EXCL);
          if (await fileSha256(target) !== bundle.manifest.files[relative]?.sha256) throw new Error("Connected Mini archive changed its durable host ledger.");
        }
        if (workspace) await adoptLearningWorkspace(workspace, directory, id, { signal: operation?.signal, checkDisk,
          admitMetadata: this.teacherMetadataAdmission(operation?.signal) });
        const selected = await readSavedMiniConnectedSource(directory, id, { ...options, inspectSuspended: true });
        if (selected.selectedRootSha256 !== current.selectedRootSha256 || selected.suspendedCheckpointId !== current.suspendedCheckpointId)
          throw new Error("Connected Mini import lost its exact saved selection.");
        await this.assertConnectedMiniSnapshotFences(directory, selected, operation?.signal);
        await this.assertConnectedMiniSnapshotFences(bundle.origin.storageDirectory, origin, operation?.signal);
        imported.config.idleCognition = false;
        imported.toolPermissions = DEFAULT_TOOL_PERMISSIONS.map(permission => ({ ...permission, level: "off" }));
        await checkDisk(originDocument.raw.length);
        await atomicWrite(join(directory, "origin.json"), originDocument.raw);
        if (originLedgers) {
          const originalHost = join(directory, MINI_CONNECTED_BIRTH_HOST_DIRECTORY);
          for (const [source, name] of [[originLedgers[0], "conversation/ledger.sqlite3"], [originLedgers[1], "activity/ledger.sqlite3"]] as const) {
            const target = join(originalHost, ...name.split("/"));
            await checkDisk((await lstat(source)).size);
            await mkdir(dirname(target), { recursive: true });
            await copyFile(source, target, fsConstants.COPYFILE_EXCL);
            if (await fileSha256(target) !== bundle.manifest.files[`origin/${name}`]?.sha256)
              throw new Error("Connected Mini import changed its immutable original host ledger.");
          }
          for (const name of ["artifacts", MCP_TASK_DIRECTORY]) if (await pathExists(join(originEngine, name))) {
            await mkdir(join(originalHost, "engine"), { recursive: true });
            await rename(join(originEngine, name), join(originalHost, "engine", name));
          }
          await readMiniConnectedBirthHost(directory, born, { ...options, checkDisk });
        }
        if (bundle.recoveryPointsDirectory && !await this.copyConnectedMiniRecoveryPoints(bundle.recoveryPointsDirectory, join(directory, "snapshots"),
            id, selected.descriptor.sha256, operation, bundle.manifest.files)) {
          throw new Error("Connected Mini private archive lost its declared Recovery Points.");
        }
        const document = JSON.stringify(imported, null, 2);
        await checkDisk(Buffer.byteLength(document));
        operation?.signal.throwIfAborted();
        await custody.validate();
        await this.toolPermissionStore.replaceIdentity(id, imported.toolPermissions); policyInstalled = true;
        await custody.expectPublication(sha256(document));
        await atomicWrite(this.documentPath(id), document);
        await custody.complete();
        const result = await this.get(id);
        await this.observeCommittedBrain(result);
        return result;
      } catch (error) {
        if (custody) {
          await custody.writerUnwound();
          const disposition = await custody.abort();
          if (disposition.state === "published") return this.get(id);
          if (disposition.state === "removed" && policyInstalled) await this.toolPermissionStore.removeIdentity(id);
        }
        throw error;
      } finally { await removeTreeWithRetry(area); }
    }, operation?.signal);
  }

  /** Read only the identity documents and file tables, never the model or
   * history. Bind every subsequent streamed member to this inspected view. */
  private async inspectBrainMetadata(inventory: ReadonlyMap<string, number>, read: (name: string) => Promise<Buffer>,
    initializing?: boolean): Promise<ReadonlyMap<string, string>> {
    if (!inventory.has("manifest.json")) throw new Error("manifest.json is missing or invalid.");
    const raw = await read("manifest.json");
    const { manifestValue, bundleVersion, connectedMini } = archiveHeader(raw, initializing);
    if (connectedMini) return inspectMiniConnectedOmniMetadata(raw, inventory, read);
    const names = new Set(inventory.keys());
    const { nativeUltra, nativeBasic, nativeMini, packedDeclaration } =
      this.validateArchiveDeclarations(manifestValue, bundleVersion, names);
    const table = await read("checksums.sha256");
    const checksums = parseChecksumFile(new TextDecoder("utf-8", { fatal: true }).decode(table));
    this.validateArchiveReceipts(manifestValue, names, checksums, name => inventory.get(name));
    if (sha256(raw) !== checksums.get("manifest.json")) throw new Error("Checksum validation failed for manifest.json.");
    checksums.set("checksums.sha256", sha256(table));

    const metadata = async (path: string) => {
      const bytes = await read(path);
      if (sha256(bytes) !== checksums.get(path)) throw new Error(`Checksum validation failed for ${path}.`);
      return archiveRecord(bytes, path);
    };
    const identity = manifestValue.brain;
    if (!isRecord(identity) || typeof identity.id !== "string" || !SAFE_ID.test(identity.id) ||
        typeof identity.name !== "string" || !identity.name.trim())
      throw new Error("The .omni manifest has an invalid brain identity.");
    let originChecksum: unknown;
    for (const scope of ["current", "origin"] as const) {
      const prefix = scope === "current" ? "state" : "origin/state";
      const brain = await metadata(`${prefix}/brain.json`);
      if (brain.schemaVersion !== BRAIN_SCHEMA_VERSION || brain.releaseFormat !== STABLE_RELEASE_FORMAT ||
          typeof brain.id !== "string" || !SAFE_ID.test(brain.id) || typeof brain.name !== "string" || !brain.name.trim() ||
          !isRecord(brain.config)) throw new Error(`Invalid ${scope} brain identity or incompatible architecture schema.`);
      if (scope === "current") {
        if (brain.id !== identity.id || brain.name !== identity.name ||
            identity.lineage !== undefined && !isDeepStrictEqual(brain.lineage, identity.lineage))
          throw new Error("The current brain identity does not match the .omni manifest.");
        originChecksum = brain.originChecksum;
      } else if (originChecksum !== assertOriginChecksum(brain, "The bundled origin")) {
        throw new Error("The bundled brain does not reference its immutable origin checksum.");
      }
      const engine = await metadata(`${prefix}/engine.json`);
      // A fork keeps its ancestor's immutable identity, not the live owner's.
      if (engine.brain_id !== brain.id) throw new Error(`The ${scope} engine identity differs from its brain document.`);
      if (engine.schema_version !== 1 || engine.format !== "omni-cortex-engine" || engine.release_format !== STABLE_RELEASE_FORMAT)
        throw new Error("Materialized engine state is invalid or belongs to the beta format.");
      if (scope === "origin") assertUiNeuralOriginIdentity({ id: brain.id, name: brain.name }, engine);
      if (nativeMini !== isMiniArchiveState(engine))
        throw new Error("The archive's current/origin Mini state differs from its explicit native MSS feature.");
      if (nativeUltra !== isUltraSavedState(engine))
        throw new Error("The archive's current/origin format differs from its explicit native feature declaration.");
      if (nativeBasic !== isBasicSavedState(engine))
        throw new Error("The archive's current/origin Basic state differs from its explicit native MSS feature.");
      if (nativeMini) assertGroundUpOmniEngineState(engine, `${scope} .omni state`);
      else assertNativeOmniEngineState(engine, `${scope} .omni state`);
      if (packedDeclaration) {
        const path = `packed/${scope}/manifest.json`;
        const expected = scope === "current" ? packedDeclaration.currentManifestSha256 : packedDeclaration.originManifestSha256;
        if (!names.has(path) || !names.has(`packed/${scope}/manifest.sha256`) ||
            (packedDeclaration.references?.[scope]["manifest.json"] ?? checksums.get(path)) !== expected)
          throw new Error("Packed ternary bundle metadata does not match its manifest.");
      }
    }
    return checksums;
  }

  /** Validate declarations both against the ZIP directory before extraction
   * and against the private files before importing. Neither pass resolves
   * local references or invokes a plugin, worker or installation hook. */
  private validateArchiveDeclarations(manifestValue: Record<string, unknown>, bundleVersion: 1 | 2, names: ReadonlySet<string>) {
    const nativeUltra = (manifestValue.requiredFeatures as string[] | undefined)?.includes(ULTRA_COMPLETE_PARENT_REQUIRED_FEATURE) === true;
    const nativeBasic = (manifestValue.requiredFeatures as string[] | undefined)?.includes(BASIC_NATIVE_MSS_REQUIRED_FEATURE) === true;
    const nativeMini = (manifestValue.requiredFeatures as string[] | undefined)?.includes(MINI_NATIVE_MSS_REQUIRED_FEATURE) === true;
    if (hasPassiveNativeExecutionHistory(names) && (bundleVersion !== 2 ||
        !(manifestValue.requiredFeatures as string[] | undefined)?.includes(PASSIVE_EXECUTION_HISTORY_REQUIRED_FEATURE)))
      throw new Error("Passive original execution history requires its explicit supported format2 feature.");
    if (nativeBasic && (nativeUltra || bundleVersion !== 2)) throw new Error("Basic MSS archives need their distinct explicit format2 feature.");
    if (nativeMini && (nativeUltra || nativeBasic || bundleVersion !== 2)) throw new Error("Mini MSS archives need their distinct explicit format2 feature.");
    const nativeMss = nativeUltra || nativeBasic || nativeMini;
    if ([...names].some(name => name.startsWith("agent-data/") || /\/engine\/agent-(?:operations|observations)\//.test(name)) &&
        (bundleVersion !== 2 || !(manifestValue.requiredFeatures as string[] | undefined)?.includes(AGENT_OPERATION_DATA_REQUIRED_FEATURE)))
      throw new Error("Retained agent outcome data requires its explicit supported format2 feature.");
    if (nativeUltra !== (manifestValue.nativeUltra !== undefined) || nativeUltra && bundleVersion !== 2) {
      throw new Error("Native Ultra archive state requires its explicit format2 complete-parent feature.");
    }
    for (const required of [
      "manifest.json",
      "model-card.md",
      "checksums.sha256",
      "state/brain.json",
      "state/engine.json",
      "origin/state/brain.json",
      "origin/state/engine.json",
      ...(!nativeMss ? ["tensors/core.safetensors", "tensors/plastic.safetensors",
        "origin/tensors/core.safetensors", "origin/tensors/plastic.safetensors"] : [])
    ]) {
      if (!names.has(required)) {
        throw new Error(`The .omni bundle is missing ${required}.`);
      }
    }
    if (
      manifestValue.architecture !== "OmniCortex" ||
      manifestValue.architectureSchemaVersion !== BRAIN_SCHEMA_VERSION ||
      typeof manifestValue.mode !== "string" ||
      manifestValue.quantization !== (nativeUltra ? "native-ultra26" : nativeBasic ? "native-basic-radix3-g128-f16" : nativeMini ? MINI_OMNI_QUANTIZATION : "ternary-effective") ||
      !["current-portable", "origin-portable", "private-archive", "referenced-local"].includes(
        String(manifestValue.mode)
      )
    ) {
      throw new Error("The .omni bundle targets an incompatible architecture schema.");
    }
    let pluginDeclaration: PluginPortabilityDeclaration | undefined;
    const pluginNames = [...names].filter((name) => name.startsWith("plugins/"));
    if (manifestValue.pluginPortability !== undefined) {
      const value = manifestValue.pluginPortability;
      if (!isRecord(value) || Object.keys(value).sort().join(",") !==
          ["formatVersion", "manifestSha256", "packageCount", "selectionCount"].sort().join(",") ||
          value.formatVersion !== 1 || !Number.isSafeInteger(value.selectionCount) || Number(value.selectionCount) < 0 ||
          !Number.isSafeInteger(value.packageCount) || Number(value.packageCount) < 0 ||
          typeof value.manifestSha256 !== "string" || !/^[a-f0-9]{64}$/.test(value.manifestSha256)) {
        throw new Error("The .omni plugin portability declaration is invalid.");
      }
      pluginDeclaration = value as unknown as PluginPortabilityDeclaration;
      if (!this.pluginPortability) throw new Error("Plugin portability is unavailable in this installation.");
    } else if (pluginNames.length) {
      throw new Error("The .omni bundle contains undeclared plugin portability data.");
    }
    const declaredEngineMaterialized = manifestValue.engineMaterialized === true;
    if (bundleVersion === 2 && !declaredEngineMaterialized)
      throw new Error("A format2 .omni archive requires materialized current and origin engine state.");
    if (hasMcpTaskArchivePayload(names) && !(manifestValue.requiredFeatures as string[] | undefined)?.includes(MCP_TASK_CUSTODY_REQUIRED_FEATURE))
      throw new Error("MCP task custody requires its declared format2 feature; no receipts were discarded or adopted.");
    for (const scope of ["current", "origin"]) {
      if (bundleVersion === 2 && ![...names].some(name => name.startsWith(`catalog/${scope}/whole-brain-catalog/`)))
        throw new Error(`The format2 .omni bundle is missing its ${scope} whole-brain catalog closure.`);
      if ((nativeBasic || nativeMini) && !names.has(`mutable/${scope}/manifest.json`))
        throw new Error("Native MSS import cannot install an absent current/origin closure.");
      if (nativeUltra && ![...names].some(name => name.startsWith(`native/${scope}/`)))
        throw new Error("Native Ultra archive inventory is incomplete.");
    }
    if (nativeMss && (!declaredEngineMaterialized || manifestValue.packedTernary !== undefined || manifestValue.references !== undefined ||
        [...names].some(name => name.startsWith("tensors/") || name.startsWith("origin/tensors/") || name.startsWith("packed/")))) {
      throw new Error("Native MSS/Store archives must contain their actual selected Stores, never legacy tensor/packed placeholders.");
    }
    let packedDeclaration: OmniManifest["packedTernary"];
    if (manifestValue.packedTernary !== undefined) {
      const packed = manifestValue.packedTernary;
      if (
        !isRecord(packed) ||
        packed.format !== "omni-packed-ternary" ||
        ![1, 2].includes(Number(packed.formatVersion)) ||
        typeof packed.formatVersion !== "number" ||
        typeof packed.currentManifestSha256 !== "string" ||
        !/^[a-f0-9]{64}$/.test(packed.currentManifestSha256) ||
        typeof packed.originManifestSha256 !== "string" ||
        !/^[a-f0-9]{64}$/.test(packed.originManifestSha256) ||
        typeof packed.currentTensorCount !== "number" ||
        !Number.isSafeInteger(packed.currentTensorCount) ||
        packed.currentTensorCount < 1 ||
        typeof packed.originTensorCount !== "number" ||
        !Number.isSafeInteger(packed.originTensorCount) ||
        packed.originTensorCount < 1
      ) {
        throw new Error("The .omni bundle has an invalid packed ternary declaration.");
      }
      let packedReferenceDeclaration:
        | {
            current: Record<string, string>;
            origin: Record<string, string>;
          }
        | undefined;
      if (packed.references !== undefined) {
        if (
          !isRecord(packed.references) ||
          !isRecord(packed.references.current) ||
          !isRecord(packed.references.origin)
        ) {
          throw new Error("The packed ternary local references are invalid.");
        }
        const normalizeReferences = (value: Record<string, unknown>): Record<string, string> => {
          const result: Record<string, string> = {};
          for (const [name, hash] of Object.entries(value)) {
            if (
              !["manifest.json", "manifest.sha256"].includes(name) &&
              !/^(?:ternary|connections|parallel)-[0-9]{5,}-[a-f0-9]{16}\.bin$/.test(name)
            ) {
              throw new Error("A packed ternary local reference has an unsafe name.");
            }
            if (typeof hash !== "string" || !/^[a-f0-9]{64}$/.test(hash)) {
              throw new Error("A packed ternary local reference has an invalid hash.");
            }
            result[name] = hash;
          }
          return result;
        };
        packedReferenceDeclaration = {
          current: normalizeReferences(packed.references.current),
          origin: normalizeReferences(packed.references.origin)
        };
      }
      packedDeclaration = {
        format: "omni-packed-ternary",
        formatVersion: packed.formatVersion as 1 | 2,
        currentManifestSha256: packed.currentManifestSha256,
        originManifestSha256: packed.originManifestSha256,
        currentTensorCount: packed.currentTensorCount,
        originTensorCount: packed.originTensorCount,
        references: packedReferenceDeclaration
      };
    }
    if (declaredEngineMaterialized && !nativeMss && !packedDeclaration) {
      throw new Error(
        "A materialized stable v1 brain must contain packed ternary inference shards."
      );
    }
    if (packedDeclaration?.references && manifestValue.mode !== "referenced-local") {
      throw new Error("Portable bundles may not contain packed ternary local references.");
    }
    if (
      manifestValue.mode === "referenced-local" &&
      !nativeMss &&
      declaredEngineMaterialized &&
      !packedDeclaration?.references
    ) {
      throw new Error("The local referenced bundle has no packed ternary references.");
    }
    if (
      !isRecord(manifestValue.secretRedaction) ||
      manifestValue.secretRedaction.version !== 1 ||
      typeof manifestValue.secretRedaction.replacements !== "number"
    ) {
      throw new Error("The .omni bundle does not declare a supported secret-redaction policy.");
    }
    const savedInstance = manifestValue.savedInstance !== undefined;
    if (savedInstance && (!isRecord(manifestValue.savedInstance) ||
      manifestValue.savedInstance.version !== 1 ||
      manifestValue.savedInstance.content !== "unsanitized" ||
      manifestValue.secretRedaction.replacements !== 0)) {
      throw new Error("The .omni bundle has an invalid saved-instance preservation contract.");
    }
    if (nativeMini && (!savedInstance || [...names].some(name => /^(?:native|native-birth|native-aux|substrate)\//.test(name)))) {
      throw new Error("Mini requires its actual unsanitized saved-instance MSS archive, not an alternate native Store or substrate.");
    }
    if (
      !isRecord(manifestValue.licenseLedger) ||
      typeof manifestValue.licenseLedger.application !== "string" ||
      !Array.isArray(manifestValue.licenseLedger.sources) ||
      manifestValue.licenseLedger.sources.some(
        (source) =>
          !isRecord(source) ||
          typeof source.name !== "string" ||
          typeof source.license !== "string" ||
          source.name.length > 4_000 ||
          source.license.length > 4_000 ||
          (source.provenanceUrl !== undefined && typeof source.provenanceUrl !== "string") ||
          (source.licenseUrl !== undefined && typeof source.licenseUrl !== "string")
      )
    ) {
      throw new Error("The .omni bundle does not contain a valid license ledger.");
    }
    if (savedInstance && !names.has("conversation/ledger.sqlite3"))
      throw new Error("The saved-instance bundle is missing its host conversation ledger.");
    return { nativeUltra, nativeBasic, nativeMini, nativeMss, savedInstance, packedDeclaration, pluginDeclaration, pluginNames };
  }

  private validateArchiveReceipts(manifestValue: Record<string, unknown>, names: ReadonlySet<string>,
    checksums: ReadonlyMap<string, string>, sizeOf: (name: string) => number | undefined, signal?: AbortSignal): void {
    for (const path of checksums.keys()) {
      if (path === "checksums.sha256") throw new Error("The checksum file may not reference itself.");
      if (!names.has(path)) throw new Error(`Checksum references missing file ${path}.`);
    }
    for (const path of names) {
      signal?.throwIfAborted();
      assertAllowedBundlePath(path);
      if (path !== "checksums.sha256" && !checksums.has(path)) {
        throw new Error(`The .omni bundle has no checksum for ${path}.`);
      }
    }
    const manifestFiles = isRecord(manifestValue.files) ? manifestValue.files : {};
    for (const [path, descriptor] of Object.entries(manifestFiles)) {
      signal?.throwIfAborted();
      if (
        !isRecord(descriptor) ||
        typeof descriptor.sha256 !== "string" ||
        !/^[a-f0-9]{64}$/.test(descriptor.sha256) ||
        typeof descriptor.bytes !== "number" ||
        !Number.isSafeInteger(descriptor.bytes) ||
        descriptor.bytes < 0
      ) {
        throw new Error(`Manifest descriptor for ${path} is invalid.`);
      }
      assertAllowedBundlePath(path);
      if (
        path === "manifest.json" || path === "checksums.sha256" ||
        sizeOf(path) !== descriptor.bytes ||
        checksums.get(path) !== descriptor.sha256
      ) {
        throw new Error(`Manifest checksum validation failed for ${path}.`);
      }
    }
    for (const path of names) {
      signal?.throwIfAborted();
      if (path === "manifest.json" || path === "checksums.sha256") continue;
      if (!Object.hasOwn(manifestFiles, path)) {
        throw new Error(`Manifest is missing a descriptor for ${path}.`);
      }
    }
  }

  private async importExtractedBundle(
    archive: ExtractedZipArchive,
    sourceLabel: string,
    options: { initializing?: boolean },
    operation?: BrainStorageOperationHooks
  ): Promise<BrainDocument> {
    await operation?.checkpoint({
      phase: "validating",
      label: "Validating archive checksums and neural generations"
    });
    const names = new Set(archive.entries.keys());
    const entryPath = (name: string): string => {
      const entry = archive.entries.get(name);
      if (!entry) throw new Error(`The .omni bundle is missing ${name}.`);
      return entry.path;
    };
    const { manifestValue, bundleVersion, connectedMini } = archiveHeader(await readFile(entryPath("manifest.json")), options.initializing);
    if (connectedMini) {
      return this.importConnectedMiniBundle(archive, operation, manifestValue.mode === "referenced-local");
    }
    const { nativeUltra, nativeBasic, nativeMini, nativeMss, savedInstance, packedDeclaration, pluginDeclaration, pluginNames } =
      this.validateArchiveDeclarations(manifestValue, bundleVersion, names);
    const checksums = parseChecksumFile(await readFile(entryPath("checksums.sha256"), "utf8"));
    this.validateArchiveReceipts(manifestValue, names, checksums, path => archive.entries.get(path)?.uncompressedBytes, operation?.signal);
    for (const [path, expected] of checksums) {
      operation?.signal.throwIfAborted();
      const entry = archive.entries.get(path);
      if (!entry) throw new Error(`Checksum references missing file ${path}.`);
      if ((await streamFileSha256(entry.path)) !== expected) {
        throw new Error(`Checksum validation failed for ${path}.`);
      }
    }
    const importedTaskClosures = await validateMcpTaskArchive(archive, bundleVersion,
      (manifestValue.requiredFeatures ?? []) as string[], this.mcpTaskOptions(operation));
    const typedTeacherPresent = await this.validateTeacherArchiveSources([...archive.entries].map(([name, entry]): [string, StreamingZipSource] => [name, { name, sourcePath: entry.path }]), archive.root, operation);
    if (typedTeacherPresent && (bundleVersion !== 2 || !(manifestValue.requiredFeatures as string[] | undefined)?.includes(API_TEACHER_MEDIA_REQUIRED_FEATURE)))
      throw new Error("Typed API teacher media custody requires its format2 feature declaration before identity adoption.");
    const packedOverrides = {
      current: new Map<string, string>(),
      origin: new Map<string, string>()
    };
    const tensorPaths: Record<string, string> = nativeMss ? {} : {
      "tensors/core.safetensors": entryPath("tensors/core.safetensors"),
      "tensors/plastic.safetensors": entryPath("tensors/plastic.safetensors"),
      "origin/tensors/core.safetensors": entryPath("origin/tensors/core.safetensors"),
      "origin/tensors/plastic.safetensors": entryPath("origin/tensors/plastic.safetensors")
    };
    let resolvedReferences: OmniManifest["references"];
    if (manifestValue.mode === "referenced-local" && !nativeMss) {
      if (!isRecord(manifestValue.references)) {
        throw new Error("The local referenced bundle has no tensor references.");
      }
      const mappings = [
        ["currentCore", "tensors/core.safetensors"],
        ["currentPlasticity", "tensors/plastic.safetensors"],
        ["originCore", "origin/tensors/core.safetensors"],
        ["originPlasticity", "origin/tensors/plastic.safetensors"]
      ] as const;
      for (const [key, path] of mappings) {
        operation?.signal.throwIfAborted();
        const hash = manifestValue.references[key];
        if (typeof hash !== "string" || !/^[a-f0-9]{64}$/.test(hash)) {
          throw new Error("The local referenced bundle contains an invalid tensor reference.");
        }
        const blobPath = join(this.root, ".blobs", hash);
        try {
          if ((await streamFileSha256(blobPath)) !== hash) throw new Error("checksum");
          tensorPaths[path] = blobPath;
        } catch {
          throw new Error(
            `Local tensor reference ${hash.slice(0, 12)}… is unavailable on this installation.`
          );
        }
      }
      resolvedReferences = {
        currentCore: manifestValue.references.currentCore as string,
        currentPlasticity: manifestValue.references.currentPlasticity as string,
        originCore: manifestValue.references.originCore as string,
        originPlasticity: manifestValue.references.originPlasticity as string
      };
    } else if (manifestValue.references !== undefined) {
      throw new Error("Portable bundles may not contain local tensor references.");
    }
    if (packedDeclaration?.references) {
      for (const scope of ["current", "origin"] as const) {
        const referencesForScope: Record<string, string> = packedDeclaration.references[scope];
        for (const [name, hash] of Object.entries(referencesForScope) as Array<[string, string]>) {
          const path = `packed/${scope}/${name}`;
          if (!archive.entries.has(path)) {
            throw new Error(`The local referenced bundle is missing ${path}.`);
          }
          try {
            const blobPath = join(this.root, ".blobs", hash);
            if ((await streamFileSha256(blobPath)) !== hash) throw new Error("checksum");
            packedOverrides[scope].set(name, blobPath);
          } catch {
            throw new Error(
              `Local packed ternary reference ${hash.slice(0, 12)}… is unavailable on this installation.`
            );
          }
        }
      }
    }
    let verifiedPackedCurrent: StreamingPackedTernaryDirectory | undefined;
    let verifiedPackedOrigin: StreamingPackedTernaryDirectory | undefined;
    const bundledCurrentNames = [...names].filter((name) => name.startsWith("packed/current/"));
    const bundledOriginNames = [...names].filter((name) => name.startsWith("packed/origin/"));
    if (packedDeclaration) {
      verifiedPackedCurrent = await inspectPackedTernaryDirectory(
        join(archive.root, "packed", "current"),
        "Current bundle",
        packedOverrides.current
      );
      verifiedPackedOrigin = await inspectPackedTernaryDirectory(
        join(archive.root, "packed", "origin"),
        "Origin bundle",
        packedOverrides.origin
      );
      if (
        Math.max(verifiedPackedCurrent.formatVersion, verifiedPackedOrigin.formatVersion) !== packedDeclaration.formatVersion ||
        verifiedPackedCurrent.manifestSha256 !== packedDeclaration.currentManifestSha256 ||
        verifiedPackedOrigin.manifestSha256 !== packedDeclaration.originManifestSha256 ||
        verifiedPackedCurrent.tensorCount !== packedDeclaration.currentTensorCount ||
        verifiedPackedOrigin.tensorCount !== packedDeclaration.originTensorCount
      ) {
        throw new Error("Packed ternary bundle metadata does not match its manifest.");
      }
    } else if (bundledCurrentNames.length > 0 || bundledOriginNames.length > 0) {
      throw new Error("The .omni bundle contains undeclared packed ternary data.");
    }
    if (!nativeMss) await Promise.all([
      assertSafeTensorsFile(tensorPaths["tensors/core.safetensors"]!, "core.safetensors"),
      assertSafeTensorsFile(tensorPaths["tensors/plastic.safetensors"]!, "plastic.safetensors"),
      assertSafeTensorsFile(
        tensorPaths["origin/tensors/core.safetensors"]!,
        "origin core.safetensors"
      ),
      assertSafeTensorsFile(
        tensorPaths["origin/tensors/plastic.safetensors"]!,
        "origin plastic.safetensors"
      )
    ]);
    for (const path of names) {
      operation?.signal.throwIfAborted();
      if (!path.startsWith("blobs/")) continue;
      const hash = path.slice("blobs/".length);
      if (!/^[a-f0-9]{64}$/.test(hash) || (await streamFileSha256(entryPath(path))) !== hash) {
        throw new Error(`Content-addressed blob validation failed for ${path}.`);
      }
    }
    let brainValue: unknown;
    let originBrainValue: unknown;
    let engineValue: unknown;
    let originEngineValue: unknown;
    brainValue = (await readWholeBrainCatalogMetadata(entryPath("state/brain.json"), this.catalogReadOptions(operation?.signal))).value;
    originBrainValue = (await readWholeBrainCatalogMetadata(entryPath("origin/state/brain.json"), this.catalogReadOptions(operation?.signal))).value;
    const catalogOptions = this.catalogReadOptions(operation?.signal);
    const currentRoot = await readWholeBrainCatalogMetadata(entryPath("state/engine.json"), catalogOptions);
    const originRoot = await readWholeBrainCatalogMetadata(entryPath("origin/state/engine.json"), catalogOptions);
    engineValue = currentRoot.value;
    originEngineValue = originRoot.value;
    // Check both mutable and immutable metadata before any neural state is
    // installed. An imported foundation is never a native OmniCortex origin.
    const miniArchivePaths = (scope: "current" | "origin") => ({ boundaryDirectory: archive.root,
      metadataPath: entryPath(scope === "current" ? "state/engine.json" : "origin/state/engine.json"),
      stateDirectory: join(archive.root, "mutable", scope) });
    if (nativeMini !== isMiniArchiveState(engineValue) || nativeMini !== isMiniArchiveState(originEngineValue)) {
      throw new Error("The archive's current/origin Mini state differs from its explicit native MSS feature.");
    }
    const miniCurrent = nativeMini && isRecord(engineValue)
      ? await readSavedMiniArchiveJournal(miniArchivePaths("current"), String(engineValue.brain_id), catalogOptions) : undefined;
    const miniOrigin = nativeMini && isRecord(originEngineValue)
      ? await readSavedMiniArchiveJournal(miniArchivePaths("origin"), String(originEngineValue.brain_id), catalogOptions) : undefined;
    if (miniCurrent && miniOrigin) {
      assertMiniOmniEngineState(currentRoot.raw, engineValue, "Current .omni state", miniCurrent);
      assertMiniOmniEngineState(originRoot.raw, originEngineValue, "Origin .omni state", miniOrigin);
    } else {
      assertNativeOmniEngineState(engineValue, "Current .omni state");
      assertNativeOmniEngineState(originEngineValue, "Origin .omni state");
    }
    if (nativeUltra !== isUltraSavedState(engineValue) || nativeUltra !== isUltraSavedState(originEngineValue)) {
      throw new Error("The archive's current/origin format differs from its explicit native feature declaration.");
    }
    if (nativeBasic !== isBasicSavedState(engineValue) || nativeBasic !== isBasicSavedState(originEngineValue)) {
      throw new Error("The archive's current/origin Basic state differs from its explicit native MSS feature.");
    }
    await validateWholeBrainCatalogArchive(archive, bundleVersion, { current: engineValue, origin: originEngineValue },
      this.catalogReadOptions(operation?.signal));
    const nativeViews = nativeUltra ? await prepareNativeUltraArchiveViews(archive, manifestValue.nativeUltra,
      { current: engineValue, origin: originEngineValue }, manifestValue.mode, this.root, {
        ...this.catalogReadOptions(operation?.signal, false), checkDisk: async bytes => {
          if (operation) await operation.checkDisk(this.root, bytes); else await ensureDiskReserve(this.root, bytes);
        }
      }) : undefined;
    if (nativeViews) {
      // Pending imagination retains original private intent/cue/progress DATA.
      // A legacy redacted archive cannot silently acquire that data or claim
      // it was cleaned. These are validated archive inventories, not imported
      // execution permission; both mutable and immutable scopes must agree.
      requireUnsanitizedInheritedImaginationArchive(nativeViews.current.archive, manifestValue.savedInstance);
      requireUnsanitizedInheritedImaginationArchive(nativeViews.origin.archive, manifestValue.savedInstance);
    }
    // Preserve the authenticated ancestral identity for catalog adoption. The
    // mutable import owner may be rekeyed below, but its source must not be.
    const sourceCatalogMetadata = structuredClone(engineValue);
    for (const name of names) if (name.startsWith("execution/")) {
      const match = /^execution\/(current|origin)\/(.+)$/.exec(name);
      if (!match || !safeNativeExecutionPath(match[2]!)) throw new Error("The bundle contains an unsafe native execution component.");
    }
    for (const name of names) if (name.startsWith("app-audits/")) {
      const match = /^app-audits\/(current|origin)\/(.+)$/.exec(name);
      if (!match || !safeAppObservationAuditPath(match[2]!)) throw new Error("The bundle contains an unsafe current App audit path.");
    }
    const appAuditPaths = { current: new Map<string, string>(), origin: new Map<string, string>() };
    for (const [scope, state] of [["current", engineValue], ["origin", originEngineValue]] as const) {
      const files = await savedAppObservationAuditFiles(state, join(archive.root, "app-audits", scope), { signal: operation?.signal });
      const prefix = `app-audits/${scope}/`, declared = [...names].filter(name => name.startsWith(prefix));
      if (declared.length !== files.size || declared.some(name => !files.has(name.slice(prefix.length)))) {
        throw new Error("The bundle's current App audit differs from its sealed native head.");
      }
      appAuditPaths[scope] = files;
    }
    let suspendedMini = false;
    for (const [scope, state, metadataPath, corePath, plasticPath] of [
      ["current", engineValue, "state/engine.json", "tensors/core.safetensors", "tensors/plastic.safetensors"],
      ["origin", originEngineValue, "origin/state/engine.json", "origin/tensors/core.safetensors", "origin/tensors/plastic.safetensors"]
    ] as const) {
      const execution = nativeViews ? await nativeExecutionFiles(nativeViews[scope].engine, String((state as Record<string, unknown>).brain_id)) :
        await nativeExecutionFiles(join(archive.root, "execution", scope), String((state as Record<string, unknown>).brain_id), {
        metadataPath: entryPath(metadataPath), ...(nativeMini ? { miniJournal: miniArchivePaths(scope) } : nativeBasic ? { basicStateDirectory: join(archive.root, "mutable", scope) } :
          { neuralPaths: { "core.safetensors": tensorPaths[corePath]!, "plasticity.safetensors": tensorPaths[plasticPath]! } })
      });
      if (nativeMini) suspendedMini = assertMiniOmniExecutionArchive(state, execution) || suspendedMini;
      const declared = [...names].filter(name => name.startsWith(`execution/${scope}/`));
      if (declared.length !== execution.files.size || declared.some(name => !execution.files.has(name.slice(`execution/${scope}/`.length)))) throw new Error("The bundle's native execution payloads differ from their authenticated declaration.");
    }
    const connectedArchive = await readConnectedArchive(archive.entries, "connected", operation?.signal);
    if ((nativeViews || nativeMini) && connectedArchive) throw new Error("This native archive cannot include a legacy connected tensor dependency substitute.");
    const resolveBasicArchiveFile = (scope: "current" | "origin") => async (path: string): Promise<StreamingZipSource | undefined> => {
      const name = path === "brain.json" ? (scope === "current" ? "state/engine.json" : "origin/state/engine.json")
        : path.startsWith("state/") ? `mutable/${scope}/${safeMutableStateRelativePath(path.slice(6))}` : undefined;
      if (!name) throw new Error("Basic import requested an unsupported logical Root FILE path.");
      const entry = archive.entries.get(name);
      return entry ? { name: path, sourcePath: entry.path } : undefined;
    };
    if (!nativeViews) await validateConnectedArchive(connectedArchive, [
      { engine: "engine", metadata: engineValue, resolveBasicFile: resolveBasicArchiveFile("current") },
      { engine: "engine/origin", metadata: originEngineValue, resolveBasicFile: resolveBasicArchiveFile("origin") }
    ], operation?.signal, this.catalogReadOptions(operation?.signal));
    if (connectedArchive) {
      const stage = await mkdtemp(join(archive.root, ".mcp-task-connected-validation-"));
      try {
        const present = await validateEmbeddedMcpTaskSources(connectedArchive.files, stage, this.mcpTaskOptions(operation));
        if (present && (bundleVersion !== 2 || !(manifestValue.requiredFeatures as string[] | undefined)?.includes(MCP_TASK_CUSTODY_REQUIRED_FEATURE))) {
          throw new Error("Embedded parent MCP task custody requires its format2 feature declaration before adoption.");
        }
      } finally { await rm(stage, { recursive: true, force: true }); }
      const teacherPresent = await this.validateTeacherArchiveSources(connectedArchive.files, archive.root, operation);
      if (teacherPresent && (bundleVersion !== 2 || !(manifestValue.requiredFeatures as string[] | undefined)?.includes(API_TEACHER_MEDIA_REQUIRED_FEATURE)))
        throw new Error("Embedded parent typed API teacher media requires its format2 feature declaration before identity adoption.");
    }
    if (names.has("origin/provenance.json")) {
      throw new Error("Legacy bundled foundation provenance is not supported.");
    }

    const imported = normalizeBrain(brainValue);
    const importedOrigin = normalizeBrain(originBrainValue);
    if (miniCurrent && miniOrigin) {
      assertMiniOmniArchitecture(miniCurrent, miniOrigin, imported, importedOrigin);
      assertMiniArchiveBirth(currentRoot.raw, originRoot.raw, miniCurrent, miniOrigin, miniArchiveClaimsBuiltOrigin(importedOrigin));
    }
    else { requireNoMiniRuntimeEvidence(imported); requireNoMiniRuntimeEvidence(importedOrigin); }
    const hasActivityLedger = names.has("activity/ledger.sqlite3");
    let bundledActivitySummary: BrainActivityLedgerSummary | undefined;
    if (hasActivityLedger) {
      const activity = await BrainActivityLedger.open(archive.root, imported.id);
      try {
        bundledActivitySummary = activity.integrity();
      } finally {
        activity.close();
      }
      if (
        imported.activity &&
        canonicalJson(imported.activity) !== canonicalJson(bundledActivitySummary)
      ) {
        throw new Error("The bundled activity summary does not match its ledger.");
      }
      if (
        isRecord(manifestValue.licenseLedger) &&
        manifestValue.licenseLedger.sourceCount !== undefined &&
        manifestValue.licenseLedger.sourceCount !== bundledActivitySummary.trainingSourceCount
      ) {
        throw new Error("The bundled license ledger count does not match activity metadata.");
      }
    }
    const importedJournalEntries = names.has("activity/journal.json")
      ? parseJournalExport(
          JSON.parse(await readFile(entryPath("activity/journal.json"), "utf8")),
          imported.id
        )
      : [...(imported.journal ?? [])];
    const importedTrainingSources = names.has("activity/training-sources.json")
      ? parseTrainingSourceExport(
          JSON.parse(
            await readFile(entryPath("activity/training-sources.json"), "utf8")
          ),
          imported.id
        )
      : [...imported.trainingSources];
    const hasConversationLedger = names.has("conversation/ledger.sqlite3");
    if (hasConversationLedger) {
      const conversation = await ConversationLedger.open(archive.root, imported.id);
      try {
        const summary = conversation.integrity();
        if (savedInstance && canonicalJson(imported.conversation) !== canonicalJson(summary)) {
          throw new Error("The bundled host conversation head does not match its ledger.");
        }
      } finally {
        conversation.close();
      }
    }
    const hasNeuralConversationLedger = names.has(
      "conversation/neural-ledger.sqlite3"
    );
    assertImportedNeuralConversationHead(
      engineValue,
      "Current .omni state",
      hasNeuralConversationLedger
    );
    const hasOriginNeuralConversationLedger = names.has("origin/conversation/neural-ledger.sqlite3");
    assertImportedNeuralConversationHead(originEngineValue, "Origin .omni state", hasOriginNeuralConversationLedger);
    if (savedInstance) {
      for (const [scope, state] of [["current", engineValue], ["origin", originEngineValue]] as const) {
        const working = `working/${scope}/working-memory.sqlite3`;
        const paths = [...names].filter((name) => name.startsWith(`working/${scope}/`));
        if (paths.some((name) => name !== working)) throw new Error("The bundle contains unlisted working-memory files.");
        validateSavedWorkingPages(names.has(working) ? entryPath(working) : undefined, state);
      }
    } else {
      assertPortableWorkingMemoryCheckpoint(engineValue, "Current .omni state");
      assertPortableWorkingMemoryCheckpoint(originEngineValue, "Origin .omni state");
    }
    if (hasNeuralConversationLedger) {
      validateNeuralConversationLedger(
        entryPath("conversation/neural-ledger.sqlite3"),
        imported.id,
        engineValue
      );
    }
    if (hasOriginNeuralConversationLedger) {
      validateNeuralConversationLedger(
        entryPath("origin/conversation/neural-ledger.sqlite3"), importedOrigin.id, originEngineValue
      );
    }
    for (const [state, hasLedger] of [
      [engineValue, hasNeuralConversationLedger], [originEngineValue, hasOriginNeuralConversationLedger]
    ] as const) {
      if (savedInstance && !hasLedger && isRecord(state) &&
        Array.isArray(state.pending_chat_slow_learning) && state.pending_chat_slow_learning.length) {
        throw new Error("Pending chat replay is missing its saved neural conversation ledger.");
      }
    }
    let importedArtifactIndex: PersistedArtifactIndex | undefined;
    let originArtifactIndex: PersistedArtifactIndex | undefined;
    for (const [prefix, brainId] of [["artifacts", imported.id], ["origin/artifacts", importedOrigin.id]] as const) {
    if (names.has(`${prefix}/index.json`)) {
      const artifactIndex = parseArtifactIndex(
        JSON.parse(await readFile(entryPath(`${prefix}/index.json`), "utf8")), brainId
      );
      if (prefix === "artifacts") importedArtifactIndex = artifactIndex;
      else originArtifactIndex = artifactIndex;
      if (savedInstance && !names.has(`${prefix}/index.sqlite3`)) {
        throw new Error("Saved generated artifacts are missing their exact ledger.");
      }
      if (names.has(`${prefix}/index.sqlite3`)) {
        const ledger = await ArtifactIndexStore.open(join(archive.root, prefix), brainId);
        try {
          if (canonicalJson(ledger.snapshot()) !== canonicalJson(artifactIndex)) {
            throw new Error("Saved artifact ledger does not match its bundled index.");
          }
        } finally { ledger.close(); }
      }
      const declared = new Set(
        artifactIndex.artifacts.map(
          (artifact) => `${prefix}/files/${basename(artifact.relativePath)}`
        )
      );
      const bundled = [...names].filter((name) => name.startsWith(`${prefix}/files/`));
      if (
        bundled.length !== declared.size ||
        bundled.some((name) => !declared.has(name))
      ) {
        throw new Error("Generated artifact bundle files do not match their index.");
      }
      for (const artifact of artifactIndex.artifacts) {
        const path = `${prefix}/files/${basename(artifact.relativePath)}`;
        const entry = archive.entries.get(path);
        if (
          !entry ||
          entry.uncompressedBytes !== artifact.bytes ||
          await streamFileSha256(entry.path) !== artifact.sha256
        ) {
          throw new Error(`Bundled generated artifact failed integrity: ${path}`);
        }
      }
    } else if ([...names].some((name) => name.startsWith(`${prefix}/files/`) || name === `${prefix}/index.sqlite3`)) {
      throw new Error("The bundle contains generated artifacts without an index.");
    }
    }
    const importedOriginChecksum = assertOriginChecksum(
      originBrainValue,
      "The bundled origin"
    );
    if (imported.originChecksum !== importedOriginChecksum) {
      throw new Error("The bundled brain does not reference its immutable origin checksum.");
    }
    const engineMaterialized = manifestValue.engineMaterialized === true;
    if (
      engineMaterialized &&
      (!isRecord(engineValue) ||
        engineValue.format !== "omni-cortex-engine" ||
        engineValue.schema_version !== 1 ||
        engineValue.release_format !== STABLE_RELEASE_FORMAT ||
        !isRecord(originEngineValue) ||
        originEngineValue.format !== "omni-cortex-engine" ||
        originEngineValue.schema_version !== 1 ||
        originEngineValue.release_format !== STABLE_RELEASE_FORMAT)
    ) {
      throw new Error("Materialized engine state is invalid or belongs to the beta format.");
    }
    if (engineMaterialized) {
      assertUiNeuralOriginIdentity(importedOrigin, originEngineValue);
    }
    const [
      currentSubstratePaths,
      originSubstratePaths,
      currentMutableStatePaths,
      originMutableStatePaths
    ] = nativeUltra ? [new Set<string>(), new Set<string>(), new Set<string>(), new Set<string>()] : await Promise.all([
      validateExtractedSubstrateSnapshot(archive, "substrate/current", engineValue),
      validateExtractedSubstrateSnapshot(archive, "substrate/origin", originEngineValue),
      validateExtractedMutableStateSnapshot(archive, "mutable/current", engineValue, this.catalogReadOptions(operation?.signal)),
      validateExtractedMutableStateSnapshot(archive, "mutable/origin", originEngineValue, this.catalogReadOptions(operation?.signal))
    ]);
    if ((nativeBasic || nativeMini) && (!currentMutableStatePaths.size || !originMutableStatePaths.size)) {
      throw new Error("Native MSS import cannot install an absent current/origin closure.");
    }
    const jointPaths = { current: new Set<string>(), origin: new Set<string>() };
    const operationalIntentPaths = { current: [] as string[], origin: [] as string[] };
    const actionEvidencePaths = { current: new Map<string, string>(), origin: new Map<string, string>() };
    const agentDataPaths = { current: new Map<string, string>(), origin: new Map<string, string>() };
    const evolutionPaths = { current: new Map<string, string>(), origin: new Map<string, string>() };
    for (const name of names) {
      if (!name.startsWith("concept-views/")) continue;
      const match = /^concept-views\/(current|origin)\/([a-f0-9]{64}\.jsonl)$/.exec(name);
      if (!match) throw new Error("The bundle contains an unsafe structural concept view path.");
      await validateConceptIdViewFile(entryPath(name), match[2]!);
    }
    for (const name of names) {
      if (!name.startsWith("operational/")) continue;
      const match = /^operational\/(current|origin)\/([a-f0-9-]{36}\.json)$/i.exec(name);
      if (!match) throw new Error("The bundle contains an unsafe operational intent path.");
      await validateSavedToolIntent(entryPath(name));
      operationalIntentPaths[match[1] as "current" | "origin"].push(name);
    }
    for (const name of names) {
      if (name.startsWith("action-evidence/")) {
        const match = /^action-evidence\/(current|origin)\/(jobs\/[a-f0-9]{64}\.json|evidence\/[a-f0-9]{64}\.jsonl|tombstones\/[a-f0-9]{64}\.json)$/.exec(name);
        if (!match) throw new Error("The bundle contains an unsafe completed evidence path.");
        actionEvidencePaths[match[1] as "current" | "origin"].set(match[2]!, entryPath(name));
      } else if (name.startsWith("agent-data/")) {
        const match = /^agent-data\/(current|origin)\/(.+)$/.exec(name);
        if (!match || !safeAgentOperationPath(match[2]!) || bundleVersion !== 2 ||
            !(manifestValue.requiredFeatures as string[] | undefined)?.includes(AGENT_OPERATION_DATA_REQUIRED_FEATURE))
          throw new Error("Retained agent data requires its exact safe format2 feature declaration.");
        agentDataPaths[match[1] as "current" | "origin"].set(match[2]!, entryPath(name));
      } else if (name.startsWith("evolution/") && name !== "evolution/host/archive.json") {
        const match = /^evolution\/(current|origin)\/(.+)$/.exec(name);
        if (!match || !safeEvolutionContinuationPath(match[2]!)) throw new Error("The bundle contains an unsafe inert evolution path.");
        evolutionPaths[match[1] as "current" | "origin"].set(match[2]!, entryPath(name));
      }
    }
    for (const scope of ["current", "origin"] as const) {
      await validateSavedActionEvidenceFiles(actionEvidencePaths[scope]);
      const intentFiles = new Map(operationalIntentPaths[scope].map(name =>
        [`operational-tool-intents/${basename(name)}`, entryPath(name)] as const));
      await validateSavedAgentOperationFiles(agentDataPaths[scope], intentFiles,
        { ...this.catalogReadOptions(operation?.signal), rootDirectory: archive.root });
      await validateEvolutionContinuationFiles(evolutionPaths[scope]);
    }
    if (names.has("evolution/host/archive.json")) await validateSavedEvolutionArchive(entryPath("evolution/host/archive.json"));
    for (const [scope, state] of [["current", engineValue], ["origin", originEngineValue]] as const) {
      const files = nativeUltra ? new Map<string, string>() : await savedJointGenerationFiles(state, (kind, relative) =>
        entryPath(`${kind}/${scope}/${relative}`)
      );
      jointPaths[scope] = new Set(files.keys());
      const matching = [...names].filter((name) => name.startsWith(`joint/${scope}/`));
      if (matching.some((name) => !jointPaths[scope].has(name.slice(`joint/${scope}/`.length)))) {
        throw new Error("The bundle contains an unlisted ingestion joint-generation file.");
      }
    }
    const recoveryPoints: NonNullable<OmniManifest["recoveryPoints"]> = [];
    if (manifestValue.recoveryPoints !== undefined) {
      if (!Array.isArray(manifestValue.recoveryPoints)) throw new Error("Saved recovery-point declaration is invalid.");
      const ids = new Set<string>();
      for (const value of manifestValue.recoveryPoints) {
        if (!isRecord(value) || typeof value.id !== "string" || !SAFE_ID.test(value.id) ||
          ids.has(value.id) || typeof value.brainId !== "string" || !SAFE_ID.test(value.brainId) ||
          !Array.isArray(value.missingPayloads) || value.missingPayloads.some((path) => typeof path !== "string")) {
          throw new Error("Saved recovery-point declaration is invalid.");
        }
        if (nativeMini && value.brainId !== imported.id) throw new Error("Mini Recovery Point does not belong to the archive's selected owner.");
        ids.add(value.id);
        const checked = await validateSavedSnapshot(join(archive.root, "snapshots", value.id), value.id, value.brainId,
          this.mcpTaskOptions(operation), miniCurrent?.descriptor.sha256);
        if (checked.mcpTasksPresent && (bundleVersion !== 2 || !(manifestValue.requiredFeatures as string[] | undefined)?.includes(MCP_TASK_CUSTODY_REQUIRED_FEATURE))) {
          throw new Error("Historical MCP task custody requires its format2 feature declaration before adoption.");
        }
        if (checked.embeddedTeacherMediaPresent && (bundleVersion !== 2 || !(manifestValue.requiredFeatures as string[] | undefined)?.includes(API_TEACHER_MEDIA_REQUIRED_FEATURE)))
          throw new Error("Historical embedded API teacher media requires its format2 feature declaration before identity adoption.");
        if (canonicalJson(checked.missingPayloads) !== canonicalJson(value.missingPayloads)) {
          throw new Error("Saved recovery-point missing-payload report is invalid.");
        }
        recoveryPoints.push({ id: value.id, brainId: value.brainId, missingPayloads: checked.missingPayloads });
      }
    }
    for (const path of names) {
      if (path.startsWith("snapshots/") && !recoveryPoints.some((snapshot) =>
        path === `snapshots/${snapshot.id}.json` || path === `snapshots/${snapshot.id}.meta.json` ||
        path.startsWith(`snapshots/${snapshot.id}/`))) {
        throw new Error("The bundle contains an undeclared saved recovery-point file.");
      }
    }
    const bundledBrainId = imported.id;
    const bundledGeneration = imported.lineage.generation;
    // The downloaded/copied Roots do not own local forgetting policy. Check
    // their source identities before any collision can substitute a new ID.
    const archiveOwners = (outerId: string, root: unknown) => {
      const owners = new Set([outerId]);
      if (isRecord(root) && typeof root.brain_id === "string" && SAFE_ID.test(root.brain_id)) owners.add(root.brain_id);
      return owners;
    };
    const currentOwners = archiveOwners(bundledBrainId, engineValue);
    const originOwners = archiveOwners(importedOrigin.id, originEngineValue);
    const currentFenceMarker = isRecord(engineValue) ? engineValue.unlearningSourceFence : undefined;
    const originFenceMarker = isRecord(originEngineValue) ? originEngineValue.unlearningSourceFence : undefined;
    const assertArchiveSourceFences = async (targetId: string): Promise<void> => {
      const fences = this.unlearningSourceFences;
      if (!fences) return;
      for (const owner of currentOwners) {
        await fences.assertSnapshotAllowed(owner, currentFenceMarker);
        if (owner !== targetId && await fences.read(owner))
          throw new Error("This archive's forgetting policy requires its original identity; it cannot be rebound to a new one.");
      }
      for (const owner of originOwners) await fences.assertSnapshotAllowed(owner, originFenceMarker);
      operation?.signal.throwIfAborted();
    };
    const pluginArchive = pluginDeclaration
      ? await this.pluginPortability!.validateImport(
          new Map(pluginNames.map((name) => [name.slice("plugins/".length), entryPath(name)])),
          pluginDeclaration,
          bundledBrainId
        )
      : undefined;
    let rekeyed = false;
    let directory = this.brainDirectory(imported.id);
    let importCustody: BrainCloneHandle;
    let nativeImportStage: string | undefined;
    for (;;) {
      await assertArchiveSourceFences(imported.id);
      try {
        // Reserve through the same durable fresh-directory custody used for
        // local copies; imported ids/metadata cannot claim an existing target.
        importCustody = await this.cloneCustody.beginImport(bundledBrainId, imported.id);
        break;
      } catch (error) {
        if (!(error instanceof BrainCloneTargetExistsError)) throw error;
        if (suspendedMini) throw new Error("Mini identity changes cannot transfer an active continuation; import into a fresh repository or finish the original turn.");
        imported.id = randomUUID();
        directory = this.brainDirectory(imported.id);
        if (!rekeyed) {
          imported.lineage = {
            parentId: bundledBrainId,
            rootId: imported.lineage.rootId,
            generation: bundledGeneration + 1
          };
          rekeyed = true;
        }
      }
    }
    try {
    const importedEngineFor = (scope: "current" | "origin"): string => scope === "current"
      ? join(directory, "engine") : nativeViews?.origin.originLayout === "sibling-ultra-origin"
        ? join(directory, "ultra-origin", "engine") : join(directory, "engine", "origin");
    if (isRecord(engineValue) && !nativeUltra && (!nativeMini || rekeyed)) {
      engineValue.brain_id = imported.id;
      engineValue.name = imported.name;
    }
    // The immutable UI and neural origins describe the same ancestral build.
    // Import may re-key the live identity on collision, but must not rewrite
    // the origin to that new identity or it would diverge from engine/origin.
    imported.originChecksum = importedOriginChecksum;
    if (importedArtifactIndex) {
      importedArtifactIndex = parseArtifactIndex(
        JSON.parse(
          serializeArtifactIndex(
            importedArtifactIndex.brainId,
            importedArtifactIndex.artifacts
          )
        ),
        importedArtifactIndex.brainId,
        imported.id
      );
    }
    imported.name = imported.name.slice(0, 120);
    imported.config.name = imported.name;
    // Bundled policy is descriptive provenance, never installation authority.
    // A newly imported identity starts from this installation's reviewed safe
    // defaults; remote Full/Auto grants cannot cross the archive boundary.
    imported.toolPermissions = clone(DEFAULT_TOOL_PERMISSIONS);
    // Imported/recovered identities start dormant so importing a second copy
    // cannot silently create another prompt-free runtime owner.
    imported.config.idleCognition = false;
    imported.createdAt = new Date().toISOString();
    imported.updatedAt = imported.createdAt;
    if (options.initializing) {
      imported.readiness = {
        state: "initializing",
        startedAt: imported.createdAt
      };
    }
    importedJournalEntries.push({
      id: randomUUID(),
      createdAt: imported.createdAt,
      kind: "system",
      summary: `Imported from ${basename(sourceLabel)}.${bundleVersion === 1 ? " Format1 native archive had no Brain Map catalog; no registry was synthesized." : " Complete format2 Brain Map catalog custody was verified."}`
    });
    imported.journal = [];
    imported.trainingSources = [];
    let installedFiles = 0;
    let installedBytes = 0;
    let installedPhysicalBytes = 0;
    let installedSharedBytes = 0;
    const installProgress = async (label: string): Promise<void> => {
      await operation?.checkpoint({
        phase: "installing",
        label,
        targetBrainId: imported.id,
        filesCompleted: installedFiles,
        filesTotal: Math.max(installedFiles, names.size),
        logicalBytesCompleted: installedBytes,
        logicalBytesTotal: Math.max(
          installedBytes,
          [...archive.entries.values()].reduce(
            (sum, entry) => sum + entry.uncompressedBytes,
            0
          )
        ),
        physicalBytesAdded: installedPhysicalBytes,
        sharedBytes: installedSharedBytes
      });
    };
    const materializeFile = async (
      source: string,
      destination: string,
      shareable = true,
      expected?: { bytes: number; sha256: string }
    ): Promise<void> => {
      await installProgress(`Installing ${basename(destination)}`);
      operation?.signal.throwIfAborted();
      const sourceInfo = await lstat(source);
      if (!sourceInfo.isFile() || sourceInfo.isSymbolicLink()) {
        throw new Error("Import materialization source is not a safe regular file.");
      }
      if (expected && sourceInfo.size !== expected.bytes) throw new Error("Native import source changed from its issued transfer size.");
      await operation?.checkDisk(this.root, sourceInfo.size);
      if (!shareable) {
        await copyMutableFileIsolated(source, destination, expected ? { expectedSha256: expected.sha256 } : undefined);
        installedFiles += 1;
        installedBytes += sourceInfo.size;
        installedPhysicalBytes += sourceInfo.size;
        await installProgress(`Installed private ${basename(destination)}`);
        return;
      }
      const sourceHash = await streamFileSha256(source);
      const existed = await verifiedExistingBlob(
        join(this.root, ".blobs", sourceHash),
        sourceHash
      );
      const hash = await this.storeFileAsBlob(source);
      await this.linkBlobTo(hash, destination, operation);
      const target = await stat(destination);
      installedFiles += 1;
      installedBytes += sourceInfo.size;
      if (!existed) installedPhysicalBytes += sourceInfo.size;
      if (target.nlink > 1) installedSharedBytes += sourceInfo.size;
      else installedPhysicalBytes += sourceInfo.size;
      await installProgress(`Installed ${basename(destination)}`);
    };
    const materializeReference = async (
      hash: string,
      destination: string,
      shareable = true
    ): Promise<void> => {
      await installProgress(`Linking ${basename(destination)}`);
      operation?.signal.throwIfAborted();
      const source = join(this.root, ".blobs", hash);
      const info = await stat(source);
      if (shareable) {
        await this.linkBlobTo(hash, destination, operation);
      } else {
        await operation?.checkDisk(this.root, info.size);
        await copyMutableFileIsolated(source, destination, {
          expectedSha256: hash
        });
      }
      const target = await stat(destination);
      installedFiles += 1;
      installedBytes += info.size;
      if (shareable && target.nlink > 1) installedSharedBytes += info.size;
      else installedPhysicalBytes += info.size;
      await installProgress(`Linked ${basename(destination)}`);
    };
    const installSubstrate = async (
      prefix: string,
      paths: Set<string>,
      destination: string
    ): Promise<void> => {
      for (const relative of [...paths].sort()) {
        const archiveName = `${prefix}/${relative}`, miniRole = nativeMini && prefix.startsWith("mutable/");
        await materializeFile(
          entryPath(archiveName),
          join(destination, ...relative.split("/")),
          // Active pointers change as learning commits later generations.
          // Content-addressed generation manifests and blobs remain shareable.
          !miniRole && !(prefix.endsWith("/current") && relative === "manifest.json") &&
            !(prefix.startsWith("mutable/") && relative === "replay.sqlite3"),
          miniRole ? { bytes: archive.entries.get(archiveName)!.uncompressedBytes, sha256: checksums.get(archiveName)! } : undefined
        );
      }
    };
      await installProgress("Creating private import staging identity");
      operation?.signal.throwIfAborted();
      await awaitAllOrThrow([
        mkdir(join(directory, "snapshots"), { recursive: true }),
        mkdir(join(directory, "engine"), { recursive: true })
      ]);
      let miniReboundRoot: string | undefined;
      if (nativeMini && rekeyed) {
        const targetEngine = importedEngineFor("current");
        await installSubstrate("mutable/current", currentMutableStatePaths, join(targetEngine, "state"));
        miniReboundRoot = await rebindMiniCopiedIdentity(miniArchivePaths("current"), targetEngine, bundledBrainId, imported.id,
          imported.name, { ...catalogOptions, checkDisk: async bytes => { await operation?.checkDisk(this.root, bytes); } });
        engineValue = JSON.parse(miniReboundRoot) as unknown;
      }
      const importCatalogOptions = (scope: "current" | "origin", sameIdentity: boolean) => ({
        ...catalogOptions, sameIdentity, ...(nativeMini ? { miniMetadataPath: miniArchivePaths(scope).metadataPath,
          miniBoundaryDirectory: archive.root, miniStateDirectory: miniArchivePaths(scope).stateDirectory } : {})
      });
      let importedCatalog: WholeBrainCatalogAdoption | undefined;
      if (!nativeViews) {
      importedCatalog = await adoptWholeBrainCatalog(join(archive.root, "catalog", "current"), sourceCatalogMetadata,
        engineValue, imported.id, importCatalogOptions("current", !rekeyed));
      const importedOriginCatalog = await adoptWholeBrainCatalog(join(archive.root, "catalog", "origin"), originEngineValue,
        originEngineValue, importedOrigin.id, importCatalogOptions("origin", true));
      if (isRecord(engineValue)) for (const field of ["whole_brain_catalog", "whole_brain_catalog_lineage"] as const) {
        if (Object.hasOwn(importedCatalog.metadata, field)) engineValue[field] = importedCatalog.metadata[field]; else delete engineValue[field];
      }
      for (const [catalog, targetEngine] of [[importedCatalog, join(directory, "engine")], [importedOriginCatalog, join(directory, "engine", "origin")]] as const) {
        for (const file of catalog.files.values()) {
          if (!safeWholeBrainCatalogPath(file.relativePath)) throw new Error("Unsafe imported catalog destination.");
          const target = join(targetEngine, ...file.relativePath.split("/"));
          if (file.sourcePath) await materializeFile(file.sourcePath, target);
          else {
            operation?.signal.throwIfAborted(); await operation?.checkDisk(this.root, file.bytes);
            const existed = await verifiedExistingBlob(join(this.root, ".blobs", file.sha256), file.sha256);
            const hash = await this.storeBlob(Buffer.from(file.contents!));
            if (hash !== file.sha256) throw new Error("Generated inert catalog lineage changed before import publication.");
            if (!existed) installedPhysicalBytes += file.bytes;
            await materializeReference(hash, target);
          }
        }
      }
      } else {
        for (const scope of ["current", "origin"] as const) {
          const view = nativeViews[scope], targetId = scope === "current" ? imported.id : importedOrigin.id;
          const targetEngine = importedEngineFor(scope);
          await mkdir(targetEngine, { recursive: true });
          if (scope === "current" && rekeyed) {
            if (!this.ultraPortability) throw new Error("Native collision import requires its supervised complete-parent identity staging host.");
            nativeImportStage = join(await realpath(directory), `.native-import-${randomUUID()}`);
            const receipt = await stageUltraCompleteRebind(this.ultraPortability, view.engine, nativeImportStage,
              bundledBrainId, imported.id, { ...this.catalogReadOptions(operation?.signal, false), targetName: imported.name,
                checkDisk: async bytes => { if (operation) await operation.checkDisk(this.root, bytes); else await ensureDiskReserve(this.root, bytes); } });
            for (const file of verifiedUltraRebindFiles(receipt)) await materializeFile(file.sourcePath,
              join(targetEngine, ...file.relativePath.split("/")), false, file);
            engineValue = (await readWholeBrainCatalogMetadata(join(targetEngine, "brain.json"), this.catalogReadOptions(operation?.signal))).value;
          } else {
            await stageUltraStateFiles(view.archive, targetEngine, { ...this.catalogReadOptions(operation?.signal, false),
              checkDisk: async bytes => { if (operation) await operation.checkDisk(this.root, bytes); else await ensureDiskReserve(this.root, bytes); } });
          }
          for (const [relative, source] of view.extraFiles) {
            // Collision staging already rebound current executable owners and
            // rebuilt its catalog/conversation. Original authorship and inert
            // events are the only remaining source-owned additions here.
            if (scope === "current" && rekeyed && relative !== "events.sqlite3" && relative !== "ultra-connected-origin.json" && !relative.startsWith("origin/ultra-runtime-identities/")) continue;
            const target = join(targetEngine, ...relative.split("/"));
            if (await pathExists(target)) {
              if (await streamFileSha256(target) !== await streamFileSha256(source)) throw new Error("Native import source provenance collides with a different saved file.");
            } else await materializeFile(source, target, false);
          }
          await collectUltraStateFiles(targetEngine, targetId, this.catalogReadOptions(operation?.signal, false));
        }
        if (nativeImportStage) { await removeTreeWithRetry(nativeImportStage); nativeImportStage = undefined; }
      }
      for (const scope of ["current", "origin"] as const) {
        const targetEngine = importedEngineFor(scope);
        for (const [local, source] of importedTaskClosures.get(scope) ?? []) {
          const target = join(targetEngine, ...local.split("/"));
          await materializeFile(source, target, false);
          if (await streamFileSha256(target) !== checksums.get(`mcp-tasks/${scope}/${local}`)) throw new Error("MCP task import source changed before exact custody publication.");
        }
        await mcpTaskCustodyFiles(targetEngine, this.mcpTaskOptions(operation));
      }
      if (hasConversationLedger) {
        await ConversationLedger.clone(
          archive.root,
          directory,
          bundledBrainId,
          imported.id
        );
      }
      if (hasNeuralConversationLedger && !nativeViews) {
        const source = entryPath("conversation/neural-ledger.sqlite3");
        const destination = join(directory, "engine", "conversation.sqlite3");
        const info = await lstat(source);
        await operation?.checkDisk(this.root, info.size);
        await copyMutableFileIsolated(source, destination);
        rekeyNeuralConversationLedger(destination, imported.id);
        validateNeuralConversationLedger(destination, imported.id, engineValue);
      }
      if (hasOriginNeuralConversationLedger && !nativeViews) {
        await materializeFile(
          entryPath("origin/conversation/neural-ledger.sqlite3"),
          join(directory, "engine", "origin", "conversation.sqlite3"), false
        );
      }
      for (const scope of ["current", "origin"] as const) {
        for (const path of operationalIntentPaths[scope]) {
          await materializeFile(entryPath(path), join(directory, "engine",
            ...(scope === "origin" ? ["origin"] : []), "operational-tool-intents", basename(path)), false);
        }
        for (const [relative, source] of actionEvidencePaths[scope]) {
          await materializeFile(source, join(directory, "engine", ...(scope === "origin" ? ["origin"] : []),
            "action-result-learning", ...relative.split("/")), false);
        }
        for (const [relative, source] of agentDataPaths[scope]) {
          await materializeFile(source, join(directory, "engine", ...(scope === "origin" ? ["origin"] : []),
            ...relative.split("/")), false);
        }
        for (const [relative, source] of evolutionPaths[scope]) {
          await materializeFile(source, join(directory, "engine", ...(scope === "origin" ? ["origin"] : []), ...relative.split("/")), false);
        }
      }
      await rekeyActionEvidenceJobs(join(directory, "engine"), imported.id);
      await associateSavedAgentOperations(join(directory, "engine"), imported.id, this.catalogReadOptions(operation?.signal));
      if (agentDataPaths.origin.size) await associateSavedAgentOperations(join(directory, "engine", "origin"), imported.id,
        this.catalogReadOptions(operation?.signal));
      if (names.has("evolution/host/archive.json")) {
        await materializeFile(entryPath("evolution/host/archive.json"), join(directory, "evolution", "archive.json"), false);
      }
      if (hasActivityLedger) {
        await BrainActivityLedger.clone(
          archive.root,
          directory,
          bundledBrainId,
          imported.id
        );
        const importedActivity = await BrainActivityLedger.open(directory, imported.id);
        try {
          importedActivity.appendJournals(importedJournalEntries);
        } finally {
          importedActivity.close();
        }
      } else {
        await BrainActivityLedger.replace(
          directory,
          imported.id,
          importedJournalEntries,
          importedTrainingSources
        );
      }
      const importedActivity = await BrainActivityLedger.open(directory, imported.id);
      try {
        imported.activity = importedActivity.getSummary();
      } finally {
        importedActivity.close();
      }
      let importedDocument = JSON.stringify(imported, null, 2);
      await operation?.checkDisk(this.root, Buffer.byteLength(importedDocument));
      for (const [prefix, artifactIndex, artifactBrainId, artifactEngine] of [
        ["artifacts", importedArtifactIndex, imported.id, join(directory, "engine")],
        ["origin/artifacts", originArtifactIndex, importedOrigin.id, importedEngineFor("origin")]
      ] as const) {
      if (artifactIndex) {
        const artifactDirectory = join(artifactEngine, "artifacts");
        await mkdir(artifactDirectory, { recursive: true });
        const materialized = new Set<string>();
        for (const artifact of artifactIndex.artifacts) {
          const name = basename(artifact.relativePath);
          if (materialized.has(name)) continue;
          materialized.add(name);
          await materializeFile(
            entryPath(`${prefix}/files/${name}`),
            join(artifactDirectory, name)
          );
        }
        if (names.has(`${prefix}/index.sqlite3`)) {
          const ledgerPath = ArtifactIndexStore.databasePath(artifactDirectory);
          await materializeFile(entryPath(`${prefix}/index.sqlite3`), ledgerPath, false);
          const database = new DatabaseSync(sqliteFilename(ledgerPath));
          try { database.prepare("UPDATE meta SET value=? WHERE key='brainId'").run(artifactBrainId); }
          finally { database.close(); }
          const ledger = await ArtifactIndexStore.open(artifactDirectory, artifactBrainId);
          try { ledger.integrity(); } finally { ledger.close(); }
        } else {
          await ArtifactIndexStore.replace(artifactDirectory, artifactBrainId, artifactIndex.artifacts);
        }
      }
      }
      if (engineMaterialized && !nativeMss) {
        if (resolvedReferences) {
          await materializeReference(
            resolvedReferences.currentCore,
            join(directory, "engine", "core.safetensors"),
            false
          );
          await materializeReference(
            resolvedReferences.currentPlasticity,
            join(directory, "engine", "plasticity.safetensors"),
            false
          );
        } else {
          await materializeFile(
            tensorPaths["tensors/core.safetensors"]!,
            join(directory, "engine", "core.safetensors"),
            false
          );
          await materializeFile(
            tensorPaths["tensors/plastic.safetensors"]!,
            join(directory, "engine", "plasticity.safetensors"),
            false
          );
        }
      }
      if (engineMaterialized && verifiedPackedCurrent) {
        const packedDirectory = join(directory, "engine", "packed-ternary");
        await mkdir(packedDirectory, { recursive: true });
        for (const [name, sourcePath] of verifiedPackedCurrent.files) {
          const referenceHash = packedDeclaration?.references?.current[name];
          if (referenceHash) {
            await materializeReference(referenceHash, join(packedDirectory, name));
          } else {
            await materializeFile(sourcePath, join(packedDirectory, name));
          }
        }
      }
      if (currentSubstratePaths.size > 0) {
        await installSubstrate(
          "substrate/current",
          currentSubstratePaths,
          join(directory, "engine", "substrate")
        );
      }
      if (currentMutableStatePaths.size > 0 && !miniReboundRoot) {
        await installSubstrate(
          "mutable/current",
          currentMutableStatePaths,
          join(directory, "engine", "state")
        );
      }
      for (const scope of ["current", "origin"] as const) {
        const engine = importedEngineFor(scope);
        for (const name of names) {
          if (!name.startsWith(`concept-views/${scope}/`)) continue;
          const file = name.slice(`concept-views/${scope}/`.length);
          await validateConceptIdViewFile(entryPath(name), file);
          await materializeFile(entryPath(name), join(engine, "state", "concept-id-views", file), false);
        }
        const working = `working/${scope}/working-memory.sqlite3`;
        if (names.has(working)) {
          await materializeFile(entryPath(working), join(engine, "state", "working-memory.sqlite3"), false);
        }
        if (jointPaths[scope].size) {
          await installSubstrate(`joint/${scope}`, jointPaths[scope], join(engine, "state", "ingestion-joint"));
        }
      }
      if (engineMaterialized && !nativeViews) {
        operation?.signal.throwIfAborted();
        const saved = await readWholeBrainCatalogMetadata(entryPath("state/engine.json"), this.catalogReadOptions(operation?.signal));
        let engineDocument = nativeMini ? miniReboundRoot ?? saved.raw.toString("utf8") : nativeBasic && rekeyed
          ? await rebindBasicCopiedIdentity(archive.root, join(directory, "engine"), saved.raw, imported.id, imported.name, {
              ...this.catalogReadOptions(operation?.signal), checkDisk: async bytes => { if (operation) await operation.checkDisk(this.root, bytes); else await ensureDiskReserve(this.root, bytes); },
              resolvePath: path => entryPath(path === "brain.json" ? "state/engine.json" : `mutable/current/${safeMutableStateRelativePath(path.slice("state/".length))}`)
            })
          : rewriteNativeIdentity(saved.raw.toString("utf8"), imported.id, imported.name);
        if (rekeyed) engineDocument = rewriteNativeCatalogFields(engineDocument, importedCatalog!.metadata);
        if ((nativeBasic || nativeMini) && isRecord(engineValue)) Object.assign(engineValue, JSON.parse(engineDocument));
        await operation?.checkDisk(this.root, Buffer.byteLength(engineDocument));
        await atomicWrite(
          join(directory, "engine", "brain.json"),
          engineDocument
        );
      }
      if (!nativeMss && isRecord(originEngineValue) && originEngineValue.format === "omni-cortex-engine") {
        if (resolvedReferences) {
          await materializeReference(
            resolvedReferences.originCore,
            join(directory, "engine", "origin", "core.safetensors")
          );
          await materializeReference(
            resolvedReferences.originPlasticity,
            join(directory, "engine", "origin", "plasticity.safetensors")
          );
        } else {
          await materializeFile(
            tensorPaths["origin/tensors/core.safetensors"]!,
            join(directory, "engine", "origin", "core.safetensors")
          );
          await materializeFile(
            tensorPaths["origin/tensors/plastic.safetensors"]!,
            join(directory, "engine", "origin", "plasticity.safetensors")
          );
        }
      }
      if (
        isRecord(originEngineValue) &&
        originEngineValue.format === "omni-cortex-engine" &&
        verifiedPackedOrigin
      ) {
        const packedDirectory = join(directory, "engine", "origin", "packed-ternary");
        await mkdir(packedDirectory, { recursive: true });
        for (const [name, sourcePath] of verifiedPackedOrigin.files) {
          const referenceHash = packedDeclaration?.references?.origin[name];
          if (referenceHash) {
            await materializeReference(referenceHash, join(packedDirectory, name));
          } else {
            await materializeFile(sourcePath, join(packedDirectory, name));
          }
        }
      }
      if (originSubstratePaths.size > 0) {
        await installSubstrate(
          "substrate/origin",
          originSubstratePaths,
          join(directory, "engine", "origin", "substrate")
        );
      }
      if (originMutableStatePaths.size > 0) {
        await installSubstrate(
          "mutable/origin",
          originMutableStatePaths,
          join(directory, "engine", "origin", "state")
        );
      }
      if (!nativeViews && isRecord(originEngineValue) && originEngineValue.format === "omni-cortex-engine") {
        await materializeFile(
          entryPath("origin/state/engine.json"),
          join(directory, "engine", "origin", "brain.json"), !nativeMini
        );
      }
      for (const [scope, state, targetEngine, metadataPath, corePath, plasticPath, targetBrainId] of [
        ["current", engineValue, join(directory, "engine"), "state/engine.json", "tensors/core.safetensors", "tensors/plastic.safetensors", imported.id],
        ["origin", originEngineValue, importedEngineFor("origin"), "origin/state/engine.json", "origin/tensors/core.safetensors", "origin/tensors/plastic.safetensors", importedOrigin.id]
      ] as const) {
        if (!nativeViews) await snapshotNativeExecution(join(archive.root, "execution", scope), targetEngine, {
          sourceBrainId: scope === "current" ? bundledBrainId : String((state as Record<string, unknown>).brain_id), targetBrainId,
          metadataPath: entryPath(metadataPath), ...(nativeMini ? { miniJournal: miniArchivePaths(scope) } : nativeBasic ? { basicStateDirectory: join(archive.root, "mutable", scope) } :
            { neuralPaths: { "core.safetensors": tensorPaths[corePath]!, "plasticity.safetensors": tensorPaths[plasticPath]! } }),
          signal: operation?.signal, checkDisk: async bytes => { await operation?.checkDisk(this.root, bytes); }
        });
        for (const [relative, source] of appAuditPaths[scope]) {
          await materializeFile(source, join(targetEngine, ...relative.split("/")), false);
        }
        await savedAppObservationAuditFiles(state, targetEngine, { signal: operation?.signal });
      }
      const retainedLearningWorkspace = await learningWorkspaceArchive(join(archive.root, "learning-workspace"));
      if (retainedLearningWorkspace) {
        const declared = [...names].filter(name => name.startsWith("learning-workspace/"));
        if (declared.length !== retainedLearningWorkspace.files.size || declared.some(name => !safeLearningWorkspacePath(name.slice(19)) || !retainedLearningWorkspace.files.has(name.slice(19)))) throw new Error("The .omni learning workspace differs from its verified inventory.");
        await adoptLearningWorkspace(retainedLearningWorkspace, directory, imported.id, {
          signal: operation?.signal, checkDisk: async bytes => { await operation?.checkDisk(this.root, bytes); },
          admitMetadata: this.teacherMetadataAdmission(operation?.signal), retireCopiedTeacherAuthority: true
        });
      }
      for (const [scope, state, destinationEngine] of [
        ["current", engineValue, join(directory, "engine")],
        ["origin", originEngineValue, importedEngineFor("origin")]
      ] as const) {
        const prefix = `geometry/${scope}/`;
        const declared = [...names].filter((name) => name.startsWith(prefix));
        for (const name of declared) {
          const relative = name.slice(prefix.length);
          if (relative !== "evaluation/geometry-holdouts.json" &&
            !safeNapEvaluationPath(relative) &&
            !/^evaluation\/data\/[a-f0-9]{32}(?:\.[A-Za-z0-9_-]+)?$/.test(relative)) {
            throw new Error("The .omni geometry holdout path is invalid.");
          }
          await materializeFile(entryPath(name), join(destinationEngine, ...relative.split("/")), false);
        }
        const verified = await savedGeometryHoldoutFiles(state, destinationEngine, operation?.signal);
        if (verified.size !== declared.length ||
          [...verified.keys()].some((relative) => !names.has(`${prefix}${relative}`))) {
          throw new Error("The .omni geometry holdout data does not match its sealed registration.");
        }
      }
      for (const path of names) {
        if (!path.startsWith("blobs/")) continue;
        const expected = path.slice("blobs/".length);
        const stored = await this.storeFileAsBlob(entryPath(path));
        if (stored !== expected) {
          throw new Error(`Content-addressed blob validation failed for ${path}.`);
        }
      }
      if (connectedArchive) await materializeConnectedArchive(connectedArchive, directory, {
        operation,
        onSharedBlob: async (expected, path) => {
          if (await this.storeFileAsBlob(path, operation) !== expected) throw new Error("Imported parent source blob checksum failed.");
        }
      });
      // Never publish a host identity whose saved metadata points at missing
      // catalog state. A collision preserves original registries as lineage;
      // it does not fabricate a current destination registry or activation.
      if (miniCurrent && miniOrigin) {
        for (const [scope, proof] of [["current", miniCurrent], ["origin", miniOrigin]] as const) {
          const engine = importedEngineFor(scope);
          const actual = await readSavedMiniRuntimeShapeFromPaths({ boundaryDirectory: directory,
            metadataPath: join(engine, "brain.json"), stateDirectory: join(engine, "state") }, scope === "current" ? imported.id : proof.brainId, catalogOptions);
          if (scope === "current" && rekeyed ? actual.miniState.coreSha256 !== proof.miniState.coreSha256 ||
              actual.parameterChecksum !== proof.parameterChecksum || actual.descriptor.sha256 !== proof.descriptor.sha256
            : actual.metadataSha256 !== proof.metadataSha256 || actual.stateGeneration !== proof.stateGeneration) {
            throw new Error("Installed Mini archive state differs from its verified extracted role closure.");
          }
          if (scope === "current" && rekeyed) {
            const rebound = await readWholeBrainCatalogMetadata(join(engine, "brain.json"), catalogOptions);
            if (isRecord(rebound.value) && rebound.value.native_execution != null) throw new Error("Copied Mini Root retained ancestral execution authority.");
            engineValue = rebound.value;
          }
        }
      }
      await collectWholeBrainCatalog(join(directory, "engine"), engineValue, this.catalogReadOptions(operation?.signal));
      await collectWholeBrainCatalogLineage(join(directory, "engine"), engineValue, this.catalogReadOptions(operation?.signal));
      await collectWholeBrainCatalog(importedEngineFor("origin"), originEngineValue, this.catalogReadOptions(operation?.signal));
      await collectWholeBrainCatalogLineage(importedEngineFor("origin"), originEngineValue, this.catalogReadOptions(operation?.signal));
      if (nativeViews?.current.originLayout === "sibling-ultra-origin") await verifyUltraConnectedOrigin(importedEngineFor("current"), imported.id,
        { ...this.catalogReadOptions(operation?.signal), allowAncestralIdentity: true });
      for (const snapshot of recoveryPoints) {
        for (const path of [...names].filter((name) =>
          name === `snapshots/${snapshot.id}.json` || name === `snapshots/${snapshot.id}.meta.json` ||
          name.startsWith(`snapshots/${snapshot.id}/`)).sort()) {
          await materializeFile(entryPath(path), join(directory, ...path.split("/")),
            !nativeMini && !/\.(?:json|sqlite3)$/.test(path), nativeMini ? {
              bytes: archive.entries.get(path)!.uncompressedBytes, sha256: checksums.get(path)!
            } : undefined);
        }
        if (!nativeMini || snapshot.brainId !== imported.id) await rekeySavedSnapshot(join(directory, "snapshots", snapshot.id), imported.id, snapshot.missingPayloads,
          catalogOptions, nativeMini ? join(archive.root, "snapshots", snapshot.id) : undefined);
      }
      await materializeFile(entryPath("origin/state/brain.json"), join(directory, "origin.json"));
      if (pluginArchive) {
        await this.pluginPortability!.adoptExternal(imported.id, pluginArchive);
      }
      await operation?.checkpoint({
        phase: "promoting",
        label: "Imported identity verified and ready",
        targetBrainId: imported.id,
        filesCompleted: installedFiles,
        filesTotal: installedFiles,
        logicalBytesCompleted: installedBytes,
        logicalBytesTotal: installedBytes,
        physicalBytesAdded: installedPhysicalBytes,
        sharedBytes: installedSharedBytes
      });
      operation?.signal.throwIfAborted();
      // The host document is the final identity commit record. Reserved
      // directories without it are not visible as half-installed brains.
      // Imports without their own saved setting get Auto, never this
      // installation's unrelated legacy global voice choices.
      await initializeInstanceVoice(directory, imported.id, "import-auto");
      const locallyAccounted = await this.accountCopiedAgentData(imported, "import", undefined, operation, importCustody);
      imported.config = locallyAccounted.config;
      importedDocument = JSON.stringify(imported, null, 2);
      await operation?.checkDisk(this.root, Buffer.byteLength(importedDocument));
      await this.toolPermissionStore.replaceIdentity(
        imported.id,
        imported.toolPermissions ?? DEFAULT_TOOL_PERMISSIONS
      );
      // Policy and actual local storage admission precede the final host
      // identity. Its exact hash resolves a lost atomic-write acknowledgement
      // without mistaking a committed import for a disposable staging folder.
      await importCustody.expectPublication(sha256(importedDocument));
      await assertArchiveSourceFences(imported.id);
      await atomicWrite(this.documentPath(imported.id), importedDocument);
      await importCustody.complete();
      const completed = clone(await this.get(imported.id));
      await this.observeCommittedBrain(completed);
      this.agentDataInstallations.delete(completed.id);
      return completed;
    } catch (error) {
      // The actual final identity may have committed before its return ACK.
      // Resolve that fact before auxiliary policy/plugin removal or deletion.
      if (!nativeImportStage || pendingUltraStageRetirement(error) !== nativeImportStage) {
        try {
          await importCustody.writerUnwound();
          const disposition = await importCustody.abort();
          if (disposition.state === "published") {
            const completed = clone(await this.get(imported.id));
            await this.observeCommittedBrain(completed); this.agentDataInstallations.delete(imported.id);
            return completed;
          }
          if (disposition.state === "removed") {
            await this.pluginPortability?.removeBrain(imported.id).catch(() => undefined);
            await this.toolPermissionStore.removeIdentity(imported.id).catch(() => undefined);
            this.agentDataInstallations.delete(imported.id);
          }
        } catch (cleanupError) {
          if (error instanceof Error) Object.assign(error, { recoverable: true, cleanupError });
        }
      }
      throw error;
    }
  }
}
