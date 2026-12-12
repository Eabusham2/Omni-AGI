import { createHash, randomUUID } from "node:crypto";
import { isDeepStrictEqual } from "node:util";
import { connectedMiniFileProfile, connectedMiniStockMediaProfile, isConnectedMiniMediaName,
  readConnectedMiniGifCensus, readConnectedMiniPcmWavHeader,
  isConnectedMiniTextName, isConnectedMiniJsonlName, isConnectedMiniParquetName, isConnectedMiniArrowName, isConnectedMiniPdfName,
  isConnectedMiniSqliteName, isOwnedConnectedMiniSqliteSnapshot, isConnectedMiniDocumentKind,
  type ConnectedMiniFileKind, type ConnectedMiniGifCensus,
  type ConnectedMiniPcmWavGeometry, checkedConnectedMiniPreparedJsonl, connectedMiniPreparedJsonlPath,
  type ConnectedMiniPreparedJsonl, checkedConnectedMiniParserAlias, connectedMiniAliasKind, type ConnectedMiniParserAlias,
  checkedConnectedMiniEmptyMediaParser, type ConnectedMiniWebSource } from "./miniConnectedFileEncode";
import { checkedConnectedMiniMediaAssets, checkedConnectedMiniPreparedMedia, connectedMiniParserMediaPath } from "./miniConnectedParserMedia";
import { nativeEvolutionSelectionCustody, validateNativeEvolutionRuntimeSelection,
  type VerifiedNativeEvolutionSelection } from "./ultraNativeEvolution";
import { transferNativeEvolutionAuthority, type NativeEvolutionAuthorityTransfer } from "./nativeEvolutionAuthority";
import { checkedMiniFactorInstallation, checkedMiniFactorRecovery, checkedMiniFactorSelection, requireMiniFactorSuspension,
  type MiniFactorInstallAttempt, type MiniFactorInstallExpectation, type MiniFactorInstallSelection, type MiniFactorRecovery } from "./miniFactorInstallation";
import { checkedMiniNapInstalled, checkedMiniNapInstallSelection, checkedMiniNapRecovery, requireMiniNapSuspension,
  type MiniNapInstallAttempt, type MiniNapInstallExpectation, type MiniNapInstallSelection, type MiniNapRecovery } from "./miniConnectedNapInstallation";
import { originalAuthorizedToolIntentReceipt, persistAuthorizedToolIntent } from "./toolIntentJournal";
import { miniTypedUtilityOutput, miniUtilityEvidenceRoute } from "./miniConnectedUtilityEvidence";
import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";
import { weightSpaceActionSchemas } from "../shared/weightSpace";
import { isNativeUnlearningAction } from "../shared/nativeUnlearning";
import { isSideChatForkId } from "../shared/sideChat";
import { ConversationLedger } from "./conversationLedger";
import { requireUltraWorkstationReady } from "../shared/ultraReadiness";
import { collectUltraStateFiles } from "./ultraStatePortability";
import { readUltraInspectionSource, type UltraInspectionSourceProof } from "./ultraInspectionSource";
import { prepareUltraFullMerge, requirePreparedUltraFullMerge } from "./ultraFullMergeHost";
import { requireFullMergeAssemblyArchitecture, requireLiveFullMergeArchitecture } from "./fullMergeArchitecture";
import { requireNoMiniRuntimeEvidence } from "../shared/brainArchitecture";
import { BASIC_FRESH_HARDWARE_TIER, BASIC_MATERIAL_BIRTH_POLICY, basicMaterialBirthInput,
  canonicalBasicData, validateBasicNativeArchitectureDescriptor } from "./basicNativeArchitecture";
import { MINI_FRESH_HARDWARE_TIER, miniRuntimeProfileForBpw, validateMiniNativeArchitectureDescriptor } from "./miniNativeArchitecture";
import { DEFAULT_MINI_BPW, isMiniBpwPreset } from "../shared/miniBpw";
import { validateUltraConnectedNativeArchitectureDescriptor } from "./ultraConnectedArchitecture";
import { ultraPointer } from "./executionCheckpointPortability";
import { readWholeBrainCatalogMetadata, wholeBrainCatalogCanonical, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { basicCheckpointSource, checkedBasicCheckpointBinding, type BasicNeuralCheckpointReceipt } from "./basicCheckpoint";
import type { UltraCatalogStatePointer } from "../shared/wholeBrainInspection";
import { AsyncLocalStorage } from "node:async_hooks";
import { nativeContextMeasurement, type NativeContextMeasurement } from "../shared/liveContextTelemetry";
import { acceptOwnedContext, ownedContextObservation } from "./liveContextOwner";
import { lookup } from "node:dns/promises";
import { constants as fsConstants, createReadStream, existsSync, fstatSync, lstatSync, realpathSync } from "node:fs";
import { normalizeConceptIdView } from "../shared/conceptIdView";
import { chatTurnKey } from "../shared/chatTurnKey";
import { completedInheritedTurn, type InheritedInputAlias } from "./inheritedChatReconciliation";
import { chatInputCapacity, cleanChatInput } from "../shared/chatInput";
import { checkedChatInputProvenance, type ChatInputProvenance, type NativeAppChatInput } from "../shared/chatInputProvenance";
import { normalizeCognitionProgress } from "../shared/cognition";
import type { BestWorkSteeringRequest } from "../shared/bestWorkSteering";
import { measuredPonderTrace, type NativePonderEpisodeFrame } from "../shared/ponderEpisode";
import { normalizePublicReplyTextBinding } from "./publicReplyAnchors";
import { normalizePonderSelfReportDelta, validatePonderSelfReport,
  type PonderSelfReport } from "../shared/ponderSelfReport";
import { nativeMediaTimeline } from "../shared/nativeMediaTimeline";
import { apiTeacherMediaFiles, checkedApiTeacherMediaCoverage, validateApiTeacherMediaLesson,
  verifyApiTeacherMediaFile } from "./apiTeacherMedia";
import type { ApiTeacherMediaLesson, ApiTeacherMediaCoverage, ApiTeacherMediaKind } from "../shared/apiTeacherMedia";
import type { TemporarySteeringContext } from "./temporarySteeringContext";
import { completedChatToolObservationPayload, createChatToolObservation, type ChatToolObservation, type ChatToolObservationReceipt } from "./chatToolObservation";
import { bestWorkDeferredAgentArguments, isBestWorkDeferredAgent, issueBestWorkDeferredEffect,
  requireBestWorkDeferredDispatch, requireBestWorkDeferredEffect, retireBestWorkDeferredEffect, type BestWorkDeferredEffect } from "./bestWorkDeferredEffect";
import { readWebImageActionEvidence } from "./webImageService";
import type { WebImageSelection } from "../shared/webImages";
import { CompletedActionEvidenceStore, actualTerminalToolOutcome, actionEvidenceFileHash, validateActionEvidenceReceipt,
  type CompletedActionEvidenceJob, type CompletedActionEvidenceReceipt } from "./completedActionEvidence";
import { receivedChatInputStreamEvent, receivedChatInputFromLedger, type ChatInputReceiptExpectation } from "./chatInputReceipt";
import { expectedChatInputHash, observedChatInputHash, nativeAudioMessageSource, verifiedNativeAudioInput, verifiedNativeAudioReceipt } from "./nativeAudioIdentity";
import type { NativeAudioInput } from "../shared/nativeAudioChat";
import { nativeAudioMessageInfo } from "../shared/nativeAudioChat";
import type { NativeAudioCaptureLeaseRequest } from "./nativeAudioChat";
import {
  lstat,
  mkdir,
  mkdtemp,
  open,
  readFile,
  readdir,
  realpath,
  rm,
  stat,
  statfs,
  writeFile
} from "node:fs/promises";
import { isIP } from "node:net";
import { availableParallelism, freemem } from "node:os";
import { basename, dirname, extname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { performance } from "node:perf_hooks";
import { EventEmitter } from "node:events";
import { TrainingEventRecorder } from "./trainingEventRecorder";
import { cleanupCancelledInlineStage } from "./inlineCancellationCleanup";
import { InstanceLifecycleController, type InstanceRuntimeReplacement } from "./instanceLifecycleController";
import { InstanceContinuationDetachedError } from "./instanceContinuationDetached";
import type { NativeTurnStatus } from "./nativeTurnStatus";
import { isLocalNonEffectResumeFrontier, type InstanceLifecycleState, type InstanceResumeFrontier } from "../shared/instanceLifecycle";
import type { InstanceLoadFit, InstanceResumeAttachment, NativeInstanceStatus, NativeInheritedPresentation } from "../shared/instanceLifecycleApi";
import { readSavedMiniRuntimeShape, savedRuntimeShape, type MiniApplicationCheckpointBinding } from "./savedRuntimeShape";
import { getHeapStatistics } from "node:v8";
import { DatabaseSync } from "node:sqlite";
import toolCatalog from "../../tools/catalog.json";
import { catalogActionInputs } from "./catalogActionInputs";
import { describeRegisteredTools, registeredActionTitles, registeredToolIcon, registeredActionIcons } from "./toolDescriptions";
import { triggerScheduleActionSchemas } from "../shared/triggerToolSchemas";
import { MODEL_TOOL_ACTIONS, modelToolActionSchemas } from "../shared/modelToolAuthoring";
import { STUDIO_CONFIGURE_ACTIONS, studioSettingsActionSchemas } from "../shared/studioSettings";
import { adobeToolSchemas } from "./adobeCapabilityPack";
import { PROCESS_MEMORY_WORKSPACE_ACTIONS, processMemoryWorkspaceSchemas } from "../shared/processMemoryWorkspace";
import type {
  ActionEvent,
  AgentMergeFilePreview,
  AgentMergePreview,
  AgentMergeSubstratePreview,
  BrainConfig,
  ArchitectureChoice,
  BrainDocument,
  BrainRuntimeCard,
  BrainSnapshotSummary,
  BuildResourceStartRequest,
  BuildRecipe,
  ChatCancellationState,
  ChatGenerationEnd,
  ChatNoReplyReason,
  ChatMessage,
  ChatQueueState,
  ChatResult,
  CreateBrainRequest,
  DataIngestionPolicy,
  DatasetEntryReceipt,
  DatasetManifest,
  DatasetManifestEntry,
  DatasetProgressGeneration,
  DatasetStartRequest,
  FeedbackRequest,
  FreshAttentionResult,
  HardwareTier,
  IdleCycleResult,
  ImportUrlRequest,
  IngestWebRequest,
  IngestResult,
  JournalEntry,
  LiveObservationCaptureMode,
  LiveObservationControl,
  LiveObservationControlRequest,
  LiveObservationControlResolution,
  LiveObservationEvent,
  LiveObservationModality,
  LiveObservationPacket,
  LiveObservationPacketResult,
  LiveObservationSession,
  LiveObservationSessionStartRequest,
  ModalityGenerateRequest,
  NeuralSpeechGenerateRequest,
  NeuralModalityCapabilities,
  ModalityPreview,
  PersistedSubstrateOverview,
  PersistedDataIngestionPolicy,
  RuntimeHealth,
  RuntimeJob,
  RuntimeJobEvent,
  StructuredAction,
  SubstratePage,
  SubstrateQuery,
  ToolPermissionLevel,
  ToolPermissionRecord,
  TrainingCoverage,
  TrainingSource,
  WebCrawlRequest,
  WebCrawlResult,
  WorkspaceLearningStatus,
  WorkspaceSnapshot,
  WorkingMemoryPlanRequest,
  WorkingMemoryResourcePlan
} from "../shared/types";
import type { CortexPage, CortexQuery, CortexActivityQuery, CortexActivity } from "../shared/cortexInspection";
import type { RouterSpikeActivity, RouterSpikeQuery } from "../shared/routerActivity";
import { checkedRouterSpikeActivity, validateRouterSpikeQuery } from "./routerSpikeProtocol";
import { INLINE_MEDIA_DATA_URL_CHARACTER_LIMIT } from "../shared/mediaTransport";
import { recordNeuralChat } from "./presentationChat";
import { validateBuildRecipe } from "./catalogInstaller";
import { BrainRepository, DEFAULT_TOOL_PERMISSIONS, assertNativeOmniEngineState, assertSoloMiniFullMergeParent,
  type MiniConnectedIdentityStageInput, type NativeEvolutionInstallationWriter } from "./brainRepository";
import { FullBrainMergeCoordinator, type FullMergeAssemblyInput } from "./fullBrainMerge";
import type { FullMergeProgress, FullMergeStartRequest, FullMergePendingIngestion, FullMergeResumeIngestionRequest } from "../shared/fullMerge";
import { adoptFullMergeHostState, fullMergeHistory, mergeCanonical, sealFullMergeParent, validateFullMergeReview, verifyConnectedNativeOrigin } from "./fullMergeHost";
import { adoptFullMergeActionEvidence } from "./fullMergeActionEvidence";
import { adoptFullMergeLearningWorkspace } from "./fullMergeLearningWorkspace";
import { adoptFullMergeMcpApps } from "./fullMergeMcpApps";
import type { HostReceiveMemoryReading, HostReceiveRamLease, HostResultStorageLease, SharedRamSelection, SharedResourceRegistry, ChatOutputRamReview,
  AgentParentOutputEpochCarry, CheckpointAgentRamCarry, CheckpointAgentRamWorkerReview } from "./sharedResourceRegistry";
import type { BestWorkCheckpointRamAuthority, BestWorkCheckpointRamQuery } from "../shared/bestWorkCheckpointRam";
import type { BrainResourceUpdateScope } from "../shared/types";
import { ChatOutputReceiveExpectation, issueChatOutputReceiveExpectation, issueMainChatResultCustody, chatResultCopyForecast, chatOutputCustodyFor,
  latestConnectedMiniCommittedChat, readRecoveredMiniInlineArtifact, readSelectedMiniAttributedInput, readSelectedMiniInferenceCount, selectedMiniCaptureResumeIsEffectFree, selectedMiniVisualRequiresExplicitResume,
  withConnectedMiniCommittedChatReceipt, verifySelectedMiniNeuralVisualPause, withSelectedMiniIdleTool,
  type ConnectedMiniCommittedChatReceiptProof, type ConnectedMiniIdleSpeechProof,
  type MainChatResultCustody, type ChatOutputConfigurationApplyPermit, type ChatOutputRamAuthority, type ChatOutputReviewHold } from "./chatOutputCustody";
import { ChatOutputReceiveSource } from "./chatOutputReceive";
import { MiniConnectedVisualPauseFlight, checkedMiniConnectedRecorderAdmission, connectedMiniRecorderMime,
  type MiniConnectedCapturePrevious, type MiniConnectedRecorderAdmission } from "./miniConnectedVisualPause";
import { issueChatOutputDocumentRead, type ChatOutputDocumentRead } from "./chatOutputDocumentRead";
import { captureChatOutputProjection } from "./chatOutputProjectionGuard";
import { retryNonDesktopChatOutputCleanup } from "./chatOutputNonDesktop";
import { requireAgentParentExecution, type AgentParentExecution } from "./toolExecutor";
import { requireAgentParentOutputScope, type AgentParentOutputEnvironment, type AgentParentOutputScope } from "./agentOutputTransfer";
import { withBrainWrite } from "./brainWriteCoordinator";
import { acquireCrawlSourceLease, bindConnectedMiniCrawlDataset, releaseCrawlSourceLease, type CrawlSourceLease } from "./crawlSourceLease";
import { decideWebSource, guardLeasedWebSource, makeWebLearningPolicy, normalizeLearningUrl, publicationFromHtml,
  webUrlWithinScope, WebScopeExclusion, type WebCrawlControl, type WebIngestContext } from "./webLearningPolicy";
import type { WebLearningPolicy, WebSourceProvenance } from "../shared/learning";
import { admittedExperienceLearning, type AdmittedExperienceLearningReceipt } from "./admittedExperienceLearning";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";
import { initialCapabilityCurriculumPacks } from "./initialCapabilityCurriculum";
import { declaredInitialNativeCurriculumReplay, validateInitialNativeCurriculumReplayReceipt,
  type InitialNativeCurriculumReplayPack } from "./initialNativeCurriculumReplay";
import { weightLessonFormat } from "./weightSpaceCapabilityPack";
import type { PersonalizedBuildMaterialService } from "./personalizedBuildMaterial";
import { personalizedBuildChoice, exactInitialLearningBytes, INITIAL_WEB_CRAWL_RESERVE_BYTES } from "../shared/buildLearningMaterial";
import { assertResourceConfiguration, requireConnectedMiniColdResourceConfig, requireOutputRamOnlyConfiguration, resourceConfigurationHash,
  type ResourceConfigurationGuard } from "./resourceConfigurationGuard";
import type { ChatOutputDelivery } from "../shared/chatOutputDelivery";
import { chatWorkspaceToolSchemas } from "../shared/chatWorkspaceControls";
import { declaredLocationCapabilityPack } from "./locationCapabilityPack";
import { VOICE_TRANSCRIPT_ACTION, VOICE_TRANSCRIPT_TOOL, voiceTranscriptActionSchema } from "../shared/voiceTranscript";
import { linkedVaultActionSchemas } from "./linkedVaultCapabilityPack";
import { normalizeTeachFactRequest, checkedTeachFactReceipt } from "./teachFactContract";
import type { TeachFactRequest, TeachFactResult } from "../shared/teaching";
import { calendarActionSchemas } from "./calendarCapabilityPack";
import { UTILITY_ACTION_INPUT_SCHEMAS } from "../shared/utility";
import { CALENDAR_ACTIONS } from "../shared/calendar";
import {
  declaredDocumentationCurriculumPack,
  type DocumentationCurriculumPack,
  type DocumentationCurriculumReceipt
} from "./documentationCurriculumPack";
import type { LearningTask } from "../shared/learning";
import { validPluginTrainingFormatSelection, type PluginParserExecutionProvenance, type PluginPreparedTrainingSource, type PluginTrainingFormatLease, type PluginTrainingFormatResolver } from "../shared/plugins";
import { normalizeSourceMediaType } from "../shared/sourceMediaType";
import { observeLocalSourceMediaType } from "./sourceMediaType";
import type { ChatTaskAttachmentHandle, ChatTaskAttachmentResolved } from "../shared/taskAttachments";
import { scopeTaskAttachmentSchema } from "./taskAttachmentSchemas";
import { reaffirmTaskMediaSelection, type TaskAttachmentService } from "./taskAttachmentService";
import type { TaskContinuationAttachments, TaskAttachmentVisibleReference } from "./taskContinuationAttachments";
import { verifiedTaskContinuationResume } from "./taskContinuationResume";
import type { InheritedTaskFileNativeContext } from "./inheritedTaskFileClosure";
import { connectedExecutionEntries } from "./connectedExecutionPortability";
import { projectTaskAttachmentIds } from "./taskAttachmentProjection";
import { openLearningRelocations, type LearningSourceRelocation } from "./learningSourceRelocation";
import {
  BackgroundRequestDeferredError,
  ConnectedMiniWorkingSnapshotWireExpired,
  ENGINE_REQUEST_NO_DEADLINE,
  EngineRequestError,
  EngineSupervisor,
  InheritedImaginationFileClaim,
  InheritedImaginationContinuationClaim,
  type EngineActivityTransition,
  type EngineEvent, type EngineRequestContext,
  type RetainedMiniLiveObservationOwner, type ConnectedMiniLiveVisualOwner, type ConnectedMiniLiveResumeCapture, type ConnectedMiniWorkingSnapshotWire,
  type MiniMetalChatWire
} from "./engineSupervisor";
import { NativeImaginationPublication } from "./nativeImaginationPublication";
import { isMiniOptionalProjectionDevice } from "./miniOptionalProjection";
import { isMiniVulkanProjectionDevice } from "./miniVulkanProjection";
import { receivedNativeImagination, nativeImaginationReceiveForCleanup, retryNativeImaginationReceiveRetirements } from "./nativeImaginationReceive";
import { checkedIdleSpeechSteer, checkedIdleHandoffReceipt, IdleSpeechOwnerUnavailableError,
  type IdleSpeechSteer, type IdleHandoffReceipt } from "./idleSpeechHandoff";
import { IdleSpeechStreamRelay, IdleSpeechSubscriptionOwner } from "./idleSpeechStream";
import { checkedIdleOutputDelivery, pendingIdleOutputDelivery, sameIdleOutputDelivery, type IdleOutputDelivery } from "./idleOutputDelivery";
import type { IdleSpeechStreamEvent } from "../shared/idleSpeechStream";
import { normalizeStructuredAction, parseModelActions } from "./actionProtocol";
import { ResourcePlanner } from "./resourcePlanner";
import { requireIssuedGlobalResidency } from "./runtimeResidencyCollector";
import { runManagedMiniConnectedIdentityStage } from "./managedMiniConnectedIdentityStage";
import { prepareMiniConnectedLoadHandoff, publishMiniConnectedLoadHandoff, publishMiniConnectedMergeHandoff } from "./miniConnectedLoadHandoff";
import { publishMiniPrimaryKvLoadHandoff } from "./miniPrimaryKvLoadHandoff";
import { publishMiniBuildTrainingSpillHandoff } from "./miniBuildTrainingSpillHandoff";
import { issueMiniPrimaryKvResumeReceipt } from "./miniPrimaryKvResumeReceipt";
import { readSavedMiniConnectedCheckpoint, readSavedMiniConnectedExecutionManifest, readSavedMiniConnectedReplayCount, readSavedMiniConnectedSource, type MiniConnectedCheckpointBinding,
  type SavedMiniConnectedRuntimePlan, type SavedMiniConnectedSource } from "./miniConnectedRuntimePlan";
import { MINI_CONNECTED_ATTENTION_FIELD, checkedMiniConnectedFreshAttention } from "./miniConnectedFreshAttention";
import { MiniConnectedLearnedReturnPublicationUncertain } from "./miniConnectedLearnedReturnInstall";
import { prepareMiniFullMerge, requirePreparedMiniFullMerge, requirePreparedMiniFullMergeSelection, type PreparedMiniFullMerge } from "./miniFullMergePreparation";
import { connectedMiniRuntimeRamAdmission, runtimeRamAdmission } from "./runtimeRamAdmission";
import { requireNewBrainBuildHeadroom } from "./newBrainBuildHeadroom";
import { calculateDiskSpaceReport, requireDiskWrite } from "./diskSpace";
import type { InitialFoundationPlan } from "./buildInitializationPlan";
import type { MediaArtifactRegistry } from "./mediaArtifactRegistry";
import type { BrainStorageOperationHooks } from "./brainStorageOperations";
import { downloadNativeBrainBundle } from "./nativeBrainUrlImport";
import {
  MergeEvidencePlan,
  MergeEvidencePlanBuilder,
  type MergeEvidencePlanEntry,
  type MergeEvidencePlanSummary
} from "./mergeEvidenceStore";
import {
  assertManifestEntryStable,
  assertPluginManifestSourceStable,
  CrawlFrontierStore,
  DatasetManifestStore,
  detectDatasetFormat,
  hashFile,
  type DatasetManifestCreateOptions
} from "./dataIngestion";
import {
  foundationTelemetrySample,
  normalizePersistedTrainingTelemetry,
  resumeTrainingTelemetry,
  trainingResourceReadings,
  updateTrainingTelemetry,
  type FoundationTelemetrySample,
  type TrainingResourceReadings,
  type TrainingTelemetry
} from "../shared/trainingTelemetry";
import { sqliteFilename } from "./sqliteFilename";

const MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024;
const MAX_MERGE_FILES = 512;
const MAX_MERGE_FILE_BYTES = 128 * 1024 * 1024;
const MAX_MERGE_TOTAL_BYTES = 512 * 1024 * 1024;
const MAX_MERGE_CONFLICTS = 100;
const MAX_ROBOTS_BYTES = 2 * 1024 * 1024;
export const STANDARD_FOREGROUND_LOAD_TIMEOUT_MS = 5 * 60_000;
export const LARGE_FOREGROUND_LOAD_TIMEOUT_MS = 30 * 60_000;
const LARGE_SUBSTRATE_SHARD_COUNT = 2_048;

export function requireNewDataIngestionPolicy(
  value: unknown
): DataIngestionPolicy {
  if (!(["encode", "pretrain", "archive"] as const).includes(
    value as DataIngestionPolicy
  )) {
    throw new Error("New learning requests must use encode, pretrain, or archive.");
  }
  return value as DataIngestionPolicy;
}

const CRAWL_DISK_CHECK_INTERVAL = 4 * 1024 * 1024;
const CRAWL_MEMORY_RESERVE_MINIMUM = 64 * 1024 * 1024;
const CRAWL_DISK_RESERVE_MINIMUM = 512 * 1024 * 1024;
const CRAWL_DIAGNOSTIC_WINDOW = 32;
const CRAWL_USER_AGENT = "OmniAGIStudio/1.0 (+local research crawler)";
const declaredCatalogActions = (id: string): string[] => Object.keys(toolCatalog.tools.find(tool => tool.id === id)?.actions ?? {});
const TOOL_ACTIONS: Readonly<Record<string, readonly string[]>> = {
  "integration.calendar": CALENDAR_ACTIONS,
  "utility.calculate": ["evaluate"],
  "utility.convert": ["list", "units", "time", "duration"],
  "system.location": ["capabilities", "current"],
  "maps.search": ["connections", "search", "reverse"],
  "maps.display": ["show", "basemaps", "basemap"],
  "user.info": ["get"],
  "user.vault": ["status", "read", "write"],
  "studio.resources": ["inspect", "review", "apply", "status", "cancel"],
  "studio.merge": ["parents", "prepare", "status"],
  ...Object.fromEntries(adobeToolSchemas().map(schema => [schema.id, schema.actions])),
  "system.time": ["now"],
  "system.stats": ["snapshot"],
  "system.apps": ["list"],
  "studio.stopwatch": ["start", "status", "list", "laps", "lap", "pause", "resume", "reset", "performance"],
  "studio.schedule": ["create", "wait", "watch", "watch-update", "watch-sources", "status", "list", "occurrences", "occurrence", "edit", "pause", "resume", "resume-occurrence", "cancel", "signal"],
  "studio.tools": MODEL_TOOL_ACTIONS,
  "studio.artifact": declaredCatalogActions("studio.artifact"),
  "brain.substrate": declaredCatalogActions("brain.substrate"),
  "studio.configure": STUDIO_CONFIGURE_ACTIONS,
  "studio.activity": ["status", "set"],
  "studio.side-chat": ["open"],
  [VOICE_TRANSCRIPT_TOOL]: [VOICE_TRANSCRIPT_ACTION],
  "studio.automation": ["list", "status", "export", "runs", "steps", "current-step", "save", "activate", "disable", "run", "pause", "resume", "stop", "approve", "review"],
  "data.learn": ["start", "status", "pause", "resume", "stop", "steer"],
  "data.distill-api": ["providers", "discover-models", "start", "list", "status", "pause", "resume", "stop", "resolve-uncertain"],
  "data.distill-local": ["selections", "plan", "start", "list", "status", "items", "pause", "resume", "stop"],
  "data.fact-check": ["start", "status", "record", "pause", "resume", "stop", "steer"],
  "system.files": declaredCatalogActions("system.files"),
  "task.attachments": ["list", "read", "inspect"],
  "studio.clipboard": ["capabilities", "read", "write", "clear"],
  "system.clipboard": ["capabilities", "read", "write", "clear"],
  "system.memory": ["capabilities", "attach", "regions", "read", "write", "detach", ...PROCESS_MEMORY_WORKSPACE_ACTIONS],
  "system.shell": ["run", "capabilities"],
  "code.execute": ["run"],
  "runtime.sandbox": ["capabilities", "create", "list", "status", "load", "run", "stop"],
  "runtime.vm": ["capabilities", "create", "list", "status", "load", "run", "stop"],
  "code.assembly": ["inspect", "compile", "run"],
  "web.fetch": ["fetch", "inspect-image"],
  "web.search": ["search"],
  "browser.automation": ["task"],
  "device.input": ["move-pointer", "click", "scroll", "key-press", "text"],
  "device.observe": ["configure", "snapshot"],
  "modality.imagine": ["generate"],
  "brain.history": ["read", "search"],
  "brain.weights": ["inspect", "propose", "assist", "native-status", "native-stop", "unlearn", "unlearn-status", "unlearn-stop"],
  "agent.fork": ["start", "spawn", "list", "status", "read", "wait", "send", "send-parent", "inbox", "steer", "continue", "stop", "merge", "merge-status", "native-jobs"],
  "source.self-modify": declaredCatalogActions("source.self-modify")
};

const CATALOG_ACTION_INPUT_SCHEMAS = catalogActionInputs();
// Adobe's operation unions/ranges/revisions are closed structured schemas,
// not lossy catalog shorthand. Share the exact declaration with its curriculum.
for (const schema of adobeToolSchemas()) {
  if (schema.actionInputSchemas) CATALOG_ACTION_INPUT_SCHEMAS.set(schema.id, schema.actionInputSchemas);
}
for (const [tool, schemas] of Object.entries(chatWorkspaceToolSchemas())) CATALOG_ACTION_INPUT_SCHEMAS.set(tool, schemas);
CATALOG_ACTION_INPUT_SCHEMAS.set("integration.calendar", calendarActionSchemas());
CATALOG_ACTION_INPUT_SCHEMAS.set("studio.schedule", {
  ...CATALOG_ACTION_INPUT_SCHEMAS.get("studio.schedule"), ...triggerScheduleActionSchemas()
});
CATALOG_ACTION_INPUT_SCHEMAS.set("studio.tools", modelToolActionSchemas());
CATALOG_ACTION_INPUT_SCHEMAS.set("studio.configure", studioSettingsActionSchemas());
CATALOG_ACTION_INPUT_SCHEMAS.set("user.vault", linkedVaultActionSchemas());
CATALOG_ACTION_INPUT_SCHEMAS.set(VOICE_TRANSCRIPT_TOOL, { [VOICE_TRANSCRIPT_ACTION]: voiceTranscriptActionSchema });
CATALOG_ACTION_INPUT_SCHEMAS.set("brain.weights", weightSpaceActionSchemas());
for (const [tool, schemas] of Object.entries(UTILITY_ACTION_INPUT_SCHEMAS)) CATALOG_ACTION_INPUT_SCHEMAS.set(tool, schemas);
for (const schema of declaredLocationCapabilityPack().schemas) {
  if (schema.actionInputSchemas) CATALOG_ACTION_INPUT_SCHEMAS.set(schema.id, schema.actionInputSchemas);
}
CATALOG_ACTION_INPUT_SCHEMAS.set("system.memory", {
  ...CATALOG_ACTION_INPUT_SCHEMAS.get("system.memory"), ...processMemoryWorkspaceSchemas()
});

const LEGACY_SYSTEM_TOOL_ALIASES: Readonly<Record<string, string>> = {
  "windows.files": "system.files",
  "windows.powershell": "system.shell"
};

function canonicalToolPermissionId(toolId: string): string {
  return LEGACY_SYSTEM_TOOL_ALIASES[toolId] ?? toolId;
}

/**
 * Reversible renderer destinations are neural capabilities, but they are not
 * permission-bearing external tools. Keeping this schema outside each brain's
 * authority matrix means old and new stable brains see the same local UI
 * surface without silently widening file, process, network, or source access.
 */
const LOCAL_STUDIO_SCHEMAS = [
  {
    id: "studio.question",
    actions: ["ask", "status"] as const,
    grant: "auto" as const,
    actionInputSchemas: CATALOG_ACTION_INPUT_SCHEMAS.get("studio.question")!
  },
  {
    id: "studio.settings",
    actions: ["inspect-access", "open-permissions"] as const,
    grant: "auto" as const,
    actionInputSchemas: CATALOG_ACTION_INPUT_SCHEMAS.get("studio.settings")!
  }
] as const;

function effectiveToolPermissions(
  records: ToolPermissionRecord[] | undefined
): ToolPermissionRecord[] {
  const stored = new Map<string, ToolPermissionRecord>();
  // A current system.* record wins over its legacy alias. Otherwise project a
  // locally managed legacy grant without showing Windows-only protocols on
  // macOS/Linux. External imports are reset at their authority boundary.
  for (const record of records ?? []) {
    if (canonicalToolPermissionId(record.toolId) !== record.toolId) continue;
    stored.set(record.toolId, record);
  }
  for (const record of records ?? []) {
    const canonical = canonicalToolPermissionId(record.toolId);
    if (!stored.has(canonical)) {
      stored.set(canonical, { ...record, toolId: canonical });
    }
  }
  const defaults = DEFAULT_TOOL_PERMISSIONS.map((record) => ({
    ...record,
    ...(stored.get(record.toolId) ?? {}),
    toolId: record.toolId,
    label: record.label
  }));
  const custom = [...stored.values()].filter(
    (record) => !DEFAULT_TOOL_PERMISSIONS.some(
      (fallback) => fallback.toolId === record.toolId
    )
  );
  return [...defaults, ...custom]
    .filter((record) => record.toolId !== "studio.ui")
    .map((record) => ({ ...record }))
    .sort((left, right) =>
      left.label.localeCompare(right.label) ||
      left.toolId.localeCompare(right.toolId)
    );
}

export interface ExternalToolSchema {
  id: string;
  actions: readonly string[];
  /** Display metadata only; deliberately excluded by enabledToolSchemas. */
  actionTitles?: Record<string, string>;
  icon?: import("../shared/toolIcons").ToolIcon;
  actionIcons?: Record<string, import("../shared/toolIcons").ToolIcon>;
  inputSchema?: Record<string, unknown>;
  actionInputSchemas?: Record<string, Record<string, unknown>>;
}

function enabledToolSchemas(
  brain: BrainDocument,
  externalSchemas: ReadonlyMap<string, ExternalToolSchema> = new Map()
): Array<{
  id: string;
  actions: readonly string[];
  grant: ToolPermissionLevel;
  inputSchema?: Record<string, unknown>;
  actionInputSchemas?: Record<string, Record<string, unknown>>;
}> {
  const permissionBearing = effectiveToolPermissions(brain.toolPermissions)
    .filter((permission) => permission.level !== "off" && permission.toolId !== "studio.ui")
    .flatMap((permission) => {
      const external = externalSchemas.get(permission.toolId);
      const actions = TOOL_ACTIONS[permission.toolId] ?? external?.actions;
      return actions
        ? [
            {
              id: permission.toolId,
              actions,
              grant: permission.level,
              ...(external?.inputSchema ? { inputSchema: external.inputSchema } : {}),
              ...(permission.toolId === "brain.weights" && (brain.config.nativeArchitecture?.formatVersion === 8 || brain.config.nativeArchitecture?.formatVersion === 9)
                ? { actionInputSchemas: weightSpaceActionSchemas(true) }
                : CATALOG_ACTION_INPUT_SCHEMAS.has(permission.toolId)
                ? { actionInputSchemas: CATALOG_ACTION_INPUT_SCHEMAS.get(permission.toolId)! }
                : external?.actionInputSchemas ? { actionInputSchemas: external.actionInputSchemas } : {})
            }
          ]
        : [];
    });
  return [
    ...permissionBearing,
    ...LOCAL_STUDIO_SCHEMAS
  ];
}

interface WorkerChatResult {
  connectedMiniPauseRootSha256?: string;
  connectedMiniCapturePause?: unknown;
  chatDelivery?: unknown;
  publicTextBinding?: unknown;
  suspended?: boolean;
  brainId?: string;
  turnId?: string;
  inputSha256?: string;
  resume?: InstanceResumeFrontier;
  bestWorkEffectActionId?: string;
  text?: string;
  response?: string;
  content?: string;
  runtime?: string;
  trace?: {
    id?: string;
    created_at?: string;
    seed?: number;
    parameter_checksum_before?: string;
    parameter_checksum_after?: string;
    parameter_delta_norm?: number;
    core_parameter_delta_norm?: number;
    parameter_delta_scope?: string;
    substrate_parameter_delta_norm?: null;
    substrate_parameter_delta_measured?: false;
    parameter_checksum_scope?: string;
    stdp_update?: number;
    spike_rate?: number;
    train_loss?: number;
    generation_entropy?: number;
    ponder_steps?: number;
    ponder_self_reports?: PonderSelfReport[];
    steps?: Array<{ stage?: string; detail?: string; value?: string }>;
    note?: string;
    attention_epoch?: number;
    generation_stop_reason?: string;
    generation_decoder_stop_reason?: string;
    self_wait_id?: string;
    generation_no_reply_reason?: string | null;
    public_reply_text_binding?: unknown;
    generated_token_count?: number;
    generation_printable_text_characters?: number;
    input_accepted_before_reply?: boolean;
    slow_learning_job?: {
      jobId?: string;
      priority?: number;
    } | null;
  };
  metrics?: Record<string, unknown>;
  runtimeCard?: Record<string, unknown>;
  actions?: unknown;
  humanMessage?: unknown;
  message?: unknown;
  turnReceipt?: unknown;
  turnCommitted?: boolean;
  idempotentCompletion?: boolean;
  steered?: boolean;
  nativeStopped?: boolean;
  noReply?: boolean;
  inheritedInputAlias?: unknown;
}


interface WorkerChatReceiptResult {
  format?: string;
  formatVersion?: number;
  brainId?: string;
  turnId?: string;
  committed?: boolean;
  turnCommitted?: boolean;
  legacyMatched?: boolean;
  inputSha256?: string;
  humanMessage?: unknown;
  brainMessage?: unknown;
  trace?: unknown;
  inferenceCount?: number;
  plasticityEvents?: number;
  consolidationCycles?: number;
  parameterChecksumAfter?: string;
  engineUpdatedAt?: string;
  substrateGeneration?: string;
  mutableStateGeneration?: string;
  idempotentCompletion?: boolean;
  generationEnd?: ChatGenerationEnd;
  noReply?: boolean;
  selfWaitId?: string;
}

export function chatSlowReplayDelayMs(priority: number): number {
  const bounded = Number.isFinite(priority)
    ? Math.max(0, Math.min(1, priority))
    : 0;
  // Replay is continuous rather than thresholded: highly recurrent/salient
  // activity returns sooner, while weak/interfered one-offs cool longer.
  return Math.round(1_000 + (1 - bounded) * 9_000);
}

interface ValidatedChatReceipt {
  humanMessage: ChatMessage;
  brainMessage: ChatMessage;
  trace: NonNullable<WorkerChatResult["trace"]>;
  inferenceCount: number;
  plasticityEvents?: number;
  consolidationCycles?: number;
}

interface ValidatedWorkerChatPresentation {
  humanMessage: ChatMessage;
  brainMessage: ChatMessage;
  inferenceCount: number;
}

export type NeuralChatStreamEvent =
  | { type: "chat-context"; sequence: number; context: NativeContextMeasurement }
  | { type: "chat-cognition"; sequence: number; progress: import("../shared/cognition").CognitionProgress }
  | { type: "chat-ponder-self-report"; sequence: number; report: import("../shared/ponderSelfReport").PonderSelfReportDelta }
  | ({ type: "chat-ponder-episode"; sequence: number } & NativePonderEpisodeFrame)
  | { type: "chat-input-accepted"; sequence: number; inputReceipt: import("../shared/types").ChatInputAcceptedReceipt; humanMessage: ChatMessage }
  | {
      type: "runtime-activity";
      state: "queued" | "running" | "cancelled" | "failed";
      queue?: ChatQueueState;
      cancellation?: ChatCancellationState;
    }
  | {
      type: "chat-token";
      sequence: number;
      delta: string;
      outputTokens?: number;
      outputElapsedMs?: number;
      tokensPerSecond?: number;
    }
  | {
      type: "chat-action";
      sequence: number;
      actionId?: string;
      action: StructuredAction;
    }
  | { type: "inline-imagination-started"; sequence: number; actionId: string }
  | {
      type: "modality-preview";
      sequence: number;
      actionId?: string;
      preview: ModalityPreview;
    }
  | {
      type: "chat-phase";
      sequence: number;
      phase: "reply-complete-learning";
      replyComplete: true;
      turnCommitted: false;
      learning: true;
      saving: true;
    };

function neuralChatRuntimeActivity(
  transition: EngineActivityTransition
): NeuralChatStreamEvent | undefined {
  if (transition.state === "queued" && transition.queuedBehind) {
    return {
      type: "runtime-activity",
      state: "queued",
      queue: {
        position: Math.max(1, transition.queuePosition ?? 1),
        queuedBehind: { ...transition.queuedBehind }
      }
    };
  }
  if (transition.state === "running") {
    return { type: "runtime-activity", state: "running" };
  }
  if (
    (transition.state === "cancelled" || transition.state === "failed") &&
    transition.cancellationPhase
  ) {
    const phase = transition.cancellationPhase ?? "queued";
    return {
      type: "runtime-activity",
      state: transition.state,
      cancellation: {
        phase,
        unrelatedActivityContinues:
          phase === "queued" && Boolean(transition.queuedBehind),
        workerTerminationAcknowledged:
          transition.workerTerminationAcknowledged === true
      }
    };
  }
  return undefined;
}

function objectRecord(value: unknown): Record<string, unknown> | undefined {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : undefined;
}

export interface LegacyNeuralCheckpointReceipt {
  format: "omni-neural-checkpoint";
  formatVersion: 1;
  brainId: string;
  operationId: string;
  committed: true;
  createdAt: string;
  parameterChecksum: string;
  metadataSha256: string;
  substrateContentSha256: string;
  mutableStateContentSha256: string;
  packedManifestSha256: string;
  packedContentSha256: string;
  snapshotCreated: false;
}
export interface NativeNeuralCheckpointReceipt {
  format: "omni-neural-checkpoint"; formatVersion: 2; brainId: string; operationId: string; committed: true; createdAt: string;
  parameterChecksum: string; metadataSha256: string; snapshotCreated: false;
  nativeState: { format: "omni-ultra-neural-checkpoint-binding"; version: 1;
    completeParent: { format: "omni-ultra-complete-brain-state"; version: 1; pointer: UltraCatalogStatePointer; metadataSha256: string };
    neural: UltraCatalogStatePointer; memory: UltraCatalogStatePointer };
  reusedCommittedParent: boolean; newGenerationCreated: boolean;
}
export interface MiniNeuralCheckpointReceipt {
  format: "omni-neural-checkpoint"; formatVersion: 4; brainId: string; operationId: string;
  committed: true; createdAt: string; parameterChecksum: string; metadataSha256: string;
  snapshotCreated: false; miniState: MiniApplicationCheckpointBinding;
}
export interface ConnectedMiniNeuralCheckpointReceipt {
  format: "omni-neural-checkpoint"; formatVersion: 5; brainId: string; operationId: string;
  committed: true; createdAt: string; metadataSha256: string;
  snapshotCreated: false; connectedMini: MiniConnectedCheckpointBinding;
}
export type NeuralCheckpointReceipt = LegacyNeuralCheckpointReceipt | NativeNeuralCheckpointReceipt | BasicNeuralCheckpointReceipt |
  MiniNeuralCheckpointReceipt | ConnectedMiniNeuralCheckpointReceipt;

function checkedNativeCheckpointBinding(value: unknown, brainId: string): NativeNeuralCheckpointReceipt["nativeState"] {
  const row = objectRecord(value), parent = objectRecord(row?.completeParent);
  if (!row || Object.keys(row).sort().join(",") !== "completeParent,format,memory,neural,version" ||
      row.format !== "omni-ultra-neural-checkpoint-binding" || row.version !== 1 || !parent ||
      Object.keys(parent).sort().join(",") !== "format,metadataSha256,pointer,version" || parent.format !== "omni-ultra-complete-brain-state" || parent.version !== 1 ||
      typeof parent.metadataSha256 !== "string" || !/^[a-f0-9]{64}$/.test(parent.metadataSha256) ||
      ultraPointer(parent.pointer).owner !== "brain-ultra-complete:" + sha256(brainId)) throw new Error("The native checkpoint lacks its exact complete parent binding.");
  ultraPointer(row.neural); ultraPointer(row.memory);
  return structuredClone(row) as unknown as NativeNeuralCheckpointReceipt["nativeState"];
}

export function requireNeuralCheckpointReceipt(
  value: unknown,
  brainId: string,
  operationId: string
): NeuralCheckpointReceipt {
  const receipt = objectRecord(value);
  if (receipt?.formatVersion === 5) {
    const selected = objectRecord(receipt.connectedMini);
    if (Object.keys(receipt).sort().join(",") !== "brainId,committed,connectedMini,createdAt,format,formatVersion,metadataSha256,operationId,snapshotCreated" ||
      receipt.format !== "omni-neural-checkpoint" || receipt.brainId !== brainId || receipt.operationId !== operationId || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(operationId) ||
      receipt.committed !== true || receipt.snapshotCreated !== false || typeof receipt.createdAt !== "string" || !Number.isFinite(Date.parse(receipt.createdAt)) ||
      !selected || Object.keys(selected).some(key => !["architectureSha256", "selectedLinkBank", "selectedRegions", "applicationState"].includes(key)) ||
      !objectRecord(selected.selectedLinkBank) || (Object.hasOwn(selected, "selectedRegions") && !Array.isArray(selected.selectedRegions)) ||
      (Object.hasOwn(selected, "applicationState") && !objectRecord(selected.applicationState)) ||
      [receipt.metadataSha256, selected.architectureSha256].some(hash => typeof hash !== "string" || !/^[a-f0-9]{64}$/.test(hash))) {
      throw new Error("The neural worker did not acknowledge its exact Connected Mini checkpoint.");
    }
    return structuredClone(receipt) as unknown as ConnectedMiniNeuralCheckpointReceipt;
  }
  if (receipt?.formatVersion === 4) {
    const state = objectRecord(receipt.miniState);
    if (Object.keys(receipt).sort().join(",") !== "brainId,committed,createdAt,format,formatVersion,metadataSha256,miniState,operationId,parameterChecksum,snapshotCreated" ||
        receipt.format !== "omni-neural-checkpoint" || receipt.brainId !== brainId || receipt.operationId !== operationId || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(operationId) ||
        receipt.committed !== true || receipt.snapshotCreated !== false || typeof receipt.createdAt !== "string" || !Number.isFinite(Date.parse(receipt.createdAt)) ||
        !state || Object.keys(state).sort().join(",") !== "coreSha256,format,generationSha256,nativeArchitectureSha256" ||
        state.format !== "omni-mini-application-checkpoint-1" ||
        [receipt.metadataSha256, receipt.parameterChecksum, state.coreSha256, state.generationSha256, state.nativeArchitectureSha256]
          .some(hash => typeof hash !== "string" || !/^[a-f0-9]{64}$/.test(hash))) {
      throw new Error("The neural worker did not acknowledge its actual Mini checkpoint.");
    }
    return structuredClone(receipt) as unknown as MiniNeuralCheckpointReceipt;
  }
  if (receipt?.formatVersion === 3) {
    if (Object.keys(receipt).sort().join(",") !== "basicState,brainId,committed,createdAt,format,formatVersion,metadataSha256,newGenerationCreated,operationId,parameterChecksum,reusedCommittedParent,snapshotCreated" ||
        receipt.format !== "omni-neural-checkpoint" || receipt.brainId !== brainId || receipt.operationId !== operationId || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(operationId) ||
        receipt.committed !== true || receipt.snapshotCreated !== false || typeof receipt.createdAt !== "string" || !Number.isFinite(Date.parse(receipt.createdAt)) ||
        typeof receipt.reusedCommittedParent !== "boolean" || typeof receipt.newGenerationCreated !== "boolean" || receipt.reusedCommittedParent === receipt.newGenerationCreated ||
        [receipt.parameterChecksum, receipt.metadataSha256].some(value => typeof value !== "string" || !/^[a-f0-9]{64}$/.test(value))) throw new Error("The neural worker did not acknowledge its actual Basic MSS checkpoint.");
    return { ...receipt, basicState: checkedBasicCheckpointBinding(receipt.basicState) } as unknown as BasicNeuralCheckpointReceipt;
  }
  if (receipt?.formatVersion === 2) {
    if (Object.keys(receipt).sort().join(",") !== "brainId,committed,createdAt,format,formatVersion,metadataSha256,nativeState,newGenerationCreated,operationId,parameterChecksum,reusedCommittedParent,snapshotCreated" ||
        receipt.format !== "omni-neural-checkpoint" || receipt.brainId !== brainId || receipt.operationId !== operationId || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(operationId) ||
        receipt.committed !== true || receipt.snapshotCreated !== false || typeof receipt.createdAt !== "string" || !Number.isFinite(Date.parse(receipt.createdAt)) ||
        typeof receipt.reusedCommittedParent !== "boolean" || typeof receipt.newGenerationCreated !== "boolean" || receipt.reusedCommittedParent === receipt.newGenerationCreated ||
        [receipt.parameterChecksum, receipt.metadataSha256].some(value => typeof value !== "string" || !/^[a-f0-9]{64}$/.test(value))) throw new Error("The neural worker did not acknowledge a complete native checkpoint.");
    return { ...receipt, nativeState: checkedNativeCheckpointBinding(receipt.nativeState, brainId) } as unknown as NativeNeuralCheckpointReceipt;
  }
  const hashes = [
    "parameterChecksum",
    "metadataSha256",
    "substrateContentSha256",
    "mutableStateContentSha256",
    "packedManifestSha256",
    "packedContentSha256"
  ] as const;
  if (
    !receipt ||
    receipt.format !== "omni-neural-checkpoint" ||
    receipt.formatVersion !== 1 ||
    receipt.brainId !== brainId ||
    receipt.operationId !== operationId ||
    receipt.committed !== true ||
    receipt.snapshotCreated !== false ||
    typeof receipt.createdAt !== "string" ||
    !Number.isFinite(Date.parse(receipt.createdAt)) ||
    hashes.some(
      (field) =>
        typeof receipt[field] !== "string" ||
        !/^[a-f0-9]{64}$/.test(receipt[field] as string)
    )
  ) {
    throw new Error("The neural worker did not acknowledge a complete checkpoint.");
  }
  return receipt as unknown as LegacyNeuralCheckpointReceipt;
}

async function nativeCheckpointSource(engineDirectory: string, brainId: string, options: WholeBrainCatalogReadOptions): Promise<UltraInspectionSourceProof> {
  // One full immutable child-closure verification; the second reader is
  // metadata-only and must see that exact same authoritative parent.
  const archive = await collectUltraStateFiles(engineDirectory, brainId, options);
  const proof = await readUltraInspectionSource(engineDirectory, brainId, undefined, options);
  if (archive.metadataSha256 !== proof.metadataSha256 || wholeBrainCatalogCanonical(archive.parent) !== wholeBrainCatalogCanonical(proof.metadata.ultra_state)) throw new Error("The native checkpoint changed during complete source verification.");
  return proof;
}
function nativeCheckpointBinding(proof: UltraInspectionSourceProof): NativeNeuralCheckpointReceipt["nativeState"] {
  const source = objectRecord(proof.binding.nativeSource)!;
  return { format: "omni-ultra-neural-checkpoint-binding", version: 1,
    completeParent: structuredClone(proof.metadata.ultra_state) as NativeNeuralCheckpointReceipt["nativeState"]["completeParent"],
    neural: structuredClone(source.neural) as UltraCatalogStatePointer, memory: structuredClone(source.memory) as UltraCatalogStatePointer };
}

async function verifyNeuralCheckpointFiles(
  engineDirectory: string,
  receipt: NeuralCheckpointReceipt,
  options: WholeBrainCatalogReadOptions = {}
): Promise<void> {
  if (receipt.formatVersion === 5) {
    const proof = await readSavedMiniConnectedCheckpoint(dirname(engineDirectory), receipt.brainId, options);
    if (proof.metadataSha256 !== receipt.metadataSha256 ||
        wholeBrainCatalogCanonical(proof.connectedMini) !== wholeBrainCatalogCanonical(receipt.connectedMini)) {
      throw new Error("The acknowledged Connected Mini checkpoint differs from the actual selected native files.");
    }
    return;
  }
  if (receipt.formatVersion === 4) {
    const proof = await readSavedMiniRuntimeShape(dirname(engineDirectory), receipt.brainId, options);
    if (proof.metadataSha256 !== receipt.metadataSha256 || proof.parameterChecksum !== receipt.parameterChecksum ||
        wholeBrainCatalogCanonical(proof.miniState) !== wholeBrainCatalogCanonical(receipt.miniState)) {
      throw new Error("The acknowledged Mini checkpoint differs from its actual selected native files.");
    }
    return;
  }
  if (receipt.formatVersion === 3) {
    const proof = await basicCheckpointSource(engineDirectory, receipt.brainId, options);
    if (proof.metadataSha256 !== receipt.metadataSha256 || proof.parameterChecksum !== receipt.parameterChecksum ||
        wholeBrainCatalogCanonical(proof.basicState) !== wholeBrainCatalogCanonical(receipt.basicState)) throw new Error("The acknowledged Basic checkpoint differs from its actual selected MSS files.");
    return;
  }
  if (receipt.formatVersion === 2) {
    const proof = await nativeCheckpointSource(engineDirectory, receipt.brainId, options);
    if (proof.metadataSha256 !== receipt.metadataSha256 || proof.hostBinding.parameterChecksum !== receipt.parameterChecksum ||
        wholeBrainCatalogCanonical(nativeCheckpointBinding(proof)) !== wholeBrainCatalogCanonical(receipt.nativeState)) throw new Error("The acknowledged native checkpoint does not match its committed files.");
    return;
  }
  const [metadataBytes, packedBytes] = await Promise.all([
    readFile(join(engineDirectory, "brain.json")),
    readFile(join(engineDirectory, "packed-ternary", "manifest.json"))
  ]);
  const metadata = objectRecord(JSON.parse(metadataBytes.toString("utf8")));
  const substrate = objectRecord(metadata?.substrate);
  const substratePointer = objectRecord(substrate?.persistence);
  const mutableState = objectRecord(metadata?.mutable_state);
  const packedState = objectRecord(metadata?.packed_ternary_manifest);
  const packedManifest = objectRecord(JSON.parse(packedBytes.toString("utf8")));
  if (
    sha256(metadataBytes) !== receipt.metadataSha256 ||
    sha256(packedBytes) !== receipt.packedManifestSha256 ||
    metadata?.brain_id !== receipt.brainId ||
    substratePointer?.contentSha256 !== receipt.substrateContentSha256 ||
    mutableState?.contentSha256 !== receipt.mutableStateContentSha256 ||
    packedState?.contentSha256 !== receipt.packedContentSha256 ||
    packedState?.parameterChecksum !== receipt.parameterChecksum ||
    packedManifest?.contentSha256 !== receipt.packedContentSha256
  ) {
    throw new Error(
      "The acknowledged neural checkpoint does not match its committed files."
    );
  }
}

export async function foregroundLoadTimeoutMs(
  brainDirectory: string
): Promise<number> {
  try {
    const metadata = objectRecord(
      JSON.parse(
        await readFile(join(brainDirectory, "engine", "brain.json"), "utf8")
      )
    );
    const substrate = objectRecord(metadata?.substrate);
    const persistence = objectRecord(substrate?.persistence);
    const shardCount = persistence?.shardCount;
    return Number.isSafeInteger(shardCount) &&
      Number(shardCount) >= LARGE_SUBSTRATE_SHARD_COUNT
      ? LARGE_FOREGROUND_LOAD_TIMEOUT_MS
      : STANDARD_FOREGROUND_LOAD_TIMEOUT_MS;
  } catch {
    return STANDARD_FOREGROUND_LOAD_TIMEOUT_MS;
  }
}

export async function persistedModalityCapabilities(
  brainDirectory: string,
  brainId: string
): Promise<NeuralModalityCapabilities> {
  const unavailable = (hardwareTier: HardwareTier = "personal") => ({
    brainId,
    hardwareTier,
    imagePerception: false,
    audioPerception: false,
    videoPerception: false,
    imageGeneration: false,
    audioGeneration: false,
    videoGeneration: false,
    neuralSpeechRecognition: false,
    neuralSpeechSynthesis: false,
    synchronizedVideoAudioGeneration: false,
    sameBrainSubstrate: true as const,
    hiddenBehavioralPrompt: false as const,
    detail: "Persisted modality readiness is unavailable; no neural worker was loaded for this UI inspection."
  });
  try {
    const metadata = objectRecord(JSON.parse(
      await readFile(join(brainDirectory, "engine", "brain.json"), "utf8")
    ));
    if (!metadata || metadata.brain_id !== brainId) return unavailable();
    const config = objectRecord(metadata.config) ?? {};
    const rawTier = String(config.hardware_tier ?? "");
    const hardwareTier = ["micro", "personal", "gpu", "workstation", "ultra-workstation"].includes(rawTier)
      ? rawTier as HardwareTier
      : "personal";
    const training = objectRecord(metadata.modality_training) ?? {};
    // Historical imported-pack provenance remains in saved metadata, but it
    // cannot establish this brain's own learned modality readiness.
    const trained = (modality: "vision" | "image" | "audio" | "video"): boolean =>
      (
        typeof training[modality] === "number" &&
        Number.isFinite(training[modality]) &&
        Number(training[modality]) > 0
      );
    const enabled = (modality: "vision" | "image" | "audio" | "video"): boolean =>
      config[`${modality}_enabled`] === true;
    const imagePerception =
      (enabled("vision") && trained("vision")) ||
      (enabled("image") && trained("image"));
    const audioGeneration = enabled("audio") && trained("audio");
    const pairedCount = training.audio_speech_pairs;
    const speechPairedExamples = typeof pairedCount === "number" && Number.isSafeInteger(pairedCount) && pairedCount >= 0
      ? pairedCount : 0;
    const videoGeneration = enabled("video") && trained("video");
    return {
      brainId,
      hardwareTier,
      imagePerception,
      audioPerception: audioGeneration,
      videoPerception: videoGeneration,
      imageGeneration: enabled("image") && trained("image"),
      audioGeneration,
      videoGeneration,
      neuralSpeechRecognition: false,
      neuralSpeechSynthesis: false,
      audioRegionAvailable: enabled("audio"),
      speechPairedExamples,
      speechQuality: speechPairedExamples > 0 ? "unverified" as const : "needs-speech-training" as const,
      synchronizedVideoAudioGeneration: videoGeneration && audioGeneration,
      sameBrainSubstrate: true,
      hiddenBehavioralPrompt: false,
      detail: "Read from committed same-brain audio metadata without loading a neural checkpoint. Own waveform output is distinct from platform STT/TTS; speech intelligibility has not been verified."
    };
  } catch {
    return unavailable();
  }
}

function isNonNegativeInteger(value: unknown): value is number {
  return Number.isSafeInteger(value) && Number(value) >= 0;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function validIsoTimestamp(value: unknown): string | undefined {
  return typeof value === "string" && Number.isFinite(Date.parse(value))
    ? new Date(value).toISOString()
    : undefined;
}

function persistedWorkspaceLearningStatus(
  metadata: Record<string, unknown>,
  workspace: Record<string, unknown>
): WorkspaceLearningStatus | undefined {
  const rawTurns = metadata.completed_chat_turns;
  const rawPending = metadata.pending_chat_slow_learning;
  const rawCompleted = metadata.completed_chat_slow_learning;
  const counters = objectRecord(metadata.counters);
  if (
    !Array.isArray(rawTurns) &&
    !Array.isArray(rawPending) &&
    !Array.isArray(rawCompleted) &&
    !counters
  ) {
    return undefined;
  }
  const completedTurns = Array.isArray(rawTurns)
    ? rawTurns.flatMap((value) => {
        const turn = objectRecord(value);
        const committedAt = validIsoTimestamp(turn?.committedAt);
        if (
          !turn ||
          typeof turn.turnId !== "string" ||
          !turn.turnId ||
          !committedAt ||
          typeof turn.parameterChecksumAfter !== "string" ||
          !/^[a-f0-9]{64}$/i.test(turn.parameterChecksumAfter)
        ) {
          return [];
        }
        return [{
          turnId: turn.turnId,
          committedAt,
          parameterChecksumAfter: turn.parameterChecksumAfter.toLowerCase()
        }];
      })
    : [];
  completedTurns.sort((left, right) =>
    left.committedAt.localeCompare(right.committedAt)
  );
  const latestTurn = completedTurns.at(-1);
  const pending = Array.isArray(rawPending)
    ? rawPending.flatMap((value) => {
        const job = objectRecord(value);
        const queuedAt = validIsoTimestamp(job?.queuedAt);
        return job && typeof job.jobId === "string" && job.jobId && queuedAt
          ? [{ jobId: job.jobId, queuedAt }]
          : [];
      })
    : [];
  pending.sort((left, right) => left.queuedAt.localeCompare(right.queuedAt));
  const completedJobIds = Array.isArray(rawCompleted)
    ? rawCompleted.filter(
        (value): value is string =>
          typeof value === "string" && /^[a-f0-9]{64}$/i.test(value)
      )
    : [];
  const contextWindow = objectRecord(workspace.contextWindow);
  const measuredAt =
    validIsoTimestamp(metadata.updated_at) ??
    validIsoTimestamp(contextWindow?.updatedAt) ??
    validIsoTimestamp(workspace.queriedAt) ??
    new Date(0).toISOString();
  const connectionUpdatesTotal = isNonNegativeInteger(counters?.plasticity_events)
    ? Number(counters!.plasticity_events)
    : 0;
  const parameterStepsTotal = isNonNegativeInteger(counters?.training_steps)
    ? Number(counters!.training_steps)
    : 0;
  const backgroundState = pending.length > 0
    ? "pending" as const
    : completedJobIds.length > 0
      ? "complete" as const
      : "idle" as const;
  const lastPending = pending.at(-1);
  const lastCompletedJobId = completedJobIds.at(-1);
  return {
    measuredAt,
    fastNeuralMemory: {
      state: latestTurn ? "learned" : "idle",
      safelyStored: Boolean(latestTurn),
      completedTurns: completedTurns.length,
      connectionUpdatesTotal,
      parameterStepsTotal,
      ...(latestTurn
        ? {
            turnId: latestTurn.turnId,
            committedAt: latestTurn.committedAt,
            parameterChecksumAfter: latestTurn.parameterChecksumAfter
          }
        : {})
    },
    backgroundParameters: {
      state: backgroundState,
      pending: pending.length,
      completed: completedJobIds.length,
      updatedAt: lastPending?.queuedAt ?? measuredAt,
      ...(lastPending?.jobId
        ? { lastJobId: lastPending.jobId }
        : lastCompletedJobId
          ? { lastJobId: lastCompletedJobId }
          : {})
    }
  };
}

/**
 * Read the last atomically committed transparent-runtime snapshot without
 * materializing the neural model. The worker persists runtime_card.workspace
 * in the same brain.json generation as its checkpoint, so this is both more
 * stable and substantially cheaper than cold-loading a brain for UI chrome.
 */
export async function persistedWorkspaceSnapshot(
  brainDirectory: string,
  brainId: string
): Promise<WorkspaceSnapshot> {
  const metadataPath = join(brainDirectory, "engine", "brain.json");
  const info = await lstat(metadataPath);
  if (!info.isFile() || info.isSymbolicLink() || info.size > 32 * 1024 * 1024) {
    throw new Error("Committed workspace metadata is not a safe bounded file.");
  }
  const metadata = objectRecord(JSON.parse(await readFile(metadataPath, "utf8")));
  const runtimeCard = objectRecord(metadata?.runtime_card);
  const workspace = objectRecord(runtimeCard?.workspace);
  const contextWindow = objectRecord(workspace?.contextWindow);
  const latentWorkspace = objectRecord(workspace?.latentWorkspace);
  const liquidState = objectRecord(workspace?.liquidState);
  const items = latentWorkspace?.items;
  const validItem = (value: unknown): boolean => {
    const item = objectRecord(value);
    return Boolean(
      item &&
      isFiniteNumber(item.salience) &&
      isNonNegativeInteger(item.rehearsals) &&
      (item.id === undefined || typeof item.id === "string") &&
      (item.kind === undefined || typeof item.kind === "string") &&
      (item.enteredAt === undefined || typeof item.enteredAt === "string") &&
      (item.lastActiveAt === undefined || typeof item.lastActiveAt === "string")
    );
  };
  if (
    metadata?.brain_id !== brainId ||
    workspace?.brainId !== brainId ||
    typeof workspace.queriedAt !== "string" ||
    !Number.isFinite(Date.parse(workspace.queriedAt)) ||
    !contextWindow ||
    !isNonNegativeInteger(contextWindow.capacityTokens) ||
    !isNonNegativeInteger(contextWindow.tokenCount) ||
    typeof contextWindow.tokenHash !== "string" ||
    !isNonNegativeInteger(contextWindow.sensorySlots) ||
    typeof contextWindow.extended !== "boolean" ||
    typeof contextWindow.updatedAt !== "string" ||
    !Number.isFinite(Date.parse(contextWindow.updatedAt)) ||
    !latentWorkspace ||
    !isNonNegativeInteger(latentWorkspace.capacity) ||
    !isNonNegativeInteger(latentWorkspace.occupancy) ||
    !Array.isArray(items) ||
    !items.every(validItem) ||
    !isNonNegativeInteger(latentWorkspace.evictions) ||
    !isNonNegativeInteger(latentWorkspace.rehearsals) ||
    !liquidState ||
    !isNonNegativeInteger(liquidState.dimensions) ||
    !isFiniteNumber(liquidState.mean) ||
    !isFiniteNumber(liquidState.norm) ||
    typeof workspace.hiddenBehavioralPrompt !== "boolean" ||
    typeof workspace.rawLongTermTextInjected !== "boolean"
  ) {
    throw new Error("Committed workspace metadata is invalid.");
  }
  const learning = persistedWorkspaceLearningStatus(metadata, workspace);
  return {
    ...(workspace as unknown as WorkspaceSnapshot),
    runtimeCard: runtimeCard as BrainRuntimeCard,
    ...(learning ? { learning } : {})
  };
}

function workerCounter(value: unknown, label: string): number | undefined {
  if (value === undefined) return undefined;
  if (
    typeof value !== "number" ||
    !Number.isFinite(value) ||
    value < 0 ||
    value > Number.MAX_SAFE_INTEGER
  ) {
    throw new Error(`The neural worker returned an invalid ${label} counter.`);
  }
  return Math.trunc(value);
}

/**
 * Mirror only bounded scalar counters into the desktop document.
 *
 * The worker owns neural tensors and the paged substrate. The desktop owns
 * user-facing source receipts and permissions, so this handoff must not copy
 * worker metadata wholesale or invent source records from a count alone.
 */
function synchronizeWorkerSummary(
  brain: BrainDocument,
  value: unknown
): boolean {
  const summary = objectRecord(value);
  if (!summary) return false;
  if (summary.brainId !== undefined && summary.brainId !== brain.id) {
    throw new Error("The neural worker returned a summary for another brain.");
  }
  const metrics = objectRecord(summary.metrics);
  if (!metrics) return false;
  const counters = objectRecord(metrics.counters) ?? {};
  const next = {
    plasticityEvents: workerCounter(
      metrics.plasticityEvents,
      "plasticity-events"
    ),
    inferenceCount: workerCounter(
      counters.inference_count,
      "inference-count"
    ),
    consolidationCycles: workerCounter(
      counters.consolidation_cycles,
      "consolidation-cycles"
    )
  };
  let changed = false;
  for (const [key, observed] of Object.entries(next) as Array<
    [keyof BrainDocument["counters"], number | undefined]
  >) {
    if (observed === undefined) continue;
    const synchronized = Math.max(brain.counters[key], observed);
    if (synchronized === brain.counters[key]) continue;
    brain.counters[key] = synchronized;
    changed = true;
  }
  return changed;
}

function boundedWorkerText(value: unknown, maximum: number): string | undefined {
  if (typeof value !== "string") return undefined;
  const text = value.replace(/\0/g, "").slice(0, maximum);
  return text || undefined;
}

/** Validate the renderer/model request before it reaches the local worker. */
export function normalizeModalityGenerateRequest(value: unknown): ModalityGenerateRequest {
  const record = objectRecord(value);
  if (!record) throw new Error("Invalid modality generation request.");
  const brainId = record.brainId;
  if (
    typeof brainId !== "string" ||
    !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(brainId)
  ) {
    throw new Error("Invalid modality generation brain id.");
  }
  const modality = record.modality;
  if (!['image', 'audio', 'video', 'vision'].includes(String(modality))) {
    throw new Error("Modality must be image, audio, video, or vision.");
  }
  const prompt = record.prompt;
  if (
    prompt !== undefined &&
    (typeof prompt !== "string" || prompt.includes("\0"))
  ) {
    throw new Error("Modality prompt must be UTF-8 text without NUL bytes; live resource admission applies.");
  }
  const inputPath = record.inputPath;
  if (
    inputPath !== undefined &&
    (typeof inputPath !== "string" || inputPath.length > 32_000 || inputPath.includes("\0"))
  ) {
    throw new Error("Invalid modality input path.");
  }
  const rawConceptIds = record.conceptIds;
  if (
    rawConceptIds !== undefined &&
    (!Array.isArray(rawConceptIds) ||
      rawConceptIds.length > 100_000 ||
      rawConceptIds.some((candidate) =>
        typeof candidate !== "string" ||
        candidate.length > 1_024 ||
        candidate.includes("\0")
      ))
  ) {
    throw new Error("Modality concept ids must be bounded text values.");
  }
  const conceptIdView = record.conceptIdView === undefined ? undefined
    : normalizeConceptIdView(record.conceptIdView, brainId, record.sourceTurnId);
  const neuralActionId = record.neuralActionId;
  if (
    neuralActionId !== undefined &&
    (typeof neuralActionId !== "string" || !/^[a-f0-9]{32}$/i.test(neuralActionId))
  ) {
    throw new Error("Invalid modality neural action id.");
  }
  const seed = record.seed;
  if (seed !== undefined && (typeof seed !== "number" || !Number.isSafeInteger(seed))) {
    throw new Error("Modality seed must be a safe integer.");
  }

  let settings: ModalityGenerateRequest["settings"];
  if (record.settings !== undefined) {
    const rawSettings = objectRecord(record.settings);
    if (!rawSettings) throw new Error("Modality settings must be an object.");
    const allowed = new Set([
      "outputMode",
      "width",
      "height",
      "durationMs",
      "sampleRate",
      "fps",
      "includeAudio",
      "targetLatencyMs",
      "previewIntervalMs"
    ]);
    const unknown = Object.keys(rawSettings).filter((key) => !allowed.has(key));
    if (unknown.length) {
      throw new Error(`Unsupported modality settings: ${unknown.sort().join(", ")}.`);
    }
    const outputMode = rawSettings.outputMode ?? "auto";
    if (!['auto', 'exact', 'legacy'].includes(String(outputMode))) {
      throw new Error("Output mode must be auto, exact, or legacy.");
    }
    const positiveInteger = (
      candidate: unknown,
      label: string,
      maximum = Number.MAX_SAFE_INTEGER
    ): number | undefined => {
      if (candidate === undefined) return undefined;
      if (
        typeof candidate !== "number" ||
        !Number.isSafeInteger(candidate) ||
        candidate < 1 ||
        candidate > maximum
      ) {
        throw new Error(`${label} must be a positive whole number within its container field.`);
      }
      return candidate;
    };
    const positiveNumber = (candidate: unknown, label: string): number | undefined => {
      if (candidate === undefined) return undefined;
      if (
        typeof candidate !== "number" ||
        !Number.isFinite(candidate) ||
        candidate <= 0 ||
        candidate > Number.MAX_SAFE_INTEGER
      ) {
        throw new Error(`${label} must be a finite positive number.`);
      }
      return candidate;
    };
    const width = positiveInteger(rawSettings.width, "Media width");
    const height = positiveInteger(rawSettings.height, "Media height");
    const durationMs = positiveNumber(rawSettings.durationMs, "Media duration");
    const sampleRate = positiveInteger(rawSettings.sampleRate, "Sample rate", 0xffff_ffff);
    const fps = positiveInteger(rawSettings.fps, "Video FPS", 65_535);
    const targetLatencyMs = positiveNumber(rawSettings.targetLatencyMs, "Target latency");
    const previewIntervalMs = positiveNumber(rawSettings.previewIntervalMs, "Preview interval");
    if (
      rawSettings.includeAudio !== undefined &&
      typeof rawSettings.includeAudio !== "boolean"
    ) {
      throw new Error("includeAudio must be boolean.");
    }
    if (outputMode === "exact") {
      const hasExactOutput = modality === "image"
        ? width !== undefined || height !== undefined
        : modality === "audio"
          ? durationMs !== undefined
          : modality === "video"
            ? width !== undefined || height !== undefined || durationMs !== undefined
            : false;
      if (!hasExactOutput) {
        throw new Error("Exact media output requires dimensions or duration.");
      }
    }
    if (modality === "vision" && Object.keys(rawSettings).length) {
      throw new Error("Vision input does not accept generation output settings.");
    }
    settings = {
      outputMode: outputMode as NonNullable<ModalityGenerateRequest["settings"]>["outputMode"],
      ...(width !== undefined ? { width } : {}),
      ...(height !== undefined ? { height } : {}),
      ...(durationMs !== undefined ? { durationMs } : {}),
      ...(sampleRate !== undefined ? { sampleRate } : {}),
      ...(fps !== undefined ? { fps } : {}),
      ...(typeof rawSettings.includeAudio === "boolean"
        ? { includeAudio: rawSettings.includeAudio }
        : {}),
      ...(targetLatencyMs !== undefined ? { targetLatencyMs } : {}),
      ...(previewIntervalMs !== undefined ? { previewIntervalMs } : {})
    };
  }
  return {
    brainId,
    modality: modality as ModalityGenerateRequest["modality"],
    ...(typeof prompt === "string" ? { prompt } : {}),
    ...(Array.isArray(rawConceptIds) ? { conceptIds: [...rawConceptIds] as string[] } : {}),
    ...(conceptIdView ? { conceptIdView, sourceTurnId: conceptIdView.turnId } : {}),
    ...(typeof inputPath === "string" ? { inputPath } : {}),
    ...(settings ? { settings } : {}),
    ...(typeof neuralActionId === "string"
      ? { neuralActionId: neuralActionId.toLocaleLowerCase() }
      : {}),
    ...(typeof seed === "number" ? { seed } : {})
  };
}

export function normalizeModalityPreview(
  value: unknown,
  fallbackRevision = 0,
  outerProgress?: number,
  outerMessage?: string
): ModalityPreview | undefined {
  const record = objectRecord(value);
  if (!record) return undefined;
  if (record.schemaVersion !== undefined && record.schemaVersion !== 1) {
    return undefined;
  }
  const mimeType = boundedWorkerText(record.mimeType ?? record.mime_type, 128);
  const supportedMime =
    mimeType && /^(?:image|audio|video)\/[a-z0-9.+-]{1,80}$/i.test(mimeType)
      ? mimeType.toLocaleLowerCase()
      : undefined;
  const rawDataUrlValue = record.dataUrl ?? record.data_url;
  const rawDataUrl = typeof rawDataUrlValue === "string" &&
    rawDataUrlValue.length <= INLINE_MEDIA_DATA_URL_CHARACTER_LIMIT
      ? boundedWorkerText(rawDataUrlValue, INLINE_MEDIA_DATA_URL_CHARACTER_LIMIT)
      : undefined;
  const dataUrlPrefix = supportedMime ? `data:${supportedMime};base64,` : "";
  const dataUrlPayload =
    rawDataUrl && dataUrlPrefix && rawDataUrl.startsWith(dataUrlPrefix)
      ? rawDataUrl.slice(dataUrlPrefix.length)
      : "";
  const dataUrl =
    rawDataUrl &&
    supportedMime &&
    dataUrlPayload &&
    /^[a-z0-9+/]*={0,2}$/i.test(dataUrlPayload)
      ? rawDataUrl
      : undefined;
  const numberValue =
    typeof record.progress === "number" && Number.isFinite(record.progress)
      ? record.progress
      : outerProgress;
  const progress =
    typeof numberValue === "number" && Number.isFinite(numberValue)
      ? Math.max(0, Math.min(1, numberValue))
      : undefined;
  const statusLabel =
    boundedWorkerText(record.statusLabel ?? record.status_label, 200) ??
    boundedWorkerText(outerMessage, 200);
  const path = boundedWorkerText(record.path, 32_000);
  const artifactPath = boundedWorkerText(
    record.artifactPath ?? record.artifact_path,
    32_000
  );
  const rawRevision = record.revision;
  const revision =
    typeof rawRevision === "number" &&
    Number.isSafeInteger(rawRevision) &&
    rawRevision >= 0
      ? rawRevision
      : Math.max(0, fallbackRevision);
  const boundedInteger = (candidate: unknown): number | undefined =>
    typeof candidate === "number" &&
    Number.isSafeInteger(candidate) &&
    candidate >= 0
      ? candidate
      : undefined;
  const boundedNumber = (candidate: unknown): number | undefined =>
    typeof candidate === "number" &&
    Number.isFinite(candidate) &&
    candidate >= 0
      ? candidate
      : undefined;
  const modality = ["image", "audio", "video"].includes(String(record.modality))
    ? record.modality as ModalityPreview["modality"]
    : undefined;
  const stage = [
    "diffusion-vq-decode",
    "codec-waveform",
    "temporal-frame-timeline"
  ].includes(String(record.stage))
    ? record.stage as ModalityPreview["stage"]
    : undefined;
  const hardwareTier = ["micro", "personal", "gpu", "workstation", "ultra-workstation"].includes(
    String(record.hardwareTier)
  )
    ? record.hardwareTier as ModalityPreview["hardwareTier"]
    : undefined;
  const cadence = record.cadence === "hardware-aware-bounded-synchronous"
    ? record.cadence
    : undefined;
  const producer = record.producer === "same-brain-decoder"
    ? record.producer
    : undefined;
  const payloadSha256 = typeof record.payloadSha256 === "string" &&
    /^[a-f0-9]{64}$/i.test(record.payloadSha256)
      ? record.payloadSha256.toLocaleLowerCase()
      : undefined;
  const ideaSource = [
    "manual-prompt-and-active-assemblies",
    "manual-prompt",
    "active-assemblies",
    "active-working-memory",
    "active-liquid-state",
    "intrinsic-neural-cold-start"
  ].includes(String(record.ideaSource))
    ? record.ideaSource as ModalityPreview["ideaSource"]
    : undefined;
  if (
    progress === undefined &&
    !statusLabel &&
    !dataUrl &&
    !path &&
    !artifactPath
  ) {
    return undefined;
  }
  return {
    schemaVersion: 1,
    revision,
    progress,
    statusLabel,
    mimeType: supportedMime,
    dataUrl,
    path,
    artifactPath,
    ...(modality ? { modality } : {}),
    ...(stage ? { stage } : {}),
    ...(boundedInteger(record.completedUnits) !== undefined
      ? { completedUnits: boundedInteger(record.completedUnits) }
      : {}),
    ...(boundedInteger(record.totalUnits) !== undefined
      ? { totalUnits: boundedInteger(record.totalUnits) }
      : {}),
    ...(boundedInteger(record.previewCount) !== undefined
      ? { previewCount: boundedInteger(record.previewCount) }
      : {}),
    ...(boundedInteger(record.width) !== undefined
      ? { width: boundedInteger(record.width) }
      : {}),
    ...(boundedInteger(record.height) !== undefined
      ? { height: boundedInteger(record.height) }
      : {}),
    ...(boundedInteger(record.sampleCount) !== undefined
      ? { sampleCount: boundedInteger(record.sampleCount) }
      : {}),
    ...(boundedInteger(record.totalSamples) !== undefined
      ? { totalSamples: boundedInteger(record.totalSamples) }
      : {}),
    ...(boundedNumber(record.durationMs) !== undefined
      ? { durationMs: boundedNumber(record.durationMs) }
      : {}),
    ...(boundedInteger(record.sampleRate) !== undefined &&
    Number(record.sampleRate) > 0
      ? { sampleRate: boundedInteger(record.sampleRate) }
      : {}),
    ...(boundedInteger(record.fps) !== undefined && Number(record.fps) > 0
      ? { fps: boundedInteger(record.fps) }
      : {}),
    ...(boundedInteger(record.frameCount) !== undefined
      ? { frameCount: boundedInteger(record.frameCount) }
      : {}),
    ...(boundedInteger(record.totalFrames) !== undefined
      ? { totalFrames: boundedInteger(record.totalFrames) }
      : {}),
    ...(hardwareTier ? { hardwareTier } : {}),
    ...(cadence ? { cadence } : {}),
    ...(producer ? { producer } : {}),
    ...(producer && nativeMediaTimeline(record.mediaTimeline) ? { mediaTimeline: nativeMediaTimeline(record.mediaTimeline) } : {}),
    ...(payloadSha256 ? { payloadSha256 } : {}),
    ...(record.actualDecoderOutput === true
      ? { actualDecoderOutput: true as const }
      : {}),
    ...(record.spatialResolutionReduced === false
      ? { spatialResolutionReduced: false as const }
      : {}),
    ...(record.hardwareScaled === true
      ? { hardwareScaled: true as const }
      : {}),
    ...(record.modelDefinedMaximum === null
      ? { modelDefinedMaximum: null }
      : {}),
    ...(typeof record.trained === "boolean"
      ? { trained: record.trained }
      : {}),
    ...(record.trainingState === "untrained-diagnostic" ||
    record.trainingState === "trained-unverified-quality"
      ? { trainingState: record.trainingState }
      : {}),
    ...(record.semanticQualityClaimed === false
      ? { semanticQualityClaimed: false as const }
      : {}),
    ...(typeof record.partialCoverage === "boolean"
      ? { partialCoverage: record.partialCoverage }
      : {}),
    ...(boundedNumber(record.coveredFraction) !== undefined &&
    Number(record.coveredFraction) <= 1
      ? { coveredFraction: boundedNumber(record.coveredFraction) }
      : {}),
    ...(ideaSource ? { ideaSource } : {}),
    ...(boundedInteger(record.activeAssemblyCount) !== undefined
      ? { activeAssemblyCount: boundedInteger(record.activeAssemblyCount) }
      : {}),
    ...(typeof record.promptProvided === "boolean"
      ? { promptProvided: record.promptProvided }
      : {})
  };
}

export function normalizeChatEngineEvent(
  event: EngineEvent,
  brainId: string,
  inputOwner?: ChatInputReceiptExpectation
): NeuralChatStreamEvent | undefined {
  if (event.brainId !== undefined && event.brainId !== brainId) return undefined;
  const sequence = event.sequence;
  if (
    typeof sequence !== "number" ||
    !Number.isSafeInteger(sequence) ||
    sequence < 0
  ) {
    return undefined;
  }
  const data = objectRecord(event.data);
  if (event.type === "chat-context") {
    if (!inputOwner || event.brainId !== brainId || event.streamId !== inputOwner.turnId) return undefined;
    const context = nativeContextMeasurement(data, brainId, inputOwner.turnId, sequence);
    return context ? { type: "chat-context", sequence, context } : undefined;
  }
  if (event.type === "chat-ponder-episode") {
    const action = normalizeStructuredAction(data?.action, "brain");
    const actionId = data?.actionId;
    if ((data?.state !== "started" && data?.state !== "finished") || !action || action.kind !== "ponder" ||
        typeof actionId !== "string" || !/^[a-f0-9]{32}$/.test(actionId) || event.actionId !== actionId ||
        action.actionId !== actionId || action.parentPonderActionId !== undefined ||
        !["pre-speech", "mid-generation"].includes(action.selectionPhase ?? "") ||
        !Number.isSafeInteger(action.selectionStep) ||
        (data.state === "finished" && !measuredPonderTrace(action))) return undefined;
    return { type: "chat-ponder-episode", sequence, state: data.state, actionId, action };
  }
  if (event.type === "chat-cognition") {
    const progress = normalizeCognitionProgress(data);
    return progress ? { type: "chat-cognition", sequence, progress } : undefined;
  }
  if (event.type === "chat-ponder-self-report") {
    const report = normalizePonderSelfReportDelta(data);
    if (!report || event.actionId !== report.actionId) return undefined;
    return { type: "chat-ponder-self-report", sequence, report };
  }
  if (event.type === "chat-input-accepted") {
    if (!inputOwner || inputOwner.miniRegionIds && (event.brainId !== brainId || event.streamId !== inputOwner.turnId)) return undefined;
    return receivedChatInputStreamEvent(data, inputOwner, sequence);
  }
  if (event.type === "inline-imagination-started" && typeof event.actionId === "string" &&
      /^[a-f0-9]{32}$/i.test(event.actionId)) {
    return { type: "inline-imagination-started", sequence, actionId: event.actionId };
  }
  if (event.type === "chat-token") {
    const delta = boundedWorkerText(data?.delta, 64 * 1024);
    const outputTokens = typeof data?.outputTokens === "number" && Number.isSafeInteger(data.outputTokens) && data.outputTokens >= 0
      ? data.outputTokens : undefined;
    const elapsed = typeof data?.outputElapsedMs === "number" && Number.isFinite(data.outputElapsedMs) && data.outputElapsedMs >= 0
      ? data.outputElapsedMs : undefined;
    const rate = typeof data?.tokensPerSecond === "number" && Number.isFinite(data.tokensPerSecond) && data.tokensPerSecond >= 0
      ? data.tokensPerSecond : undefined;
    return delta || outputTokens !== undefined ? { type: "chat-token", sequence, delta: delta ?? "",
      ...(outputTokens !== undefined ? { outputTokens } : {}),
      ...(elapsed !== undefined ? { outputElapsedMs: elapsed } : {}),
      ...(rate !== undefined ? { tokensPerSecond: rate } : {}) } : undefined;
  }
  if (event.type === "chat-phase") {
    if (
      data?.phase !== "reply-complete-learning" ||
      data.replyComplete !== true ||
      data.turnCommitted !== false ||
      data.learning !== true ||
      data.saving !== true
    ) {
      return undefined;
    }
    return {
      type: "chat-phase",
      sequence,
      phase: "reply-complete-learning",
      replyComplete: true,
      turnCommitted: false,
      learning: true,
      saving: true
    };
  }
  if (event.type === "chat-action") {
    const action = normalizeStructuredAction(data?.action ?? event.data, "brain");
    if (!action) return undefined;
    return {
      type: "chat-action",
      sequence,
      actionId: boundedWorkerText(event.actionId ?? data?.actionId ?? data?.action_id, 128),
      action
    };
  }
  if (event.type === "modality-preview") {
    const preview = normalizeModalityPreview(
      data?.preview ?? event.data,
      sequence,
      event.progress,
      event.message
    );
    if (!preview) return undefined;
    return {
      type: "modality-preview",
      sequence,
      actionId: boundedWorkerText(event.actionId ?? data?.actionId ?? data?.action_id, 128),
      preview
    };
  }
  return undefined;
}

interface WorkerIngestResult {
  duplicate?: boolean;
  transactionKey?: string;
  completedReceipt?: {
    transactionKey?: string;
  };
  recordRecovery?: {
    transactionId?: string;
    transactionKey?: string;
  };
  source?: {
    kind?: string;
    content_hash?: string;
    learned_ideas?: number;
    learned_concepts?: number;
    plasticity_events?: number;
    synaptic_update_events?: number;
    parameter_update_steps?: number;
    parameter_checksum_changed?: boolean;
    warnings?: string[];
    coverage?: WorkerTrainingCoverage;
    modality_trained?: boolean;
    media_coverage?: Record<string, unknown>;
  };
  warnings?: string[];
  coverage?: WorkerTrainingCoverage;
  parameterChecksumBefore?: string;
  parameterChecksumAfter?: string;
  metrics?: Record<string, unknown>;
}

interface WorkerFeedbackResult {
  direction?: "up" | "down";
  localEligibility?: {
    creditRule?: string;
    historicalBackpropagation?: false;
    recordedCalls?: number;
  };
  stdp?: {
    stdp_update?: number;
    plasticity_events?: number;
  };
  parameterChecksumBefore?: string;
  parameterChecksumAfter?: string;
  synapseChecksumBefore?: string;
  synapseChecksumAfter?: string;
  rewardModel?: boolean;
  rlhf?: boolean;
  metrics?: Record<string, unknown>;
}

interface WorkerIdleCycleResult
  extends Omit<IdleCycleResult, "actions" | "actionEvents"> {
  actions?: unknown;
  idleHandoff?: unknown;
  idleDelivery?: unknown;
}

interface MainIdleFlight {
  requestId: string;
  controller: AbortController;
  settled: Promise<void>;
  control?: IdleSpeechSteer;
  handoff?: Promise<void>;
  receipt?: IdleHandoffReceipt;
  error?: unknown;
  delivery?: IdleOutputDelivery;
}

interface WorkerTrainingCoverage extends Partial<TrainingCoverage> {
  completedFiles?: number;
}

export interface StructuredNeuralExperience {
  content: string;
  name: string;
  sourceLabel: string;
  provenanceUrl?: string;
  license?: string;
  licenseUrl?: string;
}

export interface ConfirmedToolRouteOutcome {
  eventId: string;
  /** Main-owned original turn, never a generated argument or reconstructed grant. */
  chatTurnId?: string;
  utterance: string;
  toolId: string;
  action: string;
  arguments?: Record<string, unknown>;
}

export interface ToolRouteLearningResult {
  processed: boolean;
  applied: boolean;
  duplicate: boolean;
  ready: boolean;
  steps: number;
  reason?: string;
}

function coverageCount(value: unknown, fallback = 0): number {
  if (typeof value !== "number" || !Number.isFinite(value)) return fallback;
  return Math.max(0, Math.trunc(value));
}

function workerParametersChanged(worker: WorkerIngestResult | undefined): boolean | undefined {
  if (typeof worker?.source?.parameter_checksum_changed === "boolean") {
    return worker.source.parameter_checksum_changed;
  }
  if (
    typeof worker?.parameterChecksumBefore === "string" &&
    typeof worker.parameterChecksumAfter === "string"
  ) {
    return worker.parameterChecksumBefore !== worker.parameterChecksumAfter;
  }
  return undefined;
}

function normalizeWorkerTrainingCoverage(
  raw: WorkerTrainingCoverage,
  fileBytes: number
): TrainingCoverage {
  const discoveredFiles = coverageCount(raw.discoveredFiles, 1);
  const processedFiles = coverageCount(raw.processedFiles ?? raw.completedFiles);
  const rejectedFiles = coverageCount(raw.rejectedFiles);
  const discoveredRecords = coverageCount(raw.discoveredRecords);
  const processedRecords = coverageCount(raw.processedRecords);
  const rejectedRecords = coverageCount(raw.rejectedRecords);
  const classifiedFiles = processedFiles + rejectedFiles;
  const classifiedRecords = processedRecords + rejectedRecords;
  const complete =
    raw.complete !== false &&
    classifiedFiles === discoveredFiles &&
    classifiedRecords === discoveredRecords;
  return {
    schemaVersion: 1,
    manifestId: "",
    discoveredFiles,
    processedFiles,
    rejectedFiles,
    discoveredRecords,
    processedRecords,
    rejectedRecords,
    discoveredBytes: coverageCount(raw.discoveredBytes, fileBytes),
    processedBytes: coverageCount(raw.processedBytes),
    shards: coverageCount(raw.shards),
    modalityCounts: raw.modalityCounts ?? {},
    errors: raw.errors ?? [],
    errorCount: coverageCount(
      raw.errorCount,
      (raw.errors ?? []).reduce(
        (total, error) => total + coverageCount(error.count, 1),
        0
      )
    ),
    errorsTruncated: raw.errorsTruncated === true,
    complete,
    updatedAt: new Date().toISOString()
  };
}

function hasCompleteTraversal(
  coverage: Pick<
    TrainingCoverage,
    | "discoveredFiles"
    | "processedFiles"
    | "rejectedFiles"
    | "discoveredRecords"
    | "processedRecords"
    | "rejectedRecords"
  >
): boolean {
  return (
    coverage.processedFiles + coverage.rejectedFiles === coverage.discoveredFiles &&
    coverage.processedRecords + coverage.rejectedRecords === coverage.discoveredRecords
  );
}

interface DurableIngestionBaseline {
  committedRecords: number;
  coverage: TrainingCoverage;
}

async function durableIngestionBaseline(
  brainDirectory: string,
  brainId: string,
  manifestId: string,
  entry: DatasetManifestEntry,
  contentHash: string,
  policy: PersistedDataIngestionPolicy,
  epoch: number,
  expectedCommittedRecords: number
): Promise<DurableIngestionBaseline | undefined> {
  if (expectedCommittedRecords <= 0) return undefined;
  try {
    const metadata = objectRecord(
      JSON.parse(
        await readFile(join(brainDirectory, "engine", "brain.json"), "utf8")
      )
    );
    const checkpoints = objectRecord(metadata?.ingestion_checkpoints);
    if (metadata?.brain_id !== brainId || !checkpoints) return undefined;
    const matches: DurableIngestionBaseline[] = [];
    for (const [identity, value] of Object.entries(checkpoints)) {
      const checkpoint = objectRecord(value);
      const coverageAtCommit = objectRecord(checkpoint?.coverageAtCommit);
      if (
        !checkpoint ||
        !coverageAtCommit ||
        checkpoint.format !== "omni-record-ingestion-checkpoint" ||
        checkpoint.status !== "active" ||
        checkpoint.sourceIdentity !== identity ||
        !/^[a-f0-9]{64}$/iu.test(identity) ||
        checkpoint.contentHash !== contentHash ||
        checkpoint.policy !== policy ||
        checkpoint.epoch !== epoch ||
        checkpoint.sourceBytes !== entry.bytes ||
        checkpoint.resolvedKind !== datasetParserKind(entry) ||
        checkpoint.committedRecords !== expectedCommittedRecords ||
        checkpoint.visitedRecords !== coverageAtCommit.discoveredRecords ||
        checkpoint.processedRecords !== coverageAtCommit.processedRecords ||
        checkpoint.rejectedRecords !== coverageAtCommit.rejectedRecords ||
        checkpoint.processedBytes !== coverageAtCommit.processedBytes
      ) {
        continue;
      }
      const localCoverage = {
        ...normalizeWorkerTrainingCoverage(
          coverageAtCommit as WorkerTrainingCoverage,
          entry.bytes
        ),
        manifestId
      };
      if (
        localCoverage.complete ||
        localCoverage.discoveredRecords !== expectedCommittedRecords ||
        localCoverage.processedRecords + localCoverage.rejectedRecords !==
          localCoverage.discoveredRecords
      ) {
        continue;
      }
      matches.push({
        committedRecords: expectedCommittedRecords,
        coverage: localCoverage
      });
    }
    return matches.length === 1 ? matches[0] : undefined;
  } catch {
    // Telemetry recovery is non-authoritative. Missing or changing metadata
    // cannot block the worker from validating its own durable checkpoint.
    return undefined;
  }
}

interface JobRecord extends RuntimeJob {
  cancelled?: boolean;
}

interface IngestProgressDetail {
  coverage?: TrainingCoverage;
  /** Global classified-record baseline, including the current durable cursor. */
  recordsCompleted?: number;
  /** Present only when the whole manifest/epoch record total is exact. */
  recordsTotal?: number;
  currentRecord?: number;
  committedRecords?: number;
  expectedRecords?: number;
  recordTotalKnown?: boolean;
  checkpointCommitted?: boolean;
  /** Hash-bound manifest-entry transaction. Never a path or raw source id. */
  scopeId?: string;
  foundation?: FoundationTelemetrySample;
  resourceReadings?: TrainingResourceReadings;
  /** True only when processedBytes and discoveredBytes use physical source bytes. */
  physicalSourceBytesComparable?: boolean;
  /** Reconcile rollback/resume counters without deriving a speed from the jump. */
  rateBaseline?: boolean;
  /** This baseline came from the atomically committed engine checkpoint. */
  durableBaseline?: boolean;
  /** True only after the worker reports live dataset traversal measurements. */
  traversalMeasured?: boolean;
}

function telemetryClockMs(): number {
  return Math.floor(performance.timeOrigin + performance.now());
}

function resumedTelemetry(
  value: TrainingTelemetry | undefined,
  atMs: number
): TrainingTelemetry | undefined {
  const normalized = normalizePersistedTrainingTelemetry(value);
  if (!normalized) return undefined;
  try {
    return resumeTrainingTelemetry(normalized, atMs);
  } catch {
    // Telemetry is non-authoritative recovery metadata. A future/stale clock
    // must never block the durable dataset cursor from resuming.
    return undefined;
  }
}

function updateIngestionTelemetry(
  job: JobRecord,
  detail: IngestProgressDetail | undefined,
  atMs: number
): void {
  const coverage = detail?.coverage;
  const observedBeforeBaseline = job.telemetry;
  const physicalBytesComparable =
    detail?.physicalSourceBytesComparable === true;
  const previous = detail?.rateBaseline
    ? undefined
    : physicalBytesComparable || !job.telemetry
      ? job.telemetry
      : (() => {
          const {
            bytesTotal: _bytesTotal,
            bytesPerSecond: _bytesPerSecond,
            totalEtaMs: _totalEtaMs,
            ...withoutByteMeasurements
          } = job.telemetry;
          return {
            ...withoutByteMeasurements,
            sampling: {
              ...withoutByteMeasurements.sampling,
              byteSampleAtMs: withoutByteMeasurements.sampling.lastEventAtMs,
              byteSampleCount: withoutByteMeasurements.bytesCompleted
            }
          };
        })();
  const classifiedRecords = coverage
    ? coverageCount(coverage.processedRecords) + coverageCount(coverage.rejectedRecords)
    : 0;
  const recordsCompleted = Math.max(
    classifiedRecords,
    coverageCount(detail?.recordsCompleted),
    coverageCount(detail?.committedRecords),
    previous?.recordsCompleted ?? 0
  );
  const bytesCompleted = physicalBytesComparable
    ? coverage
      ? coverageCount(coverage.processedBytes)
      : previous?.bytesCompleted ?? 0
    : detail?.durableBaseline && coverage
      ? coverageCount(coverage.processedBytes)
      : observedBeforeBaseline?.bytesCompleted ??
        (coverage ? coverageCount(coverage.processedBytes) : 0);
  const bytesTotal = physicalBytesComparable && coverage
    ? coverageCount(coverage.discoveredBytes)
    : undefined;
  const checkpointScopeId =
    detail?.scopeId ?? previous?.nextCheckpoint.scopeId;
  let updated = updateTrainingTelemetry(previous, {
    atMs,
    ...(checkpointScopeId
      ? { scopeId: checkpointScopeId }
      : {}),
    recordsCompleted,
    bytesCompleted,
    ...(detail?.recordsTotal !== undefined
      ? { recordsTotal: detail.recordsTotal }
      : {}),
    ...(bytesTotal !== undefined ? { bytesTotal } : {}),
    ...(detail?.currentRecord !== undefined
      ? { currentRecord: detail.currentRecord }
      : {}),
    ...(detail?.committedRecords !== undefined
      ? { committedRecords: detail.committedRecords }
      : {}),
    ...(detail?.expectedRecords !== undefined
      ? { expectedRecords: detail.expectedRecords }
      : {}),
    ...(detail?.checkpointCommitted === true
      ? { checkpointCommitted: true }
      : {}),
    ...(detail?.foundation ? { foundation: detail.foundation } : {}),
    ...(detail?.resourceReadings
      ? { resourceReadings: detail.resourceReadings }
      : {})
  });
  if (detail?.rateBaseline && observedBeforeBaseline) {
    const elapsedMs = Math.max(
      observedBeforeBaseline.elapsedMs,
      atMs - Date.parse(observedBeforeBaseline.startedAt)
    );
    updated = {
      ...updated,
      startedAt: new Date(Math.max(0, atMs - elapsedMs)).toISOString(),
      elapsedMs
    };
  }
  job.telemetry = updated;
  job.diskSpace = updated.diskSpace;
}

function incompleteIngestionReason(
  job: JobRecord,
  output: unknown
): string | undefined {
  if (job.kind !== "ingestion" && job.kind !== "crawl") return undefined;
  const result = objectRecord(output);
  if (job.kind === "crawl") {
    if (!result) return "Web crawling ended without a complete frontier coverage receipt.";
    if (result.stopped === true) {
      return "Web crawling paused before complete frontier coverage was committed.";
    }
    if (objectRecord(result.coverage)?.complete !== true) {
      return "Web crawling ended before complete frontier coverage was committed.";
    }
    return undefined;
  }
  if (!result) {
    return "Dataset learning ended without a complete manifest coverage receipt.";
  }
  const pauseReason = typeof result.pauseReason === "string"
    ? result.pauseReason.replace(/\0/g, "").replace(/\s+/g, " ").trim().slice(0, 2_000)
    : "";
  if (result.paused === true) {
    return pauseReason || "Dataset learning paused before the current source was committed.";
  }
  const coverage = objectRecord(result.coverage);
  // A successful ingestion must prove its durable manifest traversal. Missing
  // or ambiguous coverage is not success: fail closed so Build cannot unlock
  // chat after a worker/protocol regression drops the completion receipt.
  if (!coverage || coverage.complete !== true) {
    return pauseReason ||
      "Dataset learning ended before complete manifest coverage was committed.";
  }
  return undefined;
}

type CaptureGeometry = { mode: LiveObservationCaptureMode; width: number; height: number; fps: number };

function exactCaptureGeometry(capture: LiveObservationSession["capture"]): CaptureGeometry {
  const { mode, width, height, fps } = capture;
  if (width === undefined || height === undefined || fps === undefined ||
      [width, height, fps].some(value => !Number.isSafeInteger(value) || value < 1))
    throw new Error("Connected Mini Configure needs its measured current capture geometry.");
  return { mode, width, height, fps };
}

interface LiveObservationRecord {
  session: LiveObservationSession;
  lastReceivedSequence: number;
  lastReceivedTimestampMs: number;
  pending: Set<Promise<unknown>>;
  controls: Map<string, LiveObservationControl>;
  controlBurstFrames: Map<string, Set<number>>;
  workerPid?: number;
  connectedMiniVisual?: ConnectedMiniLiveVisualOwner;
  connectedMiniVisualStop?: Promise<LiveObservationSession>;
  releaseConnectedMiniCapture?: () => void;
  connectedMiniBurst?: { controlId: string; accepted: number; sha256: string; unchangedRootSha256?: string; activeChat?: ConnectedMiniWorkingSnapshotWire };
  connectedMiniConfigure?: { controlId: string; original: CaptureGeometry; revision: number; unchangedRootSha256?: string };
  retainedMini?: RetainedMiniLiveObservationOwner;
  releaseRetainedMini?: () => void;
  retainedMiniEnded?: boolean;
  nativeAudioClaims?: Map<number, string>;
  nativeAudioLastSequence?: number;
}

interface WorkerObservationResult {
  session?: unknown;
  observation?: unknown;
  actions?: unknown;
  trace?: unknown;
  sensoryBinding?: unknown;
  connectedMiniCapture?: unknown;
}

const LIVE_VISUAL_PACKET_MIME_TYPES = new Set([
  "image/jpeg",
  "image/png",
  "image/webp"
]);
const LIVE_AUDIO_PACKET_MIME_TYPES = new Set([
  "audio/pcm-f32le",
  "audio/x-pcm-f32le",
  "audio/pcm-s16le",
  "audio/x-pcm-s16le",
  "audio/wav",
  "audio/x-wav",
  "audio/wave",
  "audio/webm",
  "audio/ogg",
  "audio/opus",
  "audio/mp4",
  "audio/aac"
]);

function cloneObservationSession(
  session: LiveObservationSession
): LiveObservationSession {
  return {
    ...session,
    modalities: [...session.modalities],
    permission: { ...session.permission },
    capabilities: { ...session.capabilities },
    capture: { ...session.capture }
  };
}

function livePacketBytes(value: unknown): Buffer {
  if (Buffer.isBuffer(value)) return Buffer.from(value);
  if (value instanceof Uint8Array) {
    return Buffer.from(value.buffer, value.byteOffset, value.byteLength);
  }
  throw new Error("A live observation packet must contain binary bytes.");
}

function livePacketMimeType(
  modality: LiveObservationModality,
  value: unknown
): string {
  if (typeof value !== "string" || value.length > 128) {
    throw new Error("A live observation packet has an invalid MIME type.");
  }
  const normalized = value.trim().toLocaleLowerCase();
  const base = normalized.split(";", 1)[0] ?? "";
  const supported = modality === "audio"
    ? LIVE_AUDIO_PACKET_MIME_TYPES
    : LIVE_VISUAL_PACKET_MIME_TYPES;
  if (!supported.has(base)) {
    throw new Error(`Unsupported live ${modality} packet MIME type.`);
  }
  return normalized;
}

function finiteObservationNumber(
  value: unknown,
  fallback = 0
): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function optionalPositiveSafeInteger(
  value: unknown,
  label: string
): number | undefined {
  if (value === undefined) return undefined;
  if (!Number.isSafeInteger(value) || Number(value) < 1) {
    throw new Error(`${label} must be a positive safe integer.`);
  }
  return Number(value);
}

function normalizeObservationCapture(
  request: LiveObservationSessionStartRequest,
  modalities: LiveObservationModality[]
): LiveObservationSession["capture"] {
  const raw = request.capture;
  const mode = raw?.mode ?? "auto";
  const benchmarkClass = raw?.benchmarkClass ?? "fallback";
  if (!(["auto", "motion", "balanced", "detail"] as const).includes(mode)) {
    throw new Error("Invalid live observation capture mode.");
  }
  if (!(["fallback", "balanced", "high", "native"] as const).includes(benchmarkClass)) {
    throw new Error("Invalid live observation benchmark class.");
  }
  const sourceNativeWidth = optionalPositiveSafeInteger(
    raw?.sourceNativeWidth,
    "Source-native width"
  );
  const sourceNativeHeight = optionalPositiveSafeInteger(
    raw?.sourceNativeHeight,
    "Source-native height"
  );
  const sourceNativeFps = optionalPositiveSafeInteger(
    raw?.sourceNativeFps,
    "Source-native FPS"
  );
  let width = optionalPositiveSafeInteger(raw?.width, "Capture width");
  let height = optionalPositiveSafeInteger(raw?.height, "Capture height");
  let fps = optionalPositiveSafeInteger(raw?.fps, "Capture FPS");
  const audioSampleRate = optionalPositiveSafeInteger(
    raw?.audioSampleRate,
    "Capture audio sample rate"
  );
  const visual = modalities.some((value) => value !== "audio");
  if (visual && benchmarkClass === "fallback") {
    width = Math.min(320, sourceNativeWidth ?? 320);
    height = Math.min(180, sourceNativeHeight ?? 180);
    fps = Math.min(1, sourceNativeFps ?? 1);
  }
  if (
    (sourceNativeWidth !== undefined && width !== undefined && width > sourceNativeWidth) ||
    (sourceNativeHeight !== undefined && height !== undefined && height > sourceNativeHeight) ||
    (sourceNativeFps !== undefined && fps !== undefined && fps > sourceNativeFps)
  ) {
    throw new Error("Negotiated capture values exceed the source-native bounds.");
  }
  return {
    mode,
    ...(width !== undefined ? { width } : {}),
    ...(height !== undefined ? { height } : {}),
    ...(fps !== undefined ? { fps } : {}),
    ...(sourceNativeWidth !== undefined ? { sourceNativeWidth } : {}),
    ...(sourceNativeHeight !== undefined ? { sourceNativeHeight } : {}),
    ...(sourceNativeFps !== undefined ? { sourceNativeFps } : {}),
    ...(audioSampleRate !== undefined ? { audioSampleRate } : {}),
    benchmarkClass,
    revision: 0
  };
}

function liveObservationTransportEnvelope(
  capture: LiveObservationSession["capture"],
  modalities: LiveObservationModality[]
): { maxPacketBytes: number; maxInFlight: number } {
  const heap = getHeapStatistics();
  const heapAvailable = Math.max(
    1,
    heap.heap_size_limit - process.memoryUsage().heapUsed - memoryReserveBytes()
  );
  const systemAvailable = Math.max(1, freemem() - memoryReserveBytes());
  // Live transport may use only a measured fraction of both reserves. This is
  // a resource watermark, not a resolution, FPS, packet, or queue product cap.
  const resourceEnvelope = Math.max(
    1,
    // Base64 JSON-RPC temporarily expands a packet; reserve enough room for
    // the encoded line, decoded bytes, and the active neural tensor together.
    Math.floor(Math.min(heapAvailable / 6, systemAvailable / 12))
  );
  let sourcePacketBudget = 0;
  if (modalities.some((value) => value !== "audio")) {
    const width = capture.sourceNativeWidth ?? capture.width;
    const height = capture.sourceNativeHeight ?? capture.height;
    if (width !== undefined && height !== undefined) {
      const decodedBytes = BigInt(width) * BigInt(height) * 4n;
      sourcePacketBudget = Number(
        decodedBytes > BigInt(Number.MAX_SAFE_INTEGER)
          ? BigInt(Number.MAX_SAFE_INTEGER)
          : decodedBytes
      );
    }
  }
  // Independently decodable audio chunks have no image-like source dimensions;
  // the live resource envelope is their honest bound.
  if (modalities.includes("audio")) sourcePacketBudget = resourceEnvelope;
  if (sourcePacketBudget <= 0) sourcePacketBudget = resourceEnvelope;
  const maxPacketBytes = Math.max(
    1,
    Math.min(resourceEnvelope, sourcePacketBudget)
  );
  const resourceParallelism = Math.max(
    1,
    Math.floor(resourceEnvelope / Math.max(1, maxPacketBytes * 2))
  );
  const maxInFlight = capture.benchmarkClass === "fallback"
    ? 1
    : Math.max(1, Math.min(availableParallelism(), resourceParallelism));
  return { maxPacketBytes, maxInFlight };
}

interface MergeFileCandidate extends AgentMergeFilePreview {
  absoluteSourcePath?: string;
  blobHash?: string;
  evidenceFingerprint?: string;
}

interface MergePlan {
  source: BrainDocument;
  target: BrainDocument;
  evidenceDigest: string;
  newEvidence: number;
  duplicateEvidence: number;
  files: MergeFileCandidate[];
  substrate: AgentMergeSubstratePreview;
  preview: AgentMergePreview;
}

interface StoredMergePlanDescriptor {
  schemaVersion: 1;
  sourceBrainId: string;
  targetBrainId: string;
  sourceUpdatedAt: string;
  targetUpdatedAt: string;
  evidenceDigest: string;
  newEvidence: number;
  duplicateEvidence: number;
  files: MergeFileCandidate[];
  substrate: AgentMergeSubstratePreview;
  preview: AgentMergePreview;
}

function mergedEvidenceSourceId(
  targetBrainId: string,
  fingerprint: string,
  sourceId: string
): string {
  return `merge-${sha256(`${targetBrainId}\0${fingerprint}\0${sourceId}`).slice(0, 58)}`;
}

function sha256(value: Buffer | string): string {
  return createHash("sha256").update(value).digest("hex");
}

function datasetTransactionKey(
  manifestId: string,
  entryIndex: number,
  epoch: number,
  contentHash: string,
  policy: PersistedDataIngestionPolicy,
  runId?: string
): string {
  return sha256(
    [
      runId ? "omni-dataset-entry-v2" : "omni-dataset-entry-v1",
      ...(runId ? [runId] : []),
      manifestId, entryIndex, epoch, contentHash, policy
    ].join("\0")
  );
}

function boundedReceiptWarnings(values: readonly string[]): string[] {
  return values
    .slice(0, 64)
    .map((value) => String(value).replace(/\0/g, "").slice(0, 4_096));
}

function mergeCountRecord(
  value: unknown,
  fields: readonly string[]
): Record<string, number> | undefined {
  const record = objectRecord(value);
  if (!record) return undefined;
  const result: Record<string, number> = {};
  for (const field of fields) {
    const count = record[field];
    if (
      typeof count !== "number" ||
      !Number.isSafeInteger(count) ||
      count < 0
    ) {
      return undefined;
    }
    result[field] = count;
  }
  return result;
}

function normalizeAgentMergeContext(value: unknown): import("../shared/types").AgentMergeRetainedContext | undefined {
  const row = objectRecord(value);
  const counts = mergeCountRecord(row, ["sourceTokens", "targetTokens", "duplicateTokens", "addedTokens"]);
  if (!row || row.version !== 1 || !counts ||
    typeof row.sourceSha256 !== "string" || !/^[a-f0-9]{64}$/.test(row.sourceSha256) ||
    typeof row.targetSha256 !== "string" || !/^[a-f0-9]{64}$/.test(row.targetSha256) ||
    counts.sourceTokens !== counts.duplicateTokens! + counts.addedTokens!) return undefined;
  return { version: 1, sourceSha256: row.sourceSha256, targetSha256: row.targetSha256,
    sourceTokens: counts.sourceTokens!, targetTokens: counts.targetTokens!,
    duplicateTokens: counts.duplicateTokens!, addedTokens: counts.addedTokens! };
}

function normalizeMergeSubstratePreview(
  value: unknown,
  sourceBrainId: string,
  targetBrainId: string,
  includeRetainedContext = false
): AgentMergeSubstratePreview | undefined {
  const record = objectRecord(value);
  if (
    !record ||
    record.schemaVersion !== 1 ||
    record.engineSchemaVersion !== 1 ||
    record.sourceBrainId !== sourceBrainId ||
    record.targetBrainId !== targetBrainId ||
    record.weightsAveraged !== false
  ) {
    return undefined;
  }
  const retainedContext = normalizeAgentMergeContext(record.retainedContext);
  if (includeRetainedContext ? !retainedContext : record.retainedContext !== undefined) return undefined;
  const shaFields = [
    "digest",
    "sourceStateSha256",
    "targetStateSha256",
    "sourceParameterSha256",
    "targetParameterSha256",
    "sourceConfigSha256",
    "targetConfigSha256"
  ] as const;
  const hashes = Object.fromEntries(
    shaFields.map((field) => [
      field,
      typeof record[field] === "string" &&
      /^[a-f0-9]{64}$/.test(record[field] as string)
        ? record[field]
        : undefined
    ])
  ) as Record<(typeof shaFields)[number], string | undefined>;
  if (shaFields.some((field) => !hashes[field])) return undefined;
  const countFields = [
    "neurons",
    "assemblies",
    "synapses",
    "replayExamples"
  ] as const;
  const sourceCounts = mergeCountRecord(record.sourceCounts, countFields);
  const targetCounts = mergeCountRecord(record.targetCounts, countFields);
  const additions = mergeCountRecord(record.additions, countFields);
  const duplicates = mergeCountRecord(record.duplicates, countFields);
  const divergent = mergeCountRecord(
    record.divergent,
    ["neurons", "assemblies", "synapses"]
  );
  if (!sourceCounts || !targetCounts || !additions || !duplicates || !divergent) {
    return undefined;
  }
  for (const field of countFields) {
    if (additions[field]! + duplicates[field]! !== sourceCounts[field]) {
      return undefined;
    }
  }
  return {
    schemaVersion: 1,
    engineSchemaVersion: 1,
    digest: hashes.digest!,
    ...(retainedContext ? { retainedContext } : {}),
    sourceStateSha256: hashes.sourceStateSha256!,
    targetStateSha256: hashes.targetStateSha256!,
    sourceParameterSha256: hashes.sourceParameterSha256!,
    targetParameterSha256: hashes.targetParameterSha256!,
    sourceConfigSha256: hashes.sourceConfigSha256!,
    targetConfigSha256: hashes.targetConfigSha256!,
    sourceCounts: sourceCounts as AgentMergeSubstratePreview["sourceCounts"],
    targetCounts: targetCounts as AgentMergeSubstratePreview["targetCounts"],
    additions: additions as AgentMergeSubstratePreview["additions"],
    duplicates: duplicates as AgentMergeSubstratePreview["duplicates"],
    divergent: divergent as AgentMergeSubstratePreview["divergent"],
    weightsAveraged: false
  };
}

function safeMergeName(value: string): string {
  return (
    value
      .replace(/[<>:"/\\|?*\u0000-\u001f]/g, "-")
      .replace(/[. ]+$/g, "")
      .slice(0, 100) || "artifact"
  );
}

function portableRelative(path: string): string {
  return path.split(sep).join("/");
}

function pathWithin(root: string, candidate: string): boolean {
  const value = relative(resolve(root), resolve(candidate));
  return value === "" || (!isAbsolute(value) && value !== ".." && !value.startsWith(`..${sep}`));
}

async function containedRegularFile(
  root: string,
  candidate: string
): Promise<string | undefined> {
  try {
    const info = await lstat(candidate);
    if (info.isSymbolicLink() || !info.isFile()) return undefined;
    const [realRoot, realCandidate] = await Promise.all([realpath(root), realpath(candidate)]);
    return pathWithin(realRoot, realCandidate) ? realCandidate : undefined;
  } catch {
    return undefined;
  }
}

async function assertSafeDestinationParents(root: string, candidate: string): Promise<void> {
  if (!pathWithin(root, candidate) || resolve(root) === resolve(candidate)) {
    throw new Error("Merge destination escapes the target brain directory.");
  }
  const relativeDestination = relative(resolve(root), resolve(candidate));
  const parts = relativeDestination.split(sep).slice(0, -1);
  let current = resolve(root);
  for (const part of parts) {
    current = join(current, part);
    try {
      const info = await lstat(current);
      if (info.isSymbolicLink() || !info.isDirectory()) {
        throw new Error("Merge destination contains a symbolic link or non-directory parent.");
      }
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return;
      throw error;
    }
  }
}

function evidenceFingerprint(source: TrainingSource): string {
  if (source.contentHash && /^[a-f0-9]{64}$/i.test(source.contentHash)) {
    return `content:${source.contentHash.toLocaleLowerCase()}`;
  }
  if (source.blobHash && /^[a-f0-9]{64}$/i.test(source.blobHash)) {
    return `blob:${source.blobHash.toLocaleLowerCase()}`;
  }
  return `metadata:${sha256(
    JSON.stringify({
      name: source.name,
      kind: source.kind,
      bytes: source.bytes,
      provenanceUrl: source.provenanceUrl ?? "",
      importedAt: source.importedAt
    })
  )}`;
}

function retainsMergedBlob(target: BrainDocument, source: TrainingSource): boolean {
  const recipe = target.config.memoryRecipe ?? "adaptive-retention";
  if (recipe === "synapses-only") return false;
  return (
    recipe === "total-recall" ||
    source.policy === "archive" ||
    source.kind === "image" ||
    source.kind === "audio" ||
    source.kind === "video"
  );
}

function cleanMessage(value: string): string {
  return cleanChatInput(value);
}

function normalizeToolId(toolId: string): string {
  const normalized = toolId.trim().toLocaleLowerCase();
  if (!/^[a-z][a-z0-9.-]{1,79}$/.test(normalized)) throw new Error("Invalid tool id.");
  return normalized;
}

function trainingKind(path: string): TrainingSource["kind"] {
  const datasetFormat = detectDatasetFormat(path);
  if (datasetFormat === "csv" || datasetFormat === "tsv") return "csv";
  if (datasetFormat === "parquet") return "parquet";
  if (datasetFormat === "arrow") return "arrow";
  if (
    datasetFormat === "archive" ||
    datasetFormat === "webdataset" ||
    datasetFormat === "epub" ||
    datasetFormat === "office"
  ) {
    return "archive";
  }
  if (datasetFormat === "sqlite") return "sqlite";
  if (datasetFormat === "huggingface") return "dataset";
  const extension = extname(path).toLocaleLowerCase();
  if (extension === ".pdf") return "pdf";
  if (extension === ".txt") return "text";
  if ([".md", ".mdx", ".rst"].includes(extension)) return "markdown";
  if ([".json", ".jsonl"].includes(extension)) return "json";
  if (
    [
      ".ts",
      ".tsx",
      ".js",
      ".jsx",
      ".py",
      ".rs",
      ".go",
      ".java",
      ".cs",
      ".cpp",
      ".cc",
      ".c",
      ".h",
      ".hpp",
      ".swift",
      ".kt",
      ".sql",
      ".html",
      ".css",
      ".scss",
      ".yaml",
      ".yml",
      ".toml"
    ].includes(extension)
  ) {
    return "code";
  }
  if (
    [
      ".png",
      ".jpg",
      ".jpeg",
      ".webp",
      ".gif",
      ".bmp",
      ".tif",
      ".tiff",
      ".avif",
      ".heic",
      ".heif",
      ".jp2",
      ".j2k",
      ".jpf",
      ".jpx",
      ".jxl",
      ".raw",
      ".dng"
    ].includes(extension)
  ) {
    return "image";
  }
  if (
    [
      ".wav",
      ".mp3",
      ".flac",
      ".m4a",
      ".aac",
      ".ogg",
      ".oga",
      ".opus",
      ".aiff",
      ".aif",
      ".wma",
      ".caf",
      ".alac",
      ".amr",
      ".au",
      ".snd",
      ".mka"
    ].includes(extension)
  ) {
    return "audio";
  }
  if (
    [
      ".mp4",
      ".webm",
      ".mov",
      ".mkv",
      ".avi",
      ".m4v",
      ".mpeg",
      ".mpg",
      ".wmv",
      ".flv",
      ".3gp",
      ".3g2",
      ".ogv",
      ".mts",
      ".m2ts",
      ".vob"
    ].includes(extension)
  ) {
    return "video";
  }
  return "unknown";
}

/**
 * Preserve the exact streaming parser contract from the committed manifest.
 * TrainingSource.kind is intentionally coarser for the UI/ledger (for example,
 * JSONL is recorded as JSON), but sending that coarse value to the worker turns
 * a multi-gigabyte JSONL file into one JSON document and makes TSV use commas.
 */
function datasetParserKind(entry: DatasetManifestEntry): string {
  switch (entry.format) {
    case "epub":
    case "office":
    case "archive":
    case "webdataset":
      return "archive";
    case "huggingface":
      // "dataset" asks the worker to inspect the referenced manifest/shards.
      return "dataset";
    default:
      return entry.format;
  }
}

export function pluginParserBindingSha256(binding: NonNullable<DatasetManifestEntry["pluginFormat"]>): string {
  if (binding.executable?.kind === "runtime-stream" && binding.executable.outputFormat === "media-assets") return sha256([
    "omni-plugin-parser-binding-v4",
    binding.pluginId,
    binding.contentSha256,
    binding.formatId,
    binding.parserFormat,
    ...(binding.inputMediaType ? [binding.inputMediaType] : []),
    binding.executable.kind,
    binding.executable.moduleId,
    binding.executable.moduleSha256,
    binding.executable.abi,
    binding.executable.outputFormat,
    ...(binding.executable.outputMediaTypes ?? [])
  ].join("\0"));
  if (binding.executable) return sha256([
    binding.inputMediaType ? "omni-plugin-parser-binding-v3" : "omni-plugin-parser-binding-v2",
    binding.pluginId,
    binding.contentSha256,
    binding.formatId,
    binding.parserFormat,
    ...(binding.inputMediaType ? [binding.inputMediaType] : []),
    binding.executable.kind,
    binding.executable.moduleId,
    binding.executable.moduleSha256,
    binding.executable.abi,
    binding.executable.outputFormat
  ].join("\0"));
  return sha256([
    binding.inputMediaType ? "omni-plugin-parser-binding-v2" : "omni-plugin-parser-binding-v1",
    binding.pluginId,
    binding.contentSha256,
    binding.formatId,
    binding.parserFormat,
    ...(binding.inputMediaType ? [binding.inputMediaType] : [])
  ].join("\0"));
}

function datasetParserBindingSha256(entry: DatasetManifestEntry): string | undefined {
  return entry.pluginFormat ? pluginParserBindingSha256(entry.pluginFormat) : undefined;
}

function connectedMiniDatasetParserEvidence(entry: DatasetManifestEntry,
  provenance: PluginParserExecutionProvenance): ConnectedMiniPreparedJsonl {
  const binding = entry.pluginFormat;
  if (entry.format !== "jsonl" || binding?.parserFormat !== "jsonl" || binding.executable?.outputFormat !== "jsonl" ||
      provenance.inputMediaType !== entry.sourceMediaType?.value) {
    throw new Error("Connected Mini prepared JSON Lines requires its reviewed executable parser and exact source MIME.");
  }
  return checkedConnectedMiniPreparedJsonl({ parserBindingSha256: pluginParserBindingSha256(binding), parserExecution: provenance },
    entry.contentSha256, entry.bytes);
}

function connectedMiniDatasetParserAlias(entry: DatasetManifestEntry): ConnectedMiniParserAlias | undefined {
  const binding = entry.pluginFormat;
  if (!binding || binding.executable) return undefined;
  if (entry.format !== binding.parserFormat || entry.sourceMediaType?.value !== binding.inputMediaType)
    throw new Error("Connected Mini alias requires its exact original reviewed parser format and source MIME.");
  return checkedConnectedMiniParserAlias({ parserBindingSha256: pluginParserBindingSha256(binding), binding });
}

function connectedMiniDatasetMediaBinding(entry: DatasetManifestEntry) {
  const binding = entry.pluginFormat;
  if (entry.format === "archive" && binding?.parserFormat === "archive" && binding.executable?.kind === "runtime-stream" &&
      binding.executable.outputFormat === "media-assets" && entry.sourceMediaType?.value === binding.inputMediaType) return binding;
  return undefined;
}

function sameParserExecution(
  left: PluginParserExecutionProvenance | undefined,
  right: PluginParserExecutionProvenance | undefined
): boolean {
  if (!left || !right) return left === right;
  return left.format === right.format && left.version === right.version && left.pluginId === right.pluginId &&
    left.packageSha256 === right.packageSha256 && left.formatId === right.formatId && left.moduleId === right.moduleId &&
    left.moduleSha256 === right.moduleSha256 && left.abi === right.abi && left.sourceSha256 === right.sourceSha256 &&
    left.sourceBytes === right.sourceBytes && left.inputMediaType === right.inputMediaType && left.outputSha256 === right.outputSha256 &&
    left.outputBytes === right.outputBytes && left.outputRecords === right.outputRecords && left.outputKind === right.outputKind &&
    left.outputAssets === right.outputAssets && left.assetManifestSha256 === right.assetManifestSha256 &&
    JSON.stringify(left.outputModalityCounts) === JSON.stringify(right.outputModalityCounts) && left.complete === right.complete;
}

interface WebPluginParserSelectionPlan {
  binding: NonNullable<DatasetManifestEntry["pluginFormat"]>;
  bindingSha256: string;
  inputMediaType?: string;
  sourceName: string;
}

interface WebPluginParserPlan extends WebPluginParserSelectionPlan {
  transactionKey: string;
}

interface ActiveWebPluginParser {
  lease: PluginTrainingFormatLease;
  prepared?: PluginPreparedTrainingSource;
  signal: AbortSignal;
  workerPath: string;
  workerKind: string;
  workerContentHash: string;
  noAssets: boolean;
}

function webPluginParserTransactionKey(
  brainId: string,
  url: string,
  contentHash: string,
  bindingSha256: string,
  policy: PersistedDataIngestionPolicy
): string {
  return sha256(["omni-web-plugin-parser-v1", brainId, url, contentHash, bindingSha256, policy].join("\0"));
}

function workerText(result: WorkerChatResult | undefined): string | undefined {
  if (!result) return undefined;
  for (const candidate of [result.text, result.response, result.content]) {
    if (typeof candidate === "string" && candidate.trim()) return candidate.trim();
  }
  return undefined;
}

function receiptTimestamp(value: unknown, label: string): string {
  if (typeof value !== "string" || !Number.isFinite(Date.parse(value))) {
    throw new Error(`Committed chat ${label} timestamp is invalid.`);
  }
  return new Date(value).toISOString();
}

function receiptIdentifier(value: unknown, label: string): string {
  if (
    typeof value !== "string" ||
    !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(value)
  ) {
    throw new Error(`Committed chat ${label} id is invalid.`);
  }
  return value;
}

function receiptCount(value: unknown, label: string): number {
  if (!Number.isSafeInteger(value) || Number(value) < 0) {
    throw new Error(`Committed chat ${label} counter is invalid.`);
  }
  return Number(value);
}

function receiptAttentionEpoch(...values: unknown[]): number {
  const present = values.filter((value) => value !== undefined);
  if (!present.length) return 0;
  if (
    present.some(
      (value) => typeof value !== "number" ||
        !Number.isSafeInteger(value) ||
        value < 0
    ) ||
    present.some((value) => value !== present[0])
  ) {
    throw new Error("Committed chat attention epoch is inconsistent.");
  }
  return Number(present[0]);
}

function generationPresentationEnd(human: Record<string, unknown>, assistant: Record<string, unknown>,
  trace: Record<string, unknown>, receiptEnd?: unknown): ChatGenerationEnd | undefined {
  const markers = [human.generation_end, assistant.generation_end, receiptEnd];
  const admittedHuman = human.input_accepted_before_reply === true && trace.input_accepted_before_reply === true;
  const disposition = trace.generation_stop_reason === "steered" ? "steered" :
    trace.generation_stop_reason === "native-action-stop" ? "native-stop" :
      trace.generation_stop_reason === "no-reply" ? "no-reply" : undefined;
  if (markers.some((marker) => marker !== undefined && marker !== disposition)) {
    throw new Error("Committed chat generation disposition is inconsistent.");
  }
  if (disposition === "no-reply" && (
    markers.some((marker, index) => marker !== "no-reply" && !(index === 0 && marker === undefined && admittedHuman)) ||
    assistant.content !== "" ||
    !["no-generated-tokens", "no-decoded-text", "whitespace-only", "no-printable-text"]
      .includes(String(trace.generation_no_reply_reason)) ||
    trace.generation_printable_text_characters !== 0 ||
    !Number.isSafeInteger(trace.generated_token_count) || Number(trace.generated_token_count) < 0 ||
    (trace.generation_no_reply_reason === "no-generated-tokens") !== (trace.generated_token_count === 0) ||
    typeof trace.generation_decoder_stop_reason !== "string" || !trace.generation_decoder_stop_reason
  )) {
    throw new Error("Committed no-reply disposition is not bound to saved zero-text evidence.");
  }
  return disposition;
}

function committedSelfWaitId(assistant: Record<string, unknown>, trace: Record<string, unknown>, receiptId: unknown): string | undefined {
  const id = assistant.self_wait_id;
  if (id === undefined && trace.self_wait_id === undefined && receiptId === undefined &&
      trace.generation_decoder_stop_reason !== "self-wait") return undefined;
  if (typeof id !== "string" || !id || id.trim() !== id || /[\0\r\n]/.test(id) ||
      trace.self_wait_id !== id || receiptId !== id || trace.generation_decoder_stop_reason !== "self-wait")
    throw new Error("Quiet-wait completion is not bound to its saved native turn receipt.");
  return id;
}

function committedPonderSelfReports(value: unknown): PonderSelfReport[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) throw new Error("Committed Ponder self-reports are invalid.");
  const ids = new Set<string>(), actions = new Set<string>();
  return value.map(entry => {
    const report = validatePonderSelfReport(entry, text => createHash("sha256").update(text).digest("hex"));
    if (report.state !== "complete" || ids.has(report.id) || actions.has(report.actionId))
      throw new Error("Committed Ponder self-report identity is duplicated or incomplete.");
    ids.add(report.id); actions.add(report.actionId); return report;
  });
}

function validateCommittedChatReceipt(
  value: WorkerChatReceiptResult,
  expected: {
    brainId: string;
    turnId: string;
    input: string;
    inputSha256: string;
    minimumInferenceCount: number;
    inheritedInputAlias?: InheritedInputAlias;
  },
  connectedMini?: ConnectedMiniCommittedChatReceiptProof
): ValidatedChatReceipt | undefined {
  if (connectedMini) {
    connectedMini.require();
    if (connectedMini.receipt !== value || expected.inheritedInputAlias) {
      throw new Error("The Connected Mini receipt is not its issued current native turn.");
    }
  }
  if (
    value.format !== "omni-chat-turn-receipt-query" ||
    value.formatVersion !== 1 ||
    value.brainId !== expected.brainId ||
    value.turnId !== expected.turnId ||
    value.inputSha256 !== expected.inputSha256
  ) {
    throw new Error("Committed chat receipt identity is invalid.");
  }
  const inferenceCount = receiptCount(value.inferenceCount, "inference");
  if (value.committed !== true) {
    if (value.committed !== false || value.turnCommitted !== false) {
      throw new Error("Committed chat receipt state is invalid.");
    }
    return undefined;
  }
  if (
    value.turnCommitted !== true ||
    value.idempotentCompletion !== true ||
    typeof value.legacyMatched !== "boolean" ||
    inferenceCount !== expected.minimumInferenceCount + 1 ||
    typeof value.parameterChecksumAfter !== "string" ||
    !/^[a-f0-9]{64}$/.test(value.parameterChecksumAfter) ||
    (!connectedMini && (typeof value.substrateGeneration !== "string" ||
      !/^[a-f0-9]{64}$/.test(value.substrateGeneration) ||
      typeof value.mutableStateGeneration !== "string" ||
      !/^[a-f0-9]{64}$/.test(value.mutableStateGeneration)))
  ) {
    throw new Error("Committed chat receipt proof is invalid.");
  }
  const engineUpdatedAt = receiptTimestamp(value.engineUpdatedAt, "engine");
  const human = objectRecord(value.humanMessage);
  const assistant = objectRecord(value.brainMessage);
  const rawTrace = objectRecord(value.trace);
  if (!human || !assistant || !rawTrace) {
    throw new Error("Committed chat receipt presentation is invalid.");
  }
  const humanId = receiptIdentifier(human.id, "human message");
  const brainMessageId = receiptIdentifier(assistant.id, "brain message");
  const traceId = receiptIdentifier(rawTrace.id, "trace");
  const inheritedAlias = expected.inheritedInputAlias;
  if (inheritedAlias && (humanId !== inheritedAlias.humanMessageId || human.turnId !== inheritedAlias.originalTurnId ||
      (human.attention_epoch ?? human.attentionEpoch ?? 0) !== inheritedAlias.attentionEpoch || inheritedAlias.inputSha256 !== expected.inputSha256)) {
    throw new Error("Committed inherited input lost its original human turn and attention owner.");
  }
  const humanContent = human.content;
  const brainContent = assistant.content;
  const ponderSelfReports = committedPonderSelfReports(assistant.ponder_self_reports ?? assistant.ponderSelfReports);
  const tracePonderSelfReports = committedPonderSelfReports(rawTrace.ponder_self_reports ?? rawTrace.ponderSelfReports);
  if (JSON.stringify(ponderSelfReports) !== JSON.stringify(tracePonderSelfReports))
    throw new Error("Committed Ponder self-reports differ between message and trace custody.");
  const generationEnd = generationPresentationEnd(human, assistant, rawTrace, value.generationEnd);
  const selfWaitId = committedSelfWaitId(assistant, rawTrace, value.selfWaitId);
  if ((value.noReply === true) !== (generationEnd === "no-reply")) {
    throw new Error("Committed no-reply flag is not bound to its durable receipt.");
  }
  if (
    human.role !== "human" ||
    assistant.role !== "brain" ||
    typeof humanContent !== "string" ||
    (!humanContent.trim() && human.native_audio_input === undefined && human.nativeAudioInput === undefined) ||
    humanContent.includes("\0") ||
    humanContent !== expected.input ||
    observedChatInputHash(humanContent, human.native_audio_input ?? human.nativeAudioInput) !== expected.inputSha256 ||
    typeof brainContent !== "string" ||
    (generationEnd === "no-reply" ? brainContent !== "" :
      (!brainContent.length || (!generationEnd && !brainContent.trim()))) ||
    brainContent.includes("\0") ||
    assistant.traceId !== traceId ||
    rawTrace.input_sha256 !== expected.inputSha256 ||
    rawTrace.parameter_checksum_after !== value.parameterChecksumAfter ||
    typeof rawTrace.parameter_checksum_before !== "string" ||
    !/^[a-f0-9]{64}$/.test(rawTrace.parameter_checksum_before)
  ) {
    throw new Error("Committed chat receipt content binding is invalid.");
  }
  if (
    (value.legacyMatched === false && rawTrace.turn_id !== expected.turnId) ||
    (value.legacyMatched === true && rawTrace.turn_id !== undefined)
  ) {
    throw new Error("Committed chat receipt turn binding is invalid.");
  }
  const humanCreatedAt = receiptTimestamp(human.createdAt, "human message");
  const brainCreatedAt = receiptTimestamp(assistant.createdAt, "brain message");
  const traceCreatedAt = receiptTimestamp(
    rawTrace.created_at ?? rawTrace.createdAt,
    "trace"
  );
  const epoch = receiptAttentionEpoch(
    ...(inheritedAlias ? [] : [human.attention_epoch ?? human.attentionEpoch]),
    assistant.attention_epoch ?? assistant.attentionEpoch,
    rawTrace.attention_epoch ?? rawTrace.attentionEpoch
  );
  if (
    Date.parse(brainCreatedAt) < Date.parse(humanCreatedAt) ||
    Date.parse(traceCreatedAt) < Date.parse(brainCreatedAt) ||
    Date.parse(engineUpdatedAt) < Date.parse(traceCreatedAt)
  ) {
    throw new Error("Committed chat receipt timestamps are inconsistent.");
  }
  const rawSteps = rawTrace.steps;
  if (rawSteps !== undefined && !Array.isArray(rawSteps)) {
    throw new Error("Committed chat trace steps are invalid.");
  }
  const steps = (rawSteps ?? []).flatMap((value) => {
    const step = objectRecord(value);
    if (
      !step ||
      typeof step.stage !== "string" ||
      typeof step.detail !== "string" ||
      step.stage.length > 200 ||
      step.detail.length > 4_000 ||
      (step.value !== undefined && typeof step.value !== "string")
    ) {
      throw new Error("Committed chat trace step is invalid.");
    }
    return [{
      stage: step.stage,
      detail: step.detail,
      ...(typeof step.value === "string"
        ? { value: step.value.slice(0, 4_000) }
        : {})
    }];
  }).slice(0, 100);
  const finiteOptional = (field: string): number | undefined => {
    const candidate = rawTrace[field];
    if (candidate === undefined) return undefined;
    if (typeof candidate !== "number" || !Number.isFinite(candidate)) {
      throw new Error(`Committed chat trace ${field} is invalid.`);
    }
    return candidate;
  };
  const note = rawTrace.note;
  if (note !== undefined && typeof note !== "string") {
    throw new Error("Committed chat trace note is invalid.");
  }
  return {
    humanMessage: {
      id: humanId,
      role: "human",
      content: humanContent,
      createdAt: humanCreatedAt,
      ...(inheritedAlias ? { turnId: inheritedAlias.originalTurnId } : value.legacyMatched === false ? { turnId: expected.turnId } : {}),
      runtime: "adaptive-core",
      status: "complete",
      attentionEpoch: inheritedAlias?.attentionEpoch ?? epoch,
      ...taskInputSource(human, expected.inputSha256),
      ...(generationEnd && human.generation_end !== undefined ? { generationEnd } : {})
    },
    brainMessage: {
      id: brainMessageId,
      role: "brain",
      content: brainContent,
      createdAt: brainCreatedAt,
      ...(value.legacyMatched === false ? { turnId: expected.turnId } : {}),
      traceId,
      runtime: "adaptive-core",
      status: "complete",
      attentionEpoch: epoch,
      ...(ponderSelfReports.length ? { ponderSelfReports } : {}),
      ...(selfWaitId ? { selfWaitId } : {}),
      ...(generationEnd ? { generationEnd } : {})
    },
    trace: {
      id: traceId,
      created_at: traceCreatedAt,
      seed: finiteOptional("seed"),
      parameter_checksum_before: rawTrace.parameter_checksum_before,
      parameter_checksum_after: value.parameterChecksumAfter,
      parameter_delta_norm: finiteOptional("parameter_delta_norm"),
      core_parameter_delta_norm: finiteOptional("parameter_delta_norm"),
      parameter_delta_scope: connectedMini && typeof rawTrace.parameter_delta_scope === "string" ? rawTrace.parameter_delta_scope
        : "decoder, memory_bridge, idea_adapter, liquid only; signed ternary-level/control-value net L2",
      substrate_parameter_delta_norm: null,
      substrate_parameter_delta_measured: false,
      parameter_checksum_scope: connectedMini && typeof rawTrace.parameter_checksum_scope === "string" ? rawTrace.parameter_checksum_scope
        : "module-registered learned tensors; excludes VSA vectors and sparse substrate edges",
      stdp_update: finiteOptional("stdp_update"),
      spike_rate: finiteOptional("spike_rate"),
      train_loss: finiteOptional("train_loss"),
      generation_entropy: finiteOptional("generation_entropy"),
      ponder_steps: finiteOptional("ponder_steps"),
      steps,
      note: typeof note === "string" ? note.slice(0, 4_000) : undefined,
      attention_epoch: epoch,
      generation_stop_reason: typeof rawTrace.generation_stop_reason === "string" ? rawTrace.generation_stop_reason : undefined,
      generation_decoder_stop_reason: typeof rawTrace.generation_decoder_stop_reason === "string" ? rawTrace.generation_decoder_stop_reason : undefined,
      ...(selfWaitId ? { self_wait_id: selfWaitId } : {}),
      generation_no_reply_reason: typeof rawTrace.generation_no_reply_reason === "string" ? rawTrace.generation_no_reply_reason : undefined,
      public_reply_text_binding: normalizePublicReplyTextBinding(rawTrace.public_reply_text_binding),
      generated_token_count: finiteOptional("generated_token_count"),
      ponder_self_reports: ponderSelfReports,
      generation_printable_text_characters: finiteOptional("generation_printable_text_characters")
    },
    inferenceCount,
    ...(!connectedMini ? { plasticityEvents: receiptCount(value.plasticityEvents, "plasticity"),
      consolidationCycles: receiptCount(value.consolidationCycles, "consolidation") } : {})
  };
}

function taskInputSource(value: Record<string, unknown>, inputSha256: string, expected?: ChatInputProvenance): { inputProvenance?: ChatInputProvenance; nativeAudioInput?: import("../shared/nativeAudioChat").NativeAudioMessageInfo } {
  const raw = value.input_provenance ?? value.inputProvenance;
  const inputProvenance = raw === undefined ? undefined : checkedChatInputProvenance(raw);
  if (inputProvenance && inputProvenance.inputSha256 !== inputSha256 || expected &&
    JSON.stringify(inputProvenance) !== JSON.stringify(checkedChatInputProvenance(expected))) throw new Error("Native task presentation lost its reviewed App source binding.");
  const audio = nativeAudioMessageSource(value);
  if (audio.nativeAudioInput && (inputProvenance || audio.nativeAudioInput.inputSha256 !== inputSha256)) throw new Error("Native audio source differs from its committed input.");
  return { ...(inputProvenance ? { inputProvenance } : {}), ...audio };
}

export function validateWorkerChatPresentation(
  value: WorkerChatResult,
  expected: {
    turnId: string;
    input: string;
    inputSha256: string;
    response: string;
    inheritedInputAlias?: InheritedInputAlias;
    inputProvenance?: ChatInputProvenance;
    nativeAudioInput?: NativeAudioInput;
  }
): ValidatedWorkerChatPresentation | undefined {
  const fields = [value.humanMessage, value.message, value.turnReceipt];
  if (fields.every((field) => field === undefined)) return undefined;
  const human = objectRecord(value.humanMessage);
  const assistant = objectRecord(value.message);
  const receipt = objectRecord(value.turnReceipt);
  const trace = objectRecord(value.trace);
  if (
    !human ||
    !assistant ||
    !receipt ||
    !trace ||
    value.turnCommitted !== true ||
    typeof value.idempotentCompletion !== "boolean" ||
    receipt.format !== "omni-completed-chat-turn" ||
    receipt.formatVersion !== 1 ||
    receipt.turnId !== expected.turnId ||
    receipt.inputSha256 !== expected.inputSha256 ||
    human.turn_id !== (expected.inheritedInputAlias?.originalTurnId ?? expected.turnId) ||
    assistant.turn_id !== expected.turnId ||
    trace.turn_id !== expected.turnId
  ) {
    throw new Error("The neural worker returned an invalid committed turn presentation.");
  }
  const inheritedAlias = objectRecord(value.inheritedInputAlias);
  if (expected.inheritedInputAlias && (human.id !== expected.inheritedInputAlias.humanMessageId ||
      (human.attention_epoch ?? human.attentionEpoch ?? 0) !== expected.inheritedInputAlias.attentionEpoch ||
      expected.inheritedInputAlias.inputSha256 !== expected.inputSha256 ||
      !inheritedAlias || Object.keys(inheritedAlias).sort().join(",") !== "attentionEpoch,humanMessageId,inputSha256,originalTurnId" ||
      Object.entries(expected.inheritedInputAlias).some(([key, item]) => inheritedAlias[key] !== item))) {
    throw new Error("Inherited input no longer matches its already-adopted root history row.");
  }
  const generationEnd = generationPresentationEnd(human, assistant, trace, receipt.generationEnd);
  const selfWaitId = committedSelfWaitId(assistant, trace, receipt.selfWaitId);
  const ponderSelfReports = committedPonderSelfReports(assistant.ponder_self_reports ?? assistant.ponderSelfReports);
  const tracePonderSelfReports = committedPonderSelfReports(trace.ponder_self_reports ?? trace.ponderSelfReports);
  if (JSON.stringify(ponderSelfReports) !== JSON.stringify(tracePonderSelfReports))
    throw new Error("The neural worker Ponder self-reports differ between message and trace custody.");
  if (generationEnd && (human.generation_end !== generationEnd &&
      !(human.input_accepted_before_reply === true && trace.input_accepted_before_reply === true && human.generation_end === undefined) ||
      assistant.generation_end !== generationEnd || receipt.generationEnd !== generationEnd)) {
    throw new Error("Neural output is not bound to its durable disposition receipt.");
  }
  if ((value.steered === true) !== (generationEnd === "steered")) {
    throw new Error("The neural worker steering flag is not bound to its saved trace.");
  }
  if ((value.nativeStopped === true) !== (generationEnd === "native-stop")) {
    throw new Error("The neural worker native stop flag is not bound to its saved trace.");
  }
  if ((value.noReply === true) !== (generationEnd === "no-reply")) {
    throw new Error("The neural worker no-reply flag is not bound to its saved trace.");
  }
  const humanId = receiptIdentifier(human.id, "worker human message");
  const brainMessageId = receiptIdentifier(
    assistant.id,
    "worker brain message"
  );
  const traceId = receiptIdentifier(trace.id, "worker trace");
  if (
    receipt.humanMessageId !== humanId ||
    receipt.brainMessageId !== brainMessageId ||
    receipt.traceId !== traceId ||
    human.role !== "human" ||
    assistant.role !== "brain" ||
    human.content !== expected.input ||
    observedChatInputHash(String(human.content), human.native_audio_input ?? human.nativeAudioInput) !== expected.inputSha256 ||
    assistant.content !== expected.response ||
    (generationEnd === "no-reply" ? expected.response !== "" :
      (!expected.response.length || (!generationEnd && !expected.response.trim()))) ||
    trace.input_sha256 !== expected.inputSha256 ||
    typeof receipt.parameterChecksumAfter !== "string" ||
    !/^[a-f0-9]{64}$/.test(receipt.parameterChecksumAfter) ||
    trace.parameter_checksum_after !== receipt.parameterChecksumAfter
  ) {
    throw new Error("The neural worker committed turn presentation is not receipt-bound.");
  }
  const rawAudioSource = human.native_audio_input ?? human.nativeAudioInput;
  const audioSource = rawAudioSource === undefined ? undefined : verifiedNativeAudioReceipt(rawAudioSource);
  if ((audioSource === undefined) !== (expected.nativeAudioInput === undefined) || audioSource &&
      JSON.stringify(audioSource.input) !== JSON.stringify(expected.nativeAudioInput) ||
      JSON.stringify(receipt.nativeAudioInput) !== JSON.stringify(human.native_audio_input ?? human.nativeAudioInput)) {
    throw new Error("The native audio completion lost its original typed input receipt.");
  }
  const humanCreatedAt = receiptTimestamp(
    human.created_at ?? human.createdAt,
    "worker human message"
  );
  const brainCreatedAt = receiptTimestamp(
    assistant.created_at ?? assistant.createdAt,
    "worker brain message"
  );
  const traceCreatedAt = receiptTimestamp(
    trace.created_at ?? trace.createdAt,
    "worker trace"
  );
  const committedAt = receiptTimestamp(receipt.committedAt, "worker receipt");
  const epoch = receiptAttentionEpoch(
    ...(expected.inheritedInputAlias ? [] : [human.attention_epoch ?? human.attentionEpoch]),
    assistant.attention_epoch ?? assistant.attentionEpoch,
    trace.attention_epoch ?? trace.attentionEpoch
  );
  if (
    Date.parse(brainCreatedAt) < Date.parse(humanCreatedAt) ||
    Date.parse(traceCreatedAt) < Date.parse(brainCreatedAt) ||
    Date.parse(committedAt) < Date.parse(traceCreatedAt)
  ) {
    throw new Error("The neural worker committed turn timestamps are inconsistent.");
  }
  const inferenceCount = receiptCount(
    receipt.inferenceCount,
    "worker inference"
  );
  if (inferenceCount < 1) {
    throw new Error("The neural worker committed turn counter is invalid.");
  }
  return {
    humanMessage: {
      id: humanId,
      role: "human",
      content: expected.input,
      createdAt: humanCreatedAt,
      turnId: expected.inheritedInputAlias?.originalTurnId ?? expected.turnId,
      runtime: "adaptive-core",
      status: "complete",
      attentionEpoch: expected.inheritedInputAlias?.attentionEpoch ?? epoch,
      ...taskInputSource(human, expected.inputSha256, expected.inputProvenance),
      ...(generationEnd && human.generation_end !== undefined ? { generationEnd } : {})
    },
    brainMessage: {
      id: brainMessageId,
      role: "brain",
      content: expected.response,
      createdAt: brainCreatedAt,
      turnId: expected.turnId,
      traceId,
      runtime: "adaptive-core",
      status: "complete",
      attentionEpoch: epoch,
      ...(ponderSelfReports.length ? { ponderSelfReports } : {}),
      ...(selfWaitId ? { selfWaitId } : {}),
      ...(generationEnd ? { generationEnd } : {})
    },
    inferenceCount
  };
}

function applyWorkerTracePresentation(
  result: ChatResult,
  trace: NonNullable<WorkerChatResult["trace"]> | undefined
): void {
  result.humanMessage.runtime = "adaptive-core";
  result.brainMessage.runtime = "adaptive-core";
  if (result.brainMessage.selfWaitId) result.selfWait = { waitId: result.brainMessage.selfWaitId };
  result.trace.runtime = "adaptive-core";
  if (!trace) return;
  if (trace.id) {
    result.trace.id = trace.id;
    result.brainMessage.traceId = trace.id;
  }
  if (trace.created_at) result.trace.createdAt = trace.created_at;
  if (typeof trace.attention_epoch === "number") {
    result.trace.attentionEpoch = trace.attention_epoch;
  }
  const ponderSelfReports = committedPonderSelfReports(trace.ponder_self_reports);
  if (ponderSelfReports.length) {
    result.trace.ponderSelfReports = ponderSelfReports;
    result.brainMessage.ponderSelfReports = ponderSelfReports;
  }
  const disposition = result.brainMessage.generationEnd;
  if (disposition || trace.generation_decoder_stop_reason !== undefined || trace.generated_token_count !== undefined) {
    result.trace.generation = {
      ...(disposition ? { disposition } : {}),
      ...(typeof trace.generation_decoder_stop_reason === "string" ? { decoderStopReason: trace.generation_decoder_stop_reason } : {}),
      ...(Number.isSafeInteger(trace.generated_token_count) && Number(trace.generated_token_count) >= 0
        ? { generatedTokenCount: trace.generated_token_count } : {}),
      ...(Number.isSafeInteger(trace.generation_printable_text_characters) && Number(trace.generation_printable_text_characters) >= 0
        ? { printableTextCharacters: trace.generation_printable_text_characters } : {}),
      ...(["no-generated-tokens", "no-decoded-text", "whitespace-only", "no-printable-text"].includes(String(trace.generation_no_reply_reason))
        ? { noReplyReason: trace.generation_no_reply_reason as ChatNoReplyReason } : {})
    };
  }
  if (typeof trace.seed === "number") result.trace.seed = trace.seed;
  if (trace.steps) {
    result.trace.steps = trace.steps
      .filter(
        (step): step is { stage: string; detail: string; value?: string } =>
          typeof step.stage === "string" && typeof step.detail === "string"
      )
      .slice(0, 100);
  }
  const mutations = [
    typeof trace.parameter_delta_norm === "number"
      ? `core-module net delta ${trace.parameter_delta_norm.toExponential(4)} (VSA/edge net delta unmeasured)`
      : undefined,
    typeof trace.stdp_update === "number"
      ? `STDP activity ${trace.stdp_update.toExponential(4)}`
      : undefined,
    typeof trace.train_loss === "number"
      ? `loss ${trace.train_loss.toFixed(6)}`
      : undefined,
    trace.parameter_checksum_before && trace.parameter_checksum_after
      ? `${trace.parameter_checksum_before.slice(0, 12)} → ${
          trace.parameter_checksum_after.slice(0, 12)
        }`
      : undefined
  ].filter((value): value is string => Boolean(value));
  result.trace.parameterDiagnostics = {
    scope: "decoder, memory_bridge, idea_adapter, liquid only",
    ...(typeof trace.parameter_delta_norm === "number" ? { coreDeltaNorm: trace.parameter_delta_norm } : {}),
    substrateDeltaNorm: null, substrateDeltaMeasured: false,
    checksumScope: "module-registered learned tensors; excludes VSA vectors and sparse substrate edges"
  };
  if (mutations.length > 0) {
    result.trace.steps.push({
      stage: "measured-core-and-stdp-activity",
      detail: mutations.join("; ")
    });
  }
  if (typeof trace.ponder_steps === "number") {
    result.trace.branches = Math.max(1, Math.round(trace.ponder_steps));
    result.trace.selectedBranch = result.trace.branches - 1;
  }
  if (trace.note) result.trace.note = trace.note;
}

function mergeCommittedChatPresentation(
  brain: BrainDocument,
  humanMessage: ChatMessage,
  brainMessage: ChatMessage,
  workerTrace: NonNullable<WorkerChatResult["trace"]>
): ChatResult {
  const existingHuman = brain.messages.find(
    (message) => message.id === humanMessage.id
  );
  const existingBrain = brain.messages.find(
    (message) => message.id === brainMessage.id
  );
  const existingTrace = brain.traces.find(
    (trace) => trace.id === workerTrace.id
  );
  const existingCount = [existingHuman, existingBrain, existingTrace].filter(
    Boolean
  ).length;
  let result: ChatResult;
  if (existingCount === 3) {
    if (
      existingHuman?.role !== "human" ||
      existingHuman.content !== humanMessage.content ||
      existingHuman.createdAt !== humanMessage.createdAt ||
      (humanMessage.generationEnd === "no-reply" && existingHuman.generationEnd !== "no-reply") ||
      existingBrain?.role !== "brain" ||
      existingBrain.content !== brainMessage.content ||
      existingBrain.createdAt !== brainMessage.createdAt ||
      JSON.stringify(existingBrain.ponderSelfReports ?? []) !== JSON.stringify(brainMessage.ponderSelfReports ?? []) ||
      existingBrain.selfWaitId !== brainMessage.selfWaitId ||
      (brainMessage.generationEnd === "no-reply" && existingBrain.generationEnd !== "no-reply") ||
      existingBrain.traceId !== workerTrace.id ||
      existingTrace?.input !== humanMessage.content ||
      Date.parse(existingTrace.createdAt) !== Date.parse(workerTrace.created_at ?? "")
    ) {
      throw new Error("Committed chat receipt conflicts with outer state.");
    }
    result = {
      brain,
      humanMessage: existingHuman,
      brainMessage: existingBrain,
      trace: existingTrace
    };
  } else if (existingCount === 1 && existingTrace && brain.messages.length > 0) {
    // Stable desktop builds before exact message-id adoption already stored
    // the worker trace id. Upgrade that one proven adjacent pair in place;
    // appending it would display the same committed turn twice.
    const candidates = brain.messages
      .map((message, index) => ({ message, index }))
      .filter(({ message }) => message.traceId === existingTrace.id);
    const candidate = candidates.length === 1 ? candidates[0] : undefined;
    const prior = candidate ? brain.messages[candidate.index - 1] : undefined;
    if (
      !candidate ||
      !prior ||
      prior.role !== "human" ||
      prior.content !== humanMessage.content ||
      candidate.message.role !== "brain" ||
      candidate.message.content !== brainMessage.content ||
      existingTrace.input !== humanMessage.content
    ) {
      throw new Error("Committed chat receipt conflicts with outer state.");
    }
    brain.messages.splice(
      candidate.index - 1,
      2,
      humanMessage,
      brainMessage
    );
    result = {
      brain,
      humanMessage,
      brainMessage,
      trace: existingTrace
    };
  } else if (
    existingCount === 0 ||
    existingCount === 1 && existingHuman && !existingBrain && !existingTrace ||
    (existingCount === 1 && existingTrace && brain.messages.length === 0)
  ) {
    if (existingHuman) {
      if (existingHuman.role !== "human" || existingHuman.content !== humanMessage.content ||
          existingHuman.createdAt !== humanMessage.createdAt || existingHuman.turnId !== humanMessage.turnId) {
        throw new Error("Completed reply conflicts with its already received human input.");
      }
      brain.messages = brain.messages.filter(message => message.id !== existingHuman.id);
    }
    result = recordNeuralChat(
      brain,
      humanMessage.content,
      brainMessage.content,
      brainMessage.generationEnd
    );
    result.brain.messages.splice(-2, 2, humanMessage, brainMessage);
    result.humanMessage = humanMessage;
    result.brainMessage = brainMessage;
  } else {
    throw new Error("Committed chat receipt conflicts with outer state.");
  }
  applyWorkerTracePresentation(result, workerTrace);
  return result;
}

interface ChatReconciliationRequest {
  turnId: string;
  input: string;
  inputSha256: string;
  minimumInferenceCount: number;
  inheritedExecutionId?: string;
}

async function committedEngineMetadata(
  brainDirectory: string
): Promise<Record<string, unknown> | undefined> {
  const metadataPath = join(brainDirectory, "engine", "brain.json");
  try {
    const info = await lstat(metadataPath);
    if (!info.isFile() || info.isSymbolicLink()) {
      throw new Error("Committed chat engine metadata is not an owned regular file.");
    }
    if (!hasTextMemoryHeadroom(info.size * 12)) throw new Error("Committed chat metadata awaits physical receipt-reading RAM.");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw error;
  }
  return objectRecord(JSON.parse(await readFile(metadataPath, "utf8")));
}

function committedLedgerPayload(
  brainDirectory: string,
  brainId: string,
  kind: "message" | "trace",
  identifier: string
): Record<string, unknown> | undefined {
  const path = join(brainDirectory, "engine", "conversation.sqlite3");
  if (!existsSync(path)) return undefined;
  let database: DatabaseSync;
  try {
    database = new DatabaseSync(sqliteFilename(path), { readOnly: true });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw error;
  }
  try {
    const identity = database.prepare(
      "SELECT value FROM meta WHERE key='brain_id'"
    ).get() as { value?: unknown } | undefined;
    if (identity?.value !== brainId) {
      throw new Error("Committed chat ledger belongs to another brain.");
    }
    const allocation = database.prepare("SELECT length(CAST(payload_json AS BLOB)) AS bytes FROM entries WHERE entry_key=? AND kind=?")
      .get(`${kind}:${identifier}`, kind) as { bytes?: unknown } | undefined;
    if (!allocation) return undefined;
    if (!Number.isSafeInteger(allocation.bytes) || Number(allocation.bytes) < 1 || !hasTextMemoryHeadroom(Number(allocation.bytes) * 12)) {
      throw new Error("Committed human/trace receipt awaits physical ledger-reading RAM.");
    }
    const row = database.prepare(
      "SELECT payload_json,payload_sha256 FROM entries WHERE entry_key=? AND kind=?"
    ).get(`${kind}:${identifier}`, kind) as {
      payload_json?: unknown;
      payload_sha256?: unknown;
    } | undefined;
    if (!row) return undefined;
    const payloadJson = String(row.payload_json ?? "");
    if (sha256(payloadJson) !== row.payload_sha256) {
      throw new Error("Committed chat ledger payload checksum failed.");
    }
    return objectRecord(JSON.parse(payloadJson));
  } finally {
    database.close();
  }
}

function metadataPayloadById(
  metadata: Record<string, unknown>,
  field: "messages" | "traces",
  identifier: string
): Record<string, unknown> | undefined {
  const values = metadata[field];
  if (!Array.isArray(values)) return undefined;
  return values
    .map(objectRecord)
    .find((value) => value?.id === identifier);
}

/** Conservative fallback after a bounded receipt tail or identity-safe copy.
 * This is operational input ownership, never model-facing history retrieval. */
function committedTurnHuman(brainDirectory: string, brainId: string, turnId: string): Record<string, unknown> | undefined {
  const path = join(brainDirectory, "engine", "conversation.sqlite3");
  if (!existsSync(path)) throw new Error("Native turn history is unavailable; absence is unverifiable.");
  const database = new DatabaseSync(sqliteFilename(path), { readOnly: true });
  let identifier: string | undefined;
  try {
    database.exec("PRAGMA query_only=ON; PRAGMA cache_size=-256");
    if (database.prepare("SELECT value FROM meta WHERE key='brain_id'").get()?.value !== brainId) {
      throw new Error("Native turn history belongs to another instance.");
    }
    const rows = database.prepare("SELECT entry_key FROM entries WHERE kind='message' AND json_extract(payload_json,'$.role')='human' AND COALESCE(json_extract(payload_json,'$.turn_id'),json_extract(payload_json,'$.turnId'))=? LIMIT 2")
      .all(turnId);
    if (rows.length > 1) throw new Error("Native turn history has conflicting human inputs.");
    if (rows[0]) {
      const key = rows[0].entry_key;
      if (typeof key !== "string" || !key.startsWith("message:")) throw new Error("Native turn history key is invalid.");
      identifier = key.slice("message:".length);
    }
  } finally { database.close(); }
  return identifier ? committedLedgerPayload(brainDirectory, brainId, "message", identifier) : undefined;
}

function persistedChatReceipt(
  brainDirectory: string,
  brainId: string,
  metadata: Record<string, unknown>,
  request: ChatReconciliationRequest
): WorkerChatReceiptResult | undefined {
  const receipts = metadata.completed_chat_turns;
  const receipt = Array.isArray(receipts)
    ? receipts
      .map(objectRecord)
      .find((value) =>
        value?.turnId === request.turnId &&
        value.inputSha256 === request.inputSha256
      )
    : undefined;
  if (!receipt) return undefined;
  const humanId = receiptIdentifier(receipt.humanMessageId, "human message");
  const brainMessageId = receiptIdentifier(
    receipt.brainMessageId,
    "brain message"
  );
  const traceId = receiptIdentifier(receipt.traceId, "trace");
  const human = committedLedgerPayload(
    brainDirectory, brainId, "message", humanId
  ) ?? metadataPayloadById(metadata, "messages", humanId);
  const assistant = committedLedgerPayload(
    brainDirectory, brainId, "message", brainMessageId
  ) ?? metadataPayloadById(metadata, "messages", brainMessageId);
  const trace = committedLedgerPayload(
    brainDirectory, brainId, "trace", traceId
  ) ?? metadataPayloadById(metadata, "traces", traceId);
  if (!human || !assistant || !trace) {
    throw new Error("Committed chat receipt references unavailable ledger state.");
  }
  const counters = objectRecord(metadata.counters) ?? {};
  const substrate = objectRecord(metadata.substrate);
  const substratePersistence = objectRecord(substrate?.persistence);
  const mutableState = objectRecord(metadata.mutable_state);
  const externalMessage = (
    value: Record<string, unknown>,
    traceValue?: string
  ): Record<string, unknown> => ({
    id: value.id,
    role: value.role,
    content: value.content,
    ...((value.turn_id ?? value.turnId) === undefined ? {} : { turnId: value.turn_id ?? value.turnId }),
    createdAt: value.created_at ?? value.createdAt,
    ...(traceValue ? { traceId: traceValue } : {}),
    ...((value.attention_epoch ?? value.attentionEpoch) !== undefined
      ? { attentionEpoch: value.attention_epoch ?? value.attentionEpoch }
      : {}),
    ...(value.generation_end !== undefined ? { generation_end: value.generation_end } : {}),
    ...(value.self_wait_id !== undefined ? { self_wait_id: value.self_wait_id } : {}),
    ...(value.input_accepted_before_reply === true ? { input_accepted_before_reply: true } : {}),
    ...((value.ponder_self_reports ?? value.ponderSelfReports) === undefined ? {} :
      { ponder_self_reports: value.ponder_self_reports ?? value.ponderSelfReports }),
    ...((value.input_provenance ?? value.inputProvenance) === undefined ? {} : { input_provenance: value.input_provenance ?? value.inputProvenance }),
    ...((value.native_audio_input ?? value.nativeAudioInput) === undefined ? {} : { native_audio_input: value.native_audio_input ?? value.nativeAudioInput })
  });
  return {
    format: "omni-chat-turn-receipt-query",
    formatVersion: 1,
    brainId,
    turnId: request.turnId,
    committed: true,
    turnCommitted: true,
    legacyMatched: false,
    inputSha256: request.inputSha256,
    humanMessage: externalMessage(human),
    brainMessage: externalMessage(assistant, traceId),
    trace,
    inferenceCount: Number(receipt.inferenceCount),
    plasticityEvents: Number(counters.plasticity_events),
    consolidationCycles: Number(counters.consolidation_cycles),
    parameterChecksumAfter: String(receipt.parameterChecksumAfter ?? ""),
    engineUpdatedAt: String(metadata.updated_at ?? ""),
    substrateGeneration: String(substratePersistence?.activeGeneration ?? ""),
    mutableStateGeneration: String(mutableState?.activeGeneration ?? ""),
    idempotentCompletion: true,
    ...(receipt.generationEnd !== undefined ? { generationEnd: receipt.generationEnd as ChatGenerationEnd } : {}),
    ...(receipt.selfWaitId !== undefined ? { selfWaitId: receipt.selfWaitId as string } : {}),
    noReply: receipt.generationEnd === "no-reply"
  };
}

async function latestChatReconciliationRequest(
  brain: BrainDocument,
  brainDirectory: string
): Promise<ChatReconciliationRequest | undefined> {
  const metadata = await committedEngineMetadata(brainDirectory);
  if (!metadata) return undefined;
  const messages = metadata?.messages;
  const traces = metadata?.traces;
  const counters = objectRecord(metadata?.counters);
  const inferenceCount = counters?.inference_count;
  if (
    metadata?.brain_id !== brain.id ||
    !Number.isSafeInteger(inferenceCount) ||
    Number(inferenceCount) !== brain.counters.inferenceCount + 1
  ) {
    return undefined;
  }
  const currentReceipt = Array.isArray(metadata.completed_chat_turns)
    ? metadata.completed_chat_turns.map(objectRecord).find((value) =>
      value?.inferenceCount === inferenceCount
    )
    : undefined;
  if (currentReceipt) {
    const turnId = receiptIdentifier(currentReceipt.turnId, "turn");
    const inputSha256 = String(currentReceipt.inputSha256 ?? "");
    const humanId = receiptIdentifier(
      currentReceipt.humanMessageId,
      "human message"
    );
    const human = committedLedgerPayload(
      brainDirectory, brain.id, "message", humanId
    ) ?? metadataPayloadById(metadata, "messages", humanId);
    if (
      !human ||
      typeof human.content !== "string" ||
      observedChatInputHash(human.content, human.native_audio_input ?? human.nativeAudioInput) !== inputSha256
    ) return undefined;
    return {
      turnId,
      input: human.content,
      inputSha256,
      minimumInferenceCount: brain.counters.inferenceCount
    };
  }
  if (
    !Array.isArray(messages) ||
    !Array.isArray(traces) ||
    messages.length < 2 ||
    traces.length < 1
  ) return undefined;
  const human = objectRecord(messages.at(-2));
  const assistant = objectRecord(messages.at(-1));
  const trace = objectRecord(traces.at(-1));
  if (
    !human ||
    !assistant ||
    !trace ||
    human.role !== "human" ||
    assistant.role !== "brain" ||
    typeof human.content !== "string" ||
    !human.content.trim() ||
    human.content.includes("\0")
  ) {
    return undefined;
  }
  const humanId = receiptIdentifier(human.id, "candidate human message");
  const brainMessageId = receiptIdentifier(
    assistant.id,
    "candidate brain message"
  );
  const traceId = receiptIdentifier(trace.id, "candidate trace");
  if (
    brain.messages.some((message) =>
      message.id === humanId || message.id === brainMessageId
    ) ||
    brain.traces.some((value) => value.id === traceId)
  ) {
    return undefined;
  }
  const inputSha256 = observedChatInputHash(human.content, human.native_audio_input ?? human.nativeAudioInput);
  if (trace.input_sha256 !== inputSha256) return undefined;
  const recordedTurnId = trace.turn_id;
  const turnId =
    typeof recordedTurnId === "string" &&
    /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(recordedTurnId)
      ? recordedTurnId
      : `reconcile-${sha256(traceId)}`;
  return {
    turnId,
    input: human.content,
    inputSha256,
    minimumInferenceCount: brain.counters.inferenceCount
  };
}

function displayToolLabel(toolId: string): string {
  return toolId
    .split(/[.-]/)
    .map((part) => `${part.slice(0, 1).toUpperCase()}${part.slice(1)}`)
    .join(" ");
}

function normalizedAddress(address: string): string {
  return address
    .replace(/^\[|\]$/g, "")
    .split("%", 1)[0]!
    .toLocaleLowerCase();
}

function loopbackAddress(address: string): boolean {
  const normalized = normalizedAddress(address);
  if (normalized === "::1" || normalized === "0:0:0:0:0:0:0:1") return true;
  if (isIP(normalized) !== 4) return false;
  return Number(normalized.split(".")[0]) === 127;
}

function privateAddress(address: string): boolean {
  const normalized = normalizedAddress(address);
  if (loopbackAddress(normalized)) return true;
  if (
    normalized === "::" ||
    normalized.startsWith("::ffff:") ||
    normalized.startsWith("fc") ||
    normalized.startsWith("fd") ||
    normalized.startsWith("ff") ||
    /^fe[89ab]/.test(normalized) ||
    normalized.startsWith("2001:db8:")
  ) {
    return true;
  }
  if (isIP(normalized) === 4) {
    const parts = normalized.split(".").map(Number);
    const first = parts[0] ?? 0;
    const second = parts[1] ?? 0;
    return (
      first === 0 ||
      first === 10 ||
      first === 127 ||
      (first === 100 && second >= 64 && second <= 127) ||
      (first === 169 && second === 254) ||
      (first === 172 && second >= 16 && second <= 31) ||
      (first === 192 && second === 168) ||
      (first === 192 && second === 0) ||
      (first === 198 && (second === 18 || second === 19)) ||
      (first === 198 && second === 51) ||
      (first === 203 && second === 0) ||
      first >= 224
    );
  }
  return false;
}

export type SafeRemoteUrlClass = "loopback" | "remote";

export interface SafeRemoteUrlOptions {
  /** Explicitly scoped to user-selected local web learning, never tools/catalog. */
  allowLoopback?: boolean;
  resolveHostname?: (hostname: string) => Promise<readonly string[]>;
}

const resolveRemoteHostname = async (hostname: string): Promise<string[]> =>
  (await lookup(hostname, { all: true, verbatim: true })).map(
    (entry) => entry.address
  );

export async function assertSafeRemoteUrl(
  url: URL,
  options: SafeRemoteUrlOptions = {}
): Promise<SafeRemoteUrlClass> {
  if (url.username || url.password) throw new Error("URLs containing credentials are not allowed.");
  if (!["http:", "https:"].includes(url.protocol)) {
    throw new Error("Remote URLs require HTTPS; local web learning allows loopback HTTP only.");
  }
  const hostname = normalizedAddress(url.hostname).replace(/\.+$/, "");
  const literal = isIP(hostname) !== 0;
  const localhostName = hostname === "localhost";
  const literalLoopback = literal && loopbackAddress(hostname);
  const resolver = options.resolveHostname ?? resolveRemoteHostname;

  if (literalLoopback || localhostName) {
    if (!options.allowLoopback) {
      throw new Error("Private or loopback network URLs are not allowed.");
    }
    if (localhostName) {
      const addresses = await resolver(hostname);
      if (
        addresses.length === 0 ||
        addresses.some((address) => !loopbackAddress(address))
      ) {
        throw new Error(
          "localhost must resolve exclusively to 127/8 or ::1 for local web learning."
        );
      }
    }
    return "loopback";
  }
  if (url.protocol !== "https:") {
    throw new Error("Remote URLs require HTTPS; only verified loopback sources may use HTTP.");
  }
  const addresses = literal ? [hostname] : await resolver(hostname);
  if (addresses.length === 0 || addresses.some((address) => privateAddress(address))) {
    throw new Error("Remote URL resolves to a private or reserved network address.");
  }
  return "remote";
}

export async function safeFetch(
  initialUrl: URL,
  init: RequestInit,
  maximumRedirects = 5,
  hooks: {
    beforeRequest?: (url: URL) => Promise<void | (() => void)>;
    afterResponse?: (url: URL, response: Response) => Promise<void> | void;
    allowLoopback?: boolean;
  } = {}
): Promise<Response> {
  let current = initialUrl;
  let initialClass: SafeRemoteUrlClass | undefined;
  for (let redirect = 0; redirect <= maximumRedirects; redirect += 1) {
    init.signal?.throwIfAborted();
    const currentClass = await assertSafeRemoteUrl(current, {
      allowLoopback: hooks.allowLoopback
    });
    initialClass ??= currentClass;
    if (initialClass === "remote" && currentClass === "loopback") {
      throw new Error("A remote URL redirect cannot target a loopback address.");
    }
    const releaseRequest = await hooks.beforeRequest?.(current);
    let response: Response;
    try {
      init.signal?.throwIfAborted();
      response = await fetch(current, { ...init, redirect: "manual" });
      await hooks.afterResponse?.(current, response);
    } finally {
      releaseRequest?.();
    }
    if (![301, 302, 303, 307, 308].includes(response.status)) return response;
    const location = response.headers.get("location");
    if (!location) throw new Error("Remote server returned a redirect without a location.");
    if (redirect === maximumRedirects) throw new Error("Remote URL redirected too many times.");
    await response.body?.cancel("following validated redirect").catch(() => undefined);
    current = new URL(location, current);
  }
  throw new Error("Remote URL redirected too many times.");
}

export async function readResponseBounded(
  response: Response,
  maximumBytes: number
): Promise<Buffer> {
  const declared = Number(response.headers.get("content-length") ?? 0);
  if (Number.isFinite(declared) && declared > maximumBytes) {
    await response.body?.cancel("declared response size exceeds limit").catch(() => undefined);
    throw new Error("Remote content exceeds the allowed size.");
  }
  if (!response.body) return Buffer.alloc(0);
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value) continue;
      total += value.byteLength;
      if (total > maximumBytes) {
        await reader.cancel("response size limit exceeded");
        throw new Error("Remote content exceeds the allowed size.");
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  return Buffer.concat(chunks.map((chunk) => Buffer.from(chunk)), total);
}

class CrawlResourcePause extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CrawlResourcePause";
  }
}

function crawlResourcePauseFromEngineError(
  error: unknown
): CrawlResourcePause | undefined {
  if (!(error instanceof EngineRequestError) || error.code !== -32020) {
    return undefined;
  }
  const data = objectRecord(error.data);
  const resourcePause = objectRecord(data?.resourcePause);
  if (data?.recoverable !== true && resourcePause?.recoverable !== true) {
    return undefined;
  }
  const detail = [
    error.message,
    resourcePause?.reason,
    resourcePause?.detail,
    resourcePause?.userAction
  ]
    .filter((value): value is string => typeof value === "string")
    .map((value) => value.replace(/\0/g, "").replace(/\s+/g, " ").trim())
    .filter((value, index, all) => Boolean(value) && all.indexOf(value) === index)
    .join(" ")
    .slice(0, 2_000);
  return new CrawlResourcePause(
    detail || "Neural learning paused at a recoverable resource boundary."
  );
}

class CrawlPolicyError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CrawlPolicyError";
  }
}

function configuredMilliseconds(
  name: string,
  fallback: number,
  minimum: number,
  maximum: number
): number {
  const raw = Number(process.env[name]);
  if (!Number.isFinite(raw)) return fallback;
  return Math.max(minimum, Math.min(maximum, Math.round(raw)));
}

function abortableDelay(milliseconds: number, signal?: AbortSignal): Promise<void> {
  if (milliseconds <= 0) return Promise.resolve();
  signal?.throwIfAborted();
  return new Promise((resolveDelay, rejectDelay) => {
    const timer = setTimeout(finish, milliseconds);
    const abort = (): void => {
      clearTimeout(timer);
      signal?.removeEventListener("abort", abort);
      rejectDelay(signal?.reason ?? new Error("The crawl request was cancelled."));
    };
    function finish(): void {
      signal?.removeEventListener("abort", abort);
      resolveDelay();
    }
    signal?.addEventListener("abort", abort, { once: true });
  });
}

interface DomainPacingState {
  nextRequestAt: number;
  backoffUntil: number;
  failures: number;
  tail: Promise<void>;
}

class DomainRequestScheduler {
  private readonly states = new Map<string, DomainPacingState>();
  private readonly minimumDelay = configuredMilliseconds(
    "OMNI_CRAWL_MIN_DELAY_MS",
    250,
    1,
    60_000
  );
  private readonly baseBackoff = configuredMilliseconds(
    "OMNI_CRAWL_BACKOFF_BASE_MS",
    1_000,
    10,
    60_000
  );

  private state(origin: string): DomainPacingState {
    const existing = this.states.get(origin);
    if (existing) return existing;
    const created: DomainPacingState = {
      nextRequestAt: 0,
      backoffUntil: 0,
      failures: 0,
      tail: Promise.resolve()
    };
    this.states.set(origin, created);
    return created;
  }

  async acquire(url: URL, signal?: AbortSignal): Promise<() => void> {
    const state = this.state(url.origin);
    const predecessor = state.tail;
    let release = (): void => undefined;
    state.tail = new Promise<void>((resolveTail) => {
      release = resolveTail;
    });
    await predecessor;
    try {
      const waitUntil = Math.max(state.nextRequestAt, state.backoffUntil);
      await abortableDelay(Math.max(0, waitUntil - performance.now()), signal);
      state.nextRequestAt = performance.now() + this.minimumDelay;
    } catch (error) {
      release();
      throw error;
    }
    let released = false;
    return () => {
      if (released) return;
      released = true;
      // Anchor the next reservation to the observed end of this request as
      // well as its scheduled start. If the Electron event loop was busy
      // between `fetch()` and network dispatch, two requests must not arrive
      // together merely because the original reservation time is now old.
      state.nextRequestAt = Math.max(
        state.nextRequestAt,
        performance.now() + this.minimumDelay
      );
      release();
    };
  }

  observe(url: URL, response: Response): void {
    const state = this.state(url.origin);
    if (response.status === 429 || response.status === 503) {
      state.failures += 1;
      const retryAfter = response.headers.get("retry-after")?.trim();
      let delay = 0;
      if (retryAfter && /^\d+$/.test(retryAfter)) {
        delay = Number(retryAfter) * 1_000;
      } else if (retryAfter) {
        const parsed = Date.parse(retryAfter);
        if (Number.isFinite(parsed)) delay = Math.max(0, parsed - Date.now());
      }
      if (delay <= 0) {
        delay = this.baseBackoff * 2 ** Math.min(6, state.failures - 1);
      }
      state.backoffUntil =
        performance.now() + Math.min(60_000, Math.max(this.minimumDelay, delay));
      return;
    }
    if (response.status < 500) {
      state.failures = 0;
      state.backoffUntil = 0;
    }
  }
}

function memoryReserveBytes(): number {
  const heapLimit = getHeapStatistics().heap_size_limit;
  return Math.max(
    CRAWL_MEMORY_RESERVE_MINIMUM,
    Math.min(256 * 1024 * 1024, Math.floor(heapLimit * 0.1))
  );
}

function hasTextMemoryHeadroom(additionalBytes: number): boolean {
  const heapLimit = getHeapStatistics().heap_size_limit;
  return (
    heapLimit -
      process.memoryUsage().heapUsed -
      Math.max(0, additionalBytes) * 2 >=
    memoryReserveBytes()
  );
}

async function assertDiskReserve(directory: string, incomingBytes = 0): Promise<void> {
  const filesystem = await statfs(directory);
  const available = Number(filesystem.bavail) * Number(filesystem.bsize);
  const total = Number(filesystem.blocks) * Number(filesystem.bsize);
  const reserve = Math.max(
    CRAWL_DISK_RESERVE_MINIMUM,
    Math.min(4 * 1024 * 1024 * 1024, Math.floor(total * 0.02))
  );
  if (!Number.isFinite(available) || available - incomingBytes < reserve) {
    throw new CrawlResourcePause(
      "Web crawling paused before exhausting the configured disk reserve."
    );
  }
}

async function streamResponseToFile(
  response: Response,
  path: string,
  directory: string,
  onProgress?: () => void
): Promise<number> {
  const declared = Number(response.headers.get("content-length") ?? 0);
  if (Number.isFinite(declared) && declared > 0) {
    try {
      await assertDiskReserve(directory, declared);
    } catch (error) {
      await response.body?.cancel("crawl response exceeds disk reserve").catch(
        () => undefined
      );
      throw error;
    }
  }
  if (!response.body) {
    const empty = await open(path, "wx", 0o600);
    await empty.close();
    return 0;
  }
  const reader = response.body.getReader();
  const output = await open(path, "wx", 0o600);
  let total = 0;
  let checkedAt = 0;
  let failed = false;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      onProgress?.();
      if (total - checkedAt >= CRAWL_DISK_CHECK_INTERVAL) {
        await assertDiskReserve(directory, value.byteLength);
        checkedAt = total;
      }
      let offset = 0;
      while (offset < value.byteLength) {
        const written = await output.write(
          value,
          offset,
          value.byteLength - offset,
          total + offset
        );
        offset += written.bytesWritten;
      }
      total += value.byteLength;
    }
    await output.sync();
    return total;
  } catch (error) {
    failed = true;
    await reader.cancel("crawl response could not be persisted").catch(() => undefined);
    throw error;
  } finally {
    reader.releaseLock();
    await output.close();
    if (failed) await rm(path, { force: true });
  }
}

async function readSpoolText(path: string, expectedBytes: number): Promise<string> {
  if (!hasTextMemoryHeadroom(expectedBytes)) {
    throw new CrawlResourcePause(
      "Web crawling paused before exhausting the configured memory reserve."
    );
  }
  const decoder = new TextDecoder("utf-8", { fatal: false });
  let text = "";
  let consumed = 0;
  for await (const chunk of createReadStream(path, { highWaterMark: 256 * 1024 })) {
    const bytes = chunk as Buffer;
    consumed += bytes.byteLength;
    if (!hasTextMemoryHeadroom(consumed)) {
      throw new CrawlResourcePause(
        "Web crawling paused before exhausting the configured memory reserve."
      );
    }
    text += decoder.decode(bytes, { stream: true });
  }
  text += decoder.decode();
  return text;
}

function htmlToText(value: string): string {
  return value
    .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, " ")
    .replace(/<style\b[^>]*>[\s\S]*?<\/style>/gi, " ")
    .replace(/<noscript\b[^>]*>[\s\S]*?<\/noscript>/gi, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;/gi, " ")
    .replace(/&amp;/gi, "&")
    .replace(/&lt;/gi, "<")
    .replace(/&gt;/gi, ">")
    .replace(/&quot;/gi, '"')
    .replace(/&#39;/gi, "'")
    .replace(/\s+/g, " ")
    .trim();
}

function linksFromHtml(value: string, base: URL): URL[] {
  const links: URL[] = [];
  const seen = new Set<string>();
  const pattern =
    /<(?:a|img|audio|video|source)\b[^>]*\b(?:href|src|poster)\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>]+))/gi;
  let match: RegExpExecArray | null;
  while ((match = pattern.exec(value))) {
    const raw = match[1] ?? match[2] ?? match[3];
    if (!raw || raw.startsWith("#")) continue;
    try {
      const url = new URL(raw, base);
      url.hash = "";
      if (
        (url.protocol === "https:" || url.protocol === "http:") &&
        !seen.has(url.toString())
      ) {
        seen.add(url.toString());
        links.push(url);
      }
    } catch {
      // Ignore malformed links from untrusted pages.
    }
  }
  return links;
}

function crawledMediaKind(
  contentType: string,
  url: URL
): "image" | "audio" | "video" | undefined {
  const mime = contentType.split(";", 1)[0]?.trim().toLocaleLowerCase() ?? "";
  if (mime.startsWith("image/") && mime !== "image/svg+xml") return "image";
  if (mime.startsWith("audio/")) return "audio";
  if (mime.startsWith("video/")) return "video";
  const extension = extname(url.pathname).toLocaleLowerCase();
  if (
    [
      ".png",
      ".jpg",
      ".jpeg",
      ".webp",
      ".gif",
      ".bmp",
      ".tif",
      ".tiff",
      ".avif",
      ".heic",
      ".heif",
      ".jp2",
      ".j2k",
      ".jpf",
      ".jpx",
      ".jxl",
      ".raw",
      ".dng"
    ].includes(extension)
  ) {
    return "image";
  }
  if (
    [
      ".wav",
      ".mp3",
      ".flac",
      ".m4a",
      ".aac",
      ".ogg",
      ".oga",
      ".opus",
      ".aiff",
      ".aif",
      ".wma",
      ".caf",
      ".alac",
      ".amr",
      ".au",
      ".snd",
      ".mka"
    ].includes(extension)
  ) {
    return "audio";
  }
  if (
    [
      ".mp4",
      ".webm",
      ".mov",
      ".mkv",
      ".avi",
      ".m4v",
      ".mpeg",
      ".mpg",
      ".wmv",
      ".flv",
      ".3gp",
      ".3g2",
      ".ogv",
      ".mts",
      ".m2ts",
      ".vob"
    ].includes(extension)
  ) {
    return "video";
  }
  return undefined;
}

function crawledMediaExtension(
  kind: "image" | "audio" | "video",
  contentType: string,
  url: URL
): string {
  const extension = extname(url.pathname).toLocaleLowerCase();
  if (/^\.[a-z0-9]{1,8}$/.test(extension)) return extension;
  const mime = contentType.split(";", 1)[0]?.trim().toLocaleLowerCase() ?? "";
  const byMime: Record<string, string> = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/avif": ".avif",
    "image/jp2": ".jp2",
    "image/jxl": ".jxl",
    "image/x-adobe-dng": ".dng",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/flac": ".flac",
    "audio/ogg": ".ogg",
    "audio/x-caf": ".caf",
    "audio/amr": ".amr",
    "audio/basic": ".au",
    "audio/x-matroska": ".mka",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "video/3gpp": ".3gp",
    "video/ogg": ".ogv",
    "video/mp2t": ".m2ts",
    "video/x-matroska": ".mkv"
  };
  return byMime[mime] ?? (kind === "image" ? ".img" : kind === "audio" ? ".audio" : ".video");
}

function isCrawledText(contentType: string, url: URL): boolean {
  const mime = contentType.split(";", 1)[0]?.trim().toLocaleLowerCase() ?? "";
  if (
    !mime ||
    mime.startsWith("text/") ||
    mime === "application/json" ||
    mime.endsWith("+json") ||
    mime === "application/xml" ||
    mime.endsWith("+xml")
  ) {
    return true;
  }
  return [".html", ".htm", ".txt", ".md", ".json", ".jsonl"].includes(
    extname(url.pathname).toLocaleLowerCase()
  );
}

function robotsDisallows(value: string): string[] {
  const disallowed: string[] = [];
  let applies = false;
  for (const rawLine of value.split(/\r?\n/)) {
    const line = rawLine.replace(/#.*$/, "").trim();
    const separator = line.indexOf(":");
    if (separator < 0) continue;
    const key = line.slice(0, separator).trim().toLocaleLowerCase();
    const entry = line.slice(separator + 1).trim();
    if (key === "user-agent") applies = entry === "*";
    else if (key === "disallow" && applies && entry) disallowed.push(entry);
  }
  return disallowed;
}

type ChatParameterLearningRuntime = Pick<
  WorkspaceLearningStatus["backgroundParameters"],
  "state" | "updatedAt"
> & Partial<Pick<
  WorkspaceLearningStatus["backgroundParameters"],
  | "startedAt"
  | "completedAt"
  | "lastJobId"
  | "parameterChanged"
  | "corticalParametersUpdated"
  | "error"
  | "lastError"
  | "pauseReason"
>>;

interface LiveChatTurnOwner {
  brainId: string; turnId: string; inputSha256: string; chatDispatched: boolean;
  ultraNative?: boolean; outputEnded: boolean; steerSuccessor?: string;
  contextMeasurement?: NativeContextMeasurement; inheritedExecutionId?: string; inputSignal?: AbortSignal;
  detached?: InstanceContinuationDetachedError; detach(error: InstanceContinuationDetachedError): void;
  acknowledgeComposerPause?: () => void;
  selectedActionFrontiers?: Set<BestWorkDeferredEffect>;
  checkpointAgentOutputs?: Set<AgentParentOutputScope>;
  settled: Promise<void>; settleOutput?(): void;
}
interface ConnectedMiniBestWorkAgentProof {
  readonly actionId: string;
  readonly protocol: "spawn" | "start";
  readonly rootSha256: string;
  readonly architectureSha256: string;
  readonly frontier: InstanceResumeFrontier;
  readonly operands: string;
  readonly dispatchable: boolean;
  readonly workerPid: number;
  readonly originalEpoch: number;
  requireFiles(): void;
}
type PausedChatWorkerResult = { suspended: true; resume: InstanceResumeFrontier; bestWorkEffectActionId?: string;
  connectedMiniAgent?: ConnectedMiniBestWorkAgentProof;
  connectedMiniNeuralVisual?: { flight: MiniConnectedVisualPauseFlight; rootSha256: string; worker: ConnectedMiniLiveVisualOwner } };

function selectedMiniAgentOperands(value: unknown): { action: NonNullable<ReturnType<typeof normalizeStructuredAction>>;
    protocol: "spawn" | "start"; operands: string } {
  const action = normalizeStructuredAction(value, "brain");
  if (!action || !isBestWorkDeferredAgent(action))
    throw new Error("Connected Mini needs its exact selected native agent action.");
  const { backend: _backend, ...args } = bestWorkDeferredAgentArguments(action);
  const allowed = action.action === "spawn" ? ["objective", "requestId", "forkFromAgentId"] : ["objective", "workers", "bestWorkEnabled"];
  if (Object.keys(args).some(key => !allowed.includes(key)) || typeof args.objective !== "string" ||
      !args.objective.trim() || args.objective.includes("\0") || /[\ud800-\udfff]/u.test(args.objective) ||
      args.requestId !== undefined && (typeof args.requestId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(args.requestId)) ||
      Object.hasOwn(args, "forkFromAgentId") && (typeof args.forkFromAgentId !== "string" ||
        !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(args.forkFromAgentId) || args.forkFromAgentId.startsWith("sidechat-")) ||
      args.workers !== undefined && (typeof args.workers !== "number" || !Number.isSafeInteger(args.workers) || args.workers < 1) ||
      args.bestWorkEnabled !== undefined && typeof args.bestWorkEnabled !== "boolean")
    throw new Error("Connected Mini selected agent action must use its original parent and exact operands.");
  return { action, protocol: action.action, operands: wholeBrainCatalogCanonical(args) };
}

function sameMiniSpawnFrontier(actual: InstanceResumeFrontier | undefined, expected: InstanceResumeFrontier): boolean {
  return actual?.checkpointId === expected.checkpointId && actual.turnId === expected.turnId && actual.inputSha256 === expected.inputSha256 &&
    actual.phase === expected.phase && actual.exactSupportedResume === true && actual.lastStreamSequence === expected.lastStreamSequence &&
    actual.sampledTokens === expected.sampledTokens && actual.publishedTokens === expected.publishedTokens;
}

function sameOrdinaryMiniResume(status: NativeInstanceStatus, frontier: InstanceResumeFrontier, input: string): boolean {
  const accepted = objectRecord(status.presentation?.inputReceipt);
  return status.learnedRuntimeResident && status.resumeCompatibility?.compatible === true && !status.inheritedExecutions?.rootMutationHeld &&
    sameMiniSpawnFrontier(status.resume, frontier) && accepted?.committed === true && accepted.turnId === frontier.turnId &&
    accepted.inputSha256 === frontier.inputSha256 && accepted.inputProvenance == null && accepted.nativeAudioInput == null &&
    status.presentation?.input === input && Array.isArray(status.presentation.actions) && !status.presentation.actions.length;
}

function miniSpawnPinnedFile(path: string, changedMessage = "The exact Connected Mini Spawn Root or manifest changed; the action was not dispatched again."): () => void {
  const initial = lstatSync(path, { bigint: true });
  const require = () => {
    const current = lstatSync(path, { bigint: true });
    if (!current.isFile() || current.nlink !== 1n || realpathSync(path) !== path || current.dev !== initial.dev || current.ino !== initial.ino ||
        current.birthtimeNs !== initial.birthtimeNs || current.size !== initial.size || current.mtimeNs !== initial.mtimeNs || current.ctimeNs !== initial.ctimeNs)
      throw new Error(changedMessage);
  };
  require(); return require;
}

interface CheckpointAgentRamWait {
  readonly scope: AgentParentOutputScope;
  readonly owner: LiveChatTurnOwner;
  readonly effect: BestWorkDeferredEffect;
  readonly settled: Promise<void>;
  resolve(): void;
}
type CheckpointAgentRamGuard = (scopes: readonly AgentParentOutputScope[]) => void;
interface CheckpointAgentRamHandoff {
  readonly wait: CheckpointAgentRamWait;
  readonly scopes: readonly AgentParentOutputScope[];
  readonly carry: CheckpointAgentRamCarry;
  readonly query: BestWorkCheckpointRamQuery;
  readonly authority: BestWorkCheckpointRamAuthority;
  readonly previousConfig: BrainConfig;
  readonly requestedConfig: BrainConfig;
  readonly requireOwner: () => void;
  selection?: SharedRamSelection;
  workerReview?: CheckpointAgentRamWorkerReview;
  rollbackRequested?: boolean;
  workerApplied?: boolean;
  registryAccepted?: boolean;
}
interface PendingChatOutput {
  turnKey: string; owner: LiveChatTurnOwner; expectation: ChatOutputReceiveExpectation;
  retainedMiniResumeOwner?: RetainedMiniLiveObservationOwner;
  primaryKvResume?: Readonly<{ checkpointId: string; inputSha256: string; workerPid: number; requireRuntime(): void }>;
  projection: { input: string; taskAttachments: ChatTaskAttachmentHandle[]; appInput?: NativeAppChatInput;
    nativeAudioInput?: NativeAudioInput; provenance?: BrainDocument["provenance"]; miniSource?: SavedMiniConnectedSource };
  phase: "working" | "held" | "core" | "finished";
  source?: ChatOutputReceiveSource; storage?: HostResultStorageLease; documentRead?: ChatOutputDocumentRead;
  projectionLease?: HostReceiveRamLease; raw?: WorkerChatResult; core?: MainChatResultCustody; result?: ChatResult;
  attempt?: Promise<ChatResult>; continuation?: ChatOutputPendingContinuation;
  denialVersion: number; recoveryVersion: number;
  waiters: Set<{ resolve(): void; reject(error: Error): void }>;
  stream?: (event: NeuralChatStreamEvent) => void;
  forwardEvent?: (event: EngineEvent) => void;
  failedCopyCleanup?: boolean;
  rawGuard?: { require(): void };
  lifecycleCompleted?: boolean;
  headerRefresh?: { reviewed: ReviewedOutputConfiguration; saved: Pick<BrainDocument, "id" | "config" | "name" | "updatedAt"> };
}
const outputContinuationKey = {}, outputContinuations = new WeakMap<ChatOutputPendingContinuation, { service: BrainService; pending: PendingChatOutput }>();

/** Actual retained Main invocation. JSON/RPC error fields cannot issue it. */
export class ChatOutputPendingContinuation {
  readonly brainId: string;
  readonly turnId: string;
  constructor(key: object, service: BrainService, pending: PendingChatOutput) {
    if (key !== outputContinuationKey) throw new Error("Retained output continuation has no actual Service issuer.");
    this.brainId = pending.owner.brainId; this.turnId = pending.owner.turnId;
    outputContinuations.set(this, { service, pending });
    for (const field of ["brainId", "turnId"]) Object.defineProperty(this, field, { writable: false, configurable: false });
  }
  require(): void { const binding = outputContinuations.get(this); if (!binding) throw new Error("Retained output has no issued continuation."); binding.service.requireChatOutputContinuation(this); }
  continue(signal?: AbortSignal, onStream?: (event: NeuralChatStreamEvent) => void): Promise<ChatResult> {
    this.require(); return outputContinuations.get(this)!.service.continueChatOutput(this, signal, onStream);
  }
  waitForRecovery(signal?: AbortSignal): Promise<void> {
    this.require(); return outputContinuations.get(this)!.service.waitForChatOutputRecovery(this, signal);
  }
}

interface ReviewedOutputConfiguration {
  expectation: ChatOutputReceiveExpectation;
  workerConfig: BrainConfig;
  desiredConfig: BrainConfig;
  savedConfig: BrainConfig;
  workerApplied?: boolean;
  ramAuthority?: ChatOutputRamAuthority;
  ramReview?: ChatOutputRamReview;
  ramApplied?: boolean;
  acceptedRamEpoch?: number;
  mainOnlyRam?: boolean;
  agentReview?: AgentParentOutputReviewStage;
  handoff?: { previousEpoch: number; selection: SharedRamSelection; previousConfig: BrainConfig;
    previous?: ReviewedOutputConfiguration; mainAccepted?: boolean; kind?: "increase" | "restoration" };
}
interface AgentParentOutputReviewStage {
  expectation: ChatOutputReceiveExpectation;
  brainId: string;
  previousEpoch: number;
  scopes: readonly AgentParentOutputScope[];
  carries: Map<AgentParentOutputScope, AgentParentOutputEpochCarry>;
  phase: "preparing" | "prepared" | "accepted" | "cancelling" | "settled";
  previous?: AgentParentOutputReviewStage;
  coreReview?: { core: MainChatResultCustody; hold: ChatOutputReviewHold; pending: PendingChatOutput };
  releaseMode?: "complete" | "restore-previous";
  settled: Promise<void>;
  resolve(): void;
}

export function hasMiniPrimaryKvPreference(config: BrainConfig): boolean {
  return config.nativeArchitecture?.formatVersion === 8 &&
    (config.deviceResources?.allowStorageSpill === true || (config.contextOffloadBudgetBytes ?? 0) > 0 || config.memoryOffloadBytes > 0);
}

export class BrainService {
  private readonly connectedMiniReviews = new WeakMap<WorkingMemoryResourcePlan, SavedMiniConnectedRuntimePlan>();
  private readonly connectedMiniCudaCohortWorkers = new Map<string, { workerPid: number;
    cohort: NonNullable<SavedMiniConnectedRuntimePlan["cudaProjectionCohort"]> }>();
  private readonly miniPrimaryKvRuntimes = new Map<string, { workerPid: number; ramEpoch: number; ramBudgetBytes: number;
    plan: WorkingMemoryResourcePlan }>();
  private readonly miniBuildTrainingSpillPlans = new Map<string, WorkingMemoryResourcePlan>();
  private readonly miniBuildTrainingSpillRuntimes = new Map<string, { workerPid: number; ramEpoch: number; ramBudgetBytes: number;
    architectureSha256: string }>();
  private chatOutputSourceMemoryReading?: (brainId: string) => Promise<HostReceiveMemoryReading>;
  /** Actual Main-global collector for the separately admitted source proof. */
  setChatOutputSourceMemoryReading(provider: (brainId: string) => Promise<HostReceiveMemoryReading>): void {
    this.chatOutputSourceMemoryReading = provider;
  }
  /** Main-only exact active/retained tool context. This never Loads, selects a
   * runtime, creates a grant, or accepts a JSON owner/path/epoch. */
  agentParentOutputEnvironment(execution: AgentParentExecution): AgentParentOutputEnvironment {
    requireAgentParentExecution(execution);
    const checkpoint = execution.executor.agentParentContext(execution).bestWorkDeferredEffect;
    if (checkpoint) this.requireAgentCheckpointOutputOwner(execution, checkpoint, true);
    const expectation = this.pendingChatOutputExpectations.get(execution.parentBrainId);
    if (expectation && this.agentParentOutputReviewStages.has(expectation))
      throw new Error("New agent preparation waits for its actual parent RAM review to settle.");
    const registry = this.sharedResources, measure = this.chatOutputSourceMemoryReading,
      workerPid = this.engine.pidForBrain(execution.parentBrainId), runtimeEpoch = registry?.activeRuntimeEpoch(execution.parentBrainId);
    if (execution.service !== this || !registry || !measure || !Number.isSafeInteger(workerPid) || workerPid! < 1 || workerPid === process.pid ||
        !Number.isSafeInteger(runtimeEpoch)) throw new Error("Agent parent output awaits its existing Main/Worker RAM owner and collector.");
    registry.requireSynchronized();
    return Object.freeze({ registry, parentDirectory: this.repository.brainDirectory(execution.parentBrainId), workerPid: workerPid!,
      runtimeEpoch: runtimeEpoch!, mainSession: registry.inventorySession, measure: () => measure(execution.parentBrainId) });
  }
  requireAgentParentOutputEnvironment(execution: AgentParentExecution, environment: AgentParentOutputEnvironment,
    scope?: AgentParentOutputScope): void {
    if (scope) {
      requireAgentParentOutputScope(scope);
      if (scope.execution !== execution) throw new Error("Agent allocation belongs to another actual retained execution.");
      execution.executor.requireAgentParentOutputCustody(execution, scope);
      const binding = this.agentParentOutputBindings.get(scope);
      if (binding && !binding.retiring) this.requireAgentParentOutputBinding(scope, binding.result, binding.core);
      else if (scope.parentCheckpoint && !binding) {
        const checkpoint = this.agentCheckpointOutputBindings.get(scope);
        if (!checkpoint || checkpoint.effect !== scope.parentCheckpoint ||
            this.requireAgentCheckpointOutputOwner(execution, checkpoint.effect) !== checkpoint.owner)
          throw new Error("Agent copy lost its exact retained parent checkpoint binding.");
      } else throw new Error("Agent copy has no actual retained parent Service binding.");
    } else requireAgentParentExecution(execution);
    if (execution.service !== this || environment.registry !== this.sharedResources ||
        environment.parentDirectory !== this.repository.brainDirectory(execution.parentBrainId) ||
        environment.workerPid !== this.engine.pidForBrain(execution.parentBrainId) ||
        environment.runtimeEpoch !== this.sharedResources.activeRuntimeEpoch(execution.parentBrainId) ||
        environment.mainSession !== this.sharedResources.inventorySession)
      throw new Error("Agent parent output changed its actual selected runtime, path, process or RAM epoch.");
    this.sharedResources.requireSynchronized();
  }
  private readonly agentCheckpointOutputBindings = new WeakMap<AgentParentOutputScope,
    { owner: LiveChatTurnOwner; effect: BestWorkDeferredEffect }>();
  private readonly checkpointAgentRamWaits = new Map<string, CheckpointAgentRamWait>();
  private readonly checkpointAgentRamGuards = new WeakMap<CheckpointAgentRamGuard,
    { wait: CheckpointAgentRamWait; scopes: readonly AgentParentOutputScope[] }>();
  private readonly checkpointAgentRamHandoffs = new Map<string, CheckpointAgentRamHandoff>();
  private readonly checkpointStartWorkerSources = new WeakMap<BestWorkDeferredEffect, BestWorkCheckpointRamAuthority>();
  /** Only a separately loaded Worker with the Main RAM registry and actual
   * receive measurement can qualify a Start before its parent Core exists. */
  bestWorkCheckpointStartAvailable(): boolean {
    return this.engine.independentBrainWorkers && Boolean(this.sharedResources && this.chatOutputSourceMemoryReading);
  }
  private checkpointAgentRamQuery(effect: BestWorkDeferredEffect): BestWorkCheckpointRamQuery {
    return Object.freeze({ format: "omni-best-work-checkpoint-ram-source", version: 1, brainId: effect.brainId,
      storagePath: this.repository.brainDirectory(effect.brainId), source: Object.freeze({ kind: "selected-start",
        turnId: effect.turnId, checkpointId: effect.checkpointId, actionId: effect.actionId,
        inheritedExecutionId: effect.inheritedExecutionId ?? null }) });
  }
  private requireCheckpointStartWorkerSource(effect: BestWorkDeferredEffect, authority: BestWorkCheckpointRamAuthority): void {
    const registry = this.sharedResources;
    if (!registry || authority.brainId !== effect.brainId || authority.workerPid !== this.engine.pidForBrain(effect.brainId) ||
        authority.epoch !== registry.activeRuntimeEpoch(effect.brainId) || authority.mainPid !== process.pid ||
        authority.mainSession !== registry.inventorySession ||
        authority.budget !== registry.status().activeRuntimeBudgets.find(row => row.brainId === effect.brainId)?.budgetBytes)
      throw new Error("Selected native Start has no exact loaded Worker RAM proof. No child was created.");
  }
  async waitForCheckpointAgentRamReview(scope: AgentParentOutputScope, held: () => void): Promise<void> {
    requireAgentParentOutputScope(scope);
    const binding = this.agentCheckpointOutputBindings.get(scope);
    if (!binding || scope.parentCheckpoint !== binding.effect || this.agentParentOutputBindings.has(scope) ||
        this.requireAgentCheckpointOutputOwner(scope.execution, binding.effect) !== binding.owner)
      throw new Error("RAM review has no exact held Best Work checkpoint.");
    const id = binding.owner.brainId;
    const previous = this.checkpointAgentRamWaits.get(id);
    if (previous) {
      if (previous.scope === scope && previous.owner === binding.owner) return previous.settled;
      throw new Error("Another selected agent batch already owns this RAM review.");
    }
    scope.require();
    let resolve!: () => void;
    const settled = new Promise<void>(done => { resolve = done; });
    const wait: CheckpointAgentRamWait = { ...binding, scope, settled, resolve };
    this.checkpointAgentRamWaits.set(id, wait);
    try { held(); await settled; }
    finally { if (this.checkpointAgentRamWaits.get(id) === wait) this.checkpointAgentRamWaits.delete(id); }
  }
  private requireCheckpointAgentRamWait(wait: CheckpointAgentRamWait): void {
    const id = wait.owner.brainId, binding = this.agentCheckpointOutputBindings.get(wait.scope);
    if (this.checkpointAgentRamWaits.get(id) !== wait || binding?.owner !== wait.owner || binding.effect !== wait.effect ||
        wait.scope.parentCheckpoint !== wait.effect || !wait.owner.checkpointAgentOutputs?.has(wait.scope) ||
        wait.owner.chatDispatched || wait.owner.outputEnded || !this.instanceLifecycle.isLoaded(id) ||
        this.requireAgentCheckpointOutputOwner(wait.scope.execution, wait.effect) !== wait.owner ||
        this.engine.pidForBrain(id) !== wait.scope.environment.workerPid)
      throw new Error("Best Work RAM review lost its exact loaded parent, checkpoint or Worker.");
  }
  requireCheckpointAgentRamReviewGuard(requireReview: CheckpointAgentRamGuard, scopes: readonly AgentParentOutputScope[]): void {
    const guard = this.checkpointAgentRamGuards.get(requireReview), exact = guard?.wait.owner.checkpointAgentOutputs;
    if (!guard || !exact || exact.size !== scopes.length || guard.scopes.length !== scopes.length ||
        scopes.some((scope, index) => guard.scopes[index] !== scope || !exact.has(scope)))
      throw new Error("Best Work RAM review has another actual held scope cohort.");
    this.requireCheckpointAgentRamWait(guard.wait);
  }
  private readonly sealedBestWorkTerminal = new WeakMap<BestWorkDeferredEffect,
    { event: ActionEvent; result: NonNullable<ActionEvent["execution"]>; evidence: CompletedActionEvidenceJob }>();
  private readonly stoppedAgentCheckpointOutputs = new Map<AgentParentOutputScope, LiveChatTurnOwner>();
  private requireAgentCheckpointOutputOwner(execution: AgentParentExecution, effect: BestWorkDeferredEffect,
    requireDispatchPhase = false): LiveChatTurnOwner {
    requireBestWorkDeferredDispatch(effect);
    if (requireDispatchPhase) requireBestWorkDeferredEffect(effect);
    const owner = this.liveChatTurns.get(chatTurnKey(execution.parentBrainId, execution.parentTurnId));
    if (execution.service !== this || !owner?.selectedActionFrontiers?.has(effect) || owner.detached ||
        owner.inheritedExecutionId !== effect.inheritedExecutionId || execution.parentBrainId !== effect.brainId ||
        execution.parentTurnId !== effect.turnId || execution.parentNativeActionId !== effect.actionId ||
        requireDispatchPhase && (owner.chatDispatched || owner.outputEnded || owner.inputSignal?.aborted))
      throw new Error("Agent batch does not own the original held parent checkpoint.");
    return owner;
  }
  bindAgentCheckpointOutput(scope: AgentParentOutputScope, effect: BestWorkDeferredEffect): void {
    requireAgentParentOutputScope(scope);
    if (scope.parentCheckpoint !== effect || this.agentCheckpointOutputBindings.has(scope))
      throw new Error("Agent batch checkpoint custody cannot be reconstructed or replaced.");
    const owner = this.requireAgentCheckpointOutputOwner(scope.execution, effect, true);
    this.agentCheckpointOutputBindings.set(scope, { owner, effect });
    (owner.checkpointAgentOutputs ??= new Set()).add(scope);
  }
  discardUnallocatedCheckpointOutput(scope: AgentParentOutputScope): void {
    const effect = scope.requireUnallocatedCheckpointPreparation();
    const binding = this.agentCheckpointOutputBindings.get(scope);
    if (scope.execution.service !== this || binding && binding.effect !== effect || this.agentParentOutputBindings.has(scope))
      throw new Error("Cannot discard a different or committed checkpoint batch.");
    binding?.owner.checkpointAgentOutputs?.delete(scope);
    this.agentCheckpointOutputBindings.delete(scope);
  }
  requireStoppedAgentCheckpointOutput(scope: AgentParentOutputScope): Readonly<{
    event: ActionEvent; result: NonNullable<ActionEvent["execution"]>;
  }> {
    requireAgentParentOutputScope(scope);
    const owner = this.stoppedAgentCheckpointOutputs.get(scope), binding = this.agentCheckpointOutputBindings.get(scope);
    const terminal = binding && this.sealedBestWorkTerminal.get(binding.effect);
    if (!owner || !binding || binding.owner !== owner || scope.parentCheckpoint !== binding.effect ||
        scope.execution.service !== this || !owner.inputSignal?.aborted || owner.detached ||
        this.agentParentOutputBindings.has(scope))
      throw new Error("Stopped agent output has no exact acknowledged checkpoint owner.");
    if (!terminal) throw new Error("Stopped agent output awaits its sealed terminal receipt.");
    if (terminal.evidence.executionId !== scope.execution.executionId || terminal.event.id !== scope.execution.parentActionEventId ||
        terminal.event.execution !== terminal.result)
      throw new Error("Stopped agent output changed its original terminal receipt.");
    return terminal;
  }
  private async retryStoppedAgentCheckpointOutputs(brainId: string): Promise<void> {
    for (const [scope, owner] of this.stoppedAgentCheckpointOutputs) {
      if (owner.brainId !== brainId) continue;
      const binding = this.agentCheckpointOutputBindings.get(scope);
      await scope.retireStoppedCheckpointOutput();
      if (binding) this.sealedBestWorkTerminal.delete(binding.effect);
      owner.checkpointAgentOutputs?.delete(scope);
      this.agentCheckpointOutputBindings.delete(scope);
      this.stoppedAgentCheckpointOutputs.delete(scope);
    }
  }
  private readonly agentParentOutputBindings = new WeakMap<AgentParentOutputScope, {
    pending: PendingChatOutput; result: ChatResult; core: MainChatResultCustody; retiring?: boolean;
  }>();
  private readonly retiringAgentParentOutputBindings = new WeakMap<AgentParentOutputScope, {
    pending: PendingChatOutput; result: ChatResult; core: MainChatResultCustody; retiring?: boolean;
  }>();
  private readonly retiredAgentParentOutputBindings = new WeakSet<AgentParentOutputScope>();
  private readonly agentParentOutputsByExpectation = new Map<ChatOutputReceiveExpectation, Set<AgentParentOutputScope>>();
  private readonly agentParentOutputReviewStages = new Map<ChatOutputReceiveExpectation, AgentParentOutputReviewStage>();
  /** No Scope or allocation exists yet. Only a genuine original dispatch can
   * wait here; ordinary preparation has no extra asynchronous boundary. */
  agentParentOutputPreparationBarrier(execution: AgentParentExecution, signal?: AbortSignal): Promise<void> | undefined {
    requireAgentParentExecution(execution); signal?.throwIfAborted();
    const checkpoint = execution.executor.agentParentContext(execution).bestWorkDeferredEffect;
    if (checkpoint) {
      this.requireAgentCheckpointOutputOwner(execution, checkpoint, true);
      if (!this.bestWorkCheckpointStartAvailable()) return undefined;
      const authority = this.checkpointStartWorkerSources.get(checkpoint);
      if (authority) { this.requireCheckpointStartWorkerSource(checkpoint, authority); return undefined; }
      const workerPid = this.engine.pidForBrain(checkpoint.brainId);
      if (workerPid === undefined) throw new Error("Selected native Start requires its existing Worker; no child was created.");
      const requireCurrent = () => { signal?.throwIfAborted(); this.requireAgentCheckpointOutputOwner(execution, checkpoint, true); };
      return this.engine.queryBestWorkCheckpointRamSource(this.checkpointAgentRamQuery(checkpoint), workerPid, requireCurrent).then(source => {
        requireCurrent(); this.requireCheckpointStartWorkerSource(checkpoint, source);
        this.checkpointStartWorkerSources.set(checkpoint, source);
      });
    }
    const pending = this.pendingChatOutputs.get(execution.parentBrainId);
    if (!pending?.core || !pending.result || pending.owner.turnId !== execution.parentTurnId || execution.service !== this)
      throw new Error("Agent preparation has no actual returned parent Service/Core.");
    this.requirePendingChatOutput(pending);
    const stage = this.agentParentOutputReviewStages.get(pending.expectation);
    if (!stage) return undefined;
    if (!signal) return stage.settled;
    return new Promise<void>((resolve, reject) => {
      let finished = false;
      const complete = (error?: unknown) => {
        if (finished) return; finished = true; signal.removeEventListener("abort", aborted);
        error === undefined ? resolve() : reject(error);
      };
      const aborted = () => complete(signal.reason ?? new Error("Agent preparation was stopped before creating a Scope."));
      signal.addEventListener("abort", aborted, { once: true });
      void stage.settled.then(() => complete(), complete);
      if (signal.aborted) aborted();
    });
  }
  /** Existing completed outcomes wait on the real review, not on permission
   * to start another child. Stop cannot erase this already-owned data. */
  agentParentOutputReviewBarrier(scope: AgentParentOutputScope): Promise<void> | undefined {
    requireAgentParentOutputScope(scope);
    const binding = this.agentParentOutputBindings.get(scope);
    if (!binding || binding.retiring || scope.execution.service !== this)
      throw new Error("Agent review wait lost its original retained Service binding.");
    this.requirePendingChatOutput(binding.pending);
    scope.requireParentRecovery(this, binding.result, binding.core);
    return this.agentParentOutputReviewStages.get(binding.pending.expectation)?.settled;
  }
  private beginAgentParentOutputReview(expectation: ChatOutputReceiveExpectation): AgentParentOutputReviewStage {
    const recovery = expectation.requireBudgetRecovery(), registry = this.sharedResources;
    const previous = this.agentParentOutputReviewStages.get(expectation);
    if (!registry || previous && (previous.phase !== "accepted" || previous.releaseMode !== undefined))
      throw new Error("The original parent RAM review still owns its unsettled transition.");
    const previousEpoch = registry.activeRuntimeEpoch(recovery.brainId);
    if (!Number.isSafeInteger(previousEpoch)) throw new Error("Parent RAM review lost its actual selected epoch.");
    let resolve!: () => void;
    const settled = new Promise<void>(done => { resolve = done; });
    const stage: AgentParentOutputReviewStage = { expectation, brainId: recovery.brainId, previousEpoch: previousEpoch!,
      scopes: Object.freeze([...(this.agentParentOutputsByExpectation.get(expectation) ?? [])]), carries: new Map(),
      phase: "preparing", previous, settled, resolve };
    const core = this.actualCoreForOutputBudget(expectation);
    if (core) {
      const pending = this.pendingChatOutputs.get(recovery.brainId);
      if (!pending || pending.core !== core || pending.expectation !== expectation)
        throw new Error("Reply review lost its exact retained Core/Service owner.");
      stage.coreReview = { core, hold: core.holdReviewedOutput(expectation), pending };
    }
    // Freeze new Scope creation BEFORE expectation cleanup/admission yields.
    this.agentParentOutputReviewStages.set(expectation, stage);
    return stage;
  }
  private prepareAgentParentOutputReview(stage: AgentParentOutputReviewStage): void {
    const registry = this.sharedResources;
    if (!registry || this.agentParentOutputReviewStages.get(stage.expectation) !== stage || stage.phase !== "preparing")
      throw new Error("Agent RAM staging lost its actual original review.");
    for (const scope of stage.scopes) {
      const binding = this.agentParentOutputBindings.get(scope);
      if (!binding || binding.pending.expectation !== stage.expectation || binding.retiring)
        throw new Error("Agent RAM staging changed its registered parent producer cohort.");
      const carry = registry.prepareAgentParentOutputEpochCarry(scope, stage.expectation);
      stage.carries.set(scope, carry); // Own the private candidate before its Scope ACK.
      scope.stageEpochCarry(carry);
    }
    stage.phase = "prepared";
  }
  private acceptAgentParentOutputReview(stage: AgentParentOutputReviewStage | undefined): void {
    if (!stage || stage.phase === "accepted") return;
    if (this.agentParentOutputReviewStages.get(stage.expectation) !== stage || stage.phase !== "prepared")
      throw new Error("Agent RAM acceptance has another actual staged cohort.");
    for (const [scope, carry] of stage.carries) scope.acceptEpochCarry(carry);
    stage.phase = "accepted";
  }
  private async releaseAgentParentOutputReview(stage: AgentParentOutputReviewStage, restorePrevious = false): Promise<void> {
    const mode = restorePrevious ? "restore-previous" : "complete";
    if (stage.releaseMode !== undefined && stage.releaseMode !== mode)
      throw new Error("Reply review cleanup cannot change its exact retained release fate.");
    stage.releaseMode = mode;
    const stages = [stage];
    if (!restorePrevious) for (let previous = stage.previous; previous; previous = previous.previous) stages.push(previous);
    // Keep the stage/barriers and each actual hold through the last fallible
    // release ACK. The Core may finish only after the real header obligation
    // settled; its existing finish callback rejoins this actual brain writer.
    for (const value of stages) if (value.coreReview) {
      const { core, hold, pending } = value.coreReview;
      await this.inChatOutputWriter(pending, () => core.releaseReviewedOutput(hold));
    }
    if (this.agentParentOutputReviewStages.get(stage.expectation) === stage) {
      if (restorePrevious && stage.previous) this.agentParentOutputReviewStages.set(stage.expectation, stage.previous);
      else this.agentParentOutputReviewStages.delete(stage.expectation);
    }
    stage.phase = "settled"; stage.resolve();
    if (!restorePrevious) {
      let previous = stage.previous;
      while (previous) { previous.phase = "settled"; previous.resolve(); previous = previous.previous; }
    }
    stage.previous = undefined;
  }
  private async cancelAgentParentOutputReview(stage: AgentParentOutputReviewStage): Promise<void> {
    if (stage.releaseMode !== undefined) { await this.releaseAgentParentOutputReview(stage, true); return; }
    if (stage.phase === "accepted" || stage.phase === "settled")
      throw new Error("An accepted parent RAM choice cannot be cancelled as an unstarted review.");
    stage.phase = "cancelling";
    if (stage.expectation.hasReviewedBudgetHandoff(stage.previousEpoch))
      stage.expectation.cancelReviewedBudgetIncrease(stage.previousEpoch);
    for (const [scope, carry] of stage.carries) scope.cancelEpochCarry(carry);
    await this.releaseAgentParentOutputReview(stage, true);
  }
  private async completeAgentParentOutputReview(expectation: ChatOutputReceiveExpectation): Promise<void> {
    const stage = this.agentParentOutputReviewStages.get(expectation);
    if (!stage || stage.phase !== "accepted") return;
    if (stage.releaseMode !== undefined) { await this.releaseAgentParentOutputReview(stage); return; }
    const pending = this.pendingChatOutputs.get(stage.brainId);
    if (pending) {
      if (pending.expectation !== expectation || pending.headerRefresh || stage.coreReview &&
          (stage.coreReview.pending !== pending || pending.core !== stage.coreReview.core))
        throw new Error("Parent RAM review still owns its original pending header/publication.");
      this.requirePendingChatOutput(pending);
    } else {
      // An already-ending review never extended Core's live lifetime. Its
      // accepted non-desktop cleanup may have completed and retired both
      // Service maps; only that exact completed Core/hold may release now.
      const retained = stage.coreReview;
      if (!retained || retained.pending.phase !== "finished" || retained.pending.expectation !== expectation ||
          retained.pending.core !== retained.core || retained.pending.headerRefresh)
        throw new Error("Parent RAM review still owns its original pending header/publication.");
      retained.core.requireEndedReviewCleanup(retained.hold, expectation);
    }
    await this.releaseAgentParentOutputReview(stage);
  }
  private async settleAgentParentOutputReviewPreparation(brainId: string): Promise<void> {
    // A true final completion can clear the Service's live expectation before
    // its review-release ACK is observed. Only these retained private release
    // tickets may drain after that point; absence of a live turn is not a new
    // source, epoch or allocation capability.
    for (const retained of [...this.agentParentOutputReviewStages.values()]) {
      if (retained.brainId === brainId && retained.releaseMode !== undefined)
        await this.releaseAgentParentOutputReview(retained, retained.releaseMode === "restore-previous");
    }
    const expectation = this.pendingChatOutputExpectations.get(brainId);
    const stage = expectation ? this.agentParentOutputReviewStages.get(expectation) : undefined;
    if (!stage || stage.phase === "accepted" || stage.phase === "settled" ||
        this.reviewedOutputConfigurations.get(brainId)?.handoff) return;
    // The original brain writer has unwound without selecting/saving a RAM
    // change. Only its exact retained preparation/cancellation can settle.
    await this.cancelAgentParentOutputReview(stage);
  }
  /** Bind the real returned parent before the first agent-copy allocation.
   * A result-shaped object or even a separately issued Core is insufficient:
   * this Service must still own that exact original pending reply. */
  bindAgentParentOutput(scope: AgentParentOutputScope, result: ChatResult, core: MainChatResultCustody): ChatOutputReceiveExpectation {
    requireAgentParentOutputScope(scope);
    if (scope.execution.service !== this || this.retiredAgentParentOutputBindings.has(scope) ||
        this.retiringAgentParentOutputBindings.has(scope)) throw new Error("Agent output has another or retired parent Service owner.");
    const pending = this.pendingForChatOutputResult(result);
    if (!pending || pending.core !== core || chatOutputCustodyFor(result) !== core ||
        pending.owner.brainId !== scope.execution.parentBrainId || pending.owner.turnId !== scope.execution.parentTurnId)
      throw new Error("Agent output requires this Service's actual retained parent result/Core.");
    this.requirePendingChatOutput(pending);
    if (scope.parentCheckpoint) {
      const checkpoint = this.agentCheckpointOutputBindings.get(scope);
      if (!checkpoint || checkpoint.effect !== scope.parentCheckpoint || checkpoint.owner !== pending.owner)
        throw new Error("Agent batch can attach only to the committed result of its original held checkpoint.");
    }
    scope.requireParentRecovery(this, result, core);
    core.requireBudgetResult(result, pending.expectation);
    const prior = this.agentParentOutputBindings.get(scope);
    if (prior && (prior.pending !== pending || prior.result !== result || prior.core !== core || prior.retiring))
      throw new Error("Agent output cannot replace its original parent recovery binding.");
    if (!prior) this.agentParentOutputBindings.set(scope, { pending, result, core });
    let scopes = this.agentParentOutputsByExpectation.get(pending.expectation);
    if (!scopes) { scopes = new Set(); this.agentParentOutputsByExpectation.set(pending.expectation, scopes); }
    scopes.add(scope);
    core.attachAgentParentOutput(scope);
    return pending.expectation;
  }
  requireAgentParentOutputBinding(scope: AgentParentOutputScope, result: ChatResult, core: MainChatResultCustody): void {
    requireAgentParentOutputScope(scope);
    const binding = this.agentParentOutputBindings.get(scope);
    if (!binding || binding.retiring || binding.result !== result || binding.core !== core ||
        binding.pending.core !== core || scope.execution.service !== this ||
        !this.agentParentOutputsByExpectation.get(binding.pending.expectation)?.has(scope))
      throw new Error("Agent attachment lost its exact original Service registration.");
    this.requirePendingChatOutput(binding.pending);
    scope.requireParentRecovery(this, result, core);
    core.requireBudgetResult(result, binding.pending.expectation);
  }
  /** Preserve the original action frame through the existing real RAM review
   * and recovery notification. This grants no new child work or Worker RPC. */
  holdAgentParentOutput(scope: AgentParentOutputScope, cause: unknown): ChatOutputPendingContinuation {
    requireAgentParentOutputScope(scope);
    const binding = this.agentParentOutputBindings.get(scope);
    if (!binding || binding.retiring || scope.execution.service !== this ||
        !this.agentParentOutputsByExpectation.get(binding.pending.expectation)?.has(scope))
      throw new Error("Agent recovery lost its actual retained parent binding.");
    this.requirePendingChatOutput(binding.pending);
    scope.requireParentRecovery(this, binding.result, binding.core);
    return this.holdChatOutputForPresentation(binding.result, cause);
  }
  /** A fixed cleanup receipt, only after the real Core's no-future-copy slot.
   * Lost deletion ACKs retry these same references without old epoch/source
   * checks or a new allocation, and retire all rich binding references. */
  retireAgentParentOutputBinding(scope: AgentParentOutputScope): void {
    requireAgentParentOutputScope(scope);
    if (scope.execution.service !== this) throw new Error("Agent retirement has another actual Service.");
    const binding = this.retiringAgentParentOutputBindings.get(scope) ?? this.agentParentOutputBindings.get(scope);
    if (!binding) {
      if (this.retiredAgentParentOutputBindings.has(scope)) return;
      throw new Error("Agent retirement has no actual retained Service binding.");
    }
    if (!binding.retiring) {
      scope.requireParentRecovery(this, binding.result, binding.core);
      binding.core.requireAgentParentOutputRetirement(scope);
      binding.retiring = true;
    }
    // Retain the exact cleanup record BEFORE either live registration is
    // removed, including a failure after a real WeakMap/Set mutation.
    this.retiringAgentParentOutputBindings.set(scope, binding);
    this.agentParentOutputBindings.delete(scope);
    this.agentCheckpointOutputBindings.get(scope)?.owner.checkpointAgentOutputs?.delete(scope);
    this.agentCheckpointOutputBindings.delete(scope);
    const scopes = this.agentParentOutputsByExpectation.get(binding.pending.expectation);
    scopes?.delete(scope);
    if (scopes?.size === 0) this.agentParentOutputsByExpectation.delete(binding.pending.expectation);
    this.retiredAgentParentOutputBindings.add(scope);
    this.retiringAgentParentOutputBindings.delete(scope);
  }
  /** Actual parent Core adopts already-held rows only after its real terminal
   * action graph is assembled; no new reservation or release occurs here. */
  async adoptAgentParentOutput(result: ChatResult, scope: AgentParentOutputScope, event?: ActionEvent): Promise<void> {
    requireAgentParentOutputScope(scope);
    if (scope.execution.service !== this) throw new Error("Agent output belongs to another actual parent service.");
    const core = chatOutputCustodyFor(result);
    if (!core) throw new Error("Agent output cannot leave its retained tool owner without the actual parent Core.");
    if (event) scope.retainTerminalAdoption(core, result, event);
    core.adoptAgentParentOutput(scope, result);
    // A real terminal consumer may already have closed while this producer
    // fence was held. Propagate its exact cleanup result to the same caller;
    // never hide an unfinished retirement in an unowned background promise.
    await core.completeAgentParentOutputAdoption(scope, result);
  }
  private readonly pendingChatOutputExpectations = new Map<string, ChatOutputReceiveExpectation>();
  private readonly pendingChatOutputs = new Map<string, PendingChatOutput>();
  private readonly chatOutputPendingErrors = new WeakMap<Error, ChatOutputPendingContinuation>();
  private readonly chatOutputResultOwners = new WeakMap<ChatResult, PendingChatOutput>();
  private readonly chatOutputActionOwners = new WeakMap<StructuredAction, { pending: PendingChatOutput;
    guard: { require(): void }; disposition: Readonly<{ state: "original-live" | "review"; reason?: string }> }>();
  private readonly chatOutputWriterScope = new AsyncLocalStorage<{ pending: PendingChatOutput; active: boolean }>();
  private readonly reviewedOutputConfigurations = new Map<string, ReviewedOutputConfiguration>();
  /** Main-only actual expectation; never reconstructed from an IPC error. */
  chatOutputBudgetRecovery(brainId: string): ChatOutputReceiveExpectation | undefined {
    const expectation = this.pendingChatOutputExpectations.get(brainId);
    if (!expectation) return undefined;
    expectation.requireBudgetRecovery();
    return expectation;
  }
  /** Complete only an exact previously issued selection/save transition. A
   * failed save never resets a live reply, policy or allocation token. */
  private async settleReviewedOutputConfigurationHandoff(brainId: string): Promise<void> {
    const pending = this.reviewedOutputConfigurations.get(brainId), handoff = pending?.handoff;
    if (!pending || !handoff) return;
    const registry = this.sharedResources;
    if (!registry || this.pendingChatOutputExpectations.get(brainId) !== pending.expectation)
      throw new Error("Reviewed reply RAM selection retains its original output owner.");
    if (handoff.selection.owner !== brainId || handoff.selection.previousOwner?.epoch !== handoff.previousEpoch)
      throw new Error("Reviewed reply RAM selection retains a different previous resource epoch.");
    const current = await this.repository.get(brainId), actual = resourceConfigurationHash(current.config);
    if (actual === resourceConfigurationHash(pending.savedConfig)) {
      handoff.kind ??= "increase";
      if (handoff.kind !== "increase") throw new Error("Reviewed RAM save changed its actual already-selected restoration fate.");
      if (!pending.mainOnlyRam && !pending.ramApplied) {
        if (!pending.ramAuthority) throw new Error("Reviewed RAM increase retains its original Worker source handshake.");
        pending.ramReview ??= registry.createOutputRamReview(pending.ramAuthority, handoff.selection, "increase", pending.savedConfig.systemRamSharePercent);
        registry.publishOutputRamReview(pending.ramReview);
        await this.engine.applyChatOutputRamReview(pending.expectation, pending.ramReview, new AbortController().signal);
        pending.ramApplied = true;
        // Later full-config rollback must preserve this already-accepted RAM
        // choice; it must not undo the original same-policy scalar adoption.
        pending.workerConfig = { ...pending.workerConfig, systemRamMode: pending.savedConfig.systemRamMode,
          systemRamSharePercent: pending.savedConfig.systemRamSharePercent,
          deviceResources: pending.workerConfig.deviceResources && pending.savedConfig.deviceResources ? {
            ...pending.workerConfig.deviceResources, allocations: pending.workerConfig.deviceResources.allocations.map(value =>
              value.deviceId === "ram:system" ? pending.savedConfig.deviceResources!.allocations.find(entry => entry.deviceId === "ram:system")! : value)
          } : pending.workerConfig.deviceResources };
      }
      if (!handoff.mainAccepted) {
        pending.expectation.acceptReviewedBudgetEpoch(handoff.previousEpoch, handoff.selection.epoch);
        handoff.mainAccepted = true; pending.acceptedRamEpoch = handoff.selection.epoch;
      }
      this.acceptAgentParentOutputReview(pending.agentReview);
      if (pending.ramReview) registry.retireOutputRamReview(pending.ramReview);
      pending.handoff = undefined;
      // Same reply, newly saved RAM/header choice. Its actual Core admits
      // this presentation copy separately. Its private pending obligation
      // must not trap another explicit higher RAM review behind the same
      // denied copy, or roll the already accepted RAM choice back.
      await this.refreshPendingOutputConfiguration(pending.expectation, current);
      await this.retryNonDesktopOutputAfterAcceptedReview(pending.expectation);
      await this.completeAgentParentOutputReview(pending.expectation);
      this.notifyChatOutputRecoveryIfHeld(pending.expectation);
      return;
    }
    if (actual !== resourceConfigurationHash(handoff.previousConfig))
      throw new Error("Reviewed reply RAM selection awaits its exact saved configuration commit.");
    if (pending.ramApplied && handoff.kind === "increase")
      throw new Error("An accepted RAM choice has an unexpectedly changed saved configuration; its exact source and review remain retained.");
    registry.rollbackSelection(handoff.selection);
    await registry.refreshPendingRuntimeSelections(); registry.requireSynchronized();
    const restored = registry.requireRestoredRuntimeSelection(handoff.selection);
    if (restored <= handoff.selection.epoch)
      throw new Error("Reviewed reply RAM rollback retains its exact unsettled epoch.");
    handoff.kind ??= "restoration";
    if (handoff.kind !== "restoration") throw new Error("RAM review has an uncertain earlier increase fate; it cannot assume a rollback.");
    if (!pending.mainOnlyRam && !pending.ramApplied) {
      if (!pending.ramAuthority) throw new Error("RAM rollback retains its exact original Worker source handshake.");
      pending.ramReview ??= registry.createOutputRamReview(pending.ramAuthority, handoff.selection, "restoration",
        handoff.previousConfig.systemRamMode === "manual" ? handoff.previousConfig.systemRamSharePercent : 0);
      registry.publishOutputRamReview(pending.ramReview);
      await this.engine.applyChatOutputRamReview(pending.expectation, pending.ramReview, new AbortController().signal);
      pending.ramApplied = true;
    }
    if (!handoff.mainAccepted) {
      pending.expectation.acceptReviewedBudgetEpoch(handoff.previousEpoch, restored); handoff.mainAccepted = true; pending.acceptedRamEpoch = restored;
    }
    this.acceptAgentParentOutputReview(pending.agentReview);
    if (pending.ramReview) registry.retireOutputRamReview(pending.ramReview);
    if (handoff.previous) {
      // The old saved RAM choice is restored through a NEW real epoch. Its
      // retained header obligation follows that factual restoration receipt.
      handoff.previous.acceptedRamEpoch = restored;
      this.reviewedOutputConfigurations.set(brainId, handoff.previous);
      await this.refreshPendingOutputConfiguration(pending.expectation, current);
    }
    else this.reviewedOutputConfigurations.delete(brainId);
    await this.completeAgentParentOutputReview(pending.expectation);
    this.notifyChatOutputRecoveryIfHeld(pending.expectation);
  }
  /** Called only by the actual durable-host-receipt/no-more-copy path. This
   * applies reviewed settings, never another neural turn or source delivery. */
  async applyReviewedOutputConfiguration(brainId: string, delivery: Readonly<ChatOutputDelivery>, permit?: ChatOutputConfigurationApplyPermit): Promise<void> {
    return withBrainWrite(this.repository, brainId, () => this.applyReviewedOutputConfigurationUnlocked(brainId, delivery, permit));
  }
  /** Only an existing same-class brain writer may call this inner boundary. */
  private async applyReviewedOutputConfigurationUnlocked(brainId: string, delivery: Readonly<ChatOutputDelivery>, permit?: ChatOutputConfigurationApplyPermit): Promise<void> {
    await this.settleReviewedOutputConfigurationHandoff(brainId);
    const pending = this.reviewedOutputConfigurations.get(brainId);
    if (!pending) return;
    if (this.pendingChatOutputExpectations.get(brainId) !== pending.expectation)
      throw new Error("Reviewed reply settings lost their actual output owner.");
    pending.expectation.requireConfigurationApplication(delivery, permit);
    const current = await this.repository.get(brainId);
    const actual = resourceConfigurationHash(current.config);
    if (actual === resourceConfigurationHash(pending.desiredConfig) && pending.workerApplied) {
      this.reviewedOutputConfigurations.delete(brainId); return;
    }
    if (actual !== resourceConfigurationHash(pending.savedConfig))
      throw new Error("Reviewed reply settings changed before their deferred worker application.");
    await this.persistReviewedOutputConfiguration(brainId, current, pending);
  }
  /** Transaction body below the real output-receipt/copy permit boundary. */
  private async persistReviewedOutputConfiguration(brainId: string, current: BrainDocument, pending: ReviewedOutputConfiguration): Promise<void> {
    if (pending.workerApplied && resourceConfigurationHash(current.config) === resourceConfigurationHash(pending.desiredConfig)) {
      if (this.reviewedOutputConfigurations.get(brainId) === pending) this.reviewedOutputConfigurations.delete(brainId);
      return;
    }
    const storagePath = this.repository.brainDirectory(brainId);
    await this.engine.request("update_config", { brainId, config: pending.desiredConfig, storagePath }, 300_000);
    pending.workerApplied = true;
    try { await this.repository.save({ ...current, config: pending.desiredConfig }); }
    catch (error) {
      // A save error may be a lost acknowledgement AFTER atomic publication.
      // Do not roll a confirmed worker update back against a committed file.
      let actual: string;
      try { actual = resourceConfigurationHash((await this.repository.get(brainId)).config); }
      catch (recoveryError) {
        if (error instanceof Error) Object.assign(error, { recoverable: true, replyConfigurationPending: true, recoveryError });
        throw error;
      }
      if (actual !== resourceConfigurationHash(pending.desiredConfig)) {
        if (actual === resourceConfigurationHash(pending.savedConfig)) {
          // Set unknown BEFORE the fallible rollback. A missing ACK is not
          // evidence that either version became the live worker policy.
          pending.workerApplied = false;
          try { await this.engine.request("update_config", { brainId, config: pending.workerConfig, storagePath }, 300_000); }
          catch (recoveryError) {
            if (error instanceof Error) Object.assign(error, { recoverable: true, replyConfigurationPending: true, recoveryError });
          }
        } else if (error instanceof Error) Object.assign(error, { recoverable: true, replyConfigurationPending: true });
        throw error;
      }
    }
    if (this.reviewedOutputConfigurations.get(brainId) === pending) this.reviewedOutputConfigurations.delete(brainId);
  }
  readonly instanceLifecycle: InstanceLifecycleController;
  private readonly nativeEvolutionReplacements = new Map<string, {
    token: InstanceRuntimeReplacement; selection: VerifiedNativeEvolutionSelection; pid: number; epoch: number;
    released: boolean; writer?: NativeEvolutionInstallationWriter; requireCurrent(): Promise<void>; boundary?: Record<string, unknown>;
  }>();
  private readonly connectedMiniReturnReplacements = new Map<string, {
    token: InstanceRuntimeReplacement; pid: number; epoch: number; rootSha256: string; architectureSha256: string;
    requireCurrent(): Promise<void>;
  }>();
  private readonly miniFactorReplacements = new Map<string, {
    token: InstanceRuntimeReplacement; selected: MiniFactorInstallSelection | MiniNapInstallSelection; pid: number; epoch: number;
    released: boolean; requireCurrent(): Promise<void>;
  }>();
  private readonly instanceSuspendBoundaries = new Set<(brainId: string, report: (waiting: InstanceLifecycleState["waitingFor"]) => void, replacement?: InstanceRuntimeReplacement) => Promise<void>>();
  private readonly instanceUnloadBoundaries = new Set<(brainId: string) => void>();
  private readonly instanceDetachBoundaries = new Set<(brainId: string) => Promise<void>>();
  private readonly instanceRecoveryBoundaries = new Set<(brainId: string, replacement?: InstanceRuntimeReplacement) => Promise<void>>();
  private readonly runtimeShutdownHolds = new Set<object>();
  private runtimeAdmissionGuard?: () => void;
  private instanceExecutionGuard?: (brainId: string) => void;
  /** Installation-owned family pressure gate; not a portable model permission. */
  setInstanceExecutionGuard(guard: (brainId: string) => void): void { this.instanceExecutionGuard = guard; }
  private nativeAudioAdmissionGuard?: (brainId: string, input: NativeAudioInput) => Promise<void>;

  setNativeAudioAdmissionGuard(guard: (brainId: string, input: NativeAudioInput) => Promise<void>): void { this.nativeAudioAdmissionGuard = guard; }
  private readonly suspendedTurnWaiters = new Map<string, () => void>();
  private readonly suspendedObservations = new Map<string, Map<string, ChatToolObservation>>();
  private readonly suspendedActionSettlements = new Map<string, Set<string>>();

  onInstanceLifecycle(listener: (state: InstanceLifecycleState) => void): () => void {
    // Temporary side readers are not library instances or background owners.
    return this.instanceLifecycle.onChange(state => { if (!isSideChatForkId(state.brainId)) listener(state); });
  }
  addInstanceSuspendBoundary(boundary: (brainId: string, report: (waiting: InstanceLifecycleState["waitingFor"]) => void, replacement?: InstanceRuntimeReplacement) => Promise<void>): () => void {
    this.instanceSuspendBoundaries.add(boundary); return () => { this.instanceSuspendBoundaries.delete(boundary); };
  }
  addInstanceUnloadBoundary(boundary: (brainId: string) => void): () => void {
    this.instanceUnloadBoundaries.add(boundary); return () => { this.instanceUnloadBoundaries.delete(boundary); };
  }
  addInstanceDetachBoundary(boundary: (brainId: string) => Promise<void>): () => void {
    this.instanceDetachBoundaries.add(boundary); return () => { this.instanceDetachBoundaries.delete(boundary); };
  }
  addInstanceRecoveryBoundary(boundary: (brainId: string, replacement?: InstanceRuntimeReplacement) => Promise<void>): () => void {
    this.instanceRecoveryBoundaries.add(boundary); return () => { this.instanceRecoveryBoundaries.delete(boundary); };
  }
  beginRuntimeShutdown(): () => void {
    const owner = {}; this.runtimeShutdownHolds.add(owner);
    for (const brainId of this.nativeEvolutionReplacements.keys()) this.instanceLifecycle.invalidateRuntimeReplacement(brainId);
    for (const brainId of this.connectedMiniReturnReplacements.keys()) this.instanceLifecycle.invalidateRuntimeReplacement(brainId);
    return () => { this.runtimeShutdownHolds.delete(owner); };
  }
  /** Main-owned destination admission; never restored from a brain export. */
  setRuntimeAdmissionGuard(guard: () => void): void { this.runtimeAdmissionGuard = guard; }
  requireRuntimeAdmissionOpen(): void {
    if (this.runtimeShutdownHolds.size) throw new Error("The application is checkpointing before exit. New neural work waits until that exit is dismissed.");
    this.runtimeAdmissionGuard?.();
  }
  async stageMiniConnectedIdentity(input: MiniConnectedIdentityStageInput) {
    if (!this.resourcePlanner || !this.sharedResources || input.repositoryRoot !== await realpath(this.repository.root))
      throw new Error("Connected Mini re-key needs the current local repository and managed resources.");
    return runManagedMiniConnectedIdentityStage(input, {
      engine: this.engine, planner: this.resourcePlanner, registry: this.sharedResources, requireOpen: () => this.requireRuntimeAdmissionOpen()
    });
  }
  async detachInstanceHostContinuations(brainId: string): Promise<void> {
    const native = await this.inspectNativeInstance(brainId);
    if (native.learnedRuntimeResident) throw new Error("A native unload acknowledgement is required before replacing its host attachment.");
    const owned = [...this.liveChatTurns.values()].filter((turn) => turn.brainId === brainId);
    for (const turn of owned) {
      if (turn.chatDispatched) throw new Error("An active native writer cannot be detached before its saved boundary.");
      const inherited = turn.inheritedExecutionId && native.inheritedExecutions?.entries.find(entry => entry.id === turn.inheritedExecutionId &&
        entry.turnId === turn.turnId && ["queued", "suspended"].includes(entry.status));
      const retained = inherited ? await this.engine.inheritedExecutionPresentation(brainId, this.repository.brainDirectory(brainId), inherited.id) : undefined;
      const frontier = retained?.frontier ?? (native.resume?.turnId === turn.turnId && native.resumeCompatibility?.compatible !== false ? native.resume : undefined);
      if (frontier && frontier.inputSha256 !== turn.inputSha256) throw new Error("Saved turn input changed before its host detach.");
      turn.detach(new InstanceContinuationDetachedError(brainId, turn.turnId, frontier, inherited ? inherited.id : undefined));
    }
    await Promise.all(owned.map((turn) => turn.settled));
    for (const boundary of this.instanceDetachBoundaries) await boundary(brainId);
  }
  requireInstanceLoaded(brainId: string, turnId?: string): void {
    this.requireRuntimeAdmissionOpen(); this.instanceExecutionGuard?.(brainId);
    if (this.connectedMiniReturnReplacements.has(brainId)) throw new Error("The native Mini learned return is settling; wait for the parent to reopen.");
    this.instanceLifecycle.requireLoaded(brainId, turnId);
  }
  private readonly retainedMiniObservationOwners = new Set<RetainedMiniLiveObservationOwner>();
  private readonly connectedMiniWorkingCaptureOwners = new Set<ConnectedMiniLiveVisualOwner>();
  private readonly connectedMiniWorkingCaptureTurns = new WeakMap<LiveChatTurnOwner, {
    owner: ConnectedMiniLiveVisualOwner; resume?: ConnectedMiniLiveResumeCapture;
  }>();
  private readonly connectedMiniNeuralCaptureOwners = new Set<ConnectedMiniLiveVisualOwner>();
  private readonly connectedMiniNeuralCaptureTurns = new WeakMap<LiveChatTurnOwner, {
    owner: ConnectedMiniLiveVisualOwner; readyRequestId?: string; recorder?: MiniConnectedRecorderAdmission;
    flight?: MiniConnectedVisualPauseFlight; previousSelection?: MiniConnectedCapturePrevious;
  }>();
  /** Existing admission only: capture never re-prices or replaces a mounted Mini. */
  async reviewConnectedMiniLiveVisual(brain: BrainDocument, sessionId: string, supportsActiveChat: boolean,
    neuralChatProfile?: ConnectedMiniLiveVisualOwner["neuralChatProfile"]): Promise<ConnectedMiniLiveVisualOwner> {
    const source = this.repository.connectedMiniChatSource(brain), id = brain.id, registry = this.sharedResources;
    const workerPid = this.engine.pidForBrain(id), epoch = registry?.activeRuntimeEpoch(id);
    if (!source || source.suspendedCheckpointId !== undefined || brain.readiness.state !== "ready" ||
        !registry || !this.engine.independentBrainWorkers || workerPid === undefined || epoch === undefined)
      throw new Error("Connected Mini live capture needs its quiescent loaded Worker and existing RAM selection.");
    const requireRuntime = (turnId?: string): void => {
      this.requireInstanceLoaded(id, turnId); registry.requireSynchronized();
      if (this.engine.pidForBrain(id) !== workerPid || registry.activeRuntimeEpoch(id) !== epoch)
        throw new Error("Connected Mini live capture lost its original Worker and RAM epoch.");
    };
    const requireCurrent = (): void => {
      requireRuntime();
      if (this.pendingChatOutputs.has(id) || this.pendingChatOutputExpectations.has(id) ||
          [...this.liveChatTurns.values()].some(turn => turn.brainId === id && turn.checkpointAgentOutputs?.size))
        throw new Error("Connected Mini live capture lost its Worker selection or waits for retained output.");
    };
    const requireForActiveChat = (turnId: string, checkpointId?: string): ConnectedMiniLiveResumeCapture | undefined => {
      requireRuntime(turnId);
      const turn = this.liveChatTurns.get(chatTurnKey(id, turnId)), pending = this.pendingChatOutputs.get(id);
      const confirmed = turn && this.connectedMiniWorkingCaptureTurns.get(turn);
      if (!supportsActiveChat || !this.connectedMiniWorkingCaptureOwners.has(owner) || !turn || confirmed?.owner !== owner ||
          confirmed.resume?.checkpointId !== checkpointId ||
          pending?.owner !== turn || turn.detached || turn.outputEnded || turn.checkpointAgentOutputs?.size)
        throw new Error("Connected Mini working capture waits for its exact admitted ordinary text turn.");
      return confirmed.resume;
    };
    const requireNeuralChatWorker = (): void => {
      this.requireRuntimeAdmissionOpen(); registry.requireSynchronized();
      if (!neuralChatProfile || !this.connectedMiniNeuralCaptureOwners.has(owner) || this.engine.pidForBrain(id) !== workerPid ||
          registry.activeRuntimeEpoch(id) !== epoch || this.runtimeWorkerEpochs.get(`${id}:${workerPid}`) !== epoch)
        throw new Error("Connected Mini neural visual capture lost its original session, Worker or selected CPU RAM epoch.");
    };
    const beginNeuralChatPause = (turnId: string, requestId: string, packet: Record<string, unknown>, previousCheckpointId?: string) => {
      requireRuntime(turnId); requireNeuralChatWorker();
      const turn = this.liveChatTurns.get(chatTurnKey(id, turnId)), pending = this.pendingChatOutputs.get(id);
      const armed = turn && this.connectedMiniNeuralCaptureTurns.get(turn);
      if (!turn?.chatDispatched || armed?.owner !== owner || armed.readyRequestId !== requestId || armed.flight || pending?.owner !== turn ||
          turn.detached || turn.outputEnded || turn.steerSuccessor || turn.inputSignal?.aborted || turn.acknowledgeComposerPause ||
          turn.checkpointAgentOutputs?.size || packet.brainId !== id || packet.sessionId !== sessionId ||
          armed.previousSelection?.checkpointId !== previousCheckpointId || armed.previousSelection !== undefined &&
            !this.instanceLifecycle.ownsExplicitWarmMiniResume(id, armed.previousSelection.checkpointId, armed.previousSelection.rootSha256) ||
          (neuralChatProfile === "audio" && packet.modality !== "audio") || (neuralChatProfile === "visual" && packet.modality === "audio") ||
          (neuralChatProfile !== "visual" && !armed.recorder))
        throw new Error("Connected Mini neural capture is waiting for its original ordinary Chat or verified recorder; no packet was submitted.");
      const flight = new MiniConnectedVisualPauseFlight(id, sessionId, turnId, turn.inputSha256, requestId, packet, armed.recorder, armed.previousSelection);
      armed.flight = flight;
      return flight;
    };
    await registry.refreshPendingRuntimeSelections(); requireCurrent();
    const owner: ConnectedMiniLiveVisualOwner = Object.freeze({ kind: "connected-mini-live-visual", brainId: id, sessionId, workerPid,
      architectureSha256: source.descriptor.sha256, regionCount: source.descriptor.regions.length,
      activityWidth: source.descriptor.shape.dModel, supportsActiveChat, requireCurrent, requireRuntime, requireForActiveChat,
      ...(neuralChatProfile && !supportsActiveChat ? { beginNeuralChatPause, requireNeuralChatWorker, neuralChatProfile } : {}) });
    return owner;
  }
  registerConnectedMiniActiveCapture(owner: ConnectedMiniLiveVisualOwner): () => void {
    owner.requireCurrent();
    const owners = owner.beginNeuralChatPause ? this.connectedMiniNeuralCaptureOwners : this.connectedMiniWorkingCaptureOwners;
    owners.add(owner);
    return () => { owners.delete(owner); };
  }
  /** The paused Root may bind new capture metadata; it cannot consume a packet. */
  async reviewRetainedMiniLiveObservation(brain: BrainDocument): Promise<RetainedMiniLiveObservationOwner> {
    const id = brain.id, architecture = brain.config.nativeArchitecture;
    const workerPid = this.engine.pidForBrain(id), ramEpoch = this.sharedResources?.activeRuntimeEpoch(id);
    if (architecture?.formatVersion !== 8 || brain.config.architectureChoice !== "mini" || !this.engine.independentBrainWorkers ||
        !this.instanceLifecycle.isLoaded(id) || workerPid === undefined || ramEpoch === undefined) {
      throw new Error("Retained capture requires the already-loaded solo Mini and its current private RAM grant.");
    }
    const path = join(this.repository.brainDirectory(id), "engine", "brain.json"), before = await lstat(path, { bigint: true });
    const { value } = await readWholeBrainCatalogMetadata(path, { admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) });
    const root = objectRecord(value), selected = objectRecord(root?.native_execution), frontier = objectRecord(selected?.frontier);
    const binding = objectRecord(selected?.binding), mini = objectRecord(root?.mini_application_checkpoint);
    const turnId = frontier?.turnId, checkpointId = selected?.checkpointId;
    if (root?.brain_id !== id || selected?.format !== "omni-native-execution-checkpoint" || selected.version !== 2 || selected.brainId !== id ||
        selected.status !== "suspended" || selected.phase !== "single-pass" || frontier?.phase !== "native-text-token-boundary" ||
        frontier.exactSupportedResume !== true || typeof turnId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(turnId) ||
        typeof checkpointId !== "string" || !/^[a-f0-9]{32}$/.test(checkpointId) || !mini || mini.nativeArchitectureSha256 !== architecture.sha256 ||
        !binding || !isDeepStrictEqual(binding.miniSource, mini) || !isDeepStrictEqual(binding.mutable, root.mutable_state)) {
      throw new Error("Retained Mini capture requires the exact selected ordinary native text frontier.");
    }
    const accepted = Array.isArray(root.accepted_chat_inputs) ? root.accepted_chat_inputs.map(objectRecord).filter(value => value?.turnId === turnId) : [];
    const input = accepted[0];
    if (accepted.length !== 1 || !input || typeof input.inputSha256 !== "string" || !/^[a-f0-9]{64}$/.test(input.inputSha256) ||
        input.inputSha256 !== frontier.inputSha256 || input.inputProvenance != null || input.nativeAudioInput != null) {
      throw new Error("Retained Mini capture needs the Root's exact accepted ordinary text input.");
    }
    const requireCurrent = () => {
      this.requireInstanceLoaded(id, turnId);
      if (this.engine.pidForBrain(id) !== workerPid || this.sharedResources?.activeRuntimeEpoch(id) !== ramEpoch)
        throw new Error("The retained Mini capture's Worker or RAM grant changed.");
      this.sharedResources?.requireSynchronized();
    };
    const requireRegistration = () => {
      requireCurrent();
      const now = lstatSync(path, { bigint: true });
      if (!before.isFile() || !now.isFile() || before.dev !== now.dev || before.ino !== now.ino || before.size !== now.size ||
          before.mtimeNs !== now.mtimeNs || before.ctimeNs !== now.ctimeNs) throw new Error("Retained Mini capture's selected Root moved before registration.");
    };
    requireRegistration();
    return Object.freeze({ brainId: id, turnId, checkpointId, workerPid, requireCurrent, requireRegistration });
  }

  registerRetainedMiniLiveObservation(owner: RetainedMiniLiveObservationOwner): () => void {
    owner.requireRegistration();
    this.retainedMiniObservationOwners.add(owner);
    return () => { this.retainedMiniObservationOwners.delete(owner); };
  }
  waitUntilInstanceLoaded(brainId: string, signal?: AbortSignal, turnId?: string): Promise<void> { return this.instanceLifecycle.waitUntilLoaded(brainId, signal, turnId); }
  instanceStatus(brainId: string): Promise<InstanceLifecycleState> { return this.instanceLifecycle.status(brainId); }
  instanceLoadFit(brainId: string): Promise<InstanceLoadFit> { return this.instanceLifecycle.fit(brainId); }
  loadInstance(brainId: string, expectedCheckpointId?: string, automatic = false): Promise<InstanceLifecycleState> {
    this.requireRuntimeAdmissionOpen(); this.instanceExecutionGuard?.(brainId);
    return automatic ? this.instanceLifecycle.load(brainId, expectedCheckpointId, undefined, true) : this.instanceLifecycle.load(brainId, expectedCheckpointId);
  }
  unloadInstance(brainId: string): Promise<InstanceLifecycleState> { return this.instanceLifecycle.unload(brainId); }
  async pauseInstanceTurn(brainId: string, turnId: string): Promise<boolean> {
    const owner = this.liveChatTurns.get(chatTurnKey(brainId, turnId));
    if (!owner?.chatDispatched || owner.outputEnded || owner.steerSuccessor || owner.inputSignal?.aborted ||
        owner.acknowledgeComposerPause || !this.instanceLifecycle.isLoaded(brainId)) return false;
    let acknowledge!: () => void;
    const saved = new Promise<boolean>(resolve => { acknowledge = () => resolve(true); });
    owner.acknowledgeComposerPause = acknowledge;
    try {
      const receipt = await this.engine.suspendChat(brainId, turnId);
      if (!receipt.requested) return false;
      return await Promise.race([saved, owner.settled.then(() => false)]);
    } finally {
      if (owner.acknowledgeComposerPause === acknowledge) owner.acknowledgeComposerPause = undefined;
    }
  }
  instanceAutoLoadPreferences(brainId: string): Promise<{ brainId: string; enabled: boolean; revision: number }> { return this.instanceLifecycle.autoLoadPreferences(brainId); }
  setInstanceAutoLoad(brainId: string, enabled: boolean, guard?: import("./instanceLifecycleController").InstanceAutoLoadGuard): Promise<InstanceLifecycleState> {
    return this.instanceLifecycle.setAutoLoad(brainId, enabled, guard);
  }
  async instanceResumePresentation(brainId: string): Promise<InstanceResumeAttachment | null> {
    const native = await this.inspectNativeInstance(brainId);
    if (!native.resume) return null;
    const audio = objectRecord(native.presentation?.inputReceipt)?.nativeAudioInput;
    const nativeAudioInput = audio === undefined ? undefined : verifiedNativeAudioReceipt(audio).input;
    if (!native.presentation || typeof native.presentation.input !== "string" || typeof native.presentation.publishedText !== "string" ||
        expectedChatInputHash(native.presentation.input, nativeAudioInput) !== native.resume.inputSha256 || native.resume.exactSupportedResume !== true ||
        (native.resume.phase !== "native-text-token-boundary" && !isLocalNonEffectResumeFrontier(native.resume)) ||
        (native.resume.phase === "native-private-search-boundary" && native.presentation.publishedText !== "")) {
      throw new Error("The saved turn presentation is not bound to its native continuation.");
    }
    return { brainId, frontier: native.resume, input: native.presentation.input, publishedText: native.presentation.publishedText,
      ...(audio === undefined ? {} : { nativeAudioInput: nativeAudioMessageInfo(verifiedNativeAudioReceipt(audio)) }),
      hostAttached: this.liveChatTurns.has(chatTurnKey(brainId, native.resume.turnId)), priorActions: parseModelActions("", native.presentation.actions) };
  }
  /** Inspect durable scheduling ownership without loading, admitting or replaying input. */
  async queryNativeTurnStatus(brainId: string, turnId: string, input: string): Promise<NativeTurnStatus> {
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(turnId) || cleanMessage(input) !== input) {
      throw new Error("A scheduled native turn needs its exact validated turn ID and input.");
    }
    await this.repository.get(brainId);
    const directory = this.repository.brainDirectory(brainId), metadata = await committedEngineMetadata(directory);
    if (metadata?.brain_id !== brainId || !Array.isArray(metadata.completed_chat_turns) || !Array.isArray(metadata.accepted_chat_inputs)) {
      throw new Error("Native turn ownership is unverifiable; no input will be replayed.");
    }
    const inputSha256 = sha256(input), key = chatTurnKey(brainId, turnId);
    const base = { format: "omni-native-turn-status" as const, formatVersion: 1 as const, brainId, turnId, inputSha256,
      loaded: this.instanceLifecycle.isLoaded(brainId), admissionOpen: this.runtimeShutdownHolds.size === 0 && this.instanceLifecycle.canRun(brainId, turnId) };
    const completedRows = metadata.completed_chat_turns.map(objectRecord), acceptedRows = metadata.accepted_chat_inputs.map(objectRecord);
    if ([...completedRows, ...acceptedRows].some(value => !value || typeof value.turnId !== "string" ||
        !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value.turnId) || typeof value.inputSha256 !== "string" || !/^[a-f0-9]{64}$/.test(value.inputSha256))) {
      throw new Error("Native turn ownership contains invalid receipt identities; absence is unverifiable.");
    }
    const completed = completedRows.filter(value => value?.turnId === turnId);
    if (completed.length > 1 || completed.some(value => value?.inputSha256 !== inputSha256)) {
      throw new Error("The scheduled turn conflicts with a committed native input; it will not be replayed.");
    }
    if (completed[0]) {
      const receipt = completed[0];
      const humanMessageId = receiptIdentifier(receipt.humanMessageId, "scheduled human"),
        brainMessageId = receiptIdentifier(receipt.brainMessageId, "scheduled response"), traceId = receiptIdentifier(receipt.traceId, "scheduled trace");
      const human = committedLedgerPayload(directory, brainId, "message", humanMessageId),
        assistant = committedLedgerPayload(directory, brainId, "message", brainMessageId), trace = committedLedgerPayload(directory, brainId, "trace", traceId);
      if (receipt.format !== "omni-completed-chat-turn" || receipt.formatVersion !== 1 ||
          human?.role !== "human" || human.content !== input || assistant?.role !== "brain" || typeof assistant.content !== "string" ||
          trace?.turn_id !== turnId || trace.input_sha256 !== inputSha256 || trace.parameter_checksum_after !== receipt.parameterChecksumAfter ||
          typeof receipt.parameterChecksumAfter !== "string" || !/^[a-f0-9]{64}$/.test(receipt.parameterChecksumAfter)) {
        throw new Error("The scheduled turn's committed native receipt is not bound to its ledger.");
      }
      const inferenceCount = receiptCount(receipt.inferenceCount, "scheduled inference");
      if (inferenceCount < 1) throw new Error("The scheduled turn's committed inference count is invalid.");
      return { ...base, status: "committed", receipt: { humanMessageId, brainMessageId, traceId, inferenceCount,
        parameterChecksumAfter: receipt.parameterChecksumAfter, committedAt: receiptTimestamp(receipt.committedAt, "scheduled receipt") } };
    }
    const native = await this.inspectNativeInstance(brainId);
    const inherited = native.inheritedExecutions?.entries.find(value => value.turnId === turnId && ["queued", "suspended"].includes(value.status));
    const attachment = inherited ? await this.instanceInheritedResumePresentation(brainId, inherited.id) :
      native.resume?.turnId === turnId ? await this.instanceResumePresentation(brainId) : null;
    if (attachment) {
      if (attachment.input !== input || attachment.frontier.inputSha256 !== inputSha256) throw new Error("The retained scheduled turn owns a different input.");
      return { ...base, status: "retained", attachment };
    }
    const live = this.liveChatTurns.get(key);
    if (live) {
      if (live.inputSha256 !== inputSha256) throw new Error("The active scheduled turn owns a different input.");
      return { ...base, status: "active" };
    }
    const rawAccepted = acceptedRows.filter(value => value?.turnId === turnId);
    const acceptedTrace = committedLedgerPayload(directory, brainId, "trace", sha256(`${brainId}\0${turnId}\0accepted-input-v1`));
    const accepted = rawAccepted[0] ?? objectRecord(acceptedTrace?.inputAccepted);
    if (rawAccepted.length > 1) throw new Error("The scheduled turn has duplicated input admission receipts.");
    if (accepted) {
      const human = committedLedgerPayload(directory, brainId, "message", receiptIdentifier(accepted.humanMessageId, "scheduled admitted human"));
      receivedChatInputFromLedger(accepted, human, { turnId, input });
      // A hard crash after admission without an exact cursor is never absence.
      return { ...base, status: "accepted-unfinished" };
    }
    const oldHuman = committedTurnHuman(directory, brainId, turnId);
    if (oldHuman) {
      if (oldHuman.role !== "human" || oldHuman.content !== input) throw new Error("The scheduled turn conflicts with a previously saved human input.");
      return { ...base, status: "accepted-unfinished" };
    }
    return { ...base, status: "absent" };
  }
  async instanceInheritedResumePresentation(brainId: string, executionId: string): Promise<InstanceResumeAttachment> {
    if (!/^[a-f0-9]{64}$/.test(executionId)) throw new Error("Invalid inherited execution identity.");
    const status = await this.inspectNativeInstance(brainId);
    const entry = status.inheritedExecutions?.entries.find((value) => value.id === executionId);
    if (!entry || !["queued", "suspended"].includes(entry.status)) throw new Error("The requested inherited frontier is not pending.");
    const value = await this.engine.inheritedExecutionPresentation(brainId, this.repository.brainDirectory(brainId), executionId);
    const rawAudio = objectRecord(value.presentation.inputReceipt)?.nativeAudioInput;
    const nativeAudioInput = rawAudio === undefined ? undefined : verifiedNativeAudioReceipt(rawAudio).input;
    if (value.frontier.turnId !== entry.turnId || value.frontier.exactSupportedResume !== true ||
        expectedChatInputHash(value.presentation.input, nativeAudioInput) !== value.frontier.inputSha256 || typeof value.presentation.publishedText !== "string") {
      throw new Error("The inherited presentation has another exact native frontier.");
    }
    await this.inheritedInputAlias(brainId, executionId, value.frontier.turnId, value.presentation.input);
    const attachment: InstanceResumeAttachment = { brainId, frontier: value.frontier, input: value.presentation.input, publishedText: value.presentation.publishedText,
      ...(rawAudio === undefined ? {} : { nativeAudioInput: nativeAudioMessageInfo(verifiedNativeAudioReceipt(rawAudio)) }),
      priorActions: parseModelActions("", value.presentation.actions), inheritedExecutionId: executionId,
      ...(value.companionResuspensionSha256 ? { companionResuspensionSha256: value.companionResuspensionSha256 } : {}),
      hostAttached: this.liveChatTurns.has(chatTurnKey(brainId, entry.turnId)) };
    this.nativeInheritedPresentations.set(attachment, value); return attachment;
  }
  private readonly nativeInheritedPresentations = new WeakMap<InstanceResumeAttachment, NativeInheritedPresentation>();
  private async taskFileContextFromInherited(brainId: string, executionId: string, attachment: InstanceResumeAttachment): Promise<InheritedTaskFileNativeContext> {
    const observed = this.nativeInheritedPresentations.get(attachment);
    if (!observed) throw new Error("Inherited file review requires the actual current native presentation, not renderer metadata.");
    const proof = verifiedTaskContinuationResume({ brainId, frontier: attachment.frontier, input: attachment.input,
      inputSha256: attachment.frontier.inputSha256, inheritedExecutionId: executionId }, observed);
    const metadata = await committedEngineMetadata(this.repository.brainDirectory(brainId));
    const entry = metadata && connectedExecutionEntries(metadata).find(value => value.id === executionId);
    const descriptor = objectRecord(metadata?.connected_regions), epoch = objectRecord(metadata?.fresh_attention_boundary)?.epoch ?? 0;
    if (metadata?.brain_id !== brainId || !entry || !["queued", "suspended"].includes(entry.status) ||
        entry.rootTurnId !== attachment.frontier.turnId || entry.parentId !== observed.parentId || entry.originalTurnId !== observed.originalTurnId ||
        typeof descriptor?.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(descriptor.sha256) || !Number.isSafeInteger(epoch) || Number(epoch) < 0) throw new Error("Inherited file source differs from the actual registered root execution.");
    return { brainId, executionId, frontier: structuredClone(attachment.frontier), inputSha256: proof.inputSha256,
      sourceBrainId: observed.parentId, sourceTurnId: observed.originalTurnId, sourceAttentionEpoch: proof.attentionEpoch,
      rootAttentionEpoch: Number(epoch), descriptorSha256: descriptor.sha256, regionPath: [...entry.regionPath],
      sourceManifestSha256: entry.sourceManifestSha256, sourceBindingId: entry.sourceBindingId };
  }
  /** Metadata-only, no Load or model generation. The WeakMap keeps the authenticated source object main-owned. */
  async inheritedTaskFileContext(brainId: string, executionId: string): Promise<InheritedTaskFileNativeContext> {
    return this.taskFileContextFromInherited(brainId, executionId, await this.instanceInheritedResumePresentation(brainId, executionId));
  }
  assertActiveInheritedTaskFileContext(context: InheritedTaskFileNativeContext): void {
    const current = this.liveChatTurns.get(chatTurnKey(context.brainId, context.frontier.turnId));
    this.requireInstanceLoaded(context.brainId, context.frontier.turnId);
    if (!current || current.inheritedExecutionId !== context.executionId || current.inputSha256 !== context.inputSha256 ||
        current.inputSignal?.aborted || current.detached) throw new Error("This file lease is not owned by the current actual inherited task.");
  }
  private async inheritedInputAlias(brainId: string, executionId: string, turnId: string, input: string): Promise<InheritedInputAlias> {
    const directory = this.repository.brainDirectory(brainId), metadata = await committedEngineMetadata(directory);
    const state = objectRecord(metadata?.connected_executions);
    const entry = Array.isArray(state?.entries) ? state.entries.map(objectRecord).find(value => value?.id === executionId && value.rootTurnId === turnId) : undefined;
    if (metadata?.brain_id !== brainId || !entry || typeof entry.rootHumanMessageId !== "string") throw new Error("Inherited input ownership is unavailable.");
    const human = committedLedgerPayload(directory, brainId, "message", entry.rootHumanMessageId);
    if (!human || human.role !== "human" || human.content !== input || typeof human.turn_id !== "string" ||
        !Number.isSafeInteger(human.attention_epoch ?? 0) || Number(human.attention_epoch ?? 0) < 0) {
      throw new Error("The inherited turn has no exact already-adopted root human row.");
    }
    return { humanMessageId: entry.rootHumanMessageId, originalTurnId: human.turn_id,
      attentionEpoch: Number(human.attention_epoch ?? 0), inputSha256: observedChatInputHash(input, human.native_audio_input ?? human.nativeAudioInput) };
  }
  async resumeInheritedTurn(brainId: string, executionId: string, signal?: AbortSignal,
    onStream?: (event: NeuralChatStreamEvent) => void, toolObservationWaitMs?: number,
    onBestWorkEffect?: (effect: BestWorkDeferredEffect) => Promise<void>, companionResuspensionSha256?: string): Promise<ChatResult> {
    signal?.throwIfAborted();
    const metadata = await committedEngineMetadata(this.repository.brainDirectory(brainId));
    const completed = completedInheritedTurn(metadata, brainId, executionId);
    if (completed) {
      const human = committedLedgerPayload(this.repository.brainDirectory(brainId), brainId, "message", completed.humanMessageId);
      if (!human || human.role !== "human" || typeof human.content !== "string") throw new Error("Inherited completion has no exact adopted human input.");
      const recovered = await this.reconcileCommittedChat(brainId, { ...completed, input: human.content,
        minimumInferenceCount: completed.inferenceCount - 1, inheritedExecutionId: executionId });
      if (!recovered) throw new Error("The completed inherited turn could not be reconciled without replay.");
      await this.instanceLifecycle.status(brainId); this.instanceLifecycle.completed(brainId); return recovered;
    }
    const attachment = await this.instanceInheritedResumePresentation(brainId, executionId);
    if (companionResuspensionSha256 !== undefined && attachment.companionResuspensionSha256 !== companionResuspensionSha256)
      throw new Error("The companion's reviewed inherited checkpoint changed; review it again.");
    return this.chat(brainId, attachment.input, signal, onStream, attachment.frontier.turnId,
      undefined, undefined, toolObservationWaitMs, attachment.frontier, executionId, undefined, undefined, onBestWorkEffect, companionResuspensionSha256);
  }
  async stopSavedTurn(request: { brainId: string; turnId: string; checkpointId?: string; executionId?: string }): Promise<InstanceLifecycleState> {
    const { brainId, turnId, checkpointId, executionId } = request;
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(turnId) || Boolean(checkpointId) === Boolean(executionId) ||
        checkpointId && !/^[a-f0-9]{32}$/.test(checkpointId) || executionId && !/^[a-f0-9]{64}$/.test(executionId)) {
      throw new Error("Stop needs one exact saved turn and checkpoint identity.");
    }
    this.instanceLifecycle.invalidateRuntimeReplacement(brainId);
    if (this.liveChatTurns.has(chatTurnKey(brainId, turnId))) throw new Error("Use the active chat's Stop control for this attached turn.");
    return withBrainWrite(this.repository, brainId, async () => {
      const native = await this.inspectNativeInstance(brainId);
      const inherited = native.inheritedExecutions?.entries.find(value => value.id === executionId && value.turnId === turnId && ["queued", "suspended"].includes(value.status));
      if (executionId ? !inherited : native.resume?.checkpointId !== checkpointId || native.resume?.turnId !== turnId) {
        throw new Error("The saved frontier changed before explicit Stop; review its current state.");
      }
      const stopped = objectRecord(await this.engine.request(executionId ? "stop_inherited_chat" : "stop_suspended_chat", {
        brainId, storagePath: this.repository.brainDirectory(brainId), turnId, ...(executionId ? { executionId } : { checkpointId })
      }, ENGINE_REQUEST_NO_DEADLINE));
      if (stopped?.stopped !== true || stopped.brainId !== brainId || stopped.turnId !== turnId ||
          (executionId ? stopped.executionId !== executionId : stopped.checkpointId !== checkpointId || stopped.inputReceiptRetained !== true)) {
        throw new Error("Explicit Stop did not acknowledge the exact saved frontier.");
      }
      if (native.connectedMini) {
        const after = await this.inspectNativeInstance(brainId);
        if (after.resume || after.connectedMini?.selectedRootSha256 !== stopped.selectedRootSha256 ||
            after.connectedMini?.architectureSha256 !== native.connectedMini.architectureSha256)
          throw new Error("Connected Mini Stop did not select its exact retired Root; recheck saved status.");
      }
      this.instanceLifecycle.completed(brainId);
      return this.instanceLifecycle.status(brainId);
    });
  }

  private async inspectNativeInstance(brainId: string): Promise<NativeInstanceStatus> {
    const selected = await this.repository.readConnectedMiniLifecycleSource?.(brainId);
    if (!selected) await this.repository.get(brainId);
    const status = await this.engine.instanceStatus(brainId, this.repository.brainDirectory(brainId));
    if (selected?.suspendedCheckpointId && (status.connectedMini?.selectedRootSha256 !== selected.selectedRootSha256 ||
        status.connectedMini.architectureSha256 !== selected.descriptor.sha256 || status.resume?.checkpointId !== selected.suspendedCheckpointId))
      throw new Error("Connected Mini status lost its exact Root-selected cursor; read the current turn again.");
    if (selected?.suspendedCheckpointId && status.resume?.phase === "native-text-token-boundary") {
      const sealed = await readSavedMiniConnectedExecutionManifest(this.repository.brainDirectory(brainId), selected.descriptor,
        selected.selectedRootSha256, { admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) });
      if (sealed.checkpointId !== status.resume.checkpointId || sealed.turnId !== status.resume.turnId)
        throw new Error("Connected Mini status changed after the exact selected reply was read.");
      return { ...status, explicitResumeRequired: selectedMiniVisualRequiresExplicitResume(sealed.manifest) ? true : undefined };
    }
    return status;
  }

  private usesMiniPrimaryKv(config: BrainConfig): boolean {
    return hasMiniPrimaryKvPreference(config);
  }

  private miniBuildWorkerConfig(config: BrainConfig, plan?: WorkingMemoryResourcePlan): BrainConfig {
    if (config.nativeArchitecture?.formatVersion !== 8) return config;
    const training = plan && this.resourcePlanner?.requireMiniTrainingSpillPlan(plan);
    // KV is a later inference selection. Model/training storage remains
    // available only under a separate one-shot private Build admission.
    return { ...config, memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0, memoryOffloadSlowdownPercent: 0,
      ...(!training && config.deviceResources ? { deviceResources: { ...config.deviceResources, allowStorageSpill: false,
        autoIncreaseStorage: false, storageDirectories: [],
        allocations: config.deviceResources.allocations.filter(row => !row.deviceId.startsWith("storage:")) } } : {}) };
  }

  private miniBuildTrainingSpillContext(brain: BrainDocument, plan: WorkingMemoryResourcePlan,
    builderConfig: BrainConfig): EngineRequestContext | undefined {
    if (!this.resourcePlanner?.requireMiniTrainingSpillPlan(plan)) return undefined;
    if (!this.sharedResources || !this.engine.independentBrainWorkers || brain.readiness.state !== "initializing" ||
        brain.config.nativeArchitecture?.formatVersion !== 8)
      throw new Error("Mini Build model/training storage needs its initializing Main owner and managed Worker.");
    const registry = this.sharedResources, planner = this.resourcePlanner, brainId = brain.id;
    this.miniBuildTrainingSpillPlans.set(brainId, plan);
    return { requestId: `mini-build-spill-${randomUUID()}`, brainId, owner: "system", label: "Building Mini with reviewed model/training storage",
      beforeMiniBuildTrainingSpill: async wire => {
        const retire = await publishMiniBuildTrainingSpillHandoff(this.repository, registry, planner, plan, builderConfig, wire);
        const live = registry.status().activeRuntimeBudgets.find(value => value.brainId === brainId);
        const epoch = registry.activeRuntimeEpoch(brainId);
        if (!live || epoch === undefined || !Number.isSafeInteger(live.budgetBytes)) {
          retire(); throw new Error("Mini Build storage lost its just-published active allocation.");
        }
        this.miniBuildTrainingSpillRuntimes.set(brainId, { workerPid: wire.workerPid, ramEpoch: epoch,
          ramBudgetBytes: live.budgetBytes, architectureSha256: brain.config.nativeArchitecture!.sha256 });
        return retire;
      } };
  }

  private requireMiniBuildTrainingSpillRuntime(brain: BrainDocument, plan: WorkingMemoryResourcePlan): boolean {
    const active = this.miniBuildTrainingSpillRuntimes.get(brain.id);
    if (!active) return false;
    const registry = this.sharedResources, training = this.resourcePlanner?.requireMiniTrainingSpillPlan(plan);
    const live = registry?.status().activeRuntimeBudgets.find(value => value.brainId === brain.id);
    if (!registry || !training || this.engine.pidForBrain(brain.id) !== active.workerPid ||
        registry.activeRuntimeEpoch(brain.id) !== active.ramEpoch || live?.budgetBytes !== active.ramBudgetBytes ||
        brain.config.nativeArchitecture?.sha256 !== active.architectureSha256 ||
        training.workingRamBytes > active.ramBudgetBytes || runtimeRamAdmission(plan).minimumBytes > active.ramBudgetBytes)
      throw new Error("Mini Build model/training storage needs its original Worker and unchanged allocation; stop and resume this Build to review a replacement.");
    this.miniBuildTrainingSpillPlans.set(brain.id, plan);
    return true;
  }

  private readonly miniPrimaryKvBuildScope = new AsyncLocalStorage<{
    brainId: string; attempt: BrainDocument["readiness"]["attempt"]; configSha256: string; active: boolean;
  }>();

  /** Stock Build coordinator only; public learning calls don't inherit its
   * native training owner merely by naming an initializing brain. */
  async withMiniPrimaryKvBuild<T>(brain: BrainDocument, run: () => Promise<T>): Promise<T> {
    const scope = { brainId: brain.id, attempt: brain.readiness.attempt, configSha256: resourceConfigurationHash(brain.config), active: true };
    return this.miniPrimaryKvBuildScope.run(scope, async () => {
      try { this.requireMiniPrimaryKvBuild(brain); return await run(); }
      finally { scope.active = false; }
    });
  }

  private requireMiniPrimaryKvBuild(brain: BrainDocument) {
    const scope = this.miniPrimaryKvBuildScope.getStore(), recovery = brain.readiness.recovery;
    if (!scope?.active || scope.brainId !== brain.id || scope.attempt !== brain.readiness.attempt ||
        brain.readiness.state !== "initializing" || !recovery || !this.usesMiniPrimaryKv(brain.config) ||
        scope.configSha256 !== resourceConfigurationHash(brain.config) || !this.resourcePlanner ||
        !this.sharedResources || !this.engine.independentBrainWorkers) {
      throw new Error("Disk-backed Mini initialization needs its exact original Main Build owner and reviewed configuration.");
    }
    return recovery;
  }

  private async reviewMiniPrimaryKvBuild(brain: BrainDocument, attempt?: InitialFoundationPlan): Promise<WorkingMemoryResourcePlan> {
    const recovery = this.requireMiniPrimaryKvBuild(brain);
    const { BuildInitializationPlanStore } = await import("./buildInitializationPlan");
    const durable = await new BuildInitializationPlanStore(this.repository).get(brain.id);
    const sameFoundation = (left: InitialFoundationPlan, right: InitialFoundationPlan) =>
      left.origin === right.origin && left.hardwareTier === right.hardwareTier && JSON.stringify(left.modalities) === JSON.stringify(right.modalities);
    if (!durable || durable.phase === "failed" || !sameFoundation(durable.foundation, recovery.foundation) ||
        attempt && !sameFoundation(attempt, durable.foundation) || brain.config.nativeArchitecture?.hardwareTier !== durable.foundation.hardwareTier) {
      throw new Error("Disk-backed Mini needs its durable originally selected initialization plan.");
    }
    const bytes = this.personalizedBuildMaterials
      ? exactInitialLearningBytes(await this.personalizedBuildMaterials.selectedSourceBytes(recovery.resources, brain.id),
        recovery.resources.filter(source => source.kind === "web").length * INITIAL_WEB_CRAWL_RESERVE_BYTES)
      : 0;
    const plan = await this.resourcePlanner!.planPendingMiniBuild(brain.config, Math.max(bytes, durable.foundation.diskBudget?.selectedDatasetBytes ?? 0), brain.id);
    if (!plan.allowed) throw new Error(`This Mini Build cannot initialize safely: ${plan.blockers.join(" ")}`);
    requireNewBrainBuildHeadroom(plan);
    const storage = this.repository.brainDirectory(brain.id), rootFile = join(storage, "engine", "brain.json");
    const root = await lstat(rootFile).catch((cause: NodeJS.ErrnoException) => { if (cause.code === "ENOENT") return undefined; throw cause; });
    if (root) {
      if (!root.isFile()) throw new Error("Disk-backed Mini Build requires its own regular selected Root.");
      const options = { admit: (size: number, purpose: string) => this.repository.admitMetadataTransfer(size, purpose) };
      const source = await readSavedMiniRuntimeShape(storage, brain.id, options);
      const metadata = objectRecord((await readWholeBrainCatalogMetadata(rootFile, options,
        { bytes: root.size, sha256: source.metadataSha256 })).value);
      const config = objectRecord(metadata?.config);
      if (source.descriptor.sha256 !== brain.config.nativeArchitecture?.sha256 || source.currentContextTokens !== brain.config.contextWindowTokens ||
          config?.memory_offload_bytes !== 0 || config?.working_attention_scratch_budget_bytes !== 0) {
        throw new Error("Disk-backed Mini Build needs its unchanged born resident-only native Root.");
      }
    } else if (!attempt || durable.phase !== "foundation") {
      throw new Error("Disk-backed Mini initial learning cannot reconstruct its missing committed Root.");
    }
    this.requireMiniPrimaryKvBuild(await this.repository.get(brain.id, false));
    if (this.resourcePlanner!.requireMiniTrainingSpillPlan(plan)) this.miniBuildTrainingSpillPlans.set(brain.id, plan);
    else this.miniBuildTrainingSpillPlans.delete(brain.id);
    return plan;
  }

  /** Recovery in the selected-learning phase may have no live neural child. */
  async reopenMiniPrimaryKvBuild(brain: BrainDocument, foundation: InitialFoundationPlan): Promise<void> {
    this.requireMiniPrimaryKvBuild(brain);
    if (this.engine.pidForBrain(brain.id) === undefined) await this.resumeFoundation(brain.id, foundation);
  }

  /** Called by completeInitialization inside its existing same-brain writer. */
  async retireMiniPrimaryKvBuild(brain: BrainDocument): Promise<void> {
    this.requireMiniPrimaryKvBuild(brain);
    const { id } = brain, registry = this.sharedResources!;
    if (this.miniPrimaryKvRuntimes.has(id)) throw new Error("Mini Build does not own an inference KV runtime.");
    registry.requireSynchronized();
    const epoch = registry.activeRuntimeEpoch(id), pid = this.engine.pidForBrain(id);
    if (pid !== undefined && !this.engine.ownedManagedProcessIds(id).includes(pid))
      throw new Error("Mini Build lost its exact original resident Worker.");
    if (this.engine.ownedManagedProcessIds(id).length || pid !== undefined) await this.engine.stopBrain(id);
    if (this.engine.pidForBrain(id) !== undefined || this.engine.ownedManagedProcessIds(id).length)
      throw new Error("Mini Build still owns its resident Worker; readiness was not committed.");
    const live = registry.activeRuntimeEpoch(id);
    if (live !== undefined) {
      if (live !== epoch) throw new Error("Mini Build's RAM owner changed during retirement.");
      registry.releaseActiveRuntime(id, epoch);
    }
    registry.requireSynchronized();
    if (registry.activeRuntimeEpoch(id) !== undefined) throw new Error("Mini Build still owns its resident RAM allocation.");
    this.miniBuildTrainingSpillPlans.delete(id);
    this.miniBuildTrainingSpillRuntimes.delete(id);
  }

  private async refreshMiniPrimaryKvWorkerOwnership(brainId: string, workerPid: number): Promise<void> {
    const measured = await this.chatOutputSourceMemoryReading?.(brainId);
    if (!measured?.residency.verified || !((measured.residency.ownerResidentBytes[brainId] ?? 0) > 0) ||
        !requireIssuedGlobalResidency(measured.residency).familyBirths[String(workerPid)] ||
        this.engine.pidForBrain(brainId) !== workerPid)
      throw new Error("Disk-backed Mini needs its current measured Worker under the original allocation.");
  }

  private async reviewMiniPrimaryKvRuntime(brain: BrainDocument): Promise<WorkingMemoryResourcePlan | undefined> {
    const config = brain.config;
    const running = this.miniPrimaryKvRuntimes.get(brain.id);
    if (running && !this.usesMiniPrimaryKv(config))
      throw new Error("The disk-backed Mini configuration changed while loaded. Unload and review it again.");
    if (!this.usesMiniPrimaryKv(config)) return undefined;
    if (brain.readiness.state !== "ready") throw new Error("Finish Mini initialization before reviewing an inference KV Load.");
    if (!this.resourcePlanner || !this.sharedResources || !this.engine.independentBrainWorkers)
      throw new Error("Disk-backed Mini Load requires its private Main planner and managed CPU Worker.");
    if (running) {
      const grant = this.sharedResources.status().activeRuntimeBudgets.find(row => row.brainId === brain.id);
      if (this.engine.pidForBrain(brain.id) !== running.workerPid || this.sharedResources.activeRuntimeEpoch(brain.id) !== running.ramEpoch ||
          grant?.budgetBytes !== running.ramBudgetBytes ||
          config.contextWindowTokens !== running.plan.context.selectedTokens ||
          (config.contextOffloadBudgetBytes ?? 0) !== (running.plan.context.evidence.contextOffloadBudgetBytes ?? 0) ||
          config.storagePoolBytes !== running.plan.resources.sharedStoragePoolBytes ||
          config.nativeArchitecture?.sha256 !== running.plan.nativeArchitecture?.sha256)
        throw new Error("The disk-backed Mini lost its exact running allocation. Unload and review it again.");
      return running.plan;
    }
    return this.resourcePlanner.planSavedMiniPrimaryKv({
      brainId: brain.id, mode: "manual", requestedItems: String(config.workingMemorySlots),
      requestedContextTokens: String(config.contextWindowTokens),
    }, { config, brainDirectory: this.repository.brainDirectory(brain.id), admissionScope: "existing-runtime", enforceContextFloor: false });
  }

  private async reviewConnectedMiniRuntime(brain: BrainDocument, selected?: NativeInstanceStatus,
    coldResourcePreview = false): Promise<SavedMiniConnectedRuntimePlan | undefined> {
    const version: unknown = brain.config.nativeArchitecture?.formatVersion;
    if (version !== 9) return undefined;
    if (!this.resourcePlanner || !this.sharedResources || !this.engine.independentBrainWorkers) {
      throw new Error("Connected Mini Load needs its existing private CPU resource planner and managed Worker.");
    }
    const retained = selected?.resume;
    if (retained && (selected.brainId !== brain.id || selected.connectedMini?.formatVersion !== 9 ||
        selected.resumeCompatibility?.compatible !== true ||
        retained.phase !== "native-text-token-boundary" && !isLocalNonEffectResumeFrontier(retained)))
      throw new Error("Connected Mini Load needs its exact compatible retained turn.");
    const proof = await this.resourcePlanner.planSavedMiniConnectedRuntime(this.repository.brainDirectory(brain.id), brain.id, brain.config,
      { ...(retained ? { resumeCheckpointId: retained.checkpointId } : {}),
        ...(coldResourcePreview ? { coldResourcePreview: true } : {}) });
    if (retained && (proof.resume?.checkpointId !== retained.checkpointId ||
        proof.selectedRootSha256 !== selected.connectedMini!.selectedRootSha256 || proof.architectureSha256 !== selected.connectedMini!.architectureSha256))
      throw new Error("The connected Mini checkpoint changed before its resource review.");
    if (!coldResourcePreview) this.connectedMiniReviews.set(proof.rcc, proof);
    return proof;
  }

  private async fitInstance(brainId: string, native: NativeInstanceStatus): Promise<InstanceLoadFit> {
    const brain = await this.repository.get(brainId);
    const blockers: string[] = [];
    if (native.resumeCompatibility?.compatible === false) blockers.push(native.resumeCompatibility.reason ?? "The saved turn is incompatible with this exact runtime.");
    if (brain.readiness.state !== "ready") blockers.push("Finish or resume initial learning before loading this instance for chat.");
    const minimumContextTokens = native.minimumContextTokens;
    if (!Number.isSafeInteger(minimumContextTokens) || minimumContextTokens < 0) throw new Error("Native active-context occupancy is unavailable.");
    if (brain.config.contextWindowTokens < minimumContextTokens) blockers.push(`The paused execution uses ${minimumContextTokens.toLocaleString()} context tokens; the selected context cannot be lower.`);
    if (native.connectedMini && native.resume && native.resumeCompatibility?.compatible !== true)
      return { brainId, checkedAt: new Date().toISOString(), allowed: false, minimumContextTokens,
        blockers: blockers.length ? blockers : ["The saved Connected Mini cursor has not passed its exact runtime compatibility check."] };
    if (brain.readiness.state !== "ready" && this.usesMiniPrimaryKv(brain.config))
      return { brainId, checkedAt: new Date().toISOString(), allowed: false, minimumContextTokens, blockers };
    const connected = await this.reviewConnectedMiniRuntime(brain, native);
    if (connected && (!native.connectedMini || native.connectedMini.architectureSha256 !== connected.architectureSha256 ||
        native.connectedMini.selectedRootSha256 !== connected.selectedRootSha256)) {
      blockers.push("The saved Connected Mini changed during inspection; review Load again.");
    }
    if (connected && !connected.eligible) blockers.push(...connected.blockers);
    const plan = connected?.rcc ?? await this.reviewMiniPrimaryKvRuntime(brain) ?? (this.resourcePlanner ? await this.resourcePlanner.plan({ brainId, mode: "manual",
      requestedItems: String(brain.config.workingMemorySlots), requestedContextTokens: String(brain.config.contextWindowTokens),
      systemRamMode: brain.config.systemRamMode, systemRamSharePercent: brain.config.systemRamSharePercent,
      deviceResources: brain.config.deviceResources }, { config: brain.config, brainDirectory: this.repository.brainDirectory(brainId),
      admissionScope: "existing-runtime", enforceContextFloor: false }) : undefined);
    if (!connected && plan && !plan.allowed) blockers.push(...plan.blockers);
    return { brainId, checkedAt: new Date().toISOString(), allowed: blockers.length === 0, minimumContextTokens, blockers, ...(plan ? { plan } : {}) };
  }
  private async suspendInstanceRuntime(brainId: string, report: (waiting: InstanceLifecycleState["waitingFor"]) => void): Promise<NativeInstanceStatus> {
    this.engine.holdInstanceDispatch?.(brainId);
    // Stop scheduling optional work. In-flight work retains its promise and
    // finishes at its own safe boundary; no cancellation authority is used.
    for (const timers of [this.chatSlowLearningTimers, this.actionEvidenceRetries, this.nativeImaginationAckRetries]) {
      const timer = timers.get(brainId); if (timer) { clearTimeout(timer); timers.delete(brainId); }
    }
    for (const turn of this.liveChatTurns.values()) {
      if (turn.brainId !== brainId || !turn.chatDispatched || turn.outputEnded) continue;
      const turnId = turn.turnId, key = chatTurnKey(brainId, turnId);
      let ready!: () => void; const boundary = new Promise<void>((resolve) => { ready = resolve; });
      this.suspendedTurnWaiters.set(key, ready);
      try {
        const acknowledgement = await this.engine.suspendChat(brainId, turnId);
        if (acknowledgement.waitingFor) report(acknowledgement.waitingFor);
        if (acknowledgement.requested) await boundary;
      } finally { this.suspendedTurnWaiters.delete(key); }
    }
    const replacement = this.nativeEvolutionReplacements.get(brainId);
    const ownsReplacement = replacement?.writer && this.repository.nativeEvolutionWriterHeld(replacement.writer, brainId);
    const miniReturn = this.connectedMiniReturnReplacements.get(brainId);
    const miniFactor = this.miniFactorReplacements.get(brainId);
    if (ownsReplacement) await replacement.requireCurrent();
    await miniReturn?.requireCurrent();
    await miniFactor?.requireCurrent();
    for (const boundary of this.instanceSuspendBoundaries) await boundary(brainId, report, ownsReplacement ? replacement.token : miniReturn?.token ?? miniFactor?.token);
    await Promise.all([this.chatSlowLearning.get(brainId), this.actionEvidenceDrains.get(brainId),
      this.nativeImaginationAcknowledgements.get(brainId)].filter(Boolean));
    const suspend = async (): Promise<NativeInstanceStatus> => {
      if (ownsReplacement) await replacement.requireCurrent();
      await miniReturn?.requireCurrent();
      await miniFactor?.requireCurrent();
      const native = await this.inspectNativeInstance(brainId);
      if (miniReturn && (!native.learnedRuntimeResident || native.connectedMini?.selectedRootSha256 !== miniReturn.rootSha256 ||
          native.connectedMini.architectureSha256 !== miniReturn.architectureSha256 || native.resume || native.inheritedExecutions?.pending))
        throw new Error("Connected Mini learned return lost its reviewed idle parent before unloading.");
      const expected = ownsReplacement ? nativeEvolutionSelectionCustody(replacement.selection) : undefined;
      return this.engine.request<NativeInstanceStatus>("suspend_instance", { brainId, storagePath: this.repository.brainDirectory(brainId),
        ...(miniFactor ? miniFactor.selected.format === "omni-mini-connected-nap-install-selection"
          ? { miniConnectedNapInstallSelection: miniFactor.selected }
          : miniFactor.selected.format === "omni-mini-connected-factor-install-selection"
            ? { miniConnectedFactorInstallSelection: miniFactor.selected } : { miniFactorInstallSelection: miniFactor.selected } : {}),
        ...(native.connectedMini && !expected && !native.learnedRuntimeResident && !this.engine.pidForBrain(brainId)
          ? { expectedMiniSelectedRootSha256: native.connectedMini.selectedRootSha256 } : {}),
        ...(expected ? { nativeEvolutionBoundary: { format: "omni-ultra-evolution-suspend-request", version: 1,
          brainId, candidateId: replacement!.selection.candidateId, operation: replacement!.selection.operation,
          operationId: replacement!.token.operationId, beforeStateChecksum: expected.beforeStateChecksum,
          beforeParameterChecksum: expected.beforeParameterChecksum, priorMetadataSha256: expected.currentMetadataSha256 } } : {}),
        pendingInheritedObservations: (native.inheritedExecutions?.entries ?? []).filter(entry => ["queued", "suspended"].includes(entry.status))
          .map(entry => ({ executionId: entry.id, observations: [...(this.suspendedObservations.get(chatTurnKey(brainId, entry.turnId))?.values() ?? [])] }))
          .filter(entry => entry.observations.length > 0),
        ...(native.resume ? { expectedCheckpointId: native.resume.checkpointId,
          pendingObservations: [...(this.suspendedObservations.get(chatTurnKey(brainId, native.resume.turnId))?.values() ?? [])] } : {}) }, ENGINE_REQUEST_NO_DEADLINE);
    };
    const result = ownsReplacement ? await this.repository.runNativeEvolutionWriter(replacement.writer!, brainId, suspend)
      : await withBrainWrite(this.repository, brainId, suspend);
    if (result.unloaded === true && !result.learnedRuntimeResident) {
      const replacement = this.nativeEvolutionReplacements.get(brainId);
      if (replacement) {
        let current = true;
        try { this.instanceLifecycle.requireRuntimeReplacement(replacement.token); } catch { current = false; }
        if (current) {
          const expected = nativeEvolutionSelectionCustody(replacement.selection);
          const boundary = objectRecord((result as NativeInstanceStatus & { nativeEvolutionBoundary?: unknown }).nativeEvolutionBoundary);
          if (this.engine.pidForBrain(brainId) !== replacement.pid || this.sharedResources?.activeRuntimeEpoch(brainId) !== replacement.epoch ||
              !boundary || boundary.format !== "omni-ultra-evolution-suspend-boundary" || boundary.version !== 1 ||
              boundary.brainId !== brainId || boundary.operationId !== replacement.token.operationId ||
              boundary.candidateId !== replacement.selection.candidateId || boundary.operation !== replacement.selection.operation ||
              boundary.beforeStateChecksum !== expected.beforeStateChecksum || boundary.beforeParameterChecksum !== expected.beforeParameterChecksum ||
              boundary.priorMetadataSha256 !== expected.currentMetadataSha256 || typeof boundary.savedMetadataSha256 !== "string" ||
              !/^[a-f0-9]{64}$/.test(boundary.savedMetadataSha256)) {
            throw new Error("Native replacement did not receive its exact pre-pause source/owner/epoch acknowledgement; no model will be restarted.");
          }
          this.instanceLifecycle.acknowledgeReplacementRelease(replacement.token, result);
          replacement.released = true; replacement.boundary = boundary;
        }
      }
      if (miniReturn) {
        this.instanceLifecycle.requireRuntimeReplacement(miniReturn.token);
        if (this.engine.pidForBrain(brainId) !== miniReturn.pid || this.sharedResources?.activeRuntimeEpoch(brainId) !== miniReturn.epoch ||
            result.connectedMini?.selectedRootSha256 !== miniReturn.rootSha256 || result.connectedMini.architectureSha256 !== miniReturn.architectureSha256)
          throw new Error("Connected Mini learned return did not receive its actual reviewed owner unload acknowledgement.");
        this.instanceLifecycle.acknowledgeReplacementRelease(miniReturn.token, result);
      }
      if (miniFactor) {
        this.instanceLifecycle.requireRuntimeReplacement(miniFactor.token);
        if (this.engine.pidForBrain(brainId) !== miniFactor.pid || this.sharedResources?.activeRuntimeEpoch(brainId) !== miniFactor.epoch)
          throw new Error("Mini factor suspension lost the original Worker and RCC ownership.");
        if (miniFactor.selected.format === "omni-mini-connected-nap-install-selection")
          requireMiniNapSuspension((result as NativeInstanceStatus & { miniConnectedNapBoundary?: unknown }).miniConnectedNapBoundary, miniFactor.selected, miniFactor.pid);
        else if (miniFactor.selected.format === "omni-mini-connected-factor-install-selection")
          requireMiniNapSuspension((result as NativeInstanceStatus & { miniConnectedFactorBoundary?: unknown }).miniConnectedFactorBoundary, miniFactor.selected, miniFactor.pid);
        else requireMiniFactorSuspension((result as NativeInstanceStatus & { miniFactorBoundary?: unknown }).miniFactorBoundary, miniFactor.selected, miniFactor.pid);
        this.instanceLifecycle.acknowledgeReplacementRelease(miniFactor.token, result);
        miniFactor.released = true;
      }
      // Closing a view never reaches here. Explicit Unload first preserves the
      // native frontier, then retires only this brain's now-empty worker.
      if (this.engine.independentBrainWorkers) await this.engine.stopBrain(brainId);
      this.sharedResources?.releaseActiveRuntime(brainId);
      for (const boundary of this.instanceUnloadBoundaries) boundary(brainId);
    }
    return result;
  }
  private fullMergeCoordinator?: FullBrainMergeCoordinator;
  private readonly miniFullMergeStages = new WeakMap<FullMergeAssemblyInput, {
    prepared: PreparedMiniFullMerge; selection: SharedRamSelection; rootSha256: string;
  }>();
  private readonly fullMergeReviewGuard = new AsyncLocalStorage<() => Promise<void>>();
  private readonly fullMergeOperations = new Map<string, Promise<FullMergeProgress>>();
  private readonly fullMergeSignals = new Map<string, AbortController>();
  private readonly fullMergeCancelling = new Set<string>();
  private readonly fullMergeListeners = new Set<(progress: FullMergeProgress) => void>();
  private fullMergeAccessInitializer?: (brainId: string) => Promise<void>;
  private fullMergePluginInitializer?: (brainId: string, parentBrainIds: readonly string[]) => Promise<void>;
  private fullMergePluginRemover?: (brainId: string) => Promise<void>;

  /** Install the account/catalog boundary; tests may inject an isolated registry. */
  configureFullMergeAccess(initializer: (brainId: string) => Promise<void>): void {
    this.fullMergeAccessInitializer = initializer;
  }

  configureFullMergePlugins(
    initializer: (brainId: string, parentBrainIds: readonly string[]) => Promise<void>,
    remover: (brainId: string) => Promise<void>
  ): void {
    this.fullMergePluginInitializer = initializer;
    this.fullMergePluginRemover = remover;
  }

  onFullMerge(listener: (progress: FullMergeProgress) => void): () => void {
    this.fullMergeListeners.add(listener);
    return () => { this.fullMergeListeners.delete(listener); };
  }

  private async assembleMiniFullMerge(input: FullMergeAssemblyInput): Promise<void> {
    const planner = this.resourcePlanner, registry = this.sharedResources, id = input.targetBrainId;
    if (!planner || !registry || !this.engine.independentBrainWorkers) {
      throw new Error("Mini merge requires the existing managed CPU resource planner and separate Worker.");
    }
    await mkdir(join(input.targetDirectory, "engine"), { recursive: true });
    const prepared = await prepareMiniFullMerge(input, planner);
    const admission = connectedMiniRuntimeRamAdmission({ rcc: prepared.plan, ramPreference: prepared.ramPreference,
      requiredCurrentRamBytes: prepared.minimumRamGrantBytes });
    const minimum = admission.minimumBytes;
    this.engine.prepareBrainOwner(id);
    const selection = await registry.admitRuntime(id, prepared.config.storagePoolBytes, admission.maximumBytes, {
      mode: admission.mode, physicalCeilingBytes: prepared.plan.resources.safeRamPoolBytes,
      availableRamBytes: prepared.plan.resources.availableSafeRamBytes, minimumAdditionalBytes: minimum,
      minimumBudgetBytes: minimum, demandBytes: Math.max(minimum, admission.demandBytes)
    }, () => input.signal?.throwIfAborted());
    try {
      await requirePreparedMiniFullMerge(input, prepared);
      if (prepared.spillPoolSelectionId) this.claimSpillPoolSelection(prepared.spillPoolSelectionId, id,
        prepared.config.deviceResources?.storageDirectories ?? []);
      const receipt = objectRecord(await this.engine.request<unknown>("full_merge_assemble", {
        brainId: id, storagePath: prepared.storageDirectory,
        parents: prepared.parents.map(({ brainId, enginePath, generationSha256 }) => ({ brainId, enginePath, generationSha256 })),
        config: { architectureChoice: "mini" }, streamId: input.request.operationId
      }, ENGINE_REQUEST_NO_DEADLINE, input.signal, "foreground", {
        requestId: randomUUID(), owner: "system", brainId: id, label: "Assembling original Mini regions",
        beforeMiniConnectedMerge: wire => publishMiniConnectedMergeHandoff(input, prepared, registry, wire)
      }));
      const selected = await readSavedMiniConnectedSource(input.targetDirectory, id, { signal: input.signal, admit: input.admit });
      requirePreparedMiniFullMergeSelection(prepared, selected);
      if (receipt?.format !== "omni-mini-connected-assembly" || receipt.formatVersion !== 1 || receipt.brainId !== id ||
          receipt.architectureVersion !== 9 || receipt.architectureSha256 !== selected.descriptor.sha256 ||
          receipt.selectedRootSha256 !== selected.selectedRootSha256 || receipt.regionCount !== prepared.regions.length) {
        throw new Error("Mini merge did not acknowledge its exact selected staged graph.");
      }
      await adoptFullMergeHostState(input, (sha) => join(this.repository.root, ".blobs", sha));
      await adoptFullMergeActionEvidence(input);
      await adoptFullMergeLearningWorkspace(input);
      await adoptFullMergeMcpApps(input);
      await this.repository.createMergedDocument(input, prepared.config);
      await this.fullMergePluginInitializer?.(id, input.parents.map(parent => parent.brainId));
      this.miniFullMergeStages.set(input, { prepared, selection, rootSha256: selected.selectedRootSha256 });
    } catch (error) {
      await this.engine.stopBrain(id);
      registry.rollbackSelection(selection);
      throw error;
    }
  }

  private async verifyMiniFullMerge(input: FullMergeAssemblyInput): Promise<void> {
    const stage = this.miniFullMergeStages.get(input), registry = this.sharedResources, id = input.targetBrainId;
    if (!stage || !registry) throw new Error("Mini merge verification lost the original assembled stage and CPU grant.");
    try {
      await requirePreparedMiniFullMerge(input, stage.prepared);
      const receipt = objectRecord(await this.engine.request<unknown>("full_merge_verify", {
        brainId: id, storagePath: stage.prepared.storageDirectory
      }, ENGINE_REQUEST_NO_DEADLINE, input.signal, "foreground", {
        requestId: randomUUID(), owner: "system", brainId: id, label: "Reopening and verifying the connected Mini",
        beforeMiniConnectedMerge: wire => publishMiniConnectedMergeHandoff(input, stage.prepared, registry, wire)
      }));
      const selected = await readSavedMiniConnectedSource(input.targetDirectory, id, { signal: input.signal, admit: input.admit });
      if (receipt?.format !== "omni-mini-connected-assembly" || receipt.brainId !== id || receipt.architectureVersion !== 9 ||
          receipt.architectureSha256 !== selected.descriptor.sha256 || receipt.selectedRootSha256 !== stage.rootSha256 ||
          selected.selectedRootSha256 !== stage.rootSha256 || receipt.exactNativeReopen !== true) {
        throw new Error("The Worker did not reopen the same connected Mini before publication.");
      }
      const birth = await readWholeBrainCatalogMetadata(join(input.targetDirectory, "engine", "mini-connected-origin.json"),
        { signal: input.signal, admit: input.admit });
      if (sha256(birth.raw) !== stage.rootSha256) throw new Error("The verified connected Mini lost its exact immutable birth Root.");
    } finally {
      await this.engine.stopBrain(id);
      registry.rollbackSelection(stage.selection);
      this.miniFullMergeStages.delete(input);
    }
  }

  private fullMerges(): FullBrainMergeCoordinator {
    if (this.fullMergeCoordinator) return this.fullMergeCoordinator;
    this.fullMergeCoordinator = new FullBrainMergeCoordinator(this.repository.root, {
      withParentsFrozen: async (ids, action, signal, existingSeals) => {
        await this.fullMergeReviewGuard.getStore()?.();
        const architecture = await requireLiveFullMergeArchitecture(this.repository.root, ids, undefined,
          { signal, admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) });
        const previouslyPaused = new Set(ids.filter((id) => this.pausedChatLearning.has(id)));
        for (const id of ids) {
          this.pausedChatLearning.add(id);
          const timer = this.chatSlowLearningTimers.get(id);
          if (timer) { clearTimeout(timer); this.chatSlowLearningTimers.delete(id); }
        }
        try {
          await Promise.all(ids.map(id => this.engine.claimForeground?.(id)));
          await Promise.all(ids.flatMap((id) => [this.chatSlowLearning.get(id), this.actionEvidenceDrains.get(id)])
            .filter((operation): operation is Promise<void> => Boolean(operation)).map((operation) => operation.catch(() => undefined)));
          for (const id of ids) {
            signal?.throwIfAborted();
            if (architecture === "mini") {
              await this.repository.assertUnlearningSnapshotAllowed(id);
              const native = await this.engine.instanceStatus(id, this.repository.brainDirectory(id));
              if (native.resume) throw new Error("Finish the parent Mini's saved turn before creating its connected merge.");
              if (!native.learnedRuntimeResident && ![...this.liveChatTurns.values()].some(turn => turn.brainId === id)) continue;
            }
            if (existingSeals?.length) {
              // A resumed merge already owns immutable sealed parents. Merely
              // reading its host document through get() may migrate it.
              const native = await this.engine.instanceStatus(id, this.repository.brainDirectory(id));
              if (native.learnedRuntimeResident || [...this.liveChatTurns.values()].some((turn) => turn.brainId === id)) {
                throw new Error("A sealed parent acquired new active work; resume cannot silently replace its frozen generation.");
              }
            } else {
              const suspended = await this.unloadInstance(id);
              if (suspended.learnedRuntimeResident || !["unloaded", "suspended"].includes(suspended.phase)) {
                throw new Error("Parent freeze waits for an acknowledged native checkpoint boundary.");
              }
              await this.detachInstanceHostContinuations(id);
            }
          }
          return await withBrainWrite(this.repository, [...ids].sort(), async () => {
            for (const id of ids) {
              signal?.throwIfAborted();
              // A Mini parent is immutable through the whole merge. get()
              // hydrates and can rewrite even an equivalent display ledger.
              const brain = architecture === "mini"
                ? objectRecord((await readWholeBrainCatalogMetadata(join(this.repository.brainDirectory(id), "brain.json"),
                    { signal, admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) })).value)
                : existingSeals?.length
                  ? JSON.parse(await readFile(join(this.repository.brainDirectory(id), "brain.json"), "utf8")) as BrainDocument
                  : await this.repository.get(id);
              if (brain?.id !== id || objectRecord(brain.readiness)?.state !== "ready") {
                throw new Error("Finish or resume the parent's initial learning before merging.");
              }
            }
            await this.fullMergeReviewGuard.getStore()?.();
            await requireLiveFullMergeArchitecture(this.repository.root, ids, undefined,
              { signal, admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) });
            return action();
          }, signal);
        } finally {
          for (const id of ids) if (!previouslyPaused.has(id)) this.pausedChatLearning.delete(id);
        }
      },
      sealParent: async (id, signal) => {
        const root = this.repository.brainDirectory(id);
        const brain = JSON.parse(await readFile(join(root, "brain.json"), "utf8")) as BrainDocument;
        const native = JSON.parse(await readFile(join(root, "engine", "brain.json"), "utf8"));
        if (brain.config.architectureChoice === "mini" && brain.config.nativeArchitecture?.formatVersion === 8)
          assertSoloMiniFullMergeParent(native, "Full merge parent");
        else if (brain.config.architectureChoice === "mini" && brain.config.nativeArchitecture?.formatVersion === 9) {
          if (native.format !== "omni-mini-connected-engine" || native.formatVersion !== 1 || native.connectedExecution !== undefined ||
              native.architectureSha256 !== brain.config.nativeArchitecture.sha256) throw new Error("Full merge parent must be an exact quiet saved Connected Mini.");
        }
        else assertNativeOmniEngineState(native, "Full merge parent");
        if (native.brain_id !== id || brain.id !== id) throw new Error("Parent host/native identity changed.");
        if (native.connected_regions) await verifyConnectedNativeOrigin(join(root, "engine"), id, { allowAncestralIdentity: true });
        return sealFullMergeParent(root, brain, signal,
          async (bytes) => { await requireDiskWrite(this.repository.root, { operationWriteBytes: bytes }); },
          (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose));
      },
      validateSettings: async (config) => {
        if (mergeCanonical(this.repository.prepareConfig(config)) !== mergeCanonical(config)) {
          throw new Error("Review a complete valid destination configuration; settings cannot change during merge.");
        }
        this.sharedResources?.requireSynchronized();
        await requireDiskWrite(this.repository.root, { operationWriteBytes: 4096 });
      },
      reserve: async (bytes) => { await requireDiskWrite(this.repository.root, { operationWriteBytes: bytes }); },
      admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose),
      assemble: async (input) => {
        validateFullMergeReview(input.request as FullMergeStartRequest);
        const architecture = await requireFullMergeAssemblyArchitecture(input);
        if (!this.fullMergeAccessInitializer) throw new Error("The destination-local access registry is unavailable.");
        // Install an explicit disabled MCP record before publication. Neither
        // prior-instance defaults nor parent credentials can bind this identity.
        await this.fullMergeAccessInitializer(input.targetBrainId);
        if (architecture === "mini") return this.assembleMiniFullMerge(input);
        if (input.request.spillPoolSelectionId) this.claimSpillPoolSelection(input.request.spillPoolSelectionId,
          input.targetBrainId, input.request.config.deviceResources?.storageDirectories ?? []);
        const ultra = input.request.hardwareTier === "ultra-workstation";
        if (ultra && (!this.resourcePlanner || !this.sharedResources)) throw new Error("Native26 merge needs the actual main resource planner and shared per-brain resource owner.");
        const prepared = ultra ? await prepareUltraFullMerge(input, this.resourcePlanner!) : undefined;
        const effectiveConfig = prepared?.config ?? input.request.config;
        let resourceSelection: SharedRamSelection | undefined;
        if (prepared) {
          this.engine.prepareBrainOwner(input.targetBrainId);
          resourceSelection = await this.admitRuntimePlan(input.targetBrainId, effectiveConfig, prepared.plan);
        } else if (this.resourcePlanner) {
          const config = input.request.config;
          const envelope = await this.resourcePlanner.reviewedRamEnvelope(config, input.request.hardwareTier);
          // This selects only the reviewed RAM envelope. A generic stack's
          // estimated fit is not evidence about the connected regional graph;
          // native construction admits its actual owners and backing bytes.
          this.engine.prepareBrainOwner(input.targetBrainId);
          if (this.engine.independentBrainWorkers) {
            await this.sharedResources?.admitRuntime(input.targetBrainId, config.storagePoolBytes, envelope.systemRamBudgetBytes, {
              mode: envelope.systemRamMode, physicalCeilingBytes: envelope.safeRamPoolBytes,
              availableRamBytes: envelope.availableSafeRamBytes, minimumAdditionalBytes: 0,
              // Native connected assembly admits the exact region set. A
              // generic dense-model estimate is not a proof about that graph.
              minimumBudgetBytes: 0, demandBytes: envelope.systemRamBudgetBytes
            });
          } else this.sharedResources?.selectActiveRuntime(input.targetBrainId, config.storagePoolBytes, envelope.systemRamBudgetBytes);
        }
        const parents = prepared ? [...prepared.parents] : [];
        if (!prepared) for (const parent of input.parents) {
          const root = await input.materializeParent(parent.brainId);
          parents.push({ brainId: parent.brainId, generationSha256: parent.generationSha256,
            enginePath: relative(input.targetDirectory, join(root, "engine")).split(sep).join("/") });
        }
        try {
          if (prepared) await requirePreparedUltraFullMerge(input, prepared);
          const receipt = objectRecord(await this.engine.request<unknown>("full_merge_assemble", {
            brainId: input.targetBrainId, storagePath: input.targetDirectory, parents,
            config: { ...effectiveConfig, hardwareTier: input.request.hardwareTier }, streamId: input.request.operationId
          }, ENGINE_REQUEST_NO_DEADLINE, input.signal, "foreground", {
            requestId: input.request.operationId, owner: "system", brainId: input.targetBrainId, label: "Assembling complete native parents"
          }));
          if (receipt?.format !== "omni-full-native-assembly" || receipt.formatVersion !== 1 || receipt.brainId !== input.targetBrainId ||
            !/^[a-f0-9]{64}$/.test(String(receipt.descriptorSha256)) || objectRecord(receipt.origin)?.initialCurriculumRerun !== false) {
            throw new Error("The native worker did not acknowledge the assembled merged origin.");
          }
          if (prepared && (receipt.nativeFormat !== "ultra26" || validateUltraConnectedNativeArchitectureDescriptor(receipt.nativeArchitecture).sha256 !== effectiveConfig.nativeArchitecture?.sha256)) {
            throw new Error("The native worker assembled a different preserved native26 source/descriptor boundary.");
          }
          await adoptFullMergeHostState(input, (sha) => join(this.repository.root, ".blobs", sha));
          await adoptFullMergeActionEvidence(input);
          await adoptFullMergeLearningWorkspace(input);
          await adoptFullMergeMcpApps(input);
          await this.repository.createMergedDocument(input, prepared?.config);
          await this.fullMergePluginInitializer?.(
            input.targetBrainId,
            input.parents.map((parent) => parent.brainId)
          );
        } catch (error) {
          if (resourceSelection) {
            // An incomplete native attempt retains its source/target evidence.
            // Its allocation cannot be withdrawn before that owner stops.
            if (this.engine.independentBrainWorkers) await this.engine.stopBrain(input.targetBrainId);
            this.sharedResources?.rollbackSelection(resourceSelection);
          }
          throw error;
        }
      },
      verify: async (input) => {
        if (input.request.config.architectureChoice === "mini") return this.verifyMiniFullMerge(input);
        const receipt = objectRecord(await this.engine.request<unknown>("full_merge_verify", {
          brainId: input.targetBrainId, storagePath: input.targetDirectory
        }, ENGINE_REQUEST_NO_DEADLINE, input.signal, "foreground", {
          requestId: randomUUID(), owner: "system", brainId: input.targetBrainId, label: "Reloading and verifying the merged native instance"
        }));
        const marker = await verifyConnectedNativeOrigin(join(input.targetDirectory, "engine"), input.targetBrainId, { signal: input.signal, admit: input.admit });
        if (receipt?.brainId !== input.targetBrainId || receipt.verified !== true || receipt.descriptorSha256 !== marker.descriptorSha256) {
          throw new Error("The native merge reload did not verify the same connected origin.");
        }
        if (input.request.hardwareTier === "ultra-workstation" && receipt.nativeFormat !== "ultra26") throw new Error("The native merge verifier returned a legacy rather than native26 acknowledgment.");
      },
      onProgress: (progress) => {
        for (const listener of this.fullMergeListeners) { try { listener(structuredClone(progress)); } catch { /* UI listeners cannot undo a commit. */ } }
      }
    });
    return this.fullMergeCoordinator;
  }

  private runFullMerge(operationId: string, operation: (signal: AbortSignal) => Promise<FullMergeProgress>): Promise<FullMergeProgress> {
    this.requireRuntimeAdmissionOpen();
    if (this.fullMergeOperations.has(operationId) || this.fullMergeCancelling.has(operationId)) throw new Error("This full merge is already running or stopping.");
    const controller = new AbortController();
    this.fullMergeSignals.set(operationId, controller);
    const promise = Promise.resolve().then(() => operation(controller.signal)).then(async (result) => {
      if (result.state === "complete") {
        const brain = await this.repository.get(result.targetBrainId);
        this.sharedResources?.observeSaved(result.targetBrainId, brain.config.storagePoolBytes);
      }
      return result;
    }).finally(() => { this.fullMergeOperations.delete(operationId); this.fullMergeSignals.delete(operationId); });
    this.fullMergeOperations.set(operationId, promise);
    return promise;
  }

  startFullMerge(request: FullMergeStartRequest, reviewedParents?: () => Promise<void>): Promise<FullMergeProgress> {
    validateFullMergeReview(request);
    const start = () => this.runFullMerge(request.operationId, (signal) => this.fullMerges().start(request, signal));
    return reviewedParents ? this.fullMergeReviewGuard.run(reviewedParents, start) : start();
  }
  resumeFullMerge(operationId: string): Promise<FullMergeProgress> {
    return this.runFullMerge(operationId, (signal) => this.fullMerges().resume(operationId, signal));
  }
  listFullMerges(): Promise<FullMergeProgress[]> { return this.fullMerges().list(); }
  fullMergeStatus(operationId: string): Promise<FullMergeProgress> { return this.fullMerges().status(operationId); }
  async pauseFullMerge(operationId: string): Promise<FullMergeProgress> {
    this.fullMergeSignals.get(operationId)?.abort(new Error("Full merge paused by user."));
    this.fullMerges().pause(operationId);
    await this.fullMergeOperations.get(operationId)?.catch(() => undefined);
    return this.fullMerges().status(operationId);
  }
  async cancelFullMerge(operationId: string): Promise<FullMergeProgress> {
    if (this.fullMergeCancelling.has(operationId)) throw new Error("This full merge is already stopping.");
    this.fullMergeCancelling.add(operationId);
    try {
      await this.pauseFullMerge(operationId);
      const paused = await this.fullMerges().status(operationId);
      if (paused.state === "complete") throw new Error("A completed merged brain cannot be cancelled; its saved result is preserved.");
      // The unpublished destination is the only mutable worker involved here.
      // Confirm its reader has stopped before removing any of its backing files.
      if (this.engine.independentBrainWorkers) await this.engine.stopBrain(paused.targetBrainId);
      await this.fullMerges().cancel(operationId);
      const result = await this.fullMerges().status(operationId);
      await this.fullMergePluginRemover?.(result.targetBrainId).catch((error) =>
        console.warn("Cancelled full-merge plugin custody cleanup is pending:", error)
      );
      this.sharedResources?.observeRemoved(result.targetBrainId);
      return result;
    } finally { this.fullMergeCancelling.delete(operationId); }
  }
  fullMergeHistory(brainId: string, after?: number, limit?: number) {
    return fullMergeHistory(this.repository.brainDirectory(brainId), brainId, after, limit);
  }

  async fullMergePendingIngestions(brainId: string): Promise<FullMergePendingIngestion[]> {
    await this.repository.get(brainId);
    const metadata = await committedEngineMetadata(this.repository.brainDirectory(brainId));
    const queue = metadata?.connected_pending_ingestions;
    if (!Array.isArray(queue)) return [];
    return queue.map((value) => {
      const item = objectRecord(value), checkpoint = objectRecord(item?.destinationCheckpoint ?? item?.checkpoint);
      if (!item || !checkpoint || !/^[a-f0-9]{64}$/.test(String(item.id)) || !["queued", "active", "complete"].includes(String(item.status))) throw new Error("Invalid merged source queue.");
      return { id: String(item.id), status: item.status as FullMergePendingIngestion["status"], parentId: String(item.parentId),
        sourceNameSha256: String(checkpoint.sourceNameHash), contentSha256: String(checkpoint.contentHash),
        committedRecords: Number(checkpoint.committedRecords), epoch: Number(checkpoint.epoch), policy: String(checkpoint.policy) };
    });
  }

  async resumeFullMergeIngestion(request: FullMergeResumeIngestionRequest, sourcePath: string, jobId: string,
    signal?: AbortSignal, onProgress?: (progress: number, message: string) => void): Promise<unknown> {
    if (!/^[a-f0-9]{64}$/.test(request.pendingId) || !request.sourceName || request.sourceName.includes("\0")) throw new Error("Invalid retained source selection.");
    await this.engine.claimForeground?.(request.brainId);
    return withBrainWrite(this.repository, request.brainId, async () => {
      await this.preflightStart(request.brainId);
      const brain = await this.repository.get(request.brainId);
      const storagePath = this.repository.brainDirectory(request.brainId);
      const activated = objectRecord(await this.engine.request<unknown>("full_merge_activate_ingestion", {
        brainId: request.brainId, storagePath, pendingId: request.pendingId, sourcePath, sourceName: request.sourceName
      }, ENGINE_REQUEST_NO_DEADLINE, signal));
      if (activated?.id !== request.pendingId || !["active", "complete"].includes(String(activated.state))) throw new Error("The worker did not acknowledge this retained source.");
      if (activated.state === "complete") return activated;
      const checkpoint = objectRecord(activated.checkpoint);
      if (!checkpoint || !/^[a-f0-9]{64}$/.test(String(checkpoint.transactionId))) throw new Error("The worker did not retain the original source transaction.");
      const listener = (event: EngineEvent): void => {
        if (event.type === "job-progress" && event.jobId === jobId && typeof event.progress === "number") onProgress?.(event.progress, event.message ?? "Resuming retained source");
      };
      this.engine.on("event", listener);
      try {
        const result = await this.engine.request<WorkerIngestResult>("ingest", {
          brainId: request.brainId, storagePath, config: brain.config, jobId, path: sourcePath, name: request.sourceName,
          kind: checkpoint.resolvedKind, policy: checkpoint.policy, epoch: checkpoint.epoch,
          contentHash: checkpoint.contentHash, transactionKey: checkpoint.transactionId, idempotencyKey: checkpoint.transactionId,
          allowReplay: true, committedSqliteSnapshot: checkpoint.resolvedKind === "sqlite"
        }, ENGINE_REQUEST_NO_DEADLINE, signal);
        const queue = await this.fullMergePendingIngestions(request.brainId);
        if (queue.find((item) => item.id === request.pendingId)?.status !== "complete") throw new Error("The retained source remains incomplete at its committed cursor.");
        synchronizeWorkerSummary(brain, result);
        await this.repository.save(brain);
        return { ...result, pendingId: request.pendingId, state: "complete" };
      } finally { this.engine.off("event", listener); }
    }, signal);
  }

  private readonly actionEvidenceStores = new Map<string, CompletedActionEvidenceStore>();
  private readonly actionEvidenceDrains = new Map<string, Promise<void>>();
  private readonly actionEvidenceRetries = new Map<string, NodeJS.Timeout>();
  private readonly nativeImaginationAcknowledgements = new Map<string, Promise<void>>();
  private readonly nativeImaginationAckRetries = new Map<string, NodeJS.Timeout>();
  private readonly nativeImaginationAckWakes = new Map<string, number>();
  private readonly nativeImaginationPending = new Set<string>();
  private completedActionLearningOwner?: string;
  private readonly completedActionLearningOwners = new Set<string>();
  private readonly runtimeWorkerEpochs = new Map<string, number>();
  private ownsCompletedActionLearning(brainId: string): boolean {
    return this.engine.independentBrainWorkers ? this.completedActionLearningOwners.has(brainId) : this.completedActionLearningOwner === brainId;
  }
  private webImageObservationValidator?: (brainId: string, turnId: string, value: unknown, signal?: AbortSignal) => Promise<WebImageSelection>;
  setWebImageObservationValidator(validate: NonNullable<BrainService["webImageObservationValidator"]>): void { this.webImageObservationValidator = validate; }
  readonly datasets: DatasetManifestStore;
  private pluginTrainingFormats?: PluginTrainingFormatResolver;
  private taskAttachmentService?: Pick<TaskAttachmentService,
    "bindToTurn" | "resolveForTurn" | "list" | "handlesForTurn"> &
    { listForTurn(brainId: string, turnId: string): Promise<TaskAttachmentVisibleReference[]> } &
    Partial<Pick<TaskContinuationAttachments, "projectMessage" | "hasContinuationScope" | "activateRetained" | "validateCurrentInput" | "activateInheritedResume" | "finishInheritedExecution" | "reviewedAccess" | "execute">>;
  private readonly externalToolSchemas = new Map<string, ExternalToolSchema>();
  private readonly chatSlowLearning = new Map<string, Promise<void>>();
  private readonly chatSlowLearningTimers = new Map<string, NodeJS.Timeout>();
  private readonly preferredExperienceLearning = new Map<string, Map<string, AdmittedExperienceLearningReceipt>>();
  private readonly experienceLearningListeners = new Set<(receipt: AdmittedExperienceLearningReceipt) => void>();

  onExperienceLearning(listener: (receipt: AdmittedExperienceLearningReceipt) => void): () => void {
    this.experienceLearningListeners.add(listener); return () => this.experienceLearningListeners.delete(listener);
  }

  /** Trusted main composition only; package code never receives this seam. */
  setPluginTrainingFormatResolver(resolver: PluginTrainingFormatResolver): void {
    this.pluginTrainingFormats = resolver;
  }

  /** Trusted main composition; handles remain main/native-owned and never become prompt text. */
  setTaskAttachmentService(service: Pick<TaskAttachmentService,
    "bindToTurn" | "resolveForTurn" | "list" | "handlesForTurn"> &
    { listForTurn(brainId: string, turnId: string): Promise<TaskAttachmentVisibleReference[]> } &
    Partial<Pick<TaskContinuationAttachments, "projectMessage" | "hasContinuationScope" | "activateRetained" | "validateCurrentInput" | "activateInheritedResume" | "finishInheritedExecution" | "reviewedAccess" | "execute">>): void {
    this.taskAttachmentService = service;
  }

  bindTaskAttachments(brainId: string, turnId: string, attachmentIds: readonly string[]): Promise<ChatTaskAttachmentResolved[]> {
    if (!this.taskAttachmentService) throw new Error("Task attachment service is unavailable.");
    return this.taskAttachmentService.bindToTurn(brainId, turnId, attachmentIds);
  }

  private async taskAttachmentHandles(brainId: string, turnId: string): Promise<ChatTaskAttachmentHandle[]> {
    if (!this.taskAttachmentService) return [];
    return (await this.taskAttachmentService.handlesForTurn(brainId, turnId))
      .sort((left, right) => left.createdAt.localeCompare(right.createdAt) || left.id.localeCompare(right.id));
  }

  private taskAttachmentMessage(
    message: ChatMessage,
    attachments: readonly ChatTaskAttachmentHandle[]
  ): ChatMessage {
    return this.taskAttachmentService?.projectMessage
      ? this.taskAttachmentService.projectMessage(message, attachments)
      : projectTaskAttachmentIds(message, attachments);
  }

  async teachSupplementaryCapabilities(brainId: string, pack: DeclaredCapabilityPack, signal: AbortSignal): Promise<NonNullable<LearningTask["capabilityPack"]>["receipt"]> {
    this.requireInstanceLoaded(brainId);
    return this.commitSupplementaryCapabilities(brainId, pack, signal, () => this.requireInstanceLoaded(brainId));
  }

  /**
   * Learn the separately versioned public manuals as ordinary attributable
   * text before first chat. This neither changes the frozen origin curriculum
   * nor supplies action targets, persona instructions, or fabricated outcomes.
   */
  async teachInitialDocumentation(
    brainId: string,
    suppliedPack: DocumentationCurriculumPack = declaredDocumentationCurriculumPack()
  ): Promise<DocumentationCurriculumReceipt> {
    const { BuildInitializationPlanStore } = await import("./buildInitializationPlan");
    const plans = new BuildInitializationPlanStore(this.repository);
    const plan = await plans.get(brainId);
    const brain = await this.repository.get(brainId);
    if (
      brain.readiness.state !== "initializing" ||
      !plan ||
      plan.phase !== "initial-learning" ||
      plan.tasks.some((task) => task.state !== "complete")
    ) {
      throw new Error(
        "Initial documentation learning requires this Build's completed, owned initial-learning plan."
      );
    }
    const expected = declaredDocumentationCurriculumPack();
    if (
      suppliedPack.format !== expected.format ||
      suppliedPack.version !== expected.version ||
      suppliedPack.id !== expected.id ||
      suppliedPack.sha256 !== expected.sha256 ||
      suppliedPack.hiddenPrompt !== false ||
      suppliedPack.behavioralPersona !== false ||
      suppliedPack.executedHostActions !== false ||
      suppliedPack.records.length !== expected.records.length ||
      suppliedPack.records.some((record, index) => {
        const reference = expected.records[index];
        return (
          !reference ||
          record.id !== reference.id ||
          record.contentSha256 !== reference.contentSha256 ||
          sha256(record.content) !== reference.contentSha256
        );
      })
    ) {
      throw new Error("The initial documentation curriculum declaration is invalid.");
    }

    // Explicit Build recovery, never a foreign foundation fallback. The
    // already committed native origin is loaded idempotently.
    await this.resumeFoundation(brainId, plan.foundation);
    return withBrainWrite(this.repository, brainId, async () => {
      const current = await this.repository.get(brainId);
      const currentPlan = await plans.get(brainId);
      if (
        current.readiness.state !== "initializing" ||
        !currentPlan ||
        currentPlan.phase !== "initial-learning" ||
        currentPlan.tasks.some((task) => task.state !== "complete")
      ) {
        throw new Error("The Build owner changed before initial documentation learning.");
      }
      const records: DocumentationCurriculumReceipt["records"] = [];
      for (const record of suppliedPack.records) {
        const prior = await this.repository.trainingSourceByContentHash(
          brainId,
          record.contentSha256
        );
        const learned = await this.learnStructuredExperienceUnlocked(brainId, {
          content: record.content,
          name: `${record.name} [${suppliedPack.id}]`,
          sourceLabel: `${suppliedPack.id}/${record.id}`,
          provenanceUrl: record.provenanceUrl,
          license: suppliedPack.license,
          licenseUrl: `${suppliedPack.repository}/blob/main/LICENSE.md`
        });
        if (
          learned.source.contentHash !== record.contentSha256 ||
          learned.source.rawTextRetained !== false ||
          learned.source.policy !== "pretrain"
        ) {
          throw new Error(
            `Documentation record ${record.id} did not commit its exact ordinary-learning receipt.`
          );
        }
        if (
          !prior &&
          learned.source.parametersChanged !== true &&
          (learned.source.learnedParameterSteps ?? 0) <= 0 &&
          learned.source.learnedSynapses <= 0 &&
          learned.source.learnedIdeas <= 0 &&
          learned.source.learnedConcepts <= 0
        ) {
          throw new Error(
            `Documentation record ${record.id} completed without a measured neural mutation.`
          );
        }
        records.push({
          id: record.id,
          contentSha256: record.contentSha256,
          trainingSourceId: learned.source.id,
          duplicate: Boolean(prior),
          parametersChanged: learned.source.parametersChanged === true,
          learnedParameterSteps: learned.source.learnedParameterSteps ?? 0
        });
      }
      const marker = `documentationPack=${suppliedPack.id}; version=${suppliedPack.version}; sha256=${suppliedPack.sha256}`;
      const persisted = await this.repository.get(brainId);
      if (!(persisted.journal ?? []).some((entry) => entry.detail === marker)) {
        persisted.journal = [
          ...(persisted.journal ?? []),
          {
            id: randomUUID(),
            createdAt: new Date().toISOString(),
            kind: "learning",
            summary: "Learned the versioned Omni Studio user documentation pack.",
            detail: marker
          }
        ];
        await this.repository.save(persisted);
      }
      return {
        format: "omni-documentation-curriculum-receipt",
        version: 1,
        packId: suppliedPack.id,
        packVersion: suppliedPack.version,
        packSha256: suppliedPack.sha256,
        complete: true,
        records
      };
    });
  }

  /** The explicit, still-initializing Build owner may teach before first chat. */
  async teachInitialCapabilities(brainId: string): Promise<NonNullable<LearningTask["capabilityPack"]>["receipt"]> {
    const { BuildInitializationPlanStore } = await import("./buildInitializationPlan");
    const plan = await new BuildInitializationPlanStore(this.repository).get(brainId);
    const brain = await this.repository.get(brainId);
    if (brain.readiness.state !== "initializing" || !plan || plan.phase !== "initial-learning" || plan.tasks.some(task => task.state !== "complete"))
      throw new Error("Initial tool teaching requires this Build's completed, owned initial-learning plan.");
    const format = brain.config.nativeArchitecture?.formatVersion;
    const [pack, ...supplements] = initialCapabilityCurriculumPacks(weightLessonFormat(format));
    if (!pack) throw new Error("Initial tool teaching has no declared source packs.");
    // Explicit Build recovery, not a generic allow_load bypass. Existing
    // committed origins are loaded idempotently; their curriculum is frozen.
    await this.resumeFoundation(brainId, plan.foundation);
    // The native duplicate path validates its saved receipt. A JSON boolean
    // alone cannot stand in for the real already-committed teaching phase.
    const authorize = async (): Promise<void> => {
      const current = await this.repository.get(brainId);
      if (current.readiness.state !== "initializing") throw new Error("The Build owner changed before initial tool teaching.");
    };
    const signal = new AbortController().signal;
    const receipt = await this.commitSupplementaryCapabilities(brainId, pack, signal, authorize);
    for (const supplement of supplements) {
      await this.commitSupplementaryCapabilities(brainId, supplement, signal, authorize);
    }
    return receipt;
  }

  async teachInitialNativeCurriculumReplay(brainId: string): Promise<NonNullable<LearningTask["capabilityPack"]>["receipt"]> {
    const { BuildInitializationPlanStore } = await import("./buildInitializationPlan");
    const plans = new BuildInitializationPlanStore(this.repository);
    const authorize = async (): Promise<void> => {
      const [brain, plan] = await Promise.all([this.repository.get(brainId), plans.get(brainId)]);
      if (brain.readiness.state !== "initializing" || !plan || plan.phase !== "initial-learning"
          || plan.tasks.some(task => task.state !== "complete")) {
        throw new Error("The exact built-in finishing replay requires this Build's completed, owned initial-learning plan.");
      }
    };
    await authorize();
    // The preceding documentation/capability steps already explicitly loaded
    // this Build. Reuse that owner; do not re-finalize its now-learned origin.
    const pack = declaredInitialNativeCurriculumReplay();
    const receipt = await this.commitSupplementaryCapabilities(brainId, pack, new AbortController().signal, authorize);
    validateInitialNativeCurriculumReplayReceipt(receipt!, pack);
    return receipt;
  }

  private async commitSupplementaryCapabilities(brainId: string, pack: DeclaredCapabilityPack | InitialNativeCurriculumReplayPack, signal: AbortSignal,
    authorize: () => void | Promise<void>): Promise<NonNullable<LearningTask["capabilityPack"]>["receipt"]> {
    return withBrainWrite(this.repository, brainId, async () => {
      await authorize(); signal.throwIfAborted();
      const result = await this.engine.request<{ brainId: string; committed: boolean; capabilityPack: NonNullable<NonNullable<LearningTask["capabilityPack"]>["receipt"]> }>(
        "learn_capability_pack", { brainId, pack, storagePath: this.repository.brainDirectory(brainId), steps: 2 }, ENGINE_REQUEST_NO_DEADLINE, signal);
      const receipt = result.capabilityPack;
      const metadata = await committedEngineMetadata(this.repository.brainDirectory(brainId));
      const committed = objectRecord(objectRecord(metadata?.supplementary_capability_receipts)?.[pack.sha256]);
      if (result.brainId !== brainId || result.committed !== true || !receipt || receipt.packSha256 !== pack.sha256 ||
          !committed || committed.sha256 !== receipt.sha256 || committed.packId !== pack.id) throw new Error("Supplementary tool teaching did not match its actual committed native receipt.");
      return receipt;
    }, signal);
  }

  private async rebindLearningSource(brainId: string, path: string, sourceName: string, signal?: AbortSignal,
    transactionId?: string, selected?: LearningSourceRelocation): Promise<void> {
    let relocation = selected;
    if (!relocation) {
      const reader = await openLearningRelocations(this.repository.brainDirectory(brainId), brainId);
      try { relocation = reader?.generic(path); } finally { reader?.close(); }
    }
    if (!relocation) return;
    this.requireInstanceLoaded(brainId); signal?.throwIfAborted();
    const receipt = await this.engine.request<{ brainId: string; state: string; recordsReplayed?: number }>("rebind_learning_source", {
      brainId, storagePath: this.repository.brainDirectory(brainId), path, sourceName,
      originalSourceIdentity: relocation.originalSourceIdentity, contentHash: relocation.contentSha256,
      sourceIdentityAliases: (relocation.identityPaths ?? []).map(path => sha256(`file\0${path}`)),
      ...(relocation.parentId ? { parentId: relocation.parentId } : {}), ...(transactionId ? { transactionId } : {})
    }, ENGINE_REQUEST_NO_DEADLINE, signal);
    if (receipt.brainId !== brainId || !["not-started", "active", "complete"].includes(receipt.state) ||
        receipt.recordsReplayed !== undefined && receipt.recordsReplayed !== 0) throw new Error("Retained source relocation did not acknowledge its exact no-replay boundary.");
  }

  async prioritizeAdmittedExperience(brainId: string, turnId: string): Promise<AdmittedExperienceLearningReceipt> {
    this.requireInstanceLoaded(brainId, turnId);
    const metadata = await committedEngineMetadata(this.repository.brainDirectory(brainId));
    const receipt = admittedExperienceLearning(metadata ?? {}, brainId, turnId);
    if (receipt.jobId && receipt.state === "queued") {
      const preferred = this.preferredExperienceLearning.get(brainId) ?? new Map();
      preferred.set(receipt.jobId, receipt); this.preferredExperienceLearning.set(brainId, preferred);
      if (this.pausedChatLearning.has(brainId) || this.backgroundLearningSuspendedForLaunch || !(await this.repository.get(brainId)).config.onlineLearning) {
        return { ...receipt, state: "paused", detail: "The admitted replay remains queued while continuous learning is paused." };
      }
      this.schedulePendingChatLearning(brainId, 1, receipt.jobId);
    }
    return receipt;
  }

  private publishExperienceLearning(receipt: AdmittedExperienceLearningReceipt): void {
    for (const listener of this.experienceLearningListeners) { try { listener(receipt); } catch (error) { console.warn("Experience learning listener failed", error); } }
  }
  private readonly chatSlowLearningFailures = new Map<string, number>();
  private readonly pausedChatLearning = new Set<string>();
  private readonly idleFlights = new Map<string, MainIdleFlight>();
  private readonly connectedMiniIdleProjectionChecked = new Map<string, string>();
  private readonly pendingIdleDeliveries = new Map<string, { target: IdleOutputDelivery; control?: IdleSpeechSteer;
    projected: boolean; workerReceipted?: boolean; receiveCleanupPending?: boolean;
    completionState?: "complete" | "steered"; relay?: IdleSpeechStreamRelay }>();
  private readonly liveChatTurns = new Map<string, LiveChatTurnOwner>();
  private readonly connectedMiniAgentProofs = new WeakMap<BestWorkDeferredEffect, ConnectedMiniBestWorkAgentProof>();
  private readonly connectedMiniAgentRamEpochs = new WeakMap<BestWorkDeferredEffect, number>();
  private readonly connectedMiniAgentBestWork = new AsyncLocalStorage<{ brainId: string; turnId: string;
    enabled: boolean; explorationBranches: number; active: boolean }>();

  /** The real managed child runner may choose just this child turn's branches.
   * The private format-9 Root and saved resource configuration stay unchanged. */
  async withConnectedMiniAgentBestWork<T>(brain: BrainDocument, parentId: string, turnId: string, enabled: boolean,
    explorationBranches: number, run: () => Promise<T>): Promise<T> {
    const source = this.repository.connectedMiniChatSource(brain);
    if (!source || source.suspendedCheckpointId || brain.lineage.parentId !== parentId || brain.id === parentId ||
        isSideChatForkId(brain.id) || brain.config.idleCognition || typeof enabled !== "boolean" ||
        !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(turnId) || !Number.isSafeInteger(explorationBranches) ||
        explorationBranches < 1 || explorationBranches > 16)
      throw new Error("Connected Mini agent Best Work needs its original ready owned child and exact branch policy.");
    this.requireInstanceLoaded(brain.id);
    const scope = { brainId: brain.id, turnId, enabled, explorationBranches, active: true };
    return this.connectedMiniAgentBestWork.run(scope, async () => {
      try { return await run(); } finally { scope.active = false; }
    });
  }
  private readonly inlineCancellationOwners = new Map<string, {
    brainId: string; turnId: string; actionId: string; pid?: number;
  }>();
  private readonly inlineCancellationListeners = new Set<(event: {
    brainId: string; turnId: string; actionId: string;
  }) => void>();
  private readonly toolPermissionListeners = new Set<(event: {
    brainId: string;
    toolId: string;
    level: ToolPermissionLevel;
    revision: number;
  }) => void>();
  private inlineCancellationHooksInstalled = false;
  /** Development/live-QA override; never changes a saved brain configuration. */
  private readonly backgroundLearningSuspendedForLaunch =
    process.env.OMNI_SUSPEND_BACKGROUND_LEARNING === "1";
  private readonly chatParameterLearningRuntime =
    new Map<string, ChatParameterLearningRuntime>();
  private spillSelectionClaimer?: (selectionId: string, brainId: string, paths: readonly string[]) => void;
  private personalizedBuildMaterials?: PersonalizedBuildMaterialService;
  private readonly buildPersistenceAttempts = new WeakSet<CreateBrainRequest>();

  setPersonalizedBuildMaterials(service: PersonalizedBuildMaterialService): void {
    this.personalizedBuildMaterials = service;
  }
  hasBuildPersistenceStarted(request: CreateBrainRequest): boolean { return this.buildPersistenceAttempts.has(request); }

  setSpillSelectionClaimer(handler: (selectionId: string, brainId: string, paths: readonly string[]) => void): void {
    this.spillSelectionClaimer = handler;
  }

  claimSpillPoolSelection(selectionId: string, brainId: string, paths: readonly string[]): void {
    if (!this.spillSelectionClaimer) throw new Error("Local spill-root selection cannot be applied in this runtime.");
    this.spillSelectionClaimer(selectionId, brainId, paths);
  }

  onToolPermissionChanged(listener: (event: {
    brainId: string;
    toolId: string;
    level: ToolPermissionLevel;
    revision: number;
  }) => void): () => void {
    this.toolPermissionListeners.add(listener);
    return () => this.toolPermissionListeners.delete(listener);
  }

  private nativeUnlearningChatBoundary?: { waitUntilIdle(brainId: string, signal?: AbortSignal): Promise<void>; isActive(brainId: string): boolean };
  private readonly nativeUnlearningSourcePauses = new Map<string, number>();
  /** Scheduling stops synchronously at queued-job admission. Existing native
   * work drains outside Main's writer before source census/fence publication. */
  pauseNativeUnlearningSources(brainId: string): { drained: Promise<void>; release(): void } {
    this.nativeUnlearningSourcePauses.set(brainId, (this.nativeUnlearningSourcePauses.get(brainId) ?? 0) + 1);
    for (const timers of [this.chatSlowLearningTimers, this.actionEvidenceRetries]) {
      const timer = timers.get(brainId); if (timer) { clearTimeout(timer); timers.delete(brainId); }
    }
    this.engine.cancelBackgroundRequest?.(brainId, "consolidate_chat_learning");
    this.engine.cancelBackgroundRequest?.(brainId, "learn_action_result");
    this.engine.cancelBackgroundRequest?.(brainId, "learn_tool_route_outcome");
    const drained = Promise.allSettled([this.chatSlowLearning.get(brainId), this.actionEvidenceDrains.get(brainId)].filter(Boolean)).then(() => undefined);
    let released = false;
    return { drained, release: () => {
      if (released) return; released = true;
      const count = this.nativeUnlearningSourcePauses.get(brainId) ?? 0;
      if (count <= 1) this.nativeUnlearningSourcePauses.delete(brainId); else this.nativeUnlearningSourcePauses.set(brainId, count - 1);
      // The durable fence, not this ephemeral pause, decides which old source
      // may ever be replayed. Do not restart pre-forget jobs here.
    } };
  }
  retireNativeUnlearningSourceReferences(brainId: string, turns: ReadonlySet<string>): void {
    for (const turnId of turns) {
      const key = chatTurnKey(brainId, turnId);
      this.suspendedObservations.delete(key); this.suspendedActionSettlements.delete(key);
    }
    const preferred = this.preferredExperienceLearning.get(brainId);
    if (preferred) for (const [id, receipt] of preferred) if (turns.has(receipt.turnId)) preferred.delete(id);
  }
  /** Main composition only. Waiting always occurs outside the brain writer;
   * a candidate must acquire that same writer before a check may finish. */
  setNativeUnlearningChatBoundary(boundary: NonNullable<BrainService["nativeUnlearningChatBoundary"]>): void {
    this.nativeUnlearningChatBoundary = boundary;
  }
  /** Queued/presentation-only later user input must stay outside the cleanup
   * suffix too, before it creates any persistent chat delivery row. */
  async waitForNativeUnlearningChatBoundary(brainId: string, signal?: AbortSignal): Promise<void> {
    await this.nativeUnlearningChatBoundary?.waitUntilIdle(brainId, signal);
  }
  /** The initiating reply must finish its real output/desktop-copy custody
   * before its canonical history can be cleaned. Never wait while holding a
   * writer needed by that original completion. */
  async waitNativeUnlearningOriginOutput(brainId: string, turnId: string | undefined, signal?: AbortSignal): Promise<void> {
    if (!turnId) throw new Error("Source cleanup needs its actual initiating chat turn.");
    const finished = new Set<LiveChatTurnOwner>();
    for (;;) {
      signal?.throwIfAborted();
      const owners = new Set([...this.liveChatTurns.values()].filter(owner => owner.brainId === brainId && owner.chatDispatched && !finished.has(owner)));
      const pending = this.pendingChatOutputs.get(brainId);
      if (pending && !finished.has(pending.owner) && (pending.core || pending.owner.chatDispatched)) owners.add(pending.owner);
      // Never wait for a queued/not-dispatched successor: it is deliberately
      // held by the unlearning gate that this operation itself must release.
      if (!owners.size) return;
      await new Promise<void>((resolve, reject) => {
        let settled = false;
        const finish = (error?: unknown): void => { if (settled) return; settled = true; signal?.removeEventListener("abort", abort);
          if (error !== undefined) reject(error); else resolve(); };
        const abort = (): void => finish(signal?.reason ?? new Error("The source cleanup's original-output wait was stopped."));
        signal?.addEventListener("abort", abort, { once: true });
        if (signal?.aborted) { abort(); return; }
        void Promise.all([...owners].map(owner => owner.settled)).then(() => finish(), finish);
      });
      for (const owner of owners) finished.add(owner);
    }
  }

  private publishToolPermissionChanged(event: {
    brainId: string;
    toolId: string;
    level: ToolPermissionLevel;
    revision: number;
  }): void {
    for (const listener of this.toolPermissionListeners) {
      try {
        listener(event);
      } catch (error) {
        console.warn("Tool permission listener failed", error);
      }
    }
  }

  isChatParameterLearningActive(brainId: string): boolean {
    return this.chatSlowLearning.has(brainId) ||
      this.chatSlowLearningTimers.has(brainId) ||
      ["pending", "running"].includes(
        this.chatParameterLearningRuntime.get(brainId)?.state ?? "idle"
      );
  }

  constructor(
    readonly repository: BrainRepository,
    readonly engine: EngineSupervisor,
    readonly resourcePlanner?: ResourcePlanner,
    readonly mediaArtifacts?: MediaArtifactRegistry,
    readonly sharedResources?: SharedResourceRegistry,
    readAccelerationEnabled?: () => Promise<boolean>
  ) {
    this.repository.configureUltraPortability({ request: (method, params, timeoutMs, signal) =>
      this.engine.request(method, params, timeoutMs, signal) });
    this.datasets = new DatasetManifestStore(
      (brainId) => this.repository.brainDirectory(brainId),
      {
        readAccelerationEnabled,
        preserveOriginalSqlite: async brainId => (await this.repository.get(brainId, false)).config.nativeArchitecture?.formatVersion === 9,
        resolvePluginTrainingFormat: (brainId, path, mediaType, selection) =>
          this.pluginTrainingFormats?.resolveTrainingFormat(brainId, path, mediaType, selection) ?? Promise.resolve(undefined)
      }
    );
    this.instanceLifecycle = new InstanceLifecycleController(repository.root, {
      inspect: (id) => this.inspectNativeInstance(id), fit: (id, native) => this.fitInstance(id, native),
      load: (id, selected) => {
        const replacement = this.nativeEvolutionReplacements.get(id);
        const ownsReplacement = replacement?.writer && this.repository.nativeEvolutionWriterHeld(replacement.writer, id);
        const load = async (): Promise<void> => {
        if (ownsReplacement) {
          await replacement.requireCurrent();
          if (this.instanceLifecycle.runtimeReplacementPhase(replacement.token) !== "reloading") throw new Error("Native replacement has not entered its exact Load continuation.");
        }
        const brain = await this.repository.get(id);
        if (this.usesMiniPrimaryKv(brain.config) && brain.readiness.state !== "ready")
          throw new Error("Finish Mini initialization before opening its disk-backed runtime.");
        const plan = await this.preflightStart(id, { connectedMiniLoad: selected.connectedMini ? selected : undefined });
        await this.repository.assertUnlearningSnapshotAllowed(id);
        if (ownsReplacement) await replacement.requireCurrent();
        const directory = this.repository.brainDirectory(id);
        const timeout = await foregroundLoadTimeoutMs(directory);
        const version: unknown = brain.config.nativeArchitecture?.formatVersion;
        if (version === 9) {
          const proof = plan && this.connectedMiniReviews.get(plan), registry = this.sharedResources;
          if (!proof || !registry) throw new Error("Connected Mini Load lost its original reviewed CPU allocation.");
          this.connectedMiniCudaCohortWorkers.delete(id);
          let publishedPid: number | undefined;
          const result = await this.engine.request<{ connectedMini?: NonNullable<NativeInstanceStatus["connectedMini"]> }>(
            "load", { brainId: id, storagePath: proof.storageDirectory }, timeout, undefined, "foreground", {
              requestId: randomUUID(), brainId: id, owner: "system", label: "Load connected Mini",
              beforeMiniConnectedLoad: async wire => {
                await this.repository.assertUnlearningSnapshotAllowed(id);
                const handoff = await prepareMiniConnectedLoadHandoff(this.repository, registry, proof, wire.request);
                const retire = await publishMiniConnectedLoadHandoff(handoff, wire);
                publishedPid = wire.workerPid;
                return retire;
              }
            });
          if (result.connectedMini?.formatVersion !== 9 || result.connectedMini.architectureSha256 !== proof.architectureSha256 ||
              result.connectedMini.selectedRootSha256 !== proof.selectedRootSha256) {
            throw new Error("Connected Mini Worker did not acknowledge its exact selected Root.");
          }
          if (proof.cudaProjectionCohort && publishedPid !== undefined && this.engine.pidForBrain(id) === publishedPid)
            this.connectedMiniCudaCohortWorkers.set(id, { workerPid: publishedPid, cohort: proof.cudaProjectionCohort });
        } else if (this.usesMiniPrimaryKv(brain.config)) {
          const registry = this.sharedResources, planner = this.resourcePlanner;
          if (!plan || !registry || !planner) throw new Error("Disk-backed Mini Load lost its reviewed allocation.");
          const review = await planner.requireSavedMiniPrimaryKvReview(plan);
          const ramEpoch = registry.activeRuntimeEpoch(id);
          const ramBudget = registry.status().activeRuntimeBudgets.find(row => row.brainId === id)?.budgetBytes;
          if (ramEpoch === undefined || ramBudget === undefined || review.coldPageBudgetBytes !== (brain.config.contextOffloadBudgetBytes ?? 0) ||
              review.contextTokens !== brain.config.contextWindowTokens || review.primaryStoragePoolBytes !== brain.config.storagePoolBytes)
            throw new Error("Disk-backed Mini Load differs from its saved context and primary KV ceiling.");
          let publishedPid: number | undefined;
          // Old resident-only selections may omit this optional zero. The
          // private wire still names an exact integer KV ceiling independently
          // of its model/training spill allocation.
          const loadConfig = { ...brain.config, contextOffloadBudgetBytes: brain.config.contextOffloadBudgetBytes ?? 0 };
          const { miniPrimaryKv } = await this.engine.request<{ miniPrimaryKv?: { coldPageBudgetBytes: number;
            contextTokens: number; selectedRootSha256: string } }>("load", { brainId: id, config: loadConfig, storagePath: directory },
            timeout, undefined, "foreground", {
              requestId: randomUUID(), brainId: id, owner: "system", label: "Load Mini with primary cold KV",
              beforeMiniPrimaryKvLoad: async wire => {
                await this.repository.assertUnlearningSnapshotAllowed(id);
                const requireGrant = () => {
                  if (registry.activeRuntimeEpoch(id) !== ramEpoch ||
                      registry.status().activeRuntimeBudgets.find(row => row.brainId === id)?.budgetBytes !== ramBudget)
                    throw new Error("Mini primary KV Load lost its original RAM grant before dispatch.");
                };
                requireGrant();
                await this.refreshMiniPrimaryKvWorkerOwnership(id, wire.workerPid);
                requireGrant();
                const retire = await publishMiniPrimaryKvLoadHandoff(this.repository, registry, planner, plan, wire);
                try { requireGrant(); } catch (error) { retire(); throw error; }
                publishedPid = wire.workerPid;
                return retire;
              },
            });
          const workerPid = this.engine.pidForBrain(id);
          if (workerPid === undefined || publishedPid !== workerPid || registry.activeRuntimeEpoch(id) !== ramEpoch ||
              registry.status().activeRuntimeBudgets.find(row => row.brainId === id)?.budgetBytes !== ramBudget ||
              miniPrimaryKv?.selectedRootSha256 !== review.selectedRootSha256 || miniPrimaryKv.coldPageBudgetBytes !== review.coldPageBudgetBytes ||
              miniPrimaryKv.contextTokens !== review.contextTokens) {
            if (publishedPid !== undefined && publishedPid === this.engine.pidForBrain(id)) await this.engine.stopBrain(id);
            throw new Error("Mini Worker did not acknowledge its exact primary KV Load.");
          }
          this.miniPrimaryKvRuntimes.set(id, { workerPid, ramEpoch, ramBudgetBytes: ramBudget, plan });
        } else {
          await this.engine.request("load", { brainId: id, config: brain.config, storagePath: directory }, timeout);
        }
        };
        return ownsReplacement ? this.repository.runNativeEvolutionWriter(replacement.writer!, id, load)
          : withBrainWrite(this.repository, id, load);
      },
      suspend: (id, report) => this.suspendInstanceRuntime(id, report),
      releaseDispatch: (id) => this.engine.releaseInstanceDispatch?.(id),
      resumeBackground: (id) => { if (![...this.liveChatTurns.values()].some((turn) => turn.brainId === id)) this.selectCompletedActionLearningOwner(id); }
    });
    this.engine.on?.("worker-started", (event: { brainId?: string; pid?: number }) => {
      if (!event.brainId || !Number.isSafeInteger(event.pid)) return;
      const epoch = this.sharedResources?.activeRuntimeEpoch(event.brainId);
      if (epoch !== undefined) this.runtimeWorkerEpochs.set(`${event.brainId}:${event.pid}`, epoch);
      if (!isSideChatForkId(event.brainId)) this.resumeNativeImaginationPublications(event.brainId, true);
    });
    this.engine.on?.("activity", (event: { brainId?: string; state?: string }) => {
      if (!this.engine.independentBrainWorkers || !event.brainId || event.state !== "running") return;
      const pid = this.engine.pidForBrain(event.brainId), epoch = this.sharedResources?.activeRuntimeEpoch(event.brainId);
      // A warm worker can accept a newly reviewed cap without restarting.
      // Capture it at actual dispatch, not during an unrelated preflight.
      if (pid !== undefined && epoch !== undefined) this.runtimeWorkerEpochs.set(`${event.brainId}:${pid}`, epoch);
    });
    this.engine.on?.("worker-closed", (event: { brainId?: string; pid?: number }) => {
      if (!this.engine.independentBrainWorkers) { this.instanceLifecycle.workerClosed(); return; }
      if (!event.brainId) return; // Metadata inspection is not a resident brain.
      if (this.connectedMiniCudaCohortWorkers.get(event.brainId)?.workerPid === event.pid) this.connectedMiniCudaCohortWorkers.delete(event.brainId);
      if (this.miniPrimaryKvRuntimes.get(event.brainId)?.workerPid === event.pid) this.miniPrimaryKvRuntimes.delete(event.brainId);
      if (this.miniBuildTrainingSpillRuntimes.get(event.brainId)?.workerPid === event.pid) {
        this.miniBuildTrainingSpillRuntimes.delete(event.brainId);
        this.miniBuildTrainingSpillPlans.delete(event.brainId);
      }
      const replacement = this.engine.pidForBrain(event.brainId);
      if (replacement !== undefined && replacement !== event.pid) return;
      this.instanceLifecycle.workerClosed(event.brainId);
      const key = `${event.brainId}:${event.pid}`, epoch = this.runtimeWorkerEpochs.get(key);
      this.runtimeWorkerEpochs.delete(key);
      // An old process cannot revoke a newer same-brain admission/config save.
      if (epoch !== undefined) this.sharedResources?.releaseActiveRuntime(event.brainId, epoch);
    });
  }

  registerExternalToolSchemas(schemas: readonly ExternalToolSchema[]): void {
    for (const schema of schemas) {
      const id = normalizeToolId(schema.id);
      const actions = [...new Set(schema.actions.map((action) => action.trim()).filter(Boolean))];
      if (actions.length === 0 || actions.some((action) => action.length > 128)) {
        throw new Error("External tool schema contains invalid actions.");
      }
      const actionTitles = registeredActionTitles(actions, schema.actionTitles);
      const icon = registeredToolIcon(schema.icon), actionIcons = registeredActionIcons(actions, schema.actionIcons);
      this.externalToolSchemas.set(id, {
        id,
        actions,
        ...(actionTitles ? { actionTitles } : {}),
        ...(icon ? { icon } : {}), ...(actionIcons ? { actionIcons } : {}),
        ...(schema.inputSchema ? { inputSchema: structuredClone(schema.inputSchema) } : {}),
        ...(schema.actionInputSchemas ? { actionInputSchemas: Object.fromEntries(Object.entries(schema.actionInputSchemas).map(([action, value]) => {
          if (!actions.includes(action) || !value || typeof value !== "object" || Array.isArray(value)) throw new Error("External action schema does not match its declared action.");
          return [action, structuredClone(value)];
        })) } : {})
      });
    }
  }

  private updateChatParameterLearningRuntime(
    brainId: string,
    patch: Omit<Partial<ChatParameterLearningRuntime>, "updatedAt"> & {
      state: ChatParameterLearningRuntime["state"];
      updatedAt?: string;
    }
  ): void {
    const previous = this.chatParameterLearningRuntime.get(brainId);
    this.chatParameterLearningRuntime.set(brainId, {
      ...previous,
      ...patch,
      updatedAt: patch.updatedAt ?? new Date().toISOString()
    });
  }

  private schedulePendingChatLearning(
    brainId: string,
    priority: number,
    jobId?: string,
    preserveFailure = false,
    retryDelayMs?: number
  ): void {
    if (!this.instanceLifecycle.canRun(brainId) || this.pausedChatLearning.has(brainId) || this.nativeUnlearningSourcePauses.has(brainId) || this.backgroundLearningSuspendedForLaunch) {
      this.updateChatParameterLearningRuntime(brainId, { state: "paused" });
      return;
    }
    this.updateChatParameterLearningRuntime(brainId, {
      state: preserveFailure ? "failed" : "pending",
      ...(preserveFailure ? {} : { error: undefined }),
      ...(jobId ? { lastJobId: jobId } : {})
    });
    if (
      this.chatSlowLearning.has(brainId) ||
      this.chatSlowLearningTimers.has(brainId)
    ) {
      return;
    }
    const timer = setTimeout(() => {
      this.chatSlowLearningTimers.delete(brainId);
      this.resumePendingChatLearning(brainId);
    }, retryDelayMs ?? chatSlowReplayDelayMs(priority));
    timer.unref?.();
    this.chatSlowLearningTimers.set(brainId, timer);
  }

  /**
   * Replay one durable chat episode while the serial neural worker is idle.
   * Foreground ownership may terminate this background request at any point;
   * the worker's atomic generation and pending-job tombstone make retry exact.
   */
  resumePendingChatLearning(brainId: string): void {
    if (!this.instanceLifecycle.canRun(brainId)) return;
    if (!this.ownsCompletedActionLearning(brainId)) return; // dormant library enumeration is not neural ownership
    if (this.pausedChatLearning.has(brainId) || this.nativeUnlearningSourcePauses.has(brainId) || this.backgroundLearningSuspendedForLaunch) {
      this.updateChatParameterLearningRuntime(brainId, { state: "paused" });
      return;
    }
    if (this.chatSlowLearning.has(brainId)) return;
    const scheduled = this.chatSlowLearningTimers.get(brainId);
    if (scheduled) {
      clearTimeout(scheduled);
      this.chatSlowLearningTimers.delete(brainId);
    }
    let operation!: Promise<void>;
    operation = (async () => {
      let retryPriority: number | undefined;
      let retryAfterFailure = false;
      let retryDelayMs: number | undefined;
      try {
        const brain = await this.repository.get(brainId);
        if (!brain.config.onlineLearning || this.pausedChatLearning.has(brainId) || this.nativeUnlearningSourcePauses.has(brainId)) {
          this.updateChatParameterLearningRuntime(brainId, { state: "paused" });
          return;
        }
        // Startup enumerates every identity. Only identities with a durable
        // pending job may claim the one neural worker; loading an idle mind
        // here used to repeatedly preempt real parameter training elsewhere.
        const queuedInThisProcess =
          this.chatParameterLearningRuntime.get(brainId)?.state === "pending" &&
          Boolean(this.chatParameterLearningRuntime.get(brainId)?.lastJobId);
        const native = brain.config.nativeArchitecture;
        if (native?.formatVersion === 9 && !this.instanceLifecycle.isLoaded(brainId)) return;
        if (!queuedInThisProcess) {
          const directory = this.repository.brainDirectory(brainId);
          const pending = native?.formatVersion === 9
            ? await readSavedMiniConnectedReplayCount(directory, brainId, native.sha256,
                { admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) }) > 0
            : await committedEngineMetadata(directory).then(metadata => Array.isArray(metadata?.pending_chat_slow_learning) &&
                metadata.pending_chat_slow_learning.length > 0);
          if (!pending) {
            this.updateChatParameterLearningRuntime(brainId, {
              state: "idle",
              error: undefined
            });
            return;
          }
        }
        // Check the current RAM/disk reserve before loading a large brain for
        // replay. Failed preflight keeps the durable job pending and reports
        // its reason; the bounded retry resumes when resources recover.
        await this.preflightStart(brainId, { selectActiveRuntime: false });
        if (!this.instanceLifecycle.canRun(brainId) || !this.ownsCompletedActionLearning(brainId) || this.pausedChatLearning.has(brainId) || this.nativeUnlearningSourcePauses.has(brainId) ||
            native?.formatVersion === 9 && !this.instanceLifecycle.isLoaded(brainId)) return;
        this.updateChatParameterLearningRuntime(brainId, {
          state: "running",
          startedAt: new Date().toISOString(),
          error: undefined
        });
        const selectedExperience = this.preferredExperienceLearning.get(brainId)?.values().next().value as AdmittedExperienceLearningReceipt | undefined;
        if (selectedExperience) this.publishExperienceLearning({ ...selectedExperience, state: "running", detail: "Replaying this admitted experience in the same native brain." });
        const result = await this.engine.request<{
          processed?: boolean;
          jobComplete?: boolean;
          pending?: number;
          nextPriority?: number;
          jobId?: string;
          parameterChecksumBefore?: string;
          parameterChecksumAfter?: string;
          corticalParametersUpdated?: boolean;
        }>(
          "consolidate_chat_learning",
          {
            brainId,
            ...(selectedExperience?.jobId ? { jobId: selectedExperience.jobId } : {}),
            onlineLearning: true,
            storagePath: this.repository.brainDirectory(brainId)
          },
          ENGINE_REQUEST_NO_DEADLINE,
          undefined,
          "background",
          {
            requestId: randomUUID(),
            owner: "training",
            label: "Background conversation replay",
            brainId
          }
        );
        if (selectedExperience) {
          const committed = admittedExperienceLearning(await committedEngineMetadata(this.repository.brainDirectory(brainId)) ?? {}, brainId, selectedExperience.turnId);
          if (committed.state === "complete" || committed.state === "retained" || committed.state === "unresolved") this.preferredExperienceLearning.get(brainId)?.delete(selectedExperience.jobId!);
          this.publishExperienceLearning({ ...committed,
            parameterChanged: typeof result.parameterChecksumBefore === "string" && typeof result.parameterChecksumAfter === "string" ? result.parameterChecksumBefore !== result.parameterChecksumAfter : undefined });
        }
        if (result.processed === true && Number(result.pending ?? 0) > 0) {
          retryPriority = Number(result.nextPriority ?? 0);
        }
        if (result.processed === true && result.jobComplete !== false) {
          this.chatSlowLearningFailures.delete(brainId);
          const completedAt = new Date().toISOString();
          this.updateChatParameterLearningRuntime(brainId, {
            state: "complete",
            completedAt,
            ...(typeof result.jobId === "string" && result.jobId
              ? { lastJobId: result.jobId }
              : {}),
            parameterChanged:
              typeof result.parameterChecksumBefore === "string" &&
              typeof result.parameterChecksumAfter === "string" &&
              result.parameterChecksumBefore !== result.parameterChecksumAfter,
            corticalParametersUpdated:
              typeof result.corticalParametersUpdated === "boolean"
                ? result.corticalParametersUpdated
                : undefined,
            error: undefined,
            lastError: undefined
          });
        } else {
          if (Number(result.pending ?? 0) === 0) {
            this.chatSlowLearningFailures.delete(brainId);
          }
          if (Number(result.pending ?? 0) > 0) {
            retryPriority = Number(result.nextPriority ?? 0);
          }
          this.updateChatParameterLearningRuntime(brainId, {
            state: result.jobComplete === false || Number(result.pending ?? 0) > 0 ? "pending" : "idle",
            error: undefined
          });
        }
      } catch (error) {
        if (error instanceof BackgroundRequestDeferredError) {
          retryPriority = 1;
          this.updateChatParameterLearningRuntime(brainId, {
            state: "pending",
            error: undefined
          });
        }
        else {
          console.warn(
            `Background conversation replay paused for ${brainId}:`,
            error instanceof Error ? error.message : error
          );
          retryPriority = 0;
          retryAfterFailure = true;
          const failures = (this.chatSlowLearningFailures.get(brainId) ?? 0) + 1;
          this.chatSlowLearningFailures.set(brainId, failures);
          // A disk-pressure or worker failure must not reload a large model
          // every ten seconds indefinitely. Retry automatically with bounded
          // backoff while preserving the durable, untrained episode.
          retryDelayMs = Math.min(5 * 60_000, 30_000 * 2 ** Math.min(failures - 1, 4));
          this.updateChatParameterLearningRuntime(brainId, {
            // Keep the durable job queued for retry, but report that the
            // cortical weights have NOT changed. A pending label alone hid
            // repeated disk-pressure and worker failures from the user.
            state: "failed",
            error: error instanceof Error
              ? error.message.slice(0, 512)
              : "Background parameter learning will retry.",
            lastError: error instanceof Error
              ? error.message.slice(0, 512)
              : "Background parameter learning will retry."
          });
        }
      } finally {
        if (this.chatSlowLearning.get(brainId) === operation) {
          this.chatSlowLearning.delete(brainId);
        }
        if (this.pausedChatLearning.has(brainId) || this.nativeUnlearningSourcePauses.has(brainId)) {
          this.updateChatParameterLearningRuntime(brainId, { state: "paused" });
        } else if (retryPriority !== undefined) {
          this.schedulePendingChatLearning(
            brainId, retryPriority, undefined, retryAfterFailure, retryDelayMs
          );
        }
      }
    })();
    this.chatSlowLearning.set(brainId, operation);
  }

  unregisterExternalToolSchemas(ids: readonly string[]): void {
    for (const id of ids) this.externalToolSchemas.delete(normalizeToolId(id));
  }

  recordConversationActions(brainId: string, actions: ActionEvent[]): Promise<void> {
    // Approval, decline, artifact cancellation and task progress can settle
    // before the containing public reply commits. Snapshot synchronously so
    // asynchronous storage cannot observe later mutation of this live event.
    // An unfinished live prefix is not durable canonical-message custody.
    const snapshot = actions.map(event => {
      const value = structuredClone(event);
      if (value.replyAnchor && value.replyAnchor.messageId === undefined) delete value.replyAnchor;
      return value;
    });
    return this.repository.appendConversationActions(brainId, snapshot);
  }

  private actionEvidenceStore(brainId: string): CompletedActionEvidenceStore {
    let store = this.actionEvidenceStores.get(brainId);
    if (!store) {
      store = new CompletedActionEvidenceStore(join(this.repository.brainDirectory(brainId), "engine"), brainId,
        async (bytes, directory, writing = true) => {
          if (!hasTextMemoryHeadroom(bytes * 6)) throw new Error("Completed evidence spool awaits physical transfer RAM.");
          if (writing) await assertDiskReserve(directory, bytes);
        });
      this.actionEvidenceStores.set(brainId, store);
    }
    return store;
  }
  /** Exact existing queue owner for main-only consented source cleanup. */
  nativeUnlearningEvidenceStore(brainId: string): CompletedActionEvidenceStore { return this.actionEvidenceStore(brainId); }
  async shouldLearnActionEvidence(brainId: string, event: ActionEvent, chatTurnId?: string): Promise<boolean> {
    if (event.brainId !== brainId || event.chatTurnId && chatTurnId && event.chatTurnId !== chatTurnId) return false;
    return this.repository.automaticLearningSourceAllowed(brainId, "host-action", `action:${event.id}`,
      ConversationLedger.payloadSha256(event), event.chatTurnId ?? chatTurnId);
  }

  async queueCompletedActionEvidence(brainId: string, event: ActionEvent, output: unknown,
    route?: CompletedActionEvidenceJob["route"], chatTurnId?: string): Promise<CompletedActionEvidenceJob> {
    const job = await this.actionEvidenceStore(brainId).stage(this.exactBestWorkEvidenceEvent(event), output, route, chatTurnId);
    if (job.nativeImagination?.state === "pending") {
      this.nativeImaginationPending.add(brainId); this.resumeNativeImaginationPublications(brainId);
    }
    this.resumeCompletedActionLearning(brainId);
    return job;
  }

  private exactBestWorkEvidenceEvent(event: ActionEvent): ActionEvent {
    return isBestWorkDeferredAgent(event.action)
      ? { ...event, action: { ...event.action, arguments: bestWorkDeferredAgentArguments(event.action) } } : event;
  }

  async retainBestWorkDeferredOutcome(effect: BestWorkDeferredEffect, event: ActionEvent, output: unknown): Promise<void> {
    requireBestWorkDeferredDispatch(effect);
    if (!isBestWorkDeferredAgent(event.action) || event.brainId !== effect.brainId || event.chatTurnId !== effect.turnId ||
        event.neuralActionId !== effect.actionId) throw new Error("Best Work outcome does not own its selected action continuation.");
    if (!await this.shouldLearnActionEvidence(effect.brainId, event, effect.turnId)) return;
    requireBestWorkDeferredDispatch(effect);
    // The immutable effect receipt can survive a Main restart; do not schedule
    // learning while the pre-result decoder still owns the parent checkpoint.
    const original = event.execution;
    const evidence = await this.actionEvidenceStore(effect.brainId).stage(this.exactBestWorkEvidenceEvent(event), output, undefined, effect.turnId);
    if (event.action.action === "start" && actualTerminalToolOutcome(original) && event.execution === original &&
        evidence.brainId === effect.brainId && evidence.executionId === original.id &&
        evidence.provenance.originBrainId === effect.brainId && evidence.provenance.actionEventId === event.id &&
        evidence.provenance.chatTurnId === effect.turnId && evidence.provenance.neuralActionId === effect.actionId) {
      requireBestWorkDeferredDispatch(effect);
      this.sealedBestWorkTerminal.set(effect, Object.freeze({ event, result: original, evidence }));
    }
  }

  async queueCompletedToolExecution(invocation: import("../shared/types").ToolInvocation,
    execution: import("../shared/types").ToolExecutionResult, chatTurnId?: string, actionEventId?: string): Promise<void> {
    if (isNativeUnlearningAction(invocation)) return;
    if (!await this.repository.automaticLearningTurnAllowed(invocation.brainId, chatTurnId)) return;
    const job = await this.actionEvidenceStore(invocation.brainId).stageTool(invocation, execution, chatTurnId, actionEventId);
    if (job.nativeImagination?.state === "pending") {
      this.nativeImaginationPending.add(invocation.brainId); this.resumeNativeImaginationPublications(invocation.brainId);
    }
    this.resumeCompletedActionLearning(invocation.brainId);
  }
  recoverCompletedNativeEffect(invocation: import("../shared/types").ToolInvocation,
    owner: { turnId: string; neuralActionId: string }): Promise<import("../shared/types").ToolExecutionResult | undefined> {
    const { brainId, toolId, action } = invocation, artifacts = this.mediaArtifacts;
    return this.actionEvidenceStore(brainId).recoverNativeEffect(invocation, owner,
      toolId === "modality.imagine" && action === "generate" && artifacts && typeof invocation.arguments.modality === "string"
        ? async (original, retained) => {
          await this.repository.assertUnlearningSnapshotAllowed(brainId);
          const source = this.repository.connectedMiniChatSource(await this.repository.get(brainId, false));
          if (!source) return undefined;
          if (!await this.repository.automaticLearningTurnAllowed(brainId, owner.turnId))
            throw new Error("The original Connected Mini source was cleaned and its artifact outcome will not be restored.");
          const committed = await readRecoveredMiniInlineArtifact(this.repository.brainDirectory(brainId), source,
            original, String(invocation.arguments.modality), { admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) });
          if (!committed) return undefined;
          await this.repository.assertUnlearningSnapshotAllowed(brainId);
          if (await this.currentChatAttentionEpoch(brainId) !== committed.attentionEpoch ||
              !await this.repository.automaticLearningTurnAllowed(brainId, owner.turnId))
            throw new Error("The original Connected Mini file lost its current source/epoch before reopening.");
          if (retained && retained.id !== original.executionId)
            throw new Error("Connected Mini terminal receipt has another completed execution identity.");
          const retainedOutput = retained?.state === "complete" ? objectRecord(retained.output) : undefined;
          if (retained?.state === "complete" && (!retainedOutput || retainedOutput.brainId !== brainId ||
              retainedOutput.jobId !== committed.jobId || retainedOutput.modality !== committed.output.modality ||
              retainedOutput.neuralActionId !== committed.output.neuralActionId || retainedOutput.artifactSha256 !== committed.output.artifactSha256))
            throw new Error("Connected Mini terminal receipt differs from the original completed effect.");
          const output = objectRecord(await artifacts.completeJob(brainId, committed.jobId, committed.output, committed));
          if (!output || typeof output.mediaUrl !== "string") throw new Error("The original Connected Mini file could not be reopened.");
          if (retained && retainedOutput) return { ...retained, output: { ...retainedOutput, mediaUrl: output.mediaUrl } };
          return { id: original.executionId, toolId, action, state: "complete", dispatchStarted: true,
            startedAt: original.startedAt, finishedAt: committed.finishedAt, output: { ...output, jobId: committed.jobId, state: "complete" },
            recoveredEffectReceipt: { evidenceId: sha256(`${brainId}\0${original.executionId}\0completed-action-result-v1`),
              originalBrainId: brainId, originalActionEventId: original.binding.actionEventId } };
        } : undefined);
  }

  /** Durable jobs own these non-learning retirements. The promise is retained
   * separately and NEVER awaited from a live tool result/active chat callback.
   * Its Supervisor request waits on the actual same-owner serial boundary. */
  private resumeNativeImaginationPublications(brainId: string, recover = false): void {
    if (!recover && !this.nativeImaginationPending.has(brainId)) return;
    const wake = (this.nativeImaginationAckWakes.get(brainId) ?? 0) + 1;
    this.nativeImaginationAckWakes.set(brainId, wake);
    if (this.nativeImaginationAcknowledgements.has(brainId)) return;
    const pid = this.engine.pidForBrain?.(brainId);
    if (!Number.isSafeInteger(pid) || Number(pid) < 1) return; // Never create/start/load a worker for an ACK.
    const oldTimer = this.nativeImaginationAckRetries.get(brainId);
    if (oldTimer) { clearTimeout(oldTimer); this.nativeImaginationAckRetries.delete(brainId); }
    const operation = (async () => {
      let retry = false;
      const store = this.actionEvidenceStore(brainId);
      const withRead = <T>(job: CompletedActionEvidenceJob, read: () => Promise<T>): Promise<T> =>
        this.engine.withInheritedImaginationPublicationRead({ brainId, evidenceId: job.evidenceId,
          evidenceSha256: job.evidenceSha256, ...(job.nativeImagination ? { delivery: job.nativeImagination.delivery } : {}) }, read);
      try {
        await retryNativeImaginationReceiveRetirements();
        const pending = await store.pendingNativePublications(withRead);
        if (!pending.length) this.nativeImaginationPending.delete(brainId);
        else this.nativeImaginationPending.add(brainId);
        for (const job of pending) {
          try {
            // Actual immutable evidence, original authorization/claim and host
            // artifact/index are checked before issuing this private witness.
            const publication = await withRead(job, () => NativeImaginationPublication.capture(store, job.evidenceId));
            await this.engine.acknowledgeInheritedImagination(publication, new AbortController().signal);
          } catch (error) {
            retry = true;
            try {
              await store.noteNativePublicationAttempt(job.evidenceId, job.nativeImagination!.delivery, false,
                error instanceof Error ? error.message : String(error));
            } catch (retention) { console.warn("Native artifact acknowledgement remains durably pending:", retention); }
          }
        }
      } catch (error) {
        retry = true;
        console.warn("Native artifact publication acknowledgements remain pending:", error);
      } finally {
        this.nativeImaginationAcknowledgements.delete(brainId); // This private map never replaces an in-flight owner.
        const changed = this.nativeImaginationAckWakes.get(brainId) !== wake;
        if (!retry && !changed) this.nativeImaginationPending.delete(brainId);
        if (retry || changed) {
          const timer = setTimeout(() => {
            if (this.nativeImaginationAckRetries.get(brainId) !== timer) return;
            this.nativeImaginationAckRetries.delete(brainId);
            this.resumeNativeImaginationPublications(brainId);
          }, changed && !retry ? 0 : 15000);
          timer.unref?.(); this.nativeImaginationAckRetries.set(brainId, timer);
        }
      }
    })();
    this.nativeImaginationAcknowledgements.set(brainId, operation);
  }
  requestNativeImaginationCopyRetirement(brainId: string): void {
    this.nativeImaginationPending.add(brainId);
    this.resumeNativeImaginationPublications(brainId);
  }

  private connectedMiniUtilityEvidence(job: CompletedActionEvidenceJob): boolean {
    const p = job.provenance;
    return !job.mergeContinuation && p.format === "omni-completed-action-result-v1" && p.originBrainId === job.brainId &&
      miniUtilityEvidenceRoute(p.toolId, p.action) && p.executionState === "complete" && p.dispatchStarted === true &&
      typeof p.neuralActionId === "string" && /^[a-f0-9]{32}$/.test(p.neuralActionId) && typeof p.chatTurnId === "string" &&
      typeof p.actionEventId === "string" && [p.chatTurnId, p.actionEventId].every(id => /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(id));
  }

  private async learnConnectedMiniActionEvidence(job: CompletedActionEvidenceJob, evidencePath: string): Promise<CompletedActionEvidenceReceipt> {
    const { brainId, evidenceId, executionId, evidenceSha256, provenance } = job;
    const selected = await this.repository.readConnectedMiniLifecycleSource(brainId);
    if (!selected || selected.suspendedCheckpointId) throw new Error("Connected Mini tool learning waits for its quiet selected Root.");
    const registry = this.sharedResources, epoch = registry?.activeRuntimeEpoch(brainId), pid = this.engine.pidForBrain(brainId);
    const requireOwner = (): void => {
      registry?.requireSynchronized();
      if (isSideChatForkId(brainId) || !this.engine.independentBrainWorkers || pid === undefined || epoch === undefined ||
          this.engine.pidForBrain(brainId) !== pid || registry?.activeRuntimeEpoch(brainId) !== epoch ||
          this.runtimeWorkerEpochs.get(`${brainId}:${pid}`) !== epoch || !this.instanceLifecycle.canRun(brainId) ||
          !this.ownsCompletedActionLearning(brainId) || this.pausedChatLearning.has(brainId) || this.nativeUnlearningSourcePauses.has(brainId) ||
          [...this.liveChatTurns.values()].some(turn => turn.brainId === brainId) || this.pendingChatOutputs.has(brainId) ||
          this.pendingChatOutputExpectations.has(brainId))
        throw new Error("Connected Mini tool learning waits for the original quiet loaded Worker and RAM grant.");
    };
    requireOwner();
    const native = await this.inspectNativeInstance(brainId);
    requireOwner();
    if (!native.learnedRuntimeResident || native.resume || native.connectedMini?.selectedRootSha256 !== selected.selectedRootSha256)
      throw new Error("Connected Mini tool learning could not verify the exact loaded Root.");
    const info = await lstat(evidencePath);
    if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1 || info.size < 1 || info.size > 128 * 1024)
      throw new EngineRequestError("Original tool evidence is outside the admitted exact result extent.", -32061,
        { connectedMiniUnpairedActionResult: true, evidenceId });
    const checked = await readWholeBrainCatalogMetadata(evidencePath,
      { admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) }, { bytes: info.size, sha256: evidenceSha256 });
    const body = objectRecord(checked.value), output = body?.output;
    if (body?.evidenceId !== evidenceId || body.executionId !== executionId || body.outputPresent !== true ||
        !miniTypedUtilityOutput(provenance.toolId, provenance.action, body.arguments, output))
      throw new EngineRequestError("No exact successful typed read-only output was retained.", -32061, { connectedMiniUnpairedActionResult: true, evidenceId });
    const payloadJson = completedChatToolObservationPayload(output), payloadSha256 = sha256(payloadJson), storagePath = this.repository.brainDirectory(brainId);
    if (Buffer.byteLength(payloadJson) > 32 * 1024)
      throw new EngineRequestError("Original tool output is outside the admitted exact payload extent.", -32061,
        { connectedMiniUnpairedActionResult: true, evidenceId });
    const result = await this.engine.requestLoadedConnectedMiniActionResult<CompletedActionEvidenceReceipt>({ brainId, evidenceId, executionId,
      evidenceSha256, evidencePath, provenance, payloadJson, storagePath, expectedRootSha256: selected.selectedRootSha256 }, pid!,
    new AbortController().signal, { requestId: evidenceId, owner: "training", label: "Learn confirmed read-only tool outcome", brainId,
      beforeDispatch: async () => {
        requireOwner();
        if (!(await this.repository.get(brainId, false)).config.onlineLearning || !await this.repository.automaticLearningSourceAllowed(
          brainId, "host-evidence", evidenceId, evidenceSha256, String(provenance.chatTurnId)))
          throw new Error("This completed tool source is no longer authorized for automatic learning.");
        requireOwner();
      } });
    const receipt = validateActionEvidenceReceipt(result, job), mini = receipt.connectedMini;
    const committed = await this.repository.readConnectedMiniLifecycleSource(brainId);
    const observationId = sha256(["omni-chat-tool-observation-v1", brainId, provenance.chatTurnId, provenance.neuralActionId,
      provenance.actionEventId, executionId, provenance.toolId, provenance.action, provenance.completedAt, payloadSha256].join("\0"));
    if (!mini || mini.payloadSha256 !== payloadSha256 || mini.payloadBytes !== Buffer.byteLength(payloadJson) || mini.observationId !== observationId ||
        mini.turnId !== provenance.chatTurnId || mini.actionEventId !== provenance.actionEventId || mini.neuralActionId !== provenance.neuralActionId ||
        receipt.sourceIdentity !== sha256([brainId, evidenceId, "mini-action-result-v1"].join("\0")) || mini.regions.length !== selected.descriptor.regions.length ||
        !committed || committed.suspendedCheckpointId || committed.descriptor.sha256 !== selected.descriptor.sha256 ||
        committed.selectedRootSha256 !== receipt.connectedMiniSelectedRootSha256)
      throw new Error("Connected Mini did not select the exact measured original tool outcome receipt.");
    return receipt;
  }

  resumeCompletedActionLearning(brainId: string): void {
    if (!this.instanceLifecycle.canRun(brainId)) return;
    if (!this.ownsCompletedActionLearning(brainId) || this.backgroundLearningSuspendedForLaunch || this.pausedChatLearning.has(brainId) || this.nativeUnlearningSourcePauses.has(brainId)) return;
    if (this.actionEvidenceDrains.has(brainId)) return;
    const timer = this.actionEvidenceRetries.get(brainId);
    if (timer) { clearTimeout(timer); this.actionEvidenceRetries.delete(brainId); }
    const operation = (async () => {
      const store = this.actionEvidenceStore(brainId);
      try {
        const owner = await this.repository.get(brainId); // never resurrect a removed owner through a retry timer
        if (!owner.config.onlineLearning) return;
        const connectedMini = owner.config.nativeArchitecture?.formatVersion === 9;
        for (const job of await store.pending()) {
          if (!this.instanceLifecycle.canRun(brainId) || !this.ownsCompletedActionLearning(brainId) || this.pausedChatLearning.has(brainId) || this.nativeUnlearningSourcePauses.has(brainId)) break;
          if (connectedMini && !this.connectedMiniUtilityEvidence(job)) continue;
          const turnId = typeof job.provenance.chatTurnId === "string" ? job.provenance.chatTurnId : undefined;
          if (!await this.repository.automaticLearningSourceAllowed(brainId, "host-evidence", job.evidenceId, job.evidenceSha256, turnId)) continue;
          job.attempts += 1; job.updatedAt = new Date().toISOString();
          await store.save(job);
          try {
            if (!job.receipt) {
              if (await actionEvidenceFileHash(store.evidencePath(job.evidenceId)) !== job.evidenceSha256) throw new Error("Completed evidence file changed before neural learning.");
              const receipt = await withBrainWrite(this.repository, brainId, async () => {
                if (!this.instanceLifecycle.canRun(brainId) || !this.ownsCompletedActionLearning(brainId) || this.pausedChatLearning.has(brainId) ||
                    this.nativeUnlearningSourcePauses.has(brainId)) throw new Error("This evidence owner's background learning is paused.");
                if (!await this.repository.automaticLearningSourceAllowed(brainId, "host-evidence", job.evidenceId, job.evidenceSha256, turnId))
                  throw new Error("This exact completed source is excluded from automatic learning.");
                await this.preflightStart(brainId, { selectActiveRuntime: false });
                if (connectedMini) return this.learnConnectedMiniActionEvidence(job, store.evidencePath(job.evidenceId));
                let selectedImage: WebImageSelection | undefined;
                if (job.provenance.toolId === "web.fetch" && job.provenance.action === "inspect-image" && job.provenance.executionState === "complete") {
                  if (!this.webImageObservationValidator) throw new Error("Selected image native admission is unavailable.");
                  selectedImage = await readWebImageActionEvidence(store.evidencePath(job.evidenceId), brainId, job.evidenceId, job.executionId, job.evidenceSha256,
                    async bytes => { if (!hasTextMemoryHeadroom(bytes) || freemem() - memoryReserveBytes() < bytes) throw new Error("Selected image action descriptor awaits transfer RAM."); });
                  await this.webImageObservationValidator(brainId, selectedImage.turnId, selectedImage);
                }
                const learned = await this.engine.request<CompletedActionEvidenceReceipt>("learn_action_result", {
                  brainId, evidenceId: job.evidenceId, executionId: job.executionId,
                  evidencePath: store.evidencePath(job.evidenceId), evidenceSha256: job.evidenceSha256,
                  provenance: job.provenance, ...(job.mergeContinuation ? { mergeContinuation: job.mergeContinuation } : {}),
                  storagePath: this.repository.brainDirectory(brainId)
                }, ENGINE_REQUEST_NO_DEADLINE, undefined, "background", {
                  requestId: job.evidenceId, owner: "training", label: "Confirmed action evidence learning", brainId
                });
                if (selectedImage && (!learned.webImage || learned.webImage.selectionSha256 !== selectedImage.selectionSha256 || learned.webImage.referenceId !== selectedImage.reference.id ||
                  learned.webImage.sourceSha256 !== selectedImage.download.sha256 || learned.webImage.sourceBytes !== selectedImage.download.bytes)) throw new Error("Selected image result has no matching native pixel-learning receipt.");
                return learned;
              });
              job.receipt = validateActionEvidenceReceipt(receipt, job);
              await store.save(job); // native committed receipt survives route retry/lost host ACK
            }
            if (job.route && !job.routeComplete && !job.routeDisposition) {
              if (connectedMini) {
                // The consequence was learned; the separate route head was
                // not. No native effect or route trainer is called here.
                job.routeDisposition = "unsupported-connected-mini";
              } else {
                if (!this.ownsCompletedActionLearning(brainId) || this.pausedChatLearning.has(brainId) || this.nativeUnlearningSourcePauses.has(brainId)) throw new Error("Tool-route evidence remains pending for its exact identity.");
                const chatTurnId = job.route.chatTurnId ?? (typeof job.provenance.chatTurnId === "string" ? job.provenance.chatTurnId : undefined);
                const route = await this.learnToolRouteOutcome(brainId, { ...job.route, ...(chatTurnId ? { chatTurnId } : {}) }, undefined, "background");
                if (route?.reason === "forgetting-source-refused" && !route.processed && !route.applied) {
                  job.routeDisposition = "forgetting-source-refused";
                } else job.routeComplete = true; // actual event ID is native-idempotent
              }
            }
            job.state = "complete"; job.error = undefined; job.updatedAt = new Date().toISOString();
            await store.save(job);
          } catch (error) {
            job.error = error instanceof Error ? error.message : String(error); job.updatedAt = new Date().toISOString();
            await store.save(job);
            const detail = error instanceof EngineRequestError ? objectRecord(error.data) : undefined;
            // Preserve the original job and evidence; a local data-policy
            // refusal must not block later jobs or arm a transport retry.
            if (error instanceof EngineRequestError && error.code === -32062 && detail?.automaticActionResultRefused === true &&
                detail.evidenceId === job.evidenceId && (detail.reason === "excluded-span" || detail.reason === "scan-unverified")) continue;
            if (connectedMini && error instanceof EngineRequestError && error.code === -32061 &&
                detail?.connectedMiniUnpairedActionResult === true && detail.evidenceId === job.evidenceId) continue;
            if (connectedMini && detail?.reloadRequired === true) return; // exact job remains pending until the next explicit Load
            throw error;
          }
        }
      } catch {
        // Retry learning, never the external effect, with its original immutable
        // evidence/transaction identity. No interrupted turn AbortSignal escapes.
        if (!this.ownsCompletedActionLearning(brainId) || this.nativeUnlearningSourcePauses.has(brainId) || !await lstat(join(this.repository.brainDirectory(brainId), "engine")).catch(() => undefined)) return;
        const retry = setTimeout(() => { this.actionEvidenceRetries.delete(brainId); this.resumeCompletedActionLearning(brainId); }, 15_000);
        retry.unref?.(); this.actionEvidenceRetries.set(brainId, retry);
      }
    })().finally(() => this.actionEvidenceDrains.delete(brainId));
    this.actionEvidenceDrains.set(brainId, operation);
  }

  selectCompletedActionLearningOwner(brainId: string): void {
    if (isSideChatForkId(brainId)) return;
    this.resumeNativeImaginationPublications(brainId);
    if (this.engine.independentBrainWorkers) {
      this.completedActionLearningOwners.add(brainId);
      this.resumeCompletedActionLearning(brainId);
      this.resumePendingChatLearning(brainId);
      return;
    }
    const previous = this.completedActionLearningOwner;
    if (previous && previous !== brainId) {
      const timer = this.actionEvidenceRetries.get(previous);
      if (timer) { clearTimeout(timer); this.actionEvidenceRetries.delete(previous); }
      this.engine.cancelBackgroundRequest?.(previous, "learn_action_result");
      this.engine.cancelBackgroundRequest?.(previous, "learn_tool_route_outcome");
      this.engine.cancelBackgroundRequest?.(previous, "consolidate_chat_learning");
      const replayTimer = this.chatSlowLearningTimers.get(previous);
      if (replayTimer) { clearTimeout(replayTimer); this.chatSlowLearningTimers.delete(previous); }
    }
    this.completedActionLearningOwner = brainId;
    this.resumeCompletedActionLearning(brainId);
    this.resumePendingChatLearning(brainId);
  }

  neuralToolSchemas(brain: BrainDocument, nativeVoiceTurn = false): Array<{
    id: string;
    actions: readonly string[];
    grant: ToolPermissionLevel;
    inputSchema?: Record<string, unknown>;
    actionInputSchemas?: Record<string, Record<string, unknown>>;
  }> {
    return enabledToolSchemas(brain, this.externalToolSchemas)
      .filter(schema => nativeVoiceTurn || schema.id !== VOICE_TRANSCRIPT_TOOL);
  }

  /** Read-only Main review for the native agent family. This does not Load or grant a Worker. */
  async planNativeAgentFamilyResources(brainId: string): Promise<{
    plan: WorkingMemoryResourcePlan;
    connected?: SavedMiniConnectedRuntimePlan;
  }> {
    const brain = await this.repository.get(brainId, false);
    const { config } = brain;
    if (config.nativeArchitecture?.formatVersion === 9 && brain.readiness.state !== "ready")
      throw new Error("Connected Mini agent capacity requires a ready saved brain.");
    const saved = config.nativeArchitecture?.formatVersion === 9 ? this.repository.connectedMiniChatSource(brain) : undefined;
    const paused = saved?.suspendedCheckpointId ? await this.inspectNativeInstance(brainId) : undefined;
    if (paused && (paused.resume?.checkpointId !== saved?.suspendedCheckpointId || paused.connectedMini?.selectedRootSha256 !== saved?.selectedRootSha256))
      throw new Error("Connected Mini agent capacity lost its exact still-selected parent frontier.");
    const connected = await this.reviewConnectedMiniRuntime(brain, paused);
    if (connected) return { plan: connected.rcc, connected };
    return { plan: await this.planWorkingMemory({ brainId, mode: "manual",
      requestedItems: String(config.workingMemorySlots), requestedContextTokens: String(config.contextWindowTokens),
      systemRamMode: config.systemRamMode, systemRamSharePercent: config.systemRamSharePercent,
      storagePoolMode: config.storagePoolMode, storagePoolBytes: String(config.storagePoolBytes),
      deviceResources: config.deviceResources }) };
  }

  /** The claimed effect owns both its saved action and private admission.
   * This always reviews the existing parent grant; it never replaces it or Loads. */
  async prepareBestWorkAgentSpawn(effect: BestWorkDeferredEffect, args: Record<string, unknown>, signal: AbortSignal): Promise<{
    requireCurrent(): void;
    preflight(): Promise<void>;
  } | undefined> {
    return this.prepareConnectedMiniSelectedAgent(effect, "spawn", args, signal);
  }

  prepareBestWorkAgentStart(effect: BestWorkDeferredEffect, args: Record<string, unknown>, signal: AbortSignal) {
    return this.prepareConnectedMiniSelectedAgent(effect, "start", args, signal);
  }

  private requireConnectedMiniAgentNativeOwner(effect: BestWorkDeferredEffect, proof: ConnectedMiniBestWorkAgentProof,
    allowCarry = false): void {
    proof.requireFiles();
    const id = effect.brainId, registry = this.sharedResources, current = registry?.activeRuntimeEpoch(id);
    if (!registry || current === undefined || this.engine.pidForBrain(id) !== proof.workerPid)
      throw new Error("Connected Mini selected agent lost the original paused Worker or RCC grant.");
    const handoff = proof.protocol === "start" ? this.checkpointAgentRamHandoffs.get(id) : undefined;
    if (handoff) {
      // During the actual signed RAM transition only its quiescent review
      // callbacks may see an unreleased epoch; no new child can start here.
      if (!allowCarry || handoff.wait.effect !== effect || handoff.authority.workerPid !== proof.workerPid)
        throw new Error("Connected Mini Start is still settling its original checkpoint RAM review.");
      if (handoff.selection && (current === handoff.selection.epoch || handoff.rollbackRequested &&
          current === registry.requireRestoredRuntimeSelection(handoff.selection))) return;
    }
    registry.requireSynchronized();
    if (current !== (this.connectedMiniAgentRamEpochs.get(effect) ?? proof.originalEpoch) ||
        this.runtimeWorkerEpochs.get(`${id}:${proof.workerPid}`) !== current)
      throw new Error("Connected Mini selected agent lost its exact paused Worker or accepted RCC grant.");
  }

  private async prepareConnectedMiniSelectedAgent(effect: BestWorkDeferredEffect, protocol: "spawn" | "start",
    args: Record<string, unknown>, signal: AbortSignal): Promise<{ requireCurrent(): void; preflight(): Promise<void> } | undefined> {
    const proof = this.connectedMiniAgentProofs.get(effect);
    if (!proof) return undefined; // Stock tiers keep their existing preflight and dispatch.
    requireBestWorkDeferredEffect(effect); requireBestWorkDeferredDispatch(effect);
    signal.throwIfAborted();
    if (effect.inheritedExecutionId !== undefined || !proof.dispatchable || proof.protocol !== protocol || effect.actionId !== proof.actionId ||
        effect.checkpointId !== proof.frontier.checkpointId || effect.turnId !== proof.frontier.turnId ||
        wholeBrainCatalogCanonical(args) !== proof.operands)
      throw new Error("The original Connected Mini agent action is not attached to these exact tool operands; it was not sent again.");
    const requireCurrent = () => {
      signal.throwIfAborted(); requireBestWorkDeferredEffect(effect); this.requireConnectedMiniAgentNativeOwner(effect, proof);
    };
    const preflight = async () => {
      requireCurrent();
      const native = await this.inspectNativeInstance(effect.brainId);
      requireCurrent();
      if (!native.learnedRuntimeResident || native.resumeCompatibility?.compatible !== true ||
          native.connectedMini?.selectedRootSha256 !== proof.rootSha256 || native.connectedMini.architectureSha256 !== proof.architectureSha256 ||
          !sameMiniSpawnFrontier(native.resume, proof.frontier))
        throw new Error("Connected Mini selected agent no longer owns its exact compatible paused parent.");
      const plan = await this.preflightStart(effect.brainId, { selectActiveRuntime: false, connectedMiniLoad: native });
      requireCurrent();
      const planned = plan && this.connectedMiniReviews.get(plan);
      if (!planned?.eligible || planned.resume?.checkpointId !== effect.checkpointId || planned.selectedRootSha256 !== proof.rootSha256)
        throw new Error("Connected Mini selected agent RCC did not review its exact paused parent.");
    };
    requireCurrent();
    return Object.freeze({ requireCurrent, preflight });
  }

  async planWorkingMemory(
    request: WorkingMemoryPlanRequest,
    options: { hardwareTier?: HardwareTier; brainId?: string; architectureChoice?: ArchitectureChoice } = {}
  ): Promise<WorkingMemoryResourcePlan> {
    if (!this.resourcePlanner) {
      throw new Error("The live device resource planner is unavailable.");
    }
    const scopedBrainId = options.brainId ?? request.brainId;
    const brain = scopedBrainId
      ? await this.repository.get(scopedBrainId)
      : undefined;
    const checkpointWait = brain?.config.nativeArchitecture?.formatVersion === 9 ? this.checkpointAgentRamWaits.get(brain.id) : undefined;
    const miniStart = checkpointWait && this.connectedMiniAgentProofs.get(checkpointWait.effect);
    if (brain && checkpointWait && miniStart?.protocol === "start") {
      this.requireCheckpointAgentRamWait(checkpointWait);
      const current = brain.config, mode = request.systemRamMode, percent = mode === "manual" ? request.systemRamSharePercent : 0;
      if (request.brainId !== brain.id || request.mode !== "manual" || request.requestedItems !== String(current.workingMemorySlots) ||
          request.requestedContextTokens !== String(current.contextWindowTokens) || request.storagePoolMode !== current.storagePoolMode ||
          current.storagePoolMode === "manual" && request.storagePoolBytes !== String(current.storagePoolBytes) ||
          mode !== "auto" && mode !== "manual" || typeof percent !== "number" || !Number.isFinite(percent) ||
          mode === "manual" && (percent < 30 || percent > 100))
        throw new Error("Review only the held Connected Mini Start's existing context, disk pool, and requested RAM ceiling.");
      const requested: BrainConfig = { ...current, systemRamMode: mode, systemRamSharePercent: percent,
        ...(request.deviceResources === undefined ? {} : { deviceResources: request.deviceResources }) };
      requireOutputRamOnlyConfiguration(current, requested);
      const native = await this.inspectNativeInstance(brain.id);
      if (!native.learnedRuntimeResident || native.connectedMini?.selectedRootSha256 !== miniStart.rootSha256 ||
          !sameMiniSpawnFrontier(native.resume, miniStart.frontier)) throw new Error("The exact held Connected Mini Start changed before its RAM review.");
      const reviewed = await this.reviewConnectedMiniRuntime({ ...brain, config: requested }, native);
      this.requireCheckpointAgentRamWait(checkpointWait);
      if (!reviewed) throw new Error("Connected Mini held Start has no existing resource review.");
      return reviewed.rcc;
    }
    if (brain?.config.nativeArchitecture?.formatVersion === 9) {
      const current = brain.config;
      if (request.mode !== current.workingMemoryMode || request.spillPoolSelectionId !== undefined ||
          request.architectureChoice !== undefined && request.architectureChoice !== "mini" ||
          options.architectureChoice !== undefined && options.architectureChoice !== "mini" ||
          request.miniBpw !== undefined && request.miniBpw !== current.miniBpw ||
          request.requestedItems !== undefined && request.requestedItems !== String(current.workingMemorySlots) ||
          request.requestedContextTokens !== undefined && request.requestedContextTokens !== String(current.contextWindowTokens))
        throw new Error("Connected Mini keeps its exact saved context and working-memory policy; review RAM or storage only.");
      const requestedPool = request.storagePoolBytes === undefined ? undefined :
        /^[1-9][0-9]*$/.test(request.storagePoolBytes) ? Number(request.storagePoolBytes) : NaN;
      const config = requireConnectedMiniColdResourceConfig(current, { ...current,
        deviceResources: request.deviceResources ?? current.deviceResources,
        systemRamMode: request.systemRamMode ?? current.systemRamMode,
        systemRamSharePercent: request.systemRamSharePercent ?? current.systemRamSharePercent,
        storagePoolMode: request.storagePoolMode ?? current.storagePoolMode,
        storagePoolBytes: requestedPool ?? current.storagePoolBytes });
      const fit = await this.reviewConnectedMiniRuntime({ ...brain, config }, await this.inspectNativeInstance(brain.id), true);
      if (!fit) throw new Error("Connected Mini cold resource review is unavailable.");
      return fit.rcc;
    }
    if (brain && this.usesMiniPrimaryKv(brain.config) && brain.readiness.state !== "ready")
      throw new Error("Finish Mini initialization before reviewing its saved runtime settings.");
    const saved = brain ? await savedRuntimeShape(this.repository.brainDirectory(brain.id), brain.id, brain.config,
      { admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) }) : undefined;
    if (request.personalized !== undefined && typeof request.personalized !== "boolean") throw new Error("Invalid personalized Build choice.");
    if (!brain && request.personalized === true && !this.personalizedBuildMaterials)
      throw new Error("Personalized initial learning is unavailable in this runtime.");
    const facts = !brain && request.personalized === true ? await this.personalizedBuildMaterials!.estimate(true) : undefined;
    const scoped = { ...request, ...(facts ? {
      trainingSourceBytes: exactInitialLearningBytes(request.trainingSourceBytes ?? 0, facts.bytes)
    } : {}), ...(scopedBrainId ? { brainId: scopedBrainId } : {}) };
    const config = brain ? { ...brain.config, ...saved } : undefined;
    const primaryPreview = this.engine.independentBrainWorkers && this.sharedResources !== undefined &&
      config?.nativeArchitecture?.formatVersion === 8 &&
      (scoped.deviceResources ?? config.deviceResources)?.allowStorageSpill === true;
    const planningOptions = {
      architectureChoice: options.architectureChoice,
      hardwareTier: brain ? undefined : options.hardwareTier,
      config: config && !primaryPreview && this.usesMiniPrimaryKv(config)
        ? { ...config, memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0 } : config,
      brainDirectory: brain
        ? this.repository.brainDirectory(brain.id)
        : undefined,
      ...(brain ? { admissionScope: "existing-runtime" as const, enforceContextFloor: false } : {})
    };
    const plan = primaryPreview ? await this.resourcePlanner.planSavedMiniPrimaryKv(scoped, planningOptions)
      : await this.resourcePlanner.plan(scoped, planningOptions);
    if (!brain && request.personalized !== undefined) plan.personalization = {
      enabled: request.personalized, sourceBytes: facts?.bytes ?? 0, ...(facts ? { profileRevision: facts.revision } : {})
    };
    return plan;
  }

  async preflightStart(
    brainId: string,
    options: { selectActiveRuntime?: boolean; connectedMiniLoad?: NativeInstanceStatus;
      onMiniProjectionRamSelected?: (plan: WorkingMemoryResourcePlan, selection: SharedRamSelection) => void } = {}
  ): Promise<WorkingMemoryResourcePlan | undefined> {
    this.requireRuntimeAdmissionOpen();
    this.instanceExecutionGuard?.(brainId);
    await this.retryStoppedAgentCheckpointOutputs(brainId);
    await this.sharedResources?.refreshPendingRuntimeSelections();
    this.sharedResources?.requireSynchronized();
    if (!this.resourcePlanner) return undefined;
    const brain = await this.repository.get(brainId);
    const miniBuild = this.usesMiniPrimaryKv(brain.config) && brain.readiness.state !== "ready";
    if (miniBuild) this.requireMiniPrimaryKvBuild(brain);
    const buildPid = miniBuild ? this.engine.pidForBrain(brainId) : undefined;
    if (miniBuild && buildPid === undefined) throw new Error("Mini initial learning needs its original resident Build Worker.");
    this.sharedResources?.observeSaved(brain.id, brain.config.storagePoolBytes);
    this.sharedResources?.requireSynchronized();
    const connected = await this.reviewConnectedMiniRuntime(brain, options.connectedMiniLoad);
    const plan = miniBuild ? await this.reviewMiniPrimaryKvBuild(brain) : connected?.rcc ?? await this.reviewMiniPrimaryKvRuntime(brain) ?? await this.resourcePlanner.plan(
      {
        // Startup must validate the persisted selection, not silently resize
        // an Auto/Extended instance to today's recommendation.
        brainId,
        mode: "manual",
        requestedItems: String(brain.config.workingMemorySlots),
        requestedContextTokens: String(brain.config.contextWindowTokens),
        systemRamMode: brain.config.systemRamMode,
        ...(brain.config.systemRamMode === "manual"
          ? { systemRamSharePercent: brain.config.systemRamSharePercent }
          : {})
      },
      {
        config: brain.config,
        brainDirectory: this.repository.brainDirectory(brain.id),
        admissionScope: "existing-runtime",
        enforceContextFloor: false
      }
    );
    if (!plan.allowed || connected?.eligible === false) {
      throw new Error(`This mind cannot start safely: ${(connected?.blockers ?? plan.blockers).join(" ")}`);
    }
    if (options.selectActiveRuntime !== false) {
      // Output custody pins the originally issued RAM epoch. Inspection or a
      // background preflight cannot replace it outside explicit RAM review.
      const requireCurrent = (): void => {
        if (miniBuild) {
          this.requireMiniPrimaryKvBuild(brain);
          if (this.engine.pidForBrain(brainId) !== buildPid) throw new Error("Mini initial learning lost its original resident Build Worker.");
        }
        if (this.pendingChatOutputExpectations.has(brainId))
          throw new Error("The pending reply retains its runtime selection; receive it or explicitly review more RAM before starting other work.");
        if ([...this.liveChatTurns.values()].some(turn => turn.brainId === brainId && turn.checkpointAgentOutputs?.size))
          throw new Error("The held Best Work batch retains its runtime selection. Finish or review that exact turn first.");
      };
      requireCurrent();
      if (!this.miniPrimaryKvRuntimes.has(brainId) && !(miniBuild && this.requireMiniBuildTrainingSpillRuntime(brain, plan))) {
        const selection = await this.admitRuntimePlan(brain.id, brain.config, plan, false, undefined, requireCurrent);
        if (selection && (connected || brain.config.nativeArchitecture?.formatVersion === 8 && !this.usesMiniPrimaryKv(brain.config)))
          options.onMiniProjectionRamSelected?.(plan, selection);
      }
      if (!miniBuild) this.selectCompletedActionLearningOwner(brain.id);
    }
    return plan;
  }

  private async admitRuntimePlan(brainId: string, config: BrainConfig, plan: WorkingMemoryResourcePlan,
    preserveExistingDevices = false, selected?: (selection: SharedRamSelection) => void,
    requireCurrent?: () => void, checkpointCarry?: CheckpointAgentRamCarry): Promise<SharedRamSelection | undefined> {
    const miniRamIncrease = config.nativeArchitecture?.formatVersion === 8 && config.deviceResources?.allocations
      .some(row => row.deviceId === "ram:system" && row.enabled && row.autoIncrease);
    if (miniRamIncrease && (!this.sharedResources || !this.engine.independentBrainWorkers))
      throw new Error("Mini RAM auto-increase needs its current managed Worker and shared resource grant.");
    if (!this.sharedResources) return undefined;
    let selection: SharedRamSelection;
    const admission = this.connectedMiniReviews.has(plan)
      ? this.resourcePlanner!.runtimeRamAdmissionForPlan(plan, config.storagePoolBytes)
      : runtimeRamAdmission(plan);
    if (miniRamIncrease && !admission.autoIncrease) throw new Error("Mini RAM auto-increase needs its exact reviewed allocation plan.");
    if (!this.engine.independentBrainWorkers) {
      selection = this.sharedResources.selectActiveRuntime(brainId, config.storagePoolBytes, admission.maximumBytes, requireCurrent, checkpointCarry);
    } else {
      this.engine.prepareBrainOwner(brainId); // Identity only; no worker/RPC/model load.
      selection = await this.sharedResources.admitRuntime(brainId, config.storagePoolBytes, admission.maximumBytes, {
        mode: admission.mode, physicalCeilingBytes: plan.resources.safeRamPoolBytes,
        availableRamBytes: plan.resources.availableSafeRamBytes, minimumAdditionalBytes: admission.minimumBytes,
        minimumBudgetBytes: admission.minimumBytes, demandBytes: admission.demandBytes
      }, requireCurrent, checkpointCarry);
    }
    selected?.(selection);
    const ultra = String(config.nativeArchitecture?.hardwareTier ?? plan.nativeArchitecture?.hardwareTier ?? plan.architecture?.hardwareTier ?? "") === "ultra-workstation";
    if (preserveExistingDevices || ultra || plan.deviceResources !== undefined) {
      try {
        if (preserveExistingDevices) {
          if (ultra && !selection.previousDevices?.length) throw new Error("Reply RAM recovery requires its existing Ultra device declarations.");
          if (selection.previousDevices?.length) this.sharedResources.declareActiveRuntimeDevices(selection, selection.previousDevices.map(row => ({
            deviceId: row.device_id, executionDevice: row.execution_device, memoryGroupId: row.memory_group_id,
            ceilingBytes: row.ceiling, sharedWithRam: row.shared_with_ram === 1
          })));
        } else {
          if (!this.resourcePlanner) throw new Error("Device admission requires its main-owned resource planner.");
          this.sharedResources.declareActiveRuntimeDevices(selection, this.resourcePlanner.runtimeDeviceDeclarations(plan));
        }
      } catch (error) {
        this.sharedResources.rollbackSelection(selection);
        throw error;
      }
    }
    return selection;
  }

  private async increasePendingOutputRam(current: BrainDocument, savedConfig: BrainConfig, desiredConfig: BrainConfig,
    plan: WorkingMemoryResourcePlan, expectation: ChatOutputReceiveExpectation, guard?: ResourceConfigurationGuard): Promise<BrainDocument> {
    const registry = this.sharedResources;
    if (!registry) throw new Error("Reply RAM recovery awaits its actual shared resource registry.");
    if (resourceConfigurationHash(savedConfig) === resourceConfigurationHash(current.config))
      throw new Error("Choose a larger RAM allocation explicitly; the pending reply does not automatically raise its ceiling.");
    const oldBudget = registry.status().activeRuntimeBudgets.find(row => row.brainId === current.id)?.budgetBytes;
    if (oldBudget === undefined || plan.resources.systemRamBudgetBytes <= oldBudget)
      throw new Error("The pending reply requires an explicitly larger RAM ceiling; its original state has been retained.");
    const actualCore = this.actualCoreForOutputBudget(expectation);
    const mainOnlyRam = actualCore ? !actualCore.outputBudgetNeedsWorker(expectation) : false;
    if (mainOnlyRam) actualCore!.requireMainOnlyBudgetRecovery(expectation);
    const agentReview = this.beginAgentParentOutputReview(expectation);
    let ramAuthority: ChatOutputRamAuthority | undefined;
    let previousEpoch: number;
    try {
      ramAuthority = mainOnlyRam ? undefined : await this.engine.queryChatOutputRamSource(expectation, new AbortController().signal);
      previousEpoch = await expectation.prepareReviewedBudgetIncrease();
      if (previousEpoch !== agentReview.previousEpoch) throw new Error("Parent RAM review changed its original selected epoch.");
      this.prepareAgentParentOutputReview(agentReview);
    } catch (error) {
      try { await this.cancelAgentParentOutputReview(agentReview); }
      catch (cleanupError) {
        if (error instanceof Error) Object.assign(error, { recoverable: true, replyConfigurationPending: true,
          retirementOwner: agentReview, cleanupError });
      }
      throw error;
    }
    let selection: SharedRamSelection | undefined;
    const previous = this.reviewedOutputConfigurations.get(current.id);
    const pending: ReviewedOutputConfiguration = { expectation, workerConfig: previous?.workerConfig ?? current.config,
      desiredConfig, savedConfig, mainOnlyRam, ramAuthority, agentReview };
    try {
      await assertResourceConfiguration(current.config, guard); await guard?.applying?.();
      await assertResourceConfiguration(current.config, guard);
      selection = await this.admitRuntimePlan(current.id, { ...savedConfig, storagePoolBytes: current.config.storagePoolBytes }, plan, true,
        value => {
          selection = value;
          pending.handoff = { previousEpoch, selection: value, previousConfig: current.config, previous, mainAccepted: false, kind: undefined };
          // Own the issued epoch BEFORE any fallible device publication or
          // rollback. An uncertain restore must remain retryable, not local.
          this.reviewedOutputConfigurations.set(current.id, pending);
        });
      await assertResourceConfiguration(current.config, guard);
      if (!selection || selection.previousOwner?.epoch !== previousEpoch || selection.selectedBytes <= oldBudget)
        throw new Error("Reviewed reply RAM increase did not preserve its actual previous owner/grant.");
      const saved = await this.repository.save({ ...current, config: savedConfig });
      await this.settleReviewedOutputConfigurationHandoff(current.id);
      // Closing the final real review can synchronously finish the Core and
      // apply its retained full settings. Do not return the earlier RAM-only
      // document over that newer actual commit.
      return this.pendingChatOutputs.has(current.id) ? saved : this.repository.get(current.id);
    } catch (error) {
      if (this.reviewedOutputConfigurations.get(current.id)?.handoff) {
        // Includes a lost atomic-save acknowledgement: read the actual saved
        // hash and either accept that exact grant or restore the prior epoch.
        try { await this.settleReviewedOutputConfigurationHandoff(current.id); }
        catch (recoveryError) {
          if (error instanceof Error) Object.assign(error, { recoverable: true, replyConfigurationPending: true, recoveryError });
        }
      } else if (pending.acceptedRamEpoch !== undefined) {
        // A later notification/presentation fault cannot roll an actually
        // accepted, saved RAM choice back against the same live Worker.
        if (error instanceof Error) Object.assign(error, { recoverable: true, replyConfigurationPending: true });
      } else if (selection) {
        registry.rollbackSelection(selection); await registry.refreshPendingRuntimeSelections(); registry.requireSynchronized();
        const restored = registry.requireRestoredRuntimeSelection(selection);
        expectation.acceptReviewedBudgetEpoch(previousEpoch, restored);
        this.acceptAgentParentOutputReview(agentReview);
        if (previous?.acceptedRamEpoch !== undefined) previous.acceptedRamEpoch = restored;
        const output = this.pendingChatOutputs.get(current.id);
        if (!output?.headerRefresh) await this.completeAgentParentOutputReview(expectation);
        this.notifyChatOutputRecoveryIfHeld(expectation);
      } else await this.cancelAgentParentOutputReview(agentReview);
      throw error;
    }
  }

  private async settleCheckpointAgentRamHandoff(handoff: CheckpointAgentRamHandoff): Promise<BrainDocument | undefined> {
    const registry = this.sharedResources, id = handoff.wait.owner.brainId, selection = handoff.selection;
    handoff.requireOwner();
    if (!registry || !selection || this.checkpointAgentRamHandoffs.get(id) !== handoff)
      throw new Error("Best Work RAM handoff lost its exact issued selection.");
    const actual = await this.repository.get(id), hash = resourceConfigurationHash(actual.config);
    let kind: "increase" | "restoration", epoch: number, ramPercent: number;
    if (hash === resourceConfigurationHash(handoff.requestedConfig) && !handoff.rollbackRequested) {
      kind = "increase"; epoch = selection.epoch; ramPercent = actual.config.systemRamSharePercent;
    } else if (hash === resourceConfigurationHash(handoff.previousConfig) && !handoff.registryAccepted &&
      (!handoff.workerReview || handoff.workerReview.body.kind === "restoration")) {
      kind = "restoration";
      if (!handoff.rollbackRequested) { handoff.rollbackRequested = true; registry.rollbackSelection(selection); }
      await registry.refreshPendingRuntimeSelections(); registry.requireSynchronized();
      epoch = registry.requireRestoredRuntimeSelection(selection);
      ramPercent = actual.config.systemRamMode === "manual" ? actual.config.systemRamSharePercent : 0;
    } else throw new Error("Best Work RAM handoff found a different saved resource configuration; the batch remains held.");
    handoff.requireOwner();
    if (!handoff.workerApplied) {
      const review = handoff.workerReview ??= registry.createCheckpointAgentRamWorkerReview(handoff.carry, selection,
        handoff.query, handoff.authority, kind, ramPercent);
      if (review.body.newEpoch !== epoch || review.body.kind !== kind) throw new Error("Best Work RAM review cannot change its signed original choice.");
      registry.publishCheckpointAgentRamWorkerReview(review);
      await this.engine.applyBestWorkCheckpointRamReview(handoff.query, review.token, review.body, handoff.requireOwner);
      handoff.workerApplied = true;
    }
    if (!handoff.registryAccepted) {
      registry.acceptCheckpointAgentRamCarry(handoff.carry, selection, epoch);
      handoff.registryAccepted = true;
    }
    const connected = this.connectedMiniAgentProofs.get(handoff.wait.effect);
    if (connected) {
      if (connected.protocol !== "start" || connected.workerPid !== handoff.authority.workerPid)
        throw new Error("Connected Mini RAM review cannot replace another agent operation's Worker.");
      this.connectedMiniAgentRamEpochs.set(handoff.wait.effect, epoch);
      this.runtimeWorkerEpochs.set(`${id}:${connected.workerPid}`, epoch);
    }
    if (handoff.workerReview) registry.retireCheckpointAgentRamWorkerReview(handoff.workerReview);
    this.checkpointAgentRamHandoffs.delete(id);
    if (kind === "increase") {
      handoff.wait.resolve();
      return actual;
    }
    // Neither the user nor the Worker accepted a larger ceiling. Restore the
    // exact cohort but keep its action held for another explicit review.
    return undefined;
  }

  private async increaseCheckpointAgentRam(current: BrainDocument, requested: BrainConfig, plan: WorkingMemoryResourcePlan,
    wait: CheckpointAgentRamWait, guard?: ResourceConfigurationGuard): Promise<BrainDocument> {
    this.requireCheckpointAgentRamWait(wait);
    const registry = this.sharedResources, id = current.id;
    const oldBudget = registry?.status().activeRuntimeBudgets.find(row => row.brainId === id)?.budgetBytes;
    if (!registry || oldBudget === undefined || requested.systemRamMode !== "manual" ||
        plan.resources.systemRamBudgetBytes <= oldBudget || resourceConfigurationHash(requested) === resourceConfigurationHash(current.config))
      throw new Error("Choose an explicitly larger RAM allocation for this exact held Best Work turn.");
    const scopes = Object.freeze([...(wait.owner.checkpointAgentOutputs ?? [])]);
    const requireReview: CheckpointAgentRamGuard = cohort => this.requireCheckpointAgentRamReviewGuard(requireReview, cohort);
    this.checkpointAgentRamGuards.set(requireReview, { wait, scopes });
    const requireOwner = () => this.requireCheckpointAgentRamReviewGuard(requireReview, scopes);
    const query = this.checkpointAgentRamQuery(wait.effect);
    const authority = await this.engine.queryBestWorkCheckpointRamSource(query, wait.scope.environment.workerPid, requireOwner);
    if (authority.epoch !== wait.scope.environment.runtimeEpoch || authority.budget !== oldBudget ||
        authority.mainPid !== process.pid || authority.mainSession !== registry.inventorySession)
      throw new Error("Best Work RAM source changed its original Worker, budget or allocation epoch.");
    requireOwner();
    const carry = registry.prepareCheckpointAgentRamCarry(scopes, requireReview);
    const handoff: CheckpointAgentRamHandoff = { wait, scopes, carry, query, authority,
      previousConfig: current.config, requestedConfig: requested, requireOwner };
    this.checkpointAgentRamHandoffs.set(id, handoff);
    try {
      await assertResourceConfiguration(current.config, guard); await guard?.applying?.();
      await assertResourceConfiguration(current.config, guard);
      const selected = await this.admitRuntimePlan(id, requested, plan, true, value => { handoff.selection = value; }, requireOwner, carry);
      if (!selected || selected !== handoff.selection || selected.previousOwner?.epoch !== authority.epoch || selected.selectedBytes <= oldBudget)
        throw new Error("The reviewed Best Work allocation did not actually increase its original budget.");
      requireOwner();
      const connected = this.connectedMiniAgentProofs.get(wait.effect);
      if (connected?.protocol === "start") await this.repository.saveConnectedMiniCheckpointRamConfig(id, current.config, requested,
        connected.rootSha256, connected.frontier.checkpointId, requireOwner, guard?.signal);
      else await this.repository.save({ ...current, config: requested });
    } catch (error) {
      if (!handoff.selection) {
        registry.cancelCheckpointAgentRamCarry(carry);
        this.checkpointAgentRamHandoffs.delete(id);
      } else {
        // A lost save ACK must be reconciled against the actual document, not
        // guessed from an exception or replaced by another RAM selection.
        try {
          const completed = await this.settleCheckpointAgentRamHandoff(handoff);
          if (completed) return completed;
        } catch (settlementError) {
          if (error instanceof Error) Object.assign(error, { recoverable: true, settlementError });
        }
      }
      throw error;
    }
    const completed = await this.settleCheckpointAgentRamHandoff(handoff);
    if (!completed) throw new Error("The original RAM ceiling was restored; the selected agent batch remains held.");
    return completed;
  }

  /**
   * Apply Device & runtime settings as one preflighted desktop/worker update.
   * The worker is updated before the desktop commit so a rejected policy can
   * never become the configuration restored on the next app launch.
   */
  async updateConfig(brainId: string, config: BrainConfig, guard?: ResourceConfigurationGuard,
    scope?: BrainResourceUpdateScope): Promise<BrainDocument> {
    await this.sharedResources?.refreshPendingRuntimeSelections();
    return withBrainWrite(this.repository, brainId, async () => {
      await this.settleReviewedOutputConfigurationHandoff(brainId);
      await this.settleAgentParentOutputReviewPreparation(brainId);
      const current = await this.repository.get(brainId);
      if (this.usesMiniPrimaryKv(current.config) && current.readiness.state !== "ready")
        throw new Error("Finish Mini initialization before changing its reviewed Build settings.");
      await assertResourceConfiguration(current.config, guard);
      const pendingOutput = this.chatOutputBudgetRecovery(brainId);
      const checkpointWait = this.checkpointAgentRamWaits.get(brainId);
      if (scope && (!checkpointWait || checkpointWait.owner.turnId !== scope.bestWorkRamTurnId || pendingOutput))
        throw new Error("This Best Work RAM request does not match the currently held turn.");
      if (!scope && !pendingOutput && [...this.liveChatTurns.values()].some(turn => turn.brainId === brainId && turn.checkpointAgentOutputs?.size))
        throw new Error("Only a scoped RAM increase for the held Best Work turn can change its runtime selection.");
      if (scope && this.checkpointAgentRamHandoffs.has(brainId)) {
        const pending = this.checkpointAgentRamHandoffs.get(brainId)!;
        if (resourceConfigurationHash(config) !== resourceConfigurationHash(pending.requestedConfig))
          throw new Error("Finish the previously reviewed Best Work RAM choice before changing it again.");
        const completed = await this.settleCheckpointAgentRamHandoff(pending);
        if (completed) return completed;
        throw new Error("The original RAM ceiling was restored; review the held turn again.");
      }
      const native = await this.inspectNativeInstance(brainId);
      const runtimeLoaded = this.instanceLifecycle.isLoaded(brainId);
      if (typeof config !== "object" || config === null || Array.isArray(config)) {
        throw new Error("Invalid brain configuration.");
      }
      if (!["auto", "manual"].includes(config.systemRamMode)) {
        throw new Error("System RAM mode must be Auto or Manual.");
      }
      if (!["auto", "manual"].includes(config.storagePoolMode)) {
        throw new Error("Storage pool mode must be Auto or Manual.");
      }
      if (
        !Number.isSafeInteger(config.storagePoolBytes) ||
        config.storagePoolBytes < 0 ||
        (config.storagePoolMode === "manual" && config.storagePoolBytes < 1)
      ) {
        throw new Error("The shared storage pool must be a positive byte size.");
      }
      if (
        config.systemRamMode === "manual" &&
        (!Number.isFinite(config.systemRamSharePercent) ||
          config.systemRamSharePercent < 30 ||
          config.systemRamSharePercent > 100)
      ) {
        throw new Error("Manual system RAM must be between 30% and 100% of the safe pool.");
      }
      if (!["auto", "extended", "manual"].includes(config.workingMemoryMode)) {
        throw new Error("Invalid working-memory policy.");
      }
      if (!Number.isSafeInteger(config.workingMemorySlots) || config.workingMemorySlots < 1) {
        throw new Error("Working-memory capacity must be a positive safe integer.");
      }
      if (!Number.isSafeInteger(config.contextWindowTokens) || config.contextWindowTokens < 8) {
        throw new Error("Active context must contain at least eight tokens.");
      }
      if (!Number.isSafeInteger(native.minimumContextTokens) || native.minimumContextTokens < 0) throw new Error("The current execution context occupancy is unavailable.");
      if (config.contextWindowTokens < native.minimumContextTokens) throw new Error(`The paused execution already uses ${native.minimumContextTokens} context tokens. Its context cannot be reduced below that frontier.`);

      if (scope && checkpointWait && current.config.nativeArchitecture?.formatVersion === 9) {
        const proof = this.connectedMiniAgentProofs.get(checkpointWait.effect);
        if (!runtimeLoaded || !proof || proof.protocol !== "start" || native.resumeCompatibility?.compatible !== true ||
            native.connectedMini?.selectedRootSha256 !== proof.rootSha256 || !sameMiniSpawnFrontier(native.resume, proof.frontier))
          throw new Error("Connected Mini RAM recovery needs its original compatible Root-selected Start.");
        requireOutputRamOnlyConfiguration(current.config, config);
        this.requireCheckpointAgentRamWait(checkpointWait);
        const plan = await this.reviewConnectedMiniRuntime({ ...current, config }, native);
        if (!plan?.eligible) throw new Error(`The selected Connected Mini RAM increase is not safe: ${plan?.blockers.join(" ") ?? "review unavailable"}`);
        return this.increaseCheckpointAgentRam(current, config, plan.rcc, checkpointWait, guard);
      }

      if (current.config.nativeArchitecture?.formatVersion === 9) {
        const requireCold = () => {
          this.requireRuntimeAdmissionOpen();
          guard?.signal.throwIfAborted();
          if (this.instanceLifecycle.isLoaded(brainId) || this.engine.pidForBrain(brainId) !== undefined ||
              this.sharedResources?.activeRuntimeEpoch(brainId) !== undefined)
            throw new Error("Unload Connected Mini before saving a different resource policy.");
        };
        if (runtimeLoaded || native.learnedRuntimeResident || pendingOutput || checkpointWait || native.inheritedExecutions?.rootMutationHeld)
          throw new Error("Finish held work and unload Connected Mini before saving a different resource policy.");
        requireCold();
        const requested = requireConnectedMiniColdResourceConfig(current.config, config);
        guard?.assertPlanned?.(requested);
        const review = await this.reviewConnectedMiniRuntime({ ...current, config: requested }, native);
        if (!review?.eligible) throw new Error(`These Connected Mini settings are not safe: ${review?.blockers.join(" ") ?? "review unavailable"}`);
        return this.repository.saveConnectedMiniColdResourceConfig(brainId, current.config, requested, review, requireCold, guard);
      }

      let resolvedConfig = this.repository.prepareConfig({
        ...config,
        ...await savedRuntimeShape(this.repository.brainDirectory(brainId), brainId, current.config,
          { admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) }),
        // Active Mode has its own owner-scoped action. A broad device settings
        // save must never change its eligibility.
        idleCognition: current.config.idleCognition,
        systemRamSharePercent:
          config.systemRamMode === "manual" ? config.systemRamSharePercent : 0
      });
      const primaryKv = this.usesMiniPrimaryKv(resolvedConfig);
      const retiringMiniKv = this.usesMiniPrimaryKv(current.config) && !primaryKv;
      if (retiringMiniKv && resolvedConfig.deviceResources === undefined) {
        // Absence would inherit the old Runtime Root's selected drives at
        // cold Load. Save an explicit empty CPU policy with the zero caps.
        resolvedConfig = { ...resolvedConfig, deviceResources: { version: 1, allocations: [], storageDirectories: [],
          allowStorageSpill: false, autoIncreaseStorage: false } };
      }
      const reviewedRamConfig = resolvedConfig;
      if (primaryKv && current.readiness.state !== "ready") throw new Error("Finish Mini initialization before changing its reviewed Build settings.");
      if (runtimeLoaded && (primaryKv || this.usesMiniPrimaryKv(current.config)))
        throw new Error("Unload Mini before changing a disk-backed context allocation.");
      if ((primaryKv || retiringMiniKv) && (!this.resourcePlanner || !this.sharedResources || !this.engine.independentBrainWorkers))
        throw new Error("Disk-backed Mini settings require the private Main review and managed CPU Worker.");
      const requireRetiredMiniKv = (selected = native) => {
        const registry = this.sharedResources!;
        const epoch = registry.activeRuntimeEpoch(brainId);
        registry.requireSynchronized();
        if (selected.resume || selected.inheritedExecutions?.rootMutationHeld || pendingOutput || checkpointWait)
          throw new Error("Finish or stop the retained Mini turn before switching off storage-backed context.");
        if (selected.learnedRuntimeResident || this.instanceLifecycle.isLoaded(brainId) || this.miniPrimaryKvRuntimes.has(brainId) ||
            this.engine.ownedManagedProcessIds(brainId).length || epoch !== undefined)
          throw new Error("Unload Mini and let its original spill owner retire before switching off storage-backed context.");
      };
      if (retiringMiniKv) requireRetiredMiniKv();
      if (pendingOutput || checkpointWait) requireOutputRamOnlyConfiguration(current.config, reviewedRamConfig);
      let selectedRamBudget: number | undefined;
      let selectedRuntimePlan: WorkingMemoryResourcePlan | undefined;
      let retiringMiniKvRoot: string | undefined;
      if (this.resourcePlanner) {
        const request = {
            // Settings already carries the user's resolved context choice.
            // Revalidate that exact choice instead of silently resizing it.
            brainId,
            mode: primaryKv ? "extended" as const : "manual" as const,
            requestedItems: String(resolvedConfig.workingMemorySlots),
            requestedContextTokens: String(resolvedConfig.contextWindowTokens),
            systemRamMode: resolvedConfig.systemRamMode,
            ...(resolvedConfig.systemRamMode === "manual"
              ? { systemRamSharePercent: resolvedConfig.systemRamSharePercent }
              : {}),
            storagePoolMode: resolvedConfig.storagePoolMode,
            ...(resolvedConfig.storagePoolMode === "manual"
              ? { storagePoolBytes: String(resolvedConfig.storagePoolBytes) }
              : {})
        };
        const runtimeOptions = {
            config: resolvedConfig,
            brainDirectory: this.repository.brainDirectory(brainId),
            admissionScope: "existing-runtime" as const,
            enforceContextFloor: false
        };
        const plan = primaryKv ? await this.resourcePlanner.planSavedMiniPrimaryKv(request, runtimeOptions)
          : await this.resourcePlanner.plan(request, runtimeOptions);
        if (!plan.allowed) {
          throw new Error(`These device settings are not safe: ${plan.blockers.join(" ")}`);
        }
        if (retiringMiniKv) {
          if (!plan.savedMini || plan.resources.configuredMemorySpillBytes !== 0 ||
              plan.context.evidence.contextOffloadBudgetBytes !== 0)
            throw new Error("Switching off storage-backed Mini context requires a checked resident-only allocation.");
          retiringMiniKvRoot = plan.savedMini.metadataSha256;
        }
        selectedRamBudget = plan.resources.systemRamBudgetBytes;
        selectedRuntimePlan = plan;
        resolvedConfig = this.repository.prepareConfig({
          ...resolvedConfig,
          contextWindowTokens: plan.context.selectedTokens,
          memoryOffloadBytes: plan.resources.configuredMemorySpillBytes,
          contextOffloadBudgetBytes: plan.context.evidence.contextOffloadBudgetBytes ?? 0,
          memoryResidentItems: Math.max(1, plan.offload.residentMemoryItems),
          memoryOffloadSlowdownPercent: plan.offload.estimatedSlowdownPercent,
          systemRamMode: plan.resources.systemRamMode,
          systemRamSharePercent:
            plan.resources.systemRamMode === "manual"
              ? plan.resources.systemRamSharePercent
              : 0,
          storagePoolMode: plan.resources.storagePoolMode,
          storagePoolBytes: plan.resources.sharedStoragePoolBytes,
          storageBytesPerSecond: plan.offload.benchmark.storageBytesPerSecond
        });
      }

      guard?.assertPlanned?.(resolvedConfig);
      if (scope && checkpointWait) {
        if (!runtimeLoaded || !selectedRuntimePlan) throw new Error("Best Work RAM recovery needs its existing loaded runtime and verified resource plan.");
        return this.increaseCheckpointAgentRam(current, reviewedRamConfig, selectedRuntimePlan, checkpointWait, guard);
      }
      if (pendingOutput) {
        if (!runtimeLoaded || !selectedRuntimePlan) throw new Error("Reply RAM recovery requires its existing loaded runtime and verified resource plan.");
        return this.increasePendingOutputRam(current, reviewedRamConfig, resolvedConfig, selectedRuntimePlan, pendingOutput, guard);
      }

      const storagePath = this.repository.brainDirectory(brainId);
      this.sharedResources?.observeSaved(current.id, current.config.storagePoolBytes);
      this.sharedResources?.requireSynchronized();
      let resourceSelection: SharedRamSelection | undefined;
      await assertResourceConfiguration(current.config, guard);
      if (runtimeLoaded && selectedRamBudget !== undefined && selectedRuntimePlan) {
        // RAM review must not publish an uncommitted larger disk-pool grant.
        // The existing durable repository observer owns that separate change.
        resourceSelection = await this.admitRuntimePlan(brainId,
          { ...resolvedConfig, storagePoolBytes: current.config.storagePoolBytes }, selectedRuntimePlan);
      }
      try {
        await assertResourceConfiguration(current.config, guard);
        await guard?.applying?.();
        await assertResourceConfiguration(current.config, guard);
        if (runtimeLoaded) await this.engine.request(
          "update_config",
          { brainId, config: resolvedConfig, storagePath },
          300_000
        );
      } catch (error) {
        if (resourceSelection) this.sharedResources?.rollbackSelection(resourceSelection);
        throw error;
      }
      try {
        const updated = {
          ...current,
          name: resolvedConfig.name,
          config: resolvedConfig
        };
        if (!retiringMiniKv) return await this.repository.save(updated);
        return await this.repository.save(updated, true, async () => {
          const selected = await this.inspectNativeInstance(brainId);
          requireRetiredMiniKv(selected);
          const root = join(storagePath, "engine", "brain.json");
          const { raw } = await readWholeBrainCatalogMetadata(root, { signal: guard?.signal,
            admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) });
          if (createHash("sha256").update(raw).digest("hex") !== retiringMiniKvRoot)
            throw new Error("The selected Mini checkpoint changed before saving the resident allocation; review it again.");
          requireRetiredMiniKv(selected);
        });
      } catch (error) {
        // The worker persists its own config, so restore it if the desktop
        // document's atomic commit unexpectedly fails.
        try {
          if (runtimeLoaded) await this.engine.tryRequest(
            "update_config",
            { brainId, config: current.config, storagePath },
            300_000
          );
        } finally {
          this.sharedResources?.observeSaved(current.id, current.config.storagePoolBytes);
          if (resourceSelection) this.sharedResources?.rollbackSelection(resourceSelection);
        }
        throw error;
      }
    }, guard?.signal);
  }

  /** A reviewed companion Best Work preference does not replan device settings.
   * Warm ordinary workers see only this patch; Connected Mini reads the saved
   * outer policy at its next eligible fresh turn, never during Resume. */
  async setBestWorkPreference(brainId: string, preference: { bestWorkEnabled?: boolean; bestWorkExplorationBranches?: number },
    guard: ResourceConfigurationGuard): Promise<BrainDocument> {
    const keys = Object.keys(preference), key = keys[0], enabled = preference.bestWorkEnabled, branches = preference.bestWorkExplorationBranches;
    if (keys.length !== 1 || (key === "bestWorkEnabled" ? typeof enabled !== "boolean" : key !== "bestWorkExplorationBranches" ||
        typeof branches !== "number" || !Number.isSafeInteger(branches) || branches < 1 || branches > 16))
      throw new Error("Choose exactly one valid Best Work preference.");
    return withBrainWrite(this.repository, brainId, async () => {
      this.requireRuntimeAdmissionOpen();
      const brain = await this.repository.get(brainId, false);
      await assertResourceConfiguration(brain.config, guard);
      if (key === "bestWorkEnabled" ? brain.config.bestWorkEnabled === enabled : brain.config.bestWorkExplorationBranches === branches) return brain;
      if (brain.config.nativeArchitecture?.formatVersion === 9) return key === "bestWorkEnabled"
        ? this.repository.saveConnectedMiniHostPreference(brainId, key, enabled!, guard)
        : this.repository.saveConnectedMiniHostPreference(brainId, "bestWorkExplorationBranches", branches!, guard);
      const native = await this.inspectNativeInstance(brainId), loaded = this.instanceLifecycle.isLoaded(brainId);
      if (native.resume || native.inheritedExecutions?.rootMutationHeld || native.learnedRuntimeResident !== loaded ||
          this.chatOutputBudgetRecovery(brainId) || this.checkpointAgentRamWaits.has(brainId))
        throw new Error("Finish the held reply or runtime transition before changing Best Work.");
      const storagePath = loaded ? this.repository.brainDirectory(brainId) : undefined;
      await guard.applying?.(); await assertResourceConfiguration(brain.config, guard);
      if (storagePath) await this.engine.request("update_config", { brainId, storagePath, config: preference }, 300_000);
      try {
        await assertResourceConfiguration(brain.config, guard);
        return await this.repository.save({ ...brain, config: { ...brain.config, ...preference } });
      }
      catch (error) {
        if (storagePath) await this.engine.tryRequest("update_config", { brainId, storagePath, config: key === "bestWorkEnabled"
          ? { bestWorkEnabled: brain.config.bestWorkEnabled ?? false }
          : { bestWorkExplorationBranches: brain.config.bestWorkExplorationBranches ?? 16 } }, 300_000);
        throw error;
      }
    }, guard.signal);
  }

  /**
   * Compatibility entry point for the previous learning setting. Saved
   * brains keep chat learning enabled; private owners can retain a different
   * learning policy. Existing runtime pauses and queued work are separate.
   */
  async setOnlineLearning(brainId: string, enabled: boolean, guard?: ResourceConfigurationGuard): Promise<BrainDocument> {
    if (typeof enabled !== "boolean") {
      throw new Error("Background training must be enabled or disabled.");
    }
    if (!enabled && !isSideChatForkId(brainId)) throw new Error("Chat learning is always on for saved brains.");
    if (enabled && this.backgroundLearningSuspendedForLaunch) {
      throw new Error("Background training is suspended for this app launch.");
    }
    return withBrainWrite(this.repository, brainId, async () => {
      const brain = await this.repository.get(brainId);
      await assertResourceConfiguration(brain.config, guard);
      if (brain.config.onlineLearning === enabled) return brain;
      let updated: BrainDocument;
      if (brain.config.nativeArchitecture?.formatVersion === 9) {
        updated = await this.repository.saveConnectedMiniHostPreference(brainId, "onlineLearning", enabled, guard);
      } else {
        await guard?.applying?.(); await assertResourceConfiguration(brain.config, guard);
        updated = await this.repository.save({ ...brain, config: { ...brain.config, onlineLearning: enabled } });
      }
      if (!enabled) {
        this.pausedChatLearning.add(brainId);
        const timer = this.chatSlowLearningTimers.get(brainId);
        if (timer) {
          clearTimeout(timer);
          this.chatSlowLearningTimers.delete(brainId);
        }
        const stopping = this.engine.cancelBackgroundRequest?.(
          brainId, "consolidate_chat_learning"
        ) ?? false;
        this.engine.cancelBackgroundRequest?.(brainId, "learn_action_result");
        this.engine.cancelBackgroundRequest?.(brainId, "learn_tool_route_outcome");
        this.updateChatParameterLearningRuntime(brainId, {
          state: stopping || this.chatSlowLearning.has(brainId)
            ? "pausing" : "paused",
          error: undefined
        });
      } else {
        this.pausedChatLearning.delete(brainId);
        this.updateChatParameterLearningRuntime(brainId, {
          state: "pending",
          error: undefined
        });
        queueMicrotask(() => this.selectCompletedActionLearningOwner(brainId));
      }
      return updated;
    }, guard?.signal);
  }

  async create(
    request: CreateBrainRequest,
    onBuildEvent?: (event: EngineEvent) => void,
    onBrainPersisted?: (
      brain: BrainDocument,
      foundation: InitialFoundationPlan
    ) => Promise<void>
  ): Promise<BrainDocument> {
    this.requireRuntimeAdmissionOpen();
    const miniRequested = request.config.architectureChoice === "mini" ||
      request.workingMemory?.architectureChoice === "mini";
    const planMiniBpw = request.workingMemory?.miniBpw, configMiniBpw = request.config.miniBpw;
    const selectedMiniBpw = planMiniBpw ?? configMiniBpw;
    if ((selectedMiniBpw !== undefined && (!miniRequested || !isMiniBpwPreset(selectedMiniBpw))) ||
        (planMiniBpw !== undefined && configMiniBpw !== undefined && planMiniBpw !== configMiniBpw)) {
      throw new Error("Mini Build requires one matching, supported BPW preset.");
    }
    const basicRequested = request.config.architectureChoice === "basic" ||
      request.workingMemory?.architectureChoice === "basic";
    if (miniRequested && [request, request.config, request.workingMemory].some(value =>
      value !== undefined && ["nativeArchitecture", "native_architecture", "nativeArchitectureSha256",
        "architecture_choice"].some(key => Object.hasOwn(value, key)))) {
      throw new Error("Mini Build takes only a tier selection; the Main-selected descriptor cannot be supplied by the renderer.");
    }
    // A selector expresses intent; it does not authorize a native source.
    // Only Main's measured plan may issue a format-8 constructor descriptor.
    for (const section of [request.workingMemory, request.config]) {
      requireNoMiniRuntimeEvidence(section?.architectureChoice === "mini"
        ? { ...section, architectureChoice: undefined } : section);
    }
    const personalized = personalizedBuildChoice(request);
    if (personalized && !this.personalizedBuildMaterials) throw new Error("Personalized initial learning requires the current desktop runtime.");
    if (basicRequested && !this.personalizedBuildMaterials && request.initialResources?.length) {
      throw new Error("Basic Build with selected materials requires the Main-owned byte inventory.");
    }
    const personalMaterial = await this.personalizedBuildMaterials?.validatePrepared({ personalized, initialResources: request.initialResources });
    const initialSourceBytes = this.personalizedBuildMaterials
      ? exactInitialLearningBytes(await this.personalizedBuildMaterials.selectedSourceBytes(request.initialResources),
        (request.initialResources ?? []).filter(source => source.kind === "web").length * INITIAL_WEB_CRAWL_RESERVE_BYTES)
      : basicRequested ? 0 : request.workingMemory?.trainingSourceBytes;
    const supplied = request as unknown as Record<string, unknown>;
    if (["origin", "starterUrl", "foundationModelId", "foundationRiskAcknowledged"]
      .some((field) => Object.hasOwn(supplied, field))) {
      throw new Error("Build accepts only the native OmniCortex origin. Remove legacy model fields.");
    }
    const basicWorkingTier = basicRequested ? request.workingMemory?.hardwareTier : undefined;
    for (const tier of [request.hardwareTier, basicWorkingTier]) {
      if (tier && !["micro", "personal", "gpu", "workstation", "ultra-workstation"].includes(tier)) {
        throw new Error("Invalid hardware tier.");
      }
    }
    if (request.hardwareTier === "ultra-workstation") {
      requireUltraWorkstationReady();
      if (miniRequested) throw new Error("The selected Mini architecture conflicts with the Ultra resource path.");
    }
    if (basicRequested && (request.hardwareTier === "ultra-workstation" || basicWorkingTier === "ultra-workstation")) {
      throw new Error("The selected Basic architecture conflicts with the Ultra resource path.");
    }
    const modalities = [...new Set(request.modalities ?? [])];
    if (modalities.some((value) => !["vision", "image", "audio", "video"].includes(value))) {
      throw new Error("Invalid modality selection.");
    }
    if ((request.initialToolPermissions?.length ?? 0) > 100) {
      throw new Error("Too many initial tool permission records.");
    }
    for (const permission of request.initialToolPermissions ?? []) {
      normalizeToolId(permission.toolId);
      if (!["off", "ask", "auto", "full"].includes(permission.level)) {
        throw new Error("Invalid initial tool permission level.");
      }
    }
    const initialResources = (request.initialResources ?? []).map((resource) => {
      if (
        resource?.kind === "selection" &&
        /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(resource.selectionId)
      ) {
        return { kind: "selection" as const, selectionId: resource.selectionId };
      }
      if (resource?.kind !== "web" || typeof resource.url !== "string") {
        throw new Error("Invalid initial learning resource.");
      }
      const url = new URL(resource.url);
      if (!["http:", "https:"].includes(url.protocol) || url.username || url.password) {
        throw new Error("Initial web learning requires a credential-free HTTP(S) URL.");
      }
      url.hash = "";
      return { kind: "web" as const, url: url.toString() };
    });
    // New Mini owns a fixed birth profile. The detected preset is not the
    // native tier we persist or send to the Worker; saved retries use theirs.
    const resolvedTier = miniRequested ? MINI_FRESH_HARDWARE_TIER
      : basicRequested ? BASIC_FRESH_HARDWARE_TIER : request.hardwareTier ?? "personal";
    const memoryMode = request.workingMemory?.mode ??
      request.config.workingMemoryMode ??
      (request.config.extendedWorkingMemory ? "extended" : "auto");
    if (!["auto", "extended", "manual"].includes(memoryMode)) {
      throw new Error("Invalid working-memory policy.");
    }
    if (!this.resourcePlanner) {
      throw new Error("New Build requires live resource preflight.");
    }
    // Fail before creating an initializing document when an earlier committed
    // registry declaration has not synchronized. A second atomic selection
    // still occurs immediately before the worker's first create request.
    this.sharedResources?.requireSynchronized();
    const memoryPlan = await this.resourcePlanner.plan(
      {
        mode: memoryMode,
        architectureChoice: request.workingMemory?.architectureChoice,
        ...(selectedMiniBpw !== undefined ? { miniBpw: selectedMiniBpw } : {}),
        deviceResources: request.config.deviceResources,
        spillPoolSelectionId: request.spillPoolSelectionId,
        requestedItems: request.workingMemory?.requestedItems,
        requestedContextTokens:
          request.workingMemory?.requestedContextTokens,
        acceleratorAvailable:
          request.workingMemory?.acceleratorAvailable,
        systemRamMode:
          request.workingMemory?.systemRamMode ??
          request.config.systemRamMode,
        systemRamSharePercent:
          request.workingMemory?.systemRamSharePercent ??
          request.config.systemRamSharePercent,
        storagePoolMode:
          request.workingMemory?.storagePoolMode ??
          request.config.storagePoolMode,
        storagePoolBytes:
          request.workingMemory?.storagePoolBytes ??
          (request.config.storagePoolMode === "manual"
            ? String(request.config.storagePoolBytes)
            : undefined),
        trainingSourceBytes: initialSourceBytes
      },
      { hardwareTier: resolvedTier, architectureChoice: request.config.architectureChoice, enforceContextFloor: true }
    );
    if (!memoryPlan.allowed) {
      throw new Error(`This mind cannot be built safely: ${memoryPlan.blockers.join(" ")}`);
    }
    if (miniRequested !== (memoryPlan.nativeArchitecture?.formatVersion === 8)) {
      throw new Error("Mini Build requires the exact Main-selected descriptor and a matching explicit tier choice.");
    }
    const selectedMini = miniRequested ? validateMiniNativeArchitectureDescriptor(memoryPlan.nativeArchitecture) : undefined;
    if (selectedMini && (selectedMini.hardwareTier !== resolvedTier || memoryPlan.mode !== memoryMode ||
      selectedMini.runtimeProfile !== miniRuntimeProfileForBpw(selectedMiniBpw) ||
      selectedMini.shape.workingMemoryItems !== memoryPlan.selectedItems ||
      selectedMini.shape.maxSequenceLength !== memoryPlan.context.selectedTokens)) {
      throw new Error("Mini Build differs from the Main-selected descriptor, CPU working-memory policy or measured context.");
    }
    const selectedBasic = basicRequested ? validateBasicNativeArchitectureDescriptor(memoryPlan.nativeArchitecture) : undefined;
    if (selectedBasic && (selectedBasic.hardwareTier !== resolvedTier || selectedBasic.sizing.policy !== BASIC_MATERIAL_BIRTH_POLICY ||
      selectedBasic.sizing.initialLearningSelectedBytes !== initialSourceBytes || memoryPlan.mode !== memoryMode ||
      selectedBasic.shape.workingMemoryItems !== memoryPlan.selectedItems ||
      selectedBasic.shape.maxSequenceLength !== memoryPlan.context.selectedTokens)) {
      throw new Error("Basic Build differs from Main's selected material inventory, native geometry or measured context.");
    }
    requireNewBrainBuildHeadroom(memoryPlan);
    const resolvedConfig: BrainConfig = {
      ...request.config,
      personalized,
      ...(resolvedTier === "ultra-workstation" && request.config.bestWorkEnabled === undefined ? { bestWorkEnabled: true } : {}),
      nativeArchitecture: selectedMini ?? selectedBasic ?? memoryPlan.nativeArchitecture,
      ...(selectedMini ? { architectureChoice: "mini" as const, miniBpw: selectedMiniBpw ?? DEFAULT_MINI_BPW }
        : memoryPlan.nativeArchitecture?.formatVersion === 6 || memoryPlan.nativeArchitecture?.formatVersion === 7 ? { architectureChoice: "basic" as const }
        : memoryPlan.nativeArchitecture?.formatVersion === 5 ? { architectureChoice: "standard" as const }
          : memoryPlan.nativeArchitecture?.formatVersion === 3 || memoryPlan.nativeArchitecture?.formatVersion === 4
            ? { architectureChoice: "ultra" as const } : {}),
      // New stable instances have one non-configurable adaptive-retention
      // lifecycle: temporary working activity, durable neural learning, and
      // provenance without a routine verbatim source archive.
      onlineLearning: true,
      retainSourceText: false,
      memoryRecipe: "adaptive-retention",
      recursiveImprovement: true,
      idleCognition: true,
      // Neural workspace capacity is an architecture decision derived from
      // the hardware tier. Numeric values supplied by old/beta callers are
      // not behavioral controls and cannot shrink a stable-v1 brain.
      workingMemorySlots: memoryPlan.selectedItems,
      contextWindowTokens: memoryPlan.context.selectedTokens,
      workingMemoryMode: memoryMode,
      extendedWorkingMemory: memoryMode === "extended",
      memoryOffloadBytes: memoryPlan.resources.configuredMemorySpillBytes,
      contextOffloadBudgetBytes: memoryPlan.context.evidence.contextOffloadBudgetBytes ?? 0,
      memoryResidentItems: memoryPlan.offload.residentMemoryItems,
      memoryOffloadSlowdownPercent:
        memoryPlan.offload.estimatedSlowdownPercent,
      systemRamMode: memoryPlan.resources.systemRamMode,
      systemRamSharePercent:
        memoryPlan.resources.systemRamMode === "manual"
          ? memoryPlan.resources.systemRamSharePercent
          : 0,
      storagePoolMode: memoryPlan.resources.storagePoolMode,
      storagePoolBytes: memoryPlan.resources.sharedStoragePoolBytes,
      storageBytesPerSecond: memoryPlan.offload.benchmark.storageBytesPerSecond
    };
    if (this.usesMiniPrimaryKv(resolvedConfig) && (!this.sharedResources || !this.engine.independentBrainWorkers))
      throw new Error("Disk-backed Mini Build requires its managed CPU Worker and private primary storage review.");
    if (selectedMini && resolvedConfig.deviceResources?.allocations.some(row => row.deviceId === "ram:system" && row.enabled && row.autoIncrease) &&
        (!this.sharedResources || !this.engine.independentBrainWorkers))
      throw new Error("Mini Build RAM auto-increase needs its managed Worker and shared resource grant.");
    // New Build has one mandatory, auditable origin: locally initialized
    // OmniCortex weights. Portable imports must have the same native origin.
    const recovery = {
      foundation: {
        hardwareTier: resolvedTier,
        modalities,
        origin: "ground-up" as const,
        ...(selectedBasic ? { basicBirthArchitectureSha256: selectedBasic.sha256 } : {})
      },
      resources: initialResources
    };
    // Persist the gate before the directory becomes visible. The engine may
    // spend minutes materializing the new neural state, during which the idle
    // scheduler must never mistake this partial mind for ready.
    this.buildPersistenceAttempts.add(request);
    let brain = await this.repository.create(resolvedConfig, {
      initializing: true,
      recovery
    });
    // Bind source custody immediately after persistence, before any later
    // permission/worker step can fail. Recovery retains this exact snapshot.
    if (personalMaterial) await this.personalizedBuildMaterials!.claim(personalMaterial.selectionId, brain.id);
    if (request.spillPoolSelectionId !== undefined) {
      this.claimSpillPoolSelection(request.spillPoolSelectionId, brain.id, brain.config.deviceResources?.storageDirectories ?? []);
    }
    if (request.initialToolPermissions || !personalized) {
      const selected = new Map(
        (request.initialToolPermissions ?? []).map((permission) => [
          canonicalToolPermissionId(normalizeToolId(permission.toolId)),
          permission.level
        ])
      );
      if (!personalized) selected.set("user.info", "off");
      for (const [toolId, level] of selected) {
        await this.setToolPermission(
          brain.id,
          toolId,
          level,
          `build-${randomUUID()}`
        );
      }
      brain = await this.repository.get(brain.id);
    }
    brain.journal = [
      ...(brain.journal ?? []),
      {
        id: randomUUID(),
        createdAt: new Date().toISOString(),
        kind: "system",
        summary: `Build profile: ${miniRequested || basicRequested ? resolvedTier : request.hardwareTier ?? "automatic"}; modalities: ${(request.modalities ?? []).join(", ") || "text"}; native core: locally initialized.`
      }
    ];
    brain = await this.repository.save(brain);
    await onBrainPersisted?.(brain, {
      ...recovery.foundation,
      diskBudget: {
        mandatoryReserveBytes:
          memoryPlan.diskSpace.mandatoryReserveBytes,
        selectedDatasetBytes:
          memoryPlan.diskSpace.selectedDatasetBytes,
        modelBytes: memoryPlan.diskSpace.modelBytes,
        checkpointBytes: memoryPlan.diskSpace.checkpointBytes,
        maximumWorkingMemorySpillBytes:
          memoryPlan.diskSpace.maximumWorkingMemorySpillBytes,
        futureGrowthBytes: memoryPlan.diskSpace.futureGrowthBytes,
        operationWriteBytes:
          memoryPlan.diskSpace.operationWriteBytes
      }
    });
    const storagePath = this.repository.brainDirectory(brain.id);
    const buildConfig = this.miniBuildWorkerConfig(brain.config, memoryPlan);
    const createParams = {
      brainId: brain.id,
      config: buildConfig,
      hardwareTier: resolvedTier,
      modalities,
      origin: "ground-up" as const,
      nativeArchitecture: selectedMini ?? selectedBasic ?? memoryPlan.nativeArchitecture,
      storagePath
    };
    // Initial materialization is a worker admission too. Select the approved
    // ceiling before its first RPC, rather than waiting for the next chat or
    // resume preflight to establish the shared policy.
    const resourceSelection = await this.admitRuntimePlan(brain.id, brain.config, memoryPlan);
    try {
      const createContext = this.miniBuildTrainingSpillContext(brain, memoryPlan, buildConfig);
      // Native construction and first learning have no architecture-specific
      // wall-clock limit. The selected worker, resource guards, explicit Stop
      // and initializing document retain the operation until it settles.
      const timeout = ENGINE_REQUEST_NO_DEADLINE;
      const workerSummary = onBuildEvent
        ? await this.engine.requestStream("create", createParams, onBuildEvent, timeout, undefined, undefined, "foreground", createContext)
        : await this.engine.request("create", createParams, timeout, undefined, "foreground", createContext);
      if (synchronizeWorkerSummary(brain, workerSummary)) {
        brain = await this.repository.save(brain);
      }
      // The live checkpoint remains independently writable, while an immutable
      // recovery origin can be shared by content hash across its own lineage.
      await this.repository.deduplicateImmutableOrigin(brain.id);
      return brain;
    } catch (error) {
      if (resourceSelection) {
        // Failed construction can still have a live process. Never withdraw
        // its cap until that exact owner has actually stopped.
        if (this.engine.independentBrainWorkers) await this.engine.stopBrain(brain.id);
        this.sharedResources?.rollbackSelection(resourceSelection);
      }
      throw error;
    }
  }

  /**
   * Idempotently finish a foundation that was interrupted after the durable
   * desktop document and recovery plan were committed. `create` in the worker
   * loads an already committed checkpoint, or reconstructs from the same
   * recorded builder inputs when no neural commit record exists yet.
   */
  async resumeFoundation(
    brainId: string,
    foundation: InitialFoundationPlan,
    onBuildEvent?: (event: EngineEvent) => void
  ): Promise<BrainDocument> {
    if (foundation.origin !== "ground-up" || Object.hasOwn(foundation, "foundationModelId")) {
      throw new Error("Only native OmniCortex initialization can be resumed.");
    }
    let brain = await this.repository.get(brainId);
    const storagePath = this.repository.brainDirectory(brainId);
    const hasRoot = async (): Promise<boolean> => lstat(join(storagePath, "engine", "brain.json")).then(
      () => true, (error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return false; throw error; });
    const descriptor = brain.config.nativeArchitecture;
    const pendingBasic = descriptor?.formatVersion === 6 && descriptor.sizing.policy === BASIC_MATERIAL_BIRTH_POLICY &&
      brain.readiness.state === "initializing" && !await hasRoot();
    const pendingMini = descriptor?.formatVersion === 8 &&
      brain.readiness.state === "initializing" && !await hasRoot();
    const pendingUltra = descriptor?.formatVersion === 3 &&
      brain.readiness.state === "initializing" && !await hasRoot();
    let retrySelection: SharedRamSelection | undefined;
    let retryPlan: WorkingMemoryResourcePlan | undefined;
    if (this.usesMiniPrimaryKv(brain.config)) {
      this.requireRuntimeAdmissionOpen();
      this.instanceExecutionGuard?.(brainId);
      this.requireMiniPrimaryKvBuild(brain);
      await this.sharedResources!.refreshPendingRuntimeSelections();
      this.sharedResources!.observeSaved(brainId, brain.config.storagePoolBytes);
      this.sharedResources!.requireSynchronized();
      const plan = await this.reviewMiniPrimaryKvBuild(brain, foundation);
      retryPlan = plan;
      retrySelection = await this.admitRuntimePlan(brainId, brain.config, plan, false, undefined, () => this.requireMiniPrimaryKvBuild(brain));
    } else if (pendingMini) {
      this.requireRuntimeAdmissionOpen();
      this.instanceExecutionGuard?.(brainId);
      const recorded = brain.readiness.recovery;
      if (!recorded || recorded.foundation.origin !== foundation.origin ||
          recorded.foundation.hardwareTier !== foundation.hardwareTier ||
          brain.config.nativeArchitecture?.hardwareTier !== foundation.hardwareTier ||
          JSON.stringify(recorded.foundation.modalities) !== JSON.stringify(foundation.modalities)) {
        throw new Error("Pending Mini Build requires its durable originally selected initialization plan.");
      }
      if (!this.resourcePlanner) throw new Error("Pending Mini Build requires live resource preflight.");
      await this.sharedResources?.refreshPendingRuntimeSelections();
      this.sharedResources?.observeSaved(brainId, brain.config.storagePoolBytes);
      this.sharedResources?.requireSynchronized();
      const currentSources = this.personalizedBuildMaterials
        ? exactInitialLearningBytes(await this.personalizedBuildMaterials.selectedSourceBytes(recorded.resources, brainId),
          recorded.resources.filter(source => source.kind === "web").length * INITIAL_WEB_CRAWL_RESERVE_BYTES)
        : 0;
      const plan = await this.resourcePlanner.planPendingMiniBuild(brain.config,
        Math.max(currentSources, foundation.diskBudget?.selectedDatasetBytes ?? 0), brain.id);
      retryPlan = plan;
      if (!plan.allowed) throw new Error(`This mind cannot retry safely: ${plan.blockers.join(" ")}`);
      requireNewBrainBuildHeadroom(plan);
      if (await hasRoot()) await this.preflightStart(brainId);
      else retrySelection = await this.admitRuntimePlan(brainId, brain.config, plan);
    } else if (pendingBasic) {
      this.requireRuntimeAdmissionOpen();
      this.instanceExecutionGuard?.(brainId);
      const recorded = brain.readiness.recovery;
      const birth = basicMaterialBirthInput(descriptor.shape, descriptor.hardwareTier, descriptor.sizing);
      if (!birth || !recorded || recorded.foundation.origin !== foundation.origin ||
          recorded.foundation.hardwareTier !== foundation.hardwareTier || descriptor.hardwareTier !== foundation.hardwareTier ||
          !isDeepStrictEqual(recorded.foundation.modalities, foundation.modalities)) {
        throw new Error("Pending Basic Build requires its durable originally selected initialization plan.");
      }
      if (recorded.foundation.basicBirthArchitectureSha256 !== descriptor.sha256 ||
          foundation.basicBirthArchitectureSha256 !== descriptor.sha256) {
        throw new Error("Pending Basic Build requires its original sealed birth descriptor.");
      }
      if (!this.resourcePlanner) throw new Error("Pending Basic Build requires live resource preflight.");
      if (!this.personalizedBuildMaterials && recorded.resources.length) {
        throw new Error("Pending Basic Build requires its Main-owned byte inventory.");
      }
      await this.sharedResources?.refreshPendingRuntimeSelections();
      this.sharedResources?.observeSaved(brainId, brain.config.storagePoolBytes);
      this.sharedResources?.requireSynchronized();
      const currentSources = this.personalizedBuildMaterials
        ? exactInitialLearningBytes(await this.personalizedBuildMaterials.selectedSourceBytes(recorded.resources, brainId),
          recorded.resources.filter(source => source.kind === "web").length * INITIAL_WEB_CRAWL_RESERVE_BYTES)
        : 0;
      // A new estimate prices training scratch, never the original material seed.
      const plan = await this.resourcePlanner.planPendingBasicBuild(brain.config, Math.max(currentSources, birth.selectedBytes), brainId);
      if (!plan.allowed) throw new Error(`This mind cannot retry safely: ${plan.blockers.join(" ")}`);
      if (plan.nativeArchitecture?.sha256 !== descriptor.sha256) throw new Error("Basic retry lost its original native descriptor.");
      requireNewBrainBuildHeadroom(plan);
      if (await hasRoot()) await this.preflightStart(brainId);
      else retrySelection = await this.admitRuntimePlan(brainId, brain.config, plan);
    } else if (pendingUltra) {
      this.requireRuntimeAdmissionOpen();
      this.instanceExecutionGuard?.(brainId);
      const { BuildInitializationPlanStore } = await import("./buildInitializationPlan");
      const durable = await new BuildInitializationPlanStore(this.repository).get(brainId);
      // Older desktop normalization dropped Ultra's recovery seed. Only the
      // validated, exact local foundation journal can close that legacy gap.
      const recorded = brain.readiness.recovery ?? (durable ? {
        foundation: durable.foundation,
        resources: durable.tasks.map(task => task.kind === "selection"
          ? { kind: "selection" as const, selectionId: task.selectionId }
          : { kind: "web" as const, url: task.request.url })
      } : undefined);
      if (!recorded || recorded.foundation.origin !== foundation.origin ||
          recorded.foundation.hardwareTier !== foundation.hardwareTier || descriptor.hardwareTier !== foundation.hardwareTier ||
          !isDeepStrictEqual(recorded.foundation.modalities, foundation.modalities) ||
          durable && (!isDeepStrictEqual(durable.foundation, foundation) ||
            !(durable.phase === "foundation" || durable.phase === "failed" && durable.failure?.phase === "foundation") ||
            durable.tasks.some(task => task.state !== "pending" || task.telemetry || task.kind === "selection" && task.manifestId))) {
        throw new Error("Pending Ultra Build requires its durable originally selected initialization plan.");
      }
      // Missing neural state only authorizes the original unfinished birth,
      // never reconstruction of a learned, cloned or merged identity.
      if (brain.provenance?.originKind !== "ground-up" || brain.lineage.rootId !== brain.id ||
          brain.lineage.generation !== 0 || brain.lineage.parentId || brain.lineage.parentIds?.length ||
          brain.readiness.completedAt || brain.trainingSources.length || brain.messages.length || brain.traces.length ||
          Object.keys(brain.concepts).length || Object.keys(brain.synapses).length || brain.ideas.length ||
          Object.values(brain.counters).some(value => value > 0) ||
          (brain.activity?.learnedParameterSteps ?? 0) > 0 || (brain.activity?.parametersChangedSources ?? 0) > 0) {
        throw new Error("An existing Ultra mind requires its committed neural checkpoint; it cannot restart a fresh foundation.");
      }
      if (!this.resourcePlanner) throw new Error("Pending Ultra Build requires live resource preflight.");
      if (!this.personalizedBuildMaterials && recorded.resources.length) {
        throw new Error("Pending Ultra Build requires its Main-owned byte inventory.");
      }
      await this.sharedResources?.refreshPendingRuntimeSelections();
      this.sharedResources?.observeSaved(brainId, brain.config.storagePoolBytes);
      this.sharedResources?.requireSynchronized();
      const currentSources = this.personalizedBuildMaterials
        ? exactInitialLearningBytes(await this.personalizedBuildMaterials.selectedSourceBytes(recorded.resources, brainId),
          recorded.resources.filter(source => source.kind === "web").length * INITIAL_WEB_CRAWL_RESERVE_BYTES)
        : 0;
      // No Brain directory: there is no saved neural census yet. The exact
      // descriptor prices the original birth, not a fresh size recommendation.
      const plan = await this.resourcePlanner.plan({ brainId, mode: "manual",
        requestedItems: String(brain.config.workingMemorySlots), requestedContextTokens: String(brain.config.contextWindowTokens),
        systemRamMode: brain.config.systemRamMode, systemRamSharePercent: brain.config.systemRamSharePercent,
        storagePoolMode: brain.config.storagePoolMode, storagePoolBytes: String(brain.config.storagePoolBytes),
        deviceResources: brain.config.deviceResources,
        trainingSourceBytes: Math.max(currentSources, foundation.diskBudget?.selectedDatasetBytes ?? 0)
      }, { config: brain.config, minimumStoragePoolBytes: brain.config.storagePoolBytes, enforceContextFloor: false });
      if (!plan.allowed) throw new Error(`This mind cannot retry safely: ${plan.blockers.join(" ")}`);
      if (plan.nativeArchitecture?.sha256 !== descriptor.sha256 || plan.selectedItems !== brain.config.workingMemorySlots ||
          plan.context.selectedTokens !== brain.config.contextWindowTokens) throw new Error("Ultra retry lost its original native geometry.");
      requireNewBrainBuildHeadroom(plan);
      if (await hasRoot()) await this.preflightStart(brainId);
      else retrySelection = await this.admitRuntimePlan(brainId, brain.config, plan);
    } else {
      await this.preflightStart(brainId);
    }
    const buildConfig = this.miniBuildWorkerConfig(brain.config, retryPlan);
    const params = {
      brainId,
      config: buildConfig,
      hardwareTier: foundation.hardwareTier,
      modalities: foundation.modalities,
      origin: foundation.origin,
      nativeArchitecture: brain.config.nativeArchitecture,
      storagePath
    };
    let workerSummary: unknown;
    const timeout = ENGINE_REQUEST_NO_DEADLINE;
    try {
      const createContext = retryPlan ? this.miniBuildTrainingSpillContext(brain, retryPlan, buildConfig) : undefined;
      workerSummary = onBuildEvent
        ? await this.engine.requestStream("create", params, onBuildEvent, timeout, undefined, undefined, "foreground", createContext)
        : await this.engine.request("create", params, timeout, undefined, "foreground", createContext);
    } catch (error) {
      if (retrySelection) {
        if (this.engine.independentBrainWorkers) await this.engine.stopBrain(brainId);
        this.sharedResources?.rollbackSelection(retrySelection);
      }
      throw error;
    }
    if (synchronizeWorkerSummary(brain, workerSummary)) {
      brain = await this.repository.save(brain);
    }
    await this.repository.deduplicateImmutableOrigin(brainId);
    return brain;
  }

  async queryWholeBrain(brainId: string, input: import("../shared/wholeBrainInspection").WholeBrainInspectionQuery = {}, signal?: AbortSignal): Promise<import("../shared/wholeBrainInspection").WholeBrainInspectionPage> {
    this.requireRuntimeAdmissionOpen();
    // Inspection must not select another active runtime or demand a model Load.
    await this.repository.get(brainId, false);
    const { checkedWholeBrainInspectionQuery, checkedWholeBrainInspectionPage } = await import("./wholeBrainInspectionProtocol");
    const query = checkedWholeBrainInspectionQuery(input);
    const result = await this.engine.request<unknown>("query_whole_brain", {
      brainId, storagePath: this.repository.brainDirectory(brainId), query
    }, 30_000, signal);
    return checkedWholeBrainInspectionPage(result, brainId, query);
  }

  async queryCortex(brainId: string, query: CortexQuery = {}, signal?: AbortSignal): Promise<CortexPage> {
    await this.preflightStart(brainId, { selectActiveRuntime: false });
    await this.repository.get(brainId);
    if (query.entity !== undefined && !["modules", "rows", "elements", "links", "boundaries"].includes(query.entity)) {
      throw new Error("Invalid cortical inspection entity.");
    }
    for (const field of ["row", "offset", "pageSize"] as const) {
      const value = query[field];
      if (value !== undefined && (!Number.isSafeInteger(value) || value < (field === "pageSize" ? 1 : 0))) {
        throw new Error("Invalid cortical inspection range.");
      }
    }
    for (const field of ["moduleId", "group", "search", "cursor"] as const) {
      const value = query[field];
      if (value !== undefined && (typeof value !== "string" || value.length > (field === "cursor" ? 2048 : 512))) {
        throw new Error("Invalid cortical inspection filter.");
      }
    }
    return this.engine.request<CortexPage>("query_cortex", {
      brainId, storagePath: this.repository.brainDirectory(brainId),
      query: { entity: query.entity ?? "modules", moduleId: query.moduleId, group: query.group,
        search: query.search, row: query.row, offset: query.offset, cursor: query.cursor, pageSize: query.pageSize ?? 64 }
    }, 30_000, signal);
  }

  async cortexActivity(brainId: string, query: CortexActivityQuery): Promise<CortexActivity> {
    await this.repository.get(brainId);
    if (typeof query.module !== "string" || query.module.length > 512 || typeof query.enabled !== "boolean"
        || (query.start !== undefined && (!Number.isSafeInteger(query.start) || query.start < 0))
        || (query.count !== undefined && (!Number.isSafeInteger(query.count) || query.count < 1))
        || (query.captureId !== undefined && (typeof query.captureId !== "string" || !query.captureId || query.captureId.length > 128))) {
      throw new Error("Invalid observed cortical activity viewport.");
    }
    return this.engine.request<CortexActivity>("cortex_activity", {
      brainId, storagePath: this.repository.brainDirectory(brainId), query
    }, 10_000);
  }

  async routerActivity(brainId: string, input: RouterSpikeQuery, signal?: AbortSignal): Promise<RouterSpikeActivity> {
    const query = validateRouterSpikeQuery(input);
    if (query.nonReplacingLeaseMs !== undefined) this.requireRuntimeAdmissionOpen();
    await this.repository.get(brainId);
    signal?.throwIfAborted();
    const value = await this.engine.routerActivity(brainId, this.repository.brainDirectory(brainId), query, signal);
    return checkedRouterSpikeActivity(value, brainId, query);
  }

  async querySubstrate(
    brainId: string,
    query: SubstrateQuery = {},
    signal?: AbortSignal
  ): Promise<SubstratePage> {
    await this.engine.claimForeground?.(brainId);
    await this.preflightStart(brainId, { selectActiveRuntime: false });
    const brain = await this.repository.get(brainId);
    const brainDirectory = this.repository.brainDirectory(brainId);
    const entity = query.entity ?? "overview";
    if (!["overview", "neurons", "assemblies", "synapses"].includes(entity)) {
      throw new Error("Invalid substrate entity.");
    }
    if (
      query.cursor !== undefined &&
      (typeof query.cursor !== "string" || query.cursor.length > 2_048)
    ) {
      throw new Error("Invalid substrate cursor.");
    }
    if (
      query.pageSize !== undefined &&
      (!Number.isSafeInteger(query.pageSize) ||
        query.pageSize < 1)
    ) {
      throw new Error("Substrate page size must be a positive safe integer.");
    }
    if (
      query.zoom !== undefined &&
      (typeof query.zoom !== "number" || !Number.isFinite(query.zoom))
    ) {
      throw new Error("Invalid substrate zoom.");
    }
    const region =
      typeof query.region === "string"
        ? query.region.replace(/\0/g, "").trim()
        : "";
    const search =
      typeof query.search === "string"
        ? query.search.replace(/\0/g, "").trim()
        : "";
    const connectedTo =
      typeof query.connectedTo === "string"
        ? query.connectedTo.replace(/\0/g, "").trim()
        : "";
    if (region.length > 128 || search.length > 512 || connectedTo.length > 256) {
      throw new Error("Substrate filter is too long.");
    }
    if (connectedTo && entity !== "synapses") {
      throw new Error("connectedTo is valid only for synapse queries.");
    }
    const params = {
      brainId,
      config: brain.config,
      storagePath: brainDirectory,
      query: {
        entity,
        cursor: query.cursor,
        connectedTo,
        pageSize: query.pageSize ?? 256,
        region,
        search,
        zoom: Math.max(0, Math.min(1, query.zoom ?? 0))
      }
    };
    const timeout = await foregroundLoadTimeoutMs(brainDirectory);
    return signal
      ? this.engine.request<SubstratePage>(
          "query_substrate",
          params,
          timeout,
          signal
        )
      : this.engine.request<SubstratePage>(
      "query_substrate",
          params,
          timeout
        );
  }

  async queryConceptIds(brainId: string, view: unknown, sourceTurnId: string, offset = 0): Promise<import("../shared/conceptIdView").ConceptIdPage> {
    const sourceOwner = typeof view === "object" && view !== null && "brainId" in view ? String(view.brainId) : "";
    const descriptor = normalizeConceptIdView(view, sourceOwner, sourceTurnId);
    if (!Number.isSafeInteger(offset) || offset < 0) throw new Error("Invalid concept ID page offset.");
    await this.repository.get(brainId);
    return this.engine.request("query_concept_id_view", {
      brainId, storagePath: this.repository.brainDirectory(brainId),
      conceptIdView: descriptor, sourceTurnId, offset,
      historicalInspection: descriptor.brainId !== brainId
    }, 600_000);
  }

  async persistedSubstrateOverview(
    brainId: string
  ): Promise<PersistedSubstrateOverview | null> {
    const overview = await this.repository.persistedSubstrateOverview(brainId);
    if (!overview) return null;
    const latestCompletedCoverage = await this.datasets.latestCompletedCoverage(
      brainId
    );
    return {
      ...overview,
      ...(latestCompletedCoverage ? { latestCompletedCoverage } : {})
    };
  }

  async getReconciledBrain(brainId: string): Promise<BrainDocument> {
    await this.reconcileReceivedChatInput(brainId);
    const brain = await this.repository.get(brainId);
    if (brain.config.nativeArchitecture?.formatVersion === 9) {
      await this.repository.assertUnlearningSnapshotAllowed(brainId);
      const source = this.repository.connectedMiniChatSource(brain);
      if (!source) throw new Error("Connected Mini cold recovery needs its actual selected saved graph.");
      if (source.suspendedCheckpointId) return brain;
      const candidate = await latestConnectedMiniCommittedChat(this.repository.brainDirectory(brainId), source, undefined,
        { admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) });
      if (!candidate) return brain;
      if (await this.repository.hasConnectedMiniChatProjection(brain, candidate.turnId, candidate)) {
        brain.counters.inferenceCount = Math.max(brain.counters.inferenceCount, candidate.minimumInferenceCount + 1);
        return brain;
      }
      return (await this.reconcileCommittedChat(brainId, candidate))?.brain ?? brain;
    }
    const candidate = await latestChatReconciliationRequest(
      brain,
      this.repository.brainDirectory(brainId)
    );
    if (!candidate) return brain;
    const reconciled = await this.reconcileCommittedChat(brainId, candidate);
    return reconciled?.brain ?? brain;
  }

  async flushNeuralCheckpoint(
    brainId: string,
    operationId: string,
    operation?: BrainStorageOperationHooks
  ): Promise<NeuralCheckpointReceipt> {
    const brain = await this.repository.get(brainId);
    const native = brain.config.nativeArchitecture?.formatVersion === 3 || brain.config.nativeArchitecture?.formatVersion === 4;
    const basic = brain.config.nativeArchitecture?.formatVersion === 6 || brain.config.nativeArchitecture?.formatVersion === 7;
    const mini = brain.config.nativeArchitecture?.formatVersion === 8;
    const connectedMini = brain.config.nativeArchitecture?.formatVersion === 9;
    const engineDirectory = join(this.repository.brainDirectory(brainId), "engine");
    const options: WholeBrainCatalogReadOptions = { signal: operation?.signal,
      admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) };
    await operation?.checkpoint({
      phase: "checkpointing",
      label: native || basic || mini || connectedMini ? "Preserving the complete native brain checkpoint" : "Committing current neural state and packed inference manifest"
    });
    if (native || basic || mini || connectedMini) {
      if (typeof this.engine.instanceStatus !== "function") throw new Error("Native checkpoint residency is unavailable; no brain was loaded or saved.");
      operation?.signal?.throwIfAborted();
      const status = await this.engine.instanceStatus(brainId, this.repository.brainDirectory(brainId));
      if (status.brainId !== brainId || typeof status.learnedRuntimeResident !== "boolean") throw new Error("Native checkpoint residency belongs to another brain.");
      if (!status.learnedRuntimeResident) {
        if (connectedMini) {
          const proof = await readSavedMiniConnectedCheckpoint(dirname(engineDirectory), brainId, options);
          if (proof.connectedMini.architectureSha256 !== brain.config.nativeArchitecture?.sha256) {
            throw new Error("The saved Connected Mini checkpoint belongs to another graph.");
          }
          const after = await this.engine.instanceStatus(brainId, dirname(engineDirectory));
          if (after.brainId !== brainId || after.learnedRuntimeResident !== false) {
            throw new Error("The Connected Mini became resident during its saved checkpoint selection.");
          }
          operation?.signal.throwIfAborted();
          const receipt = requireNeuralCheckpointReceipt({ format: "omni-neural-checkpoint", formatVersion: 5,
            brainId, operationId, committed: true, createdAt: new Date().toISOString(), snapshotCreated: false, ...proof }, brainId, operationId);
          await operation?.checkpoint({ phase: "checkpointed", label: "Validated the saved Connected Mini checkpoint; the brain remains unloaded" });
          return receipt;
        }
        if (mini) {
          const proof = await readSavedMiniRuntimeShape(this.repository.brainDirectory(brainId), brainId, options);
          if (proof.descriptor.sha256 !== brain.config.nativeArchitecture?.sha256) {
            throw new Error("The saved Mini checkpoint belongs to a different selected architecture.");
          }
          const after = await this.engine.instanceStatus(brainId, this.repository.brainDirectory(brainId));
          if (after.brainId !== brainId || after.learnedRuntimeResident !== false) {
            throw new Error("The Mini became resident during its saved checkpoint selection.");
          }
          operation?.signal.throwIfAborted();
          const receipt = requireNeuralCheckpointReceipt({ format: "omni-neural-checkpoint", formatVersion: 4,
            brainId, operationId, committed: true, createdAt: new Date().toISOString(), snapshotCreated: false,
            metadataSha256: proof.metadataSha256, parameterChecksum: proof.parameterChecksum, miniState: proof.miniState }, brainId, operationId);
          await operation?.checkpoint({ phase: "checkpointed", label: "Validated the saved Mini checkpoint; the brain remains unloaded" });
          return receipt;
        }
        if (basic) {
          const proof = await basicCheckpointSource(engineDirectory, brainId, options);
          const after = await this.engine.instanceStatus(brainId, this.repository.brainDirectory(brainId));
          if (after.brainId !== brainId || after.learnedRuntimeResident !== false) throw new Error("The Basic parent became resident during its original saved-source selection.");
          const receipt = requireNeuralCheckpointReceipt({ format: "omni-neural-checkpoint", formatVersion: 3, brainId, operationId,
            committed: true, createdAt: new Date().toISOString(), ...proof, reusedCommittedParent: true,
            newGenerationCreated: false, snapshotCreated: false }, brainId, operationId);
          await operation?.checkpoint({ phase: "checkpointed", label: "Validated saved Basic MSS parent; the brain remains unloaded" });
          return receipt;
        }
        const proof = await nativeCheckpointSource(engineDirectory, brainId, options);
        const after = await this.engine.instanceStatus(brainId, this.repository.brainDirectory(brainId));
        if (after.brainId !== brainId || after.learnedRuntimeResident !== false) throw new Error("The native brain became resident while capturing its saved parent; retry without discarding live state.");
        operation?.signal?.throwIfAborted();
        const receipt = requireNeuralCheckpointReceipt({ format: "omni-neural-checkpoint", formatVersion: 2, brainId, operationId,
          committed: true, createdAt: new Date().toISOString(), parameterChecksum: proof.hostBinding.parameterChecksum,
          metadataSha256: proof.metadataSha256, nativeState: nativeCheckpointBinding(proof), reusedCommittedParent: true,
          newGenerationCreated: false, snapshotCreated: false }, brainId, operationId);
        await operation?.checkpoint({ phase: "checkpointed", label: "Validated saved native parent; the brain remains unloaded" });
        return receipt;
      }
    }
    const value = await this.engine.request<unknown>(
      "checkpoint",
      {
        brainId,
        operationId,
        config: brain.config,
        storagePath: this.repository.brainDirectory(brainId)
      },
      ENGINE_REQUEST_NO_DEADLINE,
      operation?.signal,
      "foreground",
      {
        requestId: operationId,
        owner: "system",
        label: "Saving neural recovery checkpoint",
        brainId
      }
    );
    const receipt = requireNeuralCheckpointReceipt(
      value,
      brainId,
      operationId
    );
    if (native && receipt.formatVersion !== 2) throw new Error("The native worker returned a legacy packed checkpoint; no native recovery point was published.");
    if (basic && receipt.formatVersion !== 3) throw new Error("The Basic worker did not return its actual unified MSS checkpoint.");
    if (mini !== (receipt.formatVersion === 4) || receipt.formatVersion === 4 &&
        receipt.miniState.nativeArchitectureSha256 !== brain.config.nativeArchitecture?.sha256) {
      throw new Error("The acknowledged checkpoint does not match the selected Mini architecture.");
    }
    if (connectedMini !== (receipt.formatVersion === 5) || receipt.formatVersion === 5 &&
        receipt.connectedMini.architectureSha256 !== brain.config.nativeArchitecture?.sha256) {
      throw new Error("The acknowledged checkpoint does not match the selected Connected Mini graph.");
    }
    await verifyNeuralCheckpointFiles(
      engineDirectory,
      receipt,
      options
    );
    await operation?.checkpoint({
      phase: "checkpointed",
      label: "Neural checkpoint acknowledged; materializing one recovery point"
    });
    return receipt;
  }

  async createRecoveryPoint(
    brainId: string,
    label: string | undefined,
    operationId: string,
    operation?: BrainStorageOperationHooks
  ): Promise<BrainSnapshotSummary> {
    // Preempt optional background work before waiting for the same-brain write
    // lock; the lock then covers checkpoint acknowledgement through the final
    // repository metadata commit so no chat/learning turn can interleave.
    await this.engine.claimForeground?.(brainId);
    return this.repository.snapshot(
      brainId,
      label,
      operation,
      async () => {
        const selected = await this.repository.readConnectedMiniLifecycleSource(brainId, operation?.signal);
        if (selected?.suspendedCheckpointId) return; // Reuse the committed pause; a normal flush cannot replace its Root.
        await this.flushNeuralCheckpoint(
          brainId,
          operationId,
          operation
        );
      }
    );
  }

  /** Solo Mini cold replacement: reviewed factor changes or exact, evaluated practice. */
  async installMiniFactorCandidate(expected: MiniFactorInstallExpectation,
    context: { signal: AbortSignal; authority?: HostActionOriginAuthority; assertCurrent(): Promise<void>;
      remember(attempt: MiniFactorInstallAttempt): Promise<void> }): Promise<Record<string, unknown>> {
    return this.installMiniColdCandidate(expected, context, "factor", checkedMiniFactorSelection,
      (raw, attempt) => checkedMiniFactorInstallation(raw, attempt.selection, attempt.intentSha256));
  }

  async installMiniNapCandidate(expected: MiniNapInstallExpectation,
    context: { signal: AbortSignal; authority?: HostActionOriginAuthority; assertCurrent(): Promise<void>;
      remember(attempt: MiniNapInstallAttempt): Promise<void> }): Promise<Record<string, unknown>> {
    return this.installMiniColdCandidate(expected, context, expected.factor ? "connected-factor" : "nap", checkedMiniNapInstallSelection, checkedMiniNapInstalled);
  }

  private async readMiniColdRoot(brainId: string, kind: "factor" | "nap" | "connected-factor"): Promise<{ rootSha256: string; qualifier: string }> {
    if (kind !== "factor") {
      const saved = await this.repository.readConnectedMiniLifecycleSource(brainId);
      if (!saved || saved.suspendedCheckpointId) throw new Error("Connected Mini Nap requires its idle, exact saved Root.");
      return { rootSha256: saved.selectedRootSha256, qualifier: saved.descriptor.sha256 };
    }
    const saved = await readSavedMiniRuntimeShape(this.repository.brainDirectory(brainId), brainId, {
      admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose)
    });
    return { rootSha256: saved.metadataSha256, qualifier: saved.parameterChecksum };
  }

  private matchesMiniColdRoot(saved: { rootSha256: string; qualifier: string }, selection: MiniFactorInstallSelection | MiniNapInstallSelection,
    side: "before" | "after"): boolean {
    return saved.rootSha256 === selection[side].rootSha256 && saved.qualifier === (selection.format === "omni-mini-connected-nap-install-selection" ||
      selection.format === "omni-mini-connected-factor-install-selection"
      ? selection.architectureSha256 : selection[side].parameterChecksum);
  }

  private async installMiniColdCandidate<E extends MiniFactorInstallExpectation | MiniNapInstallExpectation,
    S extends MiniFactorInstallSelection | MiniNapInstallSelection>(expected: E,
    context: { signal: AbortSignal; authority?: HostActionOriginAuthority; assertCurrent(): Promise<void>;
      remember(attempt: { selection: S; intentSha256: string }): Promise<void> },
    kind: "factor" | "nap" | "connected-factor", checkSelection: (raw: unknown, expected: E, operationId: string) => S,
    checkInstalled: (raw: unknown, attempt: { selection: S; intentSha256: string }) => Record<string, unknown>): Promise<Record<string, unknown>> {
    const { brainId, candidateId, operation } = expected, operationId = randomUUID();
    const nap = kind === "nap", connected = kind !== "factor";
    const practice = kind === "factor" && "practiceTrainingProofSha256" in expected && expected.practiceTrainingProofSha256 !== undefined;
    const connectedPractice = nap && "practiceManifestSha256" in expected && expected.practiceManifestSha256 !== undefined;
    const toolId = nap || practice ? "source.self-modify" : "brain.weights";
    if (context.authority && ((!practice && !connectedPractice && kind !== "connected-factor") || operation !== "promote"))
      throw new Error("Automatic Mini installation requires an authorized forgetting or evaluated practice job.");
    const prepareMethod = nap ? "prepare_mini_connected_nap_install" : connected ? "prepare_mini_connected_factor_install" : "prepare_mini_factor_install";
    const installMethod = nap ? "install_mini_connected_nap" : connected ? "install_mini_connected_factor" : "install_mini_factor";
    this.requireRuntimeAdmissionOpen(); this.instanceExecutionGuard?.(brainId);
    if ((await this.repository.get(brainId, false)).config.nativeArchitecture?.formatVersion !== (connected ? 9 : 8))
      throw new Error("Mini cold installation requires its original native owner.");
    await this.engine.claimForeground?.(brainId);
    const token = await this.instanceLifecycle.beginRuntimeReplacement(brainId, operationId);
    const revoked = new AbortController(), signal = AbortSignal.any([context.signal, revoked.signal]);
    let pendingRevision: number | undefined;
    let selected: S | undefined, dispatched = false;
    let transferred: NativeEvolutionAuthorityTransfer | undefined;
    const removePermissionListener = this.onToolPermissionChanged(event => {
      if (event.brainId === brainId && pendingRevision !== undefined && event.revision !== pendingRevision)
        revoked.abort(new Error("Mini factor installation permission changed."));
    });
    const storagePath = this.repository.brainDirectory(brainId);
    const requireOperation = async () => {
      signal.throwIfAborted(); this.requireRuntimeAdmissionOpen(); await context.assertCurrent();
      await transferred?.assertCurrent();
      this.instanceLifecycle.requireRuntimeReplacement(token);
      const permission = await this.repository.toolPermissionSnapshot(brainId);
      const level = permission.records.find(record => record.toolId === toolId)?.level;
      if (pendingRevision !== undefined && permission.revision !== pendingRevision ||
          level !== "ask" && level !== "auto" && level !== "full") throw new Error("Mini factor installation no longer has its exact permission.");
      if (context.authority && level !== "auto" && level !== "full")
        throw new Error("Automatic Mini installation is no longer authorized.");
      signal.throwIfAborted();
      return { permission: level, revision: permission.revision };
    };
    const readPersisted = () => this.readMiniColdRoot(brainId, kind);
    try {
      if (context.authority) transferred = await transferNativeEvolutionAuthority(context.authority, this.instanceLifecycle, token);
      const permission = await requireOperation(); pendingRevision = permission.revision;
      const before = await this.inspectNativeInstance(brainId);
      if (before.resume || before.inheritedExecutions?.pending || [...this.liveChatTurns.values()].some(turn => turn.brainId === brainId))
        throw new Error("Finish the active or paused Mini turn before changing its saved weights.");
      const params = { brainId, storagePath, candidateId, operationId, operation,
        ...("manifestSha256" in expected ? { manifestSha256: expected.manifestSha256 } : {}) };
      const job = { requestId: `${operationId}.prepare`, owner: "evolution" as const, brainId, label: "Verify exact Mini candidate",
        miniFactorColdBoundary: true as const };
      if (this.instanceLifecycle.runtimeReplacementWasLoaded(token)) {
        const pid = this.engine.pidForBrain(brainId), epoch = this.sharedResources?.activeRuntimeEpoch(brainId);
        if (!this.engine.independentBrainWorkers || !pid || epoch === undefined || this.runtimeWorkerEpochs.get(`${brainId}:${pid}`) !== epoch ||
            !before.learnedRuntimeResident || !this.engine.requestLoadedNativeCandidate)
          throw new Error("Mini factor installation needs the original admitted dedicated runtime.");
        const requireLoaded = async () => {
          await requireOperation();
          if (this.engine.pidForBrain(brainId) !== pid || this.sharedResources?.activeRuntimeEpoch(brainId) !== epoch)
            throw new Error("Mini factor installation lost its original loaded owner.");
        };
        selected = checkSelection(await this.engine.requestLoadedNativeCandidate(prepareMethod, params,
          ENGINE_REQUEST_NO_DEADLINE, signal, { ...job, beforeDispatch: requireLoaded }), expected, operationId);
        await requireLoaded();
        this.miniFactorReplacements.set(brainId, { token, selected, pid, epoch, released: false, requireCurrent: requireLoaded });
      } else {
        if (before.learnedRuntimeResident) throw new Error("An unadmitted Mini acquired the cold factor replacement.");
        selected = checkSelection(await this.engine.request(prepareMethod, params,
          ENGINE_REQUEST_NO_DEADLINE, signal, "foreground", { ...job, beforeDispatch: async () => { await requireOperation(); } }), expected, operationId);
      }
      const selection = selected;
      await requireOperation();
      await this.instanceLifecycle.suspendRuntimeReplacement(token);
      const original = this.miniFactorReplacements.get(brainId);
      if (original && !original.released) throw new Error("Mini factor installation did not retire the actual previous runtime.");
      await this.detachInstanceHostContinuations(brainId);
      for (const boundary of this.instanceRecoveryBoundaries) await boundary(brainId, token);
      const requireCold = async () => {
        const current = await requireOperation();
        if (this.instanceLifecycle.runtimeReplacementPhase(token) !== "suspended" ||
            this.sharedResources?.activeRuntimeEpoch(brainId) !== undefined || this.instanceLifecycle.isLoaded(brainId))
          throw new Error("Mini must remain unloaded before replacing its saved Root.");
        return current;
      };
      const installed = await withBrainWrite(this.repository, brainId, async () => {
        await requireCold();
        const native = await this.inspectNativeInstance(brainId), saved = await readPersisted();
        if (native.learnedRuntimeResident || native.resume || native.inheritedExecutions?.pending ||
            !this.matchesMiniColdRoot(saved, selection, "before"))
          throw new Error("Mini factor installation is stale or its runtime has not retired.");
        const { permission: level, revision } = await requireCold();
        const invocation = { brainId, toolId, action: operation,
          arguments: { candidateId, selectionSha256: selection.selectionSha256 } };
        const intentPath = await persistAuthorizedToolIntent(storagePath, invocation,
          { id: operationId, requestId: operationId, startedAt: new Date().toISOString(), permission: level, permissionRevision: String(revision) });
        const intentSha256 = originalAuthorizedToolIntentReceipt(invocation, operationId, intentPath).sha256;
        await context.remember({ selection, intentSha256 });
        const install = async (suffix: string) => {
          await requireCold(); dispatched = true;
          return checkInstalled(await this.engine.request(installMethod, { brainId, storagePath, selection, intentSha256 },
            ENGINE_REQUEST_NO_DEADLINE, signal, "foreground", { requestId: `${operationId}.${suffix}`, owner: "evolution", brainId,
              label: "Install exact Mini candidate while unloaded", miniFactorColdBoundary: true,
              beforeDispatch: async () => { await requireCold(); } }), { selection, intentSha256 });
        };
        let result: Record<string, unknown>;
        try { result = await install("install"); }
        catch (error) {
          if (signal.aborted || (await readPersisted().catch(() => undefined))?.rootSha256 !== selection.after.rootSha256) throw error;
          // World changed to the authorized after-Root but the ACK was lost.
          // Repeat only the exact existing operation/intent to recover its receipt.
          result = await install("receipt");
        }
        const after = await readPersisted();
        if (!this.matchesMiniColdRoot(after, selection, "after"))
          throw new Error("Mini installation acknowledgement differs from its actual saved Root.");
        return result;
      }, signal);
      // For manual installation Load remains a separate action. A live
      // forgetting or practice job may return only the exact owner it already had loaded.
      if (!transferred) return installed;
      try {
        await requireOperation();
        const runtime = await this.instanceLifecycle.reloadRuntimeReplacement(token);
        await requireOperation();
        const native = await this.inspectNativeInstance(brainId);
        const observed = await readPersisted();
        const runtimeReloaded = runtime.phase === "loaded" && this.instanceLifecycle.isLoaded(brainId) &&
          native.learnedRuntimeResident && !native.resume && (!connected || native.connectedMini?.selectedRootSha256 === selection.after.rootSha256) &&
          this.matchesMiniColdRoot(observed, selection, "after");
        return { ...installed, runtimeReloaded };
      } catch {
        // The installation receipt is already committed. A failed or revoked
        // reload does not silently roll back, replay, or qualify a recall check.
        return { ...installed, runtimeReloaded: false };
      }
    } catch (error) {
      if (dispatched && selected && error && typeof error === "object" &&
          (await readPersisted().catch(() => undefined))?.rootSha256 === selected.after.rootSha256)
        Object.assign(error, { nativeInstallationCommitted: true, brainId, operationId });
      throw error;
    } finally {
      transferred?.close();
      this.miniFactorReplacements.delete(brainId); removePermissionListener();
      this.instanceLifecycle.endRuntimeReplacement(token);
    }
  }

  /** Recover the previous cold operation's receipt only; never install on retry or unload an active brain. */
  async recoverMiniFactorInstallation(attempt: MiniFactorInstallAttempt): Promise<MiniFactorRecovery | undefined> {
    return this.recoverMiniColdInstallation(attempt, "factor", checkedMiniFactorRecovery);
  }

  async recoverMiniNapInstallation(attempt: MiniNapInstallAttempt): Promise<MiniNapRecovery | undefined> {
    return this.recoverMiniColdInstallation(attempt, attempt.selection.format === "omni-mini-connected-factor-install-selection" ? "connected-factor" : "nap", checkedMiniNapRecovery);
  }

  private async recoverMiniColdInstallation<A extends MiniFactorInstallAttempt | MiniNapInstallAttempt, R extends MiniFactorRecovery | MiniNapRecovery>(
    attempt: A, kind: "factor" | "nap" | "connected-factor", checkRecovery: (raw: unknown, attempt: A) => R): Promise<R | undefined> {
    const { selection, intentSha256 } = attempt, { brainId, operationId } = selection;
    if (this.instanceLifecycle.isLoaded(brainId)) return undefined;
    this.requireRuntimeAdmissionOpen();
    if ((await this.repository.get(brainId, false)).config.nativeArchitecture?.formatVersion !== (kind === "factor" ? 8 : 9))
      throw new Error("Mini receipt recovery requires the same original native owner.");
    const token = await this.instanceLifecycle.beginRuntimeReplacement(brainId, operationId);
    const storagePath = this.repository.brainDirectory(brainId);
    const requireCold = () => {
      this.requireRuntimeAdmissionOpen(); this.instanceLifecycle.requireRuntimeReplacement(token);
      if (this.instanceLifecycle.runtimeReplacementPhase(token) !== "suspended" || this.instanceLifecycle.isLoaded(brainId) ||
          this.sharedResources?.activeRuntimeEpoch(brainId) !== undefined)
        throw new Error("Mini must remain unloaded to recover its previous installation receipt.");
    };
    try {
      if (this.instanceLifecycle.runtimeReplacementWasLoaded(token)) return undefined;
      await this.instanceLifecycle.suspendRuntimeReplacement(token);
      return await withBrainWrite(this.repository, brainId, async () => {
        requireCold();
        const native = await this.inspectNativeInstance(brainId);
        if (native.learnedRuntimeResident || native.resume || native.inheritedExecutions?.pending) return undefined;
        const method = kind === "nap" ? "reconcile_mini_connected_nap" : kind === "connected-factor" ? "reconcile_mini_connected_factor" : "reconcile_mini_factor_install";
        const result = checkRecovery(await this.engine.request(method, { brainId, storagePath, selection, intentSha256 },
          ENGINE_REQUEST_NO_DEADLINE, undefined, "foreground", { requestId: `${operationId}.recover-receipt`, owner: "evolution", brainId,
            label: "Recover saved Mini installation receipt only", miniFactorColdBoundary: true, beforeDispatch: requireCold }), attempt);
        if (!this.matchesMiniColdRoot(await this.readMiniColdRoot(brainId, kind), selection, result.status === "committed" ? "after" : "before"))
          throw new Error("Mini receipt recovery differs from the actual saved Root.");
        return result;
      });
    } finally { this.instanceLifecycle.endRuntimeReplacement(token); }
  }

  /** Exact native evolution source; UI/worker objects cannot issue this scope. */
  async installNativeEvolutionSelection(selection: VerifiedNativeEvolutionSelection, operationId: string,
    context: { signal?: AbortSignal; authority?: HostActionOriginAuthority; assertCurrent(): Promise<void> }): Promise<Record<string, unknown>> {
    const custody = nativeEvolutionSelectionCustody(selection), brainId = selection.brainId;
    this.requireRuntimeAdmissionOpen(); this.instanceExecutionGuard?.(brainId);
    const token = await this.instanceLifecycle.beginRuntimeReplacement(brainId, operationId);
    const signal = context.signal ?? new AbortController().signal;
    let installed = false;
    let authority: NativeEvolutionAuthorityTransfer | undefined;
    const requireOperation = async (): Promise<void> => {
      signal.throwIfAborted(); this.requireRuntimeAdmissionOpen(); await context.assertCurrent(); signal.throwIfAborted();
      await authority?.assertCurrent();
      this.instanceLifecycle.requireRuntimeReplacement(token);
      const owner = this.nativeEvolutionReplacements.get(brainId);
      if (owner && !owner.released && (this.engine.pidForBrain(brainId) !== owner.pid ||
          this.sharedResources?.activeRuntimeEpoch(brainId) !== owner.epoch)) throw new Error("Native replacement lost its actual supervisor/RCC owner before release.");
    };
    try {
      if (context.authority) authority = await transferNativeEvolutionAuthority(context.authority, this.instanceLifecycle, token);
      await requireOperation();
      const before = await this.inspectNativeInstance(brainId);
      if (before.resume || before.inheritedExecutions?.pending || [...this.liveChatTurns.values()].some(turn => turn.brainId === brainId)) {
        throw new Error("Finish or explicitly Stop the retained native turn before installing changed learned state; no turn is detached or rebound.");
      }
      if (this.instanceLifecycle.runtimeReplacementWasLoaded(token)) {
        const pid = this.engine.pidForBrain(brainId), epoch = this.sharedResources?.activeRuntimeEpoch(brainId);
        if (!Number.isSafeInteger(pid) || Number(pid) < 1 || epoch === undefined ||
            this.runtimeWorkerEpochs.get(`${brainId}:${pid}`) !== epoch || !this.engine.requestLoadedNativeCandidate) {
          throw new Error("Native replacement needs an actual supported supervisor identity and RCC admission epoch; no local/remote owner is fabricated.");
        }
        this.nativeEvolutionReplacements.set(brainId, { token, selection, pid: pid!, epoch, released: false, requireCurrent: requireOperation });
        const runtime = await this.engine.requestLoadedNativeCandidate<Record<string, unknown>>(
          selection.operation === "promote" ? "evolution.promote" : "evolution.rollback",
          { brainId, storagePath: custody.brainDirectory, candidateId: selection.candidateId, prepareNativeInstallation: true, operationId },
          ENGINE_REQUEST_NO_DEADLINE, signal, { requestId: `${operationId}.prepare`, owner: "evolution", brainId,
            label: "Prepare exact native replacement", beforeDispatch: requireOperation });
        validateNativeEvolutionRuntimeSelection(selection, runtime, operationId);
      } else if (before.learnedRuntimeResident) throw new Error("An unadmitted runtime acquired this unloaded native selection.");
      await requireOperation();
      const hooks: BrainStorageOperationHooks = { signal,
        checkDisk: async (path, bytes) => { await requireOperation(); return requireDiskWrite(path, { operationWriteBytes: bytes }); },
        checkpoint: async () => { await requireOperation(); } };
      return await this.repository.withNativeEvolutionInstallation(selection, operationId, async writer => {
      const owner = this.nativeEvolutionReplacements.get(brainId);
      if (owner) owner.writer = writer;
      await requireOperation();
      const snapshot = await this.repository.snapshotNativeEvolution(selection, hooks, writer);
      await requireOperation();
      await this.engine.claimForeground?.(brainId);
      await this.instanceLifecycle.suspendRuntimeReplacement(token);
      await requireOperation();
      if (owner) {
        if (!owner.released || !owner.boundary) throw new Error("Native replacement did not retain its actual suspend release receipt.");
        await this.repository.bindNativeEvolutionSuspension(writer, owner.boundary, hooks);
      }
      await this.detachInstanceHostContinuations(brainId);
      for (const boundary of this.instanceRecoveryBoundaries) await boundary(brainId, token);
      const verifyUnloaded = async (): Promise<void> => {
        await requireOperation();
        if ((await this.inspectNativeInstance(brainId)).learnedRuntimeResident) throw new Error("The selected native replacement reacquired a runtime during installation.");
      };
      await this.repository.restoreSnapshot(brainId, snapshot.id, hooks, verifyUnloaded, writer);
      installed = true;
      // The durable commit is acknowledged before optional reload. Failure or
      // Stop during reload cannot masquerade as an uncommitted installation.
      const result = await this.repository.recordNativeEvolutionInstallation(selection, snapshot.id, operationId, undefined, writer);
      let state: InstanceLifecycleState;
      try {
        await requireOperation();
        state = await this.instanceLifecycle.reloadRuntimeReplacement(token);
      } catch (error) {
        state = await this.instanceLifecycle.status(brainId);
        return { ...result, installed: true, learnedRuntimeResident: state.learnedRuntimeResident,
          runtimeReloaded: false, lifecycle: state, reloadDeferred: error instanceof Error ? error.message : String(error) };
      }
      return { ...result, installed: true, runtimeReloaded: this.instanceLifecycle.runtimeReplacementWasLoaded(token) && state.phase === "loaded",
        learnedRuntimeResident: state.learnedRuntimeResident, lifecycle: state };
      }, signal);
    } catch (error) {
      if (installed && error && typeof error === "object") Object.assign(error, { nativeInstallationCommitted: true, brainId, operationId });
      throw error;
    } finally {
      authority?.close();
      this.nativeEvolutionReplacements.delete(brainId);
      this.instanceLifecycle.endRuntimeReplacement(token);
    }
  }

  async restoreRecoveryPoint(
    brainId: string,
    snapshotId: string,
    operationId: string,
    operation?: BrainStorageOperationHooks
  ): Promise<BrainDocument> {
    await this.engine.claimForeground?.(brainId);
    const unloaded = await this.unloadInstance(brainId);
    if (unloaded.learnedRuntimeResident || !["unloaded", "suspended"].includes(unloaded.phase)) {
      throw new Error("Recovery waits for an acknowledged native unload; its current turn has not been discarded.");
    }
    await this.detachInstanceHostContinuations(brainId);
    for (const boundary of this.instanceRecoveryBoundaries) await boundary(brainId);
    const verifyUnloaded = async (): Promise<void> => {
      operation?.signal.throwIfAborted();
      const native = await this.inspectNativeInstance(brainId);
      if (native.brainId !== brainId || native.learnedRuntimeResident) {
        throw new Error("The recovered identity has not remained explicitly unloaded.");
      }
      await this.instanceLifecycle.status(brainId);
    };
    try {
      return await this.repository.restoreSnapshot(
        brainId,
        snapshotId,
        operation,
        verifyUnloaded
      );
    } catch (error) {
      // Repository rollback restores the durable prior frontier. It still
      // requires explicit Load; never allocate a model as error recovery.
      await this.instanceLifecycle.status(brainId).catch(() => undefined);
      throw error;
    }
  }

  async workspace(brainId: string): Promise<WorkspaceSnapshot> {
    const brain = await this.repository.get(brainId);
    if (brain.readiness.state !== "ready") {
      throw new Error("This mind is still completing its initial learning.");
    }
    const brainDirectory = this.repository.brainDirectory(brainId);
    const saved = await persistedWorkspaceSnapshot(brainDirectory, brainId);
    const contextObservation = this.instanceLifecycle.isLoaded(brainId)
      ? ownedContextObservation(brainId, this.liveChatTurns.values()) : undefined;
    const { retainedMiniBpw, retainedMiniBpwPresets } = (brain.config.nativeArchitecture?.formatVersion === 9
      ? this.repository.connectedMiniChatSource(brain) : undefined) ?? {};
    const { retainedMiniBpw: _savedMiniBpw, retainedMiniBpwPresets: _savedMiniBpwPresets, ...committed } = saved;
    const snapshot: WorkspaceSnapshot = { ...committed, ...(contextObservation ? { contextObservation } : {}),
      ...(retainedMiniBpw ? { retainedMiniBpw } : {}),
      ...(retainedMiniBpwPresets ? { retainedMiniBpwPresets } : {}) };
    const pendingCompletedResults = await this.actionEvidenceStore(brainId).pendingCount();
    const completedActionResults = { pending: pendingCompletedResults,
      state: this.actionEvidenceDrains.has(brainId) ? "running" as const : pendingCompletedResults === 0 ? "idle" as const :
        this.ownsCompletedActionLearning(brainId) && brain.config.onlineLearning && !this.backgroundLearningSuspendedForLaunch
          ? "pending" as const : "dormant" as const };
    const runtime = this.chatParameterLearningRuntime.get(brainId);
    if (!runtime && brain.config.onlineLearning && !this.backgroundLearningSuspendedForLaunch && snapshot.learning) {
      return { ...snapshot, learning: { ...snapshot.learning, completedActionResults } };
    }
    const persistedLearning = snapshot.learning;
    const background = persistedLearning?.backgroundParameters ?? {
      state: "idle" as const,
      pending: 0,
      completed: 0,
      updatedAt: snapshot.contextWindow.updatedAt
    };
    const liveRuntime = runtime ?? {
      state: brain.config.onlineLearning && !this.backgroundLearningSuspendedForLaunch ? "idle" as const : "paused" as const,
      updatedAt: new Date().toISOString()
    };
    const effectiveRuntime = (!brain.config.onlineLearning || this.backgroundLearningSuspendedForLaunch) && liveRuntime.state !== "pausing"
      ? {
          ...liveRuntime,
          state: "paused" as const,
          pauseReason: this.backgroundLearningSuspendedForLaunch
            ? "launch-override" as const : "user" as const
        }
      : liveRuntime;
    return {
      ...snapshot,
      learning: {
        completedActionResults,
        measuredAt: effectiveRuntime.updatedAt,
        fastNeuralMemory: persistedLearning?.fastNeuralMemory ?? {
          state: "idle",
          safelyStored: false,
          completedTurns: 0,
          connectionUpdatesTotal: 0,
          parameterStepsTotal: 0
        },
        backgroundParameters: {
          ...background,
          ...effectiveRuntime,
          // Counts remain worker-owned durable facts. Runtime state supplies
          // only the live pending/running/completed transition around them.
          pending: background.pending,
          completed: background.completed
        }
      }
    };
  }

  async startFreshAttention(
    brainId: string,
    operationId: string = randomUUID()
  ): Promise<FreshAttentionResult> {
    for (const owner of this.liveChatTurns.values()) if (owner.brainId === brainId) owner.contextMeasurement = undefined;
    this.requireInstanceLoaded(brainId);
    await this.engine.claimForeground?.(brainId);
    return withBrainWrite(this.repository, brainId, async () => {
      const connected = await this.repository.readConnectedMiniLifecycleSource?.(brainId);
      if (connected?.suspendedCheckpointId) throw new Error("Finish or explicitly stop the retained Connected Mini turn before starting Fresh Attention.");
      await this.preflightStart(brainId, connected ? { selectActiveRuntime: false } : undefined);
      const brain = await this.repository.get(brainId);
      if (brain.readiness.state !== "ready") {
        throw new Error(
          "This mind is still completing its initial learning."
        );
      }
      let request = (): Promise<FreshAttentionResult> =>
        this.engine.request<FreshAttentionResult>(
          "fresh_attention",
          {
            brainId,
            operationId,
            config: brain.config,
            storagePath: this.repository.brainDirectory(brainId)
          },
          ENGINE_REQUEST_NO_DEADLINE
        );
      const storagePath = this.repository.brainDirectory(brainId), rootFile = join(storagePath, "engine", "brain.json");
      const rootOptions = { admit: (bytes: number, purpose: string) => this.repository.admitMetadataTransfer(bytes, purpose) };
      let expectedMiniEpoch: number | undefined;
      if (connected) {
        const pid = this.engine.pidForBrain(brainId), registry = this.sharedResources, epoch = registry?.activeRuntimeEpoch(brainId);
        const requireOwner = () => {
          this.requireInstanceLoaded(brainId); registry?.requireSynchronized();
          if (isSideChatForkId(brainId) || !this.engine.independentBrainWorkers || pid === undefined || epoch === undefined || this.engine.pidForBrain(brainId) !== pid ||
              registry?.activeRuntimeEpoch(brainId) !== epoch || this.runtimeWorkerEpochs.get(`${brainId}:${pid}`) !== epoch ||
              [...this.liveChatTurns.values()].some(owner => owner.brainId === brainId) || this.pendingChatOutputs.has(brainId) ||
              this.pendingChatOutputExpectations.has(brainId))
            throw new Error("Connected Mini Fresh Attention needs its original quiet loaded Worker and RAM grant.");
        };
        requireOwner();
        const native = await this.inspectNativeInstance(brainId), prior = await readWholeBrainCatalogMetadata(rootFile, rootOptions);
        const value = objectRecord(prior.value);
        requireOwner();
        if (!native.learnedRuntimeResident || native.resume || native.connectedMini?.selectedRootSha256 !== connected.selectedRootSha256 ||
            sha256(prior.raw) !== connected.selectedRootSha256 || !value || Object.hasOwn(value, "connectedExecution"))
          throw new Error("Connected Mini Fresh Attention could not verify the exact quiet parent Root.");
        const previous = Object.hasOwn(value, MINI_CONNECTED_ATTENTION_FIELD) ? checkedMiniConnectedFreshAttention(value[MINI_CONNECTED_ATTENTION_FIELD]) : undefined;
        expectedMiniEpoch = previous?.operationId === operationId ? previous.epoch : (previous?.epoch ?? 0) + 1;
        const signal = new AbortController().signal;
        request = () => this.engine.requestLoadedConnectedMiniFreshAttention<typeof result>({ brainId, operationId, storagePath,
          expectedRootSha256: connected.selectedRootSha256 }, pid!, signal, { requestId: operationId, brainId, owner: "system",
          label: "Start Connected Mini Fresh Attention", beforeDispatch: requireOwner });
      }
      let result: FreshAttentionResult & { connectedMiniSelectedRootSha256?: string };
      try {
        result = await request();
      } catch (error) {
        // The worker may stop after atomically replacing brain.json but before
        // Electron receives the result. Retry the same operation identity;
        // the engine returns its persisted idempotent boundary rather than
        // advancing a second attention epoch.
        try {
          if (connected) {
            // On v9 a retry is receipt recovery only, not permission to
            // restart a cancelled pre-publication quiet mutation.
            const observed = objectRecord((await readWholeBrainCatalogMetadata(rootFile, rootOptions)).value);
            if (checkedMiniConnectedFreshAttention(observed?.[MINI_CONNECTED_ATTENTION_FIELD]).operationId !== operationId) throw error;
          }
          result = await request();
        } catch {
          throw error;
        }
      }
      if (
        result.format !== "omni-fresh-attention-boundary" ||
        result.formatVersion !== 1 ||
        result.brainId !== brainId ||
        result.committed !== true ||
        result.boundary?.operationId !== operationId ||
        !Number.isSafeInteger(result.boundary?.epoch) ||
        result.boundary.epoch < 1 ||
        !/^[a-f0-9]{64}$/.test(result.parameterChecksum) ||
        !/^[a-f0-9]{64}$/.test(result.fastSynapseChecksum) ||
        !/^[a-f0-9]{64}$/.test(result.substrateContentSha256) ||
        result.parameterChecksum !== result.boundary.parameterChecksum ||
        result.fastSynapseChecksum !== result.boundary.fastSynapseChecksum ||
        result.substrateContentSha256 !==
          result.boundary.substrateContentSha256 ||
        result.messagesPreserved !== result.boundary.messagesPreserved ||
        result.tracesPreserved !== result.boundary.tracesPreserved ||
        result.synapsesPreserved !== result.boundary.synapsesPreserved ||
        result.replayEntries !== result.boundary.replayEntries ||
        ![
          result.messagesPreserved,
          result.tracesPreserved,
          result.synapsesPreserved,
          result.replayEntries
        ].every((value) => Number.isSafeInteger(value) && value >= 0) ||
        result.rawPriorDialogueEligible !== false
      ) {
        throw new Error(
          "The neural worker returned an invalid fresh-attention receipt."
        );
      }
      if (connected) {
        const committed = await readWholeBrainCatalogMetadata(rootFile, rootOptions), root = objectRecord(committed.value);
        const boundary = checkedMiniConnectedFreshAttention(root?.[MINI_CONNECTED_ATTENTION_FIELD]);
        if (root?.format !== "omni-mini-connected-engine" || root.brain_id !== brainId || root.architectureSha256 !== connected.descriptor.sha256 ||
            result.connectedMiniSelectedRootSha256 !== sha256(committed.raw) || boundary.epoch !== expectedMiniEpoch ||
            !isDeepStrictEqual(boundary, result.boundary) || result.pagedCleanupPending !== false)
          throw new Error("Connected Mini Fresh Attention did not select the acknowledged controller boundary.");
      }
      return result;
    });
  }

  async modalityCapabilities(
    brainId: string
  ): Promise<NeuralModalityCapabilities> {
    const brain = await this.repository.get(brainId);
    const brainDirectory = this.repository.brainDirectory(brainId);
    if (brain.readiness.state !== "ready") {
      throw new Error("This mind is still completing its initial learning.");
    }
    const persisted = await persistedModalityCapabilities(brainDirectory, brainId);
    if (brain.config.nativeArchitecture?.formatVersion !== 9) return persisted;
    const connected = this.repository.connectedMiniChatSource(brain);
    // Format 9 has no legacy engine.config. The verified parent configs
    // establish the joint audio profile; it is not a speech-quality claim.
    const audioRegionAvailable = connected?.pcmWavWindowSamples !== undefined;
    return { ...persisted, audioRegionAvailable, ...(connected ? { hardwareTier: connected.descriptor.hardwareTier } : {}),
      detail: audioRegionAvailable ? "The original Connected Mini audio regions are enabled for raw-audio Chat. Speech quality is unverified."
        : "The selected Connected Mini graph has no verified original joint audio profile." };
  }

  async currentChatAttentionEpoch(brainId: string): Promise<number> {
    const metadata = await committedEngineMetadata(this.repository.brainDirectory(brainId));
    if (!metadata || metadata.brain_id !== brainId) throw new Error("The saved neural attention owner is unavailable.");
    const raw = metadata.fresh_attention_boundary;
    if (raw === null || raw === undefined) return 0; // same native initial-epoch contract, not a guessed live value
    if (metadata.format === "omni-mini-connected-engine") return checkedMiniConnectedFreshAttention(raw).epoch;
    const epoch = objectRecord(raw)?.epoch;
    if (!Number.isSafeInteger(epoch) || Number(epoch) < 1) throw new Error("The saved neural attention epoch is invalid.");
    return Number(epoch);
  }

  requireChatOutputContinuation(cap: ChatOutputPendingContinuation): void {
    const binding = outputContinuations.get(cap), pending = binding?.pending;
    if (!binding || binding.service !== this || !pending || pending.phase === "finished" ||
        this.pendingChatOutputs.get(cap.brainId) !== pending || this.liveChatTurns.get(pending.turnKey) !== pending.owner ||
        this.pendingChatOutputExpectations.get(cap.brainId) !== pending.expectation || pending.owner.detached)
      throw new Error("Retained reply no longer has its exact original Main invocation.");
  }
  pendingChatOutputDisposition(error: unknown, brainId: string, turnId: string): ChatOutputPendingContinuation | undefined {
    const cap = error instanceof Error ? this.chatOutputPendingErrors.get(error) : undefined;
    if (!cap || cap.brainId !== brainId || cap.turnId !== turnId) return undefined;
    cap.require(); return cap;
  }
  private holdChatOutput(pending: PendingChatOutput, cause: unknown): Error {
    pending.phase = "held"; pending.denialVersion = pending.recoveryVersion;
    const cap = pending.continuation ??= new ChatOutputPendingContinuation(outputContinuationKey, this, pending);
    const error = new Error(`The original reply is retained: ${cause instanceof Error ? cause.message.slice(0, 512) : String(cause).slice(0, 512)}`);
    this.chatOutputPendingErrors.set(error, cap); return error;
  }
  waitForChatOutputRecovery(cap: ChatOutputPendingContinuation, signal?: AbortSignal): Promise<void> {
    cap.require(); signal?.throwIfAborted();
    const pending = outputContinuations.get(cap)!.pending;
    if (pending.recoveryVersion > pending.denialVersion) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const finish = (error?: Error) => {
        pending.waiters.delete(waiter); signal?.removeEventListener("abort", aborted);
        if (error) reject(error); else resolve();
      };
      const waiter = { resolve: () => finish(), reject: (error: Error) => finish(error) };
      const aborted = () => finish(signal?.reason instanceof Error ? signal.reason : new Error("This caller left the retained-output recovery wait."));
      pending.waiters.add(waiter); signal?.addEventListener("abort", aborted, { once: true });
      if (signal?.aborted) aborted();
    });
  }
  /** Only actual reviewed selection acceptance or explicit same-owner Retry
   * calls this. No poll/timer/serialized allocation flag advances it. */
  notifyChatOutputRecovery(expectation: ChatOutputReceiveExpectation): void {
    const pending = [...this.pendingChatOutputs.values()].find(entry => entry.expectation === expectation);
    if (!pending || pending.phase !== "held" || !pending.continuation) throw new Error("No exact held reply owns this recovery event.");
    pending.continuation.require();
    if (!expectation.retainedResume() && !expectation.retainedDeliveryTarget())
      throw new Error("Reply recovery has no original retained finisher/result source.");
    pending.recoveryVersion++;
    for (const waiter of [...pending.waiters]) waiter.resolve();
  }
  /** Allocation review may be proactive, before any output waiter exists.
   * Absence is a no-op, never a recovered-result or mutation capability. */
  notifyChatOutputRecoveryIfHeld(expectation: ChatOutputReceiveExpectation): void {
    for (const pending of this.pendingChatOutputs.values()) {
      if (pending.expectation !== expectation) continue;
      if (pending.phase === "held" && pending.continuation) this.notifyChatOutputRecovery(expectation);
      return;
    }
  }
  async continueChatOutput(cap: ChatOutputPendingContinuation, signal?: AbortSignal,
    onStream?: (event: NeuralChatStreamEvent) => void): Promise<ChatResult> {
    cap.require(); signal?.throwIfAborted();
    const pending = outputContinuations.get(cap)!.pending;
    if (pending.attempt) return pending.attempt;
    pending.stream = onStream ?? pending.stream;
    const attempt = withBrainWrite(this.repository, cap.brainId,
      () => this.inChatOutputWriter(pending, () => this.retryPendingChatOutput(pending, signal)), signal);
    pending.attempt = attempt;
    // A direct call through this actual capability is the explicit same-owner
    // Retry event. Publish it only after installing the single-flight attempt.
    if (pending.phase === "held") {
      pending.recoveryVersion++;
      for (const waiter of [...pending.waiters]) waiter.resolve();
    }
    try { return await attempt; } finally { if (pending.attempt === attempt) pending.attempt = undefined; }
  }

  /** Only an actual Core/result pair may retain an already-returned reply.
   * A renderer error or shaped delivery record cannot issue this capability. */
  holdChatOutputForPresentation(result: ChatResult, cause: unknown): ChatOutputPendingContinuation {
    const pending = this.pendingForChatOutputResult(result);
    if (!pending?.core) throw new Error("This result has no original retained Main reply custodian.");
    this.requirePendingChatOutput(pending); pending.core.requireBudgetResult(result, pending.expectation);
    this.holdChatOutput(pending, cause); return pending.continuation!;
  }
  actualCoreForOutputBudget(expectation: ChatOutputReceiveExpectation): MainChatResultCustody | undefined {
    let pending: PendingChatOutput | undefined;
    for (const entry of this.pendingChatOutputs.values()) if (entry.expectation === expectation) { pending = entry; break; }
    if (!pending || pending.expectation !== expectation || !pending.core || !pending.result) return undefined;
    this.requirePendingChatOutput(pending); pending.core.requireBudgetResult(pending.result, expectation); return pending.core;
  }
  /** The exact accepted review is retained separately from the irreversible
   * epoch handoff. A denied header copy cannot block a later larger review,
   * and continuation cannot publish the old settings in the meantime. */
  async refreshPendingOutputConfiguration(expectation: ChatOutputReceiveExpectation, actualSavedBrain: BrainDocument): Promise<void> {
    const pending = this.pendingChatOutputs.get(actualSavedBrain.id);
    if (!pending || pending.expectation !== expectation || !pending.core || !pending.result) return;
    const reviewed = this.reviewedOutputConfigurations.get(actualSavedBrain.id);
    this.requirePendingChatOutput(pending);
    if (!reviewed || reviewed.expectation !== expectation || reviewed.acceptedRamEpoch === undefined ||
        this.sharedResources?.activeRuntimeEpoch(actualSavedBrain.id) !== reviewed.acceptedRamEpoch ||
        resourceConfigurationHash(actualSavedBrain.config) !== resourceConfigurationHash(reviewed.savedConfig))
      throw new Error("Reply header refresh requires its actual accepted saved RAM review.");
    pending.headerRefresh = { reviewed, saved: Object.freeze({ id: actualSavedBrain.id, config: actualSavedBrain.config,
      name: actualSavedBrain.name, updatedAt: actualSavedBrain.updatedAt }) };
    await this.refreshPendingChatOutputHeader(pending);
  }
  private async refreshPendingChatOutputHeader(pending: PendingChatOutput): Promise<void> {
    const refresh = pending.headerRefresh;
    if (!refresh || !pending.core || !pending.result) return;
    const current = () => {
      this.requirePendingChatOutput(pending);
      if (pending.headerRefresh !== refresh || this.reviewedOutputConfigurations.get(pending.owner.brainId) !== refresh.reviewed ||
          refresh.reviewed.expectation !== pending.expectation || refresh.reviewed.acceptedRamEpoch === undefined ||
          this.sharedResources?.activeRuntimeEpoch(pending.owner.brainId) !== refresh.reviewed.acceptedRamEpoch ||
          resourceConfigurationHash(refresh.saved.config) !== resourceConfigurationHash(refresh.reviewed.savedConfig))
        throw new Error("Reply header copy changed its actual accepted review/source epoch.");
    };
    current();
    await pending.core.refreshKnownResultConfiguration(pending.result, pending.expectation, refresh.saved, current);
    if (pending.headerRefresh === refresh) pending.headerRefresh = undefined;
  }
  /** Called only by the actual accepted reviewed-RAM writer. This finite pass
   * can retire exact failed non-desktop copies, never issue another delivery,
   * retry inference, or forgive an unrelated owner/epoch's allocation. */
  private async retryNonDesktopOutputAfterAcceptedReview(expectation: ChatOutputReceiveExpectation): Promise<void> {
    let pending: PendingChatOutput | undefined;
    for (const entry of this.pendingChatOutputs.values()) if (entry.expectation === expectation) { pending = entry; break; }
    if (!pending || !pending.core) return;
    const core = pending.core;
    const reviewed = this.reviewedOutputConfigurations.get(pending.owner.brainId);
    this.requirePendingChatOutput(pending);
    if (!reviewed || reviewed.expectation !== expectation || reviewed.acceptedRamEpoch === undefined ||
        this.sharedResources?.activeRuntimeEpoch(pending.owner.brainId) !== reviewed.acceptedRamEpoch)
      throw new Error("Non-desktop cleanup awaits its actual accepted reply RAM review.");
    const actual = pending;
    await this.inChatOutputWriter(actual, () => retryNonDesktopChatOutputCleanup(actual.owner.brainId, core));
  }
  chatOutputActionDisposition(result: ChatResult, action: StructuredAction): Readonly<{ state: "original-live" | "review"; reason?: string }> | undefined {
    const pending = this.pendingForChatOutputResult(result), binding = this.chatOutputActionOwners.get(action);
    if (!pending) return undefined;
    this.requirePendingChatOutput(pending); pending.core?.requireResult(result);
    if (!pending.core || !binding || binding.pending !== pending)
      throw new Error("Retained reply action is not its original projected proposal.");
    binding.guard.require(); return binding.disposition;
  }
  private pendingForChatOutputResult(result: ChatResult): PendingChatOutput | undefined {
    const direct = this.chatOutputResultOwners.get(result);
    if (direct) return direct;
    const actualCore = chatOutputCustodyFor(result);
    if (!actualCore) return undefined;
    for (const pending of this.pendingChatOutputs.values()) if (pending.core === actualCore) return pending;
    return undefined;
  }
  private requirePendingChatOutput(pending: PendingChatOutput): void {
    const id = pending.owner.brainId;
    if (pending.phase === "finished" || this.pendingChatOutputs.get(id) !== pending ||
        this.liveChatTurns.get(pending.turnKey) !== pending.owner || pending.owner.detached ||
        this.pendingChatOutputExpectations.get(id) !== pending.expectation)
      throw new Error("Reply delivery lost its actual original Main turn owner.");
  }
  private async inChatOutputWriter<T>(pending: PendingChatOutput, operation: () => Promise<T>): Promise<T> {
    const scope = { pending, active: true };
    try { return await this.chatOutputWriterScope.run(scope, operation); }
    finally { scope.active = false; }
  }
  private hasRetainedChatOutput(pending: PendingChatOutput): boolean {
    this.requirePendingChatOutput(pending);
    if (pending.core || pending.expectation.retainedDeliveryTarget()) return true;
    try { return Boolean(pending.expectation.retainedResume()); }
    catch { return false; } // No originally dispatched/live child is not a resume grant.
  }
  private forgetWorkingChatOutput(pending: PendingChatOutput): void {
    if (pending.source || pending.core || pending.storage || pending.documentRead || pending.projectionLease)
      throw new Error("An allocated reply cannot be forgotten as an unstarted output.");
    pending.expectation.requireNoUnfinishedSavedOrigin();
    pending.phase = "finished";
    if (this.pendingChatOutputs.get(pending.owner.brainId) === pending) this.pendingChatOutputs.delete(pending.owner.brainId);
    if (this.pendingChatOutputExpectations.get(pending.owner.brainId) === pending.expectation)
      this.pendingChatOutputExpectations.delete(pending.owner.brainId);
  }
  /** Invoked only AFTER the private rich projection/request frame unwinds.
   * Worker output remains unreceipted and its original immutable body survives. */
  private async cleanupFailedChatOutputCopy(pending: PendingChatOutput): Promise<void> {
    this.requirePendingChatOutput(pending);
    if (pending.core) return;
    pending.failedCopyCleanup = true;
    await pending.documentRead?.close(); pending.documentRead = undefined;
    await pending.projectionLease?.endAllocationPhase(); pending.projectionLease = undefined;
    if (pending.source) {
      await this.sharedResources!.retireFailedHostResultStorage(pending.source);
      await this.engine.retireFailedChatOutputReceive(pending.source.target);
    } else {
      const target = pending.expectation.retainedDeliveryTarget();
      if (target) await this.engine.retireFailedChatOutputReceive(target);
    }
    await pending.expectation.retryCleanup();
    pending.raw = undefined; pending.rawGuard = undefined; pending.source = undefined;
    pending.storage = undefined; pending.result = undefined; pending.failedCopyCleanup = false;
  }
  private async finishPendingChatOutput(pending: PendingChatOutput, raw: WorkerChatResult): Promise<ChatResult> {
    this.requirePendingChatOutput(pending);
    const id = pending.owner.brainId, registry = this.sharedResources, reading = this.chatOutputSourceMemoryReading;
    if (!registry || !reading) throw new Error("Original reply delivery requires the actual Main RAM/storage authorities.");
    const source = this.engine.chatOutputReceiveSource(id, raw);
    pending.source = source; pending.raw = raw; pending.rawGuard = captureChatOutputProjection(raw);
    const current = () => { this.requirePendingChatOutput(pending); source.requireResult(raw); pending.rawGuard!.require(); };
    current();
    pending.storage = await registry.reserveHostResultStorage(source);
    await pending.storage.publish(); pending.storage.requirePublished(source); current();
    const pid = this.engine.pidForBrain(id);
    if (!Number.isSafeInteger(pid) || pid === process.pid) throw new Error("Reply projection lost its actual loaded Worker.");
    // Keep this issued owner even when its first quota/FD operation fails.
    const read = pending.documentRead = issueChatOutputDocumentRead(source, this.repository.toolPermissionStore,
      registry, pid!, () => reading(id), current);
    await read.prepare();
    const brain = await this.repository.readForChatOutput(read, pending.projection.provenance, pending.projection.miniSource);
    current();
    const graph = captureChatOutputProjection({ brain, raw, attachments: pending.projection.taskAttachments });
    const beforeCopy = () => { current(); read.requireAdmitted(); graph.require(); };
    pending.projectionLease = await registry.reserveHostReceive(id, pid!, 0, graph.forecastBytes, () => reading(id), beforeCopy);
    beforeCopy();
    // Keep selected document/SQLite guards through the LAST copy-admission
    // callback; release readonly transactions before the intended writer save.
    await read.closeSources(); current(); graph.require();
    const result = await this.projectChatOutput(brain, raw, pending.owner.turnId, pending.projection,
      pending.owner.inheritedExecutionId, pending);
    current(); source.requireReplyProjection(result.brainMessage.id, result.brainMessage.content, result.trace.id);
    const primaryKvResume = pending.primaryKvResume;
    const miniPrimaryKvResumeReceipt = primaryKvResume && issueMiniPrimaryKvResumeReceipt({
      brainId: id, turnId: pending.owner.turnId, checkpointId: primaryKvResume.checkpointId,
      workerPid: primaryKvResume.workerPid, reply: source,
      requireCurrent: () => {
        this.requirePendingChatOutput(pending);
        if (pending.source !== source || source.target.inputSha256 !== primaryKvResume.inputSha256)
          throw new Error("Mini primary KV receipt lost its original retained reply.");
        primaryKvResume.requireRuntime();
      },
    });
    const core = issueMainChatResultCustody({ source, rawWorkerResult: raw, result, storage: pending.storage,
      expectation: pending.expectation, engine: this.engine, registry, memoryReading: () => reading(id),
      ...(pending.retainedMiniResumeOwner ? { retainedMiniResumeOwner: pending.retainedMiniResumeOwner } : {}),
      ...(miniPrimaryKvResumeReceipt ? { miniPrimaryKvResumeReceipt } : {}),
      finished: async (actualCore, permit) => {
        if (pending.core !== actualCore) throw new Error("Reply completion has another actual Core owner.");
        const finish = async () => {
          this.requirePendingChatOutput(pending);
          await pending.documentRead?.close(); pending.documentRead = undefined;
          await pending.projectionLease?.endAllocationPhase(); pending.projectionLease = undefined;
          await this.applyReviewedOutputConfigurationUnlocked(id, source.target, permit);
          // Finish fallible task-scope retirement while both actual maps are
          // still retained. A lost cleanup ACK must remain retryable by Core.
          pending.owner.settleOutput?.();
          pending.phase = "finished";
          this.pendingChatOutputs.delete(id); this.pendingChatOutputExpectations.delete(id);
          pending.raw = undefined; pending.rawGuard = undefined; pending.result = undefined;
          pending.source = undefined; pending.storage = undefined;
          for (const waiter of pending.waiters) waiter.resolve();
        };
        const scope = this.chatOutputWriterScope.getStore();
        if (scope?.active && scope.pending === pending) await finish();
        else await withBrainWrite(this.repository, id, finish);
      } });
    pending.core = core; pending.result = result; pending.phase = "core";
    this.chatOutputResultOwners.set(result, pending);
    // Indexed original body (including every proposal argument) and the actual
    // desktop projection are durable before the Worker may retire its body.
    await core.acknowledgeWorker(); await this.completeChatOutputLifecycle(pending); return result;
  }
  private async completeChatOutputLifecycle(pending: PendingChatOutput): Promise<void> {
    this.requirePendingChatOutput(pending);
    if (pending.lifecycleCompleted) return;
    if (pending.owner.inheritedExecutionId) await this.instanceLifecycle.status(pending.owner.brainId);
    this.instanceLifecycle.completed(pending.owner.brainId); pending.lifecycleCompleted = true;
  }
  private async retryPendingChatOutput(pending: PendingChatOutput, signal?: AbortSignal): Promise<ChatResult> {
    this.requirePendingChatOutput(pending); signal?.throwIfAborted();
    try {
      if (pending.core && pending.result) {
        const result = pending.result;
        await this.refreshPendingChatOutputHeader(pending);
        await pending.core.acknowledgeWorker(); await this.completeChatOutputLifecycle(pending);
        await this.completeAgentParentOutputReview(pending.expectation);
        // Releasing a real review can now finish an already-closed Core and
        // clear its Service fields. Return only the original captured result;
        // never resurrect that retired pending record as a live Core.
        if (pending.phase !== "finished") pending.phase = "core";
        return result;
      }
      await this.cleanupFailedChatOutputCopy(pending);
      const source = pending.expectation.retainedResume(), target = pending.expectation.retainedDeliveryTarget();
      const deliverySignal = signal ?? new AbortController().signal;
      if (!source && !target) throw new Error("Reply retry has no actual retained finisher or sealed delivery target.");
      const listener = (event: EngineEvent) => pending.forwardEvent?.(event);
      this.engine.on("event", listener);
      let raw: WorkerChatResult;
      try {
        raw = await (source ? this.engine.requestChatOutputResume(pending.expectation, deliverySignal) :
          this.engine.requestChatOutputDelivery(target!, this.repository.brainDirectory(pending.owner.brainId), deliverySignal,
            pending.expectation)) as WorkerChatResult;
      } finally { this.engine.off("event", listener); }
      return await this.finishPendingChatOutput(pending, raw);
    } catch (error) {
      // A final review release can finish the real Core before losing its
      // return ACK. Its private release ticket remains separately retryable;
      // do not mask that error with a live-pending check or resurrect custody.
      if (pending.phase === "finished") throw error;
      if (!pending.core) {
        try { await this.cleanupFailedChatOutputCopy(pending); }
        catch (cleanupError) { throw this.holdChatOutput(pending, cleanupError); }
      }
      if (this.hasRetainedChatOutput(pending)) throw this.holdChatOutput(pending, error);
      throw error;
    }
  }

  async chat(
    id: string,
    input: string,
    signal?: AbortSignal,
    onStream?: (event: NeuralChatStreamEvent) => void,
    turnId: string = randomUUID(),
    responseTokenBudget?: number,
    temporarySteeringContext?: TemporarySteeringContext,
    toolObservationWaitMs?: number,
    initialResume?: InstanceResumeFrontier,
    inheritedExecutionId?: string,
    appInput?: NativeAppChatInput,
    nativeAudioInput?: NativeAudioInput,
    onBestWorkEffect?: (effect: BestWorkDeferredEffect) => Promise<void>,
    companionResuspensionSha256?: string
  ): Promise<ChatResult> {
    await this.nativeUnlearningChatBoundary?.waitUntilIdle(id, signal);
    if (input === "" && initialResume && nativeAudioInput === undefined) {
      this.requireInstanceLoaded(id, initialResume.turnId);
      const retained = inheritedExecutionId
        ? (await this.engine.inheritedExecutionPresentation(id, this.repository.brainDirectory(id), inheritedExecutionId)).presentation
        : (await this.inspectNativeInstance(id)).presentation;
      const raw = objectRecord(retained?.inputReceipt)?.nativeAudioInput;
      if (raw === undefined) throw new Error("The saved empty-input turn has no authenticated native audio source.");
      nativeAudioInput = verifiedNativeAudioReceipt(raw).input;
    }
    nativeAudioInput = nativeAudioInput === undefined ? undefined : verifiedNativeAudioInput(nativeAudioInput);
    const message = nativeAudioInput ? input === "" ? "" : (() => { throw new Error("Native audio cannot contain a transcript substitute."); })() : cleanMessage(input);
    const inputSha256 = expectedChatInputHash(message, nativeAudioInput);
    const retainedOutput = this.pendingChatOutputs.get(id);
    if (retainedOutput) {
      this.requirePendingChatOutput(retainedOutput);
      if (retainedOutput.owner.turnId === turnId && retainedOutput.owner.inputSha256 === inputSha256)
        throw this.holdChatOutput(retainedOutput, new Error("Continue this original retained output instead of sending its input again."));
      throw new Error("The previous original reply still owns its delivery/copy boundary; finish or review it before another input.");
    }
    if (nativeAudioInput && (appInput || !initialResume && (nativeAudioInput.attachment.turnId !== turnId || nativeAudioInput.attachment.brainId !== id))) throw new Error("Native audio input belongs to another turn or source.");
    if (appInput && (checkedChatInputProvenance(appInput.provenance).inputSha256 !== sha256(message) || initialResume || inheritedExecutionId)) throw new Error("App task proof does not match this original input boundary.");
    signal?.throwIfAborted();
    const sizingBrain = await this.repository.get(id);
    if (sizingBrain.readiness.state !== "ready") throw new Error("This mind is still completing its initial learning and cannot chat yet.");
    this.requireInstanceLoaded(id, initialResume?.turnId);
    let taskScopeValidation: { activeLocalScopeOnly: true } | undefined;
    if (initialResume) {
      const current = inheritedExecutionId ? await this.instanceInheritedResumePresentation(id, inheritedExecutionId) : await this.instanceResumePresentation(id);
      if (!current || current.frontier.checkpointId !== initialResume.checkpointId || current.frontier.turnId !== turnId ||
          current.input !== message || current.frontier.inputSha256 !== inputSha256) throw new Error("The original saved turn changed before reattachment.");
      if (companionResuspensionSha256 !== undefined && current.companionResuspensionSha256 !== companionResuspensionSha256)
        throw new Error("The companion's reviewed inherited checkpoint changed before reattachment.");
      if (inheritedExecutionId && this.taskAttachmentService?.activateInheritedResume) {
        await this.taskAttachmentService.activateInheritedResume(await this.taskFileContextFromInherited(id, inheritedExecutionId, current));
      } else if (await this.taskAttachmentService?.hasContinuationScope?.(id, turnId)) {
        if (!inheritedExecutionId && isLocalNonEffectResumeFrontier(current.frontier)) {
          if (!this.taskAttachmentService?.validateCurrentInput) throw new Error("The original active local task file scope is unavailable.");
          taskScopeValidation = { activeLocalScopeOnly: true };
        } else if (this.taskAttachmentService?.activateRetained) {
          // Scope activation is AFTER exact native frontier/current-owner verification, never a Load click or renderer turn ID.
          const inherited = inheritedExecutionId ? await this.engine.inheritedExecutionPresentation(id, this.repository.brainDirectory(id), inheritedExecutionId) : undefined;
          const native = inherited ? undefined : await this.inspectNativeInstance(id);
          await this.taskAttachmentService.activateRetained(verifiedTaskContinuationResume({ brainId: id,
            frontier: initialResume, input: message, inputSha256, inheritedExecutionId }, inherited ?? native!));
        }
      }
    }
    await this.taskAttachmentService?.validateCurrentInput?.(id, turnId, inputSha256, signal, taskScopeValidation);
    const inputCapacity = chatInputCapacity(message, sizingBrain.config.contextWindowTokens);
    if (!inputCapacity.fits) {
      // Recover an already committed exact turn without admitting it again.
      // Changing the selected context must not invalidate a lost acknowledgement.
      const metadata = await committedEngineMetadata(this.repository.brainDirectory(id));
      const completed = metadata?.brain_id === id && Array.isArray(metadata.completed_chat_turns)
        ? metadata.completed_chat_turns.map(objectRecord).find((receipt) =>
          receipt?.turnId === turnId && receipt.inputSha256 === inputSha256)
        : undefined;
      if (completed && Number.isSafeInteger(completed.inferenceCount) && Number(completed.inferenceCount) > 0) {
        signal?.throwIfAborted();
        const recovered = await this.reconcileCommittedChat(id, {
          turnId, input: message, inputSha256,
          minimumInferenceCount: Number(completed.inferenceCount) - 1
        });
        if (recovered) return recovered;
      }
      throw new Error(inputCapacity.reason);
    }
    signal?.throwIfAborted();
    const turnKey = chatTurnKey(id, turnId);
    if (this.liveChatTurns.has(turnKey)) throw new Error("This chat turn already owns the neural write boundary.");
    let rejectDetached!: (error: InstanceContinuationDetachedError) => void, resolveSettled!: () => void;
    const detached = new Promise<never>((_resolve, reject) => { rejectDetached = reject; });
    void detached.catch(() => undefined); // The native boundary may be reached before its host wait is installed.
    const settled = new Promise<void>((resolve) => { resolveSettled = resolve; });
    const ownership: LiveChatTurnOwner = { brainId: id, turnId, inputSha256, inheritedExecutionId, inputSignal: signal,
      ultraNative: sizingBrain.config.nativeArchitecture?.hardwareTier === "ultra-workstation",
      chatDispatched: false, outputEnded: false, settled,
      detach(error: InstanceContinuationDetachedError) { this.detached = error; rejectDetached(error); } };
    this.liveChatTurns.set(turnKey, ownership);
    let outputSettled = false;
    ownership.settleOutput = () => {
      if (outputSettled) return;
      this.connectedMiniNeuralCaptureTurns.get(ownership)?.flight?.abandon();
      this.taskAttachmentService?.finishInheritedExecution?.(id, turnId);
      this.suspendedTurnWaiters.get(turnKey)?.(); this.suspendedObservations.delete(turnKey);
      this.suspendedActionSettlements.delete(turnKey);
      const resumeBackground = this.instanceLifecycle.canRun(id) && ![...this.liveChatTurns.values()].some(turn => turn !== ownership && turn.brainId === id);
      outputSettled = true;
      if (this.liveChatTurns.get(turnKey) === ownership) this.liveChatTurns.delete(turnKey);
      resolveSettled();
      if (resumeBackground) {
        try { this.selectCompletedActionLearningOwner(id); }
        catch (error) { console.warn("Optional completed-action learning remains unscheduled:", error); }
      }
    };
    let minimumInferenceCount: number | undefined;
    let neuralRequestStarted = false;
    let resume = initialResume;
    let selectedEffectActionId: string | undefined;
    let connectedMiniAgent: ConnectedMiniBestWorkAgentProof | undefined;
    const dispatchedBestWorkEffects = new Set<string>();
    const refreshInheritedFrontier = async (dispatch: boolean, composerPaused = false) => {
      const current = await this.inspectNativeInstance(id);
      if (!current.inheritedExecutions) throw new Error("The inherited pause has no durable root queue receipt.");
      if (dispatch && inheritedExecutionId) {
        this.instanceLifecycle.noteBestWorkInheritedActionFrontier(id, inheritedExecutionId, turnId, current.inheritedExecutions);
      } else this.instanceLifecycle.noteInheritedFrontier(id, current.inheritedExecutions, composerPaused);
    };
    try {
      if (!initialResume) await this.settleIdleForHuman(id, turnId, inputSha256, signal,
        () => this.engine.claimForeground?.(id));
      else await this.engine.claimForeground?.(id);
      signal?.throwIfAborted();
      while (true) {
        await this.nativeUnlearningChatBoundary?.waitUntilIdle(id, signal);
        const waitController = new AbortController();
        const abortWait = (): void => waitController.abort(signal?.reason);
        signal?.addEventListener("abort", abortWait, { once: true });
        if (signal?.aborted) abortWait();
        try { await Promise.race([this.waitUntilInstanceLoaded(id, waitController.signal, turnId), detached]); }
        finally {
          signal?.removeEventListener("abort", abortWait);
          waitController.abort(new Error("This host attachment left its Load wait."));
        }
        if (ownership.detached) throw ownership.detached;
        if (selectedEffectActionId !== undefined && resume) {
          const actionId = selectedEffectActionId, frontier = resume, agent = connectedMiniAgent;
          selectedEffectActionId = undefined;
          connectedMiniAgent = undefined;
          if (!onBestWorkEffect || dispatchedBestWorkEffects.has(actionId)) {
            if (inheritedExecutionId) await refreshInheritedFrontier(false);
            else this.instanceLifecycle.noteFrontier(id, frontier);
            throw new Error("The selected action is retained but its original result is not available. It was not dispatched again.");
          }
          const requireCurrent = () => {
            signal?.throwIfAborted();
            if (this.liveChatTurns.get(turnKey) !== ownership || ownership.detached || ownership.chatDispatched ||
                ownership.steerSuccessor || ownership.outputEnded || !this.instanceLifecycle.canRun(id, turnId))
              throw new Error("The selected Best Work action no longer owns the original live reply.");
            if (agent) this.requireConnectedMiniAgentNativeOwner(permit, agent, true);
          };
          const permit = issueBestWorkDeferredEffect({ brainId: id, turnId, actionId, checkpointId: frontier.checkpointId,
            ...(inheritedExecutionId ? { inheritedExecutionId } : {}) }, requireCurrent);
          if (agent) this.connectedMiniAgentProofs.set(permit, agent);
          (ownership.selectedActionFrontiers ??= new Set()).add(permit);
          dispatchedBestWorkEffects.add(actionId);
          try { requireCurrent(); await onBestWorkEffect(permit); }
          catch (error) {
            if (!signal?.aborted && !ownership.detached) {
              if (inheritedExecutionId) await refreshInheritedFrontier(false);
              else this.instanceLifecycle.noteFrontier(id, frontier);
            }
            throw error;
          } finally { retireBestWorkDeferredEffect(permit); }
          continue;  // Recheck Load, Stop, and writer admission before resuming.
        }
        const result = await withBrainWrite(this.repository, id, async () => {
          if (this.nativeUnlearningChatBoundary?.isActive(id)) return { unlearningHeld: true as const };
          if (!this.instanceLifecycle.isLoaded(id)) return { hostPaused: true as const };
          if (minimumInferenceCount === undefined) {
            const brain = await this.repository.get(id);
            const mini = brain.config.nativeArchitecture?.formatVersion === 9 ? this.repository.connectedMiniChatSource(brain) : undefined;
            minimumInferenceCount = mini ? await readSelectedMiniInferenceCount(this.repository.brainDirectory(id), mini,
              { signal, admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) }) : brain.counters.inferenceCount;
          }
          return this.chatUnlocked(id, message, signal, onStream, turnId, responseTokenBudget,
            () => { neuralRequestStarted = true; }, temporarySteeringContext, toolObservationWaitMs, resume, inheritedExecutionId, appInput, nativeAudioInput,
            onBestWorkEffect !== undefined, companionResuspensionSha256);
        }, signal);
        if ("hostPaused" in result || "unlearningHeld" in result) continue;
        // Subsequent boundaries belong to this now-live invocation, not the
        // original detached checkpoint admitted by the companion.
        companionResuspensionSha256 = undefined;
        if (!("suspended" in result)) {
          const output = this.pendingChatOutputs.get(id);
          if (output?.owner !== ownership || !output.lifecycleCompleted) {
            if (inheritedExecutionId) await this.instanceLifecycle.status(id);
            this.instanceLifecycle.completed(id);
          }
          return result;
        }
        resume = result.resume;
        ownership.chatDispatched = false;
        const composerPause = ownership.acknowledgeComposerPause;
        selectedEffectActionId = result.bestWorkEffectActionId;
        connectedMiniAgent = result.connectedMiniAgent;
        if (selectedEffectActionId && !composerPause && this.instanceLifecycle.isLoaded(id)) {
          if (inheritedExecutionId) await refreshInheritedFrontier(true);
          else this.instanceLifecycle.noteBestWorkActionFrontier(id, resume);
          continue;
        }
        if (inheritedExecutionId) await refreshInheritedFrontier(false, Boolean(composerPause));
        else {
          const visual = result.connectedMiniNeuralVisual;
          visual?.worker.requireNeuralChatWorker?.();
          this.instanceLifecycle.noteFrontier(id, resume, Boolean(composerPause || visual), Boolean(visual));
          visual?.flight.project(resume, visual.rootSha256);
        }
        composerPause?.();
        this.suspendedTurnWaiters.get(turnKey)?.();
        // No brain writer or neural reservation is held during this wait.
        // Load wakes this same turn; Stop alone may abort the original signal.
      }
    } catch (error) {
      const reconcileInputOnly = async () => {
        if (!neuralRequestStarted || inheritedExecutionId || ownership.detached) return;
        try {
          const expectedInput = { turnId, input: message, ...(appInput ? { inputProvenance: appInput.provenance } : {}),
            ...(nativeAudioInput ? { nativeAudioInput } : {}) };
          const accepted = await this.reconcileReceivedChatInput(id, expectedInput);
          if (accepted) {
            const event = receivedChatInputStreamEvent(accepted.inputReceipt, { ...expectedInput, miniRegionIds: accepted.miniRegionIds }, 0);
            event.humanMessage = accepted.humanMessage;
            event.inputReceipt = accepted.inputReceipt;
            onStream?.(event);
          }
        } catch (reconciliationError) {
          console.warn("Received input reconciliation awaits authoritative state:", reconciliationError);
        }
      };
      const output = this.pendingChatOutputs.get(id);
      if (output?.owner === ownership) {
        if (this.hasRetainedChatOutput(output)) {
          if (!output.core) {
            try { await withBrainWrite(this.repository, id, () => this.cleanupFailedChatOutputCopy(output)); }
            catch (cleanupError) { throw this.holdChatOutput(output, cleanupError); }
          }
          // No Stop/tombstone/reconciliation/new turn may replace this exact
          // already-generated finisher/result merely because its caller left.
          throw this.holdChatOutput(output, error);
        }
        await output.expectation.retryCleanup(); this.forgetWorkingChatOutput(output);
        if ((appInput || nativeAudioInput) && output.projection.miniSource) await reconcileInputOnly();
        // A managed output without an issued retained source has unknown
        // delivery fate. Legacy receipt reconstruction cannot recover all
        // original proposal arguments, so it is not a full-result substitute.
        throw error;
      }
      if (ownership.detached) throw ownership.detached; // No Stop, tombstone, replay, or old-state reconciliation.
      if (signal?.aborted && resume && !ownership.chatDispatched) {
        try {
          const stopped = objectRecord(await this.engine.request(inheritedExecutionId ? "stop_inherited_chat" : "stop_suspended_chat", {
            brainId: id, storagePath: this.repository.brainDirectory(id), ...(inheritedExecutionId ? { executionId: inheritedExecutionId } : { checkpointId: resume.checkpointId }), turnId
          }, ENGINE_REQUEST_NO_DEADLINE));
          if (stopped?.stopped !== true || stopped.brainId !== id || stopped.turnId !== turnId ||
              (inheritedExecutionId ? stopped.executionId !== inheritedExecutionId : stopped.checkpointId !== resume.checkpointId)) {
            throw new Error("Stop did not acknowledge this exact suspended turn.");
          }
          // This actual native ACK ends decoder ownership, not the tools by
          // itself. Each registered batch must prove its own sealed receipt.
          for (const scope of ownership.checkpointAgentOutputs ?? [])
            this.stoppedAgentCheckpointOutputs.set(scope, ownership);
          if (inheritedExecutionId) await this.instanceLifecycle.status(id);
          this.instanceLifecycle.completed(id);
          onStream?.({ type: "runtime-activity", state: "cancelled", cancellation: { phase: "running", unrelatedActivityContinues: false, workerTerminationAcknowledged: false } });
        } catch (stopError) {
          onStream?.({ type: "runtime-activity", state: "failed", cancellation: { phase: "running", unrelatedActivityContinues: false, workerTerminationAcknowledged: false } });
          throw stopError; // A missing tombstone is never a successful Stop.
        }
        try { await this.retryStoppedAgentCheckpointOutputs(id); }
        catch (cleanupError) {
          // Stop has already succeeded. Keep the exact cleanup owners for a
          // subsequent admission rather than retrying or reopening the turn.
          console.warn("Stopped checkpoint agent output still owns cleanup:", cleanupError instanceof Error ? cleanupError.message : String(cleanupError));
        }
      }
      if (minimumInferenceCount !== undefined && neuralRequestStarted) {
        try {
          const reconciled = await this.reconcileCommittedChat(id, {
            turnId,
            input: message,
            inputSha256,
            minimumInferenceCount,
            ...(inheritedExecutionId ? { inheritedExecutionId } : {})
          });
          if (reconciled) { if (inheritedExecutionId) await this.instanceLifecycle.status(id); this.instanceLifecycle.completed(id); return reconciled; }
        } catch (reconciliationError) {
          console.warn(
            `Committed chat reconciliation failed for ${id}:`,
            reconciliationError instanceof Error
              ? reconciliationError.message
              : reconciliationError
          );
        }
      }
      await reconcileInputOnly();
      throw error;
    } finally {
      if (this.pendingChatOutputs.get(id)?.owner !== ownership) ownership.settleOutput();
    }
  }

  async steerChat(brainId: string, turnId: string, successorTurnId: string): Promise<void> {
    const ownership = this.liveChatTurns.get(chatTurnKey(brainId, turnId));
    if (!ownership || ownership.brainId !== brainId || ownership.outputEnded) return;
    ownership.steerSuccessor = successorTurnId;
    // A queued/pre-dispatch turn yields at the main admission boundary. Loading
    // may finish safely, but Steer never aborts it or starts a replacement PID.
    if (!ownership.chatDispatched) return;
    const result = await this.engine.steerChat(brainId, turnId, successorTurnId);
    if (!result.requested || !result.warm) throw new Error("The worker did not admit the exact warm steering direction.");
  }

  /** Phone controls can only replace a positively acknowledged open generation. */
  async steerMobileChat(brainId: string, turnId: string, successorTurnId: string): Promise<boolean> {
    const owner = this.liveChatTurns.get(chatTurnKey(brainId, turnId));
    if (!owner?.chatDispatched || owner.outputEnded || owner.steerSuccessor || owner.inputSignal?.aborted) return false;
    const receipt = await this.engine.steerChat(brainId, turnId, successorTurnId, true);
    if (receipt?.requested !== true || receipt.warm !== true || receipt.successorTurnId !== successorTurnId) return false;
    owner.steerSuccessor = successorTurnId;
    return true;
  }

  /** Direction input for an active private search, not a new user turn. */
  async steerBestWork(request: BestWorkSteeringRequest): Promise<boolean> {
    const { brainId, turnId } = request, owner = this.liveChatTurns.get(chatTurnKey(brainId, turnId));
    if (!owner || owner.brainId !== brainId || owner.outputEnded || !owner.chatDispatched || owner.steerSuccessor ||
        owner.inputSignal?.aborted) return false;
    return this.engine.steerBestWork(request);
  }

  /** Reader control only: a saved self-wait must not acquire another brain writer. */
  async requestChatSelfWait(brainId: string, turnId: string, waitId: string): Promise<{ requested: boolean; settling?: true }> {
    const owner = this.liveChatTurns.get(chatTurnKey(brainId, turnId));
    if (!owner || owner.brainId !== brainId || owner.outputEnded || !owner.chatDispatched || owner.steerSuccessor ||
        owner.inputSignal?.aborted) return { requested: false };
    return this.engine.requestChatSelfWait(brainId, turnId, waitId);
  }

  /** Let the same resident brain commit idle work before admitting a human. */
  private async settleIdleForHuman(brainId: string, turnId: string, inputSha256: string, signal?: AbortSignal,
    beforeSavedCursor?: () => void | Promise<void>): Promise<void> {
    if (this.pendingIdleDeliveries?.has(brainId)) {
      // Receive/confirm only the original committed output before permitting a
      // new human mutation. This path cannot start fresh idle cognition.
      await this.idleCycle(brainId, 0);
    }
    const flight = this.idleFlights.get(brainId);
    if (flight) {
      flight.handoff ??= (async () => {
        flight.control = checkedIdleSpeechSteer({ format: "omni-idle-speech-steer", version: 1, brainId,
          controlId: randomUUID().replace(/-/g, ""), successorTurnId: turnId, inputSha256,
          target: { kind: "active-request", requestId: flight.requestId } });
        try { await this.engine.steerIdleSpeech(flight.control); }
        catch (error) {
          if (!(error instanceof IdleSpeechOwnerUnavailableError)) throw error;
          // It may still be queued or have just settled. Ordinary cooperative
          // preemption is safe here; any saved speech is handled below instead
          // of treating a missing active request as a completed handoff.
          flight.controller.abort(new BackgroundRequestDeferredError("idle_cycle"));
          await this.engine.claimForeground?.(brainId);
        }
        await flight.settled;
        if (flight.error !== undefined) throw flight.error;
      })();
      await flight.handoff;
    }
    signal?.throwIfAborted();
    // Preserve the active idle pass's own commit/handoff first. Other
    // background writers must then yield before the saved-cursor read joins
    // their queue, or foreground admission could wait on its own preemption.
    await beforeSavedCursor?.();
    signal?.throwIfAborted();
    // A saved idle cursor is a separate exact source, even when no main idle
    // RPC remains attached. Resume only to its steering boundary, never start
    // cognition again or implicitly Load a brain.
    await withBrainWrite(this.repository, brainId, async () => {
      this.requireInstanceLoaded(brainId);
      const storagePath = this.repository.brainDirectory(brainId);
      const metadata = await committedEngineMetadata(storagePath);
      if (!metadata) return;
      if (metadata.brain_id !== brainId) throw new Error("Idle handoff metadata belongs to another brain.");
      const selected = [metadata.ultra_idle_speech, metadata.idle_speech].filter(value => value != null);
      if (!selected.length) {
        if (flight?.receipt) return; // already verified/projected under the original idle writer
        const sameDelivery = (row: unknown): boolean => {
          const record = objectRecord(row), handoff = objectRecord(record?.handoff);
          const control = objectRecord(handoff?.control ?? record?.control);
          return control?.brainId === brainId && control.successorTurnId === turnId && control.inputSha256 === inputSha256;
        };
        const saved = [metadata.completed_idle_speech, metadata.completed_idle_handoffs].some(rows => Array.isArray(rows) && rows.some(sameDelivery));
        if (saved) {
          const recovered = await this.engine.idleSpeechHandoffStatus({ brainId, successorTurnId: turnId, inputSha256 }, storagePath);
          if (!recovered.found) throw new Error("The selected idle handoff lost its committed original delivery receipt.");
          await this.verifyIdleHandoff(brainId, recovered.receipt, true);
        }
        return;
      }
      if (selected.length !== 1) throw new Error("Idle handoff has conflicting saved source frontiers.");
      const row = objectRecord(selected[0]), source = objectRecord(row?.source);
      if (!row || row.format !== "omni-native-idle-speech-checkpoint" || row.version !== 1 ||
          row.brainId !== brainId || row.status !== "suspended" || row.phase !== "idle-speech" ||
          row.promptFree !== true || row.promptTokenCount !== 0) throw new Error("Idle handoff has no exact saved source.");
      const control = checkedIdleSpeechSteer({ format: "omni-idle-speech-steer", version: 1, brainId,
        controlId: randomUUID().replace(/-/g, ""), successorTurnId: turnId, inputSha256,
        target: { kind: "paused-job", jobId: row.jobId, traceId: source?.traceId,
          checkpointId: row.checkpointId, bindingId: row.bindingId } });
      const receipt = await this.engine.handoffSavedIdleSpeech(control, storagePath, signal ?? new AbortController().signal,
        { requestId: `idle-handoff-${control.controlId}`, brainId, owner: "idle", label: "Finish idle speech for a human message",
          beforeDispatch: () => { this.requireInstanceLoaded(brainId); signal?.throwIfAborted(); } });
      await this.verifyIdleHandoff(brainId, checkedIdleHandoffReceipt(receipt, control), true);
    }, signal);
  }

  private async verifyIdleHandoff(brainId: string, receipt: IdleHandoffReceipt, projectPrefix = false): Promise<void> {
    const storagePath = this.repository.brainDirectory(brainId), metadata = await committedEngineMetadata(storagePath);
    if (!metadata || metadata.brain_id !== brainId || metadata.ultra_idle_speech != null || metadata.idle_speech != null ||
        await hashFile(join(storagePath, "engine", "brain.json")) !== receipt.parentMetadataSha256) {
      throw new Error("Idle handoff did not select its actual committed parent.");
    }
    if (receipt.format === "omni-idle-speech-handoff" && receipt.prefixMessageId !== null) {
      const prefix = committedLedgerPayload(storagePath, brainId, "message", receipt.prefixMessageId);
      if (!prefix || prefix.role !== "brain" || typeof prefix.content !== "string" ||
          Buffer.byteLength(prefix.content, "utf8") !== receipt.publishedUtf8Bytes || sha256(prefix.content) !== receipt.prefixSha256 ||
          (prefix.traceId ?? prefix.trace_id) !== receipt.traceId) {
        throw new Error("Idle handoff did not preserve its exact published speech prefix.");
      }
      if (projectPrefix) {
        const createdAt = prefix.created_at ?? prefix.createdAt, epoch = prefix.attention_epoch ?? prefix.attentionEpoch;
        if (prefix.id !== receipt.prefixMessageId || prefix.idle_job_id !== receipt.jobId || typeof createdAt !== "string" ||
            !Number.isFinite(Date.parse(createdAt)) || epoch !== undefined && (!Number.isSafeInteger(epoch) || Number(epoch) < 0)) {
          throw new Error("Idle handoff prefix has no exact original presentation identity.");
        }
        const brain = await this.repository.get(brainId);
        brain.messages.push({ id: receipt.prefixMessageId, role: "brain", content: prefix.content,
          createdAt, traceId: receipt.traceId, runtime: "adaptive-core", status: "complete", generationEnd: "steered",
          ...(epoch === undefined ? {} : { attentionEpoch: Number(epoch) }) });
        brain.journal = [...(brain.journal ?? []), { id: `idle-speech:${receipt.jobId}`, createdAt, kind: "reflection",
          summary: "Spoke from prompt-free idle cognition.", detail: `trace=${receipt.traceId}; hidden-behavioral-prompt=false` }];
        await this.repository.save(brain);
      }
    }
  }

  async observeChatActionResult(brainId: string, turnId: string, event: ActionEvent,
    output: unknown): Promise<ChatToolObservationReceipt | undefined> {
    if (isNativeUnlearningAction(event.action)) return undefined;
    const ownerKey = chatTurnKey(brainId, turnId);
    const owner = this.liveChatTurns.get(ownerKey);
    if (!owner || owner.brainId !== brainId || owner.outputEnded || owner.steerSuccessor) return undefined;
    if (event.action.toolId === "web.fetch" && event.action.action === "inspect-image" && event.execution?.state === "complete") {
      if (!this.webImageObservationValidator) throw new Error("Selected image native perception is unavailable.");
      const selected = await this.webImageObservationValidator(brainId, turnId, output);
      if (event.action.arguments?.referenceId !== selected.reference.id) throw new Error("Selected image differs from the actual native action operands.");
    }
    const pending = this.pendingChatOutputs?.get(brainId);
    if (pending?.owner === owner && pending.projection.miniSource && event.action.toolId === "task.attachments" &&
        event.action.action === "inspect" && event.execution?.state === "complete") {
      const service = this.taskAttachmentService;
      if (!service?.execute) throw new Error("Native Mini task-media delivery needs its original Main attachment resolver.");
      await reaffirmTaskMediaSelection({ execute: service.execute.bind(service) }, brainId, turnId, event.action.arguments,
        { actionEventId: event.id }, output, owner.inputSignal ?? new AbortController().signal);
    }
    if (this.liveChatTurns.get(ownerKey) !== owner || owner.outputEnded || owner.steerSuccessor) return undefined;
    const observation = createChatToolObservation(brainId, turnId, event, output,
      (bytes) => hasTextMemoryHeadroom(bytes) && freemem() - memoryReserveBytes() >= bytes);
    if (!observation) return undefined;
    if (!owner.chatDispatched) {
      const key = chatTurnKey(brainId, turnId), pending = this.suspendedObservations.get(key) ?? new Map<string, ChatToolObservation>();
      pending.set(observation.observationId, observation); this.suspendedObservations.set(key, pending);
      return { brainId, turnId, observationId: observation.observationId, accepted: false, reason: "supported-turn-suspended" };
    }
    const receipt = await this.engine.observeChatAction(observation);
    if (!receipt.accepted && receipt.reason === "supported-turn-suspending") {
      // The native cursor froze after this effect completed. Retain its
      // exact evidence for the same saved turn; never rerun the effect.
      const key = chatTurnKey(brainId, turnId), pending = this.suspendedObservations.get(key) ?? new Map<string, ChatToolObservation>();
      pending.set(observation.observationId, observation); this.suspendedObservations.set(key, pending);
    }
    return receipt;
  }

  async settleChatActionWithoutResult(brainId: string, turnId: string, actionId: string): Promise<boolean> {
    const key = chatTurnKey(brainId, turnId), owner = this.liveChatTurns.get(key);
    if (!owner || owner.brainId !== brainId || owner.outputEnded || owner.steerSuccessor || !/^[a-f0-9]{32}$/.test(actionId)) return false;
    if (owner.chatDispatched && await this.engine.settleChatActionWithoutResult(brainId, turnId, actionId)) return true;
    if (this.liveChatTurns.get(key) !== owner || owner.outputEnded || owner.steerSuccessor) return false;
    const pending = this.suspendedActionSettlements.get(key) ?? new Set<string>();
    pending.add(actionId); this.suspendedActionSettlements.set(key, pending);
    return true;
  }

  async authorizeInlineImagination(invocation: import("../shared/types").ToolInvocation,
    executionId: string, requestId: string, intentPath: string): Promise<void> {
    const args = invocation.arguments;
    if (invocation.toolId !== "modality.imagine" || typeof args.neuralActionId !== "string" || typeof args.chatTurnId !== "string") return;
    const argumentsJson = JSON.stringify(args);
    await this.engine.authorizeInlineImagination({ brainId: invocation.brainId, streamId: args.chatTurnId,
      neuralActionId: args.neuralActionId, executionId, requestId, intentPath, argumentsJson,
      argumentSha256: sha256(argumentsJson) });
  }

  private chatSteerAdmissionBoundary(brainId: string, turnId: string): void {
    const ownership = this.liveChatTurns.get(chatTurnKey(brainId, turnId));
    if (!ownership?.steerSuccessor) return;
    throw new EngineRequestError("Chat yielded before decoding to a warm steering direction.", -32801, {
      brainId, turnId, inputSha256: ownership.inputSha256,
      steered: true, zeroTokenYield: true, safeBoundary: true, warm: true
    });
  }

  async cancelInlineImagination(brainId: string, turnId: string, actionId: string): Promise<{
    requested: boolean; acknowledged: boolean;
  }> {
    const key = `${brainId}:${turnId}:${actionId}`;
    this.inlineCancellationOwners.set(key, { brainId, turnId, actionId, pid: this.engine.pidForBrain(brainId) });
    try {
      const result = await this.engine.cancelInlineGeneration(brainId, turnId, actionId);
      if (!result.requested) this.inlineCancellationOwners.delete(key);
      return result;
    } catch (error) {
      if (error instanceof EngineRequestError && [-32600, -32602].includes(error.code ?? 0)) {
        this.inlineCancellationOwners.delete(key);
      }
      throw error;
    }
  }

  onCodecRuntimeSetup(listener: (event: { brainId: string; turnId: string; actionId: string; message: string }) => void): () => void {
    const handle = (event: EngineEvent): void => {
      if (event.type === "video-runtime-setup" && event.brainId && event.streamId && event.actionId && event.message) {
        listener({ brainId: event.brainId, turnId: event.streamId, actionId: event.actionId, message: event.message });
      }
    };
    this.engine.on("event", handle);
    return () => { this.engine.off("event", handle); };
  }

  onInlineImaginationCancelled(listener: (event: {
    brainId: string; turnId: string; actionId: string;
  }) => void): () => void {
    this.inlineCancellationListeners.add(listener);
    const remove = (): void => { this.inlineCancellationListeners.delete(listener); };
    if (this.inlineCancellationHooksInstalled || typeof this.engine.on !== "function") return remove;
    this.inlineCancellationHooksInstalled = true;
    const handle = (event: EngineEvent): void => {
      const data = objectRecord(event.data);
      if (event.type !== "inline-imagination-cancelled" ||
          typeof event.brainId !== "string" || typeof event.streamId !== "string" ||
          typeof event.actionId !== "string" ||
          data?.acknowledged !== true || data.cleanupCompleted !== true) return;
      this.inlineCancellationOwners.delete(`${event.brainId}:${event.streamId}:${event.actionId}`);
      for (const subscriber of this.inlineCancellationListeners) {
        subscriber({ brainId: event.brainId, turnId: event.streamId, actionId: event.actionId });
      }
    };
    const closed = ({ pid }: { pid?: number }): void => {
      for (const [key, owner] of this.inlineCancellationOwners) {
        if (!pid || owner.pid !== pid) continue;
        void cleanupCancelledInlineStage(this.repository.brainDirectory(owner.brainId), owner.actionId)
          .then((cleaned) => {
            if (!cleaned || this.inlineCancellationOwners.get(key) !== owner) return;
            this.inlineCancellationOwners.delete(key);
            for (const subscriber of this.inlineCancellationListeners) subscriber(owner);
          }).catch(() => undefined); // Cleanup failure is never a false acknowledgement.
      }
    };
    this.engine.on("event", handle);
    this.engine.on("worker-closed", closed);
    return remove;
  }

  private async reconcileCommittedChat(
    brainId: string,
    request: ChatReconciliationRequest
  ): Promise<ChatResult | undefined> {
    const brainDirectory = this.repository.brainDirectory(brainId);
    const metadata = await committedEngineMetadata(brainDirectory);
    if (metadata?.format === "omni-mini-connected-engine") {
      if (request.inheritedExecutionId) return undefined;
      const taskAttachments = await this.taskAttachmentHandles(brainId, request.turnId);
      return withBrainWrite(this.repository, brainId, async () => {
        const brain = await this.repository.get(brainId), mini = this.repository.connectedMiniChatSource(brain);
        if (!mini) throw new Error("The Connected Mini reply has no owned saved document.");
        const raw = await this.engine.request<unknown>("chat_receipt", { brainId, storagePath: brainDirectory,
          turnId: request.turnId, inputSha256: request.inputSha256, minimumInferenceCount: request.minimumInferenceCount }, 30_000);
        return withConnectedMiniCommittedChatReceipt(brainDirectory, mini, request, raw, async proof => {
          const receipt = validateCommittedChatReceipt(proof.receipt, { ...request, brainId }, proof);
          if (!receipt) throw new Error("The verified Connected Mini receipt lost its commit.");
          const result = mergeCommittedChatPresentation(brain, this.taskAttachmentMessage(receipt.humanMessage, taskAttachments),
            receipt.brainMessage, receipt.trace);
          if (receipt.brainMessage.generationEnd) result.generationEnd = receipt.brainMessage.generationEnd;
          result.publicTextBinding = normalizePublicReplyTextBinding(receipt.trace.public_reply_text_binding);
          result.brain.counters.inferenceCount = Math.max(result.brain.counters.inferenceCount, receipt.inferenceCount);
          result.brain = await this.repository.appendConnectedMiniRecoveredChat(brain, proof, result);
          return result;
        }, { admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) });
      });
    }
    const completedInherited = request.inheritedExecutionId ? completedInheritedTurn(metadata, brainId, request.inheritedExecutionId) : undefined;
    if (request.inheritedExecutionId && !completedInherited) return undefined;
    if (completedInherited && (completedInherited.turnId !== request.turnId || completedInherited.inputSha256 !== request.inputSha256 ||
        completedInherited.inferenceCount !== request.minimumInferenceCount + 1)) throw new Error("Inherited reconciliation has another committed root turn.");
    const inheritedInputAlias = request.inheritedExecutionId
      ? await this.inheritedInputAlias(brainId, request.inheritedExecutionId, request.turnId, request.input) : undefined;
    const persisted = metadata
      ? persistedChatReceipt(
          brainDirectory,
          brainId,
          metadata,
          request
        )
      : undefined;
    // Current checkpoints make absence authoritative too. Do not cold-start a
    // replacement neural worker merely to rediscover that an interrupted turn
    // never committed. Legacy checkpoints without the receipt field retain
    // the old load-free worker query for one-way migration.
    if (!persisted && (request.inheritedExecutionId || Array.isArray(metadata?.completed_chat_turns))) {
      return undefined;
    }
    const raw = persisted ?? await this.engine.request<WorkerChatReceiptResult>(
      "chat_receipt",
      {
        brainId,
        storagePath: brainDirectory,
        turnId: request.turnId,
        inputSha256: request.inputSha256,
        minimumInferenceCount: request.minimumInferenceCount
      },
      30_000
    );
    const receipt = validateCommittedChatReceipt(raw, {
      brainId,
      turnId: request.turnId,
      input: request.input,
      inputSha256: request.inputSha256,
      minimumInferenceCount: request.minimumInferenceCount,
      ...(inheritedInputAlias ? { inheritedInputAlias } : {})
    });
    if (!receipt) return undefined;
    const taskAttachments = await this.taskAttachmentHandles(brainId, request.turnId);
    return withBrainWrite(this.repository, brainId, async () => {
      const brain = await this.repository.get(brainId);
      const humanMessage = this.taskAttachmentMessage(receipt.humanMessage, taskAttachments);
      const result = mergeCommittedChatPresentation(
        brain,
        humanMessage,
        receipt.brainMessage,
        receipt.trace
      );
      if (receipt.brainMessage.generationEnd) result.generationEnd = receipt.brainMessage.generationEnd;
      result.publicTextBinding = normalizePublicReplyTextBinding(receipt.trace.public_reply_text_binding);
      result.brain.counters.inferenceCount = Math.max(
        result.brain.counters.inferenceCount,
        receipt.inferenceCount
      );
      result.brain.counters.plasticityEvents = Math.max(
        result.brain.counters.plasticityEvents,
        receipt.plasticityEvents ?? result.brain.counters.plasticityEvents
      );
      result.brain.counters.consolidationCycles = Math.max(
        result.brain.counters.consolidationCycles,
        receipt.consolidationCycles ?? result.brain.counters.consolidationCycles
      );
      result.brain = await this.repository.save(result.brain);
      const slowLearningJob = receipt.trace.slow_learning_job;
      if (slowLearningJob?.jobId) {
        this.schedulePendingChatLearning(
          brainId,
          Number(slowLearningJob.priority ?? 0),
          slowLearningJob.jobId
        );
      }
      return result;
    });
  }

  private async reconcileReceivedChatInput(brainId: string, expected?: ChatInputReceiptExpectation): Promise<{
    inputReceipt: import("../shared/types").ChatInputAcceptedReceipt; humanMessage: ChatMessage; miniRegionIds?: readonly string[];
  } | undefined> {
    const directory = this.repository.brainDirectory(brainId), metadata = await committedEngineMetadata(directory);
    if (!metadata || metadata.brain_id !== brainId) return undefined;
    if (metadata.format === "omni-mini-connected-engine" && (!expected || expected.inputProvenance || expected.nativeAudioInput)) {
      await this.repository.assertUnlearningSnapshotAllowed(brainId);
      const source = this.repository.connectedMiniChatSource(await this.repository.get(brainId, false));
      if (!source) throw new Error("Connected Mini input recovery needs its actual saved descriptor.");
      const accepted = await readSelectedMiniAttributedInput(directory, source, expected,
        { admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) });
      if (!accepted) return undefined;
      const humanMessage = this.taskAttachmentMessage(accepted.humanMessage, await this.taskAttachmentHandles(brainId, accepted.inputReceipt.turnId));
      await this.repository.appendReceivedChatInput(brainId, humanMessage);
      return { ...accepted, humanMessage, inputReceipt: humanMessage.inputReceipt ?? accepted.inputReceipt };
    }
    const receipts = Array.isArray(metadata.accepted_chat_inputs) ? metadata.accepted_chat_inputs.map(objectRecord).filter(Boolean) : [];
    if (expected && !receipts.some(receipt => receipt?.turnId === expected.turnId)) {
      const durable = committedLedgerPayload(directory, brainId, "trace", sha256(`${brainId}\0${expected.turnId}\0accepted-input-v1`));
      const prior = objectRecord(durable?.inputAccepted);
      if (prior) receipts.push(prior);
    }
    let accepted: ReturnType<typeof receivedChatInputFromLedger> | undefined;
    for (const receipt of receipts) {
      if (!receipt || expected && receipt.turnId !== expected.turnId) continue;
      const human = committedLedgerPayload(directory, brainId, "message", receiptIdentifier(receipt.humanMessageId, "received human"));
      const current = receivedChatInputFromLedger(receipt, human, expected);
      const taskAttachments = await this.taskAttachmentHandles(brainId, current.inputReceipt.turnId);
      current.humanMessage = this.taskAttachmentMessage(current.humanMessage, taskAttachments);
      current.inputReceipt = current.humanMessage.inputReceipt ?? current.inputReceipt;
      await this.repository.appendReceivedChatInput(brainId, current.humanMessage);
      accepted = current;
    }
    return accepted;
  }

  private async chatUnlocked(
    id: string,
    input: string,
    signal?: AbortSignal,
    onStream?: (event: NeuralChatStreamEvent) => void,
    turnId: string = randomUUID(),
    responseTokenBudget?: number,
    onNeuralRequestStarted?: () => void,
    temporarySteeringContext?: TemporarySteeringContext,
    toolObservationWaitMs?: number,
    resume?: InstanceResumeFrontier,
    inheritedExecutionId?: string,
    appInput?: NativeAppChatInput,
    nativeAudioInput?: NativeAudioInput,
    bestWorkDeferredHandoff = false,
    companionResuspensionSha256?: string,
  ): Promise<ChatResult | PausedChatWorkerResult> {
    signal?.throwIfAborted();
    this.chatSteerAdmissionBoundary(id, turnId);
    if (
      responseTokenBudget !== undefined &&
      (!Number.isSafeInteger(responseTokenBudget) || responseTokenBudget < 1)
    ) {
      throw new Error("Response token budget must be a positive safe integer.");
    }
    if (toolObservationWaitMs !== undefined && (!Number.isSafeInteger(toolObservationWaitMs) ||
        toolObservationWaitMs < 1_000 || toolObservationWaitMs > 3_600_000)) {
      throw new Error("Tool observation wait is outside the trusted runtime preference range.");
    }
    const brain = await this.repository.get(id);
    if (brain.readiness.state !== "ready") {
      throw new Error(
        "This mind is still completing its initial learning and cannot chat yet."
      );
    }
    const turnKey = chatTurnKey(id, turnId), contextOwner = this.liveChatTurns.get(turnKey);
    const workingCapture = !resume && !inheritedExecutionId && !appInput && !nativeAudioInput && contextOwner
      ? [...this.connectedMiniWorkingCaptureOwners].find(owner => {
        if (owner.brainId !== id) return false;
        try { owner.requireCurrent(); return true; } catch { return false; }
      }) : undefined;
    const neuralCapture = !resume && !inheritedExecutionId && !appInput && !nativeAudioInput && !temporarySteeringContext && contextOwner
      ? [...this.connectedMiniNeuralCaptureOwners].find(owner => {
        if (owner.brainId !== id) return false;
        try { owner.requireCurrent(); owner.requireNeuralChatWorker?.(); return true; } catch { return false; }
      }) : undefined;
    const chatCapture = workingCapture ?? neuralCapture;
    const checkpointOutputs = resume ? contextOwner?.checkpointAgentOutputs : undefined;
    let resumedWorkingCapture: { owner: ConnectedMiniLiveVisualOwner; resume: ConnectedMiniLiveResumeCapture } | undefined;
    let resumedNeuralCapture: { owner: ConnectedMiniLiveVisualOwner; previousSelection: MiniConnectedCapturePrevious } | undefined;
    let requireConnectedMiniResumeOwner: (() => void) | undefined;
    let miniProjectionRam: { plan: WorkingMemoryResourcePlan; selection: SharedRamSelection } | undefined;
    const miniFormat = brain.config.nativeArchitecture?.formatVersion;
    const soloProjection = miniFormat === 8 && !this.usesMiniPrimaryKv(brain.config);
    const cudaPlatform = process.platform === "linux" || process.platform === "win32";
    const soloCuda = soloProjection && cudaPlatform;
    const prefersOptionalProjection = brain.config.deviceResources?.allocations.some(row => row.enabled &&
      (isMiniOptionalProjectionDevice(row.deviceId) || isMiniVulkanProjectionDevice(row.deviceId)));
    const miniProjectionDomain = prefersOptionalProjection && (miniFormat === 9 || soloProjection) ? "Accelerator"
      : process.platform === "darwin" && ["arm64", "x64"].includes(process.arch) && (miniFormat === 9 || soloProjection) ? "Metal"
      : cudaPlatform && (miniFormat === 9 || soloCuda) ? "CUDA" : undefined;
    const retainedCapture = resume && !inheritedExecutionId && brain.config.nativeArchitecture?.formatVersion === 8
      ? [...this.retainedMiniObservationOwners].find(owner => {
        if (owner.brainId !== id || owner.turnId !== turnId || owner.checkpointId !== resume.checkpointId) return false;
        try { owner.requireRegistration(); return true; } catch { return false; }
      }) : undefined;
    const noProjectionResumeEffects = () => !contextOwner?.selectedActionFrontiers?.size && !contextOwner?.checkpointAgentOutputs?.size &&
      !this.suspendedObservations.get(turnKey)?.size && !this.suspendedActionSettlements.get(turnKey)?.size &&
      ![...this.retainedMiniObservationOwners].some(owner => owner.brainId === id && owner.turnId === turnId && owner.checkpointId === resume?.checkpointId);
    const noConnectedResumeCapture = () => (!contextOwner || !this.connectedMiniWorkingCaptureTurns.has(contextOwner) &&
      !this.connectedMiniNeuralCaptureTurns.has(contextOwner)) &&
      ![...this.connectedMiniWorkingCaptureOwners, ...this.connectedMiniNeuralCaptureOwners].some(owner => owner.brainId === id);
    const plainProjectionResume = resume?.phase === "native-text-token-boundary" && resume.exactSupportedResume === true &&
      resume.turnId === turnId && contextOwner && resume.inputSha256 === contextOwner.inputSha256 &&
      miniProjectionDomain && brain.config.architectureChoice === "mini" && this.engine.independentBrainWorkers &&
      this.chatOutputSourceMemoryReading && !this.miniPrimaryKvRuntimes.has(id) && !retainedCapture && !isSideChatForkId(id) &&
      !inheritedExecutionId && !appInput && !nativeAudioInput && !temporarySteeringContext && noProjectionResumeEffects() &&
      this.instanceLifecycle.ownsLoadedResume(id, resume);
    const soloResumePid = soloProjection && plainProjectionResume ? this.engine.pidForBrain(id) : undefined;
    const soloResumeEpoch = soloResumePid === undefined ? undefined : this.runtimeWorkerEpochs.get(`${id}:${soloResumePid}`);
    const soloResumeSelection = soloResumeEpoch === undefined ? undefined : this.sharedResources?.currentMiniChatRamSelection(id, soloResumeEpoch);
    let projectionResume: import("./engineSupervisor").EngineRequestContext["miniProjectionResume"];
    if (resume && soloResumeSelection && soloResumePid !== undefined && contextOwner) {
      const ownsResume = () => this.liveChatTurns.get(turnKey) === contextOwner && !contextOwner.detached && !contextOwner.outputEnded &&
        !contextOwner.steerSuccessor && noProjectionResumeEffects() && !this.miniPrimaryKvRuntimes.has(id) &&
        this.instanceLifecycle.ownsLoadedResume(id, resume) && this.engine.pidForBrain(id) === soloResumePid &&
        this.runtimeWorkerEpochs.get(`${id}:${soloResumePid}`) === soloResumeSelection.epoch &&
        this.sharedResources?.currentMiniChatRamSelection(id, soloResumeSelection.epoch) === soloResumeSelection;
      try {
        const selected = await this.engine.instanceStatus(id, this.repository.brainDirectory(id));
        signal?.throwIfAborted();
        if (selected.soloMiniProjectionResume === true && !selected.connectedMini && sameOrdinaryMiniResume(selected, resume, input) && ownsResume()) {
          projectionResume = Object.freeze({ formatVersion: 8, checkpointId: resume.checkpointId, inputSha256: resume.inputSha256, workerPid: soloResumePid,
            requireCurrent: () => {
              signal?.throwIfAborted();
              if (!ownsResume()) throw new Error("Standalone Mini projection lost its exact paused turn, loaded Worker or original RAM grant.");
            } });
        }
      } catch { signal?.throwIfAborted(); /* Optional projection cannot replace ordinary CPU Resume. */ }
    }
    if (resume && !inheritedExecutionId && brain.config.nativeArchitecture?.formatVersion === 9) {
      const pid = this.engine.pidForBrain(id), epoch = this.sharedResources?.activeRuntimeEpoch(id);
      const requireOwner = () => {
        if (pid === undefined || epoch === undefined || this.engine.pidForBrain(id) !== pid ||
            this.sharedResources?.activeRuntimeEpoch(id) !== epoch || this.runtimeWorkerEpochs.get(`${id}:${pid}`) !== epoch)
          throw new Error("Connected Mini Resume lost the exact loaded Worker and RAM grant.");
      };
      requireOwner();
      const retained = await this.inspectNativeInstance(id);
      if (!retained.learnedRuntimeResident || retained.resume?.checkpointId !== resume.checkpointId || retained.resume.turnId !== turnId ||
          retained.resume.inputSha256 !== resume.inputSha256)
        throw new Error("Connected Mini Resume lost its exact paused turn before dispatch.");
      const plan = await this.preflightStart(id, { selectActiveRuntime: false, connectedMiniLoad: retained });
      requireOwner(); requireConnectedMiniResumeOwner = requireOwner;
      if (plainProjectionResume && contextOwner && pid !== undefined && epoch !== undefined && plan &&
          retained.connectedMiniProjectionResume === true && retained.explicitResumeRequired !== true && noConnectedResumeCapture() &&
          sameOrdinaryMiniResume(retained, resume, input)) {
        const rootSha256 = retained.connectedMini?.selectedRootSha256, review = this.connectedMiniReviews.get(plan);
        const selection = this.sharedResources?.currentMiniChatRamSelection(id, epoch);
        const selected = review?.resume;
        const source = this.repository.connectedMiniChatSource(brain);
        if (rootSha256 && review?.eligible && review.selectedRootSha256 === rootSha256 && source?.descriptor.sha256 === review.architectureSha256 &&
            selected?.checkpointId === resume.checkpointId && selection &&
            selection.selectedBytes >= this.resourcePlanner!.runtimeRamAdmissionForPlan(plan, brain.config.storagePoolBytes).minimumBytes &&
            this.instanceLifecycle.ownsExplicitWarmMiniResume(id, resume.checkpointId, rootSha256)) {
          try {
            const storage = realpathSync(this.repository.brainDirectory(id)), enginePath = join(storage, "engine");
            const changed = "Connected Mini projection Resume lost its exact paused Root or manifest.";
            const requireRoot = miniSpawnPinnedFile(join(enginePath, "brain.json"), changed);
            const requireManifest = miniSpawnPinnedFile(join(enginePath, ".execution", resume.checkpointId, `m-${selected.manifestSha256}.json`), changed);
            const sealed = await readSavedMiniConnectedExecutionManifest(storage, source.descriptor, rootSha256,
              { signal, admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) });
            const requireCurrent = () => {
              signal?.throwIfAborted(); requireOwner();
              if (this.liveChatTurns.get(turnKey) !== contextOwner || contextOwner.detached || contextOwner.outputEnded || contextOwner.steerSuccessor ||
                  !noProjectionResumeEffects() || !noConnectedResumeCapture() || !this.instanceLifecycle.ownsLoadedResume(id, resume) ||
                  !this.instanceLifecycle.ownsExplicitWarmMiniResume(id, resume.checkpointId, rootSha256) ||
                  this.sharedResources?.currentMiniChatRamSelection(id, epoch) !== selection)
                throw new Error("Connected Mini projection Resume lost its original warm turn and RAM grant.");
              requireRoot(); requireManifest();
            };
            if (sealed.checkpointId === resume.checkpointId && sealed.turnId === turnId && sealed.manifestSha256 === selected.manifestSha256 &&
                isDeepStrictEqual(sealed.manifest.frontier, resume) && selectedMiniCaptureResumeIsEffectFree(sealed.manifest)) {
              requireCurrent();
              projectionResume = Object.freeze({ formatVersion: 9, checkpointId: resume.checkpointId, inputSha256: resume.inputSha256,
                workerPid: pid, rootSha256, manifestSha256: selected.manifestSha256, requireCurrent });
              miniProjectionRam = { plan, selection };
            }
          } catch { signal?.throwIfAborted(); /* Optional device eligibility leaves baseline Resume intact. */ }
        }
      }
      if (contextOwner && !appInput && !nativeAudioInput && retained.resume.phase === "native-text-token-boundary" &&
          retained.resume.exactSupportedResume === true && !checkpointOutputs?.size &&
          !this.suspendedObservations.get(turnKey)?.size && !this.suspendedActionSettlements.get(turnKey)?.size) {
        const working = [...this.connectedMiniWorkingCaptureOwners].find(owner => {
          if (owner.brainId !== id) return false;
          try { owner.requireRuntime(turnId); return true; } catch { return false; }
        });
        const previousRoot = retained.connectedMini?.selectedRootSha256;
        const neural = !working && !temporarySteeringContext && previousRoot &&
            this.instanceLifecycle.ownsExplicitWarmMiniResume(id, resume.checkpointId, previousRoot)
          ? [...this.connectedMiniNeuralCaptureOwners].find(owner => {
            if (owner.brainId !== id) return false;
            try { owner.requireRuntime(turnId); owner.requireNeuralChatWorker?.(); return true; } catch { return false; }
          }) : undefined;
        const capture = working ?? neural;
        const source = capture && this.repository.connectedMiniChatSource(brain);
        if (capture && source && retained.connectedMini?.architectureSha256 === source.descriptor.sha256) {
          try {
            const sealed = await readSavedMiniConnectedExecutionManifest(this.repository.brainDirectory(id), source.descriptor,
              retained.connectedMini.selectedRootSha256, { signal, admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) });
            requireOwner(); capture.requireRuntime(turnId);
            if (sealed.checkpointId === resume.checkpointId && sealed.turnId === turnId && sealed.manifest.phase === "single-pass") {
              const previous = { checkpointId: sealed.checkpointId, manifestSha256: sealed.manifestSha256, rootSha256: sealed.rootSha256 };
              if (working) resumedWorkingCapture = { owner: working, resume: previous };
              else if (neural && selectedMiniCaptureResumeIsEffectFree(sealed.manifest) &&
                  isDeepStrictEqual(sealed.manifest.frontier, retained.resume) && Number.isSafeInteger(retained.resume.sampledTokens) &&
                  retained.resume.sampledTokens >= 0 && this.instanceLifecycle.ownsExplicitWarmMiniResume(id, sealed.checkpointId, sealed.rootSha256)) {
                neural.requireNeuralChatWorker?.();
                resumedNeuralCapture = { owner: neural, previousSelection: Object.freeze({ ...previous, sampledTokens: retained.resume.sampledTokens }) };
              }
            }
          } catch { signal?.throwIfAborted(); /* Refuse only optional capture; original Resume admission is unchanged. */ }
        }
      }
    } else if (checkpointOutputs?.size) {
      // The same parked reply already owns a selected RAM epoch and exact
      // agent results on it. Recheck fit, but do not replace that admission.
      for (const scope of checkpointOutputs) scope.require();
      await this.preflightStart(id, { selectActiveRuntime: false });
      for (const scope of checkpointOutputs) scope.require();
    } else if (retainedCapture) {
      await this.preflightStart(id, { selectActiveRuntime: false });
      retainedCapture.requireRegistration();
      // The cold Load selected its allocation before starting this new PID.
      // Refresh the existing owner inventory for the reply-source pin, without
      // selecting another RAM epoch or invalidating the registered capture.
      if (!this.chatOutputSourceMemoryReading || !(await this.chatOutputSourceMemoryReading(id)).residency.verified)
        throw new Error("Retained Mini Resume needs its current managed process ownership measurement.");
      retainedCapture.requireRegistration();
    } else if (chatCapture) {
      // Do not reissue the capture's CPU epoch to start a Chat. The
      // ordinary saved-graph review and real process-family fit still apply.
      const fit = await this.preflightStart(id, { selectActiveRuntime: false });
      const budget = this.sharedResources?.status().activeRuntimeBudgets.find(row => row.brainId === id)?.budgetBytes;
      if (!fit || !this.resourcePlanner || budget === undefined ||
          this.resourcePlanner.runtimeRamAdmissionForPlan(fit, brain.config.storagePoolBytes).minimumBytes > budget ||
          !this.chatOutputSourceMemoryReading || !(await this.chatOutputSourceMemoryReading(id)).residency.verified)
        throw new Error("Stop the live capture before reviewing a different Chat allocation.");
      chatCapture.requireCurrent(); neuralCapture?.requireNeuralChatWorker?.();
    } else if (projectionResume?.formatVersion === 8 && soloResumeSelection) {
      const plan = await this.preflightStart(id, { selectActiveRuntime: false });
      if (plan) miniProjectionRam = { plan, selection: soloResumeSelection };
    } else await this.preflightStart(id, { onMiniProjectionRamSelected: !resume && !inheritedExecutionId && !appInput && !nativeAudioInput &&
      miniProjectionDomain && contextOwner ? (plan, selection) => { miniProjectionRam = { plan, selection }; } : undefined });
    const primaryKv = this.miniPrimaryKvRuntimes.get(id);
    if (primaryKv) {
      // Unlike generic chat preflight, a disk-backed owner does not reissue
      // its RAM epoch. Measure the actual child started by the cold Load so
      // the unchanged allocation can prove its exact reply-source custody.
      await this.refreshMiniPrimaryKvWorkerOwnership(id, primaryKv.workerPid);
      if (this.miniPrimaryKvRuntimes.get(id) !== primaryKv ||
          this.sharedResources?.activeRuntimeEpoch(id) !== primaryKv.ramEpoch)
        throw new Error("Disk-backed Mini chat needs its current measured Worker under the original allocation.");
    }
    if (nativeAudioInput && !resume) {
      if (!this.nativeAudioAdmissionGuard) throw new Error("Native audio input admission is unavailable.");
      const directory = this.repository.brainDirectory(id);
      let alreadyAdmitted: boolean;
      if (brain.config.nativeArchitecture?.formatVersion === 9) {
        await this.repository.assertUnlearningSnapshotAllowed(id);
        const source = this.repository.connectedMiniChatSource(brain);
        if (!source) throw new Error("Native audio needs the original Connected Mini saved owner.");
        alreadyAdmitted = Boolean(await readSelectedMiniAttributedInput(directory, source, { turnId, input: "", nativeAudioInput },
          { signal, admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) }));
      } else {
        const metadata = await committedEngineMetadata(directory);
        const priorTrace = committedLedgerPayload(directory, id, "trace", sha256(`${id}\0${turnId}\0accepted-input-v1`));
        const candidates = [
          ...(Array.isArray(metadata?.accepted_chat_inputs) ? metadata.accepted_chat_inputs : []),
          ...(Array.isArray(metadata?.completed_chat_turns) ? metadata.completed_chat_turns : []), priorTrace?.inputAccepted
        ];
        alreadyAdmitted = metadata?.brain_id === id && candidates.some(value => {
          const receipt = objectRecord(value);
          return receipt?.turnId === turnId && receipt.inputSha256 === nativeAudioInput.inputSha256 &&
            (receipt.committed === true || receipt.format === "omni-completed-chat-turn") && receipt.nativeAudioInput !== undefined &&
            verifiedNativeAudioReceipt(receipt.nativeAudioInput).input.inputSha256 === nativeAudioInput.inputSha256;
        });
      }
      if (!alreadyAdmitted) await this.nativeAudioAdmissionGuard(id, nativeAudioInput);
    }
    if (!resume && temporarySteeringContext?.audioInputs?.length && temporarySteeringContext.attentionEpoch === await this.currentChatAttentionEpoch(id)) {
      if (!this.nativeAudioAdmissionGuard) throw new Error("Temporary audio handoff admission is unavailable.");
      for (const audio of temporarySteeringContext.audioInputs) await this.nativeAudioAdmissionGuard(id, audio);
    }
    const message = nativeAudioInput ? input === "" ? "" : (() => { throw new Error("Native audio cannot contain a transcript substitute."); })() : cleanMessage(input);
    const inputSha256 = expectedChatInputHash(message, nativeAudioInput);
    const taskAttachments = this.taskAttachmentService
      ? await this.taskAttachmentService.listForTurn(id, turnId)
      : [];
    const taskAttachmentHandles = await this.taskAttachmentHandles(id, turnId);
    const toolSchemas = this.neuralToolSchemas(brain, Boolean(nativeAudioInput)).filter((schema) =>
      schema.id !== "task.attachments" || taskAttachments.length > 0
    ).map(schema => schema.id === "task.attachments" ? scopeTaskAttachmentSchema(schema, taskAttachments) : schema);
    // A current explicit saved-copy review is narrower than global file
    // permission. Publish only this task's exact retained IDs, never an ambient
    // attachment/host-files grant or old parent's permission.
    if (taskAttachments.length && !toolSchemas.some(schema => schema.id === "task.attachments") &&
        await this.taskAttachmentService?.reviewedAccess?.(id, turnId, "list", {}, signal)) {
      const mediaIds = taskAttachments.filter(file => ["image", "audio", "video"].includes(file.kind)).map(file => file.attachmentId);
      toolSchemas.push({ id: "task.attachments", actions: ["list", "read", ...(mediaIds.length ? ["inspect"] : [])], grant: "auto",
        actionInputSchemas: {
          list: { type: "object", properties: {}, additionalProperties: false },
          read: { type: "object", properties: {
            attachmentId: { type: "string", enum: taskAttachments.map(file => file.attachmentId) },
            entryPath: { type: "string" },
            offset: { type: "integer", minimum: 0 }, maxBytes: { type: "integer", minimum: 1, maximum: 1024 * 1024 }
          }, required: ["attachmentId"], additionalProperties: false },
          ...(mediaIds.length ? { inspect: { type: "object", properties: {
            attachmentId: { type: "string", enum: mediaIds }
          }, required: ["attachmentId"], additionalProperties: false } } : {})
        } });
    }
    const brainDirectory = this.repository.brainDirectory(id);
    const originalMethod = inheritedExecutionId ? "resume_inherited_chat" : resume ? "resume_chat" : "chat";
    const primaryKvResume = primaryKv && !retainedCapture && originalMethod === "resume_chat" && resume?.exactSupportedResume &&
      resume.phase === "native-text-token-boundary" ? Object.freeze({
        checkpointId: resume.checkpointId, inputSha256: resume.inputSha256, workerPid: primaryKv.workerPid,
        requireRuntime: () => {
          this.sharedResources?.requireSynchronized();
          const grant = this.sharedResources?.status().activeRuntimeBudgets.find(row => row.brainId === id);
          if (this.miniPrimaryKvRuntimes.get(id) !== primaryKv || this.engine.pidForBrain(id) !== primaryKv.workerPid ||
              this.sharedResources?.activeRuntimeEpoch(id) !== primaryKv.ramEpoch || grant?.budgetBytes !== primaryKv.ramBudgetBytes ||
              !this.instanceLifecycle.canRun(id, turnId))
            throw new Error("Mini primary KV receipt lost its exact loaded Resume allocation.");
        },
      }) : undefined;
    const miniSource = brain.config.nativeArchitecture?.formatVersion === 9 ? this.repository.connectedMiniChatSource(brain) : undefined;
    if (miniSource && (!this.sharedResources || !this.chatOutputSourceMemoryReading || !contextOwner)) {
      throw new Error("Connected Mini chat needs the actual managed reply receiver.");
    }
    let pending: PendingChatOutput | undefined;
    if (this.sharedResources && this.chatOutputSourceMemoryReading && contextOwner) {
      if (this.pendingChatOutputs.has(id) || this.pendingChatOutputExpectations.has(id))
        throw new Error("Another original reply still owns this brain's output boundary.");
      const expectation = issueChatOutputReceiveExpectation({ owners: this.liveChatTurns,
        ownerKey: chatTurnKey(id, turnId), owner: contextOwner, originalMethod, brainDirectory,
        registry: this.sharedResources, memoryReading: () => this.chatOutputSourceMemoryReading!(id) });
      pending = { turnKey: chatTurnKey(id, turnId), owner: contextOwner, expectation,
        ...(retainedCapture ? { retainedMiniResumeOwner: retainedCapture } : {}),
        ...(primaryKvResume ? { primaryKvResume } : {}),
        projection: { input: message, taskAttachments: taskAttachmentHandles, appInput, nativeAudioInput, provenance: brain.provenance, miniSource },
        phase: "working", denialVersion: 0, recoveryVersion: 0, waiters: new Set(), stream: onStream };
      this.pendingChatOutputs.set(id, pending); this.pendingChatOutputExpectations.set(id, expectation);
    }
    const inputOwner: ChatInputReceiptExpectation = { turnId, input: message,
      ...(appInput ? { inputProvenance: appInput.provenance } : {}), ...(nativeAudioInput ? { nativeAudioInput } : {}),
      ...(miniSource ? { miniRegionIds: miniSource.descriptor.regions.map((_, index) => `mini-region-${index}`) } : {}) };
    if (resume && contextOwner) {
      // Each native resume has a distinct wire and one new opportunity. A
      // completed or failed offer from the preceding cut cannot be reused.
      this.connectedMiniNeuralCaptureTurns.get(contextOwner)?.flight?.abandon();
      this.connectedMiniNeuralCaptureTurns.delete(contextOwner);
      if (resumedNeuralCapture && !taskAttachmentHandles.length)
        this.connectedMiniNeuralCaptureTurns.set(contextOwner, { ...resumedNeuralCapture });
    }
    const streamedMiniAgents = new Map<string, ReturnType<typeof selectedMiniAgentOperands>>();
    const forwardEvent = (event: EngineEvent): void => {
      if (event.brainId !== id || event.streamId !== turnId) return;
      if (event.type === "chat-mini-neural-visual-ready") {
        const ready = contextOwner && this.connectedMiniNeuralCaptureTurns.get(contextOwner), coordinates = objectRecord(event.data);
        if (ready && this.liveChatTurns.get(chatTurnKey(id, turnId)) === contextOwner && coordinates?.sessionId === ready.owner.sessionId &&
            coordinates.profile === ready.owner.neuralChatProfile && isDeepStrictEqual(coordinates.previousSelection, ready.previousSelection) &&
            typeof coordinates.requestId === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(coordinates.requestId) &&
            ready.readyRequestId === undefined) {
          if (coordinates.profile === "visual") {
            if (coordinates.audio !== undefined) return;
          } else {
            try { ready.recorder = checkedMiniConnectedRecorderAdmission(coordinates.audio); } catch { return; }
          }
          ready.readyRequestId = coordinates.requestId;
        }
        return; // Private native readiness, not a renderer or permission event.
      }
      const normalized = normalizeChatEngineEvent(event, id, inputOwner);
      if (!normalized) return;
      if (workingCapture && contextOwner && normalized.type === "chat-input-accepted" &&
          this.liveChatTurns.get(chatTurnKey(id, turnId)) === contextOwner)
        this.connectedMiniWorkingCaptureTurns.set(contextOwner, { owner: workingCapture });
      if (neuralCapture && contextOwner && miniSource && !taskAttachmentHandles.length &&
          normalized.type === "chat-input-accepted" && this.liveChatTurns.get(chatTurnKey(id, turnId)) === contextOwner &&
          !this.connectedMiniNeuralCaptureTurns.has(contextOwner))
        this.connectedMiniNeuralCaptureTurns.set(contextOwner, { owner: neuralCapture });
      if (miniSource && normalized.type === "chat-action" && normalized.action.bestWorkDeferredResult === true) {
        const proposed = selectedMiniAgentOperands(normalized.action), actionId = normalized.actionId;
        if (!actionId || actionId !== proposed.action.actionId || streamedMiniAgents.has(actionId))
          throw new Error("Connected Mini did not issue one exact original streamed agent action.");
        streamedMiniAgents.set(actionId, proposed);
      }
      if (normalized.type === "chat-context" && !acceptOwnedContext(
        this.liveChatTurns.get(chatTurnKey(id, turnId)), contextOwner, normalized.context)) return;
      if (resumedWorkingCapture && contextOwner && normalized.type === "chat-context" &&
          this.liveChatTurns.get(chatTurnKey(id, turnId)) === contextOwner)
        this.connectedMiniWorkingCaptureTurns.set(contextOwner, resumedWorkingCapture);
      if (normalized.type === "chat-input-accepted" && taskAttachmentHandles.length) {
        normalized.humanMessage = this.taskAttachmentMessage(normalized.humanMessage, taskAttachmentHandles);
        normalized.inputReceipt = normalized.humanMessage.inputReceipt ?? normalized.inputReceipt;
      }
      if (normalized.type === "chat-phase") {
        const ownership = this.liveChatTurns.get(chatTurnKey(id, turnId));
        if (ownership) ownership.outputEnded = true;
      }
      if (normalized.type === "modality-preview" && this.mediaArtifacts) {
        const leased = this.mediaArtifacts.leasePreview(id, `action:${id}:${normalized.actionId ?? turnId}`, normalized.preview);
        if (!leased) return; normalized.preview = leased;
      }
      (pending ? pending.stream : onStream)?.(normalized);
    };
    if (pending) pending.forwardEvent = forwardEvent;
    const onRuntimeActivity = (transition: EngineActivityTransition): void => {
      if (["chat", "resume_chat", "resume_inherited_chat"].includes(transition.method) && transition.state === "running") {
        const ownership = this.liveChatTurns.get(chatTurnKey(id, turnId));
        if (ownership) ownership.chatDispatched = true;
      }
      const normalized = neuralChatRuntimeActivity(transition);
      if (normalized) (pending ? pending.stream : onStream)?.(normalized);
    };
    const activityContext = {
      requestId: turnId,
      owner: "chat" as const,
      label: "Chat response",
      brainId: id,
      turnId,
      onTransition: onRuntimeActivity
    };
    const exactProjectionResume = projectionResume && !taskAttachments.length && !taskAttachmentHandles.length && noProjectionResumeEffects() &&
      (projectionResume.formatVersion === 8 || noConnectedResumeCapture()) ? projectionResume : undefined;
    const miniProjection = (miniSource || soloProjection) && pending && (originalMethod === "chat" || exactProjectionResume)
      ? miniProjectionRam : undefined;
    const batch = this.connectedMiniAgentBestWork.getStore();
    const connectedMiniBestWork = miniSource && contextOwner && pending && !resume && !inheritedExecutionId && !appInput && !nativeAudioInput
      ? batch?.active && batch.brainId === id && batch.turnId === turnId
        ? { enabled: batch.enabled, explorationBranches: batch.explorationBranches }
        : { enabled: brain.config.bestWorkEnabled ?? false, explorationBranches: brain.config.bestWorkExplorationBranches ?? 16 }
      : undefined;
    const projectionReview = miniProjection && this.connectedMiniReviews.get(miniProjection.plan);
    const cohort = projectionReview?.cudaProjectionCohort;
    const eligibleCohortTurn = Boolean(cohort && miniProjectionDomain === "CUDA" && miniSource &&
      (originalMethod === "chat" || exactProjectionResume?.formatVersion === 9) &&
      contextOwner && !contextOwner.inheritedExecutionId && contextOwner.inputSha256 === inputSha256 && !isSideChatForkId(id) &&
      !appInput && !nativeAudioInput && !temporarySteeringContext && !taskAttachments.length && !taskAttachmentHandles.length &&
      noConnectedResumeCapture());
    const publishMiniProjection = miniProjection && miniProjectionDomain && (!cohort || eligibleCohortTurn) ? async (wire: MiniMetalChatWire) => {
      wire.requireCurrent();
      const planner = this.resourcePlanner, registry = this.sharedResources;
      const ownsSelection = () => registry?.activeRuntimeEpoch(id) === miniProjection.selection.epoch &&
        this.engine.pidForBrain(id) === wire.workerPid && (miniProjectionDomain === "Metal" ||
          this.runtimeWorkerEpochs.get(`${id}:${wire.workerPid}`) === miniProjection.selection.epoch) &&
        (!soloCuda || this.instanceLifecycle.isLoaded(id));
      if (!planner || !registry || miniProjection.selection.owner !== id || wire.brainId !== id ||
          wire.storageDirectory !== brainDirectory || !ownsSelection()) return undefined;
      try {
        const connected = exactProjectionResume?.formatVersion === 9 ? exactProjectionResume : undefined;
        const cap = miniProjection.selection.selectedBytes;
        if (cohort) {
          const loaded = this.connectedMiniCudaCohortWorkers.get(id);
          const ownsCohort = () => Boolean(loaded && loaded.workerPid === wire.workerPid &&
            this.connectedMiniCudaCohortWorkers.get(id) === loaded && isDeepStrictEqual(loaded.cohort, cohort) &&
            this.instanceLifecycle.canRun(id, connected ? turnId : undefined) &&
            this.liveChatTurns.get(turnKey) === contextOwner && !contextOwner?.detached &&
            !contextOwner?.steerSuccessor && noConnectedResumeCapture() && noProjectionResumeEffects() && ownsSelection() &&
            registry.currentMiniChatRamSelection(id, miniProjection.selection.epoch) === miniProjection.selection);
          if (wire.cudaCandidateReady !== true || !ownsCohort()) return undefined;
          const choices = planner.reviewConnectedMiniCudaChatCohort(miniProjection.plan, brain.config, cap, signal, connected);
          wire.requireCurrent();
          return choices && ownsCohort() ? registry.issueMiniRegionalCudaChatCohort(miniProjection.selection, choices) : undefined;
        }
        const nvidia = miniProjectionDomain === "CUDA" && wire.cudaCandidateReady === true ?
          soloCuda ? await planner.reviewSoloMiniCudaChat(miniProjection.plan, brain.config, cap, signal)
            : await planner.reviewConnectedMiniCudaChat(miniProjection.plan, brain.config, cap, signal, connected) : undefined;
        const device = nvidia ?? (miniProjectionDomain === "Metal" ?
          await planner.reviewMiniMetalChat(miniProjection.plan, brain.config, cap, signal, connected) :
          planner.reviewMiniOptionalProjection(miniProjection.plan, brain.config, cap, signal, connected));
        wire.requireCurrent();
        if (!device || !ownsSelection()) return undefined;
        const scope = projectionReview?.regionalProjection;
        const scopeArgs = scope ? [scope] as const : [] as const;
        return nvidia ? registry.issueMiniCudaChatGrant(miniProjection.selection, nvidia, ...scopeArgs) : miniProjectionDomain === "Metal"
          ? registry.issueMiniMetalChatGrant(miniProjection.selection, device, ...scopeArgs)
          : registry.issueMiniOptionalProjectionGrant(miniProjection.selection, device, ...scopeArgs);
      } catch {
        wire.requireCurrent(); // A stale or cancelled request is not a CPU fallback.
        return undefined;
      }
    } : undefined;
    signal?.throwIfAborted();
    this.chatSteerAdmissionBoundary(id, turnId);
    onNeuralRequestStarted?.();
    // Format-9 can defer only original managed ordinary text actions. A
    // detached saved action may recover its terminal receipt, never re-dispatch.
    const connectedMiniAgentHandoff = Boolean(miniSource && contextOwner && pending && this.engine.independentBrainWorkers &&
      !inheritedExecutionId && !appInput && !nativeAudioInput);
    const checkpointAgentHandoff = bestWorkDeferredHandoff && (!miniSource || connectedMiniAgentHandoff);
    const bestWorkDeferredStart = checkpointAgentHandoff && this.bestWorkCheckpointStartAvailable();
    let miniAgentWorker: { workerPid: number; originalEpoch: number } | undefined;
    const workerResult = await this.engine.requestStream<WorkerChatResult>(
      originalMethod,
      resume ? { brainId: id, storagePath: brainDirectory, ...(inheritedExecutionId ? { executionId: inheritedExecutionId } : { checkpointId: resume.checkpointId }), toolSchemas,
        ...(companionResuspensionSha256 === undefined ? {} : { companionResuspensionSha256 }),
        ...(checkpointAgentHandoff ? { bestWorkDeferredHandoff: true } : {}),
        ...(bestWorkDeferredStart ? { bestWorkDeferredStart: true } : {}),
        pendingObservations: [...(this.suspendedObservations.get(chatTurnKey(id, turnId))?.values() ?? [])],
        pendingNoResultActions: [...(this.suspendedActionSettlements.get(chatTurnKey(id, turnId)) ?? [])] } : {
        brainId: id,
        input: message,
        toolSchemas,
        config: brain.config,
        onlineLearning: brain.config.onlineLearning,
        storagePath: brainDirectory,
        ...(checkpointAgentHandoff ? { bestWorkDeferredHandoff: true } : {}),
        ...(bestWorkDeferredStart ? { bestWorkDeferredStart: true } : {}),
        ...(connectedMiniBestWork === undefined ? {} : { connectedMiniBestWork }),
        ...(taskAttachments.length ? { taskAttachments } : {}),
        ...(appInput ? { appInput } : {}),
        ...(nativeAudioInput ? { nativeAudioInput } : {}),
        ...(temporarySteeringContext ? { temporarySteeringContext } : {}),
        ...(toolObservationWaitMs === undefined ? {} : { toolObservationWaitMs }),
        ...(responseTokenBudget === undefined
          ? {}
          : { maxNewTokens: responseTokenBudget })
      },
      forwardEvent,
      // A response can be visible before online learning and an atomic save
      // finish. Do not discard that valid work because a large local brain
      // crosses an arbitrary wall clock; Cancel still aborts this exact turn.
      ENGINE_REQUEST_NO_DEADLINE,
      signal,
      turnId,
      "foreground",
      { ...activityContext, ...(pending ? { chatOutputReceive: pending.expectation } : {}),
        ...(publishMiniProjection ? miniProjectionDomain === "CUDA" ? { beforeMiniCudaChat: publishMiniProjection,
          ...(cohort ? {} : { allowMiniGpuFallback: true as const }),
          ...(soloCuda ? { miniSoloCudaChat: true as const } : {}) }
          : { beforeMiniMetalChat: publishMiniProjection } : {}),
        ...(publishMiniProjection && exactProjectionResume ? { miniProjectionResume: exactProjectionResume } : {}),
        beforeDispatch: () => {
          requireConnectedMiniResumeOwner?.(); this.chatSteerAdmissionBoundary(id, turnId);
          if (miniSource && checkpointAgentHandoff) {
            const pid = this.engine.pidForBrain(id), epoch = this.sharedResources?.activeRuntimeEpoch(id);
            this.sharedResources?.requireSynchronized();
            if (pid === undefined || epoch === undefined || this.runtimeWorkerEpochs.get(`${id}:${pid}`) !== epoch)
              throw new Error("Connected Mini agent action lost the original Worker or RCC grant.");
            miniAgentWorker = { workerPid: pid, originalEpoch: epoch };
          }
        } }
    );
    const neuralPause = workerResult.connectedMiniCapturePause;
    const armedVisual = contextOwner && this.connectedMiniNeuralCaptureTurns.get(contextOwner);
    if (neuralPause === undefined) armedVisual?.flight?.abandon();
    if (neuralPause !== undefined && workerResult.suspended !== true)
      throw new Error("Connected Mini neural capture cannot acknowledge an unpaused original reply.");
    if (workerResult.suspended === true) {
      const frontier = workerResult.resume;
      if (workerResult.turnCommitted !== false || workerResult.brainId !== id || workerResult.turnId !== turnId ||
          workerResult.inputSha256 !== inputSha256 || !frontier || frontier.turnId !== turnId ||
          frontier.inputSha256 !== inputSha256 || frontier.exactSupportedResume !== true ||
          (frontier.phase !== "native-text-token-boundary" && (inheritedExecutionId !== undefined || !isLocalNonEffectResumeFrontier(frontier))) || !frontier.checkpointId ||
          [frontier.lastStreamSequence, frontier.sampledTokens, frontier.publishedTokens].some((value) => !Number.isSafeInteger(value) || value < 0)) {
        throw new Error("The worker did not provide an exact owned suspension frontier.");
      }
      const actionId = workerResult.bestWorkEffectActionId;
      if (actionId !== undefined && (!checkpointAgentHandoff || frontier.phase !== "native-text-token-boundary" ||
          typeof actionId !== "string" || !/^[a-f0-9]{32}$/.test(actionId)))
        throw new Error("Invalid native Best Work handoff identity.");
      let connectedMiniAgent: ConnectedMiniBestWorkAgentProof | undefined;
      let connectedMiniNeuralVisual: PausedChatWorkerResult["connectedMiniNeuralVisual"];
      if (neuralPause !== undefined && (!armedVisual?.flight || armedVisual.owner !== (resume ? resumedNeuralCapture?.owner : neuralCapture) ||
          !isDeepStrictEqual(armedVisual.previousSelection, resumedNeuralCapture?.previousSelection) || !miniSource || inheritedExecutionId || actionId !== undefined))
        throw new Error("Connected Mini capture suspension has no exact original ordinary Chat or warm Resume offer.");
      if (miniSource) {
        const storage = realpathSync(brainDirectory), enginePath = join(storage, "engine");
        const requireRoot = actionId === undefined ? undefined : miniSpawnPinnedFile(join(enginePath, "brain.json"));
        const options = { ...(neuralPause === undefined ? { signal } : {}), admit: (bytes: number, purpose: string) => this.repository.admitMetadataTransfer(bytes, purpose) };
        const selected = await readSavedMiniConnectedExecutionManifest(storage, miniSource.descriptor,
          workerResult.connectedMiniPauseRootSha256 ?? "", options);
        const saved = objectRecord(selected.manifest.frontier);
        if (selected.checkpointId !== frontier.checkpointId || selected.turnId !== turnId || saved?.inputSha256 !== inputSha256 ||
            saved.phase !== frontier.phase || saved.lastStreamSequence !== frontier.lastStreamSequence ||
            saved.sampledTokens !== frontier.sampledTokens || saved.publishedTokens !== frontier.publishedTokens)
          throw new Error("Connected Mini did not select the exact acknowledged pause; review the actual saved turn.");
        if (neuralPause !== undefined && armedVisual?.flight) {
          const { flight, owner } = armedVisual;
          owner.requireNeuralChatWorker?.(); flight.requireMarker(neuralPause);
          await verifySelectedMiniNeuralVisualPause(storage, { ...miniSource, selectedRootSha256: selected.rootSha256,
            suspendedCheckpointId: selected.checkpointId }, selected, frontier, flight, options);
          owner.requireNeuralChatWorker?.();
          connectedMiniNeuralVisual = { flight, rootSha256: selected.rootSha256, worker: owner };
        }
        if (actionId !== undefined) {
          if (inheritedExecutionId || !requireRoot || !miniAgentWorker || !["single-pass", "selected-replay"].includes(String(selected.manifest.phase)))
            throw new Error("Connected Mini agent action requires its original ordinary selected token frontier.");
          const worker = objectRecord(selected.manifest.worker), inbox = objectRecord(worker?.inbox);
          const awaiting = Array.isArray(inbox?.awaiting) ? inbox.awaiting as unknown[] : [];
          const actions = Array.isArray(worker?.actions) ? worker.actions.map(objectRecord) : [];
          const pendingAgents = actions.filter(action => action?.bestWorkDeferredResult === true && awaiting.includes(action.actionId));
          const proposed = selectedMiniAgentOperands(pendingAgents[0]);
          if (inbox?.format !== "omni-chat-observation-frontier" || inbox.version !== 2 || inbox.brainId !== id || inbox.turnId !== turnId ||
              pendingAgents.length !== 1 || pendingAgents[0]?.actionId !== actionId || awaiting.filter(value => value === actionId).length !== 1 ||
              proposed.protocol === "start" && !bestWorkDeferredStart ||
              !isDeepStrictEqual(objectRecord(inbox.expected)?.[actionId], ["agent.fork", proposed.protocol]) ||
              !Array.isArray(inbox.pending) || inbox.pending.some(value => objectRecord(value)?.neuralActionId === actionId) ||
              !objectRecord(inbox.receipts) || Object.values(objectRecord(inbox.receipts)!).some(value => objectRecord(value)?.neuralActionId === actionId))
            throw new Error("Connected Mini did not preserve its one exact pending native agent action and inbox route.");
          const streamed = streamedMiniAgents.get(actionId);
          if (!streamed && !resume || streamed && (streamed.protocol !== proposed.protocol || streamed.operands !== proposed.operands ||
              streamed.action.selectionStep !== proposed.action.selectionStep || streamed.action.selectionPhase !== proposed.action.selectionPhase ||
              streamed.action.parentPonderActionId !== proposed.action.parentPonderActionId))
            throw new Error("Connected Mini changed its original streamed agent proposal.");
          const manifestPath = join(enginePath, ".execution", selected.checkpointId, `m-${selected.manifestSha256}.json`);
          const requireManifest = miniSpawnPinnedFile(manifestPath);
          await readWholeBrainCatalogMetadata(manifestPath, options, { bytes: selected.manifestBytes, sha256: selected.manifestSha256 });
          const requireFiles = () => { requireRoot(); requireManifest(); };
          requireFiles();
          if (this.engine.pidForBrain(id) !== miniAgentWorker.workerPid || this.sharedResources?.activeRuntimeEpoch(id) !== miniAgentWorker.originalEpoch)
            throw new Error("Connected Mini agent action lost its original paused Worker or RCC grant.");
          connectedMiniAgent = Object.freeze({ ...miniAgentWorker, actionId, protocol: proposed.protocol, rootSha256: selected.rootSha256,
            architectureSha256: miniSource.descriptor.sha256, frontier: Object.freeze({ ...frontier }), operands: proposed.operands,
            dispatchable: streamed !== undefined, requireFiles });
        }
      } else if (workerResult.connectedMiniPauseRootSha256 !== undefined) {
        throw new Error("A Connected Mini pause receipt cannot belong to another runtime.");
      }
      if (pending) { await pending.expectation.retryCleanup(); this.forgetWorkingChatOutput(pending); }
      return { suspended: true, resume: frontier, ...(actionId === undefined ? {} : { bestWorkEffectActionId: actionId }),
        ...(connectedMiniAgent ? { connectedMiniAgent } : {}), ...(connectedMiniNeuralVisual ? { connectedMiniNeuralVisual } : {}) };
    }
    if (workerResult.chatDelivery !== undefined) {
      if (!pending) throw new Error("The committed reply has no original Main output expectation.");
      return this.inChatOutputWriter(pending, () => this.finishPendingChatOutput(pending, workerResult));
    }
    if (pending) throw new Error("The managed Worker completion has no original admitted output body; legacy receipt recovery cannot replace it.");
    signal?.throwIfAborted();
    return this.projectChatOutput(brain, workerResult, turnId,
      { input: message, taskAttachments: taskAttachmentHandles, appInput, nativeAudioInput }, inheritedExecutionId);
  }

  private async projectChatOutput(brain: BrainDocument, workerResult: WorkerChatResult, turnId: string,
    projection: PendingChatOutput["projection"], inheritedExecutionId?: string, pending?: PendingChatOutput): Promise<ChatResult> {
    const id = brain.id, message = projection.input, taskAttachmentHandles = projection.taskAttachments;
    const { appInput, nativeAudioInput } = projection, inputSha256 = expectedChatInputHash(message, nativeAudioInput);
    const noReply = workerResult.noReply === true;
    if (noReply && [workerResult.text, workerResult.response, workerResult.content]
      .some((candidate) => candidate !== undefined && candidate !== "")) {
      throw new Error("No-reply neural completion contains fabricated response text.");
    }
    const generated = (workerResult.steered === true || workerResult.nativeStopped === true || noReply) && typeof workerResult.text === "string"
      ? workerResult.text : workerText(workerResult);
    if (generated === undefined || (!generated && !noReply)) {
      throw new Error("OmniCortex returned an empty neural response.");
    }
    const authoritativePresentation = validateWorkerChatPresentation(
      workerResult,
      {
        turnId,
        input: message,
        inputSha256,
        response: generated,
        ...(appInput ? { inputProvenance: appInput.provenance } : {}),
        ...(nativeAudioInput ? { nativeAudioInput } : {}),
        ...(inheritedExecutionId ? { inheritedInputAlias: pending
          // The admitted receive proof already authenticated this exact alias
          // against the selected ROOT parent + indexed historical human row.
          ? workerResult.inheritedInputAlias as InheritedInputAlias
          : await this.inheritedInputAlias(id, inheritedExecutionId, turnId, message) } : {})
      }
    );
    if (inheritedExecutionId && !authoritativePresentation) throw new Error("The inherited turn has no exact root-owned completion receipt.");
    if (appInput && !authoritativePresentation) throw new Error("The App task has no genuine source-bound native turn receipt.");
    if (nativeAudioInput && !authoritativePresentation) throw new Error("The audio task has no genuine source-bound native turn receipt.");
    if (projection.miniSource && (!authoritativePresentation || !pending?.source)) {
      throw new Error("Connected Mini chat has no exact admitted native reply.");
    }
    if ((workerResult.steered === true || workerResult.nativeStopped === true || noReply) && !authoritativePresentation) {
      throw new Error("Typed neural completion has no exact durable turn presentation.");
    }
    const result = authoritativePresentation
      ? mergeCommittedChatPresentation(
          brain,
          authoritativePresentation.humanMessage,
          authoritativePresentation.brainMessage,
          workerResult.trace!
        )
      : recordNeuralChat(brain, message, generated);
    if (taskAttachmentHandles.length) {
      result.humanMessage = this.taskAttachmentMessage(result.humanMessage, taskAttachmentHandles);
      result.brain.messages = result.brain.messages.map((entry) =>
        entry.id === result.humanMessage.id ? result.humanMessage : entry
      );
    }
    if (!authoritativePresentation) {
      applyWorkerTracePresentation(result, workerResult?.trace);
    } else {
      result.brain.counters.inferenceCount = Math.max(
        result.brain.counters.inferenceCount,
        authoritativePresentation.inferenceCount
      );
    }
    result.proposedActions = pending ? this.projectRetainedChatActions(pending, workerResult.actions)
      : parseModelActions("", workerResult?.actions);
    result.publicTextBinding = normalizePublicReplyTextBinding(workerResult.publicTextBinding ?? workerResult.trace?.public_reply_text_binding);
    if (workerResult.steered === true) result.generationEnd = "steered";
    if (workerResult.nativeStopped === true) result.generationEnd = "native-stop";
    if (noReply) result.generationEnd = "no-reply";
    const metrics = workerResult?.metrics;
    if (metrics) {
      if (
        Number.isSafeInteger(metrics.plasticityEvents) &&
        Number(metrics.plasticityEvents) >= 0
      ) {
        result.brain.counters.plasticityEvents = Math.max(
          result.brain.counters.plasticityEvents,
          Number(metrics.plasticityEvents)
        );
      }
      const counters =
        typeof metrics.counters === "object" && metrics.counters !== null
          ? (metrics.counters as Record<string, unknown>)
          : {};
      if (
        Number.isSafeInteger(counters.inference_count) &&
        Number(counters.inference_count) >= 0
      ) {
        result.brain.counters.inferenceCount = Math.max(
          result.brain.counters.inferenceCount,
          Number(counters.inference_count)
        );
      }
      if (
        Number.isSafeInteger(counters.consolidation_cycles) &&
        Number(counters.consolidation_cycles) >= 0
      ) {
        result.brain.counters.consolidationCycles = Math.max(
          result.brain.counters.consolidationCycles,
          Number(counters.consolidation_cycles)
        );
      }
    }
    result.proposedActions ??= parseModelActions("", workerResult?.actions);
    result.brain = projection.miniSource
      ? await this.repository.appendConnectedMiniChatOutput(brain, pending!.source!, workerResult, result)
      : await this.repository.save(result.brain);
    const slowLearningJob = workerResult.trace?.slow_learning_job;
    if (slowLearningJob?.jobId) {
      // Weak/interfered episodes cool longer; recurrent/salient activity is
      // replayed sooner. Any following chat still preempts this optional work.
      this.schedulePendingChatLearning(
        id,
        Number(slowLearningJob.priority ?? 0),
        slowLearningJob.jobId
      );
    }
    return result;
  }

  private projectRetainedChatActions(pending: PendingChatOutput, raw: unknown): StructuredAction[] {
    const actions: StructuredAction[] = [];
    const add = (value: unknown): void => {
      const action = normalizeStructuredAction(value, "brain");
      if (!action) throw new Error("An original proposal needs review because its typed action is invalid; its complete source is retained.");
      const disposition = Object.freeze(action.actionId ? { state: "original-live" as const }
        : { state: "review" as const, reason: "Review required · original native identity unavailable" });
      this.chatOutputActionOwners.set(action, { pending, guard: captureChatOutputProjection(action), disposition });
      actions.push(action);
    };
    // Do not operand-deduplicate two genuine, different native action IDs.
    if (Array.isArray(raw)) for (const value of raw) add(value);
    else if (raw !== undefined) add(raw);
    return actions;
  }

  async attachIdleSpeechPresentation(brainId: string, subscription: IdleSpeechSubscriptionOwner,
    publish?: (event: IdleSpeechStreamEvent) => void): Promise<{ requested: boolean }> {
    if (subscription.constructor !== IdleSpeechSubscriptionOwner) throw new Error("Idle presentation requires an actual renderer subscription.");
    subscription.require(brainId);
    const flight = this.idleFlights.get(brainId);
    if (!flight) {
      if (!publish || !this.instanceLifecycle?.canRun(brainId)) return { requested: false };
      const requestId = `idle-display-${randomUUID()}`;
      const relay = new IdleSpeechStreamRelay(brainId, requestId, value => {
        subscription.require(brainId); publish(value);
      });
      let sourceError: Error | undefined;
      const onEvent = (event: EngineEvent): void => {
        try { subscription.require(brainId); relay.consume(event); }
        catch (error) { sourceError ??= error instanceof Error ? error : new Error(String(error)); }
      };
      this.engine.on("event", onEvent);
      try {
        const result = await this.engine.requestSavedIdleSpeechPresentation(brainId, this.repository.brainDirectory(brainId), requestId, subscription.signal);
        subscription.require(brainId);
        if (sourceError) throw sourceError;
        relay.requireSavedProjection(result.found);
        if (result.found) relay.finish("paused", true);
        return { requested: result.found };
      } catch (error) {
        try { subscription.require(brainId); relay.finish("failed"); } catch { /* Stale subscription gets no projection. */ }
        throw error;
      } finally { this.engine.off("event", onEvent); }
    }
    if (flight.controller.signal.aborted) return { requested: false };
    try {
      const result = await this.engine.requestIdleSpeechPresentation(brainId, flight.requestId);
      subscription.require(brainId);
      return result;
    } catch (error) {
      if (error instanceof IdleSpeechOwnerUnavailableError) return { requested: false };
      throw error;
    }
  }

  async idleCycle(
    brainId: string,
    minimumIdleSeconds = 45,
    onIdleSpeech?: (event: IdleSpeechStreamEvent) => void
  ): Promise<IdleCycleResult> {
    if (this.nativeUnlearningChatBoundary?.isActive(brainId)) return { brainId, ran: false, reason: "foreground-work", actions: [] };
    let settle!: () => void;
    const flight: MainIdleFlight = { requestId: `idle-${randomUUID()}`, controller: new AbortController(),
      settled: new Promise<void>(resolve => { settle = resolve; }) };
    if (this.idleFlights.has(brainId)) throw new Error("This brain already has an attached idle pass.");
    // Register before joining the writer queue: a human arriving in that gap
    // must be able to yield this not-yet-dispatched pass instead of deadlocking
    // behind its future unbounded speech RPC.
    this.idleFlights.set(brainId, flight);
    try {
      const result = await withBrainWrite(this.repository, brainId, async () => {
        if (this.nativeUnlearningChatBoundary?.isActive(brainId)) return { brainId, ran: false, reason: "foreground-work" as const, actions: [] };
        const previous = this.pendingIdleDeliveries.get(brainId);
        if (previous?.receiveCleanupPending) {
          // A failed projection has already unwound its private full-result
          // frame. Retire only that actual receive holder before fetching the
          // same immutable Worker body under a fresh allocation.
          await this.engine.retireFailedIdleOutputReceive(previous.target);
          previous.receiveCleanupPending = false;
        }
        let value: IdleCycleResult;
        try { value = await this.idleCycleUnlocked(brainId, minimumIdleSeconds, flight, onIdleSpeech); }
        catch (error) {
          const pending = this.pendingIdleDeliveries.get(brainId);
          if (pending && !pending.projected) {
            pending.receiveCleanupPending = true;
            try {
              // No host receipt: the exact Worker result remains pending.
              // false means admission never produced a completed holder, not
              // that a different receive allocation has been authorized.
              await this.engine.retireFailedIdleOutputReceive(pending.target);
              pending.receiveCleanupPending = false;
            } catch (cleanup) {
              throw new AggregateError([error, cleanup], "The original idle output is retained while its previous receive allocation awaits cleanup.");
            }
          }
          throw error;
        }
        if (flight.delivery) {
          // The private full-result frame has returned. Keep this same writer
          // through actual receive retirement so another lifecycle/settings
          // change cannot detach its allocation in the intervening gap.
          await this.engine.endIdleOutputReceive(flight.delivery);
          const pending = this.pendingIdleDeliveries.get(brainId);
          if (!pending?.workerReceipted || !sameIdleOutputDelivery(pending.target, flight.delivery))
            throw new Error("Idle receive retirement lost its actual main/worker projection receipt.");
          this.pendingIdleDeliveries.delete(brainId);
        }
        return value;
      });
      return result;
    }
    catch (error) { flight.error = error; throw error; }
    finally { if (this.idleFlights.get(brainId) === flight) this.idleFlights.delete(brainId); settle(); }
  }

  private connectedMiniIdleToolSchemas(brain: BrainDocument) {
    return this.neuralToolSchemas(brain).flatMap(schema => {
      const eligible = schema.id === "utility.calculate" ? ["evaluate"]
        : schema.id === "utility.convert" ? ["list", "units", "time", "duration"] : [];
      if (!eligible.length || schema.grant === "off") return [];
      const actionInputSchemas: Record<string, Record<string, unknown>> = {};
      const actions = schema.actions.filter(action => {
        const input = schema.actionInputSchemas?.[action] ?? schema.inputSchema;
        if (!eligible.includes(action) || !input) return false;
        actionInputSchemas[action] = input;
        return true;
      });
      return actions.length ? [{ id: schema.id, grant: schema.grant, actions, actionInputSchemas }] : [];
    });
  }

  private async idleConnectedMiniReplay(brain: BrainDocument, minimumIdleSeconds: number, flight: MainIdleFlight,
    publish?: (event: IdleSpeechStreamEvent) => void): Promise<IdleCycleResult> {
    const brainId = brain.id, signal = flight.controller.signal, storagePath = this.repository.brainDirectory(brainId);
    if (!brain.config.idleCognition) return { brainId, ran: false, reason: "idle-cognition-disabled", actions: [] };
    const selected = await this.repository.readConnectedMiniLifecycleSource(brainId, signal);
    if (!selected || selected.suspendedCheckpointId) return { brainId, ran: false, reason: "foreground-work", actions: [] };
    const published = (proof: ConnectedMiniIdleSpeechProof, recovered: boolean): IdleCycleResult => {
      const { jobId, traceId, outputTokens } = proof;
      // The existing chat stream refreshes on a durable idle completion.
      // Never send a provisional or synthesized token copy of this message.
      const event = { brainId, jobId, traceId, turnId: jobId, requestId: flight.requestId,
        createdAt: proof.message.createdAt, sequence: 0, promptFree: true as const };
      try {
        publish?.({ ...event, id: `${jobId}.saved-start`, type: "idle-speech-start",
          presentation: { sequence: 0, utf8Bytes: 0, outputTokens: 0, sha256: sha256("") } });
        publish?.({ ...event, id: `${jobId}.saved-complete`, type: "idle-speech-state", state: "complete", durable: true });
      } catch { /* The already committed history is authoritative. */ }
      return { brainId, ran: true, actions: [], metrics: { connectedMiniIdleSpeech: { jobId, traceId, outputTokens, recovered } } };
    };
    const pid = this.engine.pidForBrain(brainId), epoch = this.sharedResources?.activeRuntimeEpoch(brainId);
    if (!pid || epoch === undefined || this.runtimeWorkerEpochs.get(`${brainId}:${pid}`) !== epoch)
      return { brainId, ran: false, reason: "instance-unloaded", actions: [] };
    // Selected ledger images are immutable. Do not rehash the full saved
    // conversation again on every quiet poll on the same admitted runtime.
    const projectionKey = (root: string) => `${pid}:${epoch}:${root}`;
    const selectedKey = projectionKey(selected.selectedRootSha256);
    if (this.connectedMiniIdleProjectionChecked.get(brainId) !== selectedKey) {
      const pending = await this.repository.projectConnectedMiniIdleSpeech(brain, undefined, signal);
      this.connectedMiniIdleProjectionChecked.set(brainId, selectedKey);
      if (pending) return published(pending, true);
    }
    const toolSchemas = this.connectedMiniIdleToolSchemas(brain);
    const toolSchemasSha256 = sha256(canonicalBasicData(toolSchemas));
    let worker: Record<string, unknown>;
    try {
      worker = await this.engine.request("idle_cycle", { brainId, storagePath, expectedRootSha256: selected.selectedRootSha256,
        minimumIdleSeconds, onlineLearning: brain.config.onlineLearning,
        ...(toolSchemas.length ? { toolSchemas, toolSchemasSha256 } : {}) }, ENGINE_REQUEST_NO_DEADLINE, signal, "background", {
        requestId: flight.requestId, brainId, owner: "idle", label: "Connected Mini idle cognition", beforeDispatch: async () => {
          if (signal.aborted || !this.instanceLifecycle.canRun(brainId) || this.engine.pidForBrain(brainId) !== pid ||
              this.sharedResources?.activeRuntimeEpoch(brainId) !== epoch) throw new BackgroundRequestDeferredError("idle_cycle");
          const current = await this.repository.get(brainId, false);
          if (!current.config.idleCognition || current.config.onlineLearning !== brain.config.onlineLearning ||
              sha256(canonicalBasicData(this.connectedMiniIdleToolSchemas(current))) !== toolSchemasSha256)
            throw new BackgroundRequestDeferredError("idle_cycle");
        }
      });
    } catch (error) {
      if (error instanceof BackgroundRequestDeferredError || signal.aborted && error instanceof Error &&
          (error.constructor === Error && error.message === 'Worker request "idle_cycle" was cancelled.')) {
        const committed = await this.repository.projectConnectedMiniIdleSpeech(brain);
        if (committed) return published(committed, true);
        return { brainId, ran: false, reason: "foreground-work", actions: [] };
      }
      throw error;
    }
    if (worker.brainId !== brainId || !Array.isArray(worker.actions) || worker.actions.length || typeof worker.ran !== "boolean")
      throw new Error("Connected Mini idle replay returned another owner or attempted an action.");
    if (!worker.ran) {
      const { reason, retryAfterSeconds } = worker;
      if (reason !== "foreground-work" && reason !== "cooldown" && reason !== "no-pending-replay" && reason !== "no-idle-memory" && reason !== "idle-learning-disabled" ||
          retryAfterSeconds !== undefined && (typeof retryAfterSeconds !== "number" || !Number.isFinite(retryAfterSeconds) || retryAfterSeconds < 0))
        throw new Error("Connected Mini idle replay returned an unknown deferral.");
      return { brainId, ran: false, reason, actions: [], ...(retryAfterSeconds === undefined ? {} : { retryAfterSeconds }) };
    }
    if (worker.connectedMiniIdleSpeech !== undefined) {
      const speech = objectRecord(worker.connectedMiniIdleSpeech);
      if (!speech || speech.beforeRootSha256 !== selected.selectedRootSha256 ||
          typeof speech.afterRootSha256 !== "string" || worker.connectedMiniIdleReplay !== undefined ||
          worker.connectedMiniIdleRehearsal !== undefined || worker.connectedMiniIdleTool !== undefined)
        throw new Error("Connected Mini idle speech lost its original exact dispatched Root.");
      const projected = await this.repository.projectConnectedMiniIdleSpeech(brain, speech);
      this.connectedMiniIdleProjectionChecked.set(brainId, projectionKey(speech.afterRootSha256));
      return projected ? published(projected, false) : { brainId, ran: true, actions: [] };
    }
    if (worker.connectedMiniIdleTool !== undefined) {
      const tool = objectRecord(worker.connectedMiniIdleTool);
      if (!tool || tool.beforeRootSha256 !== selected.selectedRootSha256 || worker.connectedMiniIdleReplay !== undefined ||
          worker.connectedMiniIdleRehearsal !== undefined)
        throw new Error("Connected Mini idle tool lost its original dispatched Root.");
      const after = await this.repository.readConnectedMiniLifecycleSource(brainId);
      if (!after || after.suspendedCheckpointId || after.descriptor.sha256 !== selected.descriptor.sha256 ||
          tool.afterRootSha256 !== after.selectedRootSha256)
        throw new Error("Connected Mini idle tool has no exact selected native proposal.");
      const action = await withSelectedMiniIdleTool(storagePath, after, tool,
        { admit: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) }, async (raw, requireCurrent) => {
          const schema = toolSchemas.find(item => item.id === raw.toolId);
          const selectedAction = typeof raw.action === "string" ? raw.action : "";
          const inputSchema = schema?.actionInputSchemas[selectedAction];
          if (!inputSchema || Object.keys(raw).length !== 8 || raw.kind !== "tool" || raw.source !== "organic" ||
              !objectRecord(raw.arguments) || !isDeepStrictEqual(raw.inputSchema, inputSchema) ||
              typeof raw.confidence !== "number" || !Number.isFinite(raw.confidence) || raw.confidence < 0 || raw.confidence > 1 ||
              raw.actionId !== sha256(`${brainId}\0${tool.jobId}\0mini-idle-tool-action-v1`).slice(0, 32))
            throw new Error("Connected Mini idle tool does not match its eligible installed utility schema.");
          const candidate = normalizeStructuredAction(raw, "organic");
          if (!candidate || candidate.kind !== "tool" || candidate.toolId !== raw.toolId || candidate.action !== raw.action ||
              !isDeepStrictEqual(candidate.arguments, raw.arguments))
            throw new Error("Connected Mini idle tool lost its typed original operands.");
          const current = await this.repository.get(brainId, false);
          requireCurrent();
          if (!current.config.idleCognition || signal.aborted || !this.instanceLifecycle.canRun(brainId) ||
              this.engine.pidForBrain(brainId) !== pid || this.sharedResources?.activeRuntimeEpoch(brainId) !== epoch ||
              sha256(canonicalBasicData(this.connectedMiniIdleToolSchemas(current))) !== toolSchemasSha256) return undefined;
          return candidate;
        });
      this.connectedMiniIdleProjectionChecked.set(brainId, projectionKey(after.selectedRootSha256));
      return { brainId, ran: true, actions: action ? [action] : [],
        ...(action ? { metrics: { connectedMiniIdleTool: { jobId: tool.jobId, traceId: tool.traceId } } } : {}) };
    }
    const replay = objectRecord(worker.connectedMiniIdleReplay), rehearsal = objectRecord(worker.connectedMiniIdleRehearsal);
    const receipt = replay ?? rehearsal, after = await this.repository.readConnectedMiniLifecycleSource(brainId);
    if (!receipt || replay && rehearsal || !after || after.suspendedCheckpointId || receipt.version !== 1 ||
        receipt.beforeRootSha256 !== selected.selectedRootSha256 || receipt.afterRootSha256 !== after.selectedRootSha256 ||
        selected.selectedRootSha256 === after.selectedRootSha256 || after.descriptor.sha256 !== selected.descriptor.sha256)
      throw new Error("Connected Mini idle learning did not confirm the actual selected native update.");
    if (rehearsal) {
      if (rehearsal.format !== "omni-mini-connected-idle-rehearsal" || rehearsal.promptFree !== true ||
          typeof rehearsal.operationId !== "string" || !/^[a-f0-9]{64}$/.test(rehearsal.operationId) ||
          typeof rehearsal.sourceRowSha256 !== "string" || !/^[a-f0-9]{64}$/.test(rehearsal.sourceRowSha256) ||
          !Number.isSafeInteger(rehearsal.attentionEpoch) || Number(rehearsal.attentionEpoch) < 0 ||
          typeof rehearsal.trained !== "boolean" || typeof rehearsal.packedParametersChanged !== "boolean" ||
          rehearsal.packedParametersChanged && !rehearsal.trained ||
          ![rehearsal.loss, rehearsal.reconstructionLoss, rehearsal.temporalLoss].every(value => typeof value === "number" && Number.isFinite(value) && value >= 0))
        throw new Error("Connected Mini idle rehearsal returned invalid native measurements.");
      this.connectedMiniIdleProjectionChecked.set(brainId, projectionKey(after.selectedRootSha256));
      return { brainId, ran: true, actions: [], metrics: { connectedMiniIdleRehearsal: rehearsal } };
    }
    if (!replay || replay.format !== "omni-mini-connected-idle-replay" ||
        typeof replay.jobId !== "string" || !/^[a-f0-9]{64}$/.test(replay.jobId) || typeof replay.jobComplete !== "boolean" ||
        typeof replay.corticalParametersUpdated !== "boolean" || !Number.isSafeInteger(replay.pending) || Number(replay.pending) < 0)
      throw new Error("Connected Mini idle replay did not confirm the actual selected native update.");
    this.connectedMiniIdleProjectionChecked.set(brainId, projectionKey(after.selectedRootSha256));
    return { brainId, ran: true, actions: [], metrics: { connectedMiniIdleReplay: replay } };
  }

  private async idleCycleUnlocked(
    brainId: string,
    minimumIdleSeconds: number,
    flight: MainIdleFlight,
    onIdleSpeech?: (event: IdleSpeechStreamEvent) => void
  ): Promise<IdleCycleResult> {
    const brain = await this.repository.get(brainId);
    if (brain.readiness.state !== "ready") {
      return {
        brainId,
        ran: false,
        reason: "initial-learning",
        actions: []
      };
    }
    if (!this.instanceLifecycle.canRun(brainId)) return { brainId, ran: false, reason: "instance-unloaded", actions: [] };
    const pendingDelivery = this.pendingIdleDeliveries?.get(brainId);
    if (pendingDelivery?.projected) {
      if (!pendingDelivery.workerReceipted) {
        await this.engine.acknowledgeIdleOutputDelivery(pendingDelivery.target, this.repository.brainDirectory(brainId), new AbortController().signal);
        pendingDelivery.workerReceipted = true;
      }
      flight.delivery = pendingDelivery.target;
      pendingDelivery.relay?.finish(pendingDelivery.completionState ?? "complete", true);
      return { brainId, ran: false, actions: [] };
    }
    if (!pendingDelivery) await this.preflightStart(brainId);
    if (
      !Number.isFinite(minimumIdleSeconds) ||
      minimumIdleSeconds < 0 ||
      minimumIdleSeconds > 86_400
    ) {
      throw new Error("Invalid idle cognition interval.");
    }
    let worker: WorkerIdleCycleResult;
    if (flight.controller.signal.aborted) return { brainId, ran: false, reason: "foreground-work", actions: [] };
    if (brain.config.nativeArchitecture?.formatVersion === 9) {
      if (pendingDelivery) throw new Error("Connected Mini cannot adopt an unrelated pending idle-speech delivery.");
      return this.idleConnectedMiniReplay(brain, minimumIdleSeconds, flight, onIdleSpeech);
    }
    const relay = new IdleSpeechStreamRelay(brainId, flight.requestId, onIdleSpeech);
    let streamError: Error | undefined;
    const onEvent = (event: EngineEvent): void => {
      try { relay.consume(event); }
      catch (error) {
        streamError ??= error instanceof Error ? error : new Error(String(error));
        // Request the existing preserved safe boundary; never replace/kill the
        // resident worker because a display reconstruction was rejected.
        flight.controller.abort(streamError);
      }
    };
    this.engine.on?.("event", onEvent);
    try {
      worker = pendingDelivery ? await this.engine.requestIdleOutputDelivery(pendingDelivery.target,
        this.repository.brainDirectory(brainId), flight.controller.signal) as WorkerIdleCycleResult : await this.engine.request<WorkerIdleCycleResult>(
        "idle_cycle",
        {
          brainId,
          config: brain.config,
          storagePath: this.repository.brainDirectory(brainId),
          toolSchemas: this.neuralToolSchemas(brain),
          minimumIdleSeconds
        },
        // Background cognition is single-flight and explicitly preemptible by
        // foreground work. Its wall-clock age must not create a worker-restart
        // loop while a large local checkpoint is healthy and still computing.
        ENGINE_REQUEST_NO_DEADLINE,
        flight.controller.signal,
        "background",
        { requestId: flight.requestId, brainId, owner: "idle", label: "Prompt-free idle cognition",
          beforeDispatch: () => { if (flight.controller.signal.aborted) throw new BackgroundRequestDeferredError("idle_cycle"); } }
      );
      if (worker.idleDelivery !== undefined) {
        const target = checkedIdleOutputDelivery(worker.idleDelivery, brainId);
        if (pendingDelivery ? !sameIdleOutputDelivery(target, pendingDelivery.target) : target.originalRequestId !== flight.requestId)
          throw new Error("Idle output delivery has another actual original flight.");
        this.pendingIdleDeliveries.set(brainId, { target, control: pendingDelivery?.control ?? flight.control, projected: false,
          relay: pendingDelivery?.relay ?? relay });
        if (pendingDelivery?.control) flight.control = pendingDelivery.control;
      } else if (pendingDelivery) throw new Error("Idle result retry omitted its original delivery target.");
      if (streamError) throw streamError;
    } catch (error) {
      relay.finish("failed");
      const delivery = pendingIdleOutputDelivery(error, brainId);
      if (delivery && pendingDelivery && !sameIdleOutputDelivery(delivery, pendingDelivery.target))
        throw new Error("Idle recovery refused a changed original delivery target.");
      if (delivery) this.pendingIdleDeliveries.set(brainId, { target: delivery,
        control: pendingDelivery?.control ?? flight.control, projected: pendingDelivery?.projected ?? false,
        relay: pendingDelivery?.relay ?? relay });
      if (error instanceof BackgroundRequestDeferredError ||
          flight.controller.signal.reason instanceof BackgroundRequestDeferredError && error instanceof Error &&
          error.constructor === Error && error.message === 'Worker request "idle_cycle" was cancelled.') {
        return {
          brainId,
          ran: false,
          reason: "foreground-work",
          actions: []
        };
      }
      throw error;
    } finally { this.engine.off?.("event", onEvent); }
    if (worker.idleDelivery !== undefined) {
      const delivery = checkedIdleOutputDelivery(worker.idleDelivery, brainId);
      const source = worker.trace?.idleSpeech;
      if (worker.ran !== true || !source || source.jobId !== delivery.jobId || source.promptFree !== true ||
          source.cognitionRepeated !== false || !Array.isArray(worker.actions) || worker.actions.length > 1 ||
          worker.actions.some(value => {
            const action = objectRecord(value), args = objectRecord(action?.arguments);
            return action?.kind !== "talk" || typeof args?.message !== "string" || args.idleJobId !== delivery.jobId;
          })) throw new Error("Idle result delivery cannot replay external effects or omit original speech.");
    }
    if (worker.idleHandoff !== undefined) {
      if (!flight.control) throw new Error("Idle handoff has no matching main-owned human direction.");
      flight.receipt = checkedIdleHandoffReceipt(worker.idleHandoff, flight.control);
      await this.verifyIdleHandoff(brainId, flight.receipt, true);
    }
    let actions: StructuredAction[] = parseModelActions(
      "",
      worker.actions
    ).map((action) => ({ ...action, source: "organic" }));
    if (worker.idleDelivery !== undefined && actions.some(action => action.kind !== "talk"))
      throw new Error("Idle result delivery cannot replay external effects.");
    if (flight.receipt?.format === "omni-idle-speech-handoff") {
      const receipt = flight.receipt;
      for (const action of actions.filter(action => action.kind === "talk")) {
        const content = action.arguments.message;
        if (action.arguments.idleJobId !== receipt.jobId || typeof content !== "string" ||
            Buffer.byteLength(content, "utf8") !== receipt.publishedUtf8Bytes || sha256(content) !== receipt.prefixSha256) {
          throw new Error("Idle handoff talk projection differs from its committed original prefix.");
        }
      }
      // The authenticated ledger prefix is already projected byte-for-byte.
      // Do not append/trim it again or dispatch a duplicate talk action.
      actions = actions.filter(action => action.kind !== "talk");
    }
    if (worker.ran) {
      const spontaneous = actions.find((action) => action.kind === "talk");
      const rawSpontaneous = spontaneous?.arguments.message;
      if (typeof rawSpontaneous === "string") {
        const source = worker.trace?.idleSpeech;
        const content = source ? rawSpontaneous : cleanMessage(rawSpontaneous);
        const proposedJob = spontaneous?.arguments.idleJobId;
        if (source !== undefined || proposedJob !== undefined) {
          if (!source || Object.keys(source).sort().join(",") !== "cognitionRepeated,generatedTokens,jobId,promptFree,stopReason" ||
              !/^[a-f0-9]{32}$/.test(source.jobId) || proposedJob !== source.jobId ||
              source.promptFree !== true || source.cognitionRepeated !== false ||
              !Number.isSafeInteger(source.generatedTokens) || source.generatedTokens < 1 ||
              !["learned-boundary", "native-action-stop"].includes(source.stopReason) ||
              !worker.trace || !/^[a-f0-9]{32}$/.test(worker.trace.id) ||
              !Number.isFinite(Date.parse(worker.trace.createdAt))) {
            throw new Error("Idle speech delivery lost its exact original job/trace boundary.");
          }
        }
        // The existing append-only ledgers deduplicate by their indexed IDs.
        // Retries reuse exact job/time/payload, never scan operational history
        // or mint a second conversation message after a lost acknowledgement.
        const createdAt = source ? worker.trace!.createdAt : new Date().toISOString();
        const row: ChatMessage = {
          id: source?.jobId ?? randomUUID(),
          role: "brain",
          content,
          createdAt,
          traceId: worker.trace?.id,
          runtime: "adaptive-core",
          status: "complete"
        };
        const existing = source ? brain.messages.filter(value => value.id === source.jobId) : [];
        if (existing.length && (existing.length !== 1 || existing[0]!.content !== row.content || existing[0]!.createdAt !== row.createdAt ||
            existing[0]!.traceId !== row.traceId || existing[0]!.role !== "brain"))
          throw new Error("Idle retry differs from its already-projected original job.");
        if (!existing.length) brain.messages.push(row);
        if (!source || !(brain.journal ?? []).some(value => value.id === `idle-speech:${source.jobId}`)) brain.journal = [
          ...(brain.journal ?? []),
          {
            id: source ? `idle-speech:${source.jobId}` : randomUUID(),
            createdAt,
            kind: "reflection",
            summary: "Spoke from prompt-free idle cognition.",
            detail:
              `trace=${worker.trace?.id ?? "none"}; hidden-behavioral-prompt=false`
          }
        ];
      }
      const plasticityEvents = worker.metrics?.plasticityEvents;
      if (typeof plasticityEvents === "number" && Number.isFinite(plasticityEvents)) {
        brain.counters.plasticityEvents = Math.max(
          brain.counters.plasticityEvents,
          Math.round(plasticityEvents)
        );
      }
      await this.repository.save(brain);
    }
    if (worker.idleDelivery !== undefined) {
      const delivery = this.pendingIdleDeliveries.get(brainId);
      if (!delivery) throw new Error("Idle delivery lost its actual main projection custody.");
      delivery.completionState = flight.receipt?.format === "omni-idle-speech-handoff" ? "steered" : "complete";
      delivery.projected = true;
      await this.engine.acknowledgeIdleOutputDelivery(delivery.target, this.repository.brainDirectory(brainId), new AbortController().signal);
      delivery.workerReceipted = true;
      flight.delivery = delivery.target;
      if (delivery.relay && delivery.relay !== relay) delivery.relay.finish(delivery.completionState, true);
      // The original speech is already in its indexed conversation row.
      actions = [];
    }
    relay.finish(worker.ran ? flight.receipt?.format === "omni-idle-speech-handoff" ? "steered" : "complete" : "paused",
      worker.idleSpeech?.durable);
    if (worker.idleDelivery !== undefined) {
      // Rich original metadata remains in its source/committed ledgers. The
      // receive phase may now end after this frame: do not send an unbounded
      // runtime card/trace onward through Ponder, IPC or a later action result.
      return { brainId, ran: worker.ran === true, actions: [] };
    }
    const { idleHandoff: _mainHandoff, idleDelivery: _mainDelivery, ...publicWorker } = worker;
    return {
      ...publicWorker,
      brainId,
      ran: worker.ran === true,
      actions
    };
  }

  async feedback(request: FeedbackRequest): Promise<BrainDocument> {
    if (!request || !["up", "down"].includes(request.direction)) {
      throw new Error("Invalid neural feedback direction.");
    }
    return withBrainWrite(this.repository, request.brainId, () =>
      this.feedbackUnlocked(request)
    );
  }

  /** A v9 vote is native application state. Never publish a generic outer
   * document, or send Desktop's copied response text as training evidence. */
  private async feedbackConnectedMini(brain: BrainDocument, request: FeedbackRequest): Promise<BrainDocument> {
    const brainId = brain.id, { messageId, direction } = request;
    if (!/^[a-f0-9]{32}$/.test(messageId) || isSideChatForkId(brainId)) throw new Error("Choose an original Connected Mini reply.");
    this.requireInstanceLoaded(brainId);
    const prior = await this.repository.readConnectedMiniLifecycleSource(brainId);
    if (!prior || prior.suspendedCheckpointId) throw new Error("Finish or stop the retained Connected Mini turn before giving feedback.");
    await this.preflightStart(brainId, { selectActiveRuntime: false });
    const registry = this.sharedResources, epoch = registry?.activeRuntimeEpoch(brainId), pid = this.engine.pidForBrain(brainId);
    const requireOwner = (): void => {
      this.requireInstanceLoaded(brainId); registry?.requireSynchronized();
      if (!this.engine.independentBrainWorkers || pid === undefined || epoch === undefined || this.engine.pidForBrain(brainId) !== pid ||
          registry?.activeRuntimeEpoch(brainId) !== epoch || this.runtimeWorkerEpochs.get(`${brainId}:${pid}`) !== epoch ||
          [...this.liveChatTurns.values()].some(turn => turn.brainId === brainId) || this.pendingChatOutputs.has(brainId) ||
          this.pendingChatOutputExpectations.has(brainId))
        throw new Error("Connected Mini feedback needs its quiet loaded Worker and original RAM grant.");
    };
    requireOwner();
    const native = await this.inspectNativeInstance(brainId);
    requireOwner();
    if (!native.learnedRuntimeResident || native.resume || native.connectedMini?.selectedRootSha256 !== prior.selectedRootSha256)
      throw new Error("The selected Connected Mini Root changed before feedback.");
    const storagePath = this.repository.brainDirectory(brainId), signal = new AbortController().signal;
    const operationId = sha256(Buffer.from([brainId, messageId, direction, "mini-feedback-v1"].join("\0")));
    const raw = await this.engine.requestLoadedConnectedMiniFeedback({ brainId, storagePath, messageId, direction,
      expectedRootSha256: prior.selectedRootSha256 }, pid!, signal, { requestId: operationId, brainId, owner: "system",
      label: "Apply selected Connected Mini neural feedback", beforeDispatch: requireOwner });
    const result = objectRecord(raw), value = objectRecord(result?.feedback);
    const digests = ["messagePayloadSha256", "textSha256", "parameterChecksumBefore", "parameterChecksumAfter", "synapseChecksumBefore", "synapseChecksumAfter"];
    const timing = value?.timingMagnitude, events = value?.plasticityEvents;
    if (!result || Object.keys(result).length !== 2 || !value || Object.keys(value).length !== 18 ||
        value.format !== "omni-mini-connected-neural-feedback" || value.formatVersion !== 1 || value.brainId !== brainId ||
        value.operationId !== operationId || value.messageId !== messageId || value.direction !== direction ||
        typeof value.traceId !== "string" || !/^[a-f0-9]{32}$/.test(value.traceId) || typeof value.createdAt !== "string" ||
        !Number.isFinite(Date.parse(value.createdAt)) || value.rewardModel !== false || value.rlhf !== false ||
        !digests.every(key => typeof value[key] === "string" && /^[a-f0-9]{64}$/.test(value[key] as string)) ||
        value.parameterChecksumBefore === value.parameterChecksumAfter || value.synapseChecksumBefore === value.synapseChecksumAfter ||
        typeof events !== "number" || !Number.isSafeInteger(events) || events < 1 || typeof timing !== "number" || !Number.isFinite(timing) || timing <= 0)
      throw new Error("The selected Connected Mini did not return a measured native feedback receipt.");
    const selected = await this.repository.readConnectedMiniLifecycleSource(brainId);
    if (!selected || selected.suspendedCheckpointId || result.selectedRootSha256 !== selected.selectedRootSha256 ||
        selected.descriptor.sha256 !== prior.descriptor.sha256)
      throw new Error("Connected Mini feedback did not acknowledge its selected packed Root.");
    await this.repository.appendJournalProjection(brainId, [{ id: operationId, createdAt: value.createdAt, kind: "learning",
      summary: `Integrated ${direction} feedback through measured regional Mini STDP.`,
      detail: `trace=${value.traceId}; synapses=${String(value.synapseChecksumBefore).slice(0, 12)}→${String(value.synapseChecksumAfter).slice(0, 12)}; reward-model=false; rlhf=false` }]);
    return this.repository.get(brainId);
  }

  private async feedbackUnlocked(request: FeedbackRequest): Promise<BrainDocument> {
    if (!request || !["up", "down"].includes(request.direction)) {
      throw new Error("Invalid neural feedback direction.");
    }
    const brain = await this.repository.get(request.brainId);
    const message = await this.repository.conversationMessage(
      request.brainId,
      request.messageId
    );
    if (!message) throw new Error("The message was not found.");
    if (message.role !== "brain") {
      throw new Error("Feedback can only target a brain response.");
    }
    if (brain.config.nativeArchitecture?.formatVersion === 9) return this.feedbackConnectedMini(brain, request);
    const worker = await this.engine.tryRequest<WorkerFeedbackResult>(
      "feedback",
      {
        brainId: brain.id,
        config: brain.config,
        storagePath: this.repository.brainDirectory(brain.id),
        messageId: message.id,
        traceId: message.traceId ?? "",
        text: message.content,
        direction: request.direction
      },
      120_000
    );
    if (!worker) {
      throw new Error("The OmniCortex neural worker is unavailable.");
    }
    if (worker.rewardModel !== false || worker.rlhf !== false) {
      throw new Error("The neural worker returned an invalid feedback contract.");
    }
    const plasticityEvents = worker.metrics?.plasticityEvents;
    if (typeof plasticityEvents === "number" && Number.isFinite(plasticityEvents)) {
      brain.counters.plasticityEvents = Math.max(
        brain.counters.plasticityEvents,
        Math.round(plasticityEvents)
      );
    }
    brain.journal = [
      ...(brain.journal ?? []),
      {
        id: randomUUID(),
        createdAt: new Date().toISOString(),
        kind: "learning",
        summary: worker.localEligibility
          ? `Integrated ${request.direction} feedback through recorded earlier-activity local plasticity.`
          : `Integrated ${request.direction} feedback through neural STDP.`,
        detail:
          `trace=${message.traceId ?? "none"}; ` +
          (worker.localEligibility
            ? `parameters=${worker.parameterChecksumBefore?.slice(0, 12) ?? "unknown"}→${worker.parameterChecksumAfter?.slice(0, 12) ?? "unknown"}; approximate-local-eligibility; historical-bptt=false; `
            : `synapses=${worker.synapseChecksumBefore?.slice(0, 12) ?? "unknown"}→${worker.synapseChecksumAfter?.slice(0, 12) ?? "unknown"}; `) +
          "reward-model=false; rlhf=false"
      }
    ];
    return this.repository.save(brain);
  }

  async ingestPaths(
    brainId: string,
    paths: string[],
    policy: DataIngestionPolicy = "encode",
    signal?: AbortSignal
  ): Promise<IngestResult[]> {
    policy = requireNewDataIngestionPolicy(policy);
    signal?.throwIfAborted();
    const mini = await this.repository.readConnectedMiniForImageIngest(brainId, signal);
    if (!mini) await this.repository.get(brainId);
    else if (policy !== "encode") throw new Error("Connected Mini local file learning requires Encode; no native ingestion was sent.");
    signal?.throwIfAborted();
    const manifest = await this.datasets.create(brainId, paths, { signal });
    signal?.throwIfAborted();
    const run = await this.ingestManifest(
      brainId,
      manifest.id,
      policy,
      () => signal?.aborted === true,
      () => undefined,
      true,
      undefined,
      false,
      undefined,
      signal
    );
    if (run.paused) {
      throw new Error(
        `${run.pauseReason ?? "Dataset learning paused before the current source was committed."} ` +
        `Resume dataset manifest ${manifest.id}; no source was reported as learned.`
      );
    }
    if (!run.coverage.complete) {
      throw new Error(
        `Dataset manifest ${manifest.id} ended without complete coverage; no source was reported as learned.`
      );
    }
    return run.results;
  }

  /**
   * Learn a typed external trajectory through the same fast-synapse,
   * assembly, replay, and slow-parameter path as any other experience. The
   * plaintext is sent only to the supervised neural worker for this mutation;
   * it is not retained as prompt context or copied into a brain export.
   */
  async learnToolRouteOutcome(
    brainId: string,
    outcome: ConfirmedToolRouteOutcome,
    signal?: AbortSignal,
    priority: "foreground" | "background" = "foreground"
  ): Promise<ToolRouteLearningResult> {
    if (isNativeUnlearningAction(outcome)) return { processed: false, applied: false, duplicate: false, ready: false, steps: 0,
      reason: "Unlearning requests and private verification evidence are excluded from automatic result learning." };
    return withBrainWrite(this.repository, brainId, async () => {
      if (priority === "background" && this.nativeUnlearningSourcePauses.has(brainId))
        throw new Error("Automatic route learning waits for the selected brain's unlearning source boundary.");
      if (!/^[0-9a-f]{8}-[0-9a-f-]{27,}$/i.test(outcome.eventId)) {
        throw new Error("The confirmed tool event ID is invalid.");
      }
      if (outcome.chatTurnId !== undefined && (typeof outcome.chatTurnId !== "string" ||
          !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(outcome.chatTurnId))) throw new Error("The confirmed tool-route turn is invalid.");
      const utterance = outcome.utterance.replace(/\0/g, "").trim();
      const toolId = outcome.toolId.trim();
      const action = outcome.action.trim();
      const typedArguments = outcome.arguments ?? {};
      if (!utterance || !toolId || !action || toolId.length > 240 || action.length > 120) {
        throw new Error("A confirmed user utterance and tool route are required for learning.");
      }
      if (
        typeof typedArguments !== "object" ||
        typedArguments === null ||
        Array.isArray(typedArguments)
      ) {
        throw new Error("Confirmed tool arguments must be a typed object.");
      }
      if (priority === "background" && !this.ownsCompletedActionLearning(brainId)) throw new Error("Tool-route evidence remains dormant for this identity.");
      await this.preflightStart(brainId, { selectActiveRuntime: priority !== "background" });
      signal?.throwIfAborted();
      const worker = await this.engine.request<{
        brainId?: string;
        routeLearning?: ToolRouteLearningResult;
        metrics?: unknown;
      }>(
        "learn_tool_route_outcome",
        {
          brainId,
          storagePath: this.repository.brainDirectory(brainId),
          eventId: outcome.eventId,
          ...(outcome.chatTurnId ? { chatTurnId: outcome.chatTurnId } : {}),
          utterance,
          toolId,
          action,
          arguments: typedArguments,
          outcome: "success"
        },
        priority === "background" ? ENGINE_REQUEST_NO_DEADLINE : 120_000,
        signal,
        priority
      );
      const learned = worker.routeLearning;
      if (
        worker.brainId !== brainId ||
        !learned ||
        typeof learned.processed !== "boolean" ||
        typeof learned.applied !== "boolean" ||
        typeof learned.duplicate !== "boolean" ||
        typeof learned.ready !== "boolean" ||
        typeof learned.steps !== "number" ||
        !Number.isFinite(learned.steps)
      ) {
        throw new Error("The neural worker returned an invalid tool-route learning receipt.");
      }
      if (learned.applied) {
        const brain = await this.repository.get(brainId);
        synchronizeWorkerSummary(brain, worker);
        brain.journal = [
          ...(brain.journal ?? []),
          {
            id: randomUUID(),
            createdAt: new Date().toISOString(),
            kind: "learning",
            summary: "A confirmed host tool outcome trained the neural route head.",
            detail: `eventId=${outcome.eventId}; tool=${toolId}; action=${action}; steps=${learned.steps}; hiddenPrompt=false`
          }
        ];
        await this.repository.save(brain);
      }
      return learned;
    });
  }

  async learnStructuredExperience(
    brainId: string,
    experience: StructuredNeuralExperience,
    signal?: AbortSignal
  ): Promise<IngestResult> {
    return withBrainWrite(this.repository, brainId, () =>
      this.learnStructuredExperienceUnlocked(brainId, experience, signal), signal
    );
  }

  /** Explicit teacher-job learning of verified assets by this same native brain. */
  async learnTeacherMediaExperience(brainId: string, input: { lesson: ApiTeacherMediaLesson; prompt: string },
    signal?: AbortSignal): Promise<IngestResult & { mediaCoverage: ApiTeacherMediaCoverage }> {
    const lesson = validateApiTeacherMediaLesson(input.lesson, input.prompt);
    return withBrainWrite(this.repository, brainId, async () => {
      await this.preflightStart(brainId); signal?.throwIfAborted();
      const directory = this.repository.brainDirectory(brainId);
      for (const [path, expected] of apiTeacherMediaFiles(lesson, input.prompt)) {
        await verifyApiTeacherMediaFile(directory, path, expected, { signal,
          admitMetadata: (bytes, purpose) => this.repository.admitMetadataTransfer(bytes, purpose) });
      }
      const transactionKey = sha256(`api-teacher-media\0${brainId}\0${lesson.deliveryId}\0${lesson.manifestSha256}`);
      const worker = await this.engine.request<WorkerIngestResult>("ingest", {
        brainId, path: join(directory, ...lesson.manifestPath.split("/")), kind: "jsonl", policy: "pretrain",
        name: `Teacher lesson ${lesson.deliveryId}`, contentHash: lesson.manifestSha256,
        transactionKey, idempotencyKey: transactionKey, storagePath: directory
      }, ENGINE_REQUEST_NO_DEADLINE, signal);
      // The native ACK is already durable. A late Stop must not erase it and
      // make this successful transaction look eligible for blind replay.
      const native = worker.source?.media_coverage, byModality = objectRecord(native?.byModality);
      const expected = new Map<ApiTeacherMediaKind, number>();
      for (const part of lesson.parts) if (part.type !== "text") expected.set(part.type, (expected.get(part.type) ?? 0) + 1);
      if (worker.transactionKey !== transactionKey || worker.source?.content_hash !== lesson.manifestSha256 || worker.source?.modality_trained !== true || native?.complete !== true ||
          worker.source?.coverage?.complete !== true || !byModality || Number(native.failedRecords) !== 0)
        throw new Error("Teacher media native ACK did not prove the exact complete transaction and asset coverage.");
      const counted: ApiTeacherMediaCoverage["byModality"] = {};
      for (const [kind, records] of expected) {
        const row = objectRecord(byModality[kind]);
        if (!row || row.complete !== true || row.records !== records || row.trainedRecords !== records || row.failedRecords !== 0 ||
            !Number.isSafeInteger(row.windows) || Number(row.windows) < records ||
            !Number.isSafeInteger(row.processedUnits) || Number(row.processedUnits) < records)
          throw new Error(`Teacher ${kind} assets have no complete native modality learning receipt.`);
        counted[kind] = { records: Number(row.records), windows: Number(row.windows), processedUnits: Number(row.processedUnits), complete: true };
      }
      const mediaCoverage = checkedApiTeacherMediaCoverage({ complete: true, manifestSha256: lesson.manifestSha256, byModality: counted }, lesson);
      let brain = await this.repository.get(brainId); synchronizeWorkerSummary(brain, worker);
      const prior = await this.repository.trainingSourceByContentHash(brainId, lesson.manifestSha256);
      const source: TrainingSource = prior ?? {
        id: randomUUID(), name: `${lesson.provider}:${lesson.model} media lesson`, kind: "json", bytes: apiTeacherMediaFiles(lesson, input.prompt).get(lesson.manifestPath)!.bytes,
        contentHash: lesson.manifestSha256, policy: "pretrain", importedAt: new Date().toISOString(), rawTextRetained: false,
        learnedIdeas: coverageCount(worker.source?.learned_ideas, 0), learnedConcepts: coverageCount(worker.source?.learned_concepts, 0),
        learnedSynapses: coverageCount(worker.source?.synaptic_update_events ?? worker.source?.plasticity_events, 0),
        learnedParameterSteps: coverageCount(worker.source?.parameter_update_steps, 0), parametersChanged: workerParametersChanged(worker),
        license: "User-authorized API media lesson", provenanceUrl: lesson.sourceEndpoint
      };
      if (!prior) brain.trainingSources.push(source);
      brain.journal = [...(brain.journal ?? []), { id: randomUUID(), createdAt: new Date().toISOString(), kind: "learning",
        summary: `Learned verified ${[...expected.keys()].join("/")} teacher assets.`, detail: `delivery=${lesson.deliveryId}; manifest=${lesson.manifestSha256}; hiddenPrompt=false` }];
      brain = await this.repository.save(brain);
      return { brain, source, mediaCoverage, warnings: worker.source?.warnings ?? [] };
    }, signal);
  }

  /** Explicit short-fact command. One native commit owns both exact current
   * context and ordinary weight learning; no synthetic chat turn or Load. */
  async teachFact(value: TeachFactRequest): Promise<TeachFactResult> {
    const request = normalizeTeachFactRequest(value);
    this.requireInstanceLoaded(request.brainId);
    return withBrainWrite(this.repository, request.brainId, async () => {
      this.requireInstanceLoaded(request.brainId);
      if (this.pendingChatOutputs.has(request.brainId)) throw new Error("Finish or recover the retained reply before teaching a fact. Your fact can be retried afterward.");
      const connected = await this.repository.readConnectedMiniForImageIngest(request.brainId);
      let brain = connected ?? await this.repository.get(request.brainId);
      if (brain.readiness.state !== "ready") throw new Error("Finish initial learning before using Teach.");
      if (connected) {
        const { brainId } = request;
        const prior = await this.repository.projectConnectedMiniTeachFact(connected, request);
        if ("result" in prior) return prior.result;
        const resources = this.sharedResources, workerPid = this.engine.pidForBrain(brainId), epoch = resources?.activeRuntimeEpoch(brainId);
        if (!resources || workerPid === undefined || epoch === undefined)
          throw new Error("Connected Mini Teach needs its current loaded Worker and existing RAM selection.");
        const requireOwner = (): void => {
          this.requireInstanceLoaded(brainId);
          resources.requireSynchronized();
          if (this.engine.pidForBrain(brainId) !== workerPid || resources.activeRuntimeEpoch(brainId) !== epoch ||
              this.pendingChatOutputs.has(brainId) || this.pendingChatOutputExpectations.has(brainId) ||
              [...this.liveChatTurns.values()].some(turn => turn.brainId === brainId && turn.checkpointAgentOutputs?.size))
            throw new Error("Connected Mini Teach lost its loaded owner or waits for retained output.");
          prior.requireUnchanged();
        };
        await resources.refreshPendingRuntimeSelections(); requireOwner();
        const worker = objectRecord(await this.engine.teachFact({ ...request, storagePath: this.repository.brainDirectory(brainId) }, undefined, requireOwner));
        const rootSha256 = worker?.selectedRootSha256;
        if (worker?.brainId !== brainId || worker.committed !== true || typeof rootSha256 !== "string" || !/^[a-f0-9]{64}$/.test(rootSha256))
          throw new Error("Connected Mini Teach returned no matching selected native commit.");
        const receipt = checkedTeachFactReceipt(worker.teachFactReceipt, request);
        const projected = await this.repository.projectConnectedMiniTeachFact(connected, request, { rootSha256, receipt });
        if (!("result" in projected)) throw new Error("Connected Mini Teach lost its selected proof before host projection.");
        return projected.result;
      }
      const worker = await this.engine.teachFact({ ...request, storagePath: this.repository.brainDirectory(request.brainId) },
        undefined, () => this.requireInstanceLoaded(request.brainId)) as WorkerIngestResult & { teachFactReceipt?: unknown };
      const receipt = checkedTeachFactReceipt(worker.teachFactReceipt, request);
      // The native commit already happened. Persist its host receipt even if
      // the originating UI closes; replay of the same request must not learn twice.
      brain = await this.repository.get(request.brainId);
      synchronizeWorkerSummary(brain, worker);
      const sourceId = `teach-${sha256(`${request.brainId}\0${request.requestId}`).slice(0, 48)}`;
      if (!brain.trainingSources.some(source => source.id === sourceId)) {
        const source: TrainingSource = { id: sourceId, name: "Taught fact", kind: "text",
          bytes: Buffer.byteLength(request.text, "utf8"), contentHash: receipt.contentSha256, rawTextRetained: false,
          importedAt: new Date().toISOString(), learnedIdeas: coverageCount(worker.source?.learned_ideas, 0),
          learnedConcepts: coverageCount(worker.source?.learned_concepts, 0),
          learnedSynapses: coverageCount(worker.source?.synaptic_update_events ?? worker.source?.plasticity_events, 0),
          learnedParameterSteps: receipt.learning.parameterSteps, parametersChanged: workerParametersChanged(worker) };
        brain.trainingSources.push(source);
        brain.journal = [...(brain.journal ?? []), { id: sourceId, createdAt: source.importedAt, kind: "learning",
          summary: "Taught a short fact into current context and neural weights.",
          detail: `requestId=${request.requestId}; contentHash=${receipt.contentSha256}; characters=${receipt.characters}; tokens=${receipt.tokenCount}` }];
      }
      brain = await this.repository.save(brain);
      return { brain, receipt };
    });
  }

  /**
   * Trusted background integration learning for an identity that is already
   * Load'ed. The second lifecycle check runs under the neural writer so an
   * unload race cannot turn catalog work into an implicit Load/spawn.
   */
  async learnLoadedStructuredExperience(
    brainId: string,
    experience: StructuredNeuralExperience,
    signal?: AbortSignal,
    beforeAdmission?: () => Promise<void>,
    options?: { policy: "encode" }
  ): Promise<IngestResult> {
    this.requireInstanceLoaded(brainId);
    return withBrainWrite(this.repository, brainId, async () => {
      this.requireInstanceLoaded(brainId);
      signal?.throwIfAborted();
      await beforeAdmission?.();
      signal?.throwIfAborted(); this.requireInstanceLoaded(brainId);
      return this.learnStructuredExperienceUnlocked(brainId, experience, signal, { loadedOnly: true, beforeAdmission, policy: options?.policy });
    }, signal);
  }

  private async learnStructuredExperienceUnlocked(
    brainId: string,
    experience: StructuredNeuralExperience,
    signal?: AbortSignal,
    admission?: { loadedOnly: true; beforeAdmission?: () => Promise<void>; policy?: "encode" }
  ): Promise<IngestResult> {
    if (admission?.loadedOnly) this.requireInstanceLoaded(brainId);
    else await this.preflightStart(brainId);
    signal?.throwIfAborted();
    const policy = admission?.policy ?? "pretrain";
    const content = experience.content.replace(/\0/g, "").trim();
    if (!content || (policy !== "encode" && Buffer.byteLength(content) > 64 * 1024 * 1024)) {
      throw new Error("Structured neural experience is empty or too large for one transaction.");
    }
    const contentHash = sha256(content);
    let brain = await this.repository.get(brainId);
    const duplicate = await this.repository.trainingSourceByContentHash(
      brainId,
      contentHash
    );
    if (duplicate) {
      return {
        brain,
        source: duplicate,
        warnings: ["This neural experience was already learned."]
      };
    }
    if (admission?.loadedOnly) {
      await admission.beforeAdmission?.();
      signal?.throwIfAborted(); this.requireInstanceLoaded(brainId);
    }
    const worker = await this.engine.request<WorkerIngestResult>(
      "ingest",
      {
        brainId,
        text: content,
        name: experience.name.slice(0, 500),
        kind: "text",
        policy,
        contentHash,
        storagePath: this.repository.brainDirectory(brainId)
      },
      86_400_000,
      signal
    );
    // A loaded-only integration's genuine native ACK is already committed.
    // A late Stop must not erase its host receipt or cause replay next time.
    if (!admission?.loadedOnly) signal?.throwIfAborted();
    synchronizeWorkerSummary(brain, worker);
    const source: TrainingSource = {
      id: randomUUID(),
      name: experience.name.replace(/\0/g, "").slice(0, 500),
      kind: "text",
      bytes: Buffer.byteLength(content),
      learnedIdeas: coverageCount(worker.source?.learned_ideas, 0),
      learnedConcepts: coverageCount(worker.source?.learned_concepts, 0),
      learnedSynapses: coverageCount(
        worker.source?.synaptic_update_events ?? worker.source?.plasticity_events,
        0
      ),
      learnedParameterSteps: coverageCount(worker.source?.parameter_update_steps, 0),
      parametersChanged: workerParametersChanged(worker),
      importedAt: new Date().toISOString(),
      rawTextRetained: false,
      contentHash,
      policy,
      provenanceUrl: experience.provenanceUrl,
      license: experience.license,
      licenseUrl: experience.licenseUrl
    };
    brain.trainingSources.push(source);
    brain.journal = [
      ...(brain.journal ?? []),
      {
        id: randomUUID(),
        createdAt: source.importedAt,
        kind: "learning",
        summary: `Learned ${experience.sourceLabel.slice(0, 180)} into neural state.`,
        detail:
          `contentHash=${contentHash}; rawTextRetained=false; hiddenPrompt=false; ` +
          `ideas=${source.learnedIdeas}; synapses=${source.learnedSynapses}`
      }
    ];
    brain = await this.repository.save(brain);
    return { brain, source, warnings: worker.source?.warnings ?? [] };
  }

  async previewDataset(
    brainId: string,
    paths: string[],
    options: DatasetManifestCreateOptions = {}
  ): Promise<DatasetManifest> {
    await this.repository.get(brainId);
    return this.datasets.create(brainId, paths, options);
  }

  async ingestManifest(
    brainId: string,
    manifestId: string,
    policy: PersistedDataIngestionPolicy = "encode",
    cancelled: () => boolean = () => false,
    progress: (
      value: number,
      message: string,
      detail?: IngestProgressDetail
    ) => void = () => undefined,
    collectResults = true,
    requestedEpochs?: number,
    replayFirstEpoch = true,
    jobId = "",
    signal?: AbortSignal,
    connectedMiniRepersonalization?: Readonly<{ brainId: string; manifestId: string }>,
    repeatConnectedMini = false,
    guidedBasicMemory = false
  ): Promise<{
    manifest: DatasetManifest;
    coverage: TrainingCoverage;
    results: IngestResult[];
    paused: boolean;
    pauseReason?: string;
  }> {
    const manifest = await this.datasets.manifest(brainId, manifestId);
    const initialProgress = await this.datasets.progress(brainId, manifestId);
    if (
      policy === "consolidate" &&
      initialProgress.lastEntryReceipt?.policy !== "consolidate"
    ) {
      throw new Error(
        "The legacy consolidate policy can resume only an exact persisted legacy receipt."
      );
    }
    const cursor = structuredClone(initialProgress.cursor);
    const coverage = structuredClone(initialProgress.coverage);
    let progressGeneration = initialProgress.generation;
    let lastEntryReceipt = initialProgress.lastEntryReceipt;
    const persistProgress = async (
      receipt: DatasetEntryReceipt | undefined = lastEntryReceipt
    ): Promise<void> => {
      const committed = await this.datasets.saveProgress(
        brainId,
        cursor,
        coverage,
        receipt,
        progressGeneration
      );
      progressGeneration = committed.generation;
      lastEntryReceipt = committed.lastEntryReceipt;
    };
    const completedEpochs =
      coverage.completedEpochs ??
      (cursor.state === "complete" && coverage.complete ? 1 : 0);
    cursor.currentEpoch = Math.max(
      completedEpochs,
      Math.round(cursor.currentEpoch ?? completedEpochs)
    );
    const connectedImageDataset = Boolean(await this.repository.readConnectedMiniForImageIngest(brainId, signal));
    let requestedPasses = requestedEpochs ?? 1;
    if (repeatConnectedMini) {
      const pristine = cursor.state === "ready" && cursor.currentEpoch === 0 && completedEpochs === 0 &&
        cursor.nextEntry === 0 && cursor.nextRecord === 0 && cursor.processedFiles === 0 && !lastEntryReceipt;
      const settled = cursor.state === "complete" && coverage.complete && completedEpochs > 0 &&
        cursor.currentEpoch === completedEpochs && cursor.nextEntry === 0 && cursor.nextRecord === 0 &&
        coverage.rejectedFiles === 0 && coverage.processedBytes === coverage.discoveredBytes &&
        lastEntryReceipt?.policy === "encode" && lastEntryReceipt.epoch === completedEpochs - 1 &&
        lastEntryReceipt.entryIndex === manifest.discoveredFiles - 1 && lastEntryReceipt.outcome !== "rejected";
      if (!connectedImageDataset || connectedMiniRepersonalization || replayFirstEpoch || policy !== "encode" ||
          manifest.brainId !== brainId || manifest.continuationIdentity || manifest.portableSources ||
          !Number.isSafeInteger(requestedPasses) || requestedPasses < 1 || (!pristine && !settled)) {
        throw new Error("Connected Mini replay needs a finished or unstarted original Encode traversal. Resume the selected pass before replaying.");
      }
      // Never reset the selected generation or discard the prior native
      // per-file proofs. New epoch keys retain the original whole-file chain.
      requestedPasses += completedEpochs;
    }
    const targetEpochs = Math.max(
      1,
      Math.round(
        Math.max(
          requestedPasses,
          cursor.requestedEpochs ?? 1,
          coverage.requestedEpochs ?? 1
        )
      )
    );
    const profileDuplicateSkip = connectedMiniRepersonalization !== undefined;
    if (profileDuplicateSkip && (!connectedMiniRepersonalization || Object.keys(connectedMiniRepersonalization).length !== 2 ||
        !connectedImageDataset || connectedMiniRepersonalization.brainId !== brainId ||
        connectedMiniRepersonalization.manifestId !== manifest.id || manifest.brainId !== brainId || policy !== "encode" ||
        targetEpochs !== 1 || replayFirstEpoch || manifest.portableSources || manifest.continuationIdentity)) {
      throw new Error("Connected Mini re-personalization requires its exact original single-pass Encode manifest without replay.");
    }
    if (connectedImageDataset && (policy !== "encode" || cursor.nextRecord > 0 ||
        ![targetEpochs, cursor.currentEpoch, manifest.discoveredFiles * targetEpochs, manifest.discoveredBytes * targetEpochs].every(Number.isSafeInteger)))
      throw new Error("Connected Mini Encode requires whole-file passes and an exact saved epoch cursor; no native ingestion was sent.");
    cursor.requestedEpochs = targetEpochs;
    coverage.requestedEpochs = targetEpochs;
    coverage.completedEpochs = completedEpochs;
    coverage.discoveredFiles = manifest.discoveredFiles * targetEpochs;
    coverage.discoveredBytes = manifest.discoveredBytes * targetEpochs;
    coverage.complete =
      cursor.currentEpoch >= targetEpochs &&
      hasCompleteTraversal(coverage);
    const committedManifestProgress = (): number => {
      if (coverage.complete && cursor.state === "complete") return 1;
      const visited = coverage.discoveredBytes > 0
        ? coverage.processedBytes / coverage.discoveredBytes
        : cursor.processedFiles / Math.max(1, coverage.discoveredFiles);
      // 100% is a durable-state assertion, not a rendering convenience. Keep
      // every in-flight or merely file-complete update below it until the final
      // epoch cursor and coverage are committed together.
      return Math.min(0.99, Math.max(0, visited));
    };
    let lastReportedProgress = committedManifestProgress();
    const reportProgress = (
      value: number,
      message: string,
      detail?: IngestProgressDetail
    ): void => {
      const durableComplete =
        coverage.complete && cursor.state === "complete" && value >= 1;
      const bounded = durableComplete
        ? 1
        : Math.min(0.99, Math.max(0, value));
      // Worker phases can report a lower local percentage after a checkpoint or
      // parser phase transition. A whole-manifest display must never move
      // backwards or reinterpret entry-local progress as a new denominator.
      lastReportedProgress = Math.max(lastReportedProgress, bounded);
      progress(lastReportedProgress, message, detail);
    };
    if (cursor.state === "complete" && coverage.complete) {
      return { manifest, coverage, results: [], paused: false };
    }
    cursor.state = "running";
    if (cursor.nextEntry >= manifest.discoveredFiles) cursor.nextEntry = 0;
    await persistProgress();
    const results: IngestResult[] = [];
    while ((cursor.currentEpoch ?? 0) < targetEpochs) {
      for await (const entry of this.datasets.entries(
        brainId,
        manifestId,
        cursor.nextEntry
      )) {
        if (cancelled()) {
          cursor.state = "paused";
          await persistProgress();
          return { manifest, coverage, results, paused: true };
        }
        const entryContentHash =
          entry.contentSha256 ?? sha256(`rejected\0${entry.path}\0${entry.rejection ?? ""}`);
        const transactionKey = datasetTransactionKey(
          manifest.continuationIdentity?.manifestId ?? manifestId,
          entry.index,
          cursor.currentEpoch ?? 0,
          entryContentHash,
          policy,
          cursor.runId
        );
        try {
          if (!connectedImageDataset) await assertManifestEntryStable(entry);
          const globalizeCoverage = (
            entryCoverage: TrainingCoverage
          ): TrainingCoverage => ({
            ...coverage,
            discoveredRecords:
              coverage.discoveredRecords + entryCoverage.discoveredRecords,
            processedRecords:
              coverage.processedRecords + entryCoverage.processedRecords,
            rejectedRecords:
              coverage.rejectedRecords + entryCoverage.rejectedRecords,
            processedBytes:
              coverage.processedBytes +
              Math.min(entry.bytes, entryCoverage.processedBytes),
            shards: coverage.shards + entryCoverage.shards,
            complete: false,
            updatedAt: new Date().toISOString()
          });
          const resumeBoundary = cursor.nextRecord;
          const durableBaseline = await durableIngestionBaseline(
            this.repository.brainDirectory(brainId),
            brainId,
            manifestId,
            entry,
            entryContentHash,
            policy,
            cursor.currentEpoch ?? 0,
            resumeBoundary
          );
          const baselineCoverage = durableBaseline
            ? globalizeCoverage(durableBaseline.coverage)
            : undefined;
          const baselineRecordsCompleted =
            coverage.processedRecords +
            coverage.rejectedRecords +
            resumeBoundary;
          let resumeRateBaselinePending = resumeBoundary > 0;
          if (resumeRateBaselinePending) {
            reportProgress(
              lastReportedProgress,
              `Resuming from durable record ${resumeBoundary.toLocaleString()}`,
              {
                ...(baselineCoverage ? { coverage: baselineCoverage } : {}),
                recordsCompleted: baselineRecordsCompleted,
                currentRecord: resumeBoundary,
                committedRecords: resumeBoundary,
                checkpointCommitted: true,
                scopeId: transactionKey,
                physicalSourceBytesComparable: false,
                rateBaseline: true,
                traversalMeasured: false,
                ...(durableBaseline ? { durableBaseline: true } : {})
              }
            );
          }
          const completed = await this.ingestOnePath(
            brainId,
            manifest,
            entry,
            policy,
            cursor.currentEpoch ?? 0,
            replayFirstEpoch,
            jobId,
            transactionKey,
            cursor.runId,
            lastEntryReceipt?.transactionKey === transactionKey
              ? lastEntryReceipt
              : undefined,
            async (receipt) => {
              await persistProgress(receipt);
            },
            async (entryProgress, workerMessage, eventData) => {
              const local = Math.min(0.99, Math.max(0, entryProgress));
              const overall = coverage.discoveredBytes > 0
                ? (coverage.processedBytes + entry.bytes * local) / coverage.discoveredBytes
                : (cursor.processedFiles + local) / Math.max(1, coverage.discoveredFiles);
              const eventRecord = objectRecord(eventData);
              const datasetProgress = objectRecord(eventRecord?.datasetProgress);
              const checkpoint = objectRecord(eventRecord?.checkpoint);
              // A live progress sample normally carries datasetProgress.coverage.
              // On recovery, the durable checkpoint snapshot is the authority
              // until the outer manifest coverage advances at file completion.
              const checkpointCoverage = objectRecord(checkpoint?.coverageAtCommit);
              const workerCoverageRaw =
                objectRecord(datasetProgress?.coverage) ?? checkpointCoverage;
              const liveWorkerCoverage = workerCoverageRaw
                ? normalizeWorkerTrainingCoverage(
                    workerCoverageRaw as WorkerTrainingCoverage,
                    entry.bytes
                  )
                : undefined;
              const liveCoverage = liveWorkerCoverage
                ? globalizeCoverage(liveWorkerCoverage)
                : undefined;
              const currentRecord = coverageCount(
                datasetProgress?.currentRecord ?? checkpoint?.committedRecords
              );
              const committedRecords = coverageCount(
                datasetProgress?.committedRecords ?? checkpoint?.committedRecords
              );
              const foundation = foundationTelemetrySample(
                eventRecord?.foundationConsolidation
              );
              const resourceReadings = trainingResourceReadings(
                eventRecord?.resourceReadings
              );
              const checkpointCommitted =
                datasetProgress?.checkpointCommitted === true ||
                checkpointCoverage !== undefined;
              const expectedRecords =
                typeof datasetProgress?.expectedRecords === "number"
                  ? coverageCount(datasetProgress.expectedRecords)
                  : undefined;
              const globalRecordsTotalCandidate = expectedRecords === undefined
                ? undefined
                : expectedRecords * targetEpochs;
              const recordsTotal =
                manifest.discoveredFiles === 1 &&
                datasetProgress?.recordTotalKnown === true &&
                Number.isSafeInteger(globalRecordsTotalCandidate)
                  ? globalRecordsTotalCandidate
                  : undefined;
              const classifiedRecords = liveCoverage
                ? liveCoverage.processedRecords + liveCoverage.rejectedRecords
                : 0;
              const rateBaseline =
                resumeRateBaselinePending &&
                (currentRecord > resumeBoundary ||
                  classifiedRecords > baselineRecordsCompleted);
              reportProgress(
                Math.min(0.99, Math.max(0, overall)),
                `Epoch ${(cursor.currentEpoch ?? 0) + 1}/${targetEpochs} · ` +
                  `source visit ${cursor.processedFiles + 1}/${coverage.discoveredFiles} · ` +
                  workerMessage,
                {
                  ...(liveCoverage ? { coverage: liveCoverage } : {}),
                  ...(liveCoverage
                    ? { recordsCompleted: classifiedRecords }
                    : {}),
                  ...(recordsTotal !== undefined ? { recordsTotal } : {}),
                  currentRecord,
                  committedRecords,
                  ...(expectedRecords !== undefined
                    ? { expectedRecords }
                    : {}),
                  recordTotalKnown: datasetProgress?.recordTotalKnown === true,
                  checkpointCommitted,
                  scopeId: transactionKey,
                  physicalSourceBytesComparable:
                    datasetProgress?.physicalSourceBytesComparable === true,
                  traversalMeasured: datasetProgress !== undefined,
                  ...(rateBaseline ? { rateBaseline: true } : {}),
                  ...(foundation ? { foundation } : {}),
                  ...(resourceReadings ? { resourceReadings } : {})
                }
              );
              if (rateBaseline) resumeRateBaselinePending = false;
              if (
                checkpointCommitted &&
                committedRecords > cursor.nextRecord
              ) {
                cursor.nextRecord = committedRecords;
                await persistProgress();
              }
            },
            signal,
            profileDuplicateSkip,
            guidedBasicMemory
          );
          const result = completed.result;
          lastEntryReceipt = completed.receipt;
          if (result.coverage && !result.coverage.complete) {
            throw new Error(
              `Worker traversal incomplete for ${entry.path}: ` +
                `${result.coverage.processedRecords} processed + ` +
                `${result.coverage.rejectedRecords} rejected of ` +
                `${result.coverage.discoveredRecords} discovered records`
            );
          }
          result.manifestId = manifestId;
          if (collectResults) results.push(result);
          const workerCoverage = result.coverage;
          const wholeSourceRejected = Boolean(
            workerCoverage &&
              workerCoverage.discoveredFiles > 0 &&
              workerCoverage.processedFiles === 0 &&
              workerCoverage.rejectedFiles === workerCoverage.discoveredFiles
          );
          if (wholeSourceRejected) coverage.rejectedFiles += 1;
          else coverage.processedFiles += 1;
          coverage.discoveredRecords += workerCoverage?.discoveredRecords ?? 1;
          coverage.processedRecords += workerCoverage?.processedRecords ?? 1;
          coverage.rejectedRecords += workerCoverage?.rejectedRecords ?? 0;
          coverage.shards += workerCoverage?.shards ?? 0;
          for (const [kind, count] of Object.entries(workerCoverage?.modalityCounts ?? {})) {
            if (typeof count !== "number") continue;
            const format = kind as keyof typeof coverage.modalityCounts;
            coverage.modalityCounts[format] =
              (coverage.modalityCounts[format] ?? 0) + count;
          }
          let representedWorkerErrors = 0;
          for (const workerError of workerCoverage?.errors ?? []) {
            representedWorkerErrors += Math.max(1, Math.round(workerError.count ?? 1));
            await this.datasets.recordError(brainId, coverage, {
              source: workerError.source || entry.path,
              message: workerError.message,
              ...(workerError.count && workerError.count !== 1
                ? { count: workerError.count }
                : {})
            });
          }
          const unrepresentedWorkerErrors = Math.max(
            0,
            (workerCoverage?.errorCount ?? representedWorkerErrors) - representedWorkerErrors
          );
          if (unrepresentedWorkerErrors > 0) {
            await this.datasets.recordError(brainId, coverage, {
              source: entry.path,
              message: "Additional equivalent worker rejections; see the exhaustive counters.",
              count: unrepresentedWorkerErrors
            });
          }
          coverage.errorsTruncated =
            coverage.errorsTruncated === true || workerCoverage?.errorsTruncated === true;
        } catch (error) {
          if (cancelled()) {
            cursor.state = "paused";
            await persistProgress();
            return { manifest, coverage, results, paused: true };
          }
          const message = error instanceof Error ? error.message : String(error);
          // A format-9 source may already have irreversibly committed its
          // native trace. Never reclassify its entry or advance it as rejected
          // before the selected receipt can settle.
          const permanentInputFailure = !connectedImageDataset && (
            (error instanceof Error &&
              "code" in error &&
              (error as NodeJS.ErrnoException).code === "ENOENT") ||
            /is not a regular file|ingestion content hash mismatch|dataset manifest entry rejected|dataset source changed since the manifest was committed/i.test(
              message
            ));
          if (!permanentInputFailure) {
            // Neural, resource, worker, and training failures are resumable. Do
            // not advance the manifest cursor or misreport them as invalid data.
            cursor.state = "paused";
            await persistProgress();
            const pauseReason =
              `Paused before ${entry.path}: ${message}`;
            reportProgress(
              committedManifestProgress(),
              pauseReason
            );
            return { manifest, coverage, results, paused: true, pauseReason };
          }
          coverage.rejectedFiles += 1;
          coverage.discoveredRecords += 1;
          coverage.rejectedRecords += 1;
          await this.datasets.recordError(brainId, coverage, {
            source: entry.path,
            message
          });
          lastEntryReceipt = {
            schemaVersion: 1,
            manifestId,
            ...(manifest.continuationIdentity ? { continuationManifestId: manifest.continuationIdentity.manifestId } : {}),
            ...(cursor.runId ? { runId: cursor.runId } : {}),
            manifestHash: manifest.manifestHash,
            transactionKey,
            entryIndex: entry.index,
            epoch: cursor.currentEpoch ?? 0,
            contentHash: entryContentHash,
            policy,
            outcome: "rejected",
            completedAt: new Date().toISOString()
          };
        }
        coverage.processedBytes += entry.bytes;
        cursor.nextEntry = entry.index + 1;
        cursor.nextRecord = 0;
        cursor.processedFiles = coverage.processedFiles + coverage.rejectedFiles;
        cursor.processedRecords = coverage.processedRecords;
        cursor.processedBytes = coverage.processedBytes;
        await persistProgress();
        reportProgress(
          committedManifestProgress(),
          profileDuplicateSkip && lastEntryReceipt?.workerDuplicate === true
            ? `Skipped unchanged ${basename(entry.path)}; its selected native Encode is already recorded.`
            : `Epoch ${(cursor.currentEpoch ?? 0) + 1}/${targetEpochs}: learned ${
            cursor.processedFiles
          } of ${coverage.discoveredFiles} file visits`,
          {
            coverage: structuredClone(coverage),
            traversalMeasured: true
          }
        );
      }
      cursor.currentEpoch = (cursor.currentEpoch ?? 0) + 1;
      coverage.completedEpochs = cursor.currentEpoch;
      cursor.nextEntry = 0;
      cursor.nextRecord = 0;
      coverage.complete =
        (cursor.currentEpoch ?? 0) >= targetEpochs && hasCompleteTraversal(coverage);
      cursor.state = coverage.complete ? "complete" : "running";
      await persistProgress();
    }
    coverage.complete =
      (cursor.currentEpoch ?? 0) >= targetEpochs &&
      hasCompleteTraversal(coverage);
    cursor.state = coverage.complete ? "complete" : "failed";
    await persistProgress();
    if (coverage.complete) {
      reportProgress(
        1,
        `Whole-dataset learning complete: ${coverage.processedRecords} processed and ` +
          `${coverage.rejectedRecords} rejected records across ${targetEpochs} epoch` +
          `${targetEpochs === 1 ? "" : "s"}`,
        {
          coverage: structuredClone(coverage),
          traversalMeasured: true
        }
      );
    }
    return { manifest, coverage, results, paused: false };
  }

  private async ingestOnePath(
    brainId: string,
    manifest: DatasetManifest,
    entry: DatasetManifestEntry,
    policy: PersistedDataIngestionPolicy,
    epoch = 0,
    forceReplay = false,
    jobId = "",
    transactionKey: string,
    runId: string | undefined,
    completedReceipt?: DatasetEntryReceipt,
    onWorkerCompleted: (receipt: DatasetEntryReceipt) => Promise<void> = async () =>
      undefined,
    onWorkerProgress: (
      value: number,
      message: string,
      data?: unknown
    ) => void | Promise<void> = () => undefined,
    signal?: AbortSignal,
    connectedMiniRepersonalization = false,
    guidedBasicMemory = false
  ): Promise<{ result: IngestResult; receipt: DatasetEntryReceipt }> {
    if (entry.pluginFormat && await this.repository.readConnectedMiniForImageIngest(brainId, signal)) {
      const alias = connectedMiniDatasetParserAlias(entry), media = connectedMiniDatasetMediaBinding(entry);
      if (!alias && !media && (entry.format !== "jsonl" || entry.pluginFormat.parserFormat !== "jsonl" || entry.pluginFormat.executable?.outputFormat !== "jsonl") ||
          policy !== "encode" || entry.rejection !== undefined || entry.sourcePath || entry.snapshotKind || entry.sourceRelocation ||
          manifest.continuationIdentity || manifest.portableSources)
        throw new Error("Connected Mini plugin Encode requires a supported reviewed parser on its original local manifest; no output was prepared.");
      if (completedReceipt) {
        if (media && completedReceipt.parserExecution && (completedReceipt.outcome === "no-assets" || completedReceipt.outcome === "learned")) {
          const execution = completedReceipt.parserExecution;
          return withBrainWrite(this.repository, brainId, async () => {
            const connected = await this.repository.readConnectedMiniForImageIngest(brainId, signal);
            if (!connected) throw new Error("Connected Mini parser recovery lost its original selected owner.");
            return completedReceipt.outcome === "no-assets"
              ? this.ingestConnectedMiniNoAssets(connected, manifest, entry, policy, epoch, transactionKey, runId,
                execution, completedReceipt, onWorkerCompleted, signal)
              : this.ingestConnectedMiniParserMedia(connected, manifest, entry, policy, epoch, forceReplay, jobId, transactionKey, runId,
                execution, undefined, completedReceipt, onWorkerCompleted, signal);
          }, signal);
        }
        // The existing native commit precedes this durable Desktop receipt.
        // Recovery validates both receipts; it must not rerun a plugin or need
        // the original/staged files after successful parser spool cleanup.
        if (completedReceipt.outcome !== "learned" || Boolean(completedReceipt.parserExecution) === Boolean(alias))
          throw new Error("Connected Mini parser recovery requires its original completed execution receipt.");
        const evidence = completedReceipt.parserExecution ? connectedMiniDatasetParserEvidence(entry, completedReceipt.parserExecution) : undefined;
        if (completedReceipt.parserBindingSha256 !== (evidence ?? alias)?.parserBindingSha256)
          throw new Error("Connected Mini parser recovery changed its original reviewed binding.");
        return withBrainWrite(this.repository, brainId, async () => {
          const connected = await this.repository.readConnectedMiniForImageIngest(brainId, signal);
          if (!connected) throw new Error("Connected Mini parser recovery lost its original selected owner.");
          const plugin = evidence ? { path: connectedMiniPreparedJsonlPath(this.repository.brainDirectory(brainId), transactionKey, evidence), evidence } : undefined;
          return this.ingestConnectedMiniFile(connected, manifest, entry, policy, epoch, forceReplay, jobId, transactionKey, runId,
            completedReceipt, onWorkerCompleted, signal, connectedMiniRepersonalization, undefined, plugin, alias);
        }, signal);
      }
      await this.repository.admitMetadataTransfer(64 * 1024, "Connected Mini original parser source hash window");
    }
    await assertPluginManifestSourceStable(entry, signal);
    const formatLease = entry.pluginFormat
      ? await this.pluginTrainingFormats?.acquireTrainingFormat(brainId, entry.pluginFormat, {
          path: entry.parserSourceName ?? entry.sourceRelocation?.originalPath ?? entry.sourcePath ?? entry.path, mediaType: entry.sourceMediaType?.value
        })
      : undefined;
    if (entry.pluginFormat && !formatLease) {
      throw new Error("This dataset needs its reviewed plugin training-format binding.");
    }
    const effectiveSignal = formatLease
      ? (signal ? AbortSignal.any([signal, formatLease.signal]) : formatLease.signal)
      : signal;
    let prepared: PluginPreparedTrainingSource | undefined;
    try {
      if (formatLease?.prepare) {
        if (!entry.contentSha256) throw new Error("Executable parser source has no committed manifest checksum.");
        prepared = await formatLease.prepare({ sourcePath: entry.path, sourceSha256: entry.contentSha256,
          sourceBytes: entry.bytes, transactionKey,
          ...(entry.sourceMediaType ? { inputMediaType: entry.sourceMediaType.value } : {}),
          workspaceRoot: join(this.repository.brainDirectory(brainId), "datasets"), signal: effectiveSignal,
          onProgress: (value, message, detail) => onWorkerProgress(value, message, { pluginParser: detail }) });
        if (prepared.provenance.inputMediaType !== entry.sourceMediaType?.value) throw new Error("Prepared parser MIME provenance differs from the exact selected source.");
      }
      await this.engine.claimForeground?.(brainId);
      const result = await withBrainWrite(this.repository, brainId, () =>
        this.ingestOnePathUnlocked(
          brainId,
          manifest,
          entry,
          policy,
          epoch,
          forceReplay,
          jobId,
          transactionKey,
          runId,
          completedReceipt,
          onWorkerCompleted,
          onWorkerProgress,
          prepared,
          effectiveSignal,
          connectedMiniRepersonalization,
          guidedBasicMemory
        ),
        effectiveSignal
      );
      await prepared?.cleanup().catch(() => undefined);
      return result;
    } finally {
      formatLease?.release();
    }
  }

  private async ingestOnePathUnlocked(
    brainId: string,
    manifest: DatasetManifest,
    entry: DatasetManifestEntry,
    policy: PersistedDataIngestionPolicy,
    epoch: number,
    forceReplay: boolean,
    jobId: string,
    transactionKey: string,
    runId: string | undefined,
    completedReceipt: DatasetEntryReceipt | undefined,
    onWorkerCompleted: (receipt: DatasetEntryReceipt) => Promise<void>,
    onWorkerProgress: (
      value: number,
      message: string,
      data?: unknown
    ) => void | Promise<void>,
    prepared: PluginPreparedTrainingSource | undefined,
    signal?: AbortSignal,
    connectedMiniRepersonalization = false,
    guidedBasicMemory = false
  ): Promise<{ result: IngestResult; receipt: DatasetEntryReceipt }> {
    const connected = await this.repository.readConnectedMiniForImageIngest(brainId, signal);
    if (connected) {
      if (prepared && "state" in prepared && prepared.state === "no-assets" && prepared.parserFormat === "archive") {
        return this.ingestConnectedMiniNoAssets(connected, manifest, entry, policy, epoch, transactionKey, runId,
          prepared.provenance, completedReceipt, onWorkerCompleted, signal);
      }
      if (prepared && "path" in prepared && prepared.parserFormat === "archive" && connectedMiniDatasetMediaBinding(entry)) {
        return this.ingestConnectedMiniParserMedia(connected, manifest, entry, policy, epoch, forceReplay, jobId, transactionKey, runId,
          prepared.provenance, prepared, completedReceipt, onWorkerCompleted, signal);
      }
      let plugin: { path: string; evidence: ConnectedMiniPreparedJsonl } | undefined;
      const alias = connectedMiniDatasetParserAlias(entry);
      if (alias && prepared) throw new Error("Connected Mini built-in alias cannot substitute a prepared source.");
      if (!alias && (entry.pluginFormat || prepared)) {
        if (!prepared || !("path" in prepared) || prepared.parserFormat !== "jsonl") {
          throw new Error("Connected Mini prepared JSON Lines requires a reviewed executable parser and an exact output receipt.");
        }
        const evidence = connectedMiniDatasetParserEvidence(entry, prepared.provenance);
        if (prepared.path !== connectedMiniPreparedJsonlPath(this.repository.brainDirectory(brainId), transactionKey, evidence) || prepared.path === entry.path)
          throw new Error("Connected Mini prepared JSON Lines must be its original transaction's owned parser output.");
        plugin = { path: prepared.path, evidence };
      }
      return this.ingestConnectedMiniFile(connected, manifest, entry, policy, epoch, forceReplay, jobId, transactionKey, runId,
        completedReceipt, onWorkerCompleted, signal, connectedMiniRepersonalization, undefined, plugin, alias);
    }
    const noAssets = prepared !== undefined && "state" in prepared && prepared.state === "no-assets";
    if (!noAssets) await this.preflightStart(brainId);
    let brain = await this.repository.get(brainId);
    if (brain.config.nativeArchitecture?.formatVersion === 9)
      throw new Error("Connected Mini still-image Encode awaits verified Desktop receipt projection. No native ingestion was sent.");
    const path = entry.path;
    const workerPath = prepared && "path" in prepared ? prepared.path : path;
    const fileInfo = await stat(path);
    if (!fileInfo.isFile()) throw new Error(`${path} is not a regular file.`);
    const contentHash = entry.contentSha256 ?? (await hashFile(path));
    const parserBindingSha256 = datasetParserBindingSha256(entry);
    const expectedTransactionKey = datasetTransactionKey(
      manifest.continuationIdentity?.manifestId ?? manifest.id,
      entry.index,
      epoch,
      contentHash,
      policy,
      runId
    );
    if (transactionKey !== expectedTransactionKey) {
      throw new Error("Dataset transaction identity does not match its manifest entry.");
    }
    const duplicate = await this.repository.trainingSourceByContentHash(
      brainId,
      contentHash,
      parserBindingSha256
    );
    const kind = trainingKind(path);
    const parserKind = datasetParserKind(entry);
    let receipt = completedReceipt;
    if (receipt) {
      if (
        receipt.manifestId !== manifest.id ||
        receipt.runId !== runId ||
        receipt.manifestHash !== manifest.manifestHash ||
        receipt.transactionKey !== transactionKey ||
        receipt.entryIndex !== entry.index ||
        receipt.epoch !== epoch ||
        receipt.contentHash !== contentHash ||
        receipt.parserBindingSha256 !== parserBindingSha256 ||
        !sameParserExecution(receipt.parserExecution, prepared?.provenance) ||
        receipt.policy !== policy ||
        receipt.outcome !== (noAssets ? "no-assets" : "learned") ||
        !receipt.sourceId
      ) {
        throw new Error("Completed dataset receipt does not match the requested transaction.");
      }
    } else if (noAssets) {
      const completedAt = new Date().toISOString();
      const coverage: TrainingCoverage = { schemaVersion: 1, manifestId: manifest.id, discoveredFiles: 1, processedFiles: 1,
        rejectedFiles: 0, discoveredRecords: 0, processedRecords: 0, rejectedRecords: 0, discoveredBytes: fileInfo.size,
        processedBytes: fileInfo.size, shards: 1, modalityCounts: {}, errors: [], errorCount: 0, complete: true, updatedAt: completedAt };
      receipt = { schemaVersion: 1, manifestId: manifest.id,
        ...(manifest.continuationIdentity ? { continuationManifestId: manifest.continuationIdentity.manifestId } : {}),
        ...(runId ? { runId } : {}), manifestHash: manifest.manifestHash, transactionKey, entryIndex: entry.index, epoch,
        contentHash, ...(parserBindingSha256 ? { parserBindingSha256 } : {}), parserExecution: prepared.provenance, policy,
        outcome: "no-assets", sourceId: duplicate?.id ?? randomUUID(), journalId: randomUUID(), sourceKind: "archive",
        sourceBytes: fileInfo.size, learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedParameterSteps: 0,
        parametersChanged: false, warnings: ["The reviewed runtime parser traversed the complete source but emitted no modality assets; no neural or modality update ran."],
        coverage, completedAt };
      await onWorkerCompleted(receipt);
    } else if (duplicate && !forceReplay && epoch === 0) {
      receipt = {
        schemaVersion: 1,
        manifestId: manifest.id,
        ...(manifest.continuationIdentity ? { continuationManifestId: manifest.continuationIdentity.manifestId } : {}),
        ...(runId ? { runId } : {}),
        manifestHash: manifest.manifestHash,
        transactionKey,
        entryIndex: entry.index,
        epoch,
        contentHash,
        ...(parserBindingSha256 ? { parserBindingSha256 } : {}),
        ...(prepared ? { parserExecution: prepared.provenance } : {}),
        policy,
        outcome: "learned",
        sourceId: duplicate.id,
        sourceKind: duplicate.kind,
        sourceBytes: duplicate.bytes,
        learnedIdeas: duplicate.learnedIdeas,
        learnedConcepts: duplicate.learnedConcepts,
        learnedSynapses: duplicate.learnedSynapses,
        learnedParameterSteps: duplicate.learnedParameterSteps,
        parametersChanged: duplicate.parametersChanged,
        workerDuplicate: true,
        warnings: boundedReceiptWarnings([
          `${basename(entry.sourcePath ?? path)} was already encoded; no duplicate synapses were created.`
        ]),
        completedAt: new Date().toISOString()
      };
      await onWorkerCompleted(receipt);
    } else {
      const beforeConcepts = Object.keys(brain.concepts).length;
      const beforeSynapses = Object.keys(brain.synapses).length;
      const beforeIdeas = brain.ideas.length;
      let workerProgressWrites = Promise.resolve();
      const workerEvent = (event: EngineEvent): void => {
        if (
          event.type !== "job-progress" ||
          event.jobId !== jobId ||
          typeof event.progress !== "number"
        ) return;
        workerProgressWrites = workerProgressWrites.then(() =>
          onWorkerProgress(
            event.progress!,
            event.message?.slice(0, 200) || `Training ${basename(path)}`,
            event.data
          )
        );
      };
      const eventSource = this.engine as EngineSupervisor & {
        on?: (name: "event", listener: (event: EngineEvent) => void) => unknown;
        off?: (name: "event", listener: (event: EngineEvent) => void) => unknown;
      };
      eventSource.on?.("event", workerEvent);
      let worker: WorkerIngestResult;
      try {
        await this.rebindLearningSource(brainId, workerPath, entry.sourceRelocation?.sourceName ?? basename(path), signal,
          transactionKey, prepared ? undefined : entry.sourceRelocation);
        worker = await this.engine.request<WorkerIngestResult>(
          "ingest",
          {
            jobId,
            brainId,
            path: workerPath,
            ...(entry.sourceRelocation ? { name: entry.sourceRelocation.sourceName } : {}),
            kind: prepared?.parserFormat ?? parserKind,
            policy,
            ...(guidedBasicMemory && [6, 7].includes(brain.config.nativeArchitecture?.formatVersion ?? 0) ? { guidedBasicMemory: true } : {}),
            contentHash: prepared?.provenance.outputSha256 ?? contentHash,
            transactionKey,
            idempotencyKey: transactionKey,
            manifestId: manifest.continuationIdentity?.manifestId ?? manifest.id,
            manifestHash: manifest.manifestHash,
            entryIndex: entry.index,
            committedSqliteSnapshot: entry.snapshotKind === "sqlite",
            allowReplay: Boolean(entry.pluginFormat) || forceReplay || epoch > 0,
            epoch,
            config: this.usesMiniPrimaryKv(brain.config) && brain.readiness.state === "initializing"
              ? this.miniBuildWorkerConfig(brain.config, this.miniBuildTrainingSpillPlans.get(brainId)) : brain.config,
            storagePath: this.repository.brainDirectory(brainId)
          },
          // Exhaustive dataset learning can legitimately span days. Its
          // durable record checkpoints, explicit cancellation, and supervised
          // worker lifecycle are the termination controls—not wall-clock age.
          ENGINE_REQUEST_NO_DEADLINE,
          signal
        );
      } finally {
        eventSource.off?.("event", workerEvent);
        await workerProgressWrites;
      }
      synchronizeWorkerSummary(brain, worker);
      for (const returnedKey of [
        worker?.transactionKey,
        worker?.completedReceipt?.transactionKey,
        worker?.recordRecovery?.transactionKey
      ]) {
        if (returnedKey !== undefined && returnedKey !== transactionKey) {
          throw new Error("Neural worker acknowledged a different dataset transaction.");
        }
      }
      const rawCoverage = worker?.coverage ?? worker?.source?.coverage;
      const resultCoverage = rawCoverage
        ? {
            ...normalizeWorkerTrainingCoverage(rawCoverage, fileInfo.size),
            manifestId: manifest.id
          }
        : undefined;
      if (resultCoverage && !resultCoverage.complete) {
        throw new Error(
          `Worker dataset traversal incomplete for ${basename(path)}: ` +
            `${resultCoverage.processedFiles + resultCoverage.rejectedFiles}/` +
            `${resultCoverage.discoveredFiles} files and ` +
            `${resultCoverage.processedRecords + resultCoverage.rejectedRecords}/` +
            `${resultCoverage.discoveredRecords} records were classified`
        );
      }
      const warnings = boundedReceiptWarnings([
        ...(worker?.warnings ?? []),
        ...(worker?.source?.warnings ?? [])
      ]);
      const effectiveKind =
        typeof worker?.source?.kind === "string" &&
        [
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
        ].includes(worker.source.kind)
          ? (worker.source.kind as TrainingSource["kind"])
          : kind;
      receipt = {
        schemaVersion: 1,
        manifestId: manifest.id,
        ...(manifest.continuationIdentity ? { continuationManifestId: manifest.continuationIdentity.manifestId } : {}),
        ...(runId ? { runId } : {}),
        manifestHash: manifest.manifestHash,
        transactionKey,
        entryIndex: entry.index,
        epoch,
        contentHash,
        ...(parserBindingSha256 ? { parserBindingSha256 } : {}),
        ...(prepared ? { parserExecution: prepared.provenance } : {}),
        policy,
        outcome: "learned",
        sourceId: duplicate?.id ?? randomUUID(),
        journalId: randomUUID(),
        sourceKind: effectiveKind,
        sourceBytes: fileInfo.size,
        learnedIdeas: coverageCount(
          worker?.source?.learned_ideas,
          Math.max(0, brain.ideas.length - beforeIdeas)
        ),
        learnedConcepts: coverageCount(
          worker?.source?.learned_concepts,
          Math.max(0, Object.keys(brain.concepts).length - beforeConcepts)
        ),
        learnedSynapses: coverageCount(
          worker?.source?.synaptic_update_events ?? worker?.source?.plasticity_events,
          Math.max(0, Object.keys(brain.synapses).length - beforeSynapses)
        ),
        learnedParameterSteps: coverageCount(worker?.source?.parameter_update_steps, 0),
        parametersChanged: workerParametersChanged(worker),
        workerDuplicate: worker?.duplicate === true,
        warnings,
        ...(resultCoverage ? { coverage: resultCoverage } : {}),
        completedAt: new Date().toISOString()
      };
      // Commit the bounded worker acknowledgement before mutating Electron's
      // repository. A restart can then finish bookkeeping without retraining.
      await onWorkerCompleted(receipt);
    }

    const committedSource = receipt.sourceId
      ? await this.repository.trainingSourceById(brainId, receipt.sourceId)
      : undefined;
    const committedJournal = receipt.journalId
      ? await this.repository.journalById(brainId, receipt.journalId)
      : undefined;
    const sourceAlreadyCommitted = receipt.journalId === undefined
      ? Boolean(committedSource)
      : Boolean(committedJournal);
    if (sourceAlreadyCommitted) {
      const source = committedSource ?? duplicate;
      if (!source) {
        throw new Error("Dataset receipt references a missing committed training source.");
      }
      return {
        result: {
          brain,
          source,
          warnings: receipt.warnings ?? [],
          coverage: receipt.coverage
        },
        receipt
      };
    }

    const memoryRecipe = brain.config.memoryRecipe ?? "adaptive-retention";
    // Training inputs are not artifacts. The locked human-like policy keeps
    // hashes/provenance and neural changes, then releases source bytes for all
    // modalities. Historical Total Recall callers remain explicit opt-in.
    const preserveBlob =
      memoryRecipe === "total-recall" && brain.config.retainSourceText;
    const source: TrainingSource = {
      id: receipt.sourceId!,
      name: basename(entry.sourcePath ?? path),
      path: entry.sourcePath ?? path,
      kind: receipt.sourceKind ?? kind,
      bytes: receipt.sourceBytes ?? fileInfo.size,
      learnedIdeas: receipt.learnedIdeas ?? 0,
      learnedConcepts: receipt.learnedConcepts ?? 0,
      learnedSynapses: receipt.learnedSynapses ?? 0,
      ...(receipt.coverage && receipt.coverage.processedRecords > 0
        ? { learnedRecords: receipt.coverage.processedRecords }
        : {}),
      learnedParameterSteps: receipt.learnedParameterSteps,
      parametersChanged: receipt.parametersChanged,
      importedAt: receipt.completedAt,
      rawTextRetained: preserveBlob,
      contentHash,
      ...(parserBindingSha256 ? { parserBindingSha256 } : {}),
      ...(receipt.parserExecution ? { parserExecution: receipt.parserExecution } : {}),
      blobHash: preserveBlob ? await this.repository.storeFileAsBlob(path) : undefined,
      policy,
      license: "User-provided source; license not declared"
    };
    if (duplicate) {
      brain.trainingSources = [
        ...brain.trainingSources.filter((record) => record.id !== duplicate.id),
        source
      ];
    } else {
      brain.trainingSources.push(source);
    }
    if (receipt.journalId) {
      brain.journal = [
        ...(brain.journal ?? []),
        {
          id: receipt.journalId,
          createdAt: source.importedAt,
          kind: "learning",
          summary: receipt.outcome === "no-assets" ? `Visited ${source.name}; the reviewed parser emitted no modality assets.` :
            `${policy === "archive" ? "Archived" : "Learned from"} ${source.name}.`,
          detail: receipt.outcome === "no-assets" ? "0 assets, 0 neural updates, complete source traversal" :
            `${source.learnedIdeas} ideas, ${source.learnedConcepts} concepts, ${source.learnedSynapses} synapses`
        }
      ];
    }
    brain = await this.repository.save(brain);
    return {
      result: {
        brain,
        source,
        warnings: receipt.warnings ?? [],
        coverage: receipt.coverage
      },
      receipt
    };
  }

  private async ingestConnectedMiniParserMedia(brain: BrainDocument, manifest: DatasetManifest, entry: DatasetManifestEntry,
    policy: PersistedDataIngestionPolicy, epoch: number, forceReplay: boolean, jobId: string, transactionKey: string, runId: string | undefined,
    execution: PluginParserExecutionProvenance, prepared: Extract<PluginPreparedTrainingSource, { path: string }> | undefined,
    completed: DatasetEntryReceipt | undefined, retain: (receipt: DatasetEntryReceipt) => Promise<void>, signal?: AbortSignal,
    requireWebSource?: () => Promise<void>, webSource?: ConnectedMiniWebSource): Promise<{ result: IngestResult; receipt: DatasetEntryReceipt }> {
    const brainId = brain.id, contentHash = entry.contentSha256, binding = connectedMiniDatasetMediaBinding(entry), executable = binding?.executable;
    if (!binding || executable?.kind !== "runtime-stream" || executable.outputFormat !== "media-assets" || policy !== "encode" || !contentHash ||
        manifest.brainId !== brainId || manifest.portableSources || manifest.continuationIdentity ||
        entry.sourcePath || entry.snapshotKind || entry.sourceRelocation || entry.rejection || !isAbsolute(entry.path) || entry.path.includes("\0") ||
        !/^[a-f0-9]{64}$/.test(manifest.manifestHash) || !Number.isSafeInteger(epoch) || epoch < 0 ||
        !Number.isSafeInteger(entry.index) || entry.index < 0 || entry.index >= manifest.discoveredFiles ||
        transactionKey !== datasetTransactionKey(manifest.id, entry.index, epoch, contentHash, "encode", runId) ||
        (brain.config.memoryRecipe === "total-recall" && brain.config.retainSourceText))
      throw new Error("Connected Mini parser media needs its exact original local manifest, transaction and retention policy.");
    const preparedMedia = checkedConnectedMiniPreparedMedia({
      parserBindingSha256: pluginParserBindingSha256(binding), parserExecution: execution, outputMediaTypes: executable.outputMediaTypes
    }, contentHash, entry.bytes);
    const storagePath = this.repository.brainDirectory(brainId), path = connectedMiniParserMediaPath(storagePath, transactionKey),
      sourceName = basename(entry.path), nativeSignal = signal ?? new AbortController().signal;
    if (prepared && (prepared.path !== path || prepared.parserFormat !== "archive" || !isDeepStrictEqual(prepared.provenance, execution)))
      throw new Error("Connected Mini parser media requires its original transaction-owned ZIP.");
    const previousEpochTransactionKey = epoch > 0 ? datasetTransactionKey(manifest.id, entry.index, epoch - 1, contentHash, "encode", runId) : undefined;
    const target = { path: entry.path, sourceName, contentSha256: contentHash, originalBytes: entry.bytes, transactionKey, preparedMedia,
      ...(previousEpochTransactionKey ? { previousEpochTransactionKey } : {}), ...(webSource ? { webSource } : {}) };
    nativeSignal.throwIfAborted();
    await requireWebSource?.();
    const adopt = async (ack?: Record<string, unknown>) => {
      const selected = ack?.selectedRootSha256;
      if (ack && (typeof selected !== "string" || !/^[a-f0-9]{64}$/.test(selected) || ack.format !== "omni-mini-connected-parser-media" ||
          ack.formatVersion !== 1 || ack.brainId !== brainId || ack.committed !== true || ack.transactionKey !== transactionKey))
        throw new Error("Connected Mini Worker returned another parser media acknowledgement or Root.");
      const projected = await this.repository.projectConnectedMiniParserMedia(brain,
        { ...target, ...(typeof selected === "string" ? { selectedRootSha256: selected } : {}) }, async (proof, source, journal) => {
          const { records, parameterSteps } = proof.receipt, modalityCounts = preparedMedia.parserExecution.outputModalityCounts!;
          if (ack) {
            const workerSource = objectRecord(ack.source), workerCoverage = objectRecord(ack.coverage);
            if (!isDeepStrictEqual(ack.mediaIngestion, proof.receipt) || workerSource?.id !== proof.id ||
                workerSource.content_hash !== contentHash || workerSource.kind !== "archive" || workerSource.policy !== "encode" ||
                workerSource.raw_text_retained !== false || workerSource.parameter_checksum_changed !== true ||
                workerSource.parameter_update_steps !== parameterSteps || workerCoverage?.complete !== true ||
                workerCoverage.processedRecords !== records || workerCoverage.processedBytes !== entry.bytes ||
                !isDeepStrictEqual(workerCoverage.modalityCounts, modalityCounts))
              throw new Error("Connected Mini Worker parser media acknowledgement differs from its sealed archive and all native updates.");
          }
          const coverage: TrainingCoverage = { schemaVersion: 1, manifestId: manifest.id, discoveredFiles: 1, processedFiles: 1, rejectedFiles: 0,
            discoveredRecords: records, processedRecords: records, rejectedRecords: 0, discoveredBytes: entry.bytes, processedBytes: entry.bytes,
            shards: 1, modalityCounts, errors: [], errorCount: 0, complete: true, updatedAt: proof.createdAt };
          const receipt: DatasetEntryReceipt = { schemaVersion: 1, manifestId: manifest.id, ...(runId ? { runId } : {}),
            manifestHash: manifest.manifestHash, transactionKey, entryIndex: entry.index, epoch, contentHash,
            parserBindingSha256: preparedMedia.parserBindingSha256, parserExecution: execution, policy: "encode", outcome: "learned",
            sourceId: source.id, journalId: journal.id, sourceKind: "archive", sourceBytes: entry.bytes,
            learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedParameterSteps: parameterSteps,
            parametersChanged: true, warnings: [], coverage, completedAt: proof.createdAt };
          if (completed) {
            if (!isDeepStrictEqual(completed, receipt)) throw new Error("Durable parser media receipt differs from the selected native archive.");
          } else await retain(structuredClone(receipt));
          return receipt;
        }, ack ? undefined : signal);
      return projected && { result: { brain: projected.brain, source: projected.source, warnings: [], coverage: projected.retained.coverage },
        receipt: projected.retained };
    };
    const prior = await adopt();
    if (prior) return prior;
    if (completed || forceReplay || !prepared)
      throw new Error("Connected Mini parser media cannot replace a missing selected archive receipt or bypass its reviewed output.");
    await this.repository.admitMetadataTransfer(128 * 1024 + 8192 * (preparedMedia.parserExecution.outputAssets ?? 0), "Connected Mini parser media dispatch");
    const mediaAssets = checkedConnectedMiniMediaAssets(prepared.mediaAssets, preparedMedia);
    await assertManifestEntryStable(entry);
    const [original, output] = await Promise.all([lstat(entry.path, { bigint: true }), lstat(path, { bigint: true })]);
    const stamp = (info: typeof original) => [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");
    const guard = () => {
      nativeSignal.throwIfAborted();
      if (!original.isFile() || original.size !== BigInt(entry.bytes) || !output.isFile() || output.nlink !== 1n ||
          output.size !== BigInt(preparedMedia.parserExecution.outputBytes) || realpathSync(entry.path) !== entry.path || realpathSync(path) !== path ||
          stamp(lstatSync(entry.path, { bigint: true })) !== stamp(original) || stamp(lstatSync(path, { bigint: true })) !== stamp(output))
        throw new Error("Connected Mini parser media lost its exact original or staged ZIP identity.");
    };
    guard();
    await assertPluginManifestSourceStable(entry, nativeSignal);
    guard();
    this.requireInstanceLoaded(brainId);
    const workerPid = this.engine.pidForBrain(brainId), runtimeEpoch = this.sharedResources?.activeRuntimeEpoch(brainId);
    if (workerPid === undefined || runtimeEpoch === undefined)
      throw new Error("Connected Mini parser media requires its already loaded Worker and original RAM selection.");
    const requireOwner = () => {
      nativeSignal.throwIfAborted(); this.requireInstanceLoaded(brainId);
      this.sharedResources?.requireSynchronized();
      if (this.engine.pidForBrain(brainId) !== workerPid || this.sharedResources?.activeRuntimeEpoch(brainId) !== runtimeEpoch ||
          this.pendingChatOutputExpectations.has(brainId) || this.pendingChatOutputs.has(brainId) ||
          [...this.liveChatTurns.values()].some(turn => turn.brainId === brainId && turn.checkpointAgentOutputs?.size))
        throw new Error("Connected Mini parser media lost its exact loaded owner or waits for retained output.");
    };
    await this.sharedResources?.refreshPendingRuntimeSelections();
    requireOwner();
    const ack = objectRecord(await this.engine.ingestLoadedConnectedMiniParserMedia({
      brainId, storagePath, path, name: sourceName, jobId, kind: "archive", policy: "encode", contentHash, transactionKey,
      idempotencyKey: transactionKey, manifestId: manifest.id, manifestHash: manifest.manifestHash, entryIndex: entry.index,
      epoch, allowReplay: false, committedSqliteSnapshot: false, preparedMedia, mediaAssets, ...(runId ? { runId } : {}),
      ...(previousEpochTransactionKey ? { previousEpochTransactionKey } : {})
    }, workerPid, nativeSignal, { brainId, requestId: `connected-mini-parser-media-${randomUUID()}`, label: "Encode reviewed parser media",
      beforeWire: async () => {
        requireOwner();
        const selected = await this.repository.requireConnectedMiniParserMediaDispatch(brain, target, signal);
        await requireWebSource?.();
        return () => { requireOwner(); selected(); guard(); };
      } }));
    if (!ack) throw new Error("Connected Mini parser media had no exact native acknowledgement.");
    const projected = await adopt(ack);
    if (!projected) throw new Error("Connected Mini parser media had no exact archive trace in the selected native Root.");
    return projected;
  }

  private async ingestConnectedMiniNoAssets(brain: BrainDocument, manifest: DatasetManifest, entry: DatasetManifestEntry,
    policy: PersistedDataIngestionPolicy, epoch: number, transactionKey: string, runId: string | undefined,
    rawExecution: PluginParserExecutionProvenance, completed: DatasetEntryReceipt | undefined,
    retain: (receipt: DatasetEntryReceipt) => Promise<void>, signal?: AbortSignal, requireWebSource?: () => Promise<void>,
    webSource?: ConnectedMiniWebSource):
    Promise<{ result: IngestResult; receipt: DatasetEntryReceipt }> {
    const contentHash = entry.contentSha256, binding = connectedMiniDatasetMediaBinding(entry);
    const execution = checkedConnectedMiniEmptyMediaParser(rawExecution, contentHash, entry.bytes);
    if (!binding?.executable || policy !== "encode" || !contentHash || manifest.brainId !== brain.id || manifest.portableSources ||
        manifest.continuationIdentity || entry.sourcePath || entry.snapshotKind || entry.sourceRelocation || entry.rejection ||
        !isAbsolute(entry.path) || entry.path.includes("\0") || !/^[a-f0-9]{64}$/.test(manifest.manifestHash) ||
        !Number.isSafeInteger(epoch) || epoch < 0 || !Number.isSafeInteger(entry.index) || entry.index < 0 || entry.index >= manifest.discoveredFiles ||
        transactionKey !== datasetTransactionKey(manifest.id, entry.index, epoch, contentHash, "encode", runId) ||
        execution.pluginId !== binding.pluginId || execution.packageSha256 !== binding.contentSha256 ||
        execution.formatId !== binding.formatId || execution.moduleId !== binding.executable.moduleId ||
        execution.moduleSha256 !== binding.executable.moduleSha256 || execution.abi !== binding.executable.abi ||
        execution.inputMediaType !== binding.inputMediaType)
      throw new Error("Connected Mini zero-asset receipt differs from its exact original manifest and reviewed parser.");
    const parserBindingSha256 = pluginParserBindingSha256(binding);
    const sourceId = sha256(["omni-mini-parser-no-assets-v1", brain.id, transactionKey, parserBindingSha256].join("\0"));
    const journalId = sha256(`${sourceId}\0zero-assets-host-journal-v1`);
    const prior = await this.repository.trainingSourceById(brain.id, sourceId);
    const completedAt = prior?.importedAt ?? new Date().toISOString();
    const name = basename(entry.path);
    const source: TrainingSource = { id: sourceId, name, path: entry.path, kind: "archive", bytes: entry.bytes, policy: "encode",
      rawTextRetained: false, importedAt: completedAt, contentHash, parserBindingSha256, parserExecution: execution,
      ...(webSource ? { ...webSource, license: "Web source; verify the publisher's terms", licenseUrl: webSource.provenanceUrl } : {}),
      learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedRecords: 0, learnedParameterSteps: 0, parametersChanged: false };
    const journal: JournalEntry = { id: journalId, kind: "learning", createdAt: completedAt,
      summary: `Visited ${name}; the reviewed parser emitted no modality assets.`, detail: "0 assets, 0 neural updates, complete source traversal" };
    const warnings = ["The reviewed runtime parser traversed the complete source but emitted no modality assets; no neural update ran."];
    const coverage: TrainingCoverage = { schemaVersion: 1, manifestId: manifest.id, discoveredFiles: 1, processedFiles: 1,
      rejectedFiles: 0, discoveredRecords: 0, processedRecords: 0, rejectedRecords: 0, discoveredBytes: entry.bytes, processedBytes: entry.bytes,
      shards: 1, modalityCounts: {}, errors: [], errorCount: 0, complete: true, updatedAt: completedAt };
    const receipt: DatasetEntryReceipt = { schemaVersion: 1, manifestId: manifest.id, ...(runId ? { runId } : {}),
      manifestHash: manifest.manifestHash, transactionKey, entryIndex: entry.index, epoch, contentHash, parserBindingSha256,
      parserExecution: execution, policy: "encode", outcome: "no-assets", sourceId, journalId, sourceKind: "archive", sourceBytes: entry.bytes,
      learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedParameterSteps: 0, parametersChanged: false, warnings, coverage, completedAt };
    if (completed && (!prior || !isDeepStrictEqual(completed, receipt)))
      throw new Error("Connected Mini durable zero-asset parser receipt differs from its exact host projection.");
    const projected = await this.repository.projectConnectedMiniParserNoAssets(brain, source, journal, completed ? undefined : async () => {
      await requireWebSource?.();
      await assertManifestEntryStable(entry);
      await assertPluginManifestSourceStable(entry, signal);
    }, signal, Boolean(completed));
    if (!completed) await retain(structuredClone(receipt));
    return { result: { ...projected, warnings, coverage }, receipt };
  }

  private async ingestConnectedMiniFile(brain: BrainDocument, manifest: DatasetManifest, entry: DatasetManifestEntry,
    policy: PersistedDataIngestionPolicy, epoch: number, forceReplay: boolean, jobId: string, transactionKey: string,
    runId: string | undefined, completedReceipt: DatasetEntryReceipt | undefined,
    onWorkerCompleted: (receipt: DatasetEntryReceipt) => Promise<void>, signal?: AbortSignal, reuseIdenticalSource = false,
    requireSourceAuthorization?: () => Promise<void>, plugin?: Readonly<{ path: string; evidence: ConnectedMiniPreparedJsonl }>,
    parserAlias?: ConnectedMiniParserAlias, webSource?: ConnectedMiniWebSource):
    Promise<{ result: IngestResult; receipt: DatasetEntryReceipt }> {
    const { path, contentSha256: contentHash } = entry, brainId = brain.id, sourceName = basename(path);
    const extension = extname(path).toLowerCase();
    const datasetKind = parserAlias ? connectedMiniAliasKind(parserAlias.binding.parserFormat) : plugin ? "json"
      : entry.format === "image" ? "image" : entry.format === "audio" && isConnectedMiniMediaName("audio", sourceName) ? "audio"
      : entry.format === "video" && isConnectedMiniMediaName("video", sourceName) ? "video"
      : entry.format === "text" && isConnectedMiniTextName(sourceName) ? "text"
        : entry.format === "csv" && extension === ".csv" ? "csv"
          : entry.format === "jsonl" && isConnectedMiniJsonlName(sourceName) ? "json"
            : entry.format === "parquet" && isConnectedMiniParquetName(sourceName) ? "parquet"
              : entry.format === "arrow" && isConnectedMiniArrowName(sourceName) ? "arrow"
                : entry.format === "pdf" && isConnectedMiniPdfName(sourceName) ? "pdf"
                  : entry.format === "sqlite" && isConnectedMiniSqliteName(sourceName) ? "sqlite" : undefined;
    const committedSqliteSnapshot = datasetKind === "sqlite" && !parserAlias && !plugin && entry.snapshotKind === "sqlite" &&
      typeof entry.sourcePath === "string" && isAbsolute(entry.sourcePath) && !entry.sourcePath.includes("\0") && typeof contentHash === "string" &&
      isOwnedConnectedMiniSqliteSnapshot(this.repository.brainDirectory(brainId), manifest.id, path, contentHash);
    if (!datasetKind || policy !== "encode" || !Number.isSafeInteger(epoch) || epoch < 0 || entry.rejection !== undefined ||
        (!plugin && !parserAlias && (entry.pluginFormat || entry.parserSelection)) || (plugin && parserAlias) ||
        (!committedSqliteSnapshot && (entry.sourcePath || entry.snapshotKind)) || entry.sourceRelocation || manifest.continuationIdentity || manifest.portableSources ||
        (brain.config.memoryRecipe === "total-recall" && brain.config.retainSourceText)) {
      throw new Error("Connected Mini Encode needs original supported local media, text, CSV, JSON Lines, Parquet, Arrow IPC, standalone text PDF, or standalone SQLite. No native ingestion was sent.");
    }
    if ((datasetKind === "audio" || datasetKind === "video") && !isConnectedMiniMediaName(datasetKind, sourceName, parserAlias))
      throw new Error("Connected Mini media alias needs a supported original file extension or reviewed container MIME.");
    const isGif = !parserAlias && datasetKind === "image" && extension === ".gif";
    const initialLabel = isGif ? "GIF" : connectedMiniFileProfile(datasetKind, sourceName, parserAlias).label;
    if (manifest.brainId !== brainId || !/^[a-f0-9]{64}$/.test(manifest.manifestHash) || !Number.isSafeInteger(entry.index) ||
        entry.index < 0 || entry.index >= manifest.discoveredFiles || !contentHash || !/^[a-f0-9]{64}$/.test(contentHash) ||
        transactionKey !== datasetTransactionKey(manifest.id, entry.index, epoch, contentHash, "encode", runId) ||
        !Number.isSafeInteger(entry.bytes) || entry.bytes < 1 || !isAbsolute(path) || path.includes("\0")) {
      throw new Error(`Connected Mini ${initialLabel} Encode requires its exact manifest entry, source and transaction.`);
    }
    const previousEpochTransactionKey = epoch > 0 ? datasetTransactionKey(manifest.id, entry.index, epoch - 1, contentHash, "encode", runId) : undefined;
    const targetFor = (kind: ConnectedMiniFileKind | "gif") => ({ path, bytes: entry.bytes, sourceName, contentSha256: contentHash, transactionKey,
      ...(previousEpochTransactionKey ? { previousEpochTransactionKey } : {}),
      ...(plugin ? { preparedPlugin: plugin.evidence } : {}),
      ...(parserAlias ? { parserAlias } : {}),
      ...(webSource ? { webSource } : {}),
      ...(kind === "image" ? { kind } : { kind, sourceBytes: entry.bytes }) });
    const nativeSignal = signal ?? new AbortController().signal;
    nativeSignal.throwIfAborted();
    await requireSourceAuthorization?.();
    const canSkipUnchanged = !plugin && !parserAlias && reuseIdenticalSource && epoch === 0 && !forceReplay;
    const skipUnchanged = async (kind: ConnectedMiniFileKind, requireSource?: () => void):
      Promise<{ result: IngestResult; receipt: DatasetEntryReceipt } | undefined> => {
      if (!canSkipUnchanged || completedReceipt && (completedReceipt.workerDuplicate !== true || !completedReceipt.sourceId)) return undefined;
      const verified = await this.repository.readConnectedMiniRepersonalizationFile(brain,
        { kind, bytes: entry.bytes, contentSha256: contentHash, transactionKey,
          ...(completedReceipt?.sourceId ? { priorSourceId: completedReceipt.sourceId } : {}) }, async (source, journal, requireCurrent) => {
          const records = source.learnedRecords;
          if (typeof records !== "number" || !Number.isSafeInteger(records) || records < 1)
            throw new Error("Connected Mini re-personalization lost the exact previous native record census.");
          const completedAt = completedReceipt?.completedAt ?? new Date().toISOString();
          if (!Number.isFinite(Date.parse(completedAt))) throw new Error("Connected Mini duplicate-skip receipt has no original traversal time.");
          const warnings = boundedReceiptWarnings([`Skipped unchanged ${sourceName}; the same brain's selected native Encode and host activity were verified.`]);
          const coverage: TrainingCoverage = { schemaVersion: 1, manifestId: manifest.id, discoveredFiles: 1, processedFiles: 1, rejectedFiles: 0,
            discoveredRecords: records, processedRecords: records, rejectedRecords: 0, discoveredBytes: entry.bytes, processedBytes: entry.bytes,
            shards: 1, modalityCounts: { [kind]: records }, errors: [], errorCount: 0, complete: true, updatedAt: completedAt };
          const receipt: DatasetEntryReceipt = { schemaVersion: 1, manifestId: manifest.id, ...(runId ? { runId } : {}), manifestHash: manifest.manifestHash,
            transactionKey, entryIndex: entry.index, epoch, contentHash, policy: "encode", outcome: "learned", sourceId: source.id, journalId: journal.id,
            sourceKind: kind, sourceBytes: source.bytes, learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0, learnedParameterSteps: 0,
            parametersChanged: false, workerDuplicate: true, warnings, coverage, completedAt };
          requireCurrent(); requireSource?.();
          if (completedReceipt) {
            if (!isDeepStrictEqual(completedReceipt, receipt)) throw new Error("Connected Mini duplicate-skip receipt differs from the original selected proof.");
          } else await onWorkerCompleted(structuredClone(receipt));
          return receipt;
        }, nativeSignal);
      return verified ? { result: { brain: verified.brain, source: verified.source, warnings: verified.retained.warnings ?? [],
        coverage: verified.retained.coverage }, receipt: verified.retained } : undefined;
    };
    const adopt = async (requested: ConnectedMiniFileKind | "gif", ack?: Record<string, unknown>, observedWav?: ConnectedMiniPcmWavGeometry,
      observedGif?: ConnectedMiniGifCensus):
      Promise<{ result: IngestResult; receipt: DatasetEntryReceipt } | undefined> => {
      const selectedRoot = ack?.selectedRootSha256;
      const stockProfile = connectedMiniStockMediaProfile(requested, sourceName, parserAlias);
      const requestedProfile = requested === "gif" ? undefined : connectedMiniFileProfile(requested, sourceName, parserAlias);
      if (ack && (!requestedProfile || typeof selectedRoot !== "string" || !/^[a-f0-9]{64}$/.test(selectedRoot) || ack.format !== requestedProfile.nativeFormat ||
          ack.formatVersion !== 1 || ack.brainId !== brainId || ack.committed !== true || ack.transactionKey !== transactionKey ||
          stockProfile !== undefined && ack.profile !== stockProfile || !isDeepStrictEqual(ack.preparedPlugin, plugin?.evidence) ||
          !isDeepStrictEqual(ack.parserAlias, parserAlias))) {
        throw new Error(`Connected Mini Worker acknowledged another ${requestedProfile?.label ?? initialLabel} Encode or omitted its exact selected Root.`);
      }
      const projected = await this.repository.projectConnectedMiniFileIngest(brain,
        { ...targetFor(requested), ...(typeof selectedRoot === "string" ? { selectedRootSha256: selectedRoot } : {}) }, async (proof, source, journal) => {
          const { audio, video, text, csv, jsonl, parquet, arrow, pdf, sqlite } = proof, dialogue = arrow ?? parquet ?? jsonl, documentReceipt = dialogue ?? sqlite ?? pdf ?? csv ?? text;
          const kind = audio ? "audio" : video ? "video" : sqlite ? "sqlite" : pdf ? "pdf" : arrow ? "arrow" : parquet ? "parquet" : jsonl ? "json" : csv ? "csv" : text ? "text" : "image";
          const optimizerSteps = dialogue ? dialogue.windows + dialogue.dialoguePairs : audio?.windows ?? video?.windows ?? documentReceipt?.windows ?? 1;
          const records = documentReceipt?.records ?? 1;
          const label = kind === "image" ? "image" : connectedMiniFileProfile(kind, sourceName, parserAlias).label;
          if (kind !== source.kind || (requested === "gif" ? kind !== "image" && kind !== "video" : kind !== requested))
            throw new Error("Connected Mini proof changed its selected file modality.");
          if (ack) {
            const native = objectRecord(ack.source), coverage = objectRecord(ack.coverage);
            if (native?.id !== proof.id || native.kind !== kind || native.policy !== "encode" || native.content_hash !== contentHash ||
                native.modality_trained !== true || native.parameter_update_steps !== optimizerSteps || native.parameter_checksum_changed !== true ||
                coverage?.complete !== true || coverage.processedRecords !== records ||
                coverage.processedBytes !== (plugin?.evidence.parserExecution.outputBytes ?? entry.bytes) ||
                ack.modalityLoss !== proof.loss || !isDeepStrictEqual(ack.regionalAssemblies, proof.regions)) {
              throw new Error(`Connected Mini Worker ${label} acknowledgement differs from its exact sealed source receipt.`);
            }
            const geometry = audio ?? video;
            if (documentReceipt && (!isDeepStrictEqual(sqlite ? ack.sqliteCoverage : pdf ? ack.pdfCoverage : arrow ? ack.arrowCoverage : parquet ? ack.parquetCoverage : jsonl ? ack.jsonlCoverage : csv ? ack.csvCoverage : ack.textCoverage, documentReceipt) ||
                native.count !== records || native.raw_text_retained !== false ||
                !isDeepStrictEqual(native.coverage, coverage) || coverage.discoveredFiles !== 1 || coverage.completedFiles !== 1 ||
                coverage.processedFiles !== 1 || coverage.rejectedFiles !== 0 || coverage.discoveredRecords !== records ||
                coverage.rejectedRecords !== 0 || coverage.errorCount !== 0 || !Array.isArray(coverage.errors) || coverage.errors.length)) {
              throw new Error(`Connected Mini Worker ${label} coverage differs from its exact original file and selected native receipt.`);
            }
            if (geometry) {
              const units = audio?.processedSamples ?? video!.processedFrames, tail = audio?.tailSamples ?? video!.tailFrames;
              const media = { unit: audio ? "samples" : "frames", ...geometry,
                ...(stockProfile ? { profile: stockProfile, sourceBytes: entry.bytes, decoderEof: true } : {}),
                discoveredUnits: units, processedUnits: units,
                tailUnits: tail, sensoryAssemblies: (geometry.windows + 1) * proof.regions.length, complete: true };
              const modality = { records: 1, trainedRecords: 1, failedRecords: 0, ...media };
              const observed = stockProfile !== undefined || (audio
                ? observedWav?.sampleRate === audio.sampleRate && observedWav.processedSamples === audio.processedSamples
                : observedGif?.kind === "video" && observedGif.frames === video!.processedFrames);
              if (!observed || !isDeepStrictEqual(ack.mediaCoverage, media) ||
                  !isDeepStrictEqual(native.media_coverage, { ...modality, byModality: { [kind]: modality } }) ||
                  !isDeepStrictEqual(native.coverage, coverage) || coverage.discoveredFiles !== 1 || coverage.completedFiles !== 1 ||
                  coverage.processedFiles !== 1 || coverage.rejectedFiles !== 0 || coverage.discoveredRecords !== 1 || coverage.rejectedRecords !== 0 ||
                  coverage.errorCount !== 0 || !Array.isArray(coverage.errors) || coverage.errors.length) {
                throw new Error(`Connected Mini Worker ${label} coverage differs from the exact original file and sealed native ${audio ? "sample" : "frame"} windows.`);
              }
            }
          }
          const coverage: TrainingCoverage = { schemaVersion: 1, manifestId: manifest.id, discoveredFiles: 1, processedFiles: 1, rejectedFiles: 0,
            discoveredRecords: records, processedRecords: records, rejectedRecords: 0, discoveredBytes: source.bytes, processedBytes: source.bytes,
            shards: 1, modalityCounts: { [kind]: records }, errors: [], errorCount: 0, complete: true, updatedAt: proof.createdAt };
          const receipt: DatasetEntryReceipt = { schemaVersion: 1, manifestId: manifest.id, ...(runId ? { runId } : {}), manifestHash: manifest.manifestHash,
            transactionKey, entryIndex: entry.index, epoch, contentHash, ...(plugin ? plugin.evidence : {}),
            ...(parserAlias ? { parserBindingSha256: parserAlias.parserBindingSha256 } : {}),
            policy: "encode", outcome: "learned", sourceId: source.id, journalId: journal.id,
            sourceKind: kind, sourceBytes: source.bytes, learnedIdeas: 0, learnedConcepts: 0, learnedSynapses: 0,
            learnedParameterSteps: optimizerSteps, parametersChanged: true, warnings: [], coverage, completedAt: proof.createdAt };
          if (completedReceipt) {
            if (!isDeepStrictEqual(completedReceipt, receipt)) throw new Error(`Durable Connected Mini Dataset receipt differs from the exact selected ${label} commit.`);
          } else {
            // A late Stop may not erase a genuine native commit. The normal
            // durable cursor stores this first and can later finish host work.
            await onWorkerCompleted(structuredClone(receipt));
          }
          return receipt;
        }, ack ? undefined : signal);
      return projected ? { result: { brain: projected.brain, source: projected.source, warnings: [], coverage: projected.retained.coverage },
        receipt: projected.retained } : undefined;
    };

    const prior = await adopt(isGif ? "gif" : datasetKind);
    if (prior) return prior;
    if (completedReceipt?.workerDuplicate === true && canSkipUnchanged) {
      const priorKind = completedReceipt.sourceKind;
      if (priorKind === datasetKind || isGif && priorKind === "video") {
        const recovered = await skipUnchanged(priorKind);
        if (recovered) return recovered;
      }
      throw new Error("The durable Connected Mini duplicate-skip receipt lost its selected prior native trace or host activity.");
    }
    if (completedReceipt) throw new Error("The durable Connected Mini Dataset receipt has no exact trace in the selected native Root. No native ingestion was sent.");
    if (forceReplay) throw new Error(`Connected Mini ${initialLabel} Encode cannot replay an entry without its selected native receipt. No native ingestion was sent.`);
    // A selected native commit and its immutable manifest suffice for recovery.
    // Only genuinely uncommitted work may require opening and hashing live bytes.
    await assertManifestEntryStable(entry);
    const dispatchPath = plugin?.path ?? path;
    const dispatchBytes = plugin?.evidence.parserExecution.outputBytes ?? entry.bytes;
    const dispatchHash = plugin?.evidence.parserExecution.outputSha256 ?? contentHash;
    if (await realpath(path) !== path || plugin && await realpath(dispatchPath) !== dispatchPath)
      throw new Error(`Connected Mini ${initialLabel} Encode needs its canonical source file.`);
    const original = plugin ? lstatSync(path, { bigint: true }) : undefined;
    const file = await open(dispatchPath, fsConstants.O_RDONLY | (fsConstants.O_NOFOLLOW ?? 0));
    try {
      const before = await file.stat({ bigint: true });
      const identity = (info: typeof before) => [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");
      const requireSource = (): void => {
        nativeSignal.throwIfAborted();
        const named = lstatSync(dispatchPath, { bigint: true });
        if (!before.isFile() || before.size !== BigInt(dispatchBytes) || !named.isFile() || identity(named) !== identity(before) ||
            realpathSync(dispatchPath) !== dispatchPath || identity(fstatSync(file.fd, { bigint: true })) !== identity(before) ||
            plugin && (named.nlink !== 1n || !original?.isFile() || original.size !== BigInt(entry.bytes) ||
              realpathSync(path) !== path || identity(lstatSync(path, { bigint: true })) !== identity(original)))
          throw new Error(`Connected Mini ${initialLabel} Encode source identity changed.`);
      };
      requireSource();
      await this.repository.admitMetadataTransfer((isGif ? 2 : 1) * 64 * 1024,
        `Connected Mini selected ${initialLabel} source hash window`);
      if (plugin || parserAlias) {
        await assertPluginManifestSourceStable(entry, nativeSignal);
        requireSource();
      }
      const observedWav = datasetKind === "audio" && !connectedMiniStockMediaProfile(datasetKind, sourceName, parserAlias)
        ? await readConnectedMiniPcmWavHeader(file, entry.bytes) : undefined;
      const videoGif = datasetKind === "video" && !connectedMiniStockMediaProfile(datasetKind, sourceName, parserAlias);
      const observedGif = isGif || videoGif ? await readConnectedMiniGifCensus(file, entry.bytes, nativeSignal) : undefined;
      if (videoGif && observedGif?.kind !== "video") throw new Error("Connected Mini video alias requires every original animated GIF frame.");
      const kind = isGif ? observedGif!.kind : datasetKind, profile = connectedMiniFileProfile(kind, sourceName, parserAlias), label = kind === "image" ? "image" : profile.label;
      const hash = createHash("sha256");
      for await (const chunk of file.createReadStream({ autoClose: false, highWaterMark: 64 * 1024, signal: nativeSignal })) hash.update(chunk);
      if (hash.digest("hex") !== dispatchHash) throw new Error(`Connected Mini ${profile.label} Encode source hash differs from its selected manifest.`);
      requireSource();
      const skipped = canSkipUnchanged ? await skipUnchanged(kind, requireSource) : undefined;
      if (skipped) return skipped;
      if (kind === "video" && this.repository.connectedMiniChatSource(brain)?.animatedGifWindowFrames === undefined)
        throw new Error("Connected Mini video requires the exact retained native frame window and every original enabled video codec.");

      this.requireInstanceLoaded(brainId);
      const workerPid = this.engine.pidForBrain(brainId), runtimeEpoch = this.sharedResources?.activeRuntimeEpoch(brainId);
      if (workerPid === undefined || runtimeEpoch === undefined) throw new Error(`Connected Mini ${profile.label} Encode needs its already loaded Worker and original RAM selection.`);
      const requireOwner = (): void => {
        nativeSignal.throwIfAborted(); this.requireInstanceLoaded(brainId);
        this.sharedResources?.requireSynchronized();
        if (this.engine.pidForBrain(brainId) !== workerPid || this.sharedResources?.activeRuntimeEpoch(brainId) !== runtimeEpoch ||
            this.pendingChatOutputExpectations.has(brainId) || this.pendingChatOutputs.has(brainId) ||
            [...this.liveChatTurns.values()].some(turn => turn.brainId === brainId && turn.checkpointAgentOutputs?.size)) {
          throw new Error(`Connected Mini ${profile.label} Encode lost its exact loaded owner or waits for retained output.`);
        }
      };
      // Do not re-price the already resident graph as a new cold Load or
      // increase its allocation. The exact Worker owns incremental native
      // operation reservations under this existing RAM/volume selection.
      await this.sharedResources?.refreshPendingRuntimeSelections();
      requireOwner();
      const request = { brainId, storagePath: this.repository.brainDirectory(brainId), path: dispatchPath,
        name: sourceName, jobId, policy: "encode", contentHash, transactionKey, idempotencyKey: transactionKey,
        manifestId: manifest.id, manifestHash: manifest.manifestHash, entryIndex: entry.index, epoch, allowReplay: false, committedSqliteSnapshot: false,
        ...(plugin ? { preparedPlugin: plugin.evidence } : {}),
        ...(parserAlias ? { parserAlias } : {}),
        ...(runId ? { runId } : {}), ...(previousEpochTransactionKey ? { previousEpochTransactionKey } : {}) } as const;
      const context = { requestId: `connected-mini-${kind}-${randomUUID()}`, brainId,
        label: kind === "image" ? "Encode a Connected Mini still image" : `Encode a Connected Mini ${profile.label}`,
        beforeWire: async () => {
          requireOwner();
          const requireSelection = await this.repository.requireConnectedMiniFileDispatch(brain, targetFor(kind), signal);
          await requireSourceAuthorization?.();
          return () => { requireOwner(); requireSelection(); requireSource(); };
        } };
      const value = await (kind === "audio" ? this.engine.ingestLoadedConnectedMiniAudio({ ...request, kind }, workerPid, nativeSignal, context)
        : kind === "video" ? this.engine.ingestLoadedConnectedMiniVideo({ ...request, kind }, workerPid, nativeSignal, context)
          : isConnectedMiniDocumentKind(kind)
            ? this.engine.ingestLoadedConnectedMiniText({ ...request, kind, committedSqliteSnapshot }, workerPid, nativeSignal, context)
            : this.engine.ingestLoadedConnectedMiniImage({ ...request, kind }, workerPid, nativeSignal, context));
      const ack = objectRecord(value);
      if (!ack) throw new Error(`Connected Mini ${label} Encode did not return an owned native acknowledgement.`);
      const projected = await adopt(kind, ack, observedWav, observedGif);
      if (!projected) throw new Error(`Connected Mini ${label} acknowledgement has no exact source trace in its selected native Root.`);
      return projected;
    } finally { await file.close(); }
  }

  private async resolveWebPluginParser(
    request: IngestWebRequest,
    finalUrl: URL,
    contentType: string
  ): Promise<WebPluginParserSelectionPlan | undefined> {
    const sourceName = finalUrl.pathname || finalUrl.hostname;
    if (request.parserSelection === undefined && detectDatasetFormat(sourceName) !== "unknown") return undefined;
    const inputMediaType = normalizeSourceMediaType(contentType);
    const binding = await this.pluginTrainingFormats?.resolveTrainingFormat(
      request.brainId,
      sourceName,
      inputMediaType,
      request.parserSelection
    );
    if (request.parserSelection && !binding) {
      throw new Error("The explicitly selected immutable plugin parser is unavailable for this web source.");
    }
    if (!binding) return undefined;
    if (contentType.trim() && inputMediaType === undefined) {
      throw new Error("The downloaded web source returned an invalid Content-Type for parser binding.");
    }
    if (binding.inputMediaType !== inputMediaType) {
      throw new Error("The downloaded web source MIME differs from its immutable parser binding.");
    }
    const bindingSha256 = pluginParserBindingSha256(binding);
    return {
      binding,
      bindingSha256,
      ...(inputMediaType ? { inputMediaType } : {}),
      sourceName
    };
  }

  private async acquireWebPluginParser(
    brainId: string,
    plan: WebPluginParserPlan,
    source: CrawlSourceLease,
    signal?: AbortSignal
  ): Promise<ActiveWebPluginParser> {
    const lease = await this.pluginTrainingFormats?.acquireTrainingFormat(brainId, plan.binding, {
      path: plan.sourceName,
      mediaType: plan.inputMediaType
    });
    if (!lease) throw new Error("This web source needs its reviewed plugin training-format binding.");
    const effectiveSignal = signal ? AbortSignal.any([signal, lease.signal]) : lease.signal;
    let prepared: PluginPreparedTrainingSource | undefined;
    try {
      if (lease.prepare) {
        prepared = await lease.prepare({
          sourcePath: source.path,
          sourceSha256: source.contentHash,
          sourceBytes: source.bytes,
          ...(plan.inputMediaType ? { inputMediaType: plan.inputMediaType } : {}),
          transactionKey: plan.transactionKey,
          workspaceRoot: join(this.repository.brainDirectory(brainId), "datasets"),
          signal: effectiveSignal
        });
        if (prepared.provenance.inputMediaType !== plan.inputMediaType ||
            prepared.provenance.sourceSha256 !== source.contentHash ||
            prepared.provenance.sourceBytes !== source.bytes) {
          throw new Error("Prepared web parser provenance differs from its exact downloaded source.");
        }
      }
      return {
        lease,
        ...(prepared ? { prepared } : {}),
        signal: effectiveSignal,
        workerPath: prepared && "path" in prepared ? prepared.path : source.path,
        workerKind: prepared?.parserFormat ?? plan.binding.parserFormat,
        workerContentHash: prepared?.provenance.outputSha256 ?? source.contentHash,
        noAssets: prepared !== undefined && "state" in prepared && prepared.state === "no-assets"
      };
    } catch (error) {
      lease.release();
      throw error;
    }
  }

  private async ingestWebPluginSource(
    request: IngestWebRequest,
    finalUrl: URL,
    stagedPath: string,
    contentType: string,
    sourceKind: CrawlSourceLease["kind"],
    expected: WebPluginParserSelectionPlan,
    signal?: AbortSignal,
    jobId = "",
    webContext?: WebIngestContext
  ): Promise<IngestResult> {
    return withBrainWrite(this.repository, request.brainId, async () => {
      const connected = await this.repository.readConnectedMiniForImageIngest?.(request.brainId, signal);
      const connectedPolicy = connected ? this.connectedMiniWebPolicy(request) : undefined;
      if (!connected) await this.preflightStart(request.brainId);
      signal?.throwIfAborted();
      const stagedHash = await hashFile(stagedPath);
      const extension = extname(finalUrl.pathname).toLocaleLowerCase();
      const source = await acquireCrawlSourceLease({
        directory: await this.webLeaseDirectory(request.brainId, finalUrl.toString(), webContext),
        url: finalUrl.toString(),
        kind: sourceKind,
        contentHash: stagedHash,
        contentType,
        extension: /^\.[a-z0-9]{1,12}$/.test(extension) ? extension : sourceKind === "text" ? ".response" : `.${sourceKind}`,
        sourcePath: stagedPath,
        publication: webContext?.publication,
        fetchedAt: webContext?.fetchedAt
      });
      if (source.contentHash !== stagedHash || source.contentType !== contentType || source.kind !== sourceKind) {
        throw new Error("An unfinished web source owns different bytes, MIME, or parser input; resume its original learning transaction first.");
      }
      await guardLeasedWebSource(finalUrl, source.contentType, source, webContext);
      const current = await this.resolveWebPluginParser(request, finalUrl, source.contentType);
      if (!current || !isDeepStrictEqual(current, expected)) {
        throw new Error("The selected web parser changed before its exact downloaded source could start.");
      }
      if (connected && connectedPolicy)
        return this.ingestConnectedMiniWebLease(connected, finalUrl, source, connectedPolicy, signal, jobId, webContext, current, request.url);
      const policy = request.policy ?? "encode";
      const quarantined = request.quarantine ?? true;
      const effectivePolicy = quarantined ? "archive" : policy;
      const plan: WebPluginParserPlan = {
        ...current,
        transactionKey: webPluginParserTransactionKey(
          request.brainId,
          finalUrl.toString(),
          source.contentHash,
          current.bindingSha256,
          effectivePolicy
        )
      };
      let brain = await this.repository.get(request.brainId);
      const duplicate = await this.repository.trainingSourceByContentHash(
        request.brainId,
        source.contentHash,
        plan.bindingSha256
      );
      if (duplicate && (quarantined || duplicate.policy !== "archive")) {
        await releaseCrawlSourceLease(source);
        return { brain, source: duplicate, warnings: ["This parser-bound web source was already ingested; no duplicate synapses were created."] };
      }
      const before = { ideas: brain.ideas.length, concepts: Object.keys(brain.concepts).length, synapses: Object.keys(brain.synapses).length };
      let active: ActiveWebPluginParser | undefined;
      let worker: WorkerIngestResult | undefined;
      try {
        active = await this.acquireWebPluginParser(request.brainId, plan, source, signal);
        if (!active.noAssets) {
          await this.rebindLearningSource(brain.id, active.workerPath, finalUrl.toString(), active.signal, plan.transactionKey);
          worker = await this.engine.request<WorkerIngestResult>("ingest", {
            jobId,
            brainId: brain.id,
            url: finalUrl.toString(),
            path: active.workerPath,
            name: finalUrl.toString(),
            kind: active.workerKind,
            policy: effectivePolicy,
            ...(webContext?.guidedBasicMemory && !quarantined && [6, 7].includes(brain.config.nativeArchitecture?.formatVersion ?? 0)
              ? { guidedBasicMemory: true } : {}),
            quarantine: quarantined,
            allowReplay: true,
            contentHash: active.workerContentHash,
            transactionKey: plan.transactionKey,
            idempotencyKey: plan.transactionKey,
            storagePath: this.repository.brainDirectory(brain.id)
          }, ENGINE_REQUEST_NO_DEADLINE, active.signal);
        }
      } catch (error) {
        throw crawlResourcePauseFromEngineError(error) ?? error;
      } finally {
        active?.lease.release();
      }
      if (worker) synchronizeWorkerSummary(brain, worker);
      const returnedKind = active?.noAssets ? "archive" : typeof worker?.source?.kind === "string" && [
        "pdf", "text", "markdown", "code", "json", "csv", "parquet", "arrow", "archive", "sqlite",
        "dataset", "image", "audio", "video", "unknown"
      ].includes(worker.source.kind) ? worker.source.kind as TrainingSource["kind"] : sourceKind;
      const preserveBlob = quarantined || ((brain.config.memoryRecipe ?? "adaptive-retention") === "total-recall" && brain.config.retainSourceText);
      const trainingSource: TrainingSource = {
        id: duplicate?.id ?? randomUUID(),
        name: basename(finalUrl.pathname) || `${finalUrl.hostname}-${sourceKind}`,
        kind: returnedKind,
        bytes: source.bytes,
        learnedIdeas: active?.noAssets ? 0 : worker?.source?.learned_ideas ?? brain.ideas.length - before.ideas,
        learnedConcepts: active?.noAssets ? 0 : worker?.source?.learned_concepts ?? Object.keys(brain.concepts).length - before.concepts,
        learnedSynapses: active?.noAssets ? 0 : worker?.source?.synaptic_update_events ?? worker?.source?.plasticity_events ?? Object.keys(brain.synapses).length - before.synapses,
        learnedParameterSteps: active?.noAssets ? 0 : coverageCount(worker?.source?.parameter_update_steps, 0),
        parametersChanged: active?.noAssets ? false : workerParametersChanged(worker),
        importedAt: new Date().toISOString(),
        rawTextRetained: false,
        contentHash: source.contentHash,
        parserBindingSha256: plan.bindingSha256,
        ...(active?.prepared ? { parserExecution: active.prepared.provenance } : {}),
        blobHash: preserveBlob ? await this.repository.storeFileAsBlob(source.path) : undefined,
        policy: effectivePolicy,
        requestedUrl: webContext?.requestedUrl ?? request.url,
        provenanceUrl: finalUrl.toString(),
        license: "Web source; verify the publisher's terms",
        licenseUrl: finalUrl.toString()
      };
      brain.trainingSources = [...brain.trainingSources.filter(value => value.id !== trainingSource.id), trainingSource];
      brain.journal = [...(brain.journal ?? []), { id: randomUUID(), createdAt: trainingSource.importedAt, kind: "learning",
        summary: active?.noAssets ? `Visited parser-bound web source ${trainingSource.name}; no modality assets were emitted.` :
          quarantined ? `Quarantined parser-bound web source ${trainingSource.name}.` : `Learned parser-bound web source ${trainingSource.name}.`,
        detail: `${plan.inputMediaType ?? "MIME unavailable"}; parser=${plan.binding.pluginId}/${plan.binding.formatId}; binding=${plan.bindingSha256}; ` +
          (active?.noAssets ? "0 assets, 0 neural updates" :
            `${trainingSource.learnedIdeas} ideas, ${trainingSource.learnedConcepts} concepts, ${trainingSource.learnedSynapses} synapses`) }];
      brain = await this.repository.save(brain);
      await active?.prepared?.cleanup().catch(() => undefined);
      await releaseCrawlSourceLease(source);
      return { brain, source: trainingSource, warnings: [
        ...(worker?.warnings ?? []), ...(worker?.source?.warnings ?? []),
        ...(active?.noAssets ? ["The reviewed runtime parser traversed the source but emitted no modality assets; no modality update ran."] : []),
        ...(quarantined ? ["The downloaded parser-bound source is quarantined and has not changed neural parameters."] : [])
      ] };
    }, signal);
  }

  async ingestWeb(request: IngestWebRequest): Promise<IngestResult> {
    request = {
      ...request,
      policy: requireNewDataIngestionPolicy(request.policy ?? "encode")
    };
    if (request.parserSelection !== undefined && !validPluginTrainingFormatSelection(request.parserSelection)) {
      throw new Error("Explicit web parser selection is invalid.");
    }
    const connected = await this.repository.readConnectedMiniForImageIngest?.(request.brainId);
    if (connected) this.connectedMiniWebPolicy(request);
    const url = new URL(request.url);
    const response = await safeFetch(
      url,
      {
        signal: AbortSignal.timeout(120_000),
        headers: {
          Accept: "text/html, text/plain, application/json;q=0.9",
          "User-Agent": CRAWL_USER_AGENT
        }
      },
      5,
      { allowLoopback: true }
    );
    if (!response.ok) throw new Error(`Web ingestion failed with HTTP ${response.status}.`);
    const finalUrl = new URL(response.url);
    await assertSafeRemoteUrl(finalUrl, { allowLoopback: true });
    const spoolDirectory = join(
      this.repository.brainDirectory(request.brainId),
      "datasets",
      "web-spool"
    );
    await mkdir(spoolDirectory, { recursive: true });
    const contentType = response.headers.get("content-type") ?? "";
    const mediaKind = crawledMediaKind(contentType, finalUrl);
    const spoolPath = join(
      spoolDirectory,
      `${randomUUID()}${
        mediaKind
          ? crawledMediaExtension(mediaKind, contentType, finalUrl)
          : ".response"
      }`
    );
    try {
      const bytes = await streamResponseToFile(response, spoolPath, spoolDirectory);
      const pluginParser = await this.resolveWebPluginParser(request, finalUrl, contentType);
      if (pluginParser) {
        return await this.ingestWebPluginSource(
          request,
          finalUrl,
          spoolPath,
          contentType,
          mediaKind ?? "text",
          pluginParser
        );
      }
      if (mediaKind) {
        return await this.ingestCrawledMedia(
          request,
          finalUrl,
          spoolPath,
          contentType,
          mediaKind
        );
      }
      if (!isCrawledText(contentType, finalUrl)) {
        throw new Error(
          `Unsupported web content type ${contentType || "(missing)"}`
        );
      }
      const raw = await readSpoolText(spoolPath, bytes);
      return await this.ingestWebContent(request, finalUrl, raw, contentType);
    } finally {
      await rm(spoolPath, { force: true });
    }
  }

  private async webLeaseDirectory(brainId: string, url: string, context?: WebIngestContext): Promise<string> {
    const root = join(this.repository.brainDirectory(brainId), "datasets", "web-cache");
    if (!context?.cacheNamespace) return root;
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(context.cacheNamespace)) throw new Error("Invalid host-owned web source namespace.");
    const selected = join(root, context.cacheNamespace), lease = `${sha256(url)}.lease.json`;
    const exists = async (path: string): Promise<boolean> => lstat(path).then(() => true, (error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return false; throw error; });
    if (await exists(join(selected, lease))) return selected;
    // Existing exact leases finish at their original transaction identity.
    // Newly admitted pages isolate bytes by owned frontier, not by URL alone.
    return await exists(join(root, lease)) ? root : selected;
  }

  private async ingestWebContent(
    request: IngestWebRequest,
    finalUrl: URL,
    raw: string,
    contentType: string,
    signal?: AbortSignal,
    jobId = "",
    webContext?: WebIngestContext
  ): Promise<IngestResult> {
    return withBrainWrite(this.repository, request.brainId, () =>
      this.ingestWebContentUnlocked(request, finalUrl, raw, contentType, signal, jobId, webContext),
      signal
    );
  }

  private connectedMiniWebPolicy(request: Pick<IngestWebRequest, "policy" | "quarantine" | "parserSelection">): "archive" | "encode" {
    if (request.quarantine !== false || request.policy === "archive") return "archive";
    if ((request.policy ?? "encode") !== "encode")
      throw new Error("Choose Encode for native Connected Mini web learning, or keep the source in quarantine.");
    return "encode";
  }

  /** The original per-brain web writer is already held. Persist the genuine
   * one-file manifest before any native dispatch; resume can adopt its exact
   * receipt without repeating learning or opening another Worker. */
  private async ingestConnectedMiniWebLease(brain: BrainDocument, url: URL, lease: CrawlSourceLease, policy: "archive" | "encode",
    signal: AbortSignal | undefined, jobId: string, context?: WebIngestContext, parser?: WebPluginParserSelectionPlan,
    requestedUrl = url.toString()): Promise<IngestResult> {
    const requireWebSource = async () => {
      signal?.throwIfAborted();
      if (lease.url !== url.toString()) throw new Error("Connected Mini web Encode lost its originally admitted URL.");
      if (parser && (parser.sourceName !== (url.pathname || url.hostname) || normalizeSourceMediaType(lease.contentType) !== parser.inputMediaType))
        throw new Error("Connected Mini web parser lost the original admitted name or MIME.");
      await guardLeasedWebSource(url, lease.contentType, lease, context);
      signal?.throwIfAborted();
    };
    await requireWebSource();
    if (policy === "archive") {
      const result = await this.repository.archiveConnectedMiniWebFile(brain, lease, async () => {
        await requireWebSource();
        if (parser) {
          if (!this.pluginTrainingFormats) throw new Error("The reviewed web parser binding is unavailable.");
          await this.pluginTrainingFormats.validateTrainingFormat(brain.id, parser.binding, { path: parser.sourceName, mediaType: parser.inputMediaType });
        }
      }, signal, parser?.bindingSha256);
      await releaseCrawlSourceLease(lease);
      return { ...result, warnings: [result.source.blobHash
        ? "The web source was saved in quarantine. No native learning ran."
        : "Only the quarantine receipt was saved under this retention setting. No native learning ran."] };
    }
    const binding = lease.connectedMiniDataset;
    if (binding && binding.brainId !== brain.id) throw new Error("Connected Mini web dataset belongs to another brain.");
    const parserSelection = parser ? { pluginId: parser.binding.pluginId, contentSha256: parser.binding.contentSha256,
      formatId: parser.binding.formatId } : undefined;
    const webSource = parser ? { provenanceUrl: url.toString(), requestedUrl: context?.requestedUrl ?? requestedUrl } : undefined;
    const parserWebManifestId = parser && webSource ? sha256(["omni-mini-parser-web-dataset-v1", brain.id, lease.path,
      webSource.provenanceUrl, webSource.requestedUrl, lease.contentHash, parser.bindingSha256].join("\0")) : undefined;
    const readyId = binding?.manifestId ?? (parserWebManifestId && await this.datasets.hasManifest(brain.id, parserWebManifestId) ? parserWebManifestId : undefined);
    const manifest = readyId ? await this.datasets.manifest(brain.id, readyId)
      : await this.datasets.create(brain.id, [lease.path], { signal, ...(parser ? { parserSelection, parserSourceName: parser.sourceName, parserWebManifestId,
        sourceMediaType: parser.inputMediaType ? { source: "http-content-type" as const, value: parser.inputMediaType } : null } : {}) });
    if (manifest.brainId !== brain.id || manifest.discoveredFiles !== 1 || manifest.discoveredBytes !== lease.bytes ||
        manifest.roots.length !== 1 || manifest.roots[0] !== lease.path ||
        manifest.portableSources || manifest.continuationIdentity)
      throw new Error("Connected Mini web Encode needs the original one-file source manifest.");
    let entry: DatasetManifestEntry | undefined;
    for await (const selected of this.datasets.entries(brain.id, manifest.id)) {
      if (entry) throw new Error("Connected Mini web Encode cannot substitute another selected file.");
      entry = selected;
    }
    if (!entry || entry.index !== 0 || entry.path !== lease.path || entry.contentSha256 !== lease.contentHash ||
        entry.bytes !== lease.bytes || entry.rejection || !isDeepStrictEqual(entry.pluginFormat, parser?.binding) ||
        !isDeepStrictEqual(entry.parserSelection, parserSelection) || entry.parserSourceName !== parser?.sourceName ||
        parser !== undefined && (entry.sourceMediaType?.value !== parser.inputMediaType ||
          entry.sourceMediaType !== undefined && entry.sourceMediaType.source !== "http-content-type"))
      throw new Error("Connected Mini web Encode manifest does not match the approved source bytes.");
    if (!binding) lease = await bindConnectedMiniCrawlDataset(lease, brain.id, manifest.id);
    const saved = await this.datasets.progress(brain.id, manifest.id);
    const { cursor, lastEntryReceipt } = saved;
    if (cursor.runId || (cursor.requestedEpochs ?? 1) !== 1 || cursor.nextRecord !== 0 ||
        (cursor.currentEpoch ?? 0) > 1 || (cursor.currentEpoch === 1 && (cursor.state !== "complete" || !lastEntryReceipt)))
      throw new Error("Connected Mini web Encode cannot reset or extend its owned source transaction.");
    const transactionKey = datasetTransactionKey(manifest.id, 0, 0, lease.contentHash, "encode");
    let generation = saved.generation;
    const retain = async (receipt: DatasetEntryReceipt) => {
      const pending = await this.datasets.saveProgress(brain.id, cursor, saved.coverage, receipt, generation);
      generation = pending.generation;
    };
    let active: ActiveWebPluginParser | undefined;
    let completed: { result: IngestResult; receipt: DatasetEntryReceipt };
    try {
      if (parser && !lastEntryReceipt)
        active = await this.acquireWebPluginParser(brain.id, { ...parser, transactionKey }, lease, signal);
      const execution = lastEntryReceipt?.parserExecution ?? active?.prepared?.provenance;
      const effectiveSignal = active?.signal ?? signal;
      if (parser && (active?.noAssets || lastEntryReceipt?.outcome === "no-assets") && execution) {
        completed = await this.ingestConnectedMiniNoAssets(brain, manifest, entry, "encode", 0, transactionKey,
          undefined, execution, lastEntryReceipt, retain, effectiveSignal, requireWebSource, webSource);
      } else if (parser && execution?.outputKind === "media-assets" && connectedMiniDatasetMediaBinding(entry)) {
        const ready = active?.prepared && "path" in active.prepared ? active.prepared : undefined;
        completed = await this.ingestConnectedMiniParserMedia(brain, manifest, entry, "encode", 0, false, jobId, transactionKey,
          undefined, execution, ready, lastEntryReceipt, retain, effectiveSignal, requireWebSource, webSource);
      } else {
        const alias = connectedMiniDatasetParserAlias(entry);
        const evidence = execution ? connectedMiniDatasetParserEvidence(entry, execution) : undefined;
        const ownedPath = evidence ? connectedMiniPreparedJsonlPath(this.repository.brainDirectory(brain.id), transactionKey, evidence) : undefined;
        if (evidence && !lastEntryReceipt && (active?.prepared?.parserFormat !== "jsonl" || active.workerPath !== ownedPath) ||
            parser && !alias && !evidence)
          throw new Error("Connected Mini web Encode requires its exact supported reviewed parser output.");
        completed = await this.ingestConnectedMiniFile(brain, manifest, entry, "encode", 0, false, jobId, transactionKey,
          undefined, lastEntryReceipt, retain, effectiveSignal, true, requireWebSource,
          evidence && ownedPath ? { path: ownedPath, evidence } : undefined, alias, webSource);
      }
    } catch (error) { throw crawlResourcePauseFromEngineError(error) ?? error; }
    finally { active?.lease.release(); }
    const coverage = completed.receipt.coverage;
    if (!coverage?.complete || coverage.processedFiles !== 1 || coverage.processedBytes !== lease.bytes)
      throw new Error("Connected Mini web Encode did not finish its exact selected source.");
    if (cursor.state !== "complete") {
      const updatedAt = new Date().toISOString();
      await this.datasets.saveProgress(brain.id, { ...cursor, requestedEpochs: 1, currentEpoch: 1,
        nextEntry: 0, nextRecord: 0, processedFiles: 1, processedBytes: coverage.processedBytes,
        processedRecords: coverage.processedRecords, state: "complete", updatedAt },
      { ...coverage, requestedEpochs: 1, completedEpochs: 1, updatedAt }, completed.receipt, generation);
    }
    await active?.prepared?.cleanup().catch(() => undefined);
    await releaseCrawlSourceLease(lease);
    return { ...completed.result, source: { ...completed.result.source, provenanceUrl: url.toString(),
      license: "Web source; verify the publisher's terms", licenseUrl: url.toString() } };
  }

  private async ingestWebContentUnlocked(
    request: IngestWebRequest,
    finalUrl: URL,
    raw: string,
    contentType: string,
    signal?: AbortSignal,
    jobId = "",
    webContext?: WebIngestContext
  ): Promise<IngestResult> {
    const connected = await this.repository.readConnectedMiniForImageIngest?.(request.brainId, signal);
    const connectedPolicy = connected ? this.connectedMiniWebPolicy(request) : undefined;
    if (!connected) await this.preflightStart(request.brainId);
    let text = contentType.includes("html") ? htmlToText(raw) : raw.replace(/\0/g, "");
    const webCache = await this.webLeaseDirectory(request.brainId, finalUrl.toString(), webContext);
    const lease = await acquireCrawlSourceLease({
      directory: webCache, url: finalUrl.toString(), kind: "text",
      contentHash: sha256(text), contentType, extension: ".txt", text,
      publication: webContext?.publication, fetchedAt: webContext?.fetchedAt,
    });
    if (lease.kind !== "text") {
      throw new Error("This URL has an unfinished binary learning lease; resume its original source first.");
    }
    text = await readSpoolText(lease.path, lease.bytes);
    contentType = lease.contentType;
    await guardLeasedWebSource(finalUrl, contentType, lease, webContext);
    if (connected && connectedPolicy) return this.ingestConnectedMiniWebLease(connected, finalUrl, lease, connectedPolicy, signal, jobId, webContext);
    const contentHash = lease.contentHash;
    let brain = await this.repository.get(request.brainId);
    const policy = request.policy ?? "encode";
    const quarantined = request.quarantine ?? true;
    const duplicate = await this.repository.trainingSourceByContentHash(
      request.brainId,
      contentHash
    );
    if (duplicate && (quarantined || duplicate.policy !== "archive")) {
      await releaseCrawlSourceLease(lease);
      return {
        brain,
        source: duplicate,
        warnings: ["This web content was already ingested; no duplicate synapses were created."]
      };
    }
    const before = {
      ideas: brain.ideas.length,
      concepts: Object.keys(brain.concepts).length,
      synapses: Object.keys(brain.synapses).length
    };
    let worker: WorkerIngestResult;
    try {
      await this.rebindLearningSource(brain.id, lease.path, finalUrl.toString(), signal);
      worker = await this.engine.request<WorkerIngestResult>(
        "ingest",
        {
          jobId,
          brainId: brain.id,
          url: finalUrl.toString(),
          path: lease.path,
          name: finalUrl.toString(),
          kind: "text",
          policy: quarantined ? "archive" : policy,
          ...(webContext?.guidedBasicMemory && !quarantined && [6, 7].includes(brain.config.nativeArchitecture?.formatVersion ?? 0)
            ? { guidedBasicMemory: true } : {}),
          quarantine: quarantined,
          allowReplay: !quarantined && duplicate?.policy === "archive",
          contentHash,
          storagePath: this.repository.brainDirectory(brain.id)
        },
        ENGINE_REQUEST_NO_DEADLINE,
        signal
      );
    } catch (error) {
      throw crawlResourcePauseFromEngineError(error) ?? error;
    }
    synchronizeWorkerSummary(brain, worker);
    const retainRaw =
      !quarantined &&
      (brain.config.memoryRecipe ?? "adaptive-retention") === "total-recall" &&
      brain.config.retainSourceText;
    const source: TrainingSource = {
      id: duplicate?.id ?? randomUUID(),
      name: finalUrl.hostname + finalUrl.pathname,
      kind: "text",
      bytes: lease.bytes,
      learnedIdeas: worker?.source?.learned_ideas ?? brain.ideas.length - before.ideas,
      learnedConcepts:
        worker?.source?.learned_concepts ??
        Object.keys(brain.concepts).length - before.concepts,
      learnedSynapses:
        worker?.source?.synaptic_update_events ??
        worker?.source?.plasticity_events ??
        Object.keys(brain.synapses).length - before.synapses,
      learnedParameterSteps: coverageCount(worker?.source?.parameter_update_steps, 0),
      parametersChanged: workerParametersChanged(worker),
      importedAt: new Date().toISOString(),
      rawTextRetained: retainRaw,
      rawText: retainRaw ? text : undefined,
      contentHash,
      blobHash:
        (brain.config.memoryRecipe ?? "adaptive-retention") !== "synapses-only" &&
        (quarantined || (brain.config.memoryRecipe ?? "adaptive-retention") === "total-recall")
          ? await this.repository.storeBlob(Buffer.from(raw, "utf8"))
          : undefined,
      policy: quarantined ? "archive" : policy,
      provenanceUrl: finalUrl.toString(),
      license: "Web source; verify the publisher's terms",
      licenseUrl: finalUrl.toString()
    };
    brain.trainingSources = [
      ...brain.trainingSources.filter((value) => value.id !== source.id), source
    ];
    brain = await this.repository.save(brain);
    await releaseCrawlSourceLease(lease);
    return {
      brain,
      source,
      warnings: quarantined
        ? ["The downloaded source is quarantined and has not changed neural parameters."]
        : []
    };
  }

  private async ingestCrawledMedia(
    request: IngestWebRequest,
    finalUrl: URL,
    path: string,
    contentType: string,
    kind: "image" | "audio" | "video",
    signal?: AbortSignal,
    jobId = "",
    webContext?: WebIngestContext
  ): Promise<IngestResult> {
    return withBrainWrite(this.repository, request.brainId, () =>
      this.ingestCrawledMediaUnlocked(request, finalUrl, path, contentType, kind, signal, jobId, webContext),
      signal
    );
  }

  private async ingestCrawledMediaUnlocked(
    request: IngestWebRequest,
    finalUrl: URL,
    path: string,
    contentType: string,
    kind: "image" | "audio" | "video",
    signal?: AbortSignal,
    jobId = "",
    webContext?: WebIngestContext
  ): Promise<IngestResult> {
    const connected = await this.repository.readConnectedMiniForImageIngest?.(request.brainId, signal);
    const connectedPolicy = connected ? this.connectedMiniWebPolicy(request) : undefined;
    if (!connected) await this.preflightStart(request.brainId);
    const lease = await acquireCrawlSourceLease({
      directory: await this.webLeaseDirectory(request.brainId, finalUrl.toString(), webContext),
      url: finalUrl.toString(), kind, contentHash: await hashFile(path), contentType,
      extension: extname(path) || `.${kind}`, sourcePath: path,
      publication: webContext?.publication, fetchedAt: webContext?.fetchedAt,
    });
    if (lease.kind === "text") {
      throw new Error("This URL has an unfinished text learning lease; resume its original source first.");
    }
    const contentHash = lease.contentHash;
    kind = lease.kind;
    contentType = lease.contentType;
    await guardLeasedWebSource(finalUrl, contentType, lease, webContext);
    if (connected && connectedPolicy) return this.ingestConnectedMiniWebLease(connected, finalUrl, lease, connectedPolicy, signal, jobId, webContext);
    let brain = await this.repository.get(request.brainId);
    const policy = request.policy ?? "encode";
    const quarantined = request.quarantine ?? true;
    const duplicate = await this.repository.trainingSourceByContentHash(
      request.brainId,
      contentHash
    );
    if (duplicate && (quarantined || duplicate.policy !== "archive")) {
      await releaseCrawlSourceLease(lease);
      return {
        brain,
        source: duplicate,
        warnings: [
          "This crawled media was already learned; no duplicate synapses were created."
        ]
      };
    }
    const fileInfo = await stat(lease.path);
    const before = {
      ideas: brain.ideas.length,
      concepts: Object.keys(brain.concepts).length,
      synapses: Object.keys(brain.synapses).length
    };
    let worker: WorkerIngestResult;
    try {
      await this.rebindLearningSource(brain.id, lease.path, finalUrl.toString(), signal);
      worker = await this.engine.request<WorkerIngestResult>(
        "ingest",
        {
          jobId,
          brainId: brain.id,
          url: finalUrl.toString(),
          path: lease.path,
          name: finalUrl.toString(),
          kind,
          policy: quarantined ? "archive" : policy,
          quarantine: quarantined,
          allowReplay: !quarantined && duplicate?.policy === "archive",
          contentHash,
          storagePath: this.repository.brainDirectory(brain.id)
        },
        ENGINE_REQUEST_NO_DEADLINE,
        signal
      );
    } catch (error) {
      throw crawlResourcePauseFromEngineError(error) ?? error;
    }
    synchronizeWorkerSummary(brain, worker);
    const effectiveKind =
      worker?.source?.kind === "image" ||
      worker?.source?.kind === "audio" ||
      worker?.source?.kind === "video"
        ? worker.source.kind
        : kind;
    const memoryRecipe = brain.config.memoryRecipe ?? "adaptive-retention";
    // Quarantine keeps bytes only until review; accepted learning under the
    // stable policy retains provenance and neural state, not a source copy.
    const preserveBlob = quarantined ||
      (memoryRecipe === "total-recall" && brain.config.retainSourceText);
    const source: TrainingSource = {
      id: duplicate?.id ?? randomUUID(),
      name: basename(finalUrl.pathname) || `${finalUrl.hostname}-${kind}`,
      kind: effectiveKind,
      bytes: fileInfo.size,
      learnedIdeas:
        worker?.source?.learned_ideas ?? brain.ideas.length - before.ideas,
      learnedConcepts:
        worker?.source?.learned_concepts ??
        Object.keys(brain.concepts).length - before.concepts,
      learnedSynapses:
        worker?.source?.synaptic_update_events ??
        worker?.source?.plasticity_events ??
        Object.keys(brain.synapses).length - before.synapses,
      learnedParameterSteps: coverageCount(worker?.source?.parameter_update_steps, 0),
      parametersChanged: workerParametersChanged(worker),
      importedAt: new Date().toISOString(),
      rawTextRetained: false,
      contentHash,
      blobHash: preserveBlob
        ? await this.repository.storeFileAsBlob(lease.path)
        : undefined,
      policy: quarantined ? "archive" : policy,
      provenanceUrl: finalUrl.toString(),
      license: "Web media source; verify the publisher's terms",
      licenseUrl: finalUrl.toString()
    };
    brain.trainingSources = [
      ...brain.trainingSources.filter((value) => value.id !== source.id), source
    ];
    brain.journal = [
      ...(brain.journal ?? []),
      {
        id: randomUUID(),
        createdAt: source.importedAt,
        kind: "learning",
        summary: quarantined
          ? `Quarantined crawled ${effectiveKind} ${source.name}.`
          : `Learned crawled ${effectiveKind} ${source.name}.`,
        detail:
          `${contentType || "unknown content type"}; ` +
          `${source.learnedIdeas} ideas, ${source.learnedConcepts} concepts, ` +
          `${source.learnedSynapses} synapses`
      }
    ];
    brain = await this.repository.save(brain);
    await releaseCrawlSourceLease(lease);
    return {
      brain,
      source,
      warnings: [
        ...(worker?.warnings ?? []),
        ...(worker?.source?.warnings ?? []),
        ...(quarantined
          ? ["The crawled media is quarantined and has not changed neural parameters."]
          : [])
      ]
    };
  }

  async crawlWeb(
    request: WebCrawlRequest,
    cancelled: () => boolean = () => false,
    progress: (value: number, message: string) => void = () => undefined,
    cancellationSignal?: AbortSignal,
    jobId = "",
    learningControl?: WebCrawlControl,
    guidedBasicMemory = false
  ): Promise<WebCrawlResult> {
    request = {
      ...request,
      policy: requireNewDataIngestionPolicy(request.policy ?? "encode")
    };
    if (request.parserSelection !== undefined && !validPluginTrainingFormatSelection(request.parserSelection)) {
      throw new Error("Explicit crawl parser selection is invalid.");
    }
    const connected = await this.repository.readConnectedMiniForImageIngest?.(request.brainId, cancellationSignal);
    if (connected) this.connectedMiniWebPolicy(request);
    const start = new URL(normalizeLearningUrl(request.url));
    const startUrlClass = await assertSafeRemoteUrl(start, {
      allowLoopback: true
    });
    // Only a crawl explicitly started on loopback may ever visit loopback.
    // This prevents a remote HTTPS page/link from turning the crawler into an
    // internal-network proxy while keeping local development sources useful.
    const allowLoopback = startUrlClass === "loopback";
    const maximumPages =
      request.maxPages === undefined
        ? Number.POSITIVE_INFINITY
        : Math.max(1, Math.round(request.maxPages));
    const maximumDepth =
      request.maxDepth === undefined
        ? Number.POSITIVE_INFINITY
        : Math.max(0, Math.round(request.maxDepth));
    const sameOrigin =
      request.followExternalLinks === true ? false : (request.sameOrigin ?? true);
    const respectRobots = request.respectRobots ?? true;
    const concurrency = Math.max(
      1,
      Math.min(
        32,
        Math.round(request.concurrency ?? availableParallelism())
      )
    );
    const frontier = await CrawlFrontierStore.create(
      this.repository.brainDirectory(request.brainId),
      request.brainId,
      start.toString(),
      request.crawlId,
      request.resume ?? true
    );
    const initialPolicy = frontier.policy() ?? makeWebLearningPolicy(request.constraints ?? {}, request.instructions ?? "", 1);
    const currentPolicy = async (): Promise<WebLearningPolicy> => {
      const policy = learningControl ? await learningControl.policy() : initialPolicy;
      frontier.recordPolicy(policy);
      return policy;
    };
    await currentPolicy();
    const scheduler = new DomainRequestScheduler();
    const robotsByOrigin = new Map<string, Promise<string[]>>();
    const rulesFor = async (url: URL): Promise<string[]> => {
      if (!respectRobots) return [];
      const existing = robotsByOrigin.get(url.origin);
      if (existing) return existing;
      const pending = (async (): Promise<string[]> => {
        let rules: string[] = [];
        try {
          const robotsUrl = new URL("/robots.txt", url.origin);
          const timeout = AbortSignal.timeout(30_000);
          const signal = cancellationSignal
            ? AbortSignal.any([timeout, cancellationSignal])
            : timeout;
          const robotsResponse = await safeFetch(
            robotsUrl,
            {
              signal,
              headers: {
                Accept: "text/plain",
                "User-Agent": CRAWL_USER_AGENT
              }
            },
            5,
            {
              allowLoopback,
              beforeRequest: async (current) => {
                if (current.origin !== url.origin) {
                  throw new CrawlPolicyError(
                    "robots.txt redirected outside its protected origin"
                  );
                }
                return scheduler.acquire(current, signal);
              },
              afterResponse: (current, response) => {
                scheduler.observe(current, response);
              }
            }
          );
          if (robotsResponse.ok) {
            rules = robotsDisallows(
              (await readResponseBounded(robotsResponse, MAX_ROBOTS_BYTES)).toString("utf8")
            );
          } else {
            await robotsResponse.body?.cancel("robots response was not successful").catch(
              () => undefined
            );
          }
        } catch (error) {
          frontier.recordWarning(
            `${url.origin}/robots.txt`,
            `robots.txt could not be read: ${
              error instanceof Error ? error.message : String(error)
            }`
          );
        }
        return rules;
      })();
      robotsByOrigin.set(url.origin, pending);
      return pending;
    };
    const isDisallowed = (url: URL, rules: readonly string[]): boolean =>
      rules.some(
        (prefix) =>
          prefix === "/" ||
          (prefix.length > 1 && `${url.pathname}${url.search}`.startsWith(prefix))
      );
    const assertCrawlPolicy = async (url: URL): Promise<void> => {
      const policy = await currentPolicy();
      if (!webUrlWithinScope(url, policy.constraints)) {
        const provenance = decideWebSource(url.toString(), url, "", publicationFromHtml(""), policy);
        delete provenance.fetchedAt;
        throw new WebScopeExclusion(provenance);
      }
      if (sameOrigin && url.origin !== start.origin) {
        throw new CrawlPolicyError(
          `Redirect target ${url.origin} is outside the same-site crawl origin.`
        );
      }
      const disallowed = await rulesFor(url);
      if (isDisallowed(url, disallowed)) {
        throw new CrawlPolicyError("robots.txt disallows this path");
      }
    };
    const spoolDirectory = join(
      this.repository.brainDirectory(request.brainId),
      "datasets",
      "web-spool"
    );
    await mkdir(spoolDirectory, { recursive: true });
    const recentResults: IngestResult[] = [];
    let stopped = false;
    try {
      while (true) {
        await currentPolicy();
        const before = frontier.counts();
        if (cancelled()) {
          stopped = true;
          break;
        }
        if (before.visited >= maximumPages || before.queued === 0) break;
        const batch = frontier.next(
          Math.min(concurrency, Math.max(1, maximumPages - before.visited))
        );
        if (batch.length === 0) break;
        const fetched = await Promise.all(
          batch.map(async (entry) => {
            const pageUrl = new URL(entry.url);
            try {
              await assertSafeRemoteUrl(pageUrl, { allowLoopback });
              let response: Response | undefined;
              for (let attempt = 0; attempt < 3; attempt += 1) {
                const timeout = AbortSignal.timeout(120_000);
                const signal = cancellationSignal
                  ? AbortSignal.any([timeout, cancellationSignal])
                  : timeout;
                response = await safeFetch(
                  pageUrl,
                  {
                    signal,
                    headers: {
                      Accept:
                        "text/html, text/plain, application/json;q=0.9, " +
                        "image/*;q=0.8, audio/*;q=0.8, video/*;q=0.8",
                      "User-Agent": CRAWL_USER_AGENT
                    }
                  },
                  5,
                  {
                    allowLoopback,
                    beforeRequest: async (current) => {
                      await assertCrawlPolicy(current);
                      return scheduler.acquire(current, signal);
                    },
                    afterResponse: (current, currentResponse) => {
                      scheduler.observe(current, currentResponse);
                    }
                  }
                );
                if (
                  attempt < 2 &&
                  [429, 502, 503, 504].includes(response.status)
                ) {
                  await response.body?.cancel("retrying transient crawl response").catch(
                    () => undefined
                  );
                  response = undefined;
                  continue;
                }
                break;
              }
              if (!response) throw new Error("Web crawl retries were exhausted.");
              if (!response.ok) {
                await response.body?.cancel("crawl response was not successful").catch(
                  () => undefined
                );
                if (response.status >= 400 && response.status < 500 &&
                    ![408, 429].includes(response.status)) {
                  throw new CrawlPolicyError(`HTTP ${response.status}: source rejected`);
                }
                throw new Error(`HTTP ${response.status}: source must be retried`);
              }
              const finalUrl = new URL(response.url);
              await assertSafeRemoteUrl(finalUrl, { allowLoopback });
              await assertCrawlPolicy(finalUrl);
              const contentType = response.headers.get("content-type") ?? "";
              const mediaKind = crawledMediaKind(contentType, finalUrl);
              const bodyPath = join(
                spoolDirectory,
                `${randomUUID()}${
                  mediaKind
                    ? crawledMediaExtension(mediaKind, contentType, finalUrl)
                    : ".response"
                }`
              );
              const bytes = await streamResponseToFile(
                response,
                bodyPath,
                spoolDirectory
              );
              return {
                entry,
                finalUrl,
                contentType,
                mediaKind,
                bodyPath,
                bytes,
                fetchedAt: new Date().toISOString()
              };
            } catch (error) {
              return {
                entry,
                error: error instanceof Error ? error.message : String(error),
                skipped: error instanceof CrawlPolicyError || error instanceof WebScopeExclusion,
                scopeExclusion: error instanceof WebScopeExclusion ? error.provenance : undefined,
                resourcePaused: error instanceof CrawlResourcePause
              };
            }
          })
        );
        const retryAndClean = async (
          pending: typeof fetched
        ): Promise<void> => {
          await Promise.all(
            pending.map(async (remaining) => {
              frontier.retry(remaining.entry.url);
              if ("bodyPath" in remaining && typeof remaining.bodyPath === "string") {
                await rm(remaining.bodyPath, { force: true });
              }
            })
          );
        };
        for (let index = 0; index < fetched.length; index += 1) {
          const page = fetched[index]!;
          if (cancelled()) {
            stopped = true;
            await retryAndClean(fetched.slice(index));
            break;
          }
          if ("error" in page) {
            if (!page.skipped) {
              stopped = true;
              frontier.recordWarning(page.entry.url, page.error || "Crawl fetch failed before ingestion.");
              await retryAndClean(fetched.slice(index));
              break;
            }
            if (page.scopeExclusion) {
              const provenance = { ...page.scopeExclusion, requestedUrl: page.entry.url };
              frontier.excluded(page.entry, provenance);
              await learningControl?.onSource?.(provenance);
            } else frontier.skipped(page.entry.url, page.error);
            continue;
          }
          try {
            const ingestRequest = {
              brainId: request.brainId,
              url: page.finalUrl.toString(),
              policy: request.policy,
              quarantine: request.quarantine ?? true,
              ...(request.parserSelection ? { parserSelection: request.parserSelection } : {})
            };
            let raw: string | undefined;
            if (!page.mediaKind && isCrawledText(page.contentType, page.finalUrl)) raw = await readSpoolText(page.bodyPath, page.bytes);
            // An undated index may lead to dated articles. Discover links even
            // when the index itself cannot be admitted under a date filter.
            if (raw !== undefined && page.entry.depth < maximumDepth && page.contentType.includes("html")) {
              frontier.enqueue(linksFromHtml(raw, page.finalUrl).filter(link => !sameOrigin || link.origin === start.origin)
                .map(link => ({ url: link.toString(), depth: page.entry.depth + 1 })));
            }
            const publication = publicationFromHtml(page.contentType.includes("html") ? raw ?? "" : "");
            let provenance: WebSourceProvenance = decideWebSource(page.entry.url, page.finalUrl, page.contentType,
              publication, await currentPolicy(), page.fetchedAt);
            if (provenance.decision !== "admitted") throw new WebScopeExclusion(provenance);
            const webContext: WebIngestContext = { requestedUrl: page.entry.url, publication, fetchedAt: page.fetchedAt, cacheNamespace: frontier.id,
              policy: currentPolicy, guidedBasicMemory, accepted: value => { provenance = value; } };
            const pluginParser = await this.resolveWebPluginParser(ingestRequest, page.finalUrl, page.contentType);
            const result = pluginParser
              ? await this.ingestWebPluginSource(
                  ingestRequest,
                  page.finalUrl,
                  page.bodyPath,
                  page.contentType,
                  page.mediaKind ?? "text",
                  pluginParser,
                  cancellationSignal,
                  jobId,
                  webContext
                )
              : page.mediaKind
              ? await this.ingestCrawledMedia(
                  ingestRequest,
                  page.finalUrl,
                  page.bodyPath,
                  page.contentType,
                  page.mediaKind,
                  cancellationSignal,
                  jobId,
                  webContext
                )
              : await (async (): Promise<IngestResult> => {
                  if (!isCrawledText(page.contentType, page.finalUrl)) {
                    throw new CrawlPolicyError(
                      `Unsupported crawled content type ${
                        page.contentType || "(missing)"
                      }`
                    );
                  }
                  raw ??= await readSpoolText(page.bodyPath, page.bytes);
                  return this.ingestWebContent(
                    ingestRequest,
                    page.finalUrl,
                    raw,
                    page.contentType,
                    cancellationSignal,
                    jobId,
                    webContext
                  );
                })();
            if (recentResults.length >= CRAWL_DIAGNOSTIC_WINDOW) {
              recentResults.shift();
            }
            recentResults.push(result);
            frontier.provenance(provenance);
            await learningControl?.onSource?.(provenance, result);
            const receiptKind =
              result.source.kind === "image" ||
              result.source.kind === "audio" ||
              result.source.kind === "video"
                ? result.source.kind
                : "text";
            frontier.visited(page.entry.url, result.source.bytes, {
              sourceId: result.source.id,
              sourceName: result.source.name,
              kind: receiptKind,
              bytes: result.source.bytes,
              contentHash: result.source.contentHash,
              learnedIdeas: result.source.learnedIdeas,
              learnedConcepts: result.source.learnedConcepts,
              learnedSynapses: result.source.learnedSynapses,
              warnings: result.warnings
            });
          } catch (error) {
            if (error instanceof WebScopeExclusion) {
              frontier.excluded(page.entry, error.provenance);
              await learningControl?.onSource?.(error.provenance);
              continue;
            }
            if (!(error instanceof CrawlPolicyError)) {
              stopped = true;
              frontier.recordWarning(
                page.entry.url,
                error instanceof Error ? error.message : String(error)
              );
              await retryAndClean(fetched.slice(index));
              break;
            }
            frontier.skipped(
              page.entry.url,
              error instanceof Error ? error.message : String(error)
            );
          } finally {
            await rm(page.bodyPath, { force: true });
          }
        }
        const counts = frontier.counts();
        const denominator = Number.isFinite(maximumPages)
          ? maximumPages
          : Math.max(1, counts.visited + counts.queued);
        progress(
          Math.min(0.99, counts.visited / denominator),
          `Crawled ${counts.visited} pages; ${counts.queued} queued`
        );
        if (stopped) break;
      }
      const counts = frontier.counts();
      const warnings = frontier.warnings(CRAWL_DIAGNOSTIC_WINDOW);
      const coverage: TrainingCoverage = {
        schemaVersion: 1,
        manifestId: frontier.id,
        discoveredFiles: counts.visited + counts.skipped + counts.queued,
        processedFiles: counts.visited,
        rejectedFiles: counts.skipped,
        discoveredRecords: counts.visited + counts.skipped,
        processedRecords: counts.visited,
        rejectedRecords: counts.skipped,
        discoveredBytes: counts.processedBytes,
        processedBytes: counts.processedBytes,
        shards: 0,
        modalityCounts: counts.modalityCounts,
        errors: warnings.map((message) => ({ source: start.toString(), message })),
        errorLog: join("datasets", "crawls", `${frontier.id}.sqlite3`),
        complete:
          !stopped && (counts.queued === 0 || counts.visited >= maximumPages),
        updatedAt: new Date().toISOString()
      };
      learningControl?.onCoverage?.(coverage);
      return {
        crawlId: frontier.id,
        startUrl: start.toString(),
        visited: counts.visited,
        skipped: counts.skipped,
        results: recentResults,
        resultCount: counts.resultCount,
        resultsTruncated: counts.resultCount > recentResults.length,
        resultLog: join("datasets", "crawls", `${frontier.id}.sqlite3`),
        warnings,
        warningCount: counts.warningCount,
        warningsTruncated: counts.warningCount > warnings.length,
        frontierRemaining: counts.queued,
        stopped,
        coverage,
        policy: frontier.policy()
      };
    } finally {
      frontier.close();
    }
  }

  async importUrl(
    request: ImportUrlRequest,
    options: { initializing?: boolean } = {},
    operation?: BrainStorageOperationHooks
  ): Promise<BrainDocument> {
    const downloaded = await this.downloadCatalogArtifactToFile(request, operation);
    try {
      operation?.signal.throwIfAborted();
      return await this.repository.importBundle(downloaded.path, options, operation);
    } finally {
      await rm(downloaded.temporaryDirectory, { recursive: true, force: true });
    }
  }

  private async downloadCatalogArtifactToFile(
    request: ImportUrlRequest,
    operation?: BrainStorageOperationHooks
  ): Promise<{ path: string; finalUrl: URL; temporaryDirectory: string }> {
    await this.repository.initialize();
    return downloadNativeBrainBundle(request, { root: this.repository.root, fetch: safeFetch,
      validateFinalUrl: assertSafeRemoteUrl, operation });
  }

  private async downloadCatalogArtifact(
    request: ImportUrlRequest
  ): Promise<{ data: Buffer; finalUrl: URL }> {
    const url = new URL(request.url);
    const expected = request.expectedSha256?.trim().toLocaleLowerCase();
    if (expected && !/^[a-f0-9]{64}$/.test(expected)) {
      throw new Error("Expected SHA-256 must be 64 hexadecimal characters.");
    }
    const response = await safeFetch(url, {
      signal: AbortSignal.timeout(120_000),
      headers: { Accept: "application/json, application/octet-stream;q=0.9" }
    });
    if (!response.ok) throw new Error(`Catalog download failed with HTTP ${response.status}.`);
    const finalUrl = new URL(response.url);
    await assertSafeRemoteUrl(finalUrl);
    const data = await readResponseBounded(response, MAX_DOWNLOAD_BYTES);
    const actual = sha256(data);
    if (expected && actual !== expected) throw new Error("Catalog bundle checksum verification failed.");
    return { data, finalUrl };
  }

  async loadRecipeBuffer(contents: Buffer, sourceLabel: string): Promise<BuildRecipe> {
    return validateBuildRecipe(contents, sourceLabel);
  }

  async loadRecipeUrl(request: ImportUrlRequest): Promise<BuildRecipe> {
    const { data, finalUrl } = await this.downloadCatalogArtifact(request);
    return this.loadRecipeBuffer(data, finalUrl.toString());
  }

  async listToolPermissions(brainId: string): Promise<ToolPermissionRecord[]> {
    return (await this.toolPermissionPresentation(brainId)).records;
  }

  async toolPermissionPresentation(brainId: string): Promise<{ revision: number; records: ToolPermissionRecord[] }> {
    const snapshot = await this.repository.toolPermissionSnapshot(brainId);
    return { revision: snapshot.revision, records: effectiveToolPermissions(snapshot.records) };
  }

  /** Resolve only actual main-owned tier state, never generated operands. */
  async ultraNativeToolTimingEnabled(brainId: string, turnId?: string): Promise<boolean> {
    const active = turnId ? this.liveChatTurns.get(chatTurnKey(brainId, turnId)) : undefined;
    if (active?.ultraNative !== undefined) return active.ultraNative;
    return (await this.repository.get(brainId, false)).config.nativeArchitecture?.hardwareTier === "ultra-workstation";
  }

  async describeTools(brainId: string): Promise<import("../shared/toolDescriptions").ToolDescriptionPage> {
    const brain = await this.repository.get(brainId, false);
    const actionSchemas = brain.config.nativeArchitecture?.formatVersion === 8 || brain.config.nativeArchitecture?.formatVersion === 9
      ? new Map(CATALOG_ACTION_INPUT_SCHEMAS).set("brain.weights", weightSpaceActionSchemas(true)) : CATALOG_ACTION_INPUT_SCHEMAS;
    return describeRegisteredTools(brainId, await this.listToolPermissions(brainId),
      TOOL_ACTIONS, actionSchemas, this.externalToolSchemas);
  }

  async setToolPermission(
    brainId: string,
    toolId: string,
    level: ToolPermissionLevel,
    requestId: string = randomUUID(),
    expectedRevision?: number,
    beforeCommit?: () => void
  ): Promise<ToolPermissionRecord[]> {
    if (!(["off", "ask", "auto", "full"] as const).includes(level)) {
      throw new Error("Invalid permission level.");
    }
    const id = canonicalToolPermissionId(normalizeToolId(toolId));
    const before = await this.repository.toolPermissionSnapshot(brainId);
    const snapshot = await this.repository.updateToolPermission(
      brainId,
      id,
      before.records.find(record => record.toolId === id)?.label ?? displayToolLabel(id),
      level,
      {
        requestId,
        ...(expectedRevision !== undefined ? { expectedRevision } : {}),
        ...(beforeCommit ? { beforeCommit } : {})
      }
    );
    const previous = before.records.find((record) => record.toolId === id);
    const current = snapshot.records.find((record) => record.toolId === id);
    if (current && (previous?.level !== current.level || previous?.revision !== current.revision)) {
      this.publishToolPermissionChanged({
        brainId,
        toolId: id,
        level: current.level,
        revision: current.revision ?? snapshot.revision
      });
    }
    return effectiveToolPermissions(snapshot.records);
  }

  async ensureToolPermission(
    brainId: string,
    toolId: string,
    level: ToolPermissionLevel,
    requestId: string = randomUUID(),
    displayLabel?: string
  ): Promise<ToolPermissionRecord[]> {
    const id = canonicalToolPermissionId(normalizeToolId(toolId));
    const before = await this.repository.toolPermissionSnapshot(brainId);
    const snapshot = await this.repository.ensureToolPermission(
      brainId,
      id,
      displayLabel?.trim().replace(/[\u0000-\u001f\u007f]/g, " ").slice(0, 256) || displayToolLabel(id),
      level,
      requestId
    );
    const previous = before.records.find((record) => record.toolId === id);
    const current = snapshot.records.find((record) => record.toolId === id);
    if (!previous && current) {
      this.publishToolPermissionChanged({
        brainId,
        toolId: id,
        level: current.level,
        revision: current.revision ?? snapshot.revision
      });
    }
    return effectiveToolPermissions(snapshot.records);
  }

  async reconcileToolPermissionCeiling(
    brainId: string,
    toolId: string,
    level: ToolPermissionLevel,
    requestId: string = randomUUID(),
    displayLabel?: string
  ): Promise<ToolPermissionRecord[]> {
    if (!(["off", "ask", "auto", "full"] as const).includes(level)) {
      throw new Error("Invalid permission level.");
    }
    const id = canonicalToolPermissionId(normalizeToolId(toolId));
    const before = await this.repository.toolPermissionSnapshot(brainId);
    const snapshot = await this.repository.reconcileToolPermissionCeiling(
      brainId,
      id,
      displayLabel?.trim().replace(/[\u0000-\u001f\u007f]/g, " ").slice(0, 256) || displayToolLabel(id),
      level,
      requestId
    );
    const previous = before.records.find((record) => record.toolId === id);
    const current = snapshot.records.find((record) => record.toolId === id);
    if (current && (previous?.level !== current.level || previous?.revision !== current.revision)) {
      this.publishToolPermissionChanged({
        brainId,
        toolId: id,
        level: current.level,
        revision: current.revision ?? snapshot.revision
      });
    }
    return effectiveToolPermissions(snapshot.records);
  }

  private async planMergeFile(
    target: BrainDocument,
    candidate: Omit<MergeFileCandidate, "destinationPath" | "disposition">,
    conflicts: string[]
  ): Promise<MergeFileCandidate | undefined> {
    const destinationRoot =
      candidate.kind === "evidence" ? "evidence" : join("artifacts", "merged");
    const sourceKey = sha256(candidate.sourcePath).slice(0, 12);
    const destinationPath = portableRelative(
      join(destinationRoot, candidate.sha256, `${sourceKey}-${safeMergeName(basename(candidate.sourcePath))}`)
    );
    const absoluteDestination = join(
      this.repository.brainDirectory(target.id),
      ...destinationPath.split("/")
    );
    let disposition: MergeFileCandidate["disposition"] = "copy";
    try {
      const existing = await lstat(absoluteDestination);
      if (
        existing.isSymbolicLink() ||
        !existing.isFile() ||
        existing.size !== candidate.bytes ||
        sha256(await readFile(absoluteDestination)) !== candidate.sha256
      ) {
        conflicts.push(
          `Target file ${destinationPath} does not match its content address and was not overwritten.`
        );
        return undefined;
      }
      disposition = "duplicate";
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    }
    return { ...candidate, destinationPath, disposition };
  }

  private mergeEvidenceDirectory(targetBrainId: string): string {
    return join(
      this.repository.brainDirectory(targetBrainId),
      "activity",
      "merge-plans"
    );
  }

  private async persistMergeEvidencePlan(
    descriptor: StoredMergePlanDescriptor,
    reviewToken: string,
    descriptorJson: string
  ): Promise<void> {
    const directory = this.mergeEvidenceDirectory(descriptor.targetBrainId);
    const existing = await MergeEvidencePlan.openExisting(directory, reviewToken);
    if (existing) {
      try {
        const summary = existing.integrity();
        if (summary.descriptorSha256 !== sha256(descriptorJson)) {
          throw new Error("The reviewed merge token names another evidence plan.");
        }
        return;
      } finally {
        existing.close();
      }
    }
    const builder = await MergeEvidencePlanBuilder.begin(directory, {
      sourceBrainId: descriptor.sourceBrainId,
      targetBrainId: descriptor.targetBrainId,
      sourceUpdatedAt: descriptor.sourceUpdatedAt,
      targetUpdatedAt: descriptor.targetUpdatedAt,
      substrateDigest: descriptor.substrate.digest
    });
    const batch: MergeEvidencePlanEntry[] = [];
    let ordinal = 0;
    let sourceDigest = "0".repeat(64);
    const flush = async (): Promise<void> => {
      if (!batch.length) return;
      const bytes = batch.reduce(
        (sum, entry) => sum + Buffer.byteLength(JSON.stringify(entry.source)),
        0
      );
      await assertDiskReserve(directory, bytes * 3);
      if (!hasTextMemoryHeadroom(bytes)) {
        throw new CrawlResourcePause(
          "Merge evidence planning paused at the memory headroom watermark."
        );
      }
      builder.append(batch.splice(0));
    };
    try {
      const scan = await this.repository.visitNovelTrainingSources(
        descriptor.sourceBrainId,
        descriptor.targetBrainId,
        async (source, fingerprint) => {
          ordinal += 1;
          sourceDigest = sha256(JSON.stringify({
            ordinal,
            fingerprint,
            payloadSha256: sha256(JSON.stringify(source)),
            previousSha256: sourceDigest
          }));
          batch.push({
            sourceSequence: ordinal,
            fingerprint,
            targetSourceId: mergedEvidenceSourceId(
              descriptor.targetBrainId,
              fingerprint,
              source.id
            ),
            source
          });
          if (batch.length >= 100) await flush();
        }
      );
      await flush();
      if (
        scan.novel !== descriptor.newEvidence ||
        sourceDigest !== descriptor.evidenceDigest ||
        builder.summary().evidenceCount !== descriptor.newEvidence
      ) {
        throw new Error("The source evidence changed while its merge plan was built.");
      }
      await builder.commit(reviewToken, sha256(descriptorJson), descriptorJson);
    } catch (error) {
      await builder.abort();
      throw error;
    }
  }

  private async loadStoredMergePlan(
    sourceBrainId: string,
    targetBrainId: string,
    reviewToken: string,
    includeRetainedContext: boolean
  ): Promise<MergePlan | undefined> {
    this.requireInstanceLoaded(targetBrainId);
    await this.preflightStart(targetBrainId);
    const evidence = await MergeEvidencePlan.openExisting(
      this.mergeEvidenceDirectory(targetBrainId),
      reviewToken
    );
    if (!evidence) return undefined;
    let descriptor: StoredMergePlanDescriptor | undefined;
    let evidenceSummary: MergeEvidencePlanSummary;
    try {
      evidenceSummary = evidence.integrity();
      descriptor = evidence.descriptor<StoredMergePlanDescriptor>();
    } finally {
      evidence.close();
    }
    if (
      !descriptor ||
      descriptor.schemaVersion !== 1 ||
      descriptor.sourceBrainId !== sourceBrainId ||
      descriptor.targetBrainId !== targetBrainId ||
      descriptor.preview.reviewToken !== reviewToken ||
      Boolean(descriptor.substrate.retainedContext) !== includeRetainedContext ||
      evidenceSummary.evidenceCount !== descriptor.newEvidence ||
      evidenceSummary.sourceBrainId !== sourceBrainId ||
      evidenceSummary.targetBrainId !== targetBrainId
    ) {
      throw new Error("The persisted merge evidence plan is invalid.");
    }
    const [source, target] = await Promise.all([
      this.repository.get(sourceBrainId),
      this.repository.get(targetBrainId)
    ]);
    if (
      source.updatedAt !== descriptor.sourceUpdatedAt ||
      target.updatedAt !== descriptor.targetUpdatedAt
    ) {
      throw new Error("The merge preview is stale. Review the branch overlay again.");
    }
    const substrate = normalizeMergeSubstratePreview(
      await this.engine.request<unknown>(
        "preview_overlay",
        {
          targetBrainId,
          targetStoragePath: this.repository.brainDirectory(targetBrainId),
          sourceBrainId,
          sourceStoragePath: this.repository.brainDirectory(sourceBrainId),
          ...(includeRetainedContext ? { includeRetainedContext } : {})
        },
        600_000, undefined, "foreground", { requestId: `merge-preview-${randomUUID()}`, brainId: targetBrainId, owner: "system", label: "Reviewing owned fork overlay" }
      ),
      sourceBrainId,
      targetBrainId,
      includeRetainedContext
    );
    if (!substrate || substrate.digest !== descriptor.substrate.digest) {
      throw new Error("The merge preview is stale. Review the branch overlay again.");
    }
    return {
      source,
      target,
      evidenceDigest: descriptor.evidenceDigest,
      newEvidence: descriptor.newEvidence,
      duplicateEvidence: descriptor.duplicateEvidence,
      files: descriptor.files,
      substrate,
      preview: descriptor.preview
    };
  }

  private async buildMergePlan(
    sourceBrainId: string,
    targetBrainId: string,
    includeRetainedContext = false
  ): Promise<MergePlan> {
    if (sourceBrainId === targetBrainId) throw new Error("A brain cannot merge into itself.");
    this.requireInstanceLoaded(targetBrainId);
    await this.preflightStart(targetBrainId);
    const [source, target] = await Promise.all([
      this.repository.get(sourceBrainId),
      this.repository.get(targetBrainId)
    ]);
    const substrate = normalizeMergeSubstratePreview(
      await this.engine.request<unknown>(
        "preview_overlay",
        {
          targetBrainId,
          targetStoragePath: this.repository.brainDirectory(targetBrainId),
          sourceBrainId,
          sourceStoragePath: this.repository.brainDirectory(sourceBrainId),
          ...(includeRetainedContext ? { includeRetainedContext } : {})
        },
        600_000, undefined, "foreground", { requestId: `merge-preview-${randomUUID()}`, brainId: targetBrainId, owner: "system", label: "Reviewing owned fork overlay" }
      ),
      sourceBrainId,
      targetBrainId,
      includeRetainedContext
    );
    if (!substrate) {
      throw new Error(
        "The authoritative neural worker did not return a verifiable fork-overlay preview."
      );
    }
    const conflicts: string[] = [];
    if (source.lineage.rootId !== target.lineage.rootId) {
      conflicts.push(
        "The brains have different immutable origins; only reviewed sparse overlays will merge."
      );
    }
    const changedConcepts = Object.entries(source.concepts).filter(
      ([id, concept]) =>
        target.concepts[id] !== undefined &&
        sha256(JSON.stringify(target.concepts[id])) !== sha256(JSON.stringify(concept))
    ).length;
    const changedSynapses = Object.entries(source.synapses).filter(
      ([id, synapse]) =>
        target.synapses[id] !== undefined &&
        sha256(JSON.stringify(target.synapses[id])) !== sha256(JSON.stringify(synapse))
    ).length;
    if (changedConcepts > 0 || changedSynapses > 0) {
      conflicts.push(
        `${changedConcepts} existing concepts and ${changedSynapses} existing synapses diverged; the target versions will be preserved.`
      );
    }
    if (
      substrate.divergent.neurons > 0 ||
      substrate.divergent.assemblies > 0 ||
      substrate.divergent.synapses > 0
    ) {
      conflicts.push(
        `${substrate.divergent.neurons} authoritative neurons, ` +
        `${substrate.divergent.assemblies} assemblies, and ` +
        `${substrate.divergent.synapses} authoritative synapses diverged; ` +
        "the target versions will be preserved."
      );
    }

    const files: MergeFileCandidate[] = [];
    let skippedFiles = 0;
    let examinedBytes = 0;
    let entryCount = 0;
    const addFile = async (
      candidate: Omit<MergeFileCandidate, "destinationPath" | "disposition">
    ): Promise<void> => {
      if (
        files.length >= MAX_MERGE_FILES ||
        candidate.bytes > MAX_MERGE_FILE_BYTES ||
        examinedBytes + candidate.bytes > MAX_MERGE_TOTAL_BYTES
      ) {
        skippedFiles += 1;
        conflicts.push(
          `Skipped ${candidate.sourcePath}: the reviewed file limit is 512 files, 128 MB each, and 512 MB total.`
        );
        return;
      }
      examinedBytes += candidate.bytes;
      const planned = await this.planMergeFile(target, candidate, conflicts);
      if (planned) files.push(planned);
      else skippedFiles += 1;
    };

    const sourceDirectory = this.repository.brainDirectory(source.id);
    const artifactRoots = [
      { directory: join(sourceDirectory, "artifacts"), label: "artifacts" },
      { directory: join(sourceDirectory, "engine", "artifacts"), label: "engine/artifacts" }
    ];
    for (const root of artifactRoots) {
      const queue: Array<{ path: string; relativePath: string; depth: number }> = [
        { path: root.directory, relativePath: "", depth: 0 }
      ];
      while (queue.length > 0) {
        const next = queue.shift();
        if (!next) break;
        let info;
        try {
          info = await lstat(next.path);
        } catch (error) {
          if ((error as NodeJS.ErrnoException).code === "ENOENT") continue;
          throw error;
        }
        if (info.isSymbolicLink()) {
          skippedFiles += 1;
          conflicts.push(
            `Skipped symbolic link ${portableRelative(join(root.label, next.relativePath))}.`
          );
          continue;
        }
        if (info.isDirectory()) {
          if (next.depth >= 24) {
            skippedFiles += 1;
            conflicts.push(
              `Skipped deep artifact directory ${portableRelative(join(root.label, next.relativePath))}.`
            );
            continue;
          }
          const children = (await readdir(next.path)).sort();
          for (const name of children) {
            entryCount += 1;
            if (entryCount > MAX_MERGE_FILES * 8) {
              skippedFiles += 1;
              conflicts.push("Stopped artifact discovery after 4,096 branch-local entries.");
              queue.length = 0;
              break;
            }
            queue.push({
              path: join(next.path, name),
              relativePath: join(next.relativePath, name),
              depth: next.depth + 1
            });
          }
          continue;
        }
        const sourcePath = portableRelative(join(root.label, next.relativePath));
        if (!info.isFile()) {
          skippedFiles += 1;
          conflicts.push(`Skipped non-regular artifact ${sourcePath}.`);
          continue;
        }
        if (info.size > MAX_MERGE_FILE_BYTES) {
          await addFile({
            kind: "artifact",
            sourcePath,
            sha256: "0".repeat(64),
            bytes: info.size,
            absoluteSourcePath: next.path
          });
          continue;
        }
        const contents = await readFile(next.path);
        await addFile({
          kind: "artifact",
          sourcePath,
          sha256: sha256(contents),
          bytes: contents.byteLength,
          absoluteSourcePath: next.path
        });
      }
    }

    let evidenceDigest = "0".repeat(64);
    let evidenceOrdinal = 0;
    const sourceEvidenceScan = await this.repository.visitNovelTrainingSources(
      sourceBrainId,
      targetBrainId,
      async (sourceEvidence, fingerprint) => {
      evidenceOrdinal += 1;
      evidenceDigest = sha256(JSON.stringify({
        ordinal: evidenceOrdinal,
        fingerprint,
        payloadSha256: sha256(JSON.stringify(sourceEvidence)),
        previousSha256: evidenceDigest
      }));
      if (!retainsMergedBlob(target, sourceEvidence)) return;
      let contents: Buffer | undefined;
      let blobHash: string | undefined;
      let absoluteSourcePath: string | undefined;
      if (sourceEvidence.blobHash) {
        try {
          contents = await this.repository.getBlob(sourceEvidence.blobHash);
          blobHash = sourceEvidence.blobHash;
        } catch {
          skippedFiles += 1;
          conflicts.push(
            `Evidence ${sourceEvidence.name} references a missing or corrupt blob; metadata only will merge.`
          );
          return;
        }
      } else if (
        sourceEvidence.path &&
        pathWithin(sourceDirectory, sourceEvidence.path)
      ) {
        try {
          const info = await lstat(sourceEvidence.path);
          if (info.isFile() && !info.isSymbolicLink()) {
            contents = await readFile(sourceEvidence.path);
            absoluteSourcePath = sourceEvidence.path;
          }
        } catch {
          // Branch-local evidence can be absent after a user removes it. The
          // metadata remains useful and the missing bytes are reported below.
        }
      }
      if (!contents) {
        if (sourceEvidence.path || sourceEvidence.blobHash) {
          skippedFiles += 1;
          conflicts.push(
            `Evidence ${sourceEvidence.name} has no safe retained branch-local file; metadata only will merge.`
          );
        }
        return;
      }
      await addFile({
        kind: "evidence",
        sourcePath: `evidence/${safeMergeName(sourceEvidence.name)}`,
        sha256: sha256(contents),
        bytes: contents.byteLength,
        absoluteSourcePath,
        blobHash,
        evidenceFingerprint: fingerprint
      });
      }
    );

    const targetIdeaFingerprints = new Set(target.ideas.map((idea) => idea.fingerprint));
    const newConceptEntries = Object.entries(source.concepts)
      .filter(([id]) => target.concepts[id] === undefined)
      .sort(([left], [right]) => left.localeCompare(right));
    const newSynapseEntries = Object.entries(source.synapses)
      .filter(([id]) => target.synapses[id] === undefined)
      .sort(([left], [right]) => left.localeCompare(right));
    const newIdeaEntries = source.ideas.filter(
      (idea) => !targetIdeaFingerprints.has(idea.fingerprint)
    );
    const duplicateEvidence = sourceEvidenceScan.total - sourceEvidenceScan.novel;
    const publicFiles = files.map(
      ({ kind, sourcePath, destinationPath, sha256: checksum, bytes, disposition }) => ({
        kind,
        sourcePath,
        destinationPath,
        sha256: checksum,
        bytes,
        disposition
      })
    );
    const boundedConflicts = conflicts.slice(0, MAX_MERGE_CONFLICTS);
    if (conflicts.length > boundedConflicts.length) {
      boundedConflicts.push(
        `${conflicts.length - boundedConflicts.length} additional file warnings were omitted.`
      );
    }
    const reviewDescriptor = {
      sourceBrainId,
      targetBrainId,
      sourceUpdatedAt: source.updatedAt,
      targetUpdatedAt: target.updatedAt,
      concepts: newConceptEntries.map(([id, value]) => [id, sha256(JSON.stringify(value))]),
      synapses: newSynapseEntries.map(([id, value]) => [id, sha256(JSON.stringify(value))]),
      ideas: newIdeaEntries.map((idea) => [
        idea.fingerprint,
        sha256(JSON.stringify(idea))
      ]),
      evidence: {
        count: sourceEvidenceScan.novel,
        digest: evidenceDigest
      },
      files: publicFiles,
      skippedFiles,
      conflicts: boundedConflicts,
      substrate
    };
    const reviewToken = sha256(JSON.stringify(reviewDescriptor));
    const preview: AgentMergePreview = {
      sourceBrainId,
      targetBrainId,
      reviewToken,
      substrate,
      newConcepts: substrate.additions.neurons,
      newIdeas: substrate.additions.assemblies,
      newSynapses: substrate.additions.synapses,
      newEvidence: sourceEvidenceScan.novel,
      duplicateEvidence,
      newFiles: files.filter((file) => file.disposition === "copy").length,
      duplicateFiles: files.filter((file) => file.disposition === "duplicate").length,
      skippedFiles,
      fileBytes: files
        .filter((file) => file.disposition === "copy")
        .reduce((sum, file) => sum + file.bytes, 0),
      files: publicFiles,
      conflicts: boundedConflicts,
      note: substrate.retainedContext
        ? `Merge includes ${substrate.retainedContext.addedTokens} new retained context tokens, alongside reviewed learned overlays. Existing parent context is kept.`
        : "Merge copies reviewed ideas, evidence, content-addressed files, and neural replay overlays. It never averages complete model weights."
    };
    const storedDescriptor: StoredMergePlanDescriptor = {
      schemaVersion: 1,
      sourceBrainId,
      targetBrainId,
      sourceUpdatedAt: source.updatedAt,
      targetUpdatedAt: target.updatedAt,
      evidenceDigest,
      newEvidence: sourceEvidenceScan.novel,
      duplicateEvidence,
      files,
      substrate,
      preview
    };
    await this.persistMergeEvidencePlan(
      storedDescriptor,
      reviewToken,
      JSON.stringify(storedDescriptor)
    );
    return {
      source,
      target,
      evidenceDigest,
      newEvidence: sourceEvidenceScan.novel,
      duplicateEvidence,
      files,
      substrate,
      preview
    };
  }

  private async usesConnectedMiniForkReturn(sourceBrainId: string, targetBrainId: string): Promise<boolean> {
    const connected = await Promise.all([targetBrainId, sourceBrainId].map(async id => {
      const marker = join(this.repository.brainDirectory(id), "engine", "mini-connected-sources", "mini-connected-sources.json");
      try {
        if (!(await lstat(marker)).isFile()) throw new Error("The connected Mini manifest is not an owned regular file.");
        return true;
      }
      catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return false; throw error; }
    }));
    if (connected[0] !== connected[1]) throw new Error("Connected Mini learned return requires both owners to share the original connected layout.");
    return connected[0]!;
  }

  private async prepareConnectedMiniForkReturn(sourceBrainId: string, targetBrainId: string, assertCurrent?: () => Promise<void>, signal?: AbortSignal) {
    const review = await this.repository.readConnectedMiniForkLearnedDelta(targetBrainId, sourceBrainId, signal);
    await assertCurrent?.();
    const { child, parent, childLearned, parentLearned, delta } = review;
    const count = delta.regionalCores.length + Number(Boolean(delta.linkBank));
    const parameterSeal = (source: typeof childLearned) => sha256(JSON.stringify([source.linkBank.parameterSha256,
      ...source.regions.map(region => region.core.parameterSha256)]));
    const reviewToken = sha256(JSON.stringify(["omni-mini-agent-learned-return-1", targetBrainId, sourceBrainId,
      delta.parentRootSha256, delta.childRootSha256, parent.expected.sha256, child.expected.sha256,
      delta.linkBank?.payloadSha256 ?? null, delta.regionalCores.map(role => [role.index, role.core.payloadSha256])]));
    const counts = { neurons: 0, assemblies: 0, synapses: 0, replayExamples: 0 };
    const preview: AgentMergePreview = { sourceBrainId, targetBrainId, reviewToken,
      substrate: { schemaVersion: 1, engineSchemaVersion: 1, digest: reviewToken,
        sourceStateSha256: delta.childRootSha256, targetStateSha256: delta.parentRootSha256,
        sourceParameterSha256: parameterSeal(childLearned), targetParameterSha256: parameterSeal(parentLearned),
        sourceConfigSha256: childLearned.descriptor.sha256, targetConfigSha256: parentLearned.descriptor.sha256,
        sourceCounts: counts, targetCounts: counts, additions: counts, duplicates: counts,
        divergent: { neurons: 0, assemblies: 0, synapses: 0 }, weightsAveraged: false },
      learnedMiniRoles: count,
      newConcepts: 0, newIdeas: 0, newSynapses: 0, newEvidence: 0, duplicateEvidence: 0,
      newFiles: 0, duplicateFiles: 0, skippedFiles: 0, fileBytes: 0, files: [], conflicts: [],
      note: count ? `Return ${count} learned Mini ${count === 1 ? "role" : "roles"} without averaging. Parent chat, working memory, and permissions stay with the parent.`
        : "No new nonconflicting Mini parameter changes to return. Both brains are unchanged." };
    return { review, preview, count };
  }

  private async applyConnectedMiniForkReturn(sourceBrainId: string, targetBrainId: string, reviewToken: string,
    assertCurrent?: () => Promise<void>, signal: AbortSignal = new AbortController().signal): Promise<BrainDocument> {
    const { review, preview, count } = await this.prepareConnectedMiniForkReturn(sourceBrainId, targetBrainId, assertCurrent, signal);
    if (preview.reviewToken !== reviewToken) throw new Error("The saved Mini selection changed after preview; review it again.");
    if (!count) return this.repository.get(targetBrainId, false);
    this.requireRuntimeAdmissionOpen(); this.instanceExecutionGuard?.(targetBrainId);
    await this.engine.claimForeground?.(targetBrainId);
    const token = await this.instanceLifecycle.beginRuntimeReplacement(targetBrainId, randomUUID());
    const { parentLearned, delta } = review;
    const check = async () => {
      signal.throwIfAborted(); this.requireRuntimeAdmissionOpen(); await assertCurrent?.(); signal.throwIfAborted();
      this.instanceLifecycle.requireRuntimeReplacement(token);
    };
    const requireUnloaded = () => {
      signal.throwIfAborted(); this.requireRuntimeAdmissionOpen();
      if (this.instanceLifecycle.runtimeReplacementPhase(token) !== "suspended" || this.engine.pidForBrain(targetBrainId) ||
          this.sharedResources?.activeRuntimeEpoch(targetBrainId) !== undefined || this.instanceLifecycle.isLoaded(targetBrainId))
        throw new Error("The actual retired Mini parent reacquired an owner; no learned Root will be selected.");
    };
    let suspended = false, uncertain = false;
    try {
      await check();
      const pid = this.engine.pidForBrain(targetBrainId), epoch = this.sharedResources?.activeRuntimeEpoch(targetBrainId);
      if (!this.engine.independentBrainWorkers || !pid || epoch === undefined || this.runtimeWorkerEpochs.get(`${targetBrainId}:${pid}`) !== epoch ||
          !this.instanceLifecycle.runtimeReplacementWasLoaded(token) || [...this.liveChatTurns.values()].some(turn => turn.brainId === targetBrainId))
        throw new Error("Connected Mini learned return needs its actual idle dedicated parent Worker and reviewed RAM grant.");
      const requireCurrent = async () => {
        await check();
        if (this.engine.pidForBrain(targetBrainId) !== pid || this.sharedResources?.activeRuntimeEpoch(targetBrainId) !== epoch)
          throw new Error("Connected Mini learned return lost its original worker or RAM grant.");
      };
      this.connectedMiniReturnReplacements.set(targetBrainId, { token, pid, epoch, rootSha256: delta.parentRootSha256,
        architectureSha256: parentLearned.descriptor.sha256, requireCurrent });
      await this.instanceLifecycle.suspendRuntimeReplacement(token);
      suspended = true;
      const operation: BrainStorageOperationHooks = { signal, checkpoint: check,
        checkDisk: async (path, bytes) => { await check(); return requireDiskWrite(path, { operationWriteBytes: bytes }); } };
      return await this.repository.installConnectedMiniForkLearnedDelta(review, operation, requireUnloaded);
    } catch (error) {
      uncertain = error instanceof MiniConnectedLearnedReturnPublicationUncertain;
      throw error;
    } finally {
      this.connectedMiniReturnReplacements.delete(targetBrainId);
      try {
        // Never reopen an uncertain selection or override an intervening Stop.
        if (suspended && !uncertain) { await check(); await this.instanceLifecycle.reloadRuntimeReplacement(token); }
      } catch { /* Durable selection is independent of a deferred or refused reload. */ }
      finally { this.instanceLifecycle.endRuntimeReplacement(token); }
    }
  }

  async previewMerge(sourceBrainId: string, targetBrainId: string, assertCurrent?: () => Promise<void>, includeRetainedContext = false,
    signal?: AbortSignal): Promise<AgentMergePreview> {
    this.requireInstanceLoaded(targetBrainId);
    await assertCurrent?.();
    if (await this.usesConnectedMiniForkReturn(sourceBrainId, targetBrainId))
      return (await this.prepareConnectedMiniForkReturn(sourceBrainId, targetBrainId, assertCurrent, signal)).preview;
    await this.engine.claimForeground?.(targetBrainId);
    return withBrainWrite(this.repository, [sourceBrainId, targetBrainId], async () => {
      await assertCurrent?.();
      if (await this.usesConnectedMiniForkReturn(sourceBrainId, targetBrainId)) throw new Error("The saved architecture changed, review the merge again.");
      return (await this.buildMergePlan(sourceBrainId, targetBrainId, includeRetainedContext)).preview;
    }, signal);
  }

  async merge(
    sourceBrainId: string,
    targetBrainId: string,
    reviewToken: string,
    assertCurrent?: () => Promise<void>,
    includeRetainedContext = false,
    signal?: AbortSignal
  ): Promise<BrainDocument> {
    this.requireInstanceLoaded(targetBrainId);
    await assertCurrent?.();
    if (await this.usesConnectedMiniForkReturn(sourceBrainId, targetBrainId))
      return this.applyConnectedMiniForkReturn(sourceBrainId, targetBrainId, reviewToken, assertCurrent, signal);
    await this.engine.claimForeground?.(targetBrainId);
    return withBrainWrite(this.repository, [sourceBrainId, targetBrainId], async () => {
      await assertCurrent?.();
      if (await this.usesConnectedMiniForkReturn(sourceBrainId, targetBrainId)) throw new Error("The saved architecture changed, review the merge again.");
      return this.mergeUnlocked(sourceBrainId, targetBrainId, reviewToken, includeRetainedContext, assertCurrent, signal);
    }, signal);
  }

  private async applyMergeEvidence(plan: MergePlan): Promise<void> {
    const evidence = await MergeEvidencePlan.open(
      this.mergeEvidenceDirectory(plan.target.id),
      plan.preview.reviewToken
    );
    try {
      if (evidence.summary().evidenceCount === 0) return;
      evidence.startOrResume();
      while (evidence.summary().state !== "complete") {
        const page = evidence.pendingPage(100);
        if (!page.entries.length) {
          throw new Error("The merge evidence cursor ended before its declared coverage.");
        }
        const incomingWriteBytes = page.entries.reduce(
          (sum, entry) => sum + Buffer.byteLength(JSON.stringify(entry.source)) * 3,
          0
        );
        const filesystem = await statfs(this.repository.brainDirectory(plan.target.id));
        const diskFreeBytes = Number(filesystem.bavail) * Number(filesystem.bsize);
        const diskTotalBytes = Number(filesystem.blocks) * Number(filesystem.bsize);
        const diskReserveBytes = Math.max(
          CRAWL_DISK_RESERVE_MINIMUM,
          Math.min(4 * 1024 * 1024 * 1024, Math.floor(diskTotalBytes * 0.02))
        );
        const checkpoint = evidence.checkpointResource({
          diskFreeBytes,
          diskReserveBytes,
          incomingWriteBytes,
          memoryHeadroom: hasTextMemoryHeadroom(incomingWriteBytes)
        });
        if (checkpoint.paused) {
          throw new CrawlResourcePause(
            `${checkpoint.summary.pauseReason} Retry the same reviewed merge to resume.`
          );
        }
        const sources = page.entries.map((row) => {
          const copied = JSON.parse(JSON.stringify(row.source)) as TrainingSource;
          copied.id = row.targetSourceId;
          delete copied.path;
          const evidenceFile = plan.files.find(
            (file) =>
              file.kind === "evidence" &&
              file.evidenceFingerprint === row.fingerprint
          );
          if (evidenceFile) {
            copied.path = join(
              this.repository.brainDirectory(plan.target.id),
              ...evidenceFile.destinationPath.split("/")
            );
            copied.blobHash = evidenceFile.sha256;
          } else {
            delete copied.blobHash;
          }
          const retainRawText =
            (plan.target.config.memoryRecipe ?? "adaptive-retention") === "total-recall" &&
            plan.target.config.retainSourceText;
          if (!retainRawText) {
            copied.rawTextRetained = false;
            delete copied.rawText;
          }
          return copied;
        });
        await this.repository.appendTrainingSourceProjection(plan.target.id, sources);
        evidence.recordApplied(page.entries.at(-1)!.sequence, page.entries.length);
      }
    } finally {
      evidence.close();
    }
  }

  private async validateMergeFiles(plan: MergePlan): Promise<void> {
    for (const file of plan.files) {
      let hash: string;
      if (file.blobHash) {
        hash = sha256(await this.repository.getBlob(file.blobHash));
      } else if (file.absoluteSourcePath) {
        const sourceDirectory = this.repository.brainDirectory(plan.source.id);
        const info = await lstat(file.absoluteSourcePath);
        if (
          !pathWithin(sourceDirectory, file.absoluteSourcePath) ||
          info.isSymbolicLink() ||
          !info.isFile()
        ) {
          throw new Error(`The merge preview is stale: ${file.sourcePath} is unsafe.`);
        }
        hash = sha256(await readFile(file.absoluteSourcePath));
      } else {
        throw new Error(`The merge preview is stale: ${file.sourcePath} is unavailable.`);
      }
      if (hash !== file.sha256) {
        throw new Error(
          `The merge preview is stale: source ${file.sourcePath} changed after review.`
        );
      }
    }
  }

  private async mergeUnlocked(
    sourceBrainId: string,
    targetBrainId: string,
    reviewToken: string,
    includeRetainedContext: boolean,
    assertCurrent?: () => Promise<void>,
    signal?: AbortSignal
  ): Promise<BrainDocument> {
    if (!/^[a-f0-9]{64}$/.test(reviewToken)) {
      throw new Error("A valid merge review token is required.");
    }
    const plan =
      await this.loadStoredMergePlan(sourceBrainId, targetBrainId, reviewToken, includeRetainedContext) ??
      await this.buildMergePlan(sourceBrainId, targetBrainId, includeRetainedContext);
    if (plan.preview.reviewToken !== reviewToken) {
      throw new Error("The merge preview is stale. Review the branch overlay again.");
    }

    await this.validateMergeFiles(plan);
    // Legacy merge inspection can await disk and the model. Keep revoked
    // origin out of its first mutation and recheck before the neural overlay.
    if (assertCurrent) await assertCurrent();
    signal?.throwIfAborted();
    await this.applyMergeEvidence(plan);

    for (const file of plan.files) {
      let hash: string;
      if (file.blobHash) {
        const contents = await this.repository.getBlob(file.blobHash);
        hash = sha256(contents);
      } else if (file.absoluteSourcePath) {
        const sourceDirectory = this.repository.brainDirectory(plan.source.id);
        if (
          !pathWithin(sourceDirectory, file.absoluteSourcePath) ||
          (await lstat(file.absoluteSourcePath)).isSymbolicLink()
        ) {
          throw new Error(`Merge source ${file.sourcePath} is no longer a safe regular file.`);
        }
        const contents = await readFile(file.absoluteSourcePath);
        hash = await this.repository.storeBlob(contents);
      } else {
        throw new Error(`Merge source ${file.sourcePath} is unavailable.`);
      }
      if (hash !== file.sha256) {
        throw new Error(
          `The merge preview is stale: source ${file.sourcePath} changed after review.`
        );
      }
      await this.repository.linkBlobTo(
        hash,
        join(
          this.repository.brainDirectory(plan.target.id),
          ...file.destinationPath.split("/")
        )
      );
    }

    if (assertCurrent) await assertCurrent();
    signal?.throwIfAborted();
    const mergedOverlay = objectRecord(
      await this.engine.request<unknown>(
      "merge_overlay",
      {
        targetBrainId,
        targetStoragePath: this.repository.brainDirectory(targetBrainId),
        sourceBrainId,
        sourceStoragePath: this.repository.brainDirectory(sourceBrainId),
        expectedPreviewDigest: plan.substrate.digest,
        ...(includeRetainedContext ? { includeRetainedContext } : {})
      },
      600_000, undefined, "foreground", { requestId: `merge-overlay-${randomUUID()}`, brainId: targetBrainId, owner: "system", label: "Applying reviewed fork overlay" }
      )
    );
    if (
      !mergedOverlay ||
      mergedOverlay.weightsAveraged !== false ||
      mergedOverlay.reviewedDigest !== plan.substrate.digest ||
      includeRetainedContext && JSON.stringify(normalizeAgentMergeContext(mergedOverlay.retainedContext)) !== JSON.stringify(plan.substrate.retainedContext)
    ) {
      throw new Error(
        "The authoritative worker did not confirm the exact reviewed overlay digest."
      );
    }

    const { source, target } = plan;
    for (const [id, concept] of Object.entries(source.concepts)) {
      if (!target.concepts[id]) {
        target.concepts[id] = JSON.parse(JSON.stringify(concept)) as typeof concept;
      }
    }
    for (const [id, synapse] of Object.entries(source.synapses)) {
      if (!target.synapses[id]) {
        target.synapses[id] = JSON.parse(JSON.stringify(synapse)) as typeof synapse;
      }
    }
    const ideaFingerprints = new Set(target.ideas.map((idea) => idea.fingerprint));
    for (const idea of source.ideas) {
      if (!ideaFingerprints.has(idea.fingerprint)) {
        target.ideas.push(JSON.parse(JSON.stringify(idea)) as typeof idea);
        ideaFingerprints.add(idea.fingerprint);
      }
    }

    const mergedAt = new Date().toISOString();
    const manifest = Buffer.from(
      JSON.stringify(
        {
          schemaVersion: 1,
          sourceBrainId,
          targetBrainId,
          reviewToken,
          authoritativeSubstrateDigest: plan.substrate.digest,
          sourceStateSha256: plan.substrate.sourceStateSha256,
          targetStateSha256: plan.substrate.targetStateSha256,
          mergedAt,
          strategy: "ideas-evidence-files-replay-overlay",
          ...(plan.substrate.retainedContext ? { retainedContext: plan.substrate.retainedContext } : {}),
          wholeModelWeightsAveraged: false,
          evidence: {
            count: plan.newEvidence,
            digest: plan.evidenceDigest
          },
          files: plan.preview.files
        },
        null,
        2
      ),
      "utf8"
    );
    const manifestHash = await this.repository.storeBlob(manifest);
    await this.repository.linkBlobTo(
      manifestHash,
      join(
        this.repository.brainDirectory(target.id),
        "artifacts",
        "merge-manifests",
        `${reviewToken}.json`
      )
    );
    target.journal = [
      ...(target.journal ?? []),
      {
        id: randomUUID(),
        createdAt: mergedAt,
        kind: "fork",
        summary: `Merged reviewed overlays from ${source.name}.`,
        detail: JSON.stringify({
          sourceBrainId: source.id,
          reviewToken,
          authoritativeSubstrateDigest: plan.substrate.digest,
          ideas: plan.preview.newIdeas,
          evidence: plan.preview.newEvidence,
          files: plan.preview.newFiles,
          replay: "neural-overlay",
          weightsAveraged: false
        })
      }
    ];
    return this.repository.save(target);
  }

  async runtimeHealth(id: string): Promise<RuntimeHealth> {
    const brain = await this.repository.get(id);
    const health = await this.engine.healthForBrain(id);
    return {
      runtime: brain.config.runtime,
      ready: health.ready,
      label: health.worker === "python" ? "Omni neural worker" : "Neural worker unavailable",
      detail: health.detail
    };
  }
}

export class RuntimeJobManager extends EventEmitter {
  private readonly trainingLog: TrainingEventRecorder;
  private readonly jobs = new Map<string, JobRecord>();
  private readonly observationSessions = new Map<string, LiveObservationRecord>();
  private readonly initializingBrains = new Set<string>();
  private readonly cancellationControllers = new Map<string, AbortController>();
  private readonly preparationOnlyJobs = new Set<string>();
  private readonly waitingForInstanceLoadJobs = new Set<string>();
  private readonly jobOperations = new Map<string, Promise<void>>();
  private readonly jobCancellationOperations = new Map<string, Promise<RuntimeJob>>();
  private readonly jobResumeLabels = new Map<string, string>();

  constructor(
    private readonly service: BrainService,
    private readonly engine: EngineSupervisor,
    private readonly mediaArtifacts?: MediaArtifactRegistry
  ) {
    super();
    this.trainingLog = new TrainingEventRecorder(typeof service.repository?.appendJournalProjection === "function"
      ? (brainId, entries) => service.repository.appendJournalProjection(brainId, entries) : undefined, (brainId, warning) => {
        const latest = [...this.jobs.values()].filter(job => job.brainId === brainId && ["training", "ingestion", "crawl"].includes(job.kind))
          .sort((left, right) => right.updatedAt.localeCompare(left.updatedAt))[0];
        if (latest) this.emit("event", { job: { ...latest, trainingLogWarning: warning } } satisfies RuntimeJobEvent);
      });
    engine.on("event", (event: EngineEvent) => this.consumeEngineEvent(event));
    engine.on("activity", (event: EngineActivityTransition) => {
      this.consumeEngineActivity(event);
      if (event.method !== "resume_chat" || !["complete", "failed", "cancelled"].includes(event.state)) return;
      for (const record of this.observationSessions.values()) {
        const owner = record.retainedMini;
        if (owner && owner.brainId === event.brainId && owner.turnId === event.turnId) {
          record.retainedMiniEnded = true;
          record.releaseRetainedMini?.();
        }
      }
    });
    service.addInstanceSuspendBoundary?.(async (brainId, report) => {
      const active = this.list(brainId).filter((job) => ["running", "cancelling"].includes(job.state));
      if (active.length) report({ kind: "checkpoint", label: "Waiting for the current learning/media job's supported checkpoint boundary" });
      await Promise.all(active.map((job) => this.jobOperations.get(job.id)).filter(Boolean));
      await this.trainingLog.flush();
      for (const record of this.observationSessions.values()) {
        if (record.session.brainId !== brainId || !["active", "stopping"].includes(record.session.state)) continue;
        const source = record.session.permission.source;
        service.instanceLifecycle.rememberReconnect(brainId, { id: record.session.id,
          kind: source === "mixed" ? "remote-session" : source,
          label: `${source} capture session`, reason: "The session-scoped external capture handle cannot be restored by a native checkpoint. Start a new permitted session explicitly.", permissionRequired: true });
      }
      while ([...this.observationSessions.values()].some((record) => record.session.brainId === brainId && ["starting", "active", "stopping"].includes(record.session.state))) {
        report({ kind: "external-effect", label: "End the live microphone, camera or screen session before Unload. Its external handle requires explicit reconnection." });
        await new Promise<void>((resolve) => setTimeout(resolve, 100));
      }
    });
  }

  list(brainId?: string): RuntimeJob[] {
    return [...this.jobs.values()]
      .filter((job) => !brainId || job.brainId === brainId)
      .sort((left, right) => right.createdAt.localeCompare(left.createdAt))
      .map((job) => ({ ...job, ...(this.trainingLog.warning(job.brainId) ? { trainingLogWarning: this.trainingLog.warning(job.brainId) } : {}) }));
  }

  resumeFullMergeIngestion(request: FullMergeResumeIngestionRequest, sourcePath: string): RuntimeJob {
    const job = this.createJob(request.brainId, "ingestion", "Resuming retained parent source", undefined, "traversing-dataset");
    this.launch(job, () => this.service.resumeFullMergeIngestion(request, sourcePath, job.id,
      this.cancellationControllers.get(job.id)?.signal, (progress, message) => {
        if (job.cancelled) return;
        job.progress = Math.max(0, Math.min(0.99, progress));
        job.label = message;
        job.updatedAt = new Date().toISOString();
        this.publish(job);
      }));
    return { ...job };
  }

  listArtifacts(brainId: string, cursor?: string, limit?: number) {
    return this.mediaArtifacts?.listArtifacts(brainId, cursor, limit) ??
      Promise.resolve({ brainId, artifacts: [], totalArtifacts: 0 });
  }

  beginInitialization(brainId: string): void {
    this.initializingBrains.add(brainId);
  }

  completeInitialization(brainId: string): void {
    this.initializingBrains.delete(brainId);
  }

  isInitializing(brainId: string): boolean {
    return this.initializingBrains.has(brainId);
  }

  isLearning(brainId: string): boolean {
    return this.isInitializing(brainId) || [...this.jobs.values()].some(
      (job) =>
        job.brainId === brainId &&
        ["queued", "running", "cancelling"].includes(job.state) &&
        ["training", "ingestion", "crawl", "image", "audio", "video"].includes(
          job.kind
        )
    );
  }

  async wait(
    jobId: string,
    signal?: AbortSignal,
    timeoutMs = 0
  ): Promise<RuntimeJob> {
    const terminal = new Set<RuntimeJob["state"]>([
      "complete",
      "failed",
      "cancelled"
    ]);
    const current = this.jobs.get(jobId);
    if (!current) throw new Error("The runtime job was not found.");
    if (terminal.has(current.state)) { await this.trainingLog.flush(); return { ...current }; }
    if (signal?.aborted) {
      await this.cancel(jobId);
      throw new Error("Runtime job was cancelled.");
    }

    return new Promise<RuntimeJob>((resolveJob, rejectJob) => {
      let settled = false;
      const cleanup = (): void => {
        if (timer) clearTimeout(timer);
        this.off("event", onEvent);
        signal?.removeEventListener("abort", onAbort);
      };
      const finish = (
        result: { job: RuntimeJob } | { error: Error }
      ): void => {
        if (settled) return;
        settled = true;
        cleanup();
        if ("error" in result) rejectJob(result.error);
        else resolveJob({ ...result.job });
      };
      const onEvent = ({ job }: RuntimeJobEvent): void => {
        if (job.id === jobId && terminal.has(job.state)) finish({ job });
      };
      const cancelAndReject = (message: string): void => {
        if (settled) return;
        settled = true;
        cleanup();
        void this.cancel(jobId)
          .catch(() => undefined)
          .finally(() => rejectJob(new Error(message)));
      };
      const onAbort = (): void => cancelAndReject("Runtime job was cancelled.");
      const timer = timeoutMs === 0
        ? undefined
        : setTimeout(
            () => cancelAndReject("Runtime job timed out."),
            Math.max(1_000, Math.min(86_400_000, Math.round(timeoutMs)))
          );

      this.on("event", onEvent);
      signal?.addEventListener("abort", onAbort, { once: true });

      // The job can finish between the first state check and listener setup.
      const afterSubscription = this.jobs.get(jobId);
      if (afterSubscription && terminal.has(afterSubscription.state)) {
        finish({ job: afterSubscription });
      }
    });
  }

  startIngestion(
    request: DatasetStartRequest,
    seedTelemetry?: TrainingTelemetry,
    connectedMiniProfile = false
  ): RuntimeJob {
    const policy = requireNewDataIngestionPolicy(request.policy ?? "encode");
    return this.startIngestionWithPolicy(request, policy, seedTelemetry, connectedMiniProfile);
  }

  async resumeIngestion(
    request: DatasetStartRequest,
    seedTelemetry?: TrainingTelemetry
  ): Promise<RuntimeJob> {
    if (request.policy !== undefined) {
      return this.startIngestion(
        { ...request, resume: true },
        seedTelemetry
      );
    }
    const persisted = await this.service.datasets.progress(
      request.brainId,
      request.manifestId
    );
    const policy = persisted.lastEntryReceipt?.policy;
    if (!policy) {
      throw new Error(
        "Resuming this dataset requires its original ingestion policy; no completed entry records it yet."
      );
    }
    return this.startIngestionWithPolicy(
      { ...request, resume: true },
      policy,
      seedTelemetry
    );
  }

  private startIngestionWithPolicy(
    request: DatasetStartRequest,
    policy: PersistedDataIngestionPolicy,
    seedTelemetry?: TrainingTelemetry,
    connectedMiniProfile = false
  ): RuntimeJob {
    const epochs = request.epochs ?? 1;
    if (!Number.isSafeInteger(epochs) || epochs < 1) {
      throw new Error("Dataset epochs must be a positive safe integer.");
    }
    const job = this.createJob(
      request.brainId,
      "ingestion",
      "Preparing neural substrate",
      seedTelemetry,
      "preparing-neural-substrate"
    );
    this.launch(job, async () => {
      const signal = this.cancellationControllers.get(job.id)?.signal;
      const connected = await this.service.repository?.readConnectedMiniForImageIngest?.(request.brainId, signal);
      if (connectedMiniProfile && (!connected || epochs !== 1 || request.resume !== true || policy !== "encode"))
        throw new Error("A private Connected Mini profile refresh must resume its original single Encode manifest.");
      if (connected && policy !== "encode")
        throw new Error("Connected Mini dataset jobs require the original whole-file Encode policy.");
      if (!connected && request.resume === false) {
        await this.service.datasets.reset(
          request.brainId,
          request.manifestId,
          epochs
        );
      }
      return this.service.ingestManifest(
        request.brainId,
        request.manifestId,
        policy,
        () => Boolean(job.cancelled),
        (progress, message, detail) => {
          if (job.cancelled) return;
          const atMs = telemetryClockMs();
          const traversalMeasured =
            detail?.traversalMeasured ??
            (detail?.coverage !== undefined && detail.durableBaseline !== true);
          if (
            job.phase === "preparing-neural-substrate" &&
            !traversalMeasured
          ) {
            job.progress = 0;
            job.label = "Preparing neural substrate";
            if (detail) updateIngestionTelemetry(job, detail, atMs);
            job.output = {
              phase: "preparing-neural-substrate",
              manifestId: request.manifestId,
              status: message
            };
            job.updatedAt = new Date(atMs).toISOString();
            this.publish(job);
            return;
          }
          job.phase = "traversing-dataset";
          job.progress = Math.max(job.progress, Math.min(0.99, progress));
          job.label = message;
          updateIngestionTelemetry(job, detail, atMs);
          job.output = {
            phase: "training",
            manifestId: request.manifestId,
            ...(detail?.coverage ? { coverage: detail.coverage } : {}),
            progress: { ...detail }
          };
          job.updatedAt = new Date(atMs).toISOString();
          this.publish(job);
        },
        false,
        epochs,
        !connected,
        job.id,
        signal,
        connectedMiniProfile ? { brainId: request.brainId, manifestId: request.manifestId } : undefined,
        connected && request.resume === false ? true : undefined
      );
    });
    return { ...job };
  }

  startBuildResource(
    request: BuildResourceStartRequest,
    paths: string[],
    onManifestCommitted: (manifestId: string) => Promise<void> = async () => undefined,
    onCompleted: () => Promise<void> = async () => undefined,
    seedTelemetry?: TrainingTelemetry,
    connectedMiniProfile = false
  ): RuntimeJob {
    if (request.policy !== undefined) {
      requireNewDataIngestionPolicy(request.policy);
    }
    const epochs = request.epochs ?? 1;
    if (!Number.isSafeInteger(epochs) || epochs < 1) {
      throw new Error("Dataset epochs must be a positive safe integer.");
    }
    if (paths.length === 0) {
      throw new Error("The selected Build resource has no source paths.");
    }
    const job = this.createJob(
      request.brainId,
      "ingestion",
      "Preparing initial dataset snapshot",
      seedTelemetry
    );
    const controller = this.cancellationControllers.get(job.id)!;
    this.preparationOnlyJobs.add(job.id);
    this.launch(job, async () => {
      const connected = await this.service.repository?.readConnectedMiniForImageIngest?.(request.brainId, controller.signal);
      const policy = request.policy ?? "pretrain";
      if (connectedMiniProfile && (!connected || epochs !== 1 || policy !== "encode"))
        throw new Error("A private Connected Mini profile refresh needs its original native Encode owner.");
      if (connected && policy !== "encode")
        throw new Error("Connected Mini selected materials require the original native Encode path.");
      const manifest = await this.service.previewDataset(
        request.brainId,
        paths,
        {
          signal: controller.signal,
          onProgress: (preview) => {
            if (job.cancelled) return;
            const fileProgress = preview.currentFileBytes
              ? Math.max(
                  0,
                  Math.min(
                    1,
                    (preview.currentFileHashedBytes ?? 0) /
                      preview.currentFileBytes
                  )
                )
              : 0;
            job.progress = Math.max(
              job.progress,
              Math.min(0.11, 0.02 + fileProgress * 0.09)
            );
            job.label = preview.phase === "committing"
              ? "Committing initial dataset snapshot"
              : preview.phase === "hashing"
                ? `Hashing initial source ${preview.hashedFiles + 1}${
                    preview.currentFile ? ` · ${preview.currentFile.slice(-120)}` : ""
                  }`
                : `Discovering initial sources · ${preview.discoveredFiles} found`;
            job.output = { phase: "snapshot", preview };
            job.updatedAt = new Date().toISOString();
            this.publish(job);
          }
        }
      );
      if (job.cancelled) return { manifest, paused: true };
      await onManifestCommitted(manifest.id);
      if (job.cancelled) return { manifest, paused: true };
      this.preparationOnlyJobs.delete(job.id);
      job.progress = Math.max(job.progress, 0.12);
      job.label = `Training on ${manifest.discoveredFiles} committed initial source${
        manifest.discoveredFiles === 1 ? "" : "s"
      }`;
      job.output = {
        phase: "training",
        manifest: {
          id: manifest.id,
          discoveredFiles: manifest.discoveredFiles,
          discoveredBytes: manifest.discoveredBytes,
          manifestHash: manifest.manifestHash
        }
      };
      job.updatedAt = new Date().toISOString();
      this.publish(job);
      const result = await this.service.ingestManifest(
        request.brainId,
        manifest.id,
        policy,
        () => Boolean(job.cancelled),
        (progress, message, detail) => {
          if (job.cancelled) return;
          const atMs = telemetryClockMs();
          job.progress = Math.max(
            job.progress,
            Math.min(0.99, 0.12 + progress * 0.87)
          );
          job.label = message;
          updateIngestionTelemetry(job, detail, atMs);
          job.output = {
            ...(objectRecord(job.output) ?? {}),
            phase: "training",
            ...(detail?.coverage ? { coverage: detail.coverage } : {}),
            progress: { ...detail }
          };
          job.updatedAt = new Date(atMs).toISOString();
          this.publish(job);
        },
        false,
        epochs,
        !connected,
        job.id,
        controller.signal,
        ...(connectedMiniProfile ? [{ brainId: request.brainId, manifestId: manifest.id }] as const : [])
      );
      if (
        !job.cancelled &&
        !incompleteIngestionReason(job, result)
      ) {
        await onCompleted();
      }
      return result;
    });
    return { ...job };
  }

  startCrawl(request: WebCrawlRequest): RuntimeJob {
    if (request.policy !== undefined) {
      requireNewDataIngestionPolicy(request.policy);
    }
    const job = this.createJob(
      request.brainId, "crawl",
      (request.quarantine ?? true)
        ? "Crawling quarantined web sources"
        : "Crawling web sources for neural learning"
    );
    this.launch(job, () =>
      this.service.crawlWeb(
        request,
        () => Boolean(job.cancelled),
        (progress, message) => {
          if (job.cancelled) return;
          job.progress = Math.max(job.progress, Math.min(0.99, progress));
          job.label = message;
          job.updatedAt = new Date().toISOString();
          this.publish(job);
        },
        this.cancellationControllers.get(job.id)?.signal,
        job.id
      )
    );
    return { ...job };
  }

  generate(request: ModalityGenerateRequest): RuntimeJob {
    const normalizedRequest = normalizeModalityGenerateRequest(request);
    const job = this.createJob(
      normalizedRequest.brainId,
      normalizedRequest.modality,
      `Generating ${normalizedRequest.modality}`
    );
    this.launch(job, async () => {
      const retainedSelection = typeof normalizedRequest.neuralActionId === "string";
      if (retainedSelection) await this.service.preflightStart(normalizedRequest.brainId, { selectActiveRuntime: false });
      else await this.service.preflightStart(normalizedRequest.brainId);
      const signal = this.cancellationControllers.get(job.id)?.signal;
      const storagePath = this.service.repository.brainDirectory(normalizedRequest.brainId);
      let inlineClaimRequired = await this.engine.awaitInlineArtifact({ ...normalizedRequest, storagePath }, signal);
      if (inlineClaimRequired instanceof InheritedImaginationContinuationClaim) {
        // The existing loaded owner and resource epoch remain in force. The
        // Worker verifies the current Parent/family and original permission;
        // this status expectation is not an effect or neural Source grant.
        if (!signal) throw new Error("Retained native media has no original cancellable job owner.");
        inlineClaimRequired = await this.engine.continueInheritedImaginationClaim(inlineClaimRequired, signal);
      }
      if (inlineClaimRequired instanceof InheritedImaginationFileClaim) {
        // The original neural thread already committed this artifact. A
        // file-only control/read does not queue another generation behind its
        // own active chat, and missing custody never falls back to generation.
        return this.engine.claimInheritedImaginationArtifact(inlineClaimRequired, { ...normalizedRequest,
          jobId: job.id, storagePath: this.service.repository.brainDirectory(normalizedRequest.brainId) }, signal);
      }
      if (retainedSelection) await this.service.preflightStart(normalizedRequest.brainId);
      const captureOrigin = this.mediaArtifacts?.captureOrigin(`job:${job.brainId}:${job.id}`);
      const spontaneousOutput = captureOrigin?.kind === "spontaneous" ? objectRecord(await this.engine.request("authorize_spontaneous_output", {
        brainId: job.brainId, jobId: job.id, origin: captureOrigin
      }, ENGINE_REQUEST_NO_DEADLINE, signal)) : undefined;
      if (spontaneousOutput && (spontaneousOutput.brainId !== job.brainId || spontaneousOutput.jobId !== job.id ||
          typeof spontaneousOutput.leaseId !== "string" || !/^[a-f0-9]{64}$/.test(spontaneousOutput.leaseId))) throw new Error("Native spontaneous-output ownership was not acknowledged.");
      if (spontaneousOutput) this.mediaArtifacts?.noteSpontaneousOutputLease(job.brainId, job.id, String(spontaneousOutput.leaseId));
      let output: unknown;
      try { output = await this.engine.request<unknown>(
        "generate_modality",
        {
          jobId: job.id,
          ...normalizedRequest,
          ...(inlineClaimRequired ? { inlineClaimRequired: true } : {}),
          ...(spontaneousOutput ? { spontaneousOutputLeaseId: spontaneousOutput.leaseId } : {}),
          storagePath: this.service.repository.brainDirectory(normalizedRequest.brainId)
        },
        3_600_000,
        signal
      ); } catch (error) {
        if (spontaneousOutput && this.service.instanceLifecycle.canRun(job.brainId)) void this.engine.request("discard_spontaneous_output", { brainId: job.brainId, jobId: job.id, leaseId: spontaneousOutput.leaseId }, ENGINE_REQUEST_NO_DEADLINE).catch(() => undefined);
        throw error;
      }
      if (spontaneousOutput && (job.cancelled || signal?.aborted)) {
        void this.engine.request("discard_spontaneous_output", { brainId: job.brainId, jobId: job.id, leaseId: spontaneousOutput.leaseId }, ENGINE_REQUEST_NO_DEADLINE).catch(() => undefined);
      }
      return output;
    });
    return { ...job };
  }

  generateSpeech(value: unknown): RuntimeJob {
    const input = objectRecord(value);
    if (!input || typeof input.brainId !== "string" || typeof input.requestId !== "string" ||
        !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(input.brainId) ||
        !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(input.requestId) ||
        typeof input.text !== "string" || !input.text.trim() || input.text.includes("\0") ||
        (input.rate !== undefined &&
          (typeof input.rate !== "number" || !Number.isFinite(input.rate) || input.rate <= 0))) {
      throw new Error("Invalid same-brain speech waveform request.");
    }
    const request: NeuralSpeechGenerateRequest = {
      brainId: input.brainId, requestId: input.requestId, text: input.text,
      rate: typeof input.rate === "number" ? input.rate : 1
    };
    const job = this.createJob(request.brainId, "audio", "Producing same-brain speech waveform");
    job.speechRequestId = request.requestId;
    this.publish(job);
    this.launch(job, async () => {
      await this.service.preflightStart(request.brainId);
      const output = await this.engine.request("generate_neural_speech", {
        jobId: job.id, brainId: request.brainId, speechRequestId: request.requestId,
        text: request.text, rate: request.rate,
        storagePath: this.service.repository.brainDirectory(request.brainId)
      }, ENGINE_REQUEST_NO_DEADLINE, this.cancellationControllers.get(job.id)?.signal);
      const artifact = objectRecord(output), speech = objectRecord(artifact?.speech);
      if (artifact?.brainId !== request.brainId || artifact?.modality !== "audio" ||
          artifact?.mimeType !== "audio/wav" || speech?.requestId !== request.requestId ||
          speech?.source !== "same-brain-audio-region" || speech?.sameBrain !== true ||
          speech?.textConditioned !== true || speech?.externalModelUsed !== false ||
          speech?.intelligibilityVerified !== false ||
          speech?.textSha256 !== createHash("sha256").update(request.text, "utf8").digest("hex")) {
        throw new Error("The generated waveform is not bound to this exact same-brain speech request.");
      }
      return output;
    });
    return { ...job };
  }

  async startObservation(
    request: LiveObservationSessionStartRequest
  ): Promise<LiveObservationSession> {
    if (
      !request ||
      typeof request.brainId !== "string" ||
      !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(request.brainId)
    ) {
      throw new Error("Invalid live observation brain id.");
    }
    const modalities = Array.isArray(request.modalities)
      ? [...new Set(request.modalities)]
      : [];
    if (
      modalities.length === 0 ||
      modalities.length !== request.modalities.length ||
      modalities.some((value) => !["image", "audio", "video"].includes(value))
    ) {
      throw new Error("Choose one or more distinct live observation modalities.");
    }
    const permission = request.permission;
    if (
      !permission ||
      permission.granted !== true ||
      permission.scope !== "session" ||
      !["camera", "microphone", "screen", "mixed"].includes(permission.source) ||
      typeof permission.grantedAt !== "string" ||
      !Number.isFinite(Date.parse(permission.grantedAt)) ||
      (permission.deviceIdHash !== undefined &&
        !/^[a-f0-9]{64}$/i.test(permission.deviceIdHash))
    ) {
      throw new Error("Trusted session capture permission is required.");
    }
    const permitted = {
      camera: new Set<LiveObservationModality>(["image", "video"]),
      microphone: new Set<LiveObservationModality>(["audio"]),
      screen: new Set<LiveObservationModality>(["image", "video"]),
      mixed: new Set<LiveObservationModality>(["image", "audio", "video"])
    }[permission.source];
    if (modalities.some((value) => !permitted.has(value))) {
      throw new Error("Capture permission does not cover every requested modality.");
    }
    const retention = request.retention ?? "neural";
    if (!(["working", "neural"] as const).includes(retention)) {
      throw new Error("Live observation retention must be working or neural.");
    }
    let ordinaryRefusal: unknown;
    try { this.service.requireInstanceLoaded?.(request.brainId); }
    catch (error) {
      if (retention !== "neural" || modalities.includes("video") || !this.service.instanceLifecycle?.isLoaded?.(request.brainId)) throw error;
      ordinaryRefusal = error;
    }
    const capture = normalizeObservationCapture(request, modalities);
    const transport = liveObservationTransportEnvelope(capture, modalities);
    const maxInFlight = request.maxInFlight ?? transport.maxInFlight;
    if (!Number.isSafeInteger(maxInFlight) || maxInFlight < 1) {
      throw new Error("Live observation maxInFlight must be a positive safe integer.");
    }
    if (maxInFlight > transport.maxInFlight) {
      throw new Error(
        `Live observation maxInFlight exceeds the current resource envelope (${transport.maxInFlight}).`
      );
    }

    const brain = await this.service.repository.get(request.brainId);
    if (brain.readiness.state !== "ready") {
      throw new Error("This mind is still completing its initial learning.");
    }
    if (ordinaryRefusal && brain.config.nativeArchitecture?.formatVersion !== 8) throw ordinaryRefusal;
    const retainedMini = ordinaryRefusal ? await this.service.reviewRetainedMiniLiveObservation(brain) : undefined;
    const sessionId = randomUUID();
    const neuralChatProfile: ConnectedMiniLiveVisualOwner["neuralChatProfile"] = request.retention !== "neural" ? undefined
      : (permission.source === "camera" || permission.source === "screen") && modalities.every(modality => modality !== "audio") ? "visual"
      : permission.source === "microphone" && modalities.length === 1 && modalities[0] === "audio" ? "audio"
      : permission.source === "mixed" && modalities.includes("audio") && modalities.some(modality => modality !== "audio") ? "mixed" : undefined;
    const connectedMiniVisual = brain.config.nativeArchitecture?.formatVersion === 9
      ? await this.service.reviewConnectedMiniLiveVisual(brain, sessionId, retention === "working", neuralChatProfile) : undefined;
    if (connectedMiniVisual) {
      if (modalities.some(modality => modality !== "audio")) {
        const width = request.capture?.width, height = request.capture?.height;
        if (width === undefined || height === undefined || capture.width === undefined || capture.height === undefined ||
            width > capture.width || height > capture.height)
          throw new Error("Connected Mini live capture needs actual camera or screen dimensions within its reviewed envelope.");
        // The stock fallback can reduce the envelope, not invent geometry.
        capture.width = width; capture.height = height;
      }
    }
    if (!retainedMini && !connectedMiniVisual) await this.service.preflightStart(brain.id);
    const storagePath = this.service.repository.brainDirectory(brain.id);
    if (retainedMini) retainedMini.requireRegistration();
    else this.service.requireInstanceLoaded?.(brain.id);
    const captureOwner = retainedMini ?? connectedMiniVisual;
    const capturePermission = { ...(captureOwner ? { source: permission.source, granted: true as const, scope: "session" as const } : permission),
      grantedAt: new Date(permission.grantedAt).toISOString(),
      ...(permission.deviceIdHash ? { deviceIdHash: permission.deviceIdHash.toLocaleLowerCase() } : {}) };
    const registrationFailed = async (error: unknown): Promise<never> => {
      if (captureOwner) await this.engine.requestLiveObservation("cancel_observation", { sessionId, brainId: brain.id, storagePath },
        30_000, captureOwner).catch(() => undefined);
      throw error;
    };
    const baseToolSchemas = connectedMiniVisual ? [] : this.service.neuralToolSchemas(brain);
    const sessionToolSchemas = connectedMiniVisual ? [] : [
      ...baseToolSchemas
        .filter((schema) => schema.id !== "studio.ui" && schema.id !== "device.observe"),
      {
        id: "device.observe",
        actions: ["configure", "snapshot"],
        grant: "auto" as const
      }
    ];
    const worker = await this.engine.requestLiveObservation<Record<string, unknown>>(
      "start_observation",
      {
        sessionId,
        brainId: brain.id,
        storagePath,
        modalities,
        permission: capturePermission,
        retention,
        capture,
        maxPacketBytes: transport.maxPacketBytes,
        maxInFlight,
        toolSchemas: sessionToolSchemas
      },
      60_000,
      ...(captureOwner ? [captureOwner] as const : [] as const)
    ).catch(registrationFailed);
    if (captureOwner && (worker.id !== sessionId || worker.brainId !== brain.id || worker.retention !== retention ||
        !isDeepStrictEqual(worker.modalities, modalities) || !isDeepStrictEqual(worker.permission, capturePermission) ||
        worker.lastSequence !== -1 || worker.packetsAccepted !== 0 || worker.rawPacketsStored !== false ||
        connectedMiniVisual && (worker.maxPacketBytes !== transport.maxPacketBytes ||
          modalities.some(modality => objectRecord(worker.capabilities)?.[`${modality}Neural`] !== true)))) {
      await registrationFailed(new Error("Mini registration has no exact same-session metadata receipt."));
    }
    let releaseRetainedMini: (() => void) | undefined;
    let releaseConnectedMiniCapture: (() => void) | undefined;
    try {
      if (retainedMini) releaseRetainedMini = this.service.registerRetainedMiniLiveObservation(retainedMini);
      if (connectedMiniVisual && (connectedMiniVisual.supportsActiveChat || connectedMiniVisual.beginNeuralChatPause))
        releaseConnectedMiniCapture = this.service.registerConnectedMiniActiveCapture(connectedMiniVisual);
    }
    catch (error) { await registrationFailed(error); }
    const workerCapabilities = objectRecord(worker.capabilities);
    const now = new Date().toISOString();
    const session: LiveObservationSession = {
      id: sessionId,
      brainId: brain.id,
      state: "active",
      modalities,
      permission: capturePermission,
      retention,
      maxInFlight,
      maxPacketBytes: transport.maxPacketBytes,
      inFlight: 0,
      packetsReceived: 0,
      packetsAccepted: 0,
      packetsDroppedBackpressure: 0,
      bytesAccepted: 0,
      lastSequence: -1,
      createdAt:
        typeof worker.createdAt === "string" &&
        Number.isFinite(Date.parse(worker.createdAt))
          ? new Date(worker.createdAt).toISOString()
          : now,
      updatedAt: now,
      capabilities: {
        imageNeural: workerCapabilities?.imageNeural === true,
        audioNeural: workerCapabilities?.audioNeural === true,
        videoNeural: workerCapabilities?.videoNeural === true,
        ...(connectedMiniVisual?.neuralChatProfile ? { retainedNeuralPauseCapture: true as const } : {}),
        ...(connectedMiniVisual && workerCapabilities?.fixedCurrentSnapshotBurst === true ? { fixedCurrentSnapshotBurst: true as const } : {}),
        ...(connectedMiniVisual && workerCapabilities?.measuredConfigure === true ? { measuredConfigure: true as const } : {})
      },
      capture
    };
    this.service.instanceLifecycle?.acknowledgeReconnect(brain.id, [...this.observationSessions.values()]
      .filter((record) => record.session.brainId === brain.id && record.session.permission.source === permission.source &&
        ["stopped", "cancelled"].includes(record.session.state)).map((record) => record.session.id));
    this.observationSessions.set(session.id, {
      session,
      lastReceivedSequence: -1,
      lastReceivedTimestampMs: -1,
      pending: new Set(),
      controls: new Map(),
      controlBurstFrames: new Map(),
      workerPid: captureOwner?.workerPid ?? this.engine.pidForBrain(brain.id),
      ...(connectedMiniVisual ? { connectedMiniVisual } : {}),
      ...(releaseConnectedMiniCapture ? { releaseConnectedMiniCapture } : {}),
      ...(retainedMini ? { retainedMini, releaseRetainedMini } : {})
    });
    this.publishObservation({
      type: "started",
      session: cloneObservationSession(session)
    });
    return cloneObservationSession(session);
  }

  /** Current main-owned microphone lease; a renderer ID never creates a grant. */
  requireNativeAudioCaptureLease(request: NativeAudioCaptureLeaseRequest): { permissionRevision: number; maxBytes: number } {
    const record = this.observationSessions.get(request.sessionId);
    this.service.requireInstanceLoaded(request.brainId);
    if (!record || record.retainedMini || record.connectedMiniVisual || record.session.brainId !== request.brainId || record.session.state !== "active" ||
        record.session.permission.granted !== true || record.session.permission.scope !== "session" ||
        !["microphone", "mixed"].includes(record.session.permission.source) || !record.session.modalities.includes("audio") ||
        record.workerPid !== this.engine.pidForBrain(request.brainId) || !Number.isSafeInteger(request.bytes) || request.bytes < 1 || request.bytes > record.session.maxPacketBytes) {
      throw new Error("Native audio requires this mind's current active microphone capture lease and source/resource byte envelope.");
    }
    if (request.contentSha256) {
      if (!/^[a-f0-9]{64}$/.test(request.contentSha256) || !Number.isSafeInteger(request.sequence) || request.sequence < 0) throw new Error("Native audio capture sequence/hash is invalid.");
      const signature = sha256(JSON.stringify([request.turnId, request.utteranceId, request.capturedAt, request.bytes, request.contentSha256]));
      const claims = record.nativeAudioClaims ??= new Map<number, string>();
      const previous = claims.get(request.sequence);
      if (previous !== undefined && previous !== signature) throw new Error("This microphone sequence already belongs to different audio bytes or a different turn.");
      if (previous === undefined) {
        if (request.sequence <= (record.nativeAudioLastSequence ?? -1)) throw new Error("Microphone utterance sequence must increase.");
        if (!hasTextMemoryHeadroom(2048)) throw new Error("Microphone receipt admission awaits host RAM; this utterance was not silently discarded.");
        claims.set(request.sequence, signature);
        record.nativeAudioLastSequence = request.sequence;
      }
    }
    return { permissionRevision: 1, maxBytes: record.session.maxPacketBytes };
  }

  async pushObservation(
    packet: LiveObservationPacket
  ): Promise<LiveObservationPacketResult> {
    if (!packet || typeof packet.sessionId !== "string") {
      throw new Error("Invalid live observation packet.");
    }
    const record = this.observationSessions.get(packet.sessionId);
    if (!record) throw new Error("The live observation session was not found.");
    if (record.session.state !== "active" || record.retainedMini &&
        (record.retainedMiniEnded || !this.engine.canRouteRetainedMiniLiveObservation(record.retainedMini))) {
      return {
        session: cloneObservationSession(record.session),
        accepted: false,
        reason: "session-stopped"
      };
    }
    if (!record.session.modalities.includes(packet.modality)) {
      throw new Error("The packet modality is not enabled for this session.");
    }
    if (packet.captureRevision !== undefined && packet.captureRevision !== record.session.capture.revision) {
      throw new Error("The live packet belongs to a retired capture revision.");
    }
    if (
      !Number.isSafeInteger(packet.sequence) ||
      packet.sequence < 0 ||
      packet.sequence <= record.lastReceivedSequence
    ) {
      throw new Error("Live packet sequence numbers must increase monotonically.");
    }
    if (
      typeof packet.timestampMs !== "number" ||
      !Number.isFinite(packet.timestampMs) ||
      packet.timestampMs < 0 ||
      packet.timestampMs < record.lastReceivedTimestampMs
    ) {
      throw new Error("Live packet timestamps must not move backwards.");
    }
    const submittedMime = livePacketMimeType(packet.modality, packet.mimeType);
    const mimeType = record.connectedMiniVisual && packet.modality === "audio" ? connectedMiniRecorderMime(submittedMime) ?? submittedMime : submittedMime;
    if (record.retainedMini && !(packet.modality === "image" ? mimeType === "image/png" :
      packet.modality === "audio" && /^audio\/(?:x-)?pcm-(?:s16|f32)le$/.test(mimeType))) {
      throw new Error("Retained Mini observation accepts only its exact live PNG or PCM packet.");
    }
    const bytes = livePacketBytes(packet.data);
    if (bytes.length < 1 || bytes.length > record.session.maxPacketBytes) {
      throw new Error(
        `A live observation packet must contain 1 to ${record.session.maxPacketBytes} bytes under the current source/resource envelope.`
      );
    }
    const rawSettings = packet.settings ?? {};
    const settings: Record<string, unknown> = Object.fromEntries(
      Object.entries(rawSettings).filter(([key, value]) => {
        if (
          [
            "sampleRate",
            "channels",
            "width",
            "height",
            "durationMs",
            "burstCount"
          ].includes(key)
        ) {
          return Number.isSafeInteger(value) && Number(value) > 0;
        }
        if (key === "burstIndex") {
          return Number.isSafeInteger(value) && Number(value) >= 0;
        }
        if (key === "observationControlId") {
          return typeof value === "string" && /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(value);
        }
        if (key === "resolutionMode") {
          return typeof value === "string" && ["native", "current", "custom"].includes(value);
        }
        return false;
      })
    );
    if (record.connectedMiniVisual) {
      if (packet.modality === "audio") {
        if (Object.keys(settings).some(key => !["sampleRate", "channels", "durationMs"].includes(key)) ||
            (mimeType.includes("pcm-") && (settings.sampleRate === undefined || settings.channels === undefined)))
          throw new Error("Connected Mini microphone packets require the original encoded clip or explicitly measured raw PCM.");
      } else if (settings.width !== record.session.capture.width || settings.height !== record.session.capture.height) {
        throw new Error("Connected Mini visual packet changed its originally registered capture dimensions.");
      }
    }
    const controlId = settings.observationControlId;
    if (record.connectedMiniBurst?.unchangedRootSha256 && typeof controlId !== "string")
      return { session: cloneObservationSession(record.session), accepted: false, reason: "backpressure" };
    if (record.connectedMiniConfigure?.unchangedRootSha256 && record.controls.get(record.connectedMiniConfigure.controlId)?.state !== "applied")
      return { session: cloneObservationSession(record.session), accepted: false, reason: "backpressure" };
    if (typeof controlId === "string") {
      const control = record.controls.get(controlId);
      const burstIndex = settings.burstIndex;
      const burstCount = settings.burstCount;
      if (
        !control ||
        control.kind !== "snapshot" ||
        control.state !== "requested" ||
        !Number.isSafeInteger(burstIndex) ||
        !Number.isSafeInteger(burstCount) ||
        Number(burstIndex) < 0 ||
        Number(burstCount) < 1 ||
        Number(burstIndex) >= Number(burstCount)
      ) {
        throw new Error("Invalid or inactive observation snapshot burst.");
      }
      const requestedCount = control.requested.burstCount;
      if (requestedCount !== undefined && requestedCount !== burstCount) {
        throw new Error("Snapshot burst count differs from the audited request.");
      }
      if (record.connectedMiniVisual && (record.connectedMiniBurst?.controlId !== controlId ||
          settings.resolutionMode !== "current" || burstIndex !== record.connectedMiniBurst.accepted))
        throw new Error("Connected Mini snapshot packet is not the next frame in its current-resolution burst.");
    }
    record.lastReceivedSequence = packet.sequence;
    record.lastReceivedTimestampMs = packet.timestampMs;
    record.session.packetsReceived += 1;
    record.session.updatedAt = new Date().toISOString();

    if (record.session.inFlight >= record.session.maxInFlight) {
      record.session.packetsDroppedBackpressure += 1;
      const result: LiveObservationPacketResult = {
        session: cloneObservationSession(record.session),
        accepted: false,
        reason: "backpressure"
      };
      this.publishObservation({
        type: "backpressure",
        session: cloneObservationSession(record.session),
        packet: result
      });
      return result;
    }

    record.session.inFlight += 1;
    const operation = this.deliverObservationPacket(
      record,
      packet,
      bytes,
      mimeType,
      settings
    );
    record.pending.add(operation);
    try {
      return await operation;
    } finally {
      record.pending.delete(operation);
      record.session.inFlight = Math.max(0, record.session.inFlight - 1);
      record.session.updatedAt = new Date().toISOString();
    }
  }

  async stopObservation(sessionId: string): Promise<LiveObservationSession> {
    return this.finishObservation(sessionId, false);
  }

  async cancelObservation(sessionId: string): Promise<LiveObservationSession> {
    return this.finishObservation(sessionId, true);
  }

  async requestObservationControl(
    request: LiveObservationControlRequest
  ): Promise<LiveObservationControl> {
    const record = this.observationSessions.get(request.sessionId);
    if (!record || record.session.state !== "active") {
      throw new Error("The active live observation session was not found.");
    }
    if (record.retainedMini) throw new Error("This Mini session is pinned to its original capture settings.");
    if (!(["configure", "snapshot"] as const).includes(request.kind)) {
      throw new Error("Invalid live observation control kind.");
    }
    if (record.connectedMiniVisual) {
      const requested = request.requested, rate = record.session.capture.sourceNativeFps ?? record.session.capture.fps ?? 1;
      if (record.connectedMiniConfigure || record.connectedMiniBurst || [...record.controls.values()].some(control => control.state === "requested"))
        throw new Error("Finish this Connected Mini's original capture control first.");
      if (request.kind === "configure") {
        const capture = record.session.capture, original = exactCaptureGeometry(capture);
        const duration = { fallback: 15_000, balanced: 30_000, high: 60_000, native: 120_000 }[capture.benchmarkClass];
        const width = optionalPositiveSafeInteger(requested?.width, "Capture width"), height = optionalPositiveSafeInteger(requested?.height, "Capture height"),
          fps = optionalPositiveSafeInteger(requested?.fps, "Capture FPS"), durationMs = optionalPositiveSafeInteger(requested?.durationMs, "Configure duration");
        if (record.session.capabilities.measuredConfigure !== true || !requested || !["auto", "motion", "balanced", "detail"].includes(requested.mode ?? "") ||
            Object.keys(requested).sort().join(",") !== "durationMs,fps,height,mode,width" || !width || !height || !fps || !durationMs ||
            width % 2 || height % 2 || width > (capture.sourceNativeWidth ?? original.width) || height > (capture.sourceNativeHeight ?? original.height) ||
            fps > (capture.sourceNativeFps ?? original.fps) || durationMs > duration ||
            BigInt(width) * BigInt(height) * BigInt(fps) > BigInt(original.width) * BigInt(original.height) * BigInt(original.fps))
          throw new Error("Connected Mini Configure must stay inside its original measured source and pixel-rate envelope.");
        if (record.session.retention === "working" && (requested.mode !== original.mode || fps !== original.fps ||
            width === original.width && height === original.height))
          throw new Error("Connected Mini Working-only Configure changes resolution only, at the existing capture mode and frame rate.");
      } else if (record.session.capabilities.fixedCurrentSnapshotBurst !== true || requested?.resolutionMode !== "current" ||
          Object.keys(requested).some(key => !["resolutionMode", "burstCount", "intervalMs"].includes(key)) ||
          !Number.isSafeInteger(requested.burstCount) || requested.burstCount! < 1 || requested.burstCount! > 5 * rate ||
          !Number.isSafeInteger(requested.intervalMs) || requested.intervalMs! < 1)
        throw new Error("Connected Mini accepts one explicit human snapshot burst at its current negotiated resolution.");
    }
    const actions: StructuredAction[] = [
      {
        kind: "tool",
        source: "human",
        toolId: "device.observe",
        action: request.kind,
        arguments: request.requested ?? {}
      }
    ];
    const control = this.controlsFromObservationActions(
      record,
      actions,
      "human"
    )[0];
    if (!control) throw new Error("Invalid live observation control request.");
    if (record.connectedMiniVisual) {
      try {
        if (control.kind === "configure") {
          const geometry = exactCaptureGeometry(record.session.capture), revision = record.session.capture.revision;
          const unchangedRootSha256 = await this.sendConnectedMiniConfigure(record, control, geometry, revision);
          record.connectedMiniConfigure = { controlId: control.id, original: geometry, revision, unchangedRootSha256 };
        } else {
          const scope = await this.sendConnectedMiniSnapshotControl(record, control, 0, "0".repeat(64));
          record.connectedMiniBurst = { controlId: control.id, accepted: 0, sha256: "0".repeat(64), ...scope };
        }
      } catch (error) {
        record.controls.delete(control.id);
        throw error;
      }
    } else await this.engine.requestLiveObservation("resolve_observation_control", {
      brainId: record.session.brainId, storagePath: this.service.repository.brainDirectory(record.session.brainId),
      sessionId: record.session.id, control
    }, 30_000);
    this.publishObservation({
      type: "control",
      session: cloneObservationSession(record.session),
      control
    });
    return control;
  }

  async resolveObservationControl(
    resolution: LiveObservationControlResolution
  ): Promise<LiveObservationControl> {
    if (!resolution || typeof resolution !== "object") {
      throw new Error("Invalid live observation control resolution.");
    }
    const record = this.observationSessions.get(resolution.sessionId);
    if (!record || record.session.state !== "active") {
      throw new Error("The active live observation session was not found.");
    }
    const active = record.controls.get(resolution.controlId);
    const control = record.connectedMiniVisual && active ? { ...active } : active;
    const validTransition = Boolean(
      control &&
        ((control.state === "requested" && resolution.state !== "reverted") ||
          (control.state === "applied" && resolution.state === "reverted"))
    );
    if (!control || !validTransition) {
      throw new Error("The pending live observation control was not found.");
    }
    if (!(["applied", "rejected", "cancelled", "reverted"] as const).includes(resolution.state)) {
      throw new Error("Invalid live observation control state.");
    }
    const now = new Date().toISOString();
    if (resolution.state === "applied" || resolution.state === "reverted") {
      const raw = resolution.actual;
      if (!raw) throw new Error("Resolved capture control requires actual values.");
      const mode = raw.mode;
      if (!(["auto", "motion", "balanced", "detail"] as const).includes(mode)) {
        throw new Error("Applied capture control has an invalid mode.");
      }
      const width = optionalPositiveSafeInteger(raw.width, "Applied capture width");
      const height = optionalPositiveSafeInteger(raw.height, "Applied capture height");
      const fps = optionalPositiveSafeInteger(raw.fps, "Applied capture FPS");
      const burstCount = optionalPositiveSafeInteger(raw.burstCount, "Applied burst count");
      const intervalMs = optionalPositiveSafeInteger(raw.intervalMs, "Applied burst interval");
      const durationMs = optionalPositiveSafeInteger(raw.durationMs, "Applied control duration");
      const resolutionMode =
        typeof raw.resolutionMode === "string" &&
        ["native", "current", "custom"].includes(raw.resolutionMode)
          ? raw.resolutionMode as "native" | "current" | "custom"
          : undefined;
      const nativeWidth = record.session.capture.sourceNativeWidth;
      const nativeHeight = record.session.capture.sourceNativeHeight;
      const nativeFps = record.session.capture.sourceNativeFps;
      if (
        (nativeWidth !== undefined && width !== undefined && width > nativeWidth) ||
        (nativeHeight !== undefined && height !== undefined && height > nativeHeight) ||
        (nativeFps !== undefined && fps !== undefined && fps > nativeFps)
      ) {
        throw new Error("Applied capture control exceeds source-native bounds.");
      }
      if (
        control.kind === "snapshot" &&
        (resolutionMode === undefined ||
          width === undefined ||
          height === undefined ||
          burstCount === undefined ||
          intervalMs === undefined)
      ) {
        throw new Error(
          "Applied snapshots require a negotiated resolution and multi-frame burst."
        );
      }
      if (control.kind === "snapshot") {
        const acceptedFrames = record.controlBurstFrames.get(control.id) ?? new Set<number>();
        if (acceptedFrames.size !== burstCount) {
          throw new Error(
            "Snapshot cannot be applied until every audited burst frame enters the brain."
          );
        }
      }
      if (
        control.kind === "snapshot" &&
        resolutionMode === "native" &&
        ((nativeWidth !== undefined && width !== nativeWidth) ||
          (nativeHeight !== undefined && height !== nativeHeight))
      ) {
        throw new Error("Native snapshot dimensions must match the source.");
      }
      if (
        resolution.state === "applied" &&
        control.kind === "configure" &&
        durationMs === undefined
      ) {
        throw new Error("Applied temporary capture configuration requires a duration.");
      }
      if (resolution.state === "reverted" && control.kind !== "configure") {
        throw new Error("Only temporary capture configuration can be reverted.");
      }
      const revision = record.session.capture.revision + (record.connectedMiniVisual && control.kind === "snapshot" ? 0 : 1);
      if (record.connectedMiniVisual && control.kind === "configure") {
        const selected = record.connectedMiniConfigure, requested = control.requested;
        if (selected?.controlId !== control.id) throw new Error("Connected Mini Configure lost its original measured request.");
        const expected = resolution.state === "applied" ? { mode: requested.mode, width: requested.width, height: requested.height,
          fps: requested.fps, durationMs: requested.durationMs, revertToRevision: selected.revision, revision } : { ...selected.original, revision };
        if (!isDeepStrictEqual(raw, expected)) throw new Error("Connected Mini refused an unreviewed or fallback capture geometry.");
      }
      control.actual = {
        mode,
        ...(width !== undefined ? { width } : {}),
        ...(height !== undefined ? { height } : {}),
        ...(fps !== undefined ? { fps } : {}),
        ...(control.kind === "snapshot" && resolutionMode === "native"
          ? { fullResolution: true as const }
          : {}),
        ...(resolutionMode !== undefined ? { resolutionMode } : {}),
        ...(burstCount !== undefined ? { burstCount } : {}),
        ...(intervalMs !== undefined ? { intervalMs } : {}),
        ...(durationMs !== undefined ? { durationMs } : {}),
        ...(resolution.state === "applied" && control.kind === "configure"
          ? { revertToRevision: record.session.capture.revision }
          : {}),
        revision
      };
      if (control.kind === "configure" && !record.connectedMiniVisual) {
        record.session.capture = {
          ...record.session.capture,
          mode,
          ...(width !== undefined ? { width } : {}),
          ...(height !== undefined ? { height } : {}),
          ...(fps !== undefined ? { fps } : {}),
          revision
        };
      } else {
        if (!record.connectedMiniVisual) record.session.capture.revision = revision;
      }
    }
    control.state = resolution.state;
    control.reason = boundedWorkerText(resolution.reason, 500);
    control.updatedAt = now;
    record.session.updatedAt = now;
    if (record.connectedMiniVisual) {
      if (control.kind === "configure") {
        if (record.connectedMiniConfigure?.controlId !== control.id) throw new Error("Connected Mini Configure has no exact active control.");
        const changed = control.state === "applied" || control.state === "reverted";
        if (!changed && resolution.actual !== undefined) throw new Error("Unapplied Configure cannot claim changed settings.");
        const capture = record.session.capture, actual = control.actual;
        const geometry = exactCaptureGeometry(changed && actual ? { ...capture, ...actual } : capture);
        const revision = capture.revision + (changed ? 1 : 0);
        await this.sendConnectedMiniConfigure(record, control, geometry, revision, record.connectedMiniConfigure.unchangedRootSha256);
        if (changed) record.session.capture = { ...capture, ...geometry, revision };
        if (control.state === "applied") record.controls.set(control.id, control);
        else { record.connectedMiniConfigure = undefined; record.controls.delete(control.id); }
      } else {
        const burst = record.connectedMiniBurst;
        if (!burst || burst.controlId !== control.id) throw new Error("Connected Mini snapshot has no exact active native burst.");
        try {
          await this.sendConnectedMiniSnapshotControl(record, control, burst.accepted, burst.sha256, burst.unchangedRootSha256, burst.activeChat);
        } catch (error) {
          if (burst.activeChat && error instanceof ConnectedMiniWorkingSnapshotWireExpired && record.connectedMiniBurst === burst)
            this.retireConnectedMiniBurst(record, control.id);
          throw error;
        }
        this.retireConnectedMiniBurst(record, control.id);
      }
    } else await this.engine.requestLiveObservation("resolve_observation_control", {
      brainId: record.session.brainId, storagePath: this.service.repository.brainDirectory(record.session.brainId),
      sessionId: record.session.id, control
    }, 30_000);
    const resolved = {
      ...control,
      requested: { ...control.requested },
      ...(control.actual ? { actual: { ...control.actual } } : {})
    };
    this.publishObservation({
      type: "control",
      session: cloneObservationSession(record.session),
      control: resolved
    });
    return resolved;
  }

  private retireConnectedMiniBurst(record: LiveObservationRecord, controlId: string): void {
    if (record.connectedMiniBurst?.controlId !== controlId) return;
    record.connectedMiniBurst = undefined;
    record.controls.delete(controlId);
    record.controlBurstFrames.delete(controlId);
  }

  private async sendConnectedMiniSnapshotControl(record: LiveObservationRecord, control: LiveObservationControl,
    accepted: number, framesSha256: string, expectedUnchangedRoot?: string, expected?: ConnectedMiniWorkingSnapshotWire):
    Promise<{ unchangedRootSha256?: string; activeChat?: ConnectedMiniWorkingSnapshotWire }> {
    const owner = record.connectedMiniVisual, capture = record.session.capture;
    const working = record.session.retention === "working";
    if (!owner || capture.width === undefined || capture.height === undefined || record.session.state !== "active" ||
        working && control.state !== "requested" && expectedUnchangedRoot === undefined)
      throw new Error("Connected Mini snapshot lost its exact active capture session.");
    const operation = this.engine.requestLiveObservation("resolve_observation_control", { brainId: owner.brainId,
      storagePath: this.service.repository.brainDirectory(owner.brainId), sessionId: owner.sessionId, control }, 30_000, owner,
      ...(expected ? [expected] as const : [] as const));
    record.pending.add(operation);
    try {
      const ack = objectRecord(await operation);
      const root = working ? ack?.unchangedRootSha256 : ack?.selectedRootSha256;
      const active = objectRecord(ack?.activeChat);
      const activeChat = working && active && typeof active.turnId === "string" && typeof active.requestId === "string" &&
          active.cursorChanged === false && active.replyConditioned === false ? { turnId: active.turnId, requestId: active.requestId } : undefined;
      if (ack?.format !== (working ? "omni-mini-connected-working-snapshot-control" : "omni-mini-connected-snapshot-control") ||
          ack.version !== 1 || ack.brainId !== owner.brainId ||
          ack.sessionId !== owner.sessionId || ack.controlId !== control.id || ack.state !== control.state ||
          ack.captureRevision !== capture.revision || ack.resolutionMode !== "current" || ack.width !== capture.width || ack.height !== capture.height ||
          ack.requestedFrames !== control.requested.burstCount || ack.intervalMs !== control.requested.intervalMs ||
          ack.acceptedFrames !== accepted || ack.framesSha256 !== framesSha256 || ack.rawPacketStored !== false ||
          (ack.activeChat !== undefined && !activeChat) || control.state !== "requested" && !isDeepStrictEqual(activeChat, expected) ||
          typeof root !== "string" || !/^[a-f0-9]{64}$/.test(root) || (working ? ack.retention !== "working" || ack.selectedRootSha256 !== undefined ||
            expectedUnchangedRoot !== undefined && root !== expectedUnchangedRoot : ack.unchangedRootSha256 !== undefined))
        throw new Error("Connected Mini snapshot control lacks the exact native receipt for its retention mode.");
      return working ? { unchangedRootSha256: root, ...(activeChat ? { activeChat } : {}) } : {};
    } finally { record.pending.delete(operation); }
  }

  private async sendConnectedMiniConfigure(record: LiveObservationRecord, control: LiveObservationControl,
    geometry: CaptureGeometry, revision: number, expectedUnchangedRoot?: string): Promise<string | undefined> {
    const owner = record.connectedMiniVisual, previous = record.session.capture.revision;
    const working = record.session.retention === "working";
    if (!owner || record.session.capabilities.measuredConfigure !== true || record.session.state !== "active" ||
        working && control.state !== "requested" && expectedUnchangedRoot === undefined)
      throw new Error("Connected Mini Configure lost its exact measured capture owner.");
    const operation = this.engine.requestLiveObservation("resolve_observation_control", { brainId: owner.brainId,
      storagePath: this.service.repository.brainDirectory(owner.brainId), sessionId: owner.sessionId, control }, 30_000, owner);
    record.pending.add(operation);
    try {
      const ack = objectRecord(await operation);
      const root = working ? ack?.unchangedRootSha256 : ack?.selectedRootSha256;
      if (ack?.format !== (working ? "omni-mini-connected-working-capture-configure" : "omni-mini-connected-capture-configure") ||
          ack.version !== 1 || ack.brainId !== owner.brainId ||
          ack.sessionId !== owner.sessionId || ack.controlId !== control.id || ack.state !== control.state ||
          ack.previousCaptureRevision !== previous || ack.captureRevision !== revision || ack.rawPacketStored !== false ||
          !isDeepStrictEqual(ack.requested, control.requested) || !isDeepStrictEqual(ack.geometry, geometry) ||
          typeof root !== "string" || !/^[a-f0-9]{64}$/.test(root) || (working ? ack.retention !== "working" || ack.selectedRootSha256 !== undefined ||
            expectedUnchangedRoot !== undefined && root !== expectedUnchangedRoot : ack.unchangedRootSha256 !== undefined))
        throw new Error("Connected Mini Configure lacks its exact native receipt for the selected retention.");
      return working ? root : undefined;
    } finally { record.pending.delete(operation); }
  }

  async cancel(jobId: string): Promise<RuntimeJob> {
    const existing = this.jobCancellationOperations.get(jobId);
    if (existing) return existing;
    const operation = this.cancelJob(jobId).finally(() => {
      if (this.jobCancellationOperations.get(jobId) === operation) {
        this.jobCancellationOperations.delete(jobId);
      }
    });
    this.jobCancellationOperations.set(jobId, operation);
    return operation;
  }

  private async cancelJob(jobId: string): Promise<RuntimeJob> {
    const job = this.jobs.get(jobId);
    if (!job) throw new Error("The runtime job was not found.");
    if (["complete", "failed", "cancelled"].includes(job.state)) return { ...job };
    const preparationOnly = this.preparationOnlyJobs.has(job.id) || this.waitingForInstanceLoadJobs.has(job.id);
    const operation = this.jobOperations.get(job.id);
    job.cancelled = true;
    this.mediaArtifacts?.cancelJob(job.brainId, job.id);
    job.state = "cancelling";
    job.queue = undefined;
    job.label = `Cancelling ${job.kind} · waiting for acknowledgement`;
    job.updatedAt = new Date().toISOString();
    this.publish(job);
    const controller = this.cancellationControllers.get(job.id);
    controller?.abort(new Error(`Runtime job ${job.id} was cancelled.`));
    try {
      if (!preparationOnly) {
        const termination = await this.engine.cancelRequest(job.id);
        if (termination.phase !== "not-found" && !termination.acknowledged) {
          throw new Error(`Runtime job ${job.id} did not acknowledge cancellation.`);
        }
        if (
          termination.phase === "running" &&
          !termination.workerTerminationAcknowledged &&
          termination.codecSetupCancellationAcknowledged !== true &&
          termination.artifactCancellationAcknowledged !== true &&
          // Own-voice generation returns only after its selected cooperative
          // safe boundary. Acknowledged speech cancellation need not kill the
          // warm worker (or the already-saved reply that supplied the text).
          !job.speechRequestId
        ) {
          throw new Error(
            `Runtime worker for ${job.id} did not acknowledge process termination.`
          );
        }
      }
      await operation;
      if (!preparationOnly) {
        const acknowledgement = await this.engine.request<Record<string, unknown>>(
          "cancel",
          {
            brainId: job.brainId,
            storagePath: this.service.repository.brainDirectory(job.brainId),
            jobId: job.id,
            kind: job.kind,
            reason: "Cancelled by operator."
          },
          30_000,
          undefined,
          "foreground",
          {
            requestId: `${job.id}.cancel`,
            owner:
              job.kind === "training"
                ? "training"
                : job.kind === "ingestion" || job.kind === "crawl"
                  ? "ingestion"
                  : "modality",
            label: `Acknowledging ${job.kind} cancellation`,
            brainId: job.brainId,
            jobId: job.id
          }
        );
        if (
          acknowledgement.jobId !== job.id ||
          acknowledgement.cancelled !== true ||
          acknowledgement.acknowledged !== true
        ) {
          throw new Error("The neural worker returned an invalid job cancellation acknowledgement.");
        }
      }
    } catch (error) {
      job.error = `Cancellation is still awaiting acknowledgement: ${
        error instanceof Error ? error.message : String(error)
      }`;
      job.updatedAt = new Date().toISOString();
      this.publish(job);
      throw error;
    }
    job.state = "cancelled";
    job.label = `${job.kind} cancelled`;
    job.error = undefined;
    job.updatedAt = new Date().toISOString();
    this.cancellationControllers.delete(job.id);
    this.preparationOnlyJobs.delete(job.id);
    this.jobResumeLabels.delete(job.id);
    this.publish(job);
    return { ...job };
  }

  private async deliverObservationPacket(
    record: LiveObservationRecord,
    packet: LiveObservationPacket,
    bytes: Buffer,
    mimeType: string,
    settings: Record<string, unknown>
  ): Promise<LiveObservationPacketResult> {
    if (record.workerPid !== this.engine.pidForBrain(record.session.brainId) || record.session.state !== "active") {
      return { session: cloneObservationSession(record.session), accepted: false, reason: "session-stopped" };
    }
    const expectedHash = createHash("sha256").update(bytes).digest("hex");
    const captureOwner = record.retainedMini ?? record.connectedMiniVisual;
    const originatingBurst = typeof settings.observationControlId === "string" ? record.connectedMiniBurst : undefined;
    const workingSnapshot = originatingBurst?.activeChat;
    const captureWire: [owner?: RetainedMiniLiveObservationOwner | ConnectedMiniLiveVisualOwner, snapshot?: ConnectedMiniWorkingSnapshotWire] =
      workingSnapshot ? [captureOwner, workingSnapshot] : captureOwner ? [captureOwner] : [];
    const worker = await this.engine.requestLiveObservation<WorkerObservationResult>(
      "observe_packet",
      {
        sessionId: record.session.id,
        brainId: record.session.brainId,
        storagePath: this.service.repository.brainDirectory(record.session.brainId),
        modality: packet.modality,
        sequence: packet.sequence,
        timestampMs: packet.timestampMs,
        mimeType,
        dataBase64: bytes.toString("base64"),
        packetSha256: expectedHash,
        captureRevision: record.session.capture.revision,
        permissionSha256: sha256(JSON.stringify(["omni-live-permission-v1", record.session.permission.source,
          record.session.permission.scope, record.session.permission.grantedAt, record.session.permission.deviceIdHash ?? ""])),
        settings
      },
      120_000,
      ...captureWire
    ).catch(error => {
      if (originatingBurst?.activeChat && record.connectedMiniBurst === originatingBurst && error instanceof ConnectedMiniWorkingSnapshotWireExpired)
        this.retireConnectedMiniBurst(record, originatingBurst.controlId);
      throw error;
    });
    const rawObservation = objectRecord(worker.observation);
    if (
      !rawObservation ||
      rawObservation.packetSha256 !== expectedHash ||
      rawObservation.rawPacketStored !== false ||
      rawObservation.datasetCoverageCommitted !== false ||
      rawObservation.sameBrainSharedIdeaSpace !== true ||
      rawObservation.hiddenBehavioralPrompt !== false
    ) {
      throw new Error("The neural worker returned invalid live observation evidence.");
    }
    if (record.connectedMiniVisual) {
      const source = record.connectedMiniVisual, proof = objectRecord(worker.connectedMiniCapture), owner = objectRecord(worker.session);
      const audio = packet.modality === "audio";
      const working = record.session.retention === "working";
      const profile = working ? "omni-mini-connected-live-working" : audio ? "omni-mini-connected-live-audio" : "omni-mini-connected-live-visual";
      const receiptId = sha256([`${profile}-v1`, source.brainId, source.sessionId,
        packet.sequence, record.session.capture.revision].join("\0"));
      const regions = proof?.regionalAssemblies, sensory = objectRecord(rawObservation.perception);
      const visual = audio ? undefined : sensory;
      const frames = visual?.frameSequences;
      const samples = sensory?.modelSamples, window = sensory?.windowSize;
      const exactAudio = sensory?.sourceBytes === bytes.length && sensory.sourceSha256 === expectedHash && sensory.modelSampleRate === 16_000 &&
        sensory.wholeInputTraversed === true && sensory.nativeSensory === true && sensory.transcriptUsed === false && sensory.rawSourceRetained === false &&
        typeof samples === "number" && Number.isSafeInteger(samples) && samples > 0 &&
        typeof window === "number" && Number.isSafeInteger(window) && window >= 4 && window % 4 === 0 &&
        sensory.decodedWindows === Math.ceil(samples / window) && sensory.tailSamples === samples % window;
      const exactVisual = visual?.sourceWidth === settings.width && visual?.sourceHeight === settings.height && visual?.rawTilesStored === false &&
        visual.spatialTileEncoder === "same-brain-mini-littlebit-image-region" && (packet.modality === "video" ?
          visual.realFrameSequence === true && visual.temporalPadding === "none" && Array.isArray(frames) && frames.at(-1) === packet.sequence &&
          visual.temporalFrames === frames.length && frames.every((sequence, index) => Number.isSafeInteger(sequence) &&
            sequence >= 0 && (index === 0 || sequence > frames[index - 1])) : visual.temporalFrames === 1);
      const burst = typeof settings.observationControlId === "string" ? record.connectedMiniBurst : undefined;
      const exactBurst = settings.observationControlId === undefined ? rawObservation.observationControlId === undefined :
        !audio && burst?.controlId === settings.observationControlId && burst.accepted === settings.burstIndex &&
        rawObservation.observationControlId === burst.controlId && rawObservation.burstIndex === burst.accepted &&
        rawObservation.burstCount === settings.burstCount && rawObservation.resolutionMode === "current";
      const carry = objectRecord(proof?.workingCarry);
      const active = objectRecord(proof?.activeChat);
      const configureRoot = record.connectedMiniConfigure?.unchangedRootSha256;
      const exactRetention = working ? proof?.packetCommitted === false && proof.selectedRootSha256 === undefined && regions === undefined &&
        typeof proof.unchangedRootSha256 === "string" && /^[a-f0-9]{64}$/.test(proof.unchangedRootSha256) &&
        rawObservation.assemblyId === null && rawObservation.memoryAdmission === "working-only" &&
        (!burst || burst.unchangedRootSha256 === proof.unchangedRootSha256 && (burst.activeChat
          ? active?.turnId === burst.activeChat.turnId && active.requestId === burst.activeChat.requestId &&
            active.cursorChanged === false && active.replyConditioned === false
          : proof.activeChat === undefined)) &&
        (configureRoot === undefined || configureRoot === proof.unchangedRootSha256 && proof.activeChat === undefined) &&
        carry?.previousSequence === record.session.lastSequence && carry.regions === source.regionCount && carry.width === source.activityWidth &&
        typeof carry.activityNorm === "number" && Number.isFinite(carry.activityNorm) && carry.activityNorm >= 0 &&
        carry.learnedStateChanged === false && carry.serialized === false : proof?.packetCommitted === true &&
        typeof proof.selectedRootSha256 === "string" && /^[a-f0-9]{64}$/.test(proof.selectedRootSha256) &&
        Array.isArray(regions) && regions.length === source.regionCount && !regions.some((item, index) => {
            const row = objectRecord(item), scope = `mini-region-${index}`;
            return row?.regionId !== scope || typeof row.assemblyId !== "string" || !row.assemblyId.startsWith(`${scope}/`) ||
              !/^[a-f0-9]{24}$/.test(row.assemblyId.slice(scope.length + 1));
          }) && objectRecord(regions[0])?.assemblyId === rawObservation.assemblyId;
      if (proof?.format !== profile || proof.formatVersion !== 1 || proof.receiptId !== receiptId ||
          proof.architectureSha256 !== source.architectureSha256 || !exactRetention || owner?.id !== source.sessionId ||
          owner.brainId !== source.brainId || owner.lastSequence !== packet.sequence || owner.rawPacketsStored !== false ||
          owner.retention !== record.session.retention ||
          rawObservation.brainId !== source.brainId || rawObservation.sessionId !== source.sessionId ||
          rawObservation.modality !== packet.modality || rawObservation.retention !== record.session.retention || rawObservation.sequence !== packet.sequence ||
          rawObservation.timestampMs !== packet.timestampMs || rawObservation.packetBytes !== bytes.length || !Array.isArray(worker.actions) || worker.actions.length ||
          !(audio ? exactAudio : exactVisual) || !exactBurst) {
        throw new Error("Connected Mini returned no exact same-session capture receipt for the selected retention mode.");
      }
      if (burst) {
        burst.sha256 = sha256([burst.sha256, receiptId, expectedHash].join("\0"));
        burst.accepted += 1;
      }
    }
    if (record.retainedMini) {
      const binding = objectRecord(worker.sensoryBinding), owner = objectRecord(worker.session);
      const expectedObservation = sha256(["omni-live-sensory-v1", record.retainedMini.brainId, record.retainedMini.turnId,
        record.session.id, packet.sequence, record.session.capture.revision, expectedHash].join("\0"));
      if (binding?.sessionId !== record.session.id || binding.sequence !== packet.sequence ||
          binding.captureRevision !== record.session.capture.revision || binding.packetSha256 !== expectedHash ||
          binding.observationKind !== "live-sensory" || binding.observationId !== expectedObservation ||
          owner?.id !== record.session.id || owner.brainId !== record.retainedMini.brainId || owner.lastSequence !== packet.sequence ||
          !Array.isArray(worker.actions) || worker.actions.length !== 0) {
        throw new Error("Retained Mini observation acknowledgement has another selected packet owner.");
      }
    }
    const actions = parseModelActions("", worker.actions).map(
      (action): StructuredAction => ({ ...action, source: "organic" })
    );
    const controls = this.controlsFromObservationActions(record, actions);
    for (const control of controls) {
      await this.engine.requestLiveObservation(
        "resolve_observation_control",
        {
          brainId: record.session.brainId,
          storagePath: this.service.repository.brainDirectory(record.session.brainId),
          sessionId: record.session.id,
          control
        },
        30_000
      );
    }
    record.session.packetsAccepted += 1;
    record.session.bytesAccepted += bytes.length;
    record.session.lastSequence = packet.sequence;
    if (
      typeof settings.observationControlId === "string" &&
      Number.isSafeInteger(settings.burstIndex)
    ) {
      const frames = record.controlBurstFrames.get(settings.observationControlId) ?? new Set<number>();
      frames.add(Number(settings.burstIndex));
      record.controlBurstFrames.set(settings.observationControlId, frames);
    }
    record.session.updatedAt = new Date().toISOString();
    const assemblyId = boundedWorkerText(rawObservation.assemblyId, 128);
    const rawPerception = objectRecord(rawObservation.perception);
    const rawTileEncoder = rawPerception?.spatialTileEncoder;
    const spatialTileEncoder: "same-brain-mini-littlebit-image-region" | "same-brain-ternary-image-region" | undefined =
      rawTileEncoder === "same-brain-mini-littlebit-image-region" ? rawTileEncoder
      : rawTileEncoder === "same-brain-ternary-image-region" || rawTileEncoder === "same-brain-ternary-image-pack"
        ? "same-brain-ternary-image-region" : undefined;
    const perception = rawPerception &&
      rawPerception.rawTilesStored === false &&
      rawPerception.tileSelection === "uniform-resource-scaled" &&
      rawPerception.tileBinding === "ternary-position-vsa" &&
      spatialTileEncoder !== undefined
      ? {
          sourceWidth: finiteObservationNumber(rawPerception.sourceWidth),
          sourceHeight: finiteObservationNumber(rawPerception.sourceHeight),
          globalDecodedWidth: finiteObservationNumber(rawPerception.globalDecodedWidth),
          globalDecodedHeight: finiteObservationNumber(rawPerception.globalDecodedHeight),
          tilesAvailable: finiteObservationNumber(rawPerception.tilesAvailable),
          tilesEncoded: finiteObservationNumber(rawPerception.tilesEncoded),
          tileCoverage: finiteObservationNumber(rawPerception.tileCoverage),
          tileInputSize: finiteObservationNumber(rawPerception.tileInputSize),
          tileGridRows: finiteObservationNumber(rawPerception.tileGridRows),
          tileGridColumns: finiteObservationNumber(rawPerception.tileGridColumns),
          tileSelection: "uniform-resource-scaled" as const,
          tileBinding: "ternary-position-vsa" as const,
          spatialTileEncoder,
          temporalFrames: finiteObservationNumber(rawPerception.temporalFrames),
          rawTilesStored: false as const
        }
      : undefined;
    const observationControlId = boundedWorkerText(
      rawObservation.observationControlId,
      128
    );
    const resolutionMode =
      typeof rawObservation.resolutionMode === "string" &&
      ["native", "current", "custom"].includes(rawObservation.resolutionMode)
        ? rawObservation.resolutionMode as "native" | "current" | "custom"
        : undefined;
    const burstIndex = Number.isSafeInteger(rawObservation.burstIndex)
      ? Number(rawObservation.burstIndex)
      : undefined;
    const burstCount = Number.isSafeInteger(rawObservation.burstCount)
      ? Number(rawObservation.burstCount)
      : undefined;
    const result: LiveObservationPacketResult = {
      session: cloneObservationSession(record.session),
      accepted: true,
      observation: {
        ...(assemblyId ? { assemblyId } : { assemblyId: null }),
        spikeRate: finiteObservationNumber(rawObservation.spikeRate),
        novelty: finiteObservationNumber(rawObservation.novelty),
        packetSha256: expectedHash,
        rawPacketStored: false,
        datasetCoverageCommitted: false,
        sameBrainSharedIdeaSpace: true,
        hiddenBehavioralPrompt: false,
        ...(perception ? { perception } : {}),
        ...(observationControlId ? { observationControlId } : {}),
        ...(resolutionMode ? { resolutionMode } : {}),
        ...(burstIndex !== undefined ? { burstIndex } : {}),
        ...(burstCount !== undefined ? { burstCount } : {})
      },
      ...(actions.length > 0 ? { actions } : {}),
      ...(controls.length > 0 ? { controls } : {})
    };
    this.publishObservation({
      type: "packet",
      session: cloneObservationSession(record.session),
      packet: result,
      ...(actions.length > 0 ? { actions } : {})
    });
    if (actions.length > 0) {
      this.publishObservation({
        type: "action",
        session: cloneObservationSession(record.session),
        actions
      });
    }
    for (const control of controls) {
      this.publishObservation({
        type: "control",
        session: cloneObservationSession(record.session),
        control
      });
    }
    return result;
  }

  private controlsFromObservationActions(
    record: LiveObservationRecord,
    actions: StructuredAction[],
    source: LiveObservationControl["source"] = "brain"
  ): LiveObservationControl[] {
    const controls: LiveObservationControl[] = [];
    for (const action of actions) {
      if (
        action.toolId !== "device.observe" ||
        !["configure", "snapshot"].includes(action.action ?? "")
      ) {
        continue;
      }
      const kind = action.action as LiveObservationControl["kind"];
      if (
        kind === "snapshot" &&
        (!record.session.modalities.some((value) => value !== "audio") ||
          !["camera", "screen", "mixed"].includes(record.session.permission.source))
      ) {
        continue;
      }
      const raw = action.arguments;
      const rawMode = raw.mode;
      const mode =
        typeof rawMode === "string" &&
        (["auto", "motion", "balanced", "detail"] as const).includes(
          rawMode as LiveObservationCaptureMode
        )
          ? (rawMode as LiveObservationCaptureMode)
          : undefined;
      let width: number | undefined;
      let height: number | undefined;
      let fps: number | undefined;
      let burstCount: number | undefined;
      let intervalMs: number | undefined;
      let durationMs: number | undefined;
      const resolutionMode =
        kind === "snapshot" &&
        typeof raw.resolutionMode === "string" &&
        ["native", "current", "custom"].includes(raw.resolutionMode)
          ? raw.resolutionMode as "native" | "current" | "custom"
          : kind === "snapshot"
            ? "native" as const
            : undefined;
      try {
        width = optionalPositiveSafeInteger(raw.width, "Requested capture width");
        height = optionalPositiveSafeInteger(raw.height, "Requested capture height");
        fps = optionalPositiveSafeInteger(raw.fps, "Requested capture FPS");
        burstCount = optionalPositiveSafeInteger(raw.burstCount, "Requested burst count");
        intervalMs = optionalPositiveSafeInteger(raw.intervalMs, "Requested burst interval");
        durationMs = optionalPositiveSafeInteger(raw.durationMs, "Requested control duration");
      } catch {
        continue;
      }
      if (
        kind === "configure" &&
        mode === undefined &&
        width === undefined &&
        height === undefined &&
        fps === undefined
      ) {
        continue;
      }
      if (
        kind === "snapshot" &&
        resolutionMode === "custom" &&
        (width === undefined || height === undefined)
      ) {
        continue;
      }
      const now = new Date().toISOString();
      const control: LiveObservationControl = {
        id: randomUUID(),
        sessionId: record.session.id,
        kind,
        source,
        temporary: true,
        requested: {
          ...(mode !== undefined ? { mode } : {}),
          ...(width !== undefined ? { width } : {}),
          ...(height !== undefined ? { height } : {}),
          ...(fps !== undefined ? { fps } : {}),
          ...(kind === "snapshot" && resolutionMode === "native"
            ? { fullResolution: true as const }
            : {}),
          ...(resolutionMode !== undefined ? { resolutionMode } : {}),
          ...(burstCount !== undefined ? { burstCount } : {}),
          ...(intervalMs !== undefined ? { intervalMs } : {}),
          ...(durationMs !== undefined ? { durationMs } : {})
        },
        state: "requested",
        createdAt: now,
        updatedAt: now
      };
      record.controls.set(control.id, control);
      controls.push({ ...control, requested: { ...control.requested } });
    }
    return controls;
  }

  private async finishObservation(
    sessionId: string,
    cancelled: boolean
  ): Promise<LiveObservationSession> {
    if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(sessionId)) {
      throw new Error("Invalid live observation session id.");
    }
    const record = this.observationSessions.get(sessionId);
    if (!record) throw new Error("The live observation session was not found.");
    if (record.connectedMiniVisual) {
      const owner = record.connectedMiniVisual;
      if (!record.connectedMiniVisualStop) {
        record.connectedMiniVisualStop = this.finishConnectedMiniVisual(record, owner, cancelled).finally(() => {
          record.connectedMiniVisualStop = undefined;
        });
      }
      return record.connectedMiniVisualStop;
    }
    if (record.session.state !== "active") {
      return cloneObservationSession(record.session);
    }
    record.session.state = "stopping";
    record.releaseRetainedMini?.();
    record.nativeAudioClaims?.clear();
    record.session.updatedAt = new Date().toISOString();
    // Retire the native session before awaiting packets: the control lane can
    // release queued bytes even while the exact reply is still generating.
    const ownsWorker = (): boolean => record.workerPid !== undefined && record.workerPid === this.engine.pidForBrain(record.session.brainId);
    if (ownsWorker()) await this.engine.requestLiveObservation(cancelled ? "cancel_observation" : "stop_observation", {
      sessionId, brainId: record.session.brainId,
      retireOnly: true,
      storagePath: this.service.repository.brainDirectory(record.session.brainId)
    }, 30_000, ...(record.retainedMini ? [record.retainedMini] as const : [] as const)).catch(() => undefined);
    await Promise.allSettled([...record.pending]);
    for (const control of record.controls.values()) {
      if (!["requested", "applied"].includes(control.state)) continue;
      control.state = "cancelled";
      control.reason = "Live observation session ended.";
      control.updatedAt = new Date().toISOString();
      if (ownsWorker()) await this.engine
        .requestLiveObservation(
          "resolve_observation_control",
          {
            brainId: record.session.brainId,
            storagePath: this.service.repository.brainDirectory(record.session.brainId),
            sessionId,
            control
          },
          30_000
        )
        .catch(() => undefined);
      this.publishObservation({
        type: "control",
        session: cloneObservationSession(record.session),
        control: {
          ...control,
          requested: { ...control.requested },
          ...(control.actual ? { actual: { ...control.actual } } : {})
        }
      });
    }
    try {
      if (ownsWorker()) await this.engine.requestLiveObservation(
        cancelled ? "cancel_observation" : "stop_observation",
        {
          sessionId,
          brainId: record.session.brainId,
          storagePath: this.service.repository.brainDirectory(record.session.brainId)
        },
        30_000,
        ...(record.retainedMini ? [record.retainedMini] as const : [] as const)
      );
    } catch {
      // The local session is still closed if a restarted worker has already
      // discarded its bounded, raw-byte-free observation record.
    } finally {
      record.session.state = cancelled ? "cancelled" : "stopped";
      record.session.inFlight = 0;
      record.session.updatedAt = new Date().toISOString();
      this.observationSessions.delete(sessionId);
    }
    const session = cloneObservationSession(record.session);
    this.publishObservation({
      type: cancelled ? "cancelled" : "stopped",
      session
    });
    return session;
  }

  private async finishConnectedMiniVisual(record: LiveObservationRecord, owner: ConnectedMiniLiveVisualOwner,
    cancelled: boolean): Promise<LiveObservationSession> {
    record.session.state = "stopping";
    record.session.updatedAt = new Date().toISOString();
    const method = cancelled ? "cancel_observation" : "stop_observation";
    let state: "cancelled" | "stopped" = cancelled ? "cancelled" : "stopped";
    const params = { sessionId: owner.sessionId, brainId: owner.brainId, storagePath: this.service.repository.brainDirectory(owner.brainId) };
    const ownsWorker = () => this.engine.pidForBrain(owner.brainId) === owner.workerPid;
    if (ownsWorker()) {
      // A delayed/lost first ACK is not failure authority: the exact final
      // reply below, after pending packets settle, owns raw-byte retirement.
      await this.engine.requestLiveObservation(method, { ...params, retireOnly: true }, 30_000, owner).catch(() => undefined);
    }
    await Promise.allSettled([...record.pending]);
    if (ownsWorker()) {
      try {
        const ack = objectRecord(await this.engine.requestLiveObservation(method, params, 30_000, owner));
        if ((ack?.state !== "stopped" && ack?.state !== "cancelled") || ack.id !== owner.sessionId || ack.brainId !== owner.brainId ||
            ack.rawPacketsStored !== false || ack.datasetCoverageCommitted !== false)
          throw new Error("Connected Mini visual Stop did not confirm its original window retirement.");
        state = ack.state;
      } catch (error) {
        // Keep the exact local session available for Stop retry. Do not
        // announce cleanup while its original Worker can still hold frames.
        if (ownsWorker()) throw error;
      }
    }
    record.session.state = state;
    record.session.inFlight = 0;
    record.session.updatedAt = new Date().toISOString();
    record.releaseConnectedMiniCapture?.();
    this.observationSessions.delete(owner.sessionId);
    const session = cloneObservationSession(record.session);
    this.publishObservation({ type: state, session });
    return session;
  }

  private publishObservation(event: LiveObservationEvent): void {
    this.emit("observation", event);
  }

  private createJob(
    brainId: string,
    kind: RuntimeJob["kind"],
    label: string,
    seedTelemetry?: TrainingTelemetry,
    phase?: RuntimeJob["phase"]
  ): JobRecord {
    const atMs = telemetryClockMs();
    const now = new Date(atMs).toISOString();
    const telemetry = resumedTelemetry(seedTelemetry, atMs);
    const job: JobRecord = {
      id: randomUUID(),
      brainId,
      kind,
      state: "queued",
      progress: 0,
      label,
      ...(phase ? { phase } : {}),
      createdAt: now,
      updatedAt: now,
      ...(telemetry ? { telemetry } : {})
    };
    this.jobs.set(job.id, job);
    this.cancellationControllers.set(job.id, new AbortController());
    this.publish(job);
    return job;
  }

  private launch(job: JobRecord, operation: () => Promise<unknown>): void {
    const running = this.run(job, operation).finally(() => {
      if (this.jobOperations.get(job.id) === running) {
        this.jobOperations.delete(job.id);
      }
    });
    this.jobOperations.set(job.id, running);
    void running;
  }

  private async run(job: JobRecord, operation: () => Promise<unknown>): Promise<void> {
    if (job.cancelled) return;
    let outputForCleanup: unknown;
    try {
      if (!this.initializingBrains.has(job.brainId) && this.service.waitUntilInstanceLoaded) {
        const label = job.label;
        this.waitingForInstanceLoadJobs.add(job.id);
        if (this.service.instanceLifecycle && !this.service.instanceLifecycle.canRun(job.brainId)) {
          job.label = "Waiting for Load or the retained turn's completion";
          job.updatedAt = new Date().toISOString(); this.publish(job);
        }
        try { await this.service.waitUntilInstanceLoaded(job.brainId, this.cancellationControllers.get(job.id)?.signal); }
        finally { this.waitingForInstanceLoadJobs.delete(job.id); }
        job.label = label;
      }
      if (job.cancelled) return;
      job.state = "running";
      if (job.phase !== "preparing-neural-substrate") job.progress = Math.max(job.progress, 0.01);
      job.updatedAt = new Date().toISOString(); this.publish(job);
      let output = await operation();
      outputForCleanup = output;
      if (job.cancelled) {
        await receivedNativeImagination(output)?.abandonUnusedReceive();
        return;
      }
      if (
        this.mediaArtifacts &&
        ["image", "audio", "video"].includes(job.kind)
      ) {
        output = await this.mediaArtifacts.completeJob(job.brainId, job.id, output);
      }
      // Stop can arrive while the final artifact is being verified/published.
      // Its durable file may exist, but this cancelled job must not emit a
      // playable completion or replace the cancellation acknowledgement.
      if (job.cancelled) {
        await receivedNativeImagination(outputForCleanup)?.abandonUnusedReceive();
        return;
      }
      const incompleteReason = incompleteIngestionReason(job, output);
      if (incompleteReason) {
        job.state = "failed";
        job.progress = Math.min(job.progress, 0.99);
        job.label = incompleteReason;
        job.error = incompleteReason;
        job.output = output;
      } else {
        job.state = "complete";
        job.progress = 1;
        job.output = output;
      }
    } catch (error) {
      let cleanupError: unknown;
      const receive = nativeImaginationReceiveForCleanup(outputForCleanup);
      if (receive) {
        try { await receive.abandonUnusedReceive(); }
        catch (cleanup) { cleanupError = cleanup; this.service.requestNativeImaginationCopyRetirement(job.brainId); }
      }
      if (job.cancelled) return;
      this.mediaArtifacts?.cancelJob(job.brainId, job.id);
      job.state = "failed";
      job.error = error instanceof Error ? error.message : String(error);
      if (cleanupError) job.error += `; exact Main receive cleanup retained: ${cleanupError instanceof Error ? cleanupError.message : String(cleanupError)}`;
      if (receive) job.output = outputForCleanup; // Actual generated bytes remain owned by the native file holder.
    } finally {
      this.cancellationControllers.delete(job.id);
      this.preparationOnlyJobs.delete(job.id);
    }
    job.updatedAt = new Date().toISOString();
    this.publish(job);
    await this.trainingLog.flush();
  }

  private consumeEngineEvent(event: EngineEvent): void {
    if (!event.jobId) return;
    const job = this.jobs.get(event.jobId);
    if (!job || job.cancelled) return;
    // Ingestion worker progress is local to the current manifest entry. The
    // service maps it to byte-weighted whole-manifest progress; consuming it
    // here made the first file's 98% event look like 98% of an entire folder.
    const entryScopedProgress =
      job.kind === "ingestion" && event.type === "job-progress";
    if (!entryScopedProgress && typeof event.progress === "number") {
      job.progress = Math.max(job.progress, Math.min(0.99, Math.max(0, event.progress)));
    }
    if (!entryScopedProgress && event.message) job.label = event.message.slice(0, 200);
    if (event.type === "modality-preview") {
      let preview = normalizeModalityPreview(
        objectRecord(event.data)?.preview ?? event.data,
        typeof event.sequence === "number" ? event.sequence : (job.preview?.revision ?? 0) + 1,
        event.progress,
        event.message
      );
      if (preview && this.mediaArtifacts) {
        preview = this.mediaArtifacts.leasePreview(
          job.brainId,
          `job:${job.brainId}:${job.id}`,
          preview
        );
      }
      if (preview && (!job.preview || preview.revision > job.preview.revision)) {
        job.preview = preview;
      }
    }
    const readings = trainingResourceReadings(
      objectRecord(event.data)?.resourceReadings
    );
    if (
      readings?.diskTotalBytes !== undefined &&
      readings.diskFreeBytes !== undefined
    ) {
      const reserve = readings.mandatoryFreeDiskBytes ?? readings.diskReserveBytes;
      if (reserve !== undefined) {
        job.diskSpace = calculateDiskSpaceReport({
          measuredAt: new Date().toISOString(),
          diskTotalBytes: readings.diskTotalBytes,
          diskFreeBytes: readings.diskFreeBytes,
          mandatoryReserveBytes: reserve,
          components: {
            operationWriteBytes: readings.estimatedWriteBytes ?? 0
          }
        });
      }
    }
    job.updatedAt = new Date().toISOString();
    this.publish(job);
  }

  private consumeEngineActivity(event: EngineActivityTransition): void {
    if (!event.jobId) return;
    const job = this.jobs.get(event.jobId);
    if (
      !job ||
      ["cancelling", "cancelled", "complete", "failed"].includes(job.state)
    ) {
      return;
    }
    if (event.state === "queued" && event.queuedBehind) {
      if (!this.jobResumeLabels.has(job.id)) {
        this.jobResumeLabels.set(job.id, job.label);
      }
      job.state = "queued";
      job.queue = {
        position: Math.max(1, event.queuePosition ?? 1),
        queuedBehind: { ...event.queuedBehind }
      };
      job.label = `Queued behind ${event.queuedBehind.label}`;
      job.updatedAt = new Date().toISOString();
      this.publish(job);
      return;
    }
    if (event.state === "running" && job.state === "queued") {
      job.state = "running";
      job.queue = undefined;
      job.label = this.jobResumeLabels.get(job.id) ?? event.label;
      this.jobResumeLabels.delete(job.id);
      job.updatedAt = new Date().toISOString();
      this.publish(job);
    }
  }

  private publish(job: JobRecord): void {
    this.trainingLog.observe(job);
    const event: RuntimeJobEvent = { job: { ...job,
      ...(this.trainingLog.warning(job.brainId) ? { trainingLogWarning: this.trainingLog.warning(job.brainId) } : {}) } };
    this.emit("event", event);
  }
}
