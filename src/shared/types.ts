import type { TrainingTelemetry, TrainingTokenTotals } from "./trainingTelemetry";
import type { NativeArchitectureDescriptor } from "../main/nativeCoreInventory";
import type { StandardNativeArchitectureDescriptor } from "../main/standardNativeArchitecture";
import type { BasicNativeArchitectureDescriptor } from "../main/basicNativeArchitecture";
import type { MiniNativeArchitectureDescriptor } from "../main/miniNativeArchitecture";
import type { MiniBpwPreset } from "./miniBpw";
import type { MiniConnectedNativeArchitectureDescriptor } from "../main/miniConnectedRuntimePlan";
import type { BasicConnectedArchitectureDescriptor } from "../main/basicConnectedArchitecture";
import type { NewBasicArchitectureProfile } from "../main/omniArchitectureProfile";
import type { BasicConnectedSavedResourceProfile } from "../main/basicConnectedSavedInventory";
import type { UltraNativeArchitectureDescriptor } from "../main/ultraNativeArchitecture";
import type { UltraConnectedNativeArchitectureDescriptor } from "../main/ultraConnectedArchitecture";
import type { UltraConnectedArchitectureProfile } from "../main/ultraConnectedArchitectureProfile";
import type { DeviceResourcePlan, DeviceResourceSettings, DeviceResourceTopology } from "./deviceResources";
import type { CortexPage, CortexQuery, CortexActivityQuery, CortexActivity } from "./cortexInspection";
import type { NativeWeightPatch } from "./weightSpace";
import type { NativeUnlearningJob } from "./nativeUnlearning";
import type { ChatCleanupMarker } from "./unlearningSources";
export type { TrainingTelemetry } from "./trainingTelemetry";

export const BRAIN_SCHEMA_VERSION = 1;

export const APPEARANCE_SCHEMA_VERSION = 1;

/** User-owned presentation choices, stored outside neural configuration. */
export type AppearanceMode = "system" | "light" | "dark";
export type ResolvedColorScheme = "light" | "dark";
export type AppearancePalette = "violet" | "graphite" | "spectrum" | "aqua";
export type AppearanceLayout = "standard" | "classic" | "expressive" | "glass";

export interface AppearancePreferences {
  schemaVersion: typeof APPEARANCE_SCHEMA_VERSION;
  mode: AppearanceMode;
  palette: AppearancePalette;
  layout: AppearanceLayout;
}

/** Narrow, validated request used only to synchronize native window chrome. */
export interface NativeAppearanceRequest {
  schemaVersion: typeof APPEARANCE_SCHEMA_VERSION;
  mode: AppearanceMode;
  resolvedColorScheme: ResolvedColorScheme;
  layout: AppearanceLayout;
}

export interface NativeAppearanceState extends NativeAppearanceRequest {
  backgroundColor: string;
  symbolColor: string;
}

export type ArchitecturePreset =
  | "whole-brain"
  | "ternary"
  | "neuromorphic"
  | "liquid"
  | "symbolic"
  | "custom";

export type InferenceRuntime = "adaptive-core";
export type MemoryRecipe = "adaptive-retention" | "total-recall" | "synapses-only";
export type TraceDetail = "summary" | "standard" | "research";
export type WorkingMemoryMode = "auto" | "extended" | "manual";
export type SystemRamMode = "auto" | "manual";
export type StoragePoolMode = "auto" | "manual";
/** Explicit learned architecture; the hardware tier remains a resource preset. */
export type ArchitectureChoice = "mini" | "basic" | "standard" | "ultra";

/**
 * Stable v1 user choices.
 *
 * Neural shape, mandatory ternary/spiking/liquid/VSA capabilities, plasticity
 * constants, organic drive state, and structural growth belong to the engine's
 * hardware-derived architecture manifest. They are deliberately not
 * behavioral controls in this public or persisted configuration.
 */
export interface BrainConfig {
  architectureChoice?: ArchitectureChoice;
  /** Creation-time Mini profile; the sealed native descriptor governs reload. */
  miniBpw?: MiniBpwPreset;
  /** Explicit creation-time choice; missing on older brains preserves their permissions. */
  personalized?: boolean;
  /** Main-selected exact native shape; never accepted as a renderer shape override. */
  nativeArchitecture?: SavedNativeArchitectureDescriptor;
  deviceResources?: DeviceResourceSettings;
  name: string;
  preset: ArchitecturePreset;
  runtime: InferenceRuntime;
  description: string;

  onlineLearning: boolean;
  extendedWorkingMemory: boolean;
  recursiveImprovement: boolean;
  /**
   * Per-identity Active Mode for optional prompt-free background cognition.
   * It is an operational lease preference, not a Ponder capability or prompt.
   */
  idleCognition: boolean;
  /** Optional same-brain inference search; independent from voluntary Ponder. */
  bestWorkEnabled?: boolean;
  /** Additional exploration branches; ordinary-response branch is always included. */
  bestWorkExplorationBranches?: number;
  /** Model-created agent forks; ordinary user-owned duplication stays separate. */
  agentForkEnabled?: boolean;
  /** Maximum running subagents across this brain's entire recursive agent family. */
  agentMaxConcurrent?: number;
  /** Off inherits main Best Work; on permits a per-task choice by the main brain. */
  agentBranchOverrideEnabled?: boolean;

  /** Hardware-resolved transient neural-workspace capacity. */
  workingMemorySlots: number;
  /**
   * Hardware/model-resolved active token window. This is an operational
   * architecture value, not a behavior or personality control. Token indexes
   * stay resident; cold attention and recurrent state may page.
   */
  contextWindowTokens: number;
  /** Device-planned recurrent/paged capacity policy, never a personality dial. */
  workingMemoryMode: WorkingMemoryMode;
  /** Estimated on-demand disk spill reserved by the last successful preflight. */
  memoryOffloadBytes: number;
  /** Last admitted cold attention backing budget; not an extra RAM pool. */
  contextOffloadBudgetBytes?: number;
  /** Maximum active working patterns kept resident by the last preflight. */
  memoryResidentItems: number;
  /** Measured, bounded estimate shown whenever storage offload is active. */
  memoryOffloadSlowdownPercent: number;
  /** One process-wide envelope; 100% still excludes the mandatory OS reserve. */
  systemRamMode: SystemRamMode;
  /** Manual percentage of the safe pool, or 0 while Auto is selected. */
  systemRamSharePercent: number;
  /** Device-wide pool sizing policy. Every brain shares the largest reservation. */
  storagePoolMode: StoragePoolMode;
  /** This brain's required shared-pool size; the app never sums it across brains. */
  storagePoolBytes: number;
  /** Last bounded storage probe, used only to pace emergency checkpoints. */
  storageBytesPerSecond: number;
  /** Resolved slow-training rate; it is not a personality or motivation dial. */
  learningRate: number;
  traceDetail: TraceDetail;

  retainSourceText: boolean;
  memoryRecipe: MemoryRecipe;
}

/** Descriptor3 is an explicit same-brain Ultra variant, never a legacy shape alias. */
export type AnyNativeArchitectureDescriptor = NativeArchitectureDescriptor | MiniNativeArchitectureDescriptor | BasicNativeArchitectureDescriptor | BasicConnectedArchitectureDescriptor | StandardNativeArchitectureDescriptor | UltraNativeArchitectureDescriptor | UltraConnectedNativeArchitectureDescriptor;
/** Existing connected Mini journals are not fresh-build/RCC architecture values. */
export type SavedNativeArchitectureDescriptor = AnyNativeArchitectureDescriptor | MiniConnectedNativeArchitectureDescriptor;
export type StandardBrainConfig = BrainConfig & { nativeArchitecture?: NativeArchitectureDescriptor | StandardNativeArchitectureDescriptor };
export type UltraBrainConfig = BrainConfig & { nativeArchitecture: UltraNativeArchitectureDescriptor | UltraConnectedNativeArchitectureDescriptor };

export interface BrainLineage {
  parentId?: string;
  /** Full merge has all parents; parentId remains the single-fork relation. */
  parentIds?: string[];
  rootId: string;
  generation: number;
}

export interface ConceptNode {
  id: string;
  label: string;
  activation: number;
  importance: number;
  uncertainty: number;
  exposures: number;
  createdAt: string;
  lastActivatedAt: string;
  aliases: string[];
}

export interface Synapse {
  id: string;
  sourceId: string;
  targetId: string;
  effectiveWeight: -1 | 0 | 1;
  stability: number;
  plasticity: number;
  uses: number;
  lastUpdatedAt: string;
}

export type IdeaKind = "knowledge" | "preference" | "question" | "experience";
export type IdeaSource = "conversation" | "document" | "self" | "import";

export interface Idea {
  id: string;
  statement?: string;
  fingerprint: string;
  conceptIds: string[];
  kind: IdeaKind;
  source: IdeaSource;
  confidence: number;
  importance: number;
  rehearsals: number;
  createdAt: string;
  lastRecalledAt?: string;
  sourceLabel?: string;
}

export interface WorkingMemoryItem {
  conceptId: string;
  activation: number;
  enteredAt: string;
  expiresAt: string;
}

export interface LiquidState {
  values: number[];
  timeConstants: number[];
  lastUpdatedAt: string;
}

export type MessageRole = "human" | "brain";

/** Observable completion only; no-reply does not assert intent or cancellation. */
export type ChatGenerationEnd = "steered" | "native-stop" | "no-reply";
export type ChatNoReplyReason = "no-generated-tokens" | "no-decoded-text" | "whitespace-only" | "no-printable-text";

export type ChatDeliveryReceiptState =
  | "pending"
  | "queued"
  | "suspended"
  | "detached"
  | "steered"
  | "stopped"
  | "cancelled"
  | "failed";

/**
 * Durable renderer history for user-authored text before a neural turn commits
 * or after it ends without a commit. These rows are presentation-only: they
 * may be shown by desktop/mobile history, but must not be supplied to model
 * context, history tools, evolution evidence, or automatic queue replay.
 */
export interface ChatDeliveryReceipt {
  schemaVersion: 1;
  presentationOnly: true;
  turnId: string;
  state: ChatDeliveryReceiptState;
  updatedAt: string;
  attachmentIds?: string[];
  /** Main-owned acknowledged detach evidence, never a renderer grant. */
  suspension?: import("./chatSuspension").ChatHostSuspensionReceipt;
}

export interface ChatDeliveryReceiptRequest {
  schemaVersion: 1;
  turnId: string;
  content: string;
  createdAt: string;
  state: ChatDeliveryReceiptState;
  attachmentIds?: string[];
}

export interface ChatMessage {
  /** Saved native quiet-wait identity, mapped only from matching completion evidence. */
  selfWaitId?: string;
  id: string;
  role: MessageRole;
  content: string;
  /** Host-authorized cleaned spans; original removed text must not remain here. */
  chatCleanup?: ChatCleanupMarker;
  createdAt: string;
  /** Correlates an atomically committed worker turn with its UI receipt. */
  turnId?: string;
  traceId?: string;
  generationEnd?: ChatGenerationEnd;
  runtime?: InferenceRuntime;
  status?: "complete" | "error";
  attentionEpoch?: number;
  deliveryReceipt?: ChatDeliveryReceipt;
  /** Actual received task experience, durable before any assistant reply. */
  inputReceipt?: ChatInputAcceptedReceipt;
  /** Host-owned attribution; canonical task role does not imply human authorship. */
  inputProvenance?: import("./chatInputProvenance").ChatInputProvenance;
  nativeAudioInput?: import("./nativeAudioChat").NativeAudioMessageInfo;
  /** Immutable handle identities; renderer resolves this turn only on demand. */
  taskAttachmentIds?: string[];
  /** Actual model-emitted Ponder self-reports; never inferred from reply text or operational progress. */
  ponderSelfReports?: import("./ponderSelfReport").PonderSelfReport[];
}

export interface ChatInputAcceptedReceipt {
  committed: true;
  turnId: string;
  inputSha256: string;
  humanMessageId: string;
  afterimageId: string;
  miniRegionalAdmissions?: ReadonlyArray<Readonly<{ regionId: string; assemblyId: string }>>;
  createdAt: string;
  attentionEpoch: number;
  slowJobId?: string;
  inputProvenance?: import("./chatInputProvenance").ChatInputProvenance;
  nativeAudioInput?: import("./nativeAudioChat").NativeAudioMessageInfo;
  taskAttachmentIds?: string[];
}

export interface TraceStep {
  stage: string;
  detail: string;
  value?: string;
}

export interface ThoughtTrace {
  id: string;
  parameterDiagnostics?: {
    scope: string;
    coreDeltaNorm?: number;
    substrateDeltaNorm: null;
    substrateDeltaMeasured: false;
    checksumScope: string;
  };
  createdAt: string;
  input: string;
  seed: number;
  runtime: InferenceRuntime;
  activatedConcepts: Array<{
    id: string;
    label: string;
    activation: number;
  }>;
  recalledIdeas: Array<{
    id: string;
    preview: string;
    score: number;
  }>;
  driveScores: {
    novelty: number;
    coherence: number;
    curiosity: number;
  };
  branches: number;
  selectedBranch: number;
  steps: TraceStep[];
  note: string;
  ponderSelfReports?: import("./ponderSelfReport").PonderSelfReport[];
  attentionEpoch?: number;
  generation?: {
    disposition?: ChatGenerationEnd;
    decoderStopReason?: string;
    generatedTokenCount?: number;
    printableTextCharacters?: number;
    noReplyReason?: ChatNoReplyReason;
  };
}

export interface TrainingSource {
  id: string;
  name: string;
  path?: string;
  kind:
    | "pdf"
    | "text"
    | "markdown"
    | "code"
    | "json"
    | "csv"
    | "parquet"
    | "arrow"
    | "archive"
    | "sqlite"
    | "dataset"
    | "image"
    | "audio"
    | "video"
    | "unknown";
  bytes: number;
  learnedIdeas: number;
  learnedConcepts: number;
  learnedSynapses: number;
  /** Authoritative accepted records that contributed to this adaptation. */
  learnedRecords?: number;
  /** Slow neural optimizer steps, kept separate from synaptic mutation events. */
  learnedParameterSteps?: number;
  /** Composite neural checksum changed; this is not module-only weight proof. */
  parametersChanged?: boolean;
  importedAt: string;
  rawTextRetained: boolean;
  rawText?: string;
  contentHash?: string;
  /** Immutable plugin/parser meaning applied to `contentHash`, when present. */
  parserBindingSha256?: string;
  /** Exact executable parser/source/output identity; never executable authority. */
  parserExecution?: import("./plugins").PluginParserExecutionProvenance;
  blobHash?: string;
  policy?: PersistedDataIngestionPolicy;
  /** Original requested web URL when provenanceUrl records a redirected final URL. */
  requestedUrl?: string;
  provenanceUrl?: string;
  license?: string;
  licenseUrl?: string;
}

export interface NeuralParameterAccounting {
  mutableDenseParameters: number;
  /** Learned packed neuron rows; assembly views alias these, counted once. */
  substrateVectorParameters?: number;
  substrateDynamicSparseSynapses: number;
  dynamicSparseSynapses: number;
  totalNeuralParameters: number;
  nativeRepeatedConnections?: number;
  substrateBaseVectorParameters?: number;
  substrateRepeatedVectorContacts?: number;
  substrateVectorLearnedStateBytes?: number;
  substrateVectorStructuralStateBytes?: number;
  substrateVectorAllocatedStateBytes?: number;
  substrateVectorRowEnvelopeBytes?: number;
  corePackedLearnedStateBytes?: number;
  corePackedStructuralStateBytes?: number;
  packedByteAccountingScope?: string;
  packedLearnedStateBytes?: number;
  packedStructuralStateBytes?: number;
  packedAllocatedStateBytes?: number;
  connectionStateBytes?: number;
  countingRule: string;
}

export type BrainOriginKind = "ground-up" | "merged-native" | "legacy-hybrid" | "legacy";

/**
 * Compact origin metadata. Non-native variants exist only so stored old
 * documents can be identified and refused; they are not loadable options.
 */
export interface BrainProvenance {
  originKind: BrainOriginKind;
  merge?: { descriptorSha256: string; parentIds: string[]; initialCurriculumRerun: false };
  foundation?: {
    modelId: string;
    repository?: string;
    frozen: true;
  };
  randomInitialization?: {
    algorithm: string;
    seed?: number;
  };
}

export interface BrainRuntimeCard extends Record<string, unknown> {
  parameterAccounting?: NeuralParameterAccounting;
}

export interface BrainMetrics {
  concepts: number;
  synapses: number;
  activeSynapses: number;
  ideas: number;
  messages: number;
  trainingSources: number;
  averageStability: number;
  plasticityEvents: number;
  inferenceCount: number;
  estimatedBytes: number;
  parameterAccounting?: NeuralParameterAccounting;
}

/**
 * Durable creation handoff. `initializing` is written before a newly-created
 * brain becomes discoverable and remains authoritative across renderer or app
 * restarts. Only the final initial-learning handoff may change it to `ready`.
 */
export interface BrainReadiness {
  state: "initializing" | "ready" | "failed";
  startedAt: string;
  completedAt?: string;
  attempt?: number;
  failure?: {
    phase: "foundation" | "initial-learning";
    message: string;
    failedAt: string;
    retryable: true;
  };
  /**
   * Minimal credential-free recovery seed committed in the same atomic brain
   * document as `initializing`. The richer local task journal is private and
   * deleted after readiness; this seed closes the crash window before that
   * journal's first write.
   */
  recovery?: {
    foundation: {
      hardwareTier: HardwareTier;
      modalities: ModalityKind[];
      origin: "ground-up";
      /** Original Main-selected material Basic birth, independent of current config. */
      basicBirthArchitectureSha256?: string;
    };
    resources: Array<
      | { kind: "selection"; selectionId: string }
      | { kind: "web"; url: string }
    >;
  };
}

export interface ConversationLedgerSummary {
  format: "omni-conversation-ledger";
  formatVersion: 1;
  totalEntries: number;
  messageCount: number;
  actionCount: number;
  traceCount: number;
  headSequence: number;
  headSha256: string;
  attentionEpoch: number;
}

export interface BrainActivityLedgerSummary {
  format: "omni-brain-activity-ledger";
  formatVersion: 1;
  journalCount: number;
  journalHeadSequence: number;
  journalHeadSha256: string;
  trainingSourceCount: number;
  trainingSourceVersionCount: number;
  trainingSourceHeadSequence: number;
  trainingSourceHeadSha256: string;
  trainingSourceBytes: number;
  learnedIdeas: number;
  learnedConcepts: number;
  learnedSynapses: number;
  learnedRecords: number;
  learnedParameterSteps: number;
  parametersChangedSources: number;
  topAdaptation?: {
    sourceId: string;
    sourceLabel: string;
    learnedRecords: number;
  };
}

export interface BrainDocument {
  schemaVersion: number;
  /**
   * Stable v1 storage discriminator. Beta documents intentionally do not have
   * this marker and are never normalized or loaded as stable brains.
   */
  releaseFormat?: "stable-1.0";
  id: string;
  name: string;
  createdAt: string;
  updatedAt: string;
  readiness: BrainReadiness;
  provenance?: BrainProvenance;
  lineage: BrainLineage;
  config: BrainConfig;
  concepts: Record<string, ConceptNode>;
  synapses: Record<string, Synapse>;
  ideas: Idea[];
  workingMemory: WorkingMemoryItem[];
  liquidState: LiquidState;
  messages: ChatMessage[];
  traces: ThoughtTrace[];
  conversation?: ConversationLedgerSummary;
  activity?: BrainActivityLedgerSummary;
  trainingSources: TrainingSource[];
  counters: {
    plasticityEvents: number;
    inferenceCount: number;
    consolidationCycles: number;
  };
  toolPermissions?: ToolPermissionRecord[];
  journal?: JournalEntry[];
  originChecksum?: string;
}

export interface JournalLedgerEntry {
  sequence: number;
  payloadSha256: string;
  rowSha256: string;
  entry: JournalEntry;
}

export interface JournalLedgerPage {
  brainId: string;
  entries: JournalLedgerEntry[];
  totalEntries: number;
  nextCursor?: string;
}

export interface TrainingSourceLedgerEntry {
  sequence: number;
  payloadSha256: string;
  rowSha256: string;
  source: TrainingSource;
}

export interface TrainingSourceLedgerPage {
  brainId: string;
  entries: TrainingSourceLedgerEntry[];
  totalEntries: number;
  nextCursor?: string;
}

export interface BrainSummary {
  id: string;
  name: string;
  /** Actual saved native architecture, with legacy metadata fallback. */
  architectureChoice?: ArchitectureChoice;
  miniBpw?: MiniBpwPreset;
  /** Verified birth presets when retained Mini regions use different profiles. */
  miniBpwPresets?: readonly MiniBpwPreset[];
  preset: ArchitecturePreset;
  runtime: InferenceRuntime;
  updatedAt: string;
  concepts: number;
  synapses: number;
  neuralUpdates?: number;
  inferenceCount?: number;
  trainingSources?: number;
  /** This identity currently owns the persisted Active Mode preference. */
  activeMode: boolean;
  substrateTotals?: {
    neurons: number;
    assemblies: number;
    synapses: number;
  };
  generation: number;
  /**
   * Instance-first lineage metadata. The immutable origin is a recovery
   * checkpoint shared by a lineage, not a second running brain.
   */
  rootId?: string;
  parentId?: string;
  originChecksum?: string;
  instanceKind?: "original" | "duplicate" | "fork" | "imported";
  originInstanceCount?: number;
  provenance?: BrainProvenance;
  adaptation?: {
    sourceLabel: string;
    learnedRecords: number;
  };
}

export interface BrainActiveModeResult {
  schemaVersion: 1;
  brain: BrainDocument;
  enabled: boolean;
  activeBrainId?: string;
  /** Legacy upgrade cleanup only; owner-scoped toggles leave every peer unchanged. */
  deactivated: Array<{ id: string; name: string }>;
  updatedAt: string;
}

export type SubstrateEntity =
  | "overview"
  | "neurons"
  | "assemblies"
  | "synapses";

export interface SubstrateQuery {
  /**
   * Overview and low zoom levels return aggregate clusters. The other entity
   * kinds expose the same unbounded substrate through cursor-based pages.
   */
  entity?: SubstrateEntity;
  cursor?: string;
  /** Exact neuron/assembly endpoint filter for cursor-paged synapse inspection. */
  connectedTo?: string;
  /** Exact stored ordered pathway, not any-endpoint region matching. */
  sourceRegion?: string;
  targetRegion?: string;
  /** Exact ordered neuron/child-assembly membership viewport. */
  membersOf?: string;
  activationBand?: "quiet" | "medium" | "high";
  /**
   * Preferred records per page. This is not a substrate cardinality limit;
   * the worker may return fewer only to stay inside the JSON-RPC byte envelope.
   */
  pageSize?: number;
  region?: string;
  search?: string;
  zoom?: number;
}

export interface SubstrateNeuron {
  id: string;
  originalId?: string; memoryRegionId?: string; sourceManifestSha256?: string;
  memoryModulePath?: string; structureKey?: string; sourceGeneration?: string; catalogOwnerId?: string;
  label: string;
  region: string;
  activation: number;
  importance: number;
  uncertainty: number;
  exposures: number;
  createdAt?: string;
  lastActivatedAt?: string;
  aliases: string[];
}

export interface SubstrateAssembly {
  id: string;
  originalId?: string; memoryRegionId?: string; sourceManifestSha256?: string;
  memoryModulePath?: string; structureKey?: string; sourceGeneration?: string; catalogOwnerId?: string;
  label: string;
  region: "assembly";
  neuronIds: string[];
  childAssemblyIds: string[];
  neuronCount?: number;
  childAssemblyCount?: number;
  /** True when omitted relationships have an exact membersOf cursor traversal. */
  relationshipsPaged?: boolean;
  kind: string;
  source: string;
  confidence: number;
  /** Measured assembly-neuron firing, never confidence or importance. */
  activation?: number;
  /** False when this inspection source has no observed firing value. */
  activationObserved?: boolean;
  importance: number;
  rehearsals: number;
  createdAt?: string;
  lastRecalledAt?: string;
  sourceLabel?: string;
  retainsSourceText: boolean;
}

export interface SubstrateSynapse {
  id: string;
  originalId?: string; memoryRegionId?: string; sourceManifestSha256?: string; originalSourceId?: string; originalTargetId?: string;
  memoryModulePath?: string; structureKey?: string; sourceGeneration?: string; catalogBridgeId?: string;
  physicalLane?: number; sourceOffset?: number;
  sourceId: string;
  targetId: string;
  kind: string;
  effectiveWeight: -1 | 0 | 1;
  connectionStrength?: number;
  effectiveContribution?: number;
  sharedScale?: number;
  encoding?: "omni-basic-radix3-g128-f16";
  isRepeatedContact?: boolean;
  parallelRootId?: string;
  parallelOrdinal?: number;
  additionalContactCount?: number;
  /** Absent for plain Basic contacts, which do not have these weighted states. */
  eligibility?: number;
  plasticity?: number;
  stability?: number;
  uses: number;
  lastUpdatedAt?: string;
}

export interface SubstrateCluster {
  id: string;
  label: string;
  kind: "region" | "activation-band" | "pathway";
  region?: string;
  sourceRegion?: string;
  targetRegion?: string;
  /** Actual source band field, never inferred from a display name. */
  activationBand?: "quiet" | "medium" | "high";
  count: number;
  activeCount: number;
  meanActivation: number;
  maxActivation: number;
  effectiveWeights: {
    negative: number;
    zero: number;
    positive: number;
  };
}

export interface SubstrateAssemblyMember {
  assemblyId: string;
  memberKind: "neuron" | "assembly";
  memberId: string;
  /** Original ordinal in the corresponding stored membership array. */
  ordinal: number;
}

export interface SubstratePage {
  brainId: string;
  source?: string;
  memoryModulePath?: string; structureKey?: string; sourceGeneration?: string;
  integrity?: { generationManifestVerified: boolean; selectedRangesVerified: boolean; wholeRolePayloadScanned: boolean };
  queriedAt: string;
  /** Live substrate revision used to bind and invalidate continuation cursors. */
  revision: string;
  entity: SubstrateEntity;
  zoom: number;
  totals: {
    neurons: number;
    assemblies: number;
    synapses: number;
  };
  matched: number;
  /** Zero-based position of this page in the complete filtered traversal. */
  offset?: number;
  returned?: number;
  pageBytes?: number;
  transportLimited?: boolean;
  hasMore: boolean;
  nextCursor?: string;
  clusters: SubstrateCluster[];
  /** Actual source group totals for off-page aggregate pathway endpoints. */
  clusterAnchors?: SubstrateCluster[];
  pathwayFilter?: { sourceRegion: string; targetRegion: string };
  activationBand?: "quiet" | "medium" | "high";
  membershipPage?: { assemblyId: string; total: number; offset: number; returned: number; members: SubstrateAssemblyMember[] };
  neurons: SubstrateNeuron[];
  assemblies: SubstrateAssembly[];
  synapses: SubstrateSynapse[];
}

/** Lightweight, checksum-validated totals from the last durable substrate. */
export interface PersistedSubstrateOverview {
  brainId: string;
  revision: string;
  source: "validated-persisted-substrate" | "validated-persisted-ultra-substrate";
  totals: {
    neurons: number;
    assemblies: number;
    synapses: number;
  };
  parameterAccounting?: NeuralParameterAccounting;
  latestCompletedCoverage?: PersistedDatasetCoverageSummary;
}

export interface PersistedDatasetCoverageSummary extends Partial<TrainingTokenTotals> {
  brainId: string;
  manifestId: string;
  manifestHash: string;
  source: "validated-dataset-progress";
  discoveredFiles: number;
  processedFiles: number;
  rejectedFiles: number;
  discoveredRecords: number;
  processedRecords: number;
  rejectedRecords: number;
  complete: true;
  updatedAt: string;
}

export interface FreshAttentionBoundary {
  format: "omni-fresh-attention-boundary";
  formatVersion: 1;
  operationId: string;
  epoch: number;
  createdAt: string;
  messagesPreserved: number;
  tracesPreserved: number;
  synapsesPreserved: number;
  replayEntries: number;
  parameterChecksum: string;
  fastSynapseChecksum: string;
  substrateContentSha256: string;
  cleared: Record<string, number>;
}

export interface FreshAttentionResult {
  format: "omni-fresh-attention-boundary";
  formatVersion: 1;
  brainId: string;
  committed: true;
  idempotent: boolean;
  boundary: FreshAttentionBoundary;
  parameterChecksum: string;
  fastSynapseChecksum: string;
  substrateContentSha256: string;
  messagesPreserved: number;
  tracesPreserved: number;
  synapsesPreserved: number;
  replayEntries: number;
  pagedCleanupPending: boolean;
  rawPriorDialogueEligible: false;
}

export type BackgroundParameterLearningState =
  | "idle"
  | "pending"
  | "running"
  | "pausing"
  | "paused"
  | "complete"
  | "failed";

export interface WorkspaceLearningStatus {
  /** Timestamp of the committed worker metadata used for these measurements. */
  measuredAt: string;
  /** Inert host-owned actual outcome queue; does not imply cortical learning. */
  completedActionResults?: { pending: number; state: "idle" | "pending" | "running" | "dormant" };
  fastNeuralMemory: {
    state: "idle" | "learned";
    safelyStored: boolean;
    completedTurns: number;
    connectionUpdatesTotal: number;
    parameterStepsTotal: number;
    turnId?: string;
    committedAt?: string;
    /** Composite checksum includes associative sequence tensors; not dense-weight proof. */
    parameterChecksumAfter?: string;
  };
  backgroundParameters: {
    state: BackgroundParameterLearningState;
    /** A pause may come from the saved switch or a single-launch QA override. */
    pauseReason?: "user" | "launch-override";
    pending: number;
    completed: number;
    updatedAt: string;
    startedAt?: string;
    completedAt?: string;
    lastJobId?: string;
    /** Legacy composite checksum result; includes associative sequence tensors. */
    parameterChanged?: boolean;
    /** Module-only checksum result from a completed slow replay. */
    corticalParametersUpdated?: boolean;
    /** Last genuine replay failure observed in this app process. */
    lastError?: string;
    error?: string;
  };
}

export interface WorkspaceSnapshot {
  brainId: string;
  queriedAt: string;
  /** Common birth preset of the verified retained Mini regions, not all-weight BPW. */
  retainedMiniBpw?: MiniBpwPreset;
  /** Distinct verified birth presets when the retained regions do not share one. */
  retainedMiniBpwPresets?: readonly MiniBpwPreset[];
  /** Separately owned live reading; contextWindow below remains a committed snapshot. */
  contextObservation?: import("./liveContextTelemetry").NativeContextObservation;
  /** Worker-owned transparent runtime data; never reconstructed from UI config. */
  runtimeCard?: BrainRuntimeCard;
  contextWindow: {
    capacityTokens: number;
    /** Null means no implicit response ceiling; explicit turn limits remain separate. */
    generationBudgetTokens?: number | null;
    capacityPolicy?: "hardware-derived-resource-guarded";
    expandable?: boolean;
    tokenCount: number;
    tokenHash: string;
    recentTokenCount?: number;
    recentTokenHash?: string;
    evictions?: number;
    sensorySlots: number;
    extended: boolean;
    updatedAt: string;
  };
  latentWorkspace: {
    capacity: number;
    occupancy: number;
    resident?: number;
    paged?: number;
    items: Array<{
      id?: string;
      kind?: string;
      salience: number;
      rehearsals: number;
      enteredAt?: string;
      lastActiveAt?: string;
    }>;
    evictions: number;
    rehearsals: number;
  };
  liquidState: {
    dimensions: number;
    mean: number;
    norm: number;
  };
  /**
   * Plain-language view over transient neural state. The authoritative memory
   * remains the substrate; these records contain no source text or token IDs.
   */
  memory?: {
    recentWords: {
      capacity: number;
      count: number;
      evictions: number;
      temporary: true;
    };
    activeFocus: {
      count: number;
      items: Array<{
        assemblyId: string;
        activation: number;
        currentlyFiring: boolean;
      }>;
    };
    workingThoughts: {
      capacity: number;
      count: number;
      resident?: number;
      paged?: number;
      items: Array<{
        id?: string;
        kind?: string;
        salience: number;
        rehearsals: number;
        enteredAt?: string;
        lastActiveAt?: string;
      }>;
      evictions: number;
      rehearsals: number;
    };
    afterimageTrail: {
      count: number;
      averageStrength: number;
      items: Array<Record<string, unknown>>;
      reversible: true;
      rawTextStored: false;
      rawTokenIdsStored: false;
    };
    retentionDynamics: {
      trackedAssemblies: number;
      averageScore: number;
      minimumScore: number;
      maximumScore: number;
      reinforcedSynapses: number;
      fixedStages: false;
      reversible: true;
    };
    automaticSettling: {
      requiredManualAction: false;
      cycles: number;
      experienceCycles: number;
      restCycles: number;
      expiredAfterimages: number;
      reinforcementEvents: number;
      scoresRecomputedEachCycle: true;
      lastAt: string | null;
      lastSource: string | null;
      visiblePonderForced: false;
    };
  };
  hiddenBehavioralPrompt: boolean;
  rawLongTermTextInjected: boolean;
  freshAttentionBoundary?: FreshAttentionBoundary | null;
  /** Committed fast-memory facts plus main-process background-work state. */
  learning?: WorkspaceLearningStatus;
}

export interface RecallResult {
  idea: Idea;
  score: number;
  overlap: number;
  vsaSimilarity: number;
}

export interface ChatResult {
  /** Actual desktop presentation copy; never a neural/resource grant. */
  desktopOutputCopy?: import("./chatOutputDesktop").ChatOutputDesktopReceipt;
  /** Main-owned saved wait association; never accepted from a model/tool payload. */
  selfWait?: { waitId: string };
  brain: BrainDocument;
  humanMessage: ChatMessage;
  brainMessage: ChatMessage;
  trace: ThoughtTrace;
  proposedActions?: StructuredAction[];
  actionEvents?: ActionEvent[];
  /** Renderer-authored correlation metadata; never inserted into model input. */
  turnMetadata?: ChatTurnMetadata;
  generationEnd?: ChatGenerationEnd;
  /** Host capability-learning diagnostics; never added to neural prompt text. */
  capabilityWarnings?: string[];
  /** Exact native public-text normalization receipt; presentation only. */
  publicTextBinding?: PublicReplyTextBinding;
}

export type ChatTurnMetadata = {
  kind: "steer";
  replacesTurnId: string;
  source: "human";
  createdAt: string;
  attachmentIds?: string[];
} | {
  kind: "task";
  source: "human";
  createdAt: string;
  attachmentIds: string[];
};

export interface IngestResult {
  brain: BrainDocument;
  source: TrainingSource;
  warnings: string[];
  manifestId?: string;
  coverage?: TrainingCoverage;
}

export interface RuntimeHealth {
  runtime: InferenceRuntime;
  ready: boolean;
  label: string;
  detail: string;
}

export interface CreateBrainRequest {
  /** UI correlation only; never neural identity, permission, or exported state. */
  uiRequestId?: string;
  /** One-use local native-picker receipt; never part of exported BrainConfig. */
  spillPoolSelectionId?: string;
  config: BrainConfig;
  /** Include a Main-staged snapshot of saved About you data in initial learning. */
  personalized?: boolean;
  workingMemory?: WorkingMemoryPlanRequest;
  hardwareTier?: HardwareTier;
  modalities?: ModalityKind[];
  initialToolPermissions?: Array<{
    toolId: string;
    level: ToolPermissionLevel;
  }>;
  /**
   * Opaque main-process selections and credential-free web URLs that must be
   * learned before first chat. The private recovery journal resolves local
   * paths; renderer code never receives them.
   */
  initialResources?: Array<
    | { kind: "selection"; selectionId: string }
    | { kind: "web"; url: string }
  >;
}

export interface WorkingMemoryPlanRequest {
  architectureChoice?: ArchitectureChoice;
  miniBpw?: MiniBpwPreset;
  /** Main adds current saved user-facts bytes; renderer never supplies those bytes. */
  personalized?: boolean;
  /** Local native-picker proof for a not-yet-created destination. */
  spillPoolSelectionId?: string;
  deviceResources?: DeviceResourceSettings;
  mode: WorkingMemoryMode;
  /** Existing identity: main resolves saved geometry, never a renderer shape. */
  brainId?: string;
  /** Hardware auto-detection may provide the tier before a brain exists. */
  hardwareTier?: HardwareTier;
  /**
   * Decimal text intentionally avoids a UI-defined numeric ceiling. Manual
   * values still must pass the same live RAM/storage preflight as the slider.
   */
  requestedItems?: string;
  /** Manual active-context request. Decimal text avoids a renderer ceiling. */
  requestedContextTokens?: string;
  /** Live hardware probe result; never inferred from a user-facing mode. */
  acceleratorAvailable?: boolean;
  /** Independent of working-context sizing; controls the whole Omni process. */
  systemRamMode?: SystemRamMode;
  /** Advanced cap from 30 through 100 percent of the OS-reserved safe pool. */
  systemRamSharePercent?: number;
  /** One device-wide spill/growth pool; reservations use the largest brain, not a sum. */
  storagePoolMode?: StoragePoolMode;
  /** Manual device-wide pool size in bytes, encoded as decimal text without a UI cap. */
  storagePoolBytes?: string;
  /** Selected source bytes; sources stay in place while this sizes training scratch. */
  trainingSourceBytes?: number;
}

export interface WorkingMemoryResourcePlan {
  personalization?: { enabled: boolean; sourceBytes: number; profileRevision?: number };
  buildHeadroom?: {
    policy: "new-brain-build-headroom-v1";
    numerator: 11;
    denominator: 10;
    allowed: boolean;
    pools: Array<{ kind: "ram" | "storage" | "primary-storage"; estimatedBytes: number; requiredCapacityBytes: number; selectedCapacityBytes: number; fits: boolean }>;
    blockers: string[];
  };
  /** Measured per-device ceilings; additional placement consumers report their own admission. */
  deviceResources?: DeviceResourcePlan;
  /** Versioned main-selected dimensions and exact symbolic packed inventory. */
  nativeArchitecture?: AnyNativeArchitectureDescriptor;
  schemaVersion: 1;
  diskSpace: DiskSpaceTelemetry;
  /** Present during a new native build; an existing brain uses its saved architecture. */
  architecture?: {
    format: "omni-ground-up-architecture-profile";
    formatVersion: 1;
    architecture: "OmniCortex";
    origin: "ground-up-random-initialization";
    externalPretrainedWeights: false;
    hardwareTier: HardwareTier;
    dModel: number;
    layers: number;
    feedForward: number;
    vsaDimensions: number;
    routerNeurons: number;
    workingMemoryItems: number;
    workspaceLatents: number;
    exactLogicalParameterCount: number;
    exactPackedProjectionParameterCount: number;
    exactPackedTableParameterCount: number;
    exactPackedTernaryParameterCount: number;
    packedTernaryWeightBytes: number;
    connectionStateBytes?: number;
    packedLearnedStateBytes?: number;
    packedWorkspaceTableBytes: number;
    workspaceConnectionStateBytes?: number;
    maximumProjectionBytes?: number;
    pythonOwnerMetadataReserveBytes?: number;
    packedMetaplasticityReserveBytes: number;
    fixedControlBufferReserveBytes: number;
    packedUpdateScratchBytes: number;
    /** Conservative transient buffers of the declared packed forward, not learned weights. */
    packedForwardTensorReserveBytes?: number;
    residentInferenceStateBytes: number;
    minimumTrainingStateBytes: number;
    checkpointTensorBytes: number;
    parameterCountBasis: "architecture-logical-neural-elements";
    checkpointByteBasis: "packed-weights-plus-nonweight-state-reserve";
  } | NewBasicArchitectureProfile | BasicConnectedSavedResourceProfile | UltraConnectedArchitectureProfile;
  mode: WorkingMemoryMode;
  allowed: boolean;
  blockers: string[];
  warnings: string[];
  hardwareTier: HardwareTier;
  selectedItems: number;
  selectedItemsText: string;
  sliderMaximumItems: number;
  sliderMaximumItemsText: string;
  suitableRange: {
    minimumItems: number;
    autoItems: number;
    maximumItems: number;
    extendedItems: number;
  };
  context: {
    /** Exact active window selected for the worker configuration. */
    selectedTokens: number;
    /** Conservative tier baseline; the only tier-defined context target. */
    floorTokens: number;
    /** Live resource-derived Auto recommendation. */
    autoTokens: number;
    /** Higher resource-derived recommendation used by Extended. */
    extendedTokens: number;
    /** RAM plus designated storage/model-position boundary for the slider. */
    maximumTokens: number;
    suitableMinimumTokens: number;
    suitableMaximumTokens: number;
    evidence: {
      source: "measured-device-theoretical-allocation" | "live-device-model-measurement";
      /** Exact selected/saved geometry when supplied; conservative reference otherwise. */
      modelHiddenSize: number;
      modelLayers: number;
      /** Float32 vector plus metadata/storage allowances, not measured RSS/file usage. */
      estimatedResidentMemoryItemBytes: number;
      estimatedPagedMemoryItemBytes: number;
      /** Shared post-runtime 15% policy reserve, not memory already allocated. */
      reservedTrainingTransferBytes: number;
      modelContextLimitTokens: number;
      safeRamAfterModelBytes: number;
      contextResidentBudgetBytes: number;
      estimatedKvActivationBytesPerToken: number;
      /** Model/runtime reserve uses two live context workspaces. */
      contextWorkspaceMultiplier: 1 | 2;
      minimumContextWorkspaceBytes: number;
      selectedContextResidentBytes: number;
      selectedContextSpillBytes?: number;
      contextOffloadBudgetBytes?: number;
      /** Distinct actual tensor-storage partitions, not a compute-speed claim. */
      retainedDeviceContextBytes?: number;
      selectedContextDeviceBytes?: number;
      contextCheckpointReserveBytes?: number;
      contextCheckpointCapacityBytes?: number;
      maximumPackedOwnerBytes?: number;
      nonpackedControlBytes?: number;
      manualCoreRebalance?: boolean;
      retainedContextPageBytes?: number;
      selectedDriveCapacityBytes?: number;
      selectedDriveAvailableBytes?: number;
      residentContextMaximumTokens?: number;
      contextSpillCapacityBytes?: number;
      residentTokenBytesPerToken?: number;
      contextMetadataBytesPerToken?: number;
      workspaceResidentBytes?: number;
      pageTokens?: number;
      pagedKvBytesPerToken?: number;
      diskBlockSizeBytes?: number;
      acceleratorAvailable: boolean;
      storageClass: "slow-storage" | "moderate-storage" | "fast-storage";
      measuredStorageBytesPerSecond: number;
      autoContextRamFraction: number;
    };
  };
  resources: {
    totalMemoryBytes: number;
    availableMemoryBytes: number;
    diskTotalBytes: number;
    diskFreeBytes: number;
    ramReserveBytes: number;
    mandatoryFreeDiskBytes: number;
    checkpointHeadroomBytes: number;
    usableDiskAfterReserveBytes: number;
    modelBytes: number;
    /** Exact logical learned-connection count for a new native build. */
    modelParameterCount?: number;
    modelParameterCountBasis?: "architecture-logical-neural-elements";
    modelStorageBasis?: "packed-weights-plus-nonweight-state-reserve";
    modelWorkingSetBytes: number;
    /** Estimated Python module/registry/cache RAM, excluded from saved tensor bytes. */
    modelMetadataReserveBytes?: number;
    /** Estimated live learning state; raw checkpoint bytes are reported separately. */
    estimatedResidentModelBytes: number;
    /** Native model state plus Electron/worker/runtime overhead. */
    fullFoundationRuntimeBytes: number;
    /** Smallest complete model layer that must remain live per step. */
    minimumLayerResidencyBytes: number;
    /** Model/runtime bytes actually assigned to the live RAM tier. */
    residentFoundationBytes: number;
    runtimeOverheadBytes: number;
    configuredMemorySpillBytes: number;
    /** Physical capacity after the adaptive OS reserve; independent of current pressure. */
    safeRamPoolBytes: number;
    /** Reclaimable RAM available right now after the same OS reserve. */
    availableSafeRamBytes: number;
    systemRamBudgetBytes: number;
    /** Original percentage-derived budget when an opted-in workload raised it. */
    systemRamBaselineBudgetBytes?: number;
    systemRamEffectivePercent?: number;
    /** Main planner's known workload minimum; not an observed OS RSS sample. */
    systemRamPlannedDemandBytes?: number;
    /** Portion of the persisted budget that is currently reclaimable. */
    currentOmniAvailableBytes: number;
    /** Persisted capacity that is temporarily occupied by other processes. */
    currentOmniShortfallBytes: number;
    systemRamMode: SystemRamMode;
    systemRamSharePercent: number;
    autoSystemRamSharePercent: number;
    storagePoolMode: StoragePoolMode;
    /** Shared ceiling used by every brain; instances do not multiply the reservation. */
    sharedStoragePoolBytes: number;
    requiredStoragePoolBytes: number;
    maximumStoragePoolBytes: number;
    trainingSourceBytes: number;
    trainingScratchBytes: number;
    futureGrowthHeadroomBytes: number;
  };
  offload: {
    required: boolean;
    residentMemoryItems: number;
    pagedMemoryItems: number;
    modelSpillBytes: number;
    /** Regenerable safe-tensor cache space reserved for model layer offload. */
    modelOffloadScratchBytes: number;
    memorySpillBytes: number;
    contextSpillBytes?: number;
    estimatedSlowdownPercent: number;
    benchmark: {
      measuredAt: string;
      sampleBytes: number;
      memoryBytesPerSecond: number;
      storageBytesPerSecond: number;
      cacheHit: boolean;
    };
  };
  semantics: {
    unit: "recurrent-paged-memory-item";
    denseAttentionClaim: false;
    /** Per-device conversational floor; independent of recurrent item count. */
    contextFloorTokens: number;
    /** True when selected cold K/V pages require the designated storage pool. */
    contextPagedToStorage: boolean;
    /** The selected RAM/context capacity does not shrink when another app opens. */
    capacityPersistsAcrossPressure: true;
    /** A shared pool is budgeted once at the largest active-brain requirement. */
    storagePoolShareRule: "largest-brain-not-sum";
    hotRamPriority: string[];
    spillOrder: string[];
  };
  training: {
    policy: "ram-first-adaptive-streaming";
    physicalBatchSize: number;
    gradientAccumulation: number;
    windowTokens: number;
    allSourceBytesVisited: true;
    scratchMode: "emergency-checkpoint-only";
    scratchUsedAsVirtualRam: false;
    sequentialScratchWrites: true;
    minimumScratchIntervalSeconds: number;
    storageClass: "slow-storage" | "moderate-storage" | "fast-storage";
    measuredStorageBytesPerSecond: number;
  };
}

/**
 * Streamed, measured initialization state. A new instance is not chat-ready
 * until the final readiness event and the create request both complete.
 */
export interface BuildProgressEvent {
  /** Echoes only the initiating create intent; not a runtime authority. */
  uiRequestId?: string;
  brainId?: string;
  streamId?: string;
  sequence: number;
  phase:
    | "allocating"
    | "language-foundation"
    | "capability-curriculum"
    | "action-policy"
    | "modalities"
    | "packing"
    | "readiness"
    | "initial-materials"
    | "complete";
  progress: number;
  label: string;
  /** Host-observed build lifetime; never inferred from weighted progress. */
  startedAt?: string;
  updatedAt?: string;
  /** Monotonic producer duration; wall-clock timestamps are attribution only. */
  elapsedMs?: number;
  /** Present only when the active producer has an authoritative estimate. */
  etaMs?: number;
  /** A failure to retain the operational log, not a failure of neural learning. */
  trainingLogWarning?: string;
  /** The authoritative first-learning job snapshot when this is initial-materials progress. */
  job?: RuntimeJob;
  data?: {
    recordsVisited?: number;
    recordsTotal?: number;
    neuronDelta?: number;
    assemblyDelta?: number;
    synapseDelta?: number;
    /** Composite neural checksum, including associative state. */
    parameterChecksumChanged?: boolean;
    readinessChecks?: Record<string, boolean>;
    diskSpace?: DiskSpaceTelemetry;
  };
}

export interface DeleteInstanceRequest {
  brainId: string;
  /** Confirmation 1: the irreversible warning was explicitly accepted. */
  acknowledgedIrreversible: true;
  /** Confirmation 2: exact, case-sensitive instance name. */
  typedName: string;
  /** Confirmation 3: exact phrase `PERMANENTLY DELETE <instance name>`. */
  finalConfirmation: string;
}

export interface DeleteInstanceResult {
  deleted: true;
  brainId: string;
  name: string;
  recoverable: false;
  removedSharedBlobs: number;
  reclaimedBytes: number;
}

export interface ImportUrlRequest {
  url: string;
  expectedSha256?: string;
}

export interface BrainUrlImportRequest extends ImportUrlRequest {
  /** Renderer-owned operation identity for progress/Stop, never a neural owner. */
  operationId?: string;
}

export interface BrainImportFailure {
  fileName: string;
  message: string;
}

export interface FeedbackRequest {
  brainId: string;
  messageId: string;
  direction: "up" | "down";
}

export interface BrainSnapshotSummary {
  id: string;
  brainId: string;
  label: string;
  createdAt: string;
  checksum: string;
  metrics: BrainMetrics;
  engineChecksum?: string;
  /** Ordered hashes of the durable neural, artifact, and ledger components. */
  checkpointComponentSha256?: string[];
  durableState?: {
    conversationLedger: true;
    activityLedger: true;
    neuralConversationLedger: boolean;
    artifactIndex: boolean;
  };
  storage?: {
    files: number;
    logicalBytes: number;
    sharedBytes: number;
    physicalBytesAdded: number;
  };
}

export type BrainExportMode = "current" | "origin" | "private-archive" | "referenced";

export interface DiskSpaceTelemetry {
  schemaVersion: 1;
  measuredAt: string;
  diskTotalBytes: number;
  diskFreeBytes: number;
  mandatoryReserveBytes: number;
  selectedDatasetBytes: number;
  modelBytes: number;
  checkpointBytes: number;
  maximumWorkingMemorySpillBytes: number;
  futureGrowthBytes: number;
  operationWriteBytes: number;
  projectedRemainingBytes: number;
  projectedAboveReserveBytes: number;
  paused: boolean;
}

export type BrainStorageOperationKind =
  | "duplicate"
  | "fork"
  | "snapshot"
  | "restore"
  | "export"
  | "import";
export type BrainStorageOperationState =
  | "queued"
  | "running"
  | "paused"
  | "cancelling"
  | "cancelled"
  | "complete"
  | "failed";

export interface BrainStorageOperationEvent {
  schemaVersion: 1;
  operationId: string;
  kind: BrainStorageOperationKind;
  state: BrainStorageOperationState;
  phase: string;
  label: string;
  sourceBrainId?: string;
  targetBrainId?: string;
  filesCompleted: number;
  filesTotal: number;
  logicalBytesCompleted: number;
  logicalBytesTotal: number;
  physicalBytesAdded: number;
  sharedBytes: number;
  bytesPerSecond: number;
  elapsedMs: number;
  etaMs?: number;
  diskSpace?: DiskSpaceTelemetry;
  error?: string;
  updatedAt: string;
}

export type DataIngestionPolicy = "encode" | "pretrain" | "archive";
/** Read-only compatibility value for already hash-bound source receipts. */
export type PersistedDataIngestionPolicy = DataIngestionPolicy | "consolidate";

export type DatasetFormat =
  | "text"
  | "pdf"
  | "epub"
  | "office"
  | "csv"
  | "tsv"
  | "json"
  | "jsonl"
  | "parquet"
  | "arrow"
  | "sqlite"
  | "archive"
  | "webdataset"
  | "huggingface"
  | "image"
  | "audio"
  | "video"
  | "unknown";

/** Existing exhaustive worker parsers or the verified output format of a pure
 * executable plugin parser. */
export type PluginTrainingParserFormat = Exclude<
  DatasetFormat,
  "epub" | "office" | "webdataset" | "unknown"
> | "huggingface";

/**
 * Immutable parser authority captured in a dataset manifest. Built-in aliases
 * retain their v1 shape; a pure executable parser additionally binds its exact
 * module/ABI hash without embedding bytes in the manifest.
 */
export interface PluginTrainingFormatBinding {
  pluginId: string;
  contentSha256: string;
  formatId: string;
  parserFormat: PluginTrainingParserFormat;
  catalogRevision: number;
  instanceRevision: number;
  /** Exact admitted source observation; omitted for old extension-only bindings. */
  inputMediaType?: string;
  executable?: {
    kind: "wasm-stream";
    moduleId: string;
    moduleSha256: string;
    abi: import("./plugins").PluginTrainingModuleDefinition["abi"];
    outputFormat: "jsonl";
  } | {
    kind: "runtime-stream";
    moduleId: string;
    moduleSha256: string;
    abi: typeof import("./plugins").PLUGIN_RUNTIME_PARSER_ABI;
    outputFormat: "jsonl" | "media-assets";
    /** Exact reviewed output MIME set; present only for media-assets. */
    outputMediaTypes?: import("./plugins").PluginRuntimeMediaType[];
  };
}

export interface DatasetManifestEntry {
  index: number;
  path: string;
  /** Original selected path when `path` names an app-owned immutable snapshot. */
  sourcePath?: string;
  relativePath: string;
  format: DatasetFormat;
  bytes: number;
  /** Stable file identity recorded when the manifest was committed. */
  lastModifiedMs?: number;
  /** Incrementally streamed content identity for the committed source snapshot. */
  contentSha256?: string;
  /** Explicit traversal rejection; these entries never reach neural training. */
  rejection?: string;
  /** Reviewed custom extension mapped to a built-in or pure WASM parser. */
  pluginFormat?: PluginTrainingFormatBinding;
  sourceMediaType?: import("./sourceMediaType").SourceMediaType;
  /** Explicit selection survives custody; it is not an imported execution grant. */
  parserSelection?: import("./plugins").PluginTrainingFormatSelection;
  /** Original selected source name for format matching, never a path to open. */
  parserSourceName?: string;
  /** App-owned immutable snapshot kind used to prevent live-source drift. */
  snapshotKind?: "sqlite";
  /** Host-owned exact source relocation; never accepted from a model path argument. */
  sourceRelocation?: { originalPath: string; originalSourceIdentity: string; sourceName: string; contentSha256: string;
    bytes: number; relativePath: string; identityPaths?: string[]; originalManifestId?: string; parentId?: string };
}

export interface DatasetManifest {
  schemaVersion: 1;
  id: string;
  brainId: string;
  createdAt: string;
  updatedAt: string;
  roots: string[];
  entryFile: string;
  discoveredFiles: number;
  discoveredBytes: number;
  manifestHash: string;
  /** A namespaced merged manifest keeps its original native transaction identity. */
  continuationIdentity?: { manifestId: string; sourceBrainId: string };
  /** Imported/forked selected sources may only resolve through owned, hash-bound copies. */
  portableSources?: true;
}

export type DatasetPreviewPhase =
  | "discovering"
  | "hashing"
  | "committing"
  | "complete"
  | "cancelled"
  | "failed";

/**
 * Live, bounded metadata for an uncapped manifest build. Counts are
 * observational while traversal is in progress; the committed manifest is
 * still the sole authoritative snapshot used by training.
 */
export interface DatasetPreviewProgress {
  schemaVersion: 1;
  requestId: string;
  brainId: string;
  phase: DatasetPreviewPhase;
  discoveredFiles: number;
  discoveredBytes: number;
  hashedFiles: number;
  hashedBytes: number;
  currentFile?: string;
  currentFileBytes?: number;
  currentFileHashedBytes?: number;
  message: string;
  startedAt: string;
  updatedAt: string;
}

export interface DatasetCursor {
  schemaVersion: 1;
  manifestId: string;
  /** Fresh on an explicit restart; stable across pause/resume. */
  runId?: string;
  currentEpoch?: number;
  requestedEpochs?: number;
  nextEntry: number;
  nextRecord: number;
  processedFiles: number;
  processedRecords: number;
  processedBytes: number;
  state: "ready" | "running" | "paused" | "complete" | "failed";
  updatedAt: string;
}

export interface TrainingCoverageError {
  source: string;
  message: string;
  /** Number of records represented when equivalent failures are aggregated. */
  count?: number;
}

export interface TrainingCoverage extends Partial<TrainingTokenTotals> {
  schemaVersion: 1;
  manifestId: string;
  requestedEpochs?: number;
  completedEpochs?: number;
  discoveredFiles: number;
  processedFiles: number;
  rejectedFiles: number;
  discoveredRecords: number;
  processedRecords: number;
  rejectedRecords: number;
  discoveredBytes: number;
  processedBytes: number;
  shards: number;
  modalityCounts: Partial<Record<DatasetFormat, number>>;
  errors: TrainingCoverageError[];
  /** Exhaustive failure count even when `errors` contains sampled summaries. */
  errorCount?: number;
  errorsTruncated?: boolean;
  errorLog?: string;
  complete: boolean;
  updatedAt: string;
}

/**
 * Bounded durable receipt for the most recently completed manifest entry.
 * It contains only the data needed to finish Electron-side bookkeeping after
 * a worker acknowledgement; source bytes and extracted text never enter it.
 */
export interface DatasetEntryReceipt {
  schemaVersion: 1;
  manifestId: string;
  /** Native transaction owner retained when the host manifest is namespaced by merge. */
  continuationManifestId?: string;
  runId?: string;
  manifestHash: string;
  transactionKey: string;
  entryIndex: number;
  epoch: number;
  contentHash: string;
  parserBindingSha256?: string;
  parserExecution?: import("./plugins").PluginParserExecutionProvenance;
  policy: PersistedDataIngestionPolicy;
  outcome: "learned" | "rejected" | "no-assets";
  sourceId?: string;
  journalId?: string;
  sourceKind?: TrainingSource["kind"];
  sourceBytes?: number;
  learnedIdeas?: number;
  learnedConcepts?: number;
  learnedSynapses?: number;
  learnedParameterSteps?: number;
  parametersChanged?: boolean;
  workerDuplicate?: boolean;
  warnings?: string[];
  coverage?: TrainingCoverage;
  completedAt: string;
}

/**
 * The sole authoritative manifest progress generation. `cursor.json` and
 * `coverage.json` are compatibility materializations and are never read back.
 */
export interface DatasetProgressGeneration {
  schemaVersion: 1;
  format: "omni-dataset-progress";
  manifestId: string;
  manifestHash: string;
  generation: number;
  cursor: DatasetCursor;
  coverage: TrainingCoverage;
  lastEntryReceipt?: DatasetEntryReceipt;
  updatedAt: string;
  contentSha256: string;
}

export interface DatasetResumeCandidate {
  brainId: string;
  manifestId: string;
  manifestHash: string;
  state: "ready" | "paused" | "failed" | "interrupted";
  discoveredFiles: number;
  processedFiles: number;
  rejectedFiles: number;
  currentEpoch: number;
  requestedEpochs: number;
  updatedAt: string;
}

export interface IngestFilesRequest {
  brainId: string;
  policy?: DataIngestionPolicy;
  selection?: import("./uploadSupport").ExperienceUploadKind;
}

export interface DatasetPreviewRequest
  extends Omit<IngestFilesRequest, "selection"> {
  /** Renderer-issued correlation used for progress and cooperative cancel. */
  requestId?: string;
  parserSelection?: import("./plugins").PluginTrainingFormatSelection;
  selection?:
    | "folder"
    | import("./uploadSupport").ExperienceUploadKind;
}

export interface DatasetStartRequest extends IngestFilesRequest {
  manifestId: string;
  epochs?: number;
  resume?: boolean;
}

export interface BuildResourceSelection {
  id: string;
  /** Exact assistant targets measured while staging a supervised set. */
  sftTokens?: number;
  kind: "files" | "folder";
  label: string;
  itemCount: number;
  /** Main-process traversal result used only for resource planning. */
  bytes?: number;
  /** Regular files measured without following symbolic links. */
  fileCount?: number;
  /** Optional downloaded source material; never a model or parameter pack. */
  starterMaterial?: { id: string; tier: import("./starterMaterials").StarterMaterialTier };
}

export interface BuildResourceStartRequest extends IngestFilesRequest {
  selectionId: string;
  epochs?: number;
}

export interface IngestWebRequest {
  brainId: string;
  url: string;
  policy?: DataIngestionPolicy;
  quarantine?: boolean;
  parserSelection?: import("./plugins").PluginTrainingFormatSelection;
}

export interface WebCrawlRequest extends IngestWebRequest {
  constraints?: import("./learning").WebLearningConstraints;
  instructions?: string;
  crawlId?: string;
  maxPages?: number;
  maxDepth?: number;
  sameOrigin?: boolean;
  followExternalLinks?: boolean;
  respectRobots?: boolean;
  concurrency?: number;
  resume?: boolean;
}

export interface WebCrawlResult {
  policy?: import("./learning").WebLearningPolicy;
  crawlId: string;
  startUrl: string;
  visited: number;
  skipped: number;
  /** Recent diagnostic results; the complete receipt ledger remains in resultLog. */
  results: IngestResult[];
  resultCount: number;
  resultsTruncated: boolean;
  resultLog: string;
  warnings: string[];
  warningCount: number;
  warningsTruncated: boolean;
  frontierRemaining: number;
  stopped: boolean;
  coverage: TrainingCoverage;
}

export type ToolPermissionLevel = "off" | "ask" | "auto" | "full";

export interface ToolPermissionRecord {
  toolId: string;
  label: string;
  level: ToolPermissionLevel;
  updatedAt: string;
  /** Monotonic main-owned policy revision for this record. */
  revision?: number;
}

export interface JournalEntry {
  id: string;
  createdAt: string;
  kind:
    | "learning"
    | "consolidation"
    | "tool"
    | "fork"
    | "reflection"
    | "system";
  summary: string;
  detail?: string;
}

export type RuntimeJobKind =
  | "training"
  | "teacher"
  | "ingestion"
  | "crawl"
  | "image"
  | "audio"
  | "video"
  | "vision"
  | "agent";
export type RuntimeJobState =
  | "queued"
  | "running"
  | "cancelling"
  | "complete"
  | "failed"
  | "cancelled";

export interface RuntimeJob {
  /** Client voice chunk correlation; never part of neural conditioning. */
  speechRequestId?: string;
  id: string;
  brainId: string;
  kind: RuntimeJobKind;
  state: RuntimeJobState;
  progress: number;
  label: string;
  /** Operational presentation phase; never a neural or dataset authority. */
  phase?: "preparing-neural-substrate" | "traversing-dataset";
  createdAt: string;
  updatedAt: string;
  error?: string;
  output?: unknown;
  /** Present while this job is waiting behind the serial neural owner. */
  queue?: ChatQueueState;
  /** Measured ingestion telemetry. Operational only; never neural authority. */
  telemetry?: TrainingTelemetry;
  /** Operational logging failure; never changes the underlying learning result. */
  trainingLogWarning?: string;
  /** Latest live storage reading for any long write-producing job. */
  diskSpace?: DiskSpaceTelemetry;
  /** A bounded, non-authoritative preview emitted while media is decoding. */
  preview?: ModalityPreview;
}

export interface RuntimeJobEvent {
  job: RuntimeJob;
}

export type ApiTeacherProvider = import("./modelProviders").TeacherModelProviderId;
/** Groq is an advice provider; discovery reuse does not enable teacher training. */
export type ApiTeacherModelDiscoveryProvider = import("./modelProviders").HttpModelProviderId;

export interface ApiTeacherCredentialRequest {
  provider: ApiTeacherProvider;
  apiKey: string;
  /** Configurable connections bind this key to this exact normalized API base. */
  endpoint?: string;
}
export interface ApiTeacherConnectionRequest { provider: ApiTeacherProvider; endpoint?: string }

export interface ApiTeacherProviderStatus {
  provider: ApiTeacherProvider;
  configured: boolean;
  persistence: "encrypted" | "session" | "none";
  keyHint?: string;
  /** False for explicit local Ollama; configured does not prove a server/model is available. */
  required?: boolean;
  /** Normalized selected API base; never includes a key. */
  endpoint?: string;
}

export interface ApiTeacherModelDiscoveryRequest {
  provider: ApiTeacherModelDiscoveryProvider;
  requestId: string;
  /** Explicit API base for configurable local/custom connections; official destinations remain fixed. */
  endpoint?: string;
}

export interface ApiTeacherDiscoveredModel {
  provider: ApiTeacherModelDiscoveryProvider;
  /** Provider model identifier suitable for the manual model field. Discovery does not select it. */
  id: string;
  displayName?: string;
  description?: string;
  providerResourceName?: string;
  version?: string;
  owner?: string;
  createdAt?: string;
  lifecycle?: "active" | "deprecated" | "retired";
  retirementAt?: string;
  inputTokenLimit?: number;
  outputTokenLimit?: number;
  supportedMethods?: string[];
}

export interface ApiTeacherModelDiscoveryResult {
  format: "omni-api-teacher-model-discovery";
  version: 1;
  provider: ApiTeacherModelDiscoveryProvider;
  requestId: string;
  sourceEndpoint: string;
  discoveredAt: string;
  pageCount: number;
  complete: true;
  generationCompatibilityVerified: false;
  /** The live result remains valid even if the private saved catalog could not retain it. */
  catalogWarning?: string;
  models: ApiTeacherDiscoveredModel[];
  /** Known remote/cloud entries are inspectable but cannot authorize local-only dispatch. */
  excludedModels?: Array<{ id: string; reason: string }>;
  excludedModelCount?: number;
  exclusionReason?: string;
}

export interface ApiTeacherModelDiscoveryCancellation {
  provider: ApiTeacherModelDiscoveryProvider;
  requestId: string;
  cancelled: boolean;
}

export interface ApiTeacherTrainingRequest {
  brainId: string;
  /** Stable per-submit identity retained for lost-ack recovery; never a provider request ID. */
  requestId?: string;
  provider: ApiTeacherProvider;
  model: string;
  /** Explicit selected configurable API base, frozen with this durable job. */
  endpoint?: string;
  /** Explicit user-authored learning questions. They become training data, not a prompt at chat time. */
  prompts: string[];
  maxOutputTokens?: number;
  /** Omission preserves text-only lessons. Media requires actual provider bytes and native coverage. */
  responseModalities?: import("./apiTeacherMedia").ApiTeacherLessonModality[];
}

export interface ApiTeacherTrainingReport {
  provider: ApiTeacherProvider;
  model: string;
  requested: number;
  learned: number;
  failed: number;
  skipped: number;
  requestHashes: string[];
  responseHashes: string[];
  rawCredentialsStoredInBrain: false;
  hiddenBehavioralPromptUsed: false;
  durableState: ApiTeacherDurableJobState;
  nextIndex: number;
  uncertainItemIndexes: number[];
  resumable: boolean;
}

export type ApiTeacherDurableJobState =
  | "queued" | "running" | "paused" | "review-required" | "stopped" | "complete" | "failed" | "dormant";
export type ApiTeacherDurableItemState =
  | "pending" | "dispatching" | "response-staged" | "response-review" | "response-committed" | "learning" | "complete" | "failed" | "skipped"
  | "uncertain-review" | "learning-uncertain-review" | "dormant";
export interface ApiTeacherJobControlRequest { brainId: string; jobId: string }
export interface ApiTeacherUncertainResolutionRequest extends ApiTeacherJobControlRequest {
  itemIndex: number;
  decision: "retry" | "skip";
}
export interface ApiTeacherDurableItemView {
  index: number;
  state: ApiTeacherDurableItemState;
  prompt: string;
  promptSha256: string;
  deliveryId: string;
  attemptId?: string;
  requestSha256?: string;
  rawResponseSha256?: string;
  learnedResponseSha256?: string;
  /** Credential-redacted response actually offered to native learning. */
  response?: string;
  experienceSha256?: string;
  mediaLesson?: import("./apiTeacherMedia").ApiTeacherMediaLesson;
  responseEnvelope?: import("./apiTeacherMedia").ApiTeacherResponseEnvelope;
  receipt?: {
    brainId: string;
    sourceId: string;
    contentHash: string;
    learnedResponseSha256: string;
    deliveryId: string;
    learnedIdeas: number;
    learnedConcepts: number;
    learnedSynapses: number;
    learnedParameterSteps: number;
    parametersChanged: boolean;
    mediaCoverage?: import("./apiTeacherMedia").ApiTeacherMediaCoverage;
  };
  error?: string;
}
export interface ApiTeacherDurableJobDetails {
  format: "omni-api-teacher-job-details";
  version: 1;
  brainId: string;
  jobId: string;
  originalBrainId: string;
  originalJobId: string;
  requestId: string;
  requestSha256: string;
  provider: ApiTeacherProvider;
  model: string;
  state: ApiTeacherDurableJobState;
  revision: number;
  nextIndex: number;
  promptCount: number;
  learned: number;
  failed: number;
  skipped: number;
  active: boolean;
  createdAt: string;
  updatedAt: string;
  items: ApiTeacherDurableItemView[];
  error?: string;
}

export type McpTransport = "http" | "stdio";
export type McpAccessOverride = "inherit" | "on" | "off";

export interface McpServerRegistrationRequest {
  brainId: string;
  id: string;
  label: string;
  transport: McpTransport;
  url?: string;
  command?: string;
  args?: string[];
  bearerToken?: string;
  /** Explicit stdio variables, stored outside brain files and exports. */
  environment?: Record<string, string>;
  /** New connections are available to all instances unless explicitly scoped. */
  scope?: "all" | "instance";
  defaultEnabled?: boolean;
  disabledBrainIds?: string[];
}

export interface McpToolSummary {
  id: string;
  remoteName: string;
  actions: string[];
  inputSchema: Record<string, unknown>;
  actionInputSchemas?: Record<string, Record<string, unknown>>;
  taskSupport?: "required" | "optional" | "forbidden";
  description?: string;
  title?: string;
  outputSchema?: Record<string, unknown>;
  annotations?: Record<string, unknown>;
  metadata?: Record<string, unknown>;
  /** Generated by this client only; never accepted from remote tool metadata. */
  clientOperation?: import("./mcpCapabilities").McpClientOperation;
}

export interface McpServerSummary {
  brainId: string;
  id: string;
  label: string;
  transport: McpTransport;
  endpoint: string;
  connected: boolean;
  tools: McpToolSummary[];
  credentialConfigured: boolean;
  googleWorkspace?: true;
  registryId: string;
  scope: "all" | "instance";
  ownerBrainId?: string;
  globallyEnabled: boolean;
  defaultEnabled: boolean;
  accessOverride: McpAccessOverride;
  effectiveEnabled: boolean;
  disabledReason?: string;
  protocolVersion?: string;
  capabilities?: Record<string, unknown>;
  capabilityRevision?: number;
  resourceSubscriptions?: import("./mcpCapabilities").McpResourceSubscription[];
  transportObservation?: import("./mcpCapabilities").McpTransportObservation;
  schemaLearning?: "pending" | "complete";
  authentication?: import("./mcpAuth").McpOAuthStatus;
  environmentKeys?: string[];
  error?: string;
}

export interface McpRegistrySummary {
  enabled: boolean;
  instanceEnabled: boolean;
  servers: McpServerSummary[];
}

/** No ids targets the global switch; registryId targets a server, brainId an instance. */
export interface McpRegistryUpdateRequest {
  brainId?: string;
  registryId?: string;
  enabled?: boolean;
  defaultEnabled?: boolean;
  accessOverride?: McpAccessOverride;
}

export interface ToolRuntimePreferences {
  /** Ask-level approval tokens expire after this visible, user-configured interval. */
  approvalTimeoutSeconds: number;
}

export type ModalityKind = "image" | "audio" | "video" | "vision";

export interface ModalityGenerationSettings {
  /** Legacy is accepted only for old callers; current UI/model requests use Auto or Exact. */
  outputMode?: "auto" | "exact" | "legacy";
  width?: number;
  height?: number;
  durationMs?: number;
  sampleRate?: number;
  fps?: number;
  includeAudio?: boolean;
  /** Interactive target, not a model/output ceiling. */
  targetLatencyMs?: number;
  previewIntervalMs?: number;
}

export interface ModalityGenerateRequest {
  brainId: string;
  modality: ModalityKind;
  prompt?: string;
  conceptIds?: string[];
  /** Full immutable structural ID argument set; never a diagnostic page. */
  conceptIdView?: import("./conceptIdView").ConceptIdView;
  sourceTurnId?: string;
  inputPath?: string;
  settings?: ModalityGenerationSettings;
  /** Worker-issued correlation for media already decoding during chat. */
  neuralActionId?: string;
  seed?: number;
}

export interface NeuralSpeechGenerateRequest {
  brainId: string;
  requestId: string;
  text: string;
  rate?: number;
}

export interface GeneratedArtifact {
  id: string;
  brainId: string;
  modality: Exclude<ModalityKind, "vision">;
  mimeType: string;
  sha256: string;
  bytes: number;
  createdAt: string;
  seed?: number;
  initialization?: string;
  qualityNote?: string;
  mediaUrl?: string;
  available: boolean;
  unavailableReason?: "missing" | "integrity-failed";
}

export interface GeneratedArtifactPage {
  brainId: string;
  artifacts: GeneratedArtifact[];
  totalArtifacts: number;
  nextCursor?: string;
}

/**
 * Read-only, committed neural-media readiness. Generic audio perception
 * and generation are deliberately separate from ASR/TTS: a sound decoder is
 * not advertised as an intelligible voice model.
 */
export interface NeuralModalityCapabilities {
  brainId: string;
  hardwareTier: HardwareTier;
  imagePerception: boolean;
  audioPerception: boolean;
  videoPerception: boolean;
  imageGeneration: boolean;
  audioGeneration: boolean;
  videoGeneration: boolean;
  neuralSpeechRecognition: boolean;
  neuralSpeechSynthesis: boolean;
  /** Physical same-brain waveform route, not a claim of intelligible speech. */
  audioRegionAvailable?: boolean;
  speechPairedExamples?: number;
  speechQuality?: "needs-speech-training" | "unverified";
  synchronizedVideoAudioGeneration: boolean;
  sameBrainSubstrate: true;
  hiddenBehavioralPrompt: false;
  detail: string;
}

export type LiveObservationModality = "image" | "audio" | "video";
export type LiveObservationCaptureMode =
  | "auto"
  | "motion"
  | "balanced"
  | "detail";
export type LiveObservationBenchmarkClass =
  | "fallback"
  | "balanced"
  | "high"
  | "native";
export type LiveObservationPermissionSource =
  | "camera"
  | "microphone"
  | "screen"
  | "mixed";

/**
 * Evidence supplied by the trusted Electron capture controller. This records
 * device authority; it is never model-facing behavioral text.
 */
export interface LiveObservationPermission {
  source: LiveObservationPermissionSource;
  granted: true;
  scope: "session";
  grantedAt: string;
  /** Optional one-way identifier; raw OS device ids must not cross preload. */
  deviceIdHash?: string;
}

export interface LiveObservationSessionStartRequest {
  brainId: string;
  modalities: LiveObservationModality[];
  permission: LiveObservationPermission;
  /** working = temporary recurrent state; neural = assemblies/STDP, never raw bytes. */
  retention?: "working" | "neural";
  /** Bounded transport pressure only; it never limits committed dataset traversal. */
  maxInFlight?: number;
  /**
   * Trusted capture negotiation. There is no product resolution/FPS ceiling:
   * actual values are bounded by the source, current device resources, and
   * transport backpressure. Visual fallback is 320x180 at 1 FPS.
   */
  capture?: {
    mode: LiveObservationCaptureMode;
    width?: number;
    height?: number;
    fps?: number;
    sourceNativeWidth?: number;
    sourceNativeHeight?: number;
    sourceNativeFps?: number;
    audioSampleRate?: number;
    benchmarkClass: LiveObservationBenchmarkClass;
  };
}

export interface LiveObservationPacket {
  sessionId: string;
  /** Negotiated host revision at the actual capture handoff. */
  captureRevision?: number;
  modality: LiveObservationModality;
  sequence: number;
  /** Monotonic capture timestamp supplied by the trusted controller. */
  timestampMs: number;
  mimeType: string;
  data: Uint8Array;
  settings?: {
    sampleRate?: number;
    channels?: number;
    width?: number;
    height?: number;
    durationMs?: number;
    observationControlId?: string;
    resolutionMode?: "native" | "current" | "custom";
    burstIndex?: number;
    burstCount?: number;
  };
}

export interface LiveObservationSession {
  id: string;
  brainId: string;
  state: "active" | "stopping" | "stopped" | "cancelled";
  modalities: LiveObservationModality[];
  permission: LiveObservationPermission;
  retention: "working" | "neural";
  maxInFlight: number;
  /** Resource/source-derived transport bound, never a fixed product limit. */
  maxPacketBytes: number;
  inFlight: number;
  packetsReceived: number;
  packetsAccepted: number;
  packetsDroppedBackpressure: number;
  bytesAccepted: number;
  lastSequence: number;
  createdAt: string;
  updatedAt: string;
  capabilities: {
    imageNeural: boolean;
    audioNeural: boolean;
    videoNeural: boolean;
    /** Human snapshot bursts use this already-negotiated resolution/revision. */
    fixedCurrentSnapshotBurst?: true;
    /** Temporary exact measured camera/screen geometry, not permission. */
    measuredConfigure?: true;
    /** Main may retain this approved session's handle during an exact warm pause, with delivery off. */
    retainedNeuralPauseCapture?: true;
  };
  capture: {
    mode: LiveObservationCaptureMode;
    width?: number;
    height?: number;
    fps?: number;
    sourceNativeWidth?: number;
    sourceNativeHeight?: number;
    sourceNativeFps?: number;
    audioSampleRate?: number;
    benchmarkClass: LiveObservationBenchmarkClass;
    revision: number;
  };
}

export interface LiveObservationControl {
  id: string;
  sessionId: string;
  kind: "configure" | "snapshot";
  source: "human" | "brain";
  temporary: true;
  requested: {
    mode?: LiveObservationCaptureMode;
    width?: number;
    height?: number;
    fps?: number;
    /** Compatibility signal for a native-resolution snapshot. */
    fullResolution?: true;
    /** Defaults to native; custom requires width and height. */
    resolutionMode?: "native" | "current" | "custom";
    /** Short burst length; applied value is resource/source bounded. */
    burstCount?: number;
    /** Inter-frame delay; applied value is resource/source bounded. */
    intervalMs?: number;
    /** Temporary configure duration; applied value is resource bounded. */
    durationMs?: number;
  };
  state: "requested" | "applied" | "rejected" | "cancelled" | "reverted";
  actual?: {
    mode: LiveObservationCaptureMode;
    width?: number;
    height?: number;
    fps?: number;
    fullResolution?: true;
    resolutionMode?: "native" | "current" | "custom";
    burstCount?: number;
    intervalMs?: number;
    durationMs?: number;
    /** Capture revision restored after a temporary configure action. */
    revertToRevision?: number;
    revision: number;
  };
  reason?: string;
  createdAt: string;
  updatedAt: string;
}

export interface LiveObservationControlResolution {
  sessionId: string;
  controlId: string;
  state: "applied" | "rejected" | "cancelled" | "reverted";
  actual?: LiveObservationControl["actual"];
  reason?: string;
}

export interface LiveObservationControlRequest {
  sessionId: string;
  kind: LiveObservationControl["kind"];
  requested: LiveObservationControl["requested"];
}

export interface LiveObservationPacketResult {
  session: LiveObservationSession;
  accepted: boolean;
  reason?: "backpressure" | "session-stopped";
  observation?: {
    assemblyId?: string | null;
    spikeRate: number;
    novelty: number;
    packetSha256: string;
    rawPacketStored: false;
    datasetCoverageCommitted: false;
    sameBrainSharedIdeaSpace: true;
    hiddenBehavioralPrompt: false;
    perception?: {
      sourceWidth: number;
      sourceHeight: number;
      globalDecodedWidth: number;
      globalDecodedHeight: number;
      tilesAvailable: number;
      tilesEncoded: number;
      tileCoverage: number;
      tileInputSize: number;
      tileGridRows: number;
      tileGridColumns: number;
      tileSelection: "uniform-resource-scaled";
      tileBinding: "ternary-position-vsa";
      spatialTileEncoder: "same-brain-ternary-image-region" | "same-brain-mini-littlebit-image-region";
      temporalFrames: number;
      rawTilesStored: false;
    };
    observationControlId?: string;
    resolutionMode?: "native" | "current" | "custom";
    burstIndex?: number;
    burstCount?: number;
  };
  actions?: StructuredAction[];
  controls?: LiveObservationControl[];
}

export interface LiveObservationEvent {
  type:
    | "started"
    | "packet"
    | "backpressure"
    | "action"
    | "control"
    | "stopped"
    | "cancelled";
  session: LiveObservationSession;
  packet?: LiveObservationPacketResult;
  actions?: StructuredAction[];
  control?: LiveObservationControl;
}

export interface TraceQuery {
  limit?: number;
  before?: string;
}

export interface CatalogEntry {
  id: string;
  name: string;
  description: string;
  sourceUrl: string;
  license: string;
  sha256?: string;
  kind: "brain" | "recipe" | "dataset";
}

export interface BuildRecipe {
  schemaVersion: 1;
  id: string;
  name: string;
  description: string;
  source: string;
  sha256: string;
  license: string;
  provenanceUrl?: string;
  origin: "ground-up";
  hardwareTier: HardwareTier;
  modalities: ModalityKind[];
  toolPermissions: Array<{
    toolId: string;
    level: ToolPermissionLevel;
  }>;
  config: BrainConfig;
}

export interface AgentMergeRetainedContext {
  version: 1;
  sourceSha256: string;
  targetSha256: string;
  sourceTokens: number;
  targetTokens: number;
  duplicateTokens: number;
  addedTokens: number;
}

export interface AgentMergeSubstratePreview {
  schemaVersion: 1;
  engineSchemaVersion: 1;
  digest: string;
  retainedContext?: AgentMergeRetainedContext;
  sourceStateSha256: string;
  targetStateSha256: string;
  sourceParameterSha256: string;
  targetParameterSha256: string;
  sourceConfigSha256: string;
  targetConfigSha256: string;
  sourceCounts: {
    neurons: number;
    assemblies: number;
    synapses: number;
    replayExamples: number;
  };
  targetCounts: {
    neurons: number;
    assemblies: number;
    synapses: number;
    replayExamples: number;
  };
  additions: {
    neurons: number;
    assemblies: number;
    synapses: number;
    replayExamples: number;
  };
  duplicates: {
    neurons: number;
    assemblies: number;
    synapses: number;
    replayExamples: number;
  };
  divergent: {
    neurons: number;
    assemblies: number;
    synapses: number;
  };
  weightsAveraged: false;
}

export interface AgentMergePreview {
  sourceBrainId: string;
  targetBrainId: string;
  reviewToken: string;
  /** Authoritative worker state bound into reviewToken and rechecked at merge. */
  substrate: AgentMergeSubstratePreview;
  /** Connected Mini learned roles in the exact preview, not an overlay count. */
  learnedMiniRoles?: number;
  newConcepts: number;
  newIdeas: number;
  newSynapses: number;
  newEvidence: number;
  duplicateEvidence: number;
  newFiles: number;
  duplicateFiles: number;
  skippedFiles: number;
  fileBytes: number;
  files: AgentMergeFilePreview[];
  conflicts: string[];
  note: string;
}

export interface AgentMergeFilePreview {
  kind: "artifact" | "evidence";
  sourcePath: string;
  destinationPath: string;
  sha256: string;
  bytes: number;
  disposition: "copy" | "duplicate";
}

export interface EngineHealth {
  ready: boolean;
  worker: "python" | "unavailable";
  protocolVersion: number;
  detail: string;
  pid?: number;
}

export type StandardHardwareTier = "micro" | "personal" | "gpu" | "workstation";
export type HardwareTier = StandardHardwareTier | "ultra-workstation";

export interface HardwareProfile {
  platform: string;
  architecture: string;
  logicalCpus: number;
  totalMemoryBytes: number;
  availableMemoryBytes: number;
  gpu: {
    available: boolean;
    vendor?: string;
    device?: string;
    driver?: string;
    details?: Record<string, unknown>;
  };
  recommendedTier: StandardHardwareTier;
  recommendation: string;
}

export interface ToolInvocation {
  brainId: string;
  toolId: string;
  action: string;
  arguments: Record<string, unknown>;
  approvalToken?: string;
}

export interface ToolExecutionResult {
  /** Ultra only: actual dispatch duration in a named monotonic clock domain. */
  ultraTiming?: import("./ultraToolTiming").UltraToolTiming;
  /** Separate advisory review; it can require Ask but never grant tool authority. */
  actionReview?: import("./actionReviewer").ActionReviewerApprovalReview;
  /** Entered trusted dispatch after authorization; does not assert a failed attempt changed external state. */
  dispatchStarted?: true;
  id: string;
  toolId: string;
  action: string;
  state: "approval-required" | "complete" | "failed";
  startedAt: string;
  finishedAt?: string;
  output?: unknown;
  error?: string;
  approvalToken?: string;
  approvalExpiresAt?: string;
  /** A stored terminal outcome was delivered; no external dispatch ran again. */
  recoveredEffectReceipt?: { evidenceId: string; originalActionEventId: string; originalBrainId: string };
  /** Main-owned committed task custody on a failed/unknown wait; never means remote completion. */
  mcpTaskReceipt?: import("./mcpTasks").McpTaskReceipt;
}

export type ActionKind =
  | "talk"
  | "tool"
  | "imagine"
  | "agent"
  | "ponder"
  | "learn"
  | "evolve"
  | "stop";

export type ActionSource = "human" | "brain" | "organic";

/**
 * A model-facing action channel. Tool capability schemas enter the neural
 * runtime as structured vectors; this value is never a behavioral prompt.
 */
export interface StructuredAction {
  kind: ActionKind;
  source: ActionSource;
  toolId?: string;
  action?: string;
  arguments: Record<string, unknown>;
  confidence?: number;
  /** Same-cortex emission identity; transport/audit only, not a model prompt. */
  actionId?: string;
  inputSchema?: Record<string, unknown>;
  selectionPhase?: string;
  selectionStep?: number;
  /** Native selected-result lane; not a model argument or a permission. */
  bestWorkInlineResult?: true;
  /** Selected native action must wait for the parent writer to be released. */
  bestWorkDeferredResult?: true;
  /** Native invocation provenance, never supplied as a tool argument. */
  parentPonderActionId?: string;
}

export interface ActionReplyAnchor {
  turnId: string;
  /** Bound only after the canonical brain message matches the public stream. */
  messageId?: string;
  utf16Offset: number;
  prefixSha256: string;
}

export interface PublicReplyTextBinding {
  format: "omni-public-reply-text-binding";
  version: 1;
  normalization: "identity" | "strip";
  rawSha256: string;
  canonicalSha256: string;
  rawUtf16Length: number;
  canonicalUtf16Length: number;
  removedPrefixUtf16: number;
  removedSuffixUtf16: number;
}

export interface ActionEvent {
  id: string;
  brainId: string;
  /** Opaque worker correlation; never part of the model-facing arguments. */
  neuralActionId?: string;
  /** Main-owned exact chat invocation, not model/tool argument authority. */
  chatTurnId?: string;
  /** A native action selected inside this same-turn Ponder invocation. */
  parentPonderActionEventId?: string;
  /** Measured public reply prefix; self-report/private text is excluded. */
  replyAnchor?: ActionReplyAnchor;
  action: StructuredAction;
  state:
    | "proposed"
    | "running"
    | "approval-required"
    | "complete"
    | "failed"
    | "stopped";
  createdAt: string;
  updatedAt: string;
  /** Live local-runtime progress for long imagination/tool actions. */
  progress?: number;
  statusLabel?: string;
  runtimeJobId?: string;
  /** Exact artifact cancellation is pending; not a stopped/failed chat turn. */
  cancellationRequested?: boolean;
  inlineGenerationOwned?: boolean;
  execution?: ToolExecutionResult;
  /** Verified current-owner UI projection; original execution.output is immutable. */
  mcpAppView?: import("./mcpAppArtifacts").McpAppViewProjection;
  /** Current host-owned progress; the original tool execution receipt stays immutable. */
  unlearningJob?: NativeUnlearningJob;
  evolutionRunId?: string;
  /** Latest safe progressive preview for an imagination action. */
  preview?: ModalityPreview;
  error?: string;
  attentionEpoch?: number;
}

/**
 * Resolve one already-visible Ask action without creating another chat turn.
 * Main owns the action arguments and completed tool output; the renderer sends
 * only opaque correlation identifiers and the single-use approval token.
 */
export interface ApprovedChatActionRequest {
  brainId: string;
  actionEventId: string;
  approvalToken: string;
}

export interface ApprovedChatActionResult {
  actionEvent: ActionEvent;
  learned: boolean;
  brain?: BrainDocument;
  learningError?: string;
}

export interface ConversationLedgerEntry {
  sequence: number;
  id: string;
  kind: "message" | "action" | "trace";
  createdAt: string;
  attentionEpoch: number;
  payloadSha256: string;
  rowSha256: string;
  message?: ChatMessage;
  action?: ActionEvent;
  trace?: ThoughtTrace;
}

export interface ConversationLedgerPage {
  brainId: string;
  entries: ConversationLedgerEntry[];
  totalEntries: number;
  hasOlder: boolean;
  beforeSequence?: number;
  nextBeforeSequence?: number;
  headSequence: number;
  headSha256: string;
}

/**
 * Progressive media is display-only until the corresponding action completes.
 * The main process validates and bounds every field before it crosses preload.
 */
export interface ModalityPreview {
  /** Versioned fields travel through the existing protocol-1 job/action stream. */
  schemaVersion?: 1;
  revision: number;
  progress?: number;
  statusLabel?: string;
  mimeType?: string;
  dataUrl?: string;
  /** Main-process lease; contains no filesystem path or media bytes. */
  mediaUrl?: string;
  path?: string;
  artifactPath?: string;
  modality?: Exclude<ModalityKind, "vision">;
  stage?:
    | "diffusion-vq-decode"
    | "codec-waveform"
    | "temporal-frame-timeline";
  completedUnits?: number;
  totalUnits?: number;
  previewCount?: number;
  width?: number;
  height?: number;
  sampleCount?: number;
  totalSamples?: number;
  durationMs?: number;
  sampleRate?: number;
  mediaTimeline?: import("./nativeMediaTimeline").NativeMediaTimeline;
  fps?: number;
  frameCount?: number;
  totalFrames?: number;
  hardwareTier?: HardwareTier;
  cadence?: "hardware-aware-bounded-synchronous";
  producer?: "same-brain-decoder";
  /** SHA-256 of the exact encoded bytes carried by dataUrl for this revision. */
  payloadSha256?: string;
  actualDecoderOutput?: true;
  spatialResolutionReduced?: false;
  hardwareScaled?: true;
  modelDefinedMaximum?: null;
  trained?: boolean;
  trainingState?: "untrained-diagnostic" | "trained-unverified-quality";
  semanticQualityClaimed?: false;
  partialCoverage?: boolean;
  coveredFraction?: number;
  ideaSource?:
    | "manual-prompt-and-active-assemblies"
    | "manual-prompt"
    | "active-assemblies"
    | "active-working-memory"
    | "active-liquid-state"
    | "intrinsic-neural-cold-start";
  activeAssemblyCount?: number;
  promptProvided?: boolean;
}

interface ChatStreamEventBase {
  id: string;
  brainId: string;
  turnId: string;
  sequence: number;
  createdAt: string;
}

export type RuntimeActivityOwner =
  | "build"
  | "chat"
  | "evolution"
  | "training"
  | "ingestion"
  | "modality"
  | "inspection"
  | "idle"
  | "system";

export interface RuntimeActivityReference {
  requestId: string;
  owner: RuntimeActivityOwner;
  label: string;
  method: string;
  brainId?: string;
  jobId?: string;
  turnId?: string;
}

export interface ChatQueueState {
  position: number;
  queuedBehind: RuntimeActivityReference;
}

export interface ChatCancellationState {
  phase: "pending" | "queued" | "running";
  /** True only when the cancelled turn never owned the worker. */
  unrelatedActivityContinues: boolean;
  /** True only after a dispatched worker has actually exited. */
  workerTerminationAcknowledged: boolean;
}

export interface ChatTokenStreamEvent extends ChatStreamEventBase {
  type: "chat-token";
  delta: string;
  /** Actual native output token count, including non-printing boundary tokens. */
  outputTokens?: number;
  outputElapsedMs?: number;
  tokensPerSecond?: number;
}

export interface ChatCognitionStreamEvent extends ChatStreamEventBase {
  type: "chat-cognition";
  progress: import("./cognition").CognitionProgress;
}

export interface ChatContextStreamEvent extends ChatStreamEventBase {
  type: "chat-context";
  context: import("./liveContextTelemetry").NativeContextMeasurement;
}

export interface ChatPonderSelfReportStreamEvent extends ChatStreamEventBase {
  type: "chat-ponder-self-report";
  report: import("./ponderSelfReport").PonderSelfReportDelta;
}

export interface ChatActionStreamEvent extends ChatStreamEventBase {
  type: "chat-action";
  actionEvent: ActionEvent;
}

export interface ChatModalityPreviewStreamEvent extends ChatStreamEventBase {
  type: "modality-preview";
  actionId: string;
  preview: ModalityPreview;
}

/**
 * Generation has ended and post-reply neural work remains active. During the
 * first phase the visible turn itself is not committed yet. During action
 * integration the visible turn is committed and only the completed, visible
 * action result is entering neural learning; it is never a synthetic message.
 */
export interface ChatPhaseStreamEvent extends ChatStreamEventBase {
  type: "chat-phase";
  phase: "reply-complete-learning" | "action-result-learning";
  replyComplete: true;
  turnCommitted: boolean;
  learning: true;
  saving: true;
}

/** Exact durable reply, published before optional action/result work settles. */
export interface ChatReplyCommittedStreamEvent extends ChatStreamEventBase {
  type: "chat-reply-committed";
  humanMessage: ChatMessage;
  brainMessage: ChatMessage;
  pendingActions: number;
  desktopOutputCopy?: import("./chatOutputDesktop").ChatOutputDesktopReceipt;
}

/** Presentation only; never a saved frontier or resource/continuation grant. */
export interface ChatOutputRecoveryStreamEvent extends ChatStreamEventBase {
  type: "chat-output-recovery";
  state: "held" | "resuming";
  /** Only this exact active pre-Core Best Work agent batch may show RAM review. */
  recoveryKind?: "best-work-agent-ram";
  notice: string;
}

/** Rich replies have one brain-scoped presentation owner per desktop frame;
 * unscoped observers keep receiving scalar/token/action events only. */
export interface ChatStreamSubscriptionOptions {
  brainId?: string;
  committedReplies?: boolean;
}

export interface ChatInputAcceptedStreamEvent extends ChatStreamEventBase {
  type: "chat-input-accepted";
  inputReceipt: ChatInputAcceptedReceipt;
  humanMessage: ChatMessage;
}

/** Main-only Clock provenance. Renderer input cannot request a scheduled turn. */
export interface ChatScheduledWake {
  scheduleId: string;
  occurrenceId: string;
  selfWaitId?: string;
}

export interface ChatStateStreamEvent extends ChatStreamEventBase {
  type: "chat-state";
  /** Main-only provenance. Human IPC input cannot request this marker. */
  hostInitiated?: "ide";
  scheduledWake?: ChatScheduledWake;
  /** Trusted Main association with an already-saved wait, not a native suspension. */
  selfWait?: { waitId: string };
  state: "started" | "queued" | "complete" | "steered" | "stopped" | "no-reply" | "cancelled" | "failed" | "suspended" | "detached";
  suspension?: import("./chatSuspension").ChatHostSuspensionReceipt;
  error?: string;
  /** Nonblocking setup/learning diagnostics for this turn. */
  notices?: string[];
  queue?: ChatQueueState;
  cancellation?: ChatCancellationState;
  /** Typed operational correlation only; it is not model-facing prose. */
  turnMetadata?: ChatTurnMetadata;
}

/**
 * One typed, ordered renderer stream. No response prose, tags, or hidden
 * instructions are parsed to manufacture an action.
 */
export type ChatStreamEvent =
  | import("./idleSpeechStream").IdleSpeechStreamEvent
  | ChatContextStreamEvent
  | ChatCognitionStreamEvent
  | ChatPonderSelfReportStreamEvent
  | ChatInputAcceptedStreamEvent
  | ChatTokenStreamEvent
  | ChatActionStreamEvent
  | ChatModalityPreviewStreamEvent
  | ChatPhaseStreamEvent
  | ChatReplyCommittedStreamEvent
  | ChatOutputRecoveryStreamEvent
  | ChatStateStreamEvent;

export interface IdleCognitionTrace {
  id: string;
  createdAt: string;
  mode: "ponder" | "imagine" | "rehearse";
  seed: number;
  promptTokenCount: 0;
  hiddenBehavioralPrompt: false;
  activeAssemblyIds: string[];
  organicState: Record<string, number>;
  liquidControls: Record<string, number>;
  stdpUpdate: number;
  spikeRate: number;
  rehearsal: {
    loss: number;
    reconstructionLoss: number;
    temporalLoss: number;
    stabilityLoss: number;
  };
  parameterChecksumBefore: string;
  parameterChecksumAfter: string;
  parameterDeltaNorm: number;
  coreParameterDeltaNorm?: number;
  parameterDeltaScope?: Record<string, unknown>;
  substrateParameterDeltaNorm?: null;
  substrateParameterDeltaMeasured?: false;
  parameterChecksumScope?: string;
  actionPolicyScores: Record<ActionKind, number>;
  proposedActionKinds: ActionKind[];
  /** Original prompt-free job; a later human steer does not rename its source. */
  idleSpeech?: {
    jobId: string;
    promptFree: true;
    cognitionRepeated: false;
    generatedTokens: number;
    stopReason: "learned-boundary" | "native-action-stop" | "steered";
  };
  note: string;
}

export interface IdleCycleResult {
  brainId: string;
  ran: boolean;
  reason?:
    | "instance-unloaded"
    | "idle-cognition-disabled"
    | "idle-learning-disabled"
    | "initial-learning"
    | "foreground-work"
    | "idle-speech-paused"
    | "cooldown"
    | "no-learned-assemblies"
    | "no-pending-replay"
    | "no-idle-memory";
  retryAfterSeconds?: number;
  trace?: IdleCognitionTrace;
  actions: StructuredAction[];
  actionEvents?: ActionEvent[];
  metrics?: Record<string, unknown>;
  runtimeCard?: BrainRuntimeCard;
  idleSpeech?: {
    jobId: string;
    durable: boolean;
    promptFree: true;
    cognitionRepeated: false;
    discarded: false;
  };
}

export type EvolutionRunState =
  | "experimenting"
  | "stopping"
  | "awaiting-review"
  | "promoted"
  | "rejected"
  | "stopped"
  | "failed"
  | "rolled-back";

export interface EvolutionEvaluation {
  id: string;
  createdAt: string;
  passed: boolean;
  diffSha256?: string;
  checks: Array<{
    name: string;
    passed: boolean;
    exitCode?: number;
  }>;
}

export interface PromotionRecord {
  id: string;
  candidateId: string;
  createdAt: string;
  commit: string;
  parentCommit: string;
  diffSha256: string;
  rollbackCommit?: string;
  rolledBackAt?: string;
}

/**
 * A compare-and-write source mutation for an isolated evolution worktree.
 * Existing files require their exact SHA-256; null means the path must not
 * exist. This channel never interprets generated response prose.
 */
export interface EvolutionSourceEdit {
  path: string;
  content: string;
  expectedSha256: string | null;
}

export interface EvolutionSourceEditLineage {
  path: string;
  expectedSha256: string | null;
  resultSha256: string;
  bytes: number;
}

export interface EvolutionCandidate {
  id: string;
  runId: string;
  brainId: string;
  parentCandidateId?: string;
  generation: number;
  objective: string;
  state: EvolutionRunState;
  branch?: string;
  worktree?: string;
  createdAt: string;
  updatedAt: string;
  evaluations: EvolutionEvaluation[];
  promotion?: PromotionRecord;
  sourceEditLineage?: EvolutionSourceEditLineage[];
  authoredChangedPaths?: string[];
  authoredDiffSha256?: string;
  authoredBytes?: number;
  error?: string;
  /** Exact authorized request retained as operational lineage, not a prompt. */
  continuationRequest?: EvolutionStartRequest;
  processMeasurement?: Record<string, unknown>;
  /** This candidate can be evaluated, but cannot be installed in the current runtime. */
  promotionAvailable?: boolean;
  installationReceiptPending?: boolean;
}

export interface RecursiveEvolutionReassessment {
  format: "omni-observed-evolution-reassessment";
  formatVersion: 1;
  brainId: string;
  parentCandidateId: string;
  workerCandidateId?: string;
  candidateKind: NonNullable<EvolutionStartRequest["candidateKind"]>;
  configuration: EvolutionStartRequest;
  evaluation: Record<string, unknown>;
  promotion: Record<string, unknown>;
  processMeasurement?: Record<string, unknown>;
}

export interface EvolutionRun {
  id: string;
  brainId: string;
  objective: string;
  state: EvolutionRunState;
  recursive: boolean;
  generation: number;
  candidateIds: string[];
  createdAt: string;
  updatedAt: string;
  error?: string;
}

export interface EvolutionStartRequest {
  brainId: string;
  objective: string;
  recursive?: boolean;
  parentCandidateId?: string;
  /**
   * Edit-free requests default to a substrate overlay. Source candidates are
   * accepted only with exact typed sourceEdits. Neural, data, substrate, and
   * architecture candidates use isolated worker-owned safe-tensor overlays.
   * Width/head changes require retained-state migration, training, held-out
   * evaluation and a promotion decision tied to that exact evaluated state.
   */
  candidateKind?: "source" | "neural" | "data" | "substrate" | "architecture" | "weights";
  /** Direct logical connection changes, evaluated without pretending they are gradient training. */
  weightPatch?: NativeWeightPatch;
  texts?: string[];
  sourceIds?: string[];
  epochs?: number;
  learningRate?: number;
  latentReplay?: boolean;
  /** One-shot Sleep-method learning operation on this brain's isolated candidate.
   * Not a persistent mode, a second deployed model, or an alias for latent replay. */
  nap?: boolean;
  /** Autonomous whole-task practice inside a private, verifiable data workspace.
   * Uses this brain's existing parameters; not a critic, prompt loop, or new model. */
  practice?: boolean;
  /** Explicitly selected practice-evaluation JSONL files; never final holdouts. */
  napDevelopment?: Array<{ path: string; records: number }>;
  objectives?: string[];
  provenance?: Record<string, unknown>;
  /**
   * Typed source candidate authoring. Edits are applied only inside the new
   * isolated worktree, before it becomes externally visible.
   */
  sourceEdits?: EvolutionSourceEdit[];
  architectureChange?:
    | { mutation: "grow-experts"; addExperts?: number }
    | { mutation: "grow-depth"; addLayers?: number }
    | { mutation: "grow-router"; addNeurons?: number }
    | { mutation: "grow-regions"; addRegions?: number; neuronsPerRegion: number }
    | { mutation: "resize-width"; dModel: number; feedForward?: number; nHeads?: number; regionPath?: string[] }
    | { mutation: "repartition-heads"; nHeads: number; regionPath?: string[] };
  /** Explicit real-data holdouts for an isolated width/head candidate. The
   * protected evaluator, not a generated score, decides promotion. */
  geometryHoldouts?: {
    token: Array<{ path: string; records: number }>;
    modality: Array<{ path: string; kind: "image" | "audio" | "video"; conditionText: string }>;
    tool: Array<{ path: string; records: number }>;
  };
}

export interface EvolutionApprovalRequest {
  brainId: string;
  candidateId: string;
  tests?: Array<"typecheck" | "unit" | "build">;
  timeoutMs?: number;
}

export interface EvolutionRollbackRequest {
  brainId: string;
  candidateId: string;
}

export interface MobileGatewayDevice {
  id: string;
  name: string;
  createdAt: string;
  lastSeenAt: string;
}

export interface MobileGatewayStatus {
  schemaVersion: 1;
  protocolVersion: 2;
  state: "stopped" | "listening";
  allowLan: boolean;
  transportSecurity: "stopped" | "loopback-http" | "certificate-pinned-tls";
  port?: number;
  /** HTTP loopback/emulator or HTTPS LAN addresses with an out-of-band pin fragment. */
  baseUrls: string[];
  /** Public SHA-256 identity displayed and encoded into LAN pairing addresses. */
  certificateSha256?: string;
  devices: MobileGatewayDevice[];
}

export interface MobilePairingSession extends MobileGatewayStatus {
  state: "listening";
  code: string;
  expiresAt: string;
}

export interface MobileGatewayStartRequest {
  /**
   * False binds only to this computer. True is an explicit trusted-LAN opt-in;
   * every advertised LAN address uses the installation's pinned TLS identity.
   */
  allowLan: boolean;
}

/** Correlation for Main to recheck its held Best Work owner, not authority from the renderer. */
export interface BrainResourceUpdateScope {
  bestWorkRamTurnId: string;
}

export interface OmniApi {
  rag?: import("./rag").RagApi;
  desktopUpdates?: import("./desktopUpdates").DesktopUpdatesApi;
  sideChat?: import("./sideChat").SideChatApi;
  appSettings?: import("./appSettings").AppSettingsApi;
  teaching?: import("./teaching").TeachingApi;
  remoteHosting?: import("./remoteHosting").RemoteHostingApi;
  userProfile: import("./userProfile").UserProfileApi;
  starterMaterials: import("./starterMaterials").StarterMaterialsApi;
  workspaceTabs?: import("./workspaceTabs").WorkspaceTabsApi;
  modelCatalog?: import("./modelCatalog").ModelCatalogApi;
  nativeOperationAuto: import("./nativeOperationAuto").NativeOperationAutoApi;
  wholeBrainInspection: import("./wholeBrainInspection").WholeBrainInspectionApi;
  cachedDecoderExecution: import("./cachedDecoderExecution").CachedDecoderExecutionApi;
  decoderExecution: import("./decoderExecution").DecoderExecutionApi;
  portable: import("./portableWorkspace").PortableWorkspaceApi;
  regionalExecution: import("./regionalExecution").RegionalExecutionApi;
  advice: import("./externalAdvice").ExternalAdviceApi;
  localTeacher: import("./localTeacher").LocalTeacherApi;
  processMemory: import("./processMemory").ProcessMemoryApi;
  voice: import("./voiceRouting").InstanceVoiceApi;
  maps: import("./maps").MapConnectionsApi;
  calendars?: import("./calendar").CalendarConnectionsApi;
  pluginBackend?: import("./pluginBackend").PluginBackendApi;
  pluginApplication?: import("./pluginApplication").PluginApplicationApi;
  adobeDocuments?: import("./adobeDocuments").AdobeDocumentConnectionsApi;
  clock: import("./clock").ClockWorkspaceApi;
  automation: import("./automation").AutomationWorkspaceApi;
  substrate: import("./sparseSubstrateTransfer").SparseSubstrateUiApi;
  window: {
    minimize(): Promise<void>;
    maximize(): Promise<void>;
    close(): Promise<void>;
    isMaximized(): Promise<boolean>;
    openExternal(url: string): Promise<void>;
    revealDataFolder(): Promise<void>;
    platform(): Promise<string>;
    workStatus(): Promise<import("./osWorkLease").OsWorkLeaseStatus>;
    setAppearance(request: NativeAppearanceRequest): Promise<NativeAppearanceState>;
    touchBar: import("./touchBar").TouchBarApi;
  };
  brain: import("./instanceLifecycleApi").InstanceLifecycleApi & {
    workspaceControls?: import("./chatWorkspaceControls").ChatWorkspaceControlApi;
    list(): Promise<BrainSummary[]>;
    get(id: string): Promise<BrainDocument>;
    create(request: CreateBrainRequest): Promise<BrainDocument>;
    completeInitialization(id: string): Promise<BrainDocument>;
    retryInitialization(id: string): Promise<BrainDocument>;
    update(id: string, config: BrainConfig, scope?: BrainResourceUpdateScope): Promise<BrainDocument>;
    setOnlineLearning(id: string, enabled: boolean): Promise<BrainDocument>;
    setActiveMode(id: string, enabled: boolean): Promise<BrainActiveModeResult>;
    duplicate(id: string, name?: string, operationId?: string): Promise<BrainDocument>;
    fork(id: string, name?: string, operationId?: string): Promise<BrainDocument>;
    startFullMerge(request: import("./fullMerge").FullMergeStartRequest): Promise<import("./fullMerge").FullMergeProgress>;
    listFullMerges(): Promise<import("./fullMerge").FullMergeProgress[]>;
    fullMergeStatus(operationId: string): Promise<import("./fullMerge").FullMergeProgress>;
    pauseFullMerge(operationId: string): Promise<import("./fullMerge").FullMergeProgress>;
    resumeFullMerge(operationId: string): Promise<import("./fullMerge").FullMergeProgress>;
    cancelFullMerge(operationId: string): Promise<import("./fullMerge").FullMergeProgress>;
    fullMergeHistory(brainId: string, afterSequence?: number, limit?: number): Promise<import("./fullMerge").FullMergeHistoryPage>;
    fullMergePendingIngestions(brainId: string): Promise<import("./fullMerge").FullMergePendingIngestion[]>;
    resumeFullMergeIngestion(request: import("./fullMerge").FullMergeResumeIngestionRequest): Promise<RuntimeJob | null>;
    onFullMerge(listener: (progress: import("./fullMerge").FullMergeProgress) => void): () => void;
    pauseStorageOperation(operationId: string): Promise<BrainStorageOperationEvent>;
    resumeStorageOperation(operationId: string): Promise<BrainStorageOperationEvent>;
    cancelStorageOperation(operationId: string): Promise<BrainStorageOperationEvent>;
    onStorageOperation(listener: (event: BrainStorageOperationEvent) => void): () => void;
    remove(request: DeleteInstanceRequest): Promise<DeleteInstanceResult>;
    snapshot(
      id: string,
      label?: string,
      operationId?: string
    ): Promise<BrainSnapshotSummary>;
    listSnapshots(id: string): Promise<BrainSnapshotSummary[]>;
    restoreSnapshot(
      id: string,
      snapshotId: string,
      operationId?: string
    ): Promise<BrainDocument>;
    export(id: string, mode?: BrainExportMode, operationId?: string, includeRawHistory?: boolean): Promise<string | null>;
    importFile(operationId?: string): Promise<BrainDocument | null>;
    onImported(listener: (brain: BrainDocument) => void): () => void;
    onImportFailed(listener: (failure: BrainImportFailure) => void): () => void;
    onBuild(listener: (event: BuildProgressEvent) => void): () => void;
    health(id?: string): Promise<EngineHealth>;
    persistedSubstrateOverview(id: string): Promise<PersistedSubstrateOverview | null>;
    querySubstrate(id: string, query?: SubstrateQuery): Promise<SubstratePage>;
    queryConceptIds(id: string, view: import("./conceptIdView").ConceptIdView, sourceTurnId: string, offset?: number): Promise<import("./conceptIdView").ConceptIdPage>;
    queryCortex(id: string, query?: CortexQuery): Promise<CortexPage>;
    cortexActivity(id: string, query: CortexActivityQuery): Promise<CortexActivity>;
    routerActivity(id: string, query: import("./routerActivity").RouterSpikeQuery): Promise<import("./routerActivity").RouterSpikeActivity>;
    workspace(id: string): Promise<WorkspaceSnapshot>;
    freshAttention(id: string): Promise<FreshAttentionResult>;
    journalPage(
      id: string,
      cursor?: string,
      limit?: number
    ): Promise<JournalLedgerPage>;
  };
  chat: {
    acknowledgeOutputCopy(receipt: import("./chatOutputDesktop").ChatOutputDesktopReceipt): Promise<void>;
    onOutputRecovery?(listener: (notice: import("./chatOutputDesktop").ChatOutputRecoveryNotice) => void): () => void;
    onHostResult?(brainId: string, listener: (result: ChatResult) => void): () => void;
    directions: import("./steerDirections").SteerDirectionsApi;
    sendAudio(id: string, input: import("./nativeAudioChat").NativeAudioChatRequest, turnId?: string, turnMetadata?: ChatTurnMetadata): Promise<ChatResult>;
    audioInputCapabilities(id: string): Promise<{ brainId: string; loaded: true; available: boolean; sameBrainSubstrate: true; transcriptRequired: false; detail: string }>;
    send(
      id: string,
      input: string,
      turnId?: string,
      turnMetadata?: ChatTurnMetadata
    ): Promise<ChatResult>;
    cancel(id: string, turnId?: string): Promise<number>;
    steerBestWork(request: import("./bestWorkSteering").BestWorkSteeringRequest): Promise<boolean>;
    cancelInlineAction(id: string, turnId: string, actionEventId: string): Promise<{
      actionEvent: ActionEvent; acknowledged: boolean;
    }>;
    discardRetainedImagination(id: string, turnId: string, neuralActionId: string): Promise<import("./nativeImaginationDiscard").NativeImaginationDiscardResult>;
    recordDeliveryReceipt(
      id: string,
      receipt: ChatDeliveryReceiptRequest
    ): Promise<void>;
    approveAction(request: ApprovedChatActionRequest): Promise<ApprovedChatActionResult>;
    declineAction(request: ApprovedChatActionRequest): Promise<ActionEvent>;
    list(id: string): Promise<ChatMessage[]>;
    listPage(
      id: string,
      beforeSequence?: number,
      limit?: number
    ): Promise<ConversationLedgerPage>;
    feedback(request: FeedbackRequest): Promise<BrainDocument>;
    attachments: import("./taskAttachments").ChatTaskAttachmentsApi;
    onAction(listener: (event: ActionEvent) => void): () => void;
    onStream(listener: (event: ChatStreamEvent) => void, options?: ChatStreamSubscriptionOptions): () => void;
    attachIdleSpeech(id: string): Promise<{ requested: boolean }>;
  };
  questions: import("./userQuestions").UserQuestionsApi;
  learning: import("./learning").LearningApi;
  mobile: {
    status(): Promise<MobileGatewayStatus>;
    startPairing(request: MobileGatewayStartRequest): Promise<MobilePairingSession>;
    stop(): Promise<MobileGatewayStatus>;
    revoke(deviceId: string): Promise<MobileGatewayStatus>;
  };
  train: {
    cancel(jobId: string): Promise<RuntimeJob>;
    list(id?: string): Promise<RuntimeJob[]>;
    onEvent(listener: (event: RuntimeJobEvent) => void): () => void;
  };
  teacher: {
    status(connection?: ApiTeacherConnectionRequest): Promise<ApiTeacherProviderStatus[]>;
    saveCredential(request: ApiTeacherCredentialRequest): Promise<ApiTeacherProviderStatus[]>;
    removeCredential(provider: ApiTeacherProvider, endpoint?: string): Promise<ApiTeacherProviderStatus[]>;
    discoverModels(request: ApiTeacherModelDiscoveryRequest): Promise<ApiTeacherModelDiscoveryResult>;
    cancelModelDiscovery(request: ApiTeacherModelDiscoveryRequest): Promise<ApiTeacherModelDiscoveryCancellation>;
    start(request: ApiTeacherTrainingRequest): Promise<RuntimeJob>;
    cancel(jobId: string): Promise<RuntimeJob>;
    pause(request: ApiTeacherJobControlRequest): Promise<RuntimeJob>;
    resume(request: ApiTeacherJobControlRequest): Promise<RuntimeJob>;
    stop(request: ApiTeacherJobControlRequest): Promise<RuntimeJob>;
    details(request: ApiTeacherJobControlRequest): Promise<ApiTeacherDurableJobDetails>;
    resolveUncertain(request: ApiTeacherUncertainResolutionRequest): Promise<RuntimeJob>;
    list(brainId?: string): Promise<RuntimeJob[]>;
    onEvent(listener: (event: RuntimeJobEvent) => void): () => void;
  };
  mcp: {
    searchLibrary?: import("./mcpLibrary").McpLibraryApi["searchLibrary"];
    browseM8ven?: import("./mcpLibrary").McpLibraryApi["browseM8ven"];
    checkM8ven?: import("./mcpLibrary").McpLibraryApi["checkM8ven"];
    suggestLibrary?: import("./mcpLibrary").McpLibraryApi["suggestLibrary"];
    stageLibrary?: import("./mcpLibrary").McpLibraryApi["stageLibrary"];
    tasks?: import("./mcpTasks").McpTasksApi;
    roots: import("./mcpHostServices").McpRootsApi;
    diagnostics: import("./mcpHostServices").McpDiagnosticsApi;
    list(brainId: string): Promise<McpServerSummary[]>;
    registry(brainId: string): Promise<McpRegistrySummary>;
    catalog?(): Promise<import("./mcpPresets").McpCatalogSnapshot>;
    configure(request: McpRegistryUpdateRequest): Promise<void>;
    connectGoogleWorkspace?(brainId: string): Promise<import("./mcpAuth").McpOAuthStatus>;
    add(request: McpServerRegistrationRequest): Promise<McpServerSummary>;
    remove(brainId: string, serverId: string): Promise<boolean>;
    refresh(brainId: string, serverId: string): Promise<McpServerSummary>;
    authStatus(brainId: string, serverId: string): Promise<import("./mcpAuth").McpOAuthStatus>;
    authorize(brainId: string, serverId: string, input: import("./mcpAuth").McpOAuthStart): Promise<import("./mcpAuth").McpOAuthStatus>;
    cancelAuthorization(brainId: string, serverId: string): Promise<boolean>;
    disconnectAuthorization(brainId: string, serverId: string): Promise<void>;
    updateCredentials(brainId: string, serverId: string, input: import("./mcpAuth").McpCredentialUpdate): Promise<McpServerSummary>;
    onCapabilityEvent(listener: (event: import("./mcpCapabilities").McpCapabilityEvent) => void): () => void;
    interactions(brainId: string): Promise<import("./mcpInteractions").McpInteractionRecord[]>;
    respondInteraction(response: import("./mcpInteractions").McpInteractionResponse): Promise<import("./mcpInteractions").McpInteractionRecord>;
    onInteractionEvent(listener: (event: import("./mcpInteractions").McpInteractionEvent) => void): () => void;
    apps: import("./mcpApps").McpAppsApi;
  };
  data: {
    /** Stages detachable text for initial learning or an ordinary Learn task. */
    stageBuildText(text: string): Promise<BuildResourceSelection>;
    /** Choose a bundled supervised set by ID, or open the desktop file picker. */
    selectSftSets?(id?: string): Promise<BuildResourceSelection[]>;
    selectBuildResources(
      kind: BuildResourceSelection["kind"],
      selection?: import("./uploadSupport").ExperienceUploadKind
    ): Promise<BuildResourceSelection | null>;
    listBuildResources(): Promise<BuildResourceSelection[]>;
    discardBuildResource(selectionId: string): Promise<boolean>;
    startBuildResource(request: BuildResourceStartRequest): Promise<RuntimeJob>;
    preview(request: DatasetPreviewRequest): Promise<DatasetManifest | null>;
    cancelPreview(requestId: string): Promise<boolean>;
    onPreviewProgress(listener: (event: DatasetPreviewProgress) => void): () => void;
    start(request: DatasetStartRequest): Promise<RuntimeJob>;
    pause(jobId: string): Promise<RuntimeJob>;
    resume(request: DatasetStartRequest): Promise<RuntimeJob>;
    resumable(brainId: string): Promise<DatasetResumeCandidate | null>;
    coverage(brainId: string, manifestId: string): Promise<TrainingCoverage>;
    ingestFiles(request: IngestFilesRequest): Promise<IngestResult[]>;
    ingestFolder(request: IngestFilesRequest): Promise<IngestResult[]>;
    ingestDropped(request: IngestFilesRequest, files: unknown[]): Promise<IngestResult[]>;
    ingestWeb(request: IngestWebRequest): Promise<IngestResult>;
    crawlWeb(request: WebCrawlRequest): Promise<RuntimeJob>;
    cancel(jobId: string): Promise<RuntimeJob>;
    sources(
      brainId: string,
      cursor?: string,
      limit?: number
    ): Promise<TrainingSourceLedgerPage>;
  };
  modality: {
    capture: import("./imaginationCapture").ImaginationCaptureApi;
    capabilities(brainId: string): Promise<NeuralModalityCapabilities>;
    artifacts(
      brainId: string,
      cursor?: string,
      limit?: number
    ): Promise<GeneratedArtifactPage>;
    generate(request: ModalityGenerateRequest): Promise<RuntimeJob>;
    generateSpeech(request: NeuralSpeechGenerateRequest): Promise<RuntimeJob>;
    onGeneration(listener: (event: RuntimeJobEvent) => void): () => void;
    selectInput(
      request: Omit<ModalityGenerateRequest, "inputPath">
    ): Promise<RuntimeJob | null>;
    cancel(jobId: string): Promise<RuntimeJob>;
    startObservation(
      request: LiveObservationSessionStartRequest
    ): Promise<LiveObservationSession>;
    pushObservation(
      packet: LiveObservationPacket
    ): Promise<LiveObservationPacketResult>;
    stopObservation(sessionId: string): Promise<LiveObservationSession>;
    cancelObservation(sessionId: string): Promise<LiveObservationSession>;
    requestObservationControl(
      request: LiveObservationControlRequest
    ): Promise<LiveObservationControl>;
    resolveObservationControl(
      resolution: LiveObservationControlResolution
    ): Promise<LiveObservationControl>;
    onObservation(listener: (event: LiveObservationEvent) => void): () => void;
  };
  trace: {
    list(brainId: string, query?: TraceQuery): Promise<ThoughtTrace[]>;
  };
  tool: {
    descriptions(brainId: string): Promise<import("./toolDescriptions").ToolDescriptionPage>;
    listPermissions(brainId: string): Promise<ToolPermissionRecord[]>;
    setPermission(
      brainId: string,
      toolId: string,
      level: ToolPermissionLevel,
      requestId?: string,
      expectedRevision?: number
    ): Promise<ToolPermissionRecord[]>;
    execute(request: ToolInvocation): Promise<ToolExecutionResult>;
    declineApproval(brainId: string, approvalToken: string): Promise<boolean>;
    cancel(brainId: string, requestId?: string): Promise<number>;
    preferences(): Promise<ToolRuntimePreferences>;
    setPreferences(value: ToolRuntimePreferences): Promise<ToolRuntimePreferences>;
  };
  plugins: import("./plugins").PluginsApi;
  pluginRuntime: import("./pluginRuntime").PluginRuntimeApi;
  artifacts: import("./htmlArtifacts").HtmlArtifactsApi;
  agent: {
    fork(brainId: string, name?: string): Promise<BrainDocument>;
    previewMerge(sourceBrainId: string, targetBrainId: string): Promise<AgentMergePreview>;
    merge(
      sourceBrainId: string,
      targetBrainId: string,
      reviewToken: string
    ): Promise<BrainDocument>;
  };
  agentForks?: import("./agentFork").AgentForkApi;
  externalAgents?: import("./externalAgents").ExternalAgentApi;
  cliModels?: import("./cliModels").CliModelApi;
  evolution: {
    start(request: EvolutionStartRequest): Promise<EvolutionRun>;
    stop(brainId: string, runId: string): Promise<EvolutionRun>;
    listCandidates(brainId: string, runId?: string): Promise<EvolutionCandidate[]>;
    approve(request: EvolutionApprovalRequest): Promise<EvolutionCandidate>;
    rollback(request: EvolutionRollbackRequest): Promise<EvolutionCandidate>;
  };
  catalog: {
    list(): Promise<CatalogEntry[]>;
    importUrl(request: BrainUrlImportRequest): Promise<BrainDocument>;
    loadRecipeEntry(id: string): Promise<BuildRecipe>;
    loadRecipeUrl(request: ImportUrlRequest): Promise<BuildRecipe>;
    loadRecipeFile(): Promise<BuildRecipe | null>;
    hardwareProfile(): Promise<HardwareProfile>;
    deviceTopology(request?: { measure?: boolean; storageDirectories?: string[] }): Promise<DeviceResourceTopology>;
    selectSpillPools(brainId?: string): Promise<{ selectionId: string; directories: string[] } | null>;
    /** Explicit Studio choice of paths on the execution host, not paths uploaded from a client. */
    configureSpillPools?(request: { brainId?: string; directories: string[] }): Promise<{ selectionId: string; directories: string[] }>;
    resourcePlan(request: WorkingMemoryPlanRequest): Promise<WorkingMemoryResourcePlan>;
  };
}

export const DEFAULT_CONFIG: BrainConfig = {
  name: "New mind",
  preset: "whole-brain",
  runtime: "adaptive-core",
  description: "A persistent adaptive OmniCortex identity with a unified neural substrate.",

  onlineLearning: true,
  extendedWorkingMemory: false,
  recursiveImprovement: true,
  idleCognition: true,
  bestWorkEnabled: false,
  bestWorkExplorationBranches: 16,
  agentForkEnabled: false,
  agentMaxConcurrent: 1,
  agentBranchOverrideEnabled: false,

  workingMemorySlots: 256,
  contextWindowTokens: 1024,
  workingMemoryMode: "auto",
  memoryOffloadBytes: 0,
  memoryResidentItems: 256,
  memoryOffloadSlowdownPercent: 0,
  systemRamMode: "auto",
  systemRamSharePercent: 0,
  storagePoolMode: "auto",
  storagePoolBytes: 0,
  storageBytesPerSecond: 0,
  learningRate: 0.14,
  traceDetail: "standard",

  retainSourceText: false,
  memoryRecipe: "adaptive-retention"
};

const PRESET_DESCRIPTIONS: Record<ArchitecturePreset, string> = {
  "whole-brain": DEFAULT_CONFIG.description,
  ternary:
    "A unified OmniCortex identity imported from the historical Ternary Cortex recipe.",
  neuromorphic:
    "A unified OmniCortex identity imported from the historical Neuromorphic Lab recipe.",
  liquid:
    "A unified OmniCortex identity imported from the historical Liquid Cortex recipe.",
  symbolic:
    "A unified OmniCortex identity imported from the historical VSA Idea Brain recipe.",
  custom:
    "A unified OmniCortex identity imported from a declarative architecture recipe."
};

export function createPresetConfig(
  preset: ArchitecturePreset,
  name = DEFAULT_CONFIG.name
): BrainConfig {
  return {
    ...DEFAULT_CONFIG,
    description: PRESET_DESCRIPTIONS[preset],
    name,
    preset
  };
}
