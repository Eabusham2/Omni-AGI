import { createHash, randomUUID } from "node:crypto";
import { execFile as execFileCallback } from "node:child_process";
import { lstat, open, readFile, realpath, rm, stat, statfs, writeFile } from "node:fs/promises";
import { freemem, platform, totalmem } from "node:os";
import { isAbsolute, join, relative, resolve, sep } from "node:path";
import { performance } from "node:perf_hooks";
import { promisify } from "node:util";
import type {
  BrainConfig,
  ArchitectureChoice,
  StandardHardwareTier as HardwareTier,
  HardwareTier as PublicHardwareTier,
  WorkingMemoryPlanRequest,
  WorkingMemoryResourcePlan
} from "../shared/types";
import { requireUltraWorkstationReady } from "../shared/ultraReadiness";
import { standardArchitecturePublicReady } from "../shared/standardReadiness";
import { basicArchitecturePublicReady } from "../shared/basicReadiness";
import { hasMiniWorkingMemoryPolicy, isArchitectureChoice, isMiniNativeFormatVersion, isMiniWorkingMemoryMode,
  MINI_RUNTIME_UNAVAILABLE, requireNoMiniRuntimeEvidence } from "../shared/brainArchitecture";
import { makeMiniNativeArchitecture, MINI_FRESH_HARDWARE_TIER, miniRuntimeProfileForBpw,
  validateMiniNativeArchitectureDescriptor } from "./miniNativeArchitecture";
import { isMiniBpwPreset, miniBpwForArchitecture } from "../shared/miniBpw";
import type { MiniConnectedRccMeasurement, SavedMiniConnectedRuntimePlan } from "./miniConnectedRuntimePlan";
import { hasInvalidMiniProjectionPreferences, matchesMiniCudaCatalogHost, planMiniCudaChatDevice, planTorchCudaOperations } from "./miniConnectedCudaChat";
import { planNativeIntelMiniMetalChatDevice } from "./miniConnectedMetalChat";
import { planMiniOptionalProjection } from "./miniOptionalProjection";
import { isMiniVulkanProjectionDevice, planMiniVulkanProjection } from "./miniVulkanProjection";
import { miniRegionalProjectionMatchesDevice, prepareMiniRegionalProjectionPreferences, reviewMiniRegionalCudaProjectionCohort } from "./miniRegionalProjection";
import { readSavedMiniRuntimeShape, type SavedMiniRuntimeShape } from "./savedRuntimeShape";
import {
  defaultGroundUpWorkingMemoryItems,
  capacityDerivedNativeArchitectureProfile,
  ramFirstNativeArchitectureProfile,
  standardRamFirstNativeArchitectureProfile,
  basicRamFirstNativeArchitectureProfile,
  balancedMeasuredNativeArchitectureProfile,
  groundUpArchitectureProfile,
  type GroundUpArchitectureProfile, type NewStandardArchitectureProfile, type NewBasicArchitectureProfile
} from "./omniArchitectureProfile";
import { BASIC_FRESH_HARDWARE_TIER, basicMaterialBirthInput, canonicalBasicData, makeBasicNativeArchitecture,
  validateBasicNativeArchitectureDescriptor } from "./basicNativeArchitecture";
import { validateBasicConnectedArchitectureDescriptor } from "./basicConnectedArchitecture";
import { basicSizingInventory } from "./basicSizingInventory";
import type { BasicConnectedSavedResourceProfile } from "./basicConnectedSavedInventory";
import { readBasicPersistedResourceCensus, requireIssuedBasicPersistedCensus, assertBasicPersistedCensusCurrent,
  basicSavedResourceProfile, BasicCensusSourceChangedError, type BasicPersistedResourceCensus } from "./basicPersistedResourceCensus";
import { validateStandardNativeArchitectureDescriptor } from "./standardNativeArchitecture";
import { standardRegionalActivityEnvelope } from "./standardRegionalInventory";
import { nativeCoreInventory, packedOwnerMetadataReserve, packedLearningScratchBytes } from "./nativeCoreInventory";
import { ultraArchitectureProfile, ultraContextGeometry, type UltraArchitectureProfile } from "./ultraArchitectureProfile";
import { initialLearningMaterialsSummary } from "./initialLearningMaterialInventory";
import type { InitialLearningMaterialsSummary } from "./initialLearningDevelopment";
import { validateUltraNativeArchitectureDescriptor, type UltraNativeArchitectureDescriptor } from "./ultraNativeArchitecture";
import { ultraConnectedArchitectureProfile, ultraSavedArchitectureProfile, requireIssuedUltraConnectedProfile,
  type UltraConnectedArchitectureProfile, type UltraConnectedSizingParent } from "./ultraConnectedArchitectureProfile";
import { makeUltraConnectedNativeArchitecture, ultraConnectedArchitectureParents, validateUltraConnectedNativeArchitectureDescriptor,
  type UltraConnectedNativeArchitectureDescriptor } from "./ultraConnectedArchitecture";
import { readUltraPersistedForestCensus, requireIssuedUltraPersistedCensus, ultraPersistedCensusSource,
  assertUltraForestCensusCurrent, UltraCensusSourceChangedError, type UltraPersistedResourceCensus } from "./ultraPersistedResourceCensus";
import type { NativeArchitectureShape } from "./nativeCoreInventory";
import { readWholeBrainCatalogMetadata, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import { nativeCheckpointMemory, type SavedTensorShape } from "./nativeCheckpointMemory";
import { connectedResourceProfile, type NativeContextGeometry } from "./connectedResourceProfile";
import { authorizedSpillCapacity, minimumPrimarySpillBytes } from "./authorizedSpillCapacity";
import { spillSelectionSignature } from "./spillSelectionSignature";
import { planDeviceResources, validateDeviceResourceSettings } from "./deviceResourcePlan";
import { demandAllocationIncrease } from "./demandAllocation";
import { applyNewBrainBuildHeadroom } from "./newBrainBuildHeadroom";
import { connectedMiniRuntimeRamAdmission, runtimeRamAdmission } from "./runtimeRamAdmission";
import { miniDescriptorPagingCensus, miniTrainingGraphBytes, miniTrainingSpillPlan,
  type MiniTrainingSpillPlan } from "./miniTrainingSpillPlan";
import { retainedContextPools, checkpointPackedOwnerMinimum, checkpointNonpackedControls, contextCapacity, contextSnapshotBytes, contextColdSpillBytes,
  type RetainedContextPool, type RetainedContextMinimum } from "./retainedContextCapacity";
import type { AuthorizedSpillStorageSnapshot, DeviceResourceSettings, DeviceResourceTopology } from "../shared/deviceResources";
import { isAcceleratorKind, retainedDeviceStorageSupported, nativeDeviceComputeSupported, deviceProjectionSupported, deviceTensorTransportSupported } from "../shared/deviceResources";
import { requireRepositoryAgentDataPreparation, type RepositoryAgentDataPreparation,
  type RepositoryAgentDataStorageDemand, type RuntimeDeviceDeclaration } from "./sharedResourceRegistry";
import {
  validateNativeProjectionComputeProfile,
  type NativeComputeMeasurementCollector,
  type NativeComputeMeasurementRequest,
  type NativeProjectionComputeProfile
} from "./nativeComputeMeasurement";
import {
  adaptiveDiskReserve,
  calculateDiskSpaceReport
} from "./diskSpace";

export { MANDATORY_FREE_DISK_BYTES } from "./diskSpace";

export const GIB = 1024 ** 3;
export const MIB = 1024 ** 2;
export const MODEL_CHECKPOINT_HEADROOM_RATIO = 0.2;
export const MODEL_WORKING_SET_RATIO = 1.2;

// One recurrent/paged memory item is not a dense-attention token. The RAM
// estimate includes an active vector, routing/index metadata, and nearby hot
// synapses. Its colder disk form is packed/compressed independently.
export const RAM_BYTES_PER_MEMORY_ITEM = 4 * 1024;
export const DISK_BYTES_PER_MEMORY_ITEM = 768;

const BENCHMARK_SCHEMA = "omni-storage-benchmark-2";
const BENCHMARK_BYTES = 16 * 1024 * 1024;
const BENCHMARK_RUNS = 3;
const BENCHMARK_MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000;
const execFile = promisify(execFileCallback);
// Constructor/sizing DATA is not runtime authority. Source-owned availability
// is product policy, independent of verification or saved descriptor flags.
const BASIC_ARCHITECTURE_BLOCKER = "Basic is disabled by this app's availability policy.";

export interface ResourceSnapshot {
  totalMemoryBytes: number;
  availableMemoryBytes: number;
  diskTotalBytes: number;
  diskFreeBytes: number;
  diskBlockSizeBytes?: number;
}

export interface StorageBenchmark {
  measuredAt: string;
  sampleBytes: number;
  memoryBytesPerSecond: number;
  storageBytesPerSecond: number;
  cacheHit: boolean;
  volumeId?: string;
  storageMetric?: "durable-sequential-write-fsync-median";
}

export interface ResourcePlannerDependencies {
  readResources?: () => Promise<ResourceSnapshot>;
  benchmark?: () => Promise<StorageBenchmark>;
  now?: () => Date;
  /** Explicit main hardware-profiling dependency; never a renderer override. */
  measurementCollector?: NativeComputeMeasurementCollector;
  deviceTopology?: (settings: DeviceResourceSettings) => Promise<DeviceResourceTopology>;
  /** Capacity discovery only; optional Chat acceleration never requests transfer benchmarks. */
  connectedMiniProjectionTopology?: () => Promise<DeviceResourceTopology>;
  spillCapacity?: (settings: DeviceResourceSettings, topology: DeviceResourceTopology,
    context: { brainId?: string; selectionId?: string }) => Promise<AuthorizedSpillStorageSnapshot>;
}

/** Private preparation-bound storage review, never a model-fit or executable
 * import grant. Serializing these data fields cannot reproduce its issuer. */
export interface ReviewedStorageEnvelope {
  readonly format: "omni-reviewed-destination-storage-envelope"; readonly version: 1;
  readonly storagePoolMode: "auto" | "manual"; readonly sharedStoragePoolBytes: number;
  readonly maximumStoragePoolBytes: number; readonly requiredStoragePoolBytes: number;
  readonly mandatoryFreeDiskBytes: number; readonly diskFreeBytes: number; readonly diskTotalBytes: number;
  readonly allowed: boolean; readonly blockers: readonly string[]; readonly modelFitEvaluated: false;
}
const reviewedStorageEnvelopes = new WeakMap<object, { preparation: RepositoryAgentDataPreparation;
  demand: Readonly<RepositoryAgentDataStorageDemand> }>();
export function requireReviewedStorageEnvelope(value: unknown, preparation: RepositoryAgentDataPreparation):
  asserts value is ReviewedStorageEnvelope {
  requireRepositoryAgentDataPreparation(preparation);
  if (!value || typeof value !== "object" || reviewedStorageEnvelopes.get(value)?.preparation !== preparation ||
      reviewedStorageEnvelopes.get(value)?.demand !== preparation.storageDemand())
    throw new Error("Destination storage review needs its exact private preparation/planner receipt.");
}

export function parseLinuxMemoryInfo(text: string): {
  totalMemoryBytes: number;
  availableMemoryBytes: number;
} | undefined {
  const values = new Map<string, number>();
  for (const line of text.split(/\r?\n/)) {
    const match = /^([^:]+):\s*(\d+)\s*kB\s*$/i.exec(line.trim());
    if (!match) continue;
    values.set(match[1]!, Number(match[2]!) * 1024);
  }
  const total = values.get("MemTotal");
  const available = values.get("MemAvailable") ?? [
    "MemFree",
    "Buffers",
    "Cached",
    "SReclaimable"
  ].reduce((sum, key) => sum + (values.get(key) ?? 0), 0);
  return total && available
    ? { totalMemoryBytes: total, availableMemoryBytes: available }
    : undefined;
}

/** Apply a Linux cgroup/app memory ceiling to the host memory reading. */
export function applyMemoryLimit(
  host: { totalMemoryBytes: number; availableMemoryBytes: number },
  limitBytes: number | undefined,
  currentBytes: number | undefined
): { totalMemoryBytes: number; availableMemoryBytes: number } {
  if (
    !Number.isFinite(limitBytes) ||
    !Number.isFinite(currentBytes) ||
    (limitBytes as number) <= 0 ||
    (currentBytes as number) < 0 ||
    (limitBytes as number) >= host.totalMemoryBytes
  ) {
    return host;
  }
  const effectiveTotal = Math.floor(limitBytes as number);
  const effectiveAvailable = Math.max(
    0,
    Math.min(
      host.availableMemoryBytes,
      effectiveTotal - Math.floor(currentBytes as number)
    )
  );
  return {
    totalMemoryBytes: effectiveTotal,
    availableMemoryBytes: effectiveAvailable
  };
}

/** OS/app headroom scales down on constrained and mobile-class memory limits. */
export function adaptiveRamReserve(totalMemoryBytes: number): number {
  const total = Math.max(0, safeWhole(totalMemoryBytes));
  if (total <= 0) return 384 * MIB;
  if (total <= 4 * GIB) {
    return Math.min(384 * MIB, Math.max(128 * MIB, Math.ceil(total * 0.09375)));
  }
  if (total <= 8 * GIB) return 512 * MIB;
  if (total <= 16 * GIB) return GIB;
  return Math.min(2 * GIB, Math.max(GIB, Math.ceil(total * 0.0625)));
}

export function parseMacMemory(
  vmStat: string,
  totalMemoryBytes: number
): { totalMemoryBytes: number; availableMemoryBytes: number } | undefined {
  const pageMatch = /page size of\s+(\d+)\s+bytes/i.exec(vmStat);
  if (!pageMatch || !Number.isFinite(totalMemoryBytes) || totalMemoryBytes <= 0) {
    return undefined;
  }
  const pages = new Map<string, number>();
  for (const line of vmStat.split(/\r?\n/).slice(1)) {
    const match = /^([^:]+):\s*(\d+)\.?\s*$/.exec(line.trim());
    if (match) pages.set(match[1]!, Number(match[2]!));
  }
  const reclaimablePages = [
    "Pages free",
    "Pages inactive",
    "Pages purgeable"
  ].reduce((sum, key) => sum + (pages.get(key) ?? 0), 0);
  if (reclaimablePages <= 0) return undefined;
  return {
    totalMemoryBytes,
    availableMemoryBytes: reclaimablePages * Number(pageMatch[1])
  };
}

/**
 * macOS's `vm_stat` buckets are intentionally conservative and can
 * substantially understate memory that the kernel can reclaim without
 * swapping. `memory_pressure -Q` reports that reclaimable system-wide pool.
 * Keep the two probes independent and use the larger *measured* value; neither
 * is allowed to exceed physical memory.
 */
export function parseMacMemoryPressure(
  text: string,
  totalMemoryBytes: number
): number | undefined {
  const match = /System-wide memory free percentage:\s*(\d+(?:\.\d+)?)%/i.exec(
    text
  );
  if (!match || !Number.isFinite(totalMemoryBytes) || totalMemoryBytes <= 0) {
    return undefined;
  }
  const percent = Number(match[1]);
  if (!Number.isFinite(percent) || percent < 0 || percent > 100) {
    return undefined;
  }
  return Math.min(
    Math.floor(totalMemoryBytes),
    Math.max(0, Math.floor((totalMemoryBytes * percent) / 100))
  );
}

export async function measuredSystemMemory(): Promise<{
  totalMemoryBytes: number;
  availableMemoryBytes: number;
}> {
  try {
    if (platform() === "darwin") {
      const [{ stdout: totalText }, { stdout: vmStat }, pressure] = await Promise.all([
        execFile("sysctl", ["-n", "hw.memsize"], { timeout: 2_000 }),
        execFile("vm_stat", [], { timeout: 2_000 }),
        execFile("memory_pressure", ["-Q"], { timeout: 2_000 }).catch(() => ({
          stdout: ""
        }))
      ]);
      const total = Number(totalText.trim());
      const parsed = parseMacMemory(vmStat, total);
      const pressureAvailable = parseMacMemoryPressure(pressure.stdout, total);
      if (parsed) {
        return {
          ...parsed,
          availableMemoryBytes: Math.max(
            parsed.availableMemoryBytes,
            pressureAvailable ?? 0
          )
        };
      }
    } else if (platform() === "linux") {
      const parsed = parseLinuxMemoryInfo(await readFile("/proc/meminfo", "utf8"));
      if (parsed) {
        // cgroup v2 first, then v1. Containers may report host RAM through
        // /proc/meminfo even though the process is allowed much less.
        for (const [limitPath, currentPath] of [
          ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"],
          [
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes"
          ]
        ] as const) {
          try {
            const [limitText, currentText] = await Promise.all([
              readFile(limitPath, "utf8"),
              readFile(currentPath, "utf8")
            ]);
            const limit = limitText.trim() === "max" ? undefined : Number(limitText.trim());
            const current = Number(currentText.trim());
            const constrained = applyMemoryLimit(parsed, limit, current);
            if (constrained.totalMemoryBytes < parsed.totalMemoryBytes) return constrained;
          } catch {
            // This cgroup layout is not active; try the other known layout.
          }
        }
        return parsed;
      }
    } else if (platform() === "win32") {
      // libuv implements Node's totalmem/freemem on Windows with
      // GlobalMemoryStatusEx, which is the native physical-memory source.
      return {
        totalMemoryBytes: totalmem(),
        availableMemoryBytes: freemem()
      };
    }
  } catch {
    // Fall through to the portable Node probe.
  }
  return {
    totalMemoryBytes: totalmem(),
    availableMemoryBytes: freemem()
  };
}

/** Physical transfer room from the OS availability probe, after its existing
 * system reserve. On Darwin/Linux, raw free pages exclude reclaimable cache;
 * min(verified availability, freemem()) would discard that measured capacity.
 * This number is not an owner/global RAM grant or pending-allocation credit. */
export function systemTransferHeadroomBytes(memory: {
  totalMemoryBytes: number; availableMemoryBytes: number;
}): number {
  const total = memory.totalMemoryBytes, available = memory.availableMemoryBytes;
  if (!Number.isSafeInteger(total) || total <= 0 || !Number.isSafeInteger(available) || available < 0 || available > total)
    throw new Error("Output receive awaits a verified physical memory capacity reading.");
  return Math.max(0, available - adaptiveRamReserve(total));
}

/** Adjustable allocation policy, not an architecture or intelligence score.
 * Smaller physical RAM pools need a larger relative share; larger machines
 * retain more headroom. Current free RAM never changes the saved ceiling.
 * Keep ResourcePolicy._adaptive_system_ram_share numerically identical.
 */
export function automaticSystemRamSharePercent(totalMemoryBytes: number, storageBytesPerSecond: number): number {
  const physicalRamBytes = safeWhole(totalMemoryBytes);
  const capacityProgress = Math.max(0, Math.min(1,
    Math.log2(Math.max(8 * GIB, physicalRamBytes) / (8 * GIB)) / 3));
  const storageRate = roundedStorageBytesPerSecond(storageBytesPerSecond);
  const slowDriveRelief = (storageRate > 0 && storageRate < 100 * MIB ? 5
    : storageRate > 0 && storageRate < 500 * MIB ? 2.5 : 0) * (1 - capacityProgress);
  return Math.round(Math.max(30, Math.min(75, 75 - 45 * capacityProgress + slowDriveRelief)));
}

// All new architecture choices share the same minimum. Auto and Extended
// remain derived from the measured model/device envelope, without a product
// maximum. Authenticated smaller saved windows use enforceContextFloor:false.
export const CONTEXT_FLOOR_TOKENS_BY_TIER: Record<HardwareTier, number> = {
  micro: 2_048,
  personal: 2_048,
  gpu: 2_048,
  workstation: 2_048
};

// Native rotary positions and streamed attention have no product window cap.
// JSON/token indexes remain exact safe integers; physical admission is lower.
export const DEFAULT_MODEL_CONTEXT_LIMIT_TOKENS = Number.MAX_SAFE_INTEGER;
const CONTEXT_TOKEN_QUANTUM = 256;

const CONTEXT_MODEL_SHAPE_BY_TIER: Record<
  HardwareTier,
  { hiddenSize: number; layers: number }
> = {
  // Conservative fallback for standalone planning without a verified native
  // architecture or checkpoint shape. Product Builds pass their exact profile.
  micro: { hiddenSize: 2_048, layers: 24 },
  personal: { hiddenSize: 2_048, layers: 24 },
  gpu: { hiddenSize: 2_048, layers: 32 },
  workstation: { hiddenSize: 2_048, layers: 32 }
};

// Electron, the supervised worker, tokenizer state, and routing metadata are
// resident alongside the native core. Auto accounts for that baseline instead
// of pretending raw tensor bytes are the entire process working set.
export const BASE_RUNTIME_MEMORY_BYTES = 256 * MIB;

const TRAINING_WINDOW_BY_TIER: Record<HardwareTier, number> = {
  micro: 256,
  personal: 1024,
  gpu: 2048,
  workstation: 4096
};

function positiveIntegerText(value: unknown): string | undefined {
  if (typeof value !== "string" && typeof value !== "number") return undefined;
  const text = String(value).trim();
  if (!/^\d+$/.test(text)) return undefined;
  const normalized = text.replace(/^0+(?=\d)/, "");
  return normalized === "0" ? undefined : normalized;
}

function compareIntegerText(left: string, right: string): number {
  const a = left.replace(/^0+(?=\d)/, "");
  const b = right.replace(/^0+(?=\d)/, "");
  if (a.length !== b.length) return a.length < b.length ? -1 : 1;
  return a === b ? 0 : a < b ? -1 : 1;
}

function boundedPercent(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(95, Math.round(value)));
}

function safeWhole(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(Number.MAX_SAFE_INTEGER, Math.floor(value)));
}

/** The existing Auto/manual reservation law, shared without changing model,
 * context or runtime planning. This arithmetic alone issues no allocation. */
function selectSharedStoragePool(input: {
  storagePoolMode: "auto" | "manual"; requestedStoragePoolText?: string;
  requiredStoragePoolBytes: number; minimumStoragePoolBytes: number; maximumStoragePoolBytes: number;
  admissionScope: "capacity" | "existing-runtime";
}) {
  const { storagePoolMode, requestedStoragePoolText, requiredStoragePoolBytes,
    minimumStoragePoolBytes, maximumStoragePoolBytes, admissionScope } = input;
  const manualStoragePoolValid = storagePoolMode !== "manual" || requestedStoragePoolText !== undefined;
  const requestedStoragePoolFits = requestedStoragePoolText !== undefined &&
    compareIntegerText(requestedStoragePoolText, String(maximumStoragePoolBytes)) <= 0;
  const staleAutoReservationRightSized = admissionScope === "capacity" && storagePoolMode === "auto" &&
    minimumStoragePoolBytes > maximumStoragePoolBytes && requiredStoragePoolBytes <= maximumStoragePoolBytes;
  const retainedAutoMinimumStoragePoolBytes = storagePoolMode === "auto" &&
    (admissionScope === "existing-runtime" || minimumStoragePoolBytes <= maximumStoragePoolBytes) ? minimumStoragePoolBytes : 0;
  const sharedStoragePoolBytes = storagePoolMode === "manual"
    ? requestedStoragePoolFits || admissionScope === "existing-runtime" && requestedStoragePoolText !== undefined
      ? Number(requestedStoragePoolText) : 0
    : Math.max(requiredStoragePoolBytes, retainedAutoMinimumStoragePoolBytes);
  return { manualStoragePoolValid, requestedStoragePoolFits, staleAutoReservationRightSized, sharedStoragePoolBytes };
}

/** Persist measured byte rates without leaking fractional timing noise. */
export function roundedStorageBytesPerSecond(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return 0;
  return Math.max(
    1,
    Math.min(Number.MAX_SAFE_INTEGER, Math.round(value))
  );
}

function tierForConfig(config?: BrainConfig, fallback: HardwareTier = "personal"): HardwareTier {
  const mode = config?.workingMemoryMode;
  void mode;
  return fallback;
}

function prospectiveGroundUpWorkingMemoryItems(
  request: WorkingMemoryPlanRequest,
  hardwareTier: HardwareTier,
  config?: BrainConfig
): number {
  const requested = positiveIntegerText(request.requestedItems);
  if (request.mode === "manual" && requested !== undefined) {
    const numeric = Number(requested);
    if (Number.isSafeInteger(numeric) && numeric > 0) return numeric;
  }
  if (
    request.mode === "manual" &&
    Number.isSafeInteger(config?.workingMemorySlots) &&
    (config?.workingMemorySlots ?? 0) > 0
  ) {
    return config!.workingMemorySlots;
  }
  return defaultGroundUpWorkingMemoryItems(hardwareTier, request.mode);
}

export interface PlanWorkingMemoryInput {
  /** Main-only workload admission; never a renderer-requested model resize. */
  autoIncreaseSystemRam?: boolean;
  /** Internal re-evaluation of the same exact model/context at a safe ceiling. */
  effectiveSystemRamBudgetBytes?: number;
  /** Main-derived resident source/history custody beyond ordinary KV/index. */
  sourceActivityEnvelope?: { fixedBytes: number; perTokenBytes: number };
  /** Main-derived current tensor-storage pools; never renderer capacity authority. */
  retainedContextPools?: RetainedContextPool[];
  spillStorage?: AuthorizedSpillStorageSnapshot;
  allowStorageSpill?: boolean;
  /** Main-measured solo Mini primary volume, only for the KV/snapshot census. */
  miniPrimaryKvSpill?: boolean;
  /** Exact Main-owned owner census, only with the user's existing storage permission. */
  miniTrainingSpill?: MiniTrainingSpillPlan;
  request: WorkingMemoryPlanRequest;
  resources: ResourceSnapshot;
  benchmark: StorageBenchmark;
  hardwareTier: HardwareTier;
  modelBytes: number;
  /** Host-only module/registry/cache allowance; it is not checkpoint payload. */
  runtimeMetadataReserveBytes?: number;
  /** Exact project-owned architecture accounting for a new native build. */
  architectureProfile?: GroundUpArchitectureProfile | NewStandardArchitectureProfile | NewBasicArchitectureProfile | BasicConnectedSavedResourceProfile;
  /** Mini-only fresh preview: extra CPU training memory beyond encoded weights and controls. */
  miniTrainingMasterBytes?: number;
  /** Actual Mini journal extents; unlike the preview, these are not new construction writes. */
  savedMini?: Pick<SavedMiniRuntimeShape, "selectedRoleBytes" | "trainingMasterBytes"> & { contextTokens: number; contextFloorTokens: number };
  acceleratorAvailable?: boolean;
  modelContextLimitTokens?: number;
  modelHiddenSize?: number;
  modelLayers?: number;
  modelContextGeometry?: NativeContextGeometry;
  maximumNativeBufferBytes?: number;
  maximumPackedOwnerBytes?: number;
  nonpackedControlBytes?: number;
  modelUpdateScratchBytes?: number;
  /** Saved learned latent geometry, independent of runtime context mode. */
  modelWorkspaceSlots?: number;
  fixedWorkingMemoryItems?: number;
  /**
   * Existing device-wide Auto reservation. Auto may grow this ceiling but
   * must not silently shrink it when a later settings preflight does not have
   * the original dataset byte count available.
   */
  minimumStoragePoolBytes?: number;
  /** Existing checkpoint admission does not reserve future growth again. */
  admissionScope?: "capacity" | "existing-runtime";
  /** Existing checkpoints may retain a smaller recorded context. */
  enforceContextFloor?: boolean;
}

type UltraPolicyPlanInput = Omit<PlanWorkingMemoryInput, "architectureProfile" | "hardwareTier"> & {
  hardwareTier: "workstation";
  architectureProfile: UltraArchitectureProfile;
};
type UltraPolicyResourcePlan = Omit<WorkingMemoryResourcePlan, "architecture" | "nativeArchitecture"> & {
  architecture?: UltraArchitectureProfile;
  nativeArchitecture?: UltraNativeArchitectureDescriptor;
};
type UltraConnectedPolicyPlanInput = Omit<PlanWorkingMemoryInput, "architectureProfile" | "hardwareTier"> & {
  hardwareTier: "workstation";
  architectureProfile: UltraConnectedArchitectureProfile;
};
type UltraConnectedPolicyResourcePlan = Omit<WorkingMemoryResourcePlan, "architecture" | "nativeArchitecture"> & {
  architecture?: UltraConnectedArchitectureProfile;
};
type PolicyResourcePlan = Omit<WorkingMemoryResourcePlan, "architecture" | "nativeArchitecture"> & {
  architecture?: WorkingMemoryResourcePlan["architecture"] | UltraArchitectureProfile | UltraConnectedArchitectureProfile;
  nativeArchitecture?: WorkingMemoryResourcePlan["nativeArchitecture"] | UltraNativeArchitectureDescriptor;
};
type WorkingMemoryRccPlan = WorkingMemoryResourcePlan & {
  savedMini?: Omit<SavedMiniRuntimeShape, "descriptor"> & {
    payloadChecksumsVerified: true;
    neuralEngineVerified: false;
    contextResizable: boolean;
  };
};

function preserveReviewedMiniColdCapacity(plan: WorkingMemoryResourcePlan, ceiling: number,
  storage?: AuthorizedSpillStorageSnapshot): WorkingMemoryResourcePlan {
  const needed = plan.context.evidence.contextOffloadBudgetBytes ?? 0;
  const blocked = (reason: string): WorkingMemoryResourcePlan =>
    ({ ...plan, allowed: false, blockers: [...plan.blockers, reason] });
  if (needed > ceiling) return blocked("The original Mini Build needs more local cold-page storage than its reviewed ceiling.");
  if (needed === ceiling) return plan;
  const disk = plan.diskSpace, requiredStoragePoolBytes = plan.resources.requiredStoragePoolBytes + ceiling - needed;
  const primaryColdBytes = minimumPrimarySpillBytes(storage, { selectedPoolBytes: plan.resources.sharedStoragePoolBytes,
    primaryRequiredBytes: disk.modelBytes + disk.checkpointBytes + disk.futureGrowthBytes + disk.operationWriteBytes },
  ceiling + plan.offload.modelOffloadScratchBytes);
  const diskSpace = calculateDiskSpaceReport({
    measuredAt: disk.measuredAt, diskTotalBytes: disk.diskTotalBytes, diskFreeBytes: disk.diskFreeBytes,
    mandatoryReserveBytes: disk.mandatoryReserveBytes, components: { selectedDatasetBytes: disk.selectedDatasetBytes,
      modelBytes: disk.modelBytes, checkpointBytes: disk.checkpointBytes, maximumWorkingMemorySpillBytes: primaryColdBytes,
      futureGrowthBytes: disk.futureGrowthBytes, operationWriteBytes: disk.operationWriteBytes },
  });
  if (!Number.isSafeInteger(requiredStoragePoolBytes) || diskSpace.paused || requiredStoragePoolBytes > plan.resources.sharedStoragePoolBytes)
    return blocked("The original Mini Build cold-page ceiling and snapshot do not fit the selected primary pool.");
  return { ...plan, diskSpace, resources: { ...plan.resources, requiredStoragePoolBytes },
    context: { ...plan.context, evidence: { ...plan.context.evidence, contextOffloadBudgetBytes: ceiling } } };
}

export function planWorkingMemory(input: UltraPolicyPlanInput): UltraPolicyResourcePlan;
export function planWorkingMemory(input: UltraConnectedPolicyPlanInput): UltraConnectedPolicyResourcePlan;
export function planWorkingMemory(input: PlanWorkingMemoryInput): WorkingMemoryResourcePlan;
export function planWorkingMemory(input: PlanWorkingMemoryInput | UltraPolicyPlanInput | UltraConnectedPolicyPlanInput): PolicyResourcePlan {
  const evaluate = (selected: typeof input): PolicyResourcePlan => {
    const balanced = planWorkingMemoryCandidate(selected, "balanced");
    if (selected.request.mode !== "manual" || balanced.allowed) return balanced;
    // Keep the existing cold-core candidate; raising an opted-in allocation
    // must not replace paging, manufacture fit, or change learned geometry.
    const minimum = planWorkingMemoryCandidate(selected, "minimum-core");
    if (minimum.allowed) return minimum;
    return minimum.context.maximumTokens > balanced.context.maximumTokens ? minimum : balanced;
  };
  const baseline = evaluate(input);
  const profile = input.architectureProfile;
  const format = profile && "nativeArchitecture" in profile ? profile.nativeArchitecture?.formatVersion : undefined;
  if (!input.autoIncreaseSystemRam || baseline.allowed || input.effectiveSystemRamBudgetBytes !== undefined
      || format === 6 || format === 7) return baseline;
  const maximum = baseline.resources.safeRamPoolBytes, current = baseline.resources.systemRamBudgetBytes;
  if (maximum <= current) return baseline;
  // Probe only this already-selected profile/checkpoint. Re-entering a fresh
  // width/depth search here could turn more RCC into a different brain.
  const fixedInput = { ...input, autoIncreaseSystemRam: false,
    ...(baseline.selectedItems > 0 ? { fixedWorkingMemoryItems: baseline.selectedItems } : {}) };
  const at = (bytes: number) => evaluate({ ...fixedInput, effectiveSystemRamBudgetBytes: bytes });
  if (!at(maximum).allowed) return baseline;
  let lower = current, upper = maximum;
  for (let step = 0; step < 32 && upper - lower > MIB; step += 1) {
    const middle = lower + Math.floor((upper - lower) / 2);
    if (at(middle).allowed) upper = middle; else lower = middle;
  }
  const raised = demandAllocationIncrease({ currentCeilingBytes: current, capacityBytes: maximum,
    authorizedMaximumBytes: maximum, requiredBytes: upper, enabled: true, autoIncrease: true });
  const result = at(raised.ceilingBytes);
  if (!result.allowed) return baseline;
  return { ...result, resources: { ...result.resources, systemRamBaselineBudgetBytes: current,
    systemRamEffectivePercent: raised.effectivePercent ?? undefined, systemRamPlannedDemandBytes: upper }, warnings: [...result.warnings,
      "RAM auto-increase raised the effective allocation for this selected workload without changing the saved percentage or neural geometry. Actual runtime usage and the current Main grant still gate each operation."] };
}

function planWorkingMemoryCandidate(input: PlanWorkingMemoryInput | UltraPolicyPlanInput | UltraConnectedPolicyPlanInput,
  corePlacement: "balanced" | "minimum-core"): PolicyResourcePlan {
  const { request, resources, hardwareTier } = input;
  const architectureProfile = input.architectureProfile;
  const ultraProfile = architectureProfile?.hardwareTier === "ultra-workstation" ? architectureProfile : undefined;
  const legacyProfile = architectureProfile?.hardwareTier !== "ultra-workstation" ? architectureProfile : undefined;
  const basicBirth = legacyProfile?.nativeArchitecture?.formatVersion === 6 || legacyProfile?.nativeArchitecture?.formatVersion === 7
    ? legacyProfile.nativeArchitecture : undefined;
  const standardBirth = legacyProfile?.nativeArchitecture?.formatVersion === 5 ? legacyProfile.nativeArchitecture : undefined;
  const sourceActivity = input.sourceActivityEnvelope ?? (standardBirth ? standardRegionalActivityEnvelope(
    standardBirth.shape.dModel, standardBirth.regional.regions, standardBirth.regional.revisits) : undefined);
  if (sourceActivity && ![sourceActivity.fixedBytes, sourceActivity.perTokenBytes].every(value => Number.isSafeInteger(value) && value >= 0)) {
    throw new Error("Native source/history activity needs exact nonnegative RAM accounting.");
  }
  if (ultraProfile?.format === "omni-ultra-connected-resource-profile") requireIssuedUltraConnectedProfile(ultraProfile);
  const benchmark: StorageBenchmark = {
    ...input.benchmark,
    storageBytesPerSecond: roundedStorageBytesPerSecond(
      input.benchmark.storageBytesPerSecond
    )
  };
  const modelBytes = safeWhole(input.modelBytes);
  const savedMini = input.savedMini;
  const miniSpill = input.miniTrainingSpill;
  const runtimeMetadataReserveBytes = safeWhole(input.runtimeMetadataReserveBytes ?? 0);
  const admissionScope = input.admissionScope ?? "capacity";
  const allowStorageSpill = input.allowStorageSpill !== false;
  const selectedDrives = input.spillStorage;
  const retainedMiniKv = input.miniPrimaryKvSpill === true;
  const primaryMiniKv = retainedMiniKv && !selectedDrives;
  const pricedSavedMini = savedMini && admissionScope === "existing-runtime" && input.fixedWorkingMemoryItems !== undefined;
  const pricedMiniBirth = admissionScope === "capacity" && !savedMini && !architectureProfile &&
    Number.isSafeInteger(input.miniTrainingMasterBytes) && input.miniTrainingMasterBytes! > 0;
  if (retainedMiniKv && (!(pricedSavedMini || pricedMiniBirth) || allowStorageSpill || input.acceleratorAvailable !== false ||
      input.retainedContextPools?.length)) {
    throw new Error("Mini KV pricing requires the exact CPU geometry without model, device or learned-item spill.");
  }
  const allowContextSpill = allowStorageSpill || retainedMiniKv;
  const diskReserveBytes = adaptiveDiskReserve({
    platform: platform(),
    diskTotalBytes: resources.diskTotalBytes,
    diskFreeBytes: resources.diskFreeBytes
  });
  // Resumable Mini checkpoints retain exact FP32 factor masters. Those
  // bytes are required on disk even though packed inference never needs them.
  const checkpointModelBytes = savedMini?.selectedRoleBytes ?? safeWhole(modelBytes + (input.miniTrainingMasterBytes ?? 0));
  const checkpointHeadroomBytes = Math.ceil(checkpointModelBytes * MODEL_CHECKPOINT_HEADROOM_RATIO);
  const newModel = architectureProfile !== undefined || input.miniTrainingMasterBytes !== undefined;
  const initialModelWriteBytes = newModel ? checkpointModelBytes : 0;
  const immutableOriginWriteBytes = newModel ? checkpointModelBytes : 0;
  // No fresh model/origin write for a saved Mini. Budget a successor to the
  // actual selected roles, since the old immutable generation stays readable.
  const runtimeCheckpointWriteBytes = safeWhole(checkpointHeadroomBytes + (savedMini?.selectedRoleBytes ?? 0));
  const checkpointWriteBytes = safeWhole(
    immutableOriginWriteBytes + runtimeCheckpointWriteBytes
  );
  const fixedBuildWriteBytes = safeWhole(
    initialModelWriteBytes + checkpointWriteBytes
  );
  // A native checkpoint includes non-weight metaplastic/router metadata.
  // Runtime residency is based on encoded learned weights plus a
  // conservative metadata reserve, never a full-precision learned mirror.
  const modelWorkingSetBytes = Math.ceil(
    (architectureProfile?.residentInferenceStateBytes ?? (modelBytes + runtimeMetadataReserveBytes)) *
      MODEL_WORKING_SET_RATIO
  );
  const ramReserveBytes = adaptiveRamReserve(resources.totalMemoryBytes);
  // Capacity is a persisted commitment derived from physical RAM, not a
  // snapshot of whatever happens to be free while Build is open. Current
  // pressure is reported separately below so another application can make the
  // cortex wait/retry, but can never silently shrink its configured brain.
  const safeRamPoolBytes = Math.max(
    0,
    safeWhole(resources.totalMemoryBytes) - ramReserveBytes
  );
  const availableSafeRamBytes = Math.max(
    0,
    Math.min(safeWhole(resources.availableMemoryBytes), safeWhole(resources.totalMemoryBytes)) -
      ramReserveBytes
  );
  const requestedSystemShare = request.systemRamSharePercent;
  const storageClass = benchmark.storageBytesPerSecond < 100 * 1024 * 1024
    ? "slow-storage" as const
    : benchmark.storageBytesPerSecond < 500 * 1024 * 1024
      ? "moderate-storage" as const
      : "fast-storage" as const;
  const contextShape = CONTEXT_MODEL_SHAPE_BY_TIER[hardwareTier];
  const modelHiddenSize = Math.max(
    1,
    safeWhole(input.modelHiddenSize ?? contextShape.hiddenSize)
  );
  const modelLayers = input.modelContextGeometry?.attentionLayers ?? Math.max(
    1,
    safeWhole(input.modelLayers ?? contextShape.layers)
  );
  // Ultra retains an additional cortical readout stream. Reserve one extra
  // pair of metadata/page envelopes without inventing an attention layer.
  const contextAccountingLayers = modelLayers + (ultraProfile ? 1 : 0);
  // Packed learned weights are ternary; attention activations are float32.
  // Two K/V arrays per layer are paged independently from transient tiles.
  const estimatedKvActivationBytesPerToken = input.modelContextGeometry?.kvBytesPerToken ?? modelLayers * modelHiddenSize * 8;
  const residentTokenBytesPerToken = 96;
  // Conservative Python descriptor/path/checksum allowance, not tensor bytes.
  // The worker coalesces incremental tails into bounded 256-token pages.
  let pageTokens = 256;
  let contextMetadataBytesPerToken = Math.ceil(2048 * 2 * contextAccountingLayers / pageTokens);
  let residentIndexBytesPerToken = residentTokenBytesPerToken + contextMetadataBytesPerToken + (sourceActivity?.perTokenBytes ?? 0);
  const workspaceSlots = input.modelWorkspaceSlots ?? architectureProfile?.workspaceLatents ?? 8;
  let workspaceResidentBytes = input.modelContextGeometry
    ? input.modelContextGeometry.workspaceStateBytes + input.modelContextGeometry.connectedActivityBytes
    : Math.ceil(4 * workspaceSlots * (2 * modelHiddenSize + 1));
  workspaceResidentBytes += sourceActivity?.fixedBytes ?? 0;
  const modelContextLimitTokens = Math.max(
    8,
    safeWhole(
      input.modelContextLimitTokens ?? DEFAULT_MODEL_CONTEXT_LIMIT_TOKENS
    )
  );
  const contextFloorTokens = savedMini?.contextFloorTokens ?? CONTEXT_FLOOR_TOKENS_BY_TIER[hardwareTier];
  const acceleratorAvailable =
    basicBirth ? false : input.acceleratorAvailable ?? request.acceleratorAvailable ??
      (hardwareTier === "gpu" || hardwareTier === "workstation");
  const residentModelEstimate = architectureProfile
    ? Math.max(
        8 * MIB,
        architectureProfile.residentInferenceStateBytes +
          architectureProfile.packedUpdateScratchBytes + (architectureProfile.packedForwardTensorReserveBytes ?? 0),
        architectureProfile.minimumTrainingStateBytes
      )
    : Math.max(512 * MIB, Math.ceil(modelBytes * 1.5) + 128 * MIB,
        modelBytes + (input.modelUpdateScratchBytes ?? 0) + 128 * MIB) + runtimeMetadataReserveBytes;
  const estimatedResidentModelBytes = savedMini
    ? Math.max(residentModelEstimate, checkpointModelBytes - savedMini.trainingMasterBytes + 128 * MIB) + savedMini.trainingMasterBytes
    : residentModelEstimate;
  const fullFoundationRuntimeBytes =
    Math.max(modelWorkingSetBytes, estimatedResidentModelBytes) +
    BASE_RUNTIME_MEMORY_BYTES;
  const maximumPackedOwnerBytes = input.maximumPackedOwnerBytes ?? architectureProfile?.maximumProjectionBytes;
  const descriptor = legacyProfile?.nativeArchitecture;
  const inventory = descriptor?.formatVersion === 6
    ? basicSizingInventory(descriptor.shape, descriptor.constructorPlan.nonModuleLearnedMemory.seed).inventory
    : descriptor?.formatVersion === 7 ? undefined : descriptor?.inventory;
  const nonpackedControlBytes = input.nonpackedControlBytes ?? ultraProfile?.nonpackedControlBytes ?? (inventory
    ? inventory.routerNonweightTensorBytes + inventory.freshRouteControlBytes + inventory.liquidStateBytes : undefined);
  const actualManualCoreMinimum = request.mode === "manual" && maximumPackedOwnerBytes !== undefined && nonpackedControlBytes !== undefined
    ? ultraProfile?.minimumReadTileResidencyBytes ?? Math.max(8 * MIB, maximumPackedOwnerBytes + nonpackedControlBytes + (architectureProfile?.pythonOwnerMetadataReserveBytes ?? runtimeMetadataReserveBytes))
    : undefined;
  const miniShare = request.systemRamMode === "manual" && typeof request.systemRamSharePercent === "number"
    ? Math.round(request.systemRamSharePercent) : automaticSystemRamSharePercent(resources.totalMemoryBytes, benchmark.storageBytesPerSecond);
  const miniBudget = input.effectiveSystemRamBudgetBytes ?? Math.floor(safeRamPoolBytes * miniShare / 100);
  const miniOverflow = miniSpill !== undefined &&
    BASE_RUNTIME_MEMORY_BYTES + estimatedResidentModelBytes + workspaceResidentBytes + miniSpill.residentTrainingRamBytes + miniSpill.maximumOperatorRamBytes > miniBudget;
  const minimumLayerResidencyBytes = miniOverflow
    ? Math.max(8 * MIB, miniSpill.workingRamBytes + miniSpill.maximumOperatorRamBytes + miniSpill.residentControlBytes + (nonpackedControlBytes ?? 0) + runtimeMetadataReserveBytes)
    : savedMini ? estimatedResidentModelBytes
    : ultraProfile?.minimumReadTileResidencyBytes ?? actualManualCoreMinimum ?? (legacyProfile
    ? Math.max(
        8 * MIB,
        legacyProfile.fixedControlBufferReserveBytes +
          legacyProfile.pythonOwnerMetadataReserveBytes +
          legacyProfile.packedMetaplasticityReserveBytes +
          legacyProfile.packedWorkspaceTableBytes +
          legacyProfile.workspaceConnectionStateBytes +
          legacyProfile.packedUpdateScratchBytes +
          (legacyProfile.packedForwardTensorReserveBytes ?? 0) +
          Math.ceil(
            (legacyProfile.packedLearnedStateBytes -
              legacyProfile.packedWorkspaceTableBytes - legacyProfile.workspaceConnectionStateBytes) /
              Math.max(1, legacyProfile.layers)
          ),
        legacyProfile.maximumProjectionBytes + legacyProfile.packedUpdateScratchBytes +
          (legacyProfile.packedForwardTensorReserveBytes ?? 0) +
          legacyProfile.fixedControlBufferReserveBytes + legacyProfile.pythonOwnerMetadataReserveBytes
      )
    : Math.max(input.modelUpdateScratchBytes ?? 0,
        192 * MIB,
        Math.min(512 * MIB, Math.floor((estimatedResidentModelBytes - runtimeMetadataReserveBytes) / 4))
      ) + runtimeMetadataReserveBytes);
  const minimumFoundationContextTokens = Math.min(
    256,
    modelContextLimitTokens
  );
  const minimumContextWorkspaceBytes = Math.max(8 * MIB,
    workspaceResidentBytes + minimumFoundationContextTokens *
      (estimatedKvActivationBytesPerToken + residentIndexBytesPerToken));
  // Model size and architecture cannot silently increase the selected RAM
  // ceiling. Use admitted paging or an explicit revised allocation instead.
  const autoSystemRamSharePercent = automaticSystemRamSharePercent(
    resources.totalMemoryBytes, benchmark.storageBytesPerSecond);
  const manualSystemShareValid =
    request.systemRamMode !== "manual" ||
    (typeof requestedSystemShare === "number" &&
      Number.isFinite(requestedSystemShare) &&
      requestedSystemShare >= 30 &&
      requestedSystemShare <= 100);
  const systemRamMode = request.systemRamMode ?? "auto";
  const systemRamSharePercent =
    systemRamMode === "manual" && manualSystemShareValid
      ? Math.round(requestedSystemShare as number)
      : autoSystemRamSharePercent;
  const baselineSystemRamBudgetBytes = Math.floor(
    safeRamPoolBytes * systemRamSharePercent / 100
  );
  const override = input.effectiveSystemRamBudgetBytes;
  if (override !== undefined && (!Number.isSafeInteger(override) || override < baselineSystemRamBudgetBytes || override > safeRamPoolBytes)) {
    throw new Error("Effective RAM admission must stay between the selected baseline and measured safe capacity.");
  }
  const systemRamBudgetBytes = override ?? baselineSystemRamBudgetBytes;
  const safeRamBytes = Math.min(safeRamPoolBytes, systemRamBudgetBytes);
  const currentOmniAvailableBytes = Math.min(
    systemRamBudgetBytes,
    availableSafeRamBytes
  );
  const currentOmniShortfallBytes = Math.max(
    0,
    systemRamBudgetBytes - currentOmniAvailableBytes
  );
  const usableDiskAfterReserveBytes = Math.max(
    0,
    resources.diskFreeBytes - diskReserveBytes - fixedBuildWriteBytes
  );
  const minimumResidentFoundationBytes =
    BASE_RUNTIME_MEMORY_BYTES + minimumLayerResidencyBytes;
  // Match the worker's one shared post-baseline 55/30/15 envelope. Full packed
  // core residency is preferred; cold core and K/V can spill independently.
  const residualRamBytes = Math.max(0, safeRamBytes - BASE_RUNTIME_MEMORY_BYTES);
  const transferBudgetBytes = Math.floor(residualRamBytes * 0.15);
  const attentionWidths = input.modelContextGeometry?.leaves.map(leaf => leaf.width) ?? [modelHiddenSize];
  const maximumAttentionWidth = Math.max(modelHiddenSize, ...attentionWidths);
  pageTokens = Math.max(1, Math.min(256, Math.floor(transferBudgetBytes / Math.max(1, 16 * maximumAttentionWidth))));
  const retainedContextPageBytes = Math.max(...attentionWidths.map(width =>
    Math.max(1, Math.min(256, Math.floor(transferBudgetBytes / Math.max(1, 16 * width)))) * width * 4));
  contextMetadataBytesPerToken = Math.ceil(2048 * 2 * contextAccountingLayers / pageTokens);
  residentIndexBytesPerToken = residentTokenBytesPerToken + contextMetadataBytesPerToken + (sourceActivity?.perTokenBytes ?? 0);
  const querySlotsPerChunk = Math.max(1, Math.min(256, workspaceSlots,
    Math.floor(transferBudgetBytes / Math.max(1, 64 * modelHiddenSize))));
  const queryChunks = input.modelContextGeometry ? input.modelContextGeometry.leaves.reduce((sum, leaf) => sum
    + Math.ceil(leaf.workspaceSlots / Math.max(1, Math.min(256, leaf.workspaceSlots, Math.floor(transferBudgetBytes / Math.max(1, 64 * leaf.width))))), 0)
    : Math.ceil(workspaceSlots / querySlotsPerChunk);
  workspaceResidentBytes += queryChunks * 8192 + 4096 * modelLayers;
  const defaultDiskUnit = Math.max(platform() === "win32" ? 65536 : 4096, safeWhole(resources.diskBlockSizeBytes ?? 16384));
  const diskBlockSizeBytes = selectedDrives?.groups.reduce((largest, group) => Math.max(largest, group.allocationUnitBytes), defaultDiskUnit) ?? defaultDiskUnit;
  const pagedKvBytesPerToken = estimatedKvActivationBytesPerToken + Math.ceil(2 * contextAccountingLayers * diskBlockSizeBytes / pageTokens);
  const manualCoreRebalance = corePlacement === "minimum-core" && request.mode === "manual"
    && maximumPackedOwnerBytes !== undefined && maximumPackedOwnerBytes > 0;
  const plannedResidentModelBytes = Math.min(estimatedResidentModelBytes, manualCoreRebalance
    ? minimumLayerResidencyBytes : Math.max(minimumLayerResidencyBytes, Math.floor(residualRamBytes * 0.55)));
  const planningFoundationResidentBytes = BASE_RUNTIME_MEMORY_BYTES + plannedResidentModelBytes;
  const safeRamAfterModelBytes = Math.max(
    0,
    safeRamBytes - planningFoundationResidentBytes
  );
  const contextResidentBudgetBytes = Math.max(0, manualCoreRebalance
    ? safeRamAfterModelBytes - transferBudgetBytes
    : Math.min(safeRamAfterModelBytes - Math.floor(residualRamBytes * 0.15), Math.floor(residualRamBytes * 0.30)));
  const trainingSourceBytes = safeWhole(request.trainingSourceBytes ?? 0);
  const trainingScratchBytes = Math.max(512 * MIB,
    Math.ceil(trainingSourceBytes * 0.1), Math.ceil(modelBytes * 0.5));
  const requestedItemReserve = safeWhole(Number(positiveIntegerText(request.requestedItems) ?? 0));
  const baseGrowthHeadroomBytes = Math.max(2 * GIB, Math.ceil(modelBytes * 1.2),
    Math.ceil(requestedItemReserve * DISK_BYTES_PER_MEMORY_ITEM * 0.5));
  const plannedModelSpillBytes = Math.max(0, estimatedResidentModelBytes - plannedResidentModelBytes);
  const miniScratchBytes = miniOverflow ? safeWhole(miniSpill.modelStorageBytes + miniSpill.privateStorageBytes + miniSpill.activationStorageBytes) : 0;
  const plannedCoreScratchBytes = miniOverflow ? miniScratchBytes : plannedModelSpillBytes > 0
    ? Math.max(64 * MIB, Math.ceil(plannedModelSpillBytes * 1.25) + 8 * MIB) : 0;
  const primaryPoolCapacityBytes = Math.max(0, resources.diskFreeBytes - diskReserveBytes);
  // Only locally authorized, physically distinct groups add placement capacity.
  // The primary drive still owns all checkpoints, origins and persistent data.
  const maximumStoragePoolBytes = safeWhole(primaryPoolCapacityBytes + (selectedDrives?.groups
    .filter((group) => !group.primaryVolume).reduce((total, group) => total + group.ceilingBytes, 0) ?? 0));
  const storagePoolMode = request.storagePoolMode ?? "auto";
  const requestedStoragePoolText = positiveIntegerText(request.storagePoolBytes);
  const boundedStoragePoolCapacity = storagePoolMode === "manual"
    ? Math.min(maximumStoragePoolBytes, safeWhole(Number(requestedStoragePoolText ?? 0)))
    : maximumStoragePoolBytes;
  const primaryRequiredBytes = admissionScope === "existing-runtime" ? runtimeCheckpointWriteBytes
    : fixedBuildWriteBytes + trainingScratchBytes + baseGrowthHeadroomBytes;
  const selectedDriveCapacity = selectedDrives ? authorizedSpillCapacity(selectedDrives, {
    selectedPoolBytes: boundedStoragePoolCapacity, primaryRequiredBytes
  }) : undefined;
  const contextSpillCapacityBytes = primaryMiniKv ? Math.max(0,
    Math.min(primaryPoolCapacityBytes, boundedStoragePoolCapacity) - primaryRequiredBytes - workspaceResidentBytes)
    : allowContextSpill ? Math.max(0,
    (selectedDriveCapacity?.capacityBytes ?? (boundedStoragePoolCapacity - primaryRequiredBytes)) - plannedCoreScratchBytes) : 0;
  const contextResidentWorkingBytes = Math.max(0, contextResidentBudgetBytes - workspaceResidentBytes);
  const retainedDeviceContextBytes = safeWhole((input.retainedContextPools ?? []).reduce((sum, pool) => sum + pool.budgetBytes, 0));
  // Every selected window must remain serializable on the checkpoint volume,
  // independently of whether optional *runtime* disk spill is enabled.
  const contextCheckpointCapacityBytes = Math.max(0, Math.min(primaryPoolCapacityBytes, boundedStoragePoolCapacity)
    - primaryRequiredBytes - plannedCoreScratchBytes - workspaceResidentBytes);
  const contextSharedStorageCapacityBytes = Math.max(0,
    (primaryMiniKv ? Math.min(primaryPoolCapacityBytes, boundedStoragePoolCapacity) : boundedStoragePoolCapacity)
      - primaryRequiredBytes - plannedCoreScratchBytes - workspaceResidentBytes);
  // Selected-drive capacity constrains runtime cold spill, NOT snapshots.
  // Checkpoints stay on primary even when only extra drives were authorized
  // for spill. The bounded shared pool already caps the deduplicated physical
  // union (primary once + nonprimary groups), while the two independent
  // capacity predicates above constrain primary snapshot and cold placement.
  const capacity = contextCapacity({ ramWorkingBytes: safeWhole(contextResidentWorkingBytes), deviceContextBytes: retainedDeviceContextBytes,
    kvBytesPerToken: safeWhole(estimatedKvActivationBytesPerToken), indexBytesPerToken: safeWhole(residentIndexBytesPerToken),
    modelLimitTokens: modelContextLimitTokens, spillCapacityBytes: safeWhole(contextSpillCapacityBytes),
    pagedKvBytesPerToken: safeWhole(pagedKvBytesPerToken), checkpointCapacityBytes: safeWhole(contextCheckpointCapacityBytes), pageTokens, layers: contextAccountingLayers,
    sharedStorageCapacityBytes: safeWhole(contextSharedStorageCapacityBytes) });
  const residentContextMaximumTokens = capacity.residentMaximumTokens;
  const contextMaximumTokens = capacity.maximumTokens;
  // Auto favors RAM on slow drives. Extended may use the explicitly budgeted
  // attention spill, but storage bandwidth never masquerades as RAM capacity.
  const autoContextRamFraction = Math.min(
    0.82,
    Math.max(
      0.5,
      (storageClass === "fast-storage"
        ? 0.7
        : storageClass === "moderate-storage"
          ? 0.64
          : 0.58) + (acceleratorAvailable ? 0.08 : 0)
    )
  );
  const quantizeContext = (tokens: number): number => {
    const bounded = Math.max(0, Math.min(contextMaximumTokens, safeWhole(tokens)));
    if (bounded < CONTEXT_TOKEN_QUANTUM) return bounded;
    return Math.floor(bounded / CONTEXT_TOKEN_QUANTUM) * CONTEXT_TOKEN_QUANTUM;
  };
  const measuredAutoContext = quantizeContext(
    (contextResidentWorkingBytes + retainedDeviceContextBytes) * autoContextRamFraction /
      (estimatedKvActivationBytesPerToken + residentIndexBytesPerToken)
  );
  const declaredResidentBaseline = architectureProfile?.nativeArchitecture?.sizing.selectionMode === "ram-first-headroom-default"
    ? safeWhole(Number(architectureProfile.nativeArchitecture.sizing.baselineContextTokens)) : 0;
  const developmentalContextBaseline = architectureProfile?.nativeArchitecture?.sizing.selectionMode === "initial-learning-developmental-seed"
    ? safeWhole(Number(architectureProfile.nativeArchitecture.sizing.baselineContextTokens)) : 0;
  // A modest material-derived seed is not permission to consume all freed
  // RAM with a giant text window. Preserve the existing device-derived Auto
  // starting target and leave physical capacity available for growth/manual
  // context. Basic/legacy Auto and the manual maximum remain unchanged.
  const autoContextTarget = developmentalContextBaseline > 0
    ? Math.min(measuredAutoContext, developmentalContextBaseline)
    : Math.max(measuredAutoContext, declaredResidentBaseline);
  const autoContextTokens = residentContextMaximumTokens < contextFloorTokens
    ? residentContextMaximumTokens
    : Math.max(contextFloorTokens, Math.min(residentContextMaximumTokens,
        autoContextTarget));
  const extendedContextTokens = quantizeContext(
    Math.max(
      autoContextTokens,
      autoContextTokens * 1.5,
      autoContextTokens + Math.floor(contextFloorTokens / 2)
    )
  );
  const requestedContextText = positiveIntegerText(
    request.requestedContextTokens
  );
  const requestedContextFits =
    requestedContextText !== undefined &&
    compareIntegerText(
      requestedContextText,
      String(contextMaximumTokens)
    ) <= 0;
  // A manual item-only request has not chosen a smaller context. If its
  // existing policy permits enough spill for the baseline, price that exact
  // baseline instead of rejecting an implicit resident-only suggestion.
  const manualItemContext = request.mode === "manual" && request.requestedItems !== undefined &&
      allowContextSpill && input.enforceContextFloor !== false && contextMaximumTokens >= contextFloorTokens
    ? Math.max(autoContextTokens, contextFloorTokens) : autoContextTokens;
  const selectedContextTokens = savedMini?.contextTokens ?? (
    request.mode === "manual" && request.requestedContextTokens !== undefined
      ? requestedContextFits
        ? Number(requestedContextText)
        : 0
      : request.mode === "extended"
        ? extendedContextTokens
        : manualItemContext);
  const selectedContextIndexBytes = selectedContextTokens * residentIndexBytesPerToken;
  const selectedContextKvBytes = selectedContextTokens * estimatedKvActivationBytesPerToken;
  const selectedContextKvResidentBytes = Math.min(selectedContextKvBytes,
    Math.max(0, contextResidentWorkingBytes - selectedContextIndexBytes));
  const selectedContextDeviceBytes = Math.min(retainedDeviceContextBytes, Math.max(0, selectedContextKvBytes - selectedContextKvResidentBytes));
  const selectedContextSpillBytes = Math.max(0, selectedContextKvBytes - selectedContextKvResidentBytes - selectedContextDeviceBytes);
  const contextCheckpointReserveBytes = contextSnapshotBytes(selectedContextTokens, {
    kvBytesPerToken: estimatedKvActivationBytesPerToken, indexBytesPerToken: residentIndexBytesPerToken, pageTokens, layers: contextAccountingLayers
  }) + workspaceResidentBytes;
  // The full paused snapshot is reserved separately. Runtime spill covers the
  // allocation-rounded cold remainder, not an artificial choose-one tier or
  // a second copy of every hot RAM/VRAM page. New pressure pauses, never crops.
  const contextOffloadBudgetBytes = allowContextSpill ? contextColdSpillBytes(selectedContextTokens, {
    ramWorkingBytes: contextResidentWorkingBytes, deviceContextBytes: retainedDeviceContextBytes,
    kvBytesPerToken: estimatedKvActivationBytesPerToken, indexBytesPerToken: residentIndexBytesPerToken,
    pagedKvBytesPerToken, pageTokens
  }) : 0;
  const selectedContextResidentBytes = workspaceResidentBytes + selectedContextIndexBytes + selectedContextKvResidentBytes;
  // Maximum-context capacity can borrow cold core cache, but a smaller
  // selected window should retain a fitting model and avoid needless spill.
  const residentModelBytes = manualCoreRebalance ? Math.min(estimatedResidentModelBytes,
    Math.max(minimumLayerResidencyBytes, Math.min(Math.max(minimumLayerResidencyBytes, Math.floor(residualRamBytes * 0.55)),
      safeRamBytes - BASE_RUNTIME_MEMORY_BYTES - selectedContextResidentBytes - transferBudgetBytes))) : plannedResidentModelBytes;
  const residentFoundationBytes =
    BASE_RUNTIME_MEMORY_BYTES + residentModelBytes;
  const modelSpillBytes = Math.max(
    0,
    estimatedResidentModelBytes - residentModelBytes
  );
  const modelOffloadScratchBytes = miniOverflow ? miniScratchBytes : modelSpillBytes > 0
    ? architectureProfile
      ? Math.max(64 * MIB, Math.ceil(modelSpillBytes * 1.25) + 8 * MIB)
      : Math.max(
          256 * MIB,
          Math.ceil(modelBytes * 1.25) + 64 * MIB
        )
    : 0;
  const ramBytesPerMemoryItem = Math.max(RAM_BYTES_PER_MEMORY_ITEM, 4 * modelHiddenSize + 512);
  const diskBytesPerMemoryItem = Math.max(DISK_BYTES_PER_MEMORY_ITEM, 4 * modelHiddenSize + 512);
  const residentMemoryBytes = Math.max(
    0,
    safeRamBytes - residentFoundationBytes - selectedContextResidentBytes - transferBudgetBytes
  );
  const primaryEphemeralBytes = !selectedDrives || selectedDrives.groups.some((group) => group.primaryVolume)
    ? modelOffloadScratchBytes + contextOffloadBudgetBytes : 0;
  const diskForPagedMemoryBytes = allowStorageSpill ? Math.max(
    0,
    Math.min(usableDiskAfterReserveBytes, boundedStoragePoolCapacity - fixedBuildWriteBytes)
      - primaryEphemeralBytes - contextCheckpointReserveBytes - trainingScratchBytes - baseGrowthHeadroomBytes
  ) : 0;
  const residentItems = safeWhole(
    residentMemoryBytes / ramBytesPerMemoryItem
  );
  const pagedItems = safeWhole(
    diskForPagedMemoryBytes / diskBytesPerMemoryItem
  );
  const sliderMaximumItems = safeWhole(residentItems + pagedItems);

  const autoFastActivityBytes = Math.floor(contextResidentBudgetBytes * 0.20);
  const autoTarget = Math.min(residentItems, Math.max(1,
    safeWhole(autoFastActivityBytes / (ramBytesPerMemoryItem + 2 * modelHiddenSize + 1))));
  const extendedTarget = Math.min(
    sliderMaximumItems,
    Math.max(autoTarget, Math.floor(autoTarget * 1.5))
  );
  const requestedText = positiveIntegerText(request.requestedItems);
  const requestedFits =
    requestedText !== undefined &&
    compareIntegerText(requestedText, String(sliderMaximumItems)) <= 0;
  const fixedItems = input.fixedWorkingMemoryItems;
  if (fixedItems !== undefined && (!Number.isSafeInteger(fixedItems) || fixedItems < 1)) {
    throw new Error("Saved learned workspace capacity is invalid.");
  }
  const selectedItems = fixedItems ?? (
    request.mode === "manual"
      ? request.requestedItems === undefined
        // Context-only edits do not request a new learned workspace size.
        // Keep its Auto baseline instead of scaling by a possibly invalid
        // selectedContext/autoContext ratio and collapsing the feedback to1.
        ? autoTarget
        : requestedFits
          ? Number(requestedText)
          : 0
      : request.mode === "extended"
        ? extendedTarget
        : autoTarget);
  const memorySpillItems = Math.max(0, selectedItems - residentItems);
  const memorySpillBytes = memorySpillItems * diskBytesPerMemoryItem;
  const configuredMemorySpillBytes =
    modelOffloadScratchBytes + memorySpillBytes + selectedContextSpillBytes;
  const offloadRequired = modelSpillBytes > 0 || memorySpillItems > 0 || selectedContextSpillBytes > 0;
  // Source datasets remain referenced in place; this is transactional replay,
  // staging, and recovery space sized from the selected corpus rather than a
  // duplicate of every source byte.
  const futureGrowthHeadroomBytes = Math.max(
    baseGrowthHeadroomBytes,
    Math.ceil(selectedItems * DISK_BYTES_PER_MEMORY_ITEM * 0.5)
  );
  const requiredStoragePoolBytes = safeWhole(
    fixedBuildWriteBytes +
      modelOffloadScratchBytes +
      memorySpillBytes +
      contextOffloadBudgetBytes +
      contextCheckpointReserveBytes +
      trainingScratchBytes +
      futureGrowthHeadroomBytes
  );
  const primaryMiniColdBytes = retainedMiniKv || miniOverflow ? minimumPrimarySpillBytes(selectedDrives, {
    selectedPoolBytes: boundedStoragePoolCapacity,
    primaryRequiredBytes: safeWhole(initialModelWriteBytes + checkpointWriteBytes + contextCheckpointReserveBytes +
      (admissionScope === "existing-runtime" ? 0 : futureGrowthHeadroomBytes + trainingScratchBytes))
  }, contextOffloadBudgetBytes + miniScratchBytes) : 0;
  const diskSpace = calculateDiskSpaceReport({
    diskTotalBytes: resources.diskTotalBytes,
    diskFreeBytes: resources.diskFreeBytes,
    mandatoryReserveBytes: diskReserveBytes,
    components: {
      selectedDatasetBytes: trainingSourceBytes,
      modelBytes: initialModelWriteBytes,
      checkpointBytes: checkpointWriteBytes + contextCheckpointReserveBytes,
      maximumWorkingMemorySpillBytes:
        admissionScope === "existing-runtime" ? primaryMiniColdBytes :
          memorySpillBytes + (retainedMiniKv || miniOverflow ? primaryMiniColdBytes : primaryEphemeralBytes > 0 ? contextOffloadBudgetBytes : 0),
      futureGrowthBytes:
        admissionScope === "existing-runtime" ? 0 : futureGrowthHeadroomBytes,
      operationWriteBytes: admissionScope === "existing-runtime"
        ? 0
        : (primaryEphemeralBytes > 0 && !miniOverflow ? modelOffloadScratchBytes : 0) + trainingScratchBytes
    }
  });
  const minimumStoragePoolBytes = safeWhole(input.minimumStoragePoolBytes ?? 0);
  // Auto reservations are reusable capacity hints, not irrevocable disk
  // allocations. Preserve an existing reservation while it still fits behind
  // the mandatory free-space reserve, but do not let an old/high-water value
  // permanently lock a brain out after available disk changes. The current
  // workload still has to fit in full; manual reservations remain strict.
  const { manualStoragePoolValid, staleAutoReservationRightSized, sharedStoragePoolBytes } = selectSharedStoragePool({
    storagePoolMode, requestedStoragePoolText, requiredStoragePoolBytes, minimumStoragePoolBytes, maximumStoragePoolBytes, admissionScope
  });
  const minimumLiveFoundationFits =
    minimumResidentFoundationBytes + selectedContextResidentBytes <= safeRamBytes;
  const diskFitsBase =
    resources.diskFreeBytes >=
    diskReserveBytes + (
      admissionScope === "existing-runtime"
        ? runtimeCheckpointWriteBytes + contextCheckpointReserveBytes
        : fixedBuildWriteBytes + contextCheckpointReserveBytes + (primaryEphemeralBytes > 0 ? modelOffloadScratchBytes : 0)
    );
  const diskFitsSelection =
    !diskSpace.paused;
  const storagePoolFits = admissionScope === "existing-runtime" || (
    Math.max(sharedStoragePoolBytes, selectedDrives?.largestSharedPoolBytes ?? 0) >= requiredStoragePoolBytes &&
    sharedStoragePoolBytes <= maximumStoragePoolBytes
  );
  const manualItemsValid =
    request.requestedItems === undefined || requestedText !== undefined;
  const manualContextValid =
    request.requestedContextTokens === undefined ||
    requestedContextText !== undefined;
  const manualValid =
    request.mode !== "manual" ||
    (manualItemsValid &&
      manualContextValid &&
      (request.requestedItems !== undefined ||
        request.requestedContextTokens !== undefined));
  const itemSelectionFits =
    fixedItems !== undefined ? fixedItems <= sliderMaximumItems :
    request.mode !== "manual" ||
    request.requestedItems === undefined ||
    (requestedFits && selectedItems > 0 && selectedItems <= sliderMaximumItems);
  const contextSelectionFits = savedMini ? selectedContextTokens <= contextMaximumTokens : (
    request.mode !== "manual" ||
    request.requestedContextTokens === undefined ||
    (requestedContextFits &&
      selectedContextTokens > 0 &&
      selectedContextTokens <= contextMaximumTokens));
  const enforceContextFloor = input.enforceContextFloor !== false;
  const blockers: string[] = [];
  const warnings: string[] = [];
  if (miniOverflow && BigInt(diskSpace.modelBytes) + BigInt(diskSpace.checkpointBytes) +
      BigInt(diskSpace.futureGrowthBytes) + BigInt(diskSpace.operationWriteBytes) +
      BigInt(miniScratchBytes) + BigInt(contextOffloadBudgetBytes) > BigInt(sharedStoragePoolBytes))
    blockers.push("The existing Mini storage pool cannot cover the complete checkpoint and actual model/QAT overflow caps together.");
  if (basicBirth && !basicArchitecturePublicReady()) blockers.push(BASIC_ARCHITECTURE_BLOCKER);
  if (!Number.isSafeInteger(resources.totalMemoryBytes) || resources.totalMemoryBytes <= 0) {
    blockers.push("Physical RAM capacity measurement is unavailable. Retry measurement before selecting the RAM allocation.");
  }
  if (!allowStorageSpill && ((!miniOverflow && modelSpillBytes > 0) || memorySpillItems > 0 || !retainedMiniKv && selectedContextSpillBytes > 0))
    blockers.push("Storage spill is off. Increase the RAM allocation or enable storage spill before loading this selection.");
  if (selectedDriveCapacity) {
    const ephemeralBytes = modelOffloadScratchBytes + contextOffloadBudgetBytes;
    if (ephemeralBytes > selectedDriveCapacity.currentlyAvailableBytes) blockers.push("Selected spill drives are temporarily occupied or have pending writes. The selected context is retained; free space or wait for those operations to finish.");
    const largestFile = Math.max(retainedContextPageBytes, miniOverflow ? Math.ceil(miniSpill.maximumOwnerBytes / miniSpill.allocationUnitBytes) * miniSpill.allocationUnitBytes
      : modelSpillBytes > 0 ? input.maximumNativeBufferBytes ?? architectureProfile?.maximumProjectionBytes ?? 0 : 0);
    if (largestFile > selectedDriveCapacity.largestSingleAllocationBytes) blockers.push("No selected drive can hold the largest native page. Increase one drive's allocation; several drives cannot split one mapped page.");
  }
  if (!manualSystemShareValid) {
    blockers.push(
      "The Omni RAM cap must be between 30% and 100% of safely available memory."
    );
  }
  if (!manualStoragePoolValid) {
    blockers.push("Enter a positive whole-number shared storage-pool size.");
  } else if (!storagePoolFits) {
    blockers.push(
      sharedStoragePoolBytes < requiredStoragePoolBytes
        ? `The shared storage pool must be at least ${requiredStoragePoolBytes.toLocaleString()} bytes for the selected model, training scratch, and future neural growth.`
        : "The shared storage pool exceeds the measured free storage after the selected write requirements."
    );
  }
  if (!diskFitsBase) {
    blockers.push(
      (architectureProfile
        ? "Not enough free storage for the native model, immutable origin, candidate headroom, and required state-offload scratch."
        : "Not enough free storage for checkpoint headroom and required state-offload scratch.") +
        (diskReserveBytes > 0 ? ` The selected free-space reserve is ${diskReserveBytes.toLocaleString()} bytes.` : "")
    );
  }
  if (!minimumLiveFoundationFits) {
    blockers.push(
      "The Omni RAM envelope cannot keep the live neural tile, context indexes and runtime resident. Increase the RAM cap or reduce context; cold attention and packed core pages may use the designated storage pool."
    );
  }
  if (enforceContextFloor && contextMaximumTokens < contextFloorTokens) {
    blockers.push(
      `The RAM and designated storage pool cannot fit the ${contextFloorTokens.toLocaleString()}-token device baseline (physical maximum ${contextMaximumTokens.toLocaleString()} tokens).`
    );
  }
  if (!manualValid) {
    blockers.push("Enter a positive whole-number active-context or memory size.");
  } else if (!itemSelectionFits) {
    blockers.push(
      `The requested memory needs more physical RAM and storage than this device can safely provide (safe maximum ${sliderMaximumItems.toLocaleString()} items).`
    );
  }
  if (!contextSelectionFits) {
    blockers.push(
      `The requested active context cannot fit RAM plus the designated storage pool (physical/model maximum ${contextMaximumTokens.toLocaleString()} tokens).`
    );
  } else if (selectedContextTokens < contextFloorTokens) {
    const message =
      `This context is below the ${contextFloorTokens.toLocaleString()}-token device baseline.`;
    if (enforceContextFloor) blockers.push(message);
    else warnings.push(`${message} It is retained only for checkpoint compatibility.`);
  }
  if (!diskFitsSelection && diskFitsBase) {
    blockers.push(
      admissionScope === "existing-runtime"
        ? "The next checkpoint headroom would cross the device-adaptive free-space reserve. Existing neural data remains intact and readable."
        : "The selected working memory would consume storage reserved for checkpoints or cross the device-adaptive free-space boundary."
    );
  }
  if (sliderMaximumItems < 1 && blockers.length === 0) {
    blockers.push("No safe working-memory capacity remains after the model and device reserves.");
  }

  const storageRatio = Math.max(
    0.001,
    Math.min(1, benchmark.storageBytesPerSecond / benchmark.memoryBytesPerSecond)
  );
  const offloadedFraction = offloadRequired
    ? (modelSpillBytes + memorySpillBytes + selectedContextSpillBytes) /
      Math.max(
        1,
        fullFoundationRuntimeBytes +
          selectedContextResidentBytes +
          selectedItems * RAM_BYTES_PER_MEMORY_ITEM
      )
    : 0;
  const estimatedSlowdownPercent = boundedPercent(
    offloadedFraction * (1 - storageRatio) * 100
  );
  if (offloadRequired && minimumLiveFoundationFits && diskFitsSelection) {
    warnings.push(
      `Storage offload is required and is estimated to reduce memory-heavy speed by about ${estimatedSlowdownPercent}%.`
    );
  }
  const minimumCurrentLiveBytes =
    minimumResidentFoundationBytes + minimumContextWorkspaceBytes;
  if (currentOmniAvailableBytes < minimumCurrentLiveBytes) {
    warnings.push(
      `Other applications currently occupy ${currentOmniShortfallBytes.toLocaleString()} bytes of Omni's saved RAM envelope. Close memory-heavy applications; the cortex keeps its configured capacity and waits/retries instead of shrinking it.`
    );
  } else if (currentOmniShortfallBytes > 0) {
    warnings.push(
      `Only ${currentOmniAvailableBytes.toLocaleString()} of ${systemRamBudgetBytes.toLocaleString()} committed RAM bytes are free right now. Close memory-heavy applications for full speed; the saved capacity remains locked and grows into the allocation as the OS releases memory.`
    );
  }
  if (systemRamMode === "manual") {
    if (systemRamSharePercent <= 40) {
      warnings.push(
        "This RAM cap is very low; training will use smaller batches and windows than Auto while still visiting the full dataset."
      );
    } else if (systemRamSharePercent < autoSystemRamSharePercent) {
      warnings.push(
        `This cap is below Auto's ${autoSystemRamSharePercent}% recommendation and will usually train more slowly.`
      );
    }
    if (systemRamSharePercent >= 90) {
      warnings.push(
        "This cap is near the safe-pool boundary; the OS reserve remains protected, but background applications may force training to pause."
      );
    }
  }
  if (admissionScope === "existing-runtime" && diskFitsSelection) {
    warnings.push(
      "Runtime admission reused the existing checkpoint and did not reserve future growth, training scratch, or spill capacity again. Every actual checkpoint and mutation write remains live reserve-gated."
    );
  }
  if (
    storagePoolMode === "auto" &&
    minimumStoragePoolBytes > requiredStoragePoolBytes &&
    minimumStoragePoolBytes <= maximumStoragePoolBytes &&
    sharedStoragePoolBytes <= maximumStoragePoolBytes
  ) {
    warnings.push(
      "The existing shared storage reservation is retained so another brain or a previous training selection does not lose its reusable scratch and growth capacity."
    );
  }
  if (staleAutoReservationRightSized) {
    warnings.push(
      `The previous Auto storage reservation no longer fits behind the device-adaptive free-space reserve. Auto safely right-sized reusable scratch and growth capacity to ${sharedStoragePoolBytes.toLocaleString()} bytes; neural data was not deleted.`
    );
  }
  if (
    storageClass === "slow-storage" &&
    configuredMemorySpillBytes > Math.max(GIB, systemRamBudgetBytes * 0.2)
  ) {
    warnings.push(
      "Heavy spill is projected on slow storage; Auto favors RAM and pauses instead of using storage as per-step virtual memory."
    );
  }
  if (benchmark.memoryBytesPerSecond < 2 * GIB) {
    warnings.push(
      `The bounded RAM-copy check measured ${Math.round(benchmark.memoryBytesPerSecond / MIB)} MiB/s; memory-heavy training may be slower even without storage spill.`
    );
  }
  const suitableMinimum = Math.max(1, Math.floor(autoTarget * 0.6));
  const suitableMaximum = Math.max(
    suitableMinimum,
    Math.min(sliderMaximumItems, Math.ceil(autoTarget * 1.75))
  );
  const suitableContextMaximum = quantizeContext(
    Math.max(
      autoContextTokens,
      autoContextTokens * 1.2,
      autoContextTokens + Math.floor(contextFloorTokens / 4)
    )
  );
  if (request.mode === "manual" && selectedItems > suitableMaximum) {
    warnings.push(
      "This working-context selection is above the device's suitable range and is likely to be slower than Auto."
    );
  }
  if (
    request.mode === "manual" &&
    selectedContextTokens > suitableContextMaximum
  ) {
    warnings.push(
      "This context is above the resource-derived green range. Cold attention may use storage and leave less capacity for training, media and hot neural patterns."
    );
  }
  // The bounded packed-update block needs real training RAM. Activation
  // tensors and temporary gradients are budgeted separately below. Mini has
  // an additional FP32 factor/scale master, unlike Basic's packed updates.
  const additionalTrainingStateBytes = architectureProfile
    ? Math.max(
        0,
        architectureProfile.minimumTrainingStateBytes -
          architectureProfile.residentInferenceStateBytes
      )
    : input.miniTrainingMasterBytes ?? 0;
  const trainingHeadroomBytes = Math.max(
    0,
    safeRamBytes -
      residentFoundationBytes -
      selectedContextResidentBytes -
      Math.min(selectedItems, residentItems) * ramBytesPerMemoryItem -
      additionalTrainingStateBytes
  );
  const requestedWindowTokens = TRAINING_WINDOW_BY_TIER[hardwareTier];
  const requestedPhysicalBatch = hardwareTier === "workstation"
    ? 4
    : hardwareTier === "gpu"
      ? 2
      : 1;
  // A conservative cross-backend activation allowance. The worker performs a
  // second live RAM/VRAM measurement using the exact mutable parameter count.
  const activationBytesPerSample = 512 * 1024 * 1024;
  const physicalBatchSize = Math.max(
    1,
    Math.min(
      requestedPhysicalBatch,
      Math.floor(trainingHeadroomBytes / activationBytesPerSample) || 1
    )
  );
  const windowScale = Math.max(
    0.125,
    Math.min(1, trainingHeadroomBytes / Math.max(1, 2 * activationBytesPerSample))
  );
  const windowTokens = Math.max(
    64,
    Math.min(requestedWindowTokens, Math.floor(requestedWindowTokens * windowScale))
  );
  const gradientAccumulation = Math.max(
    1,
    Math.ceil((requestedPhysicalBatch * 8) / physicalBatchSize)
  );
  const minimumScratchIntervalSeconds =
    storageClass === "slow-storage"
      ? 3600
      : storageClass === "moderate-storage"
        ? 900
        : 300;

  return {
    schemaVersion: 1,
    diskSpace,
    ...(architectureProfile
      ? {
          architecture: {
            ...architectureProfile
          }
        }
      : {}),
    mode: request.mode,
    allowed: blockers.length === 0,
    blockers,
    warnings,
    hardwareTier,
    selectedItems,
    selectedItemsText: String(selectedItems),
    sliderMaximumItems,
    sliderMaximumItemsText: String(sliderMaximumItems),
    suitableRange: {
      minimumItems: suitableMinimum,
      autoItems: autoTarget,
      maximumItems: suitableMaximum,
      extendedItems: extendedTarget
    },
    context: {
      selectedTokens: selectedContextTokens,
      floorTokens: contextFloorTokens,
      autoTokens: autoContextTokens,
      extendedTokens: extendedContextTokens,
      maximumTokens: contextMaximumTokens,
      suitableMinimumTokens: contextFloorTokens,
      suitableMaximumTokens: suitableContextMaximum,
      evidence: {
        source: "measured-device-theoretical-allocation",
        modelHiddenSize,
        modelLayers,
        estimatedResidentMemoryItemBytes: ramBytesPerMemoryItem,
        estimatedPagedMemoryItemBytes: diskBytesPerMemoryItem,
        reservedTrainingTransferBytes: transferBudgetBytes,
        modelContextLimitTokens,
        safeRamAfterModelBytes,
        contextResidentBudgetBytes,
        estimatedKvActivationBytesPerToken,
        contextWorkspaceMultiplier: 1,
        minimumContextWorkspaceBytes,
        selectedContextResidentBytes,
        selectedContextSpillBytes,
        contextOffloadBudgetBytes,
        retainedDeviceContextBytes,
        selectedContextDeviceBytes,
        contextCheckpointReserveBytes,
        contextCheckpointCapacityBytes,
        maximumPackedOwnerBytes,
        nonpackedControlBytes,
        manualCoreRebalance,
        retainedContextPageBytes,
        residentContextMaximumTokens,
        contextSpillCapacityBytes,
        ...(selectedDriveCapacity ? { selectedDriveCapacityBytes: selectedDriveCapacity.capacityBytes,
          selectedDriveAvailableBytes: selectedDriveCapacity.currentlyAvailableBytes } : {}),
        residentTokenBytesPerToken,
        contextMetadataBytesPerToken,
        workspaceResidentBytes,
        pageTokens,
        pagedKvBytesPerToken,
        diskBlockSizeBytes,
        acceleratorAvailable,
        storageClass,
        measuredStorageBytesPerSecond: benchmark.storageBytesPerSecond,
        autoContextRamFraction
      }
    },
    resources: {
      ...resources,
      ramReserveBytes,
      mandatoryFreeDiskBytes: diskReserveBytes,
      checkpointHeadroomBytes,
      usableDiskAfterReserveBytes,
      modelBytes,
      ...(architectureProfile && "exactLogicalParameterCount" in architectureProfile
        ? {
            modelParameterCount:
              architectureProfile.exactLogicalParameterCount,
            modelParameterCountBasis:
              architectureProfile.parameterCountBasis,
            modelStorageBasis: architectureProfile.checkpointByteBasis
          }
        : {}),
      modelWorkingSetBytes,
      modelMetadataReserveBytes: architectureProfile?.pythonOwnerMetadataReserveBytes ?? runtimeMetadataReserveBytes,
      estimatedResidentModelBytes,
      fullFoundationRuntimeBytes,
      minimumLayerResidencyBytes,
      residentFoundationBytes,
      runtimeOverheadBytes: BASE_RUNTIME_MEMORY_BYTES,
      configuredMemorySpillBytes,
      safeRamPoolBytes,
      availableSafeRamBytes,
      systemRamBudgetBytes,
      currentOmniAvailableBytes,
      currentOmniShortfallBytes,
      systemRamMode,
      systemRamSharePercent,
      autoSystemRamSharePercent,
      storagePoolMode,
      sharedStoragePoolBytes,
      requiredStoragePoolBytes,
      maximumStoragePoolBytes,
      trainingSourceBytes,
      trainingScratchBytes,
      futureGrowthHeadroomBytes
    },
    offload: {
      required: offloadRequired,
      residentMemoryItems: Math.min(selectedItems, residentItems),
      pagedMemoryItems: memorySpillItems,
      modelSpillBytes,
      modelOffloadScratchBytes,
      memorySpillBytes,
      contextSpillBytes: selectedContextSpillBytes,
      estimatedSlowdownPercent,
      benchmark: {
        measuredAt: benchmark.measuredAt,
        sampleBytes: benchmark.sampleBytes,
        memoryBytesPerSecond: benchmark.memoryBytesPerSecond,
        storageBytesPerSecond: benchmark.storageBytesPerSecond,
        cacheHit: benchmark.cacheHit
      }
    },
    semantics: {
      unit: "recurrent-paged-memory-item",
      denseAttentionClaim: false,
      contextFloorTokens,
      contextPagedToStorage: selectedContextSpillBytes > 0,
      capacityPersistsAcrossPressure: true,
      storagePoolShareRule: "largest-brain-not-sum",
      hotRamPriority: [
        "currently firing",
        "frequently used",
        "stable or rooted",
        "unfinished activity"
      ],
      spillOrder: [
        "cold scratch trail",
        "replay batches",
        "cold metaplasticity metadata",
        "inactive working patterns",
        "cold attention K/V pages"
      ]
    },
    training: {
      policy: "ram-first-adaptive-streaming",
      physicalBatchSize,
      gradientAccumulation,
      windowTokens,
      allSourceBytesVisited: true,
      scratchMode: "emergency-checkpoint-only",
      scratchUsedAsVirtualRam: false,
      sequentialScratchWrites: true,
      minimumScratchIntervalSeconds,
      storageClass,
      measuredStorageBytesPerSecond: benchmark.storageBytesPerSecond
    }
  };
}

async function defaultResourceSnapshot(path: string): Promise<ResourceSnapshot> {
  const disk = await statfs(path);
  const memory = await measuredSystemMemory();
  return {
    ...memory,
    diskTotalBytes: disk.blocks * disk.bsize,
    diskFreeBytes: disk.bavail * disk.bsize,
    diskBlockSizeBytes: disk.bsize
  };
}

function validBenchmark(
  value: unknown,
  now: Date,
  volumeId: string
): value is StorageBenchmark {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  const measured = Date.parse(String(record.measuredAt ?? ""));
  return (
    Number.isFinite(measured) &&
    measured <= now.getTime() + 5 * 60 * 1000 &&
    now.getTime() - measured <= BENCHMARK_MAX_AGE_MS &&
    record.schema === BENCHMARK_SCHEMA &&
    record.volumeId === volumeId &&
    record.storageMetric === "durable-sequential-write-fsync-median" &&
    record.sampleBytes === BENCHMARK_BYTES &&
    typeof record.memoryBytesPerSecond === "number" &&
    Number.isFinite(record.memoryBytesPerSecond) &&
    record.memoryBytesPerSecond > 0 &&
    typeof record.storageBytesPerSecond === "number" &&
    Number.isFinite(record.storageBytesPerSecond) &&
    record.storageBytesPerSecond > 0
  );
}

async function boundedStorageBenchmark(root: string, now: Date): Promise<StorageBenchmark> {
  const volumeId = String((await stat(root, { bigint: true })).dev);
  const cachePath = join(root, ".resource-benchmark-v2.json");
  try {
    const cached = JSON.parse(await readFile(cachePath, "utf8")) as unknown;
    if (validBenchmark(cached, now, volumeId)) return { ...cached, cacheHit: true };
  } catch {
    // A cache miss or corrupt diagnostic cache is safe to replace.
  }

  const sample = Buffer.alloc(BENCHMARK_BYTES, 0xa5);
  const memoryTarget = Buffer.allocUnsafe(BENCHMARK_BYTES);
  const median = (values: number[]): number =>
    [...values].sort((left, right) => left - right)[Math.floor(values.length / 2)] ?? 1;
  const memoryRates: number[] = [];
  for (let run = 0; run < BENCHMARK_RUNS; run += 1) {
    const memoryStart = performance.now();
    for (let index = 0; index < 8; index += 1) sample.copy(memoryTarget);
    const elapsed = Math.max(0.1, performance.now() - memoryStart);
    memoryRates.push((BENCHMARK_BYTES * 8 * 1000) / elapsed);
  }
  // This is a bounded buffer-copy comparison used only by the slowdown
  // estimate; it is not presented as a full DRAM bandwidth benchmark.
  const memoryBytesPerSecond = median(memoryRates);
  const storageRates: number[] = [];
  for (let run = 0; run < BENCHMARK_RUNS; run += 1) {
    const probePath = join(root, `.resource-probe-${randomUUID()}.tmp`);
    try {
      const handle = await open(probePath, "wx", 0o600);
      const storageStart = performance.now();
      try {
        await handle.writeFile(sample);
        await handle.sync();
      } finally {
        await handle.close();
      }
      const elapsed = Math.max(0.1, performance.now() - storageStart);
      storageRates.push((BENCHMARK_BYTES * 1000) / elapsed);
    } finally {
      await rm(probePath, { force: true }).catch(() => undefined);
    }
  }
  const storageBytesPerSecond = median(storageRates);
  const result: StorageBenchmark = {
    measuredAt: now.toISOString(),
    sampleBytes: BENCHMARK_BYTES,
    memoryBytesPerSecond,
    storageBytesPerSecond,
    cacheHit: false,
    volumeId,
    storageMetric: "durable-sequential-write-fsync-median"
  };
  await writeFile(
    cachePath,
    JSON.stringify({ schema: BENCHMARK_SCHEMA, ...result, cacheHit: false }, null, 2),
    { encoding: "utf8", mode: 0o600 }
  ).catch(() => undefined);
  return result;
}

interface CheckpointModelProfile {
  modelBytes?: number;
  runtimeMetadataReserveBytes?: number;
  hardwareTier?: HardwareTier;
  modelHiddenSize?: number;
  modelLayers?: number;
  modelWorkspaceSlots?: number;
  workingMemoryItems?: number;
  modelContextGeometry?: NativeContextGeometry;
  maximumNativeBufferBytes?: number;
  maximumPackedOwnerBytes?: number;
  nonpackedControlBytes?: number;
  modelUpdateScratchBytes?: number;
}

async function checkpointModelProfile(
  brainDirectory: string
): Promise<CheckpointModelProfile> {
  const metadataPath = join(brainDirectory, "engine", "brain.json");
  let metadataRead = false;
  try {
    const metadata = JSON.parse(await readFile(metadataPath, "utf8")) as {
      format?: unknown;
      connected_regions?: unknown;
      config?: {
        native_architecture?: { formatVersion?: unknown };
        hardware_tier?: unknown;
        d_model?: unknown;
        n_layers?: unknown;
        working_memory_slots?: unknown;
      };
    };
    metadataRead = true;
    if (metadata.format === "omni-mini-connected-engine" || metadata.config?.native_architecture?.formatVersion === 9) {
      throw new Error("Saved Connected Mini needs its private exact existing-runtime review.");
    }
    if (isMiniNativeFormatVersion(metadata.config?.native_architecture?.formatVersion) || Object.hasOwn(metadata, "mini_application_checkpoint"))
      throw new Error("Saved Mini runtime planning requires its matching format-8 application configuration and selected journal.");
    requireNoMiniRuntimeEvidence(metadata);
    if (metadata.config?.native_architecture?.formatVersion === 6 || metadata.config?.native_architecture?.formatVersion === 7) {
      throw new Error("Saved Basic requires its actual selected-MSS census; legacy strengthened checkpoint bytes cannot size plain Basic owners.");
    }
    const recordedTier = String(metadata.config?.hardware_tier ?? "");
    const hardwareTier = ["micro", "personal", "gpu", "workstation"].includes(
      recordedTier
    )
      ? recordedTier as HardwareTier
      : undefined;
    const paths = [
      join(brainDirectory, "engine", "core.safetensors"),
      join(brainDirectory, "engine", "plasticity.safetensors")
    ];
    let tensors: ReadonlyMap<string, SavedTensorShape> = new Map();
    const memory = await nativeCheckpointMemory(paths, (inventory) => { tensors = inventory; });
    const modelContextGeometry = metadata.connected_regions === undefined ? undefined
      : await connectedResourceProfile(join(brainDirectory, "engine"), tensors);
    const total = memory.projectedCheckpointBytes;
    const hidden = Number(metadata.config?.d_model);
    const layers = Number(metadata.config?.n_layers);
    const items = Number(metadata.config?.working_memory_slots);
    let maximumNativeBufferBytes = 0, modelUpdateScratchBytes = 0;
    for (const [name, tensor] of tensors) if (/^(decoder|memory_bridge|idea_adapter|liquid|modalities|router)\./.test(name)) {
      maximumNativeBufferBytes = Math.max(maximumNativeBufferBytes, tensor.bytes);
      const packed = /(_packed_forward_weight|_packed_forward_bias|_packed_weights)$/.exec(name);
      if (packed) {
        const prefix = name.slice(0, -packed[1]!.length);
        const state = tensors.get(prefix + (packed[1] === "_packed_forward_bias" ? "_bias_connection_state" : "_connection_state"));
        const rows = tensor.shape[0]!, width = state?.shape[1] ?? tensor.shape[1]! * 4;
        if (state && (state.shape.length !== 2 || state.shape[0] !== rows || Math.ceil(width / 4) !== tensor.shape[1])) throw new Error("Saved native connection dimensions disagree with packed signs.");
        modelUpdateScratchBytes = Math.max(modelUpdateScratchBytes, packedLearningScratchBytes(rows, width));
      }
    }
    return {
      ...(total > 0 ? { modelBytes: total } : {}),
      runtimeMetadataReserveBytes: memory.runtimeMetadataReserveBytes,
      modelContextGeometry,
      maximumNativeBufferBytes,
      maximumPackedOwnerBytes: checkpointPackedOwnerMinimum(tensors),
      nonpackedControlBytes: checkpointNonpackedControls(tensors),
      modelUpdateScratchBytes,
      ...(hardwareTier ? { hardwareTier } : {}),
      ...(Number.isSafeInteger(hidden) && hidden > 0
        ? { modelHiddenSize: hidden }
        : {}),
      ...(Number.isSafeInteger(layers) && layers > 0
        ? { modelLayers: layers }
        : {}),
      ...(Number.isSafeInteger(items) && items > 0
        ? { workingMemoryItems: items, modelWorkspaceSlots: Math.max(8, Math.floor(items / 4)) }
        : {})
    };
  } catch (error) {
    if (metadataRead || (error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    return {};
  }
}

interface ResourcePlannerOptions {
  /** Explicit selection only; never inferred from hardware or RAM pressure. */
  architectureChoice?: ArchitectureChoice;
  newBasic?: { seed: number; liquidSteps: number; liquidMode: "cfc" | "ltc"; birthMaterials?: InitialLearningMaterialsSummary;
    pendingSpillOwnerId?: string };
  /** Private Main-issued actual selected MSS census, never renderer DATA. */
  basicSavedCensus?: BasicPersistedResourceCensus;
  /** Main-only explicit new design; never read from a renderer config/shape. */
  newStandardRegional?: { regions: number; revisits: number };
  retainedContextPools?: RetainedContextPool[];
  spillStorage?: AuthorizedSpillStorageSnapshot;
  allowStorageSpill?: boolean;
  hardwareTier?: PublicHardwareTier;
  modelBytes?: number;
  brainDirectory?: string;
  config?: BrainConfig;
  acceleratorAvailable?: boolean;
  modelContextLimitTokens?: number;
  modelHiddenSize?: number;
  modelLayers?: number;
  modelContextGeometry?: NativeContextGeometry;
  maximumNativeBufferBytes?: number;
  maximumPackedOwnerBytes?: number;
  nonpackedControlBytes?: number;
  modelUpdateScratchBytes?: number;
  modelWorkspaceSlots?: number;
  fixedWorkingMemoryItems?: number;
  minimumStoragePoolBytes?: number;
  admissionScope?: "capacity" | "existing-runtime";
  enforceContextFloor?: boolean;
  nativeSizingMode?: "ram-first" | "physical-capacity" | "balanced-measured";
  nativeComputeDevice?: string;
  nativePrimitiveWorkBudgetMicroseconds?: number;
}

/** Choice is an explicit architecture identity, never a hardware/RAM hint.
 * Missing choice preserves old callers; a saved legacy descriptor is not
 * silently upgraded to another architecture.
 */
function resolveArchitectureChoice(request: WorkingMemoryPlanRequest, options: ResourcePlannerOptions): ArchitectureChoice | undefined {
  const supplied = [request.architectureChoice, options.architectureChoice, options.config?.architectureChoice];
  for (const value of supplied) if (value !== undefined && !isArchitectureChoice(value)) {
    throw new Error("Invalid explicit architecture choice.");
  }
  const choices = new Set(supplied.filter((value): value is ArchitectureChoice => value !== undefined));
  if (choices.size > 1) throw new Error("Requested architecture choices conflict; resource settings cannot convert a brain.");
  const descriptor = options.config?.nativeArchitecture;
  const savedChoice = isMiniNativeFormatVersion(descriptor?.formatVersion) ? "mini"
    : descriptor?.formatVersion === 6 || descriptor?.formatVersion === 7 ? "basic" : descriptor?.formatVersion === 5 ? "standard"
    : descriptor?.formatVersion === 3 || descriptor?.formatVersion === 4 ? "ultra" : undefined;
  const explicit = choices.values().next().value as ArchitectureChoice | undefined;
  if (explicit && descriptor && explicit !== savedChoice
      || explicit && (request.brainId !== undefined || options.brainDirectory !== undefined) && explicit !== savedChoice) {
    throw new Error("The saved architecture cannot be changed by a resource-plan request.");
  }
  const selected = explicit ?? savedChoice ?? (options.newBasic ? "basic" : options.newStandardRegional ? "standard" : undefined);
  if (options.newBasic && selected !== "basic" || options.newStandardRegional && selected !== "standard") {
    throw new Error("New architecture sizing options conflict with the explicit selected architecture.");
  }
  return selected;
}

function sealFreshResourcePlan(plan: WorkingMemoryResourcePlan): WorkingMemoryResourcePlan {
  const descriptor = plan.nativeArchitecture;
  if (descriptor?.formatVersion === 6) {
    // This is still cold constructor DATA: adopt the context this exact plan
    // selected before any neural object is born. Later RCC keeps that born
    // geometry separately and never resizes learned owners to change context.
    const sealed = plan.context.selectedTokens < 8 && !plan.allowed ? descriptor
      : makeBasicNativeArchitecture({ ...descriptor.shape, maxSequenceLength: plan.context.selectedTokens },
      descriptor.hardwareTier, descriptor.sizing, descriptor.constructorPlan.nonModuleLearnedMemory.seed);
    const profile = plan.architecture;
    return { ...plan, nativeArchitecture: sealed,
      ...(profile?.format === "omni-ground-up-architecture-profile" && "architectureChoice" in profile && profile.architectureChoice === "basic"
        ? { architecture: { ...profile, nativeArchitecture: sealed } } : {}),
      ...(!basicArchitecturePublicReady() ? { allowed: false, blockers: plan.blockers.includes(BASIC_ARCHITECTURE_BLOCKER)
        ? plan.blockers : [...plan.blockers, BASIC_ARCHITECTURE_BLOCKER] } : {}) };
  }
  if (descriptor?.formatVersion === 5 && !standardArchitecturePublicReady()) {
    return { ...plan, allowed: false, blockers: [...plan.blockers,
      "New Standard is disabled by this app's availability policy."] };
  }
  return plan;
}

/** Internal main-only entry until the public tier/config guard is promoted. */
export interface UltraWorkingMemoryPlanRequest extends Omit<WorkingMemoryPlanRequest, "hardwareTier"> {
  hardwareTier: "ultra-workstation";
}
export interface UltraResourcePlannerOptions {
  /** An existing authenticated descriptor is preserved, never resized/resealed. */
  nativeArchitecture?: UltraNativeArchitectureDescriptor;
  acceleratorAvailable?: boolean;
  modelContextLimitTokens?: number;
  minimumStoragePoolBytes?: number;
  admissionScope?: "capacity" | "existing-runtime";
  enforceContextFloor?: boolean;
}
export interface UltraWorkingMemoryResourcePlan extends Omit<UltraPolicyResourcePlan, "hardwareTier" | "architecture" | "nativeArchitecture"> {
  hardwareTier: "ultra-workstation";
  architecture: UltraArchitectureProfile;
  nativeArchitecture: UltraNativeArchitectureDescriptor;
  /** Device operators alone do not qualify the complete native host. */
  runtimeQualificationIncomplete: boolean;
}
export type UltraConnectedResourcePlannerOptions = Pick<UltraResourcePlannerOptions, "acceleratorAvailable" | "modelContextLimitTokens" |
  "minimumStoragePoolBytes" | "admissionScope" | "enforceContextFloor"> & { sourceReadOptions?: WholeBrainCatalogReadOptions } & (
  { currentCensus: UltraPersistedResourceCensus; parents?: never; shape?: never } |
  { currentCensus?: never; parents: readonly UltraConnectedSizingParent[]; shape: NativeArchitectureShape }
);
export interface UltraConnectedWorkingMemoryResourcePlan extends Omit<UltraConnectedPolicyResourcePlan, "hardwareTier" | "architecture" | "nativeArchitecture"> {
  hardwareTier: "ultra-workstation";
  architecture: UltraConnectedArchitectureProfile;
  nativeArchitecture?: UltraNativeArchitectureDescriptor | UltraConnectedNativeArchitectureDescriptor;
  runtimeQualificationIncomplete: boolean;
}
type RuntimeDevicePlanIdentity = Pick<WorkingMemoryResourcePlan, "allowed" | "deviceResources">;
export interface SavedMiniPrimaryKvReview {
  readonly brainId: string;
  readonly brainDirectory: string;
  readonly filesystemDeviceId: string;
  readonly engineDirectoryInode: string;
  readonly selectedRootSha256: string;
  readonly nativeArchitectureSha256: string;
  readonly contextTokens: number;
  readonly coldPageBudgetBytes: number;
  readonly primaryStoragePoolBytes: number;
  readonly selectedStoragePolicySha256?: string;
  readonly trainingSpill?: MiniTrainingSpillPlan;
}

const selectedMiniStoragePolicySha256 = (settings: DeviceResourceSettings) => createHash("sha256").update(canonicalBasicData({
  allocations: settings.allocations.filter(row => row.deviceId.startsWith("storage:"))
    .map(row => ({ signature: spillSelectionSignature(row), autoIncrease: row.autoIncrease })),
  allowStorageSpill: settings.allowStorageSpill, autoIncreaseStorage: settings.autoIncreaseStorage,
  storageDirectories: settings.storageDirectories
})).digest("hex");

function miniSelectedDriveFits(snapshot: AuthorizedSpillStorageSnapshot, checkpoint: number, pool: number, cold: number) {
  const capacity = authorizedSpillCapacity(snapshot, { selectedPoolBytes: pool, primaryRequiredBytes: checkpoint });
  return Number.isSafeInteger(cold) && cold >= 0 && BigInt(checkpoint) + BigInt(cold) <= BigInt(pool) && capacity.currentlyAvailableBytes >= cold;
}

const miniSelectedVolumeIdentity = (snapshot: AuthorizedSpillStorageSnapshot) => JSON.stringify(snapshot.groups
  .map(group => [group.physicalGroup, group.primaryVolume, group.allocationUnitBytes] as const).sort(([left], [right]) => left.localeCompare(right)));

function miniBuildSelectedDriveFits(plan: WorkingMemoryResourcePlan, storage: AuthorizedSpillStorageSnapshot) {
  const cold = (plan.context.evidence.contextOffloadBudgetBytes ?? 0) + plan.offload.modelOffloadScratchBytes;
  return miniSelectedDriveFits(storage, Math.max(0, plan.resources.requiredStoragePoolBytes - cold), plan.resources.sharedStoragePoolBytes, cold);
}

export class ResourcePlanner {
  readonly root: string;
  private readonly dependencies: ResourcePlannerDependencies;
  private readonly runtimeDevicePlans = new WeakMap<RuntimeDevicePlanIdentity, {
    signature: string; declarations: readonly RuntimeDeviceDeclaration[];
  }>();
  private readonly savedMiniConnectedPlans = new WeakMap<WorkingMemoryResourcePlan, {
    proof: SavedMiniConnectedRuntimePlan; storagePoolBytes: number;
  }>();
  private readonly savedSoloMiniProjectionPlans = new WeakMap<WorkingMemoryResourcePlan, string>();
  private miniProjectionTopology?: DeviceResourceTopology;
  private miniProjectionDiscovery?: Promise<void>;
  private miniProjectionDiscoveryAttempt = Number.NEGATIVE_INFINITY;
  private readonly savedMiniPrimaryKvPlans = new WeakMap<WorkingMemoryResourcePlan, SavedMiniPrimaryKvReview>();
  private readonly savedMiniStoragePlans = new WeakMap<WorkingMemoryResourcePlan, { settings: DeviceResourceSettings;
    physicalGroups: string; checkpointBytes: number; primaryColdBytes: number }>();
  private readonly miniTrainingSpillPlans = new WeakMap<WorkingMemoryResourcePlan, MiniTrainingSpillPlan>();

  /** Main-process selection only; copied report JSON never acquires this grant. */
  requireMiniTrainingSpillPlan(plan: WorkingMemoryResourcePlan): MiniTrainingSpillPlan | undefined {
    if (!plan.allowed) throw new Error("A blocked Mini review cannot authorize training spill.");
    return this.miniTrainingSpillPlans.get(plan);
  }

  private selectedMiniTrainingSpill(plan: WorkingMemoryResourcePlan, estimate?: MiniTrainingSpillPlan): MiniTrainingSpillPlan | undefined {
    // This private caller owns both the census and calculator result. Carry
    // its exact selected scratch law instead of re-deriving a second RAM fit
    // predicate that can drift from planWorkingMemoryCandidate.
    return estimate && plan.offload.modelOffloadScratchBytes ===
      estimate.modelStorageBytes + estimate.privateStorageBytes + estimate.activationStorageBytes ? estimate : undefined;
  }

  /** Only the exact plan measured in this main process can issue device grants. */
  runtimeDeviceDeclarations(plan: RuntimeDevicePlanIdentity): readonly RuntimeDeviceDeclaration[] {
    if (!plan.allowed) throw new Error("A blocked runtime plan cannot authorize accelerator allocations.");
    if (plan.deviceResources === undefined) return [];
    const owned = this.runtimeDevicePlans.get(plan);
    if (!owned || owned.signature !== JSON.stringify(plan.deviceResources)) {
      throw new Error("Accelerator selection requires its unchanged main-measured runtime plan.");
    }
    return owned.declarations.map(entry => ({ ...entry }));
  }

  /** Mini's canonical CPU payer uses the same Main RAM admission as other
   * runtimes. A transient projection preference is not a device declaration. */
  private issueMiniRamPlan<T extends WorkingMemoryResourcePlan>(plan: T, resources: ResourceSnapshot,
    ram: DeviceResourceSettings["allocations"][number] | undefined, storage?: AuthorizedSpillStorageSnapshot,
    trainingSpill?: MiniTrainingSpillPlan): T {
    const selectedTraining = this.selectedMiniTrainingSpill(plan, trainingSpill);
    if (!storage && (ram?.enabled !== true || !ram.autoIncrease)) {
      if (selectedTraining) this.miniTrainingSpillPlans.set(plan, selectedTraining);
      return plan;
    }
    const { systemRamBudgetBytes, systemRamBaselineBudgetBytes, safeRamPoolBytes, systemRamPlannedDemandBytes } = plan.resources;
    const selected = planDeviceResources({ format: "omni-device-resource-topology", version: 1,
      measuredAt: plan.offload.benchmark.measuredAt, platform: process.platform, architecture: process.arch,
      measurementRequested: false, neuralModelConstructed: false, warnings: [], links: [],
      devices: [{ id: "ram:system", label: "System RAM", kind: "ram", backend: "cpu", executionDevice: "cpu", memoryGroupId: "ram:system",
        totalBytes: resources.totalMemoryBytes, availableBytes: resources.availableMemoryBytes,
        allocatedBytes: null, reservedBytes: null, nativeComputeSupported: true, unifiedMemory: false }] },
    { version: 1, allocations: ram ? [ram] : [], allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: [] }, {
      modelBytes: plan.resources.modelBytes, fixedRuntimeBytes: plan.resources.runtimeOverheadBytes,
      contextBytesPerToken: plan.context.evidence.estimatedKvActivationBytesPerToken, requestedContextTokens: plan.context.selectedTokens,
      systemRamBudgetBytes: systemRamBaselineBudgetBytes ?? systemRamBudgetBytes, systemRamMaximumBytes: safeRamPoolBytes,
      diskReserveBytes: plan.resources.mandatoryFreeDiskBytes,
      ...(systemRamPlannedDemandBytes === undefined ? {} : { deviceDemandBytes: { "ram:system": systemRamPlannedDemandBytes } })
    });
    // The exact Mini estimate, not the generic device projection, decides
    // whether the context fits. Dedicated accelerators are admitted at use.
    selected.admittedContextMaximumTokens = plan.context.maximumTokens;
    selected.projectedContextMaximumTokens = plan.context.maximumTokens;
    selected.automaticContextTokens = Math.min(plan.context.maximumTokens, plan.context.autoTokens);
    selected.blockers = [...selected.executionBlockers];
    selected.fits = plan.allowed && !selected.executionBlockers.length;
    if (storage) selected.appliedStorage = { largestSharedPoolBytes: Math.max(storage.largestSharedPoolBytes, plan.resources.sharedStoragePoolBytes),
      chargedBytes: storage.sharedUsedBytes, pendingBytes: storage.sharedPendingBytes,
      groups: storage.groups.map(group => ({ memoryGroupId: group.physicalGroup, ceilingBytes: group.ceilingBytes,
        availableAfterReserveBytes: group.availableBytes, chargedBytes: group.allocatedBytes,
        pendingBytes: group.pendingBytes, unmaterializedPromiseBytes: group.unmaterializedPromiseBytes })) };
    const issued = { ...plan, deviceResources: selected, allowed: selected.fits,
      blockers: [...plan.blockers, ...selected.executionBlockers] };
    this.runtimeDevicePlans.set(issued, { signature: JSON.stringify(selected), declarations: [] });
    if (selectedTraining) this.miniTrainingSpillPlans.set(issued, selectedTraining);
    return issued;
  }

  constructor(root: string, dependencies: ResourcePlannerDependencies = {}) {
    this.root = resolve(root);
    this.dependencies = dependencies;
  }

  private async resources(directory = this.root): Promise<ResourceSnapshot> {
    return this.dependencies.readResources
      ? this.dependencies.readResources()
      : defaultResourceSnapshot(directory);
  }

  private async benchmark(): Promise<StorageBenchmark> {
    const now = this.dependencies.now?.() ?? new Date();
    return this.dependencies.benchmark
      ? this.dependencies.benchmark()
      : boundedStorageBenchmark(this.root, now);
  }

  private async miniSelectedStorage(settings: DeviceResourceSettings,
    scope: { brainId: string } | { selectionId: string }): Promise<AuthorizedSpillStorageSnapshot> {
    if (!this.dependencies.deviceTopology || !this.dependencies.spillCapacity)
      throw new Error("Mini's configured drives await local spill authorization and volume discovery.");
    const topology = await this.dependencies.deviceTopology(settings);
    return this.dependencies.spillCapacity(settings, topology, scope);
  }

  /** Same desktop CPU/primary-volume measurement for saved Load and the
   * owned, unpublished Mini merge stage. It does not review or issue policy. */
  async measureMiniPrimaryVolume(directory: string, filesystemDeviceId: string): Promise<MiniConnectedRccMeasurement> {
    const root = await realpath(this.root), selectedPath = await realpath(directory), path = relative(root, selectedPath);
    const before = await stat(this.root, { bigint: true }), selected = await lstat(directory, { bigint: true });
    if (!path || path === ".." || path.startsWith(`..${sep}`) || isAbsolute(path) ||
        !before.isDirectory() || !selected.isDirectory() || String(before.dev) !== filesystemDeviceId || selected.dev !== before.dev) {
      throw new Error("Connected Mini needs the actual selected primary engine volume of this repository.");
    }
    const benchmark = await this.benchmark(), resources = await this.resources(directory);
    const after = await stat(this.root, { bigint: true }), current = await lstat(directory, { bigint: true });
    if (after.dev !== before.dev || after.ino !== before.ino || current.dev !== selected.dev || current.ino !== selected.ino ||
        await realpath(directory) !== selectedPath || benchmark.volumeId !== filesystemDeviceId) {
      throw new Error("Connected Mini measurements need the exact selected primary engine volume.");
    }
    return { filesystemDeviceId, resources, benchmark };
  }

  /** Private fit review, not a Load or spill grant. Main must hand the same
   * selection to its Worker under current owner/volume custody before use. */
  async planSavedMiniPrimaryKv(request: WorkingMemoryPlanRequest, options: ResourcePlannerOptions): Promise<WorkingMemoryRccPlan> {
    const { config, brainDirectory } = options;
    if (!request.brainId || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(request.brainId) ||
        !brainDirectory || resolve(brainDirectory) !== join(this.root, request.brainId) ||
        options.admissionScope !== "existing-runtime" || config?.architectureChoice !== "mini" ||
        config.nativeArchitecture?.formatVersion !== 8 || config.deviceResources?.allowStorageSpill !== true) {
      throw new Error("Mini spill review needs the exact saved solo Mini and its existing storage permission.");
    }
    const directory = join(brainDirectory, "engine");
    const before = await lstat(directory, { bigint: true });
    const placement = await this.measureMiniPrimaryVolume(directory, String(before.dev));
    const rawSettings = request.deviceResources ?? config.deviceResources;
    const settings = rawSettings === undefined ? undefined : validateDeviceResourceSettings(rawSettings);
    const storage = settings?.allowStorageSpill && settings.storageDirectories.length
      ? await this.miniSelectedStorage(settings, { brainId: request.brainId }) : undefined;
    // A cold Load prices the existing physical pool, even if Settings
    // originally chose it automatically. The review cannot resize that pool.
    const exactLoad = request.mode === "manual";
    const priced = await this.planSavedMini(exactLoad ? { ...request, storagePoolMode: "manual",
      storagePoolBytes: String(config.storagePoolBytes) } : request, options, placement, storage);
    const plan = exactLoad ? { ...priced, resources: { ...priced.resources, storagePoolMode: config.storagePoolMode } } : priced;
    const trainingSpill = this.miniTrainingSpillPlans.get(priced);
    if (trainingSpill) this.miniTrainingSpillPlans.set(plan, trainingSpill);
    const devices = this.runtimeDevicePlans.get(priced);
    if (exactLoad && devices) this.runtimeDevicePlans.set(plan, devices);
    const after = await lstat(directory, { bigint: true });
    if (!after.isDirectory() || before.dev !== after.dev || before.ino !== after.ino ||
        await realpath(directory) !== join(await realpath(this.root), request.brainId, "engine"))
      throw new Error("Primary Mini KV review lost its original engine volume.");
    const coldPageBudgetBytes = plan.context.evidence.contextOffloadBudgetBytes ?? 0;
    if (plan.allowed && plan.savedMini && plan.nativeArchitecture?.formatVersion === 8) {
      this.savedMiniPrimaryKvPlans.set(plan, Object.freeze({
        brainId: request.brainId, brainDirectory, filesystemDeviceId: placement.filesystemDeviceId, engineDirectoryInode: String(after.ino),
        selectedRootSha256: plan.savedMini.metadataSha256, nativeArchitectureSha256: plan.nativeArchitecture.sha256,
        contextTokens: plan.context.selectedTokens, coldPageBudgetBytes, primaryStoragePoolBytes: plan.resources.sharedStoragePoolBytes,
        ...(trainingSpill ? { trainingSpill } : {}),
        ...(storage ? { selectedStoragePolicySha256: selectedMiniStoragePolicySha256(settings!) } : {})
      }));
      if (storage) this.savedMiniStoragePlans.set(plan, { settings: settings!,
        physicalGroups: miniSelectedVolumeIdentity(storage), checkpointBytes: plan.diskSpace.checkpointBytes,
        primaryColdBytes: plan.diskSpace.maximumWorkingMemorySpillBytes });
    }
    return plan;
  }

  /** Check proof identity and the same selected bytes before a separate
   * Main/Worker lease handoff. No reservation or activation happens here. */
  async requireSavedMiniPrimaryKvReview(plan: WorkingMemoryResourcePlan): Promise<SavedMiniPrimaryKvReview> {
    const review = this.savedMiniPrimaryKvPlans.get(plan);
    const storage = this.savedMiniStoragePlans.get(plan);
    const trainingBytes = review?.trainingSpill ? review.trainingSpill.modelStorageBytes + review.trainingSpill.privateStorageBytes + review.trainingSpill.activationStorageBytes : 0;
    if (!review || !plan.allowed || review.coldPageBudgetBytes > 0 && plan.mode !== "extended" || plan.nativeArchitecture?.sha256 !== review.nativeArchitectureSha256 ||
        plan.context.selectedTokens !== review.contextTokens || plan.context.evidence.contextOffloadBudgetBytes !== review.coldPageBudgetBytes ||
        !storage && plan.diskSpace.maximumWorkingMemorySpillBytes !== review.coldPageBudgetBytes + trainingBytes ||
        plan.resources.sharedStoragePoolBytes !== review.primaryStoragePoolBytes)
      throw new Error("Primary Mini KV needs the unchanged original Main review.");
    if (storage) {
      if (storage.checkpointBytes !== plan.diskSpace.checkpointBytes || storage.primaryColdBytes !== plan.diskSpace.maximumWorkingMemorySpillBytes)
        throw new Error("Mini configured KV needs the unchanged original checkpoint estimate.");
      const current = await this.miniSelectedStorage(storage.settings, { brainId: review.brainId });
      if (storage.physicalGroups !== miniSelectedVolumeIdentity(current) ||
          (review.coldPageBudgetBytes + trainingBytes > 0 &&
            !miniSelectedDriveFits(current, storage.checkpointBytes, review.primaryStoragePoolBytes, review.coldPageBudgetBytes + trainingBytes)))
        throw new Error("Mini's selected spill volumes or remaining capacity changed before Load.");
    }
    const directory = join(review.brainDirectory, "engine");
    const requireVolume = async () => {
      const current = await lstat(directory, { bigint: true });
      if (!current.isDirectory() || String(current.dev) !== review.filesystemDeviceId || String(current.ino) !== review.engineDirectoryInode ||
          await realpath(directory) !== join(await realpath(this.root), review.brainId, "engine"))
        throw new Error("Primary Mini KV review lost its original engine volume.");
    };
    await requireVolume();
    const selected = await readSavedMiniRuntimeShape(review.brainDirectory, review.brainId);
    if (selected.metadataSha256 !== review.selectedRootSha256 || selected.descriptor.sha256 !== review.nativeArchitectureSha256)
      throw new Error("Primary Mini KV selected Root changed since the fit review.");
    await requireVolume();
    return review;
  }

  /** Main-only, existing connected Load. Return the original native evidence
   * and RCC identity; ordinary sizing/settings and Build never use this path. */
  async planSavedMiniConnectedRuntime(brainDirectory: string, brainId: string, config: BrainConfig,
    options?: WholeBrainCatalogReadOptions & { resumeCheckpointId?: string; coldResourcePreview?: true }): Promise<SavedMiniConnectedRuntimePlan> {
    const descriptor = config.nativeArchitecture;
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(brainId) || resolve(brainDirectory) !== join(this.root, brainId) ||
        !descriptor || descriptor.formatVersion !== 9 || descriptor.graphId !== brainId ||
        descriptor.architectureChoice !== "mini" || config.architectureChoice !== "mini" ||
        ["native_architecture", "architecture_choice", "config"].some(key => Object.hasOwn(config, key))) {
      throw new Error("Saved Connected Mini planning needs the exact repository owner and format-9 configuration.");
    }
    const { sha256, ...body } = descriptor;
    if (sha256 !== createHash("sha256").update(canonicalBasicData(body), "utf8").digest("hex")) {
      throw new Error("Saved Connected Mini application descriptor differs from its exact sealed architecture.");
    }
    if (!["auto", "manual"].includes(config.workingMemoryMode) || config.extendedWorkingMemory ||
        config.memoryOffloadBytes !== 0 || (config.contextOffloadBudgetBytes ?? 0) !== 0) {
      throw new Error("Saved Connected Mini needs its fixed resident context on the CPU without alternate spill capacity.");
    }
    const { storagePoolBytes, storagePoolMode, systemRamMode, systemRamSharePercent, contextWindowTokens, workingMemorySlots } = config;
    const deviceResources = config.deviceResources === undefined ? undefined : validateDeviceResourceSettings(config.deviceResources);
    if (!Number.isSafeInteger(storagePoolBytes) || storagePoolBytes <= 0) {
      throw new Error("Saved Connected Mini needs its existing positive storage pool.");
    }
    const { planSavedMiniConnectedRuntime: review } = await import("./miniConnectedRuntimePlan");
    const proof = await review(brainDirectory, brainId, { executionDevice: "cpu", deviceResources,
      systemRamMode, systemRamSharePercent, storagePoolMode, storagePoolBytes },
    async target => {
      // The saved-region scope has been validated by this point. Start the
      // existing no-transfer discovery during preflight, not on the Chat wire
      // that would necessarily miss the first cold observation. Neither the
      // CPU fit nor Load waits on or takes authority from this observation.
      const regional = deviceResources?.regionalExecution;
      const device = regional?.enabled ? regional.routes[0]?.deviceId : undefined;
      if (!options?.coldResourcePreview && !options?.resumeCheckpointId &&
          (device === "mps:0" && process.platform === "darwin" && ["arm64", "x64"].includes(process.arch) ||
           isMiniVulkanProjectionDevice(device) && (process.platform === "linux" || process.platform === "win32"))) {
        this.observedMiniProjectionTopology(options?.signal);
      }
      const primary = await this.measureMiniPrimaryVolume(target.engineDirectory, target.filesystemDeviceId);
      if (!deviceResources?.allowStorageSpill || !deviceResources.storageDirectories.length) return primary;
      const requireCurrent = () => this.miniSelectedStorage(deviceResources, { brainId });
      return { ...primary, selectedStorage: { snapshot: await requireCurrent(), requireCurrent } };
    }, options);
    if (proof.architectureSha256 !== sha256 || proof.rcc.hardwareTier !== body.hardwareTier) {
      throw new Error("Saved Connected Mini Root differs from its exact application architecture.");
    }
    if (proof.contextTokens !== contextWindowTokens || proof.workingMemoryItems !== workingMemorySlots) {
      throw new Error("Saved Connected Mini context and working-memory geometry must match its selected native state.");
    }
    const disk = proof.rcc.diskSpace;
    const cold = proof.kvPlacement || proof.trainingSpill
      ? (proof.kvPlacement?.regions.reduce((total, region) => total + BigInt(region.scratchBytes), 0n) ?? 0n) +
        (proof.trainingSpill ? BigInt(proof.trainingSpill.modelStorageBytes) + BigInt(proof.trainingSpill.privateStorageBytes) +
          BigInt(proof.trainingSpill.activationStorageBytes) : 0n)
      : BigInt(disk.maximumWorkingMemorySpillBytes);
    const operationBytes = [disk.modelBytes, disk.checkpointBytes,
      disk.futureGrowthBytes, disk.operationWriteBytes].reduce((sum, bytes) => sum + BigInt(bytes), 0n);
    if (!options?.coldResourcePreview && operationBytes + cold > BigInt(storagePoolBytes)) {
      throw new Error("Saved Connected Mini storage pool cannot cover this Load; review its saved allocation explicitly.");
    }
    if (!options?.coldResourcePreview) this.savedMiniConnectedPlans.set(proof.rcc, { proof, storagePoolBytes });
    return proof;
  }

  /** Preserve the normal registry criteria and the original CPU-only RCC
   * capability. Only a real saved connected review adds its verified floor. */
  runtimeRamAdmissionForPlan(plan: WorkingMemoryResourcePlan, storagePoolBytes: number): ReturnType<typeof runtimeRamAdmission> {
    const connected = this.savedMiniConnectedPlans.get(plan);
    if (!connected) return runtimeRamAdmission(plan);
    if (!plan.allowed || !connected.proof.eligible) throw new Error("A blocked Connected Mini plan cannot authorize Load.");
    if (connected.storagePoolBytes !== storagePoolBytes) throw new Error("Connected Mini Load requires its exact saved storage pool.");
    const admission = connectedMiniRuntimeRamAdmission(connected.proof);
    if (admission.minimumBytes > admission.maximumBytes) throw new Error("Connected Mini Load cannot fit its reviewed CPU RAM ceiling.");
    return admission;
  }

  /** Optional Metal workspace only. Arithmetic and speed still
   * have to qualify in the original loaded worker; CPU placement is unchanged. */
  async reviewMiniMetalChat(plan: WorkingMemoryResourcePlan, config: BrainConfig, ramCeiling: number,
    signal?: AbortSignal, resume?: Readonly<{ checkpointId: string; rootSha256: string; manifestSha256: string }>): Promise<RuntimeDeviceDeclaration | undefined> {
    const saved = this.savedMiniConnectedPlans.get(plan)?.proof;
    const native = config.nativeArchitecture, solo = this.savedSoloMiniProjectionPlans.get(plan);
    const connected = native?.formatVersion === 9 && this.matchesConnectedMiniProjectionSelection(saved, resume) && native.sha256 === saved.architectureSha256;
    const soloFit = !resume && native?.formatVersion === 8 && solo === native.sha256 && plan.allowed;
    if (saved?.cudaProjectionCohort || process.platform !== "darwin" || !["arm64", "x64"].includes(process.arch) || (!connected && !soloFit) ||
        !Number.isSafeInteger(ramCeiling) || ramCeiling < (saved?.requiredCurrentRamBytes ?? runtimeRamAdmission(plan).minimumBytes) ||
        !this.dependencies.connectedMiniProjectionTopology) return undefined;
    const prepared = connected ? prepareMiniRegionalProjectionPreferences(config.deviceResources, saved.regionalProjection, saved.regions.length)
      : { settings: config.deviceResources, scope: undefined };
    if (!prepared || prepared.scope && prepared.scope.deviceId !== "mps:0") return undefined;
    const settings = prepared.settings ? validateDeviceResourceSettings(prepared.settings) : {
      version: 1 as const, allocations: [], allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: []
    };
    const preference = settings.allocations.find(row => row.deviceId === "mps:0");
    if (preference?.enabled === false) return undefined;
    const topology = this.observedMiniProjectionTopology(signal);
    if (!topology || topology.neuralModelConstructed !== false || topology.measurementRequested || topology.platform.toLowerCase() !== "darwin") return undefined;
    if (process.arch === "x64") {
      const device = planNativeIntelMiniMetalChatDevice(settings, topology, ramCeiling, plan.resources.availableSafeRamBytes);
      return device && miniRegionalProjectionMatchesDevice(prepared.scope, device) ? device : undefined;
    }
    if (!["arm64", "aarch64"].includes(topology.architecture.toLowerCase())) return undefined;
    const candidates = topology.devices.filter(row => row.id === "mps:0" && row.memoryGroupId === "ram:system" &&
      row.unifiedMemory === true && row.backend === "mps" && row.executionDevice === "mps" && deviceTensorTransportSupported(row));
    if (candidates.length !== 1) return undefined;
    const device = candidates[0]!;
    const physical = Math.min(device.totalBytes ?? Number.MAX_SAFE_INTEGER, device.recommendedLimitBytes ?? Number.MAX_SAFE_INTEGER,
      device.availableBytes as number, plan.resources.availableSafeRamBytes);
    const permitted = preference?.mode === "manual" ? Math.floor(physical * preference.percent / 100) : physical;
    const ceilingBytes = Math.min(ramCeiling, permitted);
    // No need to publish a device row that cannot even cover the existing
    // cold native-module allowance. The Worker independently admits all work.
    if (!Number.isSafeInteger(ceilingBytes) || ceilingBytes <= 64 * MIB) return undefined;
    return Object.freeze({ deviceId: "mps:0", executionDevice: "mps", memoryGroupId: "ram:system", sharedWithRam: true, ceilingBytes });
  }

  /** Read-only borrowed projection workspace, never a revised CPU plan. */
  reviewMiniOptionalProjection(plan: WorkingMemoryResourcePlan, config: BrainConfig, ramCeiling: number,
    signal?: AbortSignal, resume?: Readonly<{ checkpointId: string; rootSha256: string; manifestSha256: string }>): RuntimeDeviceDeclaration | undefined {
    const saved = this.savedMiniConnectedPlans.get(plan)?.proof, native = config.nativeArchitecture;
    const connected = native?.formatVersion === 9 && this.matchesConnectedMiniProjectionSelection(saved, resume) && native.sha256 === saved.architectureSha256;
    const solo = !resume && native?.formatVersion === 8 && plan.allowed && this.savedSoloMiniProjectionPlans.get(plan) === native.sha256;
    if (saved?.cudaProjectionCohort || (!connected && !solo) || !Number.isSafeInteger(ramCeiling) ||
        ramCeiling < (saved?.requiredCurrentRamBytes ?? runtimeRamAdmission(plan).minimumBytes)) return undefined;
    const prepared = connected ? prepareMiniRegionalProjectionPreferences(config.deviceResources, saved.regionalProjection, saved.regions.length)
      : { settings: config.deviceResources, scope: undefined };
    if (!prepared) return undefined;
    const topology = this.observedMiniProjectionTopology(signal);
    const device = topology ? planMiniOptionalProjection(topology, prepared.settings, ramCeiling) ??
      planMiniVulkanProjection(topology, prepared.settings, ramCeiling) : undefined;
    return device && miniRegionalProjectionMatchesDevice(prepared.scope, device) ? device : undefined;
  }

  async reviewConnectedMiniCudaChat(plan: WorkingMemoryResourcePlan, config: BrainConfig, ramCeiling: number,
    signal?: AbortSignal, resume?: Readonly<{ checkpointId: string; rootSha256: string; manifestSha256: string }>): Promise<RuntimeDeviceDeclaration | undefined> {
    const saved = this.savedMiniConnectedPlans.get(plan)?.proof;
    if (saved?.cudaProjectionCohort || (process.platform !== "linux" && process.platform !== "win32") || !this.matchesConnectedMiniProjectionSelection(saved, resume) ||
        config.nativeArchitecture?.formatVersion !== 9 || config.nativeArchitecture.sha256 !== saved.architectureSha256 ||
        !Number.isSafeInteger(ramCeiling) || ramCeiling < saved.requiredCurrentRamBytes) return undefined;
    const prepared = prepareMiniRegionalProjectionPreferences(config.deviceResources, saved.regionalProjection, saved.regions.length);
    if (!prepared) return undefined;
    const device = this.reviewMiniCudaTopology(prepared.settings, ramCeiling, signal);
    return device && miniRegionalProjectionMatchesDevice(prepared.scope, device) ? device : undefined;
  }

  /** Price surviving saved scopes against one no-transfer device observation. */
  reviewConnectedMiniCudaChatCohort(plan: WorkingMemoryResourcePlan, config: BrainConfig, ramCeiling: number,
    signal?: AbortSignal, resume?: Readonly<{ checkpointId: string; rootSha256: string; manifestSha256: string }>) {
    const saved = this.savedMiniConnectedPlans.get(plan)?.proof;
    if (!this.matchesConnectedMiniProjectionSelection(saved, resume) || !saved.cudaProjectionCohort ||
        config.nativeArchitecture?.formatVersion !== 9 ||
        config.nativeArchitecture.sha256 !== saved.architectureSha256 || !Number.isSafeInteger(ramCeiling) || ramCeiling < saved.requiredCurrentRamBytes ||
        (process.platform !== "linux" && process.platform !== "win32")) return undefined;
    const topology = this.observedMiniProjectionTopology(signal);
    if (!topology || !matchesMiniCudaCatalogHost(topology, process.platform, process.arch)) return undefined;
    return reviewMiniRegionalCudaProjectionCohort(config.deviceResources, saved.cudaProjectionCohort, saved.regions.length, topology, ramCeiling);
  }

  private matchesConnectedMiniProjectionSelection(saved: SavedMiniConnectedRuntimePlan | undefined,
    resume: Readonly<{ checkpointId: string; rootSha256: string; manifestSha256: string }> | undefined): saved is SavedMiniConnectedRuntimePlan {
    return !!saved?.eligible && (!resume ? saved.resume === undefined : saved.selectedRootSha256 === resume.rootSha256 &&
      saved.resume?.checkpointId === resume.checkpointId && saved.resume.manifestSha256 === resume.manifestSha256);
  }

  async reviewSoloMiniCudaChat(plan: WorkingMemoryResourcePlan, config: BrainConfig, ramCeiling: number,
    signal?: AbortSignal): Promise<RuntimeDeviceDeclaration | undefined> {
    const native = config.nativeArchitecture;
    if ((process.platform !== "linux" && process.platform !== "win32") || !["x64", "arm64"].includes(process.arch) || !plan.allowed ||
        native?.formatVersion !== 8 || this.savedSoloMiniProjectionPlans.get(plan) !== native.sha256 ||
        !Number.isSafeInteger(ramCeiling) || ramCeiling < runtimeRamAdmission(plan).minimumBytes) return undefined;
    return this.reviewMiniCudaTopology(config.deviceResources, ramCeiling, signal);
  }

  private reviewMiniCudaTopology(settings: DeviceResourceSettings | undefined, ramCeiling: number, signal?: AbortSignal): RuntimeDeviceDeclaration | undefined {
    const topology = this.observedMiniProjectionTopology(signal);
    if (!topology || !matchesMiniCudaCatalogHost(topology, process.platform, process.arch)) return undefined;
    return planMiniCudaChatDevice(topology, settings, ramCeiling);
  }

  /** Price only optional operation scratch. Do not expand model or context
   * capacity, and never wait behind a slow or unavailable discovery worker. */
  async reviewTorchCudaOperations(plan: WorkingMemoryResourcePlan, config: BrainConfig): Promise<readonly RuntimeDeviceDeclaration[]> {
    if (!plan.allowed || !["win32", "linux"].includes(process.platform) || !this.dependencies.connectedMiniProjectionTopology)
      return [];
    const mini = config.nativeArchitecture?.formatVersion === 8 || config.nativeArchitecture?.formatVersion === 9;
    if (!mini && (config.deviceResources || plan.deviceResources)) return [];
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      let topology = this.observedMiniProjectionTopology();
      if (!topology && this.miniProjectionDiscovery) {
        await Promise.race([this.miniProjectionDiscovery, new Promise<void>(resolve => { timer = setTimeout(resolve, 2000); })]);
        topology = this.observedMiniProjectionTopology();
      }
      if (!topology || !matchesMiniCudaCatalogHost(topology, process.platform, process.arch)) return [];
      return planTorchCudaOperations(topology, plan.resources.systemRamBudgetBytes, mini, config.deviceResources);
    } catch { return []; }
    finally { if (timer !== undefined) clearTimeout(timer); }
  }

  private observedMiniProjectionTopology(signal?: AbortSignal): DeviceResourceTopology | undefined {
    const discover = this.dependencies.connectedMiniProjectionTopology;
    if (!discover) return undefined;
    signal?.throwIfAborted();
    const now = (this.dependencies.now?.() ?? new Date()).getTime();
    const topology = this.miniProjectionTopology, when = Date.parse(topology?.measuredAt ?? "");
    if (!topology || !Number.isFinite(when) || when > now + 1000 || now - when > 60_000) {
      // Never park the live Chat wire behind hardware discovery. A subsequent
      // eligible request can consume this no-model, no-transfer-probe observation.
      if (!this.miniProjectionDiscovery && now - this.miniProjectionDiscoveryAttempt >= 15_000) {
        this.miniProjectionDiscoveryAttempt = now;
        this.miniProjectionDiscovery = Promise.resolve().then(discover)
          .then(value => { this.miniProjectionTopology = value; }, () => { this.miniProjectionTopology = undefined; })
          .finally(() => { this.miniProjectionDiscovery = undefined; });
      }
      return undefined;
    }
    return topology;
  }

  async measureNativeCompute(request: NativeComputeMeasurementRequest): Promise<NativeProjectionComputeProfile | undefined> {
    try {
      const profile = await this.dependencies.measurementCollector?.(request);
      return profile ? validateNativeProjectionComputeProfile(profile) : undefined;
    } catch {
      return undefined;
    }
  }

  /** Select a reviewed RAM ceiling without constructing a hypothetical model.
   * Connected merges use this before native allocation; it is not a fit proof.
   */
  async reviewedRamEnvelope(config: BrainConfig, hardwareTier?: PublicHardwareTier): Promise<{
    systemRamBudgetBytes: number; systemRamMode: "auto" | "manual"; systemRamSharePercent: number;
    totalMemoryBytes: number; ramReserveBytes: number; safeRamPoolBytes: number; availableSafeRamBytes: number;
    hardwareTier: PublicHardwareTier; modelFitEvaluated: false;
  }> {
    const resources = await this.resources();
    if (!Number.isSafeInteger(resources.totalMemoryBytes) || resources.totalMemoryBytes <= 0
      || !Number.isSafeInteger(resources.availableMemoryBytes) || resources.availableMemoryBytes < 0) throw new Error("RAM capacity measurement is unavailable.");
    const tier = hardwareTier ?? config.nativeArchitecture?.hardwareTier ?? tierForConfig(config);
    if (tier !== "ultra-workstation" && !(tier in CONTEXT_FLOOR_TOKENS_BY_TIER)) throw new Error("Invalid reviewed hardware tier.");
    const selected = config.deviceResources === undefined ? undefined : validateDeviceResourceSettings(config.deviceResources);
    const ram = selected?.allocations.find((entry) => entry.deviceId === "ram:system");
    const mode = ram?.mode ?? config.systemRamMode;
    if (mode !== "auto" && mode !== "manual") throw new Error("Invalid reviewed RAM mode.");
    const manual = ram?.percent ?? config.systemRamSharePercent;
    if (mode === "manual" && (!Number.isFinite(manual) || manual < 30 || manual > 100)) throw new Error("Reviewed RAM share must be 30–100 percent.");
    const speed = roundedStorageBytesPerSecond(config.storageBytesPerSecond);
    const auto = automaticSystemRamSharePercent(resources.totalMemoryBytes, speed);
    const share = mode === "manual" ? manual : auto;
    const reserve = adaptiveRamReserve(resources.totalMemoryBytes);
    const safe = Math.max(0, resources.totalMemoryBytes - reserve);
    return { systemRamBudgetBytes: Math.floor(safe * share / 100), systemRamMode: mode, systemRamSharePercent: share,
      totalMemoryBytes: resources.totalMemoryBytes, ramReserveBytes: reserve, safeRamPoolBytes: safe,
      availableSafeRamBytes: Math.max(0, Math.min(resources.totalMemoryBytes, resources.availableMemoryBytes) - reserve),
      hardwareTier: tier, modelFitEvaluated: false };
  }

  /** Existing local storage-selection law over an actual prepared destination,
   * without selecting neural geometry, context, RAM or imported drive routes. */
  async reviewedStorageEnvelope(preparation: RepositoryAgentDataPreparation): Promise<ReviewedStorageEnvelope> {
    requireRepositoryAgentDataPreparation(preparation); preparation.requireCurrent();
    const demand = preparation.storageDemand();
    if (!Object.isFrozen(demand) || demand.repositoryRoot !== this.root ||
        !["import", "clone"].includes(demand.kind) || !["auto", "manual"].includes(demand.storagePoolMode) ||
        ![demand.minimumStoragePoolBytes, demand.currentLargestPoolBytes, demand.accountedUsedBytes, demand.pendingBytes,
          demand.newInodeBytes, demand.accountedPhysicalBytes, demand.newInodePhysicalBytes]
          .every(value => Number.isSafeInteger(value) && value >= 0) ||
        demand.kind === "import" && demand.storagePoolMode !== "auto")
      throw new Error("Destination storage planning lost its exact current local accounting/policy binding.");
    const resources = await this.resources();
    preparation.requireCurrent();
    if (preparation.storageDemand() !== demand ||
        !Number.isSafeInteger(resources.diskTotalBytes) || resources.diskTotalBytes <= 0 ||
        !Number.isSafeInteger(resources.diskFreeBytes) || resources.diskFreeBytes < 0 || resources.diskFreeBytes > resources.diskTotalBytes)
      throw new Error("Destination storage capacity measurement or preparation changed.");
    const exactSum = (...values: number[]): number => {
      const value = values.reduce((sum, part) => sum + part, 0);
      if (!Number.isSafeInteger(value) || value < 0) throw new Error("Destination storage accounting exceeds exact byte arithmetic.");
      return value;
    };
    const mandatoryFreeDiskBytes = adaptiveDiskReserve({ platform: platform(),
      diskTotalBytes: resources.diskTotalBytes, diskFreeBytes: resources.diskFreeBytes });
    // Copying already reduced actual free space. Restore only freshly proved
    // materialized physical credits to obtain a TOTAL pool ceiling; never
    // count sparse promises as physical bytes or charge hardlinks twice.
    const maximumStoragePoolBytes = exactSum(Math.max(0, resources.diskFreeBytes - mandatoryFreeDiskBytes),
      demand.accountedPhysicalBytes, demand.newInodePhysicalBytes);
    const requiredStoragePoolBytes = exactSum(demand.accountedUsedBytes, demand.pendingBytes, demand.newInodeBytes);
    const selected = selectSharedStoragePool({ storagePoolMode: demand.storagePoolMode,
      requestedStoragePoolText: demand.storagePoolMode === "manual" ? positiveIntegerText(demand.minimumStoragePoolBytes) : undefined,
      requiredStoragePoolBytes, minimumStoragePoolBytes: demand.minimumStoragePoolBytes,
      maximumStoragePoolBytes, admissionScope: "capacity" });
    const blockers: string[] = [];
    if (resources.diskFreeBytes < mandatoryFreeDiskBytes) blockers.push("Destination storage does not fit its selected free-space reserve.");
    if (!selected.manualStoragePoolValid) blockers.push("The current local Manual storage pool has no positive reviewed byte size.");
    if (demand.storagePoolMode === "manual" && !selected.requestedStoragePoolFits)
      blockers.push("The current local Manual storage pool exceeds measured capacity; it was not enlarged or replaced.");
    if (requiredStoragePoolBytes > Math.max(selected.sharedStoragePoolBytes, demand.currentLargestPoolBytes))
      blockers.push("The destination files exceed the current reviewed shared storage pool; review the local allocation.");
    if (requiredStoragePoolBytes > maximumStoragePoolBytes || selected.sharedStoragePoolBytes > maximumStoragePoolBytes)
      blockers.push("The destination storage reservation does not fit behind the actual free-disk reserve.");
    const result: ReviewedStorageEnvelope = Object.freeze({ format: "omni-reviewed-destination-storage-envelope", version: 1,
      storagePoolMode: demand.storagePoolMode, sharedStoragePoolBytes: selected.sharedStoragePoolBytes,
      maximumStoragePoolBytes, requiredStoragePoolBytes, mandatoryFreeDiskBytes,
      diskFreeBytes: resources.diskFreeBytes, diskTotalBytes: resources.diskTotalBytes,
      allowed: blockers.length === 0, blockers: Object.freeze(blockers), modelFitEvaluated: false });
    preparation.requireCurrent();
    reviewedStorageEnvelopes.set(result, { preparation, demand }); return result;
  }

  /** Internal explicit Ultra preflight. It does not promote a public tier or
   * turn inventory estimates into a construction, throughput or quality proof.
   */
  async planUltra(request: UltraWorkingMemoryPlanRequest, options: UltraResourcePlannerOptions = {}): Promise<UltraWorkingMemoryResourcePlan> {
    if (request.hardwareTier !== "ultra-workstation") throw new Error("Ultra preflight requires its explicit tier.");
    const existing = options.nativeArchitecture === undefined ? undefined : validateUltraNativeArchitectureDescriptor(options.nativeArchitecture);
    const settings = request.deviceResources === undefined ? undefined : validateDeviceResourceSettings(request.deviceResources);
    const ram = settings?.allocations.find(entry => entry.deviceId === "ram:system");
    // Reuse only the established Workstation RAM/context envelope. This value
    // never selects or impersonates a legacy architecture/descriptor.
    const policyRequest: WorkingMemoryPlanRequest = { ...request, hardwareTier: "workstation",
      ...(ram ? { systemRamMode: ram.mode, systemRamSharePercent: ram.mode === "manual" ? ram.percent : undefined } : {}) };
    const resources = await this.resources(), benchmark = await this.benchmark();
    let topology: DeviceResourceTopology | undefined, spillStorage: AuthorizedSpillStorageSnapshot | undefined;
    let measurementError: unknown;
    if (settings) {
      try {
        if (!this.dependencies.deviceTopology) throw new Error("Selected device allocations await hardware discovery.");
        topology = await this.dependencies.deviceTopology(settings);
        if (settings.allowStorageSpill && settings.storageDirectories.length) {
          if (!this.dependencies.spillCapacity) throw new Error("Selected drives await local spill authorization.");
          spillStorage = await this.dependencies.spillCapacity(settings, topology, { brainId: request.brainId, selectionId: request.spillPoolSelectionId });
        }
      } catch (error) { measurementError = error; }
    }
    const shared = { request: policyRequest, resources, benchmark, hardwareTier: "workstation" as const,
      autoIncreaseSystemRam: ram?.enabled === true && ram.autoIncrease === true,
      acceleratorAvailable: request.acceleratorAvailable ?? options.acceleratorAvailable ?? false,
      minimumStoragePoolBytes: options.minimumStoragePoolBytes, modelContextLimitTokens: options.modelContextLimitTokens,
      admissionScope: options.admissionScope, enforceContextFloor: options.enforceContextFloor,
      allowStorageSpill: settings?.allowStorageSpill, spillStorage };
    // No speculative legacy weights: only the shared physical envelope and
    // storage-source/growth commitments are read from this bootstrap.
    const bootstrap = planWorkingMemory({ ...shared, modelBytes: 0 });
    const residual = Math.max(0, bootstrap.resources.systemRamBudgetBytes - bootstrap.resources.runtimeOverheadBytes);
    const activity = Math.floor(residual * .30), reference = CONTEXT_MODEL_SHAPE_BY_TIER.workstation;
    const baselineContextTokens = Math.max(CONTEXT_FLOOR_TOKENS_BY_TIER.workstation,
      Math.floor(activity * .70 / (8 * reference.hiddenSize * reference.layers + 96 + 16 * reference.layers) / 256) * 256);
    const baselineItems = Math.max(1, Math.floor(activity * .20 /
      (Math.max(4096, 4 * reference.hiddenSize + 512) + 2 * reference.hiddenSize + 1)));
    const requested = Number(positiveIntegerText(request.requestedItems));
    const initialItems = existing?.shape.workingMemoryItems ?? (request.mode === "manual" && Number.isSafeInteger(requested) && requested > 0
      ? requested : defaultGroundUpWorkingMemoryItems("workstation", request.mode));
    // Learning material selects a fresh developmental seed independently of
    // this machine's allocation. Saved brains retain their actual geometry.
    // Selected-source bytes can include a rolling web estimate, so do not
    // represent this volume evidence as complete token/semantic coverage.
    const initialLearningMaterials = existing ? undefined
      : initialLearningMaterialsSummary(bootstrap.resources.trainingSourceBytes, true);
    const freshProfile = (items: number) => ultraArchitectureProfile({ hardwareTier: "ultra-workstation", workingMemoryItems: items,
      initialLearningMaterials,
      selectedSystemRamBudgetBytes: shared.autoIncreaseSystemRam ? bootstrap.resources.safeRamPoolBytes : bootstrap.resources.systemRamBudgetBytes,
      runtimeBaselineReserveBytes: bootstrap.resources.runtimeOverheadBytes, selectedStoragePoolBytes: bootstrap.resources.sharedStoragePoolBytes,
      measuredStorageBytesPerSecond: roundedStorageBytesPerSecond(benchmark.storageBytesPerSecond),
      estimatedTrainingSourceBytes: bootstrap.resources.trainingSourceBytes, acceleratorAvailable: shared.acceleratorAvailable,
      estimatedNeuralGrowthReserveBytes: bootstrap.resources.futureGrowthHeadroomBytes,
      trainingScratchReserveBytes: bootstrap.resources.trainingScratchBytes, storagePoolMayGrow: policyRequest.storagePoolMode !== "manual",
      baselineContextTokens, baselineResidentWorkingMemoryItems: request.mode === "auto"
        || request.mode === "manual" && request.requestedItems === undefined ? items : Math.min(items, baselineItems)
    }, existing);
    const calculate = (pools?: RetainedContextPool[]): UltraWorkingMemoryResourcePlan => {
      let items = initialItems, planned: UltraWorkingMemoryResourcePlan | undefined;
      const seen: number[] = [];
      const evaluate = (profile: UltraArchitectureProfile, selectedRequest = policyRequest) => {
        const core = planWorkingMemory({ ...shared, request: selectedRequest, retainedContextPools: pools,
          architectureProfile: profile, modelBytes: profile.checkpointTensorBytes, modelHiddenSize: profile.dModel,
          modelLayers: profile.layers, modelContextGeometry: ultraContextGeometry(profile.nativeArchitecture.shape),
          modelWorkspaceSlots: profile.workspaceLatents, fixedWorkingMemoryItems: profile.workingMemoryItems,
          maximumNativeBufferBytes: 65536, maximumPackedOwnerBytes: profile.maximumProjectionBytes,
          nonpackedControlBytes: profile.nonpackedControlBytes, modelUpdateScratchBytes: profile.packedUpdateScratchBytes });
        return { ...core, hardwareTier: "ultra-workstation" as const, architecture: profile, nativeArchitecture: profile.nativeArchitecture,
          runtimeQualificationIncomplete: false,
          allowed: core.allowed && profile.allocationFits,
          blockers: profile.allocationFits ? core.blockers : [...core.blockers, "The preserved Ultra learning-material target does not fit this RCC allocation. Increase the allocation; its model size was not reduced."],
          warnings: [...core.warnings, "Ultra counts cover the actual fresh packed26, regional and cortical owners. Fresh seed geometry follows baked and selected learning-material volume, not RCC. This is an engineering estimate, not an exact human or learned-capability measure. Page/host reserves are estimates; variable contacts, history and queues still require live admission."] };
      };
      for (let pass = 0; pass < 8; pass += 1) {
        seen.push(items); planned = evaluate(freshProfile(items));
        if (existing || planned.selectedItems < 1 || planned.selectedItems === items) return planned;
        items = planned.selectedItems;
      }
      const stable = Math.max(1, Math.min(...seen, planned!.selectedItems));
      const result = evaluate(freshProfile(stable), { ...policyRequest, mode: "manual", requestedItems: String(stable) });
      return { ...result, mode: request.mode, warnings: [...result.warnings, "Auto item rounding was stabilized before sealing the exact Ultra shape."] };
    };
    let base = calculate();
    if (measurementError !== undefined) return { ...base, allowed: false, blockers: [...base.blockers,
      `Device resource measurement is unavailable: ${measurementError instanceof Error ? measurementError.message : String(measurementError)}`] };
    if (!settings || !topology) return base;
    try {
      const placement = (plan: UltraWorkingMemoryResourcePlan) => planDeviceResources(topology!, settings, {
        nativeComputeArchitecture: "ultra26",
        modelBytes: plan.resources.modelBytes,
        fixedRuntimeBytes: plan.resources.runtimeOverheadBytes + plan.architecture.pythonOwnerMetadataReserveBytes
          + (plan.context.evidence.workspaceResidentBytes ?? 0) + plan.architecture.packedUpdateScratchBytes
          + (plan.architecture.packedForwardTensorReserveBytes ?? 0),
        contextBytesPerToken: plan.context.evidence.estimatedKvActivationBytesPerToken
          + (plan.context.evidence.residentTokenBytesPerToken ?? 0) + (plan.context.evidence.contextMetadataBytesPerToken ?? 0),
        requestedContextTokens: plan.context.selectedTokens, systemRamBudgetBytes: plan.resources.systemRamBudgetBytes,
        systemRamMaximumBytes: plan.resources.safeRamPoolBytes,
        ...(plan.resources.systemRamPlannedDemandBytes === undefined ? {} : {
          deviceDemandBytes: { "ram:system": plan.resources.systemRamPlannedDemandBytes } }),
        diskReserveBytes: plan.resources.mandatoryFreeDiskBytes
      });
      let selected = placement(base);
      const minimums: Record<string, RetainedContextMinimum> = {};
      for (const device of topology.devices) if (device.executionDevice) {
        const byteStorage = ["xpu", "npu", "tpu", "lpu"].includes(device.backend) && retainedDeviceStorageSupported(device);
        minimums[device.executionDevice] = {
          packedOwnerBytes: byteStorage ? 0 : base.nativeArchitecture.inventory.minimumPackedTileBytes,
          controlBytes: byteStorage ? 0 : base.architecture.nonpackedControlBytes,
          transferBytes: byteStorage ? (base.context.evidence.retainedContextPageBytes ?? 0) * 4 : base.context.evidence.reservedTrainingTransferBytes
        };
      }
      // CUDA is operation-only transport, never Ultra's native home or
      // retained-context capacity. Its exact law qualifies at operation use.
      const cuda = selected.budgets.filter(budget => budget.enabled && topology!.devices.some(device =>
        device.id === budget.deviceId && device.backend === "cuda"));
      const pools = retainedContextPools(topology, selected.budgets.filter(budget => !cuda.includes(budget)), {
        manual: request.mode === "manual", minimums, pageBytes: base.context.evidence.retainedContextPageBytes });
      if (pools.length) { base = calculate(pools); selected = placement(base); }
      selected.admittedContextMaximumTokens = base.context.maximumTokens;
      if (cuda.length) {
        selected.projectedContextMaximumTokens = Math.min(selected.projectedContextMaximumTokens, base.context.maximumTokens);
        selected.automaticContextTokens = Math.min(selected.automaticContextTokens, base.context.maximumTokens);
      }
      if (spillStorage) selected.appliedStorage = {
        largestSharedPoolBytes: Math.max(spillStorage.largestSharedPoolBytes, base.resources.sharedStoragePoolBytes),
        chargedBytes: spillStorage.sharedUsedBytes, pendingBytes: spillStorage.sharedPendingBytes,
        groups: spillStorage.groups.map(group => ({ memoryGroupId: group.physicalGroup, ceilingBytes: group.ceilingBytes,
          availableAfterReserveBytes: group.availableBytes, chargedBytes: group.allocatedBytes,
          pendingBytes: group.pendingBytes, unmaterializedPromiseBytes: group.unmaterializedPromiseBytes })) };
      const otherAccelerators = selected.budgets.filter(budget => budget.enabled && isAcceleratorKind(budget.kind)
        && topology!.devices.some(device => device.id === budget.deviceId && device.backend !== "mps"
          && !deviceTensorTransportSupported(device)
          && !(device.backend !== "cuda" && retainedDeviceStorageSupported(device))));
      const qualification = [
        ...(otherAccelerators.length ? ["The selected accelerator has no verified Ultra operation transport or native backend; disable that allocation."] : [])
      ];
      const planned: UltraWorkingMemoryResourcePlan = { ...base, deviceResources: selected,
        runtimeQualificationIncomplete: qualification.length > 0,
        allowed: base.allowed && !selected.executionBlockers.length && !qualification.length,
        blockers: [...base.blockers, ...selected.executionBlockers, ...qualification] };
      const declarations: RuntimeDeviceDeclaration[] = [];
      for (const budget of selected.budgets) {
        if (!budget.enabled || !isAcceleratorKind(budget.kind)) continue;
        const device = topology.devices.find(entry => entry.id === budget.deviceId);
        if (!device || device.memoryGroupId !== budget.memoryGroupId) throw new Error("Selected accelerator lost its measured physical identity.");
        if (!(deviceTensorTransportSupported(device) || device.backend === "mps" && device.executionDevice === "mps"
          || ["xpu", "npu", "tpu", "lpu"].includes(device.backend) && retainedDeviceStorageSupported(device))) continue;
        const capacity = device.totalBytes ?? device.recommendedLimitBytes;
        if (!Number.isSafeInteger(capacity) || Number(capacity) < 1 || !Number.isSafeInteger(device.availableBytes)
          || Number(device.availableBytes) < 0 || !Number.isSafeInteger(budget.ceilingBytes) || budget.ceilingBytes < 0) {
          throw new Error("Selected accelerator requires measured capacity before native admission.");
        }
        declarations.push({ deviceId: device.id, executionDevice: device.executionDevice!, memoryGroupId: device.memoryGroupId,
          ceilingBytes: Math.min(Number(capacity), budget.authorizedMaximumBytes ?? budget.ceilingBytes), sharedWithRam: device.memoryGroupId === "ram:system" });
      }
      this.runtimeDevicePlans.set(planned, { signature: JSON.stringify(selected), declarations });
      return planned;
    } catch (error) {
      return { ...base, allowed: false, blockers: [...base.blockers,
        `Device resource measurement is unavailable: ${error instanceof Error ? error.message : String(error)}`] };
    }
  }

  /** Actual saved forests / prospective preserved connection. No parent gets
   * an independent full RAM allowance and no summed-width decoder is sized.
   */
  async planUltraConnected(request: UltraWorkingMemoryPlanRequest, options: UltraConnectedResourcePlannerOptions): Promise<UltraConnectedWorkingMemoryResourcePlan> {
    if (request.hardwareTier !== "ultra-workstation") throw new Error("Connected Ultra preflight requires its explicit tier.");
    const current = options.currentCensus === undefined ? undefined : requireIssuedUltraPersistedCensus(options.currentCensus);
    const parents = options.parents;
    if (current ? parents !== undefined || options.shape !== undefined : !parents?.length || !options.shape) throw new Error("Connected Ultra preflight needs exactly one actual current source or ordered preserved-parent closure.");
    if (current && !current.completeForest) throw new Error("Ultra saved runtime requires its complete recursive current census.");
    const sourceProof = current ? ultraPersistedCensusSource(current) : undefined;
    const sourceConfig = sourceProof?.metadata.config as Record<string, unknown> | undefined;
    const saved = sourceConfig?.native_architecture;
    const savedDescriptor = saved === undefined ? undefined : (saved as Record<string, unknown>).formatVersion === 4
      ? validateUltraConnectedNativeArchitectureDescriptor(saved) : validateUltraNativeArchitectureDescriptor(saved);
    if (current && savedDescriptor && (savedDescriptor.shape.dModel !== current.dModel || savedDescriptor.shape.vsaDimensions !== current.vsaDimensions ||
        savedDescriptor.shape.routerNeurons !== current.routerNeurons || savedDescriptor.shape.workingMemoryItems !== current.workingMemoryItems ||
        savedDescriptor.shape.feedForward !== current.feedForward)) throw new Error("Ultra saved architecture differs from its current native owner/config geometry.");
    const parentEvidence = parents ? ultraConnectedArchitectureParents(parents) : undefined;
    const checkCurrent = async <T>(plan: T): Promise<T> => {
      for (const census of current ? [current] : parents!.map(parent => parent.census)) await assertUltraForestCensusCurrent(census, options.sourceReadOptions);
      return plan;
    };
    const selectedShape = options.shape;
    const settings = request.deviceResources === undefined ? undefined : validateDeviceResourceSettings(request.deviceResources);
    const ram = settings?.allocations.find(entry => entry.deviceId === "ram:system");
    const policyRequest: WorkingMemoryPlanRequest = { ...request, hardwareTier: "workstation",
      ...(ram ? { systemRamMode: ram.mode, systemRamSharePercent: ram.mode === "manual" ? ram.percent : undefined } : {}) };
    const resources = await this.resources(), benchmark = await this.benchmark();
    let topology: DeviceResourceTopology | undefined, spillStorage: AuthorizedSpillStorageSnapshot | undefined;
    let measurementError: unknown;
    if (settings) {
      try {
        if (!this.dependencies.deviceTopology) throw new Error("Selected device allocations await hardware discovery.");
        topology = await this.dependencies.deviceTopology(settings);
        if (settings.allowStorageSpill && settings.storageDirectories.length) {
          if (!this.dependencies.spillCapacity) throw new Error("Selected drives await local spill authorization.");
          spillStorage = await this.dependencies.spillCapacity(settings, topology, { brainId: request.brainId, selectionId: request.spillPoolSelectionId });
        }
      } catch (error) { measurementError = error; }
    }
    const shared = { request: policyRequest, resources, benchmark, hardwareTier: "workstation" as const,
      autoIncreaseSystemRam: ram?.enabled === true && ram.autoIncrease === true,
      acceleratorAvailable: request.acceleratorAvailable ?? options.acceleratorAvailable ?? false,
      minimumStoragePoolBytes: options.minimumStoragePoolBytes, modelContextLimitTokens: options.modelContextLimitTokens,
      admissionScope: options.admissionScope ?? (current ? "existing-runtime" as const : "capacity" as const),
      enforceContextFloor: options.enforceContextFloor, allowStorageSpill: settings?.allowStorageSpill, spillStorage };
    const recordedBytes = current?.physicalPayloadBytes ?? parents!.reduce((total, parent) => {
      requireIssuedUltraPersistedCensus(parent.census);
      const result = total + parent.census.physicalPayloadBytes;
      if (!Number.isSafeInteger(result)) throw new Error("Ultra parent storage census exceeds exact safe arithmetic.");
      return result;
    }, 0);
    // Only policy ceilings/storage commitments are bootstrapped. No profile,
    // pretrained weights, or hypothetical native decoder enters this call.
    const bootstrap = planWorkingMemory({ ...shared, modelBytes: recordedBytes });
    const items = current?.workingMemoryItems ?? selectedShape!.workingMemoryItems;
    const calculate = (pools?: RetainedContextPool[]): UltraConnectedWorkingMemoryResourcePlan => {
      const sizing = { hardwareTier: "ultra-workstation" as const, workingMemoryItems: items,
        selectedSystemRamBudgetBytes: shared.autoIncreaseSystemRam ? bootstrap.resources.safeRamPoolBytes : bootstrap.resources.systemRamBudgetBytes,
        runtimeBaselineReserveBytes: bootstrap.resources.runtimeOverheadBytes,
        selectedStoragePoolBytes: bootstrap.resources.sharedStoragePoolBytes, measuredStorageBytesPerSecond: roundedStorageBytesPerSecond(benchmark.storageBytesPerSecond),
        estimatedTrainingSourceBytes: bootstrap.resources.trainingSourceBytes, acceleratorAvailable: shared.acceleratorAvailable,
        estimatedNeuralGrowthReserveBytes: current ? 0 : bootstrap.resources.futureGrowthHeadroomBytes,
        trainingScratchReserveBytes: current ? 0 : bootstrap.resources.trainingScratchBytes, baselineContextTokens: 256 };
      const profile = current ? ultraSavedArchitectureProfile(sizing, current) : ultraConnectedArchitectureProfile(sizing, parents!, {
        ideaDimensions: selectedShape!.dModel, vsaDimensions: selectedShape!.vsaDimensions, routerNeurons: selectedShape!.routerNeurons,
        modalityChannels: selectedShape!.modalityChannels, liquidMode: selectedShape!.liquidMode });
      const core = planWorkingMemory({ ...shared, retainedContextPools: pools, architectureProfile: profile,
        modelBytes: profile.checkpointTensorBytes, modelHiddenSize: profile.dModel, modelLayers: profile.layers,
        modelContextGeometry: profile.modelContextGeometry, modelWorkspaceSlots: profile.workspaceLatents, fixedWorkingMemoryItems: items,
        maximumNativeBufferBytes: profile.checkpointReadWindowBytes, maximumPackedOwnerBytes: profile.maximumProjectionBytes,
        nonpackedControlBytes: profile.nonpackedControlBytes, modelUpdateScratchBytes: profile.packedUpdateScratchBytes });
      const descriptor = savedDescriptor ?? (selectedShape ? makeUltraConnectedNativeArchitecture(selectedShape, parentEvidence!, {
        policy: "explicit-ultra26-preserved-forests-shared-envelope-v1", selectionMode: "explicit-preserved-current-native-forests",
        selectedSystemRamBudgetBytes: profile.selectedEnvelope.systemRamBytes, runtimeBaselineReserveBytes: profile.selectedEnvelope.runtimeReserveBytes,
        selectedStoragePoolBytes: profile.selectedEnvelope.storagePoolBytes, corePartitionPercent: 55, workingActivityPartitionPercent: 30,
        trainingTransferPartitionPercent: 15, corePartitionBytes: profile.selectedEnvelope.coreBytes, activityPartitionBytes: profile.selectedEnvelope.activityBytes,
        transferPartitionBytes: profile.selectedEnvelope.transferBytes, minimumReadTileResidencyBytes: profile.minimumReadTileResidencyBytes,
        selectedCheckpointReserveBytes: profile.checkpointTensorBytes, parentCensusIsMainIssued: true, automaticTierRecommendation: false,
        workingSetIsOsRssGuarantee: false, variableActivityRequiresLiveAdmission: true, neuralTokensPerSecondMeasured: false, qualityOptimizationVerified: false
      }) : undefined);
      return { ...core, hardwareTier: "ultra-workstation", architecture: profile, ...(descriptor ? { nativeArchitecture: descriptor } : {}),
        runtimeQualificationIncomplete: false, allowed: core.allowed && profile.allocationFits,
        blockers: profile.allocationFits ? core.blockers : [...core.blockers, "The actual preserved Ultra forest/read window does not fit the one selected RAM/storage envelope."],
        warnings: [...core.warnings, "Ultra sizing uses hash-bound actual current forests, including grown contacts, credits, memory and retained host state. New bridges are counted separately; no fresh summed-width decoder or throughput/quality claim is substituted.",
          "Source census is immutable at the recorded metadata hashes; normal source/CAS checks and actual owner/device admission still apply before publication."] };
    };
    let base = calculate();
    if (measurementError !== undefined) return { ...base, allowed: false, blockers: [...base.blockers,
      `Device resource measurement is unavailable: ${measurementError instanceof Error ? measurementError.message : String(measurementError)}`] };
    if (!settings || !topology) return checkCurrent(base);
    try {
      const placement = (plan: UltraConnectedWorkingMemoryResourcePlan) => planDeviceResources(topology!, settings, {
        nativeComputeArchitecture: "ultra26",
        modelBytes: plan.resources.modelBytes, fixedRuntimeBytes: plan.resources.runtimeOverheadBytes + plan.architecture.pythonOwnerMetadataReserveBytes
          + (plan.context.evidence.workspaceResidentBytes ?? 0) + plan.architecture.packedUpdateScratchBytes + plan.architecture.packedForwardTensorReserveBytes,
        contextBytesPerToken: plan.context.evidence.estimatedKvActivationBytesPerToken + (plan.context.evidence.residentTokenBytesPerToken ?? 0)
          + (plan.context.evidence.contextMetadataBytesPerToken ?? 0), requestedContextTokens: plan.context.selectedTokens,
        systemRamBudgetBytes: plan.resources.systemRamBudgetBytes, systemRamMaximumBytes: plan.resources.safeRamPoolBytes,
        ...(plan.resources.systemRamPlannedDemandBytes === undefined ? {} : {
          deviceDemandBytes: { "ram:system": plan.resources.systemRamPlannedDemandBytes } }),
        diskReserveBytes: plan.resources.mandatoryFreeDiskBytes });
      let selected = placement(base);
      const minimums: Record<string, RetainedContextMinimum> = {};
      const tile = Math.max(...base.architecture.parentActualInventories.map(value => value.minimumPackedTileBytes), base.architecture.newBridgeInventory?.minimumPackedTileBytes ?? 0);
      for (const device of topology.devices) if (device.executionDevice) {
        const byteStorage = ["xpu", "npu", "tpu", "lpu"].includes(device.backend) && retainedDeviceStorageSupported(device);
        minimums[device.executionDevice] = { packedOwnerBytes: byteStorage ? 0 : tile,
          controlBytes: byteStorage ? 0 : base.architecture.nonpackedControlBytes,
          transferBytes: byteStorage ? (base.context.evidence.retainedContextPageBytes ?? 0) * 4 : base.context.evidence.reservedTrainingTransferBytes };
      }
      const cuda = selected.budgets.filter(budget => budget.enabled && topology!.devices.some(device => device.id === budget.deviceId && device.backend === "cuda"));
      const pools = retainedContextPools(topology, selected.budgets.filter(budget => !cuda.includes(budget)), {
        manual: request.mode === "manual", minimums, pageBytes: base.context.evidence.retainedContextPageBytes });
      if (pools.length) { base = calculate(pools); selected = placement(base); }
      selected.admittedContextMaximumTokens = base.context.maximumTokens;
      if (cuda.length) {
        selected.projectedContextMaximumTokens = Math.min(selected.projectedContextMaximumTokens, base.context.maximumTokens);
        selected.automaticContextTokens = Math.min(selected.automaticContextTokens, base.context.maximumTokens);
      }
      if (spillStorage) selected.appliedStorage = { largestSharedPoolBytes: Math.max(spillStorage.largestSharedPoolBytes, base.resources.sharedStoragePoolBytes),
        chargedBytes: spillStorage.sharedUsedBytes, pendingBytes: spillStorage.sharedPendingBytes,
        groups: spillStorage.groups.map(group => ({ memoryGroupId: group.physicalGroup, ceilingBytes: group.ceilingBytes,
          availableAfterReserveBytes: group.availableBytes, chargedBytes: group.allocatedBytes, pendingBytes: group.pendingBytes,
          unmaterializedPromiseBytes: group.unmaterializedPromiseBytes })) };
      const otherAccelerators = selected.budgets.filter(budget => budget.enabled && isAcceleratorKind(budget.kind)
        && topology!.devices.some(device => device.id === budget.deviceId && device.backend !== "mps"
          && !deviceTensorTransportSupported(device)
          && !(device.backend !== "cuda" && retainedDeviceStorageSupported(device))));
      const qualification = [
        ...(otherAccelerators.length ? ["The selected accelerator has no verified connected Ultra operation transport or native backend; disable that allocation."] : [])
      ];
      const planned: UltraConnectedWorkingMemoryResourcePlan = { ...base, deviceResources: selected, runtimeQualificationIncomplete: qualification.length > 0,
        allowed: base.allowed && !selected.executionBlockers.length && !qualification.length,
        blockers: [...base.blockers, ...selected.executionBlockers, ...qualification] };
      // The existing connected MPS coordinator still needs the exact measured
      // Main grant; removing a development-policy refusal is not an allocation.
      const declarations: RuntimeDeviceDeclaration[] = [];
      for (const budget of selected.budgets) {
        if (!budget.enabled || !isAcceleratorKind(budget.kind)) continue;
        const device = topology.devices.find(entry => entry.id === budget.deviceId);
        if (!device || device.memoryGroupId !== budget.memoryGroupId) throw new Error("Selected accelerator lost its measured physical identity.");
        if (!(deviceTensorTransportSupported(device) || device.backend === "mps" && device.executionDevice === "mps"
          || ["xpu", "npu", "tpu", "lpu"].includes(device.backend) && retainedDeviceStorageSupported(device))) continue;
        const capacity = device.totalBytes ?? device.recommendedLimitBytes;
        if (!Number.isSafeInteger(capacity) || Number(capacity) < 1 || !Number.isSafeInteger(device.availableBytes)
          || Number(device.availableBytes) < 0 || !Number.isSafeInteger(budget.ceilingBytes) || budget.ceilingBytes < 0) {
          throw new Error("Selected accelerator requires measured capacity before native admission.");
        }
        declarations.push({ deviceId: device.id, executionDevice: device.executionDevice!, memoryGroupId: device.memoryGroupId,
          ceilingBytes: Math.min(Number(capacity), budget.authorizedMaximumBytes ?? budget.ceilingBytes), sharedWithRam: device.memoryGroupId === "ram:system" });
      }
      this.runtimeDevicePlans.set(planned, { signature: JSON.stringify(selected), declarations });
      return await checkCurrent(planned);
    } catch (error) {
      if (error instanceof UltraCensusSourceChangedError) throw error;
      return { ...base, allowed: false, blockers: [...base.blockers,
        `Device resource measurement is unavailable: ${error instanceof Error ? error.message : String(error)}`] };
    }
  }

  async plan(request: WorkingMemoryPlanRequest, options: ResourcePlannerOptions = {}): Promise<WorkingMemoryRccPlan> {
    const plan = await this.planWithoutBuildHeadroom(request, options);
    if (!request.brainId && !options.config && !options.brainDirectory && options.admissionScope !== "existing-runtime") {
      const owned = this.runtimeDevicePlans.get(plan);
      // Retain the exact Main-issued object and declarations. Only this
      // trusted storage-reservation/report update may refresh its signature.
      const ownsDevices = owned && owned.signature === JSON.stringify(plan.deviceResources);
      applyNewBrainBuildHeadroom(plan);
      if (ownsDevices) this.runtimeDevicePlans.set(plan, { ...owned, signature: JSON.stringify(plan.deviceResources) });
    }
    return plan;
  }

  private async planWithoutBuildHeadroom(request: WorkingMemoryPlanRequest, options: ResourcePlannerOptions): Promise<WorkingMemoryRccPlan> {
    if (request.miniBpw !== undefined && (!isMiniBpwPreset(request.miniBpw)
        || resolveArchitectureChoice(request, options) !== "mini")) throw new Error("Only Mini accepts a supported BPW preset.");
    if (options.config?.nativeArchitecture?.formatVersion === 9) throw new Error("Saved Connected Mini needs its private exact existing-runtime review.");
    if (options.config?.nativeArchitecture?.formatVersion === 8) {
      resolveArchitectureChoice(request, options);
      return this.planSavedMini(request, options);
    }
    requireNoMiniRuntimeEvidence(options.config);
    const architectureChoice = resolveArchitectureChoice(request, options);
    if (architectureChoice === "mini") return this.planNewMini(request, options);
    if (options.config?.nativeArchitecture?.formatVersion === 6 || options.config?.nativeArchitecture?.formatVersion === 7) {
      const descriptor = options.config.nativeArchitecture.formatVersion === 7
        ? validateBasicConnectedArchitectureDescriptor(options.config.nativeArchitecture)
        : validateBasicNativeArchitectureDescriptor(options.config.nativeArchitecture);
      if (!options.brainDirectory || !request.brainId) throw new Error("Saved Basic planning needs its actual retained Brain directory/identity, not descriptor numbers alone.");
      const census = options.basicSavedCensus === undefined
        ? await readBasicPersistedResourceCensus(join(options.brainDirectory, "engine"), request.brainId)
        : requireIssuedBasicPersistedCensus(options.basicSavedCensus);
      if (census.brainId !== request.brainId || census.descriptor.sha256 !== descriptor.sha256 || census.descriptor.formatVersion !== descriptor.formatVersion)
        throw new Error("Saved Basic RCC source changed its actual original identity/birth architecture.");
      await assertBasicPersistedCensusCurrent(census);
      options = { ...options, basicSavedCensus: census, acceleratorAvailable: false };
    }
    const explicitTier = request.hardwareTier ?? options.hardwareTier ?? options.config?.nativeArchitecture?.hardwareTier;
    if (architectureChoice === "basic" || architectureChoice === "standard") {
      if (explicitTier === "ultra-workstation") throw new Error("The selected architecture conflicts with the Ultra resource path.");
      if (options.brainDirectory !== undefined || request.brainId !== undefined) {
        if (architectureChoice === "basic" ? options.basicSavedCensus === undefined : options.config?.nativeArchitecture?.formatVersion !== 5) {
          throw new Error("A saved brain cannot be replaced by a fresh architecture recommendation.");
        }
      } else if (architectureChoice === "basic") {
        if (options.modelBytes !== undefined || options.nativeSizingMode && options.nativeSizingMode !== "ram-first"
            || options.nativeComputeDevice !== undefined || options.nativePrimitiveWorkBudgetMicroseconds !== undefined) {
          throw new Error("Basic requires its own fresh RAM-first inventory, not recorded legacy bytes or another kernel's benchmark.");
        }
        request = { ...request, hardwareTier: BASIC_FRESH_HARDWARE_TIER };
        options = { ...options, hardwareTier: BASIC_FRESH_HARDWARE_TIER, architectureChoice, acceleratorAvailable: false,
          newBasic: options.newBasic ?? { seed: 7, liquidSteps: 3, liquidMode: "cfc" } };
      } else {
        options = { ...options, hardwareTier: options.hardwareTier ?? request.hardwareTier, architectureChoice,
          newStandardRegional: options.newStandardRegional ?? { regions: 2, revisits: 2 } };
      }
    } else if (architectureChoice === "ultra" && explicitTier !== "ultra-workstation") {
      throw new Error("Explicit Ultra requires the existing Ultra-workstation resource path; no other architecture is substituted.");
    }
    if (options.config?.nativeArchitecture?.formatVersion === 5) {
      // A saved descriptor records geometry, not permission to bypass the
      // source-owned lifecycle gate through ordinary Load/RCC planning.
      validateStandardNativeArchitectureDescriptor(options.config.nativeArchitecture);
      if (!standardArchitecturePublicReady()) {
        throw new Error("New Standard is disabled by this app's availability policy.");
      }
    }
    if (explicitTier === "ultra-workstation") {
      // Only this explicit branch can reach descriptor3. A renderer boolean
      // or a legacy Workstation profile cannot promote runtime readiness.
      requireUltraWorkstationReady();
      if (options.brainDirectory) {
        const engine = join(options.brainDirectory, "engine");
        const source = await readWholeBrainCatalogMetadata(join(engine, "brain.json"));
        const metadata = source.value as Record<string, unknown>;
        const brainId = request.brainId ?? metadata.brain_id;
        if (typeof brainId !== "string" || !brainId) throw new Error("Ultra saved RCC requires its actual complete source identity.");
        const census = await readUltraPersistedForestCensus(engine, brainId, metadata);
        const actual = (ultraPersistedCensusSource(census).metadata.config as Record<string, unknown>).native_architecture as Record<string, unknown> | undefined;
        if (options.config?.nativeArchitecture && options.config.nativeArchitecture.sha256 !== actual?.sha256) throw new Error("Ultra RCC source changed from its recorded native architecture.");
        return this.planUltraConnected({ ...request, hardwareTier: "ultra-workstation",
          systemRamMode: request.systemRamMode ?? options.config?.systemRamMode,
          systemRamSharePercent: request.systemRamSharePercent ?? options.config?.systemRamSharePercent,
          storagePoolMode: request.storagePoolMode ?? options.config?.storagePoolMode,
          storagePoolBytes: request.storagePoolBytes ?? (options.config?.storagePoolBytes ? String(options.config.storagePoolBytes) : undefined)
        }, { currentCensus: census, acceleratorAvailable: options.acceleratorAvailable,
          modelContextLimitTokens: options.modelContextLimitTokens,
          minimumStoragePoolBytes: options.minimumStoragePoolBytes ?? options.config?.storagePoolBytes,
          admissionScope: options.admissionScope ?? "existing-runtime", enforceContextFloor: options.enforceContextFloor });
      }
      const native = options.config?.nativeArchitecture;
      if (native?.formatVersion === 4) throw new Error("Connected Ultra preflight requires actual main-issued preserved-parent census, not descriptor numbers alone.");
      return this.planUltra({ ...request, hardwareTier: "ultra-workstation" }, {
        nativeArchitecture: native === undefined ? undefined : validateUltraNativeArchitectureDescriptor(native),
        acceleratorAvailable: options.acceleratorAvailable, modelContextLimitTokens: options.modelContextLimitTokens,
        minimumStoragePoolBytes: options.minimumStoragePoolBytes, admissionScope: options.admissionScope,
        enforceContextFloor: options.enforceContextFloor });
    }
    const supplied = request.deviceResources ?? options.config?.deviceResources;
    const settings = supplied === undefined ? undefined : validateDeviceResourceSettings(supplied);
    const ram = settings?.allocations.find((entry) => entry.deviceId === "ram:system");
    const selectedRequest = ram ? { ...request, systemRamMode: ram.mode, systemRamSharePercent: ram.mode === "manual" ? ram.percent : undefined } : request;
    if (!settings) return this.planCore(selectedRequest, options);
    let base: WorkingMemoryResourcePlan | undefined;
    try {
      if (!this.dependencies.deviceTopology) throw new Error("Selected device allocations await hardware discovery.");
      const topology = await this.dependencies.deviceTopology(settings);
      const accelerators = topology.devices.filter(device => isAcceleratorKind(device.kind));
      if (architectureChoice === "basic") {
        if (settings.allocations.some(allocation => allocation.deviceId === "ram:system" && !allocation.enabled))
          throw new Error("Basic keeps its canonical state and activity in CPU RAM; enable its RAM allocation even when using projection offload.");
        if (settings.regionalExecution?.enabled) throw new Error("Basic keeps one canonical CPU activity/learning domain; regional whole-model placement is unavailable.");
        const unsupported = settings.allocations.find(allocation => allocation.enabled && accelerators.some(device =>
          device.id === allocation.deviceId && !deviceProjectionSupported(device) && !deviceTensorTransportSupported(device) && !(retainedDeviceStorageSupported(device)
            && ["xpu", "npu", "tpu", "lpu"].includes(device.backend))));
        if (unsupported) throw new Error("Basic projection offload requires verified tensor transport; its exact operation law is qualified before use.");
      }
      // Basic optional grants admit encoded projection staging. They never
      // move its CPU activity/learning domain or enable a second model.
      const placementSettings = settings;
      let spillStorage: AuthorizedSpillStorageSnapshot | undefined;
      if (settings.allowStorageSpill && settings.storageDirectories.length > 0) {
        if (!this.dependencies.spillCapacity) throw new Error("Selected drives await local spill authorization.");
        spillStorage = await this.dependencies.spillCapacity(settings, topology, { brainId: request.brainId ?? options.newBasic?.pendingSpillOwnerId,
          selectionId: request.spillPoolSelectionId });
      }
      base = await this.planCore(selectedRequest, { ...options, spillStorage, allowStorageSpill: settings.allowStorageSpill });
      const workspaceBytes = base.context.evidence.workspaceResidentBytes;
      const tokenIndexBytes = base.context.evidence.residentTokenBytesPerToken;
      const pageMetadataBytes = base.context.evidence.contextMetadataBytesPerToken;
      if (workspaceBytes === undefined || tokenIndexBytes === undefined || pageMetadataBytes === undefined) throw new Error("The saved context geometry is unavailable for device placement.");
      const placement = (plan: WorkingMemoryResourcePlan) => planDeviceResources(topology, placementSettings, {
        nativeComputeArchitecture: architectureChoice === "basic" ? "basic3" : "standard16",
        modelBytes: plan.resources.modelBytes,
        fixedRuntimeBytes: plan.resources.runtimeOverheadBytes + (plan.resources.modelMetadataReserveBytes ?? 0)
          + workspaceBytes + (plan.architecture?.packedUpdateScratchBytes ?? 0)
          + (plan.architecture?.packedForwardTensorReserveBytes ?? 0),
        contextBytesPerToken: plan.context.evidence.estimatedKvActivationBytesPerToken + tokenIndexBytes + pageMetadataBytes,
        requestedContextTokens: plan.context.selectedTokens,
        systemRamBudgetBytes: plan.resources.systemRamBudgetBytes,
        systemRamMaximumBytes: plan.resources.safeRamPoolBytes,
        ...(plan.resources.systemRamPlannedDemandBytes === undefined ? {} : {
          deviceDemandBytes: { "ram:system": plan.resources.systemRamPlannedDemandBytes } }),
        diskReserveBytes: plan.resources.mandatoryFreeDiskBytes
      });
      let selected = placement(base);
      const minimums: Record<string, RetainedContextMinimum> = {};
      for (const device of topology.devices) {
        if (!device.executionDevice) continue;
        const compute = nativeDeviceComputeSupported(device, architectureChoice === "basic" ? "basic3" : "standard16") || settings.regionalExecution?.enabled
          && settings.regionalExecution.routes.some(route => route.deviceId === device.id);
        if (!compute && base.context.evidence.nonpackedControlBytes !== undefined) minimums[device.executionDevice] = {
          packedOwnerBytes: 0, controlBytes: base.context.evidence.nonpackedControlBytes,
          transferBytes: (base.context.evidence.retainedContextPageBytes ?? 0) * 4 };
        else if (base.context.evidence.maximumPackedOwnerBytes !== undefined && base.context.evidence.nonpackedControlBytes !== undefined) {
          minimums[device.executionDevice] = { packedOwnerBytes: base.context.evidence.maximumPackedOwnerBytes,
            controlBytes: base.context.evidence.nonpackedControlBytes,
            transferBytes: base.context.evidence.reservedTrainingTransferBytes };
        }
      }
      const pools = architectureChoice === "basic" ? [] : retainedContextPools(topology, selected.budgets, { manual: request.mode === "manual", minimums,
        pageBytes: base.context.evidence.retainedContextPageBytes });
      if (pools.length) {
        base = await this.planCore(selectedRequest, { ...options, spillStorage, allowStorageSpill: settings.allowStorageSpill,
          retainedContextPools: pools });
        selected = placement(base);
      }
      selected.admittedContextMaximumTokens = base.context.maximumTokens;
      if (architectureChoice === "basic") {
        // Projection scratch is not retained Basic context capacity. Keep
        // its ordinary RAM/disk fit authoritative even when HBM is selected.
        selected.projectedContextMaximumTokens = base.context.maximumTokens;
        selected.automaticContextTokens = Math.min(selected.automaticContextTokens, base.context.maximumTokens);
      }
      if (spillStorage) selected.appliedStorage = {
        largestSharedPoolBytes: Math.max(spillStorage.largestSharedPoolBytes, base.resources.sharedStoragePoolBytes),
        chargedBytes: spillStorage.sharedUsedBytes, pendingBytes: spillStorage.sharedPendingBytes,
        groups: spillStorage.groups.map((group) => ({ memoryGroupId: group.physicalGroup, ceilingBytes: group.ceilingBytes,
          availableAfterReserveBytes: group.availableBytes, chargedBytes: group.allocatedBytes,
          pendingBytes: group.pendingBytes, unmaterializedPromiseBytes: group.unmaterializedPromiseBytes }))
      };
      const planned = { ...base, deviceResources: selected, allowed: base.allowed && selected.executionBlockers.length === 0,
        blockers: [...base.blockers, ...selected.executionBlockers] };
      const declarations: RuntimeDeviceDeclaration[] = [];
      const ultraRequested = String(request.hardwareTier ?? options.hardwareTier ?? options.config?.nativeArchitecture?.hardwareTier ?? "") === "ultra-workstation";
      for (const budget of selected.budgets) {
        if (!budget.enabled || !isAcceleratorKind(budget.kind)) continue;
        const device = topology.devices.find(entry => entry.id === budget.deviceId);
        if (!device || device.memoryGroupId !== budget.memoryGroupId) {
          if (ultraRequested) throw new Error("Selected accelerator lost its measured physical identity.");
          continue;
        }
        if (architectureChoice === "basic" && !deviceTensorTransportSupported(device) && !(retainedDeviceStorageSupported(device)
            && ["xpu", "npu", "tpu", "lpu"].includes(device.backend))) continue;
        if (!(device.backend === "cuda" && /^cuda:[0-9]+$/.test(device.executionDevice ?? "")
            || retainedDeviceStorageSupported(device)
            || deviceTensorTransportSupported(device)
            || device.backend === "mps" && device.executionDevice === "mps")) continue;
        const capacity = device.totalBytes ?? device.recommendedLimitBytes;
        if (!Number.isSafeInteger(capacity) || Number(capacity) < 1 || !Number.isSafeInteger(device.availableBytes)
            || Number(device.availableBytes) < 0 || !Number.isSafeInteger(budget.ceilingBytes) || budget.ceilingBytes < 0) {
          if (ultraRequested) throw new Error("Selected accelerator requires measured capacity before native admission.");
          continue;
        }
        declarations.push({ deviceId: device.id, executionDevice: device.executionDevice!, memoryGroupId: device.memoryGroupId,
          ceilingBytes: Math.min(Number(capacity), budget.authorizedMaximumBytes ?? budget.ceilingBytes), sharedWithRam: device.memoryGroupId === "ram:system" });
      }
      this.runtimeDevicePlans.set(planned, { signature: JSON.stringify(selected), declarations });
      if (options.basicSavedCensus) await assertBasicPersistedCensusCurrent(options.basicSavedCensus);
      return planned;
    } catch (error) {
      if (error instanceof BasicCensusSourceChangedError) throw error;
      base ??= await this.planCore(selectedRequest, { ...options, allowStorageSpill: settings.allowStorageSpill });
      return { ...base, allowed: false, blockers: [...base.blockers,
        `Device resource measurement is unavailable: ${error instanceof Error ? error.message : String(error)}`] };
    }
  }

  /** Explicit main-only new-design preflight; never converts a saved brain.
   * Remains unavailable for Build until all shared/lifecycle gates close.
   */
  async planNewStandard(request: WorkingMemoryPlanRequest, options: {
    hardwareTier?: HardwareTier; acceleratorAvailable?: boolean; minimumStoragePoolBytes?: number;
  } = {}): Promise<WorkingMemoryResourcePlan> {
    if (request.brainId !== undefined || request.hardwareTier === "ultra-workstation"
        || Object.keys(options).some(key => !["hardwareTier", "acceleratorAvailable", "minimumStoragePoolBytes"].includes(key))) {
      throw new Error("New Standard preflight requires a new explicit Standard architecture, not a saved/runtime replacement.");
    }
    const plan = await this.plan(request, { ...options, newStandardRegional: { regions: 2, revisits: 2 }, enforceContextFloor: true });
    if (plan.nativeArchitecture?.formatVersion !== 5) throw new Error("New Standard preflight lost its exact selected birth descriptor.");
    return standardArchitecturePublicReady() ? plan : { ...plan, allowed: false, blockers: [...plan.blockers,
      "New Standard is disabled by this app's availability policy."] };
  }

  private async planCore(
    request: WorkingMemoryPlanRequest,
    options: ResourcePlannerOptions = {}
  ): Promise<WorkingMemoryResourcePlan> {
    if (options.basicSavedCensus !== undefined) return this.planSavedBasicCore(request, options);
    const checkpoint = options.brainDirectory
      ? await checkpointModelProfile(options.brainDirectory)
      : {};
    const hardwareTier =
      options.hardwareTier ??
      checkpoint.hardwareTier ??
      options.config?.nativeArchitecture?.hardwareTier ??
      tierForConfig(options.config);
    if (hardwareTier === "ultra-workstation") throw new Error("Ultra native state requires its explicit descriptor3 resource planner.");
    const systemRamMode = request.systemRamMode ?? options.config?.systemRamMode ?? "auto";
    const systemRamSharePercent = request.systemRamSharePercent ??
      (systemRamMode === "manual" ? options.config?.systemRamSharePercent : undefined);
    const storagePoolMode =
      request.storagePoolMode ?? options.config?.storagePoolMode ?? "auto";
    const storagePoolBytes = request.storagePoolBytes ??
      (storagePoolMode === "manual" && options.config?.storagePoolBytes
        ? String(options.config.storagePoolBytes)
        : undefined);
    const savedStandard = options.config?.nativeArchitecture?.formatVersion === 5
      ? validateStandardNativeArchitectureDescriptor(options.config.nativeArchitecture) : undefined;
    const resourceSettings = request.deviceResources ?? options.config?.deviceResources;
    const selectedRam = resourceSettings === undefined ? undefined : validateDeviceResourceSettings(resourceSettings)
      .allocations.find(allocation => allocation.deviceId === "ram:system");
    const autoIncreaseSystemRam = !options.newBasic && selectedRam?.enabled === true && selectedRam.autoIncrease === true;
    const sharedInput = {
      autoIncreaseSystemRam,
      ...(savedStandard ? { sourceActivityEnvelope: standardRegionalActivityEnvelope(savedStandard.shape.dModel,
        savedStandard.regional.regions, savedStandard.regional.revisits) } : {}),
      retainedContextPools: options.retainedContextPools,
      spillStorage: options.spillStorage,
      allowStorageSpill: options.allowStorageSpill,
      request: {
        ...request,
        systemRamMode,
        ...(systemRamSharePercent !== undefined ? { systemRamSharePercent } : {}),
        storagePoolMode,
        ...(storagePoolBytes !== undefined ? { storagePoolBytes } : {})
      },
      resources: await this.resources(),
      benchmark: await this.benchmark(),
      hardwareTier,
      acceleratorAvailable:
        request.acceleratorAvailable ?? options.acceleratorAvailable,
      modelContextLimitTokens: options.modelContextLimitTokens,
      modelHiddenSize: options.modelHiddenSize ?? checkpoint.modelHiddenSize,
      modelLayers: options.modelLayers ?? checkpoint.modelLayers,
      modelContextGeometry: options.modelContextGeometry ?? checkpoint.modelContextGeometry,
      maximumNativeBufferBytes: options.maximumNativeBufferBytes ?? checkpoint.maximumNativeBufferBytes,
      maximumPackedOwnerBytes: options.maximumPackedOwnerBytes ?? checkpoint.maximumPackedOwnerBytes,
      nonpackedControlBytes: options.nonpackedControlBytes ?? checkpoint.nonpackedControlBytes,
      modelUpdateScratchBytes: options.modelUpdateScratchBytes ?? checkpoint.modelUpdateScratchBytes,
      modelWorkspaceSlots: options.modelWorkspaceSlots ?? checkpoint.modelWorkspaceSlots ??
        (options.brainDirectory && options.config ? (options.config.nativeArchitecture && "workspaceLatents" in options.config.nativeArchitecture.shape
          ? options.config.nativeArchitecture.shape.workspaceLatents : undefined) ?? Math.max(8, Math.floor(options.config.workingMemorySlots / 4)) : undefined),
      fixedWorkingMemoryItems: options.fixedWorkingMemoryItems ?? checkpoint.workingMemoryItems ??
        (options.brainDirectory ? options.config?.workingMemorySlots : undefined),
      minimumStoragePoolBytes:
        options.minimumStoragePoolBytes ??
        (storagePoolMode === "auto"
          ? options.config?.storagePoolBytes
          : undefined),
      admissionScope: options.admissionScope,
      enforceContextFloor: options.enforceContextFloor
    };
    const recordedModelBytes = options.modelBytes ?? checkpoint.modelBytes;
    if (recordedModelBytes !== undefined) {
      // Explicit bytes and materialized checkpoints are legacy/import/runtime
      // facts. Never relabel them as a fresh ground-up architecture estimate.
      return planWorkingMemory({
        ...sharedInput,
        modelBytes: recordedModelBytes,
        runtimeMetadataReserveBytes: checkpoint.runtimeMetadataReserveBytes
      });
    }

    if (options.brainDirectory && options.config) {
      // A saved identity without materialized size facts is not authorization
      // to size/reseal a fresh recommended-tier cortex. Use its existing
      // explicit descriptor, or its legacy recorded tier/item geometry.
      const descriptor = options.config.nativeArchitecture;
      if (descriptor?.formatVersion === 6 || descriptor?.formatVersion === 7)
        throw new Error("Saved Basic cannot fall through its selected-MSS census into a fresh/legacy sizing path.");
      if (isMiniNativeFormatVersion(descriptor?.formatVersion)) throw new Error(MINI_RUNTIME_UNAVAILABLE);
      const legacy = groundUpArchitectureProfile(hardwareTier, options.config.workingMemorySlots);
      // The archived descriptor remains unchanged. Unit-strength migration of
      // a native v1 checkpoint needs the current connection-state allocation.
      const runtimeInventory = descriptor?.formatVersion === 5 ? validateStandardNativeArchitectureDescriptor(descriptor).inventory
        : descriptor ? nativeCoreInventory(descriptor.shape,
          descriptor.sizing.routerStorageLayout as "block-sparse-v1" | undefined) : undefined;
      return planWorkingMemory({
        ...sharedInput,
        modelBytes: runtimeInventory ? runtimeInventory.packedLearnedStateBytes! + runtimeInventory.staticNonweightTensorBytes : legacy.checkpointTensorBytes,
        runtimeMetadataReserveBytes: runtimeInventory ? packedOwnerMetadataReserve(runtimeInventory.packedOwners) : legacy.pythonOwnerMetadataReserveBytes,
        modelHiddenSize: descriptor?.shape.dModel ?? sharedInput.modelHiddenSize ?? legacy.dModel,
        modelLayers: descriptor?.shape.layers ?? sharedInput.modelLayers ?? legacy.layers,
      });
    }

    // Before construction there is no checkpoint to stat. Resolve the exact
    // project-owned parameter inventory from the same tier/workspace contract
    // the worker is required to instantiate. A second pass makes constrained
    // Auto plans exact when the first pass safely lowers the requested items.
    let profileItems = prospectiveGroundUpWorkingMemoryItems(
      request,
      hardwareTier,
      options.config
    );
    // Basic needs only the scalar RAM/storage envelope for this first pass,
    // never the old native16 owner's byte estimate. The selected Basic
    // inventory immediately replaces this envelope in the feedback below.
    const bootstrap = options.newBasic ? planWorkingMemory({ ...sharedInput, acceleratorAvailable: false,
      modelBytes: 0, modelHiddenSize: 1, modelLayers: 1 }) : planWorkingMemory({ ...sharedInput,
      architectureProfile: groundUpArchitectureProfile(hardwareTier, profileItems),
      modelBytes: groundUpArchitectureProfile(hardwareTier, profileItems).checkpointTensorBytes });
    if (request.mode !== "manual" && bootstrap.selectedItems > 0) profileItems = bootstrap.selectedItems;
    const sizingInput = {
      hardwareTier,
      storagePoolMayGrow: sharedInput.request.storagePoolMode !== "manual",
      selectedSystemRamBudgetBytes: options.newStandardRegional && autoIncreaseSystemRam
        ? bootstrap.resources.safeRamPoolBytes : bootstrap.resources.systemRamBudgetBytes,
      runtimeBaselineReserveBytes: bootstrap.resources.runtimeOverheadBytes,
      selectedStoragePoolBytes: bootstrap.resources.sharedStoragePoolBytes,
      measuredStorageBytesPerSecond: sharedInput.benchmark.storageBytesPerSecond,
      estimatedTrainingSourceBytes: bootstrap.resources.trainingSourceBytes,
      acceleratorAvailable: options.newBasic ? false : sharedInput.acceleratorAvailable ?? false,
      liquidMode: options.newBasic?.liquidMode ?? "cfc" as const
    };
    const initialLearningMaterials = options.newBasic?.birthMaterials ?? (options.newStandardRegional || options.newBasic
      ? initialLearningMaterialsSummary(bootstrap.resources.trainingSourceBytes, true) : undefined);
    const baselineReferenceShape = CONTEXT_MODEL_SHAPE_BY_TIER[hardwareTier];
    const baselineResidual = Math.max(0, bootstrap.resources.systemRamBudgetBytes - sizingInput.runtimeBaselineReserveBytes);
    const baselineActivityPartition = Math.floor(baselineResidual * 0.30);
    const regionalBaseline = options.newStandardRegional ? standardRegionalActivityEnvelope(baselineReferenceShape.hiddenSize,
      options.newStandardRegional.regions, options.newStandardRegional.revisits) : undefined;
    const baselineActivityAvailable = Math.max(0, baselineActivityPartition - (regionalBaseline?.fixedBytes ?? 0));
    const baselineContextTokens = Math.max(CONTEXT_FLOOR_TOKENS_BY_TIER[hardwareTier],
      Math.floor(baselineActivityAvailable * 0.70 /
        (8 * baselineReferenceShape.hiddenSize * baselineReferenceShape.layers + 96 + 16 * baselineReferenceShape.layers
          + (regionalBaseline?.perTokenBytes ?? 0)) / 256) * 256);
    const baselineResidentItems = Math.max(1, Math.floor(baselineActivityPartition * 0.20 /
      (Math.max(4096, 4 * baselineReferenceShape.hiddenSize + 512) + 2 * baselineReferenceShape.hiddenSize + 1)));
    // User selected RAM-first headroom, not a primitive-time ceiling. Optional
    // experiments remain main-only; they cannot silently become Auto policy.
    const workBudget = options.nativePrimitiveWorkBudgetMicroseconds;
    const hasWorkBudget = Number.isSafeInteger(workBudget) && Number(workBudget) > 0;
    const measured = !options.newBasic && options.nativeSizingMode === "balanced-measured" && hasWorkBudget
      ? await this.measureNativeCompute({ device: options.nativeComputeDevice ?? "cpu",
          ramBudgetBytes: bootstrap.resources.systemRamBudgetBytes, hardwareTier })
      : undefined;
    let measurementWarning = options.nativeSizingMode === "balanced-measured" && (!hasWorkBudget || !measured)
      ? "Optional packed-primitive measurement/work budget is unavailable; the shipped native shape policy remains available. No neural throughput or quality is claimed."
      : undefined;
    const freshProfile = (items: number): GroundUpArchitectureProfile | NewStandardArchitectureProfile | NewBasicArchitectureProfile => {
      const input = { ...sizingInput, workingMemoryItems: items,
        ...(initialLearningMaterials ? { initialLearningMaterials } : {}),
        estimatedNeuralGrowthReserveBytes: bootstrap.resources.futureGrowthHeadroomBytes,
        trainingScratchReserveBytes: bootstrap.resources.trainingScratchBytes };
      if (options.newBasic) return basicRamFirstNativeArchitectureProfile({ ...input, architectureChoice: "basic",
        seed: options.newBasic.seed, liquidSteps: options.newBasic.liquidSteps,
        baselineContextTokens: Math.max(2048, baselineContextTokens),
        baselineResidentWorkingMemoryItems: request.mode === "auto" || request.mode === "manual" && request.requestedItems === undefined
          ? items : Math.min(items, baselineResidentItems) }, initialLearningMaterials);
      if (options.newStandardRegional) return standardRamFirstNativeArchitectureProfile({ ...input, baselineContextTokens,
        baselineResidentWorkingMemoryItems: request.mode === "auto" || request.mode === "manual" && request.requestedItems === undefined
          ? items : Math.min(items, baselineResidentItems) }, options.newStandardRegional);
      if (options.nativeSizingMode === "physical-capacity") return capacityDerivedNativeArchitectureProfile(input);
      if (options.nativeSizingMode === "balanced-measured" && measured && hasWorkBudget) {
        const candidate = balancedMeasuredNativeArchitectureProfile(input, measured, workBudget!);
        if (candidate.nativeArchitecture?.sizing.fitsPrimitiveWorkProxyBudget !== false) return candidate;
        measurementWarning = "The explicit primitive-work proxy budget does not admit the minimum candidate shape; the shipped native policy is retained, not blocked. This is not a measured neural-latency result.";
      }
      return ramFirstNativeArchitectureProfile({ ...input, baselineContextTokens,
        baselineResidentWorkingMemoryItems: request.mode === "auto" || request.mode === "manual" && request.requestedItems === undefined
          ? items : Math.min(items, baselineResidentItems) });
    };
    let planned: WorkingMemoryResourcePlan | undefined;
    const seenItems: number[] = [];
    for (let pass = 0; pass < 8; pass += 1) {
      seenItems.push(profileItems);
      const architectureProfile = freshProfile(profileItems);
      planned = planWorkingMemory({
        ...sharedInput,
        modelBytes: architectureProfile.checkpointTensorBytes,
        modelHiddenSize: architectureProfile.dModel,
        modelLayers: architectureProfile.layers,
        architectureProfile,
        ...(options.newStandardRegional || options.newBasic ? {
          modelWorkspaceSlots: architectureProfile.workspaceLatents,
          fixedWorkingMemoryItems: architectureProfile.workingMemoryItems
        } : {})
      });
      if (architectureProfile.nativeArchitecture) {
        const fits = architectureProfile.nativeArchitecture.sizing.fitsPolicyTarget !== false;
        planned = { ...planned, nativeArchitecture: architectureProfile.nativeArchitecture,
          allowed: planned.allowed && fits,
          blockers: fits ? planned.blockers : [...planned.blockers, options.newStandardRegional || options.newBasic
            ? `The ${options.newBasic ? "Basic" : "Standard"} learning-material target does not fit this RCC allocation. Increase the allocation; its model size was not reduced.`
            : "The minimum native shape does not fit the selected core/storage sizing reserve."],
          warnings: [...planned.warnings,
            "Native counts are exact shape inventory; resource/work reserves and any primitive-to-wide-shape extrapolation are estimates, not neural throughput or quality proof.",
            ...(options.newStandardRegional ? ["Standard's fresh seed geometry follows baked and selected learning-material volume, not RCC. It is an engineering estimate, not an exact human or learned-capability measure."] : []),
            ...(measurementWarning ? [measurementWarning] : [])] };
      }
      if (
        options.newBasic || planned.selectedItems < 1 ||
        planned.selectedItems === profileItems
      ) {
        return sealFreshResourcePlan(planned);
      }
      profileItems = planned.selectedItems;
    }
    // Integer Auto feedback can alternate by a few items. Resolve once to
    // the lowest observed safe selection and recompute the *same* exact shape
    // used by the worker, instead of returning a descriptor for another count.
    const stableItems = Math.max(1, Math.min(...seenItems, planned!.selectedItems));
    const architectureProfile = freshProfile(stableItems);
    const stable = planWorkingMemory({ ...sharedInput,
      request: { ...sharedInput.request, mode: "manual", requestedItems: String(stableItems) },
      modelBytes: architectureProfile.checkpointTensorBytes, modelHiddenSize: architectureProfile.dModel,
      modelLayers: architectureProfile.layers, architectureProfile,
      ...(options.newStandardRegional ? { modelWorkspaceSlots: architectureProfile.workspaceLatents,
        fixedWorkingMemoryItems: architectureProfile.workingMemoryItems } : {}) });
    const fits = architectureProfile.nativeArchitecture?.sizing.fitsPolicyTarget !== false;
    return sealFreshResourcePlan({ ...stable, mode: request.mode,
      allowed: stable.allowed && fits,
      blockers: fits ? stable.blockers : [...stable.blockers, options.newStandardRegional
        ? "The Standard learning-material target does not fit this RCC allocation. Increase the allocation; its model size was not reduced."
        : "The minimum native shape does not fit the selected core/storage sizing reserve."],
      nativeArchitecture: architectureProfile.nativeArchitecture,
      warnings: [...stable.warnings, "Auto item rounding was stabilized before sealing the exact native shape.",
        ...(measurementWarning ? [measurementWarning] : [])] });
  }

  /** An unfinished Basic build owns the first material seed, even if later
   * source estimates or the measured machine envelope have changed. */
  async planPendingBasicBuild(config: BrainConfig, trainingSourceBytes: number, brainId?: string): Promise<WorkingMemoryResourcePlan> {
    const descriptor = validateBasicNativeArchitectureDescriptor(config.nativeArchitecture);
    const shape = descriptor.shape;
    const birthMaterials = basicMaterialBirthInput(shape, descriptor.hardwareTier, descriptor.sizing);
    if (!birthMaterials || config.architectureChoice !== "basic" || config.workingMemorySlots !== shape.workingMemoryItems ||
        config.contextWindowTokens !== shape.maxSequenceLength || !Number.isSafeInteger(config.storagePoolBytes) ||
        config.storagePoolBytes < 1 || !Number.isSafeInteger(trainingSourceBytes) || trainingSourceBytes < 0) {
      throw new Error("Pending Basic Build requires its original material birth geometry and admitted storage selection.");
    }
    if (brainId !== undefined && !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(brainId) ||
        config.deviceResources?.allowStorageSpill && config.deviceResources.storageDirectories.length > 0 && !brainId) {
      throw new Error("Pending Basic Build requires its saved owner's spill authorization.");
    }
    const priced = await this.plan({
      architectureChoice: "basic", hardwareTier: BASIC_FRESH_HARDWARE_TIER, mode: "manual",
      requestedItems: String(shape.workingMemoryItems), requestedContextTokens: String(shape.maxSequenceLength),
      systemRamMode: config.systemRamMode, systemRamSharePercent: config.systemRamSharePercent,
      storagePoolMode: "manual", storagePoolBytes: String(config.storagePoolBytes),
      trainingSourceBytes, deviceResources: config.deviceResources, acceleratorAvailable: false
    }, { enforceContextFloor: true, newBasic: { seed: descriptor.constructorPlan.nonModuleLearnedMemory.seed,
      liquidSteps: shape.liquidSteps, liquidMode: shape.liquidMode, birthMaterials, pendingSpillOwnerId: brainId } });
    const exact = priced.nativeArchitecture?.formatVersion === 6 &&
      canonicalBasicData(priced.nativeArchitecture.shape) === canonicalBasicData(shape) &&
      priced.selectedItems === shape.workingMemoryItems && priced.context.selectedTokens === shape.maxSequenceLength &&
      priced.resources.sharedStoragePoolBytes === config.storagePoolBytes;
    const profile = priced.architecture;
    // Retain Main's issued device-plan identity and its unchanged placement.
    // Only the immutable birth evidence is restored to the latest live quote.
    priced.nativeArchitecture = descriptor;
    if (profile?.format === "omni-ground-up-architecture-profile" && "architectureChoice" in profile && profile.architectureChoice === "basic")
      priced.architecture = { ...profile, nativeArchitecture: descriptor };
    if (!exact) {
      priced.allowed = false;
      priced.blockers = [...priced.blockers, "Live resources do not admit the original Basic birth shape without resizing."];
    }
    return priced;
  }

  private async planNewMini(request: WorkingMemoryPlanRequest, options: ResourcePlannerOptions): Promise<WorkingMemoryResourcePlan> {
    if ((request.hardwareTier ?? options.hardwareTier) === "ultra-workstation")
      throw new Error("The selected Mini architecture conflicts with the Ultra resource path.");
    const hardwareTier = MINI_FRESH_HARDWARE_TIER;
    if (request.brainId !== undefined || options.brainDirectory !== undefined || options.config !== undefined ||
        options.admissionScope === "existing-runtime") throw new Error(MINI_RUNTIME_UNAVAILABLE);
    if (options.modelBytes !== undefined || options.nativeComputeDevice !== undefined || options.nativePrimitiveWorkBudgetMicroseconds !== undefined)
      throw new Error("Mini Build requires its own factor inventory, not another runtime's measured bytes or primitive evidence.");

    const resources = await this.resources(), benchmark = await this.benchmark();
    const chosen = request.deviceResources === undefined ? undefined : validateDeviceResourceSettings(request.deviceResources);
    const ram = chosen?.allocations.find(entry => entry.deviceId === "ram:system");
    const configured = Boolean(chosen?.storageDirectories.length), selectionId = request.spillPoolSelectionId;
    const selectedStorage = configured && selectionId && chosen?.allowStorageSpill
      ? await this.miniSelectedStorage(chosen, { selectionId }) : undefined;
    const primaryKv = request.mode === "extended" && chosen?.allowStorageSpill === true &&
      (!chosen.autoIncreaseStorage && !configured || selectedStorage !== undefined);
    const cpuRequest = { ...request, hardwareTier, acceleratorAvailable: false,
      ...(ram ? { systemRamMode: ram.mode, systemRamSharePercent: ram.mode === "manual" ? ram.percent : undefined } : {}) };
    // The single fresh Mini cortex is fixed; RCC admits it or reports that
    // it does not fit. A detected device tier never selects another cortex.
    const dModel = 192, layers = 6;
    let items = prospectiveGroundUpWorkingMemoryItems(request, hardwareTier);
    let tokens = request.mode === "manual" ? Number(positiveIntegerText(request.requestedContextTokens) ?? 2048) : 2048;
    let result: WorkingMemoryResourcePlan;
    const profile = miniRuntimeProfileForBpw(request.miniBpw);
    let descriptor = makeMiniNativeArchitecture({ dModel, layers, feedForward: 3 * dModel,
      nHeads: 8, vsaDimensions: 4 * dModel, routerNeurons: dModel,
      modalityChannels: 24, imageSize: 16, audioSamples: 1024,
      videoFrames: 4, workingMemoryItems: items, workspaceLatents: Math.max(8, Math.floor(items / 4)),
      vocabSize: 261, maxSequenceLength: tokens, liquidSteps: 3, liquidMode: "cfc" }, hardwareTier, 7, profile);
    let trainingSpill: MiniTrainingSpillPlan | undefined;
    const price = (native: typeof descriptor, exactContext = false): WorkingMemoryResourcePlan => {
      const shape = native.shape, controls = native.constructorPlan.counts;
      trainingSpill = chosen?.allowStorageSpill && (!configured || selectedStorage) ? miniTrainingSpillPlan(miniDescriptorPagingCensus(native), {
        graphBytes: miniTrainingGraphBytes(shape.maxSequenceLength, [{ width: shape.dModel, feedForward: shape.feedForward,
          vocabSize: shape.vocabSize, workspaceSlots: shape.workspaceLatents }]),
        allocationUnitBytes: Math.max(resources.diskBlockSizeBytes ?? 4096, ...(selectedStorage?.groups.map(group => group.allocationUnitBytes) ?? [])),
        operatorSamples: shape.maxSequenceLength }) : undefined;
      return planWorkingMemory({ request: exactContext ? { ...cpuRequest, mode: "manual",
        requestedItems: String(shape.workingMemoryItems), requestedContextTokens: String(shape.maxSequenceLength) } : cpuRequest,
        resources, benchmark, hardwareTier,
        modelBytes: native.sizing.artifactPayloadBytes + controls.rootNonweightTensorBytes + controls.externalLiquidStateBytes,
        miniTrainingMasterBytes: native.sizing.trainingMasterBytes, acceleratorAvailable: false,
        autoIncreaseSystemRam: ram?.enabled === true && ram.autoIncrease,
        modelHiddenSize: dModel, modelLayers: layers, modelWorkspaceSlots: shape.workspaceLatents,
        // Retained KV and exact model/QAT overflow have separate budgets;
        // checkpoints and learned working-memory items stay resident/local.
        ...(exactContext ? { fixedWorkingMemoryItems: shape.workingMemoryItems } : {}),
        allowStorageSpill: false, miniPrimaryKvSpill: primaryKv, miniTrainingSpill: trainingSpill, spillStorage: selectedStorage, enforceContextFloor: options.enforceContextFloor });
    };
    for (let round = 0; ; round++) {
      let shape = descriptor.shape;
      result = price(descriptor);
      if (trainingSpill && (request.mode !== "manual" || request.requestedItems === undefined) &&
          result.selectedItems > 0 && result.selectedItems !== shape.workingMemoryItems) {
        // Price the policy's selected learned workspace before solving its
        // context. The initial inventory is only a sizing seed, not a reason
        // to reject a smaller resource-derived activity allocation.
        descriptor = makeMiniNativeArchitecture({ ...shape, workingMemoryItems: result.selectedItems,
          workspaceLatents: Math.max(8, Math.floor(result.selectedItems / 4)) }, hardwareTier, 7, profile);
        shape = descriptor.shape;
        result = price(descriptor);
      }
      if (trainingSpill && request.mode !== "manual" && result.context.selectedTokens < shape.maxSequenceLength) {
        // Context changes both the retained KV and the complete QAT/operator
        // envelope. Feeding an overlarge policy target back into Auto can
        // alternate forever between that target and zero. Admit each exact
        // candidate jointly instead; never reuse a smaller graph's price for
        // a larger sealed context, and never crop an explicit Manual request.
        const candidate = (count: number) => makeMiniNativeArchitecture({ ...shape, maxSequenceLength: count }, hardwareTier, 7, profile);
        const review = (native: typeof descriptor) => applyNewBrainBuildHeadroom({ ...price(native, true), nativeArchitecture: native });
        let low = Math.ceil(CONTEXT_FLOOR_TOKENS_BY_TIER[hardwareTier] / CONTEXT_TOKEN_QUANTUM);
        let high = Math.floor(shape.maxSequenceLength / CONTEXT_TOKEN_QUANTUM), admitted = 0;
        while (low <= high) {
          const middle = low + Math.floor((high - low) / 2), native = candidate(middle * CONTEXT_TOKEN_QUANTUM);
          const priced = review(native);
          if (priced.allowed && priced.context.selectedTokens === native.shape.maxSequenceLength &&
              (!selectedStorage || miniBuildSelectedDriveFits(priced, selectedStorage))) {
            admitted = middle * CONTEXT_TOKEN_QUANTUM;
            low = middle + 1;
          } else high = middle - 1;
        }
        descriptor = candidate(admitted || CONTEXT_FLOOR_TOKENS_BY_TIER[hardwareTier]);
        const priced = review(descriptor);
        result = { ...priced, mode: request.mode, context: { ...priced.context,
          autoTokens: Math.min(priced.context.autoTokens, descriptor.shape.maxSequenceLength),
          extendedTokens: descriptor.shape.maxSequenceLength,
          maximumTokens: Math.min(priced.context.maximumTokens, descriptor.shape.maxSequenceLength),
          suitableMaximumTokens: Math.min(priced.context.suitableMaximumTokens, descriptor.shape.maxSequenceLength) } };
        break;
      }
      items = Math.max(1, result.selectedItems);
      tokens = Math.max(8, result.context.selectedTokens);
      if ((items === shape.workingMemoryItems && tokens === shape.maxSequenceLength) || round === 3 ||
          request.mode === "manual" && result.context.selectedTokens === 0) break;
      descriptor = makeMiniNativeArchitecture({ ...shape, workingMemoryItems: items,
        workspaceLatents: Math.max(8, Math.floor(items / 4)), maxSequenceLength: tokens }, hardwareTier, 7, profile);
    }
    const blockers = [...result.blockers];
    if (ram?.enabled === false || chosen?.regionalExecution?.enabled || hasInvalidMiniProjectionPreferences(chosen)) {
      blockers.push("Mini Build needs its CPU RAM allocation. It supports at most one fixed compatible accelerator preference for Chat, not regional placement.");
    }
    if (options.spillStorage !== undefined || !!options.retainedContextPools?.length ||
        !selectedStorage && (configured || selectionId !== undefined)) {
      blockers.push("Mini Build needs its authorized local drive selection and Extended retained-KV policy for configured spill.");
    }
    if (request.mode === "extended" && chosen?.allowStorageSpill && chosen.autoIncreaseStorage && !selectedStorage)
      blockers.push("Disk-backed Mini Build needs a reviewed fixed primary storage pool.");
    if (selectedStorage && !miniBuildSelectedDriveFits(result, selectedStorage))
      blockers.push("Mini Build's complete primary data and nonzero retained-KV budget must fit the selected drive allocation.");
    if (descriptor.shape.workingMemoryItems !== result.selectedItems || descriptor.shape.maxSequenceLength !== result.context.selectedTokens) {
      blockers.push("The current Mini allocation does not select a stable native working-memory and context geometry.");
    }
    return this.issueMiniRamPlan({ ...result, nativeArchitecture: descriptor, allowed: result.allowed && !blockers.length, blockers }, resources, ram, selectedStorage, trainingSpill);
  }

  /** Recheck the frozen selection of a Main-owned Build before its first commit.
   * BrainService verifies the durable initializing document and missing root;
   * the Worker separately authenticates any interrupted attempt directory. */
  async planPendingMiniBuild(config: BrainConfig, trainingSourceBytes: number, brainId?: string): Promise<WorkingMemoryResourcePlan> {
    const descriptor = validateMiniNativeArchitectureDescriptor(config.nativeArchitecture);
    if (config.miniBpw !== undefined && config.miniBpw !== miniBpwForArchitecture(descriptor))
      throw new Error("Pending Mini Build requires its original sealed BPW profile.");
    const shape = descriptor.shape, controls = descriptor.constructorPlan.counts;
    if (config.architectureChoice !== "mini" ||
        !hasMiniWorkingMemoryPolicy(config.workingMemoryMode, config.extendedWorkingMemory) ||
        config.workingMemorySlots !== shape.workingMemoryItems || config.contextWindowTokens !== shape.maxSequenceLength ||
        !Number.isSafeInteger(config.storagePoolBytes) || config.storagePoolBytes < 1)
      throw new Error("Pending Mini Build requires its exact originally selected CPU geometry and primary storage pool.");
    const settings = config.deviceResources === undefined ? undefined : validateDeviceResourceSettings(config.deviceResources);
    const ram = settings?.allocations.find(entry => entry.deviceId === "ram:system"), declared = config.contextOffloadBudgetBytes ?? 0,
      logical = config.memoryOffloadBytes;
    const primaryKv = declared > 0;
    const configured = Boolean(settings?.storageDirectories.length);
    if (ram?.enabled === false || settings?.regionalExecution?.enabled ||
        hasInvalidMiniProjectionPreferences(settings) ||
        configured && (!brainId || settings?.allowStorageSpill !== true) || !Number.isSafeInteger(declared) || !Number.isSafeInteger(logical) || declared < 0 || logical < 0 ||
        (logical > 0 && settings?.allowStorageSpill !== true) ||
        (primaryKv && (config.workingMemoryMode !== "extended" || settings?.allowStorageSpill !== true || !configured && settings.autoIncreaseStorage ||
          declared < 4096 || declared % 4096 !== 0 || logical < 1)))
      throw new Error("Pending Mini Build requires its reviewed CPU, independent model/training storage, and retained-KV selection.");
    const selectedStorage = configured ? await this.miniSelectedStorage(settings!, { brainId: brainId! }) : undefined;
    const systemRamMode = ram?.mode ?? config.systemRamMode;
    const resources = await this.resources(), benchmark = await this.benchmark();
    const trainingSpill = settings?.allowStorageSpill ? miniTrainingSpillPlan(miniDescriptorPagingCensus(descriptor), {
      graphBytes: miniTrainingGraphBytes(shape.maxSequenceLength, [{ width: shape.dModel, feedForward: shape.feedForward,
        vocabSize: shape.vocabSize, workspaceSlots: shape.workspaceLatents }]),
      allocationUnitBytes: Math.max(resources.diskBlockSizeBytes ?? 4096, ...(selectedStorage?.groups.map(group => group.allocationUnitBytes) ?? [])),
      operatorSamples: shape.maxSequenceLength }) : undefined;
    const priced = planWorkingMemory({ request: {
      // Recheck the same chosen numbers, not today's Auto shape.
      mode: "manual", requestedItems: String(shape.workingMemoryItems), requestedContextTokens: String(shape.maxSequenceLength),
      acceleratorAvailable: false, systemRamMode,
      systemRamSharePercent: systemRamMode === "manual" ? ram?.percent ?? config.systemRamSharePercent : undefined,
      storagePoolMode: "manual", storagePoolBytes: String(config.storagePoolBytes), trainingSourceBytes
    }, resources, benchmark, hardwareTier: descriptor.hardwareTier,
      modelBytes: descriptor.sizing.artifactPayloadBytes + controls.rootNonweightTensorBytes + controls.externalLiquidStateBytes,
      miniTrainingMasterBytes: descriptor.sizing.trainingMasterBytes, acceleratorAvailable: false,
      autoIncreaseSystemRam: ram?.enabled === true && ram.autoIncrease,
      modelHiddenSize: shape.dModel, modelLayers: shape.layers, modelWorkspaceSlots: shape.workspaceLatents,
      fixedWorkingMemoryItems: shape.workingMemoryItems, modelContextLimitTokens: shape.maxSequenceLength,
      allowStorageSpill: false, miniPrimaryKvSpill: primaryKv, miniTrainingSpill: trainingSpill, spillStorage: selectedStorage, enforceContextFloor: true });
    const plan = primaryKv ? preserveReviewedMiniColdCapacity(priced, declared, selectedStorage) : priced;
    const storageFits = !selectedStorage || miniBuildSelectedDriveFits(plan, selectedStorage);
    const exact = plan.selectedItems === shape.workingMemoryItems && plan.context.selectedTokens === shape.maxSequenceLength &&
      plan.resources.sharedStoragePoolBytes === config.storagePoolBytes;
    const reviewed = applyNewBrainBuildHeadroom({ ...plan, nativeArchitecture: descriptor, allowed: plan.allowed && exact && storageFits,
      blockers: [...plan.blockers, ...(!exact || !storageFits ? ["Live resources do not admit the original Mini Build selection without resizing."] : [])] });
    return this.issueMiniRamPlan(reviewed, resources, ram, selectedStorage, trainingSpill);
  }

  private async planSavedMini(request: WorkingMemoryPlanRequest, options: ResourcePlannerOptions,
    primaryPlacement?: MiniConnectedRccMeasurement, selectedStorage?: AuthorizedSpillStorageSnapshot): Promise<WorkingMemoryRccPlan> {
    const { brainDirectory, config } = options;
    if (!config || !brainDirectory || !request.brainId || options.admissionScope === "capacity") {
      throw new Error("Saved Mini runtime planning requires its matching format-8 application configuration, working directory, and brain identity.");
    }
    if (["native_architecture", "architecture_choice", "config"].some(key => Object.hasOwn(config, key)))
      throw new Error("Saved Mini runtime planning cannot use alternate configuration aliases.");
    const descriptor = validateMiniNativeArchitectureDescriptor(config.nativeArchitecture);
    const shape = descriptor.shape, items = String(shape.workingMemoryItems);
    const bornBpw = miniBpwForArchitecture(descriptor);
    if ((config.miniBpw !== undefined && config.miniBpw !== bornBpw) ||
        (request.miniBpw !== undefined && request.miniBpw !== bornBpw))
      throw new Error("Saved Mini cannot switch its born BPW profile through resource settings.");
    if (request.hardwareTier === "ultra-workstation" || options.hardwareTier === "ultra-workstation")
      throw new Error("Saved Mini runtime planning cannot use the Ultra resource path.");
    if (!hasMiniWorkingMemoryPolicy(config.workingMemoryMode, config.extendedWorkingMemory) || !isMiniWorkingMemoryMode(request.mode))
      throw new Error("Saved Mini requires a matching working-memory mode and Extended policy.");
    if (config.workingMemorySlots !== shape.workingMemoryItems ||
        request.requestedItems !== undefined && positiveIntegerText(request.requestedItems) !== items)
      throw new Error("Saved Mini runtime has fixed born working-memory geometry; working items must match the descriptor.");
    const explicitContext = request.requestedContextTokens !== undefined || request.mode === "manual"
      ? Number(positiveIntegerText(request.requestedContextTokens)) : undefined;
    if (explicitContext !== undefined && (!Number.isSafeInteger(explicitContext) || explicitContext < 8) ||
        !Number.isSafeInteger(config.contextWindowTokens) || config.contextWindowTokens < 8)
      throw new Error("Saved Mini active context requires an exact whole-number selection of at least eight tokens.");
    if ([options.modelBytes, options.modelHiddenSize, options.modelLayers, options.modelWorkspaceSlots, options.modelContextGeometry,
      options.maximumPackedOwnerBytes, options.maximumNativeBufferBytes, options.nonpackedControlBytes, options.modelUpdateScratchBytes,
      options.modelContextLimitTokens, options.fixedWorkingMemoryItems, options.nativeSizingMode, options.nativePrimitiveWorkBudgetMicroseconds,
      options.basicSavedCensus].some(value => value !== undefined) || request.personalized !== undefined || (request.trainingSourceBytes ?? 0) !== 0)
      throw new Error("Saved Mini runtime planning accepts only its selected journal accounting, not fresh or foreign model overrides.");

    const rawSettings = request.deviceResources ?? config.deviceResources;
    const settings = rawSettings === undefined ? undefined : validateDeviceResourceSettings(rawSettings);
    const ram = settings?.allocations.find(entry => entry.deviceId === "ram:system");
    if (ram?.enabled === false || settings?.regionalExecution?.enabled || hasInvalidMiniProjectionPreferences(settings) ||
        options.nativeComputeDevice !== undefined && !["cpu", "cpu:0"].includes(options.nativeComputeDevice))
      throw new Error("Saved Mini needs its CPU RAM allocation and at most one fixed compatible accelerator preference for Chat, without regional placement.");
    if (settings?.allowStorageSpill && !primaryPlacement) {
      const directory = join(brainDirectory, "engine"), before = await lstat(directory, { bigint: true });
      primaryPlacement = await this.measureMiniPrimaryVolume(directory, String(before.dev));
      selectedStorage = settings.storageDirectories.length ? await this.miniSelectedStorage(settings, { brainId: request.brainId }) : undefined;
    }
    const modelStorageEnabled = primaryPlacement !== undefined && settings?.allowStorageSpill === true;
    const primaryMiniKv = modelStorageEnabled && (request.mode === "extended" || request.mode === "manual" && config.workingMemoryMode === "extended");
    const declaredKvBytes = config.contextOffloadBudgetBytes ?? 0, declaredSpill = config.memoryOffloadBytes;
    if (request.spillPoolSelectionId !== undefined || options.spillStorage !== undefined || !!options.retainedContextPools?.length ||
        !!settings?.storageDirectories.length && !selectedStorage || declaredKvBytes > 0 && !primaryMiniKv || declaredSpill > 0 && !modelStorageEnabled)
      throw new Error("Saved Mini does not admit configured spill or external storage-backed runtime capacity.");
    if (primaryPlacement && (!modelStorageEnabled || !Number.isSafeInteger(declaredKvBytes) || declaredKvBytes < 0 ||
        !Number.isSafeInteger(declaredSpill) || declaredSpill < 0 ||
        (declaredKvBytes > 0 && (config.workingMemoryMode !== "extended" || declaredKvBytes % 4096 !== 0 || declaredSpill === 0))))
      throw new Error("Primary Mini KV review requires its checked local storage preference and exact declared cold-page capacity.");

    const systemRamMode = ram?.mode ?? request.systemRamMode ?? config.systemRamMode;
    const systemRamSharePercent = systemRamMode === "manual" ? ram?.percent ?? request.systemRamSharePercent ?? config.systemRamSharePercent : undefined;
    const storagePoolMode = request.storagePoolMode ?? config.storagePoolMode;
    const storagePoolBytes = storagePoolMode === "manual" ? request.storagePoolBytes ?? String(config.storagePoolBytes) : undefined;
    if (storagePoolMode === "manual" && !Number.isSafeInteger(Number(positiveIntegerText(storagePoolBytes))))
      throw new Error("Saved Mini primary storage needs a positive exact whole-number byte ceiling.");

    const resources = primaryPlacement?.resources ?? await this.resources(),
      benchmark = primaryPlacement?.benchmark ?? await this.benchmark();
    // Close the file evidence after measurement, not before an async probe
    // that can outlive the currently selected checkpoint.
    const { descriptor: persisted, ...facts } = await readSavedMiniRuntimeShape(brainDirectory, request.brainId).catch(error => {
      if ((error as NodeJS.ErrnoException).code === "ENOENT")
        throw new Error("Saved Mini runtime needs its current authenticated journal and role files.", { cause: error });
      throw error;
    });
    if (facts.brainId !== request.brainId || persisted.sha256 !== descriptor.sha256)
      throw new Error("Saved Mini journal identity or descriptor differs from the application's stored native selection.");

    // An unloaded Settings change is a reviewed preference, not evidence the
    // older journal was already resized. Do not overwrite it in Settings.
    const savedExtended = request.mode === "extended" && config.workingMemoryMode === "extended"
      ? config.contextWindowTokens : undefined;
    let contextTokens = explicitContext ?? savedExtended ?? facts.currentContextTokens;
    // A previously authenticated tiny window is still reopenable. New
    // desktop selections observe the normal floor; intentionally small born
    // recipes keep their original lower policy.
    const desktopFloor = Math.min(CONTEXT_FLOOR_TOKENS_BY_TIER[persisted.hardwareTier], shape.maxSequenceLength);
    const contextFloorFor = (tokens: number) =>
      tokens === facts.currentContextTokens ? Math.min(desktopFloor, tokens) : desktopFloor;
    let trainingEstimate: MiniTrainingSpillPlan | undefined;
    const estimateForContext = (tokens: number) => modelStorageEnabled ? miniTrainingSpillPlan(facts.pagingCensus, {
      graphBytes: miniTrainingGraphBytes(tokens, [{ width: shape.dModel, feedForward: shape.feedForward,
        vocabSize: shape.vocabSize, workspaceSlots: shape.workspaceLatents }]),
      allocationUnitBytes: Math.max(resources.diskBlockSizeBytes ?? 4096, ...(selectedStorage?.groups.map(group => group.allocationUnitBytes) ?? [])),
      operatorSamples: tokens }) : undefined;
    const priceContext = (tokens: number) => {
      trainingEstimate = estimateForContext(tokens);
      return planWorkingMemory({ request: { mode: "auto", systemRamMode, systemRamSharePercent, storagePoolMode, storagePoolBytes },
      resources, benchmark, hardwareTier: persisted.hardwareTier,
      modelBytes: facts.packedLearnedStateBytes + facts.hostNonweightPayloadBytes,
      savedMini: { contextTokens: tokens, contextFloorTokens: contextFloorFor(tokens), selectedRoleBytes: facts.selectedRoleBytes,
        trainingMasterBytes: facts.trainingMasterBytes },
      allowStorageSpill: false, acceleratorAvailable: false, miniPrimaryKvSpill: primaryMiniKv, miniTrainingSpill: trainingEstimate, spillStorage: selectedStorage,
      maximumNativeBufferBytes: facts.pagingCensus.maximumOwnerBytes,
      autoIncreaseSystemRam: ram?.enabled === true && ram.autoIncrease,
      modelHiddenSize: shape.dModel, modelLayers: shape.layers, modelWorkspaceSlots: shape.workspaceLatents,
      fixedWorkingMemoryItems: shape.workingMemoryItems, nonpackedControlBytes: facts.hostNonweightPayloadBytes,
      minimumStoragePoolBytes: options.minimumStoragePoolBytes ?? config.storagePoolBytes, admissionScope: "existing-runtime" });
    };

    const ramLimits = (plan: WorkingMemoryResourcePlan) => {
      const evidence = plan.context.evidence;
      const { workspaceResidentBytes, residentTokenBytesPerToken, contextMetadataBytesPerToken } = evidence;
      if (workspaceResidentBytes === undefined || residentTokenBytesPerToken === undefined || contextMetadataBytesPerToken === undefined)
        throw new Error("Saved Mini cannot price an unmeasured context geometry.");
      const fixedRamBytes = plan.resources.residentFoundationBytes + workspaceResidentBytes + evidence.reservedTrainingTransferBytes
        + shape.workingMemoryItems * evidence.estimatedResidentMemoryItemBytes;
      const ramPerToken = evidence.estimatedKvActivationBytesPerToken + residentTokenBytesPerToken + contextMetadataBytesPerToken;
      return { resizeRamMaximum: safeWhole((plan.resources.currentOmniAvailableBytes - fixedRamBytes) / ramPerToken),
        existingRamMaximum: safeWhole((plan.resources.systemRamBudgetBytes - fixedRamBytes) / ramPerToken),
        selectedResidentBytes: fixedRamBytes - workspaceResidentBytes + evidence.selectedContextResidentBytes };
    };
    let plan = priceContext(contextTokens);
    // Entering Extended is an operational context proposal, never a change
    // to born items. Rechecking an already-selected Extended window retains
    // the authenticated geometry instead of rescaling it on every launch.
    if (request.mode === "extended" && config.workingMemoryMode !== "extended" && explicitContext === undefined) {
      const candidate = primaryMiniKv ? plan.context.extendedTokens : Math.min(plan.context.extendedTokens, ramLimits(plan).resizeRamMaximum);
      if (candidate > contextTokens && candidate >= desktopFloor) {
        contextTokens = candidate;
        plan = priceContext(contextTokens);
      }
    }
    const contextFloorTokens = contextFloorFor(contextTokens), resizing = contextTokens !== facts.currentContextTokens;
    const blockers = [...plan.blockers];
    let selectedDiskSpace = plan.diskSpace, selectedContext = plan.context;
    const primaryCeilingTooLarge = storagePoolMode === "manual" && Number(storagePoolBytes) > plan.resources.maximumStoragePoolBytes &&
      (config.storagePoolMode !== "manual" || Number(storagePoolBytes) !== config.storagePoolBytes);
    if (primaryCeilingTooLarge)
      blockers.push("The requested Mini primary storage ceiling exceeds measured free capacity.");
    if (contextTokens < facts.minimumContextTokens)
      blockers.push(`Saved Mini requires at least ${facts.minimumContextTokens.toLocaleString()} retained context tokens; no input was discarded.`);

    const { resizeRamMaximum, existingRamMaximum, selectedResidentBytes } = ramLimits(plan);
    if (resizing && !primaryMiniKv && contextTokens > resizeRamMaximum)
      blockers.push("The CPU context change exceeds currently available RAM with Mini's complete working items and training reserve. No spill is granted.");
    if (primaryMiniKv) {
      if (selectedResidentBytes > plan.resources.systemRamBudgetBytes || resizing && selectedResidentBytes > plan.resources.currentOmniAvailableBytes)
        blockers.push("Mini needs RAM for its resident context, complete learned workspace, and training transfer reserve.");
      if (plan.offload.pagedMemoryItems !== 0)
        blockers.push("Mini disk-backed context cannot page learned working-memory items.");
      if (request.mode === "manual") {
        const required = plan.context.evidence.contextOffloadBudgetBytes ?? 0;
        if (required > declaredKvBytes) {
          blockers.push("The saved Mini selection needs more local cold-page capacity than its reviewed KV budget.");
        } else if (declaredKvBytes > required) {
          // Physical conditions may improve after Settings. Continue to
          // price the exact durable ceiling at cold Load, rather than
          // secretly changing the policy recorded by the user.
          const disk = plan.diskSpace;
          const primaryColdBytes = minimumPrimarySpillBytes(selectedStorage, { selectedPoolBytes: plan.resources.sharedStoragePoolBytes,
            primaryRequiredBytes: disk.modelBytes + disk.checkpointBytes + disk.futureGrowthBytes + disk.operationWriteBytes },
          declaredKvBytes + plan.offload.modelOffloadScratchBytes);
          selectedDiskSpace = calculateDiskSpaceReport({ diskTotalBytes: disk.diskTotalBytes, diskFreeBytes: disk.diskFreeBytes,
            mandatoryReserveBytes: disk.mandatoryReserveBytes, components: { selectedDatasetBytes: disk.selectedDatasetBytes,
              modelBytes: disk.modelBytes, checkpointBytes: disk.checkpointBytes, maximumWorkingMemorySpillBytes: primaryColdBytes,
              futureGrowthBytes: disk.futureGrowthBytes, operationWriteBytes: disk.operationWriteBytes } });
          if (selectedDiskSpace.paused || BigInt(disk.checkpointBytes) + BigInt(declaredKvBytes) +
              BigInt(plan.offload.modelOffloadScratchBytes) > BigInt(plan.resources.sharedStoragePoolBytes))
            blockers.push("The reviewed Mini KV ceiling and complete snapshot no longer fit the selected primary storage pool.");
          selectedContext = { ...plan.context, evidence: { ...plan.context.evidence, contextOffloadBudgetBytes: declaredKvBytes } };
        }
      }
      if (selectedStorage && !miniSelectedDriveFits(selectedStorage, selectedDiskSpace.checkpointBytes, plan.resources.sharedStoragePoolBytes,
          (selectedContext.evidence.contextOffloadBudgetBytes ?? 0) + plan.offload.modelOffloadScratchBytes))
        blockers.push("Mini needs a nonzero reviewed retained-KV budget that fits its current selected drives alongside the primary checkpoint.");
    }
    const resizeFloor = Math.max(desktopFloor, facts.minimumContextTokens);
    const resizeMaximum = primaryMiniKv ? plan.context.maximumTokens : Math.min(plan.context.maximumTokens, resizeRamMaximum);
    const existingFits = facts.currentContextTokens <= (primaryMiniKv ? plan.context.maximumTokens : Math.min(plan.context.maximumTokens, existingRamMaximum));
    const ramSelectionValid = systemRamMode !== "manual" || typeof systemRamSharePercent === "number" && systemRamSharePercent >= 30 && systemRamSharePercent <= 100;
    const mayResize = !primaryCeilingTooLarge && ramSelectionValid && resizeMaximum >= resizeFloor;
    const maximumTokens = Math.max(existingFits ? facts.currentContextTokens : 0, mayResize ? resizeMaximum : 0);
    const contextResizable = mayResize && (resizeMaximum > facts.currentContextTokens || resizeFloor < facts.currentContextTokens);
    const itemsFit = plan.sliderMaximumItems >= shape.workingMemoryItems;
    // Status/Load internal calls pass exact application settings in a
    // manual-shaped recheck; only a selected context proposal changes mode.
    const mode = request.mode === "manual" && request.requestedItems !== undefined && contextTokens === config.contextWindowTokens
      ? config.workingMemoryMode : request.mode;
    const admitted = this.issueMiniRamPlan<WorkingMemoryRccPlan>({ ...plan, diskSpace: selectedDiskSpace, mode, nativeArchitecture: persisted, allowed: blockers.length === 0, blockers,
      sliderMaximumItems: itemsFit ? shape.workingMemoryItems : 0, sliderMaximumItemsText: itemsFit ? items : "0",
      suitableRange: { minimumItems: shape.workingMemoryItems, autoItems: shape.workingMemoryItems,
        maximumItems: shape.workingMemoryItems, extendedItems: shape.workingMemoryItems },
      context: { ...selectedContext, autoTokens: facts.currentContextTokens,
        extendedTokens: mode === "extended" ? contextTokens : facts.currentContextTokens, maximumTokens,
        suitableMinimumTokens: Math.max(contextFloorTokens, facts.minimumContextTokens),
        suitableMaximumTokens: Math.min(maximumTokens, Math.max(facts.currentContextTokens, plan.context.suitableMaximumTokens)) },
      savedMini: { ...facts, payloadChecksumsVerified: true, neuralEngineVerified: false, contextResizable },
      warnings: [...plan.warnings,
        "Saved Mini context is an operational CPU selection; its born descriptor and learned working-memory geometry do not change.",
        modelStorageEnabled ? selectedStorage
          ? "Only overflowing native owner, QAT and selected cold-KV pages may use the selected spill drives. Complete checkpoints stay on the original primary volume; this review does not grant a disk lease."
          : "This review prices overflowing native owner and QAT scratch beside the full snapshot on the original primary volume; it does not grant a disk lease."
          : "No runtime storage spill is granted.",
        "Journal checksums and role bytes are verified; RAM/disk fit is a planning estimate, not a neural worker load, inference, or speed check."] }, resources, ram, selectedStorage, trainingEstimate);
    if (admitted.allowed && !primaryMiniKv && !resizing && contextTokens === config.contextWindowTokens)
      this.savedSoloMiniProjectionPlans.set(admitted, persisted.sha256);
    return admitted;
  }

  private async planSavedBasicCore(request: WorkingMemoryPlanRequest, options: ResourcePlannerOptions): Promise<WorkingMemoryResourcePlan> {
    const census = requireIssuedBasicPersistedCensus(options.basicSavedCensus);
    await assertBasicPersistedCensusCurrent(census);
    const config = options.config, systemRamMode = request.systemRamMode ?? config?.systemRamMode ?? "auto";
    const storagePoolMode = request.storagePoolMode ?? config?.storagePoolMode ?? "auto";
    const resources = await this.resources();
    await assertBasicPersistedCensusCurrent(census);
    const benchmark = await this.benchmark();
    await assertBasicPersistedCensusCurrent(census);
    const profile = basicSavedResourceProfile(census);
    const plan = planWorkingMemory({ request: { ...request, acceleratorAvailable: false, systemRamMode, storagePoolMode,
      systemRamSharePercent: request.systemRamSharePercent ?? (systemRamMode === "manual" ? config?.systemRamSharePercent : undefined),
      storagePoolBytes: request.storagePoolBytes ?? (storagePoolMode === "manual" && config?.storagePoolBytes ? String(config.storagePoolBytes) : undefined) },
      resources, benchmark, hardwareTier: census.descriptor.hardwareTier, modelBytes: census.selectedCheckpointBytes,
      architectureProfile: profile, acceleratorAvailable: false,
      modelHiddenSize: census.descriptor.shape.dModel, modelLayers: census.currentLayers,
      modelContextGeometry: census.contextGeometry,
      modelWorkspaceSlots: census.bornWorkspaceLatents, fixedWorkingMemoryItems: census.currentWorkingMemoryItems,
      maximumNativeBufferBytes: census.maximumNativeBufferBytes, maximumPackedOwnerBytes: census.maximumOwnerPayloadBytes,
      nonpackedControlBytes: census.nonweightTensorBytes, modelUpdateScratchBytes: census.updateScratchBytes,
      retainedContextPools: options.retainedContextPools, spillStorage: options.spillStorage, allowStorageSpill: options.allowStorageSpill,
      modelContextLimitTokens: options.modelContextLimitTokens,
      minimumStoragePoolBytes: options.minimumStoragePoolBytes ?? (storagePoolMode === "auto" ? config?.storagePoolBytes : undefined),
      admissionScope: options.admissionScope ?? "existing-runtime", enforceContextFloor: true });
    const retained = plan.context.selectedTokens >= census.minimumContextTokens;
    await assertBasicPersistedCensusCurrent(census);
    return { ...plan, nativeArchitecture: census.descriptor, allowed: false,
      blockers: [...plan.blockers, ...(retained ? [] : ["Selected Basic context is below its actual saved retained-input usage; no learned owner was resized or reinitialized."])],
      warnings: [...plan.warnings,
        "Saved Basic counts come from the actual selected MSS physical headers and current sparse/growth geometry. RCC does not scan/authenticate learned payload hashes or grant Source execution; the neural loader performs byte authentication. The unchanged descriptor records birth; reserves are not an OS RSS, throughput, device-fit or integration proof."] };
  }
}
