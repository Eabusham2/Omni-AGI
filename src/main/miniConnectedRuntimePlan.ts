/** Main-side, read-only RCC evidence for a saved private Mini format-9 Root.
 * Neither this plan nor its private file witness grants Worker ownership. */
import { createHash, randomUUID } from "node:crypto";
import { constants, type BigIntStats } from "node:fs";
import { lstat, mkdir, open, opendir, realpath, rename, rm, type FileHandle } from "node:fs/promises";
import { basename, dirname, join, resolve, sep } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { hasMiniWorkingMemoryPolicy } from "../shared/brainArchitecture";
import type { AuthorizedSpillStorageSnapshot, DeviceResourceSettings } from "../shared/deviceResources";
import { miniBpwPresetsForRegions, type MiniBpwPreset } from "../shared/miniBpw";
import type { MiniRegionalProjection } from "../shared/miniRegionalProjection";
import type { StandardHardwareTier, WorkingMemoryResourcePlan } from "../shared/types";
import { canonicalBasicData } from "./basicNativeArchitecture";
import type { NativeContextGeometry } from "./connectedResourceProfile";
import { validateDeviceResourceSettings } from "./deviceResourcePlan";
import { hasInvalidMiniProjectionPreferences } from "./miniConnectedCudaChat";
import { decodeMiniRegionalCudaProjectionCohort, selectMiniRegionalCudaProjectionCohort, selectMiniRegionalProjection } from "./miniRegionalProjection";
import { calculateDiskSpaceReport } from "./diskSpace";
import { checkedMiniExpertInventory, checkedMiniNapControlNames } from "./miniExpertGrowth";
import { checkedMiniConnectedBestWork } from "./miniConnectedBestWork";
import { withoutNativeHistory } from "./exportHistory";
import { keepMiniConnectedExportMember, rebindMiniConnectedExportRoot, writeEmptyMiniConnectedExportStore } from "./miniConnectedExportHistory";
import { checkedMiniConnectedReplayEvidence } from "./miniConnectedReplayScope";
import { selectedMiniConnectedCapsuleFiles, selectedMiniConnectedDiagnosticFiles } from "./miniConnectedHistoricalExecution";
import { MINI_CONNECTED_EXPERT_GROWTH_FIELD, checkedMiniConnectedExpertGrowth, type MiniConnectedExpertGrowth } from "./miniConnectedExpertGrowthState";
import { MINI_CONNECTED_ATTENTION_FIELD, checkedMiniConnectedFreshAttention } from "./miniConnectedFreshAttention";
import { MINI_CONNECTED_SOURCE_FENCE, checkedMiniConnectedSourceFence } from "./miniConnectedUnlearningFence";
import { MINI_CONNECTED_NAP_EVALUATION, MINI_CONNECTED_NAP_MANIFESTS, checkedMiniConnectedNapEvaluation,
  requireMiniConnectedNapManifestFiles } from "./miniConnectedNapEvaluation";
import { MINI_NATIVE_RUNTIME_PROFILE, MINI_POOLED_RUNTIME_PROFILE, miniFactorLayout, miniFactorLayouts, miniMinimumFactorLayout, miniRankOneFactorLayout,
  type MiniFactorPlan, type MiniFactorSizing, type MiniNativeArchitectureDescriptor } from "./miniNativeArchitecture";
import { normalizedMiniLearnedPayload, type NormalizedMiniLearnedPayload } from "./miniLearnedPayloadSeal";
import { readSavedMiniArchiveJournal } from "./miniOmniArchive";
import { canonicalNativeJsonMember, omitNativeJsonObjectMember, rewriteNativeJsonValues } from "./nativeJsonValues";
import { planWorkingMemory, type ResourceSnapshot, type StorageBenchmark } from "./resourcePlanner";
import { demandAllocationIncrease } from "./demandAllocation";
import { authorizedSpillCapacity, minimumPrimarySpillBytes } from "./authorizedSpillCapacity";
import { combineMiniPagingCensus, miniPagingCensus, miniOwnerOperatorKind, miniTrainingGraphBytes, miniTrainingSpillPlan,
  type MiniPagingCensus, type MiniPagingOwnerCensus, type MiniTrainingSpillPlan } from "./miniTrainingSpillPlan";
import type { SavedMiniRuntimeShape } from "./savedRuntimeShape";
import { sqliteFilename } from "./sqliteFilename";
import { admitWholeBrainCatalogMemory, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

type Row = Record<string, unknown>;
const ROOT = "omni-mini-connected-engine", BANK = "omni-mini-connected-link-bank-1";
const STAGE = "engine/mini-connected-sources", STAGE_MANIFEST = `${STAGE}/mini-connected-sources.json`;
const ROOT_FILE = "engine/brain.json";
const BIRTH_ROOT_FILE = "engine/mini-connected-origin.json";
type SelectedRootFile = typeof ROOT_FILE | typeof BIRTH_ROOT_FILE;
const WINDOW = 65536;
const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const SHA = /^[a-f0-9]{64}$/;
const BANK_PATH = /^mini-connected-banks\/[a-f0-9]{32}\.safetensors$/;
const OVERLAY_PATH = /^mini-connected-live\/([a-f0-9]{32})\/(0|[1-9][0-9]*)-(core|activity)\.safetensors$/;
const APPLICATION_PATH = /^mini-connected-state\/([a-f0-9]{32})\/(conversation|replay|working)\.sqlite3$/;
const APPLICATION_ROLES = ["conversation", "replay", "working"] as const;
const EXECUTION_FIELD = "connectedExecution", EXECUTION_FORMAT = "omni-mini-connected-execution-selection";
const DEPTH_FIELD = "depthGrowth", DEPTH_FORMAT = "omni-mini-connected-depth-growth";
export const MINI_CONNECTED_ROUTER_GROWTH_FIELD = "routerGrowth";
const ROUTER_GROWTH_FORMAT = "omni-mini-connected-router-growth";
const ROUTER_ACTIVITY_F32 = ["population.membrane", "population.spike_count", "synapses.pre_trace", "synapses.post_trace"] as const;
const ROUTER_ACTIVITY_I64 = ["synapses.plasticity_events", "synapses.decay_cycles", "active_prefix_neurons", "region_ends"] as const;
const TIERS = ["micro", "personal", "gpu", "workstation"] as const;
const ROLE_NAMES = ["core", "plasticity", "optimizer"] as const;
const DTYPE = new Map(Object.entries({ BOOL: 1, U8: 1, I8: 1, I16: 2, I32: 4, I64: 8, F16: 2, BF16: 2, F32: 4, F64: 8 }));
const exact = (value: bigint): number => {
  if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("Connected Mini RCC byte arithmetic exceeds an exact safe integer.");
  return Number(value);
};
const plus = (...values: number[]) => exact(values.reduce((total, value) => total + BigInt(value), 0n));
const times = (...values: number[]) => exact(values.reduce((total, value) => total * BigInt(value), 1n));
const count = (value: unknown, minimum = 0): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= minimum;
const sha = (value: unknown): value is string => typeof value === "string" && SHA.test(value);
const id = (value: unknown): value is string => typeof value === "string" && ID.test(value);
const digest = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
const stamp = (info: BigIntStats) => [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");
const directoryIdentity = (info: BigIntStats) => [info.dev, info.ino, info.birthtimeNs].join(":");
const row = (value: unknown): Row => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Connected Mini selected metadata is not an owned record.");
  return value as Row;
};
const keys = (value: Row, wanted: readonly string[]) => Object.keys(value).length === wanted.length && wanted.every(key => Object.hasOwn(value, key));
const canonical = (raw: string): string => canonicalNativeJsonMember(`{"body":${raw}}`, "body");
const utf8 = (raw: Buffer) => new TextDecoder("utf-8", { fatal: true }).decode(raw);
const json = (raw: string): Row => row(JSON.parse(canonical(raw)));
const same = (left: unknown, right: unknown) => canonicalBasicData(left) === canonicalBasicData(right);

interface Receipt { path: string; sha256: string; bytes: number }
type ApplicationState = Record<(typeof APPLICATION_ROLES)[number], Receipt>;
interface Role extends Receipt { tensorCount: number }
interface Region {
  sourceId: string; sourceFormatVersion: 8; path: string; hardwareTier: StandardHardwareTier;
  dModel: number; vsaDimensions: number; nativeArchitectureSha256: string; rootSha256: string; stateGeneration: string;
  generationManifestSha256: string; parameterChecksum: string; originRootSha256: string | null;
  roles: Record<(typeof ROLE_NAMES)[number], Role>; closureSha256: string; fileCount: number;
}
type LinkKind = "regional-recall" | "action-argument" | "workspace" | "cortical" | "modality-selector";
interface Link {
  kind: LinkKind; name: string; rows: number; columns: number; bias: boolean; ranks: number[]; payloadBytes: number;
  initialization: "littlebit-zero-v1" | "littlebit-dual-svid-f16-v1"; source?: number; target?: number;
}
export interface MiniConnectedInheritedModalitySelector {
  sourceGraphId: string; sourceArchitectureSha256: string; sourceRootSha256: string;
  firstRegion: number; regionCount: number; selector: Link;
}
/** The engine's exact parsed descriptor, not the solo Mini constructor shape. */
export interface MiniConnectedNativeArchitectureDescriptor {
  format: "omni-main-selected-native-architecture";
  formatVersion: 9;
  architecture: "OmniCortex";
  architectureChoice: "mini";
  hardwareTier: StandardHardwareTier;
  externalPretrainedWeights: false;
  runtimeProfile: "native-mini-connected-littlebit-f16-v1";
  qualityEvidence: "unmeasured-native-quality-deferred";
  graphId: string;
  shape: { regions: number; dModel: number; vsaDimensions: number; vocabSize: 261 };
  regions: Region[];
  links: Link[];
  modalitySelector: Link;
  inheritedModalitySelectors?: MiniConnectedInheritedModalitySelector[];
  sha256: string;
}
interface Descriptor {
  graphId: string; hardwareTier: StandardHardwareTier; regions: Region[]; roles: Link[]; sha256: string;
  width: number; vsaDimensions: number;
  wire: MiniConnectedNativeArchitectureDescriptor;
}
interface Selection { bank: Receipt; overlays: { core: Receipt; activity: Receipt }[]; applicationState?: ApplicationState;
  expertGrowth?: ReturnType<typeof checkedMiniConnectedExpertGrowth>;
  depthGrowth?: MiniConnectedDepthGrowth;
  routerGrowth?: MiniConnectedRouterGrowth;
  napEvaluation?: ReturnType<typeof checkedMiniConnectedNapEvaluation> }

type RouterPopulation = Readonly<{ neurons: number; planSha256: string }>;
export interface MiniConnectedRouterGrowth {
  readonly format: typeof ROUTER_GROWTH_FORMAT; readonly version: 1;
  readonly regions: readonly Readonly<{ parentRootSha256: string; populations: readonly RouterPopulation[] }>[];
}

export function checkedMiniConnectedRouterGrowth(value: unknown, parentRoots: readonly string[]): MiniConnectedRouterGrowth {
  const root = row(value);
  if (!keys(root, ["format", "version", "regions"]) || root.format !== ROUTER_GROWTH_FORMAT || root.version !== 1 ||
      !Array.isArray(root.regions) || parentRoots.length < 2 || root.regions.length !== parentRoots.length)
    throw new Error("Connected Mini router growth has another format or original regional owner closure.");
  const regions = root.regions.map((value, index) => {
    const region = row(value), parentRootSha256 = parentRoots[index]!;
    if (!keys(region, ["parentRootSha256", "populations"]) || !sha(parentRootSha256) || region.parentRootSha256 !== parentRootSha256 ||
        !Array.isArray(region.populations)) throw new Error("Connected Mini router growth changed its ordered original regional owners.");
    const populations = region.populations.map(value => {
      const selected = row(value);
      if (!keys(selected, ["neurons", "planSha256"]) || !count(selected.neurons, 1) || !sha(selected.planSha256))
        throw new Error("Connected Mini router growth omitted its exact selected population plan.");
      return { neurons: selected.neurons, planSha256: selected.planSha256 };
    });
    populations.reduce((total, next) => plus(total, next.neurons), 0);
    return { parentRootSha256, populations };
  });
  if (!regions.some(region => region.populations.length)) throw new Error("Connected Mini router growth selected an empty frontier.");
  return { format: ROUTER_GROWTH_FORMAT, version: 1, regions };
}

export function miniRouterPackedPopulationPlanSha256(originalPlanSha256: string, ideaDim: number, ordinal: number, neurons: number) {
  if (!sha(originalPlanSha256) || !count(ideaDim, 1) || !count(ordinal) || !count(neurons, 1))
    throw new Error("Connected Mini router growth needs exact positive original packed geometry.");
  const modulePath = `router.growth.${ordinal}`;
  return digest(canonicalBasicData({ format: "omni-mini-router-packed-population", version: 1, originalPlanSha256,
    declaration: { modulePath, ideaDim, neurons, temporal: "inherit-original-lif-and-stdp" }, outwardBirth: "zero-projection-and-bias",
    packed: {
      [`${modulePath}.input_projection`]: { rows: neurons, columns: ideaDim, ranks: [1] },
      [`${modulePath}.output_projection`]: { rows: ideaDim, columns: neurons, ranks: [1] }
    }
  }));
}

interface MiniConnectedDepthEntry {
  readonly regionIndex: number;
  readonly parentRootSha256: string; readonly retainedLayers: number; readonly currentLayers: number;
}
type MiniConnectedDepthGrowth = Readonly<{ format: typeof DEPTH_FORMAT; version: 1 }> & MiniConnectedDepthEntry |
  Readonly<{ format: typeof DEPTH_FORMAT; version: 2; regions: readonly MiniConnectedDepthEntry[] }>;
const miniDepthEntries = (value: MiniConnectedDepthGrowth | undefined): readonly MiniConnectedDepthEntry[] =>
  value?.version === 2 ? value.regions : value ? [{ regionIndex: value.regionIndex, parentRootSha256: value.parentRootSha256,
    retainedLayers: value.retainedLayers, currentLayers: value.currentLayers }] : [];

/** Validate closed depth receipt coordinates. File review still checks actual retained layers. */
export function checkedMiniConnectedDepthSelection(value: unknown, descriptor: MiniConnectedNativeArchitectureDescriptor): MiniConnectedDepthGrowth {
  const depth = row(value), entryKeys = ["regionIndex", "parentRootSha256", "retainedLayers", "currentLayers"];
  const entry = (coordinate: Row): MiniConnectedDepthEntry => {
    const { regionIndex, parentRootSha256, retainedLayers, currentLayers } = coordinate;
    if (!count(regionIndex) || !sha(parentRootSha256) || descriptor.regions[regionIndex]?.rootSha256 !== parentRootSha256 ||
        !count(retainedLayers) || !count(currentLayers, plus(retainedLayers, 1)))
      throw new Error("Connected Mini depth growth needs its exact selected regional ancestor and append frontier.");
    return { regionIndex, parentRootSha256, retainedLayers, currentLayers };
  };
  if (depth.format !== DEPTH_FORMAT) throw new Error("Connected Mini depth growth needs its exact selected append frontier.");
  if (depth.version === 1 && keys(depth, ["format", "version", ...entryKeys])) return { format: DEPTH_FORMAT, version: 1, ...entry(depth) };
  if (depth.version !== 2 || !descriptor.inheritedModalitySelectors || !keys(depth, ["format", "version", "regions"]) ||
      !Array.isArray(depth.regions) || !depth.regions.length || depth.regions.length > descriptor.regions.length)
    throw new Error("Connected Mini multiple depth frontiers require its exact grouped merge architecture.");
  const regions = depth.regions.map(value => {
    const coordinate = row(value);
    if (!keys(coordinate, entryKeys)) throw new Error("Connected Mini grouped depth growth has an invalid retained ancestor.");
    return entry(coordinate);
  });
  if (regions.some((coordinate, index) => index > 0 && regions[index - 1]!.regionIndex >= coordinate.regionIndex))
    throw new Error("Connected Mini grouped depth frontier repeats or reorders a region.");
  return { format: DEPTH_FORMAT, version: 2, regions };
}

function receipt(value: unknown, fields = ["path", "sha256", "bytes"]): Receipt {
  const data = row(value);
  if (!keys(data, fields) || typeof data.path !== "string" || !sha(data.sha256) || !count(data.bytes, 1)) {
    throw new Error("Invalid Connected Mini selected file receipt.");
  }
  return { path: data.path, sha256: data.sha256, bytes: data.bytes };
}

function inspectDescriptor(raw: string, brainId: string): Descriptor {
  const d = json(raw), { regions, sha256: architectureSha256 } = d;
  const grouped = Object.hasOwn(d, "inheritedModalitySelectors");
  if (!keys(d, ["format", "formatVersion", "architecture", "architectureChoice", "hardwareTier", "externalPretrainedWeights",
      "runtimeProfile", "qualityEvidence", "graphId", "shape", "regions", "links", "modalitySelector", "sha256",
      ...(grouped ? ["inheritedModalitySelectors"] : [])]) ||
      canonical(raw) !== canonicalBasicData(d) || d.format !== "omni-main-selected-native-architecture" || d.formatVersion !== 9 ||
      d.architecture !== "OmniCortex" || d.architectureChoice !== "mini" || d.runtimeProfile !== "native-mini-connected-littlebit-f16-v1" ||
      d.externalPretrainedWeights !== false || d.qualityEvidence !== "unmeasured-native-quality-deferred" || d.graphId !== brainId ||
      !sha(architectureSha256) || !Array.isArray(regions) || regions.length < 2 || !Array.isArray(d.links) ||
      d.links.length !== regions.length + 3 * regions.length * (regions.length - 1)) throw new Error("Invalid saved Mini format-9 descriptor identity.");
  const { sha256: _seal, ...body } = d;
  if (digest(canonicalBasicData(body)) !== architectureSha256) throw new Error("Connected Mini descriptor checksum differs.");
  const seen = new Set([brainId]);
  let tier = -1;
  const checked = regions.map((value, index): Region => {
    const source = row(value), t = TIERS.indexOf(source.hardwareTier as StandardHardwareTier);
    if (!keys(source, ["sourceId", "sourceFormatVersion", "path", "hardwareTier", "dModel", "vsaDimensions", "fileCount", "roles",
        "nativeArchitectureSha256", "rootSha256", "stateGeneration", "generationManifestSha256", "parameterChecksum", "closureSha256", "originRootSha256"]) ||
        source.sourceFormatVersion !== 8 || !id(source.sourceId) || seen.has(source.sourceId) || source.path !== `regions/${index}/engine` ||
        t < 0 || !count(source.dModel, 1) || !count(source.vsaDimensions, 1) || !count(source.fileCount, 1) ||
        [source.nativeArchitectureSha256, source.rootSha256, source.stateGeneration, source.generationManifestSha256,
          source.parameterChecksum, source.closureSha256].some(value => !sha(value)) || source.originRootSha256 !== null && !sha(source.originRootSha256)) {
      throw new Error("Connected Mini descriptor lost a distinct format-8 selected source.");
    }
    const roles = row(source.roles);
    if (!keys(roles, ROLE_NAMES)) throw new Error("Connected Mini source lost its original MSS roles.");
    for (const name of ROLE_NAMES) {
      const spec = row(roles[name]), seal = receipt(spec, ["path", "sha256", "bytes", "tensorCount"]);
      if (seal.path !== `blobs/${seal.sha256}.safetensors` || !count(spec.tensorCount)) throw new Error("Connected Mini retained role is not content addressed.");
    }
    seen.add(source.sourceId); tier = Math.max(tier, t);
    return source as unknown as Region;
  });
  const width = plus(...checked.map(item => item.dModel)), vsaDimensions = plus(...checked.map(item => item.vsaDimensions));
  const layout = (kind: LinkKind, name: string, rows: number, columns: number, source?: number, target?: number): Link => {
    const f = miniFactorLayout(rows, columns), bias = kind === "modality-selector";
    return { kind, name, rows, columns, bias, ranks: Array.from({ length: f.parts }, () => f.rank),
      payloadBytes: plus(f.packedCodeBytes, f.scaleBytes, bias ? times(rows, 2) : 0),
      initialization: source !== target ? "littlebit-zero-v1" : "littlebit-dual-svid-f16-v1",
      ...(source === undefined ? {} : { source, target }) };
  };
  const links = checked.map((source, index) => layout("regional-recall", `decoder.regions.${index}.recall_projection`,
    source.vsaDimensions, source.dModel, index, index));
  for (const [kind, path] of [["action-argument", "action_argument_head.transition.exchange"],
    ["workspace", "workspace_exchange"], ["cortical", "cortical_exchange"]] as const) {
    for (const [target, incoming] of checked.entries()) for (const [source, outgoing] of checked.entries()) {
      if (source !== target) links.push(layout(kind, `decoder.${path}.bridges.r${source}_to_r${target}`,
        incoming.dModel, outgoing.dModel, source, target));
    }
  }
  const selector = layout("modality-selector", "modalities.selector", checked.length, width);
  const inherited: Link[] = [];
  if (grouped) {
    if (!Array.isArray(d.inheritedModalitySelectors) || !d.inheritedModalitySelectors.length)
      throw new Error("Connected Mini inherited selector geometry needs a closed nonempty group set.");
    selector.initialization = "littlebit-zero-v1";
    const owners = new Set([brainId.toUpperCase()]), spans: Array<readonly [number, number]> = [];
    for (const [index, value] of d.inheritedModalitySelectors.entries()) {
      const group = row(value), { sourceGraphId, firstRegion: first, regionCount } = group;
      if (!keys(group, ["sourceGraphId", "sourceArchitectureSha256", "sourceRootSha256", "firstRegion", "regionCount", "selector"]) ||
          !id(sourceGraphId) || owners.has(sourceGraphId.toUpperCase()) || !sha(group.sourceArchitectureSha256) || !sha(group.sourceRootSha256) ||
          !count(first) || !count(regionCount, 2) || regionCount >= checked.length || first > checked.length - regionCount)
        throw new Error("Connected Mini inherited selector geometry lost its exact parent and region span.");
      const last = first + regionCount, role = row(group.selector);
      if (spans.some(([a, b]) => a === first && b === last || a < first && first < b && b < last || first < a && a < last && last < b) ||
          role.initialization !== "littlebit-zero-v1" && role.initialization !== "littlebit-dual-svid-f16-v1")
        throw new Error("Connected Mini inherited selector geometry repeats or crosses its original region span.");
      const expected = layout("modality-selector", `modalities.inherited_selectors.${index}`, regionCount,
        plus(...checked.slice(first, last).map(region => region.dModel)));
      expected.initialization = role.initialization;
      if (!same(role, expected)) throw new Error("Connected Mini inherited selector shape differs from its original geometry.");
      spans.push([first, last]); owners.add(sourceGraphId.toUpperCase()); inherited.push(expected);
    }
  }
  if (d.hardwareTier !== TIERS[tier] || !same(d.shape, { regions: checked.length, dModel: width, vsaDimensions, vocabSize: 261 }) ||
      !same(d.links, links) || !same(d.modalitySelector, selector)) throw new Error("Connected Mini descriptor changed the original widths or directed LittleBit bank.");
  return { graphId: brainId, hardwareTier: TIERS[tier]!, regions: checked, roles: [...links, selector, ...inherited], sha256: architectureSha256,
    width, vsaDimensions, wire: d as unknown as MiniConnectedNativeArchitectureDescriptor };
}

/** Metadata classification only, never a worker admission or proof of a native payload. */
export function checkedMiniConnectedArchitectureDescriptor(value: unknown, brainId: string): MiniConnectedNativeArchitectureDescriptor {
  return freezeData(inspectDescriptor(canonicalBasicData(value), brainId).wire);
}

/** Distinguish the sources of the latest merge from its flattened solo leaves. */
export function miniConnectedImmediateMergeParents(descriptor: MiniConnectedNativeArchitectureDescriptor): string[] {
  return miniConnectedImmediateMergeSources(descriptor).map(parent => parent.brainId);
}

export function miniConnectedImmediateMergeSources(descriptor: MiniConnectedNativeArchitectureDescriptor):
  { brainId: string; rootSha256: string }[] {
  const groups = descriptor.inheritedModalitySelectors;
  if (!groups) return descriptor.regions.map(region => ({ brainId: region.sourceId, rootSha256: region.rootSha256 }));
  const direct = groups.filter(group => !groups.some(parent => parent !== group && parent.firstRegion <= group.firstRegion &&
    parent.firstRegion + parent.regionCount >= group.firstRegion + group.regionCount));
  const start = new Map(direct.map(group => [group.firstRegion, group]));
  const parents = [];
  for (let i = 0; i < descriptor.regions.length;) {
    const group = start.get(i);
    const region = descriptor.regions[i]!;
    parents.push(group ? { brainId: group.sourceGraphId, rootSha256: group.sourceRootSha256 }
      : { brainId: region.sourceId, rootSha256: region.rootSha256 });
    i += group?.regionCount ?? 1;
  }
  return parents;
}

function applicationSelection(value: unknown): ApplicationState {
  const data = row(value);
  if (!keys(data, APPLICATION_ROLES)) throw new Error("Connected Mini must select exactly three application SQLite roles.");
  let cohort: string | undefined;
  const parse = (role: (typeof APPLICATION_ROLES)[number]) => {
    const selected = receipt(data[role]), path = APPLICATION_PATH.exec(selected.path);
    if (!path || path[2] !== role || selected.bytes < 100 || cohort !== undefined && path[1] !== cohort) {
      throw new Error("Connected Mini application SQLite paths must bind one exact role cohort.");
    }
    cohort = path[1];
    return selected;
  };
  return { conversation: parse("conversation"), replay: parse("replay"), working: parse("working") };
}

function selectedRoot(raw: string, descriptor: Descriptor): Selection {
  const root = json(raw), hasOverlays = Object.hasOwn(root, "selectedRegions"), hasApplicationState = Object.hasOwn(root, "applicationState");
  const hasGrowth = Object.hasOwn(root, MINI_CONNECTED_EXPERT_GROWTH_FIELD);
  const hasDepth = Object.hasOwn(root, DEPTH_FIELD);
  const hasRouter = Object.hasOwn(root, MINI_CONNECTED_ROUTER_GROWTH_FIELD);
  const hasAttention = Object.hasOwn(root, MINI_CONNECTED_ATTENTION_FIELD);
  const hasSourceFence = Object.hasOwn(root, MINI_CONNECTED_SOURCE_FENCE);
  const hasNapEvaluation = Object.hasOwn(root, MINI_CONNECTED_NAP_EVALUATION);
  if (!keys(root, ["format", "formatVersion", "brain_id", "architectureSha256", "selectedLinkBank",
      ...(hasOverlays ? ["selectedRegions"] : []), ...(hasApplicationState ? ["applicationState"] : []),
      ...(hasGrowth ? [MINI_CONNECTED_EXPERT_GROWTH_FIELD] : []), ...(hasAttention ? [MINI_CONNECTED_ATTENTION_FIELD] : []),
      ...(hasDepth ? [DEPTH_FIELD] : []), ...(hasRouter ? [MINI_CONNECTED_ROUTER_GROWTH_FIELD] : []),
      ...(hasSourceFence ? [MINI_CONNECTED_SOURCE_FENCE] : []),
      ...(hasNapEvaluation ? [MINI_CONNECTED_NAP_EVALUATION] : [])]) ||
      canonical(raw) !== canonicalBasicData(root) || root.format !== ROOT || root.formatVersion !== 1 || root.brain_id !== descriptor.graphId ||
      root.architectureSha256 !== descriptor.sha256) throw new Error("Connected Mini Root changed its graph or format-9 descriptor.");
  const bank = receipt(root.selectedLinkBank, ["path", "sha256", "bytes", "format", "descriptorSha256"]);
  const binding = row(root.selectedLinkBank);
  if (!BANK_PATH.test(bank.path) || binding.format !== BANK || binding.descriptorSha256 !== descriptor.sha256) {
    throw new Error("Connected Mini Root did not select a bank for this exact graph.");
  }
  const overlays = hasOverlays ? root.selectedRegions : [];
  if (!Array.isArray(overlays) || overlays.length !== 0 && overlays.length !== descriptor.regions.length) throw new Error("Connected Mini has an incomplete live region selection.");
  if (hasAttention) {
    checkedMiniConnectedFreshAttention(root[MINI_CONNECTED_ATTENTION_FIELD]);
    if (!overlays.length || !hasApplicationState) throw new Error("Connected Mini Fresh Attention needs the same selected regional and application state.");
  }
  if (hasSourceFence) {
    checkedMiniConnectedSourceFence(root[MINI_CONNECTED_SOURCE_FENCE]);
    if (!hasAttention || !hasApplicationState) throw new Error("Connected Mini source exclusions need their selected attention and application state.");
  }
  const expertGrowth = hasGrowth ? checkedMiniConnectedExpertGrowth(root[MINI_CONNECTED_EXPERT_GROWTH_FIELD],
    descriptor.regions.map(region => region.rootSha256)) : undefined;
  if (expertGrowth && (!overlays.length || !hasApplicationState))
    throw new Error("Connected Mini expert growth needs the joint selected regional and replay state.");
  const depthGrowth = hasDepth ? checkedMiniConnectedDepthSelection(root[DEPTH_FIELD], descriptor.wire) : undefined;
  if (depthGrowth && (!overlays.length || !hasApplicationState))
    throw new Error("Connected Mini depth growth needs its exact selected regional and application frontiers.");
  const routerGrowth = hasRouter ? checkedMiniConnectedRouterGrowth(root[MINI_CONNECTED_ROUTER_GROWTH_FIELD],
    descriptor.regions.map(region => region.rootSha256)) : undefined;
  if (routerGrowth && (!overlays.length || !hasApplicationState))
    throw new Error("Connected Mini router growth needs its exact selected regional and application frontiers.");
  const napEvaluation = hasNapEvaluation ? checkedMiniConnectedNapEvaluation(root[MINI_CONNECTED_NAP_EVALUATION], descriptor.graphId, descriptor.sha256) : undefined;
  if (napEvaluation && !hasApplicationState) throw new Error("Connected Mini Nap registration needs its exact selected application owner.");
  let cohort: string | undefined;
  return { bank, ...(hasApplicationState ? { applicationState: applicationSelection(root.applicationState) } : {}),
    ...(expertGrowth ? { expertGrowth } : {}), ...(depthGrowth ? { depthGrowth } : {}), ...(routerGrowth ? { routerGrowth } : {}),
    ...(napEvaluation ? { napEvaluation } : {}), overlays: overlays.map((value, index) => {
    const entry = row(value), region = descriptor.regions[index]!;
    if (!keys(entry, ["index", "parentRootSha256", "core", "activity"]) || entry.index !== index || entry.parentRootSha256 !== region.rootSha256) {
      throw new Error("Connected Mini live region lost its exact retained ancestor.");
    }
    const check = (kind: "core" | "activity") => {
      const role = receipt(entry[kind]), match = OVERLAY_PATH.exec(role.path);
      if (!match || match[2] !== String(index) || match[3] !== kind || cohort !== undefined && match[1] !== cohort) {
        throw new Error("Connected Mini Root mixed different regional save cohorts.");
      }
      cohort = match[1];
      return role;
    };
    const core = check("core"), activity = check("activity");
    if (activity.bytes > plus(WINDOW, times(region.dModel, 4))) throw new Error("Connected Mini selected activity exceeds its original geometry.");
    return { core, activity };
  }) };
}

class JournalFiles {
  readonly identities = new Map<string, string>();
  private window: Buffer | undefined;
  constructor(readonly root: string, readonly requestedPath: string, readonly options: WholeBrainCatalogReadOptions,
    readonly selectedFiles?: Map<string, number>, private readonly rootFile: SelectedRootFile = ROOT_FILE) {}

  async owned(relative: string, directory: boolean): Promise<{ path: string; info: BigIntStats }> {
    const parts = relative ? relative.split("/") : [];
    if (parts.some(part => !part || part === "." || part === ".." || /[\\:\0]/.test(part))) throw new Error("Unsafe Connected Mini journal path.");
    let path = this.root, info!: BigIntStats;
    for (let index = 0; index <= parts.length; index++) {
      this.options.signal?.throwIfAborted();
      if (index) path = join(path, parts[index - 1]!);
      info = await lstat(path, { bigint: true });
      if (info.isSymbolicLink() || (directory || index < parts.length ? !info.isDirectory() : !info.isFile())) {
        throw new Error("Connected Mini journal path is linked, special, or outside its owned file scope.");
      }
      const before = this.identities.get(path), current = stamp(info);
      if (before !== undefined && before !== current) throw new Error("Connected Mini saved files changed during RCC planning.");
      this.identities.set(path, current);
    }
    if (!directory) this.selectedFiles?.set(relative, exact(info.size));
    return { path, info };
  }

  async read<T>(relative: string, source: (fd: FileHandle, bytes: number) => Promise<T>): Promise<T> {
    const { path, info } = await this.owned(relative, false);
    const fd = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
    try {
      if (stamp(await fd.stat({ bigint: true })) !== stamp(info)) throw new Error("Connected Mini selected file changed before read.");
      const value = await source(fd, exact(info.size));
      if (stamp(await fd.stat({ bigint: true })) !== stamp(info)) throw new Error("Connected Mini selected file changed during read.");
      await this.owned(relative, false);
      return value;
    } finally { await fd.close(); }
  }

  async fill(file: FileHandle, buffer: Buffer, start: number): Promise<void> {
    for (let offset = 0; offset < buffer.length;) {
      this.options.signal?.throwIfAborted();
      const { bytesRead } = await file.read(buffer, offset, Math.min(WINDOW, buffer.length - offset), start + offset);
      if (bytesRead === 0) throw new Error("Connected Mini selected file shortened during verification.");
      offset += bytesRead;
    }
  }

  async hash(file: FileHandle, start: number, bytes: number): Promise<string> {
    const window = this.window ??= Buffer.alloc(WINDOW), value = createHash("sha256");
    for (let offset = 0; offset < bytes;) {
      const chunk = window.subarray(0, Math.min(window.length, bytes - offset));
      await this.fill(file, chunk, start + offset); value.update(chunk); offset += chunk.length;
    }
    return value.digest("hex");
  }

  async text(relative: string) {
    return this.read(relative, async (file, bytes) => {
      await admitWholeBrainCatalogMemory(this.options, plus(times(bytes, 16), WINDOW), "Connected Mini selected metadata");
      const buffer = Buffer.alloc(bytes); await this.fill(file, buffer, 0);
      return { raw: utf8(buffer), sha256: digest(buffer), bytes };
    });
  }

  async current(includeManifest = true, writingDirectories?: ReadonlyMap<string, string>) {
    const commitPath = join(this.root, this.rootFile), manifestPath = join(this.root, STAGE_MANIFEST);
    const check = async (path: string, before: string | undefined) => {
      this.options.signal?.throwIfAborted();
      const actual = await lstat(path, { bigint: true }).catch(() => undefined);
      const writing = writingDirectories?.get(path);
      if (!actual || (writing === undefined ? stamp(actual) !== before : !actual.isDirectory() || directoryIdentity(actual) !== writing))
        throw new Error("Connected Mini saved files changed after the selected RCC review.");
    };
    for (const [path, before] of this.identities) if (path !== commitPath && path !== manifestPath) await check(path, before);
    if (await realpath(this.requestedPath).catch(() => undefined) !== this.root) throw new Error("Connected Mini requested storage changed after canonical selection.");
    if (includeManifest) await check(manifestPath, this.identities.get(manifestPath));
    await check(commitPath, this.identities.get(commitPath)); // Root-last checkpoint selection.
  }

  async list(relative: string, maximum: number) {
    const { path } = await this.owned(relative, true);
    const names: string[] = [];
    for await (const entry of await opendir(path)) {
      this.options.signal?.throwIfAborted();
      if (names.length >= maximum) throw new Error("Connected Mini retained tree exceeds its sealed file inventory.");
      names.push(entry.name);
    }
    await this.owned(relative, true);
    // Python sorts code points; UTF-8 byte order matches that ordering.
    return names.sort((a, b) => Buffer.compare(Buffer.from(a), Buffer.from(b)));
  }
}

async function standaloneSqlite(files: JournalFiles, relative: string, label: string, selected?: Receipt): Promise<number> {
  const size = await files.read(relative, async (fd, bytes) => {
    const expected = Buffer.from("SQLite format 3\0");
    if (bytes < 100 || selected && bytes !== selected.bytes) throw new Error(`Connected Mini ${label} image has another extent.`);
    const header = Buffer.alloc(expected.length); await files.fill(fd, header, 0);
    if (!header.equals(expected)) throw new Error(`Connected Mini ${label} image has another format.`);
    if (selected && await files.hash(fd, 0, bytes) !== selected.sha256) throw new Error(`Connected Mini ${label} image checksum differs.`);
    return bytes;
  }).catch(error => {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") throw new Error(`Connected Mini ${label} image is missing.`, { cause: error });
    throw error;
  });
  await requireNoSqliteSidecars(files, relative, label);
  return size;
}

async function requireNoSqliteSidecars(files: JournalFiles, relative: string, label: string): Promise<void> {
  for (const suffix of ["-wal", "-shm", "-journal"]) {
    const sidecar = await lstat(join(files.root, relative + suffix)).catch(error => {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
      throw error;
    });
    if (sidecar) throw new Error(`Connected Mini ${label} contains a live or foreign sidecar.`);
  }
}

async function requireRetainedSqlite(files: JournalFiles, prefix: string): Promise<void> {
  for (const relative of ["state/replay.sqlite3", "state/working-memory.sqlite3", "conversation.sqlite3"]) {
    await standaloneSqlite(files, `${prefix}/${relative}`, "retained SQLite");
  }
}

async function retainedTreeSeal(files: JournalFiles, prefix: string, region: Region, refuseExecution = false) {
  // Same pre-order framing as the engine; SQLite and origins are covered too.
  const total = createHash("sha256").update("omni-mini-connected-source-tree-1\0");
  const limit = plus(times(region.fileCount, 2), 1024);
  await admitWholeBrainCatalogMemory(files.options, plus(times(limit, 1024), WINDOW), "Connected Mini retained file witness");
  let recognized = 0, entries = 0, retainedBytes = 0;
  const visit = async (relative: string): Promise<void> => {
    const directory = [prefix, relative].filter(Boolean).join("/");
    for (const name of await files.list(directory, limit - entries)) {
      if (refuseExecution && name === ".execution") throw new Error("Connected Mini agent Fork cannot borrow a retained execution capsule.");
      if (++entries > limit) throw new Error("Connected Mini retained tree exceeds its sealed file inventory.");
      const path = [relative, name].filter(Boolean).join("/");
      const full = `${prefix}/${path}`;
      const entry = await lstat(join(files.root, full), { bigint: true });
      if (entry.isDirectory()) { await visit(path); continue; }
      await files.read(full, async (fd, bytes) => {
        if (++recognized > region.fileCount) throw new Error("Connected Mini retained source has additional unsealed files.");
        retainedBytes = plus(retainedBytes, bytes);
        const checksum = await files.hash(fd, 0, bytes);
        total.update(JSON.stringify([path, bytes, checksum]).replace(/[\u007f-\uffff]/g, char => `\\u${char.charCodeAt(0).toString(16).padStart(4, "0")}`) + "\n");
      });
    }
  };
  await visit("");
  return { fileCount: recognized, closureSha256: total.digest("hex"), retainedBytes };
}

async function retainedTree(files: JournalFiles, prefix: string, region: Region, refuseExecution = false): Promise<number> {
  const { fileCount, closureSha256, retainedBytes } = await retainedTreeSeal(files, prefix, region, refuseExecution);
  if (fileCount !== region.fileCount || closureSha256 !== region.closureSha256) {
    throw new Error("Connected Mini retained source closure checksum does not match its original file seal.");
  }
  return retainedBytes;
}

interface Tensor { dtype: string; shape: number[]; start: number; end: number }
interface TensorIndex { metadata: Row; headerBytes: number; offset: number; entries: Map<string, Tensor> }
interface Payload {
  packedLearnedStateBytes: number; trainingMasterBytes: number; controlsBytes: number; verificationScratchBytes: number;
  pagingCensus: MiniPagingCensus;
  normalized?: NormalizedMiniLearnedPayload;
}

function tensorPagingCensus(index: TensorIndex, operators: ReadonlyMap<string, MiniPagingOwnerCensus["operator"]>): MiniPagingCensus {
  const owners = new Map<string, { streamBytes: number[]; masterBytes: number; operator?: MiniPagingOwnerCensus["operator"] }>();
  for (const [name, tensor] of index.entries) {
    const match = /^(.*)\.(_mini_(?:packed_weights|packed_bias|fp16_values|fp32_masters))$/.exec(name);
    if (!match) continue;
    const owner = owners.get(match[1]!) ?? { streamBytes: [], masterBytes: 0, operator: operators.get(match[1]!) }, bytes = tensor.end - tensor.start;
    owner.streamBytes.push(bytes);
    if (match[2] === "_mini_fp32_masters") owner.masterBytes = bytes;
    owners.set(match[1]!, owner);
  }
  return miniPagingCensus([...owners.values()]);
}

async function tensorIndex(files: JournalFiles, file: FileHandle, bytes: number, maximumHeader = 100_000_000): Promise<TensorIndex> {
  const prefix = Buffer.alloc(8); await files.fill(file, prefix, 0);
  const headerBytes = exact(prefix.readBigUInt64LE());
  if (headerBytes < 2 || headerBytes > Math.min(maximumHeader, bytes - 8)) throw new Error("Connected Mini tensor header exceeds its bounded extent.");
  await admitWholeBrainCatalogMemory(files.options, plus(times(headerBytes, 16), WINDOW), "Connected Mini typed tensor header");
  const raw = Buffer.alloc(headerBytes); await files.fill(file, raw, 8);
  const header = json(utf8(raw)), offset = 8 + headerBytes, entries = new Map<string, Tensor>();
  for (const [name, value] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const spec = row(value), { shape, dtype, data_offsets: extent } = spec;
    const width = typeof dtype === "string" ? DTYPE.get(dtype) : undefined;
    const [start, end] = Array.isArray(extent) ? extent : [];
    if (!keys(spec, ["dtype", "shape", "data_offsets"]) || width === undefined || !Array.isArray(shape) ||
        !shape.every(value => count(value)) || shape.length > 32 || !Array.isArray(extent) || extent.length !== 2 ||
        !count(start) || !count(end, start) || end > bytes - offset || times(width, ...shape) !== end - start) {
      throw new Error("Connected Mini tensor file has another typed extent.");
    }
    entries.set(name, { dtype: String(dtype), shape, start, end });
  }
  let end = 0;
  for (const tensor of [...entries.values()].sort((a, b) => a.start - b.start || a.end - b.end)) {
    if (tensor.start !== end) throw new Error("Connected Mini tensor index has overlapping or missing payload bytes.");
    end = tensor.end;
  }
  if (end !== bytes - offset) throw new Error("Connected Mini tensor index does not cover the selected payload.");
  return { headerBytes, offset, entries, metadata: header.__metadata__ === undefined ? {} : row(header.__metadata__) };
}

function sizes(rows: number, columns: number, bias = false, dense = false, selected?: MiniFactorSizing): Record<string, number> {
  if (dense) return { _mini_fp16_values: times(rows, columns, 2), _mini_fp32_masters: times(rows, columns, 4) };
  const layout = selected ?? miniFactorLayout(rows, columns);
  return { _mini_packed_weights: plus(layout.packedCodeBytes, layout.scaleBytes),
    _mini_fp32_masters: plus(layout.trainingMasterBytes, bias ? times(rows, 4) : 0),
    ...(bias ? { _mini_packed_bias: times(rows, 2) } : {}) };
}

function hostSeals(index: TensorIndex, format: string, plan: string) {
  const meta = index.metadata;
  if (!keys(meta, ["format", "plan", "owners", "controls"]) || meta.format !== format || meta.plan !== plan ||
      typeof meta.owners !== "string" || typeof meta.controls !== "string") throw new Error("Connected Mini tensor file has another native format or selected plan.");
  return { owners: json(meta.owners), controls: json(meta.controls) };
}

function streams(index: TensorIndex, seals: Map<string, string>, owner: string, value: unknown, prefix: string, expected: Record<string, number>) {
  const roles = Object.entries(expected);
  if (!Array.isArray(value) || value.length !== 2 || !count(value[0]) || !Array.isArray(value[1]) || value[1].length !== roles.length ||
      !value[1].every(sha)) throw new Error(`Connected Mini learned owner ${owner} has an invalid revision/stream seal.`);
  const digests = value[1] as string[];
  for (const [indexInOwner, [name, bytes]] of roles.entries()) {
    const key = `${prefix}.${name}`, tensor = index.entries.get(key);
    if (!tensor || tensor.dtype !== "U8" || tensor.shape.length !== 1 || tensor.shape[0] !== bytes || seals.has(key)) {
      throw new Error(`Connected Mini learned owner ${owner} has another typed LittleBit layout.`);
    }
    seals.set(key, digests[indexInOwner]!);
  }
}

async function verifyStreams(files: JournalFiles, fd: FileHandle, index: TensorIndex, seals: Map<string, string>, label: string): Promise<void> {
  if (seals.size !== index.entries.size) throw new Error(`Connected Mini ${label} has unclaimed tensors.`);
  for (const [name, expected] of seals) {
    const spec = index.entries.get(name)!;
    if (await files.hash(fd, index.offset + spec.start, spec.end - spec.start) !== expected) {
      throw new Error(`Connected Mini ${label} owner stream checksum does not match the selected file.`);
    }
  }
}

async function linkBank(files: JournalFiles, selected: Receipt, descriptor: Descriptor, normalize = false): Promise<Payload> {
  return files.read(`engine/${selected.path}`, async (fd, bytes) => {
    if (bytes !== selected.bytes || await files.hash(fd, 0, bytes) !== selected.sha256) throw new Error("Connected Mini selected link bank checksum differs.");
    const index = await tensorIndex(files, fd, bytes, plus(WINDOW, times(descriptor.roles.length, 8192)));
    const { owners, controls } = hostSeals(index, BANK, descriptor.sha256), seals = new Map<string, string>();
    if (!keys(owners, descriptor.roles.map(role => role.name)) || Object.keys(controls).length) throw new Error("Connected Mini link bank changed its exact owner census.");
    let packedLearnedStateBytes = 0, trainingMasterBytes = 0;
    const pagingOperators = new Map<string, MiniPagingOwnerCensus["operator"]>();
    const paths = { "action-argument": "argument_exchange", workspace: "workspace_exchange", cortical: "cortical_exchange" };
    for (const role of descriptor.roles) {
      const prefix = role.kind === "regional-recall" ? `recall.${role.target}` : role.kind === "modality-selector" ?
        role.name === "modalities.selector" ? "modality_selector" : `inherited_modality_selectors.${role.name.split(".").at(-1)}` :
        `${paths[role.kind]}.bridges.r${role.source}_to_r${role.target}`;
      const expected = sizes(role.rows, role.columns, role.bias);
      const layout = miniFactorLayout(role.rows, role.columns);
      pagingOperators.set(prefix + ".owner", { rows: role.rows, columns: role.columns, ranks: Array(layout.parts).fill(layout.rank), kind: "linear" });
      streams(index, seals, role.name, owners[role.name], prefix + ".owner", expected);
      packedLearnedStateBytes = plus(packedLearnedStateBytes, role.payloadBytes);
      trainingMasterBytes = plus(trainingMasterBytes, expected._mini_fp32_masters!);
    }
    await verifyStreams(files, fd, index, seals, "link bank");
    return { packedLearnedStateBytes, trainingMasterBytes, controlsBytes: 0, pagingCensus: tensorPagingCensus(index, pagingOperators),
      ...(normalize ? { normalized: normalizedMiniLearnedPayload(index.entries, seals) } : {}),
      verificationScratchBytes: plus(times(index.headerBytes, 3), 4 * WINDOW, times(descriptor.roles.length, 4096)) };
  });
}

/** Matching price of one append-only Basic-shaped Mini block; verify real streams below. */
function depthOverlayOwners(descriptor: MiniNativeArchitectureDescriptor, selectedDepth: number, names: readonly string[],
  declared: ReadonlyMap<string, unknown>) {
  const { layers, dModel: width, feedForward: ff } = descriptor.shape;
  const added = new Set(names.filter(name => name.startsWith("decoder.blocks.") && !declared.has(name)));
  if (selectedDepth < layers || added.size !== times(6, selectedDepth - layers))
    throw new Error("Connected Mini regional overlay differs from its exact selected depth census.");
  if (!added.size) return [];
  const suffixes = ["attention_norm.scale_delta.owner", "attention.qkv", "attention.output",
    "feed_forward_norm.scale_delta.owner", "feed_forward.up", "feed_forward.down"];
  const [norm, qkv, output, ffNorm, up, down] = suffixes as [string, string, string, string, string, string];
  const block: MiniFactorPlan = { views: [{ modulePath: "attention_norm", kind: "rms" }, { modulePath: "feed_forward_norm", kind: "rms" }], owners: [
    { qualifiedName: norm, rows: 1, columns: width, bias: false },
    { qualifiedName: qkv, rows: times(3, width), columns: width, bias: false },
    { qualifiedName: output, rows: width, columns: width, bias: false },
    { qualifiedName: ffNorm, rows: 1, columns: width, bias: false },
    { qualifiedName: up, rows: times(2, ff), columns: width, bias: false },
    { qualifiedName: down, rows: width, columns: ff, bias: false }
  ] };
  const dense = new Set([norm, ffNorm]);
  const minimum = new Map(block.owners.filter(owner => !dense.has(owner.qualifiedName))
    .map(owner => [owner.qualifiedName, miniMinimumFactorLayout(owner.rows, owner.columns)]));
  const minBytes = plus(times(4, width), ...[...minimum.values()].map(layout => plus(layout.scaleBytes, layout.packedCodeBytes)));
  const logical = block.owners.reduce((sum, owner) => sum + BigInt(owner.rows) * BigInt(owner.columns), 0n);
  const reference = exact(3n * logical / 80n);
  const alternate = descriptor.runtimeProfile !== MINI_NATIVE_RUNTIME_PROFILE && descriptor.runtimeProfile !== MINI_POOLED_RUNTIME_PROFILE;
  if (!alternate && minBytes > reference && descriptor.runtimeProfile !== MINI_NATIVE_RUNTIME_PROFILE)
    throw new Error("Connected Mini depth block exceeds its pooled 0.30 BPW budget.");
  const prefix = alternate ? "decoder.blocks.0." : "";
  const projected = alternate ? {
    owners: block.owners.map(owner => ({ ...owner, qualifiedName: prefix + owner.qualifiedName })),
    views: block.views.map(view => ({ ...view, modulePath: prefix + view.modulePath }))
  } : block;
  const layouts = alternate ? miniFactorLayouts(projected, descriptor.runtimeProfile)
    : minBytes <= reference ? miniFactorLayouts(block, MINI_POOLED_RUNTIME_PROFILE) : minimum;
  const streamsByRole = suffixes.map(name => {
    const role = block.owners.find(owner => owner.qualifiedName === name)!;
    return sizes(role.rows, role.columns, false, dense.has(name), layouts.get(prefix + name));
  });
  const result = [];
  // The actual bounded header above must pay for every declared new block.
  for (let layer = layers; layer < selectedDepth; layer++) for (const [i, suffix] of suffixes.entries()) {
    const name = `decoder.blocks.${layer}.${suffix}`;
    if (!added.delete(name)) throw new Error("Connected Mini regional depth has a gap or foreign owner.");
    const role = block.owners[i]!, layout = layouts.get(prefix + suffix);
    result.push({ name, prefix: `forest.${name}${dense.has(suffix) ? "" : ".owner"}`, expected: streamsByRole[i]!,
      operator: { rows: role.rows, columns: role.columns, ranks: layout ? Array(layout.parts).fill(layout.rank) : [],
        kind: dense.has(suffix) ? "gain" as const : "linear" as const } });
  }
  return result;
}

async function overlayHost(files: JournalFiles, selected: Receipt, descriptor: MiniNativeArchitectureDescriptor,
  selectedExpertCount: number, selectedDepth: number, populations: readonly RouterPopulation[], normalize = false): Promise<Payload> {
  return files.read(`engine/${selected.path}`, async (fd, bytes) => {
    if (bytes !== selected.bytes || await files.hash(fd, 0, bytes) !== selected.sha256) throw new Error("Connected Mini selected regional core checksum differs.");
    const index = await tensorIndex(files, fd, bytes);
    const bornPlanSha256 = digest(canonicalBasicData(descriptor.constructorPlan));
    const { owners, controls } = hostSeals(index, "omni-mini-native-host-1", bornPlanSha256);
    const topology = index.entries.get("memory_topology"), seals = new Map<string, string>();
    if (!topology || topology.dtype !== "U8" || topology.shape.length !== 1 || topology.end <= topology.start) {
      throw new Error("Connected Mini selected regional core has no native associative topology.");
    }
    const topologyBytes = topology.end - topology.start;
    await admitWholeBrainCatalogMemory(files.options, plus(times(topologyBytes, 32), WINDOW), "Connected Mini regional topology inventory");
    const header = Buffer.alloc(topologyBytes); await files.fill(fd, header, index.offset + topology.start);
    const memory = json(utf8(header)), { vsaDimensions, routerNeurons, dModel } = descriptor.shape;
    if (memory.format !== "omni-mini-memory-topology-1" || memory.name !== "memory" || memory.dimensions !== vsaDimensions ||
        memory.seed !== descriptor.constructorPlan.nonModuleLearnedMemory.seed || !Array.isArray(memory.neurons) || !Array.isArray(memory.synapses) ||
        !Array.isArray(memory.owners)) throw new Error("Connected Mini regional overlay changed its associative owner topology.");
    const vectorCount = memory.neurons.length, edgeCount = Math.ceil(memory.synapses.length / 128);
    if (memory.owners.length !== vectorCount + edgeCount) throw new Error("Connected Mini regional overlay omitted a native associative owner.");
    const plan = descriptor.constructorPlan;
    const layouts = miniFactorLayouts(plan, descriptor.runtimeProfile);
    const declared = new Map(plan.owners.map(owner => [owner.qualifiedName, { rows: owner.rows, columns: owner.columns, bias: owner.bias }]));
    const experts = checkedMiniExpertInventory(descriptor, Object.keys(owners));
    if (experts.expertCount !== selectedExpertCount) throw new Error("Connected Mini regional overlay differs from its exact selected expert census.");
    const depth = depthOverlayOwners(descriptor, selectedDepth, Object.keys(owners), declared);
    const depthNames = new Set(depth.map(item => item.name));
    const routerLayouts = new Map<string, MiniFactorSizing>();
    const routerControls: { qualifiedName: string; dtype: string; shape: number[] }[] = [];
    for (const [ordinal, population] of populations.entries()) {
      const { neurons, planSha256 } = population;
      if (planSha256 !== miniRouterPackedPopulationPlanSha256(bornPlanSha256, dModel, ordinal, neurons))
        throw new Error("Connected Mini regional router changed its exact new packed population plan.");
      const prefix = `router.growth.${ordinal}`;
      for (const [path, rows, columns] of [["input_projection", neurons, dModel], ["output_projection", dModel, neurons]] as const) {
        declared.set(`${prefix}.${path}`, { rows, columns, bias: true });
        routerLayouts.set(`${prefix}.${path}`, miniRankOneFactorLayout(rows, columns));
      }
      for (const field of ROUTER_ACTIVITY_F32)
        routerControls.push({ qualifiedName: `${prefix}.${field}`, dtype: "F32", shape: [neurons] });
      for (const field of ROUTER_ACTIVITY_I64)
        routerControls.push({ qualifiedName: `${prefix}.${field}`, dtype: "I64", shape: field === "region_ends" ? [1] : [] });
    }
    plus(routerNeurons, ...populations.map(population => population.neurons));
    const dense = new Set(plan.views.flatMap(({ modulePath, kind }) => kind === "scalar" ? [`${modulePath}.levels.owner`] :
      kind === "rms" ? [`${modulePath}.scale_delta.owner`] : kind === "convolution" ? [`${modulePath}.bias_values.owner`] : []));
    for (const [i, value] of memory.owners.entries()) {
      const entry = row(value), name = i < vectorCount ? `memory.vectors.${i}` : `memory.edges.${i - vectorCount}`;
      const columns = i < vectorCount ? vsaDimensions : 128;
      const seal = owners[name];
      if (!keys(entry, ["name", "rows", "columns", "ranks", "dtype", "bias", "revision"]) || entry.name !== name ||
          entry.rows !== 1 || entry.columns !== columns || entry.dtype !== "uint8" || entry.bias !== false || !same(entry.ranks, [1]) ||
          !Array.isArray(seal) || seal[0] !== entry.revision) throw new Error("Connected Mini native associative owner revision/shape differs.");
      declared.set(name, { rows: 1, columns, bias: false });
    }
    for (const name of Object.keys(owners)) {
      if (declared.has(name) || experts.owners.has(name) || depthNames.has(name)) continue;
      const tile = /^router(?:\.growth\.(0|[1-9][0-9]*))?\.synapses\.blocks\.r(0|[1-9][0-9]*)_c(0|[1-9][0-9]*)$/.exec(name);
      const neurons = tile?.[1] === undefined ? routerNeurons : populations[Number(tile[1])]?.neurons;
      const limit = neurons === undefined ? 0 : Math.ceil(neurons / 64);
      if (!tile || Number(tile[2]) >= limit || Number(tile[3]) >= limit) throw new Error("Connected Mini regional overlay contains an undeclared learned owner.");
      declared.set(name, { rows: 64, columns: 64, bias: false });
    }
    let packedLearnedStateBytes = experts.packedBytes, trainingMasterBytes = experts.masterBytes;
    const pagingOperators = new Map<string, MiniPagingOwnerCensus["operator"]>();
    for (const [name, role] of declared) {
      const expected = sizes(role.rows, role.columns, role.bias, dense.has(name), routerLayouts.get(name) ?? layouts.get(name));
      const base = name.startsWith("memory.") ? name : `forest.${name.replace(/\.bias_values\.owner$/, ".bias_owner")}`;
      const first = Object.keys(expected)[0]!, prefixes = [base, `${base}.owner`].filter(prefix => index.entries.has(`${prefix}.${first}`));
      if (prefixes.length !== 1 || name.startsWith("router.growth.") && prefixes[0] !== `${base}.owner`)
        throw new Error("Connected Mini regional overlay has a missing or aliased learned owner stream.");
      streams(index, seals, name, owners[name], prefixes[0]!, expected);
      const layout = dense.has(name) ? undefined : routerLayouts.get(name) ?? layouts.get(name) ?? miniFactorLayout(role.rows, role.columns);
      pagingOperators.set(prefixes[0]!, { rows: role.rows, columns: role.columns, ranks: layout ? Array(layout.parts).fill(layout.rank) : [],
        kind: miniOwnerOperatorKind(descriptor, name) });
      trainingMasterBytes = plus(trainingMasterBytes, expected._mini_fp32_masters!);
      packedLearnedStateBytes = plus(packedLearnedStateBytes, ...Object.entries(expected).filter(([name]) => name !== "_mini_fp32_masters").map(([, size]) => size));
    }
    for (const [name, expert] of experts.owners) {
      streams(index, seals, name, owners[name], expert.tensorPrefix, expert.streams);
      pagingOperators.set(expert.tensorPrefix, expert.operator);
    }
    for (const { name, prefix, expected, operator } of depth) {
      streams(index, seals, name, owners[name], prefix, expected);
      pagingOperators.set(prefix, operator);
      trainingMasterBytes = plus(trainingMasterBytes, expected._mini_fp32_masters!);
      packedLearnedStateBytes = plus(packedLearnedStateBytes, ...Object.entries(expected).filter(([key]) => key !== "_mini_fp32_masters").map(([, size]) => size));
    }
    const parameters = normalize ? new Set(seals.keys()) : undefined;
    const napControls = checkedMiniNapControlNames(Object.keys(controls), experts.expertCount).map(name => ({
      qualifiedName: name.slice("forest.".length), dtype: "I64", shape: [2], persistent: true
    }));
    const expectedControls = [...plan.nonweightBuffers.filter(spec => spec.persistent), ...routerControls, ...napControls];
    if (!keys(controls, ["memory_topology", ...expectedControls.map(spec => `forest.${spec.qualifiedName}`)]) || !sha(controls.memory_topology)) {
      throw new Error("Connected Mini regional overlay changed its original control census.");
    }
    const dynamic = /(?:tool_route_head\.(?:route_keys|route_features|experience_event_keys)|action_argument_head\.(?:route_keys|grounded_route_updates))$/;
    let controlsBytes = topologyBytes;
    seals.set("memory_topology", controls.memory_topology);
    for (const spec of expectedControls) {
      const name = `forest.${spec.qualifiedName}`, tensor = index.entries.get(name), value = controls[name];
      const variable = dynamic.test(spec.qualifiedName);
      if (!tensor || tensor.dtype !== spec.dtype || tensor.shape.length !== spec.shape.length ||
          tensor.shape.some((item, i) => !(variable && i === 0) && item !== spec.shape[i]) || !sha(value) || seals.has(name)) {
        throw new Error("Connected Mini regional overlay has another typed control extent.");
      }
      controlsBytes = plus(controlsBytes, tensor.end - tensor.start); seals.set(name, value);
    }
    for (const [ordinal, population] of populations.entries()) {
      const value = Buffer.alloc(8);
      for (const field of ["active_prefix_neurons", "region_ends"]) {
        const frontier = index.entries.get(`forest.router.growth.${ordinal}.${field}`)!;
        await files.fill(fd, value, index.offset + frontier.start);
        if (value.readBigInt64LE() !== BigInt(population.neurons))
          throw new Error("Connected Mini router checkpoint changed the actual appended population frontier.");
      }
    }
    const rows = (key: string) => index.entries.get(`forest.decoder.${key}`)!.shape[0];
    if (rows("tool_route_head.route_keys") !== rows("tool_route_head.route_features") ||
        rows("action_argument_head.route_keys") !== rows("action_argument_head.grounded_route_updates")) {
      throw new Error("Connected Mini regional overlay changed its associated learned route controls.");
    }
    await verifyStreams(files, fd, index, seals, "regional core");
    return { packedLearnedStateBytes, trainingMasterBytes, controlsBytes, pagingCensus: tensorPagingCensus(index, pagingOperators),
      ...(parameters ? { normalized: normalizedMiniLearnedPayload(index.entries, seals, parameters) } : {}),
      verificationScratchBytes: plus(times(index.headerBytes, 3), times(topologyBytes, 64), 2 * WINDOW) };
  });
}

async function selectedActivity(files: JournalFiles, path: string, selected: Receipt, width: number, overlay: boolean): Promise<void> {
  await files.read(path, async (fd, bytes) => {
    if (bytes !== selected.bytes || await files.hash(fd, 0, bytes) !== selected.sha256) throw new Error("Connected Mini selected regional activity checksum differs.");
    const index = await tensorIndex(files, fd, bytes, overlay ? WINDOW : undefined), liquid = index.entries.get("state.liquid");
    if (overlay && (Object.keys(index.metadata).length || index.entries.size !== 1) || liquid?.dtype !== "F32" || !same(liquid.shape, [1, width])) {
      throw new Error("Connected Mini regional liquid activity has another typed extent.");
    }
    const buffer = Buffer.alloc(WINDOW);
    for (let offset = liquid.start; offset < liquid.end;) {
      const view = buffer.subarray(0, Math.min(buffer.length, liquid.end - offset)); await files.fill(fd, view, index.offset + offset);
      for (let i = 0; i < view.length; i += 4) if (!Number.isFinite(view.readFloatLE(i))) throw new Error("Connected Mini regional liquid activity is not finite.");
      offset += view.length;
    }
  });
}

async function retainedParent(files: JournalFiles, region: Region, prefix: string, expected: string, normalize = false):
  Promise<{ source: SavedMiniRuntimeShape; audioCodecEnabled: boolean; pcmWavWindowSamples?: number;
    videoCodecEnabled: boolean; animatedGifWindowFrames?: number; normalized?: NormalizedMiniLearnedPayload }> {
  const metadata = await files.text(`${prefix}/brain.json`), value = json(metadata.raw), config = row(value.config), pointer = row(value.mutable_state);
  if (metadata.sha256 !== expected || value.brain_id !== region.sourceId || config.origin_kind !== "ground-up" ||
      typeof config.device !== "string" || !["cpu", "cpu:0", "auto"].includes(config.device.toLowerCase()) ||
      !hasMiniWorkingMemoryPolicy(config.working_memory_mode, config.extended_working_memory) ||
      (config.working_memory_mode === "extended" &&
        ((config.memory_offload_bytes ?? 0) !== 0 || (config.context_offload_budget_bytes ?? 0) !== 0)) || value.unlearningSourceFence != null ||
      value.packed_ternary_manifest != null) throw new Error("Connected Mini retained Root is not the exact approved CPU-only native source.");
  let normalized: NormalizedMiniLearnedPayload | undefined;
  const source = await readSavedMiniArchiveJournal({ boundaryDirectory: files.root,
    metadataPath: join(files.root, prefix, "brain.json"), stateDirectory: join(files.root, prefix, "state") }, region.sourceId, files.options,
    normalize ? proof => { normalized = proof; } : undefined);
  if (source.metadataSha256 !== expected || source.descriptor.sha256 !== region.nativeArchitectureSha256 ||
      source.descriptor.hardwareTier !== region.hardwareTier || source.descriptor.shape.dModel !== region.dModel ||
      source.descriptor.shape.vsaDimensions !== region.vsaDimensions) throw new Error("Connected Mini retained Mini role evidence is for another saved architecture.");
  const audioSamples = config.audio_samples, videoFrames = config.video_frames, imageSize = config.image_size;
  const selected = { source, ...(normalized ? { normalized } : {}), audioCodecEnabled: config.audio_enabled === true,
    ...(count(audioSamples, 4) && audioSamples % 4 === 0 && audioSamples === source.descriptor.shape.audioSamples
    ? { pcmWavWindowSamples: audioSamples } : {}), videoCodecEnabled: config.video_enabled === true,
    ...(count(videoFrames, 2) && videoFrames === source.descriptor.shape.videoFrames && count(imageSize, 4) &&
      imageSize % 4 === 0 && imageSize === source.descriptor.shape.imageSize ? { animatedGifWindowFrames: videoFrames } : {}) };
  if (prefix.endsWith("/origin")) {
    if (source.currentContextTokens !== source.descriptor.shape.maxSequenceLength) throw new Error("Connected Mini retained origin changed its immutable context.");
    return selected;
  }
  const generation = await files.text(`${prefix}/state/${String(pointer.generationManifest)}`);
  if (source.stateGeneration !== region.stateGeneration || generation.sha256 !== region.generationManifestSha256 ||
      source.parameterChecksum !== region.parameterChecksum || !same(json(generation.raw).roles, region.roles)) {
    throw new Error("Connected Mini retained source differs from the selected role inventory.");
  }
  return selected;
}

export interface MiniConnectedRccSelection {
  readonly executionDevice?: string;
  readonly deviceResources?: DeviceResourceSettings;
  readonly systemRamMode?: "auto" | "manual";
  readonly systemRamSharePercent?: number;
  readonly storagePoolMode?: "auto" | "manual";
  readonly storagePoolBytes?: number;
}
export interface MiniConnectedRamPreference {
  readonly mode: "auto" | "manual";
  readonly startPercent: number;
  readonly automaticIncrease: true;
}
export interface MiniConnectedKvPlacement {
  readonly storageSettings: DeviceResourceSettings;
  readonly regions: readonly Readonly<{ regionId: string; scratchBytes: number }>[];
}
export interface MiniConnectedRccMeasurementTarget {
  readonly brainId: string; readonly storageDirectory: string; readonly engineDirectory: string; readonly filesystemDeviceId: string;
}
/** The private Main caller supplies an already measured sample for this
 * engine volume. This verifier never launches a writing disk benchmark. */
export interface MiniConnectedRccMeasurement {
  readonly filesystemDeviceId: string; readonly resources: ResourceSnapshot; readonly benchmark: StorageBenchmark;
  readonly selectedStorage?: {
    readonly snapshot: AuthorizedSpillStorageSnapshot;
    requireCurrent(): Promise<AuthorizedSpillStorageSnapshot>;
  };
}
interface RegionDemand extends Payload {
  sourceId: string; source: "retained" | "overlay"; width: number; feedForward: number; layers: number; workingMemoryItems: number;
  contextTokens: number; minimumContextTokens: number; workspaceSlots: number; retainedBytes: number; selectedBytes: number;
}
export interface SavedMiniConnectedRuntimePlan {
  readonly format: "omni-saved-mini-connected-rcc";
  readonly version: 1;
  readonly brainId: string;
  readonly storageDirectory: string;
  readonly filesystemDeviceId: string;
  readonly architectureSha256: string;
  readonly selectedRootSha256: string;
  readonly executionDevice: "cpu";
  readonly readOnly: true;
  readonly workerAdmissionIssued: false;
  readonly neuralEngineVerified: false;
  readonly eligibilityScope: "cpu-rcc-only";
  readonly installationSourceFencesVerified: false;
  readonly eligible: boolean;
  readonly blockers: readonly string[];
  readonly contextTokens: number;
  readonly minimumContextTokens: number;
  readonly workingMemoryItems: number;
  readonly retainedRegionBytes: number;
  readonly applicationState?: Readonly<Record<(typeof APPLICATION_ROLES)[number], Readonly<Receipt>>>;
  readonly applicationStateRestoreBytes: number;
  readonly resume?: Readonly<{ checkpointId: string; manifestSha256: string; minimumContextTokens: number; manifestBytes: number }>;
  readonly selectedRoleBytes: number;
  readonly packedLearnedStateBytes: number;
  readonly trainingMasterBytes: number;
  readonly nonpackedControlBytes: number;
  /** Existing CPU mount minima; data only, not a Worker allocation. */
  readonly pagerFloor: Readonly<{ cpuHotBytes: number; residentBytes: number; tileBytes: number; pageTokens: number;
    regionCpuHotBytes?: readonly number[]; regionResidentBytes?: readonly number[] }>;
  readonly minimumSplitPagerReservationBytes: number;
  readonly requiredCurrentRamBytes: number;
  readonly ramPreference?: MiniConnectedRamPreference;
  readonly kvPlacement?: MiniConnectedKvPlacement;
  readonly trainingSpill?: MiniTrainingSpillPlan;
  readonly trainingStorage?: DeviceResourceSettings;
  readonly regionalProjection?: MiniRegionalProjection;
  /** CPU Load records intended regional routes only; Chat prices and qualifies them separately. */
  readonly cudaProjectionCohort?: readonly MiniRegionalProjection[];
  readonly linkBank: Readonly<Payload>;
  readonly regions: readonly Readonly<RegionDemand>[];
  readonly geometry: NativeContextGeometry;
  readonly rcc: WorkingMemoryResourcePlan;
}
const issued = new WeakMap<SavedMiniConnectedRuntimePlan, { files: JournalFiles; requireStorage?: () => Promise<void> }>();

/** The root owns no disk KV. Each actual region receives a distinct cap
 * sized from its kept activity and its own allocation-rounded K/V files. */
export function priceMiniConnectedRegionalKv(regions: readonly Readonly<Pick<RegionDemand, "width" | "layers" | "workspaceSlots">>[],
  tokens: number, pageTokens: number, allocationUnit: number, selectedContextResidentBytes: number) {
  if (regions.length < 2 || regions.length > 256 || ![tokens, pageTokens].every(value => count(value, 1)) ||
      !count(allocationUnit, 4096) || allocationUnit % 4096 || !count(selectedContextResidentBytes) ||
      regions.some(region => ![region.width, region.layers, region.workspaceSlots].every(value => count(value, 1))))
    throw new Error("Connected Mini regional KV pricing needs exact original geometry and drive rounding.");
  const activity = regions.map(region => plus(
    times(tokens, plus(96, Math.ceil(times(4096, region.layers) / pageTokens))),
    times(4, region.workspaceSlots, plus(times(2, region.width), 1))));
  const kvBytes = regions.map(region => times(tokens, 8, region.width, region.layers));
  const totalKv = plus(...kvBytes);
  const available = Math.min(totalKv, Math.max(0, selectedContextResidentBytes - plus(...activity)));
  const divisor = BigInt(totalKv);
  // Reserve each original region's immutable activity first. Apportion only
  // the remaining RAM for K/V, with deterministic integer remainder custody.
  const shares = kvBytes.map((bytes, index) => {
    const ideal = BigInt(available) * BigInt(bytes);
    return { index, bytes: Number(ideal / divisor), remainder: ideal % divisor };
  });
  const remainderOrder = [...shares].sort((left, right) =>
    left.remainder === right.remainder ? left.index - right.index : left.remainder > right.remainder ? -1 : 1);
  const unassigned = available - plus(...shares.map(share => share.bytes));
  for (let index = 0; index < unassigned; index += 1) remainderOrder[index]!.bytes += 1;
  const priced = (regionResidentBytes: number[]) => {
    let largestColdPageBytes = 0;
    const map = regions.map((region, index) => {
      const cold = Math.max(0, kvBytes[index]! - (regionResidentBytes[index]! - activity[index]!));
      const payloadPageBytes = times(4, region.width, pageTokens);
      const allocatedPageBytes = times(Math.ceil(payloadPageBytes / allocationUnit), allocationUnit);
      const layerFiles = times(2, region.layers);
      const scratchBytes = times(Math.ceil(cold / times(layerFiles, payloadPageBytes)), layerFiles, allocatedPageBytes);
      if (scratchBytes > 0) largestColdPageBytes = Math.max(largestColdPageBytes, allocatedPageBytes);
      return { regionId: `mini-region-${index}`, scratchBytes };
    });
    return { residentBytes: plus(...regionResidentBytes), regionResidentBytes,
      scratchBytes: plus(...map.map(region => region.scratchBytes)), largestColdPageBytes, regions: map };
  };
  const split = priced(shares.map((share, index) => plus(activity[index]!, share.bytes)));
  const uniformRegion = Math.max(...activity, Math.ceil(selectedContextResidentBytes / regions.length));
  const uniform = priced(activity.map(() => uniformRegion));
  // Retain the previously available fit if rounding pages per region would
  // otherwise increase its storage footprint or largest required allocation.
  return split.scratchBytes <= uniform.scratchBytes && split.largestColdPageBytes <= uniform.largestColdPageBytes ? split : uniform;
}

function freezeData<T>(value: T): T {
  if (value !== null && typeof value === "object" && !Object.isFrozen(value)) {
    for (const field of Object.values(value)) freezeData(field);
    Object.freeze(value);
  }
  return value;
}

function selectPolicy(input: MiniConnectedRccSelection) {
  if (Object.keys(input).some(key => !["executionDevice", "deviceResources", "systemRamMode", "systemRamSharePercent", "storagePoolMode", "storagePoolBytes"].includes(key))) {
    throw new Error("Saved Connected Mini RCC accepts only reviewed allocation preferences, not caller model/geometry or worker numbers.");
  }
  if (input.executionDevice !== undefined && input.executionDevice !== "cpu" && input.executionDevice !== "cpu:0") {
    throw new Error("Saved Connected Mini requires the CPU; foreign device capacity is not admitted.");
  }
  const settings = input.deviceResources === undefined ? undefined : validateDeviceResourceSettings(input.deviceResources);
  const ram = settings?.allocations.find(item => item.deviceId === "ram:system");
  const cudaProjectionCohort = selectMiniRegionalCudaProjectionCohort(settings);
  if (ram?.enabled === false || hasInvalidMiniProjectionPreferences(settings) && !cudaProjectionCohort) {
    throw new Error("Saved Connected Mini requires CPU RAM, primary checkpoints, and fixed compatible projection preferences.");
  }
  const systemRamMode = ram?.mode ?? input.systemRamMode ?? "auto", storagePoolMode = input.storagePoolMode ?? "auto";
  const systemRamSharePercent = systemRamMode === "manual" ? ram?.percent ?? input.systemRamSharePercent : undefined;
  if ((systemRamMode !== "auto" && systemRamMode !== "manual") || (storagePoolMode !== "auto" && storagePoolMode !== "manual") ||
      systemRamMode === "manual" && (typeof systemRamSharePercent !== "number" || !Number.isFinite(systemRamSharePercent) ||
        systemRamSharePercent < 30 || systemRamSharePercent > 100) ||
      storagePoolMode === "manual" && !count(input.storagePoolBytes, 1) ||
      input.storagePoolBytes !== undefined && !count(input.storagePoolBytes, 1)) throw new Error("Saved Connected Mini needs exact reviewed allocation ceilings.");
  const ramPreference = ram?.autoIncrease === true ? {
    mode: systemRamMode, startPercent: systemRamMode === "manual" ? systemRamSharePercent! : 0, automaticIncrease: true as const
  } satisfies MiniConnectedRamPreference : undefined;
  const configuredStorage = settings?.allowStorageSpill && settings.storageDirectories.length ? { version: 1 as const,
    allowStorageSpill: true, autoIncreaseStorage: settings.autoIncreaseStorage, storageDirectories: settings.storageDirectories,
    allocations: settings.allocations.filter(row => row.deviceId.startsWith("storage:")) } : undefined;
  return { settings, cudaProjectionCohort, systemRamMode, systemRamSharePercent, ramPreference, configuredStorage, storagePoolMode, minimumStoragePoolBytes: input.storagePoolBytes,
    storagePoolBytes: storagePoolMode === "manual" ? String(input.storagePoolBytes) : undefined };
}

async function ownedMiniConnectedJournal(brainDirectory: string, brainId: string, options: WholeBrainCatalogReadOptions,
  selectedFiles?: Map<string, number>, rootFile: SelectedRootFile = ROOT_FILE) {
  const given = resolve(brainDirectory);
  if (!id(brainId) || basename(given) !== brainId || !(await lstat(given)).isDirectory()) throw new Error("Invalid owned Connected Mini storage path.");
  const root = await realpath(given);
  if (basename(root) !== brainId) throw new Error("Connected Mini storage does not own its exact brain id.");
  return new JournalFiles(root, given, options, selectedFiles, rootFile);
}

export interface MiniConnectedPausedSelection {
  readonly rootSha256: string;
  readonly checkpointId: string;
  readonly manifestSha256: string;
}

async function inspectSavedMiniConnectedFiles(brainDirectory: string, brainId: string, options: WholeBrainCatalogReadOptions,
  selectedFiles?: Map<string, number>, rootFile: SelectedRootFile = ROOT_FILE, normalizeLearned = false, resumeCheckpointId?: string | true,
  agentFork?: MiniConnectedPausedSelection, pausedRecovery?: MiniConnectedPausedSelection) {
  const files = await ownedMiniConnectedJournal(brainDirectory, brainId, options, selectedFiles, rootFile), { root } = files;
  const engine = await files.owned("engine", true), filesystemDeviceId = String(engine.info.dev);
  const selected = await files.text(rootFile).catch((error: NodeJS.ErrnoException) => {
    if (rootFile === BIRTH_ROOT_FILE && error.code === "ENOENT") throw new Error("Connected Mini has no retained birth Root.", { cause: error });
    throw error;
  });
  const manifest = await files.text(STAGE_MANIFEST);
  const descriptor = inspectDescriptor(manifest.raw, brainId);
  if (agentFork && (rootFile !== ROOT_FILE || !selectedFiles || resumeCheckpointId !== undefined || selected.sha256 !== agentFork.rootSha256))
    throw new Error("Connected Mini agent Fork needs its exact reviewed paused Root and private copy scope.");
  if (pausedRecovery && (agentFork || !selectedFiles || rootFile !== ROOT_FILE || resumeCheckpointId !== undefined ||
      normalizeLearned || selected.sha256 !== pausedRecovery.rootSha256))
    throw new Error("Connected Mini paused recovery needs its exact current Root and a same-owner copy scope.");
  if (resumeCheckpointId !== undefined && (rootFile !== ROOT_FILE || selectedFiles || normalizeLearned ||
      resumeCheckpointId !== true && !/^[a-f0-9]{32}$/.test(resumeCheckpointId)))
    throw new Error("Connected Mini resume review needs its exact current cursor, not a copy, archive or learned overlay selection.");
  const shouldReadExecution = agentFork !== undefined || pausedRecovery !== undefined ||
    (resumeCheckpointId === true ? Object.hasOwn(json(selected.raw), EXECUTION_FIELD) : resumeCheckpointId !== undefined);
  const execution = shouldReadExecution ? await (async () => {
    const { baseSelection, checkpointId, manifestSha256, minimumContextTokens, manifestBytes, sourceSha256 } = await selectedExecutionManifest(
      files, selected, descriptor, (agentFork ?? pausedRecovery)?.checkpointId ?? (typeof resumeCheckpointId === "string" ? resumeCheckpointId : undefined));
    let forkRoot: { bytes: Buffer; sha256: string } | undefined;
    if (agentFork) {
      if (manifestSha256 !== agentFork.manifestSha256 || selectedFiles?.delete(`engine/.execution/${checkpointId}/m-${manifestSha256}.json`) !== true)
        throw new Error("Connected Mini agent Fork lost its exact reviewed execution manifest.");
      // The manifest and its directory remain identity-pinned in files; it is
      // authority for this copy, never a selected file of the new invocation.
      const legacyPointer = await lstat(join(root, "engine", ".execution", "active.json")).catch((error: NodeJS.ErrnoException) => {
        if (error.code !== "ENOENT") throw error;
        return undefined;
      });
      if (legacyPointer) throw new Error("Connected Mini agent Fork refuses a concurrent legacy execution selector.");
      const bytes = Buffer.from(omitNativeJsonObjectMember(selected.raw, EXECUTION_FIELD), "utf8");
      if (digest(bytes) !== sourceSha256) throw new Error("Connected Mini agent Fork must stage the exact cursor-bound base Root bytes.");
      forkRoot = { bytes, sha256: sourceSha256 };
    }
    if (pausedRecovery) {
      if (manifestSha256 !== pausedRecovery.manifestSha256) throw new Error("Connected Mini recovery selected another paused manifest.");
      await inspectMiniConnectedPausedCapsule(files, descriptor, checkpointId, manifestSha256, engine.info.dev);
    }
    return { baseSelection, checkpointId, manifestSha256, minimumContextTokens, manifestBytes, forkRoot };
  })() : undefined;
  const { bank, overlays, applicationState, expertGrowth, depthGrowth, routerGrowth, napEvaluation } = execution?.baseSelection ?? selectedRoot(selected.raw, descriptor);
  if (rootFile === BIRTH_ROOT_FILE && ((!descriptor.wire.inheritedModalitySelectors && (overlays.length || expertGrowth || depthGrowth || routerGrowth)) ||
      !applicationState || napEvaluation)) {
    throw new Error("Connected Mini birth Root needs its exact retained application images and eligible original regional frontier.");
  }
  if (selectedFiles) {
    if (agentFork && napEvaluation) throw new Error("Connected Mini agent Fork cannot reassign owner-specific Nap evaluation evidence.");
    const maximum = plus(6, times(descriptor.regions.length, 5), napEvaluation?.files.length ?? 0, ...descriptor.regions.map(region => region.fileCount));
    await admitWholeBrainCatalogMemory(options, plus(WINDOW, times(maximum, 1024)), "Connected Mini recovery file set");
    if (napEvaluation) await inspectMiniConnectedNapFiles(files, napEvaluation, engine.info.dev);
  }
  let applicationStateRestoreBytes = 0;
  if (applicationState) for (const role of APPLICATION_ROLES) {
    const image = applicationState[role];
    applicationStateRestoreBytes = plus(applicationStateRestoreBytes, await standaloneSqlite(files, `engine/${image.path}`, "selected application SQLite", image));
  }
  const inventory = await files.list(`${STAGE}/regions`, descriptor.regions.length);
  if (inventory.length !== descriptor.regions.length || inventory.some(name => !/^(0|[1-9][0-9]*)$/.test(name) || Number(name) >= descriptor.regions.length)) {
    throw new Error("Connected Mini retained region namespace differs from its exact descriptor.");
  }
  const links = await linkBank(files, bank, descriptor, normalizeLearned), regions: RegionDemand[] = [], retainedExpertCounts: number[] = [];
  const retainedDepths: number[] = [], retainedArchitectures: MiniNativeArchitectureDescriptor[] = [];
  const depthByRegion = new Map(miniDepthEntries(depthGrowth).map(entry => [entry.regionIndex, entry]));
  const learnedRegions: SavedMiniConnectedLearnedSelection["regions"][number][] | undefined = normalizeLearned ? [] : undefined;
  let pcmWavWindowSamples: number | undefined, animatedGifWindowFrames: number | undefined, audioCodecsEnabled = true, videoCodecsEnabled = true;
  for (const [i, region] of descriptor.regions.entries()) {
    const prefix = `${STAGE}/${region.path}`;
    const retainedBytes = await retainedTree(files, prefix, region, agentFork !== undefined);
    await requireRetainedSqlite(files, prefix);
    const role = overlays[i], inherited = await retainedParent(files, region, prefix, region.rootSha256, normalizeLearned && !role), original = inherited.source;
    retainedArchitectures.push(original.descriptor);
    // Native assembly inherits the first retained config for its exact file
    // media windows. This is a read-only fact, not sizing or resource policy.
    if (i === 0) {
      pcmWavWindowSamples = inherited.pcmWavWindowSamples;
      animatedGifWindowFrames = inherited.animatedGifWindowFrames;
    }
    audioCodecsEnabled &&= inherited.audioCodecEnabled;
    videoCodecsEnabled &&= inherited.videoCodecEnabled;
    if (region.originRootSha256 !== null) await retainedParent(files, region, `${prefix}/origin`, region.originRootSha256);
    else if ((await files.list(prefix, plus(region.fileCount, 1024))).includes("origin")) throw new Error("Connected Mini retained an undeclared origin.");
    const retained = region.roles.core;
    const core = role?.core ?? (normalizeLearned ? { path: `mini-connected-sources/${region.path}/state/${retained.path}`,
      bytes: retained.bytes, sha256: retained.sha256 } : undefined);
    const retainedExperts = original.expertCount ?? 0;
    retainedExpertCounts.push(retainedExperts);
    if (expertGrowth && expertGrowth.wire.regions[i]?.retainedExpertCount !== retainedExperts)
      throw new Error("Connected Mini expert growth changed the retained ancestor's actual cohort.");
    const selectedExperts = expertGrowth?.currentCounts[i] ?? retainedExperts;
    const { workspaceLatents, feedForward, layers: retainedLayers, workingMemoryItems } = original.descriptor.shape;
    retainedDepths.push(retainedLayers);
    const depth = depthByRegion.get(i);
    if (depth && depth.retainedLayers !== retainedLayers)
      throw new Error("Connected Mini depth growth changed the retained ancestor's actual depth.");
    const layers = depth?.currentLayers ?? retainedLayers;
    const payload: Payload = role ? await overlayHost(files, role.core, original.descriptor, selectedExperts, layers,
      routerGrowth?.regions[i]?.populations ?? [], normalizeLearned) : {
      packedLearnedStateBytes: original.packedLearnedStateBytes, trainingMasterBytes: original.trainingMasterBytes,
      pagingCensus: original.pagingCensus,
      controlsBytes: original.hostNonweightPayloadBytes, verificationScratchBytes: plus(times(original.hostNonweightPayloadBytes, 64), 2 * WINDOW),
      ...(inherited.normalized ? { normalized: inherited.normalized } : {})
    };
    if (learnedRegions && core && payload.normalized) learnedRegions.push({ index: i, parentRootSha256: region.rootSha256,
      source: role ? "overlay" : "retained", core: { ...core, ...payload.normalized } });
    if (role) await selectedActivity(files, `engine/${role.activity.path}`, role.activity, region.dModel, true);
    else await selectedActivity(files, `${prefix}/state/${region.roles.plasticity.path}`, region.roles.plasticity, region.dModel, false);
    regions.push({ ...payload, source: role ? "overlay" : "retained", sourceId: region.sourceId, width: region.dModel, feedForward, layers, workingMemoryItems,
      contextTokens: original.currentContextTokens, minimumContextTokens: original.minimumContextTokens, workspaceSlots: workspaceLatents, retainedBytes,
      selectedBytes: role ? plus(role.core.bytes, role.activity.bytes) : original.selectedRoleBytes });
  }
  const deepest = retainedDepths.reduce((index, layers, i) => layers > retainedDepths[index]! ? i : index, 0);
  if (depthGrowth?.version === 1 && depthGrowth.regionIndex !== deepest)
    throw new Error("Connected Mini depth growth did not append to its deepest retained region.");

  const retainedPresets = miniBpwPresetsForRegions(retainedArchitectures);
  return { root, files, engine, filesystemDeviceId, selected, manifest, descriptor, bank, applicationState, applicationStateRestoreBytes, links, regions,
    resume: execution && { checkpointId: execution.checkpointId, manifestSha256: execution.manifestSha256,
      minimumContextTokens: execution.minimumContextTokens, manifestBytes: execution.manifestBytes },
    learnedRegions, overlays, expertGrowth, depthGrowth, routerGrowth, retainedExpertCounts, napEvaluation, forkRoot: execution?.forkRoot,
    retainedMiniBpw: retainedPresets?.length === 1 ? retainedPresets[0] : undefined,
    retainedMiniBpwPresets: retainedPresets && retainedPresets.length > 1 ? retainedPresets : undefined,
    pcmWavWindowSamples: audioCodecsEnabled ? pcmWavWindowSamples : undefined,
    animatedGifWindowFrames: videoCodecsEnabled ? animatedGifWindowFrames : undefined };
}

async function inspectMiniConnectedNapFiles(files: JournalFiles, selected: ReturnType<typeof checkedMiniConnectedNapEvaluation>, device: bigint) {
  const manifest: unknown[] = [];
  for (const role of selected.files) {
    const path = `engine/${selected.directory}/${role.path}`, { info } = await files.owned(path, false);
    if (info.dev !== device || info.nlink !== 1n || info.size !== BigInt(role.bytes))
      throw new Error("Connected Mini Nap evaluation has a linked or changed selected member.");
    const index = MINI_CONNECTED_NAP_MANIFESTS.findIndex(name => name === role.path);
    if (index >= 0) {
      const text = await files.text(path);
      if (text.sha256 !== role.sha256) throw new Error("Connected Mini Nap evaluation manifest changed.");
      manifest[index] = json(text.raw);
    } else await files.read(path, async (fd, bytes) => {
      if (await files.hash(fd, 0, bytes) !== role.sha256) throw new Error("Connected Mini Nap evaluation data changed.");
    });
  }
  requireMiniConnectedNapManifestFiles(selected, manifest[0], manifest[1]);
}

async function inspectMiniConnectedPausedCapsule(files: JournalFiles, layout: Descriptor, checkpointId: string,
  manifestSha256: string, device: bigint): Promise<void> {
  const scope = `engine/.execution/${checkpointId}`, manifestPath = `${scope}/m-${manifestSha256}.json`;
  const owned = async (path: string, directory = false) => {
    const { info } = await files.owned(path, directory);
    if (info.dev !== device || !directory && info.nlink !== 1n)
      throw new Error("Connected Mini paused recovery contains an unowned capsule member.");
  };
  const checkFile = async (path: string, expected: { bytes: number; sha256: string }) => {
    await owned(path);
    await files.read(path, async (fd, size) => {
      if (size !== expected.bytes || await files.hash(fd, 0, size) !== expected.sha256)
        throw new Error("Connected Mini paused recovery capsule bytes differ from the selected receipts.");
    });
  };
  await owned("engine/.execution", true);
  const active = await lstat(join(files.root, "engine", ".execution", "active.json")).catch((error: NodeJS.ErrnoException) => {
    if (error.code !== "ENOENT") throw error;
    return undefined;
  });
  if (active) throw new Error("Connected Mini paused recovery refuses a concurrent legacy execution selector.");
  await owned(scope, true);
  await owned(manifestPath);
  const manifest = await files.text(manifestPath);
  if (manifest.sha256 !== manifestSha256) throw new Error("Connected Mini paused recovery lost its exact manifest bytes.");
  const capsule = selectedMiniConnectedCapsuleFiles(manifest.raw, layout.graphId, checkpointId, layout.regions.length);
  for (const [name, role] of capsule.files) await checkFile(`${scope}/${name}`, role);
  await owned(`${scope}/diagnostic`, true);
  const diagnosticPath = `${scope}/diagnostic/manifest.json`;
  await owned(diagnosticPath);
  const diagnostic = await files.text(diagnosticPath);
  if (diagnostic.sha256 !== capsule.diagnosticSha) throw new Error("Connected Mini paused recovery lost its exact diagnostic manifest.");
  const roles = selectedMiniConnectedDiagnosticFiles(diagnostic.raw, capsule.bindingId, capsule.diagnosticOwners);
  if (plus(diagnostic.bytes, ...roles.map(([, role]) => role.bytes)) !== capsule.diagnosticBytes)
    throw new Error("Connected Mini paused recovery diagnostic extent changed.");
  for (const [name, role] of roles) await checkFile(`${scope}/diagnostic/${name}`, role);
}

export interface SavedMiniConnectedSource {
  readonly brainId: string;
  readonly descriptor: MiniConnectedNativeArchitectureDescriptor;
  readonly selectedRootSha256: string;
  readonly workingMemorySlots: number;
  readonly contextWindowTokens: number;
  readonly retainedMiniBpw?: MiniBpwPreset;
  readonly retainedMiniBpwPresets?: readonly MiniBpwPreset[];
  readonly pcmWavWindowSamples?: number;
  readonly animatedGifWindowFrames?: number;
  readonly suspendedCheckpointId?: string;
  readonly napEvaluationRegistered?: true;
  readonly neuralEngineVerified: false;
}

export interface MiniConnectedCheckpointBinding {
  readonly architectureSha256: string;
  readonly selectedLinkBank: Readonly<Record<string, unknown>>;
  readonly selectedRegions?: readonly unknown[];
  readonly applicationState?: Readonly<Record<string, unknown>>;
}

export interface SavedMiniConnectedRootStamp {
  readonly brainId: string;
  readonly architectureSha256: string;
  readonly rootSha256: string;
  readonly linkBankSha256: string;
  readonly regions: readonly Readonly<{ index: number; parentRootSha256: string; coreSha256: string | null }>[];
}

/** An exact file receipt and canonical seals derived from its verified stream
 * bytes, not filenames/offsets, a reported training counter or a graph ID. */
export interface MiniConnectedLearnedRole extends Readonly<Receipt>, NormalizedMiniLearnedPayload {}

export interface SavedMiniConnectedLearnedSelection {
  readonly brainId: string;
  readonly descriptor: MiniConnectedNativeArchitectureDescriptor;
  readonly selectedRootSha256: string;
  readonly linkBank: MiniConnectedLearnedRole;
  /** Read-side birth identities, backed by each physically verified core. */
  readonly expertGrowth?: MiniConnectedExpertGrowth;
  readonly depthGrowth?: MiniConnectedDepthGrowth;
  readonly routerGrowth?: MiniConnectedRouterGrowth;
  readonly regions: readonly Readonly<{ index: number; parentRootSha256: string; source: "retained" | "overlay"; core: MiniConnectedLearnedRole }>[];
}

function checkedLearnedSelection(review: Awaited<ReturnType<typeof inspectSavedMiniConnectedFiles>>): SavedMiniConnectedLearnedSelection {
  const { selected, descriptor, bank, links, learnedRegions, expertGrowth, depthGrowth, routerGrowth } = review;
  if (!links.normalized || learnedRegions?.length !== descriptor.regions.length)
    throw new Error("Connected Mini selected learned roles were not fully verified.");
  return freezeData({ brainId: descriptor.graphId, selectedRootSha256: selected.sha256, descriptor: descriptor.wire,
    linkBank: { ...bank, ...links.normalized }, regions: learnedRegions, ...(expertGrowth ? { expertGrowth: expertGrowth.wire } : {}),
    ...(depthGrowth ? { depthGrowth } : {}), ...(routerGrowth ? { routerGrowth } : {}) });
}

/** Verify both physical selections and their normalized learned tensors. This
 * is read-only saved evidence, not a model load or merge approval. */
export async function readSavedMiniConnectedLearnedSelection(brainDirectory: string, brainId: string,
  options: WholeBrainCatalogReadOptions = {}): Promise<SavedMiniConnectedLearnedSelection> {
  const review = await inspectSavedMiniConnectedFiles(brainDirectory, brainId, options, undefined, ROOT_FILE, true);
  await review.files.current();
  return checkedLearnedSelection(review);
}

/** Re-read only the Root of a previously verified physical selection. This
 * binds its selectors to the known raw digest; it does not verify role files. */
export async function readSavedMiniConnectedRootStamp(brainDirectory: string, descriptor: MiniConnectedNativeArchitectureDescriptor,
  rootSha256: string, options: WholeBrainCatalogReadOptions = {}): Promise<SavedMiniConnectedRootStamp> {
  if (!sha(rootSha256)) throw new Error("Connected Mini fork baseline needs the original selected Root digest.");
  const brainId = descriptor.graphId, layout = inspectDescriptor(canonicalBasicData(descriptor), brainId);
  const files = await ownedMiniConnectedJournal(brainDirectory, brainId, options);
  const selected = await files.text(ROOT_FILE);
  if (selected.sha256 !== rootSha256) throw new Error("Connected Mini fork baseline selected another native Root.");
  const { bank, overlays } = selectedRoot(selected.raw, layout);
  await files.current(false);
  return freezeData({ brainId, architectureSha256: layout.sha256, rootSha256, linkBankSha256: bank.sha256,
    regions: layout.regions.map((region, index) => ({ index, parentRootSha256: region.rootSha256, coreSha256: overlays[index]?.core.sha256 ?? null })) });
}

/** Read the owned, Root-selected frontier descriptor without declaring the
 * cursor runnable or granting ordinary Load, Fork, or archive custody. */
export async function readSavedMiniConnectedExecutionManifest(brainDirectory: string, descriptor: MiniConnectedNativeArchitectureDescriptor,
  rootSha256: string, options: WholeBrainCatalogReadOptions = {}) {
  if (!sha(rootSha256)) throw new Error("Connected Mini execution needs its exact selected Root checksum.");
  const brainId = descriptor.graphId, layout = inspectDescriptor(canonicalBasicData(descriptor), brainId);
  const files = await ownedMiniConnectedJournal(brainDirectory, brainId, options);
  const original = await files.text(ROOT_FILE);
  if (original.sha256 !== rootSha256) throw new Error("Connected Mini execution selected another Root.");
  const { baseSelection: _base, ...execution } = await selectedExecutionManifest(files, original, layout);
  await files.current(false);
  return freezeData(execution);
}

async function selectedExecutionManifest(files: JournalFiles, original: { raw: string; sha256: string }, layout: Descriptor,
  expectedCheckpointId?: string) {
  const brainId = layout.graphId;
  const { [EXECUTION_FIELD]: cursor, ...source } = json(original.raw);
  const base = canonicalBasicData(source), sourceSha256 = digest(base);
  const baseSelection = selectedRoot(base, layout);
  const pointer = row(cursor), { checkpointId, turnId, manifestSha256, bytes } = pointer;
  if (!baseSelection.overlays.length || !baseSelection.applicationState ||
      canonical(original.raw) !== canonicalBasicData({ ...source, [EXECUTION_FIELD]: pointer }) ||
      !keys(pointer, ["format", "version", "checkpointId", "turnId", "manifestSha256", "bytes", "sourceRootSha256"]) ||
      pointer.format !== EXECUTION_FORMAT || pointer.version !== 1 || typeof checkpointId !== "string" || !/^[a-f0-9]{32}$/.test(checkpointId) ||
      expectedCheckpointId !== undefined && checkpointId !== expectedCheckpointId ||
      typeof turnId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(turnId) || !sha(manifestSha256) ||
      !count(bytes, 1) || pointer.sourceRootSha256 !== sourceSha256)
    throw new Error("Connected Mini cursor selector is not bound to its actual learned and application Root.");
  const saved = await files.text(`engine/.execution/${checkpointId}/m-${manifestSha256}.json`);
  if (saved.sha256 !== manifestSha256 || saved.bytes !== bytes) throw new Error("Connected Mini cursor lost its exact selected manifest bytes.");
  const manifest = json(saved.raw), frontier = row(manifest.frontier), binding = row(manifest.binding), worker = row(manifest.worker),
    presentation = row(manifest.presentation);
  const privateSearch = manifest.phase === "private-search";
  const minimumContextTokens = manifest.minimumContextTokens;
  const roles = [baseSelection.bank, ...Object.values(baseSelection.applicationState), ...baseSelection.overlays.flatMap(role => [role.core, role.activity])];
  const neuralFiles = Object.fromEntries(roles.map(({ path, bytes, sha256 }) => [path, { bytes, sha256 }]));
  if (manifest.format !== "omni-native-execution-checkpoint" || manifest.version !== 2 || manifest.status !== "suspended" ||
      !["single-pass", "selected-replay", "private-search"].includes(String(manifest.phase)) || manifest.brainId !== brainId || manifest.checkpointId !== checkpointId ||
      manifest.backend !== "cpu" || !count(minimumContextTokens) ||
      frontier.checkpointId !== checkpointId || frontier.turnId !== turnId ||
      frontier.phase !== (privateSearch ? "native-private-search-boundary" : "native-text-token-boundary") ||
      !sha(frontier.inputSha256) || typeof presentation.input !== "string" || typeof presentation.publishedText !== "string" ||
      !Array.isArray(presentation.actions) || worker.publishedText !== presentation.publishedText || !same(worker.actions, presentation.actions) ||
      privateSearch && (frontier.sampledTokens !== 0 || frontier.publishedTokens !== 0 || presentation.publishedText !== "") ||
      frontier.exactSupportedResume !== true || binding.brainId !== brainId || binding.turnId !== turnId ||
      !sha(binding.connectedMiniRuntimeSha256) || binding.attentionEpoch !== (Object.hasOwn(source, MINI_CONNECTED_ATTENTION_FIELD)
        ? checkedMiniConnectedFreshAttention(source[MINI_CONNECTED_ATTENTION_FIELD]).epoch : 0) || worker.brainId !== brainId || worker.turnId !== turnId ||
      binding.connectedMiniSourceSha256 !== sourceSha256 || manifest.bindingId !== digest(canonicalBasicData(binding)) ||
      Object.keys(neuralFiles).length !== roles.length || !same(manifest.neuralFiles, neuralFiles))
    throw new Error("Connected Mini cursor manifest lost its exact native turn or source binding.");
  if (Object.hasOwn(manifest, "connectedMiniBestWork")) checkedMiniConnectedBestWork(manifest.connectedMiniBestWork);
  return { brainId, rootSha256: original.sha256, sourceSha256, checkpointId, turnId, manifestSha256, manifest, baseSelection,
    minimumContextTokens, manifestBytes: saved.bytes };
}

/** A checkpoint acknowledgement carries the exact already-verified Root selection, not legacy scalar manifests. */
export async function readSavedMiniConnectedCheckpoint(brainDirectory: string, brainId: string,
  options: WholeBrainCatalogReadOptions = {}, pausedRecovery?: MiniConnectedPausedSelection
): Promise<{ metadataSha256: string; connectedMini: MiniConnectedCheckpointBinding }> {
  if (pausedRecovery) {
    const { files, selected, descriptor } = await inspectSavedMiniConnectedFiles(brainDirectory, brainId, options,
      new Map(), ROOT_FILE, false, undefined, undefined, pausedRecovery);
    await files.current();
    return miniConnectedCheckpointProof(selected, descriptor);
  }
  return readMiniConnectedCheckpoint(brainDirectory, brainId, options, ROOT_FILE);
}

/** Only a retained first assembly Root qualifies; live current is never a substitute. */
export async function readSavedMiniConnectedBirthCheckpoint(brainDirectory: string, brainId: string, options: WholeBrainCatalogReadOptions = {}) {
  return readMiniConnectedCheckpoint(brainDirectory, brainId, options, BIRTH_ROOT_FILE);
}

async function readMiniConnectedCheckpoint(brainDirectory: string, brainId: string, options: WholeBrainCatalogReadOptions,
  rootFile: SelectedRootFile): Promise<{ metadataSha256: string; connectedMini: MiniConnectedCheckpointBinding }> {
  const { files, selected, descriptor } = await inspectSavedMiniConnectedFiles(brainDirectory, brainId, options, undefined, rootFile);
  await files.current();
  return miniConnectedCheckpointProof(selected, descriptor);
}

function miniConnectedCheckpointProof(selected: { raw: string; sha256: string }, descriptor: Descriptor) {
  const root = json(selected.raw);
  return freezeData({ metadataSha256: selected.sha256, connectedMini: { architectureSha256: descriptor.sha256,
    selectedLinkBank: row(root.selectedLinkBank),
    ...(Array.isArray(root.selectedRegions) ? { selectedRegions: root.selectedRegions } : {}),
    ...(Object.hasOwn(root, "applicationState") ? { applicationState: row(root.applicationState) } : {}) } });
}

export interface SavedMiniConnectedReboundPair {
  readonly brainId: string;
  readonly storageDirectory: string;
  readonly descriptor: MiniConnectedNativeArchitectureDescriptor;
  readonly currentRootSha256: string;
  readonly originRootSha256: string;
  readonly neuralEngineVerified: false;
  readonly learnedSelection?: SavedMiniConnectedLearnedSelection;
  readonly reboundPause?: MiniConnectedPausedSelection;
}

type LearnedSelectionOptions = WholeBrainCatalogReadOptions & { readonly includeLearnedSelection?: true;
  readonly reboundPauseCheckpointId?: string };

async function requireReboundFileUnion(current: JournalFiles, origin: JournalFiles | undefined, selected: Map<string, number>, device: bigint) {
  let allowance = WINDOW;
  for (const path of selected.keys()) allowance = plus(allowance, times(16, Buffer.byteLength(path)), 1024);
  await admitWholeBrainCatalogMemory(current.options, allowance, "Connected Mini rebound file union");
  const directories = new Set([""]);
  for (let path of selected.keys()) {
    while (path.includes("/")) {
      path = path.slice(0, path.lastIndexOf("/"));
      if (directories.has(path)) break;
      directories.add(path);
    }
  }
  const visit = async (relative: string): Promise<void> => {
    current.options.signal?.throwIfAborted();
    const directory = directories.has(relative), bytes = selected.get(relative);
    if (!directory && bytes === undefined) throw new Error("Connected Mini rebound file closure contains an unselected entry.");
    const path = relative ? join(current.root, ...relative.split("/")) : current.root;
    const info = await lstat(path, { bigint: true });
    const known = current.identities.get(path) ?? origin?.identities.get(path);
    if (info.dev !== device || stamp(info) !== known ||
        (directory ? !info.isDirectory() : !info.isFile() || info.nlink !== 1n || info.size !== BigInt(bytes!))) {
      throw new Error("Connected Mini rebound file closure changed or contains linked or foreign data.");
    }
    if (!directory) { selected.delete(relative); return; }
    for await (const entry of await opendir(path)) await visit(relative ? `${relative}/${entry.name}` : entry.name);
  };
  await visit("");
  if (selected.size !== 0) throw new Error("Connected Mini rebound file closure is missing selected data.");
  await current.current();
  await origin?.current();
}

/** Independently verify the Worker-owned native output before adding host files
 * or publishing it. This read does not measure, admit or load a runtime. */
export async function verifySavedMiniConnectedReboundPair(brainDirectory: string, expected: Readonly<{
  brainId: string; currentRootSha256: string; originRootSha256: string; architectureSha256: string;
  originalDescriptor: MiniConnectedNativeArchitectureDescriptor;
}>, options: LearnedSelectionOptions = {}): Promise<SavedMiniConnectedReboundPair> {
  options.signal?.throwIfAborted();
  const { brainId, currentRootSha256, originRootSha256, architectureSha256, originalDescriptor } = expected;
  const source = row(originalDescriptor);
  if (!id(brainId) || !id(source.graphId) || source.graphId === brainId ||
      !sha(currentRootSha256) || !sha(originRootSha256) || !sha(architectureSha256)) {
    throw new Error("Connected Mini rebound needs exact fresh-owner selection receipts and its original descriptor.");
  }
  const { graphId: _originalId, sha256: _originalSeal, ...originalBody } = inspectDescriptor(canonicalBasicData(source), source.graphId).wire;
  const requested = resolve(brainDirectory);
  if (await realpath(requested) !== requested) throw new Error("Connected Mini rebound file closure requires its unlinked private owner directory.");
  const selected = new Map<string, number>();
  let reboundPause: MiniConnectedPausedSelection | undefined;
  if (options.reboundPauseCheckpointId !== undefined) {
    if (!/^[a-f0-9]{32}$/.test(options.reboundPauseCheckpointId) || options.includeLearnedSelection)
      throw new Error("Connected Mini rebound pause requires its exact original checkpoint coordinate.");
    const journal = await ownedMiniConnectedJournal(requested, brainId, options);
    const currentRoot = await journal.text(ROOT_FILE);
    const selector = row(json(currentRoot.raw)[EXECUTION_FIELD]);
    if (currentRoot.sha256 !== currentRootSha256 || selector.checkpointId !== options.reboundPauseCheckpointId || !sha(selector.manifestSha256))
      throw new Error("Connected Mini rebound pause changed its selected checkpoint.");
    await journal.current();
    reboundPause = Object.freeze({ rootSha256: currentRootSha256, checkpointId: options.reboundPauseCheckpointId,
      manifestSha256: selector.manifestSha256 });
  }
  const current = await inspectSavedMiniConnectedFiles(requested, brainId, options, selected, ROOT_FILE,
    options.includeLearnedSelection, undefined, undefined, reboundPause);
  if (current.selected.sha256 !== currentRootSha256 || current.descriptor.sha256 !== architectureSha256) {
    throw new Error("Connected Mini rebound lost its exact current selection or architecture receipt.");
  }
  const { graphId: _targetId, sha256: _targetSeal, ...currentBody } = current.descriptor.wire;
  if (!same(currentBody, originalBody)) throw new Error("Connected Mini rebound changed its original native descriptor body.");
  const origin = await inspectSavedMiniConnectedFiles(requested, brainId, options, selected, BIRTH_ROOT_FILE);
  if (origin.selected.sha256 !== originRootSha256 || !same(origin.descriptor.wire, current.descriptor.wire) ||
      origin.root !== current.root || origin.filesystemDeviceId !== current.filesystemDeviceId) {
    throw new Error("Connected Mini rebound lost its exact birth selection or architecture receipt.");
  }
  await requireReboundFileUnion(current.files, origin.files, selected, current.engine.info.dev);
  return freezeData({ brainId, storageDirectory: current.root, descriptor: current.descriptor.wire,
    currentRootSha256, originRootSha256, neuralEngineVerified: false,
    ...(reboundPause ? { reboundPause } : {}),
    ...(options.includeLearnedSelection ? { learnedSelection: checkedLearnedSelection(current) } : {}) });
}

type StageCheckpointOptions = LearnedSelectionOptions & { checkDisk?(bytes: number): Promise<void> };

interface StagedSavedMiniConnectedCheckpoint {
  readonly metadataSha256: string;
  readonly connectedMini: MiniConnectedCheckpointBinding;
  readonly learnedSelection?: SavedMiniConnectedLearnedSelection;
}

/** Copy only an authenticated native closure to a new, unpublished recovery owner.
 * No host-document, permissions, mutable scratch, or model Load is involved. */
export async function stageSavedMiniConnectedCheckpoint(brainDirectory: string, brainId: string, destination: string,
  options: StageCheckpointOptions = {}) {
  return stageMiniConnectedCheckpoint(brainDirectory, brainId, destination, options, ROOT_FILE);
}

/** Stage the first assembly as an ordinary same-owner checkpoint, without
 * placing an origin marker into the new destination. */
export async function stageSavedMiniConnectedBirthCheckpoint(brainDirectory: string, brainId: string, destination: string,
  options: StageCheckpointOptions = {}) {
  return stageMiniConnectedCheckpoint(brainDirectory, brainId, destination, options, BIRTH_ROOT_FILE);
}

/** Authenticate the original selection exactly as for a complete copy. No
 * raw conversation image, temporary context or paused turn is copied. */
export async function stageHistoryFreeMiniConnectedExport(brainDirectory: string, brainId: string, destination: string,
  scope: "current" | "origin", expectedRootSha256: string, options: StageCheckpointOptions, pause?: MiniConnectedPausedSelection) {
  if (!sha(expectedRootSha256) || pause && scope !== "current")
    throw new Error("Connected Mini export needs its exact original Root selection.");
  return stageMiniConnectedCheckpoint(brainDirectory, brainId, destination, options,
    scope === "origin" ? BIRTH_ROOT_FILE : ROOT_FILE, undefined, pause, expectedRootSha256);
}

/** Privately stage the committed source of one exactly reviewed native agent fork.
 * The paused selector proves the original scope; the child starts its own
 * invocation. Nothing in the parent execution directory is carried over. */
export async function stageSavedMiniConnectedAgentForkCheckpoint(brainDirectory: string, brainId: string, destination: string,
  expected: MiniConnectedPausedSelection, options: StageCheckpointOptions = {}) {
  const selector = row(expected), { rootSha256, checkpointId, manifestSha256 } = selector;
  if (!keys(selector, ["rootSha256", "checkpointId", "manifestSha256"]) || !sha(rootSha256) || !sha(manifestSha256) ||
      typeof checkpointId !== "string" || !/^[a-f0-9]{32}$/.test(checkpointId)) {
    throw new Error("Connected Mini agent Fork requires its exact reviewed paused Root and manifest identifiers.");
  }
  return stageMiniConnectedCheckpoint(brainDirectory, brainId, destination, options, ROOT_FILE,
    Object.freeze({ rootSha256, checkpointId, manifestSha256 }));
}

/** A paused turn may be staged only under the same identity, retaining the
 * full selected capsule and no historical manifests or mutable selector. */
export async function stageSavedMiniConnectedPausedRecovery(brainDirectory: string, brainId: string, destination: string,
  expected: MiniConnectedPausedSelection, options: StageCheckpointOptions = {}) {
  const selector = row(expected), { rootSha256, checkpointId, manifestSha256 } = selector;
  if (!keys(selector, ["rootSha256", "checkpointId", "manifestSha256"]) || !sha(rootSha256) || !sha(manifestSha256) ||
      typeof checkpointId !== "string" || !/^[a-f0-9]{32}$/.test(checkpointId) || options.includeLearnedSelection)
    throw new Error("Connected Mini paused recovery requires a closed same-owner Root and manifest selection.");
  return stageMiniConnectedCheckpoint(brainDirectory, brainId, destination, options, ROOT_FILE, undefined,
    Object.freeze({ rootSha256, checkpointId, manifestSha256 }));
}

async function stageMiniConnectedCheckpoint(brainDirectory: string, brainId: string, destination: string,
  options: StageCheckpointOptions, rootFile: SelectedRootFile, agentFork?: MiniConnectedPausedSelection,
  pausedRecovery?: MiniConnectedPausedSelection, historyFreeSource?: string): Promise<StagedSavedMiniConnectedCheckpoint> {
  const tracked = new Map<string, number>();
  const review = await inspectSavedMiniConnectedFiles(brainDirectory, brainId, options, tracked, rootFile,
    !agentFork && options.includeLearnedSelection, undefined, agentFork, pausedRecovery);
  const { files, selected, root, forkRoot } = review;
  if (historyFreeSource && selected.sha256 !== historyFreeSource)
    throw new Error("Connected Mini export selected another saved Root before history projection.");
  if (agentFork && (!forkRoot || [...tracked.keys()].some(path => path.split("/").includes(".execution"))))
    throw new Error("Connected Mini agent Fork cannot carry the parent execution capsule.");
  const requested = resolve(destination), parent = await realpath(dirname(requested)), target = join(parent, brainId);
  if (basename(requested) !== brainId || target === root || target.startsWith(join(root, "engine") + sep) ||
      ((agentFork || pausedRecovery) && target !== requested) || (agentFork && target.startsWith(root + sep))) {
    throw new Error("Connected Mini recovery staging needs a separate unpublished owner directory.");
  }
  await admitWholeBrainCatalogMemory(options, plus(WINDOW, times(tracked.size, 1024)), "Connected Mini recovery copy window");
  const stagedBytes = (path: string) => path === rootFile && forkRoot ? forkRoot.bytes.length : tracked.get(path)!;
  const totalBytes = exact([...tracked.keys()].reduce((sum, path) => sum + BigInt(stagedBytes(path)), 0n));
  await options.checkDisk?.(totalBytes);
  options.signal?.throwIfAborted();
  const window = Buffer.alloc(WINDOW);
  await mkdir(target, { mode: 0o700 });
  const created = await lstat(target, { bigint: true });
  try {
    const requireTarget = async () => {
      options.signal?.throwIfAborted();
      const inspected = await lstat(target, { bigint: true });
      if (!inspected.isDirectory() || inspected.ino !== created.ino || inspected.dev !== created.dev || await realpath(requested) !== target) {
        throw new Error("Connected Mini recovery stage lost its original unpublished owner.");
      }
    };
    const paths = historyFreeSource ? [...tracked.keys()].filter(keepMiniConnectedExportMember) :
      [...tracked.keys()].filter(path => path !== rootFile).sort().concat(rootFile);
    for (const relative of paths) {
      await options.checkDisk?.(stagedBytes(relative));
      await requireTarget();
      const to = join(target, ...(relative === rootFile ? ROOT_FILE : relative).split("/"));
      await mkdir(dirname(to), { recursive: true, mode: 0o700 });
      if (await realpath(dirname(to)) !== dirname(to)) throw new Error("Connected Mini recovery stage has a linked destination.");
      if (relative === rootFile && forkRoot) {
        // Keep the actual parent pause and its manifest selected through
        // this Root-last write, which touches only the private target.
        await files.current();
        await requireTarget();
        const output = await open(to, "wx", 0o600);
        try { await writeReturnChunk(output, forkRoot.bytes, 0, options.signal); await output.sync(); }
        finally { await output.close(); }
        continue;
      }
      await files.read(relative, async (source, bytes) => {
        if (bytes !== tracked.get(relative)) throw new Error("Connected Mini recovery copy extent changed.");
        const output = await open(to, "wx", 0o600);
        try {
          for (let offset = 0; offset < bytes;) {
            const chunk = window.subarray(0, Math.min(window.length, bytes - offset));
            await files.fill(source, chunk, offset);
            for (let written = 0; written < chunk.length;) {
              options.signal?.throwIfAborted();
              const { bytesWritten } = await output.write(chunk, written, chunk.length - written, offset + written);
              if (!bytesWritten) throw new Error("Connected Mini recovery stage stopped accepting its exact payload.");
              written += bytesWritten;
            }
            offset += chunk.length;
          }
          await output.sync();
        } finally { await output.close(); }
      });
    }
    if (historyFreeSource) {
      const projected = await writeHistoryFreeMiniSelection(review, tracked, target, requireTarget, options);
      const inventory = new Map<string, number>();
      const reopened = await inspectSavedMiniConnectedFiles(target, brainId, options, inventory);
      if (reopened.selected.sha256 !== projected.rootSha256 || reopened.descriptor.sha256 !== projected.architectureSha256)
        throw new Error("Connected Mini export did not reopen its projected graph.");
      await requireReboundFileUnion(reopened.files, undefined, inventory, created.dev);
      await files.current();
      await requireTarget();
      return miniConnectedCheckpointProof(reopened.selected, reopened.descriptor);
    }
    if (forkRoot) {
      const inventory = new Map<string, number>();
      const reopened = await inspectSavedMiniConnectedFiles(target, brainId, options, inventory, ROOT_FILE, options.includeLearnedSelection);
      if (reopened.selected.sha256 !== forkRoot.sha256 || reopened.descriptor.sha256 !== review.descriptor.sha256 ||
          inventory.size !== tracked.size || [...inventory].some(([path, size]) => !tracked.has(path) || size !== stagedBytes(path)))
        throw new Error("Connected Mini agent Fork reopened another committed source or file inventory.");
      await requireReboundFileUnion(reopened.files, undefined, inventory, created.dev);
      await files.current();
      await requireTarget();
      const proof = miniConnectedCheckpointProof(reopened.selected, reopened.descriptor);
      return options.includeLearnedSelection ? freezeData({ ...proof, learnedSelection: checkedLearnedSelection(reopened) }) : proof;
    }
    let proof;
    if (pausedRecovery || review.napEvaluation) {
      const inventory = new Map<string, number>();
      const reopened = await inspectSavedMiniConnectedFiles(target, brainId, options, inventory, ROOT_FILE, false, undefined, undefined, pausedRecovery);
      if (reopened.descriptor.sha256 !== review.descriptor.sha256 || inventory.size !== tracked.size ||
          [...inventory].some(([path, size]) => !tracked.has(path) || size !== stagedBytes(path)))
        throw new Error("Connected Mini recovery reopened another native file inventory.");
      await requireReboundFileUnion(reopened.files, undefined, inventory, created.dev);
      proof = miniConnectedCheckpointProof(reopened.selected, reopened.descriptor);
    } else proof = await readSavedMiniConnectedCheckpoint(target, brainId, options);
    await files.current();
    await requireTarget();
    if (proof.metadataSha256 !== selected.sha256) throw new Error("Connected Mini recovery stage differs from the original selected Root.");
    return options.includeLearnedSelection ? freezeData({ ...proof, learnedSelection: checkedLearnedSelection(review) }) : proof;
  } catch (error) {
    const current = await lstat(target, { bigint: true }).catch(() => undefined);
    // Only retire the newly acquired private directory; never an existing or replacement target.
    if (current?.isDirectory() && current.ino === created.ino && current.dev === created.dev) await rm(target, { recursive: true, force: true });
    throw error;
  }
}

/** The original file witness remains pinned until the projected copy reopens.
 * Re-seal each immutable retained tree first, then the descriptor, then its
 * bank header and finally the outer Root. Learned stream bytes never change. */
async function writeHistoryFreeMiniSelection(review: Awaited<ReturnType<typeof inspectSavedMiniConnectedFiles>>,
  tracked: ReadonlyMap<string, number>, target: string, requireTarget: () => Promise<void>, options: StageCheckpointOptions) {
  const { files, descriptor, selected, applicationState, bank } = review;
  const output = async (relative: string, bytes: number) => {
    await options.checkDisk?.(bytes);
    await requireTarget();
    const path = join(target, ...relative.split("/"));
    await mkdir(dirname(path), { mode: 0o700, recursive: true });
    if (await realpath(dirname(path)) !== dirname(path)) throw new Error("Connected Mini export has an unsafe staging path.");
    return path;
  };
  const write = async (relative: string, bytes: Buffer) => {
    const file = await open(await output(relative, bytes.length), "wx", 0o600);
    try { await writeReturnChunk(file, bytes, 0, options.signal); await file.sync(); }
    finally { await file.close(); }
    return digest(bytes);
  };
  const empty = async (relative: string, role: "conversation" | "working", owner: string) =>
    writeEmptyMiniConnectedExportStore(await output(relative, 2 * WINDOW), role, owner);
  const { sha256: originalArchitecture, ...body } = structuredClone(descriptor.wire);
  const parents = new Map<string, string>();
  for (const region of body.regions) {
    const prefix = STAGE + "/" + region.path;
    const project = async (directory: string, expected: string) => {
      const metadata = await files.text(directory + "/brain.json");
      if (metadata.sha256 !== expected) throw new Error("Connected Mini export lost a retained Mini Root.");
      const hash = await write(directory + "/brain.json", withoutNativeHistory(Buffer.from(metadata.raw)));
      if (tracked.has(directory + "/conversation.sqlite3")) await empty(directory + "/conversation.sqlite3", "conversation", region.sourceId);
      if (tracked.has(directory + "/state/working-memory.sqlite3")) await empty(directory + "/state/working-memory.sqlite3", "working", region.sourceId);
      return hash;
    };
    const original = region.rootSha256;
    region.rootSha256 = await project(prefix, original);
    parents.set(original, region.rootSha256);
    if (region.originRootSha256) region.originRootSha256 = await project(prefix + "/origin", region.originRootSha256);
    const closure = await retainedTreeSeal(new JournalFiles(target, target, options), prefix, region);
    region.fileCount = closure.fileCount;
    region.closureSha256 = closure.closureSha256;
  }
  const architectureSha256 = digest(canonicalBasicData(body));
  await write(STAGE_MANIFEST, Buffer.from(canonicalBasicData({ ...body, sha256: architectureSha256 })));
  const bankPath = "engine/" + bank.path;
  const bankSha256 = await transferLearnedMember(files, bankPath, await output(bankPath, bank.bytes), bank.bytes,
    Buffer.alloc(WINDOW), bank.sha256, { before: originalArchitecture, after: architectureSha256 });
  const next = rebindMiniConnectedExportRoot(json(selected.raw), parents, architectureSha256, bankSha256);
  if (applicationState) {
    const roles = structuredClone(applicationState);
    for (const role of ["conversation", "working"] as const) {
      const relative = "engine/" + roles[role].path;
      await empty(relative, role, descriptor.graphId);
      const stage = new JournalFiles(target, target, options);
      roles[role] = await stage.read(relative, async (file, bytes) =>
        ({ path: roles[role].path, bytes, sha256: await stage.hash(file, 0, bytes) }));
    }
    next.applicationState = roles;
  }
  const rootSha256 = await write(ROOT_FILE, Buffer.from(canonicalBasicData(next)));
  return { rootSha256, architectureSha256 };
}

export interface MiniConnectedLearnedReturnSelection {
  readonly parent: SavedMiniConnectedLearnedSelection;
  readonly child: SavedMiniConnectedLearnedSelection;
  readonly takeChildLinkBank: boolean;
  readonly takeChildRegions: readonly number[];
}

export interface StagedMiniConnectedLearnedReturn {
  readonly storageDirectory: string;
  readonly parentDirectory: string;
  readonly childDirectory: string;
  readonly childBrainId: string;
  readonly parentRootSha256: string;
  readonly childRootSha256: string;
  readonly selected: SavedMiniConnectedLearnedSelection;
  /** Only these engine-relative members are new; all other roles still belong to the parent. */
  readonly addedFiles: readonly Readonly<Receipt>[];
}

const stagedLearnedReturns = new WeakMap<StagedMiniConnectedLearnedReturn, Readonly<{
  candidate: JournalFiles; parent: JournalFiles; child: JournalFiles; parentWriteDirectories: ReadonlyMap<string, string>;
}>>();

/** Recheck the issued private candidate and its two exact sources before the
 * caller starts installation. This does not release or replace any owner. */
export async function assertStagedMiniConnectedLearnedReturnCurrent(stage: StagedMiniConnectedLearnedReturn): Promise<void> {
  const review = stagedLearnedReturns.get(stage);
  if (!review) throw new Error("Connected Mini learned return requires the original verified candidate.");
  await review.candidate.current(); await review.child.current(); await review.parent.current();
}

/** The only permitted stat drift before Root publication is our newly added
 * files touching three parent directories. Every old file and each watched
 * directory inode remains the same, including the old Root and manifest. */
export async function assertStagedMiniConnectedLearnedReturnPrecommit(stage: StagedMiniConnectedLearnedReturn): Promise<void> {
  const review = stagedLearnedReturns.get(stage);
  if (!review) throw new Error("Connected Mini learned return requires the original verified candidate.");
  await review.candidate.current(); await review.child.current(); await review.parent.current(true, review.parentWriteDirectories);
}

async function writeReturnChunk(file: FileHandle, bytes: Buffer, start: number, signal?: AbortSignal) {
  for (let offset = 0; offset < bytes.length;) {
    signal?.throwIfAborted();
    const { bytesWritten } = await file.write(bytes, offset, bytes.length - offset, start + offset);
    if (!bytesWritten) throw new Error("Connected Mini learned return could not write its exact candidate bytes.");
    offset += bytesWritten;
  }
}

async function transferLearnedMember(files: JournalFiles, source: string, destination: string, bytes: number, window: Buffer,
  expectedSha256?: string, bankPlan?: { before: string; after: string }, routerGraft?: RouterTemporalGraft): Promise<string> {
  if (routerGraft && (bankPlan || !expectedSha256)) throw new Error("Connected Mini learned return cannot combine unrelated archive rewrites.");
  return files.read(source, async (input, extent) => {
    if (extent !== bytes) throw new Error("Connected Mini learned return lost a reviewed file extent.");
    const output = await open(destination, "wx", 0o600), digest = createHash("sha256");
    const original = bankPlan || routerGraft ? createHash("sha256") : undefined;
    const write = async (data: Buffer, offset: number) => {
      await writeReturnChunk(output, data, offset, files.options.signal); digest.update(data);
    };
    try {
      let offset = 0;
      if ((bankPlan || routerGraft) && original) {
        const prefix = Buffer.alloc(8); await files.fill(input, prefix, 0);
        const size = exact(prefix.readBigUInt64LE());
        if (size < 2 || size > Math.min(bytes - 8, 100_000_000)) throw new Error("Connected Mini learned return lost the bounded native header.");
        await admitWholeBrainCatalogMemory(files.options, plus(times(16, size), WINDOW), "Connected Mini learned-return native header");
        const header = Buffer.alloc(size); await files.fill(input, header, 8);
        const raw = utf8(header), key = JSON.stringify(["__metadata__", "plan"]);
        if (bankPlan && row(json(raw).__metadata__).plan !== bankPlan.before)
          throw new Error("Connected Mini learned return selected another graph bank.");
        const rebound = Buffer.from(bankPlan ? rewriteNativeJsonValues(raw, new Map([[key, JSON.stringify(bankPlan.after)]])) :
          graftMiniConnectedRouterHeaderControls(raw, routerGraft!.changes.map(({ name, from, into }) =>
            ({ name, beforeSha256: into.sha256, sha256: from.sha256 }))), "utf8");
        if (rebound.length !== size) throw new Error("Connected Mini learned return cannot shift native tensor offsets.");
        original.update(prefix).update(header);
        await write(prefix, 0); await write(rebound, 8); offset = 8 + size;
      }
      const copyTo = async (stop: number) => {
        for (; offset < stop;) {
          const chunk = window.subarray(0, Math.min(window.length, stop - offset));
          await files.fill(input, chunk, offset); original?.update(chunk); await write(chunk, offset); offset += chunk.length;
        }
      };
      if (routerGraft && original) {
        const parent = routerGraft.source;
        await routerGraft.files.read(`engine/${parent.path}`, async (parentFile, parentBytes) => {
          if (parentBytes !== parent.bytes) throw new Error("Connected Mini learned return lost the original router activity extent.");
          for (const { from, into } of routerGraft.changes) {
            if (into.start < offset || into.end > bytes || from.end > parentBytes || from.end - from.start !== into.end - into.start)
              throw new Error("Connected Mini learned return cannot shift native router control offsets.");
            await copyTo(into.start);
            const copied = createHash("sha256");
            for (; offset < into.end;) {
              const chunk = window.subarray(0, Math.min(window.length, into.end - offset));
              await files.fill(input, chunk, offset); original.update(chunk);
              await routerGraft.files.fill(parentFile, chunk, from.start + offset - into.start);
              copied.update(chunk); await write(chunk, offset); offset += chunk.length;
            }
            if (copied.digest("hex") !== from.sha256) throw new Error("Connected Mini learned return copied another parent router activity stream.");
          }
        });
      }
      await copyTo(bytes);
      const selected = digest.digest("hex");
      if (expectedSha256 !== undefined && (original?.digest("hex") ?? selected) !== expectedSha256) {
        throw new Error("Connected Mini learned return lost selected source bytes while staging.");
      }
      await output.sync();
      return selected;
    } finally { await output.close(); }
  });
}

function liquidHeader(width: number) {
  const extent = times(4, width), raw = Buffer.from(canonicalBasicData({ "state.liquid": { dtype: "F32", shape: [1, width], data_offsets: [0, extent] } }));
  const padded = Math.ceil(raw.length / 8) * 8, header = Buffer.alloc(8 + padded, 32);
  header.writeBigUInt64LE(BigInt(padded)); raw.copy(header, 8);
  return { header, extent, bytes: plus(header.length, extent) };
}

function originalRouterTemporalFields(populations: number) {
  if (!count(populations)) throw new Error("Connected Mini learned return needs an exact original router frontier.");
  const fields = [...ROUTER_ACTIVITY_F32, ...ROUTER_ACTIVITY_I64];
  return ["forest.router", ...Array.from({ length: populations }, (_, index) => `forest.router.growth.${index}`)]
    .flatMap(prefix => fields.map(field => `${prefix}.${field}`));
}

export function requireMiniConnectedLearnedRouterTemporalPrefix(parent: ReadonlyMap<string, string>,
  candidate: ReadonlyMap<string, string>, populations: number) {
  if (originalRouterTemporalFields(populations).some(name => !sha(parent.get(name)) || parent.get(name) !== candidate.get(name)))
    throw new Error("Connected Mini learned return cannot replace the parent’s original router activity.");
}

interface RouterTemporalStream extends Tensor { readonly sha256: string }
async function readRouterTemporalPrefix(files: JournalFiles, core: Receipt, populations: number) {
  return files.read(`engine/${core.path}`, async (fd, bytes) => {
    if (bytes !== core.bytes) throw new Error("Connected Mini learned return lost a reviewed router core extent.");
    const header = await tensorIndex(files, fd, bytes), controls = header.metadata.controls;
    if (header.metadata.format !== "omni-mini-native-host-1" || typeof controls !== "string")
      throw new Error("Connected Mini learned return lost the verified native router archive.");
    const seals = json(controls), streams = new Map<string, RouterTemporalStream>();
    for (const name of originalRouterTemporalFields(populations)) {
      const extent = header.entries.get(name), saved = seals[name];
      if (!extent || !sha(saved) || await files.hash(fd, header.offset + extent.start, extent.end - extent.start) !== saved)
        throw new Error("Connected Mini learned return lost a selected router activity stream.");
      streams.set(name, { ...extent, start: header.offset + extent.start, end: header.offset + extent.end, sha256: saved });
    }
    return streams;
  });
}
const routerTemporalSeals = (streams: ReadonlyMap<string, RouterTemporalStream>) =>
  new Map([...streams].map(([name, stream]) => [name, stream.sha256]));

interface RouterTemporalGraft {
  readonly files: JournalFiles; readonly source: Receipt; readonly populations: number;
  readonly parent: ReadonlyMap<string, RouterTemporalStream>;
  readonly changes: readonly Readonly<{ name: string; from: RouterTemporalStream; into: RouterTemporalStream }>[];
}

async function planRouterTemporalGraft(parent: JournalFiles, parentCore: Receipt, child: JournalFiles, childCore: Receipt,
  populations: number): Promise<RouterTemporalGraft | undefined> {
  await admitWholeBrainCatalogMemory(parent.options, plus(WINDOW, times(8192, plus(populations, 1))), "Connected Mini learned-return router control census");
  const original = await readRouterTemporalPrefix(parent, parentCore, populations);
  const candidate = await readRouterTemporalPrefix(child, childCore, populations);
  const changes = [...original].flatMap(([name, from]) => {
    const into = candidate.get(name);
    if (!into || from.dtype !== into.dtype || !same(from.shape, into.shape) || from.end - from.start !== into.end - into.start)
      throw new Error("Connected Mini learned return cannot reinterpret the parent’s original router activity.");
    return from.sha256 === into.sha256 ? [] : [{ name, from, into }];
  }).sort((a, b) => a.into.start - b.into.start);
  return changes.length ? { files: parent, source: parentCore, populations, parent: original, changes } : undefined;
}

/** Rewrite only same-length checksum values, never names, tensor offsets, or learned stream metadata. */
export function graftMiniConnectedRouterHeaderControls(raw: string, replacements: readonly Readonly<{ name: string; beforeSha256: string; sha256: string }>[]) {
  const meta = row(json(raw).__metadata__), controls = typeof meta.controls === "string" ? json(meta.controls) : undefined;
  if (meta.format !== "omni-mini-native-host-1" || !controls) throw new Error("Connected Mini learned return lost its native control header.");
  const seen = new Set<string>();
  for (const { name, beforeSha256, sha256 } of replacements) {
    const field = /^forest\.router(?:\.growth\.(?:0|[1-9][0-9]*))?\.(.+)$/.exec(name)?.[1];
    if (![...ROUTER_ACTIVITY_F32, ...ROUTER_ACTIVITY_I64].some(expected => expected === field) ||
        seen.has(name) || !sha(beforeSha256) || !sha(sha256) || controls[name] !== beforeSha256)
      throw new Error("Connected Mini learned return found a changed or foreign router control seal.");
    seen.add(name); controls[name] = sha256;
  }
  return rewriteNativeJsonValues(raw, new Map([[JSON.stringify(["__metadata__", "controls"]), JSON.stringify(canonicalBasicData(controls))]]));
}

/** Whole regional cores have an independent expert namespace. Keep the
 * parent's original global sequence; append the child-only suffixes of the
 * authorized replacement regions in their original order. Never reindex a
 * cohort or borrow the child's replay/novelty state. */
function learnedReturnExpertGrowth(parent: Awaited<ReturnType<typeof inspectSavedMiniConnectedFiles>>,
  child: Awaited<ReturnType<typeof inspectSavedMiniConnectedFiles>>, takeRegions: readonly number[]) {
  const parentGrowth = parent.expertGrowth, childGrowth = child.expertGrowth, retained = parent.retainedExpertCounts;
  const parentBirths = parentGrowth?.wire.births ?? [], childBirths = childGrowth?.wire.births ?? [];
  if (!same(retained, child.retainedExpertCounts))
    throw new Error("Connected Mini learned return lost its common retained expert counts.");
  const parentCounts = parentGrowth?.currentCounts ?? retained, childCounts = childGrowth?.currentCounts ?? retained;
  const chosen = new Set(takeRegions);
  const childBySlot = new Map(childBirths.map(birth => [`${birth.regionIndex}:${birth.expertIndex}`, birth]));
  for (const birth of parentBirths) {
    if (chosen.has(birth.regionIndex) && childBySlot.get(`${birth.regionIndex}:${birth.expertIndex}`)?.evidenceSha256 !== birth.evidenceSha256) {
      throw new Error(`Connected Mini learned return has conflicting expert lineage in region ${birth.regionIndex + 1}; both originals were preserved.`);
    }
  }
  const added = childBirths.filter(birth => chosen.has(birth.regionIndex) && birth.expertIndex >= parentCounts[birth.regionIndex]!);
  if (!added.length) return parentGrowth;
  // Shared evidence may appear once in the original prefix, but cannot be
  // relabeled as a birth in another region (or as another ordinal).
  const seen = new Set(parentBirths.map(birth => birth.evidenceSha256));
  for (const birth of added) {
    if (seen.has(birth.evidenceSha256)) throw new Error("Connected Mini learned return found conflicting expert birth evidence; both originals were preserved.");
    seen.add(birth.evidenceSha256);
  }
  const roots = parent.descriptor.regions.map(region => region.rootSha256);
  const joined = checkedMiniConnectedExpertGrowth({ format: "omni-mini-connected-expert-growth", version: 1,
    noveltyStreak: parentGrowth?.wire.noveltyStreak ?? 0,
    regions: roots.map((parentRootSha256, index) => ({ parentRootSha256, retainedExpertCount: retained[index]! })),
    births: [...parentBirths, ...added] }, roots);
  if (joined.currentCounts.some((count, index) => count !== (chosen.has(index) ? childCounts : parentCounts)[index]))
    throw new Error("Connected Mini learned return lost a selected original expert cohort.");
  return joined;
}

export function selectMiniConnectedLearnedRouterGrowth(parentRoots: readonly string[], parent: MiniConnectedRouterGrowth | undefined,
  child: MiniConnectedRouterGrowth | undefined, takeRegions: readonly number[]) {
  if (!parent && !child) return undefined;
  const before = parent ? checkedMiniConnectedRouterGrowth(parent, parentRoots) : undefined;
  const learned = child ? checkedMiniConnectedRouterGrowth(child, parentRoots) : undefined;
  const chosen = new Set(takeRegions);
  const regions = parentRoots.map((parentRootSha256, index) => {
    const original = before?.regions[index]?.populations ?? [];
    const populations = chosen.has(index) ? learned?.regions[index]?.populations ?? [] : original;
    if (!same(populations.slice(0, original.length), original))
      throw new Error(`Connected Mini learned return cannot replace or remove the original router population in region ${index + 1}.`);
    return { parentRootSha256, populations };
  });
  return regions.some(region => region.populations.length) ?
    checkedMiniConnectedRouterGrowth({ format: ROUTER_GROWTH_FORMAT, version: 1, regions }, parentRoots) : undefined;
}

/** The parent keeps its queue. Do not import a birth from an episode that
 * its own real replay cursor is still going to complete. Fork rekeys job IDs
 * but not the source-evidence hash used by the native append protocol. */
async function requireIndependentLearnedReturnBirths(files: JournalFiles, descriptor: MiniConnectedNativeArchitectureDescriptor, conversation: Receipt,
  added: readonly MiniConnectedExpertGrowth["births"][number][]) {
  if (!added.length) return;
  const relative = `engine/${conversation.path}`;
  const { path } = await files.owned(relative, false);
  const evidence = new Set(added.map(birth => birth.evidenceSha256));
  await admitWholeBrainCatalogMemory(files.options, plus(2 * WINDOW, times(512, added.length)), "Connected Mini retained replay witness");
  await files.read(relative, async () => {
    const db = new DatabaseSync(sqliteFilename(path), { readOnly: true, allowExtension: false });
    try {
      db.exec("PRAGMA trusted_schema=OFF; PRAGMA query_only=ON; PRAGMA cache_size=-128");
      const table = db.prepare("SELECT type,sql FROM sqlite_schema WHERE name='mini_connected_replay_queue'").get();
      if (!table) return;
      if (table.type !== "table" || table.sql !== "CREATE TABLE mini_connected_replay_queue (singleton INTEGER PRIMARY KEY CHECK(singleton=1), payload TEXT NOT NULL)")
        throw new Error("Connected Mini learned return found a different retained replay queue layout.");
      const extent = db.prepare("SELECT length(CAST(payload AS BLOB)) AS bytes FROM mini_connected_replay_queue WHERE singleton=1").get()?.bytes;
      if (!count(extent, 1) || extent > conversation.bytes) throw new Error("Connected Mini learned return lost its selected replay queue extent.");
      await admitWholeBrainCatalogMemory(files.options, plus(WINDOW, times(24, extent)), "Connected Mini retained replay queue");
      const raw = db.prepare("SELECT payload FROM mini_connected_replay_queue WHERE singleton=1").get()?.payload;
      if (typeof raw !== "string" || Buffer.byteLength(raw, "utf8") !== extent) throw new Error("Connected Mini selected replay queue changed during its proof read.");
      for (const replayEvidence of checkedMiniConnectedReplayEvidence(json(raw), descriptor.graphId,
          descriptor.inheritedModalitySelectors, descriptor.regions)) {
        files.options.signal?.throwIfAborted();
        if (evidence.has(replayEvidence))
          throw new Error("Finish the parent's pending replay before returning this expert-birth evidence. Both brains were preserved.");
      }
    } finally { db.close(); }
  });
}

/** Build an uninstalled complete parent-owned candidate. Only reviewed child
 * banks/regions are selected; original parent history, liquid and application
 * state remain parent-owned. The caller retains quiescence/commit authority. */
export async function stageSavedMiniConnectedLearnedReturn(parentDirectory: string, childDirectory: string, destination: string,
  expected: MiniConnectedLearnedReturnSelection,
  options: WholeBrainCatalogReadOptions & { checkDisk(bytes: number): Promise<void> }): Promise<StagedMiniConnectedLearnedReturn> {
  const takeBank = expected.takeChildLinkBank, takeRegions = [...expected.takeChildRegions];
  if (typeof takeBank !== "boolean" || (!takeBank && !takeRegions.length) || expected.parent.brainId === expected.child.brainId ||
      takeRegions.some((index, i) => !count(index) || index >= expected.parent.regions.length || i > 0 && index <= takeRegions[i - 1]!)) {
    throw new Error("Connected Mini learned return needs an exact nonempty ordered role selection.");
  }
  const parentFiles = new Map<string, number>();
  const parent = await inspectSavedMiniConnectedFiles(parentDirectory, expected.parent.brainId, options, parentFiles, ROOT_FILE, true);
  const child = await inspectSavedMiniConnectedFiles(childDirectory, expected.child.brainId, options, undefined, ROOT_FILE, true);
  const parentRole = checkedLearnedSelection(parent), childRole = checkedLearnedSelection(child);
  const { graphId: _p, sha256: _ps, ...parentGraph } = parent.descriptor.wire;
  const { graphId: _c, sha256: _cs, ...childGraph } = child.descriptor.wire;
  if (!same(parentRole, expected.parent) || !same(childRole, expected.child) || !same(parentGraph, childGraph) ||
      !parent.applicationState || !child.applicationState) throw new Error("Connected Mini learned return lost its reviewed Roots, common graph or selected application roles.");
  await admitWholeBrainCatalogMemory(options, plus(WINDOW, times(parent.descriptor.regions.length, 2048),
    times(3072, plus(parent.expertGrowth?.wire.births.length ?? 0, child.expertGrowth?.wire.births.length ?? 0))),
  "Connected Mini learned-return regional expert history");
  const expertGrowth = learnedReturnExpertGrowth(parent, child, takeRegions);
  const routerGrowth = selectMiniConnectedLearnedRouterGrowth(parent.descriptor.regions.map(region => region.rootSha256),
    parent.routerGrowth, child.routerGrowth, takeRegions);
  let depthGrowth: MiniConnectedDepthGrowth | undefined;
  if (parent.depthGrowth?.version === 2 || child.depthGrowth?.version === 2) {
    const current = new Map(miniDepthEntries(parent.depthGrowth).map(entry => [entry.regionIndex, entry]));
    const learned = new Map(miniDepthEntries(child.depthGrowth).map(entry => [entry.regionIndex, entry]));
    for (const index of takeRegions) {
      const before = current.get(index), after = learned.get(index);
      if ((after?.currentLayers ?? 0) < (before?.currentLayers ?? 0))
        throw new Error("Connected Mini learned return cannot remove an original retained depth suffix.");
      if (after) current.set(index, { regionIndex: index, parentRootSha256: after.parentRootSha256,
        retainedLayers: after.retainedLayers, currentLayers: after.currentLayers });
    }
    if (current.size) depthGrowth = checkedMiniConnectedDepthSelection({ format: DEPTH_FORMAT, version: 2,
      regions: [...current.values()].sort((left, right) => left.regionIndex - right.regionIndex) }, parent.descriptor.wire);
  } else {
    const growingRegion = (parent.depthGrowth ?? child.depthGrowth)?.regionIndex;
    const takeChildDepth = growingRegion !== undefined && takeRegions.includes(growingRegion);
    depthGrowth = takeChildDepth ? child.depthGrowth : parent.depthGrowth;
    if (takeChildDepth && (depthGrowth?.currentLayers ?? 0) < (parent.depthGrowth?.currentLayers ?? 0))
      throw new Error("Connected Mini learned return cannot remove an original retained depth suffix.");
  }
  if (expertGrowth && expertGrowth !== parent.expertGrowth) {
    await requireIndependentLearnedReturnBirths(parent.files, parent.descriptor.wire, parent.applicationState.conversation,
      expertGrowth.wire.births.slice(parent.expertGrowth?.wire.births.length ?? 0));
  }
  const requested = resolve(destination), area = await realpath(dirname(requested)), target = join(area, parentRole.brainId);
  if (requested !== target || [parent.root, child.root].some(root => target === root || target.startsWith(root + sep)) ||
      (await lstat(area, { bigint: true })).dev !== parent.engine.info.dev) {
    throw new Error("Connected Mini learned return needs a new unlinked private owner on the parent volume.");
  }
  const regionIndices = new Set(takeRegions), replaceCohort = takeRegions.length > 0;
  const picked = parentRole.regions.map((region, index) => regionIndices.has(index) ? childRole.regions[index]!.core : region.core);
  const temporalGrafts = new Map<number, RouterTemporalGraft>();
  for (const index of takeRegions) {
    const originalPopulations = parent.routerGrowth?.regions[index]?.populations.length ?? 0;
    const plan = await planRouterTemporalGraft(parent.files, parentRole.regions[index]!.core, child.files, picked[index]!, originalPopulations);
    if (plan) temporalGrafts.set(index, plan);
  }
  const omit = new Set([ROOT_FILE, ...(takeBank ? [`engine/${parent.bank.path}`] : []), ...(replaceCohort ?
    parent.overlays.flatMap(value => [`engine/${value.core.path}`, `engine/${value.activity.path}`]) : [])]);
  const originalFiles = [...parentFiles].filter(([path]) => !omit.has(path));
  const liquid = replaceCohort ? parent.descriptor.regions.map((region, index) => parent.overlays[index]?.activity ?? liquidHeader(region.dModel)) : [];
  const total = [...originalFiles.map(([, bytes]) => bytes), takeBank ? child.bank.bytes : 0,
    ...(replaceCohort ? picked.map((value, index) => plus(value.bytes, liquid[index]!.bytes)) : [])].reduce((a, b) => plus(a, b), 0);
  await options.checkDisk(total);
  await admitWholeBrainCatalogMemory(options, plus(2 * WINDOW, times(parentFiles.size, 1024)), "Connected Mini learned-return copy window");
  options.signal?.throwIfAborted();
  await mkdir(target, { mode: 0o700 });
  const owner = await lstat(target, { bigint: true }), window = Buffer.alloc(WINDOW), addedFiles: Receipt[] = [];
  const sameOwner = (info?: BigIntStats) => info?.isDirectory() && info.dev === owner.dev && info.ino === owner.ino && info.birthtimeNs === owner.birthtimeNs;
  const requireOwner = async () => {
    options.signal?.throwIfAborted();
    if (!sameOwner(await lstat(target, { bigint: true })) || await realpath(target) !== target) {
      throw new Error("Connected Mini learned return lost its private staging directory.");
    }
  };
  const outputPath = async (relative: string, bytes: number) => {
    await options.checkDisk(bytes); await requireOwner();
    const path = join(target, ...relative.split("/"));
    await mkdir(dirname(path), { recursive: true, mode: 0o700 });
    if (await realpath(dirname(path)) !== dirname(path)) throw new Error("Connected Mini learned return has a linked staging destination.");
    return path;
  };
  const add = async (files: JournalFiles, from: Receipt, path: string, bankPlan?: { before: string; after: string }, routerGraft?: RouterTemporalGraft) => {
    const to = await outputPath(`engine/${path}`, from.bytes);
    const receipt = { path, bytes: from.bytes, sha256: await transferLearnedMember(files, `engine/${from.path}`, to, from.bytes, window,
      from.sha256, bankPlan, routerGraft) };
    addedFiles.push(receipt); return receipt;
  };
  try {
    for (const [path, bytes] of originalFiles) {
      await transferLearnedMember(parent.files, path, await outputPath(path, bytes), bytes, window);
    }
    const next = json(parent.selected.raw), cohort = randomUUID().replaceAll("-", "");
    if (expertGrowth && expertGrowth !== parent.expertGrowth) next[MINI_CONNECTED_EXPERT_GROWTH_FIELD] = expertGrowth.wire;
    if (depthGrowth) next[DEPTH_FIELD] = depthGrowth;
    if (routerGrowth) next[MINI_CONNECTED_ROUTER_GROWTH_FIELD] = routerGrowth;
    if (takeBank) next.selectedLinkBank = { ...(await add(child.files, child.bank, `mini-connected-banks/${cohort}.safetensors`, {
      before: child.descriptor.sha256, after: parent.descriptor.sha256 })), format: BANK, descriptorSha256: parent.descriptor.sha256 };
    if (replaceCohort) {
      const selected = [];
      for (const [index, region] of parent.descriptor.regions.entries()) {
        const path = `mini-connected-live/${cohort}/${index}`, activityPath = `${path}-activity.safetensors`;
        const core = await add(regionIndices.has(index) ? child.files : parent.files, picked[index]!, `${path}-core.safetensors`,
          undefined, temporalGrafts.get(index));
        const retained = liquid[index]!;
        let activity: Receipt;
        if ("path" in retained) activity = await add(parent.files, retained, activityPath);
        else {
          const to = await outputPath(`engine/${activityPath}`, retained.bytes);
          const source = `engine/mini-connected-sources/${region.path}/state/${region.roles.plasticity.path}`;
          activity = await parent.files.read(source, async (input, bytes) => {
            const index = await tensorIndex(parent.files, input, bytes), tensor = index.entries.get("state.liquid");
            if (!tensor || tensor.dtype !== "F32" || !same(tensor.shape, [1, region.dModel])) throw new Error("Connected Mini learned return lost the parent's retained liquid.");
            const output = await open(to, "wx", 0o600), checksum = createHash("sha256").update(retained.header);
            try {
              await writeReturnChunk(output, retained.header, 0, options.signal);
              for (let offset = 0; offset < retained.extent;) {
                const chunk = window.subarray(0, Math.min(window.length, retained.extent - offset));
                await parent.files.fill(input, chunk, index.offset + tensor.start + offset);
                await writeReturnChunk(output, chunk, retained.header.length + offset, options.signal);
                checksum.update(chunk); offset += chunk.length;
              }
              await output.sync();
            } finally { await output.close(); }
            return { path: activityPath, bytes: retained.bytes, sha256: checksum.digest("hex") };
          });
          addedFiles.push(activity);
        }
        selected.push({ index, parentRootSha256: region.rootSha256, core, activity });
      }
      next.selectedRegions = selected;
    }
    const wire = Buffer.from(canonicalBasicData(next), "utf8"), selectedRootSha256 = digest(wire);
    const temporary = await outputPath(`${ROOT_FILE}.${cohort}.next`, wire.length);
    const output = await open(temporary, "wx", 0o600);
    try { await writeReturnChunk(output, wire, 0, options.signal); await output.sync(); } finally { await output.close(); }
    await parent.files.current(); await child.files.current(); await requireOwner();
    await rename(temporary, join(target, ROOT_FILE)); // The candidate is Root-last; neither live owner is mutated.
    const candidate = await inspectSavedMiniConnectedFiles(target, parentRole.brainId, options, undefined, ROOT_FILE, true);
    const selected = checkedLearnedSelection(candidate);
    const samePayload = (left: MiniConnectedLearnedRole, right: MiniConnectedLearnedRole) => left.payloadSha256 === right.payloadSha256 &&
      left.parameterSha256 === right.parameterSha256 && left.bytes === right.bytes;
    for (const [index, graft] of temporalGrafts) {
      const actual = await readRouterTemporalPrefix(candidate.files, selected.regions[index]!.core, graft.populations);
      requireMiniConnectedLearnedRouterTemporalPrefix(routerTemporalSeals(graft.parent), routerTemporalSeals(actual), graft.populations);
    }
    if (selected.selectedRootSha256 !== selectedRootSha256 || selected.descriptor.sha256 !== parent.descriptor.sha256 ||
        !same(candidate.expertGrowth?.wire ?? null, expertGrowth?.wire ?? null) ||
        !same(candidate.depthGrowth ?? null, depthGrowth ?? null) ||
        !same(candidate.routerGrowth ?? null, routerGrowth ?? null) ||
        !samePayload(selected.linkBank, (takeBank ? childRole : parentRole).linkBank) ||
        selected.regions.some((region, index) => temporalGrafts.has(index) ?
          region.core.parameterSha256 !== picked[index]!.parameterSha256 || region.core.bytes !== picked[index]!.bytes :
          !samePayload(region.core, picked[index]!))) {
      throw new Error("Connected Mini learned return candidate did not preserve the reviewed role streams.");
    }
    await candidate.files.current(); await parent.files.current(); await child.files.current(); await requireOwner();
    const parentWriteDirectories = new Map<string, string>();
    for (const relative of ["engine", ...(takeBank ? ["engine/mini-connected-banks"] : []), ...(replaceCohort ? ["engine/mini-connected-live"] : [])]) {
      const path = join(parent.root, relative);
      if (parent.files.identities.has(path)) {
        const { info } = await parent.files.owned(relative, true);
        parentWriteDirectories.set(path, directoryIdentity(info));
      }
    }
    const staged = freezeData({ storageDirectory: target, parentDirectory: parent.root, childDirectory: child.root, childBrainId: childRole.brainId,
      parentRootSha256: parentRole.selectedRootSha256, childRootSha256: childRole.selectedRootSha256, selected, addedFiles });
    stagedLearnedReturns.set(staged, { candidate: candidate.files, parent: parent.files, child: child.files, parentWriteDirectories });
    return staged;
  } catch (error) {
    const current = await lstat(target, { bigint: true }).catch(() => undefined);
    if (sameOwner(current) && await realpath(target).catch(() => undefined) === target) await rm(target, { recursive: true, force: true });
    throw error;
  }
}

/** Authenticates saved files only; no RCC measurement, Load or grant. */
export async function readSavedMiniConnectedSource(brainDirectory: string, brainId: string,
  options: WholeBrainCatalogReadOptions & { inspectSuspended?: true } = {}): Promise<SavedMiniConnectedSource> {
  const { files, descriptor, selected, regions, pcmWavWindowSamples, animatedGifWindowFrames, resume, napEvaluation,
    retainedMiniBpw, retainedMiniBpwPresets } = await inspectSavedMiniConnectedFiles(
    brainDirectory, brainId, options, undefined, ROOT_FILE, false, options.inspectSuspended);
  await files.current();
  return freezeData({ brainId, descriptor: descriptor.wire, selectedRootSha256: selected.sha256,
    workingMemorySlots: plus(...regions.map(region => region.workingMemoryItems)),
    contextWindowTokens: Math.min(...regions.map(region => region.contextTokens)),
    ...(retainedMiniBpw === undefined ? {} : { retainedMiniBpw }),
    ...(retainedMiniBpwPresets === undefined ? {} : { retainedMiniBpwPresets }),
    ...(pcmWavWindowSamples === undefined ? {} : { pcmWavWindowSamples }),
    ...(animatedGifWindowFrames === undefined ? {} : { animatedGifWindowFrames }),
    ...(napEvaluation ? { napEvaluationRegistered: true as const } : {}),
    ...(resume ? { suspendedCheckpointId: resume.checkpointId } : {}), neuralEngineVerified: false });
}

/** Verify exact native data for a privately frozen nested Merge input. No
 * application activation, file mutation, model construction, or worker grant. */
export async function readSavedMiniConnectedMergeGeometry(brainDirectory: string, brainId: string,
  options: WholeBrainCatalogReadOptions = {}) {
  const reviewed = await inspectSavedMiniConnectedFiles(brainDirectory, brainId, options);
  if (!reviewed.applicationState) throw new Error("Connected Mini nested Merge lost its exact application selection.");
  await reviewed.files.current();
  return freezeData({ descriptor: reviewed.descriptor.wire, rootSha256: reviewed.selected.sha256,
    applicationState: reviewed.applicationState, regions: reviewed.regions });
}

/** Count-only scheduler wake; no other SQLite image, link or region is opened.
 * Work still requires the already-mounted native owner and full queue proof. */
export async function readSavedMiniConnectedReplayCount(brainDirectory: string, brainId: string, architectureSha256: string,
  options: WholeBrainCatalogReadOptions = {}): Promise<number> {
  const files = await ownedMiniConnectedJournal(brainDirectory, brainId, options);
  const selected = json((await files.text(ROOT_FILE)).raw);
  if (!sha(architectureSha256) || selected.format !== ROOT || selected.formatVersion !== 1 || selected.brain_id !== brainId ||
      selected.architectureSha256 !== architectureSha256) throw new Error("Connected Mini replay wake has another selected owner or graph.");
  if (Object.hasOwn(selected, EXECUTION_FIELD) || !Object.hasOwn(selected, "applicationState")) {
    await files.current(false);
    return 0;
  }
  const receipt = applicationSelection(selected.applicationState).conversation, relative = `engine/${receipt.path}`;
  await standaloneSqlite(files, relative, "replay queue", receipt);
  const { path } = await files.owned(relative, false);
  const pending = await files.read(relative, async (fd, bytes) => {
    const header = Buffer.alloc(2); await files.fill(fd, header, 18);
    if (header[0] !== 1 || header[1] !== 1) throw new Error("Connected Mini replay queue is not a sealed rollback-mode image.");
    const db = new DatabaseSync(sqliteFilename(path), { readOnly: true, allowExtension: false });
    try {
      db.exec("PRAGMA trusted_schema=OFF; PRAGMA query_only=ON; PRAGMA cache_size=-128");
      const owner = db.prepare("SELECT value FROM meta WHERE key=?");
      if (owner.get("brain_id")?.value !== brainId || owner.get("format")?.value !== "omni-neural-conversation-ledger")
        throw new Error("Connected Mini replay queue conversation has another owner.");
      const table = db.prepare("SELECT type,sql FROM sqlite_schema WHERE name='mini_connected_replay_queue'").get();
      if (!table) return 0;
      if (table.type !== "table" || table.sql !== "CREATE TABLE mini_connected_replay_queue (singleton INTEGER PRIMARY KEY CHECK(singleton=1), payload TEXT NOT NULL)")
        throw new Error("Connected Mini replay queue has another selected layout.");
      const size = db.prepare("SELECT length(CAST(payload AS BLOB)) AS bytes FROM mini_connected_replay_queue WHERE singleton=1").get()?.bytes;
      if (!count(size, 1) || size > bytes) throw new Error("Connected Mini replay queue has no exact payload extent.");
      await admitWholeBrainCatalogMemory(options, plus(WINDOW, times(24, size)), "Connected Mini replay wake payload");
      const payload = db.prepare("SELECT payload FROM mini_connected_replay_queue WHERE singleton=1").get()?.payload;
      if (typeof payload !== "string" || Buffer.byteLength(payload, "utf8") !== size) throw new Error("Connected Mini replay queue changed while reading.");
      const queue = json(payload);
      if ((queue.version !== 1 && queue.version !== 2) || queue.brainId !== brainId || !Array.isArray(queue.pending) ||
          !Array.isArray(queue.completed)) throw new Error("Connected Mini replay queue belongs to another owner or version.");
      return queue.pending.length;
    } finally { db.close(); }
  });
  await requireNoSqliteSidecars(files, relative, "replay queue");
  await files.current(false);
  return pending;
}

export async function planSavedMiniConnectedRuntime(brainDirectory: string, brainId: string, selection: MiniConnectedRccSelection,
  measure: (target: MiniConnectedRccMeasurementTarget) => Promise<MiniConnectedRccMeasurement>,
  options: WholeBrainCatalogReadOptions & { resumeCheckpointId?: string } = {}): Promise<SavedMiniConnectedRuntimePlan> {
  const policy = selectPolicy(selection);
  const { root, files, engine, filesystemDeviceId, selected, manifest, descriptor, bank, applicationState,
    applicationStateRestoreBytes, links, regions, resume, routerGrowth } = await inspectSavedMiniConnectedFiles(brainDirectory, brainId, options,
      undefined, ROOT_FILE, false, options.resumeCheckpointId);
  const cudaProjectionCohort = policy.cudaProjectionCohort && decodeMiniRegionalCudaProjectionCohort(policy.cudaProjectionCohort, regions.length);
  const regionalProjection = cudaProjectionCohort ? undefined : selectMiniRegionalProjection(policy.settings, regions.length);
  const contextTokens = Math.min(...regions.map(region => region.contextTokens));
  const minimumContextTokens = Math.max(resume?.minimumContextTokens ?? 0, ...regions.map(region => region.minimumContextTokens));
  const workingMemoryItems = plus(...regions.map(region => region.workingMemoryItems));
  const retainedRegionBytes = plus(...regions.map(region => region.retainedBytes));
  const selectedRoleBytes = plus(bank.bytes, ...regions.map(region => region.selectedBytes));
  const packedLearnedStateBytes = plus(links.packedLearnedStateBytes, ...regions.map(region => region.packedLearnedStateBytes));
  const trainingMasterBytes = plus(links.trainingMasterBytes, ...regions.map(region => region.trainingMasterBytes));
  const nonpackedControlBytes = plus(...regions.map(region => region.controlsBytes));
  const extraRouterNeurons = (routerGrowth?.regions ?? []).reduce((total, region) =>
    region.populations.reduce((count, population) => plus(count, population.neurons), total), 0);
  // The format-9 decoder runs the original leaves, not N layers at the full
  // joined width. It retains both leaves' working state and the joint signals.
  const geometry: NativeContextGeometry = {
    leaves: regions.map((region, index) => ({ prefix: `mini-region-${index}`, width: region.width, layers: region.layers, workspaceSlots: region.workspaceSlots })),
    attentionLayers: plus(...regions.map(region => region.layers)),
    kvBytesPerToken: plus(...regions.map(region => times(8, region.width, region.layers))),
    workspaceStateBytes: plus(...regions.map(region => times(4, region.workspaceSlots, plus(times(2, region.width), 1)))),
    connectedActivityBytes: plus(times(4, plus(times(2, descriptor.width), descriptor.vsaDimensions, times(regions.length, 261))),
      times(128, extraRouterNeurons))
  };
  const measurementTarget = Object.freeze({ brainId, storageDirectory: root, engineDirectory: engine.path, filesystemDeviceId });
  const { resources, benchmark, filesystemDeviceId: measuredDevice, selectedStorage } = await measure(measurementTarget);
  if (Boolean(policy.configuredStorage) !== Boolean(selectedStorage))
    throw new Error("Connected Mini configured spill needs its actual Main-authorized saved owner and measured volume.");
  const storage = selectedStorage?.snapshot, allocationUnit = Math.max(4096, ...(storage?.groups.map(group => group.allocationUnitBytes) ?? []));
  if (measuredDevice !== filesystemDeviceId || benchmark.volumeId !== filesystemDeviceId) {
    throw new Error("Connected Mini RCC measurements must describe the selected primary engine volume.");
  }
  if (!count(resources.totalMemoryBytes, 1) || !count(resources.availableMemoryBytes) || resources.availableMemoryBytes > resources.totalMemoryBytes ||
      !count(resources.diskTotalBytes, 1) || !count(resources.diskFreeBytes) || resources.diskFreeBytes > resources.diskTotalBytes ||
      resources.diskBlockSizeBytes !== undefined && !count(resources.diskBlockSizeBytes, 1) ||
      !Number.isFinite(benchmark.memoryBytesPerSecond) || benchmark.memoryBytesPerSecond <= 0 ||
      !Number.isFinite(benchmark.storageBytesPerSecond) || benchmark.storageBytesPerSecond <= 0) {
    throw new Error("Connected Mini RCC requires actual well-formed Main resource measurements.");
  }
  const price = (effectiveSystemRamBudgetBytes?: number) => planWorkingMemory({ request: {
    mode: "auto", systemRamMode: policy.systemRamMode, systemRamSharePercent: policy.systemRamSharePercent,
    storagePoolMode: policy.storagePoolMode, storagePoolBytes: policy.storagePoolBytes }, resources, benchmark, hardwareTier: descriptor.hardwareTier,
    modelBytes: plus(packedLearnedStateBytes, nonpackedControlBytes), nonpackedControlBytes,
    runtimeMetadataReserveBytes: plus(times(12, selected.bytes), times(12, manifest.bytes), resume ? plus(times(12, resume.manifestBytes), 2 * WINDOW) : 0,
      Math.max(links.verificationScratchBytes,
      ...regions.map(region => region.verificationScratchBytes))),
    savedMini: { selectedRoleBytes, trainingMasterBytes, contextTokens, contextFloorTokens: contextTokens },
    modelContextGeometry: geometry, modelContextLimitTokens: contextTokens, modelHiddenSize: descriptor.width,
    modelWorkspaceSlots: plus(...regions.map(region => region.workspaceSlots)), fixedWorkingMemoryItems: workingMemoryItems,
    effectiveSystemRamBudgetBytes, miniPrimaryKvSpill: Boolean(storage), miniTrainingSpill: trainingEstimate, spillStorage: storage,
    minimumStoragePoolBytes: policy.minimumStoragePoolBytes, acceleratorAvailable: false, allowStorageSpill: false, admissionScope: "existing-runtime" });
  const trainingEstimate = policy.settings?.allowStorageSpill ? miniTrainingSpillPlan(combineMiniPagingCensus([links.pagingCensus,
    ...regions.map(region => region.pagingCensus)]), {
    graphBytes: miniTrainingGraphBytes(contextTokens, regions.map(region => ({ width: region.width, feedForward: region.feedForward,
      vocabSize: descriptor.wire.shape.vocabSize, workspaceSlots: region.workspaceSlots }))),
    allocationUnitBytes: Math.max(allocationUnit, resources.diskBlockSizeBytes ?? 4096), operatorSamples: contextTokens }) : undefined;
  const fullRegionCpuHotBytes = Object.freeze(regions.map(region => plus(region.packedLearnedStateBytes, region.trainingMasterBytes)));
  const evaluate = (budget?: number) => {
    const rcc = price(budget);
    const memory = rcc.context.evidence;
    const trainingSpill = trainingEstimate && rcc.offload.modelOffloadScratchBytes ===
      plus(trainingEstimate.modelStorageBytes, trainingEstimate.privateStorageBytes, trainingEstimate.activationStorageBytes) ? trainingEstimate : undefined;
    const regionCpuHotBytes = trainingSpill ? regions.map(region => plus(region.pagingCensus.maximumOwnerBytes,
      region.pagingCensus.unpageableOwnerBytes, times(4096, region.pagingCensus.owners.length))) : fullRegionCpuHotBytes;
    const ordinaryDemand = plus(rcc.resources.residentFoundationBytes, memory.selectedContextResidentBytes,
      times(workingMemoryItems, memory.estimatedResidentMemoryItemBytes), memory.reservedTrainingTransferBytes);
    const pageTokens = memory.pageTokens;
    if (!count(pageTokens, 1)) throw new Error("Connected Mini RCC must measure the existing paging geometry.");
    // The Worker divides its second set of budgets across the regional
    // owners and separately owns its root pagers.
    const rootHot = trainingSpill ? plus(links.pagingCensus.maximumOwnerBytes, links.pagingCensus.unpageableOwnerBytes,
      times(4096, links.pagingCensus.owners.length)) : plus(links.packedLearnedStateBytes, links.trainingMasterBytes);
    const hotFloor = Math.max(rootHot, plus(...regionCpuHotBytes));
    const exactRegionResident = regions.map(region => plus(
      times(contextTokens, plus(times(8, region.width, region.layers), 96, Math.ceil(times(4096, region.layers) / pageTokens))),
      times(4, region.workspaceSlots, plus(times(2, region.width), 1))));
    const mapped = storage ? priceMiniConnectedRegionalKv(regions, contextTokens, pageTokens, allocationUnit, memory.selectedContextResidentBytes) : undefined;
    // The chosen drive layout and the resident map must describe the same
    // exact regions; the Worker receives both or neither.
    const regionResidentBytes = mapped?.scratchBytes ? mapped.regionResidentBytes : exactRegionResident;
    const residentFloor = mapped?.scratchBytes ? mapped.residentBytes
      : Math.max(memory.selectedContextResidentBytes, plus(...exactRegionResident));
    // The full prompt has real per-region logits/hidden and a joined row.
    const fullOutputBytesPerToken = plus(times(48, descriptor.width), ...regions.map(region => times(4, plus(
      times(32, region.width), times(8, region.feedForward), times(2, descriptor.wire.shape.vocabSize),
      times(8, Math.max(1, Math.min(256, region.workspaceSlots)), region.width)))));
    const immediateOutputBytes = times(contextTokens, plus(times(48, descriptor.width), ...regions.map(region =>
      times(8, plus(region.width, descriptor.wire.shape.vocabSize)))));
    const tileFloor = Math.max(WINDOW, trainingSpill ? plus(trainingSpill.workingRamBytes, trainingSpill.maximumOperatorRamBytes) : 0,
      times(16, pageTokens, Math.max(...regions.map(region => region.width))),
      trainingSpill ? immediateOutputBytes : times(contextTokens, fullOutputBytesPerToken));
    const minimumSplitPagerReservationBytes = plus(times(2, plus(hotFloor, residentFloor)), tileFloor);
    const requiredCurrentRamBytes = Math.max(ordinaryDemand, plus(rcc.resources.runtimeOverheadBytes, minimumSplitPagerReservationBytes));
    return { rcc, hotFloor, residentFloor, tileFloor, pageTokens, mapped, regionResidentBytes, regionCpuHotBytes, trainingSpill,
      minimumSplitPagerReservationBytes, requiredCurrentRamBytes };
  };
  let selectedRam = evaluate();
  const startingBudget = selectedRam.rcc.resources.systemRamBudgetBytes, safeBudget = selectedRam.rcc.resources.safeRamPoolBytes;
  const capacityFits = (value: ReturnType<typeof evaluate>) => value.rcc.allowed &&
    value.rcc.resources.systemRamBudgetBytes >= value.requiredCurrentRamBytes;
  if (policy.ramPreference && safeBudget > startingBudget && !capacityFits(selectedRam) && capacityFits(evaluate(safeBudget))) {
    let lower = startingBudget, upper = safeBudget;
    for (let step = 0; step < 32 && upper - lower > 1024 ** 2; step++) {
      const middle = lower + Math.floor((upper - lower) / 2);
      if (capacityFits(evaluate(middle))) upper = middle; else lower = middle;
    }
    const increase = demandAllocationIncrease({ currentCeilingBytes: startingBudget, capacityBytes: safeBudget,
      authorizedMaximumBytes: safeBudget, requiredBytes: upper, enabled: true, autoIncrease: true });
    const candidate = evaluate(increase.ceilingBytes);
    if (increase.fitsSelectedMargin && capacityFits(candidate)) {
      selectedRam = candidate;
      candidate.rcc.resources = { ...candidate.rcc.resources, systemRamBaselineBudgetBytes: startingBudget,
        systemRamEffectivePercent: increase.effectivePercent ?? undefined, systemRamPlannedDemandBytes: upper };
      candidate.rcc.warnings = [...candidate.rcc.warnings,
        "RAM auto-increase raised the allocation for the same saved Connected Mini geometry; the current Main grant still gates Load."];
    }
  }
  const { rcc, hotFloor, residentFloor, tileFloor, pageTokens, mapped, regionResidentBytes, regionCpuHotBytes, trainingSpill,
    minimumSplitPagerReservationBytes, requiredCurrentRamBytes } = selectedRam;
  const blockers = [...rcc.blockers];
  // Existing immutable images already occupy measured disk. Charge only the
  // new mutable copies in addition to the normal saved-runtime write demand.
  const trainingBytes = trainingSpill ? plus(trainingSpill.modelStorageBytes, trainingSpill.privateStorageBytes, trainingSpill.activationStorageBytes) : 0;
  const coldBytes = plus(mapped?.scratchBytes ?? 0, trainingBytes);
  const storagePool = rcc.resources.sharedStoragePoolBytes;
  const operationWriteBytes = plus(rcc.diskSpace.operationWriteBytes, applicationStateRestoreBytes);
  const primaryRequiredBytes = plus(rcc.diskSpace.modelBytes, rcc.diskSpace.checkpointBytes, rcc.diskSpace.futureGrowthBytes, operationWriteBytes);
  const diskReport = (snapshot?: AuthorizedSpillStorageSnapshot) => calculateDiskSpaceReport({
    measuredAt: rcc.diskSpace.measuredAt, diskTotalBytes: rcc.diskSpace.diskTotalBytes, diskFreeBytes: rcc.diskSpace.diskFreeBytes,
    mandatoryReserveBytes: rcc.diskSpace.mandatoryReserveBytes,
    components: { ...rcc.diskSpace, maximumWorkingMemorySpillBytes: minimumPrimarySpillBytes(snapshot,
      { selectedPoolBytes: storagePool, primaryRequiredBytes }, coldBytes), operationWriteBytes }
  });
  const diskSpace = applicationStateRestoreBytes || storage ? diskReport(storage) : rcc.diskSpace;
  if (applicationStateRestoreBytes) {
    const simultaneousBytes = plus(diskSpace.modelBytes, diskSpace.checkpointBytes, diskSpace.maximumWorkingMemorySpillBytes,
      diskSpace.futureGrowthBytes, diskSpace.operationWriteBytes);
    if (diskSpace.paused || simultaneousBytes > rcc.resources.sharedStoragePoolBytes) {
      blockers.push("The writable application SQLite restore does not fit alongside the existing Connected Mini disk requirements.");
    }
  }
  if (rcc.resources.currentOmniAvailableBytes < requiredCurrentRamBytes) blockers.push("The currently available CPU RAM cannot keep the saved Connected Mini selection resident. The saved geometry remains locked.");
  if (minimumContextTokens > contextTokens) blockers.push(resume && resume.minimumContextTokens > contextTokens
    ? "The retained Connected Mini turn exceeds the selected joined context window; nothing was discarded."
    : "The original Mini sources retain more context than this selected joined window supports; nothing was discarded.");
  if (policy.storagePoolMode === "manual" && Number(policy.storagePoolBytes) > rcc.resources.maximumStoragePoolBytes) {
    blockers.push("The specified Connected Mini storage allocation exceeds measured free capacity.");
  }
  const drivesFit = (snapshot: AuthorizedSpillStorageSnapshot) => {
    if (!coldBytes) return true;
    const capacity = authorizedSpillCapacity(snapshot, { selectedPoolBytes: storagePool, primaryRequiredBytes });
    return !diskReport(snapshot).paused && plus(primaryRequiredBytes, coldBytes) <= storagePool &&
      capacity.currentlyAvailableBytes >= coldBytes && capacity.largestSingleAllocationBytes >= Math.max(mapped?.largestColdPageBytes ?? 0,
        trainingSpill?.maximumOwnerBytes ?? 0);
  };
  if (storage && !drivesFit(storage)) blockers.push("The selected drives cannot hold the exact regional KV caps alongside the primary checkpoint.");
  const kvPlacement = policy.configuredStorage && mapped?.scratchBytes ? {
    storageSettings: policy.configuredStorage, regions: mapped.regions
  } satisfies MiniConnectedKvPlacement : undefined;
  const eligible = blockers.length === 0;
  const selectableItems = rcc.sliderMaximumItems >= workingMemoryItems ? workingMemoryItems : 0;
  // The stock envelope is only arithmetic. Do not republish its candidate
  // resizes or a weaker positive status for this fixed saved graph.
  const lockedRcc = { ...rcc, allowed: eligible, blockers, diskSpace,
    warnings: regionalProjection || cudaProjectionCohort ? [...rcc.warnings,
      "Regional preferences constrain eligible Chat projection tiles only; factors, context ownership and learning stay on CPU.",
      ...(kvPlacement ? ["Drive-backed attention stays on CPU; eligible fresh Chat can still use regional projection acceleration."] : [])] : rcc.warnings,
    sliderMaximumItems: selectableItems, sliderMaximumItemsText: String(selectableItems),
    suitableRange: { minimumItems: workingMemoryItems, autoItems: workingMemoryItems, maximumItems: workingMemoryItems, extendedItems: workingMemoryItems },
    context: { ...rcc.context, autoTokens: contextTokens, extendedTokens: contextTokens,
      suitableMinimumTokens: contextTokens, suitableMaximumTokens: contextTokens,
      evidence: { ...rcc.context.evidence, contextOffloadBudgetBytes: mapped?.scratchBytes ?? 0 } } } satisfies WorkingMemoryResourcePlan;
  await files.current();
  const result = freezeData({ format: "omni-saved-mini-connected-rcc", version: 1, brainId, storageDirectory: root, filesystemDeviceId,
    architectureSha256: descriptor.sha256, eligibilityScope: "cpu-rcc-only", installationSourceFencesVerified: false,
    selectedRootSha256: selected.sha256, executionDevice: "cpu", readOnly: true, workerAdmissionIssued: false, neuralEngineVerified: false,
    eligible, blockers, contextTokens, minimumContextTokens, workingMemoryItems,
    retainedRegionBytes, ...(applicationState ? { applicationState } : {}), applicationStateRestoreBytes, ...(resume ? { resume } : {}),
    selectedRoleBytes, packedLearnedStateBytes, trainingMasterBytes, nonpackedControlBytes,
    pagerFloor: { cpuHotBytes: hotFloor, residentBytes: residentFloor, tileBytes: tileFloor, pageTokens, regionCpuHotBytes,
      ...(regionResidentBytes ? { regionResidentBytes } : {}) },
    minimumSplitPagerReservationBytes, requiredCurrentRamBytes,
    ...(policy.ramPreference ? { ramPreference: policy.ramPreference } : {}),
    ...(kvPlacement ? { kvPlacement } : {}),
    ...(trainingSpill ? { trainingSpill, ...(policy.configuredStorage ? { trainingStorage: policy.configuredStorage } : {}) } : {}),
    ...(regionalProjection ? { regionalProjection } : {}),
    ...(cudaProjectionCohort ? { cudaProjectionCohort } : {}),
    linkBank: links, regions, geometry, rcc: lockedRcc } satisfies SavedMiniConnectedRuntimePlan);
  const physicalGroups = (snapshot: AuthorizedSpillStorageSnapshot) => JSON.stringify(snapshot.groups.map(group =>
    [group.physicalGroup, group.primaryVolume, group.allocationUnitBytes]).sort((a, b) => String(a[0]).localeCompare(String(b[0]))));
  issued.set(result, { files, ...((kvPlacement || trainingSpill) && selectedStorage ? { requireStorage: async () => {
    const current = await selectedStorage.requireCurrent();
    if (physicalGroups(current) !== physicalGroups(selectedStorage.snapshot) || !drivesFit(current))
      throw new Error("Connected Mini retained KV volume or available capacity changed after review.");
  } } : {}) });
  return result;
}

/** Recheck the identical, still-owned files after review; not a Worker lease. */
export async function assertSavedMiniConnectedRuntimePlanCurrent(plan: unknown): Promise<void> {
  const witness = typeof plan === "object" && plan !== null ? issued.get(plan as SavedMiniConnectedRuntimePlan) : undefined;
  if (!witness) throw new Error("Connected Mini needs the original Main review, not a copied plan.");
  await witness.requireStorage?.();
  await witness.files.current();
}
