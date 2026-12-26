import { deviceTensorTransportSupported, type DeviceResourceSettings, type DeviceResourceTopology } from "../shared/deviceResources";
import { planDeviceResources, validateDeviceResourceSettings, validateDeviceResourceTopology } from "./deviceResourcePlan";
import type { RuntimeDeviceDeclaration } from "./sharedResourceRegistry";
import { isMiniRegionalProjectionDeviceId } from "../shared/miniRegionalProjection";

const PHYSICAL_CUDA = /^cuda:GPU-[a-fA-F0-9]{8}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{12}$/;
const CUDA_EXECUTION = /^cuda:(?:0|[1-9][0-9]*)$/;
const MODULE_INITIALIZATION_BYTES = 64 * 1024 * 1024;
const DIRECT_WINDOW_BYTES = 392 * 1024 * 1024;
const record = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === "object" && !Array.isArray(value);

export function isMiniCudaPhysicalDevice(device: unknown): device is string {
  return typeof device === "string" && PHYSICAL_CUDA.test(device);
}

/** Only the CUDA Torch runtime exposes a byte transport. A direct Mini Chat
 * sidecar alone cannot authorize training, or supply tensor storage to other tiers. */
export function planTorchCudaOperations(topology: DeviceResourceTopology, ramBudget: number,
  mini: boolean, settings?: DeviceResourceSettings): readonly RuntimeDeviceDeclaration[] {
  if (topology.measurementRequested || !Number.isSafeInteger(ramBudget) || ramBudget < 1) return [];
  const devices = topology.devices.filter(device => !device.miniCudaDirect && !device.miniRocmProjection &&
    device.backend === "cuda" && device.kind === "gpu" && device.unifiedMemory === false &&
    isMiniCudaPhysicalDevice(device.id) && device.memoryGroupId === device.id &&
    isMiniCudaExecutionDevice(device.executionDevice) && device.allocatorLimitSupported === true &&
    deviceTensorTransportSupported(device) && !/\b(?:ROCm|AMD|HIP)\b/i.test(device.label));
  if (!devices.length) return [];
  if (mini) {
    const selected = planMiniCudaChatDevice(topology, settings, ramBudget);
    return selected && devices.some(device => device.id === selected.deviceId) ? [selected] : [];
  }
  // The ordinary RCC planner owns explicit non-Mini selections. For apps
  // with no saved device preferences apply exactly its default percentages.
  if (settings !== undefined) return [];
  const budgets = planDeviceResources(topology, {
    version: 1, allocations: [], allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: []
  }, { modelBytes: 0, fixedRuntimeBytes: 0, contextBytesPerToken: 1,
    requestedContextTokens: 0, systemRamBudgetBytes: ramBudget, diskReserveBytes: 0 }).budgets;
  return devices.flatMap(device => {
    const budget = budgets.find(row => row.deviceId === device.id && row.enabled);
    const ceilingBytes = Math.min(budget?.ceilingBytes ?? 0, device.availableBytes!);
    return ceilingBytes > MODULE_INITIALIZATION_BYTES ? [{
      deviceId: device.id, executionDevice: device.executionDevice!, memoryGroupId: device.memoryGroupId,
      sharedWithRam: false, ceilingBytes
    }] : [];
  });
}

export function isMiniTransientProjectionDevice(device: unknown): device is string {
  return isMiniRegionalProjectionDeviceId(device);
}

/** Mini still loads and prices its learned state entirely on CPU. One
 * recognized preference may be retained by Main for a later transient
 * Chat grant; an ordinal or an arbitrary enabled device is not placement. */
export function hasInvalidMiniProjectionPreferences(settings: DeviceResourceSettings | undefined): boolean {
  const enabled = settings?.allocations.filter(row => row.enabled && row.deviceId !== "ram:system" && !row.deviceId.startsWith("storage:")) ?? [];
  return enabled.length > 1 || enabled.some(row => row.autoIncrease || !isMiniTransientProjectionDevice(row.deviceId));
}

/** A presence/liveness hint from only the exact startup health pipe, not
 * device identity, arithmetic qualification or authority from the renderer. */
export function miniConnectedCudaCandidateReady(health: unknown): boolean {
  return miniCudaCandidateReady(health, "miniConnectedCudaChat", "omni-mini-connected-cuda-chat-candidate");
}

export function miniSoloCudaCandidateReady(health: unknown): boolean {
  return miniCudaCandidateReady(health, "miniSoloCudaChat", "omni-mini-solo-cuda-chat-candidate");
}

function miniCudaCandidateReady(health: unknown, field: string, format: string): boolean {
  if (!record(health) || health.ready !== true || health.worker !== "python") return false;
  const candidate = health[field];
  return record(candidate) && Object.keys(candidate).sort().join(",") === "artifactPresent,format,version" &&
    candidate.format === format && candidate.version === 1 && candidate.artifactPresent === true;
}

export function isMiniCudaExecutionDevice(device: unknown): device is string {
  return typeof device === "string" && CUDA_EXECUTION.test(device) && Number.isSafeInteger(Number(device.slice(5)));
}

export function matchesMiniCudaCatalogHost(topology: DeviceResourceTopology, platform: NodeJS.Platform, arch: string): boolean {
  if ((platform !== "win32" && platform !== "linux") || topology.neuralModelConstructed !== false ||
      topology.platform.toLowerCase() !== (platform === "win32" ? "windows" : "linux")) return false;
  const machine = topology.architecture.toLowerCase();
  const x64 = ["x64", "x86_64", "amd64"].includes(machine);
  if (arch === "x64") return x64;
  if (arch !== "arm64") return false;
  if (["arm64", "aarch64"].includes(machine)) return true;
  return platform === "win32" && x64 && topology.devices.some(row => row.miniCudaWindowsUma === true);
}

/** Select one NVIDIA UUID. A supported direct integrated GPU borrows the
 * existing RAM pool; other candidates require a dedicated physical group. */
export function planMiniCudaChatDevice(observation: DeviceResourceTopology, value: DeviceResourceSettings | undefined,
  ramBudget: number): Readonly<RuntimeDeviceDeclaration> | undefined {
  if (!Number.isSafeInteger(ramBudget) || ramBudget < 1) return undefined;
  const settings = value === undefined ? {
    version: 1 as const, allocations: [], allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: []
  } : validateDeviceResourceSettings(value);
  if (settings.allowStorageSpill || settings.autoIncreaseStorage || settings.storageDirectories.length ||
      settings.regionalExecution?.enabled || settings.regionalExecution?.routes.length ||
      settings.allocations.some(row => row.enabled && (row.autoIncrease || row.deviceId !== "ram:system" && !isMiniCudaPhysicalDevice(row.deviceId))))
    return undefined;
  const topology = validateDeviceResourceTopology(observation);
  if (topology.measurementRequested || !["linux", "windows"].includes(topology.platform.toLowerCase())) return undefined;
  const explicitlySelected = settings.allocations.filter(row => row.enabled && isMiniCudaPhysicalDevice(row.deviceId));
  if (explicitlySelected.length > 1) return undefined;
  const directDefaults = topology.devices.filter(row => row.miniCudaDirect && !settings.allocations.some(choice => choice.deviceId === row.id))
    .map(row => ({ deviceId: row.id, enabled: true, mode: "auto" as const, percent: 90, autoIncrease: false }));
  const budgets = planDeviceResources(topology, { ...settings, allocations: [...settings.allocations, ...directDefaults] }, { modelBytes: 0, fixedRuntimeBytes: 0, contextBytesPerToken: 1,
    requestedContextTokens: 0, systemRamBudgetBytes: ramBudget, diskReserveBytes: 0 }).budgets;
  const qualified: RuntimeDeviceDeclaration[] = [];
  for (const device of topology.devices) {
    const shared = device.unifiedMemory === true && device.miniCudaDirect === true;
    const group = shared ? "ram:system" : device.id;
    if ((explicitlySelected.length && explicitlySelected[0]!.deviceId !== device.id) || device.kind !== "gpu" ||
        device.backend !== "cuda" || device.unifiedMemory !== shared || !isMiniCudaPhysicalDevice(device.id) ||
        device.memoryGroupId !== group || !isMiniCudaExecutionDevice(device.executionDevice) ||
        shared && settings.allocations.some(row => row.deviceId === "ram:system" && !row.enabled) ||
        (!device.miniCudaDirect && (!deviceTensorTransportSupported(device) || device.allocatorLimitSupported !== true)) ||
        device.miniRocmProjection === true || /\b(?:ROCm|AMD|HIP)\b/i.test(device.label) ||
        !shared && topology.devices.filter(row => row.memoryGroupId.toLowerCase() === device.memoryGroupId.toLowerCase()).length !== 1 ||
        topology.devices.filter(row => row.executionDevice === device.executionDevice).length !== 1 ||
        device.totalBytes == null || device.availableBytes == null || device.availableBytes > device.totalBytes ||
        (!device.miniCudaDirect && (device.allocatedBytes == null || device.reservedBytes == null ||
          device.allocatedBytes > device.reservedBytes || device.reservedBytes > device.totalBytes))) continue;
    const declared = budgets.find(row => row.deviceId === device.id && row.enabled);
    if (!declared) continue;
    const ceilingBytes = Math.min(declared.ceilingBytes, device.availableBytes);
    if (ceilingBytes <= (device.miniCudaDirect ? DIRECT_WINDOW_BYTES : MODULE_INITIALIZATION_BYTES)) continue;
    qualified.push({ deviceId: device.id, executionDevice: device.executionDevice, memoryGroupId: group,
      sharedWithRam: shared, ceilingBytes });
  }
  qualified.sort((a, b) => Number(a.sharedWithRam) - Number(b.sharedWithRam) ||
    b.ceilingBytes - a.ceilingBytes || a.deviceId.localeCompare(b.deviceId, "en"));
  return qualified[0] === undefined ? undefined : Object.freeze(qualified[0]);
}
