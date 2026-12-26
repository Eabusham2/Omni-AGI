import { describe, expect, it } from "vitest";
import { matchesMiniCudaCatalogHost, miniConnectedCudaCandidateReady, miniSoloCudaCandidateReady, planMiniCudaChatDevice, planTorchCudaOperations } from "../src/main/miniConnectedCudaChat";
import { planDeviceResources } from "../src/main/deviceResourcePlan";
import { deviceTensorTransportSupported, retainedDeviceStorageSupported, type DeviceResourceTopology } from "../src/shared/deviceResources";

describe("Mini CUDA startup capabilities", () => {
  const v9 = { artifactPresent: true, format: "omni-mini-connected-cuda-chat-candidate", version: 1 };
  const v8 = { artifactPresent: true, format: "omni-mini-solo-cuda-chat-candidate", version: 1 };
  const base = { ready: true, worker: "python" };

  it("prices dedicated Torch CUDA operations for default and selected RCC without treating a chat sidecar as Torch", () => {
    const id = "cuda:GPU-00000000-0000-0000-0000-00000000000a", total = 4 * 1024 ** 3;
    const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1,
      measuredAt: new Date().toISOString(), platform: "Linux", architecture: "x86_64", devices: [{
        id, label: "NVIDIA CUDA 0", memoryGroupId: id, backend: "cuda", kind: "gpu", executionDevice: "cuda:0",
        unifiedMemory: false, tensorStorageSupported: true, allocatorLimitSupported: true, nativeComputeSupported: false,
        totalBytes: total, availableBytes: total / 2, allocatedBytes: 0, reservedBytes: 0,
      }], measurementRequested: false, neuralModelConstructed: false, links: [], warnings: [] };
    const settings = { version: 1 as const, allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: [],
      allocations: [{ deviceId: id, enabled: false, mode: "manual" as const, percent: 20, autoIncrease: false }] };
    expect(planTorchCudaOperations(topology, total, false)[0]?.ceilingBytes).toBe(total / 2);
    expect(planTorchCudaOperations(topology, total, true, settings)).toEqual([]);
    settings.allocations[0]!.enabled = true;
    expect(planTorchCudaOperations(topology, total, true, settings)[0]?.ceilingBytes).toBe(Math.floor((total - Math.floor(total / 10)) / 5));
    topology.devices[0]!.tensorStorageSupported = false;
    expect(planTorchCudaOperations(topology, total, true)).toEqual([]);
    expect(planTorchCudaOperations(topology, total, false)).toEqual([]);
  });

  it("requires the correct separate declaration for the existing loaded brain tier", () => {
    expect(miniConnectedCudaCandidateReady({ ...base, miniConnectedCudaChat: v9 })).toBe(true);
    expect(miniSoloCudaCandidateReady({ ...base, miniConnectedCudaChat: v9 })).toBe(false);
    expect(miniSoloCudaCandidateReady({ ...base, miniSoloCudaChat: v8 })).toBe(true);
    expect(miniConnectedCudaCandidateReady({ ...base, miniSoloCudaChat: v8 })).toBe(false);
    expect(miniSoloCudaCandidateReady({ ...base, miniSoloCudaChat: v9 })).toBe(false);
    expect(miniSoloCudaCandidateReady({ ...base, miniSoloCudaChat: { ...v8, exact: true } })).toBe(false);
  });

  it("selects the Mini-only NVIDIA device with a CPU worker, but respects explicit disable and does not promise Torch transport", () => {
    const id = "cuda:GPU-00000000-0000-0000-0000-00000000000a", total = 4 * 1024 * 1024 * 1024;
    const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1,
      measuredAt: new Date().toISOString(), platform: "Windows", architecture: "AMD64", devices: [{
        id, label: "NVIDIA CUDA 0 · Mini projection", memoryGroupId: id, backend: "cuda", kind: "gpu", executionDevice: "cuda:0",
        miniCudaDirect: true, unifiedMemory: false, tensorStorageSupported: false, allocatorLimitSupported: false,
        nativeComputeSupported: false, totalBytes: total, availableBytes: total, allocatedBytes: null, reservedBytes: null,
      }], measurementRequested: false, neuralModelConstructed: false, links: [], warnings: [] };
    expect(deviceTensorTransportSupported(topology.devices[0]!)).toBe(false);
    expect(retainedDeviceStorageSupported(topology.devices[0]!)).toBe(false);
    expect(planMiniCudaChatDevice(topology, undefined, total)?.executionDevice).toBe("cuda:0");
    expect(planMiniCudaChatDevice(topology, { version: 1, allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: [],
      allocations: [{ deviceId: id, enabled: false, mode: "manual", percent: 50, autoIncrease: false }] }, total)).toBeUndefined();
    expect(planMiniCudaChatDevice({ ...topology, devices: [{ ...topology.devices[0]!, availableBytes: 64 * 1024 * 1024 }] }, undefined, total)).toBeUndefined();
  });

  it("adopts a verified Linux unified CUDA device as the existing host pool only", () => {
    const GiB = 1024 * 1024 * 1024, id = "cuda:GPU-00000000-0000-0000-0000-00000000000a";
    const topology: DeviceResourceTopology = { format: "omni-device-resource-topology", version: 1,
      measuredAt: new Date().toISOString(), platform: "Linux", architecture: "aarch64", measurementRequested: false,
      neuralModelConstructed: false, links: [], warnings: [], devices: [{
        id: "ram:system", label: "RAM", memoryGroupId: "ram:system", backend: "cpu", kind: "ram", executionDevice: "cpu",
        unifiedMemory: false, nativeComputeSupported: true, totalBytes: 8 * GiB, availableBytes: 2 * GiB,
        allocatedBytes: null, reservedBytes: null,
      }, {
        id, label: "NVIDIA CUDA 0 · Mini projection", memoryGroupId: "ram:system", backend: "cuda", kind: "gpu", executionDevice: "cuda:0",
        miniCudaDirect: true, unifiedMemory: true, tensorStorageSupported: false, allocatorLimitSupported: false,
        nativeComputeSupported: false, totalBytes: 8 * GiB, availableBytes: 2 * GiB, allocatedBytes: null, reservedBytes: null,
      }] };
    const settings = { version: 1 as const, allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: [],
      allocations: [{ deviceId: id, enabled: true, mode: "manual" as const, percent: 100, autoIncrease: false }] };
    expect(planMiniCudaChatDevice(topology, settings, 3 * GiB)).toEqual({ deviceId: id, executionDevice: "cuda:0",
      memoryGroupId: "ram:system", sharedWithRam: true, ceilingBytes: 2 * GiB });
    expect(planMiniCudaChatDevice(topology, settings, GiB)?.ceilingBytes).toBe(GiB);
    expect(planDeviceResources(topology, settings, { modelBytes: 0, fixedRuntimeBytes: 0, contextBytesPerToken: 1,
      requestedContextTokens: 0, systemRamBudgetBytes: 3 * GiB, diskReserveBytes: 0 }).physicalMemoryCapacityBytes).toBe(8 * GiB);
    expect(deviceTensorTransportSupported(topology.devices[1]!)).toBe(false);
    expect(retainedDeviceStorageSupported(topology.devices[1]!)).toBe(false);
    const [host, gpu] = topology.devices;
    expect(() => planMiniCudaChatDevice({ ...topology, devices: [host!, { ...gpu!, availableBytes: 4 * GiB }] }, settings, 3 * GiB))
      .toThrow(/shared host RAM/);
    expect(() => planMiniCudaChatDevice({ ...topology, platform: "Windows", devices: [host!, gpu!] }, settings, 3 * GiB))
      .toThrow(/Mini-only NVIDIA/);
    const spark = { ...topology, platform: "Windows", architecture: "AMD64", devices: [host!,
      { ...gpu!, miniCudaWindowsUma: true as const, recommendedLimitBytes: 1.5 * GiB }] };
    expect(matchesMiniCudaCatalogHost(spark, "win32", "arm64")).toBe(true);
    expect(matchesMiniCudaCatalogHost({ ...spark, devices: [host!, gpu!] }, "win32", "arm64")).toBe(false);
    expect(matchesMiniCudaCatalogHost(topology, "linux", "arm64")).toBe(true);
    expect(() => planMiniCudaChatDevice(spark, settings, 3 * GiB)).toThrow(/WDDM budget/);
    const bounded = { ...spark, devices: [host!, { ...spark.devices[1]!, availableBytes: 1.5 * GiB }] };
    expect(planMiniCudaChatDevice(bounded, settings, 3 * GiB)?.ceilingBytes).toBe(1.5 * GiB);
    expect(planDeviceResources(bounded, settings, { modelBytes: 0, fixedRuntimeBytes: 0, contextBytesPerToken: 1,
      requestedContextTokens: 0, systemRamBudgetBytes: 3 * GiB, diskReserveBytes: 0 }).physicalMemoryCapacityBytes).toBe(8 * GiB);
  });
});
