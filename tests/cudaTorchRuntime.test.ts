import { describe, expect, it, vi } from "vitest";
import { CudaTorchRuntime, cudaRuntimeCandidate } from "../src/main/cudaTorchRuntime";
import type { SdkCommandRunner } from "../src/main/acceleratorSdkProvisioner";

describe("packaged CUDA Torch runtime", () => {
  it("leaves other platforms, missing drivers, custom environments and packaging probes alone", () => {
    const seen = () => true;
    expect(cudaRuntimeCandidate("win32", "x64", { SystemRoot: "Windows" }, seen)).toBe(true);
    expect(cudaRuntimeCandidate("linux", "arm64", {}, seen)).toBe(true);
    expect(cudaRuntimeCandidate("darwin", "arm64", {}, seen)).toBe(false);
    expect(cudaRuntimeCandidate("linux", "x64", {}, () => false)).toBe(false);
    for (const env of [{ CUDA_VISIBLE_DEVICES: "" }, { OMNI_PACKAGED_ENGINE_REQUIRED: "1" }, { OMNI_PYTHON: "custom" }]) {
      expect(cudaRuntimeCandidate("linux", "x64", env, seen)).toBe(false);
    }
  });
  it("does not wait for a download, swap a live worker, or accept a stale result after Off", async () => {
    let finish!: (result: string) => void;
    const run = vi.fn<SdkCommandRunner>((_exe, _args, options) => {
      options.onOutput?.('{"state":"downloading","percent":45}\n');
      return new Promise(resolve => { finish = resolve; });
    });
    const setup = new CudaTorchRuntime("worker", "/fixture/not-installed", run);
    setup.setEnabled(true); setup.setEnabled(true);
    expect(run).toHaveBeenCalledOnce();
    expect(setup.status()).toContain("45%");
    expect(await setup.forLaunch()).toBeUndefined();
    setup.setEnabled(false);
    expect(run.mock.calls[0]![2].signal?.aborted).toBe(true);
    finish('{"state":"ready","percent":100}');
    await Promise.resolve();
    expect(await setup.forLaunch()).toBeUndefined();
  });
  it("only offers the fixed cache root following the frozen worker's positive receipt", async () => {
    const run = vi.fn<SdkCommandRunner>().mockResolvedValueOnce('{"state":"unavailable"}')
      .mockResolvedValueOnce('{"state":"ready","percent":100}');
    const setup = new CudaTorchRuntime("worker", "/fixture/not-installed", run);
    setup.setEnabled(true);
    await Promise.resolve();
    expect(await setup.forLaunch()).toBeUndefined();
    setup.setEnabled(false); setup.setEnabled(true);
    await Promise.resolve();
    expect(await setup.forLaunch()).toBe("/fixture/not-installed");
    expect(run.mock.calls[1]![1]).toEqual(["--prepare-cuda-torch", "/fixture/not-installed"]);
  });
});
