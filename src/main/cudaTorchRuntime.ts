import { existsSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { runSdkCommand, type SdkCommandRunner } from "./acceleratorSdkProvisioner";

/** Detection is only a download hint. The frozen helper checks the actual
 * NVIDIA driver and CUDA Torch imports before any worker receives a path. */
export function cudaRuntimeCandidate(platform: NodeJS.Platform, arch: string, env: NodeJS.ProcessEnv,
  exists: (path: string) => boolean = existsSync): boolean {
  if (!["x64", "arm64"].includes(arch) || env.OMNI_PACKAGED_ENGINE_REQUIRED === "1" ||
      env.OMNI_PYTHON || env.OMNI_AGI_PYTHON || env.OMNI_ACCELERATOR_SDK_BACKEND ||
      env.OMNI_TORCH_ACCELERATOR_BACKEND || env.CUDA_VISIBLE_DEVICES?.trim() === "-1" ||
      env.CUDA_VISIBLE_DEVICES?.trim() === "") return false;
  if (platform === "win32") return Boolean(env.SystemRoot && exists(join(env.SystemRoot, "System32", "nvcuda.dll")));
  return platform === "linux" && (exists("/dev/nvidiactl") || exists("/dev/dxg"));
}

export class CudaTorchRuntime {
  private active?: AbortController;
  private checkingCache?: Promise<void>;
  private ready = false;
  private message?: string;
  private launchedWithoutRuntime = false;
  constructor(private readonly executable: string, private readonly root: string,
    private readonly run: SdkCommandRunner = runSdkCommand) {}

  status(): string | undefined { return this.message; }
  async forLaunch(): Promise<string | undefined> {
    // A first-time multi-GB download must never block the app or a CPU job.
    if (this.checkingCache) await this.checkingCache;
    if (!this.ready && this.active) this.launchedWithoutRuntime = true;
    return this.ready ? this.root : undefined;
  }

  setEnabled(enabled: boolean): void {
    if (!enabled) {
      this.active?.abort();
      this.active = undefined;
      this.checkingCache = undefined;
      this.ready = false;
      this.message = undefined;
      return;
    }
    if (this.active || this.ready) return;
    this.launchedWithoutRuntime = false;
    const owner = this.active = new AbortController();
    this.message = "Checking NVIDIA CUDA support…";
    let buffer = "", state = "";
    const onOutput = (chunk: string) => {
      if (this.active !== owner) return;
      const rows = (buffer + chunk).split("\n");
      buffer = rows.pop()!;
      for (const row of rows) {
        try {
          const progress = JSON.parse(row);
          state = progress.state;
          if (state === "downloading" && Number.isInteger(progress.percent)) {
            this.checkingCache = undefined;
            this.message = `Downloading CUDA PyTorch · ${progress.percent}% · CPU available`;
          }
          if (state === "checking") this.message = "Checking CUDA PyTorch…";
        } catch { /* Diagnostic output cannot select a runtime. */ }
      }
    };
    let cached = false;
    try { cached = readdirSync(this.root).some(name => name.startsWith(process.platform + "-" + process.arch + "-") &&
      existsSync(join(this.root, name, "ready"))); } catch { /* First launch. */ }
    const preparing = this.run(this.executable, ["--prepare-cuda-torch", this.root],
      { environment: { ...process.env, PYTHONNOUSERSITE: "1" }, signal: owner.signal, timeoutMs: 60 * 60_000, onOutput })
      .then(output => {
        if (this.active !== owner) return;
        const receipt = JSON.parse(output.trim().split("\n").at(-1)!);
        if (receipt.state === "unavailable") { this.message = undefined; return; }
        if (receipt.state !== "ready" || receipt.percent !== 100) throw new Error("CUDA setup failed.");
        this.ready = true;
        this.message = this.launchedWithoutRuntime
          ? "CUDA PyTorch ready. Restart the app to refresh devices and existing workers."
          : "CUDA PyTorch ready for eligible training and chat.";
      }).catch(() => {
        if (this.active === owner) this.message = state === "space"
          ? "Not enough disk space for CUDA PyTorch. Free space and restart to retry."
          : "CUDA PyTorch unavailable. Check the NVIDIA driver and network, then restart to retry. CPU remains available.";
      }).finally(() => {
        if (this.active === owner) this.checkingCache = undefined;
      });
    if (cached) this.checkingCache = preparing;
  }
}
