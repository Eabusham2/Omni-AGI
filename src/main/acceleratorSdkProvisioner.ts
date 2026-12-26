import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { lstat, mkdir, mkdtemp, open, readFile, readdir, realpath, rename, rm } from "node:fs/promises";
import { homedir } from "node:os";
import { delimiter, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import pinnedManifest from "../../engine/accelerator-sdk-manifest.json";
import { requireDiskWrite, type DiskSpaceReader } from "./diskSpace";

export type AcceleratorSdkBackend = "npu" | "tpu";
export interface PreparedAcceleratorSdk {
  backend: AcceleratorSdkBackend;
  role: "engine-worker";
  pythonCommand: string;
  environment: NodeJS.ProcessEnv;
  /** Dependency import success is not a packed arithmetic/hardware qualification. */
  dependencyImportsChecked: true;
  source: "existing" | "cache" | "bundled" | "installed";
}
export interface AcceleratorSdkProgress {
  backend: AcceleratorSdkBackend;
  state: "checking" | "downloading" | "installing" | "ready" | "unavailable";
  message: string;
}
interface SdkRecipe {
  id: string;
  role: "engine-worker";
  targets: string[];
  pythonMinor: string;
  publicEnvironmentRedistributable: boolean;
  vendorAccessUrl: string;
  vendorLicenseUrl: string;
}
interface PythonArtifact {
  fileName: string;
  url: string;
  sha256: string;
  sizeBytes: number;
  maximumExpandedBytes: number;
}
export interface SdkCommandOptions {
  signal?: AbortSignal;
  environment: NodeJS.ProcessEnv;
  timeoutMs: number;
  onOutput?: (chunk: string) => void;
}
export type SdkCommandRunner = (command: string, args: string[], options: SdkCommandOptions) => Promise<string>;
export interface AcceleratorSdkProvisionerOptions {
  engineRoot: string;
  cacheRoot?: string;
  resourcesPath?: string;
  pythonCommands?: string[];
  environment?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  architecture?: string;
  fetch?: typeof globalThis.fetch;
  readDisk?: DiskSpaceReader;
  run?: SdkCommandRunner;
  onProgress?: (progress: AcceleratorSdkProgress) => void;
}

const RECIPES = pinnedManifest.recipes as Record<AcceleratorSdkBackend, SdkRecipe>;
const PYTHONS = pinnedManifest.pythonArtifacts as Record<string, PythonArtifact>;
const REDIRECT_HOSTS = new Set(["github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"]);
interface ActiveSdkInstall {
  promise: Promise<PreparedAcceleratorSdk>;
  controller: AbortController;
  users: number;
  settled: boolean;
}
const activeInstalls = new Map<string, ActiveSdkInstall>();

function abortIfNeeded(signal?: AbortSignal): void {
  if (signal?.aborted) throw signal.reason instanceof Error ? signal.reason : new Error("Accelerator SDK setup was cancelled.");
}

export function acceleratorSdkBackend(value: unknown): AcceleratorSdkBackend | undefined {
  return value === "npu" || value === "tpu" ? value : undefined;
}

/** A setup candidate only: detecting hardware never replaces a running worker. */
export function detectedAcceleratorSdkBackend(input: {
  platform?: NodeJS.Platform;
  environment?: NodeJS.ProcessEnv;
  exists?: (path: string) => boolean;
  pciDevices?: ReadonlyArray<{ vendor: string; device: string; class?: string }>;
} = {}): AcceleratorSdkBackend | undefined {
  return detectedAcceleratorSdkBackends(input)[0];
}

interface SdkDetectionInput {
  platform?: NodeJS.Platform;
  environment?: NodeJS.ProcessEnv;
  exists?: (path: string) => boolean;
  pciDevices?: ReadonlyArray<{ vendor: string; device: string; class?: string }>;
}

function observedPciDevices(): Array<{ vendor: string; device: string; class: string }> {
  try {
    return readdirSync("/sys/bus/pci/devices").slice(0, 4096).flatMap(name => {
      try {
        const root = join("/sys/bus/pci/devices", name);
        return [{ vendor: readFileSync(join(root, "vendor"), "utf8").trim(),
          device: readFileSync(join(root, "device"), "utf8").trim(), class: readFileSync(join(root, "class"), "utf8").trim() }];
      } catch { return []; }
    });
  } catch { return []; }
}

export function detectedAcceleratorSdkBackends(input: SdkDetectionInput = {}): AcceleratorSdkBackend[] {
  const explicit = acceleratorSdkBackend((input.environment ?? process.env).OMNI_ACCELERATOR_SDK_BACKEND);
  if (explicit) return [explicit];
  if ((input.platform ?? process.platform) !== "linux") return [];
  const exists = input.exists ?? existsSync;
  const backends: AcceleratorSdkBackend[] = [];
  if (exists("/dev/davinci0")) backends.push("npu");
  // The exact Google PCI IDs come from TorchTPU0.2 hardware.py. A generic
  // /dev/accel0 or Coral /dev/apex_0 is not data-centre TorchTPU evidence.
  const tpuIds = new Set(["0x005e", "0x0062", "0x0063", "0x006f", "0x0076"]);
  if ((input.pciDevices ?? observedPciDevices()).some(device => device.vendor === "0x1ae0" && tpuIds.has(device.device))) backends.push("tpu");
  return backends;
}

/** Conservative first launch only; mixed/explicit runtimes keep their choice. */
export function automaticAcceleratorSdkBackend(input: SdkDetectionInput & { explicitPythonCommand?: string } = {}): AcceleratorSdkBackend | undefined {
  const environment = input.environment ?? process.env;
  if ((input.platform ?? process.platform) !== "linux" || input.explicitPythonCommand?.trim() ||
    ["OMNI_PYTHON", "OMNI_AGI_PYTHON", "OMNI_DEVICE", "OMNI_ENGINE_DEVICE", "OMNI_COMPUTE_DEVICE", "OMNI_ENGINE_RUNTIME", "OMNI_ACCELERATOR_SDK_BACKEND", "OMNI_TORCH_ACCELERATOR_BACKEND"].some(key => environment[key]?.trim()) ||
    environment.TORCH_DEVICE_BACKEND_AUTOLOAD === "0" || environment.OMNI_PACKAGED_ENGINE_REQUIRED === "1") return undefined;
  const exists = input.exists ?? existsSync;
  if (["/dev/nvidiactl", "/dev/nvidia0", "/dev/kfd", "/dev/dxg"].some(exists)) return undefined;
  const pciDevices = input.pciDevices ?? observedPciDevices();
  if (pciDevices.some(device => ["0x8086", "0x1002", "0x10de"].includes(device.vendor) && device.class?.startsWith("0x03"))) return undefined;
  const detected = detectedAcceleratorSdkBackends({ ...input, pciDevices });
  return detected.length === 1 ? detected[0] : undefined;
}

/** Keep inherited user settings, but never permit implicit NPU CPU math fallback. */
export function acceleratorWorkerEnvironment(environment: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  return { ...environment, TORCH_NPU_FALLBACK_CPU_DISABLE: environment.TORCH_NPU_FALLBACK_CPU_DISABLE ?? "1" };
}

function setupEnvironment(environment: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const clean = acceleratorWorkerEnvironment(environment);
  for (const key of Object.keys(clean)) {
    if (key.startsWith("PIP_") || ["PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX"].includes(key)) delete clean[key];
  }
  return { ...clean, PYTHONNOUSERSITE: "1", PIP_CONFIG_FILE: "/dev/null", PIP_DISABLE_PIP_VERSION_CHECK: "1", PIP_NO_INPUT: "1" };
}

/** Fixed commands only; bounded diagnostics, cancellation includes pip grandchildren. */
export const runSdkCommand: SdkCommandRunner = async (command, args, options) => {
  abortIfNeeded(options.signal);
  return new Promise<string>((resolveRun, reject) => {
    const child = spawn(command, args, {
      env: options.environment, shell: false, windowsHide: true,
      detached: process.platform !== "win32", stdio: ["ignore", "pipe", "pipe"]
    });
    let stdout = "", stderr = "", failure: Error | undefined;
    let forceKill: ReturnType<typeof setTimeout> | undefined;
    const stop = (error: Error): void => {
      failure ??= error;
      const kill = (signal: NodeJS.Signals): void => {
        try {
          if (process.platform !== "win32" && child.pid) process.kill(-child.pid, signal);
          else child.kill(signal);
        } catch { /* Process may have already acknowledged termination. */ }
      };
      kill("SIGTERM");
      forceKill ??= setTimeout(() => kill("SIGKILL"), 2_000);
    };
    const onAbort = (): void => stop(new Error("Accelerator SDK setup was cancelled."));
    const timeout = setTimeout(() => stop(new Error("Accelerator SDK dependency setup timed out.")), options.timeoutMs);
    options.signal?.addEventListener("abort", onAbort, { once: true });
    if (options.signal?.aborted) onAbort();
    child.stdout.on("data", (chunk: Buffer) => {
      options.onOutput?.(chunk.toString("utf8"));
      stdout += chunk.toString("utf8");
      if (Buffer.byteLength(stdout) > 16 * 1024 * 1024) stop(new Error("Accelerator SDK command output exceeded its safe bound."));
    });
    child.stderr.on("data", (chunk: Buffer) => { stderr = (stderr + chunk.toString("utf8")).slice(-64 * 1024); });
    child.once("error", (error) => { failure ??= error; });
    child.once("close", (code) => {
      clearTimeout(timeout);
      if (forceKill) clearTimeout(forceKill);
      options.signal?.removeEventListener("abort", onAbort);
      if (failure) reject(failure);
      else if (code !== 0) reject(new Error(`Accelerator SDK command failed (${String(code)}): ${stderr.trim().slice(-8_000)}`));
      else resolveRun(stdout.trim());
    });
  });
};

export class AcceleratorSdkUnavailableError extends Error {
  constructor(readonly backend: AcceleratorSdkBackend, reason: string) {
    super(`${backend.toUpperCase()} dependency setup unavailable: ${reason}`);
    this.name = "AcceleratorSdkUnavailableError";
  }
}

export class AcceleratorSdkProvisioner {
  private readonly cacheRoot: string;
  private readonly environment: NodeJS.ProcessEnv;
  private readonly run: SdkCommandRunner;
  private readonly target: string;

  constructor(private readonly options: AcceleratorSdkProvisionerOptions) {
    this.cacheRoot = resolve(options.cacheRoot ?? join(homedir(), ".cache", "omni-agi", "accelerator-sdks"));
    this.environment = setupEnvironment(options.environment ?? process.env);
    this.run = options.run ?? runSdkCommand;
    this.target = `${options.platform ?? process.platform}-${options.architecture ?? process.arch}`;
  }

  prepare(backend: AcceleratorSdkBackend, signal?: AbortSignal): Promise<PreparedAcceleratorSdk> {
    try { abortIfNeeded(signal); } catch (error) { return Promise.reject(error); }
    const environmentIdentity = createHash("sha256").update(JSON.stringify([this.environment, this.options.pythonCommands])).digest("hex");
    const key = `${this.cacheRoot}\0${this.options.engineRoot}\0${this.target}\0${backend}\0${environmentIdentity}`;
    let entry = activeInstalls.get(key);
    if (!entry || entry.controller.signal.aborted) {
      const controller = new AbortController();
      entry = { controller, users: 0, settled: false, promise: this.prepareOwned(backend, controller.signal) };
      activeInstalls.set(key, entry);
      const owned = entry;
      void owned.promise.finally(() => {
        owned.settled = true;
        if (activeInstalls.get(key) === owned) activeInstalls.delete(key);
      }).catch(() => undefined);
    }
    const owned = entry;
    owned.users += 1;
    return new Promise<PreparedAcceleratorSdk>((resolveWaiter, reject) => {
      let finished = false;
      const finish = (): boolean => {
        if (finished) return false;
        finished = true;
        signal?.removeEventListener("abort", cancelled);
        owned.users -= 1;
        return true;
      };
      const cancelled = (): void => {
        if (!finish()) return;
        reject(signal?.reason instanceof Error ? signal.reason : new Error("Accelerator SDK setup was cancelled."));
        if (!owned.users && !owned.settled) owned.controller.abort(new Error("No accelerator SDK setup owners remain."));
      };
      signal?.addEventListener("abort", cancelled, { once: true });
      if (signal?.aborted) cancelled();
      void owned.promise.then(result => { if (finish()) resolveWaiter(result); }, error => { if (finish()) reject(error); });
    });
  }

  private progress(backend: AcceleratorSdkBackend, state: AcceleratorSdkProgress["state"], message: string): void {
    this.options.onProgress?.({ backend, state, message });
  }

  private async recipeDigest(): Promise<string> {
    return createHash("sha256").update(await readFile(join(this.options.engineRoot, "accelerator-sdk-manifest.json"))).digest("hex");
  }

  private checkTarget(backend: AcceleratorSdkBackend): void {
    if (!RECIPES[backend].targets.includes(this.target)) {
      throw new AcceleratorSdkUnavailableError(backend, `${this.target} is not a supported local SDK target (${RECIPES[backend].targets.join(", ")}). Your existing worker is unchanged.`);
    }
  }

  private async vendorEnvironment(backend: AcceleratorSdkBackend): Promise<{ environment: NodeJS.ProcessEnv; available: boolean }> {
    const environment: NodeJS.ProcessEnv = { ...this.environment, OMNI_ACCELERATOR_SDK_BACKEND: backend };
    environment.OMNI_TORCH_ACCELERATOR_BACKEND = backend;
    if (backend !== "npu") return { environment, available: true };
    const roots = [environment.ASCEND_HOME_PATH, environment.ASCEND_TOOLKIT_HOME,
      "/usr/local/Ascend/cann", "/usr/local/Ascend/ascend-toolkit/latest"].filter((path): path is string => Boolean(path));
    for (const root of roots) {
      const libraries = [join(root, "lib64"), join(root, "runtime", "lib64")];
      if (!libraries.some((directory) => existsSync(join(directory, "libascendcl.so")))) continue;
      const bins = [join(root, "bin"), join(root, "compiler", "bin"), join(root, "compiler", "ccec_compiler", "bin")].filter(existsSync);
      environment.ASCEND_HOME_PATH = root;
      environment.PATH = [...bins, environment.PATH ?? ""].filter(Boolean).join(delimiter);
      environment.LD_LIBRARY_PATH = [...libraries.filter(existsSync), environment.LD_LIBRARY_PATH ?? ""].filter(Boolean).join(delimiter);
      return { environment, available: true };
    }
    return { environment, available: false };
  }

  private result(backend: AcceleratorSdkBackend, pythonCommand: string, environment: NodeJS.ProcessEnv,
    source: PreparedAcceleratorSdk["source"]): PreparedAcceleratorSdk {
    return { backend, role: RECIPES[backend].role, pythonCommand, environment,
      dependencyImportsChecked: true, source };
  }

  private async probe(backend: AcceleratorSdkBackend, command: string, environment: NodeJS.ProcessEnv, signal?: AbortSignal): Promise<boolean> {
    try {
      const output = JSON.parse(await this.run(command, ["-I", join(this.options.engineRoot, "setup_accelerator_sdk.py"), "--probe", backend],
        { signal, environment, timeoutMs: 60_000 })) as Record<string, unknown>;
      return output.backend === backend && output.dependencyImportsChecked === true && output.role === RECIPES[backend].role;
    } catch { abortIfNeeded(signal); return false; }
  }

  private async cached(backend: AcceleratorSdkBackend, root: string, environment: NodeJS.ProcessEnv,
    source: "cache" | "bundled", signal?: AbortSignal): Promise<PreparedAcceleratorSdk | undefined> {
    let entries: string[];
    try { entries = await readdir(root); } catch { return undefined; }
    const digest = await this.recipeDigest();
    for (const entry of entries.filter((name) => name.startsWith(`${backend}-${digest.slice(0, 16)}-`))) {
      abortIfNeeded(signal);
      const installRoot = join(root, entry);
      try {
        const metadata = await lstat(installRoot);
        if (!metadata.isDirectory() || metadata.isSymbolicLink()) continue;
        const receipt = JSON.parse(await readFile(join(installRoot, "omni-sdk-ready.json"), "utf8")) as Record<string, unknown>;
        if (receipt.schemaVersion !== 1 || receipt.recipeDigest !== digest || receipt.backend !== backend ||
          receipt.target !== this.target || receipt.role !== RECIPES[backend].role ||
          typeof receipt.pythonRelativePath !== "string" || (source === "bundled" && receipt.portable !== true)) continue;
        const python = resolve(root, receipt.pythonRelativePath);
        if (!isWithin(installRoot, python) || !isWithin(await realpath(installRoot), await realpath(python))) continue;
        if (await this.probe(backend, python, environment, signal)) return this.result(backend, python, environment, source);
      } catch { abortIfNeeded(signal); /* Incomplete or stale SDKs never become ready. */ }
    }
    return undefined;
  }

  private async prepareOwned(backend: AcceleratorSdkBackend, signal?: AbortSignal): Promise<PreparedAcceleratorSdk> {
    abortIfNeeded(signal);
    this.checkTarget(backend);
    this.progress(backend, "checking", "Checking the selected SDK without changing your existing runtime.");
    const vendor = await this.vendorEnvironment(backend);
    const bundledRoot = this.options.resourcesPath ? join(this.options.resourcesPath, "engine", "accelerator-sdks") : undefined;
    if (bundledRoot) {
      const bundled = await this.cached(backend, bundledRoot, vendor.environment, "bundled", signal);
      if (bundled) return bundled;
    }
    const cached = await this.cached(backend, this.cacheRoot, vendor.environment, "cache", signal);
    if (cached) return cached;
    for (const command of this.options.pythonCommands ?? []) {
      if (await this.probe(backend, command, vendor.environment, signal)) return this.result(backend, command, vendor.environment, "existing");
    }
    if (!vendor.available) {
      const recipe = RECIPES[backend];
      throw new AcceleratorSdkUnavailableError(backend, `The matching Ascend CANN runtime/driver is not installed. Omni does not redistribute these vendor packages. Official setup: ${recipe.vendorAccessUrl}`);
    }
    const python = await this.basePython(backend, vendor.environment, signal);
    this.progress(backend, "installing", "Installing public SDK packages into a separate app-owned environment.");
    const output = JSON.parse(await this.run(python, ["-I", join(this.options.engineRoot, "setup_accelerator_sdk.py"),
      "--prepare", backend, "--cache-root", this.cacheRoot, "--engine-root", this.options.engineRoot],
    { signal, environment: vendor.environment, timeoutMs: 45 * 60_000 })) as Record<string, unknown>;
    abortIfNeeded(signal);
    const prepared = await this.cached(backend, this.cacheRoot, vendor.environment, "cache", signal);
    if (!prepared || output.backend !== backend) throw new Error("SDK installer did not produce a verified, importable isolated runtime.");
    this.progress(backend, "ready", "SDK dependencies are ready. Native arithmetic still requires real backend qualification.");
    return { ...prepared, source: "installed" };
  }

  private async basePython(backend: AcceleratorSdkBackend, environment: NodeJS.ProcessEnv, signal?: AbortSignal,
    forceStandalone = false): Promise<string> {
    const recipe = RECIPES[backend];
    const embedded = this.options.resourcesPath ? join(this.options.resourcesPath, "python", "bin/python3") : undefined;
    if (!forceStandalone) {
      for (const command of [...new Set([embedded, ...(this.options.pythonCommands ?? []), `python${recipe.pythonMinor}`, "python3"].filter((path): path is string => Boolean(path)))]) {
        try {
          const version = await this.run(command, ["-I", "-c", "import sys,venv,ensurepip;print(str(sys.version_info.major)+'.'+str(sys.version_info.minor))"],
            { signal, environment, timeoutMs: 10_000 });
          if (version === recipe.pythonMinor) return command;
        } catch { abortIfNeeded(signal); }
      }
    }
    const artifact = PYTHONS[`${recipe.pythonMinor}-${this.target}`];
    if (!artifact) throw new AcceleratorSdkUnavailableError(backend, `No reviewed standalone Python artifact for ${this.target}.`);
    await mkdir(this.cacheRoot, { recursive: true });
    const rootMetadata = await lstat(this.cacheRoot);
    if (!rootMetadata.isDirectory() || rootMetadata.isSymbolicLink()) throw new Error("Accelerator SDK cache is not a regular directory.");
    const destination = join(this.cacheRoot, `python-${artifact.sha256.slice(0, 16)}`);
    const executable = join(destination, "python", "bin", "python3");
    if (existsSync(executable)) {
      const resolved = await realpath(executable);
      if (!isWithin(await realpath(destination), resolved)) throw new Error("Standalone SDK Python escaped its verified cache directory.");
      return executable;
    }
    await requireDiskWrite(this.cacheRoot, { operationWriteBytes: artifact.sizeBytes + artifact.maximumExpandedBytes }, { read: this.options.readDisk });
    const temporary = await mkdtemp(join(this.cacheRoot, ".python-download-"));
    try {
      const archive = join(temporary, artifact.fileName);
      this.progress(backend, "downloading", `Downloading the pinned Python ${recipe.pythonMinor} runtime from its official upstream.`);
      await this.downloadPython(artifact, archive, signal);
      const entries = (await this.run("tar", ["-tzf", archive], { signal, environment, timeoutMs: 60_000 })).split(/\r?\n/).filter(Boolean);
      if (!entries.length || entries.some((entry) => !safePythonArchiveEntry(entry))) throw new Error("Standalone Python archive contains an unsafe path.");
      const extracted = join(temporary, "extracted");
      await mkdir(extracted);
      await this.run("tar", ["--no-same-owner", "-xzf", archive, "-C", extracted], { signal, environment, timeoutMs: 120_000 });
      if (!isWithin(await realpath(extracted), await realpath(join(extracted, "python", "bin", "python3")))) throw new Error("Standalone Python executable escaped extraction.");
      abortIfNeeded(signal);
      try { await rename(extracted, destination); }
      catch (error) { if (!existsSync(executable)) throw error; }
      return executable;
    } finally { await rm(temporary, { recursive: true, force: true }); }
  }

  private async downloadPython(artifact: PythonArtifact, path: string, signal?: AbortSignal): Promise<void> {
    let url = new URL(artifact.url);
    const fetcher = this.options.fetch ?? globalThis.fetch;
    let response: Response | undefined;
    for (let redirects = 0; redirects <= 5; redirects += 1) {
      if (url.protocol !== "https:" || url.username || url.password || !REDIRECT_HOSTS.has(url.hostname)) throw new Error("Standalone Python download left the official release hosts.");
      response = await fetcher(url, { signal, redirect: "manual" });
      if (![301, 302, 303, 307, 308].includes(response.status)) break;
      const location = response.headers.get("location");
      await response.body?.cancel();
      if (!location || redirects === 5) throw new Error("Standalone Python redirect limit exceeded.");
      url = new URL(location, url);
    }
    if (!response?.ok || !response.body) throw new Error(`Standalone Python download failed (${response?.status ?? "no response"}).`);
    const hash = createHash("sha256");
    const file = await open(path, "wx", 0o600);
    let bytes = 0;
    try {
      const reader = response.body.getReader();
      try {
        while (true) {
          abortIfNeeded(signal);
          const item = await reader.read();
          if (item.done) break;
          bytes += item.value.byteLength;
          if (bytes > artifact.sizeBytes) throw new Error("Standalone Python download exceeds its pinned size.");
          hash.update(item.value);
          await file.writeFile(item.value);
        }
      } finally { await reader.cancel(); }
    } finally { await file.close(); }
    if (bytes !== artifact.sizeBytes || hash.digest("hex") !== artifact.sha256) throw new Error("Standalone Python size/SHA-256 verification failed.");
  }

  /** Release hook: only platform-native public dependencies, never CANN. */
  async preparePortableBundle(backend: AcceleratorSdkBackend, outputRoot: string, signal?: AbortSignal): Promise<PreparedAcceleratorSdk> {
    this.checkTarget(backend);
    if (!RECIPES[backend].publicEnvironmentRedistributable) {
      throw new AcceleratorSdkUnavailableError(backend, `The complete environment includes vendor-licensed libtpu. It remains a device-side download, not an automatically redistributed app payload. ${RECIPES[backend].vendorLicenseUrl}`);
    }
    const vendor = await this.vendorEnvironment(backend);
    if (!vendor.available) throw new AcceleratorSdkUnavailableError(backend, `A matching vendor SDK is required on the packaging host to verify imports; it will not be bundled. ${RECIPES[backend].vendorAccessUrl}`);
    const python = await this.basePython(backend, vendor.environment, signal, true);
    const base = dirname(dirname(python));
    await this.run(python, ["-I", join(this.options.engineRoot, "setup_accelerator_sdk.py"), "--prepare", backend,
      "--cache-root", resolve(outputRoot), "--engine-root", this.options.engineRoot, "--portable-base", base],
    { signal, environment: vendor.environment, timeoutMs: 45 * 60_000 });
    const prepared = await this.cached(backend, resolve(outputRoot), vendor.environment, "bundled", signal);
    if (!prepared) throw new Error("Portable SDK public environment did not produce a verified receipt.");
    return prepared;
  }
}

function isWithin(root: string, path: string): boolean {
  const pathFromRoot = relative(resolve(root), resolve(path));
  return pathFromRoot !== "" && pathFromRoot !== ".." && !pathFromRoot.startsWith(`..${sep}`) && !isAbsolute(pathFromRoot);
}

export function safePythonArchiveEntry(entry: string): boolean {
  return entry.startsWith("python/") && !entry.includes("\\") && !entry.split("/").includes("..") && !entry.includes("\0");
}
