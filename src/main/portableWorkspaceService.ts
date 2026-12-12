import { randomUUID } from "node:crypto";
import { execFile } from "node:child_process";
import { link, lstat, mkdir, readdir, realpath, rm } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, resolve } from "node:path";
import { promisify } from "node:util";
import type { BrainDocument, ToolRuntimePreferences, WorkingMemoryResourcePlan } from "../shared/types";
import { checkedIncludeRawHistory } from "../shared/brainExportDisclosure";
import { PORTABLE_MANIFEST, PORTABLE_MARKER, checkedPortablePresentation, checkedPortableSettings,
  type PortableDestinationApproval, type PortableDestinationReview, type PortableFile, type PortablePresentationSettings,
  type PortableWorkspaceCreateResult, type PortableWorkspaceManifest, type PortableWorkspaceSettings, type PortableWorkspaceStatus,
  type PortableRuntimePlatform } from "../shared/portableWorkspace";
import type { BrainRepository, BrainPluginPortabilityHooks } from "./brainRepository";
import type { BrainStorageOperationHooks } from "./brainStorageOperations";
import type { OmniPluginPackage } from "../shared/plugins";
import type { PortableBootstrap } from "./portableBootstrap";
import { withPortableSavedDataRead } from "./portableWorkspaceReadScope";
import { portableContains, portableDirectoryIdentity, portableExists, portableFile, portableFiles, portableOwnsDirectory, portableReadJson, portableRelative, portableRuntimeFile, portableSha256, portableTreeSha256, portableWriteJson, publishPortableDirectory, windowsPortableArchitecture, type PortableDirectoryIdentity, type PortableIoHooks } from "./portableWorkspaceFiles";
import { LINUX_PORTABLE_EXE, MAC_PORTABLE_APP, POSIX_PORTABLE_LAYOUT, PORTABLE_RUNTIME_CONTROL, WINDOWS_PORTABLE_EXE, isPortableRuntimeSlot, posixPortableArchitecture, posixPortablePaths } from "./portableRuntimeNative.mjs";
import { portableRuntimeTransitionFormat, readPortableRuntimeTransition, selectPortableRuntimeSeal, type PortableRuntimeSeal, type PortableRuntimeTransition } from "./portableRuntimeTransition";

interface RuntimeReceipt { format: "omni-portable-runtime"; version: 1; portableProtocol: 1; runtimeLayout?: typeof POSIX_PORTABLE_LAYOUT;
  appVersion: string; platform: PortableRuntimePlatform; sourceCommit?: string | null; runtimeTransitionProtocol?: number;
  architecture: "x64" | "arm64"; workerArchitecture: "x64" | "arm64"; executable: string; appAsar: PortableFile }
type PortableRepository = Pick<BrainRepository, "get" | "save" | "exportBundle" | "importBundle" | "brainDirectory" | "initialize" |
  "configurePluginPortability" | "assertUnlearningSnapshotAllowed">;
export interface PortableWorkspaceDependencies {
  repository: PortableRepository;
  userDataRoot: string;
  /** Device-private and not part of the copied folder. */
  deviceDataRoot: string;
  bootstrap?: PortableBootstrap;
  io: PortableIoHooks;
  toolsPreferences(): ToolRuntimePreferences;
  setToolsPreferences(value: ToolRuntimePreferences): Promise<void>;
  assertUnloaded(brainId: string): void;
  stagingRepository(root: string): PortableRepository;
  pluginPortability?: BrainPluginPortabilityHooks;
  themePackage?(selection: NonNullable<PortablePresentationSettings["theme"]>): Promise<OmniPluginPackage>;
  installTheme?(value: unknown): Promise<void>;
  planDestination(brain: BrainDocument): Promise<WorkingMemoryResourcePlan>;
  declareReservation(brainId: string, poolBytes: number): void;
  /** Existing per-workspace dormant-copy paths, called before any scheduler is admitted. */
  retireCopiedAuthority(root: string, brainId: string, completed: readonly string[], checkpoint: (step: string) => Promise<void>, operation: BrainStorageOperationHooks): Promise<void>;
}
export interface VerifiedPortableRuntime {
  platform: "darwin" | "linux"; architecture: "x64" | "arm64"; appVersion: string; sourceCommit: string; archiveSha256: string;
}
export interface PortableWorkspaceChosenPaths { brainId: string; requestId: string; runtimeDirectory: string; destination: string;
  presentation: PortablePresentationSettings; verifiedRuntime?: VerifiedPortableRuntime }
interface CreateReceipt { format: "omni-portable-create-receipt"; version: 1; requestSha256: string; state: "preparing" | "complete" | "failed" | "cancelled";
  destination: string; workspaceId: string; stage: string; manifestSha256?: string; result?: PortableWorkspaceCreateResult; error?: string;
  outputOwner?: PortableDirectoryIdentity; preparedTreeSha256?: string; runtimePlatform?: PortableRuntimePlatform }
interface AdoptionState { manifestSha256: string; brainId: string; preparedSha256?: string; published: boolean; outputOwner?: PortableDirectoryIdentity }
interface DestinationReceipt { format: "omni-portable-destination"; version: 1; workspaceId: string; manifestSha256: string; locationSha256: string;
  brainId: string; originChecksum: string; completedSteps: string[]; approved: boolean; approvedPoolBytes?: number; sourceDriveSelectionsDiscarded: boolean }
const topFiles = new Set(["Omni AGI Studio.exe", "chrome_100_percent.pak", "chrome_200_percent.pak", "d3dcompiler_47.dll", "dxcompiler.dll", "dxil.dll", "ffmpeg.dll", "icudtl.dat", "libEGL.dll", "libGLESv2.dll", "resources.pak", "snapshot_blob.bin", "v8_context_snapshot.bin", "vk_swiftshader.dll", "vk_swiftshader_icd.json", "vulkan-1.dll", "LICENSE", "LICENSES.chromium.html"]);
const linuxTopFiles = new Set([LINUX_PORTABLE_EXE, "chrome-sandbox", "chrome_crashpad_handler", "chrome_100_percent.pak", "chrome_200_percent.pak", "icudtl.dat", "libEGL.so", "libGLESv2.so", "libffmpeg.so", "libvk_swiftshader.so", "libvulkan.so.1", "resources.pak", "snapshot_blob.bin", "v8_context_snapshot.bin", "vk_swiftshader_icd.json", "LICENSE", "LICENSE.electron.txt", "LICENSES.chromium.html", "version"]);
const macContents = new Set(["Info.plist", "PkgInfo", "CodeResources", "Frameworks", "MacOS", "Resources", "_CodeSignature", "Library"]);
const resourceNames = new Set(["app.asar", "app.asar.unpacked", "app-update.yml", "portable-runtime.json", "engine-runtime", "engine", "catalog", "tools", "licenses", "LICENSE.md", "COMMERCIAL_LICENSE.md", "THIRD_PARTY_NOTICES.md"]);
const runtimeCommit = (platform: PortableRuntimePlatform) => platform === "win32" ? WINDOWS_PORTABLE_EXE : posixPortablePaths(platform).commit;
function runtimeEntry(platform: PortableRuntimePlatform): ((name: string) => boolean) | undefined {
  if (platform === "darwin") return name => name.startsWith(`${MAC_PORTABLE_APP}/`);
  if (platform === "linux") return name => linuxTopFiles.has(name) || name.startsWith("locales/") || name.startsWith("resources/");
  return undefined;
}
function runtimeLinkTarget(platform: "linux" | "darwin", names: string[]): (name: string) => boolean {
  const inventory = new Set<string>();
  for (const name of names) for (let entry = name; entry !== "." && !inventory.has(entry); entry = dirname(entry)) inventory.add(entry);
  // Linux only preserves resource links; their targets must move atomically
  // with that same resources directory when recovering split publication.
  return name => (platform === "darwin" || name.startsWith("resources/")) && inventory.has(name);
}
function runtimePlatform(value: unknown): PortableRuntimePlatform {
  if (value !== "win32" && value !== "linux" && value !== "darwin") throw new Error("The selected application has an unsupported portable runtime platform.");
  return value;
}
function workspaceExecutable(runtime: RuntimeReceipt): string {
  return runtime.platform === "darwin" ? `${MAC_PORTABLE_APP}/${runtime.executable}` : runtime.executable;
}
const idPattern = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const nativeCopy = promisify(execFile);
function id(value: string): string { if (typeof value !== "string" || idPattern.exec(value)?.[0] !== value) throw new Error("Invalid portable request/brain identity."); return value; }
function file(value: PortableFile): PortableFile { portableRelative(value?.path); if (!Number.isSafeInteger(value.bytes) || value.bytes < 0 || typeof value.sha256 !== "string" || /^[a-f0-9]{64}$/.exec(value.sha256)?.[0] !== value.sha256) throw new Error("Invalid portable file descriptor."); return value; }
function equal(actual: PortableFile, expected: PortableFile): void { if (actual.path !== expected.path || actual.sha256 !== expected.sha256 || actual.bytes !== expected.bytes) throw new Error(`Portable payload checksum failed for ${expected.path}.`); }
function errorMessage(error: unknown): string { return error instanceof Error ? error.message : String(error); }
function matchesVerifiedRuntime(runtime: RuntimeReceipt, verified?: VerifiedPortableRuntime): void {
  if (verified && (runtime.platform !== verified.platform || runtime.architecture !== verified.architecture ||
      runtime.workerArchitecture !== verified.architecture || runtime.appVersion !== verified.appVersion ||
      runtime.sourceCommit !== verified.sourceCommit)) throw new Error("The native portable runtime receipt differs from the verified release.");
}

/** Creation uses exact saved archives and only main-chosen paths; no native Load. */
export class PortableWorkspaceService {
  private current: PortableWorkspaceStatus = { portable: false, state: "installed" };
  private initialized?: Promise<void>;
  private manifest?: PortableWorkspaceManifest;
  private settings?: PortableWorkspaceSettings;
  private destination?: DestinationReceipt;
  private mountedRuntime?: PortableRuntimeSeal;
  private review?: { value: PortableDestinationReview; configSha256: string; poolBytes: number };
  private readonly creating = new Map<string, { sha: string; promise: Promise<PortableWorkspaceCreateResult> }>();
  private preparing?: { requestId: string; promise: Promise<PortableWorkspaceStatus> };
  constructor(private readonly dependencies: PortableWorkspaceDependencies) {
    if (dependencies.bootstrap) this.current = { portable: true, state: "review-required", workspaceId: dependencies.bootstrap.workspaceId };
  }
  assertRuntimeAllowed(): void { if (this.current.portable && this.current.state !== "ready") throw new Error(this.current.error ?? "This portable folder waits for current-device destination and resource review. Its saved brain remains intact and Unloaded."); }
  savedDataReady(): boolean { return !this.current.portable || ["review-required", "ready"].includes(this.current.state) && this.destination?.completedSteps.includes("adoption-complete") === true; }
  async initialize(): Promise<void> {
    if (!this.initialized) this.initialized = this.initializeDestination().catch(error => { this.current = { ...this.current, state: "blocked", error: errorMessage(error) }; throw error; });
    return this.initialized;
  }
  async status(): Promise<PortableWorkspaceStatus> { return structuredClone(this.current); }

  async create(input: PortableWorkspaceChosenPaths, operation: BrainStorageOperationHooks): Promise<PortableWorkspaceCreateResult> {
    id(input.brainId); id(input.requestId); const presentation = checkedPortablePresentation(input.presentation);
    const includeRawHistory = checkedIncludeRawHistory(operation.includeRawHistory);
    if (!isAbsolute(input.runtimeDirectory) || !isAbsolute(input.destination)) throw new Error("Portable source/destination must come from the main-process picker.");
    const selected = resolve(input.destination);
    // Use the reviewed real parent for the whole update transaction, never
    // return to a picker alias that can be retargeted during the long copy.
    const destination = input.verifiedRuntime ? join(await realpath(dirname(selected)), basename(selected)) : selected;
    const requested = { ...input, presentation, runtimeDirectory: resolve(input.runtimeDirectory), destination };
    // A verified archive's release and digest bind this intent. Its temporary
    // extract path is disposable and may differ on recovery/retry.
    // Retain the legacy receipt digest for full copies only. A retry must never
    // reuse a complete archive after the user opted out of raw history.
    const identity = { ...requested, runtimeDirectory: requested.verifiedRuntime ? undefined : requested.runtimeDirectory,
      includeRawHistory: includeRawHistory ? undefined : false };
    const sha = portableSha256(JSON.stringify(identity)), prior = this.creating.get(input.requestId);
    if (prior) { if (prior.sha !== sha) throw new Error("Portable request ID changed operands."); return prior.promise; }
    const promise = this.createOwned(requested, sha, { ...operation, includeRawHistory }).finally(() => { if (this.creating.get(input.requestId)?.promise === promise) this.creating.delete(input.requestId); });
    this.creating.set(input.requestId, { sha, promise }); return promise;
  }
  private async createOwned(input: PortableWorkspaceChosenPaths, requestSha256: string, operation: BrainStorageOperationHooks): Promise<PortableWorkspaceCreateResult> {
    const privateRoot = join(this.dependencies.deviceDataRoot, "portable-creation"); await mkdir(privateRoot, { recursive: true, mode: 0o700 });
    const receiptName = `${portableSha256(input.requestId)}.json`, receiptPath = join(privateRoot, receiptName);
    if (await portableExists(receiptPath)) {
      const retained = await portableReadJson<CreateReceipt>(privateRoot, receiptName, this.dependencies.io);
      if (retained.format !== "omni-portable-create-receipt" || retained.version !== 1 || retained.requestSha256 !== requestSha256 || retained.destination !== input.destination) throw new Error("Portable request receipt belongs to different operands.");
      if (!["preparing", "complete"].includes(retained.state)) throw new Error(retained.error ?? "The earlier portable request is terminal and was not replayed.");
      const platform = runtimePlatform(retained.runtimePlatform ?? "win32"), commit = runtimeCommit(platform);
      if (retained.state === "preparing" && retained.outputOwner && retained.preparedTreeSha256 && retained.result &&
          !await portableExists(join(input.destination, commit))) {
        if (retained.stage !== join(dirname(input.destination), `.omni-portable-${retained.workspaceId}`)) throw new Error("Portable publication staging path changed.");
        const recoveringIo = { ...this.dependencies.io, signal: operation.signal, checkDisk: (path: string, bytes: number) => operation.checkDisk(path, bytes), checkpoint: () => operation.checkpoint() };
        await publishPortableDirectory(retained.stage, input.destination, commit, recoveringIo, async () => undefined, retained.outputOwner, retained.preparedTreeSha256, runtimeEntry(platform));
      }
      if (retained.manifestSha256 && await portableExists(join(input.destination, PORTABLE_MARKER))) {
        const marker = await portableReadJson<{ id: string; manifestSha256: string }>(input.destination, PORTABLE_MARKER, this.dependencies.io);
        if (marker.id !== retained.workspaceId || marker.manifestSha256 !== retained.manifestSha256 || !retained.result) throw new Error("Portable publication differs from its durable creation intent.");
        const descriptor = await portableFile(input.destination, PORTABLE_MANIFEST, this.dependencies.io);
        if (descriptor.sha256 !== retained.manifestSha256) throw new Error("Published portable manifest changed after its creation receipt.");
        matchesVerifiedRuntime(await this.readRuntime(this.workspaceRuntimeRoot(input.destination, platform), this.dependencies.io, platform), input.verifiedRuntime);
        if (platform !== "win32") {
          const manifest = await portableReadJson<PortableWorkspaceManifest>(input.destination, PORTABLE_MANIFEST, this.dependencies.io, descriptor);
          await this.verifyNativeRuntimeFiles(input.destination, platform, manifest);
        }
        retained.state = "complete"; await portableWriteJson(receiptPath, retained, this.dependencies.io); return retained.result;
      }
      throw new Error(retained.error ?? "This earlier portable creation has no complete publication receipt. Review its preserved intent and use a new request; it was not replayed.");
    }
    if (await portableExists(input.destination)) throw new Error("Portable export creates a new folder and never overwrites an existing destination.");
    const output = join(await realpath(dirname(input.destination)), basename(input.destination));
    if (portableContains(await realpath(input.runtimeDirectory), output)) throw new Error("Portable output cannot be inside its source runtime.");
    if (this.dependencies.bootstrap) {
      const fold = (path: string) => process.platform === "linux" ? path : path.toLowerCase();
      const workspace = await realpath(this.dependencies.bootstrap.root);
      const device = await realpath(this.dependencies.deviceDataRoot);
      if ([workspace, device].some(root => portableContains(fold(root), fold(output)))) {
        throw new Error("Choose a new destination outside the current portable workspace and its device data.");
      }
    }
    const io: PortableIoHooks = { ...this.dependencies.io, signal: operation.signal, checkDisk: (path, bytes) => operation.checkDisk(path, bytes), checkpoint: () => operation.checkpoint() };
    const outputParent = dirname(input.destination);
    const parentOwner = input.verifiedRuntime ? await portableDirectoryIdentity(outputParent) : undefined;
    const verifyParent = async () => {
      if (parentOwner && !await portableOwnsDirectory(outputParent, parentOwner)) throw new Error("Portable update destination changed during preparation.");
    };
    const workspaceId = randomUUID(), stage = join(outputParent, `.omni-portable-${workspaceId}`);
    const receipt: CreateReceipt = { format: "omni-portable-create-receipt", version: 1, requestSha256, state: "preparing", destination: input.destination, workspaceId, stage };
    await portableWriteJson(receiptPath, receipt, this.dependencies.io);
    let published = false, stageOwner: PortableDirectoryIdentity | undefined, outputOwner: PortableDirectoryIdentity | undefined;
    try {
      this.dependencies.assertUnloaded(input.brainId); operation.signal.throwIfAborted();
      const brain = await this.dependencies.repository.get(input.brainId, false);
      if (brain.readiness.state !== "ready" || !brain.originChecksum) throw new Error("Portable export requires a completed native brain with its immutable origin.");
      const runtime = await this.readRuntime(input.runtimeDirectory, io, input.verifiedRuntime?.platform);
      matchesVerifiedRuntime(runtime, input.verifiedRuntime);
      const platform = runtime.platform;
      receipt.runtimePlatform = platform;
      await verifyParent();
      await mkdir(stage, { recursive: false, mode: 0o700 }); stageOwner = await portableDirectoryIdentity(stage);
      await mkdir(join(stage, "portable"), { mode: 0o700 });
      const names = await this.runtimeNames(input.runtimeDirectory, platform, io);
      const runtimeDestination = this.workspaceRuntimeRoot(stage, platform);
      const allowLinkTarget = platform === "win32" ? undefined : runtimeLinkTarget(platform, names);
      const expectedNativeFiles = platform === "darwin" ? await this.copyMacRuntime(input.runtimeDirectory, runtimeDestination, names, io, operation, allowLinkTarget!) : undefined;
      let bytes = 0; const files: PortableFile[] = [];
      for (const name of names.sort()) {
        const destination = join(runtimeDestination, ...name.split("/"));
        const copied = expectedNativeFiles ? await portableRuntimeFile(runtimeDestination, name, io, undefined, allowLinkTarget)
          : platform === "win32" ? await portableFile(input.runtimeDirectory, name, io, destination)
          : await portableRuntimeFile(input.runtimeDirectory, name, io, destination, allowLinkTarget);
        const expected = expectedNativeFiles?.get(name);
        if (expected) {
          equal(copied, expected);
          if (copied.mode !== expected.mode || copied.kind !== expected.kind) throw new Error(`Native bundle metadata differs for ${name}.`);
        }
        if (platform === "darwin") copied.path = `${MAC_PORTABLE_APP}/${copied.path}`;
        files.push(copied); bytes += copied.bytes;
        await operation.checkpoint({ phase: "portable-runtime", label: "Copying the selected native application", filesCompleted: files.length, filesTotal: names.length,
          logicalBytesCompleted: bytes, physicalBytesAdded: bytes });
      }
      if (platform === "linux") for (const entry of files) if (entry.kind === "symlink")
        equal(await portableRuntimeFile(runtimeDestination, entry.path, io, undefined, allowLinkTarget), entry);
      matchesVerifiedRuntime(await this.readRuntime(runtimeDestination, io, platform), input.verifiedRuntime);
      const bundlePath = join(stage, "portable", "selected.omni");
      this.dependencies.assertUnloaded(input.brainId);
      let originChecksum = operation.includeRawHistory ? brain.originChecksum : undefined;
      await this.dependencies.repository.exportBundle(input.brainId, bundlePath, "private-archive", {
        ...operation, onExportOriginChecksum: checksum => {
          originChecksum = checksum;
          operation.onExportOriginChecksum?.(checksum);
        }
      }, () => this.dependencies.assertUnloaded(input.brainId));
      if (!originChecksum || !/^[a-f0-9]{64}$/.test(originChecksum)) throw new Error("Portable export has no valid saved origin checksum.");
      const bundle = await portableFile(stage, "portable/selected.omni", io); bytes += bundle.bytes;
      const settings = checkedPortableSettings({ version: 1, tools: this.dependencies.toolsPreferences(), presentation: input.presentation });
      const settingsFile = await portableWriteJson(join(stage, "portable", "settings.json"), settings, io, true); settingsFile.path = "portable/settings.json"; bytes += settingsFile.bytes;
      let themePackage: PortableFile | undefined;
      if (settings.presentation.theme) {
        if (!this.dependencies.themePackage) throw new Error("The selected immutable theme package cannot be copied by this installation.");
        const value = await this.dependencies.themePackage(settings.presentation.theme);
        themePackage = await portableWriteJson(join(stage, "portable", "theme.json"), value, io, true); themePackage.path = "portable/theme.json"; bytes += themePackage.bytes;
      }
      const manifest: PortableWorkspaceManifest = { format: "omni-portable-workspace", version: 1, id: workspaceId, createdAt: new Date().toISOString(),
        runtime: { platform, architecture: runtime.architecture, workerArchitecture: runtime.workerArchitecture, executable: workspaceExecutable(runtime), files },
        selected: { brainId: brain.id, name: brain.name, originChecksum, bundle }, settings: settingsFile, ...(themePackage ? { themePackage } : {}),
        authority: "destination-review-required", reservation: { policy: "destination-local-planner", requestedPoolBytes: brain.config.storagePoolBytes, mode: brain.config.storagePoolMode, shippedPaddingBytes: 0 }, savedContent: "unsanitized-private-archive" };
      const manifestFile = await portableWriteJson(join(stage, PORTABLE_MANIFEST), manifest, io, true);
      const markerFile = await portableWriteJson(join(stage, PORTABLE_MARKER), { format: "omni-portable-launcher", version: 1, id: workspaceId, manifest: PORTABLE_MANIFEST, manifestSha256: manifestFile.sha256 }, io, true);
      const result: PortableWorkspaceCreateResult = { destination: input.destination, workspaceId, brainId: brain.id, files: files.length + 4 + (themePackage ? 1 : 0), bytes, destinationReviewRequired: true };
      receipt.manifestSha256 = manifestFile.sha256; receipt.result = result;
      receipt.preparedTreeSha256 = portableSha256(JSON.stringify([...files, bundle, settingsFile, ...(themePackage ? [themePackage] : []), manifestFile, markerFile].sort((a, b) => a.path.localeCompare(b.path))));
      await portableWriteJson(receiptPath, receipt, this.dependencies.io);
      await operation.checkpoint({ phase: "portable-publication", label: "Publishing the verified portable folder", filesCompleted: result.files, filesTotal: result.files, logicalBytesCompleted: bytes, logicalBytesTotal: bytes, physicalBytesAdded: bytes });
      await verifyParent();
      operation.signal.throwIfAborted(); if (await portableExists(input.destination)) throw new Error("Portable destination appeared before publication; nothing was overwritten.");
      await publishPortableDirectory(stage, input.destination, runtimeCommit(platform), io, async owner => {
        outputOwner = owner; receipt.outputOwner = owner; await portableWriteJson(receiptPath, receipt, this.dependencies.io);
      }); published = true;
      // The folder is now real. A late Stop never converts it into a non-effect.
      receipt.state = "complete"; await portableWriteJson(receiptPath, receipt, this.dependencies.io); return result;
    } catch (error) {
      if (published && receipt.result) return receipt.result;
      receipt.state = operation.signal.aborted ? "cancelled" : "failed"; receipt.error = errorMessage(error);
      await portableWriteJson(receiptPath, receipt, this.dependencies.io).catch(() => undefined); throw error;
    } finally {
      if (!published && outputOwner && await portableOwnsDirectory(input.destination, outputOwner)) await rm(input.destination, { recursive: true, force: true });
      if (stageOwner && await portableOwnsDirectory(stage, stageOwner).catch(() => false)) await rm(stage, { recursive: true, force: true });
    }
  }
  private workspaceRuntimeRoot(root: string, platform: PortableRuntimePlatform): string {
    return platform === "darwin" ? join(root, MAC_PORTABLE_APP) : root;
  }
  private async copyMacRuntime(root: string, destination: string, names: string[], io: PortableIoHooks, operation: BrainStorageOperationHooks, allowLinkTarget: (path: string) => boolean): Promise<Map<string, PortableFile>> {
    if (process.platform !== "darwin") throw new Error("Create the portable macOS app copy on a Mac so its native bundle metadata can be preserved.");
    const source = await realpath(root), identity = await portableDirectoryIdentity(source), expected = new Map<string, PortableFile>();
    let bytes = 0;
    for (const name of names) { const descriptor = await portableRuntimeFile(source, name, io, undefined, allowLinkTarget); bytes += descriptor.bytes; expected.set(name, descriptor); }
    await operation.checkpoint({ phase: "portable-runtime-native-copy", label: "Copying the macOS bundle with signing and quarantine metadata" });
    await io.checkDisk(dirname(destination), bytes);
    if (!await portableOwnsDirectory(source, identity) || await portableExists(destination)) throw new Error("Portable bundle copy lost its exact source or empty staging destination.");
    // ditto does not traverse links within its argument directories; both
    // roots are explicit, and every internal link was checked before copying.
    await nativeCopy("/usr/bin/ditto", ["--rsrc", "--extattr", "--qtn", "--noacl", "--nocache", "-X", source, destination], { signal: operation.signal, maxBuffer: 256 * 1024 });
    if (!await portableOwnsDirectory(source, identity)) throw new Error("Portable source bundle changed during copying.");
    const copiedNames = await this.runtimeNames(destination, "darwin", io);
    if (copiedNames.length !== expected.size || copiedNames.some(name => !expected.has(name))) throw new Error("Native bundle copy differs from its admitted file set.");
    return expected;
  }
  private async runtimeNames(root: string, platform: PortableRuntimePlatform, io: PortableIoHooks): Promise<string[]> {
    const names: string[] = [], collect = (name: string) => { io.admit((names.length + 1) * 256); names.push(name); };
    const validateResources = async (prefix: string) => {
      for (const name of await readdir(join(root, prefix))) {
        if (!resourceNames.has(name) && !(platform === "darwin" && /^[a-zA-Z0-9_-]+\.(?:lproj|icns)$/.test(name)) &&
            !(platform === "linux" && ["apparmor-profile", "package-type"].includes(name))) throw new Error(`Unsupported portable application resources entry ${name}.`);
      }
    };
    if (platform === "darwin") {
      const entries = await readdir(root);
      if (entries.length !== 1 || entries[0] !== "Contents") throw new Error("Select a clean, extracted macOS application bundle.");
      for (const entry of await readdir(join(root, "Contents"))) if (!macContents.has(entry)) throw new Error(`Unsupported macOS bundle entry ${entry}.`);
      await validateResources("Contents/Resources");
      // Electron and PyInstaller use relative framework/library links. Never
      // allow a link in place of Contents, Contents/Resources, or the launcher.
      for await (const name of portableFiles(root, "Contents", path => path.startsWith("Contents/Frameworks/") || path.startsWith("Contents/Resources/engine-runtime/") || path === "Contents/CodeResources")) collect(name);
    } else {
      const allowed = platform === "win32" ? topFiles : linuxTopFiles;
      for (const entry of await readdir(root, { withFileTypes: true })) {
        if (["data", "portable", PORTABLE_MARKER, PORTABLE_MANIFEST].includes(entry.name)) continue;
        if (platform === "linux" && entry.name === PORTABLE_RUNTIME_CONTROL) {
          const control = await lstat(join(root, entry.name));
          if (!control.isDirectory() || (control.mode & 0o077) !== 0 || process.getuid && control.uid !== process.getuid()) {
            throw new Error("The portable runtime control folder is not private.");
          }
          continue;
        }
        if (entry.isFile() && allowed.has(entry.name)) collect(entry.name);
        else if (entry.isDirectory() && ["locales", "resources"].includes(entry.name)) {
          if (entry.name === "resources") await validateResources(entry.name);
          for await (const name of portableFiles(root, entry.name, platform === "linux" ? path => path.startsWith("resources/engine-runtime/") : undefined)) collect(name);
        } else throw new Error(`Select a clean, extracted ${platform === "linux" ? "Linux" : "Windows"} application folder; unsupported runtime payload ${entry.name}.`);
      }
    }
    return names;
  }
  private async readRuntime(root: string, io = this.dependencies.io, expected?: PortableRuntimePlatform): Promise<RuntimeReceipt> {
    if (!(await lstat(root)).isDirectory()) throw new Error("The selected portable application must be a real directory.");
    const layout = expected ?? (basename(root).endsWith(".app") ? "darwin"
      : await portableExists(join(root, LINUX_PORTABLE_EXE)) ? "linux" : "win32");
    const mac = layout === "darwin";
    const resources = mac ? "Contents/Resources" : "resources";
    for (const directory of (mac ? ["Contents", "Contents/MacOS", resources, `${resources}/engine-runtime`] : [resources, `${resources}/engine-runtime`])) {
      if (!(await lstat(join(root, directory))).isDirectory()) throw new Error("The selected portable runtime layout must use real directories.");
    }
    const receiptName = layout === "win32" ? "resources/portable-runtime.json" : posixPortablePaths(layout).receipt;
    const runtime = await portableReadJson<RuntimeReceipt>(root, receiptName, io), platform = runtimePlatform(runtime.platform);
    const executable = platform === "win32" ? WINDOWS_PORTABLE_EXE : posixPortablePaths(platform).executable;
    if (runtime.format !== "omni-portable-runtime" || runtime.version !== 1 || runtime.portableProtocol !== 1 ||
      platform !== layout ||
      (platform !== "win32" && runtime.runtimeLayout !== POSIX_PORTABLE_LAYOUT) || runtime.executable !== executable ||
      !["x64", "arm64"].includes(runtime.architecture) || !["x64", "arm64"].includes(runtime.workerArchitecture) || runtime.appAsar?.path !== `${resources}/app.asar`) throw new Error("The selected application does not declare the supported native portable protocol.");
    equal(await portableFile(root, runtime.appAsar.path, io), file(runtime.appAsar));
    const worker = `${resources}/engine-runtime/omni-engine${platform === "win32" ? ".exe" : ""}`;
    const architecture = (name: string) => platform === "win32" ? windowsPortableArchitecture(root, name) : posixPortableArchitecture(join(root, name), platform);
    if (await architecture(executable) !== runtime.architecture || await architecture(worker) !== runtime.workerArchitecture) throw new Error("Portable runtime architecture receipt differs from its executable bytes.");
    return runtime;
  }
  private async verifyNativeRuntimeFiles(workspace: string, platform: "darwin" | "linux", manifest: PortableWorkspaceManifest,
    root = this.workspaceRuntimeRoot(workspace, platform)): Promise<void> {
    const io = this.dependencies.io;
    const prefix = platform === "darwin" ? `${MAC_PORTABLE_APP}/` : "";
    if (!Array.isArray(manifest.runtime?.files) || manifest.runtime.platform !== platform) throw new Error("Portable manifest has no native runtime file inventory.");
    const names = await this.runtimeNames(root, platform, io);
    if (names.length !== manifest.runtime.files.length) throw new Error("Portable runtime file set differs from the workspace manifest.");
    io.admit(names.length * 512);
    const allowLinkTarget = runtimeLinkTarget(platform, names);
    const expected = new Map<string, PortableFile>();
    for (const value of manifest.runtime.files) {
      const descriptor = file(value), { path, kind, mode } = descriptor;
      if (!path.startsWith(prefix) || expected.has(path) ||
          (kind === "symlink" ? mode !== undefined : kind !== undefined || typeof mode !== "number" || !Number.isInteger(mode) || mode < 0 || mode > 0o777))
        throw new Error("Portable manifest has an invalid native file or link descriptor.");
      expected.set(path, descriptor);
    }
    for (const name of names) {
      const path = prefix + name, descriptor = expected.get(path);
      if (!descriptor) throw new Error(`Portable runtime file ${path} is not in the workspace manifest.`);
      const actual = await portableRuntimeFile(root, name, io, undefined, allowLinkTarget);
      equal({ ...actual, path }, descriptor);
      if (actual.kind !== descriptor.kind || actual.mode !== descriptor.mode) throw new Error(`Portable runtime mode or link type changed for ${path}.`);
    }
  }
  private async readMountedRuntime(boot: PortableBootstrap, manifest: PortableWorkspaceManifest):
    Promise<{ seal: PortableRuntimeSeal; transitionSha256?: string }> {
    if (boot.platform === "win32") throw new Error("A Windows workspace does not use a POSIX runtime transition.");
    const io = this.dependencies.io, transition = await readPortableRuntimeTransition(boot, io);
    const root = boot.runtimeSlot ? join(boot.root, PORTABLE_RUNTIME_CONTROL, boot.runtimeSlot) : this.workspaceRuntimeRoot(boot.root, boot.platform);
    const verified = await portableFile(root, posixPortablePaths(boot.platform).receipt, io);
    const seal = selectPortableRuntimeSeal(boot, manifest.runtime, verified.sha256, transition?.transition);
    const runtime = await this.readRuntime(root, io, boot.platform);
    if (seal.release) matchesVerifiedRuntime(runtime, { ...seal.release, platform: boot.platform, architecture: seal.runtime.architecture });
    if (seal.runtime.platform !== runtime.platform || seal.runtime.executable !== workspaceExecutable(runtime) ||
        seal.runtime.architecture !== runtime.architecture || seal.runtime.workerArchitecture !== runtime.workerArchitecture) {
      throw new Error("Portable manifest differs from the native runtime receipt.");
    }
    await this.verifyNativeRuntimeFiles(boot.root, boot.platform, { ...manifest, runtime: seal.runtime }, root);
    return { seal, transitionSha256: transition?.sha256 };
  }

  /** Bind an authenticated package to the current, fully reverified runtime without touching saved state. */
  async sealRuntimeUpdate(directory: string, release: VerifiedPortableRuntime, slot: string | null):
    Promise<{ transition: PortableRuntimeTransition; previousJournalSha256?: string }> {
    await this.initialize();
    const boot = this.dependencies.bootstrap, manifest = this.manifest;
    if (!boot || boot.platform === "win32" || !manifest || boot.platform !== release.platform ||
        (boot.platform === "linux" ? !isPortableRuntimeSlot(slot) : slot !== null)) throw new Error("This portable runtime is not eligible for a sealed update.");
    const { seal: previous, transitionSha256: previousJournalSha256 } = await this.readMountedRuntime(boot, manifest);
    if (previous.receiptSha256 !== this.mountedRuntime?.receiptSha256 || previous.slot !== this.mountedRuntime?.slot) {
      throw new Error("The running portable runtime changed before the update.");
    }
    const io = this.dependencies.io, runtime = await this.readRuntime(directory, io, boot.platform);
    matchesVerifiedRuntime(runtime, release);
    if (runtime.runtimeTransitionProtocol !== 1) throw new Error("The verified release does not include portable in-place recovery.");
    const names = await this.runtimeNames(directory, boot.platform, io), allowed = runtimeLinkTarget(boot.platform, names), files: PortableFile[] = [];
    for (const name of names.sort()) {
      const entry = await portableRuntimeFile(directory, name, io, undefined, allowed);
      if (boot.platform === "darwin") entry.path = `${MAC_PORTABLE_APP}/${entry.path}`;
      files.push(entry);
    }
    const receiptSha256 = (await portableFile(directory, posixPortablePaths(boot.platform).receipt, io)).sha256;
    if (receiptSha256 === previous.receiptSha256) throw new Error("The replacement has the same portable runtime receipt.");
    return { previousJournalSha256, transition: { format: portableRuntimeTransitionFormat, version: 1, workspaceId: boot.workspaceId, manifestSha256: boot.manifestSha256, platform: boot.platform,
      previous, replacement: { slot, receiptSha256, runtime: { platform: runtime.platform, executable: workspaceExecutable(runtime),
        architecture: runtime.architecture, workerArchitecture: runtime.workerArchitecture, files },
        release: { appVersion: release.appVersion, sourceCommit: release.sourceCommit, archiveSha256: release.archiveSha256 } } } };
  }
  private async initializeDestination(): Promise<void> {
    const boot = this.dependencies.bootstrap; if (!boot) return;
    await mkdir(this.dependencies.deviceDataRoot, { recursive: true, mode: 0o700 });
    const descriptor = await portableFile(boot.root, PORTABLE_MANIFEST, this.dependencies.io);
    if (descriptor.sha256 !== boot.manifestSha256) throw new Error("Portable manifest differs from its launcher marker.");
    const manifest = await portableReadJson<PortableWorkspaceManifest>(boot.root, PORTABLE_MANIFEST, this.dependencies.io, descriptor);
    if (manifest.format !== "omni-portable-workspace" || manifest.version !== 1 || manifest.id !== boot.workspaceId || manifest.authority !== "destination-review-required" || manifest.savedContent !== "unsanitized-private-archive" || manifest.selected?.bundle?.path !== "portable/selected.omni" || manifest.settings?.path !== "portable/settings.json" || manifest.reservation?.policy !== "destination-local-planner" || manifest.reservation.shippedPaddingBytes !== 0 || !["auto", "manual"].includes(manifest.reservation.mode) || !Number.isSafeInteger(manifest.reservation.requestedPoolBytes) || manifest.reservation.requestedPoolBytes < 0 || typeof manifest.selected.originChecksum !== "string" || /^[a-f0-9]{64}$/.exec(manifest.selected.originChecksum)?.[0] !== manifest.selected.originChecksum) throw new Error("Portable workspace has an unsupported manifest.");
    id(manifest.selected.brainId); file(manifest.selected.bundle); file(manifest.settings);
    if (boot.platform === "win32") {
      const runtime = await this.readRuntime(boot.root, this.dependencies.io, boot.platform);
      if (manifest.runtime?.platform !== runtime.platform || manifest.runtime.executable !== workspaceExecutable(runtime) ||
          manifest.runtime.architecture !== runtime.architecture || manifest.runtime.workerArchitecture !== runtime.workerArchitecture) throw new Error("Portable manifest differs from the native runtime receipt.");
    } else this.mountedRuntime = (await this.readMountedRuntime(boot, manifest)).seal;
    this.manifest = manifest;
    this.settings = checkedPortableSettings(await portableReadJson(boot.root, manifest.settings.path, this.dependencies.io, manifest.settings));
    this.current = { ...this.current, brainId: manifest.selected.brainId, name: manifest.selected.name, presentation: this.settings.presentation, settingsSha256: manifest.settings.sha256,
      reservation: { requestedPoolBytes: manifest.reservation.requestedPoolBytes, admittedPoolBytes: null, mandatoryFreeDiskBytes: 0, kind: "logical-shared-pool", allocatedPaddingBytes: 0 } };
    const receiptPath = join(this.dependencies.deviceDataRoot, "portable-destination.json");
    if (await portableExists(receiptPath)) {
      const retained = await portableReadJson<DestinationReceipt>(this.dependencies.deviceDataRoot, "portable-destination.json", this.dependencies.io);
      if (retained.format !== "omni-portable-destination" || retained.version !== 1 || retained.workspaceId !== boot.workspaceId || retained.manifestSha256 !== boot.manifestSha256 || retained.locationSha256 !== boot.locationSha256 || retained.brainId !== manifest.selected.brainId || retained.originChecksum !== manifest.selected.originChecksum || !Array.isArray(retained.completedSteps) || typeof retained.approved !== "boolean") throw new Error("Portable destination receipt is not bound to this current device/path/workspace.");
      this.destination = retained;
    } else {
      this.destination = { format: "omni-portable-destination", version: 1, workspaceId: boot.workspaceId, manifestSha256: boot.manifestSha256, locationSha256: boot.locationSha256,
        brainId: manifest.selected.brainId, originChecksum: manifest.selected.originChecksum, completedSteps: [], approved: false, sourceDriveSelectionsDiscarded: false };
      await portableWriteJson(receiptPath, this.destination, this.dependencies.io);
    }
    if (this.destination.approved && !this.destination.completedSteps.includes("adoption-complete")) throw new Error("Portable destination approval has no completed saved-data preparation receipt.");
    if (this.destination.completedSteps.includes("adoption-complete")) {
      const selectedRoot = this.dependencies.repository.brainDirectory(manifest.selected.brainId);
      if (!await portableExists(join(selectedRoot, "brain.json"))) throw new Error("The prepared portable instance is missing. Its preserved cargo is a backup, not automatic replacement for newer saved data.");
      const header = await portableReadJson<{ id: string; originChecksum: string }>(selectedRoot, "brain.json", this.dependencies.io);
      if (header.id !== manifest.selected.brainId || header.originChecksum !== manifest.selected.originChecksum) throw new Error("Prepared portable data has another identity/origin.");
    }
    this.current.state = this.destination.approved ? "ready" : this.destination.completedSteps.includes("adoption-complete") ? "review-required" : "preparation-required";
    if (this.current.reservation) this.current.reservation.admittedPoolBytes = this.destination.approvedPoolBytes ?? null;
    if (this.destination.approvedPoolBytes !== undefined) this.dependencies.declareReservation(manifest.selected.brainId, this.destination.approvedPoolBytes);
  }
  async prepare(input: { requestId: string }, operation: BrainStorageOperationHooks): Promise<PortableWorkspaceStatus> {
    id(input.requestId); await this.initialize();
    if (this.current.state === "blocked") throw new Error(this.current.error ?? "Portable runtime verification is blocked.");
    if (!this.manifest || !this.destination) throw new Error("This is not a portable workspace.");
    if (this.current.state === "ready" || this.destination.completedSteps.includes("adoption-complete")) {
      this.current.state = this.destination.approved ? "ready" : "review-required"; delete this.current.error; return this.status();
    }
    if (this.preparing) { if (this.preparing.requestId !== input.requestId) throw new Error("Portable files are already being prepared by another exact operation."); return this.preparing.promise; }
    const promise = withPortableSavedDataRead(() => this.finishDestination(operation)).then(() => this.status()).catch(error => {
      if (this.destination?.completedSteps.includes("adoption-complete")) { this.current.state = this.destination.approved ? "ready" : "review-required"; delete this.current.error; return this.status(); }
      this.current = { ...this.current, state: "preparation-required", error: errorMessage(error) }; throw error;
    }).finally(() => { if (this.preparing?.promise === promise) this.preparing = undefined; });
    this.preparing = { requestId: input.requestId, promise }; return promise;
  }
  private async finishDestination(operation: BrainStorageOperationHooks): Promise<void> {
    const manifest = this.manifest!, destination = this.destination!, receiptPath = join(this.dependencies.deviceDataRoot, "portable-destination.json");
    const io: PortableIoHooks = { ...this.dependencies.io, signal: operation.signal, checkDisk: (path, bytes) => operation.checkDisk(path, bytes), checkpoint: () => operation.checkpoint() };
    this.current = { ...this.current, state: "preparing", phase: "portable-adoption", label: "Preparing the saved selected instance" }; delete this.current.error;
    const checkpoint = async (step: string): Promise<void> => { operation.signal.throwIfAborted(); const completedSteps = destination.completedSteps.includes(step) ? destination.completedSteps : [...destination.completedSteps, step];
      await portableWriteJson(receiptPath, { ...destination, completedSteps }, io); destination.completedSteps = completedSteps;
      this.current.phase = step; await operation.checkpoint({ phase: step, label: "Preserving saved work and retiring copied external authority" }); };
    const brainPath = this.dependencies.repository.brainDirectory(manifest.selected.brainId);
    await this.recoverAdoptionPublication(manifest, io);
    if (!await portableExists(join(brainPath, "brain.json"))) await this.adoptInitialCargo(manifest, operation, io);
    await this.dependencies.repository.assertUnlearningSnapshotAllowed(manifest.selected.brainId, join(brainPath, "engine"));
    const brain = await this.dependencies.repository.get(manifest.selected.brainId, false);
    if (brain.id !== manifest.selected.brainId || brain.originChecksum !== manifest.selected.originChecksum) throw new Error("Portable saved data is not the selected original identity/origin.");
    if (!destination.approved) {
      await this.dependencies.retireCopiedAuthority(brainPath, brain.id, destination.completedSteps, checkpoint, operation);
      if (!destination.completedSteps.includes("destination-resource-settings")) {
        const storageDirectories = brain.config.deviceResources?.storageDirectories ?? [];
        destination.sourceDriveSelectionsDiscarded = storageDirectories.length > 0;
        await portableWriteJson(join(this.dependencies.deviceDataRoot, "requested-instance-settings.json"), { config: brain.config, toolPermissions: brain.toolPermissions }, io);
        brain.config.idleCognition = false;
        if (brain.config.deviceResources) brain.config.deviceResources = { ...brain.config.deviceResources, storageDirectories: [] };
        await this.dependencies.repository.save(brain); await checkpoint("destination-resource-settings");
      }
    }
    const preferencePath = join(this.dependencies.userDataRoot, "tool-preferences.json");
    if (!destination.completedSteps.includes("ordinary-tool-settings")) {
      const selected = await portableExists(preferencePath) ? await portableReadJson<ToolRuntimePreferences>(this.dependencies.userDataRoot, "tool-preferences.json", io) : this.settings!.tools;
      const checked = checkedPortableSettings({ version: 1, tools: selected, presentation: this.settings!.presentation });
      await this.dependencies.setToolsPreferences(checked.tools); await checkpoint("ordinary-tool-settings");
    }
    if (manifest.themePackage && !destination.completedSteps.includes("theme-package")) {
      if (manifest.themePackage.path !== "portable/theme.json" || !this.dependencies.installTheme) throw new Error("Portable theme cannot be installed by this host.");
      await this.dependencies.installTheme(await portableReadJson(this.dependencies.bootstrap!.root, manifest.themePackage.path, io, file(manifest.themePackage))); await checkpoint("theme-package");
    }
    this.dependencies.declareReservation(brain.id, brain.config.storagePoolBytes);
    await checkpoint("adoption-complete"); this.current.state = destination.approved ? "ready" : "review-required"; delete this.current.phase; delete this.current.label;
    if (this.current.reservation) this.current.reservation.admittedPoolBytes = destination.approvedPoolBytes ?? null;
  }
  private async recoverAdoptionPublication(manifest: PortableWorkspaceManifest, io: PortableIoHooks): Promise<void> {
    const root = join(this.dependencies.userDataRoot, "portable-adoption"), name = `${manifest.id}.json`;
    if (!await portableExists(join(root, name))) return;
    const state = await portableReadJson<AdoptionState>(root, name, io);
    if (state.manifestSha256 !== this.dependencies.bootstrap!.manifestSha256 || state.brainId !== manifest.selected.brainId) throw new Error("Portable publication intent changed.");
    const target = this.dependencies.repository.brainDirectory(state.brainId);
    if (!state.published && await portableExists(join(target, "brain.json"))) {
      if (!state.outputOwner || !await portableOwnsDirectory(target, state.outputOwner) || !state.preparedSha256 || await portableTreeSha256(target, io) !== state.preparedSha256) throw new Error("Lost-ACK portable publication differs from its prepared files; no import was repeated.");
      await this.dependencies.repository.assertUnlearningSnapshotAllowed(state.brainId, join(target, "engine"));
      state.published = true; await portableWriteJson(join(root, name), state, io);
    }
  }
  private async adoptInitialCargo(manifest: PortableWorkspaceManifest, operation: BrainStorageOperationHooks, io: PortableIoHooks): Promise<void> {
    const boot = this.dependencies.bootstrap!, stateRoot = join(this.dependencies.userDataRoot, "portable-adoption");
    await mkdir(stateRoot, { recursive: true, mode: 0o700 });
    const name = `${manifest.id}.json`, path = join(stateRoot, name), stageRoot = join(stateRoot, `${manifest.id}.staging`);
    let state: AdoptionState;
    if (await portableExists(path)) {
      state = await portableReadJson(stateRoot, name, io);
      if (state.manifestSha256 !== boot.manifestSha256 || state.brainId !== manifest.selected.brainId || typeof state.published !== "boolean") throw new Error("Portable adoption intent changed.");
    } else { state = { manifestSha256: boot.manifestSha256, brainId: manifest.selected.brainId, published: false }; await portableWriteJson(path, state, io); }
    const staged = this.dependencies.stagingRepository(join(stageRoot, "brains")); await staged.initialize();
    if (this.dependencies.pluginPortability) staged.configurePluginPortability(this.dependencies.pluginPortability);
    const stagedBrain = staged.brainDirectory(state.brainId);
    const target = this.dependencies.repository.brainDirectory(state.brainId);
    const checkSnapshot = (directory: string) =>
      this.dependencies.repository.assertUnlearningSnapshotAllowed(state.brainId, join(directory, "engine"));
    const checkedPublication = { ...io, beforePublicationCommit: checkSnapshot };
    if (state.outputOwner) {
      await publishPortableDirectory(stagedBrain, target, "brain.json", checkedPublication, async () => undefined, state.outputOwner, state.preparedSha256);
      state.published = true; await portableWriteJson(path, state, this.dependencies.io); return;
    }
    if (!await portableExists(join(stagedBrain, "brain.json"))) {
      if (await portableExists(stagedBrain)) throw new Error("Interrupted portable import has no final identity commit; preserved staging requires review, not duplicate import.");
      equal(await portableFile(boot.root, manifest.selected.bundle.path, io), manifest.selected.bundle);
      const imported = await staged.importBundle(join(boot.root, ...manifest.selected.bundle.path.split("/")), {}, operation);
      if (imported.id !== state.brainId || imported.originChecksum !== manifest.selected.originChecksum) throw new Error("Fresh portable import unexpectedly changed identity or immutable origin.");
    }
    const imported = await staged.get(state.brainId, false);
    if (imported.originChecksum !== manifest.selected.originChecksum || imported.readiness.state !== "ready") throw new Error("Portable import has no complete original identity commit.");
    await checkSnapshot(stagedBrain);
    const fingerprint = await portableTreeSha256(stagedBrain, io);
    if (state.preparedSha256 && state.preparedSha256 !== fingerprint) throw new Error("Prepared portable import changed before publication.");
    state.preparedSha256 = fingerprint; await portableWriteJson(path, state, io);
    if (await portableExists(target)) throw new Error("Portable target appeared before adoption; no identity was overwritten.");
    // Raw-source/connected-state CAS is repository-wide, not always linked into
    // the selected directory. Preserve it before making the identity visible.
    const blobRoot = join(stageRoot, "brains", ".blobs"), destinationBlobs = join(dirname(target), ".blobs");
    await mkdir(destinationBlobs, { recursive: true, mode: 0o700 });
    const destinationInfo = await lstat(destinationBlobs); if (!destinationInfo.isDirectory() || destinationInfo.isSymbolicLink()) throw new Error("Portable shared-blob destination is unsafe.");
    if (await portableExists(blobRoot)) for await (const name of portableFiles(blobRoot)) {
      if (/^[a-f0-9]{64}$/.exec(name)?.[0] !== name) throw new Error("Portable source CAS contains an unexpected file.");
      const descriptor = await portableFile(blobRoot, name, io); if (descriptor.sha256 !== name) throw new Error("Portable source CAS checksum failed.");
      const existing = join(destinationBlobs, name);
      if (await portableExists(existing)) equal(await portableFile(destinationBlobs, name, io), descriptor);
      else {
        try { await link(join(blobRoot, name), existing); }
        catch (error) { if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error; equal(await portableFile(destinationBlobs, name, io), descriptor); }
      }
    }
    operation.signal.throwIfAborted();
    await publishPortableDirectory(stagedBrain, target, "brain.json", checkedPublication, async owner => { state.outputOwner = owner; await portableWriteJson(path, state, io); });
    state.published = true; await portableWriteJson(path, state, this.dependencies.io);
    // Keep immutable cargo and staging evidence; neither can become replay authority.
  }
  async reviewDestination(): Promise<PortableDestinationReview> {
    await this.initialize(); const manifest = this.manifest, destination = this.destination;
    if (this.current.state === "blocked") throw new Error(this.current.error ?? "Portable runtime verification is blocked.");
    if (!manifest || !destination) throw new Error("This is not a portable workspace.");
    if (!destination.completedSteps.includes("adoption-complete")) throw new Error("Prepare the saved portable files before reviewing destination resources.");
    const brain = await this.dependencies.repository.get(manifest.selected.brainId, false), plan = await this.dependencies.planDestination(brain);
    const configSha256 = portableSha256(JSON.stringify(brain.config)), poolBytes = plan.resources.sharedStoragePoolBytes;
    const reviewId = randomUUID(), reviewSha256 = portableSha256(JSON.stringify({ workspaceId: manifest.id, location: destination.locationSha256, brainId: brain.id, configSha256, poolBytes, allowed: plan.allowed }));
    const value: PortableDestinationReview = { reviewId, reviewSha256, workspaceId: manifest.id, brainId: brain.id, plan,
      sourceDriveSelectionsDiscarded: destination.sourceDriveSelectionsDiscarded, copiedExternalAuthorityDormant: true, credentialsTransferred: false };
    this.review = { value, configSha256, poolBytes }; return structuredClone(value);
  }
  async approveDestination(input: PortableDestinationApproval): Promise<PortableWorkspaceStatus> {
    await this.initialize(); const review = this.review, destination = this.destination;
    if (!review || !destination || input.reviewId !== review.value.reviewId || input.reviewSha256 !== review.value.reviewSha256) throw new Error("Review the exact current portable destination first.");
    const brain = await this.dependencies.repository.get(destination.brainId, false);
    if (portableSha256(JSON.stringify(brain.config)) !== review.configSha256) throw new Error("Portable instance settings changed; review the current destination again.");
    const plan = await this.dependencies.planDestination(brain);
    if (!plan.allowed || !review.value.plan.allowed || plan.resources.sharedStoragePoolBytes !== review.poolBytes) throw new Error("The reviewed destination no longer fits; adjust settings or free resources and review again.");
    const boot = this.dependencies.bootstrap;
    if (boot && boot.platform !== "win32") {
      try {
        const { seal } = await this.readMountedRuntime(boot, this.manifest!);
        if (seal.receiptSha256 !== this.mountedRuntime?.receiptSha256 || seal.slot !== this.mountedRuntime?.slot) throw new Error("The running portable runtime changed during review.");
      }
      catch (error) { this.current = { ...this.current, state: "blocked", error: errorMessage(error) }; this.review = undefined; throw error; }
    }
    brain.config.storagePoolBytes = review.poolBytes; await this.dependencies.repository.save(brain);
    this.dependencies.declareReservation(brain.id, review.poolBytes);
    destination.approved = true; destination.approvedPoolBytes = review.poolBytes;
    await portableWriteJson(join(this.dependencies.deviceDataRoot, "portable-destination.json"), destination, this.dependencies.io);
    this.current.state = "ready"; delete this.current.error; if (this.current.reservation) this.current.reservation.admittedPoolBytes = review.poolBytes;
    this.review = undefined; return this.status();
  }
}
