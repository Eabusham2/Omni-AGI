import { mkdtemp, mkdir, writeFile, readFile, readdir, rename, rm, cp, symlink, lstat, readlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";
import { execFileSync } from "node:child_process";
import { DatabaseSync } from "node:sqlite";
import { createPackage } from "@electron/asar";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { UnlearningSourceFenceStore } from "../src/main/unlearningSourceFenceStore";
import { BrainStorageOperationSession } from "../src/main/brainStorageOperations";
import { calculateDiskSpaceReport } from "../src/main/diskSpace";
import { readPortableBootstrap } from "../src/main/portableBootstrap";
import { PortableWorkspaceService, type PortableWorkspaceDependencies } from "../src/main/portableWorkspaceService";
import { retirePortableWorkspaceAuthority } from "../src/main/portableWorkspaceAuthority";
import { portableFile, portableSha256, portableTreeSha256, publishPortableDirectory, type PortableDirectoryIdentity, type PortableIoHooks } from "../src/main/portableWorkspaceFiles";
import { portableSavedDataReadOwned, withPortableSavedDataRead } from "../src/main/portableWorkspaceReadScope";
import { checkedPortablePresentation, type PortablePresentationSettings } from "../src/shared/portableWorkspace";
import { DEFAULT_CONFIG } from "../src/shared/types";
import type { BrainDocument, ToolRuntimePreferences, WorkingMemoryResourcePlan } from "../src/shared/types";

const roots: string[] = [];
afterEach(async () => { await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true }))); });
const presentation: PortablePresentationSettings = { appearance: { schemaVersion: 1, mode: "dark", palette: "aqua", layout: "glass" },
  workspace: { schemaVersion: 1, arrangement: "focus", notificationsEnabled: true, profiles: [{ id: "work", name: "Work", appearance: { schemaVersion: 1, mode: "light", palette: "graphite", layout: "classic" }, arrangement: "stacked", createdAt: "2026-10-15T12:00:00Z", updatedAt: "2026-10-15T12:00:00Z" }] }, theme: null };
const origin = "a".repeat(64), brainId = "00000000-1111-2222-3333-444444444444";
const disk = () => calculateDiskSpaceReport({ diskTotalBytes: 200 * 1024 ** 3, diskFreeBytes: 150 * 1024 ** 3 });
const io: PortableIoHooks = { admit: bytes => { if (bytes > 16 * 1024 ** 2) throw new Error("Synthetic metadata exceeds fixture RAM budget"); }, checkDisk: async () => disk() };
function pe(arch: "x64" | "arm64"): Buffer { const data = Buffer.alloc(70); data.writeUInt16LE(0x5a4d, 0); data.writeUInt32LE(64, 0x3c); data.writeUInt32LE(0x4550, 64); data.writeUInt16LE(arch === "x64" ? 0x8664 : 0xaa64, 68); return data; }
async function runtime(root: string): Promise<void> {
  await mkdir(join(root, "resources", "engine-runtime"), { recursive: true });
  await writeFile(join(root, "Omni AGI Studio.exe"), pe("arm64")); await writeFile(join(root, "resources", "engine-runtime", "omni-engine.exe"), pe("x64"));
  const asar = Buffer.from("Synthetic non-executable ASAR fixture; no Electron application/model is launched."); await writeFile(join(root, "resources", "app.asar"), asar);
  await writeFile(join(root, "resources", "portable-runtime.json"), JSON.stringify({ format: "omni-portable-runtime", version: 1, portableProtocol: 1, appVersion: "1.1.1", sourceCommit: null,
    platform: "win32", architecture: "arm64", workerArchitecture: "x64", executable: "Omni AGI Studio.exe", appAsar: { path: "resources/app.asar", bytes: asar.length, sha256: portableSha256(asar) } }));
}
interface FakePayload { brain: BrainDocument; history: string; context: string; rawSource: string }
function fakeBrain(): BrainDocument {
  // Host DTO only; deliberately not a valid neural checkpoint/constructed brain.
  return { id: brainId, name: "Synthetic saved continuity", originChecksum: origin, readiness: { state: "ready" },
    config: { storagePoolBytes: 123456, storagePoolMode: "manual", idleCognition: true,
      deviceResources: { version: 1, allocations: [], allowStorageSpill: true, autoIncreaseStorage: false, storageDirectories: ["C:\\source-only-drive"] } },
    messages: [{ role: "human", content: "Synthetic private history retained verbatim" }], toolPermissions: [] } as unknown as BrainDocument;
}
function fakeRepository(root: string, importCalls: { count: number }, onExport?: () => Promise<void>): PortableWorkspaceDependencies["repository"] {
  const directory = (id: string) => join(root, id);
  return {
    initialize: async () => { await mkdir(join(root, ".blobs"), { recursive: true }); }, configurePluginPortability: () => undefined, brainDirectory: directory,
    assertUnlearningSnapshotAllowed: async () => undefined,
    get: async id => JSON.parse(await readFile(join(directory(id), "brain.json"), "utf8")) as BrainDocument,
    save: async brain => { await writeFile(join(directory(brain.id), "brain.json"), JSON.stringify(brain)); return brain; },
    exportBundle: async (id, destination, mode, hooks, guard) => {
      await guard?.(); expect(mode).toBe("private-archive"); await hooks?.checkpoint({ phase: "synthetic-export", label: "No native archive writer in this fake adapter" }); await onExport?.();
      const payload: FakePayload = { brain: JSON.parse(await readFile(join(directory(id), "brain.json"), "utf8")), history: await readFile(join(directory(id), "history.fixture"), "utf8"),
        context: await readFile(join(directory(id), "context.fixture"), "utf8"), rawSource: "Synthetic retained source bytes" };
      if (hooks?.includeRawHistory === false) {
        payload.history = ""; payload.brain.messages = []; payload.brain.originChecksum = "b".repeat(64);
        hooks.onExportOriginChecksum?.(payload.brain.originChecksum);
      }
      await writeFile(destination, JSON.stringify(payload));
    },
    importBundle: async (path, _options, hooks) => {
      importCalls.count++; await hooks?.checkpoint({ phase: "synthetic-import", label: "No neural initialization, inference or native importer in fake adapter" });
      const payload = JSON.parse(await readFile(path, "utf8")) as FakePayload, target = directory(payload.brain.id); await mkdir(target);
      await writeFile(join(target, "history.fixture"), payload.history); await writeFile(join(target, "context.fixture"), payload.context);
      await writeFile(join(root, ".blobs", portableSha256(payload.rawSource)), payload.rawSource);
      await writeFile(join(target, "brain.json"), JSON.stringify(payload.brain)); return payload.brain;
    }
  };
}
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-portable-host-")); roots.push(root);
  const source = join(root, "source"), windows = join(root, "windows"), output = join(root, "portable-output"), host = join(root, "device-host");
  await mkdir(join(source, brainId), { recursive: true }); await mkdir(host); await runtime(windows);
  await writeFile(join(source, brainId, "brain.json"), JSON.stringify(fakeBrain())); await writeFile(join(source, brainId, "history.fixture"), "Full synthetic history, emitted Ponder fixture and completed effect receipt");
  await writeFile(join(source, brainId, "context.fixture"), "Exact synthetic saved cursor and pending progress=3, not neural state");
  const imports = { count: 0 }; let preferences: ToolRuntimePreferences = { approvalTimeoutSeconds: 137 }, fits = true;
  const declared: Array<[string, number]> = [];
  const dependencies: PortableWorkspaceDependencies = { repository: fakeRepository(source, imports), userDataRoot: host, deviceDataRoot: host, io,
    toolsPreferences: () => preferences, setToolsPreferences: async value => { preferences = value; }, assertUnloaded: vi.fn(),
    stagingRepository: path => fakeRepository(path, imports), planDestination: async () => ({ allowed: fits, resources: { sharedStoragePoolBytes: 123456, mandatoryFreeDiskBytes: 20 * 1024 ** 3 } }) as WorkingMemoryResourcePlan,
    declareReservation: (id, bytes) => { declared.push([id, bytes]); },
    retireCopiedAuthority: vi.fn(async (_root, _id, completed, checkpoint) => { if (!completed.includes("synthetic-dormancy")) await checkpoint("synthetic-dormancy"); }) };
  const session = (id: string) => new BrainStorageOperationSession(id, "export", brainId, async () => disk());
  const service = new PortableWorkspaceService(dependencies);
  return { root, source, windows, output, host, imports, dependencies, service, session, declared, preferences: () => preferences, setFits: (value: boolean) => { fits = value; },
    create: (id = "portable-create") => service.create({ brainId, requestId: id, runtimeDirectory: windows, destination: output, presentation }, session(id).hooks),
    destination: async (path = output, localHost = host) => {
      const boot = readPortableBootstrap({ platform: "win32", packaged: true, executablePath: join(path, "Omni AGI Studio.exe"), installedUserDataRoot: localHost })!;
      const repo = fakeRepository(boot.brainRoot, imports); await repo.initialize();
      const deps = { ...dependencies, bootstrap: boot, userDataRoot: boot.userDataRoot, deviceDataRoot: boot.deviceDataRoot, repository: repo };
      return { boot, repo, service: new PortableWorkspaceService(deps), deps };
    } };
}

async function posixRuntime(root: string, platform: "linux" | "darwin", build: { version: string; sourceCommit: string | null } = { version: "1.1.1", sourceCommit: null }) {
  const mac = platform === "darwin", directory = mac ? join(root, "Selected.app") : join(root, "extracted");
  const executable = mac ? "Contents/MacOS/Omni AGI Studio" : "omni-agi-studio";
  const resources = mac ? "Contents/Resources" : "resources";
  const bytes = Buffer.alloc(64);
  if (mac) {
    bytes.writeUInt32LE(0xfeedfacf, 0);
    bytes.writeUInt32LE(0x0100000c, 4);
  } else {
    bytes.set([0x7f, 0x45, 0x4c, 0x46, 2, 1, 1]);
    bytes.writeUInt16LE(62, 18);
  }
  await mkdir(dirname(join(directory, executable)), { recursive: true });
  await mkdir(join(directory, resources, "engine-runtime"), { recursive: true });
  await writeFile(join(directory, executable), bytes, { mode: 0o755 });
  await writeFile(join(directory, resources, "engine-runtime", "omni-engine"), bytes, { mode: 0o755 });
  const asar = Buffer.from("Inert POSIX package fixture");
  await writeFile(join(directory, resources, "app.asar"), asar);
  if (!mac) await mkdir(join(directory, resources, "tools"));
  await writeFile(join(directory, resources, mac ? "portable-runtime.json" : "tools/portable-runtime.json"), JSON.stringify({
    format: "omni-portable-runtime", version: 1, portableProtocol: 1, runtimeLayout: "portable-posix-native-v1",
    appVersion: build.version, sourceCommit: build.sourceCommit, platform, architecture: mac ? "arm64" : "x64", workerArchitecture: mac ? "arm64" : "x64",
    executable, appAsar: { path: `${resources}/app.asar`, bytes: asar.length, sha256: portableSha256(asar) }
  }));
  if (mac) {
    await writeFile(join(directory, "Contents", "Info.plist"), "<plist>Inert fixture</plist>");
    const framework = join(directory, "Contents", "Frameworks", "Electron Framework.framework");
    await mkdir(join(framework, "Versions", "A"), { recursive: true });
    await writeFile(join(framework, "Versions", "A", "Electron Framework"), bytes, { mode: 0o755 });
    await symlink("A", join(framework, "Versions", "Current"));
    await symlink("Versions/Current/Electron Framework", join(framework, "Electron Framework"));
  }
  return { directory, resources };
}

describe("POSIX portable workspace native layout (inert fixtures only)", () => {
  it.runIf(process.platform === "darwin")("uses the exact original or replacement runtime seal at the same boot path across an interrupted exchange", async () => {
    const f = await fixture(), oldPkg = await posixRuntime(f.root, "darwin");
    const previous = await f.service.create({ brainId, requestId: "seal-old", runtimeDirectory: oldPkg.directory,
      destination: f.output, presentation }, f.session("seal-old").hooks);
    const nextPkg = await posixRuntime(join(f.root, "updated-release"), "darwin", { version: "2.1.0", sourceCommit: "e".repeat(40) });
    const nextOutput = join(f.root, "test-next-runtime");
    await f.service.create({ brainId, requestId: "seal-next", runtimeDirectory: nextPkg.directory, destination: nextOutput,
      presentation }, f.session("seal-next").hooks);
    const macApp = "Omni AGI Studio.app", runtimeReceipt = `${macApp}/Contents/Resources/portable-runtime.json`;
    const boot = readPortableBootstrap({ platform: "darwin", packaged: true,
      executablePath: join(f.output, macApp, "Contents/MacOS/Omni AGI Studio"), installedUserDataRoot: f.host })!;
    const repo = fakeRepository(boot.brainRoot, f.imports); await repo.initialize();
    const deps = { ...f.dependencies, bootstrap: boot, repository: repo, userDataRoot: boot.userDataRoot, deviceDataRoot: boot.deviceDataRoot };
    const original = new PortableWorkspaceService(deps);
    await original.prepare({ requestId: "old-adoption" }, f.session("old-adoption").hooks);
    await original.approveDestination(await original.reviewDestination());
    const latest = join(boot.brainRoot, brainId, "context.fixture"); await writeFile(latest, "current saved graph");
    const marker = await readFile(join(f.output, "omni-portable.json"));
    const approval = await readFile(join(boot.deviceDataRoot, "portable-destination.json"));
    const capture = async (root: string) => ({
      slot: null, receiptSha256: portableSha256(await readFile(join(root, runtimeReceipt))),
      runtime: JSON.parse(await readFile(join(root, "portable-workspace.json"), "utf8")).runtime
    });
    const control = join(f.output, ".omni-portable-runtime"); await mkdir(control, { mode: 0o700 });
    const journal = JSON.stringify({ format: "omni-portable-runtime-transition", version: 1,
      workspaceId: previous.workspaceId, manifestSha256: boot.manifestSha256, platform: "darwin",
      previous: await capture(f.output), replacement: { ...await capture(nextOutput), release: {
        appVersion: "2.1.0", sourceCommit: "e".repeat(40), archiveSha256: "f".repeat(64)
      } }
    });
    const journalPath = join(control, "transition.json");
    await writeFile(journalPath, journal, { mode: 0o600 });
    const beforeCommit = new PortableWorkspaceService(deps);
    await beforeCommit.initialize(); expect((await beforeCommit.status()).state).toBe("ready");
    // Independently model the post-exchange crash state. The real native
    // atomic exchange primitive is tested separately from this boot contract.
    await rename(join(f.output, macApp), join(control, "previous.bundle"));
    await rename(join(nextOutput, macApp), join(f.output, macApp));
    await expect(new PortableWorkspaceService(deps).initialize()).rejects.toThrow(/checksum|matching transition/i);
    const authorityPath = join(boot.deviceDataRoot, "portable-runtime-authority.json");
    await writeFile(authorityPath, JSON.stringify({ format: "omni-portable-runtime-authority", version: 1, workspaceId: boot.workspaceId,
      manifestSha256: boot.manifestSha256, locationSha256: boot.locationSha256, transitionSha256s: [portableSha256(journal)] }), { mode: 0o600 });
    await writeFile(journalPath, journal + " ");
    await expect(new PortableWorkspaceService(deps).initialize()).rejects.toThrow(/checksum|matching transition/i);
    await writeFile(journalPath, journal);
    const afterCommit = new PortableWorkspaceService(deps);
    await afterCommit.initialize(); expect((await afterCommit.status()).state).toBe("ready");
    expect(await readFile(join(f.output, "omni-portable.json"))).toEqual(marker);
    expect(await readFile(join(boot.deviceDataRoot, "portable-destination.json"))).toEqual(approval);
    expect(await readFile(latest, "utf8")).toBe("current saved graph");
    await writeFile(join(f.output, macApp, "Contents/MacOS/Omni AGI Studio"), Buffer.alloc(64, 1));
    await expect(new PortableWorkspaceService(deps).initialize()).rejects.toThrow(/runtime|native/i);
  });

  it("publishes a new release seal with the latest saved data without touching the old seal or approval", async () => {
    if (process.platform === "win32") return;
    const f = await fixture(), runtime = await posixRuntime(f.root, "linux");
    const original = await f.service.create({ brainId, requestId: "original-portable", runtimeDirectory: runtime.directory, destination: f.output, presentation }, f.session("original-portable").hooks);
    const boot = readPortableBootstrap({ platform: "linux", packaged: true, executablePath: join(f.output, "omni-agi-studio"), installedUserDataRoot: f.host })!;
    const repo = fakeRepository(boot.brainRoot, f.imports); await repo.initialize();
    const current = new PortableWorkspaceService({ ...f.dependencies, bootstrap: boot, repository: repo, userDataRoot: boot.userDataRoot, deviceDataRoot: boot.deviceDataRoot });
    await current.prepare({ requestId: "prepare-old" }, f.session("prepare-old").hooks);
    await current.approveDestination(await current.reviewDestination());
    const latest = join(boot.brainRoot, brainId, "context.fixture");
    await writeFile(latest, "newer saved continuation, not the source cargo");
    const oldManifest = await readFile(join(boot.root, "portable-workspace.json"));
    const oldApproval = await readFile(join(boot.deviceDataRoot, "portable-destination.json"));
    const sourceCommit = "a".repeat(40), updatedPackage = join(f.root, "verified-update-package");
    const updated = await posixRuntime(updatedPackage, "linux", { version: "2.1.0", sourceCommit });
    const pickerAlias = join(f.root, "picker-alias"); await symlink(f.root, pickerAlias);
    const destination = join(pickerAlias, "updated-portable");
    const hooks = f.session("install-new-copy").hooks;
    const result = await current.create({ brainId, requestId: "install-new-copy", runtimeDirectory: updated.directory, destination, presentation,
      verifiedRuntime: { platform: "linux", architecture: "x64", appVersion: "2.1.0", sourceCommit, archiveSha256: "b".repeat(64) }
    }, { ...hooks, checkpoint: async update => {
      if (update?.phase === "portable-publication") { await rm(pickerAlias); await symlink(boot.root, pickerAlias); }
      await hooks.checkpoint(update);
    } });
    expect(result.workspaceId).not.toBe(original.workspaceId);
    expect(result.destinationReviewRequired).toBe(true);
    expect(await readFile(join(boot.root, "portable-workspace.json"))).toEqual(oldManifest);
    expect(await readFile(join(boot.deviceDataRoot, "portable-destination.json"))).toEqual(oldApproval);
    expect(await readFile(latest, "utf8")).toBe("newer saved continuation, not the source cargo");
    expect(await readdir(boot.root)).not.toContain("updated-portable");
    const installed = readPortableBootstrap({ platform: "linux", packaged: true, executablePath: join(result.destination, "omni-agi-studio"), installedUserDataRoot: f.host })!;
    const installedRepo = fakeRepository(installed.brainRoot, f.imports); await installedRepo.initialize();
    const opened = new PortableWorkspaceService({ ...f.dependencies, bootstrap: installed, repository: installedRepo, userDataRoot: installed.userDataRoot, deviceDataRoot: installed.deviceDataRoot });
    await opened.prepare({ requestId: "prepare-updated" }, f.session("prepare-updated").hooks);
    expect(await opened.status()).toMatchObject({ state: "review-required", brainId });
    expect(await readFile(join(installed.brainRoot, brainId, "context.fixture"), "utf8")).toBe("newer saved continuation, not the source cargo");
  });

  it("refuses an update whose native runtime receipt is for a different release commit", async () => {
    if (process.platform === "win32") return;
    const f = await fixture(), runtime = await posixRuntime(f.root, "linux");
    const request = { brainId, requestId: "wrong-release-commit", runtimeDirectory: runtime.directory,
      destination: f.output, presentation, verifiedRuntime: { platform: "linux" as const, architecture: "x64" as const,
        appVersion: "1.1.1", sourceCommit: "a".repeat(40), archiveSha256: "b".repeat(64) } };
    await expect(f.service.create(request, f.session(request.requestId).hooks)).rejects.toThrow(/verified release/i);
    expect(await readdir(f.root)).not.toContain("portable-output");
  });

  it("never creates a new copy inside the sealed source workspace when its runtime comes from a separate update", async () => {
    if (process.platform === "win32") return;
    const f = await fixture(), runtime = await posixRuntime(f.root, "linux");
    await f.service.create({ brainId, requestId: "initial-portable", runtimeDirectory: runtime.directory, destination: f.output, presentation }, f.session("initial-portable").hooks);
    const boot = readPortableBootstrap({ platform: "linux", packaged: true, executablePath: join(f.output, "omni-agi-studio"), installedUserDataRoot: f.host })!;
    const updater = new PortableWorkspaceService({ ...f.dependencies, bootstrap: boot, deviceDataRoot: boot.deviceDataRoot });
    const alias = join(f.root, "old-workspace-alias"); await symlink(f.output, alias);
    const initial = (await readdir(f.output)).sort();
    await expect(updater.create({ brainId, requestId: "nested-update", runtimeDirectory: runtime.directory,
      destination: join(alias, "new-workspace"), presentation }, f.session("nested-update").hooks)).rejects.toThrow(/outside.*workspace/i);
    expect((await readdir(f.output)).sort()).toEqual(initial);
  });

  it.each(["linux", "darwin"] as const)("publishes runnable %s file modes and holds the exact saved cargo for destination review", async platform => {
    if (process.platform === "win32" || (platform === "darwin" && process.platform !== "darwin")) return;
    const f = await fixture(), runtime = await posixRuntime(f.root, platform);
    const sourceData = platform === "linux" ? join(runtime.directory, "data") : join(f.root, "data");
    await mkdir(sourceData);
    await writeFile(join(sourceData, "integration-secrets.json"), "inert excluded credential fixture");
    const request = { brainId, requestId: "posix-create", runtimeDirectory: runtime.directory, destination: f.output, presentation };
    const created = await f.service.create(request, f.session(request.requestId).hooks);
    expect(await f.service.create(request, f.session(request.requestId).hooks)).toEqual(created);
    expect(await readdir(f.output)).not.toContain("data");
    const executable = platform === "darwin" ? "Omni AGI Studio.app/Contents/MacOS/Omni AGI Studio" : "omni-agi-studio";
    expect((await lstat(join(f.output, executable))).mode & 0o777).toBe(0o755);
    const manifest = JSON.parse(await readFile(join(f.output, "portable-workspace.json"), "utf8"));
    expect(manifest).toMatchObject({ runtime: { platform, executable }, reservation: { shippedPaddingBytes: 0 } });
    if (platform === "darwin") {
      const bundle = join(f.output, "Omni AGI Studio.app");
      expect(await readdir(bundle)).toEqual(["Contents"]);
      expect(await readlink(join(bundle, "Contents", "Frameworks", "Electron Framework.framework", "Electron Framework"))).toBe("Versions/Current/Electron Framework");
    }
    const boot = readPortableBootstrap({ platform, packaged: true, executablePath: join(f.output, executable), installedUserDataRoot: f.host })!;
    expect(boot.userDataRoot).toBe(join(boot.root, "data"));
    expect(boot.deviceDataRoot).not.toContain(boot.root);
    const repo = fakeRepository(boot.brainRoot, f.imports);
    await repo.initialize();
    const destination = new PortableWorkspaceService({ ...f.dependencies, bootstrap: boot, repository: repo, userDataRoot: boot.userDataRoot, deviceDataRoot: boot.deviceDataRoot });
    await destination.initialize();
    expect(await destination.status()).toMatchObject({ state: "preparation-required", brainId });
    expect(f.imports.count).toBe(0);
    expect(() => destination.assertRuntimeAllowed()).toThrow();
    await destination.prepare({ requestId: "posix-prepare" }, f.session("posix-prepare").hooks);
    expect(await readFile(join(boot.brainRoot, brainId, "context.fixture"), "utf8")).toContain("pending progress=3");
    const review = await destination.reviewDestination();
    expect(review).toMatchObject({ copiedExternalAuthorityDormant: true, credentialsTransferred: false });
    await destination.approveDestination(review);
    expect(() => destination.assertRuntimeAllowed()).not.toThrow();
  });

  it("rejects runtime symlinks to outside the selected application before publishing", async () => {
    if (process.platform !== "darwin") return;
    const f = await fixture(), runtime = await posixRuntime(f.root, "darwin");
    const link = join(runtime.directory, "Contents", "Frameworks", "escaping");
    await symlink("../../../../source", link);
    await expect(f.service.create({ brainId, requestId: "escaping", runtimeDirectory: runtime.directory, destination: f.output, presentation }, f.session("escaping").hooks)).rejects.toThrow(/escap|relative/i);
    expect(await readdir(f.root)).not.toContain("portable-output");
  });

  it("refuses a Linux runtime link into excluded data even when the source target exists", async () => {
    if (process.platform === "win32") return;
    const f = await fixture(), runtime = await posixRuntime(f.root, "linux");
    await mkdir(join(runtime.directory, "data"));
    await writeFile(join(runtime.directory, "data", "private.fixture"), "Device-private inert fixture");
    await symlink("../../data/private.fixture", join(runtime.directory, "resources", "engine-runtime", "forbidden.so"));
    await expect(f.service.create({ brainId, requestId: "link-excluded", runtimeDirectory: runtime.directory, destination: f.output, presentation }, f.session("link-excluded").hooks)).rejects.toThrow(/outside the copied runtime inventory/);
    expect(await readdir(f.root)).not.toContain("portable-output");
  });

  it.runIf(process.platform === "darwin")("preserves native bundle metadata without changing the source app", async () => {
    const f = await fixture(), runtime = await posixRuntime(f.root, "darwin");
    const attribute = "com.omniagi.portable-test";
    execFileSync("/usr/bin/xattr", ["-w", attribute, "inert bundle metadata", runtime.directory]);
    await f.service.create({ brainId, requestId: "mac-metadata", runtimeDirectory: runtime.directory, destination: f.output, presentation }, f.session("mac-metadata").hooks);
    const copied = join(f.output, "Omni AGI Studio.app");
    expect(execFileSync("/usr/bin/xattr", ["-p", attribute, copied], { encoding: "utf8" }).trim()).toBe("inert bundle metadata");
    expect(await readdir(runtime.directory)).toEqual(["Contents"]);
  });

  it("blocks a POSIX workspace before adoption if a shipped worker no longer matches the native receipt", async () => {
    if (process.platform === "win32") return;
    const f = await fixture(), runtime = await posixRuntime(f.root, "linux");
    await f.service.create({ brainId, requestId: "worker-changed", runtimeDirectory: runtime.directory, destination: f.output, presentation }, f.session("worker-changed").hooks);
    const worker = join(f.output, "resources", "engine-runtime", "omni-engine");
    const bytes = await readFile(worker);
    bytes.writeUInt16LE(183, 18);
    await writeFile(worker, bytes);
    const boot = readPortableBootstrap({ platform: "linux", packaged: true, executablePath: join(f.output, "omni-agi-studio"), installedUserDataRoot: f.host });
    expect(boot).toBeDefined();
    const destination = new PortableWorkspaceService({ ...f.dependencies, bootstrap: boot, deviceDataRoot: boot!.deviceDataRoot });
    await expect(destination.initialize()).rejects.toThrow(/architecture|checksum/);
    expect(await destination.status()).toMatchObject({ state: "blocked" });
    expect(f.imports.count).toBe(0);
  });

  it.each(["startup", "approval"] as const)("blocks same-architecture runtime substitution at %s", async phase => {
    if (process.platform === "win32") return;
    const f = await fixture(), runtime = await posixRuntime(f.root, "linux");
    const sidecar = join(runtime.directory, runtime.resources, "engine-runtime", "native-sidecar.so");
    await writeFile(sidecar, "original fixture");
    await f.service.create({ brainId, requestId: "same-architecture", runtimeDirectory: runtime.directory, destination: f.output, presentation }, f.session("same-architecture").hooks);
    const boot = readPortableBootstrap({ platform: "linux", packaged: true, executablePath: join(f.output, "omni-agi-studio"), installedUserDataRoot: f.host })!;
    const repo = fakeRepository(boot.brainRoot, f.imports); await repo.initialize();
    const service = new PortableWorkspaceService({ ...f.dependencies, bootstrap: boot, repository: repo, userDataRoot: boot.userDataRoot, deviceDataRoot: boot.deviceDataRoot });
    let review;
    if (phase === "approval") {
      await service.initialize();
      await service.prepare({ requestId: "posix-prepare" }, f.session("posix-prepare").hooks);
      review = await service.reviewDestination();
    }
    await writeFile(join(f.output, "resources", "engine-runtime", "native-sidecar.so"), "modified fixture");
    await expect(review ? service.approveDestination(review) : service.initialize()).rejects.toThrow(/checksum.*native-sidecar/);
    expect(() => service.assertRuntimeAllowed()).toThrow(/checksum/);
  });
});

describe("Windows portable workspace source contract (tiny fake files; no model/package execution)", () => {
  it("binds both pending and persisted creation receipts to the history choice, defaulting to a complete copy", async () => {
    const f = await fixture(), hooks = f.session("history-choice").hooks;
    const request = { brainId, requestId: "history-choice", runtimeDirectory: f.windows, destination: f.output, presentation };
    const full = f.service.create(request, hooks);
    await expect(f.service.create(request, { ...hooks, includeRawHistory: false })).rejects.toThrow(/operands/);
    const created = await full;
    const restarted = new PortableWorkspaceService(f.dependencies);
    await expect(restarted.create(request, { ...hooks, includeRawHistory: true })).resolves.toEqual(created);
    await expect(restarted.create(request, { ...hooks, includeRawHistory: false })).rejects.toThrow(/operands/);
    await expect(restarted.create(request, { ...hooks, includeRawHistory: "false" as unknown as boolean })).rejects.toThrow(/history/i);
  });
  it("prepares a history-free copy against its exported origin while leaving the original unchanged", async () => {
    const f = await fixture(), before = await readFile(join(f.source, brainId, "brain.json"));
    const request = { brainId, requestId: "omit-history", runtimeDirectory: f.windows, destination: f.output, presentation };
    await f.service.create(request, { ...f.session(request.requestId).hooks, includeRawHistory: false });
    const manifest = JSON.parse(await readFile(join(f.output, "portable-workspace.json"), "utf8"));
    expect(manifest.selected.originChecksum).toBe("b".repeat(64));
    const dest = await f.destination();
    await dest.service.prepare({ requestId: "prepare" }, f.session("prepare").hooks);
    expect(await dest.repo.get(brainId)).toMatchObject({ messages: [], originChecksum: "b".repeat(64) });
    expect(await readFile(join(f.source, brainId, "brain.json"))).toEqual(before);
    await expect(f.service.create(request, f.session(request.requestId).hooks)).rejects.toThrow(/operands/);
  });
  it("refuses to publish a history-free copy if the exporter did not report the projected origin", async () => {
    const f = await fixture(), originalExport = f.dependencies.repository.exportBundle;
    f.dependencies.repository.exportBundle = (id, path, mode, hooks, guard) =>
      originalExport(id, path, mode, hooks && { ...hooks, onExportOriginChecksum: undefined }, guard);
    const request = { brainId, requestId: "unknown-origin", runtimeDirectory: f.windows, destination: f.output, presentation };
    await expect(f.service.create(request, { ...f.session(request.requestId).hooks, includeRawHistory: false })).rejects.toThrow(/origin/i);
    expect(await readdir(f.root)).not.toContain("portable-output");
  });
  it("copies the chosen runtime, complete synthetic selected archive and typed settings without private runtime data, padding or old device grants", async () => {
    const f = await fixture(); await mkdir(join(f.windows, "data")); await writeFile(join(f.windows, "data", "integration-secrets.json"), "dummy excluded fixture, not a real key");
    const original = await readFile(join(f.source, brainId, "context.fixture")); const result = await f.create();
    expect(result).toMatchObject({ brainId, destinationReviewRequired: true }); expect(await readdir(f.output)).not.toContain("data");
    const settings = JSON.parse(await readFile(join(f.output, "portable", "settings.json"), "utf8")); expect(settings).toEqual({ version: 1, tools: { approvalTimeoutSeconds: 137 }, presentation });
    const manifest = JSON.parse(await readFile(join(f.output, "portable-workspace.json"), "utf8"));
    expect(manifest).toMatchObject({ runtime: { architecture: "arm64", workerArchitecture: "x64" }, reservation: { shippedPaddingBytes: 0, requestedPoolBytes: 123456 }, savedContent: "unsanitized-private-archive" });
    expect(result.bytes).toBeLessThan(20000); expect(await readFile(join(f.source, brainId, "context.fixture"))).toEqual(original);
    expect(await f.create()).toEqual(result); // Lost final ACK returns the same folder, never another export.
  });
  it("metadata-only bootstrap holds admission; explicit cancellable preparation preserves history/context/CAS and original identity, with reviewed destination pool", async () => {
    const f = await fixture(); await f.create(); const dest = await f.destination(); await dest.service.initialize();
    expect(await dest.service.status()).toMatchObject({ state: "preparation-required", brainId }); expect(f.imports.count).toBe(0);
    expect(() => dest.service.assertRuntimeAllowed()).toThrow("review");
    const session = f.session("portable-prepare"); await dest.service.prepare({ requestId: "portable-prepare" }, session.hooks);
    expect(await dest.service.status()).toMatchObject({ state: "review-required", reservation: { allocatedPaddingBytes: 0 } }); expect(f.imports.count).toBe(1);
    expect(await readFile(join(dest.boot.brainRoot, brainId, "history.fixture"), "utf8")).toContain("completed effect receipt");
    expect(await readFile(join(dest.boot.brainRoot, brainId, "context.fixture"), "utf8")).toContain("pending progress=3");
    expect(await readFile(join(dest.boot.brainRoot, ".blobs", portableSha256("Synthetic retained source bytes")), "utf8")).toBe("Synthetic retained source bytes");
    const current = await dest.repo.get(brainId); expect(current.config.deviceResources?.storageDirectories).toEqual([]); expect(current.config.idleCognition).toBe(false);
    const review = await dest.service.reviewDestination(); expect(review).toMatchObject({ copiedExternalAuthorityDormant: true, credentialsTransferred: false, sourceDriveSelectionsDiscarded: true });
    await dest.service.approveDestination(review); expect(() => dest.service.assertRuntimeAllowed()).not.toThrow(); expect(f.declared).toContainEqual([brainId, 123456]);
    const restarted = new PortableWorkspaceService(dest.deps); await restarted.initialize(); await restarted.prepare({ requestId: "after-ack" }, f.session("after-ack").hooks);
    expect(f.imports.count).toBe(1); expect(await restarted.status()).toMatchObject({ state: "ready" });
  });
  it("moving an already used folder preserves newer saved content, requires fresh destination review and never reimports stale cargo", async () => {
    const f = await fixture(); await f.create(); const first = await f.destination(); await first.service.initialize(); await first.service.prepare({ requestId: "first" }, f.session("first").hooks);
    await first.service.approveDestination(await first.service.reviewDestination());
    await writeFile(join(first.boot.brainRoot, brainId, "context.fixture"), "Newer exact synthetic context, progress=9"); await writeFile(join(first.boot.brainRoot, brainId, "history.fixture"), "Newer private history after portable use");
    const moved = join(f.root, "relocated"); await cp(f.output, moved, { recursive: true }); const second = await f.destination(moved, join(f.root, "different-host")); await second.service.initialize();
    expect(second.boot.deviceDataRoot.startsWith(moved)).toBe(false); expect(await second.service.status()).toMatchObject({ state: "preparation-required" });
    await second.service.prepare({ requestId: "moved" }, f.session("moved").hooks);
    expect(f.imports.count).toBe(1); expect(await readFile(join(second.boot.brainRoot, brainId, "context.fixture"), "utf8")).toContain("progress=9");
    expect(await readFile(join(second.boot.brainRoot, brainId, "history.fixture"), "utf8")).toBe("Newer private history after portable use"); expect(() => second.service.assertRuntimeAllowed()).toThrow();
  });
  it("Stop removes only the exact incomplete created folder and retains a non-replayable cancellation receipt", async () => {
    const f = await fixture(), control = new AbortController(); let checks = 0;
    const session = f.session("cancelled"); const hooks = { ...session.hooks, signal: control.signal, checkpoint: async () => { if (++checks === 2) control.abort(new Error("Explicit fixture Stop")); control.signal.throwIfAborted(); } };
    await expect(f.service.create({ brainId, requestId: "cancelled", runtimeDirectory: f.windows, destination: f.output, presentation }, hooks)).rejects.toThrow("Explicit fixture Stop");
    expect(await readdir(f.root)).not.toContain("portable-output"); expect((await readdir(f.root)).filter(name => name.startsWith(".omni-portable-"))).toEqual([]);
    await expect(f.service.create({ brainId, requestId: "cancelled", runtimeDirectory: f.windows, destination: f.output, presentation }, f.session("other").hooks)).rejects.toThrow();
    expect(await readFile(join(f.source, brainId, "history.fixture"), "utf8")).toContain("Full synthetic history");
  });
  it("requires the actual portable-aware runtime receipt and rejects changed ASAR, raw settings/keys and stale resource reviews", async () => {
    const f = await fixture(); expect(() => checkedPortablePresentation({ ...presentation, apiKey: "dummy" })).toThrow("unsupported fields");
    await writeFile(join(f.windows, "resources", "app.asar"), "changed package bytes"); await expect(f.create()).rejects.toThrow("checksum");
    await runtime(f.windows); await f.create("corrected-runtime"); const dest = await f.destination(); await dest.service.initialize(); await dest.service.prepare({ requestId: "prepare" }, f.session("prepare").hooks);
    const review = await dest.service.reviewDestination(); f.setFits(false); await expect(dest.service.approveDestination(review)).rejects.toThrow("no longer fits"); expect(() => dest.service.assertRuntimeAllowed()).toThrow();
  });
  it("streamed payload reads reject links and after-open replacements rather than publish another source", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-portable-fd-")); roots.push(root); await mkdir(join(root, "source")); await mkdir(join(root, "output"));
    await writeFile(join(root, "outside.fixture"), "private synthetic fixture"); await symlink(join(root, "outside.fixture"), join(root, "source", "linked"));
    await expect(portableFile(join(root, "source"), "linked", io)).rejects.toThrow();
    await writeFile(join(root, "source", "payload"), Buffer.alloc(128000, 1)); let replaced = false;
    await expect(portableFile(join(root, "source"), "payload", { ...io, checkDisk: async () => {
      if (!replaced) { replaced = true; await rm(join(root, "source", "payload")); await writeFile(join(root, "source", "payload"), Buffer.alloc(128000, 2)); } return disk();
    } }, join(root, "output", "payload"))).rejects.toThrow("changed");
  });
  it("new device policy storage never bootstraps copied Full permissions and ordinary installer constructors remain unchanged", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-portable-policy-")); roots.push(root); const data = join(root, "data"), device = join(root, "device");
    const repository = new BrainRepository(data, undefined, { toolPermissionRoot: device, bootstrapToolPermissions: false }); await repository.initialize(); await mkdir(repository.brainDirectory(brainId));
    await writeFile(join(repository.brainDirectory(brainId), "brain.json"), "{}");
    const snapshot = await repository.toolPermissionSnapshot(brainId, [{ toolId: "system.shell", label: "Synthetic copied Full", level: "full", updatedAt: "2026-10-15T12:00:00Z" }]);
    expect(snapshot.records.find(row => row.toolId === "system.shell")?.level).not.toBe("full"); expect(await readdir(data)).not.toContain(".host-policy"); expect(await readdir(device)).toContain(".host-policy");
  });
  it("existing host dormancy adapters pause pending learning without altering saved synthetic context or replaying any action", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-portable-dormant-")); roots.push(root); await mkdir(join(root, "learning")); const context = Buffer.from("Synthetic retained cursor, not an actual native checkpoint"); await writeFile(join(root, "context.fixture"), context);
    const database = new DatabaseSync(join(root, "learning", "tasks.sqlite3")); database.exec("CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT); CREATE TABLE tasks(id TEXT PRIMARY KEY,body TEXT); CREATE TABLE sources(task_id TEXT,id TEXT,body TEXT);");
    database.prepare("INSERT INTO meta VALUES('brainId',?)").run(brainId); database.prepare("INSERT INTO tasks VALUES(?,?)").run("pending", JSON.stringify({ id: "pending", brainId, state: "running", cursor: 3 })); database.prepare("INSERT INTO sources VALUES(?,?,?)").run("pending", "source", JSON.stringify({ state: "running", traversed: 3 })); database.close();
    const completed: string[] = []; await retirePortableWorkspaceAuthority(root, brainId, completed, async step => { completed.push(step); });
    const check = new DatabaseSync(join(root, "learning", "tasks.sqlite3")); try { expect(JSON.parse(String(check.prepare("SELECT body FROM tasks").get()?.body))).toMatchObject({ state: "paused", cursor: 3 }); expect(JSON.parse(String(check.prepare("SELECT body FROM sources").get()?.body))).toMatchObject({ state: "paused", traversed: 3 }); } finally { check.close(); }
    expect(await readFile(join(root, "context.fixture"))).toEqual(context); expect(completed).toContain("clock");
  });
  it("the afterPack receipt hashes actual tiny synthetic packaged files and records emulated worker architecture, never an execution claim", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-portable-hook-")); roots.push(root); await runtime(root); await rm(join(root, "resources", "portable-runtime.json"));
    const contents = join(root, "synthetic-asar-source"); await mkdir(join(contents, "out", "main"), { recursive: true });
    await writeFile(join(contents, "package.json"), JSON.stringify({ main: "out/main/index.js", version: "1.1.1" }));
    await writeFile(join(contents, "out", "main", "index.js"), '/* Synthetic inert file, never executed: omni-portable-launcher omni-portable-workspace portable-destination.json portable-adoption */');
    await createPackage(contents, join(root, "resources", "app.asar"));
    const path = pathToFileURL(join(process.cwd(), "scripts", "portable-runtime-receipt.mjs")).href;
    const writer = await import(path) as { writeWindowsPortableRuntimeReceipt(input: { directory: string; architecture: string; version: string }): Promise<Record<string, unknown>> };
    const receipt = await writer.writeWindowsPortableRuntimeReceipt({ directory: root, architecture: "arm64", version: "1.1.1" });
    expect(receipt).toMatchObject({ portableProtocol: 1, architecture: "arm64", workerArchitecture: "x64", sourceCommit: null }); expect(Object.keys(receipt)).not.toContain("brainTested");
    expect(readPortableBootstrap({ platform: "darwin", packaged: true, executablePath: join(root, "Omni AGI Studio.exe"), installedUserDataRoot: join(root, "host") })).toBeUndefined();
  });
  it("recovers publication-before-ACK from exact prepared hashes without repeating even the synthetic import", async () => {
    const f = await fixture(); await f.create(); const dest = await f.destination(); let injected = false;
    const dependencies = { ...dest.deps, io: { ...io, checkDisk: async (path: string) => {
      if (!injected && path.includes("portable-adoption") && await readFile(join(dest.boot.brainRoot, brainId, "brain.json")).then(() => true, () => false)) { injected = true; throw new Error("Synthetic lost adoption ACK"); }
      return disk();
    } } };
    const first = new PortableWorkspaceService(dependencies); await first.initialize();
    await expect(first.prepare({ requestId: "lost-ack" }, f.session("lost-ack").hooks)).rejects.toThrow("lost adoption ACK"); expect(f.imports.count).toBe(1);
    const resumed = new PortableWorkspaceService(dependencies); await resumed.initialize(); await resumed.prepare({ requestId: "recover-ack" }, f.session("recover-ack").hooks);
    expect(f.imports.count).toBe(1); expect(await resumed.status()).toMatchObject({ state: "review-required", brainId });
  });
  it("rechecks the known forgetting policy before resuming the exact portable identity publication", async () => {
    const f = await fixture(); await f.create(); const dest = await f.destination();
    const policy = new UnlearningSourceFenceStore(join(dest.boot.deviceDataRoot, ".host-policy", "unlearning-source-fences"));
    const guarded = new BrainRepository(dest.boot.brainRoot); guarded.setUnlearningSourceFenceStore(policy);
    const metadata = JSON.stringify({ brain_id: brainId, config: { hardware_tier: "personal" } });
    const deps = { ...dest.deps, repository: { ...dest.repo,
      assertUnlearningSnapshotAllowed: guarded.assertUnlearningSnapshotAllowed.bind(guarded) },
      stagingRepository: (root: string) => {
        const staged = dest.deps.stagingRepository(root);
        return { ...staged, importBundle: async (...args: Parameters<typeof staged.importBundle>) => {
          const brain = await staged.importBundle(...args), engine = join(staged.brainDirectory(brain.id), "engine");
          await mkdir(engine); await writeFile(join(engine, "brain.json"), metadata);
          return brain;
        } };
      } };
    const first = new PortableWorkspaceService(deps), target = dest.repo.brainDirectory(brainId);
    const session = f.session("split-before-policy"), hooks = { ...session.hooks, checkpoint: async (update?: Parameters<typeof session.hooks.checkpoint>[0]) => {
      if (!update && await lstat(join(target, "engine", "brain.json")).then(() => true, () => false))
        throw new Error("Synthetic interruption after engine transfer");
      await session.hooks.checkpoint(update);
    } };
    await expect(first.prepare({ requestId: "split-before-policy" }, hooks)).rejects.toThrow("after engine transfer");
    expect(await readFile(join(target, "engine", "brain.json"), "utf8")).toBe(metadata);
    await expect(lstat(join(target, "brain.json"))).rejects.toMatchObject({ code: "ENOENT" });

    const begun = await policy.begin(brainId, "new-forgetting-boundary");
    const committing = await policy.commitSelection(begun, [], {}, { chatConsent: "accepted", unknownReplayState: "none" });
    await policy.markHostClean(committing); await policy.markNativeClean(committing);
    const resumed = new PortableWorkspaceService(deps);
    await expect(resumed.prepare({ requestId: "resume-after-policy" }, f.session("resume-after-policy").hooks)).rejects.toThrow(/predates current forgetting/i);
    expect(await resumed.status()).toMatchObject({ state: "preparation-required" });
    await expect(lstat(join(target, "brain.json"))).rejects.toMatchObject({ code: "ENOENT" });
    expect(await readFile(join(target, "engine", "brain.json"), "utf8")).toBe(metadata);
    expect(f.imports.count).toBe(1);
  });
  it("real host-only get/save stay behind the private adoption read scope and cannot bootstrap copied Full grants", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-portable-read-policy-")); roots.push(root);
    const data = join(root, "data"), device = join(root, "device"), policyId = "portable-host-policy-only";
    const repository = new BrainRepository(data, undefined, { toolPermissionRoot: device, bootstrapToolPermissions: false,
      beforeSavedDataAccess: () => { if (!portableSavedDataReadOwned()) throw new Error("Exact portable adoption is not ready"); } });
    await repository.initialize(); await mkdir(repository.brainDirectory(policyId));
    // Host projection only: no engine/origin/checkpoint, create(), native Load or model exists in this fixture.
    const copied = { releaseFormat: "stable-1.0", id: policyId, name: "Inert policy projection", config: { ...DEFAULT_CONFIG },
      toolPermissions: [{ toolId: "system.shell", label: "Copied Full", level: "full", updatedAt: "2026-10-15T12:00:00Z" }] };
    const path = join(repository.brainDirectory(policyId), "brain.json"), raw = JSON.stringify(copied); await writeFile(path, raw);
    await expect(repository.get(policyId)).rejects.toThrow("adoption is not ready");
    expect(await readFile(path, "utf8")).toBe(raw); expect(await readdir(repository.brainDirectory(policyId))).toEqual(["brain.json"]);
    const admitted = await withPortableSavedDataRead(async () => {
      const brain = await repository.get(policyId); expect(Array.isArray(brain.toolPermissions)).toBe(true);
      expect(brain.toolPermissions!.find(row => row.toolId === "system.shell")?.level).not.toBe("full");
      brain.toolPermissions = copied.toolPermissions as BrainDocument["toolPermissions"];
      return repository.save(brain);
    });
    expect(Array.isArray(admitted.toolPermissions)).toBe(true);
    expect(admitted.toolPermissions!.find(row => row.toolId === "system.shell")?.level).not.toBe("full");
    await expect(repository.get(policyId)).rejects.toThrow("adoption is not ready");
    await expect(repository.save(admitted)).rejects.toThrow("adoption is not ready");
    expect(await readdir(device)).toContain(".host-policy"); expect(await readdir(data)).not.toContain(".host-policy");
  });
  it("publication refuses an existing directory and resumes only its exact split prepared tree with the commit file last", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-portable-publish-")); roots.push(root);
    const stage = join(root, "stage"), destination = join(root, "destination"), occupied = join(root, "occupied");
    await mkdir(stage); await mkdir(occupied); await writeFile(join(stage, "a.fixture"), "Exact first payload"); await writeFile(join(stage, "brain.json"), "Exact commit marker");
    const prepared = await portableTreeSha256(stage, io);
    await expect(publishPortableDirectory(stage, occupied, "brain.json", io, async () => undefined)).rejects.toMatchObject({ code: "EEXIST" });
    expect(await readdir(occupied)).toEqual([]);
    let owner: PortableDirectoryIdentity | undefined, checkpoints = 0;
    await expect(publishPortableDirectory(stage, destination, "brain.json", { ...io, checkpoint: async () => {
      if (++checkpoints === 2) throw new Error("Interrupted after one file, before visible commit");
    } }, async value => { owner = value; })).rejects.toThrow("before visible commit");
    expect(await readdir(destination)).toEqual(["a.fixture"]); expect(await readdir(stage)).toEqual(["brain.json"]);
    if (!owner) throw new Error("Expected exact persisted publication directory identity");
    await publishPortableDirectory(stage, destination, "brain.json", io, async () => { throw new Error("Owner must not be rebound"); }, owner, prepared);
    expect(await portableTreeSha256(destination, io)).toBe(prepared); expect(await readdir(stage)).toEqual([]);
  });
});
