/** Pure SQLite/environment/source fixtures: never launch a worker or brain. */
import { readFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import ts from "typescript";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { managedWorkerMemoryEnvironment } from "../src/main/engineSupervisor";
import { BrainRepository } from "../src/main/brainRepository";
import type { BrainDocument } from "../src/shared/types";

const roots: string[] = [];
const connections: Array<{ close(): void }> = [];
const GIB = 1024 ** 3;

async function fixture() {
  const directory = await mkdtemp(join(tmpdir(), "omni-shared-resource-registry-"));
  roots.push(directory);
  const path = join(directory, "shared-resources.sqlite3");
  const diagnostics: string[] = [];
  const registry = new SharedResourceRegistry(path, (message) => diagnostics.push(message));
  connections.push(registry);
  return { registry, path, diagnostics };
}

afterEach(async () => {
  for (const connection of connections.splice(0)) {
    try { connection.close(); } catch { /* Already closed by a lifetime fixture. */ }
  }
  await Promise.all(roots.splice(0).map((path) => rm(path, { recursive: true, force: true })));
});

describe("main-owned shared resource declarations", () => {
  it("borrows a CUDA training window only for the current Mini RAM epoch and retires it at terminal", async () => {
    const { registry, path } = await fixture(), db = new DatabaseSync(path); connections.push(db);
    const selection = registry.selectActiveRuntime("mini", GIB, GIB);
    const id = "cuda:GPU-00000000-0000-0000-0000-00000000000a";
    const gpu = { deviceId: id, executionDevice: "cuda:0", memoryGroupId: id, ceilingBytes: GIB, sharedWithRam: false };
    registry.prepareMiniCudaTraining(selection, gpu);
    expect(db.prepare("SELECT * FROM active_runtime_devices").all()).toEqual([]);
    const grant = registry.issueMiniCudaTrainingGrant("mini")!;
    expect(db.prepare("SELECT * FROM active_runtime_devices").get()).toMatchObject({ owner: "mini", device_id: id, epoch: selection.epoch });
    expect(() => registry.issueMiniCudaChatGrant(selection, gpu)).toThrow();
    expect(grant.settle("terminal")).toBe(true);
    expect(db.prepare("SELECT * FROM active_runtime_devices").all()).toEqual([]);
    registry.selectActiveRuntime("mini", GIB, GIB);
    expect(registry.issueMiniCudaTrainingGrant("mini")).toBeUndefined();
  });
  it("issues and retires Mini graph and Vulkan projection grants without enabling general device placement", async () => {
    const { registry, path } = await fixture();
    const selection = registry.selectActiveRuntime("mini", GIB, GIB);
    const db = new DatabaseSync(path); connections.push(db);
    for (const id of ["graphnpu:intel:0", "vulkan:1234567890abcdef1234567890abcdef"]) {
      const declaration = { deviceId: id, executionDevice: id, memoryGroupId: "ram:system", ceilingBytes: 128 * 1024 ** 2, sharedWithRam: true };
      expect(() => registry.declareActiveRuntimeDevices(selection, [declaration])).toThrow();
      const grant = registry.issueMiniOptionalProjectionGrant(selection, declaration);
      expect(db.prepare("SELECT execution_device, shared_with_ram FROM active_runtime_devices").get()).toEqual({ execution_device: id, shared_with_ram: 1 });
      expect(grant.settle("not-written")).toBe(true);
      expect(db.prepare("SELECT * FROM active_runtime_devices").all()).toEqual([]);
    }
  });

  it("issues exact main-session accelerator grants without a second unified RAM pool", async () => {
    const { registry, path } = await fixture();
    const selection = registry.selectActiveRuntime("ultra", 32 * GIB, 7 * GIB);
    registry.declareActiveRuntimeDevices(selection, [{ deviceId: "metal:one", executionDevice: "mps",
      memoryGroupId: "ram:system", ceilingBytes: 12 * GIB, sharedWithRam: true }]);
    const db = new DatabaseSync(path); connections.push(db);
    const grant = db.prepare("SELECT * FROM active_runtime_devices").get()!;
    expect(grant).toMatchObject({ owner: "ultra", device_id: "metal:one", execution_device: "mps",
      memory_group_id: "ram:system", ceiling: 7 * GIB, shared_with_ram: 1,
      epoch: selection.epoch, pid: process.pid });
    expect(grant.selection_sha256).toMatch(/^[a-f0-9]{64}$/);
    expect(registry.status().globalRamCeilingBytes).toBe(7 * GIB);
  });

  it("rejects stale or malformed device declarations without erasing a live grant", async () => {
    const { registry, path } = await fixture();
    const previous = registry.selectActiveRuntime("ultra", GIB, 5 * GIB);
    const current = registry.selectActiveRuntime("ultra", GIB, 4 * GIB);
    const declaration = { deviceId: "gpu:one", executionDevice: "cuda:0", memoryGroupId: "gpu:one",
      ceilingBytes: GIB, sharedWithRam: false };
    registry.declareActiveRuntimeDevices(current, [declaration]);
    const db = new DatabaseSync(path); connections.push(db);
    const before = db.prepare("SELECT * FROM active_runtime_devices").all();
    expect(() => registry.declareActiveRuntimeDevices(previous, [declaration])).toThrow(/stale/);
    for (const invalid of [{ ...declaration, sharedWithRam: true }, { ...declaration, ceilingBytes: -1 },
      { ...declaration, executionDevice: "cpu" }, { ...declaration, extra: true }]) {
      expect(() => registry.declareActiveRuntimeDevices(current, [invalid])).toThrow();
      expect(db.prepare("SELECT * FROM active_runtime_devices").all()).toEqual(before);
    }
    expect(() => registry.declareActiveRuntimeDevices(current, [declaration, declaration])).toThrow();
    expect(db.prepare("SELECT * FROM active_runtime_devices").all()).toEqual(before);
  });

  it("restores prior device selection under the new rollback epoch, not an old reusable grant", async () => {
    const { registry, path } = await fixture();
    const first = registry.selectActiveRuntime("ultra", GIB, 5 * GIB);
    const declaration = { deviceId: "gpu:one", executionDevice: "cuda:0", memoryGroupId: "gpu:one",
      ceilingBytes: 3 * GIB, sharedWithRam: false };
    registry.declareActiveRuntimeDevices(first, [declaration]);
    const next = registry.selectActiveRuntime("ultra", GIB, 4 * GIB);
    registry.declareActiveRuntimeDevices(next, [{ ...declaration, ceilingBytes: GIB }]);
    registry.rollbackSelection(next);
    const db = new DatabaseSync(path); connections.push(db);
    const grant = db.prepare("SELECT * FROM active_runtime_devices WHERE owner='ultra'").get()!;
    expect(grant.ceiling).toBe(3 * GIB);
    expect(grant.epoch).toBe(registry.activeRuntimeEpoch("ultra"));
    expect(grant.epoch).not.toBe(first.epoch);
    expect(grant.epoch).not.toBe(next.epoch);
  });

  it("issues rollback provenance only for the exact restored selection, never an unrelated higher epoch", async () => {
    const { registry } = await fixture();
    registry.selectActiveRuntime("reply", GIB, 5 * GIB);
    const selected = registry.selectActiveRuntime("reply", GIB, 6 * GIB);
    expect(() => registry.requireRestoredRuntimeSelection(selected)).toThrow(/registry-issued restored/);
    registry.rollbackSelection(selected);
    expect(registry.requireRestoredRuntimeSelection(selected)).toBe(registry.activeRuntimeEpoch("reply"));
    expect(() => registry.requireRestoredRuntimeSelection({ ...selected })).toThrow(/registry-issued restored/);
    registry.selectActiveRuntime("reply", GIB, 7 * GIB);
    registry.rollbackSelection(selected); // Cannot roll back or adopt that unrelated grant.
    expect(() => registry.requireRestoredRuntimeSelection(selected)).toThrow(/registry-issued restored/);
    expect(registry.status().activeRuntimeBudgets[0]!.budgetBytes).toBe(7 * GIB);
  });

  it("does not delete unrelated storage records when an epoch releases its declaration", async () => {
    const { registry, path } = await fixture();
    const selected = registry.selectActiveRuntime("ultra", GIB, 5 * GIB);
    registry.declareActiveRuntimeDevices(selected, [{ deviceId: "gpu:one", executionDevice: "cuda:0",
      memoryGroupId: "gpu:one", ceilingBytes: GIB, sharedWithRam: false }]);
    const db = new DatabaseSync(path); connections.push(db);
    db.exec("CREATE TABLE fixture_native_storage(bytes INTEGER); INSERT INTO fixture_native_storage VALUES(1234)");
    registry.releaseActiveRuntime("ultra", selected.epoch - 1);
    expect(db.prepare("SELECT COUNT(*) AS n FROM active_runtime_devices").get()!.n).toBe(1);
    registry.releaseActiveRuntime("ultra", selected.epoch);
    expect(db.prepare("SELECT COUNT(*) AS n FROM active_runtime_devices").get()!.n).toBe(0);
    expect(db.prepare("SELECT bytes FROM fixture_native_storage").get()!.bytes).toBe(1234);
  });

  it("single-instance bootstrap retires old device grants together with RAM declarations", async () => {
    const { registry, path } = await fixture();
    const selected = registry.selectActiveRuntime("ultra", GIB, 5 * GIB);
    registry.declareActiveRuntimeDevices(selected, [{ deviceId: "gpu:one", executionDevice: "cuda:0",
      memoryGroupId: "gpu:one", ceilingBytes: GIB, sharedWithRam: false }]);
    registry.close();
    const restarted = new SharedResourceRegistry(path); connections.push(restarted);
    restarted.beginRuntimeSession();
    const db = new DatabaseSync(path); connections.push(db);
    expect(db.prepare("SELECT COUNT(*) AS n FROM active_runtime_devices").get()!.n).toBe(0);
    expect(restarted.status().globalRamCeilingBytes).toBeNull();
  });

  it("registers inactive brains and takes the largest pool instead of summing them", async () => {
    const { registry } = await fixture();
    registry.observeSaved("brain-a", 24 * GIB);
    registry.observeSaved("brain-b", 64 * GIB);
    expect(registry.status()).toMatchObject({
      largestConfiguredPoolBytes: 64 * GIB,
      globalRamCeilingBytes: null,
      pendingDeclarations: 0
    });
    registry.observeSaved("brain-b", 12 * GIB);
    expect(registry.status().largestConfiguredPoolBytes).toBe(24 * GIB);
    registry.observeRemoved("brain-a");
    expect(registry.status().largestConfiguredPoolBytes).toBe(12 * GIB);
  });

  it("persists owner declarations and the exact selected RAM ceiling across restart", async () => {
    const { registry, path } = await fixture();
    registry.selectActiveRuntime("active-brain", 32 * GIB, 7 * GIB);
    registry.observeSaved("inactive-larger-pool", 100 * GIB);
    expect(registry.status().globalRamCeilingBytes).toBe(7 * GIB);
    registry.close();
    const restored = new SharedResourceRegistry(path);
    connections.push(restored);
    expect(restored.status()).toMatchObject({
      largestConfiguredPoolBytes: 100 * GIB,
      globalRamCeilingBytes: 7 * GIB
    });
    restored.selectActiveRuntime("active-brain", 32 * GIB, 4 * GIB);
    expect(restored.status().globalRamCeilingBytes).toBe(4 * GIB);
  });

  it("reconciles crashed app owners without touching worker owners or file usage", async () => {
    const { registry, path } = await fixture();
    const saved = "d105bac6-542e-48f2-b91b-9fbaab7d0c18";
    const removed = "6cc0693d-98a8-4bb1-9183-1a21fba25237";
    registry.observeSaved(saved, 24 * GIB);
    registry.observeSaved(removed, 96 * GIB);
    const db = new DatabaseSync(path);
    connections.push(db);
    db.prepare("INSERT INTO owners VALUES(?,?,?,?,?)").run("stdio:999", 2 * GIB, null, 999, "worker");
    db.exec("CREATE TABLE files(identity TEXT PRIMARY KEY,bytes INTEGER NOT NULL,path TEXT NOT NULL)");
    db.prepare("INSERT INTO files VALUES(?,?,?)").run("held-file", 123, "held-backing");
    registry.reconcileSavedOwners([saved]);
    expect(registry.status().largestConfiguredPoolBytes).toBe(24 * GIB);
    expect(db.prepare("SELECT owner FROM owners ORDER BY owner").all()).toEqual([
      { owner: saved },
      { owner: "stdio:999" }
    ]);
    expect(db.prepare("SELECT * FROM files").all()).toEqual([
      { identity: "held-file", bytes: 123, path: "held-backing" }
    ]);
  });

  it("never credits Python file usage or leases on declaration, removal or RAM selection", async () => {
    const { registry, path } = await fixture();
    const pythonTables = new DatabaseSync(path);
    connections.push(pythonTables);
    pythonTables.exec(`
      CREATE TABLE files(identity TEXT PRIMARY KEY,bytes INTEGER NOT NULL,path TEXT NOT NULL);
      CREATE TABLE leases(token TEXT PRIMARY KEY,owner TEXT NOT NULL,kind TEXT NOT NULL,bytes INTEGER NOT NULL,
        state TEXT NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL,committed INTEGER,identity TEXT,path TEXT,
        held INTEGER NOT NULL DEFAULT 0);
      INSERT INTO policy VALUES('spill_used',123456);
      INSERT INTO files VALUES('fixture-inode',123456,'still-live-backing');
      INSERT INTO leases VALUES('fixture-lease','brain-a','spill',0,'allocated',1,'fixture',NULL,'fixture-inode','still-live-backing',1);
    `);
    const beforeFiles = pythonTables.prepare("SELECT * FROM files").all();
    const beforeLeases = pythonTables.prepare("SELECT * FROM leases").all();
    registry.observeSaved("brain-a", 32 * GIB);
    registry.selectActiveRuntime("brain-a", 32 * GIB, 6 * GIB);
    registry.observeRemoved("brain-a");
    expect(pythonTables.prepare("SELECT * FROM files").all()).toEqual(beforeFiles);
    expect(pythonTables.prepare("SELECT * FROM leases").all()).toEqual(beforeLeases);
    expect(pythonTables.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()?.bytes).toBe(123456);
    expect(registry.status().largestConfiguredPoolBytes).toBe(0);
  });

  it("queues a contended post-save declaration without failing the committed save", async () => {
    const { registry, path, diagnostics } = await fixture();
    const blocker = new DatabaseSync(path);
    connections.push(blocker);
    blocker.exec("BEGIN IMMEDIATE");
    expect(() => registry.observeSaved("committed-brain", 32 * GIB)).not.toThrow();
    expect(registry.status().pendingDeclarations).toBe(1);
    expect(diagnostics.length).toBeGreaterThan(0);
    expect(() => registry.requireSynchronized()).toThrow(/admission paused/i);
    blocker.exec("ROLLBACK");
    registry.requireSynchronized();
    expect(registry.status()).toMatchObject({ largestConfiguredPoolBytes: 32 * GIB, pendingDeclarations: 0 });
    expect(registry.status().lastError).toBeUndefined();
  });

  it("does not silently clear an invalid committed declaration on a healthy DB read", async () => {
    const { registry } = await fixture();
    expect(() => registry.observeSaved("valid-owner", -1)).not.toThrow();
    expect(() => registry.requireSynchronized()).toThrow(/invalid committed owner declaration/i);
    expect(() => registry.requireSynchronized()).toThrow(/invalid committed owner declaration/i);
    expect(registry.status().largestConfiguredPoolBytes).toBe(0);
  });

  it("keeps the latest confirmed removal when an earlier saved declaration is pending", async () => {
    const { registry, path } = await fixture();
    registry.observeSaved("removed-brain", 32 * GIB);
    const blocker = new DatabaseSync(path);
    connections.push(blocker);
    blocker.exec("BEGIN IMMEDIATE");
    registry.observeSaved("removed-brain", 64 * GIB);
    registry.observeRemoved("removed-brain");
    blocker.exec("ROLLBACK");
    registry.requireSynchronized();
    expect(registry.status().largestConfiguredPoolBytes).toBe(0);
  });

  it("rolls back only its own failed selection, never a newer active brain", async () => {
    const { registry } = await fixture();
    const first = registry.selectActiveRuntime("first", 32 * GIB, 4 * GIB);
    const second = registry.selectActiveRuntime("second", 32 * GIB, 6 * GIB);
    registry.rollbackSelection(first);
    expect(registry.status().globalRamCeilingBytes).toBe(6 * GIB);
    registry.rollbackSelection(second);
    expect(registry.status().globalRamCeilingBytes).toBeNull();
  });

  it("restores an absent original RAM policy without touching spill accounting", async () => {
    const { registry } = await fixture();
    const selection = registry.selectActiveRuntime("first", 32 * GIB, 4 * GIB);
    registry.rollbackSelection(selection);
    expect(registry.status().globalRamCeilingBytes).toBeNull();
  });

  it("validates owners and byte declarations before any policy mutation", async () => {
    const { registry } = await fixture();
    registry.selectActiveRuntime("valid", 1, 2);
    for (const bytes of [-1, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1]) {
      expect(() => registry.selectActiveRuntime("valid", 1, bytes)).toThrow(/safe byte count/i);
    }
    expect(() => registry.selectActiveRuntime("invalid/id", 1, 2)).toThrow(/saved brain id/i);
    expect(registry.status().globalRamCeilingBytes).toBe(2);
  });

  it("binds both worker roles to the trusted path, not an inherited environment override", async () => {
    const { path } = await fixture();
    const inherited = { OMNI_SHARED_RESOURCE_LEDGER: "/untrusted.sqlite3", OMNI_MEMORY_OWNER_PID: "1", FIXTURE: "retained" };
    const actual = managedWorkerMemoryEnvironment(inherited, path);
    expect(actual).toMatchObject({ OMNI_SHARED_RESOURCE_LEDGER: path, OMNI_MEMORY_OWNER_PID: String(process.pid), FIXTURE: "retained" });
    expect(inherited.OMNI_SHARED_RESOURCE_LEDGER).toBe("/untrusted.sqlite3");
    expect(managedWorkerMemoryEnvironment(inherited).OMNI_SHARED_RESOURCE_LEDGER).toBeUndefined();
    expect(() => managedWorkerMemoryEnvironment(inherited, "relative.sqlite3")).toThrow(/absolute trusted path/i);
    const supervisor = readFileSync(resolve("src/main/engineSupervisor.ts"), "utf8");
    expect(supervisor.includes("managedWorkerMemoryEnvironment(workerEnvironment, this.options.sharedResourceLedgerPath, this.options.memoryOwnerMode, this.options.memoryOwnerBrainId, this.options.memoryOwnerSession)")).toBe(true);
    expect(supervisor).toMatch(/new EngineSupervisor\(\s*this\.options,\s*"inspection"/u);
  });

  it("does not turn failed post-commit observers into duplicate neural mutations", async () => {
    const report = vi.fn();
    const warning = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    try {
      // Invoke the real repository observer methods unbound. No repository
      // constructor/create/save, brain, neural state or filesystem fixture.
      const scope = Object.create(BrainRepository.prototype) as {
        commitObserver: { saved(): Promise<void>; removed(): Promise<void>; error: typeof report };
        observeCommittedBrain(brain: BrainDocument): Promise<void>;
        observeRemovedBrain(id: string): Promise<void>;
      };
      scope.commitObserver = {
        saved: async () => { throw Error("save observer failure"); },
        removed: async () => { throw Error("remove observer failure"); },
        error: report
      };
      await expect(scope.observeCommittedBrain({ id: "fixture", config: { storagePoolBytes: 3 } } as BrainDocument)).resolves.toBeUndefined();
      await expect(scope.observeRemovedBrain("fixture")).resolves.toBeUndefined();
      expect(report).toHaveBeenCalledTimes(2);
      expect(report.mock.calls[0]?.slice(0, 2)).toEqual(["saved", "fixture"]);
      expect(report.mock.calls[1]?.slice(0, 2)).toEqual(["removed", "fixture"]);
    } finally {
      warning.mockRestore();
    }
  });

  it("wires all current saved declarations and passive startup checks before worker launch", () => {
    const startup = readFileSync(resolve("src/main/index.ts"), "utf8");
    expect(startup).toContain('join(deviceDataRoot, "shared-resources.sqlite3")');
    expect(startup).toContain("sharedResourceLedgerPath: registry.ledgerPath");
    expect(startup).toContain("registry.observeSaved(saved.id, saved.config.storagePoolBytes)");
    expect(startup).toContain("registry.reconcileSavedOwners(savedBrains.map((summary) => summary.id))");
    expect(startup.indexOf("registry.requireSynchronized()")).toBeLessThan(startup.indexOf("engine = new EngineSupervisor"));
    expect(startup).toContain("preflightStart(summary.id, { selectActiveRuntime: false })");
    const repository = readFileSync(resolve("src/main/brainRepository.ts"), "utf8");
    expect(repository).toMatch(/await atomicWrite\(this\.documentPath\(normalized\.id\)[\s\S]*?await this\.observeCommittedBrain\(normalized\)/u);
    const permanentRemoval = repository.slice(repository.indexOf("      await rm(exactPath,"), repository.indexOf("      const reclaimed =", repository.indexOf("      await rm(exactPath,")));
    expect(permanentRemoval).toContain("await this.observeRemovedBrain(id)");
    expect(permanentRemoval).toContain("this.toolPermissionStore.removeIdentity(id)");
    expect(repository).toMatch(/await rename\(source,[^\n]+\);\s*await this\.observeRemovedBrain\(id\)/u);
    expect(repository).toContain("await this.observeCommittedBrain(completed)");
    const registry = readFileSync(resolve("src/main/sharedResourceRegistry.ts"), "utf8");
    // Passive declarations must not mutate disk custody. Other methods now
    // legitimately own RAM escrows and explicit host-output spill lifetimes;
    // banning every lease write anywhere in the class mistakes those for
    // startup/declaration behavior. Their actual custody has separate tests.
    const source = ts.createSourceFile("sharedResourceRegistry.ts", registry, ts.ScriptTarget.Latest, true);
    const owner = source.statements.find(statement => ts.isClassDeclaration(statement) && statement.name?.text === "SharedResourceRegistry") as ts.ClassDeclaration;
    const passive = new Set(["upsertOwner", "flush", "observeSaved", "observeRemoved", "requireSynchronized", "reconcileSavedOwners", "status"]);
    const methods = owner.members.filter((member): member is ts.MethodDeclaration => ts.isMethodDeclaration(member)
      && Boolean(member.name && passive.has(member.name.getText(source))));
    expect(new Set(methods.map(method => method.name.getText(source)))).toEqual(passive);
    expect(methods.map(method => method.getText(source)).join("\n")).not.toMatch(/(?:INSERT|UPDATE|DELETE)\s+(?:OR\s+\w+\s+)?(?:INTO|FROM)?\s*(?:leases|files)\b/iu);
    expect(registry).not.toMatch(/VALUES\s*\(\s*['"]spill_used/iu);
  });

  it("selects the approved RAM ceiling before the first new-brain worker request", () => {
    const source = readFileSync(resolve("src/main/brainService.ts"), "utf8");
    const creation = source.slice(source.indexOf("  async create(\n"), source.indexOf("  async resumeFoundation("));
    expect(creation).toContain("await this.admitRuntimePlan(brain.id, brain.config, memoryPlan)");
    expect(creation.indexOf("this.sharedResources?.requireSynchronized()")).toBeLessThan(
      creation.indexOf("this.repository.create(")
    );
    const admission = source.slice(source.indexOf("  private async admitRuntimePlan("), source.indexOf("  async updateConfig("));
    expect(admission).toContain("plan.resources.systemRamBudgetBytes");
    expect(admission).toContain("this.sharedResources.admitRuntime(");
    expect(creation.indexOf("await this.admitRuntimePlan(")).toBeLessThan(
      creation.indexOf('this.engine.requestStream("create"')
    );
    expect(creation).toContain("rollbackSelection(resourceSelection)");
    const settings = source.slice(source.indexOf("  async updateConfig("), source.indexOf("  async create(\n"));
    expect(settings).toContain("{ ...resolvedConfig, storagePoolBytes: current.config.storagePoolBytes }");
  });
});

describe("measured independent runtime RAM admission", () => {
  const reading = (familyResidentBytes: number, ownerResidentBytes: Record<string, number>) => ({ sampledAtMs: Date.now(), verified: true, familyResidentBytes, ownerResidentBytes });
  const policy = (mode: "auto" | "manual", minimumBudgetBytes = 100, demandBytes = 400) => ({ mode, minimumBudgetBytes, demandBytes,
    physicalCeilingBytes: 1000, availableRamBytes: 900, minimumAdditionalBytes: minimumBudgetBytes });
  it("partitions two Auto owners instead of multiplying a whole-pool maximum", async () => {
    const { registry } = await fixture();
    registry.setRuntimeResidencyCollector(async () => reading(300, { a: 200 }));
    await registry.admitRuntime("a", 10000, 1000, policy("auto", 200));
    expect(registry.status().activeRuntimeBudgets).toEqual([{ brainId: "a", budgetBytes: 900, mode: "auto" }]);
    await registry.admitRuntime("b", 10000, 1000, policy("auto"));
    const status = registry.status();
    expect(status.globalRamCeilingBytes).toBe(1000); expect(status.sharedHostOverheadBytes).toBe(100);
    expect(status.activeRuntimeBudgets).toEqual([{ brainId: "a", budgetBytes: 500, mode: "auto" }, { brainId: "b", budgetBytes: 400, mode: "auto" }]);
    expect(status.largestConfiguredPoolBytes).toBe(10000);
  });
  it("keeps manual caps exact, charges shared overhead once, and rejects physical overcommit atomically", async () => {
    const { registry } = await fixture(); registry.setRuntimeResidencyCollector(async () => reading(400, { manual: 300 }));
    await registry.admitRuntime("manual", 10000, 400, policy("manual"));
    await registry.admitRuntime("auto", 10000, 1000, policy("auto"));
    expect(registry.status().activeRuntimeBudgets).toEqual([{ brainId: "auto", budgetBytes: 500, mode: "auto" }, { brainId: "manual", budgetBytes: 400, mode: "manual" }]);
    const before = registry.status();
    await expect(registry.admitRuntime("too-large", 10000, 600, policy("manual"))).rejects.toThrow(/do not fit together/);
    expect(registry.status()).toEqual(before);
  });
  it("never partitions an Auto owner below its measured footprint or minimum native demand", async () => {
    const { registry } = await fixture(); registry.setRuntimeResidencyCollector(async () => reading(800, { a: 700 }));
    await registry.admitRuntime("a", 10000, 1000, policy("auto"));
    await expect(registry.admitRuntime("b", 10000, 1000, policy("auto", 300))).rejects.toThrow(/do not fit together/);
    expect(registry.status().activeRuntimeBudgets).toEqual([{ brainId: "a", budgetBytes: 900, mode: "auto" }]);
  });
  it("requires fresh verified global/owner measurements and current minimum headroom", async () => {
    const { registry } = await fixture();
    await expect(registry.admitRuntime("a", 10000, 1000, policy("auto"))).rejects.toThrow(/collector/);
    registry.setRuntimeResidencyCollector(async () => ({ ...reading(100, {}), verified: false }));
    await expect(registry.admitRuntime("a", 10000, 1000, policy("auto"))).rejects.toThrow(/current verified/);
    registry.setRuntimeResidencyCollector(async () => reading(100, { a: 200 }));
    await expect(registry.admitRuntime("a", 10000, 1000, policy("auto"))).rejects.toThrow(/exceeds its verified/);
    registry.setRuntimeResidencyCollector(async () => reading(100, {}));
    await expect(registry.admitRuntime("a", 10000, 1000, { ...policy("auto"), availableRamBytes: 20 })).rejects.toThrow(/physical runtime headroom/);
    expect(registry.status().activeRuntimeBudgets).toEqual([]);
  });
  it("rolls back one Auto admission after a sibling rebalance without dropping the sibling", async () => {
    const { registry } = await fixture(); registry.setRuntimeResidencyCollector(async () => reading(100, {}));
    const first = await registry.admitRuntime("a", 10000, 1000, policy("auto"));
    await registry.admitRuntime("b", 10000, 1000, policy("auto")); registry.rollbackSelection(first);
    expect(registry.status().activeRuntimeBudgets).toEqual([{ brainId: "b", budgetBytes: 900, mode: "auto" }]);
    registry.releaseActiveRuntime("b"); expect(registry.status().globalRamCeilingBytes).toBeNull();
  });
  it("does not let an older selection overwrite newer settings for the same owner", async () => {
    const { registry } = await fixture();
    const old = registry.selectActiveRuntime("a", 10000, 400); registry.selectActiveRuntime("a", 10000, 600);
    registry.rollbackSelection(old); expect(registry.status().globalRamCeilingBytes).toBe(600);
  });
  it("releases only the exited admission epoch, never a newer same-brain owner or sibling", async () => {
    const { registry } = await fixture();
    const old = registry.selectActiveRuntime("a", 10000, 400);
    const current = registry.selectActiveRuntime("a", 10000, 600);
    registry.selectActiveRuntime("b", 10000, 300);
    registry.releaseActiveRuntime("a", old.epoch);
    expect(registry.status().globalRamCeilingBytes).toBe(900);
    registry.releaseActiveRuntime("a", current.epoch);
    expect(registry.status().activeRuntimeBudgets).toEqual([{ brainId: "b", budgetBytes: 300, mode: "manual" }]);
  });
  it("retires only old-session RAM declarations at bootstrap, preserving disk owners/accounting", async () => {
    const { registry, path } = await fixture(); registry.selectActiveRuntime("a", 10000, 400);
    expect(() => registry.beginRuntimeSession()).toThrow(/live runtime session/); registry.close();
    const restarted = new SharedResourceRegistry(path); connections.push(restarted); restarted.beginRuntimeSession();
    expect(restarted.status()).toMatchObject({ globalRamCeilingBytes: null, largestConfiguredPoolBytes: 10000, activeRuntimeBudgets: [] });
  });
});
