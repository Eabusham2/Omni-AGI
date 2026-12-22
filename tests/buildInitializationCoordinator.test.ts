import { EventEmitter } from "node:events";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService, RuntimeJobManager } from "../src/main/brainService";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import catalog from "../tools/catalog.json";
import { initialCapabilityCurriculumPacks } from "../src/main/initialCapabilityCurriculum";
import { initialBakedMaterialInventory } from "../src/main/initialLearningMaterialInventory";
import { validateNativeWeightPatch } from "../src/shared/weightSpace";
import {
  BuildInitializationPlanStore,
  type InitialFoundationPlan
} from "../src/main/buildInitializationPlan";
import {
  BuildInitializationCoordinator,
  type InitialLearningProgress
} from "../src/main/buildInitializationCoordinator";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { initializationRecoveryPresentation } from "../src/renderer/src/initializationRecoveryPresentation";
import {
  DEFAULT_CONFIG,
  type BrainDocument,
  type CreateBrainRequest,
  type DatasetManifest
} from "../src/shared/types";

const foundation: InitialFoundationPlan = {
  hardwareTier: "micro",
  modalities: [],
  origin: "ground-up",
};

it.each(["ternary", "mini", "connected-mini"] as const)("includes current action lessons in Build's material inventory (%s)", format => {
  const packs = initialCapabilityCurriculumPacks(format);
  const inventory = initialBakedMaterialInventory(format).filter(x => x.kind === "capability-pack");
  expect(inventory.map(x => [x.id, x.records])).toEqual(packs.map(p => [p.id, p.records.length]));
  const rows = packs.flatMap(p => p.records);
  const spawns = rows.filter(r => r.toolId === "agent.fork" && r.action === "spawn");
  expect(spawns.every(r => r.kind === "agent")).toBe(true);
  expect(spawns.map(r => [r.arguments.backend ?? "native", r.arguments.contextPolicy ?? "none"])).toEqual([
    ["native", "none"], ["helper", "none"], ["helper", "rolling"], ["helper", "truncate-middle"]
  ]);
  for (const id of ["agent.fork", "brain.substrate", "brain.weights", "studio.tools", "data.distill-local"]) {
    const covered = new Set(rows.filter(r => r.toolId === id).map(r => r.action));
    // agent.fork/start is already taught by the frozen native origin.
    const expected = Object.keys(catalog.tools.find(t => t.id === id)!.actions).filter(a => id !== "agent.fork" || a !== "start");
    expect(expected.filter(a => !covered.has(a)), id).toEqual([]);
  }
  const edit = rows.find(r => r.toolId === "brain.weights" && r.action === "propose")!;
  const patch = validateNativeWeightPatch(edit.arguments.weightPatch, "example-brain");
  expect(patch.format).toBe(format !== "ternary" ? "omni-mini-factor-patch" : "omni-weight-patch");
  if (patch.format === "omni-mini-factor-patch") expect(patch.target.startsWith("mini.region.")).toBe(format === "connected-mini");
});

const request = (selectionId?: string): CreateBrainRequest => ({
  config: { ...DEFAULT_CONFIG, name: "Recovery fixture" },
  hardwareTier: "micro",
  ...(selectionId
    ? { initialResources: [{ kind: "selection" as const, selectionId }] }
    : {})
});

function manifest(brainId: string, id = "fixture-manifest"): DatasetManifest {
  const now = new Date().toISOString();
  return {
    schemaVersion: 1,
    id,
    brainId,
    createdAt: now,
    updatedAt: now,
    entryFile: "entries.ndjson",
    discoveredFiles: 1,
    discoveredBytes: 12,
    roots: ["/fixture"],
    manifestHash: "a".repeat(64)
  };
}

interface Harness {
  root: string;
  repository: BrainRepository;
  selections: BuildResourceSelectionStore;
  plans: BuildInitializationPlanStore;
  jobs: RuntimeJobManager;
  coordinator: BuildInitializationCoordinator;
  service: {
    create: ReturnType<typeof vi.fn>;
    resumeFoundation: ReturnType<typeof vi.fn>;
    teachInitialDocumentation: ReturnType<typeof vi.fn>;
    teachInitialCapabilities: ReturnType<typeof vi.fn>;
    teachInitialNativeCurriculumReplay: ReturnType<typeof vi.fn>;
    previewDataset: ReturnType<typeof vi.fn>;
    ingestManifest: ReturnType<typeof vi.fn>;
    crawlWeb: ReturnType<typeof vi.fn>;
    preflightStart: ReturnType<typeof vi.fn>;
  };
}

async function makeHarness(options: {
  foundationDelayMs?: number;
  failIngestionOnce?: boolean;
  pauseIngestionOnce?: boolean;
  pauseCrawlOnce?: boolean;
} = {}): Promise<Harness> {
  const root = await mkdtemp(join(tmpdir(), "omni-init-coordinator-"));
  const repository = new BrainRepository(join(root, "brains"));
  await repository.initialize();
  const selections = new BuildResourceSelectionStore(join(root, "selections.json"));
  const plans = new BuildInitializationPlanStore(repository);
  let ingestAttempts = 0;
  let crawlAttempts = 0;
  const service = {
    repository,
    preflightStart: vi.fn(async () => undefined),
    teachInitialDocumentation: vi.fn(async () => ({
      format: "omni-documentation-curriculum-receipt",
      version: 1,
      packId: "omni-v2-user-documentation-7",
      packVersion: 7,
      packSha256: "b".repeat(64),
      complete: true,
      records: []
    })),
    teachInitialCapabilities: vi.fn(async () => ({ candidateAccepted: false, recordsVisited: 17, parameterSteps: 0, protectedOwners: [], sha256: "a".repeat(64) })),
    teachInitialNativeCurriculumReplay: vi.fn(async () => ({ recordsVisited: 67, fullCurriculumReplay: true })),
    create: vi.fn(async (
      buildRequest: CreateBrainRequest,
      _onProgress?: unknown,
      onPersisted?: (brain: BrainDocument, plan: InitialFoundationPlan) => Promise<void>
    ) => {
      const brain = await repository.create(buildRequest.config, {
        initializing: true,
        recovery: {
          foundation,
          resources: buildRequest.initialResources ?? []
        }
      });
      await onPersisted?.(brain, foundation);
      return brain;
    }),
    resumeFoundation: vi.fn(async (brainId: string) => {
      if (options.foundationDelayMs) {
        await new Promise((resolve) => setTimeout(resolve, options.foundationDelayMs));
      }
      return repository.get(brainId);
    }),
    previewDataset: vi.fn(async (brainId: string) => {
      return manifest(brainId);
    }),
    ingestManifest: vi.fn(async () => {
      ingestAttempts += 1;
      if (options.failIngestionOnce && ingestAttempts === 1) {
        throw new Error("fixture ingestion interruption");
      }
      if (options.pauseIngestionOnce && ingestAttempts === 1) {
        return {
          paused: true,
          pauseReason: "Paused before fixture.parquet: recoverable worker interruption",
          coverage: { complete: false }
        };
      }
      return { paused: false, coverage: { complete: true } };
    }),
    crawlWeb: vi.fn(async () => {
      crawlAttempts += 1;
      if (options.pauseCrawlOnce && crawlAttempts === 1) {
        return { stopped: true, coverage: { complete: false } };
      }
      return { stopped: false, coverage: { complete: true } };
    })
  };
  const engine = new EventEmitter() as EngineSupervisor;
  const jobs = new RuntimeJobManager(service as unknown as BrainService, engine);
  const coordinator = new BuildInitializationCoordinator(
    repository,
    service as unknown as BrainService,
    jobs,
    selections,
    plans
  );
  return { root, repository, selections, plans, jobs, coordinator, service };
}

describe("main-authoritative initialization recovery", () => {
  const roots: string[] = [];

  afterEach(async () => {
    await Promise.all(roots.splice(0).map((root) => rm(root, { recursive: true, force: true })));
  });

  it("finishes shared learning before the ordered SFT sets and tunes tool heads last", async () => {
    const harness = await makeHarness();
    roots.push(harness.root);
    const a = "sft-01234567-0000-4000-8000-0123456789ab";
    const b = "sft-01234567-0000-4000-8000-0123456789ac";
    const ids = [b, "ordinary", a, "profile"];
    for (const id of ids) await harness.selections.put({ id, kind: "files", label: id,
      itemCount: 1, paths: [join(harness.root, id + ".jsonl")], state: "selected",
      createdAt: new Date().toISOString(), updatedAt: new Date().toISOString() });
    const built = await harness.coordinator.create({ ...request(), initialResources: ids.map(selectionId =>
      ({ kind: "selection" as const, selectionId })) });
    expect(built.readiness.state).toBe("ready");
    expect(harness.service.previewDataset.mock.calls.map(call => call[1])).toEqual(
      ["ordinary", "profile", b, a].map(id => [join(harness.root, id + ".jsonl")]));
    expect(harness.service.ingestManifest.mock.calls.map(call => call[2])).toEqual(["pretrain", "pretrain", "encode", "encode"]);
    const visits = harness.service.ingestManifest.mock.invocationCallOrder;
    const docs = harness.service.teachInitialDocumentation.mock.invocationCallOrder;
    const replay = harness.service.teachInitialNativeCurriculumReplay.mock.invocationCallOrder;
    expect(docs).toHaveLength(1);
    expect(replay).toHaveLength(1);
    expect(visits[1]).toBeLessThan(docs[0]!);
    expect(docs[0]).toBeLessThan(replay[0]!);
    expect(replay[0]).toBeLessThan(visits[2]!);
    expect(visits[3]).toBeLessThan(harness.service.teachInitialCapabilities.mock.invocationCallOrder[0]!);
  });

  it("resumes interrupted SFT without running shared lessons again", async () => {
    const harness = await makeHarness();
    roots.push(harness.root);
    const id = "sft-01234567-0000-4000-8000-0123456789ac";
    const now = new Date().toISOString();
    await harness.selections.put({ id, kind: "files", label: "SFT", itemCount: 1,
      paths: [join(harness.root, id + ".jsonl")], state: "selected", createdAt: now, updatedAt: now });
    harness.service.ingestManifest.mockRejectedValueOnce(new Error("Interrupted SFT"));
    await expect(harness.coordinator.create(request(id))).rejects.toThrow("Interrupted SFT");
    const [summary] = await harness.repository.list();
    expect(harness.service.teachInitialDocumentation).toHaveBeenCalledTimes(1);
    expect(harness.service.teachInitialNativeCurriculumReplay).toHaveBeenCalledTimes(1);
    expect(harness.service.teachInitialCapabilities).not.toHaveBeenCalled();
    const restarted = new BuildInitializationCoordinator(harness.repository,
      harness.service as unknown as BrainService, harness.jobs, harness.selections);
    expect((await restarted.retry(summary!.id)).readiness.state).toBe("ready");
    expect(harness.service.ingestManifest).toHaveBeenCalledTimes(2);
    expect(harness.service.teachInitialDocumentation).toHaveBeenCalledTimes(1);
    expect(harness.service.teachInitialNativeCurriculumReplay).toHaveBeenCalledTimes(1);
    expect(harness.service.teachInitialCapabilities).toHaveBeenCalledTimes(1);
  });

  it("reports shared-worker ownership from the first create edge until handoff", async () => {
    const harness = await makeHarness();
    roots.push(harness.root);

    expect(harness.coordinator.isBusy()).toBe(false);
    const creating = harness.coordinator.create(request());
    expect(harness.coordinator.isBusy()).toBe(true);

    await expect(creating).resolves.toMatchObject({
      readiness: { state: "ready" }
    });
    expect(harness.coordinator.isBusy()).toBe(false);
    expect(harness.service.teachInitialDocumentation).toHaveBeenCalledTimes(1);
    expect(harness.service.teachInitialCapabilities).toHaveBeenCalledTimes(1);
    expect(
      harness.service.teachInitialDocumentation.mock.invocationCallOrder[0]
    ).toBeLessThan(
      harness.service.teachInitialCapabilities.mock.invocationCallOrder[0]!
    );
  });

  it("keeps chat closed through the last tool lessons after a normal dataset, manuals and replay", async () => {
    const harness = await makeHarness();
    roots.push(harness.root);
    await harness.selections.put({ id: "tail-order-source", kind: "files", label: "selected dataset",
      itemCount: 1, paths: [join(harness.root, "selected.txt")], state: "selected",
      createdAt: new Date().toISOString(), updatedAt: new Date().toISOString() });
    let release!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    harness.service.teachInitialCapabilities.mockImplementation(async (brainId: string) => {
      expect(harness.service.ingestManifest).toHaveBeenCalledTimes(1);
      expect(harness.service.teachInitialDocumentation).toHaveBeenCalledTimes(1);
      expect(harness.service.teachInitialNativeCurriculumReplay).toHaveBeenCalledTimes(1);
      expect((await harness.repository.get(brainId)).readiness.state).toBe("initializing");
      await gate;
      return { candidateAccepted: true };
    });
    const creating = harness.coordinator.create(request("tail-order-source"));
    try {
      await vi.waitFor(() => expect(harness.service.teachInitialCapabilities).toHaveBeenCalledTimes(1));
      const [summary] = await harness.repository.list();
      expect((await harness.repository.get(summary!.id)).readiness.state).toBe("initializing");
      release();
      expect((await creating).readiness.state).toBe("ready");
    } finally { release(); await creating.catch(() => undefined); }
  });

  it("preserves the old finishing order when resuming a pre-upgrade plan", async () => {
    const harness = await makeHarness();
    roots.push(harness.root);
    const brain = await harness.repository.create({ ...DEFAULT_CONFIG, name: "Prior build" }, { initializing: true });
    await harness.plans.create(brain.id, foundation, []);
    await harness.plans.foundationReady(brain.id);
    await harness.plans.update(brain.id, plan => ({ ...plan, sharedLessons: undefined }));
    expect((await harness.coordinator.complete(brain.id)).readiness.state).toBe("ready");
    const capabilities = harness.service.teachInitialCapabilities.mock.invocationCallOrder[0]!;
    expect(harness.service.teachInitialDocumentation.mock.invocationCallOrder[0]).toBeLessThan(capabilities);
    expect(harness.service.teachInitialNativeCurriculumReplay.mock.invocationCallOrder[0]).toBeGreaterThan(capabilities);
  });

  it("leaves the completed source plan recoverable when the built-in replay fails", async () => {
    const harness = await makeHarness();
    roots.push(harness.root);
    harness.service.teachInitialNativeCurriculumReplay.mockRejectedValueOnce(new Error("tail did not commit"));
    await expect(harness.coordinator.create(request())).rejects.toThrow("tail did not commit");
    expect(harness.service.teachInitialCapabilities).not.toHaveBeenCalled();
    const [summary] = await harness.repository.list();
    expect((await harness.repository.get(summary!.id)).readiness.state).not.toBe("ready");
    expect(await harness.plans.get(summary!.id)).toBeDefined();
    expect((await harness.coordinator.retry(summary!.id)).readiness.state).toBe("ready");
    expect(harness.service.teachInitialNativeCurriculumReplay).toHaveBeenCalledTimes(2);
  });

  it("waits beyond one second for first-learning work without timing out or opening chat", async () => {
    const harness = await makeHarness();
    roots.push(harness.root);
    let releasePreview!: () => void;
    const previewGate = new Promise<void>((resolve) => {
      releasePreview = resolve;
    });
    harness.service.previewDataset.mockImplementation(async (brainId: string) => {
      await previewGate;
      return manifest(brainId);
    });
    await harness.selections.put({
      id: "slow-selection",
      kind: "files",
      label: "slow fixture",
      itemCount: 1,
      paths: [join(harness.root, "slow.txt")],
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      state: "selected"
    });

    const started = performance.now();
    const creating = harness.coordinator.create(request("slow-selection"));
    try {
      await vi.waitFor(
        () => expect(harness.service.previewDataset).toHaveBeenCalledTimes(1),
        { timeout: 10_000 }
      );
      const summaries = await harness.repository.list();
      expect(summaries).toHaveLength(1);
      expect(
        (await harness.repository.get(summaries[0]!.id)).readiness.state
      ).toBe("initializing");

      await new Promise((resolve) => setTimeout(resolve, 1_100));
      releasePreview();
      const brain = await creating;
      expect(performance.now() - started).toBeGreaterThan(1_000);
      expect(brain.readiness.state).toBe("ready");
      expect(harness.service.previewDataset).toHaveBeenCalledTimes(1);
      expect(harness.service.ingestManifest).toHaveBeenCalledTimes(1);
    } finally {
      // Do not let an early assertion leave background initialization running
      // while Vitest tears down the repository fixture.
      releasePreview();
      await creating.catch(() => undefined);
    }
  }, 15_000);

  it("recovers interrupted foundations sequentially instead of loading them in parallel", async () => {
    const harness = await makeHarness();
    roots.push(harness.root);
    const ids: string[] = [];
    for (const name of ["first", "second"]) {
      const brain = await harness.repository.create(
        { ...DEFAULT_CONFIG, name },
        {
          initializing: true,
          recovery: { foundation, resources: [] }
        }
      );
      ids.push(brain.id);
    }
    let active = 0;
    let peak = 0;
    const order: string[] = [];
    harness.service.resumeFoundation.mockImplementation(async (brainId: string) => {
      order.push(brainId);
      active += 1;
      peak = Math.max(peak, active);
      await new Promise((resolve) => setTimeout(resolve, 35));
      active -= 1;
      return harness.repository.get(brainId);
    });
    const expectedOrder = (await harness.repository.list()).map((summary) => summary.id);

    await harness.coordinator.recoverAll();

    expect(peak).toBe(1);
    expect(order).toEqual(expectedOrder);
    for (const id of ids) {
      expect((await harness.repository.get(id)).readiness.state).toBe("ready");
    }
  });

  it("retries a pending foundation before learning its selected sources without failure metadata", async () => {
    const harness = await makeHarness();
    roots.push(harness.root);
    const brain = await harness.repository.create(
      { ...DEFAULT_CONFIG, name: "Uncommitted foundation" },
      { initializing: true }
    );
    const now = new Date().toISOString();
    await harness.selections.put({
      id: "foundation-selection",
      kind: "files",
      label: "foundation fixture",
      itemCount: 1,
      paths: [join(harness.root, "foundation.txt")],
      createdAt: now,
      updatedAt: now,
      state: "selected"
    });
    await harness.plans.create(brain.id, foundation, [
      { kind: "selection", selectionId: "foundation-selection" }
    ]);
    let releaseFoundation!: () => void;
    const foundationGate = new Promise<void>((resolve) => { releaseFoundation = resolve; });
    harness.service.resumeFoundation.mockImplementation(async () => {
      await foundationGate;
      return harness.repository.get(brain.id);
    });

    const retry = harness.coordinator.retry(brain.id);
    try {
      await vi.waitFor(() => expect(harness.service.resumeFoundation).toHaveBeenCalledTimes(1));
      expect(await harness.plans.get(brain.id)).toMatchObject({
        phase: "foundation",
        attempt: 2,
        tasks: [{ id: "foundation-selection", state: "pending" }]
      });
      expect(harness.service.previewDataset).not.toHaveBeenCalled();
      expect(harness.service.ingestManifest).not.toHaveBeenCalled();
      releaseFoundation();
      expect((await retry).readiness.state).toBe("ready");
      expect(harness.service.previewDataset).toHaveBeenCalledTimes(1);
      expect(harness.service.ingestManifest).toHaveBeenCalledTimes(1);
    } finally {
      releaseFoundation();
      await retry.catch(() => undefined);
    }
  });

  it.each(["pending", "complete"] as const)(
    "preserves initial-learning on retry without replaying completed tasks (remaining source %s)",
    async (remainingState) => {
      const harness = await makeHarness();
      roots.push(harness.root);
      const brain = await harness.repository.create(
        { ...DEFAULT_CONFIG, name: "Committed foundation" },
        { initializing: true }
      );
      const now = new Date().toISOString();
      for (const id of ["completed-selection", "remaining-selection"]) {
        await harness.selections.put({
          id, kind: "files", label: id, itemCount: 1,
          paths: [join(harness.root, `${id}.txt`)],
          createdAt: now, updatedAt: now, state: "selected"
        });
      }
      await harness.plans.create(brain.id, foundation, [
        { kind: "selection", selectionId: "completed-selection" },
        { kind: "selection", selectionId: "remaining-selection" }
      ]);
      await harness.plans.foundationReady(brain.id);
      await harness.plans.taskState(brain.id, "completed-selection", "complete", {
        manifestId: "completed-manifest"
      });
      if (remainingState === "complete") {
        await harness.plans.taskState(brain.id, "remaining-selection", "complete", {
          manifestId: "remaining-manifest"
        });
      }

      expect((await harness.coordinator.retry(brain.id)).readiness.state).toBe("ready");
      expect(harness.service.resumeFoundation).not.toHaveBeenCalled();
      const pendingSources = remainingState === "pending" ? 1 : 0;
      expect(harness.service.previewDataset).toHaveBeenCalledTimes(pendingSources);
      expect(harness.service.ingestManifest).toHaveBeenCalledTimes(pendingSources);
      if (remainingState === "pending") {
        expect(harness.service.previewDataset).toHaveBeenCalledWith(
          brain.id,
          [join(harness.root, "remaining-selection.txt")],
          expect.objectContaining({ onProgress: expect.any(Function) })
        );
      }
      expect(harness.service.teachInitialDocumentation).toHaveBeenCalledTimes(1);
      expect(harness.service.teachInitialCapabilities).toHaveBeenCalledTimes(1);
    }
  );

  it.each([undefined, { message: "phase missing", failedAt: "2026-12-05T00:00:00.000Z", retryable: true }])(
    "rejects retry of a malformed failed phase without rewriting its metadata (%j)",
    async (failure) => {
      const harness = await makeHarness();
      roots.push(harness.root);
      const brain = await harness.repository.create(
        { ...DEFAULT_CONFIG, name: "Malformed failure" },
        { initializing: true }
      );
      const plan = await harness.plans.create(brain.id, foundation, []);
      const planPath = join(harness.repository.brainDirectory(brain.id), "initialization.json");
      const malformed = JSON.stringify({ ...plan, phase: "failed", failure });
      await writeFile(planPath, malformed, "utf8");

      await expect(harness.plans.retry(brain.id)).rejects.toThrow(
        "The initialization recovery failure record is invalid."
      );
      expect(await readFile(planPath, "utf8")).toBe(malformed);
    }
  );

  it("resumes a committed first-dataset cursor without rehashing or duplicate learning", async () => {
    const harness = await makeHarness();
    roots.push(harness.root);
    const brain = await harness.repository.create(
      { ...DEFAULT_CONFIG, name: "Dataset crash" },
      { initializing: true }
    );
    await harness.selections.put({
      id: "resume-selection",
      kind: "folder",
      label: "resume fixture",
      itemCount: 1,
      paths: [join(harness.root, "dataset")],
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      state: "selected"
    });
    await harness.plans.create(brain.id, foundation, [
      { kind: "selection", selectionId: "resume-selection" }
    ]);
    await harness.plans.foundationReady(brain.id);
    await harness.selections.claim("resume-selection", brain.id);
    await harness.selections.commitManifest("resume-selection", "fixture-manifest");
    await harness.plans.taskState(
      brain.id,
      "resume-selection",
      "running",
      { manifestId: "fixture-manifest" }
    );

    await harness.coordinator.recoverAll();
    expect((await harness.repository.get(brain.id)).readiness.state).toBe("ready");
    expect(harness.service.previewDataset).not.toHaveBeenCalled();
    expect(harness.service.ingestManifest).toHaveBeenCalledTimes(1);

    const restarted = new BuildInitializationCoordinator(
      harness.repository,
      harness.service as unknown as BrainService,
      new RuntimeJobManager(
        harness.service as unknown as BrainService,
        new EventEmitter() as EngineSupervisor
      ),
      harness.selections,
      harness.plans
    );
    await restarted.recoverAll();
    expect(harness.service.ingestManifest).toHaveBeenCalledTimes(1);
  });

  it("resumes the same persisted web frontier without renderer state", async () => {
    const harness = await makeHarness();
    roots.push(harness.root);
    const brain = await harness.repository.create(
      { ...DEFAULT_CONFIG, name: "Web crash" },
      { initializing: true }
    );
    const plan = await harness.plans.create(brain.id, foundation, [
      { kind: "web", url: "https://example.com/learn#fragment" }
    ]);
    await harness.plans.foundationReady(brain.id);
    const webTask = plan.tasks[0]!;
    await harness.plans.taskState(brain.id, webTask.id, "running");

    await harness.coordinator.recoverAll();

    expect((await harness.repository.get(brain.id)).readiness.state).toBe("ready");
    expect(harness.service.crawlWeb).toHaveBeenCalledTimes(1);
    expect(harness.service.crawlWeb.mock.calls[0]?.[0]).toMatchObject({
      brainId: brain.id,
      url: "https://example.com/learn",
      crawlId: (webTask.kind === "web" ? webTask.request.crawlId : ""),
      resume: true,
      respectRobots: true
    });
    await harness.coordinator.recoverAll();
    expect(harness.service.crawlWeb).toHaveBeenCalledTimes(1);
  });

  it("never unlocks chat when an initial web crawl pauses with incomplete coverage", async () => {
    const harness = await makeHarness({ pauseCrawlOnce: true });
    roots.push(harness.root);
    const buildRequest: CreateBrainRequest = {
      ...request(),
      initialResources: [{ kind: "web", url: "https://example.com/learn" }]
    };

    await expect(harness.coordinator.create(buildRequest)).rejects.toThrow(
      /complete (?:crawl|frontier) coverage/i
    );

    const [summary] = await harness.repository.list();
    const failed = await harness.repository.get(summary!.id);
    expect(failed.readiness).toMatchObject({
      state: "failed",
      failure: {
        phase: "initial-learning",
        message: expect.stringMatching(/complete (?:crawl|frontier) coverage/i),
        retryable: true
      }
    });
    expect(await harness.plans.get(failed.id)).toMatchObject({
      phase: "failed",
      tasks: [{ kind: "web", state: "failed" }]
    });

    const recovered = await harness.coordinator.retry(failed.id);
    expect(recovered.readiness.state).toBe("ready");
    expect(harness.service.crawlWeb).toHaveBeenCalledTimes(2);
    expect(harness.service.crawlWeb.mock.calls[1]?.[0]).toMatchObject({
      crawlId: harness.service.crawlWeb.mock.calls[0]?.[0].crawlId,
      resume: true
    });
  });

  it("records a failed initial job, keeps chat gated, and retries from its manifest", async () => {
    const harness = await makeHarness({ failIngestionOnce: true });
    roots.push(harness.root);
    await harness.selections.put({
      id: "retry-selection",
      kind: "files",
      label: "retry fixture",
      itemCount: 1,
      paths: [join(harness.root, "retry.txt")],
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      state: "selected"
    });

    await expect(
      harness.coordinator.create(request("retry-selection"))
    ).rejects.toThrow(/fixture ingestion interruption/i);
    const [summary] = await harness.repository.list();
    const failed = await harness.repository.get(summary!.id);
    expect(failed.readiness).toMatchObject({
      state: "failed",
      failure: { phase: "initial-learning", retryable: true }
    });
    expect(harness.service.previewDataset).toHaveBeenCalledTimes(1);
    expect(harness.service.ingestManifest).toHaveBeenCalledTimes(1);
    expect(harness.service.teachInitialDocumentation).not.toHaveBeenCalled();

    const recovered = await harness.coordinator.retry(failed.id);
    expect(recovered.readiness.state).toBe("ready");
    expect(harness.service.previewDataset).toHaveBeenCalledTimes(1);
    expect(harness.service.ingestManifest).toHaveBeenCalledTimes(2);
    expect(harness.service.teachInitialDocumentation).toHaveBeenCalledTimes(1);
  });

  it("persists a new Build's independent reference and retries it without taking the original failed owner's cursor", async () => {
    const harness = await makeHarness({ failIngestionOnce: true });
    roots.push(harness.root);
    const now = new Date().toISOString();
    const original = { id: "shared-selection", kind: "files" as const, label: "Shared fixture", itemCount: 1,
      paths: [join(harness.root, "shared.txt")], createdAt: now, updatedAt: now,
      state: "retryable" as const, brainId: "original-failed-build", manifestId: "original-manifest" };
    await harness.selections.put(original);
    await expect(harness.coordinator.create(request(original.id))).rejects.toThrow(/fixture ingestion interruption/i);
    const [summary] = await harness.repository.list();
    const plan = (await harness.plans.get(summary!.id))!;
    const task = plan.tasks[0]!;
    expect(task).toMatchObject({ id: original.id, kind: "selection", manifestId: "fixture-manifest", state: "failed" });
    if (task.kind !== "selection") throw new Error("Expected dataset task");
    expect(task.selectionId).not.toBe(original.id);
    const reference = task.selectionId;
    const restored = new BuildResourceSelectionStore(join(harness.root, "selections.json"));
    expect(await restored.get(reference)).toMatchObject({ sourceId: original.id, brainId: summary!.id, state: "retryable", manifestId: "fixture-manifest" });
    const restarted = new BuildInitializationCoordinator(harness.repository, harness.service as unknown as BrainService,
      harness.jobs, restored, harness.plans);
    expect((await restarted.retry(summary!.id)).readiness.state).toBe("ready");
    expect(harness.service.previewDataset).toHaveBeenCalledTimes(1);
    expect(await restored.get(reference)).toMatchObject({ state: "complete", manifestId: "fixture-manifest" });
    expect(await restored.get(original.id)).toEqual(original);
    expect((await restored.list()).map(item => item.id)).toEqual([original.id]);
    expect((await restarted.create(request(original.id))).readiness.state).toBe("ready");
    expect(harness.service.previewDataset).toHaveBeenCalledTimes(2);
    expect(await restored.get(original.id)).toEqual(original);
  });

  it("keeps retry record progress visible and converges promptly to a failed card", async () => {
    const harness = await makeHarness({ failIngestionOnce: true });
    roots.push(harness.root);
    await harness.selections.put({
      id: "visible-retry-selection",
      kind: "files",
      label: "visible retry fixture",
      itemCount: 1,
      paths: [join(harness.root, "retry.parquet")],
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      state: "selected"
    });
    await expect(
      harness.coordinator.create(request("visible-retry-selection"))
    ).rejects.toThrow(/fixture ingestion interruption/i);
    const [summary] = await harness.repository.list();
    const failed = await harness.repository.get(summary!.id);

    let releaseFailure = (): void => undefined;
    const failureGate = new Promise<void>((resolveFailure) => {
      releaseFailure = resolveFailure;
    });
    let resolveRecordProgress = (): void => undefined;
    const recordProgress = new Promise<void>((resolveProgress) => {
      resolveRecordProgress = resolveProgress;
    });
    harness.service.ingestManifest.mockImplementation(async (...args: unknown[]) => {
      const report = args[4] as (
        progress: number,
        message: string,
        detail: Record<string, unknown>
      ) => void;
      report(0.37, "Learning record 37 of 100", {
        currentRecord: 37,
        committedRecords: 32,
        expectedRecords: 100,
        recordTotalKnown: true,
        coverage: {
          complete: false,
          discoveredRecords: 37,
          processedRecords: 37,
          rejectedRecords: 0
        }
      });
      resolveRecordProgress();
      await failureGate;
      throw new Error(
        "Paused before retry.parquet: RuntimeError: non-finite batch training loss"
      );
    });
    const events: InitialLearningProgress[] = [];
    const retry = harness.coordinator.retry(
      failed.id,
      undefined,
      (event) => events.push(event)
    );
    const retryFailure = expect(retry).rejects.toThrow(
      /non-finite batch training loss/i
    );

    await recordProgress;
    await vi.waitFor(() => {
      expect(events.some((event) =>
        event.label === "Learning record 37 of 100" &&
        event.job.state === "running"
      )).toBe(true);
    });
    expect(harness.jobs.isInitializing(failed.id)).toBe(true);
    expect((await harness.repository.get(failed.id)).readiness.state).toBe("initializing");
    const liveProgress = [...events].reverse().find(
      (event) => event.label === "Learning record 37 of 100"
    );
    expect(liveProgress).toMatchObject({
      progress: 0.37,
      job: {
        state: "running",
        output: {
          progress: {
            currentRecord: 37,
            committedRecords: 32,
            expectedRecords: 100,
            recordTotalKnown: true
          }
        }
      }
    });

    releaseFailure();
    await retryFailure;
    const converged = await harness.repository.get(failed.id);
    expect(converged.readiness).toMatchObject({
      state: "failed",
      failure: {
        phase: "initial-learning",
        message: expect.stringMatching(/non-finite batch training loss/i),
        retryable: true
      }
    });
    expect(harness.jobs.isInitializing(failed.id)).toBe(false);
    expect(harness.jobs.list(failed.id)[0]).toMatchObject({
      state: "failed",
      error: expect.stringMatching(/non-finite batch training loss/i)
    });
    expect(await harness.plans.get(failed.id)).toMatchObject({
      phase: "failed",
      tasks: [
        {
          id: "visible-retry-selection",
          state: "failed",
          error: expect.stringMatching(/non-finite batch training loss/i)
        }
      ]
    });
    expect(initializationRecoveryPresentation(converged.readiness)).toMatchObject({
      tone: "paused",
      title: "Learning paused",
      actionLabel: "Resume training"
    });
  });

  it("never unlocks chat when initial ingestion returns a resumable pause", async () => {
    const harness = await makeHarness({ pauseIngestionOnce: true });
    roots.push(harness.root);
    await harness.selections.put({
      id: "paused-selection",
      kind: "files",
      label: "paused fixture",
      itemCount: 1,
      paths: [join(harness.root, "fixture.parquet")],
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      state: "selected"
    });

    await expect(
      harness.coordinator.create(request("paused-selection"))
    ).rejects.toThrow(/recoverable worker interruption/i);

    const [summary] = await harness.repository.list();
    const failed = await harness.repository.get(summary!.id);
    expect(failed.readiness).toMatchObject({
      state: "failed",
      failure: {
        phase: "initial-learning",
        message: expect.stringMatching(/recoverable worker interruption/i),
        retryable: true
      },
      recovery: expect.any(Object)
    });
    const plan = await harness.plans.get(failed.id);
    expect(plan).toMatchObject({
      phase: "failed",
      tasks: [
        {
          id: "paused-selection",
          state: "failed",
          manifestId: "fixture-manifest",
          error: expect.stringMatching(/recoverable worker interruption/i)
        }
      ]
    });
    expect(await harness.selections.get("paused-selection")).toMatchObject({
      state: "retryable",
      manifestId: "fixture-manifest"
    });
    expect(
      (await harness.selections.get("paused-selection"))?.runtimeJobId
    ).toBeUndefined();

    const recovered = await harness.coordinator.retry(failed.id);
    expect(recovered.readiness.state).toBe("ready");
    expect(harness.service.previewDataset).toHaveBeenCalledTimes(1);
    expect(harness.service.ingestManifest).toHaveBeenCalledTimes(2);
  });
});
