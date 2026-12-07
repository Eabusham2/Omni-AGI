/** Test-only neural boundary; no EngineSupervisor or real brain is started. */
import { execFileSync } from "node:child_process";
import { EventEmitter } from "node:events";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";
import { expect, it } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService, RuntimeJobManager } from "../src/main/brainService";
import { BuildInitializationCoordinator } from "../src/main/buildInitializationCoordinator";
import { BuildInitializationPlanStore, type InitialFoundationPlan } from "../src/main/buildInitializationPlan";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import type { EngineEvent, EngineSupervisor } from "../src/main/engineSupervisor";
import { DEFAULT_CONFIG, type ArchitectureChoice, type BrainDocument, type CreateBrainRequest, type DatasetManifest, type HardwareTier } from "../src/shared/types";
import type { MiniBpwPreset } from "../src/shared/miniBpw";
import { miniBpwForArchitecture } from "../src/shared/miniBpw";
import { brainArchitectureChoice } from "../src/shared/brainArchitecture";
import { trainingLogDetail } from "../src/shared/trainingEventLog";
import { makeMiniNativeArchitecture, miniRuntimeProfileForBpw } from "../src/main/miniNativeArchitecture";
import { makeBasicNativeArchitecture } from "../src/main/basicNativeArchitecture";
import { makeStandardNativeArchitecture } from "../src/main/standardNativeArchitecture";
import { makeUltraNativeArchitecture } from "../src/main/ultraNativeArchitecture";

const fixture = fileURLToPath(new URL("./fixtures/training_lifecycle_simulation.py", import.meta.url));
const cases: { name: string; architectureChoice: ArchitectureChoice; miniBpw?: MiniBpwPreset; hardwareTier: HardwareTier }[] = [
  { name: "Mini 0.10", architectureChoice: "mini", miniBpw: "0.10", hardwareTier: "micro" },
  { name: "Mini 0.30", architectureChoice: "mini", miniBpw: "0.30", hardwareTier: "micro" },
  { name: "Mini 0.55", architectureChoice: "mini", miniBpw: "0.55", hardwareTier: "micro" },
  { name: "Basic", architectureChoice: "basic", hardwareTier: "personal" },
  { name: "Standard", architectureChoice: "standard", hardwareTier: "workstation" },
  { name: "Ultra", architectureChoice: "ultra", hardwareTier: "ultra-workstation" }
];

// Catches: early Ready, lost durable task progress, skipped final replay,
// duplicate replay after acknowledgement loss, and leaked resource escrow.
it.each(cases)("$name: persists failure, retries final replay, and only then opens Ready", async profile => {
  const started = performance.now();
  const root = await mkdtemp(join(tmpdir(), "omni-simulated-lifecycle-"));
  try {
    const repository = new BrainRepository(join(root, "documents"));
    await repository.initialize();
    const selections = new BuildResourceSelectionStore(join(root, "selections.json"));
    const plans = new BuildInitializationPlanStore(repository);
    const foundation: InitialFoundationPlan = { hardwareTier: profile.hardwareTier, modalities: [], origin: "ground-up" };
    // Real descriptor factories enumerate DATA only: they allocate no weights.
    const shape = { dModel: 32, layers: 2, feedForward: 96, nHeads: 4,
      vsaDimensions: 128, routerNeurons: 24, modalityChannels: 8, imageSize: 8, audioSamples: 64,
      videoFrames: 2, workingMemoryItems: 32, workspaceLatents: 8, vocabSize: 261, liquidMode: "cfc" as const };
    const basicShape = { ...shape, maxSequenceLength: 2048, liquidSteps: 3 };
    const nativeArchitecture = profile.architectureChoice === "mini"
      ? makeMiniNativeArchitecture({ ...basicShape, dModel: 192, layers: 6, feedForward: 576, nHeads: 8,
        vsaDimensions: 768, routerNeurons: 192, modalityChannels: 24, imageSize: 16, audioSamples: 1024, videoFrames: 4 },
        "micro", 7, miniRuntimeProfileForBpw(profile.miniBpw))
      : profile.architectureChoice === "basic" ? makeBasicNativeArchitecture(basicShape, "personal", { simulationOnly: true })
      : profile.architectureChoice === "ultra" ? makeUltraNativeArchitecture(shape, { simulationOnly: true })
      : makeStandardNativeArchitecture(shape, "workstation", { simulationOnly: true });
    const backend = (stage: string): Record<string, any> => JSON.parse(execFileSync(
      process.env.OMNI_PYTHON || (process.platform === "win32" ? "python" : "python3"),
      [fixture, stage, root, profile.name],
      { encoding: "utf8", timeout: 8_000, env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } }
    ));
    const source = join(root, "synthetic-selected.txt");
    await writeFile(source, "synthetic lifecycle record; not user material\n");
    const now = new Date().toISOString();
    await selections.put({ id: "synthetic-only", kind: "files", label: "Synthetic fixture", itemCount: 1,
      paths: [source], state: "selected", createdAt: now, updatedAt: now });
    let firstReplay = true;
    let foundationResult: Record<string, any>;
    let replayResult: Record<string, any>;
    let duplicateResult: Record<string, any>;
    const foundationEvents: EngineEvent[] = [];
    const boundaries: string[] = [];
    const service = {
      repository,
      preflightStart: async () => undefined,
      create: async (request: CreateBrainRequest, progress: (event: EngineEvent) => void,
        persisted: (brain: BrainDocument, foundation: InitialFoundationPlan) => Promise<void>) => {
        const brain = await repository.create(request.config, { initializing: true,
          recovery: { foundation, resources: request.initialResources! } });
        await persisted(brain, foundation);
        foundationResult = backend("foundation");
        boundaries.push("foundation");
        for (const [sequence, row] of foundationResult.progress.entries()) {
          progress({ type: "build-progress", brainId: brain.id, sequence,
            progress: row.progress, message: row.label, data: { phase: row.stage, metrics: row.metrics } });
        }
        return brain;
      },
      resumeFoundation: async (brainId: string) => repository.get(brainId),
      previewDataset: async (brainId: string): Promise<DatasetManifest> => ({ schemaVersion: 1,
        id: "synthetic-manifest", brainId, createdAt: now, updatedAt: now, entryFile: "entries.ndjson",
        discoveredFiles: 1, discoveredBytes: (await readFile(source)).byteLength,
        roots: [source], manifestHash: "a".repeat(64) }),
      ingestManifest: async () => {
        backend("selected");
        boundaries.push("selected");
        return { paused: false, coverage: { complete: true } };
      },
      teachInitialDocumentation: async () => {
        backend("documentation");
        boundaries.push("documentation");
        return { complete: true };
      },
      teachInitialCapabilities: async () => {
        backend("capabilities");
        boundaries.push("capabilities");
        return { candidateAccepted: false, recordsVisited: 0, parameterSteps: 0 };
      },
      teachInitialNativeCurriculumReplay: async (brainId: string) => {
        // Observe the actual repository gate at the save boundary.
        expect((await repository.get(brainId)).readiness.state).toBe("initializing");
        if (firstReplay) {
          firstReplay = false;
          const refusal = backend("replay-refuse");
          expect(refusal).toMatchObject({ saveRefused: true, unsavedReceiptRemoved: true, savedReceiptCount: 0 });
          boundaries.push("replay-refused");
          throw new Error("simulated checkpoint publication refused");
        }
        replayResult = backend("replay");
        duplicateResult = backend("duplicate");
        boundaries.push("replay-committed");
        return replayResult;
      }
    };
    const jobs = new RuntimeJobManager(service as unknown as BrainService, new EventEmitter() as EngineSupervisor);
    const coordinator = new BuildInitializationCoordinator(repository, service as unknown as BrainService, jobs, selections, plans);
    const creating = coordinator.create({ config: { ...DEFAULT_CONFIG, name: "Simulated " + profile.name,
      nativeArchitecture, workingMemorySlots: 32, contextWindowTokens: 2048,
      architectureChoice: profile.architectureChoice, ...(profile.miniBpw ? { miniBpw: profile.miniBpw } : {}) },
      hardwareTier: profile.hardwareTier, initialResources: [{ kind: "selection", selectionId: "synthetic-only" }] },
      event => foundationEvents.push(event));
    expect(coordinator.isBusy()).toBe(true);
    await expect(creating).rejects.toThrow("simulated checkpoint publication refused");
    const [summary] = await repository.list();
    const id = summary!.id;
    const coldRepository = new BrainRepository(join(root, "documents"));
    expect((await coldRepository.get(id)).readiness.state).toBe("failed");
    expect((await plans.get(id))?.tasks.map(task => task.state)).toEqual(["complete"]);
    expect((await selections.get("synthetic-only"))?.state).toBe("complete");
    expect(jobs.isInitializing(id)).toBe(false);
    expect(coordinator.isBusy()).toBe(false);
    const completed = await coordinator.retry(id);
    expect(completed.readiness).toMatchObject({ state: "ready", attempt: 2 });
    expect(brainArchitectureChoice(completed.config)).toBe(profile.architectureChoice);
    expect(completed.config.nativeArchitecture?.sha256).toBe(nativeArchitecture.sha256);
    if (profile.miniBpw) expect(miniBpwForArchitecture(completed.config.nativeArchitecture)).toBe(profile.miniBpw);
    expect((await coldRepository.get(id)).readiness.state).toBe("ready");
    expect(await plans.get(id)).toBeUndefined();
    expect(jobs.isInitializing(id)).toBe(false);
    expect(boundaries).toEqual(["foundation", "selected", "documentation", "capabilities", "replay-refused",
      "documentation", "capabilities", "replay-committed"]);
    expect(foundationResult!).toMatchObject({ recordsVisited: 67, resourcePressureRefused: true,
      ramEscrowBytes: 0, neuralTrainingPerformed: false });
    expect(foundationEvents.map(event => (event.data as { metrics: { recordsVisited: number } }).metrics.recordsVisited))
      .toEqual([0, ...Array.from({ length: 33 }, (_, i) => i + 1), 67]);
    expect(foundationEvents.map(event => event.progress!)).toEqual(
      [...foundationEvents.map(event => event.progress!)].sort((a, b) => a - b));
    const retainedPage = await coldRepository.journalPage(id, undefined, 100);
    expect(coordinator.trainingLogWarning(id)).toBeUndefined();
    const retainedSamples = retainedPage.entries.map(row => trainingLogDetail(row.entry));
    expect(retainedSamples).toContainEqual(expect.objectContaining({ phase: "action-policy", recordsCompleted: 67 }));
    expect(retainedSamples).toContainEqual(expect.objectContaining({ phase: "complete", state: "complete", progress: 1 }));
    expect(replayResult!).toMatchObject({ recordsVisited: 67, fullCurriculumReplay: true, duplicate: false,
      frozenOriginReplaced: false, ramEscrowBytes: 0, neuralTrainingPerformed: false });
    expect(duplicateResult!).toMatchObject({ duplicate: true, retrained: false, recordsVisited: 67 });
    expect(backend("reject-tamper")).toMatchObject({ rejected: true, savedStateUnchanged: true });
    console.log("SIMULATED_TRAINING_CASE " + JSON.stringify({ tier: profile.name,
      elapsedSeconds: Number(((performance.now() - started) / 1000).toFixed(3)), foundationRecords: 67,
      nativeArchitectureFormat: completed.config.nativeArchitecture!.formatVersion,
      runtimeProfile: "runtimeProfile" in nativeArchitecture ? nativeArchitecture.runtimeProfile : undefined,
      finalReplayRecords: 67, recordProgressEvents: foundationEvents.length, retryAttempt: completed.readiness.attempt,
      resourcePressureRefused: true, saveRefusalRecovered: true, duplicateReplayRetrained: false,
      tamperedReplayRejected: true, readyAfterSaveOnly: true, neuralTrainingPerformed: false }));
  } finally {
    await rm(root, { recursive: true, force: true });
  }
}, 20_000);
