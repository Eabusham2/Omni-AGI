import { expect, it } from "vitest";
import { checkedConnectedMiniJsonlCoverage } from "../src/main/miniConnectedFileEncode";
import { isStagedSft } from "../src/main/sftSelection";
import { resolve } from "node:path";
import { mkdtemp, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import { StagedLearningTextService } from "../src/main/stagedLearningText";
import { cloneLearningWorkspace } from "../src/main/learningWorkspacePortability";
import { DEFAULT_CONFIG } from "../src/shared/types";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { compactTrainingNumber, normalizePersistedTrainingTelemetry, presentTrainingTelemetry,
  trainingTokenLabel, updateTrainingTelemetry } from "../src/shared/trainingTelemetry";

it("shows measured training targets and a time-weighted TPS, never treating source bytes as tokens", () => {
  const sample = { trainedTokens: 123400000, tokenGoal: 34120000000, tokenTimeMs: 2000000 };
  const progress = updateTrainingTelemetry(undefined, { atMs: 1000, recordsCompleted: 2, bytesCompleted: 7, ...sample });
  const restored = normalizePersistedTrainingTelemetry(progress)!;
  expect(presentTrainingTelemetry(restored).throughput).toContain("123.4m / 34.12b tokens · 61.7k TPS");
  expect(trainingTokenLabel([{ trainedTokens: 100, tokenTimeMs: 1000 },
    { trainedTokens: 300, tokenTimeMs: 1000 }])).toBe("400 / … tokens · 200 TPS");
  expect(trainingTokenLabel([{ trainedTokens: 0, tokenTimeMs: 0, tokenGoal: 5050 }])).toBe("0 / 5.05k tokens · Measuring TPS…");
  expect(trainingTokenLabel([{ processedBytes: 1200 }])).toBeUndefined();
  expect(compactTrainingNumber(999999)).toBe("1m");
});

it("does not treat an arbitrary file with the same name as an SFT selection", () => {
  const name = "sft-4d763a79-f9fb-40f5-b337-2afbfb85e2cd.jsonl";
  const root = resolve("staged-learning-text");
  expect(isStagedSft(resolve(root, name), root)).toBe(true);
  expect(isStagedSft(resolve("other", name), root)).toBe(false);
  expect(isStagedSft(resolve(root, "ordinary.jsonl"), root)).toBe(false);
});

it("accepts zero reading updates only when all SFT rows received one supervised update", () => {
  const exact = { sourceBytes: 302, normalizedBytes: 92, records: 2, windows: 0,
    dialoguePairs: 2, dialogueRecords: 2, targetWindows: 4, targetTokens: 46 };
  expect(() => checkedConnectedMiniJsonlCoverage(exact, 302)).toThrow();
  expect(checkedConnectedMiniJsonlCoverage(exact, 302, true)).toEqual(exact);
  expect(() => checkedConnectedMiniJsonlCoverage({ ...exact, dialoguePairs: 1 }, 302, true)).toThrow();
  expect(() => checkedConnectedMiniJsonlCoverage({ ...exact, windows: 2 }, 302, true)).toThrow();
});

it("keeps SFT selected through the real dataset manifest and never reissues a completed pass", async () => {
  const root = await mkdtemp(resolve(tmpdir(), "omni-sft-dispatch-"));
  try {
    const repository = new BrainRepository(resolve(root, "brains"));
    await repository.initialize();
    const document = await repository.create({ ...DEFAULT_CONFIG, name: "SFT dispatch fixture" });
    const directory = resolve(root, "staged-learning-text");
    const selections = new BuildResourceSelectionStore(resolve(root, "selections.json"));
    const staging = new StagedLearningTextService({ directory, selections, resources: {} });
    const [set] = await staging.stageSftCatalog("instructions");
    const selected = await selections.get(set!.id);
    const dispatched: Record<string, unknown>[] = [];
    const worker = { request: async (method: string, params: Record<string, unknown>) => {
      if (method !== "ingest") throw new Error("Unexpected call: " + method);
      dispatched.push(params);
      return { transactionKey: params.transactionKey, source: { parameter_update_steps: 10,
        parameter_checksum_changed: true }, coverage: { discoveredFiles: 1, completedFiles: 1,
        rejectedFiles: 0, discoveredRecords: 10, processedRecords: 10, rejectedRecords: 0,
        trainedTokens: 625, tokenTimeMs: 500, tokenGoal: 625,
        processedBytes: set!.bytes, shards: 0, modalityCounts: { text: 10 }, errors: [], complete: true } };
    } } as unknown as EngineSupervisor;
    const service = new BrainService(repository, worker, undefined, undefined, undefined, undefined, directory);
    const manifest = await service.previewDataset(document.id, selected!.paths);
    const copy = await repository.create({ ...DEFAULT_CONFIG, name: "Copied SFT fixture" });
    await cloneLearningWorkspace(repository.brainDirectory(document.id), repository.brainDirectory(copy.id), document.id, copy.id);
    const replay = await service.ingestManifest(copy.id, manifest.id);
    expect(replay).toMatchObject({ paused: true, pauseReason: expect.stringMatching(/SFT.*original app/i) });
    expect(dispatched).toHaveLength(0);
    const apply = () => service.ingestManifest(document.id, manifest.id, "encode", undefined, undefined,
      false, 1, false, "sft-test", undefined, undefined, false, true);
    expect((await apply()).coverage).toMatchObject({ complete: true, trainedTokens: 625, tokenGoal: 625, tokenTimeMs: 500 });
    expect((await apply()).coverage).toMatchObject({ complete: true, trainedTokens: 625, tokenGoal: 625, tokenTimeMs: 500 });
    expect(dispatched).toHaveLength(1);
    expect(dispatched[0]?.path).toBe(await realpath(selected!.paths[0]!));
    expect(dispatched[0]).toMatchObject({ kind: "jsonl", supervisedFineTuning: true, allowReplay: true,
      transactionKey: expect.stringMatching(/^[0-9a-f]{64}$/) });
    expect(dispatched[0]).not.toHaveProperty("guidedBasicMemory");
  } finally { await rm(root, { recursive: true, force: true }); }
});
