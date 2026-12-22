import { createHash } from "node:crypto";
import { EventEmitter } from "node:events";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { BuildInitializationPlanStore } from "../src/main/buildInitializationPlan";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { declaredInitialNativeCurriculumReplay, validateInitialNativeCurriculumReplayReceipt }
  from "../src/main/initialNativeCurriculumReplay";
import { DEFAULT_CONFIG } from "../src/shared/types";

function seal(body: Record<string, unknown>) {
  const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical)
    : value && typeof value === "object" ? Object.fromEntries(Object.entries(value).sort(([a], [b]) =>
      a < b ? -1 : a > b ? 1 : 0).map(([key, child]) => [key, canonical(child)])) : value;
  return { ...body, sha256: createHash("sha256").update(JSON.stringify(canonical(body))).digest("hex") };
}

function receipt() {
  const pack = declaredInitialNativeCurriculumReplay();
  return seal({ format: "omni-supplementary-capability-receipt", version: 1,
    packId: pack.id, packSha256: pack.sha256, curriculumSha256: pack.curriculumSha256,
    originTrainingManifestSha256: "a".repeat(64), recordsVisited: 67,
    actionTraining: { examples: 34, steps: 16, applied: true, rolledBack: false, calibrated: false },
    toolCurriculum: { recordsVisited: 33, perActionCoverage: true, ready: false,
      routeHeadTraining: { steps: 2, records: 33, ready: false },
      argumentSyntaxTraining: { steps: 2, records: 2, ready: false } },
    recordGroupsVisited: { actionExamples: 34, toolTrajectories: 27, negativeToolExamples: 6 },
    sourceGroups: pack.sourceGroups, fullCurriculumReplay: true, headOnlyMaintenance: false,
    ordinaryMemoryAndCorticalLearning: true, frozenOriginReplaced: false, complete: true,
    executedHostActions: false, groundingEnabledByDeclaration: false,
    candidateAccepted: true, parameterSteps: 21, protectedOwners: [] });
}

describe("exact built-in finishing replay", () => {
  const roots: string[] = [];
  afterEach(async () => { await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true }))); });

  it("uses the declaration independently produced by the stdlib-only native source", () => {
    const pack = declaredInitialNativeCurriculumReplay();
    expect(pack.recordsExpected).toBe(67);
    expect(pack.sourceGroups.map(group => [group.id, group.records])).toEqual([
      ["action-examples", 34], ["tool-trajectories", 27], ["negative-tool-examples", 6]
    ]);
    // Produced independently by the constructor-free Python source-data check.
    expect(pack.sha256).toBe("6410880ec6744e0f42f70367d29cac4012776376106e1243533acbc07b0080a0");
    expect(pack).not.toHaveProperty("records");
  });

  it("rejects head-only, incomplete, unbound and tampered receipts even when their envelope hashes are valid", () => {
    const pack = declaredInitialNativeCurriculumReplay();
    expect(() => validateInitialNativeCurriculumReplayReceipt(receipt(), pack)).not.toThrow();
    for (const changed of [{ headOnlyMaintenance: true }, { recordsVisited: 66 },
      { originTrainingManifestSha256: null }, { sourceGroups: [] }, { complete: false }]) {
      const { sha256: _sha, ...body } = receipt();
      expect(() => validateInitialNativeCurriculumReplayReceipt(seal({ ...body, ...changed }), pack)).toThrow();
    }
    expect(() => validateInitialNativeCurriculumReplayReceipt({ ...receipt(), sha256: "0".repeat(64) }, pack)).toThrow();
  });

  it("rejects hash-valid false-complete action updates without demanding calibration success", () => {
    const pack = declaredInitialNativeCurriculumReplay();
    expect(() => validateInitialNativeCurriculumReplayReceipt(receipt(), pack)).not.toThrow();
    for (const changed of [{ steps: 0 }, { applied: false }, { rolledBack: true },
      { failureType: "RuntimeError" }, { failure: "declined" }]) {
      const { sha256: _sha, ...body } = receipt();
      const actionTraining = { examples: 34, steps: 16, applied: true, rolledBack: false, calibrated: false, ...changed };
      expect(() => validateInitialNativeCurriculumReplayReceipt(seal({ ...body, actionTraining }), pack)).toThrow();
    }
  });

  it("rejects unexecuted tool updates and impossible counts without imposing readiness thresholds", () => {
    const pack = declaredInitialNativeCurriculumReplay();
    expect(() => validateInitialNativeCurriculumReplayReceipt(receipt(), pack)).not.toThrow();
    for (const [key, changed] of [["routeHeadTraining", { steps: 0, reason: "learning-rate-zero" }],
      ["routeHeadTraining", { records: 32 }], ["argumentSyntaxTraining", { steps: 0 }],
      ["argumentSyntaxTraining", { records: 0 }], ["argumentSyntaxTraining", { records: 28 }],
      ["argumentSyntaxTraining", { reason: "no-schema-valid-argument-records" }]] as const) {
      const { sha256: _sha, ...body } = receipt();
      const toolCurriculum = { recordsVisited: 33, perActionCoverage: true, ready: false,
        routeHeadTraining: { steps: 2, records: 33, ready: false },
        argumentSyntaxTraining: { steps: 2, records: 2, ready: false },
        [key]: Object.assign({ steps: 2, records: key === "routeHeadTraining" ? 33 : 2, ready: false }, changed) };
      expect(() => validateInitialNativeCurriculumReplayReceipt(seal({ ...body, toolCurriculum }), pack)).toThrow();
    }
  });

  it("requires the owned completed source plan and verifies the real saved native receipt before returning", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-final-replay-main-"));
    roots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Replay receipt fixture" }, { initializing: true });
    const plans = new BuildInitializationPlanStore(repository);
    await plans.create(brain.id, { hardwareTier: "micro", modalities: [], origin: "ground-up" }, [
      { kind: "selection", selectionId: "ordinary" },
      { kind: "selection", selectionId: "sft-01234567-0000-4000-8000-0123456789ab" }
    ]);
    const engine = new EventEmitter() as EngineSupervisor;
    let publish = false;
    const request = vi.fn(async (method: string, params: { pack: { sha256: string }; storagePath: string }) => {
      expect(method).toBe("learn_capability_pack");
      const saved = receipt();
      if (publish) {
        await mkdir(join(params.storagePath, "engine"), { recursive: true });
        await writeFile(join(params.storagePath, "engine/brain.json"), JSON.stringify({
          supplementary_capability_receipts: { [params.pack.sha256]: saved }
        }));
      }
      return { brainId: brain.id, committed: true, capabilityPack: saved };
    });
    Object.assign(engine, { request });
    const service = new BrainService(repository, engine);
    vi.spyOn(service, "resumeFoundation").mockImplementation(async () => repository.get(brain.id));
    await expect(service.teachInitialNativeCurriculumReplay(brain.id)).rejects.toThrow(/completed, owned/i);
    expect(request).not.toHaveBeenCalled();
    await plans.foundationReady(brain.id);
    await expect(service.teachInitialNativeCurriculumReplay(brain.id)).rejects.toThrow(/completed, owned/i);
    await plans.taskState(brain.id, "ordinary", "complete");
    await expect(service.teachInitialCapabilities(brain.id)).rejects.toThrow(/completed, owned/i);
    await expect(service.teachInitialNativeCurriculumReplay(brain.id)).rejects.toThrow(/actual committed native receipt/i);
    publish = true;
    await expect(service.teachInitialNativeCurriculumReplay(brain.id)).resolves.toMatchObject({ recordsVisited: 67 });
    expect((await repository.get(brain.id)).readiness.state).toBe("initializing");
  });
});
