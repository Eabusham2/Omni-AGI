/** Exact-source declaration, not a second copy of the native lesson corpus. */
import { createHash } from "node:crypto";
import inventory from "../../architecture/initial-origin-material-inventory-v1.json";
import { initialBakedMaterialInventory } from "./initialLearningMaterialInventory";

function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical);
  if (value !== null && typeof value === "object") return Object.fromEntries(
    Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
      .map(([key, child]) => [key, canonical(child)]));
  return value;
}

function sha256(value: unknown): string {
  return createHash("sha256").update(JSON.stringify(canonical(value)), "utf8").digest("hex");
}

export function declaredInitialNativeCurriculumReplay() {
  // This validates the generated inventory against both shipped Python sources.
  initialBakedMaterialInventory();
  const body = { format: "omni-native-origin-curriculum-replay" as const, version: 1 as const,
    id: "omni-native-origin-final-replay-1", sourceKind: "project-authored-declared-examples" as const,
    executedHostActions: false, preferenceLabels: false, rewardModel: false,
    curriculumId: inventory.curriculumId, curriculumSha256: inventory.curriculumSha256,
    sourceGroups: inventory.groups.map(group => ({ ...group })),
    recordsExpected: inventory.groups.reduce((total, group) => total + group.records, 0) };
  return { ...body, sha256: sha256(body) };
}

export type InitialNativeCurriculumReplayPack = ReturnType<typeof declaredInitialNativeCurriculumReplay>;

export function validateInitialNativeCurriculumReplayReceipt(
  receipt: Record<string, unknown>, pack: InitialNativeCurriculumReplayPack
): void {
  const { sha256: receiptSha256, ...body } = receipt;
  const groups = receipt.recordGroupsVisited as Record<string, unknown> | undefined;
  const action = receipt.actionTraining as Record<string, unknown> | undefined;
  const tool = receipt.toolCurriculum as Record<string, unknown> | undefined;
  const route = tool?.routeHeadTraining as Record<string, unknown> | undefined;
  const argumentsTraining = tool?.argumentSyntaxTraining as Record<string, unknown> | undefined;
  const executed = (result: Record<string, unknown> | undefined): boolean => Boolean(result
    && Number.isInteger(result.steps) && Number(result.steps) > 0
    && (result.applied === undefined || result.applied === true)
    && (result.rolledBack === undefined || result.rolledBack === false)
    && !["reason", "failure", "failureType"].some(key => Object.hasOwn(result, key)));
  if (receipt.format !== "omni-supplementary-capability-receipt" || receipt.version !== 1
      || receipt.packId !== pack.id || receipt.packSha256 !== pack.sha256
      || receipt.curriculumSha256 !== pack.curriculumSha256 || receipt.recordsVisited !== pack.recordsExpected
      || typeof receipt.originTrainingManifestSha256 !== "string" || !/^[a-f0-9]{64}$/.test(receipt.originTrainingManifestSha256)
      || !Array.isArray(receipt.sourceGroups) || sha256(receipt.sourceGroups) !== sha256(pack.sourceGroups)
      || groups?.actionExamples !== 34 || groups?.toolTrajectories !== 27 || groups?.negativeToolExamples !== 6
      || receipt.fullCurriculumReplay !== true || receipt.headOnlyMaintenance !== false
      || receipt.ordinaryMemoryAndCorticalLearning !== true || receipt.frozenOriginReplaced !== false
      || !action || action.examples !== 34 || !Number.isInteger(action.steps) || Number(action.steps) <= 0
      || action.applied !== true || action.rolledBack !== false || Object.hasOwn(action, "failure") || Object.hasOwn(action, "failureType")
      || tool?.recordsVisited !== 33 || tool?.perActionCoverage !== true
      || !executed(route) || route?.records !== 33 || !executed(argumentsTraining)
      || !Number.isInteger(argumentsTraining?.records) || Number(argumentsTraining?.records) < 1 || Number(argumentsTraining?.records) > 27
      || receipt.complete !== true || receipt.executedHostActions !== false
      || receipt.groundingEnabledByDeclaration !== false || sha256(body) !== receiptSha256) {
    throw new Error("The exact built-in finishing replay did not commit its complete ordinary-learning receipt.");
  }
}
