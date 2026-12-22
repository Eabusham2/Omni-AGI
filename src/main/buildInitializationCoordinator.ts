import type {
  BrainDocument,
  CreateBrainRequest,
  RuntimeJob,
  RuntimeJobEvent
} from "../shared/types";
import type { EngineEvent } from "./engineSupervisor";
import { BrainRepository } from "./brainRepository";
import { BrainService, hasMiniPrimaryKvPreference, RuntimeJobManager } from "./brainService";
import {
  BuildInitializationPlanStore,
  canTeachSharedLessons,
  isInitialSft,
  type BuildInitializationPlan,
  type InitialLearningTask,
  type InitialResourceReference
} from "./buildInitializationPlan";
import { BuildResourceSelectionStore } from "./buildResourceSelections";
import { isSftSelectionId } from "./sftSelection";
import { trainingTokenTotals, type TrainingTokenTotals } from "../shared/trainingTelemetry";
import { randomUUID } from "node:crypto";
import { performance } from "node:perf_hooks";
import { TrainingEventRecorder } from "./trainingEventRecorder";
import { engineBuildProgressEvent, hostCommittedBuildProgressEvent } from "./buildProgressEvents";
import type { PersonalizedBuildMaterialService } from "./personalizedBuildMaterial";

export interface InitialLearningProgress {
  progress: number;
  label: string;
  job: RuntimeJob;
}

const terminalStates = new Set<RuntimeJob["state"]>([
  "complete",
  "failed",
  "cancelled"
]);
const TELEMETRY_PERSIST_INTERVAL_MS = 5_000;

function taskError(job: RuntimeJob): Error {
  if (job.state === "cancelled") {
    return new Error("Initial learning was cancelled and can be retried.");
  }
  return new Error(job.error || "Initial learning did not complete.");
}

function webTaskCompletionError(job: RuntimeJob): Error | undefined {
  const output =
    typeof job.output === "object" && job.output !== null && !Array.isArray(job.output)
      ? job.output as Record<string, unknown>
      : undefined;
  const coverage =
    typeof output?.coverage === "object" &&
    output.coverage !== null &&
    !Array.isArray(output.coverage)
      ? output.coverage as Record<string, unknown>
      : undefined;
  if (output?.stopped === true) {
    return new Error(
      "Initial web learning paused before complete crawl coverage was committed."
    );
  }
  if (coverage?.complete !== true) {
    return new Error(
      "Initial web learning ended without complete crawl coverage."
    );
  }
  return undefined;
}

function initialReferences(request: CreateBrainRequest): InitialResourceReference[] {
  return (request.initialResources ?? []).map((resource) => {
    if (resource.kind === "selection") {
      return { kind: "selection", selectionId: resource.selectionId };
    }
    return { kind: "web", url: resource.url };
  });
}

/**
 * Owns the durable handoff from ground-up neural-core construction through every
 * selected first-learning task. Renderer reloads are irrelevant: all source
 * references, crawl IDs, dataset cursors, and retry state live in main-owned
 * stores before the newly created mind can be returned to the UI.
 */
export class BuildInitializationCoordinator {
  private readonly active = new Map<string, Promise<BrainDocument>>();
  private readonly trainingLog: TrainingEventRecorder;
  private readonly buildLogOperations = new Map<string, { id: string; startedAt: string; started: number }>();
  private pendingCreates = 0;

  constructor(
    private readonly repository: BrainRepository,
    private readonly service: BrainService,
    private readonly jobs: RuntimeJobManager,
    private readonly selections: BuildResourceSelectionStore,
    private readonly plans = new BuildInitializationPlanStore(repository),
    private readonly personalized?: Pick<PersonalizedBuildMaterialService, "retire">,
    private readonly recordPersonalizedInitial?: (brainId: string, selectionId: string) => Promise<void>
  ) {
    this.trainingLog = new TrainingEventRecorder(typeof repository.appendJournalProjection === "function"
      ? (brainId, entries) => repository.appendJournalProjection(brainId, entries) : undefined);
  }

  private buildOperation(brainId: string) {
    let operation = this.buildLogOperations.get(brainId);
    if (!operation) { operation = { id: `build-${randomUUID()}`, startedAt: new Date().toISOString(), started: performance.now() };
      this.buildLogOperations.set(brainId, operation); }
    return operation;
  }

  private recordFoundation(brainId: string, event: EngineEvent): void {
    // Only a persisted owner or the explicit current retry/recovery can bind it.
    if (!brainId || event.type !== "build-progress" || event.brainId && event.brainId !== brainId) return;
    const operation = this.buildOperation(brainId);
    this.trainingLog.observeBuild(operation.id, engineBuildProgressEvent({ event, brainId,
      sequence: event.sequence ?? 0, fallbackLabel: "Building native core",
      timing: { startedAt: operation.startedAt, updatedAt: new Date().toISOString(), elapsedMs: Math.max(0, performance.now() - operation.started) } }));
  }

  /**
   * True from the first synchronous edge of a fresh Build until its durable
   * neural core and selected initial learning have completed or failed.
   *
   * This intentionally starts before a brain id exists: core construction and
   * verification also use the one serial neural worker and must not queue
   * behind prompt-free cognition for an older instance.
   */
  isBusy(): boolean {
    return this.pendingCreates > 0 || this.active.size > 0;
  }

  trainingLogWarning(brainId: string): string | undefined { return this.trainingLog.warning(brainId); }

  async create(
    request: CreateBrainRequest,
    onFoundationProgress?: (event: EngineEvent) => void,
    onLearningProgress?: (event: InitialLearningProgress) => void
  ): Promise<BrainDocument> {
    this.pendingCreates += 1;
    let brainId = "";
    try {
      const brain = await this.service.create(
        request,
        event => { this.recordFoundation(brainId, event); onFoundationProgress?.(event); },
        async (persisted, foundation) => {
          brainId = persisted.id;
          this.buildOperation(brainId);
          await this.plans.create(
            persisted.id,
            foundation,
            initialReferences(request)
          );
          this.jobs.beginInitialization(persisted.id);
          const plan = await this.plans.get(persisted.id);
          for (const task of plan?.tasks ?? []) {
            if (task.kind !== "selection") continue;
            await this.claimTask(persisted.id, task);
          }
        }
      );
      brainId ||= brain.id;
      await this.plans.foundationReady(brain.id);
      return await this.run(brain, onFoundationProgress, onLearningProgress);
    } catch (error) {
      if (brainId) await this.recordFailure(brainId, error);
      throw error;
    } finally {
      await this.trainingLog.flush();
      if (brainId) this.buildLogOperations.delete(brainId);
      this.pendingCreates = Math.max(0, this.pendingCreates - 1);
    }
  }

  async complete(brainId: string): Promise<BrainDocument> {
    const brain = await this.repository.get(brainId);
    if (brain.readiness.state === "ready") return brain;
    if (!hasMiniPrimaryKvPreference(brain.config)) return this.completePlan(brain);
    const existing = this.active.get(brainId);
    if (existing) return existing;
    const operation = this.service.withMiniPrimaryKvBuild(brain, () => this.completePlan(brain));
    this.active.set(brainId, operation);
    try { return await operation; }
    finally { if (this.active.get(brainId) === operation) this.active.delete(brainId); }
  }

  private async teachSharedLessons(plan: BuildInitializationPlan): Promise<void> {
    // Both the manuals and the original 67 examples can update the shared
    // language representation. Commit them before response-only fine-tuning.
    if (!canTeachSharedLessons(plan)) throw new Error("Ordinary initial learning must finish before built-in lessons.");
    await this.service.teachInitialDocumentation(plan.brainId);
    await this.service.teachInitialNativeCurriculumReplay(plan.brainId);
    await this.plans.update(plan.brainId, current => {
      if (current.attempt !== plan.attempt || current.sharedLessons !== "pending" || !canTeachSharedLessons(current))
        throw new Error("The initial learning plan changed during built-in lessons.");
      return { ...current, sharedLessons: "complete" };
    });
  }

  private async completePlan(brain: BrainDocument, retireMini = hasMiniPrimaryKvPreference(brain.config)): Promise<BrainDocument> {
    const brainId = brain.id;
    if (brain.readiness.state === "ready") return brain;
    if (retireMini !== hasMiniPrimaryKvPreference(brain.config)) throw new Error("Mini Build's original disk-backed runtime choice changed.");
    const plan = await this.plans.get(brainId);
    if (!plan || plan.phase !== "initial-learning") {
      throw new Error("Initial neural learning has not reached a recoverable completion point.");
    }
    if (plan.tasks.some((task) => task.state !== "complete")) {
      throw new Error("Initial neural learning is still running or requires retry.");
    }
    // Without SFT, the shared lessons run immediately after ordinary study.
    // A pre-upgrade plan may have already started its original finishing pass.
    if (plan.sharedLessons === "pending") await this.teachSharedLessons(plan);
    if (plan.sharedLessons === undefined) await this.service.teachInitialDocumentation(brainId);
    // Fit the guarded action, route and argument heads to the final features.
    await this.service.teachInitialCapabilities(brainId);
    if (plan.sharedLessons === undefined) await this.service.teachInitialNativeCurriculumReplay(brainId);
    // Commit the exact profile baseline only after its ordinary initial lesson
    // and all other initial learning succeeded, while the frozen source still
    // exists. A metadata refusal leaves initialization recoverable for retry.
    for (const task of plan.tasks) if (task.kind === "selection")
      await this.recordPersonalizedInitial?.(brainId, task.selectionId);
    const completed = await this.repository.completeInitialization(brainId,
      retireMini ? current => this.service.retireMiniPrimaryKvBuild(current) : undefined);
    this.jobs.completeInitialization(brainId);
    await Promise.allSettled([
      ...plan.tasks
        .filter((task) => task.kind === "selection")
        .map(async (task) => {
          await this.personalized?.retire(task.selectionId);
          // Ordinary source roots and completed consumer references remain
          // available to other Builds/Learn and to each owner's replay cursor.
          // Personalized snapshots alone are retired by their private owner.
        }),
      this.plans.remove(brainId)
    ]);
    return completed;
  }

  async retry(
    brainId: string,
    onFoundationProgress?: (event: EngineEvent) => void,
    onLearningProgress?: (event: InitialLearningProgress) => void
  ): Promise<BrainDocument> {
    const current = await this.repository.get(brainId);
    if (current.readiness.state === "ready") return current;
    const active = this.active.get(brainId);
    if (active && hasMiniPrimaryKvPreference(current.config)) return active;
    try {
      await this.ensurePlan(current);
      await this.plans.retry(brainId);
      const brain = await this.repository.retryInitialization(brainId);
      this.jobs.beginInitialization(brainId);
      return await this.run(
        brain,
        onFoundationProgress,
        onLearningProgress
      );
    } catch (error) {
      await this.recordFailure(brainId, error);
      throw error;
    }
  }

  async recoverAll(
    onError: (brainId: string, error: unknown) => void = () => undefined,
    onFoundationProgress?: (brainId: string, event: EngineEvent) => void,
    onLearningProgress?: (brainId: string, event: InitialLearningProgress) => void,
    onComplete?: (brainId: string, brain: BrainDocument) => void
  ): Promise<void> {
    const initializing: string[] = [];
    for (const summary of await this.repository.list()) {
      const brain = await this.repository.get(summary.id);
      if (brain.readiness.state === "initializing") initializing.push(brain.id);
    }
    // A single neural worker serializes mutations, and foundations can each
    // consume most available unified memory. Deterministic one-at-a-time
    // recovery prevents several interrupted 1B/3B builds from loading in
    // parallel and exhausting RAM before the resource planner can react.
    for (const brainId of initializing) {
      try {
        const brain = await this.repository.get(brainId);
        await this.ensurePlan(brain);
        this.jobs.beginInitialization(brainId);
        await this.plans.update(brainId, (current) => ({
          ...current,
          tasks: current.tasks.map((task) =>
            task.state === "running"
              ? { ...task, state: "pending", error: undefined }
              : task
          )
        }));
        const completed = await this.run(
          brain,
          (event) => onFoundationProgress?.(brainId, event),
          (event) => onLearningProgress?.(brainId, event)
        );
        onComplete?.(brainId, completed);
      } catch (error) {
        await this.recordFailure(brainId, error);
        onError(brainId, error);
      }
    }
  }

  private async run(
    brain: BrainDocument,
    onFoundationProgress?: (event: EngineEvent) => void,
    onLearningProgress?: (event: InitialLearningProgress) => void
  ): Promise<BrainDocument> {
    const brainId = brain.id;
    const existing = this.active.get(brainId);
    if (existing) return existing;
    const operation = this.runUnlocked(
      brain,
      onFoundationProgress,
      onLearningProgress
    );
    this.active.set(brainId, operation);
    try {
      return await operation;
    } finally {
      if (this.active.get(brainId) === operation) this.active.delete(brainId);
      await this.trainingLog.flush(); this.buildLogOperations.delete(brainId);
    }
  }

  private async runUnlocked(
    brain: BrainDocument,
    onFoundationProgress?: (event: EngineEvent) => void,
    onLearningProgress?: (event: InitialLearningProgress) => void
  ): Promise<BrainDocument> {
    const run = () => this.runPlan(brain, onFoundationProgress, onLearningProgress);
    return hasMiniPrimaryKvPreference(brain.config) ? this.service.withMiniPrimaryKvBuild(brain, run) : run();
  }

  private async runPlan(brain: BrainDocument, onFoundationProgress?: (event: EngineEvent) => void,
    onLearningProgress?: (event: InitialLearningProgress) => void): Promise<BrainDocument> {
    const { id: brainId } = brain;
    const miniBuild = hasMiniPrimaryKvPreference(brain.config);
    let plan = await this.requiredPlan(brainId);
    if (plan.phase === "failed") {
      throw new Error(plan.failure?.message ?? "Initialization requires retry.");
    }
    if (plan.phase === "foundation") {
      await this.service.resumeFoundation(
        brainId,
        plan.foundation,
        event => { this.recordFoundation(brainId, event); onFoundationProgress?.(event); }
      );
      plan = await this.plans.foundationReady(brainId);
    } else if (miniBuild && plan.tasks.some(task => task.state !== "complete")) {
      await this.service.reopenMiniPrimaryKvBuild(brain, plan.foundation);
    }
    // Count already-staged answer targets without opening a file or scanning
    // a stream just to display its total. A missing denominator stays unknown.
    const remainingTokens = new Map<number, number>();
    let remaining = 0;
    for (let i = plan.tasks.length - 1; i >= 0; i--) {
      const task = plan.tasks[i]!;
      remainingTokens.set(i, remaining);
      if (task.kind !== "selection" || !isInitialSft(task)) break;
      const targets = (await this.selections.get(task.selectionId))?.sftTokens;
      if (!targets) break;
      remaining += targets;
    }
    for (let index = 0; index < plan.tasks.length; index += 1) {
      plan = await this.requiredPlan(brainId);
      const task = plan.tasks[index]!;
      if (task.state === "complete") continue;
      if (plan.sharedLessons === "pending" && isInitialSft(task)) await this.teachSharedLessons(plan);
      await this.runTask(
        brainId,
        task,
        index,
        plan.tasks.length,
        onLearningProgress,
        trainingTokenTotals(plan.tasks.slice(0, index).map(previous => previous.telemetry)),
        remainingTokens.get(index)
      );
    }
    const completed = await this.completePlan(await this.repository.get(brainId), miniBuild);
    const operation = this.buildOperation(brainId);
    this.trainingLog.observeBuild(operation.id, hostCommittedBuildProgressEvent({ brainId, sequence: 0,
      timing: { startedAt: operation.startedAt, updatedAt: new Date().toISOString(), elapsedMs: Math.max(0, performance.now() - operation.started) } }));
    await this.trainingLog.flush(); this.buildLogOperations.delete(brainId);
    return completed;
  }

  private async runTask(
    brainId: string,
    task: InitialLearningTask,
    index: number,
    total: number,
    onProgress: ((event: InitialLearningProgress) => void) | undefined,
    prior: Partial<TrainingTokenTotals>,
    laterTokens: number | undefined
  ): Promise<void> {
    await this.plans.taskState(brainId, task.id, "running", {
      ...(task.kind === "selection" && task.manifestId
        ? { manifestId: task.manifestId }
        : {})
    });
    let job: RuntimeJob;
    if (task.kind === "web") {
      job = this.jobs.startCrawl({ ...task.request, resume: true });
    } else {
      const selection = await this.claimTask(brainId, task);
      const policy = isSftSelectionId(selection.sourceId ?? selection.id) ? "encode" : "pretrain";
      if (selection.state === "complete") {
        await this.plans.taskState(brainId, task.id, "complete", {
          manifestId: selection.manifestId
        });
        return;
      }
      if (selection.manifestId) {
        job = this.jobs.startIngestion({
          brainId,
          manifestId: selection.manifestId,
          policy,
          epochs: 1,
          resume: true
        }, task.telemetry);
      } else {
        job = this.jobs.startBuildResource(
          {
            brainId,
            selectionId: task.selectionId,
            policy,
            epochs: 1
          },
          selection.paths,
          async (manifestId) => {
            await this.selections.commitManifest(task.selectionId, manifestId);
            await this.plans.taskState(brainId, task.id, "running", { manifestId });
          },
          async () => {
            await this.selections.complete(task.selectionId);
            const current = await this.selections.get(task.selectionId);
            await this.plans.taskState(brainId, task.id, "complete", {
              manifestId: current?.manifestId
            });
          },
          task.telemetry
        );
      }
      await this.selections.attachRuntimeJob(task.selectionId, job.id);
    }

    let pendingTelemetry = job.telemetry;
    let lastTelemetryPersistedAt = task.telemetry
      ? Date.parse(task.telemetry.updatedAt)
      : 0;
    let telemetryWrites: Promise<void> = Promise.resolve();
    const persistTelemetry = (changed: RuntimeJob, force = false): void => {
      if (!changed.telemetry) return;
      pendingTelemetry = changed.telemetry;
      const updatedAt = Date.parse(changed.telemetry.updatedAt);
      const due =
        force ||
        changed.telemetry.stage === "checkpoint" ||
        !Number.isFinite(lastTelemetryPersistedAt) ||
        lastTelemetryPersistedAt <= 0 ||
        updatedAt - lastTelemetryPersistedAt >= TELEMETRY_PERSIST_INTERVAL_MS;
      if (!due) return;
      const snapshot = pendingTelemetry;
      pendingTelemetry = undefined;
      lastTelemetryPersistedAt = updatedAt;
      telemetryWrites = telemetryWrites
        .catch(() => undefined)
        .then(() => this.plans.taskTelemetry(brainId, task.id, snapshot))
        .then(() => undefined);
    };
    const flushTelemetry = async (): Promise<void> => {
      if (pendingTelemetry) {
        persistTelemetry({ ...job, telemetry: pendingTelemetry }, true);
      }
      // Operational telemetry must not make authoritative learning fail. The
      // next worker event or recovery run can safely replace a missed sample.
      await telemetryWrites.catch(() => undefined);
    };
    const reportProgress = (changed: RuntimeJob): void => {
      persistTelemetry(changed, terminalStates.has(changed.state));
      // Persist per-source readings; only the Build display combines them.
      const telemetry = changed.telemetry && {
        ...changed.telemetry,
        ...(prior.trainedTokens ? trainingTokenTotals([prior, changed.telemetry]) : {})
      };
      if (telemetry && index + 1 < total) {
        if (laterTokens !== undefined && telemetry.tokenGoal) telemetry.tokenGoal += laterTokens;
        else delete telemetry.tokenGoal;
      }
      onProgress?.({
        progress: (index + changed.progress) / Math.max(1, total),
        label: changed.label,
        job: telemetry ? { ...changed, telemetry } : changed
      });
    };
    const relay = ({ job: changed }: RuntimeJobEvent): void => {
      if (changed.id === job.id) reportProgress(changed);
    };
    this.jobs.on("event", relay);
    try {
      // Job creation/running and very early record events can occur before the
      // coordinator subscribes. Publish the current snapshot immediately so a
      // retry overlay never disappears while the durable job is still active.
      reportProgress(this.jobs.list(brainId).find(current => current.id === job.id) ?? job);
      const finished = await this.jobs.wait(job.id, undefined, 0);
      persistTelemetry(finished, true);
      await flushTelemetry();
      if (!terminalStates.has(finished.state) || finished.state !== "complete") {
        throw taskError(finished);
      }
      if (task.kind === "selection") {
        const selection = await this.selections.get(task.selectionId);
        if (!selection?.manifestId) {
          throw new Error("Initial dataset training completed without a committed manifest.");
        }
        if (selection.state !== "complete") await this.selections.complete(task.selectionId);
        await this.plans.taskState(brainId, task.id, "complete", {
          manifestId: selection.manifestId
        });
      } else {
        const incompleteWeb = webTaskCompletionError(finished);
        if (incompleteWeb) throw incompleteWeb;
        await this.plans.taskState(brainId, task.id, "complete");
      }
    } catch (error) {
      await flushTelemetry();
      await this.plans.taskState(brainId, task.id, "failed", { error });
      if (task.kind === "selection") {
        // RuntimeJob ids are process-local. Preserve the claimed paths and
        // manifest/cursor for retry, but never leave a failed job looking
        // active in the durable pending-resource index.
        await this.selections
          .releaseForRetry(task.selectionId, brainId)
          .catch(() => undefined);
      }
      throw error;
    } finally {
      this.jobs.off("event", relay);
      await flushTelemetry();
    }
  }

  private async requiredPlan(brainId: string): Promise<BuildInitializationPlan> {
    const plan = await this.plans.get(brainId);
    if (!plan) throw new Error("This mind has no initialization recovery plan.");
    return plan;
  }

  private async claimTask(brainId: string, task: Extract<InitialLearningTask, { kind: "selection" }>) {
    const selection = await this.selections.claim(task.selectionId, brainId);
    if (selection.id !== task.selectionId) {
      // Keep the task ID stable for old recovery records, but commit its exact
      // consumer reference before any manifest creation or neural work.
      await this.plans.update(brainId, current => ({ ...current, tasks: current.tasks.map(item =>
        item.id === task.id && item.kind === "selection" ? { ...item, selectionId: selection.id, manifestId: selection.manifestId } : item) }));
      task.selectionId = selection.id;
      task.manifestId = selection.manifestId;
    }
    return selection;
  }

  private async ensurePlan(brain: BrainDocument): Promise<BuildInitializationPlan> {
    const existing = await this.plans.get(brain.id);
    if (existing) return existing;
    const seed = brain.readiness.recovery;
    if (!seed) {
      throw new Error(
        "Initialization recovery metadata is missing. This incomplete instance can be safely deleted and rebuilt."
      );
    }
    return this.plans.create(brain.id, seed.foundation, seed.resources);
  }

  private async recordFailure(brainId: string, error: unknown): Promise<void> {
    const plan = await this.plans.get(brainId).catch(() => undefined);
    const phase = plan?.phase === "foundation" ? "foundation" : "initial-learning";
    if (plan) await this.plans.fail(brainId, phase, error).catch(() => undefined);
    if (plan) {
      await Promise.allSettled(
        plan.tasks
          .filter(
            (task): task is Extract<InitialLearningTask, { kind: "selection" }> =>
              task.kind === "selection" && task.state !== "complete"
          )
          .map((task) => this.selections.releaseForRetry(task.selectionId, brainId))
      );
    }
    await this.repository.failInitialization(brainId, phase, error).catch(() => undefined);
    this.jobs.completeInitialization(brainId);
  }
}
