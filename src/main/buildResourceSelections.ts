import { createHash, randomUUID } from "node:crypto";
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { dirname, isAbsolute, relative, sep } from "node:path";
import type { BuildResourceSelection } from "../shared/types";

const SAFE_ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;

export interface StoredBuildResourceSelection extends BuildResourceSelection {
  paths: string[];
  createdAt: string;
  updatedAt: string;
  state: "selected" | "preparing" | "training" | "retryable" | "complete";
  brainId?: string;
  runtimeJobId?: string;
  manifestId?: string;
  /** Additional consumers reference one physical source, never its mutable cursor. */
  sourceId?: string;
  /** A later Learn task has its own manifest and progress, even on the same brain. */
  learningTaskId?: string;
  /** Private pairing owner; this is never returned by the Studio picker. */
  mobileDeviceId?: string;
}

interface StoredSelectionDocument {
  schemaVersion: 1;
  selections: StoredBuildResourceSelection[];
}

function cloneSelection(
  selection: StoredBuildResourceSelection
): StoredBuildResourceSelection {
  return { ...selection, paths: [...selection.paths], ...(selection.starterMaterial ? { starterMaterial: { ...selection.starterMaterial } } : {}) };
}

function validateSelection(value: unknown): StoredBuildResourceSelection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error("A pending Build resource is invalid.");
  }
  const selection = value as Record<string, unknown>;
  const starter = selection.starterMaterial as Record<string, unknown> | undefined;
  if (
    typeof selection.id !== "string" ||
    !SAFE_ID.test(selection.id) ||
    !["files", "folder"].includes(String(selection.kind)) ||
    typeof selection.label !== "string" ||
    !selection.label.trim() ||
    (starter !== undefined && (!starter || typeof starter !== "object" || Array.isArray(starter) ||
      Object.keys(starter).sort().join(",") !== "id,tier" || typeof starter.id !== "string" ||
      !SAFE_ID.test(starter.id) || !["small", "medium", "large"].includes(String(starter.tier)))) ||
    selection.label.length > 512 ||
    !Number.isSafeInteger(selection.itemCount) ||
    Number(selection.itemCount) < 1 ||
    (selection.bytes !== undefined &&
      (!Number.isSafeInteger(selection.bytes) || Number(selection.bytes) < 0)) ||
    (selection.fileCount !== undefined &&
      (!Number.isSafeInteger(selection.fileCount) || Number(selection.fileCount) < 0)) ||
    !Array.isArray(selection.paths) ||
    selection.paths.length !== selection.itemCount ||
    selection.paths.some(
      (path) =>
        typeof path !== "string" ||
        !isAbsolute(path) ||
        path.includes("\0")
    ) ||
    typeof selection.createdAt !== "string" ||
    !Number.isFinite(Date.parse(selection.createdAt)) ||
    typeof selection.updatedAt !== "string" ||
    !Number.isFinite(Date.parse(selection.updatedAt)) ||
    !["selected", "preparing", "training", "retryable", "complete"].includes(
      String(selection.state)
    ) ||
    (selection.brainId !== undefined &&
      (typeof selection.brainId !== "string" || !SAFE_ID.test(selection.brainId))) ||
    (selection.runtimeJobId !== undefined &&
      (typeof selection.runtimeJobId !== "string" || !SAFE_ID.test(selection.runtimeJobId))) ||
    (selection.manifestId !== undefined &&
      (typeof selection.manifestId !== "string" || !SAFE_ID.test(selection.manifestId))) ||
    (selection.learningTaskId !== undefined &&
      (typeof selection.learningTaskId !== "string" || !SAFE_ID.test(selection.learningTaskId))) ||
    (selection.sourceId !== undefined &&
      (typeof selection.sourceId !== "string" || !SAFE_ID.test(selection.sourceId) || selection.sourceId === selection.id ||
        selection.state === "selected" || selection.mobileDeviceId !== undefined || selection.id.startsWith("personalized-"))) ||
    (selection.mobileDeviceId !== undefined && (typeof selection.mobileDeviceId !== "string" ||
      !SAFE_ID.test(selection.mobileDeviceId) || selection.kind !== "files" || selection.paths.length !== 1 ||
      selection.learningTaskId !== undefined))
  ) {
    throw new Error("A pending Build resource is invalid.");
  }
  const state = selection.state as StoredBuildResourceSelection["state"];
  const brainId = selection.brainId as string | undefined;
  const runtimeJobId = selection.runtimeJobId as string | undefined;
  const manifestId = selection.manifestId as string | undefined;
  if (
    (state === "selected" && (brainId || runtimeJobId || manifestId || selection.learningTaskId)) ||
    (state !== "selected" && !brainId) ||
    (state === "retryable" && runtimeJobId) ||
    ((state === "training" || state === "complete") && !manifestId)
  ) {
    throw new Error("A pending Build resource has an invalid lifecycle.");
  }
  return {
    id: selection.id,
    kind: selection.kind as BuildResourceSelection["kind"],
    label: selection.label,
    ...(starter ? { starterMaterial: { id: String(starter.id), tier: starter.tier as import("../shared/starterMaterials").StarterMaterialTier } } : {}),
    itemCount: Number(selection.itemCount),
    ...(selection.bytes !== undefined ? { bytes: Number(selection.bytes) } : {}),
    ...(typeof selection.sftTokens === "number" && Number.isSafeInteger(selection.sftTokens) && selection.sftTokens > 0
      ? { sftTokens: selection.sftTokens } : {}),
    ...(selection.fileCount !== undefined
      ? { fileCount: Number(selection.fileCount) }
      : {}),
    paths: [...selection.paths] as string[],
    createdAt: new Date(selection.createdAt).toISOString(),
    updatedAt: new Date(selection.updatedAt).toISOString(),
    state,
    ...(brainId ? { brainId } : {}),
    ...(runtimeJobId
      ? { runtimeJobId }
      : {}),
    ...(manifestId ? { manifestId } : {}),
    ...(selection.sourceId ? { sourceId: selection.sourceId as string } : {}),
    ...(selection.mobileDeviceId ? { mobileDeviceId: selection.mobileDeviceId as string } : {}),
    ...(selection.learningTaskId ? { learningTaskId: selection.learningTaskId as string } : {})
  };
}

/**
 * App-owned, non-neural staging metadata. Paths remain in the main process;
 * the renderer sees only labels/counts and stable selection IDs. Persisting
 * this small index prevents a renderer reload from silently dropping a large
 * folder before its deterministic manifest has been committed.
 */
export class BuildResourceSelectionStore {
  private readonly selections = new Map<string, StoredBuildResourceSelection>();
  private initialization?: Promise<void>;
  private writeQueue: Promise<void> = Promise.resolve();

  constructor(private readonly path: string, private readonly mobileRoot?: string) {}

  private hasMobileCustody(selection: StoredBuildResourceSelection): boolean {
    return selection.mobileDeviceId !== undefined || Boolean(this.mobileRoot && selection.paths.some(path => {
      const child = relative(this.mobileRoot!, path);
      return child === "" || (!isAbsolute(child) && child !== ".." && !child.startsWith(`..${sep}`));
    }));
  }

  private hasPrivateCustody(selection: StoredBuildResourceSelection): boolean {
    return selection.id.startsWith("personalized-") || this.hasMobileCustody(selection);
  }

  private sourceFor(selection: StoredBuildResourceSelection): StoredBuildResourceSelection {
    const source = selection.sourceId ? this.selections.get(selection.sourceId) : selection;
    if (!source || source.sourceId || selection.sourceId && (this.hasPrivateCustody(source) || this.hasPrivateCustody(selection) ||
        source.kind !== selection.kind || source.paths.length !== selection.paths.length ||
        source.paths.some((path, index) => path !== selection.paths[index])))
      throw new Error("The shared Build resource source reference is invalid.");
    return source;
  }

  private hasReferences(id: string): boolean {
    return [...this.selections.values()].some(selection => selection.sourceId === id);
  }

  async isMobileSelection(id: string): Promise<boolean> {
    await this.initialize();
    const selection = this.selections.get(id);
    return !!selection && this.hasMobileCustody(selection);
  }

  async listMobileSelections(deviceId: string): Promise<{ id: string; name: string; bytes: number }[]> {
    await this.initialize();
    return [...this.selections.values()]
      .filter(item => item.mobileDeviceId === deviceId && item.state === "selected" && item.bytes !== undefined)
      .sort((left, right) => left.createdAt.localeCompare(right.createdAt))
      .map(item => ({ id: item.id, name: item.label, bytes: item.bytes! }));
  }

  async list(): Promise<BuildResourceSelection[]> {
    await this.initialize();
    return [...this.selections.values()]
      .filter((selection) => !selection.sourceId && !this.hasPrivateCustody(selection))
      .sort((left, right) => left.createdAt.localeCompare(right.createdAt))
      .map(({
        paths: _paths,
        createdAt: _createdAt,
        updatedAt: _updatedAt,
        state: _state,
        brainId: _brainId,
        runtimeJobId: _runtimeJobId,
        manifestId: _manifestId,
        sourceId: _sourceId,
        learningTaskId: _learningTaskId,
        mobileDeviceId: _mobileDeviceId,
        ...selection
      }) => ({
        ...selection
      }));
  }

  async listTasks(brainId?: string): Promise<StoredBuildResourceSelection[]> {
    await this.initialize();
    return [...this.selections.values()]
      .filter((selection) => !brainId || selection.brainId === brainId)
      .sort((left, right) => left.createdAt.localeCompare(right.createdAt))
      .map(cloneSelection);
  }

  async get(id: string): Promise<StoredBuildResourceSelection | undefined> {
    await this.initialize();
    const selection = this.selections.get(id);
    return selection ? cloneSelection(selection) : undefined;
  }

  async put(selection: StoredBuildResourceSelection): Promise<void> {
    await this.initialize();
    const validated = validateSelection(selection);
    this.sourceFor(validated);
    this.selections.set(validated.id, validated);
    await this.persist();
  }

  /** Publish new picker sources together, and only after the index is durable. */
  async putSelectedBatch(selections: readonly StoredBuildResourceSelection[]): Promise<void> {
    if (!selections.length) return;
    await this.initialize();
    const batch = selections.map(validateSelection);
    if (batch.some(item => item.state !== "selected") || new Set(batch.map(item => item.id)).size !== batch.length)
      throw new Error("Expected unique, unclaimed Build resources.");
    await this.persist(batch);
  }

  async delete(id: string): Promise<boolean> {
    await this.initialize();
    if (this.hasReferences(id)) throw new Error("Other learning consumers still reference this Build source.");
    const deleted = this.selections.delete(id);
    if (deleted) await this.persist();
    return deleted;
  }

  /** Atomically retire only unclaimed selections; initial learning retains its source custody. */
  async deleteSelected(id: string, mobileDeviceId?: string): Promise<StoredBuildResourceSelection | undefined> {
    await this.initialize();
    const selection = this.selections.get(id);
    if (!selection) return undefined;
    if (this.hasMobileCustody(selection) && (!mobileDeviceId || selection.mobileDeviceId !== mobileDeviceId))
      throw new Error("This private mobile Build selection belongs to another source owner.");
    if (selection.state !== "selected" || this.hasReferences(id)) throw new Error("Initial learning already owns this material; it cannot be detached now.");
    this.selections.delete(id);
    await this.persist();
    return cloneSelection(selection);
  }

  async claim(id: string, brainId: string): Promise<StoredBuildResourceSelection> {
    if (!SAFE_ID.test(brainId)) throw new Error("Invalid Build brain id.");
    return this.claimConsumer(id, brainId);
  }

  async claimForLearning(id: string, brainId: string, taskId: string): Promise<StoredBuildResourceSelection> {
    if (!SAFE_ID.test(brainId) || !SAFE_ID.test(taskId)) throw new Error("Invalid learning source owner.");
    return this.claimConsumer(id, brainId, taskId);
  }

  private async claimConsumer(id: string, brainId: string, learningTaskId?: string): Promise<StoredBuildResourceSelection> {
    await this.initialize();
    const selected = this.selections.get(id);
    if (!selected) throw new Error("The selected Build resource is no longer available.");
    const source = this.sourceFor(selected);
    if (learningTaskId && this.hasPrivateCustody(source))
      throw new Error("Private personalized and mobile Build selections belong only to their owned initial Build.");
    const existing = [...this.selections.values()].find(selection =>
      (selection.sourceId ?? selection.id) === source.id && selection.brainId === brainId && selection.learningTaskId === learningTaskId);
    // Return the original consumer verbatim, including complete/retryable state.
    // Recovery must never borrow another consumer's manifest or rewind this one.
    if (existing) {
      await this.writeQueue;
      const committed = this.selections.get(existing.id);
      if (!committed) throw new Error("The selected Build resource consumer is no longer available.");
      return cloneSelection(committed);
    }
    if (source.state !== "selected" && this.hasPrivateCustody(source))
      throw new Error("The Build resource is already claimed by another brain.");
    const now = new Date().toISOString();
    let consumer: StoredBuildResourceSelection;
    if (source.state === "selected") {
      consumer = { ...cloneSelection(source), brainId, ...(learningTaskId ? { learningTaskId } : {}), state: "preparing", updatedAt: now };
    } else {
      const consumerId = `resource-${createHash("sha256").update(JSON.stringify([source.id, brainId, learningTaskId ?? null])).digest("hex")}`;
      if (this.selections.has(consumerId)) throw new Error("A shared Build resource consumer ID is already in use.");
      // Only source metadata is shared. Lifecycle fields are deliberately new.
      consumer = { id: consumerId, sourceId: source.id, kind: source.kind, label: source.label, itemCount: source.itemCount,
        ...(source.bytes !== undefined ? { bytes: source.bytes } : {}), ...(source.fileCount !== undefined ? { fileCount: source.fileCount } : {}),
        ...(source.sftTokens ? { sftTokens: source.sftTokens } : {}),
        ...(source.starterMaterial ? { starterMaterial: { ...source.starterMaterial } } : {}), paths: [...source.paths],
        createdAt: now, updatedAt: now, state: "preparing", brainId, ...(learningTaskId ? { learningTaskId } : {}) };
    }
    this.selections.set(consumer.id, validateSelection(consumer));
    await this.persist();
    return cloneSelection(consumer);
  }

  /** Only a failed task admission can return its never-prepared new claim. */
  async releaseLearningClaim(id: string, brainId: string, taskId: string): Promise<void> {
    await this.initialize();
    const current = this.selections.get(id);
    if (current?.sourceId) {
      if (current.brainId !== brainId || current.learningTaskId !== taskId || current.state !== "preparing" || current.manifestId || current.runtimeJobId)
        throw new Error("The learning source claim is no longer provisional.");
      this.selections.delete(id);
      await this.persist();
      return;
    }
    await this.update(id, selection => {
      if (selection.brainId !== brainId || selection.learningTaskId !== taskId || selection.state !== "preparing" || selection.manifestId || selection.runtimeJobId)
        throw new Error("The learning source claim is no longer provisional.");
      const { brainId: _brainId, learningTaskId: _taskId, ...retained } = selection;
      return { ...retained, state: "selected", updatedAt: new Date().toISOString() };
    });
  }

  async attachRuntimeJob(id: string, runtimeJobId: string): Promise<void> {
    if (!SAFE_ID.test(runtimeJobId)) throw new Error("Invalid Build runtime job id.");
    await this.update(id, (selection) => {
      if (selection.state === "complete") {
        throw new Error("The Build resource has already completed.");
      }
      return {
        ...selection,
        state: selection.manifestId ? "training" : "preparing",
        runtimeJobId,
        updatedAt: new Date().toISOString()
      };
    });
  }

  async commitManifest(id: string, manifestId: string): Promise<void> {
    if (!SAFE_ID.test(manifestId)) throw new Error("Invalid Build manifest id.");
    await this.update(id, (selection) => {
      if (!selection.brainId) {
        throw new Error("The Build resource must be claimed before its manifest is committed.");
      }
      if (selection.manifestId && selection.manifestId !== manifestId)
        throw new Error("This Build resource consumer already owns a different manifest.");
      if (selection.state === "complete") return selection;
      return {
        ...selection,
        state: "training",
        manifestId,
        updatedAt: new Date().toISOString()
      };
    });
  }

  async complete(id: string): Promise<void> {
    await this.update(id, (selection) => {
      if (!selection.manifestId) {
        throw new Error("The Build resource has no committed manifest.");
      }
      return {
        ...selection,
        state: "complete",
        updatedAt: new Date().toISOString()
      };
    });
  }

  /**
   * Releases transient RuntimeJob ownership after a recoverable initialization
   * stop without discarding the source paths or committed manifest. The brain
   * keeps its independent ownership, so a later retry resumes the same cursor but
   * no stale process-local job id is presented as active after restart/failure.
   */
  async releaseForRetry(id: string, brainId: string): Promise<void> {
    if (!SAFE_ID.test(brainId)) throw new Error("Invalid Build brain id.");
    await this.update(id, (selection) => {
      if (selection.brainId !== brainId) {
        throw new Error("The Build resource is claimed by another brain.");
      }
      if (selection.state === "complete") return selection;
      const {
        runtimeJobId: _runtimeJobId,
        ...retained
      } = selection;
      return {
        ...retained,
        state: "retryable",
        brainId,
        updatedAt: new Date().toISOString()
      };
    });
  }

  private async initialize(): Promise<void> {
    if (!this.initialization) {
      this.initialization = this.load();
    }
    await this.initialization;
  }

  private async update(
    id: string,
    mutate: (selection: StoredBuildResourceSelection) => StoredBuildResourceSelection
  ): Promise<StoredBuildResourceSelection> {
    await this.initialize();
    const current = this.selections.get(id);
    if (!current) throw new Error("The selected Build resource is no longer available.");
    const next = validateSelection(mutate(cloneSelection(current)));
    this.selections.set(id, next);
    await this.persist();
    return cloneSelection(next);
  }

  private async load(): Promise<void> {
    let serialized: string;
    try {
      serialized = await readFile(this.path, "utf8");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") {
        try {
          serialized = await readFile(`${this.path}.bak`, "utf8");
        } catch (backupError) {
          if ((backupError as NodeJS.ErrnoException).code === "ENOENT") return;
          throw backupError;
        }
      } else {
        throw error;
      }
    }
    const document = JSON.parse(serialized) as unknown;
    if (
      typeof document !== "object" ||
      document === null ||
      Array.isArray(document) ||
      (document as { schemaVersion?: unknown }).schemaVersion !== 1 ||
      !Array.isArray((document as { selections?: unknown }).selections)
    ) {
      throw new Error("The pending Build resource index is invalid.");
    }
    for (const raw of (document as StoredSelectionDocument).selections) {
      const selection = validateSelection(raw);
      if (this.selections.has(selection.id)) {
        throw new Error("The pending Build resource index contains a duplicate ID.");
      }
      this.selections.set(selection.id, selection);
    }
    for (const selection of this.selections.values()) this.sourceFor(selection);
  }

  private async persist(batch: readonly StoredBuildResourceSelection[] = []): Promise<void> {
    const write = this.writeQueue.then(async () => {
      // Snapshot at the head of the queue so subsequent writes include the
      // previous batch only if it committed successfully.
      if (batch.some(item => this.selections.has(item.id))) throw new Error("A Build resource ID is already in use.");
      const snapshot: StoredSelectionDocument = {
        schemaVersion: 1,
        selections: [...this.selections.values(), ...batch]
          .sort((left, right) => left.createdAt.localeCompare(right.createdAt))
          .map(cloneSelection)
      };
      await mkdir(dirname(this.path), { recursive: true });
      const temporary = `${this.path}.${randomUUID()}.next`;
      await writeFile(temporary, JSON.stringify(snapshot, null, 2), {
        encoding: "utf8",
        flag: "wx",
        mode: 0o600
      });
      try {
        await rename(temporary, this.path);
      } catch (error) {
        const code = (error as NodeJS.ErrnoException).code;
        if (code !== "EEXIST" && code !== "EPERM") {
          await rm(temporary, { force: true });
          throw error;
        }
        const backup = `${this.path}.bak`;
        await rm(backup, { force: true });
        await rename(this.path, backup);
        try {
          await rename(temporary, this.path);
          await rm(backup, { force: true });
        } catch (replacementError) {
          await rename(backup, this.path).catch(() => undefined);
          await rm(temporary, { force: true });
          throw replacementError;
        }
      }
      for (const item of batch) this.selections.set(item.id, item);
    });
    // A failed batch never mutated the map: report it to its own caller
    // without rejecting later writes or requiring a second rollback write.
    this.writeQueue = batch.length ? write.catch(() => undefined) : write;
    await write;
  }
}
