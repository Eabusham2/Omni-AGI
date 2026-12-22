import { createHash, randomUUID } from "node:crypto";
import { lstat, mkdir, mkdtemp, open, realpath, rename, rm, writeFile } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import { STARTER_MATERIAL_CATALOG, STARTER_MATERIAL_SOURCES, starterMaterialFamily,
  type StarterMaterial, type StarterMaterialAttachRequest, type StarterMaterialProgress, type StarterMaterialSource } from "../shared/starterMaterials";
import type { BuildResourceSelection } from "../shared/types";
import { BuildResourceSelectionStore, type StoredBuildResourceSelection } from "./buildResourceSelections";
import { DiskReservePauseError, requireDiskWrite } from "./diskSpace";
import { fetchStarterBundleCatalog, prepareStarterArchive, TRAINING_MATERIAL_BASE, unpackStarterZstd } from "./starterMaterialArchives";
import type { StagedLearningTextService } from "./stagedLearningText";

const ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;
const UUID = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/;
const MIB = 1024 * 1024;
interface DownloadReceipt { filename: string; url: string; bytes: number; sha256: string; upstreamSha256?: string; attribution: string; license: string; licenseUrl: string;
  preparedFilename?: string; preparedBytes?: number; preparedSha256?: string }
export interface StarterMaterialsDependencies {
  root: string;
  selections: BuildResourceSelectionStore;
  /** Production supplies safeFetch, including its private-network and per-redirect checks. */
  fetch(url: URL, init: RequestInit, beforeRequest: (url: URL) => Promise<void>): Promise<Response>;
  checkDisk?(path: string, bytes: number): Promise<unknown>;
  catalog?: StarterMaterial[];
  sources?: Record<string, StarterMaterialSource>;
  /** Add the project's published GitHub training collections to the built-in sources. */
  githubCollections?: boolean;
}
function requireRequest(value: unknown): StarterMaterialAttachRequest {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid starter material request.");
  const item = value as Record<string, unknown>;
  if (Object.keys(item).sort().join(",") !== "materialId,requestId,tier" || typeof item.requestId !== "string" || !ID.test(item.requestId) ||
      typeof item.materialId !== "string" || !ID.test(item.materialId) || !["small", "medium", "large"].includes(String(item.tier))) {
    throw new Error("Invalid starter material request.");
  }
  return item as unknown as StarterMaterialAttachRequest;
}
function publicSelection(value: StoredBuildResourceSelection): BuildResourceSelection {
  return { id: value.id, kind: value.kind, label: value.label, itemCount: value.itemCount, bytes: value.bytes,
    fileCount: value.fileCount, ...(value.starterMaterial ? { starterMaterial: { ...value.starterMaterial } } : {}) };
}
function verifyHeader(source: StarterMaterialSource, prefix: Buffer): void {
  const valid = source.kind === "png" ? prefix.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])) :
    source.kind === "gzip" ? prefix[0] === 0x1f && prefix[1] === 0x8b :
    source.kind === "mp4" ? prefix.subarray(4, 8).toString("ascii") === "ftyp" :
    source.kind === "parquet" ? prefix.subarray(0, 4).toString("ascii") === "PAR1" :
    source.kind === "zstd" ? prefix.subarray(0, 4).equals(Buffer.from([0x28, 0xb5, 0x2f, 0xfd])) :
    prefix.length > 0 && !prefix.includes(0) && !/^\s*<(?:!doctype|html)/i.test(prefix.toString("utf8"));
  if (!valid) throw new Error(`The downloaded ${source.filename} is not the expected ${source.kind} material.`);
}
function verifyMime(source: StarterMaterialSource, response: Response): void {
  const mime = (response.headers.get("content-type") ?? "").split(";", 1)[0]!.trim().toLowerCase();
  const allowed = source.kind === "text" ? ["text/plain"] : source.kind === "png" ? ["image/png", "application/octet-stream"] :
    source.kind === "gzip" ? ["application/gzip", "application/x-gzip", "application/octet-stream"] :
    source.kind === "parquet" ? ["application/octet-stream", "application/vnd.apache.parquet", "application/parquet", "binary/octet-stream"] :
    source.kind === "zstd" ? ["application/octet-stream", "binary/octet-stream", "application/zstd", "application/x-zstd"] : ["video/mp4", "application/octet-stream"];
  if (!allowed.includes(mime)) throw new Error(`The source returned ${mime || "no content type"} instead of ${source.kind} material.`);
}

/** Downloads only ordinary initial-learning files. This service has no engine, model or Build-start dependency. */
export class StarterMaterialsService {
  private readonly active = new Map<string, { owner: number; materialId: string; controller: AbortController }>();
  private readonly definitions: StarterMaterial[];
  private readonly sources: Record<string, StarterMaterialSource>;
  private root?: Promise<string>;
  private catalogRequest?: Promise<void>;
  constructor(private readonly dependencies: StarterMaterialsDependencies) {
    this.definitions = structuredClone(dependencies.catalog ?? STARTER_MATERIAL_CATALOG);
    this.sources = dependencies.sources ?? STARTER_MATERIAL_SOURCES;
  }
  async catalog(): Promise<StarterMaterial[]> {
    if (this.dependencies.githubCollections) {
      this.catalogRequest ??= (async () => {
        const collections = await fetchStarterBundleCatalog(this.dependencies.fetch);
        const builtInIds = new Set((this.dependencies.catalog ?? STARTER_MATERIAL_CATALOG).map(item => item.id));
        if (collections.some(item => builtInIds.has(item.id))) throw new Error("The GitHub catalog conflicts with a built-in material.");
        const kept = this.definitions.filter(item => builtInIds.has(item.id));
        this.definitions.splice(0, this.definitions.length, ...kept, ...collections);
      })().finally(() => { this.catalogRequest = undefined; });
      await this.catalogRequest;
    }
    return structuredClone(this.definitions);
  }
  cancel(owner: number, requestId: string): boolean {
    if (typeof requestId !== "string" || !ID.test(requestId)) throw new Error("Invalid material request id.");
    const operation = this.active.get(`${owner}:${requestId}`);
    if (!operation) return false;
    operation.controller.abort(new Error("Starter material download canceled."));
    return true;
  }
  cancelOwner(owner: number): void {
    for (const operation of this.active.values()) if (operation.owner === owner) operation.controller.abort(new Error("The material selection window closed."));
  }
  close(): void { for (const operation of this.active.values()) operation.controller.abort(new Error("The app is closing.")); }

  async attach(owner: number, supplied: StarterMaterialAttachRequest, publish: (event: StarterMaterialProgress) => void = () => undefined): Promise<BuildResourceSelection> {
    const request = requireRequest(supplied), key = `${owner}:${request.requestId}`;
    const material = this.definitions.find(item => item.id === request.materialId), tier = material?.tiers.find(item => item.id === request.tier);
    if (material?.included) throw new Error("This app documentation is already included once in initial learning.");
    if (!material || !tier || !tier.sourceIds.length && !tier.archive) throw new Error("Choose an available starter material size.");
    if (this.active.size >= 2 || [...this.active.values()].some(item => item.owner === owner || starterMaterialFamily(item.materialId) === starterMaterialFamily(material.id))) {
      throw new Error("A starter material download is already in progress. Finish or cancel it first.");
    }
    const controller = new AbortController();
    this.active.set(key, { owner, materialId: material.id, controller });
    let directory: string | undefined, selectionId: string | undefined, published = false;
    const progress = (event: Omit<StarterMaterialProgress, keyof StarterMaterialAttachRequest>): void => {
      try { publish({ ...request, ...event }); } catch { /* Observers cannot abandon file custody. */ }
    };
    try {
      if ((await this.dependencies.selections.list()).some(item => item.starterMaterial && starterMaterialFamily(item.starterMaterial.id) === starterMaterialFamily(material.id))) {
        throw new Error("This collection is already attached. Remove its current selection before choosing another size or source.");
      }
      controller.signal.throwIfAborted();
      const root = await this.prepareRoot();
      await this.disk(root, tier.maxDownloadBytes + (tier.expandedBytes ?? 0) + MIB, controller.signal);
      selectionId = randomUUID(); directory = join(root, selectionId);
      await mkdir(directory, { mode: 0o700 });
      if (tier.archive) {
        const ownedDirectory = directory;
        const prepared = await prepareStarterArchive({ archive: tier.archive, directory: ownedDirectory,
          fetch: this.dependencies.fetch, signal: controller.signal,
          checkDisk: bytes => this.disk(ownedDirectory, bytes, controller.signal), progress });
        const receipt = JSON.stringify({ format: "omni-starter-material-receipt", version: 1, materialId: material.id,
          tier: tier.id, sourceUrl: material.sourceUrl, license: material.license, archive: tier.archive,
          preparedAt: new Date().toISOString() }, null, 2);
        await this.disk(directory, Buffer.byteLength(receipt), controller.signal);
        await writeFile(join(directory, "receipt.json"), receipt, { flag: "wx", mode: 0o600 });
        const now = new Date().toISOString();
        const selection: StoredBuildResourceSelection = { id: selectionId, kind: "folder", label: `${material.title} · ${tier.label}`,
          paths: [prepared.root], itemCount: 1, fileCount: prepared.fileCount, bytes: prepared.bytes,
          createdAt: now, updatedAt: now, state: "selected", starterMaterial: { id: material.id, tier: tier.id } };
        controller.signal.throwIfAborted(); published = true; await this.dependencies.selections.put(selection);
        controller.signal.throwIfAborted();
        progress({ phase: "ready", receivedBytes: prepared.bytes, totalBytes: prepared.bytes, fileIndex: prepared.fileCount, fileCount: prepared.fileCount });
        return publicSelection(selection);
      }
      const receipts: DownloadReceipt[] = [], paths: string[] = [];
      let received = 0, preparedBytes = 0;
      for (const [index, id] of tier.sourceIds.entries()) {
        controller.signal.throwIfAborted();
        const source = this.sources[id];
        if (!source || !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(source.filename) || !Number.isSafeInteger(source.maximumBytes) || source.maximumBytes < 1) {
          throw new Error("The bundled starter material manifest is invalid.");
        }
        const receipt = await this.download(source, directory, controller.signal, bytes => progress({ phase: "downloading", receivedBytes: received + bytes,
          totalBytes: tier.downloadBytes, fileIndex: index + 1, fileCount: tier.fileCount }));
        received += receipt.bytes;
        if (source.kind === "zstd") {
          const ownedDirectory = directory, filename = source.filename.replace(/\.zst$/, "");
          if (filename === source.filename || !source.expandedBytes) throw new Error("The compressed source is missing its unpacking declaration.");
          const prepared = await unpackStarterZstd({ sourcePath: join(directory, source.filename), outputPath: join(directory, filename),
            expandedBytes: source.expandedBytes, signal: controller.signal,
            checkDisk: bytes => this.disk(ownedDirectory, bytes, controller.signal), progress: bytes => progress({ phase: "unpacking",
              receivedBytes: bytes, totalBytes: source.expandedBytes!, fileIndex: index + 1, fileCount: tier.fileCount }) });
          receipts.push({ ...receipt, preparedFilename: filename, preparedBytes: prepared.bytes, preparedSha256: prepared.sha256 });
          paths.push(join(directory, filename)); preparedBytes += prepared.bytes;
        } else { receipts.push(receipt); paths.push(join(directory, source.filename)); preparedBytes += receipt.bytes; }
      }
      progress({ phase: "verifying", receivedBytes: received, totalBytes: received, fileIndex: receipts.length, fileCount: tier.fileCount });
      controller.signal.throwIfAborted();
      const attribution = `${material.title} — ${tier.label}\nDownloaded source material for Omni initial learning. Not pretrained model weights.\n\n${receipts.map(item =>
        `${item.filename}\nSource: ${item.url}\nAttribution: ${item.attribution}\nTerms: ${item.license}\nLicense/source: ${item.licenseUrl}\nDownloaded SHA-256: ${item.sha256}\n${item.preparedFilename ? `Prepared file: ${item.preparedFilename}\nPrepared SHA-256: ${item.preparedSha256}\n` : ""}`).join("\n")}\n`;
      const receiptText = JSON.stringify({ format: "omni-starter-material-receipt", version: 1, materialId: material.id, tier: tier.id,
        downloadedAt: new Date().toISOString(), sources: receipts }, null, 2);
      await this.disk(directory, Buffer.byteLength(attribution) + Buffer.byteLength(receiptText), controller.signal);
      const attributionPath = join(directory, "SOURCE-ATTRIBUTION.txt");
      await writeFile(attributionPath, attribution, { flag: "wx", mode: 0o600 }); paths.push(attributionPath);
      await writeFile(join(directory, "receipt.json"), receiptText, { flag: "wx", mode: 0o600 });
      controller.signal.throwIfAborted();
      const now = new Date().toISOString();
      const selection: StoredBuildResourceSelection = { id: selectionId, kind: "files", label: `${material.title} · ${tier.label}`,
        paths, itemCount: paths.length, fileCount: paths.length, bytes: preparedBytes + Buffer.byteLength(attribution),
        createdAt: now, updatedAt: now, state: "selected", starterMaterial: { id: material.id, tier: tier.id } };
      // Set before awaiting durable publication: a cancellation during the write must retire the selection too.
      published = true;
      await this.dependencies.selections.put(selection);
      controller.signal.throwIfAborted();
      progress({ phase: "ready", receivedBytes: received, totalBytes: received, fileIndex: receipts.length, fileCount: tier.fileCount });
      return publicSelection(selection);
    } catch (error) {
      if (published && selectionId) {
        // If a concurrent Build has already claimed the material, keep its files intact.
        try { await this.dependencies.selections.deleteSelected(selectionId); }
        catch { directory = undefined; }
      }
      if (directory) await rm(directory, { recursive: true, force: true });
      if ((error as NodeJS.ErrnoException)?.code === "ENOSPC") throw new Error("Not enough disk space to download or unpack this material. Free space or choose a smaller selection, then retry.");
      throw error;
    } finally { this.active.delete(key); }
  }

  /** Both pinned samples are prefixes of UltraChat train_sft-00000. Only the
   * conversation file goes to the pair converter, never cards or test data. */
  async stageSftSample(tier: "small" | "medium", staging: Pick<StagedLearningTextService, "stageSftFiles">,
    signal: AbortSignal = new AbortController().signal): Promise<BuildResourceSelection[]> {
    const [bytes, expandedBytes, sha256, count] = tier === "small"
      ? [1922269, 6836633, "974c4dc83912337da379d869477b5f17adca9f77c38c1ab01c97b3abb0e06d57", "1,000"] as const
      : [19238244, 69010084, "19f50fa91e5f2c84c0203048eb8f54e074b9e76f1666552d0a2df4defd1fdf42", "10,000"] as const;
    const filename = `ultrachat-200k-${tier}.zip`;
    const directory = await mkdtemp(join(await this.prepareRoot(), "sft-"));
    try {
      const { root } = await prepareStarterArchive({
        archive: { filename, bytes, expandedBytes, sha256, fileCount: 3,
          parts: [{ url: TRAINING_MATERIAL_BASE + filename + ".part00001", bytes, sha256 }] },
        directory, signal, fetch: this.dependencies.fetch, progress: () => {},
        checkDisk: amount => this.disk(directory, amount, signal)
      });
      signal.throwIfAborted();
      return await staging.stageSftFiles([join(root, "ultrachat-200k", "samples", tier + ".jsonl")],
        `UltraChat · ${count} conversations`);
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  }

  async discard(selectionId: string): Promise<boolean> {
    if (typeof selectionId !== "string" || !ID.test(selectionId)) throw new Error("Invalid build resource selection id.");
    const current = await this.dependencies.selections.get(selectionId);
    if (!current) return false;
    let directory: string | undefined;
    if (current.starterMaterial) {
      const root = await this.prepareRoot(); directory = join(root, selectionId);
      if (!UUID.test(selectionId) || current.paths.some(path => dirname(resolve(path)) !== directory || basename(path) === "receipt.json")) {
        throw new Error("The starter material's file ownership is invalid.");
      }
      const info = await lstat(directory).catch(error => {
        if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
        throw error;
      });
      if (info?.isSymbolicLink() || info && !info.isDirectory()) throw new Error("Starter material directory is not an owned folder.");
    }
    const removed = await this.dependencies.selections.deleteSelected(selectionId);
    if (!removed) return false;
    if (directory) await rm(directory, { recursive: true, force: true });
    return true;
  }
  private prepareRoot(): Promise<string> {
    this.root ??= (async () => {
      const root = resolve(this.dependencies.root);
      await mkdir(root, { recursive: true, mode: 0o700 });
      const info = await lstat(root);
      if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Starter material storage must be an app-owned folder.");
      return realpath(root);
    })();
    return this.root;
  }
  private async disk(path: string, bytes: number, signal: AbortSignal): Promise<void> {
    signal.throwIfAborted();
    try {
      await (this.dependencies.checkDisk ? this.dependencies.checkDisk(path, bytes) : requireDiskWrite(path, { operationWriteBytes: bytes }));
    } catch (error) {
      if (error instanceof DiskReservePauseError) {
        const size = (n: number): string => `${(n / 1024 ** 3).toFixed(2)} GiB`;
        const info = error.diskSpace;
        throw new Error(`Not enough disk space to download or unpack this material. Need ${size(bytes + info.mandatoryReserveBytes)} free, including the ${size(info.mandatoryReserveBytes)} reserve; ${size(info.diskFreeBytes)} is available. Free space or choose a smaller selection.`);
      }
      throw error;
    }
    signal.throwIfAborted();
  }
  private async download(source: StarterMaterialSource, directory: string, signal: AbortSignal, progress: (bytes: number) => void): Promise<DownloadReceipt> {
    const initial = new URL(source.url), controller = new AbortController();
    const abort = (): void => controller.abort(signal.reason);
    signal.addEventListener("abort", abort, { once: true }); if (signal.aborted) abort();
    const validate = async (url: URL): Promise<void> => {
      const hfSource = source.huggingFace === true && initial.hostname === "huggingface.co" &&
        /^\/datasets\/[^/]+\/[^/]+\/resolve\/[a-f0-9]{40}\//.test(initial.pathname);
      const hostAllowed = url.hostname === initial.hostname || hfSource && url.hostname.endsWith(".hf.co");
      if (url.protocol !== "https:" || !hostAllowed || url.username || url.password || url.port && url.port !== "443") {
        throw new Error("Starter material redirected outside its declared HTTPS source.");
      }
      controller.signal.throwIfAborted();
    };
    let idle: ReturnType<typeof setTimeout> | undefined, reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
    let body: ReadableStream<Uint8Array> | null | undefined;
    const clearIdle = (): void => { if (idle) clearTimeout(idle); idle = undefined; };
    const activity = (): void => { clearIdle(); idle = setTimeout(() => controller.abort(new Error("Starter material download stalled.")), 60_000); idle.unref?.(); };
    const cancelBody = (): void => { void (reader ? reader.cancel(controller.signal.reason) : body?.cancel(controller.signal.reason))?.catch(() => undefined); };
    const deadline = source.huggingFace ? undefined : setTimeout(() => controller.abort(new Error("Starter material download exceeded one hour. Retry on a faster connection or choose Small.")), 60 * 60_000); deadline?.unref?.();
    controller.signal.addEventListener("abort", cancelBody);
    const temporary = join(directory, `${source.filename}.part`), final = join(directory, source.filename);
    try {
      await validate(initial); activity();
      const response = await this.dependencies.fetch(initial, { signal: controller.signal, credentials: "omit", headers: { "Accept-Encoding": "identity" } }, validate);
      body = response.body; clearIdle(); controller.signal.throwIfAborted();
      if (!response.ok) throw new Error(`Material download failed with HTTP ${response.status}.`);
      await validate(new URL(response.url || initial)); verifyMime(source, response);
      const identity = /^(?:identity)?$/i.test(response.headers.get("content-encoding") ?? "");
      const declared = identity ? Number(response.headers.get("content-length") ?? 0) : 0;
      if (!Number.isSafeInteger(declared) || declared < 0 || declared > source.maximumBytes) throw new Error("Material download size exceeds its declared limit.");
      if (!body) throw new Error("Material source returned no content.");
      const output = await open(temporary, "wx", 0o600), hash = createHash("sha256");
      let bytes = 0, admittedEnd = 0, prefix = Buffer.alloc(0), lastProgress = 0;
      let receipt: DownloadReceipt;
      try {
        reader = body.getReader(); progress(0);
        while (true) {
          activity(); const chunk = await reader.read(); clearIdle(); controller.signal.throwIfAborted();
          if (chunk.done) break;
          const value = chunk.value; if (!value?.byteLength) continue;
          if (bytes + value.byteLength > source.maximumBytes) throw new Error("Material download exceeded its maximum size.");
          if (bytes + value.byteLength > admittedEnd) {
            const reservation = Math.min(source.maximumBytes - bytes, Math.max(value.byteLength, 4 * MIB));
            await this.disk(directory, reservation, controller.signal); admittedEnd = bytes + reservation;
          }
          if (prefix.length < 32) prefix = Buffer.concat([prefix, value.subarray(0, 32 - prefix.length)]);
          let written = 0;
          while (written < value.byteLength) {
            controller.signal.throwIfAborted(); const part = await output.write(value, written, value.byteLength - written, bytes + written);
            if (!part.bytesWritten) throw new Error("Material file write made no progress."); written += part.bytesWritten;
          }
          hash.update(value); bytes += value.byteLength;
          if (performance.now() - lastProgress >= 100) { progress(bytes); lastProgress = performance.now(); }
        }
        if (!bytes || declared && bytes !== declared) throw new Error("Material download ended at an unexpected byte count.");
        verifyHeader(source, prefix); const sha256 = hash.digest("hex");
        if (source.sha256 && source.sha256 !== sha256) throw new Error("Starter material checksum does not match its published source.");
        await output.sync(); controller.signal.throwIfAborted();
        receipt = { filename: source.filename, url: response.url || source.url, bytes, sha256,
          ...(source.sha256 ? { upstreamSha256: source.sha256 } : {}), attribution: source.attribution, license: source.license, licenseUrl: source.licenseUrl };
      } finally { await reader?.cancel().catch(() => undefined); reader?.releaseLock(); reader = undefined; await output.close(); }
      // Close first so publication does not depend on Windows open-file rename semantics.
      controller.signal.throwIfAborted(); await rename(temporary, final); progress(bytes); return receipt;
    } catch (error) { controller.abort(error); cancelBody(); throw error; }
    finally { clearIdle(); if (deadline) clearTimeout(deadline); signal.removeEventListener("abort", abort); controller.signal.removeEventListener("abort", cancelBody); }
  }
}
