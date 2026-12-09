import { constants, watch, type FSWatcher, type BigIntStats } from "node:fs";
import { chmod, lstat, mkdir, open, opendir, realpath, rename, rm, statfs } from "node:fs/promises";
import { basename, dirname, extname, isAbsolute, join, relative, sep, win32 } from "node:path";
import { createHash, randomUUID } from "node:crypto";
import { TextDecoder } from "node:util";
import type { BrainDocument } from "../shared/types";
import { profileRecord, profileRevision, type LinkedObsidianVaultStatus } from "../shared/userProfile";
import type { UserProfileResourceAdmission } from "./userProfileService";
import { publishNewFile } from "./publishNewFile";

const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const HASH = /^[a-f0-9]{64}$/;
const TEXT = new Set([".md", ".markdown", ".txt"]);
const OMIT = new Set(["node_modules", "__MACOSX", "$RECYCLE.BIN", "System Volume Information"]);
const CHUNK = 64 * 1024;
const absent = (error: unknown) => (error as NodeJS.ErrnoException).code === "ENOENT";
const sha = (text: string) => createHash("sha256").update(text, "utf8").digest("hex");
export class LinkedObsidianVaultError extends Error {
  readonly name = "LinkedObsidianVaultError";
  constructor(readonly code: "invalid" | "denied" | "changed" | "conflict" | "resources" | "unavailable", message: string) { super(message); }
}
const changed = () => new LinkedObsidianVaultError("changed", "The linked vault or note changed. Read its current version or relink the folder, then retry.");
const resources = () => new LinkedObsidianVaultError("resources", "The linked vault needs more available RAM/storage or RCC headroom. Free resources and retry.");
const denied = () => new LinkedObsidianVaultError("denied", "Enable vault access for this personalized brain before using linked notes.");
const conflict = () => new LinkedObsidianVaultError("conflict", "The note no longer matches the version you read. Read it again before writing.");
const exact = (value: number) => { if (!Number.isSafeInteger(value) || value < 0) throw resources(); return value; };
const same = (left: BigIntStats, right: BigIntStats) => left.dev === right.dev && left.ino === right.ino && left.size === right.size
  && left.mtimeNs === right.mtimeNs && left.ctimeNs === right.ctimeNs && left.nlink === right.nlink;
const fileKey = (info: BigIntStats) => [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");
interface Root { path: string; name: string; dev: string; ino: string; fingerprint: string }
interface State { format: "omni-linked-obsidian-vault"; version: 1; revision: number; epoch: number; root?: Root;
  autoSync: boolean; brains: Record<string, { enabled: boolean; epoch: number }> }
interface Note { path: string; bytes: number; absolute: string; info: BigIntStats }
interface Access { brainId: string; root: Root; token: string }
export interface LinkedObsidianVaultManifest { vaultName: string; sourceId: string; revision: number; notes: Array<{ path: string; bytes: number; sha256: string }> }
export interface LinkedObsidianVaultNote { vaultName: string; sourceId: string; revision: number; path: string; text: string; sha256: string }
export interface LinkedObsidianVaultWrite { path: string; text: string; expectedHash: string | null }
export interface LinkedObsidianVaultServiceOptions {
  statePath: string;
  repository: { get(id: string): Promise<BrainDocument> };
  resources?: UserProfileResourceAdmission;
  onChanged?:(brainId: string) => void;
  debounceMs?: number;
}

/** Native-selected scope only. Portable descriptor/identity checks reject
 * ordinary symlink/replacement races; this is not a native openat sandbox.
 */
export class LinkedObsidianVaultService {
  private state: State = { format: "omni-linked-obsidian-vault", version: 1, revision: 0, epoch: 0, autoSync: false, brains: Object.create(null) };
  private initialized?: Promise<void>;
  private stateIdentity?: string;
  private metadataTail: Promise<unknown> = Promise.resolve();
  private writeTail: Promise<unknown> = Promise.resolve();
  private watcher?: FSWatcher;
  private extraWatchers = new Map<string, FSWatcher>();
  private recursive = true;
  private timer?: ReturnType<typeof setTimeout>;
  private error?: string;
  private disposed = false;
  private hashes = new Map<string, { key: string; sha256: string }>();
  // Writes are serialized. Only a no-hardlink copy exposes a name before it
  // is complete; withhold that one inode from direct and watcher-driven reads.
  private pendingCreate?: { path: string; info?: BigIntStats };
  constructor(private readonly options: LinkedObsidianVaultServiceOptions) {}
  private async resourceWork<T>(work: () => Promise<T>): Promise<T> {
    await this.ensure();
    return this.options.resources?.run ? this.options.resources.run(() => this.safe(work)) : this.safe(work);
  }
  private async safe<T>(work: () => Promise<T>): Promise<T> {
    try { return await work(); }
    catch (error) {
      if (error instanceof LinkedObsidianVaultError) throw error;
      if (error instanceof RangeError || ["ENOMEM", "ENOSPC", "EMFILE", "ENFILE", "ERR_BUFFER_TOO_LARGE", "ERR_STRING_TOO_LONG"].includes(String((error as NodeJS.ErrnoException)?.code))) throw resources();
      if (typeof (error as NodeJS.ErrnoException)?.code === "string") throw new LinkedObsidianVaultError("unavailable", "The linked vault is unavailable or unreadable. Check the folder and retry.");
      throw error; // Preserve the caller's permission-revocation/approval error.
    }
  }
  private async memory(bytes: number, purpose: string, retained = 0): Promise<void> {
    try { await this.options.resources?.admitMemory?.(exact(bytes), purpose, exact(retained)); } catch { throw resources(); }
  }
  private async stateDirectory(create: boolean) {
    const path = dirname(this.options.statePath);
    if (create) await mkdir(path, { recursive: true, mode: 0o700 });
    const info = await lstat(path).catch(error => { if (absent(error)) return undefined; throw error; });
    if (info && (!info.isDirectory() || info.isSymbolicLink())) throw changed();
    if (create && process.platform !== "win32") await chmod(path, 0o700);
    return Boolean(info);
  }
  private async ensure(): Promise<void> {
    if (this.disposed) throw new LinkedObsidianVaultError("unavailable", "The vault link has been closed.");
    if (!this.initialized) {
      const operation = this.safe(async () => {
        if (await this.stateDirectory(false)) {
          const info = await lstat(this.options.statePath, { bigint: true }).catch(error => { if (absent(error)) return undefined; throw error; });
          if (info) {
            if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1n) throw changed();
            const size = exact(Number(info.size)); await this.memory(size * 28 + CHUNK, "read private linked-vault preferences");
            const file = await open(this.options.statePath, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
            try {
              const before = await file.stat({ bigint: true }); if (!same(info, before)) throw changed();
              const buffer = Buffer.allocUnsafe(size); let offset = 0;
              while (offset < size) { const read = await file.read(buffer, offset, Math.min(CHUNK, size - offset), offset); if (!read.bytesRead) break; offset += read.bytesRead; }
              if (offset !== size || !same(before, await file.stat({ bigint: true }))) throw changed();
              let value: unknown; try { value = JSON.parse(buffer.toString("utf8")); } catch { throw changed(); }
              const row = profileRecord(value, ["format", "version", "revision", "epoch", "root", "brains", "autoSync"], "Private vault preferences");
              if (row.format !== this.state.format || row.version !== 1) throw changed();
              if (row.autoSync !== undefined && typeof row.autoSync !== "boolean") throw changed();
              const state: State = { ...this.state, revision: profileRevision(row.revision), epoch: profileRevision(row.epoch), brains: Object.create(null) };
              if (row.root !== undefined) {
                const root = profileRecord(row.root, ["path", "name", "dev", "ino", "fingerprint"], "Private vault link");
                if (typeof root.path !== "string" || !isAbsolute(root.path) || root.path.includes("\0") || typeof root.name !== "string"
                    || typeof root.dev !== "string" || !/^\d+$/.test(root.dev) || typeof root.ino !== "string" || !/^\d+$/.test(root.ino)
                    || typeof root.fingerprint !== "string" || !HASH.test(root.fingerprint)) throw changed();
                state.root = root as unknown as Root;
              }
              const brains = row.brains;
              if (!brains || typeof brains !== "object" || Array.isArray(brains)) throw changed();
              for (const [id, raw] of Object.entries(brains)) {
                if (!ID.test(id)) throw changed();
                const entry = profileRecord(raw, ["enabled", "epoch"], "Vault access choice");
                if (typeof entry.enabled !== "boolean") throw changed();
                state.brains[id] = { enabled: entry.enabled, epoch: profileRevision(entry.epoch) };
              }
              // Older access switches also implied sync. Preserve existing
              // enabled brains without granting any new brain vault access.
              state.autoSync = row.autoSync === undefined ? Object.values(state.brains).some(entry => entry.enabled) : row.autoSync as boolean;
              this.state = state; this.stateIdentity = fileKey(before);
            } finally { await file.close(); }
          }
        }
        if (this.state.root) {
          try { await this.verifyRoot(this.state.root); await this.startWatcher(this.state.root); }
          catch { this.error = "The linked vault is unavailable. Relink its folder to restore live access."; }
        }
      });
      this.initialized = operation;
      void operation.catch(() => { if (this.initialized === operation) this.initialized = undefined; });
    }
    return this.initialized;
  }
  private async persist(next: State): Promise<void> {
    await this.memory(Object.keys(next.brains).length * 1024 + (next.root?.path.length ?? 0) * 8 + 8192, "serialize private linked-vault preferences");
    const text = JSON.stringify(next), bytes = Buffer.byteLength(text, "utf8");
    await this.options.resources?.checkWrite?.(bytes);
    await this.stateDirectory(true);
    const temporary = join(dirname(this.options.statePath), `.linked-vault-${randomUUID()}.tmp`);
    try {
      const file = await open(temporary, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL, 0o600);
      try { await file.writeFile(text, "utf8"); await file.sync(); } finally { await file.close(); }
      const current = await lstat(this.options.statePath, { bigint: true }).catch(error => { if (absent(error)) return undefined; throw error; });
      if (current ? current.isSymbolicLink() || !current.isFile() || current.nlink !== 1n || fileKey(current) !== this.stateIdentity : this.stateIdentity !== undefined) throw changed();
      await rename(temporary, this.options.statePath);
      this.stateIdentity = fileKey(await lstat(this.options.statePath, { bigint: true })); this.state = next;
    } finally { await rm(temporary, { force: true }); }
  }
  private async mutate<T>(work: (next: State) => Promise<T>): Promise<T> {
    await this.ensure();
    const operation = this.metadataTail.catch(() => undefined).then(() => this.safe(async () => {
      const next: State = { ...this.state, ...(this.state.root ? { root: { ...this.state.root } } : {}), brains: Object.assign(Object.create(null), this.state.brains) };
      const result = await work(next); await this.persist(next); return result;
    }));
    this.metadataTail = operation; return operation;
  }
  private async verifyRoot(root: Root): Promise<void> {
    const info = await lstat(root.path, { bigint: true });
    if (!info.isDirectory() || info.isSymbolicLink() || String(info.dev) !== root.dev || String(info.ino) !== root.ino || await realpath(root.path) !== root.path) throw changed();
  }
  private path(value: string): string {
    if (typeof value !== "string" || !value || value.includes("\0") || value.includes("\\") || isAbsolute(value) || win32.isAbsolute(value))
      throw new LinkedObsidianVaultError("invalid", "Use a relative Markdown or text-note path inside the linked vault.");
    const parts = value.split("/");
    if (parts.some(part => !part || part === "." || part === ".." || part.startsWith(".") || part.includes(":") || OMIT.has(part))
        || !TEXT.has(extname(value).toLowerCase())) throw new LinkedObsidianVaultError("invalid", "Only visible Markdown and text notes inside the linked vault are accessible.");
    return parts.join("/");
  }
  private async parents(root: Root, path: string): Promise<void> {
    await this.verifyRoot(root);
    let directory = root.path;
    for (const part of path.split("/").slice(0, -1)) {
      directory = join(directory, part); const info = await lstat(directory);
      if (!info.isDirectory() || info.isSymbolicLink() || await realpath(directory) !== directory) throw changed();
    }
    const suffix = relative(root.path, join(root.path, path));
    if (isAbsolute(suffix) || suffix === ".." || suffix.startsWith(`..${sep}`)) throw changed();
  }
  private token(brainId: string): string { return `${this.state.epoch}:${this.state.brains[brainId]?.epoch ?? 0}:${this.state.brains[brainId]?.enabled === true}`; }
  private sourceId(root: Root): string { return sha(JSON.stringify([root.path, root.dev, root.ino])); }
  async accessRevision(brainId: string): Promise<string> {
    await this.ensure(); if (!ID.test(brainId)) throw denied();
    const eligible = (await this.options.repository.get(brainId)).config.personalized === true;
    return sha(`${this.token(brainId)}:${eligible}`);
  }
  private async access(brainId: string): Promise<Access> {
    await this.ensure();
    if (!ID.test(brainId) || (await this.options.repository.get(brainId)).config.personalized !== true
        || !this.state.root || this.state.brains[brainId]?.enabled !== true) throw denied();
    const root = { ...this.state.root }, token = this.token(brainId); await this.verifyRoot(root);
    if (token !== this.token(brainId)) throw denied();
    return { brainId, root, token };
  }
  private async current(access: Access, assertCurrent?: () => Promise<void>): Promise<void> {
    const fresh = await this.access(access.brainId);
    if (fresh.token !== access.token || fresh.root.path !== access.root.path) throw denied();
    await assertCurrent?.();
    if (access.token !== this.token(access.brainId) || !this.state.root) throw denied();
  }
  private async isPendingCreate(path: string, info: BigIntStats): Promise<boolean> {
    const pending = this.pendingCreate;
    if (!pending) return false;
    if (path === pending.path) return true;
    // Resolve aliases even in the interval between exclusive open and fstat.
    const held = pending.info ?? await lstat(pending.path, { bigint: true }).catch(error => { if (!absent(error)) throw error; });
    if (held && held.ino !== 0n) return held.dev === info.dev && held.ino === info.ino;
    return path.normalize().toLowerCase() === pending.path.normalize().toLowerCase();
  }
  private async scan(root: Root): Promise<{ notes: Note[]; directories: string[]; fingerprint: string }> {
    await this.verifyRoot(root);
    const stack = [root.path], notes: Note[] = [], directories: string[] = []; let retained = 0;
    while (stack.length) {
      const directory = stack.pop()!, identity = await lstat(directory, { bigint: true });
      if (!identity.isDirectory() || identity.isSymbolicLink() || await realpath(directory) !== directory) throw changed();
      directories.push(directory); await this.memory(retained + 4096, "enumerate linked-vault note metadata", retained);
      const entries = await opendir(directory);
      try {
        while (true) {
          const entry = await entries.read(); if (!entry) break;
          if (entry.name.startsWith(".") || OMIT.has(entry.name)) continue;
          const absolute = join(directory, entry.name), info = await lstat(absolute, { bigint: true });
          if (info.isSymbolicLink() || this.pendingCreate && await this.isPendingCreate(absolute, info)) continue;
          const path = relative(root.path, absolute).split(sep).join("/");
          if (info.isDirectory()) { retained += directory.length * 2 + entry.name.length * 2 + 256; await this.memory(retained + CHUNK, "retain linked-vault directory metadata", retained - directory.length * 2 - entry.name.length * 2 - 256); stack.push(absolute); }
          else if (info.isFile() && info.nlink === 1n && TEXT.has(extname(entry.name).toLowerCase())) {
            try { this.path(path); } catch { continue; }
            const growth = absolute.length * 2 + path.length * 2 + 512; await this.memory(retained + growth, "retain linked-vault note manifest", retained); retained += growth;
            notes.push({ path, bytes: exact(Number(info.size)), absolute, info });
          }
        }
      } finally { await entries.close(); }
      const after = await lstat(directory, { bigint: true }); if (after.dev !== identity.dev || after.ino !== identity.ino || after.isSymbolicLink()) throw changed();
    }
    await this.memory(retained + notes.length * 16, "sort linked-vault note manifest", retained);
    notes.sort((left, right) => left.path < right.path ? -1 : left.path > right.path ? 1 : 0);
    const hash = createHash("sha256"); for (const note of notes) hash.update(`${note.path}\0${fileKey(note.info)}\n`);
    await this.verifyRoot(root); return { notes, directories, fingerprint: hash.digest("hex") };
  }
  private async file(root: Root, path: string, text: boolean) {
    await this.parents(root, path); const absolute = join(root.path, path), info = await lstat(absolute, { bigint: true });
    if (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1n || this.pendingCreate && await this.isPendingCreate(absolute, info)) throw changed();
    const size = exact(Number(info.size)); await this.memory((text ? size * 4 : Math.min(size, CHUNK)) + CHUNK, "read linked-vault note");
    const handle = await open(absolute, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
    try {
      const before = await handle.stat({ bigint: true }); if (!same(info, before) || !before.isFile()) throw changed();
      const buffer = Buffer.allocUnsafe(text ? size : Math.max(1, Math.min(size, CHUNK))), hash = createHash("sha256"); let offset = 0;
      while (offset < size) { const start = text ? offset : 0, read = await handle.read(buffer, start, Math.min(CHUNK, size - offset), offset); if (!read.bytesRead) break;
        hash.update(buffer.subarray(start, start + read.bytesRead)); offset += read.bytesRead; }
      if (offset !== size || !same(before, await handle.stat({ bigint: true }))) throw changed();
      await this.parents(root, path); if (!same(before, await lstat(absolute, { bigint: true }))) throw changed();
      let value: string | undefined;
      if (text) { try { value = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(buffer); } catch { throw new LinkedObsidianVaultError("invalid", "The linked note is not valid UTF-8 text."); } }
      return { info: before, sha256: hash.digest("hex"), text: value };
    } finally { await handle.close(); }
  }
  private async refresh(root: Root, scanned?: Awaited<ReturnType<LinkedObsidianVaultService["scan"]>>): Promise<void> {
    const frame = scanned ?? await this.scan(root);
    if (this.state.root?.path !== root.path || this.state.root.dev !== root.dev || this.state.root.ino !== root.ino) throw changed();
    if (this.state.root.fingerprint !== frame.fingerprint) {
      await this.mutate(async next => { if (next.root?.path !== root.path) throw changed(); next.root.fingerprint = frame.fingerprint; next.revision = exact(next.revision + 1); });
      this.notify();
    }
    this.error = undefined;
    if (!this.recursive) await this.extraWatches(frame.directories);
  }
  private notify(only?: string): void {
    for (const [id, value] of Object.entries(this.state.brains)) if (value.enabled && (only === undefined || id === only)) void this.options.repository.get(id).then(brain => {
      if (!this.disposed && brain.config.personalized === true && this.state.brains[id]?.enabled) return this.options.onChanged?.(id);
    }).catch(() => undefined);
  }
  private schedule(filename?: string | null): void {
    if (this.disposed || filename?.split(/[\\/]/).some(part => part.startsWith(".") || OMIT.has(part))) return;
    if (this.timer) clearTimeout(this.timer);
    this.timer = setTimeout(() => { this.timer = undefined; const root = this.state.root; if (root) void this.safe(() => this.refresh(root)).catch(error => { this.error = error instanceof LinkedObsidianVaultError ? error.message : "Live vault updates are temporarily unavailable."; }); }, this.options.debounceMs ?? 150);
    this.timer.unref?.();
  }
  private async startWatcher(root: Root): Promise<void> {
    this.closeWatchers(); await this.memory(8192, "watch linked-vault saved note changes");
    try { this.watcher = watch(root.path, { recursive: true }, (_event, filename) => this.schedule(filename)); this.recursive = true; }
    catch { this.recursive = false; this.watcher = watch(root.path, (_event, filename) => this.schedule(filename)); await this.extraWatches((await this.scan(root)).directories); }
    this.watcher.on("error", () => { this.error = "Live vault updates are unavailable. Check the linked folder and relink if needed."; });
    this.watcher.unref();
  }
  private async extraWatches(directories: string[]) {
    for (const [path, watcher] of this.extraWatchers) if (!directories.includes(path)) { watcher.close(); this.extraWatchers.delete(path); }
    for (const path of directories) if (path !== this.state.root?.path && !this.extraWatchers.has(path)) {
      await this.memory(8192, "watch linked-vault subfolder");
      const watcher = watch(path, (_event, filename) => this.schedule(filename)); watcher.unref();
      watcher.on("error", () => this.schedule()); this.extraWatchers.set(path, watcher);
    }
  }
  /** Only the trusted desktop settings bridge receives this short-lived scope. */
  async withProviderRoot<T>(work: (root: string, current: () => Promise<void>) => Promise<T>): Promise<T> {
    await this.ensure();
    const root = this.state.root, epoch = this.state.epoch;
    if (!root) throw new Error("Link a vault folder first.");
    const current = async () => {
      if (this.disposed || this.state.epoch !== epoch || this.state.root?.path !== root.path) throw changed();
      await this.verifyRoot(root);
    };
    await current();
    return work(root.path, current);
  }
  async status(brainId?: string): Promise<LinkedObsidianVaultStatus> {
    return this.safe(async () => {
      await this.ensure(); const eligible = brainId !== undefined && ID.test(brainId) && (await this.options.repository.get(brainId)).config.personalized === true;
      if (this.state.root) { try { await this.verifyRoot(this.state.root); } catch { this.error = "The linked vault changed or is unavailable. Relink it to restore access."; } }
      return { linked: Boolean(this.state.root), ...(this.state.root ? { vaultName: this.state.root.name } : {}), eligible,
        enabled: Boolean(eligible && brainId && this.state.root && this.state.brains[brainId]?.enabled && !this.error), autoSync: this.state.autoSync,
        revision: this.state.revision, ...(this.error ? { error: this.error } : {}) };
    });
  }
  async link(directory: string): Promise<LinkedObsidianVaultStatus> {
    return this.resourceWork(async () => {
      await this.ensure(); if (typeof directory !== "string" || !isAbsolute(directory) || directory.includes("\0")) throw new LinkedObsidianVaultError("invalid", "Choose a real local vault folder.");
      const selected = await lstat(directory, { bigint: true }); if (!selected.isDirectory() || selected.isSymbolicLink()) throw changed();
      const path = await realpath(directory), info = await lstat(path, { bigint: true }); if (selected.dev !== info.dev || selected.ino !== info.ino) throw changed();
      const root: Root = { path, name: basename(path) || "Vault", dev: String(info.dev), ino: String(info.ino), fingerprint: "0".repeat(64) };
      const frame = await this.scan(root); root.fingerprint = frame.fingerprint;
      await this.mutate(async next => { next.root = root; next.brains = Object.create(null); next.epoch = exact(next.epoch + 1); next.revision = exact(next.revision + 1); });
      this.hashes.clear(); this.error = undefined; await this.startWatcher(root); return this.status();
    });
  }
  private async settingsGuard(next: State, guard?: { expectedRevision: number; assertCurrent(): Promise<void> }): Promise<void> {
    if (!guard) return;
    await guard.assertCurrent();
    if (!Number.isSafeInteger(guard.expectedRevision) || next.revision !== guard.expectedRevision)
      throw new LinkedObsidianVaultError("conflict", "Vault settings changed; inspect their current revision before saving.");
  }
  async unlink(guard?: { expectedRevision: number; assertCurrent(): Promise<void> }): Promise<LinkedObsidianVaultStatus> {
    await this.mutate(async next => { await this.settingsGuard(next, guard); delete next.root; next.brains = Object.create(null); next.epoch = exact(next.epoch + 1); next.revision = exact(next.revision + 1); });
    this.closeWatchers(); this.hashes.clear(); this.error = undefined; return this.status();
  }
  async setEnabled(brainId: string, enabled: boolean, guard?: { expectedRevision: number; assertCurrent(): Promise<void> }): Promise<LinkedObsidianVaultStatus> {
    if (!ID.test(brainId) || typeof enabled !== "boolean") throw denied();
    await this.ensure(); if (enabled) await this.accessEligible(brainId);
    await this.mutate(async next => { await this.settingsGuard(next, guard); const prior = next.brains[brainId]; next.brains[brainId] = { enabled, epoch: exact((prior?.epoch ?? 0) + 1) }; next.revision = exact(next.revision + 1); });
    const status = await this.status(brainId); if (status.enabled) this.notify(brainId); return status;
  }
  async setAutoSync(enabled: boolean, guard?: { expectedRevision: number; assertCurrent(): Promise<void> }): Promise<LinkedObsidianVaultStatus> {
    if (typeof enabled !== "boolean") throw new LinkedObsidianVaultError("invalid", "Auto-sync requires a checkbox value.");
    await this.mutate(async next => { await this.settingsGuard(next, guard); next.autoSync = enabled; next.revision = exact(next.revision + 1); });
    this.notify();
    return this.status();
  }
  private async accessEligible(brainId: string): Promise<void> { if ((await this.options.repository.get(brainId)).config.personalized !== true || !this.state.root) throw denied(); await this.verifyRoot(this.state.root); }
  async read(brainId: string, path?: string, assertCurrent?: () => Promise<void>): Promise<LinkedObsidianVaultManifest | LinkedObsidianVaultNote> {
    return this.resourceWork(async () => {
      const access = await this.access(brainId); await assertCurrent?.();
      if (path !== undefined) {
        path = this.path(path); const note = await this.file(access.root, path, true); await this.current(access, assertCurrent);
        this.hashes.set(path, { key: fileKey(note.info), sha256: note.sha256 });
        return { vaultName: access.root.name, sourceId: this.sourceId(access.root), revision: this.state.revision, path, text: note.text!, sha256: note.sha256 };
      }
      const frame = await this.scan(access.root), notes: LinkedObsidianVaultManifest["notes"] = [], present = new Set<string>();
      for (const note of frame.notes) {
        const key = fileKey(note.info), cached = this.hashes.get(note.path);
        const actual = cached?.key === key ? undefined : await this.file(access.root, note.path, false);
        if (actual && !same(actual.info, note.info)) throw changed();
        const hash = actual?.sha256 ?? cached!.sha256;
        await this.memory(notes.length * 320 + 1024, "return linked-vault content-hash manifest", notes.length * 320);
        present.add(note.path);
        this.hashes.set(note.path, { key, sha256: hash }); notes.push({ path: note.path, bytes: note.bytes, sha256: hash });
      }
      for (const note of frame.notes) if (!same(note.info, await lstat(note.absolute, { bigint: true }))) throw changed();
      await this.current(access, assertCurrent); await this.refresh(access.root, frame); await this.current(access, assertCurrent);
      for (const key of this.hashes.keys()) if (!present.has(key)) this.hashes.delete(key);
      return { vaultName: access.root.name, sourceId: this.sourceId(access.root), revision: this.state.revision, notes };
    });
  }
  write(brainId: string, request: LinkedObsidianVaultWrite, assertCurrent?: () => Promise<void>): Promise<{ path: string; sha256: string; revision: number; warning?: string }> {
    const operation = this.writeTail.catch(() => undefined).then(() => this.resourceWork(async () => {
      const input = profileRecord(request, ["path", "text", "expectedHash"], "Vault note write");
      if (typeof input.path !== "string" || typeof input.text !== "string" || input.expectedHash !== null && (typeof input.expectedHash !== "string" || !HASH.test(input.expectedHash)))
        throw new LinkedObsidianVaultError("invalid", "A vault write needs text and the current note hash, or null to create a new note.");
      const path = this.path(input.path), text = input.text, expectedHash = input.expectedHash;
      const access = await this.access(brainId); await assertCurrent?.(); await this.parents(access.root, path);
      const target = join(access.root.path, path), initial = await lstat(target, { bigint: true }).catch(error => { if (absent(error)) return undefined; throw error; });
      if (expectedHash === null ? Boolean(initial) : !initial) throw conflict();
      const observed = initial ? await this.file(access.root, path, false) : undefined;
      if (observed && observed.sha256 !== expectedHash) throw conflict();
      const bytes = Buffer.byteLength(text, "utf8"); await this.memory(text.length * 2 + bytes + CHUNK, "stage linked-vault note write", text.length * 2);
      const sha256 = sha(text);
      await this.options.resources?.checkWrite?.(bytes);
      const disk = await statfs(dirname(target), { bigint: true }); if (disk.bavail * disk.bsize < BigInt(bytes)) throw resources();
      const temporary = join(dirname(target), `.omni-vault-${randomUUID()}.tmp`); let created = false;
      try {
        const file = await open(temporary, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600); created = true;
        try {
          if (observed && process.platform !== "win32") await file.chmod(Number(observed.info.mode & 0o777n));
          await file.writeFile(text, "utf8"); await file.sync();
        } finally { await file.close(); }
        await this.parents(access.root, path);
        if (observed) { const latest = await this.file(access.root, path, false); if (latest.sha256 !== expectedHash || !same(latest.info, observed.info)) throw conflict(); }
        else if (await lstat(target).catch(error => { if (absent(error)) return undefined; throw error; })) throw conflict();
        await this.current(access, assertCurrent);
        // The asynchronous permission guard may itself yield while the human
        // saves the note. Do not overwrite that newer ordinary filesystem edit.
        const final = await lstat(target, { bigint: true }).catch(error => { if (absent(error)) return undefined; throw error; });
        if (observed ? !final || !same(final, observed.info) || final.isSymbolicLink() : Boolean(final)) throw conflict();
        if (access.token !== this.token(brainId) || !this.state.root) throw denied();
        if (observed) await rename(temporary, target);
        else {
          try {
            const pending: { path: string; info?: BigIntStats } = { path: target };
            await publishNewFile(temporary, target, { bytes, sha256, beforeCopy: async () => {
              await this.options.resources?.checkWrite?.(bytes); this.pendingCreate = pending;
            }, prepareCopy: async file => { pending.info = await file.stat({ bigint: true }); }, assertCurrent: async () => {
              await this.parents(access.root, path); await this.current(access, assertCurrent);
            } });
          } catch (error) {
            const code = (error as NodeJS.ErrnoException).code;
            if (code === "EEXIST") throw conflict(); if (code === "ESTALE") throw changed(); throw error;
          } finally { this.pendingCreate = undefined; }
        }
      } finally { if (created) await rm(temporary, { force: true }); }
      this.hashes.delete(path);
      let warning: string | undefined;
      try { await this.refresh(access.root); }
      catch {
        warning = "The note was saved. Live-vault status could not refresh yet; it will retry on the next update.";
        this.error = warning; this.schedule();
      }
      return { path, sha256, revision: this.state.revision, ...(warning ? { warning } : {}) };
    }));
    this.writeTail = operation; return operation;
  }
  private closeWatchers(): void { if (this.timer) clearTimeout(this.timer); this.timer = undefined; this.watcher?.close(); this.watcher = undefined; for (const watcher of this.extraWatchers.values()) watcher.close(); this.extraWatchers.clear(); }
  dispose(): void { this.disposed = true; this.closeWatchers(); }
}
