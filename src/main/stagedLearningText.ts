import { constants } from "node:fs";
import { lstat, mkdir, open, rm, type FileHandle } from "node:fs/promises";
import { basename, extname, join, resolve } from "node:path";
import { randomUUID } from "node:crypto";
import { SFT_CATALOG, SFT_EXAMPLES } from "../shared/sft";
import type { BuildResourceSelection } from "../shared/types";
import type { BuildResourceSelectionStore } from "./buildResourceSelections";
import { declaredFileCapabilityPack } from "./fileCapabilityPack";
import { declaredLearningCapabilityPack } from "./learningCapabilityPack";
import { declaredUtilityCapabilityPack } from "./utilityCapabilityPack";
import type { UserProfileResourceAdmission } from "./userProfileService";

const ID = /^(?:learning-text|sft)-[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/;
const CHUNK = 64 * 1024;
const CREATE_OWNED = constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0);
const SFT_BATCH_BYTES = 512 * 1024;
// Account for JSON parsing/stringifying and the in-memory output and UTF-8 copies.
const sftWorkingBytes = (recordUnits: number) => recordUnits * 24 + SFT_BATCH_BYTES * 4;
const missing = (error: unknown) => (error as NodeJS.ErrnoException).code === "ENOENT";

function* bundledRows(id: string) {
  if (id === "studio-tools") {
    for (const makePack of [declaredLearningCapabilityPack, declaredFileCapabilityPack, declaredUtilityCapabilityPack]) {
      for (const { kind, utterance, toolId, action } of makePack().records) {
        if (kind === "tool" && toolId && action)
          yield { prompt: "Which Omni Studio tool and action fit this request? " + utterance,
            completion: "Tool: " + toolId + "\nAction: " + action };
      }
    }
  } else {
    for (const [prompt, completion] of SFT_EXAMPLES[id] ?? []) yield { prompt, completion };
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function* sftPairs(row: unknown, location: string): Generator<[string, string]> {
  const invalid = () => new Error(location + ": expected a complete SFT prompt/completion, instruction/output or alternating user/assistant messages.");
  const text = (value: unknown): string => {
    if (typeof value !== "string" || !value.trim() || /[\0\ud800-\udfff]/u.test(value)) throw invalid();
    return value;
  };
  if (!isRecord(row)) throw invalid();
  if ("messages" in row) {
    if (!Array.isArray(row.messages)) throw invalid();
    let prompt: string | undefined;
    let pairs = 0;
    for (const message of row.messages) {
      if (!isRecord(message)) throw invalid();
      const content = text(message.content);
      if (!pairs && prompt === undefined && (message.role === "system" || message.role === "developer")) continue;
      if (prompt === undefined && (message.role === "user" || message.role === "human")) prompt = content;
      else if (prompt !== undefined && (message.role === "assistant" || message.role === "brain")) {
        yield [prompt, content];
        prompt = undefined;
        pairs++;
      } else throw invalid();
    }
    if (!pairs || prompt !== undefined) throw invalid();
  } else if ("instruction" in row || "output" in row) {
    const instruction = text(row.instruction);
    if (row.input !== undefined && typeof row.input !== "string") throw invalid();
    yield [row.input?.trim() ? instruction + "\n\n" + text(row.input) : instruction, text(row.output)];
  } else {
    yield [text(row.prompt), text(row.completion)];
  }
}

/** Frame one record at a time, even for a pretty-printed JSON array. Only the
 * outer separators are recognized here; JSON.parse validates each whole row. */
async function* fileRows(path: string, resources: UserProfileResourceAdmission): AsyncGenerator<unknown> {
  const extension = extname(path).toLowerCase();
  if (![".json", ".jsonl", ".ndjson"].includes(extension)) throw new Error("Choose an SFT JSON, JSONL or NDJSON file.");
  const label = basename(path);
  const unavailable = (): never => { throw new Error(label + ": cannot open this SFT file. Check access and select it again."); };
  const info = await lstat(path).catch(unavailable);
  if (!info.isFile()) throw new Error(label + ": select a regular SFT file.");
  const input = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0)).catch(unavailable);
  try {
    const opened = await input.stat();
    if (!opened.isFile() || opened.dev !== info.dev || opened.ino !== info.ino) throw new Error(label + ": the selected SFT file changed.");
    const decoder = new TextDecoder("utf-8", { fatal: true });
    const buffer = Buffer.allocUnsafe(CHUNK);
    let mode: "lines" | "start" | "array" | "object" | "end" = extension === ".json" ? "start" : "lines";
    let partial = "", row = 0, depth = 0, quoted = false, escaped = false, admitted = CHUNK;
    function parse(source: string): unknown {
      row++;
      try { return JSON.parse(source); }
      catch { throw new Error(label + ": invalid SFT JSON at record " + row + "."); }
    }
    for (;;) {
      const { bytesRead } = await input.read(buffer, 0, CHUNK, null);
      if (partial.length + bytesRead > admitted) {
        admitted = Math.max(admitted * 2, partial.length + bytesRead);
        await resources.admitMemory?.(sftWorkingBytes(admitted), "parse a large SFT record");
      }
      let chunk: string;
      try { chunk = decoder.decode(buffer.subarray(0, bytesRead), { stream: bytesRead > 0 }); }
      catch { throw new Error(label + ": SFT files must be valid UTF-8."); }
      if (!bytesRead) break;
      let start = 0;
      for (let i = 0; i < chunk.length; i++) {
        const c = chunk[i]!;
        if (mode === "lines") {
          i = chunk.indexOf("\n", i);
          if (i === -1) break;
        } else if (mode === "start") {
          start = i + 1;
          if (c === "[") mode = "array";
          else if (c === "{") { mode = "object"; start = i; break; }
          else if (!/[ \t\r\n]/.test(c)) throw new Error(label + ": expected an SFT object or array.");
          continue;
        } else if (mode === "array") {
          if (quoted) {
            if (escaped) escaped = false;
            else if (c === "\\") escaped = true;
            else if (c === '"') quoted = false;
            continue;
          }
          if (c === '"') { quoted = true; continue; }
          if (depth === 0 && c === "]") mode = "end";
          else if (depth !== 0 || c !== ",") {
            if (c === "{" || c === "[") depth++;
            if (c === "}" || c === "]") depth--;
            continue;
          }
        } else break;
        const record = partial + chunk.slice(start, i);
        if (mode !== "lines" || record.trim()) yield parse(record);
        partial = "";
        start = i + 1;
      }
      if (mode === "end" && /[^ \t\r\n]/.test(chunk.slice(start))) throw new Error(label + ": extra data after the SFT array.");
      if (mode !== "end") partial += chunk.slice(start);
    }
    if (mode === "array") throw new Error(label + ": incomplete SFT array.");
    if (partial.trim()) yield parse(partial);
    const after = await input.stat();
    if (after.size !== opened.size || after.mtimeMs !== opened.mtimeMs || after.ctimeMs !== opened.ctimeMs)
      throw new Error(label + ": the selected SFT file changed while staging.");
  } finally { await input.close(); }
}

type SftSource = { label: string; rows: AsyncIterable<unknown> | Iterable<unknown> };

async function writeSft(output: FileHandle, id: string, source: SftSource, resources: UserProfileResourceAdmission) {
  const pending: string[] = [];
  let bytes = 0, pendingBytes = 0, rowNumber = 0, sftTokens = 0;
  async function flush() {
    await resources.checkWrite?.(pendingBytes + 4096);
    await output.writeFile(pending.join(""), "utf8");
    bytes += pendingBytes;
    pending.length = 0;
    pendingBytes = 0;
  }
  for await (const row of source.rows) {
    rowNumber++;
    for (const [user, assistant] of sftPairs(row, source.label + " record " + rowNumber)) {
      sftTokens += Buffer.byteLength(assistant, "utf8") + 1; // ByteTokenizer targets plus one EOS per answer
      const line = JSON.stringify({ omniSft: id, messages: [
        { role: "user", content: user }, { role: "assistant", content: assistant }
      ] }) + "\n";
      pending.push(line);
      pendingBytes += Buffer.byteLength(line);
      if (pendingBytes >= SFT_BATCH_BYTES) await flush();
    }
  }
  if (!rowNumber) throw new Error(source.label + ": the SFT set contains no examples.");
  if (pendingBytes) await flush();
  await output.sync();
  return { bytes, sftTokens };
}

/** Ordinary, detachable learning data. This never changes About you or starts
 * a brain; the same opaque selection can enter initial learning or Learn. */
export class StagedLearningTextService {
  private readonly root: string;
  constructor(private readonly options: {
    directory: string;
    selections: Pick<BuildResourceSelectionStore, "get" | "put" | "putSelectedBatch" | "deleteSelected">;
    resources: UserProfileResourceAdmission;
  }) { this.root = resolve(options.directory); }
  owns(id: string): boolean { return ID.test(id); }
  private ownedPath(id: string): string {
    return join(this.root, id + (id.startsWith("sft-") ? ".jsonl" : ".txt"));
  }
  async stageSftCatalog(id: string): Promise<BuildResourceSelection[]> {
    const item = SFT_CATALOG.find(entry => entry.id === id);
    if (!item || item.download) throw new Error("Unknown bundled SFT set.");
    return this.stageSft([{ label: item.title, rows: bundledRows(id) }]);
  }
  async stageSftFiles(paths: readonly string[], label?: string): Promise<BuildResourceSelection[]> {
    return this.stageSft(paths.map(path => ({ label: label ?? basename(path), rows: fileRows(path, this.options.resources) })));
  }
  private stageSft(sources: SftSource[]): Promise<BuildResourceSelection[]> {
    const { resources, selections } = this.options;
    const work = async () => {
      const staged: BuildResourceSelection[] = [];
      // Reserve one decode/parse window plus the encoded output batch. Larger
      // individual records request more headroom before materializing them.
      await resources.admitMemory?.(sftWorkingBytes(CHUNK), "stage supervised learning examples");
      await this.directory();
      try {
        for (const source of sources) {
          const id = "sft-" + randomUUID();
          const output = await open(this.ownedPath(id), CREATE_OWNED, 0o600);
          const selection: BuildResourceSelection = { id, kind: "files", label: source.label, itemCount: 1, fileCount: 1 };
          staged.push(selection);
          try { Object.assign(selection, await writeSft(output, id, source, resources)); }
          finally { await output.close(); }
        }
        // Do not publish any selection until the entire picker batch validates.
        const now = new Date().toISOString();
        await selections.putSelectedBatch(staged.map(selection => ({
          ...selection, paths: [this.ownedPath(selection.id)], createdAt: now, updatedAt: now, state: "selected" as const
        })));
        return staged;
      } catch (error) {
        await Promise.all(staged.map(({ id }) => rm(this.ownedPath(id), { force: true })));
        throw error;
      }
    };
    return resources.run ? resources.run(work) : work();
  }
  private async directory(): Promise<void> {
    await mkdir(this.root, { recursive: true, mode: 0o700 });
    const info = await lstat(this.root);
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Learning material needs an app-owned directory.");
  }
  async stage(value: unknown): Promise<BuildResourceSelection> {
    if (typeof value !== "string" || !value.trim() || value.includes("\0")) throw new Error("Enter text to learn.");
    for (const point of value) if (point.length === 1 && point.charCodeAt(0) >= 0xd800 && point.charCodeAt(0) <= 0xdfff)
      throw new Error("Learning text contains invalid Unicode.");
    const work = async (): Promise<BuildResourceSelection> => {
      const bytes = Buffer.byteLength(value, "utf8");
      await this.options.resources.admitMemory?.(value.length * 2 + CHUNK * 4 + 8192, "stage pasted learning text", value.length * 2);
      await this.options.resources.checkWrite?.(bytes + 4096);
      await this.directory();
      const id = `learning-text-${randomUUID()}`, path = this.ownedPath(id);
      let created = false;
      try {
        const output = await open(path, CREATE_OWNED, 0o600);
        created = true;
        try {
          for (let start = 0; start < value.length;) {
            let end = Math.min(value.length, start + CHUNK);
            if (end < value.length && value.charCodeAt(end - 1) >= 0xd800 && value.charCodeAt(end - 1) <= 0xdbff) end--;
            await output.writeFile(value.slice(start, end), "utf8"); start = end;
          }
          await output.sync();
        } finally { await output.close(); }
        const now = new Date().toISOString();
        const selection: BuildResourceSelection = { id, kind: "files", label: "Pasted text", itemCount: 1, fileCount: 1, bytes };
        await this.options.selections.put({ ...selection, paths: [path], createdAt: now, updatedAt: now, state: "selected" });
        return selection;
      } catch (error) {
        const selection = await this.options.selections.get(id).catch(() => undefined);
        if (selection && selection.state !== "selected") throw error;
        if (selection) await this.options.selections.deleteSelected(id);
        if (created) await rm(path, { force: true });
        throw error;
      }
    };
    return this.options.resources.run ? this.options.resources.run(work) : work();
  }
  async discard(id: string): Promise<boolean> {
    if (!this.owns(id)) throw new Error("This is not an app-owned learning source.");
    const selection = await this.options.selections.get(id);
    if (!selection) return false;
    const path = this.ownedPath(id);
    if (selection.kind !== "files" || selection.paths.length !== 1 || selection.paths[0] !== path)
      throw new Error("Learning source ownership changed.");
    await this.directory();
    const info = await lstat(path).catch(error => { if (missing(error)) return undefined; throw error; });
    if (info && (!info.isFile() || info.isSymbolicLink() || info.nlink !== 1)) throw new Error("Learning source is not an owned file.");
    if (!await this.options.selections.deleteSelected(id)) return false;
    await rm(path, { force: true });
    return true;
  }
}
