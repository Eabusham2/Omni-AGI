import { constants, type BigIntStats } from "node:fs";
import { lstat, mkdir, open, opendir, realpath } from "node:fs/promises";
import { extname, join, relative, sep } from "node:path";
import { rankRag, type RagHit } from "../shared/rag";

const TEXT = new Set([
  ".txt", ".md", ".markdown", ".mdx", ".rst", ".log", ".csv", ".tsv", ".json", ".jsonl", ".ndjson",
  ".yaml", ".yml", ".toml", ".xml", ".html", ".htm", ".css", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
  ".py", ".sh", ".go", ".java", ".cs", ".c", ".cpp", ".h", ".rs", ".rb", ".sql", ".swift", ".kt", ".php"
]);
const MAX_FILE = 1024 * 1024;
const MAX_BYTES = 8 * MAX_FILE;

/** Only the desktop decides which directory to open. Do not accept a renderer path. */
export async function ensureRagFolder(deviceDataRoot: string): Promise<string> {
  try {
    const folder = join(await realpath(deviceDataRoot), "RAG");
    await mkdir(folder, { recursive: true, mode: 0o700 });
    if ((await lstat(folder)).isDirectory() && await realpath(folder) === folder) return folder;
  } catch { /* Do not surface installation paths in IPC errors. */ }
  throw new Error("The RAG folder is unavailable. Check that it is a regular folder on this device.");
}

function unchanged(a: BigIntStats, b: BigIntStats): boolean {
  return a.dev === b.dev && a.ino === b.ino && a.size === b.size && a.nlink === b.nlink &&
    a.ctimeNs === b.ctimeNs && a.mtimeNs === b.mtimeNs;
}

async function readText(path: string, expected: BigIntStats): Promise<string | undefined> {
  const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0));
  try {
    if (!unchanged(expected, await file.stat({ bigint: true })) || await realpath(path) !== path) return;
    const buffer = Buffer.alloc(Number(expected.size));
    for (let offset = 0; offset < buffer.length;) {
      const { bytesRead } = await file.read(buffer, offset, buffer.length - offset, offset);
      if (!bytesRead) return;
      offset += bytesRead;
    }
    if (!unchanged(expected, await file.stat({ bigint: true })) ||
        !unchanged(expected, await lstat(path, { bigint: true })) || await realpath(path) !== path) return;
    const text = new TextDecoder("utf-8", { fatal: true }).decode(buffer);
    if (text.trim() && !/[\x00-\x08\x0e-\x1f\x7f]/.test(text)) return text;
  } finally { await file.close(); }
}

/** Read on demand so edits and removals take effect on the next query. */
export async function searchRagFolder(deviceDataRoot: string, query: string, signal?: AbortSignal): Promise<{ hits: RagHit[]; skipped: number }> {
  signal?.throwIfAborted();
  if (typeof query !== "string" || !query.trim()) throw new Error("Enter a question to search the RAG folder.");
  const root = await ensureRagFolder(deviceDataRoot);
  const docs: Array<{ source: string; text: string }> = [];
  let skipped = 0, entries = 0, bytes = 0, files = 0;
  async function visit(directory: string, depth: number): Promise<boolean> {
    if (!(await lstat(directory)).isDirectory() || await realpath(directory) !== directory) {
      skipped++; return true;
    }
    for await (const entry of await opendir(directory)) {
      signal?.throwIfAborted();
      if (++entries > 2048 || files >= 256 || bytes >= MAX_BYTES) { skipped++; return false; }
      if (entry.name.startsWith(".") || /[\\\x00-\x1f\x7f]/.test(entry.name) || entry.isSymbolicLink()) { skipped++; continue; }
      const path = join(directory, entry.name);
      try {
        const info = await lstat(path, { bigint: true });
        if (info.isDirectory() && depth < 8) {
          if (!await visit(path, depth + 1)) return false;
          continue;
        }
        const size = Number(info.size);
        if (!info.isFile() || info.nlink !== 1n || !TEXT.has(extname(entry.name).toLowerCase()) ||
            !size || size > MAX_FILE || size + bytes > MAX_BYTES || await realpath(path) !== path) {
          skipped++; continue;
        }
        files++; bytes += size;
        const text = await readText(path, info);
        if (text) docs.push({ source: relative(root, path).split(sep).join("/"), text });
        else skipped++;
      } catch { signal?.throwIfAborted(); skipped++; }
    }
    return true;
  }
  try { await visit(root, 0); }
  catch { signal?.throwIfAborted(); throw new Error("The RAG folder could not be read."); }
  signal?.throwIfAborted();
  return { hits: rankRag(query, docs), skipped };
}
