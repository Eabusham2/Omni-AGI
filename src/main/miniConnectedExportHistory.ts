import { open } from "node:fs/promises";
import { DatabaseSync } from "node:sqlite";
import { sqliteFilename } from "./sqliteFilename";
import { safeWholeBrainCatalogPath } from "./wholeBrainCatalogPortability";

/** A format-9 Root is already validated canonical JSON. Only parent
 * coordinates move; equal-valued evidence or learned checksums do not. */
export function rebindMiniConnectedExportRoot(root: Record<string, unknown>, parents: ReadonlyMap<string, string>,
  architectureSha256: string, bankSha256: string): Record<string, unknown> {
  if (root.unlearningSourceFence !== undefined)
    throw new Error("Connected Mini cannot omit a conversation ledger required by its private unlearning fence.");
  const { connectedExecution: _pause, napEvaluation: _evaluation, ...selected } = root;
  return JSON.parse(JSON.stringify({ ...selected, architectureSha256,
    selectedLinkBank: { ...(root.selectedLinkBank as object), descriptorSha256: architectureSha256, sha256: bankSha256 }
  }, (key, value) => {
    if (key !== "parentRootSha256") return value;
    const replacement = parents.get(value);
    if (!replacement) throw new Error("Connected Mini history projection has an unbound retained regional ancestor.");
    return replacement;
  }));
}

/** Only immutable model members are copied verbatim. The graph, selected
 * roots, link-bank header and dialogue/working stores are written separately.
 * Retained solo snapshots can contain entire origins and execution sidecars. */
export function keepMiniConnectedExportMember(path: string): boolean {
  const parent = /^engine\/mini-connected-sources\/regions\/\d+\/engine\/(?:origin\/)?(.+)$/.exec(path)?.[1];
  if (parent) return safeWholeBrainCatalogPath(parent) ||
    /^state\/(?:manifest\.json|replay\.sqlite3|generations\/[a-f0-9]{64}\/manifest\.json|blobs\/[a-f0-9]{64}\.safetensors)$/.test(parent) ||
    parent.startsWith("evaluation/");
  return /^engine\/mini-connected-(?:live\/[a-f0-9]{32}\/\d+-(?:core|activity)\.safetensors|state\/[a-f0-9]{32}\/replay\.sqlite3)$/.test(path);
}

/** Selected format-9 roles and retained format-8 snapshots require actual
 * standalone SQLite images. Never sanitize by deleting rows in old files:
 * free pages, event logs and controller/queue tables would retain payloads.
 * The engine initializes its optional event log on its writable copy. */
export async function writeEmptyMiniConnectedExportStore(path: string, role: "conversation" | "working", owner: string) {
  const handle = await open(path, "wx", 0o600);
  await handle.close();
  const db = new DatabaseSync(sqliteFilename(path), { allowExtension: false });
  try {
    db.exec("PRAGMA journal_mode=DELETE; PRAGMA trusted_schema=OFF; BEGIN");
    if (role === "working") {
      db.exec("CREATE TABLE working_pages(sequence INTEGER PRIMARY KEY AUTOINCREMENT, page_id TEXT NOT NULL UNIQUE," +
        "assembly_id TEXT NOT NULL, metadata_json TEXT NOT NULL, sha256 TEXT NOT NULL, dtype TEXT NOT NULL," +
        "shape_json TEXT NOT NULL, payload BLOB NOT NULL, updated_at REAL NOT NULL)");
    } else {
      db.exec("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);" +
        "CREATE TABLE entries(sequence INTEGER PRIMARY KEY,entry_key TEXT NOT NULL UNIQUE," +
        "kind TEXT NOT NULL CHECK(kind IN ('message','action','trace')),created_at TEXT NOT NULL,attention_epoch INTEGER NOT NULL," +
        "payload_json TEXT NOT NULL,payload_sha256 TEXT NOT NULL,previous_sha256 TEXT NOT NULL,row_sha256 TEXT NOT NULL UNIQUE);" +
        "CREATE TABLE unlearning_redactions(entry_key TEXT PRIMARY KEY,current_sha256 TEXT NOT NULL,suppressed INTEGER NOT NULL);" +
        "CREATE TABLE unlearning_selections(selection_sha256 TEXT PRIMARY KEY,entry_key TEXT NOT NULL,source_sha256 TEXT NOT NULL," +
        "replacement_sha256 TEXT NOT NULL,source_text_sha256 TEXT,revision INTEGER NOT NULL);" +
        "CREATE TABLE unlearning_learning_exclusions(selection_sha256 TEXT PRIMARY KEY,entry_key TEXT NOT NULL,source_sha256 TEXT NOT NULL," +
        "source_text_sha256 TEXT,revision INTEGER NOT NULL,retained INTEGER NOT NULL DEFAULT 0)");
      db.prepare("INSERT INTO meta VALUES ('brain_id',?),('format','omni-neural-conversation-ledger')").run(owner);
    }
    db.exec("COMMIT");
  } finally { db.close(); }
}
