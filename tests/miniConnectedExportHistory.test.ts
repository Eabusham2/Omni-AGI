import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, beforeEach, expect, it } from "vitest";
import { BRAIN_SCHEMA_VERSION } from "../src/shared/types";
import { ConversationLedger } from "../src/main/conversationLedger";
import { BrainActivityLedger } from "../src/main/brainActivityLedger";
import { validateMiniConnectedOmniArchive, writeMiniConnectedOmniArchive } from "../src/main/miniConnectedOmniArchive";
import { extractStreamingZip } from "../src/main/streamingZip";
import { validateNeuralConversationLedger } from "../src/main/neuralConversationIntegrity";
import * as exports from "../src/main/miniConnectedExportHistory";

const id = "joined-mini", architectureSha256 = "a".repeat(64);
const sha = (value: string | Buffer) => createHash("sha256").update(value).digest("hex");
let area: string;
beforeEach(async () => { area = await realpath(await mkdtemp(join(tmpdir(), ".connected-mini-export-"))); });
afterEach(async () => { await rm(area, { recursive: true, force: true }); });

it("creates empty native stores for the joined owner and retained parents without overwriting the selected files", async () => {
  for (const owner of [id, "retained-mini"]) {
    const path = join(area, owner + ".sqlite3");
    await exports.writeEmptyMiniConnectedExportStore(path, "conversation", owner);
    validateNeuralConversationLedger(path, owner);
    const db = new DatabaseSync(path, { readOnly: true });
    try {
      expect(db.prepare("SELECT count(*) AS n FROM entries").get()?.n).toBe(0);
      expect(db.prepare("SELECT value FROM meta WHERE key='format'").get()?.value).toBe("omni-neural-conversation-ledger");
    } finally { db.close(); }
    await expect(exports.writeEmptyMiniConnectedExportStore(path, "conversation", "other-owner")).rejects.toThrow();
    validateNeuralConversationLedger(path, owner);
  }
  const path = join(area, "working.sqlite3");
  await exports.writeEmptyMiniConnectedExportStore(path, "working", id);
  const db = new DatabaseSync(path, { readOnly: true });
  try { expect(db.prepare("SELECT count(*) AS n FROM working_pages").get()?.n).toBe(0); }
  finally { db.close(); }
});

it("does not propagate retained parent chat sidecars, actions, or temporary state as learned files", () => {
  const prefix = "engine/mini-connected-sources/regions/2/engine/";
  for (const scope of [prefix, prefix + "origin/"]) {
    for (const path of ["brain.json", "conversation.sqlite3", "state/working-memory.sqlite3", "state/concept-id-views/a.jsonl",
      "app-observation-audits/x.jsonl", ".execution/turn/m.json", "artifacts/a.png", "mcp-tasks/index.sqlite3", "chat.bak"])
      expect(exports.keepMiniConnectedExportMember(scope + path)).toBe(false);
    for (const path of ["state/blobs/" + sha("weights") + ".safetensors", "state/replay.sqlite3",
      "state/generations/" + sha("gen") + "/manifest.json", "whole-brain-catalog/blobs/" + sha("catalog") + ".json"])
      expect(exports.keepMiniConnectedExportMember(scope + path)).toBe(true);
  }
  expect(exports.keepMiniConnectedExportMember("engine/.execution/turn/manifest.json")).toBe(false);
  expect(exports.keepMiniConnectedExportMember("engine/mini-connected-state/" + "f".repeat(32) + "/conversation.sqlite3")).toBe(false);
  expect(exports.keepMiniConnectedExportMember("engine/mini-connected-state/" + "f".repeat(32) + "/replay.sqlite3")).toBe(true);
});

it("rebinds learned growth and overlay coordinates without exporting native execution or changing source receipts", () => {
  const oldParent = sha("parent with history"), projected = sha("parent without history");
  const root = { architectureSha256, selectedLinkBank: { descriptorSha256: architectureSha256, sha256: sha("old-bank") },
    connectedExecution: { turnId: "suspended-raw-turn" }, napEvaluation: { directory: "private-evaluation" },
    selectedRegions: [{ parentRootSha256: oldParent, core: { sha256: sha("weights") } }],
    expertGrowth: { regions: [{ parentRootSha256: oldParent }], births: [{ evidenceSha256: oldParent }] },
    depthGrowth: { regionIndex: 0, parentRootSha256: oldParent },
    routerGrowth: { regions: [{ parentRootSha256: oldParent }] } };
  const result = exports.rebindMiniConnectedExportRoot(root, new Map([[oldParent, projected]]), sha("graph"), sha("new-bank"));
  expect(result).toMatchObject({ architectureSha256: sha("graph"), selectedLinkBank: { descriptorSha256: sha("graph"), sha256: sha("new-bank") },
    selectedRegions: [{ parentRootSha256: projected, core: { sha256: sha("weights") } }],
    expertGrowth: { regions: [{ parentRootSha256: projected }], births: [{ evidenceSha256: oldParent }] },
    depthGrowth: { regionIndex: 0, parentRootSha256: projected }, routerGrowth: { regions: [{ parentRootSha256: projected }] } });
  expect(result).not.toHaveProperty("connectedExecution");
  expect(result).not.toHaveProperty("napEvaluation");
  expect(root.connectedExecution.turnId).toBe("suspended-raw-turn");
  expect(root.selectedRegions[0]?.parentRootSha256).toBe(oldParent);
});

it("identifies a history-free connected Mini archive without claiming it contains saved turns or recovery points", async () => {
  const brain = { id, name: "Joined", lineage: { rootId: id, generation: 0 } };
  const root = JSON.stringify({ format: "omni-mini-connected-engine", formatVersion: 1, brain_id: id, architectureSha256 });
  const stage = async (name: string) => {
    const storageDirectory = join(area, name, id), documentPath = join(area, name, "brain.json");
    await mkdir(join(storageDirectory, "engine"), { recursive: true });
    await writeFile(join(storageDirectory, "engine", "brain.json"), root);
    await writeFile(documentPath, JSON.stringify({ ...brain, schemaVersion: BRAIN_SCHEMA_VERSION, releaseFormat: "stable-1.0" }));
    return { storageDirectory, documentPath };
  };
  (await ConversationLedger.open(area, id)).close();
  (await BrainActivityLedger.open(area, id)).close();
  const source = { mode: "private-archive", brain,
    connectedMini: { version: 1, architectureSha256, currentRootSha256: sha(root), originRootSha256: sha(root) },
    current: await stage("current"), origin: await stage("origin"),
    conversationLedgerPath: join(area, "conversation", "ledger.sqlite3"), activityLedgerPath: BrainActivityLedger.databasePath(area) } as const;
  const destination = join(area, "mini.omni");
  await writeMiniConnectedOmniArchive(destination, source, { includeRawHistory: false });
  const archive = await extractStreamingZip(destination, area);
  const checked = await validateMiniConnectedOmniArchive(archive);
  expect(checked.manifest.recoveryPoints).toBeUndefined();
  expect(await readFile(join(archive.root, "model-card.md"), "utf8")).toMatch(/raw chat.*omitted/i);
  await writeMiniConnectedOmniArchive(destination, source);
  const full = await extractStreamingZip(destination, area);
  expect(await readFile(join(full.root, "model-card.md"), "utf8")).toMatch(/unsanitized saved state and history/i);
});
