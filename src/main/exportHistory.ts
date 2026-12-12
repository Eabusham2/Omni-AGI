import { createHash } from "node:crypto";
import { join } from "node:path";
import { basicIdentityLinks } from "./basicIdentityTransport";
import { writeMutableFileIsolated } from "./mutableFileIsolation";
import { readWholeBrainCatalogMetadata, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";
import type { StreamingZipSource } from "./streamingZip";
import type { BrainDocument } from "../shared/types";
import { omitNativeJsonObjectMember, rewriteNativeJsonValues } from "./nativeJsonValues";
import { emptyPortableWorkingMemoryCheckpoint } from "./portableWorkingMemory";

/** Project only the exported copy. The caller binds its new ledgers and origin checksum. */
export function withoutHostHistory(brain: BrainDocument): BrainDocument {
  const { conversation: _conversation, activity: _activity, ...rest } = brain;
  return { ...rest, messages: [], traces: [], journal: [], workingMemory: [] };
}

const emptyDigest = createHash("sha256").digest("hex");
const emptyHead = {
  format: "omni-neural-conversation-ledger", formatVersion: 1, totalEntries: 0, messageCount: 0,
  actionCount: 0, traceCount: 0, headSequence: 0, headSha256: "0".repeat(64), attentionEpoch: 0
};

/** Preserve native numeric lexemes and all unrelated learned state. In particular,
 * JSON.parse/stringify of the whole checkpoint breaks Python's sealed float values. */
export function withoutNativeHistory(raw: Uint8Array): Buffer {
  let wire = new TextDecoder("utf-8", { fatal: true }).decode(raw);
  const state = JSON.parse(wire);
  if (!state || typeof state !== "object" || Array.isArray(state)) throw new Error("Invalid native export metadata.");
  const edits = new Map<string, string>();
  const replace = (field: string, replacement: unknown) => {
    if (Object.hasOwn(state, field)) edits.set(JSON.stringify([field]), JSON.stringify(replacement));
  };
  replace("conversation", emptyHead);
  for (const field of ["messages", "traces", "completed_chat_turns", "accepted_chat_inputs",
    "pending_chat_slow_learning", "completed_chat_slow_learning", "recent_token_context", "workspace_items"]) replace(field, []);
  replace("recent_token_activity", { schema: "recent-token-activity-1", tokenHash: emptyDigest, spans: [],
    rawTextStored: false, rawTokenIdsStored: false });
  replace("current_context", { tokenCount: 0, tokenHash: "", recentTokenCount: 0, recentTokenHash: emptyDigest,
    sensorySlots: 0, updatedAt: typeof state.updated_at === "string" ? state.updated_at : "" });
  replace("paged_working_memory", emptyPortableWorkingMemoryCheckpoint());
  replace("fresh_attention_boundary", null);
  replace("attention_overlay", null);
  replace("app_observation_frontier", null);
  if (state.runtime_card && typeof state.runtime_card === "object") {
    for (const field of ["workspace", "fresh_attention", "current_context", "attentionOverlay", "conversation"]) {
      if (Object.hasOwn(state.runtime_card, field)) edits.set(JSON.stringify(["runtime_card", field]), "null");
    }
  }
  wire = rewriteNativeJsonValues(wire, edits);
  // An archived turn must not resume or repeat an effect after its evidence is removed.
  for (const field of ["native_execution", "ultra_execution", "idle_speech", "ultra_idle_speech", "completed_idle_speech"]) {
    if (Object.hasOwn(state, field)) wire = omitNativeJsonObjectMember(wire, field);
  }
  return Buffer.from(wire);
}

/** Copied Basic checkpoints retain their predecessor metadata as content-addressed
 * files. Rebind only those file receipts, oldest first, without changing any
 * learned generation, role, or the original instance's identity chain. */
export async function projectBasicHistory(entries: Record<string, StreamingZipSource>, scope: "current" | "origin",
  stage: string, options: WholeBrainCatalogReadOptions, checkDisk: (bytes: number) => Promise<void>): Promise<void> {
  const root = entries[scope === "current" ? "state/engine.json" : "origin/state/engine.json"]!;
  const raw = Buffer.from(root.contents!), links = basicIdentityLinks(JSON.parse(raw.toString("utf8")));
  const receipts: Array<{ path: string; sha256: string; bytes: number }> = [];
  const rebind = (bytes: Buffer) => {
    if (!receipts.length) return bytes;
    const wire = bytes.toString("utf8"), metadata = JSON.parse(wire);
    const edits = new Map(receipts.map((receipt, index) =>
      [JSON.stringify(["basicBirthIdentity", "links", String(index), "sourceRoot"]), JSON.stringify(receipt)]));
    if (metadata.basicIdentityTransport) edits.set(JSON.stringify(["basicIdentityTransport", "link", "sourceRoot"]),
      JSON.stringify(receipts.at(-1)));
    return Buffer.from(rewriteNativeJsonValues(wire, edits));
  };
  const prefix = "mutable/" + scope + "/basic-identity/";
  const original = new Map(Object.entries(entries).filter(([name]) => name.startsWith(prefix)));
  if (original.size !== links.length) throw new Error("Basic export has an incomplete predecessor history.");
  for (const name of original.keys()) delete entries[name];
  for (const link of links) {
    const prior = link.sourceRoot as { sha256: string; bytes: number };
    const source = original.get(prefix + prior.sha256 + ".json");
    if (!source?.sourcePath) throw new Error("Basic export lost a predecessor checkpoint.");
    const selected = await readWholeBrainCatalogMetadata(source.sourcePath, options, prior);
    const next = rebind(withoutNativeHistory(selected.raw));
    const sha256 = createHash("sha256").update(next).digest("hex"), name = prefix + sha256 + ".json";
    const sourcePath = join(stage, name);
    await checkDisk(next.length);
    await writeMutableFileIsolated(sourcePath, next);
    entries[name] = { name, sourcePath };
    receipts.push({ path: "state/basic-identity/" + sha256 + ".json", bytes: next.length, sha256 });
  }
  if (receipts.length) root.contents = rebind(raw);
}
