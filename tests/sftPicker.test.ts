import { describe, expect, it } from "vitest";
import type { BuildResourceSelection } from "../src/shared/types";
import { beginSftDraft, clearSftBuildSelection, editSftDraft, finishSftDraft, sftLearnRequest, hasSftSample } from "../src/renderer/src/sftDraft";

function selection(name: string): BuildResourceSelection {
  return { id: `sft-${name}`, kind: "files", label: `${name}.jsonl`, bytes: 123, itemCount: 1 };
}

describe("ordered supervised fine-tuning", () => {
  it("keeps overlapping UltraChat samples out of the same draft without blocking custom files", () => {
    const sample = { ...selection("download"), label: "UltraChat · 1,000 conversations" };
    expect(hasSftSample([sample])).toBe(true);
    expect(hasSftSample([selection("UltraChat")])).toBe(false);
  });

  it("moves C to first without mutating the approved order and sends only ordered host identities", () => {
    const saved = [selection("A"), selection("B"), selection("C")];
    const draft = editSftDraft(beginSftDraft(saved), { type: "move", from: 2, to: 0 });
    expect(saved.map(row => row.id)).toEqual(["sft-A", "sft-B", "sft-C"]);
    const result = finishSftDraft(draft, "confirm");
    expect(result.rows.map(row => row.id)).toEqual(["sft-C", "sft-A", "sft-B"]);
    expect(result.discard).toEqual([]);
    expect(sftLearnRequest("brain", result.rows, draft.requestId)).toEqual({
      brainId: "brain", requestId: draft.requestId,
      inputs: [
        { kind: "selection", selectionId: "sft-C" },
        { kind: "selection", selectionId: "sft-A" },
        { kind: "selection", selectionId: "sft-B" }
      ]
    });
  });

  it("cancels edits without discarding a previously approved set, even after removing it", () => {
    const saved = [selection("A"), selection("B")];
    let draft = editSftDraft(beginSftDraft(saved), { type: "add", rows: [selection("C"), selection("D")] });
    draft = editSftDraft(draft, { type: "remove", index: 0 });
    draft = editSftDraft(draft, { type: "move", from: 2, to: 0 });
    draft = editSftDraft(draft, { type: "remove", index: 2 });
    expect(finishSftDraft(draft, "cancel")).toEqual({ rows: saved, discard: ["sft-C", "sft-D"] });
    expect(finishSftDraft(draft, "confirm")).toEqual({ rows: [selection("D"), selection("B")], discard: ["sft-A", "sft-C"] });
  });

  it("keeps the retry identity until the order changes and starts each new Apply with a fresh identity", () => {
    const saved = [selection("A"), selection("B")];
    const draft = beginSftDraft(saved);
    const unchanged = editSftDraft(draft, { type: "add", rows: [] });
    expect(unchanged.requestId).toBe(draft.requestId);
    expect(editSftDraft(draft, { type: "move", from: 0, to: 1 }).requestId).not.toBe(draft.requestId);
    expect(beginSftDraft(saved).requestId).not.toBe(draft.requestId);
  });

  it("clears the retained wizard before a cancelled selection can fail to detach", () => {
    let approved = [selection("A"), selection("B")];
    const releases: [string, number][] = [];
    clearSftBuildSelection(approved, rows => { approved = rows; }, async id => {
      releases.push([id, approved.length]);
      throw new Error("Temporary copy could not be removed");
    });
    expect(approved).toEqual([]);
    expect(releases).toEqual([["sft-A", 0], ["sft-B", 0]]);
  });

  it("forgets an accepted build without changing its transferred order or reusing it for the next build", () => {
    let approved = [selection("C"), selection("A")];
    const transferred = approved;
    clearSftBuildSelection(approved, rows => { approved = rows; });
    expect(approved).toEqual([]);
    expect(transferred.map(row => row.id)).toEqual(["sft-C", "sft-A"]);
  });
});
