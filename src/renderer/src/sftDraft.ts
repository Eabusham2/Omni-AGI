import type { SpecificLearnRequest } from "../../shared/learning";
import type { BuildResourceSelection } from "../../shared/types";
import { SFT_CATALOG } from "../../shared/sft";

export function hasSftSample(rows: BuildResourceSelection[]): boolean {
  return SFT_CATALOG.some(item => item.download && rows.some(row => row.label === item.title));
}

export interface SftDraft {
  original: BuildResourceSelection[];
  staged: BuildResourceSelection[];
  rows: BuildResourceSelection[];
  requestId: string;
}

export function beginSftDraft(original: BuildResourceSelection[]): SftDraft {
  return { original, staged: [], rows: original, requestId: crypto.randomUUID() };
}

type Edit =
  | { type: "add"; rows: BuildResourceSelection[] }
  | { type: "move"; from: number; to: number }
  | { type: "remove"; index: number };

export function editSftDraft(draft: SftDraft, edit: Edit): SftDraft {
  if (edit.type === "add") {
    if (!edit.rows.length) return draft;
    return { ...draft, staged: [...draft.staged, ...edit.rows], rows: [...draft.rows, ...edit.rows], requestId: crypto.randomUUID() };
  }
  const from = edit.type === "move" ? edit.from : edit.index;
  const row = draft.rows[from];
  if (!row) return draft;
  const rows = draft.rows.slice();
  rows.splice(from, 1);
  if (edit.type === "move") {
    if (edit.to === from || !draft.rows[edit.to]) return draft;
    rows.splice(edit.to, 0, row);
  }
  return { ...draft, rows, requestId: crypto.randomUUID() };
}

// Defer detaching removed selections until the user accepts or cancels the edit.
export function finishSftDraft(draft: SftDraft, action: "confirm" | "cancel") {
  const rows = action === "confirm" ? draft.rows : draft.original;
  const keep = new Set(rows.map(row => row.id));
  const discard = [...draft.original, ...draft.staged].map(row => row.id).filter(id => !keep.has(id));
  return { rows, discard };
}

export function sftLearnRequest(brainId: string, rows: BuildResourceSelection[], requestId: string): SpecificLearnRequest {
  return { brainId, requestId, inputs: rows.map(row => ({ kind: "selection", selectionId: row.id })) };
}

// The wizard stays mounted in the library. Forget its queue immediately;
// only cancellation may detach copies, never a build that took ownership.
export function clearSftBuildSelection(
  rows: BuildResourceSelection[],
  setSftSets: (rows: BuildResourceSelection[]) => void,
  discard?: (id: string) => Promise<boolean>
) {
  setSftSets([]);
  if (discard) for (const row of rows) void discard(row.id).catch(() => undefined);
}
