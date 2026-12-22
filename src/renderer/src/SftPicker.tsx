import { useEffect, useId, useRef, useState } from "react";
import { SFT_CATALOG } from "../../shared/sft";
import type { BuildResourceSelection, OmniApi } from "../../shared/types";
import { beginSftDraft, editSftDraft, finishSftDraft, hasSftSample } from "./sftDraft";
import { starterMaterialSize } from "./InitialLearningMaterials";
import { Icon } from "./icons";
import { conciseUiMessage } from "./uiPresentation";
import "./onboarding.css";
import "./sftPicker.css";

type PickerProps = {
  data?: Partial<Pick<OmniApi["data"], "selectSftSets" | "discardBuildResource">>;
  disabled?: boolean;
} & (
  | { phase: "build"; selections: BuildResourceSelection[]; onConfirm(rows: BuildResourceSelection[]): void }
  | { phase: "learn"; onConfirm(rows: BuildResourceSelection[], requestId: string): Promise<void> }
);

function summary(rows: BuildResourceSelection[]) {
  const size = rows.reduce((total, row) => total + (row.bytes ?? 0), 0);
  return `${rows.length} set${rows.length === 1 ? "" : "s"}${size > 0 ? ` · ${starterMaterialSize(size)}` : ""}`;
}

export function SftPicker(props: PickerProps) {
  const [open, setOpen] = useState(false);
  const [warning, setWarning] = useState("");
  const available = props.data?.selectSftSets && props.data.discardBuildResource;
  const rows = props.phase === "build" ? props.selections : [];
  const release = (ids: string[]) => {
    for (const id of ids) void props.data?.discardBuildResource?.(id).catch(error =>
      setWarning(conciseUiMessage(error, "A temporary SFT copy could not be removed.")));
  };
  return <section className="sft-picker" aria-label="Supervised fine-tuning">
    <div className="sft-picker__intro">
      <div><strong>Supervised fine-tuning (SFT)</strong>
        <p>{!available ? "Available in the desktop app." : props.phase === "build"
          ? "Optional. Practice replies after initial datasets and before final replay."
          : "Teach this brain from example replies in the order you choose."}</p>
      </div>
      <button type="button" className="button button--secondary" aria-haspopup="dialog"
        disabled={!available || props.disabled} onClick={() => setOpen(true)}>
        {props.phase === "learn" ? "Apply SFT" : rows.length ? "Edit SFT order" : "Choose SFT sets"}
      </button>
    </div>
    {rows.length > 0 && <p><strong>{summary(rows)}</strong> · {rows.map(row => row.label).join(" → ")}</p>}
    {warning && <p role="alert">{warning}</p>}
    {open && <SftDialog {...props} release={release} onClose={() => setOpen(false)} />}
  </section>;
}

function SftDialog(props: PickerProps & { release(ids: string[]): void; onClose(): void }) {
  const title = useId(), description = useId();
  const modal = useRef<HTMLDialogElement>(null);
  const [draft, setDraft] = useState(() => beginSftDraft(props.phase === "build" ? props.selections : []));
  // A pending file response belongs to this edit only. After cancel or submit
  // the dialog no longer owns any selections that could be sent to training.
  const active = useRef<typeof draft | null>(draft);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState<"adding" | "downloading" | "applying">();
  const sampleSelected = hasSftSample(draft.rows);
  const locked = Boolean(busy || props.disabled);
  const canConfirm = draft.rows.length > 0 || (props.phase === "build" && draft.original.length > 0);
  const discardDraft = () => {
    if (active.current) props.release(finishSftDraft(active.current, "cancel").discard);
    active.current = null;
  };
  useEffect(() => {
    const dialog = modal.current!;
    active.current = draft;
    dialog.showModal();
    return () => { dialog.close(); discardDraft(); };
  }, []);

  const cancel = () => {
    if (!active.current) return;
    discardDraft(); props.onClose();
  };
  const edit = (action: Parameters<typeof editSftDraft>[1], message: string) => {
    if (!active.current) return;
    active.current = editSftDraft(active.current, action);
    setDraft(active.current); setStatus(message); setError("");
  };
  const choose = async (id?: string) => {
    if (locked || !props.data?.selectSftSets) return;
    setBusy(SFT_CATALOG.some(item => item.download && item.id === id) ? "downloading" : "adding"); setError("");
    try {
      const rows = await props.data.selectSftSets(id);
      if (!active.current) { props.release(rows.map(row => row.id)); return; }
      if (rows.length) edit({ type: "add", rows }, `Added ${summary(rows)}.`);
    } catch (failure) { setError(conciseUiMessage(failure, "Could not add the selected sets.")); }
    finally { setBusy(undefined); }
  };
  const confirm = async () => {
    if (!active.current || locked || !canConfirm) return;
    const { rows, discard } = finishSftDraft(draft, "confirm");
    active.current = null;
    setBusy("applying"); setError("");
    try {
      if (props.phase === "build") props.onConfirm(rows);
      else await props.onConfirm(rows, draft.requestId);
      props.release(discard); props.onClose();
    } catch (failure) {
      if (!modal.current) { props.release(finishSftDraft(draft, "cancel").discard); return; }
      active.current = draft;
      setError(conciseUiMessage(failure, "Could not submit the SFT sets. Review your selections and retry."));
      setBusy(undefined);
    }
  };

  return <dialog ref={modal} className="onboarding-backdrop" aria-modal="true"
    aria-labelledby={title} aria-describedby={description}
    onCancel={event => { event.preventDefault(); event.stopPropagation(); cancel(); }}>
    <div className="onboarding-tour sft-dialog">
      <header className="onboarding-header">
        <h2 id={title} tabIndex={-1} autoFocus>Supervised fine-tuning</h2>
        <button type="button" className="button button--ghost" aria-label="Close SFT picker"
          disabled={busy === "applying"} onClick={cancel}><Icon name="close" size={16} /></button>
      </header>
      <div className="onboarding-body">
        <p id={description}>Only assistant replies are training targets. Prompts provide context. {props.phase === "build"
          ? "Build runs these sets after your initial datasets and before final replay."
          : "Confirm to update this brain in a separate learning task. Your Learn draft stays unchanged."}</p>
        <div className="sft-dialog__catalog">
          {SFT_CATALOG.map(set => <button key={set.id} type="button" disabled={locked || Boolean(set.download && sampleSelected)}
            onClick={() => void choose(set.id)}>
            <strong><Icon name="plus" size={14} />{set.title}</strong><span>{set.description}</span>
          </button>)}
        </div>
        <div className="sft-dialog__files">
          <button type="button" className="button button--secondary" disabled={locked} onClick={() => void choose()}>
            <Icon name="file" size={15} /> Add local files
          </button>
          <span>JSONL, NDJSON or JSON · messages, prompt/completion or instruction/output</span>
        </div>
        <div>
          <h3>Training order · {summary(draft.rows)}</h3>
          <p>{draft.rows.length ? "Drag a handle or use Up and Down to change the order." : "Choose a lesson or add your own files."}</p>
          <SftOrder rows={draft.rows} disabled={locked}
            onMove={(from, to) => edit({ type: "move", from, to }, `Moved ${draft.rows[from]?.label} to position ${to + 1}.`)}
            onRemove={index => edit({ type: "remove", index }, `Removed ${draft.rows[index]?.label}.`)} />
        </div>
      </div>
      <footer className="sft-dialog__actions">
        {error && <p role="alert">{error}</p>}
        <p role="status">{busy === "downloading" ? "Downloading and checking UltraChat…" :
          busy === "adding" ? "Checking examples…" : busy ? "Submitting…" : status}</p>
        <button type="button" className="button button--secondary" disabled={busy === "applying"} onClick={cancel}>Cancel</button>
        <button type="button" className="button button--primary" disabled={locked || !canConfirm} onClick={() => void confirm()}>
          {props.phase === "learn" ? "Confirm & apply SFT" : draft.rows.length ? "Confirm SFT order" : "Remove SFT"}
        </button>
      </footer>
    </div>
  </dialog>;
}

function SftOrder({ rows, disabled, onMove, onRemove }: {
  rows: BuildResourceSelection[];
  disabled: boolean;
  onMove(from: number, to: number): void;
  onRemove(index: number): void;
}) {
  const [drag, setDrag] = useState<{ pointer: number; from: number; to: number }>();
  if (!rows.length) return null;
  const target = (event: React.PointerEvent) => {
    const hit = document.elementFromPoint(event.clientX, event.clientY)?.closest<HTMLElement>("[data-sft-index]");
    return hit ? Number(hit.dataset.sftIndex) : -1;
  };
  return <ol className="sft-dialog__order" aria-label="SFT sets in training order">
    {rows.map((row, index) => <li key={row.id} data-sft-index={index}
      className={drag?.from === index ? "is-dragging" : drag?.to === index ? "is-target" : ""}>
      <span className="sft-dialog__handle" aria-hidden="true"
        onPointerDown={event => {
          if (disabled || !event.isPrimary || event.button !== 0 || rows.length < 2) return;
          event.currentTarget.setPointerCapture(event.pointerId);
          setDrag({ pointer: event.pointerId, from: index, to: index });
        }}
        onPointerMove={event => {
          if (drag?.pointer !== event.pointerId) return;
          const to = target(event);
          if (to !== drag.to) setDrag({ ...drag, to });
        }}
        onPointerUp={event => {
          if (drag?.pointer !== event.pointerId) return;
          setDrag(undefined);
          const to = target(event);
          if (!disabled && to >= 0 && to !== drag.from) onMove(drag.from, to);
        }}
        onPointerCancel={() => setDrag(undefined)} onLostPointerCapture={() => setDrag(undefined)}>
        ⠿
      </span>
      <span className="sft-dialog__label"><strong>{index + 1}. {row.label}</strong>
        {row.bytes !== undefined && <small>{starterMaterialSize(row.bytes)}</small>}
      </span>
      <div>
        <button type="button" className="button button--secondary" disabled={disabled || index === 0}
          aria-label={`Move ${row.label} up`} onClick={() => onMove(index, index - 1)}>Up</button>
        <button type="button" className="button button--secondary" disabled={disabled || index === rows.length - 1}
          aria-label={`Move ${row.label} down`} onClick={() => onMove(index, index + 1)}>Down</button>
        <button type="button" className="button button--ghost" disabled={disabled}
          aria-label={`Remove ${row.label}`} onClick={() => onRemove(index)}>Remove</button>
      </div>
    </li>)}
  </ol>;
}
