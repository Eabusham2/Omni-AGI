import { useLayoutEffect, useRef, type PointerEvent, type ReactNode } from "react";
import { flushSync } from "react-dom";
import "./datasetOrder.css";

export function moveDataset<T>(rows: T[], from: number, to: number): T[] {
  if (from === to || !(from in rows) || !(to in rows)) return rows;
  const next = rows.slice();
  next.splice(to, 0, next.splice(from, 1)[0]!);
  return next;
}

interface OrderProps<T> {
  rows: T[];
  label: string;
  className: string;
  disabled?: boolean;
  name: (row: T) => string;
  children: (row: T, index: number) => ReactNode;
  onMove: (from: number, to: number) => void;
}

function scrollParent(list: HTMLElement) {
  for (let node = list.parentElement; node; node = node.parentElement) {
    if (node.scrollHeight > node.clientHeight && /auto|scroll/.test(getComputedStyle(node).overflowY)) return node;
  }
  return null;
}

// Preview with transforms only. The underlying training order changes once,
// on release, so losing capture or cancelling cannot submit a partial move.
export function DatasetOrder<T extends { id: string }>({ rows, label, className, disabled, name, children, onMove }: OrderProps<T>) {
  const list = useRef<HTMLOListElement>(null);
  const drag = useRef<{ id: number; move: (y: number) => void; finish: (commit: boolean) => void } | null>(null);
  useLayoutEffect(() => () => drag.current?.finish(false), [rows, disabled]);
  if (!rows.length) return null;

  const start = (event: PointerEvent<HTMLButtonElement>, from: number) => {
    const root = list.current;
    if (!root || disabled || drag.current || !event.isPrimary || event.button !== 0 || rows.length < 2) return;
    const handle = event.currentTarget;
    handle.setPointerCapture(event.pointerId);
    const items = Array.from(root.children) as HTMLElement[];
    const row = items[from]!;
    const parent = scrollParent(root);
    const boxes = items.map(item => ({ top: item.offsetTop, height: item.offsetHeight }));
    const { top, height } = boxes[from]!;
    const stride = height + (parseFloat(getComputedStyle(root).rowGap) || 0);
    const grab = event.clientY - root.getBoundingClientRect().top - top;
    let pointer = event.clientY, to = -1, frame = 0;
    root.classList.add("is-sorting");
    row.classList.add("is-lifted");
    root.style.setProperty("--slot-height", height + "px");

    function preview(y: number) {
      pointer = y;
      const delta = y - root!.getBoundingClientRect().top - grab - top;
      row.style.translate = "5px " + delta + "px";
      let target = from;
      // Compare the leading edge to the original midpoints, not the moving
      // rows. Expanded file details can make neighboring rows unequal.
      for (const [i, box] of boxes.entries()) {
        const center = box.top + box.height / 2;
        if (i < from && top + delta < center) { target = i; break; }
        if (i > from && top + height + delta > center) target = i;
      }
      if (target === to) return;
      to = target;
      const slot = boxes[to]!;
      root!.style.setProperty("--slot-top", (slot.top + (to > from ? slot.height - height : 0)) + "px");
      items.forEach((item, i) => {
        if (i !== from) item.style.translate = i >= to && i < from ? "0 " + stride + "px"
          : i <= to && i > from ? "0 " + -stride + "px" : "";
      });
    }
    function scroll() {
      if (!parent) return;
      const bounds = parent.getBoundingClientRect();
      const edge = pointer < bounds.top + 32 ? pointer - bounds.top - 32 : Math.max(0, pointer - bounds.bottom + 32);
      if (edge) {
        parent.scrollTop += Math.max(-14, Math.min(14, edge / 3));
        preview(pointer);
      }
      frame = requestAnimationFrame(scroll);
    }
    const finish = (commit: boolean) => {
      drag.current = null;
      cancelAnimationFrame(frame);
      const before = items.map(item => item.getBoundingClientRect());
      root.classList.remove("is-sorting");
      root.style.removeProperty("--slot-height");
      root.style.removeProperty("--slot-top");
      row.classList.remove("is-lifted");
      for (const item of items) item.style.removeProperty("translate");
      if (commit && from !== to) flushSync(() => onMove(from, to));
      if (!root.isConnected || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
      const after = items.map(item => item.getBoundingClientRect());
      items.forEach((item, i) => {
        const dy = before[i]!.top - after[i]!.top;
        if (dy || i === from) item.animate([
          { translate: (i === from ? "5px " : "0 ") + dy + "px" }, { translate: "0 0" }
        ], { duration: 185, easing: "cubic-bezier(.2,.85,.32,1.15)" });
      });
    };
    drag.current = { id: event.pointerId, move: preview, finish };
    preview(pointer);
    if (parent) frame = requestAnimationFrame(scroll);
  };
  return <ol className={`dataset-order ${className}`} ref={list} aria-label={label}>
    {rows.map((row, index) => <li key={row.id}>
      <button type="button" className="dataset-order__handle" disabled={disabled || rows.length < 2}
        title="Drag to reorder or use the arrow keys"
        aria-label={`Move ${name(row)}, ${index + 1} of ${rows.length}`} aria-keyshortcuts="ArrowUp ArrowDown"
        onPointerDown={event => start(event, index)}
        onPointerMove={event => { if (drag.current?.id === event.pointerId) drag.current.move(event.clientY); }}
        onPointerUp={event => {
          if (drag.current?.id !== event.pointerId) return;
          drag.current.move(event.clientY);
          drag.current.finish(true);
        }}
        onLostPointerCapture={event => { if (drag.current?.id === event.pointerId) drag.current.finish(false); }}
        onPointerCancel={event => { if (drag.current?.id === event.pointerId) drag.current.finish(false); }}
        onKeyDown={event => {
          if (event.key === "Escape" && drag.current) {
            event.preventDefault(); event.stopPropagation(); drag.current.finish(false);
          } else if (!drag.current && (event.key === "ArrowUp" || event.key === "ArrowDown")) {
            event.preventDefault();
            const target = index + (event.key === "ArrowUp" ? -1 : 1);
            if (rows[target]) onMove(index, target);
          }
        }}>
        <svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" strokeWidth="1.7"
          strokeLinecap="round" aria-hidden="true"><path d="M2 4.5h14M2 9h14M2 13.5h14" /></svg>
      </button>
      {children(row, index)}
    </li>)}
  </ol>;
}
