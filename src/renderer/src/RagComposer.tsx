import { useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { chatInputCapacity } from "../../shared/chatInput";
import { ragMessage, ragRequest, rankWebRag, type RagHit } from "../../shared/rag";
import type { OmniApi, ToolInvocation } from "../../shared/types";
import { Icon } from "./icons";
import "./ragComposer.css";

type Props = {
  brainId: string; draft: string; contextTokens: number; disabled: boolean;
  onUse(message: string, send: boolean): void;
};

export function RagComposer(props: Props) {
  const [open, setOpen] = useState(false);
  const api = window.omni;
  if (!api?.rag) return null;
  return <>
    <button type="button" className="universal-source-picker__trigger" disabled={props.disabled}
      aria-label="RAG" aria-haspopup="dialog" title="Find references in your folder, an online page or web search"
      onClick={() => setOpen(true)}><Icon name="search" size={16} /><span>RAG</span></button>
    {open && createPortal(<RagDialog {...props} api={api} close={() => setOpen(false)} />, document.body)}
  </>;
}

type Approval = { request: ToolInvocation; token: string; summary?: string };
function RagDialog({ brainId, draft, contextTokens, disabled, onUse, api, close }: Props & { api: OmniApi; close(): void }) {
  const dialog = useRef<HTMLDialogElement>(null), title = useId(), mounted = useRef(false);
  const original = useRef(draft);
  const [question, setQuestion] = useState(draft);
  const [mode, setMode] = useState<"Folder" | "Online page" | "Web search">("Folder");
  const [query, setQuery] = useState(""), [url, setUrl] = useState("");
  const [hits, setHits] = useState<RagHit[]>([]), [chosen, setChosen] = useState<RagHit[]>([]);
  const [busy, setBusy] = useState(false), [status, setStatus] = useState("");
  const [approval, setApproval] = useState<Approval>();
  const pending = useRef<Approval | undefined>(undefined);
  const decline = (token: string) => void api.tool.declineApproval(brainId, token).catch(() => {});
  const resetApproval = () => {
    if (pending.current) decline(pending.current.token);
    pending.current = undefined; setApproval(undefined);
  };
  useEffect(() => {
    const modal = dialog.current!;
    mounted.current = true; modal.showModal();
    return () => {
      mounted.current = false; modal.close();
      if (pending.current) decline(pending.current.token);
    };
  }, []);
  const keywords = query.trim() || question.trim();
  const changed = draft !== original.current;
  const message = ragMessage(question, chosen);
  const capacity = chatInputCapacity(message, contextTokens);
  const locked = busy || Boolean(approval);
  const retrieve = async (review?: Approval) => {
    if (busy || !keywords || keywords.length > 4000) return;
    setBusy(true); setStatus(""); setHits(chosen);
    try {
      let found: RagHit[], skipped = 0;
      if (mode === "Folder") {
        const result = await api.rag!.searchFolder(keywords);
        found = result.hits; skipped = result.skipped;
      } else {
        const request = review?.request ?? ragRequest(brainId, keywords, mode === "Online page" ? url.trim() : undefined);
        pending.current = undefined; setApproval(undefined);
        const result = await api.tool.execute(review ? { ...request, approvalToken: review.token } : request);
        if (result.state === "approval-required" && result.approvalToken) {
          if (!mounted.current) { decline(result.approvalToken); return; }
          pending.current = { request, token: result.approvalToken, summary: result.actionReview?.summary };
          setApproval(pending.current); return;
        }
        if (result.state !== "complete") throw new Error(result.error || "Web access failed. Check this brain’s permissions.");
        found = rankWebRag(keywords, result.output);
      }
      if (!mounted.current) return;
      const fresh = found.filter(hit => !chosen.some(row => row.source === hit.source && row.text === hit.text));
      setHits([...chosen, ...fresh]);
      if (!chosen.length) {
        const best: RagHit[] = [];
        for (const hit of fresh) {
          if (best.length === 2) break;
          if (chatInputCapacity(ragMessage(question, [...best, hit]), contextTokens).fits) best.push(hit);
        }
        setChosen(best);
      }
      setStatus((found.length ? "Review the excerpts below." : "No matching passages. Try more specific keywords.")
        + (skipped ? " Some files were skipped or the scan limit was reached." : ""));
    } catch (error) {
      if (mounted.current) setStatus(error instanceof Error ? error.message : "Could not retrieve references.");
    } finally { if (mounted.current) setBusy(false); }
  };
  const apply = (send: boolean) => { onUse(message, send); close(); };
  const blocked = disabled || locked || changed || !capacity.fits || !chosen.length || !question.trim();
  return <dialog className="onboarding-backdrop" ref={dialog} aria-labelledby={title}
    onCancel={event => { event.preventDefault(); event.stopPropagation(); close(); }}>
    <section className="onboarding-tour rag-dialog">
      <header className="onboarding-header"><h2 id={title}>Ask with sources</h2>
        <button type="button" className="button button--ghost" onClick={close} aria-label="Close RAG"><Icon name="close" size={16} /></button>
      </header>
      <div className="onboarding-body">
        <label>Question<textarea rows={2} autoFocus disabled={locked} value={question} onChange={e => setQuestion(e.target.value)} /></label>
        <div className="rag-actions">{(["Folder", "Online page", "Web search"] as const).map(option =>
          <button key={option} type="button" className="button" disabled={locked} aria-pressed={option === mode}
            onClick={() => { setMode(option); setStatus(""); setHits(chosen); }}>{option}</button>)}</div>
        {mode === "Folder" ? <div className="rag-actions">
          <button type="button" className="button" disabled={locked} onClick={() => void api.rag!.openFolder()
            .catch(() => setStatus("Could not open the RAG folder."))}>Open RAG folder</button>
          <small>Add text, notes, code, CSV or JSON. Up to 1 MiB per file, 8 MiB per search.</small>
        </div> : mode === "Online page" ? <label>Public page URL<input type="url" placeholder="https://…" disabled={locked}
          value={url} onChange={e => setUrl(e.target.value)} /></label> : null}
        <label>{mode === "Web search" ? "Query sent to the search provider" : "Keywords"}
          <input disabled={locked} value={query} onChange={e => setQuery(e.target.value)}
            placeholder={question.trim() || "Use the question above"} /></label>
        {mode === "Web search" && !query.trim() ? <small>Web search will send your question. Enter keywords instead to keep it private.</small> : null}
        {approval ? <div className="rag-approval">
          <p>{approval.summary}</p><p>{approval.request.toolId}: {String(approval.request.arguments.url ?? approval.request.arguments.query)}</p>
          <div className="rag-actions"><button type="button" className="button button--primary" onClick={() => void retrieve(approval)}>Approve &amp; run</button>
            <button type="button" className="button" onClick={resetApproval}>Decline</button></div>
        </div> : <button type="button" className="button" disabled={busy || !keywords || keywords.length > 4000 || mode === "Online page" && !url.trim()}
          onClick={() => void retrieve()}>{busy ? "Finding passages…" : mode === "Folder" ? "Search folder" : mode === "Online page" ? "Read page" : "Search web"}</button>}
        <p role="status">{keywords.length > 4000 ? "Enter shorter keywords (up to 4,000 characters)." : status}</p>
        {hits.map((hit, i) => <div key={i} className="rag-hit">
          <label>
            <input type="checkbox" disabled={locked} checked={chosen.includes(hit)}
              onChange={e => setChosen(e.target.checked ? [...chosen, hit] : chosen.filter(value => value !== hit))} />
            <span><strong>{hit.source}</strong>{hit.text}</span>
          </label>
          {mode === "Web search" && hit.source.startsWith("https://") ?
            <button type="button" className="button button--ghost" disabled={locked}
              onClick={() => { setMode("Online page"); setUrl(hit.source); setStatus(""); setHits(chosen); }}>Use page URL</button> : null}
        </div>)}
      </div>
      <footer>
        <small>{changed ? "Your chat draft changed. Reopen RAG to use it." : capacity.reason ??
          "Selected excerpts and source names are sent with your question and become part of chat history."}</small>
        <div className="rag-actions"><span>{chosen.length} selected · {capacity.requiredTokens.toLocaleString()} tokens</span>
          <button className="button" type="button" disabled={blocked} onClick={() => apply(false)}>Add to draft</button>
          <button className="button button--primary" type="button" disabled={blocked} onClick={() => apply(true)}>Ask with sources</button>
        </div>
      </footer>
    </section>
  </dialog>;
}
