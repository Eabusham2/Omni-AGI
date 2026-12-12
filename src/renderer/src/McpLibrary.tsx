import { useEffect, useId, useRef, useState } from "react";
import { MCP_LIBRARY_CATEGORIES, type M8venReport, type McpLibraryApi, type McpLibraryCategory, type McpLibraryEntry, type McpLibraryPage,
  type McpLibraryQuery, type McpLibraryStageResult, type McpLibrarySuggestions } from "../../shared/mcpLibrary";
import { MCP_LIBRARY_CHANGED_EVENT } from "./connectedAppPresentation";
import "./connectedApps.css";
import "./mcpLibrary.css";

const SOURCE_NAMES: Record<McpLibraryEntry["source"], string> = {
  official: "Official MCP Registry", docker: "Docker MCP Catalog", microsoft: "Microsoft MCP Center", reviewed: "Reviewed in Omni",
  "reviewed+official": "Reviewed in Omni · Official MCP Registry", configured: "Saved app-wide"
};
const SOURCE_STATUS = { syncing: "Indexing", ready: "Up to date", stale: "Cached", unavailable: "Unavailable" };
const TRANSPORT_NAMES = { http: "Remote HTTP", stdio: "Local package / stdio", other: "Manual setup" };
const CATALOG_POLL_MS = 2500;
const SEARCH_DELAY_MS = 180;

type BrowseView = NonNullable<McpLibraryQuery["view"]>;
type Request = { query: string; offsets: number[]; view: BrowseView; category?: McpLibraryCategory; debounce?: boolean };
type Result = { request: Request; page?: McpLibraryPage; failed?: boolean };
type StageState = McpLibraryStageResult["state"] | "failed";

function sourceNames(entry: McpLibraryEntry): string {
  return entry.sources?.length ? entry.sources.map(source => SOURCE_NAMES[source]).join(" · ") : SOURCE_NAMES[entry.source];
}

function catalogStatus(page: McpLibraryPage) {
  switch (page.status) {
    case "syncing": return "Indexing public catalogs. More listings will appear as they become available.";
    case "stale": return "Some sources are offline or using cached catalog entries. Refresh to try again.";
    case "unavailable": return "Public catalogs are unavailable. Reviewed and saved entries may still be shown.";
    case "ready": return "Catalog up to date.";
  }
}

function documentationLink(value?: string): string | undefined {
  if (!value) return;
  try {
    const url = new URL(value);
    if (url.protocol === "https:" && !url.username && !url.password) return url.href;
  } catch { /* Unrecognized catalog links are not actionable. */ }
}

/** Public metadata only. The only write stages an explicitly reviewed definition in Main. */
export function McpLibrary({ api, active }: { api?: Partial<McpLibraryApi>; active: boolean }) {
  const [search, setSearch] = useState("");
  const [request, setRequest] = useState<Request>({ query: "", offsets: [0], view: "recommended" });
  const [result, setResult] = useState<Result>();
  const [selected, setSelected] = useState<McpLibraryEntry>();
  const [helper, setHelper] = useState<McpLibrarySuggestions | "failed">();
  const [finding, setFinding] = useState(false);
  const [staging, setStaging] = useState("");
  const [outcomes, setOutcomes] = useState(() => new Map<string, StageState>());
  const [documentationError, setDocumentationError] = useState("");
  const [directory, setDirectory] = useState<"opening" | "failed">();
  const [check, setCheck] = useState<{ id: string; identifier: string; result: M8venReport | "pending" | "failed" }>();
  const refreshIntent = useRef<Request | undefined>(undefined), helperSequence = useRef(0);
  const helperPending = useRef(false), stagePending = useRef(false), mounted = useRef(false);
  const reviewHeading = useRef<HTMLHeadingElement>(null), reviewTrigger = useRef<HTMLButtonElement | null>(null);
  const id = useId(), reviewTitle = `${id}-review`, selectedId = selected?.id;
  const offset = request.offsets.at(-1) ?? 0;
  const ready = Boolean(api?.searchLibrary);
  const loading = ready && result?.request !== request;
  const failed = result?.request === request && result.failed;
  const page = result?.request === request ? result.page : undefined;
  const suggestions = typeof helper === "object" ? helper.suggestions : [];
  const recommended = request.view === "recommended";
  const featured = recommended && !request.query && !request.category && offset === 0 ? page?.featured ?? [] : [];
  const featuredIds = new Set(featured.map(row => row.id));
  const listed = page?.entries.filter(row => !featuredIds.has(row.id)) ?? [];
  const categories = result?.page?.categories ?? [];
  const entry = page?.entries.find(row => row.id === selectedId) ?? featured.find(row => row.id === selectedId)
    ?? suggestions.find(item => item.entry.id === selectedId)?.entry ?? selected;
  const stage = entry && staging !== entry.id ? outcomes.get(entry.id) : undefined;
  const docs = documentationLink(entry?.documentationUrl);
  const report = check && check.id === entry?.id && check.identifier === entry.m8venIdentifier ? check.result : undefined;
  const openDirectory = async () => {
    if (!api?.browseM8ven || directory === "opening") return;
    setDirectory("opening");
    try { await api.browseM8ven({ query: request.query }); setDirectory(undefined); }
    catch { setDirectory("failed"); }
  };
  const checkListing = async () => {
    if (!api?.checkM8ven || !entry?.m8venIdentifier || check?.result === "pending") return;
    const target = { id: entry.id, identifier: entry.m8venIdentifier };
    setCheck({ ...target, result: "pending" });
    try { setCheck({ ...target, result: await api.checkM8ven(target) }); }
    catch { setCheck({ ...target, result: "failed" }); }
  };
  const openLink = (event: React.MouseEvent<HTMLAnchorElement>, link: string) => {
    const open = window.omni?.window?.openExternal;
    if (!open || !entry) return;
    event.preventDefault(); setDocumentationError("");
    void open(link).catch(() => { if (mounted.current) setDocumentationError(entry.id); });
  };

  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  useEffect(() => {
    if (!active || !api?.searchLibrary) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const read = async () => {
      const refresh = refreshIntent.current === request;
      if (refresh) refreshIntent.current = undefined;
      try {
        const value = await api.searchLibrary!({ query: request.query, offset, view: request.view,
          ...(request.category ? { category: request.category } : {}), ...(refresh ? { refresh: true } : {}) });
        if (!live) return;
        setResult({ request, page: value });
        if (value.status === "syncing" || Object.values(value.sourceStatuses ?? {}).includes("syncing")) {
          timer = setTimeout(() => void read(), CATALOG_POLL_MS);
        }
      } catch {
        if (live) setResult(previous => ({ request, failed: true, page: previous?.request === request ? previous.page : undefined }));
      }
    };
    if (request.debounce) timer = setTimeout(() => void read(), SEARCH_DELAY_MS);
    else void read();
    return () => { live = false; if (timer) clearTimeout(timer); };
  }, [active, api, offset, request]);

  useEffect(() => { if (selectedId) reviewHeading.current?.focus(); }, [selectedId]);

  const clearReview = () => { setSelected(undefined); setDocumentationError(""); };
  const browse = (options: Pick<Request, "offsets"> & Partial<Pick<Request, "view" | "category">>) => {
    clearReview();
    setRequest({ ...request, ...options, debounce: false });
  };
  const changeSearch = (value: string) => {
    setSearch(value);
    const query = value.trim();
    if (query === request.query) return;
    helperSequence.current++;
    setHelper(undefined);
    setDirectory(current => current === "opening" ? current : undefined);
    clearReview();
    setRequest({ ...request, query, offsets: [0], debounce: true });
  };
  const refresh = () => {
    const next = { ...request, offsets: [0], debounce: false };
    refreshIntent.current = next;
    setRequest(next);
  };
  const suggest = async () => {
    if (!api?.suggestLibrary || !request.query || helperPending.current) return;
    const operation = ++helperSequence.current;
    helperPending.current = true;
    setFinding(true);
    setHelper(undefined);
    try {
      const value = await api.suggestLibrary({ query: request.query });
      if (mounted.current && operation === helperSequence.current) setHelper(value);
    } catch {
      if (mounted.current && operation === helperSequence.current) setHelper("failed");
    } finally {
      helperPending.current = false;
      if (mounted.current) setFinding(false);
    }
  };
  const configured = (row: McpLibraryEntry) => row.configured || row.source === "configured" || outcomes.get(row.id) === "staged" || outcomes.get(row.id) === "already-added";
  const canAdd = (row: McpLibraryEntry) => !configured(row) && row.canStage && row.transport === "http" && Boolean(row.url);
  const add = async (row: McpLibraryEntry) => {
    if (!api?.stageLibrary || !canAdd(row) || stagePending.current) return;
    stagePending.current = true;
    setStaging(row.id);
    let state: StageState;
    try { state = (await api.stageLibrary({ id: row.id })).state; }
    catch { state = "failed"; }
    finally { stagePending.current = false; }
    if (state === "staged" || state === "already-added") window.dispatchEvent(new Event(MCP_LIBRARY_CHANGED_EVENT));
    if (mounted.current) {
      setOutcomes(previous => new Map(previous).set(row.id, state));
      setStaging("");
    }
  };
  const rowButton = (row: McpLibraryEntry, reason?: string) => <button type="button" key={row.id}
    aria-pressed={row.id === selectedId} onClick={event => { reviewTrigger.current = event.currentTarget; setSelected(row); setDocumentationError(""); }}>
    <strong>{row.label}</strong><small>{sourceNames(row)} · {configured(row) ? "Already added" : TRANSPORT_NAMES[row.transport]}</small>
    <small>{reason ?? row.description}</small>
  </button>;

  return <div className="mcp-library">
    <div className="mcp-library__controls">
      <label htmlFor={`${id}-search`}>Search MCP Library<input id={`${id}-search`} type="search" value={search} maxLength={240}
        placeholder="Search servers, services or packages" disabled={!ready} autoComplete="off" aria-describedby={`${id}-search-scope`}
        onChange={event => changeSearch(event.currentTarget.value)} /></label>
      <button type="button" className="button button--secondary" disabled={!ready || loading} onClick={refresh}>Refresh catalog</button>
      {api?.browseM8ven ? <button type="button" className="button button--secondary" aria-describedby={`${id}-directory`}
        disabled={directory === "opening" || request.query.length > 100} onClick={() => void openDirectory()}>
        {directory === "opening" ? "Opening M8ven…" : request.query ? "Search M8ven" : "Browse M8ven"}
      </button> : null}
    </div>
    <div className="mcp-library__views">
      <div className="mcp-library__switch" role="group" aria-label="Catalog view">
        <button type="button" className="button button--ghost" disabled={!ready} aria-pressed={recommended}
          onClick={() => { if (!recommended) browse({ offsets: [0], view: "recommended", category: undefined }); }}>Recommended</button>
        <button type="button" className="button button--ghost" disabled={!ready} aria-pressed={request.view === "all"}
          onClick={() => { if (request.view !== "all") browse({ offsets: [0], view: "all", category: undefined }); }}>Show all</button>
        <button type="button" className="button button--ghost" disabled={!ready} aria-pressed={request.view === "microsoft"}
          onClick={() => { if (request.view !== "microsoft") browse({ offsets: [0], view: "microsoft", category: undefined }); }}>Microsoft MCP Center</button>
      </div>
      <p id={`${id}-search-scope`} className="mcp-library__muted">Search scope: {recommended ? "Recommended listings" : request.view === "microsoft" ? "Microsoft MCP Center" : "Full indexed catalog"}
        {request.category ? ` · ${MCP_LIBRARY_CATEGORIES[request.category]}` : ""}</p>
    </div>
    <p className="mcp-library__muted" id={`${id}-directory`}>Search the Official MCP Registry, Docker MCP Catalog, Microsoft MCP Center and saved connections.
      {api?.browseM8ven ? " M8ven opens its live catalog separately and receives your search only when you click." : ""}
      {api?.browseM8ven && request.query.length > 100 ? " Shorten your M8ven search to 100 characters." : ""}</p>
    {directory === "failed" ? <p role="status">M8ven couldn’t open. The other catalogs are still available.</p> : null}
    {categories.length || request.category ? <div className="mcp-library__categories" role="group" aria-label="Catalog categories">
      <button type="button" className="button button--ghost" aria-pressed={!request.category}
        onClick={() => { if (request.category) browse({ offsets: [0], category: undefined }); }}>All categories</button>
      {(Object.keys(MCP_LIBRARY_CATEGORIES) as McpLibraryCategory[]).map(category => {
        const count = categories.find(value => value.id === category)?.count;
        if (!count && request.category !== category) return null;
        return <button type="button" key={category} className="button button--ghost" aria-pressed={request.category === category}
          onClick={() => { if (request.category !== category) browse({ offsets: [0], category }); }}>
          {MCP_LIBRARY_CATEGORIES[category]} {count ? <small>{count.toLocaleString()}</small> : null}
        </button>;
      })}
    </div> : null}
    {api?.suggestLibrary ? <div className="mcp-library__helper">
      <button type="button" className="button button--secondary" disabled={!ready || !request.query || finding} aria-describedby={`${id}-privacy`}
        onClick={() => void suggest()}>Find with helper model</button>
      <p id={`${id}-privacy`} className="mcp-library__muted">Only your query and shortlisted public catalog labels and descriptions go to your chosen global helper model. It may use its saved credentials. No profile data is shared and no connector sign-in happens.</p>
      {finding ? <p role="status">Helper model search is running…</p> : null}
      {helper === "failed" ? <p role="status">No helper suggestions are available. Check your global helper model in Model connections, or keep searching the catalog.</p> : null}
      {typeof helper === "object" && !suggestions.length ? <p role="status">The helper found no matches in the public catalog shortlist.</p> : null}
    </div> : null}
    <p role="status" className="mcp-library__muted">{!ready ? "The MCP Library is unavailable in this connection."
      : loading ? "Reading catalog…" : failed ? "Could not read the catalog. Refresh catalog to try again."
        : page ? catalogStatus(page) : ""}</p>
    {page?.sourceStatuses ? <p className="mcp-library__muted">Official MCP Registry: {SOURCE_STATUS[page.sourceStatuses.official]} · Docker MCP Catalog: {SOURCE_STATUS[page.sourceStatuses.docker]}
      {page.sourceStatuses.microsoft ? ` · Microsoft MCP Center: ${SOURCE_STATUS[page.sourceStatuses.microsoft]}` : ""}</p> : null}
    <div className={`mcp-library__layout${entry ? " mcp-library__layout--review" : ""}`}>
      <div className="mcp-library__lists">
        {featured.length ? <section className="mcp-library__featured" aria-labelledby={`${id}-featured`}><h3 id={`${id}-featured`}>Featured picks</h3>
          <p className="mcp-library__muted">Curated starting points from the library.</p>
          <div className="integration-adder__catalog mcp-library__rows">{featured.map(row => rowButton(row))}</div></section> : null}
        {suggestions.length ? <section aria-label="Helper suggestions"><h3>Helper suggestions</h3>
          <div className="integration-adder__catalog mcp-library__rows">{suggestions.map(item => rowButton(item.entry, item.reason))}</div></section> : null}
        {page ? <section aria-label="Catalog results">
          {page.entries.length ? <>
            <p className="mcp-library__muted">{(offset + 1).toLocaleString()}–{(offset + page.entries.length).toLocaleString()} of {page.total.toLocaleString()} {request.query ? "matches" : "listings"}</p>
            {listed.length ? <div className="integration-adder__catalog mcp-library__rows">{listed.map(row => rowButton(row))}</div> : null}
          </> : <><p>{page.status === "syncing" ? "No matches in the listings indexed so far." : "No catalog matches."}</p>
            {request.query && recommended ? <p className="mcp-library__muted">Choose Show all to search the full catalog.</p> : null}</>}
          {request.offsets.length > 1 || page.nextOffset !== undefined ? <div className="mcp-library__pagination" role="group" aria-label="Catalog pages">
            <button type="button" className="button button--ghost" disabled={request.offsets.length < 2} onClick={() => browse({ offsets: request.offsets.slice(0, -1) })}>Previous</button>
            <button type="button" className="button button--ghost" disabled={page.nextOffset === undefined}
              onClick={() => { if (page.nextOffset !== undefined) browse({ offsets: [...request.offsets, page.nextOffset] }); }}>Next</button>
          </div> : null}
        </section> : null}
      </div>
      {entry ? <section className="mcp-library__review" aria-labelledby={reviewTitle}>
        <header><h3 id={reviewTitle} ref={reviewHeading} tabIndex={-1}>{entry.label}</h3>
          <button type="button" className="button button--ghost" onClick={() => { clearReview(); (reviewTrigger.current?.isConnected ? reviewTrigger.current : document.getElementById(`${id}-search`))?.focus(); }}>Close review</button></header>
        <p>{entry.description}</p>
        <dl>
          <dt>Catalog source</dt><dd>{sourceNames(entry)}</dd>
          {entry.registryNames.length ? <><dt>Registry name</dt><dd>{entry.registryNames.join(" · ")}</dd></> : null}
          {entry.version ? <><dt>Version</dt><dd>{entry.version}</dd></> : null}
          {entry.category ? <><dt>Category</dt><dd>{MCP_LIBRARY_CATEGORIES[entry.category]}</dd></> : null}
          <dt>Connection</dt><dd>{TRANSPORT_NAMES[entry.transport]}</dd>
          {entry.url ? <><dt>Endpoint</dt><dd><code>{entry.url}</code></dd></> : null}
          {entry.packages.length ? <><dt>Listed packages</dt><dd>{entry.packages.map(value => <code key={value}>{value}</code>)}</dd></> : null}
        </dl>
        {entry.review ? <p>{entry.review}</p> : null}
        {docs ? <a href={docs} target="_blank" rel="noopener noreferrer" onClick={event => openLink(event, docs)}>Setup documentation</a> : null}
        {api?.checkM8ven && entry.m8venIdentifier ? <>
          <button type="button" className="button button--secondary" disabled={check?.result === "pending"}
            aria-describedby={`${id}-check`} onClick={() => void checkListing()}>{report === "pending" ? "Checking…" : "Check on M8ven"}</button>
          <small id={`${id}-check`} className="mcp-library__muted">Sends only <code>{entry.m8venIdentifier}</code> to M8ven. A project grade doesn’t verify this endpoint.</small>
          {report === "failed" ? <p role="status">Couldn’t retrieve a matching M8ven report.</p> : null}
          {typeof report === "object" ? <p role="status">M8ven: {[report.grade, report.verdict].filter(Boolean).join(" · ") || "No grade available."}
            {report.reportUrl ? <> · <a href={report.reportUrl} target="_blank" rel="noopener noreferrer"
              onClick={event => openLink(event, report.reportUrl!)}>View report</a></> : null}</p> : null}
        </> : null}
        {documentationError === entry.id ? <p role="status">The link could not open.</p> : null}
        {stage === "staged" ? <p role="status">Added app-wide. The new connection is disconnected and disabled. No tool permissions were granted.</p>
          : configured(entry) ? <p role="status">Already added app-wide. Connection and access are unchanged; manage them in Connected apps.</p>
            : canAdd(entry) ? <>
              <p>This saves the definition for the whole app. It won’t connect, sign in, enable the server, or grant tool permissions.</p>
              <button type="button" className="button button--primary" disabled={!api?.stageLibrary || Boolean(staging) || loading}
                onClick={() => void add(entry)}>{staging === entry.id ? "Adding…" : "Add app-wide"}</button>
              {stage === "cancelled" ? <p role="status">Not added.</p> : null}
              {stage === "failed" ? <p role="status">The connection could not be added. Refresh the catalog and review the listing again.</p> : null}
            </> : <p>{entry.packages.length ? "Package listing only. Omni won’t install or run it from the library." : "This listing requires manual setup. It can’t be added from the library."}</p>}
      </section> : null}
    </div>
  </div>;
}
