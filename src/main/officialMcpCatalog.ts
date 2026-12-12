import { createHash } from "node:crypto";
import { m8venIdentifier } from "./m8venToolCheck";
import { MCP_PRESETS, canStageMcpPreset, type McpPreset } from "../shared/mcpPresets";
import { MCP_LIBRARY_CATEGORIES, type McpLibraryCategory, type McpLibraryEntry, type McpLibraryPage, type McpLibraryQuery } from "../shared/mcpLibrary";

const OFFICIAL_URL = "https://registry.modelcontextprotocol.io/v0.1/servers";
const MICROSOFT_URL = "https://registry.mcp.azure.com/v0.1/servers";
const DOCKER_URL = "https://desktop.docker.com/mcp/catalog/v3/catalog.json";
const OFFICIAL_META = "io.modelcontextprotocol.registry/official";
const API_LIMIT = 100;
// The official feed had more than 73,000 latest records when this was built.
const OFFICIAL_MAX_PAGES = 1_800;
const OFFICIAL_MAX_BYTES = 256 * 1024 * 1024;
const PAGE_MAX_BYTES = 2 * 1024 * 1024;
const DOCKER_MAX_BYTES = 8 * 1024 * 1024;
const FRESH_MS = 6 * 60 * 60_000;
const STALE_MS = 24 * 60 * 60_000;
const RETRY_MS = 60_000;
const MAX_STALLED_ATTEMPTS = 3;
const UI_PAGE_SIZE = 50;
const INDEX_UPDATE_MS = 500;
const MAX_ENTRY_ALIASES = 64;
const MAX_VARIANTS = 24;
const forbiddenUrlText = /[\u0000-\u0020\u007f-\u009f\u202a-\u202e\u2066-\u2069{}\s\\<>]/u;
const CATEGORY_IDS = Object.keys(MCP_LIBRARY_CATEGORIES) as McpLibraryCategory[];
const FEATURED_IDS = ["github", "notion", "linear", "context7"] as const;
const reviewedCategories: Record<McpPreset["category"], McpLibraryCategory> = {
  coding: "developer", browser: "web", mail: "productivity", adobe: "media", productivity: "productivity", documentation: "developer"
};
const dockerCategories: Record<string, McpLibraryCategory> = {
  code: "developer", "developer-tools": "developer", development: "developer", devops: "developer", devtools: "developer",
  documentation: "developer", monitoring: "developer", security: "developer",
  communication: "productivity", crm: "productivity", messaging: "productivity", productivity: "productivity",
  analytics: "data", "data-analytics": "data", "data-visualization": "data", database: "data",
  geospatial: "data", finance: "data", fintech: "data",
  search: "web", web: "web", "web-scraping": "web", media: "media", video: "media", automation: "automation"
};
const categorySignals: ReadonlyArray<[McpLibraryCategory, RegExp]> = [
  ["web", /\b(?:web search|search engine|web scrap(?:e|er|ing)|browser(?: automation)?|web crawl(?:er|ing)?|playwright|puppeteer)\b/i],
  ["data", /\b(?:sql|postgres(?:ql)?|duckdb|snowflake|bigquery|database|data warehouse|data analytics|data visualization)\b/i],
  ["media", /\b(?:photo(?:graphy| editing)?|video editing|audio editing|music|image generation|graphic design|figma|canva)\b/i],
  ["productivity", /\b(?:email|calendar|spreadsheet|task management|project management|slack|notion|office 365|google workspace)\b/i],
  ["automation", /\b(?:workflow automation|automate workflows|zapier|n8n|make\.com|ifttt)\b/i],
  ["developer", /\b(?:github|gitlab|source control|git repository|kubernetes|devops|software development|developer tools|source code|api docs)\b/i]
];

const FEEDS = ["official", "docker", "microsoft"] as const;
type Feed = typeof FEEDS[number];
type Status = McpLibraryPage["status"];
type Source = Feed | "reviewed" | "configured";
type Transport = McpLibraryEntry["transport"];
type Remote = { key: string; url: string; transport: "http" | "other" };
type Listing = {
  name: string;
  title?: string;
  description: string;
  version?: string;
  docs?: string;
  repository?: string;
  category: McpLibraryCategory;
  packages: string[];
  remotes: Remote[];
  transport: Transport;
  active: boolean;
  latest: 0 | 1 | 2;
  dated: number;
};
type FeedData = { listings: Map<string, Listing>; revision: number };
type OfficialProgress = FeedData & { cursor?: string; seen: Set<string>; bytes: number; stalls: number; startedAt: number };
type FeedState = { active?: FeedData; cached?: { data: FeedData; at: number }; retryAfter: number; failed: boolean };
type Choice = { listing: Listing; feed: Feed; rank: number };
type Group = {
  key: string;
  preset?: McpPreset;
  endpoint?: Remote;
  stageEndpoint?: Remote;
  primary?: Choice;
  category?: { id: McpLibraryCategory; rank: number };
  feeds: Set<Feed>;
  names: Set<string>;
  labels: Set<string>;
  packages: Set<string>;
};
type IndexedRow = { entry: McpLibraryEntry; search: string };
type Section = { rows: IndexedRow[]; entries: readonly McpLibraryEntry[]; byCategory: Map<McpLibraryCategory, McpLibraryEntry[]> };
type Catalog = { all: Section; recommended: Section; microsoft: Section; byId: Map<string, IndexedRow>; byEndpoint: Map<string, IndexedRow> };

const reviewedIdentity: Record<string, Partial<Record<Feed, string>>> = {
  github: { official: "io.github.github/github-mcp-server", docker: "github-official" },
  "microsoft-learn": { official: "com.microsoft/microsoft-learn-mcp", docker: "microsoft-learn", microsoft: "msdocs-mcp-server" },
  notion: { official: "com.notion/mcp", docker: "notion-remote" },
  linear: { official: "app.linear/linear", docker: "linear" },
  "atlassian-rovo": { official: "com.atlassian/atlassian-mcp-server", docker: "atlassian-remote" },
  sentry: { official: "io.github.getsentry/sentry-mcp", docker: "sentry-remote" },
  "hugging-face": { official: "co.huggingface/hf-mcp-server" },
  context7: { official: "io.github.upstash/context7", docker: "context7" },
  "cloudflare-docs": { official: "com.cloudflare.mcp/mcp" }
};
const displayOrder = new Intl.Collator("en", { numeric: true, sensitivity: "base" });

function record(value: unknown): Record<string, unknown> | undefined {
  return value !== null && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
}

function text(value: unknown, max: number): string | undefined {
  if (typeof value !== "string") return undefined;
  return value.replace(/[\u0000-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069]/g, " ")
    .replace(/\s+/gu, " ").trim().slice(0, max) || undefined;
}

function categoryFor(name: string, title: string | undefined, description: string, hint?: unknown): McpLibraryCategory {
  const declared = typeof hint === "string" ? hint.toLowerCase() : "";
  if (Object.hasOwn(dockerCategories, declared)) return dockerCategories[declared]!;
  // The reverse-DNS publisher prefix (such as io.github) is not a topic.
  const identity = `${name.slice(name.indexOf("/") + 1)} ${title ?? ""}`;
  return categorySignals.find(([, pattern]) => pattern.test(identity))?.[0] ??
    categorySignals.find(([, pattern]) => pattern.test(description))?.[0] ?? "other";
}

// This is a syntax check, not DNS resolution or a claim of verified operation.
// Reject IP literals and private-looking hostnames without contacting publishers.
function publicHttps(value: unknown, docs = false): URL | undefined {
  if (typeof value !== "string" || value.length > 2048 ||
    !/^https:\/\/[^/@?#]+(?:[/#?]|$)/i.test(value) || forbiddenUrlText.test(value) ||
    value.includes("?") || (!docs && value.includes("#"))) return undefined;
  try {
    const decoded = decodeURIComponent(value);
    if (forbiddenUrlText.test(decoded) || /%(?:25)*(?:7[bd]|[01][0-9a-f]|7f)/i.test(decoded)) return undefined;
    const url = new URL(value);
    const host = url.hostname.replace(/\.$/, "");
    if (url.protocol !== "https:" || url.username || url.password || url.search ||
      !/^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?$/i.test(host) ||
      /\.(?:localhost|local|localdomain|lan|internal|intranet|corp|home|onion|test|invalid|example|arpa)$/i.test(host)) return undefined;
    url.hostname = host;
    return url;
  } catch { return undefined; }
}

function remote(value: unknown, type: unknown): Remote | undefined {
  if (type !== "streamable-http" && type !== "sse") return undefined;
  const url = publicHttps(value);
  if (!url) return undefined;
  const key = url.origin + (url.pathname.replace(/\/+$/, "") || "/");
  return { url: url.href, key, transport: type === "streamable-http" ? "http" : "other" };
}

function repositoryIdentity(value: unknown, subfolder?: unknown): string | undefined {
  const url = publicHttps(value, true);
  if (!url) return undefined;
  const parts = url.pathname.replace(/\/$/, "").split("/").slice(1);
  const [owner, project, refType, ref, ...rest] = parts;
  if (url.hostname !== "github.com" || !owner || !project || !/^[\w.-]+$/.test(owner) || !/^[\w.-]+$/.test(project)) return undefined;
  if (refType && (refType !== "tree" || !ref || !/^[a-f\d]{7,64}$/i.test(ref))) return undefined;
  const folder = typeof subfolder === "string" ? subfolder : rest.join("/");
  if (folder && !folder.split("/").every(part => /^[\w.-]+$/.test(part) && part !== "." && part !== "..")) return undefined;
  return `github.com/${owner.toLowerCase()}/${project.replace(/\.git$/i, "").toLowerCase()}${folder ? "/" + folder : ""}`;
}

function packageLabel(type: unknown, value: unknown): string | undefined {
  if (typeof type !== "string" || !/^[a-z][a-z0-9-]{0,23}$/.test(type) ||
      typeof value !== "string" || !value || value.length > 320) return undefined;
  if (value.includes("://")) {
    const url = publicHttps(value);
    return url && `${type}: ${url.href}`;
  }
  return /^[a-z0-9@._+:~/-]+$/i.test(value) ? `${type}: ${value}` : undefined;
}

function officialListing(value: unknown, microsoft = false): Listing | undefined {
  const row = record(value);
  const server = record(row?.server);
  const name = server?.name;
  if (!server || typeof name !== "string" || name.length > 256 ||
    !(/^[a-z0-9._-]+\/[a-z0-9._/-]+$/i.test(name) || (microsoft && /^[a-z0-9][a-z0-9._-]*$/i.test(name)))) return undefined;
  const meta = record(record(row?._meta)?.[OFFICIAL_META]);
  const remotes = (Array.isArray(server.remotes) ? server.remotes : []).slice(0, MAX_VARIANTS);
  const packages = (Array.isArray(server.packages) ? server.packages : []).slice(0, MAX_VARIANTS);
  const repo = record(server.repository);
  const title = text(server.title, 150);
  const description = text(server.description, 460) ?? "";
  return {
    name, title, description, category: categoryFor(name, title, description),
    version: text(server.version, 100),
    docs: (publicHttps(server.websiteUrl, true) ?? publicHttps(repo?.url, true) ??
      (microsoft ? publicHttps(record(record(row?._meta)?.["x-ms-support-info"])?.url, true) : undefined))?.href,
    repository: repositoryIdentity(repo?.url, repo?.subfolder),
    remotes: remotes.flatMap(value => {
      const row = record(value);
      const endpoint = remote(row?.url, row?.type);
      // MCP Center labels both kinds of HTTP service as SSE. Our HTTP client
      // negotiates Streamable HTTP first, then legacy SSE during initialization.
      if (microsoft && endpoint && row?.type === "sse") endpoint.transport = "http";
      return endpoint ? [endpoint] : [];
    }),
    packages: packages.flatMap(value => {
      const row = record(value);
      const pkg = packageLabel(row?.registryType, row?.identifier);
      return pkg ? [pkg] : [];
    }),
    transport: remotes.some(value => record(value)?.type === "streamable-http") ? "http" :
      packages.some(value => record(record(value)?.transport)?.type === "stdio") ? "stdio" : "other",
    active: (meta?.status === undefined || meta.status === "active") && meta?.isLatest !== false,
    latest: meta?.isLatest === true ? 2 : meta?.isLatest === false ? 0 : 1,
    dated: Date.parse(String(meta?.publishedAt ?? "")) || 0
  };
}

function dockerListing(key: string, value: unknown): Listing | undefined {
  const row = record(value);
  if (!row || key.length > 160 || !/^[a-z0-9][a-z0-9_.-]*$/i.test(key)) return undefined;
  const target = record(row.remote);
  const endpoint = remote(target?.url, target?.transport_type);
  const pkg = packageLabel("oci", row.image);
  const title = text(row.title, 150);
  const description = text(row.description, 460) ?? "";
  return {
    name: key, title, description, category: categoryFor(key, title, description, record(row.metadata)?.category),
    docs: publicHttps(row.source, true)?.href, repository: repositoryIdentity(row.source),
    remotes: endpoint ? [endpoint] : [], packages: pkg ? [pkg] : [],
    transport: target?.transport_type === "streamable-http" ? "http" : row.type === "server" ? "stdio" : "other",
    active: true, latest: 1, dated: 0
  };
}

function preferLatest(previous: Listing, incoming: Listing): Listing {
  const order = incoming.latest - previous.latest || incoming.dated - previous.dated ||
    displayOrder.compare(incoming.version ?? "", previous.version ?? "");
  if (order) return order > 0 ? incoming : previous;
  // Multiple copies of the same version can carry duplicate or distinct remotes.
  const remotes = new Map(previous.remotes.map(row => [`${row.transport} ${row.key}`, row]));
  for (const row of incoming.remotes) remotes.set(`${row.transport} ${row.key}`, row);
  return { ...(incoming.active && !previous.active ? incoming : previous),
    remotes: [...remotes.values()].slice(0, MAX_VARIANTS),
    packages: [...new Set([...previous.packages, ...incoming.packages])].slice(0, MAX_VARIANTS) };
}

class InvalidCatalogResponse extends Error {}

async function boundedJson(fetcher: typeof fetch, url: string, limit: number, signal: AbortSignal,
  countBytes?: (bytes: number) => void): Promise<unknown> {
  signal.throwIfAborted();
  const response = await fetcher(url, {
    method: "GET", credentials: "omit", redirect: "error", signal,
    headers: { accept: "application/json", "user-agent": "Omni-MCP-Catalog" }
  });
  if (!response.ok || Number(response.headers.get("content-length")) > limit || !response.body) {
    await response.body?.cancel().catch(() => undefined);
    if ([408, 425, 429].includes(response.status) || response.status >= 500) throw new Error("MCP catalog is temporarily unavailable.");
    throw new InvalidCatalogResponse("MCP catalog response is unavailable or oversized.");
  }
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let bytes = 0;
  try {
    while (true) {
      signal.throwIfAborted();
      const chunk = await reader.read();
      if (chunk.done) break;
      bytes += chunk.value.byteLength;
      countBytes?.(chunk.value.byteLength);
      if (bytes > limit) {
        await reader.cancel().catch(() => undefined);
        throw new InvalidCatalogResponse("MCP catalog response exceeds the size bound.");
      }
      chunks.push(chunk.value);
    }
  } finally { reader.releaseLock(); }
  return JSON.parse(Buffer.concat(chunks, bytes).toString("utf8")) as unknown;
}

async function loadRegistry(fetcher: typeof fetch, data: OfficialProgress, microsoft = false): Promise<void> {
  // Bound each request; hundreds of healthy pages need not finish in a single network timeout.
  const maxBytes = microsoft ? 16 * 1024 * 1024 : OFFICIAL_MAX_BYTES;
  const maxPages = microsoft ? 50 : OFFICIAL_MAX_PAGES;
  while (data.revision < maxPages && data.bytes < maxBytes) {
    const url = new URL(microsoft ? MICROSOFT_URL : OFFICIAL_URL);
    if (!microsoft) url.searchParams.set("version", "latest");
    url.searchParams.set("limit", String(API_LIMIT));
    if (data.cursor !== undefined) url.searchParams.set("cursor", data.cursor);
    const envelope = record(await boundedJson(fetcher, url.href, Math.min(PAGE_MAX_BYTES, maxBytes - data.bytes),
      AbortSignal.timeout(10_000), bytes => { data.bytes += bytes; }));
    const servers = envelope?.servers;
    const next = record(envelope?.metadata)?.nextCursor;
    if (!Array.isArray(servers) || servers.length > API_LIMIT ||
      (envelope?.metadata != null && !record(envelope.metadata)) ||
      (next != null && (typeof next !== "string" || next.length > 4096 || data.seen.has(next)))) {
      throw new InvalidCatalogResponse("MCP registry returned malformed pagination.");
    }
    for (const server of servers) {
      const listing = officialListing(server, microsoft);
      if (!listing) continue;
      const previous = data.listings.get(listing.name);
      data.listings.set(listing.name, previous ? preferLatest(previous, listing) : listing);
    }
    data.revision++;
    data.stalls = 0;
    if (typeof next !== "string" || !next) return;
    data.seen.add(next);
    data.cursor = next;
  }
  throw new InvalidCatalogResponse("MCP registry census exceeded its page or byte bound.");
}

async function loadDocker(fetcher: typeof fetch, data: FeedData): Promise<void> {
  const result = await boundedJson(fetcher, DOCKER_URL, DOCKER_MAX_BYTES, AbortSignal.timeout(15_000));
  const registry = record(record(result)?.registry);
  if (!registry) throw new Error("Docker MCP catalog did not return a registry.");
  const rows = Object.entries(registry);
  if (rows.length > 3_000) throw new Error("Docker MCP catalog exceeded the row bound.");
  for (const [key, row] of rows) {
    const listing = dockerListing(key, row);
    if (listing) data.listings.set(key, listing);
  }
  data.revision++;
}

function addLimited(values: Set<string>, value: string, limit: number): void {
  if (values.size < limit) values.add(value);
}

function merge(group: Group, feed: Feed, listing: Listing, endpoint?: Remote): void {
  group.feeds.add(feed);
  addLimited(group.names, feed === "official" ? listing.name : `${feed}/${listing.name}`, MAX_ENTRY_ALIASES);
  if (listing.title) addLimited(group.labels, listing.title, MAX_ENTRY_ALIASES);
  for (const pkg of listing.packages) addLimited(group.packages, pkg, MAX_VARIANTS);
  if (endpoint?.transport === "http" && listing.active && !group.stageEndpoint) group.stageEndpoint = endpoint;
  group.endpoint ??= endpoint;
  const recognized = group.preset && reviewedIdentity[group.preset.id]?.[feed] === listing.name;
  const rank = (feed === "official" ? 8 : 0) + (recognized ? 4 : 0) +
    (listing.active ? 2 : 0) + (endpoint?.transport === "http" ? 1 : 0);
  if (!group.primary || rank > group.primary.rank) group.primary = { feed, listing, rank };
  if (listing.category !== "other" && (!group.category || rank > group.category.rank)) {
    group.category = { id: listing.category, rank };
  }
}

function lookupUnique(index: Map<string, Group | null>, keys: string[]): Group | undefined {
  let found: Group | undefined;
  for (const key of keys) {
    const group = index.get(key);
    if (group === null || (group && found && group !== found)) return undefined;
    if (group) found = group;
  }
  return found;
}

function identities(listing: Listing): string[] {
  return listing.repository ? [...listing.packages, `repository:${listing.repository}`] : listing.packages;
}

function additionalSearch(entry: McpLibraryEntry, labels: Iterable<string> = []): string {
  return [entry.label, entry.description, entry.url, entry.documentationUrl, entry.version, ...entry.registryNames,
    ...entry.packages, ...labels].join(" ").toLowerCase();
}

function rowOrder(a: IndexedRow, b: IndexedRow): number {
  return Number(b.entry.recommended === true) - Number(a.entry.recommended === true) ||
    displayOrder.compare(a.entry.label, b.entry.label) || a.entry.id.localeCompare(b.entry.id);
}

function section(rows: IndexedRow[]): Section {
  const byCategory = new Map<McpLibraryCategory, McpLibraryEntry[]>(CATEGORY_IDS.map(id => [id, []]));
  const entries = Object.freeze(rows.map(({ entry }) => {
    byCategory.get(entry.category ?? "other")!.push(entry);
    return entry;
  }));
  return { rows, entries, byCategory };
}

function makeCatalog(official: FeedData | undefined, docker: FeedData | undefined, microsoft: FeedData | undefined): Catalog {
  const groups = new Map<string, Group>();
  const create = (key: string, preset?: McpPreset) => {
    const group: Group = { key, preset, feeds: new Set(), names: new Set(), labels: new Set(), packages: new Set() };
    groups.set(key, group);
    return group;
  };
  const reviewed = new Map<string, Group>();
  const byIdentity = new Map<string, Group | null>();
  for (const preset of MCP_PRESETS) {
    const endpoint = remote(preset.url, "streamable-http");
    const group = create(endpoint?.key ?? `reviewed:${preset.id}`, preset);
    for (const feed of FEEDS) {
      const name = reviewedIdentity[preset.id]?.[feed];
      if (name) reviewed.set(`${feed}:${name}`, group);
    }
    if (preset.packageName) {
      const pkg = `npm: ${preset.packageName}`;
      group.packages.add(pkg);
      byIdentity.set(pkg, group);
    }
  }
  for (const [feed, data] of [["official", official], ["docker", docker], ["microsoft", microsoft]] as const) {
    for (const listing of data?.listings.values() ?? []) {
      const keys = identities(listing);
      if (listing.remotes.length) {
        for (const endpoint of listing.remotes) {
          const group = groups.get(endpoint.key) ?? create(endpoint.key);
          merge(group, feed, listing, endpoint);
          if (feed !== "microsoft") for (const key of keys) {
            const existing = byIdentity.get(key);
            byIdentity.set(key, existing === undefined || existing === group ? group : null);
          }
        }
      } else {
        const exactReviewed = reviewed.get(`${feed}:${listing.name}`);
        const exactIdentity = lookupUnique(byIdentity, keys);
        const group = exactReviewed ?? (feed !== "official" || exactIdentity?.preset ? exactIdentity : undefined) ??
          create(`${feed}:${listing.name}`);
        merge(group, feed, listing);
        if (feed !== "microsoft") for (const key of keys) {
          const existing = byIdentity.get(key);
          byIdentity.set(key, existing === undefined || existing === group ? group : null);
        }
      }
    }
  }
  const rows: IndexedRow[] = [];
  const byId = new Map<string, IndexedRow>();
  const byEndpoint = new Map<string, IndexedRow>();
  for (const group of groups.values()) {
    const { preset, primary, endpoint, stageEndpoint, feeds } = group;
    const listing = primary?.listing;
    const source = preset ? feeds.has("official") ? "reviewed+official" : "reviewed" : primary!.feed;
    const sources: Source[] = [
      ...(preset ? ["reviewed" as const] : []),
      ...FEEDS.filter(source => feeds.has(source))
    ];
    // A duplicate's metadata must never decide which project a reviewed preset checks.
    const identifier = preset ? m8venIdentifier(repositoryIdentity(preset.sources[0]?.url.split("/blob/")[0]),
      preset.packageName ? [`npm: ${preset.packageName}`] : []) : m8venIdentifier(listing?.repository, listing?.packages);
    const canStage = preset ? canStageMcpPreset(preset) : !!stageEndpoint;
    const entry: McpLibraryEntry = {
      id: preset?.id ?? `catalog:${createHash("sha256").update(group.key).digest("hex")}`,
      label: preset?.label ?? listing?.title ?? listing!.name,
      description: preset?.scope ?? listing!.description, source, sources,
      category: preset ? reviewedCategories[preset.category] : group.category?.id ?? "other",
      recommended: !!preset,
      registryNames: [...group.names].sort(), packages: [...group.packages].sort(),
      version: listing?.version, url: preset?.url ?? (stageEndpoint ?? endpoint)?.url,
      documentationUrl: preset?.sources[0]?.url ?? listing?.docs,
      ...(identifier ? { m8venIdentifier: identifier } : {}),
      transport: preset?.transport ?? (stageEndpoint ?? endpoint)?.transport ?? listing!.transport,
      canStage,
      review: preset ? [preset.authentication, ...preset.prerequisites, ...preset.cautions].join(" ") : canStage ?
        "Unreviewed publisher listing. Check the endpoint and its documented access before connecting." :
        listing?.active === false ? "The registry no longer marks this version as active. See publisher documentation." :
        "Catalog metadata only. Local packages, legacy transports, and endpoints that require setup are not installed or staged."
    };
    const row = { entry, search: additionalSearch(entry, [...group.labels, identifier ?? ""]) };
    rows.push(row);
    byId.set(entry.id, row);
    const dedup = remote(entry.url, entry.transport === "other" ? "sse" : "streamable-http");
    if (dedup) byEndpoint.set(dedup.key, row);
  }
  rows.sort(rowOrder);
  return { all: section(rows), recommended: section(rows.filter(row => row.entry.recommended)),
    microsoft: section(rows.filter(row => row.entry.sources?.includes("microsoft"))), byId, byEndpoint };
}

function cloneEntry(entry: McpLibraryEntry): McpLibraryEntry {
  return { ...entry, registryNames: [...entry.registryNames], packages: [...entry.packages], sources: entry.sources && [...entry.sources] };
}

function* mergeSorted(rows: IndexedRow[], extra: IndexedRow[], replacements: Map<string, IndexedRow>): Iterable<IndexedRow> {
  let index = 0;
  for (const row of rows) {
    while (extra[index] && rowOrder(extra[index]!, row) < 0) yield extra[index++]!;
    yield replacements.get(row.entry.id) ?? row;
  }
  while (extra[index]) yield extra[index++]!;
}

function withConfigured(catalog: Catalog, rows: IndexedRow[], configured: readonly McpLibraryEntry[], publicOnly: boolean) {
  const replacements = new Map<string, IndexedRow>();
  const extra: IndexedRow[] = [];
  const seen = new Set<string>();
  for (const device of configured) {
    const endpoint = device.transport !== "stdio" ? remote(device.url, device.transport === "other" ? "sse" : "streamable-http") : undefined;
    const identity = endpoint?.key ?? device.id;
    if (seen.has(identity)) continue;
    seen.add(identity);
    const label = text(device.label, 150) ?? "Saved MCP connection";
    const publicRow = endpoint && catalog.byEndpoint.get(endpoint.key);
    if (publicRow) {
      replacements.set(publicRow.entry.id, {
        entry: { ...publicRow.entry, configured: true, canStage: false, sources: [...(publicRow.entry.sources ?? []), "configured"] },
        search: `${publicRow.search} ${label.toLowerCase()}`
      });
    } else if (!publicOnly) {
      const entry: McpLibraryEntry = {
        id: device.id, label, description: "Saved connection on this device. Change its access in Connected apps.",
        source: "configured", sources: ["configured"], configured: true, canStage: false,
        category: "other", recommended: false, transport: device.transport, url: endpoint?.url, registryNames: [], packages: []
      };
      extra.push({ entry, search: additionalSearch(entry) });
    }
  }
  return {
    rows: extra.length || replacements.size ? mergeSorted(rows, extra.sort(rowOrder), replacements) : rows,
    extra, replacements
  };
}

export class OfficialMcpCatalog {
  private readonly feeds: Record<Feed, FeedState> = {
    official: { retryAfter: 0, failed: false }, docker: { retryAfter: 0, failed: false }, microsoft: { retryAfter: 0, failed: false }
  };
  private officialProgress?: OfficialProgress;
  private indexed?: {
    official?: FeedData; officialRevision?: number; officialIncremental: boolean;
    docker?: FeedData; dockerRevision?: number; dockerIncremental: boolean;
    microsoft?: FeedData;
    indexedAt: number; catalog: Catalog;
  };

  constructor(private readonly fetcher: typeof fetch = fetch) {}

  async page(request: McpLibraryQuery, configured: readonly McpLibraryEntry[] = []): Promise<McpLibraryPage> {
    this.sync(request.refresh === true);
    const official = this.status("official");
    const docker = this.status("docker");
    const microsoft = this.status("microsoft");
    const statuses = [official, docker, microsoft];
    const status: Status = statuses.includes("syncing") ? "syncing" : statuses.every(s => s === "ready") ? "ready" :
      statuses.every(s => s === "unavailable") ? "unavailable" : "stale";
    const terms = text(request.query, 512)?.toLowerCase()
      .replace(/^https:\/\/m8ven\.ai\/mcp\/([\w-]+\/[\w.-]+)\/?$/, "https://github.com/$1").split(" ") ?? [];
    const offset = typeof request.offset === "number" && Number.isSafeInteger(request.offset) ? Math.max(0, request.offset) : 0;
    const catalog = this.catalog();
    const recommended = request.view === "recommended";
    const section = recommended ? catalog.recommended : request.view === "microsoft" ? catalog.microsoft : catalog.all;
    const category = request.category;
    const view = configured.length ? withConfigured(catalog, section.rows, configured, section !== catalog.all) : undefined;
    const entries: McpLibraryEntry[] = [];
    const counts = new Map(CATEGORY_IDS.map(id => [id, terms.length ? 0 : section.byCategory.get(id)!.length]));
    const matchesQuery = (row: IndexedRow) => terms.every(term => row.search.includes(term));
    const inCategory = (entry: McpLibraryEntry) => !category || entry.category === category;
    let total = 0;
    if (!terms.length) {
      if (view?.extra.length) counts.set("other", counts.get("other")! + view.extra.length);
      total = category ? counts.get(category) ?? 0 : section.entries.length + (view?.extra.length ?? 0);
      if (!view) {
        const selected = category ? section.byCategory.get(category) ?? [] : section.entries;
        entries.push(...selected.slice(offset, offset + UI_PAGE_SIZE).map(cloneEntry));
      } else if (offset < total) {
        let skipped = 0;
        for (const row of view.rows) {
          if (!inCategory(row.entry) || skipped++ < offset) continue;
          entries.push(cloneEntry(row.entry));
          if (entries.length === UI_PAGE_SIZE) break;
        }
      }
    } else {
      for (const row of view?.rows ?? section.rows) {
        if (!matchesQuery(row)) continue;
        const id = row.entry.category ?? "other";
        counts.set(id, counts.get(id)! + 1);
        if (!inCategory(row.entry)) continue;
        if (total++ >= offset && entries.length < UI_PAGE_SIZE) entries.push(cloneEntry(row.entry));
      }
    }
    const featured = recommended && offset === 0 ? FEATURED_IDS.flatMap(id => {
      const row = view?.replacements.get(id) ?? catalog.byId.get(id);
      return row && inCategory(row.entry) && matchesQuery(row) ? [cloneEntry(row.entry)] : [];
    }) : undefined;
    const end = offset + entries.length;
    return {
      entries, total, ...(end < total ? { nextOffset: end } : {}), status, sourceStatuses: { official, docker, microsoft }, featured,
      categories: CATEGORY_IDS.map(id => ({ id, count: counts.get(id)! }))
    };
  }

  async get(id: string): Promise<McpLibraryEntry | undefined> {
    this.sync();
    const row = this.catalog().byId.get(id);
    return row && cloneEntry(row.entry);
  }

  async entries(): Promise<readonly McpLibraryEntry[]> {
    this.sync();
    return this.catalog().all.entries;
  }

  private sync(force = false): void {
    const now = Date.now();
    if (FEEDS.some(feed => this.feeds[feed].active)) force = false;
    if (!this.feeds.official.active && this.officialProgress && now - this.officialProgress.startedAt >= STALE_MS) {
      this.officialProgress = undefined;
      this.feeds.official.retryAfter = 0;
    }
    for (const feed of FEEDS) {
      const state = this.feeds[feed];
      if (state.cached && now - state.cached.at >= STALE_MS) state.cached = undefined;
      if (state.active || (!force && (now < state.retryAfter ||
        (!state.failed && state.cached && now - state.cached.at < FRESH_MS)))) continue;
      const progress = feed === "official" ? (this.officialProgress ??= {
        listings: new Map(), revision: 0, seen: new Set(), bytes: 0, stalls: 0, startedAt: now
      }) : undefined;
      const registry = progress ?? (feed === "microsoft" ? {
        listings: new Map<string, Listing>(), revision: 0, seen: new Set<string>(), bytes: 0, stalls: 0, startedAt: now
      } : undefined);
      const data: FeedData = registry ?? { listings: new Map(), revision: 0 };
      state.active = data;
      const load = registry ? loadRegistry(this.fetcher, registry, feed === "microsoft") : loadDocker(this.fetcher, data);
      void load.then(() => {
        state.cached = { data: { listings: data.listings, revision: data.revision }, at: Date.now() };
        if (progress) this.officialProgress = undefined;
        state.active = undefined;
        state.retryAfter = 0;
        state.failed = false;
      }, error => {
        state.active = undefined;
        state.failed = true;
        const invalid = progress && (error instanceof InvalidCatalogResponse || error instanceof SyntaxError);
        if (invalid) this.officialProgress = undefined;
        // Invalid/capped generations require a fresh explicit refresh. Repeated network failures
        // pause automatic retries, but a manual refresh can still resume a valid checkpoint.
        state.retryAfter = invalid || (progress && ++progress.stalls >= MAX_STALLED_ATTEMPTS)
          ? Infinity : Date.now() + RETRY_MS;
      });
    }
  }

  private status(feed: Feed): Status {
    const state = this.feeds[feed];
    const progress = feed === "official" ? this.officialProgress : undefined;
    if (state.active || (progress && Number.isFinite(state.retryAfter))) return "syncing";
    return !state.cached ? (progress?.revision ? "stale" : "unavailable") :
      state.failed || Date.now() - state.cached.at >= FRESH_MS ? "stale" : "ready";
  }

  private catalog(): Catalog {
    const official = this.feeds.official.cached?.data ?? this.officialProgress;
    const docker = this.feeds.docker.cached?.data ?? this.feeds.docker.active;
    const microsoft = this.feeds.microsoft.cached?.data;
    const officialIncremental = !!official && official === this.feeds.official.active;
    const dockerIncremental = !!docker && docker === this.feeds.docker.active;
    const indexed = this.indexed;
    const now = Date.now();
    if (indexed && indexed.official === official && indexed.docker === docker && indexed.microsoft === microsoft &&
      indexed.officialIncremental === officialIncremental && indexed.dockerIncremental === dockerIncremental) {
      if (indexed.officialRevision === official?.revision && indexed.dockerRevision === docker?.revision) return indexed.catalog;
      if ((officialIncremental || dockerIncremental) && (indexed.officialRevision ?? 0) > 0 &&
        now - indexed.indexedAt < INDEX_UPDATE_MS) return indexed.catalog;
    }
    const catalog = makeCatalog(official, docker, microsoft);
    this.indexed = { official, officialRevision: official?.revision, officialIncremental,
      docker, dockerRevision: docker?.revision, dockerIncremental, microsoft, indexedAt: now, catalog };
    return catalog;
  }
}
