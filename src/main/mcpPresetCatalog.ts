import { MCP_PRESETS, canStageMcpPreset, reviewedMcpEndpoint, type McpCatalogListing, type McpCatalogSnapshot } from "../shared/mcpPresets";
import { readResponseBounded } from "./brainService";

const official = "https://registry.modelcontextprotocol.io/v0.1/servers/";
const docker = "https://api.github.com/repos/docker/mcp-registry/git/trees/main?recursive=1";
// Index facts only. Remote descriptions, commands, headers, auth config,
// alternate endpoints and all unreviewed entries never become app presets.
const identities: Record<string, { registry: string; docker?: string }> = {
  github: { registry: "io.github.github/github-mcp-server", docker: "github-official" },
  "microsoft-learn": { registry: "com.microsoft/microsoft-learn-mcp", docker: "microsoft-learn" },
  notion: { registry: "com.notion/mcp", docker: "notion-remote" },
  linear: { registry: "app.linear/linear", docker: "linear" },
  "atlassian-rovo": { registry: "com.atlassian/atlassian-mcp-server", docker: "atlassian-remote" },
  sentry: { registry: "io.github.getsentry/sentry-mcp", docker: "sentry-remote" },
  "hugging-face": { registry: "co.huggingface/hf-mcp-server" },
  context7: { registry: "io.github.upstash/context7", docker: "context7" },
  "cloudflare-docs": { registry: "com.cloudflare.mcp/mcp" }
};
const record = (value: unknown): Record<string, unknown> | undefined =>
  value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;

export class McpPresetCatalog {
  private cached?: { expires: number; value: McpCatalogSnapshot };
  private pending?: Promise<McpCatalogSnapshot>;
  constructor(private readonly fetcher: typeof fetch) {}

  read(): Promise<McpCatalogSnapshot> {
    if (this.cached && Date.now() < this.cached.expires) return Promise.resolve(this.cached.value);
    return this.pending ??= this.load().then(value => {
      this.cached = { expires: Date.now() + (value.entries.some(entry => entry.listings.length) ? 6 * 60 : 5) * 60_000, value };
      return value;
    }).finally(() => { this.pending = undefined; });
  }

  private async json(url: string, maximumBytes: number): Promise<Record<string, unknown> | undefined> {
    try {
      const response = await this.fetcher(url, { method: "GET", redirect: "error", credentials: "omit", signal: AbortSignal.timeout(5000),
        headers: { accept: "application/json", "user-agent": "Omni-MCP-Catalog" } });
      if (!response.ok) { await response.body?.cancel(); return undefined; }
      return record(JSON.parse((await readResponseBounded(response, maximumBytes)).toString("utf8")));
    } catch { return undefined; }
  }

  private async load(): Promise<McpCatalogSnapshot> {
    const tree = this.json(docker, 2 * 1024 * 1024).then(data =>
      new Set(Array.isArray(data?.tree) ? data.tree.map(row => record(row)).filter(row => row?.type === "blob").map(row => row?.path) : []));
    return { entries: await Promise.all(MCP_PRESETS.map(async preset => {
      const listings: McpCatalogListing[] = [];
      const identity = identities[preset.id];
      if (identity) {
        const url = `${official}${encodeURIComponent(identity.registry)}/versions/latest`;
        const data = await this.json(url, 128 * 1024);
        const server = record(data?.server), remote = server?.remotes;
        const state = record(record(data?._meta)?.["io.modelcontextprotocol.registry/official"])?.status;
        if (server?.name === identity.registry && (state === undefined || state === "active") && Array.isArray(remote) &&
          remote.some(value => {
            const row = record(value);
            return row?.type === "streamable-http" && typeof row.url === "string" &&
              reviewedMcpEndpoint(row.url) === reviewedMcpEndpoint(preset.url);
          })) listings.push({ id: "official", title: "Official MCP Registry", url });
        if (identity.docker && (await tree).has(`servers/${identity.docker}/server.yaml`)) {
          listings.push({ id: "docker", title: "Docker MCP Catalog", url: `https://github.com/docker/mcp-registry/tree/main/servers/${identity.docker}` });
        }
      }
      return { ...preset, canStage: canStageMcpPreset(preset), listings };
    })) };
  }
}
