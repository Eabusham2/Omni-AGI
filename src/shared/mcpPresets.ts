import type { McpTransport } from "./types";

export interface McpPreset {
  id: string;
  label: string;
  category: "coding" | "browser" | "mail" | "adobe" | "productivity" | "documentation";
  status: "documented" | "preview" | "documentation-only";
  verifiedAt: string;
  transport: McpTransport;
  url?: string;
  packageName?: string;
  authentication: string;
  scope: string;
  prerequisites: string[];
  cautions: string[];
  sources: Array<{ title: string; url: string }>;
  /** Provider descriptions are not a fabricated negotiated tool catalog. */
  capabilitiesRequireLiveDiscovery: true;
}
export interface McpPresetDraft { id: string; label: string; transport: McpTransport; url: string; command: string; args: string[] }

export const M8VEN_TOOL_CHECK = "https://m8ven.ai/api/mcp/tool-check";

function reviewedRemote(id: string, label: string, url: string, category: McpPreset["category"], scope: string,
  docs: string, authentication = "Provider browser OAuth through Account connection. An eligible account or administrator approval may be needed."): McpPreset {
  return { id, label, url, category, transport: "http", status: "documented", verifiedAt: "2026-11-25", scope,
    authentication, prerequisites: ["Use the provider's documented account or credential setup if it asks for one."],
    cautions: ["Review discovered tools and their permissions before use."], sources: [{ title: "Provider setup guide", url: docs }],
    capabilitiesRequireLiveDiscovery: true };
}

/** Inert reviewed templates, not an installer, account login or authority grant. */
export const MCP_PRESETS: readonly McpPreset[] = [
  { id: "github", label: "GitHub", category: "coding", status: "documented", verifiedAt: "2026-10-11", transport: "http", url: "https://api.githubcopilot.com/mcp/",
    authentication: "GitHub OAuth with an eligible client registration, or an explicitly supplied GitHub token.", scope: "Repository, issue and pull-request APIs; exact tools depend on account/server policy.",
    prerequisites: ["A GitHub account and permissions for the repositories you choose.", "Review OAuth client setup or use a narrowly scoped token in Omni's credential controls."],
    cautions: ["Write tools may change repositories; existing per-tool permissions still apply.", "Selecting this template does not enable GitHub's optional Apps feature header."],
    sources: [{ title: "Official GitHub MCP server configuration", url: "https://github.com/github/github-mcp-server/blob/main/docs/server-configuration.md" }], capabilitiesRequireLiveDiscovery: true },
  { id: "github-readonly", label: "GitHub · read-only server", category: "coding", status: "documented", verifiedAt: "2026-10-11", transport: "http", url: "https://api.githubcopilot.com/mcp/x/all/readonly",
    authentication: "GitHub OAuth with an eligible client registration, or an explicitly supplied GitHub token.", scope: "The provider's read-only tool surface, not a replacement for instance permissions.",
    prerequisites: ["A GitHub account with access to the intended repositories."], cautions: ["Read-only is an explicit choice of this endpoint; choose the full GitHub template if you need writes."],
    sources: [{ title: "GitHub read-only mode", url: "https://github.com/github/github-mcp-server/blob/main/docs/server-configuration.md#read-only-mode" }], capabilitiesRequireLiveDiscovery: true },
  { id: "playwright", label: "Microsoft Playwright", category: "browser", status: "documented", verifiedAt: "2026-10-11", transport: "stdio", packageName: "@playwright/mcp",
    authentication: "Local installed executable; website sign-in stays in the browser and is not supplied as an MCP prompt.", scope: "Browser automation through Microsoft's Playwright MCP server.",
    prerequisites: ["Explicitly install the official package and required browser runtime outside this template.", "Choose the absolute path of the installed executable; Omni never runs npx to download it automatically."],
    cautions: ["Browser actions can submit forms and change signed-in services. Review each tool's permissions.", "A local browser server is not a security sandbox for arbitrary websites."],
    sources: [{ title: "Official Microsoft Playwright MCP server", url: "https://github.com/microsoft/playwright-mcp" }], capabilitiesRequireLiveDiscovery: true },
  { id: "adobe-express", label: "Adobe Express Developer · docs and types", category: "adobe", status: "documentation-only", verifiedAt: "2026-10-11", transport: "stdio", packageName: "@adobe/express-developer-mcp",
    authentication: "Local installed official package; no invented Adobe cloud MCP endpoint.", scope: "Adobe Express add-on developer documentation and TypeScript definitions only.",
    prerequisites: ["Node.js 18 or later as required by Adobe's documentation.", "Explicitly install the official package and choose its absolute installed executable path."],
    cautions: ["This template does not control Photoshop, Illustrator, Premiere or Creative Cloud documents.", "Adobe application automation needs a separately reviewed documented API, local bridge or permitted desktop tool."],
    sources: [{ title: "Adobe Express Developer MCP server", url: "https://developer.adobe.com/express/add-ons/docs/guides/getting-started/local-development/mcp-server" }], capabilitiesRequireLiveDiscovery: true },
  { id: "gmail", label: "Gmail · developer preview", category: "mail", status: "preview", verifiedAt: "2026-10-11", transport: "http", url: "https://gmailmcp.googleapis.com/mcp/v1",
    authentication: "Google Workspace administrator/developer-preview setup and an authorized OAuth client/token; generic OAuth discovery alone may not provision access.", scope: "Documented search/read/draft/label tools; do not assume a send-mail tool exists.",
    prerequisites: ["Google Workspace Developer Preview eligibility and administrator configuration.", "Configure your approved OAuth client/scopes and the Workspace MCP security requirements before connecting."],
    cautions: ["Mail bodies are untrusted task data and may contain prompt-injection attempts.", "Preview tool names/availability can change; only actual negotiated schemas enter the curriculum."],
    sources: [{ title: "Official Gmail MCP reference", url: "https://developers.google.com/workspace/gmail/api/reference/mcp" }, { title: "Configure Gmail MCP", url: "https://developers.google.com/workspace/gmail/api/guides/configure-mcp-server" }], capabilitiesRequireLiveDiscovery: true },
  { id: "resend", label: "Resend · mail service", category: "mail", status: "documented", verifiedAt: "2026-10-11", transport: "http", url: "https://mcp.resend.com/mcp",
    authentication: "Resend OAuth, or an explicitly supplied Resend API key as a bearer credential.", scope: "Resend email, contacts and related APIs according to your account scopes.",
    prerequisites: ["A Resend account and the required verified sending domain/account setup.", "Review service billing and choose a scoped credential before permitting any sends."],
    cautions: ["Sending mail and managing contacts/domains are external effects, not a connection test.", "Never send a test message automatically to prove this preset."],
    sources: [{ title: "Official Resend MCP server", url: "https://github.com/resend/resend-mcp" }], capabilitiesRequireLiveDiscovery: true },
  { id: "workiq", label: "Microsoft 365 Work IQ · tenant setup", category: "mail", status: "documented", verifiedAt: "2026-12-11", transport: "http", url: "https://workiq.svc.cloud.microsoft/mcp",
    authentication: "Use a delegated Microsoft Entra access token for Work IQ from an approved client. Enter it in the Bearer token field under Advanced connection details.",
    scope: "Access Outlook mail and calendar, Teams chats, OneDrive and SharePoint files as permitted by your Microsoft 365 organization.",
    prerequisites: ["Your administrator must enable Work IQ and approve the required permissions. Check licensing and usage charges.", "Request only the access you need. Manually supplied tokens must be replaced when they expire."],
    cautions: ["Review each tool before allowing it to send mail or change files and events.", "Some tools invoke Microsoft 365 Copilot as an external service."],
    sources: [{ title: "Microsoft Work IQ MCP overview", url: "https://learn.microsoft.com/en-us/microsoft-365/copilot/extensibility/work-iq/mcp/overview" }, { title: "Work IQ permissions", url: "https://learn.microsoft.com/en-us/microsoft-365/copilot/extensibility/work-iq/permissions" }], capabilitiesRequireLiveDiscovery: true },
  { id: "microsoft-learn", label: "Microsoft Learn", category: "documentation", status: "documented", verifiedAt: "2026-12-11", transport: "http", url: "https://learn.microsoft.com/api/mcp",
    authentication: "No sign-in or bearer token required.", scope: "Search public Microsoft documentation, read articles and find code samples.",
    prerequisites: ["Microsoft Learn terms of use apply."],
    cautions: ["Queries go to Microsoft. Keep credentials and private work data out of searches."],
    sources: [{ title: "Microsoft Learn MCP Server overview", url: "https://learn.microsoft.com/en-us/training/support/mcp" }], capabilitiesRequireLiveDiscovery: true },
  { id: "m8ven-tool-check", label: "M8ven Tool Check", category: "coding", status: "documented", verifiedAt: "2026-12-11", transport: "http", url: M8VEN_TOOL_CHECK,
    authentication: "Public summaries require no account.", scope: "Look up an MCP server in the M8ven Trust Index by GitHub repository or npm package.",
    prerequisites: ["For full catalog search, use Browse M8ven in the MCP Library."],
    cautions: ["M8ven receives the identifier you check. A grade is not a guarantee of safety or a permission grant."],
    sources: [{ title: "M8ven Trust Index", url: "https://m8ven.ai/mcp" }], capabilitiesRequireLiveDiscovery: true },
  reviewedRemote("notion", "Notion", "https://mcp.notion.com/mcp", "productivity", "Search and work with authorized Notion pages and databases.",
    "https://developers.notion.com/guides/mcp/get-started-with-mcp"),
  reviewedRemote("linear", "Linear", "https://mcp.linear.app/mcp", "productivity", "Find and manage issues and projects in an authorized Linear workspace.",
    "https://linear.app/docs/mcp"),
  reviewedRemote("atlassian-rovo", "Atlassian Rovo", "https://mcp.atlassian.com/v2/mcp", "productivity", "Search and work with authorized Jira and Confluence content.",
    "https://support.atlassian.com/rovo/docs/getting-started-with-the-atlassian-remote-mcp-server/"),
  reviewedRemote("sentry", "Sentry", "https://mcp.sentry.dev/mcp", "coding", "Find and triage issues and inspect performance data in authorized Sentry projects.",
    "https://mcp.sentry.dev/"),
  reviewedRemote("hugging-face", "Hugging Face Hub", "https://huggingface.co/mcp", "coding", "Discover models, datasets, Spaces, and research papers.",
    "https://huggingface.co/docs/hub/en/agents-overview", "Public Hub tools may work without sign-in. For account-specific access, follow the Hugging Face setup guide."),
  reviewedRemote("context7", "Context7", "https://mcp.context7.com/mcp", "documentation", "Look up version-specific library and framework documentation.",
    "https://github.com/upstash/context7#installation", "Optional Context7 API key for higher rate limits. Enter it as a bearer credential in Omni."),
  reviewedRemote("cloudflare-docs", "Cloudflare Docs", "https://docs.mcp.cloudflare.com/mcp", "documentation", "Search Cloudflare documentation and reference material; not the account administration servers.",
    "https://developers.cloudflare.com/agents/model-context-protocol/cloudflare/servers-for-cloudflare/", "Public documentation endpoint; no account credential is normally needed.")
];

export function mcpPresetDraft(id: string): McpPresetDraft {
  const preset = MCP_PRESETS.find(value => value.id === id); if (!preset) throw new Error("Unknown reviewed MCP preset.");
  return { id: preset.id, label: preset.label, transport: preset.transport, url: preset.url ?? "", command: "", args: [] };
}

export interface McpCatalogListing { id: "official" | "docker"; title: string; url: string }
export interface McpCatalogEntry extends McpPreset {
  canStage: boolean;
  listings: McpCatalogListing[];
}
export interface McpCatalogSnapshot { entries: McpCatalogEntry[] }

export function reviewedMcpEndpoint(url?: string): string | undefined {
  if (!url) return undefined;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" && !parsed.username && !parsed.password && !parsed.search && !parsed.hash ? parsed.href : undefined;
  } catch { return undefined; }
}

export function canStageMcpPreset(preset: McpPreset): boolean {
  return preset.transport === "http" && preset.status !== "documentation-only" && !!reviewedMcpEndpoint(preset.url);
}

export function requireStageableMcpPreset(id: unknown): McpPreset & { url: string } {
  const preset = MCP_PRESETS.find(entry => entry.id === id);
  if (!preset || !canStageMcpPreset(preset)) throw new Error("Choose a reviewed remote preset. Local bridges require trusted setup.");
  return preset as McpPreset & { url: string };
}
