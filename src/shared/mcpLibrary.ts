export const MCP_LIBRARY_CATEGORIES = {
  developer: "Development", productivity: "Productivity", data: "Data & analytics", web: "Search & web",
  media: "Media & design", automation: "Automation", other: "Other"
} as const;
export type McpLibraryCategory = keyof typeof MCP_LIBRARY_CATEGORIES;

/** Public catalog metadata only; nothing here is an installed capability. */
export interface McpLibraryEntry {
  id: string;
  label: string;
  description: string;
  source: "official" | "docker" | "microsoft" | "reviewed" | "reviewed+official" | "configured";
  sources?: Array<"official" | "docker" | "microsoft" | "reviewed" | "configured">;
  configured?: boolean;
  category?: McpLibraryCategory;
  recommended?: boolean;
  registryNames: string[];
  version?: string;
  url?: string;
  transport: "http" | "stdio" | "other";
  packages: string[];
  documentationUrl?: string;
  /** Public GitHub repository or npm package, never a saved connection address. */
  m8venIdentifier?: string;
  canStage: boolean;
  review?: string;
}

export interface McpLibraryQuery {
  query?: string; offset?: number; refresh?: boolean; view?: "recommended" | "all" | "microsoft"; category?: McpLibraryCategory;
}
export interface McpLibraryPage {
  entries: McpLibraryEntry[];
  total: number;
  nextOffset?: number;
  status: "syncing" | "ready" | "stale" | "unavailable";
  sourceStatuses?: { official: McpLibraryPage["status"]; docker: McpLibraryPage["status"]; microsoft?: McpLibraryPage["status"] };
  categories?: Array<{ id: McpLibraryCategory; count: number }>;
  featured?: McpLibraryEntry[];
}
export interface McpLibrarySuggestions { suggestions: Array<{ entry: McpLibraryEntry; reason: string }> }
export interface M8venReport { identifier: string; grade?: string; verdict?: string; reportUrl?: string }
export type McpLibraryStageResult = { state: "staged" | "already-added"; serverId: string } | { state: "cancelled" };

export interface McpLibraryApi {
  browseM8ven(request: { query: string }): Promise<void>;
  checkM8ven(request: { id: string; identifier: string }): Promise<M8venReport>;
  searchLibrary(request: McpLibraryQuery): Promise<McpLibraryPage>;
  suggestLibrary(request: { query: string }): Promise<McpLibrarySuggestions>;
  stageLibrary(request: { id: string }): Promise<McpLibraryStageResult>;
}
