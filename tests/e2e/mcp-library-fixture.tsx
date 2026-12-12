import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import { IntegrationAdder } from "../../src/renderer/src/IntegrationAdder";
import { PersonalizationPanel } from "../../src/renderer/src/PersonalizationPanel";
import type { McpLibraryEntry, McpLibraryPage, McpLibraryQuery } from "../../src/shared/mcpLibrary";
import type { UserProfileApi } from "../../src/shared/userProfile";
import "../../src/renderer/src/styles.css";

const notes: McpLibraryEntry = { id: "fixture-notes", label: "Fixture Notes", description: "Synthetic public notes connector.", source: "reviewed+official",
  m8venIdentifier: "https://github.com/fixture/notes",
  registryNames: ["example.fixture/notes"], version: "2.0.0", url: "https://fixture.invalid/notes/mcp", transport: "http", packages: [], canStage: true,
  documentationUrl: "https://fixture.invalid/notes/setup", review: "Reviewed scope: read public notes.", category: "productivity", recommended: true };
const local: McpLibraryEntry = { id: "fixture-local", label: "Fixture Package", description: "Synthetic package listing.", source: "official",
  registryNames: ["example.fixture/package"], version: "1.2.3", transport: "stdio", packages: ["fixture-package"], canStage: false,
  documentationUrl: "https://fixture.invalid/package-setup", category: "developer", recommended: true };
const web: McpLibraryEntry = { id: "fixture-web", label: "Fixture Web", description: "Synthetic web listing outside the recommendations.",
  source: "docker", registryNames: ["fixture-web"], transport: "other", packages: [], canStage: false, category: "web" };
const entries = [notes, local];
const calls: { operation: string; input?: unknown }[] = [];
const flags = new URLSearchParams(location.search);
let syncing = flags.has("syncing");
let nextStage: "staged" | "already-added" | "cancelled" = "staged";
let resolveSuggestion: (() => void) | undefined;
const profile: UserProfileApi = {
  get: async () => { calls.push({ operation: "profile" }); return { revision: 0, fields: {} }; },
  save: async () => { throw new Error("Unexpected profile write"); },
  clear: async () => { throw new Error("Unexpected profile clear"); }
};
Object.assign(window, {
  omni: { userProfile: profile, mcp: {
    browseM8ven: async (input: { query: string }) => { calls.push({ operation: "browse-m8ven", input }); },
    checkM8ven: async (input: { id: string; identifier: string }) => {
      calls.push({ operation: "check-m8ven", input });
      return { identifier: input.identifier, grade: "B", verdict: "Caution", reportUrl: "https://m8ven.ai/mcp/fixture/notes" };
    },
    searchLibrary: async (input: McpLibraryQuery): Promise<McpLibraryPage> => {
      calls.push({ operation: "search", input });
      const query = input.query?.trim().toLowerCase() ?? "", offset = input.offset ?? 0;
      const source = flags.has("browse") && input.view === "all" ? [...entries, web] : entries;
      const matches = source.filter(entry => (!input.category || input.category === entry.category) && entry.label.toLowerCase().includes(query)).map(entry => entry.id !== notes.id ? entry
        : flags.has("configured") ? { ...entry, configured: true, source: "configured" as const, sources: ["docker", "configured"] as Array<"docker" | "configured"> }
        : flags.has("syncing") && !syncing ? { ...entry, description: "Updated public listing after sync." } : entry);
      return { entries: matches.slice(offset, offset + 1), total: matches.length,
        ...(flags.has("browse") ? { categories: source.map(entry => ({ id: entry.category!, count: 1 })) } : {}),
        ...(flags.has("browse") && input.view !== "all" && !query && !input.category ? { featured: [notes] } : {}),
        ...(matches.length > offset + 1 ? { nextOffset: offset + 1 } : {}), status: input.refresh ? "stale" : syncing ? "syncing" : "ready" };
    },
    suggestLibrary: async (input: { query: string }) => {
      calls.push({ operation: "suggest", input });
      if (input.query === "delayed") await new Promise<void>(resolve => { resolveSuggestion = resolve; });
      if (input.query === "unavailable") throw new Error("Choose a connected global helper model first.");
      return { suggestions: [{ entry: notes, reason: "Synthetic match to <fixture> notes." }] };
    },
    stageLibrary: async (input: { id: string }) => {
      calls.push({ operation: "stage", input });
      return nextStage === "cancelled" ? { state: "cancelled" } : { state: nextStage, serverId: "mcp-library-fixture" };
    }
  } },
  mcpLibraryFixture: { calls, stage: (state: typeof nextStage) => { nextStage = state; }, releaseSuggestion: () => resolveSuggestion?.(), finishSync: () => { syncing = false; } }
});

function Fixture() {
  const [open, setOpen] = useState(false);
  const setup = () => { calls.push({ operation: "manual-setup" }); };
  return <main style={{ maxWidth: 900, margin: "0 auto", padding: 12 }}>
    <button className="button" type="button" onClick={() => setOpen(true)}>Personalization</button>
    <IntegrationAdder id="fixture-adder" onChoose={setup} onCustom={setup} onPluginMaker={setup} onCreativeCloud={setup} onGoogleWorkspace={setup} />
    {open ? <PersonalizationPanel api={profile} onClose={() => setOpen(false)} /> : null}
  </main>;
}
document.documentElement.dataset.colorScheme = "dark";
createRoot(document.getElementById("root")!).render(<Fixture />);
