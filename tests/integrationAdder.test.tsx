/** Inert draft/search/navigation component tests; no account or integration activity. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import { IntegrationAdder, matchingIntegrationPresets } from "../src/renderer/src/IntegrationAdder";
import { McpPresetReview } from "../src/renderer/src/McpPresetPicker";
import { ConnectedAppCapabilities } from "../src/renderer/src/ConnectedAppCapabilities";
import type { McpServerSummary } from "../src/shared/types";
import { MCP_PRESETS } from "../src/shared/mcpPresets";

const bridge = vi.hoisted(() => ({ current: undefined as undefined | { cursor: number; values: Map<number, unknown> } }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual, useState: (initial: unknown) => {
    const owner = bridge.current; if (!owner) return actual.useState(initial);
    const index = owner.cursor++; if (!owner.values.has(index)) owner.values.set(index, typeof initial === "function" ? (initial as () => unknown)() : initial);
    return [owner.values.get(index), (next: unknown) => owner.values.set(index, typeof next === "function" ? (next as (old: unknown) => unknown)(owner.values.get(index)) : next)];
  } };
});
afterEach(() => { bridge.current = undefined; });
function nodes(value: ReactNode): ReactElement<Record<string, any>>[] {
  if (Array.isArray(value)) return value.flatMap(nodes);
  if (!isValidElement(value)) return [];
  const element = value as ReactElement<Record<string, any>>; return [element, ...nodes(element.props.children)];
}
function harness(renderComponent: () => ReactNode) {
  const owner = { cursor: 0, values: new Map<number, unknown>() };
  return () => { owner.cursor = 0; bridge.current = owner; try { return renderComponent(); } finally { bridge.current = undefined; } };
}
const server: McpServerSummary = { brainId: "one", id: "service", registryId: "service", label: "Service", transport: "http",
  endpoint: "https://fixture.invalid/mcp", connected: false, tools: [], credentialConfigured: false, scope: "all", globallyEnabled: true,
  defaultEnabled: true, accessOverride: "inherit", effectiveEnabled: true };

describe("usable connected-app adder", () => {
  it.each([
    { search: "Microsoft Learn", id: "microsoft-learn", url: "https://learn.microsoft.com/api/mcp", auth: /no (?:sign-in|account|authentication)/i },
    { search: "Microsoft Outlook", id: "workiq", url: "https://workiq.svc.cloud.microsoft/mcp", auth: /delegated.*token/i },
    { search: "Teams OneDrive", id: "workiq", url: "https://workiq.svc.cloud.microsoft/mcp", auth: /delegated.*token/i }
  ])("offers a credential-free reviewed draft for $search without starting sign-in", ({ search, id, url, auth }) => {
    const matches = matchingIntegrationPresets(search);
    expect(matches.map(preset => preset.id)).toEqual([id]);
    const preset = matches[0]!, onChoose = vi.fn();
    const review = McpPresetReview({ preset, onChoose });
    expect(preset.authentication).toMatch(auth);
    expect(onChoose).not.toHaveBeenCalled();
    nodes(review).find(node => node.type === "button")!.props.onClick();
    expect(onChoose).toHaveBeenCalledExactlyOnceWith(
      { id, label: expect.any(String), transport: "http", url, command: "", args: [] }, preset);
  });
  it("shows the bundled connector once while merging the two catalog links into its review", async () => {
    const preset = MCP_PRESETS.find(entry => entry.id === "notion")!;
    const props = { onChoose: vi.fn(), onCustom: vi.fn(), onPluginMaker: vi.fn(), onCreativeCloud: vi.fn(),
      loadCatalog: async () => ({ entries: [{ ...preset, canStage: true, listings: [
        { id: "official" as const, title: "Official MCP Registry", url: "https://registry.modelcontextprotocol.io/notion" },
        { id: "docker" as const, title: "Docker MCP Catalog", url: "https://github.com/docker/mcp-registry" }
      ] }] }) };
    const render = harness(() => IntegrationAdder(props));
    nodes(render()).find(node => node.type === "details")!.props.onToggle({ currentTarget: { open: true } });
    nodes(render()).find(node => node.type === "input")!.props.onChange({ currentTarget: { value: "notion" } });
    const cards = nodes(render()).filter(node => node.type === "button" && nodes(node.props.children).some(child => child.type === "strong" && child.props.children === "Notion"));
    expect(cards).toHaveLength(1);
    cards[0]!.props.onClick();
    await vi.waitFor(() => {
      const review = nodes(render()).find(node => node.type === McpPresetReview)!;
      expect(review.props.preset.sources.map((item: { title: string }) => item.title)).toEqual([
        "Provider setup guide", "Official MCP Registry", "Docker MCP Catalog"
      ]);
    });
    expect(props.onChoose).not.toHaveBeenCalled();
  });
  it("offers one explicit Google Workspace sign-in from a Drive search", () => {
    const props = { onChoose: vi.fn(), onCustom: vi.fn(), onPluginMaker: vi.fn(), onCreativeCloud: vi.fn(), onGoogleWorkspace: vi.fn() };
    const render = harness(() => IntegrationAdder(props));
    nodes(render()).find(node => node.type === "input")!.props.onChange({ currentTarget: { value: "drive" } });
    expect(props.onGoogleWorkspace).not.toHaveBeenCalled();
    const google = nodes(render()).filter(node => node.type === "button" && nodes(node.props.children)
      .some(child => child.type === "strong" && child.props.children === "Connect Google Workspace"));
    expect(google).toHaveLength(1);
    google[0]!.props.onClick();
    expect(props.onGoogleWorkspace).toHaveBeenCalledOnce();
    expect(props.onChoose).not.toHaveBeenCalled();
  });
  it("browses actual reviewed setup options and only prepares a draft after the explicit choice", () => {
    const props = { onChoose: vi.fn(), onCustom: vi.fn(), onPluginMaker: vi.fn(), onCreativeCloud: vi.fn(), creativeCloudAvailable: true };
    const render = harness(() => IntegrationAdder(props)); let tree = render();
    expect(props.onChoose).not.toHaveBeenCalled();
    nodes(tree).find(node => node.type === "input")!.props.onChange({ currentTarget: { value: "github read-only" } }); tree = render();
    expect(matchingIntegrationPresets("github read-only").map(value => value.id)).toEqual(["github-readonly"]);
    const service = nodes(tree).find(node => node.type === "button" && nodes(node.props.children).some(child => child.type === "strong" && child.props.children.includes("read-only")))!;
    service.props.onClick(); tree = render(); expect(props.onChoose).not.toHaveBeenCalled();
    const review = nodes(tree).find(node => node.type === McpPresetReview)!;
    const contents = McpPresetReview(review.props as never);
    nodes(contents).find(node => node.type === "button")!.props.onClick();
    expect(props.onChoose).toHaveBeenCalledWith(expect.objectContaining({ id: "github-readonly", url: "https://api.githubcopilot.com/mcp/x/all/readonly", command: "", args: [] }), expect.objectContaining({ id: "github-readonly" }));
    for (const callback of [props.onCustom, props.onPluginMaker, props.onCreativeCloud]) expect(callback).not.toHaveBeenCalled();
  });
  it("opens custom/plugin/Creative Cloud setup deliberately without pretending the documentation preset links Adobe", () => {
    const props = { onChoose: vi.fn(), onCustom: vi.fn(), onPluginMaker: vi.fn(), onCreativeCloud: vi.fn(), creativeCloudAvailable: true };
    const render = harness(() => IntegrationAdder(props)); let tree = render();
    nodes(tree).find(node => node.type === "button" && node.props.children === "Custom connection")!.props.onClick();
    nodes(tree).find(node => node.type === "button" && node.props.children === "Make an integration")!.props.onClick();
    nodes(tree).find(node => node.type === "button" && nodes(node.props.children).some(child => child.type === "strong" && child.props.children === "Adobe Creative Cloud"))!.props.onClick();
    expect(props.onCustom).toHaveBeenCalledOnce(); expect(props.onPluginMaker).toHaveBeenCalledOnce(); expect(props.onCreativeCloud).toHaveBeenCalledOnce(); expect(props.onChoose).not.toHaveBeenCalled();
    const html = renderToStaticMarkup(<IntegrationAdder {...props} creativeCloudAvailable={false} />);
    expect(html).toContain("Developer documentation only"); expect(html).not.toContain("Adobe Creative Cloud");
    expect(renderToStaticMarkup(<IntegrationAdder {...props} />)).toContain("Sign in to use Creative Cloud Libraries");
    expect(html).not.toContain("Signed in"); expect(html).not.toContain("<script");
  });
  it("keeps actual discovered features distinct from cached ones and bounds tool paging", () => {
    const actual = { ...server, capabilities: { tools: {}, resources: {} }, tools: Array.from({ length: 85 }, (_, index) => ({ id: `tool-${index}`, remoteName: `actual_feature_${index}`, actions: ["call"], inputSchema: {}, description: "Provider-described capability" })) };
    const render = harness(() => ConnectedAppCapabilities({ server: actual })); let tree = render();
    expect(nodes(tree).filter(node => node.type === "li")).toHaveLength(40);
    expect(renderToStaticMarkup(<ConnectedAppCapabilities server={actual} />)).toContain("Last discovered features");
    expect(renderToStaticMarkup(<ConnectedAppCapabilities server={{ ...actual, connected: true }} />)).toContain("Available features");
    nodes(tree).find(node => node.type === "button" && node.props.children === "More tools")!.props.onClick(); tree = render();
    expect(nodes(tree).filter(node => node.type === "li")).toHaveLength(40);
    expect(nodes(tree).find(node => node.type === "strong")!.props.children).toBe("actual_feature_40");
    nodes(tree).find(node => node.type === "button" && node.props.children === "More tools")!.props.onClick(); tree = render();
    expect(nodes(tree).filter(node => node.type === "li")).toHaveLength(5);
  });
  it("mounts one adder, preserves real auth/credential/access paths, and routes built-ins to existing setup", () => {
    const app = readFileSync("src/renderer/src/App.tsx", "utf8"), section = app.slice(app.indexOf("function ToolsWorkspace({"), app.indexOf("export function App()"));
    expect(section.match(/<IntegrationAdder/g)).toHaveLength(1); expect(section).not.toContain("<McpPresetPicker");
    for (const kept of ["McpAuthenticationPanel", "McpCredentialPanel", "McpHostServicesPanel", "McpTasksPanel", "api.mcp.add", "api.mcp.remove", "api.mcp.configure", "api.mcp.refresh", "observeConnectedAppRegistry", "connected-app-adder", "creative-cloud-connections", "custom-integration-maker"])
      expect(section).toContain(kept);
    expect(section).toContain("Advanced connection details"); expect(section).toContain("Add for all instances");
    expect(section).toContain('accessOverride: event.target.value as "inherit" | "on" | "off"');
    expect(section).toContain('integrationOwner.current !== owner');
    expect(section).toContain('const currentMcpOwner = mcpRegistryOwner === brain.id');
    expect(section).toContain('creativeCloudAvailable={creativeCloud.configured}');
    expect(section).not.toContain('creativeCloudAvailable={Boolean(window.omni');
  });
});
