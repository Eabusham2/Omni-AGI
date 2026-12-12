import { expect, test, type Page } from "@playwright/test";
import { createServer, type ViteDevServer } from "vite";
import react from "@vitejs/plugin-react";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

test.use({ channel: "chrome", viewport: { width: 850, height: 720 }, actionTimeout: 2500,
  trace: "off", screenshot: "off", video: "off" });
test.setTimeout(20_000);
test.describe.configure({ retries: 0 });
let server: ViteDevServer, base: string, cache: string;
test.beforeAll(async () => {
  cache = await mkdtemp(join(tmpdir(), "omni-mcp-library-ui-cache-"));
  server = await createServer({ configFile: false, root: resolve(import.meta.dirname, "../.."), cacheDir: cache, plugins: [react()],
    server: { host: "127.0.0.1", port: 0, hmr: false, watch: null }, optimizeDeps: { noDiscovery: true, include: ["react", "react-dom/client"] } });
  await server.listen();
  const address = server.httpServer!.address();
  if (!address || typeof address === "string") throw new Error("Inert MCP Library fixture did not bind loopback.");
  base = `http://127.0.0.1:${address.port}`;
});
test.afterAll(async () => { await server?.close(); if (cache) await rm(cache, { recursive: true, force: true }); });
test.beforeEach(async ({ page }) => {
  await page.route("**/*", route => route.request().url().startsWith(`${base}/`) ? route.continue() : route.abort());
  await page.goto(`${base}/tests/e2e/mcp-library-fixture.html`);
});

type Fixtures = { calls: Array<{ operation: string; input?: unknown }>; stage(state: "staged" | "already-added" | "cancelled"): void; releaseSuggestion(): void; finishSync(): void };
const calls = (page: Page) => page.evaluate(() => (window as unknown as { mcpLibraryFixture: Fixtures }).mcpLibraryFixture.calls);
const search = (page: Page) => page.getByRole("searchbox", { name: "Search MCP Library" });
async function openLibrary(page: Page) {
  await page.getByRole("button", { name: "Personalization", exact: true }).click();
  await page.getByRole("tab", { name: "MCP Library", exact: true }).click();
}

test("M8ven browsing and project checks are separate explicit actions, never a connection", async ({ page }) => {
  await openLibrary(page);
  await expect(page.getByRole("button", { name: "Browse M8ven" })).toBeVisible();
  await search(page).fill("notes");
  await page.getByRole("button", { name: /Fixture Notes/ }).click();
  expect((await calls(page)).filter(call => call.operation.includes("m8ven"))).toEqual([]);
  await page.getByRole("button", { name: "Search M8ven" }).click();
  await page.getByRole("button", { name: "Check on M8ven" }).click();
  await expect(page.getByText(/M8ven: B · Caution/)).toBeVisible();
  await expect(page.getByRole("link", { name: "View report" })).toHaveAttribute("href", "https://m8ven.ai/mcp/fixture/notes");
  expect((await calls(page)).filter(call => call.operation.includes("m8ven") || call.operation === "stage")).toEqual([
    { operation: "browse-m8ven", input: { query: "notes" } },
    { operation: "check-m8ven", input: { id: "fixture-notes", identifier: "https://github.com/fixture/notes" } }
  ]);
  const microsoft = page.getByRole("button", { name: "Microsoft MCP Center" });
  await microsoft.click();
  await expect(microsoft).toHaveAttribute("aria-pressed", "true");
  await expect.poll(async () => (await calls(page)).at(-1)).toEqual({ operation: "search", input: { query: "notes", offset: 0, view: "microsoft" } });
});

test("browses and refreshes public pages without losing the About you draft", async ({ page }) => {
  await page.getByRole("button", { name: "Personalization", exact: true }).click();
  await page.getByLabel("Full name", { exact: true }).fill("Unsaved fixture name");
  expect(await calls(page)).toEqual([{ operation: "profile" }]);
  await page.getByRole("tab", { name: "About you", exact: true }).press("ArrowRight");
  await expect(page.getByRole("tab", { name: "MCP Library", exact: true })).toBeFocused({ timeout: 2500 });
  await expect(page.getByRole("button", { name: /Fixture Notes/ })).toBeVisible({ timeout: 2500 });
  await page.getByRole("button", { name: "Next", exact: true }).click();
  await expect(page.getByRole("button", { name: /Fixture Package/ })).toBeVisible({ timeout: 2500 });
  await page.getByRole("button", { name: "Previous", exact: true }).click();
  await expect(page.getByRole("button", { name: /Fixture Notes/ })).toBeVisible({ timeout: 2500 });
  await search(page).fill(" package ");
  await expect(page.getByRole("button", { name: /Fixture Package/ })).toBeVisible({ timeout: 2500 });
  await page.getByRole("button", { name: "Refresh catalog" }).click();
  await expect(page.getByRole("status").filter({ hasText: /cached catalog/i })).toBeVisible({ timeout: 2500 });
  expect((await calls(page)).filter(call => call.operation !== "profile")).toEqual([
    { operation: "search", input: { query: "", offset: 0, view: "recommended" } }, { operation: "search", input: { query: "", offset: 1, view: "recommended" } },
    { operation: "search", input: { query: "", offset: 0, view: "recommended" } }, { operation: "search", input: { query: "package", offset: 0, view: "recommended" } },
    { operation: "search", input: { query: "package", offset: 0, view: "recommended", refresh: true } }
  ]);
  await page.getByRole("tab", { name: "About you", exact: true }).click();
  await expect(page.getByLabel("Full name", { exact: true })).toHaveValue("Unsaved fixture name");
});

test("reviews package-only metadata without staging and explicitly stages a remote row", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 660 });
  await openLibrary(page);
  await page.getByRole("button", { name: "Next", exact: true }).click();
  await page.getByRole("button", { name: /Fixture Package/ }).click();
  await expect(page.getByText("fixture-package", { exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "Setup documentation" })).toHaveAttribute("href", "https://fixture.invalid/package-setup");
  await expect(page.getByRole("button", { name: "Add app-wide", exact: true })).toHaveCount(0);
  expect(await page.getByRole("dialog").evaluate(node => node.scrollWidth - node.clientWidth)).toBeLessThanOrEqual(1);
  await page.getByRole("button", { name: "Previous", exact: true }).click();
  await page.getByRole("button", { name: /Fixture Notes/ }).click();
  await expect(page.getByText("https://fixture.invalid/notes/mcp", { exact: true })).toBeVisible();
  expect((await calls(page)).filter(call => call.operation === "stage")).toEqual([]);
  await page.evaluate(() => (window as unknown as { mcpLibraryFixture: Fixtures }).mcpLibraryFixture.stage("cancelled"));
  const add = page.getByRole("button", { name: "Add app-wide", exact: true });
  await add.click();
  await expect(page.getByRole("status").filter({ hasText: /not added/i })).toBeVisible({ timeout: 2500 });
  await page.evaluate(() => (window as unknown as { mcpLibraryFixture: Fixtures }).mcpLibraryFixture.stage("staged"));
  await add.click();
  await expect(page.getByRole("status").filter({ hasText: /added app-wide.*disconnected.*disabled.*no tool permissions/i })).toBeVisible({ timeout: 2500 });
  await expect(add).toHaveCount(0);
  expect((await calls(page)).filter(call => call.operation === "stage")).toEqual([
    { operation: "stage", input: { id: "fixture-notes" } }, { operation: "stage", input: { id: "fixture-notes" } }
  ]);
});

test("helper suggestions require an explicit request and never replace a newer query", async ({ page }) => {
  await openLibrary(page);
  await search(page).fill(" delayed ");
  const helper = page.getByRole("button", { name: "Find with helper model" });
  expect((await calls(page)).filter(call => call.operation === "suggest")).toEqual([]);
  await expect(page.getByText(/only.*query.*public.*descriptions/i)).toBeVisible({ timeout: 2500 });
  await helper.click();
  await search(page).fill("notes");
  await expect(helper).toBeDisabled({ timeout: 2500 });
  await page.evaluate(() => (window as unknown as { mcpLibraryFixture: Fixtures }).mcpLibraryFixture.releaseSuggestion());
  await expect(page.getByRole("button", { name: /Fixture Notes/ })).toBeVisible({ timeout: 2500 });
  await expect(page.getByText("Synthetic match to <fixture> notes.", { exact: true })).toHaveCount(0);
  await helper.click();
  await expect(page.getByText("Synthetic match to <fixture> notes.", { exact: true })).toBeVisible({ timeout: 2500 });
  expect((await calls(page)).filter(call => call.operation === "suggest" || call.operation === "stage")).toEqual([
    { operation: "suggest", input: { query: "delayed" } }, { operation: "suggest", input: { query: "notes" } }
  ]);
});

test("IntegrationAdder opens the shared library directly without setup or a profile read", async ({ page }) => {
  await page.getByText("Add an app or integration", { exact: true }).click();
  await expect(page.getByRole("button", { name: /Connect Google Workspace/ })).toBeVisible();
  await expect(page.getByRole("button", { name: "Custom connection" })).toBeVisible();
  expect(await calls(page)).toEqual([]);
  const trigger = page.getByRole("button", { name: "Browse MCP Library" });
  await trigger.click();
  await expect(page.getByRole("tab", { name: "MCP Library", exact: true })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("button", { name: /Fixture Notes/ })).toBeVisible({ timeout: 2500 });
  await page.getByRole("button", { name: "Close personalization" }).click();
  await expect(trigger).toBeFocused();
  expect(await calls(page)).toEqual([{ operation: "search", input: { query: "", offset: 0, view: "recommended" } }]);
});

test("the active query picks up background catalog indexing without resetting review", async ({ page }) => {
  await page.goto(`${base}/tests/e2e/mcp-library-fixture.html?syncing=1`);
  await openLibrary(page);
  await search(page).fill("notes");
  await page.getByRole("button", { name: /Fixture Notes/ }).click();
  await expect(page.getByRole("status").filter({ hasText: /indexing/i })).toBeVisible({ timeout: 2500 });
  const review = page.getByRole("region", { name: /Fixture Notes/ });
  await expect(review.getByText("Synthetic public notes connector.")).toBeVisible();
  await page.evaluate(() => (window as unknown as { mcpLibraryFixture: Fixtures }).mcpLibraryFixture.finishSync());
  await expect(review.getByText("Updated public listing after sync.")).toBeVisible({ timeout: 7000 });
  const history = (await calls(page)).filter(call => call.operation === "search");
  expect(history.slice(-2)).toEqual([
    { operation: "search", input: { query: "notes", offset: 0, view: "recommended" } }, { operation: "search", input: { query: "notes", offset: 0, view: "recommended" } }
  ]);
});

test("a saved app-wide entry shows its Docker and configured sources without another Add action", async ({ page }) => {
  await page.goto(`${base}/tests/e2e/mcp-library-fixture.html?configured=1`);
  await openLibrary(page);
  await page.getByRole("button", { name: /Fixture Notes/ }).click();
  const review = page.getByRole("region", { name: /Fixture Notes/ });
  await expect(review.getByText(/Docker MCP Catalog/)).toBeVisible({ timeout: 2500 });
  await expect(review.getByText(/Already added/)).toBeVisible({ timeout: 2500 });
  await expect(page.getByRole("button", { name: "Add app-wide", exact: true })).toHaveCount(0);
  expect((await calls(page)).some(call => call.operation === "stage")).toBe(false);
});

test("starts with featured recommendations and scopes search to Show all and the selected category", async ({ page }) => {
  await page.goto(`${base}/tests/e2e/mcp-library-fixture.html?browse=1`);
  await openLibrary(page);
  await expect(page.getByRole("button", { name: "Recommended", exact: true })).toHaveAttribute("aria-pressed", "true", { timeout: 2500 });
  const featured = page.getByRole("region", { name: "Featured picks" });
  await expect(featured.getByRole("button", { name: /Fixture Notes/ })).toBeVisible({ timeout: 2500 });
  await expect(page.getByRole("button", { name: /Fixture Notes/ })).toHaveCount(1);
  await search(page).fill("web");
  await expect(page.getByText("No catalog matches.", { exact: true })).toBeVisible({ timeout: 2500 });
  await page.getByRole("button", { name: "Show all", exact: true }).click();
  await expect(page.getByRole("button", { name: /Fixture Web/ })).toBeVisible({ timeout: 2500 });
  await expect(featured).toHaveCount(0);
  await search(page).fill("");
  await page.getByRole("button", { name: /Search & web/ }).click();
  await expect(page.getByRole("button", { name: /Fixture Web/ })).toBeVisible({ timeout: 2500 });
  await expect(page.getByRole("button", { name: /Fixture Notes/ })).toHaveCount(0);
  await search(page).fill("package");
  await expect(page.getByText("No catalog matches.", { exact: true })).toBeVisible({ timeout: 2500 });
  await page.getByRole("button", { name: "All categories", exact: true }).click();
  await expect(page.getByRole("button", { name: /Fixture Package/ })).toBeVisible({ timeout: 2500 });
  expect((await calls(page)).at(-1)).toEqual({ operation: "search", input: { query: "package", offset: 0, view: "all" } });
});
