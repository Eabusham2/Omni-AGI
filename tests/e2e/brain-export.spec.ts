import { expect, test } from "@playwright/test";
import { build } from "esbuild";

test.use({ channel: "chrome", viewport: { width: 850, height: 680 }, actionTimeout: 4_000 });

test("applies the library history choice to every selected brain in every export mode", async ({ page }) => {
  // Exercise the real renderer with a local, inert desktop boundary. No native brains or file dialogs.
  const { outputFiles } = await build({ entryPoints: ["src/renderer/src/main.tsx"], tsconfig: "tsconfig.web.json",
    bundle: true, write: false, outdir: "renderer", loader: { ".svg": "dataurl" }, define: { "process.env.NODE_ENV": '"production"' } });
  await page.route("**/*", route => route.request().resourceType() === "document"
    ? route.fulfill({ contentType: "text/html", body: '<!doctype html><div id="root"></div>' }) : route.abort());
  await page.goto("http://127.0.0.1/");
  const exports: unknown[][] = [];
  await page.exposeFunction("recordExport", (...args: unknown[]) => { exports.push(args); return "fixture.omni"; });
  await page.evaluate(() => {
    localStorage.setItem("omni:onboarding:v1", JSON.stringify({ version: 1, outcome: "skipped" }));
    const subscribe = () => () => {};
    Object.assign(window, { omni: {
      window: { platform: async () => "darwin", setAppearance: async () => {} },
      brain: {
        list: async () => ["one", "two"].map(id => ({ id, name: id, preset: "whole-brain", runtime: "adaptive-core",
          updatedAt: "2026-10-18", concepts: 0, synapses: 0, activeMode: false, generation: 1 })),
        onBuild: subscribe, onStorageOperation: subscribe, onImported: subscribe, onImportFailed: subscribe,
        export: Reflect.get(window, "recordExport")
      }
    } });
  });
  await page.addStyleTag({ content: outputFiles.find(file => file.path.endsWith(".css"))!.text });
  await page.addScriptTag({ content: outputFiles.find(file => file.path.endsWith(".js"))!.text });
  await page.getByRole("button", { name: "Select", exact: true }).click();
  await page.getByRole("button", { name: "Select all", exact: true }).click();
  const menu = page.getByText("Export brain", { exact: true });
  const history = page.getByRole("checkbox", { name: "Include raw chat history, action arguments and outputs", exact: true });
  for (const [mode, name, include, width] of [
    ["current", "Current brain", true, 850], ["origin", "Original origin", false, 390],
    ["referenced", "Local reference", false, 660], ["current", "Current brain", false, 1280]
  ] as const) {
    await page.setViewportSize({ width, height: 680 });
    await menu.click();
    await expect(history).toHaveAccessibleDescription(/learned memory.*not anonymous/i);
    expect(await history.evaluate(node => node.getBoundingClientRect().left)).toBeGreaterThanOrEqual(0);
    if (mode === "origin") await history.press("Space");
    await expect(history).toBeChecked({ checked: include, timeout: 2_000 });
    await page.getByRole("button", { name: new RegExp(name) }).click();
    await expect.poll(() => exports, { timeout: 2_000 }).toEqual([
      ["one", mode, undefined, include], ["two", mode, undefined, include]
    ]);
    exports.length = 0;
  }
});
