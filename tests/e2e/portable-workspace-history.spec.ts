import { expect, test } from "@playwright/test";
import { build } from "esbuild";
import type { PortableWorkspaceCreateRequest } from "../../src/shared/portableWorkspace";

test.use({ channel: "chrome", viewport: { width: 375, height: 720 }, actionTimeout: 4_000 });

test("portable folder and verified update creation use the visible history choice", async ({ page }) => {
  const requests: PortableWorkspaceCreateRequest[] = [];
  await page.exposeFunction("saveRequest", (request: PortableWorkspaceCreateRequest) => { requests.push(request); return null; });
  await page.route("**/*", route => route.request().resourceType() === "document"
    ? route.fulfill({ contentType: "text/html", body: '<!doctype html><div id="root"></div>' }) : route.abort());
  await page.goto("http://127.0.0.1/");
  const { outputFiles } = await build({
    stdin: { loader: "tsx", resolveDir: process.cwd(), contents: `
      import { createRoot } from "react-dom/client";
      import { PortableWorkspaceControls } from "./src/renderer/src/PortableWorkspaceControls";
      createRoot(document.getElementById("root")).render(<PortableWorkspaceControls
        api={{ status: async () => ({ portable: true, state: "ready" }), create: window.saveRequest }}
        desktopUpdates={{ get: async () => ({ phase: "ready", portableCopy: true, availableVersion: "3.0.1" }), onChanged: () => () => {} }}
        summaries={[{ id: "fixture", name: "Fixture" }]}
        presentation={() => ({
          appearance: { schemaVersion: 1, mode: "dark", palette: "aqua", layout: "glass" },
          workspace: { schemaVersion: 1, arrangement: "focus", notificationsEnabled: false, profiles: [] }, theme: null
        })}
      />);
    ` }, jsx: "automatic", bundle: true, write: false, outdir: "renderer", define: { "process.env.NODE_ENV": '"production"' }
  });
  await page.addStyleTag({ content: outputFiles.find(file => file.path.endsWith(".css"))!.text });
  await page.addScriptTag({ content: outputFiles.find(file => file.path.endsWith(".js"))!.text });
  await page.getByText("Create a portable copy", { exact: true }).click();
  const history = page.getByRole("checkbox", { name: /include raw chat history/i });
  await expect(history).toBeChecked({ timeout: 2_000 });
  await expect(history).toHaveAccessibleDescription(/learned memory.*not anonymous/i);
  await page.getByRole("combobox", { name: "Instance" }).selectOption("fixture");
  const folder = page.getByRole("button", { name: "Create portable folder" });
  await folder.click();
  await expect.poll(() => requests[0]).toMatchObject({ brainId: "fixture", includeRawHistory: true });
  await history.uncheck();
  await folder.click();
  await expect.poll(() => requests[1]).toMatchObject({ brainId: "fixture", includeRawHistory: false });
  await page.getByRole("button", { name: "Create with verified 3.0.1 update" }).click();
  await expect.poll(() => requests[2]).toMatchObject({ brainId: "fixture", includeRawHistory: false, updateVersion: "3.0.1" });
});
