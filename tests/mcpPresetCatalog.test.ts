import { expect, it } from "vitest";
import { McpPresetCatalog } from "../src/main/mcpPresetCatalog";

it.each([
  { listedUrl: "https://learn.microsoft.com/api/mcp", sources: ["official", "docker"] },
  { listedUrl: "https://example.org/mcp", sources: ["docker"] }
])("checks the Microsoft Learn registry endpoint ($listedUrl) without replacing the reviewed address", async ({ listedUrl, sources }) => {
  const catalog = new McpPresetCatalog(async input => {
    const url = new URL(String(input));
    if (url.hostname === "api.github.com") return Response.json({ tree: [{ type: "blob", path: "servers/microsoft-learn/server.yaml" }] });
    if (url.pathname === "/v0.1/servers/com.microsoft%2Fmicrosoft-learn-mcp/versions/latest") {
      return Response.json({ server: { name: "com.microsoft/microsoft-learn-mcp", remotes: [{ type: "streamable-http", url: listedUrl }] } });
    }
    return new Response(null, { status: 404 });
  });
  const learn = (await catalog.read()).entries.find(entry => entry.id === "microsoft-learn");
  expect(learn).toMatchObject({ canStage: true, url: "https://learn.microsoft.com/api/mcp" });
  expect(learn!.listings.map(listing => listing.id)).toEqual(sources);
});
