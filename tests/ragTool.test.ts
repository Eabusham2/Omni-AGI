import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as backend from "../src/main/brainService";
import { DEFAULT_TOOL_PERMISSIONS } from "../src/main/brainRepository";
import { initialCapabilityCurriculumPacks } from "../src/main/initialCapabilityCurriculum";
import { ToolExecutor } from "../src/main/toolExecutor";
import type { BrainDocument, ToolPermissionLevel } from "../src/shared/types";

const brainId = "test-owner";
const call = (action: string, args: Record<string, string> = { query: "sailing" }) =>
  ({ brainId, toolId: "rag", action, arguments: args });

describe("model-requested retrieval through ToolExecutor", () => {
  let root: string, executor: ToolExecutor, levels: Record<string, ToolPermissionLevel>;
  const network = vi.fn<typeof backend.safeFetch>();
  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "rag-tool-"));
    await mkdir(join(root, brainId));
    levels = { rag: "auto", "web.fetch": "auto", "web.search": "auto" };
    executor = new ToolExecutor({
      repository: { brainDirectory: () => join(root, brainId) },
      listToolPermissions: async () => Object.entries(levels).map(([toolId, level]) => ({ toolId, level, revision: 1 })),
      authorizeInlineImagination: async () => undefined, queueCompletedToolExecution: async () => undefined
    } as unknown as backend.BrainService, {} as backend.RuntimeJobManager);
    executor.setRagDeviceRoot(root);
    vi.spyOn(executor as unknown as { audit(): Promise<void> }, "audit").mockResolvedValue(undefined);
    vi.spyOn(backend, "safeFetch").mockImplementation(network);
  });
  afterEach(async () => {
    vi.restoreAllMocks(); vi.unstubAllEnvs(); network.mockReset();
    await rm(root, { recursive: true, force: true });
  });

  it("publishes matching live and taught actions and omits routes disabled by policy", () => {
    const schema = () => backend.BrainService.prototype.neuralToolSchemas.call({} as backend.BrainService, {
      config: {}, toolPermissions: Object.entries(levels).map(([toolId, level]) => ({ toolId, level }))
    } as BrainDocument).find(tool => tool.id === "rag");
    expect(DEFAULT_TOOL_PERMISSIONS.find(p => p.toolId === "rag")?.level).toBe("ask");
    expect(schema()?.actions).toEqual(["folder", "page", "search"]);
    const pack = initialCapabilityCurriculumPacks().find(pack => pack.id === "retrieval-with-sources-1")!;
    expect(pack.schemas[0]?.actionInputSchemas).toEqual(schema()?.actionInputSchemas);
    levels["web.fetch"] = "off";
    expect(schema()?.actions).toEqual(["folder", "search"]);
    expect(schema()?.actionInputSchemas).not.toHaveProperty("page");
    levels.rag = "off";
    expect(schema()).toBeUndefined();
  });

  it("automatically retrieves only from the host reference folder, with no network request", async () => {
    await mkdir(join(root, "RAG"));
    await writeFile(join(root, "RAG", "trip.md"), "Sailing on Friday.");
    await writeFile(join(root, "private.txt"), "Sailing in private.");
    const observed = vi.fn();
    expect(await executor.execute(call("folder"), undefined, "rag-turn", observed, {
      actionEventId: "event", chatTurnId: "turn", nativeActionId: "a".repeat(32)
    })).toMatchObject({ state: "complete",
      output: { untrusted: true, hits: [{ source: "trip.md", text: "Sailing on Friday." }] } });
    expect(observed).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ toolId: "rag", state: "complete" }));
    expect((await executor.execute(call("folder", { query: "sailing", path: "../private.txt" }))).state).toBe("failed");
    levels.rag = "off";
    expect((await executor.execute(call("folder"))).state).toBe("failed");
    expect(network).not.toHaveBeenCalled();
  });

  it("binds one-time approval to the exact query and checks both web policies", async () => {
    vi.stubEnv("OMNI_SEARXNG_URL", "https://search.example.org");
    levels["web.search"] = "ask";
    const review = await executor.execute(call("search"));
    expect(review.state).toBe("approval-required");
    expect((await executor.execute({ ...call("search", { query: "other" }), approvalToken: review.approvalToken })).state)
      .toBe("approval-required");
    expect(network).not.toHaveBeenCalled();
    network.mockResolvedValueOnce(Response.json({ results: [{ url: "https://example.org", content: "Sailing tomorrow" }] }));
    const approved = { ...call("search"), approvalToken: (await executor.execute(call("search"))).approvalToken };
    expect(await executor.execute(approved)).toMatchObject({ state: "complete", output: { hits: [{ text: "Sailing tomorrow" }] } });
    expect((await executor.execute(approved)).state).toBe("approval-required");
    levels["web.search"] = levels["web.fetch"] = "off";
    expect((await executor.execute(call("search"))).state).toBe("failed");
    expect((await executor.execute(call("page", { query: "sailing", url: "https://example.org/" }))).state).toBe("failed");
    expect(network).toHaveBeenCalledOnce();
  });

  it("fetches only the requested URL, ranks locally and withholds hits if permission is revoked", async () => {
    const request = call("page", { query: "sailing", url: "https://example.org/trip" });
    const response = () => Object.defineProperty(new Response("<p>Sailing today</p>", { headers: { "Content-Type": "text/html" } }),
      "url", { value: request.arguments.url });
    network.mockResolvedValueOnce(response());
    expect(await executor.execute(request)).toMatchObject({ state: "complete", output: { hits: [{ text: "Sailing today" }] } });
    expect(network.mock.calls[0]![0].href).toBe(request.arguments.url);
    network.mockImplementationOnce(async () => { levels.rag = "off"; return response(); });
    const revoked = await executor.execute(request);
    expect(revoked.state).toBe("failed");
    expect(revoked.output).toBeUndefined();
  });
});
