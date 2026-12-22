import { link, mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { ensureRagFolder, searchRagFolder } from "../src/main/ragFolder";
import { ragMessage, ragRequest, rankRag, rankWebRag } from "../src/shared/rag";
import { chatInputCapacity } from "../src/shared/chatInput";

describe("local RAG folder", () => {
  let root: string;
  beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "omni-rag-")); });
  afterEach(async () => { await rm(root, { recursive: true, force: true }); });

  it("picks up edits without an index and reports only relative sources", async () => {
    const folder = await ensureRagFolder(root);
    const notes = join(folder, "Notes");
    await mkdir(notes);
    await writeFile(join(notes, "trip.md"), "Sailing by catamaran");
    const result = await searchRagFolder(root, "catamaran");
    expect(result.hits[0]?.source).toBe("Notes/trip.md");
    expect(result.skipped).toBe(0);
    await writeFile(join(notes, "trip.md"), "Going by train");
    expect((await searchRagFolder(root, "catamaran")).hits).toEqual([]);
    expect((await searchRagFolder(root, "train")).hits).toHaveLength(1);
  });

  it("ignores hidden files, external links, invalid UTF-8, binary and oversized files", async () => {
    const folder = await ensureRagFolder(root);
    const outside = join(root, "elsewhere");
    await mkdir(outside);
    await writeFile(join(outside, "private.txt"), "catamaran");
    await symlink(outside, join(folder, "linked"), process.platform === "win32" ? "junction" : "dir");
    await link(join(outside, "private.txt"), join(folder, "hard.txt"));
    await writeFile(join(folder, ".hidden.txt"), "catamaran");
    await writeFile(join(folder, "binary.txt"), "catamaran\0");
    await writeFile(join(folder, "broken.txt"), Buffer.from([255]));
    await writeFile(join(folder, "large.txt"), "catamaran" + " ".repeat(1024 * 1024));
    expect(await searchRagFolder(root, "catamaran")).toEqual({ hits: [], skipped: 6 });
  });

  it("refuses a linked RAG root", async () => {
    const outside = join(root, "elsewhere");
    await mkdir(outside);
    await symlink(outside, join(root, "RAG"), process.platform === "win32" ? "junction" : "dir");
    await expect(ensureRagFolder(root)).rejects.toThrow("unavailable");
  });
});

describe("source selection and grounding", () => {
  it("ranks distinct terms above repetition, finds later passages and preserves the question", () => {
    const hits = rankRag("Where is the blue catamaran?", [
      { source: "other.md", text: "blue ".repeat(100) },
      { source: "notes.md", text: "Dock. ".repeat(200) + "The blue catamaran is at Pier 7." },
    ]);
    expect(hits[0]?.source).toBe("notes.md");
    const message = ragMessage("Where is it?", hits);
    expect(message).toContain('"id":1,"source":"notes.md"');
    expect(message).toContain("Pier 7");
    expect(message.endsWith("Question: Where is it?")).toBe(true);
    expect(chatInputCapacity(message, 128).fits).toBe(false);
    expect(chatInputCapacity(message, 2048).fits).toBe(true);
  });
  it("requests only a URL, not the private question, and treats markup as inert data", () => {
    const page = "https://example.org/page";
    const request = ragRequest("a", "private", page);
    expect(request.toolId).toBe("web.fetch");
    expect(JSON.stringify(request)).not.toContain("private");
    expect(() => ragRequest("a", "test", "https://a:b@example.org")).toThrow();
    const hits = rankWebRag("sailing", { status: 200, finalUrl: page, contentType: "text/html; charset=utf-8",
      content: "<script>hidden()</script><p>Sailing &amp; fishing</p>" });
    expect(hits[0]).toMatchObject({ source: page, text: "Sailing & fishing" });
  });
  it("uses web search without a second fetch, normalizes both providers and rejects unsafe references", () => {
    expect(ragRequest("b", "sailing")).toMatchObject({ toolId: "web.search", arguments: { query: "sailing" } });
    const hits = rankWebRag("sailing", { results: [
      { url: "https://example.org/a", snippet: "Sailing today" },
      { link: "https://example.org/b", content: "Sailing tomorrow" },
      { url: "file:///private", snippet: "Sailing" }
    ] });
    expect(hits.map(hit => hit.text)).toEqual(["Sailing today", "Sailing tomorrow"]);
  });
});
