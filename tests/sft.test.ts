import { mkdtemp, readFile, readdir, rename, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import ts from "typescript";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import { StagedLearningTextService } from "../src/main/stagedLearningText";
import type { UserProfileResourceAdmission } from "../src/main/userProfileService";
import { IPC } from "../src/shared/ipc";

const roots: string[] = [];
afterEach(async () => {
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
});

async function fixture(resources: UserProfileResourceAdmission = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-sft-test-"));
  roots.push(root);
  const directory = join(root, "staged-learning-text");
  const indexDirectory = join(root, "index");
  const index = join(indexDirectory, "selections.json");
  const selections = new BuildResourceSelectionStore(index);
  const service = new StagedLearningTextService({ directory, selections, resources });
  async function input(name: string, content: string | Buffer) {
    const path = join(root, name);
    await writeFile(path, content);
    return path;
  }
  async function staged(id: string) {
    const path = join(directory, id + ".jsonl");
    expect((await selections.get(id))?.paths).toEqual([path]);
    const text = await readFile(path, "utf8");
    return { bytes: Buffer.byteLength(text), rows: text.trimEnd().split("\n").map(line => JSON.parse(line)) };
  }
  return { directory, indexDirectory, index, selections, service, input, staged };
}

function pair(omniSft: string, user: string, assistant: string) {
  return { omniSft, messages: [{ role: "user", content: user }, { role: "assistant", content: assistant }] };
}

// Exercise only the registered desktop handlers, without booting Electron or a brain.
async function ipcHandler(name: keyof typeof IPC.data, symbols: Record<string, unknown>) {
  const ipc = ts.createSourceFile("ipc.ts", await readFile("src/main/ipc.ts", "utf8"), ts.ScriptTarget.Latest, true);
  let handler: ts.Expression | undefined;
  function visit(node: ts.Node) {
    if (ts.isCallExpression(node) && node.expression.getText(ipc) === "handle"
        && node.arguments[0]?.getText(ipc) === "IPC.data." + name) handler = node.arguments[1];
    else ts.forEachChild(node, visit);
  }
  visit(ipc);
  if (!handler || !IPC.data[name]) throw new Error("Missing desktop handler: " + name);
  const js = ts.transpileModule("(" + handler.getText(ipc) + ")", { compilerOptions: { target: ts.ScriptTarget.ES2022 } }).outputText;
  return Function(...Object.keys(symbols), "return " + js)(...Object.values(symbols));
}

describe("detachable supervised learning sets", () => {
  it("normalizes prompt, instruction and alternating dialogue rows in order, preserving literal text", async () => {
    const f = await fixture();
    const source = JSON.stringify([
      { prompt: "Read a ], comma and \"quote\"", completion: "  indented\ntext", omniSft: "untrusted" },
      { instruction: "Translate", input: "le chat", output: "the cat" },
      { instruction: "Say hello", output: "Hi!" },
      { messages: [
        { role: "system", content: "Not a training target." },
        { role: "user", content: "First?" }, { role: "assistant", content: "One." },
        { role: "user", content: "Next?" }, { role: "assistant", content: "Two." }
      ] }
    ], null, 2);
    const file = await f.input("pairs.json", source);
    const [set] = await f.service.stageSftFiles([file]);
    const id = set!.id;
    expect(id).toMatch(/^sft-[0-9a-f-]{36}$/);
    const { bytes, rows } = await f.staged(id);
    expect(set).toEqual({ id, label: "pairs.json", bytes, sftTokens: 38, kind: "files", itemCount: 1, fileCount: 1 });
    expect((await f.selections.get(id))?.sftTokens).toBe(38);
    expect(rows).toEqual([
      pair(id, "Read a ], comma and \"quote\"", "  indented\ntext"),
      pair(id, "Translate\n\nle chat", "the cat"), pair(id, "Say hello", "Hi!"),
      pair(id, "First?", "One."), pair(id, "Next?", "Two.")
    ]);
    expect(await f.service.discard(id)).toBe(true);
    expect(await f.selections.list()).toEqual([]);
    expect(await readdir(f.directory)).toEqual([]);
    expect(await readFile(file, "utf8")).toBe(source);
  });

  it("keeps files separate in picker order and gives a repeated attachment its own durable identity", async () => {
    const f = await fixture();
    const a = await f.input("z.jsonl", '\uFEFF{"prompt":"A","completion":"ok"}\r\n\n{"prompt":"B","completion":"yes"}');
    const b = await f.input("a.ndjson", '{"instruction":"Go","input":"","output":"OK"}\n');
    const sets = await f.service.stageSftFiles([a, b, a]);
    expect(sets.map(set => set.label)).toEqual(["z.jsonl", "a.ndjson", "z.jsonl"]);
    expect(new Set(sets.map(set => set.id)).size).toBe(3);
    expect(await new BuildResourceSelectionStore(f.index).list()).toEqual(sets);
    for (const { id } of [sets[0]!, sets[2]!])
      expect((await f.staged(id)).rows).toEqual([pair(id, "A", "ok"), pair(id, "B", "yes")]);
    const { id } = sets[1]!;
    expect((await f.staged(id)).rows).toEqual([pair(id, "Go", "OK")]);
    await f.selections.claim(id, "my-brain");
    await expect(f.service.discard(id)).rejects.toThrow(/owns/);
    expect((await f.staged(id)).rows).toHaveLength(1);
  });

  it.each([
    ["empty.jsonl", " \n\r\n"], ["empty.json", "[]"], ["bad.jsonl", "not json"],
    ["extra.json", '[{"prompt":"p","completion":"ok"},]'],
    ["truncated.json", '[{"prompt":"p","completion":"ok"}'],
    ["wrong.jsonl", '{"text":"do not learn as raw text"}'],
    ["missing.jsonl", '{"prompt":"missing completion"}'],
    ["nontext.jsonl", '{"instruction":"say","input":123,"output":"Hi"}'],
    ["blank.jsonl", '{"prompt":"p","completion":" "}'],
    ["utf8.jsonl", Buffer.from([0xff])],
    ["surrogate.json", '{"prompt":"p","completion":"\\ud800"}'],
    ["order.json", '{"messages":[{"role":"assistant","content":"answer without prompt"}]}'],
    ["unpaired.json", '{"messages":[{"role":"user","content":"q"},{"role":"user","content":"q2"}]}'],
    ["mixed.json", '{"prompt":"hey","completion":"ok","messages":[]}']
  ] as const)("rejects %s without publishing even an earlier valid file", async (name, value) => {
    const f = await fixture();
    const good = await f.input("valid.json", '{"prompt":"first","completion":"accepted"}');
    const bad = await f.input(name, value);
    const publish = vi.spyOn(f.selections, "putSelectedBatch");
    await expect(f.service.stageSftFiles([good, bad])).rejects.toThrow(/SFT/i);
    expect(publish).not.toHaveBeenCalled();
    expect(await f.selections.list()).toEqual([]);
    expect(await readdir(f.directory)).toEqual([]);
    expect(await readFile(bad)).toEqual(typeof value === "string" ? Buffer.from(value) : value);
  });

  it("batches writes and splits UTF-8 only on character boundaries when staging large line sets", async () => {
    const writes: number[] = [], memory: number[] = [];
    const f = await fixture({ checkWrite: async n => { writes.push(n); }, admitMemory: async n => { memory.push(n); } });
    const long = "💚".repeat(33000);
    const input = JSON.stringify({ prompt: long, completion: "yes" }) + "\n"
      + '{"prompt":"q","completion":"a"}\n'.repeat(5000);
    const [set] = await f.service.stageSftFiles([await f.input("temp.jsonl", input)], "Training examples");
    expect(set!.label).toBe("Training examples");
    const { rows, bytes } = await f.staged(set!.id);
    expect(rows).toHaveLength(5001);
    expect(rows[0]).toEqual(pair(set!.id, long, "yes"));
    expect(rows[5000]).toEqual(pair(set!.id, "q", "a"));
    expect(writes.reduce((a, b) => a + b, 0)).toBeGreaterThanOrEqual(bytes);
    expect(writes.length).toBeLessThan(50);
    expect(memory.length).toBeGreaterThan(0);
    expect(memory.length).toBeLessThan(50);
  });

  it("removes partial sets on failed storage admission", async () => {
    const f = await fixture({ checkWrite: async () => { throw new Error("disk full"); } });
    const source = await f.input("one.json", '{"prompt":"Q","completion":"A"}');
    await expect(f.service.stageSftFiles([source])).rejects.toThrow("disk full");
    expect(await f.selections.list()).toEqual([]);
    expect(await readdir(f.directory)).toEqual([]);
    expect(await readFile(source, "utf8")).toBe('{"prompt":"Q","completion":"A"}');
  });

  it("rejects a broken final row even when an earlier batch has already reached disk", async () => {
    const f = await fixture();
    const content = '{"prompt":"a","completion":"b"}\n'.repeat(5000) + '{"messages":[{"role":"user","content":"dangling"}]}';
    const source = await f.input("partial.jsonl", content);
    await expect(f.service.stageSftFiles([source])).rejects.toThrow(/record 5001/);
    expect(await readdir(f.directory)).toEqual([]);
    expect(await f.selections.list()).toEqual([]);
  });

  it("cleans the full batch on a real index write failure and keeps ordinary writes usable", async () => {
    const f = await fixture();
    const source = await f.input("one.json", '{"prompt":"q","completion":"a"}');
    const prior = await f.service.stage("already saved");
    // Block the real store's mkdir, including any attempted cleanup write.
    const saved = f.indexDirectory + "-saved";
    await rename(f.indexDirectory, saved);
    await writeFile(f.indexDirectory, "not a directory");
    await expect(f.service.stageSftFiles([source, source])).rejects.toThrow();
    expect.soft(await readdir(f.directory)).toEqual([prior.id + ".txt"]);
    expect.soft(await f.selections.list()).toEqual([prior]);
    await rm(f.indexDirectory);
    await rename(saved, f.indexDirectory);
    expect(await new BuildResourceSelectionStore(f.index).list()).toEqual([prior]);
    const next = await f.service.stage("new ordinary text");
    expect(await new BuildResourceSelectionStore(f.index).list()).toEqual([prior, next]);
  });

  it("reports a missing picker file without exposing its original directory", async () => {
    const f = await fixture();
    const source = await f.input("moved.jsonl", '{"prompt":"q","completion":"a"}');
    await rename(source, source + ".moved");
    const pick = await ipcHandler("selectSftSets", {
      dependencies: { stagedLearningText: f.service }, senderWindow: () => ({}),
      dialog: { showOpenDialog: async () => ({ canceled: false, filePaths: [source] }) }
    });
    await expect(pick({})).rejects.toMatchObject({ message: expect.not.stringContaining(dirname(source)) });
    expect(await readdir(f.directory)).toEqual([]);
    expect(await f.selections.list()).toEqual([]);
  });

  it("turns offline catalog choices into real assistant replies without accepting arbitrary paths", async () => {
    const f = await fixture();
    const [studio] = await f.service.stageSftCatalog("studio-tools");
    expect((await f.staged(studio!.id)).rows.some(row => row.messages[1].content.includes("data.learn"))).toBe(true);
    const { SFT_CATALOG } = await import("../src/shared/sft");
    expect(SFT_CATALOG.length).toBeGreaterThanOrEqual(3);
    for (const item of SFT_CATALOG.filter(set => !set.download)) {
      const [set] = await f.service.stageSftCatalog(item.id);
      expect(set!.label).toBe(item.title);
      const { rows } = await f.staged(set!.id);
      expect(rows.length).toBeGreaterThan(1);
      for (const row of rows) expect(row).toMatchObject({ omniSft: set!.id, messages: [
        { role: "user", content: expect.stringMatching(/\S/) }, { role: "assistant", content: expect.stringMatching(/\S/) }
      ] });
    }
    await expect(f.service.stageSftCatalog("../examples.jsonl")).rejects.toThrow(/SFT/i);
  });

  it("opens the picker only for local files and stages nothing on cancellation", async () => {
    const f = await fixture();
    const files = await Promise.all(["a.jsonl", "b.ndjson"].map(name => f.input(name, '{"prompt":"q","completion":"a"}')));
    let canceled = true;
    const pick = await ipcHandler("selectSftSets", {
      dependencies: { stagedLearningText: f.service }, requireId: (id: string) => id, senderWindow: () => ({}),
      dialog: { showOpenDialog: async () => ({ canceled, filePaths: files }) }
    });
    expect(await pick({})).toEqual([]);
    expect(await f.selections.list()).toEqual([]);
    expect(await pick({}, "studio-tools")).toMatchObject([{ label: "Omni Studio tools" }]);
    canceled = false;
    expect(await pick({})).toMatchObject([{ label: "a.jsonl" }, { label: "b.ndjson" }]);
    await expect(pick({}, files[0])).rejects.toThrow();
  });

  it("keeps SFT out of ordinary Build restoration and detaches it through the existing discard route", async () => {
    const f = await fixture();
    const ordinary = await f.service.stage("ordinary text");
    const [set] = await f.service.stageSftCatalog("instructions");
    const symbols = { buildSelections: f.selections, dependencies: { stagedLearningText: f.service }, requireId: (id: string) => id };
    const list = await ipcHandler("listBuildResources", symbols);
    expect(await list()).toEqual([ordinary]);
    const discard = await ipcHandler("discardBuildResource", symbols);
    expect(await discard({}, set!.id)).toBe(true);
    expect(await readdir(f.directory)).toEqual([ordinary.id + ".txt"]);
    expect(await discard({}, ordinary.id)).toBe(true);
    expect(await readdir(f.directory)).toEqual([]);
  });
});
