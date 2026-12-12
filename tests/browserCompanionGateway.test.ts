import { EventEmitter } from "node:events";
import { mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { expect, it } from "vitest";
import { chromium } from "@playwright/test";
import { MobileGateway } from "../src/main/mobileGateway";
import { createHash } from "node:crypto";
import { DEFAULT_CONFIG, type BrainDocument, type BrainSummary, type ChatMessage, type ChatResult, type ChatTurnMetadata } from "../src/shared/types";
import type { UserQuestionRecord, UserQuestionResponse } from "../src/shared/userQuestions";

it("serves an isolated browser companion and applies pairing only to same-origin requests", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-browser-companion-"));
  const gateway = new MobileGateway({
    root, list: async () => [], get: async () => { throw new Error("No real brain is used."); }
  }, {
    ingestPaths: async () => { throw new Error("No learning is used."); }
  }, Object.assign(new EventEmitter(), {
    sendMobileTurn: async () => { throw new Error("No inference is used."); }, cancel: () => 0
  }));
  try {
    const pairing = await gateway.startPairing({ allowLan: false });
    const host = `http://127.0.0.1:${pairing.port}`;
    const home = await fetch(`${host}/companion/`);
    expect(home.status).toBe(200);
    expect(home.headers.get("content-security-policy")).toContain("frame-ancestors 'none'");
    expect(await home.text()).toContain("Pair with Studio");
    const script = await fetch(`${host}/companion/client.js`);
    expect(script.status).toBe(200);
    expect(script.headers.get("content-type")).toContain("javascript");
    expect(await script.text()).not.toContain(pairing.code);

    const pair = (path: string, origin: string, site: string) => fetch(host + path, {
      method: "POST",
      headers: { origin, "sec-fetch-site": site, "content-type": "application/json", "x-omni-browser": "1" },
      body: JSON.stringify({ code: pairing.code, deviceName: "Browser fixture" })
    });
    expect((await pair("/companion/api/v1/pair", "https://example.test", "cross-site")).status).toBe(403);
    expect((await pair("/v1/pair", host, "same-origin")).status).toBe(403);
    expect((await pair("/companion/api/v1/pair", host, "cross-site")).status).toBe(403);
    const accepted = await pair("/companion/api/v1/pair", host, "same-origin");
    expect(accepted.status).toBe(201);
    const { token, device } = await accepted.json();
    const list = (site = "same-origin") => fetch(`${host}/companion/api/v1/brains`, {
      headers: { "x-omni-browser": "1", "sec-fetch-site": site, authorization: `Bearer ${token}` }
    });
    expect((await list("cross-site")).status).toBe(403);
    expect(await (await list()).json()).toMatchObject({ schemaVersion: 1, brains: [] });
    expect((await fetch(`${host}/v1/brains`, { headers: { authorization: `Bearer ${token}` } })).status).toBe(401);
    expect(await readFile(join(root, "mobile-pairing.json"), "utf8").catch(() => "")).not.toContain(device.id);
    expect((await gateway.status()).devices.some(row => row.id === device.id)).toBe(true);
    expect((await fetch(`${host}/companion/api/v1/brains/other/chat/foreign-turn/cancel`, {
      method: "POST",
      headers: { origin: host, "sec-fetch-site": "same-origin", "x-omni-browser": "1", authorization: `Bearer ${token}` }
    })).status).toBe(409);
    await gateway.revoke(device.id);
    expect((await list()).status).toBe(401);
    const native = await gateway.startPairing({ allowLan: false });
    const nativePair = await fetch(`${host}/v1/pair`, { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ code: native.code, deviceName: "Native fixture" }) });
    const nativeToken = (await nativePair.json()).token;
    expect((await fetch(`${host}/companion/api/v1/brains`, {
      headers: { "x-omni-browser": "1", "sec-fetch-site": "same-origin", authorization: `Bearer ${nativeToken}` }
    })).status).toBe(401);
  } finally {
    await gateway.stop();
    await rm(root, { recursive: true, force: true });
  }
});

it("does not admit revoked browser Learn and selects Encode for a connected Mini", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-browser-learn-"));
  let diskReached!: () => void, releaseDisk!: () => void, hold = true;
  const sealing = new Promise<void>(resolve => { diskReached = resolve; });
  const diskGate = new Promise<void>(resolve => { releaseDisk = resolve; });
  const policies: unknown[] = [];
  const retained: string[] = [];
  const brain = { id: "fixture", readiness: { state: "ready" }, config: {
    ...DEFAULT_CONFIG, architectureChoice: "mini", nativeArchitecture: { formatVersion: 9 }
  } } as BrainDocument;
  const gateway = new MobileGateway({ root, list: async () => [], get: async () => brain }, {
    ingestPaths: async (_id, files, policy) => { policies.push(policy); retained.push(...files); return []; }
  }, Object.assign(new EventEmitter(), {
    sendMobileTurn: async () => { throw new Error("No inference is used."); }, cancel: () => 0
  }), undefined, async () => {
    if (hold) { diskReached(); await diskGate; }
    return { diskTotalBytes: 100 * 2 ** 30, diskFreeBytes: 90 * 2 ** 30 };
  });
  try {
    const initial = await gateway.startPairing({ allowLan: false });
    const host = `http://127.0.0.1:${initial.port}`, api = host + "/companion/api/v1";
    const headers = { origin: host, "sec-fetch-site": "same-origin", "x-omni-browser": "1" };
    const pair = async (code: string) => (await fetch(api + "/pair", {
      method: "POST", headers: { ...headers, "content-type": "application/json" }, body: JSON.stringify({ code })
    })).json();
    const upload = (token: string) => fetch(api + "/brains/fixture/experience", {
      method: "POST", headers: { ...headers, authorization: `Bearer ${token}`, "x-omni-filename": "fixture.txt" },
      body: "small fixture"
    });
    const first = await pair(initial.code);
    const attempt = upload(first.token).catch(() => undefined);
    await sealing;
    await gateway.revoke(first.device.id);
    hold = false; releaseDisk(); await attempt;
    await expect.poll(() => readdir(join(root, ".mobile-staging"))).toEqual([]);
    expect(policies).toEqual([]);
    const second = await pair((await gateway.startPairing({ allowLan: false })).code);
    expect((await upload(second.token)).status).toBe(201);
    expect(policies).toEqual(["encode"]);
    await expect.poll(() => readdir(join(root, ".mobile-staging"))).toEqual([]);
    expect(await readFile(retained[0]!, "utf8")).toBe("small fixture");
  } finally {
    releaseDisk();
    await gateway.stop();
    await rm(root, { recursive: true, force: true });
  }
});

it.skipIf(!process.env.OMNI_BROWSER_TEST_CHROME)("pairs in Chromium and renders a real gateway stream without running a brain", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-browser-smoke-"));
  const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME, timeout: 8000,
    args: ["--use-fake-device-for-media-stream"] });
  const brainId = "test-brain", now = new Date(0).toISOString(), messages: ChatMessage[] = [];
  const brain = { id: brainId, readiness: { state: "ready" },
    config: { ...DEFAULT_CONFIG, architectureChoice: "standard", contextWindowTokens: 2048 }, messages } as BrainDocument;
  let finishSearch: () => void = () => undefined;
  let bound: string[] | undefined;
  let capturedMicrophone = 0;
  let answer: UserQuestionResponse | undefined;
  const removedFiles: string[] = [];
  let built: { architecture: string; selectionIds?: string[] } | undefined;
  let stagedBuild: { id: string; path: string; deviceId: string } | undefined;
  let mergeCommand: string | undefined;
  const acceptedInputs: string[] = [];
  const question = { id: "browser-question", requestSha256: "f".repeat(64), brainId,
    kind: "task-choice", mode: "single", prompt: "Choose a test format", status: "pending",
    options: [{ id: "text", label: "Plain text" }, { id: "table", label: "Table" }]
  } as UserQuestionRecord;
  const steered = new Promise<void>(resolve => { finishSearch = resolve; });
  const actions = Object.assign(new EventEmitter(), {
    async sendMobileTurn(id: string, input: string, signal: AbortSignal, turnId: string, admit: () => Promise<void>,
      _resume: unknown, metadata?: ChatTurnMetadata) {
      if (metadata?.attachmentIds) bound = metadata.attachmentIds;
      await admit();
      acceptedInputs.push(input);
      if (input === "Hello from the browser") {
        actions.emit("stream", { type: "chat-cognition", sequence: 0, brainId: id, turnId, progress: {
          phase: "best-work", active: true, episodeId: "browser-search", completedBranches: 0, admittedBranches: 2,
          branches: [{ index: 0, text: "Branch one draft" }, { index: 1, text: "Branch two draft" }]
        } });
        await Promise.race([steered, new Promise(resolve => signal.addEventListener("abort", resolve, { once: true }))]);
      }
      const humanMessage = { id: "input-" + turnId, role: "human", content: input, createdAt: now, turnId } as ChatMessage;
      const brainMessage = { id: "reply-" + turnId, role: "brain", content: input === "Queued follow-up"
        ? "Follow-up reply from Studio" : "Message from the Studio fixture", createdAt: now, turnId } as ChatMessage;
      actions.emit("stream", { type: "chat-token", sequence: 1, brainId: id, turnId, delta: brainMessage.content });
      messages.push(humanMessage, brainMessage);
      return { brain, humanMessage, brainMessage, proposedActions: [], trace: {
        id: "trace", createdAt: now, input, seed: 1, runtime: "adaptive-core",
        activatedConcepts: [], recalledIdeas: [], driveScores: { novelty: 0, coherence: 0, curiosity: 0 },
        steps: [], branches: 2, selectedBranch: 1, note: "Synthetic browser contract"
      } } satisfies ChatResult;
    },
    cancel: () => 0
  });
  const gateway = new MobileGateway({
    root, list: async () => [{ id: brainId, name: "Studio fixture", updatedAt: now } as BrainSummary],
    get: async () => brain
  }, {
    ingestPaths: async () => { throw new Error("No learning is used."); },
    steerBestWork: async request => {
      expect(request).toMatchObject({ brainId, episodeId: "browser-search", branchIndex: 1, text: "Follow the second approach" });
      finishSearch();
      return true;
    },
    instanceStatus: async () => ({ brainId, phase: "loaded", autoLoad: false, revision: 2, updatedAt: now,
      learnedRuntimeResident: true, minimumContextTokens: 512, pausedJobIds: [], reconnect: [] }),
    updateConfig: async (id, config) => {
      expect(id).toBe(brainId);
      brain.config = config;
      return brain;
    }
  }, actions, undefined, async () => ({ diskTotalBytes: 100 * 2 ** 30, diskFreeBytes: 90 * 2 ** 30 }),
  undefined, {
    list: async () => answer ? [] : [question],
    get: async () => question,
    respond: async request => {
      expect(request).toMatchObject({ brainId, questionId: question.id });
      answer = request.response;
      return { ...question, status: "answered" };
    }
  }, {
    stagePaths: async (id, _operation, files) => {
      const data = await readFile(files[0]!.path);
      const name = files[0]!.displayName;
      if (name === "microphone.weba") {
        expect(data.subarray(0, 4).toString("hex")).toBe("1a45dfa3");
        capturedMicrophone++;
      } else expect(data.toString()).toBe("Task file for the turn only");
      return [{ id: name === "task.txt" ? "browser-attachment" : "browser-microphone", brainId: id, state: "staged", displayName: name,
        bytes: data.length, contentSha256: createHash("sha256").update(data).digest("hex") }] as never;
    }, remove: async (_brain, id) => { removedFiles.push(id); return true; }
  }, {
    export: async () => { throw new Error("No real exports are used."); },
    registerBuildMaterial: async (id, deviceId, path) => {
      expect(await readFile(path, "utf8")).toBe("Initial learning fixture");
      stagedBuild = { id, path, deviceId };
    },
    getBuildMaterial: async (id, deviceId) => stagedBuild && id === stagedBuild.id && deviceId === stagedBuild.deviceId
      ? { path: stagedBuild.path, directory: dirname(stagedBuild.path) } : undefined,
    listBuildMaterials: async (deviceId) => stagedBuild?.deviceId === deviceId ?
      [{ id: stagedBuild.id, name: "initial.txt", bytes: 24 }] : [],
    build: async request => {
      built = request; stagedBuild = undefined;
      return { ...brain, name: request.name };
    },
    listMerges: async () => [{ operationId: "saved-merge", name: "Saved merge fixture", state: mergeCommand ? "running" : "paused" }] as never,
    controlMerge: async (id, command) => { expect(id).toBe("saved-merge"); mergeCommand = command;
      return { operationId: id, state: "running" } as never; }
  }, undefined, undefined, async () => ({
    format: "omni-device-resource-topology", version: 1, measuredAt: now, platform: "darwin", architecture: "arm64",
    links: [], warnings: [], measurementRequested: false, neuralModelConstructed: false,
    devices: [{
      id: "mps:0", label: "Fixture GPU", kind: "gpu", backend: "mps", executionDevice: "mps", memoryGroupId: "ram:system",
      unifiedMemory: true, totalBytes: 8 * 2 ** 30, availableBytes: 4 * 2 ** 30, allocatedBytes: 0, reservedBytes: 0,
      nativeComputeSupported: true
    }]
  }));
  try {
    const pairing = await gateway.startPairing({ allowLan: false });
    const page = await browser.newPage({ permissions: ["microphone"] });
    page.setDefaultTimeout(3500);
    await page.addInitScript(() => {
      const start = MediaRecorder.prototype.start;
      MediaRecorder.prototype.start = function (...args) {
        this.addEventListener("dataavailable", event => {
          if (event.data.size > 0) document.documentElement.dataset.testClipReady = "true";
        });
        return start.apply(this, args);
      };
    });
    const errors: string[] = [];
    page.on("pageerror", error => errors.push(error.message));
    const scriptResponse = page.waitForResponse(response => response.url().endsWith("/companion/client.js"));
    await page.goto(`http://127.0.0.1:${pairing.port}/companion/`);
    const loadedScript = await scriptResponse;
    expect(loadedScript.status(), `Script request origin ${(await loadedScript.request().allHeaders()).origin}`).toBe(200);
    expect(errors).toEqual([]);
    await page.getByLabel("One-time code").fill(pairing.code);
    const [accepted] = await Promise.all([
      page.waitForResponse(response => response.url().endsWith("/v1/pair")),
      page.getByRole("button", { name: "Pair", exact: true }).click({ noWaitAfter: true })
    ]);
    expect(accepted.status(), `Browser request origin ${(await accepted.request().allHeaders()).origin}`).toBe(201);
    await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
    await page.getByLabel("Task-only file").setInputFiles({ name: "task.txt", mimeType: "text/plain", buffer: Buffer.from("Task file for the turn only") });
    await page.getByRole("button", { name: "Attach to next message" }).click();
    await page.getByRole("list", { name: "Pending task files" }).getByText("task.txt").waitFor();
    await page.getByRole("textbox", { name: "Message" }).fill("Hello from the browser");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    await page.getByText("Best Work 0/2", { exact: true }).click();
    await page.getByRole("combobox", { name: "Best Work branch" }).selectOption("1");
    await page.getByText("Branch two draft", { exact: true }).waitFor();
    expect(await page.getByRole("button", { name: "Queue message" }).isDisabled()).toBe(true);
    await page.getByRole("textbox", { name: "Message" }).fill("Queued follow-up");
    await page.getByRole("button", { name: "Queue message" }).click();
    await page.getByRole("list", { name: "Queued messages" }).getByText("Queued follow-up").waitFor();
    expect(acceptedInputs).toEqual(["Hello from the browser"]);
    await page.getByRole("textbox", { name: "Steering direction" }).fill("Follow the second approach");
    await page.getByRole("button", { name: "Steer Best Work" }).click();
    await page.getByRole("list", { name: "Messages" }).getByText("Message from the Studio fixture").waitFor();
    await page.getByRole("list", { name: "Messages" }).getByText("Follow-up reply from Studio").waitFor();
    expect(acceptedInputs).toEqual(["Hello from the browser", "Queued follow-up"]);
    expect(bound).toEqual(["browser-attachment"]);
    expect(await page.getByRole("list", { name: "Pending task files" }).getByText("task.txt").count()).toBe(0);
    expect(await page.getByRole("textbox", { name: "Message" }).inputValue()).toBe("");
    await page.getByText("RAM and context", { exact: true }).click();
    await page.getByRole("button", { name: "Review RAM and context" }).click();
    const context = page.getByRole("spinbutton", { name: "Context tokens" });
    expect(await context.inputValue()).toBe("2048");
    await context.fill("4096");
    await page.getByRole("button", { name: "Apply allocation" }).click();
    await page.getByRole("status").filter({ hasText: "Allocation updated on Studio." }).waitFor();
    expect(brain.config.contextWindowTokens).toBe(4096);
    await page.getByText("Build and Merge", { exact: true }).click();
    await page.getByLabel("Initial learning files").setInputFiles({
      name: "initial.txt", mimeType: "text/plain", buffer: Buffer.from("Initial learning fixture")
    });
    await page.getByRole("button", { name: "Add files to this Build" }).click();
    await page.getByRole("list", { name: "Selected Build files" }).getByText("initial.txt").waitFor();
    const selected = stagedBuild?.id;
    expect(selected).toBeTruthy();
    await page.getByLabel("Brain name", { exact: true }).fill("Fresh fixture");
    await page.getByLabel("Architecture", { exact: true }).selectOption("basic");
    page.once("dialog", dialog => { void dialog.accept(); });
    await page.getByRole("button", { name: "Build on Studio" }).click();
    await page.getByRole("status").filter({ hasText: "Fresh fixture is ready on Studio." }).waitFor();
    expect(built).toMatchObject({ architecture: "basic", selectionIds: [selected] });
    await page.getByRole("button", { name: "Review saved Merge operations" }).click();
    const mergeRow = page.getByRole("list", { name: "Saved merge operations" }).getByRole("listitem").filter({ hasText: "Saved merge fixture" });
    page.once("dialog", dialog => { void dialog.accept(); });
    await mergeRow.getByRole("button", { name: "Resume", exact: true }).click();
    await mergeRow.getByText("Saved merge fixture · running").waitFor();
    expect(mergeCommand).toBe("resume");
    await page.getByText("Capture media", { exact: true }).click();
    await page.getByRole("button", { name: "Record microphone" }).click();
    await page.getByRole("status").filter({ hasText: "Recording microphone on this device." }).waitFor();
    // Chromium can announce Recording before it has encoded its first audio.
    await page.locator("html[data-test-clip-ready='true']").waitFor({ state: "attached" });
    await page.getByRole("button", { name: "Stop capture" }).click();
    await page.getByRole("status").filter({ hasText: "Review the capture before attaching." }).waitFor();
    expect(capturedMicrophone).toBe(0);
    await page.getByRole("button", { name: "Attach capture" }).click();
    await page.getByRole("list", { name: "Pending task files" }).getByText("microphone.weba").waitFor();
    expect(capturedMicrophone).toBe(1);
    await page.getByText("Questions", { exact: true }).click();
    await page.getByRole("button", { name: "Find pending questions" }).click();
    await page.getByRole("radio", { name: "Table" }).check();
    await page.getByRole("button", { name: "Save answer" }).click();
    await page.getByRole("status").filter({ hasText: "Answer saved on Studio." }).waitFor();
    expect(answer).toEqual({ optionIds: ["table"] });
    await page.getByText("Accelerator allocation", { exact: true }).click();
    await page.getByRole("button", { name: "Review accelerator allocation" }).click();
    await page.getByRole("combobox", { name: "Fixture GPU allocation policy" }).selectOption("manual");
    await page.getByRole("spinbutton", { name: "Fixture GPU budget (%)" }).fill("45");
    page.once("dialog", dialog => { void dialog.accept(); });
    await page.getByRole("button", { name: "Apply Fixture GPU allocation" }).click();
    await page.getByRole("status").filter({ hasText: "Accelerator allocation updated on Studio." }).waitFor();
    expect(brain.config.deviceResources?.allocations).toEqual(expect.arrayContaining([
      { deviceId: "mps:0", enabled: true, mode: "manual", percent: 45, autoIncrease: false }
    ]));
    expect(brain.config.contextWindowTokens).toBe(4096);
    expect(brain.config.deviceResources?.allowStorageSpill).toBe(true);
    const host = `http://127.0.0.1:${pairing.port}`, acceleratorPath = host + "/companion/api/v1/brains/test-brain/accelerators";
    const authHeaders = { origin: host, "x-omni-browser": "1", "sec-fetch-site": "same-origin",
      authorization: `Bearer ${(await accepted.json()).token}` };
    const review = await (await fetch(acceleratorPath, { headers: authHeaders })).json();
    const malformed = await fetch(acceleratorPath, { method: "POST", headers: { ...authHeaders, "content-type": "application/json" },
      body: JSON.stringify({ configSha256: review.configSha256, confirmed: true,
        allocation: { ...review.devices[0].allocation, mode: ["manual"] } }) });
    expect(malformed.status).toBe(400);
    await page.getByRole("button", { name: "Disconnect", exact: true }).click();
    await expect.poll(() => removedFiles).toEqual(["browser-microphone"]);
    expect(errors).toEqual([]);
  } finally {
    finishSearch();
    await browser.close();
    await gateway.stop();
    await rm(root, { recursive: true, force: true });
  }
}, 15_000);

it.skipIf(!process.env.OMNI_BROWSER_TEST_CHROME)("steers an ordinary browser reply only after Studio admits the replacement", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-browser-ordinary-steer-"));
  const brainId = "steer-fixture", now = new Date(0).toISOString(), messages: ChatMessage[] = [];
  const brain = { id: brainId, name: "Steer fixture", readiness: { state: "ready" }, config: DEFAULT_CONFIG, messages } as BrainDocument;
  const gate = () => { let release!: () => void; const ready = new Promise<void>(resolve => { release = resolve; }); return { ready, release }; };
  const acceptReplacement = gate(), requested = gate(), releaseOld = gate(), finishReplacement = gate();
  let predecessor = "", refused = false;
  const acceptedInputs: string[] = [];
  const actions = Object.assign(new EventEmitter(), {
    cancel: () => 0,
    async sendMobileTurn(id: string, input: string, signal: AbortSignal, turnId: string, admit: () => Promise<void>,
      _continuation: unknown, metadata?: ChatTurnMetadata) {
      if (input === "First task") {
        predecessor = turnId;
        await admit();
        actions.emit("stream", { type: "chat-token", sequence: 0, brainId: id, turnId, delta: "Ordinary visible draft" });
        await Promise.race([releaseOld.ready, new Promise(resolve => signal.addEventListener("abort", resolve, { once: true }))]);
        actions.emit("stream", { type: "chat-state", sequence: 1, brainId: id, turnId, state: "steered" });
      } else if (input === "Keep queued") {
        await admit(); acceptedInputs.push(input);
      } else {
        expect(metadata).toMatchObject({ kind: "steer", replacesTurnId: predecessor });
        if (input === "A rejected direction") { refused = true; throw new Error("Steer refused by fixture."); }
        expect(input).toBe("Use the new direction");
        requested.release(); await acceptReplacement.ready; await admit();
        acceptedInputs.push(input);
        actions.emit("stream", { type: "chat-input-accepted", sequence: 0, brainId: id, turnId });
        releaseOld.release();
        await finishReplacement.ready;
      }
      const humanMessage = { id: "input-" + turnId, role: "human", content: input, createdAt: now, turnId } as ChatMessage;
      const brainMessage = { id: "reply-" + turnId, role: "brain", content: input === "First task" ? "Old partial saved" : input === "Keep queued" ? "Queued reply from Studio" : "Replacement from Studio",
        createdAt: now, turnId } as ChatMessage;
      messages.push(humanMessage, brainMessage);
      return { brain, humanMessage, brainMessage, proposedActions: [], trace: { id: turnId, createdAt: now, input, seed: 1,
        runtime: "adaptive-core", activatedConcepts: [], recalledIdeas: [], driveScores: { novelty: 0, coherence: 0, curiosity: 0 },
        steps: [], branches: 1, selectedBranch: 0, note: "Synthetic steering contract" } } satisfies ChatResult;
    }
  });
  const gateway = new MobileGateway({ root, list: async () => [{ id: brainId, name: brain.name, updatedAt: now } as BrainSummary],
    get: async () => brain }, { ingestPaths: async () => { throw new Error("No learning."); } }, actions);
  const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME, timeout: 8000 });
  try {
    const pairing = await gateway.startPairing({ allowLan: false }), page = await browser.newPage();
    page.setDefaultTimeout(3000);
    await page.goto(`http://127.0.0.1:${pairing.port}/companion/`);
    await page.getByLabel("One-time code").fill(pairing.code);
    await page.getByRole("button", { name: "Pair", exact: true }).click();
    await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
    const draft = page.getByRole("textbox", { name: "Message" });
    await draft.fill("First task"); await page.getByRole("button", { name: "Send", exact: true }).click();
    await page.getByText("Ordinary visible draft").waitFor();
    const steer = page.getByRole("button", { name: "Steer reply with draft" });
    await draft.fill("Keep queued"); await page.getByRole("button", { name: "Queue message" }).click();
    await page.getByRole("button", { name: "Stop reply" }).click();
    await page.getByRole("status").filter({ hasText: "No change was confirmed" }).waitFor();
    await draft.fill("A rejected direction");
    expect(await steer.isEnabled()).toBe(true);
    await steer.click();
    await page.getByRole("status").filter({ hasText: "Steer refused by fixture." }).waitFor();
    expect(refused).toBe(true); expect(await draft.inputValue()).toBe("A rejected direction");
    await page.getByText("Ordinary visible draft").waitFor();
    await draft.fill("Use the new direction"); await steer.click(); await requested.ready;
    await page.getByText("Ordinary visible draft").waitFor();
    expect(await draft.inputValue()).toBe("Use the new direction");
    expect(await page.getByRole("button", { name: "Queue message" }).isDisabled()).toBe(true);
    await draft.fill("Draft typed during handoff");
    acceptReplacement.release();
    await page.getByRole("status").filter({ hasText: "Steered reply started." }).waitFor();
    expect(await draft.inputValue()).toBe("Draft typed during handoff");
    await page.getByRole("list", { name: "Queued messages" }).getByText("Keep queued").waitFor();
    expect(acceptedInputs).toEqual(["Use the new direction"]);
    finishReplacement.release();
    await page.getByRole("list", { name: "Messages" }).getByText("Queued reply from Studio").waitFor();
    expect(acceptedInputs).toEqual(["Use the new direction", "Keep queued"]);
  } finally {
    acceptReplacement.release(); releaseOld.release(); finishReplacement.release();
    await browser.close(); await gateway.stop(); await rm(root, { recursive: true, force: true });
  }
}, 14_000);

it.skipIf(!process.env.OMNI_BROWSER_TEST_CHROME)("downloads only the explicitly confirmed browser backup type", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-browser-backup-choice-"));
  const brain = { id: "backup-fixture", name: "Backup fixture", readiness: { state: "ready" }, config: DEFAULT_CONFIG, messages: [] } as unknown as BrainDocument;
  const exported: string[] = [];
  const gateway = new MobileGateway({ root, list: async () => [{ id: brain.id, name: brain.name } as BrainSummary], get: async () => brain },
    { ingestPaths: async () => { throw new Error("No learning."); } }, Object.assign(new EventEmitter(), {
      sendMobileTurn: async () => { throw new Error("No running brain."); }, cancel: () => 0
    }), undefined, undefined, undefined, undefined, undefined, {
      export: async (id, destination, mode, _signal, includeRawHistory) => {
        expect(id).toBe(brain.id);
        exported.push(mode); await writeFile(destination, `Synthetic ${mode} backup; history=${includeRawHistory}`);
      }
    });
  const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME, timeout: 8000 });
  try {
    const pairing = await gateway.startPairing({ allowLan: false }), page = await browser.newPage({ acceptDownloads: true });
    page.setDefaultTimeout(3000);
    await page.addInitScript(() => { Object.defineProperty(window, "showSaveFilePicker", { value: undefined }); });
    await page.goto(`http://127.0.0.1:${pairing.port}/companion/`);
    await page.getByLabel("One-time code").fill(pairing.code);
    await page.getByRole("button", { name: "Pair", exact: true }).click();
    await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
    const type = page.getByLabel("Backup type");
    const download = page.getByRole("button", { name: "Download backup", exact: true });
    const history = page.getByRole("checkbox", { name: "Include raw chat history, action arguments and outputs" });
    expect(await history.isChecked()).toBe(true);
    await type.selectOption("private-archive");
    page.once("dialog", dialog => { void dialog.dismiss(); }); await download.click();
    expect(exported).toEqual([]);
    for (const mode of ["current", "origin", "private-archive"]) for (const include of [true, false]) {
      await type.selectOption(mode);
      await history.setChecked(include);
      let review = "";
      page.once("dialog", dialog => { review = dialog.message(); void dialog.accept(); });
      const [saved] = await Promise.all([page.waitForEvent("download", { timeout: 5000 }), download.click()]);
      expect(review).toContain(include ? "Includes raw chat history" : "Excludes raw chat history");
      expect(saved.suggestedFilename()).toBe(`omni-${mode}.omni`);
      expect(await readFile((await saved.path())!, "utf8")).toBe(`Synthetic ${mode} backup; history=${include}`);
    }
    expect(exported).toEqual(["current", "current", "origin", "origin", "private-archive", "private-archive"]);
    // A host ignoring the opt-out must not cause a full backup to be saved.
    await page.route("**/export", route => route.fulfill({
      status: 200, contentType: "application/octet-stream", body: "Full backup"
    }));
    page.once("dialog", dialog => { void dialog.accept(); });
    await download.click();
    await page.getByRole("status").filter({ hasText: "did not confirm the selected history" }).waitFor();
  } finally {
    await browser.close(); await gateway.stop(); await rm(root, { recursive: true, force: true });
  }
}, 14_000);
