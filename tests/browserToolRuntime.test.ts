import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, test, vi } from "vitest";
import type { LearningExecutionContext } from "../src/main/learningExecutionContext";
import { ToolExecutor } from "../src/main/toolExecutor";
import { makeWebLearningPolicy } from "../src/main/webLearningPolicy";

type BrowserRequestDecision = { cancel: boolean };
type RequestSource = { webContents?: { id: number }; referrer?: string; resourceType?: string };
type BrowserRequestListener = (
  details: { url: string; webContentsId?: number } & RequestSource,
  callback: (decision: BrowserRequestDecision) => void
) => void;

const browserState = vi.hoisted(() => ({
  captures: vi.fn(() => ({ toPNG: () => Buffer.from("screen fixture") })),
  load: vi.fn(async (_url: string, _webContentsId: number): Promise<void> => undefined),
  nextWebContentsId: 1,
  onBeforeRequest: vi.fn<(listener: BrowserRequestListener | null) => void>(),
  resolveHostname: vi.fn(async (_hostname: string) => ["1.1.1.1"]),
  setPermissionRequestHandler: vi.fn(),
  requestListener: undefined as BrowserRequestListener | undefined,
  scripts: [] as string[],
  windows: [] as Array<{ webContents: { id: number } }>
}));

vi.mock("../src/main/brainService", async (importOriginal) => {
  const service = await importOriginal<typeof import("../src/main/brainService")>();
  return {
    ...service,
    assertSafeRemoteUrl: (url: URL) => service.assertSafeRemoteUrl(url, { resolveHostname: browserState.resolveHostname })
  };
});

vi.mock("electron", () => {
  const requestSession = {
    webRequest: {
      onBeforeRequest: browserState.onBeforeRequest.mockImplementation((listener) => {
        browserState.requestListener = listener ?? undefined;
      })
    },
    setPermissionRequestHandler: browserState.setPermissionRequestHandler,
    on: vi.fn(),
    removeListener: vi.fn()
  };
  return { BrowserWindow: class {
    private url = "https://example.com";
    private destroyed = false;
    webContents = {
      id: browserState.nextWebContentsId++,
      session: requestSession,
      setWindowOpenHandler: vi.fn(),
      on: vi.fn(),
      isLoading: () => false,
      getURL: () => this.url,
      sendInputEvent: vi.fn(),
      capturePage: browserState.captures,
      executeJavaScript: vi.fn(async (script: string) => {
        browserState.scripts.push(script);
        return script.includes("document.title.slice")
          ? { title: "Fixture", text: "page body", links: [] }
          : true;
      })
    };
    constructor() { browserState.windows.push(this); }
    async loadURL(url: string): Promise<void> {
      this.url = url;
      await browserState.load(url, this.webContents.id);
    }
    isDestroyed(): boolean { return this.destroyed; }
    destroy(): void { this.destroyed = true; }
  }
  };
});

const folders: string[] = [];
afterEach(async () => {
  browserState.captures.mockClear();
  browserState.load.mockReset();
  browserState.load.mockResolvedValue(undefined);
  browserState.resolveHostname.mockReset();
  browserState.scripts.length = 0;
  browserState.windows.length = 0;
  for (const folder of folders.splice(0)) await rm(folder, { recursive: true, force: true });
});

function learningExcept(domain: string): LearningExecutionContext {
  const policy = makeWebLearningPolicy({ excludedSites: [{ domain }] }, "", 1);
  return { brainId: "fixture", taskId: domain, turnId: domain, policy: async () => policy, observe: async () => {} };
}

async function runBrowser(steps: unknown, learning?: LearningExecutionContext, signal = new AbortController().signal) {
  const folder = await mkdtemp(join(tmpdir(), "omni-browser-policy-"));
  folders.push(folder);
  const executor = new ToolExecutor({
    repository: { brainDirectory: () => folder }
  } as never, {} as never);
  const browser = executor as unknown as {
    browser: (
      brainId: string, action: string, args: Record<string, unknown>,
      signal: AbortSignal, learning?: LearningExecutionContext
    ) => Promise<Record<string, unknown>>;
  };
  const result = await browser.browser(
    "fixture", "task", { url: "https://example.com", steps }, signal, learning
  );
  return { result, folder };
}

async function requestDecision(url: string, webContentsId?: number, source?: RequestSource): Promise<BrowserRequestDecision> {
  if (!browserState.requestListener) throw new Error("Browser request dispatcher was not installed.");
  return new Promise((resolve) => browserState.requestListener!({ url, webContentsId, ...source }, resolve));
}

test("URL-only browsing returns page text without an unrequested screenshot", async () => {
  const { result } = await runBrowser([]);
  expect(result).toMatchObject({ finalUrl: "https://example.com/", text: "page body" });
  expect(result).not.toHaveProperty("artifactPath");
  expect(browserState.captures).not.toHaveBeenCalled();
});

test("typing preserves existing input unless clear is explicitly true", async () => {
  await runBrowser([{ kind: "type", selector: "#field", value: "new" }]);
  expect(browserState.scripts.find((script) => script.includes("insertText")))
    .toContain('"clear":false');
  expect(browserState.captures).not.toHaveBeenCalled();
});

test("an explicit clear request is honored", async () => {
  await runBrowser([{ kind: "type", selector: "#field", value: "new", clear: true }]);
  expect(browserState.scripts.find((script) => script.includes("insertText")))
    .toContain('"clear":true');
});

test("an explicit screenshot step produces one artifact", async () => {
  const { result } = await runBrowser([{ kind: "screenshot" }]);
  expect(browserState.captures).toHaveBeenCalledOnce();
  expect(result.artifactPath).toMatch(/\.png$/);
  expect(await readFile(result.artifactPath as string, "utf8"))
    .toBe("screen fixture");
});

test("browser input rejects malformed or overlong steps rather than silently skipping them", async () => {
  await expect(runBrowser([null])).rejects.toThrow(/invalid typed operation/);
  await expect(runBrowser([{ kind: "unknown" }])).rejects.toThrow(/invalid typed operation/);
  await expect(runBrowser([{ kind: "click", selector: "#go", extra: "hidden" }]))
    .rejects.toThrow(/unexpected field/);
  await expect(runBrowser([{ kind: "type", selector: "#go", value: "x", clear: "yes" }]))
    .rejects.toThrow(/type step is invalid/);
  await expect(runBrowser([{ kind: "wait", milliseconds: 60_000 }]))
    .rejects.toThrow(/wait step is invalid/);
  await expect(runBrowser([{ kind: "navigate", url: "http://example.com" }]))
    .rejects.toThrow(/navigation URL is invalid/);
  await expect(runBrowser(Array.from({ length: 201 }, () => ({ kind: "screenshot" }))))
    .rejects.toThrow(/at most 200/);
  expect(browserState.captures).not.toHaveBeenCalled();
});

test("one task teardown preserves another task's private-network policy", async () => {
  const releaseLoads = new Map<number, () => void>();
  browserState.load.mockImplementation((_url, webContentsId) => new Promise<void>((resolve) => {
    releaseLoads.set(webContentsId, resolve);
  }));

  const first = runBrowser([]);
  await vi.waitFor(() => expect(browserState.windows).toHaveLength(1));
  const firstId = browserState.windows[0]!.webContents.id;
  const second = runBrowser([]);
  await vi.waitFor(() => expect(browserState.windows).toHaveLength(2));
  const secondId = browserState.windows[1]!.webContents.id;

  releaseLoads.get(secondId)!();
  await second;
  await expect(requestDecision("http://127.0.0.1/admin", firstId))
    .resolves.toEqual({ cancel: true });
  await expect(requestDecision("https://example.com/next", firstId))
    .resolves.toEqual({ cancel: false });
  await expect(requestDecision("https://example.com/unowned", secondId))
    .resolves.toEqual({ cancel: true });

  releaseLoads.get(firstId)!();
  await first;
  expect(browserState.onBeforeRequest).toHaveBeenCalledTimes(1);
  expect(browserState.onBeforeRequest).not.toHaveBeenCalledWith(null);
});

test("background requests require the intersection of live learning scopes; owned requests keep their own scope", async () => {
  const firstOnly = "https://first.example/asset";
  const secondOnly = "https://second.example/asset";
  const shared = "https://example.com/worker";
  browserState.load.mockImplementationOnce(async (_url, firstId) => {
    browserState.load.mockImplementationOnce(async (_other, secondId) => {
      await expect(requestDecision(firstOnly, firstId)).resolves.toEqual({ cancel: false });
      await expect(requestDecision(firstOnly, secondId)).resolves.toEqual({ cancel: true });
      await expect(requestDecision(secondOnly, undefined, { webContents: { id: secondId } })).resolves.toEqual({ cancel: false });
      await expect(requestDecision(shared, firstId, { webContents: { id: secondId } })).resolves.toEqual({ cancel: true });
      await expect(requestDecision(firstOnly)).resolves.toEqual({ cancel: true });
      await expect(requestDecision(secondOnly)).resolves.toEqual({ cancel: true });
      await expect(requestDecision(shared, undefined, { referrer: secondOnly })).resolves.toEqual({ cancel: true });
      await expect(requestDecision(shared, undefined, { resourceType: "xhr", referrer: shared })).resolves.toEqual({ cancel: false });
      await expect(requestDecision("wss://example.com/socket")).resolves.toEqual({ cancel: false });
    });
    await runBrowser([], learningExcept("first.example"));
    await expect(requestDecision(firstOnly)).resolves.toEqual({ cancel: false });
    await expect(requestDecision(secondOnly)).resolves.toEqual({ cancel: true });
  });
  await runBrowser([], learningExcept("second.example"));
  await expect(requestDecision(shared)).resolves.toEqual({ cancel: true });
});

test("background validation rejects private destinations, unsafe sources, and unknown owners", async () => {
  const shared = "https://example.com/worker";
  browserState.load.mockImplementationOnce(async () => {
    await expect(requestDecision(shared)).resolves.toEqual({ cancel: false });
    browserState.resolveHostname.mockResolvedValueOnce(["10.0.0.1"]);
    await expect(requestDecision(shared)).resolves.toEqual({ cancel: true });
    for (const url of ["not a URL", "https://127.0.0.1/", "data:,text", "wss://user@example.com/socket"]) {
      await expect(requestDecision(url)).resolves.toEqual({ cancel: true });
    }
    await expect(requestDecision(shared, undefined, { referrer: "https://localhost/" })).resolves.toEqual({ cancel: true });
    await expect(requestDecision(shared, undefined, { resourceType: "mainFrame" })).resolves.toEqual({ cancel: true });
    await expect(requestDecision(shared, -1)).resolves.toEqual({ cancel: true });
    await expect(requestDecision(shared, undefined, { webContents: { id: 999 } })).resolves.toEqual({ cancel: true });
  });
  await runBrowser([]);
});

function pauseNextLookup(): () => void {
  let resume!: () => void;
  browserState.resolveHostname.mockReturnValueOnce(new Promise<string[]>(resolve => {
    resume = () => resolve(["1.1.1.1"]);
  }));
  return resume;
}

test.each(["owned", "background"])("%s requests cannot finish validation after teardown", async kind => {
  let finishDns!: () => void;
  let pending!: Promise<BrowserRequestDecision>;
  browserState.load.mockImplementationOnce(async (_url, id) => {
    finishDns = pauseNextLookup();
    pending = requestDecision("https://example.com/slow", kind === "owned" ? id : undefined);
  });
  await runBrowser([]);
  finishDns();
  await expect(pending).resolves.toEqual({ cancel: true });
});

test("a new learning policy cannot be skipped by an in-flight background request", async () => {
  browserState.load.mockImplementationOnce(async () => {
    const finishDns = pauseNextLookup();
    const pending = requestDecision("https://excluded.example/slow");
    browserState.load.mockImplementationOnce(async () => {
      finishDns();
      await expect(pending).resolves.toEqual({ cancel: true });
    });
    await runBrowser([], learningExcept("excluded.example"));
  });
  await runBrowser([]);
});

test("abort retires the policy immediately even if the browser load has not settled", async () => {
  const controller = new AbortController();
  let decision!: BrowserRequestDecision;
  browserState.load.mockImplementationOnce(async (_url, id) => {
    controller.abort();
    decision = await requestDecision("https://example.com/slow", id);
  });
  await expect(runBrowser([], undefined, controller.signal)).rejects.toThrow();
  expect(decision).toEqual({ cancel: true });
});

test("failed setup leaves no policy for background requests", async () => {
  browserState.setPermissionRequestHandler.mockImplementationOnce(() => { throw new Error("setup failed"); });
  await expect(runBrowser([])).rejects.toThrow("setup failed");
  await expect(requestDecision("https://example.com/worker")).resolves.toEqual({ cancel: true });
});
