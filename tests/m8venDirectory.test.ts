import { EventEmitter } from "node:events";
import type { BrowserWindow, BrowserWindowConstructorOptions } from "electron";
import { afterEach, expect, test, vi } from "vitest";
import { openM8venDirectory } from "../src/main/m8venDirectory";

// Only replace Electron's native window and network boundary. Exercise the
// actual registered policies without contacting the directory.
const electron = vi.hoisted(() => ({ create: vi.fn(), partition: vi.fn() }));
vi.mock("electron", () => ({ BrowserWindow: electron.create, session: { fromPartition: electron.partition } }));

function fixture() {
  const parent = Object.assign(new EventEmitter(), { isDestroyed: () => false }) as unknown as BrowserWindow;
  const isolated = Object.assign(new EventEmitter(), {
    webRequest: { onBeforeRequest: vi.fn() }, clearData: vi.fn(async () => {}),
    setPermissionRequestHandler: vi.fn(), setPermissionCheckHandler: vi.fn(),
    setDevicePermissionHandler: vi.fn(), setDisplayMediaRequestHandler: vi.fn()
  });
  const navigationHistory = { canGoToOffset: () => true, getActiveIndex: () => 1,
    getEntryAtIndex: vi.fn(() => ({ url: "https://m8ven.ai/verified" })), goToOffset: vi.fn() };
  const contents = Object.assign(new EventEmitter(), { setWindowOpenHandler: vi.fn(), navigationHistory });
  let destroyed = false;
  const child = Object.assign(new EventEmitter(), {
    webContents: contents, show: vi.fn(), loadURL: vi.fn(async (_url: string) => {}),
    isDestroyed: () => destroyed, destroy: () => { destroyed = true; child.emit("closed"); }
  });
  electron.partition.mockReturnValue(isolated);
  electron.create.mockImplementation(function () { return child; });
  return { parent, child, isolated, contents, navigationHistory };
}

afterEach(() => vi.resetAllMocks());

test("rejects invalid input and closed parents before creating a browser session", async () => {
  const { parent } = fixture();
  await expect(openM8venDirectory(parent, {} as never)).rejects.toThrow(/text/);
  parent.isDestroyed = () => true;
  await expect(openM8venDirectory(parent, "test")).rejects.toThrow(/Studio/);
  expect(electron.partition).not.toHaveBeenCalled();
  expect(electron.create).not.toHaveBeenCalled();
});

test("opens only the verified catalog, with an encoded and bounded explicit search", async () => {
  const { parent, child } = fixture();
  await openM8venDirectory(parent, "  ");
  await openM8venDirectory(parent, "  A & B#?=  ");
  await openM8venDirectory(parent, "x".repeat(101));
  expect(child.loadURL.mock.calls.flat()).toEqual([
    "https://m8ven.ai/verified", "https://m8ven.ai/verified?search=A+%26+B%23%3F%3D",
    "https://m8ven.ai/verified?search=" + "x".repeat(100)
  ]);
  expect(electron.create).toHaveBeenCalledOnce();
  expect(child.show).toHaveBeenCalled();
});

test("the child has its own disposable session, no Studio bridge, native permissions, downloads or popups", async () => {
  const { parent, child, isolated, contents } = fixture();
  await openM8venDirectory(parent, "");
  const options: BrowserWindowConstructorOptions = electron.create.mock.calls[0]![0];
  expect(options.parent).toBe(parent);
  expect(options.title).toContain("m8ven.ai");
  expect(options.webPreferences?.session).toBe(isolated);
  expect(options.webPreferences?.preload).toBeUndefined();
  expect(options.webPreferences).toMatchObject({ sandbox: true, contextIsolation: true, nodeIntegration: false,
    devTools: false, webSecurity: true, webviewTag: false, navigateOnDragDrop: false });
  expect(electron.partition.mock.calls[0]![0]).toMatch(/^(?!persist:).+/);
  const reply = vi.fn();
  isolated.setPermissionRequestHandler.mock.calls[0]![0](contents, "media", reply);
  expect(reply).toHaveBeenCalledWith(false);
  expect(isolated.setPermissionCheckHandler.mock.calls[0]![0]()).toBe(false);
  expect(isolated.setDevicePermissionHandler.mock.calls[0]![0]()).toBe(false);
  isolated.setDisplayMediaRequestHandler.mock.calls[0]![0]({}, reply);
  expect(reply).toHaveBeenLastCalledWith({});
  expect(contents.setWindowOpenHandler.mock.calls[0]![0]({ url: "https://m8ven.ai/" })).toEqual({ action: "deny" });
  const preventDefault = vi.fn();
  isolated.emit("will-download", { preventDefault });
  child.emit("page-title-updated", { preventDefault }, "Omni");
  contents.emit("will-attach-webview", { preventDefault });
  expect(preventDefault).toHaveBeenCalledTimes(3);
  parent.emit("closed");
  expect(child.isDestroyed()).toBe(true);
  expect(isolated.clearData).toHaveBeenCalledOnce();
});

test("reopening after close starts a fresh partition", async () => {
  const { parent, child } = fixture();
  await openM8venDirectory(parent, "");
  child.destroy();
  const next = fixture();
  await openM8venDirectory(parent, "test");
  expect(next.child.loadURL).toHaveBeenCalledWith("https://m8ven.ai/verified?search=test");
  expect(electron.partition.mock.calls[1]![0]).not.toBe(electron.partition.mock.calls[0]![0]);
});

test("blocks foreign navigation, frames and redirects, including lookalikes and opaque URLs", async () => {
  const { parent, contents, isolated, child } = fixture();
  await openM8venDirectory(parent, "");
  const request = isolated.webRequest.onBeforeRequest.mock.calls[0]![1];
  const result = vi.fn();
  for (const url of ["https://m8ven.ai/tool/abc", "https://m8ven.ai.invalid/", "https://u@m8ven.ai/",
    "https://m8ven.ai:444/", "http://m8ven.ai/", "blob:https://m8ven.ai/abc", "file:///a", "not a URL"]) {
    const block = url !== "https://m8ven.ai/tool/abc";
    for (const event of ["will-navigate", "will-frame-navigate", "will-redirect"]) {
      const preventDefault = vi.fn();
      contents.emit(event, { url, preventDefault });
      expect(preventDefault).toHaveBeenCalledTimes(block ? 1 : 0);
    }
    for (const resourceType of ["mainFrame", "subFrame"]) {
      request({ url, resourceType }, result);
      expect(result).toHaveBeenLastCalledWith({ cancel: block });
    }
  }
  request({ url: "https://cdn.example/icon.png", resourceType: "image" }, result);
  expect(result).toHaveBeenLastCalledWith({ cancel: false });
  request({ url: "http://cdn.example/icon.png", resourceType: "image" }, result);
  expect(result).toHaveBeenLastCalledWith({ cancel: true });
  child.destroy();
  request({ url: "https://m8ven.ai/", resourceType: "xhr" }, result);
  expect(result).toHaveBeenLastCalledWith({ cancel: true });
});

test("Back and Forward only traverse directory history", async () => {
  const { parent, contents, navigationHistory } = fixture();
  await openM8venDirectory(parent, "");
  const press = (key: string) => contents.emit("before-input-event", { preventDefault: vi.fn() },
    { type: "keyDown", alt: true, key });
  press("ArrowLeft");
  press("ArrowRight");
  navigationHistory.getEntryAtIndex.mockReturnValue({ url: "https://example.com" });
  press("ArrowLeft");
  expect(navigationHistory.goToOffset.mock.calls).toEqual([[-1], [1]]);
});

test("reports a failed load without leaking search text or keeping a broken child", async () => {
  const { parent, child, isolated } = fixture();
  child.loadURL.mockRejectedValueOnce(new Error("net::ERR_FAILED ?search=private"));
  const failure = openM8venDirectory(parent, "private");
  await expect(failure).rejects.toThrow(/M8ven/);
  await expect(failure).rejects.not.toThrow(/private/);
  expect(child.isDestroyed()).toBe(true);
  expect(isolated.clearData).toHaveBeenCalledOnce();
  expect(parent.listenerCount("closed")).toBe(0);
});

test("an interrupted request cannot close a newer search", async () => {
  const { parent, child } = fixture();
  child.loadURL.mockRejectedValueOnce(new Error("net::ERR_ABORTED"));
  await Promise.all([openM8venDirectory(parent, "one"), openM8venDirectory(parent, "two")]);
  expect(child.show).toHaveBeenCalledOnce();
  expect(child.isDestroyed()).toBe(false);
});
