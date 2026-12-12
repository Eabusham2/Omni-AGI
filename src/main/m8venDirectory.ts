import { randomUUID } from "node:crypto";
import { BrowserWindow, session } from "electron";

const origin = "https://m8ven.ai";
const directories = new WeakMap<BrowserWindow, { window: BrowserWindow; request: number }>();

function allowed(url: string, frame = true): boolean {
  try {
    const target = new URL(url);
    return target.protocol === "https:" && !target.username && !target.password && (!frame || target.origin === origin);
  } catch { return false; }
}

function createDirectory(parent: BrowserWindow) {
  const isolated = session.fromPartition(`omni-m8ven-${randomUUID()}`, { cache: false });
  isolated.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
  isolated.setPermissionCheckHandler(() => false);
  isolated.setDevicePermissionHandler(() => false);
  isolated.setDisplayMediaRequestHandler((_request, callback) => callback({}));
  isolated.on("will-download", event => event.preventDefault());
  // The site serves assets from other HTTPS origins, but no foreign documents.
  let active = true;
  isolated.webRequest.onBeforeRequest({ urls: ["<all_urls>"] }, ({ url, resourceType }, callback) => {
    callback({ cancel: !active || !allowed(url, resourceType === "mainFrame" || resourceType === "subFrame") });
  });

  const window = new BrowserWindow({
    parent, width: 1100, height: 800, show: false, autoHideMenuBar: true,
    title: "M8ven MCP directory — m8ven.ai",
    webPreferences: {
      session: isolated, sandbox: true, contextIsolation: true, webSecurity: true, devTools: false,
      nodeIntegration: false, nodeIntegrationInWorker: false, nodeIntegrationInSubFrames: false,
      webviewTag: false, navigateOnDragDrop: false, allowRunningInsecureContent: false,
      disableDialogs: true, spellcheck: false
    }
  });
  const close = () => { if (!window.isDestroyed()) window.destroy(); };
  parent.once("closed", close);
  window.once("closed", () => {
    active = false;
    parent.removeListener("closed", close);
    directories.delete(parent);
    void isolated.clearData().catch(() => undefined);
  });
  window.on("page-title-updated", event => event.preventDefault());
  const contents = window.webContents;
  contents.setWindowOpenHandler(() => ({ action: "deny" }));
  contents.on("will-attach-webview", event => event.preventDefault());
  contents.on("will-prevent-unload", event => event.preventDefault());
  const guard = (event: { url: string; preventDefault(): void }) => { if (!allowed(event.url)) event.preventDefault(); };
  contents.on("will-navigate", guard);
  contents.on("will-frame-navigate", guard);
  contents.on("will-redirect", guard);

  const move = (event: Electron.Event, offset: number) => {
    event.preventDefault();
    const history = contents.navigationHistory;
    if (history.canGoToOffset(offset) && allowed(history.getEntryAtIndex(history.getActiveIndex() + offset).url))
      history.goToOffset(offset);
  };
  window.on("app-command", (event, command) => {
    if (command === "browser-backward") move(event, -1);
    if (command === "browser-forward") move(event, 1);
  });
  contents.on("before-input-event", (event, input) => {
    if (input.type !== "keyDown" || input.shift || input.control) return;
    if (input.alt && input.key === "ArrowLeft" || input.meta && input.key === "[") move(event, -1);
    if (input.alt && input.key === "ArrowRight" || input.meta && input.key === "]") move(event, 1);
  });
  const directory = { window, request: 0 };
  directories.set(parent, directory);
  return directory;
}

/** Only called for an explicit Studio user action. No page data returns to Studio. */
export async function openM8venDirectory(parent: BrowserWindow, query: string): Promise<void> {
  if (parent.isDestroyed()) throw new Error("Open Studio before browsing the M8ven directory.");
  if (typeof query !== "string") throw new Error("M8ven search requires text.");
  const url = new URL("/verified", origin);
  const search = query.trim().slice(0, 100);
  if (search) url.searchParams.set("search", search);
  const directory = directories.get(parent) ?? createDirectory(parent);
  const { window } = directory;
  const request = ++directory.request;
  try {
    await window.loadURL(url.href);
    if (!window.isDestroyed() && request === directory.request) window.show();
  } catch {
    // The user can close this window or start a newer search during loading.
    if (window.isDestroyed() || request !== directory.request) return;
    window.destroy();
    throw new Error("Could not load the M8ven directory. Check your connection and try again.");
  }
}
