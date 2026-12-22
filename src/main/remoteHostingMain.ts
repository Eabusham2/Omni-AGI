import { hostname } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { app, BrowserWindow, dialog, ipcMain, safeStorage, shell, type IpcMainInvokeEvent, type OpenDialogOptions, type SaveDialogOptions, type MessageBoxOptions } from "electron";
import { ensureRagFolder, searchRagFolder } from "./ragFolder";
import packageMetadata from "../../package.json";
import { checkedModalRequest, modalRunner, startModalHost, stopModalHost } from "./modalHost";
import { IPC } from "../shared/ipc";
import { REMOTE_HOST_CAPABILITIES, REMOTE_HOST_HISTORY_OPT_OUT } from "../shared/remoteHosting";
import type { RemoteHostOpenRequest, RemoteHostSaveRequest } from "../shared/remoteHosting";
import { RemoteHostClient } from "./remoteHostClient";
import { RemoteHostProfiles } from "./remoteHostProfiles";
import { RemoteHostGateway, currentRemoteHostOutputInvocation } from "./remoteHostGateway";
import { createRemoteHostFileBridge } from "./remoteHostFileBridge";
import { createRemoteHostWindow } from "./remoteHostWindow";
import { RemoteHostingService } from "./remoteHostingService";
import type { RemoteHostProtocolRegistry, RemoteHostRegistry } from "./remoteHostRegistry";
import { requireStudioIpcSender } from "./studioIpcTrust";

export async function initializeRemoteHosting(options: {
  deviceRoot: string;
  appVersion: string;
  preloadPath: string;
  rendererFile: string;
  rendererUrl?: string;
  mainWindow(): BrowserWindow | undefined;
  requireTrustedSender(event: IpcMainInvokeEvent): void;
  server?: { port: number; token: string };
  registry: RemoteHostRegistry;
  protocols: RemoteHostProtocolRegistry;
  prepareCopy(brainId: string): Promise<{ path: string; cleanup(): Promise<void> }>;
}): Promise<{ service: RemoteHostingService; gateway?: RemoteHostGateway; holdAdmissions(): () => void; close(): Promise<void>; dispose(): void }> {
  let admissionHolds = 0;
  const requireAdmission = (): void => { if (admissionHolds) throw new Error("Studio is reaching its saved shutdown boundary. No new hosting operation was started."); };
  const canEncrypt = () => safeStorage.isEncryptionAvailable() && (process.platform !== "linux" || safeStorage.getSelectedStorageBackend() !== "basic_text");
  const profiles = new RemoteHostProfiles({ directory: join(options.deviceRoot, "remote-hosts"), crypto: {
    available: canEncrypt,
    encrypt: value => safeStorage.encryptString(value), decrypt: value => safeStorage.decryptString(value)
  } });
  const windows = new Map<object, BrowserWindow>();
  const service = new RemoteHostingService({ profiles,
    createClient: (profile, importBundle) => {
      let client: RemoteHostClient;
      client = new RemoteHostClient({ endpoint: profile.endpoint, token: profile.token,
      fileBridge: createRemoteHostFileBridge({
        open: input => {
          const owner = windows.get(client) ?? options.mainWindow();
          return owner ? dialog.showOpenDialog(owner, input as OpenDialogOptions) : dialog.showOpenDialog(input as OpenDialogOptions);
        },
        save: input => {
          const owner = windows.get(client) ?? options.mainWindow();
          return owner ? dialog.showSaveDialog(owner, input as SaveDialogOptions) : dialog.showSaveDialog(input as SaveDialogOptions);
        },
        message: input => {
          const owner = windows.get(client) ?? options.mainWindow();
          const settings = { ...input, message: typeof input.message === "string" ? input.message : "The hosting server requests confirmation." } as MessageBoxOptions;
          return owner ? dialog.showMessageBox(owner, settings) : dialog.showMessageBox(settings);
        }
      }, { importBundle }) });
      return client;
    },
    createView: async (profile, context, client) => {
      const view = await createRemoteHostWindow({ profile, context, client, preloadPath: options.preloadPath,
        rendererFile: options.rendererFile, rendererUrl: options.rendererUrl });
      windows.set(client, view.window);
      view.onClosed(() => { if (windows.get(client) === view.window) windows.delete(client); });
      return view;
    }, prepareCopy: options.prepareCopy });
  const trusted = (event: IpcMainInvokeEvent): void => {
    if (!service.owns(event.sender.id)) { options.requireTrustedSender(event); return; }
    requireStudioIpcSender({ senderId: event.sender.id, trustedSenderId: event.sender.id, senderFrame: event.senderFrame,
      mainFrame: event.sender.mainFrame, frameUrl: event.senderFrame?.url,
      rendererUrl: options.rendererUrl ?? pathToFileURL(options.rendererFile).href });
  };
  const channels: string[] = [];
  const handle = (channel: string, listener: (event: IpcMainInvokeEvent, ...args: any[]) => unknown): void => {
    ipcMain.handle(channel, (event, ...args) => { trusted(event); return listener(event, ...args); }); channels.push(channel);
  };
  handle(IPC.remoteHosting.context, event => service.context(event.sender.id));
  // Trusted desktop views only. No RAG directory or file access through host RPC.
  if (!options.server) {
    handle(IPC.rag.openFolder, async () => {
      requireAdmission();
      const error = await shell.openPath(await ensureRagFolder(options.deviceRoot));
      if (error) throw new Error("Could not open the RAG folder.");
    });
    handle(IPC.rag.searchFolder, (_event, query: string) => {
      requireAdmission();
      if (typeof query !== "string" || !query.trim() || query.length > 4000) throw new Error("Enter 1–4,000 search characters.");
      return searchRagFolder(options.deviceRoot, query);
    });
  }
  const runModal = modalRunner(app.isPackaged ? join(process.resourcesPath, "tools", "modal-host.py")
    : join(app.getAppPath(), "scripts", "modal-host.py"), packageMetadata.name, options.appVersion);
  const localOwner = (event: IpcMainInvokeEvent) => {
    requireAdmission();
    const owner = options.mainWindow();
    if (options.server || !owner || owner.isDestroyed() || event.sender !== owner.webContents || service.owns(event.sender.id))
      throw new Error("Modal sessions are managed from the local desktop only.");
    return owner;
  };
  let launching = false;
  handle(IPC.remoteHosting.startModal, async (event, value) => {
    const owner = localOwner(event), request = checkedModalRequest(value);
    if (launching || !canEncrypt()) throw new Error("Wait for launch to finish and unlock secure credential storage.");
    launching = true;
    try {
      const selected = await dialog.showOpenDialog(owner, { title: `Choose ${packageMetadata.build.productName} ${options.appVersion} Linux amd64 package`,
        properties: ["openFile"], filters: [{ name: "Linux amd64 package", extensions: ["deb"] }] });
      const path = selected.filePaths[0];
      if (selected.canceled || !path) return null;
      const answer = await dialog.showMessageBox(owner, { type: "warning", buttons: ["Cancel", "Start paid session"],
        defaultId: 0, cancelId: 0, message: `Start a Modal ${request.gpu} for up to ${request.minutes} minutes?`,
        detail: `Uses your Modal account with 2 CPU cores and ${request.ram} GiB RAM. Only this package will be uploaded now:\n${path}\n\nUse a trusted package. Billing continues after closing the window. Export changes before stopping or expiry; session storage is temporary.` });
      if (answer.response !== 1) return null;
      localOwner(event);
      return await startModalHost(request, path, runModal, profile => service.save(profile));
    } finally { launching = false; }
  });
  handle(IPC.remoteHosting.stopModal, async (event, id: string, expectedRevision: number) => {
    const owner = localOwner(event);
    const profile = await profiles.getWithToken(id);
    if (expectedRevision !== profile.revision) throw new Error("Refresh the connection before stopping it.");
    const answer = await dialog.showMessageBox(owner, { type: "warning", buttons: ["Cancel", "Stop and discard remote data"],
      defaultId: 0, cancelId: 0, message: `Stop ${profile.name}?`,
      detail: "This ends the paid session and destroys its temporary storage, including unexported work. Export your brain and close its remote windows first. Local files are unaffected." });
    if (answer.response !== 1) return false;
    localOwner(event);
    await service.stopRental(id, expectedRevision, () => stopModalHost(profile, runModal));
    return true;
  });
  handle(IPC.remoteHosting.list, () => service.list());
  handle(IPC.remoteHosting.save, (_event, request: RemoteHostSaveRequest) => { requireAdmission(); return service.save(request); });
  handle(IPC.remoteHosting.remove, (_event, id: string, revision: number) => { requireAdmission(); return service.remove(id, revision); });
  handle(IPC.remoteHosting.check, (_event, id: string) => { requireAdmission(); return service.check(id); });
  handle(IPC.remoteHosting.open, (event, request: RemoteHostOpenRequest) => { requireAdmission(); return service.open(request, event.sender.id); });
  handle(IPC.remoteHosting.invoke, (event, channel: string, args: unknown[]) => { requireAdmission(); return service.invoke(event.sender.id, channel, args); });
  handle(IPC.remoteHosting.window, (event, channel: string, args: unknown[]) => service.window(event.sender.id, channel, args));

  let gateway: RemoteHostGateway | undefined;
  const restoreDialogs: Array<() => void> = [];
  if (options.server) {
    gateway = new RemoteHostGateway({ token: options.server.token, port: options.server.port,
      temporaryRoot: join(options.deviceRoot, "remote-host-runtime"),
      metadata: { format: "omni-full-host", version: 1, protocolVersion: 1, appVersion: options.appVersion,
        hostName: hostname(), capabilities: [...REMOTE_HOST_CAPABILITIES, REMOTE_HOST_HISTORY_OPT_OUT] },
      invoke: (channel, args) => {
        requireAdmission();
        const window = options.mainWindow();
        if (!window || window.isDestroyed() || window.webContents.isDestroyed()) throw new Error("The host Studio service is not available.");
        const event = { sender: window.webContents, senderFrame: window.webContents.mainFrame } as IpcMainInvokeEvent;
        currentRemoteHostOutputInvocation()?.bindHostDispatch(event, channel, args);
        return options.registry.invoke(event, channel, args);
      },
      protocol: request => options.protocols.response(request) });
    // Only asynchronous dialogs inside the authenticated RPC scope are relayed.
    // Physical/native Studio requests outside that scope use Electron unchanged.
    for (const [method, kind] of [["showOpenDialog", "open"], ["showSaveDialog", "save"], ["showMessageBox", "message"]] as const) {
      const original = dialog[method].bind(dialog);
      (dialog as unknown as Record<string, unknown>)[method] = (...args: unknown[]) => gateway!.hasDialogContext()
        ? gateway!.dialog(kind, args.at(-1) as Record<string, unknown>) : (original as (...args: unknown[]) => unknown)(...args);
      restoreDialogs.push(() => { (dialog as unknown as Record<string, unknown>)[method] = original; });
    }
    try { await gateway.start(); }
    catch (error) { for (const restore of restoreDialogs) restore(); for (const channel of channels) ipcMain.removeHandler(channel); await service.close(); throw error; }
  }
  return { service, gateway,
    holdAdmissions: () => { admissionHolds++; let released = false; return () => { if (!released) { released = true; admissionHolds--; } }; },
    close: async () => { await service.close(); await gateway?.close(); for (const restore of restoreDialogs.splice(0)) restore(); },
    dispose: () => { for (const channel of channels) ipcMain.removeHandler(channel); options.registry.close(); options.protocols.close(); }
  };
}
