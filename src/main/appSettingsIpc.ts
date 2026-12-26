import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { IPC } from "../shared/ipc";
import { checkedAppSettingsSeed, checkedAppSettingsUpdate, type AppSettingsSnapshot } from "../shared/appSettings";
import type { AppSettingsStore } from "./appSettingsStore";

export function registerAppSettingsIpc(deps: {
  ipc: Pick<IpcMain, "handle" | "removeHandler">;
  requireTrustedSender(event: IpcMainInvokeEvent): void;
  service: Pick<AppSettingsStore, "get" | "initializeLegacy" | "update" | "onChanged">;
  broadcast?(snapshot: AppSettingsSnapshot): void;
  cudaStatus?(): string | undefined;
}): () => void {
  if (deps.cudaStatus) deps.ipc.handle(IPC.appSettings.cudaStatus, event => {
    deps.requireTrustedSender(event);
    return deps.cudaStatus!();
  });
  deps.ipc.handle(IPC.appSettings.get, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length) throw new Error("Interface settings inspection takes no arguments.");
    return deps.service.get();
  });
  deps.ipc.handle(IPC.appSettings.initializeLegacy, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Legacy interface migration requires one seed.");
    return deps.service.initializeLegacy(checkedAppSettingsSeed(args[0]), () => deps.requireTrustedSender(event));
  });
  deps.ipc.handle(IPC.appSettings.update, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Interface settings update requires one revision-bound request.");
    return deps.service.update(checkedAppSettingsUpdate(args[0]), () => deps.requireTrustedSender(event));
  });
  const stop = deps.broadcast ? deps.service.onChanged(snapshot => deps.broadcast?.(snapshot)) : undefined;
  return () => {
    if (deps.cudaStatus) deps.ipc.removeHandler(IPC.appSettings.cudaStatus);
    stop?.();
    for (const channel of [IPC.appSettings.get, IPC.appSettings.initializeLegacy, IPC.appSettings.update]) deps.ipc.removeHandler(channel);
  };
}
