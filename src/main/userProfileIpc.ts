import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { randomUUID } from "node:crypto";
import { IPC } from "../shared/ipc";
import type { UserProfileService } from "./userProfileService";
import { profileRecord, type UserProfileVaultImport, type UserProfileVaultImportOutcome, type UserProfileResourceCheckOutcome, type LinkedObsidianVaultOutcome, type UserProfileAiExportImport, type UserProfileAiExportImportOutcome } from "../shared/userProfile";
import { ObsidianVaultImportError } from "./obsidianVaultImport";
import { AiInterfaceExportImportError } from "./aiInterfaceExportImport";
import { USER_PROFILE_RESOURCE_MESSAGE } from "./userProfileResources";
import { UserProfileAttachmentError } from "./userProfileAttachments";
import type { BrainPersonalizationService } from "./brainPersonalizationService";
import type { LinkedObsidianVaultService } from "./linkedObsidianVault";

export function registerUserProfileIpc(deps: {
  ipc: Pick<IpcMain, "handle" | "removeHandler">;
  requireTrustedSender(event: IpcMainInvokeEvent): void;
  service: Pick<UserProfileService, "get" | "save" | "clear">;
  selectObsidianVault?(): Promise<UserProfileVaultImport | null>;
  selectAiExports?(): Promise<UserProfileAiExportImport | null>;
  selectPersonalMaterial?(selection: "files" | "folders", event: IpcMainInvokeEvent, signal: AbortSignal): Promise<{
    attachments: import("../shared/userProfile").UserProfileAttachment[]; skippedFileCount: number;
  } | null>;
  discardPersonalMaterial?(request: { ids: string[] }): Promise<void>;
  checkResources?(textUnits: number): Promise<void>;
  personalization?: Pick<BrainPersonalizationService, "check" | "start">;
  linkedVault?: Pick<LinkedObsidianVaultService, "status" | "link" | "unlink" | "setEnabled" | "setAutoSync">;
  selectLinkedVault?(): Promise<string | null>;
  vaultProviderRoot?: Pick<LinkedObsidianVaultService,"withProviderRoot">;
  confirmVaultProvider?(event: IpcMainInvokeEvent, details: string): Promise<boolean>;
}): () => void {
  const pendingImports = new Map<number, Promise<UserProfileVaultImportOutcome>>();
  const pendingAiImports = new Map<number, Promise<UserProfileAiExportImportOutcome>>();
  const pendingMaterialImports = new Map<number, { selection: "files" | "folders"; requestId: string; controller: AbortController; operation: Promise<unknown> }>();
  deps.ipc.handle(IPC.userProfile.get, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length) throw new Error("Profile read takes no arguments.");
    return deps.service.get();
  });
  deps.ipc.handle(IPC.userProfile.save, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Profile save requires one request.");
    return deps.service.save(args[0]);
  });
  deps.ipc.handle(IPC.userProfile.clear, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Profile clear requires one revision-bound request.");
    return deps.service.clear(args[0]);
  });
  deps.ipc.handle(IPC.userProfile.importObsidianVault, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length) throw new Error("Vault import takes no path or arguments; use the native folder picker.");
    if (!deps.selectObsidianVault) return { kind: "failed", message: "Vault import requires the current desktop app." } satisfies UserProfileVaultImportOutcome;
    const sender = event.sender.id;
    const current = pendingImports.get(sender);
    if (current) return current;
    const operation = (async (): Promise<UserProfileVaultImportOutcome> => {
      try {
        const result = await deps.selectObsidianVault!();
        deps.requireTrustedSender(event);
        return result === null ? { kind: "cancelled" } : { ...result, kind: "imported" };
      } catch (error) {
        return { kind: "failed", message: error instanceof ObsidianVaultImportError ? error.message
          : "The vault could not be imported. Your existing notes and saved profile are unchanged." };
      }
    })();
    pendingImports.set(sender, operation);
    void operation.finally(() => { if (pendingImports.get(sender) === operation) pendingImports.delete(sender); });
    return operation;
  });
  deps.ipc.handle(IPC.userProfile.importAiExports, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length) throw new Error("AI export import takes no path or arguments; use the native file picker.");
    if (!deps.selectAiExports) return { kind: "failed", message: "AI export import requires the current desktop app." } satisfies UserProfileAiExportImportOutcome;
    const sender = event.sender.id, current = pendingAiImports.get(sender);
    if (current) return current;
    const operation = (async (): Promise<UserProfileAiExportImportOutcome> => {
      try {
        const result = await deps.selectAiExports!();
        deps.requireTrustedSender(event);
        return result === null ? { kind: "cancelled" } : { ...result, kind: "imported" };
      } catch (error) {
        return { kind: "failed", message: error instanceof AiInterfaceExportImportError ? error.message
          : "The AI exports could not be imported. Your existing draft and saved profile are unchanged." };
      }
    })();
    pendingAiImports.set(sender, operation);
    void operation.finally(() => { if (pendingAiImports.get(sender) === operation) pendingAiImports.delete(sender); });
    return operation;
  });
  deps.ipc.handle(IPC.userProfile.attachPersonalMaterial, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Personal attachments require one native picker selection.");
    const request = profileRecord(args[0], ["selection", "requestId"], "Personal attachment selection");
    if (request.selection !== "files" && request.selection !== "folders") throw new Error("Choose files or folders to attach.");
    if (request.requestId !== undefined && (typeof request.requestId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(request.requestId)))
      throw new Error("Personal attachments require a valid picker request identity.");
    if (!deps.selectPersonalMaterial) return { kind: "failed", message: "Personal attachments require the current desktop app." };
    const selection: "files" | "folders" = request.selection;
    const sender = event.sender.id, pending = pendingMaterialImports.get(sender);
    if (pending) return pending.selection === selection && (request.requestId === undefined || pending.requestId === request.requestId) ? pending.operation
      : { kind: "failed", message: "Finish the open personal-file picker first." };
    const controller = new AbortController(), requestId = request.requestId as string | undefined ?? randomUUID();
    const operation = (async () => {
      let stagedIds: string[] = [];
      try {
        const result = await deps.selectPersonalMaterial!(selection, event, controller.signal);
        if (result === null) return { kind: "cancelled" };
        stagedIds = result.attachments.map(item => item.id);
        controller.signal.throwIfAborted();
        deps.requireTrustedSender(event);
        return { ...result, kind: "attached" };
      } catch (error) {
        if (stagedIds.length) await deps.discardPersonalMaterial?.({ ids: stagedIds }).catch(() => undefined);
        if (controller.signal.aborted) return { kind: "cancelled" };
        return { kind: "failed", message: error instanceof UserProfileAttachmentError ? error.message
          : error instanceof Error && error.message === USER_PROFILE_RESOURCE_MESSAGE ? USER_PROFILE_RESOURCE_MESSAGE
          : "Could not attach these items. Your draft and saved profile are unchanged. Check available RAM/storage and retry." };
      }
    })();
    const entry = { selection, requestId, controller, operation }; pendingMaterialImports.set(sender, entry);
    void operation.finally(() => { if (pendingMaterialImports.get(sender) === entry) pendingMaterialImports.delete(sender); });
    return operation;
  });
  deps.ipc.handle(IPC.userProfile.cancelPersonalMaterial, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Cancelling a picker requires its exact request.");
    const request = profileRecord(args[0], ["requestId"], "Personal picker cancellation");
    if (typeof request.requestId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(request.requestId)) throw new Error("Invalid personal picker identity.");
    const current = pendingMaterialImports.get(event.sender.id);
    if (current?.requestId === request.requestId) current.controller.abort(new Error("Personal attachment selection cancelled."));
  });
  deps.ipc.handle(IPC.userProfile.discardPersonalMaterial, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Discarding staged personal attachments requires one request.");
    const request = profileRecord(args[0], ["ids"], "Staged personal attachments");
    if (!Array.isArray(request.ids) || request.ids.some(id => typeof id !== "string")) throw new Error("Choose valid staged attachment IDs.");
    if (!deps.discardPersonalMaterial) throw new Error("Staged attachment cleanup requires the current desktop app.");
    return deps.discardPersonalMaterial({ ids: request.ids });
  });
  deps.ipc.handle(IPC.userProfile.checkResources, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Profile resource check requires one text-size estimate.");
    const input = profileRecord(args[0], ["textUnits"], "Profile resource check");
    if (typeof input.textUnits !== "number" || !Number.isSafeInteger(input.textUnits) || input.textUnits < 0)
      throw new Error("Profile resource check needs a measured nonnegative text size.");
    return (async (): Promise<UserProfileResourceCheckOutcome> => {
      if (!deps.checkResources) return { allowed: false, message: USER_PROFILE_RESOURCE_MESSAGE };
      try {
        await deps.checkResources(input.textUnits as number);
        deps.requireTrustedSender(event);
        return { allowed: true };
      } catch { return { allowed: false, message: USER_PROFILE_RESOURCE_MESSAGE }; }
    })();
  });
  const brainId = (args: unknown[]): string => {
    if (args.length !== 1 || typeof args[0] !== "string" || !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(args[0]))
      throw new Error("Personalization requires one valid brain identity.");
    return args[0];
  };
  deps.ipc.handle(IPC.userProfile.checkPersonalization, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    const id = brainId(args);
    if (!deps.personalization) throw new Error("Personalization requires the current desktop app.");
    return deps.personalization.check(id);
  });
  deps.ipc.handle(IPC.userProfile.personalize, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    const id = brainId(args);
    if (!deps.personalization) throw new Error("Personalization requires the current desktop app.");
    return deps.personalization.start(id);
  });
  const vault = () => {
    if (!deps.linkedVault) throw new Error("Linked vaults require the current desktop app.");
    return deps.linkedVault;
  };
  deps.ipc.handle(IPC.userProfile.vaultStatus, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    const id = args.length ? brainId(args) : undefined;
    return vault().status(id);
  });
  let providerBusy = false;
  deps.ipc.handle(IPC.vaultProvider.run, async (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1 || !deps.vaultProviderRoot || !deps.confirmVaultProvider) throw new Error("Vault providers require desktop settings.");
    if (providerBusy) throw new Error("Finish the current vault operation first.");
    providerBusy = true;
    try {
      const { readProviderRequest, runVaultProvider } = await import("./vaultProviders");
      const req = readProviderRequest(args[0]);
      return await deps.vaultProviderRoot.withProviderRoot((root, guard) => runVaultProvider(root, req, async () => {
        deps.requireTrustedSender(event); await guard();
      }, detail => deps.confirmVaultProvider!(event, detail)));
    } finally { providerBusy = false; }
  });
  let pendingLink: Promise<LinkedObsidianVaultOutcome> | undefined;
  deps.ipc.handle(IPC.userProfile.linkObsidianVault, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length) throw new Error("Vault linking takes no path or arguments; use the native folder picker.");
    vault();
    if (!deps.selectLinkedVault) throw new Error("Vault linking requires the native folder picker.");
    if (pendingLink) return pendingLink;
    const operation = (async (): Promise<LinkedObsidianVaultOutcome> => {
      try {
        const path = await deps.selectLinkedVault!();
        deps.requireTrustedSender(event);
        if (path === null) return { kind: "cancelled" };
        const status = await vault().link(path);
        deps.requireTrustedSender(event);
        return { kind: "linked", status };
      } catch { return { kind: "failed", message: "The vault could not be linked. Choose a real local folder and try again." }; }
    })();
    pendingLink = operation;
    void operation.finally(() => { if (pendingLink === operation) pendingLink = undefined; });
    return operation;
  });
  deps.ipc.handle(IPC.userProfile.unlinkObsidianVault, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length) throw new Error("Unlinking a vault takes no arguments.");
    return vault().unlink();
  });
  deps.ipc.handle(IPC.userProfile.setVaultAccess, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Vault access requires one request.");
    const request = profileRecord(args[0], ["brainId", "enabled"], "Vault access");
    const id = brainId([request.brainId]);
    if (typeof request.enabled !== "boolean") throw new Error("Vault access requires an enabled checkbox value.");
    return vault().setEnabled(id, request.enabled);
  });
  deps.ipc.handle(IPC.userProfile.setVaultAutoSync, (event, ...args: unknown[]) => {
    deps.requireTrustedSender(event);
    if (args.length !== 1) throw new Error("Vault auto-sync requires one checkbox request.");
    const request = profileRecord(args[0], ["enabled"], "Vault auto-sync");
    if (typeof request.enabled !== "boolean") throw new Error("Vault auto-sync requires a checkbox value.");
    return vault().setAutoSync(request.enabled);
  });
  return () => {
    for (const pending of pendingMaterialImports.values()) pending.controller.abort(new Error("Profile attachment connection closed."));
    deps.ipc.removeHandler(IPC.vaultProvider.run);
    for (const channel of Object.values(IPC.userProfile)) deps.ipc.removeHandler(channel);
  };
}
