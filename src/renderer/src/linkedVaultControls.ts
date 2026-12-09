import type { LinkedObsidianVaultStatus, UserProfileApi } from "../../shared/userProfile";
import { conciseUiMessage } from "./uiPresentation";

export type LinkedVaultApi = Pick<UserProfileApi, "runVaultProvider" | "vaultStatus" | "linkObsidianVault" | "unlinkObsidianVault" | "setVaultAccess" | "setVaultAutoSync">;
export interface LinkedVaultControlState { status?: LinkedObsidianVaultStatus; loading: boolean; busy: boolean; error: string }
export const LINKED_VAULT_CHANGED_EVENT = "omni:linked-vault-changed";

/** Presentation state only. Main owns the link, global sync and per-brain access. */
export class LinkedVaultController {
  private state: LinkedVaultControlState = { loading: false, busy: false, error: "" };
  private listeners = new Set<() => void>();
  private read?: Promise<void>;
  private refreshAfterMutation = false;
  private sequence = 0;
  constructor(private readonly api: LinkedVaultApi | undefined, readonly brainId?: string,
    private readonly changed: () => void = () => {}) {}
  getSnapshot = (): LinkedVaultControlState => this.state;
  subscribe = (listener: () => void): (() => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; };
  private update(value: Partial<LinkedVaultControlState>): void {
    this.state = { ...this.state, ...value };
    for (const listener of this.listeners) listener();
  }
  refresh = (): Promise<void> => {
    if (!this.api?.vaultStatus) return Promise.resolve();
    if (this.state.busy) { this.refreshAfterMutation = true; return Promise.resolve(); }
    if (this.read) return this.read;
    const sequence = ++this.sequence;
    this.update({ loading: true });
    const operation = Promise.resolve().then(() => this.api!.vaultStatus!(this.brainId)).then(status => {
      if (sequence === this.sequence) this.update({ status, error: status.error ?? "" });
    }).catch(error => {
      if (sequence === this.sequence) this.update({ status: undefined, error: conciseUiMessage(error, "The linked vault could not be checked.") });
    }).finally(() => {
      if (sequence === this.sequence) this.update({ loading: false });
      if (this.read === operation) this.read = undefined;
    });
    this.read = operation;
    return operation;
  };
  private async mutate(operation: () => Promise<LinkedObsidianVaultStatus | undefined>): Promise<void> {
    if (this.state.busy) return;
    this.sequence += 1;
    this.read = undefined; // A pre-mutation status cannot satisfy later invalidation.
    this.update({ busy: true, loading: false, error: "" });
    try {
      const status = await operation();
      if (status) { this.update({ status, error: status.error ?? "" }); this.changed(); }
    } catch (error) {
      this.update({ error: conciseUiMessage(error, "The vault setting could not be changed. Try again.") });
    } finally {
      this.update({ busy: false });
      if (this.refreshAfterMutation) { this.refreshAfterMutation = false; void this.refresh(); }
    }
  }
  link = (): Promise<void> => this.mutate(async () => {
    if (!this.api?.linkObsidianVault || this.brainId !== undefined) throw new Error("Vault linking requires the current About you controls.");
    const outcome = await this.api.linkObsidianVault();
    if (outcome.kind === "failed") throw new Error(outcome.message);
    return outcome.kind === "linked" ? outcome.status : undefined;
  });
  unlink = (): Promise<void> => this.mutate(async () => {
    if (!this.api?.unlinkObsidianVault || this.brainId !== undefined) throw new Error("Vault unlinking requires the current About you controls.");
    return this.api.unlinkObsidianVault();
  });
  setAutoSync = (enabled: boolean): Promise<void> => this.mutate(async () => {
    if (!this.api?.setVaultAutoSync || this.brainId !== undefined || !this.state.status?.linked)
      throw new Error("Auto-sync requires a linked vault in About you.");
    return this.api.setVaultAutoSync({ enabled });
  });
  setEnabled = (enabled: boolean): Promise<void> => this.mutate(async () => {
    if (!this.api?.setVaultAccess || !this.brainId || !this.state.status?.linked || !this.state.status.eligible)
      throw new Error("This personalized brain needs a linked vault before enabling access.");
    return this.api.setVaultAccess({ brainId: this.brainId, enabled });
  });
}
