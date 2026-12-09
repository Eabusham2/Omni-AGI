import type { LinkedObsidianVaultStatus } from "../../shared/userProfile";
import { useWorkspacePresentation } from "./WorkspaceDomScope";
import type { LinkedVaultApi } from "./linkedVaultControls";
import { VaultProviderControls } from "./VaultProviderControls";
import { useLinkedVaultStatus } from "./useLinkedVaultStatus";

/** Global connection/learning settings, never a per-brain access checkbox. */
export function LinkedVaultControlsView({ status, loading = false, busy = false, error = "", disabled = false,
  onLink, onUnlink, onAutoSync }: {
  status?: LinkedObsidianVaultStatus; loading?: boolean; busy?: boolean; error?: string; disabled?: boolean;
  onLink(): void; onUnlink(): void; onAutoSync?(enabled: boolean): void;
}) {
  return <section className="onboarding-profile__notice" aria-label="Linked Obsidian vault">
    <strong>{status?.linked ? `Linked vault · ${status.vaultName ?? "Obsidian"}` : "Link an Obsidian vault"}</strong>
    <p>Keep a live connection to saved notes without copying them into this form.</p>
    <div className="onboarding-profile__actions">
      <button type="button" className="button button--ghost" disabled={disabled || busy || loading}
        onClick={onLink}>{busy ? "Updating vault…" : status?.linked ? "Change linked vault…" : "Link Obsidian vault…"}</button>
      {status?.linked ? <button type="button" className="button button--ghost" disabled={disabled || busy || loading}
        title="Disconnect the vault without deleting its original files"
        onClick={onUnlink}>Unlink vault</button> : null}
    </div>
    {status?.linked ? <label className="toggle-row">
      <span><strong>Auto-sync</strong></span>
      <input type="checkbox" checked={status.autoSync === true} disabled={disabled || busy || loading || !onAutoSync}
        title="Automatically learn saved note changes" onChange={event => onAutoSync?.(event.target.checked)} />
      <i aria-hidden="true"><b /></i>
    </label> : null}
    {loading && !status ? <p role="status">Checking vault link…</p> : null}
    {error ? <p className="onboarding-profile__message" role="alert">{error}</p> : null}
  </section>;
}

/** Separate from snapshot Import: linking/sync never alters the profile draft. */
export function LinkedVaultControls({ api, disabled = false, onInteract }: {
  api?: LinkedVaultApi; disabled?: boolean; onInteract?(): void;
}) {
  const presentation = useWorkspacePresentation();
  const { controller, state } = useLinkedVaultStatus(api, undefined, presentation.visible && presentation.focused);
  if (!api?.vaultStatus || !api.linkObsidianVault || !api.unlinkObsidianVault) return null;
  return <><LinkedVaultControlsView status={state.status} loading={state.loading} busy={state.busy} error={state.error} disabled={disabled}
    onLink={() => { onInteract?.(); void controller.link(); }} onUnlink={() => { onInteract?.(); void controller.unlink(); }}
    onAutoSync={api.setVaultAutoSync ? enabled => { onInteract?.(); void controller.setAutoSync(enabled); } : undefined} />
    {state.status?.linked && api.runVaultProvider ? <VaultProviderControls key={state.status.vaultName} run={api.runVaultProvider} disabled={disabled || state.busy} /> : null}</>;
}

export function LinkedVaultAccessView({ status, busy = false, error = "", onChange }: {
  status?: LinkedObsidianVaultStatus; busy?: boolean; error?: string; onChange(enabled: boolean): void;
}) {
  if (!status?.linked || !status.eligible) return null;
  return <section className="surface" aria-label="Linked vault access">
    <label className="toggle-row">
      <span><strong>Live vault access{status.vaultName ? ` · ${status.vaultName}` : ""}</strong></span>
      <input type="checkbox" checked={status.enabled} disabled={busy} title="Read and edit saved notes using normal tool permissions"
        onChange={event => onChange(event.target.checked)} />
      <i aria-hidden="true"><b /></i>
    </label>
    {error || status.error ? <p className="resource-settings-note" role="alert">{error || status.error}</p> : null}
  </section>;
}

/** Only personalized, locally linked brains expose this optional access switch. */
export function LinkedVaultAccess({ brainId, personalized, api, disabled = false }: {
  brainId: string; personalized: boolean; api?: LinkedVaultApi; disabled?: boolean;
}) {
  const presentation = useWorkspacePresentation();
  const { controller, state } = useLinkedVaultStatus(api, brainId,
    personalized && presentation.visible && presentation.focused);
  if (!personalized || !api?.vaultStatus || !api.setVaultAccess) return null;
  if (!state.status && state.error) return <p className="resource-settings-note" role="alert">{state.error}</p>;
  return <LinkedVaultAccessView status={state.status} busy={disabled || state.busy || state.loading} error={state.error}
    onChange={enabled => { if (!disabled) void controller.setEnabled(enabled); }} />;
}
