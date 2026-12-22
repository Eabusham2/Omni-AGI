import React, { useCallback, useEffect, useRef, useState } from "react";
import { DEFAULT_CONFIG, type ArchitectureChoice, type BrainConfig, type BrainSummary, type HardwareTier, type OmniApi, type ToolPermissionLevel } from "../../shared/types";
import type { FullMergeProgress, FullMergeStartRequest } from "../../shared/fullMerge";
import type { ChatMergeReceipt, ChatMergeReview } from "../../shared/chatWorkspaceControls";
import { DEFAULT_DEVICE_RESOURCE_SETTINGS, type DeviceResourceSettings } from "../../shared/deviceResources";
import { librarySelection } from "./librarySelection";
import { architectureChoiceLabel, brainArchitectureChoice } from "../../shared/brainArchitecture";
import { miniMergeReview, type MiniMergeReview } from "./miniMergeReview";
import "./fullMerge.css";
import "./libraryManagement.css";
import { useWorkspaceDomIds } from "./WorkspaceDomScope";

const TOOLS = [
  ["system.files", "System files"], ["system.shell", "System shell"], ["code.execute", "Code runner"],
  ["rag", "RAG"], ["web.search", "Web search"], ["web.fetch", "Web fetch"], ["browser.automation", "Browser automation"],
  ["device.input", "Device input"], ["modality.imagine", "Imagination"], ["brain.history", "Conversation history"],
  ["agent.fork", "Subagent fork"], ["source.self-modify", "Source evolution"]
] as const;
const PHASE: Record<FullMergeProgress["state"], string> = {
  preparing: "Preparing parent checkpoints", copying: "Copying complete snapshots", assembling: "Connecting native regions",
  verifying: "Verifying saved state", paused: "Paused", complete: "Complete", cancelled: "Stopped — incomplete output removed"
};
const bytes = (value: number): string => value >= 1024 ** 3 ? `${(value / 1024 ** 3).toFixed(2)} GiB`
  : value >= 1024 ** 2 ? `${(value / 1024 ** 2).toFixed(1)} MiB` : `${value.toLocaleString()} bytes`;
const serial = (config: BrainConfig): string => JSON.stringify(config, null, 2);
type SpillSelection = NonNullable<Awaited<ReturnType<OmniApi["catalog"]["selectSpillPools"]>>>;

/** A new draft default, never an override of reviewed/imported user settings. */
export function mergeBestWorkDefault(config: BrainConfig, architecture: ArchitectureChoice, explicit = false): BrainConfig {
  if (explicit || config.bestWorkEnabled === (architecture === "ultra")) return config;
  return { ...config, bestWorkEnabled: architecture === "ultra" };
}

export function fullMergeReviewKey(value: { parentIds: readonly string[]; config: BrainConfig; settingsText: string;
  hardwareTier: HardwareTier; permissions: Record<string, ToolPermissionLevel>; spillSelectionId?: string; contextVersion: number }): string {
  return JSON.stringify(value);
}

export function miniMergeRamSettings(config: Pick<BrainConfig, "systemRamMode" | "systemRamSharePercent">): DeviceResourceSettings {
  const mode = config.systemRamMode;
  // Auto ignores the per-device percentage, but the allocation still needs a valid percentage.
  return { version: 1, allocations: [{ deviceId: "ram:system", enabled: true, mode,
    percent: mode === "manual" ? config.systemRamSharePercent : 65, autoIncrease: true }],
  allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: [] };
}

function isMiniMergeResourceSelection(config: BrainConfig, directories: readonly string[]): boolean {
  const settings = config.deviceResources;
  if (!settings || Object.keys(settings).length !== 5 || settings.version !== 1 || settings.autoIncreaseStorage !== false ||
      settings.allowStorageSpill !== (directories.length > 0) || !Array.isArray(settings.storageDirectories) ||
      settings.storageDirectories.length !== directories.length || directories.some((path, i) => settings.storageDirectories[i] !== path) ||
      !Array.isArray(settings.allocations)) return false;
  if (!settings.allocations.length) return directories.length > 0;
  if (settings.allocations.length !== 1 || (config.systemRamMode !== "manual" && config.systemRamMode !== "auto")) return false;
  const ram = settings.allocations[0], expected = miniMergeRamSettings(config).allocations[0]!;
  return Boolean(ram && Object.keys(ram).length === 5 && ram.deviceId === expected.deviceId && ram.enabled === expected.enabled &&
    ram.autoIncrease === expected.autoIncrease && ram.mode === expected.mode && ram.percent === expected.percent);
}

export function reviewedMergeConfig(value: unknown, miniReview?: MiniMergeReview, spill?: SpillSelection): BrainConfig {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Settings must be a JSON object.");
  const config = value as BrainConfig;
  if (config.nativeArchitecture) throw new Error("Parent neural architecture is preserved; remove the single-stack architecture override.");
  if (config.idleCognition !== false) throw new Error("Start Active mode separately after the new instance is loaded.");
  if (!config.name?.trim() || config.runtime !== "adaptive-core") throw new Error("Choose a name and the native adaptive-core runtime.");
  if (!Number.isSafeInteger(config.workingMemorySlots) || config.workingMemorySlots < 1 ||
    !Number.isSafeInteger(config.contextWindowTokens) || config.contextWindowTokens < 8 ||
    !Number.isSafeInteger(config.memoryResidentItems) || config.memoryResidentItems < 1 || config.memoryResidentItems > config.workingMemorySlots) {
    throw new Error("Review the context and resident working-memory capacities.");
  }
  if (config.systemRamMode === "manual" && (!Number.isFinite(config.systemRamSharePercent) || config.systemRamSharePercent < 30 || config.systemRamSharePercent > 100)) throw new Error("Manual RAM must be 30–100% of the safe pool.");
  if (!Number.isSafeInteger(config.storagePoolBytes) || config.storagePoolBytes < 0 || config.storagePoolMode === "manual" && config.storagePoolBytes === 0) throw new Error("A manual storage pool needs a positive byte size.");
  if (miniReview) {
    if (config.architectureChoice !== "mini" || config.extendedWorkingMemory ||
      !["auto", "manual"].includes(config.workingMemoryMode) || config.memoryOffloadBytes !== 0 || (config.contextOffloadBudgetBytes ?? 0) !== 0 ||
      config.workingMemorySlots !== miniReview.workingMemorySlots || config.contextWindowTokens !== miniReview.contextWindowTokens) {
      throw new Error("Keep the reviewed Mini architecture and saved capacities. The merge itself uses the primary storage pool.");
    }
    const directories = spill?.selectionId ? spill.directories : [];
    if ((config.deviceResources !== undefined || directories.length > 0) && !isMiniMergeResourceSelection(config, directories)) {
      throw new Error("Mini merges allow only the system RAM opt-in and the exact destination drives chosen with the native picker.");
    }
  }
  return { ...config, name: config.name.trim() };
}

export function FullMergeReceipt({ operation, pending, onCommand, onOpen }: {
  operation: FullMergeProgress; pending?: boolean;
  onCommand: (operationId: string, command: "pause" | "resume" | "cancel") => void;
  onOpen?: (id: string) => void;
}) {
  const [confirmDiscard, setConfirmDiscard] = useState(false);
  const active = !["complete", "cancelled", "paused"].includes(operation.state);
  return <article className="full-merge-receipt" aria-label={`Merge ${operation.name ?? "new instance"}`}>
    <div className="full-merge-receipt__heading"><strong>{operation.name ?? "Merged instance"}</strong><span role="status">{PHASE[operation.state]}</span></div>
    <p>{operation.parents.map((parent) => parent.name).join(" + ") || "Selected parent instances"}</p>
    {operation.state === "copying" ? <progress aria-label="Parent snapshot files copied" value={operation.filesCopied} max={Math.max(1, operation.filesDiscovered)} />
      : active ? <progress aria-label={PHASE[operation.state]} /> : null}
    <p className="full-merge-muted">{operation.filesDiscovered > 0
      ? `${operation.filesCopied.toLocaleString()} of ${operation.filesDiscovered.toLocaleString()} snapshot files · ${bytes(operation.copiedBytes)} captured`
      : operation.state === "cancelled" ? "Stopped before copying snapshot files."
        : "Parent inventory has not finished yet."}</p>
    {operation.error && operation.state !== "cancelled" ? <p className="full-merge-error">{operation.error}</p> : null}
    <details><summary>Reviewed settings and receipt</summary>
      <p>Operation: <code>{operation.operationId}</code></p><p>Destination: <code>{operation.targetBrainId}</code></p>
      <p>Parent instances are preserved. Stored history is retained; old approvals and credentials are not inherited.</p>
      {operation.reviewedSettings ? <pre>{serial(operation.reviewedSettings)}</pre> : null}
      {operation.reviewedAccess ? <pre>{JSON.stringify(operation.reviewedAccess, null, 2)}</pre> : null}
    </details>
    <div className="full-merge-actions">
      {active ? <button type="button" className="button" disabled={pending} onClick={() => onCommand(operation.operationId, "pause")}>Pause</button> : null}
      {operation.state === "paused" ? <button type="button" className="button button--primary" disabled={pending} onClick={() => onCommand(operation.operationId, "resume")}>Resume same merge</button> : null}
      {operation.state !== "complete" && operation.state !== "cancelled" ? <button type="button" className="button" disabled={pending} onClick={() => setConfirmDiscard(true)}>Stop &amp; discard…</button> : null}
      {operation.state === "complete" && onOpen ? <button type="button" className="button button--primary" onClick={() => onOpen(operation.targetBrainId)}>Open merged instance</button> : null}
    </div>
    {confirmDiscard && !["complete", "cancelled"].includes(operation.state) ? <div className="full-merge-confirm" role="group" aria-label="Confirm stopping this merge">
      <p>Discard only this incomplete merged output? All parent instances remain unchanged.</p>
      <button type="button" className="button" disabled={pending} onClick={() => { setConfirmDiscard(false); onCommand(operation.operationId, "cancel"); }}>Discard incomplete output</button>
      <button type="button" className="button" onClick={() => setConfirmDiscard(false)}>Keep it</button>
    </div> : null}
  </article>;
}

export function FullMergePanel({ summaries, selectedParentIds = [], open = false, onClose, api, onPublished, onOpen, initialOperations = [], chatReview, onChatReceipt }: {
  summaries: BrainSummary[]; api?: OmniApi; onPublished?: () => void; onOpen?: (id: string) => void;
  selectedParentIds?: readonly string[]; open?: boolean; onClose?: () => void;
  initialOperations?: FullMergeProgress[];
  chatReview?: ChatMergeReview;
  onChatReceipt?: (receipt: ChatMergeReceipt) => void;
}) {
  const domId = useWorkspaceDomIds();
  const parents = selectedParentIds;
  const selected = librarySelection(summaries, new Set(parents));
  const parentArchitecture = brainArchitectureChoice({ architectureChoice: selected.selected[0]?.architectureChoice });
  const mini = parentArchitecture === "mini";
  const [draft, setDraft] = useState(() => ({
    config: chatReview?.config ?? { ...DEFAULT_CONFIG, name: "Merged instance", idleCognition: false },
    explicitBestWork: Boolean(chatReview)
  }));
  const [miniSnapshot, setMiniSnapshot] = useState<{ version: number; review?: MiniMergeReview; error?: string }>();
  const [miniRamIncreaseContext, setMiniRamIncreaseContext] = useState<number>();
  const [miniSpill, setMiniSpill] = useState<{ version: number; selection: SpillSelection }>();
  const miniSpillRequest = useRef(0);
  const parentKey = JSON.stringify(parents), currentParents = useRef(parentKey); currentParents.current = parentKey;
  const reviewContext = useRef({ parentKey, open, api, version: 0 });
  if (reviewContext.current.parentKey !== parentKey || reviewContext.current.open !== open || reviewContext.current.api !== api) {
    // Leaving and returning to the same selection must not revive an earlier approval.
    reviewContext.current = { parentKey, open, api, version: reviewContext.current.version + 1 };
  }
  const contextVersion = reviewContext.current.version;
  const currentMini = mini && miniSnapshot?.version === contextVersion ? miniSnapshot : undefined;
  const miniReview = currentMini?.review;
  const miniRamAutoIncrease = miniRamIncreaseContext === contextVersion;
  const miniPicked = open && miniReview && miniSpill?.version === contextVersion ? miniSpill.selection : undefined;
  const defaults = mergeBestWorkDefault(draft.config, parentArchitecture, draft.explicitBestWork || Boolean(chatReview));
  const { deviceResources: _miniNotInherited, ...miniDefaults } = defaults;
  const config: BrainConfig = !mini ? defaults : { ...miniDefaults, ...(miniReview ? { architectureChoice: "mini" as const,
    workingMemorySlots: miniReview.workingMemorySlots, contextWindowTokens: miniReview.contextWindowTokens,
    memoryResidentItems: Math.min(defaults.memoryResidentItems, miniReview.workingMemorySlots),
    workingMemoryMode: defaults.workingMemoryMode === "manual" ? "manual" as const : "auto" as const,
    extendedWorkingMemory: false, memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0,
    ...(miniRamAutoIncrease || miniPicked ? { deviceResources: {
      ...(miniRamAutoIncrease ? miniMergeRamSettings(miniDefaults) : DEFAULT_DEVICE_RESOURCE_SETTINGS),
      allowStorageSpill: Boolean(miniPicked), storageDirectories: miniPicked?.directories ?? []
    } } : {}) } : {}) };
  const [settingsText, setSettingsText] = useState<{ value: string; miniVersion?: number } | null>(null);
  const json = settingsText && settingsText.miniVersion === (mini ? contextVersion : undefined) ? settingsText.value : serial(config);
  const [tier, setTier] = useState<HardwareTier>(chatReview?.hardwareTier ?? "personal");
  const [permissions, setPermissions] = useState<Record<string, ToolPermissionLevel>>(() => Object.fromEntries(TOOLS.map(([id]) => [id, "off"])));
  const [operations, setOperations] = useState(initialOperations);
  const [creating, setCreating] = useState(false);
  const [loadingSettings, setLoadingSettings] = useState(false);
  const [commands, setCommands] = useState<Set<string>>(() => new Set());
  const [acknowledgedReview, setAcknowledgedReview] = useState("");
  const [error, setError] = useState("");
  const [spillSelection, setSpillSelection] = useState<SpillSelection>();
  const reviewedSpill = mini ? miniPicked : spillSelection;
  const alive = useRef(true), submitted = useRef(false), completed = useRef(new Set<string>()), resuming = useRef(new Set<string>());
  const callback = useRef(onPublished); callback.current = onPublished;
  const chatCallback = useRef(onChatReceipt); chatCallback.current = onChatReceipt;
  const capable = Boolean(api?.brain.startFullMerge && (!chatReview || api.brain.workspaceControls?.confirmMerge));
  const mergeConfig = { ...config, architectureChoice: config.architectureChoice ?? parentArchitecture };
  const mergeTier: HardwareTier = miniReview?.hardwareTier ?? (parentArchitecture === "ultra" ? "ultra-workstation"
    : tier === "ultra-workstation" ? "personal" : tier);
  const selectionError = new Set(parents).size !== parents.length ? "Choose each parent only once."
    : selected.selected.length !== parents.length ? "A selected parent is no longer available. Select the parents again."
      : selected.mergeReason;
  const destinationError = mergeConfig.architectureChoice !== parentArchitecture
    ? `The merged brain must stay ${architectureChoiceLabel(parentArchitecture)}, like its parents.`
    : currentMini?.error ?? (miniReview && !config.storagePoolBytes ? "Set a primary storage reservation for the new Mini brain." : "");
  const canEdit = capable && !selectionError;
  const canMerge = canEdit && !destinationError && (!mini || Boolean(miniReview));
  const reviewKey = fullMergeReviewKey({ parentIds: parents, config: mergeConfig, settingsText: json, hardwareTier: mergeTier,
    permissions, spillSelectionId: reviewedSpill?.selectionId, contextVersion: reviewContext.current.version });
  const reviewed = canMerge && acknowledgedReview === reviewKey;
  const setReviewed = (value: boolean): void => setAcknowledgedReview(value ? reviewKey : "");
  useEffect(() => {
    if (!open || !canEdit || !mini || !api) return;
    let cancelled = false;
    const ids = JSON.parse(parentKey) as string[];
    void (async () => {
      try {
        const documents = await Promise.all(ids.map(id => api.brain.get(id)));
        if (cancelled || reviewContext.current.version !== contextVersion) return;
        if (documents.some((document, index) => document.id !== ids[index])) throw new Error("A selected Mini brain changed. Select the parents again.");
        const review = miniMergeReview(documents);
        setDraft(current => current.config.storagePoolBytes > 0 ? current : {
          ...current, config: { ...current.config, storagePoolBytes: review.suggestedStoragePoolBytes }
        });
        setMiniSnapshot({ version: contextVersion, review });
      } catch (reason) {
        if (!cancelled && reviewContext.current.version === contextVersion) setMiniSnapshot({ version: contextVersion,
          error: reason instanceof Error ? reason.message : "The selected Mini checkpoints could not be read." });
      }
    })();
    return () => { cancelled = true; };
  }, [open, canEdit, mini, api, parentKey, contextVersion]);
  const upsert = useCallback((operation: FullMergeProgress): void => {
    if (!alive.current || chatReview && operation.operationId !== chatReview.operationId) return;
    setOperations((current) => [operation, ...current.filter((entry) => entry.operationId !== operation.operationId)]);
    if (chatReview) chatCallback.current?.({ format: "omni-chat-merge-request", id: chatReview.id, operationId: operation.operationId,
      brainId: chatReview.brainId, parentIds: chatReview.parents.map(parent => parent.brainId), state: operation.state,
      updatedAt: new Date().toISOString(), parentsPreserved: true, progress: operation, ...(operation.error ? { error: operation.error } : {}) });
    if (operation.state !== "paused" && resuming.current.delete(operation.operationId)) {
      setCommands((current) => { const next = new Set(current); next.delete(operation.operationId); return next; });
    }
    if (operation.state === "complete" && !completed.current.has(operation.operationId)) {
      completed.current.add(operation.operationId); callback.current?.();
    }
  }, [chatReview?.operationId]);
  useEffect(() => {
    alive.current = true;
    if (!api?.brain.listFullMerges || !api.brain.onFullMerge) return () => { alive.current = false; };
    let cancelled = false;
    const unsubscribe = api.brain.onFullMerge(upsert);
    void api.brain.listFullMerges().then((values) => {
      if (cancelled) return;
      if (chatReview) values = values.filter(value => value.operationId === chatReview.operationId);
      for (const value of values) if (value.state === "complete") completed.current.add(value.operationId);
      setOperations((current) => [...current, ...values.filter((value) => !current.some((entry) => entry.operationId === value.operationId))]);
    }).catch((reason: unknown) => { if (!cancelled) setError(reason instanceof Error ? reason.message : "Merge receipts could not be loaded."); });
    return () => { cancelled = true; alive.current = false; unsubscribe(); };
  }, [api, upsert, chatReview?.operationId]);
  const update = (next: BrainConfig, preserveBestWork = false): void => {
    const { deviceResources: _miniReviewOnly, ...withoutDeviceResources } = next;
    setDraft({ config: mini ? withoutDeviceResources : next, explicitBestWork: draft.explicitBestWork || preserveBestWork || next.bestWorkEnabled !== config.bestWorkEnabled });
    setSettingsText(null); setReviewed(false); setError("");
  };
  const loadParentSettings = async (): Promise<void> => {
    if (!api || !parents[0] || loadingSettings) return;
    setLoadingSettings(true); setError("");
    const requestedParents = parentKey, requestedContext = reviewContext.current.version;
    try {
      const brain = await api.brain.get(parents[0]);
      if (!alive.current || currentParents.current !== requestedParents || reviewContext.current.version !== requestedContext) return;
      const { nativeArchitecture, deviceResources: _grants, ...base } = brain.config;
      setTier(nativeArchitecture?.hardwareTier ?? "personal"); setSpillSelection(undefined);
      update({ ...DEFAULT_CONFIG, ...base, architectureChoice: brainArchitectureChoice(brain.config), name: config.name, idleCognition: false }, true);
      // Labels may be imported; authority always starts Off for this new identity.
      setPermissions((current) => ({ ...Object.fromEntries((brain.toolPermissions ?? []).map((entry) => [entry.toolId, "off" as const])), ...current }));
    } catch (reason) { if (alive.current && reviewContext.current.version === requestedContext) setError(reason instanceof Error ? reason.message : "Parent settings could not be loaded."); }
    finally { if (alive.current) setLoadingSettings(false); }
  };
  const clearMiniSpill = (): void => {
    ++miniSpillRequest.current;
    setMiniSpill(undefined); setSettingsText(null); setReviewed(false);
  };
  const chooseDrives = async (): Promise<void> => {
    if (!api || mini && (!open || !miniReview || !canEdit || reviewContext.current.version !== contextVersion)) return;
    const requestedParents = parentKey, requestedContext = mini ? contextVersion : reviewContext.current.version;
    const pickerRequest = mini ? ++miniSpillRequest.current : undefined;
    const current = () => alive.current && currentParents.current === requestedParents && reviewContext.current.version === requestedContext &&
      (!mini || (reviewContext.current.open && reviewContext.current.api === api && miniSpillRequest.current === pickerRequest));
    try {
      const chosen = await api.catalog.selectSpillPools();
      if (!chosen || !current()) return;
      if (mini) {
        if (!chosen.selectionId || !chosen.directories.length) throw new Error("The native picker returned no destination drives.");
        setMiniSpill({ version: requestedContext, selection: { selectionId: chosen.selectionId, directories: [...chosen.directories] } });
        setSettingsText(null); setReviewed(false); setError("");
      } else {
        setSpillSelection(chosen);
        update({ ...config, deviceResources: { ...(config.deviceResources ?? DEFAULT_DEVICE_RESOURCE_SETTINGS), storageDirectories: chosen.directories } });
      }
    } catch (reason) { if (current()) setError(reason instanceof Error ? reason.message : "Drive selection failed."); }
  };
  const start = async (event: React.FormEvent): Promise<void> => {
    event.preventDefault(); if (!api || submitted.current || !canMerge || !reviewed ||
      mini && (!open || reviewContext.current.version !== contextVersion)) return;
    setError("");
    let operationId: string | undefined;
    try {
      if (json !== serial(config)) throw new Error("Apply the edited settings JSON before starting.");
      const selected = reviewedMergeConfig(mergeConfig, miniReview, miniPicked);
      if (selected.deviceResources?.storageDirectories.length && JSON.stringify(selected.deviceResources.storageDirectories) !== JSON.stringify(reviewedSpill?.directories)) throw new Error("Choose the reviewed destination drives with the native picker.");
      const request: FullMergeStartRequest = { operationId: chatReview?.operationId ?? crypto.randomUUID(), parentIds: [...parents], name: selected.name,
        config: selected, hardwareTier: mergeTier, accessPolicy: { credentials: "none", mcp: "disabled",
          toolPermissions: Object.entries(permissions).map(([toolId, level]) => ({ toolId, level })) },
        ...(reviewedSpill ? { spillPoolSelectionId: reviewedSpill.selectionId } : {}) };
      operationId = request.operationId;
      submitted.current = true; setCreating(true); if (mini) clearMiniSpill(); onClose?.();
      if (chatReview) {
        if (!api.brain.workspaceControls) throw new Error("Chat merge confirmation is unavailable.");
        const receipt = await api.brain.workspaceControls.confirmMerge(chatReview.brainId, chatReview.id, request);
        onChatReceipt?.(receipt);
        if (receipt.progress) upsert(receipt.progress);
        else if (receipt.error) throw new Error(receipt.error);
      } else upsert(await api.brain.startFullMerge(request));
      if (alive.current) setReviewed(false);
    } catch (reason) {
      const receipt = operationId ? await api.brain.fullMergeStatus(operationId).catch(() => undefined) : undefined;
      if (receipt) upsert(receipt);
      else if (alive.current) setError(reason instanceof Error ? reason.message : "The merge paused before completion.");
    }
    finally { submitted.current = false; if (alive.current) { setCreating(false); setReviewed(false); } }
  };
  const command = async (id: string, action: "pause" | "resume" | "cancel"): Promise<void> => {
    if (!api || commands.has(id)) return; setError("");
    setCommands((current) => new Set(current).add(id));
    if (action === "resume") resuming.current.add(id);
    try {
      upsert(await (action === "pause" ? api.brain.pauseFullMerge(id) : action === "resume" ? api.brain.resumeFullMerge(id) : api.brain.cancelFullMerge(id)));
    } catch (reason) {
      const receipt = await api.brain.fullMergeStatus(id).catch(() => undefined);
      if (receipt) upsert(receipt);
      else if (alive.current) setError(reason instanceof Error ? reason.message : "The merge could not continue.");
    }
    finally { resuming.current.delete(id); if (alive.current) setCommands((current) => { const next = new Set(current); next.delete(id); return next; }); }
  };
  if (!open && !operations.length && !creating && !error) return null;
  return <section className="full-merge-panel surface" aria-labelledby={domId("full-merge-heading")}>
    <div className="full-merge-panel__heading"><div><h2 id={domId("full-merge-heading")}>{open ? "Merge selected brains" : "Merge activity"}</h2>
      {open ? <p>Create a new connected brain. Every selected parent stays in your library.</p> : null}</div>
      {open && onClose ? <button type="button" className="button" onClick={() => { if (mini) clearMiniSpill(); else setReviewed(false); onClose(); }}>Cancel</button> : null}
    </div>
    {!capable ? <p className="full-merge-muted">Full merging requires the desktop native runtime.</p> : open && (selectionError || destinationError) ? <p className="full-merge-error" role="alert">{selectionError || destinationError}</p> : null}
    {open && !creating ? <form onSubmit={(event) => void start(event)}>
      <fieldset disabled={!canEdit || loadingSettings}><legend>Selected parents</legend><ul className="full-merge-selected-parents">
        {selected.selected.map(brain => <li key={brain.id}>{brain.name} · {architectureChoiceLabel(brain.architectureChoice ?? "standard")}</li>)}
      </ul>
        {mini ? !miniReview && !currentMini?.error && capable && !selectionError ? <p role="status">Reading the selected Mini checkpoints…</p> : null
          : <button type="button" className="button" disabled={!parents[0] || loadingSettings} onClick={() => void loadParentSettings()}>{loadingSettings ? "Reading settings…" : "Use first selected parent's settings"}</button>}
      </fieldset>
      <fieldset disabled={!canEdit || loadingSettings || mini && !miniReview}><legend>New brain settings</legend><div className="full-merge-fields">
        <label>Name<input required maxLength={120} value={config.name} onChange={(event) => update({ ...config, name: event.target.value })} /></label>
        <label className="full-merge-wide">Description<textarea rows={2} value={config.description} onChange={(event) => update({ ...config, description: event.target.value })} /></label>
      </div><details className="full-merge-advanced"><summary>Memory and storage settings</summary><div className="full-merge-fields">
        {!mini && parentArchitecture !== "ultra" ? <label>Hardware policy<select value={mergeTier} onChange={(event) => { setTier(event.target.value as HardwareTier); setReviewed(false); }}>{["micro", "personal", "gpu", "workstation"].map((value) => <option key={value} value={value}>{value}</option>)}</select></label> : null}
        <label>Context tokens<input type="number" min={8} step={1} readOnly={mini} value={mini && !miniReview ? "" : config.contextWindowTokens} onChange={(event) => update({ ...config, contextWindowTokens: Number(event.target.value) })} /></label>
        <label>Working patterns<input type="number" min={1} step={1} readOnly={mini} value={mini && !miniReview ? "" : config.workingMemorySlots} onChange={(event) => update({ ...config, workingMemorySlots: Number(event.target.value), memoryResidentItems: Math.min(config.memoryResidentItems, Number(event.target.value)) })} /></label>
        <label>Resident working patterns<input type="number" min={1} max={config.workingMemorySlots} step={1} value={config.memoryResidentItems} onChange={(event) => update({ ...config, memoryResidentItems: Number(event.target.value) })} /></label>
        <label>Working-memory policy<select value={config.workingMemoryMode} onChange={(event) => update({ ...config, workingMemoryMode: event.target.value as BrainConfig["workingMemoryMode"], extendedWorkingMemory: event.target.value === "extended" })}>{(mini ? ["auto", "manual"] : ["auto", "extended", "manual"]).map((value) => <option key={value}>{value}</option>)}</select></label>
        <label>RAM selection<select value={config.systemRamMode} onChange={(event) => update({ ...config, systemRamMode: event.target.value as BrainConfig["systemRamMode"], systemRamSharePercent: event.target.value === "auto" ? 0 : 65 })}><option value="auto">Auto</option><option value="manual">Manual</option></select></label>
        {config.systemRamMode === "manual" ? <label>Safe RAM pool %<input type="number" min={30} max={100} value={config.systemRamSharePercent} onChange={(event) => update({ ...config, systemRamSharePercent: Number(event.target.value) })} /></label> : null}
        {mini ? <label><input type="checkbox" checked={miniRamAutoIncrease} onChange={(event) => {
          setMiniRamIncreaseContext(event.target.checked ? contextVersion : undefined);
          update(config);
        }} /> Allow automatic RAM budget increases</label> : null}
        <label>Storage pool<select value={config.storagePoolMode} onChange={(event) => update({ ...config, storagePoolMode: event.target.value as BrainConfig["storagePoolMode"], storagePoolBytes: !mini && event.target.value === "manual" ? Math.max(1024 ** 3, config.storagePoolBytes) : config.storagePoolBytes })}><option value="auto">Auto</option><option value="manual">Manual</option></select></label>
        {mini || config.storagePoolMode === "manual" ? <label>Storage reservation (GiB)<input type="number" min={0.01} step="any" value={config.storagePoolBytes / 1024 ** 3} onChange={(event) => update({ ...config, storagePoolBytes: Math.round(Number(event.target.value) * 1024 ** 3) })} /></label> : null}
      </div>
      <p className="full-merge-muted">Parent architecture and saved windows are preserved. Capacity and exact parent checkpoints are validated before publication. Active mode starts separately after loading.</p>
      {mini ? <><p className="full-merge-muted">Mini merges use CPU and the primary storage pool.{miniReview?.connectedParents &&
        " Mini keeps eligible text if it fits the shared window, plus eligible saved replay and cold working pages. Proven pending text replay stays with its original regions. Unsupported App observations, active sensory state, or paused execution can prevent a merge."}
        {miniReview?.mixedParents && " A finished solo turn's exact saved text can carry over. Studio still checks for unfinished work before merging."}</p>
        {miniReview && api?.catalog?.selectSpillPools ? <>
          <p className="full-merge-muted">Optional spill drives are for cold retained context on a later Load. They are not used to copy or verify this merge.</p>
          <button type="button" className="button" onClick={() => void chooseDrives()}>Choose destination spill drives…</button>
          {miniPicked ? <><p>{miniPicked.directories.join(" · ")}</p>
            <button type="button" className="button" onClick={clearMiniSpill}>Clear destination spill drives</button></> : null}
        </> : null}</> : <>
        <button type="button" className="button" onClick={() => void chooseDrives()}>Choose destination spill drives…</button>
        {spillSelection ? <p>{spillSelection.directories.join(" · ")}</p> : null}</>}
      </details><details><summary>Complete settings</summary><p>Changing future retention does not remove any parent's saved data.</p>
        <label>Destination configuration<textarea className="full-merge-json" spellCheck={false} rows={14} value={json} onChange={(event) => {
          setSettingsText({ value: event.target.value, ...(mini ? { miniVersion: contextVersion } : {}) }); setReviewed(false);
        }} /></label>
        <button type="button" className="button" onClick={() => { try {
          const parsed = reviewedMergeConfig(JSON.parse(json), miniReview, miniPicked);
          if (miniReview) setMiniRamIncreaseContext(parsed.deviceResources?.allocations.length ? contextVersion : undefined);
          update(parsed, Object.hasOwn(parsed, "bestWorkEnabled"));
        } catch (reason) { setError(reason instanceof Error ? reason.message : "Invalid settings JSON."); } }}>Apply edited JSON</button>
      </details></fieldset>
      <fieldset disabled={!canEdit}><legend>Access for the new brain</legend><p>Tools start Off. MCP and credentials stay disconnected; parent grants and approvals are not inherited.</p>
        <details><summary>Choose tool access</summary>
        <div className="full-merge-fields">{Object.entries(permissions).map(([id, level]) => <label key={id}>{TOOLS.find(([tool]) => tool === id)?.[1] ?? id}<select aria-label={TOOLS.find(([tool]) => tool === id)?.[1] ?? id} value={level} onChange={(event) => { setPermissions((current) => ({ ...current, [id]: event.target.value as ToolPermissionLevel })); setReviewed(false); }}><option value="off">Off</option><option value="ask">Ask every time</option><option value="auto">Automatic policy</option><option value="full">Full access</option></select></label>)}</div>
        </details>
      </fieldset>
      <label className="full-merge-review"><input type="checkbox" required checked={reviewed} disabled={!canMerge || loadingSettings} onChange={(event) => setReviewed(event.target.checked)} /> I confirm these settings and access choices. The selected parents will be preserved.</label>
      <button type="submit" className="button button--primary" disabled={!canMerge || loadingSettings || !reviewed || json !== serial(config)}>Create merged brain</button>
    </form> : null}
    {creating ? <p role="status">Merge request submitted. Actual progress and safe-boundary controls appear below.</p> : null}
    {error ? <p className="full-merge-error" role="alert">{error}</p> : null}
    {operations.length ? <div className="full-merge-receipts">{operations.map((operation) => <FullMergeReceipt key={operation.operationId} operation={operation} pending={!capable || commands.has(operation.operationId)} onCommand={(id, action) => void command(id, action)} onOpen={onOpen} />)}</div> : null}
  </section>;
}
