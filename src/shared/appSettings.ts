import { APPEARANCE_SCHEMA_VERSION, type AppearancePreferences } from "./types";
import { checkedDictationPreferences, DEFAULT_DICTATION_PREFERENCES, type DictationPreferences } from "./dictation";

export const APP_APPEARANCE_MODES = ["system", "light", "dark"] as const;
export const APP_APPEARANCE_PALETTES = ["violet", "graphite", "spectrum", "aqua"] as const;
export const APP_APPEARANCE_LAYOUTS = ["standard", "classic", "expressive", "glass"] as const;
export const WORKSPACE_ARRANGEMENTS = ["split", "focus", "stacked", "mixed"] as const;
export const DEFAULT_ACCELERATION_ENABLED = true;
export const DEFAULT_BUSY_COMPOSER_ACTION = "steer";
export type BusyComposerAction = "steer" | "queue";
export type WorkspaceArrangement = typeof WORKSPACE_ARRANGEMENTS[number];
export interface AppearanceProfile {
  id: string; name: string; appearance: AppearancePreferences; arrangement: WorkspaceArrangement; createdAt: string; updatedAt: string;
}
export interface AppearanceWorkspacePreferences {
  schemaVersion: 1; arrangement: WorkspaceArrangement; notificationsEnabled: boolean; profiles: AppearanceProfile[];
  busyComposerAction?: BusyComposerAction;
}
export interface PluginThemeSelection { schemaVersion: 1; pluginId: string; contentSha256: string; themeId: string }
export interface AppSettingsSeed {
  appearance: AppearancePreferences; workspace: AppearanceWorkspacePreferences;
  pluginTheme?: PluginThemeSelection | null; dictation?: DictationPreferences;
  accelerationEnabled?: boolean;
}
export interface AppSettingsSnapshot extends AppSettingsSeed { revision: number; initialized: boolean }
export interface AppSettingsPatch {
  appearance?: Partial<AppearancePreferences>;
  workspace?: Partial<AppearanceWorkspacePreferences>;
  pluginTheme?: PluginThemeSelection | null;
  dictation?: DictationPreferences;
  accelerationEnabled?: boolean;
}
export interface AppSettingsUpdateRequest { expectedRevision: number; patch: AppSettingsPatch; requestId: string }
export interface AppSettingsDomainChange { brainId?: string; operation: string; scope: "brain" | "installation"; sequence: number }
export interface AppSettingsApi {
  cudaStatus?(): Promise<string | undefined>;
  get(): Promise<AppSettingsSnapshot>;
  /** One-time legacy import, never an overwrite of initialized Main settings. */
  initializeLegacy(seed: AppSettingsSeed): Promise<AppSettingsSnapshot>;
  update(request: AppSettingsUpdateRequest): Promise<AppSettingsSnapshot>;
  onChanged(listener: (snapshot: AppSettingsSnapshot) => void): () => void;
  onDomainChanged?(listener: (event: AppSettingsDomainChange) => void): () => void;
  onInterfaceCommand?(listener: (command: import("./studioInterface").StudioInterfaceCommand) => void): () => void;
}
export function appSettingsRecord(value: unknown, keys: readonly string[], label: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) || ![Object.prototype, null].includes(Object.getPrototypeOf(value)) ||
      Reflect.ownKeys(value).some(key => typeof key !== "string" || !keys.includes(key))) throw new Error(`${label} contains invalid or unknown fields.`);
  return value as Record<string, unknown>;
}
function choice<T extends string>(value: unknown, choices: readonly T[], label: string): T {
  if (typeof value !== "string" || !choices.includes(value as T)) throw new Error(`Invalid interface ${label}.`);
  return value as T;
}
function version(value: unknown): 1 { if (value !== APPEARANCE_SCHEMA_VERSION) throw new Error("Invalid interface schema version."); return 1; }
function revision(value: unknown): number {
  if (!Number.isSafeInteger(value) || Number(value) < 0 || Number(value) >= Number.MAX_SAFE_INTEGER) throw new Error("A current interface settings revision is required.");
  return Number(value);
}
export function checkedAppAppearance(value: unknown): AppearancePreferences {
  const row = appSettingsRecord(value, ["schemaVersion", "mode", "palette", "layout"], "Interface appearance");
  return { schemaVersion: version(row.schemaVersion), mode: choice(row.mode, APP_APPEARANCE_MODES, "mode"),
    palette: choice(row.palette, APP_APPEARANCE_PALETTES, "palette"), layout: choice(row.layout, APP_APPEARANCE_LAYOUTS, "layout") };
}
function profiles(value: unknown): AppearanceProfile[] {
  if (!Array.isArray(value)) throw new Error("Interface profiles must be a list.");
  const seen = new Set<string>();
  return value.map(item => {
    const row = appSettingsRecord(item, ["id", "name", "appearance", "arrangement", "createdAt", "updatedAt"], "Interface profile");
    if (typeof row.id !== "string" || !/^[a-zA-Z0-9_-]{1,80}$/.test(row.id) || seen.has(row.id) ||
        typeof row.name !== "string" || !row.name.trim() || row.name !== row.name.trim() || row.name.length > 48 ||
        typeof row.createdAt !== "string" || typeof row.updatedAt !== "string") throw new Error("Invalid interface profile identity or metadata.");
    seen.add(row.id);
    return { id: row.id, name: row.name, appearance: checkedAppAppearance(row.appearance),
      arrangement: choice(row.arrangement, WORKSPACE_ARRANGEMENTS, "arrangement"), createdAt: row.createdAt, updatedAt: row.updatedAt };
  });
}
export function checkedAppWorkspace(value: unknown): AppearanceWorkspacePreferences {
  const row = appSettingsRecord(value, ["schemaVersion", "arrangement", "notificationsEnabled", "profiles", "busyComposerAction"], "Interface workspace");
  if (typeof row.notificationsEnabled !== "boolean") throw new Error("Interface notifications must be enabled or disabled explicitly.");
  return { schemaVersion: version(row.schemaVersion), arrangement: choice(row.arrangement, WORKSPACE_ARRANGEMENTS, "arrangement"),
    notificationsEnabled: row.notificationsEnabled, profiles: profiles(row.profiles),
    ...(row.busyComposerAction === undefined ? {} : { busyComposerAction: choice(row.busyComposerAction, ["steer", "queue"] as const, "busy composer action") }) };
}
function checkedAccelerationEnabled(value: unknown): boolean {
  if (typeof value !== "boolean") throw new Error("Acceleration must be enabled or disabled explicitly.");
  return value;
}
export function checkedAppSettingsSeed(value: unknown): AppSettingsSeed {
  const row = appSettingsRecord(value, ["appearance", "workspace", "pluginTheme", "dictation", "accelerationEnabled"], "Interface settings seed");
  return { appearance: checkedAppAppearance(row.appearance), workspace: checkedAppWorkspace(row.workspace),
    ...(row.pluginTheme === undefined ? {} : { pluginTheme: checkedAppPluginTheme(row.pluginTheme) }),
    ...(row.dictation === undefined ? {} : { dictation: checkedDictationPreferences(row.dictation) }),
    ...(row.accelerationEnabled === undefined ? {} : { accelerationEnabled: checkedAccelerationEnabled(row.accelerationEnabled) }) };
}
export function checkedAppPluginTheme(value: unknown): PluginThemeSelection | null {
  if (value === null) return null;
  const row = appSettingsRecord(value, ["schemaVersion", "pluginId", "contentSha256", "themeId"], "Plugin theme selection");
  if (row.schemaVersion !== 1 || typeof row.pluginId !== "string" || !/^[a-z0-9][a-z0-9._-]{0,127}$/.test(row.pluginId) ||
      typeof row.contentSha256 !== "string" || !/^[a-f0-9]{64}$/.test(row.contentSha256) ||
      typeof row.themeId !== "string" || !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/.test(row.themeId)) throw new Error("Invalid immutable plugin theme selection.");
  return { schemaVersion: 1, pluginId: row.pluginId, contentSha256: row.contentSha256, themeId: row.themeId };
}
export function checkedAppSettingsSnapshot(value: unknown): AppSettingsSnapshot {
  const row = appSettingsRecord(value, ["revision", "initialized", "appearance", "workspace", "pluginTheme", "dictation", "accelerationEnabled"], "Interface settings snapshot");
  const currentRevision = revision(row.revision);
  if (typeof row.initialized !== "boolean" || row.initialized !== (currentRevision > 0)) throw new Error("Interface initialization receipt is invalid.");
  return { revision: currentRevision, initialized: row.initialized, appearance: checkedAppAppearance(row.appearance), workspace: checkedAppWorkspace(row.workspace),
    ...(row.pluginTheme === undefined ? {} : { pluginTheme: checkedAppPluginTheme(row.pluginTheme) }),
    ...(row.dictation === undefined ? {} : { dictation: checkedDictationPreferences(row.dictation) }),
    ...(row.accelerationEnabled === undefined ? {} : { accelerationEnabled: checkedAccelerationEnabled(row.accelerationEnabled) }) };
}
export function checkedAppSettingsPatch(value: unknown): AppSettingsPatch {
  const row = appSettingsRecord(value, ["appearance", "workspace", "pluginTheme", "dictation", "accelerationEnabled"], "Interface settings patch"), output: AppSettingsPatch = {};
  if (row.pluginTheme !== undefined) output.pluginTheme = checkedAppPluginTheme(row.pluginTheme);
  if (row.dictation !== undefined) output.dictation = checkedDictationPreferences(row.dictation);
  if (row.accelerationEnabled !== undefined) output.accelerationEnabled = checkedAccelerationEnabled(row.accelerationEnabled);
  if (row.appearance !== undefined) {
    const source = appSettingsRecord(row.appearance, ["schemaVersion", "mode", "palette", "layout"], "Interface appearance patch"), patch: Partial<AppearancePreferences> = {};
    if (source.schemaVersion !== undefined) patch.schemaVersion = version(source.schemaVersion);
    if (source.mode !== undefined) patch.mode = choice(source.mode, APP_APPEARANCE_MODES, "mode");
    if (source.palette !== undefined) patch.palette = choice(source.palette, APP_APPEARANCE_PALETTES, "palette");
    if (source.layout !== undefined) patch.layout = choice(source.layout, APP_APPEARANCE_LAYOUTS, "layout");
    output.appearance = patch;
  }
  if (row.workspace !== undefined) {
    const source = appSettingsRecord(row.workspace, ["schemaVersion", "arrangement", "notificationsEnabled", "profiles", "busyComposerAction"], "Interface workspace patch"), patch: Partial<AppearanceWorkspacePreferences> = {};
    if (source.schemaVersion !== undefined) patch.schemaVersion = version(source.schemaVersion);
    if (source.arrangement !== undefined) patch.arrangement = choice(source.arrangement, WORKSPACE_ARRANGEMENTS, "arrangement");
    if (source.notificationsEnabled !== undefined) { if (typeof source.notificationsEnabled !== "boolean") throw new Error("Invalid interface notification preference."); patch.notificationsEnabled = source.notificationsEnabled; }
    if (source.profiles !== undefined) patch.profiles = profiles(source.profiles);
    if (source.busyComposerAction !== undefined) patch.busyComposerAction = choice(source.busyComposerAction, ["steer", "queue"] as const, "busy composer action");
    output.workspace = patch;
  }
  return output;
}
export function checkedAppSettingsUpdate(value: unknown): AppSettingsUpdateRequest {
  const row = appSettingsRecord(value, ["expectedRevision", "patch", "requestId"], "Interface settings update");
  if (typeof row.requestId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(row.requestId)) throw new Error("Interface update needs a stable request identity.");
  return { expectedRevision: revision(row.expectedRevision), requestId: row.requestId, patch: checkedAppSettingsPatch(row.patch) };
}
export function applyAppSettingsPatch(current: AppSettingsSeed, patch: AppSettingsPatch): AppSettingsSeed {
  const pluginTheme = patch.pluginTheme === undefined ? current.pluginTheme : checkedAppPluginTheme(patch.pluginTheme);
  const dictation = patch.dictation === undefined ? current.dictation : checkedDictationPreferences(patch.dictation);
  const accelerationEnabled = patch.accelerationEnabled === undefined ? current.accelerationEnabled : checkedAccelerationEnabled(patch.accelerationEnabled);
  return { appearance: checkedAppAppearance({ ...current.appearance, ...patch.appearance }), workspace: checkedAppWorkspace({ ...current.workspace, ...patch.workspace }),
    ...(pluginTheme === undefined ? {} : { pluginTheme }), ...(dictation === undefined ? {} : { dictation }),
    ...(accelerationEnabled === undefined ? {} : { accelerationEnabled }) };
}
export function sameAppSettings(left: AppSettingsSeed, right: AppSettingsSeed): boolean {
  return JSON.stringify(left.appearance) === JSON.stringify(right.appearance) && JSON.stringify(left.workspace) === JSON.stringify(right.workspace) &&
    JSON.stringify(left.pluginTheme) === JSON.stringify(right.pluginTheme) &&
    JSON.stringify(left.dictation ?? DEFAULT_DICTATION_PREFERENCES) === JSON.stringify(right.dictation ?? DEFAULT_DICTATION_PREFERENCES) &&
    (left.accelerationEnabled ?? DEFAULT_ACCELERATION_ENABLED) === (right.accelerationEnabled ?? DEFAULT_ACCELERATION_ENABLED);
}
export function appSettingsDifference(before: AppSettingsSeed, after: AppSettingsSeed): AppSettingsPatch {
  const appearance: Partial<AppearancePreferences> = {}, workspace: Partial<AppearanceWorkspacePreferences> = {};
  for (const key of ["mode", "palette", "layout"] as const) if (before.appearance[key] !== after.appearance[key]) Object.assign(appearance, { [key]: after.appearance[key] });
  for (const key of ["arrangement", "notificationsEnabled", "profiles"] as const)
    if (JSON.stringify(before.workspace[key]) !== JSON.stringify(after.workspace[key])) Object.assign(workspace, { [key]: after.workspace[key] });
  if (after.workspace.busyComposerAction !== undefined && before.workspace.busyComposerAction !== after.workspace.busyComposerAction)
    workspace.busyComposerAction = after.workspace.busyComposerAction;
  return { ...(Object.keys(appearance).length ? { appearance } : {}), ...(Object.keys(workspace).length ? { workspace } : {}),
    ...(after.pluginTheme !== undefined && JSON.stringify(before.pluginTheme) !== JSON.stringify(after.pluginTheme) ? { pluginTheme: after.pluginTheme } : {}),
    ...(after.dictation !== undefined && JSON.stringify(before.dictation ?? DEFAULT_DICTATION_PREFERENCES) !== JSON.stringify(after.dictation) ? { dictation: after.dictation } : {}),
    ...(after.accelerationEnabled !== undefined && (before.accelerationEnabled ?? DEFAULT_ACCELERATION_ENABLED) !== after.accelerationEnabled
      ? { accelerationEnabled: after.accelerationEnabled } : {}) };
}
