/** Optional information explicitly supplied by the user; never inferred. */
export interface UserProfile {
  fullName?: string;
  preferredHandle?: string;
  preferredName?: string;
  birthday?: string;
  gender?: string;
  /** Optional pasted notes or exports, retained exactly as entered. */
  notes?: string;
}
/** Private app-managed copies; source paths and content never cross this API. */
export interface UserProfileAttachment {
  id: string;
  name: string;
  kind: "file" | "folder";
  fileCount: number;
  bytes: number;
}
export interface UserProfileSnapshot { revision: number; fields: UserProfile; updatedAt?: string; attachments?: UserProfileAttachment[] }
export interface UserProfileSaveRequest {
  expectedRevision: number;
  fields: UserProfile;
  /** Omitted preserves saved references; an empty list explicitly removes them. */
  attachmentIds?: string[];
}
export interface UserProfileClearRequest { expectedRevision: number }
export type UserProfileAttachmentOutcome =
  | { kind: "attached"; attachments: UserProfileAttachment[]; skippedFileCount: number }
  | { kind: "cancelled" }
  | { kind: "failed"; message: string };
/** Read-only vault snapshot, staged in the form until the user chooses Save. */
export interface UserProfileVaultImport {
  vaultName: string;
  text: string;
  noteCount: number;
  skippedFileCount: number;
  excludedDirectoryCount: number;
}
export type UserProfileVaultImportOutcome =
  | ({ kind: "imported" } & UserProfileVaultImport)
  | { kind: "cancelled" }
  | { kind: "failed"; message: string };
/** Read-only conversation exports, staged in About you until explicit Save. */
export interface UserProfileAiExportImport {
  text: string;
  archiveCount: number;
  conversationCount: number;
  messageCount: number;
  skippedFileCount: number;
  sourceNames: string[];
}
export type UserProfileAiExportImportOutcome =
  | ({ kind: "imported" } & UserProfileAiExportImport)
  | { kind: "cancelled" }
  | { kind: "failed"; message: string };
export type UserProfileResourceCheckOutcome = { allowed: true } | { allowed: false; message: string };
/** The local folder path and file contents never cross the settings bridge. */
export interface LinkedObsidianVaultStatus {
  linked: boolean;
  vaultName?: string;
  eligible: boolean;
  enabled: boolean;
  /** Installation-wide automatic learning switch, separate from each brain's access. */
  autoSync: boolean;
  revision: number;
  error?: string;
}
export type LinkedObsidianVaultOutcome =
  | { kind: "linked"; status: LinkedObsidianVaultStatus }
  | { kind: "cancelled" }
  | { kind: "failed"; message: string };
/** Installation-local learning state; no private facts or content hashes cross the bridge. */
export interface UserProfilePersonalizationStatus {
  personalized: boolean;
  revision: number;
  hasFacts: boolean;
  shouldPrompt: boolean;
}
export interface UserProfilePersonalizationResult {
  state: "started" | "empty";
  revision: number;
  jobId?: string;
}
export type VaultProviderRequest = { action: "obsidian" | "status" | "stage" | "commit" | "pull" | "push"; message?: string; token?: string };
export interface UserProfileApi {
  /** Local desktop settings only, never connected to brain or hosted RPC. */
  runVaultProvider?(request: VaultProviderRequest): Promise<string>;
  get(): Promise<UserProfileSnapshot>;
  save(request: UserProfileSaveRequest): Promise<UserProfileSnapshot>;
  clear(request: UserProfileClearRequest): Promise<UserProfileSnapshot>;
  /** Native picker only. Copies stay staged until explicit profile Save. */
  attachPersonalMaterial?(request: { selection: "files" | "folders"; requestId?: string }): Promise<UserProfileAttachmentOutcome>;
  /** Cancels only that window's pending native attachment-copy request. */
  cancelPersonalMaterial?(request: { requestId: string }): Promise<void>;
  /** Discards only unreferenced, unclaimed staged copies, never source files. */
  discardPersonalMaterial?(request: { ids: string[] }): Promise<void>;
  /** Native folder picker only; callers cannot supply filesystem paths. */
  importObsidianVault?(): Promise<UserProfileVaultImportOutcome>;
  /** Native multi-file picker only; callers cannot supply filesystem paths. */
  importAiExports?(): Promise<UserProfileAiExportImportOutcome>;
  /** Resource preflight before copying an authored draft across the bridge. */
  checkResources?(request: { textUnits: number }): Promise<UserProfileResourceCheckOutcome>;
  /** On workspace open: atomically offers each changed saved profile once per brain. */
  checkPersonalization?(brainId: string): Promise<UserProfilePersonalizationStatus>;
  /** Explicit human command/confirmation; available even for a non-personalized brain. */
  personalize?(brainId: string): Promise<UserProfilePersonalizationResult>;
  vaultStatus?(brainId?: string): Promise<LinkedObsidianVaultStatus>;
  /** Persistent, native-folder-picker link; does not import a copy into About you. */
  linkObsidianVault?(): Promise<LinkedObsidianVaultOutcome>;
  unlinkObsidianVault?(): Promise<LinkedObsidianVaultStatus>;
  setVaultAccess?(request: { brainId: string; enabled: boolean }): Promise<LinkedObsidianVaultStatus>;
  setVaultAutoSync?(request: { enabled: boolean }): Promise<LinkedObsidianVaultStatus>;
}
export interface UserProfileToolResult extends UserProfileSnapshot {
  source: "explicit-user-profile";
  scope: "this-installation";
}
export const USER_PROFILE_TEXT_LIMIT = 512;
export const USER_PROFILE_FIELDS = ["fullName", "preferredHandle", "preferredName", "birthday", "gender", "notes"] as const;
export const USER_PROFILE_TOOL_ID = "user.info";

export function profileAttachmentIds(value: unknown): string[] {
  if (!Array.isArray(value)) throw new Error("Profile attachment IDs must be a list.");
  const seen = new Set<string>();
  return value.map(id => {
    if (typeof id !== "string" || !/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/.test(id) || seen.has(id))
      throw new Error("Profile attachment IDs must be unique app-managed identities.");
    seen.add(id); return id;
  });
}
export function normalizeProfileAttachments(value: unknown): UserProfileAttachment[] {
  if (!Array.isArray(value)) throw new Error("Saved profile attachments must be a list.");
  const result = value.map(raw => {
    const row = profileRecord(raw, ["id", "name", "kind", "fileCount", "bytes"], "Profile attachment");
    if (typeof row.name !== "string" || !row.name || row.name.includes("\0") || !["file", "folder"].includes(String(row.kind))
        || ![row.fileCount, row.bytes].every(item => typeof item === "number" && Number.isSafeInteger(item) && item >= 0)
        || row.kind === "file" && row.fileCount !== 1)
      throw new Error("Saved profile attachment metadata is invalid.");
    return { id: row.id as string, name: row.name, kind: row.kind as "file" | "folder", fileCount: row.fileCount as number, bytes: row.bytes as number };
  });
  profileAttachmentIds(result.map(row => row.id));
  return result;
}

export function localProfileDate(now: Date = new Date()): string {
  if (!Number.isFinite(now.getTime())) throw new Error("The current date is unavailable.");
  return `${String(now.getFullYear()).padStart(4, "0")}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
}
export function profileRecord(value: unknown, allowed: readonly string[], label: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      ![Object.prototype, null].includes(Object.getPrototypeOf(value))) throw new Error(`${label} must be an object.`);
  if (Reflect.ownKeys(value).some(key => typeof key !== "string" || !allowed.includes(key))) throw new Error(`${label} contains an unknown field.`);
  return value as Record<string, unknown>;
}
export function profileRevision(value: unknown): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) throw new Error("A valid profile revision is required.");
  return value;
}
export function normalizeUserProfile(value: unknown, today = localProfileDate()): UserProfile {
  const input = profileRecord(value, USER_PROFILE_FIELDS, "User profile"), output: UserProfile = {};
  for (const key of USER_PROFILE_FIELDS) {
    if (input[key] === undefined) continue;
    if (typeof input[key] !== "string") throw new Error(`Profile ${key} must be text.`);
    if (key === "notes") {
      // Scan without allocating a trimmed copy of a potentially large export.
      if (/\S/.test(input[key])) output.notes = input[key];
      continue;
    }
    const text = input[key].trim();
    if (!text) continue;
    if (/[\u0000-\u001f\u007f]/.test(text)) throw new Error(`Profile ${key} contains control characters.`);
    if (key === "birthday") {
      const parsed = new Date(`${text}T00:00:00.000Z`);
      if (!/^(?!0000)\d{4}-\d{2}-\d{2}$/.test(text) || !Number.isFinite(parsed.getTime()) ||
          parsed.toISOString().slice(0, 10) !== text || text > today) throw new Error("Birthday must be a real YYYY-MM-DD date that is not in the future.");
    } else if (text.length > USER_PROFILE_TEXT_LIMIT) throw new Error(`Profile ${key} is longer than ${USER_PROFILE_TEXT_LIMIT} characters.`);
    output[key] = text;
  }
  return output;
}
