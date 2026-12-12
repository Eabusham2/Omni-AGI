/** Hosting credentials and placements are installation settings, never neural state. */
export interface RemoteHostProfile {
  id: string;
  name: string;
  endpoint: string;
  revision: number;
  hasCredential: boolean;
}
export interface RemoteHostSaveRequest {
  id?: string;
  expectedRevision?: number;
  name: string;
  endpoint: string;
  /** Write-only. Never returned in profiles, events, brain exports, or diagnostics. */
  token?: string;
}
export interface RemoteHostHealth {
  format: "omni-full-host";
  version: 1;
  protocolVersion: 1;
  appVersion: string;
  hostName: string;
  capabilities: string[];
}
export interface RemoteHostingContext {
  mode: "local" | "remote";
  connected?: boolean;
  host?: RemoteHostProfile;
  brainId?: string;
  page?: "build" | "library" | "rcc";
}
export interface RemoteHostOpenRequest {
  hostId: string;
  brainId?: string;
  page?: "build" | "library" | "rcc";
  /** Explicit private-copy handoff. The original is retained and must be unloaded. */
  copyLocalBrainId?: string;
}
export interface RemoteHostingApi {
  context(): Promise<RemoteHostingContext>;
  list(): Promise<RemoteHostProfile[]>;
  save(request: RemoteHostSaveRequest): Promise<RemoteHostProfile>;
  remove(id: string, expectedRevision: number): Promise<void>;
  check(id: string): Promise<RemoteHostHealth>;
  open(request: RemoteHostOpenRequest): Promise<void>;
  onConnection?(listener: (state: { connected: boolean; hostName: string }) => void): () => void;
}

/** Full existing Studio RPCs run on the host, not just the Python worker. */
export interface RemoteHostCall {
  clientId: string;
  requestId: string;
  channel: string;
  args: unknown[];
  /** Only declared drag/drop path adapters may consume these same-client upload capabilities. */
  pathUploads?: string[];
}
export interface RemoteHostDownloadDescriptor {
  clientId: string; dialogId: string; requestId: string; downloadId: string;
  name: string; bytes: number; sha256: string;
}
export type RemoteHostReply = { ok: true; value: unknown; downloads?: RemoteHostDownloadDescriptor[] } | { ok: false; error: string };
export interface RemoteHostEvent {
  sequence: number;
  channel: string;
  args: unknown[];
}
export const REMOTE_HOST_PROTOCOL = 1 as const;
export const REMOTE_HOST_CAPABILITIES = ["full-studio-backend", "server-resource-allocation", "server-brain-storage", "events", "protocol-media", "client-file-dialogs"] as const;
/** Optional: older hosts can still make full backups, but ignore the history argument. */
export const REMOTE_HOST_HISTORY_OPT_OUT = "export-without-raw-history-v1";
export const REMOTE_HOST_CLIENT_ARGUMENT = "--omni-remote-client";
