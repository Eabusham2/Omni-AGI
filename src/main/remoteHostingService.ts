import type { RemoteHostHealth, RemoteHostOpenRequest, RemoteHostProfile, RemoteHostSaveRequest, RemoteHostingContext } from "../shared/remoteHosting";
import { REMOTE_HOST_CAPABILITIES, REMOTE_HOST_HISTORY_OPT_OUT } from "../shared/remoteHosting";
import { checkedIncludeRawHistory } from "../shared/brainExportDisclosure";
import { IPC } from "../shared/ipc";
import type { RemoteHostClient } from "./remoteHostClient";
import type { RemoteHostProfiles } from "./remoteHostProfiles";
import { selectedRemoteUpload } from "./remoteHostFileBridge";

export interface HostedStudioView {
  id: number;
  load(): Promise<void>;
  send(channel: string, ...args: unknown[]): void;
  close(): void;
  onClosed(listener: () => void): void;
  command(channel: string, args: unknown[]): Promise<unknown>;
}
interface Client extends Pick<RemoteHostClient, "health" | "call" | "events" | "protocol" | "close" | "callWithFiles"> {}
interface Binding { view: HostedStudioView; client: Client; context: RemoteHostingContext; supportsHistoryOptOut: boolean; disconnected: boolean; stopEvents(): void }
export interface RemoteHostingServiceOptions {
  profiles: Pick<RemoteHostProfiles, "list" | "save" | "remove" | "getWithToken">;
  createClient(profile: RemoteHostProfile & { token: string }, importBundle: () => string | undefined): Client;
  createView(profile: RemoteHostProfile, context: RemoteHostingContext, client: Client): Promise<HostedStudioView>;
  /** Snapshot the exact unloaded local owner; never delete it or silently interrupt active work. */
  prepareCopy(brainId: string): Promise<{ path: string; cleanup(): Promise<void> }>;
}
const ownerId = (value: unknown): string => {
  if (typeof value !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value)) throw new Error("The hosting brain identity is invalid.");
  return value;
};

/** Each hosted renderer has one immutable host binding. No process-wide 'current server'. */
export class RemoteHostingService {
  private readonly bindings = new Map<number, Binding>();
  private readonly opening = new Map<Client, string>();
  private readonly stopping = new Set<string>();
  private closing = false;
  constructor(private readonly options: RemoteHostingServiceOptions) {}
  context(senderId: number): RemoteHostingContext { return structuredClone(this.bindings.get(senderId)?.context ?? { mode: "local" }); }
  owns(senderId: number): boolean { return this.bindings.has(senderId); }
  list(): Promise<RemoteHostProfile[]> { return this.options.profiles.list(); }
  async save(request: RemoteHostSaveRequest): Promise<RemoteHostProfile> {
    if (request?.id && this.stopping.has(request.id)) throw new Error("This rental is stopping.");
    if (request?.id && ([...this.opening.values()].includes(request.id) || [...this.bindings.values()].some(binding => binding.context.host?.id === request.id)))
      throw new Error("Close this server's hosted windows before changing its connection settings.");
    return this.options.profiles.save(request);
  }
  async remove(id: string, expectedRevision: number): Promise<void> {
    if (this.stopping.has(id)) throw new Error("This rental is stopping.");
    if ([...this.opening.values()].includes(id) || [...this.bindings.values()].some(binding => binding.context.host?.id === id)) throw new Error("Close this server's hosted windows before removing its connection.");
    return this.options.profiles.remove(id, expectedRevision);
  }
  async stopRental(id: string, revision: number, terminate: () => Promise<void>): Promise<void> {
    if (this.stopping.has(id) || [...this.opening.values()].includes(id) ||
        [...this.bindings.values()].some(binding => binding.context.host?.id === id))
      throw new Error("Close the hosted windows before stopping this rental.");
    this.stopping.add(id);
    try {
      const current = await this.options.profiles.getWithToken(id);
      if (current.revision !== revision) throw new Error("Refresh the saved connection before stopping it.");
      await terminate();
      await this.options.profiles.remove(id, revision);
    } finally { this.stopping.delete(id); }
  }
  private async health(client: Client): Promise<RemoteHostHealth> {
    const health = await client.health();
    if (health.format !== "omni-full-host" || health.version !== 1 || health.protocolVersion !== 1 ||
        REMOTE_HOST_CAPABILITIES.some(value => !health.capabilities.includes(value))) throw new Error("This endpoint is not a compatible full Omni host.");
    return health;
  }
  async check(id: string): Promise<RemoteHostHealth> {
    const profile = await this.options.profiles.getWithToken(id), client = this.options.createClient(profile, () => undefined);
    try { return await this.health(client); } finally { client.close(); }
  }
  async open(request: RemoteHostOpenRequest, callerId?: number): Promise<void> {
    if (this.closing) throw new Error("Studio is closing; no new hosted window is admitted.");
    if (!request || typeof request !== "object" || Object.keys(request).some(key => !["hostId", "brainId", "copyLocalBrainId", "page"].includes(key)) ||
        typeof request.hostId !== "string" || request.page !== undefined && !["build", "library", "rcc"].includes(request.page) || request.brainId && request.copyLocalBrainId)
      throw new Error("Choose one hosting destination and an explicit brain or new setup.");
    if (request.copyLocalBrainId && callerId !== undefined && this.bindings.has(callerId)) throw new Error("A server brain is not a local brain. Export/import explicitly to change its host.");
    if (request.copyLocalBrainId) ownerId(request.copyLocalBrainId);
    if (request.brainId) ownerId(request.brainId);
    const privateProfile = await this.options.profiles.getWithToken(request.hostId);
    if (this.stopping.has(request.hostId)) throw new Error("This rental is stopping.");
    const { token: _secret, ...profile } = privateProfile;
    let autoImport: string | undefined, view: HostedStudioView | undefined, disconnected = false;
    const client = this.options.createClient(privateProfile, () => { const path = autoImport; autoImport = undefined; return path; });
    this.opening.set(client, profile.id);
    let stopEvents: () => void = () => {};
    try {
      const health = await this.health(client);
      stopEvents = client.events(event => { view?.send(event.channel, ...event.args); }, { onError: () => {
        disconnected = true;
        const binding = view && this.bindings.get(view.id); if (binding) { binding.disconnected = true; binding.context.connected = false; }
        view?.send(IPC.remoteHosting.connection, { connected: false, hostName: profile.name });
      } });
      let brainId = request.brainId;
      if (request.copyLocalBrainId) {
        const snapshot = await this.options.prepareCopy(request.copyLocalBrainId);
        try {
          autoImport = snapshot.path;
          const imported = await client.call(IPC.brain.importFile, []) as { id?: string } | null;
          if (!imported?.id) throw new Error("The remote host did not acknowledge a brain import. No local data was deleted.");
          brainId = ownerId(imported.id);
        } finally { autoImport = undefined; await snapshot.cleanup(); }
      }
      if (disconnected || this.closing) throw new Error("The hosting connection closed before the remote view was ready. Remote work may still exist; it was not retried.");
      const context: RemoteHostingContext = { mode: "remote", connected: true, host: profile, ...(brainId ? { brainId } : {}), page: request.page ?? "library" };
      view = await this.options.createView(profile, context, client);
      if (disconnected || this.closing) throw new Error("The server disconnected before its hosted window was ready. Reopen to inspect saved state; no operation was retried.");
      const binding: Binding = { view, client, context, supportsHistoryOptOut: health.capabilities.includes(REMOTE_HOST_HISTORY_OPT_OUT),
        disconnected: false, stopEvents };
      this.bindings.set(view.id, binding);
      view.onClosed(() => { if (this.bindings.get(view!.id) === binding) this.bindings.delete(view!.id); stopEvents(); client.close(); });
      await view.load();
      if (disconnected || binding.disconnected) view.send(IPC.remoteHosting.connection, { connected: false, hostName: profile.name });
      else view.send(IPC.remoteHosting.connection, { connected: true, hostName: profile.name });
    } catch (error) {
      if (view) { this.bindings.delete(view.id); view.close(); } stopEvents(); client.close(); throw error;
    } finally { this.opening.delete(client); }
  }
  private binding(senderId: number): Binding {
    const binding = this.bindings.get(senderId);
    if (!binding) throw new Error("This renderer is not bound to a hosting server.");
    return binding;
  }
  async invoke(senderId: number, channel: string, args: unknown[]): Promise<unknown> {
    const binding = this.binding(senderId);
    if (binding.disconnected) throw new Error("Connection lost. Work may continue on the server. Reopen its hosted window to inspect current state; no local fallback was started.");
    if (typeof channel !== "string" || !Array.isArray(args)) throw new Error("The hosted operation is invalid.");
    if (channel === IPC.brain.export && !checkedIncludeRawHistory(args[3]) && !binding.supportsHistoryOptOut) {
      throw new Error("Update the remote host and reopen its window before exporting without raw history. No backup was created.");
    }
    if (channel === IPC.chat.stageDroppedAttachments || channel === IPC.data.ingestDropped) {
      if (!Array.isArray(args[1]) || args[1].length > 10000 || args[1].some(path => typeof path !== "string")) throw new Error("The dropped-file selection is invalid.");
      const selections = [];
      for (const path of args[1] as string[]) selections.push(await selectedRemoteUpload(path));
      return binding.client.callWithFiles(channel, [args[0], []], selections);
    }
    return binding.client.call(channel, args);
  }
  window(senderId: number, channel: string, args: unknown[]): Promise<unknown> {
    if (typeof channel !== "string" || !Array.isArray(args)) return Promise.reject(new Error("The native window operation is invalid."));
    const binding = this.binding(senderId);
    return channel === IPC.window.workStatus ? binding.client.call(channel, args) : binding.view.command(channel, args);
  }
  async close(): Promise<void> {
    this.closing = true;
    for (const client of this.opening.keys()) client.close();
    for (const binding of this.bindings.values()) { binding.stopEvents(); binding.client.close(); binding.view.close(); }
    this.bindings.clear();
  }
}
