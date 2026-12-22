import { describe, expect, it, vi } from "vitest";
import { RemoteHostingService } from "../src/main/remoteHostingService";
import { IPC } from "../src/shared/ipc";
import { REMOTE_HOST_CAPABILITIES, type RemoteHostProfile } from "../src/shared/remoteHosting";

function fixture(optionalCapabilities: string[] = []) {
  const profiles = new Map([1, 2].map(n => [String(n), { id: String(n), name: `Server ${n}`, endpoint: `https://host${n}.example`, revision: 1, hasCredential: true }]));
  const clients: any[] = [], views: any[] = [];
  const prepareCopy = vi.fn(async () => ({ path: "/inert/explicit-brain.omni", cleanup: vi.fn(async () => undefined) }));
  const source = { list: vi.fn(async () => [...profiles.values()]), save: vi.fn(), remove: vi.fn(), getWithToken: vi.fn(async (id: string) => ({ ...profiles.get(id)!, token: `private-${id}` })) };
  const service = new RemoteHostingService({ profiles: source,
    createClient: (profile, importBundle) => {
      const client = { profile, importBundle, error: undefined as undefined | (() => void),
        health: vi.fn(async () => ({ format: "omni-full-host", version: 1, protocolVersion: 1, appVersion: "2.0.0", hostName: profile.name, capabilities: [...REMOTE_HOST_CAPABILITIES, ...optionalCapabilities] })),
        call: vi.fn(async (channel: string) => channel === IPC.brain.importFile ? { id: "server-copy" } : profile.id),
        events: vi.fn((_listener, options) => { client.error = options.onError; return vi.fn(); }),
        protocol: vi.fn(async () => new Response("inert")), close: vi.fn(), callWithFiles: vi.fn() };
      clients.push(client); return client as never;
    },
    createView: async (_profile, context) => {
      const view = { id: 100 + views.length, context, load: vi.fn(async () => undefined), send: vi.fn(), close: vi.fn(), command: vi.fn(async () => "native-window"),
        onClosed: vi.fn((fn: () => void) => { view.closed = fn; }), closed: undefined as undefined | (() => void) };
      views.push(view); return view;
    }, prepareCopy });
  return { service, source, clients, views, prepareCopy, profiles };
}
describe("per-brain full-host ownership coordinator (inert)", () => {
  it("protects open rentals and retains their connection until termination succeeds", async () => {
    const f = fixture(), terminate = vi.fn();
    await f.service.open({ hostId: "1" });
    await expect(f.service.stopRental("1", 1, terminate)).rejects.toThrow("Close");
    f.views[0].closed();
    await expect(f.service.stopRental("1", 2, terminate)).rejects.toThrow("Refresh");
    expect(terminate).not.toHaveBeenCalled();
    terminate.mockRejectedValueOnce(new Error("offline"));
    await expect(f.service.stopRental("1", 1, terminate)).rejects.toThrow("offline");
    expect(f.source.remove).not.toHaveBeenCalled();
    await f.service.stopRental("1", 1, async () => {
      await expect(f.service.open({ hostId: "1" })).rejects.toThrow("stopping");
    });
    expect(f.source.remove).toHaveBeenCalledExactlyOnceWith("1", 1);
    await f.service.close();
  });
  it("leaves local context and profile browsing inert, without starting workers or connecting", async () => {
    const f = fixture(); expect(f.service.context(9)).toEqual({ mode: "local" });
    expect(await f.service.list()).toHaveLength(2); expect(f.clients).toHaveLength(0); expect(f.prepareCopy).not.toHaveBeenCalled();
    await expect(f.service.invoke(9, IPC.brain.get, ["local"])).rejects.toThrow("not bound");
  });
  it("binds simultaneous brain views to separate hosts and never exposes the saved token", async () => {
    const f = fixture();
    await Promise.all([f.service.open({ hostId: "1", brainId: "brain-one", page: "rcc" }), f.service.open({ hostId: "2", brainId: "brain-two" })]);
    for (const view of f.views) {
      expect(await f.service.invoke(view.id, IPC.brain.get, [view.context.brainId])).toBe(view.context.host.id);
      expect(f.service.context(view.id)).toEqual(view.context); expect(f.service.context(view.id).host).not.toHaveProperty("token");
      expect(JSON.stringify(view.context)).not.toContain("private-");
    }
    expect(f.prepareCopy).not.toHaveBeenCalled(); await f.service.close();
  });
  it("blocks a history opt-out before a legacy host can ignore it, without blocking normal backups", async () => {
    const f = fixture(); await f.service.open({ hostId: "1" });
    const id = f.views[0].id;
    await expect(f.service.invoke(id, IPC.brain.export, ["saved", "origin", undefined, false])).rejects.toThrow(/update.*host/i);
    expect(f.clients[0].call).not.toHaveBeenCalled();
    await f.service.invoke(id, IPC.brain.export, ["saved", "current", undefined, true]);
    await f.service.invoke(id, IPC.brain.export, ["saved", "current"]);
    expect(f.clients[0].call).toHaveBeenCalledTimes(2);
    await f.service.close();
  });
  it("sends the exact opt-out to a compatible host", async () => {
    const f = fixture(["export-without-raw-history-v1"]); await f.service.open({ hostId: "1" });
    await f.service.invoke(f.views[0].id, IPC.brain.export, ["saved", "origin", undefined, false]);
    expect(f.clients[0].call).toHaveBeenCalledExactlyOnceWith(IPC.brain.export, ["saved", "origin", undefined, false]);
    await f.service.close();
  });
  it("copies only after explicit request, uses the existing import operation, and retains source cleanup custody", async () => {
    const f = fixture(); await f.service.open({ hostId: "1", copyLocalBrainId: "local-brain", page: "rcc" }, 9);
    expect(f.prepareCopy).toHaveBeenCalledExactlyOnceWith("local-brain");
    expect(f.clients[0].call).toHaveBeenCalledExactlyOnceWith(IPC.brain.importFile, []);
    expect(f.views[0].context.brainId).toBe("server-copy");
    expect((await f.prepareCopy.mock.results[0]!.value).cleanup).toHaveBeenCalledOnce();
    await expect(f.service.open({ hostId: "2", copyLocalBrainId: "server-copy" }, f.views[0].id)).rejects.toThrow("not a local brain");
    await f.service.close();
  });
  it("keeps disconnection and uncertain operations visible, never invoking another backend", async () => {
    const f = fixture(); await f.service.open({ hostId: "1", brainId: "brain-one" });
    f.clients[0].call.mockRejectedValueOnce(new Error("uncertain remote outcome"));
    await expect(f.service.invoke(f.views[0].id, IPC.chat.send, ["brain-one", "text"])).rejects.toThrow("uncertain");
    f.clients[0].error();
    await expect(f.service.invoke(f.views[0].id, IPC.chat.send, [])).rejects.toThrow("no local fallback");
    expect(f.clients).toHaveLength(1); expect(f.clients[0].call).toHaveBeenCalledOnce();
    expect(f.views[0].send).toHaveBeenCalledWith(IPC.remoteHosting.connection, { connected: false, hostName: "Server 1" });
    await f.service.close();
  });
  it("keeps window controls local, job status remote, and profile edits blocked while a bound view exists", async () => {
    const f = fixture(); await f.service.open({ hostId: "1", brainId: "brain-one" }); const view = f.views[0];
    expect(await f.service.window(view.id, IPC.window.minimize, [])).toBe("native-window");
    expect(await f.service.window(view.id, IPC.window.workStatus, [])).toBe("1");
    await expect(f.service.save({ ...f.profiles.get("1")!, token: "new-token" } as RemoteHostProfile)).rejects.toThrow("Close");
    await expect(f.service.remove("1", 1)).rejects.toThrow("Close");
    view.closed(); expect(f.service.context(view.id)).toEqual({ mode: "local" });
    await f.service.remove("1", 1); expect(f.source.remove).toHaveBeenCalledWith("1", 1); await f.service.close();
  });
  it("a connection check has no brain, file, view, or rental effect", async () => {
    const f = fixture(); expect((await f.service.check("1")).hostName).toBe("Server 1");
    expect(f.clients[0].close).toHaveBeenCalledOnce(); expect(f.clients[0].call).not.toHaveBeenCalled();
    expect(f.views).toHaveLength(0); expect(f.prepareCopy).not.toHaveBeenCalled();
  });
});
