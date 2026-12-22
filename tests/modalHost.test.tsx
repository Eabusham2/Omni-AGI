import { resolve } from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { checkedModalRequest, startModalHost, stopModalHost } from "../src/main/modalHost";
import { ModalHostControls } from "../src/renderer/src/RemoteHostingControls";
import { type RemoteHostSaveRequest, isModalTunnel } from "../src/shared/remoteHosting";

const request = { gpu: "L4", ram: 16, minutes: 60 };
const path = resolve("example.deb");
const receipt = { id: "sb-inert", endpoint: "https://session.w.modal.host" };

describe("desktop Modal rental", () => {
  it("renders an inert, bounded rental chooser with an export warning", () => {
    const start = vi.fn();
    const html = renderToStaticMarkup(<ModalHostControls disabled={false} starting={false} onStart={start} />);
    for (const label of ["Modal.com", "L4", "H100", "16 GiB", "1 h", "Export", "Choose package"]) expect(html).toContain(label);
    expect(start).not.toHaveBeenCalled();
  });
  it("keeps the generated credential out of command arguments and public profiles", async () => {
    const run = vi.fn(async (_args: string[], _token: string) => receipt);
    const save = vi.fn(async ({ name, endpoint }: RemoteHostSaveRequest) =>
      ({ id: "local", name, endpoint, hasCredential: true, revision: 1 }));
    const result = await startModalHost(request, path, run, save);
    const [args, token] = run.mock.calls[0];
    expect(args).toEqual(["--package", path, "--gpu", "L4", "--minutes", "60", "--ram", "16"]);
    expect(token).toMatch(/^[A-Za-z0-9_-]{43}$/);
    expect(save.mock.calls[0][0].token).toBe(token);
    expect(JSON.stringify(result)).not.toContain(token);
    expect(result.endpoint).toBe(receipt.endpoint);
  });
  it("rejects arbitrary configuration, non-package uploads and non-Modal destinations", async () => {
    const run = vi.fn();
    for (const overrides of [{ gpu: "--stop" }, { ram: 999 }, { minutes: 0 }, { command: "example" }])
      expect(() => checkedModalRequest({ ...request, ...overrides })).toThrow();
    await expect(startModalHost(request, resolve("brain.omni"), run, vi.fn())).rejects.toThrow();
    for (const endpoint of ["https://x.modal.host.example", "https://user@x.modal.host", "http://x.modal.host"]) {
      expect(isModalTunnel(endpoint)).toBe(false);
      await expect(stopModalHost({ endpoint, token: "a".repeat(43) }, run)).rejects.toThrow();
    }
    expect(run).not.toHaveBeenCalled();
  });
  it("stops the matching session on profile failure and requires a positive stop receipt", async () => {
    const run = vi.fn().mockResolvedValueOnce(receipt).mockResolvedValueOnce({ stopped: true });
    await expect(startModalHost(request, path, run, vi.fn().mockRejectedValue(new Error()))).rejects.toThrow(/was stopped/);
    expect(run.mock.calls[1]).toEqual([["--stop", receipt.endpoint], run.mock.calls[0][1]]);
    await expect(stopModalHost({ ...receipt, token: "a".repeat(43) }, async () => ({}))).rejects.toThrow(/not confirmed/);
  });
});
