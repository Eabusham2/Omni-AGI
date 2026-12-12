import dns from "node:dns";
import { once } from "node:events";
import { readFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo, Socket } from "node:net";
import { resolve } from "node:path";
import { afterEach, describe, expect, it, onTestFinished, vi } from "vitest";
import {
  assertSafeRemoteUrl,
  safeFetch
} from "../src/main/brainService";
import { webLearningUrlAllowed } from "../src/renderer/src/remoteUrlPolicy";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

async function ipv4Endpoint() {
  const received: { socket: Socket; method?: string; host?: string; body: string }[] = [];
  const server = createServer(async (request, response) => {
    let body = "";
    for await (const chunk of request) body += chunk;
    received.push({ socket: request.socket, method: request.method, host: request.headers.host, body });
    if (request.url === "/drop") request.socket.destroy();
    else response.end("ok");
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  onTestFinished(() => new Promise<void>((resolve) => {
    server.close(() => resolve());
    server.closeAllConnections();
  }));
  const { port } = server.address() as AddressInfo;
  return { url: new URL(`http://localhost:${port}/`), received };
}

describe("remote and loopback web-learning URL policy", () => {
  it("admits only explicit 127/8, ::1, and safely resolved localhost over HTTP", async () => {
    const local = { allowLoopback: true } as const;
    await expect(assertSafeRemoteUrl(
      new URL("http://127.0.0.2:41839/index.html"),
      local
    )).resolves.toBe("loopback");
    await expect(assertSafeRemoteUrl(
      // WHATWG canonicalizes this decimal IPv4 spelling to 127.0.0.1.
      new URL("http://2130706433:41839/index.html"),
      local
    )).resolves.toBe("loopback");
    await expect(assertSafeRemoteUrl(
      new URL("http://[0:0:0:0:0:0:0:1]:41839/index.html"),
      local
    )).resolves.toBe("loopback");
    await expect(assertSafeRemoteUrl(
      new URL("http://localhost.:41839/index.html"),
      {
        allowLoopback: true,
        resolveHostname: async () => ["127.8.9.10", "::1"]
      }
    )).resolves.toBe("loopback");

    await expect(assertSafeRemoteUrl(
      new URL("http://localhost:41839/index.html"),
      {
        allowLoopback: true,
        resolveHostname: async () => ["127.0.0.1", "10.0.0.4"]
      }
    )).rejects.toThrow(/exclusively to 127\/8 or ::1/i);
    await expect(assertSafeRemoteUrl(
      new URL("http://127.0.0.1:41839/index.html")
    )).rejects.toThrow(/loopback network URLs are not allowed/i);
  });

  it("rejects private, encoded-host, suffix, and IPv6-mapped bypasses", async () => {
    const blocked = [
      "http://10.0.0.1/private",
      "http://192.168.1.2/private",
      "http://127.0.0.1.evil.example/private",
      "http://localhost.evil.example/private",
      "http://[::ffff:127.0.0.1]/private",
      "http://[fe80::1]/private",
      "http://[::]/private"
    ];
    for (const value of blocked) {
      await expect(assertSafeRemoteUrl(new URL(value), {
        allowLoopback: true,
        resolveHostname: async () => ["93.184.216.34"]
      }), value).rejects.toThrow();
    }
    await expect(assertSafeRemoteUrl(
      new URL("https://[::ffff:127.0.0.1]/private"),
      { allowLoopback: true }
    )).rejects.toThrow(/private or reserved/i);
    await expect(assertSafeRemoteUrl(
      new URL("https://192.0.2.9/documentation"),
      { allowLoopback: true }
    )).rejects.toThrow(/private or reserved/i);
    await expect(assertSafeRemoteUrl(
      new URL("https://example.test/resource"),
      { resolveHostname: async () => ["93.184.216.34"] }
    )).resolves.toBe("remote");
  });

  it("blocks remote redirects into loopback before issuing the second request", async () => {
    const fetchMock = vi.fn(async (_url: URL, _init: RequestInit) => new Response(null, {
      status: 302,
      headers: { Location: "http://2130706433:41839/admin" }
    }));
    await expect(safeFetch(
      new URL("https://93.184.216.34/start"),
      {},
      5,
      { allowLoopback: true, request: async (url, init) => fetchMock(url, init) }
    )).rejects.toThrow(/remote URL redirect cannot target a loopback/i);
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it("allows a user-started loopback crawl to follow a validated loopback redirect", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response(null, {
        status: 302,
        headers: { Location: "http://127.0.0.2:41839/final" }
      }))
      .mockResolvedValueOnce(new Response("local source", { status: 200 }));
    const response = await safeFetch(
      new URL("http://127.0.0.1:41839/start"),
      {},
      5,
      { allowLoopback: true, request: async (url, init) => fetchMock(url, init) }
    );
    expect(response.status).toBe(200);
    await expect(response.text()).resolves.toBe("local source");
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("binds every redirect hop to the complete set approved by that hop's DNS decision", async () => {
    const resolveHostname = vi.fn(async (hostname: string) =>
      hostname === "first.example" ? ["93.184.216.34", "8.8.8.8"] : ["1.1.1.1"]);
    const request = vi.fn(async (url: URL, _init: RequestInit, addresses: readonly string[]) =>
      url.hostname === "first.example"
        ? new Response(null, { status: 302, headers: { Location: "https://second.example/final" } })
        : new Response(`${url.hostname} via ${addresses.join(",")}`, { status: 200 }));

    const response = await safeFetch(new URL("https://first.example/start"), {}, 5, {
      resolveHostname,
      request
    });

    await expect(response.text()).resolves.toBe("second.example via 1.1.1.1");
    expect(resolveHostname.mock.calls).toEqual([["first.example"], ["second.example"]]);
    expect(request.mock.calls.map((call) => call[2])).toEqual([["93.184.216.34", "8.8.8.8"], ["1.1.1.1"]]);
  });

  it.each(["::1", "127.0.0.2"])("falls back from unreachable %s without re-resolving or repeating a POST", async (first) => {
    const { url, received } = await ipv4Endpoint();
    const resolveHostname = vi.fn(async () => [first, "127.0.0.1"]);
    const lookup = vi.spyOn(dns, "lookup");
    const response = await safeFetch(url, { method: "POST", body: "only once" }, 0, {
      allowLoopback: true, resolveHostname
    });
    await expect(response.text()).resolves.toBe("ok");
    expect(resolveHostname).toHaveBeenCalledOnce();
    expect(lookup).not.toHaveBeenCalled();
    expect(received).toMatchObject([{ method: "POST", host: url.host, body: "only once" }]);
  });

  it("never resubmits a POST when a connected peer closes without a response", async () => {
    const { url, received } = await ipv4Endpoint();
    await expect(safeFetch(new URL("/drop", url), { method: "POST", body: "once" }, 0, {
      allowLoopback: true, resolveHostname: async () => ["127.0.0.1", "::1"]
    })).rejects.toMatchObject({ code: "ECONNRESET" });
    expect(received).toMatchObject([{ method: "POST", body: "once" }]);
  });

  it("reuses a socket only while the origin and approved address set match", async () => {
    const { url, received } = await ipv4Endpoint();
    for (const addresses of [["127.0.0.1"], ["127.0.0.1"], ["127.0.0.1", "::1"]]) {
      const response = await safeFetch(url, {}, 0, { allowLoopback: true, resolveHostname: async () => addresses });
      await response.text();
    }
    expect(received).toHaveLength(3);
    expect(received[1]!.socket).toBe(received[0]!.socket);
    expect(received[2]!.socket).not.toBe(received[0]!.socket);
  });

  it("rejects the entire DNS decision if any fallback address is private", async () => {
    const request = vi.fn(async () => new Response("unexpected"));
    await expect(safeFetch(new URL("https://mixed.example/"), {}, 0, {
      resolveHostname: async () => ["93.184.216.34", "10.0.0.3"], request
    })).rejects.toThrow(/private or reserved/i);
    expect(request).not.toHaveBeenCalled();
  });

  it("keeps Build and Data URL affordances aligned with the main policy", () => {
    for (const value of [
      "https://docs.example.com",
      "http://127.0.0.42:41839/index.html",
      "http://127.1:41839/index.html",
      "http://2130706433:41839/index.html",
      "http://[::1]:41839/index.html",
      "http://localhost.:41839/index.html"
    ]) {
      expect(webLearningUrlAllowed(value), value).toBe(true);
    }
    for (const value of [
      "http://example.com",
      "http://10.0.0.1",
      "http://127.0.0.1.evil.example",
      "http://localhost.evil.example",
      "http://[::ffff:127.0.0.1]",
      "ftp://127.0.0.1/file",
      "https://user:secret@example.com"
    ]) {
      expect(webLearningUrlAllowed(value), value).toBe(false);
    }

    const app = readFileSync(
      resolve(import.meta.dirname, "../src/renderer/src/App.tsx"),
      "utf8"
    );
    expect(app).toContain("if (!webLearningUrlAllowed(url)) return;");
    expect(app).toContain("disabled={!webLearningUrlAllowed(webDraft)}");
    expect(app).not.toContain('disabled={!/^https:\\/\\//i.test(webDraft.trim())}');
  });
});
