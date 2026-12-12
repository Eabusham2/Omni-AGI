import { Agent as HttpAgent, request as httpRequest, type IncomingMessage, type RequestOptions } from "node:http";
import { Agent as HttpsAgent, request as httpsRequest } from "node:https";
import { isIP, type Socket } from "node:net";
import { Readable } from "node:stream";
import type { ReadableStream as NodeReadableStream } from "node:stream/web";
import {
  createBrotliDecompress,
  createGunzip,
  createInflate
} from "node:zlib";

// Node normally pools by origin, without accounting for a custom lookup.
// Partition both sockets and TLS sessions by the full approved address set.
type BoundOptions = RequestOptions & { addressKey?: string };
function pinnedAgent(agent: HttpAgent): HttpAgent {
  const getName = agent.getName.bind(agent);
  agent.getName = (options: BoundOptions = {}) => {
    if (!options.addressKey) throw new Error("Missing approved remote addresses.");
    return `${getName(options)}|${options.addressKey}`;
  };
  return agent;
}

const pool = { keepAlive: true, timeout: 5_000, maxFreeSockets: 4, maxTotalSockets: 128, autoSelectFamily: true };
const httpAgent = pinnedAgent(new HttpAgent(pool));
const httpsAgent = pinnedAgent(new HttpsAgent(pool));

function canonicalAddress(address: string): string {
  const normalized = address
    .replace(/^\[|\]$/g, "")
    .split("%", 1)[0]!
    .toLocaleLowerCase();
  if (isIP(normalized) === 4) return normalized;
  if (isIP(normalized) === 6) {
    return new URL(`http://[${normalized}]/`).hostname.slice(1, -1);
  }
  throw new Error("The approved remote address is not an IP address.");
}

function decodedResponseBody(response: IncomingMessage): Readable {
  let stream: Readable = response;
  const encodings = String(response.headers["content-encoding"] ?? "")
    .split(",")
    .map((value) => value.trim().toLocaleLowerCase())
    .filter((value) => value && value !== "identity");
  if (!encodings.every((value) => ["br", "deflate", "gzip", "x-gzip"].includes(value))) {
    return stream;
  }
  for (const encoding of encodings.reverse()) {
    stream = stream.pipe(
      encoding === "br"
        ? createBrotliDecompress()
        : encoding === "deflate"
          ? createInflate()
          : createGunzip()
    );
  }
  return stream;
}

function responseHeaders(message: IncomingMessage): Headers {
  const headers = new Headers();
  for (let index = 0; index < message.rawHeaders.length; index += 2) {
    headers.append(message.rawHeaders[index]!, message.rawHeaders[index + 1]!);
  }
  return headers;
}

function knownBodyLength(body: BodyInit | null | undefined): number | undefined {
  if (typeof body === "string") return Buffer.byteLength(body);
  if (body instanceof URLSearchParams) return Buffer.byteLength(body.toString());
  if (body instanceof Blob) return body.size;
  if (body instanceof ArrayBuffer) return body.byteLength;
  if (ArrayBuffer.isView(body)) return body.byteLength;
  return undefined;
}

/**
 * Node can try alternate approved addresses while connecting a single socket.
 * Never retry the HTTP request itself: a POST may already have taken effect.
 */
export async function fetchBoundToAddresses(
  url: URL,
  init: RequestInit,
  approvedAddresses: readonly string[]
): Promise<Response> {
  const approved = new Set(approvedAddresses.map(canonicalAddress));
  const originalHostname = url.hostname.replace(/^\[|\]$/g, "");
  // Literal hosts bypass Node's lookup hook entirely.
  if (!approved.size || (isIP(originalHostname) && !approved.has(canonicalAddress(originalHostname)))) {
    throw new Error("The URL does not have an approved remote address.");
  }
  const candidates = Array.from(approved, address => ({ address, family: isIP(address) }));
  const request = new Request(url, { ...init, redirect: "manual" });
  const headers = new Headers(request.headers);
  // A caller cannot replace the hostname whose DNS and certificate policy was checked.
  headers.set("host", url.host);
  if (!headers.has("accept-encoding")) headers.set("accept-encoding", "br, gzip, deflate");
  const bodyLength = knownBodyLength(init.body);
  if (bodyLength !== undefined && !headers.has("content-length")) {
    headers.set("content-length", String(bodyLength));
  }
  const serializedHeaders: Record<string, string> = {};
  headers.forEach((value, name) => { serializedHeaders[name] = value; });

  request.signal.throwIfAborted();
  return new Promise<Response>((resolve, reject) => {
    let settled = false;
    let response: IncomingMessage | undefined;
    const cleanup = (): void => request.signal.removeEventListener("abort", abort);
    const fail = (error: Error): void => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(error);
    };
    const options: BoundOptions = {
      protocol: url.protocol,
      // Retain the real hostname for Host, SNI and Node's certificate check.
      hostname: originalHostname,
      port: url.port ? Number(url.port) : undefined,
      path: `${url.pathname}${url.search}`,
      method: request.method,
      headers: serializedHeaders,
      agent: url.protocol === "https:" ? httpsAgent : httpAgent,
      addressKey: [...approved].sort().join(","),
      lookup: (_host, { all }, callback) => {
        if (all) process.nextTick(callback, null, candidates);
        else process.nextTick(callback, null, candidates[0]!.address, candidates[0]!.family);
      },
      ...(url.protocol === "https:" ? { rejectUnauthorized: true } : {})
    };
    const receive = (message: IncomingMessage): void => {
      response = message;
      message.once("close", cleanup);
      const status = message.statusCode ?? 500;
      const noBody = request.method === "HEAD" || [204, 205, 304].includes(status);
      const body = noBody
        ? null
        : Readable.toWeb(decodedResponseBody(message)) as unknown as ReadableStream<Uint8Array>;
      const result = new Response(body, {
        status,
        statusText: message.statusMessage,
        headers: responseHeaders(message)
      });
      Object.defineProperty(result, "url", { configurable: true, value: url.href });
      settled = true;
      resolve(result);
    };
    const outgoing = url.protocol === "https:"
      ? httpsRequest(options, receive)
      : httpRequest(options, receive);
    const abort = (): void => {
      const reason = request.signal.reason;
      outgoing.destroy(reason instanceof Error ? reason : new DOMException("The request was aborted.", "AbortError"));
      response?.destroy(reason instanceof Error ? reason : undefined);
    };
    outgoing.once("error", fail);
    request.signal.addEventListener("abort", abort, { once: true });
    if (request.signal.aborted) {
      abort();
      return;
    }
    outgoing.once("socket", (socket: Socket) => {
      const verifyPeer = (): void => {
        try {
          if (!socket.remoteAddress || !approved.has(canonicalAddress(socket.remoteAddress))) {
            outgoing.destroy(new Error("The connected peer did not match the approved remote address."));
          }
        } catch (error) {
          outgoing.destroy(error instanceof Error ? error : new Error("The connected peer address was invalid."));
        }
      };
      if (socket.connecting) socket.once("connect", verifyPeer);
      else verifyPeer();
    });
    if (!request.body) {
      outgoing.end();
      return;
    }
    const body = Readable.fromWeb(request.body as unknown as NodeReadableStream<Uint8Array>);
    body.once("error", (error) => outgoing.destroy(error));
    body.pipe(outgoing);
  });
}
