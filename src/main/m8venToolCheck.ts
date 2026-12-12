import type { M8venReport } from "../shared/mcpLibrary";
import { M8VEN_TOOL_CHECK } from "../shared/mcpPresets";
import { readMcpRpcResponse } from "./mcpStream";

// Only public, unversioned package names and unambiguous GitHub repository roots.
export function m8venIdentifier(repository?: string, packages: string[] = []): string | undefined {
  if (repository && /^github\.com\/[a-z0-9][a-z0-9-]{0,38}\/[\w.-]{1,100}$/i.test(repository)
      && !/\/\.{1,2}$/.test(repository)) return "https://" + repository;
  const npm = packages.filter(value => /^npm: (?:@[a-z0-9][\w.-]*\/)?[a-z0-9][\w.-]*$/i.test(value) && value.length <= 219);
  return npm.length === 1 ? npm[0]!.slice(5) : undefined;
}

function object(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
}

/** User-initiated public metadata lookup. No configured MCP session, auth, model, or server callbacks. */
export async function checkM8ven(identifier: string, signal: AbortSignal, fetcher: typeof fetch = fetch): Promise<M8venReport> {
  const version = "2025-06-18";
  const headers: Record<string, string> = { accept: "application/json, text/event-stream", "content-type": "application/json" };
  const post = async (method: string, params: unknown, id?: string) => {
    const response = await fetcher(M8VEN_TOOL_CHECK, { method: "POST", redirect: "error", credentials: "omit",
      headers: { ...headers }, signal, body: JSON.stringify({ jsonrpc: "2.0", id, method, params }) });
    if (!response.ok || !id) {
      await response.body?.cancel().catch(() => undefined);
      if (!response.ok) throw new Error("M8ven is unavailable.");
      return;
    }
    const message = await readMcpRpcResponse(response, id, 128 * 1024, undefined, signal);
    const result = object(message.result);
    if (!result || result.isError) throw new Error("M8ven could not check this listing.");
    if (method === "initialize") {
      if (result.protocolVersion !== version || !object(object(result.capabilities)?.tools)) throw new Error("Unsupported M8ven server.");
      headers["MCP-Protocol-Version"] = version;
      const session = response.headers.get("mcp-session-id");
      if (session) headers["Mcp-Session-Id"] = session;
    }
    return result;
  };
  await post("initialize", { protocolVersion: version, capabilities: {}, clientInfo: { name: "MCP-Library", version: "1.0.0" } }, "init");
  await post("notifications/initialized", {});
  const result = await post("tools/call", { name: "check_tool", arguments: { identifier, detail: "summary" } }, "check");
  const data = object(result?.structuredContent);
  if (!data || data.identifier !== identifier || data.error) throw new Error("M8ven returned no matching report.");
  const link = data.detail_url ?? data.listing_url;
  // Do not forward raw tool output, instructions, arbitrary links or a grade for an unfinished check.
  const report: M8venReport = { identifier };
  if (typeof link === "string" && /^https:\/\/m8ven\.ai\/mcp\/[\w~-][\w.~-]*(?:\/[\w~-][\w.~-]*)?\/?$/.test(link)) report.reportUrl = link;
  if (data.verdict === "pending") report.verdict = "Pending";
  else if (data.verdict !== "not_mcp" && data.verdict !== "mcp_sdk") {
    const grade = data.grade ?? data.trust_grade;
    if (typeof grade === "string" && /^[ABCDF]$/.test(grade)) report.grade = grade;
    if (typeof data.verdict_label === "string" && /^[a-zA-Z -]{1,32}$/.test(data.verdict_label)) report.verdict = data.verdict_label;
  }
  return report;
}
