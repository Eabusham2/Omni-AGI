import type { ActionEvent, StructuredAction } from "../../shared/types";
import { conciseUiMessage } from "./uiPresentation";
import { mcpTaskFromAction } from "./mcpTaskPresentation";

/** A presentation hint only. Main-owned lookup still authorizes the opaque view. */
export function chatActionMcpAppViewId(event: ActionEvent): string | undefined {
  if (event.state !== "complete" || event.execution?.state !== "complete" || !event.action.toolId?.startsWith("mcp.")) return undefined;
  const projection = event.mcpAppView;
  if (projection?.brainId === event.brainId && projection.toolId === event.action.toolId && projection.savedArtifact === true &&
      projection.untrusted === true && /^[a-f0-9]{64}$/.test(projection.artifactSha256) && /^[a-zA-Z0-9-]{1,128}$/.test(projection.id)) return projection.id;
  if (event.execution.toolId !== event.action.toolId || event.execution.action !== event.action.action) return undefined;
  const object = (value: unknown): Record<string, unknown> | undefined => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
  const task = mcpTaskFromAction(event);
  const output = task?.format === "omni-mcp-task-outcome" ? task.observedResult : event.execution.output;
  const descriptor = object(object(object(output)?._meta)?.["omni/mcpApp"]);
  if (!descriptor || descriptor.brainId !== event.brainId || descriptor.toolId !== event.action.toolId || descriptor.untrusted !== true) return undefined;
  return typeof descriptor.id === "string" && /^[a-zA-Z0-9-]{1,128}$/.test(descriptor.id) ? descriptor.id : undefined;
}

export function chatActionCancellationTarget(
  event: ActionEvent,
  turnId?: string
): { kind: "modality-job" | "tool-turn"; id: string } |
   { kind: "inline-action"; id: string; turnId: string } | undefined {
  if (event.state !== "running") return undefined;
  if (event.runtimeJobId) return { kind: "modality-job", id: event.runtimeJobId };
  if (event.action.kind === "imagine" || event.action.toolId === "modality.imagine") {
    return turnId && event.inlineGenerationOwned && event.neuralActionId
      ? { kind: "inline-action", id: event.id, turnId } : undefined;
  }
  if (turnId && event.action.toolId && event.action.action && event.action.kind !== "evolve") {
    return { kind: "tool-turn", id: turnId };
  }
  // Never fall back to brain-wide cancellation from an individual action card.
  return undefined;
}

const stateLabels: Record<ActionEvent["state"], string> = {
  proposed: "Ready",
  "approval-required": "Needs approval",
  running: "In progress",
  complete: "Done",
  failed: "Failed",
  stopped: "Stopped"
};

const kindLabels: Record<StructuredAction["kind"], string> = {
  talk: "Message",
  tool: "Tool action",
  imagine: "Imagination",
  agent: "Agent",
  ponder: "Pondering",
  learn: "Learning",
  evolve: "Self-improvement",
  stop: "Stopped"
};

function modalityLabel(action: StructuredAction): string | null {
  const modality = action.arguments.modality;
  if (modality === "image") return "Image imagination";
  if (modality === "audio") return "Sound imagination";
  if (modality === "video") return "Video imagination";
  return null;
}

/** Plain-language copy for the compact chat timeline. Protocol identifiers
 * remain available in Trace, but never leak into the basic conversation UI. */
export function chatActionTitle(action: StructuredAction): string {
  if (action.kind === "imagine") return modalityLabel(action) ?? "Imagination";
  if (action.toolId === "studio.ui" && action.action === "open-creativity") {
    return "Creativity";
  }
  if (action.kind === "tool") {
    if (action.toolId === "brain.history") return "Conversation history";
    if (action.toolId === "rag") return action.action === "folder" ? "RAG folder search" : action.action === "page" ? "RAG webpage lookup" : "RAG web search";
    if (action.toolId?.startsWith("web.")) return "Web access";
    if (
      action.toolId === "system.files" ||
      action.toolId === "windows.files" ||
      action.toolId?.startsWith("files.")
    ) return "File access";
    if (action.toolId?.startsWith("browser.")) return "Browser action";
    if (
      action.toolId === "system.shell" ||
      action.toolId === "windows.powershell"
    ) return "System shell";
    if (action.toolId?.startsWith("code.") || action.toolId?.startsWith("shell.")) {
      return "Computer action";
    }
  }
  return kindLabels[action.kind] ?? "Action";
}

export function chatActionStateLabel(state: ActionEvent["state"]): string {
  return stateLabels[state] ?? "Updated";
}

/** A pending permission belongs to its action, not the last unrelated status. */
export function chatApprovalStatus(label: string, expiresAt: string | undefined, nowMs: number): string {
  const heading = `${label.replace(/ proposed in chat$/, "")} · needs approval`;
  const deadline = expiresAt ? Date.parse(expiresAt) : NaN;
  if (!Number.isFinite(deadline) || !Number.isFinite(nowMs)) return heading;
  const seconds = Math.max(0, Math.ceil((deadline - nowMs) / 1_000));
  const hours = Math.floor(seconds / 3600), minutes = Math.floor(seconds % 3600 / 60);
  return `${heading} · ${hours ? `${hours}h ` : ""}${minutes || hours ? `${minutes}m ` : ""}${seconds % 60}s remaining`;
}

/** Keep the concrete web request visible in the collapsed timeline card so a
 * person can see what the brain is searching without opening raw JSON. */
export function chatActionSearchActivity(
  action: StructuredAction,
  state: ActionEvent["state"]
): string | null {
  if (action.kind !== "tool" || action.toolId !== "web.search") return null;
  const candidate = [
    action.arguments.query,
    action.arguments.q,
    action.arguments.search,
    action.arguments.url
  ].find((value) => typeof value === "string" && value.trim().length > 0);
  if (typeof candidate !== "string") return null;
  const value = candidate.replace(/\s+/g, " ").trim();
  const bounded = value.length > 120 ? `${value.slice(0, 119).trimEnd()}…` : value;
  const verb = state === "running"
    ? "Searching"
    : state === "complete"
      ? "Searched"
      : "Search";
  return `${verb} “${bounded}”`;
}

/** Remove the two legacy protocol strings that were most visible during live
 * testing. Unknown diagnostic identifiers are replaced with plain action copy
 * instead of being prettified and accidentally exposed. */
export function cleanChatActionStatus(
  value: string | undefined,
  action?: StructuredAction
): string {
  if (!value) return action ? chatActionTitle(action) : "Action update";
  const cleaned = conciseUiMessage(value, action ? chatActionTitle(action) : "Action update")
    .replace(/\bponder\.ponder\b/gi, "Pondering")
    .replace(/\bstudio\.ui[/.]open-creativity\b/gi, "Creativity")
    .replace(/\bopen-creativity\b/gi, "Creativity")
    .trim();
  if (/\b[a-z][\w-]*(?:\.[a-z][\w-]*)+(?:\s*[·:/]\s*[\w-]+)?\b/i.test(cleaned)) {
    return action ? chatActionTitle(action) : "Action update";
  }
  return cleaned;
}
