import type { ActionEvent } from "../../shared/types";
import type { FileEditPreview } from "../../shared/fileTools";
import { chatActionTitle } from "./chatActionPresentation";
import { nativeUnlearningStatusLabel } from "../../shared/nativeUnlearning";
import type { ToolDescription } from "../../shared/toolDescriptions";
import type { IconName } from "./iconNames";
import { mcpTaskFromAction } from "./mcpTaskPresentation";
import { normalizeToolIcon, type ToolIcon } from "../../shared/toolIcons";

const FILE_TOOLS = new Set(["system.files", "windows.files"]);
const PREVIEW_LIMIT = 65_536;
const record = (value: unknown): Record<string, unknown> | undefined =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
const text = (value: unknown, limit = 180): string | undefined => typeof value === "string" && value.trim()
  ? value.replace(/[\u0000-\u001f\u007f\p{Bidi_Control}]/gu, " ").trim().slice(0, limit) : undefined;

/** Only the matching recorded result supplies completed content; proposed arguments
 * describe intent, never proof that a file changed or an agent received a message. */
export function completedToolOutput(event: ActionEvent): Record<string, unknown> | undefined {
  const execution = event.execution;
  return event.state === "complete" && execution?.state === "complete" &&
    execution.toolId === event.action.toolId && execution.action === event.action.action
    ? record(execution.output) : undefined;
}

export type ChatToolDescription = Pick<ToolDescription, "id" | "label"> & {
  actionTitles?: Record<string, string>; icon?: ToolIcon; actionIcons?: Record<string, ToolIcon>;
};
type ActivityWords = readonly [request: string, running: string, done: string];
const CLOCK_TOOLS = new Set(["system.time", "studio.stopwatch", "studio.schedule"]);
const OBSERVED_STATES: Record<string, string> = {
  queued: "Queued", pending: "Pending", running: "In progress", working: "In progress", preparing: "Preparing",
  started: "Started", learning: "Learning", generating: "In progress", paused: "Paused", interrupted: "Interrupted",
  stopped: "Stopped", cancelled: "Cancelled", canceled: "Cancelled", failed: "Reported error", error: "Reported error",
  blocked: "Blocked", unavailable: "Unavailable", disabled: "Disabled", partial: "Needs review", unresolved: "Needs review",
  "review-required": "Needs review", "approval-required": "Needs approval", "input-required": "Needs input", retained: "Needs review",
  "outcome-unknown": "Outcome unknown", "needs-configuration": "Needs configuration", "not-configured": "Needs configuration", unconfigured: "Needs configuration",
  "superseded-by-user-edit": "Superseded", "installed-without-registered-tools": "No tools registered"
};
function disposition(event: ActionEvent, output: Record<string, unknown>): { label?: string; blocksCompletion: boolean } {
  if (event.action.toolId === "studio.configure" && (output.allowed === false || output.requiresUserAction === true))
    return { label: output.allowed === false ? "Needs resources" : "Needs input", blocksCompletion: true };
  if (event.action.toolId === "studio.schedule") {
    if (output.format === "omni-self-wait-superseded") return { label: "Superseded", blocksCompletion: true };
    if (output.format === "omni-self-wait-retired") return { label: "Wait ended", blocksCompletion: true };
    if (output.format === "omni-self-wait") return { label: "Waiting", blocksCompletion: false };
  }
  const remote = mcpTaskFromAction(event);
  if (remote?.format === "omni-mcp-task") {
    const status = remote.record.remote?.status;
    return { label: status === "completed" ? "Result available" : status === "failed" ? "Remote error" : status === "cancelled" ? "Cancelled"
      : status === "input_required" ? "Needs input" : remote.record.creation === "accepted" ? "In progress" : "Needs review", blocksCompletion: true };
  }
  if (remote?.format === "omni-mcp-task-outcome") return { label: remote.kind === "rpc-error" ? "Remote error" : "Result received", blocksCompletion: remote.kind === "rpc-error" };
  const failure = output.error;
  if (output.ok === false || output.success === false || output.isError === true || failure === true ||
      typeof failure === "string" && !!failure.trim() || record(failure)) return { label: "Reported error", blocksCompletion: true };
  if (output.configured === false) return { label: "Needs configuration", blocksCompletion: true };
  if (output.connected === false) return { label: "Needs connection", blocksCompletion: true };
  if (output.available === false) return { label: "Unavailable", blocksCompletion: true };
  if (output.paused === true || output.resourcePaused === true) return { label: "Paused", blocksCompletion: true };
  if (output.complete === false || output.completed === false) return { label: "Pending", blocksCompletion: true };
  if (event.action.toolId === "studio.tools" && (output.enabled === false || output.instanceEnabled === false))
    return { label: "Disabled", blocksCompletion: true };
  if (["system.shell", "windows.powershell", "code.execute"].includes(event.action.toolId ?? "") && typeof output.exitCode === "number" && output.exitCode !== 0)
    return { label: `Exit code ${output.exitCode}`, blocksCompletion: true };
  const data = record(output.data);
  const state = event.action.toolId === "integration.calendar" && output.format === "omni-calendar" && typeof data?.operationId === "string"
    ? data.state : output.state ?? (typeof output.status === "string" ? output.status : record(output.status)?.state);
  const key = typeof state === "string" ? state.toLocaleLowerCase().replace(/_/g, "-") : "";
  const label = Object.hasOwn(OBSERVED_STATES, key) ? OBSERVED_STATES[key] : undefined;
  // A stopwatch's running/paused state or a cancelled schedule is the actual
  // requested product state, not evidence that its management command failed.
  if (label && CLOCK_TOOLS.has(event.action.toolId ?? "") && ["queued", "pending", "running", "paused", "cancelled", "stopped"].includes(key))
    return { label, blocksCompletion: false };
  if (!label && key === "active" && event.action.toolId === "studio.schedule")
    return { label: event.action.action?.startsWith("watch") ? "Watching" : "Scheduled", blocksCompletion: false };
  if (output.operationComplete === false && !label) return { label: "Pending", blocksCompletion: true };
  return { label, blocksCompletion: !!label };
}

/** Observed work state, not a replacement for failed/stopped/Ask action badges. */
export function chatToolActivityStateLabel(event: ActionEvent): string | undefined {
  const output = completedToolOutput(event);
  return output ? disposition(event, output).label : undefined;
}

const WORDS: Record<string, Record<string, ActivityWords>> = {
  "brain.history": { read: ["Read chat", "Reading chat", "Read chat"], search: ["Search chat", "Searching chat", "Searched chat"] },
  rag: {
    folder: ["Search the RAG folder", "Searching the RAG folder", "Searched the RAG folder"],
    page: ["Read a webpage for references", "Reading a webpage for references", "Read a webpage for references"],
    search: ["Search the web for references", "Searching the web for references", "Searched the web for references"]
  },
  "web.search": { search: ["Search the web", "Searching the web", "Searched the web"] },
  "web.fetch": { fetch: ["Read webpage", "Reading webpage", "Read webpage"],
    "inspect-image": ["Inspect web image", "Inspecting web image", "Inspected web image"] },
  "system.time": { now: ["Check current time", "Checking current time", "Checked current time"] },
  "system.location": { current: ["Read device location", "Reading device location", "Read device location"],
    capabilities: ["Check location support", "Checking location support", "Checked location support"] },
  "maps.search": { search: ["Search places", "Searching places", "Searched places"], reverse: ["Look up coordinates", "Looking up coordinates", "Looked up coordinates"],
    connections: ["Check map connections", "Checking map connections", "Checked map connections"] },
  "maps.display": { show: ["Show map", "Displaying map", "Displayed map"], basemaps: ["List basemaps", "Listing basemaps", "Listed basemaps"],
    basemap: ["Read basemap", "Reading basemap", "Read basemap"] },
  "integration.calendar": { connections: ["Check calendar connections", "Checking calendar connections", "Checked calendar connections"],
    calendars: ["List calendars", "Listing calendars", "Listed calendars"], events: ["Read calendar events", "Reading calendar events", "Read calendar events"],
    event: ["Read calendar event", "Reading calendar event", "Read calendar event"], create: ["Create calendar event", "Creating calendar event", "Created calendar event"],
    update: ["Update calendar event", "Updating calendar event", "Updated calendar event"], delete: ["Delete calendar event", "Deleting calendar event", "Deleted calendar event"],
    operation: ["Check calendar operation", "Checking calendar operation", "Checked calendar operation"] },
  "studio.stopwatch": { start: ["Start stopwatch", "Starting stopwatch", "Started stopwatch"], lap: ["Record stopwatch lap", "Recording stopwatch lap", "Recorded stopwatch lap"],
    pause: ["Pause stopwatch", "Pausing stopwatch", "Paused stopwatch"], resume: ["Resume stopwatch", "Resuming stopwatch", "Resumed stopwatch"],
    reset: ["Reset stopwatch", "Resetting stopwatch", "Reset stopwatch"], status: ["Check stopwatch", "Checking stopwatch", "Checked stopwatch"],
    list: ["List stopwatches", "Listing stopwatches", "Listed stopwatches"], laps: ["Read stopwatch laps", "Reading stopwatch laps", "Read stopwatch laps"],
    performance: ["Read measured performance", "Reading measured performance", "Read measured performance"] },
  "studio.tools": { create: ["Create tool", "Creating tool", "Added tool"], activate: ["Activate tool", "Activating tool", "Activated tool"],
    list: ["List custom tools", "Listing custom tools", "Listed custom tools"] },
  "user.info": { get: ["Read your saved profile", "Reading your saved profile", "Read your saved profile"] },
  "user.vault": { status: ["Check linked vault", "Checking linked vault", "Checked linked vault"], read: ["Read vault note", "Reading vault note", "Read vault note"],
    write: ["Update vault note", "Updating vault note", "Updated vault note"] },
  "system.apps": { list: ["List running apps", "Listing running apps", "Listed running apps"] },
  "system.stats": { snapshot: ["Read system statistics", "Reading system statistics", "Read system statistics"] },
  "utility.calculate": { evaluate: ["Calculate", "Calculating", "Calculated result"] },
  "utility.convert": { units: ["Convert units", "Converting units", "Converted units"], time: ["Convert time zone", "Converting time zone", "Converted time zone"],
    duration: ["Calculate duration", "Calculating duration", "Calculated duration"], list: ["List supported units", "Listing supported units", "Listed supported units"] }
};
const humanize = (value: unknown): string | undefined => {
  const clean = text(value, 120)?.replace(/([a-z\d])([A-Z])/g, "$1 $2").replace(/[._:/-]+/g, " ").replace(/\s+/g, " ").trim();
  return clean ? clean[0]!.toLocaleUpperCase() + clean.slice(1) : undefined;
};
const FIRST_WORDS: Record<string, readonly [string, string]> = {
  read: ["Reading", "Read"], set: ["Setting", "Set"], create: ["Creating", "Created"], edit: ["Editing", "Edited"],
  write: ["Writing", "Wrote"], send: ["Sending", "Sent"], search: ["Searching", "Searched"], get: ["Getting", "Got"],
  list: ["Listing", "Listed"], check: ["Checking", "Checked"], open: ["Opening", "Opened"], close: ["Closing", "Closed"],
  run: ["Running", "Ran"], start: ["Starting", "Started"], stop: ["Stopping", "Stopped"], pause: ["Pausing", "Paused"],
  resume: ["Resuming", "Resumed"], update: ["Updating", "Updated"], delete: ["Deleting", "Deleted"], add: ["Adding", "Added"],
  remove: ["Removing", "Removed"], find: ["Finding", "Found"], inspect: ["Inspecting", "Inspected"], save: ["Saving", "Saved"],
  fetch: ["Fetching", "Fetched"], use: ["Using", "Used"]
};
function authoredTitle(event: ActionEvent, description?: ChatToolDescription): string | undefined {
  if (!description || description.id !== event.action.toolId) return undefined;
  const operation = event.action.action ?? "";
  return description.actionTitles && Object.hasOwn(description.actionTitles, operation) ? text(description.actionTitles[operation], 120) : undefined;
}
function genericTitle(event: ActionEvent, description?: ChatToolDescription): string {
  const authored = authoredTitle(event, description);
  if (authored) return authored;
  if (description && description.id === event.action.toolId && ["call", "call-task", "run", "execute", "invoke"].includes(event.action.action ?? "")) {
    const label = text(description.label, 120); if (label) return label;
  }
  return humanize(event.action.action) ?? (description && description.id === event.action.toolId ? text(description.label, 120) : undefined) ?? "Use tool";
}
function genericWords(label: string): ActivityWords {
  const match = /^([A-Za-z]+)\b(.*)$/.exec(label), key = match?.[1]?.toLocaleLowerCase();
  const change = key && Object.hasOwn(FIRST_WORDS, key) ? FIRST_WORDS[key] : undefined;
  return change ? [label, change[0] + match![2], change[1] + match![2]] : [label, label, label];
}
function titleIcon(title: string): IconName | undefined {
  if (/\b(timers?|alarms?|stopwatch|schedules?|calendars?|reminders?)\b/i.test(title)) return "clock";
  if (/\b(edit|write|create|update|append)\b.*\b(files?|notes?|documents?|scripts?|code)\b/i.test(title)) return "pencil";
  if (/\b(search|find|look\s*up)\b/i.test(title)) return "search";
  if (/\b(read|get|list)\b.*\b(chats?|conversations?|messages?|inbox|emails?|mail)\b/i.test(title)) return "chat";
  if (/\b(read|open|inspect)\b.*\b(files?|notes?|documents?)\b/i.test(title)) return "file";
  if (/\b(run|execute|shell|command)\b/i.test(title)) return "terminal";
  if (/\b(agent|agents)\b/i.test(title)) return "agents";
  if (/\b(send|message)\b/i.test(title)) return "send";
  if (/\b(video)\b/i.test(title)) return "video";
  if (/\b(audio|sound|speech)\b/i.test(title)) return "wave";
  if (/\b(image|photo|picture)\b/i.test(title)) return "image";
  if (/\b(read|inspect|view|browse)\b/i.test(title)) return "eye";
  return undefined;
}

/** Main-described local glyph only. Invalid action overrides fall back to the
 * tool's validated glyph, never to a URL or arbitrary SVG element/attributes. */
export function chatToolDeclaredIcon(event: ActionEvent, description?: ChatToolDescription): ToolIcon | undefined {
  if (!event.action.toolId || !description || description.id !== event.action.toolId) return undefined;
  const action = event.action.action ?? "";
  const override = description.actionIcons && Object.hasOwn(description.actionIcons, action) ? description.actionIcons[action] : undefined;
  for (const candidate of [override, description.icon]) {
    if (candidate === undefined) continue;
    try { return normalizeToolIcon(candidate); } catch { /* Ordinary category icon remains available. */ }
  }
  return undefined;
}

/** Fixed local categories only; tool metadata never chooses SVG or remote logos. */
export function chatToolActivityIcon(event: ActionEvent, description?: ChatToolDescription): IconName {
  const id = event.action.toolId ?? "", action = event.action.action;
  if (FILE_TOOLS.has(id) || id === "user.vault" || id === "task.attachments") return action === "write" ? "pencil" : action === "search" ? "search" : "file";
  if (CLOCK_TOOLS.has(id) || id === "integration.calendar") return "clock";
  if (id === "brain.history") return action === "search" ? "search" : "chat";
  if (id === "rag") return action === "page" ? "eye" : "search";
  if (id === "web.search" || id.startsWith("maps.")) return "search";
  if (id === "web.fetch" || id.startsWith("browser.")) return "eye";
  if (id === "agent.fork" || event.action.kind === "agent") return "agents";
  if (["system.shell", "windows.powershell", "code.execute"].includes(id)) return "terminal";
  if (id.startsWith("mcp.") || id.startsWith("plugin.")) return titleIcon(genericTitle(event, description)) ?? "code";
  if (id === "studio.tools") return "code";
  if (id === "studio.configure") return "settings";
  if (id === "system.location") return "search";
  if (id === "user.info" || id.startsWith("brain.")) return "brain";
  if (id === "source.self-modify") return "code";
  if (id.startsWith("data.") || event.action.kind === "learn") return "database";
  if (event.action.kind === "imagine" || id === "modality.imagine") return event.action.arguments.modality === "video" ? "video" : event.action.arguments.modality === "audio" ? "wave" : "image";
  if (event.action.kind === "evolve") return "sparkles";
  if (event.action.kind === "ponder") return "brain";
  if (event.action.kind === "talk") return "chat";
  if (event.action.kind === "stop") return "pause";
  return titleIcon(genericTitle(event, description)) ?? "activity";
}

export function chatToolActivity(event: ActionEvent, description?: ChatToolDescription): { title: string; detail?: string } {
  if (event.action.toolId === "brain.weights" && event.action.action === "unlearn" && event.unlearningJob?.brainId === event.brainId)
    return { title: nativeUnlearningStatusLabel(event.unlearningJob) };
  const { action } = event, output = completedToolOutput(event);
  const phase = output && !disposition(event, output).blocksCompletion ? "done" : event.state === "running" ? "running" : "request";
  const verb = (request: string, running: string, done: string) => phase === "done" ? done : phase === "running" ? running : request;
  const source = record(output?.source);
  const path = text(source?.displayName) ?? text(action.arguments.path) ?? text(action.arguments.attachmentId);
  if (FILE_TOOLS.has(action.toolId ?? "")) {
    const operation = action.action ?? "";
    const preview = operation === "write" ? fileWritePreview(event) : undefined;
    const title = ["read", "read-all", "read-segment"].includes(operation) ? verb("Read file", "Reading file", "Read file") :
      operation === "write" ? verb("Edit file", "Editing file", preview?.before.state === "absent" ? "Created file"
        : preview?.before.state === "text" ? "Edited file" : "Saved file") :
      operation === "search" ? verb("Search files", "Searching files", "Searched files") :
      operation === "list" ? verb("List folder", "Listing folder", "Listed folder") :
      operation === "hash" ? verb("Check file", "Checking file", "Checked file") :
      operation === "attach" ? verb("Attach file", "Attaching file", "Attached file") : "File access";
    return { title, detail: text(preview?.path) ?? path ?? text(action.arguments.query) };
  }
  if (action.toolId === "agent.fork" || action.kind === "agent") {
    return { title: output?.state === "paused" ? "Agent work paused" : verb("Start agents", "Working with agents", "Agent request finished"),
      detail: text(action.arguments.objective) };
  }
  if (["system.shell", "windows.powershell", "code.execute"].includes(action.toolId ?? "")) {
    if (action.action === "capabilities") return { title: verb("Check command support", "Checking command support", "Checked command support") };
    return { title: verb("Run command", "Running command", "Ran command"), detail: text(action.arguments.command ?? action.arguments.code) };
  }
  if (action.toolId === "browser.automation") return { title: action.action === "open"
    ? verb("Open webpage", "Opening webpage", "Opened webpage") : action.action === "task"
      ? verb("Run browser task", "Running browser task", "Browser task finished") : verb(...genericWords(genericTitle(event, description))),
    detail: text(action.arguments.url ?? action.arguments.query) };
  const operation = action.action ?? "", id = action.toolId ?? "", args = action.arguments;
  if (id === "studio.configure") {
    const section = typeof args.operation === "string" ? args.operation.split(".")[0] : undefined;
    const names: Record<string, string> = { interface: "Interface settings", brain: "Brain settings", plugins: "Plugin settings",
      voice: "Voice settings", questions: "Question settings", "process-memory": "DMA settings", profile: "Personalization",
      vault: "Vault settings", advice: "Helper settings", capture: "Recording settings", background: "Background settings",
      "tool-policy": "Tool permissions", "tool-preferences": "Approval settings", maps: "Map connections", basemaps: "Map imagery",
      calendars: "Calendars", mcp: "MCP connections", "remote-hosts": "Server settings", "model-catalog": "Provider models" };
    return { title: operation === "catalog" ? verb("Find app settings", "Finding app settings", "Listed app settings") : operation === "inspect"
      ? verb("Read app settings", "Reading app settings", "Read app settings") : verb("Update app settings", "Updating app settings", "Updated app settings"),
      detail: section && Object.hasOwn(names, section) ? names[section] : undefined };
  }
  if (id === "studio.schedule") {
    if (output?.format === "omni-self-wait-superseded") return { title: "Wait superseded" };
    if (output?.format === "omni-self-wait-retired") return { title: "Wait ended" };
    const kind = output?.kind ?? args.kind, subject = kind === "at" ? "alarm" : kind === "timer" ? "timer" : kind === "event" ? "event trigger" : "schedule";
    const clockWords: Record<string, ActivityWords> = {
      create: [`Set ${subject}`, `Setting ${subject}`, `Set ${subject}`], cancel: [`Cancel ${subject}`, `Cancelling ${subject}`, `Cancelled ${subject}`],
      pause: [`Pause ${subject}`, `Pausing ${subject}`, `Paused ${subject}`], resume: [`Resume ${subject}`, `Resuming ${subject}`, `Resumed ${subject}`],
      edit: [`Edit ${subject}`, `Editing ${subject}`, `Updated ${subject}`], status: [`Check ${subject}`, `Checking ${subject}`, `Checked ${subject}`],
      list: ["List schedules", "Listing schedules", "Listed schedules"], wait: ["Schedule a return", "Scheduling a return", "Wait scheduled"],
      watch: ["Create event watch", "Creating event watch", "Created event watch"], "watch-update": ["Update event watch", "Updating event watch", "Updated event watch"],
      "watch-sources": ["List event sources", "Listing event sources", "Listed event sources"], signal: ["Send event signal", "Sending event signal", "Sent event signal"],
      occurrence: ["Read saved wakeup", "Reading saved wakeup", "Read saved wakeup"], occurrences: ["List saved wakeups", "Listing saved wakeups", "Listed saved wakeups"],
      "resume-occurrence": ["Resume saved wakeup", "Queuing saved wakeup", "Queued saved wakeup"]
    };
    const words = Object.hasOwn(clockWords, operation) ? clockWords[operation] : undefined;
    if (words) return { title: verb(...words), detail: text(output?.label ?? record(output?.selfWait)?.statusText ?? args.label ?? args.statusText) };
  }
  const operations = Object.hasOwn(WORDS, id) ? WORDS[id] : undefined;
  const words = operations && Object.hasOwn(operations, operation) ? operations[operation] : undefined;
  if (words && id === "rag" && operation === "page") return { title: verb(...words), detail: text(args.url) };
  if (words) return { title: verb(...words), detail: text(output?.query ?? args.query ?? args.url ?? record(args.event)?.title ?? args.path) };
  if (action.kind !== "tool") return { title: chatActionTitle(action) };
  const described = description?.id === id ? description : undefined;
  const label = genericTitle(event, description);
  const task = mcpTaskFromAction(event);
  if (output && task?.format === "omni-mcp-task") return {
    title: described ? label : `Remote task · ${chatToolActivityStateLabel(event)?.toLocaleLowerCase() ?? "pending"}`,
    ...(described && label !== described.label ? { detail: text(described.label) } : {})
  };
  return { title: verb(...genericWords(label)), ...(text(described?.label) && label !== described?.label ? { detail: text(described?.label) } : {}) };
}

/** A display projection, not permission to reopen the path. Never infer old
 * contents from model arguments, current disk state, or an unrelated result. */
export function fileWritePreview(event: ActionEvent): FileEditPreview | undefined {
  if (!FILE_TOOLS.has(event.action.toolId ?? "") || event.action.action !== "write") return undefined;
  const output = completedToolOutput(event), preview = record(output?.editPreview);
  const before = record(preview?.before), after = record(preview?.after);
  if (preview?.format !== "omni-file-edit-preview" || preview.version !== 1 || preview.consistency !== "observed-before-write" ||
      !text(preview.path, 32_000) || !["text", "absent", "unavailable"].includes(String(before?.state)) ||
      typeof after?.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(after.sha256) ||
      after.sha256 !== output?.sha256 || after.bytes !== output?.bytes ||
      !Number.isSafeInteger(after.bytes) || (after.bytes as number) < 0) return undefined;
  for (const side of [before, after]) {
    if (side?.text !== undefined && (typeof side.text !== "string" || side.text.length > PREVIEW_LIMIT)) return undefined;
    if (side?.reason !== undefined && (typeof side.reason !== "string" || side.reason.length > 1_024)) return undefined;
  }
  if (before?.state === "text" && typeof before.text !== "string" ||
      before?.state === "absent" && before.text !== undefined && before.text !== "") return undefined;
  return preview as unknown as FileEditPreview;
}

export interface FileDiffRow { kind: "context" | "removed" | "added"; value: string; before?: number; after?: number }

export interface FileDiffSummary { added: number; removed: number }
/** Exact totals for the same observed replacement hunk as fileDiffRows, not
 * its shortened display. Incomplete or unavailable text has no exact count. */
export function fileDiffSummary(event: ActionEvent): FileDiffSummary | undefined {
  const preview = fileWritePreview(event);
  if (!preview || preview.before.state === "unavailable" || typeof preview.after.text !== "string" || preview.after.bytes > PREVIEW_LIMIT) return undefined;
  const encoder = new TextEncoder();
  if (encoder.encode(preview.after.text).byteLength !== preview.after.bytes) return undefined;
  let before = "";
  if (preview.before.state === "text") {
    if (typeof preview.before.text !== "string" || !Number.isSafeInteger(preview.before.bytes) || Number(preview.before.bytes) < 0 || Number(preview.before.bytes) > PREVIEW_LIMIT ||
        typeof preview.before.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(preview.before.sha256) ||
        encoder.encode(preview.before.text).byteLength !== preview.before.bytes) return undefined;
    before = preview.before.text;
  } else if (preview.before.bytes !== undefined && preview.before.bytes !== 0) return undefined;
  const oldLines = before.match(/[^\n]*\n|[^\n]+$/g) ?? [], newLines = preview.after.text.match(/[^\n]*\n|[^\n]+$/g) ?? [];
  let start = 0, end = 0;
  while (start < oldLines.length && start < newLines.length && oldLines[start] === newLines[start]) start++;
  while (end < oldLines.length - start && end < newLines.length - start && oldLines[oldLines.length - end - 1] === newLines[newLines.length - end - 1]) end++;
  return { added: newLines.length - start - end, removed: oldLines.length - start - end };
}

/** Linear, bounded replacement hunk: common prefix/suffix are exact, so separated
 * edits may share one hunk but no unchanged text is misrepresented as a match. */
export function fileDiffRows(before: string, after: string): { rows: FileDiffRow[]; omittedRows: number } {
  if (before.length > PREVIEW_LIMIT || after.length > PREVIEW_LIMIT) return { rows: [], omittedRows: 0 };
  const lines = (value: string) => value.match(/[^\n]*\n|[^\n]+$/g) ?? [];
  const oldLines = lines(before), newLines = lines(after);
  let start = 0, end = 0;
  while (start < oldLines.length && start < newLines.length && oldLines[start] === newLines[start]) start++;
  if (start === oldLines.length && start === newLines.length) return { rows: [], omittedRows: 0 };
  while (end < oldLines.length - start && end < newLines.length - start && oldLines[oldLines.length - end - 1] === newLines[newLines.length - end - 1]) end++;
  const rows: FileDiffRow[] = [];
  const totalRows = Math.min(3, start) + oldLines.length - start - end + newLines.length - start - end + Math.min(3, end);
  for (let i = Math.max(0, start - 3); i < start && rows.length < 600; i++) rows.push({ kind: "context", value: oldLines[i]!, before: i + 1, after: i + 1 });
  for (let i = start; i < oldLines.length - end && rows.length < 600; i++) rows.push({ kind: "removed", value: oldLines[i]!, before: i + 1 });
  for (let i = start; i < newLines.length - end && rows.length < 600; i++) rows.push({ kind: "added", value: newLines[i]!, after: i + 1 });
  for (let i = 0; i < Math.min(3, end) && rows.length < 600; i++) rows.push({ kind: "context", value: oldLines[oldLines.length - end + i]!,
    before: oldLines.length - end + i + 1, after: newLines.length - end + i + 1 });
  return { rows, omittedRows: totalRows - rows.length };
}

/** Cheap metadata for collapsed history cards; do not format large hidden results. */
export function toolResultLabel(event: ActionEvent): string | undefined {
  if (event.action.toolId === "brain.weights" && event.action.action === "unlearn" && event.unlearningJob?.brainId === event.brainId)
    return "Unlearning check";
  const output = completedToolOutput(event);
  if (!output) return undefined;
  if (event.action.toolId === "rag" && Array.isArray(output.hits)) return "RAG references";
  if (FILE_TOOLS.has(event.action.toolId ?? "")) {
    if (output.format === "omni-file-page" && output.encoding === "utf8" && typeof output.content === "string") return "Read content";
    if (output.format === "omni-file-search-page" && Array.isArray(output.matches)) return event.action.action === "list" ? "Folder entries" : "Search results";
  }
  if (["system.shell", "windows.powershell", "code.execute"].includes(event.action.toolId ?? "") &&
      (typeof output.stdout === "string" && output.stdout.length > 0 || typeof output.stderr === "string" && output.stderr.length > 0)) return "Command output";
  if (event.action.toolId === "agent.fork" && Array.isArray(output.results)) return "Agent activity";
  return undefined;
}

export function toolTextResult(event: ActionEvent): { label: string; content: string; note?: string } | undefined {
  if (event.action.toolId === "brain.weights" && event.action.action === "unlearn" && event.unlearningJob?.brainId === event.brainId) {
    const job = event.unlearningJob;
    if (job.mode === "source-context-only") return { label: "Source and context cleanup", content: [
      nativeUnlearningStatusLabel(job),
      `Chat cleanup: ${job.chatCleanup?.state ?? "not yet answered"}${job.chatCleanup?.receipt ? ` · ${job.chatCleanup.receipt.removedTokens.toLocaleString()} tokens removed` : ""}`,
      `Active context: ${job.sourceCleanup?.freshAttentionEpoch ? "cleared" : "not confirmed"}`,
      ...(job.candidateJobId ? [`Weight edit: ${job.promotionState === "awaiting-review" ? "awaiting review in Evolution" :
        job.promotionState === "promoted" ? "installed" : "not installed"}`] : []),
      ...(job.contextClearAfter && job.verification ? [`Private recall check: ${job.verification.outcome === "recalled_in_check" ? "still recalled" :
        job.verification.outcome === "not_recalled_in_check" ? "not recalled" : "inconclusive"}`] : []),
      `Automatic source reuse: ${job.sourceCleanup?.scope ? job.sourceCleanup.selectedSourceRecords === 0 ? "no stored matches" : "selected sources blocked" : "not confirmed"}${job.sourceCleanup?.scope && job.sourceCleanup.unknownReplayState === "unresolved" ? " · untraceable old replay withheld" : ""}`
    ].join("\n"), note: "Connected Mini matches exact stored text for source cleanup. A recall check does not prove erasure. Chat cleanup requires Yes; original files, other brains and backups are not deleted." };
    return { label: "Unlearning check", content: [
      nativeUnlearningStatusLabel(job),
      `Weight candidate: ${job.promotionState ?? "not yet completed"}`,
      `Chat cleanup: ${job.chatCleanup?.state ?? "not yet answered"}${job.chatCleanup?.receipt ? ` · ${job.chatCleanup.receipt.removedTokens.toLocaleString()} tokens removed` : ""}`,
      `Automatic source reuse: ${job.sourceCleanup?.automaticRelearningBlocked ? "forgotten sources blocked" : "not confirmed"}${job.sourceCleanup?.unknownReplayState === "unresolved" ? " · untraceable old replay withheld" : ""}`,
      `Context before check: ${job.contextClearBefore?.committed ? "cleared" : "not confirmed"}`,
      `Context after check: ${job.contextClearAfter?.committed ? "cleared" : "not confirmed"}`
    ].join("\n"), note: "A failed recall check does not prove that every parameter trace was erased. Chat cleanup requires Yes; original files, vaults, other brains and external backups are not deleted." };
  }
  const output = completedToolOutput(event);
  if (!output) return undefined;
  if (event.action.toolId === "rag" && Array.isArray(output.hits)) {
    const content = output.hits.slice(0, 16).map((item, index) => {
      const hit = record(item), source = text(hit?.source, 1024), excerpt = text(hit?.text, 1024);
      return source && excerpt ? `[${index + 1}] ${source}\n${excerpt}` : undefined;
    }).filter(Boolean).join("\n\n");
    return { label: "RAG references", content: content || "No matching passages.",
      note: typeof output.skipped === "number" && output.skipped > 0 ? "Some files were skipped or the scan limit was reached." : undefined };
  }
  if (FILE_TOOLS.has(event.action.toolId ?? "") && output.format === "omni-file-page" && output.encoding === "utf8" && typeof output.content === "string" &&
      Number.isSafeInteger(output.offset) && Number(output.offset) >= 0 && Number.isSafeInteger(output.bytes) && Number(output.bytes) >= 0) {
    const content = output.content.slice(0, PREVIEW_LIMIT);
    return { label: "Read content", content, note: `Bytes ${output.offset}–${Number(output.offset) + Number(output.bytes)}${output.complete === true ? " · End of file" : " · More file content available"}${content.length < output.content.length ? " · Display shortened" : ""}` };
  }
  if (["system.shell", "windows.powershell", "code.execute"].includes(event.action.toolId ?? "")) {
    const stdout = typeof output.stdout === "string" ? output.stdout : "", stderr = typeof output.stderr === "string" ? output.stderr : "";
    const length = stdout.length + stderr.length + (stdout && stderr ? 1 : 0);
    const content = [stdout.slice(0, PREVIEW_LIMIT), stderr.slice(0, Math.max(0, PREVIEW_LIMIT - stdout.length - (stdout ? 1 : 0)))].filter(Boolean).join("\n");
    if (content) return { label: "Command output", content: content.slice(0, PREVIEW_LIMIT),
      note: `${typeof output.exitCode === "number" ? `Exit code ${output.exitCode}` : "Recorded output"}${length > PREVIEW_LIMIT || output.truncated === true ? " · Display shortened" : ""}` };
  }
  if (FILE_TOOLS.has(event.action.toolId ?? "") && output.format === "omni-file-search-page" && Array.isArray(output.matches)) {
    const content = output.matches.slice(0, 256).map(value => {
      const match = record(value);
      return text(match?.path ?? match?.name, 1024);
    }).filter(Boolean).join("\n");
    return { label: event.action.action === "list" ? "Folder entries" : "Search results", content: content || "No matches in this page.",
      note: output.hasMore === true ? "More results available" : "Recorded page" };
  }
  if (event.action.toolId === "agent.fork" && Array.isArray(output.results)) {
    const content = output.results.slice(0, 256).map(value => {
      const row = record(value), ordinal = typeof row?.ordinal === "number" ? row.ordinal + 1 : "";
      return `Agent ${ordinal}: ${text(row?.state) ?? "Recorded result"}${text(row?.error ?? row?.reason, 1024) ? ` — ${text(row?.error ?? row?.reason, 1024)}` : ""}`;
    }).join("\n");
    return { label: "Agent activity", content: content || "No agents started in this request.",
      note: output.state === "paused" ? "Paused; the objective is not complete" : "Recorded agent outcomes" };
  }
  return undefined;
}
