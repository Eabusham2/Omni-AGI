import { canCapture, recordCapture } from "./capture.js";
import { createLiveCompanion } from "./live.js";
import { createCompanionGallery } from "./gallery.js";
import { createCompanionAccess } from "./access.js";
import { createCompanionVoice } from "./voice.js";

const byId = (id) => document.getElementById(id);
const status = (message) => { byId("status").textContent = message; };
const control = (id) => byId(id).value;
const csrf = { "x-omni-browser": "1" };
const maxEventBytes = 8 * 1024 * 1024, maxPreviewCharacters = 65536, maxHistoryMessages = 200;
let token, turn, warmingSteer, working = false, revision = 0, previousPage, messages = [];
let sessionAbort = new AbortController(), resourceReview, mapCursor, mapScope, mapActivity, mapRowSelection;
const stagedFiles = new Map();
const mapGraphViewports = new WeakMap();
const queue = [];
let draftRevision = 0, buildSelections = [];
let agentDraftRequest, forkReviewID;
let capture;

function displayError(error) {
  status(error instanceof Error ? error.message : "Studio could not complete the request.");
}

async function call(path, { method = "GET", json, file, confirmation, packet, mime, signal } = {}) {
  if (!path.startsWith("/v1/")) throw new Error("Invalid companion request.");
  const headers = { ...csrf };
  const currentToken = token;
  if (currentToken) headers.authorization = `Bearer ${currentToken}`;
  let body;
  if (json !== undefined) {
    headers["content-type"] = "application/json";
    body = JSON.stringify(json);
  } else if (packet) {
    headers["content-type"] = mime;
    body = packet;
  } else if (file) {
    headers["content-type"] = file.type || "application/octet-stream";
    headers["x-omni-filename"] = encodeURIComponent(file.name);
    if (confirmation) headers["x-omni-confirm-import"] = "yes";
    body = file;
  }
  const response = await fetch("/companion/api" + path, {
    method, headers, body, signal: signal ?? sessionAbort.signal, credentials: "omit", redirect: "error", cache: "no-store", mode: "same-origin"
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    if (response.status === 401 && currentToken && currentToken === token) disconnect();
    throw new Error(typeof data.error === "string" ? data.error : `Studio returned HTTP ${response.status}.`);
  }
  return response;
}

const get = async (path) => (await call(path)).json();
const post = async (path, json) => (await call(path, { method: "POST", json })).json();
const brainPath = (id = control("brains")) => {
  if (!id) throw new Error("Choose a brain on Studio first.");
  return `/v1/brains/${encodeURIComponent(id)}`;
};

function updateControls() {
  const locked = working || !!turn || !!warmingSteer;
  const voiceActive = voice.isActive();
  byId("brains").disabled = locked || queue.length > 0;
  byId("refresh").disabled = locked;
  for (const id of ["send", "resume", "load", "unload", "export", "backup-mode", "backup-history"])
    byId(id).disabled = locked || !control("brains");
  if (queue.length || voiceActive) byId("send").disabled = true;
  if (voiceActive) byId("resume").disabled = true;
  byId("enqueue").hidden = !turn;
  byId("enqueue").disabled = !canQueueDraft();
  byId("send-queued").hidden = queue.length === 0;
  byId("send-queued").disabled = locked || !control("brains");
  for (const id of ["build", "merge", "import", "learn", "attach", "resources", "storage-resources", "create-recovery", "evolution-start", "stage-build"])
    byId(id).querySelector("button").disabled = locked;
  for (const id of ["review-build-files", "review-merge-operations"]) byId(id).disabled = locked;
  for (const id of ["review-resources", "request-spill-drives", "review-accelerators", "list-recovery", "brain-map", "map-modules", "map-owners",
    "map-neurons", "map-assemblies", "map-aggregates", "map-activation-bands", "map-combined", "map-more", "evolution-refresh", "nap"])
    byId(id).disabled = locked || !control("brains");
  byId("map-watch").disabled = !token || !control("brains") || !!mapActivity;
  byId("review-brain-settings").disabled = locked || !control("brains");
  byId("brain-settings").disabled = locked || !control("brains");
  accessControls.refresh(locked);
  byId("agent-refresh").disabled = locked || !control("brains");
  byId("agent-message").querySelector("button").disabled = locked || !control("brains");
  byId("agent-create").querySelector("button").disabled = locked || !forkReviewID;
  byId("stop").disabled = !turn && !warmingSteer;
  byId("pause").disabled = !turn || !!warmingSteer;
  updateSteering();
  byId("earlier").disabled = locked;
  byId("list-reviews").disabled = !control("brains");
  byId("list-questions").disabled = !control("brains");
  for (const kind of ["microphone", "camera", "screen"])
    byId("record-" + kind).disabled = locked || voiceActive || !control("brains") || !!capture || liveInput.isActive() || !canCapture(kind);
  byId("stop-capture").disabled = !capture?.recording || !!capture?.file;
  byId("discard-capture").disabled = !capture || working;
  byId("attach-capture").disabled = locked || !capture?.file;
  liveInput.refresh();
  gallery.refresh();
  voice.refresh();
}

function disconnect() {
  revision++;
  token = undefined;
  sessionAbort.abort();
  sessionAbort = new AbortController();
  turn?.controller.abort();
  warmingSteer?.controller.abort();
  turn = warmingSteer = undefined;
  working = false;
  messages = [];
  stagedFiles.clear();
  queue.length = 0; renderQueue();
  buildSelections = [];
  for (const id of ["build-selections", "merge-operations"]) byId(id).replaceChildren();
  for (const id of ["stage-build", "build", "merge"]) byId(id).reset();
  byId("bpw-field").hidden = true;
  previousPage = undefined;
  byId("brains").replaceChildren();
  byId("parents").replaceChildren();
  byId("history").replaceChildren();
  byId("reply").textContent = "";
  byId("reply").hidden = true;
  byId("best-work").hidden = true;
  byId("steer").reset();
  byId("backup-mode").value = "current";
  byId("backup-history").checked = true;
  byId("message").value = "";
  resetBrainPanels();
  byId("workspace").hidden = true;
  byId("pair-panel").hidden = false;
  status("Disconnected. Request a new code to pair again.");
}

function resetBrainPanels() {
  byId("saved-resume-review")?.close();
  stopMapActivity();
  voice.end();
  void liveInput.end(!!token);
  gallery.reset();
  clearCapture();
  mapCursor = mapScope = mapRowSelection = undefined;
  clearResourceReview();
  clearBrainSettings();
  accessControls.reset();
  byId("map-more").hidden = true;
  byId("map-row-selection").hidden = true;
  clearMapGraph(byId("map-graph"));
  for (const id of ["recovery-points", "map-records", "evolution-runs", "tool-reviews", "questions", "accelerators"]) byId(id).replaceChildren();
  for (const id of ["resources", "storage-resources", "create-recovery", "evolution-start", "learn", "attach"]) byId(id).reset();
  agentDraftRequest = forkReviewID = undefined;
  byId("agent-note").textContent = "";
  byId("agent-message").reset();
  byId("agent-message").hidden = true;
  byId("agent-create").reset();
  byId("agent-create").hidden = true;
  for (const id of ["agent-forks", "agent-child", "agent-jobs", "agent-helpers"]) byId(id).replaceChildren();
  renderTaskFiles();
}

function renderHistory() {
  byId("history").replaceChildren(...messages.map((message) => {
    const row = document.createElement("li");
    row.dataset.role = message.role === "human" ? "human" : "brain";
    const author = document.createElement("strong");
    author.textContent = message.role === "human" ? "You" : "Brain";
    const content = String(message.content ?? "");
    row.append(author, document.createTextNode("\n" +
      (content.length > maxPreviewCharacters ? "[Earlier text is saved in Studio.]\n" + tail(content) : content)));
    return row;
  }));
  byId("earlier").hidden = previousPage === undefined;
}

async function history(older = false) {
  const id = control("brains"), generation = revision;
  if (!id) {
    messages = [];
    previousPage = undefined;
    renderHistory();
    return;
  }
  const before = older && previousPage !== undefined ? `&beforeSequence=${previousPage}` : "";
  const page = await get(brainPath(id) + "/messages?limit=50" + before);
  if (revision !== generation || control("brains") !== id) return;
  const rows = Array.isArray(page.messages) ? page.messages : [];
  const all = older ? [...rows, ...messages] : rows;
  const unique = [...new Map(all.map((item) => [item.id, item])).values()];
  messages = older ? unique.slice(0, maxHistoryMessages) : unique.slice(-maxHistoryMessages);
  previousPage = page.hasOlder && Number.isSafeInteger(page.nextBeforeSequence) ? page.nextBeforeSequence : undefined;
  renderHistory();
}

async function refresh() {
  const id = control("brains"), generation = revision;
  const { brains } = await get("/v1/brains");
  if (generation !== revision) return;
  const rows = (Array.isArray(brains) ? brains : []).filter((row) => row && typeof row.id === "string");
  const options = (parents) => rows.filter(row => !parents || row.readiness === "ready")
    .map((row) => new Option(row.architectureLabel ? `${row.name} · ${row.architectureLabel}` : row.name, row.id));
  byId("brains").replaceChildren(...options(false));
  byId("parents").replaceChildren(...options(true));
  if (rows.some((row) => row.id === id)) byId("brains").value = id;
  if (id !== control("brains")) resetBrainPanels();
  await history();
  status(rows.length ? "Connected to Studio." : "Connected. Build or import a brain on Studio to start.");
}

async function operation(work) {
  if (working || turn || warmingSteer) return;
  const generation = revision;
  working = true; updateControls();
  try { await work(); } catch (error) { if (generation === revision) displayError(error); }
  finally { if (generation === revision) { working = false; updateControls(); } }
}

function submit(id, work) {
  byId(id).addEventListener("submit", (event) => { event.preventDefault(); void work(); });
}
function click(id, work) {
  byId(id).addEventListener("click", () => { void work(); });
}

submit("pair", () => operation(async () => {
  const code = control("pair-code").trim();
  const data = await post("/v1/pair", { code, deviceName: "Web browser" });
  if (typeof data.token !== "string" || !/^[A-Za-z0-9_-]{43}$/.test(data.token)) throw new Error("Studio did not return a pairing receipt.");
  token = data.token;
  byId("pair").reset();
  byId("pair-panel").hidden = true;
  byId("workspace").hidden = false;
  await refresh();
}));
function logout() {
  const current = token;
  disconnect();
  if (current) void fetch("/companion/api/v1/disconnect", {
    method: "POST", headers: { ...csrf, authorization: `Bearer ${current}` }, credentials: "omit",
    redirect: "error", cache: "no-store", mode: "same-origin", keepalive: true
  }).catch(() => undefined);
}
click("disconnect", logout);
window.addEventListener("pagehide", logout);
click("refresh", () => operation(refresh));
click("earlier", () => operation(() => history(true)));
byId("brains").addEventListener("change", () => void operation(async () => { resetBrainPanels(); await history(); }));
byId("architecture").addEventListener("change", () => { byId("bpw-field").hidden = control("architecture") !== "mini"; });

function showBranchDraft() {
  const chosen = turn?.search?.branches.find(row => String(row.index) === control("branches"));
  byId("branch-draft").textContent = tail(chosen?.text ?? "");
  byId("branch-draft").hidden = !chosen?.text;
}
function tail(text) {
  let start = Math.max(0, text.length - maxPreviewCharacters);
  if (start && text.charCodeAt(start) >= 0xdc00 && text.charCodeAt(start) <= 0xdfff) start++;
  return text.slice(start);
}
byId("branches").addEventListener("change", showBranchDraft);
function showSearch(current, progress) {
  if (progress?.phase !== "best-work" || typeof progress.episodeId !== "string") return;
  const selected = current.search?.id === progress.episodeId ? control("branches") : "";
  const branches = Array.isArray(progress.branches) ? progress.branches.filter(row => Number.isInteger(row.index) && row.index >= 0 && row.index <= 16)
    : current.search?.id === progress.episodeId ? current.search.branches : [];
  current.search = { id: progress.episodeId, active: progress.active === true, branches };
  byId("best-work").hidden = false;
  byId("branch-status").textContent = `Best Work ${progress.completedBranches ?? 0}/${progress.admittedBranches ?? 0}`;
  updateSteering();
  byId("branches").replaceChildren(new Option("All branches", ""), ...branches.map(row => new Option(`Branch ${row.index + 1}`, row.index)));
  byId("branches").value = branches.some(row => String(row.index) === selected) ? selected : "";
  showBranchDraft();
}
function updateSteering() {
  const button = byId("steer-reply");
  button.hidden = !turn;
  const blocked = !turn || turn.spoken || turn.ended || turn.stopOrPauseRequested || !!warmingSteer || turn.steering;
  button.disabled = blocked || !(turn.steerReady || turn.search?.active) || !canQueueDraft();
  byId("steer-button").disabled = blocked || !turn.search?.active;
}
async function steerBestWork(current, text, selected) {
  const search = current?.search;
  if (!current || !search?.active || !text || current.steering || current.ended || current.stopOrPauseRequested || warmingSteer) return false;
  current.steering = true; updateSteering();
  try {
    await post(brainPath(current.brainId) + `/chat/${encodeURIComponent(current.id)}/steer-best-work`, {
      episodeId: search.id, text, ...(selected === "" ? {} : { branchIndex: Number(selected) })
    });
    return turn === current;
  } catch (error) { if (turn === current) displayError(error); }
  finally {
    current.steering = false;
    if (turn === current) updateSteering();
  }
  return false;
}
submit("steer", async () => {
  const text = control("direction").trim();
  if (await steerBestWork(turn, text, control("branches")) && control("direction").trim() === text) byId("direction").value = "";
});
click("steer-reply", async () => {
  const predecessor = turn, input = control("message").trim(), sentDraft = draftRevision;
  if (!predecessor || byId("steer-reply").disabled) return;
  if (predecessor.search?.active) {
    if (await steerBestWork(predecessor, input, "") && sentDraft === draftRevision) {
      byId("message").value = ""; updateControls();
    }
    return;
  }
  const turnId = crypto.randomUUID(), brainId = predecessor.brainId;
  await stream(brainPath(brainId) + "/chat", { turnId, input, replacesTurnId: predecessor.id }, brainId, turnId, undefined, predecessor);
});

function renderQueue() {
  byId("queued-messages").replaceChildren(...queue.map(entry => {
    const row = document.createElement("li"), remove = document.createElement("button");
    row.append(document.createTextNode(entry.input + " "));
    remove.type = "button"; remove.textContent = "Remove from queue";
    remove.disabled = turn?.queued === entry;
    remove.onclick = () => {
      const index = queue.indexOf(entry);
      if (turn?.queued === entry || index < 0) return;
      queue.splice(index, 1); renderQueue(); updateControls();
    };
    row.append(remove); return row;
  }));
}

function sendQueued() {
  const entry = queue[0];
  if (!entry || !token || working || turn || warmingSteer || entry.brainId !== control("brains")) return;
  return stream(brainPath(entry.brainId) + "/chat", { turnId: entry.id, input: entry.input }, entry.brainId, entry.id, entry);
}
function canQueueDraft() {
  return Boolean(turn && !turn.spoken && turn.submittedRevision !== draftRevision && warmingSteer?.submittedRevision !== draftRevision && control("message").trim());
}
byId("message").addEventListener("input", () => {
  draftRevision++;
  byId("enqueue").disabled = !canQueueDraft();
  updateSteering();
});
click("enqueue", () => {
  const input = control("message").trim();
  if (!canQueueDraft()) return;
  queue.push({ id: crypto.randomUUID(), brainId: turn.brainId, input });
  byId("message").value = "";
  renderQueue(); updateControls();
});
click("send-queued", sendQueued);

async function stream(path, body, id, turnId, queued, predecessor, spoken = false) {
  if (!token || working || warmingSteer || (predecessor ? turn !== predecessor : !!turn)) return;
  const current = { brainId: id, id: turnId, controller: new AbortController(),
    queued, spoken, initialDraft: !queued && !spoken && body.input !== undefined ? control("message") : undefined,
    submittedRevision: !queued && !spoken && body.input !== undefined ? draftRevision : undefined };
  const reply = byId("reply");
  const eventEncoding = new TextEncoder();
  const appendPreview = (text, reset = false) => {
    const next = (reset ? "" : reply.textContent) + text;
    reply.textContent = tail(next);
    if (reset || next.length > maxPreviewCharacters) reply.dataset.tail = next.length > maxPreviewCharacters ? "true" : "false";
  };
  const consumeDraft = () => {
    if (queued && queue[0] === queued) { queue.shift(); renderQueue(); }
    if (current.initialDraft === control("message") && current.submittedRevision === draftRevision) byId("message").value = "";
  };
  const beginPreview = () => {
    turn = current;
    byId("best-work").hidden = true; byId("steer").reset();
    reply.dataset.tail = "false";
    reply.hidden = false; reply.textContent = "";
    updateControls(); renderQueue();
  };
  if (predecessor) {
    warmingSteer = current; updateControls();
    status("Steer requested; waiting for the original reply’s safe boundary…");
  } else {
    beginPreview(); status("Waiting for Studio…");
  }
  let lineBuffer = "", terminal = false, accepted = false, streamResult, disposition, filesBound = false, drainQueue = false;
  const apply = (line) => {
    if (!line.trim() || turn !== current && warmingSteer !== current) return;
    if (line.length > maxEventBytes || eventEncoding.encode(line).byteLength > maxEventBytes)
      throw new Error("An individual Studio event is too large to display. Check the saved conversation in Studio.");
    if (terminal) throw new Error("Studio sent data after the reply ended.");
    const frame = JSON.parse(line);
    if (warmingSteer === current) {
      const event = frame.event;
      const starts = frame.type === "stream" && ["chat-input-accepted", "chat-token"].includes(event?.type);
      if (frame.type === "stream" && (event?.brainId !== id || event?.turnId !== turnId) ||
          ["result", "error"].includes(frame.type) && frame.turnId !== turnId) throw new Error("Studio sent a different reply.");
      if (starts || frame.type === "result") {
        warmingSteer = undefined;
        consumeDraft(); beginPreview(); status("Steered reply started.");
      } else if (frame.type === "error") {
        terminal = true; streamResult = frame; return;
      } else return;
    }
    if (frame.type === "stream") {
      const event = frame.event;
      if (event?.brainId !== id || event?.turnId !== turnId) throw new Error("Studio sent a different reply.");
      if (event.type === "chat-token") appendPreview(event.delta || "");
      if (event.type === "chat-input-accepted") accepted = true;
      if (!current.steerReady && ["chat-token", "chat-input-accepted"].includes(event.type)) {
        current.steerReady = true; updateSteering();
      }
      if (event.type === "chat-cognition") showSearch(current, event.progress);
      if (event.type === "chat-action" && event.actionEvent?.state === "approval-required")
        status(event.mobileReviewAvailable === true ? "A tool is waiting for approval." : "Approval needed in Studio.");
      if (event.type === "chat-state" && typeof event.state === "string") {
        status(event.state.replaceAll("-", " "));
        if (["stopped", "suspended", "detached", "no-reply", "steered"].includes(event.state)) disposition = event.state;
      }
    } else if (frame.type === "attachments-bound") {
      if (filesBound || frame.turnId !== turnId || !body.attachmentIds ||
          JSON.stringify(frame.attachmentIds) !== JSON.stringify(body.attachmentIds)) throw new Error("Studio did not bind the selected task files.");
      filesBound = true;
      const ids = new Set(frame.attachmentIds);
      stagedFiles.set(id, (stagedFiles.get(id) ?? []).filter(file => !ids.has(file.id)));
      renderTaskFiles();
    } else if (frame.type === "resumed-prefix") {
      if (frame.turnId !== turnId) throw new Error("Studio sent a different saved reply.");
      appendPreview(frame.text, frame.reset);
    } else if (frame.type === "result" || frame.type === "error") {
      if (frame.turnId !== turnId) throw new Error("Studio sent a different reply.");
      terminal = current.ended = true; updateSteering();
      streamResult = frame;
    }
  };
  try {
    const response = await call(path, { method: "POST", json: body, signal: current.controller.signal });
    if (!response.headers.get("content-type")?.includes("application/x-ndjson") || !response.body)
      throw new Error("Studio did not return a reply stream.");
    const reader = response.body.getReader(), decoder = new TextDecoder();
    try {
      for (;;) {
        const { value, done } = await reader.read();
        lineBuffer += decoder.decode(value, { stream: !done });
        let end;
        while ((end = lineBuffer.indexOf("\n")) !== -1) {
          apply(lineBuffer.slice(0, end));
          lineBuffer = lineBuffer.slice(end + 1);
        }
        if (lineBuffer.length > maxEventBytes) throw new Error("An individual Studio event is too large to display. Check Studio.");
        if (done) { apply(lineBuffer); break; }
      }
    } finally { await reader.cancel().catch(() => undefined); reader.releaseLock(); }
    if (warmingSteer === current) {
      throw new Error(streamResult?.error || "Studio did not accept the Steer. Queued messages were kept.");
    }
    if (turn !== current) return;
    if (!terminal) throw new Error("The connection ended before Studio confirmed the reply.");
    if (streamResult.type === "result" && body.attachmentIds?.length && !filesBound)
      throw new Error("Studio did not confirm binding the selected task files. Check history before retrying.");
    if (accepted || streamResult.type === "result") consumeDraft();
    if (streamResult.type === "error" && !disposition) displayError(new Error(streamResult.error || "The reply failed."));
    if (streamResult.type === "result") {
      await history();
      if (turn !== current) return;
      reply.hidden = true;
      if (!disposition) status("Reply saved on Studio.");
      drainQueue = !warmingSteer && !current.stopOrPauseRequested && (!disposition || disposition === "no-reply");
    }
    if (disposition) status(({ stopped: "Reply stopped on Studio.", suspended: "Reply paused on Studio.",
      detached: "Saved reply detached on Studio.", "no-reply": "Turn completed without a public reply.",
      steered: "Reply yielded to a newer direction." })[disposition]);
    if (spoken) {
      // An incomplete or failed transport returns no receipt. A detached,
      // suspended, or otherwise failed turn cannot silently queue speech.
      const mayContinue = disposition === "stopped" ||
        streamResult.type === "result" && (!disposition || disposition === "no-reply");
      const text = !disposition && !current.stopOrPauseRequested && streamResult.type === "result" &&
        streamResult.brainMessage?.role === "brain" && typeof streamResult.brainMessage.content === "string"
        ? streamResult.brainMessage.content : undefined;
      return { mayContinue, text };
    }
  } catch (error) {
    if (warmingSteer === current) displayError(error);
    else if (turn === current) {
      if (accepted) {
        consumeDraft();
        status("This message was accepted. Check history before sending it again.");
      } else displayError(error);
    }
  } finally {
    if (warmingSteer === current) { warmingSteer = undefined; updateControls(); }
    if (turn === current) {
      turn = undefined; byId("steer-button").disabled = true; updateControls(); renderQueue();
      if (drainQueue) void sendQueued();
    }
  }
}

submit("chat", () => {
  const id = control("brains"), input = control("message").trim();
  if (!id || !input || queue.length || voice.isActive()) return;
  const turnId = crypto.randomUUID();
  const attachmentIds = (stagedFiles.get(id) ?? []).map(file => file.id);
  return stream(brainPath(id) + "/chat", { turnId, input, ...(attachmentIds.length ? { attachmentIds } : {}) }, id, turnId);
});
for (const [button, action] of [["stop", "cancel"], ["pause", "pause"]])
  click(button, async () => {
    const own = turn;
    if (action === "cancel" && warmingSteer) {
      warmingSteer.controller.abort(); warmingSteer = undefined; updateControls();
      if (!own) { status("Steer cancelled. Check the saved conversation in Studio."); return; }
    }
    if (!own) return;
    own.stopOrPauseRequested = true;
    updateSteering();
    try {
      const receipt = await call(brainPath(own.brainId) + `/chat/${encodeURIComponent(own.id)}/${action}`, { method: "POST" });
      if (turn !== own) return;
      const body = await receipt.json();
      if (turn !== own) return;
      if (body.cancelled || body.requested) status("Studio accepted the request.");
      else {
        own.stopOrPauseRequested = false; updateSteering();
        status("No change was confirmed. Check the reply status.");
      }
    } catch (error) {
      if (turn === own) { own.stopOrPauseRequested = false; updateSteering(); displayError(error); }
    }
  });
async function confirmExactResumePage(review, files) {
  return new Promise(resolve => {
    const dialog = document.createElement("dialog"), title = document.createElement("h3"), disclosure = document.createElement("pre");
    dialog.id = "saved-resume-review"; dialog.style.maxWidth = "min(94vw, 60rem)";
    title.textContent = `Exact ${review.route === "connection-review" ? "connection" : files ? "retained-file" : "saved-turn"} review — page ${review.page}/${review.pageCount}`;
    disclosure.textContent = review.disclosure; disclosure.tabIndex = 0;
    disclosure.style.cssText = "max-height:60vh;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere";
    const notice = document.createElement("p"); notice.textContent = "No historical actions are replayed or tool permissions expanded. The reply remains paused.";
    const approve = document.createElement("button"), cancel = document.createElement("button");
    approve.textContent = review.page < review.pageCount ? "Confirm page" : review.route === "connection-review" ? "Reconnect exact configured app" : "Approve exact review";
    cancel.textContent = "Not now";
    approve.addEventListener("click", () => dialog.close("confirmed")); cancel.addEventListener("click", () => dialog.close());
    dialog.addEventListener("close", () => { const confirmed = dialog.returnValue === "confirmed"; dialog.remove(); resolve(confirmed); }, { once: true });
    dialog.append(title, disclosure, notice, cancel, approve); document.body.append(dialog); dialog.showModal(); cancel.focus();
  });
}
click("resume", async () => {
  if (working || turn || warmingSteer || !token || voice.isActive()) return;
  const id = control("brains"), generation = revision;
  let saved;
  await operation(async () => {
    const path = brainPath(id) + "/resume", preview = await get(path);
    if (generation !== revision || control("brains") !== id) return;
    if (preview.fileReview || preview.turnReview || preview.reconnectReview) {
      const review = preview.fileReview || preview.turnReview || preview.reconnectReview;
      const { id: reviewId, fileCount, disclosure, page, pageCount, pageSha256 } = review;
      if (preview.schemaVersion !== 1 || preview.resume !== null || typeof reviewId !== "string" ||
          !/^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.test(reviewId) ||
          preview.fileReview && (!Number.isSafeInteger(fileCount) || fileCount < 1) || typeof disclosure !== "string" ||
          !Number.isSafeInteger(page) || !Number.isSafeInteger(pageCount) || page < 1 || page > pageCount ||
          !/^[a-f0-9]{64}$/.test(pageSha256)) throw new Error("Studio returned an invalid saved-reply review.");
      if (!await confirmExactResumePage(review, !!preview.fileReview)) {
        status("The saved reply is still paused.");
        return;
      }
      if (generation !== revision || control("brains") !== id) return;
      const decision = await post(path + (preview.reconnectReview ? "/connection-review" : preview.fileReview ? "/file-review" : "/review"), { reviewId, pageSha256, confirmed: true });
      if (generation !== revision || control("brains") !== id) return;
      if (decision.schemaVersion !== 1 || ![preview.reconnectReview ? "reconnected" : "approved", "more"].includes(decision.status)) throw new Error("Studio did not confirm the exact review.");
      status(decision.status === "more" ? "Page confirmed. Choose Resume saved reply to review the next page."
        : "Exact review approved. Choose Resume saved reply to check the checkpoint and continue.");
      return;
    }
    saved = preview.resume;
    if (!saved) throw new Error("No eligible saved reply is available on Studio.");
  });
  if (saved && generation === revision && control("brains") === id) await stream(brainPath(id) + "/resume", saved, id, saved.turnId);
});

for (const action of ["load", "unload"]) click(action, () => operation(async () => {
  const path = brainPath() + "/lifecycle", selected = await get(path);
  if (action === "unload" && !window.confirm("Unload the selected brain on Studio?")) return;
  const result = await post(path, { operation: action, revision: selected.revision });
  status(result.status || `Brain state: ${result.phase}.`);
}));

function clearResourceReview() {
  resourceReview = undefined;
  byId("resources").hidden = byId("storage-resources").hidden = byId("request-spill-drives").hidden = true;
}

function currentResourceReview(review) {
  return !!token && review && review === resourceReview && review.id === control("brains") && review.generation === revision;
}

const validResourceSha = sha => typeof sha === "string" && /^[a-f0-9]{64}$/.test(sha);

function reviewedStorage(value) {
  if ((value?.mode !== "auto" && value?.mode !== "manual") || !Number.isSafeInteger(value.bytes) ||
      value.bytes < (value.mode === "manual" ? 1 : 0)) return;
  const { mode, bytes, automaticIncrease, spillEnabled } = value;
  return { mode, bytes, automaticIncrease: typeof automaticIncrease === "boolean" ? automaticIncrease : undefined,
    spillEnabled: typeof spillEnabled === "boolean" ? spillEnabled : undefined };
}

function storageGb(bytes) {
  const digits = String(bytes).padStart(10, "0");
  const fraction = digits.slice(-9).replace(/0+$/, "");
  return digits.slice(0, -9) + (fraction ? "." + fraction : "");
}

function showStorageMode() {
  const manual = control("storage-mode") === "manual";
  byId("storage-budget-gb-field").hidden = byId("storage-budget-gb").disabled = !manual;
  byId("storage-reviewed-budget").hidden = manual;
}

function showStorageSpill() {
  const increase = byId("storage-auto-increase");
  increase.disabled = resourceReview?.storage?.spillEnabled !== undefined && !byId("storage-spill-enabled").checked;
  if (increase.disabled) increase.checked = false;
}

function showResources(id, generation, result) {
  if (generation !== revision || id !== control("brains")) return;
  const ramAutoIncrease = typeof result.ramAutoIncrease === "boolean" ? result.ramAutoIncrease : undefined;
  const sha = result.configSha256;
  const reviewed = validResourceSha(sha);
  const storage = reviewed ? reviewedStorage(result.storage) : undefined;
  const canRequestSpillDrives = reviewed && result.canRequestSpillDrives === true;
  resourceReview = { id, generation, sha, ramAutoIncrease, storage, canRequestSpillDrives };
  byId("ram-mode").value = result.mode;
  byId("ram-percent").value = result.mode === "manual" ? result.percent : 65;
  byId("ram-percent-field").hidden = result.mode !== "manual";
  byId("ram-auto-increase-field").hidden = ramAutoIncrease === undefined;
  byId("ram-auto-increase").checked = ramAutoIncrease === true;
  byId("context-tokens").min = result.minimumContextTokens;
  byId("context-tokens").value = result.contextTokens;
  byId("resources").hidden = false;
  byId("storage-resources").hidden = !storage;
  byId("request-spill-drives").hidden = !canRequestSpillDrives;
  if (storage) {
    byId("storage-mode").value = storage.mode;
    byId("storage-budget-gb").value = storage.bytes ? storageGb(storage.bytes) : "";
    byId("storage-reviewed-budget").textContent = `Reviewed budget: ${storageGb(storage.bytes)} GB`;
    byId("storage-spill-enabled-field").hidden = storage.spillEnabled === undefined;
    byId("storage-spill-enabled").checked = storage.spillEnabled === true;
    byId("storage-auto-increase-field").hidden = storage.automaticIncrease === undefined;
    byId("storage-auto-increase").checked = storage.automaticIncrease === true;
    showStorageMode();
    showStorageSpill();
  }
}
click("review-resources", () => operation(async () => {
  const id = control("brains"), generation = revision;
  showResources(id, generation, await get(brainPath(id) + "/resources"));
}));
async function chooseHostSpillFolders(review) {
  const dialog = document.createElement("dialog"), title = document.createElement("h3"), path = document.createElement("input");
  title.textContent = "Add host spill folders"; path.placeholder = "Host folder path";
  const note = document.createElement("p"), folders = document.createElement("div"), chosen = document.createElement("pre");
  note.textContent = "Choose folders on the Studio host. This does not enable spill or change RAM and context.";
  const browse = document.createElement("button"), up = document.createElement("button"), select = document.createElement("button"),
    more = document.createElement("button"), apply = document.createElement("button"), cancel = document.createElement("button");
  browse.textContent = "Browse"; up.textContent = "Parent"; select.textContent = "Select this folder";
  more.textContent = "More folders"; apply.textContent = "Authorize selected folders"; cancel.textContent = "Cancel";
  const selected = new Map(); let listing;
  apply.disabled = true;
  const current = () => currentResourceReview(review);
  const load = async (directory, offset) => {
    if (!current()) { dialog.close("cancel"); return; }
    const query = new URLSearchParams(); if (directory) query.set("path", directory); if (offset !== undefined) query.set("offset", String(offset));
    const value = await get(brainPath(review.id) + "/resources/spill-directories?" + query);
    if (!current()) { dialog.close("cancel"); return; }
    if (value.schemaVersion !== 1 || value.brainId !== review.id || value.configSha256 !== review.sha ||
        typeof value.path !== "string" || !Array.isArray(value.entries) || !value.review?.id || !validResourceSha(value.review.pathSha256))
      throw new Error("The host folders changed. Refresh resources and browse again.");
    listing = value; path.value = value.path; up.disabled = !value.parent; more.hidden = value.nextOffset === undefined;
    folders.replaceChildren(...value.entries.map(entry => {
      const button = document.createElement("button"); button.type = "button"; button.textContent = entry.name;
      button.onclick = () => load(entry.path).catch(displayError); return button;
    }));
  };
  browse.onclick = () => load(path.value).catch(displayError);
  up.onclick = () => load(listing?.parent).catch(displayError);
  more.onclick = () => load(listing?.path, listing?.nextOffset).catch(displayError);
  select.onclick = () => {
    if (!listing || !current()) return;
    selected.set(listing.path, { reviewId: listing.review.id, pathSha256: listing.review.pathSha256 });
    chosen.textContent = [...selected.keys()].join("\n"); apply.disabled = false;
  };
  apply.onclick = () => { if (current() && selected.size) dialog.close("apply"); };
  cancel.onclick = () => dialog.close("cancel");
  dialog.append(title, note, path, browse, up, folders, more, select, chosen, apply, cancel); document.body.append(dialog);
  const closed = new Promise(resolve => dialog.addEventListener("close", () => {
    const result = dialog.returnValue === "apply" && current() ? [...selected.values()] : null; dialog.remove(); resolve(result);
  }, { once: true }));
  dialog.showModal();
  try { await load(); } catch (error) { dialog.close("cancel"); throw error; }
  return closed;
}
byId("request-spill-drives").textContent = "Add host spill folders";
click("request-spill-drives", () => operation(async () => {
  const review = resourceReview;
  if (!currentResourceReview(review) || !review.canRequestSpillDrives) return;
  const { id, generation, sha } = review;
  const spillDirectories = await chooseHostSpillFolders(review);
  if (!spillDirectories || !currentResourceReview(review)) return;
  status("Authorizing the selected host folders…");
  const updated = await post(brainPath(id) + "/resources", { configSha256: sha, confirmed: true, requestSpillDrives: true, spillDirectories });
  if (!currentResourceReview(review)) return;
  if (updated?.schemaVersion !== 1 || !validResourceSha(updated.configSha256)) {
    clearResourceReview();
    throw new Error("Studio did not return a saved resource review. Review the allocation again.");
  }
  showResources(id, generation, updated); status("Spill drives added on Studio.");
}));
byId("ram-mode").addEventListener("change", () => { byId("ram-percent-field").hidden = control("ram-mode") !== "manual"; });
submit("resources", () => operation(async () => {
  const review = resourceReview;
  const isCurrent = () => currentResourceReview(review);
  if (!isCurrent()) throw new Error("Review this brain’s current allocation first.");
  const { id, generation, sha } = review, mode = control("ram-mode");
  const allocation = { configSha256: sha, mode,
    percent: mode === "auto" ? 0 : Number(control("ram-percent")), contextTokens: Number(control("context-tokens")) };
  const ramAutoIncrease = byId("ram-auto-increase").checked;
  const changingPreference = review.ramAutoIncrease !== undefined && ramAutoIncrease !== review.ramAutoIncrease;
  if (changingPreference) {
    const ram = mode === "auto" ? "Auto" : `Manual (${allocation.percent}%)`;
    const transition = ramAutoIncrease ? "Off → On" : "On → Off";
    if (!window.confirm(`Apply this allocation to the selected brain on Studio?\n\nRAM mode: ${ram}\nContext tokens: ${allocation.contextTokens}\nAuto-increase RAM: ${transition}\n\nWhen enabled, Studio may raise this brain’s RAM allocation within its measured limits. Resource pauses still apply.`)) return;
  }
  if (!isCurrent()) return;
  const updated = await post(brainPath(id) + "/resources", changingPreference
    ? { ...allocation, ramAutoIncrease, confirmed: true } : allocation);
  if (!isCurrent()) return;
  showResources(id, generation, updated); status("Allocation updated on Studio.");
}));
byId("storage-mode").addEventListener("change", showStorageMode);
byId("storage-spill-enabled").addEventListener("change", showStorageSpill);
submit("storage-resources", () => operation(async () => {
  const review = resourceReview;
  if (!currentResourceReview(review) || !review.storage) throw new Error("Review this brain’s storage budget first.");
  const { id, generation, sha, storage: saved } = review, mode = control("storage-mode");
  if (mode !== "auto" && mode !== "manual") return;
  let bytes = saved.bytes;
  if (mode === "manual") {
    const amount = /^(\d*)(?:\.(\d{0,9}))?$/.exec(control("storage-budget-gb").trim());
    bytes = amount ? Number(amount[1] + (amount[2] ?? "").padEnd(9, "0")) : NaN;
    if (!Number.isSafeInteger(bytes) || bytes <= 0) throw new Error("Enter a positive storage budget in GB, in whole bytes (up to nine decimal places).");
  }
  const spillEnabled = saved.spillEnabled === undefined ? undefined : byId("storage-spill-enabled").checked;
  const automaticIncrease = saved.automaticIncrease === undefined ? undefined : spillEnabled !== false && byId("storage-auto-increase").checked;
  const switchLabel = enabled => enabled ? "On" : "Off";
  const preference = automaticIncrease === undefined ? "" : `\nAuto-increase storage: ${switchLabel(saved.automaticIncrease)}` +
    (automaticIncrease === saved.automaticIncrease ? "" : ` → ${switchLabel(automaticIncrease)}`);
  const spill = spillEnabled === undefined ? "" : `\nUse existing spill storage: ${switchLabel(saved.spillEnabled)}` +
    (spillEnabled === saved.spillEnabled ? "" : ` → ${switchLabel(spillEnabled)}`);
  const driveGrants = spillEnabled === undefined ? "authorized drives" : "authorized drive grants";
  const summary = mode === "manual" ? `Manual (${storageGb(bytes)} GB)` : `Auto (${storageGb(bytes)} GB at review; Studio may remeasure)`;
  if (!window.confirm(`Apply this storage budget to the selected brain on Studio?\n\nStorage mode: ${summary}${spill}${preference}\n\nThis leaves RAM, context, and ${driveGrants} unchanged.`) ||
      !currentResourceReview(review)) return;
  const updated = await post(brainPath(id) + "/resources", { configSha256: sha, confirmed: true,
    storage: { mode, bytes, ...(automaticIncrease === undefined ? {} : { automaticIncrease }),
      ...(spillEnabled === undefined ? {} : { spillEnabled }) } });
  if (!currentResourceReview(review)) return;
  const receipt = reviewedStorage(updated?.storage);
  if (!receipt || receipt.mode !== mode || (mode === "manual" && receipt.bytes !== bytes) ||
      (automaticIncrease !== undefined && receipt.automaticIncrease !== automaticIncrease) ||
      (spillEnabled !== undefined && receipt.spillEnabled !== spillEnabled)) {
    clearResourceReview();
    throw new Error("Studio did not confirm this storage budget. Review the allocation again.");
  }
  showResources(id, generation, updated); status("Storage budget updated on Studio.");
}));

function regionalProjectionForm(result, field, submitReview) {
  const setting = result.regionalProjection;
  if (typeof setting?.enabled !== "boolean" || !Array.isArray(setting.regionIds) ||
      !Array.isArray(setting.deviceIds) || !Array.isArray(setting.routes)) return;
  const ids = values => [...new Set(values.filter(value => typeof value === "string" && value.length))];
  const regionIds = ids(setting.regionIds), deviceIds = ids(setting.deviceIds);
  const candidates = Array.isArray(setting.candidateDeviceIds) ? ids(setting.candidateDeviceIds) : undefined;
  if (candidates && deviceIds.some(id => !candidates.includes(id))) return;
  const desired = new Set(deviceIds);
  const devices = new Map((candidates ?? deviceIds).map(id => [id, result.devices.find(device => device.id === id)?.label || id]));
  const labels = [...devices.values()];
  for (const [id, label] of devices) {
    if (labels.indexOf(label) !== labels.lastIndexOf(label)) devices.set(id, `${label} · ${id}`);
  }
  const routed = new Map(setting.routes.filter(route => desired.has(route?.deviceId))
    .map(route => [route.regionId, route.deviceId]));
  const panel = document.createElement("section"), title = document.createElement("h2"), note = document.createElement("p");
  title.textContent = "Mini regional projections";
  note.textContent = "Unassigned regions stay on CPU. Unload the brain to change these settings. Studio still checks each device before use.";
  const form = document.createElement("form"), enabled = document.createElement("input");
  enabled.type = "checkbox"; enabled.checked = setting.enabled;
  const toggle = field("Enable regional projections", enabled); toggle.className = "check";
  const choices = regionIds.map(regionId => ({ regionId, select: document.createElement("select") }));
  const save = document.createElement("button"); save.type = "submit"; save.textContent = "Apply regional projections";
  const available = choices.length > 0 && devices.size > 0;
  if (!available) note.textContent += " No fixed compatible accelerator is available for these regions.";
  enabled.disabled = !available && !setting.enabled;
  const routeDraft = () => choices.flatMap(({ regionId, select }) =>
    desired.has(select.value) ? [{ regionId, deviceId: select.value }] : []);
  const rule = document.createElement("p");
  function refreshOptions() {
    const options = [...devices].filter(([id]) => desired.has(id));
    for (const { select } of choices) {
      const previous = select.value;
      select.replaceChildren(new Option("CPU", ""), ...options.map(([id, label]) => new Option(label, id)));
      select.value = desired.has(previous) ? previous : "";
    }
  }
  function updateChoices() {
    for (const { select } of choices) select.disabled = !desired.size || !enabled.checked;
    if (!candidates) {
      save.disabled = !available && (enabled.checked || !setting.enabled);
      return;
    }
    const assigned = new Set(routeDraft().map(route => route.deviceId));
    save.disabled = enabled.checked ? !desired.size || assigned.size !== desired.size : desired.size > 1;
    rule.textContent = enabled.checked ? "Select at least one fixed accelerator and assign each selected accelerator a region."
      : "Keep at most one fixed accelerator when regional projections are disabled.";
  }
  refreshOptions();
  for (const { regionId, select } of choices) {
    select.value = routed.get(regionId) ?? "";
    select.onchange = updateChoices;
  }
  if (candidates) {
    const fixed = document.createElement("fieldset"), legend = document.createElement("legend");
    legend.textContent = "Fixed accelerator set";
    fixed.append(legend);
    for (const [id, name] of devices) {
      const input = document.createElement("input"); input.type = "checkbox"; input.checked = desired.has(id);
      input.setAttribute("aria-label", `Select ${name} for the fixed accelerator set`);
      const label = field(name, input); label.className = "check";
      input.onchange = () => {
        if (input.checked) desired.add(id); else desired.delete(id);
        refreshOptions(); updateChoices();
      };
      fixed.append(label);
    }
    fixed.append(rule); form.append(fixed);
  }
  enabled.onchange = updateChoices;
  updateChoices();
  form.append(toggle, ...choices.map(({ regionId, select }) => field(`Projection device for ${regionId}`, select)), save);
  submitReview(form, () => {
    if (save.disabled) return;
    const routes = enabled.checked ? routeDraft() : [];
    const summary = enabled.checked ? choices.map(({ regionId, select }) =>
      `${regionId}: ${devices.get(select.value) ?? "CPU"}`).join("\n") : "Clear the regional restriction. Studio can still use enabled accelerator allocations.";
    const selected = candidates?.filter(id => desired.has(id));
    const fixed = selected ? `Fixed accelerators: ${selected.map(id => devices.get(id)).join(", ") || "none"}\n\n` : "";
    return { changes: { regionalProjection: { enabled: enabled.checked, routes, ...(selected ? { deviceIds: selected } : {}) } },
      confirm: `${enabled.checked ? "Enable" : "Disable"} Mini regional projections for the selected brain on Studio?\n\n${fixed}${summary}` };
  }, "Mini regional projections updated on Studio.");
  panel.append(title, note, form);
  return panel;
}

function renderAccelerators(id, result, inScope) {
  if (!inScope()) return;
  const area = byId("accelerators");
  const field = (name, input) => {
    const label = document.createElement("label"); label.append(document.createTextNode(name), input); return label;
  };
  const submitReview = (form, read, message) => {
    form.onsubmit = event => {
      event.preventDefault();
      void operation(async () => {
        const stillReviewed = () => inScope() && area.contains(form);
        if (!stillReviewed()) return;
        const change = read();
        if (!change || !window.confirm(change.confirm) || !stillReviewed()) return;
        const updated = await post(brainPath(id) + "/accelerators", {
          configSha256: result.configSha256, confirmed: true, ...change.changes
        });
        if (!stillReviewed()) return;
        const regional = change.changes.regionalProjection;
        if (regional) {
          const saved = updated.regionalProjection;
          const actual = Array.isArray(saved?.routes) ? saved.routes : [];
          const exactDevices = regional.deviceIds === undefined || Array.isArray(saved?.deviceIds) &&
            saved.deviceIds.length === regional.deviceIds.length && regional.deviceIds.every(id => saved.deviceIds.includes(id));
          if (saved?.enabled !== regional.enabled || !Array.isArray(saved?.routes) || actual.length !== regional.routes.length ||
              !regional.routes.every(route => actual.some(row => row?.regionId === route.regionId && row?.deviceId === route.deviceId)) || !exactDevices) {
            throw new Error("Studio did not confirm these exact regional projection settings. Review accelerator settings again.");
          }
        }
        clearResourceReview();
        renderAccelerators(id, updated, inScope); status(message);
      });
    };
  };
  const forms = result.devices.map(device => {
    const form = document.createElement("form"), title = document.createElement("strong");
    title.textContent = `${device.label}${Number.isFinite(device.totalBytes) ? " · " + (device.totalBytes / 1024 ** 3).toFixed(1) + " GiB" : ""}`;
    const enabled = document.createElement("input"); enabled.type = "checkbox"; enabled.checked = device.allocation.enabled;
    const mode = document.createElement("select"); mode.append(new Option("Auto", "auto"), new Option("Manual", "manual"));
    mode.value = device.allocation.mode;
    const percent = document.createElement("input"); percent.type = "number"; percent.min = "1"; percent.max = "100";
    percent.required = true; percent.value = device.allocation.percent;
    const increase = document.createElement("input"); increase.type = "checkbox"; increase.checked = device.allocation.autoIncrease;
    increase.disabled = !result.allowAutomaticIncrease;
    const save = document.createElement("button"); save.type = "submit"; save.textContent = `Apply ${device.label} allocation`;
    form.append(title, field(`Enable ${device.label}`, enabled), field(`${device.label} allocation policy`, mode),
      field(`${device.label} budget (%)`, percent), field("Allow automatic increases", increase), save);
    submitReview(form, () => ({ confirm: `Apply this exact allocation for ${device.label} on Studio?`, changes: { allocation: {
      deviceId: device.id, enabled: enabled.checked, mode: mode.value, percent: Number(percent.value), autoIncrease: increase.checked
    } } }), "Accelerator allocation updated on Studio.");
    if (device.unavailableReason) {
      const detail = document.createElement("p"); detail.textContent = device.unavailableReason; form.append(detail);
    }
    return form;
  });
  const regional = regionalProjectionForm(result, field, submitReview);
  area.replaceChildren(...forms, ...(regional ? [regional] : []));
  if (!forms.length && !regional) status("No accelerators were reported by this Studio host.");
}
click("review-accelerators", () => operation(async () => {
  const id = control("brains"), generation = revision, session = token;
  const inScope = () => !!session && session === token && generation === revision && id === control("brains");
  renderAccelerators(id, await get(brainPath(id) + "/accelerators"), inScope);
}));

const brainSettingLabels = { activeMode: "Active mode",
  bestWorkEnabled: "Best Work", autoLoad: "Auto-load" };

function clearBrainSettings() {
  byId("brain-settings").hidden = true;
  byId("brain-settings").replaceChildren();
}

function showBrainSettings(id, saved) {
  if (id !== control("brains")) return;
  if (saved?.schemaVersion !== 1 || saved.brainId !== id || typeof saved.configSha256 !== "string" ||
      !/^[a-f0-9]{64}$/.test(saved.configSha256) || Object.keys(brainSettingLabels).some(key => typeof saved[key] !== "boolean") ||
      !Number.isSafeInteger(saved.autoLoadRevision) || saved.autoLoadRevision < 0 ||
      !Number.isSafeInteger(saved.bestWorkExplorationBranches) || saved.bestWorkExplorationBranches < 1 || saved.bestWorkExplorationBranches > 16)
    throw new Error("Studio returned incompatible brain settings.");

  const area = byId("brain-settings");
  const saveSetting = (setting, value, summary) => operation(async () => {
    if (id !== control("brains") || value === saved[setting] || !window.confirm(`${summary} for the selected brain on Studio?`)) return;
    const owner = revision;
    clearBrainSettings();
    const result = await post(brainPath(id) + "/settings", { brainId: id, configSha256: saved.configSha256,
      confirmed: true, setting, value, ...(setting === "autoLoad" ? { autoLoadRevision: saved.autoLoadRevision } : {}) });
    if (owner !== revision || id !== control("brains")) return;
    if (result?.[setting] !== value || setting === "autoLoad" && result.autoLoadRevision !== saved.autoLoadRevision + 1)
      throw new Error("Studio did not confirm that setting. Review it again.");
    if (result.configSha256 !== saved.configSha256) {
      clearResourceReview();
      byId("accelerators").replaceChildren();
    }
    showBrainSettings(id, result);
    status("Brain setting saved on Studio.");
  });
  const toggles = Object.entries(brainSettingLabels).map(([setting, label]) => {
    const row = document.createElement("p"), button = document.createElement("button");
    button.type = "button";
    button.textContent = `${saved[setting] ? "Disable" : "Enable"} ${label}`;
    button.onclick = () => void saveSetting(setting, !saved[setting], button.textContent);
    row.append(button);
    return row;
  });
  const form = document.createElement("form"), label = document.createElement("label"), count = document.createElement("input");
  count.type = "number"; count.min = "1"; count.max = "16"; count.required = true; count.value = saved.bestWorkExplorationBranches;
  label.append("Extra Best Work candidates", count);
  const apply = document.createElement("button"); apply.type = "submit"; apply.textContent = "Change extra candidates";
  form.append(label, apply);
  form.onsubmit = event => {
    event.preventDefault();
    void saveSetting("bestWorkExplorationBranches", count.valueAsNumber, `Set extra Best Work candidates to ${count.valueAsNumber}`);
  };
  area.replaceChildren(...toggles, form);
  area.hidden = false;
}

click("review-brain-settings", () => operation(async () => {
  const id = control("brains"), owner = revision;
  clearBrainSettings();
  const saved = await get(brainPath(id) + "/settings");
  if (owner === revision) showBrainSettings(id, saved);
}));

function actionRow(content, label, action) {
  const row = document.createElement("li");
  row.append(document.createTextNode(content + " "));
  if (label && action) {
    const button = document.createElement("button");
    button.type = "button"; button.textContent = label;
    button.addEventListener("click", () => { void operation(action); });
    row.append(button);
  }
  return row;
}

function renderTaskFiles() {
  const selected = control("brains"), path = selected ? brainPath(selected) + "/attachments" : "";
  byId("task-files").replaceChildren(...(stagedFiles.get(selected) ?? []).map(file => actionRow(file.displayName, "Remove", async () => {
    if (selected !== control("brains")) return;
    await call(path + "/" + encodeURIComponent(file.id), { method: "DELETE" });
    stagedFiles.set(selected, (stagedFiles.get(selected) ?? []).filter(item => item.id !== file.id));
    renderTaskFiles();
  })));
}
async function stageTaskFile(file) {
  const id = control("brains"), generation = revision;
  if (!file) return;
  const { attachment } = await (await call(brainPath(id) + "/attachments", { method: "POST", file })).json();
  if (generation !== revision || id !== control("brains")) return;
  if (!attachment || typeof attachment.id !== "string" || attachment.bytes !== file.size)
    throw new Error("Studio did not confirm staging this file.");
  stagedFiles.set(id, [...(stagedFiles.get(id) ?? []), attachment]);
  renderTaskFiles(); status("File attached to the next message only.");
  return true;
}
submit("attach", () => operation(async () => {
  if (await stageTaskFile(byId("attachment-file").files[0])) byId("attach").reset();
}));

function clearCapture() {
  const current = capture; capture = undefined;
  current?.controller.abort();
  for (const id of ["video-preview", "audio-preview"]) {
    const player = byId(id); player.removeAttribute("src"); player.load(); player.hidden = true;
  }
  if (current?.url) URL.revokeObjectURL(current.url);
}
for (const kind of ["microphone", "camera", "screen"]) click("record-" + kind, async () => {
  const id = control("brains");
  if (!token || working || turn || capture || !id || liveInput.isActive() || voice.isActive()) return;
  const current = { id, kind, controller: new AbortController() };
  capture = current; updateControls();
  try {
    current.recording = await recordCapture(kind, current.controller.signal);
    if (capture !== current) return;
    status(`Recording ${kind} on this device.`); updateControls();
    const result = await current.recording.finished;
    if (capture !== current) return;
    if (!result.file) {
      clearCapture(); status(result.error || "Capture discarded."); updateControls(); return;
    }
    current.file = result.file;
    current.url = URL.createObjectURL(result.file);
    const preview = byId(kind === "microphone" ? "audio-preview" : "video-preview");
    preview.src = current.url; preview.hidden = false;
    status("Review the capture before attaching."); updateControls();
  } catch (error) {
    if (capture === current) { clearCapture(); displayError(error); updateControls(); }
  }
});
click("stop-capture", () => capture?.recording?.stop());
click("discard-capture", () => { clearCapture(); status("Capture discarded."); updateControls(); });
click("attach-capture", () => operation(async () => {
  const current = capture;
  if (!current?.file || current.id !== control("brains")) return;
  if (await stageTaskFile(current.file) && capture === current) clearCapture();
}));
document.addEventListener("visibilitychange", () => {
  if (document.hidden && capture && capture.kind !== "screen" && !capture.file) {
    clearCapture(); status("Capture stopped when this tab went into the background."); updateControls();
  }
});

async function listToolReviews() {
  const id = control("brains"), generation = revision, base = brainPath(id);
  const isCurrent = () => id === control("brains") && generation === revision;
  const { reviews } = await get(base + "/tool-reviews");
  if (!isCurrent()) return;
  byId("tool-reviews").replaceChildren(...(reviews ?? []).map(({ turnId, actionEventId }) => {
    const row = document.createElement("li"), detail = document.createElement("pre");
    const open = document.createElement("button");
    open.type = "button"; open.textContent = "Open tool review";
    detail.className = "draft";
    open.onclick = async () => {
      open.disabled = true;
      try {
        const path = base + `/chat/${encodeURIComponent(turnId)}/tool-review/${encodeURIComponent(actionEventId)}`;
        const review = await get(path);
        if (!isCurrent() || review.actionEventId !== actionEventId || !/^[a-f0-9]{64}$/.test(review.reviewId)) return;
        detail.textContent = `${review.toolId} · ${review.action}\n${review.argumentDetails}\n${review.advisory ?? ""}`;
        const decisions = ["approve", "decline"].map(choice => {
          const button = document.createElement("button");
          button.type = "button"; button.textContent = choice === "approve" ? "Approve once" : "Decline";
          button.onclick = async () => {
            if (!isCurrent()) return;
            for (const control of decisions) control.disabled = true;
            try {
              const { state } = await post(path, { choice, reviewId: review.reviewId });
              if (isCurrent()) {
                row.remove();
                status(state === "approval-required" ? "The review changed. Refresh tool reviews."
                  : state === "failed" || state === "stopped" && choice === "approve" ? "The approved tool did not complete."
                  : "Studio recorded the decision.");
              }
            } catch (error) {
              if (isCurrent()) displayError(error);
            }
          };
          return button;
        });
        row.replaceChildren(detail, ...decisions);
      } catch (error) { if (isCurrent()) displayError(error); open.disabled = false; }
    };
    row.append(open);
    return row;
  }));
  if (!reviews?.length) status("No eligible tool reviews for this session.");
}
click("list-reviews", () => listToolReviews().catch(displayError));

async function listQuestions() {
  const id = control("brains"), generation = revision, path = brainPath(id) + "/questions";
  const isCurrent = () => id === control("brains") && generation === revision;
  const { questions } = await get(path);
  if (!isCurrent()) return;
  byId("questions").replaceChildren(...(questions ?? []).map(question => {
    const row = document.createElement("li"), title = document.createElement("strong");
    title.textContent = question.prompt;
    row.append(title);
    if (question.detail) {
      const detail = document.createElement("p"); detail.textContent = question.detail; row.append(detail);
    }
    const form = document.createElement("form"), inputs = [];
    if (question.mode !== "text") for (const option of question.options ?? []) {
      const label = document.createElement("label"), input = document.createElement("input");
      label.className = "check";
      input.type = question.mode === "multiple" ? "checkbox" : "radio";
      input.name = "answer-option";
      input.value = option.id;
      label.append(input, document.createTextNode(option.label));
      form.append(label); inputs.push(input);
    }
    let written;
    if (question.mode === "text" || question.allowOther) {
      const label = document.createElement("label");
      written = document.createElement("textarea");
      written.maxLength = 16384; written.rows = 2;
      label.append(document.createTextNode(question.mode === "text" ? "Answer" : "Other answer"), written);
      form.append(label);
    }
    const save = document.createElement("button");
    save.type = "submit"; save.textContent = question.explicitResponseRequired ? "Confirm choice" : "Save answer"; form.append(save); row.append(form);
    form.onsubmit = async event => {
      event.preventDefault();
      if (!isCurrent() || save.disabled) return;
      const optionIds = inputs.filter(input => input.checked).map(input => input.value);
      const text = written?.value.trim();
      if (text && optionIds.length || !text && (!optionIds.length ||
          optionIds.length < (question.minSelections ?? 1) || optionIds.length > (question.maxSelections ?? inputs.length))) {
        status("Give one valid answer for this question."); return;
      }
      save.disabled = true;
      try {
        const result = await post(path + "/" + encodeURIComponent(question.id) + "/respond", {
          requestSha256: question.requestSha256, response: text ? { text } : { optionIds },
          ...(question.reviewToken ? { reviewToken: question.reviewToken } : {})
        });
        if (!isCurrent()) return;
        if (result.questionId !== question.id || result.status !== "answered") throw new Error("Studio did not confirm this answer.");
        row.remove(); status("Answer saved on Studio.");
      } catch (error) { if (isCurrent()) { displayError(error); save.disabled = false; } }
    };
    return row;
  }));
  if (!questions?.length) status("No pending questions.");
}
click("list-questions", () => listQuestions().catch(displayError));

async function listRecovery() {
  const id = control("brains"), path = brainPath(id) + "/recovery-points";
  const { points, revision: savedRevision } = await get(path);
  if (id !== control("brains")) return;
  byId("recovery-points").replaceChildren(...(points ?? []).map(point => actionRow(point.label || "Saved recovery point", "Restore", async () => {
    if (control("brains") !== id || !window.confirm("Restore this exact brain recovery point on Studio?")) return;
    await post(path + "/" + encodeURIComponent(point.id) + "/restore", { revision: savedRevision, checksum: point.checksum });
    await history(); await listRecovery(); status("Recovery point restored on Studio.");
  })));
}
click("list-recovery", () => operation(listRecovery));
submit("create-recovery", () => operation(async () => {
  if (!window.confirm("Save a recovery point for the selected brain on Studio?")) return;
  await post(brainPath() + "/recovery-points", { label: control("recovery-label").trim() });
  byId("create-recovery").reset(); await listRecovery(); status("Recovery point saved on Studio.");
}));

function clearMapGraph(panel) {
  const dialog = mapGraphViewports.get(panel)?.dialog, expanded = dialog?.open;
  if (expanded) dialog.close();
  panel.replaceChildren();
  panel.hidden = true;
  panel.style.removeProperty("--map-graph-scale");
  mapGraphViewports.delete(panel);
  if (expanded) byId("map-panel").querySelector("summary").focus({ preventScroll: true });
}

function createMapGraphViewport(panel, scope) {
  const toolbar = document.createElement("div"), zoom = document.createElement("label"), slider = document.createElement("input");
  toolbar.className = "map-graph-zoom";
  slider.type = "range"; slider.min = "40"; slider.max = "800"; slider.value = "100";
  slider.setAttribute("aria-label", "Graph zoom");
  const amount = document.createElement("span");
  const resize = () => {
    panel.style.setProperty("--map-graph-scale", String(slider.valueAsNumber / 100));
    amount.textContent = slider.value + "%";
    slider.setAttribute("aria-valuetext", amount.textContent);
  };
  slider.addEventListener("input", resize);
  resize();
  zoom.append("Graph zoom", slider, amount);
  const viewport = document.createElement("div"), dialog = document.createElement("dialog");
  viewport.className = "map-graph-viewport";
  viewport.tabIndex = 0;
  viewport.setAttribute("role", "region"); viewport.setAttribute("aria-label", "Graph viewport");
  dialog.className = "map-graph-dialog";
  const state = { scope, viewport, dialog, spatial: false, yaw: 0, pitch: 0 };
  const button = (label, action) => {
    const element = document.createElement("button");
    element.type = "button"; element.textContent = label; element.onclick = action;
    return element;
  };
  const pan = document.createElement("div");
  pan.className = "map-graph-pan"; pan.setAttribute("role", "group"); pan.setAttribute("aria-label", "Pan graph");
  for (const [icon, direction, dx, dy] of [["←", "left", -1, 0], ["↑", "up", 0, -1], ["↓", "down", 0, 1], ["→", "right", 1, 0]]) {
    const move = button(icon, () => viewport.scrollBy(dx * viewport.clientWidth / 2, dy * viewport.clientHeight / 2));
    move.title = "Pan graph " + direction; move.setAttribute("aria-label", move.title);
    pan.append(move);
  }
  const reset = button("Reset graph view", () => {
    slider.value = "100"; resize();
    state.emptyPan = undefined;
    state.resetRotation?.();
    viewport.scrollTo(0, 0);
  });
  viewport.addEventListener("keydown", event => {
    if (event.target !== viewport || !state.spatial || event.shiftKey) return;
    const move = { ArrowLeft: [-0.25, 0], ArrowRight: [0.25, 0], ArrowUp: [0, -0.25], ArrowDown: [0, 0.25] }[event.key];
    if (move) { event.preventDefault(); state.rotate?.(...move); }
  });
  const expand = button("Expand graph", () => setExpanded(!dialog.open));
  expand.setAttribute("aria-expanded", "false");
  function setExpanded(expanded) {
    const { scrollLeft, scrollTop } = viewport;
    if (expanded) { dialog.append(toolbar, viewport); dialog.showModal(); }
    else { dialog.close(); panel.prepend(toolbar, viewport); }
    expand.textContent = expanded ? "Collapse graph" : "Expand graph";
    expand.setAttribute("aria-expanded", String(expanded));
    viewport.scrollTo(scrollLeft, scrollTop);
    expand.focus({ preventScroll: true });
  }
  dialog.addEventListener("cancel", event => { event.preventDefault(); setExpanded(false); });
  toolbar.append(zoom, pan, reset, expand);
  panel.replaceChildren(toolbar, viewport, dialog);
  mapGraphViewports.set(panel, state);
  return state;
}

// Same stable-ID sphere and perspective as Studio. These are display coordinates only.
function savedGraphPosition(id, yaw, pitch) {
  const hash = seed => {
    let n = seed;
    for (let index = 0; index < id.length; index++) n = Math.imul(n ^ id.charCodeAt(index), 16_777_619);
    n = Math.imul(n ^ (n >>> 16), 0x85ebca6b);
    n = Math.imul(n ^ (n >>> 13), 0xc2b2ae35);
    return ((n ^ (n >>> 16)) >>> 0) / 0x1_0000_0000;
  };
  const longitude = hash(2_166_136_261) * Math.PI * 2, vertical = hash(2_246_822_519) * 2 - 1;
  const radius = 0.3 + hash(3_266_489_917) * 0.7, ring = Math.sqrt(1 - vertical * vertical) * radius;
  const x = Math.cos(longitude) * ring, y = vertical * radius, z = Math.sin(longitude) * ring;
  const xRotated = x * Math.cos(yaw) + z * Math.sin(yaw), zRotated = -x * Math.sin(yaw) + z * Math.cos(yaw);
  const yRotated = y * Math.cos(pitch) - zRotated * Math.sin(pitch), depth = y * Math.sin(pitch) + zRotated * Math.cos(pitch);
  const perspective = 1 / (1.8 - depth * 0.5);
  return { x: 500 + xRotated * 620 * perspective, y: 325 + yRotated * 400 * perspective, depth };
}

function showMapGraph(graph, records, regionId, panel, scope) {
  const live = graph?.kind === "live-router";
  let state = mapGraphViewports.get(panel);
  if (state && state.scope !== scope) { clearMapGraph(panel); state = undefined; }
  if (!graph?.nodes?.length) {
    if (!live || !state) { clearMapGraph(panel); return; }
    // An all-silent frame isn't a new capture. Keep the controls and the previous view for the next drawable frame.
    const { viewport } = state;
    state.emptyPan ??= [viewport.scrollLeft, viewport.scrollTop];
    const empty = document.createElement("p"); empty.textContent = "No firing or contact channels to draw for this frame.";
    viewport.replaceChildren(empty);
    return;
  }
  panel.hidden = false;
  state ??= createMapGraphViewport(panel, scope);
  const { viewport, dialog, selected } = state;
  const scroll = state.emptyPan ?? [viewport.scrollLeft, viewport.scrollTop];
  state.emptyPan = undefined;
  viewport.replaceChildren();
  const title = { cortex: "Saved connection graph", synapses: "Saved synapse graph", assembly: "Saved assembly graph",
    aggregates: "Saved pathway graph", "activation-bands": "Saved activation bands", combined: "Combined saved Brain Map",
    "live-router": "Live router graph" }[graph.kind];
  panel.setAttribute("aria-label", title || "Saved region graph");
  dialog.setAttribute("aria-label", title || "Saved region graph");
  const legend = document.createElement("p");
  legend.textContent = live ? "Live router graph · Highlighted channels fired in the latest recorded frame. Transmission does not imply firing."
    : title || "Saved regions · Solid: contains · Dashed: bridge";
  const selection = document.createElement("div");
  selection.className = "map-graph-selection";
  const connections = document.createElement("div");
  connections.setAttribute("role", "status");
  const drillDown = document.createElement("button");
  drillDown.type = "button";
  drillDown.hidden = true;
  selection.append(connections, drillDown);
  const svg = name => document.createElementNS("http://www.w3.org/2000/svg", name);
  const lines = svg("svg");
  lines.setAttribute("aria-hidden", "true");
  const defs = svg("defs"), arrow = svg("marker"), tip = svg("polyline");
  arrow.id = panel.id + "-arrow";
  for (const [key, value] of Object.entries({ markerWidth: "7", markerHeight: "7", refX: "7", refY: "3.5", orient: "auto" }))
    arrow.setAttribute(key, value);
  tip.setAttribute("points", "1,1 6,3.5 1,6");
  tip.setAttribute("stroke-dasharray", "none");
  arrow.append(tip);
  defs.append(arrow);
  lines.append(defs);
  const canvas = document.createElement("div");
  canvas.className = "map-graph-canvas";
  const spatialAllowed = !graph.kind || graph.kind === "combined";
  const buttons = [];
  let restoreSelection;
  for (const { id, label, action, targetId = id, detail, fired } of graph.nodes) {
    const node = document.createElement("button");
    node.type = "button";
    node.textContent = label;
    if (!title) {
      node.addEventListener("click", () => void operation(() => readMap({
        ...(id !== "root" ? { regionId: id } : {}), view: "owners"
      })));
    } else {
      if (live && fired) node.className = "map-graph-fired";
      node.setAttribute("aria-pressed", "false");
      const select = () => {
        state.selected = id;
        for (const button of buttons) button.setAttribute("aria-pressed", String(button === node));
        const recordIds = new Set(graph.edges.filter(edge => edge.source === id || edge.target === id).map(edge => edge.recordId));
        const matching = records.filter(record => recordIds.has(record.id) || record.kind === "aggregate" && record.id === id).map(record => {
          const line = document.createElement("li");
          line.textContent = `${record.label} — ${record.detail}`;
          if (record.kind === "pathway" && record.targetId) {
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = `Open pathway: ${record.label}`;
            button.onclick = () => void operation(() => readMap({ ...regionId,
              view: graph.kind === "combined" ? "combined-pathway" : "pathway", subjectId: record.targetId }));
            line.append(" ", button);
          }
          return line;
        });
        const summary = document.createElement("strong");
        summary.textContent = label;
        const list = document.createElement("ul");
        list.append(...matching);
        const observation = document.createElement("div");
        observation.textContent = detail || "";
        connections.replaceChildren(summary, ...(detail ? [observation] : []), list);
        const target = action === "synapses" || action === "assembly-members" || action === "activation-band" || action === "region-neurons"
          ? { ...regionId, view: action, subjectId: targetId }
          : action === "owners" ? { ...(targetId === "root" ? {} : { regionId: targetId }), view: action }
          : action === "owner" ? { view: action, ownerId: targetId }
          : action === "connections" ? { view: action, moduleId: targetId, row: 0 } : undefined;
        drillDown.hidden = !target;
        drillDown.textContent = ({ synapses: "Open selected neuron", "assembly-members": "Open selected assembly",
          "activation-band": "Open selected activation band",
          "region-neurons": "Open saved region neurons",
          owners: "Open region owners", owner: "Open selected owner", connections: "Open stored connections" })[action] ?? "";
        drillDown.onclick = target ? () => void operation(() => readMap(target)) : null;
      };
      node.addEventListener("click", select);
      if (id === selected) restoreSelection = select;
    }
    buttons.push(node);
    canvas.append(node);
  }
  const draw = () => {
    const spatial = spatialAllowed && state.spatial;
    canvas.classList.toggle("map-graph-spatial", spatial);
    canvas.classList.toggle("map-graph-spatial-dense", spatial && buttons.length > 24);
    viewport.setAttribute("aria-label", spatial ? "3D graph viewport; display layout, not anatomy" : "Graph viewport");
    const positions = new Map(graph.nodes.map(({ id }, index) => [id, spatial ? savedGraphPosition(id, state.yaw, state.pitch)
      : { x: 54, y: index * 44 + 22, depth: 0 }]));
    buttons.forEach((node, index) => {
      const point = positions.get(graph.nodes[index].id);
      node.style.left = spatial ? `${point.x / 10}%` : "";
      node.style.top = spatial ? `${point.y / 6.5}%` : "";
      node.style.zIndex = spatial ? String(Math.round((point.depth + 1) * 100) + 1) : "";
    });
    lines.setAttribute("viewBox", spatial ? "0 0 1000 650" : `0 0 54 ${positions.size * 44}`);
    if (spatial) lines.setAttribute("preserveAspectRatio", "none");
    else lines.removeAttribute("preserveAspectRatio");
    lines.replaceChildren(defs);
    for (const edge of graph.edges) {
      const from = positions.get(edge.source), to = positions.get(edge.target);
      if (!from || !to) continue;
      const path = svg("path"), x = edge.kind === "bridge" ? 5 : 24;
      const data = spatial ? (edge.source === edge.target
        ? `M${from.x} ${from.y} Q${from.x - 45} ${from.y - 45} ${from.x} ${from.y - 45} Q${from.x + 45} ${from.y - 45} ${from.x} ${from.y}`
        : `M${from.x} ${from.y} L${(from.x + to.x) / 2} ${(from.y + to.y) / 2} L${to.x} ${to.y}`)
        : (from.y === to.y ? `M54 ${from.y} C${x} ${from.y - 20} ${x} ${from.y + 20} 54 ${from.y}`
          : `M54 ${from.y} C${x} ${from.y} ${x} ${to.y} 54 ${to.y}`);
      path.setAttribute("d", data);
      path.setAttribute("class", edge.kind === "bridge" ? "map-graph-bridge" : "map-graph-membership");
      path.setAttribute(spatial ? "marker-mid" : "marker-end", `url(#${arrow.id})`);
      lines.append(path);
    }
  };
  canvas.prepend(lines);
  viewport.append(legend);
  if (spatialAllowed) {
    const controls = document.createElement("div"), rotations = document.createElement("div");
    controls.className = "map-graph-dimensions";
    controls.setAttribute("role", "group"); controls.setAttribute("aria-label", "Graph dimensions");
    rotations.className = "map-graph-dimensions";
    const note = document.createElement("p");
    note.textContent = "3D positions show layout, not anatomy or activity. Use 2D to browse a dense map as a list.";
    const button = (name, action) => {
      const value = document.createElement("button");
      value.type = "button"; value.textContent = name; value.onclick = action;
      return value;
    };
    const setDimension = spatial => {
      state.spatial = spatial;
      two.setAttribute("aria-pressed", String(!spatial));
      three.setAttribute("aria-pressed", String(spatial));
      rotations.hidden = note.hidden = !spatial;
      draw();
    };
    const two = button("2D", () => setDimension(false)), three = button("3D", () => setDimension(true));
    state.rotate = (yaw, pitch) => {
      state.yaw = (state.yaw + yaw) % (2 * Math.PI);
      state.pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, state.pitch + pitch));
      draw();
    };
    state.resetRotation = () => { state.yaw = state.pitch = 0; draw(); };
    for (const [icon, direction, yaw, pitch] of [["←", "left", -0.25, 0], ["→", "right", 0.25, 0], ["↑", "up", 0, -0.25], ["↓", "down", 0, 0.25]]) {
      const rotate = button(icon, () => state.rotate(yaw, pitch));
      rotate.title = "Rotate graph " + direction;
      rotate.setAttribute("aria-label", rotate.title);
      rotations.append(rotate);
    }
    rotations.append(button("Reset rotation", state.resetRotation));
    controls.append(two, three, rotations);
    viewport.append(controls, note);
    setDimension(state.spatial);
  } else draw();
  if (title) viewport.append(selection);
  viewport.append(canvas);
  restoreSelection?.();
  viewport.scrollTo(...scroll);
}

async function readMap(scope = {}, cursor) {
  const id = control("brains"), owner = revision;
  const query = new URLSearchParams({ ...scope, ...(cursor ? { cursor } : {}) });
  const page = await get(brainPath(id) + "/map" + (query.size ? "?" + query : ""));
  if (owner !== revision || id !== control("brains")) return;
  const fencedRow = scope.subjectId && ["connections", "controls"].includes(scope.view);
  if (page.schemaVersion !== 1 || (page.view ?? "topology") !== (scope.view ?? "topology") || (page.ownerId ?? null) !== (scope.ownerId ?? null) ||
      (page.subjectId ?? null) !== (scope.subjectId ?? null) ||
      (fencedRow || scope.view === "rows") && page.moduleId !== scope.moduleId ||
      fencedRow && page.row !== Number(scope.row))
    throw new Error("Studio returned a different Brain Map owner.");
  const selectedRegion = scope.regionId ?? page.regionId;
  const regionId = selectedRegion && selectedRegion !== "root" ? { regionId: selectedRegion } : {};
  const controlRows = page.view === "controls";
  const list = (page.records ?? []).map(row => {
    if (row.kind === "detail") {
      const item = document.createElement("li"), details = document.createElement("details");
      const summary = document.createElement("summary"), content = document.createElement("pre");
      summary.textContent = row.label; content.textContent = row.detail;
      content.style.whiteSpace = "pre-wrap"; content.style.overflowWrap = "anywhere";
      details.append(summary, content); item.append(details); return item;
    }
    const moduleView = row.kind === "control-module" ? "controls" : row.kind === "module" ? "connections" : undefined;
    const storedView = row.kind === "control-row" ? "controls" : row.kind === "module-row" ? "connections" : undefined;
    const storedRow = Number(row.id);
    if (page.view === "rows" && storedView && Number.isSafeInteger(storedRow) && String(storedRow) === row.id &&
        storedRow >= 0 && storedRow < page.moduleRows && /^[a-f0-9]{64}$/.test(row.targetId ?? "")) {
      return actionRow(row.label + " — " + row.detail, "Open " + row.label.toLowerCase(), () =>
        readMap({ ...regionId, view: storedView, moduleId: page.moduleId, row: storedRow, subjectId: row.targetId }));
    }
    const target = moduleView ? { ...regionId, view: moduleView, moduleId: row.moduleId ?? row.id, row: 0 }
      : row.kind === "owner" && page.view === "owners" ? { ...regionId, view: "owner", ownerId: row.id }
      : row.kind === "pathway" && row.targetId ? { ...regionId, view: page.view === "combined" ? "combined-pathway" : "pathway", subjectId: row.targetId }
      : row.kind === "aggregate" && row.targetId && (page.view === "activation-bands" || page.view === "aggregates")
        ? { ...regionId, view: page.view === "activation-bands" ? "activation-band" : "region-neurons", subjectId: row.targetId }
      : row.kind === "neuron" || row.kind === "assembly" ? { ...regionId,
        view: row.kind === "neuron" ? "synapses" : "assembly-members", subjectId: row.targetId ?? row.id }
      : row.kind === "region" && row.id !== selectedRegion ? { regionId: row.id, view: "owners" } : undefined;
    return actionRow(`${row.label} — ${row.detail}`, target ? (moduleView === "controls" ? "Open saved controls" : "Open") : undefined,
      () => readMap(target));
  });
  mapRowSelection = undefined;
  if (controlRows || page.view === "connections") {
    const next = { ...regionId, view: page.view, moduleId: page.moduleId, ...(page.subjectId ? { subjectId: page.subjectId } : {}) };
    if (page.available && page.moduleId === scope.moduleId && page.row === Number(scope.row) &&
        Number.isSafeInteger(page.moduleRows) && page.moduleRows > 0 && page.row >= 0 && page.row < page.moduleRows) {
      mapRowSelection = { scope: next, count: page.moduleRows };
      const field = byId("map-stored-row");
      field.max = String(page.moduleRows - 1);
      field.value = String(page.row);
      list.unshift(actionRow(page.moduleRows + " stored rows", "List saved rows", () =>
        readMap({ ...next, view: "rows" })));
    }
    const currentRow = `Current ${controlRows ? "control " : ""}row: ${page.row}`;
    if (page.row > 0) list.push(actionRow(currentRow, "Previous row", () => readMap({ ...next, row: page.row - 1 })));
    if (page.row + 1 < page.moduleRows) list.push(actionRow(currentRow, "Next row", () => readMap({ ...next, row: page.row + 1 })));
  }
  if (page.view === "assembly-members" && page.available)
    list.push(actionRow("This assembly", "Inspect saved synapses", () => readMap({ ...regionId, view: "synapses", subjectId: page.subjectId })));
  byId("map-records").replaceChildren(...list);
  const graphScope = JSON.stringify([page.view, selectedRegion, page.ownerId, page.subjectId, page.moduleId]);
  showMapGraph(controlRows ? undefined : page.graph, page.records ?? [], regionId, byId("map-graph"), graphScope);
  mapScope = scope;
  mapCursor = page.nextCursor;
  byId("map-more").hidden = !mapCursor;
  byId("map-row-selection").hidden = !mapRowSelection;
  status(page.available ? (controlRows ? "Saved control row read on Studio." : "Saved Brain Map read on Studio.")
    : page.reason || "No saved map is available.");
}
click("brain-map", () => operation(() => readMap()));
click("map-combined", () => operation(() => readMap({ view: "combined" })));
click("map-modules", () => operation(() => readMap({ ...(mapScope?.regionId ? { regionId: mapScope.regionId } : {}), view: "modules" })));
click("map-owners", () => operation(() => readMap({ ...(mapScope?.regionId ? { regionId: mapScope.regionId } : {}), view: "owners" })));
click("map-neurons", () => operation(() => readMap({ view: "neurons" })));
click("map-assemblies", () => operation(() => readMap({ view: "assemblies" })));
click("map-aggregates", () => operation(() => readMap({ view: "aggregates" })));
click("map-activation-bands", () => operation(() => readMap({ view: "activation-bands" })));
click("map-more", () => operation(() => readMap(mapScope, mapCursor)));
// Full committed inspection uses the same typed source filters as Studio.
// The viewport is paged by the host and never approximates missing graph data.
{
  const form = document.createElement("form"), title = document.createElement("h3");
  title.textContent = "Complete saved-source inspector"; form.append(title);
  const fields = {};
  for (const [key, label, choices] of [
    ["entity", "Source", ["catalog", "cortex", "substrate"]], ["facet", "Facet", []],
    ["regionId", "Exact catalog region"], ["search", "Source label/ID search"], ["group", "Cortical group"],
    ["moduleId", "Stored module ID"], ["row", "Inspector stored row"], ["offset", "Initial stored column offset"], ["ownerId", "Catalog owner ID"],
    ["region", "Substrate region"], ["connectedTo", "Synapse endpoint"], ["membersOf", "Assembly membership"],
    ["sourceRegion", "Pathway source region"], ["targetRegion", "Pathway target region"],
    ["activationBand", "Saved activation band", ["", "quiet", "medium", "high"]], ["zoom", "Substrate zoom (0–1)"]
  ]) {
    const wrapper = document.createElement("label"), input = document.createElement(choices ? "select" : "input");
    wrapper.textContent = label + " "; input.setAttribute("aria-label", label);
    if (choices) for (const choice of choices) { const option = document.createElement("option"); option.value = choice; option.textContent = choice || "All"; input.append(option); }
    else input.maxLength = 1024;
    fields[key] = input; wrapper.append(input); form.append(wrapper);
  }
  const applicable = () => ["entity", "facet", "regionId", ...({ catalog: ["ownerId"], cortex: ["search", "group", "moduleId", "row", "offset"],
    substrate: ["search", "region", "connectedTo", "membersOf", "sourceRegion", "targetRegion", "activationBand", "zoom"] })[fields.entity.value]];
  const update = () => {
    const facets = { catalog: ["all", "overview", "members", "owner"], cortex: ["modules", "rows", "elements", "links", "boundaries"], substrate: ["neurons", "assemblies", "synapses", "overview"] };
    fields.facet.replaceChildren(...facets[fields.entity.value].map(value => { const option = document.createElement("option"); option.value = option.textContent = value; return option; }));
    for (const [key, input] of Object.entries(fields)) input.parentElement.hidden = !applicable().includes(key);
  };
  fields.entity.addEventListener("change", update); update();
  const apply = document.createElement("button"); apply.type = "submit"; apply.textContent = "Inspect exact stored source"; form.append(apply);
  form.addEventListener("submit", event => { event.preventDefault(); operation(() => {
    const filters = Object.fromEntries(Object.entries(fields).filter(([key, input]) => applicable().includes(key) && input.value).map(([key, input]) => [key, input.value]));
    return readMap({ view: "inspect", subjectId: JSON.stringify(filters) });
  }); });
  byId("map-records").before(form);
}
submit("map-row-selection", () => operation(async () => {
  const selection = mapRowSelection;
  if (!selection) return;
  const raw = control("map-stored-row"), row = Number(raw);
  if (!/^[0-9]+$/.test(raw) || !Number.isSafeInteger(row) || row >= selection.count)
    throw new Error(`Enter a stored row from 0 to ${selection.count - 1}.`);
  await readMap({ ...selection.scope, row });
}));

function retireMapActivity(owner, captureId = owner.captureId) {
  if (!captureId || !token || token !== owner.token) return;
  void call(owner.path + "/" + encodeURIComponent(captureId), { method: "DELETE" }).catch(() => undefined);
}

function stopMapActivity(hide = true) {
  const owner = mapActivity;
  mapActivity = undefined;
  if (owner) { clearTimeout(owner.timer); retireMapActivity(owner); }
  byId("map-activity").hidden = hide;
  byId("map-stop").hidden = true;
  byId("map-contact-window").hidden = true;
  clearMapGraph(byId("map-live-graph"));
  if (hide) {
    byId("map-activity-frames").replaceChildren();
    byId("map-contact-events").replaceChildren();
    byId("map-contact-note").hidden = true;
  }
  byId("map-watch").disabled = !token || !control("brains");
  byId("map-first-channel").disabled = byId("map-channel-count").disabled = false;
  byId("map-contacts").disabled = byId("map-contact-offset").disabled = byId("map-contact-count").disabled = false;
}

function showLiveMapGraph(owner, active) {
  const panel = byId("map-live-graph");
  const latest = owner.frames[0];
  const events = owner.contactEvents;
  const channels = new Set(latest?.channels ?? []);
  for (const event of events) { channels.add(event.sourceChannel); channels.add(event.targetChannel); }
  const key = JSON.stringify([active, latest, events]);
  if (owner.graphKey === key) return;
  owner.graphKey = key;
  const label = channel => "Channel " + channel;
  const nodes = [...channels].sort((a, b) => a - b).map(channel => {
    const fired = latest?.channels.includes(channel) ?? false;
    return { id: String(channel), label: label(channel), fired,
      detail: latest ? (fired ? "Fired" : "Did not fire") + " in the latest recorded frame." : "No firing frame recorded yet." };
  });
  const edges = events.map(event => ({ source: String(event.sourceChannel), target: String(event.targetChannel),
    kind: "contact", recordId: String(event.sequence) }));
  const records = events.map(event => ({ id: String(event.sequence), kind: "transmission",
    label: `${label(event.sourceChannel)} → ${label(event.targetChannel)}`,
    detail: `${event.classification} · Contribution: ${event.effectiveContribution}` }));
  showMapGraph(active ? { kind: "live-router", nodes, edges } : undefined, records, {}, panel, owner);
}

function validMapActivity(reply, owner) {
  const id = reply?.captureId;
  const transmissions = reply?.transmissions;
  const window = transmissions?.window;
  const validWindow = window === undefined || (transmissions.available && Number.isSafeInteger(window?.offset) &&
    window.offset >= 0 && window.offset <= 65535 && Number.isSafeInteger(window.count) && window.count >= 0 && window.count <= owner.contactPageSize &&
    Number.isSafeInteger(window.total) && window.total >= window.offset + window.count &&
    window.hasPrevious === (window.offset > 0) && typeof window.hasNext === "boolean");
  const inRange = value => Number.isSafeInteger(value) && value >= reply.channelStart && value < reply.channelStart + reply.channelCount;
  const validContacts = !reply?.active || (owner.contacts ? transmissions &&
    typeof transmissions.available === "boolean" && Number.isSafeInteger(transmissions.droppedRecords) &&
    transmissions.droppedRecords >= 0 && Array.isArray(transmissions.events) && transmissions.events.length <= 24 &&
    transmissions.events.every(event => Number.isSafeInteger(event?.sequence) && event.sequence > 0 &&
      Number.isFinite(event.observedAtUnix) && event.observedAtUnix > 0 && event.observedAtUnix <= 8.64e12 &&
      inRange(event.sourceChannel) && inRange(event.targetChannel) && Number.isFinite(event.effectiveContribution) &&
      event.classification === (event.effectiveContribution > 0 ? "excitatory" : event.effectiveContribution < 0 ? "inhibitory" : "zero"))
    : transmissions === undefined);
  return validContacts && validWindow && reply?.schemaVersion === 1 && reply.brainId === owner.brainId &&
    (id === null || typeof id === "string" && /^[A-Za-z0-9-]{1,128}$/.test(id)) &&
    (!owner.captureId || id === owner.captureId) && typeof reply.active === "boolean" &&
    typeof reply.available === "boolean" && (!reply.active || !!id && reply.available && reply.channelCount > 0) &&
    Number.isSafeInteger(reply.channelStart) && reply.channelStart >= 0 &&
    Number.isSafeInteger(reply.channelCount) && reply.channelCount >= 0 && reply.channelCount <= 64 &&
    (!reply.active || reply.channelStart === owner.start && reply.channelCount <= owner.count) &&
    Number.isSafeInteger(reply.channelStart + reply.channelCount) &&
    Number.isSafeInteger(reply.droppedFrames) && reply.droppedFrames >= 0 &&
    (reply.reason === null || typeof reply.reason === "string") &&
    Array.isArray(reply.frames) && reply.frames.length <= 64 && reply.frames.every(frame =>
      reply.available && Number.isSafeInteger(frame?.sequence) && frame.sequence > 0 &&
      Number.isFinite(frame.observedAtUnix) && frame.observedAtUnix > 0 && frame.observedAtUnix <= 8.64e12 &&
      Array.isArray(frame.spikes) && frame.spikes.length === reply.channelCount && frame.spikes.every(value => value === 0 || value === 1));
}

function startMapActivity() {
  const brainId = control("brains");
  if (mapActivity || !token || !brainId || document.hidden || !byId("map-panel").open) return;
  const start = byId("map-first-channel").valueAsNumber, count = byId("map-channel-count").valueAsNumber;
  const contacts = byId("map-contacts").checked, offset = byId("map-contact-offset").valueAsNumber;
  const contactPageSize = byId("map-contact-count").valueAsNumber;
  if (!Number.isSafeInteger(start) || start < 0 || !Number.isSafeInteger(count) || count < 1 || count > 64 ||
      start > 0x7fffffff - count) return status("Choose a nonnegative first channel and between 1 and 64 channels.");
  if (contacts && (!Number.isSafeInteger(offset) || offset < 0 || offset > 65535)) return status("Choose a valid contact offset.");
  if (contacts && (!Number.isSafeInteger(contactPageSize) || contactPageSize < 1 || contactPageSize > 128)) return status("Choose between 1 and 128 contacts.");
  const owner = { brainId, token, revision, start, count, contacts, contactPageSize, path: brainPath(brainId) + "/map/activity",
    frames: [], sequence: 0, contactEvents: [], contactSequence: 0 };
  mapActivity = owner;
  const current = () => mapActivity === owner && revision === owner.revision && token === owner.token &&
    brainId === control("brains") && byId("map-panel").open && !document.hidden;
  byId("map-watch").disabled = true;
  byId("map-first-channel").disabled = byId("map-channel-count").disabled = true;
  byId("map-contacts").disabled = byId("map-contact-offset").disabled = byId("map-contact-count").disabled = true;
  byId("map-activity").hidden = false;
  byId("map-stop").hidden = false;
  byId("map-activity-frames").replaceChildren();
  byId("map-contact-events").replaceChildren();
  byId("map-contact-note").hidden = true;
  byId("map-contact-window").hidden = true;
  byId("map-activity-note").textContent = "Waiting for Studio’s router observer…";
  const read = async () => {
    try {
      const direction = owner.contactDirection;
      const path = owner.captureId ? owner.path + "/" + encodeURIComponent(owner.captureId) : owner.path;
      const page = owner.captureId ? (direction ? await post(path, { direction }) : await get(path)) :
        await post(path, { start, count, ...(contacts ? { transmissions: true, contactOffset: offset,
          ...(contactPageSize === 16 ? {} : { contactPageSize }) } : {}) });
      if (!validMapActivity(page, owner)) throw new Error("Studio returned an incompatible router activity page.");
      if (!current()) { if (!owner.captureId) retireMapActivity(owner, page.captureId); return; }
      owner.captureId = page.captureId;
      if (direction) owner.contactDirection = undefined;
      for (const frame of page.frames) {
        if (frame.sequence <= owner.sequence) continue;
        owner.sequence = frame.sequence;
        const channels = frame.spikes.flatMap((spike, index) => spike === 1 ? [page.channelStart + index] : []);
        owner.frames = [{ channels, time: frame.observedAtUnix }, ...owner.frames].slice(0, 8);
      }
      if (page.transmissions) {
        const window = page.transmissions.window;
        if (owner.contactWindow?.offset !== window?.offset) { owner.contactEvents = []; owner.contactSequence = 0; }
        owner.contactWindow = window;
        byId("map-contact-window").hidden = !window || !page.active;
        if (window) {
          byId("map-contact-range").textContent = window.count === 0 ? `No contacts in this window (${window.total} total).`
            : `Contacts ${window.offset + 1}–${window.offset + window.count} of ${window.total}`;
          byId("map-contact-previous").disabled = !!owner.contactDirection || !window.hasPrevious;
          byId("map-contact-next").disabled = !!owner.contactDirection || !window.hasNext;
        }
        for (const event of page.transmissions.events) {
          if (event.sequence <= owner.contactSequence) continue;
          owner.contactSequence = event.sequence;
          owner.contactEvents = [event, ...owner.contactEvents].slice(0, 8);
        }
        byId("map-contact-note").hidden = false;
        byId("map-contact-note").textContent = page.transmissions.available ?
          (owner.contactEvents.length ? "Recorded contact contributions, not target firing." : "No contact transmissions recorded yet.") +
            (page.transmissions.droppedRecords ? " Some events were dropped." : "") : "Contact observation is unavailable.";
        byId("map-contact-events").replaceChildren(...owner.contactEvents.map(event => {
          const item = document.createElement("li");
          item.textContent = event.sourceChannel + " → " + event.targetChannel + " · " + event.classification +
            " · Contribution: " + event.effectiveContribution;
          return item;
        }));
      }
      byId("map-activity-frames").replaceChildren(...owner.frames.map(frame => {
        const item = document.createElement("li");
        const time = document.createElement("time");
        time.dateTime = new Date(frame.time * 1000).toISOString();
        time.textContent = new Date(frame.time * 1000).toLocaleTimeString();
        const channels = document.createElement("span");
        channels.textContent = "Fired channels: " + (frame.channels.length ? frame.channels.join(", ") : "none");
        item.append(time, " · ", channels);
        return item;
      }));
      showLiveMapGraph(owner, page.active);
      byId("map-activity-note").textContent = page.active
        ? `Recorded LIF channels ${page.channelStart}–${page.channelStart + page.channelCount - 1}. ${owner.frames.length ? "Showing recent frames." : "No frames recorded yet."}${page.droppedFrames ? " Some frames were dropped." : ""}`
        : page.reason || "Live router activity is unavailable or has ended.";
      if (page.active) owner.timer = setTimeout(() => void read(), 1100);
      else stopMapActivity(false);
    } catch (error) {
      if (!current()) return;
      byId("map-activity-note").textContent = error instanceof Error ? error.message : "Router activity is unavailable.";
      stopMapActivity(false);
    }
  };
  void read();
}

click("map-watch", startMapActivity);
for (const direction of ["previous", "next"]) click("map-contact-" + direction, () => {
  const owner = mapActivity;
  if (!owner?.captureId || owner.contactDirection || !owner.contactWindow?.[direction === "previous" ? "hasPrevious" : "hasNext"]) return;
  owner.contactDirection = direction;
  byId("map-contact-previous").disabled = byId("map-contact-next").disabled = true;
});
byId("map-contacts").addEventListener("change", () => {
  byId("map-contact-offset-label").hidden = byId("map-contact-count-label").hidden = !byId("map-contacts").checked;
});
click("map-stop", () => stopMapActivity());
byId("map-panel").addEventListener("toggle", () => { if (!byId("map-panel").open) stopMapActivity(); });
document.addEventListener("visibilitychange", () => { if (document.hidden) stopMapActivity(); });

async function listEvolution() {
  const id = control("brains"), path = brainPath(id) + "/evolution";
  const { runs } = await get(path);
  if (id !== control("brains")) return;
  byId("evolution-runs").replaceChildren(...(runs ?? []).map(run => {
    const row = actionRow(`${run.activity === "nap" ? "Nap" : "Improvement run"} · ${run.state} · ${run.evaluationPassed ? "evaluation passed" : "not approved for installation"}`);
    for (const command of (run.actions ?? []).filter(value => ["stop", "install", "rollback"].includes(value))) {
      const button = document.createElement("button");
      button.type = "button"; button.textContent = command[0].toUpperCase() + command.slice(1);
      button.addEventListener("click", () => { void operation(async () => {
        if (control("brains") !== id || !window.confirm(`${button.textContent} this exact run on Studio?`)) return;
        await post(path, { command, confirmed: true, candidateId: run.candidateId, revision: run.revision });
        await listEvolution(); status("Studio confirmed the improvement operation.");
      }); });
      row.append(button);
    }
    return row;
  }));
}
click("evolution-refresh", () => operation(listEvolution));
click("nap", () => operation(async () => {
  if (!window.confirm("Start Nap on Studio with the brain’s saved evaluation configuration?")) return;
  const result = await post(brainPath() + "/evolution", { command: "nap", confirmed: true });
  status(`Nap queued on Studio · ${result.runId}`);
  await listEvolution();
}));
submit("evolution-start", () => operation(async () => {
  const objective = control("evolution-objective").trim(), text = control("evolution-text").trim();
  if (!objective || !window.confirm("Start this improvement run on Studio? It will not install itself.")) return;
  const result = await post(brainPath() + "/evolution", { command: text ? "train" : "replay", objective, confirmed: true, ...(text ? { text } : {}) });
  byId("evolution-start").reset(); status(`Improvement queued on Studio · ${result.runId}`);
  await listEvolution();
}));

submit("learn", () => operation(async () => {
  const file = byId("learn-file").files[0];
  if (!file || !window.confirm("Send this file to the selected brain’s Learn workflow on Studio?")) return;
  status("Studio is processing the file…");
  const receipt = await (await call(brainPath() + "/experience", { method: "POST", file })).json();
  const warnings = (receipt.results ?? []).flatMap(row => row.warnings ?? []);
  byId("learn").reset();
  status(warnings.length ? warnings.join(" ") : "Studio returned the learning receipt.");
}));
submit("import", () => operation(async () => {
  const file = byId("import-file").files[0];
  if (!file || !window.confirm("Import this private brain backup on Studio?")) return;
  await call("/v1/brain-import", { method: "POST", file, confirmation: true });
  byId("import").reset();
  await refresh(); status("Backup imported on Studio.");
}));
click("export", () => operation(async () => {
  const mode = control("backup-mode"), id = control("brains"), generation = revision;
  const includeRawHistory = byId("backup-history").checked;
  const description = { current: "current backup", origin: "original backup", "private-archive": "private archive with Recovery Points" }[mode];
  if (!description || !id) return;
  const name = `omni-${mode}.omni`;
  const supportsStreaming = typeof window.showSaveFilePicker === "function";
  const history = includeRawHistory ? "Includes raw chat history, action arguments and outputs."
    : "Excludes raw chat history, action arguments and outputs, including recovery copies.";
  if (!window.confirm(`Download the selected brain’s ${description}? ${history} The backup keeps learned memory and may contain private data. The original stays unchanged.`)) return;
  const file = supportsStreaming ? await window.showSaveFilePicker({
    suggestedName: name, types: [{ description: "Omni brain backup", accept: { "application/octet-stream": [".omni"] } }]
  }) : undefined;
  const current = () => generation === revision && control("brains") === id;
  if (!current()) return;
  // Older hosts only support full backups. Never retry an opt-out as a full backup.
  const response = await call(brainPath(id) + "/export", { method: "POST",
    json: { mode, confirmed: true, ...(includeRawHistory ? {} : { includeRawHistory }) } });
  if ((response.headers.get("x-omni-include-raw-history") ?? "true") !== String(includeRawHistory)) {
    await response.body?.cancel();
    throw new Error("Studio did not confirm the selected history option. Update Studio and try again.");
  }
  const size = Number(response.headers.get("content-length"));
  if (!Number.isSafeInteger(size) || size < 1 || !response.body || response.headers.get("content-type") !== "application/octet-stream") {
    await response.body?.cancel();
    throw new Error("Studio did not declare a complete backup.");
  }
  if (file) {
    let output;
    let bytes = 0;
    try {
      output = await file.createWritable();
      await response.body.pipeTo(new WritableStream({
        write(chunk) { bytes += chunk.byteLength; if (!current() || bytes > size) throw new Error("Backup changed or the pairing ended."); return output.write(chunk); }
      }));
      if (!current() || bytes !== size) throw new Error("Studio did not send the full backup to the active companion.");
      await output.close();
    } catch (error) {
      await output?.abort().catch(() => undefined);
      await response.body.cancel().catch(() => undefined);
      throw error;
    }
  } else {
    if (size > 64 * 1024 * 1024) {
      await response.body.cancel();
      throw new Error("Use Studio or a browser with streaming Save As for large backups.");
    }
    const blob = await response.blob();
    if (blob.size !== size) throw new Error("Studio did not send the full backup.");
    if (!current()) return;
    const url = URL.createObjectURL(blob), link = document.createElement("a");
    link.href = url; link.download = name;
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  status(file ? "Backup saved." : "Download requested.");
}));
async function listAgentStatus(id = control("brains")) {
  const generation = revision, path = brainPath(id) + "/agents";
  const { schemaVersion, brainId, native, jobs, helpers, canMessage, canReviewMerge, forkReview } = await get(path);
  if (revision !== generation || control("brains") !== id) return;
  if (schemaVersion !== 1 || brainId !== id || !Array.isArray(native) || !Array.isArray(jobs) || !Array.isArray(helpers))
    throw new Error("Studio did not return the selected brain’s agent status.");
  const names = new Map(native.map(fork => [fork.id, fork.name]));
  const selected = control("agent-child");
  byId("agent-child").replaceChildren(new Option("Choose a native fork", ""), ...native.map(fork => new Option(fork.name, fork.id)));
  if (names.has(selected)) byId("agent-child").value = selected;
  byId("agent-message").hidden = !canMessage || !native.length;
  forkReviewID = canMessage === true && typeof forkReview?.id === "string" ? forkReview.id : undefined;
  byId("agent-create").hidden = !forkReviewID;
  byId("agent-note").textContent = !native.length && !helpers.length ? "No saved agents for this brain."
    : !canMessage && native.length ? "Fork tasks are disabled for this brain on Studio." : "";
  byId("agent-forks").replaceChildren(...native.map(fork => {
    const pending = jobs.some(job => job.childId === fork.id && job.kind === "merge" &&
      ["queued", "previewing", "applying", "interrupted"].includes(job.state));
    return actionRow(`${fork.name} · ${fork.state}`, `Review merge for ${fork.name}`, canReviewMerge === true && !pending
      ? () => reviewNativeMerge(id, generation, fork.id) : undefined);
  }));
  const stop = (command, field, rowID, label) => async () => {
    if (generation !== revision || control("brains") !== id || !window.confirm(`Stop ${label} on Studio?`)) return;
    const reply = await post(path, { command, [field]: rowID, confirmed: true });
    const row = command === "stop-helper" ? reply.helper : reply.job;
    if (generation !== revision || control("brains") !== id) return;
    if (reply.schemaVersion !== 1 || reply.brainId !== id || row?.id !== rowID ||
        (command === "stop-native-message" && row.kind !== "message") ||
        (command === "stop-native-merge" && row.kind !== "merge"))
      throw new Error("Studio did not confirm the selected agent operation.");
    status(["sending", "previewing"].includes(row.state) ? "Stop requested. Refresh for the final job status." : `Studio reported: ${row.state}.`);
    await listAgentStatus(id);
  };
  byId("agent-jobs").replaceChildren(...jobs.map(job => {
    const name = names.get(job.childId) ?? job.childId;
    const merge = job.kind === "merge", description = `${merge ? "Learned-state merge" : "Fork task"} · ${name} · ${job.state} · ${job.id.slice(0, 8)}`;
    const action = merge ? "Stop merge" : "Stop task";
    return actionRow(description, action, job.canStop === true
      ? stop(merge ? "stop-native-merge" : "stop-native-message", "jobId", job.id, `${merge ? "merge from" : "task on"} “${name}”`) : undefined);
  }));
  byId("agent-helpers").replaceChildren(...helpers.map(helper => {
    const name = `${helper.channel === "reviewer" ? "Reviewer" : "Assistant"} helper ${helper.id.replace(/^external-/, "").slice(0, 8)}`;
    return actionRow(`${name} · ${helper.state}`, "Stop helper", helper.canStop === true
      ? stop("stop-helper", "helperId", helper.id, name) : undefined);
  }));
}
async function reviewNativeMerge(id, generation, childId) {
  const current = () => generation === revision && control("brains") === id;
  if (!current()) return;
  const path = brainPath(id) + "/agents";
  status("Preparing the exact learned-state merge review on Studio…");
  const reply = await post(path, { command: "review-native-merge", confirmed: true, childId });
  if (!current()) return;
  const review = reply.review;
  if (reply.schemaVersion !== 1 || reply.brainId !== id || review?.parentId !== id || review?.childId !== childId ||
      typeof review.id !== "string" || review.sourceRetained !== true || review.weightsAveraged !== false)
    throw new Error("Studio did not return an exact review for this fork.");
  if (review.canApply !== true) {
    status(review.conflicts > 0 ? "Studio found merge conflicts. Review them on Studio; no merge was queued."
      : "Studio found no transferable learned state. No merge was queued.");
    return;
  }
  const scope = typeof review.learnedMiniRoles === "number" ? `${review.learnedMiniRoles} learned Mini roles.`
    : `${review.newConcepts} concepts, ${review.newIdeas} ideas, ${review.newSynapses} synapses, ${review.newEvidence} evidence records, ${review.newFiles} files and ${review.retainedContextAdded} retained context tokens.`;
  if (!window.confirm(`Merge learned state from “${review.sourceName}” into “${review.targetName}” on Studio?\n\n${scope}\nThe fork is kept. Weights are not averaged. Once applying starts, Stop is unavailable.`)) {
    status("Reviewed merge not queued."); return;
  }
  const accepted = await post(path, { command: "confirm-native-merge", confirmed: true, childId, reviewId: review.id });
  if (!current()) return;
  if (accepted.schemaVersion !== 1 || accepted.brainId !== id || accepted.job?.kind !== "merge" || accepted.job?.childId !== childId)
    throw new Error("Studio did not acknowledge this exact merge request. Refresh before making another.");
  status(`Merge: ${accepted.job.state} on Studio.`);
  await listAgentStatus(id);
}
click("agent-refresh", () => operation(listAgentStatus));
submit("agent-create", () => operation(async () => {
  const id = control("brains"), generation = revision, name = control("agent-fork-name").trim(), reviewId = forkReviewID;
  if (!reviewId || !name || name.length > 120) throw new Error("Refresh agent status and enter a fork name of up to 120 characters.");
  const parent = byId("brains").selectedOptions[0]?.textContent;
  if (!window.confirm(`Create the saved fork “${name}” from “${parent}” on Studio? It will not load or start a task.`)) return;
  forkReviewID = undefined;
  byId("agent-create").hidden = true;
  status("Saving the native fork on Studio…");
  const reply = await post(brainPath(id) + "/agents", { command: "create-native-fork", confirmed: true, reviewId, name });
  if (generation !== revision || control("brains") !== id) return;
  if (reply.schemaVersion !== 1 || reply.brainId !== id || reply.fork?.parentId !== id || reply.fork?.name !== name ||
      typeof reply.fork?.id !== "string" || reply.fork.id === id)
    throw new Error("Studio did not confirm the selected saved fork. Refresh agent status before making another.");
  byId("agent-create").reset();
  status(`Saved “${name}” on Studio without loading it.`);
  try { await listAgentStatus(id); }
  catch { if (generation === revision && control("brains") === id) status(`Saved “${name}” on Studio. Refresh agent status to see it.`); }
}));
submit("agent-message", () => operation(async () => {
  const id = control("brains"), generation = revision, childId = control("agent-child"), text = control("agent-text").trim();
  if (!childId || !text || text.includes("\0") || new TextEncoder().encode(text).byteLength > 4096)
    throw new Error("Enter nonempty task instructions of up to 4096 UTF-8 bytes.");
  const target = byId("agent-child").selectedOptions[0]?.textContent;
  if (!window.confirm(`Queue a task on “${target}” on Studio? This can load and run the fork when resources are ready. It will not merge learned state.\n\n${text}`)) return;
  if (agentDraftRequest?.childId !== childId || agentDraftRequest.text !== text)
    agentDraftRequest = { childId, text, requestId: crypto.randomUUID() };
  const reply = await post(brainPath(id) + "/agents", { command: "message-native", confirmed: true, ...agentDraftRequest });
  if (generation !== revision || control("brains") !== id) return;
  if (reply.schemaVersion !== 1 || reply.brainId !== id || reply.job?.childId !== childId || reply.job?.kind !== "message")
    throw new Error("Studio did not confirm the selected native fork.");
  agentDraftRequest = undefined;
  byId("agent-text").value = "";
  status(`Fork task: ${reply.job.state} on Studio.`);
  await listAgentStatus(id);
}));

function renderBuildSelections() {
  byId("build-selections").replaceChildren(...buildSelections.map(file => actionRow(file.name, "Remove", async () => {
    await call("/v1/build-material/" + encodeURIComponent(file.id), { method: "DELETE" });
    buildSelections = buildSelections.filter(row => row.id !== file.id);
    renderBuildSelections();
  })));
}
click("review-build-files", () => operation(async () => {
  const generation = revision, result = await get("/v1/build-material");
  if (generation !== revision) return;
  buildSelections = result.selections ?? []; renderBuildSelections();
}));
submit("stage-build", () => operation(async () => {
  const generation = revision;
  for (const file of byId("build-files").files) {
    if (generation !== revision) return;
    const { selection } = await (await call("/v1/build-material", { method: "POST", file })).json();
    if (generation !== revision) return;
    if (!selection || typeof selection.id !== "string" || selection.bytes !== file.size)
      throw new Error("Studio did not confirm the exact Build file.");
    buildSelections.push(selection); renderBuildSelections();
  }
  byId("stage-build").reset();
  status("Initial learning files staged on Studio.");
}));
submit("build", () => operation(async () => {
  const name = control("build-name").trim(), architecture = control("architecture");
  if (!name || !window.confirm(`Build “${name}” on Studio?`)) return;
  const body = { name, architecture, personalized: byId("personalized").checked, confirmed: true };
  if (architecture === "mini") body.miniBpw = control("mini-bpw");
  if (buildSelections.length) body.selectionIds = buildSelections.map(file => file.id);
  status("Studio is building the brain…");
  const result = await post("/v1/build", body);
  buildSelections = []; renderBuildSelections();
  byId("build").reset(); byId("bpw-field").hidden = true;
  await refresh(); status(`${result.name} is ready on Studio.`);
}));
submit("merge", () => operation(async () => {
  const name = control("merge-name").trim(), parentIds = [...byId("parents").selectedOptions].map(row => row.value);
  if (parentIds.length < 2) throw new Error("Choose at least two compatible parents.");
  if (!name || !window.confirm(`Merge ${parentIds.length} parents on Studio? Originals are kept.`)) return;
  status("Studio is merging the selected brains…");
  const result = await post("/v1/merge", { name, parentIds, confirmed: true });
  await refresh();
  status(result.error || (result.state === "complete" ? "Merged brain is ready on Studio." : `Merge ${result.state}. See the saved operation on Studio.`));
}));
async function listMerges() {
  const generation = revision, { operations } = await get("/v1/merge-operations");
  if (generation !== revision) return;
  byId("merge-operations").replaceChildren(...(operations ?? []).map(entry => {
    const row = document.createElement("li"), label = document.createElement("span");
    label.textContent = `${entry.name} · ${entry.state}`;
    row.append(label);
    const commands = entry.state === "paused" ? ["resume", "cancel"]
      : ["complete", "failed", "cancelled"].includes(entry.state) ? [] : ["pause", "cancel"];
    for (const command of commands) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = ({ resume: "Resume", pause: "Pause", cancel: "Stop" })[command];
      button.onclick = () => { void operation(async () => {
        if (generation !== revision || !window.confirm(`${button.textContent} this exact saved merge on Studio?`)) return;
        await post("/v1/merge-operations/" + encodeURIComponent(entry.operationId), { command, confirmed: true });
        await listMerges(); status("Studio confirmed the merge operation.");
      }); };
      row.append(button);
    }
    return row;
  }));
}
click("review-merge-operations", () => operation(listMerges));
const accessControls = createCompanionAccess({ get, post, context: () => token && control("brains") ? { brainId: control("brains"), revision } : undefined,
  operation, status });
const liveInput = createLiveCompanion({ call, selectedBrain: () => control("brains"),
  launchAllowed: () => !!token && !working && !turn && !capture && !voice.isActive(), changed: updateControls });
const gallery = createCompanionGallery({ call, selectedBrain: () => control("brains"), available: () => !!token && !!control("brains") });
const voice = createCompanionVoice({
  context: () => token && control("brains") ? { brainId: control("brains"), revision } : undefined,
  canStart: () => !!token && !!control("brains") && !working && !turn && !warmingSteer && !capture && !liveInput.isActive() && !queue.length,
  canSubmit: () => !!token && !working && !turn && !warmingSteer && !queue.length,
  send: (id, input) => {
    const turnId = crypto.randomUUID();
    return stream(brainPath(id) + "/chat", { turnId, input }, id, turnId, undefined, undefined, true);
  },
  interrupt: async id => {
    const own = turn;
    if (!own?.spoken || own.brainId !== id || own.ended || own.stopOrPauseRequested) return false;
    own.stopOrPauseRequested = true;
    try {
      const response = await call(brainPath(id) + `/chat/${encodeURIComponent(own.id)}/cancel`, { method: "POST" });
      return (await response.json()).cancelled > 0;
    } finally { if (turn === own) updateSteering(); }
  },
  checkPairing: async signal => { if ((await (await call("/v1/session", { signal })).json()).schemaVersion !== 1) throw new Error("Invalid pairing acknowledgement."); },
  changed: updateControls
});
updateControls();
