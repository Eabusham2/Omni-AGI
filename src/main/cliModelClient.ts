import { spawn as nodeSpawn, type ChildProcessWithoutNullStreams, type SpawnOptionsWithoutStdio } from "node:child_process";
import { lstat, mkdir, open, readFile } from "node:fs/promises";
import { isAbsolute, join, resolve } from "node:path";
import { userInfo } from "node:os";
import type { Readable } from "node:stream";
import {
  isCliModelProvider, type CliModelProvider, type CliModelAuthStatus, type CliModelClientRequest,
  type CliModelClientResult, type CliModelDeltaHandler, type CliModelLoginRequest,
  type CliModelLoginProgressHandler
} from "../shared/cliModels";
import { OPENCODE_TEXT_AGENT, openCodeAuthMetadata, openCodeTextOnlyConfig, openCodeManagedConfigPaths, requireOpenCodeNoManagedConfig,
  requireOpenCodeConfigProof, requireOpenCodeVersion } from "./opencodeCliProtocol";
import { TransportLineBuffer } from "./transportLineBuffer";

export type CliModelPurpose = "status" | "login" | "generation";
export interface CliModelProcessAdmission {
  provider: CliModelProvider; purpose: CliModelPurpose; executable: string; estimatedRamBytes: number;
}
type CliSpawn = (executable: string, args: readonly string[], options: SpawnOptionsWithoutStdio & {
  stdio: ["pipe", "pipe", "pipe"];
}) => ChildProcessWithoutNullStreams;
export interface CliModelClientOptions {
  workingDirectory: string;
  executables?: Partial<Record<CliModelProvider, string>>;
  /** Production must admit the helper before it can be spawned. */
  admit?(input: CliModelProcessAdmission, signal: AbortSignal): Promise<void>;
  onProcess?(pid: number, provider: CliModelProvider, purpose: CliModelPurpose): (() => void) | void;
  timeoutMs?: number;
  loginTimeoutMs?: number;
  readAccelerationEnabled?(): Promise<boolean>;
  spawn?: CliSpawn;
  environment?: NodeJS.ProcessEnv;
}
interface ProcessExit { code: number | null; error?: Error }
interface OwnedProcess {
  child: ChildProcessWithoutNullStreams;
  closed: Promise<ProcessExit>;
  cancel(reason?: Error): void;
  beforeCancel?: () => void;
}
const ownedPids = new Set<number>();
export function cliModelChildPids(): number[] { return [...ownedPids]; }
const MAX_INPUT = 4 * 1024 * 1024, MAX_STREAM = 16 * 1024 * 1024, MAX_LINE = 1024 * 1024, MAX_OUTPUT = 4 * 1024 * 1024;
const DEFAULT_RESIDENT = 512 * 1024 * 1024;
const MODEL = /^[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}$/;
const LABEL: Record<CliModelProvider, string> = { "claude-cli": "Claude Code", "codex-cli": "Codex", "opencode-cli": "OpenCode" };

function selectedProvider(value: unknown): CliModelProvider {
  if (!isCliModelProvider(value)) throw new Error("Choose an installed Claude Code, Codex or OpenCode CLI connection.");
  return value;
}
function record(value: unknown, label: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`Invalid ${label}.`);
  return value as Record<string, unknown>;
}
function safeText(value: unknown, maximum = 256): string | undefined {
  if (typeof value !== "string") return;
  return value.replace(/[\r\n\0\x1b]+/g, " ").slice(0, maximum);
}
function executable(provider: CliModelProvider, selected?: string): string {
  const fallback = provider === "claude-cli" ? "claude" : provider === "codex-cli" ? "codex" : "opencode";
  if (selected === undefined) return process.platform === "win32" ? `${fallback}.exe` : fallback;
  if (typeof selected !== "string" || !selected || selected.length > 4096 || /[\r\n\0]/.test(selected) ||
      !isAbsolute(selected) && ![fallback, `${fallback}.exe`].includes(selected) || /\.(cmd|bat)$/i.test(selected))
    throw new Error("Use the official CLI's absolute executable path or its PATH name, without shell arguments.");
  return selected;
}
/** No copied API/OAuth credentials or child-runtime injection. HOME and CLI
 * credential/data locations stay owned by the CLI. OpenCode separately uses an
 * isolated configuration directory without copying credentials into it. */
function childEnvironment(source: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const environment = { ...source };
  for (const key of Object.keys(environment)) {
    if (/^(?:OPENAI_API_KEY|CODEX_API_KEY|CODEX_ACCESS_TOKEN|ANTHROPIC_API_KEY|ANTHROPIC_AUTH_TOKEN|CLAUDE_CODE_OAUTH_TOKEN|OPENAI_BASE_URL|ANTHROPIC_BASE_URL|NODE_OPTIONS|NODE_PATH|BASH_ENV|ENV|ELECTRON_RUN_AS_NODE)$/i.test(key)) delete environment[key];
  }
  return environment;
}
async function* acceleratedLines(stream: Readable, signal: AbortSignal): AsyncGenerator<string> {
  const decoder = new TextDecoder(), framing = new TransportLineBuffer();
  let bytes = 0;
  for await (const chunk of stream) {
    signal.throwIfAborted();
    const data = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk as Uint8Array);
    bytes += data.byteLength;
    if (bytes > MAX_STREAM) throw new Error("The CLI response exceeded its admitted stream envelope.");
    for (const record of framing.push(decoder.decode(data, { stream: true }))) {
      const cr = record.text.endsWith("\r");
      if (record.bytes - Number(cr) > MAX_LINE) throw new Error("The CLI returned an oversized protocol event.");
      const line = cr ? record.text.slice(0, -1) : record.text;
      if (line.trim()) yield line;
    }
    if (framing.pendingBytes > MAX_LINE) throw new Error("The CLI returned an oversized protocol event.");
  }
  const pending = framing.take(decoder.decode());
  if (pending.trim()) yield pending;
  signal.throwIfAborted();
}
async function* lines(stream: Readable, signal: AbortSignal, accelerated = false): AsyncGenerator<string> {
  if (accelerated) { yield* acceleratedLines(stream, signal); return; }
  const decoder = new TextDecoder(); let pending = "", bytes = 0;
  for await (const chunk of stream) {
    signal.throwIfAborted(); const data = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk as Uint8Array);
    bytes += data.byteLength;
    if (bytes > MAX_STREAM) throw new Error("The CLI response exceeded its admitted stream envelope.");
    pending += decoder.decode(data, { stream: true });
    for (;;) {
      const newline = pending.indexOf("\n"); if (newline < 0) break;
      const line = pending.slice(0, newline).replace(/\r$/, ""); pending = pending.slice(newline + 1);
      if (Buffer.byteLength(line) > MAX_LINE) throw new Error("The CLI returned an oversized protocol event.");
      if (line.trim()) yield line;
    }
    if (Buffer.byteLength(pending) > MAX_LINE) throw new Error("The CLI returned an oversized protocol event.");
  }
  pending += decoder.decode(); if (pending.trim()) yield pending;
  signal.throwIfAborted();
}
async function write(child: ChildProcessWithoutNullStreams, value: string): Promise<void> {
  await new Promise<void>((yes, no) => { child.stdin.write(value, error => error ? no(error) : yes()); });
}
function waitFor<T>(value: T | PromiseLike<T>, signal: AbortSignal): Promise<T> {
  return new Promise<T>((yes, no) => {
    const abort = () => no(signal.reason instanceof Error ? signal.reason : new Error("CLI request was cancelled."));
    signal.addEventListener("abort", abort, { once: true });
    Promise.resolve(value).then(result => { signal.removeEventListener("abort", abort); yes(result); }, error => { signal.removeEventListener("abort", abort); no(error); });
    if (signal.aborted) abort();
  });
}
class CliLaunchError extends Error { constructor(readonly missing: boolean, provider: CliModelProvider) {
  super(missing ? `${LABEL[provider]} CLI is not installed or is not on PATH. Choose its executable in connection settings.`
    : `${LABEL[provider]} CLI could not be started. Check its executable and permissions.`);
} }

/** Official app-server transport. Server requests never grant native tools. */
class CodexPeer {
  private next = 0;
  private readonly pending = new Map<number, { resolve(value: Record<string, unknown>): void; reject(error: unknown): void }>();
  private failure?: Error;
  private listener?: (method: string, params: Record<string, unknown>) => void | Promise<void>;
  readonly reading: Promise<void>;
  constructor(readonly process: OwnedProcess, private readonly signal: AbortSignal, private readonly accelerated = false) {
    this.reading = this.read(); this.reading.catch(() => undefined);
  }
  onNotification(listener: (method: string, params: Record<string, unknown>) => void | Promise<void>): void { this.listener = listener; }
  private fail(error: unknown): void {
    this.failure ??= error instanceof Error ? error : new Error("Codex protocol failed.");
    for (const request of this.pending.values()) request.reject(this.failure);
    this.pending.clear(); this.process.cancel(this.failure);
  }
  private async read(): Promise<void> {
    try {
      for await (const line of lines(this.process.child.stdout, this.signal, this.accelerated)) {
        let message: Record<string, unknown>;
        try { message = record(JSON.parse(line), "Codex protocol event"); }
        catch { throw new Error("Codex returned invalid protocol JSON. Update the installed official CLI."); }
        if (typeof message.method === "string") {
          if (message.id !== undefined) {
            const method = message.method;
            const result = /(?:commandExecution|fileChange)\/requestApproval$/.test(method) ? { decision: "decline" }
              : method === "item/permissions/requestApproval" ? { permissions: {}, scope: "turn" }
              : method === "tool/requestUserInput" ? { answers: {} } : undefined;
            await write(this.process.child, JSON.stringify({ id: message.id, ...(result ? { result } : {
              error: { code: -32601, message: "Native CLI tools are disabled; use Omni's permissioned tool gateway." }
            }) }) + "\n");
            if (method !== "account/chatgptAuthTokens/refresh")
              throw new Error("The CLI requested a native action. Omni tool actions must use the host gateway.");
          } else await waitFor(this.listener?.(message.method, record(message.params ?? {}, "Codex notification")), this.signal);
          continue;
        }
        if (typeof message.id !== "number") throw new Error("Codex returned an invalid response identity.");
        const request = this.pending.get(message.id); if (!request) continue;
        this.pending.delete(message.id);
        if (message.error !== undefined) request.reject(new Error("Codex rejected the request. Update its CLI, check sign-in and the selected model."));
        else request.resolve(record(message.result ?? {}, "Codex result"));
      }
      const exit = await this.process.closed;
      if (exit.error) throw exit.error;
      if (this.pending.size) throw new Error("Codex closed before completing the request.");
    } catch (error) { this.fail(error); throw error; }
  }
  async request(method: string, params: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    this.signal.throwIfAborted(); if (this.failure) throw this.failure;
    const id = ++this.next;
    const response = new Promise<Record<string, unknown>>((resolve, reject) => { this.pending.set(id, { resolve, reject }); });
    response.catch(() => undefined);
    try { await write(this.process.child, JSON.stringify({ id, method, params }) + "\n"); }
    catch (error) { this.fail(error); }
    return response;
  }
  notify(method: string, params: Record<string, unknown> = {}): Promise<void> {
    return write(this.process.child, JSON.stringify({ method, params }) + "\n");
  }
  cancelLogin(loginId: string): void {
    try { this.process.child.stdin.write(JSON.stringify({ id: ++this.next, method: "account/login/cancel", params: { loginId } }) + "\n"); } catch { /* Process termination also closes its callback listener. */ }
  }
  async initialize(): Promise<void> {
    await this.request("initialize", { clientInfo: { name: "omni_agi_studio", title: "Omni AGI Studio", version: "3.0.10" }, capabilities: { experimentalApi: true } });
    await this.notify("initialized");
  }
}

const CODEX_OVERRIDES = [
  'model_provider="openai"', 'mcp_servers={}', 'apps={_default={enabled=false}}', 'plugins={_default={enabled=false}}',
  'web_search="disabled"', 'project_doc_max_bytes=0', 'features.shell_tool=false', 'features.unified_exec=false',
  'features.shell_snapshot=false', 'features.view_image=false', 'features.multi_agent=false', 'features.apps=false',
  'features.hooks=false', 'features.memories=false', 'features.remote_plugin=false', 'features.plugins=false',
  'features.code_mode=false', 'features.code_mode_host=false', 'features.browser_use=false', 'features.computer_use=false',
  'features.browser_use_external=false', 'features.browser_use_full_cdp_access=false', 'features.image_generation=false',
  'features.workspace_dependencies=false', 'features.skill_mcp_dependency_install=false', 'features.skill_search=false',
  'features.skip_host_skill_discovery=true', 'features.in_app_browser=false', 'features.in_app_local_automation=false',
  'features.in_app_chat=false', 'features.in_app_dictation=false', 'features.in_app_voice=false', 'features.realtime_conversation=false',
  'features.multi_agent_v2=false', 'features.goals=false', 'features.sleep_tool=false', 'features.tool_suggest=false'
];
function codexArguments(): string[] { return [...CODEX_OVERRIDES.flatMap(value => ["--config", value]), "app-server", "--listen", "stdio://"]; }
function authStatus(provider: CliModelProvider, value: Record<string, unknown>): CliModelAuthStatus {
  if (provider === "codex-cli") {
    const account = value.account == null ? undefined : record(value.account, "Codex account");
    return { provider, installed: true, authenticated: Boolean(account), authMethod: !account ? "none"
      : account.type === "chatgpt" ? "chatgpt" : account.type === "apiKey" ? "api_key" : "other",
      ...(safeText(account?.email) ? { accountLabel: safeText(account?.email) } : {}),
      detail: account ? "Authenticated by the installed Codex CLI." : "Sign in using the installed Codex CLI.", credentialsOwnedByCli: true };
  }
  const method = value.authMethod, loggedIn = value.loggedIn === true || value.authenticated === true;
  return { provider, installed: true, authenticated: loggedIn, authMethod: !loggedIn ? "none"
    : method === "claude.ai" || method === "oauth_token" ? "claude.ai" : method === "api_key" || method === "api_key_helper" ? "api_key" : "other",
    ...(safeText(value.email) ? { accountLabel: safeText(value.email) } : {}),
    detail: loggedIn ? "Authenticated by the installed Claude Code CLI." : "Sign in using the installed Claude Code CLI.", credentialsOwnedByCli: true };
}

/** No auth-file reading, token replay, automatic installation or model fallback.
 * See shared/cliModels.ts documentation links. CLI tools are unavailable here;
 * structured output is only a proposal for Omni's separate permissioned host.
 */
export class CliModelClient {
  private readonly active = new Set<OwnedProcess>();
  private readonly shutdown = new AbortController();
  private openCodeProfile?: Promise<{ directory: string; config: Record<string, unknown>; environment: NodeJS.ProcessEnv }>;
  constructor(private readonly options: CliModelClientOptions) {
    if (!isAbsolute(options.workingDirectory)) throw new Error("CLI model connections require an installation-owned absolute working directory.");
  }
  private async deadline<T>(signal: AbortSignal, login: boolean, operation: (signal: AbortSignal) => Promise<T>): Promise<T> {
    const milliseconds = (login ? this.options.loginTimeoutMs : this.options.timeoutMs) ?? (login ? 300_000 : 120_000);
    if (!Number.isSafeInteger(milliseconds) || milliseconds < 1 || milliseconds > 3_600_000) throw new Error("Invalid CLI connection timeout.");
    const controller = new AbortController(), timer = setTimeout(() => controller.abort(new Error("CLI connection timed out.")), milliseconds); timer.unref?.();
    try { return await operation(AbortSignal.any([signal, controller.signal, this.shutdown.signal])); }
    finally { clearTimeout(timer); }
  }
  private async start(provider: CliModelProvider, purpose: CliModelPurpose, args: string[], signal: AbortSignal,
    selected?: string, resident = DEFAULT_RESIDENT, environment: NodeJS.ProcessEnv = {}): Promise<OwnedProcess> {
    signal.throwIfAborted();
    if (!Number.isSafeInteger(resident) || resident < 0) throw new Error("Choose an explicit nonnegative CLI resident-memory declaration.");
    const effectiveResident = Math.max(resident, DEFAULT_RESIDENT);
    const command = executable(provider, selected ?? this.options.executables?.[provider]);
    if (!this.options.admit) throw new Error("CLI process resource admission is not configured.");
    await waitFor(this.options.admit({ provider, purpose, executable: command, estimatedRamBytes: effectiveResident }, signal), signal); signal.throwIfAborted();
    await mkdir(this.options.workingDirectory, { recursive: true, mode: 0o700 });
    const info = await lstat(this.options.workingDirectory);
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("CLI context requires an owned directory, not a symbolic link.");
    signal.throwIfAborted();
    let child: ChildProcessWithoutNullStreams;
    const inheritedEnvironment = childEnvironment(this.options.environment ?? process.env);
    if (provider === "opencode-cli") for (const key of ["OPENCODE_CONFIG", "OPENCODE_CONFIG_CONTENT", "OPENCODE_PTY_HANDOFF", "OPENCODE_MODELS_URL", "OPENCODE_MODELS_PATH"])
      delete inheritedEnvironment[key];
    try { child = (this.options.spawn ?? nodeSpawn)(command, args, { cwd: resolve(this.options.workingDirectory),
      env: { ...inheritedEnvironment, ...environment }, shell: false, windowsHide: true,
      detached: process.platform !== "win32", stdio: ["pipe", "pipe", "pipe"] }); }
    catch (error) { throw new CliLaunchError((error as NodeJS.ErrnoException).code === "ENOENT", provider); }
    let resolveClosed!: (exit: ProcessExit) => void, closed = false, failure: Error | undefined, release: (() => void) | undefined, force: NodeJS.Timeout | undefined;
    const result: OwnedProcess = { child, closed: new Promise(yes => { resolveClosed = yes; }), cancel: reason => {
      failure ??= reason; if (closed) return; result.beforeCancel?.();
      const kill = (signal: NodeJS.Signals): void => { try {
        if (child.pid && process.platform !== "win32") process.kill(-child.pid, signal); else child.kill(signal);
      } catch { try { child.kill(signal); } catch { /* Exact child may already be gone. */ } } };
      kill("SIGTERM"); force ??= setTimeout(() => { if (!closed) kill("SIGKILL"); }, 500); force.unref?.();
    } };
    const abort = () => result.cancel(signal.reason instanceof Error ? signal.reason : new Error("CLI request was cancelled."));
    signal.addEventListener("abort", abort, { once: true }); this.active.add(result);
    child.on("error", error => { failure ??= new CliLaunchError((error as NodeJS.ErrnoException).code === "ENOENT", provider); });
    child.once("close", code => {
      closed = true; if (force) clearTimeout(force); signal.removeEventListener("abort", abort);
      this.active.delete(result); if (child.pid) ownedPids.delete(child.pid);
      try { release?.(); } catch { /* Accounting cleanup cannot disclose CLI output. */ }
      resolveClosed({ code, ...(failure ? { error: failure } : {}) });
    });
    // Always drain stderr, but never expose raw logs, auth material or paths.
    let errorBytes = 0; child.stderr.on("data", data => { errorBytes += Buffer.byteLength(data); if (errorBytes > 64 * 1024) result.cancel(new Error("CLI error output exceeded its envelope.")); });
    if (child.pid) {
      ownedPids.add(child.pid);
      try { release = this.options.onProcess?.(child.pid, provider, purpose) || undefined; }
      catch {
        const error = new Error("CLI process accounting could not be established."); result.cancel(error); await result.closed; throw error;
      }
    }
    if (signal.aborted) abort(); return result;
  }
  private async finish(process: OwnedProcess): Promise<void> {
    process.cancel(); await process.closed;
  }
  private openCodeEnvironment(): Promise<{ directory: string; config: Record<string, unknown>; environment: NodeJS.ProcessEnv }> {
    if (this.openCodeProfile) return this.openCodeProfile;
    const operation = this.prepareOpenCodeEnvironment(); this.openCodeProfile = operation;
    void operation.catch(() => { if (this.openCodeProfile === operation) this.openCodeProfile = undefined; });
    return operation;
  }
  private async prepareOpenCodeEnvironment(): Promise<{ directory: string; config: Record<string, unknown>; environment: NodeJS.ProcessEnv }> {
    await mkdir(this.options.workingDirectory, { recursive: true, mode: 0o700 });
    const owner = await lstat(this.options.workingDirectory);
    if (!owner.isDirectory() || owner.isSymbolicLink()) throw new Error("OpenCode requires an owned context directory.");
    const directory = join(this.options.workingDirectory, "opencode-isolated"), config = openCodeTextOnlyConfig(), contents = JSON.stringify(config);
    await mkdir(directory, { recursive: true, mode: 0o700 });
    const info = await lstat(directory); if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("OpenCode needs an installation-owned isolated configuration directory.");
    const path = join(directory, "opencode.json");
    try { const file = await open(path, "wx", 0o600); try { await file.writeFile(contents); await file.sync(); } finally { await file.close(); } }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error; }
    const saved = await lstat(path);
    if (!saved.isFile() || saved.isSymbolicLink() || await readFile(path, "utf8") !== contents) throw new Error("OpenCode's owned no-tools configuration changed; it was not overwritten or run.");
    return { directory, config, environment: {
      OPENCODE_CONFIG_DIR: directory, OPENCODE_CONFIG_CONTENT: contents,
      // Current official server-process.ts forwards these to Config.Options;
      // preflight verifies they worked instead of assuming V1 compatibility.
      OPENCODE_CONFIG_PROJECT_DISABLE: "1", OPENCODE_DISABLE_PROJECT_CONFIG: "1", OPENCODE_DISABLE_CLAUDE_CODE: "1",
      OPENCODE_DISABLE_CLAUDE_CODE_SKILLS: "1", OPENCODE_CLI_CONFIG_CONTENT: '{"plugins":["-*"]}',
      OPENCODE_FLAGS: "", OPENCODE_PRINT_LOGS: "0", OPENCODE_SIMULATE: "0", OPENCODE_FILEWATCHER_DISABLE: "1", OPENCODE_DISABLE_FFF: "1"
    } };
  }
  private async openCodeCommand(args: string[], signal: AbortSignal, executable?: string, resident?: number,
    environment?: NodeJS.ProcessEnv): Promise<string> {
    const child = await this.start("opencode-cli", "status", args, signal, executable, resident, environment);
    try {
      child.child.stdin.end(); let output = "";
      for await (const line of lines(child.child.stdout, signal)) { output += line + "\n"; if (Buffer.byteLength(output) > MAX_LINE) throw new Error("OpenCode status/configuration output exceeded its envelope."); }
      const exit = await child.closed; if (exit.error) throw exit.error;
      if (exit.code !== 0) throw new Error("OpenCode could not confirm its version, isolated configuration or sign-in. Update the official CLI; no model fallback was run.");
      return output;
    } finally { await this.finish(child); }
  }
  private async openCodeProof(signal: AbortSignal, executable?: string, resident?: number) {
    await requireOpenCodeNoManagedConfig(openCodeManagedConfigPaths(process.platform, userInfo().username,
      (this.options.environment ?? process.env).ProgramData), path => lstat(path)); signal.throwIfAborted();
    const profile = await this.openCodeEnvironment(); signal.throwIfAborted();
    requireOpenCodeVersion(await this.openCodeCommand(["--version"], signal, executable, resident, profile.environment));
    let proof: unknown;
    try { proof = JSON.parse(await this.openCodeCommand(["debug", "config", "--standalone"], signal, executable, resident, profile.environment)); }
    catch (error) { if (error instanceof SyntaxError) throw new Error("OpenCode did not return redacted configuration JSON. No model was started."); throw error; }
    requireOpenCodeConfigProof(proof, profile.directory, profile.config); signal.throwIfAborted(); return profile;
  }
  async status(providerValue: CliModelProvider, signal: AbortSignal, selected?: string): Promise<CliModelAuthStatus> {
    const provider = selectedProvider(providerValue);
    return this.deadline(signal, false, async signal => {
      let process: OwnedProcess | undefined;
      try {
        if (provider === "opencode-cli") {
          const profile = await this.openCodeProof(signal, selected);
          const metadata = openCodeAuthMetadata(JSON.parse(await this.openCodeCommand(["auth", "list", "--standalone", "--format", "json"], signal, selected, undefined, profile.environment)));
          return { provider, installed: true, authenticated: metadata.count > 0, authMethod: metadata.count ? "other" : "none",
            ...(metadata.label ? { accountLabel: metadata.label } : {}), credentialsOwnedByCli: true,
            detail: metadata.count ? `${metadata.count} saved OpenCode provider connection(s); credentials remain owned by OpenCode.`
              : "No saved OpenCode provider sign-in. Run 'opencode auth login' in your terminal; some providers need no sign-in." };
        }
        process = await this.start(provider, "status", provider === "codex-cli" ? codexArguments() : ["auth", "status"], signal, selected);
        if (provider === "codex-cli") {
          const peer = new CodexPeer(process, signal); await peer.initialize();
          return authStatus(provider, await peer.request("account/read", { refreshToken: false }));
        }
        process.child.stdin.end(); let output = "";
        for await (const line of lines(process.child.stdout, signal)) output += line;
        const exit = await process.closed; if (exit.error) throw exit.error;
        if (exit.code !== 0 && exit.code !== 1) throw new Error("Claude Code could not report its authentication status.");
        return authStatus(provider, record(JSON.parse(output), "Claude Code authentication status"));
      } catch (error) {
        if (error instanceof CliLaunchError) return { provider, installed: !error.missing, authenticated: false,
          authMethod: "none", detail: error.message, credentialsOwnedByCli: true };
        throw error;
      } finally { if (process) await this.finish(process); }
    });
  }
  async login(request: CliModelLoginRequest, onProgress: CliModelLoginProgressHandler, signal: AbortSignal,
    companionCodeReceiver?: (submit: (code: string) => Promise<void>) => void): Promise<CliModelAuthStatus> {
    const provider = selectedProvider(request.provider);
    if (provider === "opencode-cli") throw new Error("OpenCode provider sign-in is interactive. Run 'opencode auth login' in your terminal, then Check CLI sign-in. Omni never collects OpenCode credentials.");
    if (request.method !== undefined && request.method !== "browser" && request.method !== "device") throw new Error("Choose browser or device-code sign-in.");
    if (provider === "claude-cli" && request.method === "device") throw new Error("Claude Code sign-in uses its own browser flow; device-code login is available for Codex.");
    return this.deadline(signal, true, async signal => {
      await onProgress({ provider, state: "starting", message: `Starting ${LABEL[provider]}'s own sign-in flow.` }); signal.throwIfAborted();
      const process = await this.start(provider, "login", provider === "codex-cli" ? codexArguments() : ["auth", "login"], signal,
        request.executable, request.localResidentBytes);
      try {
        if (provider === "codex-cli") {
          const peer = new CodexPeer(process, signal); await peer.initialize();
          let resolveLogin!: () => void, rejectLogin!: (error: unknown) => void, loginId: string | undefined;
          const completion = new Promise<void>((yes, no) => { resolveLogin = yes; rejectLogin = no; }); completion.catch(() => undefined);
          peer.onNotification((method, value) => {
            if (method !== "account/login/completed" || loginId && value.loginId !== loginId) return;
            if (value.success === true) resolveLogin(); else rejectLogin(new Error("Codex sign-in did not complete."));
          });
          peer.reading.then(() => rejectLogin(new Error("Codex closed before sign-in completed.")), rejectLogin);
          const result = await peer.request("account/login/start", { type: request.method === "device" ? "chatgptDeviceCode" : "chatgpt" });
          if (typeof result.loginId !== "string" || !result.loginId) throw new Error("Codex did not return a sign-in identity.");
          loginId = result.loginId; process.beforeCancel = () => peer.cancelLogin(loginId!);
          const url = result.authUrl ?? result.verificationUrl;
          if (typeof url !== "string" || !this.authUrl(provider, url)) throw new Error("Codex returned an unsupported sign-in address.");
          await onProgress({ provider, state: "waiting", message: "Finish sign-in in your browser.",
            ...(typeof result.authUrl === "string" ? { authUrl: url } : { verificationUrl: url }),
            ...(typeof result.userCode === "string" ? { userCode: safeText(result.userCode, 64) } : {}) });
          await completion; signal.throwIfAborted(); process.beforeCancel = undefined;
          const status = authStatus(provider, await peer.request("account/read", { refreshToken: false }));
          if (!status.authenticated) throw new Error("Codex did not confirm a signed-in account.");
          await onProgress({ provider, state: "complete", message: "Codex sign-in completed." }); return status;
        }
        await onProgress({ provider, state: "waiting", message: "Finish sign-in using Claude Code's official browser flow. Credentials remain in Claude Code." });
        let pendingProgress = Promise.resolve(), receivedCode = false, authState: string | undefined;
        const seen = new Set<string>(); let stderrText = "";
        const publish = (text: string, complete = true) => {
          for (const match of text.matchAll(/https:\/\/[^\s<>"'\x00-\x20\x7f]+/g)) {
            const url = match[0];
            if (!complete && match.index! + url.length === text.length) continue;
            if (!this.authUrl(provider, url) || seen.has(url)) continue;
            seen.add(url); authState = new URL(url).searchParams.get("state") ?? undefined;
            pendingProgress = pendingProgress.then(async () => {
              await onProgress({ provider, state: "waiting", message: "Open Claude's official link, then paste its returned code into this companion.", authUrl: url });
              companionCodeReceiver?.(async code => {
                signal.throwIfAborted();
                if (receivedCode || typeof code !== "string" || !/^[A-Za-z0-9_~.+/=-]{1,8192}(?:#[A-Za-z0-9_-]{1,1024})?$/.test(code) ||
                    code.includes("#") && authState !== undefined && code.split("#")[1] !== authState)
                  throw new Error("Paste the single authorization code from this Claude sign-in.");
                receivedCode = true;
                await write(process.child, code + "\n");
              });
            });
            void pendingProgress.catch(() => process.cancel(new Error("Companion sign-in progress was cancelled.")));
          }
        };
        // Some official CLI versions emit their OSC-8 sign-in hyperlink on stderr.
        // Extract only allowlisted official HTTPS URLs; never return their raw logs.
        const stderr = (chunk: Buffer) => { stderrText += String(chunk); if (stderrText.length <= 64 * 1024) publish(stderrText, false); };
        process.child.stderr.on("data", stderr);
        if (!companionCodeReceiver) process.child.stdin.end();
        try { for await (const line of lines(process.child.stdout, signal)) publish(line); publish(stderrText); await pendingProgress; }
        finally { process.child.stderr.removeListener("data", stderr); }
        const exit = await process.closed; if (exit.error) throw exit.error;
        if (exit.code !== 0) throw new Error("Claude Code sign-in did not complete. You can also run 'claude auth login' yourself.");
      } finally { await this.finish(process); }
      const status = await this.status(provider, signal, request.executable);
      if (!status.authenticated) throw new Error("The CLI did not confirm a signed-in account.");
      await onProgress({ provider, state: "complete", message: `${LABEL[provider]} sign-in completed.` }); return status;
    });
  }
  private authUrl(provider: CliModelProvider, value: string): boolean {
    try { const url = new URL(value); return url.protocol === "https:" && !url.username && !url.password &&
      ![...url.searchParams.keys()].some(key => /^(?:access[_-]?token|refresh[_-]?token|api[_-]?key|password|client[_-]?secret)$/i.test(key)) &&
      (provider === "codex-cli" ? ["chatgpt.com", "auth.openai.com", "auth0.openai.com"].includes(url.hostname)
        : ["claude.ai", "console.anthropic.com", "platform.claude.com", "auth.anthropic.com"].includes(url.hostname)); }
    catch { return false; }
  }
  async stream(request: CliModelClientRequest, onDelta: CliModelDeltaHandler, signal: AbortSignal): Promise<CliModelClientResult> {
    const provider = selectedProvider(request.provider);
    if (typeof request.model !== "string" || !MODEL.test(request.model) || typeof request.text !== "string" || !request.text.trim() || request.text.includes("\0") || Buffer.byteLength(request.text) > MAX_INPUT)
      throw new Error("Choose a model and nonempty CLI input within the request envelope.");
    if (!Number.isSafeInteger(request.maxOutputTokens) || request.maxOutputTokens < 1 || request.maxOutputTokens > 65_536) throw new Error("Invalid CLI output-token preference.");
    if ((request as unknown as Record<string, unknown>).credential !== undefined || (request as unknown as Record<string, unknown>).endpoint !== undefined)
      throw new Error("CLI connections never accept API credentials or endpoint overrides.");
    let schema: Record<string, unknown> | undefined;
    if (request.outputSchema !== undefined) {
      schema = record(request.outputSchema, "CLI response schema");
      if (Buffer.byteLength(JSON.stringify(schema)) > MAX_LINE) throw new Error("CLI response schema exceeds its envelope.");
    }
    return this.deadline(signal, false, async signal => {
      const accelerated = await waitFor(Promise.resolve().then(() => this.options.readAccelerationEnabled?.())
        .then(enabled => enabled === true, () => false), signal);
      if (provider === "opencode-cli") {
        if (!/^[A-Za-z0-9][A-Za-z0-9._-]*\/.+/.test(request.model)) throw new Error("OpenCode models use an explicit provider/model ID.");
        if (request.localResidentBytes === undefined) throw new Error("Set OpenCode's total resident-memory reservation first: include its CLI/private server and any local model. An unknown provider's local weights cannot be assumed to use zero RAM.");
        const profile = await this.openCodeProof(signal, request.executable, request.localResidentBytes);
        const input = schema ? `${request.text}\n\nReturn only one JSON object matching this schema. Do not call native tools.\n${JSON.stringify(schema)}` : request.text;
        if (Buffer.byteLength(input) > MAX_INPUT) throw new Error("The OpenCode prompt and response schema exceed the admitted input envelope.");
        const process = await this.start(provider, "generation", ["run", "--standalone", "--format", "json", "--archived", "--agent", OPENCODE_TEXT_AGENT,
          "--model", request.model], signal, request.executable, request.localResidentBytes, profile.environment);
        try { return await this.openCodeStream(process, request, input, onDelta, signal, accelerated); }
        finally { await this.finish(process); }
      }
      const args = provider === "codex-cli" ? codexArguments() : ["--safe-mode", "--restricted", "--print", "--output-format", "stream-json",
        "--verbose", "--include-partial-messages", "--tools", "", "--disallowedTools", "mcp__*", "--strict-mcp-config",
        "--mcp-config", '{"mcpServers":{}}', "--permission-prompts", "none", "--no-session-persistence", "--no-chrome", "--model", request.model,
        ...(schema ? ["--json-schema", JSON.stringify(schema)] : [])];
      const process = await this.start(provider, "generation", args, signal, request.executable, request.localResidentBytes,
        provider === "claude-cli" ? { CLAUDE_CODE_MAX_OUTPUT_TOKENS: String(request.maxOutputTokens) } : {});
      try { return provider === "codex-cli" ? await this.codexStream(process, request, onDelta, signal, accelerated)
        : await this.claudeStream(process, request, onDelta, signal, accelerated); }
      finally { await this.finish(process); }
    });
  }
  private async openCodeStream(process: OwnedProcess, request: CliModelClientRequest, input: string, onDelta: CliModelDeltaHandler,
    signal: AbortSignal, accelerated: boolean): Promise<CliModelClientResult> {
    await write(process.child, input); process.child.stdin.end();
    let text = "", bytes = 0, session: string | undefined, terminal = false;
    for await (const line of lines(process.child.stdout, signal, accelerated)) {
      let event: Record<string, unknown>;
      try { event = record(JSON.parse(line), "OpenCode event"); } catch { throw new Error("OpenCode returned an unsupported JSON event stream."); }
      if (typeof event.sessionID !== "string" || !event.sessionID || session && session !== event.sessionID) throw new Error("OpenCode stream belongs to another or unknown session.");
      session = event.sessionID;
      if (["tool_use", "background_wait", "permission", "permission.asked"].includes(String(event.type))) throw new Error("OpenCode attempted a native action; use Omni's permissioned tool gateway.");
      if (event.type === "error") throw new Error("OpenCode did not complete the model response. Check its provider sign-in, selected model and usage limits.");
      if (["step_start", "text", "reasoning", "retry"].includes(String(event.type))) terminal = false;
      if (event.type === "text") {
        const part = record(event.part, "OpenCode text part");
        if (typeof part.text !== "string" || part.type !== "text" || part.sessionID !== session) throw new Error("OpenCode returned an invalid text part.");
        bytes += Buffer.byteLength(part.text); if (bytes > MAX_OUTPUT) throw new Error("OpenCode text exceeded its admitted output envelope.");
        text += part.text; if (!request.outputSchema) await waitFor(onDelta(part.text), signal);
      } else if (event.type === "step_finish") {
        const part = record(event.part, "OpenCode completion");
        if (part.type !== "step-finish" || part.sessionID !== session || part.reason !== "stop") throw new Error("OpenCode returned a partial, refused or tool-calling completion; no proposal was accepted.");
        terminal = true;
      } else if (!["step_start", "reasoning", "retry"].includes(String(event.type))) throw new Error("OpenCode returned an unknown event protocol; update the adapter before using this CLI version.");
    }
    const exit = await process.closed; if (exit.error) throw exit.error;
    if (exit.code !== 0 || !terminal) throw new Error("OpenCode ended without an acknowledged successful completion; partial output was not accepted.");
    if (request.outputSchema) {
      let value: unknown; try { value = JSON.parse(text); } catch { throw new Error("OpenCode did not return the required JSON proposal."); }
      const { compileRuntimeActionInput } = await import("./pluginRuntimeValidation");
      if (!compileRuntimeActionInput(request.outputSchema)(value)) throw new Error("OpenCode JSON did not match the requested response schema.");
      await waitFor(onDelta(text), signal);
    }
    return { text, ...(session ? { providerRequestId: session } : {}), finishReason: "complete" };
  }
  private async claudeStream(process: OwnedProcess, request: CliModelClientRequest, onDelta: CliModelDeltaHandler,
    signal: AbortSignal, accelerated: boolean): Promise<CliModelClientResult> {
    await write(process.child, request.text); process.child.stdin.end();
    let text = "", final: Record<string, unknown> | undefined, outputBytes = 0;
    const append = async (delta: string): Promise<void> => {
      outputBytes += Buffer.byteLength(delta);
      if (outputBytes > MAX_OUTPUT) throw new Error("CLI text exceeded its output envelope.");
      text += delta; if (!request.outputSchema) await waitFor(onDelta(delta), signal);
    };
    for await (const line of lines(process.child.stdout, signal, accelerated)) {
      let event: Record<string, unknown>; try { event = record(JSON.parse(line), "Claude Code event"); }
      catch { throw new Error("Claude Code returned invalid stream JSON. Update the installed official CLI."); }
      if (event.type === "stream_event") {
        const inner = record(event.event, "Claude stream event");
        if (inner.type === "content_block_start") {
          const block = record(inner.content_block, "Claude content block");
          // Claude's documented inert schema formatter is not a host action.
          if (block.type === "tool_use" && !(request.outputSchema && block.name === "StructuredOutput"))
            throw new Error("Claude Code attempted a native tool. Omni tools must use the host gateway.");
        }
        if (inner.type === "content_block_delta") {
          const delta = record(inner.delta, "Claude text delta"); if (delta.type === "text_delta" && typeof delta.text === "string") await append(delta.text);
        }
      } else if (event.type === "result") final = event;
      else if (event.type === "assistant") {
        const message = record(event.message, "Claude assistant message");
        if (Array.isArray(message.content) && message.content.some(value => {
          const block = record(value, "Claude content block"); return block.type === "tool_use" && !(request.outputSchema && block.name === "StructuredOutput");
        }))
          throw new Error("Claude Code attempted a native tool. Omni tools must use the host gateway.");
      } else if (event.type === "system" && event.subtype === "init" && Array.isArray(event.tools)) {
        if (event.tools.some(name => !(request.outputSchema && name === "StructuredOutput")))
          throw new Error("The installed Claude Code CLI did not disable its native tools. Update it before connecting.");
      }
    }
    const exit = await process.closed; if (exit.error) throw exit.error;
    if (exit.code !== 0 || !final || final.is_error === true || final.subtype !== "success") throw new Error("Claude Code did not complete the model request. Check CLI sign-in, model access and usage limits.");
    if (request.outputSchema) {
      if (final.structured_output === undefined) throw new Error("Claude Code did not return the required structured response.");
      text = JSON.stringify(final.structured_output); if (Buffer.byteLength(text) > MAX_OUTPUT) throw new Error("CLI structured output exceeded its envelope."); await waitFor(onDelta(text), signal);
    } else if (typeof final.result === "string") {
      if (!text) await append(final.result);
      else if (final.result !== text) {
        if (!final.result.startsWith(text)) throw new Error("Claude Code final text differs from the streamed response.");
        await append(final.result.slice(text.length));
      }
    }
    return { text, ...(safeText(final.session_id) ? { providerRequestId: safeText(final.session_id) } : {}), finishReason: "complete" };
  }
  private async codexStream(process: OwnedProcess, request: CliModelClientRequest, onDelta: CliModelDeltaHandler,
    signal: AbortSignal, accelerated: boolean): Promise<CliModelClientResult> {
    const peer = new CodexPeer(process, signal, accelerated); await peer.initialize();
    const threadResponse = await peer.request("thread/start", { model: request.model, modelProvider: "openai", cwd: resolve(this.options.workingDirectory),
      approvalPolicy: "never", sandbox: "read-only", ephemeral: true, allowProviderModelFallback: false, environments: [], selectedCapabilityRoots: [],
      config: { mcp_servers: {}, apps: { _default: { enabled: false } }, plugins: { _default: { enabled: false } } },
      baseInstructions: "You are a text-only model connection for Omni. Native tools are disabled. Tool-action JSON is a proposal; only Omni's host may execute it." });
    const threadId = record(threadResponse.thread, "Codex thread").id;
    if (typeof threadId !== "string" || !threadId) throw new Error("Codex did not return a thread identity.");
    let text = "", turnId: string | undefined, resolveTurn!: () => void, rejectTurn!: (error: unknown) => void;
    let outputBytes = 0, structuredText: string | undefined;
    const itemTexts = new Map<string, string>();
    const completion = new Promise<void>((yes, no) => { resolveTurn = yes; rejectTurn = no; }); completion.catch(() => undefined);
    const append = async (itemId: string, delta: string): Promise<void> => {
      outputBytes += Buffer.byteLength(delta);
      if (outputBytes > MAX_OUTPUT) throw new Error("CLI text exceeded its output envelope.");
      itemTexts.set(itemId, (itemTexts.get(itemId) ?? "") + delta);
      if (!request.outputSchema) { text += delta; await waitFor(onDelta(delta), signal); }
    };
    peer.onNotification(async (method, value) => {
      if (value.threadId !== threadId || turnId && value.turnId !== undefined && value.turnId !== turnId) return;
      if (method === "item/agentMessage/delta" && typeof value.delta === "string") {
        if (typeof value.itemId !== "string") throw new Error("Codex text delta has no output identity.");
        await append(value.itemId, value.delta);
      }
      else if (method === "item/started" || method === "item/completed") {
        const item = record(value.item, "Codex output item");
        if (!["agentMessage", "reasoning", "userMessage"].includes(String(item.type))) throw new Error("Codex attempted a native tool. Omni tools must use the host gateway.");
        if (method === "item/completed" && item.type === "agentMessage" && typeof item.text === "string") {
          if (typeof item.id !== "string") throw new Error("Codex completed text has no output identity.");
          const prior = itemTexts.get(item.id) ?? "";
          if (!item.text.startsWith(prior)) throw new Error("Codex final text differs from its streamed response.");
          if (item.text !== prior) await append(item.id, item.text.slice(prior.length));
          if (item.phase !== "commentary") structuredText = item.text;
        }
      } else if (method === "turn/completed") {
        const turn = record(value.turn, "Codex completed turn");
        if (turn.status === "completed") resolveTurn(); else rejectTurn(new Error("Codex did not complete the model request. Check sign-in, model access and usage limits."));
      }
    });
    peer.reading.then(() => rejectTurn(new Error("Codex closed before completing the model response.")), rejectTurn);
    const started = await peer.request("turn/start", { threadId, input: [{ type: "text", text: request.text }], model: request.model,
      approvalPolicy: "never", sandboxPolicy: { type: "readOnly", access: { type: "restricted", includePlatformDefaults: false, readableRoots: [resolve(this.options.workingDirectory)] } },
      ...(request.outputSchema ? { outputSchema: request.outputSchema } : {}) });
    turnId = safeText(record(started.turn, "Codex turn").id);
    await completion; signal.throwIfAborted();
    if (request.outputSchema) {
      if (!structuredText) throw new Error("Codex did not return the required structured response.");
      try { JSON.parse(structuredText); } catch { throw new Error("Codex did not return valid structured JSON."); }
      text = structuredText; await waitFor(onDelta(text), signal);
    }
    return { text, ...(turnId ? { providerRequestId: turnId } : {}), finishReason: "complete" };
  }
  async close(): Promise<void> {
    this.shutdown.abort(new Error("CLI model connections are closing."));
    await Promise.allSettled([...this.active].map(process => process.closed));
  }
}
