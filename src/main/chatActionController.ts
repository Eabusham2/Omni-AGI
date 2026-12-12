import { createHash, randomUUID } from "node:crypto";
import { EventEmitter } from "node:events";
import { isDeepStrictEqual } from "node:util";
import { isNativeUnlearningAction, nativeUnlearningStatusLabel, type NativeUnlearningJob } from "../shared/nativeUnlearning";
import { chatOutputCustodyFor } from "./chatOutputCustody";
import { AgentParentOutputPending, isRetiredStoppedAgentAction, registerAgentParentActionContext } from "./agentOutputTransfer";
import type { AgentParentOutputScope } from "./agentOutputTransfer";
import { DesktopChatReplyCopies } from "./chatOutputDesktopSink";
import type { MobileToolReview, MobileToolReviewChoice } from "../shared/mobileToolReview";
import { companionConnectedReadReview } from "./companionConnectedReadReview";
import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";
import { companionOfflinePluginReview } from "./companionOfflinePluginReview";
import type {
  ActionEvent,
  ApprovedChatActionRequest,
  ApprovedChatActionResult,
  ChatCancellationState,
  ChatQueueState,
  ChatScheduledWake,
  ChatResult,
  ChatStreamEvent,
  ChatTurnMetadata,
  EvolutionRun,
  EvolutionSourceEdit,
  EvolutionStartRequest,
  IdleCycleResult,
  ModalityPreview,
  RuntimeJob,
  StructuredAction,
  ToolExecutionResult,
  ToolInvocation,
  ToolRuntimePreferences
} from "../shared/types";
import type {
  ConfirmedToolRouteOutcome,
  NeuralChatStreamEvent,
  StructuredNeuralExperience,
  ToolRouteLearningResult,
  ChatOutputPendingContinuation
} from "./brainService";
import { normalizeCompatibleArchitectureMutation } from "../shared/architectureMutation";
import { nativeCandidateToolRequest } from "../shared/nativeCandidateTool";
import { chatTurnKey } from "../shared/chatTurnKey";
import { cleanGeometryHoldouts } from "./evolutionController";
import { EngineRequestError } from "./engineSupervisor";
import { inheritTemporarySteeringContext, type TemporarySteeringContext } from "./temporarySteeringContext";
import { isSelectedQueuedEvolution, liveNeuralObservationAction, type ChatToolObservationReceipt } from "./chatToolObservation";
import { bestWorkDeferredAgentArguments, isBestWorkDeferredAgent, requireBestWorkDeferredDispatch, requireBestWorkDeferredEffect, type BestWorkDeferredEffect } from "./bestWorkDeferredEffect";
import { actualTerminalToolOutcome, type CompletedActionEvidenceJob } from "./completedActionEvidence";
import { receivedChatInputFromStream } from "./chatInputReceipt";
import type { AdmittedExperienceLearningReceipt } from "./admittedExperienceLearning";
import type { LearningTask } from "../shared/learning";
import type { LearningExecutionContext, ToolExecutionContext } from "./learningExecutionContext";
import type { NativeAppChatInput } from "../shared/chatInputProvenance";
import type { NativeAudioInput } from "../shared/nativeAudioChat";
import { VOICE_TRANSCRIPT_ACTION, VOICE_TRANSCRIPT_TOOL } from "../shared/voiceTranscript";
import { expectedChatInputHash } from "./nativeAudioIdentity";
import type { WarmTaskAttachmentTransfer } from "./taskContinuationScope";
import type { SteerDirectionsService, SteerDirectionTracker } from "./steerDirections";
import { cleanChatInput } from "../shared/chatInput";
import { chatHostSuspensionForDetach, type ChatSuspensionSource } from "./chatSuspension";
import type { ChatHostSuspensionReceipt } from "../shared/chatSuspension";
import { validatePonderSelfReport, type PonderSelfReport, type PonderSelfReportDelta } from "../shared/ponderSelfReport";
import { measuredPonderTrace, type NativePonderEpisodeFrame } from "../shared/ponderEpisode";
import { PublicReplyAnchors } from "./publicReplyAnchors";
import type { IdleSpeechStreamEvent } from "../shared/idleSpeechStream";

export interface ActionChatService {
  adoptAgentParentOutput?(result: ChatResult, scope: AgentParentOutputScope, event: ActionEvent): Promise<void>;
  pendingChatOutputDisposition?(error: unknown, brainId: string, turnId: string): ChatOutputPendingContinuation | undefined;
  holdChatOutputForPresentation?(result: ChatResult, cause: unknown): ChatOutputPendingContinuation;
  chatOutputActionDisposition?(result: ChatResult, action: StructuredAction): Readonly<{ state: "original-live" | "review"; reason?: string }> | undefined;
  prioritizeAdmittedExperience?(brainId: string, turnId: string): Promise<AdmittedExperienceLearningReceipt>;
  onExperienceLearning?(listener: (receipt: AdmittedExperienceLearningReceipt) => void): () => void;
  requireInstanceLoaded?(brainId: string, turnId?: string): void;
  bindTaskAttachments?(brainId: string, turnId: string, attachmentIds: readonly string[]): Promise<unknown>;
  waitUntilInstanceLoaded?(brainId: string, signal?: AbortSignal, turnId?: string): Promise<void>;
  addInstanceSuspendBoundary?(boundary: (brainId: string, report: (waiting: import("../shared/instanceLifecycle").InstanceLifecycleState["waitingFor"]) => void) => Promise<void>): () => void;
  addInstanceDetachBoundary?(boundary: (brainId: string) => Promise<void>): () => void;
  chat(
    brainId: string,
    input: string,
    signal?: AbortSignal,
    onStream?: (event: NeuralChatStreamEvent) => void,
    turnId?: string,
    responseTokenBudget?: number,
    temporarySteeringContext?: TemporarySteeringContext,
    toolObservationWaitMs?: number,
    resume?: import("../shared/instanceLifecycle").InstanceResumeFrontier,
    inheritedExecutionId?: string,
    appInput?: NativeAppChatInput,
    nativeAudioInput?: NativeAudioInput,
    onBestWorkEffect?: (effect: BestWorkDeferredEffect) => Promise<void>
  ): Promise<ChatResult>;
  instanceResumePresentation?(brainId: string): Promise<import("../shared/instanceLifecycleApi").InstanceResumeAttachment | null>;
  instanceInheritedResumePresentation?(brainId: string, executionId: string): Promise<import("../shared/instanceLifecycleApi").InstanceResumeAttachment>;
  resumeInheritedTurn?(brainId: string, executionId: string, signal?: AbortSignal,
    onStream?: (event: NeuralChatStreamEvent) => void, toolObservationWaitMs?: number,
    onBestWorkEffect?: (effect: BestWorkDeferredEffect) => Promise<void>, companionResuspensionSha256?: string): Promise<ChatResult>;
  currentChatAttentionEpoch?(brainId: string): Promise<number>;
  observeChatActionResult?(brainId: string, turnId: string, event: ActionEvent,
    output: unknown): Promise<ChatToolObservationReceipt | undefined>;
  settleChatActionWithoutResult?(brainId: string, turnId: string, actionId: string): Promise<boolean>;
  retainBestWorkDeferredOutcome?(effect: BestWorkDeferredEffect, event: ActionEvent, output: unknown): Promise<void>;
  recoverCompletedNativeEffect?(invocation: ToolInvocation, owner: { turnId: string; neuralActionId: string }): Promise<ToolExecutionResult | undefined>;
  queueCompletedActionEvidence?(brainId: string, event: ActionEvent, output: unknown,
    route?: CompletedActionEvidenceJob["route"], chatTurnId?: string): Promise<CompletedActionEvidenceJob>;
  shouldLearnActionEvidence?(brainId: string, event: ActionEvent, chatTurnId?: string): Promise<boolean>;
  idleCycle?(brainId: string, minimumIdleSeconds?: number, onIdleSpeech?: (event: IdleSpeechStreamEvent) => void): Promise<IdleCycleResult>;
  learnStructuredExperience?(
    brainId: string,
    experience: StructuredNeuralExperience,
    signal?: AbortSignal
  ): Promise<{ brain?: ChatResult["brain"] }>;
  learnToolRouteOutcome?(
    brainId: string,
    outcome: ConfirmedToolRouteOutcome,
    signal?: AbortSignal
  ): Promise<ToolRouteLearningResult>;
  recordConversationActions?(brainId: string, actions: ActionEvent[]): Promise<void>;
  cancelInlineImagination?(brainId: string, turnId: string, actionId: string): Promise<{
    requested: boolean; acknowledged: boolean;
  }>;
  onInlineImaginationCancelled?(listener: (event: {
    brainId: string; turnId: string; actionId: string;
  }) => void): () => void;
  onCodecRuntimeSetup?(listener: (event: { brainId: string; turnId: string; actionId: string; message: string }) => void): () => void;
  steerChat?(brainId: string, turnId: string, successorTurnId: string): Promise<void>;
  steerMobileChat?(brainId: string, turnId: string, successorTurnId: string): Promise<boolean>;
  requestChatSelfWait?(brainId: string, turnId: string, waitId: string): Promise<{ requested: boolean; settling?: true }>;
}

export interface ActionToolExecutor {
  agentParentOutputFor?(result: ToolExecutionResult): AgentParentOutputScope | undefined;
  invalidateApproval?(brainId: string, token: string): boolean;
  preferences?(): ToolRuntimePreferences;
  execute(
    invocation: ToolInvocation,
    onProgress?: (job: RuntimeJob) => void,
    requestId?: string,
    onCompleted?: (result: ToolExecutionResult) => Promise<void>,
    context?: ToolExecutionContext
  ): Promise<ToolExecutionResult>;
  cancel(brainId: string, requestId?: string): number;
  hasPendingOrActive?(brainId: string): boolean;
  waitForSettled?(brainId: string, signal: AbortSignal): Promise<void>;
}

export interface ActionEvolutionController {
  start(request: EvolutionStartRequest): Promise<EvolutionRun>;
}

function canonicalSystemToolId(toolId: string | undefined): string | undefined {
  return toolId === "windows.files"
    ? "system.files"
    : toolId === "windows.powershell"
      ? "system.shell"
      : toolId;
}

function serializableToolExperience(action: StructuredAction, output: unknown): string {
  let serialized: string;
  try {
    serialized =
      JSON.stringify(
      output,
      (key, value) =>
        (key === "dataUrl" || key === "mediaUrl") && typeof value === "string"
          ? `[embedded media omitted; ${value.length} characters]`
          : value,
      2
      ) ?? JSON.stringify({ result: "No serializable output was returned." });
  } catch {
    serialized = JSON.stringify({ error: "Action output was not serializable." });
  }
  return [
    "[Visible structured action result]",
    `kind: ${action.kind}`,
    `tool: ${canonicalSystemToolId(action.toolId) ?? "internal"}`,
    `action: ${action.action ?? action.kind}`,
    `requested-by: ${action.source}`,
    "result:",
    serialized
  ].join("\n");
}

export function confirmedArgumentTrainingFields(
  action: StructuredAction
): Record<string, unknown> {
  // Host-confirmed, actual typed payloads teach the native argument head.
  // Do not erase arbitrary user paths/content/experiences. Only explicit
  // external credential/transport fields and sensitive browser entry steps
  // are excluded from this particular autonomous argument-training channel.
  const transportKeys = new Set([
    "authorization", "proxyauthorization", "cookie", "setcookie", "headers",
    "password", "passwd", "apikey", "accesstoken", "refreshtoken", "bearertoken"
  ]);
  const clean = (value: unknown, depth = 0): unknown => {
    if (depth > 32) throw new Error("Typed host payload nesting exceeds the protocol budget.");
    if (Array.isArray(value)) return value.map((item) => clean(item, depth + 1));
    if (typeof value === "object" && value !== null) {
      const object = value as Record<string, unknown>;
      if (object.sensitive === true) throw new Error("Sensitive host entry is not an autonomous target.");
      return Object.fromEntries(Object.entries(object).flatMap(([key, item]) => {
        const normalized = key.replace(/[-_]/g, "").toLowerCase();
        if (transportKeys.has(normalized)) return [];
        return [[key, clean(item, depth + 1)]];
      }));
    }
    if (typeof value === "number" && !Number.isFinite(value)) throw new Error("Nonfinite host payload.");
    return value;
  };
  try {
    const payload = clean(action.arguments) as Record<string, unknown>;
    if (!action.toolId?.startsWith("mcp.")) {
      for (const key of ["assemblyIds", "conceptIds", "organic", "recursive", "localPackEnabled", "trainedPackAvailable", "neuralRoute", "neuralActionId", "chatTurnId"]) delete payload[key];
    }
    // Keep user-authored ordinary strings untouched; URL authority credentials
    // are transport material, not a parameter-learning target.
    if (typeof payload.url === "string") {
      const parsed = new URL(payload.url);
      if (parsed.username || parsed.password) return {};
    }
    return {
      typedActionArguments: payload,
      ...(action.inputSchema ? { inputSchema: action.inputSchema } : {})
    };
  } catch {
    return {};
  }
}

function actionFingerprint(action: StructuredAction): string {
  // Assembly/concept identifiers are transient neural routing evidence. They
  // can legitimately change after an artifact is fed back into the same turn,
  // but that must not make an otherwise identical action recur forever. Keep
  // explicit human/model intent in the convergence key while ignoring those
  // volatile internal handles for imagination.
  if (action.kind === "imagine" || action.toolId === "modality.imagine") {
    const modality =
      typeof action.arguments.modality === "string"
        ? action.arguments.modality.trim().toLocaleLowerCase()
        : "";
    const prompt =
      typeof action.arguments.prompt === "string"
        ? action.arguments.prompt.replace(/\s+/g, " ").trim()
        : "";
    const inputPath =
      typeof action.arguments.inputPath === "string"
        ? action.arguments.inputPath.trim()
        : "";
    return JSON.stringify([
      action.kind,
      action.toolId,
      action.action,
      modality,
      prompt,
      inputPath,
      action.arguments.settings ?? null
    ]);
  }
  if (action.kind === "ponder") {
    const { ponderSelfReport: _report, ...argumentsWithoutReport } = action.arguments;
    return JSON.stringify([action.kind, action.toolId, action.action, argumentsWithoutReport]);
  }
  return JSON.stringify([
    action.kind,
    canonicalSystemToolId(action.toolId),
    action.action,
    action.arguments
  ]);
}

function neuralActionCorrelation(value?: string): string | undefined {
  const normalized = value?.trim().toLocaleLowerCase();
  return normalized && /^[a-f0-9]{32}$/.test(normalized)
    ? normalized
    : undefined;
}

function typedSourceEdits(value: unknown): EvolutionSourceEdit[] | undefined {
  if (value === undefined) return undefined;
  if (!Array.isArray(value)) {
    throw new Error("A source evolution action's sourceEdits must be an array.");
  }
  return value.map((entry) => {
    if (typeof entry !== "object" || entry === null || Array.isArray(entry)) {
      throw new Error("Every source edit must be a typed object.");
    }
    const edit = entry as Record<string, unknown>;
    if (
      typeof edit.path !== "string" ||
      typeof edit.content !== "string" ||
      !(
        edit.expectedSha256 === null ||
        typeof edit.expectedSha256 === "string"
      )
    ) {
      throw new Error(
        "Every source edit requires path, content, and expectedSha256 (or null for a new file)."
      );
    }
    return {
      path: edit.path,
      content: edit.content,
      expectedSha256: edit.expectedSha256
    };
  });
}

function eventFor(
  brainId: string,
  action: StructuredAction,
  neuralActionId?: string
): ActionEvent {
  const now = new Date().toISOString();
  return {
    id: randomUUID(),
    brainId,
    ...(neuralActionId ? { neuralActionId } : {}),
    action,
    state: "proposed",
    createdAt: now,
    updatedAt: now
  };
}

interface ActiveTurn {
  brainId: string;
  turnId: string;
  controller: AbortController;
  nextSequence: number;
  turnMetadata?: ChatTurnMetadata;
  hostInitiated?: "ide";
  runtimePhase: "pending" | "queued" | "running";
  queue?: ChatQueueState;
  cancelledPhase?: ChatCancellationState["phase"];
  cancelledQueue?: ChatQueueState;
  runtimeCancellation?: ChatCancellationState;
  runtimeCancellationFailed?: boolean;
  settled: Promise<void>;
  resolveSettled(): void;
  actions: Map<string, ActionEvent>;
  neuralBoundary: Promise<void>;
  resolveNeuralBoundary(): void;
  neuralCallStarted: boolean;
  neuralEnded: boolean;
  replyCommitted?: boolean;
  outputClosed?: boolean;
  /** Generation output closure is not permission/effect ownership closure. */
  effectDispatchClosed: boolean;
  selfWait?: { waitId: string; startedActionIds: ReadonlySet<string>; request?: Promise<{ requested: boolean; turnId?: string }> };
  scheduledWake?: Readonly<ChatScheduledWake>;
  agentOutputRetained: boolean;
  steerSuccessor?: string;
  earlySteeredYield?: boolean;
  neuralSteered?: boolean;
  input: string;
  nativeAudioInput?: NativeAudioInput;
  voiceTranscriptEventId?: string;
  attentionEpoch?: number;
  temporarySteeringContext?: TemporarySteeringContext;
  observationOffers: Set<string>;
  approvalLearningActions: Set<string>;
  inlineApprovalExpiries?: Set<() => void>;
  inlineApprovalExpiriesClosed?: true;
  pendingDrain?: Promise<void>;
  inputAccepted?: import("../shared/types").ChatInputAcceptedReceipt;
  mobileReviewScope?: { brainId: string; turnId: string; invalidated: boolean };
  ideReviewScope?: { brainId: string; turnId: string; invalidated: boolean };
}

interface CompanionToolApproval extends HostActionOriginAuthority {
  readonly reviewKind: NonNullable<ToolExecutionContext["exactCompanionApproval"]>;
}

interface ActionOutcome {
  event: ActionEvent;
  output?: unknown;
  awaitingApproval?: boolean;
}

interface PendingChatApproval {
  event: ActionEvent;
  expiresAt: number;
  userUtterance?: string;
  retireInlineExpiry?: () => void;
  inlineExpirySettled?: true;
}

interface PonderReportAccumulator {
  reportId: string;
  actionId: string;
  phase: PonderSelfReportDelta["phase"];
  nextChunk: number;
  bytes: number;
  chunks: string[];
  complete: boolean;
}

async function waitForTurnNeuralBoundary(
  predecessor: ActiveTurn,
  signal: AbortSignal
): Promise<void> {
  signal.throwIfAborted();
  let rejectAbort!: (error: DOMException) => void;
  const aborted = new Promise<never>((_resolve, reject) => {
    rejectAbort = reject;
  });
  const abort = (): void => {
    rejectAbort(new DOMException("This queued chat turn was cancelled.", "AbortError"));
  };
  signal.addEventListener("abort", abort, { once: true });
  try {
    await Promise.race([predecessor.neuralBoundary, aborted]);
    signal.throwIfAborted();
  } finally {
    signal.removeEventListener("abort", abort);
  }
}

/**
 * Active turns already have an ordered stream. Keep that transport light: a
 * progressive preview is delivered exactly once through `modality-preview`,
 * while the authoritative result (including any final tool output) returns
 * through the chat invocation. Idle/global actions still use the complete
 * legacy ActionEvent channel because they have no turn stream.
 */
export function actionEventForTurnStream(event: ActionEvent): ActionEvent {
  const { preview: _preview, execution, ...rest } = event;
  if (!execution) return rest;
  const { output: _output, ...executionWithoutOutput } = execution;
  return {
    ...rest,
    execution: executionWithoutOutput
  };
}

export function mobileActionEventForTurnStream(event: ActionEvent): ActionEvent {
  const compact = actionEventForTurnStream(event);
  if (!compact.execution) return compact;
  const { approvalToken: _token, actionReview: _privateReview, ...execution } = compact.execution;
  return { ...compact, execution };
}

// Only this invocation's newly constructed token can use the scalar path.
// A public/direct publication or another stream event keeps its JSON copy.
const ownedTokenEvents = new WeakSet<object>();
const claimTokenEvent = WeakSet.prototype.delete.bind(ownedTokenEvents);
const markTokenEvent = WeakSet.prototype.add.bind(ownedTokenEvents);
const originalStreamGlobal = globalThis;
const originalStreamJson = JSON;
const originalStreamParse = JSON.parse;
const originalStreamStringify = JSON.stringify;
const streamOwnDescriptor = Object.getOwnPropertyDescriptor;
const streamHasOwn = Object.hasOwn;
const streamOwnKeys = Reflect.ownKeys;

function markOwnedTokenEvent<T extends object>(value: T): T {
  markTokenEvent(value);
  return value;
}

function streamHasOwnValue(owner: object, key: string, expected: unknown): boolean {
  const descriptor = streamOwnDescriptor(owner, key);
  return descriptor !== undefined && streamHasOwn(descriptor, "value") && descriptor.value === expected;
}

function hasExactScalarWireValue(value: ChatStreamEvent): boolean {
  if (!streamHasOwn(value, "type") || value.type !== "chat-token" || "toJSON" in value ||
      !streamHasOwnValue(originalStreamGlobal, "JSON", originalStreamJson) ||
      !streamHasOwnValue(originalStreamJson, "parse", originalStreamParse) ||
      !streamHasOwnValue(originalStreamJson, "stringify", originalStreamStringify)) return false;
  const keys = streamOwnKeys(value);
  for (let index = 0; index < keys.length; index++) {
    const key = keys[index];
    if (typeof key !== "string") return false;
    const field = (value as unknown as Record<string, unknown>)[key];
    if (typeof field === "string" || typeof field === "boolean" || field === null) continue;
    // Non-finite numbers and -0 change in JSON; undefined, symbols and
    // object-valued fields also require the literal serialization.
    if (typeof field !== "number" || field - field !== 0 || (field === 0 && 1 / field === -Infinity)) return false;
  }
  return true;
}

interface SelectedBestWorkHandoff {
  permit: BestWorkDeferredEffect;
  finish(): void;
  approvedAttemptSettled?: Promise<void>;
  admittedExecutionId?: string;
  outputPending?: AgentParentOutputPending;
}

export class ChatActionController extends EventEmitter {
  private readonly agentParentResults = new WeakMap<ActiveTurn, { result: ChatResult; core: NonNullable<ReturnType<typeof chatOutputCustodyFor>> }>();
  private readonly bestWorkDeferredEffects = new WeakMap<ActionEvent, SelectedBestWorkHandoff>();
  private warmTaskAttachmentTransfer?: (request: WarmTaskAttachmentTransfer, signal: AbortSignal) => Promise<void>;
  /** Trusted composition only. Renderer metadata cannot create a file scope. */
  setWarmTaskAttachmentTransfer(transfer: NonNullable<ChatActionController["warmTaskAttachmentTransfer"]>): void {
    this.warmTaskAttachmentTransfer = transfer;
  }
  private steerDirections?: SteerDirectionsService;
  setSteerDirections(service: SteerDirectionsService): void { this.steerDirections = service; }
  private recordHostSuspension?: (receipt: ChatHostSuspensionReceipt, source: ChatSuspensionSource) => Promise<void>;
  setChatSuspensionRecorder(record: NonNullable<ChatActionController["recordHostSuspension"]>): void { this.recordHostSuspension = record; }
  private imaginationObserver?: (event: ActionEvent, job?: RuntimeJob) => void;
  setImaginationObserver(observer: NonNullable<ChatActionController["imaginationObserver"]>): void { this.imaginationObserver = observer; }
  private learningContextResolver?: (brainId: string, turnId: string) => Promise<LearningExecutionContext | undefined>;
  setLearningContextResolver(resolver: NonNullable<ChatActionController["learningContextResolver"]>): void { this.learningContextResolver = resolver; }
  private prepareCapabilities?: (brainId: string, signal: AbortSignal) => Promise<readonly string[]>;
  private readonly durableEvidence = new WeakMap<ActionEvent, Promise<CompletedActionEvidenceJob>>();
  private readonly actionChatTurns = new WeakMap<ActionEvent, string>();
  private readonly experienceActions = new Map<string, ActionEvent[]>();
  private readonly sourceLearningActions = new Map<string, ActionEvent[]>();

  observeLearningTask(task: LearningTask): void {
    const key = `${task.brainId}:${task.id}`;
    for (const event of this.sourceLearningActions.get(key) ?? []) {
      event.progress = task.progress; event.statusLabel = task.label; event.updatedAt = task.updatedAt;
      event.state = task.state === "complete" ? "complete" : task.state === "failed" ? "failed" : task.state === "stopped" ? "stopped" : "running";
      event.error = task.error;
      this.publish(event);
      void this.service.recordConversationActions?.(event.brainId, [event]);
    }
    if (["complete", "failed", "stopped"].includes(task.state)) this.sourceLearningActions.delete(key);
  }
  private readonly activeTurns = new Map<string, ActiveTurn>();
  private readonly mobileSteerReservations = new WeakSet<ActiveTurn>();
  private nativeUnlearningActions?: Map<string, ActionEvent>;

  /** Safe background progress only: never replace the original effect receipt
   * or send the target/check outcome back through neural observation learning. */
  observeNativeUnlearning(job: NativeUnlearningJob): void {
    if (job.format !== "omni-native-unlearning-job" || job.version !== 1 || job.erasureProven !== false ||
        job.persistentCopiesDeleted !== false || !Number.isSafeInteger(job.revision) || job.revision < 1) return;
    const key = `${job.brainId}:${job.requestId}`, event = this.nativeUnlearningActions?.get(key);
    if (!event || event.brainId !== job.brainId || event.action.toolId !== "brain.weights" || event.action.action !== "unlearn" ||
        event.unlearningJob && event.unlearningJob.revision > job.revision) return;
    event.unlearningJob = structuredClone(job);
    event.statusLabel = nativeUnlearningStatusLabel(job);
    event.updatedAt = job.updatedAt;
    if (event.execution?.state === "complete") {
      event.state = job.state === "complete" ? "complete" : job.state === "cancelled" ? "stopped"
        : ["failed", "uncertain"].includes(job.state) ? "failed" : "running";
    }
    const turn = [...this.activeTurns.values()].find(value => value.brainId === event.brainId && value.actions.has(event.id));
    this.publishAction(turn, event);
    void this.service.recordConversationActions?.(event.brainId, [event]).catch(() => undefined);
    if (event.execution && ["complete", "failed", "cancelled", "uncertain"].includes(job.state)) this.nativeUnlearningActions?.delete(key);
  }
  private readonly pendingApprovedActions = new Map<string, PendingChatApproval>();
  private readonly mobileReviewSources = new WeakMap<ActionEvent, NonNullable<ActiveTurn["mobileReviewScope"]>>();
  private readonly ideReviewSources = new WeakMap<ActionEvent, NonNullable<ActiveTurn["ideReviewScope"]>>();
  private readonly preCancelledTurns = new Map<
    string,
    { brainId: string; expiresAt: number }
  >();
  private readonly inlineCancellations = new Map<string, { turn: ActiveTurn; event: ActionEvent }>();

  constructor(
    private readonly service: ActionChatService,
    private readonly tools: ActionToolExecutor,
    private readonly evolution: ActionEvolutionController
  ) {
    super();
    service.onExperienceLearning?.(receipt => {
      if (!receipt.jobId) return;
      const key = `${receipt.brainId}:${receipt.jobId}`;
      for (const event of this.experienceActions.get(key) ?? []) {
        event.statusLabel = receipt.detail;
        event.updatedAt = new Date().toISOString();
        event.state = receipt.state === "complete" || receipt.state === "retained" ? "complete" :
          receipt.state === "unresolved" || receipt.state === "failed" ? "failed" : "running";
        this.publish(event);
        void this.service.recordConversationActions?.(event.brainId, [event]);
      }
      if (["complete", "retained", "unresolved", "failed"].includes(receipt.state)) this.experienceActions.delete(key);
    });
    service.addInstanceSuspendBoundary?.(async (brainId, report) => {
      while (this.tools.hasPendingOrActive?.(brainId) || [...this.activeTurns.values()].some((turn) => turn.brainId === brainId &&
          [...turn.actions.values()].some((action) => action.state === "running" && !action.inlineGenerationOwned && action.action.kind !== "learn" &&
            !(isNativeUnlearningAction(action.action) && action.execution?.state === "complete")))) {
        report({ kind: "external-effect", label: "Waiting for the current external action or approval to settle; it will not be replayed" });
        await new Promise<void>((resolve) => setTimeout(resolve, 100));
      }
    });
    service.addInstanceDetachBoundary?.(async (brainId) => {
      // The service already retired only unloaded native attachments. Finish
      // actual receipt drains before recovery replaces their SQLite owners.
      await Promise.all([...this.activeTurns.values()].filter((turn) => turn.brainId === brainId).map((turn) => turn.settled));
    });
    service.onInlineImaginationCancelled?.((ack) => {
      const key = `${ack.brainId}:${ack.turnId}:${ack.actionId}`;
      const pending = this.inlineCancellations.get(key);
      if (pending) this.settleInlineCancellation(key, pending);
    });
    service.onCodecRuntimeSetup?.((setup) => {
      const turn = this.activeTurns.get(chatTurnKey(setup.brainId, setup.turnId));
      if (!turn || turn.brainId !== setup.brainId) return;
      const action = [...turn.actions.values()].find((event) => event.neuralActionId === setup.actionId);
      if (!action || action.cancellationRequested || !["proposed", "running"].includes(action.state)) return;
      action.statusLabel = setup.message;
      action.updatedAt = new Date().toISOString();
      this.publishAction(turn.neuralEnded ? undefined : turn, action);
    });
  }

  /** Runs before service.chat takes the neural writer, for desktop, mobile and child agents. */
  requireAgentParentActionContext(event: ActionEvent, context: import("./learningExecutionContext").ToolExecutionContext): void {
    const turn = context.chatTurnId && this.activeTurns.get(chatTurnKey(event.brainId, context.chatTurnId));
    if (!turn || turn.actions.get(event.id) !== event || context.actionEventId !== event.id || turn.controller.signal.aborted ||
        (turn.effectDispatchClosed && !turn.selfWait?.startedActionIds.has(event.id)) ||
        turn.steerSuccessor || turn.earlySteeredYield || event.cancellationRequested ||
        event.action.toolId !== "agent.fork" || event.action.action !== "start")
      throw new Error("Agent output is not the actual current Controller action/turn.");
  }
  agentParentResultForAction(event: ActionEvent, context: ToolExecutionContext): Readonly<{ result: ChatResult;
    core: NonNullable<ReturnType<typeof chatOutputCustodyFor>> }> {
    this.requireAgentParentActionContext(event, context);
    const turn = this.activeTurns.get(chatTurnKey(event.brainId, context.chatTurnId!))!, held = this.agentParentResults.get(turn);
    if (!held || chatOutputCustodyFor(held.result) !== held.core || held.core.delivery().brainId !== event.brainId ||
        held.core.delivery().turnId !== turn.turnId) throw new Error("Deferred agent requires this turn's actual acknowledged parent result/Core.");
    held.core.requireResult(held.result); return held;
  }
  publishAgentParentRecovery(event: ActionEvent, context: ToolExecutionContext, state: "held" | "resuming",
    recoveryKind?: "best-work-agent-ram"): void {
    const turn = context.chatTurnId && this.activeTurns.get(chatTurnKey(event.brainId, context.chatTurnId));
    const permit = context.bestWorkDeferredEffect;
    const checkpoint = permit && this.bestWorkDeferredEffects.get(event)?.permit === permit &&
      permit.actionId === event.neuralActionId && permit.turnId === context.chatTurnId && permit.brainId === event.brainId;
    if (!turn || turn.actions.get(event.id) !== event || context.actionEventId !== event.id ||
        (!this.agentParentResults.has(turn) && !checkpoint) || recoveryKind && !checkpoint)
      throw new Error("Agent recovery has another actual retained Controller action/turn.");
    if (checkpoint) requireBestWorkDeferredDispatch(permit);
    event.statusLabel = checkpoint ? (state === "held" ? "Agent work retained · waiting for available RAM" : "Retrying the same agent result transfer") :
      state === "held" ? "Completed child outcome retained · awaiting resource recovery" : "Copying the same retained child outcome";
    if (state === "held") turn.agentOutputRetained = true;
    this.publishAction(turn, event);
    this.publishStream(turn, { type: "chat-output-recovery", state, ...(recoveryKind ? { recoveryKind } : {}), notice: recoveryKind && state === "held"
      ? "Review a higher RAM allocation for this turn. The original agent work is held and won’t be repeated."
      : checkpoint
      ? state === "held" ? "The original agent work is held until RAM is available. No child work will be repeated."
        : "Retrying the original agent result transfer · no new generation."
      : state === "held"
      ? "Child outcome retained · review allocated RAM or retry after resources recover. No child work will be repeated."
      : "Finishing the same retained child outcome · no new generation." });
  }

  setCapabilityPreparation(prepare: (brainId: string, signal: AbortSignal) => Promise<readonly string[]>): void {
    this.prepareCapabilities = prepare;
  }

  private settleInlineCancellation(key: string, pending: { turn: ActiveTurn; event: ActionEvent }): void {
    const { turn, event } = pending;
    this.inlineCancellations.delete(key);
    event.cancellationRequested = false;
    event.inlineGenerationOwned = false;
    event.state = "stopped";
    event.statusLabel = "Artifact cancelled · decoder cleanup acknowledged";
    event.updatedAt = new Date().toISOString();
    event.error = undefined;
    this.publishAction(this.activeTurns.has(chatTurnKey(turn.brainId, turn.turnId)) ? turn : undefined, event);
    void this.service.recordConversationActions?.(turn.brainId, [event]).catch(() => undefined);
  }

  async cancelInlineAction(brainId: string, turnId: string, actionEventId: string): Promise<{
    actionEvent: ActionEvent; acknowledged: boolean;
  }> {
    const turn = this.activeTurns.get(chatTurnKey(brainId, turnId));
    const event = turn?.actions.get(actionEventId);
    if (!turn || turn.brainId !== brainId || !event || !event.neuralActionId || !event.inlineGenerationOwned ||
        event.action.kind !== "imagine" || event.action.toolId !== "modality.imagine" ||
        !["proposed", "running"].includes(event.state) || !this.service.cancelInlineImagination) {
      throw new Error("This inline artifact is not owned by the requested active chat turn.");
    }
    const key = `${brainId}:${turnId}:${event.neuralActionId}`;
    event.cancellationRequested = true;
    event.statusLabel = "Cancelling artifact · waiting for decoder cleanup";
    event.updatedAt = new Date().toISOString();
    this.inlineCancellations.set(key, { turn, event });
    this.publishAction(turn, event);
    let result: { requested: boolean; acknowledged: boolean };
    try {
      result = await this.service.cancelInlineImagination(brainId, turnId, event.neuralActionId);
    } catch (error) {
      // A typed ownership refusal means no cancellation was admitted. A
      // transport timeout is different: its control may still be in flight.
      if (typeof error === "object" && error !== null && "code" in error &&
          (error.code === -32602 || error.code === -32600)) {
        this.inlineCancellations.delete(key);
        event.cancellationRequested = false;
        event.updatedAt = new Date().toISOString();
        this.publishAction(this.activeTurns.has(chatTurnKey(brainId, turnId)) ? turn : undefined, event);
      }
      throw error;
    }
    if (!result.requested) {
      // A missing correlation is not a cancellation acknowledgement. Keep the
      // direction/receipt intact and never kill or cancel the containing turn.
      this.inlineCancellations.delete(key);
      event.cancellationRequested = false;
      throw new Error("The worker has not admitted this exact inline artifact cancellation.");
    }
    if (result.acknowledged && this.inlineCancellations.has(key)) {
      this.settleInlineCancellation(key, { turn, event });
    }
    return { actionEvent: JSON.parse(JSON.stringify(event)) as ActionEvent,
      acknowledged: event.state === "stopped" };
  }

  isBusy(brainId: string): boolean {
    return (
      [...this.activeTurns.values()].some(
        (turn) => turn.brainId === brainId && !turn.controller.signal.aborted
      ) || this.tools.hasPendingOrActive?.(brainId) === true
    );
  }

  /** Wait for the actual controller/tool drain without polling or stopping a reply. */
  async waitForQuiescent(brainId: string, signal: AbortSignal): Promise<void> {
    while (true) {
      signal.throwIfAborted();
      const turns = [...this.activeTurns.values()].filter(turn => turn.brainId === brainId);
      if (!turns.length) {
        if (this.tools.waitForSettled) await this.tools.waitForSettled(brainId, signal);
        else if (this.tools.hasPendingOrActive?.(brainId)) throw new Error("The current tool owner cannot safely wait for its effects.");
        if (![...this.activeTurns.values()].some(turn => turn.brainId === brainId)) break;
        continue;
      }
      let abort!: () => void;
      const stopped = new Promise<never>((_resolve, reject) => {
        abort = () => reject(signal.reason ?? new DOMException("Settings wait stopped.", "AbortError"));
        signal.addEventListener("abort", abort, { once: true });
      });
      try { signal.throwIfAborted(); await Promise.race([Promise.all(turns.map(turn => turn.settled)), stopped]); }
      finally { signal.removeEventListener("abort", abort); }
    }
    signal.throwIfAborted();
    if (this.tools.hasPendingOrActive?.(brainId)) throw new Error("Resolve this brain's pending approvals before applying deferred app settings.");
  }

  /** Bind an already-saved wait to its actual originating turn, without Stop/Unload. */
  async requestSelfWait(brainId: string, waitId: string, originTurnId?: string): Promise<{ requested: boolean; turnId?: string }> {
    if (!waitId || waitId.trim() !== waitId || /[\0\r\n]/.test(waitId)) throw new Error("A quiet wait needs its saved identity.");
    const candidates = [...this.activeTurns.values()].filter(turn => turn.brainId === brainId &&
      (originTurnId === undefined ? !turn.neuralEnded && !turn.outputClosed : turn.turnId === originTurnId) &&
      !turn.controller.signal.aborted && !turn.steerSuccessor && !turn.earlySteeredYield);
    // Never associate an old tool result with a newer/queued conversation turn.
    if (candidates.length !== 1 || !candidates[0]!.neuralCallStarted) return { requested: false };
    const turn = candidates[0]!;
    if (turn.selfWait) return turn.selfWait.waitId === waitId
      ? turn.selfWait.request ?? { requested: true, turnId: turn.turnId } : { requested: false, turnId: turn.turnId };
    if (!turn.neuralEnded && !turn.outputClosed && !this.service.requestChatSelfWait)
      throw new Error("The current native turn cannot quietly yield in this runtime.");
    const wait: NonNullable<ActiveTurn["selfWait"]> = { waitId,
      startedActionIds: new Set([...turn.actions.values()].filter(event => event.state === "running").map(event => event.id)) };
    turn.selfWait = wait;
    turn.effectDispatchClosed = true;
    this.closeInlineApprovalExpiries(turn);
    wait.request = (async () => {
      if (!turn.neuralEnded && !turn.outputClosed) {
        const receipt = await this.service.requestChatSelfWait!(brainId, turn.turnId, waitId);
        if (!receipt.requested && receipt.settling !== true && !turn.neuralEnded && !turn.outputClosed)
          throw new Error("The active native turn did not acknowledge its saved quiet wait.");
      }
      return { requested: true, turnId: turn.turnId };
    })();
    return wait.request;
  }

  private publish(event: ActionEvent): void {
    this.emit("event", JSON.parse(JSON.stringify(event)) as ActionEvent);
  }

  private publishStream(
    turn: ActiveTurn,
    event:
      | Omit<Extract<ChatStreamEvent, { type: "chat-token" }>, "id" | "brainId" | "turnId" | "sequence" | "createdAt">
      | Omit<Extract<ChatStreamEvent, { type: "chat-cognition" }>, "id" | "brainId" | "turnId" | "sequence" | "createdAt">
      | Omit<Extract<ChatStreamEvent, { type: "chat-context" }>, "id" | "brainId" | "turnId" | "sequence" | "createdAt">
      | Omit<Extract<ChatStreamEvent, { type: "chat-ponder-self-report" }>, "id" | "brainId" | "turnId" | "sequence" | "createdAt">
      | Omit<Extract<ChatStreamEvent, { type: "chat-action" }>, "id" | "brainId" | "turnId" | "sequence" | "createdAt">
      | Omit<Extract<ChatStreamEvent, { type: "modality-preview" }>, "id" | "brainId" | "turnId" | "sequence" | "createdAt">
      | Omit<Extract<ChatStreamEvent, { type: "chat-phase" }>, "id" | "brainId" | "turnId" | "sequence" | "createdAt">
      | Omit<Extract<ChatStreamEvent, { type: "chat-reply-committed" }>, "id" | "brainId" | "turnId" | "sequence" | "createdAt">
      | Omit<Extract<ChatStreamEvent, { type: "chat-output-recovery" }>, "id" | "brainId" | "turnId" | "sequence" | "createdAt">
      | Omit<Extract<ChatStreamEvent, { type: "chat-input-accepted" }>, "id" | "brainId" | "turnId" | "sequence" | "createdAt">
      | Omit<Extract<ChatStreamEvent, { type: "chat-state" }>, "id" | "brainId" | "turnId" | "sequence" | "createdAt">,
    desktopCopies?: DesktopChatReplyCopies
  ): void {
    const value = {
      ...event,
      id: randomUUID(),
      brainId: turn.brainId,
      turnId: turn.turnId,
      sequence: turn.nextSequence++,
      createdAt: new Date().toISOString()
    } as ChatStreamEvent;
    if (desktopCopies) {
      desktopCopies.bind(value);
      this.emit("stream", value);
    } else if (claimTokenEvent(event)) {
      this.emit("stream", hasExactScalarWireValue(value) ? value : JSON.parse(JSON.stringify(value)) as ChatStreamEvent);
    } else this.emit("stream", JSON.parse(JSON.stringify(value)) as ChatStreamEvent);
  }

  private publishAction(turn: ActiveTurn | undefined, event: ActionEvent): void {
    if (turn && !turn.earlySteeredYield) {
      if (turn.mobileReviewScope && event.state === "approval-required") this.mobileReviewSources.set(event, turn.mobileReviewScope);
      if (turn.ideReviewScope && event.state === "approval-required") this.ideReviewSources.set(event, turn.ideReviewScope);
      this.publishStream(turn, {
        type: "chat-action",
        actionEvent: actionEventForTurnStream(event)
      });
      return;
    }
    this.publish(event);
  }

  private async offerLiveToolObservation(turn: ActiveTurn | undefined, event: ActionEvent, output: unknown): Promise<void> {
    if (isNativeUnlearningAction(event.action)) return;
    if (this.service.shouldLearnActionEvidence && !await this.service.shouldLearnActionEvidence(event.brainId, event,
      event.chatTurnId ?? this.actionChatTurns?.get(event))) return;
    if (!turn || turn.neuralEnded || turn.outputClosed || turn.steerSuccessor || turn.controller.signal.aborted ||
        !liveNeuralObservationAction(event.action) || !actualTerminalToolOutcome(event.execution) || event.cancellationRequested || !event.neuralActionId) return;
    const key = `${event.id}:${event.execution?.id ?? ""}`;
    if (turn.observationOffers.has(key)) return;
    turn.observationOffers.add(key);
    const selected = this.bestWorkDeferredEffects.get(event), execution = event.execution;
    try {
      // Reader admission is not consumption. Neither it nor a late rejection
      // changes text, creates another conversation row, or executes a tool.
      const receipt = await this.service.observeChatActionResult?.(turn.brainId, turn.turnId, event, output);
      if (selected && event.execution === execution && receipt?.brainId === turn.brainId && receipt.turnId === turn.turnId &&
          (receipt.accepted || receipt.reason === "supported-turn-suspended" || receipt.reason === "supported-turn-suspending")) {
        selected.admittedExecutionId = execution.id;
      }
    } catch (error) {
      if (!actualTerminalToolOutcome(event.execution) || event.cancellationRequested) return;
      event.statusLabel = `${event.execution.state === "complete" ? "Action complete" : "Attempt failed"} · live observation not admitted; result retained for learning`;
      event.error = `Live result observation: ${error instanceof Error ? error.message : String(error)}`;
      event.updatedAt = new Date().toISOString();
      this.publishAction(turn, event);
    } finally {
      // A failed delivery may be retried by the same action's normal result
      // drain. This does not grant permission to repeat the underlying tool.
      if (selected && selected.admittedExecutionId !== execution.id) turn.observationOffers.delete(key);
    }
  }

  private async settleLiveActionWithoutResult(turn: ActiveTurn | undefined, event: ActionEvent): Promise<void> {
    if (!turn || turn.brainId !== event.brainId || turn.actions.get(event.id) !== event || turn.neuralEnded ||
        turn.outputClosed || turn.steerSuccessor || turn.controller.signal.aborted ||
        !["failed", "stopped"].includes(event.state) || actualTerminalToolOutcome(event.execution) ||
        !event.neuralActionId || !liveNeuralObservationAction(event.action)) return;
    // A decline/undispatched failure is not a tool observation or learning
    // receipt. It can only release the native wait for the existing action.
    try { await this.service.settleChatActionWithoutResult?.(turn.brainId, turn.turnId, event.neuralActionId); }
    catch { /* The exact reply can have finished or frozen while the action settled. */ }
  }

  private async retainCompletedEvidence(event: ActionEvent, output: unknown, utterance?: string,
    chatTurnId?: string): Promise<boolean> {
    // Handled without neural ingestion: a forget request/verdict must not teach
    // the just-forgotten target back through ordinary tool-result learning.
    if (isNativeUnlearningAction(event.action) || event.action.toolId === VOICE_TRANSCRIPT_TOOL) return true;
    if (this.service.shouldLearnActionEvidence && !await this.service.shouldLearnActionEvidence(event.brainId, event,
      chatTurnId ?? event.chatTurnId ?? this.actionChatTurns?.get(event))) return true;
    if (!this.service.queueCompletedActionEvidence || !actualTerminalToolOutcome(event.execution)) return false;
    let pending = this.durableEvidence.get(event);
    if (!pending) {
      const route = event.execution.state === "complete" && utterance?.trim() && ["tool", "agent", "evolve"].includes(event.action.kind) && event.action.toolId && event.action.action
        ? { eventId: event.id, utterance, toolId: canonicalSystemToolId(event.action.toolId) ?? event.action.toolId,
            action: event.action.action, arguments: confirmedArgumentTrainingFields(event.action),
            ...((event.chatTurnId ?? this.actionChatTurns?.get(event)) ? { chatTurnId: event.chatTurnId ?? this.actionChatTurns?.get(event) } : {}) } : undefined;
      pending = this.service.queueCompletedActionEvidence(event.brainId, event, output, route, chatTurnId);
      this.durableEvidence.set(event, pending);
    }
    try {
      await pending;
      event.statusLabel = `${event.execution.state === "complete" ? "Action complete" : "Attempt failed"} · exact outcome retained for independent learning`;
      return true;
    } catch (error) {
      this.durableEvidence.delete(event);
      event.error = `Completed result could not be retained: ${error instanceof Error ? error.message : String(error)}`;
      event.statusLabel = `${event.execution.state === "complete" ? "Action complete" : "Attempt failed"} · result retention needs attention`;
      return false;
    }
  }

  private prunePendingApprovedActions(): void {
    const now = Date.now();
    for (const [eventId, pending] of this.pendingApprovedActions) {
      // A timer owns the marked live wait's terminal disposition. Ordinary
      // approval pruning must not silently delete its exact pending claim.
      if (!pending.retireInlineExpiry && pending.expiresAt < now) this.pendingApprovedActions.delete(eventId);
    }
  }

  private forgetPendingApprovedAction(eventId: string): void {
    this.pendingApprovedActions.get(eventId)?.retireInlineExpiry?.();
    this.pendingApprovedActions.delete(eventId);
  }

  private closeInlineApprovalExpiries(turn: ActiveTurn): void {
    turn.inlineApprovalExpiriesClosed = true;
    for (const retire of turn.inlineApprovalExpiries ?? []) retire();
  }

  private armInlineApprovalExpiry(pending: PendingChatApproval): void {
    const { event, expiresAt } = pending;
    const { action, execution, brainId, id: eventId, chatTurnId, neuralActionId } = event;
    if (action.source !== "brain" || action.bestWorkInlineResult !== true || action.bestWorkDeferredResult === true ||
        !liveNeuralObservationAction(action) || !chatTurnId || !neuralActionId || action.actionId !== neuralActionId ||
        execution?.state !== "approval-required" || !execution.approvalToken) return;
    const token = execution.approvalToken, expiry = execution.approvalExpiresAt;
    const key = chatTurnKey(brainId, chatTurnId);
    const turn = this.activeTurns.get(key);
    if (!turn) return;
    const signal = turn.controller.signal;
    const stillOwnsWait = (): boolean => this.activeTurns.get(key) === turn && turn.actions.get(eventId) === event &&
      turn.neuralCallStarted && !turn.neuralEnded && !turn.outputClosed && !turn.effectDispatchClosed && !turn.steerSuccessor &&
      !turn.inlineApprovalExpiriesClosed && !signal.aborted && !event.cancellationRequested &&
      event.id === eventId && event.brainId === brainId && event.action === action && action.actionId === neuralActionId &&
      event.neuralActionId === neuralActionId && event.chatTurnId === chatTurnId;
    if (!stillOwnsWait()) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const retire = (): void => {
      if (timer !== undefined) clearTimeout(timer);
      signal.removeEventListener("abort", retire);
      turn.inlineApprovalExpiries?.delete(retire);
      delete pending.retireInlineExpiry;
    };
    const expire = (): void => {
      if (!stillOwnsWait() || this.pendingApprovedActions.get(eventId) !== pending ||
          event.state !== "approval-required" || event.execution !== execution ||
          execution.state !== "approval-required" || execution.approvalToken !== token || execution.approvalExpiresAt !== expiry) {
        retire();
        return;
      }
      if (Date.now() < expiresAt) { schedule(); return; }
      // Claim expiry synchronously, just like Approve/Decline claim the row.
      // A consumed/replaced receipt is never authority to wake the decoder.
      this.forgetPendingApprovedAction(eventId);
      this.tools.invalidateApproval?.(brainId, token);
      pending.inlineExpirySettled = true;
      event.state = "stopped";
      event.statusLabel = "Approval expired · no new action dispatched";
      event.updatedAt = new Date().toISOString();
      void this.settleLiveActionWithoutResult(turn, event);
      this.publishAction(turn, event);
    };
    const schedule = (): void => {
      timer = setTimeout(expire, Math.min(2_147_483_647, Math.max(0, expiresAt - Date.now())));
    };
    pending.retireInlineExpiry = retire;
    (turn.inlineApprovalExpiries ??= new Set()).add(retire);
    signal.addEventListener("abort", retire, { once: true });
    schedule();
  }

  private rememberPendingApprovedAction(event: ActionEvent, userUtterance?: string): void {
    const execution = event.execution;
    this.forgetPendingApprovedAction(event.id);
    if (
      event.state !== "approval-required" ||
      !execution?.approvalToken ||
      !execution.approvalExpiresAt
    ) {
      return;
    }
    const expiresAt = Date.parse(execution.approvalExpiresAt);
    if (!Number.isFinite(expiresAt)) {
      return;
    }
    this.prunePendingApprovedActions();
    const pending = { event, expiresAt, userUtterance };
    this.pendingApprovedActions.set(event.id, pending);
    this.armInlineApprovalExpiry(pending);
    for (const [oldest, approval] of this.pendingApprovedActions) {
      if (this.pendingApprovedActions.size <= 256) break;
      if (!approval.retireInlineExpiry) this.pendingApprovedActions.delete(oldest);
    }
  }

  private async learnConfirmedToolRoute(
    event: ActionEvent,
    userUtterance?: string,
    signal?: AbortSignal
  ): Promise<ToolRouteLearningResult | undefined> {
    const action = event.action;
    if (isNativeUnlearningAction(action)) return undefined;
    if (this.service.shouldLearnActionEvidence && !await this.service.shouldLearnActionEvidence(event.brainId, event,
      event.chatTurnId ?? this.actionChatTurns?.get(event))) return undefined;
    if (
      event.state !== "complete" ||
      !["tool", "agent", "evolve"].includes(action.kind) ||
      !action.toolId ||
      !action.action ||
      !userUtterance?.trim() ||
      !this.service.learnToolRouteOutcome
    ) {
      return undefined;
    }
    const toolId = canonicalSystemToolId(action.toolId) ?? action.toolId;
    // Actual host-confirmed typed payloads, including complete plans, train
    // the same native head. Credential/transport material alone is omitted;
    // ordinary user-authored paths and content are not silently redacted.
    const typedArguments = confirmedArgumentTrainingFields(action);
    return this.service.learnToolRouteOutcome(
      event.brainId,
      {
        eventId: event.id,
        ...((event.chatTurnId ?? this.actionChatTurns?.get(event)) ? { chatTurnId: event.chatTurnId ?? this.actionChatTurns?.get(event) } : {}),
        utterance: userUtterance,
        toolId,
        action: action.action,
        arguments: typedArguments
      },
      signal
    );
  }

  private async executeAction(
    event: ActionEvent,
    onUpdate: (event: ActionEvent) => void = (value) => this.publish(value),
    requestId?: string,
    approvalToken?: string,
    userUtterance?: string,
    optionalCycleSignal?: AbortSignal,
    exactCompanionOrigin?: CompanionToolApproval
  ): Promise<unknown> {
    const invocationSignal = optionalCycleSignal ?? exactCompanionOrigin?.signal;
    invocationSignal?.throwIfAborted();
    if (this.service.waitUntilInstanceLoaded) await this.service.waitUntilInstanceLoaded(event.brainId,
      invocationSignal ?? (requestId ? this.activeTurns.get(chatTurnKey(event.brainId, requestId))?.controller.signal : undefined), requestId);
    invocationSignal?.throwIfAborted();
    if (exactCompanionOrigin) await exactCompanionOrigin.assertCurrent();
    event.state = "running";
    event.error = undefined;
    event.updatedAt = new Date().toISOString();
    onUpdate(event);
    const { action } = event;
    if (action.toolId === "brain.weights" && action.action === "unlearn" &&
        (!userUtterance?.trim() || action.source === "organic"))
      throw new Error("Unlearning requires a current explicit user request; autonomous cycles cannot start it.");
    if (action.kind === "stop") {
      this.tools.cancel(event.brainId, requestId);
      event.state = "stopped";
      event.updatedAt = new Date().toISOString();
      return { stopped: true };
    }
    if (action.kind === "ponder") {
      if (action.arguments.handledInTurn === true) {
        const raw = action.arguments.ponderTrace;
        const measured = raw && typeof raw === "object" && !Array.isArray(raw)
          ? raw as Record<string, unknown> : undefined;
        if (!measured || measured.activated !== true || measured.activated_by !== "learned-action-head" ||
            measured.private !== true || measured.visibleMagicTags !== false || typeof measured.completed !== "boolean" ||
            typeof measured.passes !== "number" || !Number.isSafeInteger(measured.passes) || measured.passes < 0 ||
            [measured.elapsed_ms, measured.final_delta].some(value => typeof value !== "number" || !Number.isFinite(value) || value < 0)) {
          throw new Error("The native Ponder activity receipt is invalid.");
        }
        event.state = measured.completed ? "complete" : "stopped";
        event.statusLabel = measured.completed ? "Ponder finished" :
          measured.stop_reason === "resource-pressure" ? "Ponder paused for resources" : "Ponder stopped";
        event.updatedAt = new Date().toISOString();
        return { internal: true, kind: action.kind, cognition: measured,
          completed: measured.completed, handledInTurn: true, reused: false };
      }
      if (action.arguments.completedInTurn === true) {
        // The active OmniCortex can finish Ponder privately before it emits
        // the first answer token. Consume that typed result exactly once;
        // starting an idle cycle here would perform a redundant post-response
        // thought and misrepresent when the cognition affected the answer.
        event.state = "complete";
        event.updatedAt = new Date().toISOString();
        return {
          internal: true,
          kind: action.kind,
          cognition: action.arguments.ponderTrace,
          phase: "pre-speech",
          reused: false
        };
      }
      if (!this.service.idleCycle) {
        throw new Error("The neural worker does not expose internal cognition.");
      }
      // A learned ponder action is an actual second recurrent computation,
      // not a decorative completed card. The worker performs prompt-free
      // liquid/LIF settling, rehearsal and any resulting plastic update.
      const cognition = await this.service.idleCycle(event.brainId, 0);
      event.state = "complete";
      event.updatedAt = new Date().toISOString();
      return { internal: true, kind: action.kind, cognition };
    }
    if (action.kind === "learn" && action.arguments.inputs === undefined) {
      const turnId = this.actionChatTurns.get(event);
      if (!turnId || !this.service.prioritizeAdmittedExperience) throw new Error("Learning needs an admitted current experience or explicit selected sources.");
      if (Object.keys(action.arguments).some(key => !["currentExperience"].includes(key))) throw new Error("Use typed learning inputs for external sources; model strings cannot grant file access.");
      const receipt = await this.service.prioritizeAdmittedExperience(event.brainId, turnId);
      event.statusLabel = receipt.detail;
      event.runtimeJobId = receipt.jobId;
      event.updatedAt = new Date().toISOString();
      event.state = receipt.state === "complete" || receipt.state === "retained" ? "complete" : receipt.state === "unresolved" ? "failed" : "running";
      if (receipt.jobId && ["queued", "running", "paused"].includes(receipt.state)) {
        const key = `${event.brainId}:${receipt.jobId}`;
        this.experienceActions.set(key, [...(this.experienceActions.get(key) ?? []), event]);
      }
      return receipt;
    }
    if (action.kind === "learn") {
      // The source remains a typed, permission-checked job. No path supplied
      // by generated text becomes a filesystem capability.
      action.toolId = "data.learn"; action.action = "start";
    }
    if (action.kind === "talk") {
      event.state = "complete";
      event.updatedAt = new Date().toISOString();
      return { internal: true, kind: action.kind };
    }
    let nativeLearningArguments: Record<string, unknown> | undefined;
    if (action.kind === "evolve") {
      const { practice, nap } = action.arguments;
      if (practice !== undefined && typeof practice !== "boolean") throw new Error("practice must be boolean.");
      if (nap !== undefined && typeof nap !== "boolean") throw new Error("nap must be boolean.");
      if (practice || nap) {
        if ((action.toolId && action.toolId !== "source.self-modify") || (action.action && action.action !== "propose"))
          throw new Error("Nap and practice require a native evolution proposal.");
        const args = { ...action.arguments };
        for (const key of ["assemblyIds", "assemblyIdPage", "assemblyIdView", "conceptIds", "conceptIdView", "sourceTurnId", "organic",
          "localPackEnabled", "trainedPackAvailable", "neuralRoute", "neuralActionId", "chatTurnId"])
          delete args[key];
        if (event.neuralActionId) args.provenance = {
          source: "same-native-cortex-action", neuralActionId: event.neuralActionId, actionEventId: event.id,
          ...(this.actionChatTurns.get(event) ? { chatTurnId: this.actionChatTurns.get(event) } : {}),
          ...(args.provenance === undefined ? {} : { declared: args.provenance })
        };
        const { brainId: _owner, ...operands } = nativeCandidateToolRequest(event.brainId, args);
        nativeLearningArguments = operands;
        // Queue native learning through the permissioned tool rather than
        // entering the writer already owned by the active reply.
        action.toolId = "source.self-modify";
        action.action = "propose";
      }
    }
    if (action.kind === "evolve" && action.toolId !== "brain.weights" && !nativeLearningArguments) {
      const objective =
        typeof action.arguments.objective === "string"
          ? action.arguments.objective.trim()
          : "";
      if (!objective) throw new Error("An evolution action requires an objective.");
      const requestedKind = action.arguments.candidateKind;
      const requestedCandidateKind =
        requestedKind === "source" ||
        requestedKind === "neural" ||
        requestedKind === "data" ||
        requestedKind === "substrate" ||
        requestedKind === "architecture"
          ? requestedKind
          : undefined;
      const stringArray = (value: unknown): string[] | undefined =>
        Array.isArray(value) &&
        value.every((entry) => typeof entry === "string")
          ? value
          : undefined;
      const addExperts = action.arguments.addExperts;
      const architectureChange = action.arguments.architectureChange === undefined
        ? undefined : normalizeCompatibleArchitectureMutation(action.arguments.architectureChange);
      const sourceEdits = typedSourceEdits(action.arguments.sourceEdits);
      const hasTypedSourceEdits = Boolean(sourceEdits?.length);
      const modelOwned = action.source === "brain" || action.source === "organic";
      // Exact source edits are the only way to enter the source path. Every
      // other model-owned candidate kind must be selected explicitly by the
      // typed neural action; never silently reinterpret it as substrate.
      if (!hasTypedSourceEdits && requestedCandidateKind === "source") {
        throw new Error("Source evolution requires exact typed source edits.");
      }
      if (!hasTypedSourceEdits && modelOwned && !requestedCandidateKind) {
        throw new Error("The neural evolution action needs a selected candidate kind.");
      }
      const candidateKind: NonNullable<EvolutionStartRequest["candidateKind"]> =
        hasTypedSourceEdits
          ? "source"
          : requestedCandidateKind ?? "substrate";
      const texts = stringArray(action.arguments.texts);
      const sourceIds = stringArray(action.arguments.sourceIds);
      if (
        candidateKind === "data" &&
        !texts?.length &&
        !sourceIds?.length &&
        action.arguments.latentReplay !== true
      ) {
        throw new Error("A data evolution candidate needs source evidence or explicit latent replay.");
      }
      if (
        modelOwned && candidateKind === "architecture" &&
        !architectureChange && (typeof addExperts !== "number" || !Number.isInteger(addExperts) || addExperts < 1)
      ) {
        throw new Error("An architecture candidate needs a typed positive expert-growth amount.");
      }
      const latentReplay =
        typeof action.arguments.latentReplay === "boolean"
          ? action.arguments.latentReplay
          : candidateKind === "neural" || candidateKind === "substrate"
            ? true
            : undefined;
      const run = await this.evolution.start({
        brainId: event.brainId,
        objective,
        recursive: action.arguments.recursive !== false,
        candidateKind,
        texts,
        sourceIds,
        epochs:
          typeof action.arguments.epochs === "number"
            ? action.arguments.epochs
            : undefined,
        learningRate:
          typeof action.arguments.learningRate === "number"
            ? action.arguments.learningRate
            : undefined,
        latentReplay,
        objectives: stringArray(action.arguments.objectives),
        ...(event.neuralActionId ? {
          provenance: { source: "same-native-cortex-action", neuralActionId: event.neuralActionId, actionEventId: event.id, chatTurnId: requestId }
        } : {}),
        ...(hasTypedSourceEdits ? { sourceEdits } : {}),
        architectureChange:
          candidateKind === "architecture"
            ? architectureChange ?? {
                mutation: "grow-experts",
                addExperts:
                  typeof addExperts === "number" ? addExperts : undefined
              }
            : undefined,
        ...(action.arguments.geometryHoldouts === undefined ? {} : {
          geometryHoldouts: cleanGeometryHoldouts(action.arguments.geometryHoldouts)
        })
      });
      event.evolutionRunId = run.id;
      event.state = run.state === "failed" ? "failed" : "complete";
      event.error = run.error;
      event.updatedAt = new Date().toISOString();
      return run;
    }
    if (!action.toolId || !action.action) {
      throw new Error("The structured action is missing its tool protocol.");
    }
    const imagination =
      action.kind === "imagine" || action.toolId === "modality.imagine";
    if (imagination) this.imaginationObserver?.(event);
    const weightArguments = action.toolId === "brain.weights" ? { ...action.arguments } : undefined;
    const agentArguments = isBestWorkDeferredAgent(action) ? bestWorkDeferredAgentArguments(action) :
      action.kind === "agent" && action.toolId === "agent.fork" && (action.action === "start" || action.action === "spawn") &&
      (action.source === "brain" || action.source === "organic")
        ? Object.fromEntries(Object.entries(action.arguments).filter(([key]) =>
          !["assemblyIds", "assemblyIdPage", "assemblyIdView", "sourceTurnId", "organic"].includes(key)))
        : undefined;
    if (weightArguments) {
      // These describe the neural action, not operands for the weight editor.
      // Authority and native action identity travel in Main's execution context.
      for (const key of ["assemblyIds", "conceptIds", "organic", "localPackEnabled", "trainedPackAvailable", "neuralRoute", "neuralActionId", "chatTurnId"])
        delete weightArguments[key];
      if (action.action !== "propose") delete weightArguments.recursive;
      if (action.action === "propose" && event.neuralActionId) weightArguments.provenance = {
        source: "same-native-cortex-action", neuralActionId: event.neuralActionId, actionEventId: event.id,
        ...(this.actionChatTurns.get(event) ? { chatTurnId: this.actionChatTurns.get(event) } : {}),
        ...(weightArguments.provenance === undefined ? {} : { declared: weightArguments.provenance })
      };
    }
    const invocation = {
      brainId: event.brainId,
      toolId: action.toolId,
      action: action.action,
      arguments:
        imagination && event.neuralActionId
          ? { ...action.arguments, neuralActionId: event.neuralActionId,
              ...(this.actionChatTurns.get(event) ? { chatTurnId: this.actionChatTurns.get(event) } : {}) }
          : agentArguments ?? nativeLearningArguments ?? weightArguments ?? action.arguments,
      ...(approvalToken ? { approvalToken } : {})
    };
    const retainBeforeAudit = async (actual: ToolExecutionResult): Promise<void> => {
      if (!actualTerminalToolOutcome(actual)) return;
      event.execution = actual;
      if (!event.cancellationRequested && (event as ActionEvent).state !== "stopped") event.state = actual.state;
      event.updatedAt = actual.finishedAt ?? new Date().toISOString();
      const agentOutput = this.tools.agentParentOutputFor?.(actual);
      agentOutput?.requireEvidence(event, actual.output);
      if (bestWorkDeferredEffect) {
        if (!actual.recoveredEffectReceipt) await this.service.retainBestWorkDeferredOutcome?.(bestWorkDeferredEffect, event, actual.output);
      } else {
        await this.retainCompletedEvidence(event, actual.output, userUtterance, this.actionChatTurns.get(event));
      }
      agentOutput?.requireEvidence(event, actual.output);
      const turn = [...this.activeTurns.values()].find(candidate => candidate.actions.get(event.id) === event);
      await this.offerLiveToolObservation(turn, event, actual.output);
      agentOutput?.requireEvidence(event, actual.output);
      onUpdate(event);
    };
    if (invocation.toolId === "brain.weights" && invocation.action === "unlearn") {
      this.nativeUnlearningActions ??= new Map();
      this.nativeUnlearningActions.set(`${event.brainId}:${event.id}`, event);
    }
    const chatTurnId = this.actionChatTurns.get(event);
    const voiceTurnKey = chatTurnId === undefined ? undefined : chatTurnKey(event.brainId, chatTurnId);
    const voiceTurn = voiceTurnKey && invocation.toolId === VOICE_TRANSCRIPT_TOOL && invocation.action === VOICE_TRANSCRIPT_ACTION
      ? this.activeTurns.get(voiceTurnKey) : undefined;
    const currentVoiceTranscriptSource = voiceTurn?.nativeAudioInput && voiceTurnKey && event.neuralActionId && event.action.source === "brain" && event.action.kind === "tool"
      ? () => {
          const audio = voiceTurn.nativeAudioInput!, accepted = voiceTurn.inputAccepted?.nativeAudioInput;
          voiceTurn.controller.signal.throwIfAborted();
          if (!this.service.recordConversationActions || this.activeTurns.get(voiceTurnKey) !== voiceTurn || voiceTurn.actions.get(event.id) !== event ||
            event.cancellationRequested || voiceTurn.steerSuccessor || voiceTurn.neuralSteered || !accepted ||
            accepted.sourceBrainId !== event.brainId || accepted.sourceTurnId !== voiceTurn.turnId ||
            accepted.inputSha256 !== audio.inputSha256 || accepted.utteranceId !== audio.capture.utteranceId) {
            throw new Error("A voice transcript requires its current admitted native microphone utterance.");
          }
          if (voiceTurn.voiceTranscriptEventId && voiceTurn.voiceTranscriptEventId !== event.id)
            throw new Error("This voice message already has a transcript.");
          voiceTurn.voiceTranscriptEventId = event.id;
          return { brainId: event.brainId, turnId: voiceTurn.turnId, utteranceId: accepted.utteranceId,
            inputSha256: accepted.inputSha256 };
        } : undefined;
    const bestWorkDeferredEffect = this.bestWorkDeferredEffects.get(event)?.permit;
    let awaitNativeCandidateReplyCommit: ToolExecutionContext["awaitNativeCandidateReplyCommit"];
    if (isSelectedQueuedEvolution(action)) {
      const owner = chatTurnId && this.activeTurns.get(chatTurnKey(event.brainId, chatTurnId));
      if (!owner || owner.actions.get(event.id) !== event || !neuralActionCorrelation(event.neuralActionId))
        throw new Error("This selected proposal has no exact live owning reply.");
      awaitNativeCandidateReplyCommit = async signal => {
        await waitForTurnNeuralBoundary(owner, AbortSignal.any([signal, owner.controller.signal]));
        if (!owner.replyCommitted) throw new Error("The selected proposal cannot start without its original reply commit.");
        if (owner.steerSuccessor || owner.neuralSteered) throw new Error("A newer direction superseded this selected proposal before it could start.");
      };
    }
    if (isBestWorkDeferredAgent(action)) {
      if (!bestWorkDeferredEffect || bestWorkDeferredEffect.brainId !== event.brainId ||
          bestWorkDeferredEffect.turnId !== chatTurnId || bestWorkDeferredEffect.actionId !== event.neuralActionId)
        throw new Error("This selected self-fork has no exact suspended parent handoff.");
      requireBestWorkDeferredEffect(bestWorkDeferredEffect);
    }
    const learning = chatTurnId ? await this.learningContextResolver?.(event.brainId, chatTurnId) : undefined;
    const executionContext: ToolExecutionContext | undefined = learning || ["data.learn", "data.fact-check"].includes(invocation.toolId) || chatTurnId || exactCompanionOrigin ||
      invocation.toolId === "brain.weights" && invocation.action === "unlearn"
      ? { actionEventId: event.id, ...(chatTurnId ? { chatTurnId } : {}), ...(event.neuralActionId ? { nativeActionId: event.neuralActionId } : {}),
          ...(bestWorkDeferredEffect ? { bestWorkDeferredEffect } : {}), ...(awaitNativeCandidateReplyCommit ? { awaitNativeCandidateReplyCommit } : {}),
          ...(learning ? { learning } : {}), ...(currentVoiceTranscriptSource ? { currentVoiceTranscriptSource } : {}),
          ...(exactCompanionOrigin ? { originAuthority: exactCompanionOrigin, exactCompanionApproval: exactCompanionOrigin.reviewKind } : {}) } : undefined;
    if (invocation.toolId === "agent.fork" && invocation.action === "start" && invocation.arguments.backend !== "helper" && executionContext)
      registerAgentParentActionContext(this, event, executionContext);
    const execution =
      imagination
        ? await this.tools.execute(invocation, (job) => {
            this.imaginationObserver?.(event, job);
            event.runtimeJobId = job.id;
            event.progress = Math.max(0, Math.min(1, job.progress));
            event.statusLabel = job.label;
            if (
              job.preview &&
              (!event.preview || job.preview.revision > event.preview.revision)
            ) {
              event.preview = job.preview;
            }
            event.updatedAt = job.updatedAt;
            onUpdate(event);
          }, requestId, retainBeforeAudit, executionContext)
        : executionContext
          ? await this.tools.execute(invocation, undefined, requestId, retainBeforeAudit, executionContext)
          : await this.tools.execute(invocation, undefined, requestId, retainBeforeAudit);
    event.execution = execution;
    if (event.cancellationRequested || (event as ActionEvent).state === "stopped") return execution.output;
    event.state = execution.state;
    event.error = execution.error;
    if (execution.recoveredEffectReceipt) event.statusLabel = "Stored completed result · no external action repeated";
    event.updatedAt = execution.finishedAt ?? new Date().toISOString();
    if (["data.learn", "data.fact-check"].includes(invocation.toolId) && execution.state === "complete" &&
        execution.output && typeof execution.output === "object") {
      const output = execution.output as { format?: string; task?: LearningTask };
      const task = (output.format === "omni-learning-task" ? output : output.task) as LearningTask | undefined;
      if (task?.format === "omni-learning-task" && task.brainId === event.brainId) {
        event.runtimeJobId = task.id;
        const key = `${task.brainId}:${task.id}`;
        this.sourceLearningActions.set(key, [...(this.sourceLearningActions.get(key) ?? []), event]);
        this.observeLearningTask(task);
      }
    }
    this.rememberPendingApprovedAction(event, userUtterance);
    if (event.unlearningJob) this.observeNativeUnlearning(event.unlearningJob);
    else if (invocation.toolId === "brain.weights" && invocation.action === "unlearn" && execution.state !== "complete")
      this.nativeUnlearningActions?.delete(`${event.brainId}:${event.id}`);
    return execution.output;
  }

  private ownsMobileReview(brainId: string, turnId: string, event: ActionEvent): boolean {
    const turn = this.activeTurns.get(chatTurnKey(brainId, turnId)), retained = this.mobileReviewSources?.get(event);
    return turn ? !turn.controller.signal.aborted && !turn.steerSuccessor && turn.actions.get(event.id) === event
      : retained?.brainId === brainId && retained.turnId === turnId && !retained.invalidated;
  }

  private ownsIdeReview(brainId: string, turnId: string, event: ActionEvent): boolean {
    const turn = this.activeTurns.get(chatTurnKey(brainId, turnId)), retained = this.ideReviewSources.get(event);
    return turn ? !turn.controller.signal.aborted && !turn.steerSuccessor && turn.actions.get(event.id) === event
      : retained?.brainId === brainId && retained.turnId === turnId && !retained.invalidated;
  }

  private mobilePendingReview(brainId: string, turnId: string, actionEventId: string, ide = false):
    { review: MobileToolReview; token: string; event: ActionEvent; expiresAt: number; reviewKind: CompanionToolApproval["reviewKind"] } | undefined {
    const pending = this.pendingApprovedActions.get(actionEventId);
    const event = pending?.event, execution = event?.execution, action = event?.action;
    if (!event || !(ide ? this.ownsIdeReview(brainId, turnId, event) : this.ownsMobileReview(brainId, turnId, event)) || !pending || !execution || event.brainId !== brainId ||
        (event.chatTurnId !== undefined && event.chatTurnId !== turnId) ||
        event.state !== "approval-required" || execution.state !== "approval-required" ||
        !execution.approvalToken || !Number.isFinite(pending.expiresAt) || pending.expiresAt <= Date.now() ||
        !action || !["tool", "agent", "imagine", "evolve", "learn"].includes(action.kind) ||
        action.toolId !== execution.toolId || action.action !== execution.action) return undefined;
    const delegated = companionOfflinePluginReview(execution.output, execution.toolId, execution.action);
    const connected = companionConnectedReadReview(execution.output, execution.toolId, execution.action, action.arguments);
    const resolved = execution.actionReview?.resolvedInvocation;
    if (delegated && resolved && (resolved.brainId !== brainId || resolved.toolId !== delegated.resolved.toolId ||
        resolved.action !== delegated.resolved.action || !isDeepStrictEqual(resolved.arguments, delegated.resolved.arguments))) return undefined;
    if (connected && resolved && (resolved.brainId !== brainId || resolved.toolId !== execution.toolId ||
        resolved.action !== execution.action || !isDeepStrictEqual(resolved.arguments, action.arguments))) return undefined;
    const advisory = execution.actionReview?.summary;
    if (advisory !== undefined && typeof advisory !== "string") return undefined;
    let detail: string;
    try {
      detail = JSON.stringify({ proposed: { kind: action.kind, toolId: execution.toolId, action: execution.action, arguments: action.arguments },
        ...(resolved ? { resolvedInvocation: resolved } : {}),
        ...(execution.output === undefined ? {} : { approvalDetails: execution.output }),
        ...(delegated ?? connected ?? {}) }, null, 2);
    } catch { return undefined; }
    // The companion displays the complete scrollable disclosure. It never
    // substitutes a truncated subset or requires a desktop-only review kind.
    if (!detail) return undefined;
    const reviewId = createHash("sha256").update(JSON.stringify([brainId, turnId, actionEventId,
      execution.approvalToken, execution.toolId, execution.action, detail, advisory, pending.expiresAt])).digest("hex");
    return { token: execution.approvalToken, event, expiresAt: pending.expiresAt,
      reviewKind: "complete", review: { actionEventId, reviewId,
      toolId: execution.toolId, action: execution.action, argumentDetails: detail,
      ...(advisory ? { advisory } : {}), expiresAt: new Date(pending.expiresAt).toISOString() } };
  }

  mobileActionReview(brainId: string, turnId: string, actionEventId: string): MobileToolReview | undefined {
    return this.mobilePendingReview(brainId, turnId, actionEventId)?.review;
  }

  ideActionReview(brainId: string, turnId: string, actionEventId: string): MobileToolReview | undefined {
    return this.mobilePendingReview(brainId, turnId, actionEventId, true)?.review;
  }

  async resolveMobileActionReview(brainId: string, turnId: string, actionEventId: string, reviewId: string,
    choice: MobileToolReviewChoice, pairing?: HostActionOriginAuthority): Promise<ActionEvent["state"]> {
    return this.resolvePairedActionReview(brainId, turnId, actionEventId, reviewId, choice, pairing, false);
  }

  async resolveIdeActionReview(brainId: string, turnId: string, actionEventId: string, reviewId: string,
    choice: MobileToolReviewChoice, pairing?: HostActionOriginAuthority): Promise<ActionEvent["state"]> {
    return this.resolvePairedActionReview(brainId, turnId, actionEventId, reviewId, choice, pairing, true);
  }

  private async resolvePairedActionReview(brainId: string, turnId: string, actionEventId: string, reviewId: string,
    choice: MobileToolReviewChoice, pairing: HostActionOriginAuthority | undefined, ide: boolean): Promise<ActionEvent["state"]> {
    const pending = this.mobilePendingReview(brainId, turnId, actionEventId, ide);
    if (!pending || pending.review.reviewId !== reviewId || (choice !== "approve" && choice !== "decline"))
      throw new Error("This exact tool review is unavailable, changed, or already answered.");
    if (!pairing) throw new Error("This tool review requires the original companion pairing.");
    pairing.signal.throwIfAborted();
    await pairing.assertCurrent();
    pairing.signal.throwIfAborted();
    if (this.mobilePendingReview(brainId, turnId, actionEventId, ide)?.review.reviewId !== reviewId)
      throw new Error("This exact tool review is unavailable, changed, or already answered.");
    const request = { brainId, actionEventId, approvalToken: pending.token };
    if (choice === "decline") return (await this.declineAction(request)).state;
    const origin: CompanionToolApproval = { revision: pairing.revision, signal: pairing.signal,
      reviewKind: pending.reviewKind, assertCurrent: async () => {
      pairing.signal.throwIfAborted();
      await pairing.assertCurrent();
      if (pending.expiresAt <= Date.now() || pending.event.cancellationRequested ||
          !(ide ? this.ownsIdeReview(brainId, turnId, pending.event) : this.ownsMobileReview(brainId, turnId, pending.event)))
        throw new Error("The originating companion review changed or expired before dispatch.");
    } };
    return (await this.approveAction(request, origin)).actionEvent.state;
  }

  /** Explicit user denial consumes only this proposal's live one-use grant. */
  async declineAction(request: ApprovedChatActionRequest): Promise<ActionEvent> {
    this.prunePendingApprovedActions();
    const pending = this.pendingApprovedActions.get(request.actionEventId);
    if (!pending || pending.event.brainId !== request.brainId || pending.expiresAt < Date.now() ||
        pending.event.state !== "approval-required" || pending.event.execution?.approvalToken !== request.approvalToken) {
      throw new Error("This action's approval is unavailable or expired.");
    }
    this.forgetPendingApprovedAction(request.actionEventId);
    this.tools.invalidateApproval?.(request.brainId, request.approvalToken);
    const event = pending.event;
    event.state = "stopped";
    event.statusLabel = "Declined by you · no new action dispatched";
    event.updatedAt = new Date().toISOString();
    const turn = [...(this.activeTurns?.values() ?? [])].find(candidate => candidate.actions.get(event.id) === event);
    await this.settleLiveActionWithoutResult(turn, event);
    this.bestWorkDeferredEffects?.get(event)?.finish();
    await this.service.recordConversationActions?.(request.brainId, [event]);
    this.publish(event);
    return structuredClone(event);
  }

  async approveAction(
    request: ApprovedChatActionRequest,
    exactCompanionOrigin?: CompanionToolApproval
  ): Promise<ApprovedChatActionResult> {
    this.prunePendingApprovedActions();
    const pending = this.pendingApprovedActions.get(request.actionEventId);
    if (!pending || pending.event.brainId !== request.brainId) {
      throw new Error("The approved chat action is unavailable or expired.");
    }
    const pendingExecution = pending.event.execution;
    if (
      pending.event.state !== "approval-required" ||
      pendingExecution?.approvalToken !== request.approvalToken ||
      pending.expiresAt < Date.now()
    ) {
      throw new Error("The approved chat action token is invalid or expired.");
    }

    // Claim the visible action before awaiting so double-clicks and replayed
    // IPC requests cannot execute or learn it twice.
    this.forgetPendingApprovedAction(request.actionEventId);
    const event = pending.event;
    const selected = this.bestWorkDeferredEffects?.get(event);
    const owner = selected ? this.activeTurns.get(chatTurnKey(event.brainId, selected.permit.turnId)) : undefined;
    let acknowledgeApprovedAttempt: (() => void) | undefined;
    if (selected) selected.approvedAttemptSettled = new Promise<void>(resolve => { acknowledgeApprovedAttempt = resolve; });
    let output: unknown;
    try {
      try {
        output = await this.executeAction(
          event,
          (value) => owner ? this.publishAction(owner, value) : this.publish(value),
          selected?.permit.turnId ?? event.id,
          request.approvalToken,
          pending.userUtterance,
          undefined,
          exactCompanionOrigin
        );
      } catch (error) {
        if (selected && isBestWorkDeferredAgent(event.action) && error instanceof AgentParentOutputPending) {
          // The Ask was consumed, but the action isn't terminal. Reporting it
          // as failed would settle the saved decoder cursor without its real
          // result. Hand the same retained owner back to the waiting turn.
          selected.outputPending = error;
          if (event.execution?.state === "approval-required") event.execution = undefined;
          event.state = "running";
          event.statusLabel = "Selected result retained · copy needs recovery";
          event.updatedAt = new Date().toISOString();
          this.publishAction(owner, event);
          throw error;
        }
        event.state = owner?.controller.signal.aborted ? "stopped" : "failed";
        event.error = error instanceof Error ? error.message : String(error);
        event.updatedAt = new Date().toISOString();
      }

      if (selected) {
        // The parent still owns an exact, pre-result decoder cursor. Preserve
        // the real receipt but defer action-result learning until chat commit.
        await this.offerLiveToolObservation(owner, event, output);
        await this.settleLiveActionWithoutResult(owner, event);
        this.publishAction(owner, event);
        return { actionEvent: event, learned: false };
      }
    } finally {
      acknowledgeApprovedAttempt?.();
      if (selected && event.state !== "approval-required") selected.finish();
    }

    let brain: ChatResult["brain"] | undefined;
    let learned = false;
    let learningError: string | undefined;
    if (event.state === "failed" || event.state === "stopped") {
      const owner = [...(this.activeTurns?.values() ?? [])].find(candidate => candidate.actions.get(event.id) === event);
      await this.settleLiveActionWithoutResult(owner, event);
    }
    if (event.state === "complete") {
      if (isNativeUnlearningAction(event.action)) {
        this.publish(event);
        return { actionEvent: event, learned: false };
      }
      const turn = [...this.activeTurns.values()].find((candidate) => candidate.brainId === event.brainId && candidate.actions.has(event.id));
      // The exact approved execution owns its result/learning. The earlier
      // approval-required memo outcome must not later learn undefined output
      // or duplicate this independently confirmed receipt.
      turn?.approvalLearningActions.add(event.id);
      await this.offerLiveToolObservation(turn, event, output);
      if (await this.retainCompletedEvidence(event, output, pending.userUtterance, turn?.turnId)) {
        this.publish(event);
        return { actionEvent: event, learned: false };
      }
      if (this.service.queueCompletedActionEvidence) {
        this.publish(event);
        return { actionEvent: event, learned: false, learningError: event.error };
      }
      event.statusLabel = "Action complete · integrating result";
      event.updatedAt = new Date().toISOString();
      this.publish(event);
      try {
        await this.learnConfirmedToolRoute(event, pending.userUtterance);
      } catch (error) {
        learningError = `Tool-route learning: ${error instanceof Error ? error.message : String(error)}`;
      }
      try {
        if (!this.service.learnStructuredExperience) {
          throw new Error("Structured action-result learning is unavailable.");
        }
        const result = await this.service.learnStructuredExperience(request.brainId, {
          content: serializableToolExperience(event.action, output),
          name: `Chat ${canonicalSystemToolId(event.action.toolId) ?? event.action.kind} result`,
          sourceLabel: "chat visible approved action evidence",
          license: "Locally observed tool result"
        });
        brain = result.brain;
        learned = true;
        event.statusLabel = learningError
          ? "Action complete · result learned; route learning pending"
          : "Action complete · result learned";
        event.error = learningError;
      } catch (error) {
        const resultError = error instanceof Error ? error.message : String(error);
        learningError = learningError ? `${learningError}; result: ${resultError}` : resultError;
        event.error = `Action completed, but its result could not enter neural learning: ${learningError}`;
        event.statusLabel = "Action complete · result learning failed";
      }
      event.updatedAt = new Date().toISOString();
    }

    await this.service.recordConversationActions?.(request.brainId, [event]);
    this.publish(event);
    return {
      actionEvent: JSON.parse(JSON.stringify(event)) as ActionEvent,
      learned,
      ...(brain ? { brain } : {}),
      ...(learningError ? { learningError } : {})
    };
  }

  async sendMobileTurn(brainId: string, input: string, signal: AbortSignal, turnId: string, admit: () => Promise<void>,
    continuation?: import("../shared/instanceLifecycleApi").InstanceResumeAttachment, metadata?: ChatTurnMetadata): Promise<ChatResult> {
    let previous: ActiveTurn | undefined;
    if (metadata?.kind === "steer") {
      previous = this.activeTurns.get(chatTurnKey(brainId, metadata.replacesTurnId));
      if (!previous?.mobileReviewScope || previous.neuralEnded || previous.outputClosed || previous.steerSuccessor ||
          previous.controller.signal.aborted || this.mobileSteerReservations.has(previous))
        throw new Error("The phone's original reply is no longer available to steer.");
      this.mobileSteerReservations.add(previous);
    }
    try {
      return await this.send(brainId, input, signal, turnId, metadata, continuation, undefined, undefined, undefined, admit);
    } finally {
      if (previous) this.mobileSteerReservations.delete(previous);
    }
  }

  /** Trusted Main dispatch only. The IDE never owns the caller abort signal. */
  async sendIdeTurn(brainId: string, input: string, turnId: string, replacesTurnId?: string): Promise<ChatResult> {
    if (!replacesTurnId) return this.send(brainId, input, undefined, turnId, undefined, undefined, undefined, undefined, undefined, undefined, "ide");
    const previous = this.activeTurns.get(chatTurnKey(brainId, replacesTurnId));
    if (!previous?.neuralCallStarted || previous.neuralEnded || previous.outputClosed || previous.steerSuccessor ||
        previous.controller.signal.aborted || this.mobileSteerReservations.has(previous))
      throw new Error("The original reply is no longer available to steer.");
    this.mobileSteerReservations.add(previous);
    try {
      const metadata: ChatTurnMetadata = { kind: "steer", source: "human", replacesTurnId, createdAt: new Date().toISOString() };
      return await this.send(brainId, input, undefined, turnId, metadata, undefined, undefined, undefined, undefined, undefined, "ide");
    } finally {
      this.mobileSteerReservations.delete(previous);
    }
  }

  async send(
    brainId: string,
    input: string,
    signal?: AbortSignal,
    requestedTurnId?: string,
    turnMetadata?: ChatTurnMetadata,
    continuation?: import("../shared/instanceLifecycleApi").InstanceResumeAttachment,
    appInput?: NativeAppChatInput,
    nativeAudioInput?: NativeAudioInput,
    scheduledWake?: ChatScheduledWake,
    /** Main-owned mobile socket handoff, after this Controller owns the turn. */
    admitMobileAttachment?: () => Promise<void>,
    /** Main-only marker; not accepted from renderer turn metadata. */
    hostInitiated?: "ide"
  ): Promise<ChatResult> {
    const turnId = requestedTurnId?.trim() || randomUUID();
    if (scheduledWake && (turnId !== `scheduled-${scheduledWake.occurrenceId}` ||
        !/^[a-f0-9]{64}$/.test(scheduledWake.occurrenceId) || !scheduledWake.scheduleId || /[\0\r\n]/.test(scheduledWake.scheduleId) ||
        scheduledWake.selfWaitId !== undefined && (!scheduledWake.selfWaitId || /[\0\r\n]/.test(scheduledWake.selfWaitId))))
      throw new Error("A scheduled chat needs its actual saved occurrence and turn identity.");
    const turnKey = chatTurnKey(brainId, turnId);
    this.prunePreCancelledTurns();
    const preCancelled = this.preCancelledTurns.get(turnKey);
    if (preCancelled?.brainId === brainId) {
      this.preCancelledTurns.delete(turnKey);
      throw new DOMException("This chat turn was cancelled before it started.", "AbortError");
    }
    if (this.activeTurns.has(turnKey)) {
      throw new Error("This chat turn is already active.");
    }
    const steerPredecessor = turnMetadata?.kind === "steer"
      ? this.activeTurns.get(chatTurnKey(brainId, turnMetadata.replacesTurnId))
      : undefined;
    const warmHandoffPredecessor =
      steerPredecessor?.brainId === brainId ? steerPredecessor : undefined;
    const strictRemoteSteer = (admitMobileAttachment !== undefined || hostInitiated === "ide") && turnMetadata?.kind === "steer";
    if (strictRemoteSteer && !warmHandoffPredecessor)
      throw new Error("The original reply is no longer available to steer.");
    this.service.requireInstanceLoaded?.(brainId, continuation?.frontier.turnId ?? warmHandoffPredecessor?.turnId);
    const submittedInput = input;
    let directionTracker: SteerDirectionTracker | undefined;
    if (turnMetadata?.kind === "steer" && !nativeAudioInput) input = cleanChatInput(input);
    const controller = new AbortController();
    let resolveSettled!: () => void;
    const settled = new Promise<void>((resolve) => {
      resolveSettled = resolve;
    });
    let resolveNeuralBoundary!: () => void;
    const neuralBoundary = new Promise<void>((resolve) => { resolveNeuralBoundary = resolve; });
    const turn: ActiveTurn = {
      brainId,
      turnId,
      controller,
      nextSequence: continuation ? continuation.frontier.lastStreamSequence + 1 : 0,
      turnMetadata,
      ideReviewScope: { brainId, turnId, invalidated: false },
      ...(hostInitiated ? { hostInitiated } : {}),
      runtimePhase: "pending",
      settled,
      resolveSettled,
      actions: new Map(), neuralBoundary, resolveNeuralBoundary,
      neuralCallStarted: false, neuralEnded: false, effectDispatchClosed: false, agentOutputRetained: false, input, ...(nativeAudioInput ? { nativeAudioInput } : {}),
      observationOffers: new Set(), approvalLearningActions: new Set(),
      ...(scheduledWake ? { scheduledWake: Object.freeze({ ...scheduledWake }) } : {})
    };
    const abortFromCaller = (): void => controller.abort();
    signal?.addEventListener("abort", abortFromCaller, { once: true });
    if (signal?.aborted) controller.abort();
    // Publish ownership synchronously, before attachment/history IO can yield.
    // A newer Steer must find this pending predecessor, and Stop must own its
    // actual controller rather than missing it until dispatch preparation ends.
    this.activeTurns.set(turnKey, turn);
    const seen = new Set<string>((continuation?.priorActions ?? []).map(action =>
      neuralActionCorrelation(action.actionId) ? `native-action:${action.actionId}` : actionFingerprint(action)));
    const events: ActionEvent[] = [];
    const workerActions = new Map<string, ActionEvent>();
    const reviewedProposals = new WeakMap<StructuredAction, ActionEvent>();
    const activePonderEpisodes = new Set<string>();
    const finishedPonderEpisodes = new Map<string, string>();
    // Incremental UTF-8 digest plus UTF-16 display offset: no copied plaintext
    // per action and no inference from token indexes or private self-reports.
    const publicReplyAnchors = new PublicReplyAnchors(turnId, continuation?.publishedText);
    const ponderReports = new Map<string, PonderReportAccumulator>();
    const previewRevisions = new Map<string, number>();
    const executions: Array<() => Promise<ActionOutcome>> = [];
    const startedExecutions = new Set<() => Promise<ActionOutcome>>();
    let latestImagination: ActionEvent | undefined;
    let retainedReplyAfterPressure = false;
    const awaitOutputRecovery = async (error: unknown, result?: ChatResult): Promise<ChatOutputPendingContinuation | undefined> => {
      const cap = this.service.pendingChatOutputDisposition?.(error, brainId, turnId) ??
        (result && this.service.holdChatOutputForPresentation?.(result, error));
      if (!cap) return undefined;
      cap.require();
      if (cap.brainId !== brainId || cap.turnId !== turnId) throw new Error("Retained reply recovery changed its original Controller invocation.");
      this.closeInlineApprovalExpiries(turn);
      retainedReplyAfterPressure = true;
      this.publishStream(turn, { type: "chat-output-recovery", state: "held",
        notice: "Reply retained · increase allocated RAM to finish saving or delivery. Stop does not delete the original reply." });
      // This exact generated source survives Stop/caller detach. A stopped
      // tool signal must not erase the invocation/action memoization or turn a
      // later budget review into another input admission/generation.
      await cap.waitForRecovery(); cap.require();
      this.publishStream(turn, { type: "chat-output-recovery", state: "resuming", notice: "Finishing the retained reply · no new generation." });
      return cap;
    };

    const updateAction = (event: ActionEvent): void => {
      this.publishAction(turn, event);
      if (
        event.preview &&
        event.preview.revision > (previewRevisions.get(event.id) ?? -1)
      ) {
        previewRevisions.set(event.id, event.preview.revision);
        this.publishStream(turn, {
          type: "modality-preview",
          actionId: event.id,
          preview: event.preview
        });
      }
    };
    const deferredExecutions = new Map<string, { event: ActionEvent; execute(): Promise<ActionOutcome> }>();
    const queueAction = (
      action: StructuredAction,
      workerActionId?: string,
      operationalPonder = false,
      measureReplyPrefix = false,
      retainedDisposition?: Readonly<{ state: "review" | "withdrawn"; reason: string }>
    ): ActionEvent | undefined => {
      if (retainedDisposition) {
        const prior = reviewedProposals.get(action); if (prior) return prior;
        const event = eventFor(brainId, action);
        event.chatTurnId = turn.turnId;
        event.state = retainedDisposition.state === "withdrawn" ? "stopped" : "proposed";
        event.statusLabel = retainedDisposition.state === "withdrawn" ? "Stopped before dispatch · reply retained" : "Review required · original action identity unavailable";
        event.error = retainedDisposition.reason;
        reviewedProposals.set(action, event); events.push(event);
        this.actionChatTurns.set(event, turn.turnId); turn.actions.set(event.id, event);
        // Private source disposition is not a ToolExecutor Ask token or effect
        // permission. Each original proposal remains visible, without operand
        // deduplication erasing distinct entries whose native identity is lost.
        this.publishAction(turn, event); return event;
      }
      workerActionId ??= action.actionId;
      if (workerActionId && workerActions.has(workerActionId)) {
        const existing = workerActions.get(workerActionId)!;
        if (actionFingerprint(existing.action) !== actionFingerprint(action)) throw new Error("Native action identity changed its original operands.");
        return existing;
      }
      const fingerprint = neuralActionCorrelation(workerActionId)
        ? `native-action:${workerActionId}` : actionFingerprint(action);
      if (seen.has(fingerprint)) {
        return workerActionId ? workerActions.get(workerActionId) : undefined;
      }
      let parentPonder: ActionEvent | undefined;
      if (action.parentPonderActionId !== undefined) {
        parentPonder = workerActions.get(action.parentPonderActionId);
        if (action.source !== "brain" || action.kind === "ponder" || !neuralActionCorrelation(workerActionId) ||
            !activePonderEpisodes.has(action.parentPonderActionId) || !parentPonder ||
            parentPonder.brainId !== brainId || parentPonder.chatTurnId !== turnId ||
            parentPonder.action.kind !== "ponder" || parentPonder.action.source !== "brain" || parentPonder.state !== "running")
          throw new Error("Native child action has no active same-turn Ponder invocation.");
      }
      seen.add(fingerprint);
      const event = eventFor(
        brainId,
        action,
        neuralActionCorrelation(workerActionId)
      );
      event.chatTurnId = turn.turnId;
      if (parentPonder) event.parentPonderActionEventId = parentPonder.id;
      if (measureReplyPrefix) publicReplyAnchors.measure(event);
      events.push(event);
      this.actionChatTurns.set(event, turn.turnId);
      turn.actions.set(event.id, event);
      if (action.kind === "imagine" || action.toolId === "modality.imagine") this.imaginationObserver?.(event);
      if (workerActionId) workerActions.set(workerActionId, event);
      if (action.kind === "imagine") latestImagination = event;
      this.publishAction(turn, event);
      if (operationalPonder) return event;
      const perform = async (): Promise<ActionOutcome> => {
        // An inline cancellation must not be restarted as the later trusted
        // host action after the containing text turn commits.
        if (event.cancellationRequested || event.state === "stopped") return { event };
        if (turn.selfWait) {
          event.statusLabel = "Not dispatched while waiting";
          this.publishAction(turn, event);
          return { event };
        }
        let output: unknown;
        try {
          controller.signal.throwIfAborted();
          output = await this.executeAction(
            event,
            updateAction,
            turn.turnId,
            undefined,
            input
          );
        } catch (error) {
          if (error instanceof AgentParentOutputPending && isBestWorkDeferredAgent(event.action)) throw error;
          if (!event.cancellationRequested && (event as ActionEvent).state !== "stopped") {
            event.state = controller.signal.aborted ? "stopped" : "failed";
            event.error = error instanceof Error ? error.message : String(error);
            event.updatedAt = new Date().toISOString();
          }
        }
        const awaitingApproval = (event as ActionEvent).state === "approval-required";
        const approval = awaitingApproval ? this.pendingApprovedActions.get(event.id) : undefined;
        const retained = isBestWorkDeferredAgent(event.action) ? Promise.resolve(false) :
          this.retainCompletedEvidence(event, output, input, turn.turnId);
        await this.offerLiveToolObservation(turn, event, output);
        if (!approval?.inlineExpirySettled) await this.settleLiveActionWithoutResult(turn, event);
        await retained;
        // The timer can retire this exact Ask while unrelated evidence
        // checks await IO. The stopped update and no-result send are its own.
        if (!approval?.inlineExpirySettled) this.publishAction(turn, event);
        // The actual terminal Event owns a checkpoint batch's result.
        // Do not keep a second body in the memoized execution on Stop.
        return isBestWorkDeferredAgent(event.action) && event.action.action === "start"
          ? { event, awaitingApproval } : { event, output, awaitingApproval };
      };
      let execution: Promise<ActionOutcome> | undefined;
      const execute = (): Promise<ActionOutcome> => {
        startedExecutions.add(execute);
        return execution ??= perform();
      };
      executions.push(execute);
      // External tool execution uses the trusted tool executor's grants and
      // durable pre-effect intent gate. Native brain mutations remain queued
      // on its write boundary; action-result learning below waits for commit.
      // Imagination retains its worker-owned progressive preview lifecycle.
      if (workerActionId && isBestWorkDeferredAgent(action)) deferredExecutions.set(workerActionId, { event, execute });
      else if (!turn.selfWait && workerActionId && liveNeuralObservationAction(action)) void execute();
      return event;
    };
    const runBestWorkEffect = async (permit: BestWorkDeferredEffect): Promise<void> => {
      requireBestWorkDeferredEffect(permit);
      if (permit.brainId !== brainId || permit.turnId !== turnId || permit.inheritedExecutionId !== continuation?.inheritedExecutionId ||
          turn.steerSuccessor || turn.effectDispatchClosed || turn.selfWait) throw new Error("Best Work action does not own this live reply.");
      const selected = deferredExecutions.get(permit.actionId), event = selected?.event;
      if (!selected && continuation) {
        const previous = continuation.priorActions.find(action => action.actionId === permit.actionId);
        if (!previous || !isBestWorkDeferredAgent(previous) || !this.service.recoverCompletedNativeEffect || !this.service.observeChatActionResult) {
          throw new Error("The original selected self-fork action is not attached. It was not sent again.");
        }
        // The saved proposal is not authorization. Only a sealed old terminal
        // receipt may wake this cursor when its original controller is gone.
        const recovered = await this.service.recoverCompletedNativeEffect({ brainId, toolId: previous.toolId, action: previous.action,
          arguments: bestWorkDeferredAgentArguments(previous) }, { turnId, neuralActionId: permit.actionId });
        const provenance = recovered?.recoveredEffectReceipt;
        if (!actualTerminalToolOutcome(recovered) || provenance?.originalBrainId !== brainId || !provenance.originalActionEventId)
          throw new Error("The selected self-fork still awaits its original terminal receipt. It was not sent again.");
        requireBestWorkDeferredEffect(permit);
        const replayed: ActionEvent = { id: provenance.originalActionEventId, brainId, chatTurnId: turnId,
          neuralActionId: permit.actionId, action: previous, state: recovered.state as "complete" | "failed",
          createdAt: recovered.startedAt, updatedAt: recovered.finishedAt!, execution: recovered };
        const observation = await this.service.observeChatActionResult(brainId, turnId, replayed, recovered.output);
        if (!observation || !observation.accepted && observation.reason !== "supported-turn-suspended")
          throw new Error("The original self-fork receipt could not enter its saved reply. It was not sent again.");
        return;
      }
      if (!selected || !event || turn.actions.get(event.id) !== event ||
          event.state !== "proposed" || this.bestWorkDeferredEffects.has(event))
        throw new Error("The original selected self-fork action is not attached. It was not sent again.");
      controller.signal.throwIfAborted();
      let finish!: () => void;
      const completed = new Promise<void>(resolve => { finish = resolve; });
      const handoff: SelectedBestWorkHandoff = { permit, finish };
      this.bestWorkDeferredEffects.set(event, handoff);
      const requireAdmittedResult = (): void => {
        if (handoff.outputPending) throw handoff.outputPending;
        if (!controller.signal.aborted && !event.cancellationRequested && actualTerminalToolOutcome(event.execution) &&
            handoff.admittedExecutionId !== event.execution.id)
          throw new Error("The selected action's exact result was not admitted. Its checkpoint remains retained; the action was not dispatched again.");
      };
      try {
        const outcome = await selected.execute();
        if (!outcome.awaitingApproval) { requireAdmittedResult(); return; }
        const approval = this.pendingApprovedActions.get(event.id);
        let timer: ReturnType<typeof setTimeout> | undefined;
        let cancel!: () => void;
        const stopped = new Promise<never>((_, reject) => {
          cancel = () => reject(controller.signal.reason ?? new DOMException("Stopped", "AbortError"));
          controller.signal.addEventListener("abort", cancel, { once: true });
        });
        try {
          controller.signal.throwIfAborted();
          const approvalState = await Promise.race([completed.then(() => "settled" as const), stopped, new Promise<"expired">(resolve => {
            timer = setTimeout(() => resolve("expired"), Math.max(0, (approval?.expiresAt ?? Date.now()) - Date.now()));
          })]);
          if (approvalState === "expired" && (event as ActionEvent).state !== "approval-required") {
            // Approval/decline may already have changed the card while its
            // genuine receipt is still being retained. Never resume early.
            await Promise.race([completed, stopped]);
          } else if (approvalState === "expired") {
            this.pendingApprovedActions.delete(event.id);
            if (event.execution?.approvalToken) this.tools.invalidateApproval?.(brainId, event.execution.approvalToken);
            event.state = "stopped";
            event.statusLabel = "Approval expired · no self-fork dispatched";
            event.updatedAt = new Date().toISOString();
            await this.settleLiveActionWithoutResult(turn, event);
            this.publishAction(turn, event);
          }
        } finally { if (timer !== undefined) clearTimeout(timer); controller.signal.removeEventListener("abort", cancel); }
        requireAdmittedResult();
      } catch (error) {
        // Stop withdraws future work through the same turn ID. It must not
        // retire the original permit/cursor while a claimed Ask attempt is
        // still draining its already-issued effect or terminal receipt.
        if (controller.signal.aborted) await handoff.approvedAttemptSettled;
        throw handoff.outputPending ?? error;
      } finally { this.bestWorkDeferredEffects.delete(event); }
    };
    const consumePonderEpisode = (frame: NativePonderEpisodeFrame): void => {
      if (frame.action.source !== "brain" || frame.action.kind !== "ponder" ||
          neuralActionCorrelation(frame.actionId) !== frame.actionId || frame.action.actionId !== frame.actionId ||
          frame.action.parentPonderActionId !== undefined)
        throw new Error("Ponder episode has no native selected owner.");
      const existing = workerActions.get(frame.actionId);
      if (frame.state === "started") {
        if (finishedPonderEpisodes.has(frame.actionId) || (activePonderEpisodes.size && !activePonderEpisodes.has(frame.actionId)))
          throw new Error("Ponder episode overlaps or reopens a completed invocation.");
        if (existing) {
          if (!activePonderEpisodes.has(frame.actionId) || existing.action.kind !== "ponder" ||
              existing.chatTurnId !== turnId || existing.brainId !== brainId)
            throw new Error("Ponder start reuses another action owner.");
          return;
        }
        const event = queueAction(frame.action, frame.actionId, true, true);
        if (!event) throw new Error("Ponder start lost its unique action identity.");
        activePonderEpisodes.add(frame.actionId);
        event.state = "running"; event.statusLabel = "Pondering"; event.updatedAt = new Date().toISOString();
        this.publishAction(turn, event);
        return;
      }
      const measured = measuredPonderTrace(frame.action);
      const digest = createHash("sha256").update(JSON.stringify(frame.action)).digest("hex");
      if (finishedPonderEpisodes.get(frame.actionId) === digest) return;
      if (!measured || !existing || !activePonderEpisodes.has(frame.actionId) || existing.action.kind !== "ponder" ||
          existing.chatTurnId !== turnId || existing.brainId !== brainId ||
          existing.action.selectionPhase !== frame.action.selectionPhase || existing.action.selectionStep !== frame.action.selectionStep)
        throw new Error("Ponder completion has no matching measured active invocation.");
      existing.action = frame.action;
      existing.state = measured.completed === true ? "complete" : measured.stop_reason === "failed" ? "failed" : "stopped";
      existing.statusLabel = existing.state === "complete" ? "Ponder complete" : existing.state === "failed" ? "Ponder failed" : "Ponder stopped";
      existing.updatedAt = new Date().toISOString();
      activePonderEpisodes.delete(frame.actionId); finishedPonderEpisodes.set(frame.actionId, digest);
      this.publishAction(turn, existing);
    };
    const discardUnboundReplyAnchors = (): void => {
      for (const event of events) {
        if (event.replyAnchor && !event.replyAnchor.messageId) delete event.replyAnchor;
      }
    };
    const recordActions = async (): Promise<void> => {
      discardUnboundReplyAnchors();
      await this.service.recordConversationActions?.(brainId, events);
    };
    const bindReplyAnchors = (result: ChatResult): void => {
      const before = new Map(events.map(event => [event, JSON.stringify([event.replyAnchor, event.updatedAt])]));
      publicReplyAnchors.bind(events, result.brainMessage, result.publicTextBinding);
      for (const event of events) {
        if (before.get(event) !== JSON.stringify([event.replyAnchor, event.updatedAt])) this.publishAction(turn, event);
      }
    };
    const reportValue = (value: PonderReportAccumulator, state: "complete" | "partial", textSha256?: string): PonderSelfReport =>
      validatePonderSelfReport({ format: "omni-ponder-self-report", version: 1, id: value.reportId,
        actionId: value.actionId, phase: value.phase, text: value.chunks.join(""), state, emittedBytes: value.bytes,
        ...(textSha256 ? { textSha256 } : {}), modelEmitted: true, selfReportNotChainOfThought: true,
        hiddenPromptUsed: false, inferenceCompletedBeforePublication: true },
      text => createHash("sha256").update(text).digest("hex"));
    const retainPonderReport = (report: PonderSelfReport): void => {
      const action = workerActions.get(report.actionId);
      if (!action || action.action.kind !== "ponder") throw new Error("Ponder self-report lost its visible Ponder action owner.");
      action.action.arguments = { ...action.action.arguments, ponderSelfReport: report };
      action.updatedAt = new Date().toISOString();
    };
    const consumePonderReport = (frame: PonderSelfReportDelta): void => {
      const action = workerActions.get(frame.actionId);
      if (!action || action.action.kind !== "ponder") throw new Error("Ponder self-report arrived before its visible Ponder action.");
      let report = ponderReports.get(frame.reportId);
      if (!report) {
        if (frame.chunkIndex !== 0 || frame.byteOffset !== 0) throw new Error("Ponder self-report did not begin at its first byte.");
        if ([...ponderReports.values()].some(value => value.actionId === frame.actionId))
          throw new Error("A visible Ponder action emitted more than one self-report.");
        report = { reportId: frame.reportId, actionId: frame.actionId, phase: frame.phase,
          nextChunk: 0, bytes: 0, chunks: [], complete: false };
        ponderReports.set(frame.reportId, report);
      }
      if (report.complete || report.actionId !== frame.actionId || report.phase !== frame.phase ||
          report.nextChunk !== frame.chunkIndex || report.bytes !== frame.byteOffset)
        throw new Error("Ponder self-report publication order changed.");
      report.chunks.push(frame.delta); report.bytes += Buffer.byteLength(frame.delta); report.nextChunk += 1;
      this.publishStream(turn, { type: "chat-ponder-self-report", report: frame });
      if (frame.publicationComplete) {
        if (frame.totalBytes !== report.bytes || frame.textSha256 !== createHash("sha256").update(report.chunks.join("")).digest("hex"))
          throw new Error("Completed Ponder self-report differs from its published bytes.");
        report.complete = true; retainPonderReport(reportValue(report, "complete", frame.textSha256));
        this.publishAction(turn, action);
      }
    };
    const retainPartialPonderReports = (): void => {
      for (const report of ponderReports.values()) {
        if (report.complete || report.bytes < 1) continue;
        retainPonderReport(reportValue(report, "partial"));
        const action = workerActions.get(report.actionId);
        if (action) this.publishAction(turn, action);
      }
      for (const action of workerActions.values()) {
        const value = action.action.arguments.ponderSelfReport;
        if (action.action.kind !== "ponder" || !value || typeof value !== "object" || Array.isArray(value) ||
            (value as Record<string, unknown>).state !== "publishing" ||
            [...ponderReports.values()].some(report => report.actionId === action.neuralActionId)) continue;
        const { ponderSelfReport: _publishing, ...remainingArguments } = action.action.arguments;
        action.action.arguments = remainingArguments; action.updatedAt = new Date().toISOString();
      }
    };
    const consumeNeuralStream = (neural: NeuralChatStreamEvent): void => {
      if (neural.type === "runtime-activity") {
        if (neural.state === "queued" && neural.queue) {
          turn.runtimePhase = "queued";
          turn.queue = neural.queue;
          this.publishStream(turn, {
            type: "chat-state",
            state: "queued",
            queue: neural.queue
          });
        } else if (neural.state === "running") {
          const wasQueued = turn.runtimePhase === "queued";
          turn.runtimePhase = "running";
          turn.queue = undefined;
          if (wasQueued) {
            this.publishStream(turn, { type: "chat-state", state: "started", ...(turn.scheduledWake ? { scheduledWake: turn.scheduledWake } : {}) });
          }
        } else if (
          (neural.state === "cancelled" || neural.state === "failed") &&
          neural.cancellation
        ) {
          turn.runtimeCancellation = neural.cancellation;
          turn.runtimeCancellationFailed = neural.state === "failed";
        }
        return;
      }
      if (neural.type === "chat-input-accepted") {
        const accepted = receivedChatInputFromStream(neural, { turnId: turn.turnId, input: turn.input,
          ...(appInput ? { inputProvenance: appInput.provenance } : {}), ...(nativeAudioInput ? { nativeAudioInput } : {}) });
        // These IDs were resolved/enriched by the main service, not the renderer
        // or a worker-provided pathname. Preserve inherited original handles.
        const attachmentIds = neural.humanMessage.taskAttachmentIds;
        if (attachmentIds?.length) {
          if (new Set(attachmentIds).size !== attachmentIds.length || attachmentIds.some(id => !/^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$/.test(id))) throw new Error("Accepted task attachment identities are invalid.");
          accepted.inputReceipt.taskAttachmentIds = [...attachmentIds];
          accepted.humanMessage.taskAttachmentIds = [...attachmentIds];
          accepted.humanMessage.inputReceipt = accepted.inputReceipt;
        }
        turn.inputAccepted = accepted.inputReceipt;
        directionTracker?.received(accepted.inputReceipt, accepted.humanMessage);
        this.publishStream(turn, { type: "chat-input-accepted", ...accepted });
        return; // durable input stays valid even when its reply was just cancelled
      }
      // A cooperative Stop still delivers the measured finally frame. This
      // cannot authorize another action, even after output ownership closes.
      if (neural.type === "chat-ponder-episode") {
        if (neural.state === "finished" || !controller.signal.aborted) consumePonderEpisode(neural);
        return;
      }
      if (controller.signal.aborted) return;
      if (neural.type === "chat-context") {
        if (!turn.outputClosed) this.publishStream(turn, { type: "chat-context", context: neural.context });
        return;
      }
      if (neural.type === "chat-cognition") {
        if (!turn.outputClosed) this.publishStream(turn, { type: "chat-cognition", progress: neural.progress });
        return;
      }
      if (neural.type === "chat-ponder-self-report") {
        if (!turn.outputClosed) consumePonderReport(neural.report);
        return;
      }
      if (neural.type === "chat-token") {
        publicReplyAnchors.append(neural.delta);
        let event: object | undefined;
        try {
          // Keep the original receiver lookup ahead of the token field reads.
          this.publishStream(turn, markOwnedTokenEvent(event = { type: "chat-token" as const, delta: neural.delta,
            ...(neural.outputTokens !== undefined ? { outputTokens: neural.outputTokens } : {}),
            ...(neural.outputElapsedMs !== undefined ? { outputElapsedMs: neural.outputElapsedMs } : {}),
            ...(neural.tokensPerSecond !== undefined ? { tokensPerSecond: neural.tokensPerSecond } : {}) }));
        } finally { if (event) claimTokenEvent(event); }
        return;
      }
      if (neural.type === "chat-phase") {
        turn.outputClosed = true;
        this.closeInlineApprovalExpiries(turn);
        this.publishStream(turn, {
          type: "chat-phase",
          phase: neural.phase,
          replyComplete: neural.replyComplete,
          turnCommitted: neural.turnCommitted,
          learning: neural.learning,
          saving: neural.saving
        });
        return;
      }
      if (neural.type === "chat-action") {
        queueAction(neural.action, neural.actionId, false, true);
        return;
      }
      if (neural.type === "inline-imagination-started") {
        const action = workerActions.get(neural.actionId);
        if (action) {
          action.inlineGenerationOwned = true;
          action.state = "running";
          action.statusLabel = "Preparing inline artifact";
          action.updatedAt = new Date().toISOString();
          this.publishAction(turn, action);
        }
        return;
      }
      const action =
        (neural.actionId ? workerActions.get(neural.actionId) : undefined) ??
        latestImagination;
      if (!action) return;
      if (action.cancellationRequested || action.state === "stopped") return;
      if (action.preview && neural.preview.revision <= action.preview.revision) return;
      action.preview = neural.preview;
      if (neural.preview.progress !== undefined) {
        action.progress = neural.preview.progress;
      }
      if (neural.preview.statusLabel) {
        action.statusLabel = neural.preview.statusLabel;
      }
      // Auto/Full inline imagination is already decoding in the worker when
      // it publishes a preview. The trusted tool claim remains deferred until
      // the neural turn commits, but the visible state should still reflect
      // that real worker-side activity.
      if (action.state === "proposed") action.state = "running";
      action.updatedAt = new Date().toISOString();
      updateAction(action);
    };

    try {
      if (admitMobileAttachment) controller.signal.throwIfAborted();
      if (turnMetadata?.attachmentIds?.length) {
        if (!this.service.bindTaskAttachments) throw new Error("Task attachments are unavailable in this runtime.");
        await this.service.bindTaskAttachments(brainId, turnId, turnMetadata.attachmentIds);
      }
      if (admitMobileAttachment) {
        await admitMobileAttachment();
        turn.mobileReviewScope = { brainId, turnId, invalidated: false };
      }
      controller.signal.throwIfAborted();
      directionTracker = await this.steerDirections?.begin(brainId, turnId, turnMetadata, submittedInput, nativeAudioInput, !!continuation);
      controller.signal.throwIfAborted();
      if (this.service.currentChatAttentionEpoch) {
        turn.attentionEpoch = await this.service.currentChatAttentionEpoch(brainId);
      }
      controller.signal.throwIfAborted();
      if (warmHandoffPredecessor) {
        if (!strictRemoteSteer && this.mobileSteerReservations.has(warmHandoffPredecessor))
          throw new Error("This reply is already handing off its selected remote direction.");
        // Steer interrupts only the old generation at its next native safe
        // boundary. Its committed partial reply and independent actions remain.
        const queue: ChatQueueState = {
          position: 1,
          queuedBehind: {
            requestId: warmHandoffPredecessor.turnId,
            owner: "chat",
            label: "Warm neural steering boundary",
            method: "chat",
            brainId,
            turnId: warmHandoffPredecessor.turnId
          }
        };
        turn.runtimePhase = "queued";
        turn.queue = queue;
        this.publishStream(turn, {
          type: "chat-state",
          state: "queued",
          queue,
          turnMetadata
        });
        if (strictRemoteSteer) {
          if (this.activeTurns.get(chatTurnKey(brainId, warmHandoffPredecessor.turnId)) !== warmHandoffPredecessor ||
              !warmHandoffPredecessor.neuralCallStarted || warmHandoffPredecessor.neuralEnded || warmHandoffPredecessor.outputClosed ||
              warmHandoffPredecessor.steerSuccessor || warmHandoffPredecessor.controller.signal.aborted ||
              turn.attentionEpoch === undefined || warmHandoffPredecessor.attentionEpoch !== turn.attentionEpoch ||
              !await this.service.steerMobileChat?.(brainId, warmHandoffPredecessor.turnId, turnId))
            throw new Error("The host did not accept this exact warm direction; no new reply was started.");
          warmHandoffPredecessor.steerSuccessor = turnId;
          if (warmHandoffPredecessor.mobileReviewScope) warmHandoffPredecessor.mobileReviewScope.invalidated = true;
          if (warmHandoffPredecessor.ideReviewScope) warmHandoffPredecessor.ideReviewScope.invalidated = true;
          this.closeInlineApprovalExpiries(warmHandoffPredecessor);
        } else if (!warmHandoffPredecessor.neuralEnded) {
          warmHandoffPredecessor.steerSuccessor = turnId;
          this.closeInlineApprovalExpiries(warmHandoffPredecessor);
          if (warmHandoffPredecessor.neuralCallStarted) {
            await this.service.steerChat?.(brainId, warmHandoffPredecessor.turnId, turnId);
          }
        }
        await waitForTurnNeuralBoundary(warmHandoffPredecessor, controller.signal);
        const exactYield = warmHandoffPredecessor.neuralSteered && warmHandoffPredecessor.steerSuccessor === turnId &&
          turn.attentionEpoch !== undefined && warmHandoffPredecessor.attentionEpoch === turn.attentionEpoch;
        if (strictRemoteSteer && !exactYield)
          throw new Error("The original reply did not yield to this direction; no new reply was started.");
        if (exactYield && turn.attentionEpoch !== undefined) {
          await this.warmTaskAttachmentTransfer?.({ brainId,
            predecessorTurnId: warmHandoffPredecessor.turnId, successorTurnId: turnId,
            predecessorInputSha256: expectedChatInputHash(warmHandoffPredecessor.nativeAudioInput ? "" : warmHandoffPredecessor.input.replace(/\0/g, "").trim(), warmHandoffPredecessor.nativeAudioInput),
            successorInputSha256: expectedChatInputHash(nativeAudioInput ? "" : input.replace(/\0/g, "").trim(), nativeAudioInput),
            attentionEpoch: turn.attentionEpoch }, controller.signal);
        }
        turn.temporarySteeringContext = inheritTemporarySteeringContext(warmHandoffPredecessor,
          turnId, turn.attentionEpoch);
        turn.runtimePhase = "pending";
        turn.queue = undefined;
      }
      controller.signal.throwIfAborted();
      if (turn.steerSuccessor) {
        throw new EngineRequestError("Chat yielded to a newer warm steering direction before dispatch.", -32801,
          { brainId, turnId, steered: true, zeroTokenYield: true, safeBoundary: true, warm: true });
      }
      // Reattaching a cold turn must not reconnect external handles or rerun
      // capability preparation as if this were a newly submitted user input.
      const capabilityWarnings = continuation ? [] : await this.prepareCapabilities?.(brainId, controller.signal) ?? [];
      controller.signal.throwIfAborted();
      if (turn.steerSuccessor) {
        throw new EngineRequestError("Chat yielded to a newer warm steering direction before dispatch.", -32801,
          { brainId, turnId, steered: true, zeroTokenYield: true, safeBoundary: true, warm: true });
      }
      this.publishStream(turn, {
        type: "chat-state",
        state: "started",
        ...(turn.hostInitiated ? { hostInitiated: turn.hostInitiated } : {}),
        ...(turn.scheduledWake ? { scheduledWake: turn.scheduledWake } : {}),
        turnMetadata,
        ...(capabilityWarnings.length ? { notices: [...capabilityWarnings] } : {})
      });
      const approvalSeconds = this.tools.preferences?.().approvalTimeoutSeconds;
      if (approvalSeconds !== undefined && (!Number.isSafeInteger(approvalSeconds) || approvalSeconds < 1 || approvalSeconds > 3_600)) {
        throw new Error("Tool observation wait requires the valid 1–3,600 second runtime approval preference.");
      }
      turn.neuralCallStarted = true;
      if (continuation?.inheritedExecutionId && !this.service.resumeInheritedTurn) throw new Error("The inherited native execution adapter is unavailable.");
      let result!: ChatResult, resumeOutput: ChatOutputPendingContinuation | undefined;
      for (;;) {
        try {
          result = resumeOutput ? await resumeOutput.continue(undefined, consumeNeuralStream) : continuation?.inheritedExecutionId
            ? await this.service.resumeInheritedTurn!(brainId, continuation.inheritedExecutionId, controller.signal, consumeNeuralStream,
              approvalSeconds === undefined ? undefined : approvalSeconds * 1_000, runBestWorkEffect,
              admitMobileAttachment ? continuation.companionResuspensionSha256 : undefined)
            : await this.service.chat(brainId, input, controller.signal, consumeNeuralStream, turnId, undefined,
              turn.temporarySteeringContext, approvalSeconds === undefined ? undefined : approvalSeconds * 1_000,
              continuation?.frontier, undefined, appInput, nativeAudioInput, runBestWorkEffect);
          break;
        } catch (error) {
          const held = await awaitOutputRecovery(error);
          if (!held) throw error;
          resumeOutput = held;
        }
      }
      this.closeInlineApprovalExpiries(turn);
      if (capabilityWarnings.length) result.capabilityWarnings = [...capabilityWarnings];
      if (turn.selfWait && !result.selfWait && (result.generationEnd === undefined || result.generationEnd === "no-reply"))
        result.selfWait = { waitId: turn.selfWait.waitId };
      const agentParentCore = chatOutputCustodyFor(result);
      if (agentParentCore) this.agentParentResults.set(turn, { result, core: agentParentCore });
      for (const action of result.proposedActions ?? []) {
        const disposition = this.service.chatOutputActionDisposition?.(result, action);
        queueAction(action, undefined, false, false, retainedReplyAfterPressure && controller.signal.aborted &&
          !workerActions.has(action.actionId ?? "") ? {
            state: "withdrawn", reason: "Stopped before dispatch; the already-generated reply is retained unchanged."
          } : disposition?.state === "review" ? {
          state: "review", reason: disposition.reason ?? "The original native action identity could not be established; review it with a new explicit request. Nothing was dispatched."
        } : undefined);
      }
      if (activePonderEpisodes.size) throw new Error("Native reply ended with an unfinished Ponder invocation.");
      bindReplyAnchors(result);

      // service.chat has returned only after its atomic neural/host turn save
      // (or exact durable receipt reconciliation). Optional artifacts and their
      // learning must not keep the completed text owned by generation controls.
      turn.neuralSteered = result.generationEnd === "steered";
      directionTracker?.completed(result);
      let desktopCopies: DesktopChatReplyCopies | undefined;
      for (;;) {
        try { desktopCopies = await DesktopChatReplyCopies.issue(this, result); break; }
        catch (error) {
          const held = await awaitOutputRecovery(error, result); if (!held) throw error;
          if (await held.continue() !== result) throw new Error("Desktop recovery replaced the original privately retained result.");
        }
      }
      this.publishStream(turn, {
        type: "chat-reply-committed",
        humanMessage: result.humanMessage,
        brainMessage: result.brainMessage,
        pendingActions: executions.length
      }, desktopCopies);
      await desktopCopies?.emitted();
      turn.replyCommitted = true;
      turn.neuralEnded = true;
      turn.resolveNeuralBoundary();

      // Streamed external tools may already be running after their independent
      // durable intent/permission gate. Await the same memoized execution once;
      // result learning and whole-brain auditing still use the committed turn.
      for (let index = 0; index < executions.length; index += 1) {
        if ((retainedReplyAfterPressure || turn.agentOutputRetained) && controller.signal.aborted && !startedExecutions.has(executions[index]!)) continue;
        if (!((retainedReplyAfterPressure || turn.agentOutputRetained) && controller.signal.aborted)) controller.signal.throwIfAborted();
        const { event, output: initialOutput } = await executions[index]!();
        const output = isBestWorkDeferredAgent(event.action) ? event.execution?.output : initialOutput;
        if ((retainedReplyAfterPressure || turn.agentOutputRetained) && controller.signal.aborted) {
          if (actualTerminalToolOutcome(event.execution)) await this.retainCompletedEvidence(event, output, input, turn.turnId);
          continue;
        }
        if (event.state !== "complete") continue;
        if (isNativeUnlearningAction(event.action) || event.action.toolId === VOICE_TRANSCRIPT_TOOL) continue;
        if (this.service.queueCompletedActionEvidence && event.execution?.state === "complete") {
          await this.retainCompletedEvidence(event, output, input, turn.turnId); continue;
        }
        if (this.durableEvidence.has(event)) continue;
        if (turn.approvalLearningActions.has(event.id)) continue;
        if (["talk", "ponder", "learn"].includes(event.action.kind)) continue;
        // The user-authored chat turn is already committed. Learn the visible
        // action result through the typed neural-ingestion path instead of
        // manufacturing a second human message and recursively running the
        // action policy. A future continuation must be an explicit typed
        // protocol; action-result learning never revises response prose.
        this.publishStream(turn, {
          type: "chat-phase",
          phase: "action-result-learning",
          replyComplete: true,
          turnCommitted: true,
          learning: true,
          saving: true
        });
        try {
          await this.learnConfirmedToolRoute(event, input, controller.signal);
        } catch (error) {
          if (controller.signal.aborted) throw error;
          event.error = `Action completed, but tool-route learning is pending: ${
            error instanceof Error ? error.message : String(error)
          }`;
          event.statusLabel = "Action complete · route learning pending";
          event.updatedAt = new Date().toISOString();
          this.publishAction(turn, event);
        }
        if (!this.service.learnStructuredExperience) continue;
        try {
          const learned = await this.service.learnStructuredExperience(
            brainId,
            {
              content: serializableToolExperience(event.action, output),
              name: `Chat ${canonicalSystemToolId(event.action.toolId) ?? event.action.kind} result`,
              sourceLabel: "chat visible action evidence",
              license: "Locally observed tool result"
            },
            controller.signal
          );
          if (learned?.brain) {
            const nextBrain = {
                ...learned.brain,
                // Repository saves may return compact presentation mirrors;
                // keep the authoritative visible turn/trace from the chat
                // result while adopting the newly learned neural counters and
                // source ledger.
                messages: result.brain.messages,
                traces: result.brain.traces
            };
            const custody = chatOutputCustodyFor(result);
            result = custody ? await custody.replaceResultBrain(result, nextBrain) : { ...result, brain: nextBrain };
          }
        } catch (error) {
          if (controller.signal.aborted) throw error;
          event.error = `Action completed, but its result could not enter neural learning: ${
            error instanceof Error ? error.message : String(error)
          }`;
          event.statusLabel = "Action complete · result learning failed";
          event.updatedAt = new Date().toISOString();
          this.publishAction(turn, event);
        }
      }
      const attentionEpoch = result.brainMessage.attentionEpoch ??
        result.humanMessage.attentionEpoch;
      if (attentionEpoch !== undefined) {
        events.forEach((event) => {
          event.attentionEpoch ??= attentionEpoch;
        });
      }
      retainPartialPonderReports();
      discardUnboundReplyAnchors();
      for (const event of events) {
        if (!event.execution) continue;
        const agentOutput = this.tools.agentParentOutputFor?.(event.execution);
        if (agentOutput) {
          if (!this.service.adoptAgentParentOutput) throw agentOutput.pending(new Error("Actual parent Core adoption is unavailable."));
          // The admitted presentation is cloned below. Authority comes from
          // this original terminal Controller event, never from that clone.
          await this.service.adoptAgentParentOutput(result, agentOutput, event);
        }
      }
      await recordActions();
      if (events.length || turnMetadata !== undefined) {
        const presentation = { ...(events.length ? { actionEvents: events } : {}),
          ...(turnMetadata !== undefined ? { turnMetadata } : {}) };
        const custody = chatOutputCustodyFor(result);
        result = custody ? await custody.replaceResultPresentation(result, presentation) : { ...result, ...presentation };
      }
      if (turn.selfWait && !result.selfWait && (result.generationEnd === undefined || result.generationEnd === "no-reply"))
        result.selfWait = { waitId: turn.selfWait.waitId };
      this.publishStream(turn, { type: "chat-state", state: result.generationEnd === "steered" ? "steered" :
        result.generationEnd === "native-stop" ? "stopped" : result.generationEnd === "no-reply" ? "no-reply" : "complete",
        ...(result.selfWait ? { selfWait: { ...result.selfWait } } : {}) });
      return result;
    } catch (error) {
      this.closeInlineApprovalExpiries(turn);
      retainPartialPonderReports();
      const suspension = chatHostSuspensionForDetach(error, { brainId, turnId,
        inputSha256: expectedChatInputHash(nativeAudioInput ? "" : cleanChatInput(input), nativeAudioInput),
        ...(turn.inputAccepted ? { inputReceipt: turn.inputAccepted } : {}) });
      if (suspension) {
        directionTracker?.detached();
        turn.effectDispatchClosed = true;
        turn.outputClosed = true; turn.neuralEnded = true; turn.resolveNeuralBoundary();
        let historyNotice: string | undefined;
        if (this.recordHostSuspension) try {
          await this.recordHostSuspension(suspension, { content: input,
            createdAt: turn.inputAccepted?.createdAt ?? turnMetadata?.createdAt ?? suspension.createdAt,
            attachmentIds: [...new Set([...(turn.inputAccepted?.taskAttachmentIds ?? turnMetadata?.attachmentIds ?? []),
              ...(nativeAudioInput ? [nativeAudioInput.attachment.attachmentId] : [])])] });
        } catch { historyNotice = "The native frontier remains retained; its display receipt could not be saved."; }
        // Drain only effects that were already started. A detach is not
        // authority to dispatch a proposal, cancel an effect, learn again,
        // or manufacture a failed/stopped action outcome.
        turn.pendingDrain = (async () => {
          for (const execution of executions) {
            if (!startedExecutions.has(execution)) continue;
            const { event, output } = await execution();
            if (actualTerminalToolOutcome(event.execution)) await this.retainCompletedEvidence(event,
              isBestWorkDeferredAgent(event.action) ? event.execution.output : output, input, turn.turnId);
          }
          await recordActions();
        })().catch(() => undefined).finally(() => { this.activeTurns.delete(turnKey); turn.resolveSettled(); });
        this.publishStream(turn, { type: "chat-state", state: suspension.state, suspension,
          ...(historyNotice ? { notices: [historyNotice] } : {}) });
        throw error; // Main-only unwind; renderer uses the typed disposition.
      }
      if (error instanceof EngineRequestError && [-32801, -32802].includes(error.code ?? 0) &&
          typeof error.data === "object" && error.data !== null &&
          ((error.data as Record<string, unknown>).steered === true ||
           (error.data as Record<string, unknown>).nativeStopped === true) &&
          (error.data as Record<string, unknown>).brainId === brainId &&
          (error.data as Record<string, unknown>).turnId === turnId) {
        turn.earlySteeredYield = (error.data as Record<string, unknown>).zeroTokenYield === true;
        turn.neuralSteered = error.code === -32801;
        directionTracker?.terminal(error.code === -32801 ? "steered" : "stopped");
        turn.neuralEnded = true;
        this.publishStream(turn, { type: "chat-state", state: error.code === -32801 ? "steered" : "stopped" });
        turn.resolveNeuralBoundary();
        // Already-started permitted actions keep their own receipts. Their
        // outcome learning remains serialized, but never delays the successor.
        turn.pendingDrain = (async () => {
          for (const execution of executions) {
            if (!startedExecutions.has(execution)) continue;
            const { event, output: initialOutput } = await execution();
            const output = isBestWorkDeferredAgent(event.action) ? event.execution?.output : initialOutput;
            if (actualTerminalToolOutcome(event.execution) && this.service.queueCompletedActionEvidence) {
              await this.retainCompletedEvidence(event, output, input, turn.turnId); continue;
            }
            if (event.state !== "complete") continue;
            if (await this.retainCompletedEvidence(event, output, input, turn.turnId)) continue;
            if (turn.approvalLearningActions.has(event.id)) continue;
            await this.learnConfirmedToolRoute(event, input, controller.signal).catch(() => undefined);
            if (this.service.learnStructuredExperience && !["talk", "ponder", "learn"].includes(event.action.kind)) {
              await this.service.learnStructuredExperience(brainId, {
                content: serializableToolExperience(event.action, output),
                name: `Interrupted chat ${event.action.kind} result`,
                sourceLabel: "chat visible action evidence", license: "Locally observed tool result"
              }, controller.signal).catch((learningError: unknown) => {
                event.error = `Action result learning failed: ${String(learningError)}`;
                event.updatedAt = new Date().toISOString();
                this.publishAction(undefined, event);
              });
            }
          }
          await recordActions();
        })().catch(() => undefined).finally(() => {
          this.activeTurns.delete(turnKey);
          turn.resolveSettled();
        });
        throw error;
      }
      const cancelled = controller.signal.aborted;
      directionTracker?.terminal(cancelled ? "stopped" : "failed");
      // A failed/stopped response is not authority to discard independently
      // completed host evidence. Each already-started memoized execution
      // retains only its actual complete receipt, without the turn signal.
      turn.pendingDrain = (async () => {
        for (const execution of executions) {
          if (!startedExecutions.has(execution)) continue;
          const { event, output } = await execution();
          if (isRetiredStoppedAgentAction(event)) { this.publishAction(undefined, event); continue; }
          if (actualTerminalToolOutcome(event.execution)) {
            await this.retainCompletedEvidence(event,
              isBestWorkDeferredAgent(event.action) ? event.execution.output : output, input, turn.turnId);
            this.publishAction(undefined, event);
          }
        }
        await recordActions();
      })().catch(() => undefined).finally(() => {
        this.activeTurns.delete(turnKey); turn.resolveSettled();
      });
      const cancellationFailed = cancelled && turn.runtimeCancellationFailed === true;
      const failureMessage = error instanceof Error ? error.message : String(error);
      const retainedExecution = error instanceof AgentParentOutputPending ? error.scope.execution : undefined;
      // A worker/process failure can arrive after an organic inline preview
      // marked its action Running but before the deferred tool claim begins.
      // Finalize every unfinished visible action so recovery never leaves a
      // ghost "In progress" card attached to the abandoned turn.
      for (const event of events) {
        if (event.cancellationRequested) continue;
        if (retainedExecution?.parentBrainId === brainId && retainedExecution.parentTurnId === turnId &&
            retainedExecution.parentActionEventId === event.id && retainedExecution.parentNativeActionId === event.neuralActionId &&
            isBestWorkDeferredAgent(event.action)) {
          event.statusLabel = "Selected result retained · copy needs recovery";
          event.updatedAt = new Date().toISOString();
          this.publishAction(turn, event);
          continue;
        }
        if (!["proposed", "running"].includes(event.state)) continue;
        event.state = cancelled ? "stopped" : "failed";
        if (!cancelled) event.error = failureMessage;
        event.updatedAt = new Date().toISOString();
        this.publishAction(turn, event);
      }
      this.publishStream(turn, {
        type: "chat-state",
        state: cancelled && !cancellationFailed ? "cancelled" : "failed",
        error: failureMessage,
        ...(cancelled
          ? {
              cancellation: {
                phase:
                  turn.runtimeCancellation?.phase ??
                  turn.cancelledPhase ??
                  turn.runtimePhase,
                unrelatedActivityContinues:
                  turn.runtimeCancellation?.unrelatedActivityContinues === true ||
                  Boolean(
                    (turn.cancelledPhase ?? turn.runtimePhase) === "queued" &&
                    (turn.cancelledQueue ?? turn.queue)?.queuedBehind
                  ),
                workerTerminationAcknowledged:
                  turn.runtimeCancellation?.workerTerminationAcknowledged === true
              }
            }
          : {})
      });
      throw error;
    } finally {
      if (turn.mobileReviewScope && (turn.controller.signal.aborted || turn.steerSuccessor || turn.earlySteeredYield)) {
        turn.mobileReviewScope.invalidated = true;
      }
      if (turn.ideReviewScope && (turn.controller.signal.aborted || turn.steerSuccessor || turn.earlySteeredYield)) turn.ideReviewScope.invalidated = true;
      directionTracker?.close();
      signal?.removeEventListener("abort", abortFromCaller);
      turn.neuralEnded = true;
      turn.resolveNeuralBoundary();
      if (!turn.pendingDrain) {
        this.activeTurns.delete(turnKey);
        turn.resolveSettled();
      }
    }
  }

  async resumeInstanceTurn(brainId: string, checkpointId: string): Promise<ChatResult> {
    const continuation = await this.service.instanceResumePresentation?.(brainId);
    if (!continuation || continuation.frontier.checkpointId !== checkpointId) throw new Error("The exact saved turn continuation is unavailable.");
    this.service.requireInstanceLoaded?.(brainId, continuation.frontier.turnId);
    if (this.activeTurns.has(chatTurnKey(brainId, continuation.frontier.turnId))) throw new Error("This saved turn already has an active host controller; its original promise resumes after Load.");
    return this.send(brainId, continuation.input, undefined, continuation.frontier.turnId, undefined, continuation);
  }
  async resumeInheritedInstanceTurn(brainId: string, executionId: string): Promise<ChatResult> {
    const continuation = await this.service.instanceInheritedResumePresentation?.(brainId, executionId);
    if (!continuation || continuation.inheritedExecutionId !== executionId) throw new Error("The exact inherited continuation is unavailable.");
    this.service.requireInstanceLoaded?.(brainId, continuation.frontier.turnId);
    if (this.activeTurns.has(chatTurnKey(brainId, continuation.frontier.turnId))) throw new Error("This inherited turn already has an attached host controller.");
    return this.send(brainId, continuation.input, undefined, continuation.frontier.turnId, undefined, continuation);
  }

  async cancelAndWait(brainId: string, turnId?: string): Promise<number> {
    const matching = [...this.activeTurns.values()].filter(
      (turn) =>
        turn.brainId === brainId &&
        (turnId === undefined || turn.turnId === turnId)
    );
    const cancelled = this.cancel(brainId, turnId);
    await Promise.all(matching.map((turn) => turn.settled));
    return cancelled;
  }

  cancel(brainId: string, turnId?: string): number {
    let cancelled = 0;
    const cancelledTurnIds: string[] = [];
    for (const turn of this.activeTurns.values()) {
      if (
        turn.brainId !== brainId ||
        (turnId !== undefined && turn.turnId !== turnId) ||
        turn.controller.signal.aborted
      ) {
        continue;
      }
      turn.cancelledPhase = turn.runtimePhase;
      turn.cancelledQueue = turn.queue;
      turn.controller.abort();
      cancelledTurnIds.push(turn.turnId);
      cancelled += 1;
    }
    if (cancelled > 0) {
      this.emit("neural-cancelled", { brainId, turnId });
    }
    if (turnId !== undefined && cancelled === 0) {
      this.prunePreCancelledTurns();
      this.preCancelledTurns.set(chatTurnKey(brainId, turnId), {
        brainId,
        expiresAt: Date.now() + 60_000
      });
      while (this.preCancelledTurns.size > 256) {
        const oldest = this.preCancelledTurns.keys().next().value;
        if (oldest === undefined) break;
        this.preCancelledTurns.delete(oldest);
      }
    }
    let cancelledTools = 0;
    for (const cancelledTurnId of cancelledTurnIds) {
      cancelledTools += this.tools.cancel(brainId, cancelledTurnId);
    }
    // The initial tool effect has already returned its queued receipt, so its
    // background native job is identified by the actual action, not the ended
    // turn's request ID. Its service still drains/cleans up under that owner.
    for (const event of this.nativeUnlearningActions?.values() ?? []) {
      if (event.brainId === brainId && (turnId === undefined ||
          event.chatTurnId === turnId || this.actionChatTurns?.get(event) === turnId))
        cancelledTools += this.tools.cancel(brainId, event.id);
    }
    return cancelled + cancelledTools;
  }

  private prunePreCancelledTurns(): void {
    const now = Date.now();
    for (const [turnId, cancellation] of this.preCancelledTurns) {
      if (cancellation.expiresAt <= now) this.preCancelledTurns.delete(turnId);
    }
  }

  async idle(
    brainId: string,
    minimumIdleSeconds = 45,
    signal?: AbortSignal
  ): Promise<IdleCycleResult> {
    if (!this.service.idleCycle) {
      return {
        brainId,
        ran: false,
        reason: "idle-cognition-disabled",
        actions: []
      };
    }
    const cycle = await this.service.idleCycle(brainId, minimumIdleSeconds, event => this.emit("stream", event));
    if (!cycle.ran || cycle.actions.length === 0) return cycle;
    const connectedMiniIdleTool = cycle.metrics?.connectedMiniIdleTool !== undefined;
    const events: ActionEvent[] = [];
    const seen = new Set<string>();
    const cycleRequestId = `active-cycle-${randomUUID()}`;
    // The worker transport is already byte-bounded. Preserve every distinct
    // neural choice from this cycle; each external action still traverses the
    // same visible permission, audit, and cancellation path used by chat.
    for (const candidate of cycle.actions) {
      // A completed current effect still retains its receipt below; stopping
      // optional activity prevents only later choices from being dispatched.
      if (signal?.aborted) break;
      const action: StructuredAction = { ...candidate, source: "organic" };
      const fingerprint = actionFingerprint(action);
      if (seen.has(fingerprint)) continue;
      seen.add(fingerprint);
      const event = eventFor(brainId, action, connectedMiniIdleTool ? action.actionId : undefined);
      events.push(event);
      this.publish(event);
      try {
        const output = await this.executeAction(event, undefined, cycleRequestId, undefined, undefined, signal);
        if (
          event.state === "complete" &&
          // This native committed proposal has no consuming chat turn. Keep
          // its real action history, but don't fabricate a replay input.
          !connectedMiniIdleTool &&
          !["talk", "ponder", "learn", "stop"].includes(event.action.kind)
        ) {
          if (this.service.queueCompletedActionEvidence) {
            // Keep the current result even after Active-off/unload. The existing
            // loaded-owner learning queue decides when it can be learned; never
            // start a fresh neural request merely to finish this optional cycle.
            await this.retainCompletedEvidence(event, output);
          } else if (!signal?.aborted && this.service.learnStructuredExperience) {
            const experience = serializableToolExperience(event.action, output);
            await this.service.learnStructuredExperience(brainId, {
              content: experience,
              name: `Organic ${event.action.toolId ?? event.action.kind} result`,
              sourceLabel: "organic visible action evidence",
              license: "Locally observed tool result"
            });
          }
        }
      } catch (error) {
        event.state = signal?.aborted ? "stopped" : "failed";
        event.error = signal?.aborted ? undefined : error instanceof Error ? error.message : String(error);
        event.updatedAt = new Date().toISOString();
      }
      this.publish(event);
    }
    return { ...cycle, actionEvents: events };
  }
}
