import { createHash, createHmac, randomBytes, randomInt, randomUUID } from "node:crypto";
import { constants as fsConstants } from "node:fs";
import { createServer as createHttpServer, type IncomingMessage, type Server as HttpServer, type ServerResponse } from "node:http";
import { createServer as createHttpsServer, type Server as HttpsServer } from "node:https";
import { isIP } from "node:net";
import { freemem, networkInterfaces } from "node:os";
import { getHeapStatistics } from "node:v8";
import { basename, join } from "node:path";
import { once } from "node:events";
import type { TLSSocket } from "node:tls";
import {
  lstat,
  mkdir,
  mkdtemp,
  open,
  readFile,
  realpath,
  rename,
  rm,
  rmdir,
  writeFile
} from "node:fs/promises";
import { pipeline } from "node:stream/promises";
import type { EventEmitter } from "node:events";
import type {
  ActionEvent,
  ArchitectureChoice,
  BrainConfig,
  BrainDocument,
  BrainExportMode,
  BrainSnapshotSummary,
  BrainSummary,
  ChatResult,
  ChatStreamEvent,
  ChatTurnMetadata,
  ConversationLedgerPage,
  DataIngestionPolicy,
  IngestResult,
  MobileGatewayDevice,
  MobileGatewayStartRequest,
  MobileGatewayStatus,
  MobilePairingSession
} from "../shared/types";
import { mobileActionEventForTurnStream } from "./chatActionController";
import { chatOutputCustodyFor } from "./chatOutputCustody";
import { NetworkChatOutputScope } from "./chatOutputNonDesktop";
import { architectureChoiceLabel, brainArchitectureChoice, isArchitectureChoice } from "../shared/brainArchitecture";
import { DEFAULT_MINI_BPW, isMiniBpwPreset, miniArchitectureLabel, miniBpwForArchitecture, type MiniBpwPreset } from "../shared/miniBpw";
import type { InstanceResumeAttachment } from "../shared/instanceLifecycleApi";
import type { InstanceLifecycleState } from "../shared/instanceLifecycle";
import type { InheritedTaskFileReview } from "../shared/inheritedTaskFiles";
import { companionDetailQuery, companionDetailRecords } from "./companionDetailInspection";
import { CompanionSpillDirectories } from "./companionSpillDirectories";
import type { WholeBrainInspectionPage, WholeBrainInspectionQuery } from "../shared/wholeBrainInspection";
import { checkedBestWorkSteeringRequest, type BestWorkSteeringRequest } from "../shared/bestWorkSteering";
import type { MobileToolReview, MobileToolReviewChoice } from "../shared/mobileToolReview";
import type { UserQuestionRecord, UserQuestionResponse } from "../shared/userQuestions";
import type { UserQuestionService } from "./userQuestions";
import type { TaskAttachmentService } from "./taskAttachmentService";
import type { InheritedTaskFiles } from "./inheritedTaskFiles";
import type { FullMergeProgress } from "../shared/fullMerge";
import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";
import type { EvolutionController } from "./evolutionController";
import { checkedMobileEvolutionRequest } from "./mobileEvolution";
import { IdeSessionError, type IdeSessionBridge } from "./ideSessionBridge";
import { checkedMobileAgentCommand, mobileAgentJob, mobileHelper, mobileNativeAgent, mobileNativeMergeReview, recentMobileAgentRows, type MobileAgentsHost } from "./mobileAgents";
import type { CompanionNativeMergePreview } from "./nativeAgentCoordinator";
import { appendCompanionAuthorizedSpillDirectories, checkedCompanionStorageChange, companionStorageReview, requireExactCompanionStoragePlan,
  resourceConfigurationHash, type ResourceConfigurationGuard } from "./resourceConfigurationGuard";
import { DEFAULT_DEVICE_RESOURCE_SETTINGS, defaultDeviceAllocationEnabled, isAcceleratorKind, synchronizeDeviceRam, type DeviceResourceTopology } from "../shared/deviceResources";
import { validateDeviceResourceSettings } from "./deviceResourcePlan";
import { checkedCompanionMiniRegionalProjection, companionMiniRegionalProjection } from "./miniRegionalProjection";
import type { BrainSettingsBridge } from "./brainSettingsBridge";
import { checkedMobileBrainSetting } from "./mobileBrainSettings";
import { acceptsBrowserCompanionRequest, browserCompanionOrigin, serveBrowserCompanionAsset } from "./browserCompanion";
import { CompanionLiveObservations, CompanionObservationError, type CompanionObservationHost } from "./companionLiveObservation";
import { CompanionMedia, CompanionMediaError, type CompanionMediaHost } from "./companionMedia";
import { CompanionAccess, CompanionAccessError, type CompanionAccessHost } from "./companionAccess";
import { CompanionRouterActivity, CompanionRouterActivityError, type CompanionRouterActivityHost } from "./companionRouterActivity";
import { companionActivationBand, companionPathwayPair, companionRegionNeurons, companionSubstratePage, companionSubstrateQuery, isCompanionSubstrateView } from "./companionSavedSubstrate";
import { companionInspectionGraph, type CompanionGraphLink } from "./companionInspectionGraph";
import { CompanionCombinedViewports } from "./companionCombinedMap";
import {
  loadOrCreateMobileTlsIdentity,
  type MobileTlsIdentity
} from "./mobileTlsIdentity";
import {
  DiskReservePauseError,
  requireDiskWrite,
  type DiskSpaceReader
} from "./diskSpace";

const SAFE_ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;
const JSON_BODY_LIMIT = 1024 * 1024;
const STREAM_BUFFER_LIMIT = 64 * 1024 * 1024;
const PAIRING_LIFETIME_MS = 5 * 60_000;
const FORK_REVIEW_LIFETIME_MS = 2 * 60_000;
const FORK_WORK_LIFETIME_MS = 4 * 60_000;
const BROWSER_SESSION_LIFETIME_MS = 30 * 60_000;
const COMPANION_REVIEW_PAGE_CHARS = 12000;
const COMPANION_EXACT_REVIEW_LIFETIME_MS = 30 * 60_000;
const REVIEW_TOKEN = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/;

function ordinaryMobileQuestion(question: UserQuestionRecord): boolean {
  return question.kind === "task-choice" && !question.suspended &&
    (!question.deliveryPolicy && !question.explicitResponseRequired ||
      question.deliveryPolicy === "native-unlearning-consent" && question.explicitResponseRequired === true);
}

interface MobileRepository {
  readonly root: string;
  admitMetadataTransfer?(bytes: number, purpose: string): Promise<void>;
  list(): Promise<BrainSummary[]>;
  get(id: string): Promise<BrainDocument>;
  listSnapshots?(brainId: string): Promise<BrainSnapshotSummary[]>;
  conversationPage?(
    id: string,
    beforeSequence?: number,
    limit?: number
  ): Promise<ConversationLedgerPage>;
}

interface MobileBrainService {
  updateConfig?(brainId: string, config: BrainConfig, guard?: ResourceConfigurationGuard): Promise<BrainDocument>;
  createRecoveryPoint?(brainId: string, label: string | undefined, operationId: string): Promise<BrainSnapshotSummary>;
  restoreRecoveryPoint?(brainId: string, snapshotId: string, operationId: string): Promise<BrainDocument>;
  pauseInstanceTurn?(brainId: string, turnId: string): Promise<boolean>;
  queryWholeBrain?(brainId: string, query?: WholeBrainInspectionQuery, signal?: AbortSignal): Promise<WholeBrainInspectionPage>;
  instanceStatus?(brainId: string): Promise<InstanceLifecycleState>;
  loadInstance?(brainId: string, expectedCheckpointId?: string): Promise<InstanceLifecycleState>;
  unloadInstance?(brainId: string): Promise<InstanceLifecycleState>;
  steerBestWork?(request: BestWorkSteeringRequest): Promise<boolean>;
  instanceResumePresentation?(brainId: string): Promise<InstanceResumeAttachment | null>;
  instanceInheritedResumePresentation?(brainId: string, executionId: string): Promise<InstanceResumeAttachment>;
  holdChatOutputForPresentation?: Parameters<NetworkChatOutputScope["terminal"]>[1]["holdChatOutputForPresentation"];
  ingestPaths(
    brainId: string,
    paths: string[],
    policy?: DataIngestionPolicy,
    signal?: AbortSignal
  ): Promise<IngestResult[]>;
}

interface MobileActions extends EventEmitter {
  mobileActionReview?(brainId: string, turnId: string, actionEventId: string): MobileToolReview | undefined;
  resolveMobileActionReview?(brainId: string, turnId: string, actionEventId: string, reviewId: string,
    choice: MobileToolReviewChoice, pairing?: HostActionOriginAuthority): Promise<ActionEvent["state"]>;
  sendMobileTurn(
    brainId: string,
    input: string,
    signal: AbortSignal,
    requestedTurnId: string,
    admit: () => Promise<void>,
    continuation?: InstanceResumeAttachment,
    metadata?: ChatTurnMetadata
  ): Promise<ChatResult>;
  cancel(brainId: string, turnId?: string): number;
}

interface MobileArchives {
  export(brainId: string, destination: string, mode: BrainExportMode, signal: AbortSignal, includeRawHistory: boolean): Promise<void>;
  import?(source: string, signal: AbortSignal): Promise<BrainDocument>;
  build?(request: { name: string; architecture: ArchitectureChoice; miniBpw?: MiniBpwPreset; personalized: boolean;
    selectionIds?: string[] }): Promise<BrainDocument>;
  registerBuildMaterial?(id: string, deviceId: string, path: string, name: string, bytes: number): Promise<void>;
  getBuildMaterial?(id: string, deviceId: string): Promise<{ directory: string; path: string } | undefined>;
  listBuildMaterials?(deviceId: string): Promise<{ id: string; name: string; bytes: number }[]>;
  discardBuildMaterial?(id: string, deviceId: string): Promise<void>;
  merge?(request: { name: string; parentIds: string[] }): Promise<FullMergeProgress>;
  listMerges?(): Promise<FullMergeProgress[]>;
  controlMerge?(operationId: string, command: "pause" | "resume" | "cancel"): Promise<FullMergeProgress>;
}

interface MobileEvolutionHost {
  controller: Pick<EvolutionController, "listSavedTraining" | "startReviewedTraining" | "controlSavedTraining">;
  /** Reads Main's current admission state without inspecting or starting a worker. */
  admission?(brainId: string, requireLoaded: boolean): void;
}

interface MobileInheritedFilesHost extends Pick<InheritedTaskFiles, "prepare" | "approve"> {
  /** Compatibility with older host adapters. Paired reviews never call this
   * local-dialog hook; exact page authority is issued by Main instead. */
  consent?(review: InheritedTaskFileReview, labels: { brainName: string; deviceName: string }, signal: AbortSignal): Promise<(() => void) | undefined>;
}

interface MobileSavedConnectionReview { revision: string; label: string; endpoint: string; disclosure?: string; }
interface MobileSavedConnectionHost {
  inspect(brainId: string, serverId: string): Promise<MobileSavedConnectionReview | undefined>;
  /** Legacy adapters may provide it; paired source reviews never invoke a Studio dialog. */
  consent?(review: MobileSavedConnectionReview, labels: { brainName: string; deviceName: string }, signal: AbortSignal): Promise<(() => void) | undefined>;
  reconnect(brainId: string, serverId: string, revision: string, guard: { signal: AbortSignal; assertCurrent(): Promise<void> }): Promise<boolean>;
}
type MobileSavedConnectionTarget = { serverId: string; local: MobileSavedConnectionReview };

interface MobileResumeInspection {
  attachment: InstanceResumeAttachment;
  fileReview?: InheritedTaskFileReview;
  reconnectReview?: MobileSavedConnectionTarget;
  reconnectRequirements?: InstanceLifecycleState["reconnect"];
}

function mobileInspectionRevision(value: MobileResumeInspection): string {
  return createHash("sha256").update(JSON.stringify([mobileResumeRevision(value.attachment), value.reconnectRequirements ?? []])).digest("hex");
}

function mobileResumeLifecycleRevision(state: InstanceLifecycleState | undefined): string {
  // Status reads advance their presentation revision/time even without an
  // authority change. Bind only the actual saved-turn/queue operands.
  return createHash("sha256").update(JSON.stringify([state?.brainId, state?.phase, state?.learnedRuntimeResident,
    state?.resume, state?.resumeCompatibility, state?.inheritedExecutions, state?.reconnect])).digest("hex");
}

function mobileResumeRevision(attachment: InstanceResumeAttachment): string {
  const { brainId, inheritedExecutionId, frontier, companionResuspensionSha256, publishedText, input } = attachment;
  return createHash("sha256").update(JSON.stringify([brainId, inheritedExecutionId, companionResuspensionSha256,
    frontier.turnId, frontier.checkpointId, frontier.inputSha256, frontier.lastStreamSequence,
    frontier.sampledTokens, frontier.publishedTokens, frontier.phase, publishedText, input,
    attachment.priorActions, attachment.nativeAudioInput])).digest("hex");
}

interface StoredMobileDevice extends MobileGatewayDevice {
  tokenSha256: string;
}

interface MobileGatewayStore {
  schemaVersion: 1;
  devices: StoredMobileDevice[];
}

interface AuthenticatedRequest {
  device: StoredMobileDevice;
}

interface PairAttempt {
  count: number;
  resetAt: number;
}

function asErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function tokenHash(token: string): string {
  return createHash("sha256").update(token, "utf8").digest("hex");
}

function safeDeviceName(value: unknown): string {
  if (typeof value !== "string") return "Mobile device";
  return value.replace(/[\u0000-\u001f\u007f]/gu, " ").replace(/\s+/gu, " ").trim().slice(0, 80) ||
    "Mobile device";
}

function safeFileName(value: string | undefined): string {
  const decoded = (() => {
    try {
      return decodeURIComponent(value ?? "");
    } catch {
      return value ?? "";
    }
  })();
  const normalized = basename(decoded)
    .replace(/[<>:"/\\|?*\u0000-\u001f]/gu, "-")
    .replace(/[. ]+$/gu, "")
    .slice(0, 180);
  return normalized || `mobile-experience-${Date.now()}.bin`;
}

function requireId(value: string | undefined, label: string): string {
  if (!value || !SAFE_ID.test(value)) throw new HttpError(400, `Invalid ${label}.`);
  return value;
}

function historyInteger(url: URL, name: string, maximum: number): number | undefined {
  const values = url.searchParams.getAll(name);
  if (!values.length) return undefined;
  const value = values[0]!;
  const number = Number(value);
  if (values.length !== 1 || !/^[1-9]\d*$/u.test(value) || !Number.isSafeInteger(number) || number > maximum) {
    throw new HttpError(400, `Invalid history ${name}.`);
  }
  return number;
}

class HttpError extends Error {
  constructor(
    readonly status: number,
    message: string
  ) {
    super(message);
  }
}

class NdjsonWriter {
  private pending = Promise.resolve();
  private queuedBytes = 0;
  private failed: Error | undefined;

  constructor(
    private readonly response: ServerResponse,
    private readonly abort: () => void,
    private readonly output: NetworkChatOutputScope
  ) {}

  write(value: unknown): Promise<void> {
    const event = value && typeof value === "object" && (value as { type?: unknown }).type === "stream"
      ? (value as { event?: ChatStreamEvent }).event : undefined;
    const owned = event ? this.output.early(event) : undefined;
    if (owned) {
      // Private participant registration happened synchronously, before this
      // await/queue and before any full-prefix JSON/network copy exists.
      this.pending = this.pending.then(() => owned.write()).catch(error => {
        this.failed = error instanceof Error ? error : new Error(String(error));
        this.abort(); this.response.destroy(this.failed); throw this.failed;
      });
      return this.pending;
    }
    const projected = event?.type === "chat-action"
      ? { type: "stream", event: { ...event, actionEvent: mobileActionEventForTurnStream(event.actionEvent) } } : value;
    const line = `${JSON.stringify(projected)}\n`;
    const bytes = Buffer.byteLength(line);
    this.queuedBytes += bytes;
    if (this.queuedBytes > STREAM_BUFFER_LIMIT) {
      this.failed = new Error("The mobile receiver could not keep up with the neural stream.");
      this.abort();
      return Promise.reject(this.failed);
    }
    this.pending = this.pending.then(async () => {
      if (this.failed) throw this.failed;
      if (this.response.destroyed || this.response.writableEnded) {
        throw new Error("The mobile stream closed.");
      }
      if (!this.response.write(line)) await once(this.response, "drain");
      this.queuedBytes -= bytes;
    }).catch((error: unknown) => {
      this.failed = error instanceof Error ? error : new Error(String(error));
      this.abort();
      throw this.failed;
    });
    return this.pending;
  }

  async end(): Promise<void> {
    await this.pending;
    await this.output.finish();
  }
  writeResult(result: ChatResult, service: MobileBrainService): Promise<void> {
    if (!chatOutputCustodyFor(result)) {
      const replyTurnId = result.brainMessage.turnId;
      if (result.brain.id !== this.output.brainId || (replyTurnId !== undefined && replyTurnId !== this.output.turnId)) {
        throw new Error("Studio returned a completion for another brain or turn.");
      }
      // Legacy messages may lack a stored turn ID. The envelope still belongs
      // to the authenticated request that initiated this specific action.
      return this.write({ type: "result", turnId: this.output.turnId,
        humanMessage: result.humanMessage, brainMessage: result.brainMessage,
        actionEvents: result.actionEvents?.map(mobileActionEventForTurnStream) ?? [] });
    }
    if (!service.holdChatOutputForPresentation) throw new Error("Network reply requires its actual Main recovery owner.");
    const original = this.pending;
    // `terminal` registers its actual terminal participant BEFORE awaiting
    // this previous queue. It never races a desktop/source close.
    this.pending = this.output.terminal(result, { holdChatOutputForPresentation:
      service.holdChatOutputForPresentation.bind(service) }, original);
    return this.pending;
  }
  async closeOwned(): Promise<void> {
    if (!this.response.writableFinished && !this.response.destroyed) this.response.destroy();
    await this.pending.catch(() => undefined); await this.output.finish();
  }
}

function jsonResponse(response: ServerResponse, status: number, value: unknown): void {
  const body = JSON.stringify(value);
  response.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "content-length": Buffer.byteLength(body),
    "cache-control": "no-store",
    "x-content-type-options": "nosniff"
  });
  response.end(body);
}

async function readJson(request: IncomingMessage, admit?: (bytes: number) => Promise<void>): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  let bytes = 0;
  for await (const rawChunk of request) {
    const chunk = Buffer.isBuffer(rawChunk) ? rawChunk : Buffer.from(rawChunk);
    bytes += chunk.length;
    if (!Number.isSafeInteger(bytes)) throw new HttpError(413, "The JSON request is too large.");
    if (admit) await admit(bytes * 12 + 65_536);
    else if (bytes > JSON_BODY_LIMIT) throw new HttpError(413, "The JSON request is too large.");
    chunks.push(chunk);
  }
  let value: unknown;
  try {
    value = JSON.parse(Buffer.concat(chunks).toString("utf8"));
  } catch {
    throw new HttpError(400, "The request body must be valid JSON.");
  }
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new HttpError(400, "The request body must be a JSON object.");
  }
  return value as Record<string, unknown>;
}

function requestHost(request: IncomingMessage): string {
  const raw = request.headers.host;
  if (!raw || raw.length > 300) throw new HttpError(400, "A valid Host header is required.");
  try {
    return new URL(`http://${raw}`).hostname.replace(/^\[|\]$/gu, "").toLocaleLowerCase();
  } catch {
    throw new HttpError(400, "The Host header is invalid.");
  }
}

function lanIpv4Addresses(): string[] {
  const values = new Set<string>();
  for (const entries of Object.values(networkInterfaces())) {
    for (const entry of entries ?? []) {
      if (!entry.internal && entry.family === "IPv4") values.add(entry.address);
    }
  }
  return [...values];
}

function localBaseUrls(
  port: number,
  allowLan: boolean,
  certificateSha256?: string,
  lanAddresses: string[] = lanIpv4Addresses()
): string[] {
  if (!allowLan) {
    return [`http://127.0.0.1:${port}`, `http://10.0.2.2:${port}`];
  }
  if (!certificateSha256) throw new Error("LAN mobile access requires a TLS identity.");
  return [...new Set(["127.0.0.1", "10.0.2.2", ...lanAddresses])].map(
    (address) => `https://${address}:${port}/#sha256=${certificateSha256}`
  );
}

/**
 * Opt-in companion transport. It exposes the existing BrainService and
 * ChatActionController; it never instantiates or copies a model.
 */
export class MobileGateway {
  private ideSessionBridge?: IdeSessionBridge;

  attachIdeSessionBridge(bridge: IdeSessionBridge): void {
    if (this.ideSessionBridge) throw new Error("The IDE session bridge is already attached.");
    this.ideSessionBridge = bridge;
  }
  private readonly agentPairings = new Map<string, AbortController>();
  private readonly forkReviews = new Map<string, { id: string; brainId: string; expiresAt: number }>();
  private readonly nativeMergeReviews = new Map<string, { id: string; expiresAt: number; review: CompanionNativeMergePreview }>();
  private liveObservations?: CompanionLiveObservations;
  private companionMedia?: CompanionMedia;
  private companionAccess?: CompanionAccess;
  private companionRouterActivity?: CompanionRouterActivity;
  private readonly pendingAccessRequests = new Map<AbortController, string>();
  private readonly inheritedConnectionReviews = new Map<string, { token: string; brainId: string; target: MobileSavedConnectionTarget; resumeRevision: string; expiresAt: number }>();
  private inheritedResumeDialogOpen = false;
  private readonly pairedResumeReviews = new Map<string, { token: string; brainId: string; kind: "file" | "turn" | "connection";
    revision: string; page: number; text: string; expiresAt: number }>();
  private readonly reviewedResumeTurns = new Map<string, string>();
  private savedConnectionHost?: MobileSavedConnectionHost;
  private spillDrivePicker?: (review: { brainId: string; brainName: string; deviceName: string; directories?: string[] },
    guard: ResourceConfigurationGuard) => Promise<readonly string[] | null>;
  private readonly spillDirectoryReviews = new CompanionSpillDirectories();
  private readonly questionReviews = new Map<string, { token: string; requestSha256: string; expiresAt: number; signal: AbortSignal }>();
  private spillDriveReview?: AbortController;
  private readonly combinedMapViewports = new CompanionCombinedViewports();

  attachCompanionAccess(host: CompanionAccessHost): void {
    if (this.companionAccess) throw new Error("The companion access host is already attached.");
    this.companionAccess = new CompanionAccess(host);
  }

  attachCompanionSpillPicker(picker: NonNullable<MobileGateway["spillDrivePicker"]>): void {
    if (this.spillDrivePicker) throw new Error("The companion spill drive picker is already attached.");
    this.spillDrivePicker = picker;
  }

  attachCompanionSavedConnectionReview(host: MobileSavedConnectionHost): void {
    if (this.savedConnectionHost) throw new Error("The companion saved connection host is already attached.");
    this.savedConnectionHost = host;
  }

  attachRouterActivity(host: CompanionRouterActivityHost): void {
    if (this.companionRouterActivity) throw new Error("The companion router activity host is already attached.");
    this.companionRouterActivity = new CompanionRouterActivity(host);
  }

  attachCompanionMedia(host: CompanionMediaHost): void {
    if (this.companionMedia) throw new Error("The companion media host is already attached.");
    this.companionMedia = new CompanionMedia(host);
  }

  attachLiveObservations(host: CompanionObservationHost): void {
    if (this.liveObservations) throw new Error("The companion observation host is already attached.");
    this.liveObservations = new CompanionLiveObservations(host);
  }

  private readonly turnOwners = new Map<string, { deviceId: string; admitted: boolean }>();
  private readonly pendingReviewOwners = new Map<string, { brainId: string; turnId: string; actionEventId: string;
    deviceId: string; expiresAt: number }>();
  private readonly lifecycleOperations = new Set<string>();
  private brainSettingsHost?: Pick<BrainSettingsBridge, "inspectCompanion" | "applyCompanion">;
  private readonly stagedTaskFiles = new Map<string, { brainId: string; deviceId: string; busy: boolean }>();
  private readonly mobileBuilds = new Set<string>();
  private readonly busyBuildMaterials = new Set<string>();
  private readonly mobileMerges = new Set<string>();
  private server: HttpServer | HttpsServer | undefined;
  private port: number | undefined;
  private allowLan = false;
  private pairingCode: string | undefined;
  private pairingExpiresAt = 0;
  private loaded = false;
  private devices: StoredMobileDevice[] = [];
  private readonly browserSessions = new Map<string, { origin: string; expiresAt: number;
    timer: NodeJS.Timeout; responses: Set<ServerResponse> }>();
  private readonly pairAttempts = new Map<string, PairAttempt>();
  private tlsIdentity: MobileTlsIdentity | undefined;
  private allowedHosts = new Set<string>();
  private lanAddresses: string[] = [];

  constructor(
    private readonly repository: MobileRepository,
    private readonly service: MobileBrainService,
    private readonly actions: MobileActions,
    private readonly isInitializing: (brainId: string) => boolean = () => false,
    private readonly diskSpaceReader?: DiskSpaceReader,
    private readonly resumeNative?: (attachment: InstanceResumeAttachment, signal: AbortSignal, admit: () => Promise<void>) => Promise<ChatResult>,
    private readonly questions?: Pick<UserQuestionService, "list" | "get" | "respond">,
    private readonly taskFiles?: Pick<TaskAttachmentService, "stagePaths" | "remove">,
    private readonly archives?: MobileArchives,
    private readonly inheritedResumeFiles?: MobileInheritedFilesHost,
    private readonly evolution?: MobileEvolutionHost,
    private readonly inspectDeviceTopology?: () => Promise<DeviceResourceTopology>,
    private readonly agents?: MobileAgentsHost
  ) {}

  private get storePath(): string {
    return join(this.repository.root, "mobile-pairing.json");
  }

  attachBrainSettings(host: Pick<BrainSettingsBridge, "inspectCompanion" | "applyCompanion">): void {
    this.brainSettingsHost = host;
  }

  private async loadStore(): Promise<void> {
    if (this.loaded) return;
    this.loaded = true;
    try {
      const parsed = JSON.parse(await readFile(this.storePath, "utf8")) as MobileGatewayStore;
      if (parsed.schemaVersion !== 1 || !Array.isArray(parsed.devices)) return;
      this.devices = parsed.devices.filter((device) =>
        typeof device?.id === "string" &&
        SAFE_ID.test(device.id) &&
        typeof device.name === "string" &&
        typeof device.createdAt === "string" &&
        typeof device.lastSeenAt === "string" &&
        typeof device.tokenSha256 === "string" &&
        /^[a-f0-9]{64}$/u.test(device.tokenSha256)
      );
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") {
        console.warn("Mobile pairing store could not be read:", asErrorMessage(error));
      }
    }
  }

  private storeWrites = Promise.resolve();

  private saveStore(): Promise<void> {
    // A last-seen write must never rename an older pairing snapshot after a revocation.
    const saving = this.storeWrites.then(async () => {
      await mkdir(this.repository.root, { recursive: true });
      const temporary = `${this.storePath}.${randomUUID()}.tmp`;
      await writeFile(
        temporary,
        JSON.stringify({ schemaVersion: 1, devices: this.devices.filter(row => !this.browserSessions.has(row.id)) } satisfies MobileGatewayStore, null, 2),
        { encoding: "utf8", mode: 0o600, flag: "wx" }
      );
      await rename(temporary, this.storePath);
    });
    this.storeWrites = saving.catch(() => undefined);
    return saving;
  }

  private publicDevices(): MobileGatewayDevice[] {
    return this.devices.map(({ tokenSha256: _secret, ...device }) => ({ ...device }));
  }

  private retireBrowserSession(id: string, reply?: ServerResponse): Promise<void> | undefined {
    const session = this.browserSessions.get(id);
    if (!session) return;
    clearTimeout(session.timer);
    this.devices = this.devices.filter(device => device.id !== id);
    this.browserSessions.delete(id);
    this.retireAgentPairing(id);
    for (const response of session.responses) if (response !== reply && !response.writableEnded) response.destroy();
    session.responses.clear();
    this.discardUnboundTaskFiles(id);
    this.companionMedia?.revoke(id);
    return Promise.all([this.liveObservations?.cancelDevice(id), this.companionRouterActivity?.cancelDevice(id)]).then(() => undefined);
  }

  private retireAgentPairing(deviceId: string): void {
    this.combinedMapViewports.retire(deviceId);
    this.forkReviews.delete(deviceId);
    this.nativeMergeReviews.delete(deviceId);
    this.pairedResumeReviews.delete(deviceId);
    this.reviewedResumeTurns.delete(deviceId);
    this.inheritedConnectionReviews.delete(deviceId);
    this.agentPairings.get(deviceId)?.abort(new Error("The companion pairing is no longer valid."));
    this.agentPairings.delete(deviceId);
  }

  private discardUnboundTaskFiles(deviceId: string): void {
    if (!this.taskFiles) return;
    for (const [id, file] of this.stagedTaskFiles) {
      if (file.deviceId !== deviceId || file.busy) continue;
      this.stagedTaskFiles.delete(id);
      // The store independently refuses to remove a handle that was bound.
      void this.taskFiles.remove(file.brainId, id).catch(() => undefined);
    }
  }

  private extendBrowserSession(id: string): void {
    const session = this.browserSessions.get(id);
    if (!session) return;
    clearTimeout(session.timer);
    session.expiresAt = Date.now() + BROWSER_SESSION_LIFETIME_MS;
    session.timer = setTimeout(() => {
      if (session.responses.size) this.extendBrowserSession(id);
      else void this.retireBrowserSession(id);
    }, BROWSER_SESSION_LIFETIME_MS).unref();
  }

  async status(): Promise<MobileGatewayStatus> {
    await this.loadStore();
    return {
      schemaVersion: 1,
      protocolVersion: 2,
      state: this.server ? "listening" : "stopped",
      allowLan: this.server ? this.allowLan : false,
      transportSecurity: !this.server
        ? "stopped"
        : this.allowLan
          ? "certificate-pinned-tls"
          : "loopback-http",
      ...(this.server && this.port
        ? {
            port: this.port,
            baseUrls: localBaseUrls(
              this.port,
              this.allowLan,
              this.tlsIdentity?.certificateSha256,
              this.lanAddresses
            ),
            ...(this.tlsIdentity
              ? { certificateSha256: this.tlsIdentity.certificateSha256 }
              : {})
          }
        : { baseUrls: [] }),
      devices: this.publicDevices()
    };
  }

  async startPairing(request: MobileGatewayStartRequest): Promise<MobilePairingSession> {
    if (typeof request !== "object" || request === null || typeof request.allowLan !== "boolean") {
      throw new Error("Invalid mobile gateway request.");
    }
    await this.loadStore();
    if (this.server && request.allowLan !== this.allowLan) await this.stop();
    if (!this.server) await this.listen(request.allowLan);
    this.pairingCode = String(randomInt(0, 1_000_000)).padStart(6, "0");
    this.pairingExpiresAt = Date.now() + PAIRING_LIFETIME_MS;
    const status = await this.status();
    if (status.state !== "listening") throw new Error("Mobile gateway did not start.");
    return {
      ...status,
      state: "listening",
      code: this.pairingCode,
      expiresAt: new Date(this.pairingExpiresAt).toISOString()
    };
  }

  private async listen(allowLan: boolean): Promise<void> {
    const handler = (request: IncomingMessage, response: ServerResponse): void => {
      void this.handle(request, response).catch((error: unknown) => {
        if (response.destroyed || response.writableEnded) return;
        const status = error instanceof HttpError || error instanceof IdeSessionError || error instanceof CompanionObservationError ||
          error instanceof CompanionMediaError ? error.status : 500;
        jsonResponse(response, status, {
          error: status === 500 ? "The mobile gateway could not complete this request." : asErrorMessage(error)
        });
        if (status === 500) console.error("Mobile gateway request failed:", error);
      });
    };
    const lanAddresses = allowLan ? lanIpv4Addresses() : [];
    const tlsIdentity = allowLan
      ? await loadOrCreateMobileTlsIdentity(this.repository.root, lanAddresses)
      : undefined;
    const server = tlsIdentity
      ? createHttpsServer({
          key: tlsIdentity.privateKeyPem,
          cert: tlsIdentity.certificatePem,
          minVersion: "TLSv1.2"
        }, handler)
      : createHttpServer(handler);
    server.on("clientError", (_error, socket) => socket.destroy());
    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, allowLan ? "0.0.0.0" : "127.0.0.1", () => {
        server.off("error", reject);
        resolve();
      });
    });
    const address = server.address();
    if (!address || typeof address === "string") {
      server.close();
      throw new Error("Mobile gateway did not receive a TCP port.");
    }
    this.server = server;
    this.port = address.port;
    this.allowLan = allowLan;
    this.tlsIdentity = tlsIdentity;
    this.lanAddresses = lanAddresses;
    this.allowedHosts = new Set([
      "localhost",
      "127.0.0.1",
      "::1",
      "10.0.2.2",
      ...lanAddresses
    ]);
  }

  async stop(): Promise<MobileGatewayStatus> {
    this.pairingCode = undefined;
    this.pairingExpiresAt = 0;
    const server = this.server;
    this.server = undefined;
    this.port = undefined;
    this.allowLan = false;
    this.tlsIdentity = undefined;
    this.lanAddresses = [];
    this.allowedHosts.clear();
    const retiredRouter = this.companionRouterActivity?.cancelDevice();
    for (const id of this.browserSessions.keys()) void this.retireBrowserSession(id);
    for (const id of this.agentPairings.keys()) this.retireAgentPairing(id);
    this.combinedMapViewports.retire();
    for (const request of this.pendingAccessRequests.keys()) request.abort(new Error("The companion gateway stopped."));
    this.forkReviews.clear();
    if (server) {
      server.closeAllConnections?.();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
    await Promise.all([this.liveObservations?.cancelDevice(), retiredRouter]);
    this.companionMedia?.revoke();
    return this.status();
  }

  async revoke(deviceId: string): Promise<MobileGatewayStatus> {
    requireId(deviceId, "device id");
    await this.loadStore();
    const browserRetirement = this.retireBrowserSession(deviceId);
    if (browserRetirement) {
      await browserRetirement;
      return this.status();
    }
    const next = this.devices.filter((device) => device.id !== deviceId);
    if (next.length === this.devices.length) throw new Error("The paired device was not found.");
    this.devices = next;
    this.retireAgentPairing(deviceId);
    for (const [request, owner] of this.pendingAccessRequests) if (owner === deviceId)
      request.abort(new Error("The companion pairing was revoked."));
    this.companionMedia?.revoke(deviceId);
    await Promise.all([this.saveStore(), this.liveObservations?.cancelDevice(deviceId), this.companionRouterActivity?.cancelDevice(deviceId)]);
    return this.status();
  }

  private validateHost(request: IncomingMessage): void {
    const host = requestHost(request);
    if (host === "localhost" || host === "127.0.0.1" || host === "::1" || host === "10.0.2.2") {
      return;
    }
    if (
      !this.allowLan ||
      isIP(host) === 0 ||
      !this.allowedHosts.has(host)
    ) throw new HttpError(421, "This host is not permitted.");
    if (!(request.socket as TLSSocket).encrypted || !this.tlsIdentity) {
      throw new HttpError(426, "LAN companion access requires certificate-pinned TLS.");
    }
  }

  private async authenticate(request: IncomingMessage, response: ServerResponse, browserOrigin?: string): Promise<AuthenticatedRequest> {
    const authorization = request.headers.authorization;
    if (!authorization?.startsWith("Bearer ")) throw new HttpError(401, "Pair this device first.");
    const token = authorization.slice(7).trim();
    if (!/^[A-Za-z0-9_-]{40,100}$/u.test(token)) throw new HttpError(401, "Invalid mobile token.");
    const hash = tokenHash(token);
    const device = this.devices.find((entry) => entry.tokenSha256 === hash);
    if (!device) throw new HttpError(401, "This mobile pairing is no longer valid.");
    const browser = this.browserSessions.get(device.id);
    if (browser?.origin !== browserOrigin || browser && browser.expiresAt <= Date.now())
      throw new HttpError(401, "This pairing is not valid for this companion connection.");
    device.lastSeenAt = new Date().toISOString();
    if (browser) {
      browser.responses.add(response);
      this.extendBrowserSession(device.id);
      response.once("close", () => {
        browser.responses.delete(response);
        this.extendBrowserSession(device.id);
      });
    } else {
      await this.saveStore();
      if (!this.devices.includes(device)) throw new HttpError(401, "This mobile pairing is no longer valid.");
    }
    return { device };
  }

  private checkPairRate(request: IncomingMessage): void {
    const key = request.socket.remoteAddress ?? "unknown";
    const now = Date.now();
    const current = this.pairAttempts.get(key);
    const attempt = !current || current.resetAt <= now
      ? { count: 0, resetAt: now + PAIRING_LIFETIME_MS }
      : current;
    attempt.count += 1;
    this.pairAttempts.set(key, attempt);
    if (attempt.count > 10) throw new HttpError(429, "Too many pairing attempts. Start a new pairing session.");
  }

  private async pair(request: IncomingMessage, response: ServerResponse, browserOrigin?: string): Promise<void> {
    this.checkPairRate(request);
    const value = await readJson(request);
    if (
      !this.pairingCode ||
      this.pairingExpiresAt <= Date.now() ||
      typeof value.code !== "string" ||
      value.code !== this.pairingCode
    ) {
      throw new HttpError(401, "The pairing code is invalid or expired.");
    }
    const now = new Date().toISOString();
    const token = randomBytes(32).toString("base64url");
    const device: StoredMobileDevice = {
      id: randomUUID(),
      name: safeDeviceName(value.deviceName),
      createdAt: now,
      lastSeenAt: now,
      tokenSha256: tokenHash(token)
    };
    if (browserOrigin) {
      const timer = setTimeout(() => void this.retireBrowserSession(device.id), BROWSER_SESSION_LIFETIME_MS).unref();
      this.browserSessions.set(device.id, { origin: browserOrigin, timer,
        expiresAt: Date.now() + BROWSER_SESSION_LIFETIME_MS, responses: new Set() });
    }
    this.devices.push(device);
    this.pairingCode = undefined;
    this.pairingExpiresAt = 0;
    if (!browserOrigin) await this.saveStore();
    const { tokenSha256: _secret, ...publicDevice } = device;
    jsonResponse(response, 201, {
      schemaVersion: 1,
      protocolVersion: 2,
      token,
      device: publicDevice,
      ...(this.tlsIdentity
        ? { certificateSha256: this.tlsIdentity.certificateSha256 }
        : {})
    });
  }

  private async listBrains(response: ServerResponse): Promise<void> {
    const summaries = await this.repository.list();
    const brains = await Promise.all(summaries.map(async (summary) => {
      const brain = await this.repository.get(summary.id);
      const architecture = brainArchitectureChoice(brain.config);
      return {
        id: summary.id,
        name: summary.name,
        updatedAt: summary.updatedAt,
        preset: summary.preset,
        generation: summary.generation,
        readiness: brain.readiness.state,
        architectureChoice: architecture,
        architectureLabel: architecture === "mini"
          ? miniArchitectureLabel(summary.miniBpw ?? miniBpwForArchitecture(brain.config), summary.miniBpwPresets)
          : architectureChoiceLabel(architecture)
      };
    }));
    jsonResponse(response, 200, { schemaVersion: 1, brains });
  }

  private async requireReadyBrain(brainId: string): Promise<BrainDocument> {
    const brain = await this.repository.get(brainId);
    if (brain.readiness.state !== "ready" || this.isInitializing(brainId)) {
      throw new HttpError(409, "This mind is still completing its initial learning.");
    }
    return brain;
  }

  private async admitCompanionMetadata(bytes: number, purpose: string): Promise<void> {
    if (!Number.isSafeInteger(bytes) || bytes < 0) throw new HttpError(409, "The companion metadata size is unavailable.");
    if (this.repository.admitMetadataTransfer) return this.repository.admitMetadataTransfer(bytes, purpose);
    // Metadata-only adapters used by embedded hosts and focused fixtures have
    // no neural allocator. They still must fit real current process/OS RAM.
    const heap = getHeapStatistics(), heapHeadroom = heap.heap_size_limit - heap.used_heap_size;
    if (bytes > Math.min(freemem() / 4, heapHeadroom / 2))
      throw new HttpError(409, "Not enough current memory for this companion metadata review.");
  }

  private async accessControls(request: IncomingMessage, response: ServerResponse, brainId: string,
    pluginId: string | undefined, device: StoredMobileDevice, listener: HttpServer | HttpsServer | undefined,
    detail?: { kind: "source"; contentSha256: string } | { kind: "settings" } | { kind: "auth"; authenticationId: string }): Promise<void> {
    const access = this.companionAccess;
    if (!access) throw new HttpError(404, "Plugin and tool permission controls are unavailable on this Studio host.");
    const pairingCurrent = () => {
      const browser = this.browserSessions.get(device.id);
      if (!listener || listener !== this.server || !this.devices.includes(device) ||
          browser && browser.expiresAt <= Date.now()) throw new HttpError(409, "The companion pairing is no longer valid.");
    };
    const current = () => {
      pairingCurrent();
      if (response.destroyed) throw new HttpError(409, "The companion closed the access review.");
    };
    const brain = await this.requireReadyBrain(brainId);
    if (brain.id !== brainId) throw new HttpError(409, "The selected brain changed.");
    const controller = new AbortController();
    const abort = () => controller.abort(new Error("The companion closed the access review."));
    response.once("close", abort);
    try {
      current();
      let result: unknown;
      const socket = request.socket as typeof request.socket & { encrypted?: boolean };
      const trustedCredentialTransport = socket.encrypted === true ||
        !this.allowLan && ["127.0.0.1", "::1", "::ffff:127.0.0.1"].includes(socket.remoteAddress ?? "");
      if (request.method === "GET") {
        if (detail?.kind === "source" && pluginId) result = await access.pluginSource(brainId, pluginId, detail.contentSha256);
        else if (detail?.kind === "settings") result = await access.settingsCatalog(brainId, controller.signal, current);
        else if (detail?.kind === "auth") {
          if (!trustedCredentialTransport) throw new HttpError(409, "Provider sign-in needs a pinned HTTPS or same-device connection.");
          result = await access.authenticationStatus(brainId, device.id, detail.authenticationId);
        }
        else result = pluginId ? await access.inspectPlugin(brainId, pluginId) : await access.inspect(brainId, brain);
      }
      else {
        const body = await readJson(request, bytes => this.admitCompanionMetadata(bytes, "receive companion settings source"));
        if (this.spillDriveReview) throw new HttpError(409, "Finish the current Studio drive review first.");
        this.pendingAccessRequests.set(controller, device.id);
        // A paged exact-source review and sign-in outlive an individual HTTP
        // response, but never their authenticated paired-device lifetime.
        const pairing = { signal: this.agentPairing(device.id).signal, assertCurrent: pairingCurrent };
        result = await access.change(brain, device, body, current, controller.signal, trustedCredentialTransport, pairing);
      }
      current();
      await this.admitCompanionMetadata(Buffer.byteLength(JSON.stringify(result)) * 8 + 65_536,
        "send companion settings metadata");
      current();
      jsonResponse(response, 200, result);
    } catch (error) {
      if (response.destroyed) return;
      if (error instanceof HttpError) throw error;
      if (error instanceof CompanionAccessError) throw new HttpError(error.status, error.message);
      // Plugin/policy errors can contain local paths, package contents or names.
      throw new HttpError(409, "Studio could not confirm this access selection. Refresh or check the local Studio controls.");
    } finally {
      response.off("close", abort);
      this.pendingAccessRequests.delete(controller);
    }
  }

  private async agentManagement(request: IncomingMessage, response: ServerResponse, brainId: string, deviceId: string,
    server: HttpServer | HttpsServer | undefined): Promise<void> {
    const host = this.agents;
    if (!host) throw new HttpError(404, "Agent controls are unavailable on this Studio host.");
    const requirePairing = async () => {
      const browser = this.browserSessions.get(deviceId);
      if (!server || this.server !== server || !this.devices.some(device => device.id === deviceId) ||
          browser && browser.expiresAt <= Date.now()) throw new HttpError(409, "The pairing is no longer valid.");
    };
    const command = request.method === "POST" ? checkedMobileAgentCommand(await readJson(request)) : undefined;
    if (request.method === "POST" && !command) throw new HttpError(400, "Confirm the exact supported agent action.");
    try {
      const selected = await this.requireReadyBrain(brainId);
      if (selected.id !== brainId) throw new Error("The saved brain did not match the selected owner.");
      await requirePairing();
      const identity = { schemaVersion: 1, brainId };
      if (!command) {
        const [native, jobs, helpers, canMessage] = await Promise.all([
          host.native.list(brainId), host.native.jobs(brainId), host.helper.list(brainId), host.native.canMessage(brainId)
        ]);
        const direct = native.filter(row => row.parentId === brainId && row.id !== brainId);
        const children = new Set(direct.map(row => row.id));
        await requirePairing();
        const forkReview = host.createFork && canMessage ? {
          id: randomUUID(), brainId, expiresAt: Date.now() + FORK_REVIEW_LIFETIME_MS
        } : undefined;
        if (forkReview) this.forkReviews.set(deviceId, forkReview);
        else this.forkReviews.delete(deviceId);
        jsonResponse(response, 200, { ...identity, canMessage,
          ...(canMessage && direct.length ? { canReviewMerge: true } : {}),
          ...(forkReview ? { forkReview: { id: forkReview.id, expiresAt: new Date(forkReview.expiresAt).toISOString() } } : {}),
          native: direct.map(mobileNativeAgent),
          jobs: recentMobileAgentRows(jobs.filter(row => row.parentId === brainId && children.has(row.childId))
            .map(row => mobileAgentJob(row, host.native.ownsCompanionMerge(brainId, row.id, this.agentPairings.get(deviceId)?.signal)))),
          helpers: recentMobileAgentRows(helpers.filter(row => row.brainId === brainId).map(mobileHelper)) });
      } else if (command.command === "review-native-merge") {
        this.nativeMergeReviews.delete(deviceId);
        const pairing = this.agentPairing(deviceId);
        const socket = new AbortController(), onClose = () => socket.abort();
        response.once("close", onClose);
        if (response.destroyed) onClose();
        try {
          const signal = AbortSignal.any([pairing.signal, socket.signal, AbortSignal.timeout(FORK_WORK_LIFETIME_MS)]);
          const review = await host.native.previewCompanionMerge(brainId, command.childId, { signal, assertCurrent: requirePairing });
          await requirePairing(); signal.throwIfAborted();
          if (review.parentId !== brainId || review.childId !== command.childId) throw new Error("Studio reviewed a different native merge.");
          const id = randomUUID(), expiresAt = Date.now() + FORK_REVIEW_LIFETIME_MS;
          const projected = mobileNativeMergeReview(review, id, expiresAt);
          if (projected.canApply) this.nativeMergeReviews.set(deviceId, { id, expiresAt, review });
          jsonResponse(response, 200, { ...identity, review: projected });
        } finally { response.off("close", onClose); }
      } else if (command.command === "confirm-native-merge") {
        const pending = this.nativeMergeReviews.get(deviceId);
        if (!pending || pending.id !== command.reviewId || pending.expiresAt <= Date.now() ||
            pending.review.parentId !== brainId || pending.review.childId !== command.childId)
          throw new HttpError(409, "Review this exact fork and parent before confirming a merge.");
        this.nativeMergeReviews.delete(deviceId);
        const requestId = `companion-merge-${pending.id}`;
        const job = await host.native.queueCompanionMerge(brainId, command.childId, requestId, pending.review,
          { signal: this.agentPairing(deviceId).signal, assertCurrent: requirePairing });
        if (job.parentId !== brainId || job.childId !== command.childId || job.requestId !== requestId || job.kind !== "merge")
          throw new Error("Studio returned a different merge job.");
        await requirePairing();
        if (!response.destroyed) jsonResponse(response, 202, { ...identity, job: mobileAgentJob(job, true) });
      } else if (command.command === "stop-native-merge") {
        const pairing = this.agentPairings.get(deviceId);
        if (!pairing) throw new HttpError(409, "This merge did not originate from this pairing.");
        const job = await host.native.stopCompanionMerge(brainId, command.jobId, { signal: pairing.signal, assertCurrent: requirePairing });
        if (job.parentId !== brainId || job.id !== command.jobId || job.kind !== "merge") throw new Error("Studio stopped a different merge.");
        await requirePairing();
        if (!response.destroyed) jsonResponse(response, 200, { ...identity, job: mobileAgentJob(job, true) });
      } else if (command.command === "create-native-fork") {
        const review = this.forkReviews.get(deviceId);
        if (!host.createFork || !review || review.id !== command.reviewId || review.brainId !== brainId || review.expiresAt <= Date.now())
          throw new HttpError(409, "Refresh the selected brain’s agent status before creating a fork.");
        this.forkReviews.delete(deviceId); // Never reuse an uncertain or completed save.
        const pairing = this.agentPairing(deviceId);
        const socket = new AbortController(), onClose = () => socket.abort();
        response.once("close", onClose);
        if (response.destroyed) onClose();
        const signal = AbortSignal.any([pairing.signal, socket.signal, AbortSignal.timeout(FORK_WORK_LIFETIME_MS)]);
        const assertCurrent = async () => {
          signal.throwIfAborted(); await requirePairing(); signal.throwIfAborted();
        };
        try {
          await assertCurrent();
          if (!await host.native.canMessage(brainId)) throw new Error("Agents are disabled for this brain.");
          await assertCurrent();
          const fork = await host.createFork(brainId, command.name, `companion-fork-${randomUUID()}`, { signal, assertCurrent });
          if (!SAFE_ID.test(fork.id) || fork.id === brainId || fork.name !== command.name ||
              fork.lineage.parentId !== brainId || fork.lineage.rootId !== selected.lineage.rootId ||
              fork.lineage.generation !== selected.lineage.generation + 1)
            throw new Error("Studio did not confirm a saved fork of the exact selected owner.");
          await requirePairing();
          if (!response.destroyed) jsonResponse(response, 201, { ...identity, fork: { id: fork.id, parentId: brainId, name: fork.name } });
        } finally { response.off("close", onClose); }
      } else if (command.command === "message-native") {
        const controller = this.agentPairing(deviceId);
        const requestId = "companion-" + createHash("sha256").update(JSON.stringify([deviceId, command.requestId])).digest("hex");
        const job = await host.native.messageCompanion(brainId, command.childId, { requestId, text: command.text },
          { signal: controller.signal, assertCurrent: requirePairing });
        if (job.parentId !== brainId || job.childId !== command.childId || job.requestId !== requestId || job.kind !== "message")
          throw new Error("The saved message did not match the exact selected fork.");
        await requirePairing();
        if (!response.destroyed) jsonResponse(response, 202, { ...identity, job: mobileAgentJob(job) });
      } else if (command.command === "stop-native-message") {
        const job = await host.native.stopCompanionMessage(brainId, command.jobId, requirePairing);
        if (job.parentId !== brainId || job.id !== command.jobId || job.kind !== "message") throw new Error("The stop receipt did not match the selected message.");
        await requirePairing();
        if (!response.destroyed) jsonResponse(response, 200, { ...identity, job: mobileAgentJob(job) });
      } else {
        const helper = await host.helper.cancel(brainId, command.helperId, requirePairing);
        if (helper.brainId !== brainId || helper.id !== command.helperId) throw new Error("The stop receipt did not match the selected helper.");
        await requirePairing();
        if (!response.destroyed) jsonResponse(response, 200, { ...identity, helper: mobileHelper(helper) });
      }
    } catch (error) {
      if (error instanceof HttpError) throw error;
      // Service failures can contain private paths and internal diagnostics.
      throw new HttpError(409, "Studio did not accept this agent request. Refresh the status or check agent settings on Studio.");
    }
  }

  private agentPairing(deviceId: string): AbortController {
    let pairing = this.agentPairings.get(deviceId);
    if (!pairing) { pairing = new AbortController(); this.agentPairings.set(deviceId, pairing); }
    return pairing;
  }

  private async trainingEvolution(request: IncomingMessage, response: ServerResponse, brainId: string, deviceId: string): Promise<void> {
    const host = this.evolution, server = this.server;
    if (!host) throw new HttpError(404, "Training & Evolution is unavailable on this Studio host.");
    const requirePairing = async () => {
      if (!server || this.server !== server || !this.devices.some(device => device.id === deviceId))
        throw new HttpError(409, "The pairing is no longer valid.");
    };
    await this.requireReadyBrain(brainId);
    if (request.method === "GET") {
      const runs = await host.controller.listSavedTraining(brainId);
      await requirePairing();
      jsonResponse(response, 200, { schemaVersion: 1, brainId, runs });
      return;
    }
    const review = checkedMobileEvolutionRequest(brainId, await readJson(request));
    if (!review) throw new HttpError(400, "Confirm the exact Training & Evolution action and its supported fields.");
    const admit = async (loaded: boolean) => {
      await requirePairing();
      try {
        if (host.admission) host.admission(brainId, loaded);
        else if (loaded) {
          const state = await this.service.instanceStatus?.(brainId);
          if (state?.brainId !== brainId || state.phase !== "loaded" || !state.learnedRuntimeResident || state.resume ||
              state.inheritedExecutions?.rootMutationHeld) throw new Error("No quiet loaded owner.");
        }
      } catch { throw new HttpError(409, loaded ? "Load this brain on Studio and finish its current work first." : "Finish this brain's current work on Studio first."); }
      await requirePairing();
    };
    const authority: HostActionOriginAuthority = { revision: randomUUID(), signal: new AbortController().signal,
      assertCurrent: "start" in review ? () => admit(true) : requirePairing };
    try {
      if ("start" in review) {
        const run = await host.controller.startReviewedTraining(review.start, authority);
        if (!response.destroyed) jsonResponse(response, 202, { schemaVersion: 1, brainId, runId: run.id });
      } else {
        if (review.command !== "stop") await admit(false);
        const result = await host.controller.controlSavedTraining(brainId, review.command, review.candidateId, review.revision,
          authority, () => admit(true));
        const runId = "runId" in result ? result.runId : result.id;
        if (!response.destroyed) jsonResponse(response, 200, { schemaVersion: 1, brainId, runId, candidateId: review.candidateId, state: result.state });
      }
    } catch (error) {
      if (error instanceof HttpError) throw error;
      // Controller errors may describe locations, training material, and private receipts.
      throw new HttpError(409, "Studio did not accept this Evolution action. Refresh the saved runs or review permissions and evaluation data on Studio.");
    }
  }

  private async streamChat(
    request: IncomingMessage,
    response: ServerResponse,
    brainId: string,
    deviceId: string
  ): Promise<void> {
    await this.requireReadyBrain(brainId);
    const value = await readJson(request);
    if (Object.keys(value).some(key => !["input", "turnId", "attachmentIds", "replacesTurnId"].includes(key)))
      throw new HttpError(400, "Invalid mobile chat fields.");
    const input = typeof value.input === "string" ? value.input.trim() : "";
    if (!input) throw new HttpError(400, "A non-empty chat message is required.");
    const turnId = value.turnId === undefined
      ? randomUUID()
      : requireId(typeof value.turnId === "string" ? value.turnId : undefined, "turn id");
    const predecessor = value.replacesTurnId === undefined ? undefined
      : requireId(typeof value.replacesTurnId === "string" ? value.replacesTurnId : undefined, "replaced turn id");
    if (predecessor !== undefined) {
      if (predecessor === turnId) throw new HttpError(400, "A Steer needs a distinct replacement turn.");
      this.requireTurnOwner(brainId, predecessor, deviceId);
    }
    const ids = value.attachmentIds === undefined ? [] : value.attachmentIds;
    if (!Array.isArray(ids) || ids.some(id => typeof id !== "string" || !SAFE_ID.test(id)) || new Set(ids).size !== ids.length)
      throw new HttpError(400, "Invalid task attachment identities.");
    const owned = ids.map(id => this.stagedTaskFiles.get(id));
    if (owned.some(file => !file || file.brainId !== brainId || file.deviceId !== deviceId || file.busy) ||
        !this.devices.some(device => device.id === deviceId))
      throw new HttpError(409, "An attached file is unavailable or does not belong to this device and brain.");
    for (const file of owned) file!.busy = true;
    const createdAt = new Date().toISOString();
    const metadata: ChatTurnMetadata | undefined = predecessor === undefined
      ? ids.length ? { kind: "task", source: "human", createdAt, attachmentIds: ids } : undefined
      : { kind: "steer", source: "human", createdAt, replacesTurnId: predecessor, ...(ids.length ? { attachmentIds: ids } : {}) };
    try {
      await this.streamTurn(request, response, brainId, turnId, deviceId, (signal, admit) =>
        this.actions.sendMobileTurn(brainId, input, signal, turnId, async () => {
          // The Controller has already bound these staged handles to this
          // invocation by the time it calls the mobile admission hook.
          for (const id of ids) this.stagedTaskFiles.delete(id);
          await admit();
        }, undefined, metadata), undefined, ids);
    } finally {
      for (const file of owned) file!.busy = false;
      if (!this.devices.some(device => device.id === deviceId)) this.discardUnboundTaskFiles(deviceId);
    }
  }

  private async inspectMobileResume(brainId: string, reviewedConnection?: MobileSavedConnectionTarget,
    includeFileReview = true): Promise<MobileResumeInspection | undefined> {
    const state = await this.service.instanceStatus?.(brainId);
    const lifecycleRevision = includeFileReview ? undefined : mobileResumeLifecycleRevision(state);
    const queue = state?.inheritedExecutions;
    if (state && state.brainId !== brainId) throw new HttpError(409, "The saved reply changed. Review it in Studio.");
    if (queue) {
      const pending = queue.entries.filter(entry => entry.status === "queued" || entry.status === "suspended");
      if (pending.length || queue.pending || queue.rootMutationHeld || queue.activeExecutionId !== null) {
        if (state?.resume || queue.pending !== pending.length) {
          throw new HttpError(409, "The saved reply queue needs review in Studio.");
        }
        const entry = pending[0];
        // The engine drains in committed order. Never skip a queue head.
        // A paused-again head requires its worker's exact effect-free proof.
        if (queue.format !== "omni-connected-execution-queue" ||
            queue.rootMutationHeld !== true || queue.activeExecutionId !== null || !entry ||
            !/^[a-f0-9]{64}$/.test(entry.id) || !SAFE_ID.test(entry.turnId) ||
            !this.service.instanceInheritedResumePresentation || !this.inheritedResumeFiles) {
          throw new HttpError(409, "This inherited reply needs review in Studio.");
        }
        if (state?.phase !== "loaded" || !state.learnedRuntimeResident || state.resumeCompatibility?.compatible !== true) {
          throw new HttpError(409, "Load and review the inherited reply in Studio first.");
        }
        const attached = await this.service.instanceInheritedResumePresentation(brainId, entry.id);
        const { frontier } = attached;
        if (attached.brainId !== brainId || attached.inheritedExecutionId !== entry.id || attached.hostAttached ||
            frontier.turnId !== entry.turnId || !["native-text-token-boundary", "native-private-search-boundary", "native-chat-finalization-boundary"].includes(frontier.phase) || frontier.exactSupportedResume !== true ||
            !/^[a-f0-9]{32}$/.test(frontier.checkpointId) || attached.publishedText !== entry.publishedText ||
            (entry.status === "suspended" && !/^[a-f0-9]{64}$/.test(attached.companionResuspensionSha256 ?? "")) ||
            !Array.isArray(attached.priorActions)) {
          throw new HttpError(409, "Review this inherited reply and any retained files in Studio before continuing.");
        }
        const connection = await this.inspectSavedResumeConnection(brainId, attached, state.reconnect, reviewedConnection);
        if (connection) return connection;
        if (!includeFileReview) {
          // Presentation and saved-connection inspection both await host work.
          // Do not use their earlier queue snapshot to authorize publication.
          const latest = await this.service.instanceStatus?.(brainId);
          if (mobileResumeLifecycleRevision(latest) !== lifecycleRevision)
            throw new HttpError(409, "The saved reply queue changed during exact presentation review.");
          return { attachment: attached, reconnectRequirements: latest?.reconnect };
        }
        const review = await this.inheritedResumeFiles.prepare({ brainId, executionId: entry.id }).catch(() => {
          throw new HttpError(409, "Review the current inherited reply and retained files in Studio.");
        });
        if (review && (review.brainId !== brainId || review.executionId !== entry.id || review.rootTurnId !== frontier.turnId ||
            review.frontier.checkpointId !== frontier.checkpointId || review.inputSha256 !== frontier.inputSha256)) {
          throw new HttpError(409, "The retained files belong to a different saved reply. Review it in Studio.");
        }
        if (review?.state === "review-required") {
          if (!review.files.length) {
            throw new HttpError(409, "Open the inherited reply in Studio to review its retained files.");
          }
          return { attachment: attached, fileReview: review, reconnectRequirements: state.reconnect };
        }
        return { attachment: attached, reconnectRequirements: state.reconnect };
      }
    }
    const inspected = await this.service.instanceResumePresentation?.(brainId);
    if (inspected?.brainId !== brainId || inspected.hostAttached || inspected.inheritedExecutionId) return;
    return await this.inspectSavedResumeConnection(brainId, inspected, state?.reconnect ?? [], reviewedConnection)
      ?? { attachment: inspected, reconnectRequirements: state?.reconnect ?? [] };
  }

  private async inspectSavedResumeConnection(brainId: string, attachment: InstanceResumeAttachment,
    requirements: InstanceLifecycleState["reconnect"], reviewed?: MobileSavedConnectionTarget): Promise<MobileResumeInspection | undefined> {
    // Only connection handshakes are restarted. Historical tools, subscriptions
    // and live handles remain explicitly disconnected; their warnings are part
    // of the exact saved-turn review, never silently acknowledged or replayed.
    const serverId = requirements.flatMap(item => item.kind === "remote-session"
      ? [/^mcp:connection:([a-zA-Z0-9][a-zA-Z0-9._-]{0,127})$/.exec(item.id)?.[1]].filter((id): id is string => !!id) : [])[0];
    if (!serverId) return;
    const local = reviewed?.serverId === serverId ? reviewed.local : await this.savedConnectionHost?.inspect(brainId, serverId);
    if (!local) throw new HttpError(409, "The saved connection is unavailable or changing. Review its configured access and sign-in before retrying.");
    return { attachment, reconnectReview: { serverId, local }, reconnectRequirements: requirements };
  }

  private async resumeTurn(request: IncomingMessage, response: ServerResponse, brainId: string, deviceId: string): Promise<void> {
    await this.requireReadyBrain(brainId);
    const resume = this.resumeNative;
    if (!resume || !this.service.instanceResumePresentation) throw new HttpError(404, "Mobile Resume is unavailable.");
    const value = request.method === "POST" ? await readJson(request) : undefined;
    if (value && (Object.keys(value).sort().join(",") !== (value.executionId === undefined ? "checkpointId,turnId" : "checkpointId,executionId,turnId") ||
        typeof value.checkpointId !== "string" || !/^[a-f0-9]{32}$/.test(value.checkpointId) ||
        typeof value.turnId !== "string" || !SAFE_ID.test(value.turnId) || value.executionId !== undefined &&
        (typeof value.executionId !== "string" || !/^[a-f0-9]{64}$/.test(value.executionId)))) {
      throw new HttpError(400, "Review the exact saved turn before resuming.");
    }
    if (!value) this.inheritedConnectionReviews.delete(deviceId);
    const inspected = await this.inspectMobileResume(brainId);
    const attachment = inspected?.fileReview || inspected?.reconnectReview ? undefined : inspected?.attachment;
    if (!this.devices.some(device => device.id === deviceId)) throw new HttpError(409, "The pairing was revoked.");
    if (request.method === "GET") {
      if (inspected?.reconnectReview) {
        const target = inspected.reconnectReview;
        this.agentPairing(deviceId);
        const resumeRevision = mobileInspectionRevision(inspected);
        let sourceDisclosure: unknown = { label: target.local.label, endpoint: target.local.endpoint, revision: target.local.revision };
        if (target.local.disclosure) { try { sourceDisclosure = JSON.parse(target.local.disclosure); } catch { sourceDisclosure = target.local.disclosure; } }
        const disclosure = this.pairedResumeReview(deviceId, brainId, "connection",
          createHash("sha256").update(JSON.stringify([resumeRevision, target.serverId, target.local.revision])).digest("hex"),
          JSON.stringify({ savedTurn: inspected.attachment.frontier, serverId: target.serverId, source: sourceDisclosure,
            reconnectRequirements: inspected.reconnectRequirements,
            notice: "Approve this configured connection only. Other connections are reviewed separately; historical tools, subscriptions and live handles are not replayed. This does not start the saved reply." }, null, 2));
        this.inheritedConnectionReviews.set(deviceId, { token: disclosure.id, brainId, target,
          resumeRevision, expiresAt: Date.now() + COMPANION_EXACT_REVIEW_LIFETIME_MS });
        jsonResponse(response, 200, { schemaVersion: 1, resume: null, reconnectReview: { ...disclosure, route: "connection-review" } });
        return;
      }
      if (inspected?.fileReview) {
        const { reviewSha256, files } = inspected.fileReview;
        this.agentPairing(deviceId);
        const disclosure = this.pairedResumeReview(deviceId, brainId, "file", reviewSha256,
          JSON.stringify(inspected.fileReview, null, 2));
        jsonResponse(response, 200, { schemaVersion: 1, resume: null, fileReview: { ...disclosure, fileCount: files.length } });
        return;
      }
      if (attachment && inspected && this.reviewedResumeTurns.get(deviceId) !== mobileInspectionRevision(inspected)) {
        jsonResponse(response, 200, { schemaVersion: 1, resume: null, turnReview: this.pairedResumeReview(deviceId,
          brainId, "turn", mobileInspectionRevision(inspected), JSON.stringify({ ...attachment, reconnectRequirements: inspected.reconnectRequirements,
            notice: "Review the exact saved input, published reply, historical actions and media receipt. Historical actions are not replayed; approval does not grant new tool permissions." }, null, 2)) });
        return;
      }
      jsonResponse(response, 200, { schemaVersion: 1, resume: attachment
        ? { turnId: attachment.frontier.turnId, checkpointId: attachment.frontier.checkpointId,
          ...(attachment.inheritedExecutionId ? { executionId: attachment.inheritedExecutionId } : {}) } : null });
      return;
    }
    if (inspected?.reconnectReview) throw new HttpError(409, "Review and reconnect this saved reply's exact configured app before continuing.");
    if (inspected?.fileReview) throw new HttpError(409, "Studio must approve this saved reply's retained files before it can continue.");
    if (!attachment || attachment.frontier.checkpointId !== value?.checkpointId || attachment.frontier.turnId !== value.turnId ||
        attachment.inheritedExecutionId !== value.executionId) {
      throw new HttpError(409, "The saved turn changed or is already attached in Studio. Review it before resuming.");
    }
    if (!inspected || this.reviewedResumeTurns.get(deviceId) !== mobileInspectionRevision(inspected))
      throw new HttpError(409, "Review and confirm the exact saved input before resuming.");
    await this.streamTurn(request, response, brainId, attachment.frontier.turnId, deviceId,
      (signal, admit) => resume(attachment, signal, async () => {
        if (attachment.inheritedExecutionId) {
          // The exact chat Controller now owns this turn; another user cannot
          // resume it while the learning association was opening. Never use a
          // newly observed cursor on behalf of this previously reviewed input.
          const current = await this.inspectMobileResume(brainId);
          if (!current || current.fileReview || current.reconnectReview || mobileInspectionRevision(current) !== mobileInspectionRevision(inspected)) {
            throw new Error("The inherited reply changed before its host attachment. Review it again in Studio.");
          }
        }
        signal.throwIfAborted();
        if (!this.devices.some(device => device.id === deviceId)) throw new Error("The pairing was revoked.");
        await admit();
      }), attachment.publishedText);
  }

  private pairedResumeReview(deviceId: string, brainId: string, kind: "file" | "turn" | "connection", revision: string, text: string) {
    let review = this.pairedResumeReviews.get(deviceId);
    if (!review || review.brainId !== brainId || review.kind !== kind || review.revision !== revision || review.expiresAt <= Date.now()) {
      review = { token: randomUUID(), brainId, kind, revision, text, page: 0,
        expiresAt: Date.now() + COMPANION_EXACT_REVIEW_LIFETIME_MS };
      this.pairedResumeReviews.set(deviceId, review);
    }
    const disclosure = review.text.slice(review.page * COMPANION_REVIEW_PAGE_CHARS, (review.page + 1) * COMPANION_REVIEW_PAGE_CHARS);
    return { id: review.token, disclosure, page: review.page + 1,
      pageCount: Math.max(1, Math.ceil(review.text.length / COMPANION_REVIEW_PAGE_CHARS)),
      pageSha256: createHash("sha256").update(JSON.stringify([review.token, review.revision, review.page, disclosure])).digest("hex") };
  }

  private async confirmPairedResumeReview(request: IncomingMessage, response: ServerResponse, brainId: string,
    device: StoredMobileDevice, kind: "file" | "turn", listener: HttpServer | HttpsServer | undefined) {
    const value = await readJson(request), review = this.pairedResumeReviews.get(device.id);
    const selectedPage = review?.page;
    const assertCurrent = () => {
      const browser = this.browserSessions.get(device.id);
      if (!listener || listener !== this.server || response.destroyed || !this.devices.includes(device) ||
          browser && browser.expiresAt <= Date.now() || !review || review.expiresAt <= Date.now())
        throw new HttpError(409, "The companion review expired or pairing ended.");
    };
    assertCurrent();
    if (!review || review.brainId !== brainId || review.kind !== kind || value.reviewId !== review.token || value.confirmed !== true ||
        Object.keys(value).sort().join(",") !== "confirmed,pageSha256,reviewId" ||
        value.pageSha256 !== this.pairedResumeReview(device.id, brainId, kind, review.revision, review.text).pageSha256)
      throw new HttpError(409, "Review the current exact page before confirming.");
    const current = await this.inspectMobileResume(brainId);
    assertCurrent();
    if (this.pairedResumeReviews.get(device.id) !== review || review.page !== selectedPage)
      throw new HttpError(409, "This exact page has already been confirmed or replaced.");
    if (!current || (kind === "file" ? current.fileReview?.reviewSha256 : mobileInspectionRevision(current)) !== review.revision)
      throw new HttpError(409, "The saved reply or retained manifest changed. Review it again.");
    if ((review.page + 1) * COMPANION_REVIEW_PAGE_CHARS < review.text.length) {
      review.page++;
      review.expiresAt = Date.now() + COMPANION_EXACT_REVIEW_LIFETIME_MS;
      jsonResponse(response, 200, { schemaVersion: 1, status: "more" });
      return;
    }
    // Consume before adoption so duplicate requests cannot grant authority twice.
    this.pairedResumeReviews.delete(device.id);
    if (kind === "file") {
      const exact = current.fileReview!;
      const turnRevision = mobileInspectionRevision(current);
      const verifyCurrent = async () => {
        // Revalidate the exact queue head and turn after the host's awaited
        // file verification, without preparing/re-reading those files again.
        const latest = await this.inspectMobileResume(brainId, undefined, false);
        assertCurrent();
        if (!latest || latest.reconnectReview || mobileInspectionRevision(latest) !== turnRevision)
          throw new HttpError(409, "The saved reply changed during retained-file verification. Review it again.");
      };
      const receipt = await this.inheritedResumeFiles!.approve({ brainId, reviewId: exact.reviewId,
        reviewSha256: exact.reviewSha256 }, assertCurrent, verifyCurrent);
      if (receipt.brainId !== brainId || receipt.executionId !== exact.executionId || receipt.rootTurnId !== exact.rootTurnId ||
          receipt.reviewSha256 !== exact.reviewSha256) throw new HttpError(409, "The retained-file adoption receipt differs from the reviewed manifest.");
    } else this.reviewedResumeTurns.set(device.id, review.revision);
    jsonResponse(response, 200, { schemaVersion: 1, status: "approved" });
  }

  private async requestInheritedConnectionReview(request: IncomingMessage, response: ServerResponse, brainId: string,
    device: StoredMobileDevice, listener: HttpServer | HttpsServer | undefined): Promise<void> {
    const host = this.savedConnectionHost;
    if (!host || !this.resumeNative) throw new HttpError(404, "Companion connection review is unavailable.");
    const value = await readJson(request), { reviewId, pageSha256, confirmed } = value;
    if (Object.keys(value).sort().join(",") !== "confirmed,pageSha256,reviewId" || typeof reviewId !== "string" ||
        !REVIEW_TOKEN.test(reviewId) || typeof pageSha256 !== "string" || !/^[a-f0-9]{64}$/.test(pageSha256) || confirmed !== true)
      throw new HttpError(400, "Review and explicitly confirm the current exact connection page.");
    const preview = this.inheritedConnectionReviews.get(device.id);
    if (!preview || reviewId !== preview.token || brainId !== preview.brainId || preview.expiresAt <= Date.now())
      throw new HttpError(409, "This connection review is no longer current. Check Resume again.");
    const review = this.pairedResumeReviews.get(device.id), selectedPage = review?.page;
    if (!review || review.kind !== "connection" || review.brainId !== brainId || review.token !== preview.token ||
        pageSha256 !== this.pairedResumeReview(device.id, brainId, "connection", review.revision, review.text).pageSha256)
      throw new HttpError(409, "The exact connection page changed or has already been confirmed.");
    if (this.inheritedResumeDialogOpen) throw new HttpError(409, "Another saved connection is currently reconnecting.");
    const disconnected = new AbortController(), abort = () => disconnected.abort();
    const signal = AbortSignal.any([disconnected.signal, this.agentPairing(device.id).signal, AbortSignal.timeout(COMPANION_EXACT_REVIEW_LIFETIME_MS)]);
    const assertPairing = () => {
      const browser = this.browserSessions.get(device.id);
      if (signal.aborted || !listener || listener !== this.server || response.destroyed || !this.devices.includes(device) ||
          browser && browser.expiresAt <= Date.now()) throw new HttpError(409, "The requesting companion pairing or review ended.");
    };
    const requireHead = async (known?: MobileSavedConnectionTarget) => {
      const current = await this.inspectMobileResume(brainId, known);
      assertPairing();
      if (!current?.reconnectReview || current.reconnectReview.serverId !== preview.target.serverId ||
          current.reconnectReview.local.revision !== preview.target.local.revision || mobileInspectionRevision(current) !== preview.resumeRevision)
        throw new HttpError(409, "The exact connection or saved reply changed. Check Resume again.");
      return current.reconnectReview;
    };
    this.inheritedResumeDialogOpen = true;
    response.once("close", abort);
    try {
      assertPairing();
      const brain = await this.requireReadyBrain(brainId);
      const target = await requireHead();
      if (brain.id !== brainId) throw new HttpError(409, "The selected brain changed.");
      if (this.pairedResumeReviews.get(device.id) !== review || review.page !== selectedPage)
        throw new HttpError(409, "This exact connection page was already confirmed or replaced.");
      if ((review.page + 1) * COMPANION_REVIEW_PAGE_CHARS < review.text.length) {
        review.page++; review.expiresAt = Date.now() + COMPANION_EXACT_REVIEW_LIFETIME_MS;
        jsonResponse(response, 200, { schemaVersion: 1, status: "more" }); return;
      }
      this.pairedResumeReviews.delete(device.id); this.inheritedConnectionReviews.delete(device.id);
      const assertCurrent = async () => { assertPairing(); await requireHead(target); assertPairing(); };
      await assertCurrent();
      const reconnected = await host.reconnect(brainId, target.serverId, target.local.revision, { signal, assertCurrent });
      assertPairing();
      if (!reconnected) throw new HttpError(409, "The configured host did not confirm an established connection. Review its current sign-in or access.");
      jsonResponse(response, 200, { schemaVersion: 1, status: "reconnected" });
    } catch (error) {
      if (error instanceof HttpError) throw error;
      throw new HttpError(409, "The exact saved connection did not complete. Review its current sign-in or configured access and retry; no prior tool was replayed.");
    } finally {
      this.inheritedResumeDialogOpen = false;
      response.off("close", abort);
    }
  }

  private async streamTurn(request: IncomingMessage, response: ServerResponse, brainId: string, turnId: string,
    deviceId: string, run: (signal: AbortSignal, admit: () => Promise<void>) => Promise<ChatResult>, retainedPrefix?: string,
    boundAttachmentIds: readonly string[] = []): Promise<void> {
    const key = `${brainId}\0${turnId}`;
    if (this.turnOwners.has(key)) throw new HttpError(409, "This mobile turn is already attached.");
    const controller = new AbortController();
    const owner = { deviceId, admitted: false };
    let completed = false;
    response.writeHead(200, {
      "content-type": "application/x-ndjson; charset=utf-8",
      "cache-control": "no-store",
      "x-content-type-options": "nosniff",
      connection: "keep-alive"
    });
    const output = NetworkChatOutputScope.mobile(request, response, brainId, turnId);
    const writer = new NdjsonWriter(response, () => controller.abort(), output);
    const streamListener = (event: ChatStreamEvent): void => {
      if (!owner.admitted || event.brainId !== brainId || event.turnId !== turnId) return;
      if (event.type === "chat-action") {
        const item = event.actionEvent;
        const reviewKey = `${brainId}\0${turnId}\0${item.id}`;
        if (item.state === "approval-required" && item.action.kind === "tool") {
          const expiresAt = Date.parse(item.execution?.approvalExpiresAt ?? "");
          this.pruneMobileReviews();
          const mobileReviewAvailable = Number.isFinite(expiresAt) && expiresAt > Date.now() &&
            !!this.actions.mobileActionReview?.(brainId, turnId, item.id);
          if (mobileReviewAvailable) {
            this.pendingReviewOwners.set(reviewKey, { brainId, turnId, actionEventId: item.id, deviceId, expiresAt });
          } else this.pendingReviewOwners.delete(reviewKey);
          void writer.write({ type: "stream", event: { ...event, mobileReviewAvailable } }).catch(() => undefined);
          return;
        } else {
          this.pendingReviewOwners.delete(reviewKey);
        }
      }
      void writer.write({ type: "stream", event }).catch(() => undefined);
    };
    const closeListener = (): void => {
      if (!completed) controller.abort();
    };
    this.turnOwners.set(key, owner);
    this.actions.on("stream", streamListener);
    response.once("close", closeListener);
    const admit = async (): Promise<void> => {
      if (owner.admitted) throw new Error("This mobile attachment was already admitted.");
      if (boundAttachmentIds.length) await writer.write({ type: "attachments-bound", turnId, attachmentIds: boundAttachmentIds });
      if (retainedPrefix !== undefined) {
        // Seed the resumed view before any new native tokens. Page this
        // already-authorized public text through the ordinary write budget.
        let start = 0;
        do {
          let end = Math.min(start + 16_384, retainedPrefix.length);
          const last = retainedPrefix.charCodeAt(end - 1);
          if (end < retainedPrefix.length && last >= 0xd800 && last <= 0xdbff) end--;
          await writer.write({ type: "resumed-prefix", turnId, reset: start === 0, text: retainedPrefix.slice(start, end) });
          start = end;
        } while (start < retainedPrefix.length);
      }
      controller.signal.throwIfAborted();
      owner.admitted = true;
    };
    try {
      const result = await run(controller.signal, admit);
      if (!owner.admitted) throw new Error("The mobile reply did not own the admitted host turn.");
      await writer.writeResult(result, this.service);
      completed = true;
      await writer.end();
    } catch (error) {
      if (!response.destroyed && !response.writableEnded) {
        await writer.write({
          type: "error",
          turnId,
          cancelled: controller.signal.aborted,
          error: controller.signal.aborted ? "The mobile chat turn was cancelled." : asErrorMessage(error)
        }).catch(() => undefined);
        completed = true;
        await writer.end().catch(() => response.destroy());
      }
    } finally {
      this.turnOwners.delete(key);
      this.actions.off("stream", streamListener);
      response.off("close", closeListener);
      await writer.closeOwned();
    }
  }

  private requireTurnOwner(brainId: string, turnId: string, deviceId: string): void {
    const owner = this.turnOwners.get(`${brainId}\0${turnId}`);
    if (!owner?.admitted || owner.deviceId !== deviceId ||
        !this.devices.some(device => device.id === deviceId)) {
      throw new HttpError(409, "This device does not own the active mobile reply.");
    }
  }

  private pruneMobileReviews(): void {
    const time = Date.now();
    for (const [key, item] of this.pendingReviewOwners) {
      if (item.expiresAt <= time || !this.devices.some(device => device.id === item.deviceId)) this.pendingReviewOwners.delete(key);
    }
  }

  private requireReviewOwner(brainId: string, turnId: string, actionEventId: string, deviceId: string): void {
    if (this.turnOwners.has(`${brainId}\0${turnId}`)) { this.requireTurnOwner(brainId, turnId, deviceId); return; }
    this.pruneMobileReviews();
    if (this.pendingReviewOwners.get(`${brainId}\0${turnId}\0${actionEventId}`)?.deviceId !== deviceId)
      throw new HttpError(409, "This device does not own that outstanding tool review.");
  }

  private async listMobileReviews(response: ServerResponse, brainId: string, deviceId: string): Promise<void> {
    await this.requireReadyBrain(brainId);
    this.pruneMobileReviews();
    const reviews: { actionEventId: string; turnId: string }[] = [];
    for (const [key, item] of this.pendingReviewOwners) {
      if (item.brainId !== brainId || item.deviceId !== deviceId) continue;
      if (this.actions.mobileActionReview?.(brainId, item.turnId, item.actionEventId)) {
        reviews.push({ actionEventId: item.actionEventId, turnId: item.turnId });
      } else this.pendingReviewOwners.delete(key);
    }
    jsonResponse(response, 200, { schemaVersion: 1, reviews });
  }

  private async listQuestions(response: ServerResponse, brainId: string, deviceId: string): Promise<void> {
    if (!this.questions) throw new HttpError(404, "Mobile questions are unavailable.");
    await this.requireReadyBrain(brainId);
    const pending = await this.questions.list(brainId, { status: "pending" });
    jsonResponse(response, 200, { schemaVersion: 1, questions: pending.filter(ordinaryMobileQuestion)
      .map(({ id, requestSha256, prompt, detail, mode, options, minSelections, maxSelections, allowOther, explicitResponseRequired }) => {
        let reviewToken: string | undefined;
        if (explicitResponseRequired) {
          reviewToken = randomUUID();
          this.questionReviews.set(`${deviceId}:${brainId}:${id}`, { token: reviewToken, requestSha256,
            expiresAt: Date.now() + 10 * 60_000, signal: this.agentPairing(deviceId).signal });
        }
        return { id, requestSha256, prompt, detail, mode, options, minSelections, maxSelections, allowOther,
          ...(reviewToken ? { reviewToken, explicitResponseRequired: true } : {}) };
      }) });
  }

  private async lifecycle(request: IncomingMessage, response: ServerResponse, brainId: string, deviceId: string): Promise<void> {
    const service = this.service;
    if (!service.instanceStatus || !service.loadInstance || !service.unloadInstance)
      throw new HttpError(404, "Mobile brain controls are unavailable.");
    await this.requireReadyBrain(brainId);
    const publish = (state: InstanceLifecycleState): void => {
      if (state.brainId !== brainId) throw new Error("Lifecycle response did not own the selected brain.");
      jsonResponse(response, 200, { schemaVersion: 1, phase: state.phase, revision: state.revision,
        learnedRuntimeResident: state.learnedRuntimeResident, minimumContextTokens: state.minimumContextTokens,
        canResume: Boolean(state.resume && state.resumeCompatibility?.compatible !== false),
        status: state.error?.message ?? state.waitingFor?.label ?? state.resumeCompatibility?.reason,
        reconnect: state.reconnect.map(({ kind, label, reason }) => kind === "remote-session"
          ? { kind, label: "External connection", reason: "Review the disconnected app or subscription in Studio." }
          : { kind, label, reason }) });
    };
    if (request.method === "GET") { publish(await service.instanceStatus(brainId)); return; }
    const body = await readJson(request);
    const { revision, operation } = body;
    if (Object.keys(body).sort().join(",") !== "operation,revision" || typeof revision !== "number" ||
        !Number.isSafeInteger(revision) || revision < 0 || (operation !== "load" && operation !== "unload")) {
      throw new HttpError(400, "Review the current brain before requesting Load or Unload.");
    }
    if (this.lifecycleOperations.has(brainId)) throw new HttpError(409, "This brain already has a pending mobile lifecycle operation.");
    this.lifecycleOperations.add(brainId);
    try {
      const state = await service.instanceStatus(brainId);
      if (state.brainId !== brainId || state.revision !== revision || !this.devices.some(device => device.id === deviceId))
        throw new HttpError(409, "The brain state changed. Refresh its controls.");
      if (operation === "load" ? state.learnedRuntimeResident || !["unloaded", "suspended", "error"].includes(state.phase)
        : !state.learnedRuntimeResident || state.phase !== "loaded") {
        throw new HttpError(409, "This brain is not ready for that operation.");
      }
      publish(operation === "load" ? await service.loadInstance(brainId, state.resume?.checkpointId) : await service.unloadInstance(brainId));
    } catch (error) {
      if (error instanceof HttpError) throw error;
      throw new HttpError(409, asErrorMessage(error));
    } finally { this.lifecycleOperations.delete(brainId); }
  }

  private async resources(request: IncomingMessage, response: ServerResponse, brainId: string, device: StoredMobileDevice): Promise<void> {
    const service = this.service;
    if (!service.updateConfig || !service.instanceStatus) throw new HttpError(404, "Mobile resource controls are unavailable.");
    const listener = this.server;
    const requireCurrent = () => {
      const browser = this.browserSessions.get(device.id);
      if (!listener || this.server !== listener || response.destroyed || !this.devices.includes(device) ||
          browser && browser.expiresAt <= Date.now()) throw new HttpError(409, "The companion pairing is no longer valid.");
    };
    const brain = await this.requireReadyBrain(brainId);
    const state = await service.instanceStatus(brainId);
    requireCurrent();
    if (brain.id !== brainId || state.brainId !== brainId) throw new Error("Resource settings lost the selected brain.");
    const config = brain.config, configSha256 = resourceConfigurationHash(config);
    const minimum = Math.max(8, state.minimumContextTokens ?? 8);
    const systemRam = (value: BrainConfig) => value.deviceResources?.allocations.find(entry => entry.deviceId === "ram:system");
    const project = (value: BrainConfig) => {
      const ram = systemRam(value);
      return { schemaVersion: 1, configSha256: resourceConfigurationHash(value),
        mode: value.systemRamMode, percent: value.systemRamSharePercent,
        contextTokens: value.contextWindowTokens, minimumContextTokens: minimum,
        storage: companionStorageReview(value),
        ...(this.spillDrivePicker ? { canRequestSpillDrives: true } : {}),
        ...(ram?.enabled === false ? {} : { ramAutoIncrease: ram?.autoIncrease === true }) };
    };
    if (request.method === "GET") { jsonResponse(response, 200, project(config)); return; }
    const body = await readJson(request), { mode, percent, contextTokens, ramAutoIncrease } = body;
    requireCurrent();
    const keys = Object.keys(body).sort().join(",");
    const driveRequest = keys === "configSha256,confirmed,requestSpillDrives" ||
      keys === "configSha256,confirmed,requestSpillDrives,spillDirectories";
    const storageOnly = keys === "configSha256,confirmed,storage";
    const toggle = keys === "configSha256,confirmed,contextTokens,mode,percent,ramAutoIncrease";
    if (typeof body.configSha256 !== "string" || !/^[a-f0-9]{64}$/.test(body.configSha256))
      throw new HttpError(400, "Review the current resource settings before saving.");
    let proposed: BrainConfig | undefined;
    if (driveRequest) {
      if (body.confirmed !== true || body.requestSpillDrives !== true)
        throw new HttpError(400, "Confirm the request for Studio to choose and authorize spill drives.");
      if (!this.spillDrivePicker) throw new HttpError(404, "Studio does not offer companion drive review.");
      if (this.spillDriveReview || this.pendingAccessRequests.size)
        throw new HttpError(409, "Finish the current Studio review before requesting spill drives.");
    } else if (storageOnly) {
      if (body.confirmed !== true) throw new HttpError(400, "Review and confirm the exact storage budget first.");
      try { proposed = checkedCompanionStorageChange(config, body.storage); }
      catch { throw new HttpError(400, "Choose the exact authorized storage budget: Auto or a positive Manual amount."); }
    } else {
      if ((toggle ? body.confirmed !== true || typeof ramAutoIncrease !== "boolean" : keys !== "configSha256,contextTokens,mode,percent") ||
          (mode !== "auto" && mode !== "manual") || typeof percent !== "number" || !Number.isSafeInteger(percent) ||
          (mode === "manual" ? percent < 30 || percent > 100 : percent !== 0) ||
          typeof contextTokens !== "number" || !Number.isSafeInteger(contextTokens) || contextTokens < minimum) {
        throw new HttpError(400, "Choose Auto or 30–100% RAM and a valid context above its current minimum. Review and confirm any automatic RAM increase change.");
      }
      let deviceResources = synchronizeDeviceRam(config.deviceResources, mode, percent);
      const ram = systemRam(config);
      if (toggle && ram?.enabled === false) throw new HttpError(409, "Enable the system RAM allocation in Studio before changing its automatic increase preference.");
      if (toggle && typeof ramAutoIncrease === "boolean" && (ram || ramAutoIncrease)) {
        const base = deviceResources ?? { ...DEFAULT_DEVICE_RESOURCE_SETTINGS, allowStorageSpill: brainArchitectureChoice(config) !== "mini" };
        const replacement = { deviceId: "ram:system", enabled: true, mode, percent: mode === "manual" ? percent : ram?.percent ?? 65,
          autoIncrease: ramAutoIncrease };
        deviceResources = validateDeviceResourceSettings({ ...base, allocations: ram
          ? base.allocations.map(entry => entry.deviceId === "ram:system" ? replacement : entry) : [...base.allocations, replacement] });
      }
      proposed = { ...config, systemRamMode: mode, systemRamSharePercent: percent, contextWindowTokens: contextTokens, deviceResources };
    }
    if (body.configSha256 !== configSha256) throw new HttpError(409, "The resource settings changed. Review them again.");
    if (this.lifecycleOperations.has(brainId)) throw new HttpError(409, "There is a pending mobile operation for this brain.");
    this.lifecycleOperations.add(brainId);
    const controller = new AbortController(), abort = (): void => controller.abort();
    response.once("close", abort);
    try {
      if (response.destroyed) controller.abort();
      let verifyDirectories: (() => Promise<void>) | undefined;
      const assertCurrent = async () => {
        requireCurrent();
        if (driveRequest) {
          controller.signal.throwIfAborted();
          const current = await this.requireReadyBrain(brainId), lifecycle = await service.instanceStatus!(brainId);
          if (current.id !== brainId || resourceConfigurationHash(current.config) !== configSha256 ||
              lifecycle.brainId !== brainId || lifecycle.phase !== "unloaded" || lifecycle.learnedRuntimeResident)
            throw new HttpError(409, "Unload the same brain and review its current settings before choosing drives.");
          requireCurrent();
          controller.signal.throwIfAborted();
        }
        await verifyDirectories?.();
      };
      const guard = { expectedConfigSha256: configSha256, signal: controller.signal, assertCurrent };
      if (driveRequest) {
        this.spillDriveReview = controller;
        this.pendingAccessRequests.set(controller, device.id);
        await assertCurrent();
        const directories = body.spillDirectories === undefined ? undefined : await this.spillDirectoryReviews.consume(
          brainId, device.id, configSha256, body.spillDirectories, assertCurrent);
        verifyDirectories = directories?.assertCurrent;
        const paths = await this.spillDrivePicker!({ brainId, brainName: brain.name, deviceName: device.name,
          ...(directories ? { directories: directories.paths } : {}) }, guard);
        if (!paths) throw new HttpError(409, "No spill folders were approved.");
        await assertCurrent();
        proposed = appendCompanionAuthorizedSpillDirectories(config, paths);
      }
      if (!proposed) throw new Error("No resource proposal was confirmed.");
      const next = proposed;
      const assertPlanned = storageOnly || driveRequest ? (plan: BrainConfig) => requireExactCompanionStoragePlan(config, next, plan) : undefined;
      const result = await service.updateConfig(brainId, next, { ...guard, assertPlanned });
      if (result.id !== brainId) throw new Error("Studio applied a different brain's settings.");
      assertPlanned?.(result.config);
      if (!response.destroyed) jsonResponse(response, 200, project(result.config));
    } catch (error) {
      if (driveRequest && error instanceof HttpError) throw error;
      throw new HttpError(409, driveRequest ? "Studio did not save new spill drives for this review. Check Studio before trying again."
        : storageOnly ? "Studio could not save that storage budget without changing other allocations. Review the budget and finish any held work."
          : asErrorMessage(error));
    } finally {
      response.off("close", abort);
      this.lifecycleOperations.delete(brainId);
      if (driveRequest) {
        this.pendingAccessRequests.delete(controller);
        if (this.spillDriveReview === controller) this.spillDriveReview = undefined;
      }
    }
  }

  private async acceleratorResources(request: IncomingMessage, response: ServerResponse, brainId: string,
    paired: StoredMobileDevice, listener: HttpServer | HttpsServer | undefined): Promise<void> {
    const inspect = this.inspectDeviceTopology, update = this.service.updateConfig;
    if (!inspect || !update) throw new HttpError(404, "Accelerator review is unavailable.");
    const brain = await this.requireReadyBrain(brainId), config = brain.config;
    const mini = brainArchitectureChoice(config) === "mini";
    const configSha256 = resourceConfigurationHash(config);
    const observed = (await inspect()).devices.filter(device => isAcceleratorKind(device.kind));
    const requireCurrent = () => {
      const browser = this.browserSessions.get(paired.id);
      if (!listener || this.server !== listener || response.destroyed || !this.devices.includes(paired) ||
          browser && browser.expiresAt <= Date.now())
        throw new HttpError(409, "This companion session ended before applying the allocation.");
    };
    requireCurrent();
    const project = (current: BrainConfig) => ({
      schemaVersion: 1,
      configSha256: resourceConfigurationHash(current),
      allowAutomaticIncrease: !mini,
      regionalProjection: companionMiniRegionalProjection(current, observed),
      devices: observed.map(device => ({
        id: device.id, label: device.label, kind: device.kind, backend: device.backend,
        totalBytes: device.totalBytes, availableBytes: device.availableBytes, unifiedMemory: device.unifiedMemory,
        ...(device.unavailableReason ? { unavailableReason: device.unavailableReason } : {}),
        allocation: current.deviceResources?.allocations.find(row => row.deviceId === device.id) ?? {
          deviceId: device.id, enabled: defaultDeviceAllocationEnabled(device), mode: "auto", percent: 90, autoIncrease: false
        }
      }))
    });
    if (request.method === "GET") { jsonResponse(response, 200, project(config)); return; }
    const body = await readJson(request);
    const keys = Object.keys(body).sort().join(",");
    const regional = keys === "configSha256,confirmed,regionalProjection";
    if ((!regional && keys !== "allocation,configSha256,confirmed") || body.confirmed !== true ||
        typeof body.configSha256 !== "string" || !/^[a-f0-9]{64}$/.test(body.configSha256))
      throw new HttpError(400, "Review and confirm the exact accelerator allocation first.");
    if (body.configSha256 !== configSha256) throw new HttpError(409, "The brain settings changed. Review them again.");
    const base = config.deviceResources ?? { ...DEFAULT_DEVICE_RESOURCE_SETTINGS, allowStorageSpill: !mini };
    let next;
    try {
      if (regional) {
        // updateConfig performs the existing authoritative cold-load/RCC review.
        next = checkedCompanionMiniRegionalProjection(config, body.regionalProjection, observed);
      } else {
        const [allocation] = validateDeviceResourceSettings({ ...base, regionalExecution: undefined, allocations: [body.allocation] }).allocations;
        if (!allocation || !Number.isSafeInteger(allocation.percent) || mini && allocation.autoIncrease ||
            !observed.some(device => device.id === allocation.deviceId))
          throw new Error("Unverified accelerator.");
        next = validateDeviceResourceSettings({ ...base, allocations: [
          ...base.allocations.filter(row => row.deviceId !== allocation.deviceId), allocation
        ] });
      }
    } catch {
      throw new HttpError(400, regional ? "Use the reviewed Mini regions and fixed enabled accelerators. Route every enabled device in a CUDA group."
        : "Choose an observed accelerator and a valid allocation. Active regional routes must remain enabled.");
    }
    if (this.lifecycleOperations.has(brainId)) throw new HttpError(409, "There is a pending resource operation for this brain.");
    this.lifecycleOperations.add(brainId);
    const controller = new AbortController(), abort = () => controller.abort();
    response.once("close", abort);
    try {
      requireCurrent();
      const result = await update.call(this.service, brainId, { ...config, deviceResources: next }, {
        expectedConfigSha256: configSha256, signal: controller.signal, assertCurrent: async () => requireCurrent()
      });
      if (result.id !== brainId) throw new Error("The host returned a different brain's configuration.");
      if (!response.destroyed) jsonResponse(response, 200, project(result.config));
    } catch (error) {
      if (error instanceof HttpError) throw error;
      throw new HttpError(409, regional ? "Studio did not save these regional settings. Finish any held work, unload the brain, and review its allocation."
        : asErrorMessage(error));
    }
    finally { response.off("close", abort); this.lifecycleOperations.delete(brainId); }
  }

  private async brainSettings(request: IncomingMessage, response: ServerResponse, brainId: string, deviceId: string): Promise<void> {
    const host = this.brainSettingsHost, server = this.server;
    if (!host || !server) throw new HttpError(404, "Companion brain settings are unavailable.");
    const controller = new AbortController(), abort = () => controller.abort();
    const assertCurrent = async () => {
      if (response.destroyed || this.server !== server || this.isInitializing(brainId) || !this.devices.some(device => device.id === deviceId))
        throw new HttpError(409, "The companion session or selected brain is no longer current.");
    };
    if (request.method === "GET") {
      try {
        await assertCurrent();
        const value = await host.inspectCompanion(brainId);
        await assertCurrent();
        jsonResponse(response, 200, value);
      } catch { throw new HttpError(409, "These settings require a current pairing and a ready saved brain."); }
      return;
    }
    const change = checkedMobileBrainSetting(brainId, await readJson(request));
    if (!change) throw new HttpError(400, "Review and explicitly confirm one supported setting for this brain.");
    if (this.lifecycleOperations.has(brainId)) throw new HttpError(409, "There is a pending companion operation for this brain.");
    this.lifecycleOperations.add(brainId);
    response.once("close", abort);
    const revision = randomUUID();
    try {
      await assertCurrent();
      const value = await host.applyCompanion(brainId, change, revision, { revision, signal: controller.signal, assertCurrent });
      await assertCurrent();
      jsonResponse(response, 200, value);
    } catch (error) {
      if (error instanceof HttpError) throw error;
      throw new HttpError(409, "Studio did not confirm the exact setting. Refresh it and finish any current work before trying again.");
    } finally {
      response.off("close", abort);
      this.lifecycleOperations.delete(brainId);
    }
  }

  private async brainMapActivity(request: IncomingMessage, response: ServerResponse, brainId: string, captureId: string | undefined,
    device: StoredMobileDevice, listener: HttpServer | HttpsServer | undefined): Promise<void> {
    const activity = this.companionRouterActivity;
    if (!activity) throw new HttpError(404, "Live Brain Map activity is unavailable on this Studio host.");
    const current = () => {
      const browser = this.browserSessions.get(device.id);
      return !!listener && listener === this.server && !response.destroyed && this.devices.includes(device) &&
        (!browser || browser.expiresAt > Date.now());
    };
    const controller = new AbortController(), abort = () => controller.abort();
    response.once("close", abort);
    try {
      if (!current()) throw new HttpError(409, "The companion pairing is no longer valid.");
      if (request.method === "POST" && captureId === undefined) {
        const viewport = await readJson(request);
        await this.requireReadyBrain(brainId);
        const result = await activity.start(brainId, device.id, current, controller.signal, viewport);
        if (!current()) throw new HttpError(409, "The companion pairing is no longer valid.");
        jsonResponse(response, result.active ? 201 : 200, result);
      } else if ((request.method === "GET" || request.method === "POST") && captureId) {
        let direction: "next" | "previous" | undefined;
        if (request.method === "POST") {
          const value = await readJson(request);
          if (Object.keys(value).length !== 1 || (value.direction !== "next" && value.direction !== "previous"))
            throw new HttpError(400, "Choose the next or previous live contact window.");
          direction = value.direction;
        }
        const result = await activity.poll(brainId, device.id, captureId, current, controller.signal, direction);
        if (!current()) throw new HttpError(409, "The companion pairing is no longer valid.");
        jsonResponse(response, 200, result);
      } else if (request.method === "DELETE" && captureId) {
        const result = await activity.stop(brainId, device.id, captureId);
        if (!current()) throw new HttpError(409, "The companion pairing is no longer valid.");
        jsonResponse(response, 200, result);
      } else throw new HttpError(404, "Live Brain Map activity endpoint not found.");
    } catch (error) {
      if (response.destroyed) return;
      if (error instanceof HttpError) throw error;
      if (error instanceof CompanionRouterActivityError) throw new HttpError(error.status, error.message);
      throw new HttpError(409, "Studio could not confirm the live router observation.");
    } finally { response.off("close", abort); }
  }

  private async brainMap(response: ServerResponse, brainId: string, params: URLSearchParams, device: StoredMobileDevice,
    listener: HttpServer | HttpsServer | undefined): Promise<void> {
    if (!this.service.queryWholeBrain) throw new HttpError(404, "Mobile Brain Map is unavailable.");
    const assertCurrent = () => {
      const browser = this.browserSessions.get(device.id);
      if (!listener || listener !== this.server || response.destroyed || !this.devices.includes(device) ||
          browser && browser.expiresAt <= Date.now()) throw new HttpError(409, "The companion pairing is no longer valid.");
    };
    const brain = await this.requireReadyBrain(brainId);
    const regionId = params.get("regionId"), cursor = params.get("cursor");
    const view = params.get("view") ?? "topology", moduleId = params.get("moduleId"), rawRow = params.get("row"), ownerId = params.get("ownerId");
    const subjectId = params.get("subjectId");
    const row = rawRow === null ? 0 : Number(rawRow);
    const rowView = view === "connections" || view === "controls";
    const rowCatalog = view === "rows";
    const ultraControls = brainArchitectureChoice(brain.config) === "ultra";
    const isCombinedPathway = view === "combined-pathway";
    const mapToken = /^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/;
    const keys = [...params.keys()];
    if (keys.some(key => !["regionId", "cursor", "view", "moduleId", "row", "ownerId", "subjectId"].includes(key)) || new Set(keys).size !== keys.length ||
        !["topology", "combined", "combined-pathway", "modules", "rows", "connections", "controls", "owners", "owner", "inspect"].includes(view) && !isCompanionSubstrateView(view) ||
        (view === "combined" || isCombinedPathway) && regionId !== null ||
        (view === "inspect" ? !subjectId || subjectId.length > 16384 || /[\0\r\n]/.test(subjectId)
          : view === "pathway" ? !companionPathwayPair(subjectId)
          : isCombinedPathway ? !subjectId || !mapToken.test(subjectId) || cursor !== null && !mapToken.test(cursor)
          : view === "activation-band" ? !companionActivationBand(subjectId)
          : view === "region-neurons" ? !companionRegionNeurons(subjectId)
          : rowView || rowCatalog ? subjectId !== null && !/^[a-f0-9]{64}$/u.test(subjectId)
          : view === "assembly-members" || view === "synapses" ? !subjectId || subjectId.length > 512 || /[\0\r\n]/.test(subjectId) : subjectId !== null) ||
        (view === "owner" ? !ownerId || ownerId.length > 1024 || /[\0\r\n]/.test(ownerId) : ownerId !== null) ||
        (rowView || rowCatalog ? !moduleId || moduleId.length > 1024 || /[\0\r\n]/.test(moduleId)
          || rawRow !== null && (rowCatalog || !/^(0|[1-9][0-9]*)$/.test(rawRow) || !Number.isSafeInteger(row))
          : moduleId !== null || rawRow !== null) ||
        regionId !== null && (regionId.length === 0 || regionId.length > 1024 || /[\0\r\n]/.test(regionId)) ||
        cursor !== null && (cursor.length === 0 || cursor.length > 16384 || /[\0\r\n]/.test(cursor))) {
      throw new HttpError(400, "Invalid Brain Map page or region.");
    }
    if (view === "controls" && !ultraControls) throw new HttpError(404, "Saved neuron controls are only available for Ultra brains.");
    const controller = new AbortController(), abort = (): void => controller.abort();
    response.once("close", abort);
    this.pendingAccessRequests.set(controller, device.id);
    try {
      assertCurrent();
      if (view === "inspect") {
        let query: WholeBrainInspectionQuery;
        try { query = companionDetailQuery(subjectId); } catch (error) { throw new HttpError(400, error instanceof Error ? error.message : "Invalid inspection filters."); }
        const page = await this.service.queryWholeBrain(brainId, { ...query, pageSize: 16, ...(cursor ? { cursor } : {}) }, controller.signal);
        assertCurrent();
        if (page.brainId !== brainId || !page.evidence.snapshotConsistent) throw new HttpError(409, "The committed inspection source changed.");
        jsonResponse(response, 200, { schemaVersion: 1, regionId: regionId ?? "root", view, subjectId,
          available: page.catalog.available || page.cortex !== null || page.substrate !== null, reason: page.catalog.reason,
          records: companionDetailRecords(page), nextCursor: page.nextCursor });
        return;
      }
      if (view === "combined") {
        const { graph, records, nextCursor } = await this.combinedMapViewports.read(device.id, brainId,
          brainArchitectureChoice(brain.config) === "mini", cursor,
          query => this.service.queryWholeBrain!(brainId, query, controller.signal), assertCurrent);
        const available = graph.nodes.length > 0 || records.length > 0;
        if (!response.destroyed) jsonResponse(response, 200, { schemaVersion: 1, regionId: "root", view,
          available, reason: available ? "" : "No saved map layers are available.", records, graph, nextCursor });
        return;
      }
      if (isCombinedPathway) {
        const { graph, records, nextCursor } = await this.combinedMapViewports.readPathway(device.id, brainId, subjectId!, cursor,
          query => this.service.queryWholeBrain!(brainId, query, controller.signal), assertCurrent);
        if (!response.destroyed) jsonResponse(response, 200, { schemaVersion: 1, regionId: "root", view,
          subjectId, available: true, reason: "", records, graph, nextCursor });
        return;
      }
      if (isCompanionSubstrateView(view) && brainArchitectureChoice(brain.config) === "mini") {
        jsonResponse(response, 200, { schemaVersion: 1, regionId: regionId ?? "root", view,
          ...(subjectId ? { subjectId } : {}), available: false, reason: "Mini publishes saved owners, not a sparse neuron and assembly catalog.",
          records: [], nextCursor: null });
        return;
      }
      const facet = isCompanionSubstrateView(view) ? { entity: "substrate" as const, substrate: companionSubstrateQuery(view, subjectId) }
        : view === "topology" ? { entity: "catalog" as const, catalogFacet: "overview" as const }
        : view === "owners" ? { entity: "catalog" as const, catalogFacet: regionId && regionId !== "root" ? "members" as const : "all" as const }
        : view === "owner" ? { entity: "catalog" as const, catalogFacet: "owner" as const, ownerId: ownerId! }
        : { entity: "cortex" as const, cortex: view === "modules" ? { entity: "modules" as const }
          : rowCatalog ? { entity: "rows" as const, moduleId: moduleId! }
          : { entity: view === "controls" ? "elements" as const : "links" as const, moduleId: moduleId!, row } };
      const page = await this.service.queryWholeBrain(brainId, { ...facet, pageSize: 32,
        ...(regionId === null ? {} : { regionId }), ...(cursor === null ? {} : { cursor }) }, controller.signal);
      assertCurrent();
      if (page.brainId !== brainId) throw new Error("Brain Map returned another brain.");
      if (rowCatalog || rowView && subjectId !== null) {
        const cortex = page.cortex, selected = cortex?.selectedModule;
        if (page.entity !== "cortex" || page.snapshot.brainId !== brainId || page.evidence.snapshotConsistent !== true ||
            !cortex || cortex.brainId !== brainId || !selected || selected.id !== moduleId ||
            cortex.entity !== (rowCatalog ? "rows" : view === "controls" ? "elements" : "links"))
          throw new Error("Brain Map did not return the selected saved row source.");
        // Expose no snapshot hash or native owner receipt. A row drill-down
        // must be from the same committed scope, module and paired device.
        const fence = createHmac("sha256", device.tokenSha256).update(JSON.stringify([
          "companion-cortical-rows-v1", brainId, page.scope.id, selected.id, page.snapshot.metadataSha256, cortex.revision
        ])).digest("hex");
        if (subjectId !== null && subjectId !== fence)
          throw new HttpError(409, "The saved module changed. Reopen its row list before selecting a row.");
        if (rowCatalog) {
          const control = selected.field === "control";
          if (control && (!ultraControls || cortex.source !== "committed-ultra-store2-cortex" || selected.encoding !== "signed26-neuron-control"))
            throw new HttpError(404, "This saved control module is unavailable on the companion.");
          const validIndex = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
          if (!validIndex(selected.rows) || cortex.records.length > 32)
            throw new Error("Brain Map returned an invalid stored row window.");
          const seen = new Set<number>();
          const records = cortex.records.map(entry => {
            if (!("row" in entry) || !("columns" in entry) || !validIndex(entry.row) || entry.row >= selected.rows ||
                seen.has(entry.row) || entry.activationObserved !== false || entry.activation !== null)
              throw new Error("Brain Map returned an invalid stored row.");
            seen.add(entry.row);
            const detail = [validIndex(entry.columns) ? `${entry.columns} stored columns` : undefined,
              validIndex(entry.logicalRow) ? `logical row ${entry.logicalRow}` : undefined,
              validIndex(entry.physicalRow) ? `physical row ${entry.physicalRow}` : undefined].filter(Boolean).join(" · ");
            return { id: String(entry.row), kind: control ? "control-row" : "module-row",
              label: `${control ? "Control row" : "Stored row"} ${entry.row}`, detail: detail || "Committed row",
              targetId: fence };
          });
          if (!response.destroyed) jsonResponse(response, 200, { schemaVersion: 1, regionId: regionId ?? page.scope.id, view,
            ...(subjectId === null ? {} : { subjectId }), moduleId, moduleRows: selected.rows,
            available: true, reason: "", records, nextCursor: page.nextCursor });
          return;
        }
      }
      if (isCompanionSubstrateView(view)) {
        const { records, graph } = companionSubstratePage(page, view, subjectId);
        if (!response.destroyed) jsonResponse(response, 200, { schemaVersion: 1, regionId: regionId ?? page.scope.id, view,
          ...(subjectId ? { subjectId } : {}), available: true, reason: "", records, graph, nextCursor: page.nextCursor });
        return;
      }
      if (view === "owners" || view === "owner") {
        const known = new Map([...page.records, ...page.anchors].flatMap(record => record.kind === "owner" ? [[record.id, record] as const] : []));
        const records: Array<{ kind: string; id: string; label: string; detail: string; moduleId?: string }> = [];
        const addOwner = (id: string) => {
          const owner = known.get(id);
          if (!owner || records.some(record => record.id === owner.id)) return;
          records.push({ kind: "owner", id: owner.id, label: owner.canonicalAlias, detail: owner.className });
          if (view === "owner") for (const [index, stream] of (owner.miniStreams ?? []).entries())
            records.push({ kind: "storage", id: `storage:${owner.id}:${index}`, label: stream.field,
              detail: `${stream.encoding} · ${stream.byteLength} bytes` });
        };
        if (view === "owners") {
          for (const record of page.records) {
            if (record.kind === "membership" && record.regionId === regionId) addOwner(record.ownerId);
            if (record.kind === "owner" && (!regionId || regionId === "root")) addOwner(record.id);
          }
        } else {
          for (const record of page.records) {
            if (record.kind === "owner" && record.id === ownerId) addOwner(record.id);
            if (record.kind === "alias" && record.ownerId === ownerId)
              records.push({ kind: "alias", id: record.id, label: record.alias, detail: "Alias of the same stored owner" });
            if (record.kind === "inspection" && record.ownerId === ownerId) {
              if (record.field === "control" && !(ultraControls && record.role === "ultra-neural" && record.sourceKind === "cortical-control")) continue;
              records.push({ kind: record.field === "control" ? "control-module" : "module", id: record.id, moduleId: record.moduleId,
                label: record.moduleId, detail: `${record.role} · ${record.field}` });
            }
          }
        }
        if (!response.destroyed) jsonResponse(response, 200, { schemaVersion: 1, regionId: regionId ?? page.scope.id, view,
          ...(view === "owner" ? { ownerId } : {}), available: page.catalog.available, reason: page.catalog.reason,
          records, nextCursor: page.nextCursor });
        return;
      }
      if (view !== "topology") {
        const cortex = page.cortex;
        if (view === "controls") {
          const selected = cortex?.selectedModule;
          if (!cortex || cortex.brainId !== brainId || cortex.source !== "committed-ultra-store2-cortex" || cortex.entity !== "elements" ||
              !selected || selected.id !== moduleId || selected.field !== "control" || selected.encoding !== "signed26-neuron-control" ||
              row >= selected.rows || !cortex.integrity.selectedControlCodesValidated)
            throw new Error("Brain Map did not return the requested saved neuron control field.");
          const records = cortex.records.map(entry => {
            if (!("code" in entry) || entry.encoding !== "signed26-neuron-control" || entry.row !== row ||
                entry.controlFamily !== selected.controlFamily || entry.circuitRole !== selected.circuitRole)
              throw new Error("Brain Map returned a different saved neuron control row.");
            return { id: `${selected.id}:${row}:${entry.column}`, kind: "control", label: `Row ${row} · column ${entry.column}`,
              detail: `Code ${entry.code} · remainder ${entry.remainder} · ${entry.controlFamily} · ${entry.circuitRole}` };
          });
          if (!response.destroyed) jsonResponse(response, 200, { schemaVersion: 1, regionId: regionId ?? page.scope.id, view,
            ...(subjectId === null ? {} : { subjectId }),
            moduleId, row, moduleRows: selected.rows, available: true, reason: "", records, nextCursor: page.nextCursor });
          return;
        }
        if (view === "connections" && cortex?.selectedModule && cortex.selectedModule.id !== moduleId)
          throw new Error("Brain Map returned another committed storage module.");
        const links: CompanionGraphLink[] = [];
        const records = (cortex?.records ?? []).flatMap((entry, index) => {
          if (view === "modules" && "packedColumns" in entry) {
            if (entry.field === "control" && !(ultraControls && cortex?.source === "committed-ultra-store2-cortex" && entry.encoding === "signed26-neuron-control")) return [];
            return [{ id: entry.id, kind: entry.field === "control" ? "control-module" : "module", label: entry.module,
              detail: `${entry.rows} stored rows · ${entry.field}` }];
          }
          if (view !== "connections" || !("sourceAxis" in entry) || entry.moduleId !== moduleId) return [];
          const detail = [entry.value === undefined ? undefined : `Sign ${entry.value === -1 ? "−1" : entry.value}`,
            entry.strength === undefined ? undefined : `strength ${entry.strength}`,
            entry.resistance === undefined ? undefined : `resistance ${entry.resistance}`,
            entry.sharedScale === undefined ? undefined : `scale ${entry.sharedScale}`,
            entry.effectiveContribution === undefined ? undefined : `contribution ${entry.effectiveContribution}`,
            entry.effectiveGain === undefined ? undefined : `gain ${entry.effectiveGain}`,
            entry.isRepeatedContact ? (entry.ordinal === undefined ? "repeated contact" : `repeated contact ${entry.ordinal}`) : undefined,
            entry.physicalRow === undefined ? undefined : `physical row ${entry.physicalRow}`,
            entry.physicalColumn === undefined ? undefined : `physical column ${entry.physicalColumn}`,
            entry.physicalLane === undefined ? undefined : `lane ${entry.physicalLane}`].filter(Boolean).join(" · ");
          const id = `${entry.moduleId}:${row}:${(cortex?.offset ?? 0) + index}`;
          const sourceLabel = entry.sourceAxis === "constant-one" ? "Constant 1" : `Column ${entry.sourceIndex}`;
          links.push({ source: { id: `${entry.sourceAxis}:${entry.sourceIndex}`, label: sourceLabel },
            target: { id: `${entry.targetAxis}:${entry.targetIndex}`, label: `Row ${entry.targetIndex}` }, recordId: id });
          return [{ id, kind: "connection",
            label: `${sourceLabel} → row ${entry.targetIndex}`,
            detail: detail || "Stored dependency" }];
        });
        if (!response.destroyed) jsonResponse(response, 200, { schemaVersion: 1, regionId: regionId ?? page.scope.id, view,
          ...(subjectId === null ? {} : { subjectId }),
          ...(view === "connections" ? { moduleId, row, moduleRows: cortex?.selectedModule?.rows ?? 0 } : {}),
          available: cortex !== null, reason: cortex ? "" : "No readable stored connections are available for this scope.",
          records, graph: companionInspectionGraph("cortex", links), nextCursor: page.nextCursor });
        return;
      }
      const regions = new Map([...page.anchors, ...page.records].flatMap(record =>
        record.kind === "region" ? [[record.id, record] as const] : []));
      const nodes = new Map<string, { id: string; label: string }>();
      const edges: Array<{ source: string; target: string; kind: "contains" | "bridge"; label?: string }> = [];
      function addNode(id: string) {
        const region = regions.get(id);
        if (region) nodes.set(id, { id, label: region.label });
        return region !== undefined;
      }
      for (const item of page.records) if (item.kind === "region") addNode(item.id);
      const records: Array<{ id: string; kind: "region" | "bridge"; label: string; detail: string }> = [];
      for (const item of page.records) {
        if (item.kind === "region") {
          records.push({ id: item.id, kind: "region", label: item.label, detail: item.regionKind });
          if (item.parentRegionId && item.parentRegionId !== item.id && addNode(item.parentRegionId))
            edges.push({ source: item.parentRegionId, target: item.id, kind: "contains" });
        } else if (item.kind === "bridge") {
          records.push({ id: item.id, kind: "bridge",
            label: `${regions.get(item.sourceRegionId)?.label ?? "Source region"} → ${regions.get(item.targetRegionId)?.label ?? "Target region"}`,
            detail: item.exchange });
          if (!item.endpointKind && regions.has(item.sourceRegionId) && regions.has(item.targetRegionId)) {
            addNode(item.sourceRegionId);
            addNode(item.targetRegionId);
            edges.push({ source: item.sourceRegionId, target: item.targetRegionId, kind: "bridge", label: item.exchange });
          }
        }
      }
      if (!response.destroyed) jsonResponse(response, 200, { schemaVersion: 1, regionId: page.scope.id,
        available: page.catalog.available, reason: page.catalog.reason, records, nextCursor: page.nextCursor,
        ...(page.catalog.available && nodes.size ? { graph: { nodes: [...nodes.values()], edges } } : {}) });
    } catch (error) {
      if (response.destroyed) return;
      if (error instanceof HttpError) throw error;
      throw new HttpError(409, "Studio could not confirm this saved map page. Reopen the Brain Map and try again.");
    } finally {
      response.off("close", abort);
      this.pendingAccessRequests.delete(controller);
    }
  }

  private async recoveryPoints(request: IncomingMessage, response: ServerResponse, brainId: string, deviceId: string,
    restoreId?: string): Promise<void> {
    const repository = this.repository, service = this.service;
    if (!repository.listSnapshots || !service.instanceStatus || !service.createRecoveryPoint || !service.restoreRecoveryPoint)
      throw new HttpError(404, "Mobile Recovery Points are unavailable.");
    await this.requireReadyBrain(brainId);
    const project = ({ id, brainId: owner, label, createdAt, checksum, engineChecksum }: BrainSnapshotSummary) => {
      if (owner !== brainId) throw new Error("Recovery Point belongs to another brain.");
      return { id, label, createdAt, checksum: engineChecksum ?? checksum };
    };
    if (request.method === "GET") {
      const state = await service.instanceStatus(brainId);
      if (state.brainId !== brainId) throw new Error("Recovery points lost the selected brain.");
      const points = await repository.listSnapshots(brainId);
      jsonResponse(response, 200, { schemaVersion: 1, revision: state.revision, points: points.map(project) });
      return;
    }
    const body = await readJson(request);
    if (restoreId === undefined) {
      if (Object.keys(body).some(key => key !== "label") || body.label !== undefined &&
          (typeof body.label !== "string" || body.label.length > 120 || /[\0\r\n]/.test(body.label))) {
        throw new HttpError(400, "Enter a valid Recovery Point label.");
      }
    } else if (Object.keys(body).sort().join(",") !== "checksum,revision" || typeof body.checksum !== "string" ||
        !/^[a-f0-9]{64}$/.test(body.checksum) || typeof body.revision !== "number" || !Number.isSafeInteger(body.revision) || body.revision < 0) {
      throw new HttpError(400, "Confirm the exact saved Recovery Point and current brain.");
    }
    if (this.lifecycleOperations.has(brainId) || [...this.turnOwners.keys()].some(key => key.startsWith(brainId + "\0")))
      throw new HttpError(409, "Wait for the brain operation or reply before changing Recovery Points.");
    this.lifecycleOperations.add(brainId);
    try {
      const state = await service.instanceStatus(brainId);
      if (state.brainId !== brainId || !this.devices.some(device => device.id === deviceId))
        throw new HttpError(409, "The selected brain or pairing changed.");
      if (restoreId === undefined) {
        const point = await service.createRecoveryPoint(brainId, typeof body.label === "string" ? body.label.trim() || undefined : undefined, randomUUID());
        jsonResponse(response, 201, { schemaVersion: 1, point: project(point) });
        return;
      }
      const point = (await repository.listSnapshots(brainId)).find(item => item.id === restoreId);
      if (!point || state.revision !== body.revision || project(point).checksum !== body.checksum)
        throw new HttpError(409, "The brain or Recovery Point changed. Review it again before restoring.");
      const result = await service.restoreRecoveryPoint(brainId, restoreId, randomUUID());
      if (result.id !== brainId) throw new Error("Restored Recovery Point changed its brain owner.");
      jsonResponse(response, 200, { schemaVersion: 1, restored: restoreId });
    } catch (error) {
      if (error instanceof HttpError) throw error;
      throw new HttpError(409, asErrorMessage(error));
    } finally { this.lifecycleOperations.delete(brainId); }
  }

  private async downloadArchive(request: IncomingMessage, response: ServerResponse, brainId: string, deviceId: string): Promise<void> {
    if (!this.archives) throw new HttpError(404, "Mobile backup export is unavailable.");
    await this.requireReadyBrain(brainId);
    const body = await readJson(request), { mode, includeRawHistory = true } = body;
    // Referenced backups are pinned to a durable file path on Studio. The
    // phone receives a copy of a short-lived export path, so it needs a
    // self-contained backup whose storage doesn't depend on that lease.
    if (Object.keys(body).some(key => !["confirmed", "mode", "includeRawHistory"].includes(key)) ||
        body.confirmed !== true || typeof includeRawHistory !== "boolean" ||
        (mode !== "current" && mode !== "origin" && mode !== "private-archive"))
      throw new HttpError(400, "Confirm which portable brain backup to export.");
    const brain = await this.repository.get(brainId);
    if (!this.devices.some(device => device.id === deviceId)) throw new HttpError(409, "The pairing was revoked.");
    if (this.lifecycleOperations.has(brainId)) throw new HttpError(409, "There is a pending mobile operation for this brain.");
    this.lifecycleOperations.add(brainId);
    const controller = new AbortController(), abort = (): void => controller.abort();
    response.once("close", abort);
    let area: string | undefined, destination: string | undefined;
    try {
      if (response.destroyed) controller.abort();
      controller.signal.throwIfAborted();
      area = await mkdtemp(join(this.repository.root, ".mobile-export-"));
      destination = join(area, "backup.omni");
      await this.archives.export(brainId, destination, mode, controller.signal, includeRawHistory);
      controller.signal.throwIfAborted();
      if (!this.devices.some(device => device.id === deviceId)) throw new HttpError(409, "The pairing was revoked.");
      const pinned = await lstat(destination);
      if (!pinned.isFile() || pinned.isSymbolicLink() || pinned.nlink !== 1 || !Number.isSafeInteger(pinned.size) || pinned.size <= 0)
        throw new Error("Studio did not produce an owned backup file.");
      const handle = await open(destination, fsConstants.O_RDONLY | (process.platform === "win32" ? 0 : fsConstants.O_NOFOLLOW));
      try {
        const actual = await handle.stat();
        if (actual.dev !== pinned.dev || actual.ino !== pinned.ino || actual.size !== pinned.size)
          throw new Error("The exact backup changed before download.");
        const name = (brain.name.replace(/[^A-Za-z0-9._ -]/g, "_").trim().slice(0, 80) || "Omni") + ".omni";
        response.writeHead(200, { "content-type": "application/octet-stream", "content-length": actual.size,
          "x-omni-include-raw-history": String(includeRawHistory),
          "cache-control": "no-store", "x-content-type-options": "nosniff",
          "content-disposition": `attachment; filename="${name}"` });
        await pipeline(handle.createReadStream({ autoClose: false }), response, { signal: controller.signal });
      } finally { await handle.close(); }
    } catch (error) {
      if (response.headersSent || response.destroyed) response.destroy();
      else throw new HttpError(error instanceof HttpError ? error.status : 409, asErrorMessage(error));
    } finally {
      this.lifecycleOperations.delete(brainId);
      response.off("close", abort);
      if (destination) await rm(destination, { force: true });
      if (area) await rmdir(area);
    }
  }

  private async answerQuestion(request: IncomingMessage, response: ServerResponse, brainId: string,
    questionId: string, deviceId: string): Promise<void> {
    if (!this.questions) throw new HttpError(404, "Mobile questions are unavailable.");
    await this.requireReadyBrain(brainId);
    const body = await readJson(request);
    const keys = Object.keys(body).sort().join(",");
    if (keys !== "requestSha256,response" && keys !== "requestSha256,response,reviewToken" ||
        typeof body.requestSha256 !== "string" || !/^[a-f0-9]{64}$/.test(body.requestSha256) ||
        !body.response || typeof body.response !== "object" || Array.isArray(body.response)) {
      throw new HttpError(400, "Send an answer to the exact question you opened.");
    }
    let answered: UserQuestionRecord;
    try {
      const original = await this.questions.get(brainId, questionId);
      if (original.brainId !== brainId || original.requestSha256 !== body.requestSha256 || !ordinaryMobileQuestion(original) ||
          !this.devices.some(device => device.id === deviceId)) {
        throw new Error("This question changed. Open and review it again.");
      }
      const listener = this.server, key = `${deviceId}:${brainId}:${questionId}`;
      const review = original.explicitResponseRequired ? this.questionReviews.get(key) : undefined;
      let claimed = false;
      const current = () => {
        const browser = this.browserSessions.get(deviceId);
        if (response.destroyed || !listener || listener !== this.server || !this.devices.some(device => device.id === deviceId) ||
            browser && browser.expiresAt <= Date.now()) throw new Error("The companion pairing ended before confirmation.");
        if (original.explicitResponseRequired && (!review || review.token !== body.reviewToken ||
            review.requestSha256 !== body.requestSha256 || review.expiresAt <= Date.now() || review.signal.aborted ||
            !claimed && this.questionReviews.get(key) !== review)) throw new Error("Review and explicitly confirm the current question.");
      };
      current();
      // Reserve once before awaiting the serial writer. Repeated checks at its
      // actual publication barrier keep this same authority, not a fresh token.
      if (review) { this.questionReviews.delete(key); claimed = true; }
      answered = await this.questions.respond({ brainId, questionId, response: body.response as UserQuestionResponse },
        { requestSha256: original.requestSha256, assertCurrent: current });
    } catch (error) {
      throw new HttpError(409, asErrorMessage(error));
    }
    jsonResponse(response, 200, { schemaVersion: 1, questionId: answered.id, status: answered.status });
  }

  private async reviewMobileTool(request: IncomingMessage, response: ServerResponse, brainId: string,
    turnId: string, actionEventId: string, device: StoredMobileDevice, listener: HttpServer | HttpsServer | undefined): Promise<void> {
    const deviceId = device.id;
    this.requireReviewOwner(brainId, turnId, actionEventId, deviceId);
    if (request.method === "GET") {
      const review = this.actions.mobileActionReview?.(brainId, turnId, actionEventId);
      if (!review) throw new HttpError(409, "This review is unavailable on this phone. Check Studio.");
      jsonResponse(response, 200, review);
      return;
    }
    const body = await readJson(request);
    const { choice, reviewId } = body;
    if (Object.keys(body).sort().join(",") !== "choice,reviewId" ||
        (choice !== "approve" && choice !== "decline") || typeof reviewId !== "string" || !/^[a-f0-9]{64}$/.test(reviewId)) {
      throw new HttpError(400, "Send an exact approval or decline for the review you just opened.");
    }
    this.requireReviewOwner(brainId, turnId, actionEventId, deviceId);
    if (!this.actions.resolveMobileActionReview) throw new HttpError(409, "This review is unavailable on this phone. Check Studio.");
    const controller = new AbortController(), abort = () => controller.abort();
    const pairing: HostActionOriginAuthority = { revision: randomUUID(), signal: controller.signal, assertCurrent: async () => {
      controller.signal.throwIfAborted();
      const browser = this.browserSessions.get(deviceId);
      if (!listener || this.server !== listener || response.destroyed || !this.devices.includes(device) ||
          browser && browser.expiresAt <= Date.now()) throw new Error("The original companion pairing is no longer current.");
    } };
    response.once("close", abort);
    let state: ActionEvent["state"];
    try {
      await pairing.assertCurrent();
      this.requireReviewOwner(brainId, turnId, actionEventId, deviceId);
      state = await this.actions.resolveMobileActionReview(brainId, turnId, actionEventId, reviewId, choice, pairing);
    } catch {
      throw new HttpError(409, "Studio could not confirm this decision. Check its status before retrying.");
    } finally { response.off("close", abort); }
    if (state !== "approval-required") this.pendingReviewOwners.delete(`${brainId}\0${turnId}\0${actionEventId}`);
    jsonResponse(response, 200, { state });
  }

  private async steerBestWork(request: IncomingMessage, response: ServerResponse, brainId: string, turnId: string, deviceId: string): Promise<void> {
    if (!this.service.steerBestWork) throw new HttpError(404, "Mobile Best Work steering is unavailable.");
    const body = await readJson(request);
    let direction: BestWorkSteeringRequest;
    try {
      if (Object.keys(body).some(field => !["episodeId", "branchIndex", "text"].includes(field))) throw new Error("Invalid direction fields.");
      direction = checkedBestWorkSteeringRequest({ ...body, brainId, turnId });
    } catch (error) { throw new HttpError(400, asErrorMessage(error)); }
    this.requireTurnOwner(brainId, turnId, deviceId);
    if (!await this.service.steerBestWork(direction)) throw new HttpError(409, "The selected Best Work search is no longer active.");
    jsonResponse(response, 200, { accepted: true });
  }

  private async ingestExperience(
    request: IncomingMessage,
    response: ServerResponse,
    brainId: string,
    attachmentDeviceId?: string,
    learnOwner?: { deviceId: string; browser: boolean }
  ): Promise<void> {
    const brain = await this.requireReadyBrain(brainId);
    await this.receiveMobileUpload(request, async ({ path, name, bytes, sha256 }) => {
      if (attachmentDeviceId !== undefined) {
        const taskFiles = this.taskFiles;
        if (!taskFiles) throw new HttpError(404, "Mobile task attachments are unavailable.");
        if (!this.devices.some(device => device.id === attachmentDeviceId))
          throw new HttpError(409, "The pairing was revoked before the file was attached.");
        const controller = new AbortController(), abort = (): void => controller.abort();
        response.once("close", abort);
        try {
          if (response.destroyed) abort();
          const handles = await taskFiles.stagePaths(brainId, randomUUID(), [{ path, displayName: name }], "files", controller.signal);
          const item = handles[0];
          if (handles.length !== 1 || !item || item.brainId !== brainId || item.state !== "staged" ||
              item.bytes !== bytes || item.contentSha256 !== sha256 || this.stagedTaskFiles.has(item.id)) {
            throw new Error("The attachment did not retain the exact uploaded bytes.");
          }
          if (response.destroyed || !this.devices.some(device => device.id === attachmentDeviceId)) {
            await taskFiles.remove(brainId, item.id);
            throw new HttpError(409, "The device disconnected before the attachment was ready.");
          }
          this.stagedTaskFiles.set(item.id, { brainId, deviceId: attachmentDeviceId, busy: false });
          jsonResponse(response, 201, { schemaVersion: 1, attachment: { id: item.id, displayName: item.displayName, bytes, sha256 } });
        } finally { response.off("close", abort); }
        return;
      }
      const policy = brain.config.nativeArchitecture?.formatVersion === 9 ? "encode" : "pretrain";
      const requireOwner = () => {
        if (learnOwner && (response.destroyed || !this.devices.some(device => device.id === learnOwner.deviceId) ||
            learnOwner.browser && !this.browserSessions.has(learnOwner.deviceId)))
          throw new HttpError(409, "The companion pairing ended before Learn was admitted.");
      };
      requireOwner();
      const root = await realpath(this.repository.root), area = join(root, ".mobile-learn-sources");
      await mkdir(area, { recursive: true, mode: 0o700 });
      if (!(await lstat(area)).isDirectory() || await realpath(area) !== area)
        throw new Error("Studio could not pin its private Learn source directory.");
      const directory = await mkdtemp(join(area, "source-")), source = join(directory, name);
      let admitted = false;
      const controller = learnOwner?.browser ? new AbortController() : undefined;
      const abort = () => controller?.abort();
      let results: IngestResult[];
      try {
        await rename(path, source);
        requireOwner();
        if (controller) response.once("close", abort);
        // Native manifests keep an exact source pathname. Once admitted,
        // preserve these private bytes even if the client detaches or the
        // dataset pauses, so Studio can resume the original operation.
        admitted = true;
        results = await this.service.ingestPaths(brainId, [source], policy, controller?.signal);
      } finally {
        if (controller) response.off("close", abort);
        if (!admitted) { await rm(source, { force: true }); await rmdir(directory); }
      }
      jsonResponse(response, 201, {
        schemaVersion: 1,
        fileName: name,
        bytes,
        sha256,
        results: results.map((result) => ({
          sourceId: result.source.id,
          sourceName: result.source.name,
          warnings: result.warnings,
          coverage: result.coverage
        }))
      });
    });
  }

  private async receiveMobileUpload(request: IncomingMessage,
    use: (sealed: { path: string; name: string; bytes: number; sha256: string }) => Promise<void>,
    requiredSuffix?: string): Promise<void> {
    const fileName = request.headers["x-omni-filename"];
    const name = safeFileName(Array.isArray(fileName) ? fileName[0] : fileName);
    if (requiredSuffix && !name.toLowerCase().endsWith(requiredSuffix)) throw new HttpError(400, `Select a ${requiredSuffix} backup.`);
    const directory = join(this.repository.root, ".mobile-staging");
    await mkdir(directory, { recursive: true });
    const path = join(directory, `${randomUUID()}-${name}`), hash = createHash("sha256");
    let bytes = 0, nextDiskCheck = 0, admittedEnd = 0;
    const declared = Number.parseInt(request.headers["content-length"] ?? "0", 10);
    try {
      const handle = await open(path, "wx", 0o600);
      try {
        for await (const input of request) {
          const chunk = Buffer.isBuffer(input) ? input : Buffer.from(input);
          if (!Number.isSafeInteger(bytes + chunk.length)) throw new HttpError(413, "The upload exceeds safe byte accounting.");
          if (bytes >= nextDiskCheck || bytes + chunk.length > admittedEnd) {
            const remaining = Number.isFinite(declared) && declared > 0 ? Math.max(0, declared - bytes) : 0;
            const pending = Math.max(chunk.length, remaining || 4 * 1024 * 1024);
            try {
              await requireDiskWrite(directory, { operationWriteBytes: pending }, this.diskSpaceReader ? { read: this.diskSpaceReader } : {});
            } catch (error) {
              if (!(error instanceof DiskReservePauseError)) throw error;
              throw new HttpError(507, "The upload paused before consuming the storage reserve.");
            }
            admittedEnd = bytes + pending;
            nextDiskCheck = bytes + Math.min(pending, 64 * 1024 * 1024);
          }
          let written = 0;
          while (written < chunk.length) {
            const result = await handle.write(chunk, written, chunk.length - written);
            if (!result.bytesWritten) throw new HttpError(507, "The upload file write made no progress.");
            written += result.bytesWritten;
          }
          hash.update(chunk);
          bytes += chunk.length;
        }
        await handle.sync();
        if (declared > 0 && bytes !== declared) throw new HttpError(400, "The mobile upload ended before every declared byte arrived.");
        if (bytes === 0) throw new HttpError(400, "The mobile upload is empty.");
      } finally { await handle.close(); }
      await use({ path, name, bytes, sha256: hash.digest("hex") });
    } finally { await rm(path, { force: true }); }
  }

  private async importArchive(request: IncomingMessage, response: ServerResponse, deviceId: string): Promise<void> {
    if (!this.archives?.import) throw new HttpError(404, "Mobile backup import is unavailable.");
    if (request.headers["x-omni-confirm-import"] !== "yes") throw new HttpError(400, "Confirm the backup import.");
    const controller = new AbortController(), abort = (): void => controller.abort(), archives = this.archives;
    response.once("close", abort);
    try {
      await this.receiveMobileUpload(request, async ({ path }) => {
        if (response.destroyed) controller.abort();
        controller.signal.throwIfAborted();
        if (!this.devices.some(device => device.id === deviceId)) throw new HttpError(409, "The pairing was revoked.");
        const brain = await archives.import!(path, controller.signal);
        if (!response.destroyed) jsonResponse(response, 201, { schemaVersion: 1, brainId: brain.id, name: brain.name });
      }, ".omni");
    } finally { response.off("close", abort); }
  }

  private async buildOnHost(request: IncomingMessage, response: ServerResponse, deviceId: string): Promise<void> {
    if (!this.archives?.build) throw new HttpError(404, "Mobile Build is unavailable.");
    const body = await readJson(request), { architecture, miniBpw, personalized } = body;
    const selectionIds = body.selectionIds === undefined ? [] : body.selectionIds;
    const name = typeof body.name === "string" ? body.name.trim() : "";
    if (Object.keys(body).some(key => !["name", "architecture", "miniBpw", "personalized", "confirmed", "selectionIds"].includes(key)) ||
        body.confirmed !== true || !name || name.length > 120 || /[\0\r\n]/.test(name) || !isArchitectureChoice(architecture) ||
        typeof personalized !== "boolean" || (architecture === "mini" ? miniBpw !== undefined && !isMiniBpwPreset(miniBpw) : miniBpw !== undefined) ||
        !Array.isArray(selectionIds) || selectionIds.some(id => typeof id !== "string" || !SAFE_ID.test(id)) ||
        new Set(selectionIds).size !== selectionIds.length) {
      throw new HttpError(400, "Confirm a valid name, architecture, and personalization choice before building on Studio.");
    }
    if (!this.devices.some(device => device.id === deviceId)) throw new HttpError(409, "The pairing was revoked.");
    if (this.mobileBuilds.has(deviceId)) throw new HttpError(409, "A Build from this device is already running on Studio.");
    if (selectionIds.some(id => this.busyBuildMaterials.has(id)))
      throw new HttpError(409, "A selected Build file is unavailable or does not belong to this device.");
    this.mobileBuilds.add(deviceId);
    for (const id of selectionIds) this.busyBuildMaterials.add(id);
    try {
      for (const id of selectionIds) {
        if (!await this.archives.getBuildMaterial?.(id, deviceId))
          throw new Error("A selected Build file is unavailable or does not belong to this device.");
      }
      if (!this.devices.some(device => device.id === deviceId)) throw new Error("The pairing was revoked.");
      const brain = await this.archives.build({ name, architecture, personalized,
        ...(architecture === "mini" ? { miniBpw: isMiniBpwPreset(miniBpw) ? miniBpw : DEFAULT_MINI_BPW } : {}),
        ...(selectionIds.length ? { selectionIds } : {}) });
      if (brain.readiness.state !== "ready") throw new Error("The host has not committed Build readiness.");
      if (!response.destroyed) jsonResponse(response, 201, { schemaVersion: 1, brainId: brain.id, name: brain.name });
    } catch (error) { throw new HttpError(409, asErrorMessage(error)); }
    finally {
      this.mobileBuilds.delete(deviceId);
      for (const id of selectionIds) this.busyBuildMaterials.delete(id);
    }
  }

  private async stageMobileBuildMaterial(request: IncomingMessage, response: ServerResponse, deviceId: string): Promise<void> {
    if (!this.archives?.registerBuildMaterial) throw new HttpError(404, "Mobile Build files are unavailable.");
    await this.receiveMobileUpload(request, async ({ path, name, bytes, sha256 }) => {
      if (response.destroyed || !this.devices.some(device => device.id === deviceId))
        throw new HttpError(409, "The pairing ended before the Build file was selected.");
      const root = await realpath(this.repository.root), area = join(root, ".mobile-build-material");
      await mkdir(area, { recursive: true, mode: 0o700 });
      if (!(await lstat(area)).isDirectory() || await realpath(area) !== area)
        throw new Error("Studio could not pin its private Build source directory.");
      const id = `mobile-build-${randomUUID()}`, directory = join(area, id), destination = join(directory, name);
      await mkdir(directory, { mode: 0o700 });
      let registered = false;
      try {
        await rename(path, destination);
        if (response.destroyed || !this.devices.some(device => device.id === deviceId))
          throw new HttpError(409, "The pairing ended before the Build file was selected.");
        await this.archives!.registerBuildMaterial!(id, deviceId, destination, name, bytes);
        registered = true;
        if (!response.destroyed) jsonResponse(response, 201, { schemaVersion: 1, selection: { id, name, bytes, sha256 } });
      } finally {
        if (!registered) {
          await rm(destination, { force: true });
          await rmdir(directory);
        }
      }
    });
  }

  private async discardMobileBuildMaterial(response: ServerResponse, id: string, deviceId: string): Promise<void> {
    if (!this.archives?.discardBuildMaterial) throw new HttpError(404, "Discarding Build files is unavailable.");
    if (this.busyBuildMaterials.has(id)) throw new HttpError(409, "This Build file is unavailable.");
    this.busyBuildMaterials.add(id);
    try {
      const material = await this.archives.getBuildMaterial?.(id, deviceId);
      if (!material) throw new HttpError(409, "This Build file is unavailable.");
      await this.archives.discardBuildMaterial(id, deviceId);
      await rm(material.path, { force: true });
      await rmdir(material.directory);
      jsonResponse(response, 200, { removed: true });
    } finally { this.busyBuildMaterials.delete(id); }
  }

  private async mergeOnHost(request: IncomingMessage, response: ServerResponse, deviceId: string): Promise<void> {
    if (!this.archives?.merge) throw new HttpError(404, "Mobile Merge is unavailable.");
    const body = await readJson(request), { parentIds } = body;
    const name = typeof body.name === "string" ? body.name.trim() : "";
    if (Object.keys(body).sort().join(",") !== "confirmed,name,parentIds" || body.confirmed !== true ||
        !name || name.length > 120 || /[\0\r\n]/.test(name) || !Array.isArray(parentIds) || parentIds.length < 2 ||
        parentIds.some(id => typeof id !== "string" || !SAFE_ID.test(id)) ||
        new Set((parentIds as string[]).map(id => id.toUpperCase())).size !== parentIds.length) {
      throw new HttpError(400, "Confirm a name and two or more distinct parent brains to merge.");
    }
    if (!this.devices.some(device => device.id === deviceId)) throw new HttpError(409, "The pairing was revoked.");
    if (this.mobileMerges.has(deviceId)) throw new HttpError(409, "A Merge from this device is already running on Studio.");
    this.mobileMerges.add(deviceId);
    try {
      const result = await this.archives.merge({ name, parentIds });
      if (!response.destroyed) jsonResponse(response, result.state === "complete" ? 201 : 202, { schemaVersion: 1,
        operationId: result.operationId, brainId: result.targetBrainId, state: result.state, ...(result.error ? { error: result.error } : {}) });
    } catch (error) { throw new HttpError(409, asErrorMessage(error)); }
    finally { this.mobileMerges.delete(deviceId); }
  }

  private async mobileMergeOperations(request: IncomingMessage, response: ServerResponse, deviceId: string, operationId?: string): Promise<void> {
    const archives = this.archives;
    if (!archives?.listMerges || !archives.controlMerge) throw new HttpError(404, "Mobile Merge status is unavailable.");
    const project = (entry: FullMergeProgress) => ({ operationId: entry.operationId, brainId: entry.targetBrainId, state: entry.state,
      name: entry.name ?? "Merged brain", filesCopied: entry.filesCopied ?? 0, filesDiscovered: entry.filesDiscovered ?? 0,
      ...(entry.error ? { error: entry.error } : {}) });
    if (operationId === undefined) {
      jsonResponse(response, 200, { schemaVersion: 1, operations: (await archives.listMerges()).map(project) });
      return;
    }
    const body = await readJson(request), { command } = body;
    if (Object.keys(body).sort().join(",") !== "command,confirmed" || body.confirmed !== true ||
        (command !== "pause" && command !== "resume" && command !== "cancel")) {
      throw new HttpError(400, "Confirm Pause, Resume, or Stop for the selected Merge.");
    }
    if (!this.devices.some(device => device.id === deviceId)) throw new HttpError(409, "The pairing was revoked.");
    try {
      const result = await archives.controlMerge(operationId, command);
      if (result.operationId !== operationId) throw new Error("Studio returned a different Merge operation.");
      if (!response.destroyed) jsonResponse(response, 200, { schemaVersion: 1, ...project(result) });
    } catch (error) { throw new HttpError(409, asErrorMessage(error)); }
  }

  private async handle(request: IncomingMessage, response: ServerResponse): Promise<void> {
    const requestServer = this.server;
    this.validateHost(request);
    const url = new URL(request.url ?? "/", "http://mobile.local");
    let path = url.pathname.replace(/\/+$/u, "") || "/";
    const browser = path.startsWith("/companion/api/");
    const browserOrigin = browser ? browserCompanionOrigin(request, this.port) : undefined;
    if (browser) {
      if (!browserOrigin || !acceptsBrowserCompanionRequest(request, this.port))
        throw new HttpError(403, "Open the companion from the same Studio address to connect.");
      path = path.slice("/companion/api".length);
      if (!path.startsWith("/v1/")) throw new HttpError(404, "Browser companion endpoint not found.");
    } else {
      if (serveBrowserCompanionAsset(request, response, path, this.port)) return;
      if (request.headers.origin) throw new HttpError(403, "Browser-origin requests are not accepted.");
    }
    if (request.method === "GET" && path === "/v1/health") {
      jsonResponse(response, 200, {
        schemaVersion: 1,
        protocolVersion: 2,
        service: "OmniCortex companion",
        samePersistentBrain: true,
        transportSecurity: this.allowLan
          ? "certificate-pinned-tls"
          : "loopback-http",
        ...(this.tlsIdentity
          ? { certificateSha256: this.tlsIdentity.certificateSha256 }
          : {})
      });
      return;
    }
    if (request.method === "POST" && path === "/v1/pair") {
      await this.pair(request, response, browserOrigin);
      return;
    }
    const broadcast = /^\/v1\/brains\/([^/]+)\/live-observation\/broadcast(?:\/([^/]+)(?:\/(claim|frames))?)?$/u.exec(path);
    if (broadcast) {
      const live = this.liveObservations;
      if (!live || browser || url.search) throw new HttpError(404, "iOS screen broadcasting is unavailable on this connection.");
      const brainId = requireId(broadcast[1], "brain id");
      const current = (deviceId: string) => !!requestServer && requestServer === this.server && !response.destroyed &&
        this.devices.some(entry => entry.id === deviceId);
      if (!broadcast[2] && request.method === "POST") {
        const { device } = await this.authenticate(request, response);
        await this.requireReadyBrain(brainId);
        jsonResponse(response, 201, await live.start(brainId, device.id, await readJson(request), () => current(device.id), true));
      } else if (broadcast[2]) {
        const sessionId = requireId(broadcast[2], "observation id");
        const credential = /^OmniScreenBroadcast ([A-Za-z0-9_-]{43})$/u.exec(request.headers.authorization ?? "")?.[1];
        if (!credential) throw new HttpError(401, "An exact iOS screen broadcast ticket is required.");
        if (broadcast[3] === "claim" && request.method === "POST") {
          jsonResponse(response, 200, live.claimBroadcast(brainId, sessionId, credential, current));
        } else if (broadcast[3] === "frames" && request.method === "POST") {
          jsonResponse(response, 200, await live.pushBroadcast(brainId, sessionId, credential, request, current));
        } else if (!broadcast[3] && request.method === "DELETE") {
          jsonResponse(response, 200, await live.stopBroadcast(brainId, sessionId, credential, current));
        } else throw new HttpError(404, "iOS screen broadcast endpoint not found.");
      } else throw new HttpError(404, "iOS screen broadcast endpoint not found.");
      return;
    }
    const { device } = await this.authenticate(request, response, browserOrigin);
    if (path === "/v1/ide/capabilities" || /^\/v1\/brains\/[^/]+\/ide(?:\/|$)/.test(path)) {
      // Native pairings explicitly share the app's session. This is NOT an
      // ownership bypass for existing browser/mobile companion routes.
      if (browser || !this.ideSessionBridge) throw new HttpError(404, "IDE connections are unavailable on this connection.");
      const pairing = this.agentPairing(device.id);
      await this.ideSessionBridge.handle(request, response, url, { deviceId: device.id, deviceName: device.name,
        signal: pairing.signal, assertCurrent: async () => {
          pairing.signal.throwIfAborted();
          if (!requestServer || this.server !== requestServer || !this.devices.includes(device))
            throw new HttpError(401, "This IDE pairing is no longer valid.");
        } });
      return;
    }
    if (request.method === "GET" && path === "/v1/session") {
      jsonResponse(response, 200, { schemaVersion: 1 });
      return;
    }
    if (browser && request.method === "POST" && path === "/v1/disconnect") {
      await this.retireBrowserSession(device.id, response);
      jsonResponse(response, 200, { schemaVersion: 1, disconnected: true });
      return;
    }
    if (request.method === "POST" && path === "/v1/build") {
      await this.buildOnHost(request, response, device.id);
      return;
    }
    if (request.method === "POST" && path === "/v1/build-material") {
      await this.stageMobileBuildMaterial(request, response, device.id);
      return;
    }
    if (request.method === "GET" && path === "/v1/build-material") {
      if (!this.archives?.listBuildMaterials) throw new HttpError(404, "Mobile Build files are unavailable.");
      const selections = await this.archives.listBuildMaterials(device.id);
      if (!this.devices.some(item => item.id === device.id)) throw new HttpError(409, "The pairing was revoked.");
      jsonResponse(response, 200, { schemaVersion: 1, selections: selections.filter(item => !this.busyBuildMaterials.has(item.id)) });
      return;
    }
    const buildMaterialMatch = /^\/v1\/build-material\/([^/]+)$/u.exec(path);
    if (request.method === "DELETE" && buildMaterialMatch) {
      await this.discardMobileBuildMaterial(response, requireId(buildMaterialMatch[1], "Build file selection id"), device.id);
      return;
    }
    if (request.method === "POST" && path === "/v1/merge") {
      await this.mergeOnHost(request, response, device.id);
      return;
    }
    if (request.method === "GET" && path === "/v1/merge-operations") {
      await this.mobileMergeOperations(request, response, device.id);
      return;
    }
    const mergeOperationMatch = /^\/v1\/merge-operations\/([^/]+)$/u.exec(path);
    if (request.method === "POST" && mergeOperationMatch) {
      await this.mobileMergeOperations(request, response, device.id, requireId(mergeOperationMatch[1], "Merge operation id"));
      return;
    }
    if (request.method === "POST" && path === "/v1/brain-import") {
      await this.importArchive(request, response, device.id);
      return;
    }
    if (request.method === "GET" && path === "/v1/brains") {
      await this.listBrains(response);
      return;
    }
    const agentsMatch = /^\/v1\/brains\/([^/]+)\/agents$/u.exec(path);
    if ((request.method === "GET" || request.method === "POST") && agentsMatch) {
      await this.agentManagement(request, response, requireId(agentsMatch[1], "brain id"), device.id, requestServer);
      return;
    }
    const evolutionMatch = /^\/v1\/brains\/([^/]+)\/evolution$/u.exec(path);
    if ((request.method === "GET" || request.method === "POST") && evolutionMatch) {
      await this.trainingEvolution(request, response, requireId(evolutionMatch[1], "brain id"), device.id);
      return;
    }
    const lifecycleMatch = /^\/v1\/brains\/([^/]+)\/lifecycle$/u.exec(path);
    if ((request.method === "GET" || request.method === "POST") && lifecycleMatch) {
      await this.lifecycle(request, response, requireId(lifecycleMatch[1], "brain id"), device.id);
      return;
    }
    const spillDirectoriesMatch = /^\/v1\/brains\/([^/]+)\/resources\/spill-directories$/u.exec(path);
    if (request.method === "GET" && spillDirectoriesMatch) {
      const brainId = requireId(spillDirectoriesMatch[1], "brain id");
      const brain = await this.requireReadyBrain(brainId);
      if (!this.spillDrivePicker) throw new HttpError(404, "Host spill-folder selection is unavailable.");
      const assertCurrent = () => {
        const browser = this.browserSessions.get(device.id);
        if (!requestServer || requestServer !== this.server || !this.devices.includes(device) ||
            browser && browser.expiresAt <= Date.now()) throw new HttpError(409, "The companion pairing ended.");
      };
      const listing = await this.spillDirectoryReviews.browse({ brainId, deviceId: device.id,
        configSha256: resourceConfigurationHash(brain.config), path: url.searchParams.get("path") ?? undefined,
        offset: url.searchParams.has("offset") ? Number(url.searchParams.get("offset")) : undefined },
        { signal: this.agentPairing(device.id).signal, assertCurrent });
      await this.admitCompanionMetadata(Buffer.byteLength(JSON.stringify(listing)) * 8 + 65536,
        "review companion host spill folders");
      assertCurrent(); if (response.destroyed) return; jsonResponse(response, 200, listing); return;
    }
    const resourcesMatch = /^\/v1\/brains\/([^/]+)\/resources$/u.exec(path);
    if ((request.method === "GET" || request.method === "POST") && resourcesMatch) {
      await this.resources(request, response, requireId(resourcesMatch[1], "brain id"), device);
      return;
    }
    const acceleratorMatch = /^\/v1\/brains\/([^/]+)\/accelerators$/u.exec(path);
    if (acceleratorMatch && (request.method === "GET" || request.method === "POST")) {
      await this.acceleratorResources(request, response, requireId(acceleratorMatch[1], "brain id"), device, requestServer);
      return;
    }
    const brainSettingsMatch = /^\/v1\/brains\/([^/]+)\/settings$/u.exec(path);
    if (brainSettingsMatch && (request.method === "GET" || request.method === "POST")) {
      await this.brainSettings(request, response, requireId(brainSettingsMatch[1], "brain id"), device.id);
      return;
    }
    const accessSource = /^\/v1\/brains\/([^/]+)\/access\/plugins\/([^/]+)\/source$/u.exec(path);
    const accessSettings = /^\/v1\/brains\/([^/]+)\/access\/settings$/u.exec(path);
    const accessAuth = /^\/v1\/brains\/([^/]+)\/access\/auth\/([^/]+)$/u.exec(path);
    if (request.method === "GET" && (accessSource || accessSettings || accessAuth)) {
      await this.accessControls(request, response, requireId((accessSource ?? accessSettings ?? accessAuth)![1], "brain id"),
        accessSource ? requireId(accessSource[2], "plugin id") : undefined, device, requestServer,
        accessSource ? { kind: "source", contentSha256: url.searchParams.get("contentSha256") ?? "" }
          : accessAuth ? { kind: "auth", authenticationId: requireId(accessAuth[2], "authentication id") } : { kind: "settings" });
      return;
    }
    const accessMatch = /^\/v1\/brains\/([^/]+)\/access(?:\/plugins\/([^/]+))?$/u.exec(path);
    if (accessMatch && (request.method === "GET" || request.method === "POST" && !accessMatch[2])) {
      await this.accessControls(request, response, requireId(accessMatch[1], "brain id"),
        accessMatch[2] ? requireId(accessMatch[2], "plugin id") : undefined, device, requestServer);
      return;
    }
    const mediaMatch = /^\/v1\/brains\/([^/]+)\/generated-media(?:\/([^/]+))?$/u.exec(path);
    if (mediaMatch && request.method === "GET") {
      const media = this.companionMedia, brainId = requireId(mediaMatch[1], "brain id");
      if (!media) throw new HttpError(404, "Companion generated media is unavailable on this host.");
      const current = () => !!requestServer && requestServer === this.server && !response.destroyed &&
        this.devices.some(entry => entry.id === device.id);
      await this.requireReadyBrain(brainId);
      if (mediaMatch[2]) await media.play(brainId, device.id, requireId(mediaMatch[2], "media playback id"), request, response, current);
      else jsonResponse(response, 200, await media.list(brainId, device.id, url.searchParams, current));
      return;
    }
    const liveMatch = /^\/v1\/brains\/([^/]+)\/live-observation(?:\/([^/]+)(\/frames)?)?$/u.exec(path);
    if (liveMatch) {
      const live = this.liveObservations, brainId = requireId(liveMatch[1], "brain id");
      if (!live) throw new HttpError(404, "Companion live observation is unavailable on this host.");
      const listener = this.server;
      const current = () => !!listener && listener === this.server && !response.destroyed &&
        this.devices.some(entry => entry.id === device.id);
      if (request.method === "POST" && liveMatch[2] === undefined) {
        await this.requireReadyBrain(brainId);
        jsonResponse(response, 201, await live.start(brainId, device.id, await readJson(request), current));
      } else if (request.method === "POST" && liveMatch[3]) {
        jsonResponse(response, 200, await live.push(brainId, device.id, requireId(liveMatch[2], "observation id"), request, current));
      } else if (request.method === "DELETE" && liveMatch[2] && !liveMatch[3]) {
        jsonResponse(response, 200, await live.stop(brainId, device.id, requireId(liveMatch[2], "observation id")));
      } else throw new HttpError(404, "Companion live observation endpoint not found.");
      return;
    }
    const exportMatch = /^\/v1\/brains\/([^/]+)\/export$/u.exec(path);
    if (request.method === "POST" && exportMatch) {
      await this.downloadArchive(request, response, requireId(exportMatch[1], "brain id"), device.id);
      return;
    }
    const mapActivityMatch = /^\/v1\/brains\/([^/]+)\/map\/activity(?:\/([^/]+))?$/u.exec(path);
    if (mapActivityMatch) {
      if (url.searchParams.size) throw new HttpError(400, "Live Brain Map activity does not accept cursor parameters.");
      await this.brainMapActivity(request, response, requireId(mapActivityMatch[1], "brain id"),
        mapActivityMatch[2] ? requireId(mapActivityMatch[2], "router observation id") : undefined, device, requestServer);
      return;
    }
    const mapMatch = /^\/v1\/brains\/([^/]+)\/map$/u.exec(path);
    if (request.method === "GET" && mapMatch) {
      await this.brainMap(response, requireId(mapMatch[1], "brain id"), url.searchParams, device, requestServer);
      return;
    }
    const pointsMatch = /^\/v1\/brains\/([^/]+)\/recovery-points$/u.exec(path);
    if ((request.method === "GET" || request.method === "POST") && pointsMatch) {
      await this.recoveryPoints(request, response, requireId(pointsMatch[1], "brain id"), device.id);
      return;
    }
    const restoreMatch = /^\/v1\/brains\/([^/]+)\/recovery-points\/([^/]+)\/restore$/u.exec(path);
    if (request.method === "POST" && restoreMatch) {
      await this.recoveryPoints(request, response, requireId(restoreMatch[1], "brain id"), device.id, requireId(restoreMatch[2], "Recovery Point id"));
      return;
    }
    const questionsMatch = /^\/v1\/brains\/([^/]+)\/questions$/u.exec(path);
    if (request.method === "GET" && questionsMatch) {
      await this.listQuestions(response, requireId(questionsMatch[1], "brain id"), device.id);
      return;
    }
    const answerMatch = /^\/v1\/brains\/([^/]+)\/questions\/([^/]+)\/respond$/u.exec(path);
    if (request.method === "POST" && answerMatch) {
      await this.answerQuestion(request, response, requireId(answerMatch[1], "brain id"),
        requireId(answerMatch[2], "question id"), device.id);
      return;
    }
    const messageMatch = /^\/v1\/brains\/([^/]+)\/messages$/u.exec(path);
    if (request.method === "GET" && messageMatch) {
      const brainId = requireId(messageMatch[1], "brain id");
      const beforeSequence = historyInteger(url, "beforeSequence", Number.MAX_SAFE_INTEGER);
      const limit = historyInteger(url, "limit", 200) ?? 200;
      if (beforeSequence !== undefined && !this.repository.conversationPage) {
        throw new HttpError(409, "Older history requires the conversation ledger on Studio.");
      }
      const page = this.repository.conversationPage
        ? await this.repository.conversationPage(brainId, beforeSequence, limit)
        : undefined;
      const legacyMessages = page
        ? []
        : (await this.repository.get(brainId)).messages;
      jsonResponse(response, 200, {
        schemaVersion: 1,
        messages: page
          ? page.entries.flatMap((entry) => entry.message ? [entry.message] : [])
          : legacyMessages,
        hasOlder: page?.hasOlder ?? false,
        nextBeforeSequence: page?.nextBeforeSequence
      });
      return;
    }
    const chatMatch = /^\/v1\/brains\/([^/]+)\/chat$/u.exec(path);
    if (request.method === "POST" && chatMatch) {
      await this.streamChat(request, response, requireId(chatMatch[1], "brain id"), device.id);
      return;
    }
    const resumeMatch = /^\/v1\/brains\/([^/]+)\/resume$/u.exec(path);
    if ((request.method === "GET" || request.method === "POST") && resumeMatch) {
      await this.resumeTurn(request, response, requireId(resumeMatch[1], "brain id"), device.id);
      return;
    }
    const fileReviewMatch = /^\/v1\/brains\/([^/]+)\/resume\/file-review$/u.exec(path);
    if (request.method === "POST" && fileReviewMatch) {
      await this.confirmPairedResumeReview(request, response, requireId(fileReviewMatch[1], "brain id"), device, "file", requestServer);
      return;
    }
    const turnReviewMatch = /^\/v1\/brains\/([^/]+)\/resume\/review$/u.exec(path);
    if (request.method === "POST" && turnReviewMatch) {
      await this.confirmPairedResumeReview(request, response, requireId(turnReviewMatch[1], "brain id"), device, "turn", requestServer);
      return;
    }
    const connectionReviewMatch = /^\/v1\/brains\/([^/]+)\/resume\/connection-review$/u.exec(path);
    if (request.method === "POST" && connectionReviewMatch) {
      await this.requestInheritedConnectionReview(request, response, requireId(connectionReviewMatch[1], "brain id"), device, requestServer);
      return;
    }
    const steerMatch = /^\/v1\/brains\/([^/]+)\/chat\/([^/]+)\/steer-best-work$/u.exec(path);
    if (request.method === "POST" && steerMatch) {
      await this.steerBestWork(request, response, requireId(steerMatch[1], "brain id"), requireId(steerMatch[2], "turn id"), device.id);
      return;
    }
    const reviewMatch = /^\/v1\/brains\/([^/]+)\/chat\/([^/]+)\/tool-review\/([^/]+)$/u.exec(path);
    if ((request.method === "GET" || request.method === "POST") && reviewMatch) {
      await this.reviewMobileTool(request, response, requireId(reviewMatch[1], "brain id"), requireId(reviewMatch[2], "turn id"),
        requireId(reviewMatch[3], "action event id"), device, requestServer);
      return;
    }
    const reviewsMatch = /^\/v1\/brains\/([^/]+)\/tool-reviews$/u.exec(path);
    if (request.method === "GET" && reviewsMatch) {
      await this.listMobileReviews(response, requireId(reviewsMatch[1], "brain id"), device.id);
      return;
    }
    const cancelMatch = /^\/v1\/brains\/([^/]+)\/chat\/([^/]+)\/cancel$/u.exec(path);
    if (request.method === "POST" && cancelMatch) {
      const brainId = requireId(cancelMatch[1], "brain id"), turnId = requireId(cancelMatch[2], "turn id");
      if (browser) this.requireTurnOwner(brainId, turnId, device.id);
      const cancelled = this.actions.cancel(brainId, turnId);
      jsonResponse(response, 200, { schemaVersion: 1, cancelled });
      return;
    }
    const pauseMatch = /^\/v1\/brains\/([^/]+)\/chat\/([^/]+)\/pause$/u.exec(path);
    if (request.method === "POST" && pauseMatch) {
      const brainId = requireId(pauseMatch[1], "brain id"), turnId = requireId(pauseMatch[2], "turn id");
      this.requireTurnOwner(brainId, turnId, device.id);
      if (!this.service.pauseInstanceTurn) throw new HttpError(404, "Mobile Pause is unavailable.");
      jsonResponse(response, 200, { requested: await this.service.pauseInstanceTurn(brainId, turnId) });
      return;
    }
    const experienceMatch = /^\/v1\/brains\/([^/]+)\/experience$/u.exec(path);
    if (request.method === "POST" && experienceMatch) {
      await this.ingestExperience(request, response, requireId(experienceMatch[1], "brain id"), undefined, { deviceId: device.id, browser });
      return;
    }
    const attachmentsMatch = /^\/v1\/brains\/([^/]+)\/attachments$/u.exec(path);
    if (request.method === "POST" && attachmentsMatch) {
      if (!this.taskFiles) throw new HttpError(404, "Mobile task attachments are unavailable.");
      await this.ingestExperience(request, response, requireId(attachmentsMatch[1], "brain id"), device.id);
      return;
    }
    const detachMatch = /^\/v1\/brains\/([^/]+)\/attachments\/([^/]+)$/u.exec(path);
    if (request.method === "DELETE" && detachMatch && this.taskFiles) {
      const brainId = requireId(detachMatch[1], "brain id"), id = requireId(detachMatch[2], "attachment id");
      const owned = this.stagedTaskFiles.get(id);
      if (!owned || owned.brainId !== brainId || owned.deviceId !== device.id || owned.busy)
        throw new HttpError(409, "This pending attachment is unavailable.");
      owned.busy = true;
      try {
        await this.taskFiles.remove(brainId, id);
        this.stagedTaskFiles.delete(id);
        jsonResponse(response, 200, { removed: true });
      } finally { owned.busy = false; }
      return;
    }
    throw new HttpError(404, "Mobile endpoint not found.");
  }
}
