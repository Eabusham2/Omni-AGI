import { createHash, createHmac, randomUUID } from "node:crypto";
import { AsyncLocalStorage } from "node:async_hooks";
import { chmodSync, constants, existsSync, fstatSync, lstatSync, mkdirSync, realpathSync, unlinkSync, type BigIntStats } from "node:fs";
import { link, mkdir, open, statfs, type FileHandle } from "node:fs/promises";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { freemem } from "node:os";
import { getHeapStatistics } from "node:v8";
import { DatabaseSync } from "node:sqlite";
import { sqliteFilename } from "./sqliteFilename";
import { isMiniCudaExecutionDevice, isMiniCudaPhysicalDevice } from "./miniConnectedCudaChat";
import { isNativeIntelMiniMetalId } from "./miniConnectedMetalChat";
import { decodeActiveMiniRegionalCudaProjectionCohort, decodeMiniRegionalProjection, miniRegionalProjectionMatchesDevice } from "./miniRegionalProjection";
import { MINI_REGIONAL_PROJECTION_LIMIT, type MiniRegionalProjection } from "../shared/miniRegionalProjection";
import { isMiniOptionalProjectionDeclaration } from "./miniOptionalProjection";
import { isMiniVulkanProjectionDeclaration } from "./miniVulkanProjection";
import { validManagedProcessBirth } from "./managedProcessIdentity";
import { requireIssuedGlobalResidency } from "./runtimeResidencyCollector";
import { requireSharedHostMemoryHeadroom, sharedHostMemoryReading } from "./sharedHostMemoryAdmission";
import { HostMemoryHeadroomRefused } from "./automationResources";
import { ChatOutputReceiveSource, type ChatOutputReceiveReadScope } from "./chatOutputReceive";
import type { ChatOutputDelivery } from "../shared/chatOutputDelivery";
import { checkedChatOutputDelivery } from "../shared/chatOutputDelivery";
import { adaptiveDiskReserve } from "./diskSpace";
import { ChatOutputReceiveExpectation, ChatOutputRamAuthority, chatOutputCustodyFor } from "./chatOutputCustody";
import { chatOutputRamCanonical, type ChatOutputRamReviewBody } from "../shared/chatOutputRam";
import type { BestWorkCheckpointRamAuthority, BestWorkCheckpointRamQuery } from "../shared/bestWorkCheckpointRam";
import { AgentParentObservationSource, requireAgentParentObservationSource, AgentParentOutputScope,
  requireAgentParentOutputScope, type AgentOutputCarryInventory, type AgentParentOutputReviewInventory,
  type CheckpointAgentOutputReviewInventory } from "./agentOutputTransfer";
import { BrainService } from "./brainService";
import type { BestWorkDeferredEffect } from "./bestWorkDeferredEffect";
import { AgentParentOperationSource, requireAgentParentOperationSource } from "./agentOperationJournal";
import { requireRepositoryAgentDataInstallation, type RepositoryAgentDataInstallation } from "./brainRepository";
import { requireReviewedStorageEnvelope, type ReviewedStorageEnvelope } from "./resourcePlanner";
import { BrainCloneRemovalIntent, requireBrainCloneHandle, requireBrainCloneRemovalIntent, requireBrainCloneRemovalProof,
  type BrainCloneOperationBinding, type BrainCloneRemovalProof } from "./brainCloneCustody";

interface OwnerMutation {
  kind: "saved" | "removed";
  poolBytes?: number;
}

export interface SharedRamSelection {
  readonly epoch: number;
  readonly previousBytes: number | null;
  readonly selectedBytes: number;
  readonly owner?: string;
  readonly previousOwner?: ActiveRuntimeRamDeclaration;
  readonly previousDevices?: readonly ActiveRuntimeDeviceDeclaration[];
}

export interface RuntimeDeviceDeclaration {
  deviceId: string; executionDevice: string; memoryGroupId: string;
  ceilingBytes: number; sharedWithRam: boolean;
}
export interface MiniChatDeviceGrant {
  /** Only the correlated stdio transport can pronounce one of these boundaries. */
  settle(outcome: "not-written" | "terminal" | "worker-closed"): boolean;
}
export interface MiniRegionalCudaGrantChoice {
  readonly declaration: Readonly<RuntimeDeviceDeclaration>;
  readonly scope: MiniRegionalProjection;
}
export type MiniMetalChatGrant = MiniChatDeviceGrant;
export type MiniCudaChatGrant = MiniChatDeviceGrant;
export interface ActiveRuntimeDeviceDeclaration {
  owner: string; device_id: string; execution_device: string; memory_group_id: string;
  ceiling: number; shared_with_ram: number; epoch: number; pid: number; session: string; selection_sha256: string;
}

export interface ActiveRuntimeRamDeclaration {
  owner: string; budget: number; maximum: number; minimum: number; demand: number;
  mode: "auto" | "manual"; epoch: number; pid: number; session: string;
}
export interface RuntimeResidencySnapshot {
  sampledAtMs: number; verified: boolean; familyResidentBytes: number;
  ownerResidentBytes: Record<string, number>;
}
export interface OwnerProcessInventoryPublication {
  sampledAtMs: number;
  collectionSequence: number;
  rootPid: number;
  rootBirthToken: string;
  owners: readonly { brainId: string; processes: readonly { pid: number; birthToken: string }[] }[];
}
export interface RuntimeRamAdmission {
  physicalCeilingBytes: number; availableRamBytes: number; minimumAdditionalBytes: number;
  mode: "auto" | "manual"; minimumBudgetBytes?: number; demandBytes?: number;
}
export interface RuntimeRamFamily { rootBrainId: string; maximumBytes: number }

export interface SharedResourceRegistryStatus {
  ledgerPath: string;
  largestConfiguredPoolBytes: number;
  globalRamCeilingBytes: number | null;
  pendingDeclarations: number;
  lastError?: string;
  activeRuntimeBudgets: Array<{ brainId: string; budgetBytes: number; mode: "auto" | "manual" }>;
  sharedHostOverheadBytes: number;
}

export interface RepositoryAgentDataStorageDemand {
  readonly repositoryRoot: string; readonly targetBrainId: string; readonly kind: "import" | "clone";
  readonly storagePoolMode: "auto" | "manual"; readonly minimumStoragePoolBytes: number;
  readonly currentLargestPoolBytes: number; readonly accountedUsedBytes: number; readonly pendingBytes: number;
  readonly newInodeBytes: number; readonly accountedPhysicalBytes: number; readonly newInodePhysicalBytes: number;
}
const repositoryAgentPreparationKey = {}, repositoryAgentPreparations = new WeakSet<RepositoryAgentDataPreparation>();
const repositoryAgentAccountingKey = {}, repositoryAgentAccountingReceipts = new WeakSet<RepositoryAgentDataAccountingReceipt>();
const repositoryAgentDataErrors = new WeakMap<object, RepositoryAgentDataInstallation>();
/** Private actual-owner fate only. Error-shaped JSON cannot retain or adopt a
 * destination, and the result never grants source/dispatch permission. */
export function repositoryAgentDataErrorInstallation(error: unknown): RepositoryAgentDataInstallation | undefined {
  return error !== null && typeof error === "object" ? repositoryAgentDataErrors.get(error) : undefined;
}
export class RepositoryAgentDataAccountingReceipt {
  constructor(key: object, private readonly installation: RepositoryAgentDataInstallation,
    private readonly selection: Readonly<{ storagePoolMode: "auto" | "manual"; sharedStoragePoolBytes: number }>,
    private readonly check: () => void) {
    if (key !== repositoryAgentAccountingKey) throw new Error("Repository file accounting has no private committed receipt issuer.");
    requireRepositoryAgentDataInstallation(installation); repositoryAgentAccountingReceipts.add(this);
    this.selection = Object.freeze({ ...selection }); Object.freeze(this);
  }
  require(installation: RepositoryAgentDataInstallation): Readonly<{ storagePoolMode: "auto" | "manual"; sharedStoragePoolBytes: number }> {
    if (!repositoryAgentAccountingReceipts.has(this) || installation !== this.installation)
      throw new Error("Repository data accounting receipt has another actual installation.");
    requireRepositoryAgentDataInstallation(installation); installation.requireCurrent(); this.check(); return this.selection;
  }
}
export function requireRepositoryAgentDataAccountingReceipt(value: unknown, installation: RepositoryAgentDataInstallation):
  asserts value is RepositoryAgentDataAccountingReceipt {
  if (!(value instanceof RepositoryAgentDataAccountingReceipt) || !repositoryAgentAccountingReceipts.has(value))
    throw new Error("Repository destination needs its actual private committed accounting receipt.");
  value.require(installation);
}
/** Registry-only preparation view. The constructor's internal operations are
 * issued solely by the private registry key, never supplied as file authority
 * by a renderer, archive, JSON record or ordinary caller. */
export class RepositoryAgentDataPreparation {
  constructor(key: object, readonly registry: SharedResourceRegistry, private readonly operations: {
    prepare(): Promise<void>; requireCurrent(): void; storageDemand(): Readonly<RepositoryAgentDataStorageDemand>;
    adopt(envelope: ReviewedStorageEnvelope): Promise<RepositoryAgentDataAccountingReceipt>;
    settleCommitted(): Promise<RepositoryAgentDataAccountingReceipt | undefined>;
    close(): Promise<void>;
  }) {
    if (key !== repositoryAgentPreparationKey) throw new Error("Repository file accounting has no private registry preparation issuer.");
    repositoryAgentPreparations.add(this);
    Object.freeze(operations); Object.freeze(this);
  }
  async prepare(): Promise<void> { requireRepositoryAgentDataPreparation(this); await this.operations.prepare(); }
  requireCurrent(): void { requireRepositoryAgentDataPreparation(this); this.operations.requireCurrent(); }
  storageDemand(): Readonly<RepositoryAgentDataStorageDemand> {
    this.requireCurrent(); return this.operations.storageDemand();
  }
  async adopt(envelope: ReviewedStorageEnvelope): Promise<RepositoryAgentDataAccountingReceipt> {
    requireRepositoryAgentDataPreparation(this); return this.operations.adopt(envelope);
  }
  async close(): Promise<void> { requireRepositoryAgentDataPreparation(this); await this.operations.close(); }
  async settleCommitted(): Promise<RepositoryAgentDataAccountingReceipt | undefined> {
    requireRepositoryAgentDataPreparation(this); return this.operations.settleCommitted();
  }
}
export function requireRepositoryAgentDataPreparation(value: unknown): asserts value is RepositoryAgentDataPreparation {
  if (!(value instanceof RepositoryAgentDataPreparation) || !repositoryAgentPreparations.has(value))
    throw new Error("Repository storage planning needs its actual private registry preparation.");
}

/** Canonical immutable local custody scope. Mutable publication selectors and
 * journal phases are deliberately authenticated by custody, not re-digested. */
function repositoryCustodyJson(binding: BrainCloneOperationBinding): string {
  return JSON.stringify({ operationId: binding.operationId, kind: binding.kind, root: binding.root,
    rootIdentity: { device: binding.rootIdentity.device, inode: binding.rootIdentity.inode, birth: binding.rootIdentity.birth },
    targetId: binding.targetId, sourceId: binding.sourceId,
    targetIdentity: { device: binding.targetIdentity.device, inode: binding.targetIdentity.inode, birth: binding.targetIdentity.birth },
    ownerPid: binding.ownerPid, ownerBirthToken: binding.ownerBirthToken, ownerSession: binding.ownerSession });
}

interface RepositoryAgentAliasManifest {
  token: string; identity: string; path: string; bytes: number; sha256: string;
  charge: number; physical: number; pool_group: string | null;
}
interface RepositoryAgentInstallRecord {
  operation_id: string; custody_json: string; custody_sha: string; target_owner: string;
  main_pid: number; main_session: string; state: "prepared" | "accounted" | "retired";
  manifest_sha: string; storage_mode: "auto" | "manual"; storage_bytes: number;
}
function repositoryAliasJson(row: RepositoryAgentAliasManifest): string {
  return JSON.stringify({ token: row.token, identity: row.identity, path: row.path, bytes: row.bytes,
    sha256: row.sha256, charge: row.charge, physical: row.physical, pool_group: row.pool_group });
}

function ownerId(value: string): string {
  if (typeof value !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/u.test(value)) {
    throw new Error("Shared resource owner must be a valid saved brain id.");
  }
  return value;
}

function byteCount(value: number): number {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error("Shared resource declaration must be a nonnegative safe byte count.");
  }
  return value;
}
function sameRuntimeRamRow(actual: Readonly<ActiveRuntimeRamDeclaration> | undefined,
  expected: Readonly<ActiveRuntimeRamDeclaration>): boolean {
  return actual !== undefined && (Object.keys(expected) as (keyof ActiveRuntimeRamDeclaration)[]).every(key => actual[key] === expected[key]);
}

export interface HostReceiveMemoryReading {
  residency: RuntimeResidencySnapshot;
  ownerMaximumBytes: number;
  freeBytes: number;
  heapAvailableBytes: number;
}
const hostReceiveKey = {}, hostReceiveLeases = new WeakSet<HostReceiveRamLease>();
const hostResultStorageKey = {}, hostResultStorageLeases = new WeakSet<HostResultStorageLease>();
const agentObservationStorageKey = {}, agentObservationStorageLeases = new WeakSet<AgentParentObservationStorageLease>();
const agentOperationStorageKey = {}, agentOperationStorageLeases = new WeakSet<AgentParentOperationStorageLease>();
interface HostMeasurementTicket {
  readonly registry: SharedResourceRegistry;
  active: boolean;
  readonly reads: Set<Promise<unknown>>;
}
const hostMeasurementContext = new AsyncLocalStorage<readonly HostMeasurementTicket[]>();

/** Actual durable immutable-result backing. A path/JSON receipt cannot issue it. */
export class HostResultStorageLease {
  #publishing = false;
  #published = false;
  #closed = false;
  constructor(key: object, readonly source: ChatOutputReceiveSource, readonly path: string,
    private readonly write: () => Promise<void>, private readonly check: () => void, private readonly closeBacking: () => Promise<void>,
    private readonly retireCopy: () => Promise<void>) {
    if (key !== hostResultStorageKey || !(source instanceof ChatOutputReceiveSource))
      throw new Error("Host result storage requires its actual admitted receive source and disk lease.");
    source.require(); hostResultStorageLeases.add(this);
    Object.defineProperties(this, { source: { writable: false, configurable: false }, path: { writable: false, configurable: false } });
  }
  get target(): Readonly<ChatOutputDelivery> { return this.source.target; }
  async publish(): Promise<void> {
    if (!hostResultStorageLeases.has(this) || this.#closed || this.#publishing) throw new Error("Host result publication has another active disk owner.");
    if (this.#published) { this.check(); return; }
    this.#publishing = true;
    try { await this.write(); this.check(); this.#published = true; }
    finally { this.#publishing = false; }
  }
  requirePublished(source: ChatOutputReceiveSource): void {
    if (!hostResultStorageLeases.has(this) || source !== this.source || !this.#published || this.#closed)
      throw new Error("Host result receipt awaits its exact durable disk publication.");
    this.check();
  }
  /** File charge remains in the native ledger; only the actual open FD ends. */
  async releaseOpenBacking(): Promise<void> {
    if (!hostResultStorageLeases.has(this) || !this.#published || this.#publishing)
      throw new Error("Host result cannot release an unpublished or in-flight backing.");
    if (this.#closed) return;
    await this.closeBacking(); this.#closed = true;
  }
  /** Failed Main copy only: original Worker result is NOT acknowledged. */
  async retireFailedCopy(): Promise<void> {
    if (!hostResultStorageLeases.has(this) || this.#publishing) throw new Error("Host result failed-copy cleanup has another active owner.");
    if (this.#closed) return;
    await this.retireCopy(); this.#closed = true;
  }
}

/** Actual parent-owned durable observation backing. Its JSON/path is never
 * authority to consume a child result or retire the child/parent RAM graph. */
export class AgentParentObservationStorageLease {
  #publishing = false; #published = false; #closed = false; #retiring = false; #discarded = false;
  constructor(key: object, readonly source: AgentParentObservationSource, readonly path: string,
    registry: SharedResourceRegistry, private readonly write: () => Promise<void>, private readonly check: () => void,
    private readonly closeBacking: () => Promise<void>, private readonly retireCopy: () => Promise<void>) {
    if (key !== agentObservationStorageKey) throw new Error("Agent observation storage has no private registry issuer.");
    requireAgentParentObservationSource(source, registry); agentObservationStorageLeases.add(this);
    Object.defineProperties(this, { source: { writable: false, configurable: false }, path: { writable: false, configurable: false } });
  }
  private pending(error: unknown): Error {
    return Object.assign(error instanceof Error ? error : new Error(String(error)),
      { agentObservationStoragePending: true, storageOwner: this });
  }
  async publish(): Promise<void> {
    if (!agentObservationStorageLeases.has(this) || this.#closed || this.#publishing || this.#retiring)
      throw this.pending(new Error("Agent observation publication retains another active storage operation."));
    if (this.#published) { try { this.check(); return; } catch (error) { throw this.pending(error); } }
    this.#publishing = true;
    try { await this.write(); this.check(); this.#published = true; }
    catch (error) { throw this.pending(error); }
    finally { this.#publishing = false; }
  }
  requirePublished(source: AgentParentObservationSource): void {
    if (!agentObservationStorageLeases.has(this) || source !== this.source || !this.#published || this.#closed || this.#retiring || this.#discarded)
      throw new Error("Agent parent observation awaits its exact privately published backing.");
    this.check();
  }
  /** Callback-free terminal ACK for the same private publication, not a read,
   * mutable source rebaseline or failed-copy/JSON completion grant. */
  requireClosedPublication(source: AgentParentObservationSource): void {
    if (!agentObservationStorageLeases.has(this) || source !== this.source || !this.#published || !this.#closed ||
        this.#publishing || this.#retiring || this.#discarded)
      throw new Error("Agent parent observation awaits its exact closed publication acknowledgement.");
  }
  requireEpochCarryQuiescent(source: AgentParentObservationSource): void {
    requireAgentParentObservationStorageLease(this, source);
    if (this.#publishing || this.#retiring || this.#closed || this.#discarded)
      throw new Error("Agent storage RAM carry requires its exact quiescent existing operation.");
  }
  /** The actual file/index charge remains after the open read/backing ends. */
  async releaseOpenBacking(): Promise<void> {
    if (!agentObservationStorageLeases.has(this) || !this.#published || this.#publishing || this.#retiring)
      throw this.pending(new Error("Agent observation cannot close unpublished or in-flight storage."));
    if (this.#closed) return;
    this.#retiring = true;
    try { await this.closeBacking(); this.#closed = true; }
    catch (error) { throw this.pending(error); }
    finally { this.#retiring = false; }
  }
  /** Exact failed copy only. A final or uncertain publication is never erased. */
  async retireFailedCopy(): Promise<void> {
    if (!agentObservationStorageLeases.has(this) || this.#publishing || this.#retiring)
      throw this.pending(new Error("Agent observation failed-copy cleanup retains an active storage operation."));
    if (this.#closed) return;
    this.#retiring = true;
    try { await this.retireCopy(); this.#closed = true; this.#discarded = true; }
    catch (error) { throw this.pending(error); }
    finally { this.#retiring = false; }
  }
}

/** Partial-publication cleanup ownership only; never a durable observation grant. */
export function requireAgentParentObservationStorageLease(value: unknown, source: AgentParentObservationSource):
  asserts value is AgentParentObservationStorageLease {
  if (!(value instanceof AgentParentObservationStorageLease) || !agentObservationStorageLeases.has(value) || value.source !== source)
    throw new Error("Agent observation storage has another actual private source/cleanup owner.");
}

/** Actual retained-operation backing, separately branded from child packets.
 * A historical record/path cannot authorize a fork, dispatch or continuation. */
export class AgentParentOperationStorageLease {
  #publishing = false; #published = false; #closed = false; #retiring = false; #discarded = false;
  constructor(key: object, readonly source: AgentParentOperationSource, readonly path: string,
    registry: SharedResourceRegistry, private readonly write: () => Promise<void>, private readonly check: () => void,
    private readonly closeBacking: () => Promise<void>, private readonly retireCopy: () => Promise<void>) {
    if (key !== agentOperationStorageKey) throw new Error("Agent operation storage has no private registry issuer.");
    requireAgentParentOperationSource(source, registry); agentOperationStorageLeases.add(this);
    Object.defineProperties(this, { source: { writable: false, configurable: false }, path: { writable: false, configurable: false } });
  }
  private pending(error: unknown): Error {
    return Object.assign(error instanceof Error ? error : new Error(String(error)),
      { agentOperationStoragePending: true, storageOwner: this });
  }
  async publish(): Promise<void> {
    if (!agentOperationStorageLeases.has(this) || this.#closed || this.#publishing || this.#retiring)
      throw this.pending(new Error("Agent operation publication retains another active storage operation."));
    if (this.#published) { try { this.check(); return; } catch (error) { throw this.pending(error); } }
    this.#publishing = true;
    try { await this.write(); this.check(); this.#published = true; }
    catch (error) { throw this.pending(error); }
    finally { this.#publishing = false; }
  }
  requirePublished(source: AgentParentOperationSource): void {
    if (!agentOperationStorageLeases.has(this) || source !== this.source || !this.#published || this.#closed || this.#retiring || this.#discarded)
      throw new Error("Agent operation awaits its exact privately published backing.");
    this.check();
  }
  requireClosedPublication(source: AgentParentOperationSource): void {
    if (!agentOperationStorageLeases.has(this) || source !== this.source || !this.#published || !this.#closed ||
        this.#publishing || this.#retiring || this.#discarded)
      throw new Error("Agent operation awaits its exact closed publication acknowledgement.");
  }
  requireEpochCarryQuiescent(source: AgentParentOperationSource): void {
    requireAgentParentOperationStorageLease(this, source);
    if (this.#publishing || this.#retiring || this.#closed || this.#discarded)
      throw new Error("Agent operation storage RAM carry requires its exact quiescent existing operation.");
  }
  async releaseOpenBacking(): Promise<void> {
    if (!agentOperationStorageLeases.has(this) || !this.#published || this.#publishing || this.#retiring)
      throw this.pending(new Error("Agent operation cannot close unpublished or in-flight storage."));
    if (this.#closed) return;
    this.#retiring = true;
    try { await this.closeBacking(); this.#closed = true; }
    catch (error) { throw this.pending(error); }
    finally { this.#retiring = false; }
  }
  async retireFailedCopy(): Promise<void> {
    if (!agentOperationStorageLeases.has(this) || this.#publishing || this.#retiring)
      throw this.pending(new Error("Agent operation failed-copy cleanup retains an active storage operation."));
    if (this.#closed) return;
    this.#retiring = true;
    try { await this.retireCopy(); this.#closed = true; this.#discarded = true; }
    catch (error) { throw this.pending(error); }
    finally { this.#retiring = false; }
  }
}

/** Exact failed-copy custody only, not a published operation/dispatch grant. */
export function requireAgentParentOperationStorageLease(value: unknown, source: AgentParentOperationSource):
  asserts value is AgentParentOperationStorageLease {
  if (!(value instanceof AgentParentOperationStorageLease) || !agentOperationStorageLeases.has(value) || value.source !== source)
    throw new Error("Agent operation storage has another actual private source/cleanup owner.");
}

type AgentSpoolSourceSelection = { readonly kind: "observation"; readonly source: AgentParentObservationSource } |
  { readonly kind: "operation"; readonly source: AgentParentOperationSource };
type AgentSpoolStorageLease = AgentParentObservationStorageLease | AgentParentOperationStorageLease;

/** An actual SQLite allocation reservation, not a runtime declaration. */
export class HostReceiveRamLease {
  #workspaceBytes: number;
  private backing?: Buffer;
  private ending = false;
  private retired = false;
  constructor(key: object, readonly bodyBytes: number,
    private readonly current: () => void, private readonly finish: (actualBackingBytes: number) => Promise<void>,
    private readonly copyGate: () => void = () => undefined, forecastBytes = bodyBytes) {
    if (key !== hostReceiveKey) throw new Error("Host receive requires its issued atomic allocation lease.");
    this.#workspaceBytes = forecastBytes - bodyBytes;
    hostReceiveLeases.add(this);
    Object.defineProperty(this, "bodyBytes", { writable: false, configurable: false });
  }
  require(): void {
    this.requireHeld();
    this.current();
  }
  /** Existing pending promise only; never admission for another allocation. */
  requireHeld(): void {
    if (!hostReceiveLeases.has(this) || this.retired || this.ending) throw new Error("Host receive allocation is no longer open.");
  }
  requireCopyBoundary(): void { this.requireHeld(); this.copyGate(); }
  /** Already-reserved read/parse scratch only; never a new copy allowance. */
  readonlyWorkspaceBytes(): number {
    this.requireCopyBoundary();
    return this.#workspaceBytes;
  }
  bindBacking(value: Buffer): void {
    this.require();
    if (this.backing || !Buffer.isBuffer(value) || value.length !== this.bodyBytes || value.byteOffset !== 0 ||
        value.buffer.byteLength !== value.length) throw new Error("Host receive requires its exact dedicated, non-pooled backing.");
    this.backing = value;
  }
  /** Caller owns the actual no-more-copy boundary; a JSON receipt cannot mint it. */
  async endAllocationPhase(): Promise<void> {
    if (!hostReceiveLeases.has(this)) throw new Error("Host receive cleanup has another allocation owner.");
    if (this.retired) return;
    this.ending = true;
    // Keep the actual backing alive through the fresh global observation.
    await this.finish(this.backing?.buffer.byteLength ?? 0);
    this.backing = undefined;
    this.retired = true;
  }
}

interface HostReceiveGrant {
  readonly owner: string; readonly workerPid: number; readonly mainPid: number; readonly mainSession: string;
  readonly lease: HostReceiveRamLease; agentScope?: AgentParentOutputScope;
  epoch: number; retired: boolean; allocationReturned: boolean;
}
interface RetiredAgentReceiveGrant {
  readonly owner: string; readonly workerPid: number; readonly mainPid: number; readonly mainSession: string;
  readonly epoch: number; readonly allocationReturned: boolean; readonly scope: WeakRef<AgentParentOutputScope>;
}
type AgentScopeAdmission = {
  readonly originEpoch: number; readonly workerPid: number;
  selection: Readonly<ActiveRuntimeRamDeclaration>;
} & ({ readonly kind: "checkpoint"; readonly checkpoint: WeakRef<BestWorkDeferredEffect> } |
  { readonly kind: "committed"; readonly parentResult: WeakRef<AgentParentOutputReviewInventory["parentResult"]>;
    readonly parentCore: WeakRef<AgentParentOutputReviewInventory["parentCore"]>; readonly expectation: WeakRef<ChatOutputReceiveExpectation> });
interface AgentStorageAdmission {
  readonly kind: AgentSpoolSourceSelection["kind"];
  readonly source: AgentParentObservationSource | AgentParentOperationSource; readonly scope: AgentParentOutputScope; readonly originEpoch: number;
  selection: Readonly<ActiveRuntimeRamDeclaration>;
  scratchLease?: HostReceiveRamLease; cleanupOnlyLease?: HostReceiveRamLease;
  requireFiles(): void;
  requireQuiescent(): void;
}
interface HostReceiveEpochCarryReceipt {
  readonly expectation: ChatOutputReceiveExpectation;
  readonly disposition: "accepted" | "cancelled";
  readonly selection: Readonly<ActiveRuntimeRamDeclaration>;
  readonly issuedSelection?: SharedRamSelection;
}
type CheckpointAgentRamReviewGuard = (scopes: readonly AgentParentOutputScope[]) => void;
interface CheckpointAgentRamCarryStage {
  readonly carry: CheckpointAgentRamCarry; readonly service: BrainService; readonly requireReview: CheckpointAgentRamReviewGuard;
  readonly scopes: readonly AgentParentOutputScope[];
  readonly inventories: ReadonlyMap<AgentParentOutputScope, CheckpointAgentOutputReviewInventory>;
  readonly grants: ReadonlySet<HostReceiveGrant>; readonly storage: ReadonlySet<AgentStorageAdmission>;
  sealed: boolean; selection?: SharedRamSelection;
}
type CheckpointAgentRamCarryReceipt =
  { readonly disposition: "accepted"; readonly row: Readonly<ActiveRuntimeRamDeclaration>; readonly selection: SharedRamSelection } |
  { readonly disposition: "cancelled" };
const checkpointCarryKey = {};
/** Actual pre-Core cohort. Neither a copied epoch nor a host-output result
 * can mint this registry-issued transition. */
export class CheckpointAgentRamCarry {
  readonly #cohort: WeakSet<AgentParentOutputScope>;
  readonly previousEpoch: number;
  constructor(key: object, readonly registry: SharedResourceRegistry, readonly owner: string,
    readonly previousSelection: Readonly<ActiveRuntimeRamDeclaration>, scopes: readonly AgentParentOutputScope[]) {
    if (key !== checkpointCarryKey) throw new Error("Checkpoint RAM carry needs its actual registry issuer.");
    this.#cohort = new WeakSet(scopes); this.previousEpoch = previousSelection.epoch; Object.freeze(this);
  }
  requireScope(registry: SharedResourceRegistry, scope: AgentParentOutputScope): void {
    if (this.registry !== registry || !this.#cohort.has(scope)) throw new Error("Checkpoint RAM carry has another registry/scope.");
  }
}
const carryKey = {}, epochCarries = new WeakSet<HostReceiveEpochCarry>();
const agentCarryKey = {}, agentEpochCarries = new WeakSet<AgentParentOutputEpochCarry>();
/** A prepared same-parent Scope cohort member. Its accepted row comes ONLY
 * from the actual HostReceive carry; data/epoch copies cannot issue it. */
export class AgentParentOutputEpochCarry {
  #state: "prepared" | "accepted" | "cancelled" = "prepared";
  #accepted?: Readonly<ActiveRuntimeRamDeclaration>;
  #inventory?: AgentParentOutputReviewInventory;
  #inventoryHistory?: WeakRef<AgentParentOutputReviewInventory>;
  constructor(key: object, readonly registry: SharedResourceRegistry, readonly scope: AgentParentOutputScope,
    readonly expectation: ChatOutputReceiveExpectation, readonly hostCarry: HostReceiveEpochCarry,
    inventory: AgentParentOutputReviewInventory, readonly previousSelection: Readonly<ActiveRuntimeRamDeclaration>) {
    if (key !== agentCarryKey) throw new Error("Agent RAM carry has no actual registry issuer.");
    this.#inventory = inventory; this.#inventoryHistory = new WeakRef(inventory);
    agentEpochCarries.add(this);
    for (const name of ["registry", "scope", "expectation", "hostCarry", "previousSelection"])
      Object.defineProperty(this, name, { writable: false, configurable: false });
  }
  get inventory(): AgentParentOutputReviewInventory {
    const value = this.#inventory ?? this.#inventoryHistory?.deref();
    if (!value) throw new Error("Settled agent carry no longer owns its original heavy inventory.");
    return value;
  }
  require(registry: SharedResourceRegistry, scope: AgentParentOutputScope, expectation: ChatOutputReceiveExpectation): void {
    if (!agentEpochCarries.has(this) || this.registry !== registry || this.scope !== scope || this.expectation !== expectation)
      throw new Error("Agent RAM carry changed its actual registry/Scope/expectation.");
  }
  requirePrepared(registry: SharedResourceRegistry, scope: AgentParentOutputScope, expectation: ChatOutputReceiveExpectation): void {
    this.require(registry, scope, expectation);
    if (this.#state !== "prepared") throw new Error("Agent RAM carry is not its actual prepared transition.");
  }
  acceptedSelection(registry: SharedResourceRegistry, scope: AgentParentOutputScope,
    expectation: ChatOutputReceiveExpectation): Readonly<ActiveRuntimeRamDeclaration> {
    this.require(registry, scope, expectation);
    if (this.#state !== "accepted" || !this.#accepted) throw new Error("Agent RAM carry has no actual accepted Host selection.");
    return this.#accepted;
  }
  requireCancelled(registry: SharedResourceRegistry, scope: AgentParentOutputScope, expectation: ChatOutputReceiveExpectation): void {
    this.require(registry, scope, expectation);
    if (this.#state !== "cancelled") throw new Error("Agent RAM carry has no actual preselection cancellation.");
  }
  accept(key: object, selection: Readonly<ActiveRuntimeRamDeclaration>): void {
    if (key !== agentCarryKey || !agentEpochCarries.has(this) || this.#state !== "prepared")
      throw new Error("Agent RAM carry cannot publish an unissued accepted row.");
    this.#inventory = undefined;
    this.#accepted = selection; this.#state = "accepted";
  }
  cancel(key: object): void {
    if (key !== agentCarryKey || !agentEpochCarries.has(this) || this.#state !== "prepared")
      throw new Error("Agent RAM carry cannot cancel another transition.");
    this.#inventory = undefined;
    this.#state = "cancelled";
  }
}
export function requireAgentParentOutputEpochCarry(value: unknown, scope: AgentParentOutputScope,
  expectation: ChatOutputReceiveExpectation): asserts value is AgentParentOutputEpochCarry {
  if (!(value instanceof AgentParentOutputEpochCarry) || !agentEpochCarries.has(value))
    throw new Error("Agent RAM carry needs its actual private registry issuer.");
  value.require(value.registry, scope, expectation);
}
/** Actual existing leases/backings only. It never allocates or forgives bytes. */
export class HostReceiveEpochCarry {
  #active = true;
  #grants: readonly HostReceiveGrant[];
  constructor(key: object, readonly registry: SharedResourceRegistry, readonly expectation: ChatOutputReceiveExpectation,
    readonly owner: string, readonly previousEpoch: number, grants: readonly HostReceiveGrant[],
    readonly previousSelection: Readonly<ActiveRuntimeRamDeclaration>) {
    if (key !== carryKey) throw new Error("Receive epoch carry requires the actual registry issuer.");
    this.#grants = grants;
    epochCarries.add(this);
    for (const name of ["registry", "expectation", "owner", "previousEpoch", "previousSelection"])
      Object.defineProperty(this, name, { writable: false, configurable: false });
  }
  requireIdentity(registry: SharedResourceRegistry, expectation: ChatOutputReceiveExpectation): void {
    if (!epochCarries.has(this) || this.registry !== registry || this.expectation !== expectation)
      throw new Error("Receive epoch carry lost its actual original registry/source owner.");
  }
  require(registry: SharedResourceRegistry, expectation: ChatOutputReceiveExpectation): void {
    this.requireIdentity(registry, expectation);
    if (!this.#active) throw new Error("Receive epoch carry already settled its actual transition.");
  }
  close(key: object): void {
    if (key !== carryKey || !epochCarries.has(this)) throw new Error("Receive epoch carry cannot close another transition.");
    this.#active = false; this.#grants = [];
  }
  includes(key: object, grant: HostReceiveGrant): boolean {
    if (key !== carryKey || !epochCarries.has(this)) throw new Error("Receive epoch carry cannot expose allocation bindings.");
    return this.#grants.includes(grant);
  }
}
const reviewKey = {}, ramReviews = new WeakSet<ChatOutputRamReview>();
const checkpointWorkerRamReviews = new WeakSet<CheckpointAgentRamWorkerReview>();
export interface CheckpointAgentRamWorkerReview {
  readonly registry: SharedResourceRegistry;
  readonly carry: CheckpointAgentRamCarry;
  readonly selection: SharedRamSelection;
  readonly token: string;
  readonly authority: Readonly<{ query: BestWorkCheckpointRamQuery }>;
  readonly body: Readonly<ChatOutputRamReviewBody>;
  readonly bodyJson: string;
  readonly mac: string;
}
type SignedRamReviewRow = Pick<ChatOutputRamReview, "token" | "body" | "bodyJson" | "mac"> & {
  readonly authority: { readonly query: { readonly brainId: string } };
};
/** Retained exact Main review row; a JSON copy cannot dispatch adoption. */
export class ChatOutputRamReview {
  readonly token = randomUUID().replaceAll("-", "");
  constructor(key: object, readonly registry: SharedResourceRegistry, readonly authority: ChatOutputRamAuthority,
    readonly selection: SharedRamSelection, readonly body: Readonly<ChatOutputRamReviewBody>,
    readonly bodyJson: string, readonly mac: string) {
    if (key !== reviewKey) throw new Error("Reply RAM review requires its actual registry issuer.");
    ramReviews.add(this);
  }
  require(expectation: ChatOutputReceiveExpectation): void {
    if (!ramReviews.has(this)) throw new Error("Reply RAM review has no actual private row issuer.");
    this.authority.require(expectation);
  }
  parameters(expectation: ChatOutputReceiveExpectation): Record<string, unknown> {
    this.require(expectation);
    return { ...this.authority.query, format: "omni-chat-output-ram-review", reviewToken: this.token };
  }
}

/**
 * Trusted desktop declarations and explicitly issued host-receive allocations.
 * Declaration paths never credit Python leases/file identities/spill_used.
 */
export class SharedResourceRegistry {
  readonly ledgerPath: string;
  private readonly database: DatabaseSync;
  private readonly session = randomUUID();
  private readonly pending = new Map<string, OwnerMutation>();
  private readonly pendingRamRestores = new Map<string, SharedRamSelection>();
  private readonly restoredRamSelections = new WeakMap<SharedRamSelection, ActiveRuntimeRamDeclaration>();
  private readonly pendingRuntimeReleases = new Map<string, { epoch?: number }>();
  private selectionEpoch = 0;
  private lastError?: string;
  private invalidDeclaration?: string;
  private closed = false;
  private residencyCollector?: () => Promise<RuntimeResidencySnapshot>;
  private runtimeFamilyResolver?: (brainId: string) => RuntimeRamFamily | undefined;
  private pendingSelectionRefresh?: Promise<void>;
  private readonly hostReceiveRetirements = new Set<HostReceiveRamLease>();
  private readonly hostReceiveGrants = new Map<HostReceiveRamLease, HostReceiveGrant>();
  private readonly retiredAgentReceiveGrants = new WeakMap<HostReceiveRamLease, RetiredAgentReceiveGrant>();
  private readonly hostReceiveEpochCarries = new Map<string, HostReceiveEpochCarry>();
  private readonly hostReceiveEpochCarryReceipts = new WeakMap<HostReceiveEpochCarry, HostReceiveEpochCarryReceipt>();
  private readonly checkpointAgentRamCarries = new Map<string, CheckpointAgentRamCarryStage>();
  private readonly checkpointAgentRamCarryReceipts = new WeakMap<CheckpointAgentRamCarry, CheckpointAgentRamCarryReceipt>();
  private readonly agentParentOutputEpochCarries = new WeakMap<HostReceiveEpochCarry, Map<AgentParentOutputScope, AgentParentOutputEpochCarry>>();
  private readonly agentScopeAdmissions = new WeakMap<AgentParentOutputScope, AgentScopeAdmission>();
  private readonly issuedRuntimeSelections = new Map<string, { selection: SharedRamSelection; row: ActiveRuntimeRamDeclaration; previous?: ActiveRuntimeRamDeclaration }>();
  private readonly miniChatDeviceGrants = new Map<string, { ram: ActiveRuntimeRamDeclaration; devices: readonly ActiveRuntimeDeviceDeclaration[] }>();
  private readonly miniTrainingCandidates = new WeakMap<SharedRamSelection, Readonly<RuntimeDeviceDeclaration>>();
  private readonly pendingOutputRamReviews = new Set<ChatOutputRamReview>();
  private readonly hostResultStorageOwners = new WeakMap<ChatOutputReceiveSource, HostResultStorageLease>();
  private readonly hostResultStorageRetirements = new Set<HostResultStorageLease>();
  private readonly agentObservationStorageOwners = new WeakMap<AgentParentObservationSource, AgentParentObservationStorageLease>();
  private readonly agentOperationStorageOwners = new WeakMap<AgentParentOperationSource, AgentParentOperationStorageLease>();
  private readonly agentSpoolStorageRetirements = new Set<AgentSpoolStorageLease>();
  private readonly agentSpoolStorageAdmissions = new WeakMap<AgentSpoolStorageLease, AgentStorageAdmission>();
  private readonly repositoryAgentPreparations = new WeakMap<RepositoryAgentDataInstallation, RepositoryAgentDataPreparation>();
  private readonly repositoryAgentRetirements = new Set<RepositoryAgentDataPreparation>();
  private readonly repositoryAgentPreparationOperations = new WeakMap<RepositoryAgentDataPreparation, string>();
  private repositoryAgentMetadataAdmission?: (bytes: number, purpose: string) => Promise<void>;
  private hostMeasurementTail: Promise<void> = Promise.resolve();
  private hostMeasurementTicket?: HostMeasurementTicket;
  private readonly hostMeasurementCounts = new Map<string, { active: number; queued: number }>();
  private hostMeasurementActive = 0;
  private hostMeasurementQueued = 0;

  constructor(
    path: string,
    private readonly diagnostic: (message: string) => void = (message) => console.warn(message)
  ) {
    if (!isAbsolute(path)) throw new Error("Shared resource ledger must be an absolute app-managed path.");
    this.ledgerPath = resolve(path);
    mkdirSync(dirname(this.ledgerPath), { recursive: true, mode: 0o700 });
    if (existsSync(this.ledgerPath) && lstatSync(this.ledgerPath).isSymbolicLink()) {
      throw new Error("Shared resource ledger cannot be a symbolic link.");
    }
    this.database = new DatabaseSync(sqliteFilename(this.ledgerPath));
    chmodSync(this.ledgerPath, 0o600);
    // Declaration observers must not add a multi-second stall to a committed
    // reply. Contention is queued/reported, then admission retries fail closed.
    this.database.exec("PRAGMA busy_timeout=100; PRAGMA synchronous=FULL;");
    this.transaction(() => {
      this.database.exec(`
        CREATE TABLE IF NOT EXISTS owners(
          owner TEXT PRIMARY KEY, pool INTEGER NOT NULL, ram INTEGER,
          pid INTEGER NOT NULL, session TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS policy(key TEXT PRIMARY KEY, bytes INTEGER NOT NULL);
        -- Deletion/accounting protection only. These rows never grant a live
        -- process, Source, read, drive-picker or execution permission.
        CREATE TABLE IF NOT EXISTS native_media_data_retention(
          token TEXT PRIMARY KEY NOT NULL,owner TEXT NOT NULL,operation_id TEXT NOT NULL,
          intent_sha256 TEXT NOT NULL,namespace TEXT NOT NULL,ordinal INTEGER NOT NULL,
          role TEXT NOT NULL,pool_id TEXT,path TEXT NOT NULL,directory_dev TEXT NOT NULL,
          directory_ino TEXT NOT NULL,identity TEXT,state TEXT NOT NULL CHECK(state IN ('prepared','bound'))
        );
        CREATE INDEX IF NOT EXISTS native_media_retention_identity ON native_media_data_retention(identity);
        CREATE INDEX IF NOT EXISTS native_media_retention_owner_op ON native_media_data_retention(owner,operation_id);
        CREATE INDEX IF NOT EXISTS owner_pool ON owners(pool);
        CREATE TABLE IF NOT EXISTS active_runtime_ram(
          owner TEXT PRIMARY KEY,budget INTEGER NOT NULL,maximum INTEGER NOT NULL,minimum INTEGER NOT NULL,demand INTEGER NOT NULL,
          mode TEXT NOT NULL,epoch INTEGER NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS active_runtime_devices(
          owner TEXT NOT NULL,device_id TEXT NOT NULL,execution_device TEXT NOT NULL,memory_group_id TEXT NOT NULL,
          ceiling INTEGER NOT NULL,shared_with_ram INTEGER NOT NULL,epoch INTEGER NOT NULL,pid INTEGER NOT NULL,
          session TEXT NOT NULL,selection_sha256 TEXT NOT NULL,PRIMARY KEY(owner,device_id)
        );
        CREATE TABLE IF NOT EXISTS mini_regional_projection_grants(
          owner TEXT PRIMARY KEY,selection_sha256 TEXT NOT NULL,scope_sha256 TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS mini_regional_cuda_projection_cohorts(
          owner TEXT NOT NULL,selection_sha256 TEXT NOT NULL,cohort_sha256 TEXT NOT NULL,scope_sha256 TEXT NOT NULL,
          PRIMARY KEY(owner,selection_sha256)
        );
        CREATE TABLE IF NOT EXISTS managed_process_sessions(
          session TEXT PRIMARY KEY,main_pid INTEGER NOT NULL,main_birth TEXT NOT NULL,
          collection_sequence INTEGER NOT NULL,sampled_at_ms INTEGER NOT NULL,payload_sha256 TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS managed_process_owners(
          session TEXT NOT NULL,owner TEXT NOT NULL,PRIMARY KEY(session,owner)
        );
        CREATE TABLE IF NOT EXISTS managed_process_inventory(
          session TEXT NOT NULL,owner TEXT NOT NULL,pid INTEGER NOT NULL,birth TEXT NOT NULL,
          PRIMARY KEY(session,pid)
        );
      `);
    });
  }

  private transaction<T>(operation: () => T): T {
    if (this.closed) throw new Error("Shared resource registry is closed.");
    this.database.exec("BEGIN IMMEDIATE");
    try {
      const result = operation();
      this.database.exec("COMMIT");
      return result;
    } catch (error) {
      this.database.exec("ROLLBACK");
      throw error;
    }
  }

  private recordError(error: unknown): void {
    const message = error instanceof Error ? error.message : String(error);
    const changed = message !== this.lastError;
    this.lastError = message;
    if (changed) {
      try {
        this.diagnostic(`Shared resource declaration pending: ${message}`);
      } catch {
        // Diagnostics cannot convert an already durable brain save to failure.
      }
    }
  }

  /** Even incomplete/malformed DATA bindings conservatively protect their
   * exact token or inode charge. Do not parse them into execution authority or
   * infer release from owner removal, a dead process or an old session. */
  private nativeMediaRetainsToken(token: string): boolean {
    return !!this.database.prepare("SELECT 1 FROM native_media_data_retention WHERE token=? LIMIT 1").get(token);
  }
  private nativeMediaRetainsIdentity(identity: string): boolean {
    return !!this.database.prepare("SELECT 1 FROM native_media_data_retention WHERE identity=? LIMIT 1").get(identity);
  }

  private upsertOwner(id: string, poolBytes: number, ramBytes?: number): void {
    this.database.prepare(`
      INSERT INTO owners(owner,pool,ram,pid,session) VALUES(?,?,?,?,?)
      ON CONFLICT(owner) DO UPDATE SET
        pool=excluded.pool, ram=COALESCE(excluded.ram,owners.ram),
        pid=excluded.pid, session=excluded.session
    `).run(id, poolBytes, ramBytes ?? null, process.pid, this.session);
  }

  private ramCeiling(): number | null {
    const row = this.database.prepare("SELECT bytes FROM policy WHERE key='ram'").get();
    return row ? byteCount(Number(row.bytes)) : null;
  }

  private runtimeRows(): ActiveRuntimeRamDeclaration[] {
    return this.database.prepare("SELECT * FROM active_runtime_ram ORDER BY owner").all() as unknown as ActiveRuntimeRamDeclaration[];
  }
  private deviceRows(owner: string): ActiveRuntimeDeviceDeclaration[] {
    return this.database.prepare("SELECT * FROM active_runtime_devices WHERE owner=? ORDER BY device_id")
      .all(owner) as unknown as ActiveRuntimeDeviceDeclaration[];
  }

  private publishDevices(runtime: ActiveRuntimeRamDeclaration, declarations: readonly RuntimeDeviceDeclaration[], miniProjection = false): void {
    if (this.miniChatDeviceGrants.has(runtime.owner)) throw new Error("Connected Mini projection Chat retains its original device selection.");
    const checked: RuntimeDeviceDeclaration[] = [], devices = new Set<string>(), execution = new Set<string>();
    for (const raw of declarations) {
      if (!raw || Object.keys(raw).sort().join(",") !== "ceilingBytes,deviceId,executionDevice,memoryGroupId,sharedWithRam"
          || !/^[A-Za-z0-9][A-Za-z0-9:._-]{0,255}$/.test(raw.deviceId)
          || !/^[A-Za-z0-9][A-Za-z0-9:._-]{0,255}$/.test(raw.memoryGroupId)
          || !(/^(?:(?:cuda|xpu|npu|tpu|lpu):[0-9]+|mps)$/.test(raw.executionDevice) || miniProjection &&
            (isMiniVulkanProjectionDeclaration(raw) || typeof raw.executionDevice === "string" &&
              raw.executionDevice.startsWith("graphnpu:") && isMiniOptionalProjectionDeclaration(raw)))
          || typeof raw.sharedWithRam !== "boolean"
          || raw.sharedWithRam !== (raw.memoryGroupId === "ram:system")
          || devices.has(raw.deviceId) || execution.has(raw.executionDevice)) {
        throw new Error("Runtime accelerator declaration must identify an exact selected physical device.");
      }
      devices.add(raw.deviceId); execution.add(raw.executionDevice);
      checked.push({ ...raw, ceilingBytes: Math.min(byteCount(raw.ceilingBytes), raw.sharedWithRam ? runtime.budget : Number.MAX_SAFE_INTEGER) });
    }
    this.database.prepare("DELETE FROM mini_regional_projection_grants WHERE owner=?").run(runtime.owner);
    this.database.prepare("DELETE FROM mini_regional_cuda_projection_cohorts WHERE owner=?").run(runtime.owner);
    this.database.prepare("DELETE FROM active_runtime_devices WHERE owner=?").run(runtime.owner);
    const insert = this.database.prepare("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)");
    for (const item of checked) {
      const identity = { format: "omni-runtime-device-selection", version: 1, owner: runtime.owner,
        deviceId: item.deviceId, executionDevice: item.executionDevice, memoryGroupId: item.memoryGroupId,
        ceilingBytes: item.ceilingBytes, sharedWithRam: item.sharedWithRam, epoch: runtime.epoch,
        pid: runtime.pid, session: runtime.session };
      const signature = createHash("sha256").update(JSON.stringify(identity)).digest("hex");
      insert.run(runtime.owner, item.deviceId, item.executionDevice, item.memoryGroupId, item.ceilingBytes,
        Number(item.sharedWithRam), runtime.epoch, runtime.pid, runtime.session, signature);
    }
  }

  /** Main-only selection grant. A worker may consume but never mint a grant. */
  declareActiveRuntimeDevices(selection: SharedRamSelection, declarations: readonly RuntimeDeviceDeclaration[]): void {
    if (!selection.owner) throw new Error("Runtime device selection requires its exact admitted RAM owner.");
    this.requireSynchronized();
    this.transaction(() => {
      const runtime = this.runtimeRows().find(row => row.owner === selection.owner);
      if (!runtime || runtime.epoch !== selection.epoch || runtime.pid !== process.pid || runtime.session !== this.session) {
        throw new Error("Runtime device selection is stale or belongs to another main session.");
      }
      this.publishDevices(runtime, declarations);
    });
  }

  /** Exact dispatch-only device capacity, never a path to change CPU RAM or
   * actor identity. Existing ordinary epoch writers cannot supersede it. */
  issueMiniMetalChatGrant(selection: SharedRamSelection, declaration: Readonly<RuntimeDeviceDeclaration>,
    regionalScope?: MiniRegionalProjection): MiniMetalChatGrant {
    const group = declaration.sharedWithRam ? "ram:system" : "mps:0";
    const physical = declaration.deviceId === "mps:0" ? declaration.sharedWithRam === true : isNativeIntelMiniMetalId(declaration.deviceId);
    if (!selection.owner || !physical || declaration.executionDevice !== "mps" || declaration.memoryGroupId !== group ||
        !Number.isSafeInteger(declaration.ceilingBytes) || declaration.ceilingBytes < 1) {
      throw new Error("Connected Mini Metal Chat requires its reviewed physical Metal allocation.");
    }
    return this.issueMiniChatDeviceGrant(selection, declaration, "Metal", regionalScope);
  }

  issueMiniCudaChatGrant(selection: SharedRamSelection, declaration: Readonly<RuntimeDeviceDeclaration>,
    regionalScope?: MiniRegionalProjection): MiniCudaChatGrant {
    const shared = declaration.sharedWithRam === true;
    if (!selection.owner || !isMiniCudaPhysicalDevice(declaration.deviceId) || !isMiniCudaExecutionDevice(declaration.executionDevice) ||
        typeof declaration.sharedWithRam !== "boolean" || shared && process.platform !== "linux" &&
          !(process.platform === "win32" && process.arch === "arm64") ||
        declaration.memoryGroupId !== (shared ? "ram:system" : declaration.deviceId) ||
        !Number.isSafeInteger(declaration.ceilingBytes) || declaration.ceilingBytes < 1) {
      throw new Error("Connected Mini CUDA Chat requires its reviewed NVIDIA UUID, execution ordinal and physical memory group.");
    }
    return this.issueMiniChatDeviceGrant(selection, declaration, "CUDA", regionalScope);
  }

  /** Remember a measured candidate, not a standing lease. Publication is
   * deferred until the matching training request owns the exact worker. */
  prepareMiniCudaTraining(selection: SharedRamSelection, device: RuntimeDeviceDeclaration): void {
    if (selection.owner && !device.sharedWithRam && this.issuedRuntimeSelections.get(selection.owner)?.selection === selection)
      this.miniTrainingCandidates.set(selection, Object.freeze({ ...device }));
  }

  issueMiniCudaTrainingGrant(brainId: string): MiniCudaChatGrant | undefined {
    const selection = this.issuedRuntimeSelections.get(brainId)?.selection;
    const device = selection && this.miniTrainingCandidates.get(selection);
    if (!selection || !device) return undefined;
    // Same physical exclusion, current epoch checks, and terminal retirement
    // as Chat. No simultaneous Chat and learner windows for the same owner.
    return this.issueMiniCudaChatGrant(selection, device);
  }

  /** Borrow the original selection object; never turn a budget snapshot into an issued grant. */
  issueMiniOptionalProjectionGrant(selection: SharedRamSelection, declaration: Readonly<RuntimeDeviceDeclaration>,
    regionalScope?: MiniRegionalProjection): MiniChatDeviceGrant {
    if (!selection.owner || !(isMiniOptionalProjectionDeclaration(declaration) || isMiniVulkanProjectionDeclaration(declaration)))
      throw new Error("Mini Chat needs an exact measured accelerator allocation.");
    return this.issueMiniChatDeviceGrant(selection, declaration, "Accelerator", regionalScope);
  }

  currentMiniChatRamSelection(brainId: string, epoch: number): SharedRamSelection | undefined {
    const owner = ownerId(brainId), selection = this.issuedRuntimeSelections.get(owner)?.selection;
    if (!selection || selection.owner !== owner || selection.epoch !== epoch) return undefined;
    const ram = this.runtimeRows().find(row => row.owner === owner);
    if (ram?.pid === process.pid && ram.session === this.session && ram.epoch === epoch && ram.budget === selection.selectedBytes)
      return selection;
    return undefined;
  }

  private issueMiniChatDeviceGrant(selection: SharedRamSelection, declaration: Readonly<RuntimeDeviceDeclaration>,
    domain: "Metal" | "CUDA" | "Accelerator", regionalScope?: MiniRegionalProjection): MiniChatDeviceGrant {
    const scope = regionalScope === undefined ? undefined : decodeMiniRegionalProjection(regionalScope);
    if (scope && (!scope.regionIds.length || !miniRegionalProjectionMatchesDevice(scope, declaration)))
      throw new Error("Connected Mini regional projection grant has another selected device or no routed regions.");
    return this.issueMiniChatDeviceCohort(selection, [{ declaration, scope }], domain);
  }

  /** Separate Main-only path. Existing one-arena workers cannot consume a
   * multi-device pin; callers must have a genuine cohort-capable consumer. */
  issueMiniRegionalCudaChatCohort(selection: SharedRamSelection, values: readonly MiniRegionalCudaGrantChoice[]): MiniChatDeviceGrant {
    if (!Array.isArray(values) || values.length < 1 || values.length > MINI_REGIONAL_PROJECTION_LIMIT)
      throw new Error("Connected Mini CUDA placement needs a bounded dedicated-device cohort.");
    const scopes = decodeActiveMiniRegionalCudaProjectionCohort(Array.from(values, value => value?.scope));
    const ordinals = new Set<string>(), declarations = new Map<string, Readonly<RuntimeDeviceDeclaration>>();
    for (const choice of values) {
      const value = choice?.declaration;
      if (!value) throw new Error("Connected Mini CUDA cohort needs its exact reviewed physical allocation.");
      const declaration = Object.freeze({ ...value });
      if (!isMiniCudaPhysicalDevice(declaration.deviceId) || !isMiniCudaExecutionDevice(declaration.executionDevice) ||
          declaration.sharedWithRam !== false || declaration.memoryGroupId !== declaration.deviceId ||
          !Number.isSafeInteger(declaration.ceilingBytes) || declaration.ceilingBytes <= 0 ||
          choice.scope.deviceId !== declaration.deviceId)
        throw new Error("Connected Mini CUDA cohort needs an exact dedicated physical UUID and its own accelerator allocation.");
      if (declarations.has(declaration.deviceId) || ordinals.has(declaration.executionDevice))
        throw new Error("Connected Mini CUDA cohort needs distinct physical GPUs and execution ordinals.");
      declarations.set(declaration.deviceId, declaration); ordinals.add(declaration.executionDevice);
    }
    const checked = scopes.map(scope => ({ scope, declaration: declarations.get(scope.deviceId)! }));
    return this.issueMiniChatDeviceCohort(selection, checked, "CUDA cohort", true);
  }

  private issueMiniChatDeviceCohort(selection: SharedRamSelection,
    choices: readonly { declaration: Readonly<RuntimeDeviceDeclaration>; scope?: MiniRegionalProjection }[],
    domain: string, regionalCuda = false): MiniChatDeviceGrant {
    const owner = selection.owner;
    if (!owner) throw new Error("Connected Mini projection Chat requires its actual selected CPU owner.");
    this.requireSynchronized();
    const pin = this.transaction(() => {
      const issued = this.issuedRuntimeSelections.get(owner), ram = this.runtimeRows().find(row => row.owner === owner);
      if (!ram || issued?.selection !== selection || ram.pid !== process.pid || ram.session !== this.session || ram.epoch !== selection.epoch ||
          ram.budget !== selection.selectedBytes || choices.some(({ declaration }) => declaration.sharedWithRam && declaration.ceilingBytes > ram.budget) ||
          this.deviceRows(owner).length || this.miniChatDeviceGrants.has(owner)) {
        throw new Error(`Connected Mini ${domain} Chat needs its current registry-issued CPU RAM selection.`);
      }
      const occupied = this.database.prepare(`SELECT 1 FROM active_runtime_devices WHERE lower(memory_group_id)=lower(?) AND ceiling>0 LIMIT 1`);
      const available = choices.filter(({ declaration }) => declaration.sharedWithRam || !occupied.get(declaration.memoryGroupId));
      if (!available.length || !regionalCuda && available.length !== choices.length) {
        throw new Error(`Connected Mini ${domain} Chat cannot borrow a dedicated physical group already selected by another owner.`);
      }
      // The worker compares this exact active subset with the original Load scopes.
      const cohortSha256 = regionalCuda ? createHash("sha256").update(JSON.stringify(available.map(choice => choice.scope))).digest("hex") : undefined;
      this.publishDevices(ram, available.map(({ declaration }) => declaration), true);
      const devices = this.deviceRows(owner);
      if (devices.length !== available.length) throw new Error(`Connected Mini ${domain} Chat did not retain all admitted device records.`);
      for (const { declaration, scope } of available) if (scope) {
        const device = devices.find(row => row.device_id === declaration.deviceId);
        if (!device) throw new Error(`Connected Mini ${domain} Chat lost its exact scoped device record.`);
        const scopeSha256 = createHash("sha256").update(JSON.stringify(scope)).digest("hex");
        if (cohortSha256) this.database.prepare("INSERT INTO mini_regional_cuda_projection_cohorts VALUES(?,?,?,?)")
          .run(owner, device.selection_sha256, cohortSha256, scopeSha256);
        else this.database.prepare("INSERT INTO mini_regional_projection_grants VALUES(?,?,?)").run(owner, device.selection_sha256, scopeSha256);
      }
      return { ram, devices };
    });
    this.miniChatDeviceGrants.set(owner, pin);
    let settled = false;
    return Object.freeze({ settle: (outcome: "not-written" | "terminal" | "worker-closed") => {
      if (settled) return true;
      if (this.miniChatDeviceGrants.get(owner) !== pin || !["not-written", "terminal", "worker-closed"].includes(outcome)) {
        throw new Error(`Connected Mini ${domain} retirement has another original runtime owner.`);
      }
      const retired = this.transaction(() => {
        if (outcome !== "worker-closed" && this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ultra_device_leases'").get()) {
          const findLease = this.database.prepare("SELECT 1 FROM ultra_device_leases WHERE owner=? AND device_id=? AND epoch=? AND selection_sha256=? LIMIT 1");
          if (pin.devices.some(row => findLease.get(owner, row.device_id, row.epoch, row.selection_sha256))) return false;
        }
        for (const { epoch, device_id: device, selection_sha256: sha, pid, session } of pin.devices) {
          this.database.prepare("DELETE FROM active_runtime_devices WHERE owner=? AND device_id=? AND epoch=? AND pid=? AND session=? AND selection_sha256=?")
            .run(owner, device, epoch, pid, session, sha);
          this.database.prepare("DELETE FROM mini_regional_projection_grants WHERE owner=? AND selection_sha256=?").run(owner, sha);
          this.database.prepare("DELETE FROM mini_regional_cuda_projection_cohorts WHERE owner=? AND selection_sha256=?").run(owner, sha);
        }
        return true;
      });
      if (retired) { this.miniChatDeviceGrants.delete(owner); settled = true; }
      return retired;
    } });
  }
  private policyBytes(key: string): number | undefined {
    const row = this.database.prepare("SELECT bytes FROM policy WHERE key=?").get(key);
    return row ? byteCount(Number(row.bytes)) : undefined;
  }
  /** Main-issued live fork custody only; never infer groups from imported IDs. */
  setRuntimeFamilyResolver(resolver: (brainId: string) => RuntimeRamFamily | undefined): void { this.runtimeFamilyResolver = resolver; }

  private nativeRamEscrow(observation?: RuntimeResidencySnapshot): Map<string, number> {
    if (!this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='leases'").get()) return new Map();
    // Credit an allocated lease only with the SAME main-published numeric
    // owner/PID frame, starting after its commit. Pending and newer allocations
    // remain extra debt. No lease is retired or mutated by the desktop.
    const observedPids = new Map<string, Set<number>>();
    if (observation && this.database.prepare("SELECT 1 FROM managed_process_sessions WHERE session=? AND main_pid=? AND sampled_at_ms=?")
        .get(this.session, process.pid, observation.sampledAtMs)) {
      for (const row of this.database.prepare("SELECT owner,pid FROM managed_process_inventory WHERE session=?").all(this.session)) {
        const pids = observedPids.get(String(row.owner)) ?? new Set<number>(); pids.add(Number(row.pid)); observedPids.set(String(row.owner), pids);
      }
    }
    const sampleStartedNs = observation && Number.isSafeInteger(observation.sampledAtMs) ? BigInt(observation.sampledAtMs) * 1_000_000n : undefined;
    const result = new Map<string, number>();
    const query = this.database.prepare("SELECT owner,bytes,state,pid,committed FROM leases WHERE kind='ram'");
    query.setReadBigInts(true);
    for (const row of query.iterate()) {
      const id = String(row.owner), value = byteCount(Number(row.bytes));
      const covered = row.state === "allocated" && sampleStartedNs !== undefined && typeof row.committed === "bigint" &&
        row.committed <= sampleStartedNs && observedPids.get(id)?.has(Number(row.pid));
      if (!covered) result.set(id, byteCount((result.get(id) ?? 0) + value));
    }
    return result;
  }

  private allocate(rows: ActiveRuntimeRamDeclaration[], observation?: RuntimeResidencySnapshot, physical = this.policyBytes("ram-physical-ceiling")) {
    const observed = (id: string) => observation?.ownerResidentBytes[id] ?? 0;
    const owned = rows.reduce((sum, row) => byteCount(sum + observed(row.owner)), 0);
    if (observation && owned > observation.familyResidentBytes) throw new Error("Managed brain RSS exceeds its verified app family sample.");
    const overhead = observation ? observation.familyResidentBytes - owned : this.policyBytes("ram-shared-overhead") ?? 0;
    const escrow = this.nativeRamEscrow(observation), prior = new Map(this.runtimeRows().map(row => [row.owner, row]));
    const refs = new Map<string, RuntimeRamFamily>(), grouped = new Map<string, ActiveRuntimeRamDeclaration[]>();
    for (const row of rows) {
      const ref = this.runtimeFamilyResolver?.(row.owner);
      if (!ref) continue;
      ownerId(ref.rootBrainId); byteCount(ref.maximumBytes);
      if (ref.maximumBytes < 1 || row.session !== this.session || row.pid !== process.pid)
        throw new Error("Agent family allocation requires its exact current main session and root capacity.");
      const rootRef = this.runtimeFamilyResolver?.(ref.rootBrainId);
      if (!rootRef || rootRef.rootBrainId !== ref.rootBrainId || byteCount(rootRef.maximumBytes) !== ref.maximumBytes)
        throw new Error("Agent family allocation is missing its trusted root policy.");
      refs.set(row.owner, ref);
      const members = grouped.get(ref.rootBrainId) ?? []; members.push(row); grouped.set(ref.rootBrainId, members);
    }
    for (const [rootId, members] of grouped) {
      const root = rows.find(row => row.owner === rootId);
      if (root && (!refs.has(rootId) || refs.get(rootId)!.rootBrainId !== rootId)) throw new Error("An agent family cannot omit or replace its active root owner.");
      if (members.some(row => refs.get(row.owner)!.maximumBytes !== refs.get(members[0]!.owner)!.maximumBytes))
        throw new Error("Agent family capacity changed across its allocation review.");
    }
    const floor = (row: ActiveRuntimeRamDeclaration): number => {
      const current = prior.get(row.owner);
      if (refs.has(row.owner) && observation && current && !Object.hasOwn(observation.ownerResidentBytes, row.owner))
        throw new Error("Agent family reallocation is missing a live owner's verified residency.");
      const occupied = byteCount(observed(row.owner) + (escrow.get(row.owner) ?? 0));
      // Without a new OS observation do not lower an extant native grant on
      // release/rollback; another owner may have used it since the last sample.
      const preserveGrant = refs.has(row.owner) && !observation && current?.pid === process.pid && current.session === this.session;
      return Math.max(row.minimum, occupied, preserveGrant ? current.budget : 0);
    };
    interface Unit { rows: ActiveRuntimeRamDeclaration[]; maximum: number; minimum: number; demand: number; mode: "auto" | "manual"; budget: number; family: boolean }
    const units: Unit[] = [];
    for (const row of rows.filter(row => !refs.has(row.owner))) {
      const minimum = floor(row);
      if (minimum > row.maximum) throw new Error("An active owner's native residency or RAM leases exceed its reviewed ceiling.");
      units.push({ rows: [row], maximum: row.maximum, minimum, demand: row.demand, mode: row.mode,
        budget: row.mode === "manual" ? row.maximum : Math.min(row.maximum, minimum), family: false });
    }
    for (const [rootId, members] of grouped) {
      const root = members.find(row => row.owner === rootId);
      const selected = root?.maximum ?? refs.get(members[0]!.owner)!.maximumBytes;
      const maximum = Math.min(byteCount(selected), members.reduce((sum, row) => byteCount(sum + row.maximum), 0));
      const minimum = members.reduce((sum, row) => {
        const required = floor(row);
        if (required > row.maximum) throw new Error("An agent owner's actual residency, leases or native context minimum exceeds its reviewed capacity.");
        row.budget = required; return byteCount(sum + required);
      }, 0);
      if (minimum > maximum) throw new Error("The brain and its agents do not fit their one shared root allocation. Pause/reduce agents or explicitly increase that allocation.");
      const mode = root?.mode ?? (members.some(row => row.mode === "manual") ? "manual" : "auto");
      units.push({ rows: members, maximum, minimum, demand: members.reduce((sum, row) => byteCount(sum + Math.max(1, row.demand)), 0),
        mode, budget: mode === "manual" ? maximum : minimum, family: true });
    }
    const charged = units.reduce((sum, unit) => byteCount(sum + unit.budget), overhead);
    if (physical !== undefined && charged > physical) throw new Error("These brains' current RAM footprints and manual reservations do not fit together. Unload a brain or adjust its RAM allocation; no model was resized.");
    if (physical === undefined) {
      for (const unit of units) unit.budget = unit.maximum;
    } else {
      let remaining = physical - charged;
      while (remaining > 0) {
        const candidates = units.filter(row => row.mode === "auto" && row.budget < row.maximum);
        if (!candidates.length) break;
        const weight = candidates.reduce((sum, row) => sum + Math.max(1, row.demand), 0), capacity = remaining;
        let granted = 0;
        for (const row of candidates) {
          const share = Math.min(remaining - granted, row.maximum - row.budget, Math.max(1, Math.floor(capacity * (Math.max(1, row.demand) / weight))));
          row.budget += share; granted += share;
        }
        if (!granted) break; remaining -= granted;
      }
    }
    for (const unit of units) {
      if (!unit.family) { unit.rows[0]!.budget = unit.budget; continue; }
      let remaining = unit.budget - unit.minimum;
      while (remaining > 0) {
        const candidates = unit.rows.filter(row => row.budget < row.maximum);
        if (!candidates.length) throw new Error("Agent family subdivision lost its bounded owner capacity.");
        const totalWeight = candidates.reduce((sum, row) => sum + Math.max(1, row.demand), 0), capacity = remaining;
        let granted = 0;
        for (const row of candidates) {
          const share = Math.min(remaining - granted, row.maximum - row.budget,
            Math.max(1, Math.floor(capacity * (Math.max(1, row.demand) / totalWeight))));
          row.budget += share; granted += share;
        }
        if (!granted) throw new Error("Agent family subdivision cannot make resource-safe progress.");
        remaining -= granted;
      }
    }
    const ceiling = rows.length ? rows.reduce((sum, row) => byteCount(sum + row.budget), overhead) : null;
    return { rows, overhead: rows.length ? overhead : 0, ceiling, physical };
  }
  private publishRuntime(value: ReturnType<SharedResourceRegistry["allocate"]>): void {
    for (const [owner, { ram }] of this.miniChatDeviceGrants) {
      const current = value.rows.find(row => row.owner === owner);
      if (!current || Object.keys(ram).some(key => current[key as keyof ActiveRuntimeRamDeclaration] !== ram[key as keyof ActiveRuntimeRamDeclaration])) {
        throw new Error("Connected Mini projection Chat retains its original RAM epoch until the actual device retirement.");
      }
    }
    this.database.prepare("DELETE FROM active_runtime_ram").run();
    const insert = this.database.prepare("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)");
    for (const row of value.rows) {
      insert.run(row.owner, row.budget, row.maximum, row.minimum, row.demand, row.mode, row.epoch, row.pid, row.session);
      this.database.prepare("UPDATE owners SET ram=? WHERE owner=?").run(row.budget, row.owner);
    }
    // New/retired owner epochs cannot inherit a prior device permission. Bound
    // Python storage leases remain charged separately until actual release.
    this.database.prepare(`DELETE FROM active_runtime_devices WHERE NOT EXISTS (
      SELECT 1 FROM active_runtime_ram r WHERE r.owner=active_runtime_devices.owner
      AND r.epoch=active_runtime_devices.epoch AND r.pid=active_runtime_devices.pid AND r.session=active_runtime_devices.session
    )`).run();
    if (value.ceiling === null) this.database.prepare("DELETE FROM policy WHERE key='ram'").run();
    else this.database.prepare("INSERT OR REPLACE INTO policy VALUES('ram',?)").run(value.ceiling);
    this.database.prepare("INSERT OR REPLACE INTO policy VALUES('ram-shared-overhead',?)").run(value.overhead);
    if (value.physical !== undefined) this.database.prepare("INSERT OR REPLACE INTO policy VALUES('ram-physical-ceiling',?)").run(value.physical);
  }
  private restoreRam(selection: SharedRamSelection, observation?: RuntimeResidencySnapshot): void {
    if (!selection.owner) return;
    const rows = this.runtimeRows(), current = rows.find(row => row.owner === selection.owner);
    // A sibling rebalance is not a new mutable admission for this owner.
    if (!current || current.epoch !== selection.epoch) return;
    const next = rows.filter(row => row.owner !== selection.owner);
    if (selection.previousOwner) next.push({ ...selection.previousOwner, budget: current.budget, epoch: ++this.selectionEpoch });
    else this.database.prepare("UPDATE owners SET ram=NULL WHERE owner=?").run(selection.owner);
    this.publishRuntime(this.allocate(next, observation));
    const restored = this.runtimeRows().find(row => row.owner === selection.owner);
    if (restored && selection.previousDevices) this.publishDevices(restored, selection.previousDevices.map(row => ({
      deviceId: row.device_id, executionDevice: row.execution_device, memoryGroupId: row.memory_group_id,
      ceilingBytes: row.ceiling, sharedWithRam: row.shared_with_ram === 1
    })));
    if (restored) this.restoredRamSelections.set(selection, { ...restored });
  }

  /** Only this exact retained selection's actual rollback publication, not an
   * unrelated same-owner admission with a numerically later epoch. */
  requireRestoredRuntimeSelection(selection: SharedRamSelection): number {
    this.requireSynchronized();
    const restored = this.restoredRamSelections.get(selection), actual = this.runtimeRows().find(row => row.owner === selection.owner);
    if (!restored || !actual || restored.owner !== selection.owner || actual.pid !== process.pid || actual.session !== this.session ||
        Object.keys(restored).some(key => actual[key as keyof ActiveRuntimeRamDeclaration] !== restored[key as keyof ActiveRuntimeRamDeclaration]))
      throw new Error("Reviewed reply RAM rollback awaits its exact registry-issued restored selection.");
    return actual.epoch;
  }

  private flush(observation?: RuntimeResidencySnapshot): void {
    if (this.pending.size === 0 && !this.pendingRamRestores.size && !this.pendingRuntimeReleases.size) return;
    this.transaction(() => {
      let removedRuntime = false;
      for (const [id, mutation] of this.pending) {
        if (mutation.kind === "removed") {
          this.database.prepare("DELETE FROM owners WHERE owner=?").run(id);
          removedRuntime = Number(this.database.prepare("DELETE FROM active_runtime_ram WHERE owner=?").run(id).changes) > 0 || removedRuntime;
        } else {
          this.upsertOwner(id, mutation.poolBytes!);
        }
      }
      for (const [id, release] of this.pendingRuntimeReleases) {
        const current = this.runtimeRows().find(row => row.owner === id);
        if (!current || release.epoch !== undefined && release.epoch !== current.epoch) continue;
        this.database.prepare("UPDATE owners SET ram=NULL WHERE owner=?").run(id);
        this.database.prepare("DELETE FROM active_runtime_ram WHERE owner=?").run(id); removedRuntime = true;
      }
      if (removedRuntime) this.publishRuntime(this.allocate(this.runtimeRows(), observation));
      for (const selection of this.pendingRamRestores.values()) this.restoreRam(selection, observation);
    });
    this.pending.clear();
    this.pendingRamRestores.clear();
    this.pendingRuntimeReleases.clear();
    this.lastError = undefined;
  }

  /** Called only after the repository has durably committed its document. */
  observeSaved(brainId: string, poolBytes: number): void {
    let id: string;
    let pool: number;
    try {
      id = ownerId(brainId);
      pool = byteCount(poolBytes);
    } catch (error) {
      this.invalidDeclaration = error instanceof Error ? error.message : String(error);
      this.recordError(error);
      return;
    }
    try {
      this.pending.set(id, { kind: "saved", poolBytes: pool });
      this.flush();
    } catch (error) {
      this.recordError(error);
    }
  }

  /** Called only after confirmed app-managed removal, never absence guesses. */
  observeRemoved(brainId: string): void {
    let id: string;
    try {
      id = ownerId(brainId);
    } catch (error) {
      this.invalidDeclaration = error instanceof Error ? error.message : String(error);
      this.recordError(error);
      return;
    }
    try {
      this.pending.set(id, { kind: "removed" });
      this.flush();
    } catch (error) {
      this.recordError(error);
    }
  }

  requireSynchronized(): void {
    try {
      if (this.closed) throw new Error("Shared resource registry is closed.");
      if (this.invalidDeclaration) {
        throw new Error(`invalid committed owner declaration: ${this.invalidDeclaration}`);
      }
      this.flush();
      if (this.lastError) {
        // A previously rejected admission is retryable once SQLite is usable;
        // it must not become a permanent lockout with no pending mutation.
        this.transaction(() => this.ramCeiling());
        this.lastError = undefined;
      }
    } catch (error) {
      this.recordError(error);
      throw new Error(`Worker admission paused until shared resource declarations synchronize: ${this.lastError}`);
    }
  }

  /** Reconcile only app-managed UUID identities after the saved-brain scan.
   * Worker-owned stdio declarations and allocation/file records are untouched.
   * A crash between durable removal and its observer must not leave a stale
   * high pool in MAX(pool) on the next launch.
   */
  reconcileSavedOwners(savedBrainIds: readonly string[]): void {
    const saved = new Set(savedBrainIds.map(ownerId));
    this.requireSynchronized();
    this.transaction(() => {
      const rows = this.database.prepare("SELECT owner FROM owners").all() as Array<{ owner: string }>;
      const appUuid = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/iu;
      for (const { owner } of rows) {
        if (appUuid.test(owner) && !saved.has(owner)) {
          this.database.prepare("DELETE FROM owners WHERE owner=?").run(owner);
        }
      }
    });
  }

  /** Commit the exact already-approved main-process plan; never maximize RAM. */
  selectActiveRuntime(brainId: string, poolBytes: number, systemRamBudgetBytes: number, requireCurrent?: () => void,
    checkpointCarry?: CheckpointAgentRamCarry): SharedRamSelection {
    const id = ownerId(brainId);
    if (this.miniChatDeviceGrants.has(id)) throw new Error("Connected Mini projection Chat retains its original RAM epoch.");
    const pool = byteCount(poolBytes);
    const budget = byteCount(systemRamBudgetBytes);
    this.requireCheckpointSelectionAdmission(id, checkpointCarry);
    this.requireSynchronized();
    try {
      const { selection, row, stage } = this.transaction(() => {
        const previousBytes = this.ramCeiling();
        const rows = this.runtimeRows(), previousOwner = rows.find(row => row.owner === id), previousDevices = this.deviceRows(id);
        this.selectionEpoch = Math.max(this.selectionEpoch, ...rows.map(row => row.epoch));
        if (!checkpointCarry) this.upsertOwner(id, pool, budget);
        const epoch = ++this.selectionEpoch;
        const next = rows.filter(row => row.owner !== id);
        next.push({ owner: id, budget, maximum: budget, minimum: budget, demand: budget, mode: "manual", epoch, pid: process.pid, session: this.session });
        const allocated = this.allocate(next);
        requireCurrent?.(); // Last external boundary before callback-free publication.
        const row = allocated.rows.find(value => value.owner === id)!;
        const stage = this.requireCheckpointSelectionPublication(id, checkpointCarry, pool, previousOwner, row);
        if (stage) this.upsertOwner(id, pool, budget);
        this.publishRuntime(allocated);
        const selection = { epoch, previousBytes, selectedBytes: budget, owner: id, ...(previousOwner ? { previousOwner } : {}),
          ...(previousDevices.length ? { previousDevices } : {}) };
        return { selection: stage ? this.freezeCheckpointRuntimeSelection(selection) : selection, row, stage };
      });
      this.selectionEpoch = selection.epoch;
      this.issuedRuntimeSelections.set(id, { selection, row: { ...row },
        ...(selection.previousOwner ? { previous: { ...selection.previousOwner } } : {}) });
      if (stage) stage.selection = selection;
      return selection;
    } catch (error) {
      this.recordError(error);
      throw error;
    }
  }

  /** Roll back only this selection; a failed restore remains an admission gate. */
  rollbackSelection(selection: SharedRamSelection): void {
    if (!selection.owner) return;
    const checkpoint = this.checkpointAgentRamCarries.get(selection.owner);
    if (checkpoint && checkpoint.selection !== selection)
      throw new Error("Checkpoint RAM rollback requires its exact issued selection.");
    this.pendingRamRestores.set(selection.owner, selection);
    try {
      this.flush();
    } catch (error) {
      this.recordError(error);
    }
  }

  /** One explicit, bounded fresh observation for a pending RAM rollback.
   * A synchronous rollback never guesses that a smaller cap is now free.
   * Normal preflight/monitor callers may await this recovery; no timer, model
   * load, polling loop or native lease retirement is introduced here.
   */
  async refreshPendingRuntimeSelections(): Promise<void> {
    if (!this.pendingRamRestores.size) return;
    if (this.pendingSelectionRefresh) return this.pendingSelectionRefresh;
    const operation = (async () => {
      try {
        if (this.closed || this.invalidDeclaration) throw new Error("Shared runtime declarations are not available for a resource refresh.");
        if (!this.residencyCollector) throw new Error("A pending runtime rollback awaits its verified residency collector.");
        const observation = await this.residencyCollector();
        if (!this.pendingRamRestores.size) return; // A newer release already settled it.
        if (!observation.verified || !Number.isSafeInteger(observation.sampledAtMs) || observation.sampledAtMs < 0 ||
            Math.abs(Date.now() - observation.sampledAtMs) > 5000)
          throw new Error("A pending runtime rollback awaits a current verified process measurement.");
        byteCount(observation.familyResidentBytes);
        for (const [id, value] of Object.entries(observation.ownerResidentBytes)) { ownerId(id); byteCount(value); }
        // restoreRam authenticates the exact admission epoch again INSIDE the
        // write transaction. An older awaited frame cannot replace a new owner.
        this.flush(observation);
      } catch (error) { this.recordError(error); throw error; }
    })();
    this.pendingSelectionRefresh = operation;
    try { await operation; } finally { if (this.pendingSelectionRefresh === operation) this.pendingSelectionRefresh = undefined; }
  }

  status(): SharedResourceRegistryStatus {
    const row = this.database.prepare("SELECT COALESCE(MAX(pool),0) AS bytes FROM owners").get();
    return {
      ledgerPath: this.ledgerPath,
      largestConfiguredPoolBytes: byteCount(Number(row!.bytes)),
      globalRamCeilingBytes: this.ramCeiling(),
      pendingDeclarations: this.pending.size + this.pendingRamRestores.size + this.pendingRuntimeReleases.size,
      activeRuntimeBudgets: this.runtimeRows().map(row => ({ brainId: row.owner, budgetBytes: row.budget, mode: row.mode })),
      sharedHostOverheadBytes: this.policyBytes("ram-shared-overhead") ?? 0,
      ...(this.lastError ? { lastError: this.lastError } : {})
    };
  }

  setRuntimeResidencyCollector(collector: () => Promise<RuntimeResidencySnapshot>): void { this.residencyCollector = collector; }
  /** Trusted bootstrap metadata reading only, never a disk/Source grant. */
  setRepositoryAgentDataMetadataAdmission(admit: (bytes: number, purpose: string) => Promise<void>): void {
    if (typeof admit !== "function" || this.closed) throw new Error("Repository cleanup metadata requires an actual open Main admission callback.");
    this.repositoryAgentMetadataAdmission = admit;
  }

  /** Ownership/observation only. It neither issues RAM nor blesses a returned
   * reading; the original private frame/epoch/quota validators still run. */
  hostReceiveMeasurementActivity(brainId: string): Readonly<{ active: number; queued: number; registryActive: number; registryQueued: number }> {
    const value = this.hostMeasurementCounts.get(ownerId(brainId));
    return Object.freeze({ active: value?.active ?? 0, queued: value?.queued ?? 0,
      registryActive: this.hostMeasurementActive, registryQueued: this.hostMeasurementQueued });
  }
  private requireHostMeasurementQuiescent(brainId: string): void {
    const value = this.hostReceiveMeasurementActivity(brainId);
    // These observations cover Main/global physical memory, not an isolated
    // per-brain counter. A RAM selection cannot race another measurement unit.
    if (value.registryActive || value.registryQueued)
      throw new Error("Reviewed RAM carry awaits quiescent actual host measurement/admission owners.");
  }
  private async withHostMeasurementGate<T>(owners: readonly string[], operation: () => Promise<T>): Promise<T> {
    const inherited = hostMeasurementContext.getStore() ?? [];
    if (inherited.some(ticket => ticket.registry === this && ticket.active))
      throw new Error("Host memory reservation/retirement cannot reenter its actual active measurement callback.");
    if (this.closed) throw new Error("Host memory measurement retains a closed registry.");
    const ids = [...new Set(owners.map(ownerId))];
    const counters = ids.map(id => {
      let value = this.hostMeasurementCounts.get(id);
      if (!value) { value = { active: 0, queued: 0 }; this.hostMeasurementCounts.set(id, value); }
      value.queued++; return { id, value };
    });
    this.hostMeasurementQueued++;
    const prior = this.hostMeasurementTail;
    let release!: () => void;
    this.hostMeasurementTail = new Promise<void>(done => { release = done; });
    let entered = false;
    let ticket: HostMeasurementTicket | undefined;
    try {
      await prior;
      entered = true; this.hostMeasurementQueued--; this.hostMeasurementActive++;
      for (const { value } of counters) { value.queued--; value.active++; }
      ticket = { registry: this, active: true, reads: new Set() }; this.hostMeasurementTicket = ticket;
      return await hostMeasurementContext.run([...inherited.filter(value => value.active), ticket], operation);
    } finally {
      if (ticket) {
        // Settle-based drain, not polling. An unawaited owned collector must
        // finish before this ticket can release into the next reservation.
        while (ticket.reads.size) await Promise.allSettled([...ticket.reads]);
        ticket.active = false;
        if (this.hostMeasurementTicket === ticket) this.hostMeasurementTicket = undefined;
      }
      if (entered) {
        this.hostMeasurementActive--;
        for (const { value } of counters) value.active--;
      } else {
        this.hostMeasurementQueued--;
        for (const { value } of counters) value.queued--;
      }
      for (const { id, value } of counters) if (!value.active && !value.queued) this.hostMeasurementCounts.delete(id);
      release();
    }
  }
  /** Trusted collector execution shares the same short ownership gate. A
   * nested READ under the exact live ticket may run inline; a nested RAM
   * allocation still goes through the rejecting public reserve boundary. */
  withProcessInventoryMeasurement<T>(read: () => Promise<T>, owners?: readonly string[]): Promise<T> {
    const ticket = this.hostMeasurementTicket;
    if (ticket?.active && hostMeasurementContext.getStore()?.includes(ticket)) {
      const pending = Promise.resolve().then(read); ticket.reads.add(pending);
      void pending.then(() => ticket.reads.delete(pending), () => ticket.reads.delete(pending));
      return pending;
    }
    return this.withHostMeasurementGate(owners ?? this.runtimeRows().map(value => value.owner), read);
  }

  /** Reserve Main copies against the actual requesting owner AND global ledger.
   * Main remains shared host RSS; it is never registered as a brain process.
   */
  async reserveHostReceive(brainId: string, workerPid: number, bodyBytes: number, forecastBytes: number,
    measure: () => Promise<HostReceiveMemoryReading>, requireCurrent: () => void,
    agentScope?: AgentParentOutputScope): Promise<HostReceiveRamLease> {
    const id = ownerId(brainId);
    if (this.hostReceiveHandoffPending(id)) throw new Error("Host receive awaits its exact reviewed allocation epoch transition.");
    const synchronousCurrent = (): void => {
      const value = requireCurrent() as unknown;
      if (value && (typeof value === "object" || typeof value === "function") &&
          typeof (value as { then?: unknown }).then === "function") {
        const pending = Promise.resolve(value), ticket = this.hostMeasurementTicket;
        if (ticket?.active && hostMeasurementContext.getStore()?.includes(ticket)) {
          ticket.reads.add(pending); void pending.then(() => ticket.reads.delete(pending), () => ticket.reads.delete(pending));
        } else void pending.catch(() => undefined);
        throw new Error("Host receive current guard must be synchronous; nested awaited reservation is not a validity proof.");
      }
    };
    return this.withHostMeasurementGate([id], () => this.reserveHostReceiveOwned(id, workerPid, bodyBytes, forecastBytes,
      measure, synchronousCurrent, agentScope));
  }
  private async reserveHostReceiveOwned(brainId: string, workerPid: number, bodyBytes: number, forecastBytes: number,
    measure: () => Promise<HostReceiveMemoryReading>, requireCurrent: () => void,
    agentScope?: AgentParentOutputScope): Promise<HostReceiveRamLease> {
    const id = ownerId(brainId), payload = byteCount(bodyBytes), forecast = byteCount(forecastBytes);
    if (this.hostReceiveHandoffPending(id)) throw new Error("Host receive awaits its exact reviewed allocation epoch transition.");
    if (!Number.isSafeInteger(workerPid) || workerPid < 1 || workerPid === process.pid || payload > forecast)
      throw new Error("Host receive requires the actual separate worker and bounded allocation forecast.");
    requireCurrent(); this.requireSynchronized();
    const selected = this.runtimeRows().find(row => row.owner === id);
    if (!selected || selected.pid !== process.pid || selected.session !== this.session)
      throw new Error("Host receive awaits its existing Main-issued owner RAM grant.");
    if (agentScope !== undefined) {
      requireAgentParentOutputScope(agentScope); agentScope.require();
      const environment = agentScope.environment;
      if (environment.registry !== this || agentScope.execution.parentBrainId !== id || environment.workerPid !== workerPid ||
          environment.runtimeEpoch !== selected.epoch || environment.mainSession !== this.session)
        throw new Error("Agent RAM allocation changed its actual private Scope/admission owner.");
    }
    const observation = await measure();
    requireCurrent(); this.requireSynchronized();
    const frame = requireIssuedGlobalResidency(observation.residency);
    const validateFrame = (reading: RuntimeResidencySnapshot, requireWorker: boolean): void => {
      const proof = requireIssuedGlobalResidency(reading);
      if (!reading.verified || !Number.isSafeInteger(reading.sampledAtMs) || Math.abs(Date.now() - reading.sampledAtMs) > 5000 ||
          proof.rootBirthToken !== frame.rootBirthToken || !this.database.prepare(
            "SELECT 1 FROM managed_process_sessions WHERE session=? AND main_pid=? AND main_birth=? AND sampled_at_ms=? AND collection_sequence=?")
            .get(this.session, process.pid, proof.rootBirthToken, reading.sampledAtMs, proof.collectionSequence) ||
          requireWorker && !this.database.prepare("SELECT 1 FROM managed_process_inventory WHERE session=? AND owner=? AND pid=?")
            .get(this.session, id, workerPid))
        throw new Error("Host receive awaits its exact fresh Main-inclusive owner process observation.");
    };
    let grant: HostReceiveGrant | undefined;
    const grantCurrent = (): void => {
      if (this.closed) throw new Error("Host receive registry closed with allocation custody retained.");
      if (this.hostReceiveHandoffPending(id)) throw new Error("Host receive awaits its exact reviewed allocation epoch transition.");
      const actual = this.runtimeRows().find(row => row.owner === id);
      if (!actual || actual.pid !== selected.pid || actual.session !== selected.session || actual.epoch !== (grant?.epoch ?? selected.epoch))
        throw new Error("Host receive lost its actual issued owner RAM epoch.");
    };
    const token = randomUUID(), remainder = randomUUID(), leaseSession = `main-receive:${this.session}`;
    let refusedBeforeInsert: HostMemoryHeadroomRefused | undefined;
    const reserve = (): void => this.transaction(() => {
      requireCurrent(); grantCurrent(); validateFrame(observation.residency, true);
      if (!this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='leases'").get())
        throw new Error("Host receive awaits the existing native allocation ledger.");
      const escrow = this.nativeRamEscrow(observation.residency);
      const globalBytes = [...escrow.values()].reduce((sum, value) => byteCount(sum + value), 0);
      try {
        requireSharedHostMemoryHeadroom(forecast, sharedHostMemoryReading({ brainId: id,
          residency: observation.residency, registry: this.status(), ownerMaximumBytes: observation.ownerMaximumBytes,
          freeBytes: observation.freeBytes, heapAvailableBytes: observation.heapAvailableBytes }),
        { ownerBytes: escrow.get(id) ?? 0, globalBytes }, id);
      } catch (error) {
        if (error instanceof HostMemoryHeadroomRefused) refusedBeforeInsert = error;
        throw error;
      }
      this.database.prepare("INSERT INTO leases(token,owner,kind,bytes,state,pid,session,committed,identity,path) VALUES(?,?,'ram',?,'pending',?,?,NULL,NULL,NULL)")
        .run(token, id, forecast, process.pid, leaseSession);
    });
    let splitAt: bigint | undefined, actualBytes: number | undefined;
    let splitIntent: { at: bigint; bytes: number } | undefined, reservationReturned = false;
    const lease = new HostReceiveRamLease(hostReceiveKey, payload, () => { requireCurrent(); grantCurrent(); }, async actual => {
      this.hostReceiveRetirements.add(lease);
      try { await this.withHostMeasurementGate([id], async () => {
      const backing = byteCount(actual);
      if (backing > payload || actualBytes !== undefined && backing !== actualBytes)
        throw new Error("Host receive retirement changed its actual held backing.");
      if (splitAt === undefined) {
        splitIntent ??= { at: BigInt(Date.now()) * 1_000_000n, bytes: backing };
        if (splitIntent.bytes !== backing) throw new Error("Host receive retained another actual split intent.");
        const intent = splitIntent;
        this.transaction(() => {
          const query = this.database.prepare("SELECT owner,kind,bytes,state,pid,session,committed FROM leases WHERE token=?");
          query.setReadBigInts(true);
          const row = query.get(token), rest = query.get(remainder);
          const owns = (value: typeof row): boolean => !!value && value.owner === id && value.kind === "ram" &&
            Number(value.pid) === process.pid && value.session === leaseSession;
          if (!row && !rest && !reservationReturned && backing === 0) return; // Proved pre-allocation reserve failure.
          if (rest) {
            // A commit ACK can be lost. The exact retained intent/two tokens,
            // not a fresh second allocation, identifies the earlier split.
            if (!owns(rest) || rest.state !== "pending" || Number(rest.bytes) !== forecast - backing ||
                row && (!owns(row) || row.state !== "allocated" || Number(row.bytes) !== backing || row.committed !== intent.at))
              throw new Error("Host receive retains uncertain split-allocation custody.");
            return;
          }
          if (!owns(row) || row!.state !== "pending" || Number(row!.bytes) !== forecast)
            throw new Error("Host receive retains uncertain original forecast custody.");
          this.database.prepare("UPDATE leases SET bytes=?,state='allocated',committed=? WHERE token=?")
            .run(backing, intent.at, token);
          this.database.prepare("INSERT INTO leases(token,owner,kind,bytes,state,pid,session,committed,identity,path) VALUES(?,?,'ram',?,'pending',?,?,NULL,NULL,NULL)")
            .run(remainder, id, forecast - backing, process.pid, leaseSession);
        });
        actualBytes = backing; splitAt = intent.at;
      }
      if (!this.residencyCollector) throw new Error("Host receive retirement awaits its actual global process collector.");
      // A 1ms timer alone can wake within the same wall-clock tick. Let the
      // actual collector start on a newer tick; never synthesize a timestamp.
      // Bound the delay if the clock moves backward; stale readings still fail.
      for (let attempt = 0; attempt < 4 && BigInt(Date.now()) * 1_000_000n <= splitAt; attempt++) {
        await new Promise<void>(resolve => setTimeout(resolve, 1));
      }
      const observed = await this.residencyCollector();
      validateFrame(observed, false);
      if (BigInt(observed.sampledAtMs) * 1_000_000n <= splitAt)
        throw new Error("Host receive allocation needs a newer actual Main-inclusive sample.");
      this.transaction(() => {
        validateFrame(observed, false);
        for (const identity of [token, remainder]) {
          const row = this.database.prepare("SELECT owner,pid,session,kind FROM leases WHERE token=?").get(identity);
          if (row && (row.owner !== id || Number(row.pid) !== process.pid || row.session !== leaseSession || row.kind !== "ram"))
            throw new Error("Host receive refuses retiring a foreign allocation token.");
          // The allocated buffer may already have been observed by Python's
          // verified GLOBAL sample; only this issued token is ever touched.
          this.database.prepare("DELETE FROM leases WHERE token=? AND owner=? AND pid=? AND session=? AND kind='ram'")
            .run(identity, id, process.pid, leaseSession);
        }
      });
      this.hostReceiveRetirements.delete(lease);
      if (grant) {
        if (grant.agentScope) {
          this.retiredAgentReceiveGrants.set(lease, Object.freeze({ owner: grant.owner, workerPid: grant.workerPid,
            mainPid: grant.mainPid, mainSession: grant.mainSession, epoch: grant.epoch,
            allocationReturned: grant.allocationReturned, scope: new WeakRef(grant.agentScope) }));
          grant.agentScope = undefined;
        }
        grant.retired = true; this.hostReceiveGrants.delete(lease);
      }
      }); } catch (error) {
        if (error instanceof Error) Object.assign(error, { retirementOwner: lease, recoverable: true });
        throw error;
      }
    }, () => {
      if (this.hostReceiveHandoffPending(id)) throw new Error("Chat copies await their actual reviewed RAM handoff.");
    }, forecast);
    grant = { owner: id, workerPid, mainPid: selected.pid, mainSession: selected.session, lease,
      ...(agentScope ? { agentScope } : {}), epoch: selected.epoch, retired: false, allocationReturned: false };
    this.hostReceiveGrants.set(lease, grant);
    try { reserve(); }
    catch (error) {
      if (agentScope?.parentCheckpoint && refusedBeforeInsert && error === refusedBeforeInsert) {
        // The original check threw before INSERT and the transaction rolled
        // back. There is no issued RAM token to carry into a checkpoint retry.
        grant.retired = true; grant.agentScope = undefined;
        this.hostReceiveGrants.delete(lease);
        throw error;
      }
      // No payload allocation can have occurred before this method returns.
      // Still retain the exact token on an uncertain SQLite reserve ACK.
      this.hostReceiveRetirements.add(lease);
      if (error instanceof Error) Object.assign(error, { retirementOwner: lease, recoverable: true });
      throw error;
    }
    reservationReturned = true; grant.allocationReturned = true;
    return lease;
  }

  /** Finite explicit cleanup; no response/learning replay and no timer loop. */
  async retryHostReceiveRetirements(): Promise<void> {
    for (const lease of [...this.hostReceiveRetirements]) await lease.endAllocationPhase();
  }

  /** Actual same-Scope cleanup reservation ownership only. Returning this
   * pointer NEVER turns a reserve error into a usable allocation grant. */
  agentParentOutputCleanupLease(scope: AgentParentOutputScope, value: unknown): HostReceiveRamLease | undefined {
    requireAgentParentOutputScope(scope);
    if (!(value instanceof HostReceiveRamLease) || !hostReceiveLeases.has(value)) return undefined;
    const live = this.hostReceiveGrants.get(value), retired = this.retiredAgentReceiveGrants.get(value);
    const proof = live ?? retired;
    // Scope/owner/worker were bound together at issuance, before quota. Cleanup
    // must not consult a changed/retired live tool or admission environment.
    if (!proof || proof.mainPid !== process.pid || proof.mainSession !== this.session ||
        (live ? live.agentScope !== scope : retired!.scope.deref() !== scope)) return undefined;
    if (proof.allocationReturned) {
      // The Scope can receive a real grant then refuse BEFORE returning it to
      // its caller. Only its exact private cleanup set proves that boundary.
      try { scope.requireCleanupOnlyLeaseForRegistry(this, value); }
      catch { return undefined; }
    }
    return value;
  }
  wasAgentParentOutputCleanupLeaseRetired(scope: AgentParentOutputScope, lease: HostReceiveRamLease): boolean {
    if (this.agentParentOutputCleanupLease(scope, lease) !== lease)
      throw new Error("Agent cleanup acknowledgement has another actual reservation owner.");
    return !this.hostReceiveGrants.has(lease) && this.retiredAgentReceiveGrants.has(lease);
  }

  /** Seal the actual Main-owned pre-Core cohort in one synchronous boundary.
   * No output expectation, body, Core or new allocation is needed/issued. */
  prepareCheckpointAgentRamCarry(scopes: readonly AgentParentOutputScope[], requireReview: CheckpointAgentRamReviewGuard): CheckpointAgentRamCarry {
    const cohort = Object.freeze([...scopes]);
    if (!cohort.length || new Set(cohort).size !== cohort.length || typeof requireReview !== "function")
      throw new Error("Checkpoint RAM review requires a nonempty exact scope cohort and its Main review guard.");
    for (const scope of cohort) requireAgentParentOutputScope(scope);
    const first = cohort[0]!, service = first.execution.service, owner = ownerId(first.execution.parentBrainId);
    this.requireCheckpointAgentRamMainGuard(service, requireReview, cohort);
    this.requireSynchronized(); this.requireHostMeasurementQuiescent(owner);
    if (this.hostReceiveHandoffPending(owner)) throw new Error("Another actual receive epoch handoff is still retained.");
    const row = this.runtimeRows().find(value => value.owner === owner);
    if (!row || row.pid !== process.pid || row.session !== this.session)
      throw new Error("Checkpoint RAM carry lost its actual selected parent row.");
    const previous = Object.freeze({ ...row }), inventories = new Map<AgentParentOutputScope, CheckpointAgentOutputReviewInventory>();
    for (const scope of cohort) {
      const inventory = scope.checkpointReviewInventory(this), prior = this.agentScopeAdmissions.get(scope);
      if (scope.execution.service !== service || scope.execution.parentTurnId !== first.execution.parentTurnId ||
          inventory.scope !== scope || inventory.brainId !== owner || inventory.checkpoint !== scope.parentCheckpoint ||
          inventory.workerPid !== first.environment.workerPid || inventory.mainPid !== row.pid || inventory.mainSession !== row.session ||
          inventory.currentEpoch !== row.epoch || inventory.originEpoch !== scope.originEpoch ||
          !Number.isSafeInteger(inventory.originEpoch) || inventory.originEpoch < 0 || inventory.originEpoch > inventory.currentEpoch ||
          prior && (prior.kind !== "checkpoint" || prior.checkpoint.deref() !== inventory.checkpoint || prior.originEpoch !== inventory.originEpoch ||
            prior.workerPid !== inventory.workerPid || prior.selection.epoch !== inventory.currentEpoch))
        throw new Error("Checkpoint RAM carry changed its actual parent/epoch/Scope inventory.");
      inventories.set(scope, inventory);
    }
    const grants = new Set(this.ownerHostReceiveGrants(owner)), storage = new Set(this.agentCarryStorage(owner, inventories));
    for (const grant of grants) {
      if (!grant.agentScope || !inventories.has(grant.agentScope))
        throw new Error("Checkpoint RAM carry includes a foreign actual receive allocation outside its scope cohort.");
      this.requireCarryGrant(grant, previous);
    }
    for (const inventory of inventories.values()) this.validateAgentCarryInventory(inventory, previous, grant => grants.has(grant));
    const carry = new CheckpointAgentRamCarry(checkpointCarryKey, this, owner, previous, cohort);
    const stage: CheckpointAgentRamCarryStage = { carry, service, requireReview, scopes: cohort, inventories, grants, storage, sealed: false };
    this.checkpointAgentRamCarries.set(owner, stage);
    const staged: AgentParentOutputScope[] = [];
    try {
      for (const [scope, inventory] of inventories) { scope.stageCheckpointEpochCarry(carry, inventory); staged.push(scope); }
      stage.sealed = true;
      return carry;
    } catch (error) {
      this.checkpointAgentRamCarryReceipts.set(carry, { disposition: "cancelled" });
      for (const scope of staged) scope.cancelCheckpointEpochCarry(carry);
      this.checkpointAgentRamCarries.delete(owner);
      throw error;
    }
  }
  private requireCheckpointAgentRamMainGuard(service: BrainService, requireReview: CheckpointAgentRamReviewGuard,
    scopes: readonly AgentParentOutputScope[]): void {
    if (!(service instanceof BrainService) || typeof BrainService.prototype.requireCheckpointAgentRamReviewGuard !== "function")
      throw new Error("Checkpoint RAM carry needs the actual Main review guard.");
    BrainService.prototype.requireCheckpointAgentRamReviewGuard.call(service, requireReview, scopes);
    requireReview(scopes);
  }
  private requireCheckpointAgentRamCarryStage(carry: CheckpointAgentRamCarry): CheckpointAgentRamCarryStage {
    const stage = this.checkpointAgentRamCarries.get(carry?.owner);
    if (!stage || stage.carry !== carry || carry.registry !== this) throw new Error("Checkpoint RAM carry has another actual retained transition.");
    return stage;
  }
  requireCheckpointAgentRamCarryInventory(carry: CheckpointAgentRamCarry, scope: AgentParentOutputScope,
    inventory: CheckpointAgentOutputReviewInventory): void {
    const stage = this.requireCheckpointAgentRamCarryStage(carry);
    if (stage.sealed || stage.inventories.get(scope) !== inventory) throw new Error("Checkpoint RAM carry has another exact staged inventory.");
    carry.requireScope(this, scope);
  }
  checkpointAgentRamScopeFenced(scope: AgentParentOutputScope): boolean {
    requireAgentParentOutputScope(scope);
    return this.checkpointAgentRamCarries.get(scope.execution.parentBrainId)?.inventories.has(scope) ?? false;
  }
  private validateCheckpointAgentRamCarry(stage: CheckpointAgentRamCarryStage): void {
    const { carry, scopes, grants, storage, inventories } = stage;
    if (!stage.sealed) throw new Error("Checkpoint RAM review has not sealed its actual Scope cohort.");
    this.requireHostMeasurementQuiescent(carry.owner);
    const live = this.ownerHostReceiveGrants(carry.owner), liveStorage = this.agentCarryStorage(carry.owner, inventories);
    if (live.length !== grants.size || live.some(grant => !grants.has(grant)) ||
        liveStorage.length !== storage.size || liveStorage.some(value => !storage.has(value)))
      throw new Error("Checkpoint RAM carry changed an exact retained allocation or storage owner.");
    for (const grant of live) this.requireCarryGrant(grant, carry.previousSelection);
    for (const scope of scopes) {
      const inventory = inventories.get(scope)!;
      this.validateAgentCarryInventory(inventory, carry.previousSelection, grant => grants.has(grant));
      scope.validateCheckpointEpochCarry(carry, inventory);
    }
  }
  private requireCheckpointSelectionAdmission(owner: string, permit?: CheckpointAgentRamCarry): CheckpointAgentRamCarryStage | undefined {
    const stage = this.checkpointAgentRamCarries.get(owner);
    if (stage ? stage.carry !== permit || stage.selection !== undefined : permit !== undefined)
      throw new Error("A selected checkpoint awaits its exact Main RAM review before runtime selection.");
    return stage;
  }
  private requireCheckpointSelectionPublication(owner: string, permit: CheckpointAgentRamCarry | undefined,
    pool: number, previous: ActiveRuntimeRamDeclaration | undefined, next: ActiveRuntimeRamDeclaration): CheckpointAgentRamCarryStage | undefined {
    const stage = this.requireCheckpointSelectionAdmission(owner, permit);
    if (stage) {
      this.requireCheckpointAgentRamMainGuard(stage.service, stage.requireReview, stage.scopes);
      if (!sameRuntimeRamRow(previous, stage.carry.previousSelection) || next.budget <= stage.carry.previousSelection.budget)
        throw new Error("Checkpoint RAM review requires an actual increase from its exact original owner row.");
      if (this.database.prepare("SELECT pool FROM owners WHERE owner=?").get(owner)?.pool !== pool)
        throw new Error("Checkpoint RAM review cannot change the existing storage pool.");
      this.validateCheckpointAgentRamCarry(stage);
    }
    return stage;
  }
  private freezeCheckpointRuntimeSelection(selection: SharedRamSelection): SharedRamSelection {
    return Object.freeze({ ...selection, previousOwner: Object.freeze({ ...selection.previousOwner! }),
      ...(selection.previousDevices ? { previousDevices: Object.freeze(selection.previousDevices.map(row => Object.freeze({ ...row }))) } : {}) });
  }
  requireCheckpointAgentRamReviewSelection(carry: CheckpointAgentRamCarry, selection: SharedRamSelection,
    oldEpoch: number, oldBudget: number, kind: "increase" | "restoration"): Readonly<ActiveRuntimeRamDeclaration> {
    if (kind !== "increase" && kind !== "restoration") throw new Error("Checkpoint RAM review has an unknown selection disposition.");
    const stage = this.requireCheckpointAgentRamCarryStage(carry), issued = this.issuedRuntimeSelections.get(carry.owner),
      row = this.runtimeRows().find(value => value.owner === carry.owner), previous = carry.previousSelection;
    if (!stage.sealed || stage.selection !== selection || !issued || issued.selection !== selection || selection.owner !== carry.owner ||
        !sameRuntimeRamRow(issued.previous, previous) || oldEpoch !== previous.epoch || oldBudget !== previous.budget ||
        issued.row.budget <= oldBudget)
      throw new Error("Checkpoint RAM review has no exact registry-issued selection of this cohort.");
    this.requireCheckpointAgentRamMainGuard(stage.service, stage.requireReview, stage.scopes);
    const expected = kind === "increase" ? issued.row : this.restoredRamSelections.get(selection);
    if (!row || !expected || !sameRuntimeRamRow(row, expected) || row.pid !== process.pid || row.session !== this.session || row.epoch <= oldEpoch ||
        (kind === "increase" ? row.budget <= oldBudget : !sameRuntimeRamRow({ ...row, epoch: oldEpoch }, previous)))
      throw new Error("Checkpoint RAM review cannot use an unrelated increase or unproved restored selection.");
    return Object.freeze({ ...row });
  }
  private checkpointCarryReceipt(carry: CheckpointAgentRamCarry, scope: AgentParentOutputScope): CheckpointAgentRamCarryReceipt {
    this.requireCheckpointAgentRamCarryStage(carry); carry.requireScope(this, scope);
    const receipt = this.checkpointAgentRamCarryReceipts.get(carry);
    if (!receipt) throw new Error("Checkpoint RAM carry has no actual registry acknowledgement.");
    return receipt;
  }
  requireCheckpointAgentRamCarryAccepted(carry: CheckpointAgentRamCarry, scope: AgentParentOutputScope): Readonly<ActiveRuntimeRamDeclaration> {
    const receipt = this.checkpointCarryReceipt(carry, scope);
    if (receipt.disposition !== "accepted") throw new Error("Checkpoint RAM carry did not accept an actual selected epoch.");
    return receipt.row;
  }
  requireCheckpointAgentRamCarryCancelled(carry: CheckpointAgentRamCarry, scope: AgentParentOutputScope): void {
    if (this.checkpointCarryReceipt(carry, scope).disposition !== "cancelled")
      throw new Error("Checkpoint RAM carry did not cancel an unselected original row.");
  }
  cancelCheckpointAgentRamCarry(carry: CheckpointAgentRamCarry): void {
    const acknowledged = this.checkpointAgentRamCarryReceipts.get(carry);
    const stage = this.checkpointAgentRamCarries.get(carry.owner);
    const row = this.runtimeRows().find(value => value.owner === carry.owner);
    if (carry.registry !== this || stage && stage.carry !== carry || !sameRuntimeRamRow(row, carry.previousSelection))
      throw new Error("Checkpoint RAM cancellation needs its exact original unselected runtime selection.");
    if (acknowledged?.disposition !== "cancelled") {
      if (!stage?.sealed || stage.selection || acknowledged)
        throw new Error("Checkpoint RAM cancellation needs its exact original unselected runtime selection.");
      this.checkpointAgentRamCarryReceipts.set(carry, { disposition: "cancelled" });
    }
    if (stage) {
      for (const scope of stage.scopes) scope.cancelCheckpointEpochCarry(carry);
      this.checkpointAgentRamCarries.delete(carry.owner);
    }
  }
  acceptCheckpointAgentRamCarry(carry: CheckpointAgentRamCarry, selection: SharedRamSelection, newEpoch: number): void {
    const acknowledged = this.checkpointAgentRamCarryReceipts.get(carry);
    if (acknowledged?.disposition === "accepted") {
      const stage = this.checkpointAgentRamCarries.get(carry.owner);
      if (carry.registry !== this || acknowledged.selection !== selection || acknowledged.row.epoch !== newEpoch ||
          stage && stage.carry !== carry || this.issuedRuntimeSelections.get(carry.owner)?.selection !== selection ||
          !sameRuntimeRamRow(this.runtimeRows().find(value => value.owner === carry.owner), acknowledged.row))
        throw new Error("Checkpoint RAM acceptance has another actual registry selection.");
      if (stage) {
        // The registry row may have settled before a same-scope pointer ACK.
        // Finish only that adoption; do not revalidate or issue new grants.
        for (const scope of stage.scopes) scope.acceptCheckpointEpochCarry(carry);
        this.checkpointAgentRamCarries.delete(carry.owner);
      }
      return;
    }
    const stage = this.requireCheckpointAgentRamCarryStage(carry), previous = carry.previousSelection;
    const row = this.requireCheckpointAgentRamReviewSelection(carry, selection, previous.epoch, previous.budget,
      newEpoch === selection.epoch ? "increase" : "restoration");
    if (row.epoch !== newEpoch) throw new Error("Checkpoint RAM acceptance cannot replace its actual exact selected epoch.");
    this.validateCheckpointAgentRamCarry(stage);
    const admissions = stage.scopes.map(scope => {
      const { originEpoch, workerPid, checkpoint } = stage.inventories.get(scope)!;
      const admission: AgentScopeAdmission = { kind: "checkpoint", originEpoch, workerPid, checkpoint: new WeakRef(checkpoint), selection: row };
      return { scope, admission };
    });
    // No new native tokens, bytes, copy/backing or application callbacks.
    for (const grant of stage.grants) grant.epoch = newEpoch;
    for (const backing of stage.storage) backing.selection = row;
    for (const { scope, admission } of admissions) this.agentScopeAdmissions.set(scope, admission);
    this.checkpointAgentRamCarryReceipts.set(carry, { disposition: "accepted", selection, row });
    for (const scope of stage.scopes) scope.acceptCheckpointEpochCarry(carry);
    this.checkpointAgentRamCarries.delete(carry.owner);
  }

  prepareAgentParentOutputEpochCarry(scope: AgentParentOutputScope,
    expectation: ChatOutputReceiveExpectation): AgentParentOutputEpochCarry {
    requireAgentParentOutputScope(scope);
    if (!(expectation instanceof ChatOutputReceiveExpectation)) throw new Error("Agent RAM carry requires its actual parent expectation.");
    const recovery = expectation.requireBudgetRecovery(), hostCarry = this.hostReceiveEpochCarries.get(recovery.brainId);
    this.requireHostMeasurementQuiescent(recovery.brainId);
    if (!hostCarry) throw new Error("Agent RAM carry requires its already-latched actual HostReceive transition.");
    hostCarry.require(this, expectation);
    const existing = this.agentParentOutputEpochCarries.get(hostCarry)?.get(scope);
    if (existing) { existing.requirePrepared(this, scope, expectation); return existing; }
    const inventory = scope.reviewInventory(this, expectation), selected = this.runtimeRows().find(row => row.owner === inventory.brainId);
    if (!Object.isFrozen(inventory) || inventory.scope !== scope || inventory.expectation !== expectation ||
        chatOutputCustodyFor(inventory.parentResult) !== inventory.parentCore || recovery.stage !== "committed-body" ||
        recovery.delivery.brainId !== inventory.brainId || recovery.delivery.turnId !== scope.execution.parentTurnId ||
        inventory.brainId !== scope.execution.parentBrainId || inventory.workerPid !== recovery.workerPid ||
        inventory.mainPid !== process.pid || inventory.mainSession !== this.session || inventory.currentEpoch !== hostCarry.previousEpoch ||
        !Number.isSafeInteger(inventory.originEpoch) || inventory.originEpoch < 0 || inventory.originEpoch > inventory.currentEpoch ||
        !selected || selected.pid !== process.pid || selected.session !== this.session || selected.epoch !== inventory.currentEpoch ||
        inventory.mainSession !== scope.environment.mainSession || inventory.workerPid !== scope.environment.workerPid ||
        scope.environment.registry !== this ||
        ![inventory.leases, inventory.cleanupOnlyLeases, inventory.sources, inventory.operationSources]
          .every(value => Array.isArray(value) && Object.isFrozen(value)))
      throw new Error("Agent RAM carry lost its exact parent/Core/source/epoch inventory.");
    inventory.parentCore.requireMainOnlyBudgetRecovery(expectation);
    expectation.requireRegistryBudgetCarry(this, inventory.brainId, inventory.currentEpoch);
    const prior = this.agentScopeAdmissions.get(scope);
    if (prior && (prior.originEpoch !== inventory.originEpoch || prior.workerPid !== inventory.workerPid ||
        prior.selection.epoch !== inventory.currentEpoch || (prior.kind === "checkpoint"
          ? prior.checkpoint.deref() !== scope.parentCheckpoint
          : prior.parentResult.deref() !== inventory.parentResult || prior.parentCore.deref() !== inventory.parentCore ||
            prior.expectation.deref() !== expectation)))
      throw new Error("Agent RAM carry cannot rebaseline a different original parent/admission.");
    const candidate = new AgentParentOutputEpochCarry(agentCarryKey, this, scope, expectation, hostCarry, inventory, Object.freeze({ ...selected }));
    this.validateAgentParentOutputEpochCarry(candidate, false);
    let batch = this.agentParentOutputEpochCarries.get(hostCarry);
    if (!batch) { batch = new Map(); this.agentParentOutputEpochCarries.set(hostCarry, batch); }
    batch.set(scope, candidate);
    return candidate;
  }

  private validateAgentParentOutputEpochCarry(carry: AgentParentOutputEpochCarry, staged: boolean): void {
    carry.requirePrepared(this, carry.scope, carry.expectation);
    this.validateAgentCarryInventory(carry.inventory, carry.previousSelection, grant => carry.hostCarry.includes(carryKey, grant));
    if (staged) carry.scope.validateEpochCarry(carry);
  }

  private validateAgentCarryInventory(inventory: AgentOutputCarryInventory, previous: Readonly<ActiveRuntimeRamDeclaration>,
    includes: (grant: HostReceiveGrant) => boolean): void {
    const scope = inventory.scope, allowed = new Set<HostReceiveRamLease>();
    for (const lease of inventory.leases) {
      const grant = this.hostReceiveGrants.get(lease);
      if (!grant || grant.agentScope !== scope || !grant.allocationReturned || grant.retired ||
          grant.owner !== inventory.brainId || grant.workerPid !== inventory.workerPid || grant.mainPid !== process.pid ||
          grant.mainSession !== this.session || grant.epoch !== inventory.currentEpoch || allowed.has(lease) || !includes(grant))
        throw new Error("Agent RAM carry includes a foreign or unreturned usable lease.");
      lease.requireHeld(); allowed.add(lease);
    }
    for (const lease of inventory.cleanupOnlyLeases) {
      if (allowed.has(lease) || this.agentParentOutputCleanupLease(scope, lease) !== lease)
        throw new Error("Agent RAM carry has an unauthenticated cleanup-only lease.");
      const grant = this.hostReceiveGrants.get(lease);
      if (grant && (grant.epoch !== inventory.currentEpoch || !includes(grant)))
        throw new Error("Agent cleanup lease left its actual original HostReceive transition.");
      allowed.add(lease);
    }
    const sources = new Set<AgentParentObservationSource | AgentParentOperationSource>();
    for (const source of inventory.sources) {
      requireAgentParentObservationSource(source, this);
      if (sources.has(source) || source.child.scope !== scope) throw new Error("Agent RAM carry duplicated or substituted a child source.");
      sources.add(source);
    }
    for (const source of inventory.operationSources) {
      requireAgentParentOperationSource(source, this);
      if (sources.has(source) || source.scope !== scope) throw new Error("Agent RAM carry duplicated or substituted an operation source.");
      sources.add(source);
    }
    for (const owner of this.agentSpoolStorageRetirements) {
      const state = this.agentSpoolStorageAdmissions.get(owner);
      if (!state) throw new Error("Agent RAM carry found storage with unknown actual admission ownership.");
      if (state.scope !== scope) continue;
      if (!sources.has(state.source) || state.originEpoch !== inventory.originEpoch ||
          !sameRuntimeRamRow(state.selection, previous))
        throw new Error("Agent storage lost its exact original admission/source carry.");
      state.requireQuiescent(); state.requireFiles();
      for (const [lease, cleanupOnly] of [[state.scratchLease, false], [state.cleanupOnlyLease, true]] as const) {
        if (!lease) continue;
        const grant = this.hostReceiveGrants.get(lease);
        if (grant && (grant.agentScope !== scope || grant.owner !== inventory.brainId || grant.workerPid !== inventory.workerPid ||
            grant.allocationReturned === cleanupOnly || grant.epoch !== inventory.currentEpoch || !includes(grant)))
          throw new Error("Agent storage scratch left its actual parent HostReceive carry.");
        if (grant) { lease.requireHeld(); allowed.add(lease); }
        else {
          const retired = this.retiredAgentReceiveGrants.get(lease);
          if (!retired || retired.allocationReturned === cleanupOnly || retired.scope.deref() !== scope || retired.owner !== inventory.brainId ||
              retired.workerPid !== inventory.workerPid || retired.mainPid !== process.pid || retired.mainSession !== this.session)
            throw new Error("Agent storage scratch retirement is unresolved.");
        }
      }
    }
    for (const grant of this.hostReceiveGrants.values()) if (!grant.retired && grant.agentScope === scope && !allowed.has(grant.lease))
      throw new Error("Agent RAM carry omitted an actual held Scope allocation.");
  }
  private hostReceiveHandoffPending(owner: string): boolean {
    return this.hostReceiveEpochCarries.has(owner) || this.checkpointAgentRamCarries.has(owner);
  }
  private ownerHostReceiveGrants(owner: string): HostReceiveGrant[] {
    return [...this.hostReceiveGrants.values()].filter(grant => grant.owner === owner && !grant.retired);
  }
  private requireCarryGrant(grant: HostReceiveGrant, row: Readonly<ActiveRuntimeRamDeclaration>): void {
    grant.lease.requireHeld();
    if (grant.epoch !== row.epoch || grant.mainPid !== row.pid || grant.mainSession !== row.session)
      throw new Error("Receive RAM carry contains a foreign or unsettled existing lease.");
  }
  private agentCarryStorage(owner: string, cohort?: ReadonlyMap<AgentParentOutputScope, unknown>): AgentStorageAdmission[] {
    const storage: AgentStorageAdmission[] = [];
    for (const backing of this.agentSpoolStorageRetirements) {
      const state = this.agentSpoolStorageAdmissions.get(backing);
      if (!state) throw new Error("Reviewed RAM batch found storage with unknown actual admission ownership.");
      if (state.selection.owner !== owner) continue;
      if (!cohort?.has(state.scope)) throw new Error("Reviewed RAM batch omitted an actual registered agent storage owner.");
      storage.push(state);
    }
    return storage;
  }

  prepareHostReceiveEpochCarry(expectation: ChatOutputReceiveExpectation, brainId: string, previousEpoch: number): HostReceiveEpochCarry {
    const id = ownerId(brainId);
    this.requireHostMeasurementQuiescent(id);
    if (!(expectation instanceof ChatOutputReceiveExpectation)) throw new Error("Receive RAM carry has no actual Main source expectation.");
    expectation.requireRegistryBudgetCarry(this, id, previousEpoch);
    if (this.hostReceiveHandoffPending(id)) throw new Error("Another actual receive epoch handoff is still retained.");
    const row = this.runtimeRows().find(value => value.owner === id);
    if (!row || row.epoch !== previousEpoch || row.pid !== process.pid || row.session !== this.session)
      throw new Error("Receive RAM carry changed its original active declaration.");
    const grants = this.ownerHostReceiveGrants(id);
    for (const grant of grants) this.requireCarryGrant(grant, row);
    const carry = new HostReceiveEpochCarry(carryKey, this, expectation, id, previousEpoch, grants, Object.freeze({ ...row }));
    this.hostReceiveEpochCarries.set(id, carry); return carry;
  }
  private requireHostReceiveEpochCarryReceipt(carry: HostReceiveEpochCarry, expectation: ChatOutputReceiveExpectation,
    disposition: "accepted" | "cancelled", epoch?: number): Readonly<ActiveRuntimeRamDeclaration> {
    carry.requireIdentity(this, expectation);
    const receipt = this.hostReceiveEpochCarryReceipts.get(carry), row = this.runtimeRows().find(value => value.owner === carry.owner),
      active = this.hostReceiveEpochCarries.get(carry.owner);
    if (!receipt || receipt.expectation !== expectation || receipt.disposition !== disposition ||
        epoch !== undefined && receipt.selection.epoch !== epoch || active !== undefined && active !== carry ||
        !row || row.pid !== process.pid || row.session !== this.session ||
        Object.keys(receipt.selection).some(key => row[key as keyof ActiveRuntimeRamDeclaration] !== receipt.selection[key as keyof ActiveRuntimeRamDeclaration]) ||
        disposition === "accepted" && this.issuedRuntimeSelections.get(carry.owner)?.selection !== receipt.issuedSelection)
      throw new Error("Receive RAM carry acknowledgement lost its exact private disposition/selection.");
    return receipt.selection;
  }
  requireHostReceiveEpochCarryAccepted(carry: HostReceiveEpochCarry, expectation: ChatOutputReceiveExpectation,
    epoch: number): Readonly<ActiveRuntimeRamDeclaration> {
    return this.requireHostReceiveEpochCarryReceipt(carry, expectation, "accepted", epoch);
  }
  requireHostReceiveEpochCarryCancelled(carry: HostReceiveEpochCarry, expectation: ChatOutputReceiveExpectation): void {
    this.requireHostReceiveEpochCarryReceipt(carry, expectation, "cancelled");
  }
  cancelHostReceiveEpochCarry(carry: HostReceiveEpochCarry, expectation: ChatOutputReceiveExpectation): void {
    if (this.hostReceiveEpochCarryReceipts.has(carry)) {
      this.requireHostReceiveEpochCarryCancelled(carry, expectation);
      this.hostReceiveEpochCarries.delete(carry.owner); carry.close(carryKey); return;
    }
    carry.require(this, expectation);
    if (this.hostReceiveEpochCarries.get(carry.owner) !== carry || this.activeRuntimeEpoch(carry.owner) !== carry.previousEpoch)
      throw new Error("Receive RAM carry cannot cancel a changed native epoch.");
    const row = this.runtimeRows().find(value => value.owner === carry.owner);
    if (!row || Object.keys(carry.previousSelection).some(key => row[key as keyof ActiveRuntimeRamDeclaration] !==
        carry.previousSelection[key as keyof ActiveRuntimeRamDeclaration]))
      throw new Error("Receive RAM cancellation no longer has its exact unselected original row.");
    const agents = [...(this.agentParentOutputEpochCarries.get(carry)?.values() ?? [])];
    for (const candidate of agents) {
      candidate.requirePrepared(this, candidate.scope, expectation);
      if (!row || Object.keys(row).some(key => row[key as keyof ActiveRuntimeRamDeclaration] !==
          candidate.previousSelection[key as keyof ActiveRuntimeRamDeclaration]))
        throw new Error("Agent RAM carry cannot cancel after its actual original selection changed.");
    }
    for (const candidate of agents) candidate.cancel(agentCarryKey);
    this.hostReceiveEpochCarryReceipts.set(carry, Object.freeze({ expectation, disposition: "cancelled", selection: carry.previousSelection }));
    this.agentParentOutputEpochCarries.delete(carry);
    this.hostReceiveEpochCarries.delete(carry.owner); carry.close(carryKey);
  }
  acceptHostReceiveEpochCarry(carry: HostReceiveEpochCarry, expectation: ChatOutputReceiveExpectation, newEpoch: number): void {
    if (this.hostReceiveEpochCarryReceipts.has(carry)) {
      this.requireHostReceiveEpochCarryAccepted(carry, expectation, newEpoch);
      this.hostReceiveEpochCarries.delete(carry.owner); carry.close(carryKey); return;
    }
    carry.require(this, expectation);
    if (this.hostReceiveEpochCarries.get(carry.owner) !== carry) throw new Error("Receive RAM carry lost its retained transition.");
    const issued = this.issuedRuntimeSelections.get(carry.owner), row = this.runtimeRows().find(value => value.owner === carry.owner);
    if (!issued || !row || issued.previous?.epoch !== carry.previousEpoch || row.epoch !== newEpoch ||
        row.pid !== process.pid || row.session !== this.session ||
        !(newEpoch === issued.selection.epoch && issued.selection.selectedBytes > issued.previous.budget &&
          Object.keys(row).every(key => row[key as keyof ActiveRuntimeRamDeclaration] === issued.row[key as keyof ActiveRuntimeRamDeclaration]) ||
          this.restoredRamSelections.get(issued.selection)?.epoch === newEpoch &&
          Object.keys(row).every(key => row[key as keyof ActiveRuntimeRamDeclaration] === this.restoredRamSelections.get(issued.selection)![key as keyof ActiveRuntimeRamDeclaration])))
      throw new Error("Receive RAM carry requires the actual registry-issued increase or exact restored selection.");
    const live = this.ownerHostReceiveGrants(carry.owner);
    if (live.some(grant => !carry.includes(carryKey, grant))) throw new Error("A new receive allocation appeared during its reviewed handoff.");
    for (const grant of live) {
      if (grant.epoch !== carry.previousEpoch || grant.mainSession !== this.session) throw new Error("Receive RAM carry lost an exact prior live allocation.");
      grant.lease.requireHeld();
    }
    const batch = this.agentParentOutputEpochCarries.get(carry), agents = [...(batch?.values() ?? [])];
    const first = agents[0]?.inventory;
    for (const candidate of agents) {
      candidate.requirePrepared(this, candidate.scope, expectation);
      const inventory = candidate.inventory;
      if (candidate.hostCarry !== carry || inventory.brainId !== carry.owner || inventory.currentEpoch !== carry.previousEpoch ||
          inventory.parentResult !== first?.parentResult || inventory.parentCore !== first?.parentCore ||
          Object.keys(candidate.previousSelection).some(key => candidate.previousSelection[key as keyof ActiveRuntimeRamDeclaration] !==
            issued.previous![key as keyof ActiveRuntimeRamDeclaration]))
        throw new Error("Agent RAM batch changed its actual parent/Core/original selection.");
      this.validateAgentParentOutputEpochCarry(candidate, true);
    }
    for (const grant of live) if (grant.agentScope && !batch?.has(grant.agentScope))
      throw new Error("Reviewed RAM batch omitted an actual registered agent Scope allocation.");
    const storage = this.agentCarryStorage(carry.owner, batch);
    const accepted = Object.freeze({ ...row });
    const admissions = agents.map(candidate => {
      const inventory = candidate.inventory;
      const admission: AgentScopeAdmission = { kind: "committed", originEpoch: inventory.originEpoch, workerPid: inventory.workerPid,
        parentResult: new WeakRef(inventory.parentResult), parentCore: new WeakRef(inventory.parentCore),
        expectation: new WeakRef(expectation), selection: accepted };
      return { candidate, admission };
    });
    // Callback-free adoption. All native tokens, bytes/states, actual buffers
    // and selected physical/device/storage declarations remain untouched.
    for (const grant of live) grant.epoch = newEpoch;
    for (const state of storage) state.selection = accepted;
    for (const { candidate, admission } of admissions) {
      this.agentScopeAdmissions.set(candidate.scope, admission); candidate.accept(agentCarryKey, accepted);
    }
    this.hostReceiveEpochCarryReceipts.set(carry, Object.freeze({ expectation, disposition: "accepted",
      selection: accepted, issuedSelection: issued.selection }));
    this.agentParentOutputEpochCarries.delete(carry);
    this.hostReceiveEpochCarries.delete(carry.owner); carry.close(carryKey);
  }
  requireOutputRamReviewSelection(expectation: ChatOutputReceiveExpectation, selection: SharedRamSelection,
    oldEpoch: number, oldBudget: number, kind: "increase" | "restoration"): Readonly<ActiveRuntimeRamDeclaration> {
    const owner = selection.owner, issued = owner ? this.issuedRuntimeSelections.get(owner) : undefined;
    if (!owner || !(expectation instanceof ChatOutputReceiveExpectation) || !issued || issued.selection !== selection ||
        issued.previous?.epoch !== oldEpoch || issued.previous.budget !== oldBudget)
      throw new Error("Reply RAM review has no exact registry-issued original selection.");
    expectation.requireRegistryBudgetCarry(this, owner, oldEpoch);
    const row = this.runtimeRows().find(value => value.owner === owner), expected = kind === "increase" ? issued.row : this.restoredRamSelections.get(selection);
    if (!row || !expected || row.pid !== process.pid || row.session !== this.session || row.epoch <= oldEpoch ||
        Object.keys(row).some(key => row[key as keyof ActiveRuntimeRamDeclaration] !== expected[key as keyof ActiveRuntimeRamDeclaration]) ||
        (kind === "increase" ? row.budget <= oldBudget : row.budget !== oldBudget))
      throw new Error("Reply RAM review cannot sign an unrelated or unproved restored resource declaration.");
    return Object.freeze({ ...row });
  }
  createOutputRamReview(authority: ChatOutputRamAuthority, selection: SharedRamSelection,
    kind: "increase" | "restoration", ramPercent: number): ChatOutputRamReview {
    if (!(authority instanceof ChatOutputRamAuthority)) throw new Error("Reply RAM review has no actual Worker source handshake.");
    const signed = authority.signedReview(this, selection, kind, ramPercent);
    const review = new ChatOutputRamReview(reviewKey, this, authority, selection, Object.freeze(signed.body), signed.bodyJson, signed.mac);
    // Own the exact token/body BEFORE any SQLite publication or lost ACK.
    this.pendingOutputRamReviews.add(review); return review;
  }
  private requireOutputRamReviewRow(review: SignedRamReviewRow): boolean {
    if (!this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chat_output_ram_reviews'").get()) return false;
    const size = this.database.prepare("SELECT LENGTH(CAST(body_json AS BLOB)) AS body,LENGTH(CAST(body_mac AS BLOB)) AS mac,LENGTH(CAST(owner AS BLOB)) AS owner,LENGTH(CAST(kind AS BLOB)) AS kind,LENGTH(CAST(source_sha AS BLOB)) AS source,LENGTH(CAST(policy_sha AS BLOB)) AS policy,LENGTH(CAST(main_session AS BLOB)) AS session FROM chat_output_ram_reviews WHERE token=?").get(review.token);
    if (!size) return false;
    if (!Number.isSafeInteger(size.body) || Number(size.body) < 2 || Number(size.body) > 4096 || size.mac !== 64 ||
        !Number.isSafeInteger(size.owner) || Number(size.owner) < 1 || Number(size.owner) > 128 ||
        !Number.isSafeInteger(size.kind) || Number(size.kind) < 1 || Number(size.kind) > 16 || size.source !== 64 || size.policy !== 64 ||
        !Number.isSafeInteger(size.session) || Number(size.session) < 1 || Number(size.session) > 128)
      throw new Error("Reply RAM review retains a replaced or oversized signed row.");
    const row = this.database.prepare("SELECT * FROM chat_output_ram_reviews WHERE token=?").get(review.token)!, body = review.body;
    const expected = { owner: review.authority.query.brainId, kind: body.kind, source_sha: body.sourceSha256, policy_sha: body.policySha256,
      old_epoch: body.oldEpoch, new_epoch: body.newEpoch, old_budget: body.oldBudget, new_budget: body.newBudget,
      ram_percent: body.ramPercent, main_pid: body.mainPid, main_session: body.mainSession, worker_pid: body.workerPid,
      body_json: review.bodyJson, body_mac: review.mac };
    if (Object.entries(expected).some(([key, value]) => row[key] !== value))
      throw new Error("Reply RAM review retains an uncertain different signed row.");
    return true;
  }
  publishOutputRamReview(review: ChatOutputRamReview): void {
    if (!ramReviews.has(review) || review.registry !== this || !this.pendingOutputRamReviews.has(review))
      throw new Error("Reply RAM review is not retained by its actual registry.");
    review.require(review.authority.expectation);
    const body = review.body;
    this.requireOutputRamReviewSelection(review.authority.expectation, review.selection, body.oldEpoch, body.oldBudget, body.kind);
    this.writeSignedRamReviewRow(review);
  }
  private writeSignedRamReviewRow(review: SignedRamReviewRow): void {
    const body = review.body;
    this.transaction(() => {
      this.database.exec("CREATE TABLE IF NOT EXISTS chat_output_ram_reviews(token TEXT PRIMARY KEY,owner TEXT NOT NULL,kind TEXT NOT NULL,source_sha TEXT NOT NULL,policy_sha TEXT NOT NULL,old_epoch INTEGER NOT NULL,new_epoch INTEGER NOT NULL,old_budget INTEGER NOT NULL,new_budget INTEGER NOT NULL,ram_percent REAL NOT NULL,main_pid INTEGER NOT NULL,main_session TEXT NOT NULL,worker_pid INTEGER NOT NULL,body_json TEXT NOT NULL,body_mac TEXT NOT NULL)");
      if (this.requireOutputRamReviewRow(review)) return;
      this.database.prepare("INSERT INTO chat_output_ram_reviews VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)").run(review.token,
        review.authority.query.brainId, body.kind, body.sourceSha256, body.policySha256, body.oldEpoch, body.newEpoch,
        body.oldBudget, body.newBudget, body.ramPercent, body.mainPid, body.mainSession, body.workerPid, review.bodyJson, review.mac);
    });
  }
  retireOutputRamReview(review: ChatOutputRamReview): void {
    if (!ramReviews.has(review) || review.registry !== this) throw new Error("Reply RAM review retirement has another actual owner.");
    this.transaction(() => {
      if (this.requireOutputRamReviewRow(review)) this.database.prepare("DELETE FROM chat_output_ram_reviews WHERE token=?").run(review.token);
    });
    this.pendingOutputRamReviews.delete(review);
  }
  createCheckpointAgentRamWorkerReview(carry: CheckpointAgentRamCarry, selection: SharedRamSelection, query: BestWorkCheckpointRamQuery,
    authority: BestWorkCheckpointRamAuthority, kind: "increase" | "restoration", ramPercent: number): CheckpointAgentRamWorkerReview {
    const row = this.requireCheckpointAgentRamReviewSelection(carry, selection, authority.epoch, authority.budget, kind);
    if (query.brainId !== carry.owner || authority.brainId !== query.brainId || authority.mainPid !== process.pid ||
        authority.mainSession !== this.session || authority.sourceSha256 !== createHash("sha256").update(chatOutputRamCanonical(query)).digest("hex") ||
        !Number.isFinite(ramPercent) || (!(kind === "restoration" && ramPercent === 0) && (ramPercent < 30 || ramPercent > 100)))
      throw new Error("Best Work RAM review has another checkpoint, Main session, or scalar choice.");
    const body: ChatOutputRamReviewBody = Object.freeze({ kind, sourceSha256: authority.sourceSha256, policySha256: authority.policySha256,
      oldEpoch: authority.epoch, newEpoch: row.epoch, oldBudget: authority.budget, newBudget: row.budget, ramPercent,
      mainPid: authority.mainPid, mainSession: authority.mainSession, workerPid: authority.workerPid });
    const bodyJson = chatOutputRamCanonical(body), mac = createHmac("sha256", Buffer.from(authority.reviewKey, "hex")).update(bodyJson, "utf8").digest("hex");
    const review = Object.freeze({ registry: this, carry, selection, token: randomUUID().replaceAll("-", ""),
      authority: Object.freeze({ query }), body, bodyJson, mac });
    checkpointWorkerRamReviews.add(review);
    return review;
  }
  publishCheckpointAgentRamWorkerReview(review: CheckpointAgentRamWorkerReview): void {
    if (!checkpointWorkerRamReviews.has(review) || review.registry !== this)
      throw new Error("Best Work RAM review has no exact registry-issued token.");
    const body = review.body;
    const row = this.requireCheckpointAgentRamReviewSelection(review.carry, review.selection, body.oldEpoch, body.oldBudget, body.kind);
    if (row.epoch !== body.newEpoch || row.budget !== body.newBudget) throw new Error("Best Work RAM review changed its actual selected row.");
    this.writeSignedRamReviewRow(review);
  }
  retireCheckpointAgentRamWorkerReview(review: CheckpointAgentRamWorkerReview): void {
    if (!checkpointWorkerRamReviews.has(review) || review.registry !== this)
      throw new Error("Best Work RAM review retirement has another exact registry owner.");
    this.transaction(() => {
      if (this.requireOutputRamReviewRow(review)) this.database.prepare("DELETE FROM chat_output_ram_reviews WHERE token=?").run(review.token);
    });
  }

  /** Mandatory immutable result storage on this brain's EXISTING app-data
   * volume. This creates no offload/drive grant and never changes a ceiling. */
  async reserveHostResultStorage(source: ChatOutputReceiveSource): Promise<HostResultStorageLease> {
    if (!(source instanceof ChatOutputReceiveSource)) throw new Error("Host result storage needs its actual admitted receive source.");
    source.require();
    const prior = this.hostResultStorageOwners.get(source);
    if (prior) {
      try { await prior.publish(); return prior; }
      catch (error) { if (error instanceof Error) Object.assign(error, { resultStoragePending: true, storageOwner: prior }); throw error; }
    }
    // Acquire the actual exclusive source borrow BEFORE the first FS/quota
    // callback. Even uncertain failures retain it on this exact disk owner.
    const read: ChatOutputReceiveReadScope = source.openRead();
    const id = ownerId(source.target.brainId);
    let selected: ActiveRuntimeRamDeclaration | undefined;
    try { selected = this.runtimeRows().find(row => row.owner === id); }
    catch (error) { read.close(); throw error; }
    if (!selected || selected.pid !== process.pid || selected.session !== this.session) {
      read.close(); throw new Error("Host result storage awaits its existing Main-issued brain/resource owner.");
    }
    const issuedSelection = selected;
    const enginePath = join(source.brainDirectory, "engine"), directory = join(enginePath, "host-chat-results");
    const finalPath = join(directory, `${source.target.resultSha256}-${source.bodyRawSha256}.json`);
    const targetJson = JSON.stringify(Object.fromEntries(Object.keys(source.target).sort().map(key => [key, source.target[key as keyof ChatOutputDelivery]])));
    const token = randomUUID(), leaseSession = `main-result:${this.session}`, temporaryPath = join(directory, `.pending-${token}.json`);
    type Guard = { handle: FileHandle; path: string; stat?: BigIntStats; closed?: boolean };
    const directories: Guard[] = [];
    let backing: Guard | undefined, committedStat: BigIntStats | undefined, reserved = false, reservationAttempted = false,
      committed = false, closing = false, temporaryRemoved = false, retiringCopy = false;
    let group: string | null = null, promiseBytes = byteCount(source.bodyBytes + 65536), identity: string | undefined;
    let owner!: HostResultStorageLease;
    const identityOf = (stat: BigIntStats) => `${stat.dev}:${stat.ino}`;
    const sameIdentity = (left: BigIntStats, right: BigIntStats) => left.dev === right.dev && left.ino === right.ino && left.birthtimeNs === right.birthtimeNs;
    const requireGrant = (): void => {
      if (this.closed) throw new Error("Host result disk custody retains a closed registry.");
      const actual = this.runtimeRows().find(row => row.owner === id);
      if (!actual || actual.pid !== issuedSelection.pid || actual.session !== issuedSelection.session || actual.epoch !== issuedSelection.epoch)
        throw new Error("Host result disk publication lost its actual selected brain/resource epoch.");
    };
    const requireDirectories = (): void => {
      for (const held of directories) {
        if (held.closed) throw new Error("Host result directory guard already retired.");
        held.stat ??= fstatSync(held.handle.fd, { bigint: true });
        const named = lstatSync(held.path, { bigint: true }), actual = fstatSync(held.handle.fd, { bigint: true });
        if (!named.isDirectory() || named.isSymbolicLink() || !sameIdentity(held.stat, named) || !sameIdentity(held.stat, actual))
          throw new Error("Host result refuses a replaced/symlinked app-data directory.");
      }
    };
    const current = (): void => { source.require(); requireGrant(); requireDirectories(); };
    const holdDirectory = async (path: string): Promise<Guard> => {
      let held = directories.find(value => value.path === path);
      if (!held) {
        const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_DIRECTORY ?? 0));
        held = { handle, path }; directories.push(held); // First-stat failure has real custody.
      }
      requireDirectories(); return held;
    };
    const requireBacking = (): BigIntStats => {
      if (!backing || backing.closed) throw new Error("Host result has no actual open file backing.");
      backing.stat ??= fstatSync(backing.handle.fd, { bigint: true });
      const actual = fstatSync(backing.handle.fd, { bigint: true }), named = lstatSync(backing.path, { bigint: true });
      if (!actual.isFile() || named.isSymbolicLink() || !sameIdentity(backing.stat, actual) || !sameIdentity(backing.stat, named))
        throw new Error("Host result refuses a foreign replaced file backing.");
      return actual;
    };
    const groupUsage = (selectedGroup: string): { ceiling: number; used: number; pending: number; promise: number } => {
      const ceiling = Number(this.database.prepare("SELECT COALESCE(MAX(l.ceiling),0) AS n FROM drive_limits l JOIN drive_pools p USING(pool_id) JOIN owners o ON o.owner=l.owner WHERE p.physical_group=?")
        .get(selectedGroup)!.n);
      const stored = this.database.prepare("SELECT COALESCE(SUM(bytes),0) AS used,COALESCE(SUM(MAX(0,bytes-physical)),0) AS promise FROM files f WHERE pool_group=? OR (pool_group IS NULL AND EXISTS(SELECT 1 FROM spill_volumes v WHERE v.physical_group=? AND v.device=substr(f.identity,1,instr(f.identity,':')-1)))")
        .get(selectedGroup, selectedGroup)!;
      const pending = Number(this.database.prepare("SELECT COALESCE(SUM(bytes),0) AS n FROM leases WHERE (pool_group=? OR pool_group IS NULL) AND kind='spill' AND state='pending'")
        .get(selectedGroup)!.n);
      return { ceiling: byteCount(ceiling), used: byteCount(Number(stored.used)), pending: byteCount(pending), promise: byteCount(Number(stored.promise)) };
    };
    const requireLeaseRow = () => {
      const row = this.database.prepare("SELECT owner,kind,bytes,state,pid,session,identity,path,pool_group FROM leases WHERE token=?").get(token);
      if (!row || row.owner !== id || row.kind !== "spill" || Number(row.pid) !== process.pid || row.session !== leaseSession)
        throw new Error("Host result retains uncertain/foreign native disk-token custody.");
      return row;
    };
    const commit = (): void => this.transaction(() => {
      current(); const stat = requireBacking(), row = requireLeaseRow();
      const named = lstatSync(finalPath, { bigint: true });
      if (named.isSymbolicLink() || !sameIdentity(stat, named) || stat.size !== BigInt(source.bodyBytes))
        throw new Error("Host result has no exact durably named body backing.");
      const fileIdentity = identityOf(stat);
      if (row.state === "allocated") {
        if (row.identity !== fileIdentity || row.path !== finalPath) throw new Error("Host result lost its original committed disk identity.");
        identity = fileIdentity; committed = true; committedStat = stat;
        this.database.prepare("INSERT OR IGNORE INTO host_chat_results(owner,original_request,result_sha,raw_sha,bytes,path,identity,target_json,publication_session) VALUES(?,?,?,?,?,?,?,?,?)")
          .run(id, source.target.originalRequestId, source.target.resultSha256, source.bodyRawSha256, source.bodyBytes, finalPath, fileIdentity, targetJson, leaseSession);
        return;
      }
      if (row.state !== "pending" || Number(row.bytes) !== promiseBytes) throw new Error("Host result changed its original pending disk reservation.");
      const physical = byteCount(Number(stat.blocks * 512n)), previous = this.database.prepare("SELECT bytes,pool_group FROM files WHERE identity=?").get(fileIdentity);
      const old = byteCount(Number(previous?.bytes ?? 0)), charge = Math.max(old, physical, source.bodyBytes);
      if (previous?.pool_group !== undefined && previous.pool_group !== null && group !== null && previous.pool_group !== group)
        throw new Error("Host result backing already belongs to another physical pool.");
      const used = byteCount(Number(this.database.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()?.bytes ?? NaN));
      const pool = byteCount(Number(this.database.prepare("SELECT COALESCE(MAX(pool),0) AS n FROM owners").get()!.n));
      const pending = byteCount(Number(this.database.prepare("SELECT COALESCE(SUM(bytes),0) AS n FROM leases WHERE kind='spill' AND state='pending'").get()!.n));
      if (used + pending - promiseBytes + charge - old > pool) throw new Error("Actual host result allocation exceeds the reviewed shared storage pool.");
      if (group !== null) {
        const drive = groupUsage(group);
        if (drive.used + drive.pending - promiseBytes + charge - old > drive.ceiling)
          throw new Error("Actual host result allocation exceeds its existing physical drive ceiling.");
      }
      this.database.prepare("UPDATE policy SET bytes=bytes+? WHERE key='spill_used'").run(charge - old);
      this.database.prepare("INSERT OR REPLACE INTO files(identity,bytes,path,pool_group,physical) VALUES(?,?,?,?,?)")
        .run(fileIdentity, charge, finalPath, group ?? previous?.pool_group ?? null, physical);
      this.database.prepare("UPDATE leases SET state='allocated',bytes=0,identity=?,path=?,held=1,pool_group=? WHERE token=?")
        .run(fileIdentity, finalPath, group, token);
      // Operational discovery of the exact original body/proposals, NOT an
      // authorization or a claim that an effect executed. Same transaction
      // as native inode accounting; FULL SQLite durability precedes host ACK.
      this.database.prepare("INSERT OR IGNORE INTO host_chat_results(owner,original_request,result_sha,raw_sha,bytes,path,identity,target_json,publication_session) VALUES(?,?,?,?,?,?,?,?,?)")
        .run(id, source.target.originalRequestId, source.target.resultSha256, source.bodyRawSha256, source.bodyBytes, finalPath, fileIdentity, targetJson, leaseSession);
      identity = fileIdentity; committed = true; committedStat = stat;
    });
    const published = (): void => {
      if (!committed || !identity || !committedStat) throw new Error("Host result has no durable native storage commit.");
      requireDirectories(); const stat = requireBacking(), row = requireLeaseRow();
      const named = lstatSync(finalPath, { bigint: true });
      if (!sameIdentity(stat, named) || named.isSymbolicLink() || stat.size !== committedStat.size || stat.mtimeNs !== committedStat.mtimeNs ||
          stat.ctimeNs !== committedStat.ctimeNs || row.state !== "allocated" || row.identity !== identity || row.path !== finalPath)
        throw new Error("Host result durable body or exact storage-token publication changed.");
      const indexed = this.database.prepare("SELECT raw_sha,bytes,path,identity,target_json FROM host_chat_results WHERE owner=? AND original_request=? AND result_sha=?")
        .get(id, source.target.originalRequestId, source.target.resultSha256);
      if (!indexed || indexed.raw_sha !== source.bodyRawSha256 || indexed.bytes !== source.bodyBytes || indexed.path !== finalPath ||
          indexed.identity !== identity || indexed.target_json !== targetJson)
        throw new Error("Host result receipt awaits its exact durable body/pending-proposal index.");
    };
    const write = async (): Promise<void> => {
      current(); this.requireSynchronized();
      if (realpathSync(source.brainDirectory) !== source.brainDirectory || realpathSync(enginePath) !== enginePath)
        throw new Error("Host result storage cannot follow another app-data root.");
      await holdDirectory(source.brainDirectory); await holdDirectory(enginePath); current();
      if (!reserved && !backing && existsSync(finalPath)) {
        await holdDirectory(directory); current();
        const handle = await open(finalPath, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
        backing = { handle, path: finalPath };
        requireBacking(); promiseBytes = 65536; // Existing inode is charged once at commit, never copied again.
      }
      if (!reserved) {
        const filesystem = await statfs(enginePath, { bigint: true }); current();
        const free = byteCount(Number(filesystem.bavail * filesystem.bsize)), total = byteCount(Number(filesystem.blocks * filesystem.bsize));
        const device = String(directories.find(value => value.path === enginePath)!.stat!.dev);
        reservationAttempted = true;
        this.transaction(() => {
          current(); this.requireSynchronized();
          for (const table of ["leases", "files", "spill_volumes", "drive_pools", "drive_limits"])
            if (!this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?").get(table))
              throw new Error("Host result storage awaits its existing native disk-allocation ledger.");
          this.database.exec("CREATE TABLE IF NOT EXISTS host_chat_results(owner TEXT NOT NULL,original_request TEXT NOT NULL,result_sha TEXT NOT NULL,raw_sha TEXT NOT NULL,bytes INTEGER NOT NULL,path TEXT NOT NULL,identity TEXT NOT NULL,target_json TEXT NOT NULL,publication_session TEXT NOT NULL,PRIMARY KEY(owner,original_request,result_sha))");
          const registered = this.database.prepare("SELECT pool FROM owners WHERE owner=?").get(id);
          if (!registered || Number(registered.pool) <= 0) throw new Error("Host result storage needs its existing nonzero reviewed app-data pool.");
          const old = this.database.prepare("SELECT state,bytes FROM leases WHERE token=? AND owner=? AND pid=? AND session=? AND kind='spill'")
            .get(token, id, process.pid, leaseSession);
          if (old) { if (old.state !== "pending" || Number(old.bytes) !== promiseBytes) throw new Error("Host result reserve acknowledgement has uncertain exact custody."); return; }
          group = this.database.prepare("SELECT physical_group FROM spill_volumes WHERE device=?").get(device)?.physical_group as string ?? null;
          const used = byteCount(Number(this.database.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()?.bytes ?? NaN));
          const pool = byteCount(Number(this.database.prepare("SELECT COALESCE(MAX(pool),0) AS n FROM owners").get()!.n));
          const pending = byteCount(Number(this.database.prepare("SELECT COALESCE(SUM(bytes),0) AS n FROM leases WHERE kind='spill' AND state='pending'").get()!.n));
          if (used + pending + promiseBytes > pool) throw new Error("Host result storage is paused at its reviewed shared app-data pool ceiling.");
          const unmaterialized = byteCount(Number(this.database.prepare("SELECT COALESCE(SUM(MAX(0,bytes-physical)),0) AS n FROM files").get()!.n));
          let physicalPending = pending, physicalPromise = unmaterialized;
          if (group !== null) {
            const drive = groupUsage(group); physicalPending = drive.pending; physicalPromise = drive.promise;
            if (drive.used + drive.pending + promiseBytes > drive.ceiling)
              throw new Error("Host result storage is paused at its existing physical drive ceiling.");
          }
          if (free - physicalPending - physicalPromise - promiseBytes < adaptiveDiskReserve({ diskTotalBytes: total, diskFreeBytes: free, operationWriteBytes: promiseBytes }))
            throw new Error("Host result storage is paused before its actual physical free-disk reserve.");
          this.database.prepare("INSERT INTO leases(token,owner,kind,bytes,state,pid,session,path,pool_group) VALUES(?,?,'spill',?,'pending',?,?,?,?)")
            .run(token, id, promiseBytes, process.pid, leaseSession, temporaryPath, group);
        });
        reserved = true;
      }
      current();
      try { await mkdir(directory, { mode: 0o700 }); }
      catch (error) { if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error; }
      await holdDirectory(directory); current();
      if (!backing) {
        const handle = await open(temporaryPath, constants.O_RDWR | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600);
        backing = { handle, path: temporaryPath }; // Exact ownership precedes first stat.
      }
      if (committed) {
        const actual = requireLeaseRow();
        // A commit acknowledgement may have failed after its body callback.
        // Retry the same exact pending token; never mint another reservation.
        if (actual.state === "pending" && Number(actual.bytes) === promiseBytes) committed = false;
        else if (actual.state !== "allocated" || actual.identity !== identity || actual.path !== finalPath)
          throw new Error("Host result retains uncertain exact commit acknowledgement.");
      }
      if (!committed) {
        current(); const before = requireBacking();
        if (before.size > BigInt(source.bodyBytes)) throw new Error("Host result partial file exceeds its original immutable body.");
        const checksum = createHash("sha256");
        if (backing.path === finalPath) {
          if (before.size !== BigInt(source.bodyBytes)) throw new Error("Existing host result has another exact body size.");
          const scratch = Buffer.allocUnsafeSlow(32768);
          for (let offset = 0; offset < source.bodyBytes;) {
            current(); const result = await backing.handle.read(scratch, 0, Math.min(32768, source.bodyBytes - offset), offset);
            current(); requireBacking();
            if (!result.bytesRead) throw new Error("Existing host result ended before its immutable body boundary.");
            checksum.update(scratch.subarray(0, result.bytesRead)); offset += result.bytesRead;
          }
        } else for (let offset = 0; offset < source.bodyBytes;) {
          current(); requireBacking(); const chunk = read.read(offset, Math.min(32768, source.bodyBytes - offset));
          for (let written = 0; written < chunk.length;) {
            const result = await backing.handle.write(chunk, written, chunk.length - written, offset + written);
            current(); requireBacking();
            if (!result.bytesWritten) throw new Error("Host result durable write stopped before its exact body boundary.");
            written += result.bytesWritten;
          }
          checksum.update(chunk); offset += chunk.length;
        }
        if (checksum.digest("hex") !== source.bodyRawSha256) throw new Error("Host result copy changed the exact admitted immutable body.");
        await backing.handle.sync(); current(); requireBacking();
        if (backing.path !== finalPath) {
          try { await link(temporaryPath, finalPath); }
          catch (error) {
            if (!(error instanceof Error) || (error as NodeJS.ErrnoException).code !== "EEXIST" ||
                !sameIdentity(requireBacking(), lstatSync(finalPath, { bigint: true }))) throw error;
          }
        }
        current(); await directories.find(value => value.path === directory)!.handle.sync(); current();
        commit();
      }
      // Both names were our same inode. Remove only that exact private alias;
      // a replacement is retained/reported, never unlinked as cleanup.
      if (backing.path !== finalPath) {
        const actual = requireBacking(), temporary = lstatSync(temporaryPath, { bigint: true });
        if (temporary.isSymbolicLink() || !sameIdentity(actual, temporary)) throw new Error("Host result cleanup refuses a replaced temporary path.");
        unlinkSync(temporaryPath); temporaryRemoved = true; backing.path = finalPath;
      }
      // Removing our link legitimately changes ctime on the same inode.
      committedStat = requireBacking();
      await directories.find(value => value.path === directory)!.handle.sync();
      published(); read.close();
    };
    const closeBacking = async (): Promise<void> => {
      if (!closing) { published(); closing = true; }
      if (backing && !backing.closed) { await backing.handle.close(); backing.closed = true; }
      for (const held of [...directories].reverse()) if (!held.closed) { await held.handle.close(); held.closed = true; }
      this.transaction(() => {
        const row = requireLeaseRow();
        if (row.state !== "allocated" || row.identity !== identity || row.path !== finalPath)
          throw new Error("Host result close retains uncertain exact disk-token custody.");
        this.database.prepare("UPDATE leases SET held=0 WHERE token=? AND owner=? AND pid=? AND session=?")
          .run(token, id, process.pid, leaseSession);
      });
      this.hostResultStorageRetirements.delete(owner);
    };
    const retireCopy = async (): Promise<void> => {
      if (committed) {
        // A durable body is never deleted just because its Main projection
        // failed. Its native file charge/pending proposals remain recoverable.
        read.close(); await closeBacking();
      } else {
        if (this.nativeMediaRetainsToken(token)) throw new Error("Host result cleanup retains original pending native media DATA.");
        if (backing && !backing.closed) {
          const actual = !retiringCopy ? requireBacking() : undefined;
          retiringCopy = true;
          if (backing.path === temporaryPath && !temporaryRemoved) {
            if (existsSync(finalPath)) throw new Error("Host result failed-copy cleanup retains an unresolved final publication.");
            const named = lstatSync(temporaryPath, { bigint: true });
            const held = actual ?? fstatSync(backing.handle.fd, { bigint: true });
            if (named.isSymbolicLink() || !sameIdentity(held, named)) throw new Error("Host result will not delete a foreign temporary replacement.");
            unlinkSync(temporaryPath); temporaryRemoved = true;
          }
          await backing.handle.close(); backing.closed = true;
        }
        for (const held of [...directories].reverse()) if (!held.closed) { await held.handle.close(); held.closed = true; }
        if (reservationAttempted) this.transaction(() => {
          const present = this.database.prepare("SELECT 1 FROM leases WHERE token=?").get(token);
          if (!present) return; // Exact failed reservation created no allocation.
          const row = requireLeaseRow();
          if (row.state !== "pending" || row.identity !== null) throw new Error("Host result failed-copy cleanup cannot retire a committed/foreign backing.");
          if (this.nativeMediaRetainsToken(token)) throw new Error("Host result token still protects original native media DATA.");
          this.database.prepare("DELETE FROM leases WHERE token=? AND owner=? AND pid=? AND session=? AND kind='spill' AND state='pending'")
            .run(token, id, process.pid, leaseSession);
        });
        read.close(); this.hostResultStorageRetirements.delete(owner);
      }
      this.hostResultStorageOwners.delete(source);
    };
    owner = new HostResultStorageLease(hostResultStorageKey, source, finalPath, write, published, closeBacking, retireCopy);
    this.hostResultStorageOwners.set(source, owner); this.hostResultStorageRetirements.add(owner);
    try { await owner.publish(); return owner; }
    catch (error) { if (error instanceof Error) Object.assign(error, { resultStoragePending: true, storageOwner: owner }); throw error; }
  }

  /** Actual failed-copy boundary only, never a Worker receipt or output grant. */
  async retireFailedHostResultStorage(source: ChatOutputReceiveSource): Promise<boolean> {
    if (!(source instanceof ChatOutputReceiveSource)) throw new Error("Failed result-storage cleanup needs its actual receive source.");
    const owner = this.hostResultStorageOwners.get(source);
    if (!owner) return false;
    await owner.retireFailedCopy(); return true;
  }

  /** One actual parent-owned source, never a caller-created result/JSON adapter. */
  async reserveAgentParentObservationStorage(source: AgentParentObservationSource): Promise<AgentParentObservationStorageLease> {
    requireAgentParentObservationSource(source, this);
    return this.reserveAgentSpoolStorage({ kind: "observation", source });
  }

  /** Separate journal source authority, never widened into a child packet. */
  async reserveAgentParentOperationStorage(source: AgentParentOperationSource): Promise<AgentParentOperationStorageLease> {
    requireAgentParentOperationSource(source, this);
    return this.reserveAgentSpoolStorage({ kind: "operation", source });
  }

  private reserveAgentSpoolStorage(selection: { readonly kind: "observation"; readonly source: AgentParentObservationSource }):
    Promise<AgentParentObservationStorageLease>;
  private reserveAgentSpoolStorage(selection: { readonly kind: "operation"; readonly source: AgentParentOperationSource }):
    Promise<AgentParentOperationStorageLease>;
  /** Shared physical writer ONLY. The closed selection is constructed above;
   * both branches independently authenticate the actual private source. */
  private async reserveAgentSpoolStorage(selection: AgentSpoolSourceSelection): Promise<AgentSpoolStorageLease> {
    if (selection.kind === "observation") requireAgentParentObservationSource(selection.source, this);
    else if (selection.kind === "operation") requireAgentParentOperationSource(selection.source, this);
    else throw new Error("Agent spool storage has an unknown source kind.");
    const source = selection.source;
    source.requireAdmissionOwner(this);
    const binding = source.binding(this);
    const operation = selection.kind === "operation" ? selection.source.binding(this) : undefined;
    const scope = selection.kind === "observation" ? selection.source.child.scope : selection.source.scope;
    requireAgentParentOutputScope(scope);
    const scopeAdmission = this.agentScopeAdmissions.get(scope);
    const prior = selection.kind === "observation" ? this.agentObservationStorageOwners.get(selection.source)
      : this.agentOperationStorageOwners.get(selection.source);
    if (prior) { await prior.publish(); return prior; }
    const id = ownerId(binding.parentBrainId), bytes = byteCount(binding.bytes), sha256 = binding.sha256;
    const sourcePromise = byteCount(bytes + 65536);
    const leaf = operation ? operation.kind === "objective" ? `objective-${sha256}.utf8`
      : operation.kind === "request" ? `request-${sha256}.json`
      : `${operation.kind === "dispatch-intent" ? "dispatch" : "packets"}/${operation.ordinal}-${sha256}.json`
      : `${binding.ordinal}-${sha256}.jsonl`;
    const spoolName = operation ? "agent-operations" : "agent-observations";
    const engine = join(binding.parentDirectory, "engine"), spool = join(engine, spoolName), executionDirectory = join(spool, binding.parentExecutionId);
    const finalPath = join(engine, binding.relativePath), bindingJson = JSON.stringify(Object.fromEntries(
      Object.keys(binding).sort().map(name => [name, binding[name as keyof typeof binding]])));
    const directory = dirname(finalPath), ancestors = directory === executionDirectory ? [spool, executionDirectory] : [spool, executionDirectory, directory];
    const indexKeys: Array<string | number> = operation ? [id, binding.parentExecutionId, operation.kind, operation.ordinal ?? -1]
      : [id, binding.parentExecutionId, binding.ordinal!];
    const indexWhere = operation ? "owner=? AND parent_execution=? AND kind=? AND ordinal=?" : "owner=? AND parent_execution=? AND ordinal=?";
    const indexTable = operation ? "host_agent_operations" : "host_agent_observations";
    const read = source.openRead(this); // Before every FS/quota callback, after pure scalar preparation.
    let selected: ActiveRuntimeRamDeclaration | undefined;
    try {
      selected = this.runtimeRows().find(row => row.owner === id);
      if (!Object.isFrozen(binding) || binding.version !== 1 ||
          binding.format !== (operation ? "omni-agent-operation-source" : "omni-agent-parent-observation-source") ||
          bytes < 1 || !/^[a-f0-9]{64}$/.test(sha256) ||
          !/^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.test(binding.parentExecutionId) ||
          (operation ? operation !== binding || operation.operationId !== binding.parentExecutionId ||
            !["objective", "request", "dispatch-intent", "packet-reference"].includes(operation.kind) ||
            (["objective", "request"].includes(operation.kind) ? operation.ordinal !== null :
              !Number.isSafeInteger(operation.ordinal) || operation.ordinal! < 0) :
            !Number.isSafeInteger(binding.ordinal) || binding.ordinal! < 0) || !isAbsolute(binding.parentDirectory) ||
          resolve(binding.parentDirectory) !== binding.parentDirectory ||
          binding.relativePath !== `${spoolName}/${binding.parentExecutionId}/${leaf}` ||
          !selected || selected.pid !== process.pid || selected.session !== this.session ||
          selected.epoch !== (scopeAdmission?.selection.epoch ?? binding.parentRuntimeEpoch) ||
          scopeAdmission && (scopeAdmission.originEpoch !== binding.parentRuntimeEpoch || scopeAdmission.workerPid !== binding.parentWorkerPid) ||
          binding.mainPid !== process.pid || binding.mainSession !== this.session ||
          !Number.isSafeInteger(binding.parentWorkerPid) || binding.parentWorkerPid < 1 || binding.parentWorkerPid === process.pid ||
          read.bytes !== bytes || read.sha256 !== sha256 || read.source !== source)
        throw new Error("Agent spool storage lost its exact parent source/resource selection.");
    } catch (error) { read.close(); throw error; }
    const admission: AgentStorageAdmission = { kind: selection.kind, source, scope, originEpoch: binding.parentRuntimeEpoch,
      selection: Object.freeze({ ...selected }), requireFiles: () => {
        requireDirectories(); if (backing && !backing.closed) requireBacking();
      }, requireQuiescent: () => {
        if (selection.kind === "observation") {
          requireAgentParentObservationStorageLease(owner, selection.source); owner.requireEpochCarryQuiescent(selection.source);
        } else { requireAgentParentOperationStorageLease(owner, selection.source); owner.requireEpochCarryQuiescent(selection.source); }
      } };
    const token = randomUUID(), leaseSession = `main-agent-${selection.kind}:${this.session}`;
    const temporaryPath = join(directory, `.pending-${token}.${operation ? operation.kind === "objective" ? "utf8" : "json" : "jsonl"}`);
    type Held = { handle: FileHandle; path: string; stat?: BigIntStats; closed?: boolean };
    const directories: Held[] = [];
    let backing: Held | undefined, scratch: Buffer | undefined, scratchLease: HostReceiveRamLease | undefined,
      scratchRetirement: HostReceiveRamLease | undefined;
    let promiseBytes = sourcePromise, group: string | null = null, identity: string | undefined,
      committedStat: BigIntStats | undefined, verifiedStat: BigIntStats | undefined;
    let reserved = false, reservationAttempted = false, committed = false, openedExisting = false,
      closing = false, readClosed = false, temporaryRemoved = false, retiringCopy = false;
    let owner!: AgentSpoolStorageLease;
    const same = (a: BigIntStats, b: BigIntStats) => a.dev === b.dev && a.ino === b.ino && a.birthtimeNs === b.birthtimeNs;
    const identityOf = (stat: BigIntStats) => `${stat.dev}:${stat.ino}`;
    const closeRead = (): void => { if (!readClosed) { read.close(); readClosed = true; } };
    const requireGrant = (): void => {
      if (this.closed) throw new Error("Agent spool storage retains a closed registry.");
      const row = this.runtimeRows().find(value => value.owner === id);
      if (!row || row.pid !== admission.selection.pid || row.session !== admission.selection.session || row.epoch !== admission.selection.epoch ||
          !this.database.prepare("SELECT 1 FROM managed_process_inventory WHERE session=? AND owner=? AND pid=?")
            .get(this.session, id, binding.parentWorkerPid))
        throw new Error("Agent spool publication lost its actual selected parent epoch/process.");
    };
    const requireDirectories = (): void => {
      for (const held of directories) {
        if (held.closed) throw new Error("Agent spool directory guard already retired.");
        held.stat ??= fstatSync(held.handle.fd, { bigint: true });
        const named = lstatSync(held.path, { bigint: true }), actual = fstatSync(held.handle.fd, { bigint: true });
        if (!actual.isDirectory() || !named.isDirectory() || named.isSymbolicLink() || !same(held.stat, actual) || !same(held.stat, named))
          throw new Error("Agent spool refuses a replaced/symlinked parent directory.");
      }
    };
    const current = (): void => {
      read.require();
      source.requireAdmissionOwner(this);
      if (readClosed || source.binding(this) !== binding) throw new Error("Agent spool changed its original parent/source binding.");
      requireGrant(); requireDirectories();
    };
    const holdDirectory = async (path: string): Promise<void> => {
      if (!directories.some(value => value.path === path)) {
        const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_DIRECTORY ?? 0));
        directories.push({ handle, path }); // Own the late FD before fallible checks.
      }
      current();
    };
    const requireBacking = (): BigIntStats => {
      if (!backing || backing.closed) throw new Error("Agent spool has no actual open backing.");
      backing.stat ??= fstatSync(backing.handle.fd, { bigint: true });
      const actual = fstatSync(backing.handle.fd, { bigint: true }), named = lstatSync(backing.path, { bigint: true });
      if (!actual.isFile() || !named.isFile() || named.isSymbolicLink() || !same(backing.stat, actual) || !same(backing.stat, named) ||
          actual.nlink < 1n || actual.nlink > (backing.path === temporaryPath ? 2n : 1n))
        throw new Error("Agent spool refuses a foreign/replaced/aliased backing.");
      if (backing.path === temporaryPath && actual.nlink === 2n) {
        const final = lstatSync(finalPath, { bigint: true });
        if (!final.isFile() || final.isSymbolicLink() || !same(actual, final))
          throw new Error("Agent spool temporary inode acquired a foreign alias.");
      }
      return actual;
    };
    const row = () => {
      const value = this.database.prepare("SELECT owner,kind,bytes,state,pid,session,identity,path,pool_group,held FROM leases WHERE token=?").get(token);
      if (!value || value.owner !== id || value.kind !== "spill" || Number(value.pid) !== process.pid || value.session !== leaseSession)
        throw new Error("Agent spool retains uncertain/foreign disk-token custody.");
      return value;
    };
    const driveUsage = (selectedGroup: string) => {
      const ceiling = byteCount(Number(this.database.prepare("SELECT COALESCE(MAX(l.ceiling),0) AS n FROM drive_limits l JOIN drive_pools p USING(pool_id) JOIN owners o ON o.owner=l.owner WHERE p.physical_group=?").get(selectedGroup)!.n));
      const files = this.database.prepare("SELECT COALESCE(SUM(bytes),0) AS used,COALESCE(SUM(MAX(0,bytes-physical)),0) AS promise FROM files f WHERE pool_group=? OR (pool_group IS NULL AND EXISTS(SELECT 1 FROM spill_volumes v WHERE v.physical_group=? AND v.device=substr(f.identity,1,instr(f.identity,':')-1)))").get(selectedGroup, selectedGroup)!;
      return { ceiling, used: byteCount(Number(files.used)), promise: byteCount(Number(files.promise)),
        pending: byteCount(Number(this.database.prepare("SELECT COALESCE(SUM(bytes),0) AS n FROM leases WHERE (pool_group=? OR pool_group IS NULL) AND kind='spill' AND state='pending'").get(selectedGroup)!.n)) };
    };
    const requireIndex = (): void => {
      const indexed = this.database.prepare(`SELECT source_sha,bytes,path,identity,binding_json,publication_session FROM ${indexTable} WHERE ${indexWhere}`)
        .get(...indexKeys);
      if (!indexed || indexed.source_sha !== sha256 || Number(indexed.bytes) !== bytes || indexed.path !== finalPath ||
          indexed.identity !== identity || indexed.binding_json !== bindingJson || indexed.publication_session !== leaseSession)
        throw new Error("Agent spool receipt differs from its exact durable parent/source index.");
    };
    const published = (): void => {
      if (!committed || !identity || !committedStat) throw new Error("Agent spool has no durable storage commit.");
      requireDirectories(); const stat = requireBacking(), lease = row();
      if (!same(stat, committedStat) || stat.size !== committedStat.size || stat.mtimeNs !== committedStat.mtimeNs ||
          stat.ctimeNs !== committedStat.ctimeNs || stat.mode !== committedStat.mode || stat.nlink !== 1n ||
          lease.state !== "allocated" || Number(lease.held) !== 1 || lease.identity !== identity || lease.path !== finalPath || lease.pool_group !== group)
        throw new Error("Agent spool immutable body/native publication changed.");
      requireIndex();
    };
    const commit = (): void => this.transaction(() => {
      current(); const stat = requireBacking(), lease = row();
      if (!verifiedStat || stat.size !== BigInt(bytes) || stat.nlink !== 1n || !same(stat, verifiedStat) ||
          stat.mtimeNs !== verifiedStat.mtimeNs || stat.ctimeNs !== verifiedStat.ctimeNs)
        throw new Error("Agent spool has no exact hashed final backing.");
      const fileIdentity = identityOf(stat);
      if (lease.state === "allocated") {
        if (lease.identity !== fileIdentity || lease.path !== finalPath) throw new Error("Agent spool changed its committed native file identity.");
        identity = fileIdentity; committed = true; committedStat = stat; requireIndex(); return;
      }
      if (lease.state !== "pending" || Number(lease.bytes) !== promiseBytes || lease.path !== temporaryPath || lease.pool_group !== group)
        throw new Error("Agent spool changed its original pending promise.");
      const indexed = this.database.prepare(`SELECT source_sha,binding_json FROM ${indexTable} WHERE ${indexWhere}`)
        .get(...indexKeys);
      if (indexed && (indexed.source_sha !== sha256 || indexed.binding_json !== bindingJson))
        throw new Error("Agent spool record key already belongs to another original source.");
      const physical = byteCount(Number(stat.blocks * 512n)), previous = this.database.prepare("SELECT bytes,pool_group FROM files WHERE identity=?").get(fileIdentity);
      const old = byteCount(Number(previous?.bytes ?? 0)), charge = Math.max(old, physical, bytes);
      if (previous?.pool_group !== undefined && previous.pool_group !== null && group !== null && previous.pool_group !== group)
        throw new Error("Agent spool inode already belongs to another physical drive pool.");
      const used = byteCount(Number(this.database.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()?.bytes ?? NaN));
      const pool = byteCount(Number(this.database.prepare("SELECT COALESCE(MAX(pool),0) AS n FROM owners").get()!.n));
      const pending = byteCount(Number(this.database.prepare("SELECT COALESCE(SUM(bytes),0) AS n FROM leases WHERE kind='spill' AND state='pending'").get()!.n));
      if (used + pending - promiseBytes + charge - old > pool) throw new Error("Agent spool exceeds its reviewed app-data pool.");
      if (group !== null) { const drive = driveUsage(group); if (drive.used + drive.pending - promiseBytes + charge - old > drive.ceiling)
        throw new Error("Agent spool exceeds its selected physical drive ceiling."); }
      this.database.prepare("UPDATE policy SET bytes=bytes+? WHERE key='spill_used'").run(charge - old);
      this.database.prepare("INSERT OR REPLACE INTO files(identity,bytes,path,pool_group,physical) VALUES(?,?,?,?,?)")
        .run(fileIdentity, charge, finalPath, group ?? previous?.pool_group ?? null, physical);
      this.database.prepare("UPDATE leases SET state='allocated',bytes=0,identity=?,path=?,held=1,pool_group=? WHERE token=?")
        .run(fileIdentity, finalPath, group, token);
      this.database.prepare(operation
        ? "INSERT OR IGNORE INTO host_agent_operations(owner,parent_execution,kind,ordinal,source_sha,bytes,path,identity,binding_json,publication_session) VALUES(?,?,?,?,?,?,?,?,?,?)"
        : "INSERT OR IGNORE INTO host_agent_observations(owner,parent_execution,ordinal,source_sha,bytes,path,identity,binding_json,publication_session) VALUES(?,?,?,?,?,?,?,?,?)")
        .run(...indexKeys, sha256, bytes, finalPath, fileIdentity, bindingJson, leaseSession);
      identity = fileIdentity; committed = true; committedStat = stat; requireIndex();
    });
    const acquireScratch = async (): Promise<void> => {
      // An error's exact retained lease is CLEANUP authority, never a returned
      // allocation grant. Settle it before any genuinely new RAM admission.
      if (scratchRetirement) {
        await scratchRetirement.endAllocationPhase(); scratchRetirement = undefined; admission.cleanupOnlyLease = undefined; current();
      }
      if (!scratchLease) {
        try {
          scratchLease = await this.reserveHostReceive(id, binding.parentWorkerPid, 65536, 196608, async () => {
            if (!this.residencyCollector) throw new Error("Agent spool awaits its actual parent/Main collector.");
            const residency = await this.residencyCollector(), heap = getHeapStatistics();
            return { residency, ownerMaximumBytes: admission.selection.maximum, freeBytes: freemem(),
              heapAvailableBytes: heap.heap_size_limit - heap.used_heap_size };
          }, current, scope);
          admission.scratchLease = scratchLease;
        } catch (error) {
          const retained = error instanceof Error ? (error as Error & { retirementOwner?: unknown }).retirementOwner : undefined;
          const cleanup = this.agentParentOutputCleanupLease(scope, retained);
          if (cleanup) { scratchRetirement = cleanup; admission.cleanupOnlyLease = cleanup; }
          throw error;
        }
      }
      current(); scratchLease.requireHeld();
      if (!scratch) { scratch = Buffer.allocUnsafeSlow(65536); scratchLease.bindBacking(scratch); }
    };
    const write = async (): Promise<void> => {
      current(); this.requireSynchronized();
      await acquireScratch(); current();
      if (realpathSync(binding.parentDirectory) !== binding.parentDirectory || realpathSync(engine) !== engine)
        throw new Error("Agent spool cannot traverse another parent app-data root.");
      await holdDirectory(binding.parentDirectory); await holdDirectory(engine);
      if (!reserved && !backing && existsSync(finalPath)) {
        for (const path of ancestors) await holdDirectory(path);
        const handle = await open(finalPath, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
        backing = { handle, path: finalPath }; openedExisting = true; requireBacking(); promiseBytes = 65536;
      }
      if (!reserved) {
        const filesystem = await statfs(engine, { bigint: true }); current();
        const free = byteCount(Number(filesystem.bavail * filesystem.bsize)), total = byteCount(Number(filesystem.blocks * filesystem.bsize));
        const device = String(directories.find(value => value.path === engine)!.stat!.dev);
        reservationAttempted = true;
        this.transaction(() => {
          current(); this.requireSynchronized();
          for (const table of ["leases", "files", "spill_volumes", "drive_pools", "drive_limits"])
            if (!this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?").get(table))
              throw new Error("Agent spool awaits the existing native storage ledger.");
          this.database.exec(operation
            ? "CREATE TABLE IF NOT EXISTS host_agent_operations(owner TEXT NOT NULL,parent_execution TEXT NOT NULL,kind TEXT NOT NULL,ordinal INTEGER NOT NULL,source_sha TEXT NOT NULL,bytes INTEGER NOT NULL,path TEXT NOT NULL,identity TEXT NOT NULL,binding_json TEXT NOT NULL,publication_session TEXT NOT NULL,PRIMARY KEY(owner,parent_execution,kind,ordinal))"
            : "CREATE TABLE IF NOT EXISTS host_agent_observations(owner TEXT NOT NULL,parent_execution TEXT NOT NULL,ordinal INTEGER NOT NULL,source_sha TEXT NOT NULL,bytes INTEGER NOT NULL,path TEXT NOT NULL,identity TEXT NOT NULL,binding_json TEXT NOT NULL,publication_session TEXT NOT NULL,PRIMARY KEY(owner,parent_execution,ordinal))");
          const ownPool = this.database.prepare("SELECT pool FROM owners WHERE owner=?").get(id);
          if (!ownPool || Number(ownPool.pool) <= 0) throw new Error("Agent spool needs the parent's existing reviewed app-data pool.");
          const previous = this.database.prepare("SELECT state,bytes FROM leases WHERE token=? AND owner=? AND pid=? AND session=? AND kind='spill'").get(token, id, process.pid, leaseSession);
          if (previous) { if (previous.state !== "pending" || Number(previous.bytes) !== promiseBytes)
            throw new Error("Agent spool retains an uncertain original reserve acknowledgement."); return; }
          group = this.database.prepare("SELECT physical_group FROM spill_volumes WHERE device=?").get(device)?.physical_group as string ?? null;
          const used = byteCount(Number(this.database.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()?.bytes ?? NaN));
          const pool = byteCount(Number(this.database.prepare("SELECT COALESCE(MAX(pool),0) AS n FROM owners").get()!.n));
          const pending = byteCount(Number(this.database.prepare("SELECT COALESCE(SUM(bytes),0) AS n FROM leases WHERE kind='spill' AND state='pending'").get()!.n));
          const unmaterialized = byteCount(Number(this.database.prepare("SELECT COALESCE(SUM(MAX(0,bytes-physical)),0) AS n FROM files").get()!.n));
          if (used + pending + promiseBytes > pool) throw new Error("Agent spool is paused at its reviewed app-data pool ceiling.");
          let physicalPending = pending, physicalPromise = unmaterialized;
          if (group !== null) {
            const drive = driveUsage(group); physicalPending = drive.pending; physicalPromise = drive.promise;
            if (drive.used + drive.pending + promiseBytes > drive.ceiling) throw new Error("Agent spool is paused at its selected physical drive ceiling.");
          }
          if (free - physicalPending - physicalPromise - promiseBytes < adaptiveDiskReserve({ diskTotalBytes: total, diskFreeBytes: free, operationWriteBytes: promiseBytes }))
            throw new Error("Agent spool is paused before its actual physical free-disk reserve.");
          this.database.prepare("INSERT INTO leases(token,owner,kind,bytes,state,pid,session,path,pool_group) VALUES(?,?,'spill',?,'pending',?,?,?,?)")
            .run(token, id, promiseBytes, process.pid, leaseSession, temporaryPath, group);
        });
        reserved = true;
      }
      for (const path of ancestors) {
        current(); try { await mkdir(path, { mode: 0o700 }); }
        catch (error) { if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error; }
        await holdDirectory(path);
      }
      if (!backing) {
        const handle = await open(temporaryPath, constants.O_RDWR | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600);
        backing = { handle, path: temporaryPath }; requireBacking();
      }
      if (committed && row().state === "pending") committed = false; // Same failed commit acknowledgement only.
      if (!committed) {
        if (backing.path === temporaryPath) {
          const checksum = createHash("sha256"); let offset = 0;
          if (requireBacking().size > BigInt(bytes)) throw new Error("Agent spool partial body exceeds its original source.");
          for await (const chunk of read.chunks()) {
            current(); requireBacking();
            if (!(chunk instanceof Uint8Array) || !chunk.byteLength || chunk.byteLength > 65536 || offset + chunk.byteLength > bytes)
              throw new Error("Agent spool yielded an unbounded or foreign encoded chunk.");
            for (let written = 0; written < chunk.byteLength;) {
              const value = await backing.handle.write(chunk, written, chunk.byteLength - written, offset + written);
              current(); requireBacking(); if (!value.bytesWritten) throw new Error("Agent spool write ended before its exact byte frontier.");
              written += value.bytesWritten;
            }
            checksum.update(chunk); offset += chunk.byteLength; // Consume BEFORE the next shared encoder chunk.
          }
          if (offset !== bytes || checksum.digest("hex") !== sha256) throw new Error("Agent spool encoded stream differs from its original bounded source.");
          await backing.handle.sync(); current(); requireBacking();
          try { await link(temporaryPath, finalPath); }
          catch (error) { if ((error as NodeJS.ErrnoException).code !== "EEXIST" ||
              !same(requireBacking(), lstatSync(finalPath, { bigint: true }))) throw error; }
          current();
          const temporary = lstatSync(temporaryPath, { bigint: true });
          if (temporary.isSymbolicLink() || !same(requireBacking(), temporary)) throw new Error("Agent spool refuses a foreign temporary alias.");
          unlinkSync(temporaryPath); temporaryRemoved = true; backing.path = finalPath;
          await directories.find(value => value.path === directory)!.handle.sync(); current();
        }
        const before = requireBacking();
        if (before.size !== BigInt(bytes) || before.nlink !== 1n) throw new Error("Agent spool final body has another exact size or link owner.");
        const checksum = createHash("sha256");
        for (let offset = 0; offset < bytes;) {
          current(); scratchLease!.requireHeld();
          const value = await backing.handle.read(scratch!, 0, Math.min(65536, bytes - offset), offset);
          if (!value.bytesRead) throw new Error("Agent spool disk verification ended before its exact body.");
          checksum.update(scratch!.subarray(0, value.bytesRead)); offset += value.bytesRead;
          current(); requireBacking();
        }
        const after = requireBacking();
        if (checksum.digest("hex") !== sha256 || !same(before, after) || before.size !== after.size ||
            before.mtimeNs !== after.mtimeNs || before.ctimeNs !== after.ctimeNs)
          throw new Error("Agent spool actual file bytes differ from its original immutable source.");
        verifiedStat = after; commit();
      }
      published(); closeRead();
    };
    const closeScratch = async (): Promise<void> => {
      if (scratchRetirement) {
        await scratchRetirement.endAllocationPhase(); scratchRetirement = undefined; admission.cleanupOnlyLease = undefined;
      }
      if (scratchLease) await scratchLease.endAllocationPhase(); scratch = undefined;
    };
    const closeBacking = async (): Promise<void> => {
      if (!closing) { published(); closing = true; }
      if (backing && !backing.closed) { await backing.handle.close(); backing.closed = true; }
      for (const held of [...directories].reverse()) if (!held.closed) { await held.handle.close(); held.closed = true; }
      await closeScratch();
      this.transaction(() => {
        const value = row();
        if (value.state !== "allocated" || value.identity !== identity || value.path !== finalPath)
          throw new Error("Agent spool close retains uncertain exact disk-token custody.");
        this.database.prepare("UPDATE leases SET held=0 WHERE token=? AND owner=? AND pid=? AND session=?")
          .run(token, id, process.pid, leaseSession);
      });
      this.agentSpoolStorageRetirements.delete(owner);
    };
    const retireCopy = async (): Promise<void> => {
      if (committed) { closeRead(); await closeBacking(); }
      else {
        if (this.nativeMediaRetainsToken(token)) throw new Error("Agent spool cleanup retains original pending native media DATA.");
        if (backing && !backing.closed) {
          const actual = retiringCopy ? fstatSync(backing.handle.fd, { bigint: true }) : requireBacking(); retiringCopy = true;
          if (!openedExisting && existsSync(finalPath)) throw new Error("Agent spool retains an uncertain final publication; no backing is erased.");
          if (backing.path === temporaryPath && !temporaryRemoved) {
            const named = lstatSync(temporaryPath, { bigint: true });
            if (named.isSymbolicLink() || !same(actual, named)) throw new Error("Agent spool will not remove a foreign temporary replacement.");
            unlinkSync(temporaryPath); temporaryRemoved = true;
          }
          await backing.handle.close(); backing.closed = true;
        }
        for (const held of [...directories].reverse()) if (!held.closed) { await held.handle.close(); held.closed = true; }
        if (reservationAttempted) this.transaction(() => {
          if (!this.database.prepare("SELECT 1 FROM leases WHERE token=?").get(token)) return;
          const value = row();
          if (value.state !== "pending" || value.identity !== null) throw new Error("Agent spool cleanup cannot retire a committed/foreign backing.");
          if (this.nativeMediaRetainsToken(token)) throw new Error("Agent spool token still protects original native media DATA.");
          this.database.prepare("DELETE FROM leases WHERE token=? AND owner=? AND pid=? AND session=? AND kind='spill' AND state='pending'")
            .run(token, id, process.pid, leaseSession);
        });
        await closeScratch(); closeRead();
      }
      if (selection.kind === "observation") this.agentObservationStorageOwners.delete(selection.source);
      else this.agentOperationStorageOwners.delete(selection.source);
      this.agentSpoolStorageRetirements.delete(owner);
    };
    owner = selection.kind === "observation"
      ? new AgentParentObservationStorageLease(agentObservationStorageKey, selection.source, finalPath, this, write, published, closeBacking, retireCopy)
      : new AgentParentOperationStorageLease(agentOperationStorageKey, selection.source, finalPath, this, write, published, closeBacking, retireCopy);
    this.agentSpoolStorageAdmissions.set(owner, admission);
    if (selection.kind === "observation") {
      requireAgentParentObservationStorageLease(owner, selection.source); this.agentObservationStorageOwners.set(selection.source, owner);
    } else { requireAgentParentOperationStorageLease(owner, selection.source); this.agentOperationStorageOwners.set(selection.source, owner); }
    this.agentSpoolStorageRetirements.add(owner);
    await owner.publish(); return owner;
  }

  /** Retire only the exact pre-issued copy owner; no active tool/epoch is recreated. */
  async retireFailedAgentParentObservationStorage(source: AgentParentObservationSource): Promise<boolean> {
    const owner = this.agentObservationStorageOwners.get(source);
    if (!owner) return false;
    await owner.retireFailedCopy(); return true;
  }

  /** Exact retained failed journal copy; no dispatch/source grant is recreated. */
  async retireFailedAgentParentOperationStorage(source: AgentParentOperationSource): Promise<boolean> {
    const owner = this.agentOperationStorageOwners.get(source);
    if (!owner) return false;
    await owner.retireFailedCopy(); return true;
  }

  /** Account already-materialized, privately verified Repository DATA before
   * publication. This neither writes payloads nor issues a live agent Source. */
  prepareRepositoryAgentData(installation: RepositoryAgentDataInstallation): RepositoryAgentDataPreparation {
    requireRepositoryAgentDataInstallation(installation); installation.requireCurrent(); this.requireSynchronized();
    const prior = this.repositoryAgentPreparations.get(installation); if (prior) return prior;
    const binding = installation.binding(), id = ownerId(binding.targetBrainId);
    requireBrainCloneHandle(binding.custody);
    const custody = binding.custody.binding(), custodyJson = repositoryCustodyJson(custody), custodySha = createHash("sha256").update(custodyJson).digest("hex");
    if (custody.root !== binding.repositoryRoot || custody.targetId !== id || custody.ownerPid !== process.pid ||
        (binding.kind === "import" ? custody.kind !== "import" : !["fork", "duplicate"].includes(custody.kind) || custody.sourceId !== binding.sourceBrainId))
      throw new Error("Repository accounting lost its actual current local custody operation.");
    if (!Object.isFrozen(binding) || !Object.isFrozen(binding.files) || !["import", "clone"].includes(binding.kind) ||
        !isAbsolute(binding.repositoryRoot) || resolve(binding.repositoryRoot) !== binding.repositoryRoot ||
        binding.brainDirectory !== join(binding.repositoryRoot, id) || binding.engineDirectory !== join(binding.brainDirectory, "engine") || !binding.files.length)
      throw new Error("Repository accounting lost its exact physical destination binding.");
    const local = binding.kind === "clone" ? binding.currentLocalStorage : undefined;
    if (binding.kind === "clone" && (!binding.sourceBrainId || !local || !["auto", "manual"].includes(local.mode) ||
        !Number.isSafeInteger(local.poolBytes) || local.poolBytes < 0))
      throw new Error("Clone accounting requires its actual current local source storage policy.");
    type Held = { path: string; handle: FileHandle; stat?: BigIntStats; closed?: boolean };
    type Payload = Held & { relativePath: string; bytes: number; sha256: string; token: string; identity?: string };
    const directories: Held[] = [], payloads: Payload[] = [], credits = new Map<string, { path: string; stat: BigIntStats }>();
    let busy = false, closing = false, closed = false, prepared = false, committed = false, adoptionAttempted = false;
    let demand: Readonly<RepositoryAgentDataStorageDemand> | undefined, frame: string | undefined, scratch: Buffer | undefined;
    let accepted: ReviewedStorageEnvelope | undefined, receipt: RepositoryAgentDataAccountingReceipt | undefined;
    let expectedFiles: Array<{ identity: string; charge: number; physical: number; group: string | null }> | undefined;
    let manifest: RepositoryAgentAliasManifest[] | undefined, manifestSha: string | undefined;
    let preparation!: RepositoryAgentDataPreparation;
    const session = `repository-agent-data:${this.session}`;
    const sameIdentity = (a: BigIntStats, b: BigIntStats) => a.dev === b.dev && a.ino === b.ino && a.birthtimeNs === b.birthtimeNs;
    const unchanged = (a: BigIntStats, b: BigIntStats) => sameIdentity(a, b) && a.size === b.size && a.blocks === b.blocks &&
      a.mtimeNs === b.mtimeNs && a.ctimeNs === b.ctimeNs && a.nlink === b.nlink && a.mode === b.mode;
    const inode = (value: BigIntStats) => `${value.dev}:${value.ino}`;
    const policyCurrent = (): void => {
      if (local) {
        const row = this.database.prepare("SELECT pool FROM owners WHERE owner=?").get(binding.sourceBrainId!);
        if (!row || row.pool !== local.poolBytes) throw new Error("Clone's actual locally reviewed storage declaration changed.");
      }
    };
    const fileFacts = (): void => {
      for (const held of directories) {
        const named = lstatSync(held.path, { bigint: true }), actual = held.closed ? named : fstatSync(held.handle.fd, { bigint: true });
        if (!held.stat || !actual.isDirectory() || !named.isDirectory() || named.isSymbolicLink() ||
            held.stat.mode !== actual.mode || actual.mode !== named.mode ||
            !sameIdentity(held.stat, actual) || !sameIdentity(actual, named)) throw new Error("Repository accounting directory identity changed.");
      }
      for (const held of payloads) {
        const named = lstatSync(held.path, { bigint: true }), actual = held.closed ? named : fstatSync(held.handle.fd, { bigint: true });
        if (!held.stat || !named.isFile() || named.isSymbolicLink() || !actual.isFile() || actual.nlink < 1n ||
            !unchanged(held.stat, actual) || !unchanged(actual, named)) throw new Error("Repository accounting payload identity/content frontier changed.");
      }
      for (const value of credits.values()) {
        const named = lstatSync(value.path, { bigint: true });
        if (!named.isFile() || named.isSymbolicLink() || !unchanged(value.stat, named))
          throw new Error("Repository storage physical credit changed before admission.");
      }
    };
    const storageFrame = (): string => {
      const hash = createHash("sha256");
      for (const sql of ["SELECT owner,pool FROM owners ORDER BY owner", "SELECT identity,bytes,path,pool_group,physical FROM files ORDER BY identity",
        "SELECT token,owner,bytes,state,pid,session,identity,path,pool_group,held FROM leases WHERE kind='spill' ORDER BY token",
        "SELECT bytes FROM policy WHERE key='spill_used'"])
        for (const row of this.database.prepare(sql).iterate()) hash.update(JSON.stringify(row)).update("\n");
      for (const table of ["spill_volumes", "drive_limits", "drive_pools", "native_media_data_retention"]) if (this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?").get(table))
        for (const row of this.database.prepare(`SELECT * FROM ${table} ORDER BY 1,2`).iterate()) hash.update(JSON.stringify(row)).update("\n");
      return hash.digest("hex");
    };
    const current = (): void => {
      if (closed || closing || this.closed) throw new Error("Repository accounting retains a closing or closed actual owner.");
      installation.requireCurrent();
      if (installation.binding() !== binding) throw new Error("Repository accounting changed its original installation binding.");
      requireBrainCloneHandle(binding.custody);
      if (repositoryCustodyJson(binding.custody.binding()) !== custodyJson) throw new Error("Repository accounting changed its immutable custody scope.");
      policyCurrent(); fileFacts();
      if (prepared && !committed && storageFrame() !== frame) throw new Error("Destination storage accounting changed across its physical review.");
    };
    const errors = new Set<Error>();
    const pending = (error: unknown): Error => {
      const actual = Object.assign(error instanceof Error ? error : new Error(String(error)),
        { repositoryAgentDataAccountingPending: true, retirementOwner: preparation });
      repositoryAgentDataErrors.set(actual, installation); errors.add(actual); return actual;
    };
    const holdDirectory = async (path: string): Promise<void> => {
      if (directories.some(value => value.path === path)) return;
      const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_DIRECTORY ?? 0));
      const held: Held = { path, handle }; directories.push(held); // Own late FD before every fallible check.
      held.stat = fstatSync(handle.fd, { bigint: true }); current();
    };
    const ensureLedger = (): void => this.transaction(() => {
      this.database.exec(`CREATE TABLE IF NOT EXISTS leases(token TEXT PRIMARY KEY,owner TEXT NOT NULL,kind TEXT NOT NULL,bytes INTEGER NOT NULL,
        state TEXT NOT NULL,pid INTEGER NOT NULL,session TEXT NOT NULL,committed INTEGER,identity TEXT,path TEXT,
        held INTEGER NOT NULL DEFAULT 0,pool_id TEXT,pool_group TEXT);
        CREATE TABLE IF NOT EXISTS files(identity TEXT PRIMARY KEY,bytes INTEGER NOT NULL,path TEXT NOT NULL,pool_group TEXT,physical INTEGER NOT NULL DEFAULT 0);`);
      this.database.exec(`CREATE TABLE IF NOT EXISTS repository_agent_installs(
        operation_id TEXT PRIMARY KEY,custody_json TEXT NOT NULL,custody_sha TEXT NOT NULL,target_owner TEXT NOT NULL,
        main_pid INTEGER NOT NULL,main_session TEXT NOT NULL,state TEXT NOT NULL,manifest_sha TEXT NOT NULL,
        storage_mode TEXT NOT NULL,storage_bytes INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS repository_agent_install_aliases(
        operation_id TEXT NOT NULL,token TEXT PRIMARY KEY,identity TEXT NOT NULL,path TEXT NOT NULL,
        bytes INTEGER NOT NULL,sha256 TEXT NOT NULL,charge INTEGER NOT NULL,physical INTEGER NOT NULL,pool_group TEXT,
        UNIQUE(operation_id,path));
        CREATE INDEX IF NOT EXISTS repository_agent_alias_operation ON repository_agent_install_aliases(operation_id,token);`);
      for (const [table, name, declaration] of [["leases", "held", "INTEGER NOT NULL DEFAULT 0"], ["leases", "pool_id", "TEXT"],
        ["leases", "pool_group", "TEXT"], ["files", "pool_group", "TEXT"], ["files", "physical", "INTEGER NOT NULL DEFAULT 0"]])
        if (!this.database.prepare(`PRAGMA table_info(${table})`).all().some(row => row.name === name)) this.database.exec(`ALTER TABLE ${table} ADD COLUMN ${name} ${declaration}`);
      this.database.exec("INSERT OR IGNORE INTO policy SELECT 'spill_used',COALESCE(SUM(bytes),0) FROM files");
    });
    const prepare = async (): Promise<void> => {
      if (busy) throw pending(new Error("Repository accounting already owns an active operation."));
      if (prepared) { current(); return; }
      busy = true;
      try {
        current(); await binding.custody.validate(); current();
        await installation.admitMetadata(196608 + binding.files.length * 2048, "destination file accounting custody"); current();
        if (realpathSync(binding.repositoryRoot) !== binding.repositoryRoot) throw new Error("Repository accounting cannot follow another physical root.");
        ensureLedger(); const originalFrame = storageFrame();
        await holdDirectory(binding.repositoryRoot); await holdDirectory(binding.brainDirectory); await holdDirectory(binding.engineDirectory);
        for (const [path, expected] of [[binding.repositoryRoot, custody.rootIdentity], [binding.brainDirectory, custody.targetIdentity]] as const) {
          const actual = directories.find(value => value.path === path)!.stat!;
          if (String(actual.dev) !== expected.device || String(actual.ino) !== expected.inode || String(actual.birthtimeNs) !== expected.birth)
            throw new Error("Repository accounting physical root differs from the reserved directory identity.");
        }
        scratch ??= Buffer.allocUnsafeSlow(65536);
        const names = new Set<string>();
        for (const file of binding.files) {
          const rel = relative(binding.brainDirectory, file.path);
          if (!Object.isFrozen(file) || names.has(file.relativePath) || !file.relativePath || file.relativePath.includes("\\") ||
              file.relativePath.split("/").some(part => !part || part === "." || part === "..") || rel.split(sep).join("/") !== file.relativePath ||
              file.path !== join(binding.brainDirectory, ...file.relativePath.split("/")) ||
              !Number.isSafeInteger(file.bytes) || file.bytes < 1 || !/^[a-f0-9]{64}$/.test(file.sha256))
            throw new Error("Repository accounting has an ambiguous/unsafe destination file.");
          names.add(file.relativePath);
          let directory = binding.brainDirectory;
          for (const part of file.relativePath.split("/").slice(0, -1)) { directory = join(directory, part); await holdDirectory(directory); }
          let held = payloads.find(value => value.relativePath === file.relativePath);
          if (!held) {
            const handle = await open(file.path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
            held = { ...file, handle, token: randomUUID() }; payloads.push(held);
            held.stat = fstatSync(handle.fd, { bigint: true }); held.identity = inode(held.stat);
          }
          current();
          if (held.stat!.size !== BigInt(file.bytes)) throw new Error("Repository accounting payload has another verified byte size.");
          const hash = createHash("sha256");
          for (let offset = 0; offset < file.bytes;) {
            const read = await held.handle.read(scratch, 0, Math.min(scratch.length, file.bytes - offset), offset);
            current(); if (!read.bytesRead) throw new Error("Repository accounting payload ended before its verified frontier.");
            hash.update(scratch.subarray(0, read.bytesRead)); offset += read.bytesRead;
          }
          if (hash.digest("hex") !== file.sha256) throw new Error("Repository accounting payload differs from its verified archive hash.");
        }
        let accountedPhysicalBytes = 0, accountedSum = 0, cursor = "";
        for (;;) {
          await installation.admitMetadata(256 * 1024, "registered file physical-accounting window"); current();
          const page = this.database.prepare("SELECT identity,bytes,path FROM files WHERE identity>? ORDER BY identity LIMIT 256").all(cursor);
          if (!page.length) break;
          for (const row of page) {
            cursor = String(row.identity); accountedSum = byteCount(accountedSum + byteCount(Number(row.bytes)));
            let found: { path: string; stat: BigIntStats } | undefined;
            for (const alias of this.database.prepare("SELECT path FROM leases WHERE identity=? AND path IS NOT NULL UNION SELECT ? AS path").iterate(cursor, row.path!)) {
              if (typeof alias.path !== "string" || alias.path.length > 16384 || !isAbsolute(alias.path) || resolve(alias.path) !== alias.path) continue;
              try {
                const stat = lstatSync(alias.path, { bigint: true });
                if (stat.isFile() && !stat.isSymbolicLink() && inode(stat) === cursor) { found = { path: alias.path, stat }; break; }
              } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
            }
            if (found) { credits.set(cursor, found); accountedPhysicalBytes = byteCount(accountedPhysicalBytes + byteCount(Number(found.stat.blocks * 512n))); }
          }
        }
        const accountedUsedBytes = byteCount(Number(this.database.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes));
        if (accountedSum !== accountedUsedBytes) throw new Error("Repository accounting found inconsistent native spill totals.");
        const unique = new Map<string, { charge: number; physical: number }>();
        for (const held of payloads) {
          const physical = byteCount(Number(held.stat!.blocks * 512n)), charge = Math.max(held.bytes, physical);
          const value = unique.get(held.identity!); unique.set(held.identity!, { charge: Math.max(value?.charge ?? 0, charge), physical });
        }
        let newInodeBytes = 0, newInodePhysicalBytes = 0;
        for (const [identity, value] of unique) {
          const old = this.database.prepare("SELECT bytes FROM files WHERE identity=?").get(identity);
          newInodeBytes = byteCount(newInodeBytes + Math.max(0, value.charge - byteCount(Number(old?.bytes ?? 0))));
          if (!old) newInodePhysicalBytes = byteCount(newInodePhysicalBytes + value.physical);
        }
        if (storageFrame() !== originalFrame) throw new Error("Repository storage changed during its bounded physical census.");
        demand = Object.freeze({ repositoryRoot: binding.repositoryRoot, targetBrainId: id, kind: binding.kind,
          storagePoolMode: local?.mode ?? "auto", minimumStoragePoolBytes: local?.poolBytes ?? 0,
          currentLargestPoolBytes: byteCount(Number(this.database.prepare("SELECT COALESCE(MAX(pool),0) AS n FROM owners").get()!.n)),
          accountedUsedBytes, pendingBytes: byteCount(Number(this.database.prepare("SELECT COALESCE(SUM(bytes),0) AS n FROM leases WHERE kind='spill' AND state='pending'").get()!.n)),
          newInodeBytes, accountedPhysicalBytes, newInodePhysicalBytes });
        frame = originalFrame; prepared = true; scratch = undefined; current();
      } catch (error) { throw pending(error); }
      finally { busy = false; }
    };
    const requireIntent = (state?: "prepared" | "accounted"): void => {
      const row = this.database.prepare("SELECT * FROM repository_agent_installs WHERE operation_id=?").get(custody.operationId);
      if (!row || row.custody_json !== custodyJson || row.custody_sha !== custodySha || row.target_owner !== id ||
          row.main_pid !== process.pid || row.main_session !== this.session || row.manifest_sha !== manifestSha ||
          row.storage_mode !== accepted?.storagePoolMode || row.storage_bytes !== accepted?.sharedStoragePoolBytes ||
          !["prepared", "accounted"].includes(String(row.state)) || state && row.state !== state || !manifest)
        throw new Error("Repository accounting retained another durable installation intent.");
      const expected = new Map(manifest.map(value => [value.token, repositoryAliasJson(value)])); let count = 0;
      for (const alias of this.database.prepare("SELECT token,identity,path,bytes,sha256,charge,physical,pool_group FROM repository_agent_install_aliases WHERE operation_id=? ORDER BY token").iterate(custody.operationId)) {
        if (expected.get(String(alias.token)) !== repositoryAliasJson(alias as unknown as RepositoryAgentAliasManifest))
          throw new Error("Repository accounting durable alias manifest changed.");
        count++;
      }
      if (count !== expected.size) throw new Error("Repository accounting durable alias manifest is incomplete.");
    };
    const requireRows = (): void => {
      if (!committed || !accepted) throw new Error("Repository accounting has no actual committed file admission.");
      requireIntent("accounted");
      for (const held of payloads) {
        const row = this.database.prepare("SELECT owner,kind,bytes,state,pid,session,identity,path,held FROM leases WHERE token=?").get(held.token);
        const file = this.database.prepare("SELECT bytes,physical FROM files WHERE identity=?").get(held.identity!);
        if (!row || row.owner !== id || row.kind !== "spill" || row.bytes !== 0 || row.state !== "allocated" || row.pid !== process.pid ||
            row.session !== session || row.identity !== held.identity || row.path !== held.path || row.held !== (closed ? 0 : 1) ||
            !file || Number(file.bytes) < Math.max(held.bytes, Number(held.stat!.blocks * 512n)))
          throw new Error("Repository data accounting retains an uncertain destination alias/file commit.");
      }
      for (const expected of expectedFiles ?? []) {
        const file = this.database.prepare("SELECT bytes,physical,pool_group FROM files WHERE identity=?").get(expected.identity);
        if (!file || file.bytes !== expected.charge || file.physical !== expected.physical || file.pool_group !== expected.group)
          throw new Error("Repository accounting file charge changed from its actual accepted commit.");
      }
    };
    const resolveAdoption = (): void => {
      if (!adoptionAttempted || committed) return;
      installation.requireCurrent(); policyCurrent(); fileFacts();
      const present = payloads.filter(held => this.database.prepare("SELECT 1 FROM leases WHERE token=?").get(held.token));
      if (present.length === 0) {
        if (this.database.prepare("SELECT 1 FROM repository_agent_installs WHERE operation_id=?").get(custody.operationId)) requireIntent("prepared");
        if (storageFrame() !== frame) throw new Error("Repository accounting retains an unresolved storage-commit fate.");
        return; // Exact rollback/no-mutation fate, not a guessed success.
      }
      if (present.length !== payloads.length || !accepted || !expectedFiles)
        throw new Error("Repository accounting retains a partial/foreign alias commit fate.");
      committed = true;
      try { requireRows(); } catch (error) { committed = false; throw error; }
    };
    const close = async (): Promise<void> => {
      if (closed) return; closing = true;
      if (busy) throw pending(new Error("Repository accounting must unwind its active preparation/adoption before closing."));
      try {
        resolveAdoption();
        for (const held of [...payloads, ...directories].reverse()) if (!held.closed) { await held.handle.close(); held.closed = true; }
        scratch = undefined;
        if (committed) this.transaction(() => {
          for (const held of payloads) this.database.prepare("UPDATE leases SET held=0 WHERE token=? AND owner=? AND pid=? AND session=? AND identity=? AND path=?")
            .run(held.token, id, process.pid, session, held.identity!, held.path);
        });
        closed = true; this.repositoryAgentRetirements.delete(preparation);
        if (!committed) { this.repositoryAgentPreparations.delete(installation); for (const error of errors) repositoryAgentDataErrors.delete(error); errors.clear(); }
      } catch (error) { throw pending(error); }
    };
    const adopt = async (envelope: ReviewedStorageEnvelope): Promise<RepositoryAgentDataAccountingReceipt> => {
      if (receipt) { receipt.require(installation); return receipt; }
      if (busy) throw pending(new Error("Repository accounting retains an active operation."));
      busy = true;
      try {
        resolveAdoption();
        if (!committed) {
          current(); requireReviewedStorageEnvelope(envelope, preparation);
          if (!envelope.allowed) throw new Error(envelope.blockers.join(" ") || "Destination storage needs local resource review.");
          if (accepted && accepted !== envelope) throw new Error("Repository accounting cannot replace an unresolved original storage review.");
          expectedFiles ??= [...new Set(payloads.map(held => held.identity!))].map(identity => {
            const members = payloads.filter(held => held.identity === identity), stat = members[0]!.stat!;
            const old = this.database.prepare("SELECT bytes,pool_group FROM files WHERE identity=?").get(identity);
            const physical = byteCount(Number(stat.blocks * 512n));
            const mapped = this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='spill_volumes'").get()
              ? this.database.prepare("SELECT physical_group FROM spill_volumes WHERE device=?").get(String(stat.dev))?.physical_group : undefined;
            const group = (old?.pool_group ?? mapped ?? null) as string | null;
            if (old?.pool_group != null && mapped != null && old.pool_group !== mapped) throw new Error("Destination inode changed its actual physical pool binding.");
            return { identity, physical, charge: Math.max(byteCount(Number(old?.bytes ?? 0)), physical, ...members.map(held => held.bytes)), group };
          });
          manifest ??= payloads.map(held => {
            const value = expectedFiles!.find(value => value.identity === held.identity)!;
            return { token: held.token, identity: held.identity!, path: held.path, bytes: held.bytes, sha256: held.sha256,
              charge: value.charge, physical: value.physical, pool_group: value.group };
          }).sort((left, right) => left.token.localeCompare(right.token));
          if (!manifestSha) {
            const checksum = createHash("sha256"); for (const value of manifest) checksum.update(repositoryAliasJson(value)).update("\n");
            manifestSha = checksum.digest("hex");
          }
          accepted = envelope; adoptionAttempted = true; // Own intent BEFORE a possible lost commit ACK.
          this.transaction(() => {
            current();
            const exists = this.database.prepare("SELECT 1 FROM repository_agent_installs WHERE operation_id=?").get(custody.operationId);
            if (!exists) {
              this.database.prepare("INSERT INTO repository_agent_installs VALUES(?,?,?,?,?,?,'prepared',?,?,?)")
                .run(custody.operationId, custodyJson, custodySha, id, process.pid, this.session, manifestSha!, envelope.storagePoolMode, envelope.sharedStoragePoolBytes);
              for (const value of manifest!) this.database.prepare("INSERT INTO repository_agent_install_aliases VALUES(?,?,?,?,?,?,?,?,?)")
                .run(custody.operationId, value.token, value.identity, value.path, value.bytes, value.sha256, value.charge, value.physical, value.pool_group);
            }
            requireIntent("prepared");
          });
          await binding.custody.referenceAccounting(custody.operationId); current();
          this.transaction(() => {
            current(); requireReviewedStorageEnvelope(envelope, preparation); requireIntent("prepared");
            if (demand!.accountedUsedBytes + demand!.pendingBytes + demand!.newInodeBytes >
                Math.max(envelope.sharedStoragePoolBytes, demand!.currentLargestPoolBytes)) throw new Error("Destination file accounting exceeds its reviewed shared pool.");
            for (const group of new Set(expectedFiles!.map(value => value.group).filter((value): value is string => value !== null))) {
              if (!["drive_pools", "drive_limits"].every(table => this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?").get(table)))
                throw new Error("Destination physical pool has no actual current ceiling.");
              const ceiling = byteCount(Number(this.database.prepare("SELECT COALESCE(MAX(l.ceiling),0) AS n FROM drive_limits l JOIN drive_pools p USING(pool_id) JOIN owners o ON o.owner=l.owner WHERE p.physical_group=?").get(group)!.n));
              const used = byteCount(Number(this.database.prepare("SELECT COALESCE(SUM(bytes),0) AS n FROM files f WHERE pool_group=? OR (pool_group IS NULL AND EXISTS(SELECT 1 FROM spill_volumes v WHERE v.physical_group=? AND v.device=substr(f.identity,1,instr(f.identity,':')-1)))").get(group, group)!.n));
              const pendingBytes = byteCount(Number(this.database.prepare("SELECT COALESCE(SUM(bytes),0) AS n FROM leases WHERE kind='spill' AND state='pending' AND (pool_group=? OR pool_group IS NULL)").get(group)!.n));
              const delta = expectedFiles!.filter(value => value.group === group).reduce((sum, value) => sum + value.charge -
                byteCount(Number(this.database.prepare("SELECT bytes FROM files WHERE identity=?").get(value.identity)?.bytes ?? 0)), 0);
              if (byteCount(used + pendingBytes + delta) > ceiling) throw new Error("Destination data exceeds its existing physical drive ceiling.");
            }
            for (const value of expectedFiles!) {
              const previous = byteCount(Number(this.database.prepare("SELECT bytes FROM files WHERE identity=?").get(value.identity)?.bytes ?? 0));
              this.database.prepare("UPDATE policy SET bytes=bytes+? WHERE key='spill_used'").run(value.charge - previous);
              this.database.prepare("INSERT OR REPLACE INTO files(identity,bytes,path,pool_group,physical) VALUES(?,?,?,?,?)")
                .run(value.identity, value.charge, payloads.find(held => held.identity === value.identity)!.path, value.group, value.physical);
            }
            for (const held of payloads) {
              const value = expectedFiles!.find(value => value.identity === held.identity)!;
              this.database.prepare("INSERT INTO leases(token,owner,kind,bytes,state,pid,session,identity,path,held,pool_group) VALUES(?,?,'spill',0,'allocated',?,?,?,?,1,?)")
                .run(held.token, id, process.pid, session, held.identity!, held.path, value.group);
            }
            this.database.prepare("UPDATE repository_agent_installs SET state='accounted' WHERE operation_id=? AND state='prepared'").run(custody.operationId);
          });
          accepted = envelope; committed = true;
        } else if (accepted !== envelope) throw new Error("Repository accounting cannot replace its accepted storage envelope.");
        if (!closing) requireRows();
      } catch (error) { throw pending(error); }
      finally { busy = false; }
      await close(); requireRows();
      receipt = new RepositoryAgentDataAccountingReceipt(repositoryAgentAccountingKey, installation,
        Object.freeze({ storagePoolMode: accepted!.storagePoolMode, sharedStoragePoolBytes: accepted!.sharedStoragePoolBytes }), () => {
          try {
            if (!closed) throw new Error("Repository accounting proof backing is still owned.");
            installation.requireCurrent(); policyCurrent(); fileFacts(); requireRows();
          } catch (error) { throw pending(error); }
        });
      return receipt;
    };
    preparation = new RepositoryAgentDataPreparation(repositoryAgentPreparationKey, this, { prepare, requireCurrent: current,
      storageDemand: () => { if (!prepared || !demand) throw new Error("Repository destination awaits its actual prepared physical census."); return demand; }, adopt, close,
      settleCommitted: async () => {
        if (!adoptionAttempted) return undefined;
        if (busy) throw pending(new Error("Repository accounting retains an actual unresolved operation."));
        try { resolveAdoption(); } catch (error) { throw pending(error); }
        return committed ? adopt(accepted!) : undefined;
      } });
    this.repositoryAgentPreparations.set(installation, preparation); this.repositoryAgentRetirements.add(preparation);
    this.repositoryAgentPreparationOperations.set(preparation, custody.operationId); return preparation;
  }

  private async repositoryAgentRemovalState(scope: BrainCloneRemovalIntent | BrainCloneRemovalProof) {
    if (scope instanceof BrainCloneRemovalIntent) requireBrainCloneRemovalIntent(scope); else requireBrainCloneRemovalProof(scope);
    scope.require();
    if (this.closed) throw new Error("Repository accounting cleanup retains a closed actual registry.");
    const binding = scope.binding(), op = binding.operationId;
    for (const preparation of this.repositoryAgentRetirements) if (this.repositoryAgentPreparationOperations.get(preparation) === op)
      throw new Error("Repository cleanup still owns an unfinished original file preparation.");
    const installed = this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='repository_agent_installs'").get();
    if (!installed) return { binding, row: undefined, aliases: [] as RepositoryAgentAliasManifest[], signature: "" };
    if (!this.repositoryAgentMetadataAdmission) throw new Error("Repository recovery metadata awaits its actual Main admission.");
    await this.repositoryAgentMetadataAdmission(65536, "exact repository accounting operation"); scope.require();
    const size = this.database.prepare("SELECT LENGTH(CAST(custody_json AS BLOB)) AS n FROM repository_agent_installs WHERE operation_id=?").get(op);
    if (!size) return { binding, row: undefined, aliases: [] as RepositoryAgentAliasManifest[], signature: "" };
    if (!Number.isSafeInteger(size.n) || Number(size.n) < 2 || Number(size.n) > 16384)
      throw new Error("Repository cleanup has an invalid bounded custody record.");
    const row = this.database.prepare("SELECT * FROM repository_agent_installs WHERE operation_id=?").get(op)!;
    const custodyJson = repositoryCustodyJson(binding), custodySha = createHash("sha256").update(custodyJson).digest("hex");
    if (row.custody_json !== custodyJson || row.custody_sha !== custodySha || row.target_owner !== binding.targetId ||
        row.main_pid !== binding.ownerPid || typeof row.main_session !== "string" || !row.main_session || row.main_session.length > 128 ||
        typeof row.state !== "string" || !["prepared", "accounted", "retired"].includes(row.state) || typeof row.manifest_sha !== "string" || !/^[a-f0-9]{64}$/.test(row.manifest_sha) ||
        row.storage_mode !== "auto" && row.storage_mode !== "manual" || !Number.isSafeInteger(row.storage_bytes) || Number(row.storage_bytes) < 0)
      throw new Error("Repository cleanup conflicts with its exact durable custody/accounting operation.");
    if (binding.accountingOperationId !== undefined && binding.accountingOperationId !== op ||
        row.state === "accounted" && binding.accountingOperationId !== op)
      throw new Error("Repository cleanup has no authentic accounting-reference disposition.");
    const signature = JSON.stringify(row), aliases: RepositoryAgentAliasManifest[] = [], hash = createHash("sha256");
    let cursor = "";
    for (;;) {
      const counts = this.database.prepare("SELECT COUNT(*) AS n,COALESCE(SUM(LENGTH(CAST(path AS BLOB))),0) AS paths,COALESCE(MAX(LENGTH(CAST(path AS BLOB))),0) AS largest FROM (SELECT path FROM repository_agent_install_aliases WHERE operation_id=? AND token>? ORDER BY token LIMIT 256)").get(op, cursor)!;
      if (!Number.isSafeInteger(counts.n) || Number(counts.n) < 0 || Number(counts.n) > 256 || !Number.isSafeInteger(counts.paths) ||
          Number(counts.paths) < 0 || Number(counts.largest) > 16384) throw new Error("Repository recovery alias metadata is not bounded.");
      if (counts.n === 0) break;
      await this.repositoryAgentMetadataAdmission(byteCount(Number(counts.paths) * 12 + Number(counts.n) * 2048), "repository alias-manifest window"); scope.require();
      if (JSON.stringify(this.database.prepare("SELECT * FROM repository_agent_installs WHERE operation_id=?").get(op)) !== signature)
        throw new Error("Repository cleanup operation changed across metadata admission.");
      const page = this.database.prepare("SELECT token,identity,path,bytes,sha256,charge,physical,pool_group FROM repository_agent_install_aliases WHERE operation_id=? AND token>? ORDER BY token LIMIT 256").all(op, cursor);
      if (page.length !== counts.n) throw new Error("Repository cleanup alias window changed across admission.");
      for (const raw of page) {
        const value = raw as unknown as RepositoryAgentAliasManifest;
        const base = join(binding.root, binding.targetId), rel = typeof value.path === "string" ? relative(base, value.path) : "";
        if (typeof value.token !== "string" || !/^[a-f0-9-]{36}$/.test(value.token) || value.token <= cursor ||
            typeof value.identity !== "string" || !/^\d+:\d+$/.test(value.identity) || !rel || isAbsolute(rel) || rel === ".." || rel.startsWith(`..${sep}`) ||
            !isAbsolute(value.path) || resolve(value.path) !== value.path || typeof value.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(value.sha256) ||
            ![value.bytes, value.charge, value.physical].every(count => Number.isSafeInteger(count) && count >= 0) || value.bytes < 1 ||
            value.charge < Math.max(value.bytes, value.physical) || !(value.pool_group === null || typeof value.pool_group === "string" && value.pool_group.length <= 256))
          throw new Error("Repository cleanup has a malformed exact alias manifest.");
        cursor = value.token; hash.update(repositoryAliasJson(value)).update("\n"); aliases.push(Object.freeze({ ...value }));
      }
    }
    if (!aliases.length || hash.digest("hex") !== row.manifest_sha) throw new Error("Repository cleanup alias manifest is missing or changed.");
    scope.require();
    return { binding, row: row as unknown as RepositoryAgentInstallRecord, aliases, signature };
  }

  private requireRepositoryAgentRemovalRows(row: RepositoryAgentInstallRecord, aliases: readonly RepositoryAgentAliasManifest[]): void {
    const used = this.database.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()?.bytes;
    const accounted = this.database.prepare("SELECT COALESCE(SUM(bytes),0) AS n FROM files").get()!.n;
    if (!Number.isSafeInteger(used) || Number(used) < 0 || used !== accounted)
      throw new Error("Repository cleanup retains inconsistent native spill totals.");
    const checksum = createHash("sha256"); let count = 0;
    for (const value of this.database.prepare("SELECT token,identity,path,bytes,sha256,charge,physical,pool_group FROM repository_agent_install_aliases WHERE operation_id=? ORDER BY token").iterate(row.operation_id)) {
      checksum.update(repositoryAliasJson(value as unknown as RepositoryAgentAliasManifest)).update("\n"); count++;
    }
    if (count !== aliases.length || checksum.digest("hex") !== row.manifest_sha)
      throw new Error("Repository cleanup lost its exact alias-manifest fingerprint.");
    for (const alias of aliases) {
      if (row.state === "accounted" && this.nativeMediaRetainsToken(alias.token))
        throw new Error("Repository alias removal awaits original native media DATA disposition.");
      const actual = this.database.prepare("SELECT owner,kind,bytes,state,pid,session,identity,path,held,pool_group FROM leases WHERE token=?").get(alias.token);
      if (row.state === "prepared" || row.state === "retired") {
        if (actual) throw new Error("Repository cleanup cannot infer an unaccounted/retired fate while exact alias tokens remain.");
        continue;
      }
      if (!actual || actual.owner !== row.target_owner || actual.kind !== "spill" || actual.bytes !== 0 || actual.state !== "allocated" ||
          actual.pid !== row.main_pid || actual.session !== `repository-agent-data:${row.main_session}` || actual.identity !== alias.identity ||
          actual.path !== alias.path || actual.held !== 0 || actual.pool_group !== alias.pool_group)
        throw new Error("Repository cleanup has a missing, open or foreign original alias token.");
      const file = this.database.prepare("SELECT bytes,physical,pool_group FROM files WHERE identity=?").get(alias.identity);
      if (!file || file.bytes !== alias.charge || file.physical !== alias.physical || file.pool_group !== alias.pool_group)
        throw new Error("Repository cleanup cannot retire a changed or unknown original inode charge.");
    }
  }

  /** Pre-removal accounting fate gate. A journal/target id alone never permits
   * deletion of a referenced unknown or conflicting native accounting scope. */
  async authorizeRepositoryAgentDataRemoval(intent: BrainCloneRemovalIntent): Promise<boolean> {
    requireBrainCloneRemovalIntent(intent);
    const state = await this.repositoryAgentRemovalState(intent); intent.require();
    if (!state.row) return state.binding.accountingOperationId === undefined;
    this.requireRepositoryAgentRemovalRows(state.row, state.aliases);
    return true;
  }

  /** Post-removal exact alias retirement, including cleanup-only restart
   * recovery. No Source, allocation, old process or whole-owner grant exists. */
  async retireRepositoryAgentData(proof: BrainCloneRemovalProof): Promise<boolean> {
    requireBrainCloneRemovalProof(proof);
    const state = await this.repositoryAgentRemovalState(proof); proof.require();
    if (!state.row) return state.binding.accountingOperationId === undefined;
    return this.transaction(() => {
      proof.require();
      const now = this.database.prepare("SELECT * FROM repository_agent_installs WHERE operation_id=?").get(state.binding.operationId);
      if (JSON.stringify(now) !== state.signature) throw new Error("Repository retirement lost its original exact operation state.");
      this.requireRepositoryAgentRemovalRows(state.row!, state.aliases);
      if (state.row!.state === "retired") return true; // Exact durable lost-return ACK only.
      if (state.row!.state === "accounted") {
        for (const alias of state.aliases) this.database.prepare("DELETE FROM leases WHERE token=? AND owner=? AND pid=? AND session=? AND identity=? AND path=? AND kind='spill' AND state='allocated' AND held=0")
          .run(alias.token, state.row!.target_owner!, state.row!.main_pid!, `repository-agent-data:${state.row!.main_session}`, alias.identity, alias.path);
        for (const identity of new Set(state.aliases.map(alias => alias.identity))) {
          const file = this.database.prepare("SELECT bytes,path,pool_group FROM files WHERE identity=?").get(identity)!;
          const remaining = this.database.prepare("SELECT path,held FROM leases WHERE identity=?").all(identity);
          let present: string | undefined, unknown = false;
          for (const path of [...remaining.map(value => value.path), file.path]) {
            if (typeof path !== "string") { unknown = true; continue; }
            try {
              const stat = lstatSync(path, { bigint: true });
              if (stat.isSymbolicLink()) { unknown = true; continue; }
              if (stat.isFile() && `${stat.dev}:${stat.ino}` === identity) { present = path; break; }
            } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") unknown = true; }
          }
          if (present) { this.database.prepare("UPDATE files SET path=? WHERE identity=?").run(present, identity); continue; }
          if (remaining.length || unknown) continue; // Other aliases/holders never belong to this cleanup.
          if (this.nativeMediaRetainsIdentity(identity)) continue; // DATA survives even an absent/uncertain old token.
          let physicalGroup = file.pool_group;
          if (physicalGroup === null && this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='spill_volumes'").get())
            physicalGroup = this.database.prepare("SELECT physical_group FROM spill_volumes WHERE device=?").get(identity.split(":")[0]!)?.physical_group ?? null;
          if (physicalGroup !== null) {
            if (!this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='drive_pools'").get()) continue;
            const pools = this.database.prepare("SELECT path,device,inode,backing_path,backing_device,backing_inode FROM drive_pools WHERE physical_group=?").all(physicalGroup!);
            if (!pools.length || pools.some(pool => {
              try {
                for (const [path, device, inode] of [[pool.path, pool.device, pool.inode], [pool.backing_path, pool.backing_device, pool.backing_inode]]) {
                  if (typeof path !== "string") return true;
                  const value = lstatSync(path, { bigint: true });
                  if (!value.isDirectory() || value.isSymbolicLink() || String(value.dev) !== device || String(value.ino) !== inode) return true;
                }
                return false;
              } catch { return true; }
            })) continue; // Unavailable/uncertain physical drives retain the charge.
          }
          this.database.prepare("UPDATE policy SET bytes=bytes-? WHERE key='spill_used'").run(byteCount(Number(file.bytes)));
          this.database.prepare("DELETE FROM files WHERE identity=?").run(identity);
        }
      }
      this.database.prepare("UPDATE repository_agent_installs SET state='retired' WHERE operation_id=? AND state=?")
        .run(state.binding.operationId, state.row!.state!);
      return true;
    });
  }

  /** Bounded operational discovery only. These rows grant neither a result
   * read nor permission to execute/repeat any original pending proposal. */
  hostChatResultPublications(brainId: string, limit = 32): ReadonlyArray<{
    delivery: Readonly<ChatOutputDelivery>; bodyRawSha256: string; bodyBytes: number;
  }> {
    const id = ownerId(brainId);
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > 128) throw new Error("Chat result discovery requires a bounded scalar page.");
    if (!this.database.prepare("SELECT 1 FROM owners WHERE owner=?").get(id)) throw new Error("Chat result discovery requires its saved local brain owner.");
    if (!this.database.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='host_chat_results'").get()) return [];
    const rows = this.database.prepare("SELECT original_request,result_sha,raw_sha,bytes,LENGTH(CAST(target_json AS BLOB)) AS target_bytes FROM host_chat_results WHERE owner=? ORDER BY original_request,result_sha LIMIT ?")
      .all(id, limit);
    return rows.map(row => {
      if (typeof row.original_request !== "string" || typeof row.result_sha !== "string" || typeof row.raw_sha !== "string" ||
          !/^[a-f0-9]{64}$/.test(row.raw_sha) || !Number.isSafeInteger(row.bytes) || Number(row.bytes) < 2 ||
          !Number.isSafeInteger(row.target_bytes) || Number(row.target_bytes) < 2 || Number(row.target_bytes) > 4096)
        throw new Error("Chat result index has a malformed bounded publication identity.");
      const stored = this.database.prepare("SELECT target_json FROM host_chat_results WHERE owner=? AND original_request=? AND result_sha=?")
        .get(id, row.original_request, row.result_sha);
      const delivery = checkedChatOutputDelivery(JSON.parse(String(stored?.target_json)), id);
      if (delivery.originalRequestId !== row.original_request || delivery.resultSha256 !== row.result_sha)
        throw new Error("Chat result index changed its original publication tuple.");
      return Object.freeze({ delivery, bodyRawSha256: row.raw_sha, bodyBytes: Number(row.bytes) });
    });
  }

  /** Main-issued process metadata session, never a model/configuration grant. */
  get inventorySession(): string { return this.session; }

  publishOwnerProcessInventory(input: OwnerProcessInventoryPublication): { session: string; collectionSequence: number } {
    // A fresh numeric frame is needed to RESOLVE pending RAM selections. Do
    // not make metadata-only publication recursively flush those selections
    // using guessed/old RSS before the collector can return its new frame.
    // Existing saved-owner checks below still deny unknown process custody;
    // this transaction grants neither RAM nor runtime admission.
    if (this.closed || this.invalidDeclaration) throw new Error("Managed process inventory requires a valid open main registry.");
    const pid = (value: number): number => {
      if (!Number.isSafeInteger(value) || value < 1 || value > 0x7fffffff) throw new Error("Managed process inventory requires an actual process identity.");
      return value;
    };
    const birth = (value: string): string => {
      if (!validManagedProcessBirth(value)) throw new Error("Managed process inventory needs its OS birth identity.");
      return value;
    };
    if (pid(input.rootPid) !== process.pid) throw new Error("Only this trusted main process can publish its worker inventory.");
    const rootBirth = birth(input.rootBirthToken), sequence = byteCount(input.collectionSequence), sampledAt = byteCount(input.sampledAtMs);
    if (sequence < 1 || !Array.isArray(input.owners) || input.owners.length > 32768) throw new Error("Managed process inventory is invalid or exceeds its metadata allowance.");
    const seenOwners = new Set<string>(), seenPids = new Set<number>();
    const owners = input.owners.map(owner => {
      const id = ownerId(owner.brainId);
      if (seenOwners.has(id) || !Array.isArray(owner.processes)) throw new Error("Managed process inventory repeats an owner.");
      seenOwners.add(id);
      const processes = (owner.processes as readonly { pid: number; birthToken: string }[]).map(row => {
        const processId = pid(row.pid);
        if (processId === process.pid || seenPids.has(processId) || seenPids.size >= 32768) throw new Error("A main/worker process cannot be assigned to two brains.");
        seenPids.add(processId); return { pid: processId, birthToken: birth(row.birthToken) };
      }).sort((a, b) => a.pid - b.pid);
      return { brainId: id, processes };
    }).sort((a, b) => a.brainId.localeCompare(b.brainId));
    const hash = createHash("sha256").update(JSON.stringify({ sampledAtMs: sampledAt, collectionSequence: sequence,
      rootPid: input.rootPid, rootBirthToken: rootBirth, owners })).digest("hex");
    return this.transaction(() => {
      const previous = this.database.prepare("SELECT * FROM managed_process_sessions WHERE session=?").get(this.session);
      if (previous) {
        if (Number(previous.main_pid) !== process.pid || previous.main_birth !== rootBirth) throw new Error("The managed main-process incarnation changed.");
        if (sequence < Number(previous.collection_sequence) || sequence === Number(previous.collection_sequence) && previous.payload_sha256 !== hash)
          throw new Error("Managed process inventory changed or was superseded during collection.");
        if (sequence === Number(previous.collection_sequence)) return { session: this.session, collectionSequence: sequence };
      }
      const known = this.database.prepare("SELECT 1 FROM owners WHERE owner=?");
      for (const owner of owners) if (owner.processes.length && !known.get(owner.brainId)) throw new Error("Managed process inventory requires a saved resource owner for every assigned process.");
      // Single-instance main custody can retire prior-session metadata only;
      // allocation leases, native state and stored files are untouched.
      this.database.prepare("DELETE FROM managed_process_inventory").run();
      this.database.prepare("DELETE FROM managed_process_owners").run();
      this.database.prepare("DELETE FROM managed_process_sessions").run();
      this.database.prepare("INSERT INTO managed_process_sessions VALUES(?,?,?,?,?,?)").run(this.session, process.pid, rootBirth, sequence, sampledAt, hash);
      const ownerInsert = this.database.prepare("INSERT INTO managed_process_owners VALUES(?,?)"), rowInsert = this.database.prepare("INSERT INTO managed_process_inventory VALUES(?,?,?,?)");
      for (const owner of owners) {
        ownerInsert.run(this.session, owner.brainId);
        for (const row of owner.processes) rowInsert.run(this.session, owner.brainId, row.pid, row.birthToken);
      }
      return { session: this.session, collectionSequence: sequence };
    });
  }

  /** Call once at trusted single-instance bootstrap, never on a tab close. */
  beginRuntimeSession(): void {
    this.requireSynchronized();
    this.transaction(() => {
      if (this.runtimeRows().some(row => row.session === this.session)) throw new Error("A live runtime session cannot be reset.");
      this.database.prepare("UPDATE owners SET ram=NULL WHERE owner IN (SELECT owner FROM active_runtime_ram)").run();
      this.database.prepare("DELETE FROM active_runtime_ram").run();
      this.database.prepare("DELETE FROM active_runtime_devices").run();
      this.database.prepare("DELETE FROM mini_regional_projection_grants").run();
      this.database.prepare("DELETE FROM mini_regional_cuda_projection_cohorts").run();
      this.database.prepare("DELETE FROM policy WHERE key IN ('ram','ram-shared-overhead','ram-physical-ceiling')").run();
    });
  }

  async admitRuntime(brainId: string, poolBytes: number, requestedBudgetBytes: number, admission: RuntimeRamAdmission,
    requireCurrent?: () => void, checkpointCarry?: CheckpointAgentRamCarry): Promise<SharedRamSelection> {
    const id = ownerId(brainId), pool = byteCount(poolBytes), maximum = byteCount(requestedBudgetBytes);
    if (this.miniChatDeviceGrants.has(id)) throw new Error("Connected Mini projection Chat retains its original RAM epoch.");
    this.requireCheckpointSelectionAdmission(id, checkpointCarry);
    for (const value of [admission.physicalCeilingBytes, admission.availableRamBytes, admission.minimumAdditionalBytes]) byteCount(value);
    if (!["auto", "manual"].includes(admission.mode)) throw new Error("RAM admission must preserve the reviewed Auto or Manual policy.");
    const minimum = byteCount(admission.minimumBudgetBytes ?? admission.minimumAdditionalBytes), demand = byteCount(admission.demandBytes ?? minimum);
    if (minimum > maximum) throw new Error("The minimum native runtime cannot fit its reviewed RAM ceiling.");
    if (!this.residencyCollector) throw new Error("Independent brain admission awaits a verified managed process residency collector.");
    const observation = await this.residencyCollector();
    if (!observation.verified || !Number.isFinite(observation.sampledAtMs) || Math.abs(Date.now() - observation.sampledAtMs) > 5000)
      throw new Error("Independent brain admission awaits a current verified managed process sample.");
    byteCount(observation.familyResidentBytes);
    for (const [owner, bytes] of Object.entries(observation.ownerResidentBytes)) { ownerId(owner); byteCount(bytes); }
    if (Math.max(0, admission.minimumAdditionalBytes - (observation.ownerResidentBytes[id] ?? 0)) > admission.availableRamBytes)
      throw new Error("This brain is waiting for enough physical runtime headroom; its saved allocation has not been resized.");
    this.requireSynchronized();
    const { selection, row, stage } = this.transaction(() => {
      const rows = this.runtimeRows(), previousOwner = rows.find(row => row.owner === id), previousBytes = this.ramCeiling(), previousDevices = this.deviceRows(id);
      this.selectionEpoch = Math.max(this.selectionEpoch, ...rows.map(row => row.epoch));
      const epoch = ++this.selectionEpoch, next = rows.filter(row => row.owner !== id);
      next.push({ owner: id, budget: maximum, maximum, minimum, demand, mode: admission.mode, epoch, pid: process.pid, session: this.session });
      const allocated = this.allocate(next, observation, admission.physicalCeilingBytes);
      requireCurrent?.(); // Recheck after the actual collector/allocation callbacks, before any grant publication.
      const row = allocated.rows.find(value => value.owner === id)!;
      const stage = this.requireCheckpointSelectionPublication(id, checkpointCarry, pool, previousOwner, row);
      this.upsertOwner(id, pool, maximum); this.publishRuntime(allocated);
      const selection = { epoch, previousBytes, selectedBytes: row.budget, owner: id,
        ...(previousOwner ? { previousOwner } : {}), ...(previousDevices.length ? { previousDevices } : {}) };
      return { selection: stage ? this.freezeCheckpointRuntimeSelection(selection) : selection, row, stage };
    });
    this.issuedRuntimeSelections.set(id, { selection, row: { ...row },
      ...(selection.previousOwner ? { previous: { ...selection.previousOwner } } : {}) });
    if (stage) stage.selection = selection;
    return selection;
  }

  /** Only after native release/worker exit, never because a view was hidden. */
  activeRuntimeEpoch(brainId: string): number | undefined {
    const id = ownerId(brainId);
    try { return this.runtimeRows().find(row => row.owner === id)?.epoch; }
    catch (error) { this.recordError(error); return undefined; }
  }
  releaseActiveRuntime(brainId: string, expectedEpoch?: number): void {
    const id = ownerId(brainId);
    const prior = this.pendingRuntimeReleases.get(id);
    if (!this.pendingRuntimeReleases.has(id) || prior?.epoch !== undefined) this.pendingRuntimeReleases.set(id, { ...(expectedEpoch !== undefined ? { epoch: expectedEpoch } : {}) });
    try { this.flush(); } catch (error) { this.recordError(error); }
  }

  close(): void {
    if (this.closed) return;
    this.database.close();
    this.closed = true;
  }
}
