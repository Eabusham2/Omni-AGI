import { EventEmitter } from "node:events";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { request as httpsRequest } from "node:https";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { chromium } from "@playwright/test";
import { afterEach, describe, expect, it } from "vitest";
import type {
  BrainDocument,
  BrainConfig,
  BrainExportMode,
  BrainSnapshotSummary,
  BrainSummary,
  ChatResult,
  ChatStreamEvent,
  ChatTurnMetadata,
  IngestResult
} from "../src/shared/types";
import { MobileGateway } from "../src/main/mobileGateway";
import type { InstanceResumeAttachment } from "../src/shared/instanceLifecycleApi";
import type { BestWorkSteeringRequest } from "../src/shared/bestWorkSteering";
import type { MobileToolReviewChoice } from "../src/shared/mobileToolReview";
import { UserQuestionService } from "../src/main/userQuestions";
import type { InstanceLifecycleState } from "../src/shared/instanceLifecycle";
import type { WholeBrainInspectionPage, WholeBrainInspectionQuery } from "../src/shared/wholeBrainInspection";
import type { CortexModule, CortexPage } from "../src/shared/cortexInspection";

const temporaryDirectories: string[] = [];
const questionStores: UserQuestionService[] = [];
const MOBILE_GATEWAY_TEST_TIMEOUT_MS = 60_000;
const GIB = 1024 ** 3;

async function fetchStage(
  stage: string,
  input: string,
  init?: RequestInit
): Promise<Response> {
  try {
    return await fetch(input, {
      ...init,
      headers: { connection: "close", ...init?.headers }
    });
  } catch (error) {
    throw new Error(`Mobile gateway ${stage} request failed.`, { cause: error });
  }
}

async function pinnedHttpsJson(
  input: string,
  certificatePem: string,
  method = "GET",
  value?: unknown
): Promise<{ status: number; value: Record<string, unknown> }> {
  const url = new URL(input);
  const body = value === undefined ? undefined : Buffer.from(JSON.stringify(value));
  return new Promise((resolve, reject) => {
    const request = httpsRequest({
      hostname: url.hostname,
      port: url.port,
      path: url.pathname,
      method,
      rejectUnauthorized: true,
      ca: certificatePem,
      headers: body
        ? {
            "content-type": "application/json",
            "content-length": body.length,
            connection: "close"
          }
        : { connection: "close" }
    }, (response) => {
      const chunks: Buffer[] = [];
      response.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
      response.on("end", () => {
        resolve({
          status: response.statusCode ?? 0,
          value: JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>
        });
      });
    });
    request.once("error", reject);
    if (body) request.write(body);
    request.end();
  });
}

function brainDocument(): BrainDocument {
  return {
    schemaVersion: 1,
    releaseFormat: "stable-1.0",
    id: "brain-1",
    name: "Same persistent mind",
    createdAt: "2026-08-23T00:00:00.000Z",
    updatedAt: "2026-08-23T00:00:00.000Z",
    readiness: {
      state: "ready",
      startedAt: "2026-08-23T00:00:00.000Z",
      completedAt: "2026-08-23T00:00:00.000Z"
    },
    lineage: { rootId: "brain-1", generation: 0 },
    config: {} as BrainDocument["config"],
    concepts: {},
    synapses: {},
    ideas: [],
    workingMemory: [],
    liquidState: { values: [], timeConstants: [], lastUpdatedAt: "2026-08-23T00:00:00.000Z" },
    messages: [
      {
        id: "message-existing",
        role: "brain",
        content: "I remember this conversation.",
        createdAt: "2026-08-23T00:00:00.000Z",
        status: "complete"
      }
    ],
    traces: [],
    trainingSources: [],
    counters: { plasticityEvents: 0, inferenceCount: 0, consolidationCycles: 0 }
  };
}

function summary(): BrainSummary {
  return {
    id: "brain-1",
    name: "Same persistent mind",
    preset: "whole-brain",
    runtime: "adaptive-core",
    updatedAt: "2026-08-23T00:00:00.000Z",
    concepts: 0,
  synapses: 0,
  activeMode: true,
  generation: 0
  };
}

class FakeActions extends EventEmitter {
  sent: Array<{ brainId: string; input: string; turnId?: string }> = [];
  cancelled: Array<{ brainId: string; turnId?: string }> = [];
  resultTurnId?: string;
  holdReply?: Promise<void>;
  rejectAdmission = false;
  lastMetadata?: ChatTurnMetadata;
  resolution?: { brainId: string; turnId: string; actionEventId: string; reviewId: string; choice: MobileToolReviewChoice };

  mobileActionReview(brainId: string, turnId: string, actionEventId: string) {
    if (brainId !== "brain-1" || turnId !== "mobile-steer-turn" || !["ask-1", "ask-later"].includes(actionEventId) ||
        this.resolution?.actionEventId === actionEventId) return undefined;
    return { actionEventId, reviewId: "a".repeat(64), toolId: "system.files", action: "read",
      argumentDetails: '{"path":"fixture.txt"}', expiresAt: "2026-12-01T00:00:00.000Z" };
  }

  async resolveMobileActionReview(brainId: string, turnId: string, actionEventId: string, reviewId: string, choice: MobileToolReviewChoice) {
    if (this.mobileActionReview(brainId, turnId, actionEventId)?.reviewId !== reviewId) throw new Error("The review changed.");
    this.resolution = { brainId, turnId, actionEventId, reviewId, choice };
    return "stopped" as const;
  }

  async sendMobileTurn(brainId: string, input: string, signal: AbortSignal, turnId: string, admit: () => Promise<void>,
    _continuation?: InstanceResumeAttachment, metadata?: ChatTurnMetadata) {
    this.lastMetadata = metadata;
    if (!this.rejectAdmission) await admit();
    return this.send(brainId, input, signal, turnId);
  }

  async send(
    brainId: string,
    input: string,
    signal?: AbortSignal,
    turnId?: string
  ): Promise<ChatResult> {
    signal?.throwIfAborted();
    this.sent.push({ brainId, input, turnId });
    this.emit("stream", {
      id: "stream-1",
      brainId,
      turnId: turnId!,
      sequence: 0,
      createdAt: "2026-08-23T00:00:01.000Z",
      type: "chat-token",
      delta: "same brain"
    } satisfies ChatStreamEvent);
    if (turnId === "mobile-steer-turn") {
      const approval = {
        id: "visible-ask", brainId, turnId, sequence: 1, createdAt: new Date().toISOString(), type: "chat-action",
        actionEvent: {
          id: "ask-later", brainId, chatTurnId: turnId, state: "approval-required", createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(), action: { kind: "tool", source: "brain", toolId: "system.files", action: "read", arguments: {} },
          execution: { id: "execution", toolId: "system.files", action: "read", state: "approval-required",
            approvalToken: "private-desktop-token", approvalExpiresAt: new Date(Date.now() + 20_000).toISOString(),
            startedAt: new Date().toISOString() }
        }
      } satisfies ChatStreamEvent;
      this.emit("stream", approval);
      this.emit("stream", { ...approval, id: "studio-ask", sequence: 2, actionEvent: { ...approval.actionEvent,
        id: "ask-studio", execution: { ...approval.actionEvent.execution, output: { kind: "administrator-access" } } }
      } satisfies ChatStreamEvent);
    }
    if (this.rejectAdmission) throw new Error("This chat turn is already active.");
    await this.holdReply;
    const brain = brainDocument();
    const humanMessage = {
      id: "human-1",
      role: "human" as const,
      content: input,
      createdAt: "2026-08-23T00:00:01.000Z",
      status: "complete" as const
    };
    const brainMessage = {
      id: "brain-message-1",
      role: "brain" as const,
      content: "same brain",
      createdAt: "2026-08-23T00:00:02.000Z",
      status: "complete" as const,
      turnId: this.resultTurnId
    };
    return {
      brain,
      humanMessage,
      brainMessage,
      trace: {
        id: "trace-1",
        createdAt: "2026-08-23T00:00:02.000Z",
        input,
        seed: 1,
        runtime: "adaptive-core",
        activatedConcepts: [],
        recalledIdeas: [],
        driveScores: { novelty: 0, coherence: 1, curiosity: 0 },
        steps: [],
        branches: 1,
        selectedBranch: 0,
        note: "test"
      },
      actionEvents: []
    };
  }

  cancel(brainId: string, turnId?: string): number {
    this.cancelled.push({ brainId, turnId });
    return 1;
  }
}

afterEach(async () => {
  for (const store of questionStores.splice(0)) store.close();
  await Promise.all(temporaryDirectories.splice(0).map((directory) =>
    rm(directory, {
      recursive: true,
      force: true,
      maxRetries: 10,
      retryDelay: 50
    })
  ));
}, MOBILE_GATEWAY_TEST_TIMEOUT_MS);

describe("mobile companion gateway", () => {
  it("saves a confirmed companion storage budget without resizing RAM or context", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-companion-storage-"));
    temporaryDirectories.push(root);
    const brain = brainDocument(), bytes = 2_000_000_000;
    brain.config = { ...brain.config, systemRamMode: "manual", systemRamSharePercent: 55, contextWindowTokens: 4096,
      storagePoolMode: "auto", storagePoolBytes: bytes,
      deviceResources: { version: 1, allocations: [], allowStorageSpill: true, autoIncreaseStorage: false,
        storageDirectories: ["/private-cold-drive"] } };
    let reshape = false, writes = 0, pickerRequests = 0, approveDrive = false;
    const gateway = new MobileGateway({ root, list: async () => [summary()], get: async () => structuredClone(brain) }, {
      ingestPaths: async () => [],
      instanceStatus: async () => ({ brainId: brain.id, phase: "unloaded", minimumContextTokens: 8 } as InstanceLifecycleState),
      updateConfig: async (_id, config, guard) => {
        await guard!.assertCurrent();
        const planned = reshape ? { ...config, contextWindowTokens: config.contextWindowTokens - 1 } : config;
        guard?.assertPlanned?.(planned);
        writes++;
        brain.config = planned;
        return structuredClone(brain);
      }
    }, new FakeActions());
    gateway.attachCompanionSpillPicker(async (review, guard) => {
      await guard.assertCurrent();
      expect(review.brainId).toBe(brain.id);
      pickerRequests++;
      return approveDrive ? ["/another-approved-root"] : null;
    });
    try {
      const pairing = await gateway.startPairing({ allowLan: false }), base = `http://127.0.0.1:${pairing.port}`;
      const result = await fetchStage("pair storage fixture", `${base}/v1/pair`, {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ code: pairing.code, deviceName: "Storage fixture" })
      });
      expect(result.status).toBe(201);
      const { token } = await result.json() as { token: string };
      const path = `${base}/v1/brains/${brain.id}/resources`, headers = { authorization: `Bearer ${token}`, "content-type": "application/json" };
      const saved = await (await fetchStage("review storage fixture", path, { headers })).json();
      expect(saved.storage).toEqual({ mode: "auto", bytes, spillEnabled: true, automaticIncrease: false });
      expect(saved.canRequestSpillDrives).toBe(true);
      expect(JSON.stringify(saved)).not.toContain("private-cold-drive");
      const storage = { mode: "manual", bytes: 3_250_000_000, automaticIncrease: true };
      const reviewed = { configSha256: saved.configSha256, confirmed: true, storage };
      const apply = (body: object) => fetchStage("save storage fixture", path, { method: "POST", headers, body: JSON.stringify(body) });
      const driveRequest = { configSha256: saved.configSha256, confirmed: true, requestSpillDrives: true };
      expect((await apply({ ...driveRequest, paths: ["/not-authorized"] })).status).toBe(400);
      expect(pickerRequests).toBe(0);
      expect((await apply(driveRequest)).status).toBe(409);
      expect(writes).toBe(0);
      expect((await apply({ ...reviewed, confirmed: false })).status).toBe(400);
      expect((await apply({ ...reviewed, storage: { ...storage, bytes: 0 } })).status).toBe(400);
      expect((await apply({ ...reviewed, storage: { ...storage, storageDirectories: ["/not-authorized"] } })).status).toBe(400);
      expect((await apply({ ...reviewed, storage: { ...storage, mode: "auto" } })).status).toBe(400);
      reshape = true;
      expect((await apply(reviewed)).status).toBe(409);
      expect(writes).toBe(0);
      reshape = false;
      const savedResponse = await apply(reviewed);
      expect(savedResponse.status).toBe(200);
      const updated = await savedResponse.json();
      expect(updated).toMatchObject({ storage, contextTokens: 4096, mode: "manual", percent: 55 });
      expect(brain.config.deviceResources?.storageDirectories).toEqual(["/private-cold-drive"]);
      expect((await apply(reviewed)).status).toBe(409);
      expect(writes).toBe(1);
      const auto = await apply({ configSha256: updated.configSha256, confirmed: true, storage: { mode: "auto", bytes: storage.bytes } });
      expect(auto.status).toBe(200);
      const savedAuto = await auto.json();
      expect(savedAuto.storage).toMatchObject({ mode: "auto", spillEnabled: true, automaticIncrease: true });
      const off = { configSha256: savedAuto.configSha256, confirmed: true,
        storage: { mode: "auto", bytes: savedAuto.storage.bytes, spillEnabled: false } };
      expect((await apply({ ...off, storage: { ...off.storage, automaticIncrease: true } })).status).toBe(400);
      const paused = await apply(off);
      expect(paused.status).toBe(200);
      const receipt = await paused.json();
      expect(receipt.storage).toMatchObject({ spillEnabled: false, automaticIncrease: false });
      expect(brain.config.deviceResources).toMatchObject({ allowStorageSpill: false, autoIncreaseStorage: false,
        storageDirectories: ["/private-cold-drive"] });
      const resumed = await apply({ ...off, configSha256: receipt.configSha256, storage: { ...off.storage, spillEnabled: true } });
      expect(resumed.status).toBe(200);
      expect((await resumed.json()).storage).toMatchObject({ spillEnabled: true, automaticIncrease: false });
      expect(brain.config.deviceResources?.storageDirectories).toEqual(["/private-cold-drive"]);
      approveDrive = true;
      expect((await apply(driveRequest)).status).toBe(409);
      expect(pickerRequests).toBe(1);
      const latest = await (await fetchStage("refresh storage fixture", path, { headers })).json();
      const added = await apply({ ...driveRequest, configSha256: latest.configSha256 });
      expect(added.status).toBe(200);
      expect(await added.text()).not.toContain("another-approved-root");
      expect(pickerRequests).toBe(2);
      expect(brain.config.deviceResources?.storageDirectories).toEqual(["/private-cold-drive", "/another-approved-root"]);
      expect(brain.config.contextWindowTokens).toBe(4096);
    } finally { await gateway.stop(); }
  });

  it("reviews and saves exact paired Mini region assignments without changing allocations", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-paired-mini-regions-"));
    temporaryDirectories.push(root);
    const brain = brainDocument(), deviceId = "mps:0";
    const gpuIds = ["cuda:GPU-00112233-0123-4567-89ab-fedcba098765", "cuda:GPU-01234567-0123-4567-89ab-fedcba098765"];
    const allocation = { deviceId, enabled: true, mode: "manual" as const, percent: 55, autoIncrease: false };
    brain.config = { ...brain.config, architectureChoice: "mini",
      nativeArchitecture: { formatVersion: 9, regions: [{}, {}] } as BrainDocument["config"]["nativeArchitecture"],
      deviceResources: { version: 1, allocations: [allocation], allowStorageSpill: true, autoIncreaseStorage: false, storageDirectories: ["/private-cold-drive"] } };
    let writes = 0, loaded = false;
    const gateway = new MobileGateway({ root, list: async () => [summary()], get: async () => structuredClone(brain) }, {
      ingestPaths: async () => [],
      updateConfig: async (id, settings, guard) => {
        await guard?.assertCurrent();
        expect(id).toBe(brain.id);
        if (loaded) throw new Error("Unload /private-cold-drive before saving resources.");
        writes++;
        brain.config = settings;
        return structuredClone(brain);
      }
    }, new FakeActions(), undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, async () => ({
      format: "omni-device-resource-topology", version: 1, measuredAt: new Date(0).toISOString(),
      platform: "darwin", architecture: "arm64", measurementRequested: false, neuralModelConstructed: false,
      devices: gpuIds.map((id, ordinal) => ({ id, label: `NVIDIA fixture ${ordinal}`, backend: "cuda" as const, kind: "gpu" as const,
        executionDevice: `cuda:${ordinal}`, memoryGroupId: id, unifiedMemory: false, nativeComputeSupported: false,
        tensorStorageSupported: true, allocatorLimitSupported: true, totalBytes: 1024 ** 3, availableBytes: 1024 ** 3,
        allocatedBytes: 0, reservedBytes: 0 })), warnings: [], links: []
    }));
    try {
      const pairing = await gateway.startPairing({ allowLan: false }), base = `http://127.0.0.1:${pairing.port}`;
      const pair = await fetchStage("pair for Mini region review", `${base}/v1/pair`, {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ code: pairing.code, deviceName: "Region fixture" })
      });
      expect(pair.status).toBe(201);
      const { token } = await pair.json() as { token: string };
      const path = `${base}/v1/brains/${brain.id}/accelerators`;
      const headers = { authorization: `Bearer ${token}`, "content-type": "application/json" };
      const review = await (await fetchStage("review original region preferences", path, { headers })).json();
      expect(review.regionalProjection).toEqual({ regionIds: ["mini-region-0", "mini-region-1"], deviceIds: [deviceId],
        candidateDeviceIds: [deviceId, ...gpuIds], enabled: false, routes: [] });
      expect(JSON.stringify(review)).not.toContain("private-cold-drive");
      const regionalProjection = { enabled: true, routes: [{ regionId: "mini-region-1", deviceId }] };
      const approved = { configSha256: review.configSha256, confirmed: true, regionalProjection };
      const apply = (body: unknown) => fetchStage("confirm Mini regions", path, { method: "POST", headers, body: JSON.stringify(body) });
      expect((await apply({ ...approved, confirmed: false })).status).toBe(400);
      expect((await apply({ ...approved, configSha256: "a".repeat(64) })).status).toBe(409);
      expect((await apply({ ...approved, regionalProjection: { enabled: true, routes: [{ regionId: "mini-region-9", deviceId }] } })).status).toBe(400);
      loaded = true;
      const held = await apply(approved);
      expect(held.status).toBe(409);
      expect(await held.text()).not.toContain("private-cold-drive");
      loaded = false;
      expect(writes).toBe(0);
      const saved = await apply(approved);
      expect(saved.status).toBe(200);
      const receipt = await saved.json();
      expect(receipt.regionalProjection).toMatchObject(regionalProjection);
      expect(writes).toBe(1);
      expect(brain.config.deviceResources).toMatchObject({ allocations: [allocation], storageDirectories: ["/private-cold-drive"],
        regionalExecution: { enabled: true, routes: [{ ...regionalProjection.routes[0], executionMode: "native" }] } });
      expect((await apply(approved)).status).toBe(409);
      const group = { enabled: true, deviceIds: gpuIds, routes: gpuIds.map((deviceId, ordinal) => ({
        deviceId, regionId: `mini-region-${ordinal}`
      })) };
      const switched = await apply({ ...approved, configSha256: receipt.configSha256, regionalProjection: group });
      expect(switched.status).toBe(200);
      expect((await switched.json()).regionalProjection).toMatchObject(group);
      expect(writes).toBe(2);
      expect(brain.config.deviceResources?.storageDirectories).toEqual(["/private-cold-drive"]);
    } finally { await gateway.stop(); }
  });

  it("reads only the requested saved Ultra control row through the paired Brain Map", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-mobile-saved-controls-"));
    temporaryDirectories.push(root);
    const brain = brainDocument();
    brain.config = { ...brain.config, architectureChoice: "ultra" };
    const module: CortexModule = { id: "control-a", module: "router.threshold", field: "control", role: "ultra-neural",
      group: "router", rows: 1, columns: 64, packedColumns: 16, packedBytes: 0, logicalShape: null, logicalParameters: null,
      layout: "neuron-control-codes", shapeEvidence: "actual-ultra-store2-owner", activationObserved: false, activation: null,
      storageKind: "neuron-control", encoding: "signed26-neuron-control", controlFamily: "threshold", circuitRole: "router" };
    let wrongRow = false;
    const gateway = new MobileGateway({ root, list: async () => [summary()], get: async () => structuredClone(brain) }, {
      ingestPaths: async () => [],
      queryWholeBrain: async (id, query): Promise<WholeBrainInspectionPage> => {
        const cortexQuery = query?.cortex;
        const controlRow = cortexQuery?.entity === "elements" && cortexQuery.moduleId === "control-a" && cortexQuery.row === 0;
        const secondPage = query?.cursor === "opaque-second-page";
        const cursor = controlRow && !secondPage ? "opaque-second-page" : null;
        const cortex: CortexPage | null = !cortexQuery ? null : {
          brainId: id, revision: "saved-revision", source: "committed-ultra-store2-cortex", entity: cortexQuery.entity!,
          total: controlRow ? 64 : 1, offset: secondPage ? 32 : 0, returned: 1, hasMore: cursor !== null, nextCursor: cursor,
          selectedModule: controlRow ? module : null, records: controlRow ? [{
            row: wrongRow ? 1 : 0, column: secondPage ? 32 : 0, code: -7, remainder: 123,
            encoding: "signed26-neuron-control", controlFamily: "threshold", circuitRole: "router", activationObserved: false, activation: null
          }] : cortexQuery.entity === "modules" ? [module] : [],
          groups: ["router"], moduleCount: 1, packedBytes: 0, logicalParameters: 0, logicalInventoryComplete: true,
          activity: { observed: false, reason: "Saved inspection" }, integrity: { generationManifestVerified: true,
            selectedTernaryCodesValidated: false, selectedControlCodesValidated: controlRow, wholeRolePayloadScanned: false },
          relationships: { kind: "computational-dependencies-not-semantic-explanation", ideaInputs: [], tokenInputs: [] }
        };
        return { format: "omni-whole-brain-inspection", version: 1, brainId: id,
          snapshot: { brainId: id, metadataSha256: "a".repeat(64), coreGeneration: "saved-core", substrateGeneration: "saved-substrate",
            attentionOverlaySha256: "b".repeat(64), connectedDescriptorSha256: null, connectedGraphStatesSha256: null, catalogSha256: null },
          entity: cortex ? "cortex" : "catalog", scope: { id: "region-a", sourceBrainId: id, nativeRegionPath: [] },
          catalog: { available: true, reason: "", records: 1, shards: 1 }, hasMore: cursor !== null, nextCursor: cursor, cortex, substrate: null,
          records: query?.catalogFacet === "owner" ? [{ kind: "inspection", id: "binding-a", ownerId: "owner-a", moduleId: "control-a",
            role: "ultra-neural", field: "control", sourceKind: "cortical-control", evidence: "actual-ultra-store2-owner" }] : [], anchors: [],
          evidence: { topology: "registered-ownership-and-explicit-regional-bridges", semanticAxisMapping: false,
            tokenNeuronEquivalence: false, liveActivityJoined: false, snapshotConsistent: true, unavailable: [] } };
      }
    }, new FakeActions());
    try {
      const pairing = await gateway.startPairing({ allowLan: false }), base = `http://127.0.0.1:${pairing.port}`;
      const response = await fetchStage("pair for saved controls", `${base}/v1/pair`, {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ code: pairing.code, deviceName: "Saved control fixture" })
      });
      expect(response.status).toBe(201);
      const { token } = await response.json() as { token: string };
      const map = `${base}/v1/brains/${brain.id}/map?regionId=region-a`, headers = { authorization: `Bearer ${token}` };
      const read = (query: string) => fetchStage("saved control Brain Map", `${map}&${query}`, { headers });
      const row = "view=controls&moduleId=control-a&row=0";
      expect((await fetchStage("unpaired control view", `${map}&${row}`)).status).toBe(401);
      const first = await read(row);
      expect(first.status).toBe(200);
      const page = await first.json();
      expect(page).toMatchObject({ view: "controls", regionId: "region-a", available: true, moduleId: "control-a", row: 0, moduleRows: 1,
        records: [{ kind: "control", label: "Row 0 · column 0", detail: expect.stringContaining("Code -7 · remainder 123") }], nextCursor: "opaque-second-page" });
      expect(page).not.toHaveProperty("graph");
      expect(await (await read(`${row}&cursor=opaque-second-page`)).json()).toMatchObject({
        records: [{ kind: "control", label: "Row 0 · column 32" }], nextCursor: null });
      expect(await (await read("view=modules")).json()).toMatchObject({ records: [{ id: "control-a", kind: "control-module" }] });
      expect(await (await read("view=owner&ownerId=owner-a")).json()).toMatchObject({ records: [{ moduleId: "control-a", kind: "control-module" }] });
      expect((await read(`${row}&row=0`)).status).toBe(400);
      expect((await read("view=controls&moduleId=ordinary-weight&row=0")).status).toBe(409);
      wrongRow = true;
      expect((await read(row)).status).toBe(409);
    } finally { await gateway.stop(); }
  });

  it("shows both retained Mini BPW profiles without changing the single-profile label", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-mobile-mini-labels-"));
    temporaryDirectories.push(root);
    const single = brainDocument();
    single.config = { ...single.config, architectureChoice: "mini", nativeArchitecture: {
      formatVersion: 8, runtimeProfile: "native-mini-littlebit-f16-transformer-010-v1"
    } as NonNullable<BrainConfig["nativeArchitecture"]> };
    const mixed = { ...single, id: "brain-mixed", name: "Mixed Mini", config: { architectureChoice: "mini" } as BrainConfig };
    const mixedSummary = { ...summary(), id: mixed.id, name: mixed.name, architectureChoice: "mini" as const,
      miniBpwPresets: ["0.10" as const, "0.55" as const] };
    const gateway = new MobileGateway({ root, list: async () => [summary(), mixedSummary],
      get: async id => { if (id === single.id) return single; if (id === mixed.id) return mixed; throw new Error("Unknown fixture brain"); } },
      { ingestPaths: async () => [] }, new FakeActions());
    try {
      const pairing = await gateway.startPairing({ allowLan: false }), base = `http://127.0.0.1:${pairing.port}`;
      const response = await fetchStage("pairing for Mini labels", `${base}/v1/pair`, {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ code: pairing.code, deviceName: "Mini labels fixture" })
      });
      expect(response.status).toBe(201);
      const { token } = await response.json() as { token: string };
      const brains = await fetchStage("Mini brain labels", `${base}/v1/brains`, { headers: { authorization: `Bearer ${token}` } });
      expect(brains.status).toBe(200);
      expect(await brains.json()).toMatchObject({ brains: [
        { id: single.id, architectureChoice: "mini", architectureLabel: "Mini · 0.10 BPW" },
        { id: mixed.id, architectureChoice: "mini", architectureLabel: expect.stringMatching(/^Mini(?=.*0\.10)(?=.*0\.55)(?=.*BPW)/u) }
      ] });
    } finally { await gateway.stop(); }
  });

  it("advertises only certificate-pinned HTTPS when LAN access is enabled", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-mobile-gateway-tls-"));
    temporaryDirectories.push(root);
    const gateway = new MobileGateway(
      {
        root,
        list: async () => [summary()],
        get: async () => brainDocument()
      },
      { ingestPaths: async () => [] },
      new FakeActions()
    );
    const pairing = await gateway.startPairing({ allowLan: true });
    try {
      expect(pairing.protocolVersion).toBe(2);
      expect(pairing.transportSecurity).toBe("certificate-pinned-tls");
      expect(pairing.certificateSha256).toMatch(/^[a-f0-9]{64}$/u);
      expect(pairing.baseUrls.length).toBeGreaterThan(0);
      expect(pairing.baseUrls.every((url) =>
        url.startsWith("https://") &&
        url.endsWith(`#sha256=${pairing.certificateSha256}`)
      )).toBe(true);
      const identity = JSON.parse(
        await readFile(join(root, "mobile-tls-identity.json"), "utf8")
      ) as { certificatePem: string; certificateSha256: string; privateKeyPem: string };
      expect(identity.certificateSha256).toBe(pairing.certificateSha256);
      expect(JSON.stringify(pairing)).not.toContain(identity.privateKeyPem);
      const base = `https://127.0.0.1:${pairing.port}`;
      const health = await pinnedHttpsJson(
        `${base}/v1/health`,
        identity.certificatePem
      );
      expect(health).toMatchObject({
        status: 200,
        value: {
          protocolVersion: 2,
          transportSecurity: "certificate-pinned-tls",
          certificateSha256: pairing.certificateSha256
        }
      });
      const paired = await pinnedHttpsJson(
        `${base}/v1/pair`,
        identity.certificatePem,
        "POST",
        { code: pairing.code, deviceName: "Pinned phone" }
      );
      expect(paired).toMatchObject({
        status: 201,
        value: {
          certificateSha256: pairing.certificateSha256,
          token: expect.stringMatching(/^[A-Za-z0-9_-]{43}$/u)
        }
      });
      await expect(fetchStage(
        "cleartext LAN downgrade",
        `http://127.0.0.1:${pairing.port}/v1/health`
      )).rejects.toThrow(/request failed/i);
    } finally {
      await gateway.stop();
    }
  }, MOBILE_GATEWAY_TEST_TIMEOUT_MS);

  it("pairs once, uses the existing streamed action path, and persists only a token hash", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-mobile-gateway-"));
    temporaryDirectories.push(root);
    const brain = brainDocument();
    const actions = new FakeActions();
    await mkdir(join(root, "brain-1"));
    const questions = new UserQuestionService({ brainDirectory: id => join(root, id) });
    questionStores.push(questions);
    const question = await questions.request({ brainId: "brain-1", prompt: "Which thread?", mode: "single",
      options: [{ id: "draft", label: "Draft" }, { id: "review", label: "Review" }] });
    brain.config = { ...brain.config, architectureChoice: "mini", nativeArchitecture: {
      formatVersion: 8, runtimeProfile: "native-mini-littlebit-f16-transformer-010-v1"
    } as NonNullable<BrainDocument["config"]["nativeArchitecture"]>, systemRamMode: "auto", systemRamSharePercent: 0,
      contextWindowTokens: 2048, deviceResources: { version: 1, storageDirectories: [], allowStorageSpill: false,
        autoIncreaseStorage: false, allocations: [{ deviceId: "ram:system", enabled: true, mode: "auto", percent: 30, autoIncrease: false }] } };
    const uploaded: Buffer[] = [];
    const staged: Buffer[] = [];
    let diskFreeBytes = 80 * GIB;
    let saved: InstanceResumeAttachment | null = null;
    let inheritedSaved: InstanceResumeAttachment | undefined;
    let filesReviewedForInherited = true;
    let replaceInheritedOnAdmission = false;
    let replaceCompanionProofOnAdmission = false;
    const resumed: InstanceResumeAttachment[] = [];
    const steering: BestWorkSteeringRequest[] = [];
    const pauses: { brainId: string; turnId: string }[] = [];
    const resourceWrites: BrainConfig[] = [];
    let lifecycle: InstanceLifecycleState = { brainId: "brain-1", phase: "unloaded", revision: 3, autoLoad: false,
      learnedRuntimeResident: false, updatedAt: "2026-11-28T00:00:00.000Z", pausedJobIds: [], reconnect: [] };
    const lifecycleCalls: string[] = [];
    const inspectedMaps: WholeBrainInspectionQuery[] = [];
    const snapshots: BrainSnapshotSummary[] = [];
    const restores: string[] = [];
    const exports: { mode: BrainExportMode; includeRawHistory: boolean }[] = [];
    const imports: Buffer[] = [];
    const builds: unknown[] = [];
    const buildMaterials: Buffer[] = [];
    const savedBuildMaterials = new Map<string, { deviceId: string; path: string }>();
    const merges: unknown[] = [];
    const mergeOperations: string[] = [];
    const gateway = new MobileGateway(
      {
        root,
        list: async () => [summary()],
        listSnapshots: async () => snapshots,
        get: async (id) => {
          if (id !== brain.id) throw new Error("not found");
          return structuredClone(brain);
        }
      },
      {
        queryWholeBrain: async (id, query) => {
          inspectedMaps.push(query ?? {});
          if (query?.entity === "cortex") return { brainId: id,
            scope: { id: "region-a", sourceBrainId: id, nativeRegionPath: [] }, nextCursor: null,
            cortex: { entity: "links", selectedModule: { id: "module-a", rows: 8 }, offset: 0,
              records: [{ moduleId: "module-a", sourceAxis: "tensor-column", sourceIndex: 2, targetAxis: "tensor-row",
                targetIndex: query.cortex?.row ?? 0, value: -1, strength: 6, resistance: 4, sharedScale: 0.5,
                effectiveContribution: -3, isRepeatedContact: true, ordinal: 1, physicalRow: 5, physicalColumn: 9, physicalLane: 0,
                originalNativeContactId: "keep-private" }] },
            evidence: { unavailable: [] } } as unknown as WholeBrainInspectionPage;
          if (query?.catalogFacet === "members" || query?.catalogFacet === "owner") return { brainId: id,
            scope: { id: "region-a", sourceBrainId: id, nativeRegionPath: [] },
            catalog: { available: true, reason: "", records: 4, shards: 1 }, nextCursor: null,
            records: query.catalogFacet === "members" ? [
              { kind: "membership", id: "region-a:owner-a", regionId: "region-a", ownerId: "owner-a" }
            ] : [
              { kind: "owner", id: "owner-a", canonicalAlias: "visual.projection", className: "TernaryLinear",
                packedFields: [{ field: "weight", shape: [8, 16] }], nativeOwnerId: "keep-private" },
              { kind: "alias", id: "alias-a", alias: "visual.lookup", ownerId: "owner-a" },
              { kind: "inspection", id: "binding-a", ownerId: "owner-a", moduleId: "module-a", field: "weight", role: "core",
                tensorKey: "keep-private" },
              { kind: "inspection", id: "control-a", ownerId: "owner-a", moduleId: "control-a", field: "control", role: "core" }
            ],
            anchors: [{ kind: "owner", id: "owner-a", canonicalAlias: "visual.projection", className: "TernaryLinear" }]
          } as unknown as WholeBrainInspectionPage;
          return { brainId: id, catalog: { available: true, reason: "", records: 5, shards: 1 },
            scope: { id: "root", sourceBrainId: id, nativeRegionPath: [] },
            records: [
              { kind: "region", id: "region-a", label: "Visual", parentRegionId: "root", regionKind: "registered-role",
                lineage: { brainId: id, nativeConnectedRegionPath: ["keep-private"] }, evidence: "actual-trainable-role-reference" },
              { kind: "region", id: "region-b", label: "Audio", parentRegionId: "region-a", regionKind: "registered-role" },
              { kind: "bridge", id: "bridge-ab", sourceRegionId: "region-a", targetRegionId: "region-b",
                ownerId: "keep-private", exchange: "workspace_exchange" },
              { kind: "bridge", id: "bridge-hidden", sourceRegionId: "region-b", targetRegionId: "hidden-owner",
                ownerId: "keep-private", endpointKind: "owner", exchange: "basic-memory-contact" },
              { kind: "owner", id: "hidden-owner", packedFields: [{ field: "factor", shape: [16] }] }
            ], anchors: [
              { kind: "region", id: "root", label: "Whole brain", parentRegionId: null, regionKind: "whole-brain" },
              { kind: "region", id: "off-page", label: "unreferenced-private", parentRegionId: "root" }
            ], hasMore: false, nextCursor: null,
            evidence: { unavailable: [] } } as unknown as WholeBrainInspectionPage;
        },
        instanceResumePresentation: async () => saved,
        instanceInheritedResumePresentation: async (_id: string, executionId: string) => {
          if (inheritedSaved?.inheritedExecutionId !== executionId) throw new Error("Missing inherited frontier.");
          return inheritedSaved!;
        },
        createRecoveryPoint: async (brainId, label) => {
          const result = { id: "mobile-point", brainId, label, createdAt: "2026-11-28T00:00:00Z",
            checksum: "c".repeat(64), metrics: {} } as BrainSnapshotSummary;
          snapshots.push(result);
          return result;
        },
        restoreRecoveryPoint: async (_brainId, snapshotId) => { restores.push(snapshotId); return brain; },
        pauseInstanceTurn: async (brainId, turnId) => { pauses.push({ brainId, turnId }); return true; },
        instanceStatus: async () => lifecycle,
        updateConfig: async (_brainId, config, guard) => {
          await guard!.assertCurrent();
          resourceWrites.push(config);
          brain.config = config;
          return brain;
        },
        loadInstance: async id => {
          lifecycleCalls.push(`load:${id}`);
          return lifecycle = { ...lifecycle, phase: "loaded", revision: 4, learnedRuntimeResident: true };
        },
        unloadInstance: async id => {
          lifecycleCalls.push(`unload:${id}`);
          return lifecycle = { ...lifecycle, phase: "unloaded", revision: 5, learnedRuntimeResident: false };
        },
        steerBestWork: async request => { steering.push(request); return true; },
        ingestPaths: async (_brainId, paths): Promise<IngestResult[]> => {
          uploaded.push(await readFile(paths[0]!));
          return [{
            brain,
            source: {
              id: "source-mobile",
              name: "phone-photo.jpg",
              kind: "image",
              policy: "pretrain",
              bytes: uploaded[0]!.length,
              learnedIdeas: 1,
              learnedConcepts: 1,
              learnedSynapses: 3,
              importedAt: "2026-08-23T00:00:03.000Z",
              rawTextRetained: false,
              contentHash: "a".repeat(64),
              provenanceUrl: "mobile://pixel-test"
            },
            warnings: []
          }];
        }
      },
      actions,
      () => false,
      async () => ({
        diskTotalBytes: 100 * GIB,
        diskFreeBytes
      }),
      async (attachment, signal, admit) => {
        if (replaceInheritedOnAdmission && inheritedSaved) {
          inheritedSaved = { ...inheritedSaved, frontier: { ...inheritedSaved.frontier, checkpointId: "e".repeat(32) } };
        }
        if (replaceCompanionProofOnAdmission && inheritedSaved)
          inheritedSaved = { ...inheritedSaved, companionResuspensionSha256: "4".repeat(64) };
        return actions.sendMobileTurn(attachment.brainId, attachment.input, signal, attachment.frontier.turnId, async () => {
          await admit();
          resumed.push(attachment);
        });
      },
      questions,
      {
        stagePaths: async (id, _requestId, files) => {
          const bytes = await readFile(files[0]!.path);
          staged.push(bytes);
          return [{ id: "test-attachment", brainId: id, state: "staged",
            displayName: files[0]!.displayName!, kind: "file", bytes: bytes.length,
            contentSha256: createHash("sha256").update(bytes).digest("hex") }] as never;
        },
        remove: async () => true
      },
      { export: async (id, path, mode, _signal, includeRawHistory) => {
        expect(id).toBe("brain-1");
        exports.push({ mode, includeRawHistory });
        await writeFile(path, Buffer.from("synthetic portable fixture\n"), { flag: "wx" });
      }, import: async path => {
        imports.push(await readFile(path));
        return { ...brain, id: "imported-brain", name: "Imported backup" };
      }, build: async request => {
        builds.push(request);
        for (const id of request.selectionIds ?? []) savedBuildMaterials.delete(id);
        return { ...brain, id: "built-brain", name: request.name };
      }, registerBuildMaterial: async (id, deviceId, path) => {
        buildMaterials.push(await readFile(path));
        savedBuildMaterials.set(id, { deviceId, path });
      }, getBuildMaterial: async (id, deviceId) => {
        const material = savedBuildMaterials.get(id);
        return material?.deviceId === deviceId ? { path: material.path, directory: dirname(material.path) } : undefined;
      }, listBuildMaterials: async deviceId => {
        return Promise.all([...savedBuildMaterials].filter(([, item]) => item.deviceId === deviceId)
          .map(async ([id, item]) => ({ id, name: basename(item.path), bytes: (await readFile(item.path)).length })));
      }, discardBuildMaterial: async (id, deviceId) => {
        if (savedBuildMaterials.get(id)?.deviceId !== deviceId) throw new Error("Foreign material.");
        savedBuildMaterials.delete(id);
      },
      merge: async request => {
        merges.push(request);
        return { operationId: "operation", targetBrainId: "merged-brain", state: "complete" } as never;
      }, listMerges: async () => [{ operationId: "paused-operation", targetBrainId: "future-brain", state: "paused", name: "Pending" }] as never,
      controlMerge: async (id, command) => {
        mergeOperations.push(`${id}:${command}`);
        return { operationId: id, targetBrainId: "future-brain", state: "complete" } as never;
      } },
      { prepare: async () => {
        if (!filesReviewedForInherited) throw new Error("The retained files have not been reviewed.");
        return null;
      }, consent: async () => undefined, approve: async () => { throw new Error("No review fixture."); } }
    );

    const pairing = await gateway.startPairing({ allowLan: false });
    expect(pairing.state).toBe("listening");
    expect(pairing.protocolVersion).toBe(2);
    expect(pairing.transportSecurity).toBe("loopback-http");
    expect(pairing.certificateSha256).toBeUndefined();
    expect(pairing.code).toMatch(/^\d{6}$/u);
    expect(pairing.baseUrls).toContain(`http://10.0.2.2:${pairing.port}`);
    const base = `http://127.0.0.1:${pairing.port}`;

    const rejected = await fetchStage("rejected pairing", `${base}/v1/pair`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ code: "000000", deviceName: "wrong" })
    });
    expect(rejected.status).toBe(401);
    expect(await rejected.json()).toMatchObject({ error: expect.any(String) });

    const paired = await fetchStage("pairing", `${base}/v1/pair`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ code: pairing.code, deviceName: "Pixel test" })
    });
    expect(paired.status).toBe(201);
    const pairBody = await paired.json() as {
      token: string;
      device: { id: string; name: string };
    };
    expect(pairBody.device.name).toBe("Pixel test");
    expect(pairBody.token).toMatch(/^[A-Za-z0-9_-]{43}$/u);
    const store = await readFile(join(root, "mobile-pairing.json"), "utf8");
    expect(store).not.toContain(pairBody.token);
    expect(store).toContain("tokenSha256");

    const reused = await fetchStage("one-time-code reuse", `${base}/v1/pair`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ code: pairing.code, deviceName: "second" })
    });
    expect(reused.status).toBe(401);
    expect(await reused.json()).toMatchObject({ error: expect.any(String) });

    const authorization = { authorization: `Bearer ${pairBody.token}` };
    const brains = await fetchStage("brain list", `${base}/v1/brains`, { headers: authorization });
    expect(await brains.json()).toMatchObject({
      brains: [{ id: "brain-1", readiness: "ready", architectureLabel: "Mini · 0.10 BPW" }]
    });
    const lifecycleUrl = `${base}/v1/brains/brain-1/lifecycle`;
    expect(await (await fetchStage("instance state", lifecycleUrl, { headers: authorization })).json())
      .toMatchObject({ phase: "unloaded", revision: 3, learnedRuntimeResident: false });
    const control = (body: object) => fetchStage("lifecycle operation", lifecycleUrl, {
      method: "POST", headers: { ...authorization, "content-type": "application/json" }, body: JSON.stringify(body)
    });
    expect((await control({ revision: 2, operation: "load" })).status).toBe(409);
    expect((await control({ revision: 3, operation: "load", automatic: true })).status).toBe(400);
    expect(lifecycleCalls).toEqual([]);
    expect(await (await control({ revision: 3, operation: "load" })).json()).toMatchObject({ phase: "loaded", revision: 4 });
    expect(await (await control({ revision: 4, operation: "unload" })).json()).toMatchObject({ phase: "unloaded", revision: 5 });
    expect(lifecycleCalls).toEqual(["load:brain-1", "unload:brain-1"]);
    const resourceUrl = `${base}/v1/brains/brain-1/resources`;
    const getResources = async () => (await fetchStage("read RCC", resourceUrl, { headers: authorization })).json();
    const rcc = await getResources();
    expect(rcc).toMatchObject({ mode: "auto", percent: 0, contextTokens: 2048 });
    const setResources = (body: object) => fetchStage("save RCC", resourceUrl, {
      method: "POST", headers: { ...authorization, "content-type": "application/json" }, body: JSON.stringify(body)
    });
    const reviewed = { configSha256: rcc.configSha256, mode: "manual", percent: 55, contextTokens: 4096 };
    expect((await setResources({ ...reviewed, percent: 999 })).status).toBe(400);
    expect((await setResources({ ...reviewed, configSha256: "0".repeat(64) })).status).toBe(409);
    expect(resourceWrites).toEqual([]);
    const savedRcc = await (await setResources(reviewed)).json();
    expect(savedRcc).toMatchObject({ mode: "manual", percent: 55, contextTokens: 4096 });
    expect(resourceWrites).toHaveLength(1);
    expect(resourceWrites[0]?.deviceResources?.allocations).toEqual([{ deviceId: "ram:system", enabled: true, mode: "manual", percent: 55, autoIncrease: false }]);
    expect((await setResources(reviewed)).status).toBe(409);
    const optIn = { ...reviewed, configSha256: savedRcc.configSha256, confirmed: true, ramAutoIncrease: true };
    expect((await setResources({ ...optIn, confirmed: false })).status).toBe(400);
    expect((await setResources({ ...optIn, ramAutoIncrease: "true" })).status).toBe(400);
    expect((await setResources({ ...optIn, configSha256: rcc.configSha256 })).status).toBe(409);
    expect(savedRcc.ramAutoIncrease).toBe(false);
    const increased = await (await setResources(optIn)).json();
    expect(increased).toMatchObject({ mode: "manual", percent: 55, ramAutoIncrease: true });
    expect(resourceWrites.at(-1)?.deviceResources?.allocations).toEqual([
      { deviceId: "ram:system", enabled: true, mode: "manual", percent: 55, autoIncrease: true }
    ]);
    expect((await setResources(optIn)).status).toBe(409);
    const legacy = await (await setResources({ ...reviewed, configSha256: increased.configSha256, contextTokens: 8192 })).json();
    expect(legacy).toMatchObject({ ramAutoIncrease: true, contextTokens: 8192 });
    const disabled = await (await setResources({ ...optIn, configSha256: legacy.configSha256, contextTokens: 8192, ramAutoIncrease: false })).json();
    expect(disabled).toMatchObject({ ramAutoIncrease: false, contextTokens: 8192 });
    expect(resourceWrites).toHaveLength(4);
    const mapUrl = `${base}/v1/brains/brain-1/map?regionId=region-a`;
    const map = await (await fetchStage("brain map", mapUrl, { headers: authorization })).json();
    expect(map).toMatchObject({ available: true, regionId: "root",
      graph: {
        nodes: [{ id: "region-a", label: "Visual" }, { id: "region-b", label: "Audio" }, { id: "root", label: "Whole brain" }],
        edges: [
          { source: "root", target: "region-a", kind: "contains" },
          { source: "region-a", target: "region-b", kind: "contains" },
          { source: "region-a", target: "region-b", kind: "bridge", label: "workspace_exchange" }
        ]
      }
    });
    expect(JSON.stringify(map)).not.toMatch(/keep-private|hidden-owner|packedFields|unreferenced-private/);
    expect(inspectedMaps).toEqual([{ entity: "catalog", catalogFacet: "overview", pageSize: 32, regionId: "region-a" }]);
    const connections = await (await fetchStage("saved connections", `${mapUrl}&view=connections&moduleId=module-a&row=3`,
      { headers: authorization })).json();
    expect(connections).toMatchObject({ view: "connections", moduleId: "module-a", row: 3, moduleRows: 8, available: true,
      records: [{ kind: "connection", label: "Column 2 → row 3", detail: "Sign −1 · strength 6 · resistance 4 · scale 0.5 · contribution -3 · repeated contact 1 · physical row 5 · physical column 9 · lane 0" }],
      graph: { kind: "cortex", nodes: [{ id: "tensor-column:2", label: "Column 2" }, { id: "tensor-row:3", label: "Row 3" }],
        edges: [{ source: "tensor-column:2", target: "tensor-row:3", kind: "contact", recordId: "module-a:3:0" }] }
    });
    expect(JSON.stringify(connections)).not.toContain("keep-private");
    expect(inspectedMaps.at(-1)).toEqual({ entity: "cortex", pageSize: 32, regionId: "region-a",
      cortex: { entity: "links", moduleId: "module-a", row: 3 } });
    expect((await fetchStage("invalid map row", `${mapUrl}&view=connections&moduleId=module-a&row=-1`, { headers: authorization })).status).toBe(400);
    const owners = await (await fetchStage("saved owners", `${mapUrl}&view=owners`, { headers: authorization })).json();
    expect(owners).toMatchObject({ view: "owners", regionId: "region-a", records: [
      { id: "owner-a", label: "visual.projection", kind: "owner", detail: "TernaryLinear" }
    ] });
    const owner = await (await fetchStage("saved owner detail", `${mapUrl}&view=owner&ownerId=owner-a`, { headers: authorization })).json();
    expect(owner).toMatchObject({ ownerId: "owner-a", view: "owner", records: [
      { kind: "owner", id: "owner-a" },
      { kind: "alias", label: "visual.lookup" },
      { kind: "module", id: "binding-a", moduleId: "module-a", detail: "core · weight" }
    ] });
    expect(JSON.stringify(owner)).not.toMatch(/keep-private|packedFields|control-a/);
    expect(inspectedMaps.slice(-2)).toEqual([
      { entity: "catalog", catalogFacet: "members", pageSize: 32, regionId: "region-a" },
      { entity: "catalog", catalogFacet: "owner", ownerId: "owner-a", pageSize: 32, regionId: "region-a" }
    ]);
    expect((await fetchStage("invalid map owner", `${mapUrl}&view=owners&ownerId=owner-a`, { headers: authorization })).status).toBe(400);
    const pointsUrl = `${base}/v1/brains/brain-1/recovery-points`;
    const checkpointCall = (url: string, body: object) => fetchStage("mobile recovery", url, {
      method: "POST", headers: { ...authorization, "content-type": "application/json" }, body: JSON.stringify(body)
    });
    expect(await (await fetchStage("initial points", pointsUrl, { headers: authorization })).json())
      .toMatchObject({ revision: 5, points: [] });
    expect(await (await checkpointCall(pointsUrl, { label: "From phone" })).json())
      .toMatchObject({ point: { id: "mobile-point", label: "From phone", checksum: "c".repeat(64) } });
    const restoreUrl = `${pointsUrl}/mobile-point/restore`;
    expect((await checkpointCall(restoreUrl, { revision: 4, checksum: "c".repeat(64) })).status).toBe(409);
    expect((await checkpointCall(restoreUrl, { revision: 5, checksum: "d".repeat(64) })).status).toBe(409);
    expect(restores).toEqual([]);
    expect(await (await checkpointCall(restoreUrl, { revision: 5, checksum: "c".repeat(64) })).json())
      .toMatchObject({ restored: "mobile-point" });
    expect(restores).toEqual(["mobile-point"]);
    const backupUrl = `${base}/v1/brains/brain-1/export`;
    const backup = (body: object) => fetchStage("export backup", backupUrl, {
      method: "POST", headers: { ...authorization, "content-type": "application/json" }, body: JSON.stringify(body)
    });
    expect((await backup({ mode: "private-archive", confirmed: false })).status).toBe(400);
    expect((await backup({ mode: "external" , confirmed: true })).status).toBe(400);
    expect((await backup({ mode: "referenced", confirmed: true })).status).toBe(400);
    expect((await backup({ mode: "current", confirmed: false, includeRawHistory: false })).status).toBe(400);
    expect((await backup({ mode: "current", confirmed: true, includeRawHistory: false, extra: true })).status).toBe(400);
    for (const includeRawHistory of [null, 0, "false", [], {}]) {
      expect((await backup({ mode: "current", confirmed: true, includeRawHistory })).status).toBe(400);
    }
    expect(exports).toEqual([]);
    for (const mode of ["current", "origin", "private-archive"]) for (const includeRawHistory of [undefined, true, false]) {
      const exported = await backup({ mode, confirmed: true, includeRawHistory });
      expect(exported.status).toBe(200);
      expect(exported.headers.get("x-omni-include-raw-history")).toBe(includeRawHistory === false ? "false" : "true");
      expect(exports.at(-1)).toEqual({ mode, includeRawHistory: includeRawHistory !== false });
      expect(exported.headers.get("content-disposition")).toContain(".omni");
      expect(await exported.text()).toBe("synthetic portable fixture\n");
      await expect.poll(async () => (await readdir(root)).filter(name => name.startsWith(".mobile-export-"))).toEqual([]);
    }
    expect(exports).toHaveLength(9);
    const restoreBackup = (name: string, confirmed: boolean) => fetchStage("import backup", `${base}/v1/brain-import`, {
      method: "POST", headers: { ...authorization, "content-type": "application/octet-stream", "x-omni-filename": name,
        "x-omni-confirm-import": confirmed ? "yes" : "no" }, body: "actual uploaded backup"
    });
    expect((await restoreBackup("backup.omni", false)).status).toBe(400);
    expect((await restoreBackup("backup.zip", true)).status).toBe(400);
    expect(imports).toEqual([]);
    const imported = await restoreBackup("backup.omni", true);
    expect(imported.status).toBe(201);
    expect(await imported.json()).toEqual({ schemaVersion: 1, brainId: "imported-brain", name: "Imported backup" });
    expect(imports).toEqual([Buffer.from("actual uploaded backup")]);
    const create = (body: object) => fetchStage("hosted Build", `${base}/v1/build`, {
      method: "POST", headers: { ...authorization, "content-type": "application/json" }, body: JSON.stringify(body)
    });
    const mobileBuild = { name: "Tiny fixture", architecture: "mini", miniBpw: "0.55", personalized: false, confirmed: true };
    expect((await create({ ...mobileBuild, miniBpw: "0.50" })).status).toBe(400);
    expect((await create({ ...mobileBuild, nativeArchitecture: {} })).status).toBe(400);
    expect((await create({ ...mobileBuild, confirmed: false })).status).toBe(400);
    expect(builds).toEqual([]);
    const built = await create(mobileBuild);
    expect(built.status).toBe(201);
    expect(await built.json()).toEqual({ schemaVersion: 1, brainId: "built-brain", name: "Tiny fixture" });
    expect(builds).toEqual([{ name: "Tiny fixture", architecture: "mini", miniBpw: "0.55", personalized: false }]);
    const stagedBuild = await fetchStage("Build file upload", `${base}/v1/build-material`, {
      method: "POST", headers: { ...authorization, "content-type": "application/octet-stream", "x-omni-filename": "starter.txt" },
      body: "original selected starter bytes"
    });
    expect(stagedBuild.status).toBe(201);
    const { selection } = await stagedBuild.json();
    expect(selection).toMatchObject({ name: "starter.txt", bytes: 31 });
    const pending = await fetchStage("list selected Build files", `${base}/v1/build-material`, { headers: authorization });
    expect(await pending.json()).toEqual({ schemaVersion: 1, selections: [{ id: selection.id, name: "starter.txt", bytes: 31 }] });
    expect(buildMaterials).toEqual([Buffer.from("original selected starter bytes")]);
    expect((await create({ ...mobileBuild, name: "With file", selectionIds: ["foreign-selection"] })).status).toBe(409);
    const fileBuild = await create({ ...mobileBuild, name: "With file", selectionIds: [selection.id] });
    expect(fileBuild.status).toBe(201);
    expect(builds.at(-1)).toMatchObject({ name: "With file", selectionIds: [selection.id] });
    expect((await create({ ...mobileBuild, selectionIds: [selection.id] })).status).toBe(409);
    const mergeOnHost = (body: object) => fetchStage("hosted Merge", `${base}/v1/merge`, {
      method: "POST", headers: { ...authorization, "content-type": "application/json" }, body: JSON.stringify(body)
    });
    const merge = { name: "Joined fixture", parentIds: ["parent-one", "parent-two"], confirmed: true };
    expect((await mergeOnHost({ ...merge, parentIds: ["parent-one", "parent-one"] })).status).toBe(400);
    expect((await mergeOnHost({ ...merge, credentials: "all" })).status).toBe(400);
    expect(merges).toEqual([]);
    const joined = await mergeOnHost(merge);
    expect(await joined.json()).toEqual({ schemaVersion: 1, operationId: "operation", brainId: "merged-brain", state: "complete" });
    expect(merges).toEqual([{ name: "Joined fixture", parentIds: ["parent-one", "parent-two"] }]);
    const operationsUrl = `${base}/v1/merge-operations`;
    expect(await (await fetchStage("list merge operations", operationsUrl, { headers: authorization })).json())
      .toMatchObject({ operations: [{ operationId: "paused-operation", name: "Pending", state: "paused" }] });
    const mergeCommand = (body: object) => fetchStage("control merge", `${operationsUrl}/paused-operation`, {
      method: "POST", headers: { ...authorization, "content-type": "application/json" }, body: JSON.stringify(body)
    });
    expect((await mergeCommand({ command: "unknown", confirmed: true })).status).toBe(400);
    expect((await mergeCommand({ command: "cancel", confirmed: false })).status).toBe(400);
    expect(mergeOperations).toEqual([]);
    expect(await (await mergeCommand({ command: "resume", confirmed: true })).json()).toMatchObject({ state: "complete" });
    expect(mergeOperations).toEqual(["paused-operation:resume"]);
    const questionUrl = `${base}/v1/brains/brain-1/questions`;
    expect(await (await fetchStage("pending questions", questionUrl, { headers: authorization })).json()).toMatchObject({
      questions: [{ id: question.id, prompt: "Which thread?", requestSha256: question.requestSha256 }]
    });
    const respond = (body: object) => fetchStage("answer question", `${questionUrl}/${question.id}/respond`, {
      method: "POST", headers: { ...authorization, "content-type": "application/json" }, body: JSON.stringify(body)
    });
    expect((await respond({ requestSha256: "0".repeat(64), response: { optionIds: ["review"] } })).status).toBe(409);
    expect((await respond({ requestSha256: question.requestSha256, response: { optionIds: ["absent"] } })).status).toBe(409);
    expect(await (await respond({ requestSha256: question.requestSha256, response: { optionIds: ["review"] } })).json())
      .toMatchObject({ status: "answered", questionId: question.id });
    expect((await questions.get("brain-1", question.id)).resolution).toMatchObject({
      response: { optionIds: ["review"] }, authority: "task-choice-only", permissionsGranted: false
    });
    expect((await respond({ requestSha256: question.requestSha256, response: { optionIds: ["draft"] } })).status).toBe(409);
    const history = await fetchStage("history", `${base}/v1/brains/brain-1/messages`, {
      headers: authorization
    });
    expect(await history.json()).toMatchObject({
      messages: [{ content: "I remember this conversation." }]
    });

    const turnId = "mobile-turn-1";
    const chat = await fetchStage("streamed chat", `${base}/v1/brains/brain-1/chat`, {
      method: "POST",
      headers: { ...authorization, "content-type": "application/json" },
      body: JSON.stringify({ input: "Continue our chat", turnId })
    });
    expect(chat.headers.get("content-type")).toContain("application/x-ndjson");
    const frames = (await chat.text()).trim().split("\n").map((line) => JSON.parse(line));
    expect(frames).toEqual(expect.arrayContaining([
      expect.objectContaining({
        type: "stream",
        event: expect.objectContaining({ type: "chat-token", delta: "same brain", turnId })
      }),
      expect.objectContaining({
        type: "result",
        turnId,
        brainMessage: expect.objectContaining({ content: "same brain" })
      })
    ]));
    expect(actions.sent).toEqual([{ brainId: "brain-1", input: "Continue our chat", turnId }]);

    const attachment = await fetchStage("task-only upload", `${base}/v1/brains/brain-1/attachments`, {
      method: "POST", headers: { ...authorization, "content-type": "application/octet-stream", "x-omni-filename": "task.txt" },
      body: "actual task-only bytes"
    });
    expect(attachment.status).toBe(201);
    expect(await attachment.json()).toMatchObject({ attachment: { id: "test-attachment", displayName: "task.txt" } });
    expect(staged).toEqual([Buffer.from("actual task-only bytes")]);
    expect(uploaded).toEqual([]);
    const useAttachment = (ids: string[], attachmentTurn: string) => fetchStage("send with task file", `${base}/v1/brains/brain-1/chat`, {
      method: "POST", headers: { ...authorization, "content-type": "application/json" },
      body: JSON.stringify({ input: "Use this for the task", turnId: attachmentTurn, attachmentIds: ids })
    });
    expect((await useAttachment(["foreign-file"], "foreign-file-turn")).status).toBe(409);
    const bound = await useAttachment(["test-attachment"], "bound-turn");
    const boundFrames = (await bound.text()).trim().split("\n").map((line) => JSON.parse(line));
    expect(boundFrames[0]).toEqual({ type: "attachments-bound", turnId: "bound-turn", attachmentIds: ["test-attachment"] });
    expect(actions.lastMetadata).toMatchObject({ kind: "task", source: "human", attachmentIds: ["test-attachment"] });
    expect((await useAttachment(["test-attachment"], "reused-file-turn")).status).toBe(409);

    actions.resultTurnId = "unrelated-turn";
    const mismatchedTurn = await fetchStage("mismatched chat completion", `${base}/v1/brains/brain-1/chat`, {
      method: "POST",
      headers: { ...authorization, "content-type": "application/json" },
      body: JSON.stringify({ input: "Check correlation", turnId: "mobile-turn-2" })
    });
    const mismatchedFrames = (await mismatchedTurn.text()).trim().split("\n").map((line) => JSON.parse(line));
    expect(mismatchedFrames.at(-1)).toMatchObject({ type: "error", turnId: "mobile-turn-2" });
    expect(mismatchedFrames.some((frame) => frame.type === "result")).toBe(false);
    actions.resultTurnId = undefined;

    const resumeUrl = `${base}/v1/brains/brain-1/resume`;
    const noCheckpoint = await fetchStage("no checkpoint", resumeUrl, { headers: authorization });
    expect(await noCheckpoint.json()).toEqual({ schemaVersion: 1, resume: null });
    const publishedText = "a".repeat(16_383) + "🧠 retained";
    saved = {
      brainId: "brain-1", input: "Continue the saved turn", publishedText, hostAttached: false, priorActions: [],
      frontier: { turnId: "saved-turn", checkpointId: "a".repeat(32), inputSha256: "b".repeat(64), lastStreamSequence: 0,
        sampledTokens: 0, publishedTokens: 0, phase: "native-text-token-boundary", exactSupportedResume: true }
    };
    const checkpoint = await fetchStage("review checkpoint", resumeUrl, { headers: authorization });
    const firstReview = await checkpoint.json();
    expect(firstReview).toMatchObject({ schemaVersion: 1, resume: null, turnReview: {
      page: 1, pageCount: expect.any(Number), disclosure: expect.stringContaining("Continue the saved turn")
    } });
    expect(firstReview.turnReview.pageCount).toBeGreaterThan(1);
    const postResume = (checkpointId: string) => fetchStage("resume checkpoint", resumeUrl, {
      method: "POST", headers: { ...authorization, "content-type": "application/json" },
      body: JSON.stringify({ turnId: "saved-turn", checkpointId })
    });
    const reviewDisclosures: string[] = [];
    const approveCheckpoint = async (initial?: typeof firstReview) => {
      let preview = initial ?? await (await fetchStage("inspect exact saved turn", resumeUrl, { headers: authorization })).json();
      const resumedBefore = resumed.length, sentBefore = actions.sent.length;
      while (preview.turnReview) {
        const page = preview.turnReview;
        reviewDisclosures.push(page.disclosure);
        const body = { reviewId: page.id, pageSha256: page.pageSha256, confirmed: true };
        const confirm = () => fetchStage("confirm exact saved-turn page", `${resumeUrl}/review`, {
          method: "POST", headers: { ...authorization, "content-type": "application/json" }, body: JSON.stringify(body)
        });
        const response = await confirm();
        expect(response.status).toBe(200);
        expect(await response.json()).toEqual({ schemaVersion: 1, status: page.page < page.pageCount ? "more" : "approved" });
        expect(resumed).toHaveLength(resumedBefore);
        expect(actions.sent).toHaveLength(sentBefore);
        expect((await confirm()).status).toBe(409);
        preview = await (await fetchStage("inspect next exact saved-turn page", resumeUrl, { headers: authorization })).json();
        if (page.page < page.pageCount) expect(preview.turnReview.page).toBe(page.page + 1);
      }
      return preview;
    };
    expect((await postResume("a".repeat(32))).status).toBe(409);
    expect(await approveCheckpoint(firstReview)).toEqual({ schemaVersion: 1, resume: { turnId: "saved-turn", checkpointId: "a".repeat(32) } });
    expect(reviewDisclosures.join("")).toContain("🧠 retained");
    expect((await postResume("c".repeat(32))).status).toBe(409);
    saved.hostAttached = true;
    expect((await postResume("a".repeat(32))).status).toBe(409);
    expect(resumed).toEqual([]);
    saved.hostAttached = false;
    const resumedTurn = await postResume("a".repeat(32));
    expect(resumedTurn.headers.get("content-type")).toContain("application/x-ndjson");
    const resumedFrames = (await resumedTurn.text()).trim().split("\n").map((line) => JSON.parse(line));
    expect(resumedFrames.map(frame => frame.type)).toEqual(["resumed-prefix", "resumed-prefix", "stream", "result"]);
    expect(resumedFrames[0]).toMatchObject({ turnId: "saved-turn", reset: true });
    expect(resumedFrames[1]).toMatchObject({ turnId: "saved-turn", reset: false, text: "🧠 retained" });
    expect(resumedFrames[0].text + resumedFrames[1].text).toBe(publishedText);
    expect(resumedFrames.at(-1)).toMatchObject({ type: "result", turnId: "saved-turn" });
    expect(resumed).toEqual([saved]);

    const previousLifecycle = lifecycle;
    const executionId = "d".repeat(64), inheritedTurn = "ancestral-saved-turn", inheritedCheckpoint = "f".repeat(32);
    inheritedSaved = { ...saved, inheritedExecutionId: executionId, publishedText: "Retained public prefix. ",
      frontier: { ...saved.frontier, turnId: inheritedTurn, checkpointId: inheritedCheckpoint } };
    const entry = { id: executionId, turnId: inheritedTurn, parentId: "parent-1", status: "queued" as const,
      backend: "cpu", publishedText: inheritedSaved.publishedText };
    const queue = { format: "omni-connected-execution-queue" as const, pending: 1, rootMutationHeld: true,
      activeExecutionId: null, minimumContextTokens: 1, entries: [entry] };
    const inspectInherited = () => fetchStage("review inherited reply", resumeUrl, { headers: authorization });
    const requestInherited = (body: object) => fetchStage("resume inherited reply", resumeUrl, {
      method: "POST", headers: { ...authorization, "content-type": "application/json" }, body: JSON.stringify(body)
    });
    lifecycle = { ...previousLifecycle, phase: "loaded", learnedRuntimeResident: true,
      resumeCompatibility: { compatible: true }, inheritedExecutions: queue };
    saved = null;
    const exact = { turnId: inheritedTurn, checkpointId: inheritedCheckpoint, executionId };
    expect((await requestInherited(exact)).status).toBe(409);
    expect(await approveCheckpoint()).toEqual({ schemaVersion: 1, resume: exact });
    expect((await requestInherited({ ...exact, executionId: "1".repeat(64) })).status).toBe(409);
    expect((await requestInherited({ turnId: inheritedTurn, checkpointId: inheritedCheckpoint })).status).toBe(409);
    const secondEntry = { ...entry, id: "1".repeat(64), turnId: "other-ancestral-turn", publishedText: "Second retained prefix. " };
    const secondExact = { turnId: secondEntry.turnId, executionId: secondEntry.id, checkpointId: "2".repeat(32) };
    lifecycle.inheritedExecutions = { ...queue, pending: 2, entries: [entry, secondEntry] };
    const multiple = await inspectInherited();
    expect(multiple.status).toBe(200);
    expect(await multiple.json()).toEqual({ schemaVersion: 1, resume: exact });
    expect((await requestInherited(secondExact)).status).toBe(409);
    lifecycle.inheritedExecutions = { ...queue, pending: 2, entries: [{ ...entry, status: "suspended" }, secondEntry] };
    expect((await inspectInherited()).status).toBe(409);
    expect((await requestInherited(secondExact)).status).toBe(409);
    lifecycle.inheritedExecutions = { ...queue, pending: 1, entries: [entry, secondEntry] };
    expect((await inspectInherited()).status).toBe(409);
    lifecycle.inheritedExecutions = { ...queue, entries: [{ ...entry, status: "suspended" }] };
    expect((await inspectInherited()).status).toBe(409);
    lifecycle.inheritedExecutions = queue;
    const originalInherited = inheritedSaved;
    inheritedSaved = { ...originalInherited, priorActions: [{ kind: "tool", source: "brain", toolId: "fixture.external",
      action: "review", arguments: {} }] };
    const historicalActions = await inspectInherited();
    expect(historicalActions.status).toBe(200);
    expect(await historicalActions.json()).toMatchObject({ resume: null,
      turnReview: { disclosure: expect.stringContaining("fixture.external") } });
    expect((await requestInherited(exact)).status).toBe(409);
    inheritedSaved = originalInherited;
    filesReviewedForInherited = false;
    expect((await inspectInherited()).status).toBe(409);
    expect((await requestInherited(exact)).status).toBe(409);
    filesReviewedForInherited = true;
    lifecycle.inheritedExecutions = { ...queue, pending: 2, entries: [entry, secondEntry] };
    const beforeInheritedSend = actions.sent.length;
    replaceInheritedOnAdmission = true;
    const racedInherited = (await (await requestInherited(exact)).text()).trim().split("\n").map(line => JSON.parse(line));
    expect(racedInherited).toEqual([expect.objectContaining({ type: "error", turnId: inheritedTurn })]);
    expect(actions.sent).toHaveLength(beforeInheritedSend);
    replaceInheritedOnAdmission = false;
    const rechecked = { ...exact, checkpointId: "e".repeat(32) };
    expect((await requestInherited(rechecked)).status).toBe(409);
    expect(await approveCheckpoint()).toEqual({ schemaVersion: 1, resume: rechecked });
    const resumedInherited = (await (await requestInherited(rechecked)).text()).trim().split("\n").map(line => JSON.parse(line));
    expect(resumedInherited[0]).toMatchObject({ type: "resumed-prefix", turnId: inheritedTurn, reset: true, text: "Retained public prefix. " });
    expect(resumedInherited.at(-1)).toMatchObject({ type: "result", turnId: inheritedTurn });
    expect(resumed.at(-1)).toBe(inheritedSaved);
    expect(actions.sent).toHaveLength(beforeInheritedSend + 1);
    inheritedSaved = { ...originalInherited, inheritedExecutionId: secondEntry.id, publishedText: secondEntry.publishedText,
      frontier: { ...originalInherited.frontier, turnId: secondExact.turnId, checkpointId: secondExact.checkpointId } };
    lifecycle.inheritedExecutions = { ...queue, entries: [{ ...entry, status: "complete" }, { ...secondEntry, status: "suspended" }] };
    expect((await requestInherited(rechecked)).status).toBe(409);
    expect((await inspectInherited()).status).toBe(409);
    inheritedSaved = { ...inheritedSaved, companionResuspensionSha256: "3".repeat(64) };
    expect(await approveCheckpoint()).toEqual({ schemaVersion: 1, resume: secondExact });
    replaceCompanionProofOnAdmission = true;
    const changedProof = (await (await requestInherited(secondExact)).text()).trim().split("\n").map(line => JSON.parse(line));
    expect(changedProof).toEqual([expect.objectContaining({ type: "error", turnId: secondExact.turnId })]);
    expect(actions.sent).toHaveLength(beforeInheritedSend + 1);
    replaceCompanionProofOnAdmission = false;
    expect(await approveCheckpoint()).toEqual({ schemaVersion: 1, resume: secondExact });
    const nextInherited = (await (await requestInherited(secondExact)).text()).trim().split("\n").map(line => JSON.parse(line));
    expect(nextInherited[0]).toMatchObject({ type: "resumed-prefix", turnId: secondExact.turnId, text: "Second retained prefix. " });
    expect(nextInherited.at(-1)).toMatchObject({ type: "result", turnId: secondExact.turnId });
    expect(actions.sent).toHaveLength(beforeInheritedSend + 2);
    lifecycle = previousLifecycle;

    let releaseReply!: () => void;
    actions.holdReply = new Promise<void>(resolve => { releaseReply = resolve; });
    const steerTurn = "mobile-steer-turn";
    const startSteeringTurn = await fetchStage("active turn for steering", `${base}/v1/brains/brain-1/chat`, {
      method: "POST", headers: { ...authorization, "content-type": "application/json" },
      body: JSON.stringify({ input: "Compare approaches", turnId: steerTurn })
    });
    let warmReplacement: Response | undefined;
    const steer = (direction: object, turn = steerTurn) => fetchStage("steer Best Work",
      `${base}/v1/brains/brain-1/chat/${turn}/steer-best-work`, {
        method: "POST", headers: { ...authorization, "content-type": "application/json" },
        body: JSON.stringify(direction)
      });
    try {
      expect((await steer({ episodeId: "episode-1", text: "Check the units", branchIndex: 17 })).status).toBe(400);
      expect((await steer({ episodeId: "episode-1", text: "Check the units" }, "other-turn")).status).toBe(409);
      expect(await (await steer({ episodeId: "episode-1", text: "Check the units" })).json()).toEqual({ accepted: true });
      expect(await (await steer({ episodeId: "episode-1", text: "Try a second estimate", branchIndex: 3 })).json())
        .toEqual({ accepted: true });
      expect(steering).toEqual([
        { brainId: "brain-1", turnId: steerTurn, episodeId: "episode-1", text: "Check the units" },
        { brainId: "brain-1", turnId: steerTurn, episodeId: "episode-1", text: "Try a second estimate", branchIndex: 3 }
      ]);
      const reviewUrl = `${base}/v1/brains/brain-1/chat/${steerTurn}/tool-review/ask-1`;
      const newPairing = await gateway.startPairing({ allowLan: false });
      const secondDevice = await fetchStage("second pairing", `${base}/v1/pair`, {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ code: newPairing.code, deviceName: "Second test phone" })
      });
      const otherAuthorization = { authorization: `Bearer ${(await secondDevice.json()).token}` };
      expect((await fetchStage("other device preview", reviewUrl, { headers: otherAuthorization })).status).toBe(409);
      const review = await (await fetchStage("owned tool preview", reviewUrl, { headers: authorization })).json();
      expect(review).toMatchObject({ reviewId: "a".repeat(64), argumentDetails: '{"path":"fixture.txt"}' });
      const submitReview = (headers: typeof authorization, body: object) => fetchStage("mobile tool decision", reviewUrl, {
        method: "POST", headers: { ...headers, "content-type": "application/json" }, body: JSON.stringify(body)
      });
      expect((await submitReview(otherAuthorization, { choice: "approve", reviewId: review.reviewId })).status).toBe(409);
      expect((await submitReview(authorization, { choice: "approve", reviewId: review.reviewId, arguments: {} })).status).toBe(400);
      expect((await submitReview(authorization, { choice: "decline", reviewId: "b".repeat(64) })).status).toBe(409);
      expect(actions.resolution).toBeUndefined();
      expect(await (await submitReview(authorization, { choice: "decline", reviewId: review.reviewId })).json()).toEqual({ state: "stopped" });
      expect(actions.resolution).toEqual({ brainId: "brain-1", turnId: steerTurn, actionEventId: "ask-1", reviewId: review.reviewId, choice: "decline" });
      expect((await submitReview(authorization, { choice: "approve", reviewId: review.reviewId })).status).toBe(409);
      const pauseUrl = `${base}/v1/brains/brain-1/chat/${steerTurn}/pause`;
      expect((await fetchStage("wrong device pause", pauseUrl, { method: "POST", headers: otherAuthorization })).status).toBe(409);
      expect(await (await fetchStage("owned pause", pauseUrl, { method: "POST", headers: authorization })).json()).toEqual({ requested: true });
      expect(pauses).toEqual([{ brainId: "brain-1", turnId: steerTurn }]);
      const steerReply = (headers: typeof authorization, predecessor: string) => fetchStage("warm Steer", `${base}/v1/brains/brain-1/chat`, {
        method: "POST", headers: { ...headers, "content-type": "application/json" },
        body: JSON.stringify({ input: "Change direction", turnId: "warm-replacement", replacesTurnId: predecessor })
      });
      expect((await steerReply(otherAuthorization, steerTurn)).status).toBe(409);
      expect((await steerReply(authorization, "inactive-turn")).status).toBe(409);
      warmReplacement = await steerReply(authorization, steerTurn);
      expect(warmReplacement.status).toBe(200);
      expect(actions.lastMetadata).toMatchObject({ kind: "steer", source: "human", replacesTurnId: steerTurn });
    } finally {
      releaseReply();
      const frames = await startSteeringTurn.text();
      expect(frames).toContain("ask-later");
      expect(frames).toContain('"mobileReviewAvailable":true');
      expect(frames).toContain("ask-studio");
      expect(frames).toContain('"mobileReviewAvailable":false');
      expect(frames).not.toContain("administrator-access");
      expect(frames).not.toContain("private-desktop-token");
      if (warmReplacement) await warmReplacement.text();
      actions.holdReply = undefined;
    }
    expect((await steer({ episodeId: "episode-1", text: "Too late" })).status).toBe(409);
    const reviews = await fetchStage("outstanding mobile reviews", `${base}/v1/brains/brain-1/tool-reviews`, { headers: authorization });
    expect(await reviews.json()).toEqual({ schemaVersion: 1, reviews: [{ actionEventId: "ask-later", turnId: steerTurn }] });
    const late = `${base}/v1/brains/brain-1/chat/${steerTurn}/tool-review/ask-later`;
    expect(await (await fetchStage("late review preview", late, { headers: authorization })).json()).toMatchObject({ actionEventId: "ask-later" });
    const lateDecision = await fetchStage("late review decline", late, { method: "POST",
      headers: { ...authorization, "content-type": "application/json" }, body: JSON.stringify({ choice: "decline", reviewId: "a".repeat(64) }) });
    expect(await lateDecision.json()).toEqual({ state: "stopped" });

    actions.rejectAdmission = true;
    const rejectedInvocation = await fetchStage("already active host turn", `${base}/v1/brains/brain-1/chat`, {
      method: "POST", headers: { ...authorization, "content-type": "application/json" },
      body: JSON.stringify({ input: "Do not attach", turnId: "already-active" })
    });
    expect((await rejectedInvocation.text()).trim().split("\n").map((line) => JSON.parse(line))).toEqual([
      { type: "error", turnId: "already-active", cancelled: false, error: "This chat turn is already active." }
    ]);
    actions.rejectAdmission = false;

    const cancelled = await fetchStage("cancellation", `${base}/v1/brains/brain-1/chat/${turnId}/cancel`, {
      method: "POST",
      headers: authorization
    });
    expect(await cancelled.json()).toMatchObject({ cancelled: 1 });
    expect(actions.cancelled).toContainEqual({ brainId: "brain-1", turnId });

    const experience = Buffer.alloc(2 * 1024 * 1024, 0x5a);
    const learned = await fetchStage("experience upload", `${base}/v1/brains/brain-1/experience`, {
      method: "POST",
      headers: {
        ...authorization,
        "content-type": "image/jpeg",
        "x-omni-filename": encodeURIComponent("phone photo.jpg")
      },
      body: experience
    });
    expect(learned.status).toBe(201);
    expect(await learned.json()).toMatchObject({
      fileName: "phone photo.jpg",
      bytes: experience.length,
      results: [{ sourceId: "source-mobile" }]
    });
    expect(uploaded).toHaveLength(1);
    expect(uploaded[0]).toEqual(experience);

    // Exercise physical capacity, without imposing an obsolete fixed reserve.
    diskFreeBytes = 0;
    const pressure = await fetchStage("low-disk experience upload", `${base}/v1/brains/brain-1/experience`, {
      method: "POST",
      headers: {
        ...authorization,
        "content-type": "image/jpeg",
        "x-omni-filename": encodeURIComponent("must-not-stage.jpg")
      },
      body: Buffer.from([0x5a])
    });
    expect(pressure.status).toBe(507);
    expect(await pressure.json()).toMatchObject({
      error: expect.stringMatching(/storage reserve/i)
    });
    expect(uploaded).toHaveLength(1);

    const browserOrigin = await fetchStage("browser-origin rejection", `${base}/v1/brains`, {
      headers: { ...authorization, origin: "https://attacker.example" }
    });
    expect(browserOrigin.status).toBe(403);
    expect(await browserOrigin.json()).toMatchObject({ error: expect.any(String) });

    const revoked = await gateway.revoke(pairBody.device.id);
    expect(revoked.devices.map(device => device.name)).toEqual(["Second test phone"]);
    const afterRevoke = await fetchStage("revoked-token rejection", `${base}/v1/brains`, {
      headers: authorization
    });
    expect(afterRevoke.status).toBe(401);
    expect(await afterRevoke.json()).toMatchObject({ error: expect.any(String) });
    if (process.env.OMNI_BROWSER_TEST_CHROME) {
      const browserPair = await gateway.startPairing({ allowLan: false });
      const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME });
      try {
        const page = await browser.newPage();
        page.setDefaultTimeout(4000);
        await page.goto(`http://127.0.0.1:${browserPair.port}/companion/`);
        await page.getByLabel("One-time code").fill(browserPair.code);
        await page.getByRole("button", { name: "Pair", exact: true }).click();
        await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
        await page.locator("summary").filter({ hasText: "Recovery points and Brain Map" }).click();
        await page.getByRole("button", { name: "Read saved Brain Map", exact: true }).click();
        const open = (label: string) => page.locator("#map-records li").filter({ hasText: label })
          .getByRole("button", { name: "Open", exact: true }).click();
        const graph = page.getByRole("group", { name: "Saved region graph" });
        await expect.poll(() => graph.locator("svg path[marker-end]").count()).toBe(3);
        await graph.getByRole("button", { name: "Visual", exact: true }).click();
        await graph.waitFor({ state: "hidden" });
        await open("visual.projection");
        await page.locator("#map-records").getByText("visual.lookup", { exact: false }).waitFor();
        await open("module-a");
        await page.locator("#map-records").getByText("Column 2 → row 0", { exact: false }).waitFor();
        await page.getByLabel("Stored row", { exact: true }).fill("6");
        await page.getByRole("button", { name: "Go to row", exact: true }).click();
        await page.locator("#map-records").getByText("Column 2 → row 6", { exact: false }).waitFor();
        const contacts = page.getByRole("group", { name: "Saved connection graph" });
        await contacts.getByRole("button", { name: "Column 2", exact: true }).click();
        await contacts.getByRole("status").filter({ hasText: "physical row 5" }).waitFor();
      } finally { await browser.close(); }
    }
    await gateway.stop();
  }, MOBILE_GATEWAY_TEST_TIMEOUT_MS);
});
