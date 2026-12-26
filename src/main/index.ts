import { basename, dirname, extname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { createHash, randomUUID } from "node:crypto";
import { AsyncLocalStorage } from "node:async_hooks";
import { fileURLToPath, pathToFileURL } from "node:url";
import { lstat, realpath, rm, mkdtemp } from "node:fs/promises";
import { existsSync, lstatSync, mkdirSync } from "node:fs";
import {
  app,
  BrowserWindow,
  Menu,
  desktopCapturer,
  dialog,
  nativeTheme,
  ipcMain,
  webContents,
  Notification,
  powerMonitor,
  powerSaveBlocker,
  net,
  protocol,
  safeStorage,
  shell,
  session,
  TouchBar,
  screen
} from "electron";
import { IPC } from "../shared/ipc";
import { UnlearningSourceFenceStore } from "./unlearningSourceFenceStore";
import { PersistentCacheAuthStore } from "./persistentCacheAuthStore";
import { remoteHostRequested, readRemoteHostBootstrap } from "./remoteHostBootstrap";
import { RemoteHostRegistry, RemoteHostProtocolRegistry } from "./remoteHostRegistry";
import { initializeRemoteHosting } from "./remoteHostingMain";
import { consumeInternalChatOutput } from "./chatOutputNonDesktop";
import { BrainRepository, resolveBrainDataRoot, type BrainPluginPortabilityHooks } from "./brainRepository";
import { assertPortableLaunchStillCurrent, readPortableBootstrap } from "./portableBootstrap";
import { DesktopUpdateService } from "./desktopUpdates";
import { inspectSealedPortableRuntimeRecovery, prepareSealedPortableRuntimeUpdate, stagePortableWorkspaceRuntime } from "./desktopUpdatePosix";
import { OfficialMcpCatalog } from "./officialMcpCatalog";
import { findMcpLibrary } from "./mcpLibraryFinder";
import { registerMcpLibraryIpc } from "./mcpLibraryIpc";
import { openM8venDirectory } from "./m8venDirectory";
import { desktopUpdateMode, prepareDesktopUpdateInstall, registerDesktopUpdatesIpc } from "./desktopUpdateIntegration";
import { PortableWorkspaceService } from "./portableWorkspaceService";
import { portableUpdateSavedRoots } from "./portableUpdateSavedRoots";
import { RegionalExecutionService } from "./regionalExecutionService";
import { DecoderExecutionService } from "./decoderExecutionService";
import { CachedDecoderExecutionService } from "./cachedDecoderExecutionService";
import { NativeOperationAutoService } from "./nativeOperationAutoService";
import { OsWorkLeaseService } from "./osWorkLeaseService";
import { retirePortableWorkspaceAuthority } from "./portableWorkspaceAuthority";
import { portableSavedDataReadOwned } from "./portableWorkspaceReadScope";
import { BrainService, RuntimeJobManager, safeFetch, assertSafeRemoteUrl } from "./brainService";
import { EngineSupervisor, packagedEnginePath } from "./engineSupervisor";
import { CudaTorchRuntime, cudaRuntimeCandidate } from "./cudaTorchRuntime";
import { EngineSupervisorPool } from "./engineSupervisorPool";
import { installWorkspaceTabsMenu } from "./workspaceTabsMenu";
import { installStudioBackNavigation } from "./studioBackNavigation";
import { SparseSubstrateTransferService, SparseTransferBoundaryError } from "./sparseSubstrateTransferService";
import { sparseSubstrateRpcError } from "./sparseSubstrateRpcErrors";
import { NativeCandidateToolService, NativeCandidateToolBoundaryError } from "./nativeCandidateToolService";
import { WeightSpaceToolService } from "./weightSpaceToolService";
import { NativeUnlearningService } from "./nativeUnlearningService";
import { NativeUnlearningSources } from "./nativeUnlearningSources";
import { runWeightProgrammingHelper } from "./weightProgrammingHelper";
import { VideoRuntimeProvisioner } from "./videoRuntimeProvisioner";
import { AcceleratorSdkProvisioner, detectedAcceleratorSdkBackends } from "./acceleratorSdkProvisioner";
import {
  initialLearningBuildProgressEvent,
  registerIpcHandlers
} from "./ipc";
import { engineBuildProgressEvent, hostCommittedBuildProgressEvent } from "./buildProgressEvents";
import { ToolExecutor, runProcess } from "./toolExecutor";
import { AgentForkService } from "./agentForkService";
import { ExternalAgentService } from "./externalAgentService";
import { ExternalAgentClient } from "./externalAgentClient";
import { ExternalAgentResourcePool } from "./externalAgentResources";
import { executeExternalAgentCommand, externalAgentToolResult, awaitAgentTask } from "./externalAgentTools";
import { externalAgentExecutionAuthority, externalAgentToolGateway } from "./externalAgentToolGateway";
import { registerExternalAgentsIpc } from "./externalAgentsIpc";
import { CliModelClient, cliModelChildPids } from "./cliModelClient";
import { CompanionAuthentication } from "./companionAuthentication";
import { NativeAgentCoordinator } from "./nativeAgentCoordinator";
import { SideChatService, SideChatUnconfirmedMerge, type SideChatRuntime } from "./sideChatService";
import { createConnectedMiniSideChatReader } from "./connectedMiniSideChat";
import { registerSideChatIpc } from "./sideChatIpc";
import { executeSideRead, sideReadRequest, sideReadTools } from "./sideChatReadTools";
import type { SideChatRetainedTurn } from "../shared/sideChat";
import { NativeAgentMessageRunner } from "./nativeAgentMessageRunner";
import { registerNativeAgentsIpc } from "./nativeAgentsIpc";
import { spawnNativeAgent } from "./nativeAgentSpawner";
import { requireBestWorkDeferredEffect } from "./bestWorkDeferredEffect";
import { isCliModelProvider } from "../shared/cliModels";
import { modelProvider } from "../shared/modelProviders";
import { agentResourceMeasurement } from "./agentResourceMeasurement";
import { assertSavedMiniConnectedRuntimePlanCurrent } from "./miniConnectedRuntimePlan";
import { managedAgentRunner } from "./managedAgentRunner";
import { InheritedPluginToolPolicy } from "./pluginAgentInheritance";
import { nativeAgentToolPreparation, combinedAgentPermissionCeiling, invalidateInheritedAgentTools } from "./nativeAgentToolPreparation";
import { ExternalAdviceAuthorityStore } from "./externalAdviceAuthority";
import { ExternalAdviceClient } from "./externalAdviceClient";
import { BrainStorageOperationManager } from "./brainStorageOperations";
import { saveStudioNativeFork, type StudioNativeForkOrigin } from "./studioNativeFork";
import { ExternalAdviceService } from "./externalAdviceService";
import { APP_MODEL_CONNECTIONS_ID } from "../shared/externalAdvice";
import { agentContextLines, selectRecentAdviceContext } from "./externalAdviceContext";
import { ActionReviewer } from "./actionReviewer";
import { TaskAttachmentService } from "./taskAttachmentService";
import { TaskAttachmentStore } from "./taskAttachmentStore";
import { WebImageService } from "./webImageService";
import { webImagePermissionRevision } from "./webImageReferences";
import { declaredWebImageCapabilityPack } from "./webImageCapabilityPack";
import { declaredRagCapabilityPack } from "./ragCapabilityPack";
import { FileToolService } from "./fileToolService";
import { declaredFileCapabilityPack } from "./fileCapabilityPack";
import { declaredWeightSpaceCapabilityPack, weightLessonFormat } from "./weightSpaceCapabilityPack";
import { TaskContinuationAttachments } from "./taskContinuationAttachments";
import { InheritedTaskFiles, pairedInheritedTaskFileApproval } from "./inheritedTaskFiles";
import { executeAssembly } from "./assemblyRuntime";
import { createClockRuntime } from "./clockRuntime";
import { declaredClockCapabilityPack } from "./clockCapabilityPack";
import { declaredAutomationCapabilityPack } from "./automationCapabilityPack";
import { declaredMapCapabilityPack } from "./mapCapabilityPack";
import { declaredMapBasemapCapabilityPack } from "./mapBasemapCapabilityPack";
import { declaredAssemblyCapabilityPack } from "./assemblyCapabilityPack";
import { declaredEnvironmentCapabilityPack } from "./environmentCapabilityPack";
import { declaredHtmlArtifactCapabilityPack } from "./htmlArtifactCapabilityPack";
import { EnvironmentService } from "./environmentService";
import { ProcessMemoryService } from "./processMemoryService";
import { ProcessMemoryWorkspace } from "./processMemoryWorkspace";
import { admitProcessMemoryExactContext } from "./processMemoryExactContext";
import { PROCESS_MEMORY_WORKSPACE_ACTIONS } from "../shared/processMemoryWorkspace";
import { processMemoryHelperPids, processMemoryLaunch, runProcessMemoryHelper } from "./processMemoryBridge";
import { declaredProcessMemoryCapabilityPack } from "./processMemoryCapabilityPack";
import { ClipboardService } from "./clipboardService";
import { clipboardHostHelperPids, SystemClipboardHostAdapter } from "./clipboardHostBridge";
import { declaredClipboardCapabilityPack } from "./clipboardCapabilityPack";
import type { ClockService } from "./clockService";
import { TriggerWatchService } from "./triggerWatchService";
import { ModelToolService } from "./modelToolService";
import { StudioSettingsService } from "./studioSettingsService";
import { AppSettingsStore } from "./appSettingsStore";
import { registerAppSettingsIpc } from "./appSettingsIpc";
import { registerCommonSettingsOperations } from "./commonSettingsOperations";
import { BrainSettingsBridge } from "./brainSettingsBridge";
import { PluginSettingsBridge, pluginSettingsOperations } from "./pluginSettingsBridge";
import { registerStudioInterfaceOperations } from "./studioInterfaceOperations";
import { ConnectionSettingsBridge } from "./connectionSettingsBridge";
import { ExecutionSettingsBridge } from "./executionSettingsBridge";
import { InstanceVoiceService } from "./voiceService";
import { validateExternalAdviceConfiguration } from "./externalAdviceService";
import { resourceConfigurationHash } from "./resourceConfigurationGuard";
import { declaredModelToolCapabilityPack } from "./modelToolCapabilityPack";
import { SystemAppsService } from "./systemAppsService";
import { triggerSourceAuthority } from "./triggerSourceAuthority";
import { triggerScheduleActionSchemas } from "../shared/triggerToolSchemas";
import { createAutomationRuntime } from "./automationRuntime";
import type { AutomationService } from "./automationService";
import { automationResidentBytes, automationResidencySample } from "./automationResources";
import { createRuntimeResidencyCollector } from "./runtimeResidencyCollector";
import { managedMemoryInventoryLaunch, readManagedMemoryInventory } from "./managedMemoryInventory";
import { ownedHostProcessInventory, ownedHostProcessRevision } from "./ownedHostProcesses";
import { sharedHostMemoryReading, sharedHostTransferMemoryReading, sharedHostDetachedMemoryReading,
  requireSharedHostMemoryHeadroom } from "./sharedHostMemoryAdmission";
import { requireCatalogMemoryHeadroom } from "./catalogMemoryAdmission";
import { idleOutputReceiveForecast } from "./idleOutputReceive";
import { chatOutputReceiveForecast } from "./chatOutputReceive";
import { retryNativeImaginationReceiveRetirements } from "./nativeImaginationReceive";
import { UserQuestionService } from "./userQuestions";
import { UserQuestionDelivery } from "./userQuestionDelivery";
import { LearningCoordinator } from "./learningCoordinator";
import { LocalTeacherService } from "./localTeacherService";
import { declaredLocalTeacherCapabilityPack } from "./localTeacherCapabilityPack";
import { declaredTeacherStatsCapabilityPack } from "./teacherStatsCapabilityPack";
import { readSystemStatsSnapshot } from "./systemStatsService";
import { localTeacherChildPids } from "./localTeacherRunner";
import { checkpointLearningBeforeQuit, neverBornFailedFoundationCanSkipShutdown } from "./learningShutdown";
import { committedNativeLearningTask, factCheckNativeTask, specificLearnNativeTask } from "./learningNativeTask";
import { requireDiskWrite } from "./diskSpace";
import { ChatActionController } from "./chatActionController";
import { SteerDirectionsService } from "./steerDirections";
import { persistChatHostSuspension } from "./chatSuspension";
import { getHeapStatistics } from "node:v8";
import { EvolutionController } from "./evolutionController";
import { IdleCognitionScheduler } from "./idleCognitionScheduler";
import { ActiveModeToolService } from "./activeModeTool";
import { ChatWorkspaceControlService } from "./chatWorkspaceControlService";
import { AdobeDocumentService } from "./adobeDocumentService";
import { CreativeCloudService } from "./creativeCloudService";
import { authorizeCreativeCloudAccount } from "./creativeCloudAuthWindow";
import { registerAdobeDocumentIpc } from "./adobeDocumentIpc";
import { declaredAdobeCapabilityPack } from "./adobeCapabilityPack";
import { IntegrationResources } from "./integrationResources";
import { ModelCatalogService } from "./modelCatalogService";
import { registerModelCatalogIpc } from "./modelCatalogIpc";
import { StarterMaterialsService } from "./starterMaterials";
import { StagedLearningTextService } from "./stagedLearningText";
import { registerStarterMaterialsIpc } from "./starterMaterialsIpc";
import { UserProfileService } from "./userProfileService";
import { LinkedObsidianVaultService } from "./linkedObsidianVault";
import { declaredLinkedVaultCapabilityPack } from "./linkedVaultCapabilityPack";
import { LinkedVaultSync } from "./linkedVaultSync";
import { registerTeachingIpc } from "./teachingIpc";
import { registerUserProfileIpc } from "./userProfileIpc";
import { readObsidianVault } from "./obsidianVaultImport";
import { readAiInterfaceExports } from "./aiInterfaceExportImport";
import { UserProfileResources } from "./userProfileResources";
import { UserProfileAttachmentStore } from "./userProfileAttachments";
import { PersonalizedBuildMaterialService } from "./personalizedBuildMaterial";
import { BrainPersonalizationService } from "./brainPersonalizationService";
import { declaredUserProfileCapabilityPack } from "./userProfileCapabilityPack";
import { declaredLocationCapabilityPack } from "./locationCapabilityPack";
import { LocationService } from "./locationService";
import { LocationHostBridge } from "./locationHostBridge";
import { CalendarService } from "./calendarService";
import { registerCalendarIpc } from "./calendarIpc";
import { authorizeCalendarAccount } from "./calendarAuthLoopback";
import { declaredCalendarCapabilityPack } from "./calendarCapabilityPack";
import { UtilityService } from "./utilityService";
import { declaredUtilityCapabilityPack } from "./utilityCapabilityPack";
import { optionalIntegration } from "./optionalIntegration";
import { AdobeBackendConfiguration } from "./adobeBackendConfiguration";
import { adobeBackendToolServices } from "./adobeBackendToolBridge";
import {
  BackgroundRuntimeController,
  BackgroundRuntimePreferenceStore
} from "./backgroundRuntimeController";
import { ElectronBackgroundTray } from "./electronBackgroundTray";
import { ElectronSourceRuntimeLifecycle } from "./sourceRuntimeLifecycle";
import {
  allowTrustedDisplayMedia,
  allowTrustedStudioLocation,
  allowTrustedStudioMedia
} from "./mediaPermissionPolicy";
import { ResourcePlanner, adaptiveRamReserve, measuredSystemMemory, systemTransferHeadroomBytes } from "./resourcePlanner";
import { DeviceResourceService } from "./deviceResourceService";
import { SpillPoolAuthority } from "./spillPoolAuthority";
import { SharedResourceRegistry, type HostReceiveMemoryReading } from "./sharedResourceRegistry";
import { createNativeComputeMeasurementCollector } from "./nativeComputeMeasurement";
import { BuildResourceSelectionStore } from "./buildResourceSelections";
import { BuildInitializationCoordinator } from "./buildInitializationCoordinator";
import { MobileGateway } from "./mobileGateway";
import { IdeSessionBridge } from "./ideSessionBridge";
import { publishHostDesktopChatResultWithRecovery } from "./chatOutputDesktopSink";
import { SecureSecretStore } from "./secureSecretStore";
import { ApiTeacherTrainingService } from "./teacherTraining";
import { McpClientService } from "./mcpClient";
import { configuredGoogleWorkspaceClient } from "./googleWorkspaceMcp";
import { installMcpUnloadBoundary } from "./mcpLifecycle";
import { McpInteractionService } from "./mcpInteractions";
import { McpAppService } from "./mcpApps";
import { McpRootsService } from "./mcpRoots";
import { McpDiagnosticService } from "./mcpDiagnostics";
import { McpAppArtifactStore } from "./mcpAppArtifacts";
import { McpAppObservationDelivery } from "./mcpAppObservationDelivery";
import { suspendMcpForNativeOwnerRelease } from "./mcpLifecycle";
import { withBrainWrite } from "./brainWriteCoordinator";
import { MCP_APP_SCHEME } from "../shared/mcpApps";
import { MCP_APP_SCHEME_PRIVILEGES, mcpAppFrameOwner, allowMcpAppFrameNavigation, mcpAppRequestHeaders, mcpAppResponseHeaders } from "./mcpAppProxy";
import { requireStudioIpcSender } from "./studioIpcTrust";
import { cpus, freemem, getPriority, setPriority, constants as osConstants } from "node:os";
import { ToolPreferencesStore } from "./toolPreferences";
import { MacTouchBarController } from "./macTouchBar";
import { MapsService } from "./mapsService";
import { MapBasemapService } from "./mapBasemapService";
import { McpTaskStore } from "./mcpTaskStore";
import { PluginCatalog } from "./pluginCatalog";
import { PluginService } from "./pluginService";
import { PluginBackendService } from "./pluginBackendService";
import { registerPluginBackendIpc } from "./pluginBackendIpc";
import { PluginApplicationService } from "./pluginApplicationService";
import { registerPluginApplicationIpc } from "./pluginApplicationIpc";
import { PluginRuntimeService } from "./pluginRuntimeService";
import { PluginRuntimeStreamParser } from "./pluginRuntimeStreamParser";
import { ElectronPluginRuntimeProcessFactory } from "./pluginRuntimeProcess";
import { PluginRuntimeResources } from "./pluginRuntimeResources";
import { pluginRuntimeExternalBridge, publishPluginRuntimeTools, retirePluginRuntimeTools } from "./pluginRuntimeHost";
import { PLUGIN_RUNTIME_SCHEME, PLUGIN_RUNTIME_REQUEST_CHANNEL } from "../shared/pluginRuntime";
import { PLUGIN_PANEL_SCHEME, pluginPanelSecurityHeaders } from "../shared/pluginPanels";
import {
  PLUGIN_PANEL_SCHEME_PRIVILEGES,
  allowPluginPanelFrameNavigation,
  allowPluginPanelRequest,
  isPluginPanelUrl,
  pluginPanelFrameIdentity,
  pluginPanelRequestHeaders,
  pluginPanelResponseHeaders
} from "./pluginPanelProtocol";
import { PLUGIN_INTERACTIVE_PANEL_SCHEME } from "../shared/pluginInteractivePanels";
import {
  PluginInteractivePanelService,
  PLUGIN_INTERACTIVE_PANEL_SCHEME_PRIVILEGES,
  allowPluginInteractivePanelNavigation,
  allowPluginInteractivePanelRequest,
  isPluginInteractivePanelUrl,
  pluginInteractivePanelFrameOwner,
  pluginInteractivePanelRequestHeaders,
  pluginInteractivePanelResponseHeaders
} from "./pluginInteractivePanels";
import { HTML_ARTIFACT_SCHEME } from "../shared/htmlArtifacts";
import {
  HtmlArtifactService,
  HTML_ARTIFACT_SCHEME_PRIVILEGES,
  allowHtmlArtifactNavigation,
  allowHtmlArtifactRequest,
  htmlArtifactFrameOwner,
  htmlArtifactRequestHeaders,
  htmlArtifactResponseHeaders,
  isHtmlArtifactUrl
} from "./htmlArtifactService";
import { MediaArtifactRegistry } from "./mediaArtifactRegistry";
import { ImaginationCaptureService } from "./imaginationCapture";
import { ImaginationAssemblyService } from "./imaginationAssembly";
import { mainImaginationCaptureOrigin } from "./imaginationCaptureOrigin";
import {
  authorizedNativeMediaResponse,
  OMNI_MEDIA_SCHEME,
  OMNI_MEDIA_SCHEME_PRIVILEGES
} from "./mediaProtocol";

// A detached development/packaged window may outlive the terminal that
// launched it. Background diagnostics must not crash the main process when
// that terminal's stdout/stderr pipe closes. Action failures are still kept in
// the app's durable job/trace state; only the broken console sink is ignored.
for (const stream of [process.stdout, process.stderr]) {
  stream?.on("error", (error: NodeJS.ErrnoException) => {
    if (error.code !== "EPIPE") throw error;
  });
}

protocol.registerSchemesAsPrivileged([
  {
    scheme: OMNI_MEDIA_SCHEME,
    privileges: OMNI_MEDIA_SCHEME_PRIVILEGES
  },
  { scheme: MCP_APP_SCHEME, privileges: MCP_APP_SCHEME_PRIVILEGES },
  { scheme: PLUGIN_PANEL_SCHEME, privileges: PLUGIN_PANEL_SCHEME_PRIVILEGES },
  { scheme: PLUGIN_INTERACTIVE_PANEL_SCHEME, privileges: PLUGIN_INTERACTIVE_PANEL_SCHEME_PRIVILEGES },
  { scheme: PLUGIN_RUNTIME_SCHEME, privileges: { standard: true, secure: true, supportFetchAPI: false } },
  { scheme: HTML_ARTIFACT_SCHEME, privileges: HTML_ARTIFACT_SCHEME_PRIVILEGES }
]);

const moduleDirectory = dirname(fileURLToPath(import.meta.url));
const remoteServerRequested = remoteHostRequested();
const remoteHostRegistry = new RemoteHostRegistry();
const remoteHostProtocols = new RemoteHostProtocolRegistry();
if (remoteServerRequested) remoteHostRegistry.install(ipcMain);
let remoteHostingRuntime: Awaited<ReturnType<typeof initializeRemoteHosting>> | undefined;
let externalAgentRuntime: ExternalAgentService | undefined;
let cliModelRuntime: CliModelClient | undefined;
let companionAuthentication: CompanionAuthentication | undefined;
let disposeExternalAgentsIpc: (() => void) | undefined;
let nativeAgentRuntime: NativeAgentCoordinator | undefined;
let sideChatRuntime: SideChatService | undefined;
let disposeSideChatIpc: (() => void) | undefined;
let nativeAgentMessageRuntime: NativeAgentMessageRunner | undefined;
let nativeReplyRecovery: ((receipt: import("../shared/nativeAgents").NativeAgentMessageReceipt) => Promise<void>) | undefined;
let disposeNativeAgentsIpc: (() => void) | undefined;
const nativeSpawnCleanup = new Set<import("./agentForkService").AgentForkLease>();
const nativeRecoveredReplyAcks = new Set<string>();
const installedUserDataRoot = app.getPath("userData");
const portableBootstrapInput = { platform: process.platform, packaged: app.isPackaged,
  executablePath: process.execPath, installedUserDataRoot: process.platform === "win32" && process.env.LOCALAPPDATA
    ? join(resolve(process.env.LOCALAPPDATA), "OmniAGI") : installedUserDataRoot };
const portableBootstrap = readPortableBootstrap(portableBootstrapInput);
if (portableBootstrap) {
  mkdirSync(portableBootstrap.userDataRoot, { recursive: true, mode: 0o700 });
  if (!lstatSync(portableBootstrap.userDataRoot).isDirectory() || lstatSync(portableBootstrap.userDataRoot).isSymbolicLink()) throw new Error("Portable user data must be a real folder, not a link.");
  app.setPath("userData", portableBootstrap.userDataRoot);
  app.setPath("sessionData", portableBootstrap.userDataRoot);
}
const deviceDataRoot = portableBootstrap?.deviceDataRoot ?? installedUserDataRoot;
const developmentRendererUrl = process.env.ELECTRON_RENDERER_URL;
let mainWindow: BrowserWindow | undefined;
let trustedStudioWebContentsId: number | undefined;
let disposeIpc: (() => void) | undefined;
let storageOperationRuntime: BrainStorageOperationManager | undefined;
let disposeAdobeIpc: (() => void) | undefined;
let disposeModelCatalogIpc: (() => void) | undefined;
let disposeStarterMaterialsIpc: (() => void) | undefined;
let disposeUserProfileIpc: (() => void) | undefined;
let disposeAppSettingsIpc: (() => void) | undefined;
let desktopUpdates: DesktopUpdateService | undefined;
let disposeDesktopUpdatesIpc: (() => void) | undefined;
let disposeMcpLibraryIpc: (() => void) | undefined;
let disposeSettingsEvents: (() => void) | undefined;
let disposeTeachingIpc: (() => void) | undefined;
let linkedVaultRuntime: LinkedObsidianVaultService | undefined;
let linkedVaultSyncRuntime: LinkedVaultSync | undefined;
let disposeLocationIpc: (() => void) | undefined;
let disposeCalendarIpc: (() => void) | undefined;
let disposePluginBackendIpc: (() => void) | undefined;
let pluginBackendRuntime: PluginBackendService | undefined;
let pluginApplicationRuntime: PluginApplicationService | undefined;
let disposePluginApplicationIpc: (() => void) | undefined;
let calendarRuntime: CalendarService | undefined;
let locationHostRuntime: LocationHostBridge | undefined;
let locationRuntime: LocationService | undefined;
let adobeDocumentRuntime: AdobeDocumentService | undefined;
let creativeCloudRuntime: CreativeCloudService | undefined;
let modelCatalogRuntime: ModelCatalogService | undefined;
let engine: EngineSupervisor | undefined;
let brainRepository: BrainRepository | undefined;
let brainService: BrainService | undefined;
let runtimeJobs: RuntimeJobManager | undefined;
let agentForkMonitor: ReturnType<typeof setInterval> | undefined;
let sharedResources: SharedResourceRegistry | undefined;
let spillPoolAuthority: SpillPoolAuthority | undefined;
let idleCognition: IdleCognitionScheduler | undefined;
let workspaceControlRuntime: ChatWorkspaceControlService | undefined;
let backgroundRuntime: BackgroundRuntimeController | undefined;
let mobileGateway: MobileGateway | undefined;
let mcpClient: McpClientService | undefined;
let questionService: UserQuestionService | undefined;
let mcpInteractionService: McpInteractionService | undefined;
let mcpAppService: McpAppService | undefined;
let mcpRootsRuntime: McpRootsService | undefined;
let mcpDiagnosticsRuntime: McpDiagnosticService | undefined;
let mcpAppObservationDelivery: McpAppObservationDelivery | undefined;
let pluginService: PluginService | undefined;
let pluginInteractivePanelService: PluginInteractivePanelService | undefined;
let pluginRuntimeService: PluginRuntimeService | undefined;
let htmlArtifactService: HtmlArtifactService | undefined;
let touchBarController: MacTouchBarController | undefined;
let questionDelivery: UserQuestionDelivery | undefined;
let learningCoordinator: LearningCoordinator | undefined;
let localTeacherRuntime: LocalTeacherService | undefined;
let apiTeacherRuntime: ApiTeacherTrainingService | undefined;
let fileToolRuntime: FileToolService | undefined;
let mapBasemapRuntime: MapBasemapService | undefined;
let osWorkRuntime: OsWorkLeaseService | undefined;
let clockRuntime: ClockService | undefined;
let triggerWatchRuntime: TriggerWatchService | undefined;
let automationRuntime: AutomationService | undefined;
let environmentRuntime: EnvironmentService | undefined;
let processMemoryRuntime: ProcessMemoryService | undefined;
let processMemoryWorkspaceRuntime: ProcessMemoryWorkspace | undefined;
let sparseSubstrateRuntime: SparseSubstrateTransferService | undefined;
let nativeCandidateToolRuntime: NativeCandidateToolService | undefined;
let nativeUnlearningRuntime: NativeUnlearningService | undefined;
let portableWorkspaceRuntime: PortableWorkspaceService | undefined;
let clipboardRuntime: ClipboardService | undefined;
let initializationCoordinator: BuildInitializationCoordinator | undefined;
let mediaArtifacts: MediaArtifactRegistry | undefined;
let imaginationCaptureRuntime: ImaginationCaptureService | undefined;
let imaginationAssemblyRuntime: ImaginationAssemblyService | undefined;
let quitAfterCleanup = false;
let quitCleanupInProgress = false;
const pendingImports: string[] = [];

function queuedOmniPaths(argv: string[]): string[] {
  return argv
    .filter(
      (value) =>
        typeof value === "string" &&
        value.length <= 32_000 &&
        isAbsolute(value) &&
        extname(value).toLocaleLowerCase() === ".omni"
    )
    .map((path) => resolve(path))
    .slice(0, 16);
}

async function importQueuedBundles(paths: string[]): Promise<void> {
  if (!brainRepository || !mainWindow) {
    pendingImports.push(...paths);
    return;
  }
  for (const path of [...new Set(paths)]) {
    try {
      const brain = await brainRepository.importBundle(path);
      // Import/open does not grant learned-runtime residency; the workspace
      // presents the explicit Load/Auto-load fit flow.
      setTimeout(() => {
        if (mainWindow && !mainWindow.isDestroyed()) {
          mainWindow.webContents.send(IPC.brain.imported, brain);
        }
      }, 100);
    } catch (error) {
      console.error(`Failed to import ${path}:`, error);
      if (mainWindow && !mainWindow.isDestroyed()) {
        mainWindow.webContents.send(IPC.brain.importFailed, {
          fileName: basename(path),
          message: error instanceof Error
            ? error.message.slice(0, 500)
            : "The Omni brain bundle could not be imported."
        });
      }
    }
  }
}

function rendererOrigin(): string | undefined {
  if (!developmentRendererUrl) return undefined;
  try {
    return new URL(developmentRendererUrl).origin;
  } catch {
    return undefined;
  }
}

function installSecurityPolicy(registry: MediaArtifactRegistry): void {
  const allowedDevelopmentOrigin = rendererOrigin();
  const appRequests = new Map<number, string>();
  session.defaultSession.protocol.handle(MCP_APP_SCHEME, request => mcpAppService?.document(request.url) ?? new Response("Connected app host unavailable.", { status: 410 }));
  session.defaultSession.protocol.handle(PLUGIN_PANEL_SCHEME, request =>
    pluginService?.panelDocument(request.url) ?? new Response("Static plugin panel unavailable.", {
      status: 410,
      headers: pluginPanelSecurityHeaders()
    })
  );
  session.defaultSession.protocol.handle(PLUGIN_INTERACTIVE_PANEL_SCHEME, request =>
    pluginInteractivePanelService?.document(request.url) ?? new Response("Interactive plugin panel unavailable.", {
      status: 410,
      headers: { "Content-Type": "text/plain; charset=utf-8", "Content-Security-Policy": "default-src 'none'", "Cache-Control": "no-store" }
    })
  );
  session.defaultSession.protocol.handle(HTML_ARTIFACT_SCHEME, request =>
    htmlArtifactService?.document(request.url) ?? new Response("HTML artifact host unavailable.", {
      status: 410,
      headers: { "Content-Type": "text/plain; charset=utf-8", "Content-Security-Policy": "default-src 'none'", "Cache-Control": "no-store" }
    })
  );
  session.defaultSession.protocol.handle(OMNI_MEDIA_SCHEME, async (request) => {
    try {
      const artifact = await registry.authorize(request.url);
      if (!artifact) {
        return new Response("Unknown or expired media capability.", {
          status: 404,
          headers: { "Content-Type": "text/plain", "Cache-Control": "no-store" }
        });
      }
      return authorizedNativeMediaResponse(
        request,
        artifact,
        (url, init) => net.fetch(url, init)
      );
    } catch {
      return new Response("Media capability failed integrity verification.", {
        status: 410,
        headers: { "Content-Type": "text/plain", "Cache-Control": "no-store" }
      });
    }
  });
  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback, details) => {
    const mediaTypes = "mediaTypes" in details ? details.mediaTypes ?? [] : [];
    callback(
      allowTrustedStudioLocation({
        trustedWebContentsId: mainWindow?.webContents.id,
        requestingWebContentsId: webContents.id,
        permission, isMainFrame: details.isMainFrame, requestingUrl: details.requestingUrl,
        currentRendererUrl: mainWindow?.webContents.getURL(),
        approvedRequestPending: locationHostRuntime?.hasPendingAccess(webContents.id, webContents.mainFrame) ?? false
      }) || allowTrustedStudioMedia({
        trustedWebContentsId: mainWindow?.webContents.id,
        requestingWebContentsId: webContents.id,
        permission,
        isMainFrame: details.isMainFrame,
        requestingUrl: details.requestingUrl,
        currentRendererUrl: mainWindow?.webContents.getURL(),
        mediaTypes
      })
    );
  });
  session.defaultSession.setPermissionCheckHandler((webContents, permission, _origin, details) =>
    allowTrustedStudioLocation({
      trustedWebContentsId: mainWindow?.webContents.id,
      requestingWebContentsId: webContents?.id,
      permission, isMainFrame: details.isMainFrame, requestingUrl: details.requestingUrl,
      currentRendererUrl: mainWindow?.webContents.getURL(),
      approvedRequestPending: webContents ? locationHostRuntime?.hasPendingAccess(webContents.id, webContents.mainFrame) ?? false : false
    }) || allowTrustedStudioMedia({
      trustedWebContentsId: mainWindow?.webContents.id,
      requestingWebContentsId: webContents?.id,
      permission,
      isMainFrame: details.isMainFrame,
      requestingUrl: details.requestingUrl,
      currentRendererUrl: mainWindow?.webContents.getURL(),
      mediaTypes: details.mediaType ? [details.mediaType] : []
    })
  );
  session.defaultSession.setDisplayMediaRequestHandler(
    async (request, callback) => {
      const trusted = allowTrustedDisplayMedia({
        userGesture: request.userGesture,
        isMainFrame: request.frame?.top === request.frame,
        requestingUrl: request.frame?.url,
        currentRendererUrl: mainWindow?.webContents.getURL()
      });
      if (!trusted || !mainWindow || mainWindow.isDestroyed()) {
        callback({});
        return;
      }
      try {
        const sources = await desktopCapturer.getSources({
          types: ["screen"],
          thumbnailSize: { width: 0, height: 0 },
          fetchWindowIcons: false
        });
        if (sources.length === 0) {
          callback({});
          return;
        }
        const cancelId = sources.length;
        const choice = await dialog.showMessageBox(mainWindow, {
          type: "question",
          title: "Share a display with this brain",
          message: "Choose the display for visible, cancellable Live Perception.",
          detail:
            "Frames are bounded and enter the same neural observation path. Capture stops when you press Stop.",
          buttons: [...sources.map((source) => source.name), "Cancel"],
          defaultId: 0,
          cancelId,
          noLink: true
        });
        const selected = sources[choice.response];
        callback(selected ? { video: selected } : {});
      } catch {
        callback({});
      }
    },
    { useSystemPicker: true }
  );
  session.defaultSession.webRequest.onBeforeRequest((details, callback) => {
    if (isHtmlArtifactUrl(details.url) || htmlArtifactFrameOwner(details.frame)) {
      callback({ cancel: details.webContentsId !== trustedStudioWebContentsId || !allowHtmlArtifactRequest(details) });
      return;
    }
    if (isPluginInteractivePanelUrl(details.url) || pluginInteractivePanelFrameOwner(details.frame)) {
      callback({ cancel: details.webContentsId !== trustedStudioWebContentsId || !allowPluginInteractivePanelRequest(details) });
      return;
    }
    if (isPluginPanelUrl(details.url) || pluginPanelFrameIdentity(details.frame)) {
      callback({ cancel: details.webContentsId !== trustedStudioWebContentsId || !allowPluginPanelRequest(details) });
      return;
    }
    const owner = appRequests.get(details.id) ?? mcpAppFrameOwner(details.frame);
    let targetOwner: string | undefined;
    try { const url = new URL(details.url); if (url.protocol === `${MCP_APP_SCHEME}:`) targetOwner = url.hostname; } catch { /* invalid URL is rejected below */ }
    if (owner || targetOwner) {
      const appOwner = owner ?? targetOwner!; appRequests.set(details.id, appOwner);
      callback({ cancel: !mcpAppService?.allowNetwork(appOwner, details.url, details.resourceType) });
    }
    else callback({});
  });
  session.defaultSession.webRequest.onBeforeSendHeaders((details, callback) => {
    if (isHtmlArtifactUrl(details.url) || htmlArtifactFrameOwner(details.frame)) {
      callback({ cancel: details.webContentsId !== trustedStudioWebContentsId || !allowHtmlArtifactRequest(details),
        requestHeaders: htmlArtifactRequestHeaders(details.requestHeaders) });
      return;
    }
    if (isPluginInteractivePanelUrl(details.url) || pluginInteractivePanelFrameOwner(details.frame)) {
      callback({ cancel: details.webContentsId !== trustedStudioWebContentsId || !allowPluginInteractivePanelRequest(details),
        requestHeaders: pluginInteractivePanelRequestHeaders(details.requestHeaders) });
      return;
    }
    if (isPluginPanelUrl(details.url) || pluginPanelFrameIdentity(details.frame)) {
      callback({ cancel: details.webContentsId !== trustedStudioWebContentsId || !allowPluginPanelRequest(details),
        requestHeaders: pluginPanelRequestHeaders(details.requestHeaders) });
      return;
    }
    const owner = appRequests.get(details.id) ?? mcpAppFrameOwner(details.frame);
    if (!owner && !details.url.startsWith(`${MCP_APP_SCHEME}:`)) { callback({ requestHeaders: details.requestHeaders }); return; }
    callback({ cancel: Boolean(owner && !mcpAppService?.allowNetwork(owner, details.url, details.resourceType)), requestHeaders: mcpAppRequestHeaders(details.requestHeaders) });
  });
  session.defaultSession.webRequest.onCompleted(details => { appRequests.delete(details.id); });
  session.defaultSession.webRequest.onErrorOccurred(details => { appRequests.delete(details.id); });
  session.defaultSession.webRequest.onHeadersReceived((details, callback) => {
    if (isHtmlArtifactUrl(details.url) || htmlArtifactFrameOwner(details.frame)) {
      callback({ responseHeaders: htmlArtifactResponseHeaders(details.responseHeaders ?? {}) });
      return;
    }
    if (isPluginInteractivePanelUrl(details.url) || pluginInteractivePanelFrameOwner(details.frame)) {
      callback({ responseHeaders: pluginInteractivePanelResponseHeaders(details.responseHeaders ?? {}) });
      return;
    }
    if (isPluginPanelUrl(details.url) || pluginPanelFrameIdentity(details.frame)) {
      callback({ responseHeaders: pluginPanelResponseHeaders(details.responseHeaders ?? {}) });
      return;
    }
    if (appRequests.has(details.id) || mcpAppFrameOwner(details.frame) || details.url.startsWith(`${MCP_APP_SCHEME}:`)) {
      // Preserve the main-owned App CSP and never import ambient cookies from
      // an approved external resource into Studio's installation session.
      callback({ responseHeaders: mcpAppResponseHeaders(details.responseHeaders ?? {}) }); return;
    }
    const developmentConnect = allowedDevelopmentOrigin
      ? ` ${allowedDevelopmentOrigin} ws://${new URL(allowedDevelopmentOrigin).host}`
      : "";
    const policy = [
      "default-src 'self'",
      "base-uri 'none'",
      "object-src 'none'",
      `frame-src ${MCP_APP_SCHEME}: ${PLUGIN_PANEL_SCHEME}: ${PLUGIN_INTERACTIVE_PANEL_SCHEME}: ${HTML_ARTIFACT_SCHEME}:`,
      "form-action 'none'",
      allowedDevelopmentOrigin
        ? "script-src 'self' 'unsafe-inline'"
        : "script-src 'self'",
      "style-src 'self' 'unsafe-inline'",
      "img-src 'self' data: blob: omni-media:",
      "media-src 'self' data: blob: omni-media:",
      "font-src 'self' data:",
      allowedDevelopmentOrigin
        ? "worker-src 'self' blob:"
        : "worker-src 'self'",
      `connect-src 'self'${developmentConnect}`
    ].join("; ");
    callback({
      responseHeaders: {
        ...details.responseHeaders,
        "Content-Security-Policy": [policy],
        "X-Content-Type-Options": ["nosniff"],
        "Referrer-Policy": ["no-referrer"],
        "Cross-Origin-Opener-Policy": ["same-origin"]
      }
    });
  });
}

async function reviewManagedBetaBrains(repository: BrainRepository): Promise<void> {
  if (await repository.betaReviewComplete()) return;
  const candidates = await repository.enumerateManagedBetaBrains();
  if (candidates.length === 0) {
    await repository.completeBetaReview("none", []);
    return;
  }
  const visible = candidates.slice(0, 20);
  const directoryList = visible
    .map((candidate) => `• ${candidate.name}\n  ${candidate.path}`)
    .join("\n");
  const hidden =
    candidates.length > visible.length
      ? `\n• …and ${candidates.length - visible.length} more app-managed beta directories.`
      : "";
  const decision = await dialog.showMessageBox({
    type: "warning",
    title: "Stable v1 found incompatible beta brains",
    message: `${candidates.length} app-managed beta brain${candidates.length === 1 ? "" : "s"} cannot be opened by stable v1.`,
    detail:
      "Keep them on disk, or permanently delete only the exact directories shown below. Omni AGI Studio does not search for or delete external .omni files.\n\n" +
      directoryList +
      hidden,
    buttons: ["Keep beta data", "Permanently delete beta data…"],
    defaultId: 0,
    cancelId: 0,
    noLink: true
  });
  if (decision.response !== 1) {
    await repository.completeBetaReview(
      "kept",
      candidates.map((candidate) => candidate.id)
    );
    return;
  }
  const confirmation = await dialog.showMessageBox({
    type: "warning",
    title: "Permanently delete beta brains?",
    message: "This cannot be undone.",
    detail:
      `Delete ${candidates.length} exact app-managed beta director${candidates.length === 1 ? "y" : "ies"} and all neural checkpoints stored inside? External files are not touched.`,
    buttons: ["Cancel", "Delete permanently"],
    defaultId: 0,
    cancelId: 0,
    noLink: true
  });
  if (confirmation.response !== 1) {
    await repository.completeBetaReview(
      "kept",
      candidates.map((candidate) => candidate.id)
    );
    return;
  }
  const deleted = await repository.deleteManagedBetaBrains(
    candidates.map((candidate) => candidate.id),
    true
  );
  await repository.completeBetaReview("deleted", deleted);
}

async function createWindow(): Promise<BrowserWindow> {
  const nativeDark = nativeTheme.shouldUseDarkColors;
  const nativeBackground = nativeDark ? "#08080d" : "#f4f3f0";
  const nativeSymbols = nativeDark ? "#f5f3fa" : "#1d1c23";
  const window = new BrowserWindow({
    width: 1480,
    height: 940,
    // Keep the desktop host usable on compact Windows tablets, split-screen
    // layouts, and mobile-sized development shells. Responsive renderer
    // navigation remains reachable down to this supported floor.
    minWidth: 360,
    minHeight: 480,
    show: false,
    title: "Omni AGI Studio",
    backgroundColor: nativeBackground,
    autoHideMenuBar: true,
    ...(process.platform === "darwin"
      ? {
          titleBarStyle: "hiddenInset" as const,
          trafficLightPosition: { x: 14, y: 15 }
        }
      : process.platform === "win32"
        ? {
          backgroundMaterial: "mica" as const,
          titleBarStyle: "hidden" as const,
          titleBarOverlay: {
            color: nativeBackground,
            symbolColor: nativeSymbols,
            height: 46
          }
        }
        : {}),
    webPreferences: {
      preload: join(moduleDirectory, "../preload/index.cjs"),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
      nodeIntegrationInWorker: false,
      nodeIntegrationInSubFrames: false,
      webSecurity: true,
      allowRunningInsecureContent: false,
      spellcheck: true,
      backgroundThrottling: false,
      safeDialogs: true,
      navigateOnDragDrop: false
    }
  });
  const disposeBackNavigation = installStudioBackNavigation(window);
  window.once("closed", disposeBackNavigation);
  const studioWebContentsId = window.webContents.id;
  if (remoteServerRequested) {
    const send = window.webContents.send.bind(window.webContents);
    window.webContents.send = (channel, ...args) => { remoteHostingRuntime?.gateway?.publish(channel, args); send(channel, ...args); };
  }
  trustedStudioWebContentsId = studioWebContentsId;
  window.on("focus", () => touchBarController?.refresh());
  window.on("blur", () => touchBarController?.refresh());
  window.webContents.on("did-start-navigation", details => {
    if (details.isMainFrame && !details.isSameDocument) {
      touchBarController?.resetOwner();
      locationHostRuntime?.cancelForRenderer(studioWebContentsId);
    }
  });
  window.webContents.once("destroyed", () => locationHostRuntime?.cancelForRenderer(studioWebContentsId));

  window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  window.webContents.on("will-frame-navigate", event => {
    if (event.isMainFrame) return;
    const trustedStudioUrl = developmentRendererUrl ?? pathToFileURL(join(moduleDirectory, "../renderer/index.html")).href;
    if (!allowMcpAppFrameNavigation(event, (owner, url) => mcpAppService?.allowNetwork(owner, url, "subFrame") ?? false) &&
      !allowPluginPanelFrameNavigation(event, trustedStudioUrl) &&
      !allowPluginInteractivePanelNavigation(event, trustedStudioUrl) &&
      !allowHtmlArtifactNavigation(event, trustedStudioUrl)) event.preventDefault();
  });
  window.webContents.on("will-navigate", (event, target) => {
    let allowed = false;
    try {
      allowed = developmentRendererUrl
        ? new URL(target).origin === new URL(developmentRendererUrl).origin
        : new URL(target).href.split("#")[0] === pathToFileURL(join(moduleDirectory, "../renderer/index.html")).href;
    } catch {
      allowed = false;
    }
    if (!allowed) event.preventDefault();
  });
  window.webContents.on("will-attach-webview", (event) => event.preventDefault());
  window.once("ready-to-show", () => { if (!remoteServerRequested) window.show(); });
  window.on("closed", () => {
    touchBarController?.resetOwner();
    if (trustedStudioWebContentsId === studioWebContentsId) trustedStudioWebContentsId = undefined;
    if (mainWindow === window) mainWindow = undefined;
  });

  if (developmentRendererUrl) await window.loadURL(developmentRendererUrl);
  else await window.loadFile(join(moduleDirectory, "../renderer/index.html"));
  return window;
}

async function showOrCreateMainWindow(): Promise<void> {
  if (remoteServerRequested) return;
  if (!mainWindow || mainWindow.isDestroyed()) {
    mainWindow = await createWindow();
  } else {
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.show();
    mainWindow.focus();
  }
  backgroundRuntime?.windowOpened();
}

async function bootstrap(): Promise<void> {
  const remoteServer = await readRemoteHostBootstrap();
  if (remoteServer) remoteHostProtocols.install(session.defaultSession.protocol);
  if (process.platform === "win32") app.setAppUserModelId("ai.omniagi.studio");
  const appPath = app.getAppPath();
  sharedResources = new SharedResourceRegistry(
    join(deviceDataRoot, "shared-resources.sqlite3")
  );
  const registry = sharedResources;
  // Single-instance app ownership permits retiring prior-session declarations,
  // not allocation leases or saved data. Do this before catalog admission can
  // encounter a stale prior-session RAM cap during the first saved-data read.
  registry.beginRuntimeSession();
  const catalogAdmission = async (bytes: number): Promise<void> => {
    registry.requireSynchronized();
    const pids = [...app.getAppMetrics().map(metric => metric.pid), process.pid,
      ...(engine?.managedProcessIds ?? []), ...localTeacherChildPids(), ...cliModelChildPids()];
    const residentBytes = await automationResidentBytes(pids);
    // Re-read after the OS await: a newer smaller budget must govern parsing.
    registry.requireSynchronized();
    requireCatalogMemoryHeadroom(bytes, { residentBytes,
      selectedCeilingBytes: registry.status().globalRamCeilingBytes,
      freeBytes: freemem(), heapAvailableBytes: Math.max(0, getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) });
  };
  const profileAdmission = async (bytes: number): Promise<void> => {
    registry.requireSynchronized();
    const residentBytes = await automationResidentBytes([...app.getAppMetrics().map(metric => metric.pid), process.pid,
      ...(engine?.managedProcessIds ?? []), ...localTeacherChildPids(), ...cliModelChildPids()]);
    registry.requireSynchronized();
    const current = registry.status();
    // About you exists before a first brain/RCC allocation. Do not invent a
    // brain owner or treat an old host-only ceiling as a zero-byte profile cap.
    requireCatalogMemoryHeadroom(bytes, { residentBytes,
      selectedCeilingBytes: current.activeRuntimeBudgets.length ? current.globalRamCeilingBytes : null,
      freeBytes: freemem(), heapAvailableBytes: Math.max(0, getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) });
  };
  const interfaceSettings = new AppSettingsStore(join(deviceDataRoot, "interface-settings.json"), {
    platform: process.platform, admit: bytes => profileAdmission(bytes)
  });
  registry.setRepositoryAgentDataMetadataAdmission(bytes => catalogAdmission(bytes));
  const unlearningSourceFences = new UnlearningSourceFenceStore(join(deviceDataRoot, ".host-policy", "unlearning-source-fences"),
    (_brainId, bytes) => catalogAdmission(bytes));
  const persistentCacheAuth = new PersistentCacheAuthStore(join(deviceDataRoot, ".host-policy", "persistent-cache-auth"),
    (_brainId, bytes) => catalogAdmission(bytes));
  let destinationStoragePlanner: ResourcePlanner | undefined;
  const repository = new BrainRepository(portableBootstrap?.brainRoot ?? resolveBrainDataRoot(app.getPath("userData")), {
    saved: ({ brainId, storagePoolBytes }) => registry.observeSaved(brainId, storagePoolBytes),
    removed: (brainId) => registry.observeRemoved(brainId)
  }, {
    catalogAdmission,
    beforeRemoveBrain: async brainId => {
      // Beta review can run before EngineSupervisor exists. Both paths use
      // this same installation-private authority; neither starts a worker.
      if (engine) await engine.revokePersistentCacheAuthentication(brainId);
      else await persistentCacheAuth.revoke(brainId);
    },
    accountAgentData: async installation => {
      const planner = destinationStoragePlanner;
      if (!planner) throw new Error("Destination file accounting awaits this installation's local storage planner.");
      const preparation = registry.prepareRepositoryAgentData(installation);
      try {
        const settled = await preparation.settleCommitted(); if (settled) return settled;
        await preparation.prepare();
        const envelope = await planner.reviewedStorageEnvelope(preparation);
        return await preparation.adopt(envelope);
      } catch (error) {
        // Exact uncommitted cleanup permits normal fresh-target abort. An
        // uncertain/committed owner remains privately bound to its original
        // installation; a serialized error flag cannot settle that fate.
        try { await preparation.close(); } catch (cleanup) { throw cleanup; }
        throw error;
      }
    },
    beforeRemoveAgentData: intent => registry.authorizeRepositoryAgentDataRemoval(intent),
    retireAgentData: proof => registry.retireRepositoryAgentData(proof),
    ...(portableBootstrap ? { toolPermissionRoot: deviceDataRoot, bootstrapToolPermissions: false, beforeSavedDataAccess: () => {
      if (!portableSavedDataReadOwned() && !portableWorkspaceRuntime?.savedDataReady()) throw new Error("Prepare and verify this portable instance before opening its saved data. Current destination status remains available.");
    } } : {})
  });
  brainRepository = repository;
  repository.setUnlearningSourceFenceStore(unlearningSourceFences);
  await repository.initialize();
  mediaArtifacts = new MediaArtifactRegistry((brainId) =>
    repository.brainDirectory(brainId)
  );
  const imaginationCapture = new ImaginationCaptureService({ brainDirectory: id => repository.brainDirectory(id),
    reserve: async (root, bytes) => { await requireDiskWrite(root, { operationWriteBytes: bytes }); },
    admit: bytes => { if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > Math.min(freemem(), getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) / 8) throw new Error("Capture awaits metadata transfer RAM."); },
    mediaUrl: (id, sha256, mimeType) => mediaArtifacts!.leaseCapture(id, sha256, mimeType) });
  imaginationCaptureRuntime = imaginationCapture;
  mediaArtifacts.setCaptureSink(fragment => imaginationCapture.delivered(fragment));
  installSecurityPolicy(mediaArtifacts);
  if (!portableBootstrap) await reviewManagedBetaBrains(repository);
  // Upgrade old ambiguous defaults once, before workers start. Subsequent
  // independently selected Active flags are preserved by the durable policy.
  if (!portableBootstrap) await repository.migrateIndependentActiveMode();
  // Register inactive saved identities too. The shared limit is MAX(pool),
  // never one independent pool multiplied by the number of instances.
  const savedBrains = portableBootstrap ? [] : await repository.list();
  registry.reconcileSavedOwners(savedBrains.map((summary) => summary.id));
  for (const summary of savedBrains) {
    const saved = await repository.get(summary.id, false);
    registry.observeSaved(saved.id, saved.config.storagePoolBytes);
  }
  registry.requireSynchronized();
  const videoRuntimeCacheRoot = join(deviceDataRoot, "video-runtime");
  const exactMemoryContextRoot = join(deviceDataRoot, "exact-memory-context");
  const acceleratorSdkCacheRoot = join(deviceDataRoot, "accelerator-sdks");
  const acceleratorSdkRoot = existsSync(join(process.resourcesPath, "engine", "worker.py"))
    ? join(process.resourcesPath, "engine") : join(appPath, "engine");
  const acceleratorSdk = new AcceleratorSdkProvisioner({
    engineRoot: acceleratorSdkRoot, cacheRoot: acceleratorSdkCacheRoot, resourcesPath: process.resourcesPath,
    pythonCommands: [process.env.OMNI_PYTHON, process.env.OMNI_AGI_PYTHON, "python3", "python"].filter((command): command is string => Boolean(command)),
    onProgress: progress => engine?.emit("accelerator-sdk-progress", progress)
  });
  const cudaTorch = app.isPackaged && cudaRuntimeCandidate(process.platform, process.arch, process.env)
    ? new CudaTorchRuntime(packagedEnginePath(process.resourcesPath), join(deviceDataRoot, "cuda-torch")) : undefined;
  if (cudaTorch) {
    cudaTorch.setEnabled(await interfaceSettings.accelerationEnabled().catch(() => false));
    const unsubscribe = interfaceSettings.onChanged(snapshot => cudaTorch.setEnabled(snapshot.accelerationEnabled !== false));
    app.once("before-quit", () => { unsubscribe(); cudaTorch.setEnabled(false); });
  }
  engine = new EngineSupervisorPool({
    ...(cudaTorch ? { cudaTorchRoot: () => cudaTorch.forLaunch() } : {}),
    appPath,
    resourcesPath: process.resourcesPath,
    readAccelerationEnabled: () => interfaceSettings.accelerationEnabled(),
    issueMiniCudaTraining: (id, storage) => storage === repository.brainDirectory(id)
      ? registry.issueMiniCudaTrainingGrant(id) : undefined,
    sharedResourceLedgerPath: registry.ledgerPath,
    memoryOwnerSession: registry.inventorySession,
    videoRuntimeCacheRoot,
    exactMemoryContextRoot,
    unlearningSourceFenceRoot: unlearningSourceFences.root,
    persistentCacheAuthRoot: persistentCacheAuth.root,
    persistentCacheAuthAdmission: (_brainId, bytes) => catalogAdmission(bytes),
    acceleratorSdkCacheRoot,
    prepareAcceleratorSdk: (backend, signal) => acceleratorSdk.prepare(backend, signal),
    prepareVideoRuntime: (signal, onProgress) => new VideoRuntimeProvisioner({
      cacheRoot: videoRuntimeCacheRoot,
      onProgress
    }).prepare(signal)
  });
  // Installing public SDK dependencies does not activate a compute backend,
  // create/load a brain, or replace any live CUDA/Metal worker. A per-brain
  // explicit compute choice is applied only through its unloaded launch API;
  // an unambiguous accelerator-only host may choose it on its first launch.
  const sdkCandidates = detectedAcceleratorSdkBackends();
  if (sdkCandidates.length) {
    const setupController = new AbortController();
    const cancelSetup = (): void => setupController.abort(new Error("Studio is closing; background SDK preparation was cancelled."));
    app.once("before-quit", cancelSetup);
    void (async () => {
      for (const candidate of sdkCandidates) {
        if (setupController.signal.aborted) break;
        try { await acceleratorSdk.prepare(candidate, setupController.signal); }
        catch (error) {
          if (!setupController.signal.aborted) engine?.emit("diagnostic", error instanceof Error ? error.message : String(error));
        }
      }
    })().finally(() => app.removeListener("before-quit", cancelSetup));
  }
  let runtimeProcessRevision = 0;
  let managedRuntimeResources: PluginRuntimeResources | undefined;
  const residencyLaunch = managedMemoryInventoryLaunch({ appPath, resourcesPath: process.resourcesPath,
    packagedRequired: app.isPackaged });
  engine.on("worker-started", () => { runtimeProcessRevision++; });
  engine.on("worker-closed", () => { runtimeProcessRevision++; });
  const runtimeOwnerInventory = (extraBrainId?: string, extraProcessIds: readonly number[] = []) => {
    const owners = new Map<string, Set<number>>();
    for (const id of engine?.ownedBrainIds() ?? []) owners.set(id, new Set(engine!.ownedManagedProcessIds(id)));
    for (const row of managedRuntimeResources?.ownedProcessInventory() ?? []) {
      const pids = owners.get(row.brainId) ?? new Set<number>(); for (const pid of row.processIds) pids.add(pid); owners.set(row.brainId, pids);
    }
    for (const row of ownedHostProcessInventory()) {
      const pids = owners.get(row.brainId) ?? new Set<number>(); for (const pid of row.processIds) pids.add(pid); owners.set(row.brainId, pids);
    }
    if (extraBrainId) {
      const pids = owners.get(extraBrainId) ?? new Set<number>(); for (const pid of extraProcessIds) pids.add(pid); owners.set(extraBrainId, pids);
    }
    return [...owners].map(([brainId, processIds]) => ({ brainId, processIds: [...processIds] }));
  };
  const makeRuntimeResidency = (extraBrainId?: string, extraProcessIds: readonly number[] = []) => {
    const collect = createRuntimeResidencyCollector({
    owners: () => runtimeOwnerInventory(extraBrainId, extraProcessIds),
    familyProcessIds: () => [...app.getAppMetrics().map(metric => metric.pid), process.pid,
      ...(engine?.managedProcessIds ?? []), ...localTeacherChildPids(), ...cliModelChildPids(), ...clipboardHostHelperPids(), ...processMemoryHelperPids(), ...extraProcessIds],
    revision: () => runtimeProcessRevision + ownedHostProcessRevision() + (managedRuntimeResources?.ownedProcessRevision ?? 0),
    read: ids => readManagedMemoryInventory(residencyLaunch, ids),
    publishOwnerProcessInventory: inventory => registry.publishOwnerProcessInventory(inventory)
    });
    return () => registry.withProcessInventoryMeasurement(collect,
      runtimeOwnerInventory(extraBrainId, extraProcessIds).map(value => value.brainId));
  };
  const runtimeResidency = makeRuntimeResidency();
  registry.setRuntimeResidencyCollector(runtimeResidency);
  engine.on("diagnostic", (diagnostic: unknown) => {
    console.error("Neural worker diagnostic:", String(diagnostic));
  });
  const osWork = new OsWorkLeaseService({
    platform: process.platform,
    startPowerSaveBlocker: () => powerSaveBlocker.start("prevent-app-suspension"),
    stopPowerSaveBlocker: id => { powerSaveBlocker.stop(id); },
    isPowerSaveBlockerStarted: id => powerSaveBlocker.isStarted(id),
    priorityProcessIds: () => [process.pid, ...(engine?.managedProcessIds ?? [])],
    getPriority: pid => getPriority(pid), setPriority: (pid, priority) => setPriority(pid, priority),
    requestedPriority: osConstants.priority.PRIORITY_ABOVE_NORMAL,
    diagnostic: message => console.warn(message)
  });
  osWorkRuntime = osWork;
  engine.on("activity", (event: import("./engineSupervisor").EngineActivityTransition) => {
    osWork.observeEngineActivity(event); osWork.refreshOwnedProcesses();
  });
  engine.on("worker-started", () => osWork.refreshOwnedProcesses());
  engine.on("worker-closed", ({ pid }: { pid?: number }) => { if (typeof pid === "number") osWork.retireOwnedProcess(pid); });
  spillPoolAuthority = new SpillPoolAuthority(registry.ledgerPath);
  repository.configurePendingMediaDataAccess(spillPoolAuthority);
  const deviceResources = new DeviceResourceService(engine, repository.root, { spillAuthority: spillPoolAuthority });
  const resourcePlanner = new ResourcePlanner(repository.root, {
    measurementCollector: createNativeComputeMeasurementCollector(engine),
    deviceTopology: (settings) => deviceResources.topologyForAuto(settings),
    connectedMiniProjectionTopology: () => deviceResources.topology({ measure: false }),
    spillCapacity: (settings, topology, context) => deviceResources.spillCapacity(settings, topology, context)
  });
  destinationStoragePlanner = resourcePlanner;
  const outputMemoryReading = async (brainId: string): Promise<HostReceiveMemoryReading> => {
    // Existing issued runtime budget, not a rich saved-document read or a new
    // plan/declaration. reserveHostReceive rejoins its exact epoch atomically.
    const selected = registry.status().activeRuntimeBudgets.find(row => row.brainId === brainId);
    if (!selected) throw new Error("Output receive requires its actual current runtime RAM selection.");
    const memory = await measuredSystemMemory();
    return { residency: await runtimeResidency(), ownerMaximumBytes: selected.budgetBytes,
      freeBytes: systemTransferHeadroomBytes(memory),
      heapAvailableBytes: Math.max(0, getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) };
  };
  engine.setIdleOutputReceiveAdmission(async (source, workerPid, requireCurrent) => {
    requireCurrent(); await registry.retryHostReceiveRetirements(); requireCurrent();
    return registry.reserveHostReceive(source.delivery.brainId, workerPid, source.bodyBytes,
      idleOutputReceiveForecast(source.bodyBytes), () => outputMemoryReading(source.delivery.brainId), requireCurrent);
  });
  engine.setChatOutputReceiveAdmission(async (source, workerPid, requireCurrent) => {
    requireCurrent(); await registry.retryHostReceiveRetirements(); requireCurrent();
    return registry.reserveHostReceive(source.delivery.brainId, workerPid, source.bodyBytes,
      chatOutputReceiveForecast(source.bodyBytes), () => outputMemoryReading(source.delivery.brainId), requireCurrent);
  });
  engine.setNativeImaginationReceiveAdmission(async (source, workerPid, requireCurrent) => {
    requireCurrent(); await registry.retryHostReceiveRetirements(); requireCurrent();
    await retryNativeImaginationReceiveRetirements(); requireCurrent();
    return registry.reserveHostReceive(source.brainId, workerPid, source.bodyBytes, source.forecastBytes,
      () => outputMemoryReading(source.brainId), requireCurrent);
  });
  const service = new BrainService(
    repository,
    engine,
    resourcePlanner,
    mediaArtifacts,
    registry,
    () => interfaceSettings.accelerationEnabled(),
    join(deviceDataRoot, "staged-learning-text")
  );
  repository.attachMiniConnectedIdentityStager(input => service.stageMiniConnectedIdentity(input));
  service.setChatOutputSourceMemoryReading(outputMemoryReading);
  service.setRuntimeAdmissionGuard(() => {
    if (portableBootstrap && !portableWorkspaceRuntime) throw new Error("Portable destination review is preparing; no neural work is admitted.");
    portableWorkspaceRuntime?.assertRuntimeAllowed();
  });
  const regionalEngine = engine;
  const forgetClosedRuntime = (event: { brainId?: string; pid?: number }, forget: (brainId: string) => void): void => {
    if (!event.brainId || !Number.isSafeInteger(event.pid)) return; // Metadata utility has no brain authority.
    const currentPid = regionalEngine.pidForBrain(event.brainId);
    if (currentPid !== undefined && currentPid !== event.pid) return; // Late old-worker close cannot revoke a replacement.
    forget(event.brainId);
  };
  const regionalExecution = new RegionalExecutionService({
    requireLoaded: id => service.requireInstanceLoaded(id),
    owner: async id => {
      const brain = await repository.get(id, false);
      return { brainId: brain.id, storagePath: repository.brainDirectory(id), settings: brain.config.deviceResources,
        identitySha256: createHash("sha256").update(JSON.stringify({ id: brain.id, origin: brain.originChecksum ?? null, config: brain.config })).digest("hex") };
    },
    topology: (owner, signal, context) => deviceResources.topologyForLoadedOwner(owner.brainId, owner.storagePath, signal, context,
      { storageDirectories: owner.settings?.storageDirectories ?? [] }),
    dispatch: (method, params, signal, context) => regionalEngine.requestLoadedRegionalExecution(method, params, 30_000, signal, context)
  });
  service.addInstanceSuspendBoundary(async id => { regionalExecution.forget(id); });
  service.addInstanceRecoveryBoundary(async id => { regionalExecution.forget(id); });
  engine.on("worker-closed", event => forgetClosedRuntime(event, id => regionalExecution.forget(id)));
  const decoderExecutionDependencies: ConstructorParameters<typeof DecoderExecutionService>[0] = {
    requireLoaded: id => service.requireInstanceLoaded(id),
    owner: async id => {
      const brain = await repository.get(id, false);
      if (!brain.originChecksum || !/^[a-f0-9]{64}$/.test(brain.originChecksum))
        throw new Error("Decoder measurements need the current instance's verified immutable-origin metadata.");
      const configSha256 = createHash("sha256").update(JSON.stringify(brain.config)).digest("hex");
      return { brainId: brain.id, storagePath: repository.brainDirectory(id), originSha256: brain.originChecksum, configSha256,
        identitySha256: createHash("sha256").update(JSON.stringify({ id: brain.id, origin: brain.originChecksum, configSha256 })).digest("hex") };
    },
    topology: async (owner, signal, context) => {
      const brain = await repository.get(owner.brainId, false);
      if (createHash("sha256").update(JSON.stringify(brain.config)).digest("hex") !== owner.configSha256)
        throw new Error("Decoder resource settings changed before topology inspection.");
      return deviceResources.topologyForLoadedOwner(owner.brainId, owner.storagePath, signal, context,
        { storageDirectories: brain.config.deviceResources?.storageDirectories ?? [] });
    },
    dispatch: (method, params, signal, context) => regionalEngine.requestLoadedDecoderExecution(method, params, signal, context),
    control: (method, params) => regionalEngine.controlLoadedDecoderExecution(method, params)
  };
  const decoderExecution = new DecoderExecutionService(decoderExecutionDependencies);
  const cachedDecoderExecution = new CachedDecoderExecutionService({ ...decoderExecutionDependencies,
    dispatch: (method, params, signal, context) => regionalEngine.requestLoadedCachedDecoderExecution(method, params, signal, context),
    control: (method, params) => regionalEngine.controlLoadedCachedDecoderExecution(method, params)
  });
  const nativeOperationAuto = new NativeOperationAutoService({ ...decoderExecutionDependencies,
    dispatch: (method, params, signal, context) => regionalEngine.requestLoadedNativeOperationAuto(method, params, signal, context),
    control: (method, params) => regionalEngine.controlLoadedNativeOperationAuto(method, params),
    onCleanupError: (id, error) => console.warn(`Native operation Auto cleanup for ${id} did not settle:`, error)
  });
  service.addInstanceSuspendBoundary(async id => { nativeOperationAuto.forget(id); });
  service.addInstanceRecoveryBoundary(async id => { nativeOperationAuto.forget(id); });
  engine.on("worker-closed", event => forgetClosedRuntime(event, id => nativeOperationAuto.forget(id)));
  service.addInstanceSuspendBoundary(async id => { decoderExecution.forget(id); });
  service.addInstanceRecoveryBoundary(async id => { decoderExecution.forget(id); });
  engine.on("worker-closed", event => forgetClosedRuntime(event, id => decoderExecution.forget(id)));
  service.addInstanceSuspendBoundary(async id => { cachedDecoderExecution.forget(id); });
  service.addInstanceRecoveryBoundary(async id => { cachedDecoderExecution.forget(id); });
  engine.on("worker-closed", event => forgetClosedRuntime(event, id => cachedDecoderExecution.forget(id)));
  const taskAttachments = new TaskAttachmentService(repository);
  const continuedTaskAttachments = new TaskContinuationAttachments(repository, taskAttachments,
    id => service.currentChatAttentionEpoch(id));
  const inheritedTaskFiles = new InheritedTaskFiles({ root: id => repository.brainDirectory(id),
    context: (id, executionId) => service.inheritedTaskFileContext(id, executionId),
    permissions: id => service.listToolPermissions(id), rootEpoch: id => service.currentChatAttentionEpoch(id),
    assertActive: context => service.assertActiveInheritedTaskFileContext(context) });
  continuedTaskAttachments.setInheritedTaskFiles(inheritedTaskFiles);
  service.setTaskAttachmentService(continuedTaskAttachments);
  brainService = service;
  service.setSpillSelectionClaimer((selectionId, brainId, paths) => deviceResources.claimSpillSelection(selectionId, brainId, paths));
  const plugins = new PluginService(
    new PluginCatalog(join(app.getPath("userData"), "plugins")),
    service
  );
  pluginService = plugins;
  await plugins.initialize();
  const pluginPortability: BrainPluginPortabilityHooks = {
    cloneTrusted: (sourceBrainId, targetBrainId) =>
      plugins.cloneTrustedPortable(sourceBrainId, targetBrainId),
    exportBrain: (brainId, mode, destination) =>
      plugins.exportPortable(brainId, mode, destination),
    validateImport: (files, declaration, sourceBrainId) =>
      plugins.validatePortableImport(files, declaration, sourceBrainId),
    adoptExternal: (targetBrainId, archive) =>
      plugins.adoptExternalPortable(targetBrainId, archive),
    removeBrain: (brainId) => plugins.removePortableBrain(brainId)
  };
  repository.configurePluginPortability(pluginPortability);
  await repository.recoverIncompleteClones();
  service.configureFullMergePlugins(
    (brainId, parents) => plugins.adoptFullMergePortable(brainId, parents),
    (brainId) => plugins.removePortableBrain(brainId)
  );
  service.setPluginTrainingFormatResolver(plugins);
  service.onInstanceLifecycle((state) => {
    if (state.phase === "loaded") {
      void plugins.resumeSemanticLearning(state.brainId).catch((error) =>
        console.error("Plugin semantic learning:", error)
      );
    }
  });
  // Startup repeats the same physical preflight as Build. A mind that no
  // longer fits remains intact and visible, but no neural worker is started
  // for it until storage/RAM reserve requirements are restored.
  for (const summary of portableBootstrap ? [] : await repository.list()) {
    // A neural turn is committed atomically by the worker before its desktop
    // presentation document is saved. Recover that exact receipt first so a
    // stop/restart in the tiny gap between those commits cannot hide a reply.
    await service.getReconciledBrain(summary.id).catch((error: unknown) => {
      console.warn(
        `Committed chat reconciliation skipped for ${summary.id}:`,
        error instanceof Error ? error.message : error
      );
    });
    await service.preflightStart(summary.id, { selectActiveRuntime: false }).catch((error: unknown) => {
      console.warn(
        `Resource preflight blocked ${summary.id}:`,
        error instanceof Error ? error.message : error
      );
    });
    // Ownership is selected before either optional durable queue resumes.
    // Dormant imports/copies remain saved data, never a startup neural owner.
    if (summary.activeMode) service.selectCompletedActionLearningOwner(summary.id);
  }
  const jobs = new RuntimeJobManager(service, engine, mediaArtifacts);
  runtimeJobs = jobs;
  const pluginBackends = new PluginBackendService({ plugins,
    installationRoot: join(deviceDataRoot, "trusted-backend-addons"),
    brainRoot: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    assertConfigurable: async id => {
      service.requireRuntimeAdmissionOpen();
      const brain = await repository.get(id, false);
      if (brain.readiness.state === "initializing" || actions.isBusy(id) || jobs.list(id).some(job => ["queued", "running", "cancelling"].includes(job.state)))
        throw new Error("Finish or stop this brain's active work before changing native backend add-ons.");
      const state = await service.instanceStatus(id);
      if (state.resume || state.inheritedExecutions?.rootMutationHeld || ["loading", "suspending"].includes(state.phase))
        throw new Error("Finish or stop the exact saved turn before changing native backend add-ons; its continuation will not be discarded.");
    },
    checkDisk: async (id, bytes) => { await requireDiskWrite(repository.brainDirectory(id), { operationWriteBytes: bytes }); },
    checkTransfer: async (_id, bytes, signal) => { signal?.throwIfAborted(); await catalogAdmission(bytes); signal?.throwIfAborted(); }
  });
  await pluginBackends.initialize().catch(error => console.error("Optional trusted backend add-on setup:", error));
  pluginBackendRuntime = pluginBackends;
  engine.setTrustedBackendRequestProvider((method, params, signal) => pluginBackends.requestParameters(method, params, signal));
  jobs.on("event", ({ job }: import("../shared/types").RuntimeJobEvent) => osWork.observeRuntimeJob(job));
  const mobileBuildRoot = join(await realpath(repository.root), ".mobile-build-material");
  const buildSelections = new BuildResourceSelectionStore(
    join(deviceDataRoot, "pending-build-resources.json"), mobileBuildRoot
  );
  const starterMaterials = new StarterMaterialsService({ root: join(deviceDataRoot, "starter-materials"), selections: buildSelections, githubCollections: true,
    fetch: (url, init, beforeRequest) => safeFetch(url, init, 3, { beforeRequest }) });
  // A private installation setting, never a file inside a brain/export root.
  const userProfileResources = new UserProfileResources(profileAdmission,
    async bytes => { await requireDiskWrite(app.getPath("userData"), { operationWriteBytes: bytes }); });
  const stagedLearningText = new StagedLearningTextService({ directory: join(deviceDataRoot, "staged-learning-text"),
    selections: buildSelections, resources: { admitMemory: userProfileResources.admitMemory,
      run: work => userProfileResources.run(work), checkWrite: async bytes => {
        await requireDiskWrite(deviceDataRoot, { operationWriteBytes: bytes });
      } } });
  const userProfileAttachments = new UserProfileAttachmentStore(join(app.getPath("userData"), "user-profile"), userProfileResources);
  const userProfile = new UserProfileService(join(app.getPath("userData"), "user-profile"), undefined, userProfileResources, userProfileAttachments);
  const linkedVault = new LinkedObsidianVaultService({ statePath: join(app.getPath("userData"), "linked-obsidian-vault.json"),
    repository, resources: userProfileResources, onChanged: brainId => linkedVaultSyncRuntime?.onChanged(brainId) });
  linkedVaultRuntime = linkedVault;
  await linkedVault.status().catch(error => console.error("Linked vault setup:", error));
  const vaultSync = new LinkedVaultSync({
    requireLoaded: id => service.requireInstanceLoaded(id),
    authorize: async id => {
      const permissions = await service.listToolPermissions(id);
      for (const toolId of ["user.vault", "system.files"]) {
        const grant = permissions.find(row => row.toolId === toolId)?.level;
        if (grant !== "auto" && grant !== "full") throw new Error("Automatic vault updates require Vault and Files on Auto or Full.");
      }
    },
    status: id => linkedVault.status(id),
    accessRevision: id => linkedVault.accessRevision(id),
    read: (id, path, assertCurrent) => linkedVault.read(id, path, assertCurrent),
    automaticTextMatcher: id => unlearningSourceFences.automaticTextSourceMatcher(id),
    learn: (id, experience, signal, beforeAdmission) => service.learnLoadedStructuredExperience(id, experience, signal, beforeAdmission, { policy: "encode" }),
    resources: userProfileResources
  });
  linkedVaultSyncRuntime = vaultSync;
  service.onInstanceLifecycle(state => { if (state.phase === "loaded") vaultSync.onLoaded(state.brainId); });
  service.onToolPermissionChanged(({ brainId, toolId }) => {
    if (toolId === "user.vault" || toolId === "system.files") vaultSync.onPermissionsChanged(brainId);
  });
  engine.on("activity", (event: import("./engineSupervisor").EngineActivityTransition) => {
    // A real resource/work boundary can retry waiting updates. Never spin on
    // this sync's own ingest or invalidate an already admitted writer.
    if (["complete", "failed", "cancelled"].includes(event.state) && event.method !== "ingest") vaultSync.retryWaiting();
  });
  const personalizedBuildMaterials = new PersonalizedBuildMaterialService({ profile: userProfile,
    selections: buildSelections, directory: join(app.getPath("userData"), "personalized-build-material"), resources: userProfileResources });
  service.setPersonalizedBuildMaterials(personalizedBuildMaterials);
  const brainPersonalization = new BrainPersonalizationService({ repository, service, jobs,
    materials: personalizedBuildMaterials,
    statePath: join(app.getPath("userData"), "brain-personalization.json"), resources: userProfileResources });
  const initialization = new BuildInitializationCoordinator(
    repository,
    service,
    jobs,
    buildSelections,
    undefined,
    personalizedBuildMaterials,
    async (brainId, selectionId) => {
      if (!personalizedBuildMaterials.isManagedSelection(selectionId)) return;
      const { material } = await personalizedBuildMaterials.verifiedSource(selectionId, brainId);
      await brainPersonalization.recordInitial(brainId, material);
    }
  );
  initializationCoordinator = initialization;
  const sourceRuntime = new ElectronSourceRuntimeLifecycle({
    app,
    userDataPath: deviceDataRoot,
    resourcesPath: process.resourcesPath
  });
  const integrationSecrets = new SecureSecretStore(
    join(deviceDataRoot, "integration-secrets.json"),
    {
      available: () =>
        safeStorage.isEncryptionAvailable() &&
        (process.platform !== "linux" || safeStorage.getSelectedStorageBackend() !== "basic_text"),
      encrypt: (value) => safeStorage.encryptString(value),
      decrypt: (value) => safeStorage.decryptString(value)
    }
  );
  const toolPreferences = new ToolPreferencesStore(
    join(app.getPath("userData"), "tool-preferences.json")
  );
  await toolPreferences.initialize();
  const portableWorkspace = new PortableWorkspaceService({ repository, userDataRoot: app.getPath("userData"), deviceDataRoot, bootstrap: portableBootstrap,
    io: { checkDisk: (path, bytes) => requireDiskWrite(path, { operationWriteBytes: bytes }), admit: bytes => {
      if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > Math.min(freemem(), getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) / 8) throw new Error("Portable transfer awaits metadata RAM headroom.");
    } }, toolsPreferences: () => toolPreferences.get(), setToolsPreferences: async value => { await toolPreferences.set(value); },
    assertUnloaded: id => {
      service.requireRuntimeAdmissionOpen(); let loaded = false;
      try { service.requireInstanceLoaded(id); loaded = true; } catch { /* Unloaded is the required saved-only boundary. */ }
      if (loaded) throw new Error("Unload the selected instance before creating a portable folder. Its exact saved continuation will be exported without a model Load.");
    }, stagingRepository: root => {
      const staging = new BrainRepository(root, undefined, { toolPermissionRoot: join(deviceDataRoot, "portable-staging-policy"),
        bootstrapToolPermissions: false, catalogAdmission });
      staging.setUnlearningSourceFenceStore(unlearningSourceFences);
      return staging;
    },
    pluginPortability, themePackage: selection => plugins.package(selection.pluginId, selection.contentSha256),
    installTheme: async value => { await plugins.installPackage(value, "Portable immutable theme dependency"); },
    planDestination: brain => resourcePlanner.plan({ mode: "manual", requestedItems: String(brain.config.workingMemorySlots), systemRamMode: brain.config.systemRamMode,
      systemRamSharePercent: brain.config.systemRamSharePercent, storagePoolMode: brain.config.storagePoolMode,
      ...(brain.config.storagePoolMode === "manual" ? { storagePoolBytes: String(brain.config.storagePoolBytes) } : {}),
      requestedContextTokens: String(brain.config.contextWindowTokens) }, { brainDirectory: repository.brainDirectory(brain.id), config: brain.config,
      allowStorageSpill: brain.config.deviceResources?.allowStorageSpill, admissionScope: "capacity" }),
    declareReservation: (id, bytes) => { registry.observeSaved(id, bytes); registry.requireSynchronized(); },
    retireCopiedAuthority: (root, id, completed, checkpoint, operation) => retirePortableWorkspaceAuthority(root, id, completed, checkpoint, operation.signal)
  });
  portableWorkspaceRuntime = portableWorkspace;
  await portableWorkspace.initialize().catch(error => console.error("Portable destination preparation:", error));
  const teacher = new ApiTeacherTrainingService(service, integrationSecrets, {
    brainRoot: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    admitMetadata: async (id, bytes, _purpose, signal) => {
      signal?.throwIfAborted();
      await repository.get(id, false);
      await catalogAdmission(bytes);
      signal?.throwIfAborted();
    },
    admitWrite: async (id, additionalBytes, signal) => {
      signal?.throwIfAborted();
      await requireDiskWrite(repository.brainDirectory(id), { operationWriteBytes: additionalBytes });
      signal?.throwIfAborted();
    }
  });
  apiTeacherRuntime = teacher;
  const modelCatalog = new ModelCatalogService({
    root: join(deviceDataRoot, "model-catalog"),
    assertAdviceOwner: id => repository.get(id, false)
  });
  const catalogIntegration = optionalIntegration("Saved model catalog", modelCatalog, () => modelCatalog.initialize(),
    ["page", "save", "remove", "import", "export", "observeTeacher", "observeAdvice", "observeConnections"]);
  await catalogIntegration.initialize().catch(error => console.error("Optional saved catalog setup:", error));
  modelCatalogRuntime = modelCatalog;
  teacher.setModelCatalogRecorder((result, requireCurrent) => catalogIntegration.api.observeTeacher(result, requireCurrent));
  teacher.on("event", ({ job }: import("../shared/types").RuntimeJobEvent) => osWork.observeRuntimeJob(job));
  service.addInstanceSuspendBoundary(id => teacher.suspend(id));
  service.addInstanceRecoveryBoundary(id => teacher.suspend(id));
  const adviceAuthority = new ExternalAdviceAuthorityStore(join(deviceDataRoot, "external-advice-authority.json"));
  let externalAgentPool: ExternalAgentResourcePool | undefined;
  const cliModels = new CliModelClient({ workingDirectory: join(deviceDataRoot, "cli-model-workspace"),
    readAccelerationEnabled: () => interfaceSettings.accelerationEnabled(),
    admit: async (request, signal) => { signal.throwIfAborted(); await profileAdmission(request.estimatedRamBytes); signal.throwIfAborted(); } });
  cliModelRuntime = cliModels;
  const foreignModelClient = new ExternalAgentClient({ readAccelerationEnabled: () => interfaceSettings.accelerationEnabled(),
    cli: { stream: (request, onDelta, signal) => {
    if (!isCliModelProvider(request.provider)) throw new Error("Choose an installed CLI connection.");
    return cliModels.stream({ provider: request.provider, model: request.model, text: request.text,
      maxOutputTokens: request.maxOutputTokens, executable: request.cliExecutable,
      localResidentBytes: request.localResidentBytes, outputSchema: request.outputSchema }, onDelta, signal);
  } } });
  const advice = new ExternalAdviceService(new ExternalAdviceClient(undefined, { cliClient: cliModels,
    readAccelerationEnabled: () => interfaceSettings.accelerationEnabled(),
    acquireResources: async (request, signal) => {
      const kind = modelProvider(request.provider).kind;
      if (request.scope === "app-assistant") {
        if (request.brainId) throw new Error("The app-wide helper cannot borrow a brain's resource allocation.");
        const local = kind === "api" ? 0 : kind === "cli" ? Math.max(request.localResidentBytes ?? 0, 512 * 1024 * 1024) : request.localResidentBytes;
        if (!Number.isSafeInteger(local) || local === undefined || kind === "local" && local <= 0) {
          throw new Error("Set the app-wide local helper's resident RAM estimate in Model Connections before using it here.");
        }
        signal.throwIfAborted(); service.requireRuntimeAdmissionOpen();
        await profileAdmission(local + Buffer.byteLength(request.text) * 4 + request.maxOutputTokens * 32 + 512 * 1024);
        signal.throwIfAborted(); service.requireRuntimeAdmissionOpen();
        return { release: () => undefined };
      }
      if (!request.brainId || !externalAgentPool) throw new Error("Helper connection resource admission is unavailable.");
      return externalAgentPool.acquire({ brainId: agentForks.rootFor(request.brainId), agentId: randomUUID(), kind, purpose: "connection",
        localModelBytes: kind === "api" ? 0 : kind === "cli" ? Math.max(request.localResidentBytes ?? 0, 512 * 1024 * 1024) : request.localResidentBytes ?? null,
        hostBytes: Buffer.byteLength(request.text) * 4 + request.maxOutputTokens * 32 + 512 * 1024,
        ...(kind === "local" ? { modelKey: createHash("sha256").update(JSON.stringify({ endpoint: request.endpoint ?? null,
          executable: request.cliExecutable ?? null, model: request.model, provider: request.provider })).digest("hex") } : {}) }, signal);
    }
  }), integrationSecrets, {
    agentTurn: (request, input, signal, onDelta) => foreignModelClient.turn(request, input, signal, onDelta),
    deviceDirectory: deviceDataRoot,
    admitDeviceWrite: async bytes => {
      await requireDiskWrite(deviceDataRoot, { operationWriteBytes: bytes });
      await profileAdmission(bytes);
    },
    admitWrite: async (id, additionalBytes, signal) => {
      signal.throwIfAborted();
      await requireDiskWrite(repository.brainDirectory(id), { operationWriteBytes: additionalBytes });
      signal.throwIfAborted();
    },
    brainRoot: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    authority: (id, channel) => adviceAuthority.get(id, channel),
    selectContext: async (input, signal) => {
      signal.throwIfAborted();
      // Reviewer context is selected once by ActionReviewer and included in
      // its exact evidence-bound prompt. Do not append a second context set.
      if (input.channel === "reviewer") return { format: "omni-external-advice-selected-context", version: 1,
        ...input, items: [], includedCharacters: 0, omittedItems: 0, truncated: false };
      const page = await repository.conversationPage(input.brainId, undefined, 32);
      signal.throwIfAborted(); return selectRecentAdviceContext(input, page);
    }
  });
  advice.setModelCatalogRecorder((result, requireCurrent) => result.brainId === APP_MODEL_CONNECTIONS_ID
    ? catalogIntegration.api.observeConnections(result, requireCurrent) : catalogIntegration.api.observeAdvice(result, requireCurrent));
  const reviewerOwners = new Set<string>();
  let adviceCredentialEpoch = 0;
  const actionReviewer = new ActionReviewer({
    configuration: async (id, signal) => {
      reviewerOwners.add(id);
      signal.throwIfAborted();
      const authority = await adviceAuthority.get(id, "reviewer");
      if (!authority.enabled) return undefined;
      const settings = await advice.settings(id);
      signal.throwIfAborted();
      if (!settings.reviewer.enabled || !authority.enabled) return undefined;
      return { enabled: true, revision: `${settings.revision}:${adviceCredentialEpoch}`,
        ownerRevision: `${authority.ownerEpoch}:${authority.revision}`,
        reviewerId: `${settings.reviewer.provider}:${settings.reviewer.model}`,
        budget: { timeoutMs: 60_000, maxRequestBytes: 2 * 1024 * 1024,
          maxContextBytes: Math.max(1, Math.min(1024 * 1024, settings.reviewer.context.maxCharacters * 4)), maxResponseBytes: 512 * 1024 } };
    },
    review: async (request, signal) => (await advice.completeReview(request.brainId, request.prompt, signal)).text,
    onReview: (receipt, signal) => advice.recordReview(receipt, signal),
    selectContext: async (input, signal) => {
      const settings = await advice.settings(input.brainId);
      signal.throwIfAborted();
      const page = await repository.conversationPage(input.brainId, undefined, 32);
      signal.throwIfAborted();
      const selected = selectRecentAdviceContext({ brainId: input.brainId, channel: "reviewer",
        selection: { ...settings.reviewer.context, maxCharacters: Math.min(settings.reviewer.context.maxCharacters, Math.floor(input.maxBytes / 4)) } }, page);
      return selected.items.map(item => ({ id: item.id, kind: item.kind === "task" ? "task" as const : "work" as const, text: item.text }));
    }
  });
  const adviceCredentialsChanged = (): void => {
    adviceCredentialEpoch += 1;
    for (const id of reviewerOwners) actionReviewer.configurationChanged(id);
  };
  service.addInstanceSuspendBoundary(async id => { actionReviewer.configurationChanged(id); await advice.suspend(id); });
  service.addInstanceRecoveryBoundary(async id => {
    await adviceAuthority.set(id, "assistant", false);
    await adviceAuthority.set(id, "reviewer", false);
    actionReviewer.configurationChanged(id); await advice.suspend(id);
  });
  const mcp = new McpClientService(
    join(deviceDataRoot, "mcp-servers.json"),
    integrationSecrets,
    service,
    fetch,
    { openBrowser: url => shell.openExternal(url),
      googleWorkspace: configuredGoogleWorkspaceClient(
        process.env.OMNI_GOOGLE_WORKSPACE_CLIENT_ID ?? import.meta.env?.MAIN_VITE_OMNI_GOOGLE_WORKSPACE_CLIENT_ID,
        process.env.OMNI_GOOGLE_WORKSPACE_CLIENT_SECRET ?? import.meta.env?.MAIN_VITE_OMNI_GOOGLE_WORKSPACE_CLIENT_SECRET
      ) }
  );
  mcp.setTaskStore(new McpTaskStore({
    brainDirectory: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    admit: async bytes => { await catalogAdmission(bytes); },
    checkDisk: async (id, bytes) => { await requireDiskWrite(repository.brainDirectory(id), { operationWriteBytes: bytes }); }
  }));
  await mcp.initialize();
  mcp.enableSessionTransports();
  installMcpUnloadBoundary(service, mcp);
  mcpClient = mcp;
  service.addInstanceSuspendBoundary(id => mcp.retireTaskAuthority(id, "The instance is being suspended."));
  service.addInstanceRecoveryBoundary(id => mcp.retireTaskAuthority(id, "The instance is being recovered."));
  const mcpInteractions = new McpInteractionService({
    directory: join(deviceDataRoot, "mcp-interactions"),
    requireAccess: origin => mcp.requireInteractionOrigin(origin),
    admit: async bytes => {
      if (bytes > freemem()) throw new Error("MCP review awaits enough physical memory for this request.");
      await requireDiskWrite(deviceDataRoot, { operationWriteBytes: bytes });
    },
    openBrowser: url => shell.openExternal(url),
    sampleNative: (approved, signal) => {
      service.requireInstanceLoaded(approved.brainId, approved.originatingTurnId);
      if (!engine) throw new Error("The native sampling worker is unavailable.");
      return engine.sampleNativeMcp(approved, signal);
    }
  });
  await mcpInteractions.initialize();
  mcpInteractionService = mcpInteractions;
  mcp.setHostInteractions({ elicit: (origin, params, signal) => mcpInteractions.elicit(origin, params, signal),
    sample: (origin, params, signal) => mcpInteractions.sample(origin, params, signal),
    completeElicitation: (origin, id) => mcpInteractions.completeElicitation(origin, id) });
  const tools = new ToolExecutor(
    service,
    jobs,
    sourceRuntime,
    undefined,
    pluginRuntimeExternalBridge(mcp, () => pluginRuntimeService),
    toolPreferences,
    plugins
  );
  tools.setRagDeviceRoot(deviceDataRoot);
  const closeAgent = async (brainId: string): Promise<void> => {
    const state = await service.unloadInstance(brainId);
    if (state.brainId !== brainId || state.learnedRuntimeResident || !["unloaded", "suspended"].includes(state.phase))
      throw new Error(state.error?.message ?? "Agent release is still awaiting its native checkpoint boundary.");
    await service.detachInstanceHostContinuations(brainId);
  };
  const agentForks = new AgentForkService({
    externalActiveCount: root => externalAgentPool?.count(root) ?? 0,
    readConfig: async id => (await repository.get(id, false)).config,
    readResources: async (rootBrainId, childIds) => {
      await registry.refreshPendingRuntimeSelections();
      const { plan, connected } = await service.planNativeAgentFamilyResources(rootBrainId);
      const residency = await runtimeResidency();
      if (connected) await assertSavedMiniConnectedRuntimePlanCurrent(connected);
      const measurement = agentResourceMeasurement({ rootBrainId, childIds, plan, residency, registry: registry.status() });
      if (connected) {
        // The family estimator already adds the context bytes separately.
        // Reserve at least this exact saved graph's full CPU requirement per owner.
        measurement.runtimeDemandBytes = Math.max(measurement.runtimeDemandBytes ?? 0,
          connected.requiredCurrentRamBytes - plan.context.evidence.selectedContextResidentBytes);
      }
      const foreignReserved = externalAgentPool?.reserved(rootBrainId) ?? 0;
      if (foreignReserved) {
        measurement.familyResidentBytes = (measurement.familyResidentBytes ?? 0) + foreignReserved;
        measurement.globalHeadroomBytes = Math.max(0, (measurement.globalHeadroomBytes ?? 0) - foreignReserved);
        measurement.physicalHeadroomBytes = Math.max(0, (measurement.physicalHeadroomBytes ?? 0) - foreignReserved);
      }
      if (!plan.allowed || plan.deviceResources?.executionBlockers.length) measurement.physicalHeadroomBytes = 0;
      return measurement;
    },
    pauseBrain: async id => {
      // Child detaches unwind the waiting fork tool with a parked receipt.
      // The parent's connected continuation remains for explicit Resume.
      if (agentForks.isChild(id)) await closeAgent(id);
      else {
        const state = await service.unloadInstance(id);
        if (state.learnedRuntimeResident || !["unloaded", "suspended"].includes(state.phase))
          throw new Error(state.error?.message ?? "The main brain is still reaching its saved pause boundary.");
      }
    },
    resumeBrain: async id => {
      const state = await service.loadInstance(id);
      if (state.brainId !== id || state.phase !== "loaded" || !state.learnedRuntimeResident)
        throw new Error(state.error?.message ?? "The complete agent family does not yet fit.");
    },
    closeChild: closeAgent
  });
  registry.setRuntimeFamilyResolver(id => agentForks.allocationFor(id));
  service.setInstanceExecutionGuard(id => agentForks.requireRunnable(id));
  service.onInstanceLifecycle(state => {
    if (state.phase === "loaded") agentForks.trackRoot(state.brainId);
    else if (!agentForks.isChild(state.brainId) && !state.learnedRuntimeResident && ["unloaded", "suspended"].includes(state.phase)) agentForks.untrackRoot(state.brainId);
  });
  tools.setAgentForkService(agentForks);
  tools.setRuntimeAdmissionGuard(brainId => {
    service.requireRuntimeAdmissionOpen();
    portableWorkspace.assertRuntimeAllowed();
    if (brainId) agentForks.requireRunnable(brainId);
  });
  let checkingAgentResources = false;
  agentForkMonitor = setInterval(() => {
    if (checkingAgentResources || quitCleanupInProgress) return;
    checkingAgentResources = true;
    void agentForks.checkAll().then(async () => {
      for (const lease of nativeSpawnCleanup) {
        try { await lease.release({ closeChild: true }); nativeSpawnCleanup.delete(lease); }
        catch (error) { console.error("Self-fork cleanup is still held:", error); }
      }
      await nativeAgentRuntime?.tick();
      await nativeAgentMessageRuntime?.retryCleanup(undefined, undefined, nativeReplyRecovery);
    }).catch(error => console.error("Agent allocation review:", error))
      .finally(() => { checkingAgentResources = false; });
  }, 5000);
  agentForkMonitor.unref();
  tools.setApiTeacherService(teacher);
  tools.setUserProfileService(userProfile);
  tools.setLinkedVault(linkedVault);
  tools.setActiveModeService(new ActiveModeToolService(repository, async brainId => idleCognition?.cancelActive(brainId)));
  tools.setSystemStatsService({ snapshot: async (id, signal, requireCurrent) => {
    await requireCurrent(); signal.throwIfAborted();
    await repository.get(id, false);
    await catalogAdmission(512 * 1024);
    await requireCurrent(); signal.throwIfAborted();
    return readSystemStatsSnapshot({ dataDirectory: repository.brainDirectory(id), signal, requireCurrent,
      cachedDeviceTelemetry: () => deviceResources.cachedTopologyForDirectory(repository.root),
      managedFamilyMeasurement: checkedSignal => automationResidencySample(
        [...app.getAppMetrics().map(metric => metric.pid), process.pid, ...(engine?.managedProcessIds ?? []), ...localTeacherChildPids(), ...cliModelChildPids()],
        process.platform, checkedSignal) });
  } });
  tools.setActionReviewer(actionReviewer);
  const runtimeMemory = new PluginRuntimeResources(async (id, purpose = "runtime") => {
    const brain = await repository.get(id, false), envelope = await resourcePlanner.reviewedRamEnvelope(brain.config);
    registry.requireSynchronized();
    const residency = await makeRuntimeResidency(id)();
    registry.requireSynchronized();
    const current = registry.status(), resources = { residency, registry: current,
      freeBytes: Math.min(envelope.availableSafeRamBytes, Math.max(0, freemem() - envelope.ramReserveBytes)),
      heapAvailableBytes: Math.max(0, getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) };
    if (!current.activeRuntimeBudgets.some(row => row.brainId === id)) {
      if (purpose === "transfer") return sharedHostTransferMemoryReading(resources);
      throw new Error("Load this brain before starting its executable extension runtime.");
    }
    return sharedHostMemoryReading({ ...resources, brainId: id, ownerMaximumBytes: envelope.systemRamBudgetBytes });
  });
  managedRuntimeResources = runtimeMemory;
  const integrationResources = new IntegrationResources(runtimeMemory);
  const integrationOptions = {
    brainRoot: async (id: string) => { await repository.get(id, false); return repository.brainDirectory(id); },
    admit: (id: string, bytes: number, purpose: string) => integrationResources.admit(id, bytes, purpose),
    reserveWrite: async (root: string, bytes: number): Promise<void> => { await requireDiskWrite(root, { operationWriteBytes: bytes }); }
  };
  const calendars = new CalendarService(join(deviceDataRoot, "calendar-connections.sqlite3"), integrationSecrets, {
    ...integrationOptions,
    fetch: async (input, init) => {
      const url = new URL(String(input));
      await assertSafeRemoteUrl(url);
      init?.signal?.throwIfAborted();
      // Provider adapters inspect redirects; this callback must never forward a credential automatically.
      return fetch(url, { ...init, redirect: "manual" });
    },
    authorize: input => authorizeCalendarAccount(input, { openExternal: url => shell.openExternal(url) })
  });
  const calendarIntegration = optionalIntegration("Calendars", calendars, () => calendars.initialize(),
    ["list", "save", "connect", "cancelConnect", "disconnect", "remove", "execute"]);
  await calendarIntegration.initialize().catch(error => console.error("Optional calendar setup:", error));
  calendarRuntime = calendars;
  tools.setCalendarService(calendarIntegration.api, integrationResources);
  tools.setUtilityService(new UtilityService());
  service.addInstanceSuspendBoundary(id => calendars.forget(id));
  service.addInstanceRecoveryBoundary(id => calendars.forget(id));
  service.onToolPermissionChanged(({ brainId, toolId }) => { if (toolId === "integration.calendar") void calendars.forget(brainId); });
  const adobeDocuments = new AdobeDocumentService(join(deviceDataRoot, "adobe-documents.sqlite3"), integrationSecrets, integrationOptions);
  const creativeCloud = new CreativeCloudService(join(deviceDataRoot, "creative-cloud.sqlite3"), integrationSecrets, {
    ...integrationOptions,
    authorize: input => authorizeCreativeCloudAccount({ ...input, parent: mainWindow })
  });
  const adobeIntegration = optionalIntegration("Adobe PDF Services", adobeDocuments, () => adobeDocuments.initialize(),
    ["execute"]);
  const cloudIntegration = optionalIntegration("Adobe Creative Cloud", creativeCloud, () => creativeCloud.initialize(),
    ["execute", "link", "cancelLink", "disconnect"]);
  await Promise.all([
    adobeIntegration.initialize().catch(error => console.error("Optional Adobe PDF setup:", error)),
    cloudIntegration.initialize().catch(error => console.error("Optional Creative Cloud setup:", error))
  ]);
  const adobeBackend = new AdobeBackendConfiguration({
    defaultPath: join(deviceDataRoot, "adobe-backend.json"),
    explicitPath: process.env.OMNI_ADOBE_BACKEND_CONFIG,
    pdfService: adobeDocuments,
    creativeCloudService: creativeCloud
  });
  // Private setup is optional and never performs provider work. A malformed
  // file hides/disables Adobe; it cannot block opening the existing Studio.
  await adobeBackend.initialize().catch(error => console.error("Optional Adobe backend configuration:", error));
  adobeDocumentRuntime = adobeDocuments;
  creativeCloudRuntime = creativeCloud;
  const adobeTools = adobeBackendToolServices(adobeIntegration.api, cloudIntegration.api, adobeBackend);
  tools.setAdobeServices(adobeTools.documents, adobeTools.creativeCloud, integrationResources);
  service.addInstanceSuspendBoundary(async id => { await Promise.all([adobeDocuments.forget(id), creativeCloud.forget(id)]); });
  service.addInstanceRecoveryBoundary(async id => { await Promise.all([adobeDocuments.forget(id), creativeCloud.forget(id)]); });
  const runtimeProcesses = new ElectronPluginRuntimeProcessFactory({
    runtimePreloadPath: join(moduleDirectory, "../preload/plugin-runtime.cjs"),
    createWindow: options => new BrowserWindow(options),
    sessionFromPartition: (partition, options) => session.fromPartition(partition, options),
    allWebContents: () => webContents.getAllWebContents(),
    appMetrics: () => app.getAppMetrics(),
    document: url => pluginRuntimeService?.document(url)
  });
  const runtimeModules = new PluginRuntimeService(plugins, {
    brainRoot: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    tools, processFactory: runtimeProcesses,
    admit: input => { service.requireInstanceLoaded(input.brainId); return runtimeMemory.admit(input.brainId, input.scriptBytes); },
    admitTraining: input => runtimeMemory.admit(input.brainId, input.scriptBytes),
    checkDisk: async (id, bytes) => { await requireDiskWrite(repository.brainDirectory(id), { operationWriteBytes: bytes }); },
    admitRead: (id, bytes) => runtimeMemory.admitTransfer(id, bytes),
    publishTools: (id, definitions) => publishPluginRuntimeTools(service, id, definitions),
    retireTools: async (id, ids) => retirePluginRuntimeTools(service, tools, id, ids),
    isBrainLoaded: id => { try { service.requireInstanceLoaded(id); return true; } catch { return false; } },
    learnSchemas: async (job, signal) => {
      const packageValue = await plugins.package(job.pluginId, job.contentSha256);
      const learned = await service.learnLoadedStructuredExperience(job.brainId, {
        content: job.text, name: `${packageValue.manifest.name} tool schema`,
        sourceLabel: `Plugin ${job.pluginId}/${job.moduleId} typed tool schema`,
        provenanceUrl: packageValue.manifest.homepage, license: packageValue.manifest.license
      }, signal);
      if (learned.source.contentHash !== job.sourceSha256 || learned.source.rawTextRetained !== false) throw new Error("Plugin schema learning did not return its exact ordinary source receipt.");
      return { sourceSha256: learned.source.contentHash, receipt: { sourceId: learned.source.id, contentHash: learned.source.contentHash } };
    }
  });
  pluginRuntimeService = runtimeModules;
  plugins.setRuntimeStreamParser(new PluginRuntimeStreamParser(runtimeModules));
  ipcMain.removeHandler(PLUGIN_RUNTIME_REQUEST_CHANNEL);
  ipcMain.handle(PLUGIN_RUNTIME_REQUEST_CHANNEL, (event, message) => runtimeProcesses.request(event, message));
  service.addInstanceSuspendBoundary(id => runtimeModules.stopOwner(id));
  service.addInstanceRecoveryBoundary(id => runtimeModules.stopOwner(id));
  service.onInstanceLifecycle(state => {
    if (state.phase === "loaded") void runtimeModules.flushSchemaLearning(state.brainId).catch(error => console.error("Plugin runtime schema learning:", error));
    void runtimeModules.dispatchEvent(state.brainId, { topic: "brain.lifecycle",
      eventId: createHash("sha256").update(JSON.stringify(state)).digest("hex"), data: { brainId: state.brainId, phase: state.phase } })
      .catch(error => console.error("Plugin runtime lifecycle event:", error));
  });
  const pluginPanels = new PluginInteractivePanelService(plugins, tools, {
    brainRoot: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    checkDisk: async (id, bytes) => { await requireDiskWrite(repository.brainDirectory(id), { operationWriteBytes: bytes }); },
    admitTransfer: (id, bytes) => runtimeMemory.admitTransfer(id, bytes)
  });
  service.addInstanceSuspendBoundary(id => pluginPanels.closeOwner(id));
  service.addInstanceRecoveryBoundary(id => pluginPanels.closeOwner(id));
  pluginInteractivePanelService = pluginPanels;
  const htmlArtifacts = new HtmlArtifactService(repository, tools);
  htmlArtifactService = htmlArtifacts;
  tools.setHtmlArtifactService(htmlArtifacts);
  tools.setTaskAttachmentService(continuedTaskAttachments);
  const maps = new MapsService(join(deviceDataRoot, "map-connections.sqlite3"), integrationSecrets, {
    admit: async bytes => { if (bytes > freemem()) throw new Error("Map data awaits enough physical transfer RAM."); },
    checkDisk: async bytes => { await requireDiskWrite(deviceDataRoot, { operationWriteBytes: bytes }); }
  });
  await maps.initialize().catch((error: unknown) => {
    // An optional map-store failure must not prevent the rest of Studio from
    // opening. Map calls/settings still surface the real storage failure.
    console.warn("Private map adapter storage is unavailable:", error instanceof Error ? error.message : error);
  });
  tools.setMapsService(maps);
  const locationHost = new LocationHostBridge({ renderer: () => {
    const window = mainWindow;
    if (!window || window.isDestroyed() || window.webContents.isDestroyed() || window.webContents.id !== trustedStudioWebContentsId) return undefined;
    const contents = window.webContents;
    return { id: contents.id, mainFrame: contents.mainFrame, isDestroyed: () => contents.isDestroyed(),
      sendRequest: request => contents.send(IPC.location.request, request),
      sendCancel: request => contents.send(IPC.location.cancel, request) };
  } });
  const location = new LocationService({ host: locationHost, authorize: async (brainId, _action, signal) => {
    signal.throwIfAborted();
    const permission = (await service.listToolPermissions(brainId)).find(row => row.toolId === "system.location");
    if (!permission || permission.level === "off") throw new Error("Device location access is disabled for this brain.");
  } });
  locationHostRuntime = locationHost; locationRuntime = location; tools.setLocationService(location);
  service.onToolPermissionChanged(({ brainId, toolId }) => { if (toolId === "system.location") location.permissionChanged(brainId); });
  service.addInstanceSuspendBoundary(async id => location.forget(id));
  service.addInstanceRecoveryBoundary(async id => location.forget(id));
  const mapBasemaps = new MapBasemapService(join(deviceDataRoot, "map-imagery.sqlite3"), integrationSecrets, {
    admit: async bytes => { await catalogAdmission(bytes); },
    checkDisk: async bytes => { await requireDiskWrite(deviceDataRoot, { operationWriteBytes: bytes }); }
  });
  await mapBasemaps.initialize().catch((error: unknown) => {
    console.warn("Optional map imagery storage is unavailable:", error instanceof Error ? error.message : error);
  });
  tools.setMapBasemapService(mapBasemaps);
  mapBasemapRuntime = mapBasemaps;
  service.addInstanceSuspendBoundary(async id => { mapBasemaps.forget(id); });
  service.addInstanceRecoveryBoundary(async id => { mapBasemaps.forget(id); });
  for (const brain of await repository.list()) {
    await service.ensureToolPermission(brain.id, "integration.calendar", "ask");
    await service.ensureToolPermission(brain.id, "studio.configure", "ask", undefined, "Omni interface settings");
    await service.ensureToolPermission(brain.id, "utility.calculate", "ask");
    await service.ensureToolPermission(brain.id, "rag", "ask", undefined, "RAG");
    await service.ensureToolPermission(brain.id, "utility.convert", "ask");
    await service.ensureToolPermission(brain.id, "system.location", "ask");
    await service.ensureToolPermission(brain.id, "maps.search", "ask");
    await service.ensureToolPermission(brain.id, "maps.display", "ask");
    await service.ensureToolPermission(brain.id, "brain.substrate", "ask");
    await service.ensureToolPermission(brain.id, "brain.weights", "auto");
    await service.ensureToolPermission(brain.id, "studio.clipboard", "auto");
    await service.ensureToolPermission(brain.id, "system.clipboard", "off");
    await service.ensureToolPermission(brain.id, "system.memory", "off");
    await service.ensureToolPermission(brain.id, "runtime.sandbox", "ask");
    await service.ensureToolPermission(brain.id, "runtime.vm", "ask");
    await service.ensureToolPermission(brain.id, "code.assembly", "ask");
  }
  const mcpApps = new McpAppService({
    requireAccess: origin => mcp.requireInteractionOrigin(origin),
    tool: (origin, name) => mcp.appTool(origin, name), resourceTool: origin => mcp.appResourceTool(origin),
    execute: async (invocation, requestId, viewId, signal) => {
      signal.throwIfAborted(); const cancel = (): void => { tools.cancel(invocation.brainId, requestId); };
      signal.addEventListener("abort", cancel, { once: true });
      try { return await tools.execute(invocation, undefined, requestId, undefined, { actionEventId: requestId, mcpAppViewId: viewId }); }
      finally { signal.removeEventListener("abort", cancel); }
    },
    approveTool: (origin, invocation, signal) => mcpInteractions.confirmApp(origin, { category: "tool", message: "Allow this connected-app server action?",
      toolId: invocation.toolId, arguments: invocation.arguments }, signal),
    approveNetwork: (origin, csp, signal) => mcpInteractions.confirmApp(origin, { category: "network", message: "Allow these exact connected-app network origins?", csp }, signal),
    approveLink: (origin, url, signal) => mcpInteractions.confirmApp(origin, { category: "link", message: "Open this connected-app link in your browser?", url }, signal),
    serverCapabilities: origin => mcp.serverCapabilities(origin),
    log: async (origin, params, signal, context) => {
      if (!mcpDiagnosticsRuntime) throw new Error("Connected-app diagnostics are not ready.");
      await mcpDiagnosticsRuntime.receive(origin, params, signal, "app", context.viewId, context.privateSecrets);
    },
    openBrowser: url => shell.openExternal(url),
    admit: async bytes => { if (bytes > freemem()) throw new Error("The App awaits enough physical memory for this view."); },
    theme: () => nativeTheme.shouldUseDarkColors ? "dark" : "light",
    artifacts: brainId => new McpAppArtifactStore(repository.brainDirectory(brainId), brainId, {
      admit: async bytes => { if (bytes > freemem()) throw new Error("Saved App data awaits enough physical transfer RAM."); },
      checkDisk: bytes => requireDiskWrite(repository.brainDirectory(brainId), { operationWriteBytes: bytes }).then(() => undefined)
    }),
    observe: async (origin, request, signal) => {
      const review = await mcpInteractions.reviewAppData(origin, request, signal);
      if (!review.accepted) throw new Error("The user declined this App task data. It was not admitted or learned.");
      signal.throwIfAborted(); mcp.requireInteractionOrigin(origin);
      const store = new McpAppArtifactStore(repository.brainDirectory(origin.brainId), origin.brainId, {
        signal, admit: async bytes => { if (bytes > freemem()) throw new Error("App task data awaits physical transfer RAM."); },
        checkDisk: bytes => requireDiskWrite(repository.brainDirectory(origin.brainId), { operationWriteBytes: bytes }).then(() => undefined)
      });
      // No writer reacquisition, implicit Load, fake tool result or hidden
      // future prompt. Actual ordinary native admission is a separate gate.
      const receipt = await store.queueObservation(request.view.id, request.captureSha256, {
        brainId: origin.brainId, serverId: origin.serverId, serverLabel: origin.serverLabel, endpoint: origin.endpoint
      }, review.reviewId, request.data, Math.floor(freemem() / 100));
      mcpAppObservationDelivery?.notify(origin.brainId); return receipt;
    },
    currentOrigin: (brainId, serverId) => { service.requireInstanceLoaded(brainId); return mcp.currentAppOrigin(brainId, serverId); }
  });
  mcpAppService = mcpApps; mcp.setAppHost(mcpApps);
  const evolution = new EvolutionController(repository, tools, engine);
  evolution.setNativeEvolutionInstaller((selection, operationId, context) => service.installNativeEvolutionSelection(selection, operationId, context));
  evolution.setMiniFactorInstaller((selection, context) => service.installMiniFactorCandidate(selection, context));
  evolution.setMiniFactorRecovery(attempt => service.recoverMiniFactorInstallation(attempt));
  evolution.setMiniNapInstaller((selection, context) => service.installMiniNapCandidate(selection, context));
  evolution.setMiniNapRecovery(attempt => service.recoverMiniNapInstallation(attempt));
  const questions = new UserQuestionService({
    brainDirectory: async id => { await repository.get(id); return repository.brainDirectory(id); },
    onError: (error, brainId) => console.error(`Question state for ${brainId}:`, error)
  });
  questionService = questions;
  questionDelivery = new UserQuestionDelivery(questions, service, error => console.error("Question answer delivery:", error));
  tools.setQuestionService(questions);
  const questionOwners = (await repository.list()).map(brain => brain.id);
  await questions.recover(questionOwners);
  for (const id of questionOwners) await questionDelivery.recover(id).catch(error => console.error("Question recovery:", error));
  const actions = new ChatActionController(service, tools, evolution);
  let studioConfiguration: StudioSettingsService | undefined;
  const workspaceControls = new ChatWorkspaceControlService(join(deviceDataRoot, "workspace-controls"), repository, service, async request => {
    for (const id of request.parentIds) {
      if (actions.isBusy(id) || jobs.list(id).some(job => ["queued", "running", "cancelling"].includes(job.state))) {
        throw new Error("Pause the parent's active chat or learning job before confirming this merge.");
      }
    }
    await Promise.all(request.parentIds.map(id => idleCognition?.cancelActive(id)));
  }, Date.now, { waitForQuiescent: (id, signal) => actions.waitForQuiescent(id, signal),
    onSettingsApplied: (id, operation) => studioConfiguration?.notifyChanged(id, operation) });
  workspaceControlRuntime = workspaceControls;
  tools.setWorkspaceControls(workspaceControls);
  actions.on("event", (event: import("../shared/types").ActionEvent) => osWork.observeActionEvent(event));
  actions.on("event", (event: import("../shared/types").ActionEvent) => {
    // Lifecycle metadata only. Reading private content still requires the
    // module's declared host tool and the instance's current permission.
    const data = { id: event.id, kind: event.action.kind, state: event.state, updatedAt: event.updatedAt };
    void runtimeModules.dispatchEvent(event.brainId, { topic: "chat.action",
      eventId: createHash("sha256").update(JSON.stringify(data)).digest("hex"), data })
      .catch(error => console.error("Plugin runtime action event:", error));
  });
  const directions = new SteerDirectionsService({
    brainDirectory: id => repository.brainDirectory(id),
    reserveWrite: (root, bytes) => requireDiskWrite(root, { operationWriteBytes: bytes }).then(() => undefined),
    admit: async bytes => { if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > Math.min(freemem(), getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) / 4) throw new Error("Steering history awaits enough physical transfer memory."); },
    onError: (error, id) => console.error(`Steering presentation history for ${id}:`, error)
  });
  actions.setSteerDirections(directions);
  actions.setImaginationObserver((event, job) => {
    const origin = mainImaginationCaptureOrigin(event);
    if (event.neuralActionId) mediaArtifacts!.noteCaptureOrigin(`action:${event.brainId}:${event.neuralActionId}`, origin);
    if (job && !["complete", "failed", "cancelled"].includes(job.state)) mediaArtifacts!.noteCaptureOrigin(`job:${job.brainId}:${job.id}`, origin);
  });
  service.onInstanceLifecycle(state => { if (state.phase === "loaded") { imaginationCapture.activate(state.brainId); imaginationAssemblyRuntime?.activate(state.brainId); } });
  service.addInstanceSuspendBoundary(async id => { await imaginationAssemblyRuntime?.release(id, false); await imaginationCapture.release(id); mediaArtifacts!.releaseCaptureOrigins(id); });
  service.addInstanceRecoveryBoundary(async id => { await imaginationAssemblyRuntime?.release(id); await imaginationCapture.release(id); });
  actions.setChatSuspensionRecorder(async (receipt, source) => {
    const root = repository.brainDirectory(receipt.brainId), bytes = Buffer.byteLength(JSON.stringify({ receipt, source }));
    if (bytes * 4 > Math.min(freemem(), getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed)) throw new Error("Suspension display history awaits transfer memory.");
    await requireDiskWrite(root, { operationWriteBytes: bytes + 65536 });
    await persistChatHostSuspension(root, receipt, source);
  });
  service.addInstanceRecoveryBoundary(async id => { directions.forget(id); });
  actions.setWarmTaskAttachmentTransfer((request, signal) => continuedTaskAttachments.transfer(request, signal));
  const appObservationDelivery = new McpAppObservationDelivery({
    store: id => new McpAppArtifactStore(repository.brainDirectory(id), id, {
      admit: async bytes => { if (bytes > freemem()) throw new Error("App observation awaits physical transfer RAM."); },
      checkDisk: bytes => requireDiskWrite(repository.brainDirectory(id), { operationWriteBytes: bytes }).then(() => undefined)
    }),
    directory: id => repository.brainDirectory(id),
    requireLoaded: id => service.requireInstanceLoaded(id),
    requireSource: record => {
      const current = mcp.currentAppOrigin(record.source.brainId, record.source.serverId);
      if (current.endpoint !== record.source.endpoint) throw new Error("The App observation source changed; review it before continuing.");
    },
    withWriter: (id, task, signal) => withBrainWrite(repository, id, task, signal),
    frontier: (id, path, signal, boundary) => engine!.appObservationFrontier(id, path, signal, boundary),
    admit: (input, path, signal, boundary) => engine!.admitAppObservation(input, path, signal, boundary),
    followup: (id, input, turnId, proof, signal) => actions.send(id, input, signal, turnId, undefined, undefined, proof),
    consumeFollowup: (result, consume) => consumeInternalChatOutput("mcp-app-followup", result, service, consume),
    ownerReleased: async id => {
      engine!.holdInstanceDispatch(id);
      await service.instanceLifecycle.confirmedNativeOwnerRelease(id);
      suspendMcpForNativeOwnerRelease(service, mcp, id);
    },
    publish: event => mcpApps.publishObservation(event)
  });
  mcpAppObservationDelivery = appObservationDelivery;
  service.onInstanceLifecycle(state => { if (state.phase === "loaded") appObservationDelivery.notify(state.brainId); });
  engine.on("activity", (event: import("./engineSupervisor").EngineActivityTransition) => {
    if (["complete", "failed", "cancelled"].includes(event.state) && !["app_observation_frontier", "admit_app_observation"].includes(event.method)) appObservationDelivery.retryWaiting();
  });
  actions.on("stream", (event: import("../shared/types").ChatStreamEvent) => {
    if (event.type !== "chat-reply-committed" || !event.humanMessage.inputProvenance) return;
    const store = new McpAppArtifactStore(repository.brainDirectory(event.brainId), event.brainId);
    void store.reconcileFollowup(event.humanMessage).then(receipt => {
      if (receipt) { mcpApps.publishObservation({ brainId: event.brainId, artifactId: receipt.artifactId, receipt }); appObservationDelivery.notify(event.brainId); }
    }).catch(error => console.error("App follow-up reconciliation:", error));
  });
  const learning: LearningCoordinator = new LearningCoordinator({
    brainDirectory: async id => { await repository.get(id); return repository.brainDirectory(id); },
    requireLoaded: (id, turnId) => service.requireInstanceLoaded(id, turnId),
    authorize: async (id, kind) => {
      const toolId = kind === "fact-check" ? "data.fact-check" : "data.learn";
      const permission = (await service.listToolPermissions(id)).find(row => row.toolId === toolId);
      if (!permission || permission.level === "off") throw new Error(`${toolId === "data.learn" ? "Learning" : "Fact Check"} is disabled for this instance. Change its access setting before starting or resuming work.`);
    },
    reserveWrite: async (directory, bytes) => { await requireDiskWrite(directory, { operationWriteBytes: bytes }); },
    manifest: (id, manifestId) => service.datasets.manifest(id, manifestId),
    prepare: (id, paths, signal) => service.previewDataset(id, paths, { signal }),
    selectedResources: buildSelections,
    ingest: (id, manifestId, epochs, control) => service.ingestManifest(id, manifestId, "encode", control.cancelled,
      (progress, label, detail) => control.progress(progress, label, detail?.coverage), false, epochs, false, control.jobId, control.signal, undefined, false, true),
    crawl: (request, control, policy) => service.crawlWeb(request, control.cancelled, control.progress, control.signal, control.jobId, policy, true),
    questions,
    teachCapabilities: (brainId, pack, signal) => service.teachSupplementaryCapabilities(brainId, pack, signal),
    assess: async (workspace, claim, signal) => {
      let turn = factCheckNativeTask(workspace, claim);
      const inherited = workspace.task.retainedNativeTurn && workspace.task.inheritedFrom?.executionId;
      const continuation = inherited ? await service.instanceInheritedResumePresentation(workspace.task.brainId, inherited)
        : await service.instanceResumePresentation(workspace.task.brainId);
      if (continuation) {
        const binding = await learning.executionContext(workspace.task.brainId, continuation.frontier.turnId);
        if (continuation.hostAttached || binding?.taskId !== workspace.task.id || binding.claimId !== claim.id) throw new Error("Another retained native task must resume first.");
        turn = { turnId: continuation.frontier.turnId, input: continuation.input };
      }
      await learning.bindNativeTurn(workspace.task.brainId, workspace.task.id, turn.turnId, claim.id, createHash("sha256").update(turn.input).digest("hex"));
      const result = await actions.send(workspace.task.brainId, turn.input, signal, turn.turnId, undefined, continuation ?? undefined);
      await consumeInternalChatOutput("learning-assessment", result, service, async actual => {
        const receipt = committedNativeLearningTask(actual, turn);
        const bound = { ...receipt, policySha256: workspace.task.retainedNativeTurn?.policySha256 ?? workspace.task.policy.sha256 };
        await learning.recordNativeAssessment(workspace.task.brainId, workspace.task.id, claim.id, bound); return bound;
      });
      // Only an actual data.fact-check.record action writes a finding. Plain
      // prose is not parsed into a claimed truth or fabricated verification.
      return undefined;
    },
    followInstructions: async (task, signal) => {
      let turn = specificLearnNativeTask(task);
      const inherited = task.retainedNativeTurn && task.inheritedFrom?.executionId;
      const continuation = inherited ? await service.instanceInheritedResumePresentation(task.brainId, inherited)
        : await service.instanceResumePresentation(task.brainId);
      if (continuation) {
        const binding = await learning.executionContext(task.brainId, continuation.frontier.turnId);
        if (continuation.hostAttached || binding?.taskId !== task.id || binding.claimId) throw new Error("Another retained native task must resume first.");
        turn = { turnId: continuation.frontier.turnId, input: continuation.input };
      }
      await learning.bindNativeTurn(task.brainId, task.id, turn.turnId, undefined, createHash("sha256").update(turn.input).digest("hex"));
      const result = await actions.send(task.brainId, turn.input, signal, turn.turnId, undefined, continuation ?? undefined);
      return consumeInternalChatOutput("learning-instructions", result, service, async actual =>
        ({ ...committedNativeLearningTask(actual, turn), policySha256: task.retainedNativeTurn?.policySha256 ?? task.policy.sha256 }));
    },
    onError: error => console.error("Learning workspace:", error)
  });
  learningCoordinator = learning;
  const clock = createClockRuntime({ repository, service, actions, tools,
    isLearning: id => jobs.isLearning(id) || initialization.isBusy() || learning.isLearning(id),
    checkResources: (id, bytes, purpose) => checkHostToolResources(id, bytes, purpose),
    reserveWrite: async (root, bytes) => { await requireDiskWrite(root, { operationWriteBytes: bytes }); },
    notify: occurrence => {
      if (!Notification.isSupported()) throw new Error("Desktop notifications are unavailable on this host.");
      const notification = new Notification({ title: occurrence.label, body: occurrence.input
        ? `${occurrence.input.slice(0, 160)}${occurrence.input.length > 160 ? "…" : ""}` : "Timer elapsed.", silent: false });
      notification.on("click", () => { void showOrCreateMainWindow(); }); notification.show();
    },
    onError: (error, id) => console.error(`Clock workspace ${id}:`, error)
  });
  clock.setSelfWaitListener(async (id, wait, originTurnId) => { await actions.requestSelfWait(id, wait.id, originTurnId); });
  const hostToolMemoryReading = async (brainId: string, childPids: readonly number[] = []) => {
    const brain = await repository.get(brainId, false), envelope = await resourcePlanner.reviewedRamEnvelope(brain.config);
    registry.requireSynchronized();
    const residency = await makeRuntimeResidency(brainId, childPids)();
    registry.requireSynchronized();
    const current = registry.status(), input = { brainId, residency, registry: current,
      ownerMaximumBytes: envelope.systemRamBudgetBytes,
      freeBytes: Math.min(envelope.availableSafeRamBytes, Math.max(0, freemem() - envelope.ramReserveBytes)),
      heapAvailableBytes: Math.max(0, getHeapStatistics().heap_size_limit - process.memoryUsage().heapUsed) };
    // Resource arithmetic is not permission: each caller already owns its
    // action/review policy. Compiled routines and exact saved-file review may
    // run while Unloaded without implicitly acquiring a neural owner.
    return current.activeRuntimeBudgets.some(row => row.brainId === brainId)
      ? sharedHostMemoryReading(input) : sharedHostDetachedMemoryReading(input);
  };
  const checkHostToolResources = async (brainId: string, bytes: number, _purpose?: string, childPids: readonly number[] = []): Promise<void> => {
    requireSharedHostMemoryHeadroom(bytes, await hostToolMemoryReading(brainId, childPids), undefined, brainId);
  };
  const systemApps = new SystemAppsService({ checkResources: async (id, bytes, purpose, pids) => {
    await checkHostToolResources(id, bytes, purpose, pids);
    await integrationResources.admit(id, bytes, purpose);
  } });
  tools.setSystemAppsService({ list: (id, signal, requireCurrent) => integrationResources.run(id, signal,
    () => systemApps.list(id, signal, requireCurrent)) });
  const triggers = new TriggerWatchService({ clock, tools,
    sourceRevision: triggerSourceAuthority({ permissions: id => service.listToolPermissions(id),
      descriptions: id => service.describeTools(id), mcpIdentity: (id, toolId) => mcp.triggerSourceIdentity(id, toolId),
      pluginInvocation: invocation => plugins.resolve(invocation) }),
    authority: async id => {
      const permission = (await service.listToolPermissions(id)).find(row => row.toolId === "studio.schedule");
      return { enabled: !!permission && permission.level !== "off", revision: createHash("sha256").update(JSON.stringify(permission ?
        { toolId: "studio.schedule", level: permission.level, revision: permission.revision ?? 0, updatedAt: permission.updatedAt } : { toolId: "studio.schedule", level: "off" })).digest("hex") };
    },
    admissionOpen: () => { try { service.requireRuntimeAdmissionOpen(); portableWorkspace.assertRuntimeAllowed(); return true; } catch { return false; } },
    checkResources: checkHostToolResources,
    onError: (error, id) => console.error(`Event source ${id}: ${error.message}`)
  });
  triggerWatchRuntime = triggers;
  const modelTools = new ModelToolService({ plugins, runtime: runtimeModules,
    brainRoot: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    checkResources: checkHostToolResources,
    reserveWrite: async (directory, bytes) => { await requireDiskWrite(directory, { operationWriteBytes: bytes }); },
    permissions: id => service.listToolPermissions(id),
    ensurePermission: (id, toolId, level, requestId, label) => service.ensureToolPermission(id, toolId, level, requestId, label)
  });
  tools.setModelToolService(modelTools);
  clock.setWatchSourcesProvider(async id => {
    const described = await service.describeTools(id), permissions = await service.listToolPermissions(id);
    const output = { format: "omni-event-watch-sources", version: 1, processResidentRequired: true,
      schema: triggerScheduleActionSchemas().watch,
      sources: [
        { kind: "event", description: "Receive a named topic from studio.schedule.signal or an authorized full-app integration publisher." },
        { kind: "tool", description: "Poll an existing permissioned tool, MCP integration, or custom tool/script. Use its actual registered schema, result paths, optional JSON decoding, stable item IDs and cursor." },
        { kind: "app", description: "Observe matching process births/exits on this host. Inspect system.apps.list for actual app names/paths; this does not inspect window contents." }
      ],
      tools: described.tools.filter(tool => tool.source !== "unregistered").map(tool => ({ ...tool,
        permission: permissions.find(permission => permission.toolId === tool.id)?.level ?? "off" })) };
    await checkHostToolResources(id, Buffer.byteLength(JSON.stringify(output)) * 8 + 65536, "describe available event sources");
    return output;
  });
  service.onToolPermissionChanged(({ brainId }) => { void triggers.permissionChanged(brainId).catch(error => console.error("Event source authority:", error)); });
  service.addInstanceRecoveryBoundary(id => triggers.forget(id));
  service.onInstanceLifecycle(state => {
    if (["loaded", "unloaded", "suspended"].includes(state.phase)) void triggers.recover([state.brainId]).catch(error => console.error("Event source recovery:", error));
  });
  const fileTools = new FileToolService({
    root: async id => { service.requireRuntimeAdmissionOpen(); await repository.get(id, false); return repository.brainDirectory(id); },
    readTask: (id, turnId, attachmentId, offset, bytes, signal) => continuedTaskAttachments.readForTask(id, turnId, attachmentId, offset, bytes, signal),
    attachmentPermission: async (id, signal) => {
      signal.throwIfAborted();
      const permission = (await service.listToolPermissions(id)).find(row => row.toolId === "task.attachments");
      signal.throwIfAborted();
      if (!permission || permission.level === "off") throw new Error("Current-task attachment access is disabled for this instance.");
      return createHash("sha256").update(JSON.stringify({ toolId: permission.toolId, level: permission.level,
        revision: permission.revision ?? 0, updatedAt: permission.updatedAt ?? null })).digest("hex");
    },
    assertTaskSource: async (id, turnId, source, signal) => {
      signal.throwIfAborted();
      const references = await continuedTaskAttachments.listForTurn(id, turnId, signal);
      const current = references.find(row => row.attachmentId === source.attachmentId);
      if (source.kind !== "task-attachment" || !current || current.contentSha256 !== source.contentSha256 ||
          current.manifestSha256 !== source.manifestSha256 || current.bytes !== source.bytes)
        throw new Error("The current task no longer owns this exact imported file.");
      signal.throwIfAborted();
    },
    checkResources: checkHostToolResources,
    publishOutput: (id, turnId, requestId, input, signal, assertCurrent) =>
      taskAttachments.publishOutputFile(id, turnId, requestId, input, signal, assertCurrent),
    reserveWrite: async (root, bytes) => { await requireDiskWrite(root, { operationWriteBytes: bytes }); }
  });
  tools.setFileToolService(fileTools); fileToolRuntime = fileTools;
  service.onToolPermissionChanged(({ brainId }) => { fileTools.cancelBrain(brainId);
    void fileTools.settle(brainId).catch(error => console.error("File-tool permission retirement:", error)); });
  service.addInstanceSuspendBoundary(id => fileTools.forget(id));
  service.addInstanceRecoveryBoundary(id => fileTools.forget(id));
  const mcpRoots = new McpRootsService({ directory: join(deviceDataRoot, "mcp-roots"),
    connection: (id, serverId) => mcp.hostConnection(id, serverId), requireConnection: connection => mcp.requireHostConnection(connection),
    filePolicy: async (id, signal) => {
      signal.throwIfAborted(); const row = (await service.listToolPermissions(id)).find(value => value.toolId === "system.files"); signal.throwIfAborted();
      return { level: row?.level ?? "off", revision: createHash("sha256").update(JSON.stringify({ toolId: "system.files", level: row?.level ?? "off",
        revision: row?.revision ?? 0, updatedAt: row?.updatedAt ?? null })).digest("hex") };
    },
    approve: (connection, review, signal) => mcpInteractions.confirmRoots(connection, review, signal),
    admit: (bytes, id) => checkHostToolResources(id, bytes, "bounded MCP root disclosure"),
    checkDisk: async bytes => { await requireDiskWrite(deviceDataRoot, { operationWriteBytes: bytes }); },
    notify: connection => mcp.notifyRootsChanged(connection)
  });
  const mcpDiagnostics = new McpDiagnosticService({ requireAccess: origin => mcp.requireInteractionOrigin(origin),
    knownSecrets: origin => mcp.knownOperationalSecrets(origin), admit: (bytes, id) => checkHostToolResources(id, bytes, "bounded MCP diagnostics") });
  mcpRootsRuntime = mcpRoots; mcpDiagnosticsRuntime = mcpDiagnostics;
  mcp.setStandardHostServices({ roots: (origin, signal) => mcpRoots.list(origin, signal),
    log: async (origin, params, signal) => { await mcpDiagnostics.receive(origin, params, signal); },
    connectionRetired: (id, serverId) => { void mcpRoots.revokeConnection(id, serverId)
      .catch(error => console.error("MCP source root-disclosure retirement:", error)); } });
  service.onToolPermissionChanged(({ brainId, toolId }) => { if (toolId === "system.files")
    void mcpRoots.revokeBrain(brainId).catch(error => console.error("MCP root disclosure revocation:", error)); });
  service.addInstanceSuspendBoundary(id => mcpRoots.revokeBrain(id));
  service.addInstanceRecoveryBoundary(id => mcpRoots.revokeBrain(id));
  const sparseRead = <T>(id: string, method: string, params: Record<string, unknown>, signal: AbortSignal): Promise<T> =>
    engine!.request<T>(method, { ...params, brainId: id, storagePath: repository.brainDirectory(id) }, undefined, signal);
  const sparseSubstrate = new SparseSubstrateTransferService({
    brainDirectory: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    assertOwner: async id => { service.requireRuntimeAdmissionOpen(); await repository.get(id, false); },
    checkResources: checkHostToolResources,
    checkDisk: async (id, bytes) => { await requireDiskWrite(repository.brainDirectory(id), { operationWriteBytes: bytes }); },
    deferWrite: (id, operation, signal) => withBrainWrite(repository, id, operation, signal),
    assertLoadedBoundary: async id => {
      try { service.requireInstanceLoaded(id); }
      catch { throw new SparseTransferBoundaryError("Sparse import waits for explicit Load and a safe reply boundary.", "boundary-required"); }
    },
    selectedBundle: async (id, turnId, attachmentId, signal) => {
      const permission = (await service.listToolPermissions(id)).find(row => row.toolId === "task.attachments");
      if (!permission || permission.level === "off") throw new Error("Current-task attachment access is disabled.");
      const selected = await continuedTaskAttachments.resolveForTurn(id, turnId, attachmentId, signal);
      const root = repository.brainDirectory(id), path = resolve(root, ...selected.relativePath.split("/")), local = relative(root, path);
      if (selected.attachmentId !== attachmentId || !local || local.startsWith("..") || isAbsolute(local)) throw new Error("Sparse bundle attachment escaped its current task owner.");
      return { path, sha256: selected.contentSha256, bytes: selected.bytes };
    },
    native: {
      inspect: (id, query, signal) => sparseRead(id, "sparse_substrate_inspect", { query }, signal),
      export: (id, selection, destination, signal) => sparseRead(id, "sparse_substrate_export", { selection, destination }, signal),
      validateBundle: (id, bundlePath, bundleSha256, signal) => sparseRead(id, "sparse_substrate_validate_bundle", { bundlePath, bundleSha256 }, signal),
      prepare: (id, bundlePath, bundleSha256, destination, mode, signal) => sparseRead(id, "sparse_substrate_prepare", { bundlePath, bundleSha256, destination, mode }, signal),
      prepareRollback: (id, originalPlan, originalPlanSha256, receiptJson, receiptSha256, destination, signal) =>
        sparseRead(id, "sparse_substrate_prepare_rollback", { originalPlan, originalPlanSha256, receiptJson, receiptSha256, destination }, signal),
      head: (id, signal) => sparseRead(id, "sparse_substrate_head", {}, signal),
      apply: async (id, planPath, input, signal) => {
        try { return await engine!.applySparseSubstrate({ ...input, brainId: id, storagePath: repository.brainDirectory(id), planPath }, signal,
          () => service.requireInstanceLoaded(id)); }
        catch (error) { throw sparseSubstrateRpcError(error, id); }
      }
    },
    ownerReleased: async id => {
      engine!.holdInstanceDispatch(id);
      await service.instanceLifecycle.confirmedNativeOwnerRelease(id);
      suspendMcpForNativeOwnerRelease(service, mcp, id);
    }
  });
  sparseSubstrateRuntime = sparseSubstrate; tools.setSparseSubstrateService(sparseSubstrate);
  service.onToolPermissionChanged(({ brainId }) => { void sparseSubstrate.authorityChanged(brainId).catch(error => console.error("Sparse authority revocation:", error)); });
  service.addInstanceSuspendBoundary(id => sparseSubstrate.forget(id));
  service.addInstanceRecoveryBoundary(id => sparseSubstrate.forget(id));
  service.onInstanceLifecycle(state => { if (state.phase === "loaded") void sparseSubstrate.boundaryAvailable(state.brainId).catch(error => console.error("Sparse boundary:", error)); });
  engine.on("activity", (event: import("./engineSupervisor").EngineActivityTransition) => {
    if (event.brainId && ["complete", "failed", "cancelled"].includes(event.state) && !event.method.startsWith("sparse_substrate_")) {
      void sparseSubstrate.boundaryAvailable(event.brainId).catch(error => console.error("Sparse activity boundary:", error));
    }
  });
  const nativeCandidateTools = new NativeCandidateToolService({
    controller: evolution,
    deferWrite: (id, operation, signal) => withBrainWrite(repository, id, operation, signal),
    assertOwner: async id => { service.requireRuntimeAdmissionOpen(); await repository.get(id, false); },
    assertLoadedBoundary: async id => {
      service.requireRuntimeAdmissionOpen();
      // These main-only admission reads cannot start or Load a worker. Actual
      // dispatch separately binds the same child after acquiring its queue.
      if (!service.instanceLifecycle.isLoaded(id)) throw new NativeCandidateToolBoundaryError("waiting-load", "Native improvement waits for explicit Load.");
      if (!service.instanceLifecycle.canRun(id)) throw new NativeCandidateToolBoundaryError("waiting-boundary", "Continue the saved native turn before applying an improvement.");
      service.requireInstanceLoaded(id);
    },
    checkResources: checkHostToolResources
  });
  nativeCandidateToolRuntime = nativeCandidateTools; tools.setNativeCandidateToolService(nativeCandidateTools);
  const weightSpaceTools = new WeightSpaceToolService({
    candidates: nativeCandidateTools,
    job: (id, jobId) => evolution.nativeToolJob(id, jobId),
    assertOwner: async id => { service.requireRuntimeAdmissionOpen(); await repository.get(id, false); },
    assertLoadedBoundary: async id => {
      service.requireRuntimeAdmissionOpen(); service.requireInstanceLoaded(id);
    },
    checkResources: checkHostToolResources,
    inspect: (id, request, requestId, signal, beforeDispatch) => engine!.requestLoadedWeightInspection(
      { brainId: id, storagePath: repository.brainDirectory(id), ...request }, signal,
      { requestId, brainId: id, owner: "evolution", label: "Inspect native weights", beforeDispatch }),
    assist: operation => runWeightProgrammingHelper(operation, advice)
  });
  tools.setWeightSpaceToolService(weightSpaceTools);
  const nativeUnlearningSources = new NativeUnlearningSources({
    brainDirectory: id => repository.brainDirectory(id), fences: unlearningSourceFences,
    pause: id => service.pauseNativeUnlearningSources(id),
    waitOriginOutput: (id, turnId, signal) => service.waitNativeUnlearningOriginOutput(id, turnId, signal),
    deferWrite: (id, work, signal) => withBrainWrite(repository, id, work, signal), checkResources: checkHostToolResources,
    evidence: id => service.nativeUnlearningEvidenceStore(id),
    retireReferences: (id, turns) => service.retireNativeUnlearningSourceReferences(id, turns),
    native: (method, params, task, admission) => engine!.requestLoadedUnlearningSources(method, params, task.signal,
      { brainId: String(params.brainId), requestId: String(params.requestId), owner: "evolution", label: "Private unlearning source cleanup",
        beforeDispatch: task.requireCurrent, ...(admission ? { unlearningSourceAdmission: admission } : {}) }),
    beginNative: (params, task) => engine!.beginLoadedUnlearningSourceOperation(params, task.signal,
      { brainId: String(params.brainId), requestId: String(params.requestId), owner: "evolution", label: "Authorize private unlearning source cleanup",
        beforeDispatch: () => task.cleanupAuthority.assertCurrent() })
  });
  const nativeUnlearning = new NativeUnlearningService({
    weights: weightSpaceTools,
    deferWrite: (id, operation, signal) => withBrainWrite(repository, id, operation, signal),
    assertOwner: async id => { service.requireRuntimeAdmissionOpen(); await repository.get(id, false); },
    connectedMiniSourceOnly: async id => (await repository.get(id, false)).config.nativeArchitecture?.formatVersion === 9,
    connectedMiniFactorEvaluationReady: async id => {
      const saved = await repository.readConnectedMiniLifecycleSource(id);
      return saved?.napEvaluationRegistered === true && !saved.suspendedCheckpointId;
    },
    submitConnectedMiniFactor: (id, requestId, weightPatch, provenance, operand, signal, authority) => {
      const admission = nativeUnlearningSources.admissionFor(authority);
      if (!admission) throw new Error("Connected Mini forgetting lost its settled private source grant.");
      return nativeCandidateTools.execute(id, "propose", { candidateKind: "weights",
        objective: "Explicit private same-brain unlearning attempt", recursive: false, weightPatch, provenance },
        requestId, signal, authority, undefined, { operand, admission });
    },
    reloadedConnectedMiniForgetting: (id, job, operationId, targetSha256, topicSha256) =>
      evolution.reloadedConnectedMiniForgetting(id, job, operationId, targetSha256, topicSha256),
    assertLoadedBoundary: async id => {
      service.requireRuntimeAdmissionOpen(); service.requireInstanceLoaded(id);
      if (!service.instanceLifecycle.canRun(id)) throw new Error("Continue the saved native turn before unlearning.");
    },
    checkResources: checkHostToolResources,
    program: (id, requestId, input, signal, beforeDispatch, authority) => engine!.requestLoadedWeightProgramming("weight_program",
      { brainId: id, requestId, ...input }, signal,
      { brainId: id, requestId, owner: "evolution", label: input.stage === "verify" ? "Private native recall check" : "Private native weight investigation", beforeDispatch,
        unlearningSourceAdmission: nativeUnlearningSources.admissionFor(authority) }),
    clearContext: (id, requestId, phase, signal, beforeDispatch, authority) => engine!.requestLoadedWeightProgramming("weight_clear_context",
      { brainId: id, requestId, phase }, signal,
      { brainId: id, requestId, owner: "evolution", label: "Clear native unlearning attention", beforeDispatch,
        unlearningSourceAdmission: nativeUnlearningSources.admissionFor(authority) }),
    questions, sources: nativeUnlearningSources,
    waitForCandidate: (id, jobId, signal) => nativeCandidateTools.waitForTerminal(id, jobId, signal),
    stopCandidate: (id, jobId, requestId, authority) => nativeCandidateTools.execute(id, "native-stop", { jobId }, requestId,
      authority.signal, authority),
    retainsCandidate: (id, jobId, replacement) => nativeCandidateTools.retainsJobForRuntimeReplacement(id, jobId, replacement),
    changed: job => actions.observeNativeUnlearning(job)
  });
  nativeUnlearningRuntime = nativeUnlearning; tools.setNativeUnlearningService(nativeUnlearning);
  service.setNativeUnlearningChatBoundary(nativeUnlearning);
  service.onToolPermissionChanged(({ brainId }) => { void nativeUnlearning.authorityChanged(brainId).catch(error => console.error("Native unlearning authority:", error)); });
  service.addInstanceSuspendBoundary((id, _report, replacement) => nativeUnlearning.forgetForRuntimeReplacement(id, replacement));
  service.addInstanceRecoveryBoundary((id, replacement) => nativeUnlearning.forgetForRuntimeReplacement(id, replacement));
  service.onToolPermissionChanged(({ brainId }) => { void nativeCandidateTools.authorityChanged(brainId).catch(error => console.error("Native candidate authority:", error)); });
  service.addInstanceSuspendBoundary((id, _report, replacement) => nativeCandidateTools.forgetForRuntimeReplacement(id, replacement));
  service.addInstanceRecoveryBoundary((id, replacement) => nativeCandidateTools.forgetForRuntimeReplacement(id, replacement));
  service.onInstanceLifecycle(state => {
    if (state.phase === "loaded") void nativeCandidateTools.boundaryAvailable(state.brainId).catch(error => console.error("Native candidate boundary:", error));
  });
  engine.on("activity", (event: import("./engineSupervisor").EngineActivityTransition) => {
    if (event.brainId && ["complete", "failed", "cancelled"].includes(event.state) && !event.method.startsWith("evolution."))
      void nativeCandidateTools.boundaryAvailable(event.brainId).catch(error => console.error("Native candidate activity boundary:", error));
  });
  const localTeacher = new LocalTeacherService({
    brainDirectory: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    readAccelerationEnabled: () => interfaceSettings.accelerationEnabled(),
    currentPermission: async id => { const row = (await service.listToolPermissions(id)).find(value => value.toolId === "data.distill-local");
      return { level: row?.level ?? "off", revision: createHash("sha256").update(JSON.stringify({ id: "data.distill-local", level: row?.level ?? "off", revision: row?.revision ?? 0, updatedAt: row?.updatedAt ?? null })).digest("hex") }; },
    selectFiles: async request => {
      const runtime = await dialog.showOpenDialog({ title: `Select installed ${request.runner} · its --help will be executed without a model`, properties: ["openFile"] });
      if (runtime.canceled || !runtime.filePaths[0]) return null;
      const model = await dialog.showOpenDialog({ title: "Select local GGUF teacher · no download or Omni identity replacement", properties: ["openFile"], filters: [{ name: "GGUF", extensions: ["gguf"] }] });
      return model.canceled || !model.filePaths[0] ? null : { runtimePath: runtime.filePaths[0], modelPath: model.filePaths[0] };
    },
    requireLoaded: id => service.requireInstanceLoaded(id), isLoaded: async id => (await service.instanceStatus(id)).phase === "loaded",
    measurements: async (id, childPids = []) => {
      const reading = await hostToolMemoryReading(id, childPids);
      return { appFamilyResidentBytes: reading.residentBytes, selectedRamCeilingBytes: reading.ceilingBytes,
        physicalFreeBytes: reading.freeBytes, logicalCpuCount: cpus().length }; },
    checkMetadata: (id, bytes, pids) => checkHostToolResources(id, bytes, "local teacher source/protocol metadata", pids),
    reserveWrite: async (root, bytes) => { await requireDiskWrite(root, { operationWriteBytes: bytes }); },
    withBrainWrite: (id, work, signal) => withBrainWrite(repository, id, work, signal), withHostCompute: (context, signal, work) => engine!.withHostCompute(context, signal, work),
    previewDataset: (id, paths, signal) => service.previewDataset(id, paths, { signal }), learning,
    onError: (error, id) => console.error(`Local teacher ${id ?? ""}:`, error)
  });
  localTeacherRuntime = localTeacher; tools.setLocalTeacherService(localTeacher);
  localTeacher.subscribe(event => { if (mainWindow && !mainWindow.isDestroyed()) mainWindow.webContents.send(IPC.localTeacher.event, event); });
  localTeacher.subscribeSelection(event => { if (mainWindow && !mainWindow.isDestroyed()) mainWindow.webContents.send(IPC.localTeacher.selectionEvent, event); });
  service.onToolPermissionChanged(({ brainId, toolId }) => { if (toolId === "data.distill-local") localTeacher.permissionChanged(brainId); });
  service.addInstanceSuspendBoundary(async id => { await localTeacher.forget(id); });
  service.addInstanceRecoveryBoundary(id => localTeacher.forget(id));
  service.onInstanceLifecycle(state => { if (state.phase === "loaded") void localTeacher.resumeAfterLoad(state.brainId).catch(error => console.error("Local teacher Load continuation:", error)); });
  for (const id of questionOwners) await localTeacher.recover(id).catch(error => console.error("Local teacher recovery:", error));
  const automations = createAutomationRuntime({ repository, service, tools, clock,
    checkResources: checkHostToolResources,
    reserveWrite: async (root, bytes) => { await requireDiskWrite(root, { operationWriteBytes: bytes }); },
    onError: (error, id) => console.error(`Action files ${id}:`, error)
  });
  const imaginationAssembly = new ImaginationAssemblyService({
    brainDirectory: id => repository.brainDirectory(id),
    snapshotDatabase: (id, recordingId, revision, destination) => imaginationCapture.snapshotTimelineDatabase(id, recordingId, revision, destination),
    prepareRuntime: (signal, onProgress) => new VideoRuntimeProvisioner({ cacheRoot: videoRuntimeCacheRoot, onProgress }).prepare(signal),
    checkResources: (id, bytes, pids) => checkHostToolResources(id, bytes, "delivered timeline replay", pids),
    reserve: (root, bytes) => requireDiskWrite(root, { operationWriteBytes: bytes }).then(() => undefined),
    mediaUrl: (id, sha, mime) => mediaArtifacts!.leaseReplay(id, sha, mime),
    presentationRefreshHz: () => screen.getPrimaryDisplay().displayFrequency
  });
  imaginationAssemblyRuntime = imaginationAssembly;
  const clipboard = new ClipboardService({
    brainDirectory: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    assertBrainOwner: async id => { await repository.get(id, false); },
    requireActiveOwner: async id => { if ((await service.instanceStatus(id)).phase !== "loaded") throw new Error("Load this instance explicitly before clipboard access; no automatic Load was attempted."); },
    currentPermission: async (id, toolId) => {
      const row = (await service.listToolPermissions(id)).find(permission => permission.toolId === toolId);
      return { level: row?.level ?? "off", revision: createHash("sha256").update(JSON.stringify({ toolId,
        level: row?.level ?? "off", updatedAt: row?.updatedAt ?? null, revision: row?.revision ?? 0 })).digest("hex") };
    },
    checkResources: checkHostToolResources,
    reserveWrite: async (root, bytes) => { await requireDiskWrite(root, { operationWriteBytes: bytes }); },
    host: new SystemClipboardHostAdapter(),
    onError: (error, id) => console.error(`Clipboard holder ${id}:`, error)
  });
  tools.setClipboardService(clipboard); clipboardRuntime = clipboard;
  service.onToolPermissionChanged(({ brainId, toolId }) => clipboard.permissionChanged(brainId, toolId));
  service.addInstanceSuspendBoundary(async brainId => { await clipboard.forget(brainId); });
  service.addInstanceRecoveryBoundary(id => clipboard.forget(id));
  const processMemory = new ProcessMemoryService({
    installationDirectory: join(deviceDataRoot, "host-process-access"),
    assertBrainOwner: async id => { await repository.get(id, false); },
    requireActiveOwner: async id => { if ((await service.instanceStatus(id)).phase !== "loaded") throw new Error("Load this instance explicitly before process-memory access; no automatic Load was attempted."); },
    currentPermission: async id => {
      const row = (await service.listToolPermissions(id)).find(permission => permission.toolId === "system.memory");
      return { level: row?.level ?? "off", revision: createHash("sha256").update(JSON.stringify({ toolId: "system.memory",
        level: row?.level ?? "off", updatedAt: row?.updatedAt ?? null, revision: row?.revision ?? 0 })).digest("hex") };
    },
    protectedPids: () => [...app.getAppMetrics().map(metric => metric.pid), process.pid, ...(engine?.managedProcessIds ?? []), ...clipboardHostHelperPids(), ...processMemoryHelperPids()],
    checkResources: checkHostToolResources,
    reserveWrite: async bytes => { await requireDiskWrite(deviceDataRoot, { operationWriteBytes: bytes }); },
    run: (request, context) => runProcessMemoryHelper(processMemoryLaunch({ appPath, resourcesPath: process.resourcesPath,
      packagedRequired: app.isPackaged || process.env.OMNI_PACKAGED_ENGINE_REQUIRED === "1" }), request, context)
  });
  const memoryAuthority = new AsyncLocalStorage<{ brainId: string; assertCurrent(): Promise<void>;
    nativeOwner?: { turnId: string; neuralActionId: string } }>();
  const memoryWorkspace = new ProcessMemoryWorkspace({
    brainDirectory: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    adapter: processMemory,
    assertCurrent: async (id, signal, kind) => {
      const owner = memoryAuthority.getStore();
      if (!owner || owner.brainId !== id) throw new Error("The memory workspace has no exact current tool execution owner.");
      signal.throwIfAborted(); await owner.assertCurrent();
      service.requireRuntimeAdmissionOpen(); portableWorkspace.assertRuntimeAllowed();
      if (kind === "live") service.requireInstanceLoaded(id);
      signal.throwIfAborted();
    },
    admit: (id, bytes) => runtimeMemory.admitTransfer(id, bytes),
    reserveWrite: async (root, bytes) => { await requireDiskWrite(root, { operationWriteBytes: bytes }); },
    exactContext: async (id, source, signal) => {
      const owner = memoryAuthority.getStore();
      if (!owner || owner.brainId !== id) throw new Error("Exact memory context has no current approved invocation owner.");
      await owner.assertCurrent(); signal.throwIfAborted();
      if (!owner.nativeOwner) return { receiver: "native-exact-context-v1", state: "unavailable", requestId: source.requestId,
        snapshotId: source.snapshotId, snapshotSha256: source.snapshotSha256, encodedBytes: source.encodedBytes,
        requiredTokens: source.encodedBytes, remainingTokens: 0, contextRevision: "no-current-native-action",
        exactValues: false, reason: "Full memory context requires an actual current native action/reply owner; retained segmented tools remain available." };
      return admitProcessMemoryExactContext({ stagingRoot: exactMemoryContextRoot,
        assertCurrent: async (expected, checkedSignal) => {
          const current = memoryAuthority.getStore();
          if (current !== owner || expected.brainId !== id || expected.turnId !== owner.nativeOwner!.turnId ||
              expected.neuralActionId !== owner.nativeOwner!.neuralActionId) throw new Error("Exact memory context belongs to a different current native invocation.");
          checkedSignal.throwIfAborted(); await current.assertCurrent(); service.requireInstanceLoaded(id); checkedSignal.throwIfAborted();
        },
        admit: (brainId, bytes) => runtimeMemory.admitTransfer(brainId, bytes),
        reserveWrite: async (root, bytes) => { await requireDiskWrite(root, { operationWriteBytes: bytes }); },
        receive: (input, checkedSignal) => engine!.admitExactMemoryContext(input, checkedSignal)
      }, { brainId: id, ...owner.nativeOwner }, source, signal);
    }
  });
  tools.setProcessMemoryService({ execute: async (id, action, args, requestId, signal, assertCurrent, nativeOwner) => {
    if (!(PROCESS_MEMORY_WORKSPACE_ACTIONS as readonly string[]).includes(action))
      return processMemory.execute(id, action, args, requestId, signal);
    if (!assertCurrent) throw new Error("The DMA workspace requires its current approved tool authority.");
    return integrationResources.run(id, signal, async () => {
      // One output page can contain exact typed values and a base64 copy.
      // Keep a bounded result escrow through the returned tool dispatch.
      await integrationResources.admit(id, 12 * 1024 * 1024, "bounded DMA workspace result");
      return memoryAuthority.run({ brainId: id, assertCurrent, ...(nativeOwner ? { nativeOwner } : {}) }, () => memoryWorkspace.execute(id, action, args, requestId, signal));
    });
  } });
  processMemoryRuntime = processMemory; processMemoryWorkspaceRuntime = memoryWorkspace;
  service.onToolPermissionChanged(({ brainId, toolId }) => { if (toolId === "system.memory") processMemory.permissionChanged(brainId); });
  service.addInstanceSuspendBoundary(async brainId => { await memoryWorkspace.forget(brainId); await processMemory.forget(brainId); });
  service.addInstanceRecoveryBoundary(async id => { await memoryWorkspace.forget(id); await processMemory.forget(id); });
  const environments = new EnvironmentService({
    brainDirectory: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    run: runProcess,
    checkResources: checkHostToolResources,
    reserveWrite: async (root, bytes) => { await requireDiskWrite(root, { operationWriteBytes: bytes }); },
    vmRuntimeDirectory: async (brainId, environmentId) => join(deviceDataRoot, "environment-runtimes", brainId, environmentId),
    deleteVmRuntime: async brainId => {
      const root = resolve(deviceDataRoot, "environment-runtimes"), target = resolve(root, brainId), fromRoot = relative(root, target);
      if (!fromRoot || fromRoot === ".." || fromRoot.startsWith(`..${sep}`) || isAbsolute(fromRoot)) throw new Error("VM runtime deletion escaped its installation owner.");
      await rm(target, { recursive: true, force: true });
    },
    resolveVmImage: async (brainId, turnId, attachmentId, expectedSha256, architecture, signal) => {
      const attachmentPermission = (await service.listToolPermissions(brainId)).find(row => row.toolId === "task.attachments");
      if (!attachmentPermission || attachmentPermission.level === "off") throw new Error("Current-task attachment access is disabled for this instance.");
      const resolved = await continuedTaskAttachments.resolveForTurn(brainId, turnId, attachmentId, signal);
      if (resolved.attachmentId !== attachmentId || resolved.contentSha256 !== expectedSha256) throw new Error("The reviewed VM image attachment changed.");
      const brainRoot = repository.brainDirectory(brainId), path = resolve(brainRoot, ...resolved.relativePath.split("/")), fromRoot = relative(brainRoot, path);
      if (!fromRoot || fromRoot.startsWith("..") || isAbsolute(fromRoot)) throw new Error("VM image attachment escaped its owning brain.");
      return { attachmentId, path, sha256: resolved.contentSha256, bytes: resolved.bytes, architecture };
    },
    onError: (error, id) => console.error(`Managed environment ${id}:`, error)
  });
  tools.setEnvironmentService(environments);
  environmentRuntime = environments;
  service.addInstanceSuspendBoundary(async (brainId, report) => {
    if (environments.activeCount(brainId)) report({ kind: "external-effect", label: "Cancelling the current sandbox/VM operation at its receipt boundary; external VM state will require explicit inspection" });
    await environments.forget(brainId);
  });
  service.addInstanceRecoveryBoundary(id => environments.forget(id));
  tools.setAssemblyService({ execute: async (brainId, action, args, _requestId, signal) => {
    await repository.get(brainId, false);
    return executeAssembly({ root: repository.brainDirectory(brainId), run: runProcess,
      checkResources: (bytes, purpose, childPids) => checkHostToolResources(brainId, bytes, purpose, childPids),
      reserveWrite: async bytes => { await requireDiskWrite(repository.brainDirectory(brainId), { operationWriteBytes: bytes }); }
    }, action, args, signal);
  } });
  const webImages = new WebImageService({
    root: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    initializeAttachments: id => new TaskAttachmentStore(repository.brainDirectory(id), id).initialize(),
    attachments: taskAttachments,
    requireLoaded: async id => { if ((await service.instanceStatus(id)).phase !== "loaded") throw new Error("Load this instance explicitly before native web-image inspection."); },
    permission: async id => { const row = (await service.listToolPermissions(id)).find(value => value.toolId === "web.fetch");
      return row ? { level: row.level, revision: webImagePermissionRevision(row) } : { level: "off", revision: "0".repeat(64) }; },
    learningContext: (id, turnId) => learning.executionContext(id, turnId),
    checkResources: checkHostToolResources,
    reserveWrite: async (root, bytes) => { await requireDiskWrite(root, { operationWriteBytes: bytes }); },
    fetchPublic: safeFetch
  });
  tools.setWebImageService(webImages);
  service.setWebImageObservationValidator((id, turnId, selected, signal) => webImages.validateObservation(id, turnId, selected, signal));
  automationRuntime = automations; await automations.recover(questionOwners);
  clockRuntime = clock; await clock.recover(questionOwners); clock.start();
  await triggers.recover(questionOwners); triggers.start();
  powerMonitor.on("suspend", () => clockRuntime?.systemSuspending());
  powerMonitor.on("resume", () => { void clockRuntime?.systemResumed().catch(error => console.error("Clock resume:", error)); });
  tools.setLearningCoordinator(learning);
  actions.setLearningContextResolver((brainId, turnId) => learning.executionContext(brainId, turnId));
  learning.subscribe(event => actions.observeLearningTask(event.task));
  service.addInstanceSuspendBoundary(async (brainId, report) => {
    if (learning.isLearning(brainId)) report({ kind: "native-boundary", label: "Waiting for this learning source's committed boundary" });
    await learning.pauseAtBoundary(brainId);
  });
  service.onInstanceLifecycle(state => {
    if (state.phase === "loaded") void learning.resumeAfterLoad(state.brainId).catch(error => console.error("Learning continuation after Load:", error));
  });
  service.addInstanceRecoveryBoundary(async id => {
    await questions.pauseForRecovery(id); await questionDelivery?.settle(id); await learning.detachAndForget(id);
  });
  for (const id of questionOwners) await learning.recover(id).catch(error => console.error("Learning recovery:", error));
  actions.setCapabilityPreparation(async (brainId, signal) => {
    try {
      const supplement = await learning.installCapabilities(brainId);
      await service.teachSupplementaryCapabilities(brainId, declaredLocalTeacherCapabilityPack(), signal);
      await service.teachSupplementaryCapabilities(brainId, declaredTeacherStatsCapabilityPack(), signal);
      await service.teachSupplementaryCapabilities(brainId, declaredModelToolCapabilityPack(), signal);
      const clockTeaching = await service.teachSupplementaryCapabilities(brainId, declaredClockCapabilityPack(), signal);
      const actionTeaching = await service.teachSupplementaryCapabilities(brainId, declaredAutomationCapabilityPack(), signal);
      const mapTeaching = await service.teachSupplementaryCapabilities(brainId, declaredMapCapabilityPack(), signal);
      await service.teachSupplementaryCapabilities(brainId, declaredMapBasemapCapabilityPack(), signal);
      const assemblyTeaching = await service.teachSupplementaryCapabilities(brainId, declaredAssemblyCapabilityPack(), signal);
      const environmentTeaching = await service.teachSupplementaryCapabilities(brainId, declaredEnvironmentCapabilityPack(), signal);
      const memoryTeaching = await service.teachSupplementaryCapabilities(brainId, declaredProcessMemoryCapabilityPack(), signal);
      const clipboardTeaching = await service.teachSupplementaryCapabilities(brainId, declaredClipboardCapabilityPack(), signal);
      const artifactTeaching = await service.teachSupplementaryCapabilities(brainId, declaredHtmlArtifactCapabilityPack(), signal);
      await service.teachSupplementaryCapabilities(brainId, declaredWebImageCapabilityPack(), signal);
      await service.teachSupplementaryCapabilities(brainId, declaredRagCapabilityPack(), signal);
      await service.teachSupplementaryCapabilities(brainId, declaredFileCapabilityPack(), signal);
      const format = (await repository.get(brainId, false)).config.nativeArchitecture?.formatVersion;
      await service.teachSupplementaryCapabilities(brainId, declaredWeightSpaceCapabilityPack(weightLessonFormat(format)), signal);
      await service.teachSupplementaryCapabilities(brainId, declaredUserProfileCapabilityPack(), signal);
      await service.teachSupplementaryCapabilities(brainId, declaredLinkedVaultCapabilityPack(), signal);
      await service.teachSupplementaryCapabilities(brainId, declaredLocationCapabilityPack(), signal);
      await service.teachSupplementaryCapabilities(brainId, declaredCalendarCapabilityPack(), signal);
      await service.teachSupplementaryCapabilities(brainId, declaredUtilityCapabilityPack(), signal);
      await service.teachSupplementaryCapabilities(brainId, declaredAdobeCapabilityPack(), signal);
      const servers = await mcp.learnCapabilities(brainId, signal);
      signal.throwIfAborted();
      return [...(clipboardTeaching?.candidateAccepted === true ? [] : ["Clipboard-tool teaching settled without a verified accepted candidate; learned use remains unproven."]), ...(memoryTeaching?.candidateAccepted === true ? [] : ["Process-memory teaching settled without a verified accepted candidate; learned use remains unproven."]), ...(artifactTeaching?.candidateAccepted === true ? [] : ["HTML-artifact teaching settled without a verified accepted candidate; learned use remains unproven."]), ...(environmentTeaching?.candidateAccepted === true ? [] : ["Sandbox/VM teaching settled without a verified accepted candidate; learned use remains unproven."]), ...(assemblyTeaching?.candidateAccepted === true ? [] : ["Assembly-tool teaching settled without a verified accepted candidate; learned use remains unproven."]), ...(mapTeaching?.candidateAccepted === true ? [] : ["Private-map teaching settled without a verified accepted candidate; learned use remains unproven."]), ...(actionTeaching?.candidateAccepted === true ? [] : ["Action-file teaching settled without a verified accepted candidate; learned use remains unproven."]), ...(clockTeaching?.candidateAccepted === true ? [] : ["Clock/schedule teaching settled without a verified accepted candidate; learned use remains unproven."]), ...(supplement.capabilityPack?.receipt?.candidateAccepted === true ? [] : [supplement.state === "complete"
        ? "Declared supplementary tool teaching settled without an accepted candidate; learned tool use remains unverified."
        : "Supplementary learning tool semantics are queued; learned use is not yet verified."]),
        ...servers.filter((server) => server.effectiveEnabled && server.schemaLearning === "pending")
        .map((server) => server.error ?? `Learning ${server.label} capabilities is pending.`)];
    } catch (error) {
      signal.throwIfAborted();
      return [`MCP capability learning is pending: ${error instanceof Error ? error.message : String(error)}`];
    }
  });
  const inheritedPluginTools = new InheritedPluginToolPolicy({ service, plugins, runtime: runtimeModules, parentFor: id => mcp.forkParentFor(id) });
  const prepareNativeAgentTools = nativeAgentToolPreparation({ brain: id => repository.get(id, false),
    parentFor: id => mcp.forkParentFor(id),
    permissions: id => service.listToolPermissions(id), requireRunnable: id => agentForks.requireRunnable(id),
    mcp: (parent, child, signal, current) => mcp.prepareForkTools(parent, child, signal, current),
    plugins: (child, parent, signal, current) => inheritedPluginTools.prepare(child, parent, signal, current) });
  tools.setToolPermissionCeiling(async (id, toolId) => combinedAgentPermissionCeiling(...await Promise.all([
    prepareNativeAgentTools.permission(id, toolId), inheritedPluginTools.permission(id, toolId), mcp.forkToolPermission(id, toolId)
  ])));
  service.onToolPermissionChanged(({ brainId, toolId }) => invalidateInheritedAgentTools(brainId, toolId, [
    (parent, id) => prepareNativeAgentTools.affected(parent, id), (parent, id) => inheritedPluginTools.affected(parent, id),
    (parent, id) => mcp.affectedForkTools(parent, id)
  ], (child, ids) => tools.retireToolProtocols(child, ids)));
  const retireInheritedPluginTools = (parent: string | undefined, pluginId: string, moduleId?: string): void => {
    for (const child of inheritedPluginTools.affectedPlugin(parent, pluginId, moduleId)) {
      tools.retireToolProtocols(child.brainId, [child.toolId]);
      invalidateInheritedAgentTools(child.brainId, child.toolId, [
        (id, tool) => prepareNativeAgentTools.affected(id, tool), (id, tool) => inheritedPluginTools.affected(id, tool)
      ], (id, ids) => tools.retireToolProtocols(id, ids));
    }
  };
  plugins.onEvent(event => { if (event.type !== "semantic-learning") retireInheritedPluginTools(event.brainId, event.pluginId); });
  runtimeModules.onEvent(event => { if (event.kind === "session" && event.session && event.session.state !== "active")
    retireInheritedPluginTools(event.brainId, event.session.pluginId, event.session.moduleId); });
  const runNativeAgent = managedAgentRunner({ service, actions, tools, requireRunnable: id => agentForks.requireRunnable(id),
    prepareTools: prepareNativeAgentTools });
  tools.setAgentChatRunner(runNativeAgent);
  externalAgentPool = new ExternalAgentResourcePool({ admit: profileAdmission, sample: async brainId => {
    const root = agentForks.rootFor(brainId), config = (await repository.get(root, false)).config;
    const plan = await service.planWorkingMemory({ brainId: root, mode: "manual", requestedItems: String(config.workingMemorySlots),
      requestedContextTokens: String(config.contextWindowTokens), systemRamMode: config.systemRamMode, systemRamSharePercent: config.systemRamSharePercent,
      storagePoolMode: config.storagePoolMode, storagePoolBytes: String(config.storagePoolBytes), deviceResources: config.deviceResources });
    const residency = await runtimeResidency(), status = registry.status();
    const children = Object.keys(residency.ownerResidentBytes).filter(id => id !== root && agentForks.rootFor(id) === root);
    const measured = agentResourceMeasurement({ rootBrainId: root, childIds: children, plan, residency, registry: status });
    const ownResident = residency.ownerResidentBytes[root] ?? 0;
    return { verified: measured.verified, allocationBytes: measured.allocationBytes ?? 0,
      residentBytes: Math.max(measured.familyResidentBytes ?? 0, ownResident + agentForks.nativeReservedBytes(root)),
      headroomBytes: Math.min(measured.globalHeadroomBytes ?? 0, measured.physicalHeadroomBytes ?? 0),
      nativeAgents: agentForks.nativeActiveCount(root), maximumAgents: config.agentMaxConcurrent ?? 1 };
  } });
  const externalAgents = new ExternalAgentService({
    parentPage: async (id, end) => {
      const page = await repository.conversationPage(id, end === undefined ? undefined : end + 1, end === undefined ? 1 : 32);
      return { end: end ?? page.headSequence, lines: end === undefined ? [] : agentContextLines(page) };
    },
    brainRoot: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    authority: async id => {
      const brain = await repository.get(id, false), permissions = await repository.toolPermissionSnapshot(id);
      return externalAgentExecutionAuthority(id, brain.config, permissions.records);
    },
    openModel: (id, selected, _request, signal, current) => advice.openAgentSession(id, selected.channel, signal, current),
    resources: { acquire: (request, signal) => externalAgentPool!.acquire({ ...request, brainId: agentForks.rootFor(request.brainId) }, signal) },
    admitWrite: async (id, bytes, signal) => { signal.throwIfAborted(); await profileAdmission(bytes);
      await requireDiskWrite(repository.brainDirectory(id), { operationWriteBytes: bytes }); signal.throwIfAborted(); },
    tools: externalAgentToolGateway(service, tools)
  });
  externalAgentRuntime = externalAgents;
  const nativeMessages = new NativeAgentMessageRunner({
    acquire: (id, signal) => agentForks.acquire(id, { signal }),
    run: runNativeAgent,
    readConfig: async id => (await repository.get(id, false)).config,
    rootFor: async id => (await repository.get(id, false)).lineage.rootId,
    consume: (result, references) => consumeInternalChatOutput("native-agent-message", result, service, references),
    readMessage: (childId, messageId) => repository.conversationMessage(childId, messageId)
  });
  nativeAgentMessageRuntime = nativeMessages;
  async function withAgentMergeCapacity<T>(parentId: string, current: (() => Promise<void>) | undefined, work: () => Promise<T>,
    signal?: AbortSignal): Promise<T> {
    await current?.();
    const lease = await agentForks.acquire(parentId, { signal });
    try { await current?.(); return await work(); }
    finally { await lease.release(); }
  }
  const nativeAgentAuthority = async (id: string) => {
    const brain = await repository.get(id, false), permission = await repository.toolPermissionSnapshot(id);
    return {
      brain,
      grant: { epoch: id, enabled: brain.config.agentForkEnabled === true && permission.records.some(row => row.toolId === "agent.fork" && row.level !== "off"),
        revision: createHash("sha256").update(JSON.stringify({ config: [brain.config.agentForkEnabled, brain.config.agentMaxConcurrent], permission: permission.revision })).digest("hex") }
    };
  };
  const createCompanionFork = async (id: string, name: string, operationId: string, origin: StudioNativeForkOrigin) => {
    const manager = storageOperationRuntime;
    if (!manager) throw new Error("Studio fork storage is unavailable.");
    const assertIdle = () => {
      service.requireRuntimeAdmissionOpen();
      portableWorkspace.assertRuntimeAllowed();
      agentForks.requireRunnable(id);
      if (actions.isBusy(id) || jobs.list(id).some(job => ["queued", "running", "cancelling"].includes(job.state)) ||
          learning.isLearning(id) || service.isChatParameterLearningActive(id))
        throw new Error("Finish the selected brain’s current work before creating a fork.");
    };
    await origin.assertCurrent();
    assertIdle();
    const selected = await nativeAgentAuthority(id), rootId = selected.brain.lineage.rootId;
    const root = rootId === id ? selected.brain : await repository.get(rootId, false);
    if (!selected.grant.enabled || selected.brain.id !== id || selected.brain.readiness.state !== "ready" ||
        root.id !== rootId || root.lineage.rootId !== rootId || root.readiness.state !== "ready" ||
        agentForks.isChild(id) && agentForks.rootFor(id) !== rootId)
      throw new Error("The selected brain has no current native fork authority and family allocation.");
    const lifecycle = await service.instanceStatus(id);
    if (lifecycle.brainId !== id || !["loaded", "unloaded"].includes(lifecycle.phase) || lifecycle.resume ||
        lifecycle.inheritedExecutions?.pending || lifecycle.inheritedExecutions?.rootMutationHeld || lifecycle.pausedJobIds.length)
      throw new Error("The saved source must be at an idle, non-suspended lifecycle boundary.");
    const assertCurrent = async () => {
      await origin.assertCurrent();
      const current = await nativeAgentAuthority(id);
      if (!current.grant.enabled || current.grant.revision !== selected.grant.revision ||
          current.brain.id !== id || current.brain.updatedAt !== selected.brain.updatedAt ||
          current.brain.readiness.state !== "ready" || current.brain.lineage.rootId !== rootId ||
          current.brain.lineage.generation !== selected.brain.lineage.generation)
        throw new Error("The selected saved owner or native agent authority changed.");
      await origin.assertCurrent();
      assertIdle();
      agentForks.requireRunnable(rootId);
    };
    await assertCurrent();
    // The copy remains unloaded; hold only an unbound reservation on the
    // verified saved family, including when its selected parent is a fork.
    const lease = await agentForks.acquire(rootId, { signal: origin.signal });
    try {
      if (lease.rootBrainId !== rootId) throw new Error("Native fork resource ownership changed.");
      return await saveStudioNativeFork(repository, manager, id, name, operationId, { signal: origin.signal, assertCurrent });
    } finally { await lease.release(); }
  };
  const nativeAgents = new NativeAgentCoordinator({
    repository,
    canDispatchMessage: async id => { const status = await agentForks.status(id); return status.enabled && !status.paused && status.availableSlots > 0; },
    parentFor: async id => (await repository.get(id, false)).lineage.parentId,
    childStatus: async id => {
      const state = await service.instanceStatus(id);
      if (actions.isBusy(id) || jobs.list(id).some(job => ["queued", "running", "cancelling"].includes(job.state))) return "running";
      if (agentForks.isChild(id)) return "unknown"; // Prior task/spawn cleanup still owns this exact lease.
      return ["loaded", "unloaded", "suspended"].includes(state.phase) ? "idle" : "unknown";
    },
    parentReady: async id => (await service.instanceStatus(id)).phase === "loaded" && !actions.isBusy(id) &&
      !jobs.list(id).some(job => ["queued", "running", "cancelling"].includes(job.state)),
    authority: async id => (await nativeAgentAuthority(id)).grant,
    sendChild: (parent, child, text, signal, request, current) => nativeMessages.send(parent, child, text, signal, request, current),
    previewMerge: (child, parent, current, signal) => withAgentMergeCapacity(parent, current, () => service.previewMerge(child, parent, current, true, signal), signal),
    merge: (child, parent, token, current, signal) => withAgentMergeCapacity(parent, current, () => service.merge(child, parent, token, current, true, signal), signal),
    brainRoot: async id => { await repository.get(id, false); return repository.brainDirectory(id); },
    admitRead: (_id, bytes) => profileAdmission(bytes),
    admitWrite: async (id, bytes) => { await profileAdmission(bytes); await requireDiskWrite(repository.brainDirectory(id), { operationWriteBytes: bytes }); }
  });
  nativeAgentRuntime = nativeAgents;
  const sideEngine = engine;
  if (!sideEngine) throw new Error("Native side chat requires its configured worker supervisor.");
  const sideChats = new SideChatService({
    parent: async id => {
      const brain = await repository.get(id, false);
      return { name: brain.name, directory: repository.brainDirectory(id) };
    },
    admit: async (id, amount) => {
      service.requireRuntimeAdmissionOpen();
      await profileAdmission(amount);
      const fit = await agentForks.check(id);
      if (fit.paused) throw new Error(fit.reason ?? "The main brain's RCC allocation is holding work.");
      agentForks.requireRunnable(id);
    },
    checkDisk: (path, amount) => requireDiskWrite(path, { operationWriteBytes: amount }),
    start: async (parentId): Promise<SideChatRuntime> => {
      const connectedMini = await repository.readConnectedMiniLifecycleSource(parentId);
      if (connectedMini) {
        if (connectedMini.suspendedCheckpointId) throw new Error("Finish or stop the retained Connected Mini reply before opening a side turn.");
        return createConnectedMiniSideChatReader(parentId, { service, agents: agentForks,
          checkDisk: (path, operationWriteBytes) => requireDiskWrite(path, { operationWriteBytes }) });
      }
      const resources = new AbortController();
      const lease = await agentForks.acquire(parentId, { signal: resources.signal, temporarySideChat: true });
      let forkId: string | undefined;
      try {
        const fork = await repository.forkForSideChat(parentId, { signal: resources.signal, checkpoint: async () => undefined,
          checkDisk: (path, operationWriteBytes) => requireDiskWrite(path, { operationWriteBytes }) });
        forkId = fork.id;
        await lease.bindChild(fork.id);
      } catch (error) {
        await lease.release({ closeChild: Boolean(forkId) });
        if (forkId) await repository.removeSideChatFork(forkId, parentId);
        throw error;
      }
      const id = forkId, storagePath = repository.brainDirectory(id);
      const request = <T,>(method: string, params: Record<string, unknown> = {}) =>
        sideEngine.request<T>(method, { brainId: id, storagePath, ...params }, 600000, resources.signal,
          "foreground", { requestId: randomUUID(), brainId: id, owner: "system", label: "Temporary side chat" });
      const preflight = async () => {
        await agentForks.check(parentId); agentForks.requireRunnable(id); await service.preflightStart(id);
      };
      const retireWorker = async () => {
        if (!sideEngine.independentBrainWorkers || sideEngine.pidForBrain(id)) await request("unload");
        if (sideEngine.independentBrainWorkers) await sideEngine.stopBrain(id);
      };
      let inheritedRemaining: number | undefined;
      type SideTurnResult = { text: string; retained: SideChatRetainedTurn[]; inheritedRemaining: number };
      return {
        forkId: id,
        async send(text, retained, turnId) {
          await preflight();
          const allowedReads = sideReadTools(await service.listToolPermissions(parentId));
          const complete = (answer: SideTurnResult) => {
            if (!Number.isSafeInteger(answer.inheritedRemaining) || answer.inheritedRemaining < 0 ||
                inheritedRemaining !== undefined && answer.inheritedRemaining > inheritedRemaining)
              throw new Error("The temporary side chat returned an invalid inherited context cursor.");
            inheritedRemaining = answer.inheritedRemaining;
            return answer;
          };
          const next = await request<SideTurnResult>("side_chat_turn", { text, retained, turnId, allowedReads, inheritedRemaining });
          const read = sideReadRequest(next.text);
          if (!read || !allowedReads.includes(read.toolId)) return complete(next);
          await preflight();
          const observation = await executeSideRead(read, await service.listToolPermissions(parentId), resources.signal);
          const answered = await request<SideTurnResult>("side_chat_turn", { text, retained, turnId, observation, inheritedRemaining });
          if (sideReadRequest(answered.text)) throw new Error("This read-only side turn did not return an answer after its tool result.");
          return complete(answered);
        },
        async merge(turns, retained) {
          await preflight();
          try {
            const receipt = await request<{ sealed: boolean; sha256: string }>("side_chat_seal", {
              turns: turns.map(({ id, input, output }) => ({ id, input, output })), retained
            });
            if (receipt.sealed !== true || !/^[a-f0-9]{64}$/.test(receipt.sha256)) throw new Error("The temporary fork did not seal the side conversation.");
          } finally {
            // A retry must use the committed temporary checkpoint, never a
            // warm fork with an interrupted staging operation.
            await retireWorker();
          }
          const preview = await service.previewMerge(id, parentId, undefined, true);
          try { await service.merge(id, parentId, preview.reviewToken, undefined, true); }
          catch (error) { throw new SideChatUnconfirmedMerge(error); }
        },
        async dispose() {
          await retireWorker();
          await lease.release({ closeChild: true });
          await repository.removeSideChatFork(id, parentId);
        }
      };
    }
  });
  sideChatRuntime = sideChats;
  tools.setSideChatOpener(async (id, question) => {
    if (agentForks.isChild(id)) throw new Error("A delegated agent cannot open a main-brain side chat.");
    const opened = await sideChats.open(id, question);
    return { sideChatId: opened.id, opened: true };
  });
  async function recoverNativeReply(receipt: import("../shared/nativeAgents").NativeAgentMessageReceipt): Promise<void> {
    const key = `${receipt.childId}:${receipt.turnId}`;
    if (nativeRecoveredReplyAcks.has(key)) return;
    const parent = (await repository.get(receipt.childId, false)).lineage.parentId;
    if (!parent) throw new Error("The recovered child reply has no saved parent.");
    await nativeAgents.recoverReply(parent, receipt);
    nativeRecoveredReplyAcks.add(key);
  }
  nativeReplyRecovery = recoverNativeReply;
  service.onInstanceLifecycle(state => { if (state.phase === "loaded") void nativeAgents.tick(state.brainId)
    .catch(error => console.error("Self-fork coordination:", error)); });
  nativeAgents.subscribe(event => { if (mainWindow && !mainWindow.isDestroyed()) mainWindow.webContents.send(IPC.agentForks.nativeEvent, event); });
  const drainingAgentMessages = new Set<string>();
  const pendingAgentInboxWakes = new Set<string>();
  async function deliverAgentMessages(parent: string): Promise<void> {
    if (drainingAgentMessages.has(parent)) { pendingAgentInboxWakes.add(parent); return; }
    drainingAgentMessages.add(parent);
    try {
      for (const row of (await nativeAgents.parentInbox(parent)).filter(message => message.state === "queued")) {
        const config = (await repository.get(parent, false)).config;
        if (config.agentForkEnabled !== true || !(await service.listToolPermissions(parent)).some(permission => permission.toolId === "agent.fork" && permission.level !== "off")) return;
        const loaded = (await service.instanceStatus(parent)).phase === "loaded";
        if (!loaded) return;
        const text = row.forkFrom
          ? `[Agent ${row.senderId} asks you to spawn a native agent. ${row.forkFrom === "self" ? `Use forkFromAgentId ${row.senderId}.` : "Use your own context."}]\n${row.text}`
          : `[Message from ${row.senderKind} agent ${row.senderId}]\n${row.text}`;
        if (!await nativeAgents.settleParentMessage(parent, row.id, "queued", "dispatching")) continue;
        try {
          if (await sideEngine.steerAgentBestWork(parent, text)) {
            await nativeAgents.settleParentMessage(parent, row.id, "dispatching", "steered");
            continue;
          }
          if (actions.isBusy(parent)) {
            await nativeAgents.settleParentMessage(parent, row.id, "dispatching", "queued");
            return;
          }
          const turn = `agent-${createHash("sha256").update(`${parent}:${row.id}`).digest("hex")}`;
          void actions.send(parent, text, undefined, turn).then(async result => {
            await consumeInternalChatOutput("agent-parent-message", result, service, async () => undefined);
            await nativeAgents.settleParentMessage(parent, row.id, "dispatching", "delivered");
          }).catch(async error => {
            await nativeAgents.settleParentMessage(parent, row.id, "dispatching", "interrupted");
            console.error("Agent message delivery:", error);
          }).finally(() => wakeAgentMessages(parent)).catch(error => console.error("Agent message cleanup:", error));
          return;
        } catch (error) {
          await nativeAgents.settleParentMessage(parent, row.id, "dispatching", "interrupted");
          throw error;
        }
      }
    } finally {
      drainingAgentMessages.delete(parent);
      if (pendingAgentInboxWakes.delete(parent)) queueMicrotask(() => wakeAgentMessages(parent));
    }
  }
  // Avoid reading inboxes or scheduling extra work on unrelated chat events.
  const agentInboxOwners = new Set<string>();
  const wakeAgentMessages = (parent: string) => {
    if (agentInboxOwners.has(parent)) void deliverAgentMessages(parent).catch(error => console.error("Agent inbox:", error));
  };
  service.onInstanceLifecycle(state => {
    if (state.phase !== "loaded") return;
    void nativeAgents.parentInbox(state.brainId).then(messages => {
      if (messages.some(row => row.state === "queued")) { agentInboxOwners.add(state.brainId); wakeAgentMessages(state.brainId); }
    }).catch(error => console.error("Agent inbox recovery:", error));
  });
  actions.on("stream", (event: import("../shared/types").ChatStreamEvent) => {
    if (event.type === "chat-state" || event.type === "chat-cognition" && event.progress.phase === "best-work" && event.progress.active)
      wakeAgentMessages(event.brainId);
  });
  tools.setExternalAgentCommand(async (id, action, args, signal, originCurrent, dispatchId, bestWorkEffect, helperAgentId) => {
    let connectedSpawn: Awaited<ReturnType<typeof service.prepareBestWorkAgentSpawn>>;
    const current = async () => {
      await originCurrent();
      if (bestWorkEffect) requireBestWorkDeferredEffect(bestWorkEffect);
      connectedSpawn?.requireCurrent();
    };
    const requestId = args.requestId === undefined ? bestWorkEffect?.actionId ?? dispatchId : args.requestId as string;
    signal.throwIfAborted(); await current();
    if (action === "spawn") {
      if (Object.keys(args).some(key => !["objective", "requestId", "forkFromAgentId"].includes(key))) throw new Error("A self-fork takes an objective and an optional native agent source.");
      const source = args.forkFromAgentId;
      if (bestWorkEffect) {
        if (bestWorkEffect.brainId !== id) throw new Error("Native Spawn belongs to another parent.");
        connectedSpawn = await service.prepareBestWorkAgentSpawn(bestWorkEffect, args, signal);
        if (connectedSpawn && helperAgentId) throw new Error("Selected Connected Mini Spawn may only run under its original native parent.");
      }
      if (source !== undefined && (helperAgentId || typeof source !== "string" || !(await nativeAgents.list(id)).some(child => child.id === source)))
        throw new Error("Only the parent can select one of its actual native agent context sources.");
      return spawnNativeAgent({ parentId: id, objective: args.objective as string, requestId }, {
        admit: (_id, bytes) => profileAdmission(bytes), acquire: (parent, signal) => agentForks.acquire(parent, { signal }),
        fork: async (parent, objective, signal) => {
          await current();
          if (connectedSpawn) await connectedSpawn.preflight();
          else await service.preflightStart(parent, { selectActiveRuntime: false });
          signal.throwIfAborted();
          const name = `${objective.trim().slice(0, 52)} · agent`;
          const operation = { signal,
            checkpoint: async () => { signal.throwIfAborted(); await current(); },
            checkDisk: async (directory: string, bytes: number) => requireDiskWrite(directory, { operationWriteBytes: bytes }) };
          return typeof source === "string" ? repository.forkAgentContext(parent, source, name, operation,
            connectedSpawn ? bestWorkEffect : undefined)
            : bestWorkEffect ? repository.forkCommittedForAgent(parent, name, bestWorkEffect, operation)
            : repository.fork(parent, name, operation);
        },
        queue: (parent, child, input, current) => nativeAgents.message(parent, child, input, current),
        wake: parent => { void nativeAgents.tick(parent).catch(error => console.error("Self-fork task dispatch:", error)); },
        retain: lease => { nativeSpawnCleanup.add(lease); }
      }, signal, current);
    }
    if (action === "send-parent") {
      if (Object.keys(args).some(key => !["text", "requestId", "forkFrom"].includes(key))) throw new Error("Invalid agent parent message.");
      const parent = helperAgentId ? id : await mcp.forkParentFor(id);
      if (!parent) throw new Error("This brain is not an owned native agent with a parent.");
      if (helperAgentId && !(await externalAgents.list(parent)).some(helper => helper.id === helperAgentId)) throw new Error("The helper does not belong to this parent.");
      const forkFrom = args.forkFrom;
      if (forkFrom !== undefined && forkFrom !== "self" && forkFrom !== "parent") throw new Error("Choose the requested native fork source.");
      const message = await nativeAgents.receiveParentMessage({ id: requestId, parentId: parent,
        senderId: helperAgentId ?? id, senderKind: helperAgentId ? "helper" : "native", text: args.text as string,
        ...(forkFrom ? { forkFrom } : {}) }, current);
      agentInboxOwners.add(parent); wakeAgentMessages(parent);
      return message;
    }
    if (action === "send" && (typeof args.text !== "string" || !args.text.trim() || args.text.includes("\0")))
      throw new Error("Agent messages need nonempty text.");
    if (action === "inbox") {
      if (helperAgentId) throw new Error("External helpers cannot read the parent's private agent inbox.");
      return { messages: await nativeAgents.parentInbox(id) };
    }
    if (action === "list") {
      const parent = await mcp.forkParentFor(id);
      return { helpers: externalAgentToolResult(await externalAgents.list(id)), forks: await nativeAgents.list(id),
        ...(parent ? { parentId: parent, peers: { forks: (await nativeAgents.list(parent)).filter(peer => peer.id !== id),
          helpers: externalAgentToolResult(await externalAgents.list(parent)) } } : {}) };
    }
    if (action === "native-jobs") return externalAgentToolResult(await nativeAgents.jobs(id));
    if (action === "merge-status") return externalAgentToolResult(await nativeAgents.status(id, args.jobId as string));
    if (action === "merge") return nativeAgents.queueMerge(id, args.agentId as string, { requestId }, current);
    if (action === "wait" && typeof args.jobId === "string") {
      const job = await nativeAgents.status(id, args.jobId);
      if (job.kind === "merge") throw new Error("A merge waits for the parent to be idle. Check merge-status after this turn; do not wait on it inside the parent turn.");
      await nativeAgents.tick(id);
      return externalAgentToolResult(await awaitAgentTask(nativeAgents.wait(id, args.jobId), signal));
    }
    const isNative = typeof args.agentId === "string" && (await nativeAgents.list(id)).some(child => child.id === args.agentId);
    if (isNative) {
      if (action === "send") return nativeAgents.message(id, args.agentId as string, { requestId,
        text: helperAgentId ? `[Message from helper agent ${helperAgentId}]\n${args.text as string}` : args.text as string }, current);
      if (action === "steer") throw new Error("Self-fork messages queue at a safe boundary. Use send; current work is not reset.");
      if (action === "status") return (await nativeAgents.list(id)).find(child => child.id === args.agentId);
      if (action === "read") return externalAgentToolResult((await nativeAgents.jobs(id)).filter(job => job.childId === args.agentId));
      if (action === "wait") {
        const job = (await nativeAgents.jobs(id)).filter(job => job.kind === "message" && job.childId === args.agentId).at(-1);
        if (!job) throw new Error("This self-fork has no message task to join.");
        await nativeAgents.tick(id); return externalAgentToolResult(await awaitAgentTask(nativeAgents.wait(id, job.id), signal));
      }
      if (action === "stop") return Promise.all((await nativeAgents.jobs(id)).filter(job => job.childId === args.agentId && ["queued", "sending", "previewing", "applying"].includes(job.state)).map(job => nativeAgents.cancel(id, job.id)));
    }
    if (action === "send" && typeof args.agentId === "string") {
      if (args.agentId === (helperAgentId ?? id)) throw new Error("Choose another agent.");
      const parent = await mcp.forkParentFor(id);
      if (parent && (await nativeAgents.list(parent)).some(peer => peer.id === args.agentId))
        return nativeAgents.message(parent, args.agentId, { requestId, text: `[Message from native agent ${id}]\n${args.text as string}` }, current);
      if (parent && (await externalAgents.list(parent)).some(peer => peer.id === args.agentId))
        return executeExternalAgentCommand(externalAgents, parent, action, { ...args, requestId, text: `[Message from native agent ${id}]\n${args.text as string}` }, signal, current);
      if (helperAgentId)
        return executeExternalAgentCommand(externalAgents, id, action, { ...args, requestId, text: `[Message from helper agent ${helperAgentId}]\n${args.text as string}` }, signal, current);
    }
    return executeExternalAgentCommand(externalAgents, id, action, { ...args, ...(["start", "send", "steer", "continue"].includes(action) ? { requestId } : {}) }, signal, current, helperAgentId);
  });
  externalAgents.subscribe(event => { if (mainWindow && !mainWindow.isDestroyed()) mainWindow.webContents.send(IPC.externalAgents.event, event); });
  const brainSettings = new BrainSettingsBridge({ repository, service, workspaceControls, agentForks,
    cancelOptionalCycle: id => idleCognition?.cancelActive(id) ?? Promise.resolve(false) });
  mobileGateway = new MobileGateway(
    repository,
    service,
    actions,
    (brainId) => jobs.isInitializing(brainId),
    undefined,
    (attachment, signal, admit) => learning.resumeNativeContinuation(attachment.brainId, attachment, taskSignal =>
      actions.sendMobileTurn(attachment.brainId, attachment.input, AbortSignal.any([signal, taskSignal]),
        attachment.frontier.turnId, admit, attachment)),
    questions,
    taskAttachments,
    {
      export: async (brainId, destination, mode, signal, includeRawHistory) => {
        const manager = storageOperationRuntime;
        if (!manager) throw new Error("Studio backup operations are unavailable.");
        const operationId = randomUUID(), session = manager.create(operationId, "export", brainId);
        const abort = (): void => { session.cancel(); };
        signal.addEventListener("abort", abort, { once: true });
        try {
          signal.throwIfAborted();
          await repository.exportBundle(brainId, destination, mode, { ...session.hooks, includeRawHistory }, async () => {
            if (mode === "origin") return;
            const paused = (mode === "current" || mode === "private-archive") &&
              (await repository.readConnectedMiniLifecycleSource(brainId, session.hooks.signal))?.suspendedCheckpointId;
            if (!paused) await service.flushNeuralCheckpoint(brainId, operationId, session.hooks);
          });
          session.complete();
        } catch (error) { session.fail(error); throw error; }
        finally {
          signal.removeEventListener("abort", abort);
          manager.finish(operationId);
        }
      },
      import: async (source, signal) => {
        const manager = storageOperationRuntime;
        if (!manager) throw new Error("Studio backup operations are unavailable.");
        const operationId = randomUUID(), session = manager.create(operationId, "import");
        const abort = (): void => { session.cancel(); };
        signal.addEventListener("abort", abort, { once: true });
        try {
          signal.throwIfAborted();
          const brain = await repository.importBundle(source, {}, session.hooks);
          session.complete({ targetBrainId: brain.id });
          return brain;
        } catch (error) { session.fail(error); throw error; }
        finally {
          signal.removeEventListener("abort", abort);
          manager.finish(operationId);
        }
      },
      registerBuildMaterial: async (id, deviceId, path, name, bytes) => {
        const createdAt = new Date().toISOString();
        await buildSelections.put({ id, kind: "files", label: name, itemCount: 1, fileCount: 1, bytes, paths: [path],
          createdAt, updatedAt: createdAt, state: "selected", mobileDeviceId: deviceId });
      },
      listBuildMaterials: deviceId => buildSelections.listMobileSelections(deviceId),
      getBuildMaterial: async (id, deviceId) => {
        if (!/^mobile-build-[a-f0-9-]{36}$/.test(id)) return;
        const item = await buildSelections.get(id);
        if (!item || item.mobileDeviceId !== deviceId || item.state !== "selected" || item.paths.length !== 1) return;
        const path = item.paths[0]!, directory = join(mobileBuildRoot, id);
        if (dirname(path) !== directory) return;
        const file = await lstat(path).catch(() => undefined);
        if (!file?.isFile() || file.size !== item.bytes || await realpath(path).catch(() => undefined) !== path) return;
        return { directory, path };
      },
      discardBuildMaterial: async (id, deviceId) => {
        if (!await buildSelections.deleteSelected(id, deviceId)) throw new Error("This Build source no longer exists.");
      },
      build: async ({ name, architecture, miniBpw, personalized, selectionIds }) => {
        service.requireRuntimeAdmissionOpen();
        const { DEFAULT_CONFIG } = await import("../shared/types");
        const hardwareTier = architecture === "ultra" ? "ultra-workstation" as const : undefined;
        const sources = (selectionIds ?? []).map(selectionId => ({ kind: "selection" as const, selectionId }));
        await personalizedBuildMaterials.validatePrepared({ personalized: false, initialResources: sources });
        const staged = await personalizedBuildMaterials.stage(personalized);
        const initialResources = [...sources, ...(staged ? [{ kind: "selection" as const, selectionId: staged.selectionId }] : [])];
        const request = { config: { ...DEFAULT_CONFIG, name, architectureChoice: architecture, personalized, workingMemoryMode: "auto" as const,
          systemRamMode: "auto" as const, systemRamSharePercent: 0, ...(miniBpw === undefined ? {} : { miniBpw }) },
          personalized, hardwareTier,
          workingMemory: { mode: "auto" as const, architectureChoice: architecture, personalized, hardwareTier,
            systemRamMode: "auto" as const, ...(miniBpw === undefined ? {} : { miniBpw }) },
          ...(initialResources.length ? { initialResources } : {}) };
        try { return await initialization.create(request); }
        catch (error) {
          if (staged && !service.hasBuildPersistenceStarted(request) && (await buildSelections.get(staged.selectionId))?.state === "selected") {
            await personalizedBuildMaterials.retire(staged.selectionId);
          }
          throw error;
        }
      },
      merge: async ({ name, parentIds }) => {
        const { DEFAULT_CONFIG } = await import("../shared/types");
        const { requireSameMergeArchitecture } = await import("../shared/brainArchitecture");
        const { miniMergeReview } = await import("../shared/miniMergeReview");
        const parents = await Promise.all(parentIds.map(id => repository.get(id, false)));
        const architecture = requireSameMergeArchitecture(parents.map(parent => parent.config));
        const assertIdle = async (): Promise<void> => {
          for (const id of parentIds) {
            if (actions.isBusy(id) || jobs.list(id).some(job => ["queued", "running", "cancelling"].includes(job.state)))
              throw new Error("Pause each parent's active chat and learning before starting Merge.");
          }
        };
        await assertIdle();
        const mini = architecture === "mini" ? miniMergeReview(parents) : undefined;
        const config = { ...DEFAULT_CONFIG, name, architectureChoice: architecture, idleCognition: false,
          bestWorkEnabled: architecture === "ultra",
          ...(mini ? { workingMemorySlots: mini.workingMemorySlots, contextWindowTokens: mini.contextWindowTokens,
            memoryResidentItems: Math.min(DEFAULT_CONFIG.memoryResidentItems, mini.workingMemorySlots),
            extendedWorkingMemory: false, memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0,
            storagePoolBytes: mini.suggestedStoragePoolBytes } : {}) };
        await Promise.all(parentIds.map(id => idleCognition?.cancelActive(id)));
        return service.startFullMerge({ operationId: randomUUID(), parentIds, name, config,
          hardwareTier: mini?.hardwareTier ?? (architecture === "ultra" ? "ultra-workstation" : "personal"),
          accessPolicy: { credentials: "none", mcp: "disabled", toolPermissions: [] } }, assertIdle);
      },
      listMerges: () => service.listFullMerges(),
      controlMerge: (operationId, command) => command === "pause" ? service.pauseFullMerge(operationId)
        : command === "resume" ? service.resumeFullMerge(operationId) : service.cancelFullMerge(operationId)
    },
    {
      prepare: inheritedTaskFiles.prepare.bind(inheritedTaskFiles),
      approve: pairedInheritedTaskFileApproval(inheritedTaskFiles, () => {
        service.requireRuntimeAdmissionOpen(); portableWorkspace.assertRuntimeAllowed();
      })
    },
    {
      controller: evolution,
      admission: (brainId, requireLoaded) => {
        service.requireRuntimeAdmissionOpen();
        if (actions.isBusy(brainId) || jobs.isLearning(brainId) || learning.isLearning(brainId) ||
            service.isChatParameterLearningActive(brainId) || requireLoaded && !service.instanceLifecycle.canRun(brainId))
          throw new Error("The brain has no quiet current Evolution boundary.");
      }
    },
    () => deviceResources.topology({ measure: false }),
    { native: nativeAgents, helper: externalAgents, createFork: createCompanionFork }
  );
  mobileGateway.attachBrainSettings(brainSettings);
  mobileGateway.attachIdeSessionBridge(new IdeSessionBridge({
    product: app.getName(), version: app.getVersion(), root: repository.root, actions,
    readyBrain: async brainId => {
      service.requireRuntimeAdmissionOpen(); portableWorkspace.assertRuntimeAllowed();
      const brain = await repository.get(brainId);
      if (brain.readiness.state !== "ready" || jobs.isInitializing(brainId)) throw new Error("Finish initial learning in the app before opening this IDE session.");
      return brain;
    },
    dispatch: async request => {
      service.requireRuntimeAdmissionOpen(); portableWorkspace.assertRuntimeAllowed();
      await clock.clearSelfWait?.(request.brainId);
      const result = await actions.sendIdeTurn(request.brainId, request.input, request.turnId, request.replacesTurnId);
      await publishHostDesktopChatResultWithRecovery(() => mainWindow && !mainWindow.isDestroyed() ? mainWindow.webContents : undefined,
        result, service, notice => { if (mainWindow && !mainWindow.isDestroyed()) mainWindow.webContents.send(IPC.chat.outputRecovery, notice); });
    },
    pause: (brainId, turnId) => service.pauseInstanceTurn(brainId, turnId),
    bestWork: request => service.steerBestWork(request),
    workspaces: {
      approve: async (review, authority) => {
        const window = mainWindow;
        if (!window || window.isDestroyed() || !window.isVisible() || quitCleanupInProgress) return false;
        await authority.assertCurrent();
        const decision = await dialog.showMessageBox(window, { type: "question", title: `${app.getName()} — IDE workspace`,
          message: `Connect ${review.label} to this brain?`,
          detail: `${review.deviceName}\n${review.url}\n\nThis saves a connection only for the selected brain. The IDE can expose files, diagnostics, edits and terminal tools. New tools start at Ask; existing tool permissions and fork limits remain enforced.`,
          buttons: ["Cancel", "Connect workspace"], cancelId: 0, defaultId: 0, noLink: true });
        await authority.assertCurrent(); return decision.response === 1;
      },
      list: brainId => mcp.list(brainId),
      add: async (request, assertCurrent) => {
        service.requireRuntimeAdmissionOpen(); portableWorkspace.assertRuntimeAllowed(); await assertCurrent();
        const current = await mcp.settingsSnapshot(request.brainId);
        return mcp.add(request, { brainId: request.brainId, settingsSha256: current.expectedSettingsSha256, assertCurrent });
      },
      remove: async (brainId, serverId, assertCurrent, expected) => {
        service.requireRuntimeAdmissionOpen(); portableWorkspace.assertRuntimeAllowed(); await assertCurrent();
        const current = await mcp.settingsSnapshot(brainId), row = current.servers.find(server => server.id === serverId);
        if (row && (!expected || row.scope !== "instance" || row.endpoint !== expected.url || row.label !== expected.label))
          throw new Error("This IDE registration changed outside the reviewed owner.");
        return mcp.remove(brainId, serverId, { brainId, settingsSha256: current.expectedSettingsSha256, assertCurrent });
      },
      permissions: brainId => service.listToolPermissions(brainId)
    }
  }));
  mobileGateway.attachCompanionSavedConnectionReview({
    inspect: mcp.inspectCompanionSavedConnection.bind(mcp),
    reconnect: (brainId, serverId, revision, guard) => {
      service.requireRuntimeAdmissionOpen(); portableWorkspace.assertRuntimeAllowed();
      return mcp.reconnectCompanionSavedConnection(brainId, serverId, revision, { signal: guard.signal, assertCurrent: async () => {
        service.requireRuntimeAdmissionOpen(); portableWorkspace.assertRuntimeAllowed(); await guard.assertCurrent();
      } });
    }
  });
  mobileGateway.attachRouterActivity({ routerActivity: service.routerActivity.bind(service) });
  let companionSettings: StudioSettingsService | undefined;
  companionAuthentication = new CompanionAuthentication({ cli: cliModels, google: mcp });
  mobileGateway.attachCompanionAccess({
    brain: service, plugins, interfaceSettings, questionSettings: questions, agentFamily: brainSettings,
    googleWorkspace: mcp, mcpConnectionNames: mcp,
    authentication: companionAuthentication,
    settings: {
      prepare: (...args) => {
        if (!companionSettings) throw new Error("Advanced settings are still starting.");
        return companionSettings.prepare(...args);
      },
      execute: (...args) => {
        if (!companionSettings) throw new Error("Advanced settings are still starting.");
        return companionSettings.execute(...args);
      }
    },
    modelConnections: {
      globalSettings: () => advice.globalSettings(),
      configureGlobal: async (input, guard) => {
        const saved = await advice.configureGlobal(input, guard);
        adviceCredentialsChanged();
        return saved;
      }
    },
    modelCredentials: {
      credentialStatus: fixedOnly => advice.credentialStatus(fixedOnly),
      saveCredential: async (input, review) => {
        adviceCredentialsChanged();
        try { return await advice.saveCredential(input, review); }
        finally { adviceCredentialsChanged(); }
      },
      removeCredential: async (provider, endpoint, review) => {
        const saved = await advice.removeCredential(provider, endpoint, review);
        adviceCredentialsChanged();
        return saved;
      }
    },
    assertWritable: () => { service.requireRuntimeAdmissionOpen(); portableWorkspace.assertRuntimeAllowed(); },
    approve: async (review, signal) => {
      const window = mainWindow;
      if (!window || window.isDestroyed() || !window.isVisible() || quitCleanupInProgress) return false;
      const decision = await dialog.showMessageBox(window, {
        type: "warning", title: "Omni AGI Studio — companion access", message: "Approve this companion access change?",
        detail: review.detail, buttons: ["Decline", "Approve exact change"], defaultId: 0, cancelId: 0, noLink: true, signal
      });
      return decision.response === 1 && mainWindow === window && !window.isDestroyed() && !signal.aborted && !quitCleanupInProgress;
    }
  });
  mobileGateway.attachCompanionSpillPicker(async (review, guard) => {
    if (review.directories) {
      const assertCurrent = async () => {
        await guard.assertCurrent(); guard.signal.throwIfAborted();
        service.requireRuntimeAdmissionOpen(); portableWorkspace.assertRuntimeAllowed();
      };
      await assertCurrent();
      const selected = await deviceResources.selectedSpillDirectories(review.directories, review.brainId, assertCurrent);
      await assertCurrent();
      return selected.directories;
    }
    const window = mainWindow;
    if (!window || window.isDestroyed() || !window.isVisible() || quitCleanupInProgress) return null;
    const assertCurrent = async () => {
      await guard.assertCurrent();
      guard.signal.throwIfAborted();
      if (mainWindow !== window || window.isDestroyed() || !window.isVisible() || quitCleanupInProgress)
        throw new Error("The local Studio review ended.");
      service.requireRuntimeAdmissionOpen();
      portableWorkspace.assertRuntimeAllowed();
    };
    await assertCurrent();
    const name = (value: string) => value.replace(/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/gu, " ").trim().slice(0, 120);
    const decision = await dialog.showMessageBox(window, {
      type: "question", title: "Omni AGI Studio — spill storage",
      message: "Choose additional spill folders for this brain?",
      detail: `${name(review.deviceName) || "A paired companion"} requested this for ${name(review.brainName) || "the selected brain"}. Only folders you select here will be authorized. Existing drive grants remain unchanged.`,
      buttons: ["Decline", "Choose folders"], defaultId: 0, cancelId: 0, noLink: true, signal: guard.signal
    });
    if (decision.response !== 1) return null;
    await assertCurrent();
    const selection = await dialog.showOpenDialog(window, {
      title: "Choose additional spill folders", buttonLabel: "Authorize folders",
      properties: ["openDirectory", "multiSelections", "createDirectory"]
    });
    if (selection.canceled || !selection.filePaths.length) return null;
    if (selection.filePaths.length > 32) throw new Error("Choose no more than 32 spill folders.");
    await assertCurrent();
    const result = await deviceResources.selectedSpillDirectories(selection.filePaths, review.brainId, assertCurrent);
    return result.directories;
  });
  idleCognition = new IdleCognitionScheduler(repository, actions, {
    intervalMs: 12_000,
    startupDelayMs: 30_000,
    minimumIdleSeconds: 6,
    isLearning: (brainId) =>
      jobs.isLearning(brainId) || learning.isLearning(brainId) || service.isChatParameterLearningActive(brainId),
    isInitializationBusy: brainId => jobs.isInitializing(brainId),
    isSelfWaiting: brainId => clock.isSelfWaiting(brainId),
    preemptBackground: brainId => engine!.claimForeground(brainId),
    onError: (error) => console.error("Idle cognition cycle failed:", error)
  });
  mobileGateway.attachLiveObservations(jobs);
  if (mediaArtifacts) mobileGateway.attachCompanionMedia(mediaArtifacts);
  evolution.setRecursiveReassessmentHandler(async (event, admission) => {
    // Observe a completed experiment, then offer the ordinary idle scheduler
    // its next opportunity. The neural action head chooses new work or none;
    // no behavioral prompt or repeating architecture command is supplied.
    const experience = {
      content: JSON.stringify(event), name: `Observed improvement ${event.parentCandidateId}`,
      sourceLabel: "completed own improvement experience", license: "Locally observed experiment"
    };
    if (admission?.loadedOnly) {
      await service.learnLoadedStructuredExperience(event.brainId, experience, admission.signal, admission.assertCurrent);
      // The observed experiment is already committed. A revoked source may
      // prevent an optional next wake, never erase that ACK or retrain it.
      try { admission.signal.throwIfAborted(); await admission.assertCurrent(); service.requireInstanceLoaded(event.brainId); }
      catch { return; }
    } else await service.learnStructuredExperience(event.brainId, experience);
    // Offering another opportunity must not wait on a different brain's long
    // optional cycle before acknowledging this owner's completed experiment.
    void idleCognition?.tick();
  });
  actions.on("neural-cancelled", ({ brainId }: { brainId: string }) => {
    idleCognition?.reserveForegroundAfterCancel(brainId);
  });
  touchBarController = new MacTouchBarController({
    isDestroyed: () => !mainWindow || mainWindow.isDestroyed(),
    isFocused: () => Boolean(mainWindow && !mainWindow.isDestroyed() && mainWindow.isFocused()),
    setTouchBar: value => { if (mainWindow && !mainWindow.isDestroyed()) mainWindow.setTouchBar(value as TouchBar | null); }
  }, {
    button: options => new TouchBar.TouchBarButton(options),
    spacer: () => new TouchBar.TouchBarSpacer({ size: "small" }),
    bar: items => new TouchBar({ items: items as NonNullable<Electron.TouchBarConstructorOptions["items"]> })
  }, event => {
    if (mainWindow && !mainWindow.isDestroyed() && mainWindow.isFocused()) {
      mainWindow.webContents.send(IPC.window.touchBarAction, event);
    }
  });
  const requireTrustedSender = (event: Electron.IpcMainInvokeEvent): void => requireStudioIpcSender({
    senderId: event.sender.id, trustedSenderId: mainWindow?.webContents.id,
    senderFrame: event.senderFrame, mainFrame: event.sender.mainFrame, frameUrl: event.senderFrame?.url,
    rendererUrl: developmentRendererUrl ?? pathToFileURL(join(moduleDirectory, "../renderer/index.html")).href
  });
  if (!remoteServerRequested) {
    const library = new OfficialMcpCatalog();
    disposeMcpLibraryIpc = registerMcpLibraryIpc({ ipc: ipcMain, requireTrustedSender,
      browseM8ven: async (query, event) => {
        const owner = BrowserWindow.fromWebContents(event.sender);
        if (!owner || owner.isDestroyed() || quitCleanupInProgress) throw new Error("The MCP library is closed.");
        await openM8venDirectory(owner, query);
      },
      page: query => library.page(query, mcp.globalLibraryEntries()),
      entry: id => library.get(id),
      suggest: async (query, signal) => {
        service.requireRuntimeAdmissionOpen(); signal.throwIfAborted();
        const revision = (await advice.globalSettings()).revision;
        signal.throwIfAborted();
        const entries = await library.entries();
        return findMcpLibrary(query, entries,
          (prompt, requestSignal) => advice.completeAppAssistant(prompt, AbortSignal.any([signal, requestSignal]), revision));
      },
      confirm: async entry => {
        const owner = mainWindow;
        if (!owner || owner.isDestroyed() || quitCleanupInProgress) return false;
        const response = await dialog.showMessageBox(owner, { type: "question", title: "Add MCP connection",
          message: `Save ${entry.label} for this installation?`,
          detail: `${entry.url}\n\nOmni will save this address without contacting the server. No tools or access are granted.`,
          buttons: ["Cancel", "Add app-wide"], cancelId: 0, defaultId: 0, noLink: true });
        return response.response === 1;
      },
      stage: (entry, requireCurrent) => mcp.stageLibraryConnection(entry, async () => {
        service.requireRuntimeAdmissionOpen(); await requireCurrent();
      })
    });
    const sealedWorkspaceRoot = portableBootstrap && portableBootstrap.platform !== "win32" ? portableBootstrap.root : undefined;
    const host = { executable: process.execPath, resources: process.resourcesPath, parentPid: process.pid, sealedPortableWorkspace: !!sealedWorkspaceRoot,
      protectedRoots: [repository.root, app.getPath("userData"), deviceDataRoot],
      appImage: process.platform === "linux" ? process.env.APPIMAGE : undefined, openPackage: (file: string) => shell.openPath(file) };
    desktopUpdates = new DesktopUpdateService({ currentVersion: app.getVersion(), arch: process.arch,
      mode: desktopUpdateMode({ ...host, packaged: app.isPackaged, platform: process.platform, portableWorkspace: !!portableBootstrap }),
      stagingRoot: join(deviceDataRoot, "desktop-updates"), preferencesPath: join(deviceDataRoot, "desktop-update-preferences.json"),
      ...(sealedWorkspaceRoot ? { portablePackage: {
        protectedRoots: [sealedWorkspaceRoot, ...host.protectedRoots],
        ...(process.platform === "linux" || existsSync(join(host.resources, "tools", "omni-portable-exchange")) ? {
          inspectRecovery: (candidate, archive, archiveIdentity, signal) => inspectSealedPortableRuntimeRecovery({
            candidate, archive, archiveIdentity, signal, resources: host.resources
          })
        } : {}),
        chooseDirectory: async () => {
          const window = mainWindow;
          if (!window || window.isDestroyed() || quitCleanupInProgress) return;
          const result = await dialog.showOpenDialog(window, { title: "Save the verified package outside this portable workspace",
            defaultPath: app.getPath("downloads"), buttonLabel: "Save package here", properties: ["openDirectory"] });
          return result.canceled || quitCleanupInProgress ? undefined : result.filePaths[0];
        }
      } } : {}),
      changed: state => {
        if (mainWindow && !mainWindow.isDestroyed() && !mainWindow.webContents.isDestroyed()) mainWindow.webContents.send(IPC.desktopUpdates.changed, state);
      }, requestQuit: () => app.quit(), prepareInstall: (candidate, file, archiveIdentity) => prepareDesktopUpdateInstall(candidate, file, {
        ...host,
        ...(sealedWorkspaceRoot && portableBootstrap ? { prepareSealedRuntime: async (exact, archive) =>
          prepareSealedPortableRuntimeUpdate({ candidate: exact, archive, archiveIdentity, resources: host.resources,
            bootstrap: portableBootstrap, workspace: portableWorkspace,
            protectedRoots: [...host.protectedRoots, ...await portableUpdateSavedRoots(repository)] }) } : {})
      })
    });
    disposeDesktopUpdatesIpc = registerDesktopUpdatesIpc({ ipc: ipcMain, requireTrustedSender, service: desktopUpdates,
      confirmInstall: async state => {
        const window = mainWindow;
        if (!window || window.isDestroyed() || quitCleanupInProgress) return false;
        const result = await dialog.showMessageBox(window, { type: "question", title: "Omni AGI Studio update",
          message: `Install Omni AGI Studio ${state.availableVersion}?`,
          detail: state.portableInPlace
            ? "Omni will finish saving and replace only the verified runtime. Saved folders and approval stay unchanged. This in-place update is authorized for this device and path only; create a verified new copy if you plan to move the workspace."
            : "Omni will finish saving before an in-place update. Your system installer may ask you to complete the installation.",
          buttons: ["Not now", "Install update"], defaultId: 0, cancelId: 0, noLink: true });
        return result.response === 1;
      }
    });
    void desktopUpdates.start();
  }
  storageOperationRuntime = new BrainStorageOperationManager();
  disposeSideChatIpc = registerSideChatIpc({ ipc: ipcMain, service: sideChats, requireMain: requireTrustedSender,
    main: () => mainWindow, preload: join(moduleDirectory, "../preload/index.cjs"),
    renderer: developmentRendererUrl ?? pathToFileURL(join(moduleDirectory, "../renderer/index.html")).href });
  disposeExternalAgentsIpc = registerExternalAgentsIpc({ ipc: ipcMain, requireTrustedSender, agents: externalAgents, cli: cliModels });
  disposeNativeAgentsIpc = registerNativeAgentsIpc({ ipc: ipcMain, requireTrustedSender, service: nativeAgents });
  disposeIpc = registerIpcHandlers({
    agentForks,
    storageOperations: storageOperationRuntime,
    osWork,
    decoderExecution,
    cachedDecoderExecution,
    nativeOperationAuto,
    regionalExecution,
    portableWorkspace,
    ...(desktopUpdates && portableBootstrap && portableBootstrap.platform !== "win32" ? {
      portableUpdateRuntime: (version, operation, use) => desktopUpdates!.withVerifiedPortableDownload(version, async (candidate, file, archiveIdentity, updaterSignal) => {
        const signal = AbortSignal.any([operation.signal, updaterSignal]);
        await operation.checkpoint({ phase: "portable-update-runtime", label: "Verifying and extracting the downloaded update" });
        await operation.checkDisk(dirname(file), candidate.size);
        const mac = candidate.mode === "mac-portable-workspace";
        const staged = await stagePortableWorkspaceRuntime({ mode: mac ? "mac" : "linux-portable", archive: file, archiveIdentity,
          executable: process.execPath, version: candidate.version, arch: candidate.arch, signal }, process.resourcesPath);
        try {
          signal.throwIfAborted();
          return await use({ runtimeDirectory: staged.directory, verifiedRuntime: { platform: mac ? "darwin" : "linux",
            architecture: candidate.arch, appVersion: candidate.version, sourceCommit: candidate.sourceCommit, archiveSha256: candidate.sha256 } });
        } finally {
          await staged.discard().catch(() => console.warn("Could not retire the private portable update staging directory."));
        }
      })
    } : {}),
    advice,
    adviceAuthority,
    actionReviewer,
    adviceCredentialsChanged,
    repository,
    service,
    jobs,
    engine,
    tools,
    sparseSubstrate,
    actions,
    taskAttachments,
    inheritedTaskFiles,
    processMemory,
    localTeacher,
    directions,
    imaginationCapture,
    imaginationAssembly,
    evolution,
    buildSelections,
    starterMaterials,
    stagedLearningText,
    initialization,
    mobile: mobileGateway,
    teacher,
    mcp,
    mcpInteractions,
    mcpApps,
    mcpRoots,
    mcpDiagnostics,
    maps,
    mapBasemaps,
    plugins,
    recordManualPluginPackage: (pluginId, contentSha256) => pluginBackends.recordManualPackage(pluginId, contentSha256),
    pluginPanels,
    pluginRuntime: runtimeModules,
    htmlArtifacts,
    publishPluginEvent: event => {
      if (mainWindow && !mainWindow.isDestroyed()) {
        mainWindow.webContents.send(IPC.plugins.event, event);
      }
    },
    requireTrustedSender,
    studioWebContentsId: () => mainWindow && !mainWindow.isDestroyed() ? mainWindow.webContents.id : undefined,
    questions,
    learning,
    clock,
    automation: automations,
    idleCognition,
    workspaceControls,
    environment: environments,
    touchBar: touchBarController,
    collectHardwareCompute: (profile) => resourcePlanner.measureNativeCompute({
      device: "cpu",
      ramBudgetBytes: profile.availableMemoryBytes,
      hardwareTier: profile.recommendedTier
    }),
    deviceResources,
    personalizedBuildMaterials,
    appPath
  });
  disposeAdobeIpc = registerAdobeDocumentIpc({ ipc: ipcMain, requireTrustedSender, backend: adobeBackend, creativeCloud: cloudIntegration.api });
  disposeModelCatalogIpc = registerModelCatalogIpc({ ipc: ipcMain, requireTrustedSender, service: catalogIntegration.api });
  disposeStarterMaterialsIpc = registerStarterMaterialsIpc({ ipc: ipcMain, requireTrustedSender, service: starterMaterials });
  disposeUserProfileIpc = registerUserProfileIpc({ ipc: ipcMain, requireTrustedSender, service: userProfile,
    selectPersonalMaterial: async (kind, event, signal) => {
      signal.throwIfAborted();
      const options: Electron.OpenDialogOptions = {
        title: kind === "files" ? "Attach files about you" : "Attach folders about you",
        properties: kind === "files" ? ["openFile", "multiSelections", "dontAddToRecent"] : ["openDirectory", "multiSelections", "dontAddToRecent"]
      };
      const owner = BrowserWindow.fromWebContents(event.sender);
      const selection = owner && !owner.isDestroyed() ? await dialog.showOpenDialog(owner, options) : await dialog.showOpenDialog(options);
      if (selection.canceled || !selection.filePaths.length) return null;
      signal.throwIfAborted();
      requireTrustedSender(event);
      return userProfileResources.run(() => userProfileAttachments.stage(selection.filePaths, kind, { signal }));
    },
    discardPersonalMaterial: request => userProfile.discardAttachments(request),
    personalization: brainPersonalization,
    linkedVault,
    vaultProviderRoot: linkedVault,
    confirmVaultProvider: async (event, detail) => {
      const owner = BrowserWindow.fromWebContents(event.sender);
      if (!owner || owner.isDestroyed()) return false;
      const answer = await dialog.showMessageBox(owner, { type: "question", title: "Vault connection",
        message: "Allow this vault operation?", detail, buttons: ["Cancel", "Continue"], cancelId: 0, defaultId: 0, noLink: true });
      requireTrustedSender(event);
      return answer.response === 1;
    },
    selectLinkedVault: async () => {
      const options: Electron.OpenDialogOptions = { title: "Link Obsidian vault · choose the vault folder", properties: ["openDirectory"] };
      const selection = mainWindow && !mainWindow.isDestroyed()
        ? await dialog.showOpenDialog(mainWindow, options) : await dialog.showOpenDialog(options);
      return selection.canceled ? null : selection.filePaths[0] ?? null;
    },
    selectObsidianVault: async () => {
      const options: Electron.OpenDialogOptions = { title: "Import Obsidian vault notes · choose the vault folder", properties: ["openDirectory"] };
      const selection = mainWindow && !mainWindow.isDestroyed()
        ? await dialog.showOpenDialog(mainWindow, options) : await dialog.showOpenDialog(options);
      const selectedDirectory = selection.filePaths[0];
      if (selection.canceled || !selectedDirectory) return null;
      return userProfileResources.run(() => readObsidianVault(selectedDirectory, userProfileResources));
    },
    selectAiExports: async () => {
      const options: Electron.OpenDialogOptions = {
        title: "Exports from other AI interfaces",
        properties: ["openFile", "multiSelections"],
        filters: [{ name: "AI exports", extensions: ["zip", "json", "txt", "md", "markdown"] }]
      };
      const selection = mainWindow && !mainWindow.isDestroyed()
        ? await dialog.showOpenDialog(mainWindow, options) : await dialog.showOpenDialog(options);
      if (selection.canceled || !selection.filePaths.length) return null;
      return userProfileResources.run(() => readAiInterfaceExports(selection.filePaths, userProfileResources));
    },
    checkResources: units => userProfileResources.checkTextTransfer(units)
  });
  disposeTeachingIpc = registerTeachingIpc({ ipc: ipcMain, requireTrustedSender, service });
  disposeCalendarIpc = registerCalendarIpc({ ipc: ipcMain, requireTrustedSender, service: calendarIntegration.api });
  disposePluginBackendIpc = registerPluginBackendIpc({ ipc: ipcMain, requireTrustedSender, service: pluginBackends });
  const locationReply = (event: Electron.IpcMainEvent, value: unknown): void => {
    try {
      requireStudioIpcSender({ senderId: event.sender.id, trustedSenderId: trustedStudioWebContentsId,
        senderFrame: event.senderFrame, mainFrame: event.sender.mainFrame, frameUrl: event.senderFrame?.url,
        rendererUrl: developmentRendererUrl ?? pathToFileURL(join(moduleDirectory, "../renderer/index.html")).href });
      locationHost.acceptReply({ senderId: event.sender.id, senderFrame: event.senderFrame }, value);
    } catch { /* Untrusted frames and stale replies cannot settle a location read. */ }
  };
  ipcMain.on(IPC.location.reply, locationReply);
  disposeLocationIpc = () => ipcMain.removeListener(IPC.location.reply, locationReply);
  remoteHostingRuntime = await initializeRemoteHosting({ deviceRoot: deviceDataRoot, appVersion: app.getVersion(),
    preloadPath: join(moduleDirectory, "../preload/index.cjs"), rendererFile: join(moduleDirectory, "../renderer/index.html"),
    rendererUrl: developmentRendererUrl, mainWindow: () => mainWindow, requireTrustedSender,
    server: remoteServer, registry: remoteHostRegistry, protocols: remoteHostProtocols,
    prepareCopy: async brainId => {
      const state = await service.instanceStatus(brainId);
      if (!["unloaded", "suspended"].includes(state.phase) || state.learnedRuntimeResident || actions.isBusy(brainId) ||
          jobs.list(brainId).some(job => ["queued", "running", "cancelling"].includes(job.state)))
        throw new Error("Unload this brain and finish or pause its operations before copying it to a server. Its original will be retained.");
      const directory = await mkdtemp(join(deviceDataRoot, "remote-handoff-")), destination = join(directory, "brain.omni");
      const operationId = randomUUID(), operation = storageOperationRuntime!.create(operationId, "export", brainId);
      engine!.holdInstanceDispatch(brainId);
      try {
        await repository.exportBundle(brainId, destination, "current", operation.hooks, async () => {
          if (service.instanceLifecycle.isLoaded(brainId) || actions.isBusy(brainId)) throw new Error("This brain became active before its hosting snapshot.");
        });
        operation.complete();
        return { path: destination, cleanup: () => rm(directory, { recursive: true, force: true }) };
      } catch (error) { operation.fail(error); await rm(directory, { recursive: true, force: true }); throw error; }
      finally { engine!.releaseInstanceDispatch(brainId); storageOperationRuntime!.finish(operationId); }
    }
  });
  const settings = new StudioSettingsService({ admit: (_id, bytes) => catalogAdmission(bytes) });
  companionSettings = settings;
  registerStudioInterfaceOperations(settings, command => {
    if (!mainWindow || mainWindow.isDestroyed() || mainWindow.webContents.isDestroyed()) return false;
    mainWindow.webContents.send(IPC.appSettings.interfaceCommand, command);
    return true;
  });
  studioConfiguration = settings;
  pluginApplicationRuntime = new PluginApplicationService({ plugins,
    statePath: join(deviceDataRoot, "application-addons", "settings.json"), app,
    services: () => ({ app, engine, brains: service, repository, tools, plugins,
      pluginRuntime: pluginRuntimeService, pluginBackends, remoteHosting: remoteHostingRuntime?.service,
      resources: resourcePlanner, deviceResources, registry, jobs, userProfile,
      calendars: calendarIntegration.api, mcp: mcpClient, questions: questionService, clock, automations, triggers, modelTools,
      settings, interfaceSettings,
      ipc: ipcMain, menus: Menu, dialogs: dialog, protocols: protocol,
      windows: BrowserWindow, openStudio: showOrCreateMainWindow }),
    windows: { all: () => BrowserWindow.getAllWindows(), subscribe: listener => {
      const created = (_event: Electron.Event, window: BrowserWindow) => listener(window);
      app.on("browser-window-created", created);
      return () => app.removeListener("browser-window-created", created);
    } },
    admit: (bytes, purpose) => userProfileResources.admitMemory(bytes, purpose),
    checkWrite: bytes => userProfileResources.checkWrite(bytes)
  });
  registerCommonSettingsOperations(settings, {
    interface: interfaceSettings, repository, service, tools, questions, voice: new InstanceVoiceService(repository, clock),
    profile: userProfile, vault: linkedVault, processMemory, capture: imaginationCapture, plugins,
    advice: { settings: () => advice.globalSettings(), configure: async (_id, input, guard) => {
      const clean = { ...input, configuration: validateExternalAdviceConfiguration(input.configuration) };
      await guard();
      // Connection edits are installation-wide. They never mint permission for
      // this brain, another brain, or a future imported brain.
      const saved = await advice.configureGlobal(clean, guard);
      adviceCredentialEpoch += 1;
      for (const id of reviewerOwners) actionReviewer.configurationChanged(id);
      return saved;
    } }, background: () => backgroundRuntime
  });
  for (const operation of brainSettings.operations()) settings.register({ ...operation,
    description: operation.mutates ? "Changes queue at the existing safe boundary. Finish the current reply; queued is not applied. Read brain.operation-status in a later turn rather than polling behind your own active turn." : "Read actual saved metadata or an existing operation receipt; no brain is loaded.",
    prepare: (context, args) => brainSettings.prepare(context.brainId, operation.id, args),
    execute: (context, args) => {
      if (!context.authority) throw new Error("Brain setting changes require current host authority.");
      return brainSettings.execute(context.brainId, operation.id, args, context.requestId, context.signal, context.authority);
    }
  });
  const pluginSettings = new PluginSettingsBridge({ plugins, runtime: runtimeModules, backend: pluginBackends,
    application: pluginApplicationRuntime, permissions: async id => (await repository.toolPermissionSnapshot(id)).records });
  for (const operation of pluginSettingsOperations) {
    const operationId = `plugins.${operation.id}`;
    const installation = ["list", "package", "enable", "activate", "edit"].includes(operation.id) || operation.id.startsWith("application");
    settings.register({ ...operation, id: operationId, scope: installation ? "installation" : "brain",
      ...(["backend.configure", "backend.revoke"].includes(operation.id) ? { description: "Exact native module settings queue until the current reply and earlier work settle. Finish the reply; a saved paused continuation is not discarded. Check brain.operation-status later." } : {}),
      prepare: (context, args) => pluginSettings.prepare(context.brainId, operation.id, args, context.signal, context.requireCurrent),
      execute: async (context, args) => {
        if (["backend.configure", "backend.revoke"].includes(operation.id)) {
          if (!context.authority) throw new Error("Native module changes require current host authority.");
          const brain = await repository.get(context.brainId, false);
          return workspaceControls.queueDeferredSettingsOperation(context.brainId, {
            expectedConfigSha256: resourceConfigurationHash(brain.config), settingOperation: operationId
          }, context.signal, context.authority, guard => pluginSettings.execute(context.brainId, operation.id, args,
            context.requestId, guard.signal, guard.assertCurrent));
        }
        return pluginSettings.execute(context.brainId, operation.id, args, context.requestId, context.signal, context.requireCurrent);
      }
    });
  }
  const connectionSettings = new ConnectionSettingsBridge({ maps, basemaps: mapBasemaps, calendars, mcp,
    remoteHosts: remoteHostingRuntime.service, modelCatalog, adobeDocuments, creativeCloud });
  for (const operation of connectionSettings.operations()) settings.register({ ...operation,
    prepare: (context, args) => connectionSettings.prepare(context.brainId, operation.id, args, context.signal, context.requireCurrent),
    execute: (context, args) => connectionSettings.execute(context.brainId, operation.id, args, context.requestId, context.signal, context.requireCurrent)
  });
  const executionSettings = new ExecutionSettingsBridge({ repository, workspaceControls,
    decoderExecution, cachedDecoderExecution, nativeOperationAuto, regionalExecution });
  for (const operation of executionSettings.operations()) settings.register({ ...operation,
    description: "Native RPCs, including native status reads, queue until the current reply/tool drain ends. Finish this turn; do not poll behind your own active turn. Read the returned operation through brain.operation-status in a later turn. Existing loaded-owner, source and resource checks remain in effect.",
    prepare: (context, args) => executionSettings.prepare(context.brainId, operation.id, args),
    execute: (context, args) => {
      if (!context.authority) throw new Error("Execution settings require current host authority.");
      return executionSettings.execute(context.brainId, operation.id, args, context.requestId, context.signal, context.authority);
    }
  });
  tools.setStudioSettingsService(settings);
  const publishSettings = (channel: string, value: unknown) => {
    for (const window of BrowserWindow.getAllWindows()) {
      if (window.isDestroyed() || window.webContents.isDestroyed() || window !== mainWindow && !remoteHostingRuntime?.service.owns(window.webContents.id)) continue;
      window.webContents.send(channel, value);
    }
  };
  disposeAppSettingsIpc = registerAppSettingsIpc({ ipc: ipcMain, requireTrustedSender, service: interfaceSettings,
    cudaStatus: () => cudaTorch?.status(),
    broadcast: snapshot => publishSettings(IPC.appSettings.changed, snapshot) });
  disposeSettingsEvents = settings.onChanged(event => publishSettings(IPC.appSettings.domainChanged, event));
  await pluginApplicationRuntime.initialize();
  disposePluginApplicationIpc = registerPluginApplicationIpc({ ipc: ipcMain, requireTrustedSender, service: pluginApplicationRuntime });
  mainWindow = await createWindow();
  // The recovery handoff flag is presentation-only. Bootstrap already
  // verified the selected portable runtime independently of any argument.
  if (!remoteServerRequested && portableBootstrap && portableBootstrap.platform !== "win32" &&
      process.argv.includes("--omni-portable-update-restored")) {
    const restored = await portableWorkspace.status().catch(() => undefined);
    if (restored && restored.state !== "blocked") {
      void dialog.showMessageBox(mainWindow, { type: "warning", title: "Desktop updates",
        message: "The update was not installed.",
        detail: "Studio reopened the verified previous version. Your saved workspace was kept.", buttons: ["OK"] })
        .catch(() => console.warn("Could not show the portable update recovery notice."));
    }
  }
  installWorkspaceTabsMenu({ menu: Menu, platform: process.platform,
    focusedStudio: () => {
      const focused = BrowserWindow.getFocusedWindow();
      if (!focused || focused.isDestroyed() || focused.webContents.isDestroyed()) return undefined;
      return focused === mainWindow || remoteHostingRuntime?.service.owns(focused.webContents.id)
        ? focused.webContents : undefined;
    } });
  backgroundRuntime = new BackgroundRuntimeController({
    store: new BackgroundRuntimePreferenceStore(
      join(deviceDataRoot, "background-runtime.json")
    ),
    scheduler: idleCognition,
    tray: new ElectronBackgroundTray(join(appPath, "build", "icon.svg")),
    hasVisibleWindows: () =>
      Boolean(mainWindow && !mainWindow.isDestroyed()),
    openStudio: showOrCreateMainWindow,
    requestAppQuit: () => app.quit(),
    resourceStatus: () => {
      const activeLearning = jobs.list().filter(
        (job) =>
          ["queued", "running", "cancelling"].includes(job.state) &&
          ["training", "ingestion", "crawl", "image", "audio", "video"].includes(
            job.kind
          )
      ).length;
      return activeLearning > 0
        ? `${activeLearning} foreground learning job${activeLearning === 1 ? "" : "s"} preempt optional cognition.`
        : "Idle neural work is capped at 12% duty; foreground work preempts it.";
    },
    permissionStatus: () =>
      "Organic external actions remain visible and use each mind's saved tool permissions."
  });
  await backgroundRuntime.initialize();
  const recoveryWindow = mainWindow;
  const recoverySequences = new Map<string, number>();
  const recoveryStarted = new Map<string, { wall: string; monotonic: number }>();
  const recoveryTiming = (brainId: string) => {
    const current = recoveryStarted.get(brainId) ?? { wall: new Date().toISOString(), monotonic: performance.now() };
    recoveryStarted.set(brainId, current);
    return { startedAt: current.wall, updatedAt: new Date().toISOString(), elapsedMs: Math.max(0, performance.now() - current.monotonic) };
  };
  const nextRecoverySequence = (brainId: string, candidate?: number): number => {
    const current = recoverySequences.get(brainId) ?? 0;
    const next = Math.max(current, candidate ?? current);
    recoverySequences.set(brainId, next + 1);
    return next;
  };
  void engine.start()
    .then(() => initialization.recoverAll(
      (brainId, error) => {
        console.error(
          `Initialization recovery paused for ${brainId}:`,
          error instanceof Error ? error.message : error
        );
      },
      (brainId, engineEvent) => {
        if (recoveryWindow.isDestroyed() || engineEvent.type !== "build-progress") return;
        recoveryWindow.webContents.send(IPC.brain.buildEvent, engineBuildProgressEvent({
          event: engineEvent,
          brainId,
          sequence: nextRecoverySequence(brainId, engineEvent.sequence),
          fallbackLabel: "Recovering OmniCortex native core",
          timing: recoveryTiming(brainId)
        }));
      },
      (brainId, progressEvent) => {
        if (recoveryWindow.isDestroyed()) return;
        const event = initialLearningBuildProgressEvent(progressEvent, nextRecoverySequence(brainId));
        const timing = recoveryTiming(brainId);
        recoveryWindow.webContents.send(IPC.brain.buildEvent, { ...timing, ...event, elapsedMs: event.elapsedMs ?? timing.elapsedMs });
      },
      (brainId, brain) => {
        if (recoveryWindow.isDestroyed() || brain.readiness.state !== "ready") return;
        recoveryWindow.webContents.send(IPC.brain.buildEvent, hostCommittedBuildProgressEvent({
          brainId,
          sequence: nextRecoverySequence(brainId),
          trainingLogWarning: initialization.trainingLogWarning(brainId),
          timing: recoveryTiming(brainId)
        }));
      }
    ))
    .catch((error: unknown) => {
      console.error(
        "Neural worker startup or initialization recovery failed:",
        error instanceof Error ? error.message : error
      );
    });
  const startupImports = [...pendingImports.splice(0), ...queuedOmniPaths(process.argv)];
  if (startupImports.length > 0) await importQueuedBundles(startupImports);
}

const hasSingleInstanceLock = app.requestSingleInstanceLock();
if (!hasSingleInstanceLock) {
  app.quit();
} else {
  if (portableBootstrap) assertPortableLaunchStillCurrent(portableBootstrap, portableBootstrapInput);
  app.on("second-instance", (_event, argv) => {
    void showOrCreateMainWindow().then(() =>
      importQueuedBundles(queuedOmniPaths(argv))
    );
  });

  app.on("open-file", (event, path) => {
    event.preventDefault();
    void importQueuedBundles(queuedOmniPaths([path]));
  });

  app.whenReady().then(bootstrap).catch((error) => {
    console.error("Failed to start Omni AGI Studio:", error);
    app.quit();
  });

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      void showOrCreateMainWindow();
    }
  });

  app.on("window-all-closed", () => {
    if (backgroundRuntime?.handleLastWindowClosed()) return;
    app.quit();
  });
  app.on("will-quit", () => {
    disposeMcpLibraryIpc?.(); disposeMcpLibraryIpc = undefined;
    desktopUpdates?.close(); disposeDesktopUpdatesIpc?.(); disposeDesktopUpdatesIpc = undefined;
    disposeNativeAgentsIpc?.(); disposeNativeAgentsIpc = undefined;
    disposeExternalAgentsIpc?.(); disposeExternalAgentsIpc = undefined;
    if (agentForkMonitor) clearInterval(agentForkMonitor);
    agentForkMonitor = undefined;
    remoteHostingRuntime?.dispose();
    // Keep handlers registered throughout asynchronous engine cleanup. The
    // renderer can still finish an in-flight health poll until its window has
    // closed; removing handlers in before-quit creates a noisy shutdown race.
    disposeIpc?.();
    disposeIpc = undefined;
    disposeAdobeIpc?.(); disposeAdobeIpc = undefined;
    disposeModelCatalogIpc?.(); disposeModelCatalogIpc = undefined;
    disposeStarterMaterialsIpc?.(); disposeStarterMaterialsIpc = undefined;
    disposeUserProfileIpc?.(); disposeUserProfileIpc = undefined;
    disposeAppSettingsIpc?.(); disposeAppSettingsIpc = undefined;
    disposeSettingsEvents?.(); disposeSettingsEvents = undefined;
    disposeTeachingIpc?.(); disposeTeachingIpc = undefined;
    linkedVaultRuntime?.dispose(); linkedVaultRuntime = undefined;
    linkedVaultSyncRuntime?.dispose(); linkedVaultSyncRuntime = undefined;
    void locationRuntime?.shutdown(); locationRuntime = undefined;
    locationHostRuntime = undefined;
    disposeLocationIpc?.(); disposeLocationIpc = undefined;
    disposeCalendarIpc?.(); disposeCalendarIpc = undefined;
    disposePluginBackendIpc?.(); disposePluginBackendIpc = undefined;
    touchBarController?.resetOwner();
    touchBarController = undefined;
    spillPoolAuthority?.close();
    spillPoolAuthority = undefined;
  });
  app.on("before-quit", (event) => {
    if (quitAfterCleanup) return;
    event.preventDefault();
    if (quitCleanupInProgress) return;
    quitCleanupInProgress = true;
    const releaseRemoteHostingAdmission = remoteHostingRuntime?.holdAdmissions();
    const buildBusy = initializationCoordinator?.isBusy() ?? false;
    const releaseShutdownAdmission = buildBusy ? undefined : brainService?.beginRuntimeShutdown();
    void (async () => {
      await storageOperationRuntime?.cancelAllAndWait();
      if (buildBusy) throw new Error("Initial Build is still running. Finish it or pause it through its own controls before quitting; no unsupported Build checkpoint has been claimed.");
      idleCognition?.stop();
      await idleCognition?.cancelActive();
      await workspaceControlRuntime?.close();
      await triggerWatchRuntime?.checkpointBeforeQuit();
      await clockRuntime?.checkpointBeforeQuit();
      await automationRuntime?.checkpointBeforeQuit();
      await environmentRuntime?.shutdown();
      await clipboardRuntime?.shutdown();
      await processMemoryWorkspaceRuntime?.shutdown();
      await processMemoryRuntime?.shutdown();
      await sparseSubstrateRuntime?.shutdown();
      await nativeUnlearningRuntime?.shutdown();
      await nativeCandidateToolRuntime?.shutdown();
      await localTeacherRuntime?.close();
      await apiTeacherRuntime?.close();
      await adobeDocumentRuntime?.close();
      await creativeCloudRuntime?.close();
      await calendarRuntime?.shutdown();
      await fileToolRuntime?.close();
      mapBasemapRuntime?.close();
      await mcpRootsRuntime?.close(); mcpDiagnosticsRuntime?.close();
      if (brainRepository && brainService) await checkpointLearningBeforeQuit({
        owners: () => brainRepository!.list(), status: id => brainService!.instanceStatus(id),
        unload: id => brainService!.unloadInstance(id), isLearning: id => learningCoordinator?.isLearning(id) ?? false,
        canSkipNeverBornFoundation: async id => neverBornFailedFoundationCanSkipShutdown(
          await brainRepository!.get(id, false), brainRepository!.brainDirectory(id), () =>
            !engine?.independentBrainWorkers || !sharedResources || !runtimeJobs || !initializationCoordinator ||
            initializationCoordinator.isBusy() || runtimeJobs.isLearning(id) ||
            (learningCoordinator?.isLearning(id) ?? false) || brainService!.instanceLifecycle.isLoaded(id) ||
            engine.pidForBrain(id) !== undefined || engine.ownedManagedProcessIds(id).length > 0 ||
            sharedResources.activeRuntimeEpoch(id) !== undefined),
        closeLearning: async () => { await learningCoordinator?.close(); }, stopWorker: async () => { await engine?.stop(); }
      });
      else { await learningCoordinator?.close(); await engine?.stop(); }
      await pluginApplicationRuntime?.close();
      disposePluginApplicationIpc?.();
      await clockRuntime?.flushRateHistory();
      companionAuthentication?.dispose(); companionAuthentication = undefined;
      backgroundRuntime?.dispose(); idleCognition?.stop(); mcpClient?.dispose();
      await mcpClient?.settleTaskWrites();
      questionDelivery?.close(); questionService?.close(); await imaginationAssemblyRuntime?.dispose(); await imaginationCaptureRuntime?.dispose(); mediaArtifacts?.dispose();
      mcpInteractionService?.close();
      mcpAppObservationDelivery?.close();
      mcpAppService?.dispose();
      await pluginInteractivePanelService?.dispose();
      await pluginRuntimeService?.dispose();
      ipcMain.removeHandler(PLUGIN_RUNTIME_REQUEST_CHANNEL);
      await htmlArtifactService?.dispose();
      await mobileGateway?.stop();
      modelCatalogRuntime?.close();
      osWorkRuntime?.close();
      // Checkpoint/unload RPCs still need the reviewed native-extension identity.
      // Retain its fail-closed provider until all fallible shutdown work settles.
      await nativeAgentMessageRuntime?.close();
      await sideChatRuntime?.close();
      disposeSideChatIpc?.();
      await nativeAgentMessageRuntime?.retryCleanup(undefined, undefined, nativeReplyRecovery);
      await nativeAgentRuntime?.close();
      for (const lease of nativeSpawnCleanup) { await lease.release({ closeChild: true }); nativeSpawnCleanup.delete(lease); }
      await externalAgentRuntime?.close();
      cliModelRuntime?.close();
      await remoteHostingRuntime?.close();
      await pluginBackendRuntime?.close();
      engine?.setTrustedBackendRequestProvider(undefined);
      // Never hand an installer live files or bypass the saved-work veto above.
      try { await desktopUpdates?.performAfterShutdown(); }
      catch (error) { dialog.showErrorBox("Omni update could not start", error instanceof Error ? error.message : String(error)); }
      quitAfterCleanup = true; app.quit();
    })().catch(error => {
      releaseRemoteHostingAdmission?.();
      releaseShutdownAdmission?.();
      storageOperationRuntime?.resumeAdmissions();
      idleCognition?.start();
      workspaceControlRuntime?.resumeAdmissions();
      clockRuntime?.start();
      triggerWatchRuntime?.resumeAdmissions();
      automationRuntime?.resumeAdmissions();
      quitCleanupInProgress = false;
      void desktopUpdates?.cancelInstall("Omni couldn’t finish saving. Finish or pause the active work, then retry the update.").catch(() => undefined);
      console.error("Quit paused; saved execution boundary not confirmed:", error);
      dialog.showErrorBox("Work has not reached a saved boundary", error instanceof Error ? error.message : String(error));
    });
  });
}
