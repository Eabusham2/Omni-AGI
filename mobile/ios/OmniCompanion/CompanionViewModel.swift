import Foundation
import Combine
#if canImport(UIKit)
import UIKit
#endif
import UniformTypeIdentifiers

@MainActor
final class CompanionViewModel: ObservableObject {
    @Published var endpointText = "http://127.0.0.1:41837"
    @Published var pairingCode = ""
    @Published private(set) var isPaired = false
    @Published private(set) var isConnecting = false
    @Published private(set) var brains: [BrainSummary] = []
    @Published var selectedBrainID = "" {
        didSet {
            guard !restoringBrainSelection else { return }
            guard selectedBrainID != oldValue else { return }
            if isChatting || isLearning || !queuedMessages.isEmpty || !draftTaskFiles.isEmpty {
                restoringBrainSelection = true
                selectedBrainID = oldValue
                restoringBrainSelection = false
                return
            }
            liveObservation.stop()
            voiceConversation.stop()
            resetResumeReview()
            bestWork = nil
            bestWorkTarget = -1
            questionList = []
            showingQuestions = false
            isCheckingQuestions = false
            instanceState = nil
            showingInstanceControls = false
            isCheckingInstance = false
            brainMapPage = nil
            brainMapPageError = nil
            showingBrainMap = false
            isCheckingMap = false
            recoveryPoints = nil
            isOperatingRecovery = false
            evolutionRuns = []
            isCheckingEvolution = false
            evolutionStatus = nil
            evolutionRequestID = UUID()
            agents = nil
            isCheckingAgents = false
            agentStatus = nil
            agentMergeReview = nil
            agentRequestID = UUID()
            clearBackupExport()
            clearResourceSettings()
            clearAccelerators()
            clearBrainSettings()
            clearGeneratedGallery()
            openedToolReview = nil
            openedReviewOwner = nil
            isReviewingTool = false
            historyRequestID = UUID()
            guard !selectedBrainID.isEmpty else { return }
            defaults.set(selectedBrainID, forKey: Keys.brainID)
            Task { await loadHistory() }
        }
    }
    @Published private(set) var messages: [DisplayMessage] = []
    @Published var draft = ""
    @Published private(set) var status = "Pair this device to the same persistent brain in Studio."
    @Published private(set) var isChatting = false
    @Published private(set) var isCheckingResume = false
    @Published private(set) var resumeStudioReview: SavedTurnStudioReview?
    @Published private(set) var resumeReviewNotice: String?
    private var resumeReviewTask: Task<Void, Never>?
    @Published private(set) var bestWork: BestWorkProgress?
    @Published var bestWorkTarget = -1
    @Published private(set) var isSteering = false
    @Published private(set) var pendingToolReviews: [String] = []
    @Published var openedToolReview: MobileToolReview?
    @Published private(set) var isReviewingTool = false
    private var openedReviewOwner: (brainID: String, turnID: String)?
    @Published private(set) var questionList: [MobileQuestion] = []
    @Published var showingQuestions = false
    @Published private(set) var isCheckingQuestions = false
    @Published private(set) var instanceState: MobileInstanceState?
    @Published var showingInstanceControls = false
    @Published private(set) var isCheckingInstance = false
    @Published private(set) var brainMapPage: MobileBrainMapPage?
    @Published private(set) var brainMapPageError: String?
    @Published var showingBrainMap = false
    @Published private(set) var isCheckingMap = false
    @Published private(set) var draftTaskFiles: [MobileTaskFile] = []
    @Published private(set) var recoveryPoints: MobileRecoveryPoints?
    @Published private(set) var isOperatingRecovery = false
    @Published private(set) var recoveryError: String?
    @Published private(set) var evolutionRuns: [MobileEvolutionRun] = []
    @Published private(set) var isCheckingEvolution = false
    @Published private(set) var evolutionStatus: String?
    @Published private(set) var agents: MobileAgentStatus?
    @Published private(set) var isCheckingAgents = false
    @Published private(set) var agentStatus: String?
    @Published private(set) var resources: MobileResourceSettings?
    @Published private(set) var isReviewingResources = false
    @Published private(set) var isRequestingSpillDrives = false
    @Published private(set) var resourcesError: String?
    private(set) var resourcesReviewID = UUID()
    private var resourceReviewTask: Task<Void, Never>?
    @Published private(set) var accelerators: MobileAcceleratorSettings?
    @Published private(set) var isReviewingAccelerators = false
    @Published private(set) var acceleratorError: String?
    @Published private(set) var acceleratorReviewID = UUID()
    private var acceleratorReviewTask: Task<Void, Never>?
    @Published private(set) var brainSettings: MobileBrainSettings?
    @Published private(set) var isReviewingBrainSettings = false
    @Published private(set) var brainSettingsError: String?
    private var brainSettingsRequest = UUID()
    @Published private(set) var generatedGallery: MobileGeneratedMediaPage?
    @Published private(set) var generatedFile: MobileGeneratedMediaFile?
    @Published private(set) var isLoadingGeneratedGallery = false
    @Published private(set) var generatedGalleryError: String?
    private var generatedGalleryRequest = UUID()
    private var generatedGalleryTask: Task<Void, Never>?
    @Published private(set) var isCopyingArchive = false
    @Published private(set) var isBuildingOnHost = false
    @Published private(set) var isMergingOnHost = false
    @Published private(set) var mergeStatus: String?
    @Published private(set) var mergeOperations: [MobileMergeOperation] = []
    @Published private(set) var isCheckingMerges = false
    @Published private(set) var buildError: String?
    @Published private(set) var buildMaterials: [MobileBuildMaterial] = []
    @Published private(set) var isPreparingBuildFiles = false
    @Published var includeRawHistory = true {
        didSet {
            guard includeRawHistory != oldValue else { return }
            if exportedArchive != nil { status = "History selection changed. Export again to save or share a new backup." }
            clearBackupExport()
        }
    }
    @Published private(set) var exportedArchive: MobileBackupArtifact?
    @Published private(set) var isAttaching = false
    @Published private(set) var isStopping = false
    @Published private(set) var isPausing = false
    @Published private(set) var isWarmingSteer = false
    @Published private(set) var queuedMessages: [QueuedMessage] = []
    var queuedCount: Int { queuedMessages.count }
    @Published private(set) var isLearning = false
    @Published private(set) var learningProgress: Double?
    @Published private(set) var hasOlderMessages = false
    @Published private(set) var isLoadingHistory = false
    let liveObservation = MobileLiveObservationController()
    let voiceConversation = CompanionVoiceConversation()

    private enum Keys {
        static let endpoint = "omni.companion.endpoint"
        static let brainID = "omni.companion.brain-id"
        static let deviceID = "omni.companion.device-id"
        static let token = "mobile-gateway-token"
    }

    private struct VoiceTurn {
        let id: String
        let ticket: UUID
        var result: String?
        var generationEnded = false
        private var sawTerminal = false
        private var sawNativeStop = false
        private var blocked = false

        init(id: String, ticket: UUID) { self.id = id; self.ticket = ticket }

        var mayContinue: Bool { sawTerminal && !blocked && (sawNativeStop || result != nil) }
        var mayFinishWaitingSpeech: Bool { !blocked && (!sawTerminal || mayContinue) }

        mutating func observe(_ frame: ChatFrame) {
            guard !sawTerminal else { blocked = true; return }
            sawTerminal = frame.isTerminal
            if sawTerminal { generationEnded = true }
            switch frame {
            case .result(let text): result = text
            case .replyCommitted, .phase: generationEnded = true
            case .state(let state, let detail):
                switch state {
                // Only the separate, correlated native receipt confirms Stop.
                // The gateway can subsequently frame that unwind as an error.
                case "stopped":
                    generationEnded = true
                    if detail == nil { sawNativeStop = true } else { blocked = true }
                case "failed", "cancelled", "suspended", "detached", "steered":
                    generationEnded = true; blocked = true
                case "complete", "no-reply": generationEnded = true
                default: break
                }
            case .toolReview(_, let pending, let label) where pending || label == "Approval needed in Studio":
                generationEnded = true; blocked = true
            case .activity(let label) where label == "Approval needed in Studio" || label == "Answer needed in Studio":
                generationEnded = true; blocked = true
            default: break
            }
        }
    }

    private let defaults: UserDefaults
    private let usesPersistentPairing: Bool
    private var client: (any CompanionGateway)?
    private var sessionRevision = UUID()
    private var evolutionRequestID = UUID()
    private var agentRequestID = UUID()
    private var agentMergeReview: MobileNativeMergeReview?
    private var restoringBrainSelection = false
    private var historyRequestID = UUID()
    private var nextBeforeSequence: Int?
    private var activeTurnID: String?
    private var warmingTurnID: String?
    private var warmingSteerTask: Task<Void, Never>?
    private var priorReplyTask: Task<Void, Never>?
    private var backupExportTask: (id: UUID, work: Task<Void, Never>)?
    private var activeTurnBrainID: String?
    private var activeBrainMessageID: String?
    private var activeChatTask: Task<Void, Never>?
    private var activeVoiceTurn: VoiceTurn?
    private var activeLearningTask: Task<Void, Never>?
    private var turnFailure: String?
    private var turnStatus: String?
    private var stopRequested = false

    init(defaults: UserDefaults = .standard, gateway: (any CompanionGateway)? = nil, autoRestore: Bool = true) {
        self.defaults = defaults
        self.usesPersistentPairing = gateway == nil
        self.client = gateway
        self.isPaired = gateway != nil
        let arguments = ProcessInfo.processInfo.arguments
        if usesPersistentPairing && arguments.contains("--reset-pairing") {
            KeychainStore.delete(account: Keys.token)
            defaults.removeObject(forKey: Keys.endpoint)
            defaults.removeObject(forKey: Keys.brainID)
            defaults.removeObject(forKey: Keys.deviceID)
        }
        endpointText = Self.argument(after: "--gateway-endpoint", in: arguments)
            ?? defaults.string(forKey: Keys.endpoint)
            ?? endpointText
        pairingCode = Self.argument(after: "--pair-code", in: arguments) ?? ""
        if autoRestore { Task { await restoreSession() } }
    }

    var selectedBrain: BrainSummary? {
        brains.first(where: { $0.id == selectedBrainID })
    }

    var selectedBrainName: String {
        selectedBrain?.name ?? "Persistent brain"
    }

    var captureTarget: CompanionCaptureTarget? {
        guard !voiceConversation.isBusy else { return nil }
        return readyCaptureTarget
    }

    private var readyCaptureTarget: CompanionCaptureTarget? {
        guard isPaired, !liveObservation.isBusy, !isChatting, !isLearning, !isCheckingResume, !isLoadingHistory,
              let brain = selectedBrain, brain.readiness == "ready" else { return nil }
        return CompanionCaptureTarget(brainID: brain.id, sessionRevision: sessionRevision)
    }

    var voiceTarget: CompanionCaptureTarget? {
        guard !voiceConversation.isBusy else { return nil }
        return readyVoiceTarget
    }

    private var readyVoiceTarget: CompanionCaptureTarget? {
        guard !isAttaching, !isStopping, !isWarmingSteer, !isBuildingOnHost, !isMergingOnHost,
              queuedMessages.isEmpty, draftTaskFiles.isEmpty, client != nil else { return nil }
        return readyCaptureTarget
    }

    func startVoice(audio: any CompanionVoiceAudio, target: CompanionCaptureTarget, allowSpokenInterrupt: Bool = false) {
        guard voiceTarget == target else { return }
        let checkPairing: (() async throws -> Void)?
        if let gateway = client as? GatewayClient { checkPairing = { try await gateway.checkVoicePairing() } }
        else { checkPairing = nil }
        voiceConversation.start(audio: audio, allowSpokenInterrupt: allowSpokenInterrupt, checkPairing: checkPairing, accessLost: { [weak self] error in
            if (error as? GatewayError)?.status == 401 { self?.handle(error) }
        }, requestSpokenStop: { [weak self] ticket in
            self?.stopForSpokenInterruption(ticket: ticket, target: target) == true
        }) { [weak self] text, ticket in
            guard let self, self.readyVoiceTarget == target else { return false }
            self.startChat(text, voiceTicket: ticket)
            return self.activeVoiceTurn?.ticket == ticket
        }
    }

    func stopVoice() {
        let cancel = activeVoiceTurn.map { voiceConversation.isWaiting(ticket: $0.ticket) } == true
        voiceConversation.stop()
        if cancel { stopTurn() }
    }

    func startLiveObservation(_ source: MobileLiveSource, target: CompanionCaptureTarget, sensor: any MobileLiveSensor) {
        guard source != .deviceScreen, captureTarget == target, let gateway = client as? any MobileLiveObservationGateway else { return }
        liveObservation.start(brainID: target.brainID, source: source, gateway: gateway, sensor: sensor)
    }

    #if canImport(UIKit)
    func startDeviceScreen(target: CompanionCaptureTarget) {
        guard captureTarget == target, let gateway = client as? GatewayClient else { return }
        guard let sensor = SystemScreenBroadcastSensor(address: gateway.pairingEndpoint.absoluteString,
            updatePicker: { [weak liveObservation] visible in liveObservation?.updateBroadcastPicker(visible) }) else {
            liveObservation.explain("Full device screen sharing requires a provisioned iPhone or iPad companion. App screen is separate.")
            return
        }
        liveObservation.start(brainID: target.brainID, source: .deviceScreen, gateway: gateway, sensor: sensor)
    }
    #endif

    func pair() {
        guard !isConnecting else { return }
        isConnecting = true
        status = "Contacting Studio…"
        let revision = sessionRevision
        Task {
            defer { if sessionRevision == revision { isConnecting = false } }
            do {
                let pairingClient = try GatewayClient(endpoint: endpointText)
                #if canImport(UIKit)
                let deviceName = UIDevice.current.name
                #else
                let deviceName = "Swift companion contract host"
                #endif
                let session = try await pairingClient.pair(code: pairingCode, deviceName: deviceName)
                guard sessionRevision == revision else { return }
                try KeychainStore.save(session.token, account: Keys.token)
                defaults.set(session.endpoint.absoluteString, forKey: Keys.endpoint)
                defaults.set(session.deviceID, forKey: Keys.deviceID)
                endpointText = session.endpoint.absoluteString
                pairingCode = ""
                client = try GatewayClient(endpoint: endpointText, token: session.token)
                isPaired = true
                try await loadBrains()
            } catch {
                if sessionRevision == revision { status = Self.friendly(error) }
            }
        }
    }

    func disconnect() {
        liveObservation.stop()
        voiceConversation.stop()
        activeVoiceTurn = nil
        sessionRevision = UUID()
        historyRequestID = UUID()
        activeChatTask?.cancel()
        activeChatTask = nil
        warmingSteerTask?.cancel()
        priorReplyTask?.cancel()
        warmingSteerTask = nil
        priorReplyTask = nil
        warmingTurnID = nil
        isWarmingSteer = false
        activeLearningTask?.cancel()
        activeLearningTask = nil
        clearBackupExport()
        includeRawHistory = true
        if usesPersistentPairing { KeychainStore.delete(account: Keys.token) }
        defaults.removeObject(forKey: Keys.brainID)
        defaults.removeObject(forKey: Keys.deviceID)
        client = nil
        brains = []
        messages = []
        isCopyingArchive = false
        isBuildingOnHost = false
        isMergingOnHost = false
        mergeStatus = nil
        mergeOperations = []
        isCheckingMerges = false
        buildError = nil
        buildMaterials = []
        isPreparingBuildFiles = false
        draftTaskFiles = []
        clearResourceSettings()
        clearAccelerators()
        clearBrainSettings()
        clearGeneratedGallery()
        isAttaching = false
        isChatting = false
        resetResumeReview()
        bestWork = nil
        isSteering = false
        pendingToolReviews = []
        openedToolReview = nil
        openedReviewOwner = nil
        isReviewingTool = false
        isStopping = false
        isPausing = false
        isLearning = false
        isConnecting = false
        learningProgress = nil
        selectedBrainID = ""
        queuedMessages = []
        activeTurnID = nil
        activeTurnBrainID = nil
        activeBrainMessageID = nil
        isLoadingHistory = false
        hasOlderMessages = false
        nextBeforeSequence = nil
        isPaired = false
        status = "Disconnected locally. Revoke the device in Studio to invalidate it everywhere."
    }

    func refreshBrains() {
        guard !isChatting, !isLearning, queuedMessages.isEmpty else { return }
        let revision = sessionRevision
        Task {
            do { try await loadBrains() }
            catch { if revision == sessionRevision { handle(error) } }
        }
    }

    func sendOrQueue() {
        guard !isAttaching, !isCheckingResume else { return }
        let input = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty, !isStopping else { return }
        guard client != nil, selectedBrain?.readiness == "ready" else {
            status = "Choose a ready brain before sending. Your draft is kept."
            return
        }
        voiceConversation.stop()
        draft = ""
        if isChatting {
            queuedMessages.append(QueuedMessage(input: input))
            status = "Queued \(queuedCount) message\(queuedCount == 1 ? "" : "s"); the current turn continues."
            return
        }
        startChat(input)
    }

    func resumeSavedTurn() {
        guard !isChatting, !isLearning, !isCheckingResume, let client, let brain = selectedBrain,
              brain.readiness == "ready" else { return }
        voiceConversation.stop()
        resumeStudioReview = nil
        resumeReviewNotice = nil
        let revision = sessionRevision
        isCheckingResume = true
        resumeReviewTask = Task {
            defer { if revision == sessionRevision && !Task.isCancelled { isCheckingResume = false; resumeReviewTask = nil } }
            do {
                let saved = try await client.savedTurn(brainID: brain.id)
                guard !Task.isCancelled, revision == sessionRevision, selectedBrainID == brain.id, !isChatting, !isLearning else { return }
                switch saved {
                case .none: showResumeReviewNotice("No detached saved reply is ready to resume.")
                case .ready(let turn): startChat("", resuming: turn)
                case .studioReview(let review): resumeStudioReview = review
                }
            } catch {
                if !Task.isCancelled, revision == sessionRevision, selectedBrainID == brain.id {
                    handle(error)
                    if isPaired { resumeReviewNotice = status }
                }
            }
        }
    }

    func dismissResumeStudioReview() {
        resumeStudioReview = nil
        showResumeReviewNotice("The saved reply is still paused.")
    }

    func requestResumeStudioReview(_ review: SavedTurnStudioReview) {
        guard resumeStudioReview == review, !isCheckingResume, !isChatting, !isLearning,
              let client, let brain = selectedBrain else { return }
        resumeStudioReview = nil
        isCheckingResume = true
        showResumeReviewNotice(review.isConnection ? "Reconnecting the exact reviewed app…" : "Confirming the exact saved-reply review…")
        let revision = sessionRevision
        resumeReviewTask = Task {
            defer { if revision == sessionRevision && !Task.isCancelled { isCheckingResume = false; resumeReviewTask = nil } }
            do {
                let approved = try await client.requestSavedTurnStudioReview(brainID: brain.id, review: review)
                guard !Task.isCancelled, revision == sessionRevision, selectedBrainID == brain.id else { return }
                if review.disclosure != nil {
                    if case .studioReview(let next) = try await client.savedTurn(brainID: brain.id) {
                        guard !Task.isCancelled, revision == sessionRevision, selectedBrainID == brain.id else { return }
                        resumeStudioReview = next
                    } else { showResumeReviewNotice("Exact review completed. Choose Resume saved reply to continue.") }
                    return
                }
                if review.isConnection {
                    showResumeReviewNotice(approved ? "Studio restored the app connection. Choose Resume saved reply to check the checkpoint again."
                        : "Studio did not reconnect the app. The saved reply is still paused.")
                } else {
                    showResumeReviewNotice(approved ? "Studio approved the retained files. Choose Resume saved reply to continue."
                        : "Studio did not approve the retained files. The saved reply is still paused.")
                }
            } catch {
                if !Task.isCancelled, revision == sessionRevision, selectedBrainID == brain.id {
                    handle(error)
                    if isPaired { resumeReviewNotice = status }
                }
            }
        }
    }

    private func resetResumeReview() {
        resumeReviewTask?.cancel()
        resumeReviewTask = nil
        resumeStudioReview = nil
        resumeReviewNotice = nil
        isCheckingResume = false
    }

    private func showResumeReviewNotice(_ message: String) {
        resumeReviewNotice = message
        status = message
    }

    func pauseTurn() {
        guard !isStopping, !isPausing, !isWarmingSteer, let client, let brainID = activeTurnBrainID, let turnID = activeTurnID else { return }
        voiceConversation.stop()
        let revision = sessionRevision
        isPausing = true
        Task {
            do {
                let requested = try await client.pause(brainID: brainID, turnID: turnID)
                guard revision == sessionRevision, activeTurnID == turnID else { return }
                isPausing = requested
                status = requested ? "Waiting for Studio to save the paused reply…" : "This turn can’t pause at its current point."
            } catch {
                if revision == sessionRevision, activeTurnID == turnID { isPausing = false; handle(error) }
            }
        }
    }

    func stopTurn() {
        guard !isStopping, let client, let brainID = activeTurnBrainID, let turnID = activeTurnID else { return }
        voiceConversation.stop()
        requestTurnStop(client: client, brainID: brainID, turnID: turnID, replacement: warmingTurnID)
    }

    private func stopForSpokenInterruption(ticket: UUID, target: CompanionCaptureTarget) -> Bool {
        guard isPaired, isChatting, !isStopping, !stopRequested, !isPausing, !isWarmingSteer, queuedMessages.isEmpty,
              target.sessionRevision == sessionRevision, target.brainID == selectedBrainID, target.brainID == activeTurnBrainID,
              let client, let turn = activeVoiceTurn, turn.id == activeTurnID, turn.ticket == ticket,
              !turn.generationEnded, voiceConversation.isWaiting(ticket: ticket) else { return false }
        requestTurnStop(client: client, brainID: target.brainID, turnID: turn.id, voiceTicket: ticket)
        return true
    }

    private func requestTurnStop(client: any CompanionGateway, brainID: String, turnID: String, replacement: String? = nil,
        voiceTicket: UUID? = nil) {
        let revision = sessionRevision
        isStopping = true
        stopRequested = true
        status = "Stopping this turn…"
        Task {
            if let voiceTicket {
                guard revision == sessionRevision, activeTurnID == turnID, activeTurnBrainID == brainID,
                      activeVoiceTurn?.ticket == voiceTicket, activeVoiceTurn?.generationEnded == false,
                      voiceConversation.isWaiting(ticket: voiceTicket) else { return }
            }
            do {
                if let replacement { _ = try? await client.cancel(brainID: brainID, turnID: replacement) }
                let requested = try await client.cancel(brainID: brainID, turnID: turnID)
                guard revision == sessionRevision, activeTurnID == turnID else { return }
                // Acceptance is not worker acknowledgement. Keep receiving the
                // exact turn until Studio sends its terminal disposition.
                status = requested > 0 ? "Stop requested; waiting for Studio…" : "Waiting for Studio to confirm how this turn finished…"
            } catch {
                guard revision == sessionRevision, activeTurnID == turnID else { return }
                isStopping = false
                if (error as? GatewayError)?.status == 401 { handle(error) }
                else { status = "Stop is not confirmed: \(Self.friendly(error))" }
            }
        }
    }

    func steerBestWork(broadcast: Bool = false) {
        guard !isStopping, !isSteering, let progress = bestWork, progress.active,
              let client, let turnID = activeTurnID, let brainID = activeTurnBrainID else { return }
        let original = draft, text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        voiceConversation.stop()
        let revision = sessionRevision, target = broadcast ? -1 : bestWorkTarget
        isSteering = true
        Task {
            defer { if revision == sessionRevision, activeTurnID == turnID { isSteering = false } }
            do {
                try await client.steerBestWork(brainID: brainID, turnID: turnID, episodeID: progress.episodeId,
                    branchIndex: target < 0 ? nil : target, text: text)
                guard revision == sessionRevision, activeTurnID == turnID else { return }
                if draft == original { draft = "" }
                status = target < 0 ? "Direction sent to all branches." : "Direction sent to branch \(target + 1)."
            } catch {
                if revision == sessionRevision, activeTurnID == turnID { handle(error) }
            }
        }
    }

    func steerReply() {
        if bestWork?.active == true { steerBestWork(broadcast: true); return }
        guard !isStopping, !isPausing, !isWarmingSteer, let client,
              let predecessor = activeTurnID, let brainID = activeTurnBrainID else { return }
        let original = draft, input = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty else { return }
        voiceConversation.stop()
        let revision = sessionRevision, turnID = UUID().uuidString, replyID = "pending-\(turnID)"
        warmingTurnID = turnID
        isWarmingSteer = true
        status = "Steer requested; waiting for the original reply’s safe boundary…"
        warmingSteerTask = Task { [weak self] in
            guard let self else { return }
            var caught: Error?
            do {
                try await client.streamChat(brainID: brainID, input: input, turnID: turnID,
                    attachmentIDs: [], replacesTurnID: predecessor) { [weak self] frame in
                    await self?.receiveSteeredReply(frame, brainID: brainID, predecessor: predecessor, turnID: turnID,
                        replyID: replyID, input: input, original: original, revision: revision)
                }
            } catch { caught = error }
            guard revision == self.sessionRevision else { return }
            if self.activeTurnID == turnID {
                self.finishTurn(error: caught, replyID: replyID, turnID: turnID, revision: revision)
            } else if self.warmingTurnID == turnID {
                self.warmingTurnID = nil
                self.isWarmingSteer = false
                self.status = caught.map(Self.friendly) ?? "Studio did not accept the Steer. Queued messages were kept."
            }
            if self.warmingTurnID == nil { self.warmingSteerTask = nil }
        }
    }

    private func receiveSteeredReply(_ frame: ChatFrame, brainID: String, predecessor: String, turnID: String,
        replyID: String, input: String, original: String, revision: UUID) {
        guard revision == sessionRevision, selectedBrainID == brainID else { return }
        if warmingTurnID == turnID {
            switch frame {
            case .inputAccepted, .token, .replyCommitted, .result:
                guard !stopRequested, activeTurnID == predecessor || activeTurnID == nil else { return }
                priorReplyTask = activeChatTask
                activeChatTask = warmingSteerTask
                activeTurnID = turnID
                activeTurnBrainID = brainID
                activeBrainMessageID = replyID
                warmingTurnID = nil
                isWarmingSteer = false
                isChatting = true
                isStopping = false
                isPausing = false
                stopRequested = false
                turnFailure = nil
                turnStatus = nil
                bestWork = nil
                if draft == original { draft = "" }
                messages.append(DisplayMessage(id: "local-human-\(turnID)", role: "human", content: input, pending: false))
                messages.append(DisplayMessage(id: replyID, role: "brain", content: "", pending: true))
                status = "Steered reply started."
            case .failure(let message, _):
                status = message
                warmingTurnID = nil
                isWarmingSteer = false
                return
            default: return
            }
        }
        consume(frame, replyID: replyID, turnID: turnID, revision: revision)
    }

    func openToolReview(_ id: String) {
        guard !isReviewingTool, pendingToolReviews.contains(id), let client,
              let brainID = activeTurnBrainID, let turnID = activeTurnID else { return }
        let revision = sessionRevision
        isReviewingTool = true
        Task {
            defer { if revision == sessionRevision, activeTurnID == turnID { isReviewingTool = false } }
            do {
                let review = try await client.toolReview(brainID: brainID, turnID: turnID, actionID: id)
                guard revision == sessionRevision, activeTurnID == turnID, pendingToolReviews.contains(id) else { return }
                openedReviewOwner = (brainID, turnID)
                openedToolReview = review
            } catch {
                if revision == sessionRevision, activeTurnID == turnID { handle(error) }
            }
        }
    }

    func openOutstandingToolReview() {
        guard !isReviewingTool, let client, let brain = selectedBrain, brain.readiness == "ready" else { return }
        let revision = sessionRevision
        isReviewingTool = true
        Task {
            defer { if revision == sessionRevision, selectedBrainID == brain.id { isReviewingTool = false } }
            do {
                let references = try await client.outstandingToolReviews(brainID: brain.id)
                guard revision == sessionRevision, selectedBrainID == brain.id else { return }
                guard let reference = references.first else { status = "No outstanding phone tool reviews."; return }
                let review = try await client.toolReview(brainID: brain.id, turnID: reference.turnId, actionID: reference.actionEventId)
                guard revision == sessionRevision, selectedBrainID == brain.id else { return }
                openedReviewOwner = (brain.id, reference.turnId)
                openedToolReview = review
            } catch {
                if revision == sessionRevision, selectedBrainID == brain.id { handle(error) }
            }
        }
    }

    func resolveToolReview(_ review: MobileToolReview, approve: Bool) {
        guard !isReviewingTool, openedToolReview == review, let client, let owner = openedReviewOwner,
              selectedBrainID == owner.brainID else { return }
        let brainID = owner.brainID, turnID = owner.turnID
        let revision = sessionRevision
        isReviewingTool = true
        Task {
            defer { if revision == sessionRevision, selectedBrainID == brainID { isReviewingTool = false } }
            do {
                let state = try await client.resolveToolReview(brainID: brainID, turnID: turnID, review: review, approve: approve)
                guard revision == sessionRevision, selectedBrainID == brainID else { return }
                if state != "approval-required" { pendingToolReviews.removeAll { $0 == review.actionEventId } }
                openedToolReview = nil
                status = state == "approval-required" ? "The review changed. Open the new proposal."
                    : (state == "failed" ? "The approved tool did not complete." : (approve ? "Tool approval recorded." : "Tool declined."))
            } catch {
                if revision == sessionRevision, selectedBrainID == brainID { openedToolReview = nil; handle(error) }
            }
        }
    }

    func openBrainMap() { readBrainMap(regionID: nil, cursor: nil) }

    func routerActivityGateway(brainID: String) -> (any MobileRouterActivityGateway)? {
        guard isPaired, selectedBrainID == brainID, selectedBrain?.readiness == "ready" else { return nil }
        return client as? any MobileRouterActivityGateway
    }

    func readBrainMap(regionID: String?, cursor: String? = nil, view: String? = nil, moduleID: String? = nil, row: Int? = nil,
                      ownerID: String? = nil, subjectID: String? = nil) {
        guard !isCheckingMap, let client, let brain = selectedBrain, brain.readiness == "ready" else { return }
        let session = sessionRevision
        isCheckingMap = true
        brainMapPageError = nil
        Task {
            defer { if session == sessionRevision, selectedBrainID == brain.id { isCheckingMap = false } }
            do {
                let next = try await client.brainMap(brainID: brain.id, regionID: regionID, cursor: cursor, view: view,
                    moduleID: moduleID, row: row, ownerID: ownerID, subjectID: subjectID)
                guard session == sessionRevision, selectedBrainID == brain.id else { return }
                if cursor != nil, next.view != "inspect", let previous = brainMapPage, previous.regionId == next.regionId,
                   previous.view == next.view, previous.moduleId == next.moduleId, previous.row == next.row,
                   previous.ownerId == next.ownerId, previous.subjectId == next.subjectId {
                    var ids = Set(previous.records.map(\.id))
                    brainMapPage = MobileBrainMapPage(schemaVersion: next.schemaVersion, regionId: next.regionId,
                        available: next.available, reason: next.reason,
                        records: previous.records + next.records.filter { ids.insert($0.id).inserted }, nextCursor: next.nextCursor,
                        view: next.view, moduleId: next.moduleId, row: next.row, moduleRows: next.moduleRows, ownerId: next.ownerId,
                        subjectId: next.subjectId, graph: next.graph)
                } else { brainMapPage = next }
                showingBrainMap = true
            } catch {
                guard session == sessionRevision, selectedBrainID == brain.id else { return }
                if view == "combined", cursor != nil, brainMapPage?.view == view, (error as? GatewayError)?.status != 401 {
                    brainMapPageError = Self.friendly(error)
                } else {
                    showingBrainMap = false
                    handle(error)
                }
            }
        }
    }

    private func clearResourceSettings() {
        resourcesReviewID = UUID()
        resourceReviewTask?.cancel()
        resourceReviewTask = nil
        resources = nil
        isReviewingResources = false
        isRequestingSpillDrives = false
        resourcesError = nil
    }

    func refreshResources(brainID: String, reviewedID: UUID? = nil, mode: String? = nil, percent: Int? = nil,
                          context: Int? = nil, confirmedRamAutoIncrease: Bool? = nil, storage: MobileStorageBudget? = nil,
                          requestSpillDrives: Bool = false, spillDirectories: [MobileHostFolderReview]? = nil) {
        let storageOperation = storage != nil || requestSpillDrives
        guard !isReviewingResources, let client, let brain = selectedBrain, brain.id == brainID,
              brain.readiness == "ready" else { return }
        if storageOperation && (mode != nil || percent != nil || context != nil || confirmedRamAutoIncrease != nil ||
            storage != nil && requestSpillDrives) { return }
        let revision = sessionRevision, requestID = UUID(), existing = resources
        if (mode != nil || storageOperation) && (existing == nil || reviewedID != resourcesReviewID) {
            resourcesError = "Refresh and review the current Studio settings before applying."
            return
        }
        if storageOperation && (isChatting || isLearning || (requestSpillDrives ? existing?.canRequestSpillDrives != true : existing?.storage == nil)) {
            resourcesError = "Finish the current work and review this brain’s storage budget again."
            return
        }
        resourcesReviewID = requestID
        isReviewingResources = true
        isRequestingSpillDrives = requestSpillDrives
        resourcesError = nil
        resourceReviewTask = Task {
            let current = { self.sessionRevision == revision && self.selectedBrainID == brainID && self.resourcesReviewID == requestID }
            defer {
                if current() { resourceReviewTask = nil; isReviewingResources = false; isRequestingSpillDrives = false }
            }
            do {
                guard current() else { return }
                let result: MobileResourceSettings
                if requestSpillDrives {
                    guard let existing else { return }
                    if let spillDirectories { result = try await client.authorizeSpillDirectories(brainID: brainID, reviewed: existing, directories: spillDirectories) }
                    else { result = try await client.requestSpillDrives(brainID: brainID, reviewed: existing) }
                } else if let storage {
                    guard let existing else { return }
                    result = try await client.updateStorageBudget(brainID: brainID, reviewed: existing, storage: storage)
                } else {
                    result = try await client.resourceSettings(brainID: brainID, reviewed: mode == nil ? nil : existing,
                        mode: mode, percent: percent, context: context, confirmedRamAutoIncrease: confirmedRamAutoIncrease)
                }
                guard current() else { return }
                resources = result
                if requestSpillDrives { status = "Spill drives authorized on Studio." }
                else if storage != nil { status = "Storage budget saved on Studio." }
                else if mode != nil { status = "Resource settings saved on Studio." }
            } catch {
                if current() {
                    resourcesError = Self.friendly(error)
                    if requestSpillDrives { status = "No spill drives were confirmed." }
                }
            }
        }
    }

    func hostSpillDirectories(brainID: String, reviewedID: UUID, path: String?, offset: Int?) async throws -> MobileHostFolderPage {
        guard let client, selectedBrainID == brainID, resourcesReviewID == reviewedID, let saved = resources else {
            throw GatewayError(status: nil, message: "Refresh resources before browsing host folders.")
        }
        let revision = sessionRevision
        let page = try await client.hostSpillDirectories(brainID: brainID, path: path, offset: offset)
        guard sessionRevision == revision, selectedBrainID == brainID, resourcesReviewID == reviewedID,
              page.configSha256 == saved.configSha256 else { throw GatewayError(status: nil, message: "The brain or its resource selection changed.") }
        return page
    }

    func inspectInstance() { refreshInstance(operation: nil, revision: nil) }

    private func clearAccelerators() {
        acceleratorReviewID = UUID()
        acceleratorReviewTask?.cancel()
        acceleratorReviewTask = nil
        accelerators = nil
        isReviewingAccelerators = false
        acceleratorError = nil
    }

    func refreshAccelerators(brainID: String, reviewedHash: String? = nil, allocation: MobileAcceleratorAllocation? = nil,
                             reviewedID: UUID? = nil, regionalProjection: MobileRegionalProjectionChange? = nil) {
        guard !isReviewingAccelerators, let client, let brain = selectedBrain,
              brain.id == brainID, brain.readiness == "ready", allocation == nil || regionalProjection == nil else { return }
        let reviewed = accelerators
        if allocation != nil || regionalProjection != nil {
            guard !isChatting, !isLearning, let reviewed, reviewed.configSha256 == reviewedHash,
                  regionalProjection == nil || (reviewedID == acceleratorReviewID && reviewed.regionalProjection != nil) else {
                acceleratorError = "Refresh and review the current Studio settings before applying."
                return
            }
        }
        let revision = sessionRevision, requestID = UUID()
        acceleratorReviewID = requestID
        isReviewingAccelerators = true
        acceleratorError = nil
        acceleratorReviewTask = Task {
            let isCurrent = { self.sessionRevision == revision && self.selectedBrainID == brainID && self.acceleratorReviewID == requestID }
            defer {
                if isCurrent() {
                    acceleratorReviewTask = nil
                    isReviewingAccelerators = false
                }
            }
            do {
                guard isCurrent() else { return }
                let result: MobileAcceleratorSettings
                if let regionalProjection {
                    guard let reviewed else { return }
                    result = try await client.updateRegionalProjection(brainID: brainID, reviewed: reviewed, change: regionalProjection)
                } else {
                    result = try await client.acceleratorSettings(brainID: brainID, reviewed: reviewed, allocation: allocation)
                }
                guard isCurrent() else { return }
                accelerators = result
                if regionalProjection != nil { status = "Mini regional projections saved on Studio." }
                else if allocation != nil { status = "Accelerator allocation saved on Studio." }
            } catch {
                if isCurrent() { acceleratorError = Self.friendly(error) }
            }
        }
    }

    private func clearBackupExport() {
        exportedArchive = nil
        if let export = backupExportTask {
            backupExportTask = nil
            export.work.cancel()
            isCopyingArchive = false
        }
    }

    func withCompanionAccess<T: Sendable>(brainID: String,
        perform: @Sendable (any MobileAccessGateway) async throws -> T) async throws -> T {
        guard isPaired, selectedBrainID == brainID, selectedBrain?.readiness == "ready",
              let gateway = client as? any MobileAccessGateway else {
            throw GatewayError(status: nil, message: "Select a ready brain on the paired Studio host.")
        }
        let session = sessionRevision
        do {
            let result = try await perform(gateway)
            try Task.checkCancellation()
            guard session == sessionRevision, selectedBrainID == brainID else { throw CancellationError() }
            return result
        } catch {
            if session == sessionRevision, (error as? GatewayError)?.status == 401 { handle(error) }
            throw error
        }
    }

    private func clearBrainSettings() {
        brainSettingsRequest = UUID()
        brainSettings = nil
        isReviewingBrainSettings = false
        brainSettingsError = nil
    }

    func reviewBrainSettings(brainID: String, reviewed: MobileBrainSettings? = nil, change: MobileBrainSettingChange? = nil) {
        guard !isReviewingBrainSettings, let client, let brain = selectedBrain,
              brain.id == brainID, brain.readiness == "ready" else { return }
        if change != nil {
            guard !isChatting, !isLearning, let reviewed, reviewed == brainSettings else {
                brainSettingsError = "Finish the current work and review this brain again."
                return
            }
        }
        let session = sessionRevision, request = UUID()
        brainSettingsRequest = request
        brainSettings = nil
        isReviewingBrainSettings = true
        brainSettingsError = nil
        Task {
            defer { if session == sessionRevision, request == brainSettingsRequest { isReviewingBrainSettings = false } }
            do {
                let saved = try await client.brainSettings(brainID: brainID, reviewed: reviewed, change: change)
                guard session == sessionRevision, request == brainSettingsRequest, selectedBrainID == brainID else { return }
                brainSettings = saved
                if let reviewed, saved.configSha256 != reviewed.configSha256 {
                    clearResourceSettings()
                    clearAccelerators()
                }
                if change != nil { status = "Brain setting saved on Studio." }
            } catch {
                if session == sessionRevision, request == brainSettingsRequest, selectedBrainID == brainID {
                    brainSettingsError = Self.friendly(error)
                }
            }
        }
    }

    private func clearGeneratedGallery() {
        generatedGalleryTask?.cancel()
        generatedGalleryTask = nil
        generatedGalleryRequest = UUID()
        generatedGallery = nil
        generatedFile = nil
        isLoadingGeneratedGallery = false
        generatedGalleryError = nil
    }

    func reviewGeneratedGallery(brainID: String, cursor: String? = nil, download: MobileGeneratedArtifact? = nil) {
        guard !isLoadingGeneratedGallery, let client, let brain = selectedBrain, brain.id == brainID, brain.readiness == "ready" else { return }
        if let download {
            guard download.canDownload, generatedGallery?.artifacts.contains(where: {
                $0.id == download.id && $0.playbackId == download.playbackId && $0.bytes == download.bytes && $0.mimeType == download.mimeType
            }) == true else { return }
        }
        if let cursor, cursor != generatedGallery?.nextCursor { return }
        let session = sessionRevision, request = UUID()
        generatedGalleryRequest = request
        isLoadingGeneratedGallery = true
        generatedGalleryError = nil
        generatedFile = nil
        if download == nil { generatedGallery = nil }
        generatedGalleryTask = Task {
            @MainActor func current() -> Bool { session == sessionRevision && request == generatedGalleryRequest && selectedBrainID == brainID }
            defer { if current() { isLoadingGeneratedGallery = false; generatedGalleryTask = nil } }
            do {
                if let download {
                    let file = try await client.downloadGeneratedMedia(brainID: brainID, artifact: download)
                    if current() { generatedFile = file }
                } else {
                    let page = try await client.generatedMedia(brainID: brainID, cursor: cursor)
                    if current() { generatedGallery = page }
                }
            } catch {
                if current() { generatedGalleryError = Self.friendly(error) }
            }
        }
    }

    func exportBackup(_ selection: MobileBackupSelection) {
        guard selection.includeRawHistory == includeRawHistory,
              !isCopyingArchive, !isChatting, !isLearning, let client, let brain = selectedBrain,
              brain.readiness == "ready" else { return }
        let revision = sessionRevision, requestID = UUID()
        clearBackupExport()
        isCopyingArchive = true
        status = "Preparing private backup on Studio…"
        let work = Task {
            defer {
                if backupExportTask?.id == requestID {
                    backupExportTask = nil
                    isCopyingArchive = false
                }
            }
            do {
                let file = try await client.exportBackup(brainID: brain.id, selection: selection)
                guard revision == sessionRevision, backupExportTask?.id == requestID, selectedBrainID == brain.id else { return }
                guard file.brainID == brain.id, file.selection == selection else {
                    throw GatewayError(status: nil, message: "Studio returned a backup for another brain or export choice.")
                }
                exportedArchive = file
                status = "Backup is ready to share or save."
            } catch {
                if revision == sessionRevision, backupExportTask?.id == requestID { handle(error) }
            }
        }
        backupExportTask = (requestID, work)
    }

    func importBackup(_ file: URL) {
        guard !isCopyingArchive, !isChatting, !isLearning, let client else { return }
        let revision = sessionRevision
        isCopyingArchive = true
        status = "Uploading the backup to Studio…"
        Task {
            let scoped = file.startAccessingSecurityScopedResource()
            defer {
                if scoped { file.stopAccessingSecurityScopedResource() }
                if revision == sessionRevision { isCopyingArchive = false }
            }
            do {
                let name = try await client.importBackup(fileURL: file)
                guard revision == sessionRevision else { return }
                try await loadBrains()
                if revision == sessionRevision { status = "Imported \(name) on Studio. It was not loaded automatically." }
            } catch {
                if revision == sessionRevision { handle(error) }
            }
        }
    }

    func buildOnHost(name: String, architecture: String, miniBpw: String?, personalized: Bool) {
        guard !isBuildingOnHost, !isPreparingBuildFiles, !isMergingOnHost, !isChatting, !isLearning, !isCopyingArchive, let client else { return }
        let revision = sessionRevision, selected = buildMaterials.map(\.id)
        isBuildingOnHost = true
        buildError = nil
        status = "Studio is building the brain…"
        Task {
            defer { if revision == sessionRevision { isBuildingOnHost = false } }
            do {
                let savedName = try await client.buildOnHost(name: name, architecture: architecture, miniBpw: miniBpw,
                    personalized: personalized, selectionIDs: selected)
                guard revision == sessionRevision else { return }
                buildMaterials.removeAll { selected.contains($0.id) }
                try await loadBrains()
                if revision == sessionRevision { status = "\(savedName) is ready on Studio." }
            } catch {
                if revision == sessionRevision { buildError = Self.friendly(error); handle(error) }
            }
        }
    }

    func stageBuildMaterials(_ files: [URL]) {
        guard !files.isEmpty, !isBuildingOnHost, !isPreparingBuildFiles, let client else { return }
        let revision = sessionRevision
        isPreparingBuildFiles = true
        buildError = nil
        Task {
            defer { if revision == sessionRevision { isPreparingBuildFiles = false } }
            do {
                for url in files {
                    let scoped = url.startAccessingSecurityScopedResource()
                    defer { if scoped { url.stopAccessingSecurityScopedResource() } }
                    let selection = try await client.stageBuildMaterial(fileURL: url)
                    guard revision == sessionRevision else { return }
                    buildMaterials.append(selection)
                }
            } catch {
                if revision == sessionRevision { buildError = Self.friendly(error) }
            }
        }
    }

    func refreshBuildMaterials() {
        guard !isBuildingOnHost, !isPreparingBuildFiles, let client else { return }
        let revision = sessionRevision
        isPreparingBuildFiles = true
        buildError = nil
        Task {
            defer { if revision == sessionRevision { isPreparingBuildFiles = false } }
            do {
                let selections = try await client.listBuildMaterials()
                if revision == sessionRevision { buildMaterials = selections }
            } catch {
                if revision == sessionRevision { buildError = Self.friendly(error) }
            }
        }
    }

    func removeBuildMaterial(_ material: MobileBuildMaterial) {
        guard !isBuildingOnHost, !isPreparingBuildFiles, buildMaterials.contains(material), let client else { return }
        let revision = sessionRevision
        isPreparingBuildFiles = true
        Task {
            defer { if revision == sessionRevision { isPreparingBuildFiles = false } }
            do {
                try await client.removeBuildMaterial(id: material.id)
                if revision == sessionRevision { buildMaterials.removeAll { $0.id == material.id } }
            } catch {
                if revision == sessionRevision { buildError = Self.friendly(error) }
            }
        }
    }

    func mergeOnHost(name: String, parentIDs: [String]) {
        guard !isMergingOnHost, !isBuildingOnHost, !isChatting, !isLearning, !isCopyingArchive,
              parentIDs.count >= 2, let client else { return }
        let revision = sessionRevision
        isMergingOnHost = true
        mergeStatus = nil
        status = "Studio is merging the selected brains…"
        Task {
            defer { if revision == sessionRevision { isMergingOnHost = false } }
            do {
                let result = try await client.mergeOnHost(name: name, parentIDs: parentIDs)
                guard revision == sessionRevision else { return }
                if result.state == "complete" { try await loadBrains() }
                if revision == sessionRevision {
                    status = result.state == "complete" ? "\(name) is ready on Studio." :
                        (result.error ?? "Merge \(result.state) on Studio. Check its saved operation before retrying.")
                    mergeStatus = status
                    refreshMergeOperations()
                }
            } catch {
                if revision == sessionRevision { mergeStatus = Self.friendly(error); handle(error) }
            }
        }
    }

    func refreshMergeOperations(id: String? = nil, command: String? = nil) {
        guard !isCheckingMerges, let client else { return }
        let revision = sessionRevision
        isCheckingMerges = true
        Task {
            defer { if revision == sessionRevision { isCheckingMerges = false } }
            do {
                if let id, let command {
                    let result = try await client.controlMerge(id: id, command: command)
                    guard revision == sessionRevision else { return }
                    if result.state == "complete" { try await loadBrains() }
                    if revision == sessionRevision { mergeStatus = result.error ?? "Merge \(result.state) on Studio." }
                }
                let operations = try await client.mergeOperations()
                if revision == sessionRevision { mergeOperations = operations }
            } catch {
                if revision == sessionRevision { mergeStatus = Self.friendly(error) }
            }
        }
    }

    func refreshEvolution(brainID: String, intent: MobileEvolutionIntent? = nil) {
        guard !isCheckingEvolution, let client, selectedBrainID == brainID, selectedBrain?.readiness == "ready" else { return }
        if let intent {
            if case .control(.stop, _) = intent {} else if isChatting || isLearning || !queuedMessages.isEmpty { return }
        }
        let session = sessionRevision, requestID = UUID()
        evolutionRequestID = requestID
        isCheckingEvolution = true
        evolutionStatus = nil
        Task {
            let current = { self.sessionRevision == session && self.selectedBrainID == brainID && self.evolutionRequestID == requestID }
            defer { if current() { isCheckingEvolution = false } }
            do {
                if let intent {
                    let result = try await client.evolveOnHost(brainID: brainID, intent: intent)
                    guard current() else { return }
                    evolutionStatus = result
                }
                let runs = try await client.evolutionRuns(brainID: brainID)
                if current() { evolutionRuns = runs }
            } catch {
                if current() { evolutionStatus = Self.friendly(error) }
            }
        }
    }

    func reviewAgentMerge(brainID: String, childID: String, onReviewed: @escaping (MobileNativeMergeReview) -> Void) {
        guard !isCheckingAgents, let client, selectedBrainID == brainID, agents?.canReviewMerge == true,
              agents?.native.contains(where: { $0.id == childID }) == true else { return }
        let session = sessionRevision, requestID = UUID()
        agentRequestID = requestID
        isCheckingAgents = true
        agentStatus = "Preparing the exact merge review on Studio…"
        agentMergeReview = nil
        Task {
            let current = { self.sessionRevision == session && self.selectedBrainID == brainID && self.agentRequestID == requestID }
            defer { if current() { isCheckingAgents = false } }
            do {
                let review = try await client.reviewAgentMerge(brainID: brainID, childID: childID)
                guard current() else { return }
                if review.canApply {
                    agentMergeReview = review
                    agentStatus = nil
                    onReviewed(review)
                } else {
                    agentStatus = review.conflicts > 0 ? "Studio found merge conflicts. Review them on Studio; no merge was queued."
                        : "Studio found no transferable learned state. No merge was queued."
                }
            } catch {
                if current() { agentStatus = Self.friendly(error) }
            }
        }
    }

    func refreshAgents(brainID: String, intent: MobileAgentIntent? = nil, onAccepted: (() -> Void)? = nil) {
        guard !isCheckingAgents, let client, selectedBrainID == brainID, selectedBrain?.readiness == "ready" else { return }
        if let intent {
            guard let agents, agents.brainId == brainID else { return }
            switch intent {
            case let .createFork(reviewID, _):
                guard agents.canMessage, agents.forkReview?.id == reviewID else { return }
            case let .message(childID, _, _):
                guard agents.canMessage, agents.native.contains(where: { $0.id == childID }) else { return }
            case let .stopMessage(jobID):
                guard agents.jobs.contains(where: { $0.id == jobID && $0.kind == "message" && $0.canStop }) else { return }
            case let .confirmMerge(reviewID, childID):
                guard let review = agentMergeReview, review.id == reviewID, review.childId == childID, review.parentId == brainID,
                      review.canApply, agents.native.contains(where: { $0.id == childID }) else { return }
                agentMergeReview = nil
            case let .stopMerge(jobID):
                guard agents.jobs.contains(where: { $0.id == jobID && $0.kind == "merge" && $0.canStop }) else { return }
            case let .stopHelper(helperID):
                guard agents.helpers.contains(where: { $0.id == helperID && $0.canStop }) else { return }
            }
        }
        let session = sessionRevision, requestID = UUID()
        agentRequestID = requestID
        isCheckingAgents = true
        agentStatus = nil
        Task {
            let current = { self.sessionRevision == session && self.selectedBrainID == brainID && self.agentRequestID == requestID }
            defer { if current() { isCheckingAgents = false } }
            var receipt: String?
            do {
                if let intent {
                    let saved = try await client.controlAgent(brainID: brainID, intent: intent)
                    guard current() else { return }
                    receipt = saved
                    agentStatus = saved
                    onAccepted?()
                }
                let view = try await client.agentStatus(brainID: brainID)
                if current() { agents = view }
            } catch {
                if current() { agentStatus = receipt.map { "\($0) Refresh agent status to see the latest list." } ?? Self.friendly(error) }
            }
        }
    }

    func refreshRecoveryPoints(label: String? = nil, restoring point: MobileRecoveryPoint? = nil) {
        guard !isOperatingRecovery, let client, let brain = selectedBrain, brain.readiness == "ready" else { return }
        if label != nil || point != nil {
            guard !isChatting, !isLearning, queuedMessages.isEmpty, draftTaskFiles.isEmpty else { return }
        }
        let session = sessionRevision, revision = recoveryPoints?.revision
        isOperatingRecovery = true
        recoveryError = nil
        Task {
            defer { if session == sessionRevision, selectedBrainID == brain.id { isOperatingRecovery = false } }
            do {
                if let label { try await client.createRecoveryPoint(brainID: brain.id, label: label) }
                if let point, let revision {
                    try await client.restoreRecoveryPoint(brainID: brain.id, point: point, revision: revision)
                    guard session == sessionRevision, selectedBrainID == brain.id else { return }
                    showingInstanceControls = false
                    await loadHistory()
                    status = "Recovery Point restored on Studio."
                    return
                }
                let points = try await client.recoveryPoints(brainID: brain.id)
                guard session == sessionRevision, selectedBrainID == brain.id else { return }
                recoveryPoints = points
            } catch {
                if session == sessionRevision, selectedBrainID == brain.id { recoveryError = Self.friendly(error) }
            }
        }
    }

    func operateInstance(_ operation: String) {
        guard !isChatting, !isLearning, let current = instanceState, current.operation == operation else { return }
        refreshInstance(operation: operation, revision: current.revision)
    }

    private func refreshInstance(operation: String?, revision: Int?) {
        guard !isCheckingInstance, let client, let brain = selectedBrain, brain.readiness == "ready" else { return }
        let session = sessionRevision
        isCheckingInstance = true
        Task {
            defer { if session == sessionRevision, selectedBrainID == brain.id { isCheckingInstance = false } }
            do {
                let state = try await client.instanceState(brainID: brain.id, operation: operation, revision: revision)
                guard session == sessionRevision, selectedBrainID == brain.id else { return }
                instanceState = state
                if operation == nil { showingInstanceControls = true }
                else { status = state.status ?? "Brain \(state.phase)." }
            } catch {
                if session == sessionRevision, selectedBrainID == brain.id { showingInstanceControls = false; handle(error) }
            }
        }
    }

    func openQuestions() {
        guard !isCheckingQuestions, let client, let brain = selectedBrain, brain.readiness == "ready" else { return }
        let revision = sessionRevision
        isCheckingQuestions = true
        Task {
            defer { if revision == sessionRevision, selectedBrainID == brain.id { isCheckingQuestions = false } }
            do {
                let items = try await client.listQuestions(brainID: brain.id)
                guard revision == sessionRevision, selectedBrainID == brain.id else { return }
                questionList = items
                showingQuestions = true
            } catch {
                if revision == sessionRevision, selectedBrainID == brain.id { handle(error) }
            }
        }
    }

    func answerQuestion(_ question: MobileQuestion, optionIDs: [String], text: String?) {
        guard !isCheckingQuestions, questionList.contains(question), let client,
              let brain = selectedBrain, brain.readiness == "ready" else { return }
        let revision = sessionRevision
        isCheckingQuestions = true
        Task {
            defer { if revision == sessionRevision, selectedBrainID == brain.id { isCheckingQuestions = false } }
            do {
                try await client.answerQuestion(brainID: brain.id, question: question, optionIDs: optionIDs, text: text)
                guard revision == sessionRevision, selectedBrainID == brain.id else { return }
                questionList.removeAll { $0.id == question.id }
                showingQuestions = false
                status = "Answer saved."
            } catch {
                if revision == sessionRevision, selectedBrainID == brain.id { showingQuestions = false; handle(error) }
            }
        }
    }

    func removeQueued(_ id: UUID) { queuedMessages.removeAll { $0.id == id } }

    func reportImportError(_ error: Error) { status = Self.friendly(error) }

    func sendNextQueued() {
        guard !isChatting, !isCheckingResume, !queuedMessages.isEmpty, selectedBrain?.readiness == "ready", client != nil else { return }
        startChat(queuedMessages.removeFirst().input)
    }

    func loadEarlier() {
        guard hasOlderMessages, !isLoadingHistory, !isChatting, nextBeforeSequence != nil else { return }
        Task { await loadHistory(earlier: true) }
    }

    func removeTaskFile(_ file: MobileTaskFile) {
        guard !isChatting, !isLearning, draftTaskFiles.contains(file), let client, let brain = selectedBrain else { return }
        let revision = sessionRevision
        Task {
            do {
                try await client.removeTaskFile(brainID: brain.id, fileID: file.id)
                guard revision == sessionRevision, selectedBrainID == brain.id else { return }
                draftTaskFiles.removeAll { $0.id == file.id }
            } catch {
                if revision == sessionRevision, selectedBrainID == brain.id { handle(error) }
            }
        }
    }

    /// Takes ownership of a private temporary recording. Its original bytes go
    /// to Attach only; the existing draft is never rewritten or submitted here.
    func attachCapturedTaskMedia(_ fileURL: URL, kind: CapturedTaskMediaKind, target: CompanionCaptureTarget) {
        guard captureTarget == target, let client else {
            try? FileManager.default.removeItem(at: fileURL)
            return
        }
        isLearning = true
        isAttaching = true
        status = "Attaching \(kind.displayName)…"
        activeLearningTask = Task {
            defer {
                try? FileManager.default.removeItem(at: fileURL)
                if target.sessionRevision == sessionRevision {
                    activeLearningTask = nil
                    isLearning = false
                    isAttaching = false
                    learningProgress = nil
                }
            }
            do {
                try Task.checkCancellation()
                let values = try fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
                guard values.isRegularFile == true, (values.fileSize ?? 0) > 0 else {
                    status = "No media was captured. Try again."
                    return
                }
                let attached = try await client.uploadTaskFile(brainID: target.brainID, fileURL: fileURL,
                    fileName: kind.displayName, mimeType: kind.mimeType, onProgress: { _, _ in })
                guard target.sessionRevision == sessionRevision, selectedBrainID == target.brainID else { return }
                draftTaskFiles.append(attached)
                status = "Attached \(attached.displayName) to this task. Review your draft before sending."
            } catch {
                if target.sessionRevision == sessionRevision { status = "Attachment failed: \(Self.friendly(error))" }
            }
        }
    }

    func learn(files: [URL], taskOnly: Bool = false) {
        guard !isLearning, (!taskOnly || !isChatting), !files.isEmpty, let client, let brain = selectedBrain,
              brain.readiness == "ready" else { return }
        let revision = sessionRevision
        isLearning = true
        isAttaching = taskOnly
        learningProgress = 0
        status = "Opening \(files.count) experience\(files.count == 1 ? "" : "s")…"
        activeLearningTask = Task {
            defer {
                if revision == sessionRevision {
                    isLearning = false
                    isAttaching = false
                    learningProgress = nil
                    activeLearningTask = nil
                }
            }
            var completed = 0
            var warnings: [String] = []
            for fileURL in files {
                let scoped = fileURL.startAccessingSecurityScopedResource()
                defer { if scoped { fileURL.stopAccessingSecurityScopedResource() } }
                do {
                    try Task.checkCancellation()
                    let values = try fileURL.resourceValues(forKeys: [.nameKey, .fileSizeKey, .contentTypeKey])
                    let name = values.name ?? fileURL.lastPathComponent
                    let total = Int64(values.fileSize ?? 0)
                    status = taskOnly ? "Attaching \(name)…" : "Learning from \(name)…"
                    let completedBeforeUpload = completed
                    let report: @Sendable (Int64, Int64) -> Void = { [weak self] sent, expected in
                        Task { @MainActor in
                            guard let self, revision == self.sessionRevision, self.isLearning else { return }
                            let denominator = expected > 0 ? expected : total
                            let withinFile = denominator > 0 ? min(1, Double(sent) / Double(denominator)) : 0
                            self.learningProgress = (Double(completedBeforeUpload) + withinFile) / Double(max(files.count, 1))
                        }
                    }
                    let mime = values.contentType?.preferredMIMEType ?? "application/octet-stream"
                    if taskOnly {
                        let file = try await client.uploadTaskFile(brainID: brain.id, fileURL: fileURL, fileName: name, mimeType: mime, onProgress: report)
                        guard revision == sessionRevision else { return }
                        draftTaskFiles.append(file)
                    } else {
                        let receipt = try await client.uploadExperience(brainID: brain.id, fileURL: fileURL, fileName: name, mimeType: mime, onProgress: report)
                        guard revision == sessionRevision else { return }
                        warnings.append(contentsOf: receipt.warnings)
                    }
                    guard revision == sessionRevision else { return }
                    completed += 1
                    learningProgress = Double(completed) / Double(max(files.count, 1))
                } catch {
                    guard revision == sessionRevision else { return }
                    status = "\(taskOnly ? "Attachment" : "Learning") paused at \(fileURL.lastPathComponent): \(Self.friendly(error))"
                    return
                }
            }
            status = taskOnly ? "Added \(completed) task-only file\(completed == 1 ? "" : "s")." : warnings.isEmpty
                ? "Sent all \(completed) selected file\(completed == 1 ? "" : "s") through Learn."
                : "Upload processed with \(warnings.count) learning notice\(warnings.count == 1 ? "" : "s"). Review the sources in Studio."
        }
    }

    private func restoreSession() async {
        guard let endpoint = defaults.string(forKey: Keys.endpoint),
              let token = KeychainStore.read(account: Keys.token) else { return }
        let revision = sessionRevision
        do {
            client = try GatewayClient(endpoint: endpoint, token: token)
            endpointText = endpoint
            isPaired = true
            status = "Reconnecting to the same brain…"
            try await loadBrains()
        } catch {
            if revision == sessionRevision { handle(error) }
        }
    }

    private func loadBrains() async throws {
        guard let client else { return }
        let revision = sessionRevision
        let available = try await client.listBrains()
        guard revision == sessionRevision, !isChatting, !isLearning else { return }
        if !available.contains(where: { $0.id == selectedBrainID && $0.readiness == "ready" }) {
            liveObservation.stop()
            voiceConversation.stop("The selected Studio brain is no longer ready.")
        }
        brains = available
        guard !available.isEmpty else {
            selectedBrainID = ""
            messages = []
            status = "No brain exists in Studio yet. Create and train one on the desktop."
            return
        }
        let previous = selectedBrainID
        let saved = defaults.string(forKey: Keys.brainID)
        selectedBrainID = available.contains(where: { $0.id == saved }) ? saved! : available[0].id
        if selectedBrainID == previous { await loadHistory() }
    }

    private func loadHistory(earlier: Bool = false) async {
        guard let client, !selectedBrainID.isEmpty, !isChatting else { return }
        let requestedID = selectedBrainID
        let revision = sessionRevision
        let requestID = UUID()
        historyRequestID = requestID
        isLoadingHistory = true
        defer { if requestID == historyRequestID { isLoadingHistory = false } }
        let cursor = earlier ? nextBeforeSequence : nil
        status = "Loading this brain’s continuous conversation…"
        do {
            let page = try await client.listMessagePage(brainID: requestedID, beforeSequence: cursor)
            guard revision == sessionRevision, requestID == historyRequestID, requestedID == selectedBrainID, !isChatting else { return }
            let history = page.messages.map { DisplayMessage(id: $0.id, role: $0.role, content: $0.content, pending: false) }
            if earlier {
                let known = Set(messages.map(\.id))
                messages = history.filter { !known.contains($0.id) } + messages
            } else { messages = history }
            hasOlderMessages = page.hasOlder
            nextBeforeSequence = page.nextBeforeSequence
            status = "Ready."
        } catch {
            if revision == sessionRevision, requestID == historyRequestID, requestedID == selectedBrainID { handle(error) }
        }
    }

    private func startChat(_ input: String, resuming: SavedTurnResume? = nil, voiceTicket: UUID? = nil) {
        guard !isAttaching else { return }
        guard let client, let brain = selectedBrain else {
            status = "Choose a ready brain first."
            return
        }
        guard brain.readiness == "ready" else {
            status = "This brain is still completing its initial learning."
            return
        }
        resumeStudioReview = nil
        resumeReviewNotice = nil
        let turnID = resuming?.turnId ?? UUID().uuidString
        let attachmentIDs = resuming == nil && voiceTicket == nil ? draftTaskFiles.map(\.id) : []
        if voiceTicket == nil { voiceConversation.stop() }
        activeVoiceTurn = voiceTicket.map { VoiceTurn(id: turnID, ticket: $0) }
        let revision = sessionRevision
        let replyID = "pending-\(turnID)"
        activeTurnID = turnID
        activeTurnBrainID = brain.id
        activeBrainMessageID = replyID
        isChatting = true
        bestWork = nil
        bestWorkTarget = -1
        isSteering = false
        isStopping = false
        stopRequested = false
        turnFailure = nil
        turnStatus = nil
        historyRequestID = UUID()
        isLoadingHistory = false
        if resuming == nil {
            messages.append(DisplayMessage(id: "local-human-\(turnID)", role: "human", content: input, pending: false))
        }
        if let existing = messages.firstIndex(where: { $0.id == replyID }) {
            messages[existing].pending = true
        } else {
            messages.append(DisplayMessage(id: replyID, role: "brain", content: "", pending: true))
        }
        status = resuming == nil ? "Neural turn started…" :
            (resuming?.executionId == nil ? "Resuming the saved reply…" : "Resuming the inherited saved reply on Studio…")
        activeChatTask = Task { [weak self] in
            guard let self else { return }
            var caught: Error?
            do {
                let onFrame: @Sendable (ChatFrame) async -> Void = { [weak self] frame in
                    await self?.consume(frame, replyID: replyID, turnID: turnID, revision: revision)
                }
                if let resuming { try await client.resumeTurn(brainID: brain.id, saved: resuming, onFrame: onFrame) }
                else { try await client.streamChat(brainID: brain.id, input: input, turnID: turnID, attachmentIDs: attachmentIDs,
                    replacesTurnID: nil, onFrame: onFrame) }
            } catch {
                caught = error
            }
            self.finishTurn(error: caught, replyID: replyID, turnID: turnID, revision: revision)
        }
    }

    private func consume(_ frame: ChatFrame, replyID: String, turnID: String, revision: UUID) {
        guard revision == sessionRevision, activeTurnID == turnID else { return }
        guard let index = messages.firstIndex(where: { $0.id == replyID }) else { return }
        if var voiceTurn = activeVoiceTurn, voiceTurn.id == turnID {
            voiceTurn.observe(frame)
            activeVoiceTurn = voiceTurn
            if voiceTurn.generationEnded {
                voiceConversation.endWaitingGeneration(ticket: voiceTurn.ticket, mayFinishSpeech: voiceTurn.mayFinishWaitingSpeech)
            }
        }
        switch frame {
        case .inputAccepted: break
        case .token(let delta):
            messages[index].content += delta
        case .attachmentsBound(let ids):
            draftTaskFiles.removeAll { ids.contains($0.id) }
        case .resumedPrefix(let text, let reset):
            if reset { messages[index].content = text }
            else { messages[index].content += text }
        case .state(let state, let detail):
            status = detail ?? Self.stateLabel(state)
            if ["failed", "cancelled", "stopped", "suspended", "detached", "steered", "no-reply"].contains(state) {
                turnStatus = status
                if state == "failed" { turnFailure = status }
            }
        case .action(let label):
            status = "Brain action: \(label)"
        case .preview(let label, let progress):
            let suffix = progress.map { " · \(Int($0 * 100))%" } ?? ""
            status = label + suffix
        case .result(let content):
            if !content.isEmpty { messages[index].content = content }
            messages[index].pending = false
        case .replyCommitted(let content):
            messages[index].content = content
            messages[index].pending = false
        case .phase:
            messages[index].pending = false
            status = "Reply finished; Studio is saving and learning…"
        case .activity(let label):
            status = label
            if ["Approval needed in Studio", "Answer needed in Studio"].contains(label) { turnStatus = label }
        case .toolReview(let id, let pending, let label):
            if pending || label == "Approval needed in Studio" { voiceConversation.stop("Voice stopped for a tool review.") }
            if pending {
                if !pendingToolReviews.contains(id) { pendingToolReviews.append(id) }
                status = "Tool approval needed."
            } else {
                pendingToolReviews.removeAll { $0 == id }
                if openedToolReview?.actionEventId == id { openedToolReview = nil }
                status = label
            }
        case .bestWork(let progress):
            if let previous = bestWork, previous.episodeId == progress.episodeId, progress.branches == nil {
                bestWork = BestWorkProgress(episodeId: progress.episodeId, active: progress.active,
                    completed: progress.completed, total: progress.total, branches: previous.branches)
            } else {
                if bestWork?.episodeId != progress.episodeId ||
                    !(progress.branches ?? []).contains(where: { $0.index == bestWorkTarget }) {
                    bestWorkTarget = -1
                }
                bestWork = progress
            }
        case .failure(let message, let cancelled):
            turnFailure = message
            if turnStatus == nil { turnStatus = cancelled ? "Stopped. Queued messages are kept." : message }
            status = turnStatus ?? message
            if messages[index].content.isEmpty { messages[index].content = cancelled ? "Stopped." : message }
        }
    }

    private func finishTurn(error: Error?, replyID: String, turnID: String, revision: UUID) {
        guard revision == sessionRevision, activeTurnID == turnID else { return }
        let voiceTurn = activeVoiceTurn?.id == turnID ? activeVoiceTurn : nil
        activeVoiceTurn = nil
        if let index = messages.firstIndex(where: { $0.id == replyID }) {
            messages[index].pending = false
            if messages[index].content.isEmpty {
                messages[index].content = error is CancellationError ? "Stopped." : (error.map(Self.friendly) ?? "No reply was produced.")
            }
        }
        isChatting = false
        isStopping = false
        isPausing = false
        let requiresToolReview = !pendingToolReviews.isEmpty
        if !pendingToolReviews.isEmpty { turnStatus = "A tool approval is still pending. Queued messages were kept." }
        pendingToolReviews = []
        openedToolReview = nil
        isReviewingTool = false
        activeTurnID = nil
        activeTurnBrainID = nil
        activeBrainMessageID = nil
        activeChatTask = nil
        if let error {
            if stopRequested && (error as? GatewayError)?.status != 401 {
                status = "Stop was requested, but the connection ended before confirmation. Check Studio. Queued messages are kept."
            } else { handle(error) }
        } else { status = turnStatus ?? turnFailure ?? (stopRequested ? "Turn finished. Queued messages are kept." : "Ready.") }
        let drainQueue = !queuedMessages.isEmpty && error == nil && turnFailure == nil && turnStatus == nil && !stopRequested && warmingTurnID == nil
        if let voiceTurn {
            let usable = error == nil && turnFailure == nil && turnStatus == nil && !stopRequested
            voiceConversation.receiveReply(usable ? voiceTurn.result : nil, ticket: voiceTurn.ticket,
                mayContinue: error == nil && !requiresToolReview && voiceTurn.mayContinue)
        }
        if drainQueue, !isChatting {
            startChat(queuedMessages.removeFirst().input)
        }
    }

    private func handle(_ error: Error) {
        status = Self.friendly(error)
        if (error as? GatewayError)?.status == 401 {
            disconnect()
            status = "This device pairing was revoked. Pair it again in Studio."
        }
    }

    private static func friendly(_ error: Error) -> String {
        if let gateway = error as? GatewayError { return gateway.message }
        if error is CancellationError { return "Stopped."
        }
        let network = error as NSError
        if network.domain == NSURLErrorDomain {
            return "Could not reach Studio. Confirm the desktop gateway is running and both devices use the same network."
        }
        return error.localizedDescription
    }

    private static func stateLabel(_ state: String) -> String {
        switch state {
        case "started": return "Neural activity settling…"
        case "complete": return "Turn committed to the same brain."
        case "cancelled", "stopped": return "Turn stopped."
        case "suspended": return "Turn paused in Studio."
        case "detached": return "Turn continues in Studio."
        case "queued": return "Queued in Studio…"
        default: return state.replacingOccurrences(of: "-", with: " ").capitalized
        }
    }

    private static func argument(after flag: String, in arguments: [String]) -> String? {
        guard let index = arguments.firstIndex(of: flag), arguments.indices.contains(index + 1) else { return nil }
        return arguments[index + 1]
    }
}
