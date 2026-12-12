import AVFoundation
import SwiftUI
import QuickLook
import UniformTypeIdentifiers

struct ContentView: View {
    @EnvironmentObject private var model: CompanionViewModel

    var body: some View {
        Group {
            if model.isPaired { PairedNavigationView() }
            else { PairView() }
        }
        .tint(.indigo)
        .animation(.easeInOut(duration: 0.22), value: model.isPaired)
    }
}

private enum CompanionDestination: Hashable { case chat }

/** Navigation owns only the visible route. The shared view model continues
 * its existing chat, learning, queue and pairing tasks when chat is popped.
 */
private struct PairedNavigationView: View {
    @EnvironmentObject private var model: CompanionViewModel
    @State private var path: [CompanionDestination] = [.chat]
    @State private var choosingBackup = false
    @State private var selectedBackup: URL?
    @State private var confirmImport = false
    @State private var showingBuild = false
    @State private var showingMerge = false

    var body: some View {
        NavigationStack(path: $path) {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    Label("Connected to Studio", systemImage: "desktopcomputer")
                        .font(.title2.bold())
                    Text(model.selectedBrainName).font(.headline)
                    Text(model.endpointText).font(.footnote).foregroundStyle(.secondary)
                    Text(model.status).font(.footnote).foregroundStyle(.secondary)
                    Button {
                        path.append(.chat)
                    } label: {
                        Text("Return to chat").frame(maxWidth: .infinity).padding(.vertical, 7)
                    }
                    .buttonStyle(.borderedProminent)
                    .accessibilityIdentifier("returnToChatButton")
                    Button("Import backup") { choosingBackup = true }
                        .buttonStyle(.bordered)
                        .disabled(model.isCopyingArchive || model.isChatting || model.isLearning || model.isBuildingOnHost)
                    Button("New brain on Studio") { showingBuild = true }
                        .buttonStyle(.bordered)
                        .disabled(model.isCopyingArchive || model.isChatting || model.isLearning || model.isMergingOnHost)
                    Button("Merge brains on Studio") { showingMerge = true }
                        .buttonStyle(.bordered)
                        .disabled(model.isCopyingArchive || model.isChatting || model.isLearning || model.isBuildingOnHost)
                }
                .padding(22)
                .frame(maxWidth: 620, alignment: .leading)
            }
            .background(AdaptiveBackground())
            .navigationTitle("Connection")
            .sheet(isPresented: $showingBuild) { MobileBuildView() }
            .sheet(isPresented: $showingMerge) { MobileMergeView() }
            .fileImporter(isPresented: $choosingBackup, allowedContentTypes: [.item]) { result in
                guard case .success(let file) = result else { return }
                selectedBackup = file
                confirmImport = true
            }
            .confirmationDialog("Import this backup on Studio?", isPresented: $confirmImport) {
                Button("Import") { if let selectedBackup { model.importBackup(selectedBackup) } }
            } message: { Text("It is saved to the host without automatically loading the brain.") }
            .navigationDestination(for: CompanionDestination.self) { destination in
                switch destination { case .chat: ChatView() }
            }
        }
        .onChange(of: path) { route in
            if route.last != .chat {
                model.liveObservation.stop("Live observation stopped when you left chat.")
                model.voiceConversation.stop("Voice stopped when you left chat.")
            }
        }
    }
}

private struct PairView: View {
    @EnvironmentObject private var model: CompanionViewModel

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 22) {
                    Spacer(minLength: 28)
                    ZStack {
                        Circle().fill(.indigo.gradient).frame(width: 78, height: 78)
                        Image(systemName: "brain.head.profile").font(.system(size: 34, weight: .semibold)).foregroundStyle(.white)
                    }
                    VStack(spacing: 8) {
                        Text("Omni AGI Companion").font(.largeTitle.bold()).multilineTextAlignment(.center)
                        Text("Pair this device to the persistent brain running in Omni AGI Studio. The model stays on your computer; this app shares its conversation, learning, and permitted actions.")
                            .font(.body).foregroundStyle(.secondary).multilineTextAlignment(.center)
                    }
                    .frame(maxWidth: 580)

                    VStack(alignment: .leading, spacing: 14) {
                        Label("Companion address", systemImage: "desktopcomputer")
                            .font(.headline)
                        TextField("https://192.168.1.20:41837/#sha256=…", text: $model.endpointText)
                            .textInputAutocapitalization(.never)
                            .keyboardType(.URL)
                            .autocorrectionDisabled()
                            .textFieldStyle(.roundedBorder)
                            .accessibilityIdentifier("gatewayEndpoint")
                        Label("One-time code", systemImage: "number.square")
                            .font(.headline)
                        TextField("123456", text: $model.pairingCode)
                            .keyboardType(.numberPad)
                            .textContentType(.oneTimeCode)
                            .textFieldStyle(.roundedBorder)
                            .accessibilityIdentifier("pairingCode")
                            .onChange(of: model.pairingCode) { value in
                                model.pairingCode = String(value.filter(\.isNumber).prefix(6))
                            }
                        Button(action: model.pair) {
                            HStack {
                                if model.isConnecting { ProgressView().tint(.white) }
                                Text(model.isConnecting ? "Pairing…" : "Pair this device").fontWeight(.semibold)
                            }
                            .frame(maxWidth: .infinity).padding(.vertical, 7)
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(model.isConnecting || model.pairingCode.count != 6)
                        .accessibilityIdentifier("pairButton")
                    }
                    .padding(20)
                    .frame(maxWidth: 620)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 24, style: .continuous))

                    Label(model.status, systemImage: "info.circle")
                        .font(.footnote).foregroundStyle(.secondary).frame(maxWidth: 620, alignment: .leading)
                        .accessibilityIdentifier("connectionStatus")
                    Text("LAN addresses use Studio's certificate-pinned TLS identity. Plain HTTP is accepted only for loopback development.")
                        .font(.caption).foregroundStyle(.secondary).frame(maxWidth: 620)
                    Spacer(minLength: 30)
                }
                .padding(.horizontal, 22)
            }
            .background(AdaptiveBackground())
        }
    }
}

private struct ChatView: View {
    @EnvironmentObject private var model: CompanionViewModel
    @Environment(\.scenePhase) private var scenePhase
    @State private var showImporter = false
    @State private var taskOnlyImport = false
    @State private var followedTail: DisplayMessage?
    @State private var captureRequest: CaptureRequest?
    @State private var liveRequest: LiveRequest?
    @State private var confirmingLive = false
    @State private var voiceRequest: CompanionCaptureTarget?
    @State private var confirmingVoice = false

    private struct CaptureRequest: Identifiable {
        let id = UUID()
        let kind: CapturedTaskMediaKind
        let target: CompanionCaptureTarget
    }

    private struct LiveRequest {
        let source: MobileLiveSource
        let target: CompanionCaptureTarget
        let name: String
    }

    var body: some View {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(spacing: 12) {
                        if model.hasOlderMessages {
                            Button(action: model.loadEarlier) {
                                if model.isLoadingHistory { ProgressView() }
                                else { Text("Load earlier messages") }
                            }
                            .disabled(model.isLoadingHistory || model.isChatting)
                            .accessibilityIdentifier("loadEarlierButton")
                        }
                        if model.messages.isEmpty {
                            VStack(spacing: 12) {
                                Image(systemName: "brain.head.profile").font(.system(size: 42)).foregroundStyle(.secondary)
                                Text("Continuous conversation").font(.title3.bold())
                                Text("This is the same chat and mutable neural state as the desktop brain.")
                                    .foregroundStyle(.secondary).multilineTextAlignment(.center)
                            }
                            .padding(.top, 90)
                        }
                        ForEach(model.messages) { message in
                            MessageBubble(message: message).id(message.id)
                        }
                    }
                    .padding(.horizontal, 14).padding(.vertical, 18)
                }
                .scrollDismissesKeyboard(.interactively)
                .accessibilityIdentifier("conversationScrollView")
                .onChange(of: model.messages) { _ in
                    guard let tail = model.messages.last, tail != followedTail else { return }
                    followedTail = tail
                    withAnimation(.easeOut(duration: 0.18)) { proxy.scrollTo(tail.id, anchor: .bottom) }
                }
                .safeAreaInset(edge: .bottom) {
                    Composer(showImporter: $showImporter, taskOnlyImport: $taskOnlyImport,
                             live: model.liveObservation, voice: model.voiceConversation) { kind in
                        guard let target = model.captureTarget else { return }
                        captureRequest = CaptureRequest(kind: kind, target: target)
                    } onLive: { source in
                        guard let target = model.captureTarget else { return }
                        liveRequest = LiveRequest(source: source, target: target, name: model.selectedBrainName)
                        confirmingLive = true
                    } onVoice: {
                        guard scenePhase == .active, let target = model.voiceTarget else { return }
                        voiceRequest = target
                        confirmingVoice = true
                    }
                }
            }
            .background(AdaptiveBackground())
            .sheet(isPresented: $model.showingQuestions) {
                MobileQuestionsView()
            }
            .sheet(isPresented: $model.showingInstanceControls) {
                MobileInstanceControls()
            }
            .sheet(isPresented: $model.showingBrainMap) {
                MobileBrainMapView()
            }
            .sheet(item: $captureRequest) { request in
                ForegroundMediaCaptureView(kind: request.kind) { file in
                    model.attachCapturedTaskMedia(file, kind: request.kind, target: request.target)
                }
            }
            .onChange(of: model.captureTarget) { target in
                if let request = captureRequest, request.target != target { captureRequest = nil }
            }
            .confirmationDialog("Start live observation?", isPresented: $confirmingLive, presenting: liveRequest) { request in
                Button(request.source == .deviceScreen ? "Prepare iOS broadcast" : "Share live \(request.source.title.lowercased())") {
                    startLive(request)
                }
                Button("Cancel", role: .cancel) {}
            } message: { request in
                switch request.source {
                case .deviceScreen:
                    Text("Share the whole display with \(request.name) in Studio working memory, including other apps and visible notifications. iOS requires you to start the broadcast in its picker. No audio, recording, or Learn. Stop with the iOS sharing indicator or Stop live.")
                case .screen:
                    Text("Share only the Omni companion screen with \(request.name) in Studio working memory. No audio or other apps are shared, and leaving the foreground stops capture.")
                case .microphone, .camera:
                    Text("Share the phone’s \(request.source.title.lowercased()) with \(request.name) in Studio working memory while this chat is in the foreground. This does not attach a file, send a message, or start Learn. You can stop at any time.")
                }
            }
            .confirmationDialog("Start voice conversation?", isPresented: $confirmingVoice, presenting: voiceRequest) { target in
                Button("Start voice") {
                    guard scenePhase == .active else { return }
                    model.startVoice(audio: ForegroundVoiceAudio(), target: target)
                }
                Button("Start with spoken interruption") {
                    guard scenePhase == .active else { return }
                    model.startVoice(audio: ForegroundVoiceAudio(), target: target, allowSpokenInterrupt: true)
                }
                Button("Cancel", role: .cancel) {}
            } message: { _ in
                Text("iOS recognizes speech on this device and sends finished transcripts to \(model.selectedBrainName) in Studio. With spoken interruption, the microphone can stay active while Studio generates a reply. During playback it listens only on supported echo-controlled routes. On other routes use Interrupt, then speak when Listening appears.")
            }
            .onChange(of: scenePhase) { phase in
                model.voiceConversation.foregroundChanged(active: phase == .active, background: phase == .background)
                // Only the separately consented iOS system broadcast can
                // survive a switch to another app.
                if !model.liveObservation.allowsBackground &&
                    (phase == .background || phase == .inactive && model.liveObservation.state != .connecting(.screen)) {
                    model.liveObservation.stop("Live observation stopped when chat left the foreground.")
                }
            }
            .onAppear { model.voiceConversation.foregroundChanged(active: scenePhase == .active) }
            .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)
                .receive(on: DispatchQueue.main)) { _ in
                if model.voiceConversation.state == .listening || model.voiceConversation.state == .speaking ||
                    model.voiceConversation.state == .interrupting || model.voiceConversation.isWaitingMonitored {
                    model.voiceConversation.stop("Voice stopped because audio was interrupted.")
                }
            }
            .navigationTitle(model.selectedBrainName)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Menu {
                        Picker("Brain", selection: $model.selectedBrainID) {
                            ForEach(model.brains) { brain in
                                Text(brain.readiness == "ready" ? brain.displayName : "\(brain.displayName) · \(brain.readiness)").tag(brain.id)
                            }
                        }
                        .disabled(model.isChatting || model.isLearning || model.queuedCount > 0 || !model.draftTaskFiles.isEmpty)
                        Button("Refresh brains", systemImage: "arrow.clockwise", action: model.refreshBrains)
                            .disabled(model.isChatting || model.isLearning || model.queuedCount > 0)
                        Button("Resume saved reply", systemImage: "play.circle", action: model.resumeSavedTurn)
                            .disabled(model.isChatting || model.isLearning || model.isCheckingResume || model.selectedBrain?.readiness != "ready")
                        if model.isChatting {
                            Button("Pause reply", systemImage: "pause.circle", action: model.pauseTurn)
                                .disabled(model.isPausing || model.isStopping)
                            Button("Steer reply with draft", systemImage: "arrow.branch", action: model.steerReply)
                                .disabled(model.isWarmingSteer || model.isPausing || model.isStopping ||
                                    model.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        }
                        Button("Questions", systemImage: "questionmark.bubble", action: model.openQuestions)
                            .disabled(model.isCheckingQuestions || model.selectedBrain?.readiness != "ready")
                        Button("Pending tool reviews", systemImage: "checkmark.shield", action: model.openOutstandingToolReview)
                            .disabled(model.isReviewingTool || model.selectedBrain?.readiness != "ready")
                        Button("Brain controls", systemImage: "slider.horizontal.3", action: model.inspectInstance)
                            .disabled(model.isCheckingInstance || model.selectedBrain?.readiness != "ready")
                        Button("Brain Map", systemImage: "point.3.connected.trianglepath.dotted", action: model.openBrainMap)
                            .disabled(model.isCheckingMap || model.selectedBrain?.readiness != "ready")
                    } label: {
                        Label("Brain", systemImage: "brain")
                    }
                    .accessibilityIdentifier("brainMenu")
                }
                ToolbarItem(placement: .navigationBarTrailing) {
                    Menu {
                        Text("Same persistent brain")
                        Divider()
                        Button("Disconnect this device", systemImage: "iphone.slash", role: .destructive, action: model.disconnect)
                    } label: {
                        Image(systemName: "ellipsis.circle")
                    }
                }
            }
            .overlay(alignment: .top) {
                StatusPill().padding(.top, 8)
            }
            .fileImporter(isPresented: $showImporter, allowedContentTypes: [.item], allowsMultipleSelection: true) { result in
                switch result {
                case .success(let files): model.learn(files: files, taskOnly: taskOnlyImport)
                case .failure(let error): model.reportImportError(error)
                }
            }
    }
}

private extension ChatView {
    private func startLive(_ request: LiveRequest) {
        guard scenePhase == .active, model.captureTarget == request.target else { return }
        if request.source == .deviceScreen {
            model.startDeviceScreen(target: request.target)
            return
        }
        switch ForegroundLiveSensors.permission(request.source) {
        case .authorized:
            model.startLiveObservation(request.source, target: request.target, sensor: ForegroundLiveSensors())
        case .notDetermined:
            // An OS prompt can make the app inactive. Never start a sensor from its delayed callback.
            ForegroundLiveSensors.requestPermission(request.source) { granted in
                Task { @MainActor in
                    guard model.captureTarget == request.target else { return }
                    model.liveObservation.explain(granted
                        ? "Permission granted. Choose Live observation again to begin."
                        : "Live \(request.source.title.lowercased()) was not allowed in iOS Settings.")
                }
            }
        default:
            model.liveObservation.explain(request.source == .screen ? "App screen sharing is unavailable on this device right now."
                : "Allow \(request.source.title.lowercased()) access in iOS Settings to share it live.")
        }
    }
}

private struct MessageBubble: View {
    let message: DisplayMessage

    private var isHuman: Bool { message.role == "human" }

    var body: some View {
        HStack {
            if isHuman { Spacer(minLength: 48) }
            VStack(alignment: .leading, spacing: 5) {
                Text(isHuman ? "You" : message.role == "brain" ? "Brain" : message.role.capitalized)
                    .font(.caption2.weight(.semibold)).foregroundStyle(.secondary)
                if message.content.isEmpty && message.pending {
                    HStack(spacing: 5) {
                        ForEach(0..<3, id: \.self) { index in
                            Circle().frame(width: 6, height: 6).opacity(0.45 + Double(index) * 0.2)
                        }
                    }
                    .padding(.vertical, 5)
                    .accessibilityLabel("Brain is responding")
                } else {
                    Text(message.content).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(.horizontal, 14).padding(.vertical, 11)
            .background(isHuman ? Color.indigo.opacity(0.16) : Color.secondary.opacity(0.10), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
            .frame(maxWidth: 720, alignment: isHuman ? .trailing : .leading)
            if !isHuman { Spacer(minLength: 48) }
        }
        .accessibilityIdentifier(isHuman ? "humanMessage" : "brainMessage")
    }
}

private struct Composer: View {
    @EnvironmentObject private var model: CompanionViewModel
    @Binding var showImporter: Bool
    @Binding var taskOnlyImport: Bool
    @ObservedObject var live: MobileLiveObservationController
    @ObservedObject var voice: CompanionVoiceConversation
    let onCapture: (CapturedTaskMediaKind) -> Void
    let onLive: (MobileLiveSource) -> Void
    let onVoice: () -> Void
    @State private var bestWorkExpanded = false

    var body: some View {
        VStack(spacing: 8) {
            if let review = model.resumeStudioReview {
                VStack(alignment: .leading, spacing: 4) {
                    if let disclosure = review.disclosure {
                        Text("Exact saved-reply review · page \(review.page)/\(review.pageCount)").font(.headline)
                        ScrollView { Text(verbatim: disclosure).font(.system(.caption, design: .monospaced)).textSelection(.enabled) }
                            .frame(maxHeight: 360)
                        Text("No prior actions are replayed and no tool permissions are expanded. The reply remains paused.").font(.footnote)
                    } else if let count = review.fileCount {
                        Text("This saved reply needs Studio to review \(count) retained \(count == 1 ? "file" : "files"). Asking won't start the reply.")
                            .font(.footnote)
                    } else {
                        Text("This saved reply needs Studio to review an app reconnection. Asking won't restart the reply or replay prior work.")
                            .font(.footnote)
                    }
                    HStack {
                        Button(review.page < review.pageCount ? "Confirm page" : review.isConnection ? "Reconnect exact configured app" : "Approve exact review") { model.requestResumeStudioReview(review) }
                            .disabled(model.isChatting || model.isLearning || model.isCheckingResume)
                        Button("Not now", action: model.dismissResumeStudioReview)
                    }.buttonStyle(.bordered)
                }.frame(maxWidth: .infinity, alignment: .leading)
            } else if let notice = model.resumeReviewNotice {
                Text(notice).font(.footnote).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            if let next = model.pendingToolReviews.first {
                Button(model.pendingToolReviews.count == 1 ? "Review tool" : "Review tool (\(model.pendingToolReviews.count))") {
                    model.openToolReview(next)
                }
                .buttonStyle(.bordered)
                .disabled(model.isReviewingTool || model.isStopping)
            }
            if let work = model.bestWork {
                DisclosureGroup("Best Work \(work.completed)/\(work.total)", isExpanded: $bestWorkExpanded) {
                    Picker("Branch", selection: $model.bestWorkTarget) {
                        Text("All branches").tag(-1)
                        ForEach(work.branches ?? []) { branch in Text("Branch \(branch.index + 1)").tag(branch.index) }
                    }
                    if let branch = work.branches?.first(where: { $0.index == model.bestWorkTarget }) {
                        Text(branch.state.capitalized).font(.caption).foregroundStyle(.secondary)
                        ScrollView {
                            Text(branch.text ?? "No draft yet.").frame(maxWidth: .infinity, alignment: .leading)
                        }.frame(maxHeight: 120)
                    }
                    if work.active && model.isChatting {
                        Button("Steer with draft") { model.steerBestWork() }
                            .disabled(model.isStopping || model.isSteering || model.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                }
                .font(.callout)
            }
            if model.isLearning {
                HStack {
                    ProgressView(value: model.learningProgress)
                    Text(model.learningProgress.map { "\(Int($0 * 100))%" } ?? (model.isAttaching ? "Attaching…" : "Learning…"))
                        .font(.caption.monospacedDigit())
                }
            }
            if !model.draftTaskFiles.isEmpty {
                ScrollView(.horizontal) {
                    HStack {
                        ForEach(model.draftTaskFiles) { file in
                            HStack {
                                Label(file.displayName, systemImage: "paperclip")
                                Button { model.removeTaskFile(file) } label: { Image(systemName: "xmark.circle") }
                                    .accessibilityLabel("Remove attachment")
                                    .disabled(model.isChatting || model.isLearning)
                            }
                            .font(.caption).padding(.horizontal, 8).padding(.vertical, 4)
                            .background(.thinMaterial, in: Capsule())
                        }
                    }
                }
            }
            HStack(spacing: 8) {
                switch live.state {
                case .idle:
                    Menu {
                        ForEach(MobileLiveSource.allCases, id: \.rawValue) { source in
                            Button(source.title, systemImage: source.icon) { onLive(source) }
                        }
                    } label: { Label("Live observation", systemImage: "waveform.circle") }
                    .disabled(model.captureTarget == nil)
                    .accessibilityIdentifier("liveObservationButton")
                    if let notice = live.notice {
                        Text(notice).foregroundStyle(.secondary)
                    }
                case .connecting(let source), .observing(let source):
                    let active = live.state == .observing(source)
                    Label(active ? "\(source.title) live · working memory" : "Opening \(source.title.lowercased())…",
                          systemImage: active ? "record.circle.fill" : "circle.dotted")
                        .foregroundStyle(active ? Color.red : Color.secondary)
                    Spacer()
                    Button("Stop live", role: .destructive) { live.stop() }
                        .accessibilityIdentifier("stopLiveObservationButton")
                case .stopping:
                    Label("Capture stopped · closing Studio session…", systemImage: "stop.circle")
                        .foregroundStyle(.secondary)
                }
            }
            .font(.caption)
            .frame(maxWidth: .infinity, alignment: .leading)
            if live.showBroadcastPicker {
                HStack(spacing: 10) {
                    SystemScreenBroadcastPicker()
                        .frame(width: 44, height: 44)
                        .accessibilityIdentifier("iosScreenBroadcastPicker")
                    Text("Tap the iOS broadcast button, then Start Broadcast. You can switch apps once iOS starts sharing.")
                        .font(.caption)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            voiceControls
            HStack(alignment: .bottom, spacing: 8) {
                Button { voice.stop(); taskOnlyImport = false; showImporter = true } label: {
                    Text("Learn").font(.callout).frame(minHeight: 32)
                }
                .buttonStyle(.bordered)
                .disabled(model.isLearning || model.selectedBrain?.readiness != "ready")
                .accessibilityLabel("Learn from files, ZIP or skill archives")
                .accessibilityIdentifier("learnButton")
                Menu {
                    Button("Choose file", systemImage: "doc") { taskOnlyImport = true; showImporter = true }
                    Button("Take photo", systemImage: "camera") { onCapture(.photo) }
                    Button("Record microphone", systemImage: "mic") { onCapture(.microphone) }
                } label: {
                    Image(systemName: "paperclip").frame(minHeight: 32)
                }
                .buttonStyle(.bordered)
                .disabled(model.captureTarget == nil)
                .accessibilityLabel("Attach a file, camera photo, or microphone clip to this task")
                TextField(model.isChatting ? "Queue another message" : "Message this brain", text: $model.draft, axis: .vertical)
                    .lineLimit(1...6)
                    .textFieldStyle(.plain)
                    .padding(.horizontal, 12).padding(.vertical, 10)
                    .background(Color.secondary.opacity(0.10), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                    .submitLabel(.send)
                    .onSubmit(model.sendOrQueue)
                    .accessibilityIdentifier("messageInput")
                if model.isChatting {
                    Button(action: model.stopTurn) { Image(systemName: "stop.fill").frame(width: 32, height: 32) }
                        .buttonStyle(.borderedProminent).tint(.red)
                        .disabled(model.isStopping)
                        .accessibilityIdentifier("stopButton")
                }
                Button(action: model.sendOrQueue) {
                    Image(systemName: model.isChatting ? "text.badge.plus" : "arrow.up").frame(width: 32, height: 32)
                }
                .buttonStyle(.borderedProminent)
                .disabled(model.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || model.isStopping || model.isAttaching || model.isCheckingResume)
                .accessibilityLabel(model.isChatting ? "Queue message" : "Send message")
                .accessibilityIdentifier("sendButton")
            }
            if model.queuedCount > 0 {
                ScrollView {
                    VStack(spacing: 6) {
                        ForEach(model.queuedMessages) { item in
                            HStack {
                                Text(item.input).font(.caption).lineLimit(2).frame(maxWidth: .infinity, alignment: .leading)
                                Button { model.removeQueued(item.id) } label: { Image(systemName: "xmark") }
                                    .accessibilityLabel("Remove queued message")
                            }
                            .accessibilityIdentifier("queuedMessage")
                        }
                    }
                }
                .frame(maxHeight: 100)
                if !model.isChatting {
                    Button("Send next queued message", action: model.sendNextQueued).font(.caption)
                        .disabled(model.isCheckingResume)
                        .accessibilityIdentifier("sendNextQueuedButton")
                }
            }
        }
        .padding(.horizontal, 12).padding(.top, 10).padding(.bottom, 4)
        .background(.ultraThinMaterial)
        .sheet(item: $model.openedToolReview) { review in
            NavigationStack {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        Text(verbatim: "\(review.toolId) · \(review.action)").font(.headline)
                        if let advisory = review.advisory { Text(verbatim: advisory) }
                        Text(verbatim: review.argumentDetails).font(.body.monospaced()).textSelection(.enabled)
                        Button("Approve once") { model.resolveToolReview(review, approve: true) }
                            .buttonStyle(.borderedProminent)
                        Button("Decline", role: .destructive) { model.resolveToolReview(review, approve: false) }
                            .buttonStyle(.bordered)
                    }
                    .padding()
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .disabled(model.isReviewingTool || model.isStopping)
                }
                .navigationTitle("Review tool request")
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) {
                        Button("Close") { model.openedToolReview = nil }
                    }
                }
            }
        }
    }

    private var voiceControls: some View {
        HStack(spacing: 8) {
            switch voice.state {
            case .idle:
                Button(action: onVoice) { Label("Voice conversation", systemImage: "waveform") }
                    .disabled(model.voiceTarget == nil)
                    .accessibilityIdentifier("voiceConversationButton")
                if let notice = voice.notice { Text(notice).foregroundStyle(.secondary) }
            case .permission:
                Text("Opening voice…").foregroundStyle(.secondary)
            case .listening:
                Label("Listening", systemImage: "mic.fill").foregroundStyle(.red)
                Button("Finish speaking", action: voice.finishListening)
            case .waiting:
                Text(voice.isWaitingMonitored ? "Waiting for Studio · listening for interruption" : "Waiting for Studio…")
                    .foregroundStyle(.secondary)
            case .speaking:
                Label(voice.isPlaybackMonitored ? "Reading · listening for interruption" : "Reading reply",
                      systemImage: voice.isPlaybackMonitored ? "mic.fill" : "speaker.wave.2")
                Button("Interrupt", action: voice.interruptPlayback)
                    .accessibilityIdentifier("interruptVoicePlaybackButton")
            case .interrupting:
                Text("Opening microphone…").foregroundStyle(.secondary)
            }
            if voice.isBusy {
                Spacer()
                Button("Stop voice", role: .destructive, action: model.stopVoice)
                    .accessibilityIdentifier("stopVoiceConversationButton")
            }
        }
        .font(.caption)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct MobileStoredRowPicker: View {
    let row: Int
    let rowCount: Int
    let isControlRow: Bool
    let busy: Bool
    let open: (Int) -> Void
    @State private var selection = ""

    private var selectedRow: Int? {
        guard !selection.isEmpty, selection.utf8.allSatisfy({ (48...57).contains($0) }),
              let target = Int(selection), target >= 0, target < rowCount else { return nil }
        return target
    }

    var body: some View {
        HStack {
            let rowLabel = isControlRow ? "Stored control row" : "Stored row"
            TextField("\(rowLabel) (0–\(rowCount - 1))", text: $selection)
                .keyboardType(.numberPad)
                .accessibilityLabel(Text(verbatim: rowLabel))
            Button(isControlRow ? "Go to control row" : "Go to row") {
                if let target = selectedRow { open(target) }
            }.disabled(busy || selectedRow == nil || selectedRow == row)
        }
    }
}

private struct SavedMapGraph: View {
    let graph: MobileBrainMapPage.Graph
    let records: [MobileBrainMapPage.Record]
    let open: (MobileBrainMapPage.Graph.Node) -> Void
    let openPathway: (String) -> Void
    let expanded: Bool
    let toggleExpansion: () -> Void
    @Binding var viewport: MobileBrainMapViewport
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize
    @ScaledMetric(relativeTo: .body) private var baseRowHeight: CGFloat = 44
    @ScaledMetric(relativeTo: .body) private var nodeFontSize: CGFloat = 15

    private func actionLabel(_ action: String?) -> String? {
        switch action {
        case "synapses": "Open selected neuron"
        case "assembly-members": "Open selected assembly"
        case "activation-band": "Open selected activation band"
        case "region-neurons": "Open saved region neurons"
        case "owners": "Open region owners"
        case "owner": "Open selected owner"
        case "connections": "Open stored connections"
        default: nil
        }
    }

    private var zoomLabel: String { "\(Int((viewport.zoom * 100).rounded()))%" }
    private var rowHeight: CGFloat { max(dynamicTypeSize.isAccessibilitySize ? 44 : 28, baseRowHeight * viewport.zoom) }
    private var selectedNode: MobileBrainMapPage.Graph.Node? { graph.nodes.first { $0.id == viewport.selectedID } }
    private var canUse3D: Bool { graph.kind == nil || graph.kind == "combined" }
    private var spatial: Bool { canUse3D && viewport.spatial }

    var body: some View {
        if expanded {
            GeometryReader { space in
                VStack(alignment: .leading, spacing: 8) {
                    fittedVertically { controls }.frame(maxHeight: space.size.height * 0.42)
                    scrollGraph
                    if let selectedNode, graph.kind != nil {
                        fittedVertically { details(selectedNode) }.frame(maxHeight: space.size.height * 0.28)
                    }
                }
            }
        } else {
            VStack(alignment: .leading, spacing: 8) {
                controls
                if let selectedNode, graph.kind != nil { details(selectedNode) }
                scrollGraph.frame(height: min(300, max(88, rowHeight * CGFloat(graph.nodes.count))))
            }
        }
    }

    private var controls: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text("Graph zoom").font(.caption)
                Spacer()
                Text(verbatim: zoomLabel).monospacedDigit().font(.caption)
            }.accessibilityHidden(true)
            Slider(value: $viewport.zoom, in: MobileBrainMapViewport.zoomRange, step: 0.05)
                .accessibilityLabel("Graph zoom").accessibilityValue(zoomLabel)
            ViewThatFits(in: .horizontal) {
                HStack { viewportActions }.fixedSize(horizontal: true, vertical: false)
                VStack(alignment: .leading) { viewportActions }
            }.buttonStyle(.bordered)
            if canUse3D {
                Picker("Graph dimensions", selection: $viewport.spatial) {
                    Text("2D").tag(false)
                    Text("3D").tag(true)
                }.pickerStyle(.segmented)
            }
            if spatial {
                HStack {
                    rotateButton("left", "arrow.left", yaw: -0.25)
                    rotateButton("right", "arrow.right", yaw: 0.25)
                    rotateButton("up", "arrow.up", pitch: -0.25)
                    rotateButton("down", "arrow.down", pitch: 0.25)
                    Button { viewport.resetRotation() } label: { Image(systemName: "arrow.counterclockwise") }
                        .accessibilityLabel("Reset rotation")
                }.buttonStyle(.bordered)
                Text("3D positions show layout, not anatomy or activity. Use 2D to browse a dense map as a list.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if graph.kind == "live-router" {
                Text("Highlighted channels fired in the latest recorded frame. Transmission does not imply firing.")
                    .font(.caption).foregroundStyle(.secondary)
            } else if graph.kind == nil {
                Text("Solid: contains · Dashed: bridge").font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    @ViewBuilder private var viewportActions: some View {
        Button("Reset view", systemImage: "arrow.counterclockwise") { viewport.reset() }
            .accessibilityHint(spatial ? "Restores 100 percent zoom, the pan origin, and the starting rotation."
                : "Restores 100 percent zoom and returns to the start of the graph.")
        Button(expanded ? "Collapse graph" : "Expand graph",
            systemImage: expanded ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right",
            action: toggleExpansion)
    }

    private func rotateButton(_ direction: String, _ symbol: String, yaw: Double = 0, pitch: Double = 0) -> some View {
        Button { viewport.rotate(yaw: yaw, pitch: pitch) } label: { Image(systemName: symbol) }
            .accessibilityLabel(Text("Rotate graph \(direction)"))
    }

    private func fittedVertically<Content: View>(@ViewBuilder content: () -> Content) -> some View {
        ViewThatFits(in: .vertical) {
            content().fixedSize(horizontal: false, vertical: true)
            ScrollView { content() }
        }
    }

    private func details(_ selected: MobileBrainMapPage.Graph.Node) -> some View {
        let recordIDs = Set(graph.edges.filter { $0.source == selected.id || $0.target == selected.id }.compactMap(\.recordId))
        return VStack(alignment: .leading, spacing: 4) {
            Text(verbatim: selected.label).font(.subheadline.weight(.semibold))
            if let detail = selected.detail { Text(verbatim: detail).font(.caption) }
            ForEach(records.filter { recordIDs.contains($0.id) || $0.kind == "aggregate" && $0.id == selected.id }) { record in
                Text(verbatim: "\(record.label) — \(record.detail)").font(.caption)
                if record.kind == "pathway", let target = record.targetId {
                    Button { openPathway(target) } label: {
                        Text(verbatim: "Open pathway: \(record.label)")
                    }.buttonStyle(.bordered)
                }
            }
            if let label = actionLabel(selected.action), selected.action != "region-neurons" || selected.targetId != nil {
                Button(label) { open(selected) }.buttonStyle(.bordered)
            }
        }.frame(maxWidth: .infinity, alignment: .leading)
    }

    private var scrollGraph: some View {
        GeometryReader { space in
            let gutter = 54 * viewport.zoom
            ScrollView([.horizontal, .vertical]) {
                if graph.nodes.isEmpty {
                    Text(graph.kind == "live-router" ? "No channels in the latest recorded frame." : "No nodes on this saved map page.")
                        .font(.caption).foregroundStyle(.secondary)
                        .frame(width: space.size.width, alignment: .leading)
                } else if spatial {
                    spatialDiagram(width: max(space.size.width, 360) * viewport.zoom, height: 320 * viewport.zoom)
                } else {
                    HStack(spacing: 0) {
                        edgePaths(width: gutter)
                        VStack(spacing: 0) {
                            ForEach(graph.nodes) { node in
                                Button {
                                    if graph.kind == nil { open(node) } else { viewport.selectedID = node.id }
                                } label: {
                                    Text(verbatim: node.label).lineLimit(1).fixedSize(horizontal: true, vertical: false)
                                        .font(.system(size: nodeFontSize * viewport.zoom))
                                        .fontWeight(node.fired == true ? .semibold : .regular)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                }
                                .buttonStyle(.bordered)
                                .accessibilityAddTraits(viewport.selectedID == node.id ? [.isSelected] : [])
                                .frame(height: rowHeight)
                            }
                        }.frame(minWidth: max(0, space.size.width * max(1, viewport.zoom) - gutter))
                    }
                }
            }
            .clipped()
            .id("\(viewport.originReset):\(spatial)")
            .accessibilityLabel(spatial ? "3D graph viewport; display layout, not anatomy" : "Graph viewport")
            .accessibilityHint("Scroll horizontally or vertically to pan the graph.")
        }
    }

    private func spatialDiagram(width: CGFloat, height: CGFloat) -> some View {
        let points = Dictionary(graph.nodes.map { node in
            let point = viewport.spatialPoint(for: node.id)
            return (node.id, (position: CGPoint(x: point.x * width, y: point.y * height), depth: point.depth))
        }, uniquingKeysWith: { first, _ in first })
        return ZStack(alignment: .topLeading) {
            Canvas { context, _ in
                for edge in graph.edges {
                    guard let from = points[edge.source]?.position, let to = points[edge.target]?.position else { continue }
                    let loop = edge.source == edge.target
                    let middle = loop ? CGPoint(x: from.x, y: from.y - 26 * viewport.zoom)
                        : CGPoint(x: (from.x + to.x) / 2, y: (from.y + to.y) / 2)
                    let route = Path { path in
                        path.move(to: from)
                        if loop {
                            path.addQuadCurve(to: middle, control: CGPoint(x: from.x - 24, y: middle.y))
                            path.addQuadCurve(to: from, control: CGPoint(x: from.x + 24, y: middle.y))
                        } else { path.addLine(to: to) }
                    }
                    context.stroke(route, with: .foreground, style: StrokeStyle(lineWidth: 1.25, dash: edge.kind == "bridge" ? [4, 3] : []))
                    let dx = loop ? 1 : to.x - from.x, dy = loop ? 0 : to.y - from.y
                    let magnitude = max(1, hypot(dx, dy)), ux = dx / magnitude, uy = dy / magnitude
                    let tip = Path { path in
                        path.move(to: CGPoint(x: middle.x - ux * 6 - uy * 3, y: middle.y - uy * 6 + ux * 3))
                        path.addLine(to: middle)
                        path.addLine(to: CGPoint(x: middle.x - ux * 6 + uy * 3, y: middle.y - uy * 6 - ux * 3))
                    }
                    context.stroke(tip, with: .foreground, lineWidth: 1.25)
                }
            }.accessibilityHidden(true)
            ForEach(graph.nodes) { node in
                if let point = points[node.id] {
                    let selected = viewport.selectedID == node.id
                    Button {
                        if graph.kind == nil { open(node) } else { viewport.selectedID = node.id }
                    } label: {
                        Text(verbatim: graph.nodes.count > 24 && !selected ? "●" : node.label)
                            .lineLimit(1).frame(minWidth: 28, maxWidth: 126, minHeight: 32)
                            .font(.system(size: min(22, max(11, nodeFontSize * viewport.zoom))))
                    }
                    .buttonStyle(.borderedProminent).tint(selected ? .accentColor : .secondary)
                    .accessibilityLabel(Text(verbatim: node.label)).accessibilityAddTraits(selected ? [.isSelected] : [])
                    .position(point.position).zIndex(selected ? 2 : point.depth + 1)
                }
            }
        }.frame(width: width, height: height)
    }

    private func edgePaths(width: CGFloat) -> some View {
        let rows = Dictionary(graph.nodes.enumerated().map { ($0.element.id, $0.offset) }, uniquingKeysWith: { first, _ in first })
        var solid = Path(), bridges = Path(), tips = Path()
        for edge in graph.edges {
            guard let from = rows[edge.source], let to = rows[edge.target] else { continue }
            let start = rowHeight * (CGFloat(from) + 0.5), end = rowHeight * (CGFloat(to) + 0.5)
            let bridge = edge.kind == "bridge", gutter = (bridge ? 5 : 24) * viewport.zoom
            let loop: CGFloat = from == to ? 20 : 0
            let arc = Path { path in
                path.move(to: CGPoint(x: width, y: start))
                path.addCurve(to: CGPoint(x: width, y: end),
                    control1: CGPoint(x: gutter, y: start - loop), control2: CGPoint(x: gutter, y: end + loop))
            }
            if bridge { bridges.addPath(arc) } else { solid.addPath(arc) }
            tips.move(to: CGPoint(x: width - 6, y: end - 3))
            tips.addLine(to: CGPoint(x: width - 1, y: end))
            tips.addLine(to: CGPoint(x: width - 6, y: end + 3))
        }
        return ZStack {
            solid.stroke(.foreground, lineWidth: 1.5)
            bridges.stroke(.foreground, style: StrokeStyle(lineWidth: 1.5, dash: [4, 3]))
            tips.stroke(.foreground, lineWidth: 1.5)
        }
        .frame(width: width, height: rowHeight * CGFloat(graph.nodes.count))
        .accessibilityHidden(true)
    }
}

private struct MobileBrainMapView: View {
    @EnvironmentObject private var model: CompanionViewModel
    @Environment(\.scenePhase) private var scenePhase
    @State private var watchID: UUID?
    @State private var watchTask: Task<Void, Never>?
    @State private var activityMessage: String?
    @State private var activityFrames: [MobileRouterActivityPage.Frame] = []
    @State private var activityStart = 0
    @State private var channelStartInput = "0"
    @State private var channelCountInput = "16"
    @State private var observeContacts = false
    @State private var contactOffsetInput = "0"
    @State private var contactCountInput = "16"
    @State private var contactMessage: String?
    @State private var contactEvents: [MobileRouterActivityPage.Transmission] = []
    @State private var contactWindow: MobileRouterActivityPage.Transmissions.Window?
    @State private var contactDirection: MobileRouterContactDirection?
    @State private var switchingContactWindow = false
    @State private var savedViewport = MobileBrainMapViewport()
    @State private var liveViewport = MobileBrainMapViewport()
    @State private var expandedGraph: ExpandedGraph?
    @State private var inspectionSource = "catalog"
    @State private var inspectionFacet = "all"
    @State private var inspectionFilters: [String: String] = [:]
    private var inspectionFacets: [String] {
        switch inspectionSource {
        case "cortex": ["modules", "rows", "elements", "links", "boundaries"]
        case "substrate": ["neurons", "assemblies", "synapses", "overview"]
        default: ["all", "overview", "members", "owner"]
        }
    }
    private var inspectionKeys: [String] {
        ["regionId"] + (inspectionSource == "catalog" ? ["ownerId"] : inspectionSource == "cortex"
            ? ["search", "group", "moduleId", "row", "offset"]
            : ["search", "region", "connectedTo", "membersOf", "sourceRegion", "targetRegion", "activationBand", "zoom"])
    }

    private enum ExpandedGraph { case saved, live }

    private var savedGraphScope: MobileSavedBrainMapViewportScope? {
        model.brainMapPage.map { MobileSavedBrainMapViewportScope(brainID: model.selectedBrainID, page: $0) }
    }

    private var activityViewport: (start: Int, count: Int)? {
        guard let start = Int(channelStartInput), let count = Int(channelCountInput),
              (1...64).contains(count), (0...(Int(Int32.max) - count)).contains(start) else { return nil }
        return (start, count)
    }
    private var contactOffset: Int? {
        guard let value = Int(contactOffsetInput), (0...65535).contains(value) else { return nil }
        return value
    }
    private var contactPageSize: Int? {
        guard let value = Int(contactCountInput), (1...128).contains(value) else { return nil }
        return value
    }

    private var liveGraph: (MobileBrainMapPage.Graph, [MobileBrainMapPage.Record])? {
        let latest = activityFrames.first
        let fired = Set(latest?.spikes.enumerated().compactMap { $0.element == 1 ? activityStart + $0.offset : nil } ?? [])
        let channels = fired.union(contactEvents.flatMap { [$0.sourceChannel, $0.targetChannel] }).sorted()
        guard !channels.isEmpty else { return nil }
        let nodes = channels.map { channel in
            let spike = fired.contains(channel)
            return MobileBrainMapPage.Graph.Node(id: String(channel), label: "Channel \(channel)", action: nil,
                detail: latest == nil ? "No firing frame recorded yet."
                    : (spike ? "Fired" : "Did not fire") + " in the latest recorded frame.", fired: spike)
        }
        let edges = contactEvents.map {
            MobileBrainMapPage.Graph.Edge(source: String($0.sourceChannel), target: String($0.targetChannel),
                kind: "contact", recordId: String($0.sequence))
        }
        let records = contactEvents.map {
            MobileBrainMapPage.Record(id: String($0.sequence), kind: "transmission",
                label: "Channel \($0.sourceChannel) → Channel \($0.targetChannel)",
                detail: "\($0.classification) · Contribution: \($0.effectiveContribution)", moduleId: nil, targetId: nil)
        }
        return (MobileBrainMapPage.Graph(kind: "live-router", nodes: nodes, edges: edges), records)
    }

    var body: some View {
        NavigationStack {
            mapContent
                .navigationTitle("Brain Map")
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) { Button("Close") { model.showingBrainMap = false } }
                    ToolbarItem(placement: .primaryAction) {
                        Button("Overview") { expandedGraph = nil; model.openBrainMap() }.disabled(model.isCheckingMap)
                    }
                }
        }
        .onDisappear(perform: stopActivity)
        .onChange(of: scenePhase) { phase in if phase != .active { stopActivity() } }
        .onChange(of: model.selectedBrainID) { _ in
            stopActivity()
            savedViewport = MobileBrainMapViewport()
            liveViewport = MobileBrainMapViewport()
            expandedGraph = nil
        }
        .onChange(of: savedGraphScope) { _ in
            savedViewport = MobileBrainMapViewport()
            if expandedGraph == .saved { expandedGraph = nil }
        }
        .onChange(of: watchID) { _ in
            liveViewport = MobileBrainMapViewport()
            if expandedGraph == .live { expandedGraph = nil }
        }
        .onChange(of: model.isPaired) { paired in if !paired { stopActivity() } }
    }

    @ViewBuilder private var mapContent: some View {
        if expandedGraph == .live, watchID != nil {
            let (graph, records) = liveGraph ?? (MobileBrainMapPage.Graph(kind: "live-router", nodes: [], edges: []), [])
            liveGraphPane(graph, records: records, expanded: true).padding()
        } else if expandedGraph == .saved, let page = model.brainMapPage, page.storedRowView != "controls", let graph = page.graph {
            VStack(alignment: .leading) {
                if model.isCheckingMap { ProgressView("Reading saved Brain Map…") }
                if let error = model.brainMapPageError { Text(verbatim: error).foregroundStyle(.red) }
                savedGraphPane(graph, page: page, expanded: true)
            }.padding()
        } else {
            mapOverview
        }
    }

    private func liveGraphPane(_ graph: MobileBrainMapPage.Graph, records: [MobileBrainMapPage.Record], expanded: Bool) -> some View {
        SavedMapGraph(graph: graph, records: records, open: { _ in }, openPathway: { _ in }, expanded: expanded,
            toggleExpansion: { expandedGraph = expanded ? nil : .live }, viewport: $liveViewport)
            .id(watchID)
            .accessibilityElement(children: .contain).accessibilityLabel("Live router graph")
    }

    private func savedGraphPane(_ graph: MobileBrainMapPage.Graph, page: MobileBrainMapPage, expanded: Bool) -> some View {
        let scope = page.regionId == "root" ? nil : page.regionId
        return SavedMapGraph(graph: graph, records: page.records, open: { node in
            openSavedMapNode(node, graphKind: graph.kind, scope: scope)
        }, openPathway: { target in
            model.readBrainMap(regionID: scope, view: page.view == "combined" ? "combined-pathway" : "pathway", subjectID: target)
        }, expanded: expanded, toggleExpansion: { expandedGraph = expanded ? nil : .saved }, viewport: $savedViewport)
            .id(savedGraphScope)
            .disabled(model.isCheckingMap)
            .accessibilityElement(children: .contain).accessibilityLabel(graph.title)
    }

    private var mapOverview: some View {
        List {
            Section("Live router activity") {
                TextField("First router channel", text: $channelStartInput).keyboardType(.numberPad).disabled(watchID != nil)
                TextField("Number of channels", text: $channelCountInput).keyboardType(.numberPad).disabled(watchID != nil)
                Toggle("Observe contact transmissions", isOn: $observeContacts).disabled(watchID != nil)
                if observeContacts {
                    TextField("Contact offset", text: $contactOffsetInput).keyboardType(.numberPad).disabled(watchID != nil)
                    TextField("Number of contacts", text: $contactCountInput).keyboardType(.numberPad).disabled(watchID != nil)
                }
                if watchID != nil {
                    Button("Stop watching", action: stopActivity)
                } else {
                    Button("Watch live router activity", action: watchActivity)
                        .disabled(scenePhase != .active || activityViewport == nil || observeContacts && (contactOffset == nil || contactPageSize == nil))
                }
                if let activityMessage { Text(verbatim: activityMessage).font(.caption) }
                if watchID != nil, let (graph, records) = liveGraph {
                    liveGraphPane(graph, records: records, expanded: false)
                }
                ForEach(activityFrames) { frame in
                    let fired = frame.spikes.enumerated().compactMap { $0.element == 1 ? String(activityStart + $0.offset) : nil }
                    LabeledContent {
                        Text(verbatim: fired.isEmpty ? "None" : fired.joined(separator: ", "))
                    } label: {
                        Text("Fired channels")
                        Text(Date(timeIntervalSince1970: frame.observedAtUnix), style: .time)
                    }
                }
                if let contactMessage { Text(verbatim: contactMessage).font(.caption) }
                if watchID != nil, let window = contactWindow {
                    Text(verbatim: window.count == 0 ? "No contacts in this window (\(window.total) total)."
                        : "Contacts \(window.offset + 1)–\(window.offset + window.count) of \(window.total)").font(.caption)
                    HStack {
                        Button("Previous contacts") { contactDirection = .previous }.disabled(!window.hasPrevious || contactDirection != nil || switchingContactWindow)
                        Button("Next contacts") { contactDirection = .next }.disabled(!window.hasNext || contactDirection != nil || switchingContactWindow)
                    }
                }
                ForEach(contactEvents) { event in
                    Text(verbatim: "\(event.sourceChannel) → \(event.targetChannel) · \(event.classification) · Contribution: \(event.effectiveContribution)")
                }
            }
            if let page = model.brainMapPage {
                let scope = page.regionId == "root" ? nil : page.regionId
                let isControlRow = page.storedRowView == "controls"
                if !page.available { Text(verbatim: page.reason) }
                if isControlRow, let row = page.row { Text("Saved control row \(row)").font(.headline) }
                if page.view == "rows" { Text("Saved module rows").font(.headline) }
                if !isControlRow, let graph = page.graph, !graph.nodes.isEmpty {
                    Section(graph.title) {
                        savedGraphPane(graph, page: page, expanded: false)
                    }
                }
                Button("Inspect saved modules") { model.readBrainMap(regionID: scope, view: "modules") }
                    .disabled(model.isCheckingMap)
                Button("Inspect saved owners") { model.readBrainMap(regionID: scope, view: "owners") }
                    .disabled(model.isCheckingMap)
                Button("Inspect saved neurons") { model.readBrainMap(regionID: nil, view: "neurons") }
                    .disabled(model.isCheckingMap)
                Button("Inspect saved assemblies") { model.readBrainMap(regionID: nil, view: "assemblies") }
                    .disabled(model.isCheckingMap)
                Button("Inspect saved pathways") { model.readBrainMap(regionID: nil, view: "aggregates") }
                    .disabled(model.isCheckingMap)
                Button("Inspect saved activation bands") { model.readBrainMap(regionID: nil, view: "activation-bands") }
                    .disabled(model.isCheckingMap)
                Button("Read combined Brain Map") { model.readBrainMap(regionID: nil, view: "combined") }
                    .disabled(model.isCheckingMap)
                DisclosureGroup("Complete saved-source inspector") {
                    Picker("Source", selection: $inspectionSource) {
                        ForEach(["catalog", "cortex", "substrate"], id: \.self) { Text($0).tag($0) }
                    }.onChange(of: inspectionSource) { _ in inspectionFacet = inspectionFacets[0] }
                    Picker("Facet", selection: $inspectionFacet) {
                        ForEach(inspectionFacets, id: \.self) { Text($0).tag($0) }
                    }
                    ForEach(inspectionKeys, id: \.self) { key in
                        TextField(key, text: Binding(get: { inspectionFilters[key] ?? "" }, set: { inspectionFilters[key] = $0 }))
                            .textInputAutocapitalization(.never).autocorrectionDisabled()
                    }
                    Text("Exact source filters: activationBand quiet/medium/high; zoom 0–1. Catalog region and substrate region are distinct. All source records and details are cursor-paged.").font(.caption)
                    Button("Inspect exact stored source") {
                        var filters = inspectionFilters.filter { !$0.value.isEmpty && inspectionKeys.contains($0.key) }
                        filters["entity"] = inspectionSource; filters["facet"] = inspectionFacet
                        if let data = try? JSONSerialization.data(withJSONObject: filters, options: [.sortedKeys]), let subject = String(data: data, encoding: .utf8) {
                            model.readBrainMap(regionID: nil, view: "inspect", subjectID: subject)
                        }
                    }.disabled(model.isCheckingMap)
                }
                ForEach(page.records) { record in
                    savedMapRecord(record, page: page, scope: scope)
                }
                if let cursor = page.nextCursor {
                    Button(page.view == "combined" ? "Next map page" : isControlRow ? "More controls" : "More") {
                        model.readBrainMap(regionID: scope, cursor: cursor, view: page.view, moduleID: page.moduleId, row: page.row,
                            ownerID: page.ownerId, subjectID: page.subjectId)
                    }.disabled(model.isCheckingMap)
                }
                if page.available, page.view == "assembly-members", let subjectID = page.subjectId {
                    Button("Inspect saved synapses for this assembly") {
                        model.readBrainMap(regionID: scope, view: "synapses", subjectID: subjectID)
                    }.disabled(model.isCheckingMap)
                }
                if let row = page.row, let moduleID = page.moduleId {
                    let rowView = page.storedRowView
                    if page.available, let count = page.moduleRows, count > 0, (0..<count).contains(row) {
                        Button("List saved rows") {
                            model.readBrainMap(regionID: scope, view: "rows", moduleID: moduleID, subjectID: page.subjectId)
                        }.disabled(model.isCheckingMap)
                        MobileStoredRowPicker(row: row, rowCount: count, isControlRow: isControlRow, busy: model.isCheckingMap) {
                            model.readBrainMap(regionID: scope, view: rowView, moduleID: moduleID, row: $0, subjectID: page.subjectId)
                        }.id("\(page.regionId):\(rowView):\(moduleID):\(row)")
                    }
                    if row > 0 {
                        Button(isControlRow ? "Previous control row" : "Previous stored row") {
                            model.readBrainMap(regionID: scope, view: rowView, moduleID: moduleID, row: row - 1, subjectID: page.subjectId)
                        }.disabled(model.isCheckingMap)
                    }
                    if row < (page.moduleRows ?? 0) - 1 {
                        Button(isControlRow ? "Next control row" : "Next stored row") {
                            model.readBrainMap(regionID: scope, view: rowView, moduleID: moduleID, row: row + 1, subjectID: page.subjectId)
                        }.disabled(model.isCheckingMap)
                    }
                }
            }
            if let error = model.brainMapPageError { Text(verbatim: error).foregroundStyle(.red) }
            if model.isCheckingMap { ProgressView() }
        }
    }

    private func openSavedMapNode(_ node: MobileBrainMapPage.Graph.Node, graphKind: String?, scope: String?) {
        let target = node.targetId ?? node.id
        if graphKind == nil || node.action == "owners" {
            model.readBrainMap(regionID: target == "root" ? nil : target, view: "owners")
            return
        }
        switch node.action {
        case "owner": model.readBrainMap(regionID: scope, view: "owner", ownerID: target)
        case "connections": model.readBrainMap(regionID: scope, view: "connections", moduleID: target, row: 0)
        case "synapses", "assembly-members", "activation-band":
            model.readBrainMap(regionID: scope, view: node.action, subjectID: target)
        case "region-neurons":
            if let region = node.targetId {
                model.readBrainMap(regionID: scope, view: "region-neurons", subjectID: region)
            }
        default: break
        }
    }

    @ViewBuilder
    private func savedMapRecord(_ record: MobileBrainMapPage.Record, page: MobileBrainMapPage, scope: String?) -> some View {
        if record.kind == "detail" {
            DisclosureGroup(record.label) {
                Text(verbatim: record.detail).font(.system(.caption, design: .monospaced)).textSelection(.enabled)
            }
        } else if record.kind == "region" && record.id != page.regionId {
            Button { model.readBrainMap(regionID: record.id, view: "owners") } label: {
                Label(record.label, systemImage: "square.stack.3d.up")
            }.disabled(model.isCheckingMap)
        } else if let action = savedMapRecordAction(record, page: page, scope: scope) {
            Button(action: action) { savedMapRecordLabel(record) }.disabled(model.isCheckingMap)
        } else {
            savedMapRecordLabel(record)
        }
    }

    private func savedMapRecordLabel(_ record: MobileBrainMapPage.Record) -> some View {
        VStack(alignment: .leading) {
            Text(verbatim: record.label)
            Text(verbatim: record.detail).font(.caption).foregroundStyle(.secondary)
        }
    }

    private func savedMapRecordAction(_ record: MobileBrainMapPage.Record, page: MobileBrainMapPage, scope: String?) -> (() -> Void)? {
        let pageView = page.view
        if pageView == "rows", let moduleID = page.moduleId, let rowCount = page.moduleRows, rowCount > 0,
           let row = Int(record.id), String(row) == record.id, (0..<rowCount).contains(row),
           let fence = record.targetId, fence.range(of: #"^[a-f0-9]{64}$"#, options: .regularExpression) != nil,
           record.kind == "control-row" || record.kind == "module-row" {
            let view = record.kind == "control-row" ? "controls" : "connections"
            return { model.readBrainMap(regionID: scope, view: view, moduleID: moduleID, row: row, subjectID: fence) }
        }
        if record.kind == "owner", pageView == "owners" {
            return { model.readBrainMap(regionID: scope, view: "owner", ownerID: record.id) }
        }
        if let target = record.storedRowTarget {
            return { model.readBrainMap(regionID: scope, view: target.view, moduleID: target.moduleId, row: 0) }
        }
        if let target = record.targetId {
            let view: String? = switch (record.kind, pageView) {
            case ("pathway", "combined"): "combined-pathway"
            case ("pathway", _): "pathway"
            case ("aggregate", "aggregates"): "region-neurons"
            case ("aggregate", "activation-bands"): "activation-band"
            default: nil
            }
            if let view {
                return { model.readBrainMap(regionID: scope, view: view, subjectID: target) }
            }
        }
        if record.kind == "neuron" || record.kind == "assembly" {
            let view = record.kind == "neuron" ? "synapses" : "assembly-members"
            return { model.readBrainMap(regionID: scope, view: view, subjectID: record.targetId ?? record.id) }
        }
        return nil
    }

    private func stopActivity() {
        watchID = nil
        watchTask?.cancel()
        watchTask = nil
        activityMessage = nil
        activityFrames.removeAll()
        contactEvents.removeAll()
        contactMessage = nil
        contactWindow = nil
        contactDirection = nil
        switchingContactWindow = false
    }

    private func watchActivity() {
        let brainID = model.selectedBrainID
        let selectedContacts = observeContacts ? contactOffset : nil
        let selectedSize = observeContacts ? contactPageSize : nil
        guard watchID == nil, scenePhase == .active, let viewport = activityViewport, !observeContacts || (selectedContacts != nil && selectedSize != nil),
              let gateway = model.routerActivityGateway(brainID: brainID) else { return }
        let owner = UUID()
        watchID = owner
        activityMessage = "Waiting for Studio’s router observer…"
        activityFrames.removeAll()
        contactEvents.removeAll()
        contactMessage = nil
        contactWindow = nil
        contactDirection = nil
        switchingContactWindow = false
        watchTask = Task {
            var captureID: String?
            defer {
                if let captureID { Task { try? await gateway.stopRouterActivity(brainID: brainID, captureID: captureID) } }
                if watchID == owner { watchID = nil; watchTask = nil }
            }
            do {
                var page = try await gateway.startRouterActivity(brainID: brainID, start: viewport.start, count: viewport.count,
                    contactOffset: selectedContacts, contactPageSize: selectedSize)
                captureID = page.captureId
                var lastSequence = 0
                var lastContactSequence = 0
                while watchID == owner, !Task.isCancelled {
                    guard !page.active || (page.channelStart == viewport.start && page.channelCount <= viewport.count &&
                            (selectedContacts != nil) == (page.transmissions != nil) &&
                            (page.transmissions?.window?.count ?? 0) <= (selectedSize ?? 0)) else {
                        throw GatewayError(status: nil, message: "The router observation returned a different channel range.")
                    }
                    activityStart = page.channelStart
                    for frame in page.frames where frame.sequence > lastSequence {
                        lastSequence = frame.sequence
                        activityFrames.insert(frame, at: 0)
                    }
                    activityFrames = Array(activityFrames.prefix(8))
                    if selectedContacts != nil, let observed = page.transmissions {
                        if contactWindow?.offset != observed.window?.offset {
                            contactEvents.removeAll(); lastContactSequence = 0
                        }
                        contactWindow = observed.window
                        for event in observed.events where event.sequence > lastContactSequence {
                            lastContactSequence = event.sequence
                            contactEvents.insert(event, at: 0)
                        }
                        contactEvents = Array(contactEvents.prefix(8))
                        contactMessage = observed.available ?
                            (contactEvents.isEmpty ? "No contact transmissions recorded yet." : "Recorded contact contributions, not target firing.") +
                                (observed.droppedRecords > 0 ? " Some events were dropped." : "") : "Contact observation is unavailable."
                    }
                    if !page.active || captureID == nil {
                        activityMessage = page.reason ?? "Live router activity is unavailable or has ended."
                        return
                    }
                    activityMessage = "Recorded LIF channels \(page.channelStart)–\(page.channelStart + page.channelCount - 1). " +
                        (activityFrames.isEmpty ? "No frames recorded yet." : "Showing recorded LIF frames.") +
                        (page.droppedFrames > 0 ? " Some frames were dropped." : "")
                    guard let captureID else { return }
                    try await Task.sleep(for: .milliseconds(1100))
                    guard watchID == owner, !Task.isCancelled else { return }
                    let direction = contactDirection
                    switchingContactWindow = direction != nil
                    contactDirection = nil
                    page = try await gateway.readRouterActivity(brainID: brainID, captureID: captureID, direction: direction)
                    if watchID == owner { switchingContactWindow = false }
                }
            } catch {
                if watchID == owner && !Task.isCancelled {
                    activityMessage = (error as? GatewayError)?.errorDescription ?? "Live router activity is unavailable."
                }
            }
        }
    }
}

private struct MobileMergeView: View {
    @EnvironmentObject private var model: CompanionViewModel
    @Environment(\.dismiss) private var dismiss
    @State private var name = ""
    @State private var selected: [String] = []
    @State private var confirming = false
    @State private var stopTarget: MobileMergeOperation?
    @State private var confirmingStop = false

    var body: some View {
        let options = model.brains.filter { $0.readiness == "ready" && $0.architectureChoice != nil }
        let family = options.first { $0.id == selected.first }?.architectureChoice
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        NavigationStack {
            Form {
                TextField("Merged brain name", text: $name)
                Section("Parents · same architecture") {
                    ForEach(options) { brain in
                        Button {
                            if selected.contains(brain.id) { selected.removeAll { $0 == brain.id } }
                            else { selected.append(brain.id) }
                        } label: {
                            HStack {
                                Text(verbatim: brain.displayName).foregroundStyle(.primary)
                                Spacer()
                                Image(systemName: selected.contains(brain.id) ? "checkmark.circle.fill" : "circle")
                            }
                        }
                        .buttonStyle(.plain)
                        .disabled(model.isMergingOnHost || (family != nil && brain.architectureChoice != family))
                    }
                }
                Button("Review Merge") { confirming = true }
                    .disabled(model.isMergingOnHost || selected.count < 2 || trimmed.isEmpty || trimmed.utf16.count > 120)
                if model.isMergingOnHost { ProgressView("Merging on Studio…") }
                if let status = model.mergeStatus { Text(verbatim: status) }
                Section("Saved Merge operations") {
                    ForEach(model.mergeOperations) { operation in
                        VStack(alignment: .leading, spacing: 6) {
                            Text(verbatim: operation.name)
                            Text("\(operation.state.capitalized) · \(operation.filesCopied)/\(operation.filesDiscovered) files")
                                .font(.caption).foregroundStyle(.secondary)
                            if let error = operation.error { Text(verbatim: error).font(.caption) }
                            HStack {
                                if operation.running {
                                    Button("Pause") { model.refreshMergeOperations(id: operation.id, command: "pause") }
                                } else if operation.state == "paused" {
                                    Button("Resume") { model.refreshMergeOperations(id: operation.id, command: "resume") }
                                }
                                if operation.running || operation.state == "paused" {
                                    Button("Stop", role: .destructive) { stopTarget = operation; confirmingStop = true }
                                }
                            }.buttonStyle(.borderless).disabled(model.isCheckingMerges)
                        }
                    }
                    Button("Refresh Merge operations") { model.refreshMergeOperations() }.disabled(model.isCheckingMerges)
                }
            }
            .navigationTitle("Merge brains")
            .task { model.refreshMergeOperations() }
            .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } } }
            .confirmationDialog("Merge \(selected.count) selected parents?", isPresented: $confirming, titleVisibility: .visible) {
                Button("Merge on Studio") { model.mergeOnHost(name: trimmed, parentIDs: selected) }
            } message: {
                Text("Studio keeps the originals and reviews the new brain’s resource needs. Credentials and active grants aren’t copied.")
            }
            .confirmationDialog("Stop this incomplete merge?", isPresented: $confirmingStop) {
                Button("Stop merge", role: .destructive) {
                    if let stopTarget { model.refreshMergeOperations(id: stopTarget.id, command: "cancel") }
                }
            } message: { Text("Studio keeps all parent brains.") }
        }
    }
}

private struct MobileBuildView: View {
    @EnvironmentObject private var model: CompanionViewModel
    @Environment(\.dismiss) private var dismiss
    @State private var name = ""
    @State private var architecture = "ultra"
    @State private var miniBpw = "0.30"
    @State private var personalized = true
    @State private var choosingMaterials = false

    var body: some View {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        NavigationStack {
            Form {
                TextField("Brain name", text: $name)
                Picker("Architecture", selection: $architecture) {
                    Text("Mini · LittleBit").tag("mini")
                    Text("Basic · plain ternary").tag("basic")
                    Text("Standard · adaptive connections").tag("standard")
                    Text("Ultra · expanded neural architecture").tag("ultra")
                }
                if architecture == "mini" {
                    Picker("Bits per weight", selection: $miniBpw) {
                        ForEach(["0.10", "0.30", "0.55"], id: \.self) { value in Text("\(value) BPW").tag(value) }
                    }
                }
                Toggle("Personalized", isOn: $personalized)
                Section("Initial learning") {
                    Button("Add files to this Build") { choosingMaterials = true }
                        .disabled(model.isBuildingOnHost || model.isPreparingBuildFiles)
                    ForEach(model.buildMaterials) { material in
                        HStack {
                            Text(verbatim: material.name)
                            Spacer()
                            Button { model.removeBuildMaterial(material) } label: { Image(systemName: "xmark.circle") }
                                .buttonStyle(.borderless).accessibilityLabel("Remove Build file")
                                .disabled(model.isBuildingOnHost || model.isPreparingBuildFiles)
                        }
                    }
                    if model.isPreparingBuildFiles { ProgressView("Preparing Build files…") }
                }
                Text("Studio builds and sizes the brain on its host, using its standard starter material and any enabled personalization.")
                    .font(.footnote).foregroundStyle(.secondary)
                Button("Build on Studio") {
                    model.buildOnHost(name: trimmed, architecture: architecture, miniBpw: architecture == "mini" ? miniBpw : nil,
                        personalized: personalized)
                }.disabled(trimmed.isEmpty || trimmed.utf16.count > 120 || model.isBuildingOnHost || model.isPreparingBuildFiles)
                if model.isBuildingOnHost { ProgressView("Building on Studio…") }
                if let error = model.buildError { Text(verbatim: error) }
            }
            .navigationTitle("New brain")
            .onAppear { model.refreshBuildMaterials() }
            .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } } }
            .fileImporter(isPresented: $choosingMaterials, allowedContentTypes: [.item], allowsMultipleSelection: true) { result in
                if case .success(let files) = result { model.stageBuildMaterials(files) }
            }
        }
    }
}

private struct MobileInstanceControls: View {
    @EnvironmentObject private var model: CompanionViewModel
    @State private var confirmUnload = false
    @State private var confirmExport = false

    var body: some View {
        NavigationStack {
            List {
                if let state = model.instanceState {
                    LabeledContent("Host state", value: state.phase.capitalized)
                    if let minimum = state.minimumContextTokens {
                        LabeledContent("Minimum context", value: "\(minimum.formatted()) tokens")
                    }
                    if let status = state.status { Text(verbatim: status) }
                    if state.canResume { Text("A saved reply is available to resume.") }
                    ForEach(state.reconnect.indices, id: \.self) { index in
                        let item = state.reconnect[index]
                        VStack(alignment: .leading) { Text(verbatim: item.label); Text(verbatim: item.reason).font(.caption) }
                    }
                    if let operation = state.operation {
                        Button(operation.capitalized) {
                            if operation == "unload" { confirmUnload = true } else { model.operateInstance(operation) }
                        }
                        .disabled(model.isChatting || model.isLearning || model.isCheckingInstance)
                    }
                }
                NavigationLink("RAM & context") { MobileResourceSettingsView(brainID: model.selectedBrainID) }
                NavigationLink("Accelerators") { MobileAcceleratorSettingsView(brainID: model.selectedBrainID) }
                NavigationLink("Brain settings") { MobileBrainSettingsView(brainID: model.selectedBrainID) }
                NavigationLink("Plugins and tool permissions") { MobileAccessControlsView(brainID: model.selectedBrainID) }
                NavigationLink("Generated media") { MobileGeneratedGalleryView(brainID: model.selectedBrainID) }
                NavigationLink("Recovery Points") { MobileRecoveryPointsView() }
                NavigationLink("Training & Evolution") { MobileEvolutionView(brainID: model.selectedBrainID) }
                NavigationLink("Agents & native forks") { MobileAgentsView(brainID: model.selectedBrainID) }
                Toggle("Include raw chat history, action arguments and outputs", isOn: $model.includeRawHistory)
                    .disabled(model.isCopyingArchive || confirmExport)
                Button("Export backup…") { confirmExport = true }
                    .disabled(model.isCopyingArchive || model.isChatting || model.isLearning)
                if let backup = model.exportedArchive, backup.brainID == model.selectedBrainID {
                    ShareLink(item: backup.fileURL) { Label("Save or share backup", systemImage: "square.and.arrow.up") }
                }
                if model.isCopyingArchive { ProgressView("Working on backup…") }
                if model.isCheckingInstance { ProgressView() }
            }
            .navigationTitle("Brain controls")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Close") { model.showingInstanceControls = false } }
                ToolbarItem(placement: .primaryAction) { Button("Refresh", action: model.inspectInstance).disabled(model.isCheckingInstance) }
            }
            .confirmationDialog("Unload this brain on Studio?", isPresented: $confirmUnload) {
                Button("Unload", role: .destructive) { model.operateInstance("unload") }
            } message: {
                Text("The host waits for a safe boundary and keeps saved work.")
            }
            .confirmationDialog("Export private saved content?", isPresented: $confirmExport, presenting: model.includeRawHistory) { include in
                Button("Current backup") { model.exportBackup(.init(mode: .current, includeRawHistory: include)) }
                Button("Original backup") { model.exportBackup(.init(mode: .origin, includeRawHistory: include)) }
                Button("Private archive with Recovery Points") { model.exportBackup(.init(mode: .privateArchive, includeRawHistory: include)) }
            } message: { include in
                let history = include ? "Includes raw chat history, action arguments and outputs."
                    : "Excludes raw chat history, action arguments and outputs, including recovery copies."
                Text("\(history) The backup keeps learned memory and may contain private data. The original stays unchanged.")
            }
        }
    }
}

private struct MobileAgentsView: View {
    private struct Review {
        let title: String
        let detail: String
        let intent: MobileAgentIntent
        let stopping: Bool
    }

    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    @State private var childID = ""
    @State private var message = ""
    @State private var forkName = ""
    @State private var consumedForkReviewID: String?
    @State private var draftRequest: (childID: String, text: String, requestID: String)?
    @State private var review: Review?
    @State private var confirming = false

    private var text: String { message.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var busy: Bool { model.isCheckingAgents }

    var body: some View {
        Form {
            Section {
                Text("Queue a task on an existing native fork, or review a separate learned-state merge into this brain. Creating a saved fork does not load it or start a task. Helper starts and tool approvals stay in Studio.")
                    .font(.caption).foregroundStyle(.secondary)
                Button("Refresh agent status") { model.refreshAgents(brainID: brainID) }.disabled(busy)
                if busy { ProgressView("Contacting Studio…") }
                if let status = model.agentStatus { Text(verbatim: status).foregroundStyle(.secondary) }
            }
            if let agents = model.agents, agents.brainId == brainID {
                Section("Native forks") {
                    if agents.native.isEmpty { Text("No native forks for this brain.").foregroundStyle(.secondary) }
                    ForEach(agents.native) { fork in
                        LabeledContent(fork.name, value: fork.state.capitalized)
                        if agents.canReviewMerge == true && !agents.jobs.contains(where: {
                            $0.childId == fork.id && $0.kind == "merge" && ["queued", "previewing", "applying", "interrupted"].contains($0.state)
                        }) {
                            Button("Review merge for \(fork.name)") {
                                model.reviewAgentMerge(brainID: brainID, childID: fork.id) { proposal in
                                    review = Review(title: "Queue learned-state merge",
                                        detail: "Merge from “\(proposal.sourceName)” into “\(proposal.targetName)” on Studio?\n\n\(proposal.scope)\nThe fork is kept; weights are not averaged. Stop is unavailable once applying starts.",
                                        intent: .confirmMerge(reviewID: proposal.id, childID: proposal.childId), stopping: false)
                                    confirming = true
                                }
                            }.disabled(busy)
                        }
                    }
                    if let forkReview = agents.forkReview, forkReview.id != consumedForkReviewID {
                        let name = forkName.trimmingCharacters(in: .whitespacesAndNewlines)
                        TextField("Native fork name", text: $forkName).disabled(busy)
                        Button("Review & create fork") {
                            let source = model.selectedBrain?.name ?? brainID
                            review = Review(title: "Create saved fork",
                                detail: "Create “\(name)” from “\(source)” on Studio? The new fork will not load or start a task.",
                                intent: .createFork(reviewID: forkReview.id, name: name), stopping: false)
                            confirming = true
                        }
                        .disabled(busy || name.isEmpty || name.utf16.count > 120 ||
                            name.unicodeScalars.contains(where: { $0.value < 32 || $0.value == 127 }))
                    }
                    if agents.canMessage && !agents.native.isEmpty {
                        Picker("Native fork for task", selection: $childID) {
                            Text("Choose a native fork").tag("")
                            ForEach(agents.native) { fork in Text(verbatim: fork.name).tag(fork.id) }
                        }.disabled(busy)
                        TextField("Fork task instructions", text: $message, axis: .vertical).lineLimit(2...6).disabled(busy)
                        Button("Review & queue task") {
                            if let fork = agents.native.first(where: { $0.id == childID }) { reviewMessage(for: fork) }
                        }
                        .disabled(busy || !agents.native.contains(where: { $0.id == childID }) ||
                            text.isEmpty || text.contains("\0") || text.utf8.count > 4096)
                    } else if !agents.native.isEmpty {
                        Text("Fork tasks are disabled for this brain on Studio.").foregroundStyle(.secondary)
                    }
                }
                Section("Recent native jobs") {
                    if agents.jobs.isEmpty { Text("No saved native jobs.").foregroundStyle(.secondary) }
                    ForEach(agents.jobs) { job in
                        let name = agents.native.first(where: { $0.id == job.childId })?.name ?? job.childId
                        VStack(alignment: .leading, spacing: 4) {
                            Text("\(job.label) · \(name) · \(job.state.capitalized)")
                            Text("\(job.updatedAt) · \(job.id.prefix(8))").font(.caption).foregroundStyle(.secondary)
                            if job.canStop {
                                let merging = job.kind == "merge"
                                let title = merging ? "Stop merge" : "Stop task"
                                Button(title, role: .destructive) {
                                    review = Review(title: title, detail: "\(title) \(job.id.prefix(8)) for “\(name)” on Studio?",
                                        intent: merging ? .stopMerge(jobID: job.id) : .stopMessage(jobID: job.id), stopping: true)
                                    confirming = true
                                }.buttonStyle(.borderless).disabled(busy)
                            }
                        }
                    }
                }
                Section("Recent external helpers") {
                    if agents.helpers.isEmpty { Text("No saved helpers.").foregroundStyle(.secondary) }
                    ForEach(agents.helpers) { helper in
                        VStack(alignment: .leading, spacing: 4) {
                            Text("\(helper.label) · \(helper.state.capitalized)")
                            Text(verbatim: helper.updatedAt).font(.caption).foregroundStyle(.secondary)
                            if helper.canStop {
                                Button("Stop helper", role: .destructive) {
                                    review = Review(title: "Stop helper", detail: "Stop \(helper.label) on Studio?",
                                        intent: .stopHelper(helperID: helper.id), stopping: true)
                                    confirming = true
                                }.buttonStyle(.borderless).disabled(busy)
                            }
                        }
                    }
                }
            }
        }
        .navigationTitle("Agents & native forks")
        .task { model.refreshAgents(brainID: brainID) }
        .confirmationDialog("Confirm agent action", isPresented: $confirming, titleVisibility: .visible, presenting: review) { action in
            Button(action.title, role: action.stopping ? .destructive : nil) {
                if case let .createFork(reviewID, _) = action.intent { consumedForkReviewID = reviewID }
                model.refreshAgents(brainID: brainID, intent: action.intent) {
                    if case let .message(_, requestID, _) = action.intent, draftRequest?.requestID == requestID {
                        message = ""; draftRequest = nil
                    }
                    if case .createFork = action.intent { forkName = "" }
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: { action in Text(verbatim: action.detail) }
    }

    private func reviewMessage(for fork: MobileNativeFork) {
        if draftRequest?.childID != fork.id || draftRequest?.text != text {
            draftRequest = (fork.id, text, UUID().uuidString)
        }
        guard let draftRequest else { return }
        review = Review(title: "Queue fork task", detail: "Queue a task on “\(fork.name)” on Studio? It can load and run the fork when resources are ready. No merge starts.\n\n\(draftRequest.text)",
            intent: .message(childID: draftRequest.childID, requestID: draftRequest.requestID, text: draftRequest.text), stopping: false)
        confirming = true
    }
}

private struct MobileEvolutionView: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    @State private var mode = MobileEvolutionMode.nap
    @State private var objective = ""
    @State private var example = ""
    @State private var pending: MobileEvolutionIntent?
    @State private var confirming = false

    private var busy: Bool { model.isCheckingEvolution }
    private var hostWorkActive: Bool { model.isChatting || model.isLearning || model.queuedCount > 0 }
    private var cleanedObjective: String { objective.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var cleanedExample: String { example.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var canStart: Bool {
        !busy && !hostWorkActive && (mode == .nap || !cleanedObjective.isEmpty && cleanedObjective.utf8.count <= 512 &&
            (mode != .train || !cleanedExample.isEmpty && cleanedExample.utf8.count <= 16_384))
    }

    var body: some View {
        Form {
            Section("Start an isolated run") {
                Picker("Method", selection: $mode) {
                    ForEach(MobileEvolutionMode.allCases) { item in Text(item.label).tag(item) }
                }
                if mode != .nap { TextField("Objective", text: $objective) }
                if mode == .train { TextField("Training text", text: $example, axis: .vertical).lineLimit(3...8) }
                Button("Review \(mode.label)") {
                    pending = .start(mode, objective: cleanedObjective, text: cleanedExample)
                    confirming = true
                }.disabled(!canStart)
                Text("Load the brain on Studio first. Runs use its existing permissions and evaluation data; they do not install automatically.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Saved runs") {
                if model.evolutionRuns.isEmpty && !busy { Text("No saved Training & Evolution runs.").foregroundStyle(.secondary) }
                ForEach(model.evolutionRuns) { run in
                    VStack(alignment: .leading, spacing: 6) {
                        Text("\(run.title) · \(run.stateLabel)").font(.headline)
                        Text("\(run.createdAt) · \(run.runId.prefix(8))").font(.caption).foregroundStyle(.secondary)
                        if let passed = run.evaluationPassed {
                            Text(passed ? "Protected evaluation passed" : "Protected evaluation did not pass").font(.caption)
                        }
                        ForEach(run.actions, id: \.self) { action in
                            Button(action.label, role: action == .install ? nil : .destructive) {
                                pending = .control(action, run)
                                confirming = true
                            }.buttonStyle(.borderless).disabled(busy || (action != .stop && hostWorkActive))
                        }
                    }.padding(.vertical, 3)
                }
                Button("Refresh saved runs") { model.refreshEvolution(brainID: brainID) }.disabled(busy)
                if busy { ProgressView("Contacting Studio…") }
                if let status = model.evolutionStatus { Text(verbatim: status).foregroundStyle(.secondary) }
            }
        }
        .navigationTitle("Training & Evolution")
        .task { model.refreshEvolution(brainID: brainID) }
        .confirmationDialog("Confirm on Studio", isPresented: $confirming, titleVisibility: .visible, presenting: pending) { intent in
            Button(confirmLabel(intent), role: destructive(intent) ? .destructive : nil) {
                model.refreshEvolution(brainID: brainID, intent: intent)
            }
            Button("Cancel", role: .cancel) {}
        } message: { intent in
            Text(confirmationMessage(intent))
        }
    }

    private func confirmLabel(_ intent: MobileEvolutionIntent) -> String {
        switch intent { case let .start(mode, _, _): "Start \(mode.label) on Studio"; case let .control(action, _): action.label }
    }

    private func destructive(_ intent: MobileEvolutionIntent) -> Bool {
        if case let .control(action, _) = intent { return action != .install }
        return false
    }

    private func confirmationMessage(_ intent: MobileEvolutionIntent) -> String {
        switch intent {
        case .start(.nap, _, _): return "Run Nap using the current brain and previously registered evaluation data. Nothing is installed by this step."
        case let .start(mode, objective, _):
            return "\(mode.label) for “\(objective)” in an isolated candidate. Nothing is installed by this step."
        case let .control(action, run):
            let target = "\(run.title) run \(run.runId.prefix(8))."
            switch action {
            case .stop: return "Stop the exact \(target)"
            case .install: return "Apply the exact candidate from \(target) Studio requires protected evaluation to pass before installation."
            case .rollback: return "Restore the verified state before installation of \(target)"
            }
        }
    }
}

private struct MobileResourceSettingsView: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    @State private var mode = "auto"
    @State private var percentage = "30"
    @State private var context = ""
    @State private var ramAutoIncrease = false
    @State private var pending: PendingChange?
    @State private var confirming = false

    private struct PendingChange {
        let reviewID: UUID
        let brainName: String
        let mode: String
        let share: Int
        let tokens: Int
        let autoIncrease: Bool

        var summary: String {
            let ram = mode == "auto" ? "Auto" : "Manual, \(share)% of safe RAM"
            let limit = autoIncrease ? "Studio may raise this brain’s RAM budget within measured limits."
                : "Studio will no longer automatically raise this brain’s RAM budget."
            return "\(brainName)\nSystem RAM: \(ram)\nActive context: \(tokens.formatted()) tokens\nAuto-increase RAM: \(autoIncrease ? "On" : "Off")\n\n\(limit) Resource pauses still apply."
        }
    }

    var body: some View {
        Form {
            if let saved = model.resources, model.selectedBrainID == brainID {
                let reviewID = model.resourcesReviewID
                Picker("System RAM", selection: $mode) { Text("Auto").tag("auto"); Text("Manual").tag("manual") }
                if mode == "manual" {
                    TextField("Share of safe RAM (30–100%)", text: $percentage).keyboardType(.numberPad)
                }
                if saved.ramAutoIncrease != nil { Toggle("Auto-increase RAM", isOn: $ramAutoIncrease) }
                TextField("Active context tokens", text: $context).keyboardType(.numberPad)
                Text("Current minimum: \(saved.minimumContextTokens.formatted()) tokens").font(.caption)
                let selectedMode = mode
                let selectedAutoIncrease = ramAutoIncrease
                let share = selectedMode == "auto" ? 0 : Int(percentage)
                let tokens = Int(context)
                let changed = saved.ramAutoIncrease.map { $0 != selectedAutoIncrease } ?? false
                Button(changed ? "Review change" : "Apply on Studio") {
                    guard let share, let tokens else { return }
                    if changed {
                        pending = PendingChange(reviewID: reviewID, brainName: model.selectedBrainName, mode: selectedMode,
                            share: share, tokens: tokens, autoIncrease: selectedAutoIncrease)
                        confirming = true
                    } else {
                        model.refreshResources(brainID: brainID, reviewedID: reviewID, mode: selectedMode, percent: share, context: tokens)
                    }
                }
                .disabled(model.isReviewingResources || (mode == "manual" && !(30...100).contains(share ?? 0)) || (tokens ?? 0) < saved.minimumContextTokens)
                if let storage = saved.storage {
                    MobileStorageBudgetEditor(brainID: brainID, reviewID: reviewID, reviewed: storage, canRequestSpillDrives: saved.canRequestSpillDrives)
                } else if saved.canRequestSpillDrives {
                    Section("Storage budget") { MobileSpillDriveRequestButton(brainID: brainID, reviewID: reviewID) }
                }
            }
            if model.isRequestingSpillDrives { ProgressView("Waiting for approval and folder selection in Studio…") }
            else if model.isReviewingResources { ProgressView() }
            if let error = model.resourcesError { Text(verbatim: error).foregroundStyle(.secondary) }
        }
        .navigationTitle(model.resources.map { $0.storage != nil || $0.canRequestSpillDrives } == true ? "Resources" : "RAM & context")
        .task { loadDraft(); model.refreshResources(brainID: brainID) }
        .onChange(of: model.resources) { _ in loadDraft() }
        .onChange(of: model.selectedBrainID) { _ in confirming = false; pending = nil }
        .toolbar { Button("Refresh") { model.refreshResources(brainID: brainID) }.disabled(model.isReviewingResources) }
        .confirmationDialog("Apply these settings on Studio?", isPresented: $confirming, titleVisibility: .visible, presenting: pending) { change in
            Button("Apply on Studio") {
                model.refreshResources(brainID: brainID, reviewedID: change.reviewID, mode: change.mode, percent: change.share,
                    context: change.tokens, confirmedRamAutoIncrease: change.autoIncrease)
                pending = nil
            }
            Button("Cancel", role: .cancel) { pending = nil }
        } message: { change in
            Text(verbatim: change.summary)
        }
    }

    private func loadDraft() {
        guard model.selectedBrainID == brainID, let current = model.resources else { return }
        mode = current.mode
        percentage = String(max(30, current.percent))
        context = String(current.contextTokens)
        ramAutoIncrease = current.ramAutoIncrease ?? false
    }
}

private struct MobileStorageBudgetEditor: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    let reviewID: UUID
    let reviewed: MobileStorageBudget
    let canRequestSpillDrives: Bool
    @State private var mode: MobileStorageBudget.Mode
    @State private var amount: String
    @State private var automaticIncrease: Bool
    @State private var spillEnabled: Bool
    @State private var pending: PendingChange?
    @State private var confirming = false

    private struct PendingChange {
        let reviewID: UUID
        let brainName: String
        let budget: MobileStorageBudget

        var summary: String {
            let amount = "\(budget.gigabyteInput()) GB (\(budget.bytes.formatted()) bytes)"
            let mode = budget.mode == .manual ? "Manual: \(amount)" : "Auto; currently reviewed: \(amount). Studio may remeasure when applying."
            let increase = budget.automaticIncrease.map { "\nAutomatic storage increases: \($0 ? "On" : "Off")" } ?? ""
            let spill = budget.spillEnabled.map { "\nUse existing spill storage: \($0 ? "On" : "Off")" } ?? ""
            let scope = budget.spillEnabled == nil ? "RAM, context, and storage locations are unchanged."
                : "Existing drive grants, RAM, and context are unchanged."
            return "\(brainName)\nStorage budget: \(mode)\(spill)\(increase)\n\n\(scope)"
        }
    }

    init(brainID: String, reviewID: UUID, reviewed: MobileStorageBudget, canRequestSpillDrives: Bool) {
        self.brainID = brainID
        self.reviewID = reviewID
        self.reviewed = reviewed
        self.canRequestSpillDrives = canRequestSpillDrives
        _mode = State(initialValue: reviewed.mode)
        _amount = State(initialValue: reviewed.gigabyteInput())
        _spillEnabled = State(initialValue: reviewed.spillEnabled ?? false)
        _automaticIncrease = State(initialValue: reviewed.spillEnabled != false && reviewed.automaticIncrease == true)
    }

    private var draft: MobileStorageBudget? {
        guard let bytes = mode == .auto ? reviewed.bytes : MobileStorageBudget.bytes(fromGigabytes: amount) else { return nil }
        return reviewed.edited(mode: mode, bytes: bytes, automaticIncrease: automaticIncrease, spillEnabled: spillEnabled)
    }

    private var canApply: Bool {
        model.selectedBrainID == brainID && model.resourcesReviewID == reviewID &&
        !model.isReviewingResources && !model.isChatting && !model.isLearning
    }

    var body: some View {
        Section("Storage budget") {
            if reviewed.spillEnabled != nil {
                Toggle("Use existing spill storage", isOn: Binding(get: { spillEnabled }, set: { enabled in
                    spillEnabled = enabled
                    if !enabled { automaticIncrease = false }
                }))
                Text("This only uses drives already granted in Studio. Turning spill off also turns off automatic storage increases.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Picker("Studio storage", selection: $mode) {
                Text("Auto").tag(MobileStorageBudget.Mode.auto)
                Text("Manual").tag(MobileStorageBudget.Mode.manual)
            }
            if mode == .manual {
                TextField("Budget in decimal GB", text: $amount).keyboardType(.decimalPad)
                Text("Enter a positive decimal GB amount. 1 GB = 1,000,000,000 bytes.")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                Text("Currently reviewed: \(reviewed.gigabyteInput()) GB").font(.caption).foregroundStyle(.secondary)
            }
            if reviewed.automaticIncrease != nil {
                Toggle("Allow automatic storage increases", isOn: $automaticIncrease)
                    .disabled(reviewed.spillEnabled != nil && !spillEnabled)
            }
            Button("Review storage change") {
                guard let draft else { return }
                pending = PendingChange(reviewID: reviewID, brainName: model.selectedBrainName, budget: draft)
                confirming = true
            }.disabled(!canApply || draft == nil || draft == reviewed)
            if canRequestSpillDrives { MobileSpillDriveRequestButton(brainID: brainID, reviewID: reviewID) }
        }
        .onChange(of: reviewID) { _ in confirming = false; pending = nil }
        .onChange(of: reviewed) { value in
            mode = value.mode
            amount = value.gigabyteInput()
            spillEnabled = value.spillEnabled ?? false
            automaticIncrease = value.spillEnabled != false && value.automaticIncrease == true
        }
        .confirmationDialog("Apply this storage budget on Studio?", isPresented: $confirming, titleVisibility: .visible, presenting: pending) { change in
            Button("Apply on Studio") {
                guard canApply else { return }
                pending = nil
                model.refreshResources(brainID: brainID, reviewedID: change.reviewID, storage: change.budget)
            }
            Button("Cancel", role: .cancel) { pending = nil }
        } message: { change in
            Text(verbatim: change.summary)
        }
    }
}

private struct MobileSpillDriveRequestButton: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    let reviewID: UUID
    @State private var pending: Review?
    @State private var folderPage: MobileHostFolderPage?
    @State private var selectedFolders: [String: MobileHostFolderReview] = [:]
    @State private var hostPath = ""
    @State private var browsing = false
    @State private var folderError: String?

    private struct Review: Identifiable {
        let id: UUID
        let brainName: String
    }

    private var canRequest: Bool {
        model.selectedBrainID == brainID && model.resourcesReviewID == reviewID && model.resources?.canRequestSpillDrives == true &&
        !model.isReviewingResources && !model.isChatting && !model.isLearning
    }

    var body: some View {
        Button("Add host spill folders") {
            selectedFolders = [:]; folderPage = nil; hostPath = ""; folderError = nil
            pending = Review(id: reviewID, brainName: model.selectedBrainName)
        }
            .disabled(!canRequest)
            .onChange(of: reviewID) { _ in pending = nil }
            .sheet(item: $pending) { review in
                NavigationStack {
                    Form {
                        Text(verbatim: review.brainName)
                        Text("Choose folders on the Studio host while this brain is unloaded. This does not enable spill or change RAM and context.")
                        Section("Host folder") {
                            TextField("Absolute host path", text: $hostPath).textInputAutocapitalization(.never).autocorrectionDisabled()
                            Button("Browse") { Task { await browse(hostPath) } }.disabled(browsing)
                            if let page = folderPage {
                                Text(verbatim: page.path).font(.footnote).textSelection(.enabled)
                                if let parent = page.parent { Button("Parent folder") { Task { await browse(parent) } } }
                                ForEach(page.entries) { entry in
                                    Button(entry.name) { Task { await browse(entry.path) } }
                                }
                                if let offset = page.nextOffset { Button("More folders") { Task { await browse(page.path, offset: offset) } } }
                                Button("Select this folder") {
                                    selectedFolders[page.path] = MobileHostFolderReview(reviewID: page.review.id,
                                        pathSha256: page.review.pathSha256, path: page.path)
                                }.disabled(browsing)
                            }
                            if browsing { ProgressView() }
                            if let folderError { Text(verbatim: folderError).foregroundStyle(.red) }
                        }
                        if !selectedFolders.isEmpty {
                            Section("Selected folders") {
                                ForEach(selectedFolders.keys.sorted(), id: \.self) { path in
                                    HStack {
                                        Text(verbatim: path).font(.footnote).textSelection(.enabled)
                                        Spacer()
                                        Button("Remove", role: .destructive) { selectedFolders.removeValue(forKey: path) }
                                    }
                                }
                            }
                        }
                    }
                    .navigationTitle("Add spill folders")
                    .navigationBarTitleDisplayMode(.inline)
                    .task { await browse(nil) }
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) { Button("Cancel") { pending = nil } }
                        ToolbarItem(placement: .confirmationAction) {
                            Button("Authorize") {
                                guard canRequest else { return }
                                pending = nil
                                model.refreshResources(brainID: brainID, reviewedID: review.id, requestSpillDrives: true,
                                    spillDirectories: selectedFolders.values.sorted { $0.path < $1.path })
                            }.disabled(!canRequest || selectedFolders.isEmpty || browsing)
                        }
                    }
                }
            }
    }

    @MainActor private func browse(_ path: String?, offset: Int? = nil) async {
        guard canRequest, !browsing, pending?.id == reviewID else { return }
        browsing = true; folderError = nil
        defer { browsing = false }
        do {
            let page = try await model.hostSpillDirectories(brainID: brainID, reviewedID: reviewID, path: path, offset: offset)
            guard canRequest, pending?.id == reviewID else { return }
            folderPage = page; hostPath = page.path
        } catch { folderError = error.localizedDescription }
    }
}

private struct MobileBrainSettingsView: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    @State private var extraCandidates = 16
    @State private var pending: PendingChange?
    @State private var confirming = false

    private struct PendingChange {
        let reviewed: MobileBrainSettings
        let change: MobileBrainSettingChange
    }

    var body: some View {
        Form {
            if let saved = model.brainSettings, saved.brainId == brainID {
                Section {
                    ForEach(MobileBrainToggle.allCases.filter { $0 != .onlineLearning }, id: \.self) { option in
                        let enabled = option.read(saved)
                        Button { review(.toggle(option, !enabled), saved: saved) } label: {
                            LabeledContent(option.label, value: enabled ? "On" : "Off")
                        }
                    }
                    Stepper("Extra Best Work candidates: \(extraCandidates)", value: $extraCandidates, in: 1...16)
                    Button("Review extra candidates") { review(.candidates(extraCandidates), saved: saved) }
                        .disabled(extraCandidates == saved.bestWorkExplorationBranches)
                } footer: { Text("Auto-load changes the saved preference. It does not load this brain now.") }
                .disabled(model.isReviewingBrainSettings || model.isChatting || model.isLearning)
            }
            if model.isReviewingBrainSettings { ProgressView() }
            if let error = model.brainSettingsError { Text(verbatim: error).foregroundStyle(.secondary) }
        }
        .navigationTitle("Brain settings")
        .task { model.reviewBrainSettings(brainID: brainID) }
        .onChange(of: model.brainSettings) { saved in
            if let saved, saved.brainId == brainID { extraCandidates = saved.bestWorkExplorationBranches }
        }
        .toolbar { Button("Refresh") { model.reviewBrainSettings(brainID: brainID) }.disabled(model.isReviewingBrainSettings) }
        .confirmationDialog("Apply brain setting on Studio?", isPresented: $confirming, presenting: pending) { selection in
            Button("Apply change") { model.reviewBrainSettings(brainID: brainID, reviewed: selection.reviewed, change: selection.change) }
        } message: { selection in
            Text(verbatim: selection.change.reviewLabel + " for this brain.")
        }
    }

    private func review(_ change: MobileBrainSettingChange, saved: MobileBrainSettings) {
        pending = PendingChange(reviewed: saved, change: change)
        confirming = true
    }
}

private struct MobileGeneratedGalleryView: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    @State private var preview: URL?

    var body: some View {
        List {
            if let page = model.generatedGallery, page.brainId == brainID {
                if page.artifacts.isEmpty { Text("No saved generated media on this page.") }
                ForEach(page.artifacts) { artifact in
                    VStack(alignment: .leading) {
                        Text(artifact.modality.capitalized)
                        Text(verbatim: "\(artifact.createdAt) · \(ByteCountFormatter.string(fromByteCount: artifact.bytes, countStyle: .file))")
                            .font(.caption).foregroundStyle(.secondary)
                        if artifact.canDownload {
                            Button("Prepare file") { model.reviewGeneratedGallery(brainID: brainID, download: artifact) }
                                .disabled(model.isLoadingGeneratedGallery)
                        } else {
                            Text(artifact.available ? "Use Studio for files over 1 GiB." : "File unavailable on Studio.")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        if let file = model.generatedFile, file.brainID == brainID, file.artifact.id == artifact.id {
                            Button("Open preview") { preview = file.fileURL }.buttonStyle(.borderless)
                            ShareLink(item: file.fileURL) { Label("Save or share file", systemImage: "square.and.arrow.up") }
                                .buttonStyle(.borderless)
                        }
                    }
                    .buttonStyle(.borderless)
                }
                if let cursor = page.nextCursor {
                    Button("Next page") { model.reviewGeneratedGallery(brainID: brainID, cursor: cursor) }.disabled(model.isLoadingGeneratedGallery)
                }
            }
            if model.isLoadingGeneratedGallery { ProgressView() }
            if let error = model.generatedGalleryError { Text(verbatim: error).foregroundStyle(.secondary) }
        }
        .navigationTitle("Generated media")
        .task { model.reviewGeneratedGallery(brainID: brainID) }
        .toolbar { Button("Refresh") { model.reviewGeneratedGallery(brainID: brainID) }.disabled(model.isLoadingGeneratedGallery) }
        .quickLookPreview($preview)
    }
}

private struct MobileAcceleratorSettingsView: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    @State private var deviceID = ""

    var body: some View {
        Form {
            if let saved = model.accelerators, brainID == model.selectedBrainID {
                if saved.devices.isEmpty { Text("Studio did not report any accelerators.") }
                else {
                    Picker("Accelerator", selection: $deviceID) {
                        ForEach(saved.devices) { device in Text(verbatim: device.label).tag(device.id) }
                    }
                    if let device = saved.devices.first(where: { $0.id == deviceID }) {
                        MobileAcceleratorEditor(device: device, brainID: brainID, configSha256: saved.configSha256,
                            allowAutomaticIncrease: saved.allowAutomaticIncrease == true)
                            .id("\(saved.configSha256)/\(device.id)/\(saved.allowAutomaticIncrease == true)")
                    }
                }
                if let projection = saved.regionalProjection {
                    MobileRegionalProjectionEditor(brainID: brainID, configSha256: saved.configSha256,
                        reviewedID: model.acceleratorReviewID, projection: projection, devices: saved.devices)
                }
            }
            if model.isReviewingAccelerators { ProgressView() }
            if let error = model.acceleratorError { Text(verbatim: error).foregroundStyle(.secondary) }
        }
        .navigationTitle("Accelerators")
        .task { chooseDevice(); model.refreshAccelerators(brainID: brainID) }
        .onChange(of: model.accelerators?.devices.map(\.id)) { _ in chooseDevice() }
        .toolbar {
            Button("Refresh") { model.refreshAccelerators(brainID: brainID) }.disabled(model.isReviewingAccelerators)
        }
    }

    private func chooseDevice() {
        let devices = model.accelerators?.devices ?? []
        if !devices.contains(where: { $0.id == deviceID }) { deviceID = devices.first?.id ?? "" }
    }
}

private struct MobileAcceleratorEditor: View {
    @EnvironmentObject private var model: CompanionViewModel
    let device: MobileAcceleratorDevice
    let brainID: String
    let configSha256: String
    let allowAutomaticIncrease: Bool
    @State private var draft: MobileAcceleratorAllocation
    @State private var percent: String
    @State private var confirming = false

    init(device: MobileAcceleratorDevice, brainID: String, configSha256: String, allowAutomaticIncrease: Bool) {
        self.device = device
        self.brainID = brainID
        self.configSha256 = configSha256
        self.allowAutomaticIncrease = allowAutomaticIncrease
        var allocation = device.allocation
        if !allowAutomaticIncrease { allocation.autoIncrease = false }
        _draft = State(initialValue: allocation)
        _percent = State(initialValue: Int(exactly: device.allocation.percent).map(String.init) ?? String(device.allocation.percent))
    }

    var body: some View {
        Section("Studio allocation") {
            Text(verbatim: "\(device.kind.uppercased()) · \(device.backend)\(device.unifiedMemory == true ? " · Unified memory" : "")")
                .font(.caption).foregroundStyle(.secondary)
            if let available = device.availableBytes, let total = device.totalBytes {
                Text("\(ByteCountFormatter.string(fromByteCount: available, countStyle: .memory)) available of \(ByteCountFormatter.string(fromByteCount: total, countStyle: .memory))")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if let reason = device.unavailableReason { Text(verbatim: reason).font(.caption) }
            Toggle("Enabled", isOn: $draft.enabled)
            Picker("Allocation", selection: $draft.mode) { Text("Auto").tag("auto"); Text("Manual").tag("manual") }
            TextField("Memory share (1–100%)", text: $percent).keyboardType(.numberPad)
            if allowAutomaticIncrease { Toggle("Allow automatic increases", isOn: $draft.autoIncrease) }
            Button("Review change") { confirming = true }
                .disabled(model.isReviewingAccelerators || model.isChatting || model.isLearning || !(1...100).contains(Int(percent) ?? 0))
        }
        .confirmationDialog("Apply accelerator allocation on Studio?", isPresented: $confirming, titleVisibility: .visible) {
            Button("Apply on Studio") {
                guard let share = Int(percent), (1...100).contains(share) else { return }
                var allocation = draft
                allocation.percent = Double(share)
                model.refreshAccelerators(brainID: brainID, reviewedHash: configSha256, allocation: allocation)
            }
        } message: {
            Text(verbatim: "\(device.label) · \(draft.enabled ? "Enabled" : "Disabled") · \(draft.mode.capitalized) \(percent)% · Automatic increases \(draft.autoIncrease ? "on" : "off")")
        }
    }
}

private struct MobileRegionalProjectionEditor: View {
    @EnvironmentObject private var model: CompanionViewModel
    let brainID: String
    let configSha256: String
    let reviewedID: UUID
    let projection: MobileRegionalProjectionSettings
    let devices: [MobileAcceleratorDevice]
    @State private var draft: MobileRegionalProjectionDraft
    @State private var pending: PendingChange?

    private struct PendingChange: Identifiable {
        let id = UUID()
        let reviewedID: UUID
        let configSha256: String
        let brainName: String
        let change: MobileRegionalProjectionChange
        let fixedDevices: [String]?
        let regionIds: [String]
        let targets: [String: String]
    }

    init(brainID: String, configSha256: String, reviewedID: UUID, projection: MobileRegionalProjectionSettings,
         devices: [MobileAcceleratorDevice]) {
        self.brainID = brainID
        self.configSha256 = configSha256
        self.reviewedID = reviewedID
        self.projection = projection
        self.devices = devices
        _draft = State(initialValue: MobileRegionalProjectionDraft(projection))
    }

    private var hasTargets: Bool { !projection.regionIds.isEmpty && !draft.deviceIds.isEmpty }
    private var canApply: Bool {
        model.selectedBrainID == brainID && model.acceleratorReviewID == reviewedID &&
        !model.isReviewingAccelerators && !model.isChatting && !model.isLearning
    }

    var body: some View {
        Section("Mini regional projections") {
            if let candidates = projection.candidateDeviceIds {
                ForEach(candidates, id: \.self) { id in
                    Toggle(isOn: Binding(get: { draft.deviceIds.contains(id) }, set: { draft.setDevice(id, selected: $0) })) {
                        Text(verbatim: deviceName(id))
                    }
                }
                if !draft.enabled && draft.deviceIds.count > 1 {
                    Text("Turn on the regional restriction to use multiple devices, or keep at most one.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            Toggle("Restrict accelerator projection by region", isOn: $draft.enabled)
                .disabled(!hasTargets && !projection.enabled && !draft.enabled)
            if !hasTargets {
                Text(projection.candidateDeviceIds?.isEmpty == false ? "Choose a fixed device to assign regions."
                    : "Studio has no eligible fixed devices or regions to assign.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if draft.enabled && hasTargets {
                ForEach(projection.regionIds, id: \.self) { regionId in
                    Picker(selection: target(for: regionId)) {
                        Text("CPU").tag("")
                        ForEach(draft.deviceIds, id: \.self) { id in Text(verbatim: deviceName(id)).tag(id) }
                    } label: { Text(verbatim: regionId) }
                }
                if projection.candidateDeviceIds != nil {
                    Text("Assign at least one original region to each selected device.").font(.caption).foregroundStyle(.secondary)
                } else if projection.deviceIds.count > 1 {
                    Text("Assign at least one original region to each enabled CUDA device.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            Text("Unload the brain before applying. These preferences take effect on the next cold load if the selected devices qualify. Unassigned regions stay on CPU when the restriction is on.")
                .font(.caption).foregroundStyle(.secondary)
            let change = draft.change
            Button("Review regional changes") {
                pending = PendingChange(reviewedID: reviewedID, configSha256: configSha256, brainName: model.selectedBrainName,
                    change: change, fixedDevices: change.deviceIds?.map(deviceName), regionIds: projection.regionIds,
                    targets: Dictionary(uniqueKeysWithValues: change.routes.map { ($0.regionId, deviceName($0.deviceId)) }))
            }
            .disabled(!canApply || !projection.allows(change) || projection.matches(change))
        }
        .disabled(model.isReviewingAccelerators)
        .onChange(of: reviewedID) { _ in pending = nil }
        .onChange(of: projection) { current in
            draft = MobileRegionalProjectionDraft(current)
            pending = nil
        }
        .sheet(item: $pending) { review in
            NavigationStack {
                Form {
                    Section {
                        Text(verbatim: review.brainName)
                        Text(review.change.enabled ? "Regional restriction: On" : "Regional restriction: Off")
                        if !review.change.enabled { Text("Clear all saved regional assignments.") }
                    }
                    if let fixedDevices = review.fixedDevices {
                        Section("Fixed Studio devices after applying") {
                            if fixedDevices.isEmpty { Text("None") }
                            ForEach(fixedDevices, id: \.self) { name in Text(verbatim: name) }
                            Text("Other saved accelerator allocations for this brain will be disabled. RAM and spill settings are unchanged.")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    if review.change.enabled {
                        Section("Original region assignments") {
                            ForEach(review.regionIds, id: \.self) { regionId in
                                VStack(alignment: .leading) {
                                    Text(verbatim: regionId)
                                    Text(verbatim: review.targets[regionId] ?? "CPU").font(.caption).foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                }
                .navigationTitle("Confirm regional projections")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) { Button("Cancel") { pending = nil } }
                    ToolbarItem(placement: .confirmationAction) {
                        Button("Apply on Studio") {
                            guard canApply else { return }
                            pending = nil
                            model.refreshAccelerators(brainID: brainID, reviewedHash: review.configSha256,
                                reviewedID: review.reviewedID, regionalProjection: review.change)
                        }.disabled(!canApply)
                    }
                }
            }
        }
    }

    private func target(for regionId: String) -> Binding<String> {
        Binding(get: { draft.assignments[regionId] ?? "" }, set: { draft.assign(regionId, to: $0) })
    }

    private func deviceName(_ id: String) -> String {
        guard let label = devices.first(where: { $0.id == id })?.label, !label.isEmpty, label != id else { return id }
        return "\(label) · \(id)"
    }
}

private struct MobileRecoveryPointsView: View {
    @EnvironmentObject private var model: CompanionViewModel
    @State private var label = ""
    @State private var selected: MobileRecoveryPoint?
    @State private var confirming = false

    private var operationsDisabled: Bool {
        model.isOperatingRecovery || model.isChatting || model.isLearning || model.queuedCount > 0 || !model.draftTaskFiles.isEmpty
    }

    var body: some View {
        List {
            Section("Saved points") {
                if let points = model.recoveryPoints {
                    if points.points.isEmpty { Text("No Recovery Points yet.") }
                    ForEach(points.points) { point in
                        Button { selected = point; confirming = true } label: {
                            VStack(alignment: .leading) {
                                Text(verbatim: point.label)
                                Text(verbatim: point.createdAt).font(.caption).foregroundStyle(.secondary)
                            }
                        }.disabled(operationsDisabled)
                    }
                }
            }
            Section("Create") {
                TextField("Label (optional)", text: $label)
                Button("Create Recovery Point") { model.refreshRecoveryPoints(label: label) }
                    .disabled(operationsDisabled || label.count > 120)
            }
            if model.isOperatingRecovery { ProgressView() }
            if let error = model.recoveryError { Text(verbatim: error).foregroundStyle(.secondary) }
        }
        .navigationTitle("Recovery Points")
        .task { model.refreshRecoveryPoints() }
        .confirmationDialog("Restore this Recovery Point on Studio?", isPresented: $confirming, titleVisibility: .visible) {
            Button("Restore", role: .destructive) {
                if let selected { model.refreshRecoveryPoints(restoring: selected) }
            }
        } message: {
            Text("This replaces the current saved state with the selected point. The brain stays unloaded.")
        }
    }
}

private struct MobileQuestionsView: View {
    @EnvironmentObject private var model: CompanionViewModel

    var body: some View {
        NavigationStack {
            List {
                if model.questionList.isEmpty { Text("No unanswered questions.") }
                ForEach(model.questionList) { question in
                    NavigationLink { MobileQuestionForm(question: question) } label: { Text(verbatim: question.prompt) }
                }
            }
            .navigationTitle("Questions")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close") { model.showingQuestions = false }
                }
            }
        }
    }
}

private struct MobileQuestionForm: View {
    @EnvironmentObject private var model: CompanionViewModel
    let question: MobileQuestion
    @State private var selected: Set<String> = []
    @State private var answer = ""
    @State private var other = false

    var body: some View {
        let writing = question.mode == "text" || other
        let trimmed = answer.trimmingCharacters(in: .whitespacesAndNewlines)
        let valid = writing ? !trimmed.isEmpty : selected.count >= question.minSelections && selected.count <= question.maxSelections
        Form {
            Section {
                Text(verbatim: question.prompt).font(.headline)
                if let detail = question.detail { Text(verbatim: detail) }
            }
            Section {
                if question.allowOther && question.mode != "text" { Toggle("Write another answer", isOn: $other) }
                if writing {
                    TextField("Answer", text: $answer, axis: .vertical)
                        .lineLimit(3...8)
                } else {
                    ForEach(question.options) { option in
                        Button {
                            if selected.contains(option.id) { selected.remove(option.id) }
                            else if question.mode == "single" { selected = [option.id] }
                            else if selected.count < question.maxSelections { selected.insert(option.id) }
                        } label: {
                            HStack {
                                VStack(alignment: .leading) {
                                    Text(verbatim: option.label).foregroundStyle(.primary)
                                    if let description = option.description { Text(verbatim: description).font(.caption).foregroundStyle(.secondary) }
                                }
                                Spacer()
                                Image(systemName: selected.contains(option.id) ? "checkmark.circle.fill" : "circle")
                            }
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
            Button(question.explicitResponseRequired == true ? "Confirm choice" : "Send answer") {
                model.answerQuestion(question, optionIDs: writing ? [] : question.options.map(\.id).filter { selected.contains($0) },
                    text: writing ? trimmed : nil)
            }
            .disabled(!valid || model.isCheckingQuestions)
        }
        .navigationTitle("Answer question")
    }
}

private struct StatusPill: View {
    @EnvironmentObject private var model: CompanionViewModel

    var body: some View {
        Label(model.status, systemImage: model.isChatting ? "waveform.path.ecg" : model.isLearning ? "brain.fill" : "checkmark.circle.fill")
            .font(.caption).lineLimit(2)
            .padding(.horizontal, 12).padding(.vertical, 7)
            .background(.thinMaterial, in: Capsule())
            .shadow(color: .black.opacity(0.08), radius: 8, y: 3)
            .padding(.horizontal, 18)
            .accessibilityIdentifier("runtimeStatus")
    }
}

private struct AdaptiveBackground: View {
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        LinearGradient(
            colors: scheme == .dark
                ? [Color(red: 0.045, green: 0.055, blue: 0.10), Color(red: 0.09, green: 0.06, blue: 0.15)]
                : [Color(red: 0.96, green: 0.97, blue: 1), Color(red: 0.98, green: 0.95, blue: 1)],
            startPoint: .topLeading,
            endPoint: .bottomTrailing
        )
        .ignoresSafeArea()
    }
}
