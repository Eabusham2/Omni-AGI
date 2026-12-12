import Foundation

struct PairedSession: Sendable {
    let endpoint: URL
    let token: String
    let deviceID: String
    let certificateSha256: String?
}

struct BrainSummary: Codable, Hashable, Identifiable, Sendable {
    let id: String
    let name: String
    let readiness: String
    var architectureLabel: String? = nil
    var architectureChoice: String? = nil

    var displayName: String {
        [name, architectureLabel].compactMap { $0 }.joined(separator: " · ")
    }
}

struct GatewayMessage: Codable, Hashable, Identifiable, Sendable {
    let id: String
    let role: String
    let content: String
    let createdAt: String
}

struct DisplayMessage: Identifiable, Equatable, Sendable {
    let id: String
    let role: String
    var content: String
    var pending: Bool
}

struct MessagePage: Sendable {
    let messages: [GatewayMessage]
    let hasOlder: Bool
    let nextBeforeSequence: Int?
}

struct QueuedMessage: Identifiable, Equatable, Sendable {
    let id = UUID()
    let input: String
}

struct MobileTaskFile: Codable, Identifiable, Equatable, Sendable {
    let id: String
    let displayName: String
    let bytes: Int
    let sha256: String
}

enum CapturedTaskMediaKind: Sendable {
    case photo, microphone

    var pathExtension: String { self == .photo ? "jpg" : "m4a" }
    var mimeType: String { self == .photo ? "image/jpeg" : "audio/mp4" }
    var displayName: String { self == .photo ? "Camera photo.jpg" : "Microphone clip.m4a" }
}

struct CompanionCaptureTarget: Equatable {
    let brainID: String
    let sessionRevision: UUID
}

struct MobileBuildMaterial: Codable, Identifiable, Equatable, Sendable {
    let id: String
    let name: String
    let bytes: Int
}

struct SavedTurnResume: Codable, Sendable {
    let turnId: String
    let checkpointId: String
    var executionId: String? = nil
}

struct SavedTurnStudioReview: Equatable, Sendable {
    let id: String
    let fileCount: Int?
    var disclosure: String? = nil
    var page: Int = 1
    var pageCount: Int = 1
    var pageSha256: String? = nil
    var route: String? = nil
    var isConnection: Bool { route == "connection-review" || fileCount == nil && disclosure == nil }
}

enum SavedTurnInspection: Sendable {
    case none
    case ready(SavedTurnResume)
    case studioReview(SavedTurnStudioReview)
}

struct BestWorkBranch: Equatable, Sendable, Identifiable {
    let index: Int
    let state: String
    let text: String?
    var id: Int { index }
}

struct BestWorkProgress: Equatable, Sendable {
    let episodeId: String
    let active: Bool
    let completed: Int
    let total: Int
    let branches: [BestWorkBranch]?
}

struct MobileResourceSettings: Codable, Equatable, Sendable {
    let schemaVersion: Int
    let configSha256: String
    let mode: String
    let percent: Int
    let contextTokens: Int
    let minimumContextTokens: Int
    let ramAutoIncrease: Bool?
    let storage: MobileStorageBudget?
    let canRequestSpillDrives: Bool

    private enum CodingKeys: String, CodingKey {
        case schemaVersion, configSha256, mode, percent, contextTokens, minimumContextTokens, ramAutoIncrease, storage, canRequestSpillDrives
    }

    init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        schemaVersion = try values.decode(Int.self, forKey: .schemaVersion)
        configSha256 = try values.decode(String.self, forKey: .configSha256)
        mode = try values.decode(String.self, forKey: .mode)
        percent = try values.decode(Int.self, forKey: .percent)
        contextTokens = try values.decode(Int.self, forKey: .contextTokens)
        minimumContextTokens = try values.decode(Int.self, forKey: .minimumContextTokens)
        ramAutoIncrease = try? values.decode(Bool.self, forKey: .ramAutoIncrease)
        let budget = try? values.decode(MobileStorageBudget.self, forKey: .storage)
        storage = budget?.valid == true ? budget : nil
        canRequestSpillDrives = (try? values.decode(Bool.self, forKey: .canRequestSpillDrives)) == true
    }

    func updatePayload(mode: String, percent: Int, context: Int, confirmedRamAutoIncrease: Bool? = nil) -> [String: Any] {
        var body: [String: Any] = ["configSha256": configSha256, "mode": mode, "percent": percent, "contextTokens": context]
        if let current = ramAutoIncrease, let changed = confirmedRamAutoIncrease, changed != current {
            body["ramAutoIncrease"] = changed
            body["confirmed"] = true
        }
        return body
    }
}

struct MobileStorageBudget: Codable, Equatable, Sendable {
    enum Mode: String, Codable, Sendable { case auto, manual }
    let mode: Mode
    let bytes: Int
    let automaticIncrease: Bool?
    let spillEnabled: Bool?

    private static let bytesPerGigabyte = 1_000_000_000
    private static let maximumSafeBytes = 9_007_199_254_740_991

    var valid: Bool { (0...Self.maximumSafeBytes).contains(bytes) && (mode == .auto || bytes > 0) }

    init(mode: Mode, bytes: Int, automaticIncrease: Bool?, spillEnabled: Bool? = nil) {
        self.mode = mode
        self.bytes = bytes
        self.automaticIncrease = automaticIncrease
        self.spillEnabled = spillEnabled
    }

    func edited(mode: Mode, bytes: Int, automaticIncrease: Bool, spillEnabled: Bool) -> MobileStorageBudget {
        let spill = self.spillEnabled.map { _ in spillEnabled }
        let increase = self.automaticIncrease.map { _ in spill != false && automaticIncrease }
        return MobileStorageBudget(mode: mode, bytes: bytes, automaticIncrease: increase, spillEnabled: spill)
    }

    static func bytes(fromGigabytes input: String, locale: Locale = .current) -> Int? {
        let separator = locale.decimalSeparator ?? "."
        let number = input.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: separator, with: ".")
        guard number.utf8.count <= 64 else { return nil }
        let parts = number.split(separator: ".", omittingEmptySubsequences: false)
        guard (1...2).contains(parts.count), parts.allSatisfy({ $0.utf8.allSatisfy { (48...57).contains($0) } }),
              let whole = Int(parts[0].isEmpty ? "0" : String(parts[0])), whole <= maximumSafeBytes / bytesPerGigabyte else { return nil }
        let decimalPlaces = parts.count == 2 ? parts[1] : ""
        let exactDigits = decimalPlaces.prefix(9)
        guard decimalPlaces.dropFirst(9).allSatisfy({ $0 == "0" }),
              let fraction = Int(String(exactDigits) + String(repeating: "0", count: 9 - exactDigits.count)) else { return nil }
        let bytes = whole * bytesPerGigabyte + fraction
        return (1...maximumSafeBytes).contains(bytes) ? bytes : nil
    }

    func gigabyteInput(locale: Locale = .current) -> String {
        let whole = bytes / Self.bytesPerGigabyte, remainder = bytes % Self.bytesPerGigabyte
        guard remainder > 0 else { return String(whole) }
        let fraction = String(remainder + Self.bytesPerGigabyte).dropFirst().reversed().drop(while: { $0 == "0" }).reversed()
        return "\(whole)\(locale.decimalSeparator ?? ".")\(String(fraction))"
    }
}

struct MobileBrainSettings: Decodable, Equatable, Sendable {
    let schemaVersion: Int
    let brainId: String
    let configSha256: String
    let onlineLearning: Bool
    let activeMode: Bool
    let bestWorkEnabled: Bool
    let bestWorkExplorationBranches: Int
    let autoLoad: Bool
    let autoLoadRevision: Int
}

enum MobileBrainToggle: String, CaseIterable, Sendable {
    case onlineLearning, activeMode, bestWorkEnabled, autoLoad

    var label: String {
        switch self {
        case .onlineLearning: "Background learning"
        case .activeMode: "Active mode"
        case .bestWorkEnabled: "Best Work"
        case .autoLoad: "Auto-load"
        }
    }

    func read(_ settings: MobileBrainSettings) -> Bool {
        switch self {
        case .onlineLearning: settings.onlineLearning
        case .activeMode: settings.activeMode
        case .bestWorkEnabled: settings.bestWorkEnabled
        case .autoLoad: settings.autoLoad
        }
    }
}

enum MobileBrainSettingChange: Sendable {
    case toggle(MobileBrainToggle, Bool)
    case candidates(Int)

    var reviewLabel: String {
        switch self {
        case .toggle(let option, let enabled): "\(enabled ? "Enable" : "Disable") \(option.label)"
        case .candidates(let count): "Set extra Best Work candidates to \(count)"
        }
    }
}

struct MobileGeneratedArtifact: Decodable, Identifiable, Sendable {
    let id: String
    let modality: String
    let mimeType: String
    let bytes: Int64
    let createdAt: String
    let available: Bool
    let playbackId: String?

    static let maxBytes: Int64 = 1_073_741_824
    static let suffixes = ["image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif",
        "audio/wav": "wav", "audio/wave": "wav", "audio/x-wav": "wav", "audio/mpeg": "mp3", "audio/mp4": "m4a",
        "audio/ogg": "ogg", "audio/opus": "opus", "audio/flac": "flac", "audio/webm": "webm", "audio/aac": "aac",
        "video/mp4": "mp4", "video/webm": "webm", "video/quicktime": "mov", "video/x-matroska": "mkv"]

    var canDownload: Bool {
        available && playbackId != nil && (1...Self.maxBytes).contains(bytes) &&
            mimeType.hasPrefix(modality + "/") && Self.suffixes[mimeType] != nil
    }

    static func matchesType(_ header: Data, mimeType: String) -> Bool {
        let bytes = [UInt8](header.prefix(256))
        func text(_ expected: String, at offset: Int = 0) -> Bool {
            bytes.dropFirst(offset).starts(with: expected.utf8)
        }
        let ebml = bytes.starts(with: [0x1A, 0x45, 0xDF, 0xA3])
        switch mimeType {
        case "image/png": return bytes.starts(with: [137, 80, 78, 71, 13, 10, 26, 10])
        case "image/jpeg": return bytes.starts(with: [0xff, 0xd8, 0xff])
        case "image/gif": return text("GIF87a") || text("GIF89a")
        case "image/webp": return text("RIFF") && text("WEBP", at: 8)
        case "audio/wav", "audio/wave", "audio/x-wav": return (text("RIFF") || text("RF64")) && text("WAVE", at: 8)
        case "audio/ogg", "audio/opus": return text("OggS")
        case "audio/flac": return text("fLaC")
        case "audio/mpeg": return text("ID3") || bytes.count >= 2 && bytes[0] == 0xff && bytes[1] & 0xe0 == 0xe0 && bytes[1] & 0x06 != 0
        case "audio/aac": return bytes.count >= 2 && bytes[0] == 0xff && bytes[1] & 0xf6 == 0xf0
        case "audio/mp4", "video/mp4", "video/quicktime": return text("ftyp", at: 4)
        case "audio/webm", "video/webm": return ebml && header.range(of: Data("webm".utf8)) != nil
        case "video/x-matroska": return ebml && header.range(of: Data("matroska".utf8)) != nil
        default: return false
        }
    }
}

struct MobileGeneratedMediaPage: Decodable, Sendable {
    let schemaVersion: Int
    let brainId: String
    let artifacts: [MobileGeneratedArtifact]
    let nextCursor: String?
}

final class MobileGeneratedMediaFile: Sendable {
    let brainID: String
    let artifact: MobileGeneratedArtifact
    let fileURL: URL
    private let directory: URL

    init(download: URL, brainID: String, artifact: MobileGeneratedArtifact) throws {
        guard let suffix = MobileGeneratedArtifact.suffixes[artifact.mimeType] else {
            throw GatewayError(status: nil, message: "Studio returned an unsupported file type.")
        }
        let files = FileManager.default
        let area = files.temporaryDirectory.appendingPathComponent("omni-gallery-\(UUID().uuidString)", isDirectory: true)
        let target = area.appendingPathComponent("Generated-\(artifact.modality).\(suffix)")
        try files.createDirectory(at: area, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        do { try files.moveItem(at: download, to: target) }
        catch { try? files.removeItem(at: area); throw error }
        self.brainID = brainID
        self.artifact = artifact
        fileURL = target
        directory = area
    }

    deinit { try? FileManager.default.removeItem(at: directory) }
}

struct MobileAcceleratorSettings: Decodable, Sendable {
    let schemaVersion: Int
    let configSha256: String
    let allowAutomaticIncrease: Bool?
    let devices: [MobileAcceleratorDevice]
    let regionalProjection: MobileRegionalProjectionSettings?
}

struct MobileAcceleratorDevice: Decodable, Identifiable, Sendable {
    let id: String
    let label: String
    let kind: String
    let backend: String
    let totalBytes: Int64?
    let availableBytes: Int64?
    let unifiedMemory: Bool?
    let unavailableReason: String?
    let allocation: MobileAcceleratorAllocation
}

struct MobileAcceleratorAllocation: Codable, Equatable, Sendable {
    let deviceId: String
    var enabled: Bool
    var mode: String
    var percent: Double
    var autoIncrease: Bool
}

struct MobileRegionalProjectionRoute: Decodable, Hashable, Sendable {
    let regionId: String
    let deviceId: String
}

struct MobileRegionalProjectionChange: Equatable, Sendable {
    let enabled: Bool
    let routes: [MobileRegionalProjectionRoute]
    let deviceIds: [String]?

    init(enabled: Bool, routes: [MobileRegionalProjectionRoute], deviceIds: [String]? = nil) {
        self.enabled = enabled
        self.routes = enabled ? routes : []
        self.deviceIds = deviceIds
    }
}

struct MobileRegionalProjectionSettings: Decodable, Equatable, Sendable {
    let regionIds: [String]
    let deviceIds: [String]
    let enabled: Bool
    let routes: [MobileRegionalProjectionRoute]
    let candidateDeviceIds: [String]?

    var valid: Bool {
        let current = Set(deviceIds)
        guard Set(regionIds).count == regionIds.count, !regionIds.contains(""),
              current.count == deviceIds.count, !current.contains(""),
              enabled || routes.isEmpty, containsRoutes(routes, devices: current) else { return false }
        guard let candidateDeviceIds else { return true }
        let candidates = Set(candidateDeviceIds)
        return candidates.count == candidateDeviceIds.count && !candidates.contains("") && current.isSubset(of: candidates)
    }

    private func containsRoutes(_ assignments: [MobileRegionalProjectionRoute], devices: Set<String>) -> Bool {
        let assignedRegions = Set(assignments.map(\.regionId))
        return assignedRegions.count == assignments.count && assignedRegions.isSubset(of: regionIds)
            && assignments.allSatisfy { devices.contains($0.deviceId) }
    }

    func allows(_ change: MobileRegionalProjectionChange) -> Bool {
        let desired = Set(change.deviceIds ?? deviceIds)
        guard containsRoutes(change.routes, devices: desired),
              !change.enabled || (!regionIds.isEmpty && !desired.isEmpty) else { return false }
        guard let deviceIds = change.deviceIds else { return true }
        guard let candidateDeviceIds, desired.count == deviceIds.count, desired.isSubset(of: candidateDeviceIds) else { return false }
        return change.enabled ? Set(change.routes.map(\.deviceId)) == desired : desired.count <= 1
    }

    func matches(_ change: MobileRegionalProjectionChange) -> Bool {
        enabled == change.enabled && Set(routes) == Set(change.routes)
            && (change.deviceIds.map { Set($0) == Set(deviceIds) } ?? true)
    }
}

struct MobileRegionalProjectionDraft {
    private let projection: MobileRegionalProjectionSettings
    private var selectedDevices: Set<String>
    private(set) var assignments: [String: String]
    var enabled: Bool

    init(_ projection: MobileRegionalProjectionSettings) {
        self.projection = projection
        selectedDevices = Set(projection.deviceIds)
        assignments = Dictionary(uniqueKeysWithValues: projection.routes.map { ($0.regionId, $0.deviceId) })
        enabled = projection.enabled
    }

    var deviceIds: [String] { (projection.candidateDeviceIds ?? projection.deviceIds).filter(selectedDevices.contains) }

    var change: MobileRegionalProjectionChange {
        .init(enabled: enabled, routes: projection.regionIds.compactMap { regionId in
            assignments[regionId].map { .init(regionId: regionId, deviceId: $0) }
        }, deviceIds: projection.candidateDeviceIds.map { _ in deviceIds })
    }

    mutating func setDevice(_ deviceId: String, selected: Bool) {
        guard projection.candidateDeviceIds?.contains(deviceId) == true else { return }
        if selected { selectedDevices.insert(deviceId) }
        else {
            selectedDevices.remove(deviceId)
            assignments = assignments.filter { $0.value != deviceId }
        }
    }

    mutating func assign(_ regionId: String, to deviceId: String) {
        guard projection.regionIds.contains(regionId) else { return }
        if deviceId.isEmpty { assignments.removeValue(forKey: regionId) }
        else if selectedDevices.contains(deviceId) { assignments[regionId] = deviceId }
    }
}

struct MobileMergeResult: Codable, Sendable {
    let schemaVersion: Int
    let operationId: String
    let brainId: String
    let state: String
    let error: String?
}

struct MobileMergeOperation: Codable, Identifiable, Sendable {
    let operationId: String
    let state: String
    let name: String
    let filesCopied: Int
    let filesDiscovered: Int
    let error: String?
    var id: String { operationId }
    var running: Bool { ["preparing", "copying", "assembling", "verifying"].contains(state) }
}

enum MobileEvolutionMode: String, CaseIterable, Identifiable, Sendable {
    case nap, train, replay
    var id: String { rawValue }
    var label: String {
        switch self { case .nap: "Nap"; case .train: "Train from text"; case .replay: "Learn from retained replay" }
    }
}

enum MobileEvolutionAction: String, Codable, Sendable {
    case stop, install, rollback
    var label: String {
        switch self { case .stop: "Stop run"; case .install: "Review & install"; case .rollback: "Roll back exact installation" }
    }
}

struct MobileEvolutionRun: Decodable, Identifiable, Sendable {
    let runId: String
    let candidateId: String
    let activity: String
    let state: String
    let createdAt: String
    let updatedAt: String
    let evaluationPassed: Bool?
    let actions: [MobileEvolutionAction]
    let revision: String
    var id: String { candidateId }
    var title: String { activity == "nap" ? "Nap" : "Evolution" }
    var stateLabel: String { Self.label(for: state) }
    static func label(for state: String) -> String {
        switch state {
        case "awaiting-review": "Awaiting review"
        case "promoted": "Installed"
        case "rolled-back": "Rolled back"
        default: state.capitalized
        }
    }
}

enum MobileEvolutionIntent: Sendable {
    case start(MobileEvolutionMode, objective: String, text: String)
    case control(MobileEvolutionAction, MobileEvolutionRun)
}

struct MobileNativeFork: Decodable, Identifiable, Sendable {
    let id: String
    let name: String
    let state: String
}

struct MobileNativeJob: Decodable, Identifiable, Sendable {
    let id: String
    let childId: String
    let kind: String
    let state: String
    let updatedAt: String
    let canStop: Bool
    var label: String { kind == "merge" ? "Learned-state merge" : "Fork task" }
}

struct MobileExternalHelper: Decodable, Identifiable, Sendable {
    let id: String
    let channel: String
    let state: String
    let updatedAt: String
    let canStop: Bool
    var label: String { "\(channel.capitalized) helper \(id.hasPrefix("external-") ? id.dropFirst(9).prefix(8) : id.prefix(8))" }
}

struct MobileAgentStatus: Decodable, Sendable {
    let schemaVersion: Int
    let brainId: String
    let canMessage: Bool
    let canReviewMerge: Bool?
    let native: [MobileNativeFork]
    let jobs: [MobileNativeJob]
    let helpers: [MobileExternalHelper]
    let forkReview: MobileNativeForkReview?
}

struct MobileNativeForkReview: Decodable, Sendable {
    let id: String
    let expiresAt: String
}
struct MobileNativeMergeReview: Decodable, Sendable {
    let id: String
    let parentId: String
    let childId: String
    let sourceName: String
    let targetName: String
    let expiresAt: String
    let newConcepts: Int
    let newIdeas: Int
    let newSynapses: Int
    let newEvidence: Int
    let newFiles: Int
    let fileBytes: Int
    let retainedContextAdded: Int
    let conflicts: Int
    let learnedMiniRoles: Int?
    let canApply: Bool
    let sourceRetained: Bool
    let weightsAveraged: Bool
    var scope: String {
        if let learnedMiniRoles { return "\(learnedMiniRoles) learned Mini roles." }
        return "\(newConcepts) concepts, \(newIdeas) ideas, \(newSynapses) synapses, \(newEvidence) evidence records, \(newFiles) files and \(retainedContextAdded) retained context tokens."
    }
}

enum MobileAgentIntent: Sendable {
    case createFork(reviewID: String, name: String)
    case message(childID: String, requestID: String, text: String)
    case stopMessage(jobID: String)
    case confirmMerge(reviewID: String, childID: String)
    case stopMerge(jobID: String)
    case stopHelper(helperID: String)
}

struct MobileRecoveryPoint: Codable, Identifiable, Equatable, Sendable {
    let id: String
    let label: String
    let createdAt: String
    let checksum: String
}

struct MobileRecoveryPoints: Codable, Sendable {
    let schemaVersion: Int
    let revision: Int
    let points: [MobileRecoveryPoint]
}

struct MobileBrainMapPage: Codable, Sendable {
    struct Graph: Codable, Sendable {
        struct Node: Codable, Identifiable, Sendable {
            let id: String
            let label: String
            let action: String?
            var detail: String? = nil
            var fired: Bool? = nil
            var targetId: String? = nil
        }
        struct Edge: Codable, Sendable {
            let source: String
            let target: String
            let kind: String
            let recordId: String?
        }
        let kind: String?
        let nodes: [Node]
        let edges: [Edge]
        var title: String {
            switch kind {
            case "cortex": "Saved connection graph"
            case "synapses": "Saved synapse graph"
            case "assembly": "Saved assembly graph"
            case "aggregates": "Saved pathway graph"
            case "activation-bands": "Saved activation bands"
            case "combined": "Combined saved Brain Map"
            case "live-router": "Live router graph"
            default: "Saved region graph"
            }
        }
    }
    struct Record: Codable, Identifiable, Sendable {
        let id: String
        let kind: String
        let label: String
        let detail: String
        let moduleId: String?
        let targetId: String?

        var storedRowTarget: (view: String, moduleId: String)? {
            switch kind {
            case "module": ("connections", moduleId ?? id)
            case "control-module": ("controls", moduleId ?? id)
            default: nil
            }
        }
    }
    let schemaVersion: Int
    let regionId: String
    let available: Bool
    let reason: String
    let records: [Record]
    let nextCursor: String?
    let view: String?
    let moduleId: String?
    let row: Int?
    let moduleRows: Int?
    let ownerId: String?
    let subjectId: String?
    var graph: Graph? = nil

    var storedRowView: String { view == "controls" ? "controls" : "connections" }
}

struct MobileBrainMapViewport {
    static let zoomRange: ClosedRange<CGFloat> = 0.4...8
    var zoom: CGFloat = 1
    var selectedID: String?
    var spatial = false
    private(set) var yaw: Double = 0
    private(set) var pitch: Double = 0
    private(set) var originReset: UInt = 0

    mutating func rotate(yaw: Double = 0, pitch: Double = 0) {
        self.yaw = (self.yaw + yaw).truncatingRemainder(dividingBy: 2 * .pi)
        self.pitch = max(-.pi / 2, min(.pi / 2, self.pitch + pitch))
    }

    mutating func resetRotation() { yaw = 0; pitch = 0 }

    mutating func reset() {
        zoom = 1
        resetRotation()
        originReset &+= 1
    }

    /// Matches Studio's layout projection. Do not interpret the resulting points as measurements.
    func spatialPoint(for id: String) -> (x: Double, y: Double, depth: Double) {
        func hash(_ seed: UInt32) -> Double {
            var value = id.utf16.reduce(seed) { ($0 ^ UInt32($1)) &* 16_777_619 }
            value = (value ^ (value >> 16)) &* 0x85ebca6b
            value = (value ^ (value >> 13)) &* 0xc2b2ae35
            return Double(value ^ (value >> 16)) / 4_294_967_296
        }
        let longitude = hash(2_166_136_261) * 2 * .pi, vertical = hash(2_246_822_519) * 2 - 1
        let radius = 0.3 + hash(3_266_489_917) * 0.7, ring = sqrt(1 - vertical * vertical) * radius
        let x = cos(longitude) * ring, y = vertical * radius, z = sin(longitude) * ring
        let projectedX = x * cos(yaw) + z * sin(yaw), rotatedZ = -x * sin(yaw) + z * cos(yaw)
        let projectedY = y * cos(pitch) - rotatedZ * sin(pitch), depth = y * sin(pitch) + rotatedZ * cos(pitch)
        let scale = 1 / (1.8 - depth * 0.5)
        return (0.5 + projectedX * 0.62 * scale, 0.5 + projectedY * (400.0 / 650) * scale, depth)
    }
}

/// Page and frame contents do not own viewport state; the selected brain and saved query do.
struct MobileSavedBrainMapViewportScope: Hashable {
    let brainID: String
    let regionID: String
    let view: String?
    let ownerID: String?
    let moduleID: String?
    let row: Int?
    let subjectID: String?
    let graphKind: String?

    init(brainID: String, page: MobileBrainMapPage) {
        self.brainID = brainID
        regionID = page.regionId
        view = page.view
        ownerID = page.ownerId
        moduleID = page.moduleId
        row = page.row
        subjectID = page.subjectId
        graphKind = page.graph?.kind
    }
}

struct MobileRouterActivityPage: Decodable, Sendable {
    struct Frame: Decodable, Identifiable, Sendable {
        let sequence: Int
        let observedAtUnix: Double
        let spikes: [Int]
        var id: Int { sequence }
    }
    struct Transmission: Decodable, Identifiable, Sendable {
        let sequence: Int
        let observedAtUnix: Double
        let sourceChannel: Int
        let targetChannel: Int
        let classification: String
        let effectiveContribution: Double
        var id: Int { sequence }
    }
    struct Transmissions: Decodable, Sendable {
        struct Window: Decodable, Sendable {
            let offset: Int, count: Int, total: Int
            let hasPrevious: Bool, hasNext: Bool
        }
        let available: Bool
        let droppedRecords: Int
        let events: [Transmission]
        let window: Window?
    }
    let schemaVersion: Int
    let brainId: String
    let captureId: String?
    let available: Bool
    let active: Bool
    let channelStart: Int
    let channelCount: Int
    let frames: [Frame]
    let droppedFrames: Int
    let reason: String?
    let transmissions: Transmissions?
}

enum MobileRouterContactDirection: String, Sendable { case previous, next }

protocol MobileRouterActivityGateway: Sendable {
    func startRouterActivity(brainID: String, start: Int, count: Int, contactOffset: Int?, contactPageSize: Int?) async throws -> MobileRouterActivityPage
    func readRouterActivity(brainID: String, captureID: String, direction: MobileRouterContactDirection?) async throws -> MobileRouterActivityPage
    func stopRouterActivity(brainID: String, captureID: String) async throws
}

struct MobileInstanceState: Codable, Sendable {
    struct Reconnect: Codable, Sendable { let label: String; let reason: String }
    let schemaVersion: Int
    let phase: String
    let revision: Int
    let learnedRuntimeResident: Bool
    let minimumContextTokens: Int?
    let canResume: Bool
    let status: String?
    let reconnect: [Reconnect]

    var operation: String? {
        if !learnedRuntimeResident && ["unloaded", "suspended", "error"].contains(phase) { return "load" }
        return learnedRuntimeResident && phase == "loaded" ? "unload" : nil
    }
}

struct MobileQuestion: Codable, Identifiable, Equatable, Sendable {
    struct Option: Codable, Identifiable, Equatable, Sendable {
        let id: String
        let label: String
        let description: String?
    }
    let id: String
    let requestSha256: String
    let prompt: String
    let detail: String?
    let mode: String
    let options: [Option]
    let minSelections: Int
    let maxSelections: Int
    let allowOther: Bool
    let reviewToken: String?
    let explicitResponseRequired: Bool?
}

struct MobileHostFolderReview: Sendable {
    let reviewID: String
    let pathSha256: String
    let path: String
}

struct MobileHostFolderPage: Decodable, Sendable {
    struct Entry: Decodable, Identifiable, Sendable {
        let name: String
        let path: String
        var id: String { path }
    }
    struct Review: Decodable, Sendable { let id: String; let pathSha256: String }
    let schemaVersion: Int
    let brainId: String
    let configSha256: String
    let path: String
    let parent: String?
    let entries: [Entry]
    let nextOffset: Int?
    let review: Review
}

struct MobileToolReview: Codable, Identifiable, Equatable, Sendable {
    let actionEventId: String
    let reviewId: String
    let toolId: String
    let action: String
    let argumentDetails: String
    let advisory: String?
    let expiresAt: String
    var id: String { reviewId }
}

struct MobileToolReviewReference: Codable, Sendable {
    let actionEventId: String
    let turnId: String
}

enum ChatFrame: Equatable, Sendable {
    case token(String)
    case inputAccepted
    case attachmentsBound([String])
    case resumedPrefix(String, reset: Bool)
    case state(String, String?)
    case action(String)
    case preview(String, Double?)
    case replyCommitted(String)
    case phase(String)
    case activity(String)
    case bestWork(BestWorkProgress)
    case toolReview(String, pending: Bool, label: String)
    case result(String)
    case failure(String, Bool)

    var isTerminal: Bool {
        switch self {
        case .result, .failure: return true
        default: return false
        }
    }
}

struct UploadReceipt: Sendable {
    let fileName: String
    let bytes: Int64
    let sourceCount: Int
    var warnings: [String] = []
}

struct GatewayError: LocalizedError, Sendable {
    let status: Int?
    let message: String

    var errorDescription: String? { message }
}

enum MobileAccessLevel: String, Decodable, CaseIterable, Sendable {
    case off, ask, auto, full
}

struct MobileAccessTool: Decodable, Identifiable, Sendable {
    let toolId: String
    let label: String
    let level: MobileAccessLevel
    var id: String { toolId }
}

struct MobileAccessPlugin: Decodable, Identifiable, Sendable {
    let pluginId: String
    let label: String
    let version: String
    let contentSha256: String
    let enabled: Bool
    let revision: Int
    var id: String { pluginId }
    var valid: Bool { revision > 0 && Self.validHash(contentSha256) &&
        pluginId.range(of: #"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"#, options: .regularExpression) != nil }
    static func validHash(_ value: String) -> Bool {
        value.count == 64 && value.allSatisfy { "0123456789abcdef".contains($0) }
    }
}

struct MobileAccessSnapshot: Decodable, Sendable {
    let schemaVersion: Int
    let brainId: String
    let policyRevision: Int
    let permissions: [MobileAccessTool]
    let plugins: [MobileAccessPlugin]
    let pluginDraftTemplate: String?
    let modelCredentials: [MobileModelCredential]?
    let modelConnections: MobileModelConnections?
    let acceleration: MobileCompanionAcceleration?
    let agentFamily: MobileAgentFamilyPolicy?
    let googleWorkspaceSignIn: MobileGoogleWorkspaceSignIn?
    let mcpConnectionNames: MobileMcpConnectionNames?
    let studioInterface: MobileStudioInterfacePreferences?
    let questionTimeout: MobileQuestionTimeoutPreferences?
    static let invalid = GatewayError(status: nil, message: "Studio returned incompatible access settings.")

    func googleWorkspaceSignInChange(brainID: String, revision: String) -> MobileAccessChange? {
        guard brainID == brainId, googleWorkspaceSignIn?.revision == revision, MobileAccessPlugin.validHash(revision) else { return nil }
        return .googleWorkspaceSignIn(revision: revision)
    }
}

struct MobileGoogleWorkspaceSignIn: Decodable, Sendable {
    let revision: String
}

struct MobileMcpConnectionNames: Decodable, Sendable {
    struct Connection: Decodable, Identifiable, Sendable {
        let id: String
        let label: String
        let scope: String
        let connected: Bool?
        let canRequestReconnect: Bool?
        var canRequestSignIn: Bool? = nil
        var oauthRevision: String? = nil

        var valid: Bool {
            id.range(of: #"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"#, options: .regularExpression) != nil &&
                MobileMcpConnectionNames.validLabel(label) && (scope == "all" || scope == "instance")
        }
        var scopeLabel: String { scope == "all" ? "All brains on this Studio installation" : "This brain" }
    }

    let revision: Int
    let servers: [Connection]

    var valid: Bool {
        (0...9_007_199_254_740_991).contains(revision) && servers.allSatisfy(\.valid) &&
            Set(servers.map(\.id)).count == servers.count
    }

    static func validLabel(_ label: String) -> Bool {
        (1...120).contains(label.utf16.count) && label == label.trimmingCharacters(in: .whitespacesAndNewlines) &&
            label.range(of: #"[/\\\p{C}\p{Zl}\p{Zp}]"#, options: .regularExpression) == nil
    }
}

struct MobileStudioInterfacePreferences: Decodable, Equatable, Sendable {
    static let modes = ["system", "light", "dark"]
    static let palettes = ["violet", "graphite", "spectrum", "aqua"]
    static let layouts = ["standard", "classic", "expressive", "glass"]
    static let arrangements = ["split", "focus", "stacked", "mixed"]
    static let composerActions = ["steer", "queue"]

    let revision: Int
    var mode: String
    var palette: String
    var layout: String
    var arrangement: String
    var notificationsEnabled: Bool
    var busyComposerAction: String

    var valid: Bool {
        (1...9_007_199_254_740_991).contains(revision) && Self.modes.contains(mode) && Self.palettes.contains(palette) &&
            Self.layouts.contains(layout) && Self.arrangements.contains(arrangement) && Self.composerActions.contains(busyComposerAction)
    }
}

struct MobileQuestionTimeoutPreferences: Decodable, Sendable {
    let revision: String
    let timeoutEnabled: Bool
    let timeoutSeconds: Int

    var valid: Bool {
        revision.range(of: #"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$"#, options: .regularExpression) != nil &&
            Self.validWait(timeoutSeconds)
    }

    static func validWait(_ seconds: Int) -> Bool { (1...8_640_000_000_000).contains(seconds) }
}

struct MobileAgentFamilyPolicy: Decodable, Sendable {
    let policyRevision: String
    let configSha256: String
    let enabled: Bool
    let maximum: Int
    let branchOverrideEnabled: Bool
    let canConfigure: Bool?

    private static let limits = 1...9_007_199_254_740_991

    var valid: Bool { Self.limits.contains(maximum) &&
        MobileAccessPlugin.validHash(policyRevision) && MobileAccessPlugin.validHash(configSha256) }

    func change(loweringTo maximum: Int? = nil) -> MobileAccessChange? {
        guard valid, enabled else { return nil }
        if let maximum, !(1..<self.maximum).contains(maximum) { return nil }
        return .agentFamilyPolicy(self, loweringTo: maximum)
    }

    func configure(enabled: Bool, maximum: Int, branchOverrideEnabled: Bool) -> MobileAccessChange? {
        guard canConfigure == true, valid, Self.limits.contains(maximum),
              enabled != self.enabled || maximum != self.maximum || branchOverrideEnabled != self.branchOverrideEnabled else { return nil }
        return .configureAgentFamilyPolicy(self, enabled: enabled, maximum: maximum, branchOverrideEnabled: branchOverrideEnabled)
    }
}

struct MobileModelCredential: Decodable, Identifiable, Sendable {
    let provider: String
    let label: String
    let configured: Bool
    let revision: Int
    let canRemove: Bool?
    var endpoint: String? = nil
    var id: String { provider + ":" + (endpoint ?? "") }
}

struct MobileCompanionAcceleration: Decodable, Sendable {
    let revision: Int
    let enabled: Bool
}

struct MobileModelConnections: Decodable, Sendable {
    struct Provider: Decodable, Identifiable, Sendable {
        let provider: String
        let label: String
        let endpointMode: String
        var id: String { provider }
    }
    struct Channel: Decodable, Identifiable, Sendable {
        let channel: String
        let provider: String
        let label: String
        let endpoint: String?
        let model: String
        let enabled: Bool
        let maxOutputTokens: Int
        var cliExecutable: String? = nil
        var localResidentBytes: Int? = nil
        var context: Context? = nil
        var id: String { channel }
    }
    struct Context: Codable, Sendable {
        var includeTask: Bool
        var includeActivity: Bool
        var maxCharacters: Int
    }
    let revision: Int
    let providers: [Provider]
    let channels: [Channel]
}

struct MobilePluginAccess: Decodable, Sendable {
    struct Version: Decodable, Identifiable, Sendable {
        let version: String
        let contentSha256: String
        var id: String { contentSha256 }
    }
    struct Capability: Decodable, Identifiable, Sendable {
        let toolId: String
        let actions: [String]
        let enabled: Bool
        var id: String { toolId }
    }
    let schemaVersion: Int
    let brainId: String
    let plugin: MobileAccessPlugin
    let policyRevision: Int
    let instanceRevision: Int?
    let instanceEnabled: Bool
    let canEnableGlobally: Bool
    let versions: [Version]
    let capabilities: [Capability]
    let tools: [MobileAccessTool]
    let pluginDraftTemplate: String?
}

enum MobileAccessChange: Sendable {
    case permission(toolID: String, level: MobileAccessLevel, revision: Int)
    case global(MobileAccessPlugin, Bool)
    case version(MobileAccessPlugin, MobilePluginAccess.Version)
    case instance(MobilePluginAccess, enabled: Bool, capabilities: [String: Bool], tools: [String: MobileAccessLevel])
    case pluginDraft(source: String, target: MobileAccessPlugin?)
    case modelCredential(MobileModelCredential, String)
    case removeModelCredential(MobileModelCredential)
    case acceleration(revision: Int, enabled: Bool)
    case agentFamilyPolicy(MobileAgentFamilyPolicy, loweringTo: Int?)
    case configureAgentFamilyPolicy(MobileAgentFamilyPolicy, enabled: Bool, maximum: Int, branchOverrideEnabled: Bool)
    case modelConnection(channel: String, revision: Int, provider: String, endpoint: String?, model: String, enabled: Bool, maxOutputTokens: Int,
        cliExecutable: String? = nil, localResidentBytes: Int? = nil, context: MobileModelConnections.Context? = nil)
    case googleWorkspaceSignIn(revision: String)
    case renameMcpConnection(serverID: String, revision: Int, label: String)
    case reconnectMcpConnection(serverID: String, revision: Int)
    case studioInterface(MobileStudioInterfacePreferences)
    case questionTimeout(revision: String, enabled: Bool, seconds: Int)

    var body: [String: Any] {
        func plugin(_ kind: String, _ row: MobileAccessPlugin, _ hash: String? = nil) -> [String: Any] {
            ["kind": kind, "pluginId": row.pluginId, "contentSha256": hash ?? row.contentSha256, "catalogRevision": row.revision]
        }
        switch self {
        case let .permission(toolID, level, revision):
            return ["kind": "permission", "toolId": toolID, "level": level.rawValue, "policyRevision": revision]
        case let .global(row, enabled):
            var value = plugin("plugin-enabled", row); value["enabled"] = enabled
            return value
        case let .version(row, selection):
            return plugin("plugin-version", row, selection.contentSha256)
        case let .instance(reviewed, enabled, capabilities, tools):
            var value = plugin("plugin-instance", reviewed.plugin)
            value["instanceRevision"] = reviewed.instanceRevision.map { $0 as Any } ?? NSNull()
            value["enabled"] = enabled; value["policyRevision"] = reviewed.policyRevision
            value["capabilities"] = reviewed.capabilities.map { ["toolId": $0.toolId, "enabled": capabilities[$0.toolId] ?? false] }
            value["tools"] = reviewed.tools.map { ["toolId": $0.toolId, "level": (tools[$0.toolId] ?? .off).rawValue] }
            return value
        case let .pluginDraft(source, target):
            let selection = target.map { row -> Any in
                ["pluginId": row.pluginId, "contentSha256": row.contentSha256, "catalogRevision": row.revision] as [String: Any]
            } ?? NSNull()
            return ["kind": "plugin-draft", "source": source, "target": selection]
        case let .modelCredential(row, credential):
            var value: [String: Any] = ["kind": "model-credential", "provider": row.provider, "revision": row.revision, "credential": credential]
            if let endpoint = row.endpoint { value["endpoint"] = endpoint }
            return value
        case let .removeModelCredential(row):
            var value: [String: Any] = ["kind": "model-credential-remove", "provider": row.provider, "revision": row.revision]
            if let endpoint = row.endpoint { value["endpoint"] = endpoint }
            return value
        case let .acceleration(revision, enabled):
            return ["kind": "acceleration", "revision": revision, "enabled": enabled]
        case let .agentFamilyPolicy(policy, maximum):
            var value: [String: Any] = ["kind": "agent-family-policy", "action": maximum == nil ? "disable" : "lower-limit",
                "confirmed": true, "policyRevision": policy.policyRevision, "configSha256": policy.configSha256]
            if let maximum { value["maximum"] = maximum }
            return value
        case let .configureAgentFamilyPolicy(policy, enabled, maximum, branchOverrideEnabled):
            return ["kind": "agent-family-policy", "action": "configure", "confirmed": true, "policyRevision": policy.policyRevision,
                "configSha256": policy.configSha256, "enabled": enabled, "maximum": maximum, "branchOverrideEnabled": branchOverrideEnabled]
        case let .modelConnection(channel, revision, provider, endpoint, model, enabled, maxOutputTokens, cliExecutable, localResidentBytes, context):
            var value: [String: Any] = ["kind": "model-connection", "channel": channel, "revision": revision, "provider": provider,
                    "endpoint": endpoint.map { $0 as Any } ?? NSNull(), "model": model, "enabled": enabled, "maxOutputTokens": maxOutputTokens]
            if let cliExecutable { value["cliExecutable"] = cliExecutable }
            if let localResidentBytes { value["localResidentBytes"] = localResidentBytes }
            if let context { value["context"] = ["includeTask": context.includeTask, "includeActivity": context.includeActivity, "maxCharacters": context.maxCharacters] }
            return value
        case let .googleWorkspaceSignIn(revision):
            return ["kind": "google-workspace-sign-in", "revision": revision, "confirmed": true]
        case let .renameMcpConnection(serverID, revision, label):
            return ["kind": "mcp-connection-rename", "serverId": serverID, "revision": revision, "label": label]
        case let .reconnectMcpConnection(serverID, revision):
            return ["kind": "mcp-connection-reconnect", "serverId": serverID, "revision": revision]
        case let .studioInterface(settings):
            return ["kind": "studio-interface", "revision": settings.revision, "mode": settings.mode,
                "palette": settings.palette, "layout": settings.layout, "arrangement": settings.arrangement,
                "notificationsEnabled": settings.notificationsEnabled, "busyComposerAction": settings.busyComposerAction]
        case let .questionTimeout(revision, enabled, seconds):
            return ["kind": "question-timeout", "revision": revision, "timeoutEnabled": enabled, "timeoutSeconds": seconds]
        }
    }
}

protocol MobileAccessGateway: Sendable {
    func inspectAccess(brainID: String) async throws -> MobileAccessSnapshot
    func inspectPluginAccess(brainID: String, pluginID: String) async throws -> MobilePluginAccess
    func requestAccessChange(brainID: String, change: MobileAccessChange) async throws -> Bool
    func reviewedAccessChange(brainID: String, change: MobileAccessChange,
        review: @Sendable (MobileAccessReviewPage) async -> Bool) async throws -> Bool
    func pluginSource(brainID: String, pluginID: String, contentSha256: String) async throws -> String
    func advancedSettings(brainID: String) async throws -> [MobileAdvancedSettingOperation]
    func runAdvancedSetting(brainID: String, operation: MobileAdvancedSettingOperation, argumentsJSON: String,
        review: @Sendable (MobileAccessReviewPage) async -> Bool) async throws -> String
    func startAuthentication(brainID: String, provider: String, revision: String?, serverID: String?,
        review: @Sendable (MobileAccessReviewPage) async -> Bool) async throws -> MobileCompanionAuthentication?
    func authenticationStatus(brainID: String, authenticationID: String) async throws -> MobileCompanionAuthentication
    func controlAuthentication(brainID: String, authenticationID: String, callback: String?) async throws -> MobileCompanionAuthentication
}

struct MobileCompanionAuthentication: Decodable, Sendable {
    let id: String
    let provider: String
    let state: String
    let message: String
    let authUrl: String?
    let verificationUrl: String?
    let userCode: String?
    let callbackRequired: Bool?
    var detail: String? = nil
    var pending: Bool { ["starting", "waiting"].contains(state) }
}

struct MobileAdvancedSettingOperation: Identifiable, Sendable {
    let id: String
    let label: String
    let scope: String
    let mutates: Bool
    let inputSchema: String
}

struct MobileAccessReviewPage: Decodable, Identifiable, Sendable {
    let id: String
    let page: Int
    let pageCount: Int
    let pageSha256: String
    let detail: String
    let scope: String
    var valid: Bool { !id.isEmpty && page > 0 && page <= pageCount && MobileAccessPlugin.validHash(pageSha256) && ["brain", "installation"].contains(scope) }
}

extension MobileAccessGateway {
    func reviewedAccessChange(brainID: String, change: MobileAccessChange,
        review: @Sendable (MobileAccessReviewPage) async -> Bool) async throws -> Bool {
        try await requestAccessChange(brainID: brainID, change: change)
    }
    func pluginSource(brainID: String, pluginID: String, contentSha256: String) async throws -> String { throw MobileAccessSnapshot.invalid }
    func advancedSettings(brainID: String) async throws -> [MobileAdvancedSettingOperation] { throw MobileAccessSnapshot.invalid }
    func runAdvancedSetting(brainID: String, operation: MobileAdvancedSettingOperation, argumentsJSON: String,
        review: @Sendable (MobileAccessReviewPage) async -> Bool) async throws -> String { throw MobileAccessSnapshot.invalid }
    func startAuthentication(brainID: String, provider: String, revision: String?, serverID: String?,
        review: @Sendable (MobileAccessReviewPage) async -> Bool) async throws -> MobileCompanionAuthentication? { throw MobileAccessSnapshot.invalid }
    func authenticationStatus(brainID: String, authenticationID: String) async throws -> MobileCompanionAuthentication { throw MobileAccessSnapshot.invalid }
    func controlAuthentication(brainID: String, authenticationID: String, callback: String?) async throws -> MobileCompanionAuthentication { throw MobileAccessSnapshot.invalid }
}

/// The same protocol-2 routes used by the native client; injectable for inert tests.
enum MobileBackupMode: String, Sendable {
    case current
    case origin
    case privateArchive = "private-archive"
}

struct MobileBackupSelection: Equatable, Sendable {
    let mode: MobileBackupMode
    let includeRawHistory: Bool

    var payload: [String: Any] {
        var fields: [String: Any] = ["mode": mode.rawValue, "confirmed": true]
        // Older Studio versions only support the original full backup request.
        if !includeRawHistory { fields["includeRawHistory"] = false }
        return fields
    }

    func acceptsHistoryHeader(_ value: String?) -> Bool {
        (value ?? "true") == String(includeRawHistory)
    }
}

/// Owns only the companion's private temporary copy, never a saved user document.
final class MobileBackupArtifact: Sendable {
    let brainID: String
    let selection: MobileBackupSelection
    let fileURL: URL
    private let directory: URL

    init(download: URL, suggestedFilename: String?, brainID: String, selection: MobileBackupSelection) throws {
        let files = FileManager.default
        let area = files.temporaryDirectory.appendingPathComponent("omni-backup-\(UUID().uuidString)", isDirectory: true)
        let suggested = URL(fileURLWithPath: suggestedFilename ?? "Backup.omni").lastPathComponent
        let target = area.appendingPathComponent(suggested.lowercased().hasSuffix(".omni") ? suggested : "Backup.omni")
        try files.createDirectory(at: area, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        do { try files.moveItem(at: download, to: target) }
        catch { try? files.removeItem(at: area); throw error }
        self.brainID = brainID
        self.selection = selection
        fileURL = target
        directory = area
    }

    deinit { try? FileManager.default.removeItem(at: directory) }
}

protocol CompanionGateway: Sendable {
    func listBrains() async throws -> [BrainSummary]
    func listMessagePage(brainID: String, beforeSequence: Int?) async throws -> MessagePage
    func streamChat(brainID: String, input: String, turnID: String, attachmentIDs: [String], replacesTurnID: String?,
        onFrame: @escaping @Sendable (ChatFrame) async -> Void) async throws
    func savedTurn(brainID: String) async throws -> SavedTurnInspection
    func requestSavedTurnStudioReview(brainID: String, review: SavedTurnStudioReview) async throws -> Bool
    func resumeTurn(brainID: String, saved: SavedTurnResume,
        onFrame: @escaping @Sendable (ChatFrame) async -> Void) async throws
    func steerBestWork(brainID: String, turnID: String, episodeID: String, branchIndex: Int?, text: String) async throws
    func toolReview(brainID: String, turnID: String, actionID: String) async throws -> MobileToolReview
    func outstandingToolReviews(brainID: String) async throws -> [MobileToolReviewReference]
    func resolveToolReview(brainID: String, turnID: String, review: MobileToolReview, approve: Bool) async throws -> String
    func listQuestions(brainID: String) async throws -> [MobileQuestion]
    func answerQuestion(brainID: String, question: MobileQuestion, optionIDs: [String], text: String?) async throws
    func instanceState(brainID: String, operation: String?, revision: Int?) async throws -> MobileInstanceState
    func resourceSettings(brainID: String, reviewed: MobileResourceSettings?, mode: String?, percent: Int?, context: Int?,
                          confirmedRamAutoIncrease: Bool?) async throws -> MobileResourceSettings
    func updateStorageBudget(brainID: String, reviewed: MobileResourceSettings, storage: MobileStorageBudget) async throws -> MobileResourceSettings
    func requestSpillDrives(brainID: String, reviewed: MobileResourceSettings) async throws -> MobileResourceSettings
    func hostSpillDirectories(brainID: String, path: String?, offset: Int?) async throws -> MobileHostFolderPage
    func authorizeSpillDirectories(brainID: String, reviewed: MobileResourceSettings, directories: [MobileHostFolderReview]) async throws -> MobileResourceSettings
    func acceleratorSettings(brainID: String, reviewed: MobileAcceleratorSettings?, allocation: MobileAcceleratorAllocation?) async throws -> MobileAcceleratorSettings
    func updateRegionalProjection(brainID: String, reviewed: MobileAcceleratorSettings,
                                  change: MobileRegionalProjectionChange) async throws -> MobileAcceleratorSettings
    func brainSettings(brainID: String, reviewed: MobileBrainSettings?, change: MobileBrainSettingChange?) async throws -> MobileBrainSettings
    func generatedMedia(brainID: String, cursor: String?) async throws -> MobileGeneratedMediaPage
    func downloadGeneratedMedia(brainID: String, artifact: MobileGeneratedArtifact) async throws -> MobileGeneratedMediaFile
    func brainMap(brainID: String, regionID: String?, cursor: String?, view: String?, moduleID: String?, row: Int?, ownerID: String?, subjectID: String?) async throws -> MobileBrainMapPage
    func recoveryPoints(brainID: String) async throws -> MobileRecoveryPoints
    func createRecoveryPoint(brainID: String, label: String) async throws
    func restoreRecoveryPoint(brainID: String, point: MobileRecoveryPoint, revision: Int) async throws
    func evolutionRuns(brainID: String) async throws -> [MobileEvolutionRun]
    func evolveOnHost(brainID: String, intent: MobileEvolutionIntent) async throws -> String
    func agentStatus(brainID: String) async throws -> MobileAgentStatus
    func reviewAgentMerge(brainID: String, childID: String) async throws -> MobileNativeMergeReview
    func controlAgent(brainID: String, intent: MobileAgentIntent) async throws -> String
    func cancel(brainID: String, turnID: String) async throws -> Int
    func pause(brainID: String, turnID: String) async throws -> Bool
    func uploadExperience(brainID: String, fileURL: URL, fileName: String, mimeType: String,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void) async throws -> UploadReceipt
    func uploadTaskFile(brainID: String, fileURL: URL, fileName: String, mimeType: String,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void) async throws -> MobileTaskFile
    func removeTaskFile(brainID: String, fileID: String) async throws
    func exportBackup(brainID: String, selection: MobileBackupSelection) async throws -> MobileBackupArtifact
    func importBackup(fileURL: URL) async throws -> String
    func buildOnHost(name: String, architecture: String, miniBpw: String?, personalized: Bool, selectionIDs: [String]) async throws -> String
    func stageBuildMaterial(fileURL: URL) async throws -> MobileBuildMaterial
    func listBuildMaterials() async throws -> [MobileBuildMaterial]
    func removeBuildMaterial(id: String) async throws
    func mergeOnHost(name: String, parentIDs: [String]) async throws -> MobileMergeResult
    func mergeOperations() async throws -> [MobileMergeOperation]
    func controlMerge(id: String, command: String) async throws -> MobileMergeOperation
}
