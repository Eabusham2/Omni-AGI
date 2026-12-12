import Foundation

final class GatewayClient: CompanionGateway, MobileLiveObservationGateway, MobileAccessGateway, MobileRouterActivityGateway, @unchecked Sendable {
    let endpoint: URL
    let pairingEndpoint: URL
    private let token: String?
    private let session: URLSession
    private let pinningDelegate: CertificatePinningDelegate?
    private let certificateSha256: String?

    init(endpoint: String, token: String? = nil) throws {
        let identity = try Self.endpointIdentity(endpoint)
        self.endpoint = identity.endpoint
        self.pairingEndpoint = identity.pairingEndpoint
        self.token = token
        self.certificateSha256 = identity.certificateSha256
        let delegate = CertificatePinningDelegate(fingerprint: identity.certificateSha256)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        self.pinningDelegate = delegate
        self.session = URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
    }

    static func normalizedEndpoint(_ value: String) throws -> URL {
        try endpointIdentity(value).pairingEndpoint
    }

    private static func endpointIdentity(_ value: String) throws -> CompanionEndpointIdentity {
        do { return try CompanionEndpointIdentity(value) }
        catch { throw GatewayError(status: nil, message: error.localizedDescription) }
    }

    func pair(code: String, deviceName: String) async throws -> PairedSession {
        guard code.range(of: #"^\d{6}$"#, options: .regularExpression) != nil else {
            throw GatewayError(status: nil, message: "Enter the six-digit pairing code.")
        }
        let value = try await requestJSON(
            path: "/v1/pair",
            method: "POST",
            body: ["code": code, "deviceName": deviceName],
            authorized: false
        )
        let (token, deviceID) = try Self.validatedPairingFields(value)
        let responseFingerprint = (value["certificateSha256"] as? String)?.lowercased()
        if let certificateSha256, responseFingerprint != certificateSha256 {
            throw GatewayError(status: 495, message: "Studio's pairing identity did not match the pinned TLS certificate.")
        }
        return PairedSession(
            endpoint: pairingEndpoint,
            token: token,
            deviceID: deviceID,
            certificateSha256: responseFingerprint
        )
    }

    func listBrains() async throws -> [BrainSummary] {
        let value = try await requestJSON(path: "/v1/brains", method: "GET", authorized: true)
        guard let raw = value["brains"] else { return [] }
        let data = try JSONSerialization.data(withJSONObject: raw)
        return try JSONDecoder().decode([BrainSummary].self, from: data)
    }

    func checkVoicePairing() async throws {
        var request = try makeRequest(path: "/v1/session", method: "GET", authorized: true)
        request.timeoutInterval = 5
        let (data, response) = try await session.data(for: request)
        try Self.ensureSuccess(response: response, data: data)
        let value = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        guard Self.safeInteger(value?["schemaVersion"]) == 1 else {
            throw GatewayError(status: nil, message: "Studio did not confirm the paired voice session.")
        }
    }

    func listMessages(brainID: String) async throws -> [GatewayMessage] {
        try await listMessagePage(brainID: brainID, beforeSequence: nil).messages
    }

    func listMessagePage(brainID: String, beforeSequence: Int? = nil) async throws -> MessagePage {
        if let beforeSequence, !(1...9_007_199_254_740_991).contains(beforeSequence) {
            throw GatewayError(status: nil, message: "The history cursor is invalid.")
        }
        let query = beforeSequence.map { "?beforeSequence=\($0)&limit=200" } ?? ""
        let value = try await requestJSON(
            path: "/v1/brains/\(Self.path(brainID))/messages\(query)",
            method: "GET",
            authorized: true
        )
        return try Self.validatedMessagePage(value, beforeSequence: beforeSequence)
    }

    static func validatedMessagePage(_ value: [String: Any], beforeSequence: Int?) throws -> MessagePage {
        guard let raw = value["messages"] else {
            throw GatewayError(status: nil, message: "Studio returned an incomplete history page.")
        }
        let data = try JSONSerialization.data(withJSONObject: raw)
        let messages = try JSONDecoder().decode([GatewayMessage].self, from: data)
        let hasOlder = value["hasOlder"] as? Bool ?? false
        let cursor = Self.safeInteger(value["nextBeforeSequence"])
        if hasOlder && (cursor == nil || cursor! < 1 || (beforeSequence != nil && cursor! >= beforeSequence!)) {
            throw GatewayError(status: nil, message: "Studio returned a non-advancing history cursor.")
        }
        return MessagePage(messages: messages, hasOlder: hasOlder, nextBeforeSequence: hasOlder ? cursor : nil)
    }

    func streamChat(
        brainID: String,
        input: String,
        turnID: String,
        attachmentIDs: [String],
        replacesTurnID: String?,
        onFrame: @escaping @Sendable (ChatFrame) async -> Void
    ) async throws {
        var body: [String: Any] = ["input": input, "turnId": turnID]
        if !attachmentIDs.isEmpty { body["attachmentIds"] = attachmentIDs }
        if let replacesTurnID { body["replacesTurnId"] = replacesTurnID }
        try await streamTurn(brainID: brainID, turnID: turnID, route: "chat",
            body: body, attachmentIDs: attachmentIDs, onFrame: onFrame)
    }

    func savedTurn(brainID: String) async throws -> SavedTurnInspection {
        let value = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/resume",
            method: "GET", body: nil, authorized: true)
        return try Self.validatedSavedTurn(value)
    }

    static func validatedSavedTurn(_ value: [String: Any]) throws -> SavedTurnInspection {
        let error = GatewayError(status: nil, message: "Studio returned an invalid saved-reply preview.")
        guard safeInteger(value["schemaVersion"]) == 1 else { throw error }
        if let rawReview = value["fileReview"] ?? value["turnReview"] ?? value["reconnectReview"] {
            guard value["resume"] is NSNull, let review = rawReview as? [String: Any],
                  let id = review["id"] as? String, UUID(uuidString: id)?.uuidString.lowercased() == id,
                  let disclosure = review["disclosure"] as? String,
                  let page = safeInteger(review["page"]), let count = safeInteger(review["pageCount"]), page > 0, count >= page,
                  let digest = review["pageSha256"] as? String, digest.range(of: #"^[a-f0-9]{64}$"#, options: .regularExpression) != nil else { throw error }
            let files = safeInteger(review["fileCount"])
            if value["fileReview"] != nil && (files == nil || files! < 1) { throw error }
            return .studioReview(SavedTurnStudioReview(id: id, fileCount: files, disclosure: disclosure,
                page: page, pageCount: count, pageSha256: digest, route: value["reconnectReview"] != nil ? "connection-review" : nil))
        }
        if value["resume"] is NSNull { return .none }
        guard let saved = value["resume"] as? [String: String],
              let turnId = saved["turnId"], let checkpointId = saved["checkpointId"] else { throw error }
        return .ready(SavedTurnResume(turnId: turnId, checkpointId: checkpointId, executionId: saved["executionId"]))
    }

    func requestSavedTurnStudioReview(brainID: String, review: SavedTurnStudioReview) async throws -> Bool {
        let route = review.isConnection ? "connection-review" : review.fileCount == nil ? "review" : "file-review"
        let expected = review.isConnection ? "reconnected" : "approved"
        var body: [String: Any] = ["reviewId": review.id]
        if let digest = review.pageSha256 { body["pageSha256"] = digest; body["confirmed"] = true }
        let value = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/resume/\(route)",
            method: "POST", body: body, authorized: true, timeout: 125)
        guard Self.safeInteger(value["schemaVersion"]) == 1, let decision = value["status"] as? String,
              [expected, "declined", "more"].contains(decision) else {
            throw GatewayError(status: nil, message: "Studio did not confirm the saved-reply review.")
        }
        return decision == expected
    }

    func resumeTurn(brainID: String, saved: SavedTurnResume,
        onFrame: @escaping @Sendable (ChatFrame) async -> Void
    ) async throws {
        var body = ["turnId": saved.turnId, "checkpointId": saved.checkpointId]
        if let executionId = saved.executionId { body["executionId"] = executionId }
        try await streamTurn(brainID: brainID, turnID: saved.turnId, route: "resume", body: body, onFrame: onFrame)
    }

    private func streamTurn(brainID: String, turnID: String, route: String, body: [String: Any], attachmentIDs: [String] = [],
        onFrame: @escaping @Sendable (ChatFrame) async -> Void
    ) async throws {
        var request = try makeRequest(
            path: "/v1/brains/\(Self.path(brainID))/\(route)",
            method: "POST",
            authorized: true
        )
        request.setValue("application/json; charset=utf-8", forHTTPHeaderField: "content-type")
        request.setValue("application/x-ndjson", forHTTPHeaderField: "accept")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (bytes, response) = try await session.bytes(for: request)
        try Self.ensureSuccess(response: response, data: nil)
        var receivedTerminal = false
        var receivedPrefix = false
        var receivedAttachmentBinding = false
        var lastSequence: Int?
        for try await line in bytes.lines {
            try Task.checkCancellation()
            guard !line.isEmpty, let data = line.data(using: .utf8) else { continue }
            guard !receivedTerminal else {
                throw GatewayError(status: nil, message: "Studio returned data after the turn's terminal frame.")
            }
            guard let frame = try Self.correlatedChatFrame(data, brainID: brainID,
                turnID: turnID, lastSequence: &lastSequence, allowResumePrefix: route == "resume",
                attachmentIDs: attachmentIDs) else { continue }
            if case .attachmentsBound = frame {
                guard !receivedTerminal, !receivedAttachmentBinding else {
                    throw GatewayError(status: nil, message: "Studio repeated the task file binding.")
                }
                receivedAttachmentBinding = true
            }
            if case .result = frame, !attachmentIDs.isEmpty, !receivedAttachmentBinding {
                throw GatewayError(status: nil, message: "Studio did not confirm the task file binding.")
            }
            if case .resumedPrefix(_, let reset) = frame {
                guard !receivedTerminal, reset != receivedPrefix else {
                    throw GatewayError(status: nil, message: "Studio returned the retained reply in the wrong order.")
                }
                receivedPrefix = true
            }
            await onFrame(frame)
            if frame.isTerminal { receivedTerminal = true }
        }
        try Self.requireTerminalFrame(receivedTerminal)
    }

    func pause(brainID: String, turnID: String) async throws -> Bool {
        let reply = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/chat/\(Self.path(turnID))/pause",
            method: "POST", authorized: true)
        return reply["requested"] as? Bool == true
    }

    func cancel(brainID: String, turnID: String) async throws -> Int {
        let value = try await requestJSON(
            path: "/v1/brains/\(Self.path(brainID))/chat/\(Self.path(turnID))/cancel",
            method: "POST",
            body: [:],
            authorized: true
        )
        return value["cancelled"] as? Int ?? 0
    }

    func steerBestWork(brainID: String, turnID: String, episodeID: String, branchIndex: Int?, text: String) async throws {
        var body: [String: Any] = ["episodeId": episodeID, "text": text]
        if let branchIndex { body["branchIndex"] = branchIndex }
        let value = try await requestJSON(
            path: "/v1/brains/\(Self.path(brainID))/chat/\(Self.path(turnID))/steer-best-work",
            method: "POST", body: body, authorized: true)
        guard value["accepted"] as? Bool == true else {
            throw GatewayError(status: nil, message: "Studio did not accept this direction.")
        }
    }

    private func toolReviewPath(brainID: String, turnID: String, actionID: String) -> String {
        "/v1/brains/\(Self.path(brainID))/chat/\(Self.path(turnID))/tool-review/\(Self.path(actionID))"
    }

    func toolReview(brainID: String, turnID: String, actionID: String) async throws -> MobileToolReview {
        let reply = try await requestJSON(path: toolReviewPath(brainID: brainID, turnID: turnID, actionID: actionID),
            method: "GET", authorized: true)
        let review = try JSONDecoder().decode(MobileToolReview.self, from: JSONSerialization.data(withJSONObject: reply))
        guard review.actionEventId == actionID else { throw GatewayError(status: nil, message: "Studio returned another tool review.") }
        return review
    }

    func outstandingToolReviews(brainID: String) async throws -> [MobileToolReviewReference] {
        let reply = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/tool-reviews", method: "GET", authorized: true)
        guard Self.safeInteger(reply["schemaVersion"]) == 1, let values = reply["reviews"] else {
            throw GatewayError(status: nil, message: "Studio returned an invalid tool review list.")
        }
        return try JSONDecoder().decode([MobileToolReviewReference].self, from: JSONSerialization.data(withJSONObject: values))
    }

    func resolveToolReview(brainID: String, turnID: String, review: MobileToolReview, approve: Bool) async throws -> String {
        let reply = try await requestJSON(path: toolReviewPath(brainID: brainID, turnID: turnID, actionID: review.actionEventId),
            method: "POST", body: ["reviewId": review.reviewId, "choice": approve ? "approve" : "decline"], authorized: true)
        guard let state = reply["state"] as? String else { throw GatewayError(status: nil, message: "Studio did not confirm this decision.") }
        return state
    }

    func recoveryPoints(brainID: String) async throws -> MobileRecoveryPoints {
        let route = "/v1/brains/\(Self.path(brainID))/recovery-points"
        let reply = try await requestJSON(path: route, method: "GET", authorized: true)
        let points = try JSONDecoder().decode(MobileRecoveryPoints.self, from: JSONSerialization.data(withJSONObject: reply))
        guard points.schemaVersion == 1 else { throw GatewayError(status: nil, message: "Incompatible Recovery Point list.") }
        return points
    }

    func createRecoveryPoint(brainID: String, label: String) async throws {
        let reply = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/recovery-points", method: "POST",
            body: ["label": label], authorized: true)
        guard Self.safeInteger(reply["schemaVersion"]) == 1, reply["point"] is [String: Any] else {
            throw GatewayError(status: nil, message: "Studio did not confirm the new Recovery Point.")
        }
    }

    func restoreRecoveryPoint(brainID: String, point: MobileRecoveryPoint, revision: Int) async throws {
        let reply = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/recovery-points/\(Self.path(point.id))/restore",
            method: "POST", body: ["checksum": point.checksum, "revision": revision], authorized: true)
        guard reply["restored"] as? String == point.id else {
            throw GatewayError(status: nil, message: "Studio did not confirm the Recovery Point restore.")
        }
    }

    func evolutionRuns(brainID: String) async throws -> [MobileEvolutionRun] {
        let value = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/evolution", method: "GET", authorized: true)
        guard Self.safeInteger(value["schemaVersion"]) == 1, value["brainId"] as? String == brainID,
              let runs = value["runs"] as? [[String: Any]], runs.count <= 100 else {
            throw GatewayError(status: nil, message: "Studio returned a different or invalid Evolution list.")
        }
        return try JSONDecoder().decode([MobileEvolutionRun].self, from: JSONSerialization.data(withJSONObject: runs))
    }

    func evolveOnHost(brainID: String, intent: MobileEvolutionIntent) async throws -> String {
        var body: [String: Any] = ["confirmed": true]
        switch intent {
        case let .start(mode, objective, text):
            body["command"] = mode.rawValue
            if mode != .nap { body["objective"] = objective }
            if mode == .train { body["text"] = text }
        case let .control(action, run):
            body["command"] = action.rawValue
            body["candidateId"] = run.candidateId
            body["revision"] = run.revision
        }
        let value = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/evolution", method: "POST", body: body, authorized: true)
        let mismatch = GatewayError(status: nil, message: "Studio did not confirm the exact Evolution operation.")
        guard Self.safeInteger(value["schemaVersion"]) == 1, value["brainId"] as? String == brainID,
              let runID = value["runId"] as? String, !runID.isEmpty else { throw mismatch }
        switch intent {
        case .start: return "Run saved on Studio. Refresh to follow its outcome."
        case let .control(_, run):
            guard runID == run.runId, value["candidateId"] as? String == run.candidateId,
                  let state = value["state"] as? String else { throw mismatch }
            return "\(MobileEvolutionRun.label(for: state)) on Studio."
        }
    }

    private static func agentID(_ value: String) -> Bool {
        value.range(of: #"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\z"#, options: .regularExpression) != nil
    }

    static func validatedAgentStatus(_ value: [String: Any], brainID: String) throws -> MobileAgentStatus {
        let decoded = try JSONDecoder().decode(MobileAgentStatus.self, from: JSONSerialization.data(withJSONObject: value))
        let children = Set(decoded.native.map(\.id))
        guard decoded.schemaVersion == 1, decoded.brainId == brainID,
              children.count == decoded.native.count, !children.contains(brainID), children.allSatisfy(agentID),
              decoded.jobs.count <= 100, decoded.helpers.count <= 100,
              Set(decoded.jobs.map(\.id)).count == decoded.jobs.count, Set(decoded.helpers.map(\.id)).count == decoded.helpers.count,
              decoded.jobs.allSatisfy({ agentID($0.id) && children.contains($0.childId) &&
                  ($0.kind == "message" || $0.kind == "merge" && (!$0.canStop || ["queued", "previewing"].contains($0.state))) }),
              decoded.helpers.allSatisfy({ agentID($0.id) && ["assistant", "reviewer"].contains($0.channel) }),
              decoded.forkReview.map({ decoded.canMessage && agentID($0.id) && !$0.expiresAt.isEmpty }) ?? true else {
            throw GatewayError(status: nil, message: "Studio returned a different or invalid agent list.")
        }
        return decoded
    }

    static func confirmedAgentRequest(_ intent: MobileAgentIntent) throws -> [String: Any] {
        let invalid = GatewayError(status: nil, message: "Choose the exact agent and enter a nonempty message of up to 4096 UTF-8 bytes when needed.")
        switch intent {
        case let .createFork(reviewID, name):
            let reviewed = name.trimmingCharacters(in: .whitespacesAndNewlines)
            guard agentID(reviewID), !reviewed.isEmpty, name.utf16.count <= 120,
                  !name.unicodeScalars.contains(where: { $0.value < 32 || $0.value == 127 }) else {
                throw GatewayError(status: nil, message: "Refresh agent status and enter a fork name of up to 120 characters.")
            }
            return ["command": "create-native-fork", "confirmed": true, "reviewId": reviewID, "name": reviewed]
        case let .message(childID, requestID, text):
            let reviewed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard agentID(childID), agentID(requestID), !reviewed.isEmpty, !reviewed.contains("\0"), reviewed.utf8.count <= 4096 else {
                throw invalid
            }
            return ["command": "message-native", "confirmed": true, "childId": childID, "requestId": requestID, "text": reviewed]
        case let .stopMessage(jobID):
            guard agentID(jobID) else { throw invalid }
            return ["command": "stop-native-message", "confirmed": true, "jobId": jobID]
        case let .confirmMerge(reviewID, childID):
            guard agentID(reviewID), agentID(childID) else { throw invalid }
            return ["command": "confirm-native-merge", "confirmed": true, "reviewId": reviewID, "childId": childID]
        case let .stopMerge(jobID):
            guard agentID(jobID) else { throw invalid }
            return ["command": "stop-native-merge", "confirmed": true, "jobId": jobID]
        case let .stopHelper(helperID):
            guard agentID(helperID) else { throw invalid }
            return ["command": "stop-helper", "confirmed": true, "helperId": helperID]
        }
    }

    func agentStatus(brainID: String) async throws -> MobileAgentStatus {
        let value = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/agents", method: "GET", authorized: true)
        return try Self.validatedAgentStatus(value, brainID: brainID)
    }

    func reviewAgentMerge(brainID: String, childID: String) async throws -> MobileNativeMergeReview {
        let mismatch = GatewayError(status: nil, message: "Studio did not confirm an exact merge review for this fork.")
        guard Self.agentID(childID), childID != brainID else { throw mismatch }
        let value = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/agents", method: "POST",
            body: ["command": "review-native-merge", "confirmed": true, "childId": childID], authorized: true)
        guard Self.safeInteger(value["schemaVersion"]) == 1, value["brainId"] as? String == brainID,
              let review = value["review"] as? [String: Any] else { throw mismatch }
        let decoded = try JSONDecoder().decode(MobileNativeMergeReview.self, from: JSONSerialization.data(withJSONObject: review))
        guard Self.agentID(decoded.id), decoded.parentId == brainID, decoded.childId == childID, decoded.sourceRetained,
              !decoded.weightsAveraged, decoded.canApply == (decoded.conflicts == 0 && decoded.learnedMiniRoles != 0),
              [decoded.newConcepts, decoded.newIdeas, decoded.newSynapses, decoded.newEvidence, decoded.newFiles,
               decoded.fileBytes, decoded.retainedContextAdded, decoded.conflicts, decoded.learnedMiniRoles ?? 0].allSatisfy({ $0 >= 0 }) else { throw mismatch }
        return decoded
    }

    func controlAgent(brainID: String, intent: MobileAgentIntent) async throws -> String {
        let request = try Self.confirmedAgentRequest(intent)
        let value = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/agents", method: "POST",
            body: request, authorized: true)
        let mismatch = GatewayError(status: nil, message: "Studio did not confirm the selected agent operation.")
        guard Self.safeInteger(value["schemaVersion"]) == 1, value["brainId"] as? String == brainID else { throw mismatch }
        switch intent {
        case .createFork:
            guard let fork = value["fork"] as? [String: Any], let id = fork["id"] as? String, id != brainID,
                  Self.agentID(id), fork["parentId"] as? String == brainID,
                  let name = fork["name"] as? String, name == request["name"] as? String else { throw mismatch }
            return "Saved “\(name)” on Studio without loading it."
        case let .message(childID, _, _):
            guard let job = value["job"] as? [String: Any], job["kind"] as? String == "message",
                  job["childId"] as? String == childID, let state = job["state"] as? String else { throw mismatch }
            return "Fork task: \(state.capitalized) on Studio."
        case let .stopMessage(jobID):
            guard let job = value["job"] as? [String: Any], job["kind"] as? String == "message",
                  job["id"] as? String == jobID, let state = job["state"] as? String else { throw mismatch }
            return state == "sending" ? "Stop requested. Refresh for the final task status." : "Fork task: \(state.capitalized) on Studio."
        case let .confirmMerge(_, childID):
            guard let job = value["job"] as? [String: Any], job["kind"] as? String == "merge",
                  job["childId"] as? String == childID, let state = job["state"] as? String else { throw mismatch }
            return "Learned-state merge: \(state.capitalized) on Studio."
        case let .stopMerge(jobID):
            guard let job = value["job"] as? [String: Any], job["kind"] as? String == "merge",
                  job["id"] as? String == jobID, let state = job["state"] as? String else { throw mismatch }
            return state == "previewing" ? "Stop requested. Refresh for the final merge status." : "Learned-state merge: \(state.capitalized) on Studio."
        case let .stopHelper(helperID):
            guard let helper = value["helper"] as? [String: Any], helper["id"] as? String == helperID,
                  let state = helper["state"] as? String else { throw mismatch }
            return "Helper: \(state.capitalized) on Studio."
        }
    }

    func brainMap(brainID: String, regionID: String?, cursor: String?, view: String?, moduleID: String?, row: Int?, ownerID: String?,
                  subjectID: String?) async throws -> MobileBrainMapPage {
        var path = URLComponents()
        path.percentEncodedPath = "/v1/brains/\(Self.path(brainID))/map"
        let items = [regionID.map { URLQueryItem(name: "regionId", value: $0) }, cursor.map { URLQueryItem(name: "cursor", value: $0) },
                     view.map { URLQueryItem(name: "view", value: $0) }, moduleID.map { URLQueryItem(name: "moduleId", value: $0) },
                     row.map { URLQueryItem(name: "row", value: String($0)) },
                     ownerID.map { URLQueryItem(name: "ownerId", value: $0) },
                     subjectID.map { URLQueryItem(name: "subjectId", value: $0) }]
            .compactMap { $0 }
        if !items.isEmpty { path.queryItems = items }
        guard let route = path.string else { throw GatewayError(status: nil, message: "Invalid Brain Map request.") }
        let reply = try await requestJSON(path: route, method: "GET", authorized: true)
        let page = try JSONDecoder().decode(MobileBrainMapPage.self, from: JSONSerialization.data(withJSONObject: reply))
        let fencedRow = subjectID != nil && (view == "connections" || view == "controls")
        guard page.schemaVersion == 1, (page.view ?? "topology") == (view ?? "topology"),
              page.ownerId == ownerID, page.subjectId == subjectID,
              (!fencedRow && view != "rows") || page.moduleId == moduleID,
              !fencedRow || page.row == row else {
            throw GatewayError(status: nil, message: "Studio returned an incompatible Brain Map.")
        }
        return page
    }

    func startRouterActivity(brainID: String, start: Int, count: Int, contactOffset: Int?, contactPageSize: Int?) async throws -> MobileRouterActivityPage {
        var payload: [String: Any] = ["start": start, "count": count]
        if let contactOffset {
            payload["transmissions"] = true; payload["contactOffset"] = contactOffset
            if let contactPageSize, contactPageSize != 16 { payload["contactPageSize"] = contactPageSize }
        }
        return try await routerActivity(brainID: brainID, captureID: nil, viewport: payload)
    }

    func readRouterActivity(brainID: String, captureID: String, direction: MobileRouterContactDirection?) async throws -> MobileRouterActivityPage {
        try await routerActivity(brainID: brainID, captureID: captureID, viewport: direction.map { ["direction": $0.rawValue] })
    }

    func stopRouterActivity(brainID: String, captureID: String) async throws {
        _ = try await requestJSON(path: routerActivityPath(brainID: brainID, captureID: captureID), method: "DELETE",
            authorized: true, timeout: 8)
    }

    private func routerActivityPath(brainID: String, captureID: String?) -> String {
        "/v1/brains/\(Self.path(brainID))/map/activity" + (captureID.map { "/\(Self.path($0))" } ?? "")
    }

    private func routerActivity(brainID: String, captureID: String?, viewport: [String: Any]? = nil) async throws -> MobileRouterActivityPage {
        let reply = try await requestJSON(path: routerActivityPath(brainID: brainID, captureID: captureID),
            method: viewport == nil ? "GET" : "POST", body: viewport, authorized: true, timeout: 8)
        let page = try JSONDecoder().decode(MobileRouterActivityPage.self, from: JSONSerialization.data(withJSONObject: reply))
        guard page.schemaVersion == 1, page.brainId == brainID, captureID == nil || captureID == page.captureId,
              page.captureId == nil || page.captureId.flatMap(UUID.init(uuidString:)) != nil,
              !page.active || (page.available && page.captureId != nil && page.channelCount > 0),
              (0...64).contains(page.channelCount), page.channelStart >= 0, page.channelStart <= Int.max - page.channelCount,
              page.droppedFrames >= 0, page.frames.count <= 64, page.frames.allSatisfy({ frame in
                  page.available && frame.sequence > 0 && frame.observedAtUnix.isFinite &&
                  (0..<8.64e12).contains(frame.observedAtUnix) && frame.spikes.count == page.channelCount &&
                  frame.spikes.allSatisfy { $0 == 0 || $0 == 1 }
              }) else {
            throw GatewayError(status: nil, message: "Studio returned an incompatible router activity page.")
        }
        if let observed = page.transmissions {
            let range = page.channelStart..<(page.channelStart + page.channelCount)
            if let window = observed.window {
                guard observed.available, (0...65535).contains(window.offset), (0...128).contains(window.count),
                      window.total >= window.offset + window.count, window.hasPrevious == (window.offset > 0) else {
                    throw GatewayError(status: nil, message: "Studio returned an incompatible contact window.")
                }
            }
            guard observed.droppedRecords >= 0, observed.events.count <= 24,
                  observed.events.allSatisfy({ event in
                      event.sequence > 0 && event.observedAtUnix.isFinite && (0..<8.64e12).contains(event.observedAtUnix) &&
                      range.contains(event.sourceChannel) && range.contains(event.targetChannel) && event.effectiveContribution.isFinite &&
                      event.classification == (event.effectiveContribution > 0 ? "excitatory" : event.effectiveContribution < 0 ? "inhibitory" : "zero")
                  }) else {
                throw GatewayError(status: nil, message: "Studio returned an incompatible contact activity page.")
            }
        }
        return page
    }

    func resourceSettings(brainID: String, reviewed: MobileResourceSettings?, mode: String?, percent: Int?, context: Int?,
                          confirmedRamAutoIncrease: Bool?) async throws -> MobileResourceSettings {
        var body: [String: Any]?
        if let reviewed, let mode, let percent, let context {
            body = reviewed.updatePayload(mode: mode, percent: percent, context: context, confirmedRamAutoIncrease: confirmedRamAutoIncrease)
        }
        let value = try await requestResourceSettings(brainID: brainID, body: body)
        return try Self.validatedResourceSettings(value, expectedRamAutoIncrease: body?["ramAutoIncrease"] as? Bool)
    }

    private func requestResourceSettings(brainID: String, body: [String: Any]?) async throws -> [String: Any] {
        try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/resources",
            method: body == nil ? "GET" : "POST", body: body, authorized: true)
    }

    static func validatedResourceSettings(_ value: [String: Any], expectedRamAutoIncrease: Bool? = nil,
                                          expectedStorage: MobileStorageBudget? = nil) throws -> MobileResourceSettings {
        let result = try JSONDecoder().decode(MobileResourceSettings.self, from: JSONSerialization.data(withJSONObject: value))
        guard result.schemaVersion == 1 else { throw GatewayError(status: nil, message: "Incompatible resource settings.") }
        if let expectedRamAutoIncrease, result.ramAutoIncrease != expectedRamAutoIncrease {
            throw GatewayError(status: nil, message: "Studio did not confirm the RAM auto-increase change. Refresh to review saved settings.")
        }
        if let expectedStorage {
            guard let storage = result.storage, storage.mode == expectedStorage.mode,
                  expectedStorage.mode == .auto || storage.bytes == expectedStorage.bytes,
                  expectedStorage.spillEnabled == nil || storage.spillEnabled == expectedStorage.spillEnabled,
                  expectedStorage.automaticIncrease == nil || storage.automaticIncrease == expectedStorage.automaticIncrease else {
                throw GatewayError(status: nil, message: "Studio did not confirm the exact storage settings. Refresh to review saved settings.")
            }
        }
        return result
    }

    static func confirmedStorageBudgetUpdate(_ reviewed: MobileResourceSettings, storage: MobileStorageBudget) throws -> [String: Any] {
        guard let current = reviewed.storage, reviewed.configSha256.range(of: #"^[a-f0-9]{64}$"#, options: .regularExpression) != nil else {
            throw GatewayError(status: nil, message: "Review the current storage budget on Studio before applying.")
        }
        guard storage.valid, storage.mode == .manual || storage.bytes == current.bytes,
              storage.automaticIncrease == nil || current.automaticIncrease != nil else {
            throw GatewayError(status: nil, message: "Use the reviewed Auto amount or a positive whole number of bytes for Manual.")
        }
        guard storage.spillEnabled == nil || current.spillEnabled != nil,
              (storage.spillEnabled ?? current.spillEnabled) != false || storage.automaticIncrease != true,
              storage.spillEnabled != false || storage.automaticIncrease == current.automaticIncrease.map({ _ in false }) else {
            throw GatewayError(status: nil, message: "Review spill storage on Studio. Turning spill off also turns off automatic storage increases.")
        }
        var budget: [String: Any] = ["mode": storage.mode.rawValue, "bytes": storage.bytes]
        if let automaticIncrease = storage.automaticIncrease { budget["automaticIncrease"] = automaticIncrease }
        if let spillEnabled = storage.spillEnabled { budget["spillEnabled"] = spillEnabled }
        return ["configSha256": reviewed.configSha256, "confirmed": true, "storage": budget]
    }

    func updateStorageBudget(brainID: String, reviewed: MobileResourceSettings, storage: MobileStorageBudget) async throws -> MobileResourceSettings {
        let body = try Self.confirmedStorageBudgetUpdate(reviewed, storage: storage)
        let value = try await requestResourceSettings(brainID: brainID, body: body)
        return try Self.validatedResourceSettings(value, expectedStorage: storage)
    }

    static func confirmedSpillDriveRequest(_ reviewed: MobileResourceSettings) throws -> [String: Any] {
        guard reviewed.canRequestSpillDrives,
              reviewed.configSha256.range(of: #"^[a-f0-9]{64}$"#, options: .regularExpression) != nil else {
            throw GatewayError(status: nil, message: "Review the current Studio resources before requesting spill drives.")
        }
        return ["configSha256": reviewed.configSha256, "confirmed": true, "requestSpillDrives": true]
    }

    static func validatedSpillDriveRequestReceipt(_ value: [String: Any], reviewed: MobileResourceSettings) throws -> MobileResourceSettings {
        let result = try Self.validatedResourceSettings(value, expectedStorage: reviewed.storage)
        // A first drive grant can materialize previously absent device options as disabled defaults.
        let spillPolicyUnchanged = (result.storage?.spillEnabled ?? false) == (reviewed.storage?.spillEnabled ?? false)
            && (result.storage?.automaticIncrease ?? false) == (reviewed.storage?.automaticIncrease ?? false)
        guard result.configSha256.range(of: #"^[a-f0-9]{64}$"#, options: .regularExpression) != nil,
              result.configSha256 != reviewed.configSha256, result.mode == reviewed.mode, result.percent == reviewed.percent,
              result.contextTokens == reviewed.contextTokens, result.ramAutoIncrease == reviewed.ramAutoIncrease,
              reviewed.storage == nil || spillPolicyUnchanged else {
            throw GatewayError(status: nil, message: "Studio did not confirm the spill-drive request. Refresh to review saved settings.")
        }
        return result
    }

    func requestSpillDrives(brainID: String, reviewed: MobileResourceSettings) async throws -> MobileResourceSettings {
        let body = try Self.confirmedSpillDriveRequest(reviewed)
        let value = try await requestResourceSettings(brainID: brainID, body: body)
        return try Self.validatedSpillDriveRequestReceipt(value, reviewed: reviewed)
    }

    func hostSpillDirectories(brainID: String, path: String?, offset: Int?) async throws -> MobileHostFolderPage {
        var parts = URLComponents()
        parts.queryItems = [path.map { URLQueryItem(name: "path", value: $0) }, offset.map { URLQueryItem(name: "offset", value: String($0)) }].compactMap { $0 }
        let value = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/resources/spill-directories?" + (parts.percentEncodedQuery ?? ""),
            method: "GET", body: nil, authorized: true)
        let page = try JSONDecoder().decode(MobileHostFolderPage.self, from: JSONSerialization.data(withJSONObject: value))
        guard page.schemaVersion == 1, page.brainId == brainID, !page.path.isEmpty,
              page.review.pathSha256.range(of: #"^[a-f0-9]{64}$"#, options: .regularExpression) != nil else {
            throw GatewayError(status: nil, message: "The host did not return an exact folder review.")
        }
        return page
    }

    func authorizeSpillDirectories(brainID: String, reviewed: MobileResourceSettings, directories: [MobileHostFolderReview]) async throws -> MobileResourceSettings {
        guard !directories.isEmpty else { throw GatewayError(status: nil, message: "Select at least one host folder.") }
        var body = try Self.confirmedSpillDriveRequest(reviewed)
        body["spillDirectories"] = directories.map { ["reviewId": $0.reviewID, "pathSha256": $0.pathSha256] }
        return try Self.validatedSpillDriveRequestReceipt(await requestResourceSettings(brainID: brainID, body: body), reviewed: reviewed)
    }

    static func validatedAcceleratorSettings(_ value: [String: Any],
                                             expectedRegionalProjection: MobileRegionalProjectionChange? = nil) throws -> MobileAcceleratorSettings {
        let result = try JSONDecoder().decode(MobileAcceleratorSettings.self, from: JSONSerialization.data(withJSONObject: value))
        guard result.schemaVersion == 1, result.configSha256.range(of: #"^[a-f0-9]{64}$"#, options: .regularExpression) != nil,
              result.regionalProjection?.valid != false,
              Set(result.devices.map(\.id)).count == result.devices.count,
              result.devices.allSatisfy({ device in
                  !device.id.isEmpty && device.id == device.allocation.deviceId && ["gpu", "npu", "tpu", "lpu"].contains(device.kind)
                      && ["auto", "manual"].contains(device.allocation.mode) && (1...100).contains(device.allocation.percent)
              }) else { throw GatewayError(status: nil, message: "Studio returned invalid accelerator settings.") }
        if let expectedRegionalProjection, result.regionalProjection?.matches(expectedRegionalProjection) != true {
            let review = expectedRegionalProjection.deviceIds == nil ? "regional projections" : "regional projections and fixed devices"
            throw GatewayError(status: nil, message: "Studio did not confirm the exact \(review). Refresh to review the saved settings.")
        }
        return result
    }

    static func confirmedAcceleratorUpdate(_ reviewed: MobileAcceleratorSettings,
                                           allocation: MobileAcceleratorAllocation) throws -> [String: Any] {
        guard reviewed.devices.contains(where: { $0.id == allocation.deviceId }),
              ["auto", "manual"].contains(allocation.mode), (1...100).contains(allocation.percent),
              let percent = Int(exactly: allocation.percent) else {
            throw GatewayError(status: nil, message: "Choose a reviewed accelerator and a whole-number share from 1 to 100%.")
        }
        guard !allocation.autoIncrease || reviewed.allowAutomaticIncrease == true else {
            throw GatewayError(status: nil, message: "This brain uses a fixed accelerator memory ceiling.")
        }
        let row: [String: Any] = ["deviceId": allocation.deviceId, "enabled": allocation.enabled, "mode": allocation.mode,
                                  "percent": percent, "autoIncrease": allocation.autoIncrease]
        return ["configSha256": reviewed.configSha256, "confirmed": true, "allocation": row]
    }

    static func confirmedRegionalProjectionUpdate(_ reviewed: MobileAcceleratorSettings,
                                                  change: MobileRegionalProjectionChange) throws -> [String: Any] {
        guard let projection = reviewed.regionalProjection, projection.valid else {
            throw GatewayError(status: nil, message: "Studio did not offer Mini regional projections for this brain.")
        }
        guard projection.allows(change) else {
            let message = change.deviceIds == nil ? "Choose only original regions and fixed devices reviewed on Studio."
                : "Use reviewed fixed devices. Assign each selected device a region, or keep at most one device while the restriction is off."
            throw GatewayError(status: nil, message: message)
        }
        var payload: [String: Any] = ["enabled": change.enabled,
            "routes": change.routes.map { ["regionId": $0.regionId, "deviceId": $0.deviceId] }]
        if let deviceIds = change.deviceIds { payload["deviceIds"] = deviceIds }
        return ["configSha256": reviewed.configSha256, "confirmed": true, "regionalProjection": payload]
    }

    private func requestAcceleratorSettings(brainID: String, body: [String: Any]?) async throws -> [String: Any] {
        try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/accelerators",
            method: body == nil ? "GET" : "POST", body: body, authorized: true)
    }

    func acceleratorSettings(brainID: String, reviewed: MobileAcceleratorSettings?,
                             allocation: MobileAcceleratorAllocation?) async throws -> MobileAcceleratorSettings {
        var body: [String: Any]?
        if let allocation {
            guard let reviewed else { throw GatewayError(status: nil, message: "Review the current accelerator settings first.") }
            body = try Self.confirmedAcceleratorUpdate(reviewed, allocation: allocation)
        }
        let value = try await requestAcceleratorSettings(brainID: brainID, body: body)
        let result = try Self.validatedAcceleratorSettings(value)
        if let allocation, !result.devices.contains(where: { $0.allocation == allocation }) {
            throw GatewayError(status: nil, message: "Studio did not confirm the exact allocation. Refresh to review the saved settings.")
        }
        return result
    }

    func updateRegionalProjection(brainID: String, reviewed: MobileAcceleratorSettings,
                                  change: MobileRegionalProjectionChange) async throws -> MobileAcceleratorSettings {
        let body = try Self.confirmedRegionalProjectionUpdate(reviewed, change: change)
        let value = try await requestAcceleratorSettings(brainID: brainID, body: body)
        return try Self.validatedAcceleratorSettings(value, expectedRegionalProjection: change)
    }

    private func accessRoute(_ brainID: String) -> String { "/v1/brains/\(Self.path(brainID))/access" }

    func inspectAccess(brainID: String) async throws -> MobileAccessSnapshot {
        let body = try await requestJSON(path: accessRoute(brainID), method: "GET", authorized: true)
        return try Self.validatedAccessSnapshot(body, brainID: brainID)
    }

    static func validatedAccessSnapshot(_ body: [String: Any], brainID: String) throws -> MobileAccessSnapshot {
        let value = try JSONDecoder().decode(MobileAccessSnapshot.self, from: JSONSerialization.data(withJSONObject: body))
        guard value.schemaVersion == 1, value.brainId == brainID, value.policyRevision > 0,
              body["agentFamily"] == nil || value.agentFamily?.valid == true,
              body["mcpConnectionNames"] == nil || value.mcpConnectionNames?.valid == true,
              body["studioInterface"] == nil || value.studioInterface?.valid == true,
              body["questionTimeout"] == nil || value.questionTimeout?.valid == true,
              value.plugins.allSatisfy(\.valid) else { throw MobileAccessSnapshot.invalid }
        if let reviewed = body["googleWorkspaceSignIn"] {
            guard let metadata = reviewed as? [String: Any], Set(metadata.keys) == ["revision"],
                  let signIn = value.googleWorkspaceSignIn, MobileAccessPlugin.validHash(signIn.revision) else { throw MobileAccessSnapshot.invalid }
        }
        return value
    }

    func inspectPluginAccess(brainID: String, pluginID: String) async throws -> MobilePluginAccess {
        let body = try await requestJSON(path: accessRoute(brainID) + "/plugins/" + Self.path(pluginID), method: "GET", authorized: true)
        let value = try JSONDecoder().decode(MobilePluginAccess.self, from: JSONSerialization.data(withJSONObject: body))
        guard value.schemaVersion == 1, value.brainId == brainID, value.plugin.pluginId == pluginID, value.plugin.valid,
              value.policyRevision > 0, (value.instanceRevision ?? 1) > 0,
              value.versions.allSatisfy({ MobileAccessPlugin.validHash($0.contentSha256) }),
              Set(value.capabilities.map(\.toolId)).count == value.capabilities.count,
              Set(value.tools.map(\.toolId)).count == value.tools.count else { throw MobileAccessSnapshot.invalid }
        return value
    }

    func requestAccessChange(brainID: String, change: MobileAccessChange) async throws -> Bool {
        if case let .googleWorkspaceSignIn(revision) = change, !MobileAccessPlugin.validHash(revision) {
            throw MobileAccessSnapshot.invalid
        }
        let value = try await requestJSON(path: accessRoute(brainID), method: "POST", body: change.body, authorized: true)
        guard value["schemaVersion"] as? Int == 1, value["brainId"] as? String == brainID,
              let state = value["state"] as? String, ["applied", "declined"].contains(state) else { throw MobileAccessSnapshot.invalid }
        return state == "applied"
    }

    func reviewedAccessChange(brainID: String, change: MobileAccessChange,
        review: @Sendable (MobileAccessReviewPage) async -> Bool) async throws -> Bool {
        let value = try await reviewedAccessResponse(brainID: brainID, body: change.body, review: review)
        guard let state = value["state"] as? String, ["applied", "declined"].contains(state) else { throw MobileAccessSnapshot.invalid }
        return state == "applied"
    }

    private func reviewedAccessResponse(brainID: String, body: [String: Any],
        review: @Sendable (MobileAccessReviewPage) async -> Bool) async throws -> [String: Any] {
        var value = try await requestJSON(path: accessRoute(brainID), method: "POST", body: body, authorized: true)
        while true {
            try Task.checkCancellation()
            guard value["schemaVersion"] as? Int == 1, value["brainId"] as? String == brainID,
                  let state = value["state"] as? String else { throw MobileAccessSnapshot.invalid }
            if ["applied", "declined", "inspected"].contains(state) { return value }
            guard state == "review-required", let row = value["review"] as? [String: Any] else { throw MobileAccessSnapshot.invalid }
            let page = try JSONDecoder().decode(MobileAccessReviewPage.self, from: JSONSerialization.data(withJSONObject: row))
            guard page.valid else { throw MobileAccessSnapshot.invalid }
            let confirmed = await review(page)
            try Task.checkCancellation()
            value = try await requestJSON(path: accessRoute(brainID), method: "POST", body: ["kind": "confirm-review",
                "reviewId": page.id, "pageSha256": page.pageSha256, "confirmed": confirmed], authorized: true)
        }
    }

    func advancedSettings(brainID: String) async throws -> [MobileAdvancedSettingOperation] {
        let value = try await requestJSON(path: accessRoute(brainID) + "/settings", method: "GET", authorized: true)
        guard value["schemaVersion"] as? Int == 1, value["brainId"] as? String == brainID,
              let catalog = value["catalog"] as? [String: Any], let operations = catalog["operations"] as? [[String: Any]] else { throw MobileAccessSnapshot.invalid }
        return try operations.map { row in
            guard let id = row["id"] as? String, !id.isEmpty, let label = row["label"] as? String,
                  let scope = row["scope"] as? String, let mutates = row["mutates"] as? Bool,
                  let schema = row["inputSchema"] as? [String: Any] else { throw MobileAccessSnapshot.invalid }
            return MobileAdvancedSettingOperation(id: id, label: label, scope: scope, mutates: mutates,
                inputSchema: String(decoding: try JSONSerialization.data(withJSONObject: schema, options: [.prettyPrinted, .sortedKeys]), as: UTF8.self))
        }
    }

    func runAdvancedSetting(brainID: String, operation: MobileAdvancedSettingOperation, argumentsJSON: String,
        review: @Sendable (MobileAccessReviewPage) async -> Bool) async throws -> String {
        guard let args = try JSONSerialization.jsonObject(with: Data(argumentsJSON.utf8)) as? [String: Any] else { throw MobileAccessSnapshot.invalid }
        let value = try await reviewedAccessResponse(brainID: brainID, body: ["kind": "studio-setting", "operation": operation.id,
            "action": operation.mutates ? "change" : "inspect", "arguments": args], review: review)
        return String(decoding: try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys]), as: UTF8.self)
    }

    func pluginSource(brainID: String, pluginID: String, contentSha256: String) async throws -> String {
        guard MobileAccessPlugin.validHash(contentSha256) else { throw MobileAccessSnapshot.invalid }
        let value = try await requestJSON(path: accessRoute(brainID) + "/plugins/" + Self.path(pluginID) + "/source?contentSha256=" + contentSha256,
            method: "GET", authorized: true)
        guard value["schemaVersion"] as? Int == 1, value["brainId"] as? String == brainID,
              value["contentSha256"] as? String == contentSha256, let source = value["source"] as? String else { throw MobileAccessSnapshot.invalid }
        return source
    }

    private func companionAuthentication(_ value: [String: Any], brainID: String) throws -> MobileCompanionAuthentication {
        guard value["schemaVersion"] as? Int == 1, value["brainId"] as? String == brainID,
              let body = (value["authentication"] as? [String: Any]) ?? ((value["result"] as? [String: Any])?["authentication"] as? [String: Any])
              else { throw MobileAccessSnapshot.invalid }
        var auth = try JSONDecoder().decode(MobileCompanionAuthentication.self, from: JSONSerialization.data(withJSONObject: body))
        guard !auth.id.isEmpty, ["codex-cli", "claude-cli", "google-workspace", "mcp-oauth"].contains(auth.provider),
              ["starting", "waiting", "complete", "cancelled", "error"].contains(auth.state) else { throw MobileAccessSnapshot.invalid }
        let hosts = auth.provider == "google-workspace" ? ["accounts.google.com"] : auth.provider == "codex-cli"
            ? ["chatgpt.com", "auth.openai.com", "auth0.openai.com"] : ["claude.ai", "console.anthropic.com", "platform.claude.com", "auth.anthropic.com"]
        for address in [auth.authUrl, auth.verificationUrl].compactMap({ $0 }) {
            guard let url = URL(string: address), url.scheme == "https", let host = url.host, auth.provider == "mcp-oauth" || hosts.contains(host),
                  url.user == nil, url.password == nil else { throw MobileAccessSnapshot.invalid }
        }
        auth.detail = String(decoding: try JSONSerialization.data(withJSONObject: body, options: [.prettyPrinted, .sortedKeys]), as: UTF8.self)
        return auth
    }

    func startAuthentication(brainID: String, provider: String, revision: String?, serverID: String?,
        review: @Sendable (MobileAccessReviewPage) async -> Bool) async throws -> MobileCompanionAuthentication? {
        var body: [String: Any] = ["kind": "auth-start", "provider": provider]
        if provider == "codex-cli" { body["method"] = "device" }
        if let revision { body["revision"] = revision }
        if let serverID { body["serverId"] = serverID }
        let result = try await reviewedAccessResponse(brainID: brainID, body: body, review: review)
        if result["state"] as? String == "declined" { return nil }
        return try companionAuthentication(result, brainID: brainID)
    }

    func authenticationStatus(brainID: String, authenticationID: String) async throws -> MobileCompanionAuthentication {
        try companionAuthentication(try await requestJSON(path: accessRoute(brainID) + "/auth/" + Self.path(authenticationID),
            method: "GET", authorized: true), brainID: brainID)
    }

    func controlAuthentication(brainID: String, authenticationID: String, callback: String?) async throws -> MobileCompanionAuthentication {
        var body: [String: Any] = ["kind": callback == nil ? "auth-cancel" : "auth-callback", "authenticationId": authenticationID]
        if let callback { body["callbackUrl"] = callback }
        return try companionAuthentication(try await requestJSON(path: accessRoute(brainID), method: "POST", body: body,
            authorized: true), brainID: brainID)
    }

    static func validatedBrainSettings(_ value: [String: Any], brainID: String) throws -> MobileBrainSettings {
        let result = try JSONDecoder().decode(MobileBrainSettings.self, from: JSONSerialization.data(withJSONObject: value))
        guard result.schemaVersion == 1, result.brainId == brainID,
              result.configSha256.range(of: #"^[a-f0-9]{64}$"#, options: .regularExpression) != nil,
              (1...16).contains(result.bestWorkExplorationBranches), (0...9_007_199_254_740_991).contains(result.autoLoadRevision) else {
            throw GatewayError(status: nil, message: "Studio returned incompatible brain settings.")
        }
        return result
    }

    static func confirmedBrainSettingChange(brainID: String, reviewed: MobileBrainSettings,
                                            change: MobileBrainSettingChange) throws -> [String: Any] {
        guard reviewed.brainId == brainID,
              reviewed.configSha256.range(of: #"^[a-f0-9]{64}$"#, options: .regularExpression) != nil else {
            throw GatewayError(status: nil, message: "Review this brain first.")
        }
        var body: [String: Any] = ["brainId": brainID, "configSha256": reviewed.configSha256, "confirmed": true]
        switch change {
        case .toggle(let option, let enabled):
            if option == .autoLoad { body["autoLoadRevision"] = reviewed.autoLoadRevision }
            body["setting"] = option.rawValue
            body["value"] = enabled
        case .candidates(let count):
            guard (1...16).contains(count) else { throw GatewayError(status: nil, message: "Choose 1–16 extra Best Work candidates.") }
            body["setting"] = "bestWorkExplorationBranches"
            body["value"] = count
        }
        return body
    }

    func brainSettings(brainID: String, reviewed: MobileBrainSettings?, change: MobileBrainSettingChange?) async throws -> MobileBrainSettings {
        var body: [String: Any]?
        if let change {
            guard let reviewed else { throw GatewayError(status: nil, message: "Review this brain first.") }
            body = try Self.confirmedBrainSettingChange(brainID: brainID, reviewed: reviewed, change: change)
        }
        let value = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/settings",
            method: body == nil ? "GET" : "POST", body: body, authorized: true)
        let result = try Self.validatedBrainSettings(value, brainID: brainID)
        let confirmed: Bool
        switch change {
        case .none: confirmed = true
        case .some(.toggle(let option, let enabled)):
            confirmed = option.read(result) == enabled && (option != .autoLoad || result.autoLoadRevision - 1 == reviewed?.autoLoadRevision)
        case .some(.candidates(let count)): confirmed = result.bestWorkExplorationBranches == count
        }
        guard confirmed else { throw GatewayError(status: nil, message: "Studio did not confirm the exact setting. Review it again.") }
        return result
    }

    static func validatedGeneratedMedia(_ value: [String: Any], brainID: String, cursor: String?) throws -> MobileGeneratedMediaPage {
        let page = try JSONDecoder().decode(MobileGeneratedMediaPage.self, from: JSONSerialization.data(withJSONObject: value))
        func id(_ value: String) -> Bool { value.range(of: #"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"#, options: .regularExpression) != nil }
        guard page.schemaVersion == 1, page.brainId == brainID, page.artifacts.count <= 20,
              Set(page.artifacts.map(\.id)).count == page.artifacts.count,
              page.nextCursor.map({ $0 != cursor && !$0.isEmpty && $0.utf16.count <= 16_384 && !$0.contains("\n") && !$0.contains("\r") && !$0.contains("\0") }) ?? true,
              page.artifacts.allSatisfy({ row in
                  id(row.id) && (1...9_007_199_254_740_991).contains(row.bytes) && !row.createdAt.isEmpty && row.createdAt.utf16.count <= 64 &&
                  ["image", "audio", "video"].contains(row.modality) && row.mimeType.hasPrefix(row.modality + "/") &&
                  MobileGeneratedArtifact.suffixes[row.mimeType] != nil &&
                  (row.available ? row.playbackId.map(id) == true : row.playbackId == nil)
              }) else { throw GatewayError(status: nil, message: "Studio returned an invalid saved media page.") }
        return page
    }

    func generatedMedia(brainID: String, cursor: String?) async throws -> MobileGeneratedMediaPage {
        var route = URLComponents()
        route.percentEncodedPath = "/v1/brains/\(Self.path(brainID))/generated-media"
        if let cursor {
            // Honor literal plus signs in this opaque cursor; the gateway uses URLSearchParams.
            let allowed = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
            guard let encoded = cursor.addingPercentEncoding(withAllowedCharacters: allowed) else {
                throw GatewayError(status: nil, message: "Invalid saved media cursor.")
            }
            route.percentEncodedQuery = "cursor=\(encoded)"
        }
        guard let path = route.string else { throw GatewayError(status: nil, message: "Invalid saved media request.") }
        let value = try await requestJSON(path: path, method: "GET", authorized: true)
        return try Self.validatedGeneratedMedia(value, brainID: brainID, cursor: cursor)
    }

    func downloadGeneratedMedia(brainID: String, artifact: MobileGeneratedArtifact) async throws -> MobileGeneratedMediaFile {
        guard artifact.canDownload, let id = artifact.playbackId else {
            throw GatewayError(status: nil, message: "This file cannot be downloaded to this companion.")
        }
        var request = try makeRequest(path: "/v1/brains/\(Self.path(brainID))/generated-media/\(Self.path(id))", method: "GET", authorized: true)
        request.setValue(artifact.mimeType, forHTTPHeaderField: "accept")
        let (download, response) = try await session.download(for: request)
        defer { try? FileManager.default.removeItem(at: download) }
        try Self.ensureSuccess(response: response, data: nil)
        try Task.checkCancellation()
        let attributes = try FileManager.default.attributesOfItem(atPath: download.path)
        guard (response as? HTTPURLResponse)?.statusCode == 200, response.mimeType == artifact.mimeType,
              response.expectedContentLength == artifact.bytes, (attributes[.size] as? NSNumber)?.int64Value == artifact.bytes else {
            throw GatewayError(status: nil, message: "Studio did not send the full reviewed file type and length.")
        }
        let input = try FileHandle(forReadingFrom: download)
        defer { try? input.close() }
        guard let header = try input.read(upToCount: 256), MobileGeneratedArtifact.matchesType(header, mimeType: artifact.mimeType) else {
            throw GatewayError(status: nil, message: "The downloaded file did not match its reviewed media type.")
        }
        return try MobileGeneratedMediaFile(download: download, brainID: brainID, artifact: artifact)
    }

    func instanceState(brainID: String, operation: String?, revision: Int?) async throws -> MobileInstanceState {
        let body: [String: Any]? = if let operation, let revision { ["operation": operation, "revision": revision] } else { nil }
        let value = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/lifecycle",
            method: body == nil ? "GET" : "POST", body: body, authorized: true)
        let state = try JSONDecoder().decode(MobileInstanceState.self, from: JSONSerialization.data(withJSONObject: value))
        guard state.schemaVersion == 1 else { throw GatewayError(status: nil, message: "Studio returned an incompatible brain state.") }
        return state
    }

    func listQuestions(brainID: String) async throws -> [MobileQuestion] {
        let value = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/questions", method: "GET", authorized: true)
        guard Self.safeInteger(value["schemaVersion"]) == 1, let questions = value["questions"] else {
            throw GatewayError(status: nil, message: "Studio returned an invalid question list.")
        }
        return try JSONDecoder().decode([MobileQuestion].self, from: JSONSerialization.data(withJSONObject: questions))
    }

    func answerQuestion(brainID: String, question: MobileQuestion, optionIDs: [String], text: String?) async throws {
        var response: [String: Any] = ["optionIds": optionIDs]
        if let text { response = ["text": text] }
        var body: [String: Any] = ["requestSha256": question.requestSha256, "response": response]
        if let token = question.reviewToken { body["reviewToken"] = token }
        let reply = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/questions/\(Self.path(question.id))/respond",
            method: "POST", body: body, authorized: true)
        guard reply["questionId"] as? String == question.id, reply["status"] as? String == "answered" else {
            throw GatewayError(status: nil, message: "Studio did not confirm this answer.")
        }
    }

    func uploadExperience(
        brainID: String,
        fileURL: URL,
        fileName: String,
        mimeType: String,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void
    ) async throws -> UploadReceipt {
        try Self.validatedUploadReceipt(await uploadFile(brainID: brainID, fileURL: fileURL, fileName: fileName, mimeType: mimeType,
            route: "experience", onProgress: onProgress))
    }

    func uploadTaskFile(brainID: String, fileURL: URL, fileName: String, mimeType: String,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void
    ) async throws -> MobileTaskFile {
        let reply = try await uploadFile(brainID: brainID, fileURL: fileURL, fileName: fileName, mimeType: mimeType,
            route: "attachments", onProgress: onProgress)
        guard Self.safeInteger(reply["schemaVersion"]) == 1, let file = reply["attachment"] else {
            throw GatewayError(status: nil, message: "Studio did not return a staged file.")
        }
        return try JSONDecoder().decode(MobileTaskFile.self, from: JSONSerialization.data(withJSONObject: file))
    }

    func removeTaskFile(brainID: String, fileID: String) async throws {
        let reply = try await requestJSON(path: "/v1/brains/\(Self.path(brainID))/attachments/\(Self.path(fileID))",
            method: "DELETE", authorized: true)
        guard reply["removed"] as? Bool == true else { throw GatewayError(status: nil, message: "Studio did not remove the staged file.") }
    }

    func openLiveObservation(brainID: String, source: MobileLiveSource) async throws -> MobileLiveLease {
        let data = try await liveRequest(brainID: brainID, suffix: source == .deviceScreen ? "/broadcast" : "",
            method: "POST", contentType: "application/json",
            body: JSONSerialization.data(withJSONObject: source.requestBody))
        return try MobileLiveLease.decode(data, brainID: brainID, source: source)
    }

    func pushLiveObservation(_ lease: MobileLiveLease, packet: Data) async throws -> Bool {
        guard !packet.isEmpty, packet.count <= lease.maxPacketBytes,
              lease.source != .microphone || (packet.count % 4 == 0 && packet.count <= MobileLiveSource.sampleRate * 2) else {
            throw MobileLiveObservationError(message: "The live frame exceeded Studio's capture limits.")
        }
        let data = try await liveRequest(brainID: lease.brainId, suffix: "/\(Self.path(lease.sessionId))/frames",
            method: "POST", contentType: lease.source.mimeType, body: packet)
        struct Receipt: Decodable { let schemaVersion: Int; let accepted: Bool }
        let receipt = try JSONDecoder().decode(Receipt.self, from: data)
        guard receipt.schemaVersion == 1 else {
            throw MobileLiveObservationError(message: "Studio returned an incompatible live-frame receipt.")
        }
        return receipt.accepted
    }

    func closeLiveObservation(_ lease: MobileLiveLease) async throws {
        do {
            let data = try await liveRequest(brainID: lease.brainId, suffix: "/\(Self.path(lease.sessionId))", method: "DELETE")
            struct Receipt: Decodable { let schemaVersion: Int; let state: String }
            let reply = try JSONDecoder().decode(Receipt.self, from: data)
            guard reply.schemaVersion == 1, ["stopped", "cancelled"].contains(reply.state) else {
                throw MobileLiveObservationError(message: "Studio did not confirm that observation ended.")
            }
        } catch let error as GatewayError where error.status == 404 {
            // An expired/server-ended lease can no longer receive packets.
        }
    }

    private func liveRequest(brainID: String, suffix: String = "", method: String,
                             contentType: String? = nil, body: Data? = nil) async throws -> Data {
        var request = try makeRequest(path: "/v1/brains/\(Self.path(brainID))/live-observation\(suffix)",
            method: method, authorized: true)
        request.timeoutInterval = suffix.isEmpty || suffix == "/broadcast" ? 24 : 12
        request.setValue("application/json", forHTTPHeaderField: "accept")
        if let contentType, let body {
            request.setValue(contentType, forHTTPHeaderField: "content-type")
            request.setValue(String(body.count), forHTTPHeaderField: "content-length")
            request.httpBody = body
        }
        let (data, response) = try await session.data(for: request)
        try Self.ensureSuccess(response: response, data: data)
        return data
    }

    func exportBackup(brainID: String, selection: MobileBackupSelection) async throws -> MobileBackupArtifact {
        var request = try makeRequest(path: "/v1/brains/\(Self.path(brainID))/export", method: "POST", authorized: true)
        request.timeoutInterval = TimeInterval(Int32.max)
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = try JSONSerialization.data(withJSONObject: selection.payload)
        let (download, response) = try await session.download(for: request)
        defer { try? FileManager.default.removeItem(at: download) }
        try Self.ensureSuccess(response: response, data: nil)
        try Task.checkCancellation()
        guard let http = response as? HTTPURLResponse,
              selection.acceptsHistoryHeader(http.value(forHTTPHeaderField: "x-omni-include-raw-history")) else {
            throw GatewayError(status: nil, message: "Studio did not confirm the selected history option. Update Studio and try again.")
        }
        let attributes = try FileManager.default.attributesOfItem(atPath: download.path)
        let bytes = (attributes[.size] as? NSNumber)?.int64Value
        guard let bytes, bytes > 0, bytes == response.expectedContentLength else {
            throw GatewayError(status: nil, message: "Studio did not send the full backup.")
        }
        return try MobileBackupArtifact(download: download, suggestedFilename: response.suggestedFilename,
            brainID: brainID, selection: selection)
    }

    func importBackup(fileURL: URL) async throws -> String {
        let value = try await uploadFile(brainID: nil, fileURL: fileURL, fileName: fileURL.lastPathComponent,
            mimeType: "application/octet-stream", route: "brain-import", onProgress: { _, _ in })
        guard Self.safeInteger(value["schemaVersion"]) == 1, let name = value["name"] as? String,
              value["brainId"] is String else {
            throw GatewayError(status: nil, message: "Studio did not confirm the backup import.")
        }
        return name
    }

    func buildOnHost(name: String, architecture: String, miniBpw: String?, personalized: Bool, selectionIDs: [String]) async throws -> String {
        var body: [String: Any] = ["name": name, "architecture": architecture, "personalized": personalized, "confirmed": true]
        if let miniBpw { body["miniBpw"] = miniBpw }
        if !selectionIDs.isEmpty { body["selectionIds"] = selectionIDs }
        var request = try makeRequest(path: "/v1/build", method: "POST", authorized: true)
        request.timeoutInterval = TimeInterval(Int32.max)
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await session.data(for: request)
        try Self.ensureSuccess(response: response, data: data)
        guard let value = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              Self.safeInteger(value["schemaVersion"]) == 1, value["brainId"] is String,
              let name = value["name"] as? String else {
            throw GatewayError(status: nil, message: "Studio did not confirm Build readiness.")
        }
        return name
    }

    func stageBuildMaterial(fileURL: URL) async throws -> MobileBuildMaterial {
        let reply = try await uploadFile(brainID: nil, fileURL: fileURL, fileName: fileURL.lastPathComponent,
            mimeType: "application/octet-stream", route: "build-material", onProgress: { _, _ in })
        guard Self.safeInteger(reply["schemaVersion"]) == 1, let selected = reply["selection"] else {
            throw GatewayError(status: nil, message: "Studio did not confirm the selected Build file.")
        }
        return try JSONDecoder().decode(MobileBuildMaterial.self, from: JSONSerialization.data(withJSONObject: selected))
    }

    func listBuildMaterials() async throws -> [MobileBuildMaterial] {
        let reply = try await requestJSON(path: "/v1/build-material", method: "GET", authorized: true)
        guard Self.safeInteger(reply["schemaVersion"]) == 1, let selected = reply["selections"] as? [[String: Any]] else {
            throw GatewayError(status: nil, message: "Studio did not provide the current Build files.")
        }
        return try JSONDecoder().decode([MobileBuildMaterial].self, from: JSONSerialization.data(withJSONObject: selected))
    }

    func removeBuildMaterial(id: String) async throws {
        let reply = try await requestJSON(path: "/v1/build-material/\(Self.path(id))", method: "DELETE", authorized: true)
        guard reply["removed"] as? Bool == true else { throw GatewayError(status: nil, message: "Studio did not remove the selected file.") }
    }

    func mergeOnHost(name: String, parentIDs: [String]) async throws -> MobileMergeResult {
        var request = try makeRequest(path: "/v1/merge", method: "POST", authorized: true)
        request.timeoutInterval = TimeInterval(Int32.max)
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = try JSONSerialization.data(withJSONObject: ["name": name, "parentIds": parentIDs, "confirmed": true])
        let (data, response) = try await session.data(for: request)
        try Self.ensureSuccess(response: response, data: data)
        let result = try JSONDecoder().decode(MobileMergeResult.self, from: data)
        guard result.schemaVersion == 1 else { throw GatewayError(status: nil, message: "Incompatible Merge receipt.") }
        return result
    }

    func mergeOperations() async throws -> [MobileMergeOperation] {
        let reply = try await requestJSON(path: "/v1/merge-operations", method: "GET", authorized: true)
        guard Self.safeInteger(reply["schemaVersion"]) == 1, let operations = reply["operations"] else {
            throw GatewayError(status: nil, message: "Studio returned an invalid Merge list.")
        }
        return try JSONDecoder().decode([MobileMergeOperation].self, from: JSONSerialization.data(withJSONObject: operations))
    }

    func controlMerge(id: String, command: String) async throws -> MobileMergeOperation {
        var request = try makeRequest(path: "/v1/merge-operations/\(Self.path(id))", method: "POST", authorized: true)
        request.timeoutInterval = TimeInterval(Int32.max)
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = try JSONSerialization.data(withJSONObject: ["command": command, "confirmed": true])
        let (data, response) = try await session.data(for: request)
        try Self.ensureSuccess(response: response, data: data)
        let result = try JSONDecoder().decode(MobileMergeOperation.self, from: data)
        guard result.operationId == id else { throw GatewayError(status: nil, message: "Studio returned a different Merge operation.") }
        return result
    }

    private func uploadFile(brainID: String?, fileURL: URL, fileName: String, mimeType: String,
        route: String, onProgress: @escaping @Sendable (Int64, Int64) -> Void
    ) async throws -> [String: Any] {
        var request = try makeRequest(
            path: brainID.map { "/v1/brains/\(Self.path($0))/\(route)" } ?? "/v1/\(route)",
            method: "POST",
            authorized: true
        )
        request.setValue(Self.experienceMimeType(fileName: fileName, suggested: mimeType), forHTTPHeaderField: "content-type")
        request.setValue(Self.encodedFileName(fileName), forHTTPHeaderField: "x-omni-filename")
        if brainID == nil && route == "brain-import" { request.setValue("yes", forHTTPHeaderField: "x-omni-confirm-import") }
        request.setValue("application/json", forHTTPHeaderField: "accept")
        let bridge = UploadBridge(
            certificateSha256: certificateSha256,
            onProgress: onProgress
        )
        let (data, response) = try await bridge.upload(request: request, fileURL: fileURL)
        try Self.ensureSuccess(response: response, data: data)
        guard let value = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw GatewayError(status: nil, message: "Studio returned an invalid learning receipt.")
        }
        return value
    }

    private func requestJSON(
        path: String,
        method: String,
        body: [String: Any]? = nil,
        authorized: Bool,
        timeout: TimeInterval? = nil
    ) async throws -> [String: Any] {
        var request = try makeRequest(path: path, method: method, authorized: authorized)
        if let timeout { request.timeoutInterval = timeout }
        request.setValue("application/json", forHTTPHeaderField: "accept")
        if let body {
            request.setValue("application/json; charset=utf-8", forHTTPHeaderField: "content-type")
            request.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        let (data, response) = try await session.data(for: request)
        try Self.ensureSuccess(response: response, data: data)
        if data.isEmpty { return [:] }
        guard let value = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw GatewayError(status: nil, message: "Studio returned an invalid response.")
        }
        return value
    }

    private func makeRequest(path: String, method: String, authorized: Bool) throws -> URLRequest {
        guard let url = URL(string: path, relativeTo: endpoint)?.absoluteURL else {
            throw GatewayError(status: nil, message: "The companion request address is invalid.")
        }
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 300)
        request.httpMethod = method
        let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "development"
        request.setValue("OmniAGI-iOS/\(version) protocol/2", forHTTPHeaderField: "user-agent")
        if authorized {
            guard let token, !token.isEmpty else {
                throw GatewayError(status: nil, message: "This device is not paired.")
            }
            request.setValue("Bearer \(token)", forHTTPHeaderField: "authorization")
        }
        return request
    }

    static func parseChatFrame(_ data: Data) -> ChatFrame? {
        guard let value = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = value["type"] as? String else { return nil }
        if type == "result" {
            let message = value["brainMessage"] as? [String: Any]
            guard let content = message?["content"] as? String else { return nil }
            return .result(content)
        }
        if type == "error" {
            return .failure(value["error"] as? String ?? "The neural turn failed.", value["cancelled"] as? Bool ?? false)
        }
        guard type == "stream", let event = value["event"] as? [String: Any],
              let eventType = event["type"] as? String else { return nil }
        switch eventType {
        case "chat-token": return .token(event["delta"] as? String ?? "")
        case "chat-input-accepted": return .inputAccepted
        case "chat-state": return .state(event["state"] as? String ?? "working", event["error"] as? String)
        case "chat-action":
            let actionEvent = event["actionEvent"] as? [String: Any]
            let action = actionEvent?["action"] as? [String: Any]
            if let id = actionEvent?["id"] as? String, action?["kind"] as? String == "tool",
               let state = actionEvent?["state"] as? String {
                if state == "approval-required", event["mobileReviewAvailable"] as? Bool == false {
                    return .toolReview(id, pending: false, label: "Approval needed in Studio")
                }
                return .toolReview(id, pending: state == "approval-required",
                    label: actionEvent?["statusLabel"] as? String ?? "Tool · \(state)")
            }
            if actionEvent?["state"] as? String == "approval-required" {
                return .activity("Approval needed in Studio")
            }
            let execution = actionEvent?["execution"] as? [String: Any]
            let output = execution?["output"] as? [String: Any]
            if output?["format"] as? String == "omni-user-question", output?["status"] as? String == "pending" {
                return .activity("Answer needed in Studio")
            }
            return .action(action?["kind"] as? String ?? "action")
        case "chat-reply-committed":
            guard let message = event["brainMessage"] as? [String: Any],
                  let content = message["content"] as? String else { return nil }
            return .replyCommitted(content)
        case "chat-phase":
            guard let phase = event["phase"] as? String,
                  ["reply-complete-learning", "action-result-learning"].contains(phase) else { return nil }
            return .phase(phase)
        case "chat-cognition":
            guard let progress = event["progress"] as? [String: Any], let active = progress["active"] as? Bool,
                  let phase = progress["phase"] as? String, ["ponder", "best-work"].contains(phase) else { return nil }
            if phase == "ponder" { return active ? .activity("Pondering…") : nil }
            guard let episode = progress["episodeId"] as? String else {
                return active ? .activity("Comparing approaches…") : nil
            }
            let branches = (progress["branches"] as? [[String: Any]])?.compactMap { row -> BestWorkBranch? in
                guard let index = safeInteger(row["index"]), (0...16).contains(index),
                    let state = row["state"] as? String else { return nil }
                return BestWorkBranch(index: index, state: state, text: row["text"] as? String)
            }
            return .bestWork(BestWorkProgress(episodeId: episode, active: active,
                completed: safeInteger(progress["completedBranches"]) ?? 0,
                total: safeInteger(progress["admittedBranches"]) ?? 0, branches: branches))
        case "modality-preview":
            let preview = event["preview"] as? [String: Any]
            let progress = (preview?["progress"] as? NSNumber)?.doubleValue
            return .preview(preview?["statusLabel"] as? String ?? "Imagination forming",
                progress.flatMap { $0.isFinite ? min(1, max(0, $0)) : nil })
        default: return nil
        }
    }

    static func correlatedChatFrame(_ data: Data, brainID: String, turnID: String,
        lastSequence: inout Int?, allowResumePrefix: Bool = false, attachmentIDs: [String] = []) throws -> ChatFrame? {
        guard let value = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = value["type"] as? String else {
            throw GatewayError(status: nil, message: "Studio returned an invalid chat frame.")
        }
        if type == "stream" {
            guard let event = value["event"] as? [String: Any], event["brainId"] as? String == brainID,
                  event["turnId"] as? String == turnID, let sequence = safeInteger(event["sequence"]), sequence >= 0,
                  lastSequence == nil || sequence > lastSequence! else {
                throw GatewayError(status: nil, message: "Studio returned a chat frame for another turn or out of order.")
            }
            lastSequence = sequence
        } else if type == "attachments-bound" {
            guard !attachmentIDs.isEmpty, lastSequence == nil, value["turnId"] as? String == turnID,
                  value["attachmentIds"] as? [String] == attachmentIDs else {
                throw GatewayError(status: nil, message: "Studio reported a different task file binding.")
            }
            return .attachmentsBound(attachmentIDs)
        } else if type == "resumed-prefix" {
            guard allowResumePrefix, lastSequence == nil, value["turnId"] as? String == turnID,
                  let text = value["text"] as? String, let reset = value["reset"] as? Bool else {
                throw GatewayError(status: nil, message: "Studio returned an invalid retained reply prefix.")
            }
            return .resumedPrefix(text, reset: reset)
        } else if type == "result" || type == "error" {
            guard value["turnId"] as? String == turnID else {
                throw GatewayError(status: nil, message: "Studio returned a completion for another turn.")
            }
            guard let frame = parseChatFrame(data) else {
                throw GatewayError(status: nil, message: "Studio returned an incomplete turn result.")
            }
            return frame
        }
        // New, correctly scoped event kinds remain forward compatible.
        return parseChatFrame(data)
    }

    static func validateProtocolVersion(_ value: Any?) throws {
        guard Self.safeInteger(value) == 2 else {
            throw GatewayError(status: nil, message: "Studio and this companion need matching protocol 2 versions. Update the older app before pairing.")
        }
    }

    static func validatedPairingFields(_ value: [String: Any]) throws -> (String, String) {
        try validateProtocolVersion(value["protocolVersion"])
        guard Self.safeInteger(value["schemaVersion"]) == 1,
              let token = value["token"] as? String,
              token.range(of: #"^[A-Za-z0-9_-]{40,100}$"#, options: .regularExpression) != nil,
              let device = value["device"] as? [String: Any], let id = device["id"] as? String,
              id.range(of: #"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"#, options: .regularExpression) != nil else {
            throw GatewayError(status: nil, message: "Studio returned an unsupported schema or invalid pairing credential. Update Studio and pair again.")
        }
        return (token, id)
    }

    private static func safeInteger(_ value: Any?) -> Int? {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
              number.doubleValue.isFinite, abs(number.doubleValue) <= 9_007_199_254_740_991,
              number.doubleValue.rounded() == number.doubleValue else { return nil }
        return number.intValue
    }

    static func requireTerminalFrame(_ received: Bool) throws {
        guard received else {
            throw GatewayError(status: nil, message: "The connection ended before Studio confirmed the turn. The visible reply is kept; reconnect to check its saved state.")
        }
    }

    static func experienceMimeType(fileName: String, suggested: String) -> String {
        let suffix = (fileName as NSString).pathExtension.lowercased()
        if suffix == "skill" || suffix == "zip" { return "application/zip" }
        return suggested.isEmpty ? "application/octet-stream" : suggested
    }

    static func validatedUploadReceipt(_ value: [String: Any]) throws -> UploadReceipt {
        guard safeInteger(value["schemaVersion"]) == 1,
              let name = value["fileName"] as? String, !name.isEmpty,
              let bytes = safeInteger(value["bytes"]), bytes > 0,
              let results = value["results"] as? [[String: Any]] else {
            throw GatewayError(status: nil, message: "Studio returned an incomplete learning receipt. Check the source in Studio before retrying.")
        }
        var warnings = results.flatMap { $0["warnings"] as? [String] ?? [] }
        for result in results {
            if let coverage = result["coverage"] as? [String: Any],
               coverage["complete"] as? Bool == false ||
                (safeInteger(coverage["rejectedRecords"]) ?? 0) > 0 ||
                (safeInteger(coverage["rejectedFiles"]) ?? 0) > 0 ||
                (safeInteger(coverage["errorCount"]) ?? 0) > 0 {
                warnings.append("Learning coverage needs review in Studio.")
            }
        }
        if results.isEmpty { warnings.append("No learning source was returned; review this upload in Studio.") }
        return UploadReceipt(fileName: name, bytes: Int64(bytes), sourceCount: results.count, warnings: warnings)
    }

    static func encodedFileName(_ name: String) -> String {
        name.addingPercentEncoding(withAllowedCharacters: .alphanumerics.union(CharacterSet(charactersIn: "-._~"))) ?? "experience.bin"
    }

    private static func ensureSuccess(response: URLResponse, data: Data?) throws {
        guard let http = response as? HTTPURLResponse else {
            throw GatewayError(status: nil, message: "Studio returned a non-HTTP response.")
        }
        guard 200...299 ~= http.statusCode else {
            let value = data.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            let message = value?["error"] as? String ?? "Gateway request failed (\(http.statusCode))."
            throw GatewayError(status: http.statusCode, message: message)
        }
    }

    private static func path(_ value: String) -> String {
        value.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed.subtracting(CharacterSet(charactersIn: "/"))) ?? value
    }
}

private final class UploadBridge: NSObject, URLSessionTaskDelegate, URLSessionDataDelegate, @unchecked Sendable {
    private let certificateSha256: String?
    private let onProgress: @Sendable (Int64, Int64) -> Void
    private var data = Data()
    private var response: URLResponse?
    private var completion: CheckedContinuation<(Data, URLResponse), Error>?
    private var session: URLSession?
    private let lifecycleLock = NSLock()
    private var uploadTask: URLSessionUploadTask?
    private var cancelled = false

    init(
        certificateSha256: String?,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void
    ) {
        self.certificateSha256 = certificateSha256
        self.onProgress = onProgress
    }

    func urlSession(
        _ session: URLSession,
        didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        answerPinnedChallenge(
            challenge,
            fingerprint: certificateSha256,
            completionHandler: completionHandler
        )
    }

    func upload(request: URLRequest, fileURL: URL) async throws -> (Data, URLResponse) {
        try await withTaskCancellationHandler {
            try Task.checkCancellation()
            return try await withCheckedThrowingContinuation { continuation in
                let configuration = URLSessionConfiguration.ephemeral
                configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
                let session = URLSession(configuration: configuration, delegate: self, delegateQueue: nil)
                let task = session.uploadTask(with: request, fromFile: fileURL)
                lifecycleLock.lock()
                completion = continuation
                self.session = session
                uploadTask = task
                let shouldCancel = cancelled
                lifecycleLock.unlock()
                if shouldCancel { task.cancel() }
                task.resume()
            }
        } onCancel: {
            self.lifecycleLock.lock()
            self.cancelled = true
            let task = self.uploadTask
            self.lifecycleLock.unlock()
            task?.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse, completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        self.response = response
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        self.data.append(data)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didSendBodyData bytesSent: Int64, totalBytesSent: Int64, totalBytesExpectedToSend: Int64) {
        onProgress(totalBytesSent, max(totalBytesExpectedToSend, 0))
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        lifecycleLock.lock()
        let completion = self.completion
        self.completion = nil
        uploadTask = nil
        self.session = nil
        lifecycleLock.unlock()
        defer { session.finishTasksAndInvalidate() }
        if let error {
            completion?.resume(throwing: error)
        } else if let response {
            completion?.resume(returning: (data, response))
        } else {
            completion?.resume(throwing: GatewayError(status: nil, message: "The learning upload ended without a response."))
        }
    }
}
