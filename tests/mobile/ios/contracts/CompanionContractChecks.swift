// Native Swift contract checks over production client/view-model code.
// Inert gateway only: no network, Keychain mutation, model, or iOS UI runtime.
import Foundation

private struct CheckFailure: Error { let message: String }

private func check(_ condition: @autoclosure () throws -> Bool, _ message: String) throws {
    if !(try condition()) { throw CheckFailure(message: message) }
}

private func rejects(_ operation: () throws -> Void) throws {
    do { try operation() } catch { return }
    throw CheckFailure(message: "Expected a rejected contract")
}

private func resourceSettingsReply() -> [String: Any] {
    ["schemaVersion": 1, "configSha256": String(repeating: "a", count: 64),
     "mode": "manual", "percent": 50, "contextTokens": 1024, "minimumContextTokens": 512]
}

private func resourceSettingsCapability() throws {
    let reply = resourceSettingsReply()
    let stock: Set<String> = ["configSha256", "mode", "percent", "contextTokens"]
    for capability in [nil, NSNull(), "true", 1] as [Any?] {
        var unsupported = reply
        unsupported["ramAutoIncrease"] = capability
        let saved = try GatewayClient.validatedResourceSettings(unsupported)
        try check(saved.ramAutoIncrease == nil, "Only a real Boolean can enable the form control")
        let body = saved.updatePayload(mode: "auto", percent: 0, context: 768, confirmedRamAutoIncrease: true)
        try check(Set(body.keys) == stock, "A legacy host received a new request key")
    }
    for enabled in [false, true] {
        var supported = reply
        supported["ramAutoIncrease"] = enabled
        let saved = try GatewayClient.validatedResourceSettings(supported, expectedRamAutoIncrease: enabled)
        try check(saved.ramAutoIncrease == enabled, "The reviewed host RAM capability lost its exact setting")
        try check(Set(saved.updatePayload(mode: "auto", percent: 0, context: 768).keys) == stock,
            "A write without confirmation carried a new request key")
        try check(Set(saved.updatePayload(mode: "auto", percent: 0, context: 768, confirmedRamAutoIncrease: enabled).keys) == stock,
            "The unchanged preference carried a new request key")
        let body = saved.updatePayload(mode: "manual", percent: 75, context: 768, confirmedRamAutoIncrease: !enabled)
        try check(Set(body.keys) == stock.union(["ramAutoIncrease", "confirmed"]) && body["confirmed"] as? Bool == true
            && body["ramAutoIncrease"] as? Bool == !enabled && body["configSha256"] as? String == reply["configSha256"] as? String
            && body["mode"] as? String == "manual" && body["percent"] as? Int == 75 && body["contextTokens"] as? Int == 768,
            "The confirmed preference did not carry the exact reviewed write")
        try rejects { _ = try GatewayClient.validatedResourceSettings(supported, expectedRamAutoIncrease: !enabled) }
        try rejects { _ = try GatewayClient.validatedResourceSettings(reply, expectedRamAutoIncrease: enabled) }
    }
}

private func resourceStorageReply(mode: String = "auto", bytes: Int = 8_125_000_000, automaticIncrease: Bool? = false,
                                  spillEnabled: Bool? = nil) -> [String: Any] {
    var reply = resourceSettingsReply()
    var storage: [String: Any] = ["mode": mode, "bytes": bytes]
    if let automaticIncrease { storage["automaticIncrease"] = automaticIncrease }
    if let spillEnabled { storage["spillEnabled"] = spillEnabled }
    reply["storage"] = storage
    return reply
}

private func storageBudgetContract() throws {
    let locale = Locale(identifier: "en_US_POSIX")
    let decimalComma = Locale(identifier: "de_DE")
    try check(MobileStorageBudget.bytes(fromGigabytes: "1.000000001", locale: locale) == 1_000_000_001
        && MobileStorageBudget.bytes(fromGigabytes: " 0,125 ", locale: decimalComma) == 125_000_000
        && MobileStorageBudget.bytes(fromGigabytes: "9007199.254740991", locale: locale) == 9_007_199_254_740_991,
        "Decimal GB must convert to exact safe integer bytes")
    for text in ["0", "-1", "NaN", "1e2", "1.1.2", "0.0000000001", "9007199.254740992"] {
        try check(MobileStorageBudget.bytes(fromGigabytes: text, locale: locale) == nil, "Invalid storage budget was rounded or accepted")
    }
    let legacy = try GatewayClient.validatedResourceSettings(resourceSettingsReply())
    let saved = try GatewayClient.validatedResourceSettings(resourceStorageReply())
    let manual = MobileStorageBudget(mode: .manual, bytes: 1_000_000_001, automaticIncrease: true)
    try check(legacy.storage == nil && saved.storage?.gigabyteInput(locale: decimalComma) == "8,125",
        "Storage visibility or exact reviewed decimal prefill was lost")
    let body = try GatewayClient.confirmedStorageBudgetUpdate(saved, storage: manual)
    let storage = body["storage"] as? [String: Any]
    try check(Set(body.keys) == ["configSha256", "confirmed", "storage"] && body["configSha256"] as? String == saved.configSha256
        && body["confirmed"] as? Bool == true && Set(storage?.keys.map { $0 } ?? []) == ["mode", "bytes", "automaticIncrease"]
        && storage?["mode"] as? String == "manual" && storage?["bytes"] as? Int == 1_000_000_001 && storage?["automaticIncrease"] as? Bool == true,
        "Storage confirmation must send the exact isolated mode, bytes, and reviewed toggle")
    try check(Set(saved.updatePayload(mode: "manual", percent: 50, context: 1024).keys) == ["configSha256", "mode", "percent", "contextTokens"],
        "Saving RAM and context unexpectedly carried a storage preference")
    _ = try GatewayClient.validatedResourceSettings(resourceStorageReply(mode: "manual", bytes: 1_000_000_001, automaticIncrease: true), expectedStorage: manual)
    for response in [resourceStorageReply(mode: "manual", bytes: 1_000_000_000, automaticIncrease: true),
                     resourceStorageReply(mode: "manual", bytes: 1_000_000_001, automaticIncrease: false),
                     resourceStorageReply(mode: "manual", bytes: 1_000_000_001, automaticIncrease: nil),
                     resourceStorageReply(mode: "auto", bytes: 1_000_000_001, automaticIncrease: true), resourceSettingsReply()] {
        try rejects { _ = try GatewayClient.validatedResourceSettings(response, expectedStorage: manual) }
    }
    let auto = MobileStorageBudget(mode: .auto, bytes: 8_125_000_000, automaticIncrease: false)
    _ = try GatewayClient.confirmedStorageBudgetUpdate(saved, storage: auto)
    _ = try GatewayClient.validatedResourceSettings(resourceStorageReply(bytes: 3_500_000_000), expectedStorage: auto)
    try rejects { _ = try GatewayClient.confirmedStorageBudgetUpdate(saved, storage: .init(mode: .auto, bytes: 1, automaticIncrease: false)) }
    try rejects { _ = try GatewayClient.confirmedStorageBudgetUpdate(legacy, storage: manual) }
    let noToggle = try GatewayClient.validatedResourceSettings(resourceStorageReply(automaticIncrease: nil))
    try rejects { _ = try GatewayClient.confirmedStorageBudgetUpdate(noToggle, storage: manual) }
    let withoutToggle = try GatewayClient.confirmedStorageBudgetUpdate(noToggle, storage: .init(mode: .manual, bytes: 1, automaticIncrease: nil))
    try check(Set((withoutToggle["storage"] as? [String: Any])?.keys.map { $0 } ?? []) == ["mode", "bytes"],
        "Studio did not advertise automatic storage increases; a write must not include that key")
    for reply in [resourceStorageReply(mode: "manual", bytes: 0), resourceStorageReply(bytes: 9_007_199_254_740_992),
                  resourceStorageReply(mode: "unavailable")] {
        let invalid = try GatewayClient.validatedResourceSettings(reply)
        try check(invalid.storage == nil && invalid.percent == 50, "An invalid optional storage field affected the old RAM panel")
    }
}

private func resourceSpillCapability() throws {
    let saved = try GatewayClient.validatedResourceSettings(resourceStorageReply(automaticIncrease: true, spillEnabled: true))
    guard let review = saved.storage else { throw CheckFailure(message: "Missing reviewed spill storage budget") }
    try check(review.spillEnabled == true, "Spill capability did not retain its exact reviewed status")
    let off = review.edited(mode: .auto, bytes: review.bytes, automaticIncrease: true, spillEnabled: false)
    let payload = try GatewayClient.confirmedStorageBudgetUpdate(saved, storage: off)
    let budget = payload["storage"] as? [String: Any]
    try check(Set(payload.keys) == ["configSha256", "confirmed", "storage"] && payload["confirmed"] as? Bool == true
        && Set(budget?.keys.map { $0 } ?? []) == ["mode", "bytes", "automaticIncrease", "spillEnabled"]
        && budget?["spillEnabled"] as? Bool == false && budget?["automaticIncrease"] as? Bool == false,
        "Turning spill off must clear the reviewed automatic-increase flag without touching paths or unrelated resources")
    _ = try GatewayClient.validatedResourceSettings(resourceStorageReply(bytes: 3_500_000_000, spillEnabled: false), expectedStorage: off)
    for response in [resourceStorageReply(spillEnabled: true), resourceStorageReply(),
                     resourceStorageReply(automaticIncrease: true, spillEnabled: false)] {
        try rejects { _ = try GatewayClient.validatedResourceSettings(response, expectedStorage: off) }
    }
    try rejects { _ = try GatewayClient.confirmedStorageBudgetUpdate(saved,
        storage: .init(mode: .auto, bytes: review.bytes, automaticIncrease: true, spillEnabled: false)) }

    let withoutIncrease = try GatewayClient.validatedResourceSettings(resourceStorageReply(automaticIncrease: nil, spillEnabled: true))
    guard let limited = withoutIncrease.storage else { throw CheckFailure(message: "Spill-only capability was not decoded") }
    let limitedOff = limited.edited(mode: .auto, bytes: limited.bytes, automaticIncrease: true, spillEnabled: false)
    let limitedPayload = try GatewayClient.confirmedStorageBudgetUpdate(withoutIncrease, storage: limitedOff)["storage"] as? [String: Any]
    try check(limitedPayload?["spillEnabled"] as? Bool == false && limitedPayload?["automaticIncrease"] == nil,
        "Turning spill off added an unadvertised automatic-increase field")

    let legacy = try GatewayClient.validatedResourceSettings(resourceStorageReply())
    guard let oldBudget = legacy.storage else { throw CheckFailure(message: "Legacy storage budget was not decoded") }
    let oldChange = oldBudget.edited(mode: .auto, bytes: oldBudget.bytes, automaticIncrease: true, spillEnabled: false)
    let oldPayload = try GatewayClient.confirmedStorageBudgetUpdate(legacy, storage: oldChange)["storage"] as? [String: Any]
    try check(oldBudget.spillEnabled == nil && oldPayload?["spillEnabled"] == nil && oldPayload?["automaticIncrease"] as? Bool == true,
        "A host without the spill capability must retain its original storage write")
    try rejects { _ = try GatewayClient.confirmedStorageBudgetUpdate(legacy, storage: off) }
}

private func spillDriveRequestReply() -> [String: Any] {
    var reply = resourceStorageReply(spillEnabled: true)
    reply["canRequestSpillDrives"] = true
    return reply
}

private func spillDriveRequestContract() throws {
    let value = spillDriveRequestReply()
    let review = try GatewayClient.validatedResourceSettings(value)
    let body = try GatewayClient.confirmedSpillDriveRequest(review)
    try check(Set(body.keys) == ["configSha256", "confirmed", "requestSpillDrives"]
        && body["configSha256"] as? String == review.configSha256 && body["confirmed"] as? Bool == true
        && body["requestSpillDrives"] as? Bool == true, "A spill-drive request may send only the exact path-free confirmation")
    for capability in [nil, NSNull(), false, 1, "true"] as [Any?] {
        var invalid = value
        invalid["canRequestSpillDrives"] = capability
        let legacy = try GatewayClient.validatedResourceSettings(invalid)
        try check(!legacy.canRequestSpillDrives && legacy.storage != nil, "Only a literal true enables spill-drive requests")
        try rejects { _ = try GatewayClient.confirmedSpillDriveRequest(legacy) }
    }
    var saved = value
    saved["configSha256"] = String(repeating: "b", count: 64)
    saved["storage"] = resourceStorageReply(bytes: 20_000_000_000, spillEnabled: true)["storage"]
    let receipt = try GatewayClient.validatedSpillDriveRequestReceipt(saved, reviewed: review)
    try check(receipt.configSha256 != review.configSha256 && receipt.contextTokens == review.contextTokens,
        "The stored spill-drive receipt must show a new revision without writing context")
    try rejects { _ = try GatewayClient.validatedSpillDriveRequestReceipt(value, reviewed: review) }
    var receiptWithSpillOff = saved
    receiptWithSpillOff["storage"] = resourceStorageReply(spillEnabled: false)["storage"]
    try rejects { _ = try GatewayClient.validatedSpillDriveRequestReceipt(receiptWithSpillOff, reviewed: review) }
    var noPriorFlags = value
    noPriorFlags["storage"] = resourceStorageReply(automaticIncrease: nil)["storage"]
    let firstGrant = try GatewayClient.validatedResourceSettings(noPriorFlags)
    _ = try GatewayClient.validatedSpillDriveRequestReceipt(receiptWithSpillOff, reviewed: firstGrant)
    try rejects { _ = try GatewayClient.validatedSpillDriveRequestReceipt(saved, reviewed: firstGrant) }
    saved["contextTokens"] = 2048
    try rejects { _ = try GatewayClient.validatedSpillDriveRequestReceipt(saved, reviewed: review) }
}

private func googleWorkspaceSignInReview() throws {
    let revision = String(repeating: "a", count: 64)
    let legacy: [String: Any] = ["schemaVersion": 1, "brainId": "brain-1", "policyRevision": 1, "permissions": [], "plugins": []]
    let old = try GatewayClient.validatedAccessSnapshot(legacy, brainID: "brain-1")
    try check(old.googleWorkspaceSignInChange(brainID: "brain-1", revision: revision) == nil,
        "A host without a sign-in review must not open a consent request")
    var supported = legacy
    supported["googleWorkspaceSignIn"] = ["revision": revision]
    let current = try GatewayClient.validatedAccessSnapshot(supported, brainID: "brain-1")
    guard let change = current.googleWorkspaceSignInChange(brainID: "brain-1", revision: revision) else {
        throw CheckFailure(message: "A valid current Google Workspace review did not produce a request")
    }
    try check(Set(change.body.keys) == ["kind", "revision", "confirmed"] && change.body["kind"] as? String == "google-workspace-sign-in"
        && change.body["revision"] as? String == revision && change.body["confirmed"] as? Bool == true,
        "The sign-in request must contain only its exact revision and confirmation, with no credentials or links")
    try check(current.googleWorkspaceSignInChange(brainID: "brain-2", revision: revision) == nil
        && current.googleWorkspaceSignInChange(brainID: "brain-1", revision: String(repeating: "b", count: 64)) == nil,
        "The sign-in approval escaped its brain or reviewed revision")
    try rejects { _ = try GatewayClient.validatedAccessSnapshot(supported, brainID: "brain-2") }
    for malformed in [["revision": "short"], ["revision": revision.uppercased()], ["revision": revision, "extra": "unreviewed"]] {
        var invalid = legacy
        invalid["googleWorkspaceSignIn"] = malformed
        try rejects { _ = try GatewayClient.validatedAccessSnapshot(invalid, brainID: "brain-1") }
    }
}

private func malformedRegionalAcceleratorReview() throws {
    let reply: [String: Any] = ["schemaVersion": 1, "configSha256": String(repeating: "b", count: 64), "devices": []]
    _ = try GatewayClient.validatedAcceleratorSettings(reply)
    let validRoute = ["regionId": "mini-region-1", "deviceId": "mps:0"]
    for routes in [
        [validRoute, validRoute],
        [["regionId": "mini-region-2", "deviceId": "mps:0"]],
        [["regionId": "mini-region-0", "deviceId": "cuda:unreviewed"]]
    ] {
        var invalid = reply
        invalid["regionalProjection"] = ["regionIds": ["mini-region-0", "mini-region-1"],
            "deviceIds": ["mps:0"], "enabled": true, "routes": routes] as [String: Any]
        try rejects { _ = try GatewayClient.validatedAcceleratorSettings(invalid) }
    }
}

private let regionalCudaA = "cuda:GPU-12345678-1234-1234-1234-123456789abc"
private let regionalCudaB = "cuda:GPU-23456789-2345-2345-2345-23456789abcd"
private let regionalSavedRoutes = [["regionId": "mini-region-0", "deviceId": regionalCudaA],
                                  ["regionId": "mini-region-1", "deviceId": regionalCudaB]]

private func regionalAcceleratorReview(routes: [[String: String]], enabled: Bool = true,
                                       deviceIds: [String] = [regionalCudaA, regionalCudaB], candidateDeviceIds: [String]? = nil) -> [String: Any] {
    var projection: [String: Any] = ["regionIds": ["mini-region-0", "mini-region-1", "mini-region-2"],
        "deviceIds": deviceIds, "enabled": enabled, "routes": routes]
    if let candidateDeviceIds { projection["candidateDeviceIds"] = candidateDeviceIds }
    return ["schemaVersion": 1, "configSha256": String(repeating: "b", count: 64), "allowAutomaticIncrease": false,
        "devices": [], "regionalProjection": projection]
}

private func rejectedRegionalCandidateReview() throws {
    let reply = regionalAcceleratorReview(routes: regionalSavedRoutes)
    for candidates in [[regionalCudaA], [regionalCudaA, regionalCudaB, regionalCudaB], [regionalCudaA, regionalCudaB, ""]] {
        var invalid = reply
        var projection = invalid["regionalProjection"] as? [String: Any] ?? [:]
        projection["candidateDeviceIds"] = candidates
        invalid["regionalProjection"] = projection
        try rejects { _ = try GatewayClient.validatedAcceleratorSettings(invalid) }
    }
}

private func confirmedRegionalAcceleratorUpdate() throws {
    let reply = regionalAcceleratorReview(routes: regionalSavedRoutes)
    let saved = try GatewayClient.validatedAcceleratorSettings(reply)
    try check(saved.regionalProjection?.deviceIds == [regionalCudaA, regionalCudaB] && saved.devices.isEmpty,
        "A fixed reviewed choice may have no observed accelerator row but must keep its stable ID")
    let region0 = MobileRegionalProjectionRoute(regionId: "mini-region-0", deviceId: regionalCudaB)
    let region1 = MobileRegionalProjectionRoute(regionId: "mini-region-1", deviceId: regionalCudaA)
    let change = MobileRegionalProjectionChange(enabled: true, routes: [region0, region1])
    let body = try GatewayClient.confirmedRegionalProjectionUpdate(saved, change: change)
    let payload = body["regionalProjection"] as? [String: Any]
    let expectedWire = [["regionId": "mini-region-0", "deviceId": regionalCudaB], ["regionId": "mini-region-1", "deviceId": regionalCudaA]]
    try check(Set(body.keys) == ["configSha256", "confirmed", "regionalProjection"] && body["configSha256"] as? String == String(repeating: "b", count: 64)
        && body["confirmed"] as? Bool == true && Set(payload?.keys.map { $0 } ?? []) == ["enabled", "routes"]
        && payload?["enabled"] as? Bool == true && payload?["routes"] as? [[String: String]] == expectedWire,
        "Regional confirmation may submit only exact original-region assignments, without allocating devices, RAM, or spill")
    _ = try GatewayClient.validatedAcceleratorSettings(regionalAcceleratorReview(routes: Array(expectedWire.reversed())), expectedRegionalProjection: change)
    try rejects { _ = try GatewayClient.validatedAcceleratorSettings(reply, expectedRegionalProjection: change) }
    var legacyReply = reply
    legacyReply.removeValue(forKey: "regionalProjection")
    let legacy = try GatewayClient.validatedAcceleratorSettings(legacyReply)
    try check(legacy.regionalProjection == nil, "A legacy host must not get the regional editor")
    try rejects { _ = try GatewayClient.validatedAcceleratorSettings(legacyReply, expectedRegionalProjection: change) }
    try rejects { _ = try GatewayClient.confirmedRegionalProjectionUpdate(legacy, change: change) }
    for routes in [[region0, region0], [.init(regionId: "mini-region-3", deviceId: regionalCudaA)],
        [.init(regionId: "mini-region-0", deviceId: "cuda:unreviewed")]] {
        try rejects { _ = try GatewayClient.confirmedRegionalProjectionUpdate(saved, change: .init(enabled: true, routes: routes)) }
    }
    let off = MobileRegionalProjectionChange(enabled: false, routes: [region0, region1])
    let offBody = try GatewayClient.confirmedRegionalProjectionUpdate(saved, change: off)["regionalProjection"] as? [String: Any]
    try check(offBody?["enabled"] as? Bool == false && offBody?["routes"] as? [[String: String]] == [],
        "Disabling regional projection must clear all routes, including unsaved selections")
    _ = try GatewayClient.validatedAcceleratorSettings(regionalAcceleratorReview(routes: [], enabled: false), expectedRegionalProjection: off)
    try rejects { _ = try GatewayClient.validatedAcceleratorSettings(regionalAcceleratorReview(routes: regionalSavedRoutes, enabled: false), expectedRegionalProjection: off) }
}

private func regionalCohortDeviceDraft() throws {
    let candidates = [regionalCudaA, regionalCudaB]
    let initial = try GatewayClient.validatedAcceleratorSettings(
        regionalAcceleratorReview(routes: [], enabled: false, deviceIds: [], candidateDeviceIds: candidates))
    guard let projection = initial.regionalProjection else { throw CheckFailure(message: "Missing cohort review") }
    var draft = MobileRegionalProjectionDraft(projection)
    try check(draft.deviceIds.isEmpty, "A candidate device was selected without an explicit choice")
    draft.setDevice("cuda:unreviewed", selected: true)
    try check(draft.deviceIds.isEmpty, "An unreviewed candidate became a fixed device")
    draft.setDevice(regionalCudaA, selected: true)
    draft.setDevice(regionalCudaB, selected: true)
    try check(draft.deviceIds == candidates, "The draft lost explicitly chosen fixed devices")
    try rejects { _ = try GatewayClient.confirmedRegionalProjectionUpdate(initial, change: draft.change) }
    draft.enabled = true
    draft.assign("mini-region-0", to: regionalCudaA)
    try rejects { _ = try GatewayClient.confirmedRegionalProjectionUpdate(initial, change: draft.change) }
    draft.assign("mini-region-1", to: regionalCudaB)
    let body = try GatewayClient.confirmedRegionalProjectionUpdate(initial, change: draft.change)
    let wire = body["regionalProjection"] as? [String: Any]
    try check(Set(body.keys) == ["configSha256", "confirmed", "regionalProjection"] && body["confirmed"] as? Bool == true
        && Set(wire?.keys.map { $0 } ?? []) == ["deviceIds", "enabled", "routes"] && wire?["deviceIds"] as? [String] == candidates
        && wire?["routes"] as? [[String: String]] == regionalSavedRoutes,
        "The confirmed cohort did not contain exactly chosen devices and routes")
    let configured = try GatewayClient.validatedAcceleratorSettings(regionalAcceleratorReview(routes: regionalSavedRoutes,
        deviceIds: Array(candidates.reversed()), candidateDeviceIds: candidates), expectedRegionalProjection: draft.change)
    guard let configuredProjection = configured.regionalProjection else { throw CheckFailure(message: "Missing cohort receipt") }
    draft = MobileRegionalProjectionDraft(configuredProjection)
    draft.setDevice(regionalCudaB, selected: false)
    try check(draft.deviceIds == [regionalCudaA] && draft.assignments["mini-region-1"] == nil,
        "Removing a fixed device left its regions assigned")
    draft.assign("mini-region-1", to: regionalCudaB)
    draft.setDevice(regionalCudaB, selected: true)
    try check(draft.assignments["mini-region-1"] == nil, "Reselecting a device restored routes the user removed")
    draft.setDevice(regionalCudaB, selected: false)
    draft.enabled = false
    let off = draft.change
    let offWire = try GatewayClient.confirmedRegionalProjectionUpdate(configured, change: off)["regionalProjection"] as? [String: Any]
    try check(offWire?["enabled"] as? Bool == false && offWire?["deviceIds"] as? [String] == [regionalCudaA]
        && offWire?["routes"] as? [[String: String]] == [], "Disabling must clear routes and preserve the exact remaining device")
    let single = try GatewayClient.validatedAcceleratorSettings(regionalAcceleratorReview(routes: [], enabled: false,
        deviceIds: [regionalCudaA], candidateDeviceIds: candidates), expectedRegionalProjection: off)
    try rejects { _ = try GatewayClient.validatedAcceleratorSettings(regionalAcceleratorReview(routes: [], enabled: false,
        deviceIds: [regionalCudaB], candidateDeviceIds: candidates), expectedRegionalProjection: off) }
    let legacy = try GatewayClient.validatedAcceleratorSettings(regionalAcceleratorReview(routes: regionalSavedRoutes))
    try rejects { _ = try GatewayClient.confirmedRegionalProjectionUpdate(legacy, change: off) }
    for selected in [[regionalCudaA, regionalCudaA], ["cuda:unreviewed"]] {
        try rejects { _ = try GatewayClient.confirmedRegionalProjectionUpdate(configured,
            change: .init(enabled: false, routes: [], deviceIds: selected)) }
    }
    guard let singleProjection = single.regionalProjection else { throw CheckFailure(message: "Missing single-device review") }
    draft = MobileRegionalProjectionDraft(singleProjection)
    draft.setDevice(regionalCudaA, selected: false)
    try check(!singleProjection.matches(draft.change), "Removing the last saved device was treated as a no-op")
    let emptyWire = try GatewayClient.confirmedRegionalProjectionUpdate(single, change: draft.change)["regionalProjection"] as? [String: Any]
    try check(emptyWire?["deviceIds"] as? [String] == [], "Removing every fixed device must send an explicit empty device set")
}

private func brainMapViewportScope() throws {
    var viewport = MobileBrainMapViewport()
    try check(MobileBrainMapViewport.zoomRange == 0.4...8 && viewport.zoom == 1,
        "The Brain Map must support 40–800% and open at 100%")
    viewport.zoom = 8
    viewport.selectedID = "test-region"
    let originalOrigin = viewport.originReset
    viewport.reset()
    try check(viewport.zoom == 1 && viewport.originReset != originalOrigin && viewport.selectedID == "test-region",
        "Reset must restore zoom and scroll origin without changing the selected node")
    let first = try JSONDecoder().decode(MobileBrainMapPage.self, from: Data("""
        {"schemaVersion":1,"regionId":"mini-region-0","view":"owners","available":true,"reason":"","records":[],
         "nextCursor":"one","graph":{"kind":"saved-owners","nodes":[],"edges":[]}}
        """.utf8))
    let next = try JSONDecoder().decode(MobileBrainMapPage.self, from: Data("""
        {"schemaVersion":1,"regionId":"mini-region-0","view":"owners","available":true,"reason":"","records":[],
         "nextCursor":"two","graph":{"kind":"saved-owners","nodes":[{"id":"a","label":"A"}],"edges":[]}}
        """.utf8))
    let firstScope = MobileSavedBrainMapViewportScope(brainID: "brain-1", page: first)
    try check(firstScope == MobileSavedBrainMapViewportScope(brainID: "brain-1", page: next),
        "New graph data within the same saved scope must not reset its viewport")
    try check(firstScope != MobileSavedBrainMapViewportScope(brainID: "brain-2", page: first),
        "A different brain must not reuse the old viewport")
}

private func savedBrainMapControlRows() throws {
    let modules = try JSONDecoder().decode(MobileBrainMapPage.self, from: Data("""
        {"schemaVersion":1,"regionId":"region-a","view":"modules","available":true,"reason":"","nextCursor":null,
         "records":[
           {"id":"controls-a","kind":"control-module","label":"Control module","detail":"Saved controls"},
           {"id":"links-a","kind":"module","label":"Connection module","detail":"Saved connections"}]}
        """.utf8))
    try check(modules.records[0].storedRowTarget?.view == "controls"
        && modules.records[0].storedRowTarget?.moduleId == "controls-a", "Control module did not open its own read")
    try check(modules.records[1].storedRowTarget?.view == "connections"
        && modules.records[1].storedRowTarget?.moduleId == "links-a", "Stock module routing changed")
    let owner = try JSONDecoder().decode(MobileBrainMapPage.Record.self, from: Data("""
        {"id":"inspection-a","kind":"control-module","moduleId":"controls-a","label":"Control module","detail":"Saved controls"}
        """.utf8))
    try check(owner.storedRowTarget?.moduleId == "controls-a" && owner.storedRowTarget?.view == "controls",
        "Owner inspection used its record ID instead of the saved module ID")
    let row = try JSONDecoder().decode(MobileBrainMapPage.self, from: Data("""
        {"schemaVersion":1,"regionId":"region-a","view":"controls","moduleId":"controls-a","row":1,"moduleRows":3,
         "available":true,"reason":"","nextCursor":"more-controls",
         "records":[{"id":"slot-a","kind":"control","label":"Retain gain","detail":"Stored value 0.25"}]}
        """.utf8))
    try check(row.storedRowView == "controls" && row.regionId == "region-a" && row.moduleId == "controls-a"
        && row.row == 1 && row.moduleRows == 3 && row.nextCursor == "more-controls",
        "The saved control row lost its view or navigation scope")
    try check(row.graph == nil && row.records[0].storedRowTarget == nil
        && row.records[0].label == "Retain gain" && row.records[0].detail == "Stored value 0.25",
        "Stored control evidence must remain a read-only label and detail")
}

private final class MemoryDefaults: UserDefaults, @unchecked Sendable {
    private var values: [String: Any] = [:]
    override func string(forKey key: String) -> String? { values[key] as? String }
    override func set(_ value: Any?, forKey key: String) { values[key] = value }
    override func removeObject(forKey key: String) { values[key] = nil }
}

@MainActor
private final class VoiceContractAudio: CompanionVoiceAudio {
    var transcription: ((Result<String, Error>) -> Void)?
    var began: (() -> Void)?
    var played = [String]()
    var listenCount = 0
    var waitingTailCount = 0
    func authorize() async throws {}
    func listen(_ completion: @escaping (Result<String, Error>) -> Void) throws { listenCount += 1; transcription = completion }
    func listenForInterruption(began: @escaping () -> Void, completion: @escaping (Result<String, Error>) -> Void) throws {
        self.began = began
        try listen(completion)
    }
    func finishListening() {}
    func finishInterruptionSoon() { waitingTailCount += 1 }
    func speak(_ text: String, monitor: CompanionVoicePlaybackMonitor?, completion: @escaping (Bool) -> Void) throws { played.append(text) }
    func interruptPlayback(whenQuiet: @escaping (Bool) -> Void) { whenQuiet(true) }
    func stop() { transcription = nil; began = nil }
}

private actor FakeGateway: CompanionGateway {
    func hostSpillDirectories(brainID: String, path: String?, offset: Int?) async throws -> MobileHostFolderPage {
        throw GatewayError(status: nil, message: "This fixture does not browse host folders.")
    }
    func authorizeSpillDirectories(brainID: String, reviewed: MobileResourceSettings, directories: [MobileHostFolderReview]) async throws -> MobileResourceSettings {
        throw GatewayError(status: nil, message: "This fixture does not authorize host folders.")
    }
    struct Attachment: Equatable {
        let brainID: String
        let mimeType: String
        let bytes: Data
    }
    var attachments: [Attachment] = []
    var pages: [Int: MessagePage] = [:]
    var requests: [(String, Int?)] = []
    var turns: [String] = []
    var sentText: [(String, String)] = []
    var callbacks: [String: @Sendable (ChatFrame) async -> Void] = [:]
    var completions: [String: CheckedContinuation<Void, Error>] = [:]
    var cancellations: [(String, String)] = []
    var cancelCount = 1
    var deferredHistory: CheckedContinuation<MessagePage, Error>?
    var holdHistory = false
    var retainedBuildMaterials: [MobileBuildMaterial] = []
    var resourceReply: MobileResourceSettings?
    var resourceWrites: [(String, Bool?)] = []
    var storageWrites: [(String, MobileStorageBudget)] = []
    var spillDriveRequests: [(String, String)] = []
    var spillDriveRequestError: GatewayError?
    var acceleratorReply: MobileAcceleratorSettings?
    var regionalWrites: [(String, MobileRegionalProjectionChange)] = []

    private func unexpected(_ route: String = #function) -> CheckFailure {
        CheckFailure(message: "Inert fixture must not call \(route)")
    }

    func listBrains() -> [BrainSummary] {
        [BrainSummary(id: "brain-1", name: "One", readiness: "ready"),
         BrainSummary(id: "brain-2", name: "Two", readiness: "ready")]
    }
    func listMessagePage(brainID: String, beforeSequence: Int?) async throws -> MessagePage {
        requests.append((brainID, beforeSequence))
        if holdHistory { return try await withCheckedThrowingContinuation { deferredHistory = $0 } }
        return pages[beforeSequence ?? 0] ?? MessagePage(messages: [], hasOlder: false, nextBeforeSequence: nil)
    }
    func streamChat(brainID: String, input: String, turnID: String, attachmentIDs: [String], replacesTurnID: String?,
        onFrame: @escaping @Sendable (ChatFrame) async -> Void) async throws {
        guard attachmentIDs.isEmpty, replacesTurnID == nil else { throw unexpected() }
        turns.append(turnID)
        sentText.append((brainID, input))
        callbacks[turnID] = onFrame
        try await withCheckedThrowingContinuation { completions[turnID] = $0 }
    }
    func savedTurn(brainID: String) throws -> SavedTurnInspection { throw unexpected() }
    func requestSavedTurnStudioReview(brainID: String, review: SavedTurnStudioReview) throws -> Bool { throw unexpected() }
    func resumeTurn(brainID: String, saved: SavedTurnResume,
        onFrame: @escaping @Sendable (ChatFrame) async -> Void) throws { throw unexpected() }
    func steerBestWork(brainID: String, turnID: String, episodeID: String, branchIndex: Int?, text: String) throws { throw unexpected() }
    func toolReview(brainID: String, turnID: String, actionID: String) throws -> MobileToolReview { throw unexpected() }
    func outstandingToolReviews(brainID: String) throws -> [MobileToolReviewReference] { throw unexpected() }
    func resolveToolReview(brainID: String, turnID: String, review: MobileToolReview, approve: Bool) throws -> String { throw unexpected() }
    func listQuestions(brainID: String) throws -> [MobileQuestion] { throw unexpected() }
    func answerQuestion(brainID: String, question: MobileQuestion, optionIDs: [String], text: String?) throws { throw unexpected() }
    func instanceState(brainID: String, operation: String?, revision: Int?) throws -> MobileInstanceState { throw unexpected() }
    func resourceSettings(brainID: String, reviewed: MobileResourceSettings?, mode: String?, percent: Int?, context: Int?,
                          confirmedRamAutoIncrease: Bool?) throws -> MobileResourceSettings {
        guard let resourceReply else { throw unexpected() }
        if reviewed != nil { resourceWrites.append((brainID, confirmedRamAutoIncrease)) }
        return resourceReply
    }
    func updateStorageBudget(brainID: String, reviewed: MobileResourceSettings, storage: MobileStorageBudget) throws -> MobileResourceSettings {
        guard reviewed.storage != nil, let resourceReply else { throw unexpected() }
        storageWrites.append((brainID, storage))
        return resourceReply
    }
    func requestSpillDrives(brainID: String, reviewed: MobileResourceSettings) throws -> MobileResourceSettings {
        guard reviewed.canRequestSpillDrives, let resourceReply else { throw unexpected() }
        spillDriveRequests.append((brainID, reviewed.configSha256))
        if let spillDriveRequestError { throw spillDriveRequestError }
        return resourceReply
    }
    func acceleratorSettings(brainID: String, reviewed: MobileAcceleratorSettings?, allocation: MobileAcceleratorAllocation?) throws -> MobileAcceleratorSettings {
        guard allocation == nil, let acceleratorReply else { throw unexpected() }
        return acceleratorReply
    }
    func updateRegionalProjection(brainID: String, reviewed: MobileAcceleratorSettings,
                                  change: MobileRegionalProjectionChange) throws -> MobileAcceleratorSettings {
        guard let acceleratorReply else { throw unexpected() }
        regionalWrites.append((brainID, change))
        return acceleratorReply
    }
    func brainSettings(brainID: String, reviewed: MobileBrainSettings?, change: MobileBrainSettingChange?) throws -> MobileBrainSettings { throw unexpected() }
    func generatedMedia(brainID: String, cursor: String?) throws -> MobileGeneratedMediaPage { throw unexpected() }
    func downloadGeneratedMedia(brainID: String, artifact: MobileGeneratedArtifact) throws -> MobileGeneratedMediaFile { throw unexpected() }
    func brainMap(brainID: String, regionID: String?, cursor: String?, view: String?, moduleID: String?, row: Int?, ownerID: String?, subjectID: String?) throws -> MobileBrainMapPage { throw unexpected() }
    func recoveryPoints(brainID: String) throws -> MobileRecoveryPoints { throw unexpected() }
    func createRecoveryPoint(brainID: String, label: String) throws { throw unexpected() }
    func restoreRecoveryPoint(brainID: String, point: MobileRecoveryPoint, revision: Int) throws { throw unexpected() }
    func evolutionRuns(brainID: String) throws -> [MobileEvolutionRun] { throw unexpected() }
    func evolveOnHost(brainID: String, intent: MobileEvolutionIntent) throws -> String { throw unexpected() }
    func agentStatus(brainID: String) throws -> MobileAgentStatus { throw unexpected() }
    func reviewAgentMerge(brainID: String, childID: String) throws -> MobileNativeMergeReview { throw unexpected() }
    func controlAgent(brainID: String, intent: MobileAgentIntent) throws -> String { throw unexpected() }
    func cancel(brainID: String, turnID: String) -> Int {
        cancellations.append((brainID, turnID)); return cancelCount
    }
    func pause(brainID: String, turnID: String) throws -> Bool { throw unexpected() }
    func uploadExperience(brainID: String, fileURL: URL, fileName: String, mimeType: String,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void) throws -> UploadReceipt {
        throw unexpected()
    }
    func uploadTaskFile(brainID: String, fileURL: URL, fileName: String, mimeType: String,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void) throws -> MobileTaskFile {
        let bytes = try Data(contentsOf: fileURL)
        attachments.append(Attachment(brainID: brainID, mimeType: mimeType, bytes: bytes))
        return MobileTaskFile(id: "staged-\(attachments.count)", displayName: fileName, bytes: bytes.count, sha256: "")
    }
    func removeTaskFile(brainID: String, fileID: String) throws { throw unexpected() }
    func exportBackup(brainID: String, selection: MobileBackupSelection) throws -> MobileBackupArtifact {
        let download = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: download) }
        try Data([1]).write(to: download)
        return try MobileBackupArtifact(download: download, suggestedFilename: "fixture.omni", brainID: brainID, selection: selection)
    }
    func importBackup(fileURL: URL) throws -> String { throw unexpected() }
    func buildOnHost(name: String, architecture: String, miniBpw: String?, personalized: Bool, selectionIDs: [String]) throws -> String { throw unexpected() }
    func stageBuildMaterial(fileURL: URL) throws -> MobileBuildMaterial { throw unexpected() }
    func listBuildMaterials() -> [MobileBuildMaterial] { retainedBuildMaterials }
    func removeBuildMaterial(id: String) throws { throw unexpected() }
    func mergeOnHost(name: String, parentIDs: [String]) throws -> MobileMergeResult { throw unexpected() }
    func mergeOperations() throws -> [MobileMergeOperation] { throw unexpected() }
    func controlMerge(id: String, command: String) throws -> MobileMergeOperation { throw unexpected() }
    func emit(_ frame: ChatFrame, turnID: String) async { await callbacks[turnID]?(frame) }
    func finish(_ turnID: String, error: Error? = nil) {
        if let error { completions.removeValue(forKey: turnID)?.resume(throwing: error) }
        else { completions.removeValue(forKey: turnID)?.resume() }
        callbacks[turnID] = nil
    }
    func configurePages(_ values: [Int: MessagePage]) { pages = values }
    func configureBuildMaterials(_ values: [MobileBuildMaterial]) { retainedBuildMaterials = values }
    func configureResources(_ reply: MobileResourceSettings) { resourceReply = reply }
    func declineSpillDriveRequest() { spillDriveRequestError = GatewayError(status: 409, message: "Studio did not approve the request.") }
    func configureAccelerators(_ reply: MobileAcceleratorSettings) { acceleratorReply = reply }
    func configureCancel(_ count: Int) { cancelCount = count }
    func deferHistory() { holdHistory = true }
    func releaseHistory(_ page: MessagePage) { deferredHistory?.resume(returning: page); deferredHistory = nil }
}

@main
@MainActor
struct CompanionContractChecks {
    static var passed = 0

    static func wait(_ condition: @escaping @MainActor () async -> Bool) async throws {
        for _ in 0..<300 {
            if await condition() { return }
            try await Task.sleep(nanoseconds: 1_000_000)
        }
        throw CheckFailure(message: "Inert callback did not reach its expected boundary")
    }

    private static func model(_ gateway: FakeGateway) -> CompanionViewModel {
        // No defaults/Keychain writes belong to the real application account.
        let defaults = MemoryDefaults(suiteName: "inert-not-persisted")!
        return CompanionViewModel(defaults: defaults, gateway: gateway, autoRestore: false)
    }

    static func ready(_ model: CompanionViewModel) async throws {
        model.refreshBrains()
        try await wait { model.selectedBrainID == "brain-1" && !model.isLoadingHistory && model.status == "Ready." }
    }

    static func mark(_ name: String) { passed += 1; print("PASS \(name)") }

    static func resourceSettingsReviewOwnership() async throws {
        let gateway = FakeGateway(), viewModel = model(gateway)
        var reply = resourceSettingsReply()
        reply["ramAutoIncrease"] = false
        await gateway.configureResources(try GatewayClient.validatedResourceSettings(reply))
        try await ready(viewModel)
        viewModel.refreshResources(brainID: "brain-1")
        try await wait { !viewModel.isReviewingResources && viewModel.resources != nil }
        let oldReview = viewModel.resourcesReviewID
        viewModel.refreshResources(brainID: "brain-1")
        try await wait { !viewModel.isReviewingResources }
        viewModel.refreshResources(brainID: "brain-1", reviewedID: oldReview, mode: "manual", percent: 75,
            context: 768, confirmedRamAutoIncrease: true)
        try check(viewModel.resourcesError != nil && !viewModel.isReviewingResources, "An obsolete review opened a write")
        viewModel.selectedBrainID = "brain-2"
        viewModel.refreshResources(brainID: "brain-2")
        try await wait { !viewModel.isReviewingResources && viewModel.resources != nil }
        let currentReview = viewModel.resourcesReviewID
        viewModel.refreshResources(brainID: "brain-1", reviewedID: currentReview, mode: "manual", percent: 75,
            context: 768, confirmedRamAutoIncrease: true)
        try check(!viewModel.isReviewingResources, "An unowned review opened a write")
        viewModel.refreshResources(brainID: "brain-2", reviewedID: currentReview, mode: "manual", percent: 75,
            context: 768, confirmedRamAutoIncrease: true)
        try await wait { !viewModel.isReviewingResources }
        let writes = await gateway.resourceWrites
        try check(writes.count == 1 && writes[0].0 == "brain-2" && writes[0].1 == true,
            "Only the current review may submit the confirmed value to its own brain")
    }

    static func regionalAcceleratorReviewOwnership() async throws {
        let gateway = FakeGateway(), viewModel = model(gateway)
        let candidates = [regionalCudaA, regionalCudaB]
        let reply = regionalAcceleratorReview(routes: regionalSavedRoutes, candidateDeviceIds: candidates)
        let settings = try GatewayClient.validatedAcceleratorSettings(reply)
        await gateway.configureAccelerators(settings)
        let off = MobileRegionalProjectionChange(enabled: false, routes: [], deviceIds: [regionalCudaA])
        try await ready(viewModel)
        viewModel.refreshAccelerators(brainID: "brain-1")
        try await wait { !viewModel.isReviewingAccelerators && viewModel.accelerators?.regionalProjection != nil }
        let oldReview = viewModel.acceleratorReviewID
        viewModel.refreshAccelerators(brainID: "brain-1")
        try await wait { !viewModel.isReviewingAccelerators }
        viewModel.refreshAccelerators(brainID: "brain-1", reviewedHash: settings.configSha256, reviewedID: oldReview, regionalProjection: off)
        try check(viewModel.acceleratorError != nil && !viewModel.isReviewingAccelerators,
            "A refresh with the same hash left an old regional confirmation live")
        viewModel.selectedBrainID = "brain-2"
        viewModel.refreshAccelerators(brainID: "brain-2")
        try await wait { !viewModel.isReviewingAccelerators && viewModel.accelerators?.regionalProjection != nil }
        let currentReview = viewModel.acceleratorReviewID
        viewModel.refreshAccelerators(brainID: "brain-1", reviewedHash: settings.configSha256, reviewedID: currentReview, regionalProjection: off)
        try check(!viewModel.isReviewingAccelerators, "Another brain's confirmation opened a write")
        let rejectedWrites = await gateway.regionalWrites
        try check(rejectedWrites.isEmpty, "An expired or cross-brain regional edit reached the gateway")
        await gateway.configureAccelerators(try GatewayClient.validatedAcceleratorSettings(regionalAcceleratorReview(routes: [], enabled: false,
            deviceIds: [regionalCudaA], candidateDeviceIds: candidates)))
        viewModel.refreshAccelerators(brainID: "brain-2", reviewedHash: settings.configSha256, reviewedID: currentReview, regionalProjection: off)
        try await wait { !viewModel.isReviewingAccelerators }
        let writes = await gateway.regionalWrites
        try check(writes.count == 1 && writes.first?.0 == "brain-2" && writes.first?.1 == off
            && viewModel.accelerators?.regionalProjection?.enabled == false && viewModel.accelerators?.regionalProjection?.deviceIds == [regionalCudaA],
            "Current regional confirmation did not apply its exact routes to the reviewed brain")
    }

    static func storageBudgetReviewOwnership() async throws {
        let gateway = FakeGateway(), viewModel = model(gateway)
        await gateway.configureResources(try GatewayClient.validatedResourceSettings(resourceStorageReply()))
        try await ready(viewModel)
        viewModel.refreshResources(brainID: "brain-1")
        try await wait { !viewModel.isReviewingResources && viewModel.resources?.storage != nil }
        let oldReview = viewModel.resourcesReviewID
        viewModel.refreshResources(brainID: "brain-1")
        try await wait { !viewModel.isReviewingResources }
        let manual = MobileStorageBudget(mode: .manual, bytes: 1_125_000_000, automaticIncrease: true)
        viewModel.refreshResources(brainID: "brain-1", reviewedID: oldReview, storage: manual)
        try check(viewModel.resourcesError != nil && !viewModel.isReviewingResources, "A stale review opened a storage write")
        viewModel.selectedBrainID = "brain-2"
        viewModel.refreshResources(brainID: "brain-2")
        try await wait { !viewModel.isReviewingResources && viewModel.resources?.storage != nil }
        let current = viewModel.resourcesReviewID
        viewModel.refreshResources(brainID: "brain-1", reviewedID: current, storage: manual)
        let early = await gateway.storageWrites
        try check(early.isEmpty && !viewModel.isReviewingResources, "A storage confirmation reached another brain")
        await gateway.configureResources(try GatewayClient.validatedResourceSettings(resourceStorageReply(mode: "manual",
            bytes: 1_125_000_000, automaticIncrease: true)))
        viewModel.refreshResources(brainID: "brain-2", reviewedID: current, storage: manual)
        try await wait { !viewModel.isReviewingResources }
        let writes = await gateway.storageWrites, ramWrites = await gateway.resourceWrites
        try check(writes.count == 1 && writes.first?.0 == "brain-2" && writes.first?.1 == manual && ramWrites.isEmpty
            && viewModel.resources?.storage == manual, "The current storage confirmation was not applied independently to its owner")
    }

    static func spillDriveRequestOwnership() async throws {
        let gateway = FakeGateway(), viewModel = model(gateway)
        let value = spillDriveRequestReply()
        let review = try GatewayClient.validatedResourceSettings(value)
        await gateway.configureResources(review)
        try await ready(viewModel)
        viewModel.refreshResources(brainID: "brain-1")
        try await wait { !viewModel.isReviewingResources && viewModel.resources != nil }
        let old = viewModel.resourcesReviewID
        viewModel.refreshResources(brainID: "brain-1")
        try await wait { !viewModel.isReviewingResources }
        viewModel.refreshResources(brainID: "brain-1", reviewedID: old, requestSpillDrives: true)
        try check(viewModel.resourcesError != nil && !viewModel.isReviewingResources, "An expired review opened a local approval request")
        viewModel.selectedBrainID = "brain-2"
        viewModel.refreshResources(brainID: "brain-2")
        try await wait { !viewModel.isReviewingResources && viewModel.resources != nil }
        let current = viewModel.resourcesReviewID
        viewModel.refreshResources(brainID: "brain-1", reviewedID: current, requestSpillDrives: true)
        let early = await gateway.spillDriveRequests
        try check(early.isEmpty && !viewModel.isReviewingResources, "A request for Studio approval escaped its owner brain")
        var saved = value
        saved["configSha256"] = String(repeating: "b", count: 64)
        let receipt = try GatewayClient.validatedSpillDriveRequestReceipt(saved, reviewed: review)
        await gateway.configureResources(receipt)
        viewModel.refreshResources(brainID: "brain-2", reviewedID: current, requestSpillDrives: true)
        try await wait { !viewModel.isReviewingResources }
        let writes = await gateway.spillDriveRequests, ramWrites = await gateway.resourceWrites, storageWrites = await gateway.storageWrites
        try check(writes.count == 1 && writes.first?.0 == "brain-2" && writes.first?.1 == review.configSha256
            && ramWrites.isEmpty && storageWrites.isEmpty && viewModel.resources?.configSha256 == receipt.configSha256,
            "The approved path-free request must be isolated to the current review and brain")
        await gateway.declineSpillDriveRequest()
        viewModel.refreshResources(brainID: "brain-2", reviewedID: viewModel.resourcesReviewID, requestSpillDrives: true)
        try await wait { !viewModel.isReviewingResources }
        try check(!viewModel.isRequestingSpillDrives && viewModel.resourcesError != nil && viewModel.resources == receipt
            && viewModel.status == "No spill drives were confirmed.", "Declining a later request must not replace the review or report prior success")
    }

    static func waitingVoice() async throws {
        for (outcome, mayContinue) in [("native-stop", true), ("completed", true), ("no-reply", true),
            ("only Stop ACK and EOF", false), ("generic error", false), ("suspended", false), ("detached", false),
            ("failure after Stop receipt", false), ("two terminal frames", false), ("foreground lost", false)] {
            let gateway = FakeGateway(), audio = VoiceContractAudio(), voice = model(gateway)
            try await ready(voice)
            voice.draft = "unaltered draft"
            guard let target = voice.voiceTarget else { throw CheckFailure(message: "Missing ready voice target") }
            voice.startVoice(audio: audio, target: target, allowSpokenInterrupt: true)
            try await wait { voice.voiceConversation.state == .listening }
            let previousMic = audio.transcription
            previousMic?(.success("original voice input"))
            try await wait { await gateway.turns.count == 1 }
            try check(audio.listenCount == 2, "Opt-in waiting turn did not open exactly one local recognizer")
            let original = await gateway.turns[0], waitingMic = audio.transcription
            previousMic?(.success("stale mic must not stop Studio"))
            let earlierStops = await gateway.cancellations.count
            try check(earlierStops == 0, "Initial recognition escaped its completed microphone ticket")
            waitingMic?(.success("  first interruption  "))
            waitingMic?(.success("duplicate final"))
            try await wait { await gateway.cancellations.count == 1 }
            let stopped = await gateway.cancellations[0]
            try check(stopped.0 == "brain-1" && stopped.1 == original && voice.isChatting,
                "Stop did not belong to the exact still-running voice turn")
            let submittedAfterAck = await gateway.sentText.map { $0.1 }
            try check(submittedAfterAck == ["original voice input"], "A Stop acknowledgment released the next message")
            if outcome == "foreground lost" { voice.voiceConversation.foregroundChanged(active: false, background: true) }
            switch outcome {
            case "completed": await gateway.emit(.result("old reply must not be spoken"), turnID: original)
            case "no-reply":
                await gateway.emit(.state("no-reply", nil), turnID: original)
                await gateway.emit(.result(""), turnID: original)
            case "only Stop ACK and EOF": break
            case "generic error": await gateway.emit(.failure("unmatched stop", true), turnID: original)
            case "suspended", "detached":
                await gateway.emit(.state(outcome, nil), turnID: original)
                await gateway.emit(.failure("transport closed", false), turnID: original)
            default:
                await gateway.emit(.state("stopped", nil), turnID: original)
                await gateway.emit(.failure("typed native stop unwind", false), turnID: original)
                if outcome == "two terminal frames" { await gateway.emit(.result("duplicate"), turnID: original) }
            }
            let submittedBeforeClose = await gateway.sentText.count
            try check(submittedBeforeClose == 1, "A terminal event released speech before the exact stream settled")
            await gateway.finish(original, error: outcome == "failure after Stop receipt" ? CheckFailure(message: "transport failed") : nil)
            if mayContinue {
                try await wait { await gateway.turns.count == 2 }
                let requests = await gateway.sentText, successor = await gateway.turns[1]
                try check(requests.map { $0.1 } == ["original voice input", "first interruption"] && requests.last?.0 == "brain-1" && successor != original,
                    "Follow-up lost the first final transcript, brain, or fresh turn identity")
                waitingMic?(.success("late final from old waiting mic"))
                let finalStops = await gateway.cancellations.count
                try check(finalStops == 1, "A stale waiting mic stopped the new turn")
                voice.disconnect()
                await gateway.finish(successor)
            } else {
                try await wait { !voice.isChatting }
                let requests = await gateway.sentText.count
                try check(requests == 1 && voice.voiceConversation.state == .idle, "Unconfirmed \(outcome) released speech")
            }
            try check(voice.draft == "unaltered draft" && voice.queuedCount == 0 && audio.played.isEmpty,
                "Voice consumed the text draft or queue or played an obsolete reply")
        }
        mark("Opt-in waiting voice stops only its exact turn; one final waits for positive settlement and preserves drafts")
    }

    static func waitingVoiceHandoff() async throws {
        enum Outcome: CaseIterable { case completed, stopped, unstarted, disconnected, timedOut, foregroundLost }
        for outcome in Outcome.allCases {
            let gateway = FakeGateway(), audio = VoiceContractAudio(), model = Self.model(gateway)
            try await ready(model)
            guard let target = model.voiceTarget else { throw CheckFailure(message: "Missing voice target") }
            model.startVoice(audio: audio, target: target, allowSpokenInterrupt: true)
            try await wait { model.voiceConversation.state == .listening }
            audio.transcription?(.success("Start"))
            try await wait { await gateway.turns.count == 1 }
            let original = await gateway.turns[0], began = audio.began, final = audio.transcription
            if outcome != .unstarted { began?() }

            if outcome == .stopped { await gateway.emit(.state("stopped", nil), turnID: original) }
            else {
                await gateway.emit(.replyCommitted("Old reply"), turnID: original)
                await gateway.emit(.phase("Saving"), turnID: original)
            }
            try check(audio.waitingTailCount == (outcome == .unstarted ? 0 : 1),
                "Studio ending generation must bound only speech already in progress, once")
            if outcome == .unstarted {
                try check(!model.voiceConversation.isWaitingMonitored && audio.transcription == nil,
                    "An untouched waiting microphone stayed open after generation")
                began?()
                final?(.success("Speech after generation ended"))
            } else if outcome == .completed || outcome == .disconnected {
                final?(.success("  Finish this thought  "))
            } else if outcome == .foregroundLost {
                model.voiceConversation.foregroundChanged(active: false, background: true)
                final?(.success("Stale foreground speech"))
            }
            let beforeReceipt = await gateway.sentText.map { $0.1 }
            try check(beforeReceipt == ["Start"] && audio.played.isEmpty, "An early frame released a voice turn")

            if outcome == .stopped { await gateway.emit(.failure("Native stop unwind", false), turnID: original) }
            else { await gateway.emit(.result("Old reply"), turnID: original) }
            await gateway.finish(original, error: outcome == .disconnected ? CheckFailure(message: "Connection lost before settlement") : nil)
            if outcome == .stopped || outcome == .timedOut {
                try await wait { !model.isChatting }
                try check(audio.played.isEmpty && model.voiceConversation.state == .waiting && audio.waitingTailCount == 1,
                    "An exact receipt must wait for the already-bounded microphone final")
                if outcome == .stopped { final?(.success("Finish this thought")) }
                else { final?(.failure(CheckFailure(message: "Microphone final timed out"))) }
            }

            switch outcome {
            case .completed, .stopped:
                try await wait { await gateway.turns.count == 2 }
                final?(.success("Duplicate final from the old microphone"))
                let followups = await gateway.sentText.map { $0.1 }, next = await gateway.turns[1]
                try check(followups == ["Start", "Finish this thought"] && next != original && audio.played.isEmpty,
                    "Owned speech did not replace old playback exactly once on a new ticket")
                model.disconnect()
                await gateway.finish(next)
            case .unstarted, .timedOut:
                try await wait { audio.played == ["Old reply"] }
            case .disconnected, .foregroundLost:
                try await wait { !model.isChatting }
                try check(audio.played.isEmpty && model.voiceConversation.state == .idle,
                    "Unverified or foreground-lost audio was retained")
            }
            let cancellations = await gateway.cancellations
            let total = await gateway.turns.count
            try check(cancellations.isEmpty && total == (outcome == .completed || outcome == .stopped ? 2 : 1),
                "Late or unowned speech reached Studio or requested a Stop")
        }
        mark("iOS waiting speech crosses only the exact settled handoff, with bounded local finalization")
    }

    static func main() async throws {
        let backups = model(FakeGateway())
        try await ready(backups)
        let full = MobileBackupSelection(mode: .current, includeRawHistory: true)
        try check(backups.includeRawHistory, "A new backup no longer includes history by default")
        backups.exportBackup(full)
        try await wait { !backups.isCopyingArchive }
        try check(backups.exportedArchive?.selection == full, "The full backup was not ready to share")
        let readyStatus = backups.status
        backups.includeRawHistory = false
        try check(backups.exportedArchive == nil && backups.status != readyStatus, "A stale full backup was still offered for sharing")
        backups.exportBackup(full)
        try check(!backups.isCopyingArchive, "An outdated confirmation started a full backup")
        let filtered = MobileBackupSelection(mode: .privateArchive, includeRawHistory: false)
        backups.exportBackup(filtered)
        try await wait { !backups.isCopyingArchive }
        try check(backups.exportedArchive?.selection == filtered, "The approved history choice did not reach the new backup")
        mark("Changing raw-history inclusion retires a previously shareable backup and blocks stale confirmation")
        try resourceSettingsCapability()
        mark("RAM & context keeps legacy payloads and sends and verifies only the exact changed preference")
        try await resourceSettingsReviewOwnership()
        mark("RAM & context accepts confirmation only for the current brain and review")
        try storageBudgetContract()
        mark("Storage budgets use exact decimal bytes, respect capability and verify the confirmed receipt")
        try resourceSpillCapability()
        mark("Spill storage clears reviewed automatic increases when off and requires an exact spill receipt")
        try spillDriveRequestContract()
        mark("Spill-drive requests send no paths and only succeed with a new authorized resource revision")
        try await storageBudgetReviewOwnership()
        mark("Storage budget confirmation stays within its current brain and resource review")
        try await spillDriveRequestOwnership()
        mark("Paired spill-drive approval is scoped to the current owned resource review")
        try googleWorkspaceSignInReview()
        mark("Google Workspace sends only an exact reviewed Studio consent request for the selected brain")
        try malformedRegionalAcceleratorReview()
        mark("Regional accelerator review rejects unreviewed or duplicate routes")
        try rejectedRegionalCandidateReview()
        mark("Regional cohorts require unique reviewed candidates covering their current devices")
        try confirmedRegionalAcceleratorUpdate()
        mark("Regional accelerator changes isolate the payload and require the exact Studio receipt")
        try regionalCohortDeviceDraft()
        mark("Regional cohorts stage and remove exact fixed devices without keeping removed routes")
        try await regionalAcceleratorReviewOwnership()
        mark("Regional accelerator confirmation stays with the current brain and current review")
        try brainMapViewportScope()
        mark("Brain Map zoom resets the origin and keeps viewport identity within its graph and selected brain")
        try savedBrainMapControlRows()
        mark("Saved control rows preserve their view, scope, and read-only records")
        let voiceGateway = FakeGateway()
        let voiceModel = model(voiceGateway)
        let voiceAudio = VoiceContractAudio()
        try await ready(voiceModel)
        voiceModel.draft = "do not send this draft"
        guard let voiceTarget = voiceModel.voiceTarget else { throw CheckFailure(message: "Ready voice target missing") }
        voiceModel.startVoice(audio: voiceAudio, target: voiceTarget)
        try await wait { voiceModel.voiceConversation.state == .listening }
        voiceAudio.transcription?(.success("spoken message"))
        try await wait { await voiceGateway.turns.count == 1 }
        try check(voiceAudio.listenCount == 1, "Default voice reopened the microphone during generation")
        let voiceTurn = await voiceGateway.turns[0]
        let sent = await voiceGateway.sentText.first
        try check(sent?.0 == "brain-1" && sent?.1 == "spoken message", "Voice used the wrong brain, input, or route")
        try check(voiceModel.draft == "do not send this draft", "Voice changed the ordinary composer")
        await voiceGateway.emit(.token("provisional"), turnID: voiceTurn)
        await voiceGateway.emit(.replyCommitted("early reply"), turnID: voiceTurn)
        try check(voiceAudio.played.isEmpty, "Voice played an incomplete stream")
        await voiceGateway.emit(.result("final reply"), turnID: voiceTurn)
        await voiceGateway.finish(voiceTurn)
        try await wait { voiceAudio.played == ["final reply"] }
        voiceModel.disconnect()
        try check(voiceModel.voiceConversation.state == .idle, "Disconnect did not stop voice")
        mark("Voice uses the ready brain's terminal reply without consuming the draft")
        try await waitingVoice()
        try await waitingVoiceHandoff()

        let fields: [String: Any] = ["schemaVersion": 1, "protocolVersion": 2,
            "token": String(repeating: "A", count: 43), "device": ["id": "device-1"]]
        try check(try GatewayClient.validatedPairingFields(fields).1 == "device-1", "Pairing fields changed")
        for key in ["schemaVersion", "protocolVersion", "token", "device"] {
            var bad = fields; bad[key] = key == "token" ? "short" : NSNull()
            try rejects { _ = try GatewayClient.validatedPairingFields(bad) }
        }
        try rejects { try GatewayClient.validateProtocolVersion(true) }
        try rejects { _ = try GatewayClient.normalizedEndpoint("http://127.not-loopback.0.0.1:41837") }
        mark("protocol 2, schema 1 and bounded credentials")

        try check(GatewayClient.experienceMimeType(fileName: "native.SKILL", suggested: "") == "application/zip", "Skill archive MIME")
        try check(GatewayClient.experienceMimeType(fileName: "native.zip", suggested: "x-custom") == "application/zip", "ZIP MIME")
        try check(GatewayClient.encodedFileName("100%20 日本.skill").removingPercentEncoding == "100%20 日本.skill", "Filename changed")
        mark("Learn archives and exact filename encoding")

        var sequence: Int?
        let unknown = Data(#"{"type":"stream","event":{"type":"future","brainId":"b","turnId":"t","sequence":0}}"#.utf8)
        try check(try GatewayClient.correlatedChatFrame(unknown, brainID: "b", turnID: "t", lastSequence: &sequence) == nil, "Unknown event should be ignored")
        try rejects { _ = try GatewayClient.correlatedChatFrame(unknown, brainID: "b", turnID: "t", lastSequence: &sequence) }
        let wrong = Data(#"{"type":"result","turnId":"wrong","brainMessage":{"content":"wrong"}}"#.utf8)
        try rejects { _ = try GatewayClient.correlatedChatFrame(wrong, brainID: "b", turnID: "t", lastSequence: &sequence) }
        let committed = Data(#"{"type":"stream","event":{"type":"chat-reply-committed","brainMessage":{"content":"kept"}}}"#.utf8)
        try check(GatewayClient.parseChatFrame(committed) == .replyCommitted("kept"), "Committed reply missing")
        try check(GatewayClient.parseChatFrame(committed)?.isTerminal == false, "Committed is not terminal")
        let studioReview = Data(#"{"type":"stream","event":{"type":"chat-action","mobileReviewAvailable":false,"actionEvent":{"id":"studio-ask","state":"approval-required","action":{"kind":"tool"}}}}"#.utf8)
        try check(GatewayClient.parseChatFrame(studioReview) == .toolReview("studio-ask", pending: false, label: "Approval needed in Studio"),
            "A separate Studio review must not become a phone approval button")
        let stopped = Data(#"{"type":"error","error":"stopped","cancelled":true}"#.utf8)
        try check(GatewayClient.parseChatFrame(stopped) == .failure("stopped", true) &&
            GatewayClient.parseChatFrame(stopped)?.isTerminal == true, "Terminal error lost its cancellation disposition")
        try rejects { try GatewayClient.requireTerminalFrame(false) }
        try GatewayClient.requireTerminalFrame(true)
        mark("correlated ordered stream, unknown events and terminal EOF")

        let page = try GatewayClient.validatedMessagePage(["messages": [], "hasOlder": true, "nextBeforeSequence": 20], beforeSequence: 40)
        try check(page.hasOlder && page.messages.isEmpty && page.nextBeforeSequence == 20, "Empty ledger page must keep its cursor")
        for cursor in [40, 0, 9_007_199_254_740_992] {
            try rejects { _ = try GatewayClient.validatedMessagePage(["messages": [], "hasOlder": true, "nextBeforeSequence": cursor], beforeSequence: 40) }
        }
        mark("decreasing safe history cursors, including action-only pages")

        let receipt = try GatewayClient.validatedUploadReceipt(["schemaVersion": 1, "fileName": "x.skill", "bytes": 10,
            "results": [["warnings": ["partial"], "coverage": ["complete": false]]]])
        try check(receipt.warnings.count == 2, "Warnings or incomplete coverage silently lost")
        try rejects { _ = try GatewayClient.validatedUploadReceipt(["fileName": "x.skill"]) }
        mark("truthful learning receipts and warnings")

        let observedDeviceID = "gpu:inert"
        let allocationHash = String(repeating: "b", count: 64)
        let observed: [String: Any] = ["schemaVersion": 1, "configSha256": allocationHash, "allowAutomaticIncrease": true, "devices": [[
            "id": observedDeviceID, "label": "Inert GPU", "kind": "gpu", "backend": "mps", "unifiedMemory": true,
            "totalBytes": 8192, "availableBytes": NSNull(),
            "allocation": ["deviceId": observedDeviceID, "enabled": true, "mode": "auto", "percent": 90,
                           "autoIncrease": false]
        ]]]
        let acceleratorReview = try GatewayClient.validatedAcceleratorSettings(observed)
        let requestedAllocation = MobileAcceleratorAllocation(deviceId: observedDeviceID, enabled: true,
            mode: "manual", percent: 42, autoIncrease: true)
        let update = try GatewayClient.confirmedAcceleratorUpdate(acceleratorReview, allocation: requestedAllocation)
        let wire = update["allocation"] as? [String: Any]
        try check(Set(update.keys) == ["configSha256", "confirmed", "allocation"] &&
            update["configSha256"] as? String == allocationHash && update["confirmed"] as? Bool == true &&
            wire?["deviceId"] as? String == "gpu:inert" && wire?["mode"] as? String == "manual" &&
            wire?["percent"] as? Int == 42 && wire?["enabled"] as? Bool == true && wire?["autoIncrease"] as? Bool == true,
            "Confirmed accelerator request did not preserve the exact reviewed device and share")
        try rejects {
            _ = try GatewayClient.confirmedAcceleratorUpdate(acceleratorReview,
                allocation: .init(deviceId: "gpu:unreviewed", enabled: true, mode: "manual", percent: 42, autoIncrease: false))
        }
        try rejects {
            _ = try GatewayClient.confirmedAcceleratorUpdate(acceleratorReview,
                allocation: .init(deviceId: observedDeviceID, enabled: true, mode: "manual", percent: 101, autoIncrease: false))
        }
        var fixedCapReview = observed
        fixedCapReview["allowAutomaticIncrease"] = false
        let fixedCap = try GatewayClient.validatedAcceleratorSettings(fixedCapReview)
        try rejects { _ = try GatewayClient.confirmedAcceleratorUpdate(fixedCap, allocation: requestedAllocation) }
        var fixedAllocation = requestedAllocation
        fixedAllocation.autoIncrease = false
        _ = try GatewayClient.confirmedAcceleratorUpdate(fixedCap, allocation: fixedAllocation)
        mark("confirmed accelerator allocation uses an observed device and exact reviewed hash")

        let brainSettingsWire: [String: Any] = ["schemaVersion": 1, "brainId": "brain-fixture", "configSha256": allocationHash,
            "onlineLearning": true, "activeMode": false, "bestWorkEnabled": false, "bestWorkExplorationBranches": 16,
            "autoLoad": false, "autoLoadRevision": 4]
        let reviewedSettings = try GatewayClient.validatedBrainSettings(brainSettingsWire, brainID: "brain-fixture")
        let settingsUpdate = try GatewayClient.confirmedBrainSettingChange(brainID: "brain-fixture", reviewed: reviewedSettings, change: .toggle(.autoLoad, true))
        try check(Set(settingsUpdate.keys) == ["brainId", "configSha256", "confirmed", "setting", "value", "autoLoadRevision"] &&
            settingsUpdate["autoLoadRevision"] as? Int == 4 && settingsUpdate["setting"] as? String == "autoLoad" &&
            settingsUpdate["value"] as? Bool == true && settingsUpdate["confirmed"] as? Bool == true,
            "The confirmed Auto-load update must retain both exact revisions and the selected brain")
        try rejects { _ = try GatewayClient.validatedBrainSettings(brainSettingsWire, brainID: "foreign-brain") }
        try rejects { _ = try GatewayClient.confirmedBrainSettingChange(brainID: "brain-fixture", reviewed: reviewedSettings, change: .candidates(17)) }
        mark("confirmed brain settings bind the exact owner and Auto-load revision")

        let galleryWire: [String: Any] = ["schemaVersion": 1, "brainId": "brain-fixture", "nextCursor": "exact-cursor",
            "artifacts": [["id": "native-picture", "modality": "image", "mimeType": "image/png", "bytes": 128,
                "createdAt": "2026-11-27T00:00:00Z", "available": true, "playbackId": "local-lease"]]]
        let gallery = try GatewayClient.validatedGeneratedMedia(galleryWire, brainID: "brain-fixture", cursor: nil)
        try check(gallery.artifacts.first?.canDownload == true && gallery.nextCursor == "exact-cursor", "A valid scoped artifact was lost")
        try rejects { _ = try GatewayClient.validatedGeneratedMedia(galleryWire, brainID: "foreign-brain", cursor: nil) }
        try rejects { _ = try GatewayClient.validatedGeneratedMedia(galleryWire, brainID: "brain-fixture", cursor: "exact-cursor") }
        try check(MobileGeneratedArtifact.matchesType(Data([137, 80, 78, 71, 13, 10, 26, 10]), mimeType: "image/png") &&
            !MobileGeneratedArtifact.matchesType(Data("<svg/>".utf8), mimeType: "image/png"), "Gallery accepted a mislabeled file")
        mark("generated media requires exact owner, advancing cursor and verified file signature")

        let agents: [String: Any] = [
            "schemaVersion": 1, "brainId": "brain-1", "canMessage": true, "helpers": [],
            "forkReview": ["id": "fork-review", "expiresAt": "2026-11-27T00:02:00Z"],
            "native": [["id": "fork-1", "name": "Native fixture", "state": "idle"]],
            "jobs": [["id": "job-1", "childId": "fork-1", "kind": "merge", "state": "queued",
                      "updatedAt": "2026-11-27T00:00:00Z", "canStop": false]]
        ]
        let agentStatus = try GatewayClient.validatedAgentStatus(agents, brainID: "brain-1")
        try check(agentStatus.native.first?.id == "fork-1" && agentStatus.jobs.first?.canStop == false, "Wrong native fork or merge stop authority")
        try check(agentStatus.forkReview?.id == "fork-review", "Scoped fork review was lost")
        try rejects { _ = try GatewayClient.validatedAgentStatus(agents, brainID: "brain-2") }
        let agentRequest = try GatewayClient.confirmedAgentRequest(.message(childID: "fork-1", requestID: "actual-message", text: "Hello"))
        try check(Set(agentRequest.keys) == ["command", "confirmed", "childId", "requestId", "text"] &&
            agentRequest["command"] as? String == "message-native" && agentRequest["confirmed"] as? Bool == true &&
            agentRequest["childId"] as? String == "fork-1" && agentRequest["requestId"] as? String == "actual-message",
            "Native message lost its exact reviewed target or request ID")
        try rejects { _ = try GatewayClient.confirmedAgentRequest(.message(childID: "fork-1", requestID: "id", text: String(repeating: "é", count: 2049))) }
        let createFork = try GatewayClient.confirmedAgentRequest(.createFork(reviewID: "fork-review", name: "Reviewed name"))
        try check(Set(createFork.keys) == ["command", "confirmed", "reviewId", "name"] &&
            createFork["command"] as? String == "create-native-fork" && createFork["confirmed"] as? Bool == true &&
            createFork["reviewId"] as? String == "fork-review" && createFork["name"] as? String == "Reviewed name",
            "Fork creation lost its exact review, name, or confirmation")
        try rejects { _ = try GatewayClient.confirmedAgentRequest(.createFork(reviewID: "fork-review", name: "unsafe\nname")) }
        let applyMerge = try GatewayClient.confirmedAgentRequest(.confirmMerge(reviewID: "merge-review", childID: "fork-1"))
        try check(Set(applyMerge.keys) == ["command", "confirmed", "reviewId", "childId"] &&
            applyMerge["command"] as? String == "confirm-native-merge" && applyMerge["confirmed"] as? Bool == true &&
            applyMerge["reviewId"] as? String == "merge-review" && applyMerge["childId"] as? String == "fork-1",
            "Merge confirmation lost its reviewed fork or review ID")
        mark("agent list and confirmed native control contracts")

        let captureGateway = FakeGateway()
        let captureModel = model(captureGateway)
        try await ready(captureModel)
        captureModel.draft = "Keep this draft, including its spacing. "
        let captureTarget = try captureModel.captureTarget ?? { throw CheckFailure(message: "Ready chat has no capture target") }()
        let originalPhoto = Data([0xff, 0xd8, 0x00, 0xab, 0xff, 0xd9])
        let originalAudio = Data([0, 0, 0, 24, 0x66, 0x74, 0x79, 0x70, 0xff])
        for (kind, bytes, mime) in [(CapturedTaskMediaKind.photo, originalPhoto, "image/jpeg"),
            (.microphone, originalAudio, "audio/mp4")] {
            let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: path) }
            try bytes.write(to: path)
            captureModel.attachCapturedTaskMedia(path, kind: kind, target: captureTarget)
            try await wait { !captureModel.isAttaching }
            let attachment = await captureGateway.attachments.last
            try check(attachment == .init(brainID: "brain-1", mimeType: mime, bytes: bytes), "Capture was not staged as the original task file")
            try check(!FileManager.default.fileExists(atPath: path.path), "Capture's private staging was not retired")
        }
        let captureTurns = await captureGateway.turns
        try check(captureModel.draftTaskFiles.map(\.id) == ["staged-1", "staged-2"] &&
            captureModel.draft == "Keep this draft, including its spacing. " && captureTurns.isEmpty,
            "Attaching capture modified/submitted draft instead of adding pending attachments")
        mark("phone camera and microphone stage original bytes as task attachments without sending the draft")

        let emptyCapture = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: emptyCapture) }
        try Data().write(to: emptyCapture)
        captureModel.attachCapturedTaskMedia(emptyCapture, kind: .microphone, target: captureTarget)
        try await wait { !captureModel.isAttaching }
        let countAfterEmpty = await captureGateway.attachments.count
        try check(countAfterEmpty == 2 && !FileManager.default.fileExists(atPath: emptyCapture.path),
            "Empty microphone media was uploaded or retained")
        mark("empty phone capture cannot reach the gateway")

        let staleCapture = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: staleCapture) }
        try originalPhoto.write(to: staleCapture)
        captureModel.disconnect()
        captureModel.attachCapturedTaskMedia(staleCapture, kind: .photo, target: captureTarget)
        let countAfterDisconnect = await captureGateway.attachments.count
        try check(countAfterDisconnect == 2 && !FileManager.default.fileExists(atPath: staleCapture.path),
            "Capture escaped disconnected session or left a private file")
        mark("stale capture cannot upload to a disconnected session")

        let history = FakeGateway()
        let existing = GatewayMessage(id: "m1", role: "brain", content: "newer", createdAt: "now")
        let old = GatewayMessage(id: "m0", role: "human", content: "older", createdAt: "before")
        await history.configurePages([0: MessagePage(messages: [existing], hasOlder: true, nextBeforeSequence: 100),
            100: MessagePage(messages: [], hasOlder: true, nextBeforeSequence: 50),
            50: MessagePage(messages: [old, existing], hasOlder: false, nextBeforeSequence: nil)])
        let paging = model(history); try await ready(paging)
        paging.loadEarlier(); try await wait { await history.requests.count == 2 && !paging.isLoadingHistory }
        try check(paging.hasOlderMessages && paging.messages.count == 1, "Empty history page stopped pagination")
        paging.loadEarlier(); try await wait { await history.requests.count == 3 && !paging.isLoadingHistory }
        try check(paging.messages.map(\.id) == ["m0", "m1"] && !paging.hasOlderMessages, "History duplicated or misordered")
        mark("actual view-model Load earlier, empty pages and deduplication")

        let gateway = FakeGateway(); let chat = model(gateway); try await ready(chat)
        chat.draft = "first"; chat.sendOrQueue()
        try await wait { await gateway.turns.count == 1 }
        let turn = await gateway.turns[0]
        chat.draft = "queued"; chat.sendOrQueue()
        try check(chat.queuedCount == 1, "Queue missing")
        chat.selectedBrainID = "brain-2"
        try check(chat.selectedBrainID == "brain-1", "Active turn changed brain")
        chat.stopTurn(); try await wait { await gateway.cancellations.count == 1 }
        try check(chat.isChatting && chat.isStopping && chat.queuedCount == 1, "Cancel request falsely acknowledged or erased queue")
        await gateway.emit(.state("stopped", nil), turnID: turn)
        await gateway.emit(.failure("stopped", true), turnID: turn)
        await gateway.finish(turn)
        try await wait { !chat.isChatting }
        chat.selectedBrainID = "brain-2"
        try check(chat.selectedBrainID == "brain-1", "Retained queue can cross brains")
        try check(chat.queuedCount == 1, "Stopped queue was drained")
        mark("Stop awaits acknowledgement, keeps queue and brain ownership")

        chat.sendNextQueued(); try await wait { await gateway.turns.count == 2 }
        let second = await gateway.turns[1]
        await gateway.emit(.replyCommitted("persisted"), turnID: second)
        try check(chat.messages.last?.pending == false && chat.isChatting, "Committed visible reply keeps spinner or ends turn early")
        await gateway.emit(.state("suspended", nil), turnID: second)
        await gateway.emit(.failure("generic exact pause receipt", false), turnID: second)
        await gateway.finish(second); try await wait { !chat.isChatting }
        try check(chat.status == "Turn paused in Studio.", "Typed pause overwritten by generic error/Ready")
        mark("reply-complete presentation and typed suspension disposition")

        await gateway.configureCancel(0)
        chat.draft = "third"; chat.sendOrQueue(); try await wait { await gateway.turns.count == 3 }
        let third = await gateway.turns[2]
        chat.stopTurn(); try await wait { await gateway.cancellations.count == 2 }
        try check(chat.isChatting && !chat.status.hasPrefix("Stopped"), "Zero cancel count pretended stop")
        await gateway.emit(.result("finished naturally"), turnID: third)
        await gateway.finish(third); try await wait { !chat.isChatting }
        try check(chat.status == "Turn finished. Queued messages are kept.", "Natural finish mislabeled stopped")
        mark("zero cancel count never claims an acknowledged stop")

        chat.draft = "late"; chat.sendOrQueue(); try await wait { await gateway.turns.count == 4 }
        let late = await gateway.turns[3]
        chat.disconnect()
        await gateway.emit(.token("must not appear"), turnID: late)
        await gateway.finish(late)
        for _ in 0..<5 { await Task.yield() }
        try check(!chat.isPaired && chat.messages.isEmpty && chat.status.hasPrefix("Disconnected"), "Late chat changed disconnected state")
        mark("late stream completion cannot mutate a disconnected session")

        let slowHistory = FakeGateway(); await slowHistory.deferHistory()
        let disconnected = model(slowHistory); disconnected.refreshBrains()
        try await wait { await slowHistory.deferredHistory != nil }
        disconnected.disconnect()
        await slowHistory.releaseHistory(MessagePage(messages: [existing], hasOlder: true, nextBeforeSequence: 100))
        for _ in 0..<5 { await Task.yield() }
        try check(disconnected.messages.isEmpty && !disconnected.hasOlderMessages, "Late history resurrected old connection")
        mark("late history cannot resurrect disconnected state")

        let buildGateway = FakeGateway()
        let selection = MobileBuildMaterial(id: "original-claim", name: "notes.txt", bytes: 12)
        await buildGateway.configureBuildMaterials([selection])
        let build = model(buildGateway)
        build.refreshBuildMaterials()
        try await wait { !build.isPreparingBuildFiles }
        try check(build.buildMaterials == [selection] && build.buildError == nil, "Reopening Build lost the host's saved selection")
        build.disconnect()
        try check(build.buildMaterials.isEmpty, "Disconnected phone still shows saved Build selections")
        mark("Build lists the paired host's retained selections")

        let unready = model(FakeGateway()); unready.draft = "keep this draft"; unready.sendOrQueue()
        try check(unready.draft == "keep this draft" && !unready.isChatting, "Rejected send erased draft")
        mark("unready send preserves the user's draft")
        print("\(passed) native Swift inert contract groups passed. No iOS UI runtime or model was used.")
    }
}
