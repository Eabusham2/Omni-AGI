package ai.omniagi.companion

import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedReader
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.io.InputStreamReader
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.security.SecureRandom
import java.security.cert.CertificateException
import java.security.cert.X509Certificate
import java.util.concurrent.ConcurrentHashMap
import javax.net.ssl.SSLContext
import javax.net.ssl.HttpsURLConnection
import javax.net.ssl.TrustManager
import javax.net.ssl.X509TrustManager

data class PairedSession(
    val endpoint: String,
    val token: String,
    val deviceId: String,
    val certificateSha256: String?,
)

data class BrainItem(
    val id: String,
    val name: String,
    val readiness: String,
    val architectureLabel: String? = null,
    val architectureChoice: String? = null,
) {
    val displayName: String
        get() = listOfNotNull(name, architectureLabel).joinToString(" · ")

    override fun toString(): String = if (readiness == "ready") displayName else "$displayName · $readiness"
}

data class SavedTurnResume(val turnId: String, val checkpointId: String, val executionId: String? = null)
sealed interface SavedTurnInspection {
    data object None : SavedTurnInspection
    data class Ready(val saved: SavedTurnResume) : SavedTurnInspection
    data class StudioReview(val id: String, val fileCount: Int?, val disclosure: String? = null,
        val page: Int = 1, val pageCount: Int = 1, val pageSha256: String? = null, val route: String? = null) : SavedTurnInspection {
        val isConnection get() = route == "connection-review" || fileCount == null && disclosure == null
    }
}
data class MobileTaskFile(val id: String, val displayName: String, val bytes: Long, val sha256: String)
data class MobileBuildMaterial(val id: String, val name: String, val bytes: Long)
enum class MobileBackupMode(val wireValue: String, val label: String) {
    CURRENT("current", "Current backup"),
    ORIGIN("origin", "Original backup"),
    PRIVATE_ARCHIVE("private-archive", "Private archive with Recovery Points"),
}

data class MobileBackupSelection(val mode: MobileBackupMode, val includeRawHistory: Boolean) {
    fun requestFields(): Map<String, Any> = buildMap {
        put("mode", mode.wireValue)
        put("confirmed", true)
        // Older Studio versions only support the original full backup request.
        if (!includeRawHistory) put("includeRawHistory", false)
    }

    fun acceptsHistoryHeader(value: String?): Boolean = (value ?: "true") == includeRawHistory.toString()
}

/** Do not open the user's destination until the gateway verified the complete download. */
internal fun saveVerifiedMobileBackup(cache: File, download: (OutputStream) -> Unit, openDocument: () -> OutputStream) {
    val staged = File.createTempFile("omni-backup-", ".omni", cache)
    try {
        staged.outputStream().use(download)
        val expected = staged.length()
        if (expected <= 0) throw IOException("Studio did not send the full backup.")
        val copied = staged.inputStream().use { source -> openDocument().use { target -> source.copyTo(target, 256 * 1024) } }
        if (copied != expected) throw IOException("Android did not save the full backup.")
    } finally {
        staged.delete()
    }
}

data class MobileBrainSettings(val brainId: String, val configSha256: String, val onlineLearning: Boolean,
    val activeMode: Boolean, val bestWorkEnabled: Boolean, val bestWorkExplorationBranches: Int,
    val autoLoad: Boolean, val autoLoadRevision: Long)
enum class MobileBrainToggle(val wireName: String, val label: String) {
    BACKGROUND_LEARNING("onlineLearning", "Background learning"), ACTIVE_MODE("activeMode", "Active mode"),
    BEST_WORK("bestWorkEnabled", "Best Work"), AUTO_LOAD("autoLoad", "Auto-load");

    fun read(settings: MobileBrainSettings): Boolean = when (this) {
        BACKGROUND_LEARNING -> settings.onlineLearning
        ACTIVE_MODE -> settings.activeMode
        BEST_WORK -> settings.bestWorkEnabled
        AUTO_LOAD -> settings.autoLoad
    }
}
sealed interface MobileBrainSettingChange {
    data class Toggle(val option: MobileBrainToggle, val enabled: Boolean) : MobileBrainSettingChange
    data class Candidates(val count: Int) : MobileBrainSettingChange
}
data class MobileAcceleratorSettings(val configSha256: String, val allowAutomaticIncrease: Boolean, val devices: List<MobileAcceleratorDevice>,
    val regionalProjection: MobileRegionalProjectionSettings? = null)
data class MobileAcceleratorDevice(val id: String, val label: String, val kind: String, val backend: String,
    val totalBytes: Long?, val availableBytes: Long?, val unifiedMemory: Boolean?, val unavailableReason: String?,
    val allocation: MobileAcceleratorAllocation)
data class MobileAcceleratorAllocation(val deviceId: String, val enabled: Boolean, val mode: String,
    val percent: Double, val autoIncrease: Boolean)
data class MobileMergeResult(val operationId: String, val brainId: String, val state: String, val error: String?)
data class MobileMergeOperation(val operationId: String, val state: String, val name: String,
    val filesCopied: Long, val filesDiscovered: Long, val error: String?) {
    val running: Boolean get() = state in setOf("preparing", "copying", "assembling", "verifying")
}
enum class MobileEvolutionMode(val wireValue: String, val label: String) {
    NAP("nap", "Nap"), TRAIN("train", "Train from text"), REPLAY("replay", "Learn from retained replay"),
}
enum class MobileEvolutionAction(val wireValue: String, val label: String) {
    STOP("stop", "Stop run"), INSTALL("install", "Review & install"), ROLLBACK("rollback", "Roll back exact installation"),
}
data class MobileEvolutionRun(val runId: String, val candidateId: String, val activity: String, val state: String,
    val createdAt: String, val evaluationPassed: Boolean?, val actions: List<MobileEvolutionAction>, val revision: String) {
    val title: String get() = if (activity == "nap") "Nap" else "Evolution"
    val stateLabel: String get() = evolutionStateLabel(state)
}
sealed interface MobileEvolutionIntent {
    data class Start(val mode: MobileEvolutionMode, val objective: String = "", val text: String = "") : MobileEvolutionIntent
    data class Control(val action: MobileEvolutionAction, val run: MobileEvolutionRun) : MobileEvolutionIntent
}
private fun evolutionStateLabel(state: String): String = when (state) {
    "awaiting-review" -> "Awaiting review"
    "promoted" -> "Installed"
    "rolled-back" -> "Rolled back"
    else -> state.replaceFirstChar { it.uppercaseChar() }
}
data class MobileRecoveryPoint(val id: String, val label: String, val createdAt: String, val checksum: String)
data class MobileRecoveryPoints(val revision: Long, val points: List<MobileRecoveryPoint>)
data class MobileNativeFork(val id: String, val name: String, val state: String)
data class MobileNativeAgentJob(val id: String, val childId: String, val kind: String, val state: String,
    val updatedAt: String, val canStop: Boolean) {
    val label: String get() = if (kind == "merge") "Learned-state merge" else "Fork task"
}
data class MobileExternalHelper(val id: String, val channel: String, val state: String, val updatedAt: String, val canStop: Boolean) {
    val label: String get() = "${channel.replaceFirstChar { it.uppercaseChar() }} helper ${id.removePrefix("external-").take(8)}"
}
data class MobileAgentStatus(val brainId: String, val canMessage: Boolean, val native: List<MobileNativeFork>,
    val jobs: List<MobileNativeAgentJob>, val helpers: List<MobileExternalHelper>, val forkReview: MobileNativeForkReview?,
    val canReviewMerge: Boolean)
data class MobileNativeForkReview(val id: String, val expiresAt: String)
data class MobileNativeMergeReview(val id: String, val parentId: String, val childId: String, val sourceName: String,
    val targetName: String, val newConcepts: Long, val newIdeas: Long, val newSynapses: Long, val newEvidence: Long,
    val newFiles: Long, val retainedContextAdded: Long, val learnedMiniRoles: Long?, val conflicts: Long, val canApply: Boolean) {
    val scope: String get() = learnedMiniRoles?.let { "$it learned Mini roles." }
        ?: "$newConcepts concepts, $newIdeas ideas, $newSynapses synapses, $newEvidence evidence records, $newFiles files and $retainedContextAdded retained context tokens."
}
sealed interface MobileAgentIntent {
    data class CreateFork(val reviewId: String, val name: String) : MobileAgentIntent
    data class Message(val childId: String, val requestId: String, val text: String) : MobileAgentIntent
    data class StopMessage(val jobId: String) : MobileAgentIntent
    data class ConfirmMerge(val reviewId: String, val childId: String) : MobileAgentIntent
    data class StopMerge(val jobId: String) : MobileAgentIntent
    data class StopHelper(val helperId: String) : MobileAgentIntent
}

data class BestWorkBranch(val index: Int, val state: String, val text: String?)

data class MobileToolReview(val actionEventId: String, val reviewId: String, val toolId: String, val action: String,
    val argumentDetails: String, val advisory: String?)
data class MobileToolReviewReference(val actionEventId: String, val turnId: String)

data class MobileQuestionOption(val id: String, val label: String, val description: String?)
data class MobileQuestion(val id: String, val requestSha256: String, val prompt: String, val detail: String?, val mode: String,
    val options: List<MobileQuestionOption>, val minSelections: Int, val maxSelections: Int, val allowOther: Boolean,
    val reviewToken: String? = null, val explicitResponseRequired: Boolean = false)

data class MobileHostFolderReview(val reviewId: String, val pathSha256: String, val path: String)
data class MobileHostFolderEntry(val name: String, val path: String)
data class MobileHostFolderPage(val configSha256: String, val path: String, val parent: String?,
    val entries: List<MobileHostFolderEntry>, val nextOffset: Int?, val review: MobileHostFolderReview)

internal data class MobileBrainMapRowTarget(val view: String, val moduleId: String)

data class MobileBrainMapRecord(val id: String, val kind: String, val label: String, val detail: String, val moduleId: String? = null,
    val targetId: String? = null) {
    internal val storedRowTarget: MobileBrainMapRowTarget? get() = when (kind) {
        "module" -> MobileBrainMapRowTarget("connections", moduleId ?: id)
        "control-module" -> MobileBrainMapRowTarget("controls", moduleId ?: id)
        else -> null
    }
}
data class MobileBrainMapGraph(val kind: String?, val nodes: List<Node>, val edges: List<Edge>) {
    data class Node(val id: String, val label: String, val action: String?, val detail: String? = null,
        val fired: Boolean = false, val targetId: String? = null)
    data class Edge(val source: String, val target: String, val kind: String, val recordId: String?)
    val title: String get() = when (kind) {
        "cortex" -> "Saved connection graph"
        "synapses" -> "Saved synapse graph"
        "assembly" -> "Saved assembly graph"
        "aggregates" -> "Saved pathway graph"
        "activation-bands" -> "Saved activation bands"
        "combined" -> "Combined saved Brain Map"
        "live-router" -> "Live router graph"
        else -> "Saved region graph"
    }
}
data class MobileBrainMapPage(val regionId: String, val available: Boolean, val reason: String,
    val records: List<MobileBrainMapRecord>, val nextCursor: String?, val view: String? = null,
    val moduleId: String? = null, val row: Int? = null, val moduleRows: Int? = null, val ownerId: String? = null,
    val subjectId: String? = null, val graph: MobileBrainMapGraph? = null) {
    internal val storedRowView: String get() = if (view == "controls") "controls" else "connections"
}

internal data class MobileRouterActivityFrame(val sequence: Long, val observedAtUnix: Double, val firedChannels: List<Int>)
internal data class MobileRouterTransmission(val sequence: Long, val sourceChannel: Int, val targetChannel: Int,
    val classification: String, val contribution: Double)
internal data class MobileRouterContactWindow(val offset: Int, val count: Int, val total: Long, val hasPrevious: Boolean, val hasNext: Boolean)
internal data class MobileRouterTransmissions(val available: Boolean, val dropped: Long, val events: List<MobileRouterTransmission>,
    val window: MobileRouterContactWindow?)
internal data class MobileRouterActivityPage(val captureId: String?, val active: Boolean, val droppedFrames: Long,
    val channelStart: Int, val channelCount: Int, val reason: String?, val frames: List<MobileRouterActivityFrame>,
    val transmissions: MobileRouterTransmissions?)

data class MobileInstanceState(val phase: String, val revision: Long, val resident: Boolean,
    val minimumContextTokens: Long?, val canResume: Boolean, val status: String?, val reconnect: List<String>) {
    val operation: String?
        get() = when {
            !resident && phase in setOf("unloaded", "suspended", "error") -> "load"
            resident && phase == "loaded" -> "unload"
            else -> null
        }
}

data class BrainMessage(
    val id: String,
    val role: String,
    val content: String,
    val createdAt: String,
)

data class BrainMessagePage(val messages: List<BrainMessage>, val hasOlder: Boolean, val nextBeforeSequence: Long?)
data class ExperienceReceipt(val summary: String, val warningCount: Int)

class GatewayTurnException(message: String, val cancelled: Boolean = false) : java.io.IOException(message)

/** Correlation/termination only; unknown future event kinds remain forward compatible. */
internal class CompanionStreamGuard(private val brainId: String, private val turnId: String,
    private val allowResumePrefix: Boolean = false, private val attachmentIds: List<String> = emptyList()) {
    private var terminal = false
    private var lastSequence = -1L
    private var receivedPrefix = false
    private var receivedAttachmentBinding = false

    fun accept(envelope: JSONObject): Boolean {
        require(!terminal) { "Studio sent data after the terminal turn receipt." }
        when (envelope.optString("type")) {
            "stream" -> {
                val event = envelope.getJSONObject("event")
                require(event.optString("brainId") == brainId && event.optString("turnId") == turnId) { "Studio returned another brain or turn's stream." }
                val raw = event.get("sequence")
                require(raw is Number && raw.toDouble().isFinite() && raw.toDouble() >= 0 &&
                    raw.toDouble() <= 9_007_199_254_740_991.0 && raw.toDouble() == raw.toLong().toDouble()) { "Invalid stream sequence." }
                val sequence = raw.toLong()
                if (sequence <= lastSequence) return false
                lastSequence = sequence
            }
            "attachments-bound" -> {
                val ids = envelope.getJSONArray("attachmentIds")
                require(attachmentIds.isNotEmpty() && !receivedAttachmentBinding && lastSequence == -1L &&
                    envelope.optString("turnId") == turnId &&
                    (0 until ids.length()).map { ids.getString(it) } == attachmentIds) {
                    "Studio reported a different task file binding."
                }
                receivedAttachmentBinding = true
            }
            "resumed-prefix" -> {
                val reset = envelope.opt("reset")
                require(allowResumePrefix && lastSequence == -1L && envelope.optString("turnId") == turnId &&
                    envelope.opt("text") is String && reset is Boolean && reset != receivedPrefix) {
                    "Studio returned an invalid retained reply prefix."
                }
                receivedPrefix = true
            }
            "result", "error" -> {
                require(envelope.optString("turnId") == turnId) { "Studio returned an invalid terminal turn receipt." }
                // Validate the required terminal payload before any UI callback.
                if (envelope.optString("type") == "result") {
                    require(attachmentIds.isEmpty() || receivedAttachmentBinding) { "Studio did not confirm the task file binding." }
                    envelope.getJSONObject("brainMessage").getString("content")
                }
                else envelope.getString("error")
                terminal = true
            }
        }
        return true
    }

    fun finish() {
        if (!terminal) throw GatewayTurnException("The connection ended before Studio confirmed the turn. Review Studio before retrying; queued messages were kept.")
    }
}

sealed interface ChatFrame {
    data class Token(val delta: String) : ChatFrame
    data class AttachmentsBound(val ids: List<String>) : ChatFrame
    data class ResumedPrefix(val text: String, val reset: Boolean) : ChatFrame
    data class State(val state: String, val detail: String?) : ChatFrame
    data class Action(val label: String, val state: String, val toolEventId: String? = null) : ChatFrame
    data class InputAccepted(val humanMessageId: String) : ChatFrame
    data class ReplyCommitted(val content: String, val pendingActions: Int) : ChatFrame
    data class Phase(val label: String) : ChatFrame
    data class BestWork(val episodeId: String, val active: Boolean, val completed: Int, val total: Int,
        val branches: List<BestWorkBranch>?) : ChatFrame
    data class Preview(val label: String, val progress: Double?) : ChatFrame
    data class Result(val content: String, val generationEnd: String?) : ChatFrame
    data class Failure(val message: String, val cancelled: Boolean) : ChatFrame
}

class GatewayException(
    val status: Int,
    message: String,
) : Exception(message)

class OmniGatewayClient(
    endpoint: String,
    private val token: String? = null,
) {
    private val endpointIdentity = parseEndpoint(endpoint)
    val endpoint: String = endpointIdentity.endpoint
    private val certificateSha256: String? = endpointIdentity.certificateSha256
    private val activeChats = ConcurrentHashMap.newKeySet<HttpURLConnection>()
    private val activeSavedTurnReviews = ConcurrentHashMap.newKeySet<HttpURLConnection>()

    fun pair(code: String, deviceName: String): PairedSession {
        require(code.matches(Regex("^\\d{6}$"))) { "Enter the six-digit pairing code." }
        val body = JSONObject()
            .put("code", code)
            .put("deviceName", deviceName)
        val response = requestJson("/v1/pair", "POST", body, false)
        validatePairingResponse(response)
        val responseFingerprint = response.optString("certificateSha256")
            .lowercase()
            .takeIf { it.isNotBlank() }
        if (certificateSha256 != null && responseFingerprint != certificateSha256) {
            throw GatewayException(495, "Studio's pairing identity did not match the pinned TLS certificate.")
        }
        return PairedSession(
            endpoint = endpointIdentity.pairingAddress,
            token = response.getString("token"),
            deviceId = response.getJSONObject("device").getString("id"),
            certificateSha256 = responseFingerprint,
        )
    }

    internal fun checkVoicePairing() {
        requireSchema(requestJson("/v1/session", "GET", null, true, readTimeoutMs = 5_000))
    }

    fun listBrains(): List<BrainItem> {
        val response = requestJson("/v1/brains", "GET", null, true)
        requireSchema(response)
        val array = response.getJSONArray("brains")
        return buildList {
            for (index in 0 until array.length()) {
                val value = array.getJSONObject(index)
                add(
                    BrainItem(
                        id = value.getString("id"),
                        name = value.getString("name"),
                        readiness = value.getString("readiness"),
                        architectureLabel = value.optString("architectureLabel").takeIf { it.isNotBlank() },
                        architectureChoice = value.optString("architectureChoice").takeIf { it.isNotBlank() },
                    ),
                )
            }
        }
    }

    fun verifyProtocol() {
        val response = requestJson("/v1/health", "GET", null, false)
        validateProtocol(response)
        require(response.optBoolean("samePersistentBrain", false)) { "This address is not a compatible Studio companion gateway." }
    }

    fun listMessages(brainId: String): List<BrainMessage> = messagePage(brainId).messages

    fun messagePage(brainId: String, beforeSequence: Long? = null, limit: Int = 200): BrainMessagePage {
        require(limit in 1..200 && (beforeSequence == null || beforeSequence in 1..MAX_SAFE_CURSOR)) { "Invalid conversation page cursor." }
        val cursor = beforeSequence?.let { "&beforeSequence=$it" }.orEmpty()
        val response = requestJson(
            "/v1/brains/${encodePath(brainId)}/messages?limit=$limit$cursor",
            "GET",
            null,
            true,
        )
        requireSchema(response)
        val array = response.getJSONArray("messages")
        val messages = buildList {
            for (index in 0 until array.length()) {
                val value = array.getJSONObject(index)
                add(
                    BrainMessage(
                        id = value.getString("id"),
                        role = value.getString("role"),
                        content = value.getString("content"),
                        createdAt = value.getString("createdAt"),
                    ),
                )
            }
        }
        val hasOlder = response.optBoolean("hasOlder", false)
        val next = if (response.has("nextBeforeSequence") && !response.isNull("nextBeforeSequence")) response.getLong("nextBeforeSequence") else null
        require(!hasOlder || next != null && next in 1..MAX_SAFE_CURSOR && (beforeSequence == null || next < beforeSequence)) {
            "Studio returned a non-advancing conversation cursor. No history was replaced."
        }
        return BrainMessagePage(messages, hasOlder, next)
    }

    fun streamChat(
        brainId: String,
        input: String,
        turnId: String,
        attachmentIds: List<String> = emptyList(),
        replacesTurnId: String? = null,
        onFrame: (ChatFrame) -> Unit,
    ) {
        val body = JSONObject().put("input", input).put("turnId", turnId)
        if (attachmentIds.isNotEmpty()) body.put("attachmentIds", org.json.JSONArray(attachmentIds))
        if (replacesTurnId != null) body.put("replacesTurnId", replacesTurnId)
        streamTurn(brainId, turnId, "chat", body, onFrame, attachmentIds)
    }

    fun savedTurn(brainId: String): SavedTurnInspection {
        val response = requestJson("/v1/brains/${encodePath(brainId)}/resume", "GET", null, true)
        requireSchema(response)
        if (response.has("fileReview") || response.has("turnReview") || response.has("reconnectReview")) {
            val review = response.optJSONObject("fileReview") ?: response.optJSONObject("turnReview") ?: response.getJSONObject("reconnectReview")
            val id = review.getString("id")
            val count = review.opt("fileCount") as? Int
            require(response.has("resume") && response.isNull("resume") && (!response.has("fileReview") || count != null && count > 0) &&
                runCatching { java.util.UUID.fromString(id).toString() == id }.getOrDefault(false)) {
                "Studio returned an invalid saved-file review."
            }
            val page = review.getInt("page"); val pages = review.getInt("pageCount"); val digest = review.getString("pageSha256")
            require(page > 0 && pages >= page && Regex("^[a-f0-9]{64}$").matches(digest))
            return SavedTurnInspection.StudioReview(id, count, review.getString("disclosure"), page, pages, digest,
                if (response.has("reconnectReview")) "connection-review" else null)
        }
        val saved = response.optJSONObject("resume") ?: return SavedTurnInspection.None
        return SavedTurnInspection.Ready(SavedTurnResume(saved.getString("turnId"), saved.getString("checkpointId"),
            saved.optString("executionId").takeIf { it.isNotBlank() }))
    }

    fun requestSavedTurnStudioReview(brainId: String, review: SavedTurnInspection.StudioReview): Boolean {
        val route = if (review.isConnection) "connection-review" else if (review.fileCount == null) "review" else "file-review"
        val expected = if (review.isConnection) "reconnected" else "approved"
        val body = JSONObject().put("reviewId", review.id)
        review.pageSha256?.let { body.put("pageSha256", it).put("confirmed", true) }
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/resume/$route", "POST",
            body, true, readTimeoutMs = 125_000, activeRequests = activeSavedTurnReviews)
        requireSchema(reply)
        return when (reply.optString("status")) {
            expected -> true
            "declined" -> false
            "more" -> false
            else -> throw IOException("Studio did not confirm the saved-reply review.")
        }
    }

    fun disconnectSavedTurnReviews() { activeSavedTurnReviews.forEach { it.disconnect() } }

    fun resumeTurn(brainId: String, saved: SavedTurnResume, onFrame: (ChatFrame) -> Unit) {
        val body = JSONObject().put("turnId", saved.turnId).put("checkpointId", saved.checkpointId)
        saved.executionId?.let { body.put("executionId", it) }
        streamTurn(brainId, saved.turnId, "resume", body, onFrame)
    }

    private fun streamTurn(
        brainId: String,
        turnId: String,
        route: String,
        body: JSONObject,
        onFrame: (ChatFrame) -> Unit,
        attachmentIds: List<String> = emptyList(),
    ) {
        val connection = open(
            "/v1/brains/${encodePath(brainId)}/$route",
            "POST",
            true,
        )
        activeChats.add(connection)
        try {
            // Neural thought/learning has no five-minute response deadline.
            // Explicit Stop/Disconnect still owns the active connection.
            connection.readTimeout = 0
            connection.setRequestProperty("content-type", "application/json; charset=utf-8")
            connection.setRequestProperty("accept", "application/x-ndjson")
            connection.doOutput = true
            val bytes = body.toString().toByteArray(StandardCharsets.UTF_8)
            connection.setFixedLengthStreamingMode(bytes.size)
            connection.outputStream.use { it.write(bytes) }
            ensureSuccess(connection)
            val guard = CompanionStreamGuard(brainId, turnId, allowResumePrefix = route == "resume", attachmentIds = attachmentIds)
            var failure: ChatFrame.Failure? = null
            BufferedReader(InputStreamReader(connection.inputStream, StandardCharsets.UTF_8)).use { reader ->
                while (true) {
                    val line = reader.readLine() ?: break
                    if (line.isBlank()) continue
                    val envelope = JSONObject(line)
                    if (!guard.accept(envelope)) continue
                    val frame = parseChatFrame(envelope)
                    if (frame is ChatFrame.Failure) failure = frame
                    frame?.let(onFrame)
                }
            }
            guard.finish()
            failure?.let { throw GatewayTurnException(it.message, it.cancelled) }
        } finally {
            activeChats.remove(connection)
            connection.disconnect()
        }
    }

    fun disconnectActiveChat() {
        activeChats.toList().forEach { if (activeChats.remove(it)) it.disconnect() }
    }

    fun pause(brainId: String, turnId: String): Boolean =
        requestJson("/v1/brains/${encodePath(brainId)}/chat/${encodePath(turnId)}/pause", "POST", null, true)
            .optBoolean("requested")

    fun cancel(brainId: String, turnId: String): Int {
        val response = requestJson("/v1/brains/${encodePath(brainId)}/chat/${encodePath(turnId)}/cancel", "POST", JSONObject(), true)
        requireSchema(response)
        return response.getInt("cancelled").also { require(it >= 0) { "Invalid Stop request receipt." } }
    }

    fun steerBestWork(brainId: String, turnId: String, episodeId: String, branchIndex: Int?, text: String) {
        val body = JSONObject().put("episodeId", episodeId).put("text", text)
        branchIndex?.let { body.put("branchIndex", it) }
        val response = requestJson("/v1/brains/${encodePath(brainId)}/chat/${encodePath(turnId)}/steer-best-work", "POST", body, true)
        check(response.optBoolean("accepted")) { "Studio did not accept this direction." }
    }

    private fun toolReviewPath(brainId: String, turnId: String, actionId: String) =
        "/v1/brains/${encodePath(brainId)}/chat/${encodePath(turnId)}/tool-review/${encodePath(actionId)}"

    fun toolReview(brainId: String, turnId: String, actionId: String): MobileToolReview {
        val value = requestJson(toolReviewPath(brainId, turnId, actionId), "GET", null, true)
        check(value.getString("actionEventId") == actionId) { "Studio returned another tool review." }
        return MobileToolReview(actionId, value.getString("reviewId"), value.getString("toolId"), value.getString("action"),
            value.getString("argumentDetails"), value.optString("advisory").takeIf { it.isNotBlank() })
    }

    fun outstandingToolReviews(brainId: String): List<MobileToolReviewReference> {
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/tool-reviews", "GET", null, true)
        requireSchema(reply)
        val values = reply.getJSONArray("reviews")
        return (0 until values.length()).map { index ->
            val item = values.getJSONObject(index)
            MobileToolReviewReference(item.getString("actionEventId"), item.getString("turnId"))
        }
    }

    fun resolveToolReview(brainId: String, turnId: String, review: MobileToolReview, approve: Boolean): String {
        val body = JSONObject().put("reviewId", review.reviewId).put("choice", if (approve) "approve" else "decline")
        return requestJson(toolReviewPath(brainId, turnId, review.actionEventId), "POST", body, true).getString("state")
    }

    fun listQuestions(brainId: String): List<MobileQuestion> {
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/questions", "GET", null, true)
        requireSchema(reply)
        val questions = reply.getJSONArray("questions")
        return (0 until questions.length()).map { index ->
            val question = questions.getJSONObject(index)
            val options = question.getJSONArray("options")
            MobileQuestion(question.getString("id"), question.getString("requestSha256"), question.getString("prompt"),
                question.optString("detail").takeIf { it.isNotBlank() }, question.getString("mode"),
                (0 until options.length()).map { item ->
                    val option = options.getJSONObject(item)
                    MobileQuestionOption(option.getString("id"), option.getString("label"),
                        option.optString("description").takeIf { it.isNotBlank() })
                }, question.getInt("minSelections"), question.getInt("maxSelections"), question.getBoolean("allowOther"),
                question.optString("reviewToken").takeIf { it.isNotBlank() }, question.optBoolean("explicitResponseRequired"))
        }
    }

    fun brainMap(brainId: String, regionId: String? = null, cursor: String? = null, view: String? = null,
        moduleId: String? = null, row: Int? = null, ownerId: String? = null, subjectId: String? = null): MobileBrainMapPage {
        val query = listOfNotNull(regionId?.let { "regionId=${encodePath(it)}" }, cursor?.let { "cursor=${encodePath(it)}" },
            view?.let { "view=${encodePath(it)}" }, moduleId?.let { "moduleId=${encodePath(it)}" }, row?.let { "row=$it" },
            ownerId?.let { "ownerId=${encodePath(it)}" }, subjectId?.let { "subjectId=${encodePath(it)}" })
        val suffix = if (query.isEmpty()) "" else query.joinToString("&", prefix = "?")
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/map$suffix", "GET", null, true)
        requireSchema(reply)
        val confirmedOwner = reply.optString("ownerId").takeIf { it.isNotEmpty() }
        val confirmedSubject = reply.optString("subjectId").takeIf { it.isNotEmpty() }
        val confirmedView = reply.optString("view").takeIf { it.isNotEmpty() }
        val confirmedModule = reply.optString("moduleId").takeIf { it.isNotEmpty() }
        val confirmedRow = reply.optInt("row", -1).takeIf { it >= 0 }
        val fencedRow = subjectId != null && (view == "connections" || view == "controls")
        require((confirmedView ?: "topology") == (view ?: "topology") && confirmedOwner == ownerId && confirmedSubject == subjectId &&
            ((!fencedRow && view != "rows") || confirmedModule == moduleId) && (!fencedRow || confirmedRow == row)) {
            "Studio returned a different Brain Map selection."
        }
        val records = reply.getJSONArray("records")
        val graph = reply.optJSONObject("graph")?.let { map ->
            val nodes = map.getJSONArray("nodes")
            val edges = map.getJSONArray("edges")
            MobileBrainMapGraph(map.optString("kind").takeIf { it.isNotEmpty() },
                List(nodes.length()) { index ->
                    val node = nodes.getJSONObject(index)
                    MobileBrainMapGraph.Node(node.getString("id"), node.getString("label"), node.optString("action").takeIf { it.isNotEmpty() },
                        detail = node.optString("detail").takeIf { it.isNotEmpty() }, targetId = node.optString("targetId").takeIf { it.isNotEmpty() })
                },
                List(edges.length()) { index ->
                    val edge = edges.getJSONObject(index)
                    MobileBrainMapGraph.Edge(edge.getString("source"), edge.getString("target"), edge.getString("kind"),
                        edge.optString("recordId").takeIf { it.isNotEmpty() })
                })
        }
        return MobileBrainMapPage(reply.getString("regionId"), reply.getBoolean("available"), reply.getString("reason"),
            (0 until records.length()).map { index ->
                val item = records.getJSONObject(index)
                MobileBrainMapRecord(item.getString("id"), item.getString("kind"), item.getString("label"), item.getString("detail"),
                    item.optString("moduleId").takeIf { it.isNotEmpty() }, item.optString("targetId").takeIf { it.isNotEmpty() })
            }, if (reply.isNull("nextCursor")) null else reply.getString("nextCursor"),
            confirmedView, confirmedModule, confirmedRow,
            reply.optInt("moduleRows", -1).takeIf { it >= 0 }, confirmedOwner, confirmedSubject, graph)
    }

    private fun routerActivityPath(brainId: String, captureId: String?): String =
        "/v1/brains/${encodePath(brainId)}/map/activity" + (captureId?.let { "/${encodePath(it)}" } ?: "")

    internal fun readRouterActivity(brainId: String, captureId: String?, firstChannel: Int, channelCount: Int,
        contactOffset: Int?, contactPageSize: Int?, direction: String? = null): MobileRouterActivityPage {
        val starting = captureId == null
        val reply = requestJson(routerActivityPath(brainId, captureId), if (starting || direction != null) "POST" else "GET",
            if (starting) JSONObject().put("start", firstChannel).put("count", channelCount).apply {
                if (contactOffset != null) {
                    put("transmissions", true); put("contactOffset", contactOffset)
                    if (contactPageSize != null && contactPageSize != 16) put("contactPageSize", contactPageSize)
                }
            } else direction?.let { JSONObject().put("direction", it) }, authorized = true, readTimeoutMs = 8_000)
        requireSchema(reply)
        require(reply.getString("brainId") == brainId) { "Studio returned a different router activity owner." }
        val id = if (reply.isNull("captureId")) null else reply.getString("captureId")
        val active = reply.getBoolean("active")
        val available = reply.getBoolean("available")
        val start = reply.getInt("channelStart")
        val count = reply.getInt("channelCount")
        val dropped = reply.getLong("droppedFrames")
        val frames = reply.getJSONArray("frames")
        require((starting || id == captureId) && (id == null || runCatching { java.util.UUID.fromString(id).toString() == id }.getOrDefault(false)) &&
            (!active || (id != null && available && count in 1..channelCount && start == firstChannel)) &&
            count in 0..64 && start in 0..(Int.MAX_VALUE - count) &&
            dropped >= 0 && frames.length() <= 64) { "Studio returned an incompatible router activity page." }
        val projected = (0 until frames.length()).map { index ->
            val row = frames.getJSONObject(index)
            val sequence = row.getLong("sequence")
            val time = row.getDouble("observedAtUnix")
            val spikes = row.getJSONArray("spikes")
            require(available && sequence > 0 && time.isFinite() && time > 0 && time <= 8.64e12 && spikes.length() == count)
            val channels = (0 until count).mapNotNull { offset ->
                when (spikes.get(offset)) {
                    0 -> null
                    1 -> start + offset
                    else -> error("Studio returned an invalid recorded spike.")
                }
            }
            MobileRouterActivityFrame(sequence, time, channels)
        }
        val transmissions = reply.optJSONObject("transmissions")?.let { section ->
            val events = section.getJSONArray("events")
            val droppedRecords = section.getLong("droppedRecords")
            val observed = section.getBoolean("available")
            val window = section.optJSONObject("window")?.let { value ->
                val offset = value.getInt("offset")
                val size = value.getInt("count")
                val total = value.getLong("total")
                val previous = value.getBoolean("hasPrevious")
                require(observed && offset in 0..65535 && size in 0..(contactPageSize ?: 16) && total >= (offset + size).toLong() && previous == (offset > 0))
                MobileRouterContactWindow(offset, size, total, previous, value.getBoolean("hasNext"))
            }
            require(contactOffset != null && events.length() <= 24 && droppedRecords >= 0)
            MobileRouterTransmissions(observed, droppedRecords, (0 until events.length()).map { index ->
                val event = events.getJSONObject(index)
                val sequence = event.getLong("sequence")
                val time = event.getDouble("observedAtUnix")
                val from = event.getInt("sourceChannel")
                val to = event.getInt("targetChannel")
                val kind = event.getString("classification")
                val contribution = event.getDouble("effectiveContribution")
                require(sequence > 0 && time.isFinite() && time > 0 && time <= 8.64e12 &&
                    from in start until (start + count) && to in start until (start + count) && contribution.isFinite() &&
                    kind == (if (contribution > 0) "excitatory" else if (contribution < 0) "inhibitory" else "zero"))
                MobileRouterTransmission(sequence, from, to, kind, contribution)
            }, window)
        }
        require(!active || (contactOffset != null) == (transmissions != null))
        return MobileRouterActivityPage(id, active, dropped, start, count,
            if (reply.isNull("reason")) null else reply.getString("reason"), projected, transmissions)
    }

    internal fun stopRouterActivity(brainId: String, captureId: String) {
        requestJson(routerActivityPath(brainId, captureId), "DELETE", null, authorized = true, readTimeoutMs = 8_000)
    }

    fun recoveryPoints(brainId: String): MobileRecoveryPoints {
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/recovery-points", "GET", null, true)
        requireSchema(reply)
        val points = reply.getJSONArray("points")
        return MobileRecoveryPoints(reply.getLong("revision"), (0 until points.length()).map { index ->
            val point = points.getJSONObject(index)
            MobileRecoveryPoint(point.getString("id"), point.getString("label"), point.getString("createdAt"), point.getString("checksum"))
        })
    }

    fun createRecoveryPoint(brainId: String, label: String) {
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/recovery-points", "POST", JSONObject().put("label", label), true)
        requireSchema(reply)
        reply.getJSONObject("point")
    }

    fun restoreRecoveryPoint(brainId: String, point: MobileRecoveryPoint, revision: Long) {
        val body = JSONObject().put("checksum", point.checksum).put("revision", revision)
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/recovery-points/${encodePath(point.id)}/restore", "POST", body, true)
        requireSchema(reply)
        check(reply.getString("restored") == point.id) { "Studio did not confirm the Recovery Point restore." }
    }

    fun evolutionRuns(brainId: String): List<MobileEvolutionRun> {
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/evolution", "GET", null, true)
        requireSchema(reply)
        val runs = reply.getJSONArray("runs")
        check(reply.getString("brainId") == brainId && runs.length() <= 100) { "Studio returned a different or invalid Evolution list." }
        return (0 until runs.length()).map { index ->
            val run = runs.getJSONObject(index)
            val permitted = run.getJSONArray("actions")
            val actions = (0 until permitted.length()).mapNotNull { action ->
                MobileEvolutionAction.entries.firstOrNull { it.wireValue == permitted.getString(action) }
            }
            MobileEvolutionRun(run.getString("runId"), run.getString("candidateId"), run.getString("activity"),
                run.getString("state"), run.getString("createdAt"), if (run.isNull("evaluationPassed")) null else run.getBoolean("evaluationPassed"),
                actions, run.getString("revision"))
        }
    }

    fun evolveOnHost(brainId: String, intent: MobileEvolutionIntent): String {
        val body = JSONObject().put("confirmed", true)
        when (intent) {
            is MobileEvolutionIntent.Start -> {
                body.put("command", intent.mode.wireValue)
                if (intent.mode != MobileEvolutionMode.NAP) body.put("objective", intent.objective)
                if (intent.mode == MobileEvolutionMode.TRAIN) body.put("text", intent.text)
            }
            is MobileEvolutionIntent.Control -> body.put("command", intent.action.wireValue)
                .put("candidateId", intent.run.candidateId).put("revision", intent.run.revision)
        }
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/evolution", "POST", body, true)
        requireSchema(reply)
        val runId = reply.getString("runId")
        check(reply.getString("brainId") == brainId && runId.isNotBlank()) { "Studio did not confirm the exact Evolution operation." }
        return when (intent) {
            is MobileEvolutionIntent.Start -> "Run saved on Studio. Refresh to follow its outcome."
            is MobileEvolutionIntent.Control -> {
                check(runId == intent.run.runId && reply.getString("candidateId") == intent.run.candidateId) {
                    "Studio did not confirm the exact Evolution operation."
                }
                "${evolutionStateLabel(reply.getString("state"))} on Studio."
            }
        }
    }

    fun agentStatus(brainId: String): MobileAgentStatus =
        validatedAgentStatus(requestJson("/v1/brains/${encodePath(brainId)}/agents", "GET", null, true), brainId)

    fun reviewAgentMerge(brainId: String, childId: String): MobileNativeMergeReview {
        val mismatch = "Studio did not confirm an exact merge review for this fork."
        require(agentId.matches(childId) && childId != brainId) { mismatch }
        val body = JSONObject().put("command", "review-native-merge").put("confirmed", true).put("childId", childId)
        val result = requestJson("/v1/brains/${encodePath(brainId)}/agents", "POST", body, true)
        requireSchema(result)
        val review = result.getJSONObject("review")
        val id = review.getString("id")
        val conflicts = review.getLong("conflicts")
        val counts = listOf("newConcepts", "newIdeas", "newSynapses", "newEvidence", "newFiles", "fileBytes", "retainedContextAdded")
            .associateWith { review.getLong(it) }
        val learned = if (review.has("learnedMiniRoles")) review.getLong("learnedMiniRoles") else null
        val canApply = review.getBoolean("canApply")
        check(result.getString("brainId") == brainId && review.getString("parentId") == brainId &&
            review.getString("childId") == childId && agentId.matches(id) && review.getBoolean("sourceRetained") &&
            !review.getBoolean("weightsAveraged") && counts.values.all { it >= 0 } && conflicts >= 0 &&
            (learned ?: 0L) >= 0 && canApply == (conflicts == 0L && learned != 0L)) { mismatch }
        return MobileNativeMergeReview(id, brainId, childId, review.getString("sourceName"), review.getString("targetName"),
            counts.getValue("newConcepts"), counts.getValue("newIdeas"), counts.getValue("newSynapses"),
            counts.getValue("newEvidence"), counts.getValue("newFiles"), counts.getValue("retainedContextAdded"), learned, conflicts, canApply)
    }

    fun controlAgent(brainId: String, intent: MobileAgentIntent): String {
        val body = confirmedAgentRequest(intent)
        val result = requestJson("/v1/brains/${encodePath(brainId)}/agents", "POST", body, true)
        requireSchema(result)
        val mismatch = "Studio did not confirm the selected agent operation."
        check(result.getString("brainId") == brainId) { mismatch }
        return when (intent) {
            is MobileAgentIntent.CreateFork -> {
                val fork = result.getJSONObject("fork")
                val id = fork.getString("id")
                val name = fork.getString("name")
                check(id != brainId && agentId.matches(id) && fork.getString("parentId") == brainId && name == body.getString("name")) { mismatch }
                "Saved “$name” on Studio without loading it."
            }
            is MobileAgentIntent.Message -> {
                val job = result.getJSONObject("job")
                check(job.getString("childId") == intent.childId && job.getString("kind") == "message") { mismatch }
                "Fork task: ${job.getString("state")} on Studio."
            }
            is MobileAgentIntent.StopMessage -> {
                val job = result.getJSONObject("job")
                check(job.getString("id") == intent.jobId && job.getString("kind") == "message") { mismatch }
                val state = job.getString("state")
                if (state == "sending") "Stop requested. Refresh for the final task status." else "Fork task: $state on Studio."
            }
            is MobileAgentIntent.ConfirmMerge -> {
                val job = result.getJSONObject("job")
                check(job.getString("childId") == intent.childId && job.getString("kind") == "merge") { mismatch }
                "Learned-state merge: ${job.getString("state")} on Studio."
            }
            is MobileAgentIntent.StopMerge -> {
                val job = result.getJSONObject("job")
                check(job.getString("id") == intent.jobId && job.getString("kind") == "merge") { mismatch }
                val state = job.getString("state")
                if (state == "previewing") "Stop requested. Refresh for the final merge status." else "Learned-state merge: $state on Studio."
            }
            is MobileAgentIntent.StopHelper -> {
                val helper = result.getJSONObject("helper")
                check(helper.getString("id") == intent.helperId) { mismatch }
                "Helper: ${helper.getString("state")} on Studio."
            }
        }
    }

    fun instanceState(brainId: String, operation: String? = null, revision: Long? = null): MobileInstanceState {
        val body = if (operation == null || revision == null) null else JSONObject().put("operation", operation).put("revision", revision)
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/lifecycle", if (body == null) "GET" else "POST", body, true)
        requireSchema(reply)
        val reconnect = reply.getJSONArray("reconnect")
        return MobileInstanceState(reply.getString("phase"), reply.getLong("revision"), reply.getBoolean("learnedRuntimeResident"),
            reply.optLong("minimumContextTokens", -1).takeIf { it >= 0 }, reply.getBoolean("canResume"),
            reply.optString("status").takeIf { it.isNotBlank() }, (0 until reconnect.length()).map { index ->
                val item = reconnect.getJSONObject(index)
                "${item.getString("label")}: ${item.getString("reason")}"
            })
    }

    fun resourceSettings(brainId: String, reviewed: MobileResourceSettings? = null,
        mode: String? = null, percent: Int? = null, context: Long? = null, confirmedRamAutoIncrease: Boolean? = null): MobileResourceSettings {
        val body = if (reviewed == null || mode == null || percent == null || context == null) null
            else reviewed.updatePayload(mode, percent, context, confirmedRamAutoIncrease)
        val value = requestJson("/v1/brains/${encodePath(brainId)}/resources", if (body == null) "GET" else "POST", body, true)
        requireSchema(value)
        return MobileResourceSettings.parse(value, body?.opt("ramAutoIncrease") as? Boolean)
    }

    fun updateStorageSettings(brainId: String, reviewed: MobileResourceSettings, draft: MobileStorageBudget): MobileResourceSettings {
        val body = reviewed.confirmedStoragePayload(draft)
        val value = requestJson("/v1/brains/${encodePath(brainId)}/resources", "POST", body, true)
        requireSchema(value)
        return MobileResourceSettings.parse(value, expectedStorage = draft)
    }

    fun requestSpillDrives(brainId: String, reviewed: MobileResourceSettings, directories: List<MobileHostFolderReview>? = null): MobileResourceSettings {
        val body = reviewed.confirmedSpillDriveRequest()
        if (directories != null) {
            require(directories.isNotEmpty()) { "Select at least one host folder." }
            body.put("spillDirectories", org.json.JSONArray(directories.map {
                JSONObject().put("reviewId", it.reviewId).put("pathSha256", it.pathSha256)
            }))
        }
        val value = requestJson("/v1/brains/${encodePath(brainId)}/resources", "POST", body, true)
        requireSchema(value)
        return MobileResourceSettings.parse(value)
    }

    fun hostSpillDirectories(brainId: String, path: String? = null, offset: Int? = null): MobileHostFolderPage {
        val query = listOfNotNull(path?.let { "path=${encodePath(it)}" }, offset?.let { "offset=$it" }).joinToString("&")
        val value = requestJson("/v1/brains/${encodePath(brainId)}/resources/spill-directories?$query", "GET", null, true)
        requireSchema(value)
        require(value.getString("brainId") == brainId) { "The host folder review changed brains." }
        val selected = value.getString("path")
        val source = value.getJSONObject("review")
        val rows = value.getJSONArray("entries")
        val sha = source.getString("pathSha256")
        require(sha.matches(Regex("^[a-f0-9]{64}$"))) { "The host folder source review is missing." }
        return MobileHostFolderPage(value.getString("configSha256"), selected,
            value.optString("parent").takeIf { it.isNotEmpty() }, (0 until rows.length()).map {
                val row = rows.getJSONObject(it); MobileHostFolderEntry(row.getString("name"), row.getString("path"))
            }, value.optInt("nextOffset", -1).takeIf { it >= 0 }, MobileHostFolderReview(source.getString("id"), sha, selected))
    }

    fun acceleratorSettings(brainId: String, reviewed: MobileAcceleratorSettings?, allocation: MobileAcceleratorAllocation?,
        regionalProjection: MobileRegionalProjectionUpdate? = null): MobileAcceleratorSettings {
        require(allocation == null || regionalProjection == null) { "Review one accelerator change at a time." }
        val body = when {
            allocation != null -> confirmedAcceleratorUpdate(requireNotNull(reviewed), allocation)
            regionalProjection != null -> confirmedRegionalProjectionUpdate(requireNotNull(reviewed), regionalProjection)
            else -> null
        }
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/accelerators", if (body == null) "GET" else "POST", body, true)
        val result = validatedAcceleratorSettings(reply, regionalProjection)
        require(allocation == null || result.devices.any { it.allocation == allocation }) {
            "Studio did not confirm the exact allocation. Refresh to review saved settings."
        }
        return result
    }

    private fun accessPath(brainId: String) = "/v1/brains/${encodePath(brainId)}/access"

    internal fun inspectAccess(brainId: String): MobileAccessSnapshot =
        MobileAccessSnapshot.parse(brainId, requestJson(accessPath(brainId), "GET", null, true, readTimeoutMs = 15_000))

    internal fun inspectPluginAccess(brainId: String, pluginId: String): MobilePluginAccess =
        MobilePluginAccess.parse(brainId, pluginId, requestJson(accessPath(brainId) + "/plugins/${encodePath(pluginId)}", "GET",
            null, true, readTimeoutMs = 15_000))

    internal fun requestAccessChange(brainId: String, command: JSONObject): Boolean {
        val result = requestJson(accessPath(brainId), "POST", command, true, readTimeoutMs = 60_000)
        result.requireAccessOwner(brainId)
        return when (result.optString("state")) {
            "applied" -> true
            "declined" -> false
            else -> throw IllegalArgumentException("Studio returned an invalid access acknowledgement.")
        }
    }

    internal fun prepareAccessChange(brainId: String, command: JSONObject): JSONObject {
        val result = requestJson(accessPath(brainId), "POST", command, true, readTimeoutMs = 60_000)
        result.requireAccessOwner(brainId)
        require(result.optString("state") in listOf("applied", "declined", "review-required", "inspected")) { "Invalid access review response." }
        if (result.optString("state") == "review-required") {
            val page = result.getJSONObject("review")
            require(page.getString("id").isNotEmpty() && Regex("^[a-f0-9]{64}$").matches(page.getString("pageSha256")) &&
                page.getInt("page") in 1..page.getInt("pageCount") && page.getString("scope") in listOf("brain", "installation"))
            page.getString("detail")
        }
        return result
    }

    internal fun advancedSettings(brainId: String): JSONObject {
        val result = requestJson(accessPath(brainId) + "/settings", "GET", null, true)
        result.requireAccessOwner(brainId)
        val operations = result.getJSONObject("catalog").getJSONArray("operations")
        for (index in 0 until operations.length()) {
            val row = operations.getJSONObject(index)
            require(row.getString("id").isNotEmpty())
            row.getString("label"); row.getString("scope"); row.getBoolean("mutates"); row.getJSONObject("inputSchema")
        }
        return result
    }

    internal fun authenticationStatus(brainId: String, authenticationId: String): JSONObject {
        val result = requestJson(accessPath(brainId) + "/auth/${encodePath(authenticationId)}", "GET", null, true)
        result.requireAccessOwner(brainId)
        return result
    }

    internal fun pluginSource(brainId: String, pluginId: String, contentSha256: String): String {
        require(Regex("^[a-f0-9]{64}$").matches(contentSha256))
        val result = requestJson(accessPath(brainId) + "/plugins/${encodePath(pluginId)}/source?contentSha256=$contentSha256", "GET", null, true)
        result.requireAccessOwner(brainId)
        require(result.optString("contentSha256") == contentSha256)
        return result.getString("source")
    }

    fun brainSettings(brainId: String, reviewed: MobileBrainSettings? = null, change: MobileBrainSettingChange? = null): MobileBrainSettings {
        val body = change?.let { confirmedBrainSettingChange(brainId, requireNotNull(reviewed), it) }
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/settings", if (body == null) "GET" else "POST", body, true)
        val result = validatedBrainSettings(brainId, reply)
        val confirmed = when (change) {
            null -> true
            is MobileBrainSettingChange.Toggle -> change.option.read(result) == change.enabled &&
                (change.option != MobileBrainToggle.AUTO_LOAD || result.autoLoadRevision == requireNotNull(reviewed).autoLoadRevision + 1L)
            is MobileBrainSettingChange.Candidates -> result.bestWorkExplorationBranches == change.count
        }
        require(confirmed) { "Studio did not confirm the exact setting. Review it again." }
        return result
    }

    fun generatedMedia(brainId: String, cursor: String? = null): MobileGeneratedMediaPage {
        val query = cursor?.let { "?cursor=${encodePath(it)}" } ?: ""
        return validatedGeneratedMedia(brainId, cursor, requestJson("/v1/brains/${encodePath(brainId)}/generated-media$query", "GET", null, true))
    }

    /** Only creates a private staging file; the UI never receives a partial or mislabeled file. */
    fun downloadGeneratedMedia(brainId: String, artifact: MobileGeneratedArtifact, directory: File): File {
        require(artifact.canDownload) { "This file cannot be downloaded to this companion." }
        val id = requireNotNull(artifact.playbackId)
        val connection = open("/v1/brains/${encodePath(brainId)}/generated-media/${encodePath(id)}", "GET", true)
        var staging: File? = null
        try {
            connection.setRequestProperty("accept", artifact.mimeType)
            ensureSuccess(connection)
            if (connection.responseCode != 200 || connection.contentType?.substringBefore(';')?.trim() != artifact.mimeType ||
                connection.getHeaderFieldLong("content-length", -1) != artifact.bytes)
                throw IOException("Studio did not send the full reviewed file type and length.")
            if (!directory.isDirectory && !directory.mkdirs()) throw IOException("Android could not stage the saved file.")
            val file = File.createTempFile("omni-gallery-", ".${requireNotNull(artifact.suffix)}", directory)
            staging = file
            connection.inputStream.buffered().use { source ->
                val header = ByteArray(minOf(256L, artifact.bytes).toInt())
                java.io.DataInputStream(source).readFully(header)
                if (!MobileGeneratedArtifact.matchesType(header, artifact.mimeType))
                    throw IOException("The downloaded file did not match its reviewed media type.")
                file.outputStream().buffered(256 * 1024).use { target ->
                    target.write(header)
                    var remaining = artifact.bytes - header.size
                    val buffer = ByteArray(256 * 1024)
                    while (remaining > 0) {
                        val read = source.read(buffer, 0, minOf(remaining, buffer.size.toLong()).toInt())
                        if (read < 0) throw IOException("Studio did not send the full reviewed file.")
                        target.write(buffer, 0, read)
                        remaining -= read
                    }
                    if (source.read() != -1) throw IOException("The download exceeded its reviewed length.")
                }
            }
            if (file.length() != artifact.bytes) throw IOException("Android did not stage the full reviewed file.")
            staging = null
            return file
        } finally { connection.disconnect(); staging?.delete() }
    }

    fun answerQuestion(brainId: String, question: MobileQuestion, optionIds: List<String>, text: String?) {
        val answer = if (text != null) JSONObject().put("text", text)
            else JSONObject().put("optionIds", org.json.JSONArray(optionIds))
        val body = JSONObject().put("requestSha256", question.requestSha256).put("response", answer)
        question.reviewToken?.let { body.put("reviewToken", it) }
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/questions/${encodePath(question.id)}/respond", "POST", body, true)
        requireSchema(reply)
        check(reply.optString("questionId") == question.id && reply.optString("status") == "answered") {
            "Studio did not confirm this answer."
        }
    }

    fun uploadExperience(
        brainId: String?,
        fileName: String,
        mimeType: String,
        declaredBytes: Long?,
        input: InputStream,
        taskOnly: Boolean = false,
        buildMaterial: Boolean = false,
        onProgress: (writtenBytes: Long, totalBytes: Long?) -> Unit,
    ): JSONObject {
        val connection = open(
            if (brainId == null) (if (buildMaterial) "/v1/build-material" else "/v1/brain-import")
            else "/v1/brains/${encodePath(brainId)}/${if (taskOnly) "attachments" else "experience"}",
            "POST",
            true,
        )
        try {
            connection.setRequestProperty("content-type", mimeType.ifBlank { "application/octet-stream" })
            connection.setRequestProperty(
                "x-omni-filename",
                encodePath(fileName),
            )
            connection.setRequestProperty("accept", "application/json")
            if (brainId == null && !buildMaterial) connection.setRequestProperty("x-omni-confirm-import", "yes")
            connection.doOutput = true
            if (declaredBytes != null && declaredBytes >= 0) {
                connection.setFixedLengthStreamingMode(declaredBytes)
            } else {
                connection.setChunkedStreamingMode(256 * 1024)
            }
            BufferedInputStream(input, 256 * 1024).use { source ->
                connection.outputStream.buffered(256 * 1024).use { target ->
                    val buffer = ByteArray(256 * 1024)
                    var written = 0L
                    while (true) {
                        val count = source.read(buffer)
                        if (count < 0) break
                        target.write(buffer, 0, count)
                        written += count
                        onProgress(written, declaredBytes)
                    }
                }
            }
            return readJsonResponse(connection)
        } finally {
            connection.disconnect()
        }
    }

    fun importBackup(fileName: String, declaredBytes: Long?, input: InputStream): String {
        val value = uploadExperience(null, fileName, "application/octet-stream", declaredBytes, input) { _, _ -> }
        requireSchema(value)
        require(value.getString("brainId").isNotBlank()) { "Studio did not confirm the import." }
        return value.getString("name")
    }

    fun exportBackup(brainId: String, selection: MobileBackupSelection, output: OutputStream) {
        val connection = open("/v1/brains/${encodePath(brainId)}/export", "POST", true)
        try {
            connection.readTimeout = 0
            val payload = JSONObject(selection.requestFields()).toString().toByteArray(StandardCharsets.UTF_8)
            connection.setRequestProperty("content-type", "application/json")
            connection.setRequestProperty("accept", "application/octet-stream")
            connection.doOutput = true
            connection.setFixedLengthStreamingMode(payload.size)
            connection.outputStream.use { it.write(payload) }
            ensureSuccess(connection)
            require(selection.acceptsHistoryHeader(connection.getHeaderField("x-omni-include-raw-history"))) {
                "Studio did not confirm the selected history option. Update Studio and try again."
            }
            val expected = connection.getHeaderFieldLong("content-length", -1)
            require(expected > 0) { "Studio did not declare a complete backup." }
            val written = connection.inputStream.use { source -> source.copyTo(output, 256 * 1024) }
            output.flush()
            require(written == expected) { "Studio did not send the full backup." }
        } finally { connection.disconnect() }
    }

    fun stageBuildMaterial(fileName: String, declaredBytes: Long?, input: InputStream): MobileBuildMaterial {
        val value = uploadExperience(null, fileName, "application/octet-stream", declaredBytes, input, buildMaterial = true) { _, _ -> }
        requireSchema(value)
        val item = value.getJSONObject("selection")
        return MobileBuildMaterial(item.getString("id"), item.getString("name"), item.getLong("bytes"))
    }

    fun listBuildMaterials(): List<MobileBuildMaterial> {
        val reply = requestJson("/v1/build-material", "GET", null, true)
        requireSchema(reply)
        val selections = reply.getJSONArray("selections")
        return (0 until selections.length()).map { index ->
            val item = selections.getJSONObject(index)
            MobileBuildMaterial(item.getString("id"), item.getString("name"), item.getLong("bytes"))
        }
    }

    fun removeBuildMaterial(id: String) {
        val result = requestJson("/v1/build-material/${encodePath(id)}", "DELETE", null, true)
        check(result.optBoolean("removed")) { "Studio did not remove the selected Build file." }
    }

    fun buildOnHost(name: String, architecture: String, miniBpw: String?, personalized: Boolean, selections: List<String>): String {
        val body = JSONObject().put("name", name).put("architecture", architecture).put("personalized", personalized).put("confirmed", true)
        if (miniBpw != null) body.put("miniBpw", miniBpw)
        if (selections.isNotEmpty()) body.put("selectionIds", org.json.JSONArray(selections))
        val connection = open("/v1/build", "POST", true)
        try {
            connection.readTimeout = 0
            val payload = body.toString().toByteArray(StandardCharsets.UTF_8)
            connection.setRequestProperty("content-type", "application/json")
            connection.doOutput = true
            connection.setFixedLengthStreamingMode(payload.size)
            connection.outputStream.use { it.write(payload) }
            val reply = readJsonResponse(connection)
            requireSchema(reply)
            require(reply.getString("brainId").isNotBlank()) { "Studio did not confirm Build readiness." }
            return reply.getString("name")
        } finally { connection.disconnect() }
    }

    fun mergeOnHost(name: String, parentIds: List<String>): MobileMergeResult {
        val body = JSONObject().put("name", name).put("parentIds", org.json.JSONArray(parentIds)).put("confirmed", true)
        val connection = open("/v1/merge", "POST", true)
        try {
            connection.readTimeout = 0
            val payload = body.toString().toByteArray(StandardCharsets.UTF_8)
            connection.setRequestProperty("content-type", "application/json")
            connection.doOutput = true
            connection.setFixedLengthStreamingMode(payload.size)
            connection.outputStream.use { it.write(payload) }
            val reply = readJsonResponse(connection)
            requireSchema(reply)
            return MobileMergeResult(reply.getString("operationId"), reply.getString("brainId"), reply.getString("state"),
                reply.optString("error").takeIf { it.isNotBlank() })
        } finally { connection.disconnect() }
    }

    private fun mergeOperation(value: JSONObject): MobileMergeOperation =
        MobileMergeOperation(value.getString("operationId"), value.getString("state"), value.getString("name"),
            value.getLong("filesCopied"), value.getLong("filesDiscovered"), value.optString("error").takeIf { it.isNotBlank() })

    fun mergeOperations(): List<MobileMergeOperation> {
        val reply = requestJson("/v1/merge-operations", "GET", null, true)
        requireSchema(reply)
        val operations = reply.getJSONArray("operations")
        return (0 until operations.length()).map { index -> mergeOperation(operations.getJSONObject(index)) }
    }

    fun controlMerge(id: String, command: String): MobileMergeOperation {
        val connection = open("/v1/merge-operations/${encodePath(id)}", "POST", true)
        try {
            connection.readTimeout = 0
            val body = JSONObject().put("command", command).put("confirmed", true).toString().toByteArray(StandardCharsets.UTF_8)
            connection.setRequestProperty("content-type", "application/json")
            connection.doOutput = true
            connection.setFixedLengthStreamingMode(body.size)
            connection.outputStream.use { it.write(body) }
            val reply = readJsonResponse(connection)
            requireSchema(reply)
            val operation = mergeOperation(reply)
            check(operation.operationId == id) { "Studio returned a different Merge operation." }
            return operation
        } finally { connection.disconnect() }
    }

    fun taskFileReceipt(value: JSONObject): MobileTaskFile {
        requireSchema(value)
        val file = value.getJSONObject("attachment")
        return MobileTaskFile(file.getString("id"), file.getString("displayName"), file.getLong("bytes"), file.getString("sha256"))
    }

    fun removeTaskFile(brainId: String, fileId: String) {
        val reply = requestJson("/v1/brains/${encodePath(brainId)}/attachments/${encodePath(fileId)}", "DELETE", null, true)
        check(reply.optBoolean("removed")) { "Studio did not remove the staged file." }
    }

    internal fun openLiveObservation(brainId: String, source: LiveObservationSource): MobileLiveLease {
        val body = JSONObject().put("source", source.wire).put("confirmed", true)
        when (source) {
            LiveObservationSource.MICROPHONE -> body.put("sampleRate", LiveObservationSource.SAMPLE_RATE)
            LiveObservationSource.CAMERA, LiveObservationSource.SCREEN -> body.put("width", LiveObservationSource.WIDTH)
                .put("height", LiveObservationSource.HEIGHT).put("fps", 1)
        }
        val reply = requestJson(livePath(brainId), "POST", body, true, readTimeoutMs = 24_000)
        val id = reply.opt("sessionId") as? String
        val budget = (reply.opt("maxPacketBytes") as? Number)?.toDouble() ?: 0.0
        val width = (reply.opt("width") as? Number)?.toInt() ?: 0
        val height = (reply.opt("height") as? Number)?.toInt() ?: 0
        require(reply.opt("schemaVersion") == 1 && reply.opt("brainId") == brainId &&
            id != null && id.matches(Regex("^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")) &&
            reply.opt("source") == source.wire && reply.opt("retention") == "working" &&
            budget <= 9_007_199_254_740_991.0 && budget % 1.0 == 0.0 &&
            (if (source == LiveObservationSource.MICROPHONE) {
                reply.opt("sampleRate") == LiveObservationSource.SAMPLE_RATE && budget >= 4
            } else {
                width in 1..LiveObservationSource.WIDTH && height in 1..LiveObservationSource.HEIGHT &&
                    reply.opt("width") == width && reply.opt("height") == height && reply.opt("fps") == 1 && budget >= 24
            })) { "Studio did not confirm the requested working-memory observation." }
        return MobileLiveLease(brainId, id, source, budget.coerceAtMost(Int.MAX_VALUE.toDouble()).toInt(), width, height)
    }

    internal fun pushLiveObservation(lease: MobileLiveLease, packet: ByteArray, gate: LiveFrameGate): Boolean {
        require(packet.isNotEmpty() && packet.size <= lease.maxPacketBytes &&
            (lease.source != LiveObservationSource.MICROPHONE || (packet.size % 4 == 0 &&
                packet.size <= LiveObservationSource.SAMPLE_RATE * 2))) { "The live frame exceeded Studio's capture limits." }
        if (gate.isClosed) return false
        val connection = open("${livePath(lease.brainId, lease.sessionId)}/frames", "POST", true)
        try {
            connection.readTimeout = 12_000
            connection.setRequestProperty("accept", "application/json")
            connection.setRequestProperty("content-type", lease.source.mimeType)
            connection.doOutput = true
            connection.setFixedLengthStreamingMode(packet.size)
            if (gate.isClosed) return false
            connection.outputStream.use { if (!gate.isClosed) it.write(packet) }
            if (gate.isClosed) return false
            val reply = readJsonResponse(connection)
            require(reply.opt("schemaVersion") == 1 && reply.opt("accepted") is Boolean) { "Studio returned an incompatible live-frame receipt." }
            return reply.getBoolean("accepted")
        } finally {
            connection.disconnect()
        }
    }

    internal fun closeLiveObservation(lease: MobileLiveLease) {
        try {
            val reply = requestJson(livePath(lease.brainId, lease.sessionId), "DELETE", null, true, readTimeoutMs = 12_000)
            require(reply.opt("schemaVersion") == 1 && reply.opt("state") in setOf("stopped", "cancelled")) {
                "Studio did not confirm that observation ended."
            }
        } catch (error: GatewayException) {
            if (error.status != 404) throw error
        }
    }

    private fun livePath(brainId: String, sessionId: String? = null): String =
        "/v1/brains/${encodePath(brainId)}/live-observation" + (sessionId?.let { "/${encodePath(it)}" } ?: "")

    private fun requestJson(
        path: String,
        method: String,
        body: JSONObject?,
        authorized: Boolean,
        readTimeoutMs: Int? = null,
        activeRequests: MutableSet<HttpURLConnection>? = null,
    ): JSONObject {
        val connection = open(path, method, authorized)
        activeRequests?.add(connection)
        try {
            if (readTimeoutMs != null) connection.readTimeout = readTimeoutMs
            connection.setRequestProperty("accept", "application/json")
            if (body != null) {
                connection.setRequestProperty("content-type", "application/json; charset=utf-8")
                connection.doOutput = true
                val bytes = body.toString().toByteArray(StandardCharsets.UTF_8)
                connection.setFixedLengthStreamingMode(bytes.size)
                connection.outputStream.use { it.write(bytes) }
            }
            return readJsonResponse(connection)
        } finally {
            activeRequests?.remove(connection)
            connection.disconnect()
        }
    }

    private fun open(path: String, method: String, authorized: Boolean): HttpURLConnection {
        val connection = URL("$endpoint$path").openConnection() as HttpURLConnection
        if (connection is HttpsURLConnection) configurePinnedTls(connection)
        connection.requestMethod = method
        connection.connectTimeout = 12_000
        connection.readTimeout = 5 * 60_000
        connection.useCaches = false
        connection.instanceFollowRedirects = false
        connection.setRequestProperty("user-agent", "OmniAGI-Android/${BuildConfig.VERSION_NAME}")
        if (authorized) {
            val currentToken = token ?: throw IllegalStateException("This phone is not paired.")
            connection.setRequestProperty("authorization", "Bearer $currentToken")
        }
        return connection
    }

    private fun readJsonResponse(connection: HttpURLConnection): JSONObject {
        val stream = if (connection.responseCode in 200..299) {
            connection.inputStream
        } else {
            connection.errorStream
        }
        val body = stream?.bufferedReader(StandardCharsets.UTF_8)?.use { it.readText() }.orEmpty()
        if (connection.responseCode !in 200..299) {
            val message = runCatching { JSONObject(body).optString("error") }
                .getOrNull()
                ?.takeIf { it.isNotBlank() }
                ?: "Gateway request failed (${connection.responseCode})."
            throw GatewayException(connection.responseCode, message)
        }
        return if (body.isBlank()) JSONObject() else JSONObject(body)
    }

    private fun ensureSuccess(connection: HttpURLConnection) {
        if (connection.responseCode in 200..299) return
        val body = connection.errorStream?.bufferedReader(StandardCharsets.UTF_8)?.use { it.readText() }
        val message = runCatching { JSONObject(body.orEmpty()).optString("error") }
            .getOrNull()
            ?.takeIf { it.isNotBlank() }
            ?: "Gateway request failed (${connection.responseCode})."
        throw GatewayException(connection.responseCode, message)
    }

    companion object {
        private const val MAX_SAFE_CURSOR = 9_007_199_254_740_991L
        private val agentId = Regex("[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

        internal fun validatedAgentStatus(value: JSONObject, brainId: String): MobileAgentStatus {
            requireSchema(value)
            val message = "Studio returned a different or invalid agent list."
            require(value.getString("brainId") == brainId) { message }
            val native = value.getJSONArray("native")
            val children = mutableSetOf<String>()
            val forks = (0 until native.length()).map { index ->
                val row = native.getJSONObject(index)
                val id = row.getString("id")
                require(id != brainId && agentId.matches(id) && children.add(id)) { message }
                MobileNativeFork(id, row.getString("name"), row.getString("state"))
            }
            val jobs = value.getJSONArray("jobs")
            val helpers = value.getJSONArray("helpers")
            require(jobs.length() <= 100 && helpers.length() <= 100) { message }
            val jobIds = mutableSetOf<String>()
            val latest = (0 until jobs.length()).map { index ->
                val row = jobs.getJSONObject(index)
                val id = row.getString("id")
                val childId = row.getString("childId")
                val kind = row.getString("kind")
                val state = row.getString("state")
                val canStop = row.getBoolean("canStop")
                require(agentId.matches(id) && jobIds.add(id) && childId in children &&
                    (kind == "message" || kind == "merge" && (!canStop || state == "queued" || state == "previewing"))) { message }
                MobileNativeAgentJob(id, childId, kind, state, row.getString("updatedAt"), canStop)
            }
            val helperIds = mutableSetOf<String>()
            val external = (0 until helpers.length()).map { index ->
                val row = helpers.getJSONObject(index)
                val id = row.getString("id")
                val channel = row.getString("channel")
                require(agentId.matches(id) && helperIds.add(id) && channel in listOf("assistant", "reviewer")) { message }
                MobileExternalHelper(id, channel, row.getString("state"), row.getString("updatedAt"), row.getBoolean("canStop"))
            }
            val canMessage = value.getBoolean("canMessage")
            val forkReview = value.optJSONObject("forkReview")?.let { row ->
                val id = row.getString("id")
                val expiration = row.getString("expiresAt")
                require(canMessage && agentId.matches(id) && expiration.isNotBlank()) { message }
                MobileNativeForkReview(id, expiration)
            }
            return MobileAgentStatus(brainId, canMessage, forks, latest, external, forkReview, value.optBoolean("canReviewMerge", false))
        }

        internal fun confirmedAgentRequest(intent: MobileAgentIntent): JSONObject {
            val body = JSONObject().put("confirmed", true)
            val invalid = "Choose the exact agent and enter a nonempty message of up to 4096 UTF-8 bytes when needed."
            return when (intent) {
                is MobileAgentIntent.CreateFork -> {
                    val name = intent.name.trim()
                    require(agentId.matches(intent.reviewId) && name.isNotBlank() && intent.name.length <= 120 &&
                        intent.name.none { it.code < 32 || it.code == 127 }) {
                        "Refresh agent status and enter a fork name of up to 120 characters."
                    }
                    body.put("command", "create-native-fork").put("reviewId", intent.reviewId).put("name", name)
                }
                is MobileAgentIntent.Message -> {
                    val text = intent.text.trim()
                    require(agentId.matches(intent.childId) && agentId.matches(intent.requestId) && text.isNotEmpty() &&
                        '\u0000' !in text && text.encodeToByteArray().size <= 4096) { invalid }
                    body.put("command", "message-native").put("childId", intent.childId).put("requestId", intent.requestId).put("text", text)
                }
                is MobileAgentIntent.StopMessage -> {
                    require(agentId.matches(intent.jobId)) { invalid }
                    body.put("command", "stop-native-message").put("jobId", intent.jobId)
                }
                is MobileAgentIntent.ConfirmMerge -> {
                    require(agentId.matches(intent.childId) && agentId.matches(intent.reviewId)) { invalid }
                    body.put("command", "confirm-native-merge").put("reviewId", intent.reviewId).put("childId", intent.childId)
                }
                is MobileAgentIntent.StopMerge -> {
                    require(agentId.matches(intent.jobId)) { invalid }
                    body.put("command", "stop-native-merge").put("jobId", intent.jobId)
                }
                is MobileAgentIntent.StopHelper -> {
                    require(agentId.matches(intent.helperId)) { invalid }
                    body.put("command", "stop-helper").put("helperId", intent.helperId)
                }
            }
        }

        internal fun requireSchema(value: JSONObject) {
            require(value.optInt("schemaVersion", -1) == 1) { "This Studio response is incompatible. Update Studio and the companion together." }
        }

        internal fun validatedBrainSettings(brainId: String, value: JSONObject): MobileBrainSettings {
            requireSchema(value)
            val config = value.getString("configSha256")
            val revision = value.get("autoLoadRevision")
            val candidates = value.get("bestWorkExplorationBranches")
            require(value.get("brainId") == brainId && config.matches(Regex("^[a-f0-9]{64}$")) &&
                revision is Number && revision.toLong() in 0L..MAX_SAFE_CURSOR && revision.toDouble() == revision.toLong().toDouble() &&
                candidates is Number && candidates.toInt() in 1..16 && candidates.toDouble() == candidates.toInt().toDouble()) {
                "Studio returned incompatible brain settings."
            }
            fun flag(key: String) = value.get(key) as? Boolean ?: throw IllegalArgumentException("Invalid brain setting from Studio.")
            return MobileBrainSettings(brainId, config, flag("onlineLearning"), flag("activeMode"), flag("bestWorkEnabled"),
                candidates.toInt(), flag("autoLoad"), revision.toLong())
        }

        internal fun confirmedBrainSettingChange(brainId: String, reviewed: MobileBrainSettings, change: MobileBrainSettingChange): JSONObject {
            require(reviewed.brainId == brainId && reviewed.configSha256.matches(Regex("^[a-f0-9]{64}$"))) { "Review this brain first." }
            val body = JSONObject().put("brainId", brainId).put("configSha256", reviewed.configSha256).put("confirmed", true)
            return when (change) {
                is MobileBrainSettingChange.Toggle -> {
                    if (change.option == MobileBrainToggle.AUTO_LOAD) body.put("autoLoadRevision", reviewed.autoLoadRevision)
                    body.put("setting", change.option.wireName).put("value", change.enabled)
                }
                is MobileBrainSettingChange.Candidates -> {
                    require(change.count in 1..16) { "Choose 1–16 extra Best Work candidates." }
                    body.put("setting", "bestWorkExplorationBranches").put("value", change.count)
                }
            }
        }

        internal fun validatedGeneratedMedia(brainId: String, cursor: String?, value: JSONObject): MobileGeneratedMediaPage {
            requireSchema(value)
            val rows = value.getJSONArray("artifacts")
            val next = if (value.isNull("nextCursor")) null else value.getString("nextCursor")
            val safeId = Regex("^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
            require(value.get("brainId") == brainId && rows.length() <= 20 && (next == null ||
                next != cursor && next.length in 1..16384 && next.none { it == '\u0000' || it == '\n' || it == '\r' })) {
                "Studio returned an invalid saved media page."
            }
            val seen = mutableSetOf<String>()
            val artifacts = (0 until rows.length()).map { index ->
                val row = rows.getJSONObject(index)
                val id = row.getString("id")
                val modality = row.getString("modality")
                val mime = row.getString("mimeType")
                val createdAt = row.getString("createdAt")
                val bytes = row.get("bytes")
                val available = row.get("available")
                val playback = if (row.isNull("playbackId")) null else row.getString("playbackId")
                require(safeId.matches(id) && seen.add(id) && modality in setOf("image", "audio", "video") &&
                    mime.startsWith("$modality/") && mime in MobileGeneratedArtifact.suffixes && createdAt.length in 1..64 &&
                    bytes is Number && bytes.toLong() in 1L..MAX_SAFE_CURSOR && bytes.toDouble() == bytes.toLong().toDouble() &&
                    available is Boolean && (if (available) playback != null && safeId.matches(playback) else playback == null)) {
                    "Studio returned invalid saved media."
                }
                MobileGeneratedArtifact(id, modality, mime, bytes.toLong(), createdAt, available, playback)
            }
            return MobileGeneratedMediaPage(artifacts, next)
        }

        internal fun validatedAcceleratorSettings(value: JSONObject,
            expectedRegionalProjection: MobileRegionalProjectionUpdate? = null): MobileAcceleratorSettings {
            requireSchema(value)
            val config = value.getString("configSha256")
            require(config.matches(Regex("^[a-f0-9]{64}$"))) { "Invalid accelerator review." }
            val rows = value.getJSONArray("devices")
            val seen = mutableSetOf<String>()
            val devices = (0 until rows.length()).map { index ->
                val row = rows.getJSONObject(index)
                val id = row.getString("id")
                val kind = row.getString("kind")
                val saved = row.getJSONObject("allocation")
                val allocation = MobileAcceleratorAllocation(saved.getString("deviceId"), saved.getBoolean("enabled"),
                    saved.getString("mode"), saved.getDouble("percent"), saved.getBoolean("autoIncrease"))
                require(id.isNotBlank() && seen.add(id) && kind in setOf("gpu", "npu", "tpu", "lpu") &&
                    allocation.deviceId == id && allocation.mode in setOf("auto", "manual") && allocation.percent in 1.0..100.0) {
                    "Studio returned invalid accelerator settings."
                }
                MobileAcceleratorDevice(id, row.getString("label"), kind, row.getString("backend"),
                    if (row.isNull("totalBytes")) null else row.getLong("totalBytes"),
                    if (row.isNull("availableBytes")) null else row.getLong("availableBytes"),
                    if (row.isNull("unifiedMemory")) null else row.getBoolean("unifiedMemory"),
                    row.optString("unavailableReason").takeIf { it.isNotBlank() }, allocation)
            }
            val regionalProjection = if (value.has("regionalProjection"))
                MobileRegionalProjectionSettings.parse(value.getJSONObject("regionalProjection")) else null
            require(expectedRegionalProjection == null || regionalProjection?.confirms(expectedRegionalProjection) == true) {
                "Studio did not confirm the exact regional projection settings. Refresh to review saved settings."
            }
            return MobileAcceleratorSettings(config, value.opt("allowAutomaticIncrease") == true, devices, regionalProjection)
        }

        internal fun confirmedAcceleratorUpdate(reviewed: MobileAcceleratorSettings, allocation: MobileAcceleratorAllocation): JSONObject {
            val percent = allocation.percent
            require(reviewed.devices.any { it.id == allocation.deviceId } && allocation.mode in setOf("auto", "manual") &&
                percent in 1.0..100.0 && percent == percent.toInt().toDouble()) {
                "Choose a reviewed accelerator and a whole-number share from 1 to 100%."
            }
            require(!allocation.autoIncrease || reviewed.allowAutomaticIncrease) {
                "This brain uses a fixed accelerator memory ceiling."
            }
            val row = JSONObject().put("deviceId", allocation.deviceId).put("enabled", allocation.enabled)
                .put("mode", allocation.mode).put("percent", percent.toInt()).put("autoIncrease", allocation.autoIncrease)
            return JSONObject().put("configSha256", reviewed.configSha256).put("confirmed", true).put("allocation", row)
        }

        internal fun confirmedRegionalProjectionUpdate(reviewed: MobileAcceleratorSettings, update: MobileRegionalProjectionUpdate): JSONObject {
            val regionalProjection = requireNotNull(reviewed.regionalProjection) { "Studio did not offer regional projection for this brain." }
            return JSONObject().put("configSha256", reviewed.configSha256).put("confirmed", true)
                .put("regionalProjection", regionalProjection.confirmedPayload(update))
        }

        internal fun validatePairingResponse(value: JSONObject) {
            validateProtocol(value)
            require(value.optString("token").matches(Regex("^[A-Za-z0-9_-]{40,100}$")) &&
                value.optJSONObject("device")?.optString("id")?.matches(Regex("^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")) == true) {
                "Studio returned invalid pairing credentials."
            }
        }

        internal fun validateProtocol(value: JSONObject) {
            requireSchema(value)
            require(value.optInt("protocolVersion", -1) == 2) { "Unsupported companion protocol. Update Studio and the companion to protocol 2." }
        }

        internal fun experienceReceipt(value: JSONObject, name: String): ExperienceReceipt {
            requireSchema(value)
            val results = value.getJSONArray("results")
            var warnings = 0
            var complete = results.length() > 0
            for (index in 0 until results.length()) {
                val source = results.getJSONObject(index)
                warnings += source.optJSONArray("warnings")?.length() ?: 0
                val coverage = source.optJSONObject("coverage")
                complete = if (coverage == null) false else complete && coverage.optBoolean("complete", false) &&
                    coverage.optLong("rejectedFiles", 0) == 0L && coverage.optLong("rejectedRecords", 0) == 0L &&
                    coverage.optLong("errorCount", 0) == 0L && (coverage.optJSONArray("errors")?.length() ?: 0) == 0
            }
            val summary = if (complete && warnings == 0) "Studio reported complete source coverage for $name."
                else "Studio returned ${results.length()} source receipt(s) for $name; ${if (warnings > 0) "$warnings warning(s). " else ""}Review coverage and learning results in Studio."
            return ExperienceReceipt(summary, warnings)
        }
        private data class EndpointIdentity(
            val endpoint: String,
            val pairingAddress: String,
            val certificateSha256: String?,
        )

        fun normalizeEndpoint(value: String): String {
            return parseEndpoint(value).pairingAddress
        }

        private fun parseEndpoint(value: String): EndpointIdentity {
            val normalized = value.trim().trimEnd('/')
            val url = runCatching { URL(normalized) }.getOrElse {
                throw IllegalArgumentException("Enter the full companion address shown by Studio.")
            }
            val protocol = url.protocol.lowercase()
            require(protocol == "http" || protocol == "https") {
                "Only http:// or https:// companion addresses are supported."
            }
            require(
                    url.host.isNotBlank() &&
                    url.userInfo == null &&
                    (url.path.orEmpty().isBlank() || url.path == "/") &&
                    url.query == null
            ) {
                "Enter only the companion address shown by Studio."
            }
            val fingerprint = url.ref
                ?.let { Regex("^sha256=([a-fA-F0-9]{64})$").matchEntire(it)?.groupValues?.get(1) }
                ?.lowercase()
            if (protocol == "http") {
                require(url.ref == null && isLoopbackOrEmulator(url.host)) {
                    "HTTP companion access is limited to loopback or the Android emulator. Use Studio's pinned HTTPS address for LAN."
                }
            } else {
                require(fingerprint != null) {
                    "The HTTPS companion address must include Studio's SHA-256 certificate pin."
                }
            }
            val bareHost = url.host.trim('[', ']')
            val host = if (bareHost.contains(':')) "[$bareHost]" else bareHost
            val port = if (url.port >= 0) ":${url.port}" else ""
            val endpoint = "$protocol://$host$port"
            val pairingAddress = if (fingerprint == null) {
                endpoint
            } else {
                "$endpoint/#sha256=$fingerprint"
            }
            return EndpointIdentity(endpoint, pairingAddress, fingerprint)
        }

        private fun isLoopbackOrEmulator(host: String): Boolean {
            val value = host.lowercase().trim('[', ']')
            if (value == "localhost" || value == "::1" || value == "10.0.2.2") return true
            val octets = value.split('.').mapNotNull(String::toIntOrNull)
            if (octets.size != 4 || octets.any { it !in 0..255 }) return false
            return octets[0] == 127
        }

        private fun certificateFingerprint(certificate: java.security.cert.Certificate): String =
            MessageDigest.getInstance("SHA-256")
                .digest(certificate.encoded)
                .joinToString("") { "%02x".format(it.toInt() and 0xff) }

        private fun pinnedTrustManager(expected: String): X509TrustManager =
            object : X509TrustManager {
                override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()

                override fun checkClientTrusted(chain: Array<out X509Certificate>?, authType: String?) {
                    throw CertificateException("Client certificates are not accepted.")
                }

                override fun checkServerTrusted(chain: Array<out X509Certificate>?, authType: String?) {
                    val leaf = chain?.firstOrNull()
                        ?: throw CertificateException("Studio returned no TLS certificate.")
                    leaf.checkValidity()
                    if (certificateFingerprint(leaf) != expected) {
                        throw CertificateException("Studio TLS certificate pin mismatch.")
                    }
                }
            }

        internal fun parseChatFrame(value: JSONObject): ChatFrame? =
            Parser.parseChatFrame(value)

        private fun encodePath(value: String): String = Parser.encodePath(value)
    }

    private fun configurePinnedTls(connection: HttpsURLConnection) {
        val expected = certificateSha256
            ?: throw IllegalArgumentException("Pinned TLS identity is required for HTTPS.")
        val context = SSLContext.getInstance("TLS")
        context.init(null, arrayOf<TrustManager>(pinnedTrustManager(expected)), SecureRandom())
        connection.sslSocketFactory = context.socketFactory
        connection.hostnameVerifier = javax.net.ssl.HostnameVerifier { _, session ->
            runCatching {
                certificateFingerprint(session.peerCertificates.first()) == expected
            }.getOrDefault(false)
        }
    }

    private object Parser {
        internal fun parseChatFrame(value: JSONObject): ChatFrame? {
            return when (value.optString("type")) {
                "stream" -> {
                    val event = value.optJSONObject("event") ?: return null
                    when (event.optString("type")) {
                        "chat-token" -> ChatFrame.Token(event.optString("delta"))
                        "chat-state" -> ChatFrame.State(
                            event.optString("state", "working"),
                            event.optString("error").takeIf { it.isNotBlank() },
                        )
                        "chat-action" -> {
                            val receipt = event.optJSONObject("actionEvent")
                            val action = receipt?.optJSONObject("action")
                            val label = action?.optString("kind")
                                ?.takeIf { it.isNotBlank() }
                                ?: "action"
                            val state = receipt?.optString("state").orEmpty()
                            val studioOnly = state == "approval-required" && !event.optBoolean("mobileReviewAvailable", true)
                            ChatFrame.Action(if (studioOnly) "Approval needed in Studio" else receipt?.optString("statusLabel")?.takeIf { it.isNotBlank() } ?: label,
                                if (studioOnly) "review-in-studio" else state,
                                receipt?.optString("id")?.takeIf { it.isNotBlank() && action?.optString("kind") == "tool" })
                        }
                        "chat-input-accepted" -> ChatFrame.InputAccepted(event.getJSONObject("humanMessage").getString("id"))
                        "chat-reply-committed" -> ChatFrame.ReplyCommitted(event.getJSONObject("brainMessage").getString("content"), event.optInt("pendingActions", 0))
                        "chat-phase" -> ChatFrame.Phase(if (event.optString("phase") == "action-result-learning") "Reply saved · learning from action results" else "Reply finished · learning and saving")
                        "chat-cognition" -> {
                            val progress = event.optJSONObject("progress")
                            val episode = progress?.optString("episodeId").orEmpty()
                            if (progress == null || progress.optString("phase") != "best-work" || episode.isBlank()) null
                            else ChatFrame.BestWork(episode, progress.optBoolean("active"),
                                progress.optInt("completedBranches", 0), progress.optInt("admittedBranches", 0),
                                progress.optJSONArray("branches")?.let { branches ->
                                    (0 until branches.length()).mapNotNull { index ->
                                        val value = branches.optJSONObject(index) ?: return@mapNotNull null
                                        val branchIndex = value.optInt("index", -1)
                                        if (branchIndex !in 0..16) null else BestWorkBranch(branchIndex,
                                            value.optString("state"), value.optString("text").takeIf { it.isNotEmpty() })
                                    }
                                })
                        }
                        "modality-preview" -> {
                            val preview = event.optJSONObject("preview")
                            ChatFrame.Preview(
                                preview?.optString("statusLabel")?.takeIf { it.isNotBlank() }
                                    ?: "Imagination forming",
                                preview?.takeIf { it.has("progress") }?.optDouble("progress"),
                            )
                        }
                        else -> null
                    }
                }
                "attachments-bound" -> value.getJSONArray("attachmentIds").let { ids ->
                    ChatFrame.AttachmentsBound((0 until ids.length()).map { ids.getString(it) })
                }
                "resumed-prefix" -> ChatFrame.ResumedPrefix(value.getString("text"), value.getBoolean("reset"))
                "result" -> {
                    val message = value.getJSONObject("brainMessage")
                    ChatFrame.Result(message.getString("content"), message.optString("generationEnd").takeIf { it.isNotBlank() })
                }
                "error" -> ChatFrame.Failure(
                    value.optString("error", "The neural turn failed."),
                    value.optBoolean("cancelled", false),
                )
                else -> null
            }
        }

        fun encodePath(value: String): String = URLEncoder.encode(
            value,
            StandardCharsets.UTF_8.name(),
        ).replace("+", "%20")
    }
}
