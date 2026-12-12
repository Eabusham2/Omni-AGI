package ai.omniagi.companion

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.ClipData
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.media.MediaRecorder
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.DocumentsContract
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.util.ArrayDeque
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.roundToInt

class CompanionCaptureProvider : FileProvider()

class MainActivity : Activity() {
    private val executor: ExecutorService = Executors.newCachedThreadPool()
    private val main = Handler(Looper.getMainLooper())
    private data class QueuedMessage(val brainId: String, val text: String)
    private data class PendingBackup(val gateway: OmniGatewayClient, val brainId: String, val selection: MobileBackupSelection)
    private data class GalleryOwner(val gateway: OmniGatewayClient, val brainId: String, val epoch: Long)
    private data class PendingGallerySave(val owner: GalleryOwner, val file: File, val bytes: Long)
    private var pendingGallerySave: PendingGallerySave? = null
    private data class CaptureTarget(val gateway: OmniGatewayClient, val brainId: String)
    private data class VoiceTurn(val id: String, val ticket: Long, var result: String? = null)
    private data class ApprovedVoiceStart(val target: CaptureTarget, val allowSpokenInterrupt: Boolean)
    private data class PendingCamera(val target: CaptureTarget, val media: CapturedTaskMedia, val uri: Uri)
    private data class ActiveMicrophone(val target: CaptureTarget, val media: CapturedTaskMedia, val recorder: MediaRecorder)
    private val queuedMessages = ArrayDeque<QueuedMessage>()
    private var pendingCamera: PendingCamera? = null
    private var activeMicrophone: ActiveMicrophone? = null
    private var recordingDialog: AlertDialog? = null
    private var captureReview: CapturedTaskMedia? = null
    private var captureReviewDialog: AlertDialog? = null
    private val microphoneLimit = Runnable { stopMicrophone() }
    private var liveObservation: ForegroundLiveObservation? = null
    private var liveStage: ForegroundLiveObservation.Stage? = null
    private var liveConsent: AlertDialog? = null
    private val screenConsent = LiveScreenConsent<CaptureTarget, Intent>()
    private var resumed = false
    private var topResumed = false
    private var voiceTurn: VoiceTurn? = null
    private var approvedVoiceStart: ApprovedVoiceStart? = null
    private var voiceCheckEpoch = 0L
    private var nextVoiceCheck: Runnable? = null
    private val onDeviceSpeechSetup by lazy { OnDeviceSpeechSetup(this) }
    private val voice = VoiceConversation { stage, notice ->
        if (stage == VoiceConversation.Stage.IDLE) endVoiceChecks()
        showVoiceNotice(notice ?: when (stage) {
            VoiceConversation.Stage.IDLE -> null
            VoiceConversation.Stage.OPENING -> "Opening voice…"
            VoiceConversation.Stage.LISTENING -> "Listening"
            VoiceConversation.Stage.WAITING -> "Waiting for Studio…"
            VoiceConversation.Stage.SPEAKING -> "Reading reply"
            VoiceConversation.Stage.INTERRUPTING -> "Opening microphone…"
        })
        updateActivityControls()
    }

    private lateinit var pairPanel: View
    private lateinit var chatPanel: View
    private lateinit var connectionPanel: View
    private lateinit var connectedSessionLabel: TextView
    private lateinit var backButton: Button
    private lateinit var returnToChatButton: Button
    private var screen = CompanionScreen.PAIRING
    private var nativeBackRegistration: Any? = null
    private lateinit var endpointInput: EditText
    private lateinit var codeInput: EditText
    private lateinit var pairButton: Button
    private lateinit var pairProgress: ProgressBar
    private lateinit var pairStatus: TextView
    private lateinit var identityLabel: TextView
    private lateinit var connectionBadge: TextView
    private lateinit var brainSpinner: Spinner
    private lateinit var disconnectButton: Button
    private lateinit var messageScroll: ScrollView
    private lateinit var messageList: LinearLayout
    private lateinit var liveStatus: TextView
    private lateinit var learnProgress: ProgressBar
    private lateinit var attachButton: Button
    private lateinit var attachTaskButton: Button
    private lateinit var liveObservationButton: Button
    private lateinit var liveObservationStatus: TextView
    private lateinit var voiceConversationButton: Button
    private lateinit var onDeviceSpeechSetupButton: Button
    private lateinit var interruptVoicePlaybackButton: Button
    private lateinit var voiceConversationStatus: TextView
    private lateinit var importBackupButton: Button
    private lateinit var buildOnHostButton: Button
    private lateinit var mergeOnHostButton: Button
    private lateinit var taskFilesButton: Button
    private lateinit var messageInput: EditText
    private lateinit var sendButton: Button
    private lateinit var stopButton: Button
    private lateinit var resumeButton: Button
    private lateinit var bestWorkButton: Button
    private lateinit var bestWorkPanel: View
    private lateinit var bestWorkBranch: Spinner
    private lateinit var bestWorkPreview: TextView
    private lateinit var bestWorkSteer: Button
    private lateinit var reviewToolButton: Button
    private lateinit var questionsButton: Button
    private lateinit var brainControlsButton: Button
    private lateinit var brainMapButton: Button
    private lateinit var pauseTurnButton: Button
    private lateinit var steerTurnButton: Button
    private lateinit var loadEarlierButton: Button

    @Volatile private var client: OmniGatewayClient? = null
    private var brains: List<BrainItem> = emptyList()
    private var selectedBrain: BrainItem? = null
    private var loadedBrainId: String? = null
    private var chatActive = false
    private var checkingResume = false
    private var resumeReviewGeneration = 0L
    private var resumeReviewDialog: AlertDialog? = null
    private var bestWork: ChatFrame.BestWork? = null
    private var branchIndices: List<Int> = emptyList()
    private var steeringBestWork = false
    private val pendingToolReviews = linkedSetOf<String>()
    private var reviewingTool = false
    private var openedToolReview: MobileToolReview? = null
    private var toolReviewDialog: android.app.AlertDialog? = null
    private var checkingQuestions = false
    private var questionDialog: android.app.AlertDialog? = null
    private var checkingInstance = false
    private var instanceDialog: android.app.AlertDialog? = null
    private val accessControls by lazy {
        CompanionAccessControls(this, executor, main, ::setStatus, ::friendlyError) { instanceDialog = it }
    }
    private var evolutionRequestId = 0L
    private var agentRequestId = 0L
    private var brainSettingsRequestId = 0L
    private var resourceSettingsRequestId = 0L
    private var acceleratorSettingsRequestId = 0L
    private var galleryEpoch = 0L
    private var checkingMap = false
    private var pausingTurn = false
    private var warmingTurnId: String? = null
    private var mapDialog: android.app.AlertDialog? = null
    private var savedMapGraphZoom = BrainMapViewportState.DEFAULT_ZOOM
    private var savedMapGraphScope: List<String?>? = null
    private var savedMapOrbit = SavedBrainMapOrbit()
    private class RouterWatch(val dialog: android.app.AlertDialog, val note: TextView) {
        var captureId: String? = null
        var sequence = 0L
        var frames = emptyList<MobileRouterActivityFrame>()
        var contactSequence = 0L
        var contactEvents = emptyList<MobileRouterTransmission>()
        var contactWindow: MobileRouterContactWindow? = null
        var contactDirection: String? = null
    }
    private var routerWatch: RouterWatch? = null
    private var routerRangeDialog: AlertDialog? = null
    private var uploadingTaskFile = false
    private var copyingBackup = false
    private var buildingOnHost = false
    private var preparingBuildFiles = false
    private val buildMaterials = mutableListOf<MobileBuildMaterial>()
    private var buildMaterialLabel: TextView? = null
    private var mergingOnHost = false
    private var checkingMergeOperations = false
    private var pendingBackup: PendingBackup? = null
    private val draftTaskFiles = mutableListOf<MobileTaskFile>()
    private var activeTurnId: String? = null
    private var activeBrainId: String? = null
    private var turnOutcome: String? = null
    private var historyGeneration = 0L
    private var historyLoading = false
    private var historyRetryNeeded = false
    private var hasOlderMessages = false
    private var nextBeforeSequence: Long? = null
    private val displayedMessageIds = mutableSetOf<String>()
    private var cancelRequested = false
    private var stopAcknowledged = false
    private var currentBrainBubble: TextView? = null
    private var currentBrainText = StringBuilder()
    private var learningActive = false

    private val preferences by lazy {
        getSharedPreferences("omni-companion-session", MODE_PRIVATE)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        bindViews()
        configureUi()
        if (Build.VERSION.SDK_INT >= 33) {
            nativeBackRegistration = Api33Back.register(this) { handleCompanionBack() }
        }
        restoreSession()
    }

    private fun bindViews() {
        pairPanel = findViewById(R.id.pairPanel)
        chatPanel = findViewById(R.id.chatPanel)
        connectionPanel = findViewById(R.id.connectionPanel)
        connectedSessionLabel = findViewById(R.id.connectedSessionLabel)
        backButton = findViewById(R.id.backButton)
        returnToChatButton = findViewById(R.id.returnToChatButton)
        endpointInput = findViewById(R.id.endpointInput)
        codeInput = findViewById(R.id.codeInput)
        pairButton = findViewById(R.id.pairButton)
        pairProgress = findViewById(R.id.pairProgress)
        pairStatus = findViewById(R.id.pairStatus)
        identityLabel = findViewById(R.id.identityLabel)
        connectionBadge = findViewById(R.id.connectionBadge)
        brainSpinner = findViewById(R.id.brainSpinner)
        disconnectButton = findViewById(R.id.disconnectButton)
        messageScroll = findViewById(R.id.messageScroll)
        messageList = findViewById(R.id.messageList)
        liveStatus = findViewById(R.id.liveStatus)
        learnProgress = findViewById(R.id.learnProgress)
        attachButton = findViewById(R.id.attachButton)
        attachTaskButton = findViewById(R.id.attachTaskButton)
        liveObservationButton = findViewById(R.id.liveObservationButton)
        liveObservationStatus = findViewById(R.id.liveObservationStatus)
        voiceConversationButton = findViewById(R.id.voiceConversationButton)
        onDeviceSpeechSetupButton = findViewById(R.id.onDeviceSpeechSetupButton)
        interruptVoicePlaybackButton = findViewById(R.id.interruptVoicePlaybackButton)
        voiceConversationStatus = findViewById(R.id.voiceConversationStatus)
        importBackupButton = findViewById(R.id.importBackupButton)
        buildOnHostButton = findViewById(R.id.buildOnHostButton)
        mergeOnHostButton = findViewById(R.id.mergeOnHostButton)
        taskFilesButton = findViewById(R.id.taskFilesButton)
        messageInput = findViewById(R.id.messageInput)
        sendButton = findViewById(R.id.sendButton)
        stopButton = findViewById(R.id.stopButton)
        resumeButton = findViewById(R.id.resumeButton)
        bestWorkButton = findViewById(R.id.bestWorkButton)
        bestWorkPanel = findViewById(R.id.bestWorkPanel)
        bestWorkBranch = findViewById(R.id.bestWorkBranch)
        bestWorkPreview = findViewById(R.id.bestWorkPreview)
        bestWorkPreview.movementMethod = android.text.method.ScrollingMovementMethod()
        bestWorkSteer = findViewById(R.id.bestWorkSteer)
        reviewToolButton = findViewById(R.id.reviewToolButton)
        questionsButton = findViewById(R.id.questionsButton)
        brainControlsButton = findViewById(R.id.brainControlsButton)
        brainMapButton = findViewById(R.id.brainMapButton)
        pauseTurnButton = findViewById(R.id.pauseTurnButton)
        steerTurnButton = findViewById(R.id.steerTurnButton)
        loadEarlierButton = findViewById(R.id.loadEarlierButton)
    }

    private fun configureUi() {
        backButton.setOnClickListener { handleCompanionBack() }
        returnToChatButton.setOnClickListener { showChatPanel() }
        pairButton.setOnClickListener { pair() }
        disconnectButton.setOnClickListener { disconnectLocally() }
        sendButton.setOnClickListener { sendOrQueue() }
        stopButton.setOnClickListener { stopCurrentTurn() }
        resumeButton.setOnClickListener { resumeSavedTurn() }
        bestWorkButton.setOnClickListener {
            bestWorkPanel.visibility = if (bestWorkPanel.visibility == View.VISIBLE) View.GONE else View.VISIBLE
            updateBestWorkPreview()
        }
        bestWorkBranch.onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long) {
                updateBestWorkPreview()
            }
            override fun onNothingSelected(parent: android.widget.AdapterView<*>?) = Unit
        }
        bestWorkSteer.setOnClickListener { sendBestWorkSteer() }
        reviewToolButton.setOnClickListener { openToolReview() }
        questionsButton.setOnClickListener { openQuestions() }
        brainControlsButton.setOnClickListener { inspectInstance() }
        brainMapButton.setOnClickListener { openBrainMap() }
        pauseTurnButton.setOnClickListener { pauseTurn() }
        steerTurnButton.setOnClickListener { steerReply() }
        attachButton.setOnClickListener { chooseExperience() }
        attachTaskButton.setOnClickListener { chooseTaskAttachment() }
        liveObservationButton.setOnClickListener {
            if (liveObservation == null) chooseLiveObservation() else stopLiveObservation()
        }
        voiceConversationButton.setOnClickListener {
            if (voice.isBusy) stopVoiceByUser() else chooseVoice()
        }
        onDeviceSpeechSetupButton.setOnClickListener { setupOnDeviceSpeech() }
        interruptVoicePlaybackButton.setOnClickListener { voice.interruptPlayback() }
        importBackupButton.setOnClickListener { chooseBackupImport() }
        buildOnHostButton.setOnClickListener { showBuildOnHost() }
        mergeOnHostButton.setOnClickListener { showMergeOnHost() }
        taskFilesButton.setOnClickListener { showTaskFiles() }
        loadEarlierButton.setOnClickListener {
            if (historyRetryNeeded) selectedBrain?.let { loadHistory(it) } else loadEarlierHistory()
        }
        messageInput.setOnEditorActionListener { _, actionId, event ->
            val send = actionId == EditorInfo.IME_ACTION_SEND ||
                (event?.keyCode == android.view.KeyEvent.KEYCODE_ENTER && event.isCtrlPressed)
            if (send) sendOrQueue()
            send
        }
        brainSpinner.onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
            override fun onItemSelected(
                parent: android.widget.AdapterView<*>?,
                view: View?,
                position: Int,
                id: Long,
            ) {
                val brain = brains.getOrNull(position) ?: return
                if ((chatActive || learningActive || queuedMessages.isNotEmpty() || draftTaskFiles.isNotEmpty()) && selectedBrain?.id != brain.id) {
                    brains.indexOfFirst { it.id == selectedBrain?.id }.takeIf { it >= 0 }?.let { brainSpinner.setSelection(it) }
                    return
                }
                if (selectedBrain?.id != brain.id) {
                    resetResumeReview()
                    stopLiveObservation()
                    stopVoiceAudio()
                    showVoiceNotice(null)
                    liveObservationStatus.visibility = View.GONE
                    showBestWork(null); resetQuestions(); resetInstanceControls(); resetBrainMap(); clearToolReview()
                }
                selectedBrain = brain
                identityLabel.text = "Same persistent brain · ${brain.displayName}"
                if (loadedBrainId != brain.id) loadHistory(brain)
            }

            override fun onNothingSelected(parent: android.widget.AdapterView<*>?) = Unit
        }
    }

    private fun restoreSession() {
        val endpoint = preferences.getString("endpoint", null)
        val token = preferences.getString("token", null)
        if (endpoint.isNullOrBlank() || token.isNullOrBlank()) {
            showPairPanel()
            return
        }
        endpointInput.setText(endpoint)
        val restored = runCatching { OmniGatewayClient(endpoint, token) }.getOrNull()
        if (restored == null) {
            clearSession()
            showPairPanel("Saved companion address was invalid. Pair again.")
            return
        }
        client = restored
        showChatPanel()
        loadBrains(restored, true)
    }

    private fun pair() {
        val endpoint = endpointInput.text.toString()
        val code = codeInput.text.toString()
        pairButton.isEnabled = false
        pairProgress.visibility = View.VISIBLE
        pairStatus.text = "Contacting Studio…"
        executor.execute {
            try {
                val pairingClient = OmniGatewayClient(endpoint)
                val deviceName = "${Build.MANUFACTURER} ${Build.MODEL}".trim()
                val session = pairingClient.pair(code, deviceName)
                preferences.edit()
                    .putString("endpoint", session.endpoint)
                    .putString("token", session.token)
                    .putString("deviceId", session.deviceId)
                    .apply()
                val pairedClient = OmniGatewayClient(session.endpoint, session.token)
                client = pairedClient
                main.post {
                    codeInput.text.clear()
                    pairProgress.visibility = View.GONE
                    pairButton.isEnabled = true
                    showChatPanel()
                    loadBrains(pairedClient, false)
                }
            } catch (error: Exception) {
                main.post {
                    pairProgress.visibility = View.GONE
                    pairButton.isEnabled = true
                    pairStatus.text = friendlyError(error)
                }
            }
        }
    }

    private fun loadBrains(gateway: OmniGatewayClient, restored: Boolean) {
        setStatus(if (restored) "Reconnecting to the same brain…" else "Loading your brain instances…")
        executor.execute {
            try {
                if (restored) gateway.verifyProtocol()
                val result = gateway.listBrains()
                main.post {
                    if (client !== gateway) return@post
                    brains = result
                    if (result.none { it.id == selectedBrain?.id && it.readiness == "ready" }) stopVoiceAudio()
                    if (result.isEmpty()) {
                        setStatus("No ready brain exists in Studio yet.")
                        return@post
                    }
                    val adapter = ArrayAdapter(
                        this,
                        android.R.layout.simple_spinner_item,
                        result,
                    )
                    adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
                    brainSpinner.adapter = adapter
                    val previous = preferences.getString("brainId", null)
                    val position = result.indexOfFirst { it.id == previous }.takeIf { it >= 0 } ?: 0
                    brainSpinner.setSelection(position)
                    setStatus("Connected · the desktop and phone share one neural state")
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway) return@post
                    if (error is GatewayException && error.status == 401) {
                        clearSession()
                        client = null
                        showPairPanel("This device pairing was revoked. Pair again in Studio.")
                    } else {
                        setStatus(friendlyError(error))
                    }
                }
            }
        }
    }

    private fun loadHistory(brain: BrainItem) {
        val gateway = client ?: return
        val generation = ++historyGeneration
        preferences.edit().putString("brainId", brain.id).apply()
        loadedBrainId = brain.id
        messageList.removeAllViews()
        displayedMessageIds.clear()
        historyLoading = true
        historyRetryNeeded = false
        hasOlderMessages = false
        nextBeforeSequence = null
        updateActivityControls()
        setStatus("Loading this brain's continuous conversation…")
        executor.execute {
            try {
                val page = gateway.messagePage(brain.id)
                main.post {
                    if (selectedBrain?.id != brain.id || client !== gateway || generation != historyGeneration) return@post
                    messageList.removeAllViews()
                    page.messages.forEach { if (displayedMessageIds.add(it.id)) appendMessage(it.role, it.content, false) }
                    hasOlderMessages = page.hasOlder
                    nextBeforeSequence = page.nextBeforeSequence
                    historyLoading = false
                    updateActivityControls()
                    setStatus("Ready · ${page.messages.size} persisted messages")
                    messageScroll.post { messageScroll.fullScroll(View.FOCUS_DOWN) }
                }
            } catch (error: Exception) {
                main.post {
                    if (selectedBrain?.id != brain.id || client !== gateway || generation != historyGeneration) return@post
                    historyLoading = false; historyRetryNeeded = true; updateActivityControls()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun loadEarlierHistory() {
        if (historyLoading || chatActive || learningActive) return
        val gateway = client ?: return
        val brain = selectedBrain ?: return
        val before = nextBeforeSequence ?: return
        val generation = historyGeneration
        historyLoading = true; updateActivityControls()
        executor.execute {
            try {
                val page = gateway.messagePage(brain.id, before)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brain.id || historyGeneration != generation || nextBeforeSequence != before) return@post
                    val height = messageList.height; val scroll = messageScroll.scrollY
                    var inserted = 0
                    page.messages.forEach { message ->
                        if (displayedMessageIds.add(message.id)) appendMessage(message.role, message.content, false, inserted++)
                    }
                    // Empty action-only ledger pages may still have an older cursor.
                    hasOlderMessages = page.hasOlder; nextBeforeSequence = page.nextBeforeSequence
                    historyLoading = false; updateActivityControls()
                    messageScroll.post { messageScroll.scrollTo(0, scroll + (messageList.height - height)) }
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brain.id || historyGeneration != generation) return@post
                    historyLoading = false; updateActivityControls(); setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun updateActivityControls() {
        brainSpinner.isEnabled = !chatActive && !learningActive && queuedMessages.isEmpty() && draftTaskFiles.isEmpty()
        sendButton.isEnabled = !historyLoading && !uploadingTaskFile && !checkingResume && selectedBrain?.readiness == "ready" && client != null
        sendButton.text = if (chatActive) "Queue" else "Send"
        resumeButton.isEnabled = !historyLoading && !chatActive && !checkingResume && !learningActive &&
            selectedBrain?.readiness == "ready" && client != null
        questionsButton.isEnabled = !checkingQuestions && selectedBrain?.readiness == "ready" && client != null
        brainControlsButton.isEnabled = !checkingInstance && selectedBrain?.readiness == "ready" && client != null
        brainMapButton.isEnabled = !checkingMap && selectedBrain?.readiness == "ready" && client != null
        pauseTurnButton.visibility = if (chatActive) View.VISIBLE else View.GONE
        pauseTurnButton.isEnabled = !pausingTurn && !cancelRequested && warmingTurnId == null
        steerTurnButton.visibility = if (chatActive) View.VISIBLE else View.GONE
        steerTurnButton.isEnabled = !pausingTurn && !cancelRequested && warmingTurnId == null
        attachTaskButton.isEnabled = taskCaptureTarget() != null
        updateLiveObservationControl()
        updateVoiceControl()
        taskFilesButton.visibility = if (draftTaskFiles.isEmpty()) View.GONE else View.VISIBLE
        taskFilesButton.text = "Task attachments (${draftTaskFiles.size})"
        taskFilesButton.isEnabled = !chatActive && !learningActive
        val canManageLibrary = !copyingBackup && !buildingOnHost && !preparingBuildFiles && !mergingOnHost && !chatActive && !learningActive && client != null
        importBackupButton.isEnabled = canManageLibrary
        buildOnHostButton.isEnabled = canManageLibrary
        mergeOnHostButton.isEnabled = canManageLibrary || mergingOnHost
        loadEarlierButton.visibility = if (hasOlderMessages || historyRetryNeeded) View.VISIBLE else View.GONE
        loadEarlierButton.isEnabled = !historyLoading && !chatActive && !learningActive
        loadEarlierButton.text = if (historyRetryNeeded) "Retry conversation" else if (historyLoading) "Loading history…" else "Load earlier messages"
    }

    private fun sendOrQueue() {
        if (checkingResume) return
        if (uploadingTaskFile) return
        val text = messageInput.text.toString().trim()
        val brain = selectedBrain ?: return
        if (client == null || brain.readiness != "ready" || historyLoading) return
        if (text.isNotBlank() || queuedMessages.isNotEmpty()) stopVoiceAudio()
        if (chatActive) {
            if (text.isBlank()) return
            queuedMessages.addLast(QueuedMessage(activeBrainId ?: return, text))
            messageInput.text.clear()
            setStatus("Queued ${queuedMessages.size} message${if (queuedMessages.size == 1) "" else "s"} · current turn continues")
            return
        }
        if (text.isNotBlank()) { queuedMessages.addLast(QueuedMessage(brain.id, text)); messageInput.text.clear() }
        val next = queuedMessages.peekFirst() ?: return
        if (next.brainId != brain.id) { setStatus("Choose the queued message's brain before continuing."); return }
        queuedMessages.removeFirst()
        startChat(next.text)
    }

    private fun resumeSavedTurn() {
        val gateway = client ?: return
        val brain = selectedBrain ?: return
        if (chatActive || checkingResume || learningActive || historyLoading || brain.readiness != "ready") return
        stopVoiceAudio()
        val generation = ++resumeReviewGeneration
        checkingResume = true
        updateActivityControls()
        executor.execute {
            val result = runCatching { gateway.savedTurn(brain.id) }
            main.post {
                if (client !== gateway || generation != resumeReviewGeneration) return@post
                checkingResume = false
                updateActivityControls()
                if (!resumed || selectedBrain?.id != brain.id || chatActive || learningActive) return@post
                result.fold(onSuccess = { inspection ->
                    when (inspection) {
                        SavedTurnInspection.None -> setStatus("No detached saved reply is ready to resume.")
                        is SavedTurnInspection.Ready -> startChat("", inspection.saved)
                        is SavedTurnInspection.StudioReview -> showResumeStudioReview(gateway, brain.id, inspection)
                    }
                }, onFailure = { error ->
                    setStatus(if (error is Exception) friendlyError(error) else "The saved reply could not be checked.")
                })
            }
        }
    }

    private fun showResumeStudioReview(gateway: OmniGatewayClient, brainId: String, review: SavedTurnInspection.StudioReview) {
        val count = review.fileCount
        val title = "Exact ${if (review.isConnection) "connection " else ""}review · page ${review.page}/${review.pageCount}"
        val detail = review.disclosure?.let { "$it\n\nNo prior actions are replayed or tool permissions expanded. The reply remains paused." }
            ?: if (count == null) "Studio must review the exact saved app connection. Asking won't start the reply or replay prior work."
            else "Studio must review $count retained ${if (count == 1) "file" else "files"} for this reply. Asking won't start the reply."
        val dialog = AlertDialog.Builder(this).setTitle(title).setMessage(detail)
            .setNegativeButton("Not now", null)
            .setPositiveButton(if (review.page < review.pageCount) "Confirm page" else if (review.isConnection) "Reconnect exact app" else "Approve exact review") { _, _ -> requestResumeStudioReview(gateway, brainId, review) }
            .create()
        resumeReviewDialog = dialog
        dialog.setOnDismissListener { if (resumeReviewDialog === dialog) resumeReviewDialog = null }
        dialog.show()
    }

    private fun requestResumeStudioReview(gateway: OmniGatewayClient, brainId: String, review: SavedTurnInspection.StudioReview) {
        if (!resumed || client !== gateway || selectedBrain?.id != brainId || checkingResume || chatActive || learningActive) return
        val generation = ++resumeReviewGeneration
        checkingResume = true
        updateActivityControls()
        setStatus(if (review.isConnection) "Reconnecting the exact reviewed app…" else "Confirming the exact saved-reply review…")
        executor.execute {
            val result = runCatching {
                val approved = gateway.requestSavedTurnStudioReview(brainId, review)
                approved to if (review.disclosure != null) gateway.savedTurn(brainId) else null
            }
            main.post {
                if (client !== gateway || generation != resumeReviewGeneration || selectedBrain?.id != brainId) return@post
                checkingResume = false
                updateActivityControls()
                result.fold(onSuccess = { (approved, next) ->
                    if (next is SavedTurnInspection.StudioReview) {
                        showResumeStudioReview(gateway, brainId, next)
                        return@fold
                    }
                    setStatus(if (review.isConnection) {
                        if (approved) "Studio restored the app connection. Choose Resume saved reply to check the checkpoint again."
                        else "Studio did not reconnect the app. The saved reply is still paused."
                    } else {
                        if (approved) "Exact saved-reply review approved. Choose Resume saved reply to continue."
                        else "The saved reply is still paused. Check its current exact review."
                    })
                }, onFailure = { error ->
                    setStatus(if (error is Exception) friendlyError(error) else "The saved-reply review could not be confirmed.")
                })
            }
        }
    }

    private fun resetResumeReview() {
        resumeReviewGeneration++
        client?.disconnectSavedTurnReviews()
        resumeReviewDialog?.dismiss()
        resumeReviewDialog = null
        checkingResume = false
    }

    private fun startChat(text: String, resuming: SavedTurnResume? = null, voiceTicket: Long? = null) {
        if (uploadingTaskFile) return
        val gateway = client ?: return
        val brain = selectedBrain ?: run {
            setStatus("Choose a ready brain first.")
            return
        }
        if (brain.readiness != "ready") {
            setStatus("This brain is still completing its initial learning.")
            return
        }
        chatActive = true
        showBestWork(null)
        activeBrainId = brain.id
        turnOutcome = null
        cancelRequested = false
        stopAcknowledged = false
        val turnId = resuming?.turnId ?: UUID.randomUUID().toString()
        if (voiceTicket == null) stopVoiceAudio()
        voiceTurn = voiceTicket?.let { VoiceTurn(turnId, it) }
        pausingTurn = false
        val attachmentIds = if (resuming == null && voiceTicket == null) draftTaskFiles.map { it.id } else emptyList()
        activeTurnId = turnId
        updateActivityControls()
        stopButton.isEnabled = true
        if (resuming == null) appendMessage("human", text, true)
        val replyTag = "reply:$turnId"
        currentBrainBubble = messageList.findViewWithTag<TextView>(replyTag)
            ?: appendMessage("brain", "", true).apply { tag = replyTag }
        currentBrainText = StringBuilder(currentBrainBubble?.text ?: "")
        setStatus(when {
            resuming == null -> "Neural turn started…"
            resuming.executionId != null -> "Resuming the inherited saved reply on Studio…"
            else -> "Resuming the saved reply…"
        })
        executor.execute {
            var failure: Exception? = null
            try {
                val onFrame: (ChatFrame) -> Unit = { frame ->
                    main.post { if (client === gateway && activeBrainId == brain.id && activeTurnId == turnId) consumeFrame(frame) }
                }
                if (resuming == null) gateway.streamChat(brain.id, text, turnId, attachmentIds, onFrame = onFrame)
                else gateway.resumeTurn(brain.id, resuming, onFrame)
            } catch (error: Exception) {
                failure = error
            }
            main.post { if (client === gateway && activeBrainId == brain.id && activeTurnId == turnId) finishChat(failure) }
        }
    }

    private fun consumeFrame(frame: ChatFrame) {
        when (frame) {
            is ChatFrame.Token -> {
                val follow = isNearBottom()
                currentBrainText.append(frame.delta)
                currentBrainBubble?.text = currentBrainText.toString()
                if (follow) messageScroll.post { messageScroll.fullScroll(View.FOCUS_DOWN) }
            }
            is ChatFrame.AttachmentsBound -> {
                draftTaskFiles.removeAll { it.id in frame.ids }
                updateActivityControls()
            }
            is ChatFrame.ResumedPrefix -> {
                if (frame.reset) currentBrainText.setLength(0)
                currentBrainText.append(frame.text)
                currentBrainBubble?.text = currentBrainText.toString()
            }
            is ChatFrame.State -> {
                if (frame.state in setOf("no-reply", "steered", "stopped", "cancelled", "suspended", "detached")) turnOutcome = frame.state
                if (frame.state in setOf("stopped", "cancelled")) stopAcknowledged = true
                setStatus(frame.detail ?: when (frame.state) {
                    "started" -> "Neural activity settling…"
                    "complete" -> "Turn committed to the same brain"
                    "cancelled" -> "Turn stopped"
                    "no-reply" -> "Turn completed without a public reply"
                    "suspended", "detached" -> "Turn preserved · continue in Studio"
                    else -> frame.state.replaceFirstChar { it.uppercase() }
                })
            }
            is ChatFrame.Action -> {
                if (frame.state in setOf("approval-required", "review-in-studio")) stopVoiceAudio("Voice stopped for a review in Studio.")
                frame.toolEventId?.let { id ->
                    if (frame.state == "approval-required") pendingToolReviews.add(id)
                    else {
                        pendingToolReviews.remove(id)
                        if (openedToolReview?.actionEventId == id) toolReviewDialog?.dismiss()
                    }
                }
                setStatus(if (frame.state == "approval-required") {
                    if (frame.toolEventId == null) "Approval required · review in Studio" else "Tool approval needed"
                } else if (frame.state == "review-in-studio") frame.label
                else "${frame.label} · ${frame.state}")
                updateToolReviewButton()
            }
            is ChatFrame.InputAccepted -> displayedMessageIds.add(frame.humanMessageId)
            is ChatFrame.ReplyCommitted -> {
                currentBrainText = StringBuilder(frame.content)
                currentBrainBubble?.text = frame.content
                setStatus(if (frame.pendingActions > 0) "Reply saved · actions continue" else "Reply saved")
            }
            is ChatFrame.Phase -> setStatus(frame.label)
            is ChatFrame.BestWork -> showBestWork(frame)
            is ChatFrame.Preview -> {
                val percent = frame.progress?.let { " · ${(it * 100).roundToInt()}%" }.orEmpty()
                setStatus("${frame.label}$percent")
            }
            is ChatFrame.Result -> {
                currentBrainText = StringBuilder(frame.content)
                currentBrainBubble?.text = frame.content
                voiceTurn?.takeIf { it.id == activeTurnId }?.result = frame.content
                frame.generationEnd?.let { turnOutcome = it }
                if (frame.generationEnd in setOf("native-stop", "stopped", "cancelled")) stopAcknowledged = true
            }
            is ChatFrame.Failure -> {
                if (turnOutcome != "stopped" || voiceTurn?.let { voice.hasPendingInterruption(it.ticket) } != true)
                    stopVoiceAudio("Voice stopped without a completed reply. Check chat before restarting.")
                setStatus(frame.message)
                if (currentBrainText.isEmpty()) currentBrainBubble?.text = if (frame.cancelled) "Stopped." else frame.message
            }
        }
    }

    private fun showBestWork(frame: ChatFrame.BestWork?) {
        val previous = bestWork
        bestWork = if (frame != null && previous != null && previous.episodeId == frame.episodeId && frame.branches == null) {
            frame.copy(branches = previous.branches)
        } else frame
        if (frame == null) {
            bestWorkButton.visibility = View.GONE
            bestWorkPanel.visibility = View.GONE
            branchIndices = emptyList()
            steeringBestWork = false
            return
        }
        bestWorkButton.visibility = View.VISIBLE
        bestWorkButton.text = "Best Work ${frame.completed}/${frame.total}"
        val choices = listOf(-1) + bestWork?.branches.orEmpty().map { it.index }
        if (branchIndices != choices || previous?.episodeId != frame.episodeId) {
            val target = branchIndices.getOrNull(bestWorkBranch.selectedItemPosition)
            branchIndices = choices
            bestWorkBranch.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item,
                choices.map { if (it < 0) "All branches" else "Branch ${it + 1}" })
            bestWorkBranch.setSelection(if (previous?.episodeId == frame.episodeId && target != null) choices.indexOf(target).coerceAtLeast(0) else 0)
        }
        updateBestWorkPreview()
    }

    private fun resetBrainMap() {
        routerRangeDialog?.dismiss()
        routerWatch?.dialog?.dismiss()
        mapDialog?.dismiss()
        mapDialog = null
        checkingMap = false
        savedMapGraphScope = null
        savedMapOrbit = SavedBrainMapOrbit()
    }

    private fun chooseRouterActivityRange() {
        val gateway = client ?: return
        val brainId = selectedBrain?.takeIf { it.readiness == "ready" }?.id ?: return
        if (!resumed || routerRangeDialog != null || routerWatch != null) return
        val form = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(24, 12, 24, 12) }
        fun field(label: String, initial: String) = EditText(this).apply {
            hint = label; contentDescription = label; inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setSingleLine(true); setText(initial)
            form.addView(TextView(this@MainActivity).apply { text = label }); form.addView(this)
        }
        val start = field("First router channel", "0")
        val count = field("Number of channels", "16")
        val contacts = android.widget.CheckBox(this).apply { text = "Observe contact transmissions"; form.addView(this) }
        val offset = EditText(this).apply {
            hint = "Contact offset"; contentDescription = hint; inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setSingleLine(true); setText("0"); visibility = View.GONE
            form.addView(this)
        }
        val contactCount = EditText(this).apply {
            hint = "Number of contacts"; contentDescription = hint; inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setSingleLine(true); setText("16"); visibility = View.GONE
            form.addView(this)
        }
        contacts.setOnCheckedChangeListener { _, checked ->
            val visibility = if (checked) View.VISIBLE else View.GONE
            offset.visibility = visibility; contactCount.visibility = visibility
        }
        val dialog = AlertDialog.Builder(this).setTitle("Live router activity")
            .setView(form).setNegativeButton("Cancel", null).setPositiveButton("Watch", null).create()
        routerRangeDialog = dialog
        dialog.setOnDismissListener { if (routerRangeDialog === dialog) routerRangeDialog = null }
        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            if (!resumed || client !== gateway || selectedBrain?.id != brainId || routerRangeDialog !== dialog) {
                dialog.dismiss(); return@setOnClickListener
            }
            val first = start.text.toString().toIntOrNull()
            val width = count.text.toString().toIntOrNull()
            if (width == null || width !in 1..64) { count.error = "Enter 1–64 channels"; return@setOnClickListener }
            if (first == null || first !in 0..(Int.MAX_VALUE - width)) { start.error = "Enter a valid first channel"; return@setOnClickListener }
            val contactOffset = if (contacts.isChecked) offset.text.toString().toIntOrNull() else null
            if (contacts.isChecked && (contactOffset == null || contactOffset !in 0..65535)) {
                offset.error = "Enter a valid contact offset"; return@setOnClickListener
            }
            val contactPageSize = if (contacts.isChecked) contactCount.text.toString().toIntOrNull() else null
            if (contacts.isChecked && (contactPageSize == null || contactPageSize !in 1..128)) {
                contactCount.error = "Enter 1–128 contacts"; return@setOnClickListener
            }
            dialog.dismiss()
            watchRouterActivity(first, width, contactOffset, contactPageSize)
        }
    }

    private fun watchRouterActivity(firstChannel: Int, channelCount: Int, contactOffset: Int?, contactPageSize: Int?) {
        val gateway = client ?: return
        val brainId = selectedBrain?.takeIf { it.readiness == "ready" }?.id ?: return
        if (!resumed || routerWatch != null) return
        val content = TextView(this).apply {
            text = "Waiting for Studio’s router observer…"
            setPadding(32, 24, 32, 20)
        }
        val previousContacts = Button(this).apply { text = "Previous contacts"; isEnabled = false }
        val nextContacts = Button(this).apply { text = "Next contacts"; isEnabled = false }
        val liveGraph = MapGraphPresentation(BrainMapViewportState.DEFAULT_ZOOM)
        val contactControls = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            visibility = View.GONE
            addView(previousContacts)
            addView(nextContacts)
        }
        val dialog = android.app.AlertDialog.Builder(this).setTitle("Live router activity").setView(ScrollView(this).apply {
            addView(LinearLayout(this@MainActivity).apply {
                orientation = LinearLayout.VERTICAL
                addView(contactControls)
                addView(liveGraph.view)
                addView(content)
            })
        }).setNegativeButton("Stop watching", null).create()
        val watch = RouterWatch(dialog, content)
        var graphKey: Pair<MobileRouterActivityFrame?, List<MobileRouterTransmission>>? = null
        var selectedChannel: String? = null
        routerWatch = watch
        fun retire(captureId: String?) {
            if (captureId != null) executor.execute { runCatching { gateway.stopRouterActivity(brainId, captureId) } }
        }
        fun current() = routerWatch === watch && resumed && client === gateway && selectedBrain?.id == brainId
        fun select(direction: String) {
            if (!current() || watch.captureId == null || watch.contactDirection != null) return
            watch.contactDirection = direction
            previousContacts.isEnabled = false; nextContacts.isEnabled = false
        }
        previousContacts.setOnClickListener { select("previous") }
        nextContacts.setOnClickListener { select("next") }
        dialog.setOnDismissListener {
            if (routerWatch === watch) { routerWatch = null; retire(watch.captureId) }
        }
        fun poll() {
            if (!current()) return
            val expectedId = watch.captureId
            val direction = watch.contactDirection
            executor.execute {
                val result = runCatching { gateway.readRouterActivity(brainId, expectedId, firstChannel, channelCount, contactOffset, contactPageSize, direction) }
                main.post {
                    val page = result.getOrNull()
                    if (!current()) {
                        if (expectedId == null) retire(page?.captureId)
                        return@post
                    }
                    if (page == null) {
                        liveGraph.showGraph(null)
                        contactControls.visibility = View.GONE
                        watch.note.text = (result.exceptionOrNull() as? Exception)?.let(::friendlyError) ?: "Router activity is unavailable."
                        retire(watch.captureId); watch.captureId = null
                        return@post
                    }
                    watch.captureId = page.captureId
                    if (direction != null) watch.contactDirection = null
                    val fresh = page.frames.filter { it.sequence > watch.sequence }.distinctBy { it.sequence }.sortedByDescending { it.sequence }
                    watch.sequence = maxOf(watch.sequence, fresh.firstOrNull()?.sequence ?: 0)
                    watch.frames = (fresh + watch.frames).take(8)
                    val heading = if (page.active) {
                        "Recorded LIF channels ${page.channelStart}–${page.channelStart + page.channelCount - 1}. " +
                            (if (watch.frames.isEmpty()) "No frames recorded yet." else "Showing recorded LIF frames.") +
                            (if (page.droppedFrames > 0) " Some frames were dropped." else "")
                    } else page.reason ?: "Live router activity is unavailable or has ended."
                    val format = java.text.DateFormat.getTimeInstance()
                    val rows = watch.frames.map { frame ->
                        val time = format.format(java.util.Date((frame.observedAtUnix * 1000).toLong()))
                        val channels = frame.firedChannels.takeIf { it.isNotEmpty() }?.joinToString(", ") ?: "none"
                        "$time · Fired channels: $channels"
                    }
                    val contactRows = page.transmissions?.let { recorded ->
                        val window = recorded.window
                        if (watch.contactWindow?.offset != window?.offset) {
                            watch.contactEvents = emptyList(); watch.contactSequence = 0
                        }
                        watch.contactWindow = window
                        contactControls.visibility = if (page.active && window != null) View.VISIBLE else View.GONE
                        previousContacts.isEnabled = watch.contactDirection == null && window?.hasPrevious == true
                        nextContacts.isEnabled = watch.contactDirection == null && window?.hasNext == true
                        val freshContacts = recorded.events.filter { it.sequence > watch.contactSequence }
                            .distinctBy { it.sequence }.sortedByDescending { it.sequence }
                        watch.contactSequence = maxOf(watch.contactSequence, freshContacts.firstOrNull()?.sequence ?: 0)
                        watch.contactEvents = (freshContacts + watch.contactEvents).take(8)
                        val caption = if (recorded.available) {
                            (if (watch.contactEvents.isEmpty()) "No contact transmissions recorded yet." else "Recorded contact contributions, not target firing.") +
                                (if (recorded.dropped > 0) " Some events were dropped." else "")
                        } else "Contact observation is unavailable."
                        val range = window?.let { if (it.count == 0) "No contacts in this window (${it.total} total)."
                            else "Contacts ${it.offset + 1}–${it.offset + it.count} of ${it.total}" }
                        listOfNotNull(range, caption) + watch.contactEvents.map {
                            "${it.sourceChannel} → ${it.targetChannel} · ${it.classification} · Contribution: ${it.contribution}"
                        }
                    }.orEmpty()
                    if (!page.active || page.transmissions?.window == null) contactControls.visibility = View.GONE
                    val observation = watch.frames.firstOrNull() to watch.contactEvents
                    if (!page.active || graphKey != observation) {
                        graphKey = observation
                        val latest = observation.first
                        val fired = latest?.firedChannels.orEmpty().toSet()
                        val events = observation.second
                        val channels = (fired + events.flatMap { listOf(it.sourceChannel, it.targetChannel) }).sorted()
                        val rendered = if (page.active && channels.isNotEmpty()) {
                            val nodes = channels.map { channel ->
                                val spike = channel in fired
                                MobileBrainMapGraph.Node(channel.toString(), "Channel $channel", null,
                                    if (latest == null) "No firing frame recorded yet."
                                    else (if (spike) "Fired" else "Did not fire") + " in the latest recorded frame.", spike)
                            }
                            val edges = events.map { MobileBrainMapGraph.Edge(it.sourceChannel.toString(), it.targetChannel.toString(),
                                "contact", it.sequence.toString()) }
                            val records = events.map { MobileBrainMapRecord(it.sequence.toString(), "transmission",
                                "Channel ${it.sourceChannel} → Channel ${it.targetChannel}", "${it.classification} · Contribution: ${it.contribution}") }
                            mapGraphPanel(records, MobileBrainMapGraph("live-router", nodes, edges),
                                ::current, { _, _ -> }, selectedChannel) { selectedChannel = it }
                        } else null
                        liveGraph.showGraph(rendered)
                    }
                    watch.note.text = (listOf(heading) + rows + contactRows).joinToString("\n")
                    if (page.active) main.postDelayed({ poll() }, 1100)
                    else { retire(watch.captureId); watch.captureId = null }
                }
            }
        }
        dialog.show()
        liveGraph.bindDialog(dialog)
        poll()
    }

    private fun openBrainMap(regionId: String? = null, cursor: String? = null, view: String? = null,
        moduleId: String? = null, row: Int? = null, ownerId: String? = null, subjectId: String? = null,
        currentGraph: AlertDialog? = null) {
        val gateway = client ?: return
        val brainId = selectedBrain?.takeIf { it.readiness == "ready" }?.id ?: return
        if (checkingMap) return
        checkingMap = true
        updateActivityControls()
        executor.execute {
            try {
                val page = gateway.brainMap(brainId, regionId, cursor, view, moduleId, row, ownerId, subjectId)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingMap = false
                    updateActivityControls()
                    if (currentGraph != null) {
                        if (mapDialog !== currentGraph || !currentGraph.isShowing) return@post
                        currentGraph.dismiss()
                        val graph = page.graph
                        if (graph != null && graph.nodes.isNotEmpty()) showSavedMapGraph(page, graph)
                        else showBrainMap(page)
                    } else showBrainMap(page)
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingMap = false
                    setStatus(friendlyError(error))
                    if (currentGraph?.isShowing == true) {
                        if ((error as? GatewayException)?.status == 401) currentGraph.dismiss()
                        else android.widget.Toast.makeText(this, friendlyError(error), android.widget.Toast.LENGTH_LONG).show()
                    }
                    updateActivityControls()
                }
            }
        }
    }

    private fun showBrainMap(page: MobileBrainMapPage) {
        val rowView = page.storedRowView
        val isControlRow = rowView == "controls"
        val title = if (page.view == "rows") "Saved module rows"
            else if (isControlRow) page.row?.let { "Saved control row $it" } ?: "Saved controls" else "Brain Map"
        val builder = android.app.AlertDialog.Builder(this).setTitle(title).setNegativeButton("Close", null)
        val scope = page.regionId.takeUnless { it == "root" }
        val actions = page.records.map { item ->
            val target = item.storedRowTarget
            val listedRow = item.id.toIntOrNull()?.takeIf { it.toString() == item.id && it in 0 until (page.moduleRows ?: 0) }
            val fence = item.targetId?.takeIf { page.view == "rows" && Regex("^[a-f0-9]{64}$").matches(it) }
            val select: () -> Unit = {
                when {
                    item.kind == "detail" -> {
                        val text = android.widget.TextView(this).apply {
                            this.text = item.detail; setTextIsSelectable(true); setPadding(24, 16, 24, 16)
                            typeface = android.graphics.Typeface.MONOSPACE
                        }
                        val scroll = android.widget.ScrollView(this).apply { addView(text) }
                        AlertDialog.Builder(this).setTitle(item.label).setView(scroll)
                            .setNegativeButton("Back") { _, _ -> showBrainMap(page) }.show()
                    }
                    item.kind == "region" && item.id != page.regionId -> openBrainMap(item.id, view = "owners")
                    item.kind == "owner" && page.view == "owners" -> openBrainMap(scope, view = "owner", ownerId = item.id)
                    target != null -> openBrainMap(scope, view = target.view, moduleId = target.moduleId, row = 0)
                    listedRow != null && fence != null && page.moduleId != null && (item.kind == "module-row" || item.kind == "control-row") ->
                        openBrainMap(scope, view = if (item.kind == "control-row") "controls" else "connections",
                            moduleId = page.moduleId, row = listedRow, subjectId = fence)
                    item.kind == "pathway" && item.targetId != null ->
                        openBrainMap(scope, view = if (page.view == "combined") "combined-pathway" else "pathway", subjectId = item.targetId)
                    page.view == "aggregates" && item.kind == "aggregate" && item.targetId != null ->
                        openBrainMap(scope, view = "region-neurons", subjectId = item.targetId)
                    page.view == "activation-bands" && item.kind == "aggregate" && item.targetId != null ->
                        openBrainMap(scope, view = "activation-band", subjectId = item.targetId)
                    item.kind == "neuron" -> openBrainMap(scope, view = "synapses", subjectId = item.targetId ?: item.id)
                    item.kind == "assembly" -> openBrainMap(scope, view = "assembly-members", subjectId = item.targetId ?: item.id)
                    else -> showBrainMap(page)
                }
            }
            (if (item.kind == "detail") item.label else "${item.label}\n${item.detail}") to select.takeUnless { item.kind == "control" }
        }.toMutableList()
        actions += "Complete saved-source inspector" to { chooseSavedSourceInspection() }
        page.graph?.takeIf { !isControlRow && it.nodes.isNotEmpty() }?.let { graph ->
            actions.add(0, "Open " + graph.title.replaceFirstChar { it.lowercase() } to { showSavedMapGraph(page, graph) })
        }
        if (page.view == null) actions += "Inspect saved owners" to { openBrainMap(scope, view = "owners") }
        if (page.view == null) actions += "Inspect saved neurons" to { openBrainMap(view = "neurons") }
        if (page.view == null) actions += "Inspect saved assemblies" to { openBrainMap(view = "assemblies") }
        if (page.view == null) actions += "Inspect saved pathways" to { openBrainMap(view = "aggregates") }
        if (page.view == null) actions += "Inspect saved activation bands" to { openBrainMap(view = "activation-bands") }
        if (page.view == null) actions += "Read combined Brain Map" to { openBrainMap(view = "combined") }
        if (page.view == null) actions += "Watch live router activity" to { chooseRouterActivityRange() }
        if (page.view == "owner") actions += "Back to saved owners" to { openBrainMap(scope, view = "owners") }
        if (page.available && page.view == "assembly-members" && page.subjectId != null) {
            actions += "Inspect saved synapses for this assembly" to { openBrainMap(scope, view = "synapses", subjectId = page.subjectId) }
        }
        val row = page.row
        if (row != null && page.moduleId != null) {
            if (page.available && row in 0 until (page.moduleRows ?: 0)) {
                actions += "List saved rows" to {
                    openBrainMap(scope, view = "rows", moduleId = page.moduleId, subjectId = page.subjectId)
                }
                actions += (if (isControlRow) "Go to control row" else "Go to row") to { chooseStoredMapRow(page) }
            }
            if (row > 0) actions += (if (isControlRow) "Previous control row" else "Previous stored row") to {
                openBrainMap(scope, view = rowView, moduleId = page.moduleId, row = row - 1, subjectId = page.subjectId)
            }
            if (row < (page.moduleRows ?: 0) - 1) actions += (if (isControlRow) "Next control row" else "Next stored row") to {
                openBrainMap(scope, view = rowView, moduleId = page.moduleId, row = row + 1, subjectId = page.subjectId)
            }
        }
        if (page.view == null && scope != null) actions += "Whole Brain Map" to { openBrainMap() }
        if ((!page.available && page.view != null) || actions.isEmpty()) {
            builder.setMessage(page.reason.ifBlank {
                if (isControlRow) "No saved controls were found on this row." else "No regions or connections were found on this page."
            })
        } else {
            val labels = actions.map { it.first }.toTypedArray()
            val select = android.content.DialogInterface.OnClickListener { _, index -> actions[index].second?.invoke() }
            if (actions.any { it.second == null }) {
                val adapter = object : ArrayAdapter<String>(this, android.R.layout.select_dialog_item, labels) {
                    override fun areAllItemsEnabled() = false
                    override fun isEnabled(position: Int) = actions[position].second != null
                }
                builder.setAdapter(adapter, select)
            } else builder.setItems(labels, select)
        }
        if (page.view == null) builder.setNeutralButton("Inspect saved modules") { _, _ -> openBrainMap(scope, view = "modules") }
        else builder.setNeutralButton("Overview") { _, _ -> openBrainMap() }
        page.nextCursor?.let { cursor -> builder.setPositiveButton(if (isControlRow) "More controls" else "More") { _, _ ->
            openBrainMap(scope, cursor, page.view, page.moduleId, page.row, page.ownerId, page.subjectId)
        } }
        mapDialog = builder.show()
    }

    private fun chooseSavedSourceInspection() {
        val panel = android.widget.LinearLayout(this).apply { orientation = android.widget.LinearLayout.VERTICAL; setPadding(24, 12, 24, 12) }
        val source = android.widget.Spinner(this)
        val facet = android.widget.Spinner(this)
        val sources = listOf("catalog", "cortex", "substrate")
        source.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, sources)
        panel.addView(android.widget.TextView(this).apply { text = "Source / facet (same committed Studio reader)" })
        panel.addView(source); panel.addView(facet)
        val facets = mapOf("catalog" to listOf("all", "overview", "members", "owner"),
            "cortex" to listOf("modules", "rows", "elements", "links", "boundaries"),
            "substrate" to listOf("neurons", "assemblies", "synapses", "overview"))
        val inputs = mutableMapOf<String, android.widget.EditText>()
        fun applicableKeys() = listOf("regionId") + when (source.selectedItem.toString()) {
            "catalog" -> listOf("ownerId")
            "cortex" -> listOf("search", "group", "moduleId", "row", "offset")
            else -> listOf("search", "region", "connectedTo", "membersOf", "sourceRegion", "targetRegion", "activationBand", "zoom")
        }
        fun updateFacets() {
            facet.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, facets.getValue(source.selectedItem.toString()))
            inputs.forEach { (key, field) -> field.visibility = if (key in applicableKeys()) View.VISIBLE else View.GONE }
        }
        source.onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long) = updateFacets()
            override fun onNothingSelected(parent: android.widget.AdapterView<*>?) {}
        }
        updateFacets()
        listOf("regionId", "search", "group", "moduleId", "row", "offset", "ownerId", "region", "connectedTo", "membersOf", "sourceRegion", "targetRegion", "activationBand", "zoom").forEach { key ->
            inputs[key] = android.widget.EditText(this).apply {
                hint = key; isSingleLine = true; inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
                filters = arrayOf(android.text.InputFilter.LengthFilter(1024)); panel.addView(this)
            }
        }
        updateFacets()
        panel.addView(android.widget.TextView(this).apply {
            text = "Exact source filters; activationBand quiet/medium/high; zoom 0–1. Catalog region and substrate region are distinct. Results and full evidence/details are cursor-paged."
        })
        val scroll = android.widget.ScrollView(this).apply { addView(panel) }
        AlertDialog.Builder(this).setTitle("Complete saved-source inspector").setView(scroll).setNegativeButton("Cancel", null)
            .setPositiveButton("Inspect") { _, _ ->
                val filters = JSONObject().put("entity", source.selectedItem.toString()).put("facet", facet.selectedItem.toString())
                inputs.forEach { (key, input) -> if (key in applicableKeys()) input.text.toString().takeIf { it.isNotBlank() }?.let { filters.put(key, it) } }
                openBrainMap(view = "inspect", subjectId = filters.toString())
            }.show()
    }

    private fun showSavedMapGraph(page: MobileBrainMapPage, graph: MobileBrainMapGraph) {
        val gateway = client ?: return
        val brainId = selectedBrain?.id ?: return
        fun current() = client === gateway && selectedBrain?.id == brainId
        val graphScope = listOf(brainId, page.view, page.regionId, page.ownerId, page.subjectId, page.moduleId, page.row?.toString(), graph.kind)
        if (graphScope != savedMapGraphScope) {
            savedMapGraphScope = graphScope
            savedMapOrbit = SavedBrainMapOrbit()
        }
        val orbit = savedMapOrbit.takeIf { graph.kind == null || graph.kind == "combined" }
        val rendered = mapGraphPanel(page.records, graph, ::current, { view, id ->
            val region = page.regionId.takeUnless { it == "root" }
            if (view == "combined-pathway") {
                // Keep the combined graph open if the selected saved snapshot changed.
                openBrainMap(view = view, subjectId = id, currentGraph = mapDialog)
            } else {
                mapDialog?.dismiss()
                when (view) {
                    "owners" -> openBrainMap(id.takeUnless { it == "root" }, view = view)
                    "owner" -> openBrainMap(region, view = view, ownerId = id)
                    "connections" -> openBrainMap(region, view = view, moduleId = id, row = 0)
                    else -> openBrainMap(region, view = view, subjectId = id)
                }
            }
        }, orbit = orbit)
        val presentation = MapGraphPresentation(savedMapGraphZoom) { savedMapGraphZoom = it }
        presentation.showGraph(rendered)
        val scroller = ScrollView(this).apply {
            addView(presentation.view, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT))
        }
        val dialog = AlertDialog.Builder(this).setTitle(graph.title).setView(scroller)
            .setNegativeButton("Back") { _, _ -> if (current()) showBrainMap(page) }
        val nextMapPage = page.nextCursor?.takeIf { page.view == "combined" || page.view == "combined-pathway" }
        if (nextMapPage != null) dialog.setPositiveButton("Next map page", null)
        val shown = dialog.show()
        presentation.bindDialog(shown)
        if (nextMapPage != null) shown.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            if (current()) openBrainMap(cursor = nextMapPage, view = page.view, subjectId = page.subjectId, currentGraph = shown)
        }
        mapDialog = shown
    }

    private data class RenderedMapGraph(val description: LinearLayout, val diagram: View, val dimensions: View?,
        val resetRotation: (() -> Unit)?, val resize: (Int, Int) -> Unit)

    private inner class MapGraphPresentation(initialZoom: Int, val onZoom: (Int) -> Unit = {}) {
        private val state = BrainMapViewportState(initialZoom)
        private val viewport = BrainMapViewport(this@MainActivity, state)
        private val caption = TextView(this@MainActivity)
        private val slider = android.widget.SeekBar(this@MainActivity).apply { contentDescription = "Graph zoom" }
        private val expand = Button(this@MainActivity).apply { text = "Expand"; contentDescription = "Expand graph" }
        private val notes = FrameLayout(this@MainActivity)
        private val dimensions = FrameLayout(this@MainActivity)
        private var expanded = false
        private var resizeWindow: ((Boolean) -> Unit)? = null
        private var graph: RenderedMapGraph? = null
        val view = LinearLayout(this@MainActivity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(8), dp(20), dp(8))
            visibility = View.GONE
        }

        init {
            val reset = Button(this@MainActivity).apply { text = "Reset zoom"; contentDescription = "Reset graph zoom and pan" }
            view.addView(caption)
            view.addView(slider)
            view.addView(LinearLayout(this@MainActivity).apply {
                orientation = LinearLayout.HORIZONTAL
                addView(reset, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
                addView(expand, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            })
            view.addView(dimensions)
            view.addView(viewport, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, viewportHeight()))
            view.addView(notes)
            slider.min = BrainMapViewportState.MIN_ZOOM
            slider.max = BrainMapViewportState.MAX_ZOOM
            slider.progress = state.zoomPercent
            caption.text = "Graph zoom: ${state.zoomPercent}%"
            slider.setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
                override fun onStartTrackingTouch(seekBar: android.widget.SeekBar) = Unit
                override fun onStopTrackingTouch(seekBar: android.widget.SeekBar) = Unit
                override fun onProgressChanged(seekBar: android.widget.SeekBar, progress: Int, fromUser: Boolean) {
                    state.zoomTo(progress)
                    caption.text = "Graph zoom: ${state.zoomPercent}%"
                    onZoom(state.zoomPercent)
                    resizeGraph()
                }
            })
            reset.setOnClickListener {
                viewport.resetViewport()
                slider.progress = state.zoomPercent
                graph?.resetRotation?.invoke()
            }
            expand.setOnClickListener {
                expanded = !expanded
                expand.text = if (expanded) "Collapse" else "Expand"
                expand.contentDescription = if (expanded) "Collapse graph" else "Expand graph"
                resizeWindow?.invoke(expanded)
                viewport.layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, viewportHeight())
                if (graph == null && !expanded) view.visibility = View.GONE
            }
            viewport.addOnLayoutChangeListener { _, left, _, right, _, oldLeft, _, oldRight, _ ->
                if (right - left != oldRight - oldLeft) resizeGraph()
            }
        }

        private fun viewportHeight(): Int {
            val screen = resources.configuration.screenHeightDp
            return dp(if (expanded) (screen * 0.68f).roundToInt().coerceAtLeast(120)
                else (screen * 0.42f).roundToInt().coerceIn(96, 360))
        }

        private fun resizeGraph() = graph?.resize?.invoke(state.zoomPercent, viewport.width.takeIf { it > 0 } ?: dp(280))

        fun bindDialog(dialog: AlertDialog) {
            val window = dialog.window ?: return
            val compactWidth = window.attributes.width
            val compactHeight = window.attributes.height
            resizeWindow = { useScreen ->
                if (useScreen) window.setLayout(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT)
                else window.setLayout(compactWidth, compactHeight)
            }
        }

        fun showGraph(rendered: RenderedMapGraph?) {
            graph = rendered
            viewport.removeAllViews()
            notes.removeAllViews()
            dimensions.removeAllViews()
            viewport.visibility = if (rendered == null) View.GONE else View.VISIBLE
            view.visibility = if (rendered != null || expanded) View.VISIBLE else View.GONE
            if (rendered != null) {
                viewport.addView(rendered.diagram)
                notes.addView(rendered.description)
                rendered.dimensions?.let { dimensions.addView(it) }
                resizeGraph()
            }
        }
    }

    private fun mapGraphPanel(records: List<MobileBrainMapRecord>, graph: MobileBrainMapGraph,
        current: () -> Boolean, open: (String, String) -> Unit, selected: String? = null,
        orbit: SavedBrainMapOrbit? = null, select: (String) -> Unit = {}): RenderedMapGraph {
        var rowHeight = dp(48)
        var scale = 1f
        val positions = graph.nodes.mapIndexed { i, node -> node.id to (i + 0.5f) }.toMap()
        val panel = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val details = TextView(this).apply { accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE }
        val drillDown = Button(this).apply { visibility = View.GONE }
        val pathways = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        if (graph.kind == "live-router") panel.addView(TextView(this).apply {
            text = "Live router graph · Highlighted channels fired in the latest recorded frame. Transmission does not imply firing."
        })
        if (graph.kind == null) panel.addView(TextView(this).apply { text = "Solid: contains · Dashed: bridge" })
        else { panel.addView(details); panel.addView(drillDown); panel.addView(pathways) }
        val diagram = FrameLayout(this)
        val flat = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        diagram.addView(flat, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        val paint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
            style = android.graphics.Paint.Style.STROKE
            color = TextView(this@MainActivity).currentTextColor
            strokeWidth = resources.displayMetrics.density * 1.5f
        }
        val dash = android.graphics.DashPathEffect(floatArrayOf(dp(4).toFloat(), dp(3).toFloat()), 0f)
        val lines = object : android.view.View(this) {
            override fun onDraw(canvas: android.graphics.Canvas) {
                val right = width.toFloat()
                for (edge in graph.edges) {
                    val from = (positions[edge.source] ?: continue) * rowHeight
                    val to = (positions[edge.target] ?: continue) * rowHeight
                    val bridge = edge.kind == "bridge"
                    val gutter = dp(if (bridge) 5 else 24) * scale
                    val loop = if (from == to) dp(20) * scale else 0f
                    val path = android.graphics.Path().apply {
                        moveTo(right, from)
                        cubicTo(gutter, from - loop, gutter, to + loop, right, to)
                    }
                    paint.pathEffect = if (bridge) dash else null
                    canvas.drawPath(path, paint)
                    val back = right - dp(6)
                    val tip = right - dp(1)
                    paint.pathEffect = null
                    canvas.drawLine(back, to - dp(3), tip, to, paint)
                    canvas.drawLine(tip, to, back, to + dp(3), paint)
                }
            }
        }.apply { importantForAccessibility = android.view.View.IMPORTANT_FOR_ACCESSIBILITY_NO }
        flat.addView(lines, LinearLayout.LayoutParams(dp(54), rowHeight * graph.nodes.size))
        val nodes = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val labels = mutableListOf<Pair<Button, Float>>()
        var restore: Button? = null
        graph.nodes.forEach { node ->
            nodes.addView(Button(this).apply {
                text = node.label
                if (node.fired) setTypeface(typeface, Typeface.BOLD)
                if (node.id == (orbit?.selectedId ?: selected)) restore = this
                labels.add(this to textSize)
                setSingleLine(true)
                ellipsize = android.text.TextUtils.TruncateAt.END
                setOnClickListener {
                    if (!current()) return@setOnClickListener
                    if (graph.kind == null) {
                        open("owners", node.id)
                    } else {
                        orbit?.selectedId = node.id
                        if (orbit != null) for ((index, item) in labels.withIndex()) {
                            val active = graph.nodes[index].id == node.id
                            item.first.isSelected = active
                            if (orbit.enabled && graph.nodes.size > 24) item.first.text = if (active) node.label else "●"
                        }
                        select(node.id)
                        val related = graph.edges.filter { edge -> edge.source == node.id || edge.target == node.id }
                            .mapNotNull { edge -> edge.recordId }.toSet()
                        val visibleRecords = records.filter { it.id in related || it.kind == "aggregate" && it.id == node.id }
                        details.text = (listOfNotNull(node.label, node.detail) + visibleRecords
                            .map { "${it.label} — ${it.detail}" }).joinToString("\n")
                        pathways.removeAllViews()
                        visibleRecords.filter { it.kind == "pathway" && it.targetId != null }.forEach { record ->
                            pathways.addView(Button(this@MainActivity).apply {
                                text = "Open pathway: ${record.label}"
                                setOnClickListener {
                                    if (current()) record.targetId?.let { open(if (graph.kind == "combined") "combined-pathway" else "pathway", it) }
                                }
                            })
                        }
                        val action = node.action
                        val title = when (action) {
                            "synapses" -> "Open selected neuron"
                            "assembly-members" -> "Open selected assembly"
                            "activation-band" -> "Open selected activation band"
                            "region-neurons" -> if (node.targetId != null) "Open saved region neurons" else null
                            "owners" -> "Open region owners"
                            "owner" -> "Open selected owner"
                            "connections" -> "Open stored connections"
                            else -> null
                        }
                        drillDown.visibility = if (title == null) View.GONE else View.VISIBLE
                        drillDown.text = title.orEmpty()
                        drillDown.setOnClickListener {
                            if (current() && action != null && title != null) open(action, node.targetId ?: node.id)
                        }
                    }
                }
            }, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, rowHeight))
        }
        flat.addView(nodes, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        if (graph.kind != null) restore?.performClick()
        var points = emptyMap<String, SavedBrainMapOrbit.Point>()
        val spatialLines = object : View(this) {
            override fun onDraw(canvas: android.graphics.Canvas) {
                for (edge in graph.edges) {
                    val from = points[edge.source] ?: continue
                    val to = points[edge.target] ?: continue
                    val x = (from.x * width).toFloat(); val y = (from.y * height).toFloat()
                    val tx = (to.x * width).toFloat(); val ty = (to.y * height).toFloat()
                    val loop = edge.source == edge.target
                    val mx = (x + tx) / 2
                    val my = if (loop) y - dp(26) * scale else (y + ty) / 2
                    val route = android.graphics.Path().apply {
                        moveTo(x, y)
                        if (loop) {
                            quadTo(x - dp(22), my, mx, my)
                            quadTo(x + dp(22), my, x, y)
                        } else lineTo(tx, ty)
                    }
                    paint.pathEffect = if (edge.kind == "bridge") dash else null
                    canvas.drawPath(route, paint)
                    paint.pathEffect = null
                    val dx = if (loop) 1f else tx - x
                    val dy = if (loop) 0f else ty - y
                    val length = kotlin.math.hypot(dx, dy).coerceAtLeast(1f)
                    val ux = dx / length; val uy = dy / length
                    canvas.drawLine(mx - ux * dp(6) - uy * dp(3), my - uy * dp(6) + ux * dp(3), mx, my, paint)
                    canvas.drawLine(mx - ux * dp(6) + uy * dp(3), my - uy * dp(6) - ux * dp(3), mx, my, paint)
                }
            }
        }.apply { importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO; visibility = View.GONE }
        if (orbit != null) diagram.addView(spatialLines, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        var previousZoom = 100
        var previousWidth = dp(280)
        fun resize(percent: Int, viewportWidth: Int) {
            previousZoom = percent
            previousWidth = viewportWidth
            scale = percent / 100f
            rowHeight = (dp(48) * scale).roundToInt()
            val is3D = orbit?.enabled == true
            val width = (maxOf(viewportWidth, dp(if (is3D) 360 else 240)) * scale).roundToInt()
            val height = if (is3D) (dp(320) * scale).roundToInt() else rowHeight * graph.nodes.size
            diagram.layoutParams = FrameLayout.LayoutParams(width, height)
            flat.visibility = if (is3D) View.GONE else View.VISIBLE
            spatialLines.visibility = if (is3D) View.VISIBLE else View.GONE
            if (is3D && orbit != null) {
                points = graph.nodes.associate { it.id to orbit.point(it.id) }
                val dense = graph.nodes.size > 24
                val buttonWidth = minOf(width / 2, dp(if (dense) 54 else 132))
                val buttonHeight = minOf(height, dp(44))
                labels.forEachIndexed { index, (button, fontSize) ->
                    val node = graph.nodes[index]
                    val point = points.getValue(node.id)
                    val placement = FrameLayout.LayoutParams(buttonWidth, buttonHeight).apply {
                        leftMargin = ((point.x * width).roundToInt() - buttonWidth / 2).coerceIn(0, width - buttonWidth)
                        topMargin = ((point.y * height).roundToInt() - buttonHeight / 2).coerceIn(0, height - buttonHeight)
                    }
                    if (button.parent !== diagram) { nodes.removeView(button); diagram.addView(button, placement) }
                    else button.layoutParams = placement
                    button.translationZ = dp(2) * (point.depth + 1).toFloat()
                    button.contentDescription = node.label
                    button.text = if (dense && orbit.selectedId != node.id) "●" else node.label
                    button.setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX, fontSize * scale.coerceIn(0.7f, 1.35f))
                }
                spatialLines.invalidate()
            } else {
                lines.layoutParams = LinearLayout.LayoutParams((dp(54) * scale).roundToInt(), height)
                labels.forEachIndexed { index, (button, fontSize) ->
                    val placement = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, rowHeight)
                    if (button.parent !== nodes) { diagram.removeView(button); nodes.addView(button, placement) }
                    else button.layoutParams = placement
                    button.translationZ = 0f
                    button.contentDescription = null
                    button.text = graph.nodes[index].label
                    button.setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX, fontSize * scale)
                }
                lines.invalidate()
            }
        }
        val resetRotation: (() -> Unit)? = orbit?.let { camera -> { camera.resetRotation(); resize(previousZoom, previousWidth) } }
        val dimensions = orbit?.let { camera ->
            LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                val modes = android.widget.RadioGroup(this@MainActivity).apply { orientation = LinearLayout.HORIZONTAL }
                val flatMode = android.widget.RadioButton(this@MainActivity).apply { id = View.generateViewId(); text = "2D" }
                val spatialMode = android.widget.RadioButton(this@MainActivity).apply { id = View.generateViewId(); text = "3D" }
                modes.addView(flatMode); modes.addView(spatialMode)
                modes.check(if (camera.enabled) spatialMode.id else flatMode.id)
                addView(modes)
                val rotations = LinearLayout(this@MainActivity).apply { orientation = LinearLayout.HORIZONTAL }
                fun rotation(icon: String, label: String, turn: () -> Unit) {
                    rotations.addView(Button(this@MainActivity).apply {
                        text = icon; contentDescription = label
                        minWidth = 0; minimumWidth = 0; setPadding(0, 0, 0, 0)
                        setOnClickListener { if (current()) turn() }
                    }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
                }
                fun turn(dx: Double, dy: Double) { camera.rotate(dx, dy); resize(previousZoom, previousWidth) }
                rotation("←", "Rotate graph left") { turn(-0.25, 0.0) }
                rotation("→", "Rotate graph right") { turn(0.25, 0.0) }
                rotation("↑", "Rotate graph up") { turn(0.0, -0.25) }
                rotation("↓", "Rotate graph down") { turn(0.0, 0.25) }
                rotation("↺", "Reset rotation") { resetRotation?.invoke() }
                addView(rotations)
                val note = TextView(this@MainActivity).apply {
                    text = "3D positions show layout, not anatomy or activity. Use 2D to browse a dense map as a list."
                }
                addView(note)
                fun updateMode() { rotations.visibility = if (camera.enabled) View.VISIBLE else View.GONE; note.visibility = rotations.visibility }
                updateMode()
                modes.setOnCheckedChangeListener { _, checked ->
                    if (current()) { camera.enabled = checked == spatialMode.id; updateMode(); resize(previousZoom, previousWidth) }
                }
            }
        }
        return RenderedMapGraph(panel, diagram, dimensions, resetRotation, ::resize)
    }

    private fun chooseStoredMapRow(page: MobileBrainMapPage) {
        val gateway = client ?: return
        val brainId = selectedBrain?.id ?: return
        val moduleId = page.moduleId ?: return
        val count = page.moduleRows?.takeIf { it > 0 } ?: return
        val row = page.row?.takeIf { it in 0 until count } ?: return
        val rowView = page.storedRowView
        val isControlRow = rowView == "controls"
        val label = "${if (isControlRow) "Stored control row" else "Stored row"} (0–${count - 1})"
        val goTo = if (isControlRow) "Go to control row" else "Go to row"
        val input = EditText(this).apply {
            hint = label; contentDescription = label; inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setSingleLine(true); setText(row.toString()); selectAll()
        }
        val dialog = AlertDialog.Builder(this).setTitle(goTo).setView(input)
            .setNegativeButton("Back") { _, _ -> if (client === gateway && selectedBrain?.id == brainId) showBrainMap(page) }
            .setPositiveButton(goTo, null).create()
        mapDialog = dialog
        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            if (client !== gateway || selectedBrain?.id != brainId) { dialog.dismiss(); return@setOnClickListener }
            val target = input.text.toString().toIntOrNull()
            if (target == null || target !in 0 until count) { input.error = label; return@setOnClickListener }
            dialog.dismiss()
            openBrainMap(page.regionId.takeUnless { it == "root" }, view = rowView, moduleId = moduleId, row = target, subjectId = page.subjectId)
        }
    }

    private fun resetInstanceControls() {
        instanceDialog?.dismiss()
        instanceDialog = null
        checkingInstance = false
        evolutionRequestId++
        agentRequestId++
        brainSettingsRequestId++
        resourceSettingsRequestId++
        acceleratorSettingsRequestId++
        galleryEpoch++
        pendingGallerySave?.file?.delete()
        pendingGallerySave = null
    }

    private fun inspectInstance(state: MobileInstanceState? = null) {
        val gateway = client ?: return
        val brainId = selectedBrain?.takeIf { it.readiness == "ready" }?.id ?: return
        val operation = state?.operation
        if (checkingInstance || operation != null && (chatActive || learningActive)) return
        checkingInstance = true
        updateActivityControls()
        executor.execute {
            try {
                val current = gateway.instanceState(brainId, operation, state?.revision)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingInstance = false
                    updateActivityControls()
                    if (operation == null) showInstanceState(current)
                    else setStatus(current.status ?: "Brain ${current.phase}.")
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingInstance = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun showInstanceState(state: MobileInstanceState) {
        val body = listOfNotNull("Host state: ${state.phase}",
            state.minimumContextTokens?.let { "Minimum context: $it tokens" },
            state.status, if (state.canResume) "A saved reply is available to resume." else null) + state.reconnect
        val builder = android.app.AlertDialog.Builder(this).setTitle("Brain controls")
            .setMessage(body.joinToString("\n\n"))
            .setNegativeButton("Close", null)
            .setNeutralButton("More") { _, _ -> showAdditionalBrainControls() }
        if (!chatActive && !learningActive) when (state.operation) {
            "load" -> builder.setPositiveButton("Load") { _, _ -> inspectInstance(state) }
            "unload" -> builder.setPositiveButton("Unload…") { _, _ ->
                instanceDialog = android.app.AlertDialog.Builder(this).setTitle("Unload this brain on Studio?")
                    .setMessage("The host waits for a safe boundary and keeps saved work.")
                    .setPositiveButton("Unload") { _, _ -> inspectInstance(state) }
                    .setNegativeButton("Cancel", null).show()
            }
        }
        instanceDialog = builder.show()
    }

    private fun canChangeRecoveryPoints(): Boolean =
        !chatActive && !learningActive && queuedMessages.isEmpty() && draftTaskFiles.isEmpty()

    private fun showAdditionalBrainControls() {
        val agentBrainId = selectedBrain?.id
        android.app.AlertDialog.Builder(this).setTitle("Brain controls")
            .setItems(arrayOf("RAM & context", "Recovery Points", "Training & Evolution", "Export backup…", "Pending tool reviews", "Accelerators", "Brain settings", "Agents & native forks", "Generated media", "Plugins and tool permissions")) { _, selection ->
                when (selection) {
                    0 -> openResourceSettings()
                    1 -> openRecoveryPoints()
                    2 -> selectedBrain?.id?.let { openEvolution(it) }
                    3 -> chooseBackupExport()
                    4 -> openOutstandingToolReview()
                    5 -> openAccelerators()
                    6 -> openBrainSettings()
                    7 -> agentBrainId?.let { openAgentStatus(it) }
                    8 -> openGeneratedGallery()
                    9 -> openAccessControls()
                }
            }.setNegativeButton("Close", null).show()
    }

    private fun openAgentStatus(brainId: String, intent: MobileAgentIntent? = null) {
        val gateway = client ?: return
        if (selectedBrain?.id != brainId || selectedBrain?.readiness != "ready" || checkingInstance) return
        val requestId = ++agentRequestId
        checkingInstance = true
        updateActivityControls()
        if (intent is MobileAgentIntent.CreateFork) setStatus("Saving the native fork on Studio…")
        executor.execute {
            var receipt: String? = null
            try {
                receipt = intent?.let { gateway.controlAgent(brainId, it) }
                val saved = gateway.agentStatus(brainId)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != agentRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    receipt?.let { setStatus(it) }
                    showAgentStatus(saved)
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != agentRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    setStatus(receipt?.let { "$it Could not refresh the list." } ?: friendlyError(error))
                    if (intent != null && receipt == null) {
                        val builder = AlertDialog.Builder(this).setTitle("Agent request not confirmed")
                            .setMessage(friendlyError(error))
                            .setNegativeButton("Close", null)
                            .setNeutralButton("Refresh status") { _, _ -> openAgentStatus(brainId) }
                        if (intent !is MobileAgentIntent.CreateFork && intent !is MobileAgentIntent.ConfirmMerge && intent !is MobileAgentIntent.StopMerge)
                            builder.setPositiveButton("Retry same request") { _, _ -> openAgentStatus(brainId, intent) }
                        instanceDialog = builder.show()
                    }
                }
            }
        }
    }

    private fun showAgentStatus(saved: MobileAgentStatus) {
        val rows = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(10), dp(24), dp(4))
        }
        fun line(value: String, heading: Boolean = false) {
            rows.addView(TextView(this).apply {
                text = value
                setPadding(0, dp(if (heading) 14 else 4), 0, dp(3))
                if (heading) setTypeface(typeface, Typeface.BOLD)
            })
        }
        fun action(label: String, onClick: () -> Unit) {
            rows.addView(Button(this).apply {
                text = label
                setOnClickListener {
                    if (selectedBrain?.id == saved.brainId) {
                        instanceDialog?.dismiss()
                        onClick()
                    }
                }
            })
        }
        line("Queue a task on a native fork or review a separate learned-state merge. Helper starts and tool approvals stay in Studio.")
        line("Native forks", true)
        saved.forkReview?.let { review ->
            action("Review & create fork") { editForkName(saved.brainId, review) }
        }
        if (saved.native.isEmpty()) line("No native forks for this brain.")
        for (fork in saved.native) {
            line("${fork.name} · ${fork.state}")
            if (saved.canMessage) action("Queue task on ${fork.name}") { editNativeMessage(saved.brainId, fork) }
            if (saved.canReviewMerge && saved.jobs.none { it.childId == fork.id && it.kind == "merge" &&
                    it.state in listOf("queued", "previewing", "applying", "interrupted") }) {
                action("Review merge for ${fork.name}") { reviewAgentMerge(saved.brainId, fork.id) }
            }
        }
        if (!saved.canMessage && saved.native.isNotEmpty()) line("Fork tasks are disabled for this brain on Studio.")
        val names = saved.native.associate { it.id to it.name }
        line("Recent native jobs", true)
        if (saved.jobs.isEmpty()) line("No saved native jobs.")
        for (job in saved.jobs) {
            val child = names[job.childId] ?: job.childId
            val shortId = job.id.take(8)
            line("${job.label} · $child · ${job.state}\n${job.updatedAt} · $shortId")
            if (job.canStop) action(if (job.kind == "merge") "Stop merge $shortId" else "Stop task $shortId") {
                if (job.kind == "merge")
                    confirmAgentAction(saved.brainId, "Stop this merge?", "Stop the merge from “$child” on Studio before apply?",
                        MobileAgentIntent.StopMerge(job.id))
                else confirmAgentAction(saved.brainId, "Stop this task?", "Stop task $shortId on “$child” in Studio?",
                    MobileAgentIntent.StopMessage(job.id))
            }
        }
        line("Recent external helpers", true)
        if (saved.helpers.isEmpty()) line("No saved helpers.")
        for (helper in saved.helpers) {
            line("${helper.label} · ${helper.state}\n${helper.updatedAt}")
            if (helper.canStop) action("Stop ${helper.label}") {
                confirmAgentAction(saved.brainId, "Stop this helper?", "Stop ${helper.label} on Studio?",
                    MobileAgentIntent.StopHelper(helper.id))
            }
        }
        instanceDialog = AlertDialog.Builder(this).setTitle("Agents & native forks").setView(ScrollView(this).apply { addView(rows) })
            .setNegativeButton("Close", null).setNeutralButton("Refresh") { _, _ -> openAgentStatus(saved.brainId) }.show()
    }

    private fun reviewAgentMerge(brainId: String, childId: String) {
        val gateway = client ?: return
        if (selectedBrain?.id != brainId || checkingInstance) return
        val requestId = ++agentRequestId
        checkingInstance = true
        updateActivityControls()
        setStatus("Preparing the exact merge review on Studio…")
        executor.execute {
            try {
                val review = gateway.reviewAgentMerge(brainId, childId)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != agentRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    if (review.canApply) confirmAgentAction(brainId, "Queue learned-state merge?",
                        "Merge from “${review.sourceName}” into “${review.targetName}” on Studio?\n\n${review.scope}\n" +
                            "The fork is kept and weights are not averaged. Stop is unavailable once applying begins.",
                        MobileAgentIntent.ConfirmMerge(review.id, review.childId))
                    else setStatus(if (review.conflicts > 0L) "Studio found merge conflicts. Review them on Studio; no merge was queued."
                        else "Studio found no transferable learned state. No merge was queued.")
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != agentRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun editForkName(brainId: String, review: MobileNativeForkReview, draft: String = "") {
        val input = EditText(this).apply { hint = "Native fork name"; isSingleLine = true; setText(draft) }
        val dialog = AlertDialog.Builder(this).setTitle("Name the saved fork").setView(input)
            .setNegativeButton("Cancel") { _, _ -> openAgentStatus(brainId) }
            .setPositiveButton("Review", null).show()
        instanceDialog = dialog
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val name = input.text.toString().trim()
            if (name.isBlank() || name.length > 120 || name.any { it.code < 32 || it.code == 127 }) {
                input.error = "Enter a fork name of up to 120 characters."
                return@setOnClickListener
            }
            if (selectedBrain?.id != brainId) return@setOnClickListener
            val source = selectedBrain?.name ?: brainId
            dialog.dismiss()
            confirmAgentAction(brainId, "Create saved fork?", "Create “$name” from “$source” on Studio? The new fork will not load or start a task.",
                MobileAgentIntent.CreateFork(review.id, name)) {
                if (selectedBrain?.id == brainId) editForkName(brainId, review, name)
            }
        }
    }

    private fun editNativeMessage(brainId: String, fork: MobileNativeFork, previous: MobileAgentIntent.Message? = null) {
        val input = EditText(this).apply { hint = "Fork task instructions"; minLines = 3; gravity = Gravity.TOP; setText(previous?.text.orEmpty()) }
        val dialog = AlertDialog.Builder(this).setTitle("Task on ${fork.name}").setView(input)
            .setNegativeButton("Cancel") { _, _ -> openAgentStatus(brainId) }.setPositiveButton("Review", null).show()
        instanceDialog = dialog
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val text = input.text.toString().trim()
            if (text.isEmpty() || '\u0000' in text || text.encodeToByteArray().size > 4096) {
                input.error = "Enter nonempty task instructions of up to 4096 UTF-8 bytes."
                return@setOnClickListener
            }
            dialog.dismiss()
            val intent = MobileAgentIntent.Message(fork.id, previous?.takeIf { it.text == text }?.requestId ?: UUID.randomUUID().toString(), text)
            confirmAgentAction(brainId, "Queue fork task?", "Queue a task on “${fork.name}” in Studio? It can load the fork when resources are ready. No merge starts.\n\n$text", intent) {
                if (selectedBrain?.id == brainId) editNativeMessage(brainId, fork, intent)
            }
        }
    }

    private fun confirmAgentAction(brainId: String, title: String, detail: String, intent: MobileAgentIntent,
        onCancel: () -> Unit = { openAgentStatus(brainId) }) {
        val label = when (intent) {
            is MobileAgentIntent.CreateFork -> "Create saved fork"
            is MobileAgentIntent.Message -> "Queue task"
            is MobileAgentIntent.ConfirmMerge -> "Queue merge"
            else -> "Stop"
        }
        instanceDialog = AlertDialog.Builder(this).setTitle(title).setMessage(detail)
            .setNegativeButton("Cancel") { _, _ -> onCancel() }
            .setPositiveButton(label) { _, _ -> openAgentStatus(brainId, intent) }.show()
    }

    private fun openEvolution(brainId: String, intent: MobileEvolutionIntent? = null) {
        val gateway = client ?: return
        if (selectedBrain?.id != brainId || selectedBrain?.readiness != "ready" || checkingInstance) return
        val stop = (intent as? MobileEvolutionIntent.Control)?.action == MobileEvolutionAction.STOP
        if (intent != null && !stop && (chatActive || learningActive || queuedMessages.isNotEmpty())) return
        val requestId = ++evolutionRequestId
        checkingInstance = true
        updateActivityControls()
        executor.execute {
            try {
                val status = intent?.let { gateway.evolveOnHost(brainId, it) }
                val runs = gateway.evolutionRuns(brainId)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != evolutionRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    status?.let { setStatus(it) }
                    showEvolutionRuns(brainId, runs)
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != evolutionRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun showEvolutionRuns(brainId: String, runs: List<MobileEvolutionRun>) {
        val entries = listOf("Start an isolated run…") + runs.map { "${it.title} · ${it.stateLabel}\n${it.createdAt} · ${it.runId.take(8)}" }
        instanceDialog = android.app.AlertDialog.Builder(this).setTitle("Training & Evolution")
            .setItems(entries.toTypedArray()) { _, index ->
                if (index == 0) chooseEvolutionMode(brainId) else reviewEvolutionRun(brainId, runs[index - 1])
            }.setNeutralButton("Refresh") { _, _ -> openEvolution(brainId) }.setNegativeButton("Close", null).show()
    }

    private fun chooseEvolutionMode(brainId: String) {
        if (chatActive || learningActive || queuedMessages.isNotEmpty()) {
            setStatus("Finish this brain’s current work before starting Evolution.")
            return
        }
        val modes = MobileEvolutionMode.entries
        instanceDialog = android.app.AlertDialog.Builder(this).setTitle("Start an isolated run")
            .setItems(modes.map { it.label }.toTypedArray()) { _, index ->
                val mode = modes[index]
                if (mode == MobileEvolutionMode.NAP) confirmEvolution(brainId, MobileEvolutionIntent.Start(mode))
                else editEvolutionInput(brainId, mode)
            }.setNegativeButton("Cancel", null).show()
    }

    private fun editEvolutionInput(brainId: String, mode: MobileEvolutionMode) {
        val objective = EditText(this).apply { hint = "Objective"; isSingleLine = true }
        val example = EditText(this).apply { hint = "Training text"; minLines = 3; gravity = Gravity.TOP }
        val fields = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(objective)
            if (mode == MobileEvolutionMode.TRAIN) addView(example)
        }
        val dialog = android.app.AlertDialog.Builder(this).setTitle(mode.label).setView(fields)
            .setNegativeButton("Cancel", null).setPositiveButton("Review", null).show()
        instanceDialog = dialog
        dialog.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val goal = objective.text.toString().trim()
            val text = example.text.toString().trim()
            if (goal.isEmpty() || goal.encodeToByteArray().size > 512) { objective.error = "Enter up to 512 bytes."; return@setOnClickListener }
            if (mode == MobileEvolutionMode.TRAIN && (text.isEmpty() || text.encodeToByteArray().size > 16_384)) {
                example.error = "Enter up to 16 KiB of text."; return@setOnClickListener
            }
            dialog.dismiss()
            confirmEvolution(brainId, MobileEvolutionIntent.Start(mode, goal, text))
        }
    }

    private fun reviewEvolutionRun(brainId: String, run: MobileEvolutionRun) {
        val info = "${run.stateLabel} · ${run.runId.take(8)}" + when (run.evaluationPassed) {
            true -> "\nProtected evaluation passed."
            false -> "\nProtected evaluation did not pass."
            null -> ""
        }
        val builder = android.app.AlertDialog.Builder(this).setTitle("${run.title} run").setNegativeButton("Close", null)
        if (run.actions.isEmpty()) builder.setMessage(info)
        else builder.setItems((listOf(info) + run.actions.map { it.label }).toTypedArray()) { _, index ->
            if (index > 0) confirmEvolution(brainId, MobileEvolutionIntent.Control(run.actions[index - 1], run))
        }
        instanceDialog = builder.setNeutralButton("Saved runs") { _, _ -> openEvolution(brainId) }.show()
    }

    private fun confirmEvolution(brainId: String, intent: MobileEvolutionIntent) {
        val (label, details) = when (intent) {
            is MobileEvolutionIntent.Start -> "Start ${intent.mode.label} on Studio" to
                if (intent.mode == MobileEvolutionMode.NAP) "Run Nap using the current brain and previously registered evaluation data. Nothing is installed by this step."
                else "${intent.mode.label} for “${intent.objective}” in an isolated candidate. Nothing is installed by this step."
            is MobileEvolutionIntent.Control -> {
                val target = "${intent.run.title} run ${intent.run.runId.take(8)}."
                intent.action.label to when (intent.action) {
                    MobileEvolutionAction.STOP -> "Stop the exact $target"
                    MobileEvolutionAction.INSTALL -> "Apply the exact candidate from $target Studio requires protected evaluation to pass before installation."
                    MobileEvolutionAction.ROLLBACK -> "Restore the verified state before installation of $target"
                }
            }
        }
        instanceDialog = android.app.AlertDialog.Builder(this).setTitle(label).setMessage(details)
            .setNegativeButton("Cancel", null).setPositiveButton("Confirm") { _, _ -> openEvolution(brainId, intent) }.show()
    }

    private fun showBuildOnHost() {
        val gateway = client ?: return
        if (buildingOnHost || copyingBackup || chatActive || learningActive) return
        val ids = listOf("mini", "basic", "standard", "ultra")
        val presets = listOf("0.10", "0.30", "0.55")
        val layout = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            setPadding(24, 8, 24, 8)
        }
        val name = EditText(this).apply { hint = "Brain name"; isSingleLine = true }
        val architecture = Spinner(this).apply {
            contentDescription = "Architecture"
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item,
                listOf("Mini · LittleBit", "Basic · plain ternary", "Standard · adaptive connections", "Ultra · expanded neural architecture"))
            setSelection(3)
        }
        val bpw = Spinner(this).apply {
            visibility = View.GONE
            contentDescription = "Mini bits per weight"
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, presets.map { "$it BPW" })
            setSelection(1)
        }
        architecture.onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long) {
                bpw.visibility = if (position == 0) View.VISIBLE else View.GONE
            }
            override fun onNothingSelected(parent: android.widget.AdapterView<*>?) = Unit
        }
        val personalized = android.widget.Switch(this).apply { text = "Personalized"; isChecked = true }
        layout.addView(name); layout.addView(architecture); layout.addView(bpw); layout.addView(personalized)
        layout.addView(TextView(this).apply {
            text = "Studio sizes and builds the brain on its host with its starter material and enabled personalization."
        })
        val materialLabel = TextView(this)
        buildMaterialLabel = materialLabel
        layout.addView(materialLabel)
        layout.addView(Button(this).apply {
            text = "Add Build files"
            setOnClickListener { chooseBuildFiles() }
        })
        layout.addView(Button(this).apply {
            text = "Remove a Build file"
            setOnClickListener { chooseBuildFileToRemove() }
        })
        refreshBuildMaterialLabel()
        val dialog = android.app.AlertDialog.Builder(this).setTitle("New brain").setView(layout)
            .setNegativeButton("Cancel", null).setPositiveButton("Build on Studio", null).show()
        dialog.setOnDismissListener { if (buildMaterialLabel === materialLabel) buildMaterialLabel = null }
        dialog.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val cleaned = name.text.toString().trim()
            if (cleaned.isEmpty() || cleaned.length > 120) { name.error = "Enter a valid brain name."; return@setOnClickListener }
            if (preparingBuildFiles) return@setOnClickListener
            val type = ids.getOrNull(architecture.selectedItemPosition) ?: return@setOnClickListener
            val packing = if (type == "mini") presets.getOrNull(bpw.selectedItemPosition) else null
            dialog.dismiss()
            buildOnHost(gateway, cleaned, type, packing, personalized.isChecked)
        }
        if (!preparingBuildFiles) {
            preparingBuildFiles = true
            refreshBuildMaterialLabel()
            executor.execute {
                try {
                    val selections = gateway.listBuildMaterials()
                    main.post {
                        if (client !== gateway) return@post
                        buildMaterials.clear()
                        buildMaterials.addAll(selections)
                        preparingBuildFiles = false
                        refreshBuildMaterialLabel()
                    }
                } catch (error: Exception) {
                    main.post {
                        if (client !== gateway) return@post
                        preparingBuildFiles = false
                        refreshBuildMaterialLabel()
                        android.widget.Toast.makeText(this, friendlyError(error), android.widget.Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
    }

    private fun showMergeOnHost() {
        val gateway = client ?: return
        val candidates = brains.filter { it.readiness == "ready" && it.architectureChoice != null }
        if (mergingOnHost || candidates.size < 2) { openMergeOperations(); return }
        if (buildingOnHost || copyingBackup || chatActive || learningActive) return
        val selected = linkedSetOf<Int>()
        val dialog = android.app.AlertDialog.Builder(this).setTitle("Parents · same architecture")
            .setMultiChoiceItems(candidates.map { it.displayName }.toTypedArray(), null) { view, index, checked ->
                if (checked) {
                    val family = selected.firstOrNull()?.let { candidates[it].architectureChoice }
                    if (family != null && candidates[index].architectureChoice != family) {
                        (view as android.app.AlertDialog).listView.setItemChecked(index, false)
                        android.widget.Toast.makeText(this, "Choose parents of the same architecture.", android.widget.Toast.LENGTH_SHORT).show()
                    } else selected.add(index)
                } else selected.remove(index)
            }
            .setNegativeButton("Cancel", null).setNeutralButton("Saved merges") { _, _ -> openMergeOperations() }
            .setPositiveButton("Review Merge", null).show()
        dialog.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            if (selected.size < 2) {
                android.widget.Toast.makeText(this, "Select at least two parents.", android.widget.Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            val chosen = selected.sorted().map { candidates[it] }
            dialog.dismiss()
            val name = EditText(this).apply { hint = "Merged brain name"; isSingleLine = true }
            val confirm = android.app.AlertDialog.Builder(this).setTitle("Merge ${chosen.size} parents on Studio?")
                .setMessage("Studio preserves the original brains. Credentials and active grants aren’t copied.")
                .setView(name).setNegativeButton("Cancel", null).setPositiveButton("Merge on Studio", null).show()
            confirm.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                val cleaned = name.text.toString().trim()
                if (cleaned.isEmpty() || cleaned.length > 120) { name.error = "Enter a valid name."; return@setOnClickListener }
                confirm.dismiss()
                mergeOnHost(gateway, cleaned, chosen.map { it.id })
            }
        }
    }

    private fun openMergeOperations(operationId: String? = null, command: String? = null) {
        val gateway = client ?: return
        if (checkingMergeOperations) return
        checkingMergeOperations = true
        executor.execute {
            try {
                val result = if (operationId != null && command != null) gateway.controlMerge(operationId, command) else null
                val entries = gateway.mergeOperations()
                main.post {
                    if (client !== gateway) return@post
                    checkingMergeOperations = false
                    if (result?.state == "complete") loadBrains(gateway, false)
                    showMergeOperations(entries)
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway) return@post
                    checkingMergeOperations = false
                    showChatPanel()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun showMergeOperations(entries: List<MobileMergeOperation>) {
        val builder = android.app.AlertDialog.Builder(this).setTitle("Saved Merge operations")
            .setPositiveButton("Refresh") { _, _ -> openMergeOperations() }.setNegativeButton("Close", null)
        if (entries.isEmpty()) builder.setMessage("No saved Merge operations.")
        else builder.setItems(entries.map { "${it.name}\n${it.state} · ${it.filesCopied}/${it.filesDiscovered} files" }.toTypedArray()) { _, index ->
            val item = entries[index]
            val detail = android.app.AlertDialog.Builder(this).setTitle(item.name)
                .setMessage(item.error ?: "Merge ${item.state} on Studio.").setNegativeButton("Close", null)
            if (item.running || item.state == "paused") {
                detail.setPositiveButton(if (item.running) "Pause" else "Resume") { _, _ ->
                    openMergeOperations(item.operationId, if (item.running) "pause" else "resume")
                }
                detail.setNeutralButton("Stop…") { _, _ ->
                    android.app.AlertDialog.Builder(this).setTitle("Stop this incomplete merge?")
                        .setMessage("Studio keeps all parent brains.")
                        .setNegativeButton("Cancel", null)
                        .setPositiveButton("Stop merge") { _, _ -> openMergeOperations(item.operationId, "cancel") }.show()
                }
            }
            detail.show()
        }
        builder.show()
    }

    private fun mergeOnHost(gateway: OmniGatewayClient, name: String, parentIds: List<String>) {
        if (client !== gateway || buildingOnHost || mergingOnHost || copyingBackup || chatActive || learningActive) return
        mergingOnHost = true
        showChatPanel()
        setStatus("Studio is merging the selected brains…")
        updateActivityControls()
        executor.execute {
            try {
                val result = gateway.mergeOnHost(name, parentIds)
                main.post {
                    if (client !== gateway) return@post
                    mergingOnHost = false
                    if (result.state == "complete") loadBrains(gateway, false)
                    setStatus(if (result.state == "complete") "$name is ready on Studio."
                        else result.error ?: "Merge ${result.state} on Studio. Check the saved operation before retrying.")
                    updateActivityControls()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway) return@post
                    mergingOnHost = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun buildOnHost(gateway: OmniGatewayClient, name: String, architecture: String, bpw: String?, personalized: Boolean) {
        if (client !== gateway || buildingOnHost || preparingBuildFiles || copyingBackup || chatActive || learningActive) return
        val selections = buildMaterials.map { it.id }
        buildingOnHost = true
        showChatPanel()
        setStatus("Studio is building the brain…")
        updateActivityControls()
        executor.execute {
            try {
                val ready = gateway.buildOnHost(name, architecture, bpw, personalized, selections)
                main.post {
                    if (client !== gateway) return@post
                    buildingOnHost = false
                    buildMaterials.removeAll { it.id in selections }
                    loadBrains(gateway, false)
                    setStatus("$ready is ready on Studio.")
                    updateActivityControls()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway) return@post
                    buildingOnHost = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun refreshBuildMaterialLabel() {
        buildMaterialLabel?.text = if (preparingBuildFiles) "Preparing Build files…"
            else if (buildMaterials.isEmpty()) "No additional learning files selected."
            else buildMaterials.joinToString("\n") { it.name }
    }

    private fun chooseBuildFiles() {
        if (client == null || preparingBuildFiles || buildingOnHost) return
        val picker = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
        }
        startActivityForResult(picker, BUILD_FILES_REQUEST)
    }

    private fun stageBuildFiles(uris: List<Uri>) {
        val gateway = client ?: return
        if (uris.isEmpty() || preparingBuildFiles || buildingOnHost) return
        preparingBuildFiles = true
        refreshBuildMaterialLabel()
        updateActivityControls()
        executor.execute {
            var error: Exception? = null
            try {
                for (uri in uris) {
                    val metadata = fileMetadata(uri)
                    val input = contentResolver.openInputStream(uri) ?: throw IOException("Android could not open this Build file.")
                    val selected = input.use { gateway.stageBuildMaterial(metadata.name, metadata.bytes, it) }
                    main.post { if (client === gateway) buildMaterials.add(selected) }
                }
            } catch (failure: Exception) { error = failure }
            main.post {
                if (client !== gateway) return@post
                preparingBuildFiles = false
                refreshBuildMaterialLabel()
                if (error != null) android.widget.Toast.makeText(this, error?.let { friendlyError(it) }, android.widget.Toast.LENGTH_LONG).show()
                updateActivityControls()
            }
        }
    }

    private fun chooseBuildFileToRemove() {
        val gateway = client ?: return
        if (preparingBuildFiles || buildingOnHost || buildMaterials.isEmpty()) return
        val items = buildMaterials.toList()
        android.app.AlertDialog.Builder(this).setTitle("Remove a staged Build file")
            .setItems(items.map { it.name }.toTypedArray()) { _, index ->
                val selected = items[index]
                if (preparingBuildFiles || buildingOnHost || client !== gateway) return@setItems
                preparingBuildFiles = true
                refreshBuildMaterialLabel()
                executor.execute {
                    try {
                        gateway.removeBuildMaterial(selected.id)
                        main.post {
                            if (client !== gateway) return@post
                            buildMaterials.removeAll { it.id == selected.id }
                            preparingBuildFiles = false
                            refreshBuildMaterialLabel()
                        }
                    } catch (error: Exception) {
                        main.post {
                            if (client !== gateway) return@post
                            preparingBuildFiles = false
                            refreshBuildMaterialLabel()
                            android.widget.Toast.makeText(this, friendlyError(error), android.widget.Toast.LENGTH_LONG).show()
                        }
                    }
                }
            }.setNegativeButton("Close", null).show()
    }

    private fun resourceSettingsCurrent(gateway: OmniGatewayClient, brainId: String, requestId: Long): Boolean =
        client === gateway && selectedBrain?.id == brainId && requestId == resourceSettingsRequestId && !isFinishing && !isDestroyed

    private fun openResourceSettings(gateway: OmniGatewayClient? = client, brainId: String? = selectedBrain?.id,
        reviewed: MobileResourceSettings? = null, mode: String? = null, percent: Int? = null, context: Long? = null,
        confirmedRamAutoIncrease: Boolean? = null, confirmedStorage: MobileStorageBudget? = null, requestSpillDrives: Boolean = false,
        spillDirectories: List<MobileHostFolderReview>? = null) {
        if (gateway == null || brainId == null || !resourceSettingsCurrent(gateway, brainId, resourceSettingsRequestId) ||
            selectedBrain?.readiness != "ready" || checkingInstance || requestSpillDrives && reviewed?.canRequestSpillDrives != true) return
        val requestId = ++resourceSettingsRequestId
        checkingInstance = true
        updateActivityControls()
        if (requestSpillDrives) setStatus("Authorizing the selected host spill folders…")
        executor.execute {
            try {
                val saved = when {
                    requestSpillDrives -> gateway.requestSpillDrives(brainId, requireNotNull(reviewed), spillDirectories)
                    confirmedStorage != null -> gateway.updateStorageSettings(brainId, requireNotNull(reviewed), confirmedStorage)
                    else -> gateway.resourceSettings(brainId, reviewed, mode, percent, context, confirmedRamAutoIncrease)
                }
                main.post {
                    if (!resourceSettingsCurrent(gateway, brainId, requestId)) return@post
                    checkingInstance = false
                    updateActivityControls()
                    when {
                        requestSpillDrives -> setStatus("Studio added the approved spill drives.")
                        confirmedStorage != null -> setStatus("Storage budget saved on Studio.")
                        reviewed == null -> showResourceSettings(gateway, brainId, saved, requestId)
                        else -> setStatus("Resource settings saved on Studio.")
                    }
                }
            } catch (error: Exception) {
                main.post {
                    if (!resourceSettingsCurrent(gateway, brainId, requestId)) return@post
                    checkingInstance = false
                    setStatus(if (!requestSpillDrives) friendlyError(error) else when ((error as? GatewayException)?.status) {
                        409 -> "Studio did not add spill drives. The request was not approved or is no longer current."
                        401, 403 -> "The pairing could not be verified. Connect to Studio again before requesting spill drives."
                        else -> "Could not confirm a spill-drive change. Check Studio before trying again."
                    })
                    updateActivityControls()
                }
            }
        }
    }

    private fun showResourceSettings(gateway: OmniGatewayClient, brainId: String, saved: MobileResourceSettings, requestId: Long) {
        val body = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            setPadding(24, 8, 24, 8)
        }
        val automatic = android.widget.Switch(this).apply { text = "Automatic RAM"; isChecked = saved.mode == "auto" }
        val share = EditText(this).apply {
            hint = "Share of safe RAM (30–100%)"
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setText(saved.percent.coerceAtLeast(30).toString())
            visibility = if (automatic.isChecked) View.GONE else View.VISIBLE
        }
        automatic.setOnCheckedChangeListener { _, enabled -> share.visibility = if (enabled) View.GONE else View.VISIBLE }
        val increases = saved.ramAutoIncrease?.let { enabled ->
            android.widget.Switch(this).apply { text = "Auto-increase RAM"; isChecked = enabled }
        }
        val context = EditText(this).apply {
            hint = "Active context tokens"
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setText(saved.contextTokens.toString())
        }
        body.addView(automatic); body.addView(share)
        if (increases != null) body.addView(increases)
        body.addView(context)
        body.addView(TextView(this).apply { text = "Current minimum: ${saved.minimumContextTokens} tokens" })
        val builder = android.app.AlertDialog.Builder(this).setTitle("RAM & context").setView(body)
            .setNegativeButton("Cancel", null).setPositiveButton("Apply on Studio", null)
        if (saved.storage != null) builder.setNeutralButton("Storage budget") { _, _ ->
            if (resourceSettingsCurrent(gateway, brainId, requestId)) showStorageBudget(gateway, brainId, saved, requestId)
        }
        val dialog = builder.show()
        instanceDialog = dialog
        val apply = dialog.getButton(android.app.AlertDialog.BUTTON_POSITIVE)
        increases?.setOnCheckedChangeListener { _, checked ->
            apply.text = if (checked == saved.ramAutoIncrease) "Apply on Studio" else "Review change"
        }
        apply.setOnClickListener {
            if (!resourceSettingsCurrent(gateway, brainId, requestId)) { dialog.dismiss(); return@setOnClickListener }
            val ram = if (automatic.isChecked) 0 else share.text.toString().toIntOrNull()
            val tokens = context.text.toString().toLongOrNull()
            if (ram == null || !automatic.isChecked && ram !in 30..100) { share.error = "Choose 30–100%."; return@setOnClickListener }
            if (tokens == null || tokens < saved.minimumContextTokens) {
                context.error = "Enter at least ${saved.minimumContextTokens} tokens."
                return@setOnClickListener
            }
            val mode = if (automatic.isChecked) "auto" else "manual"
            val changed = increases?.isChecked?.takeIf { it != saved.ramAutoIncrease }
            dialog.dismiss()
            if (changed == null) {
                openResourceSettings(gateway, brainId, saved, mode, ram, tokens)
            } else {
                val brainName = selectedBrain?.name ?: "Selected brain"
                val allocation = if (mode == "auto") "Auto" else "Manual, $ram% of safe RAM"
                val limit = if (changed) "Studio may raise this brain’s RAM budget within measured limits."
                    else "Studio will no longer automatically raise this brain’s RAM budget."
                val summary = "$brainName\nSystem RAM: $allocation\nActive context: $tokens tokens\n" +
                    "Auto-increase RAM: ${if (changed) "On" else "Off"}\n\n$limit Resource pauses still apply."
                instanceDialog = AlertDialog.Builder(this).setTitle("Apply these settings on Studio?")
                    .setMessage(summary).setNegativeButton("Cancel", null)
                    .setPositiveButton("Apply on Studio") { _, _ ->
                        if (resourceSettingsCurrent(gateway, brainId, requestId)) {
                            openResourceSettings(gateway, brainId, saved, mode, ram, tokens, confirmedRamAutoIncrease = changed)
                        }
                    }.show()
            }
        }
    }

    private fun showSpillFolderBrowser(gateway: OmniGatewayClient, brainId: String, saved: MobileResourceSettings, requestId: Long,
        path: String? = null, offset: Int? = null, selected: LinkedHashMap<String, MobileHostFolderReview> = linkedMapOf()) {
        if (!resourceSettingsCurrent(gateway, brainId, requestId) || checkingInstance) return
        setStatus("Browsing folders on the Studio host…")
        executor.execute {
            try {
                val page = gateway.hostSpillDirectories(brainId, path, offset)
                main.post {
                    if (!resourceSettingsCurrent(gateway, brainId, requestId)) return@post
                    if (page.configSha256 != saved.configSha256) { setStatus("Resource settings changed. Refresh and browse again."); return@post }
                    instanceDialog?.dismiss()
                    val body = LinearLayout(this).apply {
                        orientation = LinearLayout.VERTICAL; setPadding(dp(20), dp(8), dp(20), dp(8))
                    }
                    body.addView(TextView(this).apply {
                        text = "Choose host folders while this brain is unloaded. This does not enable spill or change RAM and context."
                    })
                    val location = EditText(this).apply { setText(page.path); setSingleLine(true); hint = "Absolute host folder" }
                    body.addView(location)
                    fun navigate(folder: String?, next: Int? = null) {
                        showSpillFolderBrowser(gateway, brainId, saved, requestId, folder, next, selected)
                    }
                    body.addView(Button(this).apply { text = "Browse"; setOnClickListener { navigate(location.text.toString()) } })
                    page.parent?.let { parent -> body.addView(Button(this).apply { text = "Parent folder"; setOnClickListener { navigate(parent) } }) }
                    page.entries.forEach { folder ->
                        body.addView(Button(this).apply { text = folder.name; setOnClickListener { navigate(folder.path) } })
                    }
                    page.nextOffset?.let { next -> body.addView(Button(this).apply { text = "More folders"; setOnClickListener { navigate(page.path, next) } }) }
                    val chosen = TextView(this).apply { setTextIsSelectable(true); text = selected.keys.joinToString("\n") }
                    val choose = Button(this).apply { text = "Select this folder" }
                    body.addView(choose); body.addView(chosen)
                    val dialog = AlertDialog.Builder(this).setTitle("Add host spill folders")
                        .setView(android.widget.ScrollView(this).apply { addView(body) })
                        .setNegativeButton("Cancel") { _, _ ->
                            if (resourceSettingsCurrent(gateway, brainId, requestId)) showStorageBudget(gateway, brainId, saved, requestId)
                        }.setPositiveButton("Authorize selected", null).show()
                    instanceDialog = dialog
                    val approve = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
                    approve.isEnabled = selected.isNotEmpty()
                    choose.setOnClickListener {
                        if (!resourceSettingsCurrent(gateway, brainId, requestId)) return@setOnClickListener
                        selected[page.path] = page.review; chosen.text = selected.keys.joinToString("\n"); approve.isEnabled = true
                    }
                    approve.setOnClickListener {
                        if (!resourceSettingsCurrent(gateway, brainId, requestId) || selected.isEmpty()) return@setOnClickListener
                        dialog.dismiss()
                        openResourceSettings(gateway, brainId, saved, requestSpillDrives = true, spillDirectories = selected.values.toList())
                    }
                    setStatus("Review the selected host folder paths before authorizing.")
                }
            } catch (error: Exception) { main.post {
                if (resourceSettingsCurrent(gateway, brainId, requestId)) setStatus(friendlyError(error))
            } }
        }
    }

    private fun showStorageBudget(gateway: OmniGatewayClient, brainId: String, saved: MobileResourceSettings, requestId: Long) {
        val storage = saved.storage ?: return
        val separator = java.text.DecimalFormatSymbols.getInstance().decimalSeparator
        val automatic = android.widget.Switch(this).apply { text = "Automatic storage budget"; isChecked = storage.mode == "auto" }
        val amount = EditText(this).apply {
            hint = "Storage budget (GB, decimal)"
            inputType = android.text.InputType.TYPE_CLASS_NUMBER or android.text.InputType.TYPE_NUMBER_FLAG_DECIMAL
            setSingleLine(true)
            setText(storage.gigabytes(separator))
            visibility = if (automatic.isChecked) View.GONE else View.VISIBLE
        }
        automatic.setOnCheckedChangeListener { _, checked -> amount.visibility = if (checked) View.GONE else View.VISIBLE }
        val spill = storage.spillEnabled?.let { checked ->
            android.widget.CheckBox(this).apply { text = "Use existing spill storage"; isChecked = checked }
        }
        val increases = storage.automaticIncrease?.let { checked ->
            android.widget.CheckBox(this).apply {
                text = "Auto-increase storage budget"
                isChecked = checked && spill?.isChecked != false
                isEnabled = spill?.isChecked != false
            }
        }
        spill?.setOnCheckedChangeListener { _, checked ->
            increases?.apply {
                if (!checked) isChecked = false
                isEnabled = checked
            }
        }
        val requestDrives = if (saved.canRequestSpillDrives) Button(this).apply { text = "Add host spill folders" } else null
        val body = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(8), dp(20), dp(8))
            addView(TextView(this@MainActivity).apply {
                text = "This changes the budget for Studio’s existing storage pool. It does not add drives or change RAM or context."
            })
            addView(automatic)
            addView(amount)
            if (spill != null) addView(spill)
            if (increases != null) addView(increases)
            if (requestDrives != null) addView(requestDrives)
        }
        val dialog = AlertDialog.Builder(this).setTitle("Storage budget").setView(body)
            .setNegativeButton("Back") { _, _ ->
                if (resourceSettingsCurrent(gateway, brainId, requestId)) showResourceSettings(gateway, brainId, saved, requestId)
            }.setPositiveButton("Review change", null).show()
        instanceDialog = dialog
        requestDrives?.setOnClickListener {
            if (!resourceSettingsCurrent(gateway, brainId, requestId) || checkingInstance) return@setOnClickListener
            dialog.dismiss()
            showSpillFolderBrowser(gateway, brainId, saved, requestId)
        }
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            if (!resourceSettingsCurrent(gateway, brainId, requestId) || checkingInstance) return@setOnClickListener
            val bytes = if (automatic.isChecked) storage.bytes else MobileStorageBudget.parseGigabytes(amount.text.toString(), separator)
            if (bytes == null) {
                amount.error = "Enter a positive GB value that resolves to whole bytes within range."
                return@setOnClickListener
            }
            val draft = MobileStorageBudget(if (automatic.isChecked) "auto" else "manual", bytes, increases?.isChecked, spill?.isChecked)
            val summary = buildString {
                selectedBrain?.name?.let { appendLine(it) }
                if (draft.mode == "auto") {
                    appendLine("Storage budget: Automatic")
                    appendLine("Reviewed amount: ${draft.gigabytes(separator)} GB (${draft.bytes} bytes). Studio may remeasure it.")
                } else appendLine("Storage budget: ${draft.gigabytes(separator)} GB (${draft.bytes} bytes)")
                draft.automaticIncrease?.let { appendLine("Auto-increase storage: ${if (it) "On" else "Off"}") }
                draft.spillEnabled?.let {
                    appendLine("Use existing spill storage: ${if (it) "On" else "Off"}")
                    append("Existing drive grants stay unchanged.")
                }
            }.trimEnd()
            dialog.dismiss()
            instanceDialog = AlertDialog.Builder(this).setTitle("Apply storage budget on Studio?")
                .setMessage(summary).setNegativeButton("Cancel", null)
                .setPositiveButton("Apply on Studio") { _, _ ->
                    if (resourceSettingsCurrent(gateway, brainId, requestId)) openResourceSettings(gateway, brainId, saved, confirmedStorage = draft)
                }.show()
        }
    }

    private fun openAccessControls() {
        val gateway = client ?: return
        val brain = selectedBrain?.takeIf { it.readiness == "ready" } ?: return
        accessControls.open(gateway, brain.id,
            current = { client === gateway && selectedBrain?.id == brain.id && !isFinishing && !isDestroyed },
            writable = { !chatActive && !learningActive })
    }

    private fun openBrainSettings(gateway: OmniGatewayClient? = client, brainId: String? = selectedBrain?.id,
        reviewed: MobileBrainSettings? = null, change: MobileBrainSettingChange? = null) {
        if (gateway == null || brainId == null || client !== gateway || selectedBrain?.id != brainId ||
            selectedBrain?.readiness != "ready" || checkingInstance || change != null && (chatActive || learningActive)) return
        val requestId = ++brainSettingsRequestId
        checkingInstance = true
        updateActivityControls()
        executor.execute {
            try {
                val saved = gateway.brainSettings(brainId, reviewed, change)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != brainSettingsRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    if (change != null) setStatus("Brain setting saved on Studio.")
                    showBrainSettings(gateway, saved, requestId)
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId || requestId != brainSettingsRequestId || isFinishing || isDestroyed) return@post
                    checkingInstance = false
                    updateActivityControls()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun showBrainSettings(gateway: OmniGatewayClient, saved: MobileBrainSettings, requestId: Long) {
        val toggles = MobileBrainToggle.entries.filter { it != MobileBrainToggle.BACKGROUND_LEARNING }
        val entries = toggles.map { "${it.label} · ${if (it.read(saved)) "On" else "Off"}" } +
            "Extra Best Work candidates · ${saved.bestWorkExplorationBranches}"
        fun stillCurrent() = client === gateway && selectedBrain?.id == saved.brainId && requestId == brainSettingsRequestId
        fun confirm(change: MobileBrainSettingChange, summary: String) {
            if (!stillCurrent()) return
            val label = selectedBrain?.name ?: "the selected brain"
            instanceDialog = AlertDialog.Builder(this).setTitle("Apply brain setting on Studio?")
                .setMessage("$summary for $label.")
                .setNegativeButton("Cancel", null).setPositiveButton("Apply change") { _, _ ->
                    if (stillCurrent()) openBrainSettings(gateway, saved.brainId, saved, change)
                }.show()
        }
        instanceDialog = AlertDialog.Builder(this).setTitle("Brain settings")
            .setItems(entries.toTypedArray()) { _, index ->
                if (!stillCurrent()) return@setItems
                if (index < toggles.size) {
                    val option = toggles[index]
                    val enabled = !option.read(saved)
                    confirm(MobileBrainSettingChange.Toggle(option, enabled), "${if (enabled) "Enable" else "Disable"} ${option.label}")
                } else {
                    val counts = (1..16).map(Int::toString).toTypedArray()
                    instanceDialog = AlertDialog.Builder(this).setTitle("Extra Best Work candidates")
                        .setSingleChoiceItems(counts, saved.bestWorkExplorationBranches - 1) { dialog, selection ->
                            dialog.dismiss()
                            val count = selection + 1
                            if (count != saved.bestWorkExplorationBranches)
                                confirm(MobileBrainSettingChange.Candidates(count), "Set extra Best Work candidates to $count")
                            else if (stillCurrent()) showBrainSettings(gateway, saved, requestId)
                        }.setNegativeButton("Cancel", null).show()
                }
            }.setNeutralButton("Refresh") { _, _ -> if (stillCurrent()) openBrainSettings(gateway, saved.brainId) }
            .setNegativeButton("Close", null).show()
    }

    private fun ownsGallery(owner: GalleryOwner): Boolean = client === owner.gateway && selectedBrain?.id == owner.brainId &&
        galleryEpoch == owner.epoch && !isFinishing && !isDestroyed

    private fun openGeneratedGallery(previous: GalleryOwner? = null, cursor: String? = null) {
        val gateway = client ?: return
        val brain = selectedBrain?.takeIf { it.readiness == "ready" } ?: return
        if (checkingInstance || previous != null && !ownsGallery(previous)) return
        val owner = GalleryOwner(gateway, brain.id, ++galleryEpoch)
        checkingInstance = true
        updateActivityControls()
        executor.execute {
            try {
                val page = gateway.generatedMedia(brain.id, cursor)
                main.post {
                    if (!ownsGallery(owner)) return@post
                    checkingInstance = false
                    updateActivityControls()
                    showGeneratedGallery(owner, page)
                }
            } catch (error: Exception) {
                main.post {
                    if (!ownsGallery(owner)) return@post
                    checkingInstance = false
                    updateActivityControls()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun showGeneratedGallery(owner: GalleryOwner, page: MobileGeneratedMediaPage) {
        val builder = AlertDialog.Builder(this).setTitle("Generated media").setNegativeButton("Close", null)
            .setNeutralButton("Refresh") { _, _ -> openGeneratedGallery(owner) }
        page.nextCursor?.let { cursor -> builder.setPositiveButton("Next page") { _, _ -> openGeneratedGallery(owner, cursor) } }
        if (page.artifacts.isEmpty()) builder.setMessage("No saved generated media on this page.")
        else builder.setItems(page.artifacts.map { artifact ->
            val size = android.text.format.Formatter.formatFileSize(this, artifact.bytes)
            val state = if (!artifact.available) " · Unavailable" else if (!artifact.canDownload) " · Open in Studio" else ""
            "${artifact.modality.replaceFirstChar { it.uppercase() }} · $size · ${artifact.createdAt}$state"
        }.toTypedArray()) { _, index ->
            if (!ownsGallery(owner)) return@setItems
            val artifact = page.artifacts[index]
            if (!artifact.canDownload) {
                setStatus(if (artifact.available) "Use Studio for files over 1 GiB." else "This file is unavailable on Studio.")
                showGeneratedGallery(owner, page)
            } else instanceDialog = AlertDialog.Builder(this).setTitle("Download this saved ${artifact.modality}?")
                .setMessage("Studio will send only the reviewed file.")
                .setNegativeButton("Cancel") { _, _ -> if (ownsGallery(owner)) showGeneratedGallery(owner, page) }
                .setNeutralButton("Save as…") { _, _ -> prepareGeneratedMedia(owner, artifact, true) }
                .setPositiveButton("Open") { _, _ -> prepareGeneratedMedia(owner, artifact, false) }.show()
        }
        instanceDialog = builder.show()
    }

    private fun prepareGeneratedMedia(owner: GalleryOwner, artifact: MobileGeneratedArtifact, save: Boolean) {
        if (!ownsGallery(owner) || checkingInstance) return
        checkingInstance = true
        updateActivityControls()
        setStatus("Verifying the reviewed file from Studio…")
        executor.execute {
            try {
                val directory = File(cacheDir, "generated-media")
                val expiry = System.currentTimeMillis() - 24 * 60 * 60 * 1000L
                directory.listFiles()?.filter { it.isFile && it.name.startsWith("omni-gallery-") && it.lastModified() < expiry }?.forEach { it.delete() }
                val file = owner.gateway.downloadGeneratedMedia(owner.brainId, artifact, directory)
                main.post {
                    if (!ownsGallery(owner)) { file.delete(); return@post }
                    checkingInstance = false
                    updateActivityControls()
                    try {
                        if (save) {
                            pendingGallerySave = PendingGallerySave(owner, file, artifact.bytes)
                            val picker = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                                addCategory(Intent.CATEGORY_OPENABLE)
                                type = artifact.mimeType
                                putExtra(Intent.EXTRA_TITLE, "Generated-${artifact.modality}.${artifact.suffix}")
                            }
                            startActivityForResult(picker, GENERATED_MEDIA_SAVE_REQUEST)
                        } else {
                            val uri = FileProvider.getUriForFile(this, "$packageName.capture", file)
                            startActivity(Intent(Intent.ACTION_VIEW).setDataAndType(uri, artifact.mimeType).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION))
                            setStatus("Reviewed file opened.")
                        }
                    } catch (error: Exception) {
                        pendingGallerySave = null
                        file.delete()
                        setStatus(if (save) friendlyError(error) else "Android could not open this file type. Use Save as… to keep it.")
                    }
                }
            } catch (error: Exception) {
                main.post {
                    if (!ownsGallery(owner)) return@post
                    checkingInstance = false
                    updateActivityControls()
                    setStatus(friendlyError(error))
                }
            }
        }
    }

    private fun saveGeneratedMedia(uri: Uri, pending: PendingGallerySave) {
        val admitted = ownsGallery(pending.owner)
        executor.execute {
            var failure: String? = null
            try {
                if (!admitted || client !== pending.owner.gateway || pending.file.length() != pending.bytes)
                    throw IOException("The reviewed file or pairing is no longer current.")
                val copied = pending.file.inputStream().use { source ->
                    val target = contentResolver.openOutputStream(uri, "w") ?: throw IOException("Android could not open the save destination.")
                    target.use { source.copyTo(it, 256 * 1024) }
                }
                if (copied != pending.bytes) throw IOException("Android did not save the complete file.")
            } catch (error: Exception) {
                val removed = removeIncompleteBackup(uri)
                failure = friendlyError(error) + if (removed) "" else " Android may have left an incomplete document."
            } finally { pending.file.delete() }
            main.post { if (ownsGallery(pending.owner)) setStatus(failure ?: "Generated media saved.") }
        }
    }

    private fun acceleratorSettingsCurrent(gateway: OmniGatewayClient, brainId: String, requestId: Long): Boolean =
        client === gateway && selectedBrain?.id == brainId && requestId == acceleratorSettingsRequestId && !isFinishing && !isDestroyed

    private fun openAccelerators(
        gateway: OmniGatewayClient? = client,
        brainId: String? = selectedBrain?.id,
        reviewed: MobileAcceleratorSettings? = null,
        allocation: MobileAcceleratorAllocation? = null,
        regionalProjection: MobileRegionalProjectionUpdate? = null,
    ) {
        if (gateway == null || brainId == null || !acceleratorSettingsCurrent(gateway, brainId, acceleratorSettingsRequestId) ||
            selectedBrain?.readiness != "ready" || checkingInstance ||
            (allocation != null || regionalProjection != null) && (chatActive || learningActive)) return
        val requestId = ++acceleratorSettingsRequestId
        checkingInstance = true
        updateActivityControls()
        executor.execute {
            try {
                val current = gateway.acceleratorSettings(brainId, reviewed, allocation, regionalProjection)
                main.post {
                    if (!acceleratorSettingsCurrent(gateway, brainId, requestId)) return@post
                    checkingInstance = false
                    updateActivityControls()
                    if (allocation != null) setStatus("Accelerator allocation saved on Studio.")
                    if (regionalProjection != null) setStatus("Regional projection settings saved on Studio.")
                    showAccelerators(gateway, brainId, current, requestId)
                }
            } catch (error: Exception) {
                main.post {
                    if (!acceleratorSettingsCurrent(gateway, brainId, requestId)) return@post
                    checkingInstance = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun showAccelerators(gateway: OmniGatewayClient, brainId: String, saved: MobileAcceleratorSettings, requestId: Long) {
        val regional = saved.regionalProjection
        val labels = saved.devices.map { "${it.label} · ${it.backend}" } + listOfNotNull(regional?.let {
            "Mini regional projections · ${if (it.enabled) "On" else "Off"}"
        })
        val builder = AlertDialog.Builder(this).setTitle("Accelerators")
            .setNegativeButton("Close", null)
            .setNeutralButton("Refresh") { _, _ ->
                if (acceleratorSettingsCurrent(gateway, brainId, requestId)) openAccelerators(gateway, brainId)
            }
        if (labels.isEmpty()) builder.setMessage("Studio did not report any accelerators.")
        else builder.setItems(labels.toTypedArray()) { _, index ->
            if (!acceleratorSettingsCurrent(gateway, brainId, requestId)) return@setItems
            if (index < saved.devices.size) showAcceleratorEditor(gateway, brainId, saved, saved.devices[index], requestId)
            else if (regional != null) showRegionalProjectionEditor(gateway, brainId, saved, regional, requestId)
        }
        instanceDialog = builder.show()
    }

    private fun showAcceleratorEditor(gateway: OmniGatewayClient, brainId: String, saved: MobileAcceleratorSettings,
        device: MobileAcceleratorDevice, requestId: Long) {
        val current = device.allocation
        val enabled = android.widget.Switch(this).apply { text = "Enabled"; isChecked = current.enabled }
        val automatic = android.widget.Switch(this).apply { text = "Automatic allocation"; isChecked = current.mode == "auto" }
        val increases = android.widget.Switch(this).apply { text = "Allow automatic increases"; isChecked = current.autoIncrease }
        val share = EditText(this).apply {
            hint = "Memory share (1–100%)"
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setText(if (current.percent == current.percent.toInt().toDouble()) current.percent.toInt().toString() else current.percent.toString())
        }
        val body = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(8), dp(20), dp(8))
            addView(TextView(this@MainActivity).apply {
                text = listOfNotNull(device.kind.uppercase(), device.backend, "Unified memory".takeIf { device.unifiedMemory == true }).joinToString(" · ")
            })
            if (device.availableBytes != null && device.totalBytes != null) {
                addView(TextView(this@MainActivity).apply {
                    val available = android.text.format.Formatter.formatFileSize(this@MainActivity, device.availableBytes)
                    val total = android.text.format.Formatter.formatFileSize(this@MainActivity, device.totalBytes)
                    text = "$available available of $total"
                })
            }
            device.unavailableReason?.let { note -> addView(TextView(this@MainActivity).apply { text = note }) }
            addView(enabled); addView(automatic); addView(share)
            if (saved.allowAutomaticIncrease) addView(increases)
        }
        val dialog = AlertDialog.Builder(this).setTitle(device.label).setView(ScrollView(this).apply { addView(body) })
            .setNegativeButton("Cancel", null).setPositiveButton("Review change", null).show()
        instanceDialog = dialog
        val review = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
        review.isEnabled = !chatActive && !learningActive
        review.setOnClickListener {
            if (!acceleratorSettingsCurrent(gateway, brainId, requestId)) return@setOnClickListener
            val percent = share.text.toString().toIntOrNull()
            if (percent == null || percent !in 1..100) {
                share.error = "Choose a whole-number share from 1 to 100%."
                return@setOnClickListener
            }
            val draft = current.copy(enabled = enabled.isChecked, mode = if (automatic.isChecked) "auto" else "manual",
                percent = percent.toDouble(), autoIncrease = saved.allowAutomaticIncrease && increases.isChecked)
            val details = "${device.label} · ${if (draft.enabled) "Enabled" else "Disabled"} · ${draft.mode} $percent%" +
                " · Automatic increases ${if (draft.autoIncrease) "on" else "off"}"
            dialog.dismiss()
            instanceDialog = AlertDialog.Builder(this).setTitle("Apply accelerator allocation on Studio?")
                .setMessage(details).setNegativeButton("Cancel", null)
                .setPositiveButton("Apply on Studio") { _, _ ->
                    if (acceleratorSettingsCurrent(gateway, brainId, requestId)) openAccelerators(gateway, brainId, saved, draft)
                }.show()
        }
    }

    private fun showRegionalProjectionEditor(gateway: OmniGatewayClient, brainId: String, saved: MobileAcceleratorSettings,
        regional: MobileRegionalProjectionSettings, requestId: Long) {
        val observed = saved.devices.associate { it.id to it.label }
        fun deviceLabel(id: String): String = observed[id]?.takeIf { it.isNotBlank() && it != id }?.let { "$it · $id" } ?: id
        val current = if (regional.enabled) regional.routes.associate { it.regionId to it.deviceId } else emptyMap()
        val candidates = regional.candidateDeviceIds
        val canEnable = regional.regionIds.isNotEmpty() && (candidates ?: regional.deviceIds).isNotEmpty()
        val enabled = android.widget.Switch(this).apply {
            text = "Enable regional projection"
            isChecked = regional.enabled
            isEnabled = canEnable || regional.enabled
        }
        val body = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(8), dp(20), dp(8))
            addView(TextView(this@MainActivity).apply {
                text = "Unassigned regions stay on CPU. Unload the brain on Studio before applying changes."
            })
            if (!canEnable) addView(TextView(this@MainActivity).apply {
                text = "Studio did not report regions with a compatible configured accelerator."
            })
            if (candidates == null && regional.deviceIds.size > 1) addView(TextView(this@MainActivity).apply {
                text = "Assign at least one region to every listed CUDA device."
            })
            if (!candidates.isNullOrEmpty()) addView(TextView(this@MainActivity).apply {
                text = "Fixed accelerators: assign a region to each device when On. Keep at most one when Off."
            })
        }
        val deviceSelectors = candidates?.associateWith { deviceId ->
            android.widget.CheckBox(this).apply {
                text = deviceLabel(deviceId)
                isChecked = deviceId in regional.deviceIds
                body.addView(this)
            }
        }
        body.addView(enabled)
        fun chosenDevices(): List<String>? = deviceSelectors?.filterValues { it.isChecked }?.keys?.toList()
        var targets = listOf<String?>(null) + (chosenDevices() ?: regional.deviceIds)
        fun targetAdapter(): ArrayAdapter<String> = ArrayAdapter(this, android.R.layout.simple_spinner_item,
            targets.map { it?.let(::deviceLabel) ?: "CPU (unassigned)" })
            .apply { setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
        val initialAdapter = targetAdapter()
        val selectors = regional.regionIds.associateWith { regionId ->
            body.addView(TextView(this).apply { text = regionId })
            Spinner(this).apply {
                contentDescription = "Projection device for $regionId"
                adapter = initialAdapter
                setSelection(targets.indexOf(current[regionId]).coerceAtLeast(0))
                body.addView(this)
            }
        }
        val dialog = AlertDialog.Builder(this).setTitle("Mini regional projections").setView(ScrollView(this).apply { addView(body) })
            .setNegativeButton("Back") { _, _ ->
                if (acceleratorSettingsCurrent(gateway, brainId, requestId)) showAccelerators(gateway, brainId, saved, requestId)
            }.setPositiveButton("Review change", null).show()
        instanceDialog = dialog
        val review = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
        fun updateReview(checked: Boolean) {
            selectors.values.forEach { it.isEnabled = checked && targets.size > 1 }
            review.isEnabled = !chatActive && !learningActive && (!checked || canEnable)
        }
        updateReview(enabled.isChecked)
        enabled.setOnCheckedChangeListener { _, checked -> updateReview(checked) }
        deviceSelectors?.values?.forEach { check ->
            check.setOnCheckedChangeListener { _, _ ->
                val prior = selectors.mapValues { (_, spinner) -> targets.getOrNull(spinner.selectedItemPosition) }
                targets = listOf<String?>(null) + (chosenDevices() ?: regional.deviceIds)
                val adapter = targetAdapter()
                selectors.forEach { (regionId, spinner) ->
                    spinner.adapter = adapter
                    spinner.setSelection(targets.indexOf(prior[regionId]).coerceAtLeast(0))
                }
                updateReview(enabled.isChecked)
            }
        }
        review.setOnClickListener {
            if (!acceleratorSettingsCurrent(gateway, brainId, requestId) || checkingInstance || chatActive || learningActive) return@setOnClickListener
            val routes = if (enabled.isChecked) regional.regionIds.mapNotNull { regionId ->
                targets.getOrNull(selectors.getValue(regionId).selectedItemPosition)?.let { MobileRegionalProjectionRoute(regionId, it) }
            } else emptyList()
            val draft = MobileRegionalProjectionUpdate(enabled.isChecked, routes, chosenDevices())
            regional.reviewError(draft)?.let { problem ->
                android.widget.Toast.makeText(this, problem, android.widget.Toast.LENGTH_LONG).show()
                return@setOnClickListener
            }
            val selections = draft.routes.associate { it.regionId to it.deviceId }
            val details = buildString {
                selectedBrain?.name?.let { appendLine(it) }
                draft.deviceIds?.let { devices ->
                    if (devices.isEmpty()) appendLine("Fixed accelerators: None")
                    else {
                        appendLine("Fixed accelerators:")
                        devices.forEach { appendLine(deviceLabel(it)) }
                    }
                }
                if (draft.enabled) {
                    appendLine("Regional projection: On")
                    regional.regionIds.forEach { id -> appendLine("$id: ${selections[id]?.let(::deviceLabel) ?: "CPU"}") }
                    append("Studio can use these accelerators only after qualification.")
                } else append("Regional projection: Off. All saved regional routes will be cleared.")
            }
            dialog.dismiss()
            instanceDialog = AlertDialog.Builder(this).setTitle("Apply regional projections on Studio?")
                .setMessage(details).setNegativeButton("Cancel", null)
                .setPositiveButton("Apply on Studio") { _, _ ->
                    if (acceleratorSettingsCurrent(gateway, brainId, requestId)) openAccelerators(gateway, brainId, saved, regionalProjection = draft)
                }.show()
        }
    }

    private fun chooseBackupExport() {
        val gateway = client ?: return
        val brain = selectedBrain?.takeIf { it.readiness == "ready" } ?: return
        if (copyingBackup || chatActive || learningActive) return
        val modes = MobileBackupMode.entries
        val backupType = Spinner(this).apply {
            contentDescription = "Backup type"
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, modes.map { it.label })
        }
        val history = android.widget.CheckBox(this).apply {
            text = "Include raw chat history, action arguments and outputs"
            isChecked = true
        }
        val form = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(8), dp(20), dp(8))
            addView(backupType)
            addView(history)
            addView(TextView(this@MainActivity).apply {
                text = "Uncheck to omit these logs and their recovery copies. The backup keeps learned memory and may contain private data. The original stays unchanged."
            })
        }
        AlertDialog.Builder(this).setTitle("Export private saved content?")
            .setView(ScrollView(this).apply { addView(form) })
            .setPositiveButton("Export") { _, _ ->
                if (client !== gateway || selectedBrain?.id != brain.id || copyingBackup || chatActive || learningActive) return@setPositiveButton
                val mode = modes.getOrNull(backupType.selectedItemPosition) ?: return@setPositiveButton
                pendingBackup = PendingBackup(gateway, brain.id, MobileBackupSelection(mode, history.isChecked))
                val name = brain.name.replace(Regex("[^A-Za-z0-9._ -]"), "_").trim().take(80).ifBlank { "Backup" }
                val picker = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "application/octet-stream"
                    putExtra(Intent.EXTRA_TITLE, "$name.omni")
                }
                startActivityForResult(picker, EXPORT_BACKUP_REQUEST)
            }
            .setNegativeButton("Cancel", null).show()
    }

    private fun saveBackup(uri: Uri, pending: PendingBackup) {
        if (client !== pending.gateway || selectedBrain?.id != pending.brainId || copyingBackup || chatActive || learningActive) {
            executor.execute { removeIncompleteBackup(uri) }
            return
        }
        copyingBackup = true
        setStatus("Preparing private backup on Studio…")
        updateActivityControls()
        executor.execute {
            try {
                saveVerifiedMobileBackup(cacheDir, { staged -> pending.gateway.exportBackup(pending.brainId, pending.selection, staged) }, {
                    if (client !== pending.gateway) throw IOException("The pairing ended before the backup could be saved.")
                    contentResolver.openOutputStream(uri, "w") ?: throw IOException("Android could not open the backup destination.")
                })
                main.post {
                    if (client !== pending.gateway) return@post
                    copyingBackup = false
                    setStatus("Backup saved.")
                    updateActivityControls()
                }
            } catch (error: Exception) {
                val removed = removeIncompleteBackup(uri)
                main.post {
                    if (client !== pending.gateway) return@post
                    copyingBackup = false
                    val cleanup = if (removed) "" else " Android may have left an empty or incomplete document."
                    setStatus("Backup not confirmed: ${friendlyError(error)}$cleanup")
                    updateActivityControls()
                }
            }
        }
    }

    /** Only used with the new document returned by our ACTION_CREATE_DOCUMENT picker. */
    private fun removeIncompleteBackup(uri: Uri): Boolean = runCatching {
        DocumentsContract.isDocumentUri(this, uri) && DocumentsContract.deleteDocument(contentResolver, uri)
    }.getOrDefault(false)

    private fun chooseBackupImport() {
        if (client == null || copyingBackup || chatActive || learningActive) return
        val picker = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        startActivityForResult(picker, IMPORT_BACKUP_REQUEST)
    }

    private fun importBackup(uri: Uri) {
        val gateway = client ?: return
        if (copyingBackup || chatActive || learningActive) return
        val file = fileMetadata(uri)
        if (!file.name.endsWith(".omni", ignoreCase = true)) {
            setStatus("Select an .omni backup.")
            return
        }
        android.app.AlertDialog.Builder(this).setTitle("Import this backup on Studio?")
            .setMessage("${file.name}\n\nThe host will save it without automatically loading the brain.")
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Import") { _, _ ->
                if (client !== gateway || copyingBackup || chatActive || learningActive) return@setPositiveButton
                copyingBackup = true
                showChatPanel()
                setStatus("Uploading the backup to Studio…")
                updateActivityControls()
                executor.execute {
                    try {
                        val input = contentResolver.openInputStream(uri) ?: throw IOException("Android could not open this backup.")
                        val name = input.use { gateway.importBackup(file.name, file.bytes, it) }
                        main.post {
                            if (client !== gateway) return@post
                            copyingBackup = false
                            loadBrains(gateway, false)
                            setStatus("Imported $name on Studio. It was not loaded automatically.")
                            updateActivityControls()
                        }
                    } catch (error: Exception) {
                        main.post {
                            if (client !== gateway) return@post
                            copyingBackup = false
                            setStatus(friendlyError(error))
                            updateActivityControls()
                        }
                    }
                }
            }.show()
    }

    private fun openRecoveryPoints(label: String? = null, restoring: MobileRecoveryPoint? = null, revision: Long? = null) {
        val gateway = client ?: return
        val brain = selectedBrain?.takeIf { it.readiness == "ready" } ?: return
        if (checkingInstance || (label != null || restoring != null) && !canChangeRecoveryPoints()) return
        checkingInstance = true
        updateActivityControls()
        executor.execute {
            try {
                if (label != null) gateway.createRecoveryPoint(brain.id, label)
                if (restoring != null && revision != null) {
                    gateway.restoreRecoveryPoint(brain.id, restoring, revision)
                    main.post {
                        if (client !== gateway || selectedBrain?.id != brain.id) return@post
                        checkingInstance = false
                        setStatus("Recovery Point restored on Studio.")
                        updateActivityControls()
                        loadHistory(brain)
                    }
                } else {
                    val list = gateway.recoveryPoints(brain.id)
                    main.post {
                        if (client !== gateway || selectedBrain?.id != brain.id) return@post
                        checkingInstance = false
                        updateActivityControls()
                        showRecoveryPoints(list)
                    }
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brain.id) return@post
                    checkingInstance = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun showRecoveryPoints(list: MobileRecoveryPoints) {
        val builder = android.app.AlertDialog.Builder(this).setTitle("Recovery Points").setNegativeButton("Close", null)
        if (list.points.isEmpty()) builder.setMessage("No Recovery Points yet.")
        else builder.setItems(list.points.map { "${it.label}\n${it.createdAt}" }.toTypedArray()) { _, index ->
            if (!canChangeRecoveryPoints()) return@setItems
            val point = list.points[index]
            instanceDialog = android.app.AlertDialog.Builder(this).setTitle("Restore this Recovery Point on Studio?")
                .setMessage("${point.label}\n\nThis replaces the current saved state. The brain stays unloaded.")
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Restore") { _, _ -> openRecoveryPoints(restoring = point, revision = list.revision) }.show()
        }
        if (canChangeRecoveryPoints()) builder.setPositiveButton("Create…") { _, _ ->
            val input = EditText(this).apply { hint = "Label (optional)"; isSingleLine = true }
            instanceDialog = android.app.AlertDialog.Builder(this).setTitle("Create Recovery Point").setView(input)
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Create") { _, _ -> openRecoveryPoints(label = input.text.toString()) }.show()
        }
        instanceDialog = builder.show()
    }

    private fun resetQuestions() {
        questionDialog?.dismiss()
        questionDialog = null
        checkingQuestions = false
    }

    private fun openQuestions() {
        val gateway = client ?: return
        val brainId = selectedBrain?.takeIf { it.readiness == "ready" }?.id ?: return
        if (checkingQuestions) return
        checkingQuestions = true
        updateActivityControls()
        executor.execute {
            try {
                val items = gateway.listQuestions(brainId)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingQuestions = false
                    updateActivityControls()
                    if (items.isEmpty()) { setStatus("No unanswered questions."); return@post }
                    questionDialog = android.app.AlertDialog.Builder(this).setTitle("Questions")
                        .setItems(items.map { it.prompt }.toTypedArray()) { _, index -> showQuestion(gateway, brainId, items[index]) }
                        .setNegativeButton("Close", null).show()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingQuestions = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun showQuestion(gateway: OmniGatewayClient, brainId: String, question: MobileQuestion, other: Boolean = false) {
        if (client !== gateway || selectedBrain?.id != brainId) return
        val builder = android.app.AlertDialog.Builder(this).setTitle(question.prompt)
            .setNegativeButton("Close", null).setPositiveButton(if (question.explicitResponseRequired) "Confirm choice" else "Send answer", null)
        val choosing = question.mode != "text" && !other
        val selected = linkedSetOf<Int>()
        val written = if (choosing && question.explicitResponseRequired) {
            val body = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(20), dp(8), dp(20), dp(8)) }
            body.addView(TextView(this).apply { text = listOfNotNull(question.prompt, question.detail).joinToString("\n\n"); setTextIsSelectable(true) })
            val boxes = mutableListOf<android.widget.CheckBox>()
            question.options.forEachIndexed { index, option ->
                val box = android.widget.CheckBox(this).apply { text = listOfNotNull(option.label, option.description).joinToString("\n") }
                boxes.add(box); body.addView(box)
                box.setOnCheckedChangeListener { _, checked ->
                    if (checked) {
                        if (question.mode == "single") { selected.clear(); boxes.forEach { if (it !== box) it.isChecked = false } }
                        selected.add(index)
                    } else selected.remove(index)
                }
            }
            builder.setView(android.widget.ScrollView(this).apply { addView(body) })
            null
        } else if (choosing) {
            val labels = question.options.map { listOfNotNull(it.label, it.description).joinToString("\n") }.toTypedArray()
            if (question.mode == "single") {
                builder.setSingleChoiceItems(labels, -1) { _, index -> selected.clear(); selected.add(index) }
            } else {
                builder.setMultiChoiceItems(labels, null) { _, index, checked ->
                    if (checked) selected.add(index) else selected.remove(index)
                }
            }
            if (question.allowOther) builder.setNeutralButton("Write another answer") { _, _ -> showQuestion(gateway, brainId, question, true) }
            null
        } else {
            EditText(this).apply {
                hint = "Answer"
                inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE
                minLines = 3
                builder.setView(this)
            }
        }
        if (question.detail != null && !choosing) builder.setMessage(question.detail)
        // A choice dialog reserves its list for options. Keep any extra
        // context in the title so it cannot be lost during review.
        if (question.detail != null && choosing && !question.explicitResponseRequired) builder.setTitle("${question.prompt}\n${question.detail}")
        val dialog = builder.show()
        questionDialog = dialog
        dialog.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val text = written?.text?.toString()?.trim()
            if ((choosing && selected.size !in question.minSelections..question.maxSelections) || (!choosing && text.isNullOrBlank())) {
                if (written != null) written.error = "Enter an answer."
                else android.widget.Toast.makeText(this, "Choose ${question.minSelections}–${question.maxSelections} option(s).",
                    android.widget.Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            dialog.dismiss()
            submitQuestion(gateway, brainId, question, selected.sorted().map { question.options[it].id }, text)
        }
    }

    private fun submitQuestion(gateway: OmniGatewayClient, brainId: String, question: MobileQuestion, options: List<String>, text: String?) {
        if (client !== gateway || selectedBrain?.id != brainId || checkingQuestions) return
        checkingQuestions = true
        updateActivityControls()
        executor.execute {
            try {
                gateway.answerQuestion(brainId, question, options, text)
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingQuestions = false
                    setStatus("Answer saved.")
                    updateActivityControls()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    checkingQuestions = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun updateToolReviewButton() {
        reviewToolButton.visibility = if (chatActive && pendingToolReviews.isNotEmpty()) View.VISIBLE else View.GONE
        reviewToolButton.isEnabled = !reviewingTool && !cancelRequested && openedToolReview == null
        reviewToolButton.text = if (pendingToolReviews.size > 1) "Review tool (${pendingToolReviews.size})" else "Review tool"
    }

    private fun clearToolReview() {
        reviewingTool = false
        pendingToolReviews.clear()
        toolReviewDialog?.dismiss()
        openedToolReview = null
        updateToolReviewButton()
    }

    private fun openOutstandingToolReview() {
        val gateway = client ?: return
        val brainId = selectedBrain?.takeIf { it.readiness == "ready" }?.id ?: return
        if (reviewingTool || openedToolReview != null) return
        reviewingTool = true
        updateToolReviewButton()
        executor.execute {
            try {
                val reference = gateway.outstandingToolReviews(brainId).firstOrNull()
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    reviewingTool = false
                    updateToolReviewButton()
                    if (reference == null) setStatus("No outstanding phone tool reviews.") else openToolReview(reference)
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    reviewingTool = false
                    setStatus(friendlyError(error))
                    updateToolReviewButton()
                }
            }
        }
    }

    private fun openToolReview(reference: MobileToolReviewReference? = null) {
        val gateway = client ?: return
        val afterTurn = reference != null
        val brainId = (if (afterTurn) selectedBrain?.id else activeBrainId) ?: return
        val turnId = reference?.turnId ?: activeTurnId ?: return
        val actionId = reference?.actionEventId ?: pendingToolReviews.firstOrNull() ?: return
        if (reviewingTool || cancelRequested || openedToolReview != null) return
        val ownerStillSelected = { client === gateway && selectedBrain?.id == brainId && (afterTurn || activeTurnId == turnId) }
        reviewingTool = true
        updateToolReviewButton()
        executor.execute {
            try {
                val review = gateway.toolReview(brainId, turnId, actionId)
                main.post {
                    if (!ownerStillSelected()) return@post
                    reviewingTool = false
                    if (cancelRequested || !afterTurn && actionId !in pendingToolReviews) {
                        updateToolReviewButton()
                        return@post
                    }
                    openedToolReview = review
                    val dialog = android.app.AlertDialog.Builder(this)
                        .setTitle("${review.toolId} · ${review.action}")
                        .setMessage(listOfNotNull(review.advisory, review.argumentDetails).joinToString("\n\n"))
                        .setPositiveButton("Approve once") { _, _ -> resolveToolReview(gateway, brainId, turnId, review, true, afterTurn) }
                        .setNegativeButton("Decline") { _, _ -> resolveToolReview(gateway, brainId, turnId, review, false, afterTurn) }
                        .setNeutralButton("Close", null)
                        .create()
                    toolReviewDialog = dialog
                    dialog.setOnDismissListener {
                        if (toolReviewDialog === dialog) {
                            toolReviewDialog = null
                            openedToolReview = null
                            updateToolReviewButton()
                        }
                    }
                    updateToolReviewButton()
                    dialog.show()
                }
            } catch (error: Exception) {
                main.post {
                    if (!ownerStillSelected()) return@post
                    reviewingTool = false
                    setStatus(friendlyError(error))
                    updateToolReviewButton()
                }
            }
        }
    }

    private fun resolveToolReview(gateway: OmniGatewayClient, brainId: String, turnId: String, review: MobileToolReview,
        approve: Boolean, afterTurn: Boolean) {
        val ownerStillSelected = { client === gateway && selectedBrain?.id == brainId && (afterTurn || activeTurnId == turnId) }
        if (!ownerStillSelected() || openedToolReview != review ||
            !afterTurn && review.actionEventId !in pendingToolReviews || reviewingTool || cancelRequested) return
        reviewingTool = true
        updateToolReviewButton()
        executor.execute {
            try {
                val state = gateway.resolveToolReview(brainId, turnId, review, approve)
                main.post {
                    if (!ownerStillSelected()) return@post
                    reviewingTool = false
                    if (state != "approval-required") pendingToolReviews.remove(review.actionEventId)
                    setStatus(if (state == "approval-required") "The review changed. Open the new proposal."
                        else if (state == "failed") "The approved tool did not complete."
                        else if (approve) "Tool approval recorded." else "Tool declined.")
                    updateToolReviewButton()
                }
            } catch (error: Exception) {
                main.post {
                    if (!ownerStillSelected()) return@post
                    reviewingTool = false
                    setStatus(friendlyError(error))
                    updateToolReviewButton()
                }
            }
        }
    }

    private fun updateBestWorkPreview() {
        val branchIndex = branchIndices.getOrNull(bestWorkBranch.selectedItemPosition)
        val branch = bestWork?.branches?.firstOrNull { it.index == branchIndex }
        bestWorkPreview.text = if (branch == null) "Direction applies to all branches."
            else "${branch.state}\n${branch.text ?: "No draft yet."}"
        bestWorkSteer.visibility = if (bestWork?.active == true && chatActive) View.VISIBLE else View.GONE
        bestWorkSteer.isEnabled = !steeringBestWork && !cancelRequested
    }

    private fun sendBestWorkSteer(broadcast: Boolean = false) {
        val work = bestWork?.takeIf { it.active } ?: return
        val gateway = client ?: return
        val brainId = activeBrainId ?: return
        val turnId = activeTurnId ?: return
        if (steeringBestWork || cancelRequested) return
        val original = messageInput.text.toString()
        val text = original.trim()
        if (text.isBlank()) { setStatus("Write a direction in the chat field first."); return }
        stopVoiceAudio()
        val branch = if (broadcast) null else branchIndices.getOrNull(bestWorkBranch.selectedItemPosition)?.takeIf { it >= 0 }
        steeringBestWork = true
        updateBestWorkPreview()
        executor.execute {
            try {
                gateway.steerBestWork(brainId, turnId, work.episodeId, branch, text)
                main.post {
                    if (client !== gateway || activeTurnId != turnId) return@post
                    steeringBestWork = false
                    if (messageInput.text.toString() == original) messageInput.text.clear()
                    setStatus(if (branch == null) "Direction sent to all branches." else "Direction sent to branch ${branch + 1}.")
                    updateBestWorkPreview()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || activeTurnId != turnId) return@post
                    steeringBestWork = false
                    setStatus(friendlyError(error))
                    updateBestWorkPreview()
                }
            }
        }
    }

    private fun steerReply() {
        if (bestWork?.active == true) { sendBestWorkSteer(broadcast = true); return }
        val gateway = client ?: return
        val brainId = activeBrainId ?: return
        val predecessor = activeTurnId ?: return
        if (pausingTurn || cancelRequested || warmingTurnId != null) return
        val original = messageInput.text.toString()
        val input = original.trim()
        if (input.isEmpty()) { setStatus("Write a direction in the chat field first."); return }
        stopVoiceAudio()
        val turnId = UUID.randomUUID().toString()
        warmingTurnId = turnId
        setStatus("Steer requested; waiting for the original reply’s safe boundary…")
        updateActivityControls()
        executor.execute {
            var failure: Exception? = null
            try {
                gateway.streamChat(brainId, input, turnId, replacesTurnId = predecessor) { frame ->
                    main.post {
                        if (client !== gateway || selectedBrain?.id != brainId) return@post
                        if (warmingTurnId == turnId) {
                            if (frame !is ChatFrame.InputAccepted && frame !is ChatFrame.Token &&
                                frame !is ChatFrame.ReplyCommitted && frame !is ChatFrame.Result) return@post
                            if (cancelRequested || (activeTurnId != predecessor && activeTurnId != null)) return@post
                            warmingTurnId = null
                            chatActive = true
                            activeBrainId = brainId
                            activeTurnId = turnId
                            turnOutcome = null
                            cancelRequested = false
                            stopAcknowledged = false
                            pausingTurn = false
                            showBestWork(null)
                            clearToolReview()
                            if (messageInput.text.toString() == original) messageInput.text.clear()
                            appendMessage("human", input, true)
                            currentBrainText = StringBuilder()
                            currentBrainBubble = appendMessage("brain", "", true).apply { tag = "reply:$turnId" }
                            stopButton.isEnabled = true
                            setStatus("Steered reply started.")
                            updateActivityControls()
                        }
                        if (activeTurnId == turnId) consumeFrame(frame)
                    }
                }
            } catch (error: Exception) { failure = error }
            main.post {
                if (client !== gateway || selectedBrain?.id != brainId) return@post
                if (activeTurnId == turnId) finishChat(failure)
                else if (warmingTurnId == turnId) {
                    warmingTurnId = null
                    setStatus(failure?.let { friendlyError(it) } ?: "Studio did not accept the Steer. Queued messages were kept.")
                    updateActivityControls()
                }
            }
        }
    }

    private fun finishChat(error: Exception?) {
        val completedVoiceTurn = voiceTurn?.takeIf { it.id == activeTurnId }
        voiceTurn = null
        if (completedVoiceTurn != null && error is GatewayException && error.status == 401) {
            disconnectLocally()
            showPairPanel("This device pairing was revoked. Pair again in Studio.")
            return
        }
        val stopWasRequested = cancelRequested
        val wasCancelled = stopAcknowledged || error is GatewayTurnException && error.cancelled
        chatActive = false
        checkingResume = false
        activeTurnId = null
        val completedBrainId = activeBrainId
        activeBrainId = null
        stopButton.isEnabled = false
        updateBestWorkPreview()
        if (pendingToolReviews.isNotEmpty() && turnOutcome == null) turnOutcome = "approval-required"
        clearToolReview()
        currentBrainBubble = null
        if (turnOutcome in setOf("suspended", "detached", "steered", "approval-required")) {
            setStatus("Turn ${turnOutcome} · continue/review in Studio; queued messages were kept")
        } else if (error != null && !wasCancelled) {
            setStatus(friendlyError(error))
            if (currentBrainText.isEmpty()) appendActivityCard("The turn did not complete: ${friendlyError(error)}")
        } else if (wasCancelled) {
            setStatus("Turn stopped · ${queuedMessages.size} queued message(s) kept. Send continues the queue.")
        } else {
            setStatus(if (stopWasRequested) "Turn completed before Stop was confirmed; queued messages were kept"
                else if (turnOutcome == "no-reply") "Turn completed without a public reply" else "Ready${if (queuedMessages.isEmpty()) "" else " · opening queued message"}")
        }
        cancelRequested = false
        updateActivityControls()
        if (completedVoiceTurn != null) {
            val usable = error == null && !stopWasRequested && !wasCancelled &&
                turnOutcome !in setOf("failed", "suspended", "detached", "steered", "no-reply", "approval-required")
            // The stream reader has drained the matching terminal. A Stop
            // ACK or a generic cancelled error is not that evidence.
            val mayContinue = (error == null && completedVoiceTurn.result != null &&
                turnOutcome in setOf(null, "stopped", "native-stop", "no-reply")) ||
                (error is GatewayTurnException && turnOutcome == "stopped")
            voice.receiveReply(completedVoiceTurn.result.takeIf { usable }, completedVoiceTurn.ticket, mayContinue)
        }
        val next = queuedMessages.peekFirst()
        if (!chatActive && error == null && !stopWasRequested && !wasCancelled && warmingTurnId == null &&
            turnOutcome !in setOf("suspended", "detached", "native-stop", "stopped", "cancelled", "steered", "approval-required") &&
            next != null && next.brainId == completedBrainId && selectedBrain?.id == completedBrainId) {
            queuedMessages.removeFirst(); startChat(next.text)
        }
    }

    private fun pauseTurn() {
        val gateway = client ?: return
        val brainId = activeBrainId ?: return
        val turnId = activeTurnId ?: return
        if (pausingTurn || cancelRequested || warmingTurnId != null) return
        stopVoiceAudio()
        pausingTurn = true
        updateActivityControls()
        executor.execute {
            try {
                val requested = gateway.pause(brainId, turnId)
                main.post {
                    if (client !== gateway || activeTurnId != turnId) return@post
                    pausingTurn = requested
                    setStatus(if (requested) "Waiting for Studio to save the paused reply…" else "This turn can’t pause at its current point.")
                    updateActivityControls()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || activeTurnId != turnId) return@post
                    pausingTurn = false
                    setStatus(friendlyError(error))
                    updateActivityControls()
                }
            }
        }
    }

    private fun stopCurrentTurn(preserveVoiceTicket: Long? = null) {
        val gateway = client ?: return
        val brainId = activeBrainId ?: return
        val turnId = activeTurnId ?: return
        val replacement = warmingTurnId
        if (preserveVoiceTicket == null) stopVoiceAudio()
        else if (voiceTurn?.id != turnId || voiceTurn?.ticket != preserveVoiceTicket ||
            !voice.hasPendingInterruption(preserveVoiceTicket) || replacement != null || cancelRequested) return
        cancelRequested = true
        stopButton.isEnabled = false
        setStatus("Stop requested · awaiting Studio's turn acknowledgement…")
        executor.execute {
            try {
                if (replacement != null) runCatching { gateway.cancel(brainId, replacement) }
                val requested = gateway.cancel(brainId, turnId)
                main.post {
                    if (client !== gateway || activeBrainId != brainId || activeTurnId != turnId) return@post
                    setStatus(if (requested > 0) "Stop requested · waiting for the actual turn to settle"
                        else "No active matching turn was found; waiting for its terminal receipt")
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || activeBrainId != brainId || activeTurnId != turnId) return@post
                    stopButton.isEnabled = true
                    setStatus("Stop not confirmed: ${friendlyError(error)}")
                }
            }
        }
    }

    private fun showTaskFiles() {
        val gateway = client ?: return
        val brain = selectedBrain ?: return
        if (chatActive || learningActive || draftTaskFiles.isEmpty()) return
        val items = draftTaskFiles.toList()
        android.app.AlertDialog.Builder(this).setTitle("Task attachments")
            .setItems(items.map { it.displayName }.toTypedArray()) { _, index ->
                val file = items[index]
                android.app.AlertDialog.Builder(this).setTitle("Remove attachment?")
                    .setMessage(file.displayName).setNegativeButton("Cancel", null)
                    .setPositiveButton("Remove") { _, _ ->
                        if (client !== gateway || selectedBrain?.id != brain.id || chatActive) return@setPositiveButton
                        executor.execute {
                            try {
                                gateway.removeTaskFile(brain.id, file.id)
                                main.post {
                                    if (client !== gateway || selectedBrain?.id != brain.id) return@post
                                    draftTaskFiles.removeAll { it.id == file.id }
                                    updateActivityControls()
                                }
                            } catch (error: Exception) {
                                main.post { if (client === gateway && selectedBrain?.id == brain.id) setStatus(friendlyError(error)) }
                            }
                        }
                    }.show()
            }.setNegativeButton("Close", null).show()
    }

    private fun taskCaptureTarget(allowPendingScreen: Boolean = false, allowVoice: Boolean = false): CaptureTarget? {
        val brain = selectedBrain ?: return null
        val gateway = client ?: return null
        if (screen != CompanionScreen.CHAT || brain.readiness != "ready" || historyLoading ||
            checkingResume || chatActive || learningActive || liveObservation != null ||
            (!allowPendingScreen && screenConsent.pending) || (!allowVoice && (voice.isBusy || approvedVoiceStart != null))) return null
        return CaptureTarget(gateway, brain.id)
    }

    private fun foregroundChat(): Boolean =
        resumed && (Build.VERSION.SDK_INT < 29 || topResumed) && screen == CompanionScreen.CHAT

    private fun voiceTarget(allowVoice: Boolean = false): CaptureTarget? {
        if (!foregroundChat() || pendingCamera != null || activeMicrophone != null || captureReview != null ||
            queuedMessages.isNotEmpty() || draftTaskFiles.isNotEmpty() || uploadingTaskFile || buildingOnHost || mergingOnHost) return null
        return taskCaptureTarget(allowVoice = allowVoice)
    }

    private fun updateVoiceControl() {
        val target = voiceTarget()
        voiceConversationButton.text = if (voice.isBusy) "Stop voice" else "Voice conversation"
        voiceConversationButton.isEnabled = voice.isBusy || target != null
        onDeviceSpeechSetupButton.visibility = if (target != null && onDeviceSpeechSetup.supported()) View.VISIBLE else View.GONE
        onDeviceSpeechSetupButton.isEnabled = target != null && !onDeviceSpeechSetup.active
        interruptVoicePlaybackButton.visibility = if (voice.stage == VoiceConversation.Stage.SPEAKING) View.VISIBLE else View.GONE
    }

    private fun showVoiceNotice(notice: String?) {
        voiceConversationStatus.text = notice.orEmpty()
        voiceConversationStatus.visibility = if (notice == null) View.GONE else View.VISIBLE
    }

    private fun setupOnDeviceSpeech() {
        val target = voiceTarget() ?: return
        if (!hasWindowFocus() || onDeviceSpeechSetup.active || !onDeviceSpeechSetup.supported()) return
        val started = onDeviceSpeechSetup.start(Locale.getDefault()) { update ->
            if (client === target.gateway && selectedBrain?.id == target.brainId && foregroundChat() && !voice.isBusy) {
                showVoiceNotice(when (update) {
                    OnDeviceSpeechSetup.Update.CHECKING -> "Checking speech language…"
                    OnDeviceSpeechSetup.Update.DOWNLOADING -> "Downloading speech language…"
                    OnDeviceSpeechSetup.Update.REQUESTED -> "Speech download requested. Try voice once Android finishes."
                    OnDeviceSpeechSetup.Update.READY -> "On-device speech is ready."
                    OnDeviceSpeechSetup.Update.FAILED -> "Android couldn't set up this speech language. Try again."
                })
                updateVoiceControl()
            }
        }
        if (!started) showVoiceNotice("Android couldn't start on-device speech setup.")
        updateVoiceControl()
    }

    private fun cancelOnDeviceSpeechSetup() {
        if (!onDeviceSpeechSetup.active) return
        onDeviceSpeechSetup.cancel()
        showVoiceNotice(null)
        updateVoiceControl()
    }

    private fun chooseVoice() {
        val target = voiceTarget() ?: return
        if (!ForegroundVoiceAudio.isSupported(this)) {
            showVoiceNotice("Voice requires Android 12 or higher and an on-device speech recognition service.")
            return
        }
        cancelOnDeviceSpeechSetup()
        AlertDialog.Builder(this).setTitle("Start voice conversation?")
            .setMessage("Android recognizes speech on this device and sends finished transcripts to ${selectedBrain?.displayName ?: "Studio"}. With spoken interruption, you can speak while Studio is generating. During playback on supported echo-controlled routes, a compatible on-device recognizer can capture your next message; otherwise a local sound cue stops playback and you can speak when Listening appears. You can always tap Interrupt. No raw mic audio is sent to Studio.")
            .setNegativeButton("Cancel", null)
            .setNeutralButton("Start voice") { _, _ -> approveVoice(target, allowSpokenInterrupt = false) }
            .setPositiveButton("With spoken interruption") { _, _ -> approveVoice(target, allowSpokenInterrupt = true) }
            .show()
    }

    private fun approveVoice(target: CaptureTarget, allowSpokenInterrupt: Boolean) {
        if (voiceTarget() != target) return
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), VOICE_PERMISSION_REQUEST)
        } else {
            approvedVoiceStart = ApprovedVoiceStart(target, allowSpokenInterrupt)
            main.post { startApprovedVoice() }
        }
    }

    private fun startApprovedVoice() {
        val approval = approvedVoiceStart ?: return
        val target = approval.target
        if (!foregroundChat() || !hasWindowFocus()) return
        approvedVoiceStart = null
        if (voiceTarget() != target || checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) return
        val audio = ForegroundVoiceAudio(this) { foregroundChat() && hasWindowFocus() }
        val epoch = ++voiceCheckEpoch
        val verifiedAudio = object : CompanionVoiceAudio by audio {
            override fun prepare(ready: (String?) -> Unit) {
                checkVoicePairing(target, epoch) { audio.prepare(ready) }
            }
        }
        voice.start(verifiedAudio, allowSpokenInterrupt = approval.allowSpokenInterrupt, stopWaitingTurn = { ticket ->
            if (voiceCheckEpoch == epoch && client === target.gateway && selectedBrain?.id == target.brainId &&
                activeBrainId == target.brainId && foregroundChat() && hasWindowFocus()) stopCurrentTurn(preserveVoiceTicket = ticket)
        }) { text, ticket ->
            if (voiceTarget(allowVoice = true) != target || !hasWindowFocus()) false
            else { startChat(text, voiceTicket = ticket); true }
        }
    }

    private fun checkVoicePairing(target: CaptureTarget, epoch: Long, initial: (() -> Unit)? = null) {
        if (!voice.isBusy || voiceCheckEpoch != epoch || client !== target.gateway || selectedBrain?.id != target.brainId) return
        executor.execute {
            val failure = runCatching { target.gateway.checkVoicePairing() }.exceptionOrNull()
            main.post {
                if (!voice.isBusy || voiceCheckEpoch != epoch || client !== target.gateway || selectedBrain?.id != target.brainId) return@post
                if (failure != null) {
                    stopVoiceAudio("Voice stopped because the paired Studio connection could not be confirmed.")
                    if (failure is GatewayException && failure.status == 401) {
                        disconnectLocally()
                        showPairPanel("This device pairing was revoked. Pair again in Studio.")
                    }
                    return@post
                }
                initial?.invoke()
                if (voice.isBusy && voiceCheckEpoch == epoch) {
                    nextVoiceCheck = Runnable { checkVoicePairing(target, epoch) }.also { main.postDelayed(it, 4_000) }
                }
            }
        }
    }

    private fun endVoiceChecks() {
        ++voiceCheckEpoch
        nextVoiceCheck?.let { main.removeCallbacks(it) }
        nextVoiceCheck = null
    }

    private fun stopVoiceAudio(notice: String? = null, cancelSetup: Boolean = true) {
        approvedVoiceStart = null
        if (cancelSetup) cancelOnDeviceSpeechSetup()
        voice.stop(notice)
    }

    private fun stopVoiceByUser() {
        val cancel = voiceTurn?.let { voice.isWaiting(it.ticket) } == true
        stopVoiceAudio()
        if (cancel) stopCurrentTurn()
    }

    private fun liveTarget(allowPendingScreen: Boolean = false): CaptureTarget? {
        if (!foregroundChat() || pendingCamera != null || activeMicrophone != null || captureReview != null) return null
        return taskCaptureTarget(allowPendingScreen)
    }

    private fun updateLiveObservationControl() {
        liveObservationButton.text = when (liveStage) {
            ForegroundLiveObservation.Stage.OPENING, ForegroundLiveObservation.Stage.ACTIVE -> "Stop live observation"
            ForegroundLiveObservation.Stage.STOPPING -> "Ending live observation…"
            else -> if (screenConsent.pending) "Waiting for Android screen permission…" else "Live observation"
        }
        liveObservationButton.isEnabled = foregroundChat() && when (liveStage) {
            ForegroundLiveObservation.Stage.OPENING, ForegroundLiveObservation.Stage.ACTIVE -> true
            ForegroundLiveObservation.Stage.STOPPING -> false
            else -> liveTarget() != null
        }
    }

    private fun showLiveNotice(text: String) {
        liveObservationStatus.text = text
        liveObservationStatus.visibility = View.VISIBLE
    }

    private fun chooseLiveObservation() {
        val target = liveTarget() ?: return
        val brainName = selectedBrain?.displayName ?: return
        val sources = LiveObservationSource.entries
        showLiveConsent(AlertDialog.Builder(this).setTitle("Live observation")
            .setItems(sources.map { it.title }.toTypedArray()) { _, index ->
                if (liveTarget() != target) return@setItems
                val source = sources[index]
                val name = source.title.lowercase()
                val screenDetails = if (source == LiveObservationSource.SCREEN)
                    " Android will show a separate screen-sharing confirmation." else ""
                showLiveConsent(AlertDialog.Builder(this).setTitle("Share live $name?")
                    .setMessage("Share the phone’s $name with $brainName in Studio working memory while this chat is in the foreground.$screenDetails This does not attach a file, send a message, or start Learn. You can stop at any time.")
                    .setNegativeButton("Cancel", null)
                    .setPositiveButton("Share live") { _, _ -> startLiveObservation(target, source) })
            }
            .setNegativeButton("Cancel", null))
    }

    private fun showLiveConsent(builder: AlertDialog.Builder) {
        val dialog = builder.create()
        liveConsent = dialog
        dialog.setOnDismissListener { if (liveConsent === dialog) liveConsent = null }
        dialog.show()
    }

    @Suppress("DEPRECATION")
    private fun startLiveObservation(target: CaptureTarget, source: LiveObservationSource, screenGrant: LiveScreenGrant? = null) {
        liveConsent = null
        if (liveTarget() != target) return
        val permission = when (source) {
            LiveObservationSource.MICROPHONE -> Manifest.permission.RECORD_AUDIO
            LiveObservationSource.CAMERA -> Manifest.permission.CAMERA
            LiveObservationSource.SCREEN -> null
        }
        if (source == LiveObservationSource.SCREEN && screenGrant == null) {
            requestLiveScreen(target)
            return
        }
        if (permission != null && checkSelfPermission(permission) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(permission), LIVE_OBSERVATION_PERMISSION_REQUEST)
            return
        }
        val rotation = (if (Build.VERSION.SDK_INT >= 30) display?.rotation ?: 0 else windowManager.defaultDisplay.rotation) * 90
        val observation = ForegroundLiveObservation(applicationContext, target.gateway, target.brainId, source, rotation, screenGrant) report@{ stage, notice ->
            if (isFinishing || isDestroyed) return@report
            liveStage = stage
            if (stage == ForegroundLiveObservation.Stage.ENDED) liveObservation = null
            if (client === target.gateway && selectedBrain?.id == target.brainId) showLiveNotice(notice)
            else liveObservationStatus.visibility = View.GONE
            updateActivityControls()
        }
        liveObservation = observation
        observation.start()
    }

    @Suppress("DEPRECATION")
    private fun requestLiveScreen(target: CaptureTarget) {
        if (!screenConsent.request(target)) return
        try {
            val manager = getSystemService(MediaProjectionManager::class.java) ?: error("No MediaProjection service.")
            startActivityForResult(manager.createScreenCaptureIntent(), LIVE_SCREEN_PERMISSION_REQUEST)
        } catch (_: Exception) {
            screenConsent.resolve(null, SystemClock.elapsedRealtime())
            showLiveNotice("Android could not open its screen sharing picker.")
        }
        updateActivityControls()
    }

    @Suppress("DEPRECATION")
    private fun startApprovedScreenObservation() {
        val focused = foregroundChat() && hasWindowFocus()
        val target = liveTarget(allowPendingScreen = true)
        val approval = screenConsent.take(target, foreground = focused, now = SystemClock.elapsedRealtime()) ?: return
        if (target == null) return
        try {
            val size = if (Build.VERSION.SDK_INT >= 30) {
                val bounds = windowManager.maximumWindowMetrics.bounds
                boundedLiveScreenSize(bounds.width(), bounds.height())
            } else {
                val metrics = DisplayMetrics()
                windowManager.defaultDisplay.getRealMetrics(metrics)
                boundedLiveScreenSize(metrics.widthPixels, metrics.heightPixels)
            }
            val grant = LiveScreenGrant(approval, size, resources.configuration.densityDpi.coerceAtLeast(1))
            startLiveObservation(target, LiveObservationSource.SCREEN, grant)
        } catch (_: Exception) {
            showLiveNotice("Android could not prepare this screen for live sharing.")
            updateActivityControls()
        }
    }

    private fun stopLiveObservation(message: String = "Live observation ended.", cancelPicker: Boolean = true) {
        liveConsent?.dismiss()
        liveConsent = null
        // Only the outstanding OS chooser can survive its own Activity pause.
        if (cancelPicker) screenConsent.cancel() else screenConsent.discardApproved()
        liveObservation?.stop(message)
    }

    private fun chooseTaskAttachment() {
        val target = taskCaptureTarget() ?: return
        AlertDialog.Builder(this).setTitle("Attach to this task")
            .setItems(arrayOf("Choose file", "Take photo", "Record microphone")) { _, index ->
                if (taskCaptureTarget() != target) return@setItems
                when (index) {
                    0 -> chooseExperience(taskOnly = true)
                    1 -> takeTaskPhoto(target)
                    2 -> startTaskMicrophone(target)
                }
            }
            .setNegativeButton("Cancel", null).show()
    }

    @Suppress("DEPRECATION")
    private fun takeTaskPhoto(target: CaptureTarget) {
        if (pendingCamera != null || activeMicrophone != null || captureReview != null) return
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), TASK_CAMERA_PERMISSION_REQUEST)
            return
        }
        var localCapture: CapturedTaskMedia? = null
        try {
            val directory = File(cacheDir, "task-camera")
            if (!directory.isDirectory && !directory.mkdirs()) throw IOException("Could not open the private camera directory.")
            val file = File.createTempFile("photo-", ".jpg", directory)
            val media = CapturedTaskMedia(file, CapturedTaskMediaKind.PHOTO)
            localCapture = media
            val output = FileProvider.getUriForFile(this, "$packageName.capture", file)
            pendingCamera = PendingCamera(target, media, output)
            // The foreground camera app owns the shutter. Use full-size output, never the returned thumbnail.
            val intent = Intent(MediaStore.ACTION_IMAGE_CAPTURE).apply {
                putExtra(MediaStore.EXTRA_OUTPUT, output)
                clipData = ClipData.newRawUri("Camera photo", output)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
            }
            startActivityForResult(intent, CAMERA_REQUEST)
        } catch (_: Exception) {
            clearPendingCamera()?.media?.discard()
            localCapture?.discard()
            setStatus("Could not open the phone camera. You can still attach a photo file.")
        }
    }

    private fun clearPendingCamera(): PendingCamera? {
        val pending = pendingCamera ?: return null
        pendingCamera = null
        runCatching {
            revokeUriPermission(pending.uri, Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
        }
        return pending
    }

    @Suppress("DEPRECATION")
    private fun startTaskMicrophone(target: CaptureTarget) {
        if (pendingCamera != null || activeMicrophone != null || captureReview != null) return
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), MICROPHONE_PERMISSION_REQUEST)
            return
        }
        var recorder: MediaRecorder? = null
        var media: CapturedTaskMedia? = null
        try {
            val file = File.createTempFile("omni-microphone-", ".m4a", cacheDir)
            val capture = CapturedTaskMedia(file, CapturedTaskMediaKind.MICROPHONE)
            media = capture
            val input = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) MediaRecorder(this) else MediaRecorder()
            recorder = input
            input.setAudioSource(MediaRecorder.AudioSource.MIC)
            input.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
            input.setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
            input.setAudioSamplingRate(44_100)
            input.setAudioChannels(1)
            input.setAudioEncodingBitRate(96_000)
            input.setOutputFile(file.absolutePath)
            // The main-thread deadline finalizes a reviewable clip; the
            // recorder's own cap is a watchdog if that thread stalls.
            input.setMaxDuration(62_000)
            input.setOnInfoListener { source, event, _ ->
                if (activeMicrophone?.recorder === source && event == MediaRecorder.MEDIA_RECORDER_INFO_MAX_DURATION_REACHED) {
                    discardMicrophone()
                    setStatus("Microphone recording reached its limit and was discarded.")
                }
            }
            input.setOnErrorListener { source, _, _ ->
                if (activeMicrophone?.recorder === source) {
                    discardMicrophone()
                    setStatus("Microphone recording was interrupted. Nothing was attached.")
                }
            }
            input.prepare()
            input.start()
            activeMicrophone = ActiveMicrophone(target, capture, input)
            main.postDelayed(microphoneLimit, 60_000)
            recordingDialog = AlertDialog.Builder(this).setTitle("Recording microphone")
                .setMessage("Up to 60 seconds. Nothing is sent while recording.")
                .setPositiveButton("Stop recording") { _, _ -> stopMicrophone() }
                .setNegativeButton("Cancel") { _, _ -> discardMicrophone() }
                .setOnCancelListener { discardMicrophone() }
                .show()
            recordingDialog?.setCanceledOnTouchOutside(false)
        } catch (_: Exception) {
            if (activeMicrophone != null) discardMicrophone() else {
                runCatching { recorder?.release() }
                media?.discard()
            }
            setStatus("Could not start the microphone. Check permission and try again.")
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        val granted = grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED
        if (requestCode == VOICE_PERMISSION_REQUEST) {
            if (screen == CompanionScreen.CHAT) showVoiceNotice(if (granted) "Microphone allowed. Choose Voice conversation again to begin."
                else "Microphone access is off. Allow it in Android Settings to use voice.")
            return
        }
        if (requestCode == LIVE_OBSERVATION_PERMISSION_REQUEST) {
            // Permission may have put this Activity in the background. A callback never starts capture.
            if (taskCaptureTarget() != null) showLiveNotice(if (granted)
                "Permission granted. Choose Live observation again to begin."
            else "Sensor access is off. Allow it in Android Settings to share live.")
            return
        }
        if (requestCode == TASK_CAMERA_PERMISSION_REQUEST) {
            if (taskCaptureTarget() != null) setStatus(if (granted) "Camera allowed. Choose Take photo again to begin."
            else "Camera access is off. Allow it in Android Settings to take a photo.")
            return
        }
        if (requestCode != MICROPHONE_PERMISSION_REQUEST || taskCaptureTarget() == null) return
        setStatus(if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED)
            "Microphone allowed. Choose Record microphone again to start."
        else "Microphone access is off. Allow it in Android Settings to record.")
    }

    private fun endMicrophone(): ActiveMicrophone? {
        val active = activeMicrophone ?: return null
        activeMicrophone = null
        main.removeCallbacks(microphoneLimit)
        recordingDialog?.dismiss()
        recordingDialog = null
        return active
    }

    private fun stopMicrophone() {
        val active = endMicrophone() ?: return
        val finished = runCatching { active.recorder.stop() }.isSuccess
        runCatching { active.recorder.release() }
        if (finished) reviewCapture(active.media, active.target)
        else {
            active.media.discard()
            setStatus("No microphone clip was recorded. Try again.")
        }
    }

    private fun discardMicrophone() {
        val active = endMicrophone() ?: return
        runCatching { active.recorder.stop() }
        runCatching { active.recorder.release() }
        active.media.discard()
    }

    private fun reviewCapture(media: CapturedTaskMedia, target: CaptureTarget) {
        if (taskCaptureTarget() != target) { media.discard(); return }
        discardCaptureReview()
        captureReview = media
        val photo = media.kind == CapturedTaskMediaKind.PHOTO
        captureReviewDialog = AlertDialog.Builder(this)
            .setTitle(if (photo) "Photo ready" else "Microphone clip ready")
            .setMessage("Attach uploads the original to Studio for this draft. The brain only receives it when you send the message.")
            .setNegativeButton("Discard") { _, _ -> discardCaptureReview() }
            .setOnCancelListener { discardCaptureReview() }
            .setPositiveButton(if (photo) "Attach photo" else "Attach clip") { _, _ ->
                captureReview = null
                captureReviewDialog = null
                if (taskCaptureTarget() != target) { media.discard(); return@setPositiveButton }
                uploadFile(target.gateway, target.brainId, media.kind.displayName, taskOnly = true) { progress ->
                    media.transmit { name, mime, size, source ->
                        target.gateway.uploadExperience(target.brainId, name, mime, size, source, taskOnly = true, onProgress = progress)
                    }
                }
            }.show()
    }

    private fun discardCaptureReview() {
        captureReviewDialog?.dismiss()
        captureReviewDialog = null
        captureReview?.discard()
        captureReview = null
    }

    private fun chooseExperience(taskOnly: Boolean = false) {
        if (learningActive || taskOnly && chatActive) return
        stopVoiceAudio()
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            // Preserve arbitrary provider MIME types, including .skill ZIPs.
        }
        startActivityForResult(intent, if (taskOnly) ATTACHMENT_REQUEST else EXPERIENCE_REQUEST)
    }

    @Deprecated("Kept for API 26 compatibility with the framework picker")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == LIVE_SCREEN_PERMISSION_REQUEST) {
            val approval = data.takeIf { resultCode == RESULT_OK }
            val owner = screenConsent.resolve(approval, SystemClock.elapsedRealtime())
            if (owner != null && owner == taskCaptureTarget(allowPendingScreen = true)) {
                if (approval == null) showLiveNotice("Screen sharing was not approved. Nothing was shared.")
                else startApprovedScreenObservation()
            } else screenConsent.discardApproved()
            updateActivityControls()
            return
        }
        if (requestCode == CAMERA_REQUEST) {
            val pending = clearPendingCamera() ?: return
            if (resultCode == RESULT_OK) reviewCapture(pending.media, pending.target)
            else pending.media.discard()
            return
        }
        if (requestCode == BUILD_FILES_REQUEST) {
            if (resultCode == RESULT_OK && data != null) {
                val clips = data.clipData
                val uris = if (clips != null) (0 until clips.itemCount).mapNotNull { clips.getItemAt(it).uri }
                    else listOfNotNull(data.data)
                stageBuildFiles(uris)
            }
            return
        }
        if (requestCode == EXPORT_BACKUP_REQUEST) {
            val pending = pendingBackup
            pendingBackup = null
            if (resultCode == RESULT_OK && pending != null) data?.data?.let { saveBackup(it, pending) }
            return
        }
        if (requestCode == GENERATED_MEDIA_SAVE_REQUEST) {
            val pending = pendingGallerySave
            pendingGallerySave = null
            if (pending != null) {
                val uri = data?.data
                if (resultCode == RESULT_OK && uri != null) saveGeneratedMedia(uri, pending)
                else pending.file.delete()
            }
            return
        }
        if (requestCode == IMPORT_BACKUP_REQUEST) {
            if (resultCode == RESULT_OK) data?.data?.let { importBackup(it) }
            return
        }
        if (requestCode !in setOf(EXPERIENCE_REQUEST, ATTACHMENT_REQUEST) || resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        runCatching {
            contentResolver.takePersistableUriPermission(
                uri,
                data.flags and Intent.FLAG_GRANT_READ_URI_PERMISSION,
            )
        }
        learnExperience(uri, taskOnly = requestCode == ATTACHMENT_REQUEST)
    }

    private fun learnExperience(uri: Uri, taskOnly: Boolean) {
        val gateway = client ?: return
        val brain = selectedBrain ?: return
        if (learningActive || taskOnly && chatActive) return
        val metadata = fileMetadata(uri)
        uploadFile(gateway, brain.id, metadata.name, taskOnly) { progress ->
            val input = contentResolver.openInputStream(uri)
                ?: throw IOException("Android could not open this file.")
            input.use {
                gateway.uploadExperience(brain.id, metadata.name, metadata.mimeType, metadata.bytes, it,
                    taskOnly = taskOnly, onProgress = progress)
            }
        }
    }

    private fun uploadFile(
        gateway: OmniGatewayClient,
        brainId: String,
        fileName: String,
        taskOnly: Boolean,
        transfer: ((Long, Long?) -> Unit) -> JSONObject,
    ) {
        learningActive = true
        uploadingTaskFile = taskOnly
        updateActivityControls()
        attachButton.isEnabled = false
        learnProgress.visibility = View.VISIBLE
        learnProgress.progress = 0
        setStatus(if (taskOnly) "Attaching $fileName…" else "Reading $fileName without loading it all into RAM…")
        executor.execute {
            try {
                val result = transfer { written, total ->
                    if (total != null && total > 0) {
                        val progress = ((written.toDouble() / total.toDouble()) * 100).roundToInt()
                            .coerceIn(0, 100)
                        main.post {
                            if (client !== gateway || selectedBrain?.id != brainId || !learningActive) return@post
                            learnProgress.progress = progress
                            setStatus("Streaming $fileName · $progress%")
                        }
                    }
                }
                val file = if (taskOnly) gateway.taskFileReceipt(result) else null
                val summary = if (file == null) OmniGatewayClient.experienceReceipt(result, fileName).summary
                    else "Attached ${file.displayName} to this task."
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    if (file != null) draftTaskFiles.add(file) else appendActivityCard(summary)
                    setStatus(summary)
                    finishLearning()
                }
            } catch (error: Exception) {
                main.post {
                    if (client !== gateway || selectedBrain?.id != brainId) return@post
                    if (!taskOnly) appendActivityCard("Learning outcome not confirmed. Review Studio before retrying: ${friendlyError(error)}")
                    setStatus(friendlyError(error))
                    finishLearning()
                }
            }
        }
    }

    private fun finishLearning() {
        learningActive = false
        uploadingTaskFile = false
        updateActivityControls()
        attachButton.isEnabled = true
        learnProgress.visibility = View.GONE
    }

    private data class FileMetadata(val name: String, val bytes: Long?, val mimeType: String)

    private fun fileMetadata(uri: Uri): FileMetadata {
        var name = "mobile-experience"
        var bytes: Long? = null
        contentResolver.query(
            uri,
            arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE),
            null,
            null,
            null,
        )?.use { cursor ->
            if (cursor.moveToFirst()) {
                cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    .takeIf { it >= 0 }
                    ?.let { name = cursor.getString(it) ?: name }
                cursor.getColumnIndex(OpenableColumns.SIZE)
                    .takeIf { it >= 0 && !cursor.isNull(it) }
                    ?.let { bytes = cursor.getLong(it) }
            }
        }
        return FileMetadata(
            name = name,
            bytes = bytes,
            mimeType = contentResolver.getType(uri) ?: "application/octet-stream",
        )
    }

    private fun appendMessage(role: String, content: String, scroll: Boolean, insertAt: Int? = null): TextView {
        val wrapper = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = if (role == "human") Gravity.END else Gravity.START
            setPadding(0, dp(4), 0, dp(4))
        }
        val bubble = TextView(this).apply {
            text = content
            setTextColor(
                ContextCompat.getColor(
                    this@MainActivity,
                    if (role == "human") R.color.omni_on_accent else R.color.omni_text,
                ),
            )
            textSize = 14f
            setLineSpacing(0f, 1.12f)
            setPadding(dp(13), dp(10), dp(13), dp(10))
            maxWidth = (resources.displayMetrics.widthPixels * 0.86).roundToInt()
            background = GradientDrawable().apply {
                cornerRadius = dp(16).toFloat()
                setColor(
                    ContextCompat.getColor(
                        this@MainActivity,
                        if (role == "human") R.color.omni_human_bubble else R.color.omni_brain_bubble,
                    ),
                )
                if (role != "human") {
                    setStroke(dp(1), ContextCompat.getColor(this@MainActivity, R.color.omni_border))
                }
            }
            if (content.isBlank()) contentDescription = "Brain response streaming"
        }
        wrapper.addView(
            bubble,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ),
        )
        if (insertAt == null) messageList.addView(wrapper) else messageList.addView(wrapper, insertAt)
        if (scroll) messageScroll.post { messageScroll.fullScroll(View.FOCUS_DOWN) }
        return bubble
    }

    private fun appendActivityCard(content: String) {
        val card = TextView(this).apply {
            text = content
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.omni_muted))
            textSize = 10.5f
            setTypeface(typeface, Typeface.BOLD)
            setPadding(dp(11), dp(8), dp(11), dp(8))
            background = GradientDrawable().apply {
                cornerRadius = dp(10).toFloat()
                setColor(ContextCompat.getColor(this@MainActivity, R.color.omni_accent_soft))
            }
        }
        val wrapper = LinearLayout(this).apply {
            gravity = Gravity.START
            setPadding(0, dp(4), 0, dp(4))
            addView(card)
        }
        messageList.addView(wrapper)
        messageScroll.post { messageScroll.fullScroll(View.FOCUS_DOWN) }
    }

    private fun isNearBottom(): Boolean {
        val child = messageScroll.getChildAt(0) ?: return true
        return child.bottom - (messageScroll.height + messageScroll.scrollY) < dp(72)
    }

    private fun showPairPanel(message: String = "") {
        stopLiveObservation()
        stopVoiceAudio()
        showVoiceNotice(null)
        discardMicrophone()
        discardCaptureReview()
        clearPendingCamera()?.media?.discard()
        screen = CompanionScreen.PAIRING
        pairPanel.visibility = View.VISIBLE
        chatPanel.visibility = View.GONE
        connectionPanel.visibility = View.GONE
        connectionBadge.text = "OFFLINE"
        identityLabel.text = "Same persistent brain · companion disconnected"
        pairStatus.text = message
    }

    private fun showChatPanel() {
        if (client == null) { showPairPanel(); return }
        screen = CompanionScreen.CHAT
        pairPanel.visibility = View.GONE
        connectionPanel.visibility = View.GONE
        chatPanel.visibility = View.VISIBLE
        connectionBadge.text = "PAIRED"
        updateLiveObservationControl()
        updateVoiceControl()
    }

    private fun showConnectionPanel() {
        stopLiveObservation("Live observation stopped when you left chat.")
        stopVoiceAudio("Voice stopped when you left chat.")
        discardMicrophone()
        discardCaptureReview()
        screen = CompanionScreen.CONNECTION
        pairPanel.visibility = View.GONE
        chatPanel.visibility = View.GONE
        connectionPanel.visibility = View.VISIBLE
        connectionBadge.text = "PAIRED"
        connectedSessionLabel.text = "${selectedBrain?.name ?: "Studio"}\n${endpointInput.text}\n\nYour connection and ongoing work stay active."
        returnToChatButton.requestFocus()
    }

    /** Shared by the visible button and committed native Back invocation.
     * Dialogs, spinner popups and the file-picker activity retain their own
     * native Back handling before this Activity receives an invocation.
     */
    private fun handleCompanionBack() {
        val root = findViewById<View>(R.id.root)
        val keyboardVisible = ViewCompat.getRootWindowInsets(root)?.isVisible(WindowInsetsCompat.Type.ime()) == true
        when (companionBackTarget(screen, keyboardVisible)) {
            CompanionBackTarget.HIDE_KEYBOARD -> WindowInsetsControllerCompat(window, root).hide(WindowInsetsCompat.Type.ime())
            CompanionBackTarget.CONNECTION -> showConnectionPanel()
            // Root Back backgrounds this single-activity companion, keeping
            // its client, message views, draft, queue and running work alive.
            CompanionBackTarget.BACKGROUND -> moveTaskToBack(true)
        }
    }

    @Deprecated("Framework fallback only on API 26–32; newer Android uses OnBackInvokedDispatcher")
    override fun onBackPressed() {
        if (Build.VERSION.SDK_INT < 33) handleCompanionBack() else super.onBackPressed()
    }

    /** Isolate all API-33 symbols from class loading on older devices. Default
     * priority leaves IME and native popup/drawer handling ahead of app routes.
     */
    @android.annotation.TargetApi(33)
    private object Api33Back {
        fun register(activity: Activity, onBack: () -> Unit): Any {
            val callback = android.window.OnBackInvokedCallback { onBack() }
            activity.onBackInvokedDispatcher.registerOnBackInvokedCallback(
                android.window.OnBackInvokedDispatcher.PRIORITY_DEFAULT, callback,
            )
            return callback
        }

        fun unregister(activity: Activity, callback: Any) {
            activity.onBackInvokedDispatcher.unregisterOnBackInvokedCallback(callback as android.window.OnBackInvokedCallback)
        }
    }

    private fun disconnectLocally() {
        stopLiveObservation()
        stopVoiceAudio()
        voiceTurn = null
        resetResumeReview()
        client?.disconnectActiveChat()
        client = null
        clearSession()
        brains = emptyList()
        selectedBrain = null
        loadedBrainId = null
        historyGeneration++; historyLoading = false; historyRetryNeeded = false; hasOlderMessages = false; nextBeforeSequence = null
        queuedMessages.clear()
        chatActive = false
        showBestWork(null)
        activeTurnId = null; activeBrainId = null; learningActive = false
        warmingTurnId = null
        uploadingTaskFile = false
        draftTaskFiles.clear()
        copyingBackup = false
        buildingOnHost = false
        preparingBuildFiles = false
        buildMaterials.clear()
        buildMaterialLabel = null
        mergingOnHost = false
        checkingMergeOperations = false
        pendingBackup = null
        clearToolReview()
        resetQuestions()
        resetInstanceControls()
        resetBrainMap()
        updateActivityControls()
        showPairPanel("Local pairing removed. Revoke this device in Studio if it should never reconnect.")
    }

    private fun clearSession() {
        preferences.edit().clear().apply()
    }

    private fun setStatus(value: String) {
        liveStatus.text = value
    }

    private fun friendlyError(error: Exception): String = when (error) {
        is GatewayException -> error.message ?: "Studio rejected the request."
        is IllegalArgumentException -> error.message ?: "Check the companion address and code."
        else -> error.message?.takeIf { it.isNotBlank() }
            ?: "Could not reach Studio. Keep it open and check the companion address."
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).roundToInt()

    private fun interruptMicrophone() {
        if (activeMicrophone != null) {
            discardMicrophone()
            setStatus("Microphone recording stopped when chat left the foreground. Nothing was attached.")
        }
    }

    @android.annotation.TargetApi(29)
    override fun onTopResumedActivityChanged(isTopResumedActivity: Boolean) {
        super.onTopResumedActivityChanged(isTopResumedActivity)
        topResumed = isTopResumedActivity
        if (!isTopResumedActivity) {
            stopLiveObservation("Live observation stopped when chat left the foreground.", cancelPicker = false)
            stopVoiceAudio("Voice stopped when chat left the foreground.")
            interruptMicrophone()
        } else startApprovedScreenObservation()
        updateActivityControls()
    }

    override fun onResume() {
        super.onResume()
        resumed = true
        startApprovedScreenObservation()
        updateActivityControls()
    }

    override fun onPause() {
        resumed = false
        resumeReviewDialog?.dismiss()
        routerRangeDialog?.dismiss()
        routerWatch?.dialog?.dismiss()
        stopLiveObservation("Live observation stopped when chat left the foreground.", cancelPicker = false)
        stopVoiceAudio("Voice stopped when chat left the foreground.")
        updateActivityControls()
        interruptMicrophone()
        discardCaptureReview()
        super.onPause()
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) {
            startApprovedScreenObservation()
            startApprovedVoice()
            updateActivityControls()
        } else {
            // Android may open its own confirmation for an explicit language download.
            stopVoiceAudio("Voice stopped when chat lost focus.", cancelSetup = false)
            if (liveObservation?.source == LiveObservationSource.SCREEN) stopLiveObservation("Screen sharing stopped when chat lost focus.")
        }
    }

    override fun onDestroy() {
        resetResumeReview()
        stopLiveObservation()
        stopVoiceAudio()
        clearPendingCamera()?.media?.discard()
        if (Build.VERSION.SDK_INT >= 33) nativeBackRegistration?.let { Api33Back.unregister(this, it) }
        client?.disconnectActiveChat()
        pendingGallerySave?.file?.delete()
        pendingGallerySave = null
        executor.shutdownNow()
        super.onDestroy()
    }

    companion object {
        private const val EXPERIENCE_REQUEST = 7101
        private const val ATTACHMENT_REQUEST = 7102
        private const val IMPORT_BACKUP_REQUEST = 7103
        private const val EXPORT_BACKUP_REQUEST = 7104
        private const val BUILD_FILES_REQUEST = 7105
        private const val CAMERA_REQUEST = 7106
        private const val MICROPHONE_PERMISSION_REQUEST = 7107
        private const val GENERATED_MEDIA_SAVE_REQUEST = 7110
        private const val LIVE_OBSERVATION_PERMISSION_REQUEST = 7108
        private const val TASK_CAMERA_PERMISSION_REQUEST = 7109
        private const val LIVE_SCREEN_PERMISSION_REQUEST = 7111
        private const val VOICE_PERMISSION_REQUEST = 7112
    }
}
