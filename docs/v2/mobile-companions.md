# Phone and tablet companions

Use Omni AGI Studio from an Android phone, iPhone, or iPad while your brain runs on its Studio host. The companion shares that brain's conversation, learning, and permissions.

## Install and pair

Use a companion package compatible with your Studio version. Android installation uses an APK; an iPhone or iPad requires an appropriately signed and provisioned app.

1. Keep Studio running and open a brain's **Settings → Phone companion**.
2. For a physical device, enable **Allow phones on this trusted local network**.
3. Choose **Pair a phone**.
4. Enter the complete displayed address and the one-time code in the companion.
5. Select a ready brain and open chat.

The code expires after five minutes. Choose **New pairing code** if it expires. Copy the complete address, including the part after `#`: it identifies this Studio installation's secure connection.

Pairing a physical device requires a reachable Studio host on the local network. HTTP addresses are only for local development and supported emulators. Keep the host awake and connected while using the companion.

## Chat and history

Messages stream into the same conversation shown in Studio. Use **Load earlier** to read older messages. The brain picker stays locked while a reply, learning upload, or queued messages belong to that brain.

During a reply, queue a follow-up. You can remove queued messages or send the next one when the app offers that action. If work is stopped or interrupted, the queue is kept for you to review.

**Stop** sends a request to Studio. Wait for its result before assuming the work stopped. If the connection drops, inspect the conversation and Studio's status before resending a message.

Use **Resume saved reply** to continue an exact detached or inherited turn on the host without sending the original message again. Phone and browser show the saved input, retained files, and prior tool or media receipts for review. Confirm each complete disclosure page on the paired device. The host rechecks the checkpoint, permissions and source before continuing; it does not replay completed tools. For multiple inherited replies, use **Resume saved reply** again after each finishes. The queue keeps its saved order. The brain picker shows the saved architecture and, for a Mini, its BPW presets.

Retained-file review is paged without a four-file limit. It shows the exact saved file identities and their permissions. Approval does not start the reply, restore parent permissions, or grant access to original paths. After approval, choose **Resume saved reply** again. Declining leaves the reply paused.

If saved work needs configured MCP connections, review and reconnect each exact app on the companion. Existing HTTP, OAuth and local stdio configurations retain their host-side credentials and source checks. Complete a fresh provider sign-in separately when requested, then review the reconnection again. Reconnecting does not run a tool, replay historical subscriptions or resume the reply. Choose **Resume saved reply** again to check the next requirement.

During a reply you started or resumed on this device, expand **Best Work** to see branch drafts. Select one branch or **All branches**, type a direction in the message field, and choose **Steer with draft**. **Queue** still sends a follow-up only after the current turn ends.

Outside Best Work, use **Steer reply with draft** to redirect an open reply you started on this device. If that reply has already finished or Studio cannot hand it off, the draft is not sent as a new turn.

When **Review tool** is available, it shows the complete exact request that this companion can **Approve once** or **Decline**, even if the reply finishes before the review expires. Studio checks the pairing, current permissions, proposed action, delegated invocation and one-use approval before dispatch. Plugin and sensitive tool requests use the same full disclosure rather than a calculator-only subset. An approval does not enable plugins or change future permissions. Operating-system prompts remain owned by the host OS.

Companions can also review a read from an already-linked Obsidian vault or an Adobe Creative Cloud library or element lookup. The review shows the exact read and both required permissions. This adds no access to other files, credentials, account linking, or connector writes.

Open **Questions** to answer task choices and explicit confirmations saved for the selected brain. Sensitive confirmations require a deliberate response to the exact current request; timeout preferences cannot approve them. Your answer is saved to the same brain on the host.

**Brain controls** shows the current host state and lets you explicitly Load or Unload a ready brain, review RAM and context, create and restore Recovery Points, and export a backup. Studio validates resource changes against the selected brain. **Brain Map** shows saved regions and bridges. **Inspect saved modules** lists compatible committed modules. Open a connection module to read stored contacts, including sign, strength and resistance when the format supplies them. These views neither load a brain nor show live activity.

In **RAM & context**, you can also review and change **Auto-increase RAM** on a compatible Studio host. This lets Studio raise the selected brain’s allocation only when its existing measured resource policy allows it. It does not remove resource pauses or increase the device’s physical limit.

Use **Storage budget** in the same controls to choose Auto or enter an exact
Manual amount in GB. Where offered, **Use existing spill storage** enables or
disables spilling without revoking drive permissions. Disabling spill also
turns off **Auto-increase storage**. This is a separate confirmed save: Studio refuses a change that
would resize RAM or context. With the brain unloaded, browse folders on the
host from the companion, select one or more, and confirm their exact paths.
The host rechecks each folder's identity, native grant and current RCC
configuration. Approved folders are added without turning spill on or granting
ordinary tools access to their contents.

In **Accelerators**, review the host's devices and the brain's allocations. For a merged Mini, **Mini regional projections** lets you review the fixed device selection and original region assignments together. Unassigned regions stay on CPU while the restriction is enabled. Each selected device needs a region, and groups of two or more use dedicated NVIDIA GPUs. To remove the restriction, keep at most one selected device. Finish held work and unload the brain before saving. Studio still checks capacity, device availability, and acceleration eligibility; RAM and spill limits are unchanged.

In **Brain Map**, use the **Saved region graph** to see the current page's regions and their recorded links. Solid lines show containment and dashed lines show saved bridges. Select a region in the graph or list to see its saved owners. A registered owner can show aliases pointing to the same stored object, inspectable modules, and recorded Mini factor-stream formats and sizes. These are committed records, not estimates of live firing. Older saves without an owner catalog can still report it as unavailable.

Open a saved connection module and use **Go to row** to jump to a stored row. In **Saved connection graph**, select a column or row to see the contacts that touch it. The companion shows the stored scale, effective contribution, and physical contact coordinates when the module publishes them. These are paged, read-only views, separate from live activity.

Choose **List saved rows** in a saved connection or neuron control module to browse its committed row inventory. Where recorded, the list shows the row’s logical and physical addresses separately. Selecting a row opens its contacts or neuron controls from the same saved snapshot. If the module changed, reopen its row list. This does not load the brain or show firing.

Ultra brains also list saved neuron control modules. Open one to read its exact stored code and remainder by row and column. These values are not synapses or live firing measurements.

On compatible saves, **Inspect saved neurons** opens the synapses attached to a selected neuron. **Inspect saved assemblies** opens each assembly's stored members, including child assemblies, with **More** for additional pages. Select an endpoint in **Saved synapse graph** or a member in **Saved assembly graph** to inspect its contacts or open its own saved page. A synapse shows its saved sign and any strength or resistance fields that the architecture stores. Mini publishes owner and factor data instead of these sparse views.

**Inspect saved pathways** shows saved region counts and directed pathways with negative, zero, and positive contact totals. Select a region to open its saved neurons or a pathway to see contacts in that direction. Counts describe the saved state, not live firing.

Choose a **First router channel** and **Number of channels** (1–64), then **Watch live router activity** to see recorded firing frames on an already-loaded brain. The host may return fewer channels at the end of the router. A quiet brain may record no frames. Watching does not load a brain, start a chat, or replace a capture open in Studio. Stop watching or close the view to end the sample; captures also expire automatically. Channel numbers show native router channels, not words, ideas, or a map of meaning.

The **Live router graph** highlights channels that fired in the latest recorded frame and draws directed links for recorded transmissions in the selected contact window. Select a channel to see its observation and contacts. A transmission alone does not mean its target fired, and the companion does not attach these channels to saved regions.

Use **Graph zoom** to scale the current saved or live graph from 40% to 800%. Expand the graph for more room, scroll to pan, or reset it to its starting position and 100% zoom. These controls do not change the saved page, the selected channel, or the live capture.

The **Saved region graph** and **Combined saved Brain Map** open in **2D**. Choose **3D** and use the rotate arrows to look around the same saved graph. **Reset rotation** returns to the starting angle. The positions are layout only, not anatomy or activity. On a dense map, switch to **2D** for the full list of labeled nodes. You can still select and inspect the same records in either view.

**Read combined Brain Map** shows saved layers from one consistent snapshot. Use **Next map page** to advance layers with more results; layers already at their last page stay visible. If Studio saves a new snapshot, reopen the combined map. Select an item to see its details. The live router graph stays separate.

To inspect a directed pathway from the combined map, select one of its regions and choose **Open pathway** in the graph details, or select the pathway in the record list. Use **Next map page** or **More** for the rest of its saved contacts. These pages stay on the snapshot you opened; if Studio saves a new version or the map expires, reopen the combined map before trying again.

Use **Inspect saved activation bands** to open a region’s saved quiet, medium, or high activity group and inspect its stored neurons. Like the saved pathway view, this reads the committed snapshot; it does not show live firing.

On compatible routers, turn on **Observe contact transmissions** before starting. Set the **Contact offset** and **Number of contacts** (1–128; default 16). **Previous contacts** and **Next contacts** move through the admitted range without restarting the observation. Each window shows its own recorded transmissions; hard-spike frames keep their history. Contributions are not evidence that the receiving neuron fired. Stop watching before entering a new range, offset, or contact count.

Open **Brain settings** under **Brain controls** (then **More** on Android), or in the browser companion, to review Active mode, Best Work, the extra Best Work candidate count, and Auto-load. Chat learning stays enabled for saved brains. Confirm one change at a time; if Studio settings changed since your review, refresh before trying again. Changing Auto-load saves the preference without loading a brain now.

Open **Plugins and tool permissions** to review the selected brain's grants and installed plugins. Tool permissions, installed plugin versions and plugin access changes are reviewed on the paired device. Confirm every page of the exact change before the host can apply it. An expired pairing or changed source invalidates the review.

Use **Edit Studio appearance and workspace** in the same panel to change the Studio installation’s color mode, palette, visual style, workspace layout, in-app notifications, or composer button during replies. The companion interface, saved profiles and plugin theme selection are unchanged. **Edit ordinary question timeout** requests a separate change for the selected brain. It can affect eligible pending questions, but cannot answer an explicit confirmation or change a tool approval.

For a main brain, the same panel shows its saved **Agent family** settings.
You can turn agent forking on or off, set the simultaneous fork limit, or
change whether agents can override the inherited Best Work preference. Approve
the exact change on the companion. Saving does not start a task or bypass resource
limits; excess native forks can pause without losing their work.

The **Acceleration** control in the same panel shows and changes the host's master switch. Review the installation-wide change on the paired device. It does not change model weights, tools, or permissions.

On a paired browser, iPhone, or Android device, use **Draft a plugin** or open an installed manual plugin and choose **Draft a new version**. Edit, paste, import or export the complete [Omni plugin package](plugins.md), including its installed source. A version draft retains the package ID and needs a new version number. Review every source page on the companion. Approval saves a new package disabled or a new version inactive; it does not run code or change grants. Larger packages use metadata RAM admission rather than a separate small-draft limit. Keep credentials out of package source.

Under **Model provider keys**, save, replace or remove a key for a supported
provider, including endpoint-scoped keys. Key changes and provider sign-in
require HTTPS or a same-machine loopback connection with LAN access disabled.
The companion cannot read back an existing key. Removing a stored key does not
revoke it at the provider. These reviewed app-wide changes neither enable a model
nor call it.

Under **Model connections**, configure Assistant and Reviewer models, including local servers, CLI presets, model paths, executable paths, local RAM reservations and context sharing. Save a new provider or endpoint disabled first, then review enabling it separately. Saving a connection neither runs a CLI nor calls the model; existing RCC and permission checks still apply.

Use the provider sign-in controls for Google Workspace or installed Codex and Claude CLIs. Open the provider-owned link on your device, enter a device code where offered, or paste the requested callback/code into the same sign-in panel. Credentials remain owned by the host/provider. Google Workspace uses one shared account for Gmail, Drive, Docs, Sheets, Slides and Calendar. Signing in changes no tool permissions or enabled services. Cancel or end the pairing to stop an unfinished sign-in.

Under **MCP connection names**, choose a configured connection and enter a new plain-text display name. Review its old and new names and whether the label applies to this brain or the installation. A rename does not reconnect, change credentials or grant access. Refresh if its settings changed while editing.

A disconnected configured MCP app can offer reconnection and, for HTTP OAuth, provider sign-in on the companion. Review its complete current connection source before reconnecting. A fresh sign-in and a connection handshake are separate explicit actions; neither replays saved tools or subscriptions.

**Advanced settings** lists the same registered host operations and input schemas as Studio. Inspect a read-only operation directly, or edit its JSON arguments and review a change page by page. This includes native backend and trusted application-module settings. Results remain fully expandable and copyable; this is not arbitrary IPC or a permission bypass.

Open **Generated media** in the same menu on a phone to browse saved images, audio, and videos for the selected brain. Choose a file explicitly to verify and download it, then open it in a supported viewer or save a copy. Refresh the list if the file's playback access expires. Use Studio for files over 1 GiB.

Open **Agents & native forks** to see the selected brain's direct native forks and recent external helpers. When the parent is idle and its permissions and resources allow it, confirm **Create saved fork** to make an unloaded child on Studio. This does not start a task. Use **Queue fork task** to send a message that can load and run the selected fork on Studio when resources are ready. It does not start a merge.

To return learned state to a parent, select **Review merge** and confirm the exact fork, parent, and changes shown. The fork is kept. Studio rechecks both saved revisions and refuses a changed or conflicting review. Stop is available before applying starts; refresh the job before retrying an interrupted merge.

Use **Attach** to take a photo or record a short microphone clip for your draft. For continuous input instead, open **Live observation** in chat, select **Microphone** or **Camera**, and confirm. If the device asks for camera or microphone permission, grant it and choose **Live observation** again to begin. On Android, choose **Screen** and approve the system picker. On iPhone or iPad, **App screen** shares only the Omni companion in the foreground; **Full device screen** uses Apple's broadcast picker to share across apps on a provisioned device. It can include visible notifications. Screen sharing does not include audio. Studio receives temporary working observations, not attachments or learning material. Stop with **Stop live** or the system sharing indicator; switching brains, disconnecting, or leaving chat stops the share. Only the separately approved iOS full-device broadcast can continue after switching apps.

For a spoken back-and-forth, select **Voice conversation** in foreground chat. Android requires Android 12 or newer and an on-device recognizer; iPhone and iPad require on-device recognition for the selected language. On Android 13 or newer, **Set up on-device speech** lets you request the current speech language from Android without opening the microphone. The app sends the finished transcript as a normal message on Studio and reads the completed reply aloud using the platform voice. It keeps your typed draft. Tap **Interrupt** to stop playback and listen again. With **spoken interruption** enabled, supported iPhones, iPads, and Android 13 or newer devices can recognize your next message on-device during playback on an echo-controlled route. If the Android recognizer cannot use that audio input, a local sound cue stops playback instead; wait for **Listening** before speaking again. On other audio routes, use **Interrupt** and wait for listening to start. Raw voice audio stays on the device. Leaving the foreground stops local audio. **Stop voice** also asks Studio to stop a pending reply started by that voice session.

With spoken interruption enabled, you can also speak while Studio is
generating. If the companion captures a final transcript, it keeps it on
the device until Studio confirms the previous turn ended. A Stop
acknowledgment alone does not send it. If your speech already started when
Studio finished, the companion gives the on-device recognizer a short time
to finish before playing the old reply. Unconfirmed turns do not send the
interruption.

If a transcript is identified as playback echo, the reply keeps playing.
On a supported audio route the companion can retry on-device recognition once
after it hears fresh quiet.

On Android and iOS, open **Brain controls → Training & Evolution** to review saved runs. On a quiet, loaded brain, you can confirm Nap, train from text you enter, or learn from retained replay if the brain supports it. These isolated runs do not install automatically. Refresh the saved runs, then review and confirm any Stop, Install, or Rollback that Studio offers. Use Studio to register protected evaluation data or inspect detailed errors; the phone never sends host file paths.

Use **Import backup** on the connection overview to send an `.omni` file to Studio. Phone exports are self-contained. **Include raw chat history, action arguments and outputs** is checked by default. Uncheck it to [exclude these records and their recovery copies](USER_GUIDE.md#keep-private-exports-private). The companion will not save a history-free export if the host cannot confirm that choice. Learned memory can still contain private details. Imported brains start unloaded.

Use **Build** on the connection overview to create a brain on Studio. Choose an architecture and, for Mini, a BPW. You can add initial files and choose whether to personalize before confirming. The same paired device can see or remove files it staged for a Build that has not started. **Merge** combines compatible saved brains on Studio while leaving the parents intact.

The [Back controls](navigation.md) return to the connection overview while retaining your chat state.

## Use a browser

Generate a new pairing code in **Settings → Phone companion**, then choose
**Open browser companion**. If you're on another device, open the host's
approved HTTPS address with `/companion/` appended before any `#` fingerprint.
Your browser must trust the host certificate; the browser does not use the
native app's certificate pin. Pairing belongs to the current tab, so reloading
requires a fresh code. Browser pairings expire and can be revoked from Studio;
they are not stored in the native companion pairing file.

The browser uses Studio for inference and training. It can chat, pause, stop,
resume or steer an eligible reply, inspect and steer Best Work, adjust RAM and
context, view the saved Brain Map, and manage recovery points. It also supports
Build, Merge, Learn, portable backup import/export, and the same guarded
Training & Evolution commands. Under **Brain controls**, choose a current
backup, original backup, or private archive with Recovery Points. Each download
requires confirmation. A browser without streaming Save As should use Studio for large exports.

Use **Start voice conversation** if your browser supports speech recognition and playback. After you confirm, the browser listens for one utterance, sends its final text to the selected brain on Studio, and speaks the saved reply on your device. Your typed draft is kept. With **Hands-free interrupt** enabled, an echo-cancelled microphone checks sound levels while the brain replies or the browser speaks. Supported browsers with an installed on-device recognizer can recognize your next message during playback. Otherwise, wait for **Listening** after playback stops or the current reply settles. **Interrupt playback** and **Stop reply** still work manually. The browser's ordinary speech service may process microphone audio online; raw voice audio is not sent to Studio by this feature. This is separate from native brain audio and from **Live observation**.

Before starting voice, choose **Set up on-device speech** if your browser offers it. The browser may download a pack for its current language. Setup does not open the microphone or start a conversation. After setup reports ready, voice uses on-device recognition in both ordinary and hands-free listening. If the language pack becomes unavailable in that session, voice stops without switching online. If you skip setup, the browser's ordinary speech service may process audio online as described in the start confirmation.

With on-device recognition, a complete interruption spoken while Studio is
still generating is kept locally until the previous turn is confirmed ended.
If that confirmation is lost, the browser does not send the interruption.
If it identifies playback echo, it keeps speaking and waits for fresh speech.
**End voice conversation** stops local audio and asks Studio to stop any
pending reply already started by that voice session. Check chat for its status.

In the browser conversation, **Capture media** can record short microphone,
camera or screen clips where the browser offers those permissions. Review the
clip, then attach it to the next message. Clips are not sent automatically or
used as training material, and this is not a continuous live call. **Questions**
and **Tool approvals** use the same limited review rules as the phone apps.
The browser also supports staging initial files before Build and pausing,
resuming, or stopping eligible saved Merge operations.

For continuous input, open **Live observation** on a loaded brain. Select
camera, microphone, or screen and approve the browser's request. Studio
receives frames as temporary working observations. They are not attachments,
don't start a training job, and don't automatically send a message or start a
two-way call. Choose **End live observation** to stop. Availability depends
on the browser, its permissions, and the host runtime. Unmeasured visual
streams use Studio's conservative fallback.

Use **Saved generated media** to open an image, play audio or video your
browser supports, or save an available file. The browser fetches the selected
brain's output from Studio. Large files can use streaming Save As where the
browser supports it; otherwise use Studio.

Use **Accelerators** under the phone's brain controls, or **Accelerator
allocation** in the browser, to review the host's detected devices and confirm
an allocation. Studio still checks fit and device compatibility.

## Learn from a file

Choose **Learn** and select a document, media file, ZIP, or `.skill` bundle. Studio processes the upload using its learning pipeline. Check the result for warnings or rejected content.

Learn adds training material and keeps a private source copy on Studio so a
paused dataset can resume from the same bytes. Use **Attach** to add a task-only
file to the next message without starting learning. Remove an unneeded file
from the pending attachments before sending.

For skills with supporting references or scripts, upload the complete ZIP or `.skill` bundle. Scripts are read as learning material; uploading them does not run them.

## Host and device boundaries

The host still runs the brain and owns its files, credentials and operating-system permissions. Companion confirmations do not bypass an OS security prompt or install a missing vendor runtime. **Brain Map** provides full catalog, cortex and substrate controls, source-specific filters, cursor paging and complete saved-record details; these inspect the same saved sources rather than inventing live activity.

## Disconnect or revoke access

Use the companion's disconnect control to leave its connection. In Studio, use the **Paired devices** list to revoke a device, or choose **Stop mobile access** to close the gateway. Pair again to reconnect after access is revoked.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| Cannot connect | Studio is running, local-network access is enabled, both devices can reach each other, and the host firewall permits the connection. |
| Pairing code rejected | Request a new code and enter it before it expires. |
| Certificate or address error | Copy the entire address from this Studio installation again. |
| Reply interrupted | Check the host and network, then inspect history before sending again. |
| Brain cannot be selected | Finish or stop current work and review its queued messages. |
| Learning reports warnings | Review the source format and receipt in Studio; use a complete bundle for multi-file skills. |

## Build a companion from source

Developer instructions: [Android](../../mobile/android/README.md) · [iPhone and iPad](../../mobile/ios/README.md).

The companion API uses schema 1 and protocol 2. See the client source and [integration reference](INTEGRATIONS.md) when implementing another client.
