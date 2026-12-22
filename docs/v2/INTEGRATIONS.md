# Connections and tools

Connect services to Omni AGI Studio, choose what a brain may access, and use those capabilities from chat. Most setup lives in **Tools & permissions**. Learning jobs are available in **Training & Evolution**, and resource settings live in **Settings → Memory & storage**.

## Find the right connection

| You want to… | Use |
| --- | --- |
| Connect an online service or installed local bridge | **Connected apps** using MCP |
| Find a connector by name or by the task you want it to do | [MCP Library](mcp.md#connector-library) |
| Connect Gmail, Drive, Docs, Sheets, Slides and Calendar with one sign-in | [Connect Google Workspace](mcp.md#connect-google-workspace) |
| Ask another AI for help or review proposed actions | **Assistant & reviewer** |
| Learn from another model's responses | **Teacher learning** or **Local GGUF teacher** |
| Check or edit your calendar | [Calendars](calendars.md) |
| Use Creative Cloud Libraries or process PDFs | [Adobe connections](adobe-connected-apps.md) |
| Set reminders, calculate, convert units or use maps | [Everyday utilities](everyday-utilities.md) |
| Add tools, themes, panels or backend features | [Add-ons and plugin SDK](plugins.md) |
| Run a brain on your own server or a GPU rental | [Remote hosting](remote-hosting.md) |
| Let a brain delegate work to copies of itself | [Agents and self-forking](agent-forks.md) |
| Chat with the desktop brain from a phone | [Mobile companions](mobile-companions.md) |

## Choose access for each brain

Connecting an account and allowing a brain to use it are separate steps. Review the tool's access level in **Tools & permissions**:

| Level | Behavior |
| --- | --- |
| **Off** | Blocks the capability |
| **Ask** | Presents the exact proposed action for approval |
| **Auto** | Allows eligible actions automatically; higher-risk actions can still require review |
| **Full** | Allows the capability within its supported scope without the ordinary Ask step |

A tool that calls another tool still needs permission for the underlying action. For example, a custom tool cannot use a disabled file or shell capability simply because the custom tool is enabled.

Approving one action applies to that exact request. A dialog answer, account login or returned document does not grant unrelated tool access. When an operation is waiting for approval, review its arguments and destination before choosing.

## Connect an app with MCP

MCP is a protocol that lets services expose tools and data to Omni. It supports both online services and bridges installed on your computer.

If you don't know which connector you need, open **Personalization → MCP Library**
or **Browse MCP Library** in the connection form. Start with **Recommended** or
choose **Show all** for the full catalog. **Add app-wide** saves a supported
remote endpoint disabled; it does not sign in or grant a brain access. See the
[connector library](mcp.md#connector-library) for enabling it.

For Google's six Workspace services, choose **Connect Google Workspace** under
**Add an app or integration** and review the requested access in your browser.
Only approved services can connect, and each keeps its own tool permissions.
Switch off an individual service to leave the others connected; **Disconnect
account** in **Google Workspace account** signs out the whole group.

For another service you already know:

1. Open **Tools & permissions → Connected apps & learning**.
2. Under **Connected apps**, expand **Add an app or integration**.
3. Select a setup option, or choose a custom connection.
4. For an online service, enter its **Service address**. For a local bridge, enter its **Installed bridge executable**.
5. Expand **Advanced connection details** if you need arguments, a bearer token or credential environment variables.
6. Choose whether to **Add for all instances**, optionally excluding specific brains, then select **Add connection**.
7. Complete **Account connection** when the service requires sign-in, and review the tools it exposes.

A setup option provides connection details; you still need an installed bridge or an eligible service account. A local bridge uses an absolute executable path and one argument per line. Online connections use HTTPS, except supported loopback development addresses.

### Control which brains can use a connection

The device-wide **MCP-based apps enabled on this device** switch, the current brain's **Allow MCP-based apps** switch, each **App enabled** switch and the per-brain override all apply. A broader Off setting takes precedence.

Use the per-brain selector to inherit the server default, turn it on, or turn it off for that brain. Every exposed tool also follows its own tool permission.

**Remove connection** removes the saved connection and credentials from its selected scope. Completed results remain in history. Disabling a connection stops its active transport and retires its live subscriptions.

### Authentication and folder disclosure

HTTP services can use a bearer token or supported OAuth/OIDC sign-in. Use the account controls to connect, disconnect or replace credentials. Enter secrets in those controls rather than in chat or an ordinary form requested by a service.

Some services ask which project folders they should know about. **Filesystem disclosures and diagnostics** lets you select and review the exact folders to disclose. Sharing their names and file URIs does not itself grant the service file access. Reconnection or a changed selection requires a current review.

### Tools, resources and interactive apps

A connection can expose tools, readable resources, prompt templates and completions. Supported resource subscriptions can notify Omni about changes while the connection is active.

Some tools return an interactive app alongside the result. Open it from the action card. It can display inline or request supported fullscreen mode. **Close** ends that view; reopening saved output does not rerun the original tool.

App requests for network access, links or tools appear in Studio's review controls. The embedded app does not receive Studio's credentials or ordinary desktop access. Imported interactive results remain inactive until explicitly reviewed.

A service may ask the loaded brain to produce a private sample. Studio lets you review the proposed input and the output before sharing it. Supported inputs are text and inline image/audio data. Sampling does not automatically add a normal conversation turn or learning update.

### Long-running service tasks

For services that support background tasks, the initial reply can acknowledge a job before its result is ready. Inspect the task's state, then retrieve its result when available.

**Stop waiting** stops Omni's local wait. Remote cancellation is a separate action and must be supported by the service. If the connection is lost after a request, inspect its retained status before trying again; the service may already have performed the action.

## Separate external advice

Use **Assistant & reviewer** when you want a second model's advice about the
current task, without asking Omni to learn a lesson. You can choose a hosted
provider, an installed local model server, or a supported signed-in CLI.

Open **Models** in the main app's top bar to link accounts, local servers or CLIs without opening a brain. The **Assistant** and **Action reviewer** tabs have separate app-wide model, context and output-budget settings. Each brain keeps its own activation, permissions and history.

### Ask the assistant

1. Open **Models**, choose the Assistant connection and make it available across the app.
2. Choose a provider and model. Add your provider key, configure your local endpoint, or use the CLI's own sign-in.
3. Select which recorded task/activity context to share, then save.
4. Inside a brain, open **Assistant** and enable it for that brain. Write your question and choose **Preview shared context**.
5. Review the exact request, then choose **Send to assistant**.

Drafting or previewing does not send a request. Replies stay in the assistant panel and its saved history. You can use **Stop advice request** while one is active.

For Ollama, start your own trusted local server and select an installed model. The usual endpoint is `http://127.0.0.1:11434/v1`. Omni does not start the server or download models for you. A local endpoint can still forward requests elsewhere if that server is configured to do so.

### Review proposed actions

Enable **pre-action review** in the **Action reviewer** tab to have the selected model review new tool actions. Review holds an action for at least one second and until review finishes. Flagged or failed reviews ask you to decide.

The reviewer uses the proposed operation and selected recorded context. It cannot inspect hidden intentions or guarantee that an action is safe, and it cannot override a disabled tool.

Provider keys stay on the device, outside the brain and its exports. Requests may incur provider charges. Shared context and retained replies can contain private task data, so review the preview and export contents accordingly.

## API teachers

Use **Teacher learning** to ask another model for material the brain can learn
from. The teacher picker lists hosted providers, local model servers and a
custom compatible HTTPS API. Groq and CLI connections are available for
assistant/reviewer advice, not as teachers. See the
[teacher connection reference](api-teacher-model-discovery.md#connection-reference)
for the provider list and which connections support model discovery.

1. Choose the provider.
2. For a configurable endpoint, enter its address. If the provider requires a
   key, enter it and choose **Store key**.
3. Enter a **Model** ID, use **Choose from provider models**, or select a maintained catalog entry.
4. Write **Learning questions · one per line**.
5. If available, select the generated media you want included in the lessons.
6. Choose **Learn from teacher**.

Model listings reflect the provider account or local inventory. A listed ID may still require different access or lack a requested output type. The manual field remains available. See [model discovery](api-teacher-model-discovery.md) and [model catalogs](model-catalog.md).

Ollama uses an installed model on a local server (the default is
`127.0.0.1:11434`) and needs no API key. Cloud model entries aren't local
teachers. If you have a GGUF file instead of a running server, open **Training
& Evolution → Learn with a local teacher**. This **Local GGUF teacher** uses
the runtime and file you select; it supplies lessons, not an imported Omni brain.

Use **Pause learning**, **Resume learning** and **Stop learning** to manage the job. If a provider request or learning update has an uncertain result, choose **Inspect uncertain questions**. The available review actions let you skip, recheck a received response, or permit another attempt. A retry can repeat provider billing or a learning update, so inspect the saved outcome first.

Teacher responses and provenance remain in the brain's learning history. Keys and running provider sessions do not transfer with a brain export.

## Calendars, Adobe and maps

**Calendars** connects Google Calendar and Outlook / Microsoft 365 with browser sign-in, and Apple / iCloud through CalDAV. Connections start read-only. Event writes need both account write access and the brain's tool permission. See [calendar setup and supported event types](calendars.md).

**Creative Cloud** appears when an eligible Adobe client has been configured in the backend. Choose **Connect account** to sign in. Libraries tools can read libraries/elements, create or rename libraries, add RGB colors and archive elements. Separately configured **Adobe PDF Services** supports document inspection, extraction, conversion, page operations, combination and form filling. See [Adobe setup](adobe-connected-apps.md).

**Private map connections** provides Photon place search and reverse lookup. The default coordinate map works offline. **Optional basemaps** adds authorized XYZ or Mapbox static imagery. See [location and maps](everyday-utilities.md#location-and-maps).

## Built-in tools

You can ask for these actions directly in chat. Their availability depends on the brain's permissions and the host's supported runtime.

| Capability | Tool IDs | Typical use |
| --- | --- | --- |
| Date and time | `system.time` | Current date, time and time zone |
| Reminders and tasks | `studio.schedule` | Timers, repeated work, notifications and scheduled wakeups |
| Stopwatch and performance | `studio.stopwatch` | Laps and observed output speed |
| Calculator and conversions | `utility.calculate`, `utility.convert` | Arithmetic, units, time zones and durations |
| Device location | `system.location` | A single permitted location reading |
| Profile | `user.info` | The personal details the user saved |
| Resource information | `system.stats` | Available host memory, device and sensor readings |
| Files | `system.files` | List, search, read pages or segments, and write files |
| Current attachments | `task.attachments` | Read files attached to this task |
| Clipboard | `studio.clipboard`, `system.clipboard` | The brain's saved clipboard or the host's text clipboard |
| Terminal and code | `system.shell`, `code.execute` | Permitted host commands and code |
| Managed environments | `runtime.sandbox`, `runtime.vm` | Create, load and run supported sandboxes/VMs |
| Web | `web.search`, `web.fetch` | Search, fetch and inspect selected web images |
| RAG | `rag` | Retrieve ranked passages using `folder` (host RAG folder), `page` (also requires Web fetch) or `search` (also requires Web search). All take a query; only page takes a URL. |
| Specific learning | `data.learn` | Learn from a source and goal |
| Fact checking | `data.fact-check` | Investigate selected claims from chat |
| Resource changes and merging | `studio.resources`, `studio.merge` | Review allocation changes or prepare a merge through chat |
| Saved actions | `studio.automation` | Create and run reusable action files |

For common time and calculation examples, see [Everyday utilities](everyday-utilities.md). For files, clipboard and environment setup, see [File tools](file-tools.md), [Clipboards](clipboard.md), [Managed environments](managed-environments.md) and [Administrator access](administrator-access.md).

### Run a terminal command

In **Tools & permissions**, check **System shell** (Ask by default). For example,
ask in chat: “Run `git status --short` in my project folder and explain the
output.” Give the full folder path. Review the command and working directory
before approving. Commands run on the computer hosting the brain, using
PowerShell on Windows or `/bin/sh` on macOS and Linux, not on a linked phone.
Administrator access is a separate permission and starts off.

### Attach or learn from a file

**Attach** adds material to the current task. **Learn** starts the learning workflow. Attaching a file or folder does not automatically create a dataset-learning job.

A folder attachment is saved as one sealed container with its relative hierarchy. Task reads use the saved copy. If file access is Off, an explicit review can allow access to saved history copies without granting access to arbitrary computer files.

Learn accepts text, supported files/folders and scoped web sources. You can steer, pause, resume or stop a learning task. For web learning, specify allowed/excluded domains and any date restrictions in the task. For skills packaged as `SKILL.md`, a folder or a `.skill`/ZIP bundle, see [Learning from skills](skill-learning.md).

Fact checking is requested through chat and appears with its task history in **Training & Evolution**. It records evidence and proposed findings. A proposed correction becomes learning only after acceptance.

### Inspect a web image

Search results can include image references. Ask Omni to inspect the selected image to fetch and process its pixels. A URL, caption or search thumbnail listing alone is not the image itself.

Image-category search needs a configured SearxNG-compatible provider. The RSS fallback supplies page references only. The fetched image follows the task's web permissions and source scope.

### Saved automations and extensions

[Action files](host-automations.md) hold reusable sequences with timing, conditions and permitted tool calls. Saving an action file does not run it; activate a trigger or choose Run when ready. The [canvas](action-canvas.md) can arrange steps in a grid or freeform layout.

[Add-ons](plugins.md) can provide tools, panels, styling and training formats. **Make an integration** opens the authoring workflow. Review the package's permissions and activation controls. Trusted backend add-ons have broader access than sandboxed panels; their setup and behavior are covered in the add-on guide.

The brain can also produce [saved HTML artifacts](html-artifacts.md) for interactive diagrams, small apps and other chat output. A button or text field in an artifact can offer text for your next message. If you're already writing, **Add to chat draft** appends it without replacing your text. Review the draft and use the normal chat controls when you're ready; the artifact cannot send it for you. Tool requests use Studio's normal review controls.

## Hosting, agents and copied brains

Use **Execution host** in setup or memory/storage settings to choose your device or a configured server. Server brains use the server's allocation and account/device access. **Copy to server & open** retains the local original. See [Remote hosting](remote-hosting.md).

Enable child agents from **Agents**, set their maximum concurrency, and review the capacity estimate. Children share their main brain's resource envelope. See [Agents and self-forking](agent-forks.md).

Exports include raw chat, action arguments and tool outputs by default. Clear
**Include raw chat history, action arguments and outputs** to leave these and
their recovery copies out of the archive. [Review what is omitted](USER_GUIDE.md#keep-private-exports-private)
before sharing. Learned content and source files can still be private. Live
sessions and device permissions do not transfer; reconnect and review access
on the destination.

## Developer reference

The sections below describe the application interfaces used by extensions and integrations. Ordinary use does not require calling these APIs.

The trusted renderer bridge is `window.omni`. Public types are in `src/shared/types.ts` and its shared modules; IPC names are in `src/shared/ipc.ts`; the bridge is assembled in `src/preload/index.ts`. Calls are validated by the host. Raw IDs correlate owned records and are not permission tokens.

### Bridge groups

| Group | Responsibility |
| --- | --- |
| `window` | Window controls, appearance, external navigation and data-folder reveal |
| `brain` | Library, lifecycle, storage, snapshots, full merge, export/import and inspection |
| `chat` | Send, Stop, approval, task attachments, history and stream events |
| `learning`, `data`, `train` | Learning tasks, source selection/ingestion and runtime jobs |
| `questions` | Structured questions, answers and timeout preferences |
| `teacher`, `localTeacher`, `modelCatalog` | Teacher jobs, model discovery and saved catalogs |
| `advice` | Assistant and reviewer settings, requests and history |
| `calendars`, `adobeDocuments`, `maps` | Connection settings and account-facing controls |
| `clock` | Saved schedules, stopwatches, laps and output-rate history |
| `mcp`, `tool` | Connected capabilities, reviews and permissioned tool execution |
| `automation` | Saved action definitions, activation and run state |
| `plugins`, `pluginRuntime` | Package catalog, authoring, runtime contributions and reviews |
| `modality`, `voice`, `artifacts` | Native media, voice routing and saved chat artifacts |
| `agent`, `agentForks` | Fork work, family policy, capacity and resume |
| `evolution`, `substrate` | Improvement candidates and sparse-transfer job controls |
| `remoteHosting`, `mobile` | Full-host connections and companion pairing |
| `portable` | Portable app folder preparation and destination review |
| `regionalExecution`, `nativeOperationAuto` | Advanced operation placement |
| `trace` | Recorded operational activity |

Long-running operations publish typed events and return task/job/operation IDs. Wait for the relevant completion receipt; a queued or submitted response is not completion.

### MCP registration

```ts
{
  brainId: string;
  id: string;
  label: string;
  transport: "http" | "stdio";
  scope?: "all" | "instance";
  defaultEnabled?: boolean;
  disabledBrainIds?: string[];
  url?: string;
  command?: string;
  args?: string[];
  bearerToken?: string;
  environment?: Record<string, string>;
}
```

Use an absolute executable for stdio. The process receives its declared environment rather than the entire application's environment. Secret summaries expose variable names, not values.

Negotiated protocol revisions are `2025-11-25`, `2025-06-18`, `2025-03-26` and `2024-11-05`. Optional features must also be declared by the server. The task adapter uses `mcp-2025-11-25`; the separate 2026 Tasks extension is unsupported.

Supported wrappers cover `resources/list`, `resources/templates/list`, `resources/read`, declared subscribe/unsubscribe, `prompts/list`, `prompts/get` and `completion/complete`. Resources and prompt roles are returned as task data, not hidden system instructions.

Transport limits are 16 MiB per RPC message/event, 4 MiB per tool input schema and 64 MiB for the registry. Completions return at most 100 suggestions. These are integration limits, independent of brain size.

### MCP reviews, tasks and Apps

OAuth supports advertised protected-resource/issuer discovery, PKCE S256, state validation, loopback callbacks, refresh and supported client registration. Credential replacement retires the current connection. A scope challenge does not repeat the original effect automatically.

Server requests can require form, URL, sampling-input, sampling-output or App permission reviews. Pending reviews cancel after restart. Sampling supports reviewed text and canonical inline image/audio; sampling tools, extra server context, video input and generated media output are unsupported.

Remote task actions remain on the original tool ID:

| Action | Arguments | Meaning |
| --- | --- | --- |
| `call-task` | `{arguments, ttl?}` | Request a server task |
| `task-status` | `{taskRef}` | Read its state |
| `task-result` | `{taskRef}` | Retrieve its result |
| `task-cancel` | `{taskRef}` | Request supported remote cancellation |

`mcp.tasks.localPage` reads saved local metadata without polling. `mcp.tasks.stopWait` stops the local management wait only. Use locally owned task references; arbitrary remote IDs do not grant management access. Interrupted dispatch keeps an uncertain outcome rather than resending the original call.

App descriptors are main-owned metadata at `output._meta["omni/mcpApp"]`. Task results can use `output.observedResult._meta["omni/mcpApp"]` for presentation while preserving the original result. Apps use exact declared origins and reviewed calls. Wildcard origins, direct device grants, picture-in-picture and view-exposed tools are unsupported.

`mcp.roots.status/select/review/clear` manages explicit folder disclosure. `mcp.diagnostics.page` reads redacted process-local diagnostics. See [MCP](mcp.md), [server tasks](mcp-durable-tasks.md), [task portability](mcp-task-portability.md) and [interactive Apps](mcp-interactions-apps.md).

### Attachments and file tools

`window.omni.chat.attachments` exposes `stage`, `stageDropped`, `cancelStage`, `list`, `forTurn`, `byIds` and `remove`. A send binds its exact `attachmentIds` to the human turn. Queued messages retain the IDs until sent.

`task.attachments` supports `list`, `read({attachmentId, offset?, maxBytes?, entryPath?})`
and `inspect({attachmentId?})`. Inspect selects a whole attached image, audio clip
or video for the same brain's native perception; a byte page or pending selection
is not a successful seeing/listening receipt. It respects the current task's
permissions and original retained-file custody, including reviewed inherited
copies. It does not start dataset ingestion. A folder read without `entryPath`
pages manifest entries; an explicit relative member path reads byte pages.
Neither operation grants an arbitrary host path.

`system.files` supports directory paging, file paging/segments, search, cursor close, `materialize-task` and checked writes. Reads default to 64 KiB with a 1 MiB maximum. Cursors expire after five idle minutes and are not portable. `materialize-task` copies a task attachment to an owned file for a separately permitted shell/code action; it does not execute it. See [File tools](file-tools.md).

`web.search.search` accepts `query`, optional `limit` and `images`. `web.fetch.inspect-image` takes a current-task `referenceId` and optional `maxBytes`. Selected image bytes and source hashes travel through the brain's ordinary sensory/learning routes.

### Learning and questions

`LearningApi` supports `start`, `startFactCheck`, `list`, `get`, `factCheck`, `pause`, `resume`, `stop`, `steer`, `review`, `acceptCorrection` and `onEvent`.

Inputs are attributed text, an owned dataset manifest, or a web source. Web scope supports allowed/excluded domains, optional subdomains, global date bounds and per-domain overrides. `SpecificLearnRequest.quarantine` is optional for web inputs. Quarantined traversal does not produce a new neural-learning receipt.

Fact-check records link findings to captured evidence. A model finding is not a verified-truth flag. `acceptCorrection` creates the ordinary learning task for a reviewed proposal. Tasks retain progress and source identity across supported continuation; missing source bytes or incompatible saved state block resume.

`studio.question.ask` creates a durable single-choice, multiple-choice or text question. `studio.question.status` reads it. Automatic assumptions are optional and off by default. Responses have task-choice authority, not permission grants. Copied questions remain suspended until resumed.

See [Learning](learning.md) and [Questions](questions.md).

### Lifecycle and full merge

The lifecycle interface exposes:

```ts
lifecycle(brainId)
loadFit(brainId)
load({ brainId, config })
unload({ brainId })
setAutoLoad({ brainId, enabled })
resumePresentation(brainId)
resumeTurn({ brainId, checkpointId })
inheritedResumePresentation(brainId, executionId)
resumeInheritedTurn({ brainId, executionId })
onLifecycle(listener)
```

Auto-load is installation-local and off by default. Unload preserves supported continuation boundaries. Resume checks the saved state, current resources and runtime compatibility; external device/browser/process connections may need reconnecting. Uncertain external effects are not automatically replayed.

A full merge requires an operation ID, at least two distinct native parents, a destination name, reviewed configuration, hardware tier and destination access policy. Credentials are `"none"` and MCP starts `"disabled"`. The brain group provides `startFullMerge`, status/history, pause/resume/cancel and progress subscriptions.

The merged instance retains distinct regional owners and their connections. It does not average parent weights. Pending ingestion and supported suspended turns remain explicit queues under the destination's permissions. See [Lifecycle](instance-lifecycle.md) and [Full merge](full-merge.md).

### Advanced resource interfaces

`window.omni.regionalExecution` offers:

```ts
prepare({ brainId, start, count })
status(brainId)
activate({ brainId, reviewId })
deactivate({ brainId, epoch })
```

In advanced memory/storage settings, use **Prepare routes**, save preferences with **Save memory & storage**, then obtain a current review and choose **Activate reviewed routes**. Saved preferences do not automatically activate execution. Leases belong to the current loaded process and are never exported or copied.

CPU/Metal routes can use direct native packed execution. CUDA's `packed-cpu-tile-fallback` requires acknowledgement and retains `nativeComputeSupported:false`: the GPU can hold activity/cache while CPU tiles perform packed projections. Manual routes do not provide regional training or retained GPU context capacity.

`window.omni.nativeOperationAuto` offers:

```ts
prepare({ brainId, acknowledgeCudaCpuTileFallback? })
arm({ brainId, reviewId, samplesPerCandidate? })
status(brainId)
plans({ brainId, after?, limit? })
stop({ brainId, operationId? })
```

A review's `stageCoverageByWorkKind` identifies the supported operation stages. **Enable Auto for future operations** applies placement to qualified future work; **Stop Auto** retires placement without cancelling chat. Actual operations retain their memory, learning and publication owners.

Six text-operation kinds support `native-mixed-sequential` routes. Perception, media and training do not use that mixed mode. Retained cross-device context migration, concurrent cross-rank execution and arbitrary whole-brain placement are not provided by these interfaces. See [Manual regional execution](manual-regional-execution.md), [Automatic placement](native-operation-auto.md) and [Mixed operations](mixed-region-complete-operations.md).

### Sparse connections and improvement candidates

`window.omni.substrate` supplies paged `jobs`, `job`, `plan`, `stop(brainId, jobId)` and `onEvent`. Mutation uses the permissioned `brain.substrate` actions: `inspect`, `export`, `register-bundle`, `read`, `prepare-import`, `prepare-rollback`, `apply`, `status`, `list` and `cancel`.

`source.self-modify.propose` routes source candidates through the source workflow and declared neural/data/substrate/architecture candidates through their native evaluator. `source.self-modify.native-status` and `native-stop` inspect or stop an owned job. Promotion still requires the current permission and applicable retention/resource checks.

For Nap, submit `{"candidateKind":"neural","objective":"Nap","nap":true}`;
RSI can also set `recursive:true`. This invokes the same operation as `/nap` and
the Nap button, using this brain's registered evaluation data. It cannot be
combined with a direct weight patch, source edit, unrelated architecture change,
or `latentReplay:true`. It is not an enable/disable setting.
Nap transfers learning into durable connections in the same brain. It may
append or reuse explicitly owned temporary experts in its existing regions,
then reset only those temporary senders after the transfer completes.
Completed results identify
`placement:"existing-regional-FFN-temporary-native-experts"`, exact `targetPaths`,
`existingParametersUpdated:true`, actual `addedMemoryLayerCount` and expert
counts, and native temporary-reset receipts. `modelTopologyPreserved` reflects
whether capacity was added. Established active experts and permanent bases
are not reset. The native evaluator checks the actual owners, transfer and
candidate state; an older incompatible receipt cannot authorize a new run.
Completion also requires `timescales` evidence with `scope:"nap-only"`,
`mechanism:"accumulated-native-gradients"`, `ordinaryLearningChanged:false`,
`recyclingPerformed:true`, and at least two actual parameter groups. Native
proof binds the group ownership, captured observations, due updates and final
partial flush; smaller learning rates alone do not satisfy this contract.

Explicit desktop requests through `window.omni.evolution.start` can register
`napDevelopment:[{path:"/absolute/practice.jsonl",records:20}]` alongside the
existing `geometryHoldouts` declaration. Neural tool calls reuse registrations;
they do not acquire arbitrary-file access through the practice-data field.
Development data guides practice selection and is never treated as final
promotion evidence. A finished attempt is not necessarily a promoted improvement.

`brain.weights` is a separate **Weight editing** permission, set to **Auto** by
default. Its `inspect` action returns paged base contacts of native projection weights/biases and
their exact `baseParameterChecksum`. The page size is at most 4,096 contacts;
`nextOffset` continues the inspection without imposing a model-size limit.
An omitted target lists actual owner identities, shapes and native format ranges.
Pass the returned checksum on further reads to detect intervening learning.
Targeted reads also return an authenticated `inspectionReceipt`. Include the
actual receipts in `weightPatch.inspectionReceipts`, using the first receipt's
observed checksum as `baseParameterChecksum`. The native owner checks every
receipt and compares the full inspected pages, shapes and scales against the
current brain. If those pages are unchanged, it can evaluate the edit against
the current parent while preserving unrelated learning. If they changed, it
requires a new inspection. Receipts may span different observed global
checksums within one live owner; original observations and the actual current
parent are recorded separately. Reloading invalidates these live-owner
receipts. Without receipts the original whole-parameter checksum must match.

`propose({objective, weightPatch})` submits a direct-edit RSI candidate:

```ts
weightPatch: {
  format: "omni-weight-patch", version: 1,
  brainId, baseParameterChecksum,
  inspectionReceipts: [actualReturnedInspectionReceipt],
  edits: [{ target, component: "weight", offset: 0, values: [{ sign: 0 }] }]
}
```

Use real inspected identities and offsets. Basic accepts signs only; Standard
and Ultra also accept their native strength and resistance values. Omitted
strength/resistance values are retained. Shared scales, additional parallel
contacts, arbitrary tensor files, executable code and topology changes are not
operands of this interface. Patches
are applied directly to an isolated candidate, not by gradient training.
Check the evaluation and promotion status before using the result: a queued
or completed proposal need not be installed. Installation uses the current
permission, resource and evaluation checks; Evolution provides rollback.
Ultra's current native candidate evaluator requires the brain's supported CPU
evaluation boundary. An active accelerator Ultra owner can be inspected, but
the evaluator refuses a candidate rather than silently moving the live brain
or treating an unverified accelerator reinstall as successful.

`assist({objective, channel?: "assistant" | "reviewer"})` uses the brain's
configured local/API helper in a dedicated inspect/propose/finish session. It
retains native inspection receipts and requires inspection of edited ranges.
The configured channel and this device's helper access must already be enabled.
Selected learned weights may be transmitted to the chosen provider, including
information learned from personal material. Ordinary helper conversations stay
advisory-only. `native-status({jobId})` and `native-stop({jobId})` operate on the
actual returned weight candidate job; Stop does not undo a completed promotion.

`brain.weights.unlearn({target})` starts a same-brain unlearning **attempt** and
returns an `omni-native-unlearning-job` queued handle. `unlearn-status({jobId})`
and `unlearn-stop({jobId})` inspect or stop that current-process job. No new
external helper configuration is required. The operation has the existing
Weight editing permission, origin, resource and loaded-owner checks; a model's
claim cannot grant access or stand in for a promoted candidate.

The model privately prepares a separate verification topic and investigates
its native projection connections using the exact inspection/proposal interface.
Native planning receipts bind actual input/output hashes and equal parameter
checksums; they do not fabricate external provider receipts. An unusable topic
never falls back to the original target or investigation transcript. Literal
cue checks are conservative, not proof that every generated cue is answer-free.

Before candidate work, the workflow establishes an installation-private source
fence and asks a host-owned explicit **Clean chat too?** question. Timeout or
suggested-answer settings cannot authorize cleanup. Question responses are
control data, not ordinary neural lessons. The actual deletion-request turn
comes from Main's bound action context, never a model-generated timestamp or ID.

Private source selection is exhaustive over actual paged records and full
payload hashes. Only an exact native context-capacity rejection permits
overlapping-section fallback; every accepted section keeps its validated native
receipt, with local spans mapped back to the original codepoint offsets. An
unfittable target/protocol fails closed, never truncates. Message removals use
half-open Unicode-codepoint spans; unknown
or uncertain records are not silently treated as fully scanned/deleted. On Yes,
one exact `{cleaned by user request}` replacement represents each contiguous
removed block, and the inclusive request-to-cleanup suffix is one block. Native
token counting covers the exact removed visible chat text once, excluding
duplicate delivery receipts and the duplicate native mirror. The ledger commits
by exact head/payload CAS and records local logical-ID/turn tombstones so stale
backfill and late action versions cannot append the original text again.

The persistent private fence binds selected store IDs, full payload hashes,
span hashes, safe replacement hashes and actual turn lineage. Native metadata
binds its policy revision and selection hash. Model-facing history, pending
result learning, replay views and recovery/install checks honor this boundary.
Opaque pre-fence latent rows remain physically intact but are ineligible for
automatic learning; new post-fence rows can be used. Untraced parent replay
adoption fails closed rather than re-embedding old data under fresh IDs. No
permanent blanket deletion of unrelated replay is inferred.

Source cleanup completes before the normal weight-candidate lifecycle. The
chat gate and tombstones suppress later operation frames, whose planning/check
content is private rather than new chat text; a final source audit checks for
resurrection. After the real candidate outcome (or an explicit no-edit result), the workflow
commits a fresh-attention boundary, runs a private topic-only recall check, and
commits a second boundary. The check does not use tools, prior chat history or
ordinary learning. The public job carries hashes, clear receipts and one of
`recalled_in_check`, `not_recalled_in_check`, or `inconclusive`; it never reports
`nonexistent_in_parameters` or `erasureProven:true`. The original tool receipt
remains unchanged; the action card receives a separate host-owned progress view.

Requests, check topics and recalled text are private live operation data, not
stored in the public job. Identified chat material is removed only after Yes;
selected performed-effect bodies/learning jobs are cleaned with minimal
non-reexecution tombstones, not fabricated old outcomes. Original files, vaults,
other brains and external backups are not deleted. A deliberately supplied new
input can teach information again; this is not a universal semantic-erasure
guarantee. Incomplete source cleanup and missing/stale policy markers fail closed
for automatic reuse/load/restore. Cold interrupted cleanup is not automatically
resumed by restoring old raw sources or recreating live permissions.
Native autonomous cycles cannot originate an unlearning request on their own;
the self-check runs automatically after the user's explicit request. A
restart retires private jobs; their old handles cannot recreate permission or
resume a target automatically. Ordinary tool-result observation and route
learning exclude the unlearning request/status/verdict so they do not teach the
target or self-report back through those paths.

These interfaces operate on declared structures and jobs. See [Sparse transfer](native-sparse-transfer.md) and [Native candidates](native-candidate-tools.md) for their exact operand contracts.

### Action-file canvas metadata

An action file can store this optional presentation data:

```ts
canvas?: {
  version: 1;
  mode: "grid" | "freeform";
  positions: Array<{ stepId: string; x: number; y: number }>;
}
```

Each position names a distinct existing step with finite nonnegative coordinates. The `steps` array remains the execution order; a drawn curve does not make steps parallel. Saving a revision does not run it.

### Extension and artifact interfaces

`window.omni.plugins` manages immutable packages, maker drafts, access and panel lifecycle. `window.omni.pluginRuntime` provides `activate`, `stop`, `list`, `history`, `readHistoryEvent`, `stateSources`, `stateConflicts`, `readSourceState`, `readSourceStateBytes`, `selectSourceState`, contributions and reviews.

Sandboxed feature modules use `globalThis.omniRuntime` for lifecycle callbacks, declared events, tools, UI contributions, state and paged receipts. Their tool calls require both the custom action's permission and the underlying host permission. Runtime activation does not itself Load a brain.

Custom training formats use reviewed aliases, the import-free WASM ABI, or an exact `runtime-stream` parser session. Source coverage and emitted media are reported separately from committed neural learning. The [plugin SDK](plugins.md), [training parser guide](executable-training-parsers.md) and [trusted backend add-ons](trusted-backend-addons.md) describe each extension type's capabilities.

`studio.artifact.create` saves markup, styling, an optional isolated script and declared tool actions. `window.omni.artifacts` provides `open`, `activate`, `request`, `review` and `close`. Copied artifacts preserve content but require new interaction authority. See [HTML artifacts](html-artifacts.md).

### Portable workspace interface

`window.omni.portable` provides:

```ts
create({ brainId, requestId, presentation, updateVersion? })
prepare({ requestId })
status()
reviewDestination()
approveDestination({ reviewId, reviewSha256 })
```

Creating a portable workspace requires a ready, unloaded brain, a compatible
packaged app and a new destination folder. The runtime must match the
destination OS and CPU architecture. The brain data and ordinary presentation
settings stay in the workspace; credentials and host permissions stay on the original device.
An approved portable workspace can use `updateVersion` to create a separate
copy from a downloaded, verified update.

On a destination, **Prepare saved files**, **Review destination** and **Approve this resource fit** prepare the saved data and its current allocation. Tool access is separate. Copied pending work remains inactive until the destination has the required authority.

Reserved storage is shared capacity, not empty space added to the portable copy. A Home `.omni` export is a brain archive, not a portable application folder. See [portable workspaces by platform](portable-workspaces.md) and [Windows portable workspaces](windows-portable-workspace.md).

### Bundled program help

The application bundles selected public manuals as ordinary initial learning material through `documentationCurriculumPack.ts`. Their source paths, content hashes and pack hash identify the exact text used. The documents describe the program; examples are not records of executed actions or automatic permission grants.

### Change connection settings in chat

With **Omni interface settings** access, a brain can discover the current
`studio.configure` operations for `maps.`, `basemaps.`, `calendars.`, `mcp.`,
`remote-hosts.`, `model-catalog.` and configured `adobe.` adapters. Inspect the
current revision before proposing a change. Changes to connections always
require exact approval, even when this permission is Auto or Full.

These operations reuse the existing connection services and retain omitted
credentials. They do not grant access to the connection's tools. New passwords,
API keys, OAuth sign-in and Adobe developer registration stay in trusted setup;
existing account/credential identities are not silently retargeted. A remote
hosting profile can be renamed or removed, but changing its endpoint requires
entering the replacement credential in its normal form.

An approved MCP addition can start its declared local process or contact its
declared HTTP endpoint. Its complete transport, command/arguments or URL and
scope are included in the review; no process or handshake runs during review.
MCP changes bind a stable settings fingerprint, so an older approval cannot
overwrite an intervening settings publication, including an Off→On→Off change.
Credential and environment-value operands are not accepted through chat.
