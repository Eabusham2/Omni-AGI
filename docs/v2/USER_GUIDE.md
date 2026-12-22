# Omni AGI Studio user guide

Omni AGI Studio is a workspace for creating, teaching and using your own
persistent AI brains. A brain keeps its conversation, learned state, files,
settings and learning tasks together. Run it on your computer or connect Studio
to a server that hosts it.

A new OmniCortex brain starts from scratch. The material you teach it shapes
what it can do; finishing setup does not mean it already has the knowledge or
fluency of a pretrained assistant. Text, image, audio and video learning belong
to the same brain. Optional external assistants and teachers are connections
you configure separately.

## Start here

1. Open **Home** and choose **Build a new brain**. To restore an existing brain,
   choose **Import brain** and select its `.omni` file instead.
2. Give the brain a name. **Personalized** starts on to teach it your saved
   About you facts and notes; switch it off to exclude them. This material also
   counts in its size estimate when enabled.
3. In **Initial learning**, add your own material or select starter materials.
4. In **Memory & storage**, choose **Mini**, **Basic**, **Standard** or **Ultra**.
   **Auto** sizes resources within that choice; it does not change the
   architecture. Review RAM, working context and storage before continuing.
   If an architecture is unavailable, Studio shows the reason and blocks
   creation rather than substituting another one.
   New builds require at least 10% available headroom above the complete RAM and
   storage estimates. Increase allocation or free resources if Create is blocked.
5. Review access, then choose **Create**. Keep Studio running while setup and
   initial learning finish.
6. Open the brain, choose **Load / review fit**, and go to **Conversation**.

Initial learning includes Studio's app, tool and [connected-ability documentation](brain-abilities.md). Chat becomes
available after initialization, selected-source learning and finalization.
Build starts with the native foundation, then learns your regular sources
and the app manuals. It revisits the original 67 built-in examples before
any optional supervised fine-tuning (SFT) sets. The final tool lessons tune
action choices and arguments without another round of general reading.
Completed learning is saved so setup can resume after an interruption.
If setup pauses, read the displayed reason and use its retry or resume control.

### The guided tour

The first-run tour introduces Home, setup, resources, chat and features, with a
simulated brain display and a short scripted conversation. **Play**, **Fast play
4×**, **Back**, **Next** and **Skip tutorial** control the pace. The demo does not
create or train a brain or download material. Use **Guide** in the title bar to
reopen it.

The optional **About you** step lets you save your name, handle, preferred name,
birthday and gender description. Choose **Save about you** to keep the fields
you entered. Skipping does not save them. A brain must have permission to read
that profile. See [About you](USER_PROFILE.md) for editing and privacy.

In any brain's chat, send `/personalize` or `/repersonalize` to teach it your
current saved facts and notes. Personalized brains offer a one-time refresh
when you reopen them after those facts change; **Later** leaves learning to you.
For Connected Mini, load the brain first. The lesson uses native Encode for
supported personal files and does not keep a raw copy of the lesson in the
learned state. A refresh skips an unchanged file only if its earlier native
learning and activity records still match.

The title-bar **Personalization** button opens About you without the tutorial.

Choose **Exports from other AI interfaces…** to add multiple ChatGPT or other
supported ZIP, JSON, Markdown or text exports to your personal-context draft.
Review the conversations and choose **Save about you** before using them for
personalization.
You can **Link Obsidian vault…** there and separately choose **Auto-sync saved
vault notes**. Each personalized brain has its own **Live vault access** checkbox
in its settings for permitted vault reads/edits; auto-sync does not enable it
for other brains. See [live vault linking](USER_PROFILE.md#link-a-live-obsidian-vault).

The first Build also offers a **Setup guide** explaining the actual setup
screens. Fast play advances the explanations; **Create** remains your action.

### Starter learning materials

In **Initial learning**, or **Training & Evolution → Starter learning materials**
after setup, choose available Small, Medium or Large selections of text, images,
audio or video. You can combine several with your own sources.
Open **Source & license** to review a selection, then choose **Download & add
selected**. Choose one size and source version per collection. Picking its
GitHub sample or original-source card replaces the other pending choice; remove
an already added selection first if you want a different size or version.

The downloadable collections keep large datasets out of the app installer:

- **GitHub starter samples** offer smaller selections from the training
  collections. Small and Medium contain the first 1,000 and 10,000 complete
  records; Large, when available, contains the complete selected collection.
- **Original Hugging Face shards** provide larger selections from TinyStories,
  UltraChat 200k and FineWeb-Edu. **The Pile uncopyrighted · shard 00** is available
  only in Large. Each card explains which complete files its size contains.
- The other starter choices include books, images, speech and video. Studio's
  own app, tool and add-on documentation is included with initial learning.

These downloads contain learning data, not teacher models or executable tools.
Downloading and preparing them does not start learning. Only ready selections
enter the source list; learning starts when you choose **Create** during setup,
or **Learn** in Training & Evolution afterward.

Check both **download** and **unpacked** sizes where shown. Archives need room
for the compressed download and expanded files at the same time, plus Studio's
free-space reserve. The sizes describe storage, not RAM. If a disk-space alert
appears, free space or choose a smaller selection, then retry. Decoding and
learning may need more space afterward.

You can cancel preparation, retry or remove a selection before Create or Learn. Removing
an unused starter selection deletes its app-owned copy, not your original files
or anything already learned. If the GitHub list cannot load, the listed original
sources remain selectable; use **Retry material list** to try the list again.
See the [training guide](../TRAINING.md#initial-learning-and-starter-materials)
for collection contents and size choices.

## Find your way around

Home contains your saved brains. Each card identifies its architecture as **Mini**, **Basic**, **Standard** or **Ultra**. Architecture is separate from its RAM/storage allocation.

Within a brain, use these destinations:

| Destination | What you can do |
| --- | --- |
| **Conversation** | Chat, attach files, give direction, use tools, answer questions, make calls and view generated media. |
| **Training & Evolution** | Teach from sources, follow saved learning tasks and run improvement work. |
| **Brain map** | Explore the brain's recorded connections in 2D or 3D. |
| **Tools & permissions** | Choose access, connect apps and manage MCP connections, plugins and tools. |
| **Settings** | Adjust the brain's settings, resources and recovery options. |

Tabs let you keep workspaces open. The top-left **Back** button returns through
visited locations while work continues. Supported system Back inputs use the
same navigation. A dialog or setup step may need to be closed or completed first.
See [navigation and shortcuts](navigation.md).

Opening a brain's page and loading its runtime are different actions. **Load**
allocates the resources needed to run it. **Unload** saves supported running
state and releases those resources. **Auto-load** is off by default and can be
enabled for this installation.

### Make the workspace comfortable

Open **Appearance** in the title bar. Choose a **Color** mode, a one-click style,
or adjust **Palette**, **Shape and density**, and **Workspace layout** individually.
Layouts change the arrangement of the workspace as well as its presentation.

Under **Profiles**, enter a name and choose **Save** to keep a combination.
Select a saved profile to apply it; use **Update** or **Remove** to manage it.
**Surprise me** tries another combination. Plugin-provided themes are available
through **Studio themes** in the Plugins area.

## Conversation

Each brain has one saved conversation. Write a message and choose **Send**.
Responses, tool activity, questions and media appear in their conversation order.
The response counter shows delivered tokens and the current output rate.

Tool activity names the action, such as **Read chat**, **Set timer** or **Edited
file**, with a small matching icon. Expand a card for the recorded details or
file changes. Pending, stopped and failed actions remain marked; an accepted
request is not presented as finished background work. Custom tools use their
declared action names with a readable fallback.
Brain-created and custom tools may choose a built-in icon or supply their own
24×24 vector paths, including different icons for individual actions. Custom
icons are local drawing data, not executable SVG or remote image links.

There is no default Basic/Standard/Ultra response-length budget. A reply can
continue until native completion, an explicit length request, **Stop** or an
actual resource boundary. Working-context size is not a hidden response cap.
Generated-media previews likewise have no default tier count limit; an
explicit preview limit still applies. Neither longer output nor more previews
guarantees a better result.

| Control | When to use it |
| --- | --- |
| **Send** | Start the next turn when the brain is ready. |
| **Queue** | Save a follow-up while the current turn is running. |
| **Steer** | Give the current work a new direction. It’s the default with text in the box during a reply. |
| **Pause** | Empty the box during a text reply to show the gray square. It pauses at a safe checkpoint. |
| **Resume** | Use the play button in an empty composer to continue the paused reply. |
| **Voice** | Open call mode when the composer is empty and no reply is running. |
| **Dictate** | Use the mic inside the composer to transcribe into editable text without sending. |
| **Attach** | Supply files for the current task. |
| **RAG** | Find and cite relevant passages from a local folder, online page or web search. |
| **Learn** | Explicitly teach from selected material. |
| **Teach** | Put a short fact into current context and weight learning. |

Use **Appearance → Chat controls** to choose Steer or Queue by default. Hold
**Ctrl** or **⌘** when clicking the button or pressing Enter to use the other action.

Queued messages form an editable stack above the composer. Expand an item to
edit it, use the arrows to reorder it, or remove it. **Send now** sends an item
when idle; during a reply, its **Steer** action directs the current work.
Steering instructions remain in the direction strip where you can inspect them.

Pause may wait until the current operation reaches a safe checkpoint. It does
not undo completed actions, and Resume continues the same accepted reply.

### Ask with sources (RAG)

The brain can look up references on its own when it needs evidence. In its tool
permissions, set **RAG** to **Ask** to review each request, **Auto** to let it
retrieve without prompting, or **Off** to disable model-initiated retrieval.
For automatic online lookups, also allow **Web fetch** for pages and **Web search**
for search results. A disabled web permission cannot be bypassed through RAG.

The model can search only the dedicated RAG folder through this tool, not arbitrary
paths. The folder belongs to the app on the computer running the brain. For a hosted
brain that's the server, not your desktop. The manual button below always searches
your desktop's folder and lets you decide which excerpts to share.

Type a question and choose **RAG**. Search with the question or enter separate keywords.

- **Folder → Open RAG folder** opens this desktop app’s shared reference folder.
  Add UTF-8 text, Markdown, code, CSV or JSON files and search again to pick up edits.
  Each search reads up to 256 files (1 MiB each, 8 MiB total), skips hidden files and links,
  and looks up to eight folders deep.
- **Online page** fetches the public HTTPS address you enter and ranks passages from it.
- **Web search** sends the displayed query to your search provider and ranks result
  snippets. Choose **Use page URL → Read page** to retrieve the underlying page.
  Use separate keywords if your question contains private details.
  Both online options use the brain’s existing web permissions.

Review the selected passages. You can keep selections across searches. **Add to draft**
lets you edit the references; **Ask with sources** sends them with your question,
including their filenames or URLs. They count toward context and become part of the
conversation, including on a remote host. RAG does not start a separate training job.

### Teach a short fact

Choose **Teach** beside Learn, or send **`/teach your short fact`**. Sending
`/teach` by itself opens the same fact box. Teach adds the exact fact to the
brain's current retained context and runs ordinary weight learning; it does
not ask for a generated reply or replace an ongoing response. If work is
already running, teaching waits for its safe boundary.

Teach accepts at most **500 Unicode characters**, and the complete fact must
fit the currently available context. It refuses oversized facts without
truncating them or evicting existing context; use **Learn** instead. The brain
must already be loaded and have sufficient RCC headroom. A failed request
keeps the fact available to edit or retry.

### Attach a file or folder

Choose **Attach → Files & media** or **Folder**, or drop files on the composer.
Review the attachment chips, then send your message. The selected files are
saved copies for that task; later changes to your originals do not alter them.
You can remove an unsent attachment.

The brain can inspect an attached image, sound or video through its own native
regions. Video inspection includes real frames and an embedded audio track when
present. This stays separate from choosing Learn; binary byte pages alone do
not mean the brain has seen or heard their contents.

Selecting an attachment alone does not start a training job. When the brain
reads it, that experience can follow its normal learning behavior. For deliberate
source learning, use **Learn** or **Training & Evolution**. A saved historical
attachment can be explicitly reviewed without granting general access to your
computer's files.

### Ponder, Best Work and Active mode

**Ponder** shows when the brain is spending time on internal work. Expand a
Ponder card to inspect any text it chose to share and the tool actions associated
with it. It may ponder silently. Shared explanations are its own reports, not a
complete recording of internal computation.

**Readable speed**, off by default, slows the display of shared Ponder text.
It does not slow the brain's computation.

Enable **Best Work** in the chat toolbar when you want additional computation
on difficult replies. A **Best Work X/Y** card shows how many admitted drafts
have settled and their combined drafting speed. Expand it to inspect a draft
or steer just that branch. The main Steer control sends your direction to the
search as a whole while the card is active, including branches that haven't
started. If a draft finishes before it can apply a direction, Omni rechecks
that branch privately before choosing a winner.

Best Work can also run when a reply enters or leaves Ponder. Private drafts
stop at proposed actions; only the selected work can send an action through
the usual permission checks. When the brain needs a tool result, it can then
continue with the actual result. A completed answer can get another private
refinement pass when the first comparison isn't decisive. The original,
revision and an optional synthesis can compete for the final reply. Alternate
drafts and the main revision and synthesis candidates reuse existing layers
twice to refine each token internally. The number of branches does not change
that depth. Ordinary chat keeps its usual path. Best Work can use
more time and memory and does not guarantee a correct answer. Change the
setting between replies.

With **Acceleration** on, a qualified dedicated NVIDIA CUDA or AMD ROCm
device can run several private drafts together when the results match and
the measured route is faster. Available memory limits how many run at once;
the remaining drafts wait. See [device controls](device-resources.md) for
hardware settings and [cooperative projection routes](cooperative-projection.md)
for supported work across devices.

If a reply delegates to a helper, starts a learning job or launches a child
agent in the background, its action card can say **Queued** while the original
reply continues. Open the job or agent to see whether it finished. When a
reply proposes a weight change or practice run, the candidate's evaluation
waits for that reply to finish and save.

The brain can also request Best Work from inside Ponder when it has learned
that control. Calling it again ends that search; finishing or leaving Ponder
also ends it. Neither the drafts nor the control train a separate model.

**Active mode** allows a loaded brain to work while you are not messaging it.
It can pursue activity within its tool permissions and resource allocation.
Each enabled brain has its own activity; an unloaded brain waits for Load.
Connected Mini uses Active Mode to catch up on saved chat replay. Once the
queue is empty, it can rehearse eligible memories
from the current attention. It can speak when its learned action policy
chooses to speak from an already rehearsed memory. There is no hidden prompt,
and only completed speech is added to chat. It can also propose calculator
and offline conversion actions. The normal tool permission and approval rules
still apply.
Connected Mini can also learn from a successful
calculator, offline conversion, or clock result that the original reply actually used.
It does not run the tool again or learn a late or unpaired result.

**Fresh attention** in Settings clears supported transient attention while
preserving learned state and visible conversation history.

Ordinary chat learning stays enabled for saved brains, even with **Active
mode** off. Resource safeguards and Stop still apply. Basic can use the text
you just sent to adjust its next-byte predictions for this reply. Its final
attention layer can also adjust queries using earlier keys and values without
changing those keys or values. Eligible saved chat replay can update the
low-rank query adapter for later replies alongside ordinary packed learning.
See [what Basic learns during a reply](../TRAINING.md#what-basic-learns-during-a-reply).

### Answer questions and approve actions

The **Questions** section above the composer holds open questions. A question
may offer one choice, several choices or a written response. Recommended choices
appear first. Learning tasks also show their dependent questions in their task
view.

Automatic assumptions are optional and off by default. If enabled, the default
wait is 20 minutes; you can choose minutes and seconds. An assumed answer is
labelled. A written question without a suggested answer continues waiting.

Tool approval is separate from answering a question. Expand the action card,
check the operation and arguments, then approve or decline it. A question answer
does not grant tool access.

## Training & Evolution

### Teach from material

1. Paste into **Text to learn**, add **Web sources** one URL per line, or choose
   **Add source → Files & media** or **Folder / Obsidian vault**. You can also
   choose **Starter learning materials** here after setup.
2. Optionally enter **Instructions or improvement goal**. For websites, use
   **Web scope and dates** to choose allowed sites, date limits and whether
   to follow links.
3. Choose **Learn**. Select the saved task under **Tasks** and open **Source
   coverage and saved scope** for processed and rejected records.

**Training log** shows progress. **Pause**, **Resume** and **Stop** keep
committed learning and the saved source position. Choose **Steer this task**
to change the instructions. If a file moved, provide the matching original
bytes before resuming. Completion tells you what was processed, not how well
the brain understood it. To investigate a claim before teaching a correction,
ask for a [fact check](learning.md#check-selected-facts) in Conversation.

Build's **Paste text → Add text** and later Learn accept the same supported
source material. Selecting an Obsidian vault teaches a snapshot of its notes,
Canvas/Base files and media, excluding vault settings and plugins. It does
not create a profile or enable live vault access. A `SKILL.md`, skill folder,
ZIP or `.skill` package teaches from its files without running its scripts;
include supporting references and examples. See [learning from skills](skill-learning.md).

A merged Mini can encode supported text, media and structured files, including
Parquet text or ordered user/assistant messages and output from reviewed
plug-in parsers. Requested repeat passes use the saved dataset and resume at
completed file boundaries without repeating a committed pass. Web URLs in
**Learn** are learning sources; ask in chat for **quarantine** to collect
without teaching. The separate direct crawler defaults to quarantine. If
retention disallows source files, quarantine keeps only a receipt. Site/date
limits apply either way.

Use **Start improvement run** with an improvement goal to evaluate a
candidate instead of starting ordinary source learning. Review results and
any required installation approval in Evolution. See [learning tasks and
fact checking](learning.md) and [training, source formats and larger jobs](../TRAINING.md).

### Autonomous practice

A loaded Basic, Standard, Ultra or eligible Mini brain can practice during
autonomous activity without a task from you. For example, it can repair a CSV
in a private workspace, check the delivered file, and try the resulting plan
on a different case. Other built-in jobs cover JSON ledgers and Markdown
handovers. Practice can't read your original files, run generated code, use
the network or sign in to your accounts.

The run card in Evolution lets you stop a practice run or review its
candidate. Installation requires better results on independent tasks and the
applicable retention checks; a failed or interrupted attempt isn't a completed
job. One passing evaluation doesn't predict performance on every task.

<details>
<summary>Advanced: supply a private practice pack for a brain</summary>

To use your own tasks, keep a private JSON pack outside the brain directory
and any filesystem roots you grant the brain. Set
`OMNI_OWNER_PRACTICE_PACK_PATH` to its absolute, non-symlink path and
`OMNI_OWNER_PRACTICE_PACK` to `brain-id:file-sha256` in Studio's launch
environment. For that brain the pack replaces the default task mix. The file
uses `{"format":"omni-owner-practice-pack","version":1,"families":[...]}`.
Each family has an `id` beginning with `owner-`, one `training` case, and
two distinct `holdouts`. Each case contains a public `instruction`,
an `inputs` filename-to-text map, an `expectedOutputs` filename-to-text
map, and optionally `initialOutputs` for files the task should fix. If the
task should return an answer instead of a file, provide `expectedAnswer`
and omit `expectedOutputs`. Use `answerComparison` to apply the same known
comparison modes as file outputs; the default checks exact UTF-8. A task can
require both. The brain uses **Submit** for the answer and **Finish** when
the task is done. Only the host sees the expected answer, and finishing
without submitting a checked answer does not pass. Files
can also come from a version 2 pack: in those maps or in `expectedAnswer`, replace a text value
with `{"path":"fixtures/note.txt","bytes":123,"sha256":"<exact SHA-256>"}`.
Paths are relative to the pack's folder, and files must be small UTF-8
documents outside the brain's writable storage. Studio checks their bytes
and freezes a copy for practice; the brain gets no access to those paths.
The verifier matches files exactly by default. To let a job write an output in several steps,
list its filename in `chunkedOutputs`. The brain can append to those declared
files in its private workspace, up to 4 KiB per file. For a cleanup task, list
obsolete filenames in `absentOutputs` and provide their starting contents in
`initialOutputs`. They cannot also be inputs or expected outputs. For a
cleanup-only task, set `expectedOutputs` to `{}`. The verifier checks that the
brain actually removed each stale fixture and that it is absent in the final
workspace. To preserve an exact file in a new location, add a
`copyOutputs` map from destination to declared input or obsolete fixture,
such as `{"archive/report.txt":"incoming/report.txt"}`. Those destinations
must be copied from the specified source and don't need entries in
`expectedOutputs`. A task can copy an obsolete file first and then remove
its old location. To allow equivalent written results, add an
`outputComparisons` map from filename to one of these modes:

- `json-value`: ignores JSON formatting and object key order. Array order,
  data types, and exact numeric values still matter.
- `jsonl-record-multiset`: compares JSON Lines records in any order while
  preserving duplicate counts, data types, and exact numeric values. Each
  line must be valid JSON. Up to 512 records are allowed within the file limit.
- `toml-value`: verifies a TOML configuration without running it. Table order,
  comments, and equivalent formatting can differ. Key names, array order,
  value types, and exact finite numbers must match.
- `xml-tree`: compares XML element and attribute names by namespace, ignoring
  prefix names, attribute order, and comments. Child order, attribute values,
  and all text including whitespace must match. This checks the tree, not a
  schema. Use exact matching if markup details matter. Files must be UTF-8;
  document types and processing instructions are rejected.
- `csv-row-multiset`: keeps the header and column order; record order and
  equivalent CSV quoting can differ. Duplicate record counts still matter.
- `text-line-multiset`: compares unordered lines, ignoring CRLF versus LF
  and an optional final newline. Line text and duplicate counts still matter.
- `text-checks`: verifies literal text rules without prescribing a single
  layout or wording. Put a JSON string with a `checks` array in
  `expectedOutputs`. Use `contains` or `not-contains` with `text`, `ordered`
  with `texts` in the required order, `occurrences` with `text` and inclusive
  `min` and `max` counts, or `contains-input` with the name of a declared
  `source` file. CRLF and LF are treated alike. These checks use literal text,
  not executable code or a model grader.
- `json-checks`: checks the produced JSON against a private list of rules
  instead of one fixed answer. Put a JSON string with a `checks` array in
  `expectedOutputs` for that file. A rule addresses a `path` (object keys or
  zero-based array indexes; `[]` is the whole document). Supported operations
  are `exists`, `missing`, `equals` with a `value`, `type` with a JSON type,
  `number-between` and `length-between` with inclusive `min` and `max`,
  `unique` for array items, and `equals-input` with a declared input
  `source` filename and `inputPath`. Use `equals-input-reduction` when
  the expected value is computed from an input array: provide `source`,
  `inputPath`, `reduction` (`count`, `sum`, `min`, or `max`), and
  `itemPath` (the number inside each row, or `[]` for whole items and for
  `count`). Numeric results are checked exactly. All rules must pass.
  These are data checks; they cannot run a program or access other files.

  For example, `{"checks":[{"path":["recordId"],"op":"equals-input","source":"notes.json","inputPath":["id"]}]}`
  requires the output's `recordId` to match the input's `id`.
- `jsonl-checks`: applies the same private rules to a JSON Lines output.
  `[]` means the whole ordered record list; `[0,"id"]` selects the first
  record's `id`. Input references may also read declared `.jsonl` or `.ndjson`
  files as record lists.

Use small files. Paths may include up to two declared folders, such as
`reports/final/summary.txt`. The runner creates only the folders named by the
task's input and output paths and rejects other entries. Holdouts cannot reuse
training fixtures.
The worker freezes the pack for the evaluation, and refuses any edit that
doesn't match the launch pin. The isolated acting model doesn't receive the
expected files; private verification records retain the frozen case.

Practice data must not reuse registered evaluation text or values. Forgetting
exclusions apply to source text, decoded JSON, TOML or CSV values, TOML
comments, and known deleted spans inside longer practice text. Private rules
can require excluded text to stay out of the result. If exclusions change
during a run, its earlier attempts cannot teach the brain.

</details>

Practice can change the same decision weights that guided earlier inspection
and planning, within the brain's resource and **Self-improvement** permissions.
Standalone Mini requires its original CPU-resident decision projections and an
unchanged saved brain. Connected Mini practices on a private copy of the joined
brain; a candidate can update one original region's decision projections. With
**Auto** or **Full** permission an eligible Mini candidate can install after the
practice task releases the brain. Other eligible candidates wait for review.
Use the run card for rollback.

### Nap

Run `/nap` in chat or press **Nap** in Training & Evolution. Nap is a one-shot
learning operation on your existing brain, not another model or a mode to enable.
It updates native connections and can reuse or extend temporary expert capacity
inside the existing regions, without replacing the brain's architecture or
creating a separate knowledge model. Its ordinary native plasticity still applies.
If other work is active, it waits without resetting the reply or taking your files.

During Nap only, existing connections use fast and slower update schedules.
Slower groups retain accumulated learning gradients until their update is due,
while knowledge transfers from the same brain's adapted teacher. Any final
partial accumulation is handled before completion. These schedules do not
change ordinary learning outside Nap. Nap can borrow explicitly marked temporary
expert capacity, transfer its learning into permanent connections, then reset
and reuse only those temporary slots. Established connections and permanent
experts are not reset. There is no additional retention quiz before recycling;
the existing RSI candidate evaluation and rollback still apply.

Open **Evaluation data** to select independent final checks and **Nap practice
checks**. Practice files use JSONL, one `{"text":"..."}` record per line; declare
each file with its absolute path and exact record count. Keep practice checks,
learning material, and final checks separate. Blank declarations reuse saved
registrations. Missing or overlapping data cannot authorize an improvement.

Nap transfers knowledge and evaluates self-generated practice on isolated copies
of the same brain. Only an evaluated candidate can replace the current state,
under your existing Self-improvement permission. Review, Stop, and rollback use
the existing run cards. A rejected attempt keeps the previous brain in use.
Normal chat does not run Nap's extra training loop. The updated connections
remain part of the same brain, using its existing native representation.

For Connected Mini, load the brain and stop any live capture before starting.
Nap uses eligible saved human messages from the current attention. Supply both
final evaluation data and practice checks together, or reuse the registered
pair. Evolution shows the evaluation and keeps a passing candidate privately.
Connected Mini archives that include its registered Nap data must be imported
under the original, unused brain identity. The archive does not carry private candidates.
Choose **Install evaluated candidate** to apply it explicitly while the
original saved state is unchanged. Installation leaves the brain unloaded.
Rollback is available only while that exact installed state remains current.

Ultra currently uses the CPU-only private evolution path. Nap will report an
unsupported device if that brain is running on an accelerator; it does not
silently move your live brain between devices.

### Weight editing

**Weight editing** lets a brain inspect its own native connections and propose
targeted changes as part of recursive self-improvement. It is **Auto** by default
under **Tools & permissions**; choose **Ask** or **Off** there if preferred.
Edits use candidate copies and the existing evaluation, resource and rollback
checks. A proposed edit is not automatically a proven improvement.
Authenticated inspection receipts let unrelated learning continue; an edit
must be reinspected if its targeted connections have changed.
Mini inspection shows the actual LittleBit factor signs, scales, and packed
biases. These pages are read-only and cannot be used as connection-edit receipts.
An eligible Mini can propose up to 64 exact coefficient changes to one
decoder projection (one region on Connected Mini) and evaluate a private candidate
against its registered holdouts. For an ordinary edit, review the result,
then choose **Install evaluated candidate**. Omni retires the original runtime
and verifies the exact saved state before installing. You can load it again
when ready, or roll it back as long as the installed state is still unchanged.
If an installation is interrupted, keep the brain unloaded and refresh
Evolution. It can recover the previous receipt without applying the edit again.

You can ask the brain to **attempt to unlearn a selected topic**. The
`brain.weights.unlearn` action uses the same brain privately—not a second model
and not a hidden training lesson—to inspect connections and propose a candidate.
It waits for the actual candidate outcome, clears active context, performs a
private recall check with a separately generated topic cue, then clears that
verification context again. No additional user message is required for the check.
New replies wait while this context-sensitive operation is active.

It first asks **Clean chat too?** This requires your explicit answer; a timer
cannot choose Yes for you. If you answer Yes, the same brain searches the chat
for matching passages. Unrelated text is kept. Each contiguous removed block is
replaced once with `{cleaned by user request}` and a count of removed tokens.
Long messages are read in overlapping sections when they exceed working memory;
if even the target and reading instructions cannot fit, cleanup stops rather
than skipping text.
The contiguous suffix starting with the deletion request—including the request
itself—is collapsed into one counted replacement through cleanup commit. The
count uses the brain's tokenizer on the removed chat text, not an estimated net
context saving. Answering Yes/No in the question controls does not run a new
neural chat turn.

The existing action card shows progress and the final check result. **Not
recalled in final check** means exactly that; it does not prove that every
parameter trace was erased. **Still recalled** and **inconclusive** are not
successfully erased results. A model that proposes no edit is labelled as such.
Forgotten source identities are excluded from automatic history/replay learning.
If you answer No, the chat remains visible but identified forgotten material is
still excluded from model-facing reuse. Uncertain records and untraceable old
latent replay are withheld from automatic reuse rather than silently deleted;
new post-boundary experiences can still be learned. An exact copy of an excluded
latent replay vector stays out of automatic learning even if stored again under
a newer sequence number. Queued conversation replay also excludes known literal
forgotten spans embedded in newer messages, without deleting those messages.
Model-facing history also withholds known exact copies in messages, tool
evidence, and traces. Completed tool results are checked before automatic
learning, even when they have a new ID. Refusals in the ordinary learning queue
keep the evidence saved without replaying the tool or blocking later eligible
jobs.
Nap skips such saved rehearsal inputs and refuses explicitly supplied material
or registered development data that fails the same check.
Evolution checks direct text and selected retained training text before it
trains a candidate. If the bounded scan cannot finish, it refuses the material.
On the same installation, Recovery Points and `.omni` imports cannot bypass
a known forgetting policy by restoring an older state or assigning a new ID.
Portable preparation also rechecks any forgetting policy already known at
its destination before publishing or resuming an import.
Later forgetting requests preserve earlier
inherited replay exclusions. When importing replay from a retained parent,
Studio checks its saved cutoff before admitting newer entries.
Interrupted cleanup stays blocked instead of
silently reusing them and may require explicit cleanup recovery.

Original files, vaults, other brains and external backups are not deleted.
Private planning/check text is not offered to ordinary tool-result learning.
Ultra candidate evaluation currently requires CPU execution; it does not
silently move a running accelerator brain.

You can also ask it to use the configured local or API assistant/reviewer for
weight editing. Enable that helper in the existing model settings first. This
dedicated session can send selected learned weights to the provider, so consider
personal information the brain has learned. Normal helper chats remain advice-only.

### Teachers and optional advice

You can teach from your own logs or ask a teacher to generate lessons. In
**Teacher learning**, choose a hosted provider, a supported local server or a
custom compatible HTTPS API. Use **Refresh model list** where available or
enter the model ID. Your provider may charge for requests. The [teacher
connection reference](api-teacher-model-discovery.md#connection-reference)
lists available backends; Groq and CLI connections are for advice, not lessons.

**Learn with a local teacher** in Training & Evolution accepts a supported
installed runtime and GGUF. Review the files and resource plan, then enter
lesson prompts separated by a line containing `---`. Pause and Stop retain
completed lessons and learning. See [local teachers](local-gguf-teacher.md) and
[provider setup](INTEGRATIONS.md).

The **Assistant** side panel is for separate help with tasks or understanding
what is happening in Studio. Choose what recent activity to share, inspect
**Preview shared context**, then **Send to assistant**. Its replies remain in
that panel. The optional **Action reviewer** examines proposed tool actions and
can ask you to review them. It supplements your permissions; it cannot know
every hidden intention or guarantee safety.

## Memory, storage and execution host

Use **Settings → Memory & storage** to review the brain's resource allocation.
Working context holds current activity; learning updates longer-lived neural
state over time. Saved conversation history is separate from the amount of
active context.

Architecture and resource allocation are separate choices:

- **Mini** offers 0.10, 0.30 (default), and 0.55 BPW LittleBit presets for packed weights. BPW is not the size of the saved brain or the RAM needed to train or run it. Mini keeps its learned state on CPU and uses the primary storage pool. With Acceleration on, eligible chat work can use compatible Metal on macOS, NVIDIA CUDA on supported Windows and Linux devices (including RTX Spark on Windows ARM64), and compatible Vulkan GPUs on Windows and Linux. A compatible ROCm, XPU, NPU, TPU, or LPU runtime can also provide acceleration. Auto considers eligible devices within the existing allocations; you can also select an available device in those controls. Omni keeps CPU execution where a device is unavailable, changes the result, or is slower.
  With **Allow storage spill**, supported Mini configurations can use selected drives for cold learned data, private training state, and eligible context pages without moving the saved brain. RAM still holds the active calculation and controls. Training keeps its complete calculation; storage does not substitute a different learning method. When both primary and external drives are selected, retained pages prefer external space so checkpoints have room on the primary drive. When a merged Mini uses selected spill drives, each region's new attention cache uses its own approved paging budget. A merged Mini card lists the verified presets of its retained regions, for example **Mini · 0.10 / 0.55 BPW**. These are the original presets, not a combined BPW or a measurement of the added bridge tensors.

  You can choose spill drives for a new Mini in the Merge dialog. Studio asks for a new selection; it doesn't inherit a parent's drive permissions. The merge itself still needs enough RAM and primary disk space. The selected drives become available under the merged brain's own model, training, and context allocations after loading it.

  On a merged Mini, **Advanced execution → Mini regional projections** lets you choose one detected compatible accelerator and then assign specific original regions to it. Selecting a device alone keeps every region on CPU until you assign it. You can also assign distinct regions to two or more enabled, dedicated NVIDIA GPUs. Apply the assignments before loading. With Acceleration on, available GPUs can qualify for ordinary text Chat even if another selected GPU is missing or busy. Regions assigned to unavailable devices stay on CPU; Studio doesn't move them to another GPU. Parallel Best Work needs at least two qualified lanes. Each admitted branch borrows a different GPU for its assigned regions; excess branches continue through the normal scheduler. Other regions, shared connections, and saved state stay on CPU. Best Work uses these GPUs only when the device programs are already warm and the complete results match and beat the available CPU paths.

  You can keep **Automatically increase RAM** and spill drives selected alongside regional projections. Accelerators use the current RAM grant and don't change those settings. Cold context pages stay on the approved drive and attention runs on CPU. Resume can reuse a matching tested projection plan in the same running worker, including plans for a CUDA group. If the worker or cache layout changed, the saved turn resumes on CPU.
- **Basic** uses plain ternary connections with shared scales, without
  per-contact strength or resistance streams. Groups of 128 values use a
  203-bit radix-3 code and a shared FP16 scale, with padding and other state
  counted separately.
  A temporary update made from the current human message ends with the reply;
  a supported pause can retain it to resume that exact reply. Separate
  importance estimates help protect Basic's saved fast-weight memories during
  later learning. They neither freeze those memories nor add strength fields
  to Basic's ternary connections. Both kinds of learning use the current RCC
  allocation.
- **Standard** uses native16 weighted connections (16 strength
  levels). It combines two-way regional feedback, adaptive attention, differing response dynamics
  and activity histories, local/delayed/replay learning, same-brain sensory
  feedback and completion-driven responses. Compact branching is controlled
  by **Best Pick**, not forced into ordinary decoding.
- **Ultra** adds the six cortical-style processing roles and richer connection
  state, including 26 strength levels and its 23-mechanism design. Its extra
  connection and activity state must fit the selected allocation.

These choices describe how a brain stores and uses its connections, not its
intelligence. A saved brain loads with its recorded architecture. Changing RAM
or context does not convert its connections. Select **Load / review fit** to
check whether a saved brain fits your host and allocation.

**Auto** plans from the available hardware and the saved brain. For manual
control, adjust the RAM, accelerator and storage choices shown for your device.
For new Basic, Standard, and Ultra brains, the built-in lessons and selected initial
material determine the starting-size estimate. This is the space for the
initial untrained brain, not a count of facts it already knows. Unknown web
material uses an estimate. Different RAM/context settings do not change this
starting target. If it cannot fit, review the RAM and storage allocation.
Auto does not switch the architecture you selected. New Auto and Extended
plans use at least a 2,048-token working window; this does not silently enlarge
an older saved window or override its allocation. If the selected window cannot
fit, review the allocation instead of assuming that a larger theoretical
maximum is available at the current settings.
On a solo Mini, **Extended** uses available CPU RAM for a larger working
window. Changing that window on a saved Mini does not resize its learned
workspace. To review a window that needs local disk, choose **Extended** and
**Allow storage-backed overflow** during Build or in Settings while the Mini is
unloaded. **Load** rechecks the selected primary storage pool after initial
learning. Only context cache pages can spill; learned weights and workspace
stay in RAM.
Keep room for the operating system and other applications. Increasing context
or parallel work also increases resource use. Studio checks the current fit;
lowering a setting does not shrink the learned brain or discard occupied context.

Standard and Ultra pause neural work when measured use approaches ninety
percent of a selected RAM/storage allocation. **Review allocation** opens
Settings; increase the indicated allocation to continue. Drafts, queued
messages and existing learned state are retained. Stop and allocation controls
remain available. Merely reclaiming a cache does not clear an allocation lock.
Growth and architecture changes, such as changing the width or number of
attention heads, require their own permissions and retention checks. Raising
the memory allocation is not approval for an architecture change.

If storage spill is enabled, **Select spill drives or folders** grants the
locations Studio may use. Spill can make larger work possible but is slower than
RAM. The remaining free-space reserve and persistent brain storage still count.
Apple unified memory is one shared pool, even when both CPU and GPU use it.

The advanced controls offer reviewed regional routes and automatic placement
for supported operations. Device availability does not guarantee that a route
will be faster or that every architecture/recovery combination is supported.
Unsupported combinations refuse rather than silently changing architecture or
dropping state. CUDA routes that identify a **packed CPU-tile fallback** still
perform those packed projections on the CPU. See
[device resources](device-resources.md), [regional routes](manual-regional-execution.md)
and [automatic placement](native-operation-auto.md) before adjusting them.

### Run a brain on a server

Choose **Execution host → Server or accelerator rental** to use a configured full Omni
host. **Continue setup on server** opens a host-connected Studio window for a
new brain. For an existing unloaded brain, **Copy to server & open** transfers a
complete private copy and keeps the local original. Home's **Server-hosted
brains** reopens that host.

The server supplies its own RAM, supported GPU/TPU/LPU/NPU devices, drives and brain storage. This option
does not rent a server for you or add remote RAM to local RAM. File selections
upload only the sources you choose; spill paths in that window are server paths.
Closing the client does not stop work on the server. See
[remote hosting](remote-hosting.md) for setup and connection requirements.

### Allow parallel agents

Open **Agents** in Conversation or the resource settings. Enable **Allow this
brain to make agents**, set **Maximum simultaneous agents**, and choose **Save
agent settings**. The displayed capacity is an estimate that changes as the
brain grows. Agents start from the main brain and share its allocation and
family limit.

Agents inherit the main brain's Best Work setting. Enable **Allow main brain to
choose agent Best Work** if it may select that setting for individual agents.
This override is off by default.

If the family approaches its allocation, work pauses and offers **Review
allocation**. Reduce or disable agents, or allocate more available resources,
then choose **Resume after changes**. Studio does not silently increase the
allocation. An active child's settings point back to the main brain. See
[agents and forks](agent-forks.md).

## Backups and exports

On Home, choose **Select**, then select the brains you want to manage.
**Select all results** applies to the current search; the selection count tells
you if other selected brains are outside it. **Clear** clears the selection and
**Done** exits selection mode.

| Action | Result |
| --- | --- |
| **Duplicate** | An independent saved copy. |
| **Export brain → Current brain** | A `.omni` backup of current saved state, with raw history included by default. |
| **Export brain → Original origin** | An export based on the original recovery state. |
| **Export brain → Local reference** | A smaller reference that depends on this device's saved blobs. |
| **Merge** | A new brain from two or more eligible native parents. |
| **Delete** | Permanently removes the confirmed brain. Export a backup first if you may need it. |

Only brains of the same architecture may merge: Mini with Mini, Basic with Basic,
Standard with Standard, or Ultra with Ultra. A merge preserves that architecture rather
than converting a parent. The selected architecture must support complete
native assembly; a matching label alone does not establish eligibility.

For a merge, select the parents, name the destination, review its resources and
access, and choose **Create merged brain**. The parents remain available. Follow
the operation until the destination is published before opening it. Retained
tasks may require source files, current permissions or a supported resume point.
Merging combines native state and history; it does not guarantee better answers.

Original and already-merged Mini brains can be combined when they do not share
retained regions. Studio checks that each original Mini has no pending reply,
learning, or active attention state it cannot carry into the new brain. A mixed
merge can carry over a finished turn's saved text context when the original
tokens and their boundaries are intact and fit the merged window. Studio
refuses the merge if it would drop context. Saved conversation history is
retained separately, and neither parent is changed. Pending reviewed MCP App
text can retain its original replay scope and source attribution when verified.
Merge does not rerun the app action or give the merged brain permission to use it.
Eligible detached afterimages keep their original bytes, region, and clock
through a mixed or nested merge. They are retained as saved state, not activated
in the merged reply. Linked afterimages can stay attached to their dialogue
when Studio can verify the original regional lifecycle. Each region keeps its
own clock. New text, reviewed App observations, supported media, and verified
idle rehearsal advance only the regions that actually admitted the event.
Verified resident working and sensory vectors can stay
active after a merge when all rows fit. Their original region, order, and
bytes are preserved, and reopening the merged brain uses their original
region's weighting. A saved slot count without the vector bytes is not enough
to merge. Studio also refuses linked afterimages it cannot verify.
**Fresh Attention** clears the selected resident vectors and working pages.
In the Mini merge review, turn on **Allow automatic RAM budget increases**
to let Studio raise the working allowance when necessary. The saved starting
percentage and retained geometry stay the same. Mini merge still needs enough
measured system RAM and primary storage to finish safely.

Basic merges retain and interconnect learned regions inside one brain, with
shared chat and imagination—not a separate model for each modality. Exact
duplicate complete retained state can share a region while the original parent
histories remain preserved. A merged Basic brain uses a distinct saved layout;
merging does not convert or rewrite the original parents. This route remains
subject to the actual source, format, ownership and resource checks used by
creation and loading. Keep the original parents and a private backup until
you've opened the destination and checked the history and work you need.

You can also ask in chat to prepare a merge and use **Review merge settings**
on its result. RAM and context changes can likewise be reviewed through chat.
A queued settings change is applied only when its status confirms it.

Use Settings' recovery controls to save or restore a recovery point. Restoring
replaces the saved neural state and history of that same brain; it doesn't
create a second brain. Export a private backup first if you need to keep the
current state too. While a full merge is in progress, **Pause** lets you
resume the same merge later. **Stop & discard…** removes the incomplete
merged output, not its parents.

**Unload**
can wait for running work to reach a supported save point. After loading again,
camera, microphone, screen sharing, remote processes and connected sessions may
need to be reconnected.

On Connected Mini, a local Recovery Point can preserve an ordinary paused
turn when no tools ran or only calculator or offline conversion results
were already used. After a reply finishes, restoration also requires that
the completion is still current and no further actions ran. **Current** and
**Private archive** can both carry the current pause when tools were off, or
when only calculator and offline conversion were enabled and their results
were already used. **Private archive** also includes eligible paused Recovery
Points. Unresolved tool activity and other live grants don't transfer. Import
where the original brain identity is unused; importing does not load the brain.

To take the desktop app as well as one ready, unloaded brain to another
computer, open **Portable workspace → Create a portable copy** on Home, select
the brain and choose **Create portable folder**. Choose a runtime for the
destination's operating system and CPU architecture. On first launch, use
**Prepare saved files → Review destination** before approving the fit and
loading the brain. See [portable workspaces](portable-workspaces.md) for the
Windows, macOS and Linux requirements.

### Keep private exports private

**Include raw chat history, action arguments and outputs** starts checked.
Leave it checked for a full backup. Clear it to export without chat messages,
tool inputs and results, or the saved records that can reproduce them. This
also leaves out recovery points, temporary chat context, pending chat replay,
the activity journal, generated artifacts and the learning workspace. The
original brain is unchanged. If an older or merged checkpoint binds history
to the model in a way that cannot be separated safely, the export stops
instead of silently including those records.

This is not a way to make a brain anonymous. Learned memory, retained training
sources, file paths and settings may still contain private information.

A complete `.omni` export may contain conversations, personal facts, attachments,
questions, learning sources, artifacts and pending work. Treat it as a private
backup. Exporting does not automatically remove personal information or erase
facts already learned. A local-reference export is not a standalone backup.

API keys, live connection sessions and current-device permission grants are kept
separately. An imported brain may need its integrations, access and resource
locations reviewed on the destination. See [full merging](full-merge.md) and
[brain archives](whole-brain-catalog-archives.md) for advanced details.

## Brain map

Open **Brain map** and choose **2D** or **3D** to explore recorded nodes and
connections. Use **+**, **−** or the wheel to zoom, and **Fit** to reset the view.
Drag to pan in 2D or rotate in 3D; **Shift**+drag pans in 3D. With the map focused,
arrow keys move the view and **Home** fits it.

Selecting a recorded node or path follows its saved identity. Paging moves
through available records. Layout is a visualization of software connections;
it is not anatomical position, and a stored connection alone does not mean it
is currently firing. See [how OmniCortex represents a brain](brain-versus-biology.md).

## Tools, connected apps and extensions

Open **Tools & permissions** to choose what each brain may access.
**Omni interface settings** lets a permitted brain inspect and change saved app,
instance and plugin settings through the same services as the UI. Source and
access changes retain exact review; credentials remain in trusted setup forms.
See [changing settings through chat](app-settings.md).
Related controls appear together under **Clock**, **Clipboard**, **Web** and
**Maps**. Expand a group to change its individual permissions. **Mixed** means
those permissions currently have different settings; grouping does not grant
additional access.

| Level | What it allows |
| --- | --- |
| **Off** | The tool is unavailable. |
| **Ask** | Each action waits for your approval. |
| **Auto** | Supported lower-risk actions can run; actions requiring review still ask. |
| **Full** | Broader enabled actions can run without per-call approval, within host and operating-system access. |

An approval applies to the displayed action and arguments. Connected apps,
plugins and custom tools also follow the permissions of the tools they call.
Availability depends on the host, installed software and configured connection.

Ask for everyday operations in Conversation. Common tools cover:

| Task | Setup or reference |
| --- | --- |
| Read, search or write files; run shell/code | [File tools](file-tools.md), [administrator access](administrator-access.md) and [managed environments](managed-environments.md). |
| Search the web and inspect selected images | Web permissions; [web images](web-image-inspection.md). |
| Get date/time, use a timer or stopwatch, set reminders | [Clocks and reminders](host-clocks.md). Studio must remain running for local delivery. |
| Calculate or convert units and time zones | [Everyday utilities](everyday-utilities.md). |
| Find places or request your current location | [Maps](maps-presets.md); Location / GPS requires its own tool and OS permission. |
| Read or edit calendars | [Google, Outlook and Apple/iCloud calendars](calendars.md). Connections start read-only. |
| Keep notes in a clipboard or access the system clipboard | [Clipboards](clipboard.md); the brain's private clipboard and computer clipboard have separate access. |
| Reuse timed or triggered actions | [Host automations](host-automations.md) and [action-file canvas](action-canvas.md). |
| Present a graph, simulation or interactive page | [Saved HTML artifacts](html-artifacts.md). |

### Connect an app

Open **Personalization → MCP Library**, or **Browse MCP Library** under
**Add an app or integration**, to find a connector. **Recommended** searches
curated entries; **Show all** searches the official MCP Registry, Docker MCP
Catalog and saved app-wide entries. **Find with helper model** shares only
your search and shortlisted public catalog details with your configured helper.
Adding a supported endpoint from the library saves it disabled; enable and
authorize it under **Connected apps** before use. Browsing does not teach a
brain or install a package. See the [connector library](mcp.md#connector-library).

Choose **Add connected app**, find a service and choose **Set up**, or use
**Custom connection** for your own supported service. Review its address and
connection details before **Add connection**. **Add for all instances** is on by
default; you can limit it to this instance or exclude specific instances.

Review the account controls and discovered features for each connection. Saved
credentials and a live connection are different states; **Refresh** reconnects
and discovers, while **Refresh status** reads the saved/current state.

MCP supports Streamable HTTP and installed local stdio servers, with bearer,
explicit environment or supported OAuth/OIDC authentication. Review remote forms,
sampling and connected-App requests in Studio when asked. Long-running remote
tasks have their own status and cancellation; **Stop waiting** only stops the
local wait.

For Gmail, Drive, Docs, Sheets, Slides and Calendar, **Connect Google Workspace**
uses one sign-in. Only approved services can connect, and each retains its own
tool permissions. See [Google Workspace setup](mcp.md#connect-google-workspace).

**Adobe Creative Cloud** is available when the host's backend is configured.
Its panel links your Adobe account. See [connected apps and integrations](INTEGRATIONS.md)
and [Adobe setup](adobe-connected-apps.md).

### Add features and themes

The **Plugins** area imports and exports plugin packages. **Plugin maker**
creates or edits menus, styling, interactive features, custom tools and training
formats. Enable the package and the access you want for each brain; executable
runtime features also have an explicit activation control.

**Studio themes** applies a theme from an enabled package. **Clear plugin theme**
restores Studio's appearance selection. For native Python modules, use **Native
AI backend modules** and **Save backend settings**. These modules can modify
inference and learning directly and run with the app's OS access, so use trusted
code and keep a backup before experimentation.

Start with the [plugin guide](plugins.md), [backend add-ons](trusted-backend-addons.md)
and [custom training formats](executable-training-parsers.md). Trusted
[full application plugins](full-app-plugins.md) can also extend cloud hosting,
inference, tools and the Studio interface.

## Temporary side chats

Type **`/ask`** or **`/side`** in the main composer. Add a question after the
command to send it to the side chat. The main brain can also open a side chat
with a draft for you. The side chat starts from the same brain's learned
state and retained context. Parent messages are not shown in the side panel,
archived as side messages, or sent back as new evidence when you merge.

Drag the header toward the left, right, or bottom to preview docking, then
release to snap the panel there. Leave it floating, resize it, or choose
**Pop out** for a separate window. You can also pick a dock position from
the panel's placement menu without dragging.
To dock a popped-out chat, drag its chat header to the left, right, or bottom
edge of the main chat and release. **Dock back** also brings it back without dragging
and works on desktops that block apps from moving windows.

Side chats use the main brain's RCC allocation. If a send won't fit, Omni
keeps the draft. The side fork doesn't learn while you use it, run Best Work,
or create agents. Its only tools are the read-only local clock and calculator,
when the main brain allows them. Older turns can leave the side chat's active
context without disappearing from the panel's transcript.

Choose **X**:

- **Close** writes a timestamped transcript under the brain's local
  `sidechat/` folder, then disposes of the fork without merging anything.
- **Merge to main** adopts the whole retained native context into the
  existing brain using its reviewed fork merge. It merges only the messages
  that already left that context as separate evidence. Omni keeps the parent
  context and does not turn the transcript into a prompt. If the merge won't
  fit, the fork is kept so you can retry after adjusting allocation.

## Media and calls

The microphone beside Send dictates **text**, without starting a call. Click
once to start and again to stop, or hold it while speaking and release to stop.
Edit the transcript, then press Enter or Send. Typing or Cancel stops dictation
without sending. Speech recognition availability and processing depend on the
platform recognizer; Omni reports an error if it is unavailable.

In **Appearance → Speak to AI**, set a hold-to-talk shortcut. In the focused Omni
chat, hold that shortcut, speak, and release to send the transcript as an ordinary
text message (queued if the brain is busy). It appends to any existing draft.
Switching chats, leaving the window, or pressing Escape cancels without sending.
When the draft has no text or attachments, **Voice** opens the existing call panel.

Ask for images, audio or video in Conversation. Generated media appears with
the related action; use its player or saved artifact to inspect it. Output
quality depends on what the brain has learned and the available resources.

Open **Call** to use voice, camera or screen input. Review the device and OS
permissions, then choose **Start voice call**. **End voice call** stops the call.
Platform speech recognition/playback and native audio choices depend on the
device and the brain's audio capability. See [voice routing](voice-routing.md)
and [camera and screen input](camera-screen-call.md).

On **Automatic** input, a brain above 200B measured parameters can receive raw
mic audio if it supports direct audio and averages at least 200 generated
tokens/sec over the last 30 minutes. Omni chooses the route at call start.
Platform speech recognition puts the recognized text in the chat. Spoken
replies keep the original reply text in chat, whether platform TTS or the
brain's audio renderer speaks it. In a native call the same brain writes down
what it heard using **Save voice transcript**. The text is shown beside the
original voice message, which remains the brain's input. The reply isn't played
aloud until that transcript is saved. If the brain doesn't save it, the reply
can still appear as text. New brains learn this protocol during initial setup;
transcription accuracy still depends on what the brain can hear and understand.

**Record** can save delivered spontaneous imagination from the available rolling
window or as it arrives. Open **Saved recordings** to inspect retained fragments.
Temporary output expires unless captured. Recording saves delivered material;
it does not reconstruct output that was never retained. See
[recording and replay](imagination-capture.md).

## Use a companion

Pair an Android or iOS companion with the gateway shown by Studio, or choose
**Open browser companion** on the pairing screen. The selected brain still runs
on its Studio host. You can read chat history, queue messages, stop a turn,
resume an eligible saved reply, or inspect and steer Best Work branches in a
reply you started or resumed on that device. Build, Merge, Learn, backups, and
supported Training & Evolution operations also use the host.

The paired device can answer saved questions, review an eligible tool request,
and change settings such as acceleration or plugin access. For a change with
several review pages, confirm each page of the exact proposal. Pairing alone
does not authorize it. Host operating-system prompts still require the host.
See the [companion guide](mobile-companions.md) for pairing, supported controls
and platform requirements.

## Troubleshooting

| What you see | What to try |
| --- | --- |
| Chat is unavailable | Check initial-learning status, then use **Load / review fit**. Read any paused-source error before retrying. |
| Not enough resources | Close unnecessary work, review RAM/context and selected spill storage, or reduce agents. Resume after the fit is accepted. |
| Learning appears stuck | Check the current phase, **Training log**, source coverage and open questions. Preparing or decoding a large file can take time. |
| A source was rejected | Read its error; check file integrity, permissions and decoder support. Rejected records were not counted as learned. |
| A tool is unavailable | Check its permission, connection/account state and required installed runtime. |
| A reply is waiting | Look for an approval, question, queued job or resource pause. Expand the relevant action card. |
| Stop or Unload is taking time | Wait for the named operation to acknowledge it. Remote work and devices may require separate cancellation or reconnection. |
| A teacher request has uncertain status | Review the saved job before retrying; another attempt may repeat a paid request or learning update. |
| Output is repetitive or incorrect | Review the material taught and give a concrete correction. Successful setup or source processing does not establish answer quality. |
| Another window changed settings | Reload the current settings and reapply the intended edit. |

When reporting a problem, include the app version, operating system, visible
phase, error and steps to reproduce it. Keep API keys, private conversations and
brain archives out of public reports. More guides are available in the
[documentation index](../README.md).
