# Training and continual learning

Omni AGI Studio learns from conversation, selected sources and permitted tool
experience. Use **Learn** when you want to teach from particular material, and
**Training & Evolution** to manage longer tasks, inspect coverage and work with
teachers.

A new OmniCortex starts from scratch. Initial learning includes Studio's app and
tool documentation plus your chosen sources. Text, images, audio and video teach
regions of the same brain. The amount of material processed is separate from
how well a brain can use it.

Build starts with the native foundation. It then learns your regular sources
in order, including any profile material you enabled, and reads the app manuals.
It repeats the original 67 examples (34 actions, 27 tool sequences and 6 examples
of when not to use a tool) before practicing optional SFT replies in your chosen
order. This keeps general reading and built-in practice out of the reply-tuning
stage. Finally, it tunes how to choose actions, tools and arguments using the
model as it is now. Chat opens after setup saves the results. Resuming an
interrupted SFT set does not repeat the built-in practice.

The built-in lessons pair requests with examples of the right tool, action,
and inputs. For example, asking for an agent's findings uses its existing
handle; it doesn't start another agent. A lesson about restoring data or
proposing a weight edit doesn't perform that action or grant access. During
chat, the brain must use the tools actually available to it and the IDs returned
for your task. Tools from your connected servers are discovered separately:
your private accounts, files, and credentials are not in the built-in lessons.

## Choose how to provide material

| Your goal | Use |
| --- | --- |
| Give the current task a document, image, recording or folder | **Attach** in Conversation. |
| Teach one short fact without asking for a reply | **Teach** in Conversation, or send `/teach` followed by the fact. |
| Deliberately teach selected material | **Learn** in Conversation or **Training & Evolution**. |
| Give a new brain a starting set of material | **Initial learning** during Build. |
| Learn from generated lessons | An API teacher or **Learn with a local teacher**. |
| Check a claim before teaching a correction | Ask for a [fact check](v2/learning.md#check-selected-facts) in Conversation; review the finding before choosing **Learn correction**. |
| Have a brain practice and evaluate changes to what it already knows | Use [Nap](v2/USER_GUIDE.md#nap) with separate practice and final evaluation data. |
| Combine complete native brains | **Merge** on Home; see [merging](v2/full-merge.md). |

**Teach** adds a fact to the loaded brain's current context and runs ordinary
weight learning. The entire fact must fit the remaining context and the
500-character limit. Use **Learn** for longer text or a collection of sources.

Attaching saves selected files for a task without starting a training job.
Reading those attachments can still become ordinary experience. Source-learning
records, saved files and learned neural state are different things: deleting a
source file does not undo the learning it already produced.

## Supervised fine-tuning (SFT)

SFT teaches the brain **how to reply** from examples. The user's prompt gives
context; only the assistant's reply and its end marker are prediction targets.
Use ordinary Learn for reading material without example answers.

During setup, open **Choose SFT sets** under Initial learning. After setup,
open **Training & Evolution → Apply SFT**. Both use the same picker:

1. Add one or more bundled sets, download an UltraChat sample, or choose
   **Add local files**. The bundled tool lessons illustrate actions without
   running tools or changing permissions.
2. Drag sets up or down or use **Up** and **Down**. Sets run from top to
   bottom, in the order shown. Remove unwanted sets before confirming.
3. In setup, confirm the order, then create the brain. SFT runs after your
   regular material, manuals and built-in examples, before final tool tuning. Later, use
   **Confirm & apply SFT** to start a separate task on the current brain.
   Follow progress or resume in **Tasks**. If a set fails, later sets wait.

Picking a file prepares a local copy and leaves the original alone. Canceling
the picker does not start training. Stopping a running task does **not** undo
updates that already finished.
Finish an interrupted SFT task on its original installation before transferring
the brain. A copy cannot resume that task as ordinary text learning.

Use UTF-8 JSONL or NDJSON (one object per line), or a JSON object or array.
Examples:

```jsonl
{"prompt":"What is 2 + 3?","completion":"5"}
{"instruction":"Translate to French","input":"Good morning","output":"Bonjour"}
{"messages":[{"role":"user","content":"Name a primary color."},{"role":"assistant","content":"Blue."}]}
```

In a conversation, each user turn and the following assistant reply form
one pair. Opening system and developer messages are excluded. Incomplete
pairs are rejected. The two [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
samples (Hugging Face H4, MIT) come from the training split. The 10,000
conversation sample includes the first 1,000, so choose one size.

## Teach from files, text or websites

1. Open **Training & Evolution**.
2. Paste into **Text to learn**, choose **Add source → Files & media** or
   **Folder**, or enter **Web sources** one URL per line.
3. Add an optional **Instructions or improvement goal**.
4. Review web constraints if applicable, then choose **Learn**.
5. Follow the task in **Tasks**. Open **Source coverage and saved scope** to
   inspect processed records, rejections and source errors.

Studio prepares a complete file inventory before learning. Large folders may
spend time discovering, hashing or decoding files before a learning percentage
is available. **Stop preparation** stops that preparation. Files must remain
readable and match the saved source identity when learning resumes.

Use sources you are entitled to read and retain. Review material from external
providers before teaching it, especially when it contains personal information
or generated claims.

For task controls, steering, questions and fact checking, see
[learning tasks](v2/learning.md).

## Initial learning and starter materials

During Build, combine your own sources with available starter selections.
The same supported materials can be learned later in **Training & Evolution**,
including those starter selections. Use **Paste text → Add text** during setup,
or **Text to learn** afterward. **Folder / Obsidian vault** imports supported
vault notes, Canvas/Base files and media as learning data, without linking the
vault or changing About you. Hidden vault settings and plugins are not learned.
Review **Source & license**, choose a size and select **Download & add selected**.
You can select several collections and mix text, image, audio and video.
Each collection accepts one size and source version at a time. Selecting its
GitHub sample or original-source card replaces the other pending choice; remove
an already added selection before switching. The datasets are fetched on demand
so they do not enlarge the app installer.

**GitHub starter collections** provide compressed selections from the training
library. Small contains the first 1,000 complete records; Medium contains the
first 10,000. These are prefix samples, not randomized or quality-ranked subsets.
Large, when offered, preserves the complete selected source files, which may be
only part of the upstream dataset. The card lists available sizes, source terms,
download size and unpacked size. Dataset cards and source attribution stay with
the prepared material.

For complete original files, choose the **original shards** cards. Studio fetches
these directly from Hugging Face at fixed source revisions and checks their
file sizes and SHA-256 checksums:

| Collection | Small | Medium | Large |
| --- | --- | --- | --- |
| TinyStories | 1 training shard | 2 training shards | All 4 training shards plus validation |
| UltraChat 200k | 1 SFT training shard | 2 SFT training shards | All 3 SFT training shards plus `test_sft` |
| FineWeb-Edu | 1 shard | 4 shards | All 14 shards of the 10-billion-token sample |
| The Pile uncopyrighted · shard 00 | — | — | The complete shard 00 |

Learning a validation or test split means it can no longer serve as a held-out
evaluation for that brain. GitHub samples overlap their original collections,
so the selector keeps one version of each collection while allowing different
collections to be combined.

The collection downloads contain trainable records, not teacher weights or
executable tools. The Python-Edu index in the source library contains repository
names, paths and blob identifiers but no actual code, so it is not offered as a
ready learning collection. Its referenced source code would need to be obtained
first. Studio's app, tool and extension documentation is included separately in
initial learning.

### Download, unpack and remove selections

Follow the downloading, checking and unpacking status on the selected card.
**Ready** means the files have been prepared and added to the pending source
list; it does not mean the brain has learned them. Choose **Create** during
Build, or **Learn** in Training & Evolution, to start learning. Use **Cancel
preparation** to stop the current download or unpacking operation. Completed
selections stay available, while a failed or cancelled selection can be retried.

For ZIP and Zstandard selections, allow room for both the compressed download
and unpacked data during preparation. Studio checks free disk space before
starting and while writing, while preserving its free-space reserve. A shortage
appears on the material's card: free space or choose a smaller size, then retry.
Original Parquet shards are already compressed and are read directly; they do
not require a second, fully unpacked copy. Decoding and learning still need
additional working space. None of these file sizes describes the brain's RAM
allocation.

Remove unwanted selections before **Create**, or **Learn** after setup. Removing a starter selection
deletes its app-owned prepared copy, not files you supplied, and does not undo
previous learning. A failure to load the optional GitHub list does not prevent
choosing the listed original sources; **Retry material list** refreshes the list.

The builder's **Setup guide** explains the choices. Keep **Auto** resource
planning unless you have a reason to tune it, and review the live fit before
Create. Initialization and selected-source learning must finish before first
chat. If they pause, use the displayed recovery action.

## Supported sources

The available decoder determines whether a particular file can be read.

| Material | Examples |
| --- | --- |
| Text and code | Plain text, Markdown, HTML, source files and repositories. |
| Documents | PDF, EPUB, supported Office and OpenDocument files. |
| Structured records | CSV, TSV, JSON, JSONL, SQLite, Parquet and Arrow IPC. |
| Collections | ZIP/TAR archives, WebDataset shards, folders and supported dataset manifests. |
| Dataset services | Supported Hugging Face dataset sources and local `data_files` manifests. |
| Skills | `SKILL.md`, skill folders, ZIP and `.skill` packages with supporting files. |
| Images | Common PNG, JPEG, WebP, GIF, BMP and TIFF files; additional formats depend on installed decoders. |
| Audio and video | Common WAV, MP3, FLAC, MP4, WebM and MOV files; codec support varies. |

Studio streams records rather than loading the whole collection into RAM.
Malformed, encrypted, unsupported, missing or unreadable records are reported
as rejections. They are not counted as learned. Archive paths and links must
pass the source checks; scripts found in a dataset are read as material, not run.

A structured dialogue record can supply human/brain message targets.
System/developer persona fields are excluded from dialogue training.
A metadata-only index needs its referenced content before it can be learned.

For skills, include the references, templates and scripts that explain the
skill. Use the **Folder** option for a complete directory, or upload its package.
This teaches from the files; executable extensions are managed separately under
Plugins. See [skill learning](v2/skill-learning.md) and
[custom training formats](v2/executable-training-parsers.md).

Some media needs an additional decoder runtime. Studio reports a missing
decoder or malformed stream against the source. A TypeScript `.ts` file is read
as code; use `.mts` or `.m2ts` for local MPEG transport-stream video to avoid
that ambiguous extension.

## Learn from the web

Open **Web scope and dates** before starting a web task. You can:

- Limit the task to **Only these sites**.
- List **Exclude these sites**.
- Set earliest and latest publication dates.
- Supply per-site date overrides.
- Choose whether to follow links and external links.
- Keep **Respect robots.txt** enabled.

Date bounds use available publication-date evidence. An unknown date is not
filled in with the current date. Scope applies to redirects and newly followed
links as well as the starting URL.

A crawl retains its visited pages, pending links, failures and source records.
It can continue until its allowed links are exhausted or you stop it. Pause and
resume use the saved position. Repeated one-off uploads can be deduplicated;
explicit dataset epochs intentionally revisit their valid records.

You can ask in Conversation for web sources to be collected in quarantine.
Quarantined sources are retained for review without new source learning from
that task. This does not erase earlier learning from the same material.

## Progress, pausing and recovery

**Training log** shows saved stage and job events. **Older events** and
**Newer events** move through its history. The task's phase explains whether
Studio is preparing a source, learning, waiting or finishing saved work.

Percentages reflect available progress. An estimated time may remain unknown
until enough of a phase has completed. Review coverage at the end: a completed
task can still contain rejected records.

**Pause** stops at a supported boundary. **Resume** continues from the saved
source position. **Stop** retains committed learning and the cursor; it is not
an undo. If a task fails, read its error before retrying.

Unload saves supported in-progress state and releases the running brain.
Some operations must first reach a save point. After a restart, copy or import,
a task may need explicit Load, matching source bytes and current permission
before continuing. A copied provider job does not inherit a live login or an
external process.

## How ongoing learning uses experience

Working context keeps current activity available while learning updates neural
state over time. Timing, novelty, reuse, prediction error, interference and
stability affect what strengthens or fades. These mechanisms can overlap and
recur; ordinary learning does not require you to run Nap or start a separate task.

At a technical level, fast temporal and episodic synapses record immediate
relationships, while replay can carry selected activity into slower learned-weight
updates. Stable connections are less plastic. Replay and stability measures help
reduce forgetting, but do not guarantee perfect recall.

Conversation history remains available as saved history. It is not all loaded
into the current context. Ordinary human input, completed tool experience and
corrections can contribute to learning. Be specific when correcting a mistake:
include the corrected information and useful supporting material.

### What Basic learns during a reply

Ordinary chat learning is on for saved brains; there is no switch to enable it.
Basic has an additional, temporary update. For example, if you type `ABAB`,
Basic can use the byte pairs `AB`, `BA` and `AB` in that accepted message to
adjust predictions for this reply. Earlier messages and the brain's guesses
are not targets for this update. The temporary weights are discarded when the
reply ends. A supported pause can save them to resume that exact reply.

Separately, accepted text can update Basic's saved fast-weight memory. Replay
of eligible saved chat can also update shared fast weights and small low-rank
adapters that change what the brain attends to. Those updates can affect later
replies. Importance estimates help protect established fast weights during
later learning; they do not add strength fields to Basic's packed ternary
connections or guarantee recall. Other architectures keep their own learning
paths. None of this requires [Nap](v2/USER_GUIDE.md#nap): Nap recycles only
its own temporary experts after transferring their learning.

## Teach with another model

An external teacher generates lesson material for Omni to learn. It does not
replace the brain's native state.

In **Tools & permissions → Connected apps & learning → Teacher learning**,
choose a hosted provider, a supported local model server, or a custom compatible
HTTPS endpoint. Start the server yourself for a local connection; enter a key
when the provider requires one. Pick a model or enter its ID. A listed model
may not support the kind of lesson you want. Groq and signed-in CLI connections
are for the assistant or action reviewer, not teacher jobs. See
[teacher setup](v2/INTEGRATIONS.md#api-teachers) and the
[teacher provider and model list](v2/api-teacher-model-discovery.md).

For a local GGUF, open **Learn with a local teacher**, select a supported
installed runtime and model, review the resource plan, and enter lesson prompts.
Separate complete lessons with a line containing `---`. Start the reviewed job
and inspect generated lessons and learning records separately.

Pause, Resume and Stop preserve recorded progress. When a provider request or
learning acknowledgement is uncertain, review the saved job before allowing
another attempt. A retry may incur another charge or repeat an update.
See [local teacher setup](v2/local-gguf-teacher.md).

## Resource planning for training

RAM must hold the active work; authorized storage can hold supported spill and
persistent checkpoints. Large inputs are processed in smaller pieces, but the
brain still needs enough RAM for its minimum active state. Lower the selected
scale or context, reduce parallel work, or use a larger host if the fit is refused.

In Auto corpus training, Studio chooses the largest safe physical size that
exactly divides the target. A logical target of 16 can use `4 × 4`, `2 × 8`,
or `1 × 16`: physical batch size times accumulation. This changes peak memory
use without treating a small batch as the end of the dataset.

Checkpoints retain learned state and the ingestion cursor together. Optimizer
moments and step counters are persisted as typed safe tensors. Corpus ingestion
normally publishes every 512 committed source records and at the final partial
group. After an abrupt interruption, recovery uses the last published generation;
a graceful Pause is preferable when possible.

See [resource planning](RESOURCE_MEMORY_PLANNER.md) for operator details.
To host the whole brain on a server, use
[Execution host settings](v2/remote-hosting.md).

## Advanced: standalone and distributed training

The standalone trainer in `engine/distributed_train.py` is for operators running
from the repository with the required Python and PyTorch environment. It creates
a native ground-up brain and supports local and distributed jobs. Check available
arguments with:

```bash
python3 engine/distributed_train.py train --help
```

The example paths below are placeholders. Use a readable dataset, a separate
output directory and enough storage for the run. Never point two independent
jobs at the same run directory.

### Linux CUDA

```bash
PYTHONPATH=engine python3 -m torch.distributed.run \
  --standalone --nproc-per-node=gpu \
  engine/distributed_train.py train \
  --dataset /data/my-dataset \
  --output /brains/my-brain \
  --run-dir /runs/my-brain \
  --profile gpu --strategy auto --amp auto \
  --epochs 3 --global-batch-records 64 --micro-batch-records 2
```

The convenience wrapper is
`scripts/train-distributed.sh DATASET OUTPUT [options]`.

### Multiple Linux hosts

Use shared dataset and run paths. Launch once on each node with the same
rendezvous settings, changing `--node-rank` for each node:

```bash
PYTHONPATH=engine python3 -m torch.distributed.run \
  --nnodes=2 --nproc-per-node=8 --node-rank=0 \
  --rdzv-backend=c10d --rdzv-endpoint=10.0.0.10:29400 \
  --rdzv-id=omni-training --max-restarts=3 \
  engine/distributed_train.py train \
  --dataset /shared/my-dataset \
  --output /shared/brains/my-brain \
  --run-dir /shared/runs/my-brain \
  --profile workstation --strategy auto --amp auto --resume auto
```

### Windows CUDA

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train-distributed.ps1 `
  -Dataset 'D:\data\my-dataset' `
  -Output 'D:\brains\my-brain' `
  -Processes 2 `
  --profile gpu --strategy ddp --amp auto --resume auto
```

Distributed data-parallel training uses NCCL on Linux CUDA and Gloo on Windows.
FSDP requires CUDA. MPS and DirectML use single-device paths. The available
hardware, runtime and operation determine usable routes.

The global source inventory is divided among ranks. Media records are learned
through rank zero's modality path; the media gradients are not themselves
distributed across all GPUs.

### Status, cancellation and resume

```bash
python3 engine/distributed_train.py status --run-dir /runs/my-brain
python3 engine/distributed_train.py cancel --run-dir /runs/my-brain
```

Cancellation is observed at a supported boundary and leaves the last published
checkpoint available. To explicitly resume a cancelled run, clear its cancel
request, then run the same training command with `--resume required`:

```bash
python3 engine/distributed_train.py clear-cancel --run-dir /runs/my-brain
```

Keep the original dataset, configuration and `WORLD_SIZE` when resuming.
The run directory contains status, resource telemetry, per-rank source positions
and failure records. Inspect those before restarting a failed job.

## When learning needs attention

| Situation | Next step |
| --- | --- |
| Preparation is slow | Check discovered-file and hashed-byte progress; archives and media can need substantial temporary space. |
| A task is waiting | Answer its question or review its requested action, then check its status. |
| Resource pause | Review the brain's allocation and active agents; resume after the current fit is accepted. |
| Missing source after import | Select the exact matching source requested by the task. |
| Unsupported media | Read the decoder error and supply a supported encoding or install the required runtime. |
| Incorrect learned answer | Give a concrete correction and suitable evidence; review the actual result rather than only the source count. |

Return to the [user guide](v2/USER_GUIDE.md) or
[documentation index](README.md).
