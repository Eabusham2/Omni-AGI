# OmniCortex architecture

## Implementation status

OmniCortex is a research architecture. Its Mini, Basic, Standard and Ultra choices are normally available without an experimental opt-in. Source, operator and component checks are not evidence of AGI, consciousness, biological equivalence, frontier-model quality or a passed whole-brain lifecycle. Unsupported device/format combinations and actual resource or ownership failures still refuse before proceeding.

External models are not used to create or answer for a new brain. Every new
Build starts from recorded random OmniCortex initialization. Import is a
separate operation for an existing `.omni` checkpoint whose container,
required features, architecture declaration, schema version, license ledger,
file lengths, checksums, and tensor contents pass validation. New exports use
container format 2 with complete Brain Map/catalog closure. Supported native
format-1 archives without catalog state remain read-only legacy imports;
unknown required features are rejected rather than silently omitted.

The word “brain” is a product metaphor. The implementation keeps these states distinct:

- native learned cortical connections;
- authoritative packed ternary synapses and separate non-weight activity;
- plastic fast weights, LIF activity, and STDP traces;
- liquid recurrent state;
- distributed substrate neurons and assemblies, VSA hypervectors, and typed
  signed ternary synapses;
- bounded conversation and working-memory state;
- optional retained source material;
- native image, audio, and video region parameters belonging to the same brain;
- tool permissions, which are enforced outside the model.

## Process boundary

```text
sandboxed React renderer
        |
        | grouped, typed preload API
        v
Electron main process
  - validates IPC
  - owns dialogs, storage, jobs, and tool grants
  - supervises the worker
        |
        | JSON-RPC 2.0, one JSON object per line, protocol version 1
        v
local OmniCortex Python/PyTorch worker
  - owns model tensors and neural state
  - writes model state only below the selected brain directory
  - reads user-selected ingestion paths passed by Electron
```

The renderer has no direct Node.js, filesystem, process, or credential access. Electron denies unhandled web permissions and sends validated work to the local worker. Stable v1 does not substitute a second TypeScript “brain” when the authoritative PyTorch worker is unavailable; neural creation, chat, training, and inspection fail visibly until that worker recovers.

## Build initialization and hardware selection

Hardware sizing is separate from the brain's architecture. Auto allocates
resources for the chosen architecture; it does not switch between them.
These are architecture/storage choices, not fixed intelligence levels or
hardware tiers. Existing saved brains load their recorded learned geometry;
supported learning-driven growth is separate from resource settings. Runtime
RAM, context and spill settings can change only within supported
resource and retained in-use context limits.

The choices also have different storage contracts: Mini stores LittleBit
projection factors and scales; Basic uses grouped ternary codes with shared
scales; Standard and Ultra store per-contact strength and resistance. A ternary
sign alphabet is not an all-in 1.58-bit storage or RAM claim. See the
[model card's storage disclosure](MODEL_CARD.md#weight-representation-and-storage)
for the exact distinctions and verification scope.

Basic's canonical connections use bit-contiguous radix-3 groups of 128 values
(203 code bits) plus shared positive FP16 scales, without per-contact strength
or resistance streams. Standard preserves the existing native16 design
(16 strength levels) with six shared refinements: ongoing two-way regional feedback, context-adaptive
attention, heterogeneous response/history and Best Pick-controlled compact
branches, contribution-based local/delayed/selective-replay learning,
same-brain multilevel sensory/imagination feedback, and completion-driven
responses. Ultra combines its 26-level connections and six recurrent
processing roles with the 23 mechanisms covering dynamics, plasticity,
refinement, memory/replay, sensory/spatial processing, clocks and action gating.
These implementation contracts do not establish trained behavior.

The older hardware-profile resolver considers logical CPU count, system memory,
and Electron GPU status:

- Workstation at 48 GiB RAM, or at least 32 GiB plus 24 logical CPUs;
- GPU at 12 GiB RAM plus an available GPU process;
- Personal at 16 GiB RAM;
- Micro otherwise.

Those thresholds select a resource baseline, not a fixed parameter-count or
transformer-width ceiling. A fresh Mini starts with a fixed six-layer,
192-channel cortex; its BPW preset selects the packed factor layout. Fresh
Basic, Standard and Ultra use the versioned initial-material seed policy:
built-in origin lessons, supplementary capability lessons,
documentation and selected initial-source byte estimates determine a modest
nonzero starting width, depth and workspace table. This is an explicit
engineering volume heuristic, not a biological conversion, semantic capacity
measurement or claim of optimal trained size. The exact inventory of the chosen
shape is sealed in the build descriptor. RCC, context, scratch and storage
affect admission only: a shortfall does not silently resize that seed.
Historical fixed-profile counts are reference
baselines, not the size of every new brain; the preflight descriptor and saved
Runtime Card identify the selected instance. Existing saved shapes are not
silently resized to a preset when loaded. New Auto and Extended plans require
a selected context of at least 2,048 tokens; authenticated smaller saved
windows retain their compatibility behavior without dropping in-use state.
Execution backends are architecture- and operation-specific: an available GPU
does not override a CPU-only or otherwise unsupported route. The Runtime Card
reports the actual placement/fallback. Neither a hardware label nor a planner
estimate is measured neural throughput or blanket GPU qualification.

For Standard and Ultra, supported learning adds representations, connections
and processing modules subject to current allocation admission. Width/head
changes and layer additions are separate architecture-evolution operations,
not an automatic fixed number of new layers per token. Changing those software
dimensions is not equivalent to adding anatomical human cortical layers.
Near ninety percent of a measured selected RAM/storage grant, work pauses
at its recoverable boundary. Increasing the deficient grant clears the lock;
cache reclaim alone does not substitute for the required allocation review.
Stop, status and allocation controls remain accessible.

The public worker accepts one creation origin: `ground-up` with
`foundation_model_id=none`. It allocates fresh packed ternary synapses from the recorded
seed, trains the native core and substrate on the hash-described local
tool/action curriculum, verifies changed neural state and exact ternary packing,
then records the trained state as the immutable origin. Explicitly selected
initial files/media/web resources train the current copy before the desktop
unlocks Chat. A failure keeps the persisted initialization gate closed.

Import/load accepts only verified ground-up OmniCortex checkpoints. Older
Starter, Blank, and external-foundation formats are rejected rather than
reinterpreted as native weights. See
[the ground-up native-build contract](development/GROUND_UP_OMNICORTEX.md). This source contract does
not by itself prove that a newly trained brain is fluent or passes live
acceptance.

## Per-turn data flow

The numbering below inventories observable dependencies in one turn; it is not
a fixed memory-stage conveyor. Working activity, fast temporal learning,
spreading activation, rehearsal, stability, interference, decay, and slow
learning overlap and can recur as the state settles.

1. Text crosses a UTF-8 byte-token boundary; supported media crosses its trainable pack.
2. Electron derives a bounded structural list of enabled tool IDs, actions, and grants. The worker normalizes it and binds deterministic VSA symbols for each capability; it does not serialize tool descriptions into prompt text.
3. `NeuralSubstrate` creates or recalls a distributed neuron assembly, blends its VSA representation with the tool-capability vector, and remains the sole authority for associative memory.
4. Signed ternary recurrent pathways spread excitation and inhibition through related assemblies. Fan-in normalization and damping settle the state without a fixed hop count.
5. A stateful LIF router integrates activity and emits spikes.
6. Pair-based STDP updates recurrent fast weights when plasticity is enabled.
7. CfC or LTC-like state evolves and emits retention, threshold, noise, and ponder controls.
8. The active assembly vector conditions the ternary decoder or a modality generator.
9. Novelty and sampled uncertainty can allocate competing generation branches until score convergence, workspace pressure, or host-resource pressure settles them; there is no fixed thought-count budget.
10. The selected output, seed, spike metrics, routes, active assembly IDs, parameter delta, prompt-token digest, and tool-channel status are recorded in the neural trace.
11. The worker persists model state atomically and appends checksummed operational events to SQLite.
12. When live salience and scheduling call for it, replay and slow learned-weight updates run transactionally with a baseline/final-loss gate.
13. A passing candidate is saved; a regressing, non-finite, or failed candidate is restored from the in-memory backup and recorded as rejected.
14. Candidate phases and a complete pre-candidate safe-tensor backup are durable. A
    load after worker termination quarantines unfinished training and restores
    that backup when promotion had started, before any model tensor is read.

Default parameter-only generation does not convert recalled long-term memories or tool schemas into hidden prose. It uses recalled vectors, capability vectors, fast weights, recurrent state, learned parameters, and the explicitly reported bounded recent-dialogue token ring. Trace fields distinguish truthful recent-context expansion from hidden-prompt expansion, which remains false; they also identify the VSA-internal tool channel and hash the actual input and recent token IDs. The trace's generated explanation is a model self-report, not a guaranteed private chain-of-thought transcript.

Default chat, streamed ingestion, direct learning, checkpoints, parameter
accounting, and packed export do not call or persist the retired
`NeuralSequenceMemory` cue-to-answer store. Native learning uses the shared
substrate/cortical path. Historical sequence diagnostics and bundled-Starter
results are not current product mechanisms and cannot establish fluency,
held-out recall, or cortical learning after Fresh Attention. Those outcomes
remain unproven until a native ground-up trained brain passes them.

Chat-learning acceptance requires a worker restart after clearing attention,
with zero prior recent-dialogue tokens, foundation-history messages, prompt
expansion or retrieved source text. Evidence must show accepted source coverage,
fast synaptic mutation and a completed cortical weight update that survives
reload, followed by a correct, nonverbatim model-generated answer to a held-out
question that does not contain the answer. Exact sequence reconstruction,
parameter-change fixtures and historical receipts do not pass that gate.

## Text cortex

The current engine uses a deliberately small decoder-only transformer so CPU fixtures can perform real optimization:

- byte-safe vocabulary with non-text role-boundary tokens;
- learned embeddings;
- RMS normalization;
- causal multi-head attention with rotary positions;
- gated feed-forward blocks;
- packed-authoritative linear and convolutional projections with effective
  `{-1, 0, +1}` synapses and direct bounded online updates;
- shared assembly-space conditioning;
- next-symbol prediction.

Every eligible native linear, convolutional, and recurrent STDP projection
stores and uses packed ternary synapses; there is no full resident floating
mirror of those weights. Sparse recurrent propagation uses the exact sign
(`-1` for inhibition, `+1` for excitation). Token embeddings, modality
codebooks, adaptive normalization gains, residual gains, and expert routes
now use packed ternary weights too. Normalization arithmetic, activations,
liquid activity, plastic traces, bounded update scratch, and fixed structural
constants still use higher precision, so the entire process is not 1.58-bit.
The packed shards must cover every eligible projection and dynamic synapse.

The byte-token text channel permits natural EOS before the first visible token
and valid UTF-8 scalar encodings; it does not force ASCII, a language, persona
or answer preference. NUL is excluded by the saved-message transport. Partial
scalar bytes are not streamed, and Stop/Steer retains the exact emitted valid
prefix. Natural EOS uses the typed no-reply receipt, not invented assistant text
or a human-cancellation marker.

Voluntary mid-generation Ponder returns a same-cortex cue to subsequent tokens.
Old attention/KV and workspace statistics close before the exact retained prefix
is recomputed under that cue, on both cached and full-prefix routes. An already
sampled token is not retroactively rewritten. Later genuine prefixes may select
Ponder again; decision replay remains idempotent and repeated external effects
remain suppressed.

Zero-visible warm Steer carries the actual predecessor HUMAN token segments in
a private main-owned payload bound to brain, original turn/hash, successor and
native attention epoch. It manufactures no assistant reply or ledger-history
prompt, does not learn or save a completed predecessor turn, and does not
duplicate saved partial turns. A Fresh epoch mismatch discards it. Carry plus
current input must fit the selected context and admitted RAM or pause; oversized
new input blocks Send rather than being cropped or silently enlarging context.
Syntax, cache and ownership fixtures do not establish learned language quality.

## Best Work middle layer refinement

Best Work keeps its initial ordinary response and alternate unlooped drafts.
Odd-numbered exploratory branches reuse the same decoder layers twice per
token. The primary revision and synthesis candidates also do this, even when
they run alone. These stages are optional: they still depend on the original
comparison, resource admission and action boundaries. The branch count does
not control the number of evaluations.

Mini, Basic, Standard and Ultra reuse up to four middle layers, preserving
the outer layers where possible. A one- or two-layer stack reuses its first
layer. Connected brains use their regional depths and exchange order;
nested-only parents do not loop an empty exchange. No extra model or weights
are created.

For input `h` and shared window `F`, the first output is `a = F(h)`. Evaluate
the same window again at `m = h + (a - h)/2`. The result is the equal blend
of `a` and the midpoint correction `h + (F(m) - m)`. This refines hidden
activations without training or sampling an intermediate token. Each evaluation
sees genuine previous-token context through private copy-on-write cache state.
Only the first evaluation's canonical KV is retained, once per layer/token.
Nonfinite later refinement returns the finite anchor and records that fallback;
an invalid first anchor, cancellation or execution error does not become a
fabricated successful candidate.

The winning draft carries its own pass and loop policy into visible replay,
even if an earlier draft wins. Older compatible suspended searches keep their
original Euler policy. Completed candidate records include loop evidence from all reporting
regions. Looped candidates require additional compute and resource admission;
their correctness or reasoning advantage is not implied by likelihood or
agreement. Numeric and source checks do not establish trained-model gains.

## Plastic and growable state

Weighted native router paths keep recurrent connections and separate pre/post traces, stability, use counts, membrane state and spike counts in their format's owned state. A presynaptic spike followed by a postsynaptic spike can potentiate the connection; reversed timing can depress it. Temporary activity is distinct from learned connection state. Basic uses its plain packed representation rather than adding Standard/Ultra per-contact strength or resistance fields; persistence follows the selected native format, not a universal `plasticity.safetensors` layout.

The neural substrate stores distributed neurons, assemblies, and their
effective ternary synapses as authoritative memory. Concept and idea labels are
inspection views derived from that state. Recurrent recall uses signed edge
contributions, including negative signals that suppress competing assemblies,
then applies a fan-in-normalized damped update until convergence or
working-memory/resource pressure. Stable v1 has no configured neuron,
assembly, synapse, idea, concept, expert, recall-hop, or shard-count ceiling.
Host RAM and disk reserve checks gate allocation, record measured pauses, and
allow later growth to resume.

Sidecar-backed substrate formats persist in immutable, content-addressed
generations rather than inside one ever-growing plasticity tensor. Hash-bucketed JSON shards hold
neuron, assembly, and synapse records; safe-tensor shards hold hypervectors and
higher-precision sparse learning state. The atomically promoted engine metadata
selects one generation, so an interrupted save cannot make an orphaned newer
root pointer authoritative. Unchanged shards are reused by saves, snapshots,
origins, forks, evolution rollback points, and exports. See
[the neural substrate persistence contract](development/SUBSTRATE_PERSISTENCE.md).

Sustained novelty can add small residual decoder experts under the same
resource guard. Expert growth is live and sparse; the next atomic save persists
the new structure. Growth does not resize the live transformer's dense base
tensors.

Slow-learning protection is format-specific. Native weighted paths retain
their discrete resistance/metaplastic history; older supported anchor-based
paths also have their own stability state. Basic updates its packed ternary
weights through a bounded gradient journal, without a floating master model
or per-contact strength/resistance mirror. Its separate, persistent fast-weight
banks can retain reference values and per-weight importance estimates. Later
updates resist moving the more important weights away from those references;
they are not frozen. Rejected work restores the same transaction's supported
neural, protection, RNG and host state; this is not
a guarantee of non-forgetting or proof that every recovery/device path passed.

## Isolation, diagnostics and rollback

Inline media clones the selected architecture into a constructor-free CPU
skeleton, not a second initialized brain. Copies use admitted chunks from the
same shared CPU allocation; packed owners spill to private mapped pages only
under pressure. Nonweight/control state, activity, ideas, liquid state and later
codec activations retain real resident minima. Unregistered tensor-bearing
control objects are refused. Exact isolation still copies the full selected
region, so insufficient RAM requires storage; it is not zero-copy isolation.
Preparation errors retain the exact owned failed future and typed resource
pause/error rather than dropping or regenerating an unowned artifact. Decoder
state closes after actual completion or cancellation cleanup.

Slow snapshots retain module/tensor references until bounded, admitted
serialization of control state. Authoritative packed learned weights use a
first-original changed-byte copy-on-write rollback journal, not an upfront
whole-core copy. Resistance, counters, optimizer structure, mutable context,
recent tokens and other controls still require an exact admitted baseline;
uint8 dtype is not an exemption. Restore resolves live registered targets after
topology restoration. Guards retain snapshots through real restore/commit and
every logical-batch retry, then close them before final maintenance or failure.
CPU-copy refusal can use the designated private disk fallback only when its
transfer/header RAM and disk reserve are admitted.

Core parameter diagnostics likewise journal first-original changed packed bytes
under before-write hooks, including canonical/replica installs and rollback.
Final actual codes determine signed-ternary-level net L2; repeated flips,
reversals and interrupted or rolled-back writes are not cumulative net change.
Stable owner/schema metadata survives paging; new experts contribute actual
new codes. Replacement/removal of an existing topology is refused within this
per-chat/idle scope; isolated evolution is a separate operation. Journals close
on normal return, early Steer/EOS and exceptions. Cost scales with bytes touched
plus sparse-index overhead, so full-change transactions can still be expensive.

The core delta covers decoder, memory bridge, idea adapter and liquid
weights/controls, not VSA vectors or sparse-edge net changes: those remain
explicitly unmeasured/null, not zero. STDP is activity, not an all-substrate net
weight metric. A zero core delta does not prove no learning. Exact SHA-256 still
hashes shape, dtype and historical logical C-order bytes in bounded chunks,
including GPU/strided inputs. It removes whole-owner clones, not O(P) reads.
Constructor-free storage/tensor/control checks do not qualify large-model I/O,
accelerator allocator behavior, trained quality or whole-brain recovery.

## Memory recipes

| Recipe | Exact source text | Distributed neural memory | Fast temporal/episodic synapses | Replay into slow weights | Current generation path |
| --- | ---: | ---: | ---: | ---: | --- |
| Human Consolidation | No | Yes, lossy | Yes | Yes | Recent-dialogue tokens plus neural/vector conditioning |
| Total Recall | Optional local retention | Yes | Yes | Yes | Recent-dialogue tokens plus neural/vector conditioning |
| Synapses Only | No | Yes, without source text | Yes | Yes | Recent-dialogue tokens plus neural/vector conditioning |

Total Recall's retained text is available for explicit source-selected training and private archival export. The worker never silently retrieves it into chat prompts. Both modes prepend only the bounded, persisted recent human/brain role-boundary token ring. In `parameter-only` mode, all older knowledge enters through learned parameters, semantic/VSA recall, fast weights, and liquid state. In `working-memory` mode it additionally blends a bounded, recency-weighted recurrent activity vector. The trace reports recent-token occupancy, hashes and eviction count separately from hidden/long-term injection, which remains absent.

For a new ground-up Build, the planner checks how much active context and
paged memory fit the selected RAM and storage. That working budget is distinct
from the neural shape: for Basic, Standard and Ultra the initial-material
seed sets the starting workspace table. Preflight reports the exact parameter
total for the selected descriptor. Versioned baseline memory
counts and storage assumptions, rather than current new-build size ceilings,
are recorded in
`architecture/omnicortex-ground-up-v1.json`.
Accepted native ground-up OmniCortex imports retain their recorded
context/model shape; their effective values remain visible in the architecture
manifest and Runtime Card. Legacy Starter, Blank, foundation, Falcon, and
hybrid shapes are rejected instead of entering a compatibility mode. Token
context and latent assembly slots are separate temporary working spaces.
Whole-input integration latents scale at one quarter of the recurrent workspace
without the former fixed 32-latent ceiling. Ordinary response generation has no
tier- or organic-state-derived length cap: native completion and explicit
caller/user length constraints determine length. Stop and actual resource
admission remain operational boundaries.
Generated-media progress also has no default tier preview-count cap; explicit
caller limits remain meaningful. Permissions constrain effects independently
of output length or preview delivery.
A large temporary context does not force equally long output. Working memory
remains temporary and does not guarantee exact recall. Full output delivery
and pause/resume qualification remain separate from this length policy.

Decay lowers transient activation, eligibility, and not-yet-stabilized neural
strength but never cardinality-deletes a neuron, assembly, synapse, or vector
record. Metaplastic stability and replay reduce catastrophic interference; the
immutable origin and snapshots provide rollback. Parameter-only memory remains
lossy, so exact source recovery requires Total Recall / Retain exact sources.

## Multimodal baselines

The native modality regions share the configured assembly/hypervector dimension
and belong to the same saved brain, rather than independent provider models.
A ground-up Build initializes their connections from its recorded seed;
loading an accepted saved brain preserves its recorded modality weights:

- a compact convolutional vision encoder;
- a VQ image autoencoder with a ternary, idea/time-conditioned latent transformer trained against an explicit latent noise-prediction objective;
- a two-stage residual-vector-quantized audio codec with a ternary latent-token generator;
- a compressed video autoencoder with factorized spatial/temporal latent denoising, an explicit noise-prediction objective, and a CfC-like liquid temporal gate.

Small modality fixtures exercise individual components; they do not establish
full-brain integration, trained quality or biological equivalence. Image input
supports Pillow-compatible images. Audio accepts PCM WAV, formats supported by
libsndfile such as FLAC/OGG, and FFmpeg-decoded MP3/M4A/AAC. Video accepts
animated GIF/WebP and FFmpeg-backed MP4/WebM/MOV. Studio uses a configured host
FFmpeg when present, or provisions its checksummed runtime for a supported
platform. An unavailable runtime is reported explicitly. Generated artifacts
are PNG, WAV, and H.264 MP4 when the runtime is available; animated PNG remains
the built-in fallback. These are compact research implementations inspired by
DiT, EnCodec, and Latte, not quality-equivalent reproductions.

## Persistence and lineage

On Windows the default repository root is:

```text
%LOCALAPPDATA%\OmniAGI\brains\
```

`OMNI_AGI_DATA_DIR` overrides the base directory; the app appends `brains`. If neither Windows location nor an override is available, Electron's `userData` directory is used.

The exact payload layout depends on the saved native format. Basic selects
its canonical codes/scales, plain memory, private RNG, controls and activity
through a unified mutable-state generation; it does not require fabricated
legacy core/plasticity sidecars or inference exports to restore. Ultra selects
its own complete native components. Merged brains retain the original parent
state and ancestry trees as well as the selected current state. Copy/restore
must follow those real metadata references.

The common application layout below includes sidecar-backed native profiles;
it is not a required file list for every architecture:

```text
brains/
  .blobs/
    <sha256>                         content-addressed source/tensor blobs
  .trash/
    <brain-id>-<timestamp>/          recoverable app deletions
  <brain-id>/
    brain.json                       current inspectable application state
    origin.json                      immutable inspectable origin
    snapshots/
      <snapshot-id>.json
      <snapshot-id>.meta.json
      <snapshot-id>/engine/
        brain.json
        core.safetensors
        plasticity.safetensors
        substrate/                     exact referenced sharded generation
    artifacts/
      browser/                       guarded browser-task screenshots and evidence
    engine/
      brain.json                     current neural metadata
      core.safetensors               decoder, liquid, adapters, modalities
      plasticity.safetensors         SNN, replay, and liquid activity
      substrate/
        manifest.json                atomic pointer to committed generation
        generations/<sha256>/
          manifest.json              immutable bounded-shard index
        blobs/
          <sha256>.json              neuron/assembly/synapse record shards
          <sha256>.safetensors       hypervector and synapse-learning shards
      packed-ternary/
        manifest.json                exact eligible-forward coverage
        manifest.sha256              canonical-manifest checksum
        ternary-*.bin                four exact 2-bit values per byte
      events.sqlite3                 append-only operational event log
      origin/
        brain.json
        core.safetensors
        plasticity.safetensors
        substrate/                   immutable-origin referenced generation
        packed-ternary/              immutable-origin exact ternary shards
      candidates/<candidate-id>/
      snapshots/<snapshot-id>/
      artifacts/
```

JSON and safe-tensor replacements use temporary files plus atomic rename.
Substrate generation manifests and blobs are immutable and content-addressed;
the metadata commit record moves last. The event database uses WAL mode, full
synchronization, payload hashes, and triggers that reject updates or deletes.

Whole-brain merges accept eligible parents of the same architecture: Basic
with Basic, Standard with Standard, and Ultra with Ultra. They preserve and
interconnect learned regions in one graph rather than converting another
model or averaging complete checkpoints. Exact duplicate retained state can
share a region while all parent histories remain preserved. Source/schema,
ownership, resource and supported-device checks remain necessary.

Forks receive independent application state and neural metadata. Immutable tensor bytes are materialized from the repository's content-addressed store with hard links where supported and copy fallback elsewhere; subsequent atomic replacement makes the branches diverge. Fork-overlay merge preview inventories novel neurons, assemblies, ternary synapses, replay examples, evidence records, and branch-local artifacts. The authoritative worker streams a canonical digest over each brain's ID, engine/config identity, neural parameter checksum, substrate records and vectors, and replay vectors; it also reports addition, duplicate, and divergence counts. Electron binds that digest and every reviewed file hash into the review token. The merge RPC recomputes and requires the exact worker digest before mutation, so either the source fork or target base changing after review is rejected. Every regular file is separately hashed and assigned a content-addressed target path; symlinks, non-regular files, corrupt blobs, and out-of-branch paths are skipped and surfaced as review conflicts. The overlay operation copies reviewed state and replay examples, emits a hash-backed merge manifest, and preserves target-side divergent nodes.

## `.omni` boundary

`.omni` is the only supported portable whole-brain checkpoint container. It
carries both the selected current/origin payload and the immutable origin
payload, including each selected native state generation, required tensor/code
files, a model card, lineage, and SHA-256 records. The archive contract and
privacy limitations are documented in
[OMNI_FORMAT.md](OMNI_FORMAT.md). Declarative builder recipes have a separate
non-executable contract in [CATALOG_FORMATS.md](CATALOG_FORMATS.md). Partial
modality-weight pack installation is not supported.

Downloaded bundles are treated as data. A streaming ZIP/ZIP64 reader validates
paths, duplicate names, overlapping payloads, encryption/symlink flags,
compression methods, CRCs, declared lengths, executable extensions, checksums,
the `OmniCortex` architecture name and current schema version, materialized
engine format, substrate manifests/blobs, secret-redaction declaration, source
license ledger, and safe-tensor headers. There is no product-defined archive
byte, entry-count, or expanded-size ceiling; extraction pauses before crossing
the disk reserve, and ordinary filesystem/platform limits still apply. Recipes
reject unknown fields and contain no command field. Native imagination uses
the selected brain's own learned regions; it cannot install replacement
modality weights or fall back to a separate generative model. Historic pack
provenance remains saved history, not readiness evidence or install authority.
No path loads pickle data or runs repository setup scripts.

Current, origin, and private-archive exports carry the exact current and
immutable-origin payloads required by their saved format, including referenced
native generations and retained parents. Sidecar-backed profiles also carry
their required substrate and packed-ternary trees; Basic's grouped radix-3
bytes are not reinterpreted as that older inference format. Export writes
entries incrementally and upgrades to ZIP64 when physical ZIP fields require
it; import extracts and
hashes entries incrementally before an atomic brain promotion. A
`referenced-local` export uses format-aware placeholders or local-reference
markers, recording every real object hash. Import resolves every object before
verifying the actual native manifests, headers and required code/tensor files.
It succeeds only when the local repository still has all referenced
objects, so it is a storage convenience, not a shareable checkpoint.

## Tools and agents

Tool schemas are structured VSA model inputs; grant enforcement stays in Electron. They describe capability, not persona or behavior, and create no additional language-prompt tokens. A learned action head scores `talk`, `tool`, `imagine`, `agent`, `ponder`, `learn`, `evolve`, and `stop`. Native ground-up brains use a trainable ternary head to select concrete enabled tool/action routes; literal values are parsed only after that choice and checked against the selected action's schema. No legacy lexical route is available through Build or Import. The head is trained on a narrow typed curriculum and does not yet establish reliable unseen-phrase routing. The dedicated typed worker channel carries action cards; response prose, slash commands, and tagged text are ignored. Native Ponder performs optional same-turn recurrent refinement before speech when its learned action is selected; external tool results still arrive after reply commit and cannot inform that same response. An edit-free `evolve` decision routes to a substrate candidate with latent replay, while source edits require exact typed path/content/parent-hash evidence. Tool results stay visible in action events and enter neural ingestion without becoming prompt text or a synthetic human message. Long-running imagination calls stream previews and remain cancellable.

`Off` rejects execution. `Ask` issues a single-use approval token bound to the exact brain ID, tool ID, action, and SHA-256 digest of the serialized JSON arguments. It expires after a persisted user interval that defaults to 30 seconds (configurable from 1 to 3,600 seconds), and chat shows the live countdown. `Auto` executes its safe subset but still asks for writes and other risky operations; its file reads are confined by real-path checks to the selected brain directory. `Full Authority` executes a valid invocation without an approval token. All levels append permission, invocation, result, cancellation, and failure stages to the same operational trace used by the brain. Arguments are represented by names and digests rather than copied file contents. Active processes, fetches, browser loads, MCP calls, and modality jobs have cancellation paths; a cancelled worker job is interrupted and late results are ignored.

MCP servers use the 2025-06-18 initialize/initialized, `tools/list`, and `tools/call` lifecycle over Streamable HTTP or an explicitly selected, already-installed stdio executable. Arbitrary repository setup scripts are never run. Tool IDs are namespaced per brain/server. The current non-text capability channel encodes IDs, actions, structural property names, and primitive types, but not enough required-field/description semantics to claim a newly connected tool is fully understood by the model. Remote descriptions are ignored as untrusted prose. Installed schemas are also learned through ordinary neural ingestion; that does not prove natural invocation. Calls remain subject to per-brain permission, audit, cancellation, and visible result handling.

API teacher learning supports OpenAI Responses, Anthropic Messages, and Gemini Interactions requests. It sends only the explicit user-authored learning question and never supplies a system message. Responses become typed corpus-imitation trajectories with `rlhf=false`, `rewardModel=false`, and `hiddenBehavioralPrompt=false`, then traverse fast synapses, assembly formation, replay, and slow-weight training. Provider keys and optional MCP bearer tokens live in an OS-encrypted application store outside all brain roots; if secure OS encryption is unavailable they remain session-only in process memory. Status surfaces return only configuration state and a four-character hint. Credentials never enter neural inputs, journals, provenance, or `.omni` archives.

The browser executor runs a sandboxed persistent partition scoped to one brain. Public-network validation is applied to page, redirect, websocket, and subresource destinations; browser permission requests, downloads, popups, private-network targets, and non-web navigation are denied. Typed steps can navigate, click, type, press keys, wait for selectors, extract bounded DOM data, and capture screenshots. A permission-approved visible session can retain sign-in cookies without exposing renderer filesystem or Node access.

System files, host-native System shell, code execution, guarded web fetch/search,
browser automation, modality generation, brain agents, and source evolution
have local executors. Ground-up training uses `system.files` and `system.shell`;
the desktop resolves PowerShell only on Windows and `/bin/sh` on macOS/Linux.
Legacy Windows protocol IDs are not a whole-brain Import compatibility surface.

Source evolution requires an explicitly authorized Git clone. `propose` creates a separate branch/worktree and applies only declared typed UTF-8 compare-and-write edits whose existing-file SHA-256 (or new-file absence) still matches. It publishes the candidate only after all paths and temporary files pass traversal, symlink, protected-evaluator, setup-script, binary, size, and stale-input checks; the lineage records every before/after hash and the complete authored diff hash. `diff` validates the worktree boundary and inventories tracked changes plus bounded untracked-file hashes. `test` runs only the allowlisted typecheck, unit-test, and build commands plus `git diff --check`, recording validation against the exact diff digest. Candidate checks temporarily link only the authorized clone's existing `node_modules`, disable npm lifecycle hooks, never install dependencies, and remove and revalidate the link afterward. Empty candidates cannot pass. `promote` requires that digest, a matching passing validation, and a clean target clone before committing and merging the candidate branch. Under Full Authority, the trusted Electron host first snapshots the brain and builds a native unpacked runtime into a separate app-managed slot. It independently verifies the executable, complete artifact tree, current-executable hash, source/evaluator lineage, and unchanged candidate before merge; a packaged host then schedules a delayed side-by-side relaunch, while development/test hosts defer it. Ask and Auto never activate source binaries. Generated response prose is never interpreted as source code, and the running binary is never overwritten mid-execution.

An `agent.fork` action creates one to four copy-on-write brain forks and runs one objective turn in each isolated identity. The parent receives result summaries but no neural mutation. Merge remains a separate, previewed user action that copies reviewed neurons, distributed assemblies, ternary synapses, deduplicated evidence metadata, retained source blobs allowed by the target memory recipe, branch-local artifacts, replay examples, and related overlays. `Synapses Only` targets receive evidence provenance but no raw source text or source blob. Whole-model weights are never averaged. The current executor runs these bounded fork turns sequentially, so this is not a claim of an open-ended parallel autonomous society.

## Cross-platform packaging

GitHub Actions uses native `windows-latest` x64 and `windows-11-arm` ARM64 runners. Each runner installs a native Node runtime, runs the full neural/unit/UI suites, builds the PyInstaller worker, and asks electron-builder for matching NSIS and ZIP artifacts. Each matrix leg expands the ZIP, silently installs the NSIS artifact into a clean temporary directory, and runs the packaged worker from both layouts. Playwright then points at the installed executable and requires the packaged worker while it builds a brain, chats, invokes tools and subagents directly in chat, navigates every primary surface by accessible name, exports a trace, generates and downloads image, audio, and video artifacts, closes the app, relaunches it, and verifies persisted identity and chat. Each successful leg emits a JSON evidence file with artifact hashes and runtime versions. Branch and pull-request packaging is always unsigned and never receives certificate secrets. Only the verified stable-tag workflow forwards `WINDOWS_CSC_LINK` and `WINDOWS_CSC_KEY_PASSWORD` into electron-builder; “signed-ready” is not a claim that a particular artifact is signed.

The x64 package contains an x64 Electron shell and x64 PyInstaller worker. The ARM64 package contains a native ARM64 Electron shell and an x64 PyTorch/PyInstaller worker that Windows 11 runs through its x64 emulation layer. The [reviewed dependency closure](RELEASE.md) does not yet have a self-contained Windows ARM64 equivalent. The engine lock is selected by the Python executable's ABI, so an x64 worker can use its x64 lock on either host. This is not a native ARM64 neural runtime. CI is configured to build, install, launch, restart, and exercise the package on a native ARM64 runner. Workflow configuration is not treated as release evidence until both native-host jobs finish green and upload their smoke records.

macOS packages are built natively on Intel and Apple Silicon runners as DMG
and ZIP artifacts. Linux packages are built natively on x64 and ARM64 runners
as AppImage, DEB, and tar.gz artifacts. Their PyInstaller workers live at
`resources/engine-runtime/omni-engine`; Windows uses
`resources/engine-runtime/omni-engine.exe`. The supervisor selects the
platform-specific executable and package smoke rejects a shell or worker whose
machine architecture does not match the matrix leg.

The macOS and Linux workflows run the neural and Node suites, package the
desktop, create and reload a safe-tensor/SQLite brain through the embedded
worker, and drive the packaged application through the Playwright restart
scenario. Artifact hashes and runtime evidence are uploaded per architecture.
Configured workflow coverage becomes release evidence only after the matching
native-host job completes successfully.

Tags do not bypass these gates. The stable-release workflow accepts only the
exact `v<package.version>` tag when its commit is contained in `main`, rebuilds
all six native package legs, validates every expected file and smoke record,
writes `SHA256SUMS.txt` plus `RELEASE-MANIFEST.json`, and only then publishes
the GitHub release.
