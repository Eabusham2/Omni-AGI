"""Mini learned state in the original AdaptiveBrain root/mutable-state journal."""

import hashlib
import json
from contextlib import ExitStack
from collections.abc import Mapping
from dataclasses import fields, replace
from pathlib import Path

from .mini_native_host import MiniNativeHost


_FORMAT = "omni-mini-application-checkpoint-1"
_EXECUTION_SOURCES = (
    "mini_adaptive_application.py", "mini_application_checkpoint.py", "mini_argument_learning.py",
    "mini_checkpoint_context.py", "mini_curriculum_heads.py", "mini_decoder_checkpoint.py",
    "mini_decoder_growth.py", "mini_expert_growth_layout.py", "mini_nap_recycling.py",
    "mini_connected_cache_admission.py",
    "mini_dialogue_learning.py", "mini_experience_learning.py", "mini_forest_checkpoint.py",
    "mini_linear_acceleration.py", "mini_littlebit.py", "mini_littlebit_batch.py", "mini_littlebit_learning.py",
    "mini_active_live_learning.py", "mini_live_packet_learning.py", "mini_live_resume_boundary.py",
    "mini_littlebit_ops.py", "mini_littlebit_state.py", "mini_lookahead_source.py", "mini_native_architecture.py",
    "mini_native_convolution.py", "mini_native_decoder.py", "mini_native_forest.py", "mini_native_gains.py",
    "mini_native_host.py", "mini_native_host_checkpoint.py", "mini_native_kernel.py", "mini_native_linear.py",
    "mini_native_liquid.py", "mini_native_modalities.py", "mini_native_router.py", "mini_native_tables.py",
    "mini_paged_owner.py", "mini_paged_vector.py", "mini_parameter_diagnostics.py", "mini_projection_abi.py",
    "mini_training_spill.py", "mini_build_training_spill_authority.py", "mini_cuda_learning.py",
    "mini_projection_birth.py", "mini_router_learning.py",
    "mini_substrate.py", "mini_substrate_checkpoint.py", "kernels/mini_littlebit.cpp",
)


def mini_context_occupancy(recent, current):
    if recent is not None and not isinstance(recent, (list, tuple)) or current is not None and not isinstance(current, Mapping):
        raise ValueError("Mini retained context occupancy is invalid")
    count = (current or {}).get("tokenCount", 0)
    if type(count) is not int or not 0 <= count <= (1 << 53) - 1:
        raise ValueError("Mini retained context occupancy is invalid")
    return max(len(recent or ()), count)


def require_mini_generation_context(config, descriptor, generation_metadata, root_metadata):
    occupied = mini_context_occupancy(root_metadata.get("recent_token_context"), root_metadata.get("current_context"))
    active = generation_metadata.get("runtimeContextTokens", descriptor["shape"]["maxSequenceLength"])
    if (type(active) is not int or not max(8, occupied) <= active <= (1 << 53) - 1
            or type(config.max_seq_len) is not int or active != config.max_seq_len):
        raise ValueError("Mini runtime context differs from the selected generation or retained occupancy")
    return occupied


def mini_application_accounting(brain):
    return mini_native_owners_accounting((brain._mini_native_host,), descriptors=(brain.config.native_architecture,))


def mini_native_owners_accounting(hosts, link_owners=(), *, descriptors):
    from .mini_native_architecture import TRANSFORMER_BPWS, _TRANSFORMER_BLOCK
    from .mini_paged_owner import MiniPagedProjection, _WEIGHTS
    from .mini_substrate import mini_substrate_owners

    profiles = {(descriptor["runtimeProfile"], descriptor["sizing"]["referenceBitsPerWeightNumerator"],
                 descriptor["sizing"]["referenceBitsPerWeightDenominator"]) for descriptor in descriptors}
    reference = {}
    transformer_scope = False
    if len(profiles) == 1:
        profile, numerator, denominator = next(iter(profiles))
        reference["miniReferenceBitsPerWeight"] = numerator / denominator
        transformer_scope = profile in TRANSFORMER_BPWS

    memory_owners = {owner for host in hosts for _, owner in mini_substrate_owners(host.memory)}
    logical = core_bytes = memory_bytes = masters = 0
    transformer_weights = transformer_bytes = 0
    for owner in {*link_owners, *(owner for host in hosts for owner in host.owners())}:
        master = owner._sizes["_mini_fp32_masters"]
        packed = sum(owner._sizes.values()) - master
        masters += master
        if owner in memory_owners:
            memory_bytes += packed
        else:
            core_bytes += packed
            logical += (owner.layout.rows * owner.layout.cols + owner.layout.rows * int(owner._has_bias)
                        if type(owner) is MiniPagedProjection else owner.length)
            if transformer_scope and type(owner) is MiniPagedProjection and _TRANSFORMER_BLOCK.match(owner._name):
                transformer_weights += owner.layout.rows * owner.layout.cols
                transformer_bytes += owner._sizes[_WEIGHTS]
    vectors = sum(len(host.memory.neuron_vectors) * host.memory.space.dimensions for host in hosts)
    sparse = sum(len(host.memory.synapses) for host in hosts)
    packed = core_bytes + memory_bytes
    coefficients = logical + vectors + sparse
    if transformer_scope:
        reference["miniReferenceBitsPerWeightScope"] = "decoder-transformer-packed-factors"
        reference["miniActualTransformerBitsPerWeight"] = 8 * transformer_bytes / max(1, transformer_weights)
    return {"mutableDenseParameters": logical, "floatingTrainableParameters": 0, "packedTernaryParameters": 0,
            "miniLogicalFactorizedParameters": logical, "substrateVectorParameters": vectors,
            "substrateDynamicSparseSynapses": sparse, "dynamicSparseSynapses": sparse,
            "totalNeuralParameters": coefficients, "corePackedLearnedStateBytes": core_bytes,
            "substrateVectorLearnedStateBytes": memory_bytes, "packedLearnedStateBytes": packed,
            "packedAllocatedStateBytes": packed + masters, "miniTrainingMasterBytes": masters,
            **reference, "miniActualPayloadBitsPerWeight": 8 * packed / max(1, coefficients),
            "countingRule": "Logical coefficients count once; packed binary factors, FP16 payload and FP32 masters are reported separately."}


def mini_application_checksum(brain):
    host = brain._mini_native_host
    if type(host) is not MiniNativeHost or host.memory is not brain.memory:
        raise ValueError("Mini application checksum has another owned scope")
    digest = hashlib.sha256(b"omni-mini-application-learned-factors-1\0")
    with brain.core_pager._lock:
        for owner in sorted(host.owners(), key=lambda item: item._name):
            with owner._exclusive(brain.core_pager), owner._pin(brain.core_pager) as pin:
                seal = owner._publication
                owner._verify_digests(dict(pin.buffers), seal)
                digest.update(json.dumps([owner._name, seal.digests], separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


def mini_core_stream_checksums(brain, prefix=""):
    """Quantized and training streams of the exact core, not derived views."""
    host = brain._mini_native_host
    values = {}
    pager = brain.core_pager
    with pager._lock:
        for owner in host.forest.owners():
            if not owner._name.startswith(prefix):
                continue
            with owner._exclusive(pager), owner._pin(pager) as pin:
                publication = owner._publication
                owner._verify_digests(dict(pin.buffers), publication)
                values.update((owner._name + "." + stream, digest)
                              for stream, digest in zip(owner._sizes, publication.digests, strict=True))
    return values


def mini_core_namespace_checksum(brain, prefix):
    values = mini_core_stream_checksums(brain, prefix)
    if not values:
        raise ValueError("Mini namespace has no owned learned streams")
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _scoped_mini_owners(brain, roots):
    host = brain._mini_native_host
    if type(host) is not MiniNativeHost or host.memory is not brain.memory or host.memory.pager is not brain.core_pager:
        raise ValueError("Mini scoped checksum requires its original native host")
    all_roots = tuple(module for _, module in host.forest.named_children())
    owned = {module for root in all_roots for module in root.modules()}
    if any(root not in owned for root in roots):
        raise ValueError("Mini scoped checksum cannot select an unowned module")
    members = {module for root in roots for module in root.modules()}
    return tuple(sorted((owner for owner in host.forest.owners() if owner in members), key=lambda item: item._name))


def capture_mini_scoped_publications(brain, roots):
    """Authenticate the native seals alongside an existing bounded before-image."""
    seals = []
    pager = brain.core_pager
    with pager._lock:
        for owner in _scoped_mini_owners(brain, roots):
            with owner._exclusive(pager), owner._pin(pager) as pin:
                seal = owner._publication
                owner._verify_digests(dict(pin.buffers), seal)
                seals.append((owner, seal))
    return tuple(seals)


def mini_scoped_parameter_checksum(brain, roots):
    digest = hashlib.sha256(b"omni-mini-scoped-learned-factors-1\0")
    for owner, seal in capture_mini_scoped_publications(brain, roots):
        digest.update(json.dumps([owner._name, seal.digests], separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


def restore_mini_scoped_beforeimage(brain, modules, snapshot):
    """Restore original bytes and publication revisions on the same owners."""
    pager = brain.core_pager
    receipts = snapshot._mini_publications
    with pager._lock, ExitStack() as exclusive:
        current = _scoped_mini_owners(brain, modules.values())
        if tuple(owner for owner, _ in receipts) != current:
            raise RuntimeError("Mini slow rollback lost its original owned modules")
        for owner in current:
            exclusive.enter_context(owner._exclusive(pager))
            entry = pager._owners[owner]
            if entry.pins or not entry.loaded or entry.device is not None:
                raise RuntimeError("Mini slow rollback requires its quiescent CPU owners")
        snapshot.restore_modules(modules)
        for owner, seal in receipts:
            with owner._pin(pager) as pin:
                owner._verify_digests(dict(pin.buffers), seal)
            pager._observe_mutations(owner, pager._owners[owner])
        # No borrowed projection may observe the intermediate bytes. Keep
        # live version epochs invalidated rather than resurrect old caches.
        for owner, seal in receipts:
            owner._publication = seal


def _mini_application_receipt(architecture_sha, pointer, generation):
    return {"format": _FORMAT, "coreSha256": generation["roles"]["core"]["sha256"],
            "generationSha256": pointer["activeGeneration"], "nativeArchitectureSha256": architecture_sha}


def mini_execution_source(brain, checksum):
    """The existing MSS core contains both Mini's packed forest and its memory."""
    host = brain._mini_native_host
    pointer = brain.mutable_state_manifest
    if (type(host) is not MiniNativeHost or host.memory is not brain.memory
            or host.memory.pager is not brain.core_pager or type(pointer) is not dict):
        raise ValueError("Mini continuation requires its actual native host and MSS generation")
    generation = brain.state_store._generation(pointer)
    origin = generation["metadata"]
    architecture_sha = brain.config.native_architecture["sha256"]
    if (generation["brainId"] != brain.brain_id or origin.get("miniApplicationFormat") != _FORMAT
            or origin.get("nativeArchitectureSha256") != architecture_sha
            or origin.get("parameterChecksum") != checksum):
        raise ValueError("Mini continuation learned state differs from its native host generation")
    return _mini_application_receipt(architecture_sha, pointer, generation)


def mini_execution_runtime_sha256():
    """Extend the exact runtime seal only for the Mini checkpoint family."""
    from .execution_compatibility import _digest

    directory = Path(__file__).parent
    files = {name: _digest(directory / name) for name in _EXECUTION_SOURCES}
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require_saved_mini_execution_source(metadata, binding):
    """Validate saved selector DATA without granting a reconstructed host."""
    from .mini_native_architecture import is_mini_descriptor

    source, config = metadata.get("mini_application_checkpoint"), metadata.get("config")
    descriptor = config.get("native_architecture") if isinstance(config, Mapping) else None
    pointer = metadata.get("mutable_state")
    if (not is_mini_descriptor(descriptor) or type(source) is not dict or type(pointer) is not dict
            or set(source) != {"format", "coreSha256", "generationSha256", "nativeArchitectureSha256"}
            or source["format"] != _FORMAT or source["generationSha256"] != pointer.get("activeGeneration")
            or source["nativeArchitectureSha256"] != descriptor.get("sha256")
            or type(binding) is not dict or "substrate" in binding or "basicSource" in binding
            or binding.get("brainId") != metadata.get("brain_id") or binding.get("mutable") != pointer
            or binding.get("miniSource") != source):
        raise ValueError("Mini continuation differs from its selected native host generation")


def save_mini_application_checkpoint(brain, *, commit_callback=None):
    if getattr(brain, "_native_execution_restore_required", False):
        raise RuntimeError("Mini native persistence requires reload of the selected checkpoint")
    host = brain._mini_native_host
    if (type(host) is not MiniNativeHost or host.memory is not brain.memory
            or host.memory.pager is not brain.core_pager or not host.memory._operation.acquire(blocking=False)):
        raise RuntimeError("Mini checkpoint requires the actual quiescent native host")
    try:
        with brain.core_pager._lock:
            if brain.memory._pending is not None:
                raise RuntimeError("Mini checkpoint cannot select tentative associative learning")
            _save_mini_application_checkpoint_locked(brain, host, commit_callback)
    finally:
        host.memory._operation.release()


def _save_mini_application_checkpoint_locked(brain, host, commit_callback):
    from .brain import ENGINE_SCHEMA_VERSION, _iso_now
    from .execution_checkpoint import ordinary_execution_metadata
    from .mini_live_packet_learning import require_mini_live_publication
    from .mini_whole_brain_catalog import publish_mini_whole_brain_catalog
    from .persistence import atomic_write_json
    from .root_metadata_publication import ordinary_root_metadata_publication
    from .whole_brain_catalog import InspectionScratch

    brain.updated_at = _iso_now()
    brain.paged_working_memory.persist_activity_baseline()
    previous = brain.mutable_state_manifest
    plasticity = {name: value for name, value in brain._plastic_tensors().items()
                  if not name.startswith(("router.", "state.rng_"))}
    parameter_checksum = mini_application_checksum(brain)
    pointer = brain.state_store.stage_generation(core={}, plasticity=plasticity,
        optimizer_state=brain._optimizer.state_dict(), replay=brain.replay, _mini_host=host,
        metadata={"schemaVersion": ENGINE_SCHEMA_VERSION, "miniApplicationFormat": _FORMAT,
            "nativeArchitectureSha256": brain.config.native_architecture["sha256"],
            "parameterChecksum": parameter_checksum, "trainingSteps": brain.counters["training_steps"],
            "runtimeContextTokens": brain.config.max_seq_len})
    generation = brain.state_store._generation(pointer)
    brain.mutable_state_manifest = dict(pointer)
    brain._bind_ingestion_checkpoint_generation(pointer)
    brain.conversation.backfill(brain.messages, brain.traces)
    metadata = brain._metadata()
    metadata["mini_application_checkpoint"] = _mini_application_receipt(
        brain.config.native_architecture["sha256"], pointer, generation)
    for role, name in (("core", "core"), ("plasticity", "plasticity"), ("substrate", "core")):
        metadata["files"][role] = "state/" + generation["roles"][name]["path"]
    with InspectionScratch(brain.resource_policy.reserve_ram) as scratch:
        metadata["whole_brain_catalog"] = publish_mini_whole_brain_catalog(
            brain, metadata, brain.engine_path, generation, admit=scratch.admit,
            reserve_disk=brain.resource_policy.require_disk)
    completion = ordinary_execution_metadata(brain, metadata)
    from contextlib import nullcontext
    with (completion if completion is not None else nullcontext()), ordinary_root_metadata_publication(
            brain, metadata, committed=commit_callback, require_witness=True) as publication:
        # A witness on every Mini commit distinguishes a rejected write from
        # a selected native generation whose return acknowledgement was lost.
        require_mini_live_publication(brain, publication)
        atomic_write_json(brain.engine_path / "brain.json", metadata)
    brain.state_store.publish(pointer)
    brain.state_store.prune_unreferenced([pointer, previous])


def _read_mini_application_selection(engine, metadata, *, _primary_kv_data=False):
    from .config import OmniConfig
    from .mini_native_architecture import require_mini_working_memory_selection, validate_mini_native_architecture
    from .mini_projection_preferences import mini_cpu_resource_settings
    from .offload import MutableStateStore

    receipt, raw, pointer = (metadata[key] for key in ("mini_application_checkpoint", "config", "mutable_state"))
    allowed = {field.name for field in fields(OmniConfig)}
    if (type(receipt) is not dict or set(receipt) != {"format", "coreSha256", "generationSha256", "nativeArchitectureSha256"}
            or receipt["format"] != _FORMAT or type(pointer) is not dict or type(raw) is not dict
            or not set(raw) <= allowed):
        raise ValueError("Mini application checkpoint receipt/configuration is invalid")
    descriptor = validate_mini_native_architecture(raw.get("native_architecture"))
    state = engine / "state"
    if state.is_symlink() or not state.is_dir() or (state / "blobs").is_symlink():
        raise ValueError("Mini application checkpoint has no owned generation directory")
    store = MutableStateStore(state, metadata["brain_id"], None)
    generation = store._generation(pointer)
    core = generation["roles"]["core"]
    origin = generation["metadata"]
    if (generation["brainId"] != metadata["brain_id"]
            or origin.get("miniApplicationFormat") != _FORMAT
            or origin.get("nativeArchitectureSha256") != descriptor["sha256"]
            or origin.get("trainingSteps") != (metadata.get("counters") or {}).get("training_steps")
            or receipt["nativeArchitectureSha256"] != descriptor["sha256"]
            or receipt["generationSha256"] != pointer["activeGeneration"]
            or receipt["coreSha256"] != core["sha256"]):
        raise ValueError("Mini application checkpoint does not select its original native generation")
    source = state / core["path"]
    if source.is_symlink():
        raise ValueError("Mini application checkpoint cannot borrow a linked host")
    # Compare the original Root and source bytes above; only the derived
    # runtime configuration may discard Main's projection preferences.
    config = OmniConfig(**{**raw, "device_resource_settings": mini_cpu_resource_settings(raw.get("device_resource_settings"))})
    require_mini_working_memory_selection(config.working_memory_mode, config.extended_working_memory,
        memory_offload_bytes=config.memory_offload_bytes, context_offload_bytes=config.working_attention_scratch_budget_bytes,
        device_resources=config.device_resource_settings, allow_primary_kv=_primary_kv_data,
        allow_model_spill=_primary_kv_data)
    occupied = require_mini_generation_context(config, descriptor, origin, metadata)
    return config, source, generation, occupied


def prepare_mini_application_restore(storage, metadata, *, runtime_config=None):
    from .mini_primary_kv_load_authority import adopt_selected_primary_kv, requests_primary_kv, require_primary_kv_request
    from .mini_build_training_spill_authority import mini_build_training_spill_config_allowed

    build_spill = mini_build_training_spill_config_allowed()
    saved_positive = requests_primary_kv(None, metadata["config"])
    primary_kv = not build_spill and (saved_positive or requests_primary_kv(runtime_config))
    if primary_kv:
        require_primary_kv_request(storage, runtime_config)
    config, source, _generation, occupied = _read_mini_application_selection(
        storage / "engine", metadata, _primary_kv_data=saved_positive or build_spill)
    if runtime_config is not None:
        from .mini_projection_preferences import mini_cpu_runtime_config
        from .runtime_load_config import apply_runtime_load_config

        if not isinstance(runtime_config, Mapping):
            raise ValueError("Reviewed Mini Load resource settings must be an object")
        if "workingMemorySlots" in runtime_config and runtime_config["workingMemorySlots"] != config.working_memory_slots:
            raise ValueError("Reviewed Mini Load cannot resize learned working memory")
        working = apply_runtime_load_config(replace(config, native_architecture=None), mini_cpu_runtime_config(runtime_config),
                                            minimum_context_tokens=occupied)
        config = replace(working, native_architecture=config.native_architecture)
    if primary_kv:
        adopt_selected_primary_kv(storage, metadata, config, runtime_config)
    if build_spill and not mini_build_training_spill_config_allowed(config):
        raise ValueError("Mini Build resume cannot inherit another geometry or an inference KV grant")
    return config, source
