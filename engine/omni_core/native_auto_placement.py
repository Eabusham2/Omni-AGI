"""Measured whole-brain placement candidate, not neural throughput evidence.

The pure chooser consumes DATA. The runtime collector uses only existing
selected CPU/MPS interfaces and real Main grants, before a constructor or at
an already quiescent boundary. It neither loads nor creates a second model.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import math
import re
import time

from .acceleration import acceleration_enabled


PROBE_PAYLOAD_BYTES = 64 * 1024
PROBE_RAM_BYTES = PROBE_PAYLOAD_BYTES * 8
PROBE_DEVICE_GROWTH_BYTES = 4 * 1024 * 1024
_CACHE = "_native_auto_placement_probe"
_CACHE_IDENTITY = "_native_memory_tiering_identity"
_ATTEMPTED_IDENTITIES = "_native_memory_tiering_attempted_identities"
_CHECKED_TOPOLOGY_REVISION = "_native_memory_tiering_checked_topology_revision"
_RETIRING = "_native_auto_placement_probe_retirements"


class NativeAutoProbeCleanupPending(RuntimeError):
    def __init__(self, policy, cause):
        self.retirement_owner, self.operation_error = policy, cause
        super().__init__("Native Auto copy probe retains its actual device-promise cleanup")


def _canonical(value):
    name = str(value).lower()
    return "cpu" if name == "cpu:0" else "mps" if name == "mps:0" else name


def projection_allocations(manager, topology):
    """A CPU-home CUDA upgrade cannot opt other interfaces into arithmetic."""
    resolve = getattr(manager, "effective_allocations", None)
    choices = (resolve(observed_topology=topology) if callable(resolve)
               else manager.settings.get("allocations", ()))
    targets = getattr(manager, "_cooperative_cuda_targets", None)
    if targets is None:
        return choices
    available = {row["id"] for row in topology["devices"] if row.get("backend") == "cuda"
                 and (row["id"], row.get("executionDevice"), row.get("memoryGroupId")) in targets}
    return [choice for choice in choices if choice["deviceId"] in available]


def _enable_granted_cuda(policy, torch_module):
    """Legacy desktop builds saved CPU as home even under RCC Auto.

    Keep the original checkpoint, RAM and spill settings. A measured CUDA
    projection is a candidate only for a current, Main-owned worker. Actual
    staging still rechecks the full grant and original numerical contract.
    """
    owner = getattr(policy, "_trusted_memory_actor", None)
    if (not owner or owner != policy.shared_resource_owner_id
            or not getattr(torch_module.version, "cuda", None)):
        return False
    policy._cooperative_cuda_probe_pending = True
    if not acceleration_enabled():
        return False
    try:
        grants = {(row["device_id"], row["execution_device"], row["memory_group_id"])
                  for row in policy.shared_ledger.process_device_grants(owner)
                  if row["ceiling"] > 0 and row["execution_device"].startswith("cuda:")}
        if not grants or not torch_module.cuda.is_available():
            return False
        from .device_resources import DeviceResourceManager, device_tensor_transport_supported
        manager = policy.device_resources
        if manager is None:
            # Missing desktop settings means the same default automatic GPU
            # selection used by Main, never a new grant or a stored preference.
            manager = DeviceResourceManager({"version": 1, "allocations": [], "allowStorageSpill": True,
                "autoIncreaseStorage": False, "storageDirectories": []}, policy=policy, torch_module=torch_module)
        topology = manager.topology()
        selected = {row["deviceId"] for row in manager.effective_allocations(observed_topology=topology)
                    if row["enabled"]}
        targets = grants.intersection((row["id"], row["executionDevice"], row["memoryGroupId"])
            for row in topology["devices"] if row["id"] in selected and row.get("backend") == "cuda"
            and device_tensor_transport_supported(row))
    except InterruptedError:
        raise
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False
    if not targets:
        return False
    manager._cooperative_cuda_targets = frozenset(targets)
    if policy.device_resources is None:
        manager._projection_only_settings = True
        policy.device_resources = manager
    policy._cooperative_cuda_probe_pending = False
    return True


def configure_projection_routing(brain, torch_module):
    """Apply once per owned policy, including cold Basic and merged Basic."""
    policy, config = brain.resource_policy, brain.config
    settings = config.device_resource_settings
    auto = _canonical(config.device) == "auto"
    basic = getattr(brain, "_cooperative_basic_owner", False)
    standard = getattr(brain, "_cooperative_standard_owner", False)
    ultra = getattr(brain, "_cooperative_ultra_owner", False)
    enabled = bool((basic or standard or ultra)
        and not ((settings or {}).get("regionalExecution") or {}).get("enabled")
        and ((auto and settings is not None) or
             ((auto or _canonical(config.device) == "cpu") and _enable_granted_cuda(policy, torch_module))))
    policy._cooperative_basic_projection_auto = basic and enabled
    policy._cooperative_projection_auto = standard and enabled
    policy._cooperative_ultra_projection_auto = ultra and enabled


def _rate(value, scope):
    if not isinstance(value, Mapping) or value.get("scope") != scope:
        return None
    rate = value.get("bytesPerSecond")
    return float(rate) if type(rate) in (int, float) and 0 < rate <= (1 << 53) - 1 and math.isfinite(rate) else None


def choose_measured_native_placement(topology, admitted_devices, *, current_device="cpu",
                                     requested_device="auto", basic=False, manual_regional=False,
                                     architecture="standard16"):
    """Pure bandwidth-proxy choice; unknown evidence never invents speed."""
    current, requested = _canonical(current_device), _canonical(requested_device)
    result = {"format": "omni-measured-native-auto-placement", "version": 1,
        "requestedDevice": requested, "targetDevice": current, "reason": "measurement-unavailable",
        "basis": "local-copy-plus-bidirectional-ram-transfer-bandwidth-proxy",
        "neuralThroughputMeasured": False, "qualityMeasured": False,
        "weightOrContextShapeChanged": False, "alternateModelLoaded": False, "rankings": []}
    if requested != "auto":
        return {**result, "targetDevice": requested, "reason": "explicit-device-preserved"}
    if basic:
        architecture = "basic3"
    if manual_regional:
        return {**result, "reason": "manual-regional-selection-preserved"}
    if not isinstance(topology, Mapping):
        return result
    devices, links = topology.get("devices"), topology.get("links")
    if type(devices) is not list or type(links) is not list:
        return result
    admitted = set(admitted_devices) if isinstance(admitted_devices, (tuple, list, set, frozenset)) else set()
    ram = next((row for row in devices if isinstance(row, Mapping) and row.get("kind") == "ram"
                and _canonical(row.get("executionDevice")) == "cpu"), None)
    if ram is None:
        return result
    rates = {(row.get("from"), row.get("to")): _rate(row.get("measurement"), "device-transfer")
             for row in links if isinstance(row, Mapping)}
    rankings = []
    for row in devices:
        if not isinstance(row, Mapping) or row.get("nativeComputeSupported") is not True:
            continue
        target = _canonical(row.get("executionDevice"))
        # A numeric NPU receipt and copy bandwidth do not prove that the
        # actual projection wins with uploads and readback. Keep NPU in the
        # per-operation measured selector, not this automatic home proxy.
        optional_native = (row.get("backend") in {"tpu", "lpu", "xpu"}
            and re.fullmatch(re.escape(row["backend"]) + r":[0-9]+", target) is not None
            and architecture in row.get("nativeComputeArchitectures", ()))
        if basic and target != "cpu" and not optional_native:
            continue  # Basic optional projections never imply Metal/CUDA activity migration.
        if target not in admitted or target not in {"cpu", "mps"} and not optional_native:
            continue  # A storage interface or CUDA fallback is not native math.
        local = _rate(row.get("measurement"), "memory-copy")
        if local is None:
            continue
        effective = local
        if target != "cpu":
            upload = rates.get((ram.get("id"), row.get("id")))
            download = rates.get((row.get("id"), ram.get("id")))
            if upload is None or download is None:
                continue
            effective = 1.0 / (1.0 / local + 1.0 / upload + 1.0 / download)
        rankings.append({"deviceId": str(row.get("id")), "executionDevice": target,
            "effectiveCopyBytesPerSecond": effective})
    rankings.sort(key=lambda row: (-row["effectiveCopyBytesPerSecond"],
                                  row["executionDevice"] != current, row["deviceId"]))
    result["rankings"] = rankings
    # Without a measured incumbent there is no measured comparative win.
    if not rankings or not any(row["executionDevice"] == current for row in rankings):
        return {**result, "reason": "no-measured-incumbent-comparison"}
    return {**result, "targetDevice": rankings[0]["executionDevice"],
        "reason": "fastest-compatible-measured-copy-proxy"}


def retire_native_auto_placement_probe(policy):
    """Retain the actual tiny promise until its own release succeeds."""
    pending = policy.__dict__.get(_RETIRING)
    while pending:
        try: pending[0].release()
        except BaseException as error: raise NativeAutoProbeCleanupPending(policy, error) from error
        pending.pop(0)


def _minimum_device_bytes(config):
    descriptor = getattr(config, "native_architecture", None)
    inventory = descriptor.get("inventory") if isinstance(descriptor, Mapping) else None
    if not isinstance(inventory, Mapping):
        return None
    if descriptor.get("formatVersion") == 4:
        parent = inventory.get("parentActualInventory")
        if not isinstance(parent, Mapping): return None
        values = [inventory.get("minimumPackedTileBytes"), inventory.get("minimumPackedTileScratchBytes"),
            parent.get("fixedActivityBytes"), parent.get("recurrentControlAndTraceBytes"), parent.get("learnedCellControlBytes")]
        if (any(type(value) is not int or not 0 <= value <= (1 << 53) - 1 for value in values)
                or not any(values) or sum(values) > (1 << 53) - 1): return None
        return max(PROBE_RAM_BYTES, sum(values))
    fields = (("minimumPackedTileBytes", "minimumPackedTileScratchBytes", "minimumCorticalCursorBytes",
               "learnedCellControlBytes", "freshRouterActivityBytes")
              if getattr(config, "hardware_tier", None) == "ultra-workstation" else
              ("maximumProjectionBytes", "staticNonweightTensorBytes"))
    values = [inventory.get(name) for name in fields]
    if (any(type(value) is not int or not 0 <= value <= (1 << 53) - 1 for value in values)
            or not any(values) or sum(values) > (1 << 53) - 1): return None
    return max(PROBE_RAM_BYTES, sum(values))


def _admitted(policy, topology, minimum, *, native_minimum=False):
    """Current selections/real Main grants only. This does not create grants."""
    manager = policy.device_resources
    status = policy.status(fresh_memory_sample=True)
    budgets = {row["deviceId"]: row for row in manager.budgets(status, observed_topology=topology)}
    admitted = []
    for device in topology["devices"]:
        name = _canonical(device.get("executionDevice"))
        budget = budgets.get(device.get("id"))
        storage_only = (device.get("unifiedMemory") is False and
            (name.startswith("cuda:") and name[5:].isdigit() and device.get("backend") == "cuda" and device.get("kind") == "gpu"
             or device.get("tensorStorageSupported") is True and device.get("backend") in {"xpu", "npu", "tpu", "lpu"}
                and re.fullmatch(re.escape(device["backend"]) + r":[0-9]+", name) is not None))
        if ((name not in {"cpu", "mps"} and not storage_only)
                or not storage_only and device.get("nativeComputeSupported") is not True
                or not budget or budget.get("enabled") is not True):
            continue
        if name == "cpu":
            if status.get("ramAdmissionVerified") is True and not status.get("memoryPressure"):
                admitted.append(name)
            continue
        try:
            grant = policy.shared_ledger.device_grant(policy.shared_resource_owner_id, name)
            actual = manager.device_budget(name, status, fresh=True)
            if (grant["device_id"] == device["id"] and grant["memory_group_id"] == device["memoryGroupId"]
                    and actual.get("enabled") is True and actual.get("capacityMeasured") is True
                    and (storage_only or actual.get("nativeComputeSupported") is True)
                    and min(int(grant["ceiling"]), actual["remainingBytes"]) >= (PROBE_RAM_BYTES if storage_only and not native_minimum else minimum)):
                admitted.append(name)
        except (RuntimeError, ValueError, OSError, AttributeError, TypeError):
            continue  # Unavailable/unauthorized is not a slower fake device.
    return admitted, status


def _probe(policy, topology, admitted, status, torch_module, cancelled):
    """Use the existing copy probe only after filtering and atomic admission."""
    from .device_topology import _measure
    selected = copy.deepcopy({**topology, "devices": [row for row in topology["devices"]
        if _canonical(row.get("executionDevice")) in admitted], "warnings": []})
    selected_ids = {row["id"] for row in selected["devices"]}
    host_ids = {row["id"] for row in selected["devices"] if _canonical(row.get("executionDevice")) == "cpu"}
    selected["links"] = [row for row in selected["links"]
        if row.get("from") in selected_ids and row.get("to") in selected_ids
        and (row.get("from") in host_ids or row.get("to") in host_ids)]
    pending = policy.__dict__.setdefault(_RETIRING, [])
    try:
        for name in admitted:
            if name == "cpu": continue
            def observe(_grant, name=name):
                return policy.device_resources.device_budget(name, status, fresh=True)
            if name == "mps":
                # Unified accelerator slabs consume the SAME real host grant.
                # This escrow is separate from _measure's CPU-copy window.
                host_growth = policy.reserve_ram(PROBE_DEVICE_GROWTH_BYTES, "native Auto unified allocator growth")
                pending.append(host_growth)
            def apply_limit(grant, maximum_process_bytes, name=name):
                if name.split(":", 1)[0] in {"xpu", "npu", "tpu", "lpu"}:
                    # Optional SDKs without a fraction setter keep measured
                    # cooperative admission; never invent an allocator API.
                    from .accelerator_storage import optional_allocator_limit
                    capacity = next(row["totalBytes"] for row in selected["devices"]
                        if _canonical(row.get("executionDevice")) == name)
                    if (type(capacity) is not int or capacity < 1 or maximum_process_bytes <= 0
                            or maximum_process_bytes > min(grant.get("process_allocator_ceiling", grant["ceiling"]), capacity)):
                        raise RuntimeError("optional Auto probe lacks its actual allocator grant envelope")
                    return optional_allocator_limit(torch_module, name, maximum_process_bytes / capacity)
                recommended = (torch_module.mps.recommended_max_memory() if name == "mps" else
                    next(row["totalBytes"] for row in selected["devices"] if _canonical(row.get("executionDevice")) == name))
                if (type(recommended) is not int or recommended < 1 or maximum_process_bytes <= 0
                        or maximum_process_bytes > min(grant["ceiling"], recommended)):
                    raise RuntimeError("Native Auto probe lacks a bounded allocator envelope")
                if name == "mps":
                    torch_module.mps.set_per_process_memory_fraction(maximum_process_bytes / recommended)
                else:
                    torch_module.cuda.set_per_process_memory_fraction(maximum_process_bytes / recommended, name)
            lease = policy.shared_ledger.reserve_device_allocation(policy.shared_resource_owner_id, name,
                PROBE_PAYLOAD_BYTES * 2, observe=observe, apply_limit=apply_limit,
                maximum_growth_bytes=PROBE_DEVICE_GROWTH_BYTES, byte_storage=name != "mps")
            # Retire/sample the GPU promise before releasing the RAM escrow
            # that covers its unified allocator growth.
            pending.insert(0, lease)
            # Release samples the actual allocator after all probe tensors
            # retire; cached physical allocations are not erased from usage.
            lease.observer = lambda name=name: policy.device_resources.device_budget(name, status, fresh=True)
        _measure(selected, torch_module, policy, PROBE_RAM_BYTES, cancelled, time.perf_counter_ns)
        return selected
    finally:
        retire_native_auto_placement_probe(policy)
        # Later real work installs its own freshly selected/owned limit; this
        # restoration never creates a device grant or clears a failed lease.
        for name in admitted:
            if name != "cpu":
                try: policy.device_resources.apply_allocator_limit(name, status, fresh=True)
                except (RuntimeError, ValueError, OSError, AttributeError, TypeError): pass


def measure_selected_memory_tiers(policy, *, minimum=PROBE_RAM_BYTES, torch_module=None, cancelled=None):
    """One admitted bounded memory calibration per policy, for explicit too.

    CUDA participation authorizes byte storage/copies only, not native packed
    arithmetic or whole-brain placement. Unknown/ungranted tiers stay unknown.
    """
    manager = getattr(policy, "device_resources", None)
    if manager is None:
        return {"devices": [], "links": []}
    retire_native_auto_placement_probe(policy)
    if not acceleration_enabled():
        # Keep physical discovery, configured pools, and cached telemetry.
        # Off never allocates or times an optional copy probe.
        return manager.topology()
    cached = policy.__dict__.get(_CACHE)
    identity = policy.__dict__.get(_CACHE_IDENTITY)
    if cached is not None and identity is None:
        # A discovery/admission exception occurred before an identity could
        # be established. Reconfiguration creates a new policy; token work
        # must not create a retry storm against that failed provider.
        return manager.topology()
    if cached is None:
        policy.__dict__[_CACHE] = {"devices": [], "links": []}
    # Reuse the manager's existing one-second discovery cache. Generation/
    # training maintenance must not turn calibration into per-token sensors.
    topology = manager.topology()
    revision = getattr(manager, "_topology_revision", None)
    if revision is not None and policy.__dict__.get(_CHECKED_TOPOLOGY_REVISION) == revision:
        return topology
    if revision is not None:
        policy.__dict__[_CHECKED_TOPOLOGY_REVISION] = revision
    admitted, status = _admitted(policy, topology, minimum)
    current_identity = tuple(sorted(tuple(str(row.get(key)) for key in
        ("id", "kind", "backend", "executionDevice", "memoryGroupId", "unifiedMemory", "totalBytes"))
        for row in topology["devices"] if _canonical(row.get("executionDevice")) in admitted))
    attempted = policy.__dict__.setdefault(_ATTEMPTED_IDENTITIES, set())
    policy.__dict__[_CACHE_IDENTITY] = current_identity
    if cached is None or any(row not in attempted for row in current_identity):
        # A newly granted/re-enabled/physically changed tier gets one bounded
        # attempt. Transient free byte fluctuations alone are not cache keys.
        attempted.update(current_identity)
        if "cpu" in admitted and len(admitted) > 1:
            if torch_module is None:
                import torch as torch_module
            cached = _probe(policy, topology, admitted, status, torch_module, cancelled or (lambda: False))
            policy.__dict__[_CACHE] = cached
            record = getattr(manager, "record_performance_measurements", None)
            if callable(record):
                record(cached)
    return manager.topology()


def measured_context_topology(policy, *, torch_module=None, cancelled=None):
    """Optional calibration cannot make an otherwise valid setup unavailable."""
    try:
        return measure_selected_memory_tiers(policy, torch_module=torch_module, cancelled=cancelled)
    except InterruptedError:
        raise
    except (RuntimeError, ValueError, OSError, AttributeError, TypeError, MemoryError) as error:
        if isinstance(error, NativeAutoProbeCleanupPending):
            raise  # Its real retained allocation promise still needs custody.
        return policy.device_resources.topology()


def select_native_auto_placement(config, policy, *, current_device="cpu", basic=False,
                                  manual_regional=False, torch_module=None, cancelled=None):
    """Actual constructor/quiescent consumer; no model execution or conversion."""
    requested = getattr(config, "device", "auto")
    settings = getattr(policy, "device_resources", None)
    if getattr(settings, "_projection_only_settings", False):
        settings = None  # Implicit CUDA grants cannot move the model home.
    if _canonical(requested) == "auto" and not manual_regional and not acceleration_enabled():
        retire_native_auto_placement_probe(policy)
        result = choose_measured_native_placement(None, (), current_device=current_device, requested_device=requested, basic=basic)
        return {**result, "reason": "acceleration-off-current-device-retained"}
    if (basic and _canonical(requested) == "auto" and not manual_regional and settings is not None
            and isinstance(getattr(config, "native_architecture", None), Mapping)):
        from .basic_optional_execution import select_basic_projection_placement
        return select_basic_projection_placement(config, policy, current_device=current_device,
            torch_module=torch_module, cancelled=cancelled)
    if _canonical(requested) != "auto" or basic or manual_regional or settings is None:
        return choose_measured_native_placement(None, (), current_device=current_device,
            requested_device=requested, basic=basic, manual_regional=manual_regional)
    minimum = _minimum_device_bytes(config)
    if minimum is None:
        result = choose_measured_native_placement(None, (), current_device=current_device, requested_device=requested)
        return {**result, "reason": "native-device-working-set-unknown"}
    try:
        retire_native_auto_placement_probe(policy)
        architecture = "ultra26" if getattr(config, "hardware_tier", None) == "ultra-workstation" else "standard16"
        cached = policy.__dict__.get(_CACHE)
        if cached is None or _CACHE_IDENTITY in policy.__dict__:
            # Retain the original failed-discovery retry boundary as well as
            # the existing admitted, cached copy-rate observations.
            cached = measure_selected_memory_tiers(policy, minimum=minimum,
                torch_module=torch_module, cancelled=cancelled)
        optional = any(row.get("backend") in {"npu", "tpu", "lpu", "xpu"}
            for row in cached.get("devices", []) if isinstance(row, Mapping))
        if architecture in {"standard16", "ultra26"}:
            # Qualify only enabled, genuinely admitted optional interfaces.
            # Discovery itself remains read-only; Basic never enters this path.
            current_topology = cached
            qualification_key = "_optional_" + architecture + "_native_qualification_identities"
            if optional:
                from .optional_native_execution import require_standard_native_target, require_ultra_native_target
                qualify_target = require_standard_native_target if architecture == "standard16" else require_ultra_native_target
                candidates, _host = _admitted(policy, current_topology, minimum)
                attempted = policy.__dict__.setdefault(qualification_key, set())
                for candidate in candidates:
                    if not re.fullmatch(r"(?:npu|tpu|lpu|xpu):[0-9]+", candidate):
                        continue
                    row = next(item for item in current_topology["devices"]
                        if _canonical(item.get("executionDevice")) == candidate)
                    grant = policy.shared_ledger.device_grant(policy.shared_resource_owner_id, candidate)
                    identity = (id(settings), tuple(str(row.get(key)) for key in
                        ("id", "kind", "backend", "executionDevice", "memoryGroupId", "unifiedMemory", "totalBytes")),
                        tuple(sorted(grant.items())))
                    if identity in attempted:
                        continue
                    try: qualify_target(policy, candidate, cancelled=cancelled)
                    except InterruptedError:
                        raise
                    except (RuntimeError, ValueError, OSError, TypeError) as error:
                        if getattr(error, "retirement_owner", None) is not None:
                            raise
                    # Fresh free-space telemetry is not a new SDK contract.
                    # A new physical identity/capacity or Main grant may retry;
                    # user cancellation and retained cleanup never become a
                    # failed-qualification cache entry.
                    attempted.add(identity)
                cached = settings.topology()
        admitted, _status = (_admitted(policy, cached, minimum, native_minimum=True) if optional
            else _admitted(policy, cached, minimum))
        return choose_measured_native_placement(cached, admitted, current_device=current_device,
            requested_device=requested, architecture=architecture)
    except InterruptedError:
        raise  # Cancellation is not missing optional performance evidence.
    except (RuntimeError, ValueError, OSError, AttributeError, TypeError, MemoryError) as error:
        if isinstance(error, NativeAutoProbeCleanupPending) or getattr(error, "retirement_owner", None) is not None: raise
        result = choose_measured_native_placement(None, (), current_device=current_device, requested_device=requested)
        return {**result, "reason": "measurement-or-admission-unavailable", "detail": type(error).__name__}
