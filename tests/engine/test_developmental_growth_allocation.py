"""Pure allocation DATA and extracted admission boundaries; no brain/models.

The class below contains only the two real policy methods. Its policy is
inert accounting data, not neural state, a source owner or a runtime fixture.
"""
import ast
import copy
import importlib.util
import os
from collections.abc import Mapping
from pathlib import Path
import sys
import types
import unittest


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "omni_developmental_allocation_data_checks"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "engine" / "omni_core")]
sys.modules[PACKAGE] = package
spec = importlib.util.spec_from_file_location(PACKAGE + ".developmental_growth_allocation",
    ROOT / "engine" / "omni_core" / "developmental_growth_allocation.py")
DATA = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = DATA
spec.loader.exec_module(DATA)


class DataPause(RuntimeError):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


class DataRpcFault(RuntimeError):
    def __init__(self, code, message, data):
        super().__init__(message)
        self.code, self.data = code, data


class DataDeviceError(RuntimeError):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


# Only the exception dependency is inert in the projected-device DATA checks.
# No hardware manager, Tensor owner, source authority or brain is constructed.
device_errors = types.ModuleType(PACKAGE + ".device_resources")
device_errors.DeviceResourceAdmissionError = DataDeviceError
sys.modules[device_errors.__name__] = device_errors


tree = ast.parse((ROOT / "engine" / "omni_core" / "brain.py").read_text())
brain_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
methods = [copy.deepcopy(node) for node in brain_class.body if isinstance(node, ast.FunctionDef)
    and node.name in {"_check_developmental_allocation", "_allow_substrate_growth"}]
namespace = {"__name__": PACKAGE + ".admission", "__package__": PACKAGE,
    "Mapping": Mapping, "NeuralStateResourcePause": DataPause, "_iso_now": lambda: "data-only-time"}
extracted = ast.Module(body=[ast.ClassDef(name="Admission", bases=[], keywords=[], body=methods,
    decorator_list=[])], type_ignores=[])
exec(compile(ast.fix_missing_locations(extracted), "extracted-growth-admission", "exec"), namespace)
Admission = namespace["Admission"]


def status(used=500, budget=1000, *, storage_used=0, pool=1000):
    return {"ramAdmissionVerified": True, "systemRamBudgetBytes": budget,
        "projectedProcessMemoryBytes": used, "globalRamCeilingBytes": budget,
        "projectedGlobalMemoryBytes": used, "memoryPressure": False, "diskPressure": False,
        "estimatedRamBytes": 0, "estimatedWriteBytes": 0, "sharedQuota": {"largestConfiguredPoolBytes": pool,
            "physicalSpillUsageBytes": storage_used, "pendingSpillBytes": 0}}


class Policy:
    def __init__(self, value): self.value, self.calls = value, 0
    def status(self, **options):
        self.calls += 1
        value = copy.deepcopy(self.value)
        value["estimatedWriteBytes"] = options.get("estimated_write_bytes", 0)
        value["estimatedRamBytes"] = options.get("estimated_ram_bytes", 0)
        for key in ("projectedProcessMemoryBytes", "projectedGlobalMemoryBytes"):
            if type(value.get(key)) is int:
                value[key] += options.get("estimated_ram_bytes", 0)
        return value


def admission(value, version=None):
    result = Admission()
    descriptor = None if version is None else {"formatVersion": version}
    result.config = types.SimpleNamespace(native_architecture=descriptor)
    result.resource_policy = Policy(value)
    result.growth_pause = result.resource_pause = None
    result._resource_readings = lambda: result.resource_policy.status()
    result._maintain_neural_state_resources = lambda: None
    return result


class DevelopmentalAllocationDataTests(unittest.TestCase):
    def test_ten_percent_margin_is_selected_grant_not_os_free_or_swap(self):
        before = status(used=899)
        before.update(availableMemoryBytes=1 << 50, swapFreeBytes=1 << 50)
        original = copy.deepcopy(before)
        self.assertIsNone(DATA.developmental_allocation_lock(before))
        self.assertEqual(before, original)
        before["projectedProcessMemoryBytes"] = 900
        lock = DATA.developmental_allocation_lock(before)
        self.assertFalse(lock["allocationIncreaseRequired"])
        self.assertTrue(lock["headroomRecoveryAllowed"])
        self.assertEqual(lock["headroomPercent"], 10)
        self.assertEqual(lock["lockThresholdPercent"], 90)
        self.assertEqual(lock["allocationResources"]["ram"]["recommendedBudgetBytes"], 1001)

    def test_projected_storage_counts_pending_and_next_write_without_fixed_gb_reserve(self):
        value = status(storage_used=800)
        value["sharedQuota"]["pendingSpillBytes"] = 50
        value["estimatedWriteBytes"] = 50
        lock = DATA.developmental_allocation_lock(value)
        self.assertEqual(lock["allocationResources"]["storage"]["projectedUsageBytes"], 900)
        self.assertNotIn("ram", lock["allocationResources"])

    def test_verified_freed_headroom_clears_but_missing_measurement_does_not(self):
        locked = DATA.developmental_allocation_lock(status(used=900))
        self.assertIsNone(DATA.developmental_allocation_lock(status(used=10), locked))
        missing = status(used=10, budget=2000)
        missing["ramAdmissionVerified"] = False
        self.assertIsNotNone(DATA.developmental_allocation_lock(missing, locked))
        self.assertIsNone(DATA.developmental_allocation_lock(status(used=900, budget=2000), locked))

    def test_every_deficient_resource_must_fit_after_freeing_or_increasing(self):
        locked = DATA.developmental_allocation_lock(status(used=900, storage_used=900))
        self.assertIsNotNone(DATA.developmental_allocation_lock(status(used=900, budget=2000, storage_used=900), locked))
        self.assertIsNone(DATA.developmental_allocation_lock(status(used=900, budget=2000, storage_used=900, pool=2000), locked))
        self.assertIsNone(DATA.developmental_allocation_lock(status(used=100, storage_used=100), locked))

    def test_basic_is_exempt_and_unknown_readings_are_not_invented(self):
        for version in (6, 7):
            owner = admission(status(used=999), version)
            self.assertIsNone(owner._check_developmental_allocation(operation="data-check"))
            self.assertEqual(owner.resource_policy.calls, 0)
        self.assertIsNone(DATA.developmental_allocation_lock({"ramAdmissionVerified": False}))

    def test_actual_boundary_raises_before_work_and_review_clears_without_neural_execution(self):
        owner = admission(status(used=900))
        marker, cursor = object(), {"record": 7}
        owner.learned_state, owner.source_cursor = marker, cursor
        with self.assertRaises(DataPause) as stopped:
            owner._check_developmental_allocation(operation="chat")
        self.assertTrue(stopped.exception.status["rccAllocationLocked"])
        self.assertTrue(owner.growth_pause["rccAllocationLocked"])
        owner.resource_policy.value = status(used=10)
        owner._check_developmental_allocation(operation="status", raise_pause=False)
        self.assertIsNone(owner.growth_pause)
        owner.resource_policy.value = status(used=900)
        with self.assertRaises(DataPause):
            owner._check_developmental_allocation(operation="chat")
        owner.resource_policy.value = status(used=900, budget=2000)
        owner._check_developmental_allocation(operation="allocation-review", raise_pause=False)
        self.assertIsNone(owner.growth_pause)
        self.assertIsNone(owner.resource_pause)
        self.assertIs(owner.learned_state, marker)
        self.assertIs(owner.source_cursor, cursor)

    def test_active_watchdog_sample_does_not_trigger_an_extra_policy_probe(self):
        owner = admission(status())
        owner._check_developmental_allocation(operation="token-boundary", resource_status=status())
        self.assertEqual(owner.resource_policy.calls, 0)

    def test_idle_review_keeps_the_held_growth_projection_until_increase_is_sufficient(self):
        owner = admission(status(used=700, pool=10000))
        with self.assertRaises(DataPause):
            owner._allow_substrate_growth(500)
        owner.resource_policy.value = status(used=700, budget=1100, pool=10000)
        owner._check_developmental_allocation(operation="allocation-review", raise_pause=False)
        self.assertTrue(owner.growth_pause["rccAllocationLocked"])
        self.assertEqual(owner.growth_pause["allocationResources"]["ram"]["projectedUsageBytes"], 1200)
        owner.resource_policy.value = status(used=700, budget=2000, pool=10000)
        owner._check_developmental_allocation(operation="allocation-review", raise_pause=False)
        self.assertIsNone(owner.growth_pause)

    def test_actual_growth_boundary_uses_projection_and_basic_refusal_is_unchanged(self):
        owner = admission(status(used=700))
        with self.assertRaises(DataPause):
            owner._allow_substrate_growth(200)
        pressure = status(used=0)
        pressure.update(ramAdmissionVerified=False, memoryPressure=True)
        basic = admission(pressure, 6)
        self.assertFalse(basic._allow_substrate_growth(1))
        standard = admission(pressure)
        with self.assertRaises(DataPause) as stopped:
            standard._allow_substrate_growth(1)
        self.assertEqual(stopped.exception.status["mode"], "developmental-growth-resource-pause")

    def test_growth_callback_defers_maintenance_but_keeps_resource_refusal(self):
        pressure = status(used=100, pool=10000)
        pressure["memoryPressure"] = True
        owner = admission(pressure)
        owner.memory = types.SimpleNamespace(_admitting=True)
        maintenance = []
        owner._maintain_neural_state_resources = lambda: maintenance.append(True)
        with self.assertRaises(DataPause) as stopped:
            owner._allow_substrate_growth(37)
        self.assertEqual(maintenance, [])
        self.assertTrue(owner.memory._admitting)
        self.assertEqual(stopped.exception.status["estimatedGrowthBytes"], 37)
        self.assertEqual(stopped.exception.status["estimatedRamBytes"], 37)
        self.assertEqual(stopped.exception.status["estimatedWriteBytes"], 74)
        self.assertTrue(stopped.exception.status["memoryPressure"])

    def test_growth_callback_resamples_transient_pressure_without_source_traversal(self):
        pressure = status(used=100, pool=10000)
        pressure["memoryPressure"] = True
        owner = admission(pressure)
        owner.memory = types.SimpleNamespace(_admitting=True)
        maintenance = []
        owner._maintain_neural_state_resources = lambda: maintenance.append(True)

        def readings():
            owner.resource_policy.value["memoryPressure"] = False
            return owner.resource_policy.status()

        owner._resource_readings = readings
        self.assertTrue(owner._allow_substrate_growth(37))
        self.assertEqual(maintenance, [])
        self.assertTrue(owner.memory._admitting)
        self.assertIsNone(owner.growth_pause)

    def test_growth_outside_admission_still_reclaims_before_resampling(self):
        pressure = status(used=100, pool=10000)
        pressure["memoryPressure"] = True
        owner = admission(pressure)
        owner.memory = types.SimpleNamespace(_admitting=False)
        maintenance = []

        def reclaim():
            maintenance.append(True)
            owner.resource_policy.value["memoryPressure"] = False

        owner._maintain_neural_state_resources = reclaim
        self.assertTrue(owner._allow_substrate_growth(37))
        self.assertEqual(maintenance, [True])
        self.assertIsNone(owner.growth_pause)

    def test_actual_worker_dispatch_handler_preserves_lock_and_resource_payload(self):
        worker_tree = ast.parse((ROOT / "engine" / "worker.py").read_text())
        worker = next(node for node in worker_tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        dispatch = next(node for node in worker.body if isinstance(node, ast.FunctionDef)
            and any(isinstance(child, ast.FunctionDef) and child.name == "execute_request" for child in node.body))
        handler = next(copy.deepcopy(child) for child in ast.walk(dispatch) if isinstance(child, ast.ExceptHandler)
            and isinstance(child.type, ast.Name) and child.type.id == "NeuralStateResourcePause"
            and any(isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "RpcFault"
                for call in ast.walk(child)))
        function = ast.parse("def dispatch_pause(self, params, method, error):\n    pass\n").body[0]
        function.body = [ast.Try(body=[ast.Raise(exc=ast.Name(id="error", ctx=ast.Load()), cause=None)],
            handlers=[handler], orelse=[], finalbody=[])]
        environment = {"NeuralStateResourcePause": DataPause, "RpcFault": DataRpcFault}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
            "extracted-worker-pause-handler", "exec"), environment)
        value = status(used=900)
        value.update(DATA.developmental_allocation_lock(value))
        owner = admission(status())
        with self.assertRaises(DataRpcFault) as stopped:
            environment["dispatch_pause"](types.SimpleNamespace(brains={"data": owner}),
                {"brainId": "data"}, "chat", DataPause("Increase RCC", value))
        self.assertEqual(stopped.exception.code, -32020)
        self.assertEqual(stopped.exception.data["resourcePause"], value)
        self.assertTrue(owner.growth_pause["rccAllocationLocked"])

    def legacy_lock(self, used=850, storage_used=None):
        resources = {"ram": {"selectedBudgetBytes": 1000, "projectedUsageBytes": used,
            "recommendedBudgetBytes": used * 5 // 4 + 1}}
        if storage_used is not None:
            resources["storage"] = {"selectedBudgetBytes": 1000, "projectedUsageBytes": storage_used,
                "recommendedBudgetBytes": storage_used * 5 // 4 + 1}
        return {"rccAllocationLocked": True, "headroomPercent": 20, "allocationResources": resources}

    def test_legacy_eighty_percent_lock_clears_when_original_work_fits_ninety(self):
        self.assertIsNone(DATA.developmental_allocation_lock(status(used=500), self.legacy_lock()))

    def test_legacy_lock_uses_original_projection_not_idle_usage(self):
        locked = DATA.developmental_allocation_lock(status(used=100), self.legacy_lock(950))
        self.assertEqual(locked["allocationResources"]["ram"]["projectedUsageBytes"], 950)
        self.assertEqual(locked["allocationResources"]["ram"]["recommendedBudgetBytes"], 1056)
        self.assertEqual(locked["allocationResources"]["ram"]["lockThresholdPercent"], 90)
        self.assertIsNotNone(DATA.developmental_allocation_lock(status(used=100), locked))
        self.assertIsNone(DATA.developmental_allocation_lock(status(used=100, budget=1100), locked))

    def test_legacy_review_does_not_remove_a_new_current_ninety_percent_lock(self):
        locked = DATA.developmental_allocation_lock(status(used=900), self.legacy_lock())
        self.assertEqual(locked["allocationResources"]["ram"]["projectedUsageBytes"], 900)
        self.assertIsNotNone(DATA.developmental_allocation_lock(status(used=100), locked))

    def test_legacy_review_waits_for_measurement_without_losing_its_threshold(self):
        missing = status(used=100)
        missing["ramAdmissionVerified"] = False
        locked = DATA.developmental_allocation_lock(missing, self.legacy_lock())
        self.assertEqual(locked["allocationResources"]["ram"]["lockThresholdPercent"], 80)
        self.assertIsNone(DATA.developmental_allocation_lock(status(used=100), locked))

    def test_legacy_migration_is_independent_for_each_held_grant(self):
        locked = DATA.developmental_allocation_lock(status(used=100, storage_used=100), self.legacy_lock(850, 950))
        self.assertNotIn("ram", locked["allocationResources"])
        self.assertIn("storage", locked["allocationResources"])
        self.assertIsNotNone(DATA.developmental_allocation_lock(status(used=100, storage_used=100), locked))
        self.assertIsNone(DATA.developmental_allocation_lock(status(used=100, storage_used=100, pool=1100), locked))

    def test_freed_agent_capacity_keeps_exact_pending_growth_delta(self):
        owner = admission(status(used=700, pool=10000))
        with self.assertRaises(DataPause):
            owner._allow_substrate_growth(500)
        self.assertEqual(owner.growth_pause["allocationResources"]["ram"]["pendingOperationBytes"], 500)
        owner.resource_policy.value = status(used=450, pool=10000)
        owner._check_developmental_allocation(operation="status", raise_pause=False)
        self.assertTrue(owner.growth_pause["rccAllocationLocked"])
        self.assertEqual(owner.growth_pause["allocationResources"]["ram"]["projectedUsageBytes"], 950)
        owner.resource_policy.value = status(used=300, pool=10000)
        owner._check_developmental_allocation(operation="status", raise_pause=False)
        self.assertIsNone(owner.growth_pause)

    def test_current_explicit_pending_projection_is_not_counted_twice(self):
        initial = status(used=1000)
        initial["estimatedRamBytes"] = 200
        locked = DATA.developmental_allocation_lock(initial)
        current = status(used=850)
        current["estimatedRamBytes"] = 200
        self.assertIsNone(DATA.developmental_allocation_lock(current, locked))

    def test_v2_matching_snapshot_recovers_delta_but_unknown_peak_stays_conservative(self):
        old = self.legacy_lock(950)
        old.update(headroomPercent=10, lockThresholdPercent=90, lockPolicyVersion=2)
        original = status(used=950)
        original["estimatedRamBytes"] = 200
        self.assertIsNotNone(DATA.developmental_allocation_lock(status(used=100), old))
        old["readings"] = original
        self.assertIsNone(DATA.developmental_allocation_lock(status(used=100), old))

    def gpu_row(self, name="gpu0", used=900, budget=1000, pending=0, shared=False):
        return {"deviceId": name, "executionDevice": "mps" if shared else "cuda:0",
            "memoryGroupId": "ram:system" if shared else name + "-vram", "enabled": True,
            "capacityMeasured": True, "deviceGrantVerified": True, "ownerUsageVerified": True,
            "selectedBudgetBytes": budget, "projectedUsageBytes": used + pending,
            "requestedBytes": pending, "sharedWithRam": shared}

    def test_individual_gpus_use_their_own_grants_and_pending_allocations(self):
        value = status(used=100)
        value["deviceAllocationReadings"] = [self.gpu_row(used=800, pending=100), self.gpu_row("gpu1", used=400, budget=2000)]
        locked = DATA.developmental_allocation_lock(value)
        self.assertEqual(set(locked["allocationResources"]), {"gpu:gpu0"})
        self.assertEqual(locked["allocationResources"]["gpu:gpu0"]["pendingOperationBytes"], 100)
        value["deviceAllocationReadings"][0] = self.gpu_row(used=700)
        self.assertIsNone(DATA.developmental_allocation_lock(value, locked))

    def test_unified_gpu_is_a_limit_constraint_not_additional_ram_usage(self):
        value = status(used=500)
        value["deviceAllocationReadings"] = [self.gpu_row(used=500, shared=True)]
        self.assertIsNone(DATA.developmental_allocation_lock(value))
        value["deviceAllocationReadings"] = [self.gpu_row(used=450, budget=500, shared=True)]
        locked = DATA.developmental_allocation_lock(value)
        self.assertEqual(set(locked["allocationResources"]), {"gpu:gpu0"})
        self.assertEqual(value["projectedProcessMemoryBytes"], 500)

    def test_unowned_device_samples_never_invent_zero_usage_or_unlock_a_held_gpu(self):
        value = status(used=100)
        value["deviceAllocationReadings"] = [self.gpu_row()]
        locked = DATA.developmental_allocation_lock(value)
        value["deviceAllocationReadings"][0]["ownerUsageVerified"] = False
        self.assertIsNone(DATA.developmental_allocation_lock(value))
        self.assertIsNotNone(DATA.developmental_allocation_lock(value, locked))

    def device_admission_data(self, *, auto=False, maximum=2000):
        observation = {"deviceId": "gpu0", "executionDevice": "cuda:0", "memoryGroupId": "gpu0-vram",
            "enabled": True, "backend": "cuda", "nativeComputeSupported": True, "sharedWithRam": False,
            "capacityMeasured": True, "allocatorMeasurementVerified": True, "allocatorSampleAgeSeconds": 0.,
            "allocatorAllocatedBytes": 800, "ceilingBytes": 1000, "remainingBytes": 200}
        grant = {"owner": "actor", "device_id": "gpu0", "memory_group_id": "gpu0-vram",
            "execution_device": "cuda:0", "shared_with_ram": 0, "ceiling": maximum, "epoch": 1,
            "selection_sha256": "a" * 64}
        class Ledger:
            def device_grant(self, owner, device): return dict(grant)
            def device_status(self, *_): raise AssertionError("exclusive family must use measured process usage, not fictional zero ledger rows")
        class Manager:
            settings = {"allocations": [{"deviceId": "gpu0", "enabled": True, "autoIncrease": auto}]}
            def __init__(self): self.calls, self.budget_calls = [], 0
            def record_demand(self, identifier, actual, *, authorized_maximum_bytes):
                self.calls.append((identifier, actual, authorized_maximum_bytes))
                observation["ceilingBytes"] = min(authorized_maximum_bytes, actual * 10 // 9 + 1)
            def device_budget(self, *_args, **_kwargs):
                self.budget_calls += 1
                return dict(observation)
            def topology(self):
                return {"devices": [{"id": "gpu0", "kind": "gpu", "backend": "cuda",
                    "executionDevice": "cuda:0", "memoryGroupId": "gpu0-vram"}]}
        policy = types.SimpleNamespace(_developmental_allocation_enabled=True, _trusted_memory_actor="actor",
            shared_resource_owner_id="actor", shared_ledger=Ledger(), device_resources=Manager())
        host = status(used=100, budget=10000, pool=10000)
        host.update(managedMemoryScope="managed-brain-worker-process-family", memoryAccountingVerified=True,
            managedMemoryRootPid=os.getpid(), managedMemoryProcessCount=1, managedOwnerInventorySequence=1)
        return policy, observation, host

    def test_actual_projected_device_boundary_pauses_before_allocation_and_allows_opted_in_growth(self):
        policy, observation, host = self.device_admission_data()
        with self.assertRaises(DataDeviceError) as stopped:
            DATA.require_developmental_device_allocation(policy, observation, 100, "allocate", host)
        self.assertTrue(stopped.exception.status["rccAllocationLocked"])
        self.assertEqual(policy.device_resources.calls, [])
        policy, observation, host = self.device_admission_data(auto=True)
        result = DATA.require_developmental_device_allocation(policy, observation, 100, "allocate", host)
        self.assertEqual(result["ceilingBytes"], 1001)
        self.assertEqual(policy.device_resources.calls, [("gpu0", 900, 2000)])

    def test_device_auto_never_exceeds_main_grant_and_multi_process_usage_is_unknown(self):
        policy, observation, host = self.device_admission_data(auto=True, maximum=1000)
        with self.assertRaises(DataDeviceError) as stopped:
            DATA.require_developmental_device_allocation(policy, observation, 100, "allocate", host)
        self.assertEqual(stopped.exception.status["deviceAllocationReadings"][0]["selectedBudgetBytes"], 1000)
        policy, observation, host = self.device_admission_data()
        host["managedMemoryProcessCount"] = 2
        with self.assertRaises(DataDeviceError) as stopped:
            DATA.require_developmental_device_allocation(policy, observation, 10, "allocate", host)
        self.assertTrue(stopped.exception.status["deviceOwnershipMeasurementRequired"])
        policy._developmental_allocation_enabled = False
        self.assertIs(DATA.require_developmental_device_allocation(policy, observation, 1000, "basic", host), observation)

    def test_cuda_storage_without_native_compute_still_receives_ninety_percent_admission(self):
        policy, observation, host = self.device_admission_data()
        observation["nativeComputeSupported"] = False
        with self.assertRaises(DataDeviceError) as stopped:
            DATA.require_developmental_device_allocation(policy, observation, 100, "retained CUDA storage", host)
        self.assertTrue(stopped.exception.status["rccAllocationLocked"])
        self.assertIn("free agent capacity or increase RCC", str(stopped.exception))
        result = DATA.require_developmental_device_allocation(policy, observation, 10, "retained CUDA storage", host)
        self.assertFalse(result["nativeComputeSupported"])

    def test_unified_next_allocation_checks_ram_ninety_without_double_projection(self):
        policy, observation, host = self.device_admission_data()
        observation.update(executionDevice="mps", memoryGroupId="ram:system", backend="mps",
            sharedWithRam=True, allocatorAllocatedBytes=100, remainingBytes=900)
        original_grant = policy.shared_ledger.device_grant
        policy.shared_ledger.device_grant = lambda owner, device: {
            **original_grant(owner, device), "execution_device": "mps", "memory_group_id": "ram:system", "shared_with_ram": 1}
        host.update(projectedProcessMemoryBytes=800, projectedGlobalMemoryBytes=800,
            systemRamBudgetBytes=1000, globalRamCeilingBytes=1000)
        original = copy.deepcopy(host)
        with self.assertRaises(DataDeviceError) as stopped:
            DATA.require_developmental_device_allocation(policy, observation, 100, "shared allocation", host)
        self.assertIn("ram", stopped.exception.status["allocationResources"])
        self.assertNotIn("gpu:gpu0", stopped.exception.status["allocationResources"])
        self.assertEqual(stopped.exception.status["projectedProcessMemoryBytes"], 900)
        self.assertEqual(stopped.exception.status["estimatedRamBytes"], 100)
        self.assertEqual(host, original)
        host.update(projectedProcessMemoryBytes=850, projectedGlobalMemoryBytes=850, estimatedRamBytes=100)
        before = copy.deepcopy(host)
        self.assertIs(DATA.require_developmental_device_allocation(policy, observation, 100, "already projected shared allocation", host), observation)
        self.assertEqual(host, before)

    def test_dedicated_vram_does_not_add_next_allocation_to_host_ram(self):
        policy, observation, host = self.device_admission_data()
        observation.update(allocatorAllocatedBytes=100, remainingBytes=900)
        host.update(projectedProcessMemoryBytes=800, projectedGlobalMemoryBytes=800,
            systemRamBudgetBytes=1000, globalRamCeilingBytes=1000)
        before = copy.deepcopy(host)
        self.assertIs(DATA.require_developmental_device_allocation(policy, observation, 100, "dedicated VRAM", host), observation)
        self.assertEqual(host, before)

    def test_device_status_reuses_bounded_cache_instead_of_reprobing_each_token(self):
        policy, observation, host = self.device_admission_data()
        first = DATA.developmental_device_status(policy, host)
        self.assertTrue(first["deviceAllocationReadings"][0]["ownerUsageVerified"])
        calls = policy.device_resources.budget_calls
        second = DATA.developmental_device_status(policy, host)
        self.assertEqual(first, second)
        self.assertEqual(policy.device_resources.budget_calls, calls)

    def test_unknown_device_status_stays_readable_and_stale_admission_fails_closed(self):
        policy, observation, host = self.device_admission_data()
        observation["allocatorSampleAgeSeconds"] = 1.01
        with self.assertRaises(DataDeviceError):
            DATA.require_developmental_device_allocation(policy, observation, 10, "allocate", host)
        def unavailable(*_args, **_kwargs): raise DataDeviceError("probe unavailable", {})
        policy.device_resources.device_budget = unavailable
        result = DATA.developmental_device_status(policy, host)
        self.assertFalse(result["deviceAllocationReadings"][0]["ownerUsageVerified"])
        self.assertFalse(result["deviceAllocationReadings"][0]["capacityMeasured"])

    def test_actual_budget_metadata_distinguishes_missing_counters_from_measured_zero(self):
        source = ast.parse((ROOT / "engine" / "omni_core" / "device_resources.py").read_text())
        manager = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "DeviceResourceManager")
        method = next(copy.deepcopy(node) for node in manager.body if isinstance(node, ast.FunctionDef) and node.name == "device_budget")
        actual_class = ast.ClassDef(name="DeviceBudget", bases=[], keywords=[], body=[method], decorator_list=[])
        storage = ast.parse((ROOT / "engine" / "omni_core" / "accelerator_storage.py").read_text())
        backends = next(copy.deepcopy(node) for node in storage.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "OPTIONAL_STORAGE_BACKENDS" for target in node.targets))
        environment = {"time": types.SimpleNamespace(monotonic=lambda: 1.)}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[backends, actual_class], type_ignores=[])),
            "extracted-device-budget", "exec"), environment)
        target = environment["DeviceBudget"]()
        target._sampled_at = 1.
        device = {"allocatedBytes": 0, "reservedBytes": 0, "availableBytes": 10000,
            "memoryGroupId": "gpu0-vram", "executionDevice": "cuda:0", "backend": "cuda", "nativeComputeSupported": True}
        budget = {"ceilingBytes": 1000, "reserveBytes": 0}
        target._entry = lambda *_args, **_kwargs: (device, budget)
        self.assertTrue(target.device_budget("cuda:0", {}, fresh=True)["allocatorMeasurementVerified"])
        del device["reservedBytes"]
        result = target.device_budget("cuda:0", {}, fresh=True)
        self.assertFalse(result["allocatorMeasurementVerified"])
        self.assertIsNone(result["allocatorAllocatedBytes"])


if __name__ == "__main__":
    unittest.main()
