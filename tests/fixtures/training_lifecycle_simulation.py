"""Inert neural backend for trainingLifecycleSimulation.test.ts, never a Brain.

Real: canonical record loops, progress, transient reset, receipt/manifest seals,
final replay transaction, SQLite quotas, atomic JSON replacement and cold reload.
Simulated: every neural/memory/optimizer effect, resource samples, factory birth
and frozen-origin identity. These files are NOT valid neural checkpoints.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types


ROOT = Path(__file__).resolve().parents[2]
guard_spec = importlib.util.spec_from_file_location("simulation_import_guard", ROOT / "tests/checks/run-python-contracts.py")
guard = importlib.util.module_from_spec(guard_spec)
guard_spec.loader.exec_module(guard)
sys.meta_path.insert(0, guard.NoNeuralImports())
PACKAGE = "_omni_simulated_training_lifecycle"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
curriculum = importlib.import_module(PACKAGE + ".ground_up")
replay = importlib.import_module(PACKAGE + ".initial_curriculum_replay")
quota = importlib.import_module(PACKAGE + ".shared_resource_ledger")


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def extract(path, names, *, class_name=None):
    """Compile unchanged production bodies without importing a neural module."""
    tree = ast.parse(path.read_text())
    source = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain").body if class_name else tree.body
    nodes = [node for node in source if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise AssertionError("A real lifecycle method was removed or renamed")
    if class_name:
        nodes = [ast.ClassDef(name=class_name, bases=[], keywords=[], body=nodes, decorator_list=[])]
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    namespace = {"__name__": PACKAGE + ".extracted", "__package__": PACKAGE, "Mapping": Mapping,
        "json": json, "os": os, "Path": Path, "tempfile": tempfile, "time": time,
        "_iso_now": lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    namespace.update(vars(curriculum))
    # Keep relative imports within the constructor-free private package.
    namespace.update(__name__=PACKAGE + ".extracted", __package__=PACKAGE)
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace


# The real modules require neural owners. These adapters are private fixture
# DATA only; no production module or ownership/readiness guard is patched.
birth = types.ModuleType(PACKAGE + ".basic_origin")
birth.INITIALIZATION = "SIMULATED-BASIC-BIRTH-NOT-A-NEURAL-ORIGIN"
birth.basic_birth_metadata = lambda owner: ({"basicBirth": owner.simulated_birth} if owner.profile == "Basic" else {})
sys.modules[birth.__name__] = birth
mini = types.ModuleType(PACKAGE + ".mini_adaptive_application")
mini.MINI_INITIALIZATION = "SIMULATED-MINI-BIRTH-NOT-A-NEURAL-ORIGIN"
sys.modules[mini.__name__] = mini
methods = extract(ROOT / "engine/omni_core/brain.py", (
    "_build_progress_metrics", "_train_starter_tool_curriculum", "_train_starter_action_policy",
    "_clear_ground_up_transient_state", "_train_ground_up_curriculum",
    "_validate_ground_up_v3_training_manifest", "_public_capability_origin_receipt_valid"),
    class_name="RealCurriculumOrchestration")
atomic_write_json = extract(ROOT / "engine/omni_core/persistence.py", ("atomic_write_json",))["atomic_write_json"]


class Scalar:
    """Non-tensor transient storage; cannot compute gradients or update weights."""
    def __init__(self): self.value = 1
    def zero_(self): self.value = 0
    def detach(self): return self
    def abs(self): return self
    def sum(self): return self
    def item(self): return self.value


class ReplayScratch(list):
    def truncate(self, count): del self[count:]


class PagedScratch(list):
    def count(self): return len(self)


class SimulatedMemory:
    def __init__(self, owner, count=0):
        self.owner = owner
        self.neurons = list(range(count))
        self.assemblies = list(range(count))
        self.synapses = []
        self.persistence_manifest = None

    def learn(self, text, **options):
        self.owner.transition("memory", {"textSha256": sha(text), **options})
        self.neurons.append(len(self.neurons))
        self.assemblies.append(len(self.assemblies))


class SimulatedOwner(methods["RealCurriculumOrchestration"]):
    def __init__(self, root, profile, saved=None):
        self.root, self.profile = root, profile
        self.path = root / "simulated-checkpoint.json"
        self.origin_path = root / "simulated-frozen-origin.json"
        self.ledger = quota.SharedResourceLedger(root / "simulated-quota.sqlite3")
        self.ledger.register_owner(profile, 4 * 1024 * 1024, ram_budget_bytes=64)
        self.ledger.set_ram_ceiling(64)
        self.transitions = [] if saved is None else saved["transitions"]
        self.lesson_phases = [] if saved is None else saved["lessonPhases"]
        self.counters = {"training_steps": 0} if saved is None else saved["counters"]
        self.memory = SimulatedMemory(self, 0 if saved is None else saved["memoryRecords"])
        self.config = types.SimpleNamespace(hardware_tier=("mini" if profile.startswith("Mini") else "basic" if profile == "Basic"
            else "ultra-workstation" if profile == "Ultra" else "workstation"), origin_kind="ground-up", online_learning=True,
            vision_enabled=False, image_enabled=False, audio_enabled=False, video_enabled=False, seed=7,
            native_architecture=None, d_model=1, n_layers=1, d_ff=1, vsa_dim=1, router_neurons=1, disk_state_offload=False)
        if profile.startswith("Mini"):
            self._mini_native_host = object()
            self.config.native_architecture = {"sha256": sha(profile), "sizing": {"logicalWeightCount": 16},
                "simulationOnly": True, "miniBpw": profile.split()[1]}
        self.simulated_birth = {"parameterChecksum": self.parameter_checksum(), "logicalParameters": 16}
        self._starter_records_visited = 0
        self.supplementary_capability_receipts = {} if saved is None else saved["receipts"]
        self.ground_up_training_manifest = None if saved is None else saved["manifest"]
        self.progress = []
        self.replay = ReplayScratch([1])
        self.paged_working_memory = PagedScratch([1])
        self.working_memory, self.workspace_items, self.recent_token_context = [1], [1], [1]
        self.memory_lifecycle = types.SimpleNamespace(afterimage_items=[1], active_focus=[1])
        self.memory_lifecycle.clear_attention = lambda: (self.memory_lifecycle.afterimage_items.clear(), self.memory_lifecycle.active_focus.clear())
        self.liquid_state = Scalar()
        self.router = types.SimpleNamespace(population=types.SimpleNamespace(membrane=Scalar()),
            synapses=types.SimpleNamespace(pre_trace=Scalar(), post_trace=Scalar()))
        self.router.reset_activity = lambda: (self.router.population.membrane.zero_(), self.router.synapses.pre_trace.zero_(), self.router.synapses.post_trace.zero_())
        self.events = types.SimpleNamespace(append=lambda *_: None)

    def transition(self, operation, detail, steps=0):
        # Synthetic residency is explicit. Real SQLite admission/escrow executes.
        with self.ledger.reserve(self.profile, "ram", 8, observed_ram_bytes=0, ram_budget_bytes=64, verified=True):
            self.transitions.append([operation, sha(detail)])
            self.counters["training_steps"] += steps

    def parameter_checksum(self): return sha(self.transitions)
    def parameter_accounting(self): return {"totalNeuralParameters": 16, "mutableDenseParameters": 16}
    def _native_core_parameter_checksums(self): return {"simulated.native.state": self.parameter_checksum()}
    def _native_core_parameter_names(self): return {"simulated.native.state"}
    def _modality_parameter_checksum(self): return "0" * 64
    def _imagination_selector_checksum(self): return "1" * 64
    def _origin_sparse_recurrent_parameter_count(self): return 0
    def _disk_space_telemetry(self): return self.ledger.status()
    def _clear_recent_dialogue(self): self.recent_token_context.clear()

    def learn_experience(self, text, **options):
        self.transition("simulated-cortical-step", [text, options], steps=options["steps"])

    def _train_tool_route_head(self, trajectories, *, negative_examples):
        self.transition("simulated-route-step", [trajectories, negative_examples], steps=1)
        return {"ready": False, "steps": 1, "records": len(trajectories) + len(negative_examples)}

    def _train_action_argument_head(self, trajectories, *, grounded):
        self.transition("simulated-argument-step", [trajectories, grounded], steps=1)
        return {"ready": False, "steps": 1, "records": len(trajectories)}

    def _calibrate_starter_action_policy(self, *, max_steps, minimum_steps, strict):
        self.transition("simulated-action-step", [curriculum.GROUND_UP_ACTION_EXAMPLES, max_steps, strict], steps=minimum_steps)
        return {"examples": 34, "steps": minimum_steps, "applied": True, "rolledBack": False, "calibrated": False}

    def _verify_ground_up_action_origin(self):
        # Fixture identity ONLY, not the production private-neural-owner proof.
        frozen = json.loads(self.origin_path.read_text())
        curriculum.validate_ground_up_v3_training_manifest(frozen)
        return frozen == self.ground_up_training_manifest

    def state(self):
        return {"simulationOnly": True, "profile": self.profile, "transitions": self.transitions,
            "lessonPhases": self.lesson_phases, "counters": self.counters, "memoryRecords": len(self.memory.neurons),
            "manifest": self.ground_up_training_manifest, "receipts": self.supplementary_capability_receipts}

    def save(self, _receipt=None, *, destination=None):
        path = self.path if destination is None else destination
        lease = self.ledger.reserve(self.profile, "spill", 128 * 1024)
        try:
            lease.bind_path(path)
            atomic_write_json(path, self.state())
            lease.commit(path=path)
        finally:
            lease.release()


def main():
    stage, folder, profile = sys.argv[1:]
    root = Path(folder)
    if not root.is_dir() or not root.name.startswith("omni-simulated-lifecycle-"):
        raise ValueError("Simulation requires its dedicated temporary fixture directory")
    if profile not in ("Mini 0.10", "Mini 0.30", "Mini 0.55", "Basic", "Standard", "Ultra"):
        raise ValueError("Unknown simulation case")
    path = root / "simulated-checkpoint.json"
    saved = None if stage == "foundation" else json.loads(path.read_text())
    owner = SimulatedOwner(root, profile, saved)
    if stage == "foundation":
        held = owner.ledger.reserve(profile, "ram", 40, observed_ram_bytes=0, ram_budget_bytes=64, verified=True)
        try:
            try:
                owner.ledger.reserve(profile, "ram", 25, observed_ram_bytes=0, ram_budget_bytes=64, verified=True)
            except quota.SharedQuotaPause:
                refused = True
            else:
                raise AssertionError("Real quota ledger admitted an over-budget allocation")
        finally:
            held.release()
        def progress(stage, fraction, label, metrics):
            owner.progress.append({"stage": stage, "progress": fraction, "label": label, "metrics": metrics})
        owner.ground_up_training_manifest = owner._train_ground_up_curriculum(progress)
        owner.save()
        atomic_write_json(owner.origin_path, owner.ground_up_training_manifest)
        return {"recordsVisited": owner.ground_up_training_manifest["trainingReceipt"]["recordsVisited"],
            "progress": owner.progress, "resourcePressureRefused": refused,
            "ramEscrowBytes": owner.ledger.status()["ramEscrowBytes"], "neuralTrainingPerformed": False}
    if stage in ("selected", "documentation", "capabilities"):
        if stage not in owner.lesson_phases:
            owner.lesson_phases.append(stage)
            owner.save()
        return {"phase": stage, "simulationOnly": True}
    before = path.read_bytes()
    pack = replay.declared_initial_curriculum_replay()
    if stage == "replay-refuse":
        blocked = root / "blocked-save"
        blocked.mkdir()
        try:
            try:
                replay.teach_initial_curriculum_replay(owner, pack, commit=lambda receipt: owner.save(receipt, destination=blocked))
            except OSError:
                pass
            else:
                raise AssertionError("An actual directory obstruction did not refuse JSON replacement")
        finally:
            blocked.rmdir()
        if before != path.read_bytes():
            raise AssertionError("Failed publication changed the last saved generation")
        return {"saveRefused": True, "unsavedReceiptRemoved": not owner.supplementary_capability_receipts,
            "savedReceiptCount": len(json.loads(path.read_text())["receipts"])}
    if stage == "reject-tamper":
        pack["sourceGroups"][0]["sha256"] = "0" * 64
        try:
            replay.teach_initial_curriculum_replay(owner, pack, commit=owner.save)
        except ValueError:
            return {"rejected": True, "savedStateUnchanged": before == path.read_bytes()}
        raise AssertionError("Tampered original-record declaration was admitted")
    if stage not in ("replay", "duplicate"):
        raise ValueError("Unknown simulation stage")
    previous_steps = owner.counters["training_steps"]
    result = replay.teach_initial_curriculum_replay(owner, pack, commit=owner.save)
    if not owner._verify_ground_up_action_origin():
        raise AssertionError("Final replay replaced the frozen fixture origin")
    if stage == "duplicate" and before != path.read_bytes():
        raise AssertionError("Duplicate replay rewrote the saved generation")
    return {**result, "retrained": owner.counters["training_steps"] != previous_steps,
        "ramEscrowBytes": owner.ledger.status()["ramEscrowBytes"], "neuralTrainingPerformed": False}


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True))
