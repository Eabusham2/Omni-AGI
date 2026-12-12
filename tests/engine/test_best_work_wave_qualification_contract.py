"""AST-extracted qualification/schedule contracts; no Torch/model/worker import.

The clock, tensors, requests and admission observations below are synthetic.
Runtime-shaped recorder origins exercise the real selector, not benchmark proof.
Thread joining, frontier codecs and range parsers have separate existing suites.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
import time
import unittest
import uuid
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from omni_core.acceleration import acceleration_enabled, acceleration_scope
from omni_core.best_work_parallel import joined_forward_width


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"


def pure_whole_path():
    tree = ast.parse((CORE / "whole_path_execution.py").read_text())
    scope = {"copy": copy, "hashlib": hashlib, "json": json, "re": re, "time": time, "uuid": uuid}
    nodes = [node for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.ClassDef))]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.parse("from __future__ import annotations").body[0], *nodes],
        type_ignores=[])), "inert-whole-path-production-definitions", "exec"), scope)
    return scope


WHOLE = pure_whole_path()
digest = WHOLE["digest"]


class RemoveImports(ast.NodeTransformer):
    def visit_Import(self, node): return None
    def visit_ImportFrom(self, node): return None


def extracted_executor(scope):
    # This suite uses an empty synthetic Basic registry; execute the actual
    # domain gate's ordinary-owner early return rather than dropping that
    # current dependency when imports are removed from the executor.
    basic_tree = ast.parse((CORE / "basic_generation.py").read_text())
    gate = copy.deepcopy(next(node for node in basic_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "basic_generation_domain"))
    scope["basic_domain_for_module"] = lambda _decoder: None
    exec(compile(ast.fix_missing_locations(ast.Module(body=[RemoveImports().visit(gate)], type_ignores=[])),
        "inert-basic-domain-gate", "exec"), scope)
    tree = ast.parse((CORE / "best_work_wave.py").read_text())
    names = {"_serial", "BestWorkWaveExecutor"}
    nodes = [copy.deepcopy(node) for node in tree.body if
        isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names or
        isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "STAGES" for target in node.targets)]
    nodes = [RemoveImports().visit(node) for node in nodes]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.parse("from __future__ import annotations").body[0], *nodes],
        type_ignores=[])), "inert-best-work-wave-production", "exec"), scope)
    return scope["BestWorkWaveExecutor"]


class Tensor:
    def __init__(self, values, shape=(1, 4), dtype="inert-i64", device="cpu"):
        self.values, self.shape, self.dtype = list(values), tuple(shape), dtype
        self.device = Device(device)


class Device:
    def __init__(self, device):
        self.type, _, index = device.partition(":")
        self.index = int(index) if index else None
    def __str__(self): return self.type if self.index is None else f"{self.type}:{self.index}"


class Pause(RuntimeError): pass


class Harness:
    def __init__(self, *, joined_ns=80, joined_resource_fallback=False):
        self.clock, self.mode, self.joined_ns = 1, "serial", joined_ns
        self.joined_resource_fallback = joined_resource_fallback
        self.rng, self.source, self.policy_version, self.budget, self.topology, self.code = 0, 1, 1, 1048576, 1, 1
        self.current = True
        self.armed = False
        self.pause = self.denied = self.scope_unknown = False
        self.requests, self.forks, self.admissions, self.runs, self.joined_calls = [], [], [], [], []
        self.originals, self.hook, self.leases = [], None, []
        self.proof_constructions, self.global_armed_checks = [], []
        self.observed_candidates, self.synchronized_devices, self.fork_targets = [], [], []
        self.cuda_proof = None
        self.observation_retirements = 0
        self.frames = []
        self.synapses = SimpleNamespace(_native_transmission_observer=None)
        self.contact_suppression = 0
        self.prefix_groups = None
        self.isolated_scope, self.prefix_requests = None, ()
        self.prefix_can_hit = True
        self.prefix_outside_ns = 0
        self.prefix_trials = []
        fixture = self

        class Invocation:
            active = None
            def __init__(self, owners=(), restored=None):
                self.owners, self.names = {}, {}
                for index, (name, owner) in enumerate(owners): self.owners[index], self.names[index] = owner, name
                self.values = copy.deepcopy(restored if restored is not None else {"steps": 0, "nested": [Tensor([0]) ]})
                fixture.frames.append(self)
            def snapshot(self): return copy.deepcopy(self.values)
            def metadata_view(self): return copy.deepcopy(self.values)
            def close_ultra_activity(self): self.closed = True
            def inherit_best_work_branch_from(self, original, decoder):
                assert original is not self
                assert decoder is fixture.brain.decoder
            @contextmanager
            def activate(self):
                previous, Invocation.active = Invocation.active, self
                try: yield
                finally: Invocation.active = previous

        class Fork:
            def __init__(self, cache=None): self.cache, self.closed = cache, False; fixture.forks.append(self)
            def close(self): self.closed = True

        class Request:
            def __init__(self, decoder, window, cue, cache, *, use_cache, layer_loop=None, prefix_coordinates=None):
                self.decoder, self.window, self.cue, self.cache, self.use_cache = decoder, window, cue, cache, use_cache
                self.layer_loop = copy.deepcopy(layer_loop)
                self.prefix_coordinates = prefix_coordinates
                self.invocation, self.signature = Invocation.active, decoder._generation_signature(cue)
                self.error = self.result = None
                self.calls, self.original, self.done, self.running, self.closed = 0, False, False, False, False
                fixture.requests.append(self)
            def owner_unchanged(self):
                return self.decoder._generation_signature(self.cue) == self.signature
            def run(self, cancelled):
                self.calls += 1
                fixture.runs.append((self.original, fixture.mode))
                if cancelled(): self.error = InterruptedError("inert cancelled"); return
                if fixture.mode == "serial":
                    if self in fixture.prefix_requests:
                        fixture.clock += 10
                        fixture.prefix_trials.append(self)
                        if fixture.prefix_can_hit and self is fixture.prefix_requests[-1]:
                            fixture.isolated_scope.hits += 1
                    else:
                        fixture.clock += 100
                value = sum(self.window.values) + sum(self.cue.values if self.cue else []) + sum((self.cache or {}).get("activity", []))
                cache = {"position": (self.cache or {}).get("position", 0) + 1, "activity": [value]} if self.use_cache else None
                self.invocation.values["steps"] += 1
                self.invocation.values["nested"] = [Tensor([value])]
                self.result = (Tensor([value, value + 1]), cache, Tensor([value * 2]))
                self.done = True
                if fixture.hook: fixture.hook(self)
            def close(self): self.closed = True

        class Lease:
            released = False
            def release(self): self.released = True

        def reserve(count, label):
            self.admissions.append((count, label))
            if self.denied: raise Pause("inert qualification metadata refusal")
            lease = Lease(); self.leases.append(lease); return lease

        def tensor_hash(value):
            if value is None: return digest(None)
            if not isinstance(value, Tensor): raise TypeError("fixture accepts fake tensors only")
            return digest({"values": value.values, "shape": value.shape, "dtype": value.dtype})

        def source_state(_closure, _scope, owner):
            return {"kind": "live-owner-epochs", "bindingSha256": digest(["source", self.source]),
                "ownerSessionId": owner, "complete": True, "ownerVersions": {"fake-packed-owner": self.source}}

        def scope(_closure):
            if self.scope_unknown: raise ValueError("inert unknown activity owner")
            return "known-closed-activity"

        # This supplied layout is already normalized. Parsing range metadata is
        # explicitly outside this suite; the executor must use the declared key.
        def layout(window, cache):
            return {"windowShape": list(window.shape), "declaredCacheRange": cache["position"] // 64}

        def retire_observation(): self.observation_retirements += 1

        def fork_cache(cache, device):
            self.fork_targets.append(device)
            return Fork(copy.deepcopy(cache))

        self.ops = SimpleNamespace(_hash_tensor=tensor_hash, cache_sha=digest,
            _fork=fork_cache, _closure=lambda: {
                "regions": (("root", SimpleNamespace(router=SimpleNamespace(synapses=self.synapses))),)}, _scope=scope,
            _state=source_state, _layout=layout, retire_observation=retire_observation)
        self.recorder = WHOLE["WholePathRecorder"](clock_ns=lambda: self.clock)

        @contextmanager
        def observation_resources(candidate, budget):
            self.observed_candidates.append(candidate)
            reads = 0
            def reading():
                nonlocal reads
                reads += 1
                return {"budgetSha256": budget, "admissionComplete": True, "pressureObserved": False,
                    "physicalGroups": {"ram:system": {"ceilingBytes": self.budget, "observedPeakBytes": 128,
                        "peakObservation": "operation-start" if reads == 1 else "sampled-full-operation"}}}
            yield reading

        def globally_armed():
            self.global_armed_checks.append(True)
            return self.armed

        self.host = SimpleNamespace(cached_operations=self.ops, _budgets=lambda: {"ram": self.budget},
            synchronize=lambda devices: self.synchronized_devices.append(tuple(devices)) or list(devices),
            counters=lambda: dict.fromkeys(WHOLE["COUNTERS"], 0),
            observation_resources=observation_resources, whole_path_scheduler=SimpleNamespace(ops=SimpleNamespace(armed=globally_armed)))
        self.controller = SimpleNamespace(ops=self.host, recorder=self.recorder, owner_session="synthetic-current-session")

        @contextmanager
        def attention(_cancelled): yield

        self.brain = SimpleNamespace(brain_id="synthetic-wave-owner", device="cpu",
            decoder=SimpleNamespace(_generation_signature=lambda _cue: "current-decoder-signature"),
            resource_policy=SimpleNamespace(reserve_ram=reserve),
            _regional_topology=lambda: {"topology": self.topology}, _regional_policy_sha=lambda: digest(self.policy_version),
            working_attention_pager=SimpleNamespace(activate=attention))
        self.flags = SimpleNamespace(brain=self.brain, request_id="synthetic-best-work-request", turn_id="synthetic-best-work-turn",
            current=lambda: self.current, events=[None, None, SimpleNamespace(is_set=lambda: self.pause)])

        def native_host(brain):
            assert brain is self.brain
            self.proof_constructions.append("host")
            return self.host

        def native_ops(brain, host):
            assert brain is self.brain and host is self.host
            self.proof_constructions.append("ops")
            return self.ops

        def joined(requests, *, policy, cancelled):
            self.joined_calls.append(tuple(requests))
            assert all(str(request.window.device) == self.brain.device for request in requests)
            before, self.mode = self.mode, "joined"
            try:
                for request in requests: request.run(cancelled)
                self.clock += self.joined_ns
            finally: self.mode = before
            return {"parallelWaves": 0 if self.joined_resource_fallback else 1,
                "concurrency": "synthetic-joined-wave", "peakConcurrentTasks": len(requests), "speedupVerified": False}

        @contextmanager
        def suspend_contact_observation():
            self.contact_suppression += 1
            try: yield
            finally: self.contact_suppression -= 1

        @contextmanager
        def isolated_scope(brain):
            assert brain is self.brain
            prior, prior_requests = self.isolated_scope, self.prefix_requests
            class Scope:
                hits = 0
                closed = False
                def close(scope): scope.closed = True
            private = self.isolated_scope = Scope()
            self.prefix_requests = ()
            try: yield private
            finally:
                private.close()
                if private.hits: self.clock += self.prefix_outside_ns
                self.isolated_scope, self.prefix_requests = prior, prior_requests

        @contextmanager
        def prefix_wave(brain, requests):
            assert brain is self.brain and self.isolated_scope is not None and not self.isolated_scope.closed
            prior, self.prefix_requests = self.prefix_requests, tuple(requests)
            try: yield
            finally: self.prefix_requests = prior

        self.Invocation, self.Request = Invocation, Request
        self.namespace = {"ExitStack": ExitStack, "nullcontext": nullcontext, "os": SimpleNamespace(cpu_count=lambda: 8),
            "acceleration_enabled": acceleration_enabled,
            "torch": SimpleNamespace(Tensor=Tensor, get_num_threads=lambda: 1, get_rng_state=lambda: Tensor([self.rng]),
                backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
                mps=SimpleNamespace(get_rng_state=lambda: Tensor([self.rng])),
                cuda=SimpleNamespace(get_rng_state=lambda _device: Tensor([self.rng]))),
            "execute_admitted_forward_wave": joined, "joined_forward_width": joined_forward_width,
            "CacheFork": Fork, "GenerationInvocation": Invocation,
            "_accelerator_join_observers_clear": lambda: True,
            "qualified_cuda_home": lambda *_args: self.cuda_proof,
            "close_generation_snapshot": lambda _snapshot: None,
            "NativeForwardRequest": Request, "digest": digest, "select_whole_path_candidate": WHOLE["select_whole_path_candidate"],
            "NativeDecoderExecutionOps": native_host, "NativeCachedWholeOperationOps": native_ops,
            "suppress_router_transmission_observation": suspend_contact_observation,
            "isolated_best_work_prefix_scope": isolated_scope, "native_prefix_wave": prefix_wave,
            "_REQUEST": SimpleNamespace(get=lambda: self.isolated_scope),
            "best_work_prefix_trial_active": lambda: self.isolated_scope is not None,
            "ordered_fresh_standard_prefix_cohorts": lambda *_args, **_kwargs: self.prefix_groups,
            "perf_counter_ns": lambda: self.clock,
            "connected_standard_routes": lambda decoder: getattr(decoder, "_test_connected_routes", ()),
            "has_cortical_runtime": lambda decoder: hasattr(decoder, "_ultra_native_cortical_registry"),
            "requires_serial_standard_fence": lambda decoder: getattr(decoder, "standard_owner_lane", False),
            "standard_cohort_eligible": lambda brain: False,
            "optional_storage_execution": lambda device: device.split(":", 1)[0] in {"npu", "tpu", "lpu", "xpu"},
            "WholePathRecorder": lambda: self.recorder,
            "NeuralStateResourcePause": Pause, "capture_execution_compatibility": lambda _device: {"sha256": digest(self.code)},
            "topology_identity": copy.deepcopy}
        self.executor = extracted_executor(self.namespace)(self.brain, flags=self.flags, cancelled=lambda: False)

    def make(self, value=1, *, position=10, shape=(1, 4), dtype="inert-i64", device="cpu"):
        result = []
        for offset in range(2):
            frame = self.Invocation([("decoder", self.brain.decoder)])
            with frame.activate():
                request = self.Request(self.brain.decoder, Tensor([value + offset] * 4, shape, dtype, device),
                    Tensor([value + 2], (1, 1)), {"position": position, "activity": [value]}, use_cache=True)
            request.original = True; result.append(request)
        self.originals = result
        return result

    def assert_trials_closed(self, test):
        test.assertTrue(all(request.closed for request in self.requests if not request.original))
        test.assertTrue(all(fork.closed for fork in self.forks))


class BestWorkWaveQualificationContracts(unittest.TestCase):
    def test_mini_cuda_lanes_win_only_against_both_exact_cpu_schedules(self):
        for device_ns, drift, expected, samples in ((35, False, "synthetic-mini-cuda", 9),
                (120, False, "synthetic-joined-wave", 9), (35, True, "synthetic-joined-wave", 7)):
            with self.subTest(device_ns=device_ns, drift=drift):
                h = self.harness(joined_ns=80)
                requests = h.make()
                h.brain.decoder.mini_memory = object()
                h.ops.ready = lambda *_: True
                h.host.topology_sha = lambda: digest("selected-cuda-cohort")
                projection = SimpleNamespace(devices=("cuda:0", "cuda:1"), identity=("exact-cohort",))
                ordinary_join = h.namespace["execute_admitted_forward_wave"]
                def run_wave(requests, *, policy, cancelled, branch_projection=None):
                    if branch_projection is None:
                        return ordinary_join(requests, policy=policy, cancelled=cancelled)
                    self.assertIs(branch_projection, projection)
                    prior, h.mode = h.mode, "cuda-lanes"
                    try:
                        for request in requests:
                            request.run(cancelled)
                            if drift:
                                logits, cache, state = request.result
                                request.result = Tensor([0]), cache, state
                        h.clock += device_ns
                    finally:
                        h.mode = prior
                    return {"concurrency": "synthetic-mini-cuda", "parallelWaves": 1, "projectedWaves": 1}
                h.namespace.update(MiniBestWorkHost=lambda _: h.host, MiniBestWorkOps=lambda *_: h.ops,
                    prepare_mini_best_work_cuda_lanes=lambda *_: projection, execute_admitted_forward_wave=run_wave)
                result = h.executor(requests)
                self.assertEqual(result["concurrency"], expected)
                self.assertEqual([request.calls for request in requests], [1, 1])
                self.assertEqual(h.recorder._sequence, samples)
                self.assertIn(("cuda:0", "cuda:1"), h.synchronized_devices)
                self.assertTrue(result["freshEqualityMeasured"])
                h.assert_trials_closed(self)

    def test_selected_cuda_home_qualifies_with_exact_placement_and_measured_serial_reference(self):
        for elapsed, expected in ((80, "synthetic-joined-wave"), (280, "serial-qualified-wave-not-faster")):
            for stream, backend in ((0, "cuda-home-private-streams"), (3, "cuda-home-owner-stream")):
                with self.subTest(elapsed=elapsed, stream=stream):
                    h = self.harness(joined_ns=elapsed)
                    h.brain.device = "cuda:1"
                    h.cuda_proof = ("cuda:GPU-fixture", 11, "staged-physical-grant", stream)
                    requests = h.make(device="cuda:1")
                    for request in requests: request.cue.device = Device("cuda:1")
                    outcome = h.executor(requests)
                    self.assertEqual(outcome["concurrency"], expected)
                    self.assertEqual(outcome["speedupVerified"], elapsed == 80)
                    self.assertEqual({candidate["executionDevice"] for candidate in h.observed_candidates}, {"cuda:1"})
                    self.assertEqual({candidate["backendMode"] for candidate in h.observed_candidates}, {backend})
                    self.assertEqual({candidate["fallbackAcknowledged"] for candidate in h.observed_candidates}, {False})
                    self.assertEqual(set(h.synchronized_devices), {("cuda:1",)})
                    self.assertEqual(set(h.fork_targets), {"cuda:1"})
                    self.assertEqual([request.calls for request in requests], [1, 1])
                    h.assert_trials_closed(self)

    def test_cuda_without_same_home_proof_stays_on_stock_owner_before_trials(self):
        h = self.harness(); h.brain.device = "cuda:1"
        requests = h.make(device="cuda:1")
        for request in requests: request.cue.device = Device("cuda:1")
        outcome = h.executor(requests)
        self.assertEqual(outcome["concurrency"], "serial-unsupported-owner-or-device")
        self.assertEqual((h.joined_calls, h.forks, h.observed_candidates), ([], [], []))
        self.assertEqual([request.calls for request in requests], [1, 1])

    def test_same_device_metal_trials_keep_real_cache_placement_and_require_synchronized_timing(self):
        for time_ns, expected in ((80, "synthetic-joined-wave"), (280, "serial-qualified-wave-not-faster")):
            with self.subTest(time_ns=time_ns):
                h = self.harness(joined_ns=time_ns)
                h.brain.device = "mps"
                requests = h.make(device="mps")
                for request in requests: request.cue.device.type = "mps"
                outcome = h.executor(requests)
                self.assertEqual(outcome["concurrency"], expected)
                self.assertEqual(outcome["speedupVerified"], time_ns == 80)
                self.assertEqual({candidate["executionDevice"] for candidate in h.observed_candidates}, {"mps"})
                self.assertEqual({candidate["backendMode"] for candidate in h.observed_candidates}, {"native-metal"})
                self.assertEqual(set(h.synchronized_devices), {("mps",)})
                self.assertEqual(set(h.fork_targets), {"mps"})
                self.assertEqual([request.calls for request in requests], [1, 1])
                h.assert_trials_closed(self)

    def test_master_switch_uses_original_order_without_trials_or_reuse(self):
        h = self.harness(); h.prefix_groups = ((0, 1),)
        requests = h.make()
        with acceleration_scope(False):
            result = h.executor.qualify_prefix_data(requests)
        self.assertEqual(result["concurrency"], "serial-acceleration-off")
        self.assertEqual(h.forks, [])
        self.assertEqual(h.admissions, [])
        self.assertEqual(h.joined_calls, [])
        self.assertEqual(h.runs, [(True, "serial"), (True, "serial")])
        self.assertEqual([request.calls for request in requests], [1, 1])

    def test_basic_preset_suspension_leaves_ready_forwards_unstarted(self):
        for enabled in (True, False):
            with self.subTest(acceleration=enabled), acceleration_scope(enabled):
                h = self.harness(); requests = h.make(); h.pause = True
                prefix_waves = []

                @contextmanager
                def basic_prefix(brain, ready):
                    self.assertIs(brain, h.brain)
                    prefix_waves.append(tuple(ready))
                    yield

                h.namespace.update(basic_generation_domain=lambda decoder: object() if decoder is h.brain.decoder else None,
                    basic_prefix_wave=basic_prefix)
                result = h.executor(requests)
                self.assertIs(result.get("suspended"), True)
                self.assertEqual(result["peakConcurrentTasks"], 0)
                self.assertEqual([request.calls for request in requests], [0, 0])
                self.assertEqual(prefix_waves, [])
                self.assertEqual(h.admissions, [])

                h.pause = False
                result = h.executor(requests)
                self.assertEqual(result["concurrency"], "serial-basic-original-owner-lane" if enabled else "serial-acceleration-off")
                self.assertEqual(h.runs, [(True, "serial"), (True, "serial")])
                self.assertEqual(prefix_waves, [tuple(requests)] if enabled else [])

    def test_basic_live_forwards_receive_only_their_own_warm_worker_scope(self):
        h = self.harness(); requests = h.make()
        h.brain.resource_policy._cooperative_basic_projection_auto = True
        domain, active, handled = object(), [], []

        @contextmanager
        def warm_basic_best_work_scope(brain, actual, request, flags):
            self.assertIs(brain, h.brain)
            self.assertIs(actual, domain)
            self.assertIs(flags, h.executor.flags)
            self.assertFalse(active)
            active.append(request)
            try: yield
            finally: active.pop()

        def observed(request):
            self.assertEqual(active, [request])
            handled.append(request)

        h.hook = observed
        h.namespace.update(basic_generation_domain=lambda decoder: domain if decoder is h.brain.decoder else None,
            basic_prefix_wave=lambda *_: nullcontext(), warm_basic_best_work_scope=warm_basic_best_work_scope)
        with acceleration_scope(True): result = h.executor(requests)
        self.assertEqual(handled, list(requests))
        self.assertFalse(active)
        self.assertEqual(result["peakConcurrentTasks"], 1)
        self.assertEqual(h.joined_calls, [])
        self.assertEqual(h.forks, [])

    def test_standard_fence_skips_joined_trials_but_keeps_the_optional_serial_prefix_comparison(self):
        h = self.harness(); h.prefix_groups = ((0, 1),)
        h.brain.decoder.standard_owner_lane = True
        ordinary = h.make()
        result = h.executor(ordinary)
        self.assertEqual(result["concurrency"], "serial-standard-source-fence")
        self.assertEqual(h.forks, []); self.assertEqual(h.admissions, [])
        self.assertEqual(h.joined_calls, [])
        explicit = h.make()
        result = h.executor.qualify_prefix_data(explicit)
        self.assertEqual(result["concurrency"], "serial-ordered-prefix-data")
        self.assertEqual(result["prefixDataHits"], 1)
        self.assertEqual(h.joined_calls, [])
        self.assertEqual(len([request for request in h.prefix_trials if not request.original]), 6)
        self.assertEqual([request.calls for request in explicit], [1, 1])

    def test_prefix_partition_cannot_grant_access_without_its_current_isolated_owner(self):
        h = self.harness(); h.prefix_groups = ((0, 1),); requests = h.make()
        outside = SimpleNamespace(closed=False, hits=0)
        result = h.executor._run_prefix_data(requests, ((0, 1), ((0, 1),)), outside)
        self.assertEqual(result["concurrency"], "serial-prefix-data-not-admitted")
        self.assertNotIn("prefixDataHits", result)
        self.assertEqual(h.prefix_trials, [])

    def test_explicit_three_way_comparison_selects_exact_ordered_prefix_hits(self):
        h = self.harness(); h.prefix_groups = ((0, 1),); requests = h.make()
        result = h.executor.qualify_prefix_data(requests)
        self.assertEqual(result["prefixDataHits"], 1)
        self.assertEqual(result["concurrency"], "serial-ordered-prefix-data")
        self.assertTrue(result["speedupVerified"] and result["freshEqualityMeasured"])
        self.assertEqual(h.executor.reusable[1], "serial-prefix-data")
        self.assertEqual(len([request for request in h.prefix_trials if not request.original]), 6)
        self.assertEqual([request for request in h.prefix_trials if request.original], requests)
        self.assertEqual([request.calls for request in requests], [1, 1])
        self.assertIsNone(h.isolated_scope); h.assert_trials_closed(self)

    def test_prefix_reuse_never_wins_without_hits_or_with_slow_full_cleanup(self):
        for reason in ("no-hits", "outside-cleanup"):
            with self.subTest(reason=reason):
                h = self.harness(); h.prefix_groups = ((0, 1),); requests = h.make()
                if reason == "no-hits": h.prefix_can_hit = False
                else: h.prefix_outside_ns = 200
                result = h.executor.qualify_prefix_data(requests)
                self.assertEqual(result["concurrency"], "synthetic-joined-wave")
                self.assertNotIn("prefixDataHits", result)
                self.assertIs(h.executor.reusable[1], True)
                self.assertEqual(len(h.prefix_trials), 6)
                self.assertEqual([request.calls for request in requests], [1, 1])
                self.assertIsNone(h.isolated_scope); h.assert_trials_closed(self)

    def test_ordinary_wave_does_not_opt_into_extra_comparisons(self):
        h = self.harness(); h.prefix_groups = ((0, 1),); requests = h.make()
        h.executor(requests)
        self.assertEqual(h.prefix_trials, [])
        self.assertEqual([request.calls for request in requests], [1, 1])

    def test_isolated_prefix_output_mismatch_discards_only_trial_work(self):
        h = self.harness(); h.prefix_groups = ((0, 1),); requests = h.make()
        def change(request):
            if not request.original and request in h.prefix_requests:
                request.result[0].values.append(999)
        h.hook = change
        observed = h.executor.qualify_prefix_data(requests)
        self.assertEqual(observed["concurrency"], "serial-concurrent-equality-rejected")
        self.assertFalse(observed["speedupVerified"] or observed["freshEqualityMeasured"])
        self.assertEqual([request.calls for request in requests], [1, 1])
        h.assert_trials_closed(self)

    def test_opaque_typed_activity_remains_on_original_paths_without_issuing_trials(self):
        for route in ("ultra", "connected", "foreign-working-source"):
            for suspended in (False, True):
                with self.subTest(route=route, suspended=suspended):
                    h = self.harness(); requests = h.make(); h.pause = suspended
                    if route == "ultra": h.brain.decoder._ultra_native_cortical_registry = ()
                    elif route == "connected": h.brain.decoder._test_connected_routes = (object(),)
                    else: requests[0].invocation.ultra_working_source = object()
                    observed = h.executor(requests)
                    if suspended: self.assertTrue(observed["suspended"])
                    else: self.assertEqual(observed["concurrency"], "serial-typed-activity-proof-unavailable")
                    self.assertEqual([request.calls for request in requests], [int(not suspended)] * 2)
                    self.assertEqual(h.admissions, [])
                    self.assertEqual(h.forks, [])
    def test_staged_trial_frame_is_closed_when_original_snapshot_release_refuses(self):
        h = self.harness(); requests = h.make()
        stop = InterruptedError("temporary typed snapshot retirement interrupted")
        def close_snapshot(_snapshot): raise stop
        h.namespace["close_generation_snapshot"] = close_snapshot
        with self.assertRaises(InterruptedError) as caught:
            h.executor(requests)
        self.assertIs(caught.exception, stop)
        self.assertEqual([request.calls for request in requests], [0, 0])
        self.assertEqual(len(h.frames), 3)
        self.assertTrue(h.frames[-1].closed)
        h.assert_trials_closed(self)

    def test_live_router_observer_keeps_original_serial_wave_without_trials(self):
        h = self.harness(); requests = h.make()
        original = h.synapses._native_transmission_observer = object()
        observed = []
        h.hook = lambda request: observed.append((request.original, h.contact_suppression))
        result = h.executor(requests)
        self.assertEqual(result["concurrency"], "serial-router-transmission-observer")
        self.assertEqual(observed, [(True, 0), (True, 0)])
        self.assertEqual(h.forks, [])
        self.assertEqual(h.joined_calls, [])
        self.assertIs(h.synapses._native_transmission_observer, original)
        self.assertIsNone(h.executor.reusable)

    def test_router_observer_attaching_inside_trial_never_observes_it(self):
        h = self.harness(); requests = h.make()
        exact_observer = object()
        observed = []
        def step(request):
            if not request.original:
                h.synapses._native_transmission_observer = exact_observer
            if h.synapses._native_transmission_observer is not None and not h.contact_suppression:
                observed.append(request.original)
        h.hook = step
        result = h.executor(requests)
        self.assertEqual(result["concurrency"], "serial-router-transmission-observer")
        self.assertEqual(observed, [True, True])
        self.assertEqual(h.contact_suppression, 0)
        self.assertEqual(h.joined_calls, [])
        self.assertIs(h.synapses._native_transmission_observer, exact_observer)
        self.assertIsNone(h.executor.reusable)
        h.assert_trials_closed(self)

    def test_error_from_observed_serial_forward_is_not_retried(self):
        h = self.harness(); requests = h.make()
        h.synapses._native_transmission_observer = object()
        original = RuntimeError("original observed request failed")
        h.hook = lambda request: setattr(request, "error", original)
        with self.assertRaises(RuntimeError) as caught:
            h.executor(requests)
        self.assertIs(caught.exception, original)
        self.assertEqual([request.calls for request in requests], [1, 0])

    def test_loop_policy_is_carried_to_every_trial_and_invalidates_schedule_reuse(self):
        h = self.harness(); requests = h.make()
        policy = {"version": 1, "method": "anchored-euler", "steps": 2,
            "width": 4, "anchor": .5, "cache": "first", "integrationTime": 1}
        requests[1].layer_loop = policy
        h.executor(requests)
        self.assertEqual([row.layer_loop for row in h.requests if not row.original], [None, policy] * 6)
        prior = h.recorder._sequence
        changed = h.make(20, position=11)
        changed[1].layer_loop = {**policy, "version": 2, "method": "anchored-midpoint"}
        result = h.executor(changed)
        self.assertTrue(result["freshEqualityMeasured"])
        self.assertEqual(h.recorder._sequence, prior + 6)

    def harness(self, **options):
        value = Harness(**options); self.addCleanup(value.executor.close); return value

    def test_complete_three_sample_gate_selects_joined_only_when_it_is_dominant(self):
        for joined_ns, parallel in ((80, True), (200, False), (400, False)):
            with self.subTest(joined_ns=joined_ns):
                h = self.harness(joined_ns=joined_ns); requests = h.make(); result = h.executor(requests)
                self.assertEqual(h.recorder._sequence, 6)
                self.assertTrue(result["freshEqualityMeasured"])
                self.assertEqual(result["speedupVerified"], parallel)
                self.assertFalse(result["wholeSearchSpeedMeasured"])
                self.assertEqual([request.calls for request in requests], [1, 1])
                self.assertEqual(h.runs[-1][1], "joined" if parallel else "serial")
                if parallel:
                    self.assertEqual(result["referenceEvidence"]["samples"], 3)
                    self.assertEqual(result["concurrentEvidence"]["samples"], 3)
                h.assert_trials_closed(self)

    def test_request_owned_best_work_does_not_require_or_arm_global_device_auto(self):
        for global_auto in ("missing", "unarmed"):
            with self.subTest(global_auto=global_auto):
                h = self.harness()
                if global_auto == "unarmed": h.brain._native_operation_auto = h.controller
                requests = h.make(); result = h.executor(requests)
                self.assertTrue(result["freshEqualityMeasured"]); self.assertTrue(result["speedupVerified"])
                self.assertEqual(h.proof_constructions, ["host", "ops"])
                self.assertEqual(h.executor.proof[3], h.flags.request_id + ":" + h.flags.turn_id)
                self.assertEqual(h.global_armed_checks, []); self.assertFalse(h.armed)
                self.assertEqual(h.recorder._sequence, 6)
                self.assertEqual([request.calls for request in requests], [1, 1])
                if global_auto == "unarmed": self.assertIs(h.brain._native_operation_auto, h.controller)
                else: self.assertFalse(hasattr(h.brain, "_native_operation_auto"))

    def test_retired_or_wrong_owner_cannot_start_joined_qualification(self):
        for cause in ("retired", "wrong-brain", "wrong-decoder"):
            for previously_qualified in (False, True):
                with self.subTest(cause=cause, previously_qualified=previously_qualified):
                    h = self.harness()
                    if previously_qualified: h.executor(h.make())
                    before = (len(h.admissions), len(h.proof_constructions), len(h.joined_calls), len(h.forks), h.recorder._sequence)
                    requests = h.make(5)
                    if cause == "retired": h.current = False
                    elif cause == "wrong-brain": h.flags.brain = SimpleNamespace(brain_id=h.brain.brain_id)
                    else: requests[0].decoder = SimpleNamespace()
                    with self.assertRaisesRegex(RuntimeError, "retired|another brain|different native decoder"):
                        h.executor(requests)
                    self.assertEqual((len(h.admissions), len(h.proof_constructions), len(h.joined_calls), len(h.forks), h.recorder._sequence), before)
                    self.assertEqual([request.calls for request in requests], [0, 0])

    def test_joined_trial_fallback_is_not_concurrency_speed_evidence(self):
        h = self.harness(joined_resource_fallback=True); result = h.executor(h.make())
        self.assertEqual(h.recorder._sequence, 6); self.assertFalse(result["speedupVerified"])
        self.assertEqual(h.runs[-1][1], "serial")

    def test_isolated_full_output_mismatch_keeps_serial_reply_once_without_equality_claim(self):
        for part in ("logits", "cache", "state", "invocation"):
            with self.subTest(part=part):
                h = self.harness(); requests = h.make()
                expected = [sum(request.window.values) + sum(request.cue.values) + sum(request.cache["activity"])
                    for request in requests]
                def corrupt(request):
                    if request.original or h.mode != "joined": return
                    if part == "logits": request.result[0].values[-1] += 1
                    elif part == "cache": request.result[1]["activity"].append(99)
                    elif part == "state": request.result[2].values.append(99)
                    else: request.invocation.values["nested"].append(Tensor([99]))
                h.hook = corrupt
                result = h.executor(requests)
                self.assertEqual(result["concurrency"], "serial-concurrent-equality-rejected")
                self.assertTrue(result["concurrentEqualityRejected"])
                self.assertFalse(result["freshEqualityMeasured"]); self.assertFalse(result["speedupVerified"])
                self.assertFalse(result["wholeSearchSpeedMeasured"])
                self.assertEqual([request.calls for request in requests], [1, 1])
                self.assertEqual([request.result[0].values for request in requests], [[value, value + 1] for value in expected])
                self.assertEqual(h.recorder._sequence, 2)
                self.assertEqual(h.executor.reusable[1:], (False, "isolated-complete-wave-equality-mismatch"))
                h.assert_trials_closed(self)
                forks, joins = len(h.forks), len(h.joined_calls)
                second = h.make(20, position=11); reused = h.executor(second)
                self.assertEqual(h.recorder._sequence, 2); self.assertEqual(len(h.forks), forks)
                self.assertEqual(len(h.joined_calls), joins); self.assertEqual([request.calls for request in second], [1, 1])
                self.assertEqual(reused["qualification"], "inferred-schedule-same-declared-range-new-values")
                self.assertEqual(reused["concurrentRejection"], "isolated-complete-wave-equality-mismatch")
                self.assertFalse(reused["freshEqualityMeasured"]); self.assertFalse(reused["speedupVerified"])

    def test_mismatch_with_source_rng_or_original_mutation_never_retries_actual_work(self):
        for cause in ("source", "rng", "frontier"):
            with self.subTest(cause=cause):
                h = self.harness(); requests = h.make()
                def corrupt(request):
                    if request.original or h.mode != "joined": return
                    request.result[0].values.append(99)
                    if cause == "source": h.source += 1
                    elif cause == "rng": h.rng += 1
                    else: requests[0].cache["activity"].append(99)
                h.hook = corrupt
                with self.assertRaisesRegex(RuntimeError, "source/policy/runtime changed|sampling RNG|frontier"):
                    h.executor(requests)
                self.assertEqual([request.calls for request in requests], [0, 0]); self.assertIsNone(h.executor.reusable)
                h.assert_trials_closed(self)

    def test_submitted_forward_errors_fail_closed_without_a_hidden_retry(self):
        scenarios = (("trial-serial", [0, 0]), ("trial-joined", [0, 0]),
            ("actual-joined", [1, 1]), ("actual-serial-fallback", [1, 0]))
        for scenario, expected_calls in scenarios:
            with self.subTest(scenario=scenario):
                h = self.harness(); requests = h.make()
                def fail(request):
                    if scenario == "actual-serial-fallback" and not request.original and h.mode == "joined":
                        request.result[0].values.append(99)
                    if ((scenario == "trial-serial" and not request.original and h.mode == "serial")
                            or (scenario == "trial-joined" and not request.original and h.mode == "joined")
                            or (scenario == "actual-joined" and request.original)
                            or (scenario == "actual-serial-fallback" and request.original)):
                        request.error = RuntimeError("inert submitted forward failed")
                h.hook = fail
                with self.assertRaisesRegex(RuntimeError, "inert submitted forward failed"): h.executor(requests)
                self.assertEqual([request.calls for request in requests], expected_calls)
                self.assertTrue(all(request.calls <= 1 for request in h.requests))
                self.assertIsNone(h.executor.reusable); h.assert_trials_closed(self)

    def test_trial_source_and_rng_changes_are_refused_without_retrying_actual_requests(self):
        for part in ("source", "rng"):
            with self.subTest(part=part):
                h = self.harness(); requests = h.make()
                def corrupt(request):
                    if request.original: return
                    if part == "source": h.source += 1
                    else: h.rng += 1
                h.hook = corrupt
                with self.assertRaisesRegex(RuntimeError, "source/policy/runtime changed|sampling RNG"): h.executor(requests)
                self.assertEqual([request.calls for request in requests], [0, 0]); h.assert_trials_closed(self)

    def test_qualification_cannot_mutate_borrowed_original_frontier(self):
        h = self.harness(); requests = h.make(); changed = False
        def corrupt(request):
            nonlocal changed
            if not request.original and not changed:
                changed = True; requests[0].window.values[0] += 100
        h.hook = corrupt
        with self.assertRaisesRegex(RuntimeError, "actual input/cache/invocation frontier"): h.executor(requests)
        self.assertEqual([request.calls for request in requests], [0, 0]); h.assert_trials_closed(self)

    def test_actual_consumer_still_must_match_complete_qualification(self):
        for cause in ("output", "rng"):
            with self.subTest(cause=cause):
                h = self.harness(); requests = h.make()
                def corrupt(request):
                    if not request.original: return
                    if cause == "output": request.result[0].values.append(99)
                    else: h.rng += 1
                h.hook = corrupt
                with self.assertRaisesRegex(RuntimeError, "actual Best Work consumer diverged"): h.executor(requests)
                self.assertEqual([request.calls for request in requests], [1, 1]); self.assertIsNone(h.executor.reusable)

    def test_same_declared_range_reuses_only_the_schedule_with_fresh_values(self):
        for joined_ns, expected_mode in ((80, "joined"), (400, "serial")):
            with self.subTest(mode=expected_mode):
                h = self.harness(joined_ns=joined_ns); first = h.make(); h.executor(first)
                old_outputs = [copy.deepcopy(request.result[0].values) for request in first]
                forks = len(h.forks); second = h.make(20, position=11); result = h.executor(second)
                self.assertEqual(h.recorder._sequence, 6); self.assertEqual(len(h.forks), forks)
                self.assertEqual(result["qualification"], "inferred-schedule-same-declared-range-new-values")
                self.assertFalse(result["freshEqualityMeasured"]); self.assertFalse(result["wholeSearchSpeedMeasured"])
                self.assertEqual([request.calls for request in second], [1, 1]); self.assertEqual(h.runs[-1][1], expected_mode)
                self.assertNotEqual([request.result[0].values for request in second], old_outputs)

    def test_changed_source_policy_geometry_code_budget_or_topology_requalifies(self):
        for field in ("source", "policy_version", "code", "budget", "topology", "range", "shape", "dtype"):
            with self.subTest(field=field):
                h = self.harness(); h.executor(h.make())
                options = {}
                if field == "range": options["position"] = 70
                elif field == "shape": options["shape"] = (1, 8)
                elif field == "dtype": options["dtype"] = "inert-i32"
                else: setattr(h, field, getattr(h, field) + 1)
                requests = h.make(30, **options); result = h.executor(requests)
                self.assertTrue(result["freshEqualityMeasured"]); self.assertEqual(h.recorder._sequence, 12)
                self.assertEqual([request.calls for request in requests], [1, 1])

    def test_inferred_schedule_still_refuses_process_rng_and_input_mutation(self):
        for cause in ("rng", "window", "cue"):
            with self.subTest(cause=cause):
                h = self.harness(); h.executor(h.make())
                requests = h.make(40, position=11)
                def corrupt(request):
                    if not request.original: return
                    if cause == "rng": h.rng += 1
                    else: getattr(request, cause).values.append(99)
                h.hook = corrupt
                with self.assertRaisesRegex(RuntimeError, "actual input|RNG|sampling|diverged"): h.executor(requests)
                self.assertEqual([request.calls for request in requests], [1, 1])

    def test_unsupported_or_unqualified_owner_falls_back_without_false_proof(self):
        for cause in ("no-flags", "device", "unknown", "manual-placement"):
            with self.subTest(cause=cause):
                h = self.harness(); h.executor(h.make())
                if cause == "no-flags": h.executor.flags = None
                if cause == "unknown": h.scope_unknown = True
                if cause == "manual-placement": h.brain._regional_execution = SimpleNamespace(active=True)
                requests = h.make(10, device="cuda" if cause == "device" else "cpu")
                result = h.executor(requests)
                self.assertTrue(result["concurrency"].startswith("serial-")); self.assertEqual(h.recorder._sequence, 6)
                self.assertFalse(result["speedupVerified"]); self.assertEqual([request.calls for request in requests], [1, 1])
                if cause == "unknown": self.assertIsNone(h.executor.reusable)

    def test_metadata_ram_is_lazy_and_refusal_runs_only_ordinary_serial_work(self):
        h = self.harness(); self.assertEqual(h.admissions, []); self.assertEqual(h.proof_constructions, []); h.denied = True
        requests = h.make(); result = h.executor(requests)
        self.assertEqual(result["concurrency"], "serial-qualification-metadata-admission")
        self.assertEqual(h.admissions[0][0], 262144); self.assertEqual(h.recorder._sequence, 0)
        self.assertEqual(h.joined_calls, []); self.assertEqual(h.forks, [])
        self.assertEqual(h.proof_constructions, [])
        self.assertEqual([request.calls for request in requests], [1, 1]); self.assertIsNone(h.executor.lease)

    def test_accelerator_backed_context_keeps_serial_owner_without_cpu_qualification(self):
        for device in ("cuda:0", "mps", "npu:0"):
            with self.subTest(device=device):
                h = self.harness()
                h.brain.working_attention_pager._retained_context_pools = [
                    {"executionDevice": "cpu"}, {"executionDevice": device}]
                requests = h.make(); result = h.executor(requests)
                self.assertEqual(result["concurrency"], "serial-accelerator-backed-context")
                self.assertFalse(result["speedupVerified"])
                self.assertEqual(h.admissions, []); self.assertEqual(h.proof_constructions, [])
                self.assertEqual(h.joined_calls, []); self.assertEqual(h.forks, [])
                self.assertEqual([request.calls for request in requests], [1, 1])

    def test_pause_before_or_between_trials_leaves_actual_requests_unstarted(self):
        for timing in ("before", "during"):
            with self.subTest(timing=timing):
                h = self.harness(); requests = h.make()
                if timing == "before": h.pause = True
                else: h.hook = lambda request: setattr(h, "pause", True) if not request.original else None
                self.assertTrue(h.executor(requests)["suspended"])
                self.assertEqual([request.calls for request in requests], [0, 0])
                self.assertTrue(all(not request.done and not request.running for request in requests))
                self.assertIsNone(h.executor.reusable); h.assert_trials_closed(self)

    def test_close_releases_metadata_and_blocks_later_schedule_reuse(self):
        h = self.harness(); h.executor(h.make()); self.assertEqual(len(h.leases), 1)
        self.assertFalse(h.leases[0].released); h.executor.close(); h.executor.close()
        self.assertTrue(h.leases[0].released); self.assertIsNone(h.executor.reusable)
        self.assertEqual(h.observation_retirements, 1); self.assertIsNone(h.executor.proof)
        requests = h.make()
        with self.assertRaisesRegex(RuntimeError, "closed"): h.executor(requests)
        self.assertEqual([request.calls for request in requests], [0, 0])


if __name__ == "__main__": unittest.main()
