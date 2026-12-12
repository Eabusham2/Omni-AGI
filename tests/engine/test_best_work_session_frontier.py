"""Current-source search-session frontier contracts over inert owners only.

AST-extracts production control/cursor code and the three precise generator
handoff blocks. It does not import Torch, a neural module, or a checkpoint.
Tensor-shaped Python values are only counters/identity fixtures, not numeric
inference or equivalence proof. No scheduler implementation is replaced here.
"""
from __future__ import annotations

import ast
import copy
import math
import sys
import types
import unittest
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"


@dataclass(frozen=True)
class Device:
    type: str = "cpu"


class Values:
    """Only structural operations consumed by the extracted cursor code."""
    def __init__(self, values, dtype="long"):
        self.values = copy.deepcopy(values)
        self.dtype, self.device = dtype, Device()
        self.ndim = 2 if values and isinstance(values[0], list) else 1
        self.shape = (len(values), len(values[0])) if self.ndim == 2 else (len(values),)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            rows, columns = key
            selected = self.values[rows]
            if isinstance(rows, int):
                return Values(selected[columns], self.dtype)
            return Values([row[columns] for row in selected], self.dtype)
        return Values(self.values[key], self.dtype)

    def detach(self): return self
    def clone(self): return Values(self.values, self.dtype)
    def numel(self): return math.prod(self.shape)
    def element_size(self): return 8 if self.dtype == "long" else 1
    def min(self): return min(min(row) for row in self.values) if self.ndim == 2 else min(self.values)


TORCH = SimpleNamespace(Tensor=Values, long="long", uint8="uint8",
    equal=lambda left, right: left.values == right.values,
    no_grad=lambda: (lambda function: function))


def source_tree(name):
    return ast.parse((CORE / name).read_text(encoding="utf-8"), filename=str(CORE / name))


def compile_nodes(nodes, namespace, name):
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    body.extend(copy.deepcopy(nodes))
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), name, "exec"), namespace)


def declarations(name, namespace, allowed=None):
    nodes = [node for node in source_tree(name).body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    if allowed is not None:
        nodes = [node for node in nodes if getattr(node, "name", None) in allowed]
    compile_nodes(nodes, namespace, str(CORE / name))


FRAME = {"ContextVar": ContextVar, "contextmanager": contextmanager}
declarations("generation_invocation.py", FRAME)
CURSOR = {"dataclass": dataclass, "torch": TORCH, "math": math}
declarations("generation_cursor.py", CURSOR, {"NativeGenerationCursor", "NativeGenerationSuspended"})
CURSOR["__package__"] = "_frontier_test"
Cursor, Suspended = CURSOR["NativeGenerationCursor"], CURSOR["NativeGenerationSuspended"]
CONTROL = {"torch": TORCH, "nullcontext": nullcontext, "NativeGenerationSuspended": Suspended,
    **{name: FRAME[name] for name in ("GenerationInvocation", "GenerationMetadataOwner", "GENERATION_FIELDS")}}
declarations("cooperative_generation.py", CONTROL)
CONTROL["__package__"] = "_frontier_test"
Session = CONTROL["CooperativeNativeGeneration"]
FRONTIER = {"dataclass": dataclass, "torch": TORCH, "math": math, "NativeGenerationCursor": Cursor,
    "close_generation_snapshot": FRAME["close_generation_snapshot"],
    "ContextVar": ContextVar, "contextmanager": contextmanager}
declarations("best_work.py", FRONTIER, {"close_frozen_search_session"})
declarations("residual_loop.py", FRONTIER)
declarations("best_work_layer_loop.py", FRONTIER, {"requested_layer_loop_policy"})
declarations("best_work_frontier.py", FRONTIER)
SearchCursor = FRONTIER["NativeSearchCursor"]

GENERATOR = next(node for node in ast.walk(source_tree("model.py"))
    if isinstance(node, ast.FunctionDef) and node.name == "_generate_scoped_iter_impl")
RESUME = next(node for node in GENERATOR.body if isinstance(node, ast.If)
    and ast.unparse(node.test) == "resume_cursor is not None")
PRE_FORWARD = next(node for node in ast.walk(GENERATOR) if isinstance(node, ast.If)
    and ast.unparse(node.test) == "_frontier_owner is not None")
ACTIVITY_PAUSE = next(node for node in ast.walk(GENERATOR) if isinstance(node, ast.ExceptHandler)
    and isinstance(node.type, ast.Name) and node.type.id == "NativeActivitySuspended")


class Lease:
    def __init__(self, failures=0): self.failures, self.attempts, self.releases = failures, 0, 0
    def close(self):
        self.attempts += 1
        if self.failures:
            self.failures -= 1
            raise OSError("inert release refused")
        self.releases += 1


class Request(Lease):
    def __init__(self, failures=0):
        super().__init__(failures)
        self.running = self.done = self.closed = False
        self.executions = 0
    def close(self):
        if self.closed: return
        if self.running: raise RuntimeError("inert forward must join")
        super().close()
        self.closed = True


class RandomState:
    def __init__(self): self.state = Values([7, 11, 13], "uint8")
    def get_state(self): return self.state
    def set_state(self, state): self.state = state


class Owner(FRAME["GenerationMetadataOwner"]):
    pass


class Decoder(Owner):
    """Not a model: only exact production control handoff blocks execute."""
    def __init__(self, mode="pre-forward"):
        self.config = SimpleNamespace(max_seq_len=16)
        self._modules = {}
        self.region = Owner()
        self.last_generation_stop_reason = "public-root"
        self.last_generation_observations = [{"public": [1]}]
        self.region.last_generation_stop_reason = "public-region"
        self.mode, self.entered, self.iterator_closes = mode, 0, 0
        self.cache, self.request, self.random = Lease(), Request(), RandomState()
        self.received_options = []
        self.resumed = None

    def modules(self): return iter((self, self.region))
    def named_modules(self): return iter((("", self), ("regions.0", self.region)))
    def _working_pager(self): return None

    def context(self, input_ids, options):
        return {"self": self, "input_ids": input_ids, "generated": Values([[3, 4, 5]]),
            "memory_bias": object(), "inference_cache": self.cache, "entropies": [.5],
            "generator": self.random, "text_boundaries": None, "last_text_boundary": 3,
            "emission_start": 2, "token_budget": 4, "resumed_conditioning": {"owned": "binding"},
            "window_start": 0, "exact_context_tokens": None, "exact_context_proof": None,
            "connected_standard": False, "acceleration_enabled": lambda: False, "_DecoderInferenceCache": Lease,
            "sampling_options": {"seed": options["seed"], "temperature": options["temperature"], "token_budget": 4,
                "context_capacity": 16}, "NativeGenerationCursor": Cursor,
            "NativeGenerationSuspended": Suspended, "_frontier_owner": options.get("_frontier_owner"),
            "_cache_owner": options["_cache_owner"]}

    def _generate_scoped_iter(self, input_ids, **options):
        # Iterator creation itself must not execute any decoder work.
        self.received_options.append(options)
        def iterate():
            self.entered += 1
            state = self.context(input_ids, options)
            try:
                if options.get("resume_cursor") is not None:
                    state["resume_cursor"] = options["resume_cursor"]
                    compile_nodes([RESUME], state, "production-resume-cursor-handoff")
                    self.resumed = state
                    yield {"step": 1, "internal": True}
                    return (state["generated"], state["entropies"])
                self.last_generation_stop_reason = "private-root"
                self.last_generation_observations = [{"branch": [options["seed"]]}]
                self.region.last_generation_stop_reason = "private-region"
                self.region.last_region_activity = {"paths": [2, 7]}
                options["_cache_owner"][0] = self.cache
                if self.mode == "completed":
                    yield {"step": 0, "entropy": .5, "logProbability": -.25}
                    return (state["generated"], state["entropies"])
                if self.mode == "activity":
                    state.update(step=1, token=Values([[65]]), selected_log_probability=-.4,
                        entropy_value=.5, speech_rng_state=self.random.get_state())
                    compile_nodes(ACTIVITY_PAUSE.body, state, "production-pending-activity-capture")
                compile_nodes([PRE_FORWARD], state, "production-pre-forward-capture")
                try:
                    yield {"step": 1, "internal": True, "forwardRequest": self.request}
                finally:
                    self.request.close()
            finally:
                self.iterator_closes += 1
        return iterate()


def new_session(decoder=None, **options):
    decoder = decoder or Decoder()
    return Session(decoder, Values([[3, 4]]), staged_forwards=True, seed=23,
        temperature=.65, **options)


def scheduler():
    return {"format": "omni-best-work-scheduler", "version": 1, "seed": 23,
        "ordinaryTemperature": .65, "normalizedEntropy": .5, "explorationBudget": 4,
        "desired": 1, "nextIndex": 1, "rounds": 1, "admissionPaused": False,
        "exploredTemperatures": [], "completed": [], "failures": [], "earlyStopped": [],
        "roundEvents": {}, "roundStarted": False, "execution": {}}


class BestWorkSessionFrontierTests(unittest.TestCase):
    def setUp(self):
        routes = patch.dict(sys.modules, {
            "_frontier_test.standard_connected_runtime": SimpleNamespace(connected_standard_routes=lambda _: ()),
            "_frontier_test.standard_connected_learning": SimpleNamespace(has_standard_learning_owners=lambda _: False)})
        routes.start()
        self.addCleanup(routes.stop)

    def test_queued_pre_forward_freezes_exact_cursor_without_execution(self):
        decoder = Decoder()
        session = new_session(decoder)
        event = session.advance()
        cursor = session._frontier_owner[0]
        snapshot = session.freeze()
        self.assertIs(event["forwardRequest"], decoder.request)
        self.assertIs(snapshot["cursor"], cursor)
        self.assertIs(cursor.cache, decoder.cache)
        self.assertIsNone(session.cache_owner[0])
        self.assertEqual(decoder.cache.releases, 0)
        self.assertEqual(decoder.request.executions, 0)
        self.assertEqual(decoder.entered, 1)
        self.assertTrue(session.closed)
        self.assertTrue(decoder.request.closed)
        with self.assertRaisesRegex(RuntimeError, "second copy"):
            session.freeze()
        cursor.close()
        self.assertEqual(decoder.cache.releases, 1)

    def test_activity_suspension_transfers_pending_sample_cache_and_rng(self):
        decoder = Decoder("activity")
        session = new_session(decoder)
        with self.assertRaises(Suspended) as raised: session.advance()
        cursor = raised.exception.cursor
        self.assertIs(session.suspended_cursor, cursor)
        self.assertIs(session.freeze()["cursor"], cursor)
        self.assertTrue(session.closed)
        self.assertIsNone(session.cache_owner[0])
        self.assertEqual(cursor.pending_activity["token"].values, [[65]])
        self.assertEqual(cursor.pending_activity["logProbability"], -.4)
        self.assertIs(cursor.pending_activity["speechRngState"], decoder.random.state)
        self.assertEqual(decoder.cache.releases, 0)
        cursor.validate(session.input_ids, cursor.options)
        cursor.close()
        self.assertEqual(decoder.cache.releases, 1)

    def test_restore_constructor_and_first_advance_keep_exact_private_state(self):
        decoder = Decoder("activity")
        original = new_session(decoder)
        original.log_probabilities[:] = [-.75, -.25]
        with self.assertRaises(Suspended): original.advance()
        snapshot = original.freeze()
        cursor = snapshot["cursor"]
        pending, rng = cursor.pending_activity, cursor.rng_state
        restored = new_session(decoder, restored=snapshot)
        self.assertEqual(decoder.entered, 1)  # No replay during construction.
        self.assertIs(restored.options["resume_cursor"], cursor)
        self.assertEqual(restored.options["seed"], 23)
        self.assertEqual(restored.log_probabilities, [-.75, -.25])
        self.assertEqual(restored.metadata["last_generation_stop_reason"], "private-root")
        self.assertEqual(restored.regional_metadata[id(decoder.region)]["last_region_activity"], {"paths": [2, 7]})
        snapshot["invocation"]["regions.0"]["last_region_activity"]["paths"].append(9)
        self.assertEqual(restored.regional_metadata[id(decoder.region)]["last_region_activity"], {"paths": [2, 7]})
        self.assertEqual(decoder.last_generation_stop_reason, "public-root")
        self.assertEqual(decoder.region.last_generation_stop_reason, "public-region")
        restored.advance()
        self.assertIs(decoder.resumed["pending_activity"], pending)
        self.assertIs(decoder.random.state, rng)
        self.assertIs(restored.cache_owner[0], decoder.cache)
        self.assertIsNone(cursor.cache)
        self.assertIsNone(cursor.pending_activity)
        cursor.close()
        self.assertEqual(decoder.cache.releases, 0)
        restored.close()
        self.assertEqual(decoder.cache.releases, 1)

    def test_completed_branch_freezes_result_without_cursor_or_replay(self):
        decoder = Decoder("completed")
        session = new_session(decoder)
        session.advance(); session.advance()
        self.assertTrue(session.done and session.closed)
        snapshot = session.freeze()
        self.assertIsNone(snapshot["cursor"])
        self.assertIs(snapshot["result"], session.result)
        self.assertEqual(snapshot["logProbabilities"], [-.25])
        self.assertEqual(decoder.cache.releases, 1)
        restored = new_session(decoder, restored=snapshot)
        self.assertIsNone(restored.advance())
        self.assertNotIn("resume_cursor", restored.options)
        self.assertEqual(decoder.entered, 1)
        self.assertEqual(restored.mean_log_probability, -.25)
        restored.close()

    def test_join_guards_do_not_detach_a_running_or_completed_request(self):
        for state in ("running", "done"):
            with self.subTest(state=state):
                decoder = Decoder(); session = new_session(decoder); session.advance()
                setattr(decoder.request, state, True)
                with self.assertRaisesRegex(RuntimeError, "activity boundary"): session.freeze()
                self.assertIsNone(session.suspended_cursor)
                self.assertIs(session.cache_owner[0], decoder.cache)
                if state == "running":
                    with self.assertRaisesRegex(RuntimeError, "join"): session.close()
                    self.assertEqual(decoder.iterator_closes, 0)
                self.assertEqual(decoder.cache.releases, 0)
                setattr(decoder.request, state, False)
                session.close()
                self.assertEqual(decoder.cache.releases, 1)

    def test_session_close_retries_cache_and_keeps_completed_cleanup_once(self):
        decoder = Decoder(); decoder.cache.failures = 1
        session = new_session(decoder); session.advance()
        with self.assertRaisesRegex(OSError, "release refused"): session.close()
        self.assertFalse(session.closed)
        self.assertIs(session.cache_owner[0], decoder.cache)
        self.assertIsNone(session.pending_forward)
        session.close(); session.close()
        self.assertTrue(session.closed)
        self.assertEqual(decoder.cache.attempts, 2)
        self.assertEqual(decoder.cache.releases, 1)
        self.assertEqual(decoder.request.releases, 1)
        self.assertEqual(decoder.iterator_closes, 1)

    def test_session_close_preserves_failed_request_after_iterator_unwinds(self):
        decoder = Decoder(); decoder.request.failures = 2
        session = new_session(decoder); session.advance()
        with self.assertRaisesRegex(OSError, "release refused"): session.close()
        self.assertFalse(session.closed)
        self.assertIs(session.pending_forward, decoder.request)
        self.assertIsNone(session.cache_owner[0])
        session.close()
        self.assertTrue(session.closed)
        self.assertEqual(decoder.request.releases, 1)
        self.assertEqual(decoder.cache.releases, 1)

    def test_search_frontier_validates_original_branch_seed_and_log_probabilities(self):
        decoder = Decoder(); session = new_session(decoder); session.advance()
        state = session.freeze(); state["logProbabilities"] = [-.2, -.4]
        row = {"spec": {"index": 0, "seed": 23, "temperature": .65, "ordinary": True},
            "session": state, "metadata": {"private": "kept"}}
        frontier = SearchCursor(session.input_ids, scheduler(), [row])
        self.assertIs(frontier.validate(), frontier)
        self.assertEqual(frontier.minimum_context_tokens(), 3)
        row["spec"]["seed"] = 24
        with self.assertRaisesRegex(ValueError, "identity"): frontier.validate()
        row["spec"]["seed"] = 23
        state["logProbabilities"] = [.1]
        with self.assertRaisesRegex(ValueError, "activity"): frontier.validate()
        frontier.close()

    def test_only_control_is_extracted_no_neural_modules_are_imported(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("omni_core.model", sys.modules)
        self.assertNotIn("omni_core.execution_checkpoint", sys.modules)


if __name__ == "__main__": unittest.main()
