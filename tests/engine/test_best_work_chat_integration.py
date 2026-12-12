"""Actual chat coordinator over inert owners, no Torch/model/checkpoint import."""
from __future__ import annotations

import ast
import copy
import re
import threading
import time
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from omni_core.acceleration import acceleration_enabled, acceleration_scope
from omni_core.best_work import (BranchSpec, BestWorkRetirement, BestWorkSearchPaused as Paused, best_work_context_slots,
    close_frozen_search_session, run_best_work, select_candidate)
from omni_core.best_work_cleanup import (BestWorkCleanupPending, close_best_work_boundary, keep_best_work_retirement,
    pending_best_work_retirements, retry_best_work_retirements)
from omni_core.chat_self_wait import self_wait_requested, finalize_self_wait_chat
from omni_core.cooperative_generation import CooperativeNativeGeneration as NativeSession
from omni_core.generation_invocation import close_generation_snapshot
from omni_core.best_work_boundary import (PrivateEffectBoundary, SelectedEffectBoundary, SelectedReplayWitness,
    best_work_episode_id, executable_action)
from omni_core.best_work_round import advance_staged_round
from omni_core.best_work_feedback import defer_best_work_feedback, has_pending_best_work_feedback
from omni_core.best_work_synthesis import best_work_synthesis_cue
from omni_core.best_work_layer_loop import best_work_layer_loop_policy
from omni_core.chat_branch_steering import (BranchSteeringEpisode, DirectionSweep, attach_selected_directions,
    begin_branch_steering, bind_branch_steering, checked_retained_broadcasts)


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"


class Tensor:
    def __init__(self, values): self.values, self.shape = list(values), (1, len(values))
    def numel(self): return len(self.values)
    def element_size(self): return 8
    def __getitem__(self, key): return Tensor(self.values[key[1]])
    def detach(self): return self
    def cpu(self): return self
    def reshape(self, *_shape): return self
    def tolist(self): return self.values


class Ledger:
    def __init__(self, actions=()):
        self.actions = {str(index): action for index, action in enumerate(actions)}
        self.effect_fingerprints = set(self.actions)
    @classmethod
    def from_suspension_state(cls, state, _turn): return cls(state["actions"])
    def suspension_state(self): return {"actions": list(self.actions.values())}
    def register(self, action, **_options):
        key = str(len(self.actions))
        self.actions[key] = action
        self.effect_fingerprints.add(key)
        return action


class SearchCursor:
    def __init__(self, prompt, scheduler, branches):
        self.prompt, self.scheduler, self.branches = prompt, scheduler, branches
        self.releases, self.closed, self.validated = [], False, False
    def hold_releases(self, values): self.releases = list(values); return self
    def validate(self): self.validated = True
    def close(self):
        while self.releases:
            self.releases[-1]()
            self.releases.pop()
        self.closed = True


class Session:
    mean_log_probability = -.2
    stop_reason = "learned-boundary"
    concurrent_metadata_safe = True
    def __init__(self, decoder, prompt, **options):
        self.decoder, self.options, self.result = decoder, options, (Tensor([1, 2, 3, 4, 7]), [.2])
        self.done, self.closed = True, False
        self.emitted_token_ids = [7]
        self.metadata = {"last_generation_layer_loop": {"finiteAnchorFallbacks": 0}}
        decoder.sessions.append(self)
    def freeze(self): return {"done": True, "cursor": None, "result": self.result}
    def layer_loop_evidence(self):
        return {"scope": "private-candidate", "owners": {"regions.0.decoder": {"windows": 1}}, "correctnessProven": False}
    def close(self): self.closed = True


class Executor:
    def __init__(self, brain, **_options): self.brain = brain; brain.executors.append(self)
    def close(self): self.closed = True


def coordinator(namespace):
    namespace.update(__name__="omni_core._inert_search_coordinator", __package__="omni_core")
    tree = ast.parse((CORE / "best_work_chat.py").read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_search_chat")
    prefix = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "selected_replay_prefix_length")
    standard_scope = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "standard_selected_replay_scope")
    class RemoveImports(ast.NodeTransformer):
        def visit_ImportFrom(self, node): return None
    function = RemoveImports().visit(function)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[standard_scope, prefix, function], type_ignores=[])), "extracted-search-chat", "exec"), namespace)
    return namespace["run_search_chat"]


class Fixture:
    def __init__(self):
        self.releases, self.dispatched, self.progress, self.saves = [], [], [], []
        self.pause, self.after_admit = False, None
        self.branch_index = 0
        self.brain = types.SimpleNamespace()
        brain = self.brain
        def reserve(_size, _purpose): return types.SimpleNamespace(release=lambda: self.releases.append(1))
        brain.resource_policy = types.SimpleNamespace(reserve_ram=reserve)
        brain.executors = []
        brain.decoder = types.SimpleNamespace(_modules={}, blocks=range(4), sessions=[], last_generation_stop_reason="learned-boundary",
            modules=lambda: (), train=lambda value: setattr(brain, "training", value))
        def generate(_prompt, **options):
            self.dispatched.append(options)
            return Tensor([1, 2, 3, 4, 7]), [.2]
        brain.decoder.generate = generate
        brain.tokenizer = types.SimpleNamespace(decode=lambda _tokens: "inert output")
        brain._materialized_tool_action_matches_schema = lambda _schemas, _action: True
        brain._select_structured_actions = lambda *_args, **_kwargs: ({}, [])
        brain._generation_observation_callback = lambda *_args, **_kwargs: None
        self.activity_options = []
        self.feedback = []
        def activity(**options):
            self.activity_options.append(options)
            return types.SimpleNamespace(suspension_state=lambda: {"decisionIndex": 3})
        brain._generation_activity_callback = activity
        brain._finish_chat_continuation = lambda context, **_options: context
        self.context = {"prompt_ids": Tensor([1, 2, 3, 4]), "turn_id": "turn", "recalled": [],
            "experience": {"idea_id": "idea"}, "seed": 7, "generation_tokens": 3, "action_state": {},
            "proposed_actions": [{"kind": "talk"}], "normalized_tools": [], "clean": "hello",
            "ponder_steps": 0, "generation_started_at": time.perf_counter(), "decoder_training_before_generation": False,
            "best_work_trace": {}, "language_action_logits": 1., "internal_action_logits": 1.,
            "native_ponder_trace": {"activated": False}, "ponder_activity_vector": None, "ponder_activity_passes": 0}
        self.bias = Tensor([0, 0, 0])
        self.state = {"canonicalLedger": {"actions": []}, "internalMemory": self.bias, "actionCue": self.bias,
            "organicNoise": .1, "initialSearchEntropy": .5, "ordinaryTemperature": .65,
            "explorationBudget": 4, "topK": 40, "nativePonderAction": None}
        self.scope = {"copy": copy, "re": re, "time": time, "self_wait_requested": self_wait_requested,
            "acceleration_enabled": acceleration_enabled, "best_work_context_slots": best_work_context_slots,
            "finalize_self_wait_chat": finalize_self_wait_chat,
            "torch": types.SimpleNamespace(no_grad=nullcontext,
            equal=lambda a, b: a.values == b.values), "F": None, "run_best_work": self.search,
            "select_candidate": select_candidate, "best_work_synthesis_cue": best_work_synthesis_cue,
            "BestWorkSearchPaused": Paused, "NativeSearchCursor": SearchCursor, "BestWorkWaveExecutor": Executor,
            "BestWorkRetirement": BestWorkRetirement, "retry_best_work_retirements": retry_best_work_retirements,
            "keep_best_work_retirement": keep_best_work_retirement, "close_best_work_boundary": close_best_work_boundary,
            "close_generation_snapshot": close_generation_snapshot,
            "chat_output_finalization_origin": lambda _brain: None,
            "begin_branch_steering": begin_branch_steering, "best_work_episode_id": best_work_episode_id,
            "checked_retained_broadcasts": checked_retained_broadcasts,
            "DirectionSweep": DirectionSweep, "attach_selected_directions": attach_selected_directions,
            "PrivateEffectBoundary": PrivateEffectBoundary, "SelectedEffectBoundary": SelectedEffectBoundary,
            "SelectedReplayWitness": SelectedReplayWitness,
            "executable_action": executable_action,
            "CooperativeNativeGeneration": Session, "NativeGenerationSuspended": type("Suspended", (Exception,), {}),
            "NativeActionEmissionLedger": Ledger, "NeuralStateResourcePause": type("Pressure", (Exception,), {}),
            "RecalledIdSequence": lambda *_args, **_kwargs: types.SimpleNamespace(), "BestWorkControlFlags": type("Flags", (), {}),
            "best_work_feedback_bias": lambda _owner, bias: (self.feedback.append(("pass", bias)), bias)[1],
            "defer_best_work_feedback": lambda _owner: self.feedback.append(("deferred",)),
            "has_pending_best_work_feedback": has_pending_best_work_feedback,
            "finish_text_best_work_feedback": lambda _owner, bias, activity, *, interrupted:
                self.feedback.append(("ended", len(self.dispatched), bias, activity, interrupted)),
            "reply_stage": lambda *_args: nullcontext(), "advance_staged_round": None,
            # This coordinator fixture owns only inert list-backed tokens. It
            # checks the materialization join, not real output-byte admission.
            "chat_branch_output_materialization": lambda *_args, **_kwargs: nullcontext(
                types.SimpleNamespace(materialized=lambda _value: None)),
            "has_standard_learning_owners": lambda _decoder: False,
            "take_standard_contribution": lambda _tensor: None,
            "emit_registered_action": lambda callback, action: callback("action", action), "ChatGenerationCancelled": RuntimeError,
            "BranchSpec": BranchSpec, "best_work_layer_loop_policy": best_work_layer_loop_policy}
        self.run = coordinator(self.scope)
        self.scope["run_search_chat"] = self.run
    def search(self, **options):
        self.search_options = options
        specification = types.SimpleNamespace(index=self.branch_index, seed=7 + self.branch_index * 7919,
            temperature=.65, ordinary=self.branch_index == 0)
        row = None if options["restored"] is None else options["restored"]["branches"][0]
        opened = options["start"](specification, row) if row else options["start"](specification)
        session, metadata, release = opened
        if self.after_admit is not None: self.after_admit(options)
        if self.pause:
            frozen = options["freeze"](specification, session, metadata)
            raise Paused({"inert": True}, [{"spec": vars(specification), **frozen}], [release])
        try:
            candidate = options["finish"](specification, session, metadata)
            candidate.update(uncalibratedSupport=.5, temperature=.65, index=specification.index,
                ordinary=specification.ordinary, meanLogProbability=session.mean_log_probability,
                verification={"status": "unverified"})
            return {"interrupted": None, "candidates": [candidate], "selected": 0}
        finally:
            session.close(); release()
    def save(self, context, cursor, continuation):
        self.saves.append((context, cursor, continuation))
        return {"suspended": True}
    def call(self, **options): return self.run(self.brain, self.context, self.state, **options)


class BestWorkChatIntegrationTests(unittest.TestCase):
    def test_completed_auto_search_reports_end_to_the_model_only_after_validated_replay(self):
        case = Fixture()
        case.context["best_work_trace"]["searchActivated"] = True
        case.call(stream_callback=lambda *_args: None)
        self.assertEqual(len(case.feedback), 1)
        event, replay_count, bias, activity, interrupted = case.feedback[0]
        self.assertEqual((event, replay_count, interrupted), ("ended", 1, False))
        self.assertIs(bias, case.bias)
        self.assertIs(activity, case.dispatched[0]["activity_callback"])

    def test_stop_during_the_selected_replay_defers_end_notice_without_any_extra_model_read(self):
        case = Fixture()
        case.context["best_work_trace"]["searchActivated"] = True
        stopped = False

        def generate(_prompt, **_options):
            nonlocal stopped
            stopped = True
            return case.context["prompt_ids"], []

        case.brain.decoder.generate = generate
        with self.assertRaisesRegex(RuntimeError, "generation was cancelled"):
            case.call(stream_callback=lambda *_args: None, cancel_check=lambda: stopped)
        self.assertEqual(case.feedback, [("deferred",)])

    def test_steer_at_the_selected_handoff_does_not_reuse_a_prior_turns_exact_memory(self):
        case = Fixture()
        case.brain.decoder.last_generation_exact_memory_context = [self.exact_memory_proof(1)]
        result = case.call(stream_callback=lambda *_args: None, steer_check=lambda: True)
        self.assertFalse(case.dispatched)
        self.assertTrue(result["private_generation_steered"])
        self.assertEqual(result["generated"].values, [1, 2, 3, 4])

    def test_inflight_directions_reconsider_ready_drafts_before_selection(self):
        case = Fixture()
        case.state["explorationBudget"] = 1
        episode = BranchSteeringEpisode("episode", threading.Lock())
        attempts, receipts = [], []
        case.scope.update(begin_branch_steering=lambda *_args, **_kw: episode,
            run_best_work=run_best_work, advance_staged_round=advance_staged_round)

        class Bias(Tensor):
            def __add__(self, vector): return Bias(self.values + vector.values)
        case.state["internalMemory"] = Bias([])
        case.brain.memory = types.SimpleNamespace(vector_for_text=lambda text: Bias([text]))
        case.brain._idea_model_vector = case.brain.idea_adapter = lambda value: value
        case.scope["F"] = types.SimpleNamespace(normalize=lambda value, **_kw: value)
        case.brain.resource_policy.reserve_ram = lambda _size, purpose: (nullcontext() if "direction" in purpose
            else types.SimpleNamespace(release=lambda: case.releases.append(1)))
        case.brain.tokenizer.decode = lambda values: " ".join(map(str, values))

        class Draft(Session):
            def __init__(self, decoder, prompt, **options):
                super().__init__(decoder, prompt, **options)
                self.done = False
                self.input_ids = prompt
                self.index = 0 if options["seed"] == 7 else 1
                self.log_probabilities = []
            def advance(self):
                callback = self.options["activity_callback"].apply_best_work_directions
                actual = callback(self.options["memory_bias"], 0)
                attempts.append((self.index, [] if actual is None else actual.values))
                if len(attempts) == 1:  # Mid-forward; no more polls before Done.
                    receipts.append(episode.offer(0, "target zero"))
                if len(attempts) == 2:  # One draft finished; another is in flight.
                    receipts.append(episode.offer(None, "all candidates"))
                self.done = True
                self.log_probabilities = [-.2]
                self.emitted_token_ids = [7]
                self.result = Tensor(self.input_ids.values + self.emitted_token_ids), [.2]
                return {"step": 0, "entropy": .2, "terminal": True}

        case.scope["CooperativeNativeGeneration"] = Draft
        result = case.call()
        self.assertEqual(receipts, [True, True])
        self.assertEqual(attempts, [(0, []), (1, []), (0, ["target zero", "all candidates"]), (1, ["all candidates"])])
        self.assertEqual(result["best_work_trace"]["totalCandidateTokens"], 4)
        self.assertEqual(result["best_work_trace"]["admittedBranches"], 2)
        self.assertEqual(len(case.releases), 4)
        self.assertFalse(episode.offer(0, "already selected"))

    def test_saved_broadcast_reaches_a_branch_first_admitted_after_restore(self):
        case = Fixture()
        case.state.update(initialSearchEntropy=.3, explorationBudget=5)
        owner, lock = types.SimpleNamespace(best_work_episode=None), threading.RLock()
        seen = {}

        class Bias(Tensor):
            def __add__(self, vector): return Bias(self.values + vector.values)

        case.state["internalMemory"] = Bias([])
        case.brain.memory = types.SimpleNamespace(vector_for_text=lambda text: Bias([text]))
        case.brain._idea_model_vector = case.brain.idea_adapter = lambda value: value
        case.scope.update(run_best_work=run_best_work, advance_staged_round=advance_staged_round,
            F=types.SimpleNamespace(normalize=lambda value, **_kw: value))
        reserve = case.brain.resource_policy.reserve_ram
        case.brain.resource_policy.reserve_ram = lambda size, purpose: (nullcontext() if "direction" in purpose
            else reserve(size, purpose))
        case.brain.tokenizer.decode = lambda values: " ".join(map(str, values))

        class Draft(Session):
            def __init__(self, decoder, prompt, **options):
                super().__init__(decoder, prompt, **options)
                saved = options.get("restored") or {}
                self.input_ids, self.done = prompt, False
                self.index = (options["seed"] - 7) // 7919
                self.bias = saved.get("bias", options["memory_bias"])
                self.emitted_token_ids = list(saved.get("tokens", ()))
                self.log_probabilities = [-.2] * len(self.emitted_token_ids)

            def advance(self):
                step = len(self.emitted_token_ids)
                applied = self.options["activity_callback"].apply_best_work_directions(self.bias, step)
                if applied is not None: self.bias = applied
                seen[self.index, step] = tuple(self.bias.values)
                self.emitted_token_ids.append(7 + self.index)
                self.log_probabilities.append(-.2)
                self.done = step == 1
                if self.done: self.result = (Tensor(self.input_ids.values + self.emitted_token_ids), [.2, .2])
                return {"step": step, "entropy": .2, "terminal": self.done}

            def freeze(self):
                self.close()
                return {"done": False, "cursor": None, "result": None, "bias": self.bias, "tokens": list(self.emitted_token_ids)}

        case.scope["CooperativeNativeGeneration"] = Draft
        admitted = []
        def emit(_kind, progress):
            if not admitted and progress["active"]:
                episode = owner.best_work_episode
                admitted.append(progress["admittedBranches"])
                self.assertTrue(episode.offer(None, "all drafts"))
                self.assertTrue(episode.offer(0, "only ordinary"))

        with bind_branch_steering(owner, lock, owner_check=lambda: True):
            self.assertEqual(case.call(stream_callback=emit, suspension_check=lambda: len(seen) == 5,
                suspend_callback=case.save), {"suspended": True})
        values, cursor, continuation = case.saves[0]
        self.assertEqual(admitted, [5])
        self.assertEqual(seen[0, 0], ("all drafts", "only ordinary"))
        with bind_branch_steering(owner, lock, owner_check=lambda: True):
            result = case.run(case.brain, values, continuation["state"], restored=cursor)
        self.assertEqual(result["best_work_trace"]["admittedBranches"], 6)
        self.assertEqual(seen[0, 1], ("all drafts", "only ordinary"))
        self.assertEqual([seen[index, 1] for index in range(1, 5)], [("all drafts",)] * 4)
        self.assertEqual(seen[5, 0], ("all drafts",), "the newly admitted draft lost the saved broadcast")

    def check_fresh_broadcast_before_first_token(self, *, after_admission):
        case = Fixture()
        episode = BranchSteeringEpisode("episode", threading.Lock())
        original_search = case.search
        observed = []

        def probe(**options):
            if not after_admission:
                self.assertTrue(episode.offer(None, "change the plan"))
            spec = types.SimpleNamespace(index=1, seed=7926, temperature=.65, ordinary=False)
            session, metadata, release = options["start"](spec)
            try:
                if after_admission:
                    self.assertIsNotNone(metadata["effect"].action)
                    self.assertTrue(episode.offer(None, "change the plan"))
                callback = session.options["activity_callback"].apply_best_work_directions
                bias = callback(case.bias, 0)
                observed.append((metadata["effect"].action, list(metadata["ledger"].actions.values()), bias))
                return original_search(**options)
            finally:
                session.close()
                release()

        case.scope.update(run_best_work=probe, begin_branch_steering=lambda *_args, **_kw: episode,
            F=types.SimpleNamespace(normalize=lambda value, **_kw: value))
        case.context["proposed_actions"] = [{"kind": "tool", "toolId": "read_file"}]
        case.brain.memory = types.SimpleNamespace(vector_for_text=lambda text: [text])
        case.brain._idea_model_vector = case.brain.idea_adapter = lambda value: value
        class Bias(Tensor):
            def __add__(self, cue): return self.values + cue
        case.bias = case.state["internalMemory"] = Bias([])
        reserve = case.brain.resource_policy.reserve_ram
        case.brain.resource_policy.reserve_ram = lambda size, purpose: (nullcontext() if "direction" in purpose
            else reserve(size, purpose))
        # Keep the replay fixture's output independent of the direction probe.
        case.brain.idea_adapter = lambda value: Tensor(value)
        case.call()
        effect, private_actions, bias = observed[0]
        self.assertIsNone(effect, "late branch kept a stale private tool")
        self.assertFalse(private_actions)
        self.assertEqual(bias.values, ["change the plan"])

    def test_fresh_broadcast_reaches_late_branch_before_copied_pre_speech_tool(self):
        self.check_fresh_broadcast_before_first_token(after_admission=False)

    def test_fresh_broadcast_reaches_already_admitted_branch_before_its_first_token(self):
        self.check_fresh_broadcast_before_first_token(after_admission=True)

    def test_second_private_pass_reuses_selected_draft_as_conditioning_then_streams_once(self):
        case = Fixture()
        case.state["refinementPass"] = 1
        case.scope["F"] = types.SimpleNamespace(normalize=lambda value, **_kwargs: value)
        case.brain.memory = types.SimpleNamespace(vector_for_text=lambda text: (self.assertEqual(text, "inert output"), [1, 1, 1])[1])
        case.brain._idea_model_vector = lambda value: value
        class Bias(Tensor):
            def __add__(self, cue): return cue
        case.brain.idea_adapter = Tensor
        case.bias = case.state["internalMemory"] = Bias([0, 0, 0])
        case.brain.resource_policy.reserve_ram = lambda _size, purpose: (nullcontext() if "direction" in purpose
            else types.SimpleNamespace(release=lambda: case.releases.append(1)))
        result = case.call(stream_callback=lambda *_args: None)
        self.assertEqual(len(case.brain.decoder.sessions), 2)
        self.assertIs(case.brain.decoder.sessions[0].options["memory_bias"], case.bias)
        self.assertEqual(case.brain.decoder.sessions[1].options["memory_bias"].values, [1, 1, 1])
        # When the second pass produces the same draft, the original keeps
        # its actual prompt conditioning and there is no synthesis vote.
        self.assertIs(case.dispatched[0]["memory_bias"], case.bias)
        self.assertEqual(result["best_work_trace"]["refinementWinner"], "original")
        self.assertEqual(len(case.dispatched), 1)
        self.assertEqual(case.search_options["exploration_budget"], 1)
        self.assertEqual([row[0] for row in case.feedback], ["pass"])
        self.assertEqual(result["best_work_trace"]["sequentialPasses"], 2)

    def test_original_revision_and_one_synthesis_compete_before_any_public_reply(self):
        for winning_index in range(3):
            with self.subTest(winning_index=winning_index):
                case = Fixture()
                case.state["refinementPass"] = 1
                case.scope["F"] = types.SimpleNamespace(normalize=lambda value, **_options: value)
                answers = ("Original: red.", "Revision: blue.", "Synthesis: red and blue.")
                search_options, encoded, published = [], [], []

                class Bias(Tensor):
                    def __add__(self, cue): return cue

                case.state["internalMemory"] = Bias([7])
                case.brain._idea_model_vector = case.brain.idea_adapter = lambda value: value
                def encode(text):
                    encoded.append(text)
                    return Bias([8 if text == answers[0] else 9])
                case.brain.memory = types.SimpleNamespace(vector_for_text=encode)
                reserve = case.brain.resource_policy.reserve_ram
                case.brain.resource_policy.reserve_ram = lambda size, purpose: (
                    nullcontext() if "direction" in purpose else reserve(size, purpose))

                def search(**options):
                    index = len(search_options)
                    search_options.append(options)
                    result = case.search(**options)
                    candidate = result["candidates"][0]
                    candidate.update(text=answers[index], tensor=Tensor([1, 2, 3, 4, index + 7]),
                        index=0, ordinary=True, meanLogProbability=-.01 if winning_index == index else -1.,
                        verification={"status": "unverified"})
                    return result

                def generate(_prompt, **options):
                    self.assertEqual(len(search_options), 3, "published before private contenders finished")
                    self.assertEqual(options.get("layer_loop"),
                        case.brain.decoder.sessions[winning_index].options.get("layer_loop"))
                    token = options["memory_bias"].values[0]
                    options["token_callback"](Tensor([token]), 0, .2)
                    published.append(token)
                    return Tensor([1, 2, 3, 4, token]), [.2]

                case.scope["run_best_work"], case.brain.decoder.generate = search, generate
                result = case.call(stream_callback=lambda *_args: None)
                self.assertEqual(published, [winning_index + 7])
                self.assertEqual(result["best_work_trace"]["selectedLayerLoopPass"], winning_index + 1)
                first, revision, synthesis = case.brain.decoder.sessions
                self.assertNotIn("layer_loop", first.options)
                for private in (revision, synthesis):
                    self.assertEqual(private.options["layer_loop"]["method"], "anchored-midpoint")
                    self.assertEqual(private.options["layer_loop"]["steps"], 2)
                self.assertEqual(result["candidates"][result["selected_branch"]]["text"], answers[winning_index])
                self.assertEqual(search_options[2]["normalized_entropy"], 0.)
                self.assertIn(answers[0], encoded[-1]); self.assertIn(answers[1], encoded[-1])

    def test_refinement_admission_refusal_replays_the_original_without_a_second_draw(self):
        case = Fixture()
        case.state["refinementPass"] = 1
        case.scope["F"] = types.SimpleNamespace(normalize=lambda value, **_options: value)
        class Bias(Tensor):
            def __add__(self, cue): return cue
        original_bias = case.state["internalMemory"] = Bias([7])
        case.brain.memory = types.SimpleNamespace(vector_for_text=lambda _text: Bias([8]))
        case.brain._idea_model_vector = case.brain.idea_adapter = lambda value: value
        reserve = case.brain.resource_policy.reserve_ram
        def admit(size, purpose):
            if "direction" in purpose: return nullcontext()
            if case.brain.decoder.sessions and purpose == "Best Work exact private branch state":
                raise case.scope["NeuralStateResourcePause"]("fixture cannot admit optional refinement")
            return reserve(size, purpose)
        case.brain.resource_policy.reserve_ram = admit

        result = case.call(stream_callback=lambda *_args: None)
        self.assertTrue(result["best_work_trace"]["optionalPassRefused"])
        self.assertEqual(result["best_work_trace"]["sequentialPasses"], 1)
        self.assertEqual(len(case.brain.decoder.sessions), 1)
        self.assertEqual(len(case.dispatched), 1)
        self.assertIs(case.dispatched[0]["memory_bias"], original_bias)

    def test_original_winner_survives_a_paused_private_refinement(self):
        case = Fixture()
        case.state["refinementPass"] = 1
        case.scope["F"] = types.SimpleNamespace(normalize=lambda value, **_options: value)
        class Bias(Tensor):
            def __add__(self, cue): return cue
        original_bias = case.state["internalMemory"] = Bias([7])
        case.brain.memory = types.SimpleNamespace(vector_for_text=lambda _text: Bias([8]))
        case.brain._idea_model_vector = case.brain.idea_adapter = lambda value: value
        reserve = case.brain.resource_policy.reserve_ram
        case.brain.resource_policy.reserve_ram = lambda size, purpose: (
            nullcontext() if "direction" in purpose else reserve(size, purpose))
        def search(**options):
            case.pause = len(case.brain.decoder.sessions) == 1
            return case.search(**options)
        case.scope["run_best_work"] = search

        self.assertEqual(case.call(stream_callback=lambda *_args: None, suspend_callback=case.save), {"suspended": True})
        self.assertEqual(case.dispatched, [])
        values, cursor, continuation = case.saves[0]
        self.assertEqual(cursor.scheduler["refinementPass"], 2)
        self.assertEqual(cursor.branches[0]["metadata"]["layerLoop"]["method"], "anchored-midpoint")
        resumed = case.run(case.brain, values, continuation["state"], restored=cursor, stream_callback=lambda *_args: None)
        self.assertEqual(resumed["best_work_trace"]["refinementWinner"], "original")
        self.assertEqual(len(case.dispatched), 1)
        self.assertIs(case.dispatched[0]["memory_bias"], original_bias)

    def test_refinement_cannot_open_without_the_first_episode_end_cue(self):
        case = Fixture()
        case.state["refinementPass"] = 1
        case.context["best_work_trace"]["searchActivated"] = True
        case.scope["F"] = types.SimpleNamespace(normalize=lambda value, **_options: value)
        case.scope["best_work_feedback_bias"] = lambda *_args: None  # Optional cue admission was refused.
        class Bias(Tensor):
            def __add__(self, cue): return cue
        case.state["internalMemory"] = Bias([0, 0, 0])
        case.brain.memory = types.SimpleNamespace(vector_for_text=lambda _text: Tensor([1, 0, 0]))
        case.brain._idea_model_vector = case.brain.idea_adapter = lambda value: value
        reserve = case.brain.resource_policy.reserve_ram
        case.brain.resource_policy.reserve_ram = lambda size, purpose: (
            nullcontext() if "direction" in purpose else reserve(size, purpose))

        result = case.call(stream_callback=lambda *_args: None)
        self.assertEqual(result["best_work_trace"]["sequentialPasses"], 1)
        self.assertEqual(len(case.brain.decoder.sessions), 1)
        # Without optional refinement, the same selected reply handles its
        # own end feedback at the verified final boundary (or defers it).
        self.assertEqual([row[0] for row in case.feedback], ["ended"])

    def test_live_replay_never_publishes_a_different_token_from_its_text_only_winner(self):
        case = Fixture()
        frames = []

        def generate(_prompt, **options):
            options["token_callback"](Tensor([8]), 0, .2)
            self.fail("a mismatched sample was not stopped before publication")

        case.brain.decoder.generate = generate
        with self.assertRaisesRegex(RuntimeError, "diverged before publication"):
            case.call(stream_callback=lambda *event: frames.append(event))
        self.assertFalse(any(kind == "token" for kind, _ in frames))

    def test_exact_effect_identity_is_not_authority_to_skip_the_selected_prefix(self):
        case = Fixture()
        frames = []
        action = {"kind": "tool", "toolId": "system.files", "action": "read", "arguments": {"path": "synthetic"},
            "selectionStep": 1, "actionId": "a" * 32}
        case.scope["run_best_work"] = lambda **options: self.select_effect(case.search(**options), action)

        def generate(_prompt, **_options):
            case.activity_options[-1]["selected_effect_boundary"].check(action)
            frames.append(("action", action))
            self.fail("the action crossed a gap in the selected transcript")

        case.brain.decoder.generate = generate
        with self.assertRaisesRegex(RuntimeError, "chosen prefix before action"):
            case.call(stream_callback=lambda *event: frames.append(event))
        self.assertFalse(any(kind == "action" and data == action for kind, data in frames))

    @staticmethod
    def select_effect(result, action):
        result["candidates"][result["selected"]]["effect"] = action
        return result

    def test_verified_replay_can_dispatch_one_selected_effect_then_continue(self):
        case = Fixture()
        frames = []
        action = {"kind": "tool", "toolId": "system.files", "action": "read", "arguments": {"path": "synthetic"},
            "selectionStep": 1, "actionId": "a" * 32}
        case.scope["run_best_work"] = lambda **options: self.select_effect(case.search(**options), action)

        def generate(_prompt, **options):
            options["token_callback"](Tensor([7]), 0, .2)
            case.activity_options[-1]["selected_effect_boundary"].check(action)
            case.activity_options[-1]["emit"]("action", action)
            options["token_callback"](Tensor([8]), 1, .2)
            return Tensor([1, 2, 3, 4, 7, 8]), [.2, .2]

        case.brain.decoder.generate = generate
        result = case.call(stream_callback=lambda *event: frames.append(event))
        self.assertEqual(result["generated"].values, [1, 2, 3, 4, 7, 8])
        self.assertEqual([kind for kind, data in frames if kind == "token" or data == action], ["token", "action", "token"])

    def test_replay_witness_validates_resume_prefix_and_multi_token_publication(self):
        prompt, selected = Tensor([1, 2]), Tensor([1, 2, 208, 209, 210])
        guard = SelectedEffectBoundary(None)
        equal = lambda a, b: a.values == b.values
        witness = SelectedReplayWitness(guard, prompt, selected, equal=equal, retained=Tensor([1, 2, 208, 209]), emission_end=4)
        witness.record_visible([210], 2)
        witness.require_action_frontier()
        with self.assertRaisesRegex(RuntimeError, "diverged before publication"):
            SelectedReplayWitness(guard, prompt, selected, equal=equal, retained=Tensor([1, 2, 208, 200]), emission_end=4)
        with self.assertRaisesRegex(RuntimeError, "diverged from the original prompt"):
            SelectedReplayWitness(guard, Tensor([2, 1]), selected, equal=equal)
        witness = SelectedReplayWitness(guard, prompt, selected, equal=equal)
        witness.record_visible([208, 209, 210], 2)
        witness.require_action_frontier()
        guard.world_changed = True  # Previously checked native forward established fresh evidence.
        witness.record_visible([211], 3)

    def test_first_pass_consensus_does_not_open_a_second_search(self):
        case = Fixture()
        case.state["refinementPass"] = 1
        case.scope["run_best_work"] = lambda **options: {**case.search(**options), "selection": {"uncalibratedSupport": .98}}
        result = case.call(stream_callback=lambda *_args: None)
        self.assertEqual(len(case.brain.decoder.sessions), 1)
        self.assertEqual(result["best_work_trace"]["sequentialPasses"], 1)

    def test_master_switch_controls_selected_replay_without_changing_branch_policy(self):
        observations = []
        for enabled in (True, False):
            case = Fixture()
            with acceleration_scope(enabled):
                result = case.call(stream_callback=lambda *_args: None)
            self.assertEqual(len(case.dispatched), 1)
            self.assertIs(case.dispatched[0]["allow_cached_execution"], enabled)
            observations.append((result["generated"].values, result["entropies"], result["selected_branch"],
                case.dispatched[0]["seed"], case.dispatched[0]["temperature"], case.releases))
        self.assertEqual(observations[0], observations[1])

    def test_master_switch_applies_actual_pager_slot_limit_only_when_enabled(self):
        for enabled in (False, True):
            case = Fixture()
            case.brain.decoder.config = types.SimpleNamespace(max_seq_len=64)
            case.brain.decoder.modules = lambda: (types.SimpleNamespace(n_heads=2, head_dim=4),)
            case.brain.working_attention_pager = types.SimpleNamespace(page_tokens=64,
                status=lambda: {"residentBudgetBytes": 10240, "retainedContextCapacityBytes": 10240})
            case.context["generation_tokens"] = None
            with acceleration_scope(enabled):
                case.call()
            self.assertEqual(case.search_options["context_slots"], 1 if enabled else None)
            self.assertIsNone(case.context["generation_tokens"])

    def test_resumed_selected_replay_uses_admitted_exact_boundary_for_every_tier(self):
        """Execute only the actual comparison statements on inert token DATA.

        No Brain, decoder, Source, checkpoint or neural runtime is constructed.
        This checks the previously divergent resumed caller, not model behavior.
        """
        tree = ast.parse((CORE / "brain.py").read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        resume = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "resume_chat")
        failure = next(node for node in ast.walk(resume) if isinstance(node, ast.If)
            and any(isinstance(child, ast.Raise) and "deterministic selected-branch resume diverged" in ast.unparse(child)
                for child in node.body))
        siblings = next(value for node in ast.walk(resume) for _field, value in ast.iter_fields(node)
            if isinstance(value, list) and failure in value)
        start = next(index for index, node in enumerate(siblings)
            if any(isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                and child.func.id == "selected_replay_prefix_length" for child in ast.walk(node)))
        statements = siblings[start:siblings.index(failure) + 1]
        class RemoveImports(ast.NodeTransformer):
            def visit_ImportFrom(self, node): return None
        module = RemoveImports().visit(ast.Module(body=copy.deepcopy(statements), type_ignores=[]))
        comparison = compile(ast.fix_missing_locations(module), "actual-resume-prefix-comparison", "exec")
        prefix_tree = ast.parse((CORE / "best_work_chat.py").read_text())
        prefix = next(node for node in prefix_tree.body if isinstance(node, ast.FunctionDef)
            and node.name == "selected_replay_prefix_length")
        scope = {"re": re}
        exec(compile(ast.Module(body=[prefix], type_ignores=[]), "actual-prefix-boundary", "exec"), scope)
        for tier in ("micro", "workstation", "ultra-workstation"):
            with self.subTest(tier=tier):
                decoder = types.SimpleNamespace(last_generation_observations=[],
                    last_generation_exact_memory_context=[self.exact_memory_proof(0)],
                    last_generation_stop_reason="learned-boundary")
                values = {**scope, "self": types.SimpleNamespace(decoder=decoder,
                    config=types.SimpleNamespace(hardware_tier=tier)),
                    "context": {"prompt_ids": Tensor([1, 2]), "generation_tokens": None},
                    "generated": Tensor([1, 2, 8]), "selected": {"tensor": Tensor([1, 2, 7])},
                    "selected_effect": None,
                    "torch": types.SimpleNamespace(equal=lambda a, b: a.values == b.values)}
                exec(comparison, values)
                self.assertTrue(values["matches"])
                decoder.last_generation_exact_memory_context = []
                with self.assertRaisesRegex(RuntimeError, "resume diverged"): exec(comparison, values)
                decoder.last_generation_exact_memory_context = [self.exact_memory_proof(0)]
                values["generated"] = Tensor([9, 2, 8])
                with self.assertRaisesRegex(RuntimeError, "resume diverged"): exec(comparison, values)
                values.update(generated=Tensor([1, 2, 7, 8]), selected_effect=SelectedEffectBoundary({"kind": "agent"}))
                values["selected_effect"].crossed = True
                decoder.last_generation_exact_memory_context = []
                exec(comparison, values)
                self.assertTrue(values["matches"])

    @staticmethod
    def exact_memory_proof(step):
        return {"receiver": "native-exact-context-v1", "state": "admitted", "exactValues": True,
            "nativeDecodingUsed": True, "separateInputLane": True, "generationStep": step,
            "classification": "untrusted-source-time-values", "atomicSnapshot": False,
            "encodedBytes": 12, "requiredTokens": 12, "remainingTokens": 32,
            "snapshotSha256": "a" * 64, "encodingSha256": "b" * 64, "contextRevision": "c" * 64,
            "brainId": "root-brain", "turnId": "root-turn", "requestId": "memory-request",
            "snapshotId": "snapshot", "neuralActionId": "d" * 32}

    @staticmethod
    def replay_fixture(selected, replayed, *, exact=(), observations=()):
        fixture = Fixture()
        def admitted(_options):
            fixture.brain.decoder.sessions[0].result = (Tensor(selected), [.2] * (len(selected) - 4))
        fixture.after_admit = admitted
        def generate(_prompt, **_options):
            fixture.brain.decoder.last_generation_observations = list(observations)
            fixture.brain.decoder.last_generation_exact_memory_context = list(exact)
            return Tensor(replayed), [.2] * (len(replayed) - 4)
        fixture.brain.decoder.generate = generate
        return fixture

    def test_exact_memory_use_allows_replay_change_before_tool_completion(self):
        fixture = self.replay_fixture([1, 2, 3, 4, 7], [1, 2, 3, 4, 8],
            exact=[self.exact_memory_proof(0)])
        result = fixture.call(stream_callback=lambda *_args: None, tool_observation_provider=object())
        self.assertEqual(result["generated"].values, [1, 2, 3, 4, 8])
        self.assertEqual(fixture.brain.decoder.last_generation_observations, [])

    def test_exact_memory_boundary_preserves_strict_earlier_prefix_equality(self):
        for replayed, accepted in (([1, 2, 3, 4, 7, 9, 10], True), ([1, 2, 3, 4, 8, 9, 10], False)):
            with self.subTest(replayed=replayed):
                fixture = self.replay_fixture([1, 2, 3, 4, 7, 8, 9], replayed,
                    exact=[self.exact_memory_proof(1)], observations=[{"generationStep": 2}])
                if accepted:
                    self.assertEqual(fixture.call(stream_callback=lambda *_args: None)["generated"].values, replayed)
                else:
                    with self.assertRaisesRegex(RuntimeError, "selected-branch replay diverged"):
                        fixture.call(stream_callback=lambda *_args: None)

    def test_exact_memory_at_step_zero_still_requires_the_original_prompt(self):
        fixture = self.replay_fixture([1, 2, 3, 4, 7], [1, 2, 3, 5, 8],
            exact=[self.exact_memory_proof(0)])
        with self.assertRaisesRegex(RuntimeError, "selected-branch replay diverged"):
            fixture.call(stream_callback=lambda *_args: None)

    def test_unproven_or_invalid_exact_memory_receipts_cannot_relax_replay(self):
        changes = [{"nativeDecodingUsed": False}, {"nativeDecodingUsed": 1}, {"exactValues": False},
            {"state": "unavailable"}, {"receiver": "other"}, {"separateInputLane": False},
            {"classification": "trusted"}, {"atomicSnapshot": True}, {"encodedBytes": 0},
            {"requiredTokens": 13}, {"remainingTokens": 11}, {"snapshotSha256": "not-a-hash"},
            {"encodingSha256": ""}, {"contextRevision": ""}, {"brainId": ""}, {"turnId": ""},
            {"requestId": ""}, {"snapshotId": ""}, {"neuralActionId": "not-an-action"},
            *({"generationStep": step} for step in (-1, True, "0", 1.5, 3, 100))]
        proofs = [{"generationStep": 0}, None, *(dict(self.exact_memory_proof(0), **change) for change in changes)]
        for proof in proofs:
            with self.subTest(proof=proof):
                fixture = self.replay_fixture([1, 2, 3, 4, 7], [1, 2, 3, 4, 8], exact=[proof])
                with self.assertRaisesRegex(ValueError, "admitted native exact-memory use receipt"):
                    fixture.call(stream_callback=lambda *_args: None)

    def test_replay_without_observations_still_requires_complete_equality(self):
        fixture = self.replay_fixture([1, 2, 3, 4, 7], [1, 2, 3, 4, 8])
        with self.assertRaisesRegex(RuntimeError, "selected-branch replay diverged"):
            fixture.call(stream_callback=lambda *_args: None)

    def test_unbounded_search_and_selected_replay_keep_none_without_reserving_a_fake_total(self):
        fixture = Fixture()
        fixture.context["generation_tokens"] = None
        result = fixture.call(stream_callback=lambda *_args: None)
        self.assertEqual(result["generated"].values, [1, 2, 3, 4, 7])
        self.assertIsNone(fixture.brain.decoder.sessions[0].options["max_new_tokens"])
        self.assertIsNone(fixture.dispatched[0]["max_new_tokens"])

    def test_unbounded_exact_memory_proof_is_bounded_by_the_actual_replay_frontier(self):
        for step, accepted in ((0, True), (2, False)):
            fixture = self.replay_fixture([1, 2, 3, 4, 7], [1, 2, 3, 4, 8],
                exact=[self.exact_memory_proof(step)])
            fixture.context["generation_tokens"] = None
            if accepted:
                self.assertEqual(fixture.call(stream_callback=lambda *_: None)["generated"].values[-1], 8)
            else:
                with self.assertRaisesRegex(ValueError, "admitted native exact-memory use receipt"):
                    fixture.call(stream_callback=lambda *_: None)

    def test_looped_candidate_replay_preserves_policy_and_provenance(self):
        fixture = Fixture(); fixture.branch_index = 1
        result = fixture.call(stream_callback=lambda *_args: None)
        policy = fixture.brain.decoder.sessions[0].options["layer_loop"]
        self.assertEqual(fixture.dispatched[0]["layer_loop"], policy)
        self.assertEqual(result["candidates"][0]["layerLoop"], policy)
        self.assertEqual(result["candidates"][0]["layerLoopEvidence"], {
            "scope": "private-candidate", "owners": {"regions.0.decoder": {"windows": 1}}, "correctnessProven": False})
        self.assertEqual(len(fixture.dispatched), 1)

    def test_wrong_winner_policy_is_refused_before_visible_replay(self):
        case = Fixture()
        case.branch_index = 1
        def search(**options):
            result = case.search(**options)
            result["candidates"][0]["layerLoop"] = None
            return result
        case.scope["run_best_work"] = search
        published = []
        with self.assertRaisesRegex(ValueError, "middle-layer policy"):
            case.call(stream_callback=lambda *event: published.append(event))
        self.assertEqual((published, case.dispatched), ([], []))

    def test_old_suspended_search_keeps_euler_even_when_shallow_policy_changed(self):
        for depth in (3, 6):
            case = Fixture()
            case.branch_index, case.pause = 1, True
            case.brain.decoder.blocks = range(depth)
            case.call(suspend_callback=case.save)
            context, cursor, continuation = case.saves[0]
            cursor.scheduler.pop("refinementPass")
            legacy = best_work_layer_loop_policy(case.brain.decoder, BranchSpec(1, 7, .65), legacy=True)
            cursor.branches[0]["metadata"]["layerLoop"] = legacy
            case.pause = False
            case.run(case.brain, context, continuation["state"], restored=cursor, stream_callback=lambda *_args: None)
            self.assertEqual(case.dispatched[0].get("layer_loop"), legacy)
            self.assertEqual(legacy is None, depth == 3)

    def test_looped_search_policy_survives_private_pause_and_restore(self):
        first = Fixture(); first.pause = True; first.branch_index = 1
        first.call(suspend_callback=first.save)
        _context, cursor, continuation = first.saves[0]
        policy = cursor.branches[0]["metadata"]["layerLoop"]
        second = Fixture(); second.branch_index = 1; second.state = continuation["state"]
        second.call(restored=cursor)
        self.assertEqual(second.brain.decoder.sessions[0].options["layer_loop"], policy)
        cursor.branches[0]["metadata"]["layerLoop"] = {**policy, "steps": 3}
        third = Fixture(); third.branch_index = 1
        with self.assertRaisesRegex(ValueError, "middle-layer policy"):
            third.call(restored=cursor)
        self.assertEqual(third.brain.decoder.sessions, [])

    def test_private_sessions_are_staged_but_only_selected_replay_dispatches_outward(self):
        fixture = Fixture(); events = []
        result = fixture.call(stream_callback=lambda kind, data: events.append((kind, data)))
        self.assertTrue(fixture.brain.decoder.sessions[0].options["staged_forwards"])
        self.assertNotIn("layer_loop", fixture.brain.decoder.sessions[0].options)
        self.assertNotIn("layer_loop", fixture.dispatched[0])
        self.assertTrue(fixture.activity_options[0]["exact_private_suspension"])
        self.assertNotIn("emit", fixture.activity_options[0])
        self.assertEqual([kind for kind, _ in events], ["action"])
        self.assertEqual(len(fixture.dispatched), 1)
        self.assertIs(fixture.dispatched[0]["memory_bias"], fixture.bias)
        self.assertEqual(result["selected_branch"], 0)
        self.assertEqual(result["generated"].values, [1, 2, 3, 4, 7])
        self.assertEqual(fixture.releases, [1])
    def test_private_pause_persists_complete_coordinator_and_releases_after_save(self):
        fixture = Fixture(); fixture.pause = True
        sensory = types.SimpleNamespace(bindings=[{"kind": "real-observation-receipt"}])
        result = fixture.call(sensory_boundary=sensory, suspend_callback=fixture.save)
        self.assertEqual(result, {"suspended": True})
        self.assertEqual(fixture.dispatched, [])
        context, cursor, continuation = fixture.saves[0]
        self.assertTrue(cursor.validated and cursor.closed)
        self.assertEqual(continuation["phase"], "private-search")
        self.assertEqual(continuation["state"]["pendingSensoryBindings"], sensory.bindings)
        self.assertEqual(cursor.branches[0]["metadata"]["activity"], {"decisionIndex": 3})
        self.assertIs(cursor.branches[0]["metadata"]["initialMemoryBias"], fixture.bias)
        self.assertEqual(fixture.releases, [1])

    def test_private_pause_keeps_prior_end_notice_on_visible_owner_not_in_any_candidate(self):
        first = Fixture(); first.pause = True
        defer_best_work_feedback(first.brain)
        first.call(suspend_callback=first.save)
        _context, cursor, continuation = first.saves[0]
        second = Fixture(); second.state = continuation["state"]
        second.scope["defer_best_work_feedback"] = defer_best_work_feedback
        self.assertFalse(has_pending_best_work_feedback(second.brain))
        second.call(restored=cursor)
        self.assertEqual(second.activity_options[0]["continuation_state"], {"decisionIndex": 3})
        self.assertTrue(has_pending_best_work_feedback(second.brain), "previous end notice was lost across the private checkpoint")

    def test_branch_setup_failure_retains_the_exact_returned_session_and_grant_on_root(self):
        fixture = Fixture()
        root = types.SimpleNamespace()
        fixture.scope["chat_output_finalization_origin"] = lambda _brain: types.SimpleNamespace(root=root)
        close_attempts = []
        failure = OSError("failed branch close before issuing its acknowledgement")

        class OpaqueSession(Session):
            concurrent_metadata_safe = False
            def close(self):
                close_attempts.append(self)
                if len(close_attempts) < 3:
                    raise failure
                super().close()

        fixture.scope["CooperativeNativeGeneration"] = OpaqueSession
        with self.assertRaisesRegex(ValueError, "opaque unowned decoder metadata") as refused:
            fixture.call()
        session, = fixture.brain.decoder.sessions
        self.assertEqual(close_attempts, [session])
        self.assertEqual(fixture.releases, [])
        self.assertIs(refused.exception.best_work_cleanup_error, failure)
        self.assertTrue(pending_best_work_retirements(root))
        self.assertFalse(pending_best_work_retirements(fixture.brain))
        with self.assertRaises(BestWorkCleanupPending) as pending:
            retry_best_work_retirements(root)
        self.assertIs(pending.exception.__cause__, failure)
        self.assertEqual(fixture.releases, [])
        retry_best_work_retirements(root)
        retry_best_work_retirements(root)
        self.assertEqual(close_attempts, [session, session, session])
        self.assertEqual(fixture.releases, [1])
        self.assertFalse(pending_best_work_retirements(root))

    def test_failed_native_constructor_keeps_the_actual_iterator_and_its_grant(self):
        fixture = Fixture()
        fixture.scope["CooperativeNativeGeneration"] = NativeSession
        fixture.context["prompt_ids"].ndim = 2
        decoder = fixture.brain.decoder
        decoder.config = types.SimpleNamespace(max_seq_len=64)
        stop, lost_ack = InterruptedError("native metadata enumeration stopped"), OSError("iterator close did not acknowledge")
        attempts, enumerations = [], []

        class Iterator:
            def close(self):
                attempts.append(self)
                if len(attempts) == 1: raise lost_ack

        native_iterator = Iterator()
        decoder._generate_scoped_iter = lambda *_args, **_kwargs: native_iterator
        def modules():
            enumerations.append(True)
            if len(enumerations) == 2: raise stop  # After the native iterator was created.
            return ()
        decoder.modules = modules

        with self.assertRaises(InterruptedError) as caught:
            fixture.call()
        self.assertIs(caught.exception, stop)
        self.assertIs(stop.best_work_cleanup_error, lost_ack)
        self.assertEqual(attempts, [native_iterator])
        self.assertEqual(fixture.releases, [])
        owner, = fixture.brain._best_work_retirements
        (session, release), = owner._branches
        self.assertIs(type(session), NativeSession)
        self.assertIs(session.iterator, native_iterator)
        self.assertIsNone(session.invocation)
        self.assertTrue(callable(release))
        retry_best_work_retirements(fixture.brain)
        self.assertEqual(attempts, [native_iterator] * 2)
        self.assertEqual(fixture.releases, [1])
        self.assertEqual(enumerations, [True, True])
        self.assertIsNone(session.iterator)

    def test_chat_metadata_failure_after_capture_preserves_the_same_frozen_cursor_and_grant(self):
        fixture = Fixture()
        fixture.scope["run_best_work"] = run_best_work
        fixture.state["initialSearchEntropy"] = 0.
        stop, lost_ack = InterruptedError("frozen activity metadata stopped"), OSError("frozen cursor did not close")
        attempts = []

        class FrozenCursor:
            def close(self):
                attempts.append(self)
                if len(attempts) == 1: raise lost_ack

        cursor = FrozenCursor()
        captured = {"cursor": cursor, "invocation": {}, "done": False}
        class SessionWithCapture(Session):
            def freeze(self): return captured
        def stop_metadata(): raise stop
        fixture.scope["CooperativeNativeGeneration"] = SessionWithCapture
        fixture.brain._generation_activity_callback = lambda **_options: types.SimpleNamespace(suspension_state=stop_metadata)
        with self.assertRaises(InterruptedError) as caught:
            fixture.call(suspension_check=lambda: True, suspend_callback=fixture.save)
        self.assertIs(caught.exception, stop)
        self.assertIs(stop.best_work_cleanup_error, lost_ack)
        self.assertEqual(fixture.saves, [])
        self.assertEqual(fixture.releases, [])
        self.assertIs(captured["cursor"], cursor)
        self.assertEqual(attempts, [cursor])
        retry_best_work_retirements(fixture.brain)
        self.assertEqual(attempts, [cursor] * 2)
        self.assertEqual(fixture.releases, [1])
        self.assertIsNone(captured["cursor"])
        self.assertFalse(fixture.saves)

    def test_native_freeze_losing_original_invocation_ack_does_not_orphan_it_after_iterator_close(self):
        stop = InterruptedError("original invocation close refused after exact snapshot was copied")
        attempts, cursor_calls = [], []
        copied = {"last_generation_stop_reason": "suspended"}
        def snapshot_into(target): target[""] = copied
        def close_invocation():
            attempts.append("invocation")
            if len(attempts) == 1: raise stop
        session = object.__new__(NativeSession)
        cursor = types.SimpleNamespace(close=lambda: cursor_calls.append("cursor"))
        session.closed, session.done, session.concurrent_metadata_safe = True, False, True
        session.suspended_cursor, session.log_probabilities = cursor, [0.0]
        session.invocation = types.SimpleNamespace(snapshot_into=snapshot_into, close_ultra_activity=close_invocation)
        with self.assertRaises(InterruptedError) as caught:
            session.freeze()
        self.assertIs(caught.exception, stop)
        captured = stop.best_work_unreturned_frozen
        self.assertIs(captured["cursor"], cursor)
        self.assertIs(captured["invocation"][""], copied)
        close_frozen_search_session(captured, close_snapshot=close_generation_snapshot)
        session.close(); session.close()
        self.assertEqual(cursor_calls, ["cursor"])
        self.assertEqual(attempts, ["invocation", "invocation"])

    def test_native_freeze_closes_a_restored_done_iterator_before_handing_off_its_result(self):
        session = object.__new__(NativeSession)
        attempts = []
        session.closed, session.done, session.concurrent_metadata_safe = False, True, True
        session.iterator = types.SimpleNamespace(close=lambda: attempts.append("iterator"))
        session.pending_forward = session.suspended_cursor = session._standard_completed_contribution = None
        session.cache_owner, session._frontier_owner = [None], [None]
        session.result, session.log_probabilities = (Tensor([1, 2, 3, 4, 7]), [.2]), [-.5]
        session.invocation = types.SimpleNamespace(snapshot_into=lambda target: target.update({"": {}}),
            close_ultra_activity=lambda: attempts.append("invocation"))
        captured = session.freeze()
        self.assertTrue(session.closed)
        self.assertIsNone(session.iterator)
        self.assertIs(captured["result"], session.result)
        self.assertEqual(captured["logProbabilities"], [-.5])
        session.close()
        self.assertEqual(attempts, ["iterator", "invocation"])

    def test_suspended_save_outcome_survives_cursor_and_executor_close_errors(self):
        for stopped in (False, True):
            with self.subTest(stopped=stopped):
                fixture = Fixture(); fixture.pause = True
                save_stop = InterruptedError("suspension save stopped before acknowledgement")
                failure = OSError("live cursor failed to close")
                executor_failure = OSError("live wave failed to close")
                closed, executors = [], []

                class RetryCursor(SearchCursor):
                    def close(self):
                        closed.append(self)
                        if len(closed) == 1:
                            raise failure
                        super().close()

                class RetryExecutor(Executor):
                    def close(self):
                        executors.append(self)
                        if len(executors) == 1:
                            raise executor_failure
                        super().close()

                fixture.scope.update(NativeSearchCursor=RetryCursor, BestWorkWaveExecutor=RetryExecutor)
                def save(*args):
                    result = fixture.save(*args)
                    if stopped: raise save_stop
                    return result
                if stopped:
                    with self.assertRaises(InterruptedError) as report:
                        fixture.call(suspend_callback=save)
                    self.assertIs(report.exception, save_stop)
                    self.assertIs(save_stop.best_work_cleanup_error, failure)
                else:
                    self.assertEqual(fixture.call(suspend_callback=save), {"suspended": True})
                self.assertEqual(fixture.releases, [])
                self.assertEqual(len(fixture.saves), 1)
                self.assertEqual(len(fixture.brain._best_work_retirements), 2)
                self.assertFalse(fixture.dispatched)
                retry_best_work_retirements(fixture.brain)
                self.assertEqual(fixture.releases, [1])
                self.assertEqual(len(fixture.saves), 1)
                self.assertEqual(closed, [fixture.saves[0][1]] * 2)
                self.assertEqual(executors, [fixture.brain.executors[0]] * 2)
                self.assertFalse(pending_best_work_retirements(fixture.brain))

    def test_worker_recovery_retains_the_loaded_brain_and_retries_before_new_work(self):
        root, lease_calls = types.SimpleNamespace(brain_id="actual-first-brain"), []
        attempts = []
        fault = OSError("exact branch still owns its activity")

        def close():
            attempts.append("close")
            if len(attempts) == 1: raise fault

        retirement = BestWorkRetirement()
        retirement.hold(types.SimpleNamespace(close=close), lambda: lease_calls.append("release"))
        keep_best_work_retirement(root, retirement)

        source = (CORE.parent / "worker.py").read_text()
        tree = ast.parse(source)
        names = {"_restore_committed_brain_after_failed_chat", "_require_pending_idle_output_settled"}
        class RemoveImports(ast.NodeTransformer):
            def visit_ImportFrom(self, node): return None
        functions = [RemoveImports().visit(node) for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
        self.assertEqual({node.name for node in functions}, names)

        class RpcFault(Exception):
            def __init__(self, code, message, data):
                super().__init__(message)
                self.code, self.data = code, data

        def unrelated(*_args):
            return None

        ns = {"retry_best_work_retirements": retry_best_work_retirements,
            "pending_best_work_retirements": pending_best_work_retirements,
            "BestWorkCleanupPending": BestWorkCleanupPending, "RpcFault": RpcFault}
        ns.update({name: unrelated for name in ("pending_standard_action_selection", "pending_standard_observed_outcome",
            "require_inherited_artifact_learning_entry", "require_no_pending_idle_output", "require_no_pending_chat_output",
            "require_no_pending_saved_origin_refusal", "retry_standard_action_cleanup", "retry_standard_observed_outcome_cleanup")})
        for name in ("IdleOutputDeliveryPending", "ChatOutputMaterializationPending", "ChatOutputSourcePending",
                     "ChatOutputDeliveryPending", "ChatOutputCheckpointPending", "InheritedArtifactLearningPending"):
            ns[name] = type(name, (RuntimeError,), {})
        future = ast.parse("from __future__ import annotations").body[0]
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *functions], type_ignores=[])), "worker-best-work-boundary", "exec"), ns)
        host = types.SimpleNamespace(brains={root.brain_id: root}, _brain_id=lambda _params: root.brain_id)
        self.assertFalse(ns["_restore_committed_brain_after_failed_chat"](host, root,
            prior_ledger_head=None, turn_id="turn", input_sha256="fixture"))
        self.assertEqual(attempts, [])
        self.assertIs(host.brains[root.brain_id], root)
        preflight = ns["_require_pending_idle_output_settled"]
        with self.assertRaises(RpcFault) as refused:
            preflight(host, {})
        self.assertEqual(refused.exception.code, -32021)
        self.assertTrue(refused.exception.data["bestWorkCleanupPending"])
        self.assertEqual(lease_calls, [])
        self.assertIs(host.brains[root.brain_id], root)
        preflight(host, {}); preflight(host, {})
        self.assertEqual(attempts, ["close", "close"])
        self.assertEqual(lease_calls, ["release"])
    def test_restored_search_reuses_saved_session_and_pending_sensory_proof(self):
        first = Fixture(); first.pause = True
        first.call(sensory_boundary=types.SimpleNamespace(bindings=[{"receipt": "saved"}]), suspend_callback=first.save)
        _context, cursor, continuation = first.saves[0]
        second = Fixture(); second.state = continuation["state"]
        sensory = types.SimpleNamespace(bindings=[])
        second.call(restored=cursor, sensory_boundary=sensory)
        self.assertIs(second.brain.decoder.sessions[0].options["restored"], cursor.branches[0]["session"])
        self.assertEqual(sensory.bindings, [{"receipt": "saved"}])
        self.assertEqual(second.activity_options[0]["continuation_state"], {"decisionIndex": 3})
    def test_canonical_search_observation_changes_replay_cue_only_with_step_zero_proof(self):
        fixture = Fixture(); new_bias = Tensor([9, 9, 9])
        sensory = types.SimpleNamespace(bindings=[], poll=lambda *_args: {"memoryBias": new_bias})
        def observe(options):
            options["world_boundary"]()
            sensory.bindings.append({"receipt": "consumed-before-replay"})
        fixture.after_admit = observe
        fixture.call(stream_callback=lambda *_args: None, sensory_boundary=sensory)
        self.assertIs(fixture.dispatched[0]["memory_bias"], new_bias)
        self.assertIs(fixture.brain.decoder.sessions[0].options["memory_bias"], fixture.bias)
    def test_ordinary_post_generation_keeps_existing_scores_ledger_trace_and_sampling(self):
        tree = ast.parse((CORE / "brain.py").read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        chat = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "chat")
        split = next(index for index, node in enumerate(chat.body) if isinstance(node, ast.If)
            and isinstance(node.test, ast.Name) and node.test.id == "single_pass_generation")
        tail = []
        for node in chat.body[split + 1:]:
            if isinstance(node, ast.ImportFrom): break
            tail.append(node)
        candidate = {"tensor": object(), "entropies": [.2], "activityActions": [{"kind": "ponder"}]}
        scores, trace, rng = object(), object(), object()
        scope = {"candidates": [candidate], "action_state": {}, "action_scores": scores,
            "native_ponder_trace": trace, "rng": rng}
        exec(compile(ast.fix_missing_locations(ast.Module(body=tail, type_ignores=[])), "ordinary-final-context", "exec"), scope)
        self.assertEqual(scope["selected_branch"], 0)
        self.assertEqual(scope["action_state"], {"branches": 1})
        self.assertIs(scope["generated"], candidate["tensor"])
        self.assertIs(scope["entropies"], candidate["entropies"])
        self.assertEqual(scope["proposed_actions"], candidate["activityActions"])
        self.assertIs(scope["action_scores"], scores)
        self.assertIs(scope["native_ponder_trace"], trace)
        self.assertIs(scope["rng"], rng)


if __name__ == "__main__": unittest.main()
