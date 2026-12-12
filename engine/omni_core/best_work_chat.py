"""Actual private search and selected-only replay, shared by fresh/resumed chat.

This module owns no second brain and never readmits a user's saved input.
Only a joined cursor can cross the durable suspension boundary.
"""
from __future__ import annotations

import copy
import re
import time
import torch
from torch.nn import functional as F

from .acceleration import acceleration_enabled
from .best_work import (run_best_work, select_candidate, best_work_context_slots,
    BestWorkSearchPaused, BestWorkRetirement)
from .best_work_cleanup import (close_best_work_boundary, keep_best_work_retirement,
    retry_best_work_retirements)
from .best_work_frontier import NativeSearchCursor
from .best_work_round import advance_staged_round
from .best_work_wave import BestWorkWaveExecutor
from .cooperative_generation import CooperativeNativeGeneration
from .generation_cursor import NativeGenerationSuspended
from .native_action_protocol import NativeActionEmissionLedger
from .ponder_self_report import emit_registered_action
from .offload import NeuralStateResourcePause
from .recall_views import RecalledIdSequence
from .reply_execution_planner import reply_stage
from .best_work_controls import BestWorkControlFlags
from .best_work_layer_loop import best_work_layer_loop_policy
from .exact_prefix_reuse import native_prefix_wave
from .connected_prefix_bank import connected_prefix_wave


def standard_selected_replay_scope(decoder, selected):
    if "standard_regional" not in getattr(decoder, "_modules", {}):
        from .standard_connected_runtime import connected_standard_routes, ConnectedStandardBestPickBinding
        if not connected_standard_routes(decoder): return {}
        return {"_standard_best_pick_binding": ConnectedStandardBestPickBinding(decoder, selected.get("standardBestPickBranchId"))}
    from .standard_regional_generation import StandardBestPickBinding
    branch = selected.get("standardBestPickBranchId")
    return {"_standard_best_pick_binding": StandardBestPickBinding(decoder, branch)}


def selected_replay_prefix_length(decoder, prompt, replayed, selected, *, token_budget, selected_effect=None):
    """First actually admitted input change, or None for strict full equality.

    A native exact-byte input can be used before the host tool's completion
    observation. Only its full admitted-and-used receipt establishes that
    boundary; offered snapshots, unused values and bare step numbers do not.
    The same rule applies after restoring a selected replay's typed cursor.
    """
    steps = [int(item["generationStep"]) for item in getattr(decoder, "last_generation_observations", [])]
    point = None if selected_effect is None else selected_effect.ponder_conditioned_point
    if point is not None:
        # The handoff checked the winner's unprinted UTF-8 tail separately.
        # A newly accepted cue may supersede only the unexposed suffix.
        end = point["emissionStart"]
        if (point["inputLength"] != prompt.shape[1] or end < prompt.shape[1] or
                end > min(replayed.shape[1], selected.shape[1])):
            raise ValueError("selected replay lost its verified Ponder publication boundary")
        steps.append(end - int(prompt.shape[1]))
    for proof in getattr(decoder, "last_generation_exact_memory_context", []):
        if (type(proof) is not dict or proof.get("receiver") != "native-exact-context-v1"
                or proof.get("state") != "admitted" or proof.get("exactValues") is not True
                or proof.get("nativeDecodingUsed") is not True or proof.get("separateInputLane") is not True
                or proof.get("classification") != "untrusted-source-time-values" or proof.get("atomicSnapshot") is not False
                or type(proof.get("generationStep")) is not int
                or proof["generationStep"] < 0
                or token_budget is not None and proof["generationStep"] >= token_budget
                or proof["generationStep"] > int(replayed.shape[1] - prompt.shape[1])
                or any(type(proof.get(key)) is not int or not 0 < proof[key] <= (1 << 53) - 1
                    for key in ("encodedBytes", "requiredTokens", "remainingTokens"))
                or proof["encodedBytes"] != proof["requiredTokens"] or proof["remainingTokens"] < proof["requiredTokens"]
                or any(not isinstance(proof.get(key), str) or not re.fullmatch(r"[a-f0-9]{64}", proof[key])
                    for key in ("snapshotSha256", "encodingSha256", "contextRevision"))
                or any(not isinstance(proof.get(key), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", proof[key])
                    for key in ("brainId", "turnId", "requestId", "snapshotId"))
                or not isinstance(proof.get("neuralActionId"), str) or not re.fullmatch(r"[a-f0-9]{32}", proof["neuralActionId"])):
            raise ValueError("selected replay lacks an admitted native exact-memory use receipt")
        steps.append(proof["generationStep"])
    if getattr(decoder, "last_generation_stop_reason", None) == "self-wait":
        from .chat_self_wait import current_self_wait_id
        # A quiet reader request permits only a SHORTER identical selected
        # prefix, never arbitrary branch divergence or untrusted output text.
        cutoff = int(replayed.shape[1] - prompt.shape[1])
        if (not current_self_wait_id() or cutoff < 0 or replayed.shape[1] > selected.shape[1]):
            raise ValueError("selected replay quiet cutoff lost its authenticated control boundary")
        steps.append(cutoff)
    return prompt.shape[1] + min(steps) if steps else None


def run_search_chat(brain, context, state, *, stream_callback=None, cancel_check=None, steer_check=None,
                    tool_observation_provider=None, sensory_boundary=None, suspension_check=None,
                    suspend_callback=None, restored=None):
    from .chat_self_wait import self_wait_requested, finalize_self_wait_chat
    from .chat_output_custody import chat_output_finalization_origin
    from .generation_invocation import close_generation_snapshot
    from .best_work_boundary import PrivateEffectBoundary, SelectedEffectBoundary, best_work_episode_id, executable_action
    from .best_work_feedback import best_work_feedback_bias, defer_best_work_feedback, has_pending_best_work_feedback
    from .best_work_synthesis import best_work_synthesis_cue
    from .chat_branch_steering import DirectionSweep, attach_selected_directions, begin_branch_steering, checked_retained_broadcasts
    scope = chat_output_finalization_origin(brain)
    retirement_root = brain if scope is None else scope.root
    retry_best_work_retirements(retirement_root)
    prompt = context["prompt_ids"]
    streamed = 0
    working_source = None
    if context.get("ultra_working_source") is not None:
        from .ultra_working_continuation import resolve_working_source
        working_source = resolve_working_source(brain, context["ultra_working_source"], prompt)
    turn_id = context["turn_id"]
    pending_end_key = "pendingBestWorkEndFeedback"
    if restored is not None and pending_end_key in state:
        if state[pending_end_key] is not True:
            raise ValueError("invalid outstanding Best Work end notice on the search owner")
        # Earlier visible cognition owes this notice, not the private drafts.
        # Transfer it only to the saved turn's live owner.
        defer_best_work_feedback(brain)
    refinement_pass = state.get("refinementPass", 0)
    legacy_loop = restored is not None and "refinementPass" not in restored.scheduler
    if restored is not None and not legacy_loop and restored.scheduler["refinementPass"] != refinement_pass:
        raise ValueError("resumed Best Work changed its refinement pass")
    prior_finalists = state.get("bestWorkFinalists", ())
    episode_id = best_work_episode_id(turn_id, "reply", refinement_pass)
    prior_admissions = state.get("directionAdmissions", 0)
    prior_broadcasts = checked_retained_broadcasts(state.get("directionBroadcasts", ()), prior_admissions) if restored is not None else ()
    steering = begin_branch_steering(episode_id, prior_admissions=prior_admissions)
    def episode_broadcasts():
        return prior_broadcasts + (steering.broadcasts() if steering is not None else ())

    def can_compare_prior():
        # New evidence or a broadcast can supersede completed earlier drafts.
        return not episode_broadcasts() and not getattr(sensory_boundary, "bindings", ())

    restored_scheduler = None if restored is None else restored.scheduler
    if steering is not None and restored is not None:
        restored_scheduler = {**restored_scheduler, "completed": [
            {**candidate, "directionRevision": 0} for candidate in restored_scheduler["completed"]]}
        for candidate in restored_scheduler["completed"]:
            steering.add_branch(candidate["index"])
    assemblies = RecalledIdSequence(context["recalled"], prefix=str(context["experience"].get(
        "assembly_id", context["experience"]["idea_id"])))
    assemblies.source_turn_id = turn_id
    canonical = NativeActionEmissionLedger.from_suspension_state(state["canonicalLedger"], turn_id)
    if restored is not None and sensory_boundary is not None:
        if sensory_boundary.bindings:
            raise ValueError("resumed search acquired unrelated sensory proof before its saved frontier")
        sensory_boundary.bindings.extend(state.get("pendingSensoryBindings", []))
    cancelled = cancel_check or (lambda: False)
    steered = steer_check or (lambda: False)
    suspended = suspension_check or (lambda: False)
    flags = getattr(brain, "_native_search_private_flags", None)
    flags = flags if type(flags) is BestWorkControlFlags and flags.current() and flags.turn_id == turn_id else None
    # Worker callbacks may service real-world state. Only these pre-bound
    # reader Events are copied to concurrent forwards. Suspend is not Stop:
    # finish an already admitted bounded wave, then freeze on the owner.
    thread_cancelled = flags.computation_stopped if flags is not None else lambda: cancelled() or steered()
    executor = BestWorkWaveExecutor(brain, flags=flags, cancelled=thread_cancelled)
    executor_retirement = BestWorkRetirement()
    executor_retirement.hold(executor, None)
    private_cohort_opened = restored is not None

    def dispatch_actual_wave(requests):
        if not acceleration_enabled():
            return executor(requests)
        # Trial clones have other invocation identities; concurrent workers
        # also fail the original owner-thread gate. Only actual serial work
        # can consume this request's optional pure-prefix checkpoints.
        with native_prefix_wave(brain, requests):
            with connected_prefix_wave(brain, requests):
                return executor(requests)

    def defer_undelivered_end(activity=None):
        if private_cohort_opened and not getattr(activity, "best_work_end_feedback_delivered", lambda: False)():
            defer_best_work_feedback(brain)

    def boundary(activity=None):
        if cancelled():
            defer_undelivered_end(activity)
            from .brain import ChatGenerationCancelled
            raise ChatGenerationCancelled("chat generation was cancelled")

    def start(specification, saved=None, *, retry=None):
        nonlocal private_cohort_opened
        layer_loop = best_work_layer_loop_policy(brain.decoder, specification, refinement_pass, legacy=legacy_loop)
        if saved is not None and saved["metadata"].get("layerLoop") != layer_loop:
            raise ValueError("resumed Best Work changed its original middle-layer policy")
        # Branch setup is bounded independently of response length. The actual
        # cooperative decoder admits growing history before each new quantum.
        charge = (65536 + 4 * prompt.numel() * prompt.element_size()
            + state["internalMemory"].numel() * 24
            + sum(2048 for _module in brain.decoder.modules()))
        startup_retirement = BestWorkRetirement()
        startup_slot = startup_retirement.hold(None, None)
        try:
            lease = brain.resource_policy.reserve_ram(charge, "Best Work exact private branch state")
        except NeuralStateResourcePause:
            if specification.ordinary or saved is not None: raise
            return None
        startup_slot[1] = lease.release
        try:
            previous = saved["metadata"] if saved is not None else None
            # Existing branches already own their applied and pending cues in
            # their checkpoints. Only newly admitted branches need the history.
            late_broadcasts = prior_broadcasts if previous is None and retry is None else ()
            ledger = NativeActionEmissionLedger.from_suspension_state(copy.deepcopy(
                state["canonicalLedger"] if previous is None else previous["ledger"]), turn_id)
            initial = copy.deepcopy(context["proposed_actions"] if previous is None else previous["initial"])
            if retry is not None or late_broadcasts or (previous is None and steering is not None
                    and steering.directions(specification.index)):
                # Reconsider the original pre-speech effect under the new
                # direction, rather than recopying an already stale proposal.
                initial = [action for action in initial if not executable_action(action)]
            organic = dict(context["action_state"] if previous is None else previous["organic"])
            private_effect = PrivateEffectBoundary(None if previous is None else previous.get("effect"))
            unopened_effect = None
            if previous is None:
                for index, action in enumerate(initial):
                    registered = ledger.register(action, step=-1, phase="pre-speech")
                    if registered is not None and private_effect(registered):
                        unopened_effect = registered
                        initial = initial[:index + 1]
                        break
            elif (private_effect.action is not None and previous.get("directionCoordinate") is None
                    and private_effect.action.get("selectionStep") == -1):
                unopened_effect = next((action for action in ledger.actions.values()
                    if action == private_effect.action), None)
            directions = [] if previous is None else list(previous.get("directions", ()))
            pending_directions = list(late_broadcasts) if previous is None else list(previous.get("pendingDirections", ()))
            if retry is not None:
                pending_directions = [entry[-1] for entry in retry.get("directions", ())] + list(retry.get("pendingDirections", ()))
            direction_sweep = DirectionSweep(None if previous is None else previous.get("directionCoordinate"))
            consumed = [0 if retry is None else retry.get("directionRevision", 0)]
            saved_session = None if saved is None else saved["session"]
            saved_cursor = None if saved_session is None else saved_session.get("cursor")
            pending_activity = getattr(saved_cursor, "pending_activity", None) is not None
            activity = brain._generation_activity_callback(schemas=context["normalized_tools"], input_text=context["clean"],
                assembly_ids=assemblies, organic_state=organic, action_cue=state["actionCue"], ledger=ledger,
                seed=specification.seed, cancel_check=cancel_check, steer_check=steer_check,
                suspension_check=suspension_check, exact_private_suspension=True, private_effect_boundary=private_effect,
                continuation_state=None if previous is None else previous["activity"],
                progress_callback=(lambda progress: stream_callback("cognition-progress", {
                    "phase": "best-work", "active": True, "branch": specification.index,
                    "ordinary": specification.ordinary, "passes": progress.get("passes", 0),
                    "elapsedMs": progress.get("elapsedMs", 0.), "concurrency": "owner-serialized-native-activity"}))
                    if stream_callback is not None else None)
            if steering is not None or pending_directions:
                def apply_directions(bias, step):
                    nonlocal pending_activity
                    if pending_activity:
                        # This resumed token already has its original cue and
                        # sampling result. The next owner phase may accept steer.
                        pending_activity = False
                        return None
                    fresh = [] if steering is None else [(revision, text) for revision, text in steering.directions(specification.index)
                                                         if revision > consumed[0]]
                    changed = bool(pending_directions or fresh)
                    withdraw_unopened = (changed and unopened_effect is not None and step == 0
                                          and direction_sweep.coordinate is None)
                    if private_effect.action is not None and not withdraw_unopened:
                        # Once an owner step has started, selection must
                        # reconsider this draft rather than undo its receipt.
                        direction_sweep.at(step)
                        return None
                    coordinate = (step, 0) if withdraw_unopened else direction_sweep.at(step)
                    # Commit the queue only after applying the whole input batch.
                    staged = []
                    for text in pending_directions:
                        bias = direction_bias(text, bias)
                        staged.append((*coordinate, text))
                    for _, text in fresh:
                        bias = direction_bias(text, bias)
                        staged.append((*coordinate, text))
                    if withdraw_unopened:
                        key = next(key for key, action in ledger.actions.items() if action is unopened_effect)
                        del ledger.actions[key]
                        ledger.effect_fingerprints.discard(key)
                        private_effect.action = None
                        initial[:] = [action for action in initial if not executable_action(action)]
                        direction_sweep.at(step)
                    directions.extend(staged)
                    pending_directions.clear()
                    if fresh: consumed[0] = fresh[-1][0]
                    return bias if changed else None
                activity.apply_best_work_directions = apply_directions
                activity.recompute_best_work_directions = direction_sweep.recompute
            session = CooperativeNativeGeneration(brain.decoder, prompt, capture_tokens=True, capture_token_limit=2048,
                memory_bias=state["internalMemory"], max_new_tokens=context["generation_tokens"],
                temperature=specification.temperature, top_k=state["topK"],
                noise=state["organicNoise"] * (1.0 + .04 * context["ponder_steps"]), seed=specification.seed,
                printable_only=True, cancelled=cancel_check, steer_check=steer_check, suspension_check=suspension_check,
                activity_callback=activity, staged_forwards=True, restored=None if saved is None else saved["session"],
                best_pick_branch_id="best-pick:" + str(specification.index) + ":" + str(specification.seed),
                _best_work_start_slot=startup_slot,
                **({"_ultra_working_source": working_source} if working_source is not None else {}),
                **({"layer_loop": layer_loop} if layer_loop is not None else {}))
            startup_slot[0] = session
            if not session.concurrent_metadata_safe:
                raise ValueError("native search has opaque unowned decoder metadata")
            if steering is not None:
                if not steering.add_branch(specification.index):
                    raise RuntimeError("Best Work direction owner retired before branch admission")
            initial_bias = state["internalMemory"] if previous is None else previous["initialMemoryBias"]
            private_cohort_opened = True
            return session, {"ledger": ledger, "initial": initial, "organic": organic, "activity": activity,
                "initialMemoryBias": initial_bias, "layerLoop": layer_loop,
                "effect": private_effect, "directions": directions, "pendingDirections": pending_directions,
                "directionSweep": direction_sweep, "directionConsumed": consumed}, startup_slot[1]
        except BaseException as error:
            close_best_work_boundary(retirement_root, startup_retirement, error)
            raise

    def direction_bias(text, bias):
        with torch.no_grad(), brain.resource_policy.reserve_ram(131072 + len(text.encode("utf-8")) * 128,
                                                                 "Best Work private human direction"):
            cue = brain._idea_model_vector(brain.memory.vector_for_text(text))
            return brain.idea_adapter(cue if bias is None else F.normalize(bias + cue, dim=-1)).detach()

    def snapshot_candidate(_specification, session, _metadata):
        return {"text": brain.tokenizer.decode(session.emitted_token_ids[-2048:])}

    def finish_body(specification, session, metadata):
        tensor, entropies = session.result
        standard_binding = getattr(getattr(session, "invocation", None), "standard_best_pick_binding", None)
        if standard_binding is None:
            standard_binding = getattr(getattr(session, "invocation", None), "connected_standard_best_pick_binding", None)
        from .standard_regional_eligibility import snapshot_standard_contribution, take_standard_contribution
        from .standard_connected_learning import has_standard_learning_owners
        standard_contribution = (session.standard_contribution() if has_standard_learning_owners(brain.decoder)
            else None)
        if standard_contribution is None and has_standard_learning_owners(brain.decoder):
            standard_contribution = snapshot_standard_contribution(session.invocation, brain.decoder, tensor, brain=brain)
        take_standard_contribution(tensor)
        read_ponder_points = getattr(metadata["activity"], "private_ponder_points", None)
        ponder_points = read_ponder_points() if callable(read_ponder_points) else ()
        return {"tensor": tensor, "entropies": entropies, "seed": specification.seed,
            **({"ponderPoints": list(ponder_points)} if ponder_points else {}),
            **({"standardContribution": standard_contribution} if standard_contribution is not None else {}),
            "standardBestPickBranchId": None if standard_binding is None else standard_binding.require(brain.decoder),
            "selfNll": -session.mean_log_probability if session.mean_log_probability is not None else None,
            "entropy": sum(entropies) / len(entropies) if entropies else 0., "backend": "mutable-omni-decoder",
            "initialActions": metadata["initial"], "activityActions": list(metadata["ledger"].actions.values()),
            "initialMemoryBias": metadata["initialMemoryBias"], "layerLoop": metadata["layerLoop"],
            "layerLoopPass": refinement_pass, "legacyLayerLoop": legacy_loop,
            "layerLoopEvidence": session.layer_loop_evidence() if metadata["layerLoop"] else None,
            "activityOrganic": metadata["organic"],
            "text": brain.tokenizer.decode(tensor[0, prompt.shape[1]:].detach().cpu().tolist()),
            "structuralChecks": [{"kind": "tool-argument-schema", "toolId": action.get("toolId"),
                "passed": brain._materialized_tool_action_matches_schema(context["normalized_tools"], action)}
                for action in metadata["ledger"].actions.values() if action.get("kind") == "tool"],
            "nativeStopReason": session.stop_reason, "effect": metadata["effect"].action,
            "directions": list(metadata["directions"]), "directionRevision": metadata["directionConsumed"][0],
            "pendingDirections": list(metadata["pendingDirections"])}

    def finish(specification, session, metadata):
        from .chat_output_custody import chat_branch_output_materialization
        with chat_branch_output_materialization(brain, session, prompt_length=int(prompt.shape[1])) as permit:
            result = finish_body(specification, session, metadata)
            permit.materialized(result)
            return result

    def freeze(specification, session, metadata):
        pending = list(metadata["pendingDirections"])
        if steering is not None:
            steering.finish()
            pending.extend(text for revision, text in steering.directions(specification.index)
                           if revision > metadata["directionConsumed"][0])
        captured = session.freeze()
        try:
            return {"session": captured, "metadata": {"ledger": metadata["ledger"].suspension_state(),
                "initial": metadata["initial"], "organic": metadata["organic"],
                "initialMemoryBias": metadata["initialMemoryBias"], "layerLoop": metadata["layerLoop"],
                "activity": metadata["activity"].suspension_state(), "effect": metadata["effect"].action,
                "directions": list(metadata["directions"]), "pendingDirections": pending,
                "directionCoordinate": metadata["directionSweep"].coordinate}}
        except BaseException as error:
            # Give the scheduler the actual left side of this branch's
            # unfinished handoff, still paired with its original RAM grant.
            error.best_work_unreturned_frozen = captured
            raise

    def world_boundary():
        if sensory_boundary is not None:
            received = sensory_boundary.poll(state["internalMemory"], 0)
            state["internalMemory"] = received.get("memoryBias", state["internalMemory"])

    def advance_round(active, completed):
        observed = advance_staged_round(active, completed, dispatch=dispatch_actual_wave, suspended=suspended,
            interrupted=lambda: cancelled() or steered(), suspension_type=NativeGenerationSuspended)
        if steering is not None:
            for specification, _session, _metadata in active:
                event = observed["events"].get(str(specification.index))
                if event is not None and "error" in event:
                    steering.remove_branch(specification.index)
        return observed

    def can_prune(active):
        if steering is None:
            return True
        # When a human steers, let all affected drafts, including any that
        # already finished, catch up before a convergence shortcut can win.
        return not restored and steering.finish(expected_revision=0)

    def unseen(candidate):
        return [(revision, text) for revision, text in steering.directions(candidate["index"])
                if revision > candidate.get("directionRevision", 0)]

    def reconsider(completed):
        while True:
            revision = steering.revision
            stale = [candidate for candidate in completed if candidate.get("pendingDirections") or unseen(candidate)]
            if stale or steering.finish(expected_revision=revision):
                return stale

    def prepare_suspend(completed):
        steering.finish()
        state["directionAdmissions"] = prior_admissions + steering.revision
        for candidate in completed:
            candidate["pendingDirections"] = list(candidate.get("pendingDirections", ())) + [text for _, text in unseen(candidate)]
            candidate["directionRevision"] = 0

    operation_error = None
    return_boundary = False
    try:
        try:
            pager = getattr(brain, "working_attention_pager", None)
            context_slots = None
            if acceleration_enabled() and pager is not None:
                # Price the admitted request's possible KV window, not a new
                # response length. The native pager still admits actual pages.
                tokens = int(brain.decoder.config.max_seq_len)
                if context["generation_tokens"] is not None:
                    tokens = min(tokens, int(prompt.shape[1]) + context["generation_tokens"])
                widths = tuple(int(module.n_heads * module.head_dim) for module in brain.decoder.modules()
                               if hasattr(module, "n_heads") and hasattr(module, "head_dim"))
                context_slots = best_work_context_slots(pager.status(), maximum=1 + state["explorationBudget"],
                    tokens=tokens, widths=widths, page_tokens=pager.page_tokens)
            searched = run_best_work(seed=int(context["seed"]), ordinary_temperature=state["ordinaryTemperature"],
                normalized_entropy=state["initialSearchEntropy"], exploration_budget=state["explorationBudget"],
                start=start, finish=finish, world_boundary=world_boundary, cancelled=cancelled, steered=steered,
                context_slots=context_slots,
                quiet_wait=self_wait_requested,
                progress=(lambda progress: stream_callback("cognition-progress", progress)) if stream_callback is not None else None,
                advance_round=advance_round,
                suspended=suspended, freeze=freeze, close_frozen_snapshot=close_generation_snapshot,
                episode_id=episode_id, snapshot_candidate=snapshot_candidate,
                before_selection=steering.finish if steering is not None else None, can_prune=can_prune,
                reconsider=reconsider if steering is not None else None,
                prepare_suspend=prepare_suspend if steering is not None else None,
                restored=None if restored is None else {"scheduler": restored_scheduler, "branches": restored.branches})
        except BestWorkSearchPaused as paused:
            # The old pause owner remains authoritative if constructing the
            # durable cursor or copying its grant list fails.
            paused_retirement = BestWorkRetirement()
            restore_training = lambda: brain.decoder.train(context["decoder_training_before_generation"])
            suspension_slot = paused_retirement.hold(paused, restore_training)
            try:
                if not legacy_loop:
                    paused.scheduler["refinementPass"] = refinement_pass
                cursor = NativeSearchCursor(prompt, paused.scheduler, paused.branches)
                cursor.hold_releases(paused.releases)
                paused.releases.clear()
                suspension_slot[0] = cursor
                cursor.validate()
                if suspend_callback is None: raise RuntimeError("private search suspension has no durable owner")
                state["pendingSensoryBindings"] = list(sensory_boundary.bindings) if sensory_boundary is not None else []
                saved_state = dict(state)
                broadcasts = episode_broadcasts()
                if broadcasts:
                    saved_state["directionBroadcasts"] = broadcasts
                else:
                    saved_state.pop("directionBroadcasts", None)
                if has_pending_best_work_feedback(brain):
                    saved_state[pending_end_key] = True
                else:
                    saved_state.pop(pending_end_key, None)
                continuation = {"format": "omni-best-work-chat-continuation", "version": 1, "phase": "private-search",
                    "state": saved_state, "generationElapsedSeconds": max(0., time.perf_counter() - context["generation_started_at"])}
                saved = suspend_callback(context, cursor, continuation)
            except BaseException as error:
                close_best_work_boundary(retirement_root, paused_retirement, error)
                raise
            # Once the original save returned, cleanup cannot require a
            # second save or conceal its completed suspension response.
            return_boundary = True
            close_best_work_boundary(retirement_root, paused_retirement, preserve_return=True)
            return saved
        keep_best_work_retirement(retirement_root, searched.pop("best_work_retirement_owner", None))
        searched.pop("best_work_cleanup_error", None)
        return_boundary = searched["interrupted"] is not None
    except BaseException as error:
        operation_error = error
        retained_error = getattr(error, "best_work_retirement_owner", None)
        keep_best_work_retirement(retirement_root, retained_error)
        if private_cohort_opened:
            defer_best_work_feedback(brain)
        # A refused optional fresh lane is not a failure of an already
        # completed reply. Never recover here after work acquired a cursor.
        if not (isinstance(error, NeuralStateResourcePause) and prior_finalists and not private_cohort_opened
                and retained_error is None and can_compare_prior()):
            raise
        searched = {"interrupted": None, "candidates": [], "selected": 0, "optionalPassRefused": True}
    finally:
        if steering is not None: steering.finish()
        try:
            close_best_work_boundary(retirement_root, executor_retirement, operation_error, preserve_return=return_boundary)
        except BaseException:
            if private_cohort_opened:
                defer_best_work_feedback(brain)
            raise
    boundary()
    previous_work_tokens = context["best_work_trace"].get("totalCandidateTokens", 0)
    context["best_work_trace"].update({key: value for key, value in searched.items() if key != "candidates"})
    if "totalCandidateTokens" in searched:
        context["best_work_trace"]["totalCandidateTokens"] = previous_work_tokens + searched["totalCandidateTokens"]
    private_steered = searched["interrupted"] == "steered"
    private_quiet = searched["interrupted"] == "self-wait" or self_wait_requested()
    selected_position = 0
    context["private_generation_steered"] = private_steered
    if private_steered or private_quiet:
        brain.decoder.last_generation_stop_reason = "self-wait" if private_quiet else "steered"
        context["candidates"] = [{"tensor": prompt, "entropies": [], "seed": int(context["seed"]),
            "selfNll": None, "entropy": 0., "score": None, "temperature": state["ordinaryTemperature"],
            "backend": "mutable-omni-decoder", "initialActions": [], "activityActions": [],
            "activityOrganic": dict(context["action_state"]), "privateSteered": private_steered}]
    else:
        context["candidates"] = searched["candidates"]
        for candidate in context["candidates"]: candidate["score"] = candidate["uncalibratedSupport"]
        selected_position = searched["selected"]
        winner = context["candidates"][selected_position] if context["candidates"] else None
        # Refine a completed answer once using the same brain and selected
        # draft as private conditioning. An effect boundary goes straight to
        # live replay: a second draft must not invent its missing result.
        supported = (searched.get("selection") or {}).get("uncalibratedSupport", 0.) >= .95
        if (refinement_pass == 1 and not supported and winner.get("effect") is None and winner.get("text", "").strip()
                and not suspended() and not steered() and not cancelled()):
            try:
                refined = direction_bias(winner["text"], state["internalMemory"])
                for direction in episode_broadcasts():
                    refined = direction_bias(direction, refined)
                # The next private pass is optional. It may not start without
                # natively admitting the first pass's terminal notice.
                refined = best_work_feedback_bias(brain, refined)
            except NeuralStateResourcePause:
                refined = None
            if refined is not None:
                context["candidates"].clear()
                return run_search_chat(brain, context,
                    {**state, "internalMemory": refined, "refinementPass": 2, "explorationBudget": 1,
                     "directionAdmissions": 0, "bestWorkFinalists": (("original", winner),)},
                    stream_callback=stream_callback, cancel_check=cancel_check, steer_check=steer_check,
                    tool_observation_provider=tool_observation_provider, sensory_boundary=sensory_boundary,
                    suspension_check=suspension_check, suspend_callback=suspend_callback)
        if refinement_pass == 2 and prior_finalists and winner is not None and can_compare_prior():
            original = prior_finalists[0][1]
            synthesis_cue = best_work_synthesis_cue(original, winner)
            if synthesis_cue is not None and not suspended() and not steered() and not cancelled():
                try:
                    bias = direction_bias(synthesis_cue, original["initialMemoryBias"])
                    bias = best_work_feedback_bias(brain, bias)
                except NeuralStateResourcePause:
                    bias = None
                if bias is not None:
                    context["best_work_trace"]["sequentialPasses"] = 2
                    context["candidates"].clear()
                    return run_search_chat(brain, context,
                        {**state, "internalMemory": bias, "refinementPass": 3, "initialSearchEntropy": 0.,
                         "directionAdmissions": 0, "bestWorkFinalists": (*prior_finalists, ("revision", winner))},
                        stream_callback=stream_callback, cancel_check=cancel_check, steer_check=steer_check,
                        tool_observation_provider=tool_observation_provider, sensory_boundary=sensory_boundary,
                        suspension_check=suspension_check, suspend_callback=suspend_callback)
        if prior_finalists and can_compare_prior():
            finalists = list(prior_finalists)
            if winner is not None and (refinement_pass != 3 or
                    winner.get("effect") is None and winner.get("text", "").strip()):
                finalists.append(("synthesis" if refinement_pass == 3 else "revision", winner))
            # Identical effect-free drafts are not extra agreement votes. On
            # a tie the existing scorer retains the first completed version.
            distinct = []
            by_text = {}
            for label, candidate in finalists:
                key = " ".join(candidate["text"].split())
                if candidate.get("effect") is None:
                    if key in by_text:
                        position = by_text[key]
                        if (distinct[position][1]["verification"]["status"] == "failed"
                                and candidate["verification"]["status"] != "failed"):
                            distinct[position] = label, candidate
                        continue
                    by_text[key] = len(distinct)
                distinct.append((label, candidate))
            ranked = [{**candidate, "index": index, "ordinary": index == 0}
                      for index, (_, candidate) in enumerate(distinct)]
            selected_position, evidence = select_candidate(ranked)
            for (_, candidate), scored in zip(distinct, ranked):
                candidate.update(agreement=scored["agreement"], uncalibratedSupport=scored["uncalibratedSupport"],
                    score=scored["uncalibratedSupport"])
            context["candidates"] = [candidate for _, candidate in distinct]
            context["best_work_trace"].update(selected=selected_position, selection=evidence,
                refinementWinner=distinct[selected_position][0],
                synthesisConsidered=any(label == "synthesis" for label, _ in distinct))
        if refinement_pass and "sequentialPasses" not in context["best_work_trace"]:
            context["best_work_trace"]["sequentialPasses"] = refinement_pass if winner is not None else refinement_pass - 1
    context["action_state"]["branches"] = len(context["candidates"])
    if not private_quiet:
        with torch.no_grad(), reply_stage(brain, "branch-action-arguments"):
            context["action_scores"], proposed = brain._select_structured_actions(
                .35 * context["language_action_logits"] + .65 * context["internal_action_logits"],
                schemas=context["normalized_tools"], input_text=context["clean"], assembly_ids=assemblies,
                organic_state=context["action_state"], supporting_action_logits=(context["language_action_logits"],
                    context["internal_action_logits"]), neural_state=state["actionCue"])
        if state["nativePonderAction"] is not None and context["native_ponder_trace"]["activated"]:
            proposed = [action for action in proposed if action.get("kind") != "ponder"] + [state["nativePonderAction"]]
    context["selected_branch"] = selected_position
    selected = context["candidates"][context["selected_branch"]]
    if "layerLoopPass" in selected:
        # A previous round can win after revision or synthesis. Recheck its
        # own identity before publishing any tokens or dispatching an action.
        from .best_work import BranchSpec
        spec = BranchSpec(selected["index"], selected["seed"], selected["temperature"], selected["ordinary"])
        if selected.get("layerLoop") != best_work_layer_loop_policy(
                brain.decoder, spec, selected["layerLoopPass"], legacy=selected["legacyLayerLoop"]):
            raise ValueError("selected Best Work changed its original middle-layer policy")
        context["best_work_trace"]["selectedLayerLoopPass"] = selected["layerLoopPass"]
    context["generated"], context["entropies"] = selected["tensor"], selected["entropies"]
    if not private_steered and not private_quiet: brain.decoder.last_generation_stop_reason = selected.get("nativeStopReason", "unknown")
    context["proposed_actions"] = list(canonical.actions.values()) if private_steered or private_quiet else list(selected["activityActions"])
    activity = None
    if stream_callback is not None and not private_steered and not private_quiet:
        from .best_work_boundary import SelectedReplayWitness
        ponder_points = selected.get("ponderPoints", ())
        selected_effect = (SelectedEffectBoundary(selected.get("effect"), ponder_points=ponder_points)
            if "effect" in selected or ponder_points else None)
        witness = SelectedReplayWitness(selected_effect, prompt, selected["tensor"], equal=torch.equal) if selected_effect is not None else None
        for action in selected["initialActions"]:
            boundary()
            if steered():
                private_steered = context["private_generation_steered"] = True
                context["generated"], context["entropies"] = prompt, []
                brain.decoder.last_generation_stop_reason = "steered"
                break
            registered = canonical.register(action, step=-1, phase="pre-speech")
            if registered is not None:
                if selected_effect is not None: selected_effect.check(registered)
                inherited = brain.__dict__.get("_ultra_inherited_execution_session")
                if inherited is not None:
                    inherited.bind_selected_imagination(canonical, stream_callback, registered)
                if getattr(getattr(brain, "config", None), "hardware_tier", None) == "ultra-workstation":
                    from .ultra_action_outcome import publish_prediction
                    publish_prediction(brain, registered, state["actionCue"], turn_id=turn_id)
                emit_registered_action(stream_callback, registered)
        first, streamed = None, 0
        def stream_token(token, step, entropy):
            nonlocal first, streamed
            ids = token.reshape(-1).tolist()
            if witness is not None: witness.record_visible(ids, step)
            streamed += len(ids)
            now = time.perf_counter()
            if first is None: first = (now, streamed)
            elapsed = max(0., now - first[0])
            stream_callback("token", {"delta": brain.tokenizer.decode(ids), "step": int(step), "entropy": float(entropy),
                "outputTokens": streamed, "outputElapsedMs": elapsed * 1000.,
                "tokensPerSecond": (streamed - first[1]) / elapsed if elapsed > 0. else None})
        def observe(vector, observation):
            prior = context["ponder_activity_vector"]
            current = vector.detach()
            context["ponder_activity_vector"] = current.clone() if prior is None else F.normalize(prior + current, dim=-1).detach()
            context["ponder_activity_passes"] += int(observation.get("passes", 0))
        activity = brain._generation_activity_callback(schemas=context["normalized_tools"], input_text=context["clean"],
            assembly_ids=assemblies, organic_state=selected["activityOrganic"], action_cue=state["actionCue"], ledger=canonical,
            seed=int(selected["seed"]), emit=stream_callback, cancel_check=cancel_check, steer_check=steer_check,
            self_activity_observer=observe, suspension_check=suspension_check, sensory_boundary=sensory_boundary,
            selected_effect_boundary=selected_effect, allow_best_work_ponder=selected_effect is not None, selected_replay=True)
        if selected.get("directions"):
            attach_selected_directions(activity, direction_bias, directions=selected["directions"])
        try:
            replay_bias = (state["internalMemory"] if sensory_boundary is not None and sensory_boundary.bindings
                else selected["initialMemoryBias"])
            mini_append = None
            if (not private_steered and acceleration_enabled() and restored is None and scope is not None
                    and selected.get("layerLoop") is None
                    and (getattr(brain.config, "native_architecture", None) or {}).get("formatVersion") == 8):
                from .mini_solo_metal_acceleration import prepare_mini_solo_selected_replay_append

                mini_append = prepare_mini_solo_selected_replay_append(brain, scope, prompt, replay_bias, turn_id=turn_id)
            try:
                replayed, entropies = (prompt, []) if private_steered else brain.decoder.generate(prompt,
                    memory_bias=replay_bias, max_new_tokens=context["generation_tokens"], temperature=selected["temperature"],
                    top_k=state["topK"], noise=state["organicNoise"] * (1.0 + .04 * context["ponder_steps"]),
                    seed=int(selected["seed"]), printable_only=True, token_callback=stream_token, cancelled=cancel_check,
                    activity_callback=activity, steer_check=steer_check, suspension_check=suspension_check,
                    allow_cached_execution=acceleration_enabled(),
                    conditioning_callback=brain._generation_observation_callback(tool_observation_provider,
                        context["experience"].get("assembly_id", context["experience"].get("idea_id", "")),
                        sensory_boundary=sensory_boundary) if tool_observation_provider is not None else None,
                    **({"_ultra_working_source": working_source} if working_source is not None else {}),
                    **standard_selected_replay_scope(brain.decoder, selected),
                    **({"layer_loop": selected["layerLoop"]} if selected.get("layerLoop") is not None else {}),
                    **({"_mini_selected_replay_append": mini_append} if mini_append is not None else {}))
            finally:
                if mini_append is not None:
                    mini_append.close()
            from .standard_regional_eligibility import take_standard_contribution
            standard_contribution = take_standard_contribution(replayed)
            if standard_contribution is not None: selected["standardContribution"] = standard_contribution
        except NativeGenerationSuspended as paused:
            try:
                if suspend_callback is None: raise RuntimeError("selected replay suspension has no durable owner")
                continuation = {"format": "omni-visible-chat-continuation", "version": 1, "phase": "selected-replay",
                    "ledger": canonical.suspension_state(), "activity": activity.suspension_state(),
                    "organic": selected["activityOrganic"], "initialActions": selected["initialActions"], "actionCue": state["actionCue"],
                    "generationElapsedSeconds": max(0., time.perf_counter() - context["generation_started_at"]),
                    "streamedTokens": streamed, "streamElapsedSeconds": max(0., time.perf_counter() - first[0]) if first else 0.,
                    "firstStreamTokens": first[1] if first else 0}
                return suspend_callback(context, paused.cursor, continuation)
            finally:
                paused.cursor.close()
                brain.decoder.train(context["decoder_training_before_generation"])
        except BaseException:
            defer_undelivered_end(activity)
            raise
        boundary(activity)
        if not private_steered:  # A skipped replay has no new observation receipt to validate.
            end = selected_replay_prefix_length(brain.decoder, prompt, replayed, context["generated"],
                token_budget=context["generation_tokens"], selected_effect=selected_effect)
            if selected_effect is not None and selected_effect.action is not None:
                effect_end = int(context["generated"].shape[1])
                if not selected_effect.allows_changed_suffix and (end is None or end >= effect_end) \
                        and brain.decoder.last_generation_stop_reason != "steered":
                    raise RuntimeError("Best Work selected replay did not reach its chosen action")
                end = effect_end if end is None else min(end, effect_end)
            matches = (torch.equal(replayed[:, :end], context["generated"][:, :end]) if end is not None
                else torch.equal(replayed, context["generated"]))
            if brain.decoder.last_generation_stop_reason != "steered" and not matches:
                raise RuntimeError("deterministic selected-branch replay diverged")
        context["generated"], context["entropies"] = replayed, entropies
        context["proposed_actions"] = list(canonical.actions.values())
    if context["best_work_trace"].get("searchActivated") is True:
        from .best_work_feedback import finish_text_best_work_feedback
        stopped = getattr(brain.decoder, "last_generation_stop_reason", None)
        with reply_stage(brain, "best-work-feedback"):
            finish_text_best_work_feedback(brain, selected.get("initialMemoryBias", state["internalMemory"]), activity,
                interrupted=private_steered or private_quiet or stopped in {"steered", "cancelled", "self-wait"})
    with reply_stage(brain, "reply-finalization"):
        return finalize_self_wait_chat(brain, context, stream_callback=stream_callback, cancel_check=cancel_check,
            suspend_callback=suspend_callback, published_tokens=streamed if stream_callback is not None and not private_steered else 0)
