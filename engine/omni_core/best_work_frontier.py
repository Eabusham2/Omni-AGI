"""Closed exact multi-branch search frontier; no tasks, callbacks or weights."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from .generation_cursor import NativeGenerationCursor
from .generation_invocation import close_generation_snapshot
from .best_work import close_frozen_search_session
from .best_work_layer_loop import requested_layer_loop_policy
from .residual_loop import decoder_layer_loop_policy, validate_layer_loop_policy


def _check_loop_report(report, policy):
    if report is not None and (type(report) is not dict or policy is None
            or validate_layer_loop_policy(report.get("policy")) != policy):
        raise ValueError("search branch middle-layer report differs from its policy")


class NativeSearchSuspended(Exception):
    def __init__(self, cursor):
        super().__init__("native Best Work reached its joined search frontier")
        self.cursor = cursor


@dataclass
class NativeSearchCursor:
    prompt: torch.Tensor
    scheduler: dict
    branches: list
    frontier_kind = "native-private-search-boundary"

    @property
    def generated(self): return self.prompt
    @property
    def input_length(self): return int(self.prompt.shape[1])
    @property
    def emission_start(self): return self.input_length

    def validate(self, *, decoder=None):
        if (not isinstance(self.prompt, torch.Tensor) or self.prompt.ndim != 2 or self.prompt.shape[0] != 1
                or self.prompt.shape[1] < 1 or self.prompt.dtype != torch.long
                or type(self.scheduler) is not dict or self.scheduler.get("format") != "omni-best-work-scheduler"
                or self.scheduler.get("version") != 1 or type(self.scheduler.get("version")) is not int
                or type(self.branches) is not list):
            raise ValueError("native search frontier format or prompt is invalid")
        state = self.scheduler
        fields = {"format", "version", "seed", "ordinaryTemperature", "normalizedEntropy", "explorationBudget",
            "desired", "nextIndex", "rounds", "admissionPaused", "exploredTemperatures", "completed", "failures",
            "earlyStopped", "roundEvents", "roundStarted", "execution"}
        legacy = "refinementPass" not in state
        refinement_pass = state.get("refinementPass", 0)
        if not legacy:
            fields.add("refinementPass")
        if set(state) != fields or type(refinement_pass) is not int or refinement_pass not in (0, 1, 2, 3):
            raise ValueError("native search scheduler contains unknown or missing state")
        if (type(state["seed"]) is not int or type(state["explorationBudget"]) is not int
                or not 1 <= state["explorationBudget"] <= 16 or type(state["desired"]) is not int
                or not 0 <= state["desired"] <= state["explorationBudget"]
                or type(state["nextIndex"]) is not int or not 1 <= state["nextIndex"] <= state["explorationBudget"] + 1
                or type(state["rounds"]) is not int or state["rounds"] < 0 or type(state["admissionPaused"]) is not bool
                or type(state["ordinaryTemperature"]) not in {float, int} or not 0 < state["ordinaryTemperature"] <= .95
                or type(state["normalizedEntropy"]) not in {float, int} or not math.isfinite(state["normalizedEntropy"])
                or type(state["roundEvents"]) is not dict or type(state["roundStarted"]) is not bool or type(state["execution"]) is not dict
                or any(type(state[key]) is not list for key in ("completed", "failures", "earlyStopped", "exploredTemperatures"))
                or any(type(value) not in {int, float} or not .2 <= value <= .95 for value in state["exploredTemperatures"])):
            raise ValueError("native search scheduler counters or sampling policy changed")
        def checked_policy(spec, metadata):
            policy = validate_layer_loop_policy(metadata.get("layerLoop"))
            requested = requested_layer_loop_policy(spec["index"], spec.get("ordinary", spec["index"] == 0),
                refinement_pass, legacy=legacy)
            # A shallow decoder can legitimately omit a requested loop. The
            # codec lacks the decoder; require an exact match before rebinding.
            if decoder is not None:
                requested = decoder_layer_loop_policy(decoder, requested)
            if (decoder is not None or policy is not None) and policy != requested:
                raise ValueError("search branch middle-layer policy differs from its pass or decoder")
            return policy

        covered = []
        for row in self.branches:
            if type(row) is not dict or set(row) != {"spec", "session", "metadata"}:
                raise ValueError("native search branch lost its exact owner fields")
            spec, session = row["spec"], row["session"]
            if (type(spec) is not dict or set(spec) != {"index", "seed", "temperature", "ordinary"}
                    or type(spec["index"]) is not int or not 0 <= spec["index"] < state["nextIndex"]
                    or type(spec["seed"]) is not int or spec["seed"] != state["seed"] + spec["index"] * 7919
                    or type(spec["ordinary"]) is not bool or spec["ordinary"] != (spec["index"] == 0)
                    or type(spec["temperature"]) not in {int, float} or not 0 < spec["temperature"] <= .95
                    or spec["ordinary"] and spec["temperature"] != state["ordinaryTemperature"]
                    or type(session) is not dict or set(session) not in ({"cursor", "invocation", "logProbabilities", "result", "done"},
                        {"cursor", "invocation", "logProbabilities", "result", "done", "standardContribution"})
                    or type(session["invocation"]) is not dict or type(session["logProbabilities"]) is not list
                    or any(type(value) not in {int, float} or not math.isfinite(value) or value > 0 for value in session["logProbabilities"])
                    or type(session["done"]) is not bool or type(row["metadata"]) is not dict):
                raise ValueError("native search branch identity or activity is invalid")
            cursor = session["cursor"]
            policy = checked_policy(spec, row["metadata"])
            # Only looped sessions reset nested owners' counters on startup.
            # Unlooped branches may still hold unrelated regional diagnostics.
            if policy is not None:
                for owner in session["invocation"].values():
                    if type(owner) is not dict:
                        raise ValueError("search branch lost its private invocation metadata")
                    _check_loop_report(owner.get("last_generation_layer_loop"), policy)
            if "standardContribution" in session:
                from .standard_regional_eligibility import SNAPSHOT_FORMAT
                contribution = session["standardContribution"]
                connected = type(contribution) is dict and contribution.get("format") == "omni-connected-standard-selected-contribution"
                if connected:
                    from .standard_connected_learning import validate_connected_cargo
                    validate_connected_cargo(contribution)
                if (session["done"] is not True or type(contribution) is not dict
                        or not connected and (set(contribution) != {"format", "version", "brainId", "source", "contribution", "sha256"}
                            or contribution["format"] != SNAPSHOT_FORMAT or type(contribution["version"]) is not int
                            or contribution["version"] != 1)):
                    raise ValueError("Standard completed search cargo has another closed source protocol")
            if session["done"]:
                result = session["result"]
                if cursor is not None or type(result) not in {list, tuple} or len(result) != 2:
                    raise ValueError("completed search branch lost its result")
            else:
                if not isinstance(cursor, NativeGenerationCursor) or session["result"] is not None:
                    raise ValueError("unfinished search branch lost its exact generation cursor")
                if cursor.options.get("seed") != spec["seed"] or cursor.options.get("temperature") != spec["temperature"]:
                    raise ValueError("search branch sampling differs from its private cursor")
                if validate_layer_loop_policy(cursor.options.get("layer_loop")) != policy:
                    raise ValueError("search branch middle-layer policy differs from its private cursor")
                _check_loop_report(cursor.metadata.get("last_generation_layer_loop"), policy)
                cursor.validate(self.prompt, cursor.options)
            covered.append(spec["index"])
        for key in ("completed", "failures"):
            for row in state[key]:
                if type(row) is not dict or type(row.get("index")) is not int:
                    raise ValueError("native search finished branch identity is invalid")
                if key == "completed":
                    policy = checked_policy(row, row)
                    evidence = row.get("layerLoopEvidence")
                    if evidence is not None:
                        if type(evidence) is not dict or type(evidence.get("owners")) is not dict or policy is None:
                            raise ValueError("search candidate has invalid middle-layer evidence")
                        for report in evidence["owners"].values():
                            _check_loop_report(report, policy)
                covered.append(row["index"])
        covered.extend(state["earlyStopped"])
        if any(type(index) is not int for index in covered) or sorted(covered) != list(range(state["nextIndex"])):
            raise ValueError("native search frontier dropped or duplicated an admitted branch")
        active = {str(row["spec"]["index"]) for row in self.branches}
        if not set(state["roundEvents"]) <= active:
            raise ValueError("native search round event has no active branch owner")
        for event in state["roundEvents"].values():
            if event is None: continue
            if type(event) is dict and set(event) == {"error", "message"} and all(type(value) is str for value in event.values()):
                continue
            if (type(event) is not dict or not {"step"} <= set(event)
                    or set(event) - {"step", "entropy", "logProbability", "internal", "terminal"}
                    or type(event["step"]) is not int or event["step"] < 0
                    or any(key in event and (type(event[key]) not in {int, float} or not math.isfinite(event[key]))
                        for key in ("entropy", "logProbability"))
                    or any(key in event and type(event[key]) is not bool for key in ("internal", "terminal"))):
                raise ValueError("native search event contains work/callbacks rather than a completed frontier")
        return self

    def minimum_context_tokens(self):
        return max([self.input_length, *(row["session"]["cursor"].minimum_context_tokens()
            for row in self.branches if row["session"]["cursor"] is not None)])

    def bind_verified_cache(self, decoder):
        self.validate(decoder=decoder)
        if self.minimum_context_tokens() > decoder.config.max_seq_len:
            raise ValueError("native search continuation exceeds its selected working context")
        for row in self.branches:
            cursor = row["session"]["cursor"]
            if cursor is not None: cursor.bind_verified_cache(decoder)

    def close(self):
        failure = None
        for row in self.branches:
            try:
                close_frozen_search_session(row["session"], close_snapshot=close_generation_snapshot)
            except BaseException as error:
                if failure is None: failure = error
        if failure is not None: raise failure
        releases = getattr(self, "_live_releases", [])
        while releases:
            releases[-1]()
            releases.pop()

    def hold_releases(self, releases):
        """Live accounting only; callbacks never enter the persisted codec."""
        if getattr(self, "_live_releases", None):
            raise RuntimeError("search frontier already owns its live resource grants")
        self._live_releases = list(releases)
        return self
