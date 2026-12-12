"""Exercise the private checkpoint validator without loading a model or Torch."""
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


class Tokens:
    ndim, shape, dtype, device = 2, (1, 2), "long", "cpu"

    def __getitem__(self, key): return self


core = ModuleType("_best_work_loop_test")
core.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
with patch.dict(sys.modules, {core.__name__: core, "torch": SimpleNamespace(
        Tensor=Tokens, long="long", uint8="uint8", equal=lambda a, b: a is b)}):
    from _best_work_loop_test.best_work_frontier import NativeSearchCursor, NativeGenerationCursor


MIDPOINT = {"version": 2, "method": "anchored-midpoint", "steps": 2, "width": 4,
    "anchor": .5, "cache": "first", "integrationTime": 1}
EULER = {**MIDPOINT, "version": 1, "method": "anchored-euler"}


def checkpoint(stage, policy, index=0):
    prompt = Tokens()
    state = {"format": "omni-best-work-scheduler", "version": 1, "seed": 23,
        "ordinaryTemperature": .65, "normalizedEntropy": .5, "explorationBudget": 4,
        "desired": 1, "nextIndex": index + 1, "rounds": 1, "admissionPaused": False,
        "exploredTemperatures": [], "completed": [], "failures": [], "earlyStopped": list(range(index)),
        "roundEvents": {}, "roundStarted": False, "execution": {}}
    if stage is not None: state["refinementPass"] = stage
    spec = {"index": index, "seed": 23 + index * 7919, "temperature": .65, "ordinary": index == 0}
    options = {"seed": spec["seed"], "temperature": .65, "context_capacity": 16, "token_budget": 4}
    if policy is not None: options["layer_loop"] = dict(policy)
    cursor = NativeGenerationCursor(prompt, 2, None, None, [], SimpleNamespace(ndim=1, dtype="uint8"),
        None, 2, 2, 4, options, {})
    snapshot = {"cursor": cursor, "invocation": {}, "logProbabilities": [], "result": None, "done": False}
    return NativeSearchCursor(prompt, state, [{"spec": spec, "session": snapshot, "metadata": {"layerLoop": policy}}])


class LoopFrontierTests(unittest.TestCase):
    def test_ordinary_loop_only_on_revision_and_synthesis(self):
        for stage in (2, 3):
            frontier = checkpoint(stage, MIDPOINT)
            self.assertIs(frontier.validate(), frontier)
            frontier.branches[0]["session"]["cursor"].options["layer_loop"] = EULER
            with self.assertRaises(ValueError): frontier.validate()
        for stage in (None, 0, 1):
            checkpoint(stage, None).validate()
            with self.assertRaises(ValueError): checkpoint(stage, MIDPOINT).validate()

    def test_rejects_malformed_stage_and_wrong_but_self_consistent_policies(self):
        for stage in (True, 2., -1, 4):
            with self.assertRaises(ValueError): checkpoint(stage, None).validate()
        for policy in (EULER, {**MIDPOINT, "steps": 3}, {**MIDPOINT, "integrationTime": True}):
            with self.assertRaises(ValueError): checkpoint(2, policy).validate()
        checkpoint(None, EULER, 1).validate()
        with self.assertRaises(ValueError): checkpoint(None, MIDPOINT, 1).validate()
        checkpoint(1, MIDPOINT, 1).validate()
        with self.assertRaises(ValueError): checkpoint(2, MIDPOINT, 2).validate()

    def test_completed_candidates_must_match_the_verified_decoder(self):
        frontier = checkpoint(3, None)
        row = frontier.branches.pop()
        candidate = {**row["spec"], **row["metadata"]}
        frontier.scheduler["completed"].append(candidate)
        decoder = SimpleNamespace(config=SimpleNamespace(max_seq_len=16), blocks=())
        frontier.bind_verified_cache(decoder)
        decoder.blocks = range(1)
        with self.assertRaises(ValueError): frontier.bind_verified_cache(decoder)
        candidate["layerLoop"] = MIDPOINT
        frontier.bind_verified_cache(decoder)
        candidate["layerLoop"] = EULER
        with self.assertRaises(ValueError): frontier.validate()

    def test_saved_layer_reports_cannot_contradict_their_candidate(self):
        frontier = checkpoint(2, MIDPOINT)
        row = frontier.branches[0]
        session = row["session"]
        report = {"policy": EULER}
        session["invocation"]["regions.0"] = {"last_generation_layer_loop": report}
        with self.assertRaises(ValueError): frontier.validate()
        report["policy"] = MIDPOINT
        frontier.validate()
        session["cursor"].metadata["last_generation_layer_loop"] = {"policy": EULER}
        with self.assertRaises(ValueError): frontier.validate()
        frontier.branches.clear()
        frontier.scheduler["completed"].append({**row["spec"], **row["metadata"],
            "layerLoopEvidence": {"owners": {"regions.0": report}}})
        frontier.validate()
        report["policy"] = EULER
        with self.assertRaises(ValueError): frontier.validate()


if __name__ == "__main__": unittest.main()
