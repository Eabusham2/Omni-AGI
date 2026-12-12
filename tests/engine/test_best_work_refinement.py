"""Tiny inference-only checks. No brain, trained weights, or training job."""
from contextlib import nullcontext
from types import SimpleNamespace
import math
import unittest

import torch

from omni_core.best_work import BranchSpec
from omni_core.best_work_layer_loop import best_work_layer_loop_policy
from omni_core.model import CausalSelfAttention
from omni_core.residual_loop import (
    anchored_midpoint, current_layer_loop_policy, layer_loop_scope, resolve_layer_loop_window,
    run_cached_layer_stack, run_full_layer_stack,
)


def request(owner, index, stage=1, **options):
    return best_work_layer_loop_policy(owner, BranchSpec(index, 42, .6, index == 0), stage, **options)


class BestWorkRefinement(unittest.TestCase):
    def test_stage_and_depth_are_independent_of_branch_budget(self):
        for depth, window in [(0, None), (1, (0, 1)), (2, (0, 1)), (3, (1, 2)),
                              (4, (1, 3)), (5, (1, 4)), (6, (1, 5)), (12, (4, 8))]:
            owner = SimpleNamespace(blocks=range(depth))
            for stage in (1, 2, 3):
                for index in range(17):
                    policy = request(owner, index, stage)
                    looped = index % 2 or (stage > 1 and index == 0)
                    if not depth or not looped:
                        self.assertIsNone(policy)
                    else:
                        self.assertEqual(policy["steps"], 2)
                        self.assertEqual(resolve_layer_loop_window(depth, policy), window)
            self.assertEqual(request(owner, 1, legacy=True) is None, depth < 5)
        nested = SimpleNamespace(regions=[SimpleNamespace(decoder=SimpleNamespace(blocks=range(1)))])
        self.assertIsNotNone(request(SimpleNamespace(regions=[SimpleNamespace(decoder=nested)]), 1))

    def test_midpoint_uses_updated_hidden_state_and_only_a_finite_anchor(self):
        seen = []
        def evaluate(hidden, index):
            seen.append((hidden, index))
            return hidden * hidden
        def run(evaluate):
            return anchored_midpoint(2., evaluate, finite=math.isfinite, cancelled=lambda: None)
        result, report = run(evaluate)
        self.assertEqual(seen, [(2., 0), (3., 1)])
        self.assertEqual(result, 6.)  # (4 + (2 + (9 - 3))) / 2
        self.assertEqual(report["evaluations"], 2)
        self.assertEqual(run(lambda x, i: 4. if i == 0 else math.nan)[0], 4.)
        with self.assertRaises(FloatingPointError):
            run(lambda _x, _i: math.inf)

    @torch.no_grad()
    def test_shared_window_replay_matches_full_pass_and_retains_one_kv_per_token(self):
        # Use the production attention cache with parameter-free projections.
        # The same block object must receive both evaluations, with the same
        # previous-token cache, never the extra speculative position.
        pager = SimpleNamespace(check_cancelled=lambda: None, admit_compute=lambda *a, **kw: None,
            resource_policy=SimpleNamespace(reserve_ram=lambda *a: nullcontext()))
        for depth in (1, 2, 3, 4, 6):
            calls = []
            def block(position):
                def project(hidden, offset):
                    calls.append((position, offset))
                    return (hidden.unsqueeze(1),) * 3
                return SimpleNamespace(training=False, _project=project,
                    _attend=lambda q, k, v, offset: (q + v.mean(dim=-2, keepdim=True) * .05).squeeze(1))
            owner = SimpleNamespace(training=False, blocks=[block(i) for i in range(depth)])
            def apply(hidden, i, slots):
                value, cache = CausalSelfAttention.forward_cached(owner.blocks[i], hidden, slots.get(0, i))
                slots.set(0, i, cache)
                return value
            values = torch.tensor([[[.5, 1.], [.25, -.5]]])
            def decode(policy):
                slots = [[None] * depth]
                try:
                    output = [run_cached_layer_stack(owner, value, depth=depth, groups=slots, apply_depth=apply,
                        policy=policy, pager=pager) for value in values.split(1, dim=1)]
                    self.assertTrue(all(slot.key.shape[-2] == 2 for slot in slots[0]))
                    return torch.cat(output, dim=1)
                finally:
                    for slot in slots[0]:
                        if slot is not None: slot.close()
            baseline = decode(None)
            calls.clear()
            policy = request(owner, 0, 2)
            start, end = resolve_layer_loop_window(depth, policy)
            with layer_loop_scope(policy):
                actual = decode(policy)
                order = [*range(end), *range(start, end), *range(end, depth)]
                self.assertEqual(calls, [(i, offset) for offset in (0, 1) for i in order])
                full = run_full_layer_stack(owner, values, depth=depth, group_depths=[depth],
                    apply_depth=apply, policy=policy, pager=pager)
                self.assertTrue(torch.equal(actual, full))
            self.assertIsNone(current_layer_loop_policy())
            self.assertTrue(torch.equal(baseline, decode(None)))
            self.assertFalse(torch.equal(actual, baseline))
