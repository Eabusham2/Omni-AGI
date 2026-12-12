"""Training-free, block-mode refinement of a shared decoder window.

Equations 13–16 of https://arxiv.org/html/2605.23872v1 motivate the
normalized-time update. This is a bounded token-frontier/cache-first adaptation,
not a reproduction of that paper's model evaluations or a quality guarantee.
Policies are request activity, never learned parameters or saved model config.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import math


_POLICY = ContextVar("omni_middle_layer_residual_loop", default=None)
_FIELDS = ("version", "method", "steps", "width", "anchor", "cache", "integrationTime")


def validate_layer_loop_policy(value):
    if value is None: return None
    if (type(value) is not dict or set(value) != set(_FIELDS)
            or type(value["version"]) is not int or (value["version"], value["method"]) not in
                ((1, "anchored-euler"), (2, "anchored-midpoint")) or value["cache"] != "first"
            or type(value["steps"]) is not int or value["steps"] not in (2, 3)
            or type(value["width"]) is not int or value["width"] not in (3, 4)
            or type(value["anchor"]) not in (int, float) or not math.isfinite(value["anchor"])
            or not 0 <= value["anchor"] <= 1
            or type(value["integrationTime"]) is not int or value["integrationTime"] != 1
            or value["version"] == 2 and (value["steps"] != 2 or value["anchor"] != .5 or value["width"] != 4)):
        raise ValueError("invalid immutable middle-layer loop policy")
    return {key: float(value[key]) if key == "anchor" else value[key] for key in _FIELDS}


def current_layer_loop_policy():
    value = _POLICY.get()
    return None if value is None else dict(zip(_FIELDS, value))


def layer_loop_identity(): return _POLICY.get()


@contextmanager
def layer_loop_scope(value):
    policy = validate_layer_loop_policy(value)
    token = _POLICY.set(None if policy is None else tuple(policy[key] for key in _FIELDS))
    try:
        if policy is None:
            yield
        else:
            # Existing Auto receipts describe different arithmetic. Disable
            # qualification/legacy captured-route reuse, NOT real-owner status:
            # visible forward cancellation can legitimately tick a callback.
            from .whole_path_scheduler import request_qualification_gate
            from .decoder_path_execution import _REPLAY
            from .parameter_diagnostics import native_parameter_read_only
            replay = _REPLAY.set(True)
            try:
                with request_qualification_gate(lambda: False), native_parameter_read_only():
                    yield
            finally:
                _REPLAY.reset(replay)
    finally:
        _POLICY.reset(token)


def resolve_layer_loop_window(depth, policy=None):
    policy = current_layer_loop_policy() if policy is None else validate_layer_loop_policy(policy)
    if type(depth) is not int or depth < 0: raise ValueError("loop depth must be a nonnegative integer")
    if policy is None: return None
    if policy["version"] == 1:
        # Paused Euler candidates must keep their original depth and arithmetic.
        width = min(policy["width"], depth - 2)
        if width < 3: return None
    else:
        if depth == 0: return None
        # Leave both outer layers alone where possible. At depth two keep
        # the last layer as readout; at depth one reuse the sole real block.
        width = min(policy["width"], max(1, depth - 2))
    start = (depth - width) // 2
    return start, start + width


def decoder_layer_loop_policy(decoder, requested):
    policy = validate_layer_loop_policy(requested)
    if policy is None: return None
    def eligible(owner, ancestry):
        if id(owner) in ancestry: raise ValueError("cyclic native decoder cannot select a loop window")
        regions = tuple(getattr(owner, "regions", ()))
        if not regions: return resolve_layer_loop_window(len(owner.blocks), policy) is not None
        direct = [region.decoder for region in regions if not tuple(getattr(region.decoder, "regions", ()))]
        depth = max((len(child.blocks) for child in direct), default=0)
        return (resolve_layer_loop_window(depth, policy) is not None or any(
            eligible(region.decoder, ancestry | {id(owner)}) for region in regions
            if tuple(getattr(region.decoder, "regions", ()))))
    return policy if eligible(decoder, set()) else None


def anchored_euler(value, evaluate, *, steps, anchor, finite, cancelled):
    """K true h=1/K substeps; no pseudocode K-1 off-by-one or extrapolation."""
    current, first, completed = value, None, 0
    def fallback(reason, evaluations):
        if first is None: raise FloatingPointError("first loop anchor is nonfinite")
        return first, {"evaluations": evaluations, "dampedSubsteps": completed, "fallback": reason}
    for index in range(steps):
        cancelled()
        proposed = evaluate(current, index)
        if not finite(proposed): return fallback("nonfinite-refinement", index + 1)
        if first is None: first = proposed
        if anchor == 1:
            return first, {"evaluations": 1, "dampedSubsteps": 0, "fallback": None}
        current = current + (proposed - current) * (1.0 / steps)
        completed += 1
        if not finite(current): return fallback("nonfinite-damped-state", index + 1)
    cancelled()
    result = current if anchor == 0 else anchor * first + (1.0 - anchor) * current
    if not finite(result): return fallback("nonfinite-anchor-combination", steps)
    return result, {"evaluations": steps, "dampedSubsteps": completed, "fallback": None}


def anchored_midpoint(value, evaluate, *, finite, cancelled):
    """Two evaluations of the same block F; integrate its residual F(h) - h.

    The second evaluation sees the first half-update. Correct from the
    original input (not another half Euler step), then blend equally with
    the original block output. The first pass alone owns the lasting KV.
    """
    cancelled()
    first = evaluate(value, 0)
    if not finite(first): raise FloatingPointError("first loop anchor is nonfinite")
    middle = value + (first - value) * .5
    if not finite(middle):
        return first, {"evaluations": 1, "fallback": "nonfinite-midpoint"}
    cancelled()
    second = evaluate(middle, 1)
    cancelled()
    corrected = value + (second - middle)
    refined = .5 * first + .5 * corrected
    if not finite(refined):
        return first, {"evaluations": 2, "fallback": "nonfinite-refinement"}
    return refined, {"evaluations": 2, "fallback": None}


class _LiveSlots:
    def __init__(self, groups): self.groups = groups
    def get(self, group, depth): return self.groups[group][depth]
    def set(self, group, depth, value): self.groups[group][depth] = value


class _StageSlots:
    """COW pages only; ordinary tensor cache storage is borrowed read-only."""
    def __init__(self, groups, window):
        self.values = {}
        try:
            for group, layers in enumerate(groups):
                for depth in range(window[0], min(window[1], len(layers))):
                    original = layers[depth]
                    if original is None:
                        self.values[group, depth] = None
                        continue
                    key = original.key.fork() if callable(getattr(original.key, "fork", None)) else original.key
                    try:
                        value = original.value.fork() if callable(getattr(original.value, "fork", None)) else original.value
                    except BaseException:
                        if key is not original.key: key.close()
                        raise
                    self.values[group, depth] = type(original)(key, value)
        except BaseException:
            self.close()
            raise
    def get(self, group, depth): return self.values[group, depth]
    def set(self, group, depth, value):
        old = self.values[group, depth]
        # Paged attention appends into its fork; nonpaged attention returns
        # a new container whose tensors still own their actual storage.
        if old is not None and old is not value: old.close()
        self.values[group, depth] = value
    def promote(self, groups):
        for (group, depth), value in tuple(self.values.items()):
            old = groups[group][depth]
            if old is not None: old.close()
            groups[group][depth] = value
            self.values.pop((group, depth))
    def close(self):
        failure = None
        for key, value in tuple(self.values.items()):
            try:
                if value is not None: value.close()
            except BaseException as error: failure = failure or error
            else: self.values.pop(key)
        if failure is not None: raise failure


def run_cached_layer_stack(owner, hidden, *, depth, groups, apply_depth, policy, pager):
    """Execute actual depth/exchanges; commit one first-cache entry per token.

Both streamed prefill and incremental decode use one canonical token frontier.
Every stage reads the real previous-token KV, writes private COW pages, then
either discards them or promotes only the first evaluation's canonical cache.
"""
    window = resolve_layer_loop_window(depth, policy)
    live = _LiveSlots(groups)
    if window is None:
        for index in range(depth): hidden = apply_depth(hidden, index, live)
        return hidden
    import torch
    if owner.training or torch.is_grad_enabled(): raise RuntimeError("middle-layer looping is inference-only")
    if pager is None or not callable(getattr(pager.resource_policy, "reserve_ram", None)):
        raise RuntimeError("middle-layer looping needs an owned activity resource policy")
    if hidden.shape[1] != 1: raise ValueError("looped cache execution requires one canonical token frontier")
    for index in range(window[0]): hidden = apply_depth(hidden, index, live)
    slots = sum(max(0, min(window[1], len(group)) - window[0]) for group in groups)
    size = hidden.numel() * hidden.element_size() * 8 + 8192 + slots * 2048
    first = None
    with pager.resource_policy.reserve_ram(size, "damped loop activity and private KV ownership"):
        pager.admit_compute(size, "damped middle-layer loop state", device=hidden.device)
        def evaluate(value, iteration):
            nonlocal first
            stage = _StageSlots(groups, window)
            keep = False
            try:
                for index in range(*window):
                    pager.check_cancelled()
                    value = apply_depth(value, index, stage)
                if iteration == 0:
                    first, keep = stage, True
                return value
            finally:
                if not keep: stage.close()
        try:
            def finite(value): return bool(torch.isfinite(value).all())
            if policy["version"] == 2:
                hidden, report = anchored_midpoint(hidden, evaluate, finite=finite, cancelled=pager.check_cancelled)
            else:
                hidden, report = anchored_euler(hidden, evaluate, steps=policy["steps"], anchor=policy["anchor"],
                    finite=finite, cancelled=pager.check_cancelled)
            pager.check_cancelled()
            first.promote(groups)
        finally:
            if first is not None: first.close()
    # Metadata belongs to the invocation frame, not parameters/checkpoints.
    previous = getattr(owner, "last_generation_layer_loop", None)
    if not isinstance(previous, dict) or previous.get("policy") != policy:
        previous = {"policy": dict(policy), "mode": "block", "cacheProtocol": "token-frontier-first",
            "windows": 0, "evaluations": 0, "finiteAnchorFallbacks": 0}
    owner.last_generation_layer_loop = {**previous, "windows": previous["windows"] + 1,
        "evaluations": previous["evaluations"] + report["evaluations"], "window": list(window),
        "finiteAnchorFallbacks": previous["finiteAnchorFallbacks"] + int(report["fallback"] is not None),
        "lastFallback": report["fallback"]}
    for index in range(window[1], depth): hidden = apply_depth(hidden, index, live)
    return hidden


def run_full_layer_stack(owner, hidden, *, depth, group_depths, apply_depth, policy, pager):
    """No retained caller cache, but the same causal token-frontier loop law."""
    import torch
    if owner.training or torch.is_grad_enabled(): raise RuntimeError("middle-layer looping is inference-only")
    if pager is None: raise RuntimeError("middle-layer looping needs a bounded working pager")
    size = hidden.numel() * hidden.element_size() + 8192
    groups = [[None] * count for count in group_depths]
    with pager.resource_policy.reserve_ram(size, "full looped output activity"):
        pager.admit_compute(size, "full looped output activity", device=hidden.device)
        result = torch.empty_like(hidden)
        try:
            for position in range(hidden.shape[1]):
                pager.check_cancelled()
                result[:, position:position + 1] = run_cached_layer_stack(owner, hidden[:, position:position + 1],
                    depth=depth, groups=groups, apply_depth=apply_depth, policy=policy, pager=pager)
        finally:
            failure = None
            for group in groups:
                for cache in group:
                    try:
                        if cache is not None: cache.close()
                    except BaseException as error: failure = failure or error
            if failure is not None: raise failure
        return result
