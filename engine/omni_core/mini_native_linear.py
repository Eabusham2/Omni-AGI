"""Mini linear leaf at the native model's explicit construction boundary.

The constructor recipe provides shape/initialization only; no Basic learned
owner can become a Mini leaf. Whole-forest callers still need a complete
Mini domain and outer learning transaction before selecting this backend.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import struct
import threading
from types import MappingProxyType

import torch

from . import mini_littlebit_ops
from .acceleration import acceleration_enabled
from .basic_activity import activity_geometry
from .basic_brain_factory import (
    BasicBrainPlan, _arguments, basic_brain_plan_record, require_basic_brain_plan,
)
from .mini_checkpoint_context import mini_checkpoint_active
from .mini_littlebit import MiniLayout
from .mini_littlebit_learning import littlebit_linear
from .native_core_paging import NativeCorePager, current_native_core_pager
from .native_projection_construction import native_projection_construction
from .offload import NeuralStateResourcePause, ResourcePolicy


_KEY = object()
_LEARNING = ContextVar("omni_mini_linear_learning", default=None)
_ACTION_PATHS = frozenset(f"decoder.{head}.{projection}"
    for head in ("action_policy", "internal_action_policy") for projection in ("hidden", "projection"))


@dataclass(frozen=True, slots=True)
class _MiniMatrixLayouts:
    plan: BasicBrainPlan
    profile: str
    owners: MappingProxyType


def _mini_matrix_layouts(plan, selected=None, *, runtime_profile=None):
    from .mini_native_architecture import RUNTIME_PROFILE, mini_factor_layouts

    if selected is None:
        profile = RUNTIME_PROFILE if runtime_profile is None else runtime_profile
        return _MiniMatrixLayouts(plan, profile, MappingProxyType(mini_factor_layouts(basic_brain_plan_record(plan), profile)))
    if (type(selected) is not _MiniMatrixLayouts or selected.plan is not plan
            or runtime_profile is not None and runtime_profile != selected.profile):
        raise ValueError("Mini constructor cannot borrow another selected factor plan")
    return selected


def mini_training_binding(view, owner=None):
    """Borrow a live owner transaction; context copies grant no new custody."""
    scope = _LEARNING.get()
    if scope is None:
        return None
    transactions, reservations, thread = scope
    primary = view.owner
    selected = primary if owner is None else owner
    if selected is not primary and selected is not getattr(view, "bias_owner", None):
        raise RuntimeError("Mini view cannot borrow a different learned owner")
    current = transactions.get(selected)
    if current is None or thread != threading.get_ident():
        raise RuntimeError("Mini learning scope does not include this active owner")
    return current.training_state, reservations


def _inference_geometry(value, width):
    if type(value) is not torch.Tensor or not value.is_inference():
        return activity_geometry(value, width)
    # An inference-mode activation has the same CPU geometry but cannot supply
    # a Torch mutation counter. It is consumed synchronously, never cached.
    if (value.device.type != "cpu" or value.dtype != torch.float32 or value.layout != torch.strided
            or value.is_conj() or value.is_neg() or value.requires_grad or not value.ndim
            or value.shape[-1] != width or any(stride < 0 for stride in value.stride())
            or value.numel() > ((1 << 53) - 1) // 4):
        raise ValueError("Mini inference requires matching dense CPU F32 last-axis activity")
    return tuple(value.shape[:-1]), value.numel() // width


class MiniNativeLinear(torch.nn.Module):
    """One packed replacement for the real model's ordinary linear role."""

    def __init__(self, key, owner, pager, shape):
        if key is not _KEY:
            raise TypeError("Mini linear needs an issued native construction scope")
        super().__init__()
        self.owner = owner
        self._pager = pager
        self.in_features, self.out_features, self.has_bias = shape
        self.training = False

    def forward(self, activity):
        binding = mini_training_binding(self)
        if binding is not None:
            state, reservations = binding
            _, samples = activity_geometry(activity, self.in_features, allow_grad=True)
            ranks = sum(self.owner.layout.ranks)
            factor_elements = ranks * (self.in_features + self.out_features)
            scratch = 32 * (factor_elements + samples * (self.in_features + self.out_features + ranks)) + 4096
            from .mini_training_spill import mini_qat_operation
            with mini_qat_operation(self._pager, reservations, scratch, "Mini QAT graph admission"):
                return littlebit_linear(activity, state, _payer=self._pager.shared_resource_policy if acceleration_enabled() else None)
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Mini gradients require an explicit learning scope; inference needs eval/no_grad")
        leading, samples = _inference_geometry(activity, self.in_features)
        from .mini_linear_acceleration import _batch_projection, _batch_scratch_hint

        # This can only authorize budgeting optional scratch. A retained
        # qualification must still prove its whole source after admission.
        batch_active = acceleration_enabled() and _batch_scratch_hint(self, samples)
        policy = self._pager.shared_resource_policy
        # Account for an optional contiguous input, output and finite check,
        # and the transient Python scalars in a single decoded reference row.
        scratch = (activity.numel() * 4 + samples * self.out_features * 5
                   + 128 * (self.in_features + self.out_features) + 4096)
        batch_scratch = 0
        if batch_active:
            # Bound simultaneous Python tuples/scalars for both qualification
            # outputs and all packed factor intermediates; no dense weights.
            ranks = sum(self.owner.layout.ranks)
            batch_scratch = 256 * (min(samples, 32) * (self.in_features + self.out_features + ranks)
                + self.in_features + self.out_features + ranks) + 4096
            if self.owner.layout.scale_group != 1:
                from .mini_projection_abi import kernel_layout
                batch_scratch += 3 * kernel_layout(self.owner.layout).payload_bytes
        try:
            reservation = policy.reserve_ram(scratch + batch_scratch, "Mini CPU linear activity and output",
                _optional_coalesced=batch_active)
        except NeuralStateResourcePause:
            if not batch_active:
                raise
            batch_active = False
            reservation = policy.reserve_ram(scratch, "Mini CPU linear activity and output")
        with reservation as lease:
            flat = activity.reshape(samples, self.in_features)
            result = torch.empty((samples, self.out_features), dtype=torch.float32, device="cpu")
            with self.owner.inference(pager=self._pager) as source:
                for first in range(0, samples, 32):
                    rows = flat[first:first + 32]
                    projected = _batch_projection(self, source, rows) if batch_active else None
                    if projected is not None:
                        result[first:first + len(rows)].copy_(torch.tensor(projected, dtype=torch.float32, device="cpu"))
                    else:
                        projection = source.projection
                        if len(rows) > 1 and acceleration_enabled():
                            values_iter = mini_littlebit_ops._ordered_reference_rows(projection, (row.tolist() for row in rows))
                        else:
                            values_iter = (projection.forward(row.tolist()) for row in rows)
                        for offset, values in enumerate(values_iter):
                            if source.bias is not None:
                                values = tuple(value + bias for value, bias in zip(values, source.bias))
                            result[first + offset].copy_(torch.tensor(values, dtype=torch.float32, device="cpu"))
            if not torch.isfinite(result).all():
                raise ValueError("Mini CPU projection produced an unrepresentable activation")
            lease.mark_allocated(result.numel() * result.element_size())
            return result.reshape(*leading, self.out_features)

    @torch.no_grad()
    def transpose_projection(self, activity):
        """Apply the original published LittleBit factors in reverse, without bias."""
        if self.training or _LEARNING.get() is not None:
            raise RuntimeError("Mini tied projection requires committed inference")
        leading, samples = _inference_geometry(activity, self.out_features)
        scratch = (activity.numel() * 4 + samples * self.in_features * 5
                   + 128 * (self.in_features + self.out_features + sum(self.owner.layout.ranks)) + 4096)
        with self._pager.shared_resource_policy.reserve_ram(scratch, "Mini tied sensory projection") as lease:
            flat = activity.reshape(samples, self.out_features)
            result = torch.empty((samples, self.in_features), dtype=torch.float32, device="cpu")
            with self.owner.inference(pager=self._pager) as source:
                for index, row in enumerate(flat):
                    values = source.projection.input_adjoint(row.tolist())
                    result[index].copy_(torch.tensor(values, dtype=torch.float32, device="cpu"))
            if not torch.isfinite(result).all():
                raise ValueError("Mini tied projection produced an unrepresentable activation")
            lease.mark_allocated(result.numel() * result.element_size())
            return result.reshape(*leading, self.in_features)

    @contextmanager
    def learning(self, *, expected_revision):
        with mini_linear_learning(((self, expected_revision),)) as (transaction,):
            yield transaction


@contextmanager
def mini_linear_learning(expected_revisions):
    """Use one paged owner publication across a real group of Mini projections."""
    allowed = (MiniNativeLinear,)
    # A convolution can opt into this convenience interface for its main
    # matrix only; a biased convolution must issue both owners explicitly.
    import sys
    module = sys.modules.get(__package__ + ".mini_native_convolution")
    if module is not None and hasattr(module, "MiniNativeConvolution"):
        allowed += (module.MiniNativeConvolution,)
    if (type(expected_revisions) is not tuple or not expected_revisions or any(
            type(item) is not tuple or len(item) != 2 or type(item[0]) not in allowed
            for item in expected_revisions)):
        raise TypeError("Mini learning needs exact issued views and expected revisions")
    pager = expected_revisions[0][0]._pager
    if any(layer._pager is not pager for layer, _ in expected_revisions):
        raise ValueError("Mini learning requires one exact pager for all participating views")
    bindings = tuple((layer.owner, revision) for layer, revision in expected_revisions)
    with mini_owner_learning(pager, bindings) as transactions:
        yield transactions


@contextmanager
def mini_owner_learning(pager, expected_revisions):
    """Issue one protected group covering each learned owner in a source graph."""
    if _LEARNING.get() is not None or not torch.is_grad_enabled():
        raise RuntimeError("Mini requires a non-overlapping gradient learning scope")
    from .mini_paged_owner import mini_group_update

    with mini_group_update(pager, expected_revisions) as transactions:
        owned = MappingProxyType({owner: transaction
            for (owner, _), transaction in zip(expected_revisions, transactions, strict=True)})
        with ExitStack() as reservations:
            token = _LEARNING.set((owned, reservations, threading.get_ident()))
            try:
                yield transactions
            finally:
                _LEARNING.reset(token)


class _LinearFactory:
    def __init__(self, plan, pager, queue, layouts):
        self.plan, self.pager, self.queue, self.layouts = plan, pager, queue, layouts
        self.thread = threading.get_ident()
        self.cursor = 0
        self.busy = self.failed = self.closed = False

    def construct(self, native_type, arguments, keywords):
        if (self.closed or self.busy or self.failed or self.cursor >= len(self.queue)
                or self.thread != threading.get_ident()
                or current_native_core_pager() is not self.pager):
            raise RuntimeError("Mini planned linear constructor scope is no longer active")
        self.busy = True
        try:
            request, recipe = self.queue[self.cursor]
            view = self._leaf(native_type, request, recipe, arguments, keywords)
            self.cursor += 1
            return view
        except BaseException:
            self.failed = True
            raise
        finally:
            self.busy = False

    def _leaf(self, native_type, request, recipe, arguments, keywords):
        from .model import PackedAdaptiveBitLinear
        if native_type is not PackedAdaptiveBitLinear or request.kind != "linear":
            raise TypeError("Mini linear scope refuses a different native operator family")
        return self._construct(request, recipe, arguments, keywords)

    def _construct(self, request, owner_recipe, arguments, keywords):
        require_basic_brain_plan(self.plan)
        values = _arguments(arguments, keywords, ("in_features", "out_features", "bias"),
                            ("in_features", "out_features", "bias", "scale", "online_learning_rate"))
        width, rows, bias = (values.get("in_features"), values.get("out_features"), values.get("bias", False))
        expected = request.declaration.layout
        if (type(width) is not int or type(rows) is not int or type(bias) is not bool
                or (width, rows, bias) != (expected.columns, expected.rows, expected.bias)):
            raise ValueError("Mini linear changed its exact planned constructor geometry")
        scale = values.get("scale")
        scale = math.sqrt(3.0 / (width + rows)) if scale is None else scale
        rate = values.get("online_learning_rate", 1.0)
        if (type(scale) not in (int, float) or not 0 < scale <= 65504
                or struct.pack("<e", scale) != struct.pack("<e", request.declaration.shared_scale)
                or type(rate) not in (int, float) or rate != (4.0 if request.module_path in _ACTION_PATHS else 1.0)):
            raise ValueError("Mini linear changed its planned scale or ordinary rate hint")
        owner = self._matrix_owner(owner_recipe)
        return MiniNativeLinear(_KEY, owner, self.pager, (width, rows, bias))

    def _matrix_owner(self, owner_recipe, *, padding_idx=None):
        from .mini_paged_owner import MiniPagedProjection, _CHECKPOINT_LOAD
        from .mini_projection_birth import MiniProjectionBirthRecipe, initialize_mini_projection

        recipe = MiniProjectionBirthRecipe.from_basic_owner(owner_recipe, seed=self.plan.seed, padding_idx=padding_idx)
        layout = self.layouts.get(recipe.qualified_name)
        if type(layout) is not MiniLayout or (layout.rows, layout.cols) != (recipe.rows, recipe.cols):
            raise ValueError("Mini matrix has no exact qualified layout in its selected factor plan")
        if self._deferred():
            return MiniPagedProjection(self.pager, name=recipe.qualified_name, layout=layout,
                                       has_bias=recipe.bias, _loading=_CHECKPOINT_LOAD)
        policy = self.pager.shared_resource_policy
        with initialize_mini_projection(recipe, reserve_ram=policy.reserve_ram, layout=layout) as streams:
            require_basic_brain_plan(self.plan)
            return MiniPagedProjection(self.pager, name=recipe.qualified_name, layout=layout,
                                       has_bias=recipe.bias, streams=streams)

    def _deferred(self):
        return mini_checkpoint_active(self.pager)


@contextmanager
def mini_linear_construction(plan, pager, *module_paths, _matrix_layouts=None):
    """Issue ordered normal model constructors from the sealed Basic topology plan."""
    if (type(plan) is not BasicBrainPlan or type(pager) is not NativeCorePager
            or type(pager.shared_resource_policy) is not ResourcePolicy
            or not module_paths or any(type(path) is not str for path in module_paths)):
        raise TypeError("Mini linear needs the exact trusted topology, pager and owner path")
    if current_native_core_pager() is not None:
        raise RuntimeError("Mini linear component construction cannot overlap another pager construction")
    require_basic_brain_plan(plan)
    selected = frozenset(module_paths)
    requests = tuple(item for item in plan.requests if item.module_path in selected and item.kind == "linear")
    if tuple(item.module_path for item in requests) != module_paths:
        raise ValueError("Mini linears must select distinct declared topology paths in order")
    owners = {item["qualifiedName"]: item for item in basic_brain_plan_record(plan)["owners"]}
    layouts = _mini_matrix_layouts(plan, _matrix_layouts)
    factory = _LinearFactory(plan, pager, tuple((request, owners[request.module_path]) for request in requests), layouts.owners)
    if not pager._lock.acquire(blocking=False):
        raise RuntimeError("Mini linear needs exclusive pager construction")
    try:
        if any(owner.name in selected for owner in pager._owners.values()):
            raise ValueError("Mini ordered construction would rebind an existing owner path")
        with pager.construction(from_checkpoint=mini_checkpoint_active(pager)), native_projection_construction(factory):
            yield
            if factory.failed or factory.cursor != len(factory.queue):
                raise RuntimeError("Mini planned linear construction did not finish its ordered queue")
    finally:
        factory.closed = True
        pager._lock.release()
