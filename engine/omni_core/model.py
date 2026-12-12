"""Ternary decoder-only language model used by an OmniCortex brain."""

import hashlib
import json
import math
import re
import sys
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, wraps
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .acceleration import acceleration_enabled
from .basic_query_memory import attention_queries as _basic_attention_queries
from .basic_shared_ttt import attention as _basic_shared_attention, read_logits as _basic_shared_logits
from .config import OmniConfig
from .native_projection_construction import construct_native_projection, construct_native_cortical_region, native_neural_activity
from .native_action_protocol import structural_schema, validate_structural_value
from .utf8_text_boundary import Utf8TextBoundary
from .generation_cursor import NativeGenerationCursor, NativeGenerationSuspended, validate_exact_memory_context
from .generation_invocation import GenerationMetadataOwner
from .ponder_frontier import NativeActivitySuspended
from .working_attention_paging import (
    PagedTensorSequence,
    SavedActivityTensor,
    WorkingAttentionCancelled,
    WorkingAttentionPager,
    current_working_attention_pager,
    exact_causal_attention,
    freeze_runtime_tensor,
    materialize_runtime_tensor,
)
from .native_core_paging import (
    NativePackedModuleMixin,
    current_native_core_pager,
    paged_projection_call,
)
from .packed_collective_hooks import (defer_packed_rows, packed_row_owner, current_packed_row_owner,
    packed_derivative_collective_active, capture_packed_derivative_binding, activate_packed_derivative_binding)
from .parameter_diagnostics import packed_diagnostic_write
from .packed_connections import (
    CONTACT_ROW_BUCKET,
    CONNECTION_STATE_VERSION,
    CONNECTION_STRENGTH_MAX,
    connection_strengths,
    connection_resistance,
    encode_connection_state,
    weighted_ternary_levels,
    PooledParallelConnections,
)
from .packed_native_kernel import packed_forward_i8, packed_input_gradient_f32
from . import packed_native_kernel as _packed_kernel
from . import standard_cpu_swiglu as _paired_swiglu
from . import standard_metal_residual_rms as _residual_rms
from . import standard_metal_rotary as _paired_rotary
from .regional_execution import regional_block_call
from .decoder_path_execution import capture_decoder_prefill, measured_isolated_prefill
from .exact_prefix_reuse import restore_exact_prefill, remember_exact_prefill
from .prefix_feature_bank import begin_feature_prefill
from .cached_activity_snapshot import retire_activity_siblings
from .cached_decoder_execution import cached_sampling_operation
from .cached_whole_operation_auto import reusable_cached_sampling_operation
from .prefill_whole_operation_auto import full_prefix_sampling_operation
from .forward_whole_operation_auto import measured_full_forward
from .native_token_sampling import sample_native_token, single_token_host_read
from .reply_execution_planner import dispatch_reply_sample, world_callback
from .expert_activation import (EXPERT_ACTIVATION_POLICY, overlapping_expert_gates,
    expert_activation_selection, _ADDITIONAL_EXPERT_SAMPLING)
from .residual_loop import (current_layer_loop_policy, decoder_layer_loop_policy, layer_loop_identity,
    layer_loop_scope, run_cached_layer_stack, run_full_layer_stack)


_NATIVE_PACKED_INITIALIZATION = ContextVar("omni_native_packed_initialization_generator", default=None)


def _ultra_decoder_read(method):
    """Opt-in real domain compute lease; ordinary tiers import no Ultra code."""
    @wraps(method)
    def scoped(self, *args, **kwargs):
        if hasattr(self, "_ultra_native_cortical_registry"):
            from .ultra_native_cortical_runtime import execution_read
            with execution_read(self, kind="forward"):
                return method(self, *args, **kwargs)
        return method(self, *args, **kwargs)
    return scoped


@contextmanager
def native_packed_initialization(generator):
    """Explicit opt-in local constructor RNG; ordinary tiers keep their draws."""
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("native packed initialization needs an owned CPU generator")
    token = _NATIVE_PACKED_INITIALIZATION.set(generator)
    try:
        yield
    finally:
        _NATIVE_PACKED_INITIALIZATION.reset(token)


ACTION_KINDS = (
    "talk",
    "tool",
    "imagine",
    "agent",
    "ponder",
    "learn",
    "evolve",
    "stop",
)


PACKED_TERNARY_WEIGHTS_PER_BYTE = 4
PACKED_TERNARY_OUTPUT_BLOCK = 64
PACKED_TERNARY_LEARN_SAMPLE_BLOCK = 256
PACKED_STABILITY_MAX = 15


def _zero_packed_state(module, target):
    flat = target.reshape(-1)
    for start in range(0, flat.numel(), 4096):
        count = min(4096, flat.numel() - start)
        replacement = torch.zeros(count, dtype=target.dtype, device=target.device)
        with packed_diagnostic_write(module, target, replacement, start=start):
            flat[start:start + count].zero_()


class _PackedRowMetaplasticity(NativePackedModuleMixin):
    """Compact per-contact strengths/resistance plus output-row resistance.

    Repeated successful plastic changes make that row harder, but never
    impossible, to change again. The state is checkpointed with the packed
    module and moves/offloads with it. A row-level approximation is deliberate:
    per-synapse floating eligibility would exceed the packed model's residency.
    """

    def _init_packed_stability(self, rows: int, has_bias: bool) -> None:
        width = int(getattr(self, "in_features", getattr(self, "embedding_dim", getattr(self, "_matrix_width", 0))))
        bias_width = int(getattr(self, "out_features", getattr(self, "out_channels", 0)))
        self.parallel_connections = PooledParallelConnections((int(rows), width), bias_width if has_bias else 0,
            pager=self._native_core_pager)
        self.register_buffer("_connection_state", self._native_buffer(
            "_connection_state", (int(rows), width),
            fill=None if self._native_loading_checkpoint else 0,
        ))
        self.register_buffer("_bias_connection_state", self._native_buffer(
            "_bias_connection_state", (1, bias_width),
            fill=None if self._native_loading_checkpoint else 0,
        ) if has_bias else None)
        self._connection_state_validated_version = -1
        self._bias_connection_state_validated_version = -1
        self.register_buffer(
            "_row_stability", self._native_buffer(
                "_row_stability", (int(rows),),
                fill=None if self._native_loading_checkpoint else 0,
            )
        )
        self.register_buffer(
            "_bias_row_stability",
            self._native_buffer("_bias_row_stability", (1,), fill=0)
            if has_bias else None,
        )
        self._packed_stability_strength = 0.0
        self._pending_stability_events = 0
        self._row_stability_validated_version = -1
        self._bias_row_stability_validated_version = -1

    def _packed_stability_changed(self) -> bool:
        bias = self._bias_row_stability
        return (
            self._connection_state_validated_version != int(self._connection_state._version)
            or (self._bias_connection_state is not None and
                self._bias_connection_state_validated_version != int(self._bias_connection_state._version))
            or
            self._row_stability_validated_version
            != int(self._row_stability._version)
            or (
                bias is not None
                and self._bias_row_stability_validated_version
                != int(bias._version)
            )
        )

    def configure_packed_stability(self, *, enabled: bool, strength: float) -> None:
        value = float(strength)
        if not math.isfinite(value) or value < 0:
            raise ValueError("packed stability strength must be finite and nonnegative")
        # The historical EWC coefficient operated on squared floating weight
        # differences. A fourfold conversion gives its default 0.025 a modest
        # 0.10 per-row resistance without storing a master or hard-freezing.
        self._packed_stability_strength = 4.0 * value if enabled else 0.0

    def drain_packed_stability_events(self) -> int:
        events = int(self._pending_stability_events)
        self._pending_stability_events = 0
        return events

    def packed_stability_status(self) -> Dict[str, object]:
        base = self._connection_state.numel() + (0 if self._bias_connection_state is None else self._bias_connection_state.numel())
        return {
            "baseTernaryConnectionCount": int(base),
            "connectionStateVersion": CONNECTION_STATE_VERSION,
            "connectionStrengthEncoding": "uint4-plus-one",
            "connectionStrengthRange": [1, CONNECTION_STRENGTH_MAX],
            "connectionStrengthBits": 4,
            "connectionResistanceBits": 4,
            "connectionStateBytes": int(self._connection_state.numel()) +
                (0 if self._bias_connection_state is None else int(self._bias_connection_state.numel())),
            **self.parallel_connections.storage_status(),
            "connectionStrengthOverflow": "allocate-independent-parallel-contact",
            "metaplasticityMode": "per-connection-uint4-and-output-row-resistance",
            "metaplasticityEnabled": self._packed_stability_strength > 0.0,
            "metaplasticityCheckpointBytes": int(self._row_stability.numel())
            + (
                0
                if self._bias_row_stability is None
                else int(self._bias_row_stability.numel())
            ),
            "metaplasticityMaximumLevel": PACKED_STABILITY_MAX,
        }

    def _validate_packed_stability(self, rows: int, device: torch.device) -> None:
        width = int(getattr(self, "in_features", getattr(self, "embedding_dim", getattr(self, "_matrix_width", 0))))
        state = self._connection_state
        if state.dtype != torch.uint8 or tuple(state.shape) != (int(rows), width) or state.device != device:
            raise ValueError("packed connection state shape, dtype or device is invalid")
        bias_width = int(getattr(self, "out_features", getattr(self, "out_channels", 0)))
        bias_state = self._bias_connection_state
        if (bias_state is not None) != bool(getattr(self, "has_bias", False)):
            raise ValueError("packed bias connection state presence is invalid")
        if bias_state is not None and (bias_state.dtype != torch.uint8 or
                tuple(bias_state.shape) != (1, bias_width) or bias_state.device != device):
            raise ValueError("packed bias connection state shape, dtype or device is invalid")
        self._connection_state_validated_version = int(state._version)
        self._bias_connection_state_validated_version = int(bias_state._version) if bias_state is not None else -1
        resistance = self._row_stability
        if (
            resistance.dtype != torch.uint8
            or resistance.shape != (int(rows),)
            or resistance.device != device
            or bool((resistance > PACKED_STABILITY_MAX).any())
        ):
            raise ValueError("packed output-row stability state is invalid")
        bias = self._bias_row_stability
        if (bias is not None) != bool(getattr(self, "has_bias", False)):
            raise ValueError("packed bias-row stability presence is invalid")
        if bias is not None and (
            bias.dtype != torch.uint8
            or bias.shape != (1,)
            or bias.device != device
            or bool((bias > PACKED_STABILITY_MAX).any())
        ):
            raise ValueError("packed bias-row stability state is invalid")
        self._row_stability_validated_version = int(resistance._version)
        self._bias_row_stability_validated_version = (
            int(bias._version) if bias is not None else -1
        )

    def authoritative_connection_tensors(self) -> Tuple[torch.Tensor, ...]:
        values = (self._connection_state,)
        return values if self._bias_connection_state is None else values + (self._bias_connection_state,)

    def connection_state_for(self, packed: torch.Tensor) -> Optional[torch.Tensor]:
        if packed is self._packed_forward_weight:
            return self._connection_state
        if packed is getattr(self, "_packed_forward_bias", None):
            return self._bias_connection_state
        return None

    def bounded_optional_state_defaults(self, specs, prefix):
        # Only pre-strength native checkpoints receive defaults. A partially
        # missing v2 state is corruption, not a request to reset learned gains.
        fields = [name for name in ("_connection_state", "_bias_connection_state")
                  if getattr(self, name) is not None]
        present = [prefix + name in specs for name in fields]
        if any(present) and not all(present):
            raise ValueError("native connection state is incomplete")
        if any(present):
            return {}
        if any(name.startswith(prefix + "parallel_connections.pages.") for name in specs):
            raise ValueError("parallel contacts require saved base connection state")
        defaults = {}
        for name in fields:
            target = getattr(self, name)
            defaults[name] = torch.zeros((), dtype=target.dtype, device=target.device).expand_as(target)
        return defaults

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        self.prepare_bounded_state_load(state_dict, prefix)
        defaults = self.bounded_optional_state_defaults(state_dict, prefix)
        for name, value in defaults.items():
            state_dict[prefix + name] = value
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                    missing_keys, unexpected_keys, error_msgs)

    @torch.no_grad()
    def set_connection_strengths_(self, values: torch.Tensor, *, bias: bool = False) -> None:
        target = self._bias_connection_state if bias else self._connection_state
        if target is None or values.shape != target.shape:
            raise ValueError("connection strength replacement has an invalid shape")
        replacement = encode_connection_state(values.to(target.device), connection_resistance(target))
        with packed_diagnostic_write(self, target, replacement):
            target.copy_(replacement)

    def connection_strengths(self, *, bias: bool = False) -> torch.Tensor:
        target = self._bias_connection_state if bias else self._connection_state
        if target is None:
            raise ValueError("projection has no bias connections")
        return connection_strengths(target)

    def _parallel_endpoint(self, key):
        role, row, column, _ = self.parallel_connections.parse_key(key)
        self.parallel_connections._validate_endpoint(row, column, role == "b")
        return role, row, column

    def capture_packed_topology_boundary(self):
        return self.parallel_connections.capture_packed_topology_boundary()

    def restore_topology_boundary(self, boundary):
        self.parallel_connections.restore_topology_boundary(boundary)

    def prepare_bounded_state_load(self, specs, prefix):
        self.bounded_optional_state_defaults(specs, prefix)
        self.parallel_connections.prepare_bounded_state_load(specs, prefix + "parallel_connections.")

    @torch.no_grad()
    def add_parallel_connection_(self, row: int, column: int, *, sign: int = 0,
                                 strength: int = 1, bias: bool = False):
        return self.parallel_connections.add(row, column, sign, strength, bias=bias)

    def iter_parallel_connection_records(self, *, bias=False, start=0, end=None):
        yield from self.parallel_connections.iter_records(bias=bias, start=start, end=end)

    def parallel_connection_records(self, *, bias=False, start=0, end=None):
        return list(self.iter_parallel_connection_records(bias=bias, start=start, end=end))

    def parallel_connection_scratch_bytes(self, *, bias=False, start=0, end=None):
        return self.parallel_connections.scratch_bytes(bias=bias, start=start, end=end)

    @torch.no_grad()
    def restore_parallel_connections_(self, records, *, bias=False, start=0, end=None):
        self.parallel_connections.replace_records(records, bias=bias, start=start, end=end)

    @torch.no_grad()
    def install_parallel_connection_records_(self, records, *, bias=False, start=0, end=None):
        """Apply one bounded contact stream batch without dropping earlier batches."""
        self.parallel_connections.replace_records(records, bias=bias, start=start, end=end, prune=False)

    @torch.no_grad()
    def copy_parallel_connections_from_(self, source):
        """Copy an unchanged native contact identity into a fresh wider owner."""
        self.parallel_connections.copy_from(source.parallel_connections)

    def weighted_connection_rows(self, levels, state, *, start=0, bias=False):
        result = weighted_ternary_levels(levels, state)
        for _key, row, column, sign, connection in self.iter_parallel_connection_records(bias=bias, start=start, end=start + levels.shape[0]):
            if result.dtype != torch.int64:
                result = result.to(torch.int64)
            result[row - start, column] += ((sign & 3) - 1) * ((connection & 15) + 1)
        return result

    def effective_weighted_bias(self):
        if self._bias_connection_state is None:
            return None
        levels = self.effective_bias().reshape(1, -1)
        return self.weighted_connection_rows(levels, self._bias_connection_state, bias=True)[0]

    @torch.no_grad()
    def learn_parallel_connections_(self, packed, row_start, gradient, rate, scale, generator=None):
        bias = packed is getattr(self, "_packed_forward_bias", None)
        changed = 0
        records = self.iter_parallel_connection_records(bias=bias, start=row_start, end=row_start + gradient.shape[0])
        for key, row, column, packed_sign, connection in records:
            value = ((packed_sign & 3) - 1) * ((connection & 15) + 1)
            derivative = gradient[row - row_start, column]
            resistance = connection >> 4
            probability = -torch.expm1(-derivative.abs() * (float(rate) / float(scale)) /
                (1.0 + resistance * max(self._packed_stability_strength, 1.0 / 16.0)))
            from .training_randomness import learning_rand
            if not bool(learning_rand((), device=gradient.device, generator=generator) < probability):
                continue
            direction = 1 if float(derivative) < 0 else -1 if float(derivative) > 0 else 0
            if not direction:
                continue
            updated = value + direction
            if abs(updated) > CONNECTION_STRENGTH_MAX:
                self.add_parallel_connection_(row, column, sign=direction, bias=bias)
            else:
                new_sign = 0x54 | ((1 if updated > 0 else -1 if updated < 0 else 0) + 1)
                new_state = max(1, abs(updated)) - 1 | (min(15, resistance + 1) << 4)
                self.parallel_connections.update(key, new_sign, new_state)
            changed += 1
        return changed


def pack_ternary_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pack exact ``{-1, 0, +1}`` rows into canonical two-bit codes.

    Codes are row-padded with ternary zero so a row never shares a byte with
    another row. A caller may use the result either as a forward cache or as
    its authoritative, mutable synaptic storage.
    """

    if weight.ndim != 2:
        raise ValueError("packed ternary linear weight must be a matrix")
    if weight.dtype != torch.int8:
        raise ValueError("packed ternary linear weight must use int8 levels")
    if not bool(((weight >= -1) & (weight <= 1)).all()):
        raise ValueError("packed ternary linear weight contains an invalid level")
    rows, columns = weight.shape
    packed_columns = (int(columns) + 3) // 4
    padded_columns = packed_columns * 4
    codes = (weight.to(torch.int16) + 1).to(torch.uint8)
    if padded_columns != int(columns):
        padding = torch.ones(
            (int(rows), padded_columns - int(columns)),
            dtype=torch.uint8,
            device=weight.device,
        )
        codes = torch.cat((codes, padding), dim=1)
    lanes = codes.reshape(int(rows), packed_columns, 4)
    return (
        lanes[:, :, 0]
        | (lanes[:, :, 1] << 2)
        | (lanes[:, :, 2] << 4)
        | (lanes[:, :, 3] << 6)
    ).contiguous()


def unpack_ternary_weight_rows(
    packed: torch.Tensor,
    in_features: int,
    start: int = 0,
    end: Optional[int] = None,
    *,
    validate_reserved: bool = True,
) -> torch.Tensor:
    """Decode one bounded output-row block to int8 for integer matmul.

    Public callers validate reserved packed codes by default. Native runtime
    projections validate their authoritative packed tensor on mutation, then
    omit per-block validation to avoid accelerator-to-host synchronization.
    """

    if packed.ndim != 2 or packed.dtype != torch.uint8:
        raise ValueError("packed ternary weight must be a uint8 matrix")
    stop = int(packed.shape[0]) if end is None else int(end)
    if start < 0 or stop < start or stop > int(packed.shape[0]):
        raise ValueError("packed ternary row range is invalid")
    selected = packed[int(start) : stop]
    lanes = torch.stack(
        tuple((selected >> shift) & 0x03 for shift in (0, 2, 4, 6)),
        dim=-1,
    ).reshape(stop - int(start), -1)
    lanes = lanes[:, : int(in_features)]
    if validate_reserved and bool((lanes == 3).any()):
        raise ValueError("packed ternary weight contains a reserved code")
    return (lanes.to(torch.int8) - 1).contiguous()


@torch.no_grad()
def _apply_packed_gradient_rows(
    packed: torch.Tensor,
    width: int,
    row_start: int,
    gradient: torch.Tensor,
    rate: float,
    scale: torch.Tensor,
    generator: Optional[torch.Generator] = None,
    row_stability: Optional[torch.Tensor] = None,
    stability_strength: float = 0.0,
    connection_state: Optional[torch.Tensor] = None,
) -> int:
    """Apply a bounded stochastic step directly to authoritative 2-bit rows."""
    deferred = defer_packed_rows(
        packed, width, row_start, gradient, rate, scale,
        row_stability, stability_strength,
    )
    if deferred is not None:
        return int(deferred)
    row_end = int(row_start) + int(gradient.shape[0])
    levels = unpack_ternary_weight_rows(
        packed, width, row_start, row_end, validate_reserved=False
    )
    owner = current_packed_row_owner()
    if connection_state is None and owner is not None:
        getter = getattr(owner, "connection_state_for", None)
        connection_state = getter(packed) if callable(getter) else None
    state = None if connection_state is None else connection_state[row_start:row_end]
    if state is not None and (state.dtype != torch.uint8 or state.shape != gradient.shape or state.device != packed.device):
        raise ValueError("packed per-connection learning state is invalid")
    # ``gradient`` is with respect to a physical projection weight, whereas
    # one ternary level changes that weight by ``scale``. Convert a physical
    # SGD-sized update to level units; multiplying by scale here would make
    # wider/smaller-gain layers artificially unable to learn.
    strength = gradient.abs() * (float(rate) / float(scale))
    if state is not None:
        strength = strength / (1.0 + connection_resistance(state).float() *
                              max(float(stability_strength), 1.0 / 16.0))
    if row_stability is not None and stability_strength > 0.0:
        if (
            row_stability.dtype != torch.uint8
            or row_stability.ndim != 1
            or row_stability.device != packed.device
            or row_end > row_stability.numel()
        ):
            raise ValueError("packed row stability shape, dtype or device is invalid")
        strength = strength / (
            1.0
            + float(stability_strength)
            * row_stability[row_start:row_end].float().unsqueeze(-1)
        )
    probability = -torch.expm1(-strength)
    from .training_randomness import learning_rand
    draws = learning_rand(
        probability.shape,
        dtype=probability.dtype,
        device=probability.device,
        generator=generator,
    )
    signed = levels if state is None else weighted_ternary_levels(levels, state)
    maximum = 1 if state is None else CONNECTION_STRENGTH_MAX
    parallel_changes = 0
    if state is not None and owner is not None:
        parallel_changes = owner.learn_parallel_connections_(packed, row_start, gradient, rate, scale, generator)
        saturated = ((draws < probability) & ((gradient < 0) & (signed == maximum) |
                     (gradient > 0) & (signed == -maximum)))
        for local_row, column in torch.nonzero(saturated, as_tuple=False).tolist():
            owner.add_parallel_connection_(int(row_start) + local_row, column,
                sign=1 if float(gradient[local_row, column]) < 0 else -1,
                bias=packed is getattr(owner, "_packed_forward_bias", None))
            parallel_changes += 1
    movement = torch.where(
        (draws < probability) & (gradient < 0) & (signed < maximum),
        1,
        torch.where(
            (draws < probability) & (gradient > 0) & (signed > -maximum),
            -1,
            0,
        ),
    ).to(torch.int8)
    changed = int((movement != 0).sum().item())
    if changed:
        updated = signed + movement
        replacement = pack_ternary_weight(updated.sign())
        with packed_diagnostic_write(current_packed_row_owner(), packed, replacement, start=int(row_start) * packed.shape[1]):
            packed[row_start:row_end].copy_(replacement)
        if state is not None:
            resistance = connection_resistance(state).to(torch.int16)
            resistance = torch.where(movement.ne(0), (resistance + 1).clamp_max(15), resistance)
            replacement_state = encode_connection_state(updated.abs().to(torch.int16).clamp_min(1), resistance)
            with packed_diagnostic_write(owner, connection_state, replacement_state, start=int(row_start) * width):
                state.copy_(replacement_state)
        if row_stability is not None and stability_strength > 0.0:
            rows = row_stability[row_start:row_end]
            grew = movement.ne(0).any(dim=1)
            replacement_rows = torch.where(
                    grew,
                    (rows.to(torch.int16) + 1).clamp_max(PACKED_STABILITY_MAX)
                    .to(torch.uint8),
                    rows,
                )
            with packed_diagnostic_write(current_packed_row_owner(), row_stability, replacement_rows, start=row_start):
                rows.copy_(replacement_rows)
    return changed + parallel_changes


def _quantize_activation_int8(
    inputs: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    values = inputs.float()
    scale = (values.detach().abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(
        torch.finfo(torch.float32).eps
    )
    quantized = (values / scale).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale


_ORIGINAL_ROUTE_QUANTIZER = _quantize_activation_int8
_ROUTER_PROJECTION_GROUP = ContextVar("omni_private_router_projection_group", default=None)


class _RouterProjectionGroup:
    # TensorFold's grouped routed rows stage their common activity once.
    # Here only the short-lived input encoding is shared; the individual
    # packed leaves still run their own exact owner reads, contacts and output.
    __slots__ = ("inputs", "projection", "version", "encoding", "quiet")

    def __init__(self, inputs, quiet):
        self.inputs, self.quiet = inputs, quiet
        self.projection = self.version = self.encoding = None

    def encode(self, inputs, owner):
        if (inputs is not self.inputs or owner is not self.projection
                or _quantize_activation_int8 is not _ORIGINAL_ROUTE_QUANTIZER or not self.quiet()):
            self.encoding = None
            return _quantize_activation_int8(inputs)
        version = inputs._version
        if self.version != version or self.encoding is None:
            self.version, self.encoding = version, _quantize_activation_int8(inputs)
        return self.encoding


def _packed_router_logits(projections, inputs):
    if (not acceleration_enabled() or torch.is_grad_enabled() or _ROUTER_PROJECTION_GROUP.get() is not None
            or len(projections) < 3 or type(inputs) is not torch.Tensor or inputs.ndim != 2
            or inputs.is_inference() or inputs.dtype != torch.float32 or not 0 < inputs.numel() <= 16384
            or inputs.device.type not in {"cpu", "mps", "cuda", "xpu"}
            or any(type(projection) is not PackedAdaptiveBitLinear or projection.out_features != 1
                for projection in projections)):
        return torch.cat([projection(inputs) for projection in projections], dim=-1)
    from .exact_prefix_reuse import _autocast_active, _modes_clear
    from .trusted_backend_extensions import ordinary_native_observers_qualified

    def quiet():
        return (ordinary_native_observers_qualified() and sys.getprofile() is None and sys.gettrace() is None
            and getattr(sys, "monitoring", None) is None and _modes_clear() and not _autocast_active()
            and torch.autograd.forward_ad._current_level < 0 and not torch.autograd._profiler_enabled())

    if not quiet():
        return torch.cat([projection(inputs) for projection in projections], dim=-1)
    group = _RouterProjectionGroup(inputs, quiet)
    token = _ROUTER_PROJECTION_GROUP.set(group)
    try:
        outputs = []
        for projection in projections:
            group.projection = projection
            outputs.append(projection(inputs))
        return torch.cat(outputs, dim=-1)
    finally:
        group.encoding = group.projection = None
        _ROUTER_PROJECTION_GROUP.reset(token)


PACKED_INTEGER_INPUT_BLOCK = 256




def _native_packed_projection(function, activity, signs, states, width, rows, owner, *, transpose=False):
    """Direct packed backend, or an admitted raw-packed CPU transfer tile."""
    accelerated = acceleration_enabled()
    if accelerated and owner is not None and "_owned_staged_readout_projection" in vars(owner):
        from .staged_readout_projection import prepared_readout_projection
        prepared = prepared_readout_projection(function, activity, signs, states, width, rows, owner, transpose=transpose)
        if prepared is not None: return prepared
    if accelerated and owner is not None and not transpose and activity.device.type == "cuda":
        # Only the measured cached-layer owner may retain the integer rows on
        # CUDA/ROCm. Unqualified, ordinary and floating operations stay literal.
        resident = sys.modules.get(__package__ + ".cached_decoder_native")
        if resident is not None:
            projected = resident.maybe_resident_cached_projection(function, activity, signs, states, width, rows,
                owner, transpose=transpose)
            if projected is not None:
                return projected
    _auto_policy = getattr(getattr(owner, "_native_core_pager", None), "shared_resource_policy", None)
    _measure_original = False
    _routing_allowed = True
    if accelerated and owner is not None and (getattr(_auto_policy, "_cooperative_projection_auto", False)
                                              or getattr(_auto_policy, "_cooperative_cpu_winners", False)):
        from .operation_auto_registry import PRIVATE_OPERATION
        from .regional_execution import _ACTIVE_REGIONAL
        from .trusted_backend_extensions import current_backend_fingerprint
        private_operation = PRIVATE_OPERATION.get()
        if private_operation and getattr(_auto_policy, "_cooperative_projection_auto", False) is True:
            # Only an explicitly opened fitted scope loads this module. The
            # private guard stays active; this cannot train or re-price a plan.
            fitted = sys.modules.get(__package__ + ".fitted_standard_projection")
            if fitted is not None:
                selected = fitted.replay_fitted_projection(function, activity, signs, states,
                    width, rows, owner, transpose=transpose)
                if selected is not None: return selected
        _routing_allowed = (not private_operation and _ACTIVE_REGIONAL.get() is None
                            and current_backend_fingerprint() is None)
        _routing_manager = getattr(_auto_policy, "device_resources", None)
        if _routing_allowed and _routing_manager is not None:
            _routing_allowed = ((_routing_manager.settings.get("regionalExecution") or {}).get("enabled") is not True)
            _provider = getattr(_routing_manager, "regional_execution_provider", None)
            if _routing_allowed and callable(_provider):
                _routing_allowed = _provider().get("active") is not True
    if accelerated and owner is not None and getattr(_auto_policy, "_cooperative_projection_auto", False) is True:
        from .packed_native_kernel import is_original_standard_operator
        from .operation_auto_registry import PRIVATE_OPERATION
        from .trusted_backend_extensions import current_backend_fingerprint
        _measure_original = (_routing_allowed and not PRIVATE_OPERATION.get() and current_backend_fingerprint() is None
                             and is_original_standard_operator(function))
    if _measure_original:
        hint = owner.__dict__.get("_cooperative_cpu_projection")
        if (activity.device.type == "cpu" and hint is not None
                and hint.get("measured_search") is not None and hint["policy"] is _auto_policy
                and hint.get("cpu_row_workers", 1) == 1
                and (hint.get("cpu_row_allowance") is None or hint["cpu_row_allowance"] == torch.get_num_threads())
                and hint["settings"] is _auto_policy.device_resources.settings
                and hint["pager"] is owner._native_core_pager
                and hint["geometry"] == (activity.shape[0], width, rows)
                and hint["function"] is function and hint["code"] is getattr(function, "__code__", None)
                and hint.get("dtype", torch.int8) == activity.dtype
                and hint.get("transpose", False) == transpose and hint["uses"] < hint["cadence"]):
            hint["uses"] += 1
            # Stay inside the original chosen CPU row. Do not move any
            # audits, Stop, or live contact reads ahead of other rows.
            if (_packed_kernel._STANDARD_DECODE_TARGET and hint.get("cpu_only_leaf") is True
                    and rows == PACKED_TERNARY_OUTPUT_BLOCK and hint["geometry"][0] == 1
                    and function is _packed_kernel._ORIGINAL_STANDARD_I8_OPERATOR
                    and (leaf_rows := _packed_kernel._STANDARD_CPU_ONLY_AUTO_LEAF_OUTPUTS.get(width)) is not None
                    and type(owner) is PackedAdaptiveBitLinear
                    and leaf_rows == owner.out_features):
                return function(activity, signs, states, width, rows, validate_reserved=False, _cpu_only_auto_leaf=True)
            return function(activity, signs, states, width, rows, validate_reserved=False)
        if hint is not None and hint.get("measured_search") is not None:
            state = hint["measured_search"].states.get(hint["measured_key"])
            if state is not None:
                state["uses"] = state["cadence"]
        from .standard_measured_projection import maybe_standard_measured_projection
        projected = maybe_standard_measured_projection(function, activity, signs, states, width, rows, owner, transpose=transpose)
        if projected is not None:
            return projected
    if accelerated and owner is not None and activity.device.type == "cpu" and not transpose:
        _graph_policy = getattr(getattr(owner, "_native_core_pager", None), "shared_resource_policy", None)
        _graph_manager = getattr(_graph_policy, "device_resources", None)
        if _routing_allowed and getattr(_graph_policy, "_cooperative_cpu_winners", False):
            _fast_cpu = owner.__dict__.get("_cooperative_cpu_projection")
            if (_fast_cpu is not None and _fast_cpu["policy"] is _graph_policy
                    and _fast_cpu.get("cpu_row_workers", 1) == 1
                    and (_fast_cpu.get("cpu_row_allowance") is None or _fast_cpu["cpu_row_allowance"] == torch.get_num_threads())
                    and _fast_cpu["settings"] is _graph_manager.settings
                    and _fast_cpu["pager"] is owner._native_core_pager
                    and _fast_cpu["geometry"] == (activity.shape[0], width, rows)
                    and _fast_cpu["function"] is function and _fast_cpu["code"] is getattr(function, "__code__", None)
                    and getattr(function, "__name__", None) == "packed_forward_i8" and activity.dtype == torch.int8
                    and _fast_cpu["uses"] < _fast_cpu["cadence"]):
                _fast_cpu["uses"] += 1
                return function(activity, signs, states, width, rows, validate_reserved=False)
        _automatic_cooperation = _routing_allowed and getattr(_graph_policy, "_cooperative_projection_auto", False) is True
        if _automatic_cooperation and getattr(function, "__name__", None) == "packed_forward_i8" and activity.dtype == torch.int8:
            from .cooperative_projection import maybe_cooperative_projection
            projected = maybe_cooperative_projection(function, activity, signs, states, width, rows, owner, transpose=transpose)
            if projected is not None:
                return projected
        if not _automatic_cooperation and _graph_manager is not None and any(entry.get("enabled") is True
                and str(entry.get("deviceId", "")).startswith("graphnpu:")
                for entry in _graph_manager.settings.get("allocations", ())):
            # A graph allocation can offer a measured route, but a declined
            # candidate must not issue an unmeasured direct NPU projection.
            from .cooperative_projection import maybe_cooperative_projection
            projected = maybe_cooperative_projection(function, activity, signs, states, width, rows, owner, transpose=transpose)
            if projected is not None:
                return projected
    try:
        return function(activity, signs, states, width, rows, validate_reserved=False)
    except NotImplementedError:
        if activity.device.type in {"cpu", "npu", "tpu", "lpu", "xpu"}:
            # Optional native targets must use their actually qualified packed
            # operation. A later unsupported invocation cannot turn into CPU
            # arithmetic while the selected backend remains labelled native.
            raise
    pager = getattr(owner, "_native_core_pager", None)
    policy = getattr(pager, "shared_resource_policy", None)
    reserve = getattr(policy, "reserve_ram", None)
    sample_bytes = max(1, (width if not transpose else rows) * activity.element_size() + (width if transpose else rows) * 8)
    transfer_limit = int(getattr(pager, "chunk_bytes", 4 * 1024 * 1024))
    samples = max(1, min(PACKED_INTEGER_INPUT_BLOCK, transfer_limit // sample_bytes))
    result = torch.zeros((activity.shape[0], width if transpose else rows),
        dtype=torch.float32 if transpose else torch.int64, device=activity.device)
    for r0 in range(0, rows, PACKED_TERNARY_OUTPUT_BLOCK):
        r1 = min(rows, r0 + PACKED_TERNARY_OUTPUT_BLOCK)
        for s0 in range(0, activity.shape[0], samples):
            s1 = min(activity.shape[0], s0 + samples)
            scratch = (r1 - r0) * ((width + 3) // 4 + (width if states is not None else 0))
            scratch += (s1 - s0) * ((r1 - r0 if transpose else width) * activity.element_size() + (width if transpose else r1 - r0) * 8) + 4096
            if pager is not None and pager.reserve_admission is not None:
                pager.reserve_admission(scratch, torch.device("cpu"))
            lease = reserve(scratch, "direct packed CPU fallback transfer") if callable(reserve) else nullcontext()
            with lease:
                cpu_activity = (activity[s0:s1, r0:r1] if transpose else activity[s0:s1]).to(device="cpu").contiguous()
                cpu_signs = signs[r0:r1].to(device="cpu").contiguous()
                cpu_states = None if states is None else states[r0:r1].to(device="cpu").contiguous()
                output = function(cpu_activity, cpu_signs, cpu_states, width, r1 - r0, validate_reserved=False).to(activity.device)
                if transpose:
                    result[s0:s1].add_(output)
                else:
                    result[s0:s1, r0:r1].copy_(output)
    return result


_ORDINARY_PACKED_PROJECTION = _native_packed_projection
_ORDINARY_PACKED_PROJECTION_CODE = _native_packed_projection.__code__
_ORDINARY_PACKED_PROJECTION_ADDRESS = id(_ORDINARY_PACKED_PROJECTION_CODE)


# Historical native grouping geometries. The live offer below starts with
# one measured, warmed B1 QKV projection and requires an exclusive observer
# boundary: a live library audit can edit a not-yet-run stock row block.
_METAL_DECODE_GEOMETRIES = frozenset(((768, 256), (1024, 512), (4096, 256), (4096, 512), (4096, 1024),
    (512, 261), (672, 261), (768, 261), (1024, 261), (2048, 261), (4096, 261),
    (256, 768), (384, 1152), (512, 1536), (672, 2016), (768, 2304), (1024, 3072),
    (256, 256), (384, 384), (512, 512), (672, 672), (768, 768), (1024, 1024),
    (256, 1536), (384, 2304), (512, 3072), (672, 4032), (768, 4608), (1024, 6144),
    (1152, 384), (1536, 512), (2016, 672), (2304, 768), (3072, 1024)))
_METAL_BIAS_ONLY_DECODE_GEOMETRIES = frozenset(((384, 1152), (512, 3072), (672, 2016), (1024, 1024)))
_METAL_SPARSE_DECODE_GEOMETRIES = frozenset(((672, 2016), (512, 3072)))
# Measured short prompts: all of these stay below the SIMD-matrix selector's
# eight-sample entry. Each tuple is (samples, input width, output rows).
_METAL_SHORT_PREFILL_GEOMETRIES = frozenset((samples, columns, rows)
    for samples in (2, 4, 7) for width in (256, 672, 1024)
    for columns, rows in ((width, width), (width, width * 3), (width, width * 6), (width * 3, width)))
_CPU_GROUPED_DECODE_GEOMETRIES = frozenset(((2048, 1024), (2048, 2048),
    (2688, 2048), (4096, 2048), (4096, 4096),
    (512, 1536), (768, 2304), (1024, 3072),
    # On these measured one-token SwiGLU shapes, group only the up projection.
    (320, 1920), (384, 2304), (512, 3072), (640, 3840),
    # Width 672 uses the exact 32-input native tail; the square did not win.
    (672, 2016), (672, 4032), (2016, 672)))
# New measured shapes use the startup witness, not an audited code read.
_CPU_GROUPED_DECODE_QUIET_GEOMETRIES = frozenset(((1280, 3840), (1280, 1280),
    (1536, 1536), (2304, 768), (3072, 1024), (2048, 4096), (2688, 2688), (3200, 3200), (3840, 1280),
    (1024, 6144), (1536, 9216), (2048, 6144), (2048, 12288), (4096, 12288),
    (384, 1152), (640, 1920), (1536, 4608), (6144, 2048),
    # Complete B1 SwiGLU: group up only at 448/576, both at the wider sizes.
    (448, 2688), (576, 3456), (896, 5376), (2688, 896),
    (960, 5760), (2880, 960), (1152, 6912), (3456, 1152),
    # Measured complete native QKV and rotary paths, including the 32-column
    # remainder and a grown QKV with two bounded output panels.
    (416, 1248), (448, 1344), (480, 1440), (544, 1632), (576, 1728),
    (608, 1824), (704, 2112), (896, 2688), (960, 2880), (1792, 5376),
    (2304, 6912), (2688, 8064), (3072, 9216)))
# Measured complete CPU prefill paths: (samples, input width, output rows).
# For the 256-row QKV shape, one physical batch beat two 128-row batches
# with bit-identical QKV and rotary output. Logical prefill cuts stay fixed.
_CPU_TILED_PREFILL_GEOMETRIES = frozenset(((128, 512, 1536),
    (32, 1024, 3072), (64, 1024, 3072), (128, 1024, 3072), (256, 1024, 3072),
    (16, 1536, 4608), (32, 1536, 4608), (128, 1536, 4608),
    (32, 2048, 6144), (16, 3072, 9216), (32, 3072, 9216),
    (64, 3072, 9216), (128, 3072, 9216), (32, 4096, 12288),
    # These 512/1024-width feed-forward blocks win with both projections.
    (64, 512, 3072), (64, 1536, 512), (128, 512, 3072), (128, 1536, 512),
    (32, 1024, 6144), (32, 3072, 1024), (64, 1024, 6144), (64, 3072, 1024),
    (128, 1024, 6144), (128, 3072, 1024),
    # Keep the original down path at these larger hidden geometries.
    (16, 1536, 9216), (32, 1536, 9216), (64, 1536, 9216),
    (16, 2048, 12288), (32, 2048, 12288),
    (16, 3072, 18432), (32, 3072, 18432), (16, 4096, 24576), (32, 4096, 24576),
    # Square attention output: measured with the other prefill gates active.
    (128, 1024, 1024), (128, 1536, 1536), (32, 3072, 3072),
    (32, 4096, 4096)))
_METAL_DECODE_TORCH = (torch.Tensor, torch.tensor, torch.empty, torch.cat, torch.Tensor.__getitem__)
_METAL_DECODE_OPERATOR = packed_forward_i8
_METAL_DECODE_DUMP = getattr(torch._C, "_dispatch_dump_table", None)


@lru_cache(maxsize=1)
def _metal_decode_profile():
    import platform
    from .execution_compatibility import _darwin_hardware_value
    return (sys.platform == "darwin" and sys.version_info[:3] == (3, 11, 9)
        and sys.implementation.name == "cpython" and platform.machine() == "arm64"
        and platform.mac_ver()[0] == "26.3" and _darwin_hardware_value("machdep.cpu.brand_string") == "Apple M1"
        and torch.__version__ == "2.10.0" and torch.version.git_version == "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0")


def _metal_decode_dispatch_is_stock():
    # The fused launch removes repeated creation of input views, output and
    # descriptor tensors. A dispatcher registration can observe those even
    # without an active dispatch mode, so qualify the actual backend rows.
    dump = _METAL_DECODE_DUMP
    if dump is None or torch._C._dispatch_dump_table is not dump:
        return False
    for op, key, row in (
        ("aten::slice.Tensor", "MPS", "RegisterCompositeExplicitAutograd_0.cpp:10288 [default backend kernel]"),
        ("aten::as_strided", "MPS", "RegisterMPS_0.cpp:3037 [kernel]"),
        ("aten::lift_fresh", "MPS", "RegisterCompositeExplicitAutograd_0.cpp:14773 [default backend kernel]"),
        ("aten::lift_fresh", "CPU", "RegisterCompositeExplicitAutograd_0.cpp:14773 [default backend kernel]"),
        ("aten::empty.memory_format", "MPS", "RegisterMPS_0.cpp:7544 [kernel]"),
        ("aten::cat", "MPS", "RegisterMPS_0.cpp:4551 [kernel]"),
    ):
        if not any(line.startswith(key + ": registered at ") and line.endswith("/" + row)
                for line in dump(op).splitlines()):
            return False
    return True


def _stock_metal_decode_owner(activity, packed, states, owner, width, rows, *, clean_run=False):
    """Qualify the real resident owner and ordinary native observer boundary."""
    import gc
    from torch.utils._python_dispatch import _get_current_dispatch_mode
    from . import jsonl_span_runtime
    from .native_core_paging import NativeCorePager
    from .offload import ResourcePolicy
    from .operation_auto_registry import PRIVATE_OPERATION
    from .regional_execution import _ACTIVE_REGIONAL
    from .trusted_backend_extensions import ordinary_native_observers_qualified

    if (sys.getprofile is not jsonl_span_runtime.PROFILE or sys.gettrace is not jsonl_span_runtime.TRACE
            or jsonl_span_runtime.profile() is not None or jsonl_span_runtime.trace() is not None
            or gc.callbacks or _get_current_dispatch_mode() is not None or torch.overrides._get_current_function_mode_stack()
            or torch._C._are_functorch_transforms_active() or torch.autograd._profiler_enabled()
            or torch.jit.is_tracing() or torch.jit.is_scripting() or torch.compiler.is_compiling()
            or not ordinary_native_observers_qualified() or not _metal_decode_profile()
            or type(owner) is not PackedAdaptiveBitLinear or owner.training or current_packed_row_owner() is not owner
            or PRIVATE_OPERATION.get() or _ACTIVE_REGIONAL.get() is not None
            or "_owned_staged_readout_projection" in vars(owner)
            or type(activity) is not _METAL_DECODE_TORCH[0] or type(packed) is not _METAL_DECODE_TORCH[0]
            or type(states) is not _METAL_DECODE_TORCH[0]
            or (torch.Tensor, torch.tensor, torch.empty, torch.cat, torch.Tensor.__getitem__) != _METAL_DECODE_TORCH
            or packed_forward_i8 is not _METAL_DECODE_OPERATOR
            or _packed_kernel.packed_forward_i8 is not _METAL_DECODE_OPERATOR
            or not jsonl_span_runtime.matches(_ORDINARY_PACKED_PROJECTION, id(_ORDINARY_PACKED_PROJECTION_CODE))):
        return None
    short_prefill = activity.shape[0] != 1
    if short_prefill and (owner.has_bias or (activity.shape[0], width, rows) not in _METAL_SHORT_PREFILL_GEOMETRIES):
        return None
    pager = owner._native_core_pager
    policy = pager.shared_resource_policy if type(pager) is NativeCorePager else None
    if (type(policy) is not ResourcePolicy or getattr(policy, "_cooperative_projection_auto", False)
            or getattr(policy, "_cooperative_cpu_winners", False)):
        return None
    manager = policy.device_resources
    if manager is not None and (callable(getattr(manager, "regional_execution_provider", None))
            or (manager.settings.get("regionalExecution") or {}).get("enabled") is True):
        return None
    registered = pager._owners.get(owner)
    if (registered is None or not registered.loaded or registered.pins <= 0 or registered.device != activity.device
            or owner._buffers.get("_packed_forward_weight") is not packed or owner._buffers.get("_connection_state") is not states):
        return None
    parallel = owner.parallel_connections
    if (type(parallel) is not PooledParallelConnections or type(parallel._by_bucket) is not dict
            or "iter_parallel_connection_records" in vars(owner) or "iter_records" in vars(parallel) or "_geometry" in vars(parallel)):
        return None
    if not clean_run and parallel._by_bucket:
        # This weight pass reads only the "w" buckets. Retain the separate
        # original bias projection and its "b" cursors, grants and Stop.
        if short_prefill or (width, rows) not in _METAL_BIAS_ONLY_DECODE_GEOMETRIES:
            return None
        keys = tuple(parallel._by_bucket)
        if len(keys) != 1 or type(keys[0]) is not tuple or len(keys[0]) != 2:
            return None
        role, bucket = keys[0]
        if type(role) is not str or role != "b" or type(bucket) is not int or bucket != 0:
            return None
    for namespace, name, fn, code, address in _METAL_DECODE_DEFINITIONS:
        if getattr(namespace, name) is not fn or not jsonl_span_runtime.matches(fn, address):
            return None
    if (getattr(PackedAdaptiveBitLinear, "iter_parallel_connection_records") is not _METAL_DECODE_DEFINITIONS[1][2]
            or not _metal_decode_dispatch_is_stock() or jsonl_span_runtime.profile() is not None
            or jsonl_span_runtime.trace() is not None or _get_current_dispatch_mode() is not None):
        return None
    return parallel


def _try_single_launch_metal_decode(activity, packed, states, owner, width, rows):
    """Use one exact integer projection grid per qualified owner."""
    if _stock_metal_decode_owner(activity, packed, states, owner, width, rows) is None:
        return None
    boundary = sys.modules.get(__package__ + ".standard_metal_decode_boundary")
    if boundary is None or not boundary.single_launch_allowed():
        return None  # The literal loop has not been bypassed yet.
    try:
        if activity.shape[0] != 1:
            return packed_forward_i8(activity, packed, states, width, rows, validate_reserved=False,
                                     _audited_row_block=PACKED_TERNARY_OUTPUT_BLOCK)
        return packed_forward_i8(activity, packed, states, width, rows, validate_reserved=False,
                                 _grouped_decode=not owner.has_bias)
    except NotImplementedError:
        return None  # Ordinary per-block dispatch retains the existing fallback.


def _try_clean_metal_weight_run(activity, packed, states, owner, width, rows, start):
    # Group only whole stock row-block boundaries between weight contacts.
    # Every contact-bearing block still does its original projection and
    # ordered cursor admissions before the next launch group can begin.
    parallel = owner.parallel_connections
    buckets = parallel._by_bucket
    end = rows
    has_weights = False
    for key in buckets:
        if type(key) is not tuple or len(key) != 2 or type(key[0]) is not str or type(key[1]) is not int:
            return None
        role, bucket = key
        if role == "b" and bucket == 0:
            continue
        if role != "w" or not 0 <= bucket < rows or bucket % CONTACT_ROW_BUCKET:
            return None
        has_weights = True
        block = bucket // PACKED_TERNARY_OUTPUT_BLOCK * PACKED_TERNARY_OUTPUT_BLOCK
        if start <= block < end:
            end = block
    if not has_weights or end - start < 4 * PACKED_TERNARY_OUTPUT_BLOCK:
        return None
    if _stock_metal_decode_owner(activity, packed, states, owner, width, rows, clean_run=True) is not parallel:
        return None
    try:
        return end, packed_forward_i8(activity, packed[start:end], states[start:end], width, end - start,
                                     validate_reserved=False, _audited_row_block=PACKED_TERNARY_OUTPUT_BLOCK)
    except NotImplementedError:
        return None


_METAL_DECODE_DEFINITIONS = tuple((namespace, name, fn, code, id(code)) for namespace, name in (
    (_packed_kernel, "packed_forward_i8"),
    (_PackedRowMetaplasticity, "iter_parallel_connection_records"),
    (PooledParallelConnections, "iter_records"), (PooledParallelConnections, "_geometry"),
    (_packed_kernel, "_metal_arguments"),
) for fn in (getattr(namespace, name),) for code in (fn.__code__,))


def _packed_ternary_forward(
    inputs: torch.Tensor,
    packed: torch.Tensor,
    in_features: int,
    out_features: int,
    weight_scale: torch.Tensor,
    connection_state: Optional[torch.Tensor] = None,
    connection_owner=None,
    connection_offset: int = 0,
    *,
    _paired=None,
) -> torch.Tensor:
    if inputs.shape[-1] != int(in_features):
        raise ValueError("packed ternary input width is invalid")
    accelerated = acceleration_enabled()
    group = _ROUTER_PROJECTION_GROUP.get() if accelerated else None
    quantized, activation_scale = (_quantize_activation_int8(inputs) if group is None else
        group.encode(inputs, connection_owner))
    flat = quantized.reshape(-1, int(in_features)).contiguous()
    if accelerated and _paired is not None:
        raw = _paired_swiglu.maybe_raw(_paired, inputs, flat, activation_scale, packed,
            weight_scale, connection_state, connection_owner, in_features, out_features, connection_offset)
        if raw is not None:
            return raw
    optional_native = flat.device.type in {"npu", "tpu", "lpu", "xpu"}
    if optional_native:
        from .optional_packed_kernels import (packed_add_contact_column, packed_integer_cat,
            packed_integer_to_float)
    scope = nullcontext(None)
    tiled_width = int(in_features)
    if (accelerated and tiled_width in (2048, 4096)
            and ((tiled_batch := flat.shape[0]) >= 128
                or (tiled_batch in (64, 96) and type(out_features) is int and out_features >= 2048))
            and flat.device.type == "cpu"
            and _native_packed_projection is _ORDINARY_PACKED_PROJECTION):
        if tiled_width == 4096 and tiled_batch >= 128:
            # Keep the established 4096 route's literal code read.
            stock_projection = _native_packed_projection.__code__ is _ORDINARY_PACKED_PROJECTION_CODE
        else:
            # 2048 and smaller 4096 batches did not emit this code audit.
            # Use the existing startup witness, or leave the route literal.
            from . import jsonl_span_runtime
            stock_projection = jsonl_span_runtime.matches(
                _ORDINARY_PACKED_PROJECTION, _ORDINARY_PACKED_PROJECTION_ADDRESS)
        if stock_projection:
            from .standard_cpu_tiled_i8 import qualified_geometry, workspace
            if qualified_geometry(flat, int(in_features), int(out_features)):
                scope = workspace(flat, inputs, connection_owner, packed_forward_i8)
    elif (accelerated and flat.shape[0] >= 16 and _packed_kernel._STANDARD_DECODE_TARGET and type(out_features) is int
            and (flat.shape[0], tiled_width, out_features) in _CPU_TILED_PREFILL_GEOMETRIES
            and flat.device.type == "cpu" and _native_packed_projection is _ORDINARY_PACKED_PROJECTION):
        from . import jsonl_span_runtime
        if jsonl_span_runtime.matches(_ORDINARY_PACKED_PROJECTION, _ORDINARY_PACKED_PROJECTION_ADDRESS):
            from .standard_cpu_tiled_i8 import workspace
            scope = workspace(flat, inputs, connection_owner, packed_forward_i8, extra_prefill=True)
    whole = None
    if (accelerated and flat.device.type == "mps" and flat.shape[0] == 1
            and (in_features, out_features) == (672, 2016) and (in_features, out_features) in _METAL_DECODE_GEOMETRIES
            and connection_offset == 0 and _paired is None
            and (boundary := sys.modules.get(__package__ + ".standard_metal_decode_boundary")) is not None
            and boundary.single_launch_allowed() and type(connection_owner) is PackedAdaptiveBitLinear
            and not connection_owner.has_bias and _native_packed_projection is _ORDINARY_PACKED_PROJECTION
            and _packed_kernel._metal_library is _packed_kernel._ORIGINAL_METAL_LIBRARY
            and _packed_kernel._metal_library.cache_info().currsize == 1):
        matrix = sys.modules.get(__package__ + ".metal_packed_i8_matrix")
        from . import jsonl_span_runtime
        selector = getattr(matrix, "maybe_dispatch_matrix_i8", None)
        if (selector is not None and selector is getattr(matrix, "_ORIGINAL_MATRIX_SELECTOR", None)
                and jsonl_span_runtime.matches(selector, getattr(matrix, "_ORIGINAL_MATRIX_SELECTOR_ID", None))):
            whole = _try_single_launch_metal_decode(flat, packed, connection_state, connection_owner, in_features, out_features)
    # Keep the original Metal row/contact interleave when the boundary is
    # unqualified. Replaying audit lookups ahead of a group is not equivalent.
    if (accelerated and _packed_kernel._STANDARD_DECODE_TARGET and flat.device.type == "cpu" and flat.shape[0] == 1
            and connection_offset == 0 and _paired is None
            and ((in_features, out_features) in _CPU_GROUPED_DECODE_GEOMETRIES
                or (in_features, out_features) in _CPU_GROUPED_DECODE_QUIET_GEOMETRIES)
            and _native_packed_projection is _ORDINARY_PACKED_PROJECTION):
        from .standard_cpu_tiled_i8 import grouped_decode_i8
        whole = grouped_decode_i8(flat, packed, connection_state, connection_owner, int(in_features), int(out_features))
    blocks: List[torch.Tensor] = [] if whole is None else [whole]
    with scope as tiled:
        for start in range(0, int(out_features), PACKED_TERNARY_OUTPUT_BLOCK) if whole is None else ():
            end = min(int(out_features), start + PACKED_TERNARY_OUTPUT_BLOCK)
            state = None if connection_state is None else connection_state[start:end]
            signs = packed[start:end]
            output = None if tiled is None else tiled.project(flat, signs, state, int(in_features), end - start)
            if output is None:
                output = _native_packed_projection(packed_forward_i8, flat, signs, state,
                    int(in_features), end - start, connection_owner)
            if connection_owner is not None:
                for _key, row, column, sign, strength in connection_owner.iter_parallel_connection_records(start=start + connection_offset, end=end + connection_offset):
                    gain = ((sign & 3) - 1) * ((strength & 15) + 1)
                    if gain:
                        local_row = row - start - connection_offset
                        if optional_native:
                            packed_add_contact_column(output, local_row, flat[:, column], gain)
                        else:
                            output[:, local_row].add_(flat[:, column].to(torch.int64) * gain)
            blocks.append(output)
    integer_output = (packed_integer_cat(blocks, dim=-1) if optional_native else torch.cat(blocks, dim=-1)).reshape(
        *inputs.shape[:-1], int(out_features)
    )
    floating_output = packed_integer_to_float(integer_output) if optional_native else integer_output.float()
    return (
        floating_output
        * activation_scale
        * weight_scale.detach().float()
    ).to(inputs.dtype)


def _packed_ternary_input_gradient(
    grad_output: torch.Tensor,
    packed: torch.Tensor,
    in_features: int,
    out_features: int,
    weight_scale: torch.Tensor,
    connection_state: Optional[torch.Tensor] = None,
    connection_owner=None,
    connection_offset: int = 0,
) -> torch.Tensor:
    flat_output = grad_output.reshape(-1, int(out_features)).float().contiguous()
    flat_input = _native_packed_projection(packed_input_gradient_f32, flat_output, packed, connection_state,
        int(in_features), int(out_features), connection_owner, transpose=True)
    if connection_owner is not None:
        for _key, row, column, sign, strength in connection_owner.iter_parallel_connection_records(start=connection_offset, end=connection_offset + int(out_features)):
            gain = ((sign & 3) - 1) * ((strength & 15) + 1)
            if gain:
                flat_input[:, column].add_(flat_output[:, row - connection_offset] * gain)
    flat_input.mul_(weight_scale.detach().float())
    return flat_input.to(grad_output.dtype).reshape(*grad_output.shape[:-1], int(in_features))


class _PackedOnlyTernaryLinear(torch.autograd.Function):
    """Autograd for inputs only; synapses are updated by an explicit local rule."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        inputs: torch.Tensor,
        packed: torch.Tensor,
        scale: torch.Tensor,
        in_features: int,
        out_features: int,
        module: "PackedAdaptiveBitLinear",
        autograd_trigger: torch.Tensor,
        _paired=None,
    ) -> torch.Tensor:
        ctx.in_features = int(in_features)
        ctx.out_features = int(out_features)
        ctx.module = module
        ctx.packed_backward_binding = capture_packed_derivative_binding(module)
        # Keep only the module owner. A saved accelerator packed reference
        # would silently defeat layer eviction for the entire backward graph.
        # The online rule already uses mutable current synapses, not a dense
        # frozen forward-weight shadow.
        ctx.save_for_backward(inputs)
        if _paired is None:
            output = _packed_ternary_forward(
                inputs, packed, ctx.in_features, ctx.out_features, scale, module._connection_state, module,
            )
        else:
            output = _packed_ternary_forward(
                inputs, packed, ctx.in_features, ctx.out_features, scale, module._connection_state, module,
                _paired=_paired,
            )
        if module.has_bias:
            output = output + (
                module.effective_weighted_bias().to(output.dtype)
                * scale.detach().to(output.dtype)
            )
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        (inputs,) = ctx.saved_tensors
        with activate_packed_derivative_binding(ctx.packed_backward_binding, ctx.module), \
                ctx.module._packed_residency_scope(grad_output.device):
            grad_input = _packed_ternary_input_gradient(
                grad_output,
                ctx.module.packed_forward_weight(),
                ctx.in_features,
                ctx.out_features,
                ctx.module._packed_forward_scale,
                ctx.module._connection_state,
                ctx.module,
            )
            if ctx.module.training:
                ctx.module.learn_from_gradient(
                    inputs,
                    grad_output,
                    ctx.module.online_learning_rate,
                )
        ordinary = (grad_input, None, None, None, None, None, None)
        return ordinary + (None,) if len(ctx.needs_input_grad) == 8 else ordinary


class PackedAdaptiveBitLinear(_PackedRowMetaplasticity, nn.Module):
    """A packed-authoritative ternary projection with direct discrete updates.

    It has no dense floating weight parameter, latent master, or per-weight
    optimizer moments. Four signs occupy one byte; every base contact also
    carries one byte of integer strength/resistance. ``learn_from_gradient`` consumes activations
    and downstream gradients in bounded row blocks and stochastically moves
    each eligible contact by one discrete strength or sign level. The stochastic update
    keeps subthreshold gradients capable of learning over repeated events
    without retaining a second full-sized weight tensor.

    This is the native cortical projection used by the current decoder and
    associated modalities.
    """

    ternary = True
    ternary_eligible = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        *,
        scale: Optional[float] = None,
        online_learning_rate: float = 1.0,
    ) -> None:
        super().__init__()
        self._init_native_paging()
        if int(in_features) <= 0 or int(out_features) <= 0:
            raise ValueError("packed ternary dimensions must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.has_bias = bool(bias)
        initial_scale = (
            math.sqrt(3.0 / (self.in_features + self.out_features))
            if scale is None
            else float(scale)
        )
        if not math.isfinite(initial_scale) or initial_scale <= 0.0:
            raise ValueError("packed ternary scale must be finite and positive")
        if not math.isfinite(float(online_learning_rate)) or float(online_learning_rate) < 0:
            raise ValueError("online_learning_rate must be finite and nonnegative")
        self.register_buffer(
            "_packed_forward_weight",
            self._native_buffer("_packed_forward_weight", (
                self.out_features, (self.in_features + 3) // 4,
            )),
        )
        self.register_buffer(
            "_packed_forward_bias",
            (
                self._native_buffer("_packed_forward_bias", (
                    1, (self.out_features + 3) // 4,
                ), fill=None if self._native_loading_checkpoint else 0x55)
                if self.has_bias
                else None
            ),
        )
        self.register_buffer(
            "_packed_forward_scale",
            torch.tensor(initial_scale, dtype=torch.float32),
        )
        self.register_buffer(
            "_online_learning_rate",
            torch.tensor(float(online_learning_rate), dtype=torch.float32),
        )
        # One scalar makes a standalone first projection participate in normal
        # loss.backward() even when token/sensory inputs have no gradient. It
        # is not an optimizer parameter or a second synaptic weight array.
        self.register_buffer(
            "_autograd_trigger", torch.zeros((), requires_grad=True), persistent=False
        )
        self._init_packed_stability(self.out_features, self.has_bias)
        self._packed_validated_version = -1
        self._bias_validated_version = -1
        self._scale_validated_version = -1
        self._validated_device: Optional[torch.device] = None
        self._online_transaction: Optional[Dict[str, Any]] = None
        self._online_pager_scope = None
        # Initialization itself is row-blocked: no whole dense weight is held.
        if not self._native_loading_checkpoint:
            with torch.no_grad():
                for start in range(0, self.out_features, PACKED_TERNARY_OUTPUT_BLOCK):
                    end = min(self.out_features, start + PACKED_TERNARY_OUTPUT_BLOCK)
                    if _NATIVE_PACKED_INITIALIZATION.get() is None:
                        levels = torch.randint(
                            -1, 2, (end - start, self.in_features), dtype=torch.int8
                        )
                    else:
                        levels = torch.randint(-1, 2, (end - start, self.in_features), dtype=torch.int8,
                                               generator=_NATIVE_PACKED_INITIALIZATION.get())
                    self._packed_forward_weight[start:end].copy_(
                        pack_ternary_weight(levels)
                    )
            self._validate_packed()
        self._finish_native_paging()

    def _apply(self, fn):
        if self._online_transaction is not None:
            raise RuntimeError("cannot move packed projection during an online step")
        result = super()._apply(fn)
        self._packed_validated_version = -1
        self._bias_validated_version = -1
        self._scale_validated_version = -1
        self._validated_device = None
        return result

    @property
    def online_learning_rate(self) -> float:
        return float(self._online_learning_rate.item())

    @online_learning_rate.setter
    def online_learning_rate(self, value: float) -> None:
        rate = float(value)
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("online_learning_rate must be finite and nonnegative")
        self._online_learning_rate.fill_(rate)

    def _validate_packed(self) -> None:
        packed = self._packed_forward_weight
        if packed.dtype != torch.uint8 or packed.shape != (
            self.out_features,
            (self.in_features + 3) // 4,
        ):
            raise ValueError("packed-authoritative synapse shape or dtype is invalid")
        # Validate both active codes and the row-padding codes. A bad external
        # load/mutation must fail closed instead of becoming an effective +2.
        for start in range(0, self.out_features, PACKED_TERNARY_OUTPUT_BLOCK):
            end = min(self.out_features, start + PACKED_TERNARY_OUTPUT_BLOCK)
            block = packed[start:end]
            codes = torch.stack(
                tuple((block >> shift) & 0x03 for shift in (0, 2, 4, 6)),
                dim=-1,
            ).reshape(end - start, -1)
            if bool((codes[:, : self.in_features] == 3).any()):
                raise ValueError("packed-authoritative synapse contains a reserved code")
            if bool((codes[:, self.in_features :] != 1).any()):
                raise ValueError("packed-authoritative synapse has nonzero row padding")
        bias = self._packed_forward_bias
        if self.has_bias:
            if bias is None or bias.dtype != torch.uint8 or bias.shape != (
                1, (self.out_features + 3) // 4
            ):
                raise ValueError("packed-authoritative bias shape or dtype is invalid")
            if bias.device != packed.device:
                raise ValueError("packed-authoritative bias and synapses must share a device")
            bias_codes = torch.stack(
                tuple((bias >> shift) & 0x03 for shift in (0, 2, 4, 6)),
                dim=-1,
            ).reshape(1, -1)
            if bool((bias_codes[:, : self.out_features] == 3).any()):
                raise ValueError("packed-authoritative bias contains a reserved code")
            if bool((bias_codes[:, self.out_features :] != 1).any()):
                raise ValueError("packed-authoritative bias has nonzero padding")
            self._bias_validated_version = int(bias._version)
        elif bias is not None:
            raise ValueError("packed-authoritative bias is unexpected")
        scale = self._packed_forward_scale
        if scale.numel() != 1 or not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
            raise ValueError("packed-authoritative scale must be finite and positive")
        if scale.device != packed.device:
            raise ValueError("packed-authoritative scale and synapses must share a device")
        self._validate_packed_stability(self.out_features, packed.device)
        self._packed_validated_version = int(packed._version)
        self._scale_validated_version = int(scale._version)
        self._validated_device = packed.device

    def packed_forward_weight(self) -> torch.Tensor:
        if (
            self._packed_validated_version != int(self._packed_forward_weight._version)
            or (
                self.has_bias
                and self._packed_forward_bias is not None
                and self._bias_validated_version
                != int(self._packed_forward_bias._version)
            )
            or self._scale_validated_version != int(self._packed_forward_scale._version)
            or self._packed_stability_changed()
            or self._validated_device != self._packed_forward_weight.device
        ):
            self._validate_packed()
        return self._packed_forward_weight

    def effective_weight(self) -> torch.Tensor:
        """Materialize exact levels for inspection/export only, not residency."""
        return unpack_ternary_weight_rows(
            self.packed_forward_weight(), self.in_features
        )

    @torch.no_grad()
    def set_ternary_weight_(self, levels: torch.Tensor) -> None:
        """Install exact packed levels, including for a newly grown expert route."""
        if self._online_transaction is not None:
            raise RuntimeError("cannot replace packed synapses during an online step")
        if levels.dtype != torch.int8 or levels.shape != (
            self.out_features, self.in_features
        ):
            raise ValueError("packed ternary replacement has invalid shape or dtype")
        packed = self.packed_forward_weight()
        replacement = pack_ternary_weight(levels.to(device=packed.device))
        with packed_diagnostic_write(self, packed, replacement):
            packed.copy_(replacement)
        _zero_packed_state(self, self._row_stability)
        _zero_packed_state(self, self._connection_state)
        self.restore_parallel_connections_([])
        self._pending_stability_events = 0
        self._validate_packed()

    @torch.no_grad()
    @paged_projection_call
    def transpose_projection(self, activity: torch.Tensor) -> torch.Tensor:
        """Apply the same native weighted contacts in the reverse direction.

        Sensory assembly admission uses this tied projection. The direct
        transpose kernel reads packed signs/strengths; repeated contacts are
        included by the shared native operation. Bias has no reverse edge.
        This is an inference operation, rather than an autograd training API.
        """
        if activity.ndim < 1 or activity.shape[-1] != self.out_features:
            raise ValueError("native transpose projection activity width is invalid")
        if not activity.is_floating_point() or not bool(torch.isfinite(activity).all()):
            raise ValueError("native transpose projection needs finite floating activity")
        pager = getattr(self, "_native_core_pager", None)
        policy = getattr(pager, "shared_resource_policy", None)
        reserve = getattr(policy, "reserve_ram", None)
        samples = activity.numel() // self.out_features
        scratch = samples * (self.in_features + self.out_features) * 4 + 4096
        lease = reserve(scratch, "native tied sensory projection") if callable(reserve) else nullcontext()
        with lease:
            return _packed_ternary_input_gradient(
                activity, self.packed_forward_weight(), self.in_features,
                self.out_features, self._packed_forward_scale,
                self._connection_state, self,
            )

    def effective_bias(self) -> Optional[torch.Tensor]:
        """Materialize the ternary bias levels only when requested."""
        self.packed_forward_weight()
        if self._packed_forward_bias is None:
            return None
        return unpack_ternary_weight_rows(
            self._packed_forward_bias, self.out_features
        )[0]

    def authoritative_packed_tensors(self) -> Tuple[torch.Tensor, ...]:
        """Exact learned signs and connection bytes, excluding scalar controls."""
        packed = self.packed_forward_weight()
        if self._packed_forward_bias is None:
            return (packed,) + self.authoritative_connection_tensors()
        return (packed, self._packed_forward_bias) + self.authoritative_connection_tensors()

    @property
    def logical_ternary_parameter_count(self) -> int:
        return self.in_features * self.out_features + (
            self.out_features if self.has_bias else 0
        ) + len(self.parallel_connections)

    @property
    def ternary_weight_shape(self) -> Tuple[int, ...]:
        return self.out_features, self.in_features

    @property
    def ternary_bias_shape(self) -> Tuple[int, ...]:
        return (self.out_features,) if self.has_bias else ()

    @torch.no_grad()
    def fill_ternary_(
        self, level: int, *, zero_bias: bool = True
    ) -> "PackedAdaptiveBitLinear":
        """Fill authoritative synapses with one exact level, in row blocks.

        This supports deterministic zeroing of a newly grown expert without
        exposing or retaining a floating ``weight`` parameter. The optional
        packed bias is zeroed by default; callers may preserve it explicitly.
        """
        if isinstance(level, bool) or level not in (-1, 0, 1):
            raise ValueError("packed ternary fill level must be -1, 0, or +1")
        packed = self.packed_forward_weight()
        for start in range(0, self.out_features, PACKED_TERNARY_OUTPUT_BLOCK):
            end = min(self.out_features, start + PACKED_TERNARY_OUTPUT_BLOCK)
            levels = torch.full(
                (end - start, self.in_features),
                int(level),
                dtype=torch.int8,
                device=packed.device,
            )
            replacement = pack_ternary_weight(levels)
            with packed_diagnostic_write(self, packed, replacement, start=start * packed.shape[1]):
                packed[start:end].copy_(replacement)
        _zero_packed_state(self, self._row_stability)
        _zero_packed_state(self, self._connection_state)
        self.restore_parallel_connections_([])
        self._pending_stability_events = 0
        self._packed_validated_version = int(packed._version)
        if zero_bias and self._packed_forward_bias is not None:
            bias = self._packed_forward_bias.reshape(-1)
            for start in range(0, bias.numel(), 4096):
                count = min(4096, bias.numel() - start)
                replacement = torch.full((count,), 0x55, dtype=torch.uint8, device=bias.device)
                with packed_diagnostic_write(self, self._packed_forward_bias, replacement, start=start):
                    bias[start:start + count].fill_(0x55)
            _zero_packed_state(self, self._bias_row_stability)
            _zero_packed_state(self, self._bias_connection_state)
            self.restore_parallel_connections_([], bias=True)
            self._bias_validated_version = int(self._packed_forward_bias._version)
        return self

    def begin_online_step(self, *, max_scratch_synapses: int = 1048576) -> None:
        """Accumulate local gradients until one post-backward packed update.

        The temporary FP32 derivative is bounded and never a resident learned
        weight or optimizer moment. A large cortical matrix fails closed; it
        continues to use its row-blocked immediate update path instead.
        """
        if self._online_transaction is not None:
            raise RuntimeError("packed online step is already active")
        if self.logical_ternary_parameter_count > int(max_scratch_synapses):
            raise ValueError("packed online step exceeds bounded scratch allowance")
        device = (self._native_compute_device if self._native_core_pager is not None
                  else self.packed_forward_weight().device)
        scope = self._packed_residency_scope(device)
        scope.__enter__()
        try:
            self._online_transaction = {
                "weight": torch.zeros(
                    (self.out_features, self.in_features),
                    dtype=torch.float32,
                    device=device,
                ),
                "bias": (
                    torch.zeros((self.out_features,), dtype=torch.float32, device=device)
                    if self.has_bias
                    else None
                ),
                "rate": None,
                "calls": 0,
            }
            self._online_pager_scope = scope
        except BaseException:
            scope.__exit__(None, None, None)
            raise

    @torch.no_grad()
    def commit_online_step(self) -> int:
        try:
            with packed_row_owner(self):
                return self._commit_online_step_impl()
        finally:
            self._release_online_pager_scope()

    @torch.no_grad()
    def _commit_online_step_impl(self) -> int:
        """Apply one level update from the sum of all uses in a graph."""
        transaction = self._online_transaction
        if transaction is None:
            raise RuntimeError("packed online step is not active")
        self._online_transaction = None
        if not transaction["calls"]:
            return 0
        packed = self.packed_forward_weight()
        rate = float(transaction["rate"])
        changed = 0
        for start in range(0, self.out_features, PACKED_TERNARY_OUTPUT_BLOCK):
            end = min(self.out_features, start + PACKED_TERNARY_OUTPUT_BLOCK)
            changed += _apply_packed_gradient_rows(
                packed,
                self.in_features,
                start,
                transaction["weight"][start:end],
                rate,
                self._packed_forward_scale,
                row_stability=self._row_stability,
                stability_strength=self._packed_stability_strength,
            )
        self._packed_validated_version = int(packed._version)
        if self._packed_forward_bias is not None:
            changed += _apply_packed_gradient_rows(
                self._packed_forward_bias,
                self.out_features,
                0,
                transaction["bias"][None, :],
                rate,
                self._packed_forward_scale,
                row_stability=self._bias_row_stability,
                stability_strength=self._packed_stability_strength,
            )
            self._bias_validated_version = int(self._packed_forward_bias._version)
        if changed and self._packed_stability_strength > 0.0:
            self._pending_stability_events += 1
        return changed

    def discard_online_step(self) -> None:
        """Drop temporary derivatives without changing packed synapses."""
        self._online_transaction = None
        self._release_online_pager_scope()

    def _release_online_pager_scope(self) -> None:
        scope = self._online_pager_scope
        self._online_pager_scope = None
        if scope is not None:
            scope.__exit__(None, None, None)

    @property
    def bias(self) -> Optional[torch.Tensor]:
        """Effective scaled bias, reconstructed on demand (not resident)."""
        levels = self.effective_bias()
        if levels is None:
            return None
        return self.effective_weighted_bias().float() * self._packed_forward_scale.float()

    def packed_forward_status(self) -> Dict[str, object]:
        packed = self.packed_forward_weight()
        return {
            "format": "omni-packed-adaptive-ternary-linear",
            "formatVersion": 2,
            "weightLevels": [-1, 0, 1],
            "weightsPerByte": PACKED_TERNARY_WEIGHTS_PER_BYTE,
            "activationBits": 8,
            "packedBytes": int(packed.numel())
            + (0 if self._packed_forward_bias is None else int(self._packed_forward_bias.numel()))
            + sum(value.numel() for value in self.authoritative_connection_tensors())
            + self.parallel_connections.storage_status()["parallelConnectionLearnedBytes"],
            "packedSignBytes": int(packed.numel()) +
                (0 if self._packed_forward_bias is None else int(self._packed_forward_bias.numel())) + self.parallel_connections.storage_status()["parallelConnectionPackedSignBytes"],
            "hasPackedBias": self.has_bias,
            "authoritativePackedWeight": True,
            "denseForwardWeightMaterialized": False,
            "latentMasterLearningState": False,
            **self.packed_stability_status(),
        }

    @paged_projection_call
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.__dict__.get("_standard_swiglu_up") and not self.training and not torch.is_grad_enabled():
            paired = _paired_swiglu.request_for(self)
            if paired is not None:
                return _PackedOnlyTernaryLinear.apply(
                    inputs, self.packed_forward_weight(), self._packed_forward_scale,
                    self.in_features, self.out_features, self, self._autograd_trigger.detach(), paired,
                )
        return _PackedOnlyTernaryLinear.apply(
            inputs,
            self.packed_forward_weight(),
            self._packed_forward_scale,
            self.in_features,
            self.out_features,
            self,
            self._autograd_trigger if self.training else self._autograd_trigger.detach(),
        )

    @torch.no_grad()
    @paged_projection_call
    def learn_from_gradient(
        self,
        inputs: torch.Tensor,
        grad_output: torch.Tensor,
        learning_rate: float,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> int:
        """Immediately mutate packed synapses from one local gradient event.

        The caller supplies the input activity and the gradient of loss with
        respect to this layer's output, normally after ``backward()``. A row
        block is the largest transient dense learning tensor. Each level
        changes at most one step toward negative gradient; independent
        Bernoulli draws give small gradients a nonzero chance to act without
        persistent floating shadows. Returns the number of changed synapses.
        """
        rate = float(learning_rate)
        if not math.isfinite(rate) or rate < 0.0:
            raise ValueError("learning_rate must be finite and nonnegative")
        if inputs.shape[-1] != self.in_features or grad_output.shape[-1] != self.out_features:
            raise ValueError("packed local-gradient dimensions are invalid")
        activity = inputs.detach().reshape(-1, self.in_features)
        downstream = grad_output.detach().reshape(-1, self.out_features)
        if activity.shape[0] == 0 or activity.shape[0] != downstream.shape[0]:
            raise ValueError("packed local-gradient examples are missing or misaligned")
        if activity.device != self._packed_forward_weight.device or downstream.device != activity.device:
            raise ValueError("packed local-gradient tensors must share the weight device")
        if not bool(torch.isfinite(activity).all()) or not bool(torch.isfinite(downstream).all()):
            raise ValueError("packed local-gradient tensors must be finite")
        if rate == 0.0:
            return 0
        packed = self.packed_forward_weight()
        transaction = self._online_transaction
        if transaction is not None:
            if transaction["rate"] is None:
                transaction["rate"] = rate
            elif transaction["rate"] != rate:
                raise ValueError("packed online step received inconsistent learning rates")
            transaction["calls"] += 1
        changed = 0
        for start in range(0, self.out_features, PACKED_TERNARY_OUTPUT_BLOCK):
            end = min(self.out_features, start + PACKED_TERNARY_OUTPUT_BLOCK)
            gradient = torch.zeros(
                (end - start, self.in_features),
                dtype=torch.float32,
                device=activity.device,
            )
            for sample_start in range(
                0, int(activity.shape[0]), PACKED_TERNARY_LEARN_SAMPLE_BLOCK
            ):
                sample_end = min(
                    int(activity.shape[0]),
                    sample_start + PACKED_TERNARY_LEARN_SAMPLE_BLOCK,
                )
                gradient.add_(
                    downstream[sample_start:sample_end, start:end].float().t()
                    @ activity[sample_start:sample_end].float()
                )
            if not packed_derivative_collective_active():
                gradient.div_(float(activity.shape[0]))
            if transaction is not None:
                transaction["weight"][start:end].add_(gradient)
                continue
            changed += _apply_packed_gradient_rows(
                packed,
                self.in_features,
                start,
                gradient,
                rate,
                self._packed_forward_scale,
                generator,
                self._row_stability,
                self._packed_stability_strength,
            )
        if self._packed_forward_bias is not None:
            bias_gradient = torch.empty(
                (self.out_features,), dtype=torch.float32, device=activity.device
            )
            for start in range(0, self.out_features, PACKED_TERNARY_OUTPUT_BLOCK):
                end = min(self.out_features, start + PACKED_TERNARY_OUTPUT_BLOCK)
                block_gradient = torch.zeros(
                    (end - start,), dtype=torch.float32, device=activity.device
                )
                for sample_start in range(
                    0, int(activity.shape[0]), PACKED_TERNARY_LEARN_SAMPLE_BLOCK
                ):
                    sample_end = min(
                        int(activity.shape[0]),
                        sample_start + PACKED_TERNARY_LEARN_SAMPLE_BLOCK,
                    )
                    block_gradient.add_(
                        downstream[sample_start:sample_end, start:end]
                        .float()
                        .sum(dim=0)
                    )
                bias_gradient[start:end] = (block_gradient if packed_derivative_collective_active()
                    else block_gradient / float(activity.shape[0]))
            if transaction is not None:
                transaction["bias"].add_(bias_gradient)
                return 0
            changed += _apply_packed_gradient_rows(
                self._packed_forward_bias,
                self.out_features,
                0,
                bias_gradient[None, :],
                rate,
                self._packed_forward_scale,
                generator,
                self._bias_row_stability,
                self._packed_stability_strength,
            )
            self._bias_validated_version = int(self._packed_forward_bias._version)
        self._packed_validated_version = int(packed._version)
        if changed and self._packed_stability_strength > 0.0:
            self._pending_stability_events += 1
        return changed


@contextmanager
def packed_online_step(
    roots: Sequence[nn.Module], *, max_scratch_synapses: int = 1048576
) -> Iterator[None]:
    """Combine repeated small-head uses into one direct packed update.

    One bounded transient derivative array is allocated per participating
    projection. The total logical size is checked before any allocation. An
    exception discards all pending derivatives; no packed code is changed.
    """
    roots = tuple(roots)
    from .basic_packed_owner import BasicPackedOwner
    if any(type(module) is BasicPackedOwner for root in roots for module in root.modules()):
        from .basic_learning import basic_packed_online_step
        with basic_packed_online_step(roots, max_scratch_synapses=max_scratch_synapses) as basic_step:
            yield basic_step
        return
    if any(hasattr(module, "_ultra_native_owner_registry")
           for root in roots for module in root.modules()):
        from .ultra_native_learning import ultra_packed_online_step
        with ultra_packed_online_step(roots, max_scratch_synapses=max_scratch_synapses) as native_step:
            yield native_step
        return
    projections: List[PackedAdaptiveBitLinear] = []
    seen: set[int] = set()
    for root in roots:
        for module in root.modules():
            if isinstance(module, PackedAdaptiveBitLinear) and id(module) not in seen:
                seen.add(id(module))
                projections.append(module)
    if sum(module.logical_ternary_parameter_count for module in projections) > int(
        max_scratch_synapses
    ):
        raise ValueError("packed online step exceeds bounded scratch allowance")
    begun: List[PackedAdaptiveBitLinear] = []
    try:
        for module in projections:
            module.begin_online_step(max_scratch_synapses=max_scratch_synapses)
            begun.append(module)
        yield
    except BaseException:
        for module in begun:
            module.discard_online_step()
        raise
    snapshots = [
        (
            tuple(tensor.clone() for tensor in module.authoritative_packed_tensors()),
            module._row_stability.clone(),
            (
                module._bias_row_stability.clone()
                if module._bias_row_stability is not None
                else None
            ),
            int(module._pending_stability_events),
            module.parallel_connection_records(),
            module.parallel_connection_records(bias=True),
            module.capture_packed_topology_boundary(),
        )
        for module in begun
    ]
    try:
        for module in begun:
            module.commit_online_step()
    except BaseException:
        with torch.no_grad():
            for module, snapshot in zip(begun, snapshots):
                snapshot[6][0].restore_topology_boundary(snapshot[6][1])
                current = module.authoritative_packed_tensors()
                for tensor, original in zip(
                    current, snapshot[0]
                ):
                    with packed_diagnostic_write(module, tensor, original):
                        tensor.copy_(original)
                module._row_stability.copy_(snapshot[1])
                if module._bias_row_stability is not None and snapshot[2] is not None:
                    module._bias_row_stability.copy_(snapshot[2])
                module._pending_stability_events = snapshot[3]
                module.restore_parallel_connections_(snapshot[4])
                if module.has_bias:
                    module.restore_parallel_connections_(snapshot[5], bias=True)
                module._validate_packed()
                module.discard_online_step()
        raise


class _PackedOnlyTernaryEmbedding(torch.autograd.Function):
    """Autograd trigger for sparse, direct packed token-row plasticity."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        indices: torch.Tensor,
        packed: torch.Tensor,
        scale: torch.Tensor,
        module: "PackedAdaptiveTernaryEmbedding",
        autograd_trigger: torch.Tensor,
    ) -> torch.Tensor:
        ctx.module = module
        ctx.save_for_backward(indices)
        flat = indices.reshape(-1)
        if flat.numel() == 0:
            return torch.empty(
                (*indices.shape, module.embedding_dim),
                dtype=scale.dtype,
                device=packed.device,
            )
        selected = packed.index_select(0, flat)
        levels = unpack_ternary_weight_rows(
            selected, module.embedding_dim, validate_reserved=False
        )
        levels = weighted_ternary_levels(levels, module._connection_state.index_select(0, flat))
        for observed_row in torch.unique(flat).tolist():
            for _key, row, column, sign, connection in module.iter_parallel_connection_records(start=observed_row, end=observed_row + 1):
                if levels.dtype != torch.int64:
                    levels = levels.to(torch.int64)
                levels[:, column].add_(flat.eq(row).to(levels.dtype) * ((sign & 3) - 1) * ((connection & 15) + 1))
        return (
            levels.reshape(*indices.shape, module.embedding_dim).float()
            * scale.detach().float()
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        (indices,) = ctx.saved_tensors
        if ctx.module.training:
            ctx.module.learn_from_gradient(
                indices, grad_output, ctx.module.online_learning_rate
            )
        return None, None, None, None, None


class PackedAdaptiveTernaryEmbedding(_PackedRowMetaplasticity, nn.Module):
    """Token rows stored only as mutable packed {-1,0,+1} synapses.

    Forward gathers *only touched rows*; backward sorts token ids and updates
    each touched row from its accumulated gradient. No vocabulary-sized dense
    gradient, floating master, or optimizer moments are held. The scale and
    learning-rate scalars are not learned synapses.
    """

    ternary = True
    ternary_eligible = True
    has_bias = False

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: Optional[int] = None,
        *,
        scale: float = 0.025,
        online_learning_rate: float = 1.0,
        initial_level: Optional[int] = None,
    ) -> None:
        super().__init__()
        self._init_native_paging()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        if self.num_embeddings <= 0 or self.embedding_dim <= 0:
            raise ValueError("packed embedding dimensions must be positive")
        self.padding_idx = None if padding_idx is None else int(padding_idx)
        if self.padding_idx is not None and not (0 <= self.padding_idx < self.num_embeddings):
            raise ValueError("packed embedding padding_idx is out of range")
        gain = float(scale)
        rate = float(online_learning_rate)
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError("packed embedding scale must be finite and positive")
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("online_learning_rate must be finite and nonnegative")
        if initial_level is not None and (
            isinstance(initial_level, bool) or initial_level not in (-1, 0, 1)
        ):
            raise ValueError("packed embedding initial level must be -1, 0, or +1")
        self.register_buffer(
            "_packed_forward_weight",
            self._native_buffer("_packed_forward_weight", (
                self.num_embeddings, (self.embedding_dim + 3) // 4,
            )),
        )
        self.register_buffer(
            "_packed_forward_scale", torch.tensor(gain, dtype=torch.float32)
        )
        self.register_buffer(
            "_online_learning_rate", torch.tensor(rate, dtype=torch.float32)
        )
        self.register_buffer(
            "_autograd_trigger", torch.zeros((), requires_grad=True), persistent=False
        )
        self._init_packed_stability(self.num_embeddings, False)
        self._packed_validated_version = -1
        self._scale_validated_version = -1
        self._validated_device: Optional[torch.device] = None
        if not self._native_loading_checkpoint:
            with torch.no_grad():
                if initial_level == 0:
                    self._packed_forward_weight.fill_(0x55)
                else:
                    for start in range(0, self.num_embeddings, PACKED_TERNARY_OUTPUT_BLOCK):
                        end = min(self.num_embeddings, start + PACKED_TERNARY_OUTPUT_BLOCK)
                        levels = (
                            (torch.randint(
                                -1, 2, (end - start, self.embedding_dim), dtype=torch.int8
                            ) if _NATIVE_PACKED_INITIALIZATION.get() is None else
                            torch.randint(-1, 2, (end - start, self.embedding_dim), dtype=torch.int8,
                                          generator=_NATIVE_PACKED_INITIALIZATION.get()))
                            if initial_level is None
                            else torch.full(
                                (end - start, self.embedding_dim),
                                int(initial_level), dtype=torch.int8,
                            )
                        )
                        if self.padding_idx is not None and start <= self.padding_idx < end:
                            levels[self.padding_idx - start].zero_()
                        self._packed_forward_weight[start:end].copy_(
                            pack_ternary_weight(levels)
                        )
            self._validate_packed()
        self._finish_native_paging()

    def _apply(self, fn):
        result = super()._apply(fn)
        self._packed_validated_version = -1
        self._scale_validated_version = -1
        self._validated_device = None
        return result

    @property
    def online_learning_rate(self) -> float:
        return float(self._online_learning_rate.item())

    @online_learning_rate.setter
    def online_learning_rate(self, value: float) -> None:
        rate = float(value)
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("online_learning_rate must be finite and nonnegative")
        self._online_learning_rate.fill_(rate)

    @property
    def ternary_weight_shape(self) -> Tuple[int, ...]:
        return self.num_embeddings, self.embedding_dim

    @property
    def ternary_bias_shape(self) -> Tuple[int, ...]:
        return ()

    @property
    def logical_ternary_parameter_count(self) -> int:
        return self.num_embeddings * self.embedding_dim + len(self.parallel_connections)

    def authoritative_packed_tensors(self) -> Tuple[torch.Tensor, ...]:
        return (self.packed_forward_weight(),) + self.authoritative_connection_tensors()

    def _validate_packed(self) -> None:
        packed = self._packed_forward_weight
        if packed.dtype != torch.uint8 or packed.shape != (
            self.num_embeddings, (self.embedding_dim + 3) // 4
        ):
            raise ValueError("packed embedding synapse shape or dtype is invalid")
        for start in range(0, self.num_embeddings, PACKED_TERNARY_OUTPUT_BLOCK):
            end = min(self.num_embeddings, start + PACKED_TERNARY_OUTPUT_BLOCK)
            block = packed[start:end]
            codes = torch.stack(
                tuple((block >> shift) & 0x03 for shift in (0, 2, 4, 6)),
                dim=-1,
            ).reshape(end - start, -1)
            if bool((codes[:, : self.embedding_dim] == 3).any()):
                raise ValueError("packed embedding contains a reserved code")
            if bool((codes[:, self.embedding_dim :] != 1).any()):
                raise ValueError("packed embedding has nonzero row padding")
        if self.padding_idx is not None:
            padding = unpack_ternary_weight_rows(
                packed, self.embedding_dim, self.padding_idx, self.padding_idx + 1,
                validate_reserved=False,
            )
            if bool((padding != 0).any()):
                raise ValueError("packed embedding padding row must remain zero")
        scale = self._packed_forward_scale
        if (
            scale.numel() != 1
            or not bool(torch.isfinite(scale).all())
            or bool((scale <= 0).any())
            or scale.device != packed.device
        ):
            raise ValueError("packed embedding scale is invalid")
        self._validate_packed_stability(self.num_embeddings, packed.device)
        self._packed_validated_version = int(packed._version)
        self._scale_validated_version = int(scale._version)
        self._validated_device = packed.device

    def packed_forward_weight(self) -> torch.Tensor:
        if (
            self._packed_validated_version != int(self._packed_forward_weight._version)
            or self._scale_validated_version != int(self._packed_forward_scale._version)
            or self._packed_stability_changed()
            or self._validated_device != self._packed_forward_weight.device
        ):
            self._validate_packed()
        return self._packed_forward_weight

    def effective_weight(self) -> torch.Tensor:
        """Full exact levels for deliberate inspection/export, not forward."""
        return unpack_ternary_weight_rows(
            self.packed_forward_weight(), self.embedding_dim
        )

    @torch.no_grad()
    def fill_ternary_(self, level: int) -> None:
        """Initialize a packed table without creating a floating master."""
        if isinstance(level, bool) or level not in (-1, 0, 1):
            raise ValueError("packed ternary fill level must be -1, 0, or +1")
        packed = self.packed_forward_weight()
        for start in range(0, self.num_embeddings, PACKED_TERNARY_OUTPUT_BLOCK):
            end = min(self.num_embeddings, start + PACKED_TERNARY_OUTPUT_BLOCK)
            values = torch.full(
                (end - start, self.embedding_dim),
                int(level), dtype=torch.int8, device=packed.device,
            )
            if self.padding_idx is not None and start <= self.padding_idx < end:
                values[self.padding_idx - start].zero_()
            replacement = pack_ternary_weight(values)
            with packed_diagnostic_write(self, packed, replacement, start=start * packed.shape[1]):
                packed[start:end].copy_(replacement)
        _zero_packed_state(self, self._row_stability)
        _zero_packed_state(self, self._connection_state)
        self.restore_parallel_connections_([])
        self._pending_stability_events = 0
        self._validate_packed()

    def packed_forward_status(self) -> Dict[str, object]:
        return {
            "format": "omni-packed-adaptive-ternary-embedding",
            "formatVersion": 2,
            "weightLevels": [-1, 0, 1],
            "weightsPerByte": PACKED_TERNARY_WEIGHTS_PER_BYTE,
            "packedBytes": int(self.packed_forward_weight().numel() + self._connection_state.numel()) + self.parallel_connections.storage_status()["parallelConnectionLearnedBytes"],
            "packedSignBytes": int(self.packed_forward_weight().numel()) + self.parallel_connections.storage_status()["parallelConnectionPackedSignBytes"],
            "authoritativePackedWeight": True,
            "latentMasterLearningState": False,
            "touchedRowsOnly": True,
            **self.packed_stability_status(),
        }

    @paged_projection_call
    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("packed embedding indices must be integers")
        if bool((indices < 0).any()) or bool((indices >= self.num_embeddings).any()):
            raise IndexError("packed embedding index is out of range")
        if indices.device != self._packed_forward_weight.device:
            raise ValueError("packed embedding indices and synapses must share a device")
        return _PackedOnlyTernaryEmbedding.apply(
            indices.to(torch.long),
            self.packed_forward_weight(),
            self._packed_forward_scale,
            self,
            self._autograd_trigger if self.training else self._autograd_trigger.detach(),
        )

    @torch.no_grad()
    @paged_projection_call
    def learn_from_gradient(
        self,
        indices: torch.Tensor,
        grad_output: torch.Tensor,
        learning_rate: float,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> int:
        rate = float(learning_rate)
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("learning_rate must be finite and nonnegative")
        if grad_output.shape != (*indices.shape, self.embedding_dim):
            raise ValueError("packed embedding gradient shape is invalid")
        if indices.device != self._packed_forward_weight.device or grad_output.device != indices.device:
            raise ValueError("packed embedding learning tensors are on different devices")
        if not bool(torch.isfinite(grad_output).all()):
            raise ValueError("packed embedding learning gradient must be finite")
        if indices.numel() == 0:
            return 0
        if rate == 0:
            return 0
        packed = self.packed_forward_weight()
        flat_ids = indices.detach().reshape(-1).to(torch.long)
        flat_gradient = grad_output.detach().reshape(-1, self.embedding_dim)
        # Full-width gain tables and other consecutive row visits can update
        # in bounded blocks without sorting or one device round trip per row.
        if (
            self.padding_idx is None
            and flat_ids.numel() == self.num_embeddings
            and torch.equal(
                flat_ids,
                torch.arange(self.num_embeddings, device=flat_ids.device),
            )
        ):
            changed = 0
            for start in range(0, self.num_embeddings, PACKED_TERNARY_OUTPUT_BLOCK):
                end = min(self.num_embeddings, start + PACKED_TERNARY_OUTPUT_BLOCK)
                changed += _apply_packed_gradient_rows(
                    packed,
                    self.embedding_dim,
                    start,
                    flat_gradient[start:end].float(),
                    rate,
                    self._packed_forward_scale,
                    generator,
                    self._row_stability,
                    self._packed_stability_strength,
                )
            self._packed_validated_version = int(packed._version)
            if changed and self._packed_stability_strength > 0.0:
                self._pending_stability_events += 1
            return changed
        sorted_ids, order = torch.sort(flat_ids)
        unique_ids, counts = torch.unique_consecutive(
            sorted_ids, return_counts=True
        )
        changed = 0
        offset = 0
        for token_id, count in zip(unique_ids.tolist(), counts.tolist()):
            next_offset = offset + int(count)
            if token_id != self.padding_idx:
                selected = order[offset:next_offset]
                gradient = flat_gradient.index_select(0, selected).float().sum(
                    dim=0, keepdim=True
                )
                changed += _apply_packed_gradient_rows(
                    packed,
                    self.embedding_dim,
                    int(token_id),
                    gradient,
                    rate,
                    self._packed_forward_scale,
                    generator,
                    self._row_stability,
                    self._packed_stability_strength,
                )
            offset = next_offset
        self._packed_validated_version = int(packed._version)
        if changed and self._packed_stability_strength > 0.0:
            self._pending_stability_events += 1
        return changed


PACKED_CONV_POSITION_BLOCK = 64


def _spatial_tuple(value: object, dimensions: int, label: str) -> Tuple[int, ...]:
    if isinstance(value, int):
        result = (int(value),) * dimensions
    elif isinstance(value, (tuple, list)) and len(value) == dimensions:
        result = tuple(int(item) for item in value)
    else:
        raise ValueError("packed convolution %s is invalid" % label)
    return result


def _unravel_spatial(index: int, shape: Tuple[int, ...]) -> Tuple[int, ...]:
    values = [0] * len(shape)
    remaining = int(index)
    for dimension in range(len(shape) - 1, -1, -1):
        size = int(shape[dimension])
        values[dimension] = remaining % size
        remaining //= size
    return tuple(values)


def _flat_spatial_index(coordinate: Tuple[int, ...], shape: Tuple[int, ...]) -> int:
    value = 0
    for current, size in zip(coordinate, shape):
        value = value * int(size) + int(current)
    return value


def _kernel_coordinates(kernel: Tuple[int, ...]) -> List[Tuple[int, ...]]:
    total = math.prod(kernel)
    return [_unravel_spatial(index, kernel) for index in range(total)]


def _standard_padding_pairs(
    padding: object,
    input_shape: Tuple[int, ...],
    kernel: Tuple[int, ...],
    stride: Tuple[int, ...],
    dilation: Tuple[int, ...],
) -> Tuple[Tuple[int, int], ...]:
    if isinstance(padding, str):
        if padding == "valid":
            return ((0, 0),) * len(kernel)
        if padding != "same" or any(value != 1 for value in stride):
            raise ValueError("packed convolution supports only valid or stride-1 same padding")
        pairs = []
        for size, width, rate in zip(input_shape, kernel, dilation):
            total = max(0, (int(size) - 1) + rate * (width - 1) + 1 - int(size))
            before = total // 2
            pairs.append((before, total - before))
        return tuple(pairs)
    values = _spatial_tuple(padding, len(kernel), "padding")
    if any(value < 0 for value in values):
        raise ValueError("packed convolution padding cannot be negative")
    return tuple((value, value) for value in values)


def _pad_arguments(pairs: Tuple[Tuple[int, int], ...]) -> List[int]:
    values: List[int] = []
    for before, after in reversed(pairs):
        values.extend((before, after))
    return values


def _pad_for_convolution(
    inputs: torch.Tensor,
    pairs: Tuple[Tuple[int, int], ...],
    mode: str,
) -> torch.Tensor:
    if not any(before or after for before, after in pairs):
        return inputs
    arguments = _pad_arguments(pairs)
    return F.pad(inputs, arguments, mode="constant" if mode == "zeros" else mode)


def _undo_convolution_padding(
    gradient: torch.Tensor,
    input_shape: Tuple[int, ...],
    pairs: Tuple[Tuple[int, int], ...],
    mode: str,
) -> torch.Tensor:
    if not any(before or after for before, after in pairs):
        return gradient
    if mode == "zeros":
        slices = tuple(
            slice(before, before + int(size))
            for size, (before, _after) in zip(input_shape, pairs)
        )
        return gradient[(slice(None), slice(None), *slices)]
    with torch.enable_grad():
        source = torch.zeros(
            (gradient.shape[0], gradient.shape[1], *input_shape),
            dtype=gradient.dtype,
            device=gradient.device,
            requires_grad=True,
        )
        padded = _pad_for_convolution(source, pairs, mode)
        restored = torch.autograd.grad(
            padded,
            source,
            grad_outputs=gradient,
            retain_graph=False,
            create_graph=False,
        )[0]
    return restored


def _standard_output_shape(
    padded_shape: Tuple[int, ...],
    kernel: Tuple[int, ...],
    stride: Tuple[int, ...],
    dilation: Tuple[int, ...],
) -> Tuple[int, ...]:
    result = tuple(
        (size - rate * (width - 1) - 1) // step + 1
        for size, width, step, rate in zip(
            padded_shape, kernel, stride, dilation
        )
    )
    if any(value < 1 for value in result):
        raise ValueError("packed convolution kernel exceeds its padded input")
    return result


def _transpose_output_shape(
    input_shape: Tuple[int, ...],
    kernel: Tuple[int, ...],
    stride: Tuple[int, ...],
    padding: Tuple[int, ...],
    dilation: Tuple[int, ...],
    output_padding: Tuple[int, ...],
) -> Tuple[int, ...]:
    result = tuple(
        (size - 1) * step
        - 2 * pad
        + rate * (width - 1)
        + extra
        + 1
        for size, width, step, pad, rate, extra in zip(
            input_shape,
            kernel,
            stride,
            padding,
            dilation,
            output_padding,
        )
    )
    if any(value < 1 for value in result):
        raise ValueError("packed transposed convolution output is empty")
    return result


def _extract_standard_patches(
    padded: torch.Tensor,
    coordinates: Sequence[Tuple[int, ...]],
    channel_start: int,
    channel_end: int,
    kernel: Tuple[int, ...],
    stride: Tuple[int, ...],
    dilation: Tuple[int, ...],
) -> torch.Tensor:
    values: List[torch.Tensor] = []
    for coordinate in coordinates:
        slices = tuple(
            slice(
                position * step,
                position * step + rate * (width - 1) + 1,
                rate,
            )
            for position, width, step, rate in zip(
                coordinate, kernel, stride, dilation
            )
        )
        values.append(
            padded[(slice(None), slice(channel_start, channel_end), *slices)]
            .reshape(padded.shape[0], -1)
        )
    return torch.stack(values, dim=1)


def _packed_standard_conv_forward(
    inputs: torch.Tensor,
    packed: torch.Tensor,
    weight_shape: Tuple[int, ...],
    scale: torch.Tensor,
    stride: Tuple[int, ...],
    padding: object,
    dilation: Tuple[int, ...],
    groups: int,
    padding_mode: str,
    connection_state: Optional[torch.Tensor] = None,
    connection_owner=None,
) -> torch.Tensor:
    dimensions = inputs.ndim - 2
    kernel = tuple(int(value) for value in weight_shape[2:])
    pairs = _standard_padding_pairs(
        padding,
        tuple(int(value) for value in inputs.shape[2:]),
        kernel,
        stride,
        dilation,
    )
    padded = _pad_for_convolution(inputs, pairs, padding_mode)
    output_shape = _standard_output_shape(
        tuple(int(value) for value in padded.shape[2:]),
        kernel,
        stride,
        dilation,
    )
    batch = int(inputs.shape[0])
    out_channels = int(weight_shape[0])
    in_per_group = int(weight_shape[1])
    out_per_group = out_channels // int(groups)
    row_width = in_per_group * math.prod(kernel)
    total = math.prod(output_shape)
    output = torch.empty(
        (batch, total, out_channels),
        dtype=inputs.dtype,
        device=inputs.device,
    )
    for start in range(0, total, PACKED_CONV_POSITION_BLOCK):
        end = min(total, start + PACKED_CONV_POSITION_BLOCK)
        coordinates = [
            _unravel_spatial(index, output_shape)
            for index in range(start, end)
        ]
        for group in range(int(groups)):
            channel_start = group * in_per_group
            patches = _extract_standard_patches(
                padded,
                coordinates,
                channel_start,
                channel_start + in_per_group,
                kernel,
                stride,
                dilation,
            )
            row_start = group * out_per_group
            projected = _packed_ternary_forward(
                patches,
                packed[row_start : row_start + out_per_group],
                row_width,
                out_per_group,
                scale,
                None if connection_state is None else connection_state[row_start:row_start + out_per_group],
                connection_owner, row_start,
            )
            output[:, start:end, row_start : row_start + out_per_group] = projected
    permutation = (0, dimensions + 1, *range(1, dimensions + 1))
    return output.reshape(batch, *output_shape, out_channels).permute(permutation)


def _packed_transpose_conv_forward(
    inputs: torch.Tensor,
    packed: torch.Tensor,
    weight_shape: Tuple[int, ...],
    scale: torch.Tensor,
    stride: Tuple[int, ...],
    padding: Tuple[int, ...],
    dilation: Tuple[int, ...],
    groups: int,
    output_padding: Tuple[int, ...],
    connection_state: Optional[torch.Tensor] = None,
    connection_owner=None,
) -> torch.Tensor:
    dimensions = inputs.ndim - 2
    kernel = tuple(int(value) for value in weight_shape[2:])
    input_shape = tuple(int(value) for value in inputs.shape[2:])
    output_shape = _transpose_output_shape(
        input_shape, kernel, stride, padding, dilation, output_padding
    )
    kernel_coordinates = _kernel_coordinates(kernel)
    kernel_count = len(kernel_coordinates)
    batch = int(inputs.shape[0])
    in_channels = int(inputs.shape[1])
    in_per_group = in_channels // int(groups)
    out_per_group = int(weight_shape[1])
    out_channels = out_per_group * int(groups)
    input_total = math.prod(input_shape)
    output_total = math.prod(output_shape)
    flat_input = inputs.reshape(batch, in_channels, input_total).transpose(1, 2)
    flat_output = torch.zeros(
        (batch, out_channels, output_total),
        dtype=inputs.dtype,
        device=inputs.device,
    )
    for start in range(0, input_total, PACKED_CONV_POSITION_BLOCK):
        end = min(input_total, start + PACKED_CONV_POSITION_BLOCK)
        coordinates = [
            _unravel_spatial(index, input_shape)
            for index in range(start, end)
        ]
        for group in range(int(groups)):
            channel_start = group * in_per_group
            row_start = group * out_per_group * kernel_count
            projected = _packed_ternary_forward(
                flat_input[
                    :, start:end, channel_start : channel_start + in_per_group
                ],
                packed[
                    row_start : row_start + out_per_group * kernel_count
                ],
                in_per_group,
                out_per_group * kernel_count,
                scale,
                None if connection_state is None else connection_state[row_start:row_start + out_per_group * kernel_count],
                connection_owner, row_start,
            ).reshape(batch, end - start, out_per_group, kernel_count)
            output_channels = slice(
                group * out_per_group, (group + 1) * out_per_group
            )
            for kernel_index, kernel_coordinate in enumerate(kernel_coordinates):
                valid_positions: List[int] = []
                target_indices: List[int] = []
                for local, coordinate in enumerate(coordinates):
                    target = tuple(
                        position * step - pad + offset * rate
                        for position, step, pad, offset, rate in zip(
                            coordinate,
                            stride,
                            padding,
                            kernel_coordinate,
                            dilation,
                        )
                    )
                    if all(
                        0 <= value < size
                        for value, size in zip(target, output_shape)
                    ):
                        valid_positions.append(local)
                        target_indices.append(
                            _flat_spatial_index(target, output_shape)
                        )
                if not valid_positions:
                    continue
                positions = torch.tensor(
                    valid_positions, dtype=torch.long, device=inputs.device
                )
                targets = torch.tensor(
                    target_indices, dtype=torch.long, device=inputs.device
                )
                contribution = projected[:, positions, :, kernel_index].permute(
                    0, 2, 1
                )
                flat_output[:, output_channels].index_add_(
                    2, targets, contribution
                )
    return flat_output.reshape(batch, out_channels, *output_shape)


def _packed_standard_conv_backward(
    inputs: torch.Tensor,
    grad_output: torch.Tensor,
    packed: torch.Tensor,
    weight_shape: Tuple[int, ...],
    scale: torch.Tensor,
    stride: Tuple[int, ...],
    padding: object,
    dilation: Tuple[int, ...],
    groups: int,
    padding_mode: str,
    *,
    compute_weight_gradient: bool = False,
    connection_state: Optional[torch.Tensor] = None,
    connection_owner=None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if compute_weight_gradient:
        raise RuntimeError("floating convolution weight gradients are retired")
    kernel = tuple(int(value) for value in weight_shape[2:])
    input_shape = tuple(int(value) for value in inputs.shape[2:])
    pairs = _standard_padding_pairs(
        padding, input_shape, kernel, stride, dilation
    )
    padded = _pad_for_convolution(inputs, pairs, padding_mode)
    output_shape = tuple(int(value) for value in grad_output.shape[2:])
    batch = int(inputs.shape[0])
    out_channels = int(weight_shape[0])
    in_per_group = int(weight_shape[1])
    out_per_group = out_channels // int(groups)
    kernel_count = math.prod(kernel)
    row_width = in_per_group * kernel_count
    total = math.prod(output_shape)
    flat_grad_output = grad_output.reshape(batch, out_channels, total).transpose(1, 2)
    grad_padded = torch.zeros_like(padded)
    for start in range(0, total, PACKED_CONV_POSITION_BLOCK):
        end = min(total, start + PACKED_CONV_POSITION_BLOCK)
        coordinates = [
            _unravel_spatial(index, output_shape)
            for index in range(start, end)
        ]
        for group in range(int(groups)):
            input_start = group * in_per_group
            output_start = group * out_per_group
            output_gradient = flat_grad_output[
                :, start:end, output_start : output_start + out_per_group
            ]
            patch_gradient = _packed_ternary_input_gradient(
                output_gradient,
                packed[output_start : output_start + out_per_group],
                row_width,
                out_per_group,
                scale,
                None if connection_state is None else connection_state[output_start:output_start + out_per_group],
                connection_owner, output_start,
            ).reshape(batch, end - start, in_per_group, *kernel)
            for local, coordinate in enumerate(coordinates):
                slices = tuple(
                    slice(
                        position * step,
                        position * step + rate * (width - 1) + 1,
                        rate,
                    )
                    for position, width, step, rate in zip(
                        coordinate, kernel, stride, dilation
                    )
                )
                grad_padded[
                    (slice(None), slice(input_start, input_start + in_per_group), *slices)
                ].add_(patch_gradient[:, local])
    grad_input = _undo_convolution_padding(
        grad_padded, input_shape, pairs, padding_mode
    )
    return grad_input, None


def _gather_transpose_output_gradient(
    grad_output: torch.Tensor,
    coordinates: Sequence[Tuple[int, ...]],
    output_shape: Tuple[int, ...],
    output_channels: slice,
    out_per_group: int,
    kernel_coordinates: Sequence[Tuple[int, ...]],
    stride: Tuple[int, ...],
    padding: Tuple[int, ...],
    dilation: Tuple[int, ...],
) -> torch.Tensor:
    batch = int(grad_output.shape[0])
    output_total = math.prod(output_shape)
    flat = grad_output.reshape(batch, grad_output.shape[1], output_total)
    gathered = torch.zeros(
        (batch, len(coordinates), out_per_group, len(kernel_coordinates)),
        dtype=grad_output.dtype,
        device=grad_output.device,
    )
    for kernel_index, kernel_coordinate in enumerate(kernel_coordinates):
        valid_positions: List[int] = []
        target_indices: List[int] = []
        for local, coordinate in enumerate(coordinates):
            target = tuple(
                position * step - pad + offset * rate
                for position, step, pad, offset, rate in zip(
                    coordinate,
                    stride,
                    padding,
                    kernel_coordinate,
                    dilation,
                )
            )
            if all(
                0 <= value < size for value, size in zip(target, output_shape)
            ):
                valid_positions.append(local)
                target_indices.append(_flat_spatial_index(target, output_shape))
        if not valid_positions:
            continue
        positions = torch.tensor(
            valid_positions, dtype=torch.long, device=grad_output.device
        )
        targets = torch.tensor(
            target_indices, dtype=torch.long, device=grad_output.device
        )
        gathered[:, positions, :, kernel_index] = flat[
            :, output_channels
        ].index_select(2, targets).permute(0, 2, 1)
    return gathered


def _packed_transpose_conv_backward(
    inputs: torch.Tensor,
    grad_output: torch.Tensor,
    packed: torch.Tensor,
    weight_shape: Tuple[int, ...],
    scale: torch.Tensor,
    stride: Tuple[int, ...],
    padding: Tuple[int, ...],
    dilation: Tuple[int, ...],
    groups: int,
    *,
    compute_weight_gradient: bool = False,
    connection_state: Optional[torch.Tensor] = None,
    connection_owner=None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if compute_weight_gradient:
        raise RuntimeError("floating convolution weight gradients are retired")
    kernel = tuple(int(value) for value in weight_shape[2:])
    kernel_coordinates = _kernel_coordinates(kernel)
    kernel_count = len(kernel_coordinates)
    input_shape = tuple(int(value) for value in inputs.shape[2:])
    output_shape = tuple(int(value) for value in grad_output.shape[2:])
    batch = int(inputs.shape[0])
    in_channels = int(inputs.shape[1])
    in_per_group = in_channels // int(groups)
    out_per_group = int(weight_shape[1])
    input_total = math.prod(input_shape)
    flat_input = inputs.reshape(batch, in_channels, input_total).transpose(1, 2)
    flat_grad_input = torch.zeros_like(flat_input)
    for start in range(0, input_total, PACKED_CONV_POSITION_BLOCK):
        end = min(input_total, start + PACKED_CONV_POSITION_BLOCK)
        coordinates = [
            _unravel_spatial(index, input_shape)
            for index in range(start, end)
        ]
        for group in range(int(groups)):
            input_start = group * in_per_group
            output_channels = slice(
                group * out_per_group, (group + 1) * out_per_group
            )
            gathered = _gather_transpose_output_gradient(
                grad_output,
                coordinates,
                output_shape,
                output_channels,
                out_per_group,
                kernel_coordinates,
                stride,
                padding,
                dilation,
            )
            flattened = gathered.reshape(
                batch, end - start, out_per_group * kernel_count
            )
            row_start = group * out_per_group * kernel_count
            flat_grad_input[
                :, start:end, input_start : input_start + in_per_group
            ] = _packed_ternary_input_gradient(
                flattened,
                packed[
                    row_start : row_start + out_per_group * kernel_count
                ],
                in_per_group,
                out_per_group * kernel_count,
                scale,
                None if connection_state is None else connection_state[row_start:row_start + out_per_group * kernel_count],
                connection_owner, row_start,
            )
    return (
        flat_grad_input.transpose(1, 2).reshape_as(inputs),
        None,
    )


class _PackedOnlyTernaryConvolution(torch.autograd.Function):
    """Packed convolution autograd with online, blockwise ternary plasticity."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        inputs: torch.Tensor,
        packed: torch.Tensor,
        scale: torch.Tensor,
        module: "_PackedAdaptiveConvBase",
        autograd_trigger: torch.Tensor,
    ) -> torch.Tensor:
        ctx.module = module
        ctx.save_for_backward(inputs)
        if module.transposed:
            output = _packed_transpose_conv_forward(
                inputs,
                packed,
                module._weight_shape,
                scale,
                module.stride,
                module.padding,
                module.dilation,
                module.groups,
                module.output_padding,
                module._connection_state,
                module,
            )
        else:
            output = _packed_standard_conv_forward(
                inputs,
                packed,
                module._weight_shape,
                scale,
                module.stride,
                module.padding,
                module.dilation,
                module.groups,
                module.padding_mode,
                module._connection_state,
                module,
            )
        if module.has_bias:
            bias = module.effective_weighted_bias()
            if bias is None:
                raise RuntimeError("packed convolution bias is missing")
            output = output + (
                bias.to(output.dtype) * scale.detach().to(output.dtype)
            ).view(1, module.out_channels, *([1] * module.dimensions))
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        (inputs,) = ctx.saved_tensors
        module = ctx.module
        with module._packed_residency_scope(grad_output.device):
            packed = module.packed_forward_weight()
            scale = module._packed_forward_scale
            if module.transposed:
                grad_input, _ = _packed_transpose_conv_backward(
                    inputs,
                    grad_output,
                    packed,
                    module._weight_shape,
                    scale,
                    module.stride,
                    module.padding,
                    module.dilation,
                    module.groups,
                    compute_weight_gradient=False,
                    connection_state=module._connection_state,
                    connection_owner=module,
                )
            else:
                grad_input, _ = _packed_standard_conv_backward(
                    inputs,
                    grad_output,
                    packed,
                    module._weight_shape,
                    scale,
                    module.stride,
                    module.padding,
                    module.dilation,
                    module.groups,
                    module.padding_mode,
                    compute_weight_gradient=False,
                    connection_state=module._connection_state,
                    connection_owner=module,
                )
            if module.training:
                module.learn_from_gradient(
                    inputs, grad_output, module.online_learning_rate
                )
        return grad_input, None, None, None, None


class _PackedAdaptiveConvBase(_PackedRowMetaplasticity, nn.Module):
    """Packed-authoritative convolution shared by all spatial dimensions."""

    ternary = True
    ternary_eligible = True
    dimensions = 0
    transposed = False

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: object,
        stride: object = 1,
        padding: object = 0,
        dilation: object = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        *,
        scale: Optional[float] = None,
        online_learning_rate: float = 1.0,
        _output_padding: object = 0,
    ) -> None:
        super().__init__()
        self._init_native_paging()
        if self.dimensions not in (1, 2, 3):
            raise ValueError("packed convolution dimensions must be 1, 2, or 3")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.groups = int(groups)
        if (
            self.in_channels <= 0
            or self.out_channels <= 0
            or self.groups <= 0
            or self.in_channels % self.groups
            or self.out_channels % self.groups
        ):
            raise ValueError("packed convolution has invalid channel groups")
        self.kernel_size = _spatial_tuple(kernel_size, self.dimensions, "kernel_size")
        self.stride = _spatial_tuple(stride, self.dimensions, "stride")
        self.dilation = _spatial_tuple(dilation, self.dimensions, "dilation")
        self.output_padding = _spatial_tuple(
            _output_padding, self.dimensions, "output_padding"
        )
        if any(value <= 0 for value in (*self.kernel_size, *self.stride, *self.dilation)):
            raise ValueError("packed convolution kernel, stride, and dilation must be positive")
        if any(value < 0 for value in self.output_padding):
            raise ValueError("packed convolution output padding cannot be negative")
        if self.transposed:
            self.padding = _spatial_tuple(padding, self.dimensions, "padding")
            if any(value < 0 for value in self.padding):
                raise ValueError("packed convolution padding cannot be negative")
            if padding_mode != "zeros":
                raise ValueError("packed transposed convolution supports zero padding only")
            if any(extra >= max(step, rate) for extra, step, rate in zip(
                self.output_padding, self.stride, self.dilation
            )):
                raise ValueError("packed output_padding must be less than stride or dilation")
        else:
            self.padding = (
                padding
                if isinstance(padding, str)
                else _spatial_tuple(padding, self.dimensions, "padding")
            )
            if self.padding not in ("valid", "same") and isinstance(self.padding, str):
                raise ValueError("packed convolution padding string is invalid")
            if any(self.output_padding):
                raise ValueError("standard convolution cannot have output_padding")
        if padding_mode not in {"zeros", "reflect", "replicate", "circular"}:
            raise ValueError("packed convolution padding_mode is invalid")
        self.padding_mode = padding_mode
        self.has_bias = bool(bias)
        kernel_count = math.prod(self.kernel_size)
        if self.transposed:
            self._weight_shape = (
                self.in_channels,
                self.out_channels // self.groups,
                *self.kernel_size,
            )
            self._matrix_rows = self.out_channels * kernel_count
            self._matrix_width = self.in_channels // self.groups
        else:
            self._weight_shape = (
                self.out_channels,
                self.in_channels // self.groups,
                *self.kernel_size,
            )
            self._matrix_rows = self.out_channels
            self._matrix_width = (self.in_channels // self.groups) * kernel_count
        initial_scale = (
            math.sqrt(3.0 / (self._matrix_rows + self._matrix_width))
            if scale is None
            else float(scale)
        )
        if not math.isfinite(initial_scale) or initial_scale <= 0:
            raise ValueError("packed convolution scale must be finite and positive")
        rate = float(online_learning_rate)
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("online_learning_rate must be finite and nonnegative")
        self.register_buffer(
            "_packed_forward_weight",
            self._native_buffer("_packed_forward_weight", (
                self._matrix_rows, (self._matrix_width + 3) // 4,
            )),
        )
        self.register_buffer(
            "_packed_forward_bias",
            (
                self._native_buffer("_packed_forward_bias", (
                    1, (self.out_channels + 3) // 4,
                ), fill=None if self._native_loading_checkpoint else 0x55)
                if self.has_bias
                else None
            ),
        )
        self.register_buffer(
            "_packed_forward_scale", torch.tensor(initial_scale, dtype=torch.float32)
        )
        self.register_buffer(
            "_online_learning_rate", torch.tensor(rate, dtype=torch.float32)
        )
        self.register_buffer(
            "_autograd_trigger", torch.zeros((), requires_grad=True), persistent=False
        )
        self._init_packed_stability(self._matrix_rows, self.has_bias)
        self._packed_validated_version = -1
        self._bias_validated_version = -1
        self._scale_validated_version = -1
        self._validated_device: Optional[torch.device] = None
        if not self._native_loading_checkpoint:
            with torch.no_grad():
                for start in range(0, self._matrix_rows, PACKED_TERNARY_OUTPUT_BLOCK):
                    end = min(self._matrix_rows, start + PACKED_TERNARY_OUTPUT_BLOCK)
                    if _NATIVE_PACKED_INITIALIZATION.get() is None:
                        levels = torch.randint(
                            -1, 2, (end - start, self._matrix_width), dtype=torch.int8
                        )
                    else:
                        levels = torch.randint(-1, 2, (end - start, self._matrix_width), dtype=torch.int8,
                                               generator=_NATIVE_PACKED_INITIALIZATION.get())
                    self._packed_forward_weight[start:end].copy_(
                        pack_ternary_weight(levels)
                    )
            self._validate_packed()
        self._finish_native_paging()

    def _apply(self, fn):
        result = super()._apply(fn)
        self._packed_validated_version = -1
        self._bias_validated_version = -1
        self._scale_validated_version = -1
        self._validated_device = None
        return result

    @property
    def online_learning_rate(self) -> float:
        return float(self._online_learning_rate.item())

    @online_learning_rate.setter
    def online_learning_rate(self, value: float) -> None:
        rate = float(value)
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("online_learning_rate must be finite and nonnegative")
        self._online_learning_rate.fill_(rate)

    def _validate_packed(self) -> None:
        packed = self._packed_forward_weight
        if packed.dtype != torch.uint8 or packed.shape != (
            self._matrix_rows, (self._matrix_width + 3) // 4
        ):
            raise ValueError("packed convolution synapse shape or dtype is invalid")
        for start in range(0, self._matrix_rows, PACKED_TERNARY_OUTPUT_BLOCK):
            end = min(self._matrix_rows, start + PACKED_TERNARY_OUTPUT_BLOCK)
            codes = torch.stack(
                tuple((packed[start:end] >> shift) & 0x03 for shift in (0, 2, 4, 6)),
                dim=-1,
            ).reshape(end - start, -1)
            if bool((codes[:, : self._matrix_width] == 3).any()):
                raise ValueError("packed convolution contains a reserved synapse code")
            if bool((codes[:, self._matrix_width :] != 1).any()):
                raise ValueError("packed convolution has nonzero row padding")
        bias = self._packed_forward_bias
        if self.has_bias:
            if bias is None or bias.dtype != torch.uint8 or bias.shape != (
                1, (self.out_channels + 3) // 4
            ):
                raise ValueError("packed convolution bias shape or dtype is invalid")
            if bias.device != packed.device:
                raise ValueError("packed convolution bias is on the wrong device")
            codes = torch.stack(
                tuple((bias >> shift) & 0x03 for shift in (0, 2, 4, 6)), dim=-1
            ).reshape(1, -1)
            if bool((codes[:, : self.out_channels] == 3).any()):
                raise ValueError("packed convolution bias contains a reserved code")
            if bool((codes[:, self.out_channels :] != 1).any()):
                raise ValueError("packed convolution bias has nonzero padding")
            self._bias_validated_version = int(bias._version)
        elif bias is not None:
            raise ValueError("packed convolution has an unexpected bias")
        scale = self._packed_forward_scale
        if (
            scale.numel() != 1
            or not bool(torch.isfinite(scale).all())
            or bool((scale <= 0).any())
            or scale.device != packed.device
        ):
            raise ValueError("packed convolution scale is invalid")
        self._validate_packed_stability(self._matrix_rows, packed.device)
        self._packed_validated_version = int(packed._version)
        self._scale_validated_version = int(scale._version)
        self._validated_device = packed.device

    def packed_forward_weight(self) -> torch.Tensor:
        if (
            self._packed_validated_version != int(self._packed_forward_weight._version)
            or self._scale_validated_version != int(self._packed_forward_scale._version)
            or self._packed_stability_changed()
            or self._validated_device != self._packed_forward_weight.device
            or (
                self._packed_forward_bias is not None
                and self._bias_validated_version != int(self._packed_forward_bias._version)
            )
        ):
            self._validate_packed()
        return self._packed_forward_weight

    def authoritative_packed_tensors(self) -> Tuple[torch.Tensor, ...]:
        packed = self.packed_forward_weight()
        if self._packed_forward_bias is None:
            return (packed,) + self.authoritative_connection_tensors()
        return (packed, self._packed_forward_bias) + self.authoritative_connection_tensors()

    @property
    def logical_ternary_parameter_count(self) -> int:
        return math.prod(self._weight_shape) + (
            self.out_channels if self.has_bias else 0
        ) + len(self.parallel_connections)

    @property
    def ternary_weight_shape(self) -> Tuple[int, ...]:
        return self._weight_shape

    @property
    def ternary_bias_shape(self) -> Tuple[int, ...]:
        return (self.out_channels,) if self.has_bias else ()

    def effective_weight(self) -> torch.Tensor:
        matrix = unpack_ternary_weight_rows(
            self.packed_forward_weight(), self._matrix_width
        )
        if not self.transposed:
            return matrix.reshape(self._weight_shape)
        in_per_group = self.in_channels // self.groups
        out_per_group = self.out_channels // self.groups
        spatial_axes = tuple(range(2, 2 + self.dimensions))
        return (
            matrix.reshape(self.groups, out_per_group, *self.kernel_size, in_per_group)
            .permute(0, self.dimensions + 2, 1, *spatial_axes)
            .reshape(self._weight_shape)
        )

    def effective_bias(self) -> Optional[torch.Tensor]:
        self.packed_forward_weight()
        if self._packed_forward_bias is None:
            return None
        return unpack_ternary_weight_rows(
            self._packed_forward_bias, self.out_channels
        )[0]

    @property
    def bias(self) -> Optional[torch.Tensor]:
        levels = self.effective_bias()
        if levels is None:
            return None
        return self.effective_weighted_bias().float() * self._packed_forward_scale.float()

    def packed_forward_status(self) -> Dict[str, object]:
        packed = self.packed_forward_weight()
        return {
            "format": "omni-packed-adaptive-ternary-convolution",
            "formatVersion": 2,
            "weightLevels": [-1, 0, 1],
            "weightsPerByte": PACKED_TERNARY_WEIGHTS_PER_BYTE,
            "activationBits": 8,
            "packedBytes": int(packed.numel())
            + (0 if self._packed_forward_bias is None else int(self._packed_forward_bias.numel()))
            + sum(value.numel() for value in self.authoritative_connection_tensors())
            + self.parallel_connections.storage_status()["parallelConnectionLearnedBytes"],
            "packedSignBytes": int(packed.numel()) +
                (0 if self._packed_forward_bias is None else int(self._packed_forward_bias.numel())) + self.parallel_connections.storage_status()["parallelConnectionPackedSignBytes"],
            "hasPackedBias": self.has_bias,
            "authoritativePackedWeight": True,
            "packedForward": True,
            "boundedPositionBlock": PACKED_CONV_POSITION_BLOCK,
            "denseFloatForwardWeightMaterialized": False,
            "latentMasterLearningState": False,
            **self.packed_stability_status(),
        }

    @paged_projection_call
    def forward(
        self, inputs: torch.Tensor, output_size: Optional[List[int]] = None
    ) -> torch.Tensor:
        if output_size is not None:
            raise ValueError("explicit transposed-convolution output_size is unsupported")
        if inputs.ndim != self.dimensions + 2 or inputs.shape[1] != self.in_channels:
            raise ValueError("packed convolution input shape is invalid")
        return _PackedOnlyTernaryConvolution.apply(
            inputs,
            self.packed_forward_weight(),
            self._packed_forward_scale,
            self,
            self._autograd_trigger if self.training else self._autograd_trigger.detach(),
        )

    @torch.no_grad()
    @paged_projection_call
    def learn_from_gradient(
        self,
        inputs: torch.Tensor,
        grad_output: torch.Tensor,
        learning_rate: float,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> int:
        rate = float(learning_rate)
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("learning_rate must be finite and nonnegative")
        if inputs.ndim != self.dimensions + 2 or inputs.shape[1] != self.in_channels:
            raise ValueError("packed convolution learning input is invalid")
        if (
            grad_output.ndim != inputs.ndim
            or grad_output.shape[0] != inputs.shape[0]
            or grad_output.shape[1] != self.out_channels
            or grad_output.device != inputs.device
            or inputs.device != self._packed_forward_weight.device
        ):
            raise ValueError("packed convolution learning output is invalid")
        if not bool(torch.isfinite(inputs).all()) or not bool(torch.isfinite(grad_output).all()):
            raise ValueError("packed convolution learning activity must be finite")
        if rate == 0:
            return 0
        packed = self.packed_forward_weight()
        batch = int(inputs.shape[0])
        changed = 0
        if self.transposed:
            input_shape = tuple(int(value) for value in inputs.shape[2:])
            expected = _transpose_output_shape(
                input_shape,
                self.kernel_size,
                self.stride,
                self.padding,
                self.dilation,
                self.output_padding,
            )
            if tuple(grad_output.shape[2:]) != expected:
                raise ValueError("packed transposed convolution gradient shape is invalid")
            total = math.prod(input_shape)
            kernel_coordinates = _kernel_coordinates(self.kernel_size)
            kernel_count = len(kernel_coordinates)
            in_per_group = self.in_channels // self.groups
            out_per_group = self.out_channels // self.groups
            flat_input = inputs.reshape(batch, self.in_channels, total).transpose(1, 2)
            for group in range(self.groups):
                input_start = group * in_per_group
                output_channels = slice(
                    group * out_per_group, (group + 1) * out_per_group
                )
                group_row_start = group * out_per_group * kernel_count
                for local_start in range(
                    0, out_per_group * kernel_count, PACKED_TERNARY_OUTPUT_BLOCK
                ):
                    local_end = min(
                        out_per_group * kernel_count,
                        local_start + PACKED_TERNARY_OUTPUT_BLOCK,
                    )
                    gradient = torch.zeros(
                        (local_end - local_start, in_per_group),
                        dtype=torch.float32,
                        device=inputs.device,
                    )
                    for position_start in range(0, total, PACKED_CONV_POSITION_BLOCK):
                        position_end = min(total, position_start + PACKED_CONV_POSITION_BLOCK)
                        coordinates = [
                            _unravel_spatial(index, input_shape)
                            for index in range(position_start, position_end)
                        ]
                        gathered = _gather_transpose_output_gradient(
                            grad_output,
                            coordinates,
                            expected,
                            output_channels,
                            out_per_group,
                            kernel_coordinates,
                            self.stride,
                            self.padding,
                            self.dilation,
                        ).reshape(batch * (position_end - position_start), -1)
                        activity = flat_input[
                            :, position_start:position_end,
                            input_start : input_start + in_per_group,
                        ].reshape(-1, in_per_group)
                        gradient.add_(
                            gathered[:, local_start:local_end].float().t()
                            @ activity.float()
                        )
                    if not packed_derivative_collective_active():
                        gradient.div_(max(1, batch * total))
                    changed += _apply_packed_gradient_rows(
                        packed,
                        in_per_group,
                        group_row_start + local_start,
                        gradient,
                        rate,
                        self._packed_forward_scale,
                        generator,
                        self._row_stability,
                        self._packed_stability_strength,
                    )
        else:
            input_shape = tuple(int(value) for value in inputs.shape[2:])
            pairs = _standard_padding_pairs(
                self.padding, input_shape, self.kernel_size, self.stride, self.dilation
            )
            padded = _pad_for_convolution(inputs, pairs, self.padding_mode)
            output_shape = _standard_output_shape(
                tuple(int(value) for value in padded.shape[2:]),
                self.kernel_size,
                self.stride,
                self.dilation,
            )
            if tuple(grad_output.shape[2:]) != output_shape:
                raise ValueError("packed convolution gradient shape is invalid")
            total = math.prod(output_shape)
            in_per_group = self.in_channels // self.groups
            out_per_group = self.out_channels // self.groups
            flat_grad = grad_output.reshape(
                batch, self.out_channels, total
            ).transpose(1, 2)
            for group in range(self.groups):
                channel_start = group * in_per_group
                row_start = group * out_per_group
                for start in range(row_start, row_start + out_per_group, PACKED_TERNARY_OUTPUT_BLOCK):
                    end = min(row_start + out_per_group, start + PACKED_TERNARY_OUTPUT_BLOCK)
                    gradient = torch.zeros(
                        (end - start, self._matrix_width),
                        dtype=torch.float32,
                        device=inputs.device,
                    )
                    for position_start in range(0, total, PACKED_CONV_POSITION_BLOCK):
                        position_end = min(total, position_start + PACKED_CONV_POSITION_BLOCK)
                        coordinates = [
                            _unravel_spatial(index, output_shape)
                            for index in range(position_start, position_end)
                        ]
                        patches = _extract_standard_patches(
                            padded,
                            coordinates,
                            channel_start,
                            channel_start + in_per_group,
                            self.kernel_size,
                            self.stride,
                            self.dilation,
                        ).reshape(-1, self._matrix_width)
                        downstream = flat_grad[
                            :, position_start:position_end, start:end
                        ].reshape(-1, end - start)
                        gradient.add_(downstream.float().t() @ patches.float())
                    if not packed_derivative_collective_active():
                        gradient.div_(max(1, batch * total))
                    changed += _apply_packed_gradient_rows(
                        packed,
                        self._matrix_width,
                        start,
                        gradient,
                        rate,
                        self._packed_forward_scale,
                        generator,
                        self._row_stability,
                        self._packed_stability_strength,
                    )
        if self._packed_forward_bias is not None:
            total = math.prod(tuple(int(value) for value in grad_output.shape[2:]))
            flat = grad_output.reshape(batch, self.out_channels, total)
            bias_gradient = torch.zeros(
                (self.out_channels,), dtype=torch.float32, device=inputs.device
            )
            for start in range(0, self.out_channels, PACKED_TERNARY_OUTPUT_BLOCK):
                end = min(self.out_channels, start + PACKED_TERNARY_OUTPUT_BLOCK)
                for position_start in range(0, total, PACKED_CONV_POSITION_BLOCK):
                    position_end = min(total, position_start + PACKED_CONV_POSITION_BLOCK)
                    bias_gradient[start:end].add_(
                        flat[:, start:end, position_start:position_end]
                        .float()
                        .sum(dim=(0, 2))
                    )
            if not packed_derivative_collective_active():
                bias_gradient.div_(max(1, batch * total))
            changed += _apply_packed_gradient_rows(
                self._packed_forward_bias,
                self.out_channels,
                0,
                bias_gradient[None, :],
                rate,
                self._packed_forward_scale,
                generator,
                self._bias_row_stability,
                self._packed_stability_strength,
            )
            self._bias_validated_version = int(self._packed_forward_bias._version)
        self._packed_validated_version = int(packed._version)
        if changed and self._packed_stability_strength > 0.0:
            self._pending_stability_events += 1
        return changed


class PackedAdaptiveBitConv1d(_PackedAdaptiveConvBase):
    dimensions = 1


class PackedAdaptiveBitConv2d(_PackedAdaptiveConvBase):
    dimensions = 2


class PackedAdaptiveBitConv3d(_PackedAdaptiveConvBase):
    dimensions = 3


class _PackedAdaptiveTransposeConvBase(_PackedAdaptiveConvBase):
    transposed = True

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: object,
        stride: object = 1,
        padding: object = 0,
        output_padding: object = 0,
        groups: int = 1,
        bias: bool = True,
        dilation: object = 1,
        padding_mode: str = "zeros",
        *,
        scale: Optional[float] = None,
        online_learning_rate: float = 1.0,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            padding_mode,
            scale=scale,
            online_learning_rate=online_learning_rate,
            _output_padding=output_padding,
        )


class PackedAdaptiveBitConvTranspose1d(_PackedAdaptiveTransposeConvBase):
    dimensions = 1


class PackedAdaptiveBitConvTranspose2d(_PackedAdaptiveTransposeConvBase):
    dimensions = 2


class PackedAdaptiveBitConvTranspose3d(_PackedAdaptiveTransposeConvBase):
    dimensions = 3


PACKED_AUTHORITATIVE_PROJECTION_TYPES = (
    PackedAdaptiveBitLinear,
    _PackedAdaptiveConvBase,
    PackedAdaptiveTernaryEmbedding,
)


TERNARY_PROJECTION_TYPES = PACKED_AUTHORITATIVE_PROJECTION_TYPES


def packed_runtime_status(module: nn.Module) -> Dict[str, object]:
    if hasattr(module, "_ultra_native_owner_registry"):
        from .ultra_native_runtime import ultra_native_runtime_audit
        return ultra_native_runtime_audit(module)
    packed_linear = 0
    packed_convolution = 0
    authoritative_linear = 0
    authoritative_convolution = 0
    authoritative_embedding = 0
    resident_float_master_blockers: List[str] = []
    dense_linear_blockers: List[str] = []
    dense_convolution_blockers: List[str] = []
    dense_embedding_blockers: List[str] = []
    floating_learned_parameter_blockers = [
        name or "<root>"
        for name, parameter in module.named_parameters()
        # Frozen learned weights still occupy a floating model and can be used
        # in forward computation. Disabling autograd cannot exempt them from
        # the native representation contract; fixed controls belong in buffers.
        if parameter.is_floating_point() or parameter.is_complex()
    ]
    dense_bf16_linear_materialized = False
    for name, child in module.named_modules():
        if getattr(child, "_ultra_packed_authority", False):
            # An unregistered byte authority must not disappear from a legacy
            # Tensor-only census and falsely report complete zero-owner state.
            from .ultra_native_runtime import ultra_native_runtime_audit
            return ultra_native_runtime_audit(module)
        if isinstance(child, PACKED_AUTHORITATIVE_PROJECTION_TYPES):
            # Inspect actual storage, not a constant "no master" flag. Native
            # projection owners keep only three floating scalar controls; a
            # floating parameter/buffer or retained decoded matrix is a blocker
            # even when detached or hidden from the optimizer.
            allowed_controls = {"_packed_forward_scale", "_online_learning_rate", "_autograd_trigger"}
            resident = dict(child.named_buffers(recurse=False))
            resident.update(dict(child.named_parameters(recurse=False)))
            resident.update({key: value for key, value in vars(child).items()
                             if isinstance(value, torch.Tensor)})
            for field, value in resident.items():
                if not (value.is_floating_point() or value.is_complex()):
                    continue
                if field in allowed_controls and value.numel() == 1 and not value.is_complex():
                    continue
                resident_float_master_blockers.append("%s.%s" % (name or "<root>", field))
        if isinstance(child, PackedAdaptiveTernaryEmbedding):
            authoritative_embedding += 1
        elif isinstance(child, PackedAdaptiveBitLinear):
            packed_linear += 1
            authoritative_linear += 1
        elif isinstance(child, _PackedAdaptiveConvBase):
            packed_convolution += 1
            authoritative_convolution += 1
        elif isinstance(child, nn.Linear):
            dense_linear_blockers.append(name or "<root>")
            dense_bf16_linear_materialized |= child.weight.dtype == torch.bfloat16
        elif isinstance(child, nn.Embedding):
            dense_embedding_blockers.append(name or "<root>")
        elif isinstance(
            child,
            (
                nn.Conv1d, nn.Conv2d, nn.Conv3d,
                nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d,
            ),
        ):
            dense_convolution_blockers.append(name or "<root>")
    return {
        "format": "omni-native-packed-runtime-audit",
        "formatVersion": 1,
        "complete": not dense_linear_blockers
        and not dense_convolution_blockers
        and not dense_embedding_blockers
        and not resident_float_master_blockers
        and not floating_learned_parameter_blockers,
        "weightFormat": "two-bit-ternary-signs-with-discrete-connection-strengths",
        "connectionStateVersion": CONNECTION_STATE_VERSION,
        "activationFormat": "signed-int8-dynamic-scale",
        "packedBitLinearModules": packed_linear,
        "packedConvolutionModules": packed_convolution,
        "packedAuthoritativeLinearModules": authoritative_linear,
        "packedAuthoritativeConvolutionModules": authoritative_convolution,
        "packedAuthoritativeEmbeddingModules": authoritative_embedding,
        "residentFloatMasterBlockers": resident_float_master_blockers,
        "floatingLearnedParameterBlockers": floating_learned_parameter_blockers,
        "denseLinearBlockers": dense_linear_blockers,
        "denseConvolutionBlockers": dense_convolution_blockers,
        "denseEmbeddingBlockers": dense_embedding_blockers,
        "denseBf16LinearWeightMaterialized": dense_bf16_linear_materialized,
    }


def require_packed_runtime_complete(module: nn.Module) -> Dict[str, object]:
    status = packed_runtime_status(module)
    if status["complete"] is not True:
        raise RuntimeError(
            "final packed runtime is incomplete: "
            + ", ".join(
                [
                    *status["denseLinearBlockers"],
                    *status["denseConvolutionBlockers"],
                    *status["denseEmbeddingBlockers"],
                    *status["residentFloatMasterBlockers"],
                    *status["floatingLearnedParameterBlockers"],
                    *status.get("unsupportedPackedOwners", ()),
                ]
            )
        )
    return status


class RMSNorm(nn.Module):
    def __new__(cls, *arguments, **keywords):
        replacement = construct_native_projection(cls, arguments, keywords)
        return super().__new__(cls) if replacement is NotImplemented else replacement

    def __init__(self, dimensions: int, eps: float = 1e-6):
        super().__init__()
        # The identity is fixed; the only adaptive channel gain is an exact
        # packed ternary offset. There is no resident FP32 affine master.
        self.scale_delta = PackedAdaptiveTernaryEmbedding(
            1, dimensions, scale=0.125, initial_level=0
        )
        self.register_buffer(
            "_gain_index", torch.zeros(1, dtype=torch.long), persistent=False
        )
        self.eps = eps

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        rms = inputs.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = inputs * torch.rsqrt(rms.to(inputs.dtype) + self.eps)
        # This derived one-element index must follow an explicitly placed
        # decoder region; the learned packed gain keeps its ordinary owner.
        delta = self.scale_delta(self._gain_index.to(device=inputs.device)).squeeze(0)
        return normalized * (1.0 + delta.to(dtype=normalized.dtype))


class PackedAdaptiveTernaryScalar(nn.Module):
    """Small packed adaptive correction to a fixed decoder residual gain."""

    def __new__(cls, *arguments, **keywords):
        replacement = construct_native_projection(cls, arguments, keywords)
        return super().__new__(cls) if replacement is NotImplemented else replacement

    def __init__(self, base: float, *, digits: int = 16, digit_scale: float = 0.025):
        super().__init__()
        if not math.isfinite(float(base)):
            raise ValueError("decoder residual gain base must be finite")
        self.base = float(base)
        self.levels = PackedAdaptiveTernaryEmbedding(
            1, digits, scale=digit_scale, initial_level=0
        )
        self.register_buffer("_index", torch.zeros(1, dtype=torch.long), persistent=False)

    def forward(self) -> torch.Tensor:
        return torch.tanh(self.base + self.levels(self._index).sum())


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        self.head_dim = int(head_dim)
        self.max_seq_len = max(1, int(max_seq_len))
        self.base = float(base)
        # This is a compute cache, not context capacity. Large absolute
        # positions are rotated from a bounded local table below.
        self.max_cached_tokens = 256
        inverse = 1.0 / (
            base
            ** (
                torch.arange(0, head_dim, 2, dtype=torch.float32)
                / float(head_dim)
            )
        )
        self.register_buffer("inverse_frequency", inverse, persistent=False)
        # A selected context is capacity, not an instruction to reserve the
        # complete future workspace.  RoPE tables grow geometrically from the
        # sequence that is actually executing; attention/KV state is likewise
        # produced only for live tokens.  This keeps multi-million-token
        # configurations representable on smaller hosts without pretending the
        # active cortex was shrunk.
        self.register_buffer(
            "cos", torch.empty((0, inverse.numel()), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "sin", torch.empty((0, inverse.numel()), dtype=torch.float32),
            persistent=False,
        )

    @property
    def cached_seq_len(self) -> int:
        return int(self.cos.shape[0])

    def configure_max_seq_len(self, max_seq_len: int) -> None:
        """Change capacity without eagerly materializing positional state."""

        from .basic_brain_controls import basic_rotary_configure
        if basic_rotary_configure(self, max_seq_len): return

        value = max(1, int(max_seq_len))
        self.max_seq_len = value
        if self.cached_seq_len > value:
            # Derived buffers contain no learned state.  Trimming on an
            # explicit capacity decrease releases RAM immediately.
            self.cos = self.cos[:value].contiguous()
            self.sin = self.sin[:value].contiguous()

    def _ensure_cache(self, sequence: int, device: torch.device) -> None:
        from .basic_brain_controls import basic_rotary_ensure
        if basic_rotary_ensure(self, sequence, device): return
        sequence = int(sequence)
        if sequence > self.max_seq_len:
            raise ValueError(
                "attention sequence exceeds the configured context capacity"
            )
        if sequence <= self.cached_seq_len and self.cos.device == device:
            return
        current = self.cached_seq_len if self.cos.device == device else 0
        target = max(sequence, max(16, current * 2))
        target = min(self.max_seq_len, target, self.max_cached_tokens)
        positions = torch.arange(target, dtype=torch.float32, device=device)
        inverse = self.inverse_frequency.to(device=device, dtype=torch.float32)
        angles = torch.outer(positions, inverse)
        self.cos = angles.cos()
        self.sin = angles.sin()

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        position_offset: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sequence = query.shape[-2]
        start = int(position_offset)
        if start < 0:
            raise ValueError("rotary position offset must be non-negative")
        end = start + sequence
        if end > self.max_seq_len:
            raise ValueError("attention sequence exceeds the configured context capacity")
        if end <= self.max_cached_tokens:
            self._ensure_cache(end, query.device)
            cos = self.cos[start:end].to(dtype=query.dtype)[None, None, :, :]
            sin = self.sin[start:end].to(dtype=query.dtype)[None, None, :, :]
        else:
            if end > 2 ** 24:
                # Float32 positions stop distinguishing adjacent tokens here.
                # Compute this bounded local phase on CPU in float64 (MPS has
                # no float64 kernels), then transfer only the active tile.
                positions = torch.arange(start, end, dtype=torch.float64, device="cpu")
                angles = torch.outer(positions, self.inverse_frequency.to(device="cpu", dtype=torch.float64))
                cos = angles.cos().to(device=query.device, dtype=query.dtype)[None, None, :, :]
                sin = angles.sin().to(device=query.device, dtype=query.dtype)[None, None, :, :]
            else:
                positions = torch.arange(start, end, dtype=torch.float32, device=query.device)
                angles = torch.outer(positions, self.inverse_frequency.to(query.device))
                cos = angles.cos().to(query.dtype)[None, None, :, :]
                sin = angles.sin().to(query.dtype)[None, None, :, :]

        def rotate(value: torch.Tensor) -> torch.Tensor:
            even = value[..., 0::2]
            odd = value[..., 1::2]
            result = torch.stack(
                (even * cos - odd * sin, even * sin + odd * cos), dim=-1
            )
            return result.flatten(-2)

        if acceleration_enabled() and type(query) is torch.Tensor and query.device.type == "mps":
            paired = _paired_rotary.maybe_rotate_pair(query, key, cos, sin, rotate)
            if paired is not None:
                return paired
        return rotate(query), rotate(key)


@dataclass
class _AttentionInferenceCache:
    key: Any
    value: Any

    def close(self) -> None:
        retire_activity_siblings(source for source in (self.key, self.value) if isinstance(source, PagedTensorSequence))


def _retire_undelivered_block_cache(result, args, kwargs, error):
    """Own only a fresh, exact paged pair until the regional return delivers."""
    if len(result) != 2 or kwargs.get("cache", args[0] if args else None) is not None:
        return  # Paged continuation mutates/returns its caller-owned cache.
    cache = result[1]
    if (type(cache) is _AttentionInferenceCache and type(cache.key) is PagedTensorSequence
            and type(cache.value) is PagedTensorSequence):
        retire_activity_siblings((cache.key, cache.value), operation_error=error)


# This is a native owner identity check, not a dependency on every method of
# the pager class. The actual pager's live callbacks are witnessed separately.
_FIXED_KV_PAGER_TYPES = (WorkingAttentionPager,)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: OmniConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = PackedAdaptiveBitLinear(config.d_model, config.d_model * 3)
        self.output = PackedAdaptiveBitLinear(config.d_model, config.d_model)
        self.rotary = RotaryEmbedding(self.head_dim, config.max_seq_len)
        self.dropout = config.dropout
        # Both dimensions are tiled. The total context/KV capacity is not
        # bounded by these operational tile sizes.
        self.query_chunk_tokens = 256
        self.key_chunk_tokens = 256

    def _project(
        self,
        hidden: torch.Tensor,
        position_offset: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, sequence, _ = hidden.shape
        query, key, value = self.qkv(hidden).chunk(3, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(
                batch, sequence, self.n_heads, self.head_dim
            ).transpose(1, 2)

        query, key, value = map(split_heads, (query, key, value))
        query, key = self.rotary(query, key, position_offset=position_offset)
        return query, key, value

    def _attend(
        self,
        query: torch.Tensor,
        key: Any,
        value: Any,
        position_offset: int = 0,
    ) -> torch.Tensor:
        batch, _, sequence, _ = query.shape
        query = _basic_attention_queries(self, query, key, value, position_offset)
        attended = exact_causal_attention(
            query, key, value,
            position_offset=position_offset,
            query_chunk_tokens=self.query_chunk_tokens,
            key_chunk_tokens=self.key_chunk_tokens,
            dropout=self.dropout,
            training=self.training,
        )
        attended = _basic_shared_attention(self, query, key, value, attended)
        attended = attended.transpose(1, 2).contiguous().view(
            batch, sequence, self.n_heads * self.head_dim
        )
        return self.output(attended)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self._attend(*self._project(hidden))

    def forward_cached(
        self,
        hidden: torch.Tensor,
        cache: Optional[_AttentionInferenceCache] = None,
    ) -> Tuple[torch.Tensor, _AttentionInferenceCache]:
        """Project only new tokens; cached keys already have their RoPE phase."""

        if self.training or torch.is_grad_enabled():
            raise RuntimeError("attention inference cache requires eval and no_grad")
        position_offset = 0 if cache is None else int(cache.key.shape[-2])
        query, key, value = self._project(hidden, position_offset)
        pager = current_working_attention_pager()
        if pager is None and cache is not None and isinstance(cache.key, PagedTensorSequence):
            pager = cache.key.pager
        if pager is not None:
            if cache is None:
                key_pages = value_pages = None
                try:
                    if (type(pager) is _FIXED_KV_PAGER_TYPES[0] and key.device.type in ("cpu", "mps")
                            and value.device.type == key.device.type and pager._supports_fixed_kv_tail()):
                        key_pages = pager.sequence(key, _fixed_tail=True)
                        value_pages = pager.sequence(value, _fixed_tail=True)
                    else:
                        key_pages = pager.sequence(key)
                        value_pages = pager.sequence(value)
                    cache = _AttentionInferenceCache(key_pages, value_pages)
                    attended = self._attend(query, cache.key, cache.value, position_offset)
                    return attended, cache
                except BaseException as error:
                    # A failed sequence build may already own a refused
                    # rollback. Do not retry it here or substitute the pager,
                    # which can also contain unrelated borrowed sequences.
                    pending = None
                    if key_pages is not None and value_pages is None:
                        try:
                            owner = getattr(error, "retirement_owner", None)
                            if type(owner) is PagedTensorSequence and owner.pager is pager and owner is not key_pages:
                                pending = owner
                        except BaseException:
                            pass  # Inspecting cleanup metadata cannot replace the original failure.
                    retire_activity_siblings((key_pages, value_pages), operation_error=error, deferred_owner=pending)
                    raise
            elif isinstance(cache.key, PagedTensorSequence):
                if not (type(pager) is _FIXED_KV_PAGER_TYPES[0] and (
                        pager.append_fixed_kv_pair(cache.key, cache.value, key, value)
                        or pager.append_shared_kv_pair(cache.key, cache.value, key, value)
                        or pager.append_hot_kv_pair(cache.key, cache.value, key, value))):
                    cache.key.append(key)
                    cache.value.append(value)
            else:
                raise RuntimeError("working attention pager changed within a live cache")
            attended = self._attend(query, cache.key, cache.value, position_offset)
            return attended, cache
        if cache is not None:
            key = torch.cat((cache.key, key), dim=-2)
            value = torch.cat((cache.value, value), dim=-2)
        else:
            # A split-head value view otherwise retains the full QKV storage
            # from prefill even though only V is needed for future tokens.
            value = value.clone()
        attended = self._attend(query, key, value, position_offset)
        return attended, _AttentionInferenceCache(key, value)


class SwiGLU(nn.Module):
    def __init__(self, dimensions: int, hidden_dimensions: int):
        super().__init__()
        self.up = PackedAdaptiveBitLinear(dimensions, hidden_dimensions * 2)
        self.down = PackedAdaptiveBitLinear(hidden_dimensions, dimensions)
        if (_paired_swiglu.SUPPORTED and type(self) is SwiGLU and type(self.up) is PackedAdaptiveBitLinear
                and (dimensions, hidden_dimensions) in _paired_swiglu.PACKED_GEOMETRIES):
            self._standard_swiglu_batches = _paired_swiglu.PACKED_GEOMETRIES[dimensions, hidden_dimensions]
            self.up._standard_swiglu_up = True

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        activation = None
        batches = self.__dict__.get("_standard_swiglu_batches")
        if batches and acceleration_enabled() and _paired_swiglu.SUPPORTED and type(hidden) is torch.Tensor and hidden.ndim >= 1:
            samples = hidden.numel() // max(1, hidden.shape[-1])
            if samples in batches:
                activation = _paired_swiglu.maybe_activation(self, hidden)
        if activation is None:
            gate, value = self.up(hidden).chunk(2, dim=-1)
            activation = F.silu(gate) * value
        output = self.down(activation)
        if "nap_levels" not in self._modules:
            return output
        from .nap_memory import apply_nap_memory
        return apply_nap_memory(self, output, inputs=hidden)


class DecoderBlock(nn.Module):
    def __init__(self, config: OmniConfig):
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = RMSNorm(config.d_model)
        self.feed_forward = SwiGLU(config.d_model, config.d_ff)

    @regional_block_call
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        attended = self.attention(self.attention_norm(hidden))
        hidden, normalized = self._attention_epilogue(hidden, attended)
        fed = self.feed_forward(normalized)
        del normalized
        hidden = hidden + fed
        return hidden

    def _attention_epilogue(self, hidden, attended):
        if acceleration_enabled() and type(hidden) is torch.Tensor and hidden.device.type == "mps":
            fused = _residual_rms.maybe_residual_rms(self.feed_forward_norm, hidden, attended)
            if fused is not None:
                return fused
        hidden = hidden + attended
        return hidden, self.feed_forward_norm(hidden)

    @regional_block_call(retire_unreturned=_retire_undelivered_block_cache)
    def forward_cached(
        self,
        hidden: torch.Tensor,
        cache: Optional[_AttentionInferenceCache] = None,
    ) -> Tuple[torch.Tensor, _AttentionInferenceCache]:
        attended, next_cache = self.attention.forward_cached(
            self.attention_norm(hidden), cache
        )
        try:
            hidden, normalized = self._attention_epilogue(hidden, attended)
            fed = self.feed_forward(normalized)
            del normalized
            hidden = hidden + fed
            return hidden, next_cache
        except BaseException as error:
            # The block owns fresh pages until return; the previous cache,
            # if reused, still belongs to the caller's generation scope.
            if (next_cache is not cache and isinstance(next_cache, _AttentionInferenceCache)
                    and isinstance(next_cache.key, PagedTensorSequence)):
                retire_activity_siblings((next_cache.key, next_cache.value), operation_error=error)
            raise


class TernaryExpert(nn.Module):
    """Small growable residual expert selected by an idea prototype."""

    def __init__(self, dimensions: int, hidden_dimensions: int):
        super().__init__()
        self.norm = RMSNorm(dimensions)
        self.network = SwiGLU(dimensions, hidden_dimensions)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.network(self.norm(hidden))


def _release_mps_workspace_cache(device: torch.device) -> None:
    """Retain MPSGraph cache lifetime across recomputed slot chunks.

    PyTorch may still have work queued when a tensor operation returns. An
    explicit MPS cache clear can then deallocate a graph referenced by that
    queue and abort the process. Resource admission/chunk sizing bounds this
    workspace; unlike CUDA, MPS cache release is therefore deliberately a
    no-op.
    """

    del device


class _SequentialWorkspaceSummary(torch.autograd.Function):
    """Recompute one exact slot chunk at a time during first-order backward."""

    @staticmethod
    def forward(
        ctx,
        inputs: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        workspace: "GlobalWorkspace",
        *parameters: torch.Tensor,
    ) -> torch.Tensor:
        ctx.workspace = workspace
        ctx.parameter_count = len(parameters)
        ctx.has_attention_mask = attention_mask is not None
        saved_mask = (
            attention_mask
            if attention_mask is not None
            else torch.empty(0, dtype=torch.bool, device=inputs.device)
        )
        ctx.save_for_backward(inputs, saved_mask, *parameters)
        with torch.no_grad():
            return workspace._ordered_summary(
                inputs,
                attention_mask,
                release_mps_cache=True,
            )

    @staticmethod
    @once_differentiable
    def backward(ctx, summary_gradient: torch.Tensor):
        if hasattr(ctx.workspace, "_ultra_native_owner_registry"):
            from .ultra_native_learning import ultra_workspace_summary_backward
            return ultra_workspace_summary_backward(ctx, summary_gradient)
        saved = ctx.saved_tensors
        inputs = saved[0]
        saved_mask = saved[1]
        parameters = saved[2:]
        if len(parameters) != ctx.parameter_count:
            raise RuntimeError("workspace summary parameter count changed")
        attention_mask = (
            saved_mask if ctx.has_attention_mask else None
        )
        workspace = ctx.workspace
        input_needed = bool(ctx.needs_input_grad[0])
        parameter_needed = tuple(
            bool(value) for value in ctx.needs_input_grad[3:]
        )
        input_gradient: Optional[torch.Tensor] = None
        parameter_gradients: List[Optional[torch.Tensor]] = [
            None for _ in parameters
        ]
        scaled_summary_gradient = summary_gradient / float(workspace.slots)
        chunk_slots = max(1, int(workspace.query_chunk_slots))
        # Shared packed projections are reused for every slot chunk. Their
        # weights must stay fixed throughout recomputation or later chunks
        # differentiate a different model. A small workspace accumulates one
        # bounded transient derivative and commits after all chunks. Larger
        # projections remain row-streamed online; that approximation is named
        # in operational state rather than claimed to be exact checkpointing.
        shared_synapses = sum(
            module.logical_ternary_parameter_count
            for module in workspace.modules()
            if isinstance(module, PackedAdaptiveBitLinear)
        )
        exact_transaction = shared_synapses <= 65536
        workspace.last_chunk_backward_mode = (
            "exact-bounded-packed-transaction"
            if exact_transaction
            else "online-streaming-approximate"
        )

        def replay_chunk(start: int) -> None:
            nonlocal input_gradient
            replay_inputs = inputs.detach().requires_grad_(input_needed)
            targets: List[torch.Tensor] = []
            target_indexes: List[Tuple[str, int]] = []
            if input_needed:
                targets.append(replay_inputs)
                target_indexes.append(("input", -1))
            for index, (parameter, needed) in enumerate(
                zip(parameters, parameter_needed)
            ):
                if needed:
                    targets.append(parameter)
                    target_indexes.append(("parameter", index))
            # The packed slot table has no nn.Parameter. Listing its scalar
            # autograd trigger ensures the row-local backward executes during
            # this recomputed chunk; no dense table gradient is requested.
            if workspace.latent_table.training:
                targets.append(workspace.latent_table._autograd_trigger)
                target_indexes.append(("packed-latent", -1))

            with torch.enable_grad():
                contribution = workspace._summary_chunk(
                    replay_inputs,
                    attention_mask,
                    start,
                    min(workspace.slots, start + chunk_slots),
                )
                gradients = torch.autograd.grad(
                    contribution,
                    targets,
                    grad_outputs=scaled_summary_gradient,
                    allow_unused=True,
                    create_graph=False,
                )

            for (kind, index), gradient in zip(
                target_indexes, gradients
            ):
                if gradient is None:
                    continue
                detached = gradient.detach()
                if kind == "input":
                    if input_gradient is None:
                        input_gradient = detached.clone()
                    else:
                        input_gradient.add_(detached)
                elif kind == "packed-latent":
                    continue
                elif parameter_gradients[index] is None:
                    parameter_gradients[index] = detached.clone()
                else:
                    parameter_gradients[index].add_(detached)

            del contribution, gradients, replay_inputs, targets
            del target_indexes
            _release_mps_workspace_cache(inputs.device)

        transaction = (
            packed_online_step((workspace,), max_scratch_synapses=65536)
            if exact_transaction
            else nullcontext()
        )
        with transaction:
            for start in range(0, workspace.slots, chunk_slots):
                replay_chunk(start)

        return (
            input_gradient,
            None,
            None,
            *parameter_gradients,
        )


@dataclass
class _WorkspaceInferenceChunk:
    queries: Any
    mass: Any
    weighted_values: Any

    def close(self) -> None:
        retire_activity_siblings(value for value in (self.queries, self.mass, self.weighted_values)
                                 if isinstance(value, SavedActivityTensor))


class GlobalWorkspace(nn.Module):
    """Bidirectionally distill a complete input into shared latent slots.

    Language generation remains causal at the token boundary. Before decoding
    a user turn, this module lets all tokens compete for a small shared neural
    workspace, providing a whole-input signal rather than reducing an
    experience to only the last token.
    """

    def __init__(self, dimensions: int, slots: int, iterations: int = 2):
        super().__init__()
        self.dimensions = int(dimensions)
        self.slots = max(4, int(slots))
        self.iterations = max(1, int(iterations))
        self.latent_table = PackedAdaptiveTernaryEmbedding(
            self.slots, self.dimensions
        )
        self.query = PackedAdaptiveBitLinear(dimensions, dimensions)
        self.key = PackedAdaptiveBitLinear(dimensions, dimensions)
        self.value = PackedAdaptiveBitLinear(dimensions, dimensions)
        self.update = PackedAdaptiveBitLinear(dimensions, dimensions)
        self.broadcast = PackedAdaptiveBitLinear(dimensions, dimensions)
        self.norm = RMSNorm(dimensions)
        # A workspace slot attends to the complete token sequence independently
        # of every other slot.  Chunking only this query axis therefore keeps
        # the exact objective while bounding the live score/softmax allocation.
        # During training, a custom first-order backward recomputes and frees
        # one complete chunk at a time instead of retaining all chunk graphs.
        # This execution control is deliberately not serialized neural state.
        self.query_chunk_slots = 256
        self.last_chunk_backward_mode = "not-run"

    def _latent_rows(self, start: int, end: int) -> torch.Tensor:
        """Decode only the active slot rows, not the full learned table."""
        if hasattr(self, "_ultra_native_owner_registry"):
            from .ultra_native_runtime import ultra_native_owners
            from .ultra_torch import UltraPackedEmbedding
            owners = ultra_native_owners(self)
            if not isinstance(self.latent_table, UltraPackedEmbedding) or not any(
                    owner is self.latent_table.owner for owner in owners):
                raise ValueError("Ultra workspace latent table lacks its canonical packed owner")
            indexes = torch.arange(int(start), int(end), dtype=torch.long,
                                   device=self.latent_table.owner._autograd_trigger.device)
            return self.latent_table(indexes)
        from .basic_tables import basic_table_range_rows
        basic_rows = basic_table_range_rows(self.latent_table, start, end, torch.device("cpu"))
        if basic_rows is not NotImplemented:
            return basic_rows
        pager = getattr(self.latent_table, "_native_core_pager", None)
        device = (
            self.latent_table._native_compute_device
            if pager is not None else self.latent_table.packed_forward_weight().device
        )
        indexes = torch.arange(
            int(start), int(end),
            dtype=torch.long,
            device=device,
        )
        return self.latent_table(indexes)

    @property
    def latents(self) -> torch.Tensor:
        """Transient all-slot view for explicit whole-workspace inspection."""
        return self._latent_rows(0, self.slots)

    def _attend(
        self,
        latent_chunk: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        queries = self.query(self.norm(latent_chunk))
        scores = torch.matmul(queries, keys.transpose(-2, -1))
        scores = scores / math.sqrt(float(self.dimensions))
        if attention_mask is not None:
            scores = scores.masked_fill(
                ~attention_mask[:, None, :],
                -torch.inf,
            )
        attention = F.softmax(scores.float(), dim=-1).to(values.dtype)
        return latent_chunk + self.update(torch.matmul(attention, values))

    @staticmethod
    def _validated_attention_mask(
        inputs: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if inputs.ndim != 3:
            raise ValueError(
                "global workspace expects [batch, sequence, dimensions]"
            )
        if attention_mask is None:
            return None
        if attention_mask.shape != inputs.shape[:2]:
            raise ValueError(
                "global workspace attention_mask must match [batch, sequence]"
            )
        attention_mask = attention_mask.to(
            device=inputs.device,
            dtype=torch.bool,
        )
        if not bool(attention_mask.any(dim=1).all()):
            raise ValueError(
                "global workspace attention_mask needs one token per row"
            )
        return attention_mask

    def forward(
        self,
        inputs: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attention_mask = self._validated_attention_mask(
            inputs, attention_mask
        )
        batch = inputs.shape[0]
        latents = self._latent_rows(0, self.slots).unsqueeze(0).expand(batch, -1, -1)
        keys = self.key(inputs)
        values = self.value(inputs)
        for _ in range(self.iterations):
            latents = self._attend(
                latents, keys, values, attention_mask
            )
        summary = self.broadcast(self.norm(latents)).mean(dim=1)
        return latents, summary

    def causal_summaries(
        self,
        inputs: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        _inference_cache: Optional[List[_WorkspaceInferenceChunk]] = None,
    ) -> torch.Tensor:
        """Distill every prefix with the same learned slots used at inference.

        A language loss cannot train against a bidirectional summary of its
        answer: that would expose future target bytes. Fixed learned slot
        queries let each prefix share one cumulative attention calculation,
        so the last position still integrates the complete live prompt while
        every earlier position is strictly causal. The full iterative
        workspace remains available to ``forward`` and ``summarize`` for
        complete-input encoding.
        """

        if _inference_cache is not None and (
            self.training or torch.is_grad_enabled()
        ):
            raise RuntimeError("workspace inference cache requires eval and no_grad")
        attention_mask = self._validated_attention_mask(inputs, attention_mask)
        keys = self.key(inputs)
        values = self.value(inputs)
        summary_sum: Optional[torch.Tensor] = None
        # A small bounded score range avoids overflow/underflow in a prefix
        # cumulative sum without taking a future-dependent normalization max.
        # It is equivalent to ordinary softmax for scores inside the bound.
        for start in range(0, self.slots, max(1, int(self.query_chunk_slots))):
            latent_chunk = self._latent_rows(
                start, min(self.slots, start + max(1, int(self.query_chunk_slots)))
            )
            queries = self.query(self.norm(latent_chunk))
            scores = torch.matmul(
                queries.unsqueeze(0), keys.transpose(-2, -1)
            ) / math.sqrt(float(self.dimensions))
            weights = scores.float().clamp(-16.0, 16.0).exp()
            if attention_mask is not None:
                weights = weights * attention_mask[:, None, :].to(
                    weights.dtype
                )
            prefix_mass = weights.cumsum(dim=-1)
            weighted_values = (
                weights.unsqueeze(-1) * values[:, None].float()
            ).cumsum(dim=2)
            prefix_values = weighted_values / prefix_mass.clamp_min(
                torch.finfo(weights.dtype).tiny
            ).unsqueeze(-1)
            if _inference_cache is not None:
                # Clone terminal statistics: a view would retain the entire
                # [batch, slots, prefix, dimensions] prefill allocation.
                _inference_cache.append(
                    _WorkspaceInferenceChunk(
                        freeze_runtime_tensor(queries),
                        freeze_runtime_tensor(prefix_mass[:, :, -1].clone()),
                        freeze_runtime_tensor(weighted_values[:, :, -1].clone()),
                    )
                )
            del weighted_values
            updated = latent_chunk[None, :, None, :] + self.update(
                prefix_values.to(inputs.dtype)
            )
            contribution = self.broadcast(self.norm(updated)).sum(dim=1)
            summary_sum = (
                contribution
                if summary_sum is None
                else summary_sum + contribution
            )
        if summary_sum is None:
            raise RuntimeError("global workspace has no latent slots")
        return summary_sum / float(self.slots)

    def causal_step(
        self,
        inputs: torch.Tensor,
        cache: List[_WorkspaceInferenceChunk],
    ) -> torch.Tensor:
        """Continue fixed-query prefix attention from its sufficient statistics.

        This cache holds neural attention mass and weighted activations, not
        text, answers, or a retrieval table. It is valid only for an unchanged
        model and an append-only window; the decoder owns that invalidation.
        """

        if self.training or torch.is_grad_enabled():
            raise RuntimeError("workspace inference cache requires eval and no_grad")
        keys = self.key(inputs)
        values = self.value(inputs)
        summary_sum: Optional[torch.Tensor] = None
        start = 0
        for chunk in cache:
            queries = materialize_runtime_tensor(chunk.queries, inputs.device)
            old_mass = materialize_runtime_tensor(chunk.mass, inputs.device)
            old_values = materialize_runtime_tensor(chunk.weighted_values, inputs.device)
            end = start + int(queries.shape[0])
            latent_chunk = self._latent_rows(start, end)
            scores = torch.matmul(
                queries.unsqueeze(0), keys.transpose(-2, -1)
            ) / math.sqrt(float(self.dimensions))
            weights = scores.float().clamp(-16.0, 16.0).exp()
            prefix_mass = weights.cumsum(dim=-1) + old_mass.unsqueeze(-1)
            weighted_values = (
                weights.unsqueeze(-1) * values[:, None].float()
            ).cumsum(dim=2) + old_values.unsqueeze(2)
            prefix_values = weighted_values / prefix_mass.clamp_min(
                torch.finfo(weights.dtype).tiny
            ).unsqueeze(-1)
            new_mass = freeze_runtime_tensor(prefix_mass[:, :, -1].clone())
            new_values = freeze_runtime_tensor(weighted_values[:, :, -1].clone())
            for previous in (chunk.mass, chunk.weighted_values):
                if isinstance(previous, SavedActivityTensor):
                    previous.close()
            chunk.mass = new_mass
            chunk.weighted_values = new_values
            updated = latent_chunk[None, :, None, :] + self.update(
                prefix_values.to(inputs.dtype)
            )
            contribution = self.broadcast(self.norm(updated)).sum(dim=1)
            summary_sum = (
                contribution
                if summary_sum is None
                else summary_sum + contribution
            )
            start = end
        if summary_sum is None or start != self.slots:
            raise ValueError("workspace inference cache has the wrong slot count")
        return summary_sum / float(self.slots)

    def _summary_chunk(
        self,
        inputs: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        start: int,
        end: int,
    ) -> torch.Tensor:
        keys = self.key(inputs)
        values = self.value(inputs)
        latent_chunk = self._latent_rows(start, end).unsqueeze(0).expand(
            inputs.shape[0], -1, -1
        )
        for _ in range(self.iterations):
            latent_chunk = self._attend(
                latent_chunk, keys, values, attention_mask
            )
        return self.broadcast(self.norm(latent_chunk)).sum(dim=1)

    def _ordered_summary(
        self,
        inputs: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        *,
        release_mps_cache: bool = False,
    ) -> torch.Tensor:
        keys = self.key(inputs)
        values = self.value(inputs)
        chunk_slots = max(1, int(self.query_chunk_slots))
        summary_sum: Optional[torch.Tensor] = None
        for start in range(0, self.slots, chunk_slots):
            latent_chunk = self._latent_rows(
                start, min(self.slots, start + chunk_slots)
            ).unsqueeze(0).expand(inputs.shape[0], -1, -1)
            for _ in range(self.iterations):
                latent_chunk = self._attend(
                    latent_chunk, keys, values, attention_mask
                )
            contribution = self.broadcast(
                self.norm(latent_chunk)
            ).sum(dim=1)
            summary_sum = (
                contribution
                if summary_sum is None
                else summary_sum + contribution
            )
            if release_mps_cache:
                del contribution, latent_chunk
                _release_mps_workspace_cache(inputs.device)
        if summary_sum is None:
            raise RuntimeError("global workspace has no latent slots")
        return summary_sum / float(self.slots)

    def summarize(
        self,
        inputs: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return the exact workspace summary without retaining all slots.

        Workspace slots never attend to one another.  A slot chunk can
        therefore complete every recurrent iteration independently, project
        its final latents, and contribute its ordered sum to the same mean as
        :meth:`forward`.  Training uses a first-order custom autograd path that
        retains only the inputs and parameters, then recomputes, differentiates,
        and releases one complete slot chunk at a time during backward.
        """

        attention_mask = self._validated_attention_mask(
            inputs, attention_mask
        )
        chunk_slots = max(1, int(self.query_chunk_slots))
        from .basic_generation import basic_generation_domain
        if basic_generation_domain(self) is not None:
            # Basic's real operators already save bounded activity through
            # the original Step/pager. Legacy no-grad/replay would suppress
            # their issued bindings and replay a different learning protocol.
            self.last_chunk_backward_mode = "basic-native-saved-activity" if torch.is_grad_enabled() else "basic-native-no-grad"
            return self._ordered_summary(inputs, attention_mask)
        parameters = tuple(self.parameters())
        sequential_backward = (
            torch.is_grad_enabled()
            and self.slots > chunk_slots
            and (
                inputs.requires_grad
                or any(parameter.requires_grad for parameter in parameters)
            )
        )
        if sequential_backward:
            return _SequentialWorkspaceSummary.apply(
                inputs,
                attention_mask,
                self,
                *parameters,
            )
        return self._ordered_summary(inputs, attention_mask)


class ActionPolicyHead(nn.Module):
    """Neural policy over conversational and embodied action channels."""

    # A shared inverse temperature sharpens a learned class margin without
    # changing the selected class or assigning a particular action to text.
    # This is architecture normalization, not a learned/floating synapse.
    logit_gain = 2.0

    def __init__(self, dimensions: int):
        super().__init__()
        self.hidden_width = int(dimensions) * 4
        self.norm = RMSNorm(dimensions)
        self.hidden = PackedAdaptiveBitLinear(
            dimensions,
            self.hidden_width,
            bias=True,
            online_learning_rate=4.0,
        )
        self.projection = PackedAdaptiveBitLinear(
            self.hidden_width,
            len(ACTION_KINDS),
            bias=True,
            online_learning_rate=4.0,
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim == 3:
            hidden = hidden[:, -1]
        return self.logit_gain * self.projection(
            F.silu(self.hidden(self.norm(hidden)))
        )


class ToolRouteHead(nn.Module):
    """Trainable internal-state/candidate compatibility for typed tool routes.

    Uniform feature hashing describes structural route identities, not chat
    utterances on the deployed path. The text query remains checkpointed for
    older diagnostics but is not trained by new ground-up builds. Cross-entropy
    trains the internal query and candidate ternary projections. The registry
    contains schema identities and numeric features, never utterances, answers,
    or nearest-neighbor keys. Unknown routes and an untrained checkpoint fail
    closed.
    """

    feature_width = 1024
    latent_width = 96

    def __init__(self, state_width: int = 64) -> None:
        super().__init__()
        self.query = PackedAdaptiveBitLinear(self.feature_width, self.latent_width, bias=True)
        self.internal_query = PackedAdaptiveBitLinear(state_width, self.latent_width, bias=True)
        self.candidate = PackedAdaptiveBitLinear(self.feature_width, self.latent_width, bias=False)
        self.register_buffer("route_keys", torch.empty((0, 32), dtype=torch.uint8))
        self.register_buffer("route_features", torch.empty((0, self.feature_width)))
        self.register_buffer("training_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("internal_training_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("experience_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("experience_event_keys", torch.empty((0, 32), dtype=torch.uint8))
        self.register_buffer("null_features", self.encode("<no-action>"))

    @classmethod
    def encode(cls, text: str) -> torch.Tensor:
        """Apply the same domain-agnostic token/character map to every input."""
        words = str(text).casefold().split()
        values = [0.0] * cls.feature_width
        pager = current_working_attention_pager()
        visited = 0

        def accumulate(unit: str) -> None:
            nonlocal visited
            digest = hashlib.blake2b(unit.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % cls.feature_width
            values[index] += 1.0 if digest[4] & 1 else -1.0
            visited += 1
            if pager is not None and visited % 1024 == 0:
                pager.check_cancelled()

        for word in words:
            accumulate("word:" + word)
        for word in words:
            bounded = "^" + word + "$"
            for width in (2, 3, 4):
                for index in range(max(0, len(bounded) - width + 1)):
                    accumulate("gram:" + bounded[index:index + width])
        return F.normalize(torch.tensor(values, dtype=torch.float32), dim=0)

    @staticmethod
    def identity(tool_id: str, action: str) -> bytes:
        return hashlib.sha256((tool_id + "\x00" + action).encode("utf-8")).digest()

    def route_index(self, tool_id: str, action: str) -> Optional[int]:
        key = torch.tensor(list(self.identity(tool_id, action)), dtype=torch.uint8,
                           device=self.route_keys.device)
        found = (self.route_keys == key).all(dim=-1).nonzero().flatten()
        return int(found[0].item()) if found.numel() else None

    @native_neural_activity
    def register_route(self, tool_id: str, action: str) -> int:
        from .basic_brain_controls import basic_register_tool_route
        basic = basic_register_tool_route(self, tool_id, action)
        if basic is not NotImplemented: return basic
        existing = self.route_index(tool_id, action)
        if existing is not None:
            return existing
        key = torch.tensor([list(self.identity(tool_id, action))], dtype=torch.uint8,
                           device=self.route_keys.device)
        # Identity fields are structural schema values, not tool descriptions.
        features = self.encode(tool_id + " " + action).to(self.route_features.device)
        self.route_keys = torch.cat((self.route_keys, key), dim=0)
        self.route_features = torch.cat((self.route_features, features[None]), dim=0)
        return int(self.route_keys.shape[0]) - 1

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        queries = F.normalize(torch.tanh(self.query(features)), dim=-1)
        candidates = F.normalize(self.candidate(torch.cat(
            (self.null_features[None], self.route_features), dim=0
        )), dim=-1)
        return 16.0 * (queries @ candidates.t())

    def forward_internal(
        self, neural_state: torch.Tensor, candidate_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if neural_state.ndim != 2:
            raise ValueError("internal route state must be batched")
        queries = F.normalize(torch.tanh(self.internal_query(neural_state)), dim=-1)
        features = self.route_features if candidate_features is None else candidate_features
        candidates = F.normalize(self.candidate(torch.cat(
            (self.null_features[None], features), dim=0
        )), dim=-1)
        return 16.0 * (queries @ candidates.t())

    @torch.no_grad()
    def select(self, text: str, schemas: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        evidence: Dict[str, Any] = {
            "kind": "trained-neural-schema-route",
            "trainingSteps": int(self.training_steps.item()),
            "experienceUpdates": int(self.experience_updates.item()),
            "featureEncoding": "uniform-hashed-word-and-character-ngrams",
            "keywordRouteRules": False,
            "sourceTextLookup": False,
            "selected": None,
        }
        if not evidence["trainingSteps"]:
            return {**evidence, "reason": "untrained-route-head"}
        enabled: Dict[int, Tuple[str, str]] = {}
        for schema in schemas:
            if str(schema.get("grant", "ask")).lower() == "off":
                continue
            for action in schema.get("actions", ()):
                tool_id = str(schema.get("id", ""))
                index = self.route_index(tool_id, str(action))
                if index is not None:
                    enabled[index + 1] = (tool_id, str(action))
        if not enabled:
            return {**evidence, "reason": "no-trained-enabled-candidate"}
        logits = self(self.encode(text)[None].to(self.route_features.device))[0]
        if not bool(torch.isfinite(logits).all()):
            return {**evidence, "reason": "non-finite-route-head"}
        probabilities = logits.softmax(-1)
        winner = int(probabilities.argmax().item())
        confidence = float(probabilities[winner].item())
        evidence.update({
            "confidence": confidence,
            "minimumConfidence": 0.70,
            "noActionProbability": float(probabilities[0].item()),
            "candidates": [
                {"toolId": pair[0], "action": pair[1],
                 "probability": float(probabilities[index].item())}
                for index, pair in enabled.items()
            ],
        })
        # Disabled routes remain probability competitors: removing a capability
        # must never promote a different action merely by renormalizing it.
        if winner not in enabled or confidence < 0.70:
            return {**evidence, "reason": "no-confident-enabled-route"}
        pair = enabled[winner]
        return {**evidence, "selected": {"toolId": pair[0], "action": pair[1]},
                "reason": "trained-weights"}

    @torch.no_grad()
    def select_internal(
        self, neural_state: torch.Tensor, schemas: Sequence[Mapping[str, Any]]
    ) -> Dict[str, Any]:
        """Choose a route from active neurons, not synthesized focus text."""

        evidence: Dict[str, Any] = {
            "kind": "trained-internal-schema-route",
            "trainingSteps": int(self.internal_training_steps.item()),
            "sourceTextLookup": False,
            "hiddenPrompt": False,
            "selected": None,
        }
        if not evidence["trainingSteps"]:
            return {**evidence, "reason": "untrained-internal-route"}
        enabled: Dict[int, Tuple[str, str]] = {}
        novel_features: List[torch.Tensor] = []
        novel_indexes: Dict[Tuple[str, str], int] = {}
        for schema in schemas:
            if str(schema.get("grant", "ask")).lower() == "off":
                continue
            for action in schema.get("actions", ()):
                tool_id = str(schema.get("id", ""))
                index = self.route_index(tool_id, str(action))
                if index is None:
                    pair = (tool_id, str(action))
                    if pair not in novel_indexes:
                        novel_indexes[pair] = int(self.route_features.shape[0]) + len(novel_features)
                        novel_features.append(self.encode(tool_id + " " + str(action)).to(self.route_features.device))
                    index = novel_indexes[pair]
                if index is not None:
                    enabled[index + 1] = (tool_id, str(action))
        if not enabled:
            return {**evidence, "reason": "no-trained-enabled-candidate"}
        pager = current_working_attention_pager()
        if pager is not None:
            pager.admit_compute(
                (int(self.route_features.shape[0]) + len(novel_features) + 1) * self.feature_width * 16,
                "structural route candidate activity", device=self.route_features.device,
            )
        candidate_features = (
            torch.cat((self.route_features, torch.stack(novel_features)), dim=0)
            if novel_features else self.route_features
        )
        evidence["unseenStructuralCandidates"] = len(novel_features)
        evidence["generalizationVerified"] = False
        logits = self.forward_internal(neural_state.to(self.route_features.device), candidate_features)[0]
        if not bool(torch.isfinite(logits).all()):
            return {**evidence, "reason": "non-finite-internal-route"}
        probabilities = logits.softmax(-1)
        winner = int(probabilities.argmax().item())
        confidence = float(probabilities[winner].item())
        evidence.update({"confidence": confidence, "minimumConfidence": 0.70})
        if winner not in enabled or confidence < 0.70:
            return {**evidence, "reason": "no-confident-enabled-route"}
        pair = enabled[winner]
        return {
            **evidence,
            "selected": {"toolId": pair[0], "action": pair[1]},
            "reason": "trained-internal-weights",
        }

    def prepare_bounded_state_load(self, specs, prefix: str) -> None:
        if "_ultra_native_activity_lock" in self.__dict__:
            raise RuntimeError("Ultra tool-route state requires its typed joint neural restore")
        pager = getattr(self.query, "_native_core_pager", None)
        if pager is not None and pager.reserve_admission is not None:
            required = sum(specs[prefix + name].byte_count
                           for name in ("route_keys", "route_features", "experience_event_keys")
                           if prefix + name in specs)
            pager.reserve_admission(required, self.null_features.device)
        keys = specs.get(prefix + "route_keys")
        features = specs.get(prefix + "route_features")
        if keys is not None and features is not None and keys.shape[0] != features.shape[0]:
            raise ValueError(prefix + "route registry lengths disagree")
        for name in ("route_keys", "route_features", "experience_event_keys"):
            spec = specs.get(prefix + name)
            if spec is None:
                continue
            width = self.feature_width if name == "route_features" else 32
            dtype = torch.float32 if name == "route_features" else torch.uint8
            if len(spec.shape) != 2 or spec.shape[1] != width or spec.dtype != dtype:
                raise ValueError(prefix + name + " has invalid route registry shape/dtype")
            setattr(self, name, torch.empty(spec.shape, dtype=dtype, device=self.null_features.device))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if "_ultra_native_activity_lock" in self.__dict__:
            raise RuntimeError("Ultra tool-route state requires its typed joint neural restore")
        # The learned schema registry grows only when independent typed training
        # evidence introduces a route. All state is still tensor-checkpointed.
        for name in ("route_keys", "route_features", "experience_event_keys"):
            value = state_dict.get(prefix + name)
            if isinstance(value, torch.Tensor):
                expected_width = self.feature_width if name == "route_features" else 32
                if value.ndim != 2 or value.shape[1] != expected_width:
                    error_msgs.append(prefix + name + " has invalid route registry shape")
                    continue
                setattr(self, name, torch.empty_like(value, device=self.null_features.device))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)


class ActionArgumentHead(nn.Module):
    """Ternary, autoregressive typed-argument decoder in the same checkpoint.

    Its condition is an active neural state plus numeric features of one
    structural tool schema. No utterance, assembly label, tool description,
    answer table, or behavioral prompt is read while decoding. The project
    curriculum can teach JSON syntax, but only confirmed host outcomes may
    enable autonomous decoding of real argument values.
    """

    eos_id = 256
    start_id = 257
    token_count = 258
    output_count = 257

    def __init__(self, dimensions: int):
        super().__init__()
        self.dimensions = int(dimensions)
        self.condition = PackedAdaptiveBitLinear(
            self.dimensions + ToolRouteHead.feature_width,
            self.dimensions,
            bias=True,
        )
        self.token_embedding = PackedAdaptiveTernaryEmbedding(
            self.token_count, self.dimensions
        )
        self.transition = PackedAdaptiveBitLinear(self.dimensions * 2, self.dimensions, bias=True)
        self.output = PackedAdaptiveBitLinear(self.dimensions, self.output_count, bias=True)
        self.register_buffer("training_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("grounded_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("route_keys", torch.empty((0, 32), dtype=torch.uint8))
        self.register_buffer("grounded_route_updates", torch.empty((0,), dtype=torch.long))

    @native_neural_activity
    def register_route(self, tool_id: str, action: str) -> int:
        from .basic_brain_controls import basic_register_argument_route
        basic = basic_register_argument_route(self, tool_id, action)
        if basic is not NotImplemented: return basic
        key = torch.tensor(
            list(ToolRouteHead.identity(tool_id, action)),
            dtype=torch.uint8, device=self.route_keys.device,
        )
        found = (self.route_keys == key).all(-1).nonzero().flatten()
        if found.numel():
            return int(found[0].item())
        self.route_keys = torch.cat((self.route_keys, key[None]), dim=0)
        self.grounded_route_updates = torch.cat((
            self.grounded_route_updates,
            torch.zeros((1,), dtype=torch.long, device=self.route_keys.device),
        ))
        return int(self.route_keys.shape[0]) - 1

    def grounded_for(self, tool_id: str, action: str) -> int:
        key = torch.tensor(
            list(ToolRouteHead.identity(tool_id, action)),
            dtype=torch.uint8, device=self.route_keys.device,
        )
        found = (self.route_keys == key).all(-1).nonzero().flatten()
        return int(self.grounded_route_updates[int(found[0])].item()) if found.numel() else 0

    @staticmethod
    def schema_features(
        tool_id: str, action: str, schema: Mapping[str, Any]
    ) -> Optional[torch.Tensor]:
        """Hash only field names, types, and required flags into numeric input."""

        if schema.get("id") != tool_id or action not in schema.get("actions", ()):
            return None
        if str(schema.get("grant", "ask")).lower() == "off":
            return None
        by_action = schema.get("actionInputSchemas")
        typed = (
            by_action.get(action)
            if isinstance(by_action, Mapping)
            else schema.get("inputSchema")
        )
        if not isinstance(typed, Mapping):
            return None
        properties = typed.get("properties", {})
        required = typed.get("required", ())
        if not isinstance(properties, Mapping) or not isinstance(required, (list, tuple)):
            return None
        typed = structural_schema(typed)
        if typed is None:
            return None
        structure = json.dumps(
            [tool_id, action, typed], ensure_ascii=False, sort_keys=True,
            separators=(",", ":"),
        )
        return ToolRouteHead.encode(structure)

    def forward(
        self,
        neural_state: torch.Tensor,
        schema_features: torch.Tensor,
        prefixes: torch.Tensor,
    ) -> torch.Tensor:
        if neural_state.ndim != 2 or neural_state.shape[-1] != self.dimensions:
            raise ValueError("action argument neural state has invalid shape")
        if (
            schema_features.ndim != 2
            or schema_features.shape != (
                neural_state.shape[0], ToolRouteHead.feature_width
            )
        ):
            raise ValueError("action argument schema features have invalid shape")
        if prefixes.ndim != 2 or prefixes.shape[0] != neural_state.shape[0]:
            raise ValueError("action argument prefix has invalid shape")
        state = torch.tanh(
            self.condition(torch.cat((neural_state, schema_features), dim=-1))
        )
        logits = []
        for index in range(prefixes.shape[1]):
            token = self.token_embedding(prefixes[:, index])
            state = torch.tanh(self.transition(torch.cat((state, token), dim=-1)))
            logits.append(self.output(state))
        return torch.stack(logits, dim=1)

    def supervised_loss(
        self,
        neural_state: torch.Tensor,
        schema_features: torch.Tensor,
        arguments: Mapping[str, Any],
    ) -> torch.Tensor:
        """Teacher-force one typed host/curriculum argument object."""

        encoded = json.dumps(
            dict(arguments), ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        if not encoded:
            raise ValueError("action argument target is empty")
        pager = current_working_attention_pager()
        if pager is not None:
            amount = (len(encoded) + 1) * (12 * self.dimensions + 4 * self.output_count) * 4
            from .basic_tool_learning import basic_argument_teacher_forcing_admission
            if not basic_argument_teacher_forcing_admission(self, pager, amount):
                pager.admit_compute(amount, "bounded typed-argument teacher forcing", device=neural_state.device)
        device = neural_state.device
        prefixes = torch.tensor(
            [[self.start_id, *encoded]], dtype=torch.long, device=device,
        )
        targets = torch.tensor(
            [[*encoded, self.eos_id]], dtype=torch.long, device=device,
        )
        hooks = pager.saved_activation_hooks() if pager is not None else nullcontext()
        with hooks:
            logits = self(neural_state, schema_features, prefixes)
        return F.cross_entropy(
            logits.float().reshape(-1, self.output_count),
            targets.reshape(-1),
        )

    @torch.no_grad()
    def decode(
        self,
        neural_state: torch.Tensor,
        schema_features: torch.Tensor,
        *,
        tool_id: str,
        action: str,
        max_output_bytes: int = 512,
        minimum_mean_probability: float = 0.85,
        input_schema: Optional[Mapping[str, Any]] = None,
        allow_declared_training: bool = True,
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        evidence: Dict[str, Any] = {
            "kind": "ternary-neural-argument-decoder",
            "syntaxTrainingSteps": int(self.training_steps.item()),
            "groundedTrainingSteps": int(self.grounded_steps.item()),
            "groundedRouteUpdates": self.grounded_for(tool_id, action),
            "hiddenPrompt": False,
            "sourceTextLookup": False,
            "arguments": None,
            "generalizationVerified": False,
            "hostCapabilityVerified": False,
        }
        known_route = any(
            torch.equal(row.cpu(), torch.tensor(list(ToolRouteHead.identity(tool_id, action)), dtype=torch.uint8))
            for row in self.route_keys
        )
        if evidence["groundedRouteUpdates"] < 1 and not (
            allow_declared_training and evidence["syntaxTrainingSteps"] > 0
        ):
            return {**evidence, "reason": "untrained-grounded-route"}
        evidence["trainingProvenance"] = (
            "confirmed-host-trajectory" if evidence["groundedRouteUpdates"] > 0
            else "declared-native-typed-trajectory" if known_route
            else "declared-native-typed-generalization"
        )
        evidence["routeSeenInDeclaredTraining"] = known_route
        if not bool(torch.isfinite(neural_state).all()) or not bool(
            torch.isfinite(schema_features).all()
        ):
            return {**evidence, "reason": "non-finite-condition"}
        budget = max(1, int(max_output_bytes))
        state = torch.tanh(
            self.condition(torch.cat((neural_state, schema_features), dim=-1))
        )
        token = torch.tensor([self.start_id], dtype=torch.long, device=neural_state.device)
        generated = bytearray()
        probabilities: List[float] = []
        for _ in range(budget):
            if cancelled is not None and cancelled():
                return {**evidence, "reason": "argument-decoding-cancelled"}
            pager = current_working_attention_pager()
            if pager is not None:
                pager.admit_compute((16 * self.dimensions + 2 * self.output_count) * 4, "same-cortex argument token")
            state = torch.tanh(
                self.transition(
                    torch.cat((state, self.token_embedding(token)), dim=-1)
                )
            )
            logits = self.output(state).float()[0]
            if not bool(torch.isfinite(logits).all()):
                return {**evidence, "reason": "non-finite-token-logits"}
            distribution = F.softmax(logits, dim=-1)
            token_id = int(distribution.argmax().item())
            probabilities.append(float(distribution[token_id].item()))
            if token_id == self.eos_id:
                break
            generated.append(token_id)
            token = torch.tensor([token_id], dtype=torch.long, device=neural_state.device)
        else:
            return {**evidence, "reason": "decode-budget-exhausted"}
        mean_probability = sum(probabilities) / len(probabilities)
        evidence["meanTokenProbability"] = mean_probability
        if mean_probability < minimum_mean_probability:
            return {**evidence, "reason": "uncertain-argument-decoding"}
        try:
            parsed = json.loads(bytes(generated).decode("utf-8", errors="strict"))
        except (UnicodeError, ValueError):
            return {**evidence, "reason": "invalid-argument-json"}
        if not isinstance(parsed, dict):
            return {**evidence, "reason": "arguments-not-an-object"}
        if input_schema is not None and not validate_structural_value(parsed, input_schema):
            return {**evidence, "reason": "argument-schema-rejected"}

        def synthetic_placeholder(value: Any) -> bool:
            if isinstance(value, str):
                return value in {
                    "<absolute-path>", "<explicit-query>", "<explicit-objective>",
                    "<explicit-content>", "<explicit-command>", "<explicit-path>",
                }
            if isinstance(value, list):
                return any(synthetic_placeholder(item) for item in value)
            if isinstance(value, dict):
                return any(synthetic_placeholder(item) for item in value.values())
            return False

        if synthetic_placeholder(parsed):
            return {**evidence, "reason": "curriculum-placeholder-rejected"}
        return {**evidence, "arguments": parsed, "reason": "learned-typed-arguments"}

    def prepare_bounded_state_load(self, specs, prefix: str) -> None:
        pager = getattr(self.condition, "_native_core_pager", None)
        if "_ultra_native_activity_lock" in self.__dict__:
            raise RuntimeError("Ultra action-argument state requires its typed joint neural restore")
        if pager is not None and pager.reserve_admission is not None:
            required = sum(specs[prefix + name].byte_count
                           for name in ("route_keys", "grounded_route_updates")
                           if prefix + name in specs)
            pager.reserve_admission(required, self.training_steps.device)
        keys = specs.get(prefix + "route_keys")
        updates = specs.get(prefix + "grounded_route_updates")
        if keys is not None and updates is not None and (
            len(keys.shape) != 2 or keys.shape[1] != 32
            or len(updates.shape) != 1 or keys.shape[0] != updates.shape[0]
            or keys.dtype != torch.uint8 or updates.dtype != torch.long
        ):
            raise ValueError(prefix + "grounded route registry lengths/dtypes disagree")
        for name in ("route_keys", "grounded_route_updates"):
            spec = specs.get(prefix + name)
            if spec is not None:
                setattr(self, name, torch.empty(spec.shape, dtype=spec.dtype, device=self.training_steps.device))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        if "_ultra_native_activity_lock" in self.__dict__:
            raise RuntimeError("Ultra action-argument state requires its typed joint neural restore")
        keys = state_dict.get(prefix + "route_keys")
        updates = state_dict.get(prefix + "grounded_route_updates")
        if (
            isinstance(keys, torch.Tensor)
            and isinstance(updates, torch.Tensor)
            and (keys.ndim != 2 or updates.ndim != 1
                 or keys.shape[0] != updates.shape[0])
        ):
            error_msgs.append(prefix + "grounded route registry lengths disagree")
        for name, width in (("route_keys", 32), ("grounded_route_updates", None)):
            value = state_dict.get(prefix + name)
            if isinstance(value, torch.Tensor):
                if (value.ndim != (2 if width else 1)
                        or (width and value.shape[1] != width)):
                    error_msgs.append(prefix + name + " has invalid route registry shape")
                    continue
                setattr(self, name, torch.empty_like(value, device=self.training_steps.device))
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )


@dataclass
class _DecoderInferenceCache:
    length: int
    signature: Tuple[Any, ...]
    workspace: List[_WorkspaceInferenceChunk]
    attention: List[_AttentionInferenceCache]
    hidden_sum: torch.Tensor
    memory_hidden: Optional[torch.Tensor]
    neural_state: Optional[torch.Tensor] = None

    def close(self) -> None:
        retire_activity_siblings((*self.workspace, *self.attention))


class OmniDecoder(GenerationMetadataOwner, nn.Module):
    """A compact, from-scratch autoregressive decoder.

    It has no system prompt, preference head, reward model, or pretrained
    component.  Internal idea vectors can bias activations without injecting
    remembered source text into the token stream.
    """

    def __init__(self, config: OmniConfig):
        super().__init__()
        config.validate()
        self._initialize_decoder_source(config)

    def _initialize_decoder_source(self, config: OmniConfig):
        """One deterministic source body shared by validated construction.

        Public construction validates before entering. The explicit Ultra
        source uses its exact private active-host proof, never a caller flag.
        Keep allocation order unchanged: it defines private RNG/owner identity.
        """
        self.config = config
        self.native_core_pager = current_native_core_pager()
        self.embedding = PackedAdaptiveTernaryEmbedding(
            config.vocab_size, config.d_model, padding_idx=0
        )
        # Distillation latents scale with the hardware-resolved recurrent
        # workspace. The old fixed 32-latent ceiling made higher tiers claim
        # more working memory without giving whole-input integration more
        # capacity. Extended memory can expand this population; physical tier
        # selection remains the resource guard.
        workspace_slots = max(8, config.working_memory_slots // 4)
        self.global_workspace = GlobalWorkspace(
            config.d_model,
            slots=workspace_slots,
            iterations=max(1, min(4, config.liquid_steps)),
        )
        self.workspace_strength = PackedAdaptiveTernaryScalar(0.12)
        self.memory_projection = PackedAdaptiveBitLinear(config.idea_dim, config.d_model)
        self.memory_strength = PackedAdaptiveTernaryScalar(0.15)
        self.blocks = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model)
        self.language_head = PackedAdaptiveBitLinear(config.d_model, config.vocab_size)
        self.action_policy = ActionPolicyHead(config.d_model)
        self.internal_action_policy = ActionPolicyHead(config.d_model)
        self.experts = nn.ModuleList()
        self.expert_prototypes = nn.ModuleList()
        # Operational metadata only; never serialized in the neural state.
        self.last_generation_cache_mode = "not-started"
        self.last_generation_self_wait_id = None
        self.tool_route_head = ToolRouteHead(config.d_model)
        self.action_argument_head = ActionArgumentHead(config.d_model)
        cortical_region = construct_native_cortical_region(config.d_model)
        if cortical_region is not None:
            self._ultra_cortical_region = cortical_region

    @property
    def expert_count(self) -> int:
        return len(self.experts)

    def grow_expert(self, prototype: Optional[torch.Tensor] = None) -> int:
        from .basic_native_factory import basic_domain_for_module
        if basic_domain_for_module(self)is not None:
            from .basic_brain_growth import grow_basic_expert
            return grow_basic_expert(self, prototype)
        if hasattr(self, "_ultra_native_owner_registry"):
            from .ultra_native_growth import grow_ultra_expert
            return grow_ultra_expert(self, prototype)
        scope = (self.native_core_pager.construction(
            from_checkpoint=bool(self.embedding._native_loading_checkpoint)
        ) if self.native_core_pager is not None else nullcontext())
        with scope:
            return self._grow_expert_impl(prototype)

    def _grow_expert_impl(self, prototype: Optional[torch.Tensor] = None) -> int:
        from .basic_native_factory import basic_domain_for_module
        if basic_domain_for_module(self) is not None:
            from .basic_brain_growth import grow_basic_expert
            return grow_basic_expert(self, prototype)
        if hasattr(self, "_ultra_native_owner_registry"):
            from .ultra_native_growth import grow_ultra_expert
            return grow_ultra_expert(self, prototype)
        device = (self.embedding._native_compute_device if self.native_core_pager is not None
                  else self.embedding.packed_forward_weight().device)
        # Dynamic growth uses the same model storage owner as construction.
        # The outer load scope carries deferred initialization for saved experts.
        pager_scope = (self.native_core_pager.construction(
            from_checkpoint=bool(self.embedding._native_loading_checkpoint)
        ) if self.native_core_pager is not None else nullcontext())
        with pager_scope:
            expert = TernaryExpert(self.config.d_model, max(16, self.config.d_ff // 2))
            if not expert.network.down._native_loading_checkpoint:
                # Keep inward activity learnable while adding no outward
                # residual yet. Independent gates cannot renormalize existing
                # experts when this zero-output capacity is appended.
                expert.network.down.fill_ternary_(0)
            expert.to(device)
        if prototype is None:
            prototype = torch.randn(self.config.d_model, device=device)
        prototype = prototype.detach().reshape(-1).to(device=device, dtype=torch.float32)
        if prototype.numel() != self.config.d_model or not bool(torch.isfinite(prototype).all()):
            raise ValueError("expert prototype must be a finite decoder-width vector")
        # A sparse signed route approximates the supplied novel activation.
        # The packed projection learns directly from downstream routing loss.
        threshold = prototype.abs().mean() * 0.5
        levels = torch.where(
            prototype.abs() >= threshold,
            prototype.sign(),
            torch.zeros_like(prototype),
        ).to(torch.int8)
        route_scope = (nullcontext() if self.native_core_pager is None else self.native_core_pager.construction(
            from_checkpoint=bool(self.embedding._native_loading_checkpoint)
        ))
        with route_scope:
            route = PackedAdaptiveBitLinear(
                self.config.d_model,
                1,
                scale=math.sqrt(3.0 / (2.0 * self.config.d_model)),
            ).to(device)
        if not route._native_loading_checkpoint:
            route.set_ternary_weight_(levels.unsqueeze(0))
        self.experts.append(expert)
        self.expert_prototypes.append(route)
        if self.native_core_pager is not None:
            self.native_core_pager.bind_names((("decoder.", self),))
        return len(self.experts) - 1

    def _apply_experts(
        self,
        hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        pooled_hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        from .mini_nap_recycling import mini_nap_available_indices
        available_experts = mini_nap_available_indices(self)
        if not available_experts:
            self.last_expert_activation = {
                "policy": EXPERT_ACTIVATION_POLICY, "totalExperts": 0,
                "scheduledExperts": 0, "skippedExperts": 0,
                "mode": "no-experts", "fixedTopK": None, "regionsRemoved": False,
            }
            return hidden, None
        pager = self._working_pager()
        if pager is not None:
            pager.admit_compute(
                65536 + len(self.experts) * 1024 + int(hidden.shape[0]) * len(self.experts) * 32,
                "overlapping expert route and support metadata", device=hidden.device,
            )
        if pooled_hidden is None:
            if attention_mask is None:
                pooled_hidden = hidden.mean(dim=1)
            else:
                weights = attention_mask.to(
                    device=hidden.device,
                    dtype=hidden.dtype,
                ).unsqueeze(-1)
                pooled_hidden = (hidden * weights).sum(dim=1) / weights.sum(
                    dim=1
                ).clamp_min(1.0)
        pooled = F.normalize(pooled_hidden, dim=-1)
        routing_logits = _packed_router_logits(tuple(self.expert_prototypes[index] for index in available_experts), pooled)
        available_routing = overlapping_expert_gates(routing_logits)
        nap_sampling = _ADDITIONAL_EXPERT_SAMPLING.get()
        if nap_sampling is not None:
            available_routing = nap_sampling.apply(self, available_routing)
        learning = torch.is_grad_enabled()
        selected_indices, activation_mask = expert_activation_selection(available_routing, gradient_enabled=learning,
            check_cancelled=pager.check_cancelled if pager is not None and not learning else None)
        active_indices = tuple(available_experts[index] for index in selected_indices)
        if len(available_experts) == len(self.experts):
            routing = available_routing
        else:
            routing = available_routing.new_zeros((available_routing.shape[0], len(self.experts)))
            routing[:, list(available_experts)] = available_routing
            activation_mask = (activation_mask, available_experts)
        self.last_expert_activation = {
            "policy": EXPERT_ACTIVATION_POLICY, "totalExperts": len(self.experts),
            "scheduledExperts": len(active_indices), "skippedExperts": len(self.experts) - len(active_indices),
            "mode": "dense-surrogate-learning" if learning else "sparse-batch-union",
            "fixedTopK": None, "regionsRemoved": False,
        }
        if not active_indices:
            return hidden, routing
        # Expert count is resource-governed, not a tensor-axis RAM multiplier.
        # Saved-activity hooks handle training intermediates; inference keeps
        # one residual at a time instead of stacking E complete token windows.
        from .parallel_experts import expert_residual
        admitted = expert_residual(self, hidden, routing, TernaryExpert,
            active_indices=active_indices, activation_mask=activation_mask)
        if admitted is not None:
            return hidden + admitted, routing
        mixed = torch.zeros_like(hidden)
        for index in active_indices:
            if pager is not None:
                pager.check_cancelled()
            mixed = mixed + self.experts[index](hidden) * routing[:, index, None, None]
        return hidden + mixed, routing

    @torch.no_grad()
    def grow_depth(self, add_layers: int) -> List[int]:
        """Append learnable zero-residual blocks without changing old heads."""
        from .basic_native_factory import basic_domain_for_module
        if basic_domain_for_module(self) is not None:
            from .basic_brain_growth import grow_basic_depth
            return grow_basic_depth(self, add_layers)
        if hasattr(self, "_ultra_native_owner_registry"):
            from .ultra_native_growth import grow_ultra_depth
            return grow_ultra_depth(self, add_layers)
        if isinstance(add_layers, bool) or not isinstance(add_layers, int) or add_layers < 1:
            raise ValueError("depth additions must be a positive integer")
        device = self.embedding._native_compute_device if self.native_core_pager is not None else self.embedding.packed_forward_weight().device
        scope = self.native_core_pager.construction(from_checkpoint=False) if self.native_core_pager is not None else nullcontext()
        pending = []
        with scope:
            for _ in range(add_layers):
                block = DecoderBlock(self.config).to(device)
                # QKV/up pathways have real initial activity. Only their
                # outward residual maps are zero, so future gradients can
                # activate new capacity rather than creating a dead branch.
                block.attention.output.fill_ternary_(0)
                block.feed_forward.down.fill_ternary_(0)
                pending.append(block)
        first = len(self.blocks)
        self.blocks.extend(pending)
        if self.native_core_pager is not None:
            self.native_core_pager.bind_names((("decoder.", self),))
        return list(range(first, first + add_layers))

    def configure_working_attention(self, pager: WorkingAttentionPager) -> None:
        """Attach the shared operational activity budget, not learned state."""
        self.working_attention_pager = pager
        if "standard_regional" in self._modules:
            from .standard_native_factory import bind_standard_working_pager
            bind_standard_working_pager(self, pager)
        # Recurrent slots remain intact; only the concurrently active slot
        # chunk follows the compute reservation. No learned slots are removed.
        max_slots = max(1, pager.device_tile_budget_bytes // max(1, 64 * self.config.d_model))
        self.global_workspace.query_chunk_slots = min(
            int(self.global_workspace.query_chunk_slots), int(self.global_workspace.slots), max_slots
        )

    def working_attention_status(self) -> Dict[str, Any]:
        pager = getattr(self, "working_attention_pager", None)
        return pager.status() if pager is not None else {
            "mode": "unpaged-bounded-score-reference",
            "contextPagedToStorage": False,
            "exactCausalAttention": True,
        }

    def _working_pager(self) -> Optional[WorkingAttentionPager]:
        return getattr(self, "working_attention_pager", None) or current_working_attention_pager()

    def maximum_forward_tokens(self, batch: int = 1, element_bytes: int = 4) -> int:
        """Window admitting full logits/hidden and their first-order gradients.

        This is an operational training/full-output bound. Generation does
        not allocate these complete-prefix outputs and streams larger windows.
        """
        pager = self._working_pager()
        if pager is None:
            return int(self.config.max_seq_len)
        per_token = self._forward_window_bytes(batch, 1, element_bytes)
        return min(int(self.config.max_seq_len), pager.device_tile_budget_bytes // max(1, per_token))

    def _forward_window_bytes(self, batch: int, tokens: int, element_bytes: int = 4) -> int:
        workspace_slots = max(1, min(int(self.global_workspace.query_chunk_slots), int(self.global_workspace.slots)))
        return int(tokens) * int(batch) * max(4, int(element_bytes)) * (
            32 * int(self.config.d_model)
            + 8 * int(self.config.d_ff)
            + 2 * int(self.config.vocab_size)
            + 8 * workspace_slots * int(self.config.d_model)
        )

    def _prefill_block_bytes(self, batch: int, tokens: int) -> int:
        return int(tokens) * int(batch) * 4 * (
            32 * int(self.config.d_model)
            + 8 * int(self.config.d_ff)
            + 8 * max(1, min(int(self.global_workspace.query_chunk_slots), int(self.global_workspace.slots))) * int(self.config.d_model)
        )

    def _prefill_block_tokens(self, batch: int) -> int:
        pager = self._working_pager()
        preferred = min(
            (max(1, int(block.attention.query_chunk_tokens)) for block in self.blocks),
            default=256,
        )
        if pager is None:
            return preferred
        per_token = self._prefill_block_bytes(batch, 1)
        maximum = pager.device_tile_budget_bytes // max(1, per_token)
        if maximum < 1:
            pager._pause("one prefill token exceeds live activity headroom", requiredComputeBytes=per_token)
        return min(preferred, maximum)

    @measured_full_forward
    @_ultra_decoder_read
    def forward(
        self,
        input_ids: torch.Tensor,
        memory_bias: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_global_workspace: Optional[bool] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        pager = self._working_pager()
        if pager is None:
            return self._forward_bounded(input_ids, memory_bias, labels, use_global_workspace, attention_mask)
        with pager.activate():
            if input_ids.ndim != 2:
                raise ValueError("input_ids must have shape [batch, sequence]")
            maximum = self.maximum_forward_tokens(input_ids.shape[0])
            if input_ids.shape[1] > maximum:
                pager._pause(
                    "full-output forward exceeds its supported bounded window; input was not truncated",
                    requestedTokens=int(input_ids.shape[1]),
                    maximumForwardTokens=maximum,
                    streamedGenerationAvailable=True,
                )
            pager.admit_compute(
                self._forward_window_bytes(input_ids.shape[0], input_ids.shape[1]),
                "full-output forward", device=input_ids.device,
            )
            hooks = pager.saved_activation_hooks() if torch.is_grad_enabled() else nullcontext()
            with hooks:
                if (use_global_workspace is True and labels is None and attention_mask is None
                        and not torch.is_grad_enabled() and acceleration_enabled()
                        and self.__dict__.get("_mini_native_metal_route") is True):
                    from .mini_solo_metal_acceleration import _SOLO_FORWARD

                    route = _SOLO_FORWARD.get()
                    if route is not None:
                        return route(self, input_ids, memory_bias,
                            lambda: self._forward_bounded(input_ids, memory_bias, None, True, None))
                return self._forward_bounded(input_ids, memory_bias, labels, use_global_workspace, attention_mask)

    def _forward_bounded(
        self,
        input_ids: torch.Tensor,
        memory_bias: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_global_workspace: Optional[bool] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        loop_policy = decoder_layer_loop_policy(self, current_layer_loop_policy())
        from .basic_generation import basic_generation_forward_entry
        basic_native = basic_generation_forward_entry(self)
        standard_regional = None
        if "standard_regional" in self._modules:
            from .standard_regional import standard_regional_for
            standard_regional = standard_regional_for(self)
        if loop_policy is not None and (self.training or torch.is_grad_enabled()):
            raise RuntimeError("middle-layer looping is inference-only")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError(
                    "attention_mask must match input_ids [batch, sequence]"
                )
            attention_mask = attention_mask.to(
                device=input_ids.device,
                dtype=torch.bool,
            )
            if bool(
                (
                    attention_mask[:, 1:]
                    & ~attention_mask[:, :-1]
                ).any()
            ):
                raise ValueError("attention_mask must describe right padding")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("forward input exceeds context capacity; input was not truncated")
        if input_ids.shape[1] < 1:
            raise ValueError("forward input must contain at least one token")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("labels must match the complete input window")
        if attention_mask is not None and not bool(
            attention_mask.any(dim=1).all()
        ):
            raise ValueError("attention_mask needs one token per row")

        embedded = self.embedding(input_ids)
        if basic_native:
            from .basic_request_adaptation import capture_embeddings
            capture_embeddings(self, input_ids, embedded)
        hidden = embedded
        ultra_cortical = hasattr(self, "_ultra_cortical_region")
        ultra_feedback = torch.zeros_like(hidden) if ultra_cortical else None
        workspace_latents = None
        # The default language path and token generation both use the same
        # loss-trained, prefix-causal workspace. An explicit True additionally
        # exposes whole-input latents to complete-input callers, but never
        # injects future tokens into the autoregressive logits.
        if use_global_workspace is not False:
            workspace_summary = self.global_workspace.causal_summaries(
                hidden, attention_mask=attention_mask
            )
            hidden = hidden + self.workspace_strength() * (
                workspace_summary
            )
            if ultra_cortical:
                ultra_feedback = ultra_feedback + self.workspace_strength() * workspace_summary
        if use_global_workspace is True:
            workspace_latents, _ = self.global_workspace(
                embedded, attention_mask=attention_mask
            )
        if memory_bias is not None:
            if memory_bias.ndim == 1:
                memory_bias = memory_bias.unsqueeze(0)
            projected = self.memory_projection(memory_bias).unsqueeze(1)
            hidden = hidden + self.memory_strength() * projected
            if ultra_cortical:
                ultra_feedback = ultra_feedback + self.memory_strength() * projected

        # Only the explicitly declared new-Standard owner consumes this
        # prefix-causal input/workspace/memory context. Old format2 decoders
        # have no such module and retain their exact existing computation.
        standard_context = hidden if standard_regional is not None else None

        if loop_policy is not None:
            def apply_depth(value, index, slots):
                value, layer = self.blocks[index].forward_cached(value, slots.get(0, index))
                slots.set(0, index, layer)
                return value
            hidden = run_full_layer_stack(self, hidden, depth=len(self.blocks), group_depths=[len(self.blocks)],
                apply_depth=apply_depth, policy=loop_policy, pager=self._working_pager())
        else:
            for block in self.blocks:
                if self.training and self.config.gradient_checkpointing and not basic_native:
                    working_pager = self._working_pager()
                    # Backward recomputation runs after forward's ContextVar scope
                    # has exited. Restore the exact pager for both passes: otherwise
                    # attention changes from paged saved state to ordinary tensors,
                    # breaking checkpoint metadata and memory admission.
                    contexts = (lambda pager=working_pager: (pager.activate(), pager.activate())) \
                        if working_pager is not None else (lambda: (nullcontext(), nullcontext()))
                    from .training_randomness import training_wave_active
                    hidden = checkpoint(
                        block,
                        hidden,
                        use_reentrant=False,
                        # This declared block has no stochastic forward layer.
                        # Whole learner waves use explicit home generators; the
                        # checkpoint must not temporarily reset process RNG there.
                        preserve_rng_state=not training_wave_active(),
                        context_fn=contexts,
                    )
                else:
                    hidden = block(hidden)
        if standard_regional is not None:
            from .standard_regional import causal_standard_experts
            hidden, routing = causal_standard_experts(self, hidden, attention_mask=attention_mask)
            hidden = standard_regional(hidden, context=standard_context, attention_mask=attention_mask)
        elif ultra_cortical:
            from .ultra_native_cortical_runtime import causal_experts, cortical_hidden
            hidden, routing = causal_experts(self, hidden, attention_mask=attention_mask)
            hidden = cortical_hidden(self, hidden, attention_mask=attention_mask, feedback=ultra_feedback)
        else:
            hidden, routing = self._apply_experts(
                hidden,
                attention_mask=attention_mask,
            )
        hidden = self.final_norm(hidden)
        logits = self.language_head(hidden)
        action_logits = self.action_policy(hidden)
        output: Dict[str, torch.Tensor] = {
            "logits": logits,
            "hidden": hidden,
            "action_logits": action_logits,
        }
        if workspace_latents is not None:
            output["workspace"] = workspace_latents
        if routing is not None:
            output["expert_routing"] = routing
        if labels is not None:
            if labels.shape[1] < 2:
                raise ValueError("labels need at least two tokens")
            loss = F.cross_entropy(
                logits[:, :-1].contiguous().view(-1, logits.shape[-1]),
                labels[:, 1:].contiguous().view(-1),
                ignore_index=0,
            )
            if basic_native and torch.is_grad_enabled():
                # These are real returned native branches, not new losses.
                # A zero scalar adjoint also closes their actual bindings
                # when a language-only caller consumes just output['loss'].
                for auxiliary in (action_logits, workspace_latents):
                    if auxiliary is not None:
                        zero = auxiliary[(0,) * auxiliary.ndim] if auxiliary.numel() else auxiliary.sum()
                        loss = loss + zero * 0.0
            output["loss"] = loss
        return output

    def encode_whole(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return the complete-input workspace summary without decoding."""

        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] < 1 or input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("whole-input encoding exceeds context capacity or is empty; input was not truncated")
        pager = self._working_pager()
        if pager is None:
            return self.global_workspace.summarize(self.embedding(input_ids))
        with pager.activate():
            if torch.is_grad_enabled():
                maximum = self.maximum_forward_tokens(input_ids.shape[0])
                if input_ids.shape[1] > maximum:
                    pager._pause("whole-input training encoding requires a bounded window", maximumForwardTokens=maximum)
                pager.admit_compute(
                    self._forward_window_bytes(input_ids.shape[0], input_ids.shape[1]),
                    "whole-input training encoding", device=input_ids.device,
                )
                with pager.saved_activation_hooks():
                    return self.global_workspace.summarize(self.embedding(input_ids))
            # Project complete-input K/V once in bounded input blocks. Every
            # workspace recurrent iteration then streams all exact key tiles.
            block_tokens = self._prefill_block_tokens(input_ids.shape[0])
            keys: Optional[PagedTensorSequence] = None
            values: Optional[PagedTensorSequence] = None
            operation_error = None
            try:
                for start in range(0, input_ids.shape[1], block_tokens):
                    pager.admit_compute(
                        self._prefill_block_bytes(input_ids.shape[0], min(block_tokens, input_ids.shape[1] - start)),
                        "whole-input encoding prefill block", device=input_ids.device,
                    )
                    embedded = self.embedding(input_ids[:, start:start + block_tokens])
                    key = self.global_workspace.key(embedded).unsqueeze(1)
                    value = self.global_workspace.value(embedded).unsqueeze(1)
                    if keys is None:
                        if getattr(pager, "retained_kv_spill_only", False) is True:
                            # These are workspace projections, not the causal
                            # decoder cache the primary disk review covers.
                            keys = pager.sequence(key, _retained_context=False)
                            values = pager.sequence(value, _retained_context=False)
                        else:
                            keys = pager.sequence(key)
                            values = pager.sequence(value)
                    else:
                        keys.append(key)
                        values.append(value)
                    pager.note_prefill(embedded.shape[1])
                summary: Optional[torch.Tensor] = None
                for start in range(0, self.global_workspace.slots, self.global_workspace.query_chunk_slots):
                    latent = self.global_workspace._latent_rows(
                        start, min(self.global_workspace.slots, start + self.global_workspace.query_chunk_slots)
                    ).unsqueeze(0).expand(input_ids.shape[0], -1, -1)
                    for _ in range(self.global_workspace.iterations):
                        query = self.global_workspace.query(self.global_workspace.norm(latent)).unsqueeze(1)
                        attended = exact_causal_attention(
                            query, keys, values, causal=False,
                            query_chunk_tokens=self.global_workspace.query_chunk_slots,
                            key_chunk_tokens=pager.page_tokens,
                        ).squeeze(1)
                        latent = latent + self.global_workspace.update(attended)
                    contribution = self.global_workspace.broadcast(self.global_workspace.norm(latent)).sum(dim=1)
                    summary = contribution if summary is None else summary + contribution
                if summary is None:
                    raise RuntimeError("global workspace has no latent slots")
                return summary / float(self.global_workspace.slots)
            except BaseException as error:
                operation_error = error
                raise
            finally:
                retire_activity_siblings((keys, values), operation_error=operation_error)

    def _generation_signature(
        self, memory_bias: Optional[torch.Tensor], *, learned_only: bool = False
    ) -> Optional[Tuple[Any, ...]]:
        """Invalidate local inference state after learning or cue replacement."""

        from .basic_generation import basic_generation_signature
        basic_signature = basic_generation_signature(self)
        memory_signature = None
        if memory_bias is not None:
            try:
                # Connected regions create equivalent split views each step.
                # Their Python object identity is not a cue mutation. The
                # invocation retains the cue storage; actual replacements
                # also explicitly retire old caches in the sampling loop.
                memory_signature = (memory_bias.untyped_storage().data_ptr(), int(memory_bias._version),
                    int(memory_bias.storage_offset()), tuple(memory_bias.shape), tuple(memory_bias.stride()),
                    memory_bias.device, memory_bias.dtype)
            except RuntimeError:
                # Inference-mode tensors have no mutation counter. Preserve
                # mutable-cue semantics by using full forwards for this call.
                return None
        parameters = tuple(
            (id(value), int(value._version), value.device, value.dtype)
            for value in self.parameters()
        )
        rotary = tuple(
            (
                id(block.attention.rotary.inverse_frequency),
                int(block.attention.rotary.inverse_frequency._version),
            )
            for block in self.blocks
        )
        native_pager = getattr(self, "native_core_pager", None)
        from .packed_connections import (canonical_contact_sort_cache, _CANONICAL_CONTACT_SORT_CACHE,
            _CANONICAL_CONTACT_SORT_CODE)
        canonical_sort_guard = (canonical_contact_sort_cache is _CANONICAL_CONTACT_SORT_CACHE
            and canonical_contact_sort_cache.__code__ is _CANONICAL_CONTACT_SORT_CODE)
        packed_signature = basic_signature if basic_signature is not None else (
            (id(native_pager), int(native_pager.learning_revision if learned_only else native_pager.mutation_revision))
            if native_pager is not None
            else tuple(
                (name, id(value), int(value._version))
                for name, value in self.named_buffers()
                if not (canonical_sort_guard and name.endswith("._sort_order")
                    and canonical_contact_sort_cache(self.get_submodule(name.rpartition(".")[0]), "_sort_order"))
                if (not learned_only or name.rsplit(".", 1)[-1] not in self.get_submodule(name.rpartition(".")[0])._non_persistent_buffers_set)
                and any(part in name for part in (
                    "_packed_forward_weight", "_packed_forward_bias", "_packed_forward_scale",
                    "_packed_bias", "_row_stability", "_bias_row_stability",
                    "_connection_state", "_bias_connection_state",
                    "parallel_connections",
                ))
            )
        )
        working_pager = self._working_pager()
        working_signature = None if working_pager is None else (
            id(working_pager), working_pager.resident_budget_bytes,
            working_pager.scratch_budget_bytes, working_pager.device_tile_budget_bytes,
            working_pager.page_tokens,
            tuple(tuple(pool.get(key) for key in ("deviceId", "executionDevice", "memoryGroupId", "budgetBytes", "pageBytes",
                        "partitionMode", "minimumPackedOwnerBytes", "controlReserveBytes", "transferReserveBytes"))
                  for pool in getattr(working_pager, "_retained_context_pools", ())),
        )
        signature = (
            EXPERT_ACTIVATION_POLICY,
            tuple((index, id(value), int(value._version), tuple(value.tolist()))
                for index, expert in enumerate(self.experts)
                if (value := expert._buffers.get("_mini_nap_slot")) is not None),
            tuple((id(expert), id(route)) for expert, route in zip(self.experts, self.expert_prototypes)),
            parameters,
            packed_signature,
            rotary,
            working_signature,
            tuple((int(block.attention.query_chunk_tokens), int(block.attention.key_chunk_tokens)) for block in self.blocks),
            memory_signature,
            int(self.config.max_seq_len),
            int(self.global_workspace.slots),
            int(self.global_workspace.query_chunk_slots),
            # A manual placement epoch is operational cache identity, never
            # learned state. Activation/deactivation itself refuses live caches.
            getattr(self.native_core_pager, "regional_execution_epoch", None),
        )
        if hasattr(self, "_ultra_native_owner_registry"):
            # Only the explicit fresh Ultra factory installs this registry.
            # Its packed byte generations are not legacy Tensor buffers, so
            # their learning/restore epochs must retire cached activations too.
            # Ordinary tiers keep the exact existing signature representation.
            from .ultra_native_runtime import ultra_generation_signature
            signature = ("ultra-native-generation-v1", ultra_generation_signature(self), signature)
        if "standard_regional" in self._modules:
            from .standard_regional import standard_regional_for
            signature = ("standard-regional-generation-v1", standard_regional_for(self).generation_signature(), signature)
        policy = decoder_layer_loop_policy(self, current_layer_loop_policy())
        return signature if policy is None else ("middle-layer-loop-v1", layer_loop_identity(), signature)

    @capture_decoder_prefill
    def _generation_step(
        self,
        window: torch.Tensor,
        memory_bias: Optional[torch.Tensor],
        cache: Optional[_DecoderInferenceCache],
    ) -> Tuple[torch.Tensor, Optional[_DecoderInferenceCache]]:
        if hasattr(self, "_ultra_native_cortical_registry"):
            from .ultra_native_cortical_runtime import generation_trial
            with generation_trial(self, window, cache) as trial:
                pager = self._working_pager()
                with pager.activate() if pager is not None else nullcontext():
                    logits, result_cache = self._generation_step_bounded(window, memory_bias, cache)
                trial.attach(self.last_generation_neural_state, result_cache)
                return logits, result_cache
        pager = self._working_pager()
        from .basic_ttt_memory import read_logits
        from .basic_request_adaptation import read_logits as read_request_logits
        with pager.activate() if pager is not None else nullcontext():
            logits, result_cache = self._generation_step_bounded(window, memory_bias, cache)
            logits = _basic_shared_logits(self, None, logits)
            return read_request_logits(self, window, read_logits(self, window, logits)), result_cache

    def _isolated_generation_logits(self, window, memory_bias):
        """No-cache reference, optionally using one exact checked Auto lease.

        The default/reference body is unchanged. A measured prefill may replace
        it only for the exact tested input/cue/state and returns home-device
        logits/state with no retained KV. Cached continuation never calls it.
        """
        if "standard_regional" in self._modules:
            from .standard_regional_generation import generation_step
            logits, cache = generation_step(self, window, memory_bias, None)
            try: return logits, self.last_generation_neural_state
            finally: cache.close()
        if hasattr(self, "_ultra_native_cortical_registry"):
            from .ultra_native_cortical_runtime import generation_trial
            with generation_trial(self, window) as trial:
                output = self.forward(window, memory_bias=memory_bias)
                state = output["hidden"][:, -1].detach().clone()
                trial.attach(state, None)
                return output["logits"][:, -1], state
        def reference():
            output = self.forward(window, memory_bias=memory_bias)
            return output["logits"][:, -1], output["hidden"][:, -1].detach().clone()
        from .basic_ttt_memory import read_logits
        from .basic_request_adaptation import read_logits as read_request_logits
        logits, state = measured_isolated_prefill(self, window, memory_bias, reference)
        logits = _basic_shared_logits(self, state, logits)
        return read_request_logits(self, window, read_logits(self, window, logits)), state

    def _generation_step_bounded(
        self,
        window: torch.Tensor,
        memory_bias: Optional[torch.Tensor],
        cache: Optional[_DecoderInferenceCache],
    ) -> Tuple[torch.Tensor, Optional[_DecoderInferenceCache]]:
        """Return next-token logits with an invocation-local eval-only cache.

        Earlier block states are prefix-causal. Growable experts are applied
        after the blocks and route using the complete prefix, so their route
        must be recomputed from the cached pre-expert hidden sum each step.
        This private cache belongs to ``generate``'s append-only loop. A
        separately owned request-local Basic wave may fork an exactly matched
        pure prefix; it never reuses an unrelated session or chosen answer.

        Evicting a token changes the workspace summary of *every* retained
        token, in addition to rebasing RoPE positions. Dropping one KV entry
        would therefore be wrong: a shifted full window is always prefetched
        again. Model/cue mutations likewise require a fresh prefill.
        """

        if "standard_regional" in self._modules:
            from .standard_regional_generation import generation_step
            return generation_step(self, window, memory_bias, cache)
        if torch.is_grad_enabled():
            raise RuntimeError("decoder inference cache requires no_grad")
        if (
            self.training
            or self.global_workspace.training
            or any(block.attention.training for block in self.blocks)
        ):
            output = self.forward(window, memory_bias=memory_bias)
            self.last_generation_neural_state = output["hidden"][:, -1].detach().clone()
            return output["logits"][:, -1], None
        signature = self._generation_signature(memory_bias)
        if signature is None:
            output = self.forward(window, memory_bias=memory_bias)
            self.last_generation_neural_state = output["hidden"][:, -1].detach().clone()
            return output["logits"][:, -1], None
        if window.ndim != 2 or window.shape[1] < 1:
            raise ValueError("generation input must be a non-empty [batch, sequence]")
        if window.shape[1] > self.config.max_seq_len:
            raise ValueError("generation step exceeds context capacity; input was not truncated")
        length = int(window.shape[1])
        if (
            cache is not None
            and (
                cache.signature != signature
                or cache.length + 1 != length
                or cache.hidden_sum.shape[0] != window.shape[0]
            )
        ):
            cache.close()
            cache = None
        ultra_cortical = hasattr(self, "_ultra_cortical_region")
        fresh_prefix = cache is None
        accelerate_prefix = fresh_prefix and acceleration_enabled()
        features = begin_feature_prefill(self, window, memory_bias, signature, "ultra") if accelerate_prefix and ultra_cortical else None
        reused_features = features is not None and features.reused
        reused_prefix = (features.cache if reused_features else restore_exact_prefill(self, window, memory_bias, signature)
            if accelerate_prefix and not ultra_cortical else None)
        source_cache = reused_prefix if reused_prefix is not None else cache
        workspace_cache = [] if source_cache is None else source_cache.workspace
        attention_cache = [] if source_cache is None else source_cache.attention
        memory_hidden = None if source_cache is None else source_cache.memory_hidden
        if features is not None: features.pure_begin()
        if source_cache is None and memory_bias is not None:
            cue = memory_bias.unsqueeze(0) if memory_bias.ndim == 1 else memory_bias
            memory_hidden = self.memory_strength() * self.memory_projection(cue).unsqueeze(1)
        hidden_sum = None if source_cache is None or reused_features else source_cache.hidden_sum
        first = source_cache is None
        start = reused_prefix.length if reused_prefix is not None else 0 if first else length - 1
        if reused_prefix is not None and not reused_features:
            # Private checkpoints hold the last PRE-expert feature, not a
            # normalized result, language logits, token or regional trial.
            hidden = reused_prefix.neural_state
        block_tokens = self._prefill_block_tokens(window.shape[0])
        pager = self._working_pager()
        loop_policy = decoder_layer_loop_policy(self, current_layer_loop_policy())
        if loop_policy is not None:
            block_tokens = 1
            if first: attention_cache = [None] * len(self.blocks)
        if features is not None: features.pure_end()
        replay_rows = iter(features.replay()) if reused_features else None
        def prefill_positions():
            if reused_features:
                yield from (row[0] for row in features.materialized.rows)
                yield from range(features.prefix_length, length, block_tokens)
            else: yield from range(start, length, block_tokens)
        positions = prefill_positions()
        # Ordinary prefill retains a token block, running sum and pageable
        # sufficient statistics. The optional separately admitted feature bank
        # owns chunked copies, never a contiguous full-hidden master, logits,
        # learned-weight mirror or complete accelerator key tensor.
        try:
            for position in positions:
                replayed_chunk = replay_rows is not None and position < features.prefix_length
                if replayed_chunk:
                    _position, _count, (hidden, _context, ultra_feedback) = next(replay_rows)
                else:
                    if reused_features: features.start_tail()
                    if features is not None: features.pure_begin()
                    if pager is not None:
                        pager.admit_compute(
                            self._prefill_block_bytes(window.shape[0], min(block_tokens, length - position)),
                            "streamed prefill token block", device=window.device,
                        )
                    hidden = self.embedding(window[:, position:position + block_tokens])
                    if first:
                        summary = self.global_workspace.causal_summaries(hidden, _inference_cache=workspace_cache)
                    else:
                        summary = self.global_workspace.causal_step(hidden, workspace_cache)
                    hidden = hidden + self.workspace_strength() * summary
                    ultra_feedback = self.workspace_strength() * summary if ultra_cortical else None
                    if memory_hidden is not None:
                        hidden = hidden + memory_hidden
                        if ultra_cortical:
                            ultra_feedback = ultra_feedback + memory_hidden
                    if loop_policy is not None:
                        def apply_depth(value, index, slots):
                            value, layer = self.blocks[index].forward_cached(value, slots.get(0, index))
                            slots.set(0, index, layer)
                            return value
                        hidden = run_cached_layer_stack(self, hidden, depth=len(self.blocks), groups=[attention_cache],
                            apply_depth=apply_depth, policy=loop_policy, pager=pager)
                    else:
                        for index, block in enumerate(self.blocks):
                            layer = None if first else attention_cache[index]
                            hidden, layer = block.forward_cached(hidden, layer)
                            if first:
                                attention_cache.append(layer)
                            else:
                                attention_cache[index] = layer
                if features is not None and not replayed_chunk: features.pure_end()
                previous_sum = hidden_sum
                contribution = hidden.sum(dim=1)
                hidden_sum = contribution if hidden_sum is None else hidden_sum + contribution
                if features is not None and not replayed_chunk:
                    features.capture(position, hidden, feedback=ultra_feedback)
                    features.checkpoint(position + hidden.shape[1], workspace_cache, attention_cache, hidden_sum, memory_hidden)
                if accelerate_prefix and not ultra_cortical:
                    from .exact_prefix_reuse import remember_intermediate_prefill
                    remember_intermediate_prefill(self, window, memory_bias, signature, workspace_cache,
                        attention_cache, hidden_sum, memory_hidden, hidden, position + hidden.shape[1])
                if ultra_cortical:
                    from .ultra_native_cortical_runtime import causal_experts, cortical_hidden
                    value, _ = causal_experts(self, hidden, previous_sum=previous_sum, previous_count=position)
                    ultra_hidden = cortical_hidden(self, value, feedback=ultra_feedback, position=position)
                first = False
                if pager is not None and not replayed_chunk:
                    pager.note_prefill(hidden.shape[1])
            if features is not None: features.finish(workspace_cache, attention_cache, hidden_sum, memory_hidden)
            if accelerate_prefix and not ultra_cortical:
                remember_exact_prefill(self, window, memory_bias, signature, workspace_cache,
                    attention_cache, hidden_sum, memory_hidden, hidden)
            pooled_hidden = hidden_sum / float(length)
            if ultra_cortical:
                hidden = ultra_hidden[:, -1:]
            else:
                hidden, _ = self._apply_experts(
                    hidden[:, -1:], pooled_hidden=pooled_hidden
                )
            normalized = self.final_norm(hidden)
            neural_state = normalized[:, -1].detach().clone()
            self.last_generation_neural_state = neural_state
            logits = self.language_head(normalized)[:, -1]
            result_cache = _DecoderInferenceCache(
                length, signature, workspace_cache, attention_cache, hidden_sum, memory_hidden, neural_state)
            if features is not None: features.deliver_cache()
        except BaseException as error:
            # A restored feature attempt owns the exact same cache until
            # delivery; do not close its children through two owners.
            if reused_features and features.cache is source_cache and not features._cache_delivered:
                owners = (features,)
            else:
                owners = (*workspace_cache, *attention_cache, features)
            retire_activity_siblings(owners, operation_error=error)
            raise
        if features is not None:
            try:
                features.close()
            except BaseException as error:
                # The caller cannot acquire the result if feature cleanup
                # interrupts delivery. Retire the already transferred cache.
                retire_activity_siblings((result_cache,), operation_error=error)
                raise
        return logits, result_cache

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        memory_bias: Optional[torch.Tensor] = None,
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.9,
        top_k: int = 40,
        noise: float = 0.0,
        seed: int = 0,
        printable_only: bool = True,
        token_callback: Optional[Callable[[torch.Tensor, int, float], None]] = None,
        cancelled: Optional[Callable[[], bool]] = None,
        *,
        use_cache: bool = True,
        activity_callback: Optional[Callable[[torch.Tensor, int, float], Any]] = None,
        steer_check: Optional[Callable[[], bool]] = None,
        conditioning_callback: Optional[Callable[[Optional[torch.Tensor], int], Any]] = None,
        suspension_check: Optional[Callable[[], bool]] = None,
        resume_cursor: Any = None,
        allow_cached_execution: bool = False,
        cached_cancelled: Optional[Callable[[], bool]] = None,
        layer_loop=None,
        _ultra_working_source=None,
        _idle_presentation_owner=None,
        _standard_best_pick_binding=None,
        _mini_selected_replay_append=None,
    ) -> Tuple[torch.Tensor, List[float]]:
        selected_append = None
        if _mini_selected_replay_append is not None:
            from .mini_solo_metal_acceleration import _SelectedReplayAppend

            if (type(_mini_selected_replay_append) is not _SelectedReplayAppend or not use_cache
                    or layer_loop is not None or resume_cursor is not None):
                raise ValueError("Mini append requires a fresh, ordinary selected replay cache")
            if allow_cached_execution and acceleration_enabled():
                selected_append = _mini_selected_replay_append.claim(self, input_ids, memory_bias)
        if _standard_best_pick_binding is not None:
            from .standard_regional_generation import StandardBestPickBinding
            from .standard_connected_runtime import ConnectedStandardBestPickBinding, connected_standard_routes
            if "standard_regional" in self._modules:
                if type(_standard_best_pick_binding) is not StandardBestPickBinding: raise ValueError("generation cannot infer a Standard Best Pick scope")
            elif not connected_standard_routes(self) or type(_standard_best_pick_binding) is not ConnectedStandardBestPickBinding:
                raise ValueError("generation cannot infer a connected Standard Best Pick scope")
            _standard_best_pick_binding.require(self)
        if _ultra_working_source is not None:
            from .ultra_working_continuation import UltraWorkingSource
            if (not hasattr(self, "_ultra_native_cortical_registry") or type(_ultra_working_source) is not UltraWorkingSource
                    or _ultra_working_source.owner.root() is not self):
                raise ValueError("generation cannot substitute another native working-source owner")
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("generation input must be a non-empty [batch, sequence]")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("generation prompt exceeds context capacity; input was not truncated")
        self.last_generation_cache_mode = "not-started"
        self.last_generation_stop_reason = "not-started"
        pager = self._working_pager()
        owner: List[Optional[_DecoderInferenceCache]] = [None]
        # Steer settles at the real pre-forward/pre-sample boundary below.
        # Treating it as a pager abort can unwind before an exact resumed
        # cursor is adopted, or discard an already-emitted live prefix.
        # Explicit hard cancellation retains its existing separate semantics.
        stop_requested = lambda: bool(cancelled is not None and cancelled())
        scope = pager.activate(stop_requested) if pager is not None else nullcontext()
        presentation_scope = nullcontext(None)
        if _idle_presentation_owner is not None:
            from .idle_speech import IdleSpeechSession
            if type(_idle_presentation_owner) is not IdleSpeechSession or _idle_presentation_owner.brain.decoder is not self:
                raise ValueError("generation presentation requires its actual idle session")
            presentation_scope = _idle_presentation_owner.presentation_scope(self)
        try:
            with scope, presentation_scope as presentation:
                return self._generate_scoped(
                    input_ids, memory_bias, max_new_tokens, temperature, top_k,
                    noise, seed, printable_only, token_callback, cancelled,
                    use_cache=use_cache, _cache_owner=owner,
                    activity_callback=activity_callback, steer_check=steer_check,
                    conditioning_callback=conditioning_callback,
                    suspension_check=suspension_check, resume_cursor=resume_cursor,
                    allow_cached_execution=allow_cached_execution, cached_cancelled=cached_cancelled,
                    layer_loop=layer_loop,
                    **({"_idle_presentation_boundary": presentation} if presentation is not None else {}),
                    **({"_ultra_working_source": _ultra_working_source} if _ultra_working_source is not None else {}),
                    **({"_standard_best_pick_binding": _standard_best_pick_binding} if _standard_best_pick_binding is not None else {}),
                    **({"_mini_selected_append": selected_append} if selected_append is not None else {}),
                )
        except WorkingAttentionCancelled:
            # Cancellation before any sample or prefill mutation.
            self.last_generation_stop_reason = "steered" if steer_check is not None and steer_check() else "cancelled"
            return input_ids, []
        except NativeGenerationSuspended:
            # The continuation owner, not this exhausted call, must persist
            # and then release the exact cache before unloading learned state.
            owner[0] = None
            raise
        finally:
            if owner[0] is not None:
                owner[0].close()

    @torch.no_grad()
    def _generate_scoped(
        self, *args, **kwargs,
    ) -> Tuple[torch.Tensor, List[float]]:
        """Consume the same cooperative token loop for ordinary generation."""
        iterator = self._generate_scoped_iter(*args, **kwargs)
        try:
            while True:
                try:
                    next(iterator)
                except StopIteration as stopped:
                    return stopped.value
        finally:
            iterator.close()

    @torch.no_grad()
    def _generate_scoped_iter(
        self, *args, **kwargs,
    ):
        from .generation_history import GenerationHistoryAdmission
        if "_history_admission" in kwargs:
            raise ValueError("generation history admission is invocation-owned")
        history = GenerationHistoryAdmission(self._working_pager())
        kwargs["_history_admission"] = history
        # A caller can narrow this authority, never opt back in while Off.
        allow_acceleration = (kwargs.get("allow_cached_execution") and acceleration_enabled()
            and not kwargs.get("_defer_forward") and kwargs.get("resume_cursor") is None)
        if not allow_acceleration:
            kwargs["allow_cached_execution"] = False
        if "standard_regional" in self._modules:
            from .standard_regional_generation import drive_generation
            binding = kwargs.pop("_standard_best_pick_binding", None)
            from .staged_readout_round import _MEASURED_LOOKUP, StandardLookupPricing
            from .reply_execution_planner import current_reply_planner
            staged_owner = None
            if allow_acceleration and (
                    type(vars(self).get(_MEASURED_LOOKUP)) is StandardLookupPricing
                    or current_reply_planner(self) is not None):
                staged_owner = [None]
                kwargs["_standard_staged_owner"] = staged_owner
            try: return (yield from drive_generation(self, self._generate_scoped_iter_impl(*args, **kwargs),
                binding=binding, resume_cursor=kwargs.get("resume_cursor"), _staged_owner=staged_owner))
            finally: history.close()
        from .standard_connected_runtime import connected_standard_routes
        if connected_standard_routes(self):
            from .standard_connected_runtime import drive_generation
            binding = kwargs.pop("_standard_best_pick_binding", None)
            try: return (yield from drive_generation(self, self._generate_scoped_iter_impl(*args, **kwargs),
                binding=binding, resume_cursor=kwargs.get("resume_cursor")))
            finally: history.close()
        portable = [None] if allow_acceleration else None
        if portable is not None:
            kwargs["_portable_lookahead_owner"] = portable

        def retire_portable():
            if portable is not None and portable[0] is not None:
                portable[0].close()
                portable[0] = None

        if not hasattr(self, "_ultra_native_cortical_registry"):
            try:
                return (yield from self._generate_scoped_iter_impl(*args, **kwargs))
            finally:
                try: retire_portable()
                finally: history.close()
        from .generation_invocation import GenerationInvocation, GenerationMetadataOwner, current_generation_invocation
        from .ultra_native_cortical_runtime import ACTIVITY_FIELD
        from .ultra_app_activity import native_module_activity_scope
        from .ultra_device_sampling import device_sampling_scope, close_device_samplers
        private_samplers = []
        source = kwargs.pop("_ultra_working_source", None)
        if source is not None:
            from .ultra_working_continuation import UltraWorkingSource
            if type(source) is not UltraWorkingSource or source.owner.root() is not self:
                raise ValueError("Ultra visible generation needs its exact owned working source")
        frame = current_generation_invocation()
        owned = frame is None
        if owned:
            frame = GenerationInvocation((name, owner) for name, owner in self.named_modules()
                if isinstance(owner, GenerationMetadataOwner))
        if source is not None:
            existing = getattr(frame, "ultra_working_source", None)
            if existing is not None and existing is not source:
                raise ValueError("Ultra generation frame already belongs to another working source")
            frame.ultra_working_source = source
        iterator = self._generate_scoped_iter_impl(*args, **kwargs)
        suspended = False
        try:
            while True:
                try:
                    if source is not None: source.validate(self)
                    with native_module_activity_scope(self), device_sampling_scope(private_samplers), frame.activate():
                        event = next(iterator)
                except StopIteration as stopped:
                    return stopped.value
                yield event
        except NativeGenerationSuspended:
            # The exact paused cursor, not a second accepted-stream adoption,
            # owns this frontier until the original invocation resumes.
            suspended = True
            raise
        finally:
            with native_module_activity_scope(self):
                try:
                    try:
                        with frame.activate():
                            try: iterator.close()
                            finally: retire_portable()
                    finally:
                        if owned:
                            for key, owner in frame.owners.items():
                                for field, value in frame.state_for(owner).items():
                                    if field != ACTIVITY_FIELD:
                                        setattr(owner, field, value)
                            try:
                                if source is not None and not suspended: source.publish(self, frame)
                            finally:
                                frame.close_ultra_activity()
                finally:
                    try: close_device_samplers(private_samplers)
                    finally: history.close()

    @torch.no_grad()
    def _generate_scoped_iter_impl(
        self,
        input_ids: torch.Tensor,
        memory_bias: Optional[torch.Tensor] = None,
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.9,
        top_k: int = 40,
        noise: float = 0.0,
        seed: int = 0,
        printable_only: bool = True,
        token_callback: Optional[
            Callable[[torch.Tensor, int, float], None]
        ] = None,
        cancelled: Optional[Callable[[], bool]] = None,
        *,
        use_cache: bool = True,
        _cache_owner: Optional[List[Optional[_DecoderInferenceCache]]] = None,
        activity_callback: Optional[Callable[[torch.Tensor, int, float], Any]] = None,
        steer_check: Optional[Callable[[], bool]] = None,
        conditioning_callback: Optional[Callable[[Optional[torch.Tensor], int], Any]] = None,
        suspension_check: Optional[Callable[[], bool]] = None,
        resume_cursor: Any = None,
        allow_cached_execution: bool = False,
        cached_cancelled: Optional[Callable[[], bool]] = None,
        _defer_forward: bool = False,
        _frontier_owner=None,
        layer_loop=None,
        _history_admission=None,
        _idle_presentation_boundary=None,
        _standard_staged_owner=None,
        _portable_lookahead_owner=None,
        _mini_selected_append=None,
    ) -> Tuple[torch.Tensor, List[float]]:
        """Sample from the decoder with invocation-local inference state.

        Cache arithmetic is mathematically equivalent to a complete-prefix
        forward, but floating-point reduction order can cross A8 rounding
        boundaries. ``use_cache=False`` retains the full-forward numerical
        reference for callers requiring that exact execution path. Neither
        mode changes model weights, sampling policy, or the random generator.
        """

        self.eval()
        if _idle_presentation_boundary is not None:
            from .idle_speech import IdlePresentationOwner
            if type(_idle_presentation_boundary) is not IdlePresentationOwner:
                raise ValueError("generation cannot substitute an idle presentation callback")
            _idle_presentation_boundary.require(self)
        layer_loop = decoder_layer_loop_policy(self, layer_loop)
        self.last_generation_cache_mode = "not-started"
        self.last_generation_self_wait_id = None
        generated = input_ids
        inference_cache: Optional[_DecoderInferenceCache] = None
        adopted_mini_cache = None  # Weak witness from this invocation's most recent ordinary adoption.
        mini_resume_append = None
        connected_resume_append = None
        entropies: List[float] = []
        input_device_type = input_ids.device.type
        if input_device_type != "cpu" and hasattr(self, "_ultra_native_cortical_registry"):
            from .ultra_device_sampling import private_generator_for_module
            generator = private_generator_for_module(self, input_ids.device, int(seed), cancelled=cancelled)
        else:
            generator = torch.Generator(device=input_ids.device)
            generator.manual_seed(int(seed))
        has_external_controls = cancelled is not None or steer_check is not None or cached_cancelled is not None
        cancelled = world_callback(cancelled or (lambda: False))
        token_callback, activity_callback = world_callback(token_callback), world_callback(activity_callback)
        bind_ponder_prefix = getattr(activity_callback, "bind_best_work_ponder_prefix", None)
        clear_ponder_prefix = getattr(activity_callback, "clear_best_work_ponder_prefix", None)
        borrow_ponder_prefix = callable(bind_ponder_prefix) and callable(clear_ponder_prefix)
        steer_check, conditioning_callback = world_callback(steer_check), world_callback(conditioning_callback)
        suspension_check = world_callback(suspension_check)
        authenticate_tool_result = getattr(conditioning_callback, "authenticate_best_work_tool_result", None)
        reconsider_tool_result = getattr(activity_callback, "reconsider_best_work_tool_result", None)
        reroute_tool_results = not _defer_forward and callable(authenticate_tool_result) and callable(reconsider_tool_result)

        # Keep the existing public keyword for callers, but constrain only
        # text wire syntax: all valid Unicode scalars and natural initial EOS.
        # Role/BOS/PAD tokens are structure, not assistant response bytes.
        text_boundaries = [Utf8TextBoundary() for _ in range(input_ids.shape[0])] if printable_only else None
        last_text_boundary = int(input_ids.shape[1])
        emission_start = last_text_boundary
        token_budget = None if max_new_tokens is None else max(1, int(max_new_tokens))
        self.last_generation_tool_observations = []
        self.last_generation_sensory_observations = []
        self.last_generation_observations = []
        self.last_generation_exact_memory_context = []
        self.last_generation_layer_loop = None
        resumed_conditioning = None
        window_start = 0
        exact_context_tokens = None
        exact_context_proof = None
        pending_activity = None

        sampling_options = {"temperature": float(temperature), "top_k": int(top_k), "noise": float(noise),
                            "seed": int(seed), "printable_only": bool(printable_only), "use_cache": bool(use_cache),
                            "token_budget": token_budget, "context_capacity": int(self.config.max_seq_len)}
        from .standard_connected_runtime import connected_standard_routes
        connected_standard = bool(connected_standard_routes(self))
        portable_ultra = hasattr(self, "_ultra_native_cortical_registry")
        portable_allowed = (_portable_lookahead_owner is not None and use_cache and not _defer_forward
            and resume_cursor is None and layer_loop is None and _idle_presentation_boundary is None)
        staged_pricing, staged_flags, staged_self_wait_owner = None, None, None
        staged_calibration, staged_sample_key = None, None
        staged_price_attempted = False
        if (_standard_staged_owner is not None and use_cache and not connected_standard
                and not _defer_forward and resume_cursor is None and layer_loop is None and input_device_type in {"cpu", "mps", "cuda"}
                and input_ids.shape[0] == 1 and activity_callback is None and conditioning_callback is None
                and suspension_check is None and token_callback is None and _idle_presentation_boundary is None):
            from .staged_readout_round import _MEASURED_LOOKUP, StandardLookupPricing
            from .chat_self_wait import _CONTROL
            from .reply_execution_planner import ReplyControlFlags, ReplyExecutionPlanner, current_reply_planner
            measured = vars(self).get(_MEASURED_LOOKUP)
            staged_sample_key = (float(temperature), int(top_k), float(noise), int(seed), bool(printable_only))
            staged_self_wait_owner = _CONTROL.get()
            controlled = has_external_controls or staged_self_wait_owner is not None
            planner = current_reply_planner(self)
            if controlled:
                flags = planner.flags if type(planner) is ReplyExecutionPlanner else None
                if (type(flags) is ReplyControlFlags and flags.brain.decoder is self and flags.current()
                        and (staged_self_wait_owner is None or staged_self_wait_owner[0] is flags.session)):
                    staged_flags = flags
                    staged_calibration = planner
            if (type(measured) is StandardLookupPricing and (not controlled or staged_flags is not None)
                    and measured._live_sampling == staged_sample_key):
                staged_pricing = measured

        def discard_staged():
            if _standard_staged_owner is not None and _standard_staged_owner[0] is not None:
                _standard_staged_owner[0].close()
                _standard_staged_owner[0] = None

        if layer_loop is not None: sampling_options["layer_loop"] = dict(layer_loop)
        if "standard_regional" in self._modules:
            from .standard_regional_generation import current_best_pick
            binding = current_best_pick(self)
            sampling_options["standardBestPickBranchId"] = None if binding is None else binding.require(self)
        elif connected_standard:
            from .standard_connected_runtime import current_best_pick
            binding = current_best_pick(self)
            sampling_options["standardBestPickBranchId"] = None if binding is None else binding.require(self)
        if resume_cursor is not None:
            if connected_standard:
                from .standard_connected_runtime import ConnectedStandardActivity
                cohort = getattr(resume_cursor, "connected_standard_activity", None)
                if type(cohort) is not ConnectedStandardActivity or cohort.root() is not self:
                    raise ValueError("connected Standard continuation needs its exact verified leaf cohort")
            elif hasattr(resume_cursor, "connected_standard_activity"):
                raise ValueError("native worker cannot ignore connected Standard continuation state")
            if "standard_regional" in self._modules:
                from .standard_regional_generation import StandardGenerationActivity
                activity = getattr(resume_cursor, "standard_activity", None)
                if type(activity) is not StandardGenerationActivity or activity.root() is not self:
                    raise ValueError("Standard continuation needs its exact verified regional activity")
            elif hasattr(resume_cursor, "standard_activity"):
                raise ValueError("native worker cannot ignore Standard regional continuation state")
            if hasattr(self, "_ultra_native_cortical_registry"):
                from .ultra_native_cortical_runtime import UltraGenerationActivity
                activity = getattr(resume_cursor, "ultra_activity", None)
                if type(activity) is not UltraGenerationActivity or activity.root() is not self:
                    raise ValueError("Ultra continuation needs its exact verified bound cortical activity")
            elif hasattr(resume_cursor, "ultra_activity"):
                raise ValueError("ordinary native worker cannot ignore Ultra cortical continuation state")
            resume_cursor.validate(input_ids, sampling_options)
            generated, memory_bias, inference_cache = resume_cursor.generated, resume_cursor.memory_bias, resume_cursor.cache
            entropies = list(resume_cursor.entropies)
            generator.set_state(resume_cursor.rng_state)
            text_boundaries = resume_cursor.restore_boundaries()
            last_text_boundary, emission_start = resume_cursor.last_text_boundary, resume_cursor.emission_start
            resumed_conditioning = resume_cursor.resumed_conditioning
            window_start = resume_cursor.window_start
            exact_context_tokens = resume_cursor.exact_context_tokens
            exact_context_proof = resume_cursor.exact_context_proof
            pending_activity = getattr(resume_cursor, "pending_activity", None)
            resume_cursor.pending_activity = None
            for name, value in resume_cursor.metadata.items():
                setattr(self, name, value)
            if _cache_owner is not None:
                _cache_owner[0] = inference_cache
                solo_cache = type(inference_cache) is _DecoderInferenceCache and self.__dict__.get("_mini_native_metal_route") is True
                joined_cache = inference_cache is not None and getattr(type(self), "_mini_connected_cached_gpu", False)
                if (acceleration_enabled() and use_cache and (solo_cache or joined_cache) and layer_loop is None
                        and not window_start and exact_context_tokens is None and resumed_conditioning is None
                        and pending_activity is None and inference_cache.length + 1 == generated.shape[1]
                        and input_ids.shape[1] < generated.shape[1]):
                    if solo_cache:
                        from .mini_solo_resume_acceleration import claim_mini_resume_append

                        mini_resume_append = claim_mini_resume_append(self, input_ids, resume_cursor)
                        if mini_resume_append is not None:
                            from weakref import ref
                            adopted_mini_cache = (int(generated.shape[1] - input_ids.shape[1]) - 1, ref(inference_cache))
                    elif joined_cache:
                        from .mini_connected_cached_acceleration import claim_connected_resume_append

                        connected_resume_append = claim_connected_resume_append(self, input_ids, resume_cursor)
            resume_cursor.cache = None
            if hasattr(self, "_ultra_native_cortical_registry"):
                from .ultra_native_cortical_runtime import UltraGenerationActivity, ACTIVITY_FIELD
                from .generation_invocation import current_generation_invocation
                activity = getattr(resume_cursor, "ultra_activity", None)
                if type(activity) is not UltraGenerationActivity:
                    raise ValueError("Ultra continuation needs its exact verified bound cortical activity")
                frame = current_generation_invocation()
                source = getattr(frame, "ultra_working_source", None)
                if source is not None and (activity.source_namespace != source.namespace or
                        activity.source_prefix != tuple(identity for _token, identity in source.prefix)):
                    raise ValueError("Ultra resumed activity differs from its exact original working source")
                prior = frame.state_for(self).get(ACTIVITY_FIELD)
                frame.state_for(self)[ACTIVITY_FIELD] = activity
                if prior is not None and prior is not activity:
                    prior.close()
                del resume_cursor.ultra_activity
            if "standard_regional" in self._modules:
                from .standard_regional_generation import ACTIVITY_FIELD
                from .generation_invocation import current_generation_invocation
                frame = current_generation_invocation()
                activity = resume_cursor.standard_activity
                prior = frame.state_for(self).get(ACTIVITY_FIELD)
                frame.state_for(self)[ACTIVITY_FIELD] = activity
                if prior is not None and prior is not activity: prior.close()
                del resume_cursor.standard_activity
            if connected_standard:
                from .standard_connected_runtime import ACTIVITY_FIELD
                from .generation_invocation import current_generation_invocation
                frame = current_generation_invocation()
                cohort = resume_cursor.connected_standard_activity
                prior = frame.state_for(self).get(ACTIVITY_FIELD)
                frame.state_for(self)[ACTIVITY_FIELD] = cohort
                if prior is not None and prior is not cohort: prior.close()
                del resume_cursor.connected_standard_activity

        def context_revision():
            # Hash only on an actual admission, in bounded CPU transfer chunks.
            # Values are byte-token IDs, never a generated-text approximation.
            digest = hashlib.sha256(json.dumps({"capacity": int(self.config.max_seq_len),
                "inputLength": int(input_ids.shape[1]), "retainedStart": window_start,
                "generatedLength": int(generated.shape[1])}, sort_keys=True).encode())
            for offset in range(window_start, int(generated.shape[1]), 8192):
                digest.update(generated[:, offset:offset + 8192].detach().cpu().contiguous().numpy().tobytes())
            return digest.hexdigest()

        def adopt_pending_exact():
            nonlocal exact_context_tokens, exact_context_proof, inference_cache, window_start
            take = getattr(conditioning_callback, "take_exact_memory_context", None)
            if not callable(take): return False
            retained = int(generated.shape[1]) - window_start
            admission = take(retained_tokens=retained, max_context_tokens=int(self.config.max_seq_len),
                device=input_ids.device, context_revision=context_revision)
            if admission is None: return False
            previous = exact_context_tokens, exact_context_proof
            try:
                tokens, proof = admission.tokens, admission.proof
                validate_exact_memory_context(tokens, proof, input_ids=input_ids,
                    context_capacity=int(self.config.max_seq_len), retained_tokens=retained)
                # Retain the owning tensor itself: its finalizer owns the live
                # allocation lease. Do not detach into an unowned view.
                exact_context_tokens, exact_context_proof = tokens, dict(proof)
                exact_context_proof["nativeDecodingUsed"] = False
                if inference_cache is not None:
                    inference_cache.close(); inference_cache = None
                    if _cache_owner is not None: _cache_owner[0] = None
                note_occupancy = getattr(conditioning_callback, "note_context_occupancy", None)
                if callable(note_occupancy):
                    note_occupancy(retained + int(tokens.shape[1]))
                world_callback(admission.commit)()
                return True
            except BaseException as error:
                exact_context_tokens, exact_context_proof = previous
                note_occupancy = getattr(conditioning_callback, "note_context_occupancy", None)
                try:
                    if callable(note_occupancy):
                        note_occupancy(retained + (0 if previous[0] is None else int(previous[0].shape[1])))
                except BaseException as metadata_error:
                    # Metadata failure cannot leave the original RPC pending
                    # or replace the actual commit/ownership failure.
                    if callable(getattr(error, "add_note", None)):
                        error.add_note("Context occupancy rollback also failed: " + type(metadata_error).__name__)
                try:
                    world_callback(admission.reject)(error)
                except BaseException as rejection_error:
                    if callable(getattr(error, "add_note", None)):
                        error.add_note("Exact context rejection delivery also failed: " + type(rejection_error).__name__)
                raise
            finally:
                admission.release()

        from .chat_self_wait import self_wait_requested, self_wait_publication, self_wait_superseding_control
        def live_conditioning(value):
            if not isinstance(value, Mapping) or "memoryBias" not in value:
                return None, []
            refined = value["memoryBias"]
            if not isinstance(refined, torch.Tensor) or refined.ndim not in {1, 2} or \
                    refined.device != input_ids.device or not bool(torch.isfinite(refined).all()) or \
                    (memory_bias is not None and refined.shape[-1] != memory_bias.shape[-1]) or \
                    (refined.ndim == 2 and refined.shape[0] not in {1, input_ids.shape[0]}):
                raise ValueError("live observation supplied invalid native conditioning")
            bindings = list(value.get("observationBindings", []))
            if not bindings or any(not isinstance(item, Mapping) or
                    not isinstance(item.get("observationId"), str) for item in bindings):
                raise ValueError("live observation conditioning lacks its exact bindings")
            return refined, bindings

        mini_capture = getattr(conditioning_callback, "mini_resume_capture", None)
        take_neural_visual = getattr(conditioning_callback, "take_connected_mini_neural_frame", None)
        service_working_snapshot = getattr(conditioning_callback, "service_connected_mini_working_snapshot", None)
        neural_capture_boundary = resume_cursor is None or getattr(conditioning_callback, "connected_mini_capture_resume", None) is True
        while token_budget is None or generated.shape[1] - input_ids.shape[1] < token_budget:
            if self_wait_requested():
                self.last_generation_stop_reason = "self-wait"
                break
            if _idle_presentation_boundary is not None:
                _idle_presentation_boundary.boundary(self, generated, emission_start, last_text_boundary)
            step = int(generated.shape[1] - input_ids.shape[1])
            exact_count = 0 if exact_context_tokens is None else int(exact_context_tokens.shape[1])
            window_start = max(window_start, int(generated.shape[1]) - (int(self.config.max_seq_len) - exact_count))
            note_occupancy = getattr(conditioning_callback, "note_context_occupancy", None)
            if callable(note_occupancy):
                note_occupancy(int(generated.shape[1]) - window_start + exact_count)
            if suspension_check is not None and suspension_check():
                # Ponder/search may already have admitted sensory input
                # before any real forward. Persist its exact bias+proof, not
                # a process-local consumer or a callback to replay a frame.
                retained_conditioning = resumed_conditioning
                take_pending = getattr(conditioning_callback, "suspension_conditioning", None)
                if retained_conditioning is None and callable(take_pending):
                    retained_conditioning = take_pending(memory_bias) or None
                raise NativeGenerationSuspended(NativeGenerationCursor.capture(generated=generated,
                    input_length=input_ids.shape[1], memory_bias=memory_bias, cache=inference_cache,
                    entropies=entropies, generator=generator, text_boundaries=text_boundaries,
                    last_text_boundary=last_text_boundary, emission_start=emission_start, token_budget=token_budget,
                    options=sampling_options, decoder=self, resumed_conditioning=retained_conditioning, window_start=window_start,
                    exact_context_tokens=exact_context_tokens, exact_context_proof=exact_context_proof,
                    pending_activity=pending_activity))
            if steer_check is not None and steer_check():
                self.last_generation_stop_reason = "steered"
                break
            if cancelled():
                self.last_generation_stop_reason = "cancelled"
                break
            if _history_admission is not None:
                from .offload import NeuralStateResourcePause
                try:
                    _history_admission.ensure_next(generated, step, token_budget)
                except NeuralStateResourcePause as error:
                    # Ask the existing owner boundary to service its pending
                    # control state, then preserve this exact pre-forward
                    # frontier. No action, sampler draw or output is replayed.
                    if suspension_check is not None: suspension_check()
                    cursor = NativeGenerationCursor.capture(generated=generated,
                        input_length=input_ids.shape[1], memory_bias=memory_bias, cache=inference_cache,
                        entropies=entropies, generator=generator, text_boundaries=text_boundaries,
                        last_text_boundary=last_text_boundary, emission_start=emission_start, token_budget=token_budget,
                        options=sampling_options, decoder=self, resumed_conditioning=resumed_conditioning, window_start=window_start,
                        exact_context_tokens=exact_context_tokens, exact_context_proof=exact_context_proof,
                        pending_activity=pending_activity)
                    suspended = NativeGenerationSuspended(cursor)
                    suspended.resource_pause = error
                    raise suspended from error
            adopt_pending_exact()
            if callable(service_working_snapshot) and resume_cursor is None and pending_activity is None and not _defer_forward:
                service_working_snapshot(step)
            if (callable(take_neural_visual) and neural_capture_boundary and pending_activity is None
                    and resumed_conditioning is None and exact_context_tokens is None and not _defer_forward):
                frame = take_neural_visual(step)
                if frame is not None:
                    from .mini_connected_suspended_capture import _FRAME_FIELD

                    cursor = NativeGenerationCursor.capture(generated=generated, input_length=input_ids.shape[1],
                        memory_bias=memory_bias, cache=inference_cache, entropies=entropies, generator=generator,
                        text_boundaries=text_boundaries, last_text_boundary=last_text_boundary, emission_start=emission_start,
                        token_budget=token_budget, options=sampling_options, decoder=self, window_start=window_start)
                    vars(cursor)[_FRAME_FIELD] = frame  # Volatile; the Root writer removes it before serialization.
                    raise NativeGenerationSuspended(cursor)
            pending_observation_bindings = []
            peek_best_work_wait = getattr(activity_callback, "peek_best_work_wait", None)
            take_best_work_wait = getattr(activity_callback, "take_best_work_wait", None)
            wait_for_best_work_action = getattr(conditioning_callback, "wait_for_best_work_action", None)
            if callable(peek_best_work_wait) and callable(take_best_work_wait) and callable(wait_for_best_work_action):
                action_id = peek_best_work_wait()
                if action_id is not None:
                    # A resumed sensory binding is prior evidence, not the
                    # selected action's return. Carry it into the same wait.
                    prior_bias, prior_bindings = live_conditioning(resumed_conditioning)
                    selected_conditioning = wait_for_best_work_action(action_id,
                        memory_bias if prior_bias is None else prior_bias, step,
                        service_exact_context=adopt_pending_exact, suspension_check=suspension_check)
                    if selected_conditioning is None:
                        # Pause before an outcome: the same action still owns
                        # the wait, and the reader still owns any inbox evidence.
                        if suspension_check is None:
                            raise RuntimeError("Best Work wait yielded without a suspension owner")
                        continue
                    if take_best_work_wait() != action_id:
                        raise RuntimeError("Best Work wait no longer owns the selected action")
                    if selected_conditioning:
                        if prior_bindings:
                            selected_bias, selected_bindings = live_conditioning(selected_conditioning)
                            if selected_bias is not None:
                                resumed_conditioning = {"memoryBias": selected_bias,
                                    "observationBindings": prior_bindings + selected_bindings}
                        else:
                            resumed_conditioning = selected_conditioning
                    if (cancelled() or steer_check is not None and steer_check() or self_wait_requested()
                            or suspension_check is not None and suspension_check()):
                        # If conditioning won the race, checkpoint it at the
                        # original speech frontier instead of draining twice.
                        continue
            if conditioning_callback is not None or resumed_conditioning is not None:
                if mini_capture is not None and resumed_conditioning is None and pending_activity is None:
                    with mini_capture.condition():
                        conditioning = conditioning_callback(memory_bias, step)
                else:
                    conditioning = resumed_conditioning or conditioning_callback(memory_bias, step)
                resumed_conditioning = None
                if isinstance(conditioning, Mapping) and "memoryBias" in conditioning:
                    refined, pending_observation_bindings = live_conditioning(conditioning)
                    memory_bias = refined.detach()
                    if inference_cache is not None:
                        inference_cache.close()
                        inference_cache = None
                        if _cache_owner is not None: _cache_owner[0] = None
                if mini_capture is not None and mini_capture.pending:
                    checkpoint = NativeGenerationCursor.capture(generated=generated, input_length=input_ids.shape[1],
                        memory_bias=memory_bias, cache=None, entropies=entropies, generator=generator,
                        text_boundaries=text_boundaries, last_text_boundary=last_text_boundary, emission_start=emission_start,
                        token_budget=token_budget, options=sampling_options, decoder=self, window_start=window_start,
                        resumed_conditioning={"memoryBias": memory_bias, "observationBindings": pending_observation_bindings},
                        exact_context_tokens=exact_context_tokens, exact_context_proof=exact_context_proof,
                        pending_activity=pending_activity)
                    try:
                        conditioning_callback.checkpoint_mini_sensory(checkpoint)
                    finally:
                        checkpoint.close()
            apply_directions = getattr(activity_callback, "apply_best_work_directions", None)
            if callable(apply_directions):
                steered_bias = apply_directions(memory_bias, step)
                if steered_bias is not None:
                    memory_bias = steered_bias
                    if inference_cache is not None:
                        inference_cache.close()
                        inference_cache = None
                        if _cache_owner is not None: _cache_owner[0] = None
            apply_best_work_feedback = getattr(activity_callback, "apply_best_work_feedback", None)
            if pending_activity is None and callable(apply_best_work_feedback):
                ended_bias = apply_best_work_feedback(memory_bias)
                if ended_bias is not None:
                    memory_bias = ended_bias
                    if inference_cache is not None:
                        inference_cache.close()
                        inference_cache = None
                        if _cache_owner is not None: _cache_owner[0] = None
            exact_count = 0 if exact_context_tokens is None else int(exact_context_tokens.shape[1])
            window_start = max(window_start, int(generated.shape[1]) - (int(self.config.max_seq_len) - exact_count))
            window = generated[:, window_start:]
            exact_window_retirement = None
            if exact_context_tokens is not None:
                # Exact evidence is a separate input lane, not assistant output.
                # The original speech frontier/budget and UTF8 publication stay
                # unchanged. Every captured byte remains in each working window.
                policy = getattr(self._working_pager(), "resource_policy", None)
                if not callable(getattr(policy, "reserve_ram", None)):
                    raise ValueError("exact memory context has no current input-allocation owner")
                joined_bytes = (exact_count + int(window.shape[1])) * int(window.shape[0]) * window.element_size()
                from .generation_history import ExactWindowRetirement
                exact_window_retirement = ExactWindowRetirement()
                exact_window_lease = policy.reserve_ram(joined_bytes + 65536, "exact memory joined input window")
                exact_window_retirement.lease = exact_window_lease
                try:
                    if input_ids.device.type != "cpu":
                        policy.require_device(input_ids.device, joined_bytes, "exact memory input window device admission")
                    window = torch.cat((exact_context_tokens, window), dim=1)
                    exact_window_lease.mark_allocated(joined_bytes)
                except BaseException as error:
                    exact_window_retirement.retire(error)
                    raise
            try:
                original_cache = inference_cache
                fresh_tool_bindings = []
                sampling = {"temperature": temperature, "top_k": top_k, "noise": noise,
                            "text_boundaries": text_boundaries, "remaining_tokens": 4 if token_budget is None else token_budget - step}
                def record_forward(cache, neural_state, *, mode=None):
                    nonlocal inference_cache
                    if connected_standard:
                        from .standard_connected_runtime import commit_generation_result
                        commit_generation_result(neural_state)
                    if "standard_regional" in self._modules:
                        from .standard_regional_generation import commit_generation_result
                        commit_generation_result(neural_state)
                    if hasattr(self, "_ultra_native_cortical_registry"):
                        from .ultra_native_cortical_runtime import commit_generation_result
                        commit_generation_result(neural_state)
                    inference_cache = cache
                    if _cache_owner is not None: _cache_owner[0] = cache
                    self.last_generation_neural_state = neural_state
                    exact_context_used = exact_context_proof is not None and not exact_context_proof.get("nativeDecodingUsed")
                    if exact_context_used:
                        exact_context_proof["nativeDecodingUsed"] = True
                        self.last_generation_exact_memory_context.append({**exact_context_proof,
                            "generationStep": int(step), "separateInputLane": True})
                    if exact_context_used or pending_observation_bindings:
                        best_work_world_changed = getattr(activity_callback, "best_work_world_changed", None)
                        if callable(best_work_world_changed): best_work_world_changed()
                    cache_mode = mode or ("paged-incremental-v2" if cache is not None and self._working_pager() is not None
                                          else "incremental-v1" if cache is not None else "full-prefix-fallback")
                    # Genuine caller boundary ONCE, never in private trials.
                    previously_used = ({item["observationId"] for item in self.last_generation_tool_observations}
                        if reroute_tool_results and pending_observation_bindings else ())
                    for binding in pending_observation_bindings:
                        observed = {**dict(binding), "generationStep": int(step), "tokenOffset": int(step), "nativeDecodingUsed": True}
                        self.last_generation_observations.append(observed)
                        target = self.last_generation_sensory_observations if binding.get("observationKind") == "live-sensory" else self.last_generation_tool_observations
                        target.append(observed)
                        if (reroute_tool_results and target is self.last_generation_tool_observations
                                and binding["observationId"] not in previously_used):
                            fresh_tool_bindings.append(binding)
                    if self.last_generation_cache_mode == "not-started": self.last_generation_cache_mode = cache_mode
                    elif self.last_generation_cache_mode != cache_mode: self.last_generation_cache_mode = "mixed"
                    if cancelled():
                        self.last_generation_stop_reason = "cancelled"
                        return False
                    return True
                def ordinary_cached(*, serve_boundary=True):
                    nonlocal inference_cache, adopted_mini_cache
                    from .exact_prefix_reuse import ordinary_prefix_forward
                    with layer_loop_scope(layer_loop), ordinary_prefix_forward(self, window, memory_bias, original_cache):
                        cached_mini = append_mini = None
                        append_owned = False
                        if ((resume_cursor is None and allow_cached_execution or mini_resume_append is not None) and serve_boundary
                                and (step == 0 or adopted_mini_cache is not None)
                                and not window_start and not exact_count
                                and not pending_observation_bindings and pending_activity is None and layer_loop is None
                                and self.__dict__.get("_mini_native_metal_route") is True):
                            from .mini_solo_cached_metal import _CACHED_APPEND, _CACHED_FORWARD, same_cache_append
                            # Carry only a witness to the cache this ordinary
                            # loop just adopted. The backend, not token index,
                            # decides whether the current append is qualified.
                            if resume_cursor is not None:
                                append_mini = mini_resume_append  # Never borrow the fresh Chat or Best Work hook.
                            else:
                                append_mini = _mini_selected_append if _mini_selected_append is not None else _CACHED_APPEND.get()
                                if step == 0 and original_cache is None and _mini_selected_append is None:
                                    cached_mini = _CACHED_FORWARD.get()
                            append_owned = (append_mini is not None and step > 0 and original_cache is not None
                                and adopted_mini_cache is not None and adopted_mini_cache[0] == step - 1
                                and adopted_mini_cache[1]() is original_cache
                                and _cache_owner is not None and _cache_owner[0] is original_cache)
                        adopted_mini_cache = None  # Consumed or invalidated before numerical work.
                        if cached_mini is not None:
                            logits, cache = cached_mini(self, window, memory_bias,
                                lambda: self._generation_step(window, memory_bias, original_cache))
                        elif append_owned:
                            logits, cache = append_mini(self, window, memory_bias, original_cache,
                                lambda: self._generation_step(window, memory_bias, original_cache), step=step)
                        elif (serve_boundary and not _defer_forward
                                and ((connected_resume_append is not None and original_cache is not None
                                      and _cache_owner is not None and _cache_owner[0] is original_cache)
                                     or (resume_cursor is None and allow_cached_execution
                                         and getattr(type(self), "_mini_connected_cached_gpu", False)))
                                and not window_start and not exact_count and not pending_observation_bindings
                                and pending_activity is None and layer_loop is None):
                            if connected_resume_append is None:
                                from .mini_connected_cached_acceleration import connected_cached_forward
                            else:
                                connected_cached_forward = connected_resume_append
                            logits, cache = connected_cached_forward(self, window, memory_bias, original_cache,
                                lambda: self._generation_step(window, memory_bias, original_cache))
                        else:
                            logits, cache = self._generation_step(window, memory_bias, original_cache)
                    if serve_boundary:
                        if not record_forward(cache, self.last_generation_neural_state): return None
                        if (append_mini is not None and type(cache) is _DecoderInferenceCache
                                and _cache_owner is not None and _cache_owner[0] is cache
                                and (step == 0 and original_cache is None or append_owned and same_cache_append(original_cache, cache))):
                            from weakref import ref
                            adopted_mini_cache = (step, ref(cache))
                    else:
                        # A genuine boundary already ran. Do not repeat a world
                        # control callback if its RNG was unexpectedly replaced.
                        inference_cache = cache
                        if _cache_owner is not None: _cache_owner[0] = cache
                    return sample_native_token(logits, generator, **sampling)
                def ordinary_uncached():
                    with layer_loop_scope(layer_loop):
                        logits, self.last_generation_neural_state = self._isolated_generation_logits(window, memory_bias)
                    return sample_native_token(logits, generator, **sampling) if record_forward(
                        None, self.last_generation_neural_state, mode="full-prefix-reference") else None
                # A language candidate is speculative until the independent
                # native activity channel has chosen whether to speak. Latent
                # Ponder may replace its cue without publishing that old token.
                speech_rng_state = (generator.get_state() if activity_callback is not None or
                    callable(getattr(conditioning_callback, "take_exact_memory_context", None)) else None)
                try:
                    staged_target, stage_eligible = None, False
                    if connected_standard:
                        from .standard_connected_runtime import invocation_activity
                        # The regional tape must be sealed under the exact same
                        # layer policy as the private forward and winner replay.
                        with layer_loop_scope(layer_loop) if layer_loop is not None else nullcontext():
                            invocation_activity(self).prepare(window, generated_length=int(generated.shape[1]),
                                window_start=window_start, exact_count=exact_count, exact_proof=exact_context_proof, cue=memory_bias)
                    if "standard_regional" in self._modules:
                        from .standard_regional_generation import invocation_activity
                        stage_boundary = ((staged_pricing is not None or staged_calibration is not None)
                            and not window_start and not exact_count
                            and not pending_observation_bindings and pending_activity is None
                            and _CONTROL.get() is staged_self_wait_owner
                            and (staged_flags is None or not staged_flags.is_set()))
                        stage_eligible = (stage_boundary and staged_pricing is not None
                            and vars(self).get(_MEASURED_LOOKUP) is staged_pricing)
                        if (stage_eligible and _standard_staged_owner[0] is not None
                                and _standard_staged_owner[0]._pricing_revision == staged_pricing._revision):
                            staged_target = _standard_staged_owner[0].deliver_to_generation(window,
                                cue=memory_bias, retained_cache=original_cache)
                        if staged_target is None:
                            discard_staged()
                            activity = invocation_activity(self)
                            activity.prepare(window, generated_length=int(generated.shape[1]),
                                window_start=window_start, exact_count=exact_count, exact_proof=exact_context_proof, cue=memory_bias)
                            # Only a real already-authorized private Auto phase
                            # may price a fresh frontier. No opaque callback or
                            # second trial attempt belongs to this boundary.
                            can_price = (stage_boundary and staged_pricing is None
                                and staged_calibration is not None and not staged_price_attempted
                                and original_cache is None)
                            if (stage_boundary and not activity.cycle and activity.binding is None
                                    and (token_budget is None or text_boundaries is not None)
                                    and (can_price or stage_eligible and staged_pricing._width == window.shape[1]
                                        and staged_pricing._retained == (original_cache is not None))):
                                from .generation_forward import NativeForwardRequest
                                from .native_draft_lookup import MAX_DEPTH
                                from .offload import NeuralStateResourcePause
                                from .staged_readout_round import StandardReadoutRound

                                request = None
                                try:
                                    request = NativeForwardRequest(self, window, memory_bias, original_cache, use_cache=True)
                                    boundary = None if text_boundaries is None else text_boundaries[0]
                                    remaining = None if token_budget is None else token_budget - step
                                    if can_price:
                                        staged_price_attempted = True
                                        if staged_calibration.private_allowed():
                                            stage_eligible = True  # Clean Stop during the measured trial uses the same fallback.
                                            from .standard_staged_pricing import maybe_price_standard_lookup
                                            measured = maybe_price_standard_lookup(request, generator, sampling=sampling,
                                                live_sampling=staged_sample_key, remaining_tokens=remaining,
                                                stop_event=staged_flags)
                                            if (type(measured) is StandardLookupPricing
                                                    and vars(self).get(_MEASURED_LOOKUP) is measured
                                                    and _CONTROL.get() is staged_self_wait_owner):
                                                staged_pricing = measured
                                    candidate = (None if staged_pricing is None else
                                        StandardReadoutRound.from_lookup(request, depth=MAX_DEPTH,
                                            stop_event=staged_flags, pricing=staged_pricing, stop_after_eos=True,
                                            text_boundary=boundary, remaining_tokens=remaining))
                                    if candidate is not None:
                                        _standard_staged_owner[0] = candidate
                                        staged_target = candidate.deliver_to_generation(window,
                                            cue=memory_bias, retained_cache=original_cache)
                                        if staged_target is None: discard_staged()
                                except (ValueError, NeuralStateResourcePause, NotImplementedError) as error:
                                    if any(getattr(error, field, None) is not None for field in
                                            ("staged_retirement_owner", "retirement_owner", "cache_fork_retirement_owner")):
                                        raise
                                    discard_staged()
                                finally:
                                    if request is not None and _standard_staged_owner[0] is None:
                                        request.close()
                    portable_frontier = (portable_allowed and not window_start and not exact_count
                        and not pending_observation_bindings and pending_activity is None)
                    portable_target = None
                    draft = _portable_lookahead_owner[0] if _portable_lookahead_owner is not None else None
                    if draft is not None:
                        if portable_frontier and draft.cue is memory_bias:
                            try: portable_target = draft.take(window, original_cache)
                            except ValueError as error:
                                if getattr(error, "retirement_owner", None) is not None: raise
                        if portable_target is None:
                            draft.close()
                            _portable_lookahead_owner[0] = None
                    if portable_ultra and portable_target is None:
                        from .ultra_native_cortical_runtime import invocation_activity
                        invocation_activity(self).prepare(window, generated_length=int(generated.shape[1]),
                            window_start=window_start, exact_count=exact_count, exact_proof=exact_context_proof,
                            observations=tuple(binding["observationId"] for binding in pending_observation_bindings))
                    if portable_target is not None:
                        logits, completed_cache, neural_state = portable_target
                        try:
                            permitted = record_forward(completed_cache, neural_state)
                        finally:
                            if inference_cache is not completed_cache: completed_cache.close()
                        if original_cache is not None: original_cache.close()
                        sampled = sample_native_token(logits, generator, **sampling) if permitted else None
                    elif staged_target is not None:
                        logits, completed_cache, neural_state = staged_target
                        try:
                            permitted = record_forward(completed_cache, neural_state)
                        finally:
                            if inference_cache is not completed_cache and completed_cache is not None:
                                completed_cache.close()
                        candidate = _standard_staged_owner[0]
                        candidate.retire_replaced_cache(original_cache)
                        if permitted:
                            candidate.start_next_keep()
                        sampled = sample_native_token(logits, generator, **sampling) if permitted else None
                        if sampled is None or not candidate.generation_accepts_next(int(sampled[0].item())):
                            discard_staged()
                    elif pending_activity is not None:
                        # Exact private Ponder resume starts after the already
                        # completed forward/sample. Never rerun that prefix or draw
                        # another speculative speech token merely to reach activity.
                        sampled = (pending_activity["token"], pending_activity["logProbability"], pending_activity["entropy"])
                        speech_rng_state = pending_activity["speechRngState"]
                        pending_activity = None
                    elif _defer_forward:
                        # Only an invocation-owned private search may split pure
                        # decoder work from owner-only sampling/activity. No world
                        # callback or generator execution is handed to a worker.
                        from .generation_forward import NativeForwardRequest
                        if _frontier_owner is not None:
                            previous_frontier = _frontier_owner[0]
                            if previous_frontier is not None and previous_frontier.retire_discarded_forward_snapshot(inference_cache):
                                _frontier_owner[0] = None
                                del previous_frontier
                            _frontier_owner[0] = NativeGenerationCursor.capture(generated=generated,
                                input_length=input_ids.shape[1], memory_bias=memory_bias, cache=inference_cache,
                                entropies=entropies, generator=generator, text_boundaries=text_boundaries,
                                last_text_boundary=last_text_boundary, emission_start=emission_start, token_budget=token_budget,
                                options=sampling_options, decoder=self, resumed_conditioning=resumed_conditioning, window_start=window_start,
                                exact_context_tokens=exact_context_tokens, exact_context_proof=exact_context_proof)
                        request = NativeForwardRequest(self, window, memory_bias, original_cache, use_cache=use_cache, layer_loop=layer_loop,
                            prefix_coordinates=(window_start, exact_count,
                                None if exact_context_proof is None else exact_context_proof["contextRevision"]))
                        try:
                            yield {"step": step, "internal": True, "forwardRequest": request}
                            logits, completed_cache, neural_state = request.take()
                            sampled = (sample_native_token(logits, generator, **sampling)
                                if record_forward(completed_cache, neural_state,
                                    mode=None if use_cache else "full-prefix-reference") else None)
                        finally:
                            request.close()
                    else:
                        sampled = dispatch_reply_sample(self, use_cache=use_cache, resumed=resume_cursor is not None,
                            allowed=allow_cached_execution and layer_loop is None and not hasattr(self, "_ultra_native_cortical_registry") and "standard_regional" not in self._modules and not connected_standard, window=window, cue=memory_bias, cache=original_cache,
                            generator=generator, sampling=sampling, flags_cancelled=cached_cancelled,
                            before_sample=world_callback(record_forward),
                            cached=reusable_cached_sampling_operation, prefix=full_prefix_sampling_operation,
                            one_shot=cached_sampling_operation, ordinary=ordinary_cached if use_cache else ordinary_uncached,
                            ordinary_after_boundary=lambda: ordinary_cached(serve_boundary=False))
                    if (portable_frontier and sampled is not None and _portable_lookahead_owner[0] is None
                            and inference_cache is not None and text_boundaries is not None and len(text_boundaries) == 1):
                        from .portable_lookahead import maybe_native_lookahead
                        _portable_lookahead_owner[0] = maybe_native_lookahead(self, window, memory_bias, inference_cache,
                            sampled[0], text_boundaries[0], None if token_budget is None else token_budget - step,
                            ultra=portable_ultra)
                except WorkingAttentionCancelled as error:
                    discard_staged()
                    if exact_window_retirement is not None:
                        exact_window_retirement.handled_stop = error
                    self.last_generation_stop_reason = "steered" if steer_check is not None and steer_check() else "cancelled"
                    break
                except InterruptedError as error:
                    if _standard_staged_owner is None or not stage_eligible:
                        raise
                    if getattr(error, "staged_retirement_owner", None) is not None:
                        raise
                    discard_staged()
                    if self_wait_requested():
                        self.last_generation_stop_reason = "self-wait"
                        break
                    if steer_check is not None and steer_check():
                        self.last_generation_stop_reason = "steered"
                        break
                    if cancelled():
                        self.last_generation_stop_reason = "cancelled"
                        break
                    if staged_flags is None or not staged_flags.is_set():
                        raise
                    # An event owner that is no longer qualified cannot make
                    # the private result visible. Re-enter the ordinary lane.
                    staged_pricing = None
                    continue
                except Exception as error:
                    discard_staged()
                    if "standard_regional" in self._modules or connected_standard:
                        from .standard_regional import StandardRegionalCleanupError
                        from .offload import NeuralStateResourcePause
                        if isinstance(error, (StandardRegionalCleanupError, NeuralStateResourcePause)):
                            if connected_standard:
                                from .standard_connected_runtime import invocation_activity
                                invocation_activity(self).settle_unselected()
                            if inference_cache is not None: inference_cache.close(); inference_cache = None
                            if _cache_owner is not None: _cache_owner[0] = None
                            retained_conditioning = ({"memoryBias": memory_bias,
                                "observationBindings": list(pending_observation_bindings)}
                                if pending_observation_bindings else resumed_conditioning)
                            cursor = NativeGenerationCursor.capture(generated=generated,
                                input_length=input_ids.shape[1], memory_bias=memory_bias, cache=None,
                                entropies=entropies, generator=generator, text_boundaries=text_boundaries,
                                last_text_boundary=last_text_boundary, emission_start=emission_start, token_budget=token_budget,
                                options=sampling_options, decoder=self, resumed_conditioning=retained_conditioning,
                                window_start=window_start, exact_context_tokens=exact_context_tokens,
                                exact_context_proof=exact_context_proof, pending_activity=pending_activity,
                                transfer_ultra_activity=True)
                            suspended = NativeGenerationSuspended(cursor)
                            suspended.resource_pause = error
                            raise suspended from error
                    if hasattr(self, "_ultra_native_cortical_registry"):
                        from .ultra_temporal import UltraTemporalPause, UltraTemporalCleanupError
                        from .offload import NeuralStateResourcePause
                        if isinstance(error, (UltraTemporalPause, UltraTemporalCleanupError, NeuralStateResourcePause)):
                            # The real accepted cortical frontier is transferred,
                            # not copied while allocation is already refused. A
                            # partial private candidate never becomes accepted.
                            if inference_cache is not None:
                                inference_cache.close()
                                inference_cache = None
                            if _cache_owner is not None: _cache_owner[0] = None
                            retained_conditioning = ({"memoryBias": memory_bias,
                                "observationBindings": list(pending_observation_bindings)}
                                if pending_observation_bindings else resumed_conditioning)
                            cursor = NativeGenerationCursor.capture(generated=generated,
                                input_length=input_ids.shape[1], memory_bias=memory_bias, cache=None,
                                entropies=entropies, generator=generator, text_boundaries=text_boundaries,
                                last_text_boundary=last_text_boundary, emission_start=emission_start, token_budget=token_budget,
                                options=sampling_options, decoder=self, resumed_conditioning=retained_conditioning,
                                window_start=window_start, exact_context_tokens=exact_context_tokens,
                                exact_context_proof=exact_context_proof, pending_activity=pending_activity,
                                transfer_ultra_activity=True)
                            suspended = NativeGenerationSuspended(cursor)
                            suspended.resource_pause = error
                            raise suspended from error
                    raise
            except BaseException as error:
                if exact_window_retirement is not None:
                    cleanup, exact_window_retirement = exact_window_retirement, None
                    cleanup.retire(error)
                raise
            finally:
                if exact_window_retirement is not None:
                    exact_window_retirement.retire()
            if sampled is None: break
            token, selected_log_probability, entropy_value = sampled
            if self_wait_requested():
                self.last_generation_stop_reason = "self-wait"
                break
            # The activity channel is an actual live native hidden state,
            # never response prose or a second model/backend. A Steer arriving
            # before this safe boundary cannot publish another token/action.
            if steer_check is not None and steer_check():
                self.last_generation_stop_reason = "steered"
                break
            if activity_callback is not None:
                try:
                    directive = None
                    action_id = authenticate_tool_result(fresh_tool_bindings) if fresh_tool_bindings else None
                    if action_id is not None:
                        refined = reconsider_tool_result(self.last_generation_neural_state, memory_bias, step, action_id)
                        if refined is not None:
                            directive = {"memoryBias": refined, "recomputeBeforeSpeech": True}
                        elif suspension_check is not None and suspension_check():
                            # The result and its first actual use are already
                            # retained. Resume the original sample, not a
                            # second comparison or an early external action.
                            raise NativeActivitySuspended()
                    if directive is None:
                        # Lend the real activity the exact history and public
                        # position only while evaluating this original sample.
                        try:
                            if borrow_ponder_prefix:
                                bind_ponder_prefix(generated, emission_start, input_ids.shape[1], step)
                            directive = activity_callback(self.last_generation_neural_state, step, entropy_value)
                        finally:
                            if borrow_ponder_prefix:
                                clear_ponder_prefix()
                except NativeActivitySuspended:
                    pending_activity = {"step": int(step), "token": token.detach(),
                        "logProbability": float(selected_log_probability), "entropy": float(entropy_value),
                        "speechRngState": speech_rng_state}
                    raise NativeGenerationSuspended(NativeGenerationCursor.capture(generated=generated,
                        input_length=input_ids.shape[1], memory_bias=memory_bias, cache=inference_cache,
                        entropies=entropies, generator=generator, text_boundaries=text_boundaries,
                        last_text_boundary=last_text_boundary, emission_start=emission_start, token_budget=token_budget,
                        options=sampling_options, decoder=self, resumed_conditioning=resumed_conditioning, window_start=window_start,
                        exact_context_tokens=exact_context_tokens, exact_context_proof=exact_context_proof,
                        pending_activity=pending_activity))
                except WorkingAttentionCancelled:
                    self.last_generation_stop_reason = "steered" if steer_check is not None and steer_check() else "cancelled"
                    break
                if self_wait_requested():
                    self.last_generation_stop_reason = "self-wait"
                    break
                if isinstance(directive, Mapping) and directive.get("yield") == "steered":
                    self.last_generation_stop_reason = "steered"
                    break
                if directive is True or (isinstance(directive, Mapping) and directive.get("stop") is True):
                    self.last_generation_stop_reason = "native-action-stop"
                    break
                if isinstance(directive, Mapping) and "memoryBias" in directive:
                    refined = directive["memoryBias"]
                    if not isinstance(refined, torch.Tensor) or refined.ndim not in {1, 2} or \
                            refined.shape[-1] != self.last_generation_neural_state.shape[-1] or \
                            (refined.ndim == 2 and refined.shape[0] not in {1, input_ids.shape[0]}) or \
                            refined.device != input_ids.device or not bool(torch.isfinite(refined).all()):
                        raise ValueError("native activity supplied invalid recurrent text conditioning")
                    memory_bias = refined.detach()
                    # Past KV/workspace sufficient statistics encode the old
                    # cue. Refill the exact retained prefix under the new cue;
                    # never append to a cache whose conditioning has changed.
                    if inference_cache is not None:
                        inference_cache.close()
                        inference_cache = None
                        if _cache_owner is not None: _cache_owner[0] = None
                    if directive.get("recomputeBeforeSpeech") is True:
                        if connected_standard:
                            from .standard_connected_runtime import invocation_activity
                            invocation_activity(self).internal_cycle()
                        if "standard_regional" in self._modules:
                            from .standard_regional_generation import invocation_activity
                            invocation_activity(self).internal_cycle()
                        if hasattr(self, "_ultra_native_cortical_registry"):
                            from .ultra_native_cortical_runtime import invocation_activity
                            invocation_activity(self).internal_cycle()
                        # No text, entropy entry or output-budget charge for
                        # private computation. Recompute the same real prefix
                        # under the refined cue. Restore sampling RNG so an
                        # unspoken byte is not an invisible random draw.
                        generator.set_state(speech_rng_state)
                        recompute_directions = getattr(activity_callback, "recompute_best_work_directions", None)
                        if callable(recompute_directions): recompute_directions(step)
                        yield {"step": step, "entropy": entropy_value,
                            "internal": True, "terminal": False}
                        continue
                has_best_work_wait = getattr(activity_callback, "has_best_work_wait", None)
                if callable(wait_for_best_work_action) and callable(has_best_work_wait) and has_best_work_wait():
                    # The current sample preceded the tool result. Do not
                    # expose it or advance sampling until the live owner waits.
                    generator.set_state(speech_rng_state)
                    continue
            if steer_check is not None and steer_check():
                self.last_generation_stop_reason = "steered"
                break
            await_evidence = getattr(conditioning_callback, "wait_for_evidence", None)
            if bool((token == 2).all()) and callable(await_evidence):
                # Only natural EOS waits for already requested world evidence.
                # Explicit human/native Stop was checked above and is immediate.
                adopted_while_waiting = [False]
                def service_exact_context():
                    if adopt_pending_exact(): adopted_while_waiting[0] = True
                # Only the exact-context-capable wrapper receives the keyword;
                # old providers and private candidates keep their old protocol.
                if callable(getattr(conditioning_callback, "take_exact_memory_context", None)):
                    resumed_conditioning = await_evidence(memory_bias, step, service_exact_context=service_exact_context)
                else:
                    resumed_conditioning = await_evidence(memory_bias, step)
                if adopted_while_waiting[0]:
                    if speech_rng_state is not None: generator.set_state(speech_rng_state)
                    continue
                if isinstance(resumed_conditioning, Mapping) and "memoryBias" in resumed_conditioning:
                    # The speculative EOS is not published or counted. Same
                    # exact prefix resumes under real observation conditioning.
                    continue
                resumed_conditioning = None
            # Append and publish under the exact reader's short fence. Main's
            # quiet ACK cannot race a token into the retained/published prefix.
            # No inference, external wait or generator yield owns this fence.
            with self_wait_publication() as publish:
                if not publish:
                    explicit = self_wait_superseding_control()
                    # A later human Stop/Steer wins without reopening the
                    # already acknowledged quiet publication fence. A late
                    # Suspend saves this completed prefix in the caller's
                    # existing pending-finalization Source, before learning.
                    self.last_generation_stop_reason = explicit if explicit in {"cancelled", "steered"} else "self-wait"
                    break
                generated = torch.cat([generated, token], dim=1)
                if _history_admission is not None: _history_admission.bind(generated)
                entropies.append(entropy_value)
                if text_boundaries is not None:
                    host_token = (single_token_host_read(token, text_boundaries, generated, emission_start)
                        if token_callback is not None and input_device_type != "cpu" else None)
                    wire_ids = (token.detach().cpu() if host_token is None else host_token).reshape(-1).tolist()
                    for boundary, value in zip(text_boundaries, wire_ids):
                        boundary.accept(value)
                    if all(boundary.complete for boundary in text_boundaries):
                        last_text_boundary = int(generated.shape[1])
                        if token_callback is not None:
                            emitted = generated[:, emission_start:last_text_boundary].detach().cpu() if host_token is None else host_token
                            token_callback(emitted, step, entropy_value)
                            del emitted
                        emission_start = last_text_boundary
                    del host_token, wire_ids
                elif token_callback is not None:
                    token_callback(token.detach().cpu(), step, entropies[-1])
                terminal = bool((token == 2).all())
                if terminal:
                    self.last_generation_stop_reason = "learned-boundary"
            # No pager/context scope is entered here: each caller's advance
            # owns its scope and exits it before another branch can run.
            yield {"step": step, "entropy": entropy_value,
                   "logProbability": selected_log_probability,
                   "terminal": terminal}
            if terminal:
                break
        else:
            self.last_generation_stop_reason = "token-budget"
        if text_boundaries is not None and generated.shape[1] > last_text_boundary:
            # A cooperative Stop/Steer may arrive inside a scalar. Those bytes
            # were private and un-emitted: retain exactly the valid published
            # prefix, without replacement characters or a fabricated suffix.
            dropped = int(generated.shape[1]) - last_text_boundary
            generated = generated[:, :last_text_boundary]
            entropies = entropies[:-dropped]
        return generated, entropies


# Preserve native callable/code provenance before any plugin or RSI override.
# Unknown/replaced operators retain ordinary execution, not cached side effects.
_BASIC_BEST_WORK_DECODER_METHODS = tuple((field, getattr(OmniDecoder, field), getattr(OmniDecoder, field).__code__)
    for field in ("forward", "_forward_bounded", "_generation_step_bounded", "_apply_experts"))
from .exact_prefix_reuse import register_native_pure_module as _register_pure_module, _register_canonical_pure
_paired_swiglu.bind_original_model(sys.modules[__name__])
_residual_rms.bind_original_norm(RMSNorm)
_register_pure_module(globals())
_register_canonical_pure(nn.Module, nn.ModuleList, nn.ModuleDict, nn.ParameterList,
    nn.Sequential, nn.Identity, nn.SiLU, nn.Dropout)
