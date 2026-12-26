"""Channel-first convolution on Mini's real factor and separate FP16 bias pages."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import math
from time import perf_counter_ns

import torch

from .basic_convolution_layout import BasicConvolutionGeometry, validate_convolution_declaration
from .acceleration import acceleration_enabled
from .mini_littlebit_learning import _fake_quantized_scale, _smooth_sign
from .mini_native_kernel import installed_mini_cpu_kernel
from .mini_paged_owner import MiniPagedProjection
from .offload import NeuralStateResourcePause


_MAX_CPU_CALIBRATION_WORK = 2_000_000


@dataclass(frozen=True, slots=True)
class _ConvCpuTrial:
    signature: tuple
    exact: bool
    enabled: bool
    reference: tuple[int, ...]
    candidate: tuple[int, ...]


class _NativeConvRefused(RuntimeError):
    pass


def _geometry(declaration, activity, *, learning):
    # Do not require a mutation counter: inference-mode tensors are valid
    # CPU activity and are not cached by this synchronous evaluator.
    if (type(activity) is not torch.Tensor or activity.device.type != "cpu"
            or activity.dtype != torch.float32 or activity.layout != torch.strided
            or activity.is_conj() or activity.is_neg() or (activity.requires_grad and not learning)
            or any(stride < 0 for stride in activity.stride())):
        raise ValueError("Mini convolution requires dense CPU F32 activity")
    if activity.ndim != declaration.dimensions + 2 or activity.shape[1] != declaration.in_channels:
        raise ValueError("Mini convolution needs its original channel-first activity geometry")
    return BasicConvolutionGeometry(declaration, activity.shape[0], tuple(activity.shape[2:]))


def _block_positions(geometry, columns):
    d = geometry.declaration
    taps = d.kernel_count
    group_rows = d.out_channels // d.groups * (taps if d.transposed else 1)
    return max(1, min(32, 16384 // max(taps, columns, group_rows)))


def _admission(geometry, layout, block, *, learning):
    d = geometry.declaration
    taps, cols, ranks = d.kernel_count, layout.cols, sum(layout.ranks)
    group_rows = layout.rows // d.groups
    source_size = math.prod(geometry.input_shape if d.transposed else geometry.output_shape)
    # Input may need a contiguous copy. Cover finite scans, output assembly,
    # bounded patch and scatter buffers, and the Python scalars of packed rows.
    common = (16 * geometry.input_elements + 32 * geometry.output_elements
              + 96 * (d.out_channels + taps + min(block, source_size) * (taps + cols + group_rows + ranks))
              + 4096)
    if not learning:
        return common + 64 * (len(layout.ranks) * (layout.rows + cols) + ranks)
    # Autograd retains the bounded tiles, so admit their aggregate storage
    # and bookkeeping before creating any of them, not only the current tile.
    tiles = geometry.batch * d.groups * ((source_size + block - 1) // block)
    graph = (64 * geometry.batch * d.groups * source_size * (taps + cols + group_rows + ranks)
             + 32768 * tiles + 64 * ranks * (layout.rows + cols + 1))
    return common + graph


def _locations(start, stop, taps, source, target, d):
    """Flat input gather or output scatter coordinates for one spatial tile."""
    position = torch.arange(start, stop, device="cpu", dtype=torch.int64)
    tap = taps
    indices = torch.zeros((stop - start, taps.numel()), device="cpu", dtype=torch.int64)
    valid = torch.ones_like(indices, dtype=torch.bool)
    extent = 1
    for axis in range(d.dimensions - 1, -1, -1):
        coordinate = ((position % source[axis])[:, None] * d.stride[axis]
                      + (tap % d.kernel_size[axis])[None, :] * d.dilation[axis] - d.padding[axis])
        valid &= (coordinate >= 0) & (coordinate < target[axis])
        indices += coordinate.clamp_(0, target[axis] - 1) * extent
        position = position // source[axis]
        tap = tap // d.kernel_size[axis]
        extent *= target[axis]
    return indices, valid


def _apply_geometry(activity, geometry, apply, bias, block, *, learning):
    d = geometry.declaration
    ins, outs = geometry.input_shape, geometry.output_shape
    in_size, out_size = math.prod(ins), math.prod(outs)
    in_group, out_group = d.in_channels // d.groups, d.out_channels // d.groups
    source, target = (ins, outs) if d.transposed else (outs, ins)
    source_size = in_size if d.transposed else out_size
    taps = d.kernel_count
    if not torch.isfinite(activity).all():
        raise ValueError("Mini convolution activity must be finite")
    if geometry.batch == 0:
        result = activity.new_empty((0, d.out_channels, out_size))
        if learning:
            # Preserve zero gradients for an empty batch without visiting any
            # spatial positions, including zero factor gradients.
            columns = in_group if d.transposed else in_group * taps
            result = result + apply(activity.reshape(0, columns), 0, 1).sum()
    else:
        activity = activity.reshape(geometry.batch, d.in_channels, in_size)
        tap_positions = torch.arange(taps, dtype=torch.int64, device="cpu")
        batches = []
        for batch in activity:
            groups = []
            for group in range(d.groups):
                planes = batch[group * in_group:(group + 1) * in_group]
                rows = out_group * (taps if d.transposed else 1)
                first = group * rows
                # Packed inference keeps the scalar reference's binary64
                # overlap accumulation. A single contribution can overflow
                # F32 even though the final sum is finite and representable.
                output = activity.new_zeros((out_group, out_size),
                    dtype=activity.dtype if learning else torch.float64) if d.transposed else None
                pieces = []
                for start in range(0, source_size, block):
                    stop = min(source_size, start + block)
                    indices, valid = _locations(start, stop, tap_positions, source, target, d)
                    if d.transposed:
                        projected = apply(planes[:, start:stop].T, first, first + rows)
                        values = projected.reshape(stop - start, out_group, taps).transpose(0, 1)
                        values = values.masked_fill(~valid, 0).reshape(out_group, -1)
                        output.index_add_(1, indices.flatten(), values)
                    else:
                        patch = planes[:, indices].transpose(0, 1).masked_fill(~valid[:, None, :], 0)
                        pieces.append(apply(patch.reshape(stop - start, in_group * taps), first, first + rows).T)
                groups.append(output if d.transposed else torch.cat(pieces, dim=1))
            batches.append(torch.cat(groups, dim=0))
        result = torch.stack(batches)
    if bias is not None:
        result = result + bias.reshape(1, d.out_channels, 1)
    if not learning:
        result = result.to(dtype=activity.dtype)
    if not torch.isfinite(result).all():
        raise ValueError("Mini convolution produced an unrepresentable activation")
    return result.reshape(geometry.batch, d.out_channels, *outs)


def _packed_contraction(projection):
    paths = projection._paths()

    def apply(patches, first, stop):
        # Reuse decoded scales, but read sign codes from the packed stream.
        # Only a single position block's activity and output ever expand.
        output = [projection._forward_rows(paths, row, first, stop) for row in patches.tolist()]
        return torch.tensor(output, dtype=torch.float64, device="cpu")

    return apply


def _native_contraction(projection, kernel):
    layout = projection.layout

    def apply(patches, first, stop):
        if first != 0 or stop != layout.rows:
            raise _NativeConvRefused("Mini native CPU convolution requires the whole factor row range")
        output = kernel.project(layout, projection.payload, patches.tolist())
        if output is None:
            raise _NativeConvRefused("Mini native CPU convolution tile was refused")
        # Keep binary64 through bias and transposed overlap, as in stock.
        return torch.tensor(output, dtype=torch.float64, device="cpu")

    return apply


def _qat_contraction(state, payer=None):
    paths = []
    for path in (state.primary, state.residual):
        if path is not None:
            h, g, latent = map(_fake_quantized_scale, (path.h, path.g, path.l))
            paths.append((h, g, latent, _smooth_sign(path.u, 100.), _smooth_sign(path.v, 100.)))

    def apply(patches, first, stop):
        rows = slice(first, stop)
        result = None
        for h, g, latent, u, v in paths:
            if payer is not None and torch.version.cuda and not torch.version.hip and acceleration_enabled():
                from .mini_cuda_learning import qat_signed_product
                inner = qat_signed_product(payer, patches * g, v.T)
                contribution = qat_signed_product(payer, inner * latent, u[rows].T) * h[rows]
            else:
                contribution = ((((patches * g) @ v.T) * latent) @ u[rows].T) * h[rows]
            result = contribution if result is None else result + contribution
        return result

    return apply


class MiniNativeConvolution(torch.nn.Module):
    """Ordinary convolution geometry with no dense parameter or reconstructed filter."""

    def __init__(self, owner, declaration, bias_owner=None):
        super().__init__()
        name, layout, _ = validate_convolution_declaration(declaration)
        if (type(owner) is not MiniPagedProjection or owner._name != name or owner._has_bias
                or (owner.layout.rows, owner.layout.cols) != (layout.rows, layout.columns)):
            raise ValueError("Mini convolution requires its declared bias-free factor owner")
        if declaration.bias != (bias_owner is not None):
            raise ValueError("Mini convolution bias requires its declared separate FP16 owner")
        if bias_owner is not None:
            from .mini_paged_vector import MiniPagedVector

            if (type(bias_owner) is not MiniPagedVector or bias_owner._pager is not owner._pager
                    or bias_owner._name != declaration.bias_owner_name or bias_owner.length != declaration.out_channels):
                raise ValueError("Mini convolution has a different separate FP16 bias owner")
        self.owner, self.bias_owner, self._pager = owner, bias_owner, owner._pager
        self._declaration = declaration
        self._mini_conv_trial = None
        self.has_bias = declaration.bias
        for field in ("dimensions", "transposed", "in_channels", "out_channels", "groups",
                      "kernel_size", "stride", "padding", "dilation", "output_padding", "padding_mode"):
            setattr(self, field, getattr(declaration, field))
        self.training = False

    @property
    def convolution_owner(self):
        return self.owner

    def _packed_cpu(self, activity, geometry, source, bias, bias_revision, block, kernel):
        def stock():
            return _apply_geometry(activity, geometry, _packed_contraction(source.projection), bias, block, learning=False)

        if kernel is None:
            return stock()

        projection = source.projection
        signature = (source.revision, bias_revision, projection.layout, geometry, tuple(activity.stride()), block,
            kernel.identity, id(kernel.forward), type(kernel).project.__code__,
            _apply_geometry.__code__, _packed_contraction.__code__, _native_contraction.__code__,
            _locations.__code__, type(projection)._paths.__code__, type(projection)._forward_rows.__code__,
            torch.get_num_threads(), torch.get_num_interop_threads())

        def candidate():
            return _apply_geometry(activity, geometry, _native_contraction(projection, kernel), bias, block, learning=False)

        prior = self._mini_conv_trial
        if prior is not None and prior.signature == signature:
            if prior.enabled:
                try:
                    return candidate()
                except (_NativeConvRefused, ValueError, OverflowError):
                    self._mini_conv_trial = _ConvCpuTrial(signature, False, False, prior.reference, prior.candidate)
            return stock()

        ordinary_ns, candidate_ns = [], []
        result = None
        for order in ((False, True), (True, False)):
            for optimized in order:
                started = perf_counter_ns()
                if optimized:
                    try:
                        alternate = candidate()
                    except (_NativeConvRefused, ValueError, OverflowError):
                        self._mini_conv_trial = _ConvCpuTrial(signature, False, False, tuple(ordinary_ns), tuple(candidate_ns))
                        return result if result is not None else stock()
                    candidate_ns.append(perf_counter_ns() - started)
                else:
                    result = stock()
                    ordinary_ns.append(perf_counter_ns() - started)
            if not torch.equal(result.contiguous().view(torch.uint8), alternate.contiguous().view(torch.uint8)):
                break
        else:
            enabled = all(0 < new < .95 * old for old, new in zip(ordinary_ns, candidate_ns, strict=True))
            self._mini_conv_trial = _ConvCpuTrial(signature, True, enabled, tuple(ordinary_ns), tuple(candidate_ns))
            return result
        self._mini_conv_trial = _ConvCpuTrial(signature, False, False, tuple(ordinary_ns), tuple(candidate_ns))
        # Calibration always serves the original result, even on a win.
        # Ordinary errors still escape if stock could not produce a result.
        return result

    def forward(self, activity, output_size=None):
        from .mini_native_linear import mini_training_binding

        if output_size is not None:
            raise ValueError("Mini explicit convolution output_size is unsupported")
        state = mini_training_binding(self)
        learning = state is not None
        if not learning and (self.training or torch.is_grad_enabled()):
            raise RuntimeError("Mini convolution gradients require an explicit learning scope; inference needs eval/no_grad")
        geometry = _geometry(self._declaration, activity, learning=learning)
        block = _block_positions(geometry, self.owner.layout.cols)
        size = _admission(geometry, self.owner.layout, block, learning=learning)
        policy = self._pager.shared_resource_policy
        if learning:
            if not torch.is_grad_enabled() or activity.is_inference():
                raise RuntimeError("Mini convolution learning requires live gradient-enabled activity")
            factors, grants = state
            bias_state = None if self.bias_owner is None else mini_training_binding(self, self.bias_owner)[0]
            from .mini_training_spill import mini_qat_operation
            with mini_qat_operation(self._pager, grants, size, "Mini convolution QAT graph admission"):
                bias = None
                if bias_state is not None:
                    from .mini_paged_vector import mini_qat_vector

                    bias = mini_qat_vector(bias_state)
                with torch.autocast(device_type="cpu", enabled=False):
                    return _apply_geometry(activity, geometry, _qat_contraction(factors, policy), bias, block, learning=True)
        kernel, extra = None, 0
        if acceleration_enabled() and self.groups == 1 and geometry.batch:
            layout = self.owner.layout
            positions = math.prod(geometry.input_shape if self.transposed else geometry.output_shape)
            work = geometry.batch * positions * sum(layout.ranks) * (layout.rows + layout.cols)
            if work <= _MAX_CPU_CALIBRATION_WORK:
                kernel = installed_mini_cpu_kernel()
                if kernel is not None:
                    extra = 24 * geometry.output_elements + 160 * block * (layout.rows + layout.cols) + 65536
        try:
            reservation = policy.reserve_ram(size + extra, "Mini packed convolution activity and output", _optional_coalesced=kernel is not None)
        except NeuralStateResourcePause as error:
            if kernel is None or getattr(error, "retirement_owner", None) is not None:
                raise
            kernel = None
            reservation = policy.reserve_ram(size, "Mini packed convolution activity and output")
        with reservation as lease, ExitStack() as scopes:
            source = scopes.enter_context(self.owner.inference(pager=self._pager))
            bias = bias_revision = None
            if self.bias_owner is not None:
                snapshot = scopes.enter_context(self.bias_owner.inference(pager=self._pager))
                bias = torch.tensor(snapshot.values, dtype=torch.float32, device="cpu")
                bias_revision = snapshot.revision
            result = self._packed_cpu(activity, geometry, source, bias, bias_revision, block, kernel)
            lease.mark_allocated(result.numel() * result.element_size())
            return result
