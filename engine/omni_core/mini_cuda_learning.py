"""Bounded, exact LittleBit training contractions under the live RCC grant.

The CPU pager still owns FP32 masters, autograd saves, RNG and publication.
Only a finite, exactly representable signed sum can move to a different
reduction tree. No cuBLAS workspace, TF32 conversion or device autograd graph.
"""
from __future__ import annotations

import math
import torch

from .acceleration import acceleration_enabled


_TILE = 4 * 1024 * 1024  # FP32 elements, at most 16 MiB scratch.


def _exact_signed_sum(latent):
    """Each product is ±latent[k]. Bound every possible FP32 partial sum."""
    # The producer supplies the rounded FP16 scales in FP32, never the
    # master values. Convert a single rank vector, not a sample by rank grid.
    unit, magnitude = 1, 0
    for value in latent.detach().tolist():
        if not math.isfinite(value) or abs(value) > 65504:
            return False
        numerator, denominator = abs(value).as_integer_ratio()
        if denominator > 1 << 24:
            return False
        if denominator > unit:
            magnitude *= denominator // unit
            unit = denominator
        magnitude += numerator * (unit // denominator)
        if magnitude > 1 << 24:
            return False
    return magnitude != 0


def _exact_rows(left):
    """Prove a common grid for non-table activations without copying a full batch."""
    # A general FP32 activation will usually fail this cheap prefix check.
    # A bipolar vector times FP16 channel scales can pass. Never quantize
    # an activation to make it eligible.
    prefix = left.detach()[0, :16]
    if not _exact_signed_sum(prefix):
        return False
    block_rows = max(1, 65536 // left.shape[1])
    for block in left.detach().split(block_rows):
        maximum = float(block.abs().max())
        if not math.isfinite(maximum) or maximum > 65504:
            return False
        if maximum:
            exponent = math.frexp(maximum)[1] + (left.shape[1] - 1).bit_length() - 24
            unit = math.ldexp(1., max(-24, exponent))
            if not torch.equal((block / unit).round_().mul_(unit), block):
                return False
    return True


def _contract(left, right, rows):
    output = left.new_empty((left.shape[0], right.shape[1]))
    scratch = left.new_empty((rows, left.shape[1], right.shape[1]))
    for start in range(0, left.shape[0], rows):
        chunk = left[start:start + rows]
        block = scratch[:len(chunk)]
        torch.mul(chunk.unsqueeze(2), right.unsqueeze(0), out=block)
        torch.sum(block, dim=1, out=output[start:start + rows])
    return output


class _GatherProduct(torch.autograd.Function):
    """Keep the CPU mm adjoints, including the transposed-weight product order."""

    @staticmethod
    def forward(ctx, left, right, product):
        ctx.left_t = left.stride() == (1, left.shape[0])
        ctx.right_t = right.stride() == (1, right.shape[0])
        ctx.save_for_backward(left, right)
        return product

    @staticmethod
    def backward(ctx, derivative):
        left, right = ctx.saved_tensors
        a = b = None
        if ctx.needs_input_grad[0]:
            a = (right @ derivative.T).T if ctx.left_t else derivative @ right.T
        if ctx.needs_input_grad[1]:
            b = (derivative.T @ left).T if ctx.right_t else left.T @ derivative
        return a, b, None


def _run(payer, amount, operation):
    from .mini_cuda_chat_authority import mini_cuda_chat_runner, selected_mini_cuda_chat_grant
    from .cooperative_projection import ProjectionRetirementPending

    # A regional selection is not authority over an arbitrary local table.
    if (getattr(payer, "_mini_regional_projection", None) is not None
            or getattr(payer, "_mini_regional_cuda_projection_cohort", None) is not None
            or getattr(payer, "_mini_training_spill_budget", None) is not None):
        return None
    grant = selected_mini_cuda_chat_grant(payer)
    if grant is None or grant["shared_with_ram"] or amount > grant["ceiling"]:
        return None
    runner = mini_cuda_chat_runner(payer)
    if runner is None:
        return None

    def compute(window):
        if window.native.grant != grant:
            raise RuntimeError("Mini CUDA learning grant changed")
        with torch.cuda.device(runner.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Mini CUDA learning cannot borrow a captured stream")
            return operation(window, runner.device)

    try:
        result = runner.run_owned(amount, compute, cleanup_files=(__file__,))
    except (ProjectionRetirementPending, InterruptedError):
        raise
    except (ValueError, RuntimeError, OSError, MemoryError) as error:
        if runner.pending or getattr(error, "retirement_owner", None) is not None:
            raise
        return None
    finally:
        if not runner.pending:
            runner.close()
    return result if selected_mini_cuda_chat_grant(payer) == grant else None


def qat_signed_product(payer, activity, signs, *, latent=None):
    """Only for the hard ±1 SmoothSign right operand of a real QAT call.

    For a table the caller has already multiplied the selected signs by
    latent. Other projections supply the actual FP32 activations instead.
    """
    if (payer is None or not acceleration_enabled() or not torch.version.cuda or torch.version.hip
            or activity.ndim < 2 or not activity.numel() or signs.ndim != 2
            or not activity.is_contiguous() and not (activity.ndim == 2 and activity.T.is_contiguous())
            or not signs.is_contiguous() and not signs.T.is_contiguous()):
        return activity @ signs
    left = activity.reshape(-1, activity.shape[-1])
    if (left.shape[1] != signs.shape[0]
            or left.dtype != torch.float32 or signs.dtype != torch.float32
            or left.device.type != "cpu" or signs.device.type != "cpu"
            or not len(left) or not 0 < signs.numel() <= _TILE
            or torch.is_autocast_enabled("cpu") or torch.get_float32_matmul_precision() != "highest" or not torch.is_grad_enabled()
            or (latent is not None and (latent.numel() > 8192 or not _exact_signed_sum(latent)))
            or (latent is None and (left.shape[1] > 65536 or len(left) * signs.numel() < 65536
                                    or not _exact_rows(left)))):
        return activity @ signs
    rows = min(len(left), _TILE // signs.numel())
    count = left.numel() + signs.numel() * (1 + rows) + len(left) * signs.shape[1]

    def operation(window, device):
        a, b = (window.keep(value.detach().to(device)) for value in (left, signs))
        result = window.keep(_contract(a, b, rows))
        return result.cpu()

    actual = _run(payer, count * 4 + 2 * 1024 * 1024, operation)
    if actual is None:
        return activity @ signs
    return _GatherProduct.apply(left, signs, actual).reshape(*activity.shape[:-1], signs.shape[1])
