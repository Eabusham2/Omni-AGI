"""Teacher-free trainable LittleBit paths for Mini, independent of the existing brain.

Architecture and initialization follow LittleBit (arXiv:2506.13771), sections
3.1–3.3 and Appendix B.2. The caller owns the task loss and optimizer. Neither
forward nor backward constructs the equivalent dense weight.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class MiniQATPath:
    """Trainable row, column and latent scales, and pre-SmoothSign factors."""

    h: torch.Tensor
    g: torch.Tensor
    l: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor

    def __post_init__(self) -> None:
        if self.u.ndim != 2 or self.v.ndim != 2:
            raise ValueError("LittleBit factors must be matrices")
        rows, rank = self.u.shape
        right_rank, cols = self.v.shape
        if (
            min(rows, cols, rank) < 1
            or rank != right_rank
            or self.h.shape != (rows,)
            or self.g.shape != (cols,)
            or self.l.shape != (rank,)
        ):
            raise ValueError("LittleBit factor and scale shapes do not match")
        if not self.u.is_floating_point() or any(
            (value.dtype, value.device) != (self.u.dtype, self.u.device)
            for value in self.parameters()
        ):
            raise ValueError("LittleBit factors and scales must share a floating dtype and device")

    def parameters(self) -> Iterator[torch.Tensor]:
        yield from (self.h, self.g, self.l, self.u, self.v)


@dataclass(frozen=True, slots=True)
class MiniQATLinear:
    primary: MiniQATPath
    residual: MiniQATPath | None = None
    bias: torch.Tensor | None = None
    scale_group: int = 1

    def __post_init__(self) -> None:
        path = self.primary
        if (type(self.scale_group) is not int or self.scale_group not in (1, 4)
                or self.scale_group == 4 and self.residual is not None):
            raise ValueError("Mini QAT grouped scales require a single path and groups of four")
        if self.residual is not None and (
            self.residual.h.shape != path.h.shape
            or self.residual.g.shape != path.g.shape
            or self.residual.u.dtype != path.u.dtype
            or self.residual.u.device != path.u.device
        ):
            raise ValueError("LittleBit primary and residual dimensions, dtype and device must match")
        if self.bias is not None and (
            self.bias.shape != path.h.shape
            or self.bias.dtype != path.u.dtype
            or self.bias.device != path.u.device
        ):
            raise ValueError("LittleBit bias must match the output shape, dtype and device")

    def parameters(self) -> Iterator[torch.Tensor]:
        yield from self.primary.parameters()
        if self.residual is not None:
            yield from self.residual.parameters()
        if self.bias is not None:
            yield self.bias


def binary_sign(x: torch.Tensor) -> torch.Tensor:
    """Return the packed-sign convention: x >= 0 is +1, otherwise -1."""
    return (x >= 0).to(dtype=x.dtype).mul_(2).sub_(1)


def _smooth_sign(x: torch.Tensor, alpha: float) -> torch.Tensor:
    proxy = torch.tanh(alpha * x)
    # The forward correction is exactly zero, but its derivative is tanh's.
    return binary_sign(x) + (proxy - proxy.detach())


def _rounded_scale(x: torch.Tensor) -> torch.Tensor:
    rounded = x.detach().to(torch.float16).to(x.dtype)
    if not torch.isfinite(rounded).all():
        raise ValueError("Mini scales and biases must fit finite FP16")
    return rounded


def _fake_quantized_scale(x: torch.Tensor) -> torch.Tensor:
    # Forward sees exactly the published scale, backward updates the master.
    return _rounded_scale(x) + (x - x.detach())


def _path_scales(path, scale_group=1):
    if scale_group == 1:
        return tuple(map(_fake_quantized_scale, (path.h, path.g, path.l)))
    # The first FP32 slot is the group's only trainable coefficient. Repeating
    # its rounded value sums the gradients from every covered row/column.
    return (*(_fake_quantized_scale(values[::scale_group]).repeat_interleave(scale_group)[:values.numel()]
               for values in (path.h, path.g)), _fake_quantized_scale(path.l))


def _apply_path(x: torch.Tensor, path: MiniQATPath, alpha: float, scale_group=1, payer=None) -> torch.Tensor:
    v = _smooth_sign(path.v, alpha)
    u = _smooth_sign(path.u, alpha)
    h, g, latent = _path_scales(path, scale_group)
    if payer is not None and torch.version.cuda and not torch.version.hip:
        from .mini_cuda_learning import qat_signed_product
        inner = qat_signed_product(payer, x * g, v.T)
        return qat_signed_product(payer, inner * latent, u.T) * h
    return ((((x * g) @ v.T) * latent) @ u.T) * h


def littlebit_linear(
    x: torch.Tensor, state: MiniQATLinear, *, alpha: float = 100.0, _payer=None,
) -> torch.Tensor:
    """Apply hard signs in two contractions per path, with SmoothSign gradients."""
    path = state.primary
    if not x.ndim or x.shape[-1] != path.g.numel():
        raise ValueError("LittleBit input feature dimension does not match")
    if x.device != path.u.device or x.dtype != path.u.dtype:
        raise ValueError("LittleBit input dtype and device must match its factors")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("SmoothSign alpha must be finite and positive")
    y = _apply_path(x, path, alpha, state.scale_group, _payer)
    if state.residual is not None:
        y = y + _apply_path(x, state.residual, alpha, payer=_payer)
    if state.bias is not None:
        y = y + _fake_quantized_scale(state.bias)
    return y


@dataclass(frozen=True, slots=True)
class TiledWeight:
    """A repeatable finite tile reader; dtype/device specify the output parameter storage.

    ``read_tile(row_slice, col_slice)`` receives two bounded, nonempty slices.
    Initialization copies one tile at a time to CPU for its decomposition.
    The reader is not retained by the returned factors.
    """

    rows: int
    cols: int
    read_tile: Callable[[slice, slice], torch.Tensor]
    dtype: torch.dtype = torch.float32
    device: torch.device | str = "cpu"

    def __post_init__(self) -> None:
        if any(type(size) is not int or size < 1 for size in (self.rows, self.cols)):
            raise ValueError("LittleBit weight dimensions must be positive integers")
        if not callable(self.read_tile) or not self.dtype.is_floating_point:
            raise ValueError("LittleBit weight source must provide floating tiles")
        object.__setattr__(self, "device", torch.device(self.device))


def _source_product(
    source: TiledWeight, rhs: torch.Tensor, transpose: bool,
    tile_rows: int, tile_cols: int,
) -> torch.Tensor:
    result = rhs.new_zeros((source.cols if transpose else source.rows, rhs.shape[1]))
    for r in range(0, source.rows, tile_rows):
        rs = slice(r, min(source.rows, r + tile_rows))
        for c in range(0, source.cols, tile_cols):
            cs = slice(c, min(source.cols, c + tile_cols))
            block = source.read_tile(rs, cs)
            if (
                not isinstance(block, torch.Tensor)
                or block.shape != (rs.stop - rs.start, cs.stop - cs.start)
                or not block.is_floating_point()
            ):
                raise ValueError("LittleBit source returned an invalid tile")
            block = block.to(device="cpu", dtype=rhs.dtype)
            if not torch.isfinite(block).all():
                raise ValueError("LittleBit source tile contains a nonfinite value")
            if transpose:
                result[cs].addmm_(block.T, rhs[rs])
            else:
                result[rs].addmm_(block, rhs[cs])
            del block
    return result


def _magnitude_rank_one(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # values is feature-by-rank, not the original dense layer.
    left, singular, right = torch.linalg.svd(values.abs(), full_matrices=False)
    root = singular[0].sqrt()
    return left[:, 0].abs() * root, right[0].abs() * root


def _dual_svid_path(
    source: TiledWeight, rank: int, product: Callable[[torch.Tensor, bool], torch.Tensor],
    generator: torch.Generator, dtype: torch.dtype,
) -> MiniQATPath:
    # Use a deterministic randomized range finder; cap oversampling so a
    # genuinely reduced rank doesn't incidentally stage a full dense weight.
    limit = min(source.rows, source.cols)
    width = min(rank + 8, limit - 1) if rank < limit else rank
    omega = torch.randn((source.cols, width), generator=generator, dtype=dtype, device="cpu")
    q = torch.linalg.qr(product(omega, False), mode="reduced").Q
    # A power iteration improves separation near the truncation boundary.
    z = torch.linalg.qr(product(q, True), mode="reduced").Q
    q = torch.linalg.qr(product(z, False), mode="reduced").Q
    small_u, singular, vh = torch.linalg.svd(product(q, True).T, full_matrices=False)
    left = q @ small_u[:, :rank]
    right = vh[:rank]
    # Fix the usual singular-vector sign ambiguity by the largest left entry.
    pivots = left.abs().argmax(dim=0, keepdim=True)
    signs = binary_sign(left.gather(0, pivots).flatten())
    root = singular[:rank].sqrt()
    u = left * (root * signs)
    v = (root * signs)[:, None] * right
    if singular[0] == 0:
        # Exactly zero effective weight without zeroing all multiplicative
        # paths: the first observed loss can update the dormant latent scales.
        return MiniQATPath(u.new_ones(source.rows), v.new_ones(source.cols), u.new_zeros(rank), u, v)
    h, lu = _magnitude_rank_one(u)
    g, lv = _magnitude_rank_one(v.T)
    return MiniQATPath(h, g, lu * lv, u, v)


@torch.no_grad()
def dual_svid_initialize(
    weight: torch.Tensor | TiledWeight,
    primary_rank: int,
    *,
    residual_rank: int = 0,
    bias: torch.Tensor | None = None,
    seed: int = 0,
    tile_rows: int = 256,
    tile_cols: int = 256,
) -> MiniQATLinear:
    """Initialize SVD signs/scales on a bounded CPU sketch and implicit residual.

    Only tiled source blocks and thin projection/factor matrices are formed;
    the caller may supply tiles without ever allocating the original matrix.
    Reproducibility is for a fixed input, seed, tile layout and CPU backend.
    """
    if isinstance(weight, torch.Tensor):
        if weight.ndim != 2 or not weight.is_floating_point():
            raise ValueError("LittleBit weight must be a floating-point matrix")
        source = TiledWeight(
            *weight.shape, lambda rows, cols: weight[rows, cols], weight.dtype, weight.device,
        )
    elif isinstance(weight, TiledWeight):
        source = weight
    else:
        raise ValueError("LittleBit weight must be a tensor or tiled source")
    limit = min(source.rows, source.cols)
    if type(primary_rank) is not int or not 1 <= primary_rank <= limit:
        raise ValueError("LittleBit primary rank is out of bounds")
    if type(residual_rank) is not int or not 0 <= residual_rank <= limit:
        raise ValueError("LittleBit residual rank is out of bounds")
    if any(type(size) is not int or size < 1 for size in (tile_rows, tile_cols)):
        raise ValueError("LittleBit tile dimensions must be positive integers")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("LittleBit seed must be an unsigned 64-bit integer")
    if bias is not None and (
        bias.shape != (source.rows,)
        or bias.dtype != source.dtype
        or bias.device != source.device
        or not torch.isfinite(bias).all()
    ):
        raise ValueError("LittleBit bias must be finite and match the output shape, dtype and device")
    # Do not read one complete tile even for small, genuinely matrix-shaped sources.
    if tile_rows >= source.rows and tile_cols >= source.cols:
        if source.rows >= source.cols and source.rows > 1:
            tile_rows = (source.rows + 1) // 2
        elif source.cols > 1:
            tile_cols = (source.cols + 1) // 2

    dtype = torch.float64 if source.dtype == torch.float64 else torch.float32
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def source_product(rhs: torch.Tensor, transpose: bool) -> torch.Tensor:
        return _source_product(source, rhs, transpose, tile_rows, tile_cols)

    def trainable(path: MiniQATPath) -> MiniQATPath:
        return MiniQATPath(*(
            value.to(dtype=source.dtype, device=source.device).contiguous().requires_grad_()
            for value in path.parameters()
        ))

    primary = trainable(_dual_svid_path(source, primary_rank, source_product, generator, dtype))
    residual = None
    if residual_rank:
        # Subtract the primary in projected space, using its actual stored
        # values (including any rounding on conversion to the target dtype).
        h, g, l, u, v = (value.to(device="cpu", dtype=dtype) for value in primary.parameters())
        h, g, l = map(_rounded_scale, (h, g, l))
        left = (h[:, None] * binary_sign(u)) * l
        right = binary_sign(v) * g

        def residual_product(rhs: torch.Tensor, transpose: bool) -> torch.Tensor:
            result = source_product(rhs, transpose)
            if transpose:
                return result.addmm_(right.T, left.T @ rhs, alpha=-1)
            return result.addmm_(left, right @ rhs, alpha=-1)

        residual = trainable(_dual_svid_path(source, residual_rank, residual_product, generator, dtype))
    return MiniQATLinear(primary, residual, None if bias is None else bias.detach().clone().requires_grad_())
