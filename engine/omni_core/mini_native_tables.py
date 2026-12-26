"""CPU Mini table roles over the native paged LittleBit owners."""
from __future__ import annotations

from contextlib import contextmanager

import torch

from .acceleration import acceleration_enabled
from .basic_activity import activity_geometry
from .basic_table_layout import validate_table_declaration
from .basic_ternary_layout import MAX_SAFE_INTEGER
from .mini_littlebit import _sign
from .mini_littlebit_learning import _fake_quantized_scale, _smooth_sign
from .mini_paged_owner import MiniPagedProjection
from .offload import NeuralStateResourcePause


_TABLE_REUSE_MIN_SAMPLES = 8
_TABLE_REUSE_MAX_ENTRIES = 128


def _ids_geometry(ids):
    # Inference tensors have no version counter; nothing in this synchronous
    # table read saves or versions their original storage.
    if (type(ids) is not torch.Tensor or ids.device.type != "cpu"
            or ids.dtype not in (torch.int32, torch.int64) or ids.layout != torch.strided
            or ids.is_conj() or ids.is_neg() or any(stride < 0 for stride in ids.stride())
            or ids.numel() > MAX_SAFE_INTEGER // ids.element_size()):
        raise ValueError("Mini table IDs must use dense CPU I32/I64 storage")
    return tuple(ids.shape), ids.numel()


def _checked_ids(ids, entries):
    flat = ids.reshape(-1).to(dtype=torch.int64)
    if flat.numel() and (flat.min().item() < 0 or flat.max().item() >= entries):
        raise IndexError("Mini table index is outside its declared entries")
    return flat


def _packed_entry(projection, paths, index, *, embedding):
    rows, cols = projection.layout.rows, projection.layout.cols
    raw = projection.payload
    output = [0.0] * (cols if embedding else rows)
    for rank, u, v, h, g, latent in paths:
        for dimension in range(len(output)):
            row, col = (index, dimension) if embedding else (dimension, index)
            acc = 0.0
            for k in range(rank):
                acc += _sign(raw, u, row * rank + k) * (
                    latent[k] * (_sign(raw, v, k * cols + col) * g[col]))
            output[dimension] += h[row] * acc
    return output


def _gather_repeated_entries(projection, paths, flat, result, padding, limit, *, embedding):
    # Only positions in this gather's output, never decoded storage or an
    # owner cache. The first occurrence uses the exact reference arithmetic and cast.
    first_by_id = {}
    for sample in range(flat.numel()):
        index = flat[sample].item()
        if index == padding:
            result[sample].zero_()
            continue
        first = first_by_id.get(index)
        if first is not None:
            result[sample].copy_(result[first])
            continue
        value = _packed_entry(projection, paths, index, embedding=embedding)
        result[sample].copy_(torch.tensor(value, dtype=torch.float32, device="cpu"))
        if len(first_by_id) < limit:
            first_by_id[index] = sample


def _packed_norms(projection, paths):
    norms = torch.empty(projection.layout.cols, dtype=torch.float32, device="cpu")
    for index in range(norms.numel()):
        norm = 0.0
        for value in _packed_entry(projection, paths, index, embedding=False):
            norm += value * value
        norms[index] = norm
    return norms


def _packed_dot(projection, paths, activity):
    rows, cols = projection.layout.rows, projection.layout.cols
    raw = projection.payload
    output = [0.0] * cols
    for rank, u, v, h, g, latent in paths:
        scaled = tuple(x * scale for x, scale in zip(activity, h, strict=True))
        inner = [0.0] * rank
        for k in range(rank):
            acc = 0.0
            for i in range(rows):
                acc += _sign(raw, u, i * rank + k) * scaled[i]
            inner[k] = latent[k] * acc
        for j in range(cols):
            acc = 0.0
            for k in range(rank):
                acc += _sign(raw, v, k * cols + j) * inner[k]
            output[j] += g[j] * acc
    return torch.tensor(output, dtype=torch.float32, device="cpu")


def _paths(state):
    return (state.primary,) if state.residual is None else (state.primary, state.residual)


def _qat_gather(path, ids, *, embedding, payer=None):
    scale, sign = _fake_quantized_scale, _smooth_sign
    latent = scale(path.l)
    def contract(selected, signs):
        if payer is not None and acceleration_enabled() and torch.version.cuda and not torch.version.hip:
            from .mini_cuda_learning import qat_signed_product
            return qat_signed_product(payer, selected * latent, signs, latent=latent)
        return (selected * latent) @ signs
    if embedding:
        selected = sign(path.u.index_select(0, ids), 100.)
        return (contract(selected, sign(path.v, 100.)) * scale(path.g)
                * scale(path.h.index_select(0, ids)).unsqueeze(-1))
    selected = sign(path.v.index_select(1, ids), 100.)
    return (contract(selected.T, sign(path.u, 100.).T) * scale(path.h)
            * scale(path.g.index_select(0, ids)).unsqueeze(-1))


def _qat_column_terms(state):
    left, right = [], []
    for path in _paths(state):
        h, g, latent = map(_fake_quantized_scale, (path.h, path.g, path.l))
        left.append((_smooth_sign(path.u, 100.) * h.unsqueeze(-1)) * latent)
        right.append(_smooth_sign(path.v, 100.) * g)
    # Concatenating only the factors retains cross-path terms in the column
    # norms. For W=A@B, ||W[:,j]||² = B[:,j]ᵀ (Aᵀ A) B[:,j].
    a, b = (left[0], right[0]) if len(left) == 1 else (torch.cat(left, 1), torch.cat(right, 0))
    norms = (b * ((a.T @ a) @ b)).sum(0).clamp_min(0.)
    return a, b, norms


def _finite(result):
    if not torch.isfinite(result).all():
        raise ValueError("Mini table produced or received unrepresentable activity")
    return result


class _MiniTable(torch.nn.Module):
    def __init__(self, owner, declaration, *, kind, child):
        name, shape, _ = validate_table_declaration(declaration)
        if (type(owner) is not MiniPagedProjection or owner._name != name or owner._has_bias
                or (owner.layout.rows, owner.layout.cols) != (shape.rows, shape.columns)
                or declaration.kind != kind):
            raise ValueError("Mini table owner differs from its declared namespace, role or geometry")
        super().__init__()
        self._modules[child] = owner
        self._declaration, self._pager = declaration, owner._pager
        self.training = False

    @property
    def entries(self):
        return self._declaration.entries

    @property
    def dimensions(self):
        return self._declaration.dimensions

    @property
    def table_owner(self):
        return self.owner

    def _binding(self):
        from .mini_native_linear import mini_training_binding

        binding = mini_training_binding(self, self.table_owner)
        if binding is None and (self.training or torch.is_grad_enabled()):
            raise RuntimeError("Mini table gradients require an explicit learning scope; inference needs eval/no_grad")
        return binding

    def _reserve(self, amount, purpose, *, optional_coalesced=False):
        if not 0 < amount <= MAX_SAFE_INTEGER:
            raise ValueError("Mini table RAM request exceeds exact safe arithmetic")
        policy = self._pager.shared_resource_policy
        if optional_coalesced:
            return policy.reserve_ram(amount, purpose, _optional_coalesced=True)
        return policy.reserve_ram(amount, purpose)

    def _packed_budget(self):
        return 4096 + 160 * (self.entries + self.dimensions + sum(self.owner.layout.ranks))

    def _qat_budget(self, work):
        rank = sum(self.owner.layout.ranks)
        return 4096 + 64 * (rank * (self.entries + self.dimensions) + work)

    @contextmanager
    def _qat_read(self, binding, work, purpose):
        state, reservations = binding
        if torch.is_grad_enabled():
            from .mini_training_spill import mini_qat_operation
            with mini_qat_operation(self._pager, reservations, self._qat_budget(work), purpose):
                yield state, None
        else:
            with self._reserve(self._qat_budget(work), purpose) as lease:
                yield state, lease

    def _gather(self, ids, *, embedding, padding=None):
        binding = self._binding()
        leading, samples = _ids_geometry(ids)
        size = samples * self.dimensions
        shape = (*leading, self.dimensions)
        if binding is not None:
            work = size + samples * (2 + sum(self.owner.layout.ranks))
            with self._qat_read(binding, work, "Mini QAT table lookup") as (state, lease):
                flat = _checked_ids(ids, self.entries)
                values = _qat_gather(state.primary, flat, embedding=embedding, payer=self._pager.shared_resource_policy)
                if state.residual is not None:
                    values = values + _qat_gather(state.residual, flat, embedding=embedding, payer=self._pager.shared_resource_policy)
                if padding is not None:
                    values = values.masked_fill(flat.eq(padding).unsqueeze(-1), 0.)
                _finite(values)
                if lease is not None:
                    lease.mark_allocated(4 * size)
                return values.reshape(shape)

        budget = self._packed_budget() + 16 * samples + 5 * size
        reuse_limit = 0
        extra = 0
        if samples >= _TABLE_REUSE_MIN_SAMPLES and acceleration_enabled():
            reuse_limit = min(samples, self.entries, _TABLE_REUSE_MAX_ENTRIES)
            # Admit the bounded map, including keys, offsets and dict resizing.
            extra = 2048 + 256 * reuse_limit
            if budget > MAX_SAFE_INTEGER - extra:
                reuse_limit = extra = 0

        while True:
            admitted = False
            try:
                with self._reserve(budget + extra, "Mini packed table lookup and output",
                                   optional_coalesced=bool(extra)) as lease:
                    flat = _checked_ids(ids, self.entries)
                    result = torch.empty((samples, self.dimensions), dtype=torch.float32, device="cpu")
                    with self.owner.inference(pager=self._pager) as snapshot:
                        admitted = True
                        if samples:
                            projection = snapshot.projection
                            paths = projection._paths()
                            if reuse_limit:
                                _gather_repeated_entries(projection, paths, flat, result, padding,
                                                         reuse_limit, embedding=embedding)
                            else:
                                for sample in range(samples):
                                    index = flat[sample].item()
                                    if index == padding:
                                        result[sample].zero_()
                                    else:
                                        value = _packed_entry(projection, paths, index, embedding=embedding)
                                        result[sample].copy_(torch.tensor(value, dtype=torch.float32, device="cpu"))
                    _finite(result)
                    lease.mark_allocated(4 * size)
                    return result.reshape(shape)
            except NeuralStateResourcePause:
                # Optional scratch may block either initial admission or the
                # nested owner pin. Never replay a gather that already started.
                if not reuse_limit or admitted:
                    raise
                flat = result = None
                reuse_limit = extra = 0


class MiniNativeEmbedding(_MiniTable):
    """A row lookup; padding is always zero and has no derivative."""

    def __init__(self, owner, declaration):
        super().__init__(owner, declaration, kind="embedding", child="owner")
        self._native_core_pager = self._pager
        self._native_compute_device = torch.device("cpu")

    @property
    def num_embeddings(self):
        return self.entries

    @property
    def embedding_dim(self):
        return self.dimensions

    @property
    def padding_idx(self):
        return self._declaration.padding_index

    def forward(self, ids):
        return self._gather(ids, embedding=True, padding=self.padding_idx)


class MiniNativeColumnCodebook(_MiniTable):
    """VQ entries are columns in the canonical decoder projection."""

    def __init__(self, owner, declaration):
        super().__init__(owner, declaration, kind="column-codebook", child="projection")

    @property
    def owner(self):
        return self.projection

    @property
    def rows(self):
        return self.entries

    def forward(self, ids):
        return self._gather(ids, embedding=False)

    def scores(self, inputs):
        return self._column_read("scores", inputs)

    @torch.no_grad()
    def nearest_indices(self, inputs):
        return self._column_read("nearest", inputs)

    @torch.no_grad()
    def squared_norms(self):
        return self._column_read("norms", None)

    def _column_read(self, operation, inputs):
        from .mini_native_linear import _inference_geometry

        binding = self._binding()
        if operation == "norms":
            leading, samples = (), 0
        elif binding is None:
            leading, samples = _inference_geometry(inputs, self.dimensions)
        else:
            leading, samples = activity_geometry(inputs, self.dimensions, allow_grad=True)
        output_shape = leading if operation == "nearest" else (*leading, self.entries)
        size = self.entries if operation == "norms" else (
            samples if operation == "nearest" else samples * self.entries)
        dtype = torch.int64 if operation == "nearest" else torch.float32
        input_work = samples * self.dimensions

        if binding is not None:
            rank = sum(self.owner.layout.ranks)
            work = input_work + samples * rank + size + rank**2 + self.entries
            with self._qat_read(binding, work, "Mini QAT codebook " + operation) as (state, lease):
                result = self._qat_columns(inputs, operation, state, samples)
                if lease is not None:
                    lease.mark_allocated(result.numel() * result.element_size())
                return result.reshape(output_shape)

        with self._reserve(self._packed_budget() + 5 * input_work + 9 * size,
                           "Mini packed codebook " + operation) as lease:
            if inputs is not None:
                flat = _finite(inputs).reshape(samples, self.dimensions)
                result = torch.empty(output_shape, dtype=dtype, device="cpu")
                output = result.reshape((samples,) if operation == "nearest" else (samples, self.entries))
            with self.owner.inference(pager=self._pager) as snapshot:
                if samples or operation == "norms":
                    projection = snapshot.projection
                    paths = projection._paths()
                    norms = _finite(_packed_norms(projection, paths))
                    if operation == "norms":
                        result = norms
                    else:
                        for index in range(samples):
                            scores = _finite(_packed_dot(projection, paths, flat[index].tolist()).mul_(2.).sub_(norms))
                            if operation == "nearest":
                                output[index] = scores.argmax()
                            else:
                                output[index].copy_(scores)
            lease.mark_allocated(result.numel() * result.element_size())
            return result

    def _qat_columns(self, inputs, operation, state, samples):
        a, b, norms = _qat_column_terms(state)
        _finite(norms)
        if operation == "norms":
            return norms
        flat = _finite(inputs).reshape(samples, self.dimensions)
        if operation == "scores":
            return _finite(((flat @ a) @ b).mul(2.).sub(norms))
        result = torch.empty(samples, dtype=torch.int64, device="cpu")
        for index in range(samples):
            # Nearest needs only a single row of scores, not a dense score
            # grid across the entire spatial/temporal input.
            scores = _finite(((flat[index] @ a) @ b).mul_(2.).sub_(norms))
            result[index] = scores.argmax()
        return result
