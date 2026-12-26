"""Measured same-law Basic projection routing, not whole-brain migration.

Original radix3/g128 bytes stay on their actual CPU owner. Independent
samples/output coordinates may run together; every reduction stays ordered
on one F64-capable device. No cross-device sum or floating learned master is
introduced. Timings include this exact dispatch, framing, transfer and return.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from pathlib import Path
import os
import threading
import weakref

import torch

from .basic_projection_regions import projection_window, accumulate_f64_window
from .basic_native_kernel import BASIC_SCRATCH_BYTES, require_basic_kernel_success
from .cooperative_projection import (_GpuRunner, _physical, _optional_identity, _projection_interface,
    ProjectionRetirementPending, _sync)
from .measured_cooperative_search import MeasuredCooperativeSearch, CandidateUnavailable
from .operation_auto_registry import PRIVATE_OPERATION


_WINDOW_COLUMNS = 256
_CONTROL_BYTES = 128 * 1024
_LAW = "basic3-original-order-f64-accumulate-f32-bias-f32-v1"
_KEY = object()
_CONTROLLERS = weakref.WeakSet()
_LIVE_BASIC_BEST_WORK = ContextVar("omni_live_basic_best_work_cpu_weights", default=None)


def measured_basic_enabled(policy):
    return not PRIVATE_OPERATION.get() and _measured_basic_policy_enabled(policy)


def _measured_basic_policy_enabled(policy):
    if getattr(policy, "_cooperative_basic_projection_auto", False) is not True:
        return False
    from .regional_execution import _ACTIVE_REGIONAL
    if _ACTIVE_REGIONAL.get() is not None:
        return False
    manager = getattr(policy, "device_resources", None)
    if manager is None or (manager.settings.get("regionalExecution") or {}).get("enabled") is True:
        return False
    provider = getattr(manager, "regional_execution_provider", None)
    if callable(provider) and provider().get("active") is True:
        return False
    from .trusted_backend_extensions import current_backend_fingerprint
    return current_backend_fingerprint() is None


@contextmanager
def warm_basic_best_work_scope(brain, domain, request, flags):
    """Authorize reuse on this real forward only, never tuning or a new owner."""
    from .basic_native_factory import basic_brain_binding
    from .best_work_controls import BestWorkControlFlags
    from .generation_forward import NativeForwardRequest

    if (type(flags) is not BestWorkControlFlags or flags.brain is not brain or not flags.current()
            or type(request) is not NativeForwardRequest or request.decoder is not brain.decoder
            or domain.policy is not brain.resource_policy or domain._thread != threading.get_ident()
            or basic_brain_binding(domain)[0] is not brain):
        yield
        return
    token = _LIVE_BASIC_BEST_WORK.set((domain, request, flags))
    try: yield
    finally: _LIVE_BASIC_BEST_WORK.reset(token)


def _warm_basic_best_work_source_current(source, owner):
    scope = _LIVE_BASIC_BEST_WORK.get()
    if scope is None or not PRIVATE_OPERATION.get(): return False
    domain, request, flags = scope
    from .basic_native_factory import basic_domain_for_module
    from .generation_invocation import current_generation_invocation

    return (request.running and not request.done and not request.closed and not flags.computation_stopped()
        and flags.brain.decoder is request.decoder and flags.brain.resource_policy is domain.policy is owner._policy
        and current_generation_invocation() is request.invocation and domain._thread == threading.get_ident()
        and vars(request).get("_native_pure_delta_consumer") is None and vars(request).get("_native_staged_readout_capture") is None
        and source._operation == "forward" and source._learning_step is None and domain._learning_step is None
        and basic_domain_for_module(owner) is domain and _measured_basic_policy_enabled(owner._policy))


def _selected_projection_rows(manager):
    topology = manager.topology()
    from .native_auto_placement import projection_allocations
    selections = projection_allocations(manager, topology)
    rows = {row["id"]: row for row in topology["devices"]}
    for selection in selections:
        if selection.get("enabled") is True:
            identifier = selection.get("deviceId")
            row = rows.get(identifier)
            if row is None or _projection_interface(row):
                yield identifier, row


def _check(cancelled):
    if cancelled():
        raise InterruptedError("Basic measured projection cancelled")


def _finite(value):
    flat = value.reshape(-1)
    for start in range(0, flat.numel(), 65536):
        if not bool(torch.isfinite(flat[start:start + 65536]).all().item()):
            raise ValueError("Basic measured projection refuses nonfinite activity/output")


def _same_output(left, right):
    return (type(left) is torch.Tensor and type(right) is torch.Tensor
        and left.dtype == right.dtype == torch.float32 and left.device.type == right.device.type == "cpu"
        and left.shape == right.shape
        and torch.equal(left.contiguous().view(torch.int32), right.contiguous().view(torch.int32)))


def _window_values(window, device, values):
    return tuple(window.keep(value.to(device=device, copy=True)) for value in values)


def _device_term(window, device, accumulator, activity, codes, scales, span, transpose, cancelled):
    """All native references live in this completed frame or its window."""
    saved = len(window.values)
    try:
        incoming, packed, shared = _window_values(window, device, (activity.contiguous(),
            codes[span.code_start:span.code_start + span.code_bytes],
            scales[span.scale_start:span.scale_start + span.scale_bytes]))
        accumulate_f64_window(accumulator, incoming, packed, shared, span, transpose=transpose, cancelled=cancelled)
    finally:
        # Torch stream ownership orders retirement after queued work. The
        # enclosing window synchronizes before its grant can be released.
        del window.values[saved:]


def _device_region(window, device, activity, buffers, layout, operation, first, end, cancelled):
    batch = activity.shape[0]
    outgoing = end - first
    accumulator = window.keep(torch.zeros((batch, outgoing), dtype=torch.float64, device=device))
    codes, scales = buffers["_basic_codes"], buffers["_basic_scales_le"]
    if operation == "forward":
        for row in range(first, end):
            for column in range(0, layout.columns, _WINDOW_COLUMNS):
                _check(cancelled)
                take = min(_WINDOW_COLUMNS, layout.columns - column)
                span = projection_window(layout.weights.count, row * layout.columns + column, take)
                _device_term(window, device, accumulator[:, row - first:row - first + 1],
                    activity[:, column:column + take], codes, scales, span, False, cancelled)
    else:
        for row in range(layout.rows):
            for column in range(first, end, _WINDOW_COLUMNS):
                _check(cancelled)
                take = min(_WINDOW_COLUMNS, end - column)
                span = projection_window(layout.weights.count, row * layout.columns + column, take)
                _device_term(window, device, accumulator[:, column - first:column - first + take],
                    activity[:, row:row + 1], codes, scales, span, True, cancelled)
    result = window.keep(accumulator.to(dtype=torch.float32))
    if operation == "forward" and layout.bias:
        for row in range(first, end):
            _check(cancelled)
            saved = len(window.values)
            try:
                bias_accumulator = window.keep(torch.zeros((batch, 1), dtype=torch.float64, device=device))
                span = projection_window(layout.bias_stream.count, row, 1)
                ones = torch.ones((batch, 1), dtype=torch.float32)
                _device_term(window, device, bias_accumulator, ones, buffers["_basic_bias_codes"],
                    buffers["_basic_bias_scales_le"], span, False, cancelled)
                bias = window.keep(bias_accumulator.to(dtype=torch.float32))
                result[:, row - first:row - first + 1].add_(bias)
            finally:
                del window.values[saved:]
    _finite(result)
    output = result.to(device="cpu", copy=True)
    _sync(device)
    _check(cancelled)
    return output


def _native_device_region(window, device, activity, buffers, layout, operation, first, end, cancelled):
    from .optional_packed_kernels import _optional_native_dispatch
    # Transport is allowed; arithmetic may not silently leave an optional
    # SDK's native dispatch key, including inside registered composites.
    with _optional_native_dispatch(device, strict_composites=True):
        return _device_region(window, device, activity, buffers, layout, operation, first, end, cancelled)


@dataclass(frozen=True)
class BasicF64Capability:
    identity: tuple
    law: str = _LAW
    key: object = _KEY


class _RamWorkingSet:
    """Original pre-return custody; a lost admission ACK is never guessed away."""
    def __init__(self, controller, amount, purpose, *, metadata=False):
        self.controller, self.policy = controller, controller.policy
        self.amount, self.purpose, self.metadata = amount, purpose, metadata
        self.lease, self.unknown, self.closed = None, True, False
        controller.pending_ram.append(self)

    def admit(self):
        try:
            self.lease = self.policy.reserve_ram(self.amount, self.purpose)
            self.unknown = False
            return self
        except BaseException as error:
            from .offload import ResourcePolicy, _PolicyResourceLease
            from .shared_resource_ledger import SharedAllocationLease
            trace = error.__traceback__
            while trace is not None:
                frame = trace.tb_frame
                if (frame.f_code is ResourcePolicy.reserve_ram.__code__ and frame.f_locals.get("self") is self.policy
                        and frame.f_locals.get("estimated_bytes") == self.amount
                        and frame.f_locals.get("operation") == self.purpose):
                    raw = frame.f_locals.get("lease")
                    if type(raw) is SharedAllocationLease and raw.ledger is self.policy.shared_ledger:
                        self.lease = _PolicyResourceLease(raw, self.purpose, frame.f_locals.get("status", {}))
                        self.unknown = False
                    break
                trace = trace.tb_next
            # Keep the admitted token/holder, not an unnecessary strong
            # back-reference from this operation frame to its traceback.
            frame = trace = None
            from .basic_batch_snapshot import _known_ram_refusal
            if _known_ram_refusal(error, self.policy):
                self.unknown = False
                self.release()
            raise

    def release(self):
        if self.closed:
            return
        if self.unknown:
            raise ProjectionRetirementPending(self, RuntimeError("Basic measured RAM admission return fate is unknown"))
        if self.lease is not None:
            self.lease.release()
            self.lease = None
        self.closed = True
        self.controller.pending_ram.remove(self)


class BasicF64Runner(_GpuRunner):
    """The generic byte window supplies custody, never numerical authority."""
    def execute_region(self, activity, buffers, layout, operation, first, end, cancelled):
        if self.row.get("projectionOnly") is True:
            raise CandidateUnavailable("this graph-only runtime has no Basic original-order F64 packed contract")
        if self.device == "mps":
            raise CandidateUnavailable("MPS has no native F64 tensor path for Basic's existing accumulation law")
        if self.device.startswith("npu:") and os.environ.get("TORCH_NPU_FALLBACK_CPU_DISABLE") != "1":
            raise CandidateUnavailable("Basic native NPU requires CPU fallback disabled before SDK import")
        _check(cancelled)
        outgoing = end - first
        amount = activity.shape[0] * (outgoing * 12 + _WINDOW_COLUMNS * 4 + 64) + 2 * 1024 * 1024
        try:
            return self.run_owned(amount, lambda window: _native_device_region(window, self.device, activity,
                buffers, layout, operation, first, end, cancelled), cleanup_files=(__file__,
                str(Path(__file__).with_name("basic_projection_regions.py")),
                str(Path(__file__).with_name("basic_optional_kernels.py"))))
        except BaseException as error:
            if getattr(error, "retirement_owner", None) is not None:
                raise
            from .optional_packed_kernels import NativePackedKernelNotQualified
            message = str(error).lower()
            unsupported = isinstance(error, (NotImplementedError, NativePackedKernelNotQualified)) or (isinstance(error, (RuntimeError, TypeError))
                and any(word in message for word in ("float64", "double"))
                and any(word in message for word in ("not support", "unsupported", "not implement", "cannot convert")))
            if unsupported or getattr(error, "cooperative_projection_capacity_denied", False):
                unavailable = CandidateUnavailable("Basic native F64 region is unavailable: " + str(error))
                unavailable.basic_capacity_denied = getattr(error, "cooperative_projection_capacity_denied", False)
                raise unavailable from error
            raise

    def qualify_basic(self, identity, cancelled):
        if type(self.receipt) is BasicF64Capability and self.receipt.key is _KEY and self.receipt.identity == identity:
            return
        if self.device == "mps" or self.row.get("projectionOnly") is True:
            # These are explicit law/interface refusals, not claims that byte
            # storage or a vendor label qualifies arithmetic.
            self.execute_region(None, None, None, None, 0, 0, cancelled)
        from .basic_ternary_layout import BasicOwnerLayout
        from .basic_ternary_codec import iter_pack_trits, iter_pack_scales
        layout = BasicOwnerLayout(3, 73, True)
        trits = [1 if index % 73 < 3 else (index * 7 + index // 9) % 3 - 1 for index in range(layout.weights.count)]
        gains = [.5, 1.5]
        buffers = {"_basic_codes": torch.tensor(list(b"".join(iter_pack_trits(trits, len(trits)))), dtype=torch.uint8),
            "_basic_scales_le": torch.tensor(list(b"".join(iter_pack_scales(gains, 2))), dtype=torch.uint8),
            "_basic_bias_codes": torch.tensor(list(b"".join(iter_pack_trits([1, -1, 0], 3))), dtype=torch.uint8),
            "_basic_bias_scales_le": torch.tensor(list(b"".join(iter_pack_scales([.125], 1))), dtype=torch.uint8)}
        activity = torch.zeros((3, 73), dtype=torch.float32)
        activity[0, :3] = torch.tensor([2. ** 52, 1., -2. ** 52], dtype=torch.float32)
        activity[1, 0] = 1. + 2. ** -20
        activity[2, 0] = 2. ** -148
        gradient = torch.tensor([[2. ** 24, 1., -2. ** 24], [.5, -.25, .125]], dtype=torch.float32)
        expected = torch.empty((3, 3), dtype=torch.float32)
        adjoint = torch.empty((2, 73), dtype=torch.float32)
        for sample in range(3):
            for row in range(3):
                total = 0.0
                for column in range(73):
                    ordinal = row * 73 + column
                    total += float(activity[sample, column]) * trits[ordinal] * gains[ordinal // 128]
                expected[sample, row] = total
        expected.add_(torch.tensor([[.125, -.125, 0.]], dtype=torch.float32))
        for sample in range(2):
            for column in range(73):
                total = 0.0
                for row in range(3):
                    ordinal = row * 73 + column
                    total += float(gradient[sample, row]) * trits[ordinal] * gains[ordinal // 128]
                adjoint[sample, column] = total
        actual = self.execute_region(activity, buffers, layout, "forward", 0, 3, cancelled)
        actual_adjoint = self.execute_region(gradient, buffers, layout, "input-adjoint", 0, 73, cancelled)
        if not _same_output(actual, expected) or not _same_output(actual_adjoint, adjoint):
            raise CandidateUnavailable("Basic packed F64 projection/adjoint failed its original CPU numerical contract")
        tiny = torch.zeros((1, 73), dtype=torch.float32)
        tiny[0, 0] = -2. ** -149
        no_bias = BasicOwnerLayout(3, 73, False)
        expected_tiny = torch.tensor([[float(tiny[0, 0]) * gains[(row * 73) // 128] for row in range(3)]], dtype=torch.float32)
        actual_tiny = self.execute_region(tiny, buffers, no_bias, "forward", 0, 3, cancelled)
        if not _same_output(actual_tiny, expected_tiny):
            raise CandidateUnavailable("Basic F64 output conversion changed subnormal/signed-zero CPU semantics")
        narrow = BasicOwnerLayout(3, 1, False)
        narrow_buffers = {"_basic_codes": torch.tensor(list(b"".join(iter_pack_trits([1, 1, 1], 3))), dtype=torch.uint8),
            "_basic_scales_le": torch.tensor(list(b"".join(iter_pack_scales([1.], 1))), dtype=torch.uint8)}
        narrow_gradient = torch.tensor([[2. ** 52, 1., -2. ** 52]], dtype=torch.float32)
        narrow_result = self.execute_region(narrow_gradient, narrow_buffers, narrow, "input-adjoint", 0, 1, cancelled)
        if not _same_output(narrow_result, torch.tensor([[1.]], dtype=torch.float32)):
            raise CandidateUnavailable("Basic input adjoint did not preserve the original 53-bit accumulator")
        self.receipt = BasicF64Capability(identity)


def _cpu_region(functions, activity, buffers, layout, operation, first, end, cancelled):
    _check(cancelled)
    width = layout.rows if operation == "forward" else layout.columns
    output = torch.empty((activity.shape[0], width), dtype=torch.float32)
    scratch = torch.empty((BASIC_SCRATCH_BYTES // 4,), dtype=torch.int32)
    function = functions[1] if operation == "forward" else functions[2]
    require_basic_kernel_success(function(activity.data_ptr(), activity.numel(), buffers["_basic_codes"].data_ptr(),
        layout.weights.code_bytes, buffers["_basic_scales_le"].data_ptr(), layout.weights.scale_bytes,
        activity.shape[0], layout.columns, layout.rows, output.data_ptr(), output.numel(), scratch.data_ptr(), BASIC_SCRATCH_BYTES))
    if operation == "forward" and layout.bias:
        bias = torch.empty_like(output)
        ones = torch.ones((activity.shape[0], 1), dtype=torch.float32)
        spec = layout.bias_stream
        require_basic_kernel_success(functions[1](ones.data_ptr(), ones.numel(), buffers["_basic_bias_codes"].data_ptr(),
            spec.code_bytes, buffers["_basic_bias_scales_le"].data_ptr(), spec.scale_bytes,
            activity.shape[0], 1, layout.rows, bias.data_ptr(), bias.numel(), scratch.data_ptr(), BASIC_SCRATCH_BYTES))
        output.add_(bias)
        _finite(output)
    _check(cancelled)
    return output[:, first:end]


class BasicMeasuredProjection:
    def __init__(self, owner):
        self.owner, self.policy = owner, owner._policy
        self.runners, self.known, self.pending_ram = {}, set(), []
        self.search = MeasuredCooperativeSearch(reserve_ram=self._reserve_metadata)
        self.lock, self.executor, self.closed = threading.RLock(), None, False
        self.executor_retiring = False
        self.active_source = None
        self.cpu_worker_image = None
        self.last = None
        self.qualifications, self.rejections = {}, {}
        _CONTROLLERS.add(self)

    def __deepcopy__(self, memo):
        return None  # A fork never inherits live device/thread/RAM authority.

    def __reduce_ex__(self, protocol):
        return type(None), ()

    def identity(self, *, read_only=False):
        from .shared_resource_ledger import SharedQuotaPause
        manager = self.policy.device_resources
        explicit = {row["deviceId"] for row in manager.settings.get("allocations", ())}
        owner = self.policy.shared_resource_owner_id
        candidates, bindings = [], []
        for identifier, row in _selected_projection_rows(manager):
            if row is None:
                if identifier in self.known:
                    raise RuntimeError("a selected Basic projection accelerator disappeared")
                continue
            name = row["executionDevice"]
            grant = None
            if not row.get("projectionOnly"):
                try:
                    grant = self.policy.shared_ledger.device_grant(owner, name)
                except SharedQuotaPause as error:
                    # Fresh discovery may outrun Main's grant. Do not stage on
                    # an unadmitted implicit default, or hide a lost selection.
                    if (identifier in explicit or identifier in self.known
                            or error.status != {"owner": owner, "executionDevice": name, "deviceGrantVerified": False}):
                        raise
                    continue
            if grant is not None and (grant["device_id"] != row["id"] or grant["memory_group_id"] != row["memoryGroupId"]):
                raise RuntimeError("Basic projection Main grant no longer matches its physical device")
            if not read_only:
                self.known.add(identifier)
            bindings.append((_physical(row), _optional_identity(row), None if grant is None else tuple(sorted(grant.items()))))
            candidates.append(row)
        return (1, _LAW, str(torch.__version__), tuple(bindings)), candidates

    def _reserve_metadata(self, amount, purpose):
        return _RamWorkingSet(self, amount, purpose, metadata=True).admit()

    def _retire_ram(self, *, all_windows=False):
        for window in tuple(self.pending_ram):
            if all_windows or not window.metadata or window.unknown:
                window.release()

    def settle(self):
        self._retire_executor()
        for runner in self.runners.values():
            runner._retire()
        self._retire_ram()

    def _retire_executor(self):
        if self.executor is None or not self.executor_retiring:
            return
        try:
            self.executor.shutdown(wait=True)
        except BaseException as error:
            raise ProjectionRetirementPending(self, error) from error
        self.executor, self.executor_retiring = None, False

    def _dispatch(self, source, activity, functions, buffers, layout, operation, plan, axis, binding, cancelled):
        source.require()
        if not measured_basic_enabled(self.policy) or self.identity()[0] != binding:
            raise RuntimeError("Basic measured projection physical/Main binding changed")
        _check(cancelled)
        batch = activity.shape[0]
        outgoing = layout.rows if operation == "forward" else layout.columns
        result = torch.empty((batch, outgoing), dtype=torch.float32)
        stopped = threading.Event()
        def stop():
            return stopped.is_set() or cancelled()
        def task(piece):
            name, first, end = piece
            b0, b1 = (first, end) if axis == "samples" else (0, batch)
            r0, r1 = (0, outgoing) if axis == "samples" else (first, end)
            incoming = activity[b0:b1].contiguous()
            with torch.no_grad():
                if name == "cpu":
                    value = _cpu_region(functions, incoming, buffers, layout, operation, r0, r1, stop)
                else:
                    runner = self.runners[name]
                    runner.qualify_basic(self.qualifications[name], stop)
                    value = runner.execute_region(incoming, buffers, layout, operation, r0, r1, stop)
                if value.dtype != torch.float32 or value.device.type != "cpu" or tuple(value.shape) != (b1 - b0, r1 - r0):
                    raise RuntimeError("Basic measured projection returned another CPU output ABI")
                result[b0:b1, r0:r1].copy_(value)
        if len(plan) == 1:
            task(plan[0])
        else:
            if self.executor is not None and self.executor._max_workers < len(plan):
                self.executor_retiring = True
                self._retire_executor()
            if self.executor is None:
                self.executor = ThreadPoolExecutor(max_workers=len(plan), thread_name_prefix="omni-basic-projection")
            futures = []
            try:
                for piece in plan:
                    futures.append(self.executor.submit(copy_context().run, task, piece))
                pending = set(futures)
                while pending:
                    _done, pending = wait(pending, timeout=.016, return_when=FIRST_COMPLETED)
                    for future in _done: future.result()
                    _check(cancelled)
            except BaseException as operation:
                stopped.set()
                for future in futures: future.cancel()
                # submit() may enqueue work and then fail before returning
                # its Future (for example while starting another thread).
                # Join the actual executor too, not only returned Futures.
                self.executor_retiring = True
                try: self._retire_executor()
                except BaseException as cleanup:
                    cleanup.operation_error = operation
                    raise cleanup from operation
                wait(futures)
                raise
        source.require()
        if not measured_basic_enabled(self.policy) or self.identity()[0] != binding:
            raise RuntimeError("Basic measured projection authority changed during dispatch")
        _check(cancelled)
        return result

    def execute(self, source, activity, output, cancelled, *, cpu_targets=None, reuse_only=False):
        with self.lock:
            from .basic_packed_owner import BasicReadSource
            if (type(source) is not BasicReadSource or source._identity() is not self.owner
                    or self.owner.__dict__.get("_basic_measured_projection") is not self
                    or self.owner._policy is not self.policy):
                raise TypeError("Basic measured routing requires its actual original read owner")
            if self.closed or self.active_source is not None:
                raise RuntimeError("Basic measured projection cannot replace an active/closed owner")
            if reuse_only and (cpu_targets is None or self.cpu_worker_image is None or not self.search.states
                    or self.runners or self.executor_retiring or any(not window.metadata or window.unknown for window in self.pending_ram)
                    or not _warm_basic_best_work_source_current(source, self.owner)):
                return False
            self.active_source = source
            stopped = None
            cpu_weight_attempt = False
            try:
                source.require()
                if reuse_only:
                    try:
                        binding, rows = self.identity(read_only=True)
                    except InterruptedError:
                        raise
                    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
                        return False  # Refused before touching any output: ordinary Basic owns the next attempt.
                else:
                    binding, rows = self.identity()
                if reuse_only and rows:
                    return False  # Never admit or choose an accelerator from a private branch.
                if not rows:
                    if not reuse_only:
                        self.last = {"selectionScope": "cpu-only-no-alternative", "eligibleDevices": ["cpu"],
                            "selectedDevices": ["cpu"], "complete": True, "numericalLaw": _LAW,
                            "wholeBrainSpeedMeasured": False, "precisionChanged": False}
                    if cpu_targets is not None:
                        from .basic_cpu_worker_projection import try_basic_cpu_weight
                        cpu_weight_attempt = True
                        if reuse_only:
                            def worker_binding():
                                return (self.identity(read_only=True)[0] if _warm_basic_best_work_source_current(source, self.owner) else None)
                            handled = try_basic_cpu_weight(self, source, activity, output, cpu_targets, binding, cancelled,
                                _RamWorkingSet, warm_binding=worker_binding)
                        else:
                            handled = try_basic_cpu_weight(self, source, activity, output, cpu_targets, binding, cancelled, _RamWorkingSet)
                        if handled:
                            return "cpu-weight-only"
                    return False
                for row in rows:
                    name = row["executionDevice"]
                    runner = self.runners.get(name)
                    if runner is None or _physical(runner.row) != _physical(row):
                        if runner is not None: runner.close()
                        self.runners[name] = BasicF64Runner(self.policy, row)
                layout, operation = self.owner.layout, source._operation
                batch = source._geometry[1]
                outgoing = layout.rows if operation == "forward" else layout.columns
                if batch == 0:
                    return False
                # Row partitions may stage one independent CPU transfer tile
                # per device simultaneously; do not budget a single tile for
                # an arbitrarily large selected-device cohort.
                amount = (_CONTROL_BYTES * (len(rows) + 2) + batch * outgoing * 64
                    + batch * _WINDOW_COLUMNS * 16 * (len(rows) + 1))
                try:
                    _RamWorkingSet(self, amount, "Basic measured projection result/coordination working set").admit()
                except RuntimeError as error:
                    if getattr(error, "retirement_owner", None) is None and getattr(error, "status", {}).get("memoryPressure") is True:
                        self.last = {"selectionScope": "incumbent-calibration-admission-deferred", "complete": False}
                        return False
                    raise
                library = self.owner._load_kernel(source)
                functions = self.owner._kernel_targets(library)
                buffers = dict(self.owner._canonical())
                incoming = activity.reshape(batch, layout.columns if operation == "forward" else layout.rows)
                eligible = []
                unavailable = {}
                for row, frame in zip(rows, binding[-1]):
                    source.require()
                    name = row["executionDevice"]
                    identity = (_LAW, str(torch.__version__), frame)
                    prior = self.rejections.get(name)
                    if prior is not None and prior[0] == identity:
                        unavailable[name] = prior[1]
                        continue
                    try:
                        self.runners[name].qualify_basic(identity, cancelled)
                    except CandidateUnavailable as error:
                        unavailable[name] = str(error)
                        if not getattr(error, "basic_capacity_denied", False):
                            self.rejections[name] = identity, str(error)
                        continue
                    source.require()
                    self.qualifications[name] = identity
                    self.rejections.pop(name, None)
                    eligible.append(name)
                names = ("cpu", *eligible)
                if not eligible:
                    self.last = {"selectionScope": "only-original-law-incumbent", "eligibleDevices": ["cpu"],
                        "consideredDevices": ["cpu", *(row["executionDevice"] for row in rows)],
                        "unavailableDevices": unavailable, "selectedDevices": ["cpu"], "complete": True,
                        "numericalLaw": _LAW, "wholeBrainSpeedMeasured": False, "precisionChanged": False}
                    return False
                key = (_LAW, operation, batch, layout.rows, layout.columns, layout.bias)
                value = self.search.execute(key=key, binding=binding, names=names, incumbent="cpu",
                    extents={"samples": batch, "rows": outgoing},
                    run=lambda plan, axis, cancel: self._dispatch(source, incoming, functions, buffers, layout,
                        operation, plan, axis, binding, cancel), matches=_same_output, cancelled=cancelled,
                    validate=lambda: measured_basic_enabled(self.policy) and self.identity()[0] == binding)
                output.copy_(value.reshape(output.shape))
                del value
                source.require()
                self.owner._kernel_targets(library)
                self.last = self.search.status(key)
                self.last["numericalLaw"] = _LAW
                self.last["consideredDevices"] = ["cpu", *(row["executionDevice"] for row in rows)]
                self.last["unavailableDevices"] = unavailable
                return True
            except InterruptedError as error:
                stopped = error
                if cpu_weight_attempt:
                    error.basic_cpu_worker_source = source
                raise
            finally:
                try:
                    self.settle()
                except BaseException as cleanup:
                    if stopped is None or getattr(stopped, "basic_cpu_worker_source", None) is not source:
                        raise
                    stopped.basic_cpu_worker_cleanup_error = cleanup
                    stopped.basic_cpu_worker_retirement_owner = self
                    raise stopped from cleanup
                finally:
                    self.active_source = None

    def close(self):
        with self.lock:
            if self.active_source is not None:
                raise RuntimeError("Basic measured projection retains its active original source")
            if self.executor is not None:
                self.executor_retiring = True
            self.settle()
            for runner in self.runners.values(): runner.close()
            self.search.close()
            self.cpu_worker_image = None
            self._retire_ram(all_windows=True)
            self.closed = True
            _CONTROLLERS.discard(self)


def maybe_measured_basic_projection(source, activity, output, *, cpu_targets=None):
    from .acceleration import acceleration_enabled
    if not acceleration_enabled():
        return False
    owner = source._identity()
    if PRIVATE_OPERATION.get():
        controller = owner.__dict__.get("_basic_measured_projection")
        if type(controller) is not BasicMeasuredProjection or cpu_targets is None or _LIVE_BASIC_BEST_WORK.get() is None:
            return False
        from .graph_npu_projection import _projection_cancelled
        return controller.execute(source, activity, output, _projection_cancelled(owner._policy),
            cpu_targets=cpu_targets, reuse_only=True)
    if not measured_basic_enabled(owner._policy):
        return False
    controller = owner.__dict__.get("_basic_measured_projection")
    if controller is None:
        controller = BasicMeasuredProjection(owner)
        owner.__dict__["_basic_measured_projection"] = controller
    from .graph_npu_projection import _projection_cancelled
    handled = controller.execute(source, activity, output, _projection_cancelled(owner._policy), cpu_targets=cpu_targets)
    owner._policy.__dict__["_basic_measured_projection_status"] = controller.last
    return handled


def basic_measured_projection_status(policy):
    value = policy.__dict__.get("_basic_measured_projection_status")
    return dict(value) if isinstance(value, dict) else None


def close_basic_measured_projection(policy):
    for controller in tuple(_CONTROLLERS):
        if controller.policy is policy:
            controller.close()
            if controller.owner.__dict__.get("_basic_measured_projection") is controller:
                controller.owner.__dict__["_basic_measured_projection"] = None
    policy.__dict__.pop("_basic_measured_projection_status", None)


def basic_measured_runtime_binding(policy):
    """Read-only candidate/runtime/source closure, never a saved grant.

    Timing plans are ephemeral. Every route implements the same exact CPU
    law, so replay binds that law and its actual implementation/interfaces,
    not volatile free bytes or a persisted optimizer choice.
    """
    if not measured_basic_enabled(policy):
        return None
    manager = policy.device_resources
    from .optional_packed_kernels import _sdk_identity
    candidates = []
    for _identifier, row in _selected_projection_rows(manager):
        if row is None:
            continue
        runtime = (list(_sdk_identity(row["executionDevice"], row))
            if row.get("backend") in {"npu", "tpu", "lpu", "xpu"} and not row.get("projectionOnly") else
            [str(torch.__version__), torch.version.cuda, torch.version.hip, row.get("projectionRuntime")])
        candidates.append({"executionDevice": row["executionDevice"], "physical": list(_physical(row)),
            "runtime": runtime, "qualification": "owned-original-law-f64-probe-required-before-use"})
    candidates.sort(key=lambda item: item["executionDevice"])
    from .execution_compatibility import _digest
    directory = Path(__file__).parent
    sources = ("basic_execution_state.py", "basic_measured_projection.py", "basic_projection_regions.py",
        "basic_optional_execution.py", "basic_optional_kernels.py", "basic_packed_owner.py",
        "cooperative_projection.py", "cooperative_projection_plans.py", "measured_cooperative_search.py",
        "accelerator_storage.py", "optional_packed_kernels.py", "optional_projection_library.py",
        "operation_auto_registry.py", "basic_cpu_worker_kernel.py", "basic_cpu_worker_projection.py",
        "kernels/basic_radix3_workers.cpp", "kernels/basic_radix3.cpp")
    return {"format": "omni-basic-measured-projection-runtime", "version": 1,
        "canonicalActivityBackend": "cpu", "numerics": _LAW, "precisionChanged": False,
        "partitionLaw": "independent-samples-or-output-coordinates-no-cross-device-sums",
        "candidates": candidates, "sourceHashes": {name: _digest(directory / name) for name in sources}}


__all__ = ["BasicMeasuredProjection", "BasicF64Runner", "BasicF64Capability",
    "measured_basic_enabled", "maybe_measured_basic_projection", "basic_measured_projection_status",
    "close_basic_measured_projection", "basic_measured_runtime_binding"]
