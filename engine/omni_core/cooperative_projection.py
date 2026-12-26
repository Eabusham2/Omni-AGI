"""Measured, same-brain Standard I8 projection cooperation.

Independent output rows, samples, or byte-aligned columns are partitioned. Learned packed
bytes, quantization, I64 accumulation, the CPU result and ordinary gradients
stay unchanged. GPU arithmetic here is a closed operator capability, not a
claim of whole-brain CUDA/ROCm support. Unselected devices are never probed.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import concurrent.futures.thread as _cpu_row_executor_module
import concurrent.futures._base as _cpu_row_futures_base
from contextvars import copy_context
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import ctypes
import json
import os
import re
import statistics
import sys
import threading
import time
import types
import weakref
from pathlib import Path

import torch

from .operation_auto_registry import PRIVATE_OPERATION
from .packed_native_kernel import is_original_standard_i8_operator
from .accelerator_storage import optional_allocator_limit, synchronize_optional_device, optional_device_snapshot
from . import execution_instrumentation as _cpu_row_instrumentation
from . import packed_native_kernel as _cpu_row_native


class _ReceiptKey:
    __slots__ = ("__weakref__",)


VERSION = 1
_KEY = _ReceiptKey()
_CONTROL = 65536
_GROWTH = 8 * 1024 * 1024
_OPTIONAL = frozenset({"npu", "tpu", "lpu", "xpu"})
_QUEUED_CUDA = "native-packed-queued"
_GRAPH_CUDA = "native-packed-graph"
_PINNED_UPLOAD_MAX = 64 * 1024 * 1024
_CPU_WORKER_STACK = 8 * 1024 * 1024
# This is an optional calibration threshold, never a neural work/output cap.
# The unchanged 64-row decode tiles normally do not amortize joined workers
# and real RCC transactions; leave their existing direct CPU hint untouched.
_CPU_ROW_MIN_WORK = 8 * 1024 * 1024
# The original packed-I8 SIMD path shares each weight decode across four
# prompt samples. Prefill candidates must not split one of those tiles.
_CPU_PROMPT_TILE = 4
_CPU_ROW_KEY = object()
_CPU_ROW_GET_FRAME = sys._getframe
_LINUX_CPU_TOPOLOGY = Path("/sys/devices/system/cpu")
# The no-argument Python wrapper can reset a nonzero default on supported
# CPython releases. The C-API getter is read-only and keeps the GIL; do not
# call the setter or recast the shared pythonapi function's signature.
try:
    _CPU_ROW_STACK_GET = (ctypes.PYFUNCTYPE(ctypes.c_size_t)(("PyThread_get_stacksize", ctypes.pythonapi))
        if sys.implementation.name == "cpython" else None)
except InterruptedError:
    raise
except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
    _CPU_ROW_STACK_GET = None
_CPU_ROW_CALLBACKS_CLEAR = _cpu_row_instrumentation.python_callbacks_clear
_CPU_ROW_CODE_TREE = _cpu_row_instrumentation.callback_code_tree
_CPU_ROW_CALLBACK_BINDINGS = tuple((name, value, value.__code__) for name, value in
    vars(_cpu_row_instrumentation).items()
    if type(value) is types.FunctionType and value.__module__ == _cpu_row_instrumentation.__name__)


def _cpu_row_python_callbacks_clear(function):
    frame = None
    try:
        if (_CPU_ROW_CODE_ROOTS is None or _Controller is not _CPU_ROW_CONTROLLER
                or sys._getframe is not _CPU_ROW_GET_FRAME
                or type(_CPU_ROW_GET_FRAME) is not types.BuiltinFunctionType or _CPU_ROW_GET_FRAME.__self__ is not sys
                or not is_original_standard_i8_operator(function)
                or any(getattr(_cpu_row_instrumentation, name, None) is not original
                    or original.__code__ is not code for name, original, code in _CPU_ROW_CALLBACK_BINDINGS)
                or any(globals().get(name) is not original or original.__code__ is not code
                    for name, original, code in _CPU_ROW_FUNCTION_BINDINGS)
                or any(vars(_CPU_ROW_CONTROLLER).get(name) is not original or original.__code__ is not code
                    or getattr(original, "__wrapped__", None) is not wrapped
                    or wrapped is not None and wrapped.__code__ is not wrapped_code
                    for name, original, code, wrapped, wrapped_code in _CPU_ROW_METHOD_BINDINGS)
                or any(getattr(_cpu_row_native, name, None) is not original
                    or getattr(original, "__code__", None) is not code
                    or getattr(original, "__wrapped__", None) is not wrapped
                    or wrapped is not None and wrapped.__code__ is not wrapped_code
                    for name, original, code, wrapped, wrapped_code in _CPU_ROW_NATIVE_BINDINGS)
                or any(getattr(torch.no_grad, name, None) is not original or original.__code__ is not code
                    for name, original, code in _CPU_ROW_GRAD_BINDINGS)
                or any(vars(owner).get(name) is not original or original.__code__ is not code
                    for owner, name, original, code in _CPU_ROW_EXTERNAL_BINDINGS)):
            return False
        callers = []
        frame = _CPU_ROW_GET_FRAME(1)
        for _ in range(32):
            if frame is None: break
            callers.append(frame.f_code)
            frame = frame.f_back
        if frame is not None: return False
        codes = _CPU_ROW_CODE_TREE((*_CPU_ROW_CODE_ROOTS, *callers))
        return codes is not None and _CPU_ROW_CALLBACKS_CLEAR(codes, include_future_threads=True)
    except InterruptedError:
        raise
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False
    finally:
        del frame


def _cpu_row_worker_binding():
    """The stack default and exact affinity inherited by a new worker."""
    try:
        if _CPU_ROW_STACK_GET is None: return None
        affinity = None if not hasattr(os, "sched_getaffinity") else tuple(sorted(os.sched_getaffinity(0)))
        stack = _CPU_ROW_STACK_GET()
        if type(stack) is not int or stack < 0: return None
        return stack, affinity
    except InterruptedError:
        raise
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None


@lru_cache(maxsize=16)
def _linux_affinity_physical_cores(root, cpu_set):
    # Linux exports the same physical-core CPU list for each SMT sibling.
    # Topology is per logical ID, so an affinity change gets its own lookup.
    groups = set()
    for cpu in cpu_set:
        with (root / ("cpu%d" % cpu) / "topology" / "thread_siblings_list").open("rb") as stream:
            siblings = stream.read(4097)
        if len(siblings) > 4096 or re.fullmatch(rb"[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*", siblings.strip()) is None:
            raise ValueError("unrecognized Linux CPU topology")
        groups.add(siblings.strip())
    return len(groups)


def _cpu_row_affinity_capacity(physical, cpu_set):
    if cpu_set is None:
        return physical
    logical = len(cpu_set)
    if sys.platform.startswith("linux") and 1 < logical <= 4096:
        try:
            return min(logical, _linux_affinity_physical_cores(_LINUX_CPU_TOPOLOGY, cpu_set))
        except InterruptedError:
            raise
        except (OSError, ValueError):
            pass  # Retain the existing allowance when sysfs is unavailable.
    return logical


def cpu_row_contract(function, activity, signs, states, width, rows):
    """Current sealed I8/ABI source and bounded worker choices, never floats."""
    if (not is_original_standard_i8_operator(function) or type(activity) is not torch.Tensor
            or type(signs) is not torch.Tensor or states is not None and type(states) is not torch.Tensor
            or activity.device.type != "cpu" or activity.dtype != torch.int8
            or type(width) is not int or type(rows) is not int or min(width, rows) < 1
            or activity.ndim != 2 or activity.shape[1] != width
            or activity.shape[0] * width * rows < _CPU_ROW_MIN_WORK
            or width > ((1 << 63) - 1) // (128 * 16)
            or tuple(signs.shape) != (rows, (width + 3) // 4) or signs.dtype != torch.uint8
            or states is not None and (tuple(states.shape) != (rows, width) or states.dtype != torch.uint8)
            or any(value.device.type != "cpu" or not value.is_contiguous()
                for value in (activity, signs, states) if value is not None)):
        return None
    if not _cpu_row_python_callbacks_clear(function): return None
    try:
        from .parallel_regions import _ACTIVE
        from torch.utils._python_dispatch import _get_current_dispatch_mode
        if (_ACTIVE.get() or _get_current_dispatch_mode() is not None
                or torch.overrides._get_current_function_mode_stack()): return None
        tensors = tuple(value for value in (activity, signs, states) if value is not None)
        if len({value.untyped_storage().data_ptr() for value in tensors}) != len(tensors): return None
        allowance = torch.get_num_threads()
        if type(allowance) is not int or allowance < 2: return None
        import psutil
        physical = psutil.cpu_count(logical=False)
        workers = _cpu_row_worker_binding()
        if workers is None: return None
        configured_stack, cpu_set = workers
        stack = max(_CPU_WORKER_STACK, configured_stack)
        affinity = _cpu_row_affinity_capacity(physical, cpu_set)
        if type(physical) is not int or type(affinity) is not int or min(physical, affinity) < 2: return None
        samples = activity.shape[0]
        prompt_tiles = samples // _CPU_PROMPT_TILE if width >= 8 else 0
        choices = tuple(count for count in (2, 4)
            if count <= min(allowance, physical, affinity, max(rows, prompt_tiles)))
        if not choices: return None
        from .packed_native_kernel import _library
        library = _library()
        if not isinstance(library, ctypes.CDLL): return None
        address = ctypes.cast(library.omni_weighted_ternary_forward_i8, ctypes.c_void_p).value
        if not address: return None
        return {"key": _CPU_ROW_KEY, "library": library, "library_loader": _library,
            "source": cpu_row_source(activity, signs, states), "function": function, "code": function.__code__,
            "identity": ("standard-i8-owned-cpu-rows-v1", allowance, physical, affinity,
                choices, id(library), address, stack, workers),
            "choices": choices, "maximum": min(physical, affinity), "stack": stack,
            "worker_binding": workers, "samples": samples, "prompt_tiles": prompt_tiles}
    except InterruptedError:
        raise
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError, TypeError):
        return None


def cpu_row_source(activity, signs, states):
    return tuple((id(value), value.untyped_storage().data_ptr(), value.storage_offset(),
        int(value._version), tuple(value.shape), tuple(value.stride()), str(value.dtype))
        for value in (activity, signs, states) if value is not None)


def cpu_row_current(contract, function, activity, signs, states):
    try:
        from .packed_native_kernel import _library
        return (contract["key"] is _CPU_ROW_KEY and function is contract["function"]
            and function.__code__ is contract["code"] and is_original_standard_i8_operator(function)
            and _library is contract["library_loader"] and _library() is contract["library"]
            and ctypes.cast(contract["library"].omni_weighted_ternary_forward_i8, ctypes.c_void_p).value == contract["identity"][6]
            and torch.get_num_threads() == contract["identity"][1]
            and cpu_row_source(activity, signs, states) == contract["source"])
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError, ctypes.ArgumentError):
        return False


def _cpu_prompt_plan(samples, count):
    tiles = samples // _CPU_PROMPT_TILE
    if count > tiles: return ()
    # The last worker alone processes any scalar tail, just as in the
    # serial packed ABI. Every other boundary preserves full SIMD tiles.
    boundaries = tuple(_CPU_PROMPT_TILE * (tiles * index // count) for index in range(count)) + (samples,)
    return tuple(("cpu", first, end) for first, end in zip(boundaries, boundaries[1:]))


def cpu_row_variants(plan, axis, rows, contract):
    """Tunable row workers for decode; prefill can also split whole sample tiles."""
    if contract is None or sum(name == "cpu" for name, _first, _end in plan) != 1: return ()
    pure_cpu = len(plan) == 1 and plan[0][0] == "cpu"
    if pure_cpu: plan, axis = (("cpu", 0, rows),), "rows"
    if axis != "rows": return ()
    result = []
    for count in contract["choices"]:
        if len(plan) + count - 1 > contract["maximum"]: continue
        if pure_cpu and count <= contract["prompt_tiles"]:
            result.append((_cpu_prompt_plan(contract["samples"], count), "samples"))
        pieces = []
        for name, first, end in plan:
            if name != "cpu": pieces.append((name, first, end)); continue
            if end - first < count: break
            for index in range(count):
                pieces.append(("cpu", first + (end - first) * index // count,
                    first + (end - first) * (index + 1) // count))
        else:
            result.append((tuple(pieces), "rows"))
    return tuple(result)


def _optional_identity(row):
    if row.get("backend") not in _OPTIONAL or row.get("projectionOnly"):
        return ()
    from .optional_packed_kernels import _sdk_identity
    return (_sdk_identity(row["executionDevice"], row), id(getattr(torch, row["backend"], None)))


def _device(value):
    parsed = torch.device(value)
    return "mps" if parsed.type == "mps" and parsed.index in (None, 0) else str(parsed)


def _physical(row):
    return tuple(str(row.get(key)) for key in ("id", "backend", "executionDevice", "memoryGroupId", "unifiedMemory", "totalBytes", "projectionRuntime"))


def _projection_interface(row):
    """Use actual backend/execution metadata, never a stable-ID spelling."""
    backend, name = row.get("backend"), row.get("executionDevice", "")
    if not isinstance(name, str): return False
    if row.get("projectionOnly") is True:
        return backend == "npu" and re.fullmatch(r"graphnpu:(?:intel|amd|qualcomm):[0-9]+", name) is not None
    return (backend == "mps" and name == "mps" or backend in {"cuda"} | _OPTIONAL
        and re.fullmatch(re.escape(backend) + r":[0-9]+", name) is not None)


class ProjectionRetirementPending(RuntimeError):
    def __init__(self, owner, cause):
        self.retirement_owner = owner
        super().__init__("cooperative projection retains its actual device/RAM cleanup: " + type(cause).__name__)


class _TooSlow(InterruptedError):
    pass


class _CpuFastPlan(dict):
    """Ephemeral owner-local timing hint, never copied into another brain."""
    def __deepcopy__(self, memo): return None
    def __reduce_ex__(self, protocol): return (type(None), ())


def _check(cancelled):
    if cancelled(): raise InterruptedError("cooperative projection cancelled")


def _cuda_i8(activity, signs, states, width, rows, *, cancelled=lambda: False, native_scope=None, graph=False):
    """Exact bounded integer GPU tiles, no floating/full expanded weights.

    All arithmetic operands stay on the actual CUDA/ROCm device. The CPU
    variant is used only by numeric component tests, never by GPU dispatch.
    """
    from .optional_packed_kernels import _geometry
    _geometry(activity, signs, states, codec="standard16", width=width, rows=rows)
    if activity.dtype != torch.int8 or width > ((1 << 63) - 1) // (128 * 16):
        raise ValueError("cooperative Standard projection needs nonwrapping I8 geometry")
    if native_scope is not None:
        from .cuda_packed_integer import maybe_cuda_packed_i8
        native = maybe_cuda_packed_i8(activity, signs, states, width, rows,
            cancelled=cancelled, module_owner=native_scope, **({"allow_graph": True} if graph else {}))
        if native is not None:
            return native
    output = torch.zeros((activity.shape[0], rows), dtype=torch.int64, device=activity.device)
    for r0 in range(0, rows, 64):
        r1 = min(rows, r0 + 64)
        for c0 in range(0, width, 256):
            _check(cancelled)
            c1 = min(width, c0 + 256)
            columns = torch.arange(c0, c1, dtype=torch.int64, device=activity.device)
            codes = (signs[r0:r1].index_select(1, columns // 4).to(torch.int32) >> ((columns % 4) * 2)) & 3
            if bool((codes == 3).any().item()): raise ValueError("reserved packed Standard sign")
            coefficients = codes - 1
            if states is not None:
                coefficients = coefficients * ((states[r0:r1, c0:c1].to(torch.int32) & 15) + 1)
            for b0 in range(0, activity.shape[0], 8):
                b1 = min(activity.shape[0], b0 + 8)
                product = activity[b0:b1, c0:c1].to(torch.int32).unsqueeze(1) * coefficients.unsqueeze(0)
                output[b0:b1, r0:r1].add_(product.sum(-1, dtype=torch.int64))
    _check(cancelled)
    return output


def _sync(device):
    if device == "mps": torch.mps.synchronize()
    elif device.split(":", 1)[0] in _OPTIONAL: synchronize_optional_device(torch, device)
    else: torch.cuda.synchronize(device)


def _native_ram_lease(lease):
    from .offload import _PolicyResourceLease
    from .shared_resource_ledger import SharedAllocationLease
    value = lease._lease if type(lease) is _PolicyResourceLease else lease
    if type(value) is not SharedAllocationLease:
        raise RuntimeError("shared GPU transport requires the original native RAM escrow")
    return value


@dataclass(frozen=True)
class _GpuReceipt:
    identity: tuple
    operation: str = "standard16-i8-to-cpu-i64"
    key: object = _KEY


def _pinned_cuda_runtime(device):
    # The pinned-host allocator's bounded geometry below is for stock CUDA
    # PyTorch, not ROCm or an externally configured pinned block/segment pool.
    return (device.startswith("cuda:") and bool(torch.version.cuda) and not torch.version.hip
        and torch.__version__.partition("+")[0] == "2.10.0"
        and not any(os.environ.get(key) for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")))


class _PinnedUpload:
    """TensorFold copy_source.zig Stage: private bytes until the actual fence."""

    def __init__(self, charge):
        self.charge, self.lease, self.buffer = charge, None, None
        self.uncertain, self.attempted, self.submitted = False, False, False

    def close(self):
        if self.uncertain and self.lease is None:
            raise RuntimeError("CUDA pinned host grant acknowledgement remains unknown")
        self.buffer = None  # Only after the owning device window has fenced.
        if self.lease is not None:
            if self.attempted:
                # Torch can retain the released pinned block in its host
                # cache. A newer verified RSS observation absorbs its charge.
                self.lease.mark_allocated(self.charge)
                self.attempted = False
            self.lease.release()
            self.lease = None


class _Window:
    def __init__(self, owner):
        self.owner, self.native, self.ram = owner, None, None
        self._bound_native = None
        self.values, self.before_active, self.before_reserved = [], 0, 0
        self.closed, self.unknown, self.touched = False, False, False
        self.native_module_scope = None
        self.native_module_initialization = False
        self.module_ram = None
        self.vulkan_session = None
        self.pinned_upload = None
        self.upload_fenced = False

    def keep(self, value):
        self.values.append(value)
        if _device(value.device) != self.owner.device: raise RuntimeError("GPU projection changed the actual tensor device")
        return value

    def stage_cpu_inputs(self, sources):
        from .offload import ResourcePolicy
        from .shared_resource_ledger import SharedResourceLedger
        policy = self.owner.policy
        reserve = policy.reserve_ram
        original, code = ResourcePolicy._ram_reservation_definition
        if (type(policy) is not ResourcePolicy or type(reserve) is not types.MethodType
                or reserve.__self__ is not policy or reserve.__func__ is not original
                or id(original.__code__) != code
                or type(policy._shared_ledger_instance) is not SharedResourceLedger
                or any(type(src) is not torch.Tensor or src.device.type != "cpu"
                    or src.dtype not in (torch.int8, torch.uint8) or not src.is_contiguous()
                    or src.is_neg() for src in sources)):
            return None
        size = sum(src.numel() for src in sources)
        if not 0 < size <= _PINNED_UPLOAD_MAX: return None
        charge = max(16384, 1 << (size - 1).bit_length()) + _CONTROL
        stage = self.pinned_upload = _PinnedUpload(charge)
        label = "cooperative CUDA pinned source upload"
        stage.uncertain = True
        try:
            stage.lease = reserve(charge, label, _optional_coalesced=True)
            stage.uncertain = False
            _native_ram_lease(stage.lease)
        except BaseException as error:
            from .checkpoint_read_ahead import _known_refusal_or_recover
            if _known_refusal_or_recover(stage, error, policy, charge, label, protected=True):
                self.pinned_upload = None  # Proven no grant and no H2D.
                return None
            raise
        stage.attempted = True
        try:
            stage.buffer = torch.empty((size,), dtype=torch.uint8, device="cpu", pin_memory=True)
        except (MemoryError, RuntimeError) as error:
            # The stock cudaHostAlloc wrapper reports CUDA's numeric
            # cudaErrorMemoryAllocation (2), not torch.OutOfMemoryError.
            cuda_oom = (isinstance(error, getattr(torch, "AcceleratorError", ()))
                and getattr(error, "error_code", None) == 2)
            if not cuda_oom and not isinstance(error, (MemoryError, torch.OutOfMemoryError, NotImplementedError)):
                raise
            stage.close()  # No copy has been submitted.
            self.pinned_upload = None
            return None
        if not stage.buffer.is_pinned():
            stage.close()
            self.pinned_upload = None
            return None
        owned, offset = [], 0
        for source in sources:
            count = source.numel()
            view = stage.buffer.narrow(0, offset, count)
            view.copy_(source.view(torch.uint8).view(-1))
            owned.append(view.view(source.dtype).view(source.shape))
            offset += count
        return owned

    def close(self):
        if self.closed: return
        if self.unknown: raise RuntimeError("GPU projection allocation acknowledgement remains unknown")
        if not self.touched:
            if self.native is not None: self.native.release(); self.native = None
            if self.ram is not None: self.ram.release(); self.ram = None
            if self.module_ram is not None: self.module_ram.release(); self.module_ram = None
            self.owner.restore_limit()
            self.closed = True
            return
        stage = self.pinned_upload
        # On a failed/unknown DMA fence retain both endpoints and their
        # existing grants. _retire() retries this very same window.
        if not self.upload_fenced and stage is not None and stage.submitted: self.owner._sync_device()
        self.values.clear()
        if stage is not None:
            stage.close()
            self.pinned_upload = None
        if self.vulkan_session is not None:
            self.vulkan_session.retire()  # Torch's MPS queue is not Vulkan's queue.
        if not self.upload_fenced and (stage is None or not stage.submitted): self.owner._sync_device()
        if self.native_module_scope is not None:
            self.native_module_scope.prepare_retirement()
        actual = self.owner.sample()
        if actual["active"] > self.before_active:
            raise RuntimeError("GPU projection still has live returned/intermediate storage")
        if self.native is not None:
            self.native.observer = lambda: self.owner._retirement_observation(actual["host"])
            # An acknowledged bind precedes release on this exact token.
            # If release deletes the row and loses its acknowledgement, only
            # release is retryable; rebinding would strand this window.
            if self._bound_native is not self.native:
                self.native.bind_allocated()
                self._bound_native = self.native
            self.native.release()
            self.native = self._bound_native = None
        if self.ram is not None:
            retained = max(0, actual["used"] - self.before_reserved)
            self.ram.shrink_pending(retained)
            if retained: self.owner.cache_ram.append((self.ram, retained))
            else: self.ram.release()
            self.ram = None
        if self.module_ram is not None:
            scope = self.native_module_scope
            if scope is not None and (scope.loading or scope.kernel is not None):
                # Keep code mapping/JIT RAM charged until a genuinely newer
                # Main-owned RSS sample absorbs its actual process residency.
                self.module_ram.mark_allocated()
            self.module_ram.release()
            self.module_ram = None
        self.owner.restore_limit()
        if self.native_module_scope is not None:
            self.native_module_scope.measured_retirement()
            self.native_module_scope = None
        self.closed = True


class _GpuRunner:
    def __init__(self, policy, row, *, direct_mini_metal=None):
        self.policy, self.row, self.device = policy, dict(row), row["executionDevice"]
        self.direct_mini_metal = direct_mini_metal
        self.lock, self.pending, self.cache_ram = threading.RLock(), [], []
        self.receipt, self.closed = None, False
        self.touched = False
        self.native_module_observer, self._native_module_allowed = None, False
        self._native_module_initialization = False
        self._native_kernel_qualified, self._native_kernel_rejected = False, False
        self._native_qualifying, self._last_native_executed = False, False
        self._last_queued_upload = False
        self._native_retry_at, self._native_retry_delay = 0.0, 0.5
        self._execution_mode = "torch"
        self._native_implementation = "vulkan" if self.device == "mps" else "native-packed"
        self._vulkan_session = None

    def _sync_device(self):
        # The direct Mini bridge submits synchronously and never returns (even
        # on driver error) until its own actual Metal fence has completed.
        if self.direct_mini_metal is None:
            _sync(self.device)

    def sample(self, host=None):
        manager = self.policy.device_resources
        host = self.policy.status(fresh_memory_sample=True) if host is None else host
        actual, _ = manager._entry(self.device, host, fresh=True)
        if any(actual.get(key) != self.row.get(key) for key in ("id", "executionDevice", "memoryGroupId", "unifiedMemory")):
            raise RuntimeError("cooperative GPU physical identity changed")
        active, reserved = actual.get("allocatedBytes"), actual.get("reservedBytes")
        if type(active) is not int or type(reserved) is not int:
            raise RuntimeError("cooperative GPU allocator measurements are unavailable")
        # Once an independently owned Vulkan session exists, Metal's driver
        # counter includes its live buffers/pipelines. That opaque difference
        # is not proven reusable Torch allocator cache.
        allocator_used = active if self.device == "mps" and self.native_module_observer is not None else max(active, reserved)
        driver_used = self.native_module_observer.bytes() if self.native_module_observer is not None else allocator_used
        return {"active": active, "used": max(allocator_used, driver_used), "allocatorUsed": allocator_used,
            "driverUsed": driver_used, "actual": actual, "host": host}

    def _observation(self, expected_grant, grant, host):
        # Invoked INSIDE the allocator transaction: compare the exact captured
        # grant and use the already fresh host observation, never reopen SQLite.
        if expected_grant != grant:
            raise RuntimeError("cooperative GPU Main grant changed")
        value = self.sample(host)
        budget = self.policy.device_resources.device_budget(self.device, value["host"], fresh=True)
        return {**budget, "allocatedBytes": value["used"],
            "reusableAllocatorBytes": max(0, value.get("allocatorUsed", value["used"]) - value["active"])}

    def _retirement_observation(self, host):
        value = self.sample(host)
        return {"allocatedBytes": value["used"], "capacityMeasured": value["actual"].get("availableBytes") is not None,
            "memoryGroupId": self.row["memoryGroupId"]}

    def restore_limit(self):
        # A bounded operation's allocator-growth cap is not a reduction in the
        # user's configured allocation. Restore the same current Main budget.
        restore = getattr(self.policy.device_resources, "apply_allocator_limit", None)
        if callable(restore):
            host = self.policy.status(fresh_memory_sample=True)
            if self.native_module_observer is None or self.device == "mps":
                restore(self.device, host, fresh=True)
            else:
                value = self.sample(host)
                budget = self.policy.device_resources.device_budget(self.device, host, fresh=True)
                external = max(0, value["used"] - value["allocatorUsed"])
                maximum = budget["ceilingBytes"] - external
                denominator = value["actual"].get("recommendedLimitBytes") if self.row.get("unifiedMemory") else value["actual"].get("totalBytes")
                if budget.get("enabled") is not True or maximum <= 0 or maximum < value["allocatorUsed"]:
                    # No zero fraction (which disables some allocator caps),
                    # no new allocation authority, and no failed cleanup just
                    # because a user disabled/lowered a selection in flight.
                    # The original finite cap remains; Main fences future work.
                    return
                if type(denominator) is not int or not 0 < maximum <= denominator:
                    raise RuntimeError("native module residency awaits its existing selected device allocation")
                torch.cuda.set_per_process_memory_fraction(maximum / denominator, self.device)

    def _retire(self):
        while self.pending:
            try: self.pending[0].close()
            except BaseException as error: raise ProjectionRetirementPending(self, error) from error
            self.pending.pop(0)

    def _window(self, amount):
        self._retire()
        if self.closed: raise RuntimeError("cooperative GPU owner is closed")
        window = _Window(self)
        window.native_module_initialization = self._native_module_initialization
        self.pending.append(window)
        sampled = self.sample()
        window.before_active, window.before_reserved = sampled["active"], sampled["used"]
        grant = self.policy.shared_ledger.device_grant(self.policy.shared_resource_owner_id, self.device)
        budget = self.policy.require_device(self.device, amount, "cooperative Standard projection")
        if not budget or grant["device_id"] != self.row["id"] or grant["memory_group_id"] != self.row["memoryGroupId"]:
            raise RuntimeError("cooperative GPU has no matching Main allocation")
        # Current Metal allocators can create several 8 MiB shared slabs for
        # very small uploads. This is only a bounded growth promise inside the
        # user's existing ceiling; actual cache residency shrinks it below.
        floor = 64 * 1024 * 1024 if self.device == "mps" else _GROWTH
        growth = min(max(floor, amount), budget["remainingBytes"], max(0, grant["ceiling"] - sampled["used"]))
        shared = self.row["memoryGroupId"] == "ram:system"
        if shared: window.ram = self.policy.reserve_ram(growth, "cooperative GPU unified allocator growth")
        if window.native_module_initialization:
            from .native_device_residency import MODULE_HOST_INITIALIZATION_BYTES
            window.module_ram = self.policy.reserve_ram(MODULE_HOST_INITIALIZATION_BYTES, "native device module code/JIT initialization")
        def cap(current, maximum):
            observed = self.sample(sampled["host"])
            actual = observed["actual"]
            denominator = actual.get("recommendedLimitBytes") if self.device == "mps" or shared and actual.get("recommendedLimitBytes") is not None else actual.get("totalBytes")
            if type(denominator) is not int or not 0 < maximum <= min(current["ceiling"], denominator):
                raise RuntimeError("cooperative GPU allocator lost its current Main ceiling")
            if self.direct_mini_metal is not None: self.direct_mini_metal.set_command_cap(maximum)
            elif self.device == "mps": torch.mps.set_per_process_memory_fraction(maximum / denominator)
            elif self.device.split(":", 1)[0] in _OPTIONAL:
                # SDKs without a fraction setter retain the same actual
                # cooperative measured admission; never invent a hard cap.
                optional_allocator_limit(torch, self.device, maximum / denominator)
            else:
                external = max(0, observed["used"] - observed.get("allocatorUsed", observed["used"]))
                allocator_maximum = maximum - external
                if allocator_maximum <= 0:
                    raise RuntimeError("native module leaves no admitted process allocator room")
                torch.cuda.set_per_process_memory_fraction(allocator_maximum / denominator, self.device)
        options = dict(observe=lambda current: self._observation(grant, current, sampled["host"]), apply_limit=cap, maximum_growth_bytes=growth,
            byte_storage=self.device != "mps")
        if shared and self.device != "mps": options["shared_ram_escrow"] = _native_ram_lease(window.ram)
        window.unknown = True
        try:
            window.native = self.policy.shared_ledger.reserve_device_allocation(
                self.policy.shared_resource_owner_id, self.device, amount, **options)
            window.unknown = False
        except BaseException as error:
            # A callback can fail after durable publication. Keep that exact
            # returned-frame token instead of guessing that allocation failed.
            from .shared_resource_ledger import SharedResourceLedger, SharedDeviceAllocationLease
            trace = error.__traceback__
            while trace is not None:
                frame = trace.tb_frame
                if frame.f_code is SharedResourceLedger.reserve_device_allocation.__code__ and frame.f_locals.get("self") is self.policy.shared_ledger:
                    token = frame.f_locals.get("token")
                    with self.policy.shared_ledger._transaction() as db:
                        exists = db.execute("SELECT 1 FROM ultra_device_leases WHERE token=?", (token,)).fetchone()
                    if exists:
                        window.native = SharedDeviceAllocationLease(self.policy.shared_ledger, token, grant)
                        window.native.observer = lambda: self._retirement_observation(sampled["host"])
                    window.unknown = False
                    break
                trace = trace.tb_next
            raise
        return window

    def _compute(self, window, function, activity, signs, states, width, rows, cancelled, implementation=None):
        _check(cancelled)
        self.touched = True
        window.touched = True
        if implementation == "vulkan-linux" and self._native_module_allowed:
            from .vulkan_packed_integer import maybe_linux_vulkan_packed_i8, VulkanUnavailable
            scope = self.native_module_observer.scope(window, cancelled)
            result = maybe_linux_vulkan_packed_i8(activity, signs, states, width, rows,
                cancelled=cancelled, module_owner=scope)
            if result is None: raise VulkanUnavailable("Linux Vulkan did not acquire its exact native context")
            self._last_native_executed = scope.launched
            _check(cancelled)
            return result
        if self.device == "mps" and self._native_module_allowed:
            from .vulkan_packed_integer import maybe_vulkan_packed_i8, VulkanUnavailable
            scope = self.native_module_observer.scope(window, cancelled)
            result = maybe_vulkan_packed_i8(activity, signs, states, width, rows,
                cancelled=cancelled, module_owner=scope)
            if result is None:
                # This window admitted a fixed Vulkan buffer, not full Torch
                # uploads. Fallback must get its own ordinary owned window.
                raise VulkanUnavailable("Vulkan candidate is unavailable inside its original admitted window")
            self._last_native_executed = scope.launched
            _check(cancelled)
            if result.device.type != "cpu" or result.dtype != torch.int64 or tuple(result.shape) != (activity.shape[0], rows):
                raise RuntimeError("Vulkan projection returned another actual CPU I64 encoding")
            return result
        if implementation == _QUEUED_CUDA and self._native_module_allowed and _pinned_cuda_runtime(self.device):
            with torch.cuda.device(self.device), torch.cuda.stream(torch.cuda.current_stream(self.device)):
                if not torch.cuda.is_current_stream_capturing():
                    sources = (activity, signs) if states is None else (activity, signs, states)
                    staged = window.stage_cpu_inputs(sources)
                    if staged is not None:
                        _check(cancelled)
                        window.pinned_upload.submitted = True
                        return self._compute_uploaded(window, function, staged, width, rows, cancelled, queued=True)
        sources = (activity, signs) if states is None else (activity, signs, states)
        return self._compute_uploaded(window, function, sources, width, rows, cancelled,
            graph=implementation == _GRAPH_CUDA)

    def _compute_uploaded(self, window, function, sources, width, rows, cancelled, *, queued=False, graph=False):
        options = {"device": self.device, "copy": True}
        if queued:
            # The admitted pinned inputs already share one packed byte
            # backing. Upload it once and keep matching resident views.
            buffer = window.keep(window.pinned_upload.buffer.to(**options, non_blocking=True))
            views, offset = [], 0
            for source in sources:
                count = source.numel()
                views.append(buffer.narrow(0, offset, count).view(source.dtype).view(source.shape))
                offset += count
            incoming, packed, *state = views
        else:
            incoming, packed, *state = (window.keep(source.to(**options)) for source in sources)
        strength = state[0] if state else None
        if self.device == "mps":
            result = function(incoming, packed, strength, width, rows, validate_reserved=False)
        else:
            scope = (self.native_module_observer.scope(window, cancelled)
                if self._native_module_allowed and self.native_module_observer is not None else None)
            result = _cuda_i8(incoming, packed, strength, width, rows, cancelled=cancelled, native_scope=scope,
                **({"graph": True} if graph else {}))
            self._last_native_executed = scope is not None and scope.launched
            self._last_cuda_graph = graph and scope is not None and scope.cuda_graph_replayed
        window.keep(result)
        output = result.to(device="cpu", copy=True)
        _sync(self.device)
        if self.device.startswith("cuda:"):
            # CUDA and ROCm use this same transport. No owned device work
            # follows this fence; cleanup can reuse it without losing ACKs.
            window.upload_fenced = True
        _check(cancelled)
        if output.dtype != torch.int64 or tuple(output.shape) != (sources[0].shape[0], rows):
            raise RuntimeError("cooperative GPU returned another output encoding")
        self._last_queued_upload = queued and self._last_native_executed
        return output

    def run_owned(self, amount, compute, *, cleanup_files=()):
        """Run an adapter's closed operator inside the same transport custody.

        The adapter supplies a measured byte bound and keeps all native
        temporaries in the window. Numerical/codec authority is deliberately
        not granted by this transport primitive.
        """
        with self.lock, torch.no_grad():
            window, stopped = None, None
            try:
                window = self._window(amount)
                window.touched = self.touched = True
                return compute(window)
            except BaseException as error:
                # A search deadline can be retried by its caller; it must
                # NOT look retryable while an actual window is still held.
                if isinstance(error, InterruptedError) and not isinstance(error, _TooSlow):
                    stopped = error
                from .shared_resource_ledger import SharedQuotaPause
                exact_envelope_denial = (isinstance(error, SharedQuotaPause)
                    and str(error) == "actual device allocation awaits its main-granted allocator/RAM envelope"
                    and error.status.get("enabled") is True and error.status.get("capacityMeasured") is True
                    and type(error.status.get("remainingBytes")) is int)
                oom_type = getattr(torch, "OutOfMemoryError", ())
                if (isinstance(oom_type, type) and isinstance(error, oom_type)
                        or isinstance(error, RuntimeError) and str(error).startswith("MPS backend out of memory")
                        or exact_envelope_denial):
                    error.cooperative_projection_capacity_denied = True
                # Completed primitive frames can otherwise keep failed GPU
                # temporaries alive through the exception that reports their
                # cleanup. Keep the traceback/diagnostic, clear only our own
                # finished implementation frames; active caller frames stay.
                allowed = {__file__, str(Path(__file__).with_name("packed_native_kernel.py")),
                    str(Path(__file__).with_name("optional_packed_kernels.py")),
                    str(Path(__file__).with_name("cuda_packed_integer.py")), *map(str, cleanup_files)}
                allowed.add(str(Path(__file__).with_name("vulkan_packed_integer.py")))
                trace = error.__traceback__
                while trace is not None:
                    if trace.tb_frame.f_code.co_filename in allowed:
                        try: trace.tb_frame.clear()
                        except RuntimeError: pass  # The current active frame.
                    trace = trace.tb_next
                raise
            finally:
                try:
                    self._retire()
                except ProjectionRetirementPending as cleanup:
                    if stopped is None: raise
                    try:
                        stopped.cleanup_error = cleanup
                        stopped.retirement_owner = self
                    except BaseException:
                        pass  # Never hide the actual Stop while adding custody.
                    raise stopped from cleanup

    def execute(self, function, activity, signs, states, width, rows, cancelled, *, implementation=None):
        # Covers uploads, I64 output and bounded 8x64x256 I32 products.
        amount = activity.numel() + signs.numel() + (0 if states is None else states.numel())
        amount += activity.shape[0] * rows * 8 + 2 * 1024 * 1024
        with self.lock:
            self._retire()
            self._last_native_executed = False
            self._last_queued_upload = False
            self._last_cuda_graph = False
            from .native_device_residency import prepare_native_module, retain_optional_metal_session
            requested = self._execution_mode if implementation is None else implementation
            native = self._native_implementation if self._native_qualifying else (
                "native-packed" if requested in (_QUEUED_CUDA, _GRAPH_CUDA) else requested)
            candidate_amount = amount
            if self.device == "mps" or native == "vulkan-linux":
                from .vulkan_packed_integer import BUFFER_BYTES, METADATA_BYTES
                candidate_amount = BUFFER_BYTES + METADATA_BYTES
            eligible = ((self._native_qualifying or self._native_kernel_qualified and native == self._native_implementation)
                and not self._native_kernel_rejected and activity.is_contiguous() and activity.shape[0] > 0 and width > 0 and rows > 0)
            if self.device == "mps": eligible = retain_optional_metal_session(self, eligible=eligible)
            self._native_module_allowed, extra = prepare_native_module(self, candidate_amount, eligible=eligible,
                **({"implementation": native} if native == "vulkan-linux" else {}))
            if (self.device == "mps" or native == "vulkan-linux") and self._native_module_allowed:
                amount = candidate_amount
            elif requested == "vulkan-linux":
                from .measured_cooperative_search import CandidateUnavailable
                raise CandidateUnavailable("Linux Vulkan lacks its current measured device window")
            elif self.device == "mps" and self._execution_mode == "vulkan":
                self._native_kernel_qualified = False
                self._execution_mode = "torch"
            self._native_module_initialization = extra > 0
            if native == "vulkan-linux" and self._native_module_allowed:
                from .measured_cooperative_search import CandidateUnavailable
                from .vulkan_packed_integer import VulkanUnavailable
                try:
                    return self.run_owned(amount + extra,
                        lambda window: self._compute(window, function, activity, signs, states, width, rows, cancelled, native))
                except VulkanUnavailable as error:
                    if self.pending or getattr(error, "retirement_owner", None) is not None: raise
                    raise CandidateUnavailable("Linux Vulkan declined its owned native window") from error
            if requested in (_QUEUED_CUDA, _GRAPH_CUDA):
                return self.run_owned(amount + extra,
                    lambda window: self._compute(window, function, activity, signs, states, width, rows, cancelled, requested))
            return self.run_owned(amount + extra,
                lambda window: self._compute(window, function, activity, signs, states, width, rows, cancelled))

    def standard_native_variant(self):
        from .acceleration import acceleration_enabled
        if (acceleration_enabled() and self.device.startswith("cuda:") and self._native_kernel_qualified
                and not self._native_kernel_rejected and self._native_implementation in {"native-packed", "vulkan-linux"}):
            return self._native_implementation
        return None

    def execute_standard_native_variant(self, function, activity, signs, states, width, rows, cancelled, *, implementation):
        """Accept only a real, retired launch, not the ordinary Torch fallback."""
        from .measured_cooperative_search import CandidateUnavailable, candidate_capacity_denied
        with self.lock:
            _check(cancelled)
            if implementation is None or self.standard_native_variant() != implementation:
                raise CandidateUnavailable("Standard native implementation lost its current qualification")
            try:
                result = self.execute(function, activity, signs, states, width, rows, cancelled,
                    implementation=implementation)
            except (RuntimeError, MemoryError) as error:
                if candidate_capacity_denied(error):
                    raise CandidateUnavailable("Standard native projection does not fit its current window") from error
                raise
            if (not self._last_native_executed or result.device.type != "cpu" or result.dtype != torch.int64
                    or tuple(result.shape) != (activity.shape[0], rows)):
                raise CandidateUnavailable("Standard native projection did not confirm its CPU I64 launch")
            _check(cancelled)
            return result

    def measure_standard_native_variant(self, function, activity, signs, states, width, rows, cancelled, current, *, implementation):
        """Price a qualified native implementation against Torch on the same physical grant."""
        from .measured_cooperative_search import CandidateUnavailable, candidate_capacity_denied
        if implementation is None or self.standard_native_variant() != implementation or activity.is_inference():
            return "torch"
        activity_version = activity._version
        def check():
            _check(cancelled)
            if not current() or activity._version != activity_version:
                raise RuntimeError("GPU native comparison lost its actual Standard source")
        try:
            with self.policy.reserve_ram(65536 + activity.shape[0] * rows * 16,
                    "Standard same-window CPU/device comparison", _optional_coalesced=True):
                check()
                start = time.perf_counter_ns()
                reference = function(activity, signs, states, width, rows, validate_reserved=False)
                cpu = time.perf_counter_ns() - start
                samples = []
                for mode in ("torch", implementation, "torch"):
                    check()
                    start = time.perf_counter_ns()
                    run = self.execute if mode == "torch" else self.execute_standard_native_variant
                    result = run(function, activity, signs, states, width, rows, cancelled, implementation=mode)
                    samples.append(time.perf_counter_ns() - start)
                    check()
                    if result.dtype != reference.dtype or not torch.equal(result, reference): return "torch"
                    del result
            check()
            return implementation if 0 < samples[1] < min(cpu, samples[0], samples[2]) * .97 else "torch"
        except InterruptedError: raise
        except (RuntimeError, MemoryError) as error:
            if isinstance(error, CandidateUnavailable) or candidate_capacity_denied(error): return "torch"
            raise  # Unknown device residency is not an optional candidate miss.

    def qualify(self, function, identity, cancelled):
        native_device = self.device.startswith("cuda:") or self.device == "mps"
        if self.device.startswith("cuda:") and not self._native_kernel_qualified and not self._native_kernel_rejected:
            from .cuda_packed_integer import artifact_present as packed_artifact_present
            from .vulkan_packed_integer import offer_linux_vulkan
            self._native_implementation = ("vulkan-linux" if not packed_artifact_present() and offer_linux_vulkan(self.row)
                else "native-packed")
        if self.receipt is not None and self.receipt.identity == identity:
            if (not native_device or self._native_kernel_qualified or self._native_kernel_rejected
                    or time.monotonic() < self._native_retry_at): return
            if self.device == "mps":
                from .vulkan_packed_integer import artifact_present
            elif self._native_implementation == "vulkan-linux":
                from .vulkan_packed_integer import linux_artifact_present as artifact_present
            else:
                from .cuda_packed_integer import artifact_present
            if not artifact_present(): return
        signs = torch.tensor([[0x64, 0x49, 0x52], [0x56, 0x61, 0x49], [0x49, 0x56, 0x61]], dtype=torch.uint8)
        activity = torch.tensor([[-128, 127, -1, 0, 3, -4, 99, -101, 17], [1, -2, 3, -4, 5, -6, 7, -8, 9]], dtype=torch.int8)
        states = torch.arange(27, dtype=torch.uint8).reshape(3, 9) * 7
        expected = function(activity, signs, states, 9, 3, validate_reserved=False)
        self._native_qualifying = True
        try:
            try: actual = self.execute(function, activity, signs, states, 9, 3, cancelled)
            except RuntimeError as error:
                if (not native_device or not self._native_module_allowed
                        or getattr(error, "retirement_owner", None) is not None
                        or getattr(error, "cooperative_projection_capacity_denied", False)): raise
                self._native_kernel_rejected = True
                self._native_qualifying = False
                actual = self.execute(function, activity, signs, states, 9, 3, cancelled)
            attempted_native = self._last_native_executed
            if attempted_native and not torch.equal(actual, expected):
                self._native_kernel_rejected = True
                self._native_qualifying = False
                actual = self.execute(function, activity, signs, states, 9, 3, cancelled)
                attempted_native = False
            if not torch.equal(actual, expected): raise RuntimeError("cooperative GPU failed its exact Standard I8 numeric contract")
            if native_device:
                self._native_kernel_qualified = attempted_native
                if not attempted_native and not self._native_kernel_rejected:
                    self._native_retry_at = time.monotonic() + self._native_retry_delay
                    self._native_retry_delay = min(30.0, self._native_retry_delay * 2)
        finally:
            self._native_qualifying = False
        self.receipt = _GpuReceipt(identity)

    def close(self):
        with self.lock:
            self._retire()
            if self.closed: return
            if not self.touched and not self.cache_ram:
                self.closed = True
                return  # Missing/unqualified SDKs never acquired device work.
            self._sync_device()
            if self._vulkan_session is not None:
                self._vulkan_session.close()
                self._vulkan_session = None
            if self.direct_mini_metal is not None: pass  # No Torch allocator cache exists.
            elif self.device == "mps": torch.mps.empty_cache()
            elif self.device.split(":", 1)[0] in _OPTIONAL:
                empty = getattr(getattr(torch, self.device.split(":", 1)[0], None), "empty_cache", None)
                if callable(empty): empty()
            else: torch.cuda.empty_cache()
            if self.native_module_observer is not None:
                actual = self.sample()
                self.policy.shared_ledger.record_device_sample(self.row["memoryGroupId"],
                    observe=lambda: self._retirement_observation(actual["host"]))
            # Escrow is committed only after storage retired and a subsequent
            # verified family sample can absorb any remaining driver cache.
            while self.cache_ram:
                lease, amount = self.cache_ram[0]
                lease.mark_allocated(amount)
                lease.release()
                self.cache_ram.pop(0)
            self.closed = True


class _OptionalRunner(_GpuRunner):
    """Closed Standard-I8 math, not whole-architecture/RNG qualification.

    Reuses the same exact Main-issued byte-transport/allocator/RAM custody
    used for optional storage, without opening the byte-only owner's forbidden
    native-output API. No learned owner or persistent expanded weights exist.
    """
    def _compute(self, window, function, activity, signs, states, width, rows, cancelled):
        from .optional_packed_kernels import packed_i8_limbs, _optional_native_dispatch
        self._native_guard()
        _check(cancelled)
        self.touched = True
        window.touched = True
        with _optional_native_dispatch(self.device, strict_composites=True):
            incoming = window.keep(activity.to(device=self.device, copy=True))
            packed = window.keep(signs.to(device=self.device, copy=True))
            strength = None if states is None else window.keep(states.to(device=self.device, copy=True))
            limbs = window.keep(packed_i8_limbs(incoming, packed, strength, codec="standard16", width=width, rows=rows,
                cancelled=cancelled))
            if limbs.dtype != torch.int32 or tuple(limbs.shape) != (activity.shape[0], rows, 2):
                raise RuntimeError("optional projection did not return canonical I32 limbs")
            # Some SDKs cannot allocate/view I64 on device. Read the original
            # I32 storage back explicitly, then decode ONLY on the CPU.
            copied = torch.empty((activity.shape[0], rows, 2), dtype=torch.int32, device="cpu")
            copied.copy_(limbs, non_blocking=False)
            _sync(self.device)
            _check(cancelled)
        return copied.view(torch.int64).reshape(activity.shape[0], rows)

    def qualify(self, function, identity, cancelled):
        self._native_guard()
        observed = optional_device_snapshot(torch, self.device)
        if (observed.get("tensorStorageSupported") is not True or any(observed.get(key) != self.row.get(key)
                for key in ("id", "backend", "executionDevice", "memoryGroupId", "unifiedMemory"))):
            raise RuntimeError("optional projection has no current measured registered tensor interface")
        # The SDK/registration/physical identity is separate from a general
        # Standard receipt, which also requires gradients and learner RNG.
        super().qualify(function, (identity, _optional_identity(self.row)), cancelled)

    def _native_guard(self):
        if self.device.startswith("npu:"):
            import os
            if os.environ.get("TORCH_NPU_FALLBACK_CPU_DISABLE") != "1":
                raise RuntimeError("registered NPU projection requires native CPU fallback disabled before SDK import")


class _GraphRunner:
    def __init__(self, policy, row): self.policy, self.row = policy, dict(row)
    def execute(self, function, activity, signs, states, width, rows, cancelled, *, fitted_graph=None):
        from .graph_npu import GraphNpuUnavailable, get_graph_npu_runtime, project_i8, PROJECTION_SCRATCH_BYTES
        device = self.row["executionDevice"]
        runtime = get_graph_npu_runtime(device, policy=self.policy, qualify=fitted_graph is None, cancelled=cancelled)
        def require_fitted():
            if fitted_graph is not None and (runtime is not fitted_graph[0]() or runtime.require() is not fitted_graph[1]):
                raise GraphNpuUnavailable("fitted projection lost its exact integrated NPU receipt")
        require_fitted()
        amount = PROJECTION_SCRATCH_BYTES + activity.numel() + activity.shape[0] * rows * 16
        self.policy.require_device(device, amount, "cooperative integrated NPU projection")
        with self.policy.reserve_ram(amount, "cooperative integrated NPU buffers"):
            require_fitted()
            def coefficients(r0, count, c0, columns):
                import numpy as np
                column = torch.arange(c0, c0 + columns, dtype=torch.int64)
                codes = ((signs[r0:r0 + count].index_select(1, column // 4).to(torch.int16) >> ((column % 4) * 2)) & 3).numpy()
                if np.any(codes == 3): raise ValueError("reserved packed Standard sign")
                gain = 1 if states is None else ((states[r0:r0 + count, c0:c0 + columns].to(torch.int16).numpy() & 15) + 1)
                return ((codes - 1) * gain).astype(np.int8)
            result = project_i8(runtime, activity.numpy(), coefficients, width=width, rows=rows, cancelled=cancelled)
            require_fitted()
            return torch.from_numpy(result)
    def qualify(self, function, identity, cancelled):
        from .graph_npu import get_graph_npu_runtime
        get_graph_npu_runtime(self.row["executionDevice"], policy=self.policy, qualify=True, cancelled=cancelled).require()
    def close(self): pass  # The existing exact-policy graph owner retires it.


def _partitions(names, extent, rates=None):
    if extent < len(names): return ()
    rates = [1.0] * len(names) if rates is None else [max(1e-30, rates[name]) for name in names]
    counts = [1 + int((extent - len(names)) * rate / sum(rates)) for rate in rates]
    for index in range(extent - sum(counts)): counts[index % len(names)] += 1
    start, result = 0, []
    for name, count in zip(names, counts): result.append((name, start, start + count)); start += count
    return tuple(result)


class _Controller:
    def __init__(self, policy):
        self.policy, self.lock = policy, threading.RLock()
        self.runners, self.cache, self.executor = {}, {}, None
        self.last, self.closed = None, False
        self.known_accelerators = set()
        self._executor_lease, self._executor_stack_bytes = None, 0
        self._executor_worker_binding = None
        self._pending_pools = []
        self._cpu_operations, self._cpu_setups, self._cpu_reclaiming = 0, 0, False

    @contextmanager
    def cpu_operation(self, *, setup=False):
        field = "_cpu_setups" if setup else "_cpu_operations"
        setattr(self, field, getattr(self, field) + 1)
        try: yield
        finally: setattr(self, field, getattr(self, field) - 1)

    def _retire_pending_pools(self):
        while self._pending_pools:
            pool, lease = self._pending_pools[0]
            if pool is not None: pool.shutdown(wait=True, cancel_futures=True)
            lease.release()
            self._pending_pools.pop(0)

    def _cpu_pool(self, count, contract):
        with self.lock, self.cpu_operation(setup=True):
            return self._prepare_cpu_pool(count, contract)

    def _prepare_cpu_pool(self, count, contract):
        """Extra owned workers retain their conservative stacks until join."""
        from .measured_cooperative_search import candidate_capacity_denied
        if not _cpu_row_python_callbacks_clear(contract.get("function")):
            self.retire_unused_cpu_pool(())
            return False
        binding = contract["worker_binding"]
        reusable = (self.executor is not None and not self.executor._shutdown
            and self._executor_lease is not None and self._executor_worker_binding == binding)
        wanted = max(count, self.executor._max_workers if reusable else 0)
        amount = wanted * contract["stack"]
        if reusable and self.executor._max_workers >= count and self._executor_stack_bytes >= amount: return True
        try: lease = self.policy.reserve_ram(amount, "Standard CPU row worker stacks")
        except (RuntimeError, MemoryError) as error:
            if candidate_capacity_denied(error): return False
            raise
        if lease is None: return False
        pending = [None, lease]
        self._pending_pools.append(pending)
        retiring = False
        try:
            candidate = pending[0] = ThreadPoolExecutor(max_workers=wanted, thread_name_prefix="omni-projection")
            retiring = self.executor is not None or self._executor_lease is not None
            if self.executor is not None: self.executor.shutdown(wait=True)
            if self._executor_lease is not None: self._executor_lease.release()
        except BaseException as error:
            try: self._retire_pending_pools()
            except BaseException as cleanup:
                raise ProjectionRetirementPending(self, cleanup) from error
            if retiring: raise ProjectionRetirementPending(self, error) from error
            raise
        self.executor, self._executor_lease, self._executor_stack_bytes = candidate, lease, amount
        self._executor_worker_binding = binding
        self._pending_pools.remove(pending)
        return True

    def retire_unused_cpu_pool(self, plan):
        if self._executor_lease is None or sum(name == "cpu" for name, _first, _end in plan) > 1: return
        # Losing optional CPU workers must not retain their stack allowance
        # while serial CPU or the Standard adapter's OTHER mixed executor
        # continues. Only a multi-CPU plan consumes this particular pool.
        # All dispatches joined before choosing that current route.
        try:
            if self.executor is not None: self.executor.shutdown(wait=True, cancel_futures=True); self.executor = None
            self._executor_lease.release(); self._executor_lease = None; self._executor_stack_bytes = 0
            self._executor_worker_binding = None
        except BaseException as error:
            raise ProjectionRetirementPending(self, error) from error

    def _restore_implementations(self, choices):
        for name, mode in choices.items():
            runner = self.runners.get(name)
            if runner is not None and hasattr(runner, "_execution_mode"):
                runner._execution_mode = mode

    def _run(self, plan, axis, function, activity, signs, states, width, rows, cancelled, *, cpu_contract=None):
        with self.lock, self.cpu_operation():
            return self._run_owned(plan, axis, function, activity, signs, states, width, rows,
                cancelled, cpu_contract=cpu_contract)

    def _run_owned(self, plan, axis, function, activity, signs, states, width, rows, cancelled, *, cpu_contract=None):
        _check(cancelled)
        if plan == (("cpu", 0, rows),) and axis == "rows":
            return function(activity, signs, states, width, rows, validate_reserved=False)
        # This SAME wrapper is measured and used after selection. Device
        # identity, Main grants, host admission and coordinator cost count.
        if self._identity(self.policy.device_resources)[0] != self._dispatch_binding:
            raise RuntimeError("cooperative projection physical/Main binding changed")
        outputs = len(plan) + 2 if axis == "columns" else 3
        copied = activity.numel() + signs.numel() + (0 if states is None else states.numel()) if axis == "columns" else 0
        from .offload import NeuralStateResourcePause
        try:
            coordination = self.policy.reserve_ram(_CONTROL * (len(plan) + 1) + activity.shape[0] * rows * 8 * outputs + copied,
                "cooperative projection output and coordination")
        except NeuralStateResourcePause as error:
            # The dispatcher has not acquired an output or submitted work.
            # Only a settled admission denial can reconsider another route.
            from .measured_cooperative_search import CandidateUnavailable, candidate_capacity_denied
            if not candidate_capacity_denied(error): raise
            raise CandidateUnavailable("cooperative projection coordination does not fit the selected RAM allocation") from error
        with coordination:
            return self._dispatch(plan, axis, function, activity, signs, states, width, rows, cancelled, cpu_contract=cpu_contract)

    def _identity(self, manager, *, remember=True):
        topology = manager.topology()
        from .native_auto_placement import projection_allocations
        choices = projection_allocations(manager, topology)
        selected = [item for item in choices if item.get("enabled") is True]
        rows = {row["id"]: row for row in topology["devices"]}
        candidates = []
        for item in selected:
            identifier = item.get("deviceId", "")
            row = rows.get(identifier)
            relevant = (identifier in self.known_accelerators or identifier.startswith(("cuda:", "mps", "graphnpu:", "npu:", "tpu:", "lpu:", "xpu:"))
                or row and _projection_interface(row))
            if not relevant: continue
            if row is None: raise RuntimeError("an explicitly selected cooperative accelerator disappeared")
            if not row.get("projectionOnly") and getattr(self.policy, "_cooperative_projection_auto", False) is not True:
                continue  # A memory/storage checkbox is not compute authority.
            if _projection_interface(row):
                if remember:
                    self.known_accelerators.add(identifier)
                candidates.append(row)
        frames = []
        for row in candidates:
            grant = None if row.get("projectionOnly") else self.policy.shared_ledger.device_grant(self.policy.shared_resource_owner_id, row["executionDevice"])
            frames.append((_physical(row), _optional_identity(row),
                None if grant is None else tuple(sorted(grant.items()))))
        return (VERSION, str(torch.__version__), json.dumps(manager.settings, sort_keys=True, separators=(",", ":")), tuple(frames)), candidates

    def _dispatch(self, plan, axis, function, activity, signs, states, width, rows, cancelled, *, cpu_contract=None):
        with self.lock, self.cpu_operation():
            return self._dispatch_owned(plan, axis, function, activity, signs, states, width, rows,
                cancelled, cpu_contract=cpu_contract)

    def _dispatch_owned(self, plan, axis, function, activity, signs, states, width, rows, cancelled, *, cpu_contract=None):
        _check(cancelled)
        cpu_workers = sum(name == "cpu" for name, _first, _end in plan)
        if cpu_workers > 1:
            from .measured_cooperative_search import CandidateUnavailable
            if (cpu_contract is None or cpu_workers not in cpu_contract["choices"] or len(plan) > cpu_contract["maximum"]
                    or (axis != "rows" and (axis != "samples" or cpu_workers != len(plan) or width < 8
                        or plan != _cpu_prompt_plan(activity.shape[0], cpu_workers)))):
                raise CandidateUnavailable("CPU workers have no current admitted thread plan")
            if not _cpu_row_python_callbacks_clear(function):
                self.retire_unused_cpu_pool(())
                raise CandidateUnavailable("Python callbacks retain the ordinary CPU operation")
            if not cpu_row_current(cpu_contract, function, activity, signs, states):
                raise RuntimeError("CPU row primitive/input source changed before dispatch")
            if not self._cpu_pool(len(plan), cpu_contract):
                raise CandidateUnavailable("CPU row worker stacks do not fit the selected RAM allocation")
        output = (torch.zeros if axis == "columns" else torch.empty)((activity.shape[0], rows), dtype=torch.int64)
        stopped = threading.Event()
        def stop(): return stopped.is_set() or cancelled()
        stop.wait = stopped.wait  # Internal peers can wait for Stop without polling.
        def task(piece):
            name, first, end = piece
            if axis == "columns":
                c0, c1 = first * 4, min(width, end * 4)
                a, s = activity[:, c0:c1].contiguous(), signs[:, first:end].contiguous()
                t = None if states is None else states[:, c0:c1].contiguous()
                local_width, size = c1 - c0, rows
            else:
                a = activity[first:end].contiguous() if axis == "samples" else activity
                s = signs if axis == "samples" else signs[first:end].contiguous()
                t = states if axis == "samples" or states is None else states[first:end].contiguous()
                local_width, size = width, rows if axis == "samples" else end - first
            with torch.no_grad():
                _check(stop)
                if cpu_workers > 1 and not cpu_row_current(cpu_contract, function, activity, signs, states):
                    raise RuntimeError("CPU row primitive/input source changed before native work")
                result = function(a, s, t, local_width, size, validate_reserved=False) if name == "cpu" else self.runners[name].execute(function, a, s, t, local_width, size, stop)
                _check(stop)
                if result.device.type != "cpu" or result.dtype != torch.int64 or tuple(result.shape) != (a.shape[0], size):
                    raise RuntimeError("cooperative shard did not preserve exact CPU I64 geometry")
                if axis == "samples": output[first:end].copy_(result)
                elif axis == "columns": return result
                else: output[:, first:end].copy_(result)
        if len(plan) == 1:
            value = task(plan[0])
            if axis == "columns": output.add_(value)
            return output
        if self.executor is not None and self.executor._max_workers < len(plan):
            self.executor.shutdown(wait=True); self.executor = None
            if self._executor_lease is not None:
                self._executor_lease.release(); self._executor_lease = None; self._executor_stack_bytes = 0
                self._executor_worker_binding = None
        if self.executor is None: self.executor = ThreadPoolExecutor(max_workers=max(2, len(plan), len(self.runners) + 1), thread_name_prefix="omni-projection")
        # A callback can be installed while admission/pool setup happens. Do
        # not launch private shards, and never replay an already joined result
        # merely because instrumentation changes after its completed work.
        if cpu_workers > 1 and not _cpu_row_python_callbacks_clear(function):
            self.retire_unused_cpu_pool(())
            from .measured_cooperative_search import CandidateUnavailable
            raise CandidateUnavailable("Python callbacks changed before CPU worker submission")
        # TensorFold flashnext/tp consumes a ready local partial before its
        # peer transfer completes. Here only a mixed split-K projection has
        # that exact boundary: CUDA's owned queued transfers can start first,
        # and the private CPU I64 join can consume an already-fenced prefix
        # while the remaining independent shards still run.
        transfers = {index for index, (name, _first, _end) in enumerate(plan)
            if axis == "columns" and isinstance(self.runners.get(name), _GpuRunner)
            and getattr(self.runners[name], "_execution_mode", None) == _QUEUED_CUDA}
        order = (sorted(range(len(plan)), key=lambda index: (index not in transfers, index))
            if transfers else range(len(plan)))
        futures = [None] * len(plan)
        joined = 0
        worker_binding_changed = False
        try:
            for submitted_count, index in enumerate(order):
                context = copy_context()
                # Stack admission and old-pool retirement may invoke callbacks.
                # An executor creates threads lazily at submit(), not at its
                # constructor. Check the batch, and check again only before
                # submissions that could start further threads. The warm pool
                # and individual arithmetic shards do not resample this.
                if (cpu_workers > 1 and (not submitted_count or len(self.executor._threads) < self.executor._max_workers)
                        and _cpu_row_worker_binding() != cpu_contract["worker_binding"]):
                    worker_binding_changed = True
                    raise CandidateUnavailable("CPU worker stack or affinity changed before submission")
                futures[index] = self.executor.submit(context.run, task, plan[index])
            pending = set(futures)
            while pending:
                done, pending = wait(pending, timeout=.016, return_when=FIRST_COMPLETED)
                for future in done: future.result()  # Fail promptly, then Stop/join remaining peers.
                _check(cancelled)
                if transfers:
                    while joined < len(futures) and futures[joined].done():
                        # Completion order may differ; retain the original
                        # addition order and never expose a partial result.
                        output.add_(futures[joined].result())
                        joined += 1
            for future in futures: future.result()
            if axis == "columns":
                for future in futures[joined:]: output.add_(future.result())
        except BaseException:
            if not worker_binding_changed: stopped.set()
            submitted = tuple(future for future in futures if future is not None)
            for future in submitted: future.cancel()
            wait(submitted)  # Never release outputs/resource guards while workers own them.
            if worker_binding_changed:
                # The gate declined before submitting the incompatible
                # shard. Preserve a real Stop or hard error from any
                # previously started task, rather than inventing cancellation
                # and misclassifying the whole attempt as a soft fallback.
                for future in submitted:
                    if not future.cancelled(): future.result()
                _check(cancelled)
                self.retire_unused_cpu_pool(())
                _check(cancelled)
            raise
        if cpu_workers > 1 and not cpu_row_current(cpu_contract, function, activity, signs, states):
            raise RuntimeError("CPU row primitive/input source changed before joined return")
        return output

    def execute(self, function, activity, signs, states, width, rows, owner, manager, cancelled):
        with self.lock:
            if self.closed: raise RuntimeError("cooperative projection owner is closed")
            pager = getattr(owner, "_native_core_pager", None)
            kernel = (id(function), id(getattr(function, "__code__", None)))
            source = (id(owner), id(pager), kernel, getattr(pager, "mutation_revision", None), signs._version, None if states is None else states._version)
            geometry = (activity.shape[0], width, rows, tuple(activity.stride()), str(activity.dtype))
            key = (id(owner), geometry)
            entry = self.cache.get(key)
            if entry and entry.get("fast", {}).get("uses", 0) >= entry["cadence"]:
                entry["uses"] = entry["cadence"]
            quick = (id(manager), id(manager.settings), getattr(self.policy, "_cooperative_projection_auto", False))
            implementations_valid = not entry or all(mode not in {"native-packed", "vulkan", "vulkan-linux"}
                or getattr(self.runners.get(name), "_native_kernel_qualified", False)
                for name, mode in entry.get("deviceImplementations", {}).items())
            # Learned bytes are always freshly executed. Timing reuse across
            # revisions is explicitly a geometry-route inference, not an old
            # parameter/output proof. A new owner/pager never inherits it.
            if (entry and implementations_valid and entry["quick"] == quick and entry["source"][:3] == source[:3]
                    and entry["function"] is function and entry["code"] is getattr(function, "__code__", None)
                    and entry["pager"] is pager
                    and entry["owner"]() is owner and entry["uses"] < entry["cadence"]):
                entry["uses"] += 1
                entry["source"] = source
                self._dispatch_binding = entry["binding"]
                self._restore_implementations(entry.get("deviceImplementations", {}))
                return self._run(entry["plan"], entry["axis"], function, activity, signs, states, width, rows, cancelled)
            binding, candidates = self._identity(manager)
            if not candidates: return None
            self._dispatch_binding = binding
            prior = entry if (entry and entry["binding"] == binding and entry["source"][:3] == source[:3]
                and entry["owner"]() is owner and entry["function"] is function and entry["code"] is function.__code__) else None
            resume = prior if prior and prior.get("mixedSearchComplete") is False else None
            cadence = min(4096, prior["cadence"] * 2) if prior and not resume else 256
            if entry:
                if owner.__dict__.get("_cooperative_cpu_projection") is entry.get("fast"):
                    owner.__dict__.pop("_cooperative_cpu_projection", None)
                entry["lease"].release(); self.cache.pop(key, None)
            def signature(): return (id(owner), id(pager), (id(function), id(getattr(function, "__code__", None))), getattr(pager, "mutation_revision", None), signs._version, None if states is None else states._version)
            with self.policy.reserve_ram(_CONTROL + activity.shape[0] * rows * 40, "same-operation cooperative calibration"):
                cpu_plan = (("cpu", 0, rows),)
                samples = []
                reference = None
                for _ in range(3):
                    start = time.perf_counter_ns()
                    value = self._run(cpu_plan, "rows", function, activity, signs, states, width, rows, cancelled)
                    samples.append(time.perf_counter_ns() - start)
                    if reference is None: reference = value
                baseline = statistics.median(samples)
                ranked = [{"devices": ["cpu"], "axis": "rows", "elapsedNs": int(baseline), "samples": samples}]
                best, best_axis, best_ns = cpu_plan, "rows", baseline
                rates, names = {"cpu": 1 / max(1, baseline)}, ["cpu"]
                for row in candidates:
                    name = row["executionDevice"]
                    runner = self.runners.get(name)
                    if runner is None or _physical(runner.row) != _physical(row):
                        if runner is not None: runner.close()
                        runner_type = _GraphRunner if row.get("projectionOnly") else _OptionalRunner if row["backend"] in _OPTIONAL else _GpuRunner
                        runner = runner_type(self.policy, row)
                        self.runners[name] = runner
                    try:
                        runner.qualify(function, (binding, kernel, VERSION), cancelled)
                    except InterruptedError: raise
                    except (RuntimeError, ValueError, NotImplementedError) as error:
                        if getattr(error, "retirement_owner", None) is not None: raise
                        ranked.append({"devices": [name], "unavailable": type(error).__name__})
                        continue
                    names.append(name)
                from .measured_cooperative_search import CandidateUnavailable

                def uses_npu(plan):
                    return any(name.startswith(("npu:", "graphnpu:")) for name, _first, _end in plan)

                def measure(plan, axis, implementation=None, *, confirmed=None, incumbent=None):
                    nonlocal best, best_axis, best_ns
                    from .offload import NeuralStateResourcePause
                    elapsed = []
                    for _ in range(3):
                        start = time.perf_counter_ns()
                        def boundary():
                            _check(cancelled)
                            if time.perf_counter_ns() - start > max(2_000_000, best_ns * 1.2): raise _TooSlow("candidate already exceeds the measured incumbent")
                            return False
                        try: value = self._run(plan, axis, function, activity, signs, states, width, rows, boundary)
                        except _TooSlow:
                            ranked.append({"devices": [piece[0] for piece in plan], "axis": axis, "slowerThanIncumbent": True,
                                **({"implementation": implementation} if implementation is not None else {})})
                            return None
                        except CandidateUnavailable:
                            ranked.append({"devices": [piece[0] for piece in plan], "axis": axis,
                                "unavailableForGeometry": "current-resource-capacity"})
                            return None
                        except RuntimeError as error:
                            # Optional calibration must not make a valid CPU
                            # operation need a larger GPU/RAM allocation. Only
                            # measured capacity denial is an unfit candidate;
                            # stale grants, disappearance, cancellation and
                            # unknown cleanup always remain hard failures.
                            if (getattr(error, "retirement_owner", None) is not None
                                    or getattr(error, "device_reservation_retirement_owner", None) is not None): raise
                            status = error.status if isinstance(error, NeuralStateResourcePause) else {}
                            fits_denial = (status.get("memoryPressure") is True or status.get("enabled") is True
                                and status.get("capacityMeasured") is True and type(status.get("remainingBytes")) is int)
                            if not fits_denial and getattr(error, "cooperative_projection_capacity_denied", False) is not True: raise
                            ranked.append({"devices": [piece[0] for piece in plan], "axis": axis, "unavailableForGeometry": "current-resource-capacity",
                                **({"implementation": implementation} if implementation is not None else {})})
                            return None
                        amount = time.perf_counter_ns() - start
                        if not torch.equal(value, reference):
                            if not uses_npu(plan): raise RuntimeError("cooperative candidate changed the exact CPU projection result")
                            ranked.append({"devices": [piece[0] for piece in plan], "axis": axis,
                                "exactProjectionRejected": True})
                            return None
                        if confirmed is not None and not confirmed(): return None
                        elapsed.append(amount)
                    median = statistics.median(elapsed)
                    ranked.append({"devices": [piece[0] for piece in plan], "axis": axis, "elapsedNs": int(median), "samples": elapsed,
                        **({"implementation": implementation} if implementation is not None else {})})
                    if median < best_ns * .97 and (incumbent is None or median < incumbent * .97):
                        best, best_axis, best_ns = plan, axis, median
                    return median
                implementations_signature = tuple((name, bool(getattr(self.runners[name], "_native_kernel_qualified", False)),
                    bool(getattr(self.runners[name], "_native_kernel_rejected", False))) for name in names[1:])
                same_pool = (resume is not None and resume.get("poolNames") == tuple(names)
                    and resume.get("implementationSignature", implementations_signature) == implementations_signature)
                single_ns = dict(resume.get("singleNs", {})) if same_pool else {}
                device_implementations = dict(resume.get("deviceImplementations", {})) if same_pool else {}
                self._restore_implementations(device_implementations)
                for name in names[1:]:
                    if name in single_ns:
                        measured = single_ns[name]
                        ranked.append({"devices": [name], "elapsedNs": measured, "reusedGeometryTiming": True})
                    else:
                        runner = self.runners[name]
                        if (name.startswith("cuda:") or name == "mps") and getattr(runner, "_native_kernel_qualified", False):
                            native_mode = getattr(runner, "_native_implementation", "vulkan" if name == "mps" else "native-packed")
                            runner._execution_mode = "torch"
                            legacy = measure(((name, 0, rows),), "rows", "torch")
                            runner._execution_mode = native_mode
                            native = measure(((name, 0, rows),), "rows", native_mode)
                            packed_native = native_mode == "native-packed"
                            if packed_native and _pinned_cuda_runtime(name):
                                runner._execution_mode = _QUEUED_CUDA
                                queued = measure(((name, 0, rows),), "rows", _QUEUED_CUDA,
                                    confirmed=lambda: runner._last_queued_upload,
                                    incumbent=min((sample for sample in (legacy, native) if sample is not None), default=None))
                                if queued is not None and (native is None or queued < native * .97):
                                    native, native_mode = queued, _QUEUED_CUDA
                            if packed_native:
                                from .cuda_packed_integer import graph_candidate_geometry
                                if graph_candidate_geometry(activity, states, width, rows):
                                    runner._execution_mode = _GRAPH_CUDA
                                    captured = measure(((name, 0, rows),), "rows", _GRAPH_CUDA,
                                        confirmed=lambda: runner._last_cuda_graph,
                                        incumbent=min((sample for sample in (legacy, native) if sample is not None), default=None))
                                    if captured is not None and (native is None or captured < native * .97):
                                        native, native_mode = captured, _GRAPH_CUDA
                            if native is not None and (legacy is None or native < legacy * .97):
                                measured, device_implementations[name] = native, native_mode
                            else:
                                measured, device_implementations[name] = legacy, "torch"
                            runner._execution_mode = device_implementations[name]
                        else:
                            if hasattr(runner, "_execution_mode"):
                                runner._execution_mode = "torch"
                                device_implementations[name] = "torch"
                            measured = measure(((name, 0, rows),), "rows")
                        single_ns[name] = measured
                    rates[name] = 1 / max(1, measured if measured is not None else baseline * 4)
                if same_pool and resume["plan"] != cpu_plan:
                    measure(resume["plan"], resume["axis"])
                from .cooperative_projection_plans import group_batch
                cursor = resume.get("mixedCursor") if same_pool else None
                batch = group_batch(names, cursor, limit=16)
                consumed_cursor = cursor
                visited = int(resume.get("mixedGroupsVisited", 0)) if same_pool else 0
                complete = not batch.groups and batch.complete
                mixed_start = time.perf_counter_ns()
                # Calibration only, never a runtime token/work limit. Even
                # enormous pools keep all members and resume the lazy sweep.
                mixed_budget = int(min(50_000_000, max(5_000_000, baseline * 8)))
                seen = set()
                for group, checkpoint in zip(batch.groups, batch.cursors):
                    if visited > (int(resume.get("mixedGroupsVisited", 0)) if same_pool else 0) and time.perf_counter_ns() - mixed_start >= mixed_budget:
                        break
                    for axis, extent in (("rows", rows), ("samples", activity.shape[0]), ("columns", (width + 3) // 4)):
                        for weights in (None, rates):
                            plan = _partitions(group, extent, weights)
                            if not plan or (axis, plan) in seen: continue
                            seen.add((axis, plan)); measure(plan, axis)
                    consumed_cursor = checkpoint
                    visited = batch.total_groups if checkpoint is None else checkpoint["emitted"]
                    complete = checkpoint is None
                if not complete: cadence = 4
                if signature() != source or self._identity(manager)[0] != binding:
                    raise RuntimeError("projection source/Main selection changed during measured calibration")
                lease = self.policy.reserve_ram(_CONTROL + len(candidates) * 2048 + len(ranked) * 1024, "retained measured projection plan metadata")
                self.cache[key] = {"binding": binding, "source": source, "calibratedSource": source, "quick": quick,
                    "owner": weakref.ref(owner), "function": function, "code": getattr(function, "__code__", None), "pager": pager,
                    "plan": best, "axis": best_axis, "lease": lease, "uses": 0, "cadence": cadence,
                    "poolNames": tuple(names), "singleNs": single_ns, "mixedCursor": consumed_cursor,
                    "deviceImplementations": device_implementations, "implementationSignature": implementations_signature,
                    "mixedGroupsVisited": visited, "mixedSearchComplete": complete}
                if best == cpu_plan:
                    self.cache[key]["fast"] = _CpuFastPlan(policy=self.policy, settings=manager.settings, pager=pager,
                        geometry=geometry[:3], function=function, code=getattr(function, "__code__", None), uses=0, cadence=cadence)
                    owner.__dict__["_cooperative_cpu_projection"] = self.cache[key]["fast"]
                    self.policy._cooperative_cpu_winners = True
                else:
                    owner.__dict__.pop("_cooperative_cpu_projection", None)
                self.last = {"version": VERSION, "geometry": geometry[:3], "selectedDevices": [piece[0] for piece in best],
                    "partitionAxis": best_axis, "cooperative": len(best) > 1, "measuredCpuNs": int(baseline),
                    "measuredSelectedNs": int(best_ns), "includesUploadComputeReadbackAndCoordination": True,
                    "routeReuse": "measured-geometry-inference-with-current-source-parameters", "recalibrationCalls": cadence,
                    "eligibleDevices": list(names), "mixedSearchComplete": complete,
                    "selectedDeviceImplementations": {name: device_implementations[name] for name, _first, _end in best if name in device_implementations},
                    "selectionScope": "best-measured-so-far" if not complete else "best-measured-eligible-partitions",
                    "mixedGroupsVisited": visited if visited <= (1 << 53) - 1 else str(visited),
                    "mixedGroupsTotal": batch.total_groups if batch.total_groups <= (1 << 53) - 1 else str(batch.total_groups),
                    "wholeBrainSpeedMeasured": False, "candidates": ranked}
                return reference if best == cpu_plan else self._run(best, best_axis, function, activity, signs, states, width, rows, cancelled)

    def close(self):
        with self.lock:
            if self.closed: return
            if self.executor is not None: self.executor.shutdown(wait=True, cancel_futures=True); self.executor = None
            if self._executor_lease is not None:
                self._executor_lease.release(); self._executor_lease = None; self._executor_stack_bytes = 0
                self._executor_worker_binding = None
            self._retire_pending_pools()
            for runner in self.runners.values(): runner.close()
            for entry in self.cache.values():
                source = entry["owner"]()
                if source is not None and source.__dict__.get("_cooperative_cpu_projection") is entry.get("fast"):
                    source.__dict__.pop("_cooperative_cpu_projection", None)
                entry["lease"].release()
            self.cache.clear(); self.runners.clear(); self.closed = True


def reclaim_optional_cpu_row_workers(policy):
    """Retire only an idle registered CPU-row cache, never active model work."""
    module = sys.modules.get(__package__ + ".standard_measured_projection")
    adapter = getattr(policy, "__dict__", {}).get("_standard_measured_projection")
    if (module is None or type(adapter) is not getattr(module, "_StandardSearch", None)
            or adapter.policy is not policy or adapter.closed or adapter.closing): return False
    controller, search = adapter.controller, adapter.search
    if (type(controller) is not _Controller or type(search) is not getattr(module, "MeasuredCooperativeSearch", None)
            or controller.policy is not policy
            or controller.closed or search.closed or controller._executor_lease is None or controller._cpu_reclaiming): return False
    # Match ordinary adapter -> search -> controller lock order, without
    # blocking another thread or joining the current pool's own worker.
    locks = (adapter.lock, search.lock, controller.lock)
    acquired, claimed = [], False
    try:
        for lock in locks:
            if not lock.acquire(blocking=False): return False
            acquired.append(lock)
        if (getattr(policy, "__dict__", {}).get("_standard_measured_projection") is not adapter
                or controller._cpu_operations or controller._cpu_setups or controller._pending_pools
                or controller._cpu_reclaiming or controller._executor_lease is None
                or controller.executor is not None and threading.current_thread() in controller.executor._threads):
            return False
        controller._cpu_reclaiming = True
        claimed = True
        try:
            controller.retire_unused_cpu_pool(())
        except Exception:
            return False  # Original owner retains failed release custody.
        if controller._executor_lease is not None: return False
        for state in search.states.values():
            committed = state.get("committed")
            if committed is None or sum(piece[0] == "cpu" for piece in committed[0]) < 2: continue
            axis, extent = state["axes"][0]
            ordinary = ((state["incumbent"], 0, extent),), axis
            was_last = search.last is state["status"]
            state["committed"], state["plan"], state["axis"] = ordinary, ordinary[0], ordinary[1]
            baseline = state.get("incumbentNs", state["bestNs"])
            state["bestNs"], state["workerRegressionStreak"] = baseline, 0
            state["status"] = {**state["status"], "selectedDevices": [state["incumbent"]],
                "partitions": ordinary[0], "partitionAxis": ordinary[1],
                "measuredSelectedNs": baseline, "idleCPUWorkersReclaimed": True}
            if was_last:
                search.last = state["status"]
                if adapter.last is not None and adapter.last.get("cpuRowWorkers", 0) > 1:
                    adapter.last = {**adapter.last, **state["status"], "cpuRowWorkers": 1}
                    adapter.last.pop("cpuThreadPlanSha256", None)
        return True
    finally:
        if claimed: controller._cpu_reclaiming = False
        for lock in reversed(acquired): lock.release()


def maybe_cooperative_projection(function, activity, signs, states, width, rows, owner, *, transpose=False):
    from .acceleration import acceleration_enabled
    if not acceleration_enabled() or PRIVATE_OPERATION.get():
        return None  # Private CPU trials must keep their declared CPU route.
    from .trusted_backend_extensions import current_backend_fingerprint
    if current_backend_fingerprint() is not None:
        return None
    if (not is_original_standard_i8_operator(function) or transpose or owner is None
            or activity.device.type != "cpu" or activity.dtype != torch.int8 or rows < 1 or activity.shape[0] < 1):
        return None
    policy = getattr(getattr(owner, "_native_core_pager", None), "shared_resource_policy", None)
    manager = getattr(policy, "device_resources", None)
    from .regional_execution import _ACTIVE_REGIONAL
    if _ACTIVE_REGIONAL.get() is not None:
        return None  # A reviewed per-operation/region target outranks Auto.
    if manager is not None and ((manager.settings.get("regionalExecution") or {}).get("enabled") is True
            or callable(getattr(manager, "regional_execution_provider", None)) and manager.regional_execution_provider().get("active") is True):
        return None
    automatic = getattr(policy, "_cooperative_projection_auto", False) is True
    if manager is None or not any(item.get("enabled") is True and (automatic
            or str(item.get("deviceId", "")).startswith("graphnpu:")) for item in manager.settings.get("allocations", ())):
        return None
    from .graph_npu_projection import _projection_cancelled
    controller = policy.__dict__.get("_cooperative_projection_controller")
    if controller is None:
        controller = _Controller(policy)
        policy.__dict__["_cooperative_projection_controller"] = controller
    return controller.execute(function, activity, signs, states, width, rows, owner, manager, _projection_cancelled(policy))


def close_cooperative_projection(policy):
    measured = getattr(policy, "__dict__", {}).get("_standard_measured_projection")
    if measured is not None:
        measured.close()
        policy.__dict__.pop("_standard_measured_projection", None)
    from .ultra_cpu_projection import close_ultra_operator_routing
    close_ultra_operator_routing(policy)
    from .basic_measured_projection import close_basic_measured_projection
    close_basic_measured_projection(policy)
    controller = getattr(policy, "__dict__", {}).get("_cooperative_projection_controller")
    if controller is not None:
        controller.close()
        policy.__dict__.pop("_cooperative_projection_controller", None)


def cooperative_projection_status(policy):
    values = getattr(policy, "__dict__", {})
    measured = values.get("_standard_measured_projection")
    if measured is not None and measured.last is not None and not measured.closed:
        return {**measured.last, "routingFamily": "standard", "retirementPending": measured.closing}
    basic = values.get("_basic_measured_projection_status")
    if isinstance(basic, dict):
        return {**basic, "routingFamily": "basic"}
    if values.get("_cooperative_ultra_projection_auto"):
        from .ultra_cpu_projection import ultra_operator_routing_status
        ultra = ultra_operator_routing_status(policy)
        if ultra:
            return {"routingFamily": "ultra", "operators": ultra, "wholeBrainSpeedMeasured": False}
    controller = getattr(policy, "__dict__", {}).get("_cooperative_projection_controller")
    return None if controller is None else controller.last


# Code-only original-definition metadata. LOCAL masks are queried freshly at
# every decision, including on equal-but-distinct live caller code objects.
_CPU_ROW_CONTROLLER = _Controller
_CPU_ROW_FUNCTION_BINDINGS = tuple((name, value, value.__code__) for name, value in tuple(globals().items())
    if type(value) is types.FunctionType and value.__module__ == __name__)
_CPU_ROW_METHOD_BINDINGS = tuple((name, value, value.__code__, getattr(value, "__wrapped__", None),
        getattr(getattr(value, "__wrapped__", None), "__code__", None))
    for name, value in vars(_CPU_ROW_CONTROLLER).items() if type(value) is types.FunctionType)
_CPU_ROW_NATIVE_BINDINGS = tuple((name, value, getattr(value, "__code__", None),
        getattr(value, "__wrapped__", None), getattr(getattr(value, "__wrapped__", None), "__code__", None))
    for name in ("packed_forward_i8", "_check", "_finish", "_library", "is_original_standard_i8_operator")
    for value in (getattr(_cpu_row_native, name),))
_CPU_ROW_GRAD_BINDINGS = tuple((name, value, value.__code__) for name in
    ("__init__", "__enter__", "__exit__", "__call__", "clone")
    if type(value := getattr(torch.no_grad, name, None)) is types.FunctionType)
_cpu_row_external_bindings = []
_owner = _names = _name = _original = None
try:
    for _owner, _names in ((torch.set_grad_enabled, ("__init__", "__enter__", "__exit__")),
            (threading.Thread, ("__init__", "start", "run")),
            (_cpu_row_executor_module, ("_worker",)),
            (_cpu_row_executor_module._WorkItem, ("run",)),
            (_cpu_row_executor_module.ThreadPoolExecutor, ("__init__", "submit", "_adjust_thread_count", "shutdown"))):
        for _name in _names:
            _original = vars(_owner).get(_name)
            if type(_original) is not types.FunctionType:
                raise TypeError("unknown CPU worker callback wrapper")
            _cpu_row_external_bindings.append((_owner, _name, _original, _original.__code__))
    for _owner in (threading.Thread, threading.Event, threading.Condition, _cpu_row_futures_base.Future,
            _cpu_row_futures_base._AcquireFutures, _cpu_row_futures_base._Waiter,
            _cpu_row_futures_base._FirstCompletedWaiter):
        for _name, _original in vars(_owner).items():
            if type(_original) is types.FunctionType:
                _cpu_row_external_bindings.append((_owner, _name, _original, _original.__code__))
    for _name in ("wait", "_create_and_install_waiters"):
        _original = vars(_cpu_row_futures_base).get(_name)
        if type(_original) is not types.FunctionType:
            raise TypeError("unknown CPU completion callback wrapper")
        _cpu_row_external_bindings.append((_cpu_row_futures_base, _name, _original, _original.__code__))
    _CPU_ROW_EXTERNAL_BINDINGS = tuple(_cpu_row_external_bindings)
except (AttributeError, TypeError):
    _CPU_ROW_EXTERNAL_BINDINGS = ()
_CPU_ROW_CODE_ROOTS = _CPU_ROW_CODE_TREE(tuple(code for _name, _function, code in _CPU_ROW_FUNCTION_BINDINGS)
    + tuple(code for _name, _function, code in _CPU_ROW_CALLBACK_BINDINGS)
    + tuple(code for _name, _function, code in _CPU_ROW_GRAD_BINDINGS)
    + tuple(code for _owner, _name, _function, code in _CPU_ROW_EXTERNAL_BINDINGS)
    + tuple(code for _name, _function, original, _wrapped, wrapped_code in
        (*_CPU_ROW_METHOD_BINDINGS, *_CPU_ROW_NATIVE_BINDINGS)
        for code in (original, wrapped_code) if type(code) is types.CodeType))
if not _CPU_ROW_EXTERNAL_BINDINGS: _CPU_ROW_CODE_ROOTS = None
del _cpu_row_external_bindings, _owner, _names, _name, _original


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
