"""Measured Ultra operator cooperation without moving or duplicating a brain.

Only independent samples/output coordinates are divided. The caller's original
projection remains the incumbent, including its accumulation/casting law.
Immutable packed tiles are read on the actual owner thread; workers receive
bounded activity and packed contacts, never learned owners or mutation powers.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager, nullcontext, ExitStack
from contextvars import ContextVar, copy_context
import json
import math
import threading
import time
import weakref

import torch

from .measured_cooperative_search import MeasuredCooperativeSearch, CandidateUnavailable
from .ultra_operator_kernel import CPU_LAW, DEVICE_LAW, UltraOperatorRunner, cpu_tile, same_projection_bits
from .ultra_torch_layout import ROW_TILE, COLUMN_TILE, BATCH_TILE


_ACTIVE = ContextVar("ultra_measured_projection", default=False)
_ROUTERS = weakref.WeakKeyDictionary()
_ROUTERS_LOCK = threading.RLock()
_BACKENDS = frozenset({"mps", "cuda", "npu", "tpu", "lpu", "xpu"})
_CPU_ONLY_REFRESH_SECONDS = 5.0


def _check(cancelled):
    if cancelled(): raise InterruptedError("Ultra measured projection stopped")


def _name(device):
    value = torch.device(device)
    return "mps" if value.type == "mps" else str(value)


@contextmanager
def _suppressed():
    token = _ACTIVE.set(True)
    try: yield
    finally: _ACTIVE.reset(token)


def _host(resources):
    from .ultra_host_resources import UltraHostResources
    method = getattr(resources, "device_allocator", None)
    host = getattr(method, "__self__", None)
    if type(host) is not UltraHostResources or getattr(method, "__func__", None) is not UltraHostResources.device_allocator:
        return None
    return host


def _source(snapshot):
    parent = getattr(snapshot, "parent", snapshot)
    return (getattr(parent, "epoch", None), getattr(parent, "revision", None),
        id(getattr(parent, "authority_matrix", None) or parent.matrix),
        id(getattr(parent, "authority_bias", None) or parent.bias), float(snapshot.scale))


def _row_identity(row):
    backend = row.get("backend")
    sdk = ()
    if backend in {"npu", "tpu", "lpu", "xpu"}:
        from .optional_packed_kernels import _sdk_identity
        sdk = (_sdk_identity(row["executionDevice"], row), id(getattr(torch, backend, None)))
    return tuple((key, str(row.get(key))) for key in
        ("id", "backend", "executionDevice", "memoryGroupId", "unifiedMemory", "totalBytes")), sdk


class UltraOperatorRouter:
    def __init__(self, host):
        self.host, self.policy = host, host.policy
        self.search = MeasuredCooperativeSearch(reserve_ram=host.reserve_ram)
        self.lock, self.runners, self.unavailable = threading.RLock(), {}, {}
        self.pool, self.stack, self.workers, self.closed = None, None, 0, False
        self._pending_pools = []
        self._cpu_only = None
        with _ROUTERS_LOCK: _ROUTERS.setdefault(self.policy, weakref.WeakSet()).add(self)

    def _identity(self):
        from .shared_resource_ledger import SharedQuotaPause
        manager = self.policy.device_resources
        topology = manager.topology()
        explicit = manager.settings.get("allocations", ())
        declared = {item["deviceId"] for item in explicit}
        from .native_auto_placement import projection_allocations
        choices = projection_allocations(manager, topology)
        enabled = {item["deviceId"] for item in choices if item.get("enabled") is True}
        rows, frames, pending = {}, [], []
        for row in topology["devices"]:
            name, backend = row.get("executionDevice"), row.get("backend")
            if row.get("id") not in enabled or backend not in _BACKENDS or row.get("projectionOnly"):
                continue
            if not isinstance(name, str): continue
            if backend == "mps" and name != "mps" or backend != "mps" and not name.startswith(backend + ":"):
                continue
            if row.get("tensorStorageSupported") is not True and backend not in {"cuda", "mps"}:
                continue
            try:
                grant = self.policy.shared_ledger.device_grant(self.policy.shared_resource_owner_id, name)
            except SharedQuotaPause as error:
                if (row["id"] in declared or error.status.get("deviceGrantVerified") is not False
                        or error.status.get("executionDevice") != name):
                    raise
                # RCC's automatic selection isn't a grant. A probed default
                # may use the original route until Main authorizes this device.
                pending.append((name, _row_identity(row)))
                continue
            frames.append((name, tuple(sorted(grant.items())), _row_identity(row)))
            rows[name] = row
        binding = (id(manager), str(torch.__version__), json.dumps(manager.settings, sort_keys=True, separators=(",", ":")),
            tuple(frames), tuple(pending))
        return binding, rows, bool(pending)

    def _cpu_key(self, owner):
        manager = self.policy.device_resources
        native = getattr(owner.executor, "native", None)
        settings = tuple(tuple(sorted(item.items())) for item in manager.settings.get("allocations", ()))
        return (id(manager), id(manager.settings), settings, getattr(manager, "_topology_revision", None),
            getattr(native, "sha256", None))

    def cpu_incumbent_only(self, owner, values):
        # Preserve original parallel CPU role work when no compatible extra
        # operator exists. Revisit automatic discovery periodically even if no
        # other call touches the device manager or manual settings.
        cached = self._cpu_only
        return (values.device.type == "cpu" and not self.closed and cached is not None
            and time.monotonic() < cached[1] and cached[0] == self._cpu_key(owner))

    def _pool(self, count):
        if count < 2 or self.workers >= count: return
        try:
            lease = self.host.reserve_ram(count * 8 * 1024 * 1024, "Ultra cooperative operator worker stacks")
        except Exception as error:
            from .offload import NeuralStateResourcePause
            if not isinstance(error, NeuralStateResourcePause): raise
            return  # Same selected work executes serially/through the smaller pool.
        pending = [None, lease]
        self._pending_pools.append(pending)
        try:
            candidate = pending[0] = ThreadPoolExecutor(max_workers=count, thread_name_prefix="ultra-operator")
            old, old_lease = self.pool, self.stack
            if old is not None: old.shutdown(wait=True)
            if old_lease is not None: old_lease.release()
        except BaseException as error:
            try: self._retire_pending_pools()
            except BaseException as cleanup:
                cleanup.retirement_owner, cleanup.operation_error = self, error
                raise
            raise
        self.pool, self.stack, self.workers = candidate, lease, count
        self._pending_pools.remove(pending)

    def _retire_pending_pools(self):
        while self._pending_pools:
            pool, lease = self._pending_pools[0]
            if pool is not None: pool.shutdown(wait=True)
            lease.release()
            self._pending_pools.pop(0)

    def _jobs(self, jobs, law, executor, cancelled):
        stop_event = threading.Event()
        def stop(): return stop_event.is_set() or cancelled()
        def task(job):
            name, matrix, incoming, _samples, _target = job
            with torch.no_grad():
                _check(stop)
                if name == "cpu": return cpu_tile(matrix, incoming, transpose=self._transpose, law=law, executor=executor, cancelled=stop)
                if name not in self.runners or law not in self.runners[name].receipts:
                    raise CandidateUnavailable("Ultra original home has no qualified sliced operator for this numerical law")
                return self.runners[name].execute(matrix, incoming, transpose=self._transpose, law=law, cancelled=stop)
        if len(jobs) < 2 or self.pool is None: return [task(job) for job in jobs]
        futures = []
        try:
            for job in jobs: futures.append(self.pool.submit(copy_context().run, task, job))
            pending = set(futures)
            while pending:
                done, pending = wait(pending, timeout=.016, return_when=FIRST_COMPLETED)
                for future in done: future.result()
                _check(cancelled)
            return [future.result() for future in futures]
        except BaseException:
            stop_event.set()
            for future in futures: future.cancel()
            wait(futures)
            raise

    @contextmanager
    def _prepared_jobs(self, owner, values, matrix, plan, axis, row, row_end, column, col_end,
                       start, end, transpose, dtype, native_scope, capability, cancelled):
        from .ultra_torch import _activity, _matrix_tile, _unravel
        with ExitStack() as admitted:
            jobs = []
            for name, first, last in plan:
                r0, r1, c0, c1, s0, s1 = row, row_end, column, col_end, start, end
                if axis == "samples": s0, s1 = max(start, first), min(end, last)
                elif transpose: c0, c1 = max(column, first), min(col_end, last)
                else: r0, r1 = max(row, first), min(row_end, last)
                if min(r1 - r0, c1 - c0, s1 - s0) <= 0: continue
                _check(cancelled)
                repeated = sum(r0 <= contact.row < r1 and c0 <= contact.column < c1
                    for contact in matrix.parallel.iter_contacts())
                size = 32768 + (r1 - r0) * (c1 - c0) * 32 + repeated * 192
                size += (s1 - s0) * ((r1 - r0) + (c1 - c0)) * 32
                lease = owner.resources.acquire(size, "Ultra routed immutable packed tile and activity copies")
                admitted.callback(owner._release_lease, lease, capability=capability)
                tile = _matrix_tile(matrix, r0, r1 - r0, c0, c1 - c0)
                with native_scope():
                    offset, extent = (r0, r1 - r0) if transpose else (c0, c1 - c0)
                    if values.device.type == "cpu":
                        incoming = _activity(values, s0, s1 - s0, offset, extent)
                    else:
                        selected = (values.view(-1, values.shape[-1])[s0:s1, offset:offset + extent]
                            if values.is_contiguous() else torch.stack([values[_unravel(index,
                                values.shape[:-1])][offset:offset + extent] for index in range(s0, s1)]))
                        incoming = selected.detach().to(device="cpu", copy=True)
                if dtype != incoming.dtype: incoming = incoming.to(dtype=dtype)
                jobs.append((name, tile, incoming, (s0, s1), c0 if transpose else r0))
            yield jobs

    def execute(self, owner, values, snapshot, *, transpose, use_bias, capability, original):
        from .ultra_device_activity import current_device_activity
        from .graph_npu_projection import _projection_cancelled
        cancelled = _projection_cancelled(self.policy)
        with self.lock:
            if self.closed: raise RuntimeError("Ultra measured operator owner is closed")
            owner._require_capability(capability)
            matrix, home = snapshot.matrix, _name(values.device)
            law = CPU_LAW if values.device.type == "cpu" else DEVICE_LAW
            dtype = torch.float64 if law == CPU_LAW else torch.float32
            if law == DEVICE_LAW and values.dtype == torch.float64:
                return original()  # No implicit narrowing of an F64 activity.
            batch, returned = math.prod(values.shape[:-1]), matrix.columns if transpose else matrix.rows
            if not batch or not returned: return original()
            binding, rows, awaiting_default = self._identity()
            input_origin = (values._version, tuple(values.shape), tuple(values.stride()))
            activity = current_device_activity()
            if home != "cpu" and activity is None:
                raise RuntimeError("Ultra routed activity lost its original same-owner native scope")
            def native_scope(): return nullcontext() if activity is None else activity.for_thread()
            def valid():
                owner._require_capability(capability)
                if snapshot.closed or input_origin != (values._version, tuple(values.shape), tuple(values.stride())):
                    raise RuntimeError("Ultra routed source changed during its original owner operation")
                if self._identity()[0] != binding: raise RuntimeError("Ultra routed Main/device allocation changed during work")
                return True
            # Off-home candidates have their own actually measured closed-op
            # proof, not a storage/native-brain label or an advertised backend.
            with (nullcontext() if activity is None else activity.external_callback()), _suppressed():
                names = [home]
                source_contract = getattr(getattr(owner.executor, "native", None), "sha256", None) if law == CPU_LAW else law
                for name, row in rows.items():
                    # Hardware/SDK arithmetic rejection survives a harmless
                    # quota epoch change. Capacity refusals are never cached.
                    stamp = (name, law, source_contract, _row_identity(row))
                    if stamp in self.unavailable: continue
                    runner = self.runners.get(name)
                    if runner is None or _row_identity(runner.row) != _row_identity(row):
                        if runner is not None: runner.close()
                        runner = self.runners[name] = UltraOperatorRunner(self.policy, row)
                    try: runner.qualify(law, cancelled, reference=owner.executor if law == CPU_LAW else None)
                    except InterruptedError: raise
                    except (RuntimeError, ValueError, TypeError, NotImplementedError) as error:
                        if getattr(error, "retirement_owner", None) is not None: raise
                        if not (getattr(error, "cooperative_projection_capacity_denied", False)
                                or isinstance(getattr(error, "status", None), dict)):
                            self.unavailable[stamp] = str(error)
                        continue
                    if name != home: names.append(name)
                if home != "cpu": names.append("cpu")
                names = tuple(dict.fromkeys(names))
                if len(names) == 1:
                    if home == "cpu" and not awaiting_default and all((name, law, source_contract, _row_identity(row)) in self.unavailable
                            for name, row in rows.items() if name != home):
                        self._cpu_only = (self._cpu_key(owner), time.monotonic() + _CPU_ONLY_REFRESH_SECONDS)
                    with native_scope(): return original()
                self._cpu_only = None
                self._pool(len(names))
                self._transpose = transpose
                source = _source(snapshot)
                def run(plan, axis, stopped):
                    valid(); _check(stopped)
                    if len(plan) == 1 and plan[0][0] == home:
                        with native_scope(): return original()
                    size = batch * returned * values.element_size()
                    with self.host.reserve_ram(size + len(plan) * (65536 + BATCH_TILE * (ROW_TILE + COLUMN_TILE) * 32),
                            "Ultra measured projection outputs, reads, transfers and coordination"):
                        output = torch.zeros((batch, returned), dtype=values.dtype, device="cpu")
                        for row in range(0, matrix.rows, ROW_TILE):
                            for column in range(0, matrix.columns, COLUMN_TILE):
                                row_end, col_end = min(matrix.rows, row + ROW_TILE), min(matrix.columns, column + COLUMN_TILE)
                                sample_tile = min(BATCH_TILE, max(1, 65536 // (8 * max(1,
                                    row_end - row if transpose else col_end - column))))
                                for start in range(0, batch, sample_tile):
                                    with self._prepared_jobs(owner, values, matrix, plan, axis, row, row_end, column, col_end,
                                            start, min(batch, start + sample_tile), transpose, dtype, native_scope, capability, stopped) as jobs:
                                        results = self._jobs(jobs, law, owner.executor if law == CPU_LAW else None, stopped)
                                        for job, result in zip(jobs, results):
                                            s0, s1 = job[3]; target = job[4]
                                            scaled = (result * torch.tensor(snapshot.scale, dtype=dtype)).to(dtype=values.dtype)
                                            output[s0:s1, target:target + result.shape[1]].add_(scaled)
                        if use_bias:
                            if snapshot.bias is None or snapshot.bias.shape != (1, matrix.rows):
                                raise ValueError("Ultra routed bias differs from its original companion")
                            for column in range(0, matrix.rows, COLUMN_TILE):
                                count = min(COLUMN_TILE, matrix.rows - column)
                                bias = list(snapshot.bias.decode_tile(0, 1, column, count)[0])
                                for contact in snapshot.bias.parallel.iter_contacts():
                                    if column <= contact.column < column + count: bias[contact.column - column] += contact.weight
                                if law == CPU_LAW:
                                    output[:, column:column + count].add_(torch.tensor(bias, dtype=values.dtype) * snapshot.scale)
                                else:
                                    output[:, column:column + count].add_((torch.tensor(bias, dtype=torch.float32) *
                                        torch.tensor(snapshot.scale, dtype=torch.float32)).to(values.dtype))
                        if not bool(torch.isfinite(output).all()): raise ValueError("Ultra routed output overflows its activity dtype")
                        valid(); _check(stopped)
                        result = output.reshape(*values.shape[:-1], returned)
                        if home == "cpu": return result
                        with native_scope():
                            return activity.allocator.from_cpu(result.contiguous(), device=values.device,
                                purpose="Ultra measured output returned to original owned home")
                def matches(value, reference):
                    with native_scope(): return same_projection_bits(value, reference)
                key = (id(owner), law, transpose, use_bias, tuple(values.shape), str(values.dtype), tuple(matrix.shape))
                def synchronize():
                    if home != "cpu":
                        from .cooperative_projection import _sync
                        _sync(home)
                return self.search.execute(key=key, binding=(binding, source), names=names, incumbent=home,
                    extents={"samples": batch, "output-rows": returned}, run=run, matches=matches,
                    cancelled=cancelled, validate=valid, synchronize=synchronize)

    def close(self):
        with self.lock:
            if self.closed: return
            self._retire_pending_pools()
            if self.pool is not None: self.pool.shutdown(wait=True); self.pool = None
            if self.stack is not None: self.stack.release(); self.stack = None
            self.search.close()
            for runner in self.runners.values(): runner.close()
            self.runners.clear(); self.unavailable.clear(); self.closed = True


def maybe_project(owner, values, snapshot, *, transpose, use_bias, capability, original):
    from .acceleration import acceleration_enabled
    if not acceleration_enabled() or _ACTIVE.get(): return None
    from .operation_auto_registry import PRIVATE_OPERATION
    from .regional_execution import _ACTIVE_REGIONAL
    if PRIVATE_OPERATION.get() or _ACTIVE_REGIONAL.get() is not None: return None
    host = _host(owner.resources)
    if host is None or getattr(host.policy, "_cooperative_ultra_projection_auto", False) is not True: return None
    manager = host.policy.device_resources
    if manager is None or (manager.settings.get("regionalExecution") or {}).get("enabled") is True: return None
    provider = getattr(manager, "regional_execution_provider", None)
    if callable(provider) and provider().get("active") is True: return None
    from .trusted_backend_extensions import current_backend_fingerprint
    if current_backend_fingerprint() is not None: return None
    from .ultra_native_kernel import UltraProjectionExecutor
    if type(owner.executor) is not UltraProjectionExecutor or owner.executor.reserve is not None: return None
    router = host.operator_router()
    def incumbent():
        with _suppressed(): return original()
    if router.cpu_incumbent_only(owner, values): return incumbent()
    return router.execute(owner, values, snapshot, transpose=transpose, use_bias=use_bias, capability=capability, original=incumbent)


def close_ultra_operator_routing(policy):
    with _ROUTERS_LOCK:
        try: routers = tuple(_ROUTERS.get(policy, ()))
        except TypeError: return  # Inert ordinary/transport facades never registered a router.
    for router in routers: router.close()


def ultra_operator_routing_status(policy):
    with _ROUTERS_LOCK:
        try: routers = tuple(_ROUTERS.get(policy, ()))
        except TypeError: return []
    return [{**router.search.status(), "unavailableOperatorLaws": len(router.unavailable),
        "wholeBrainNativeClaim": False} for router in routers if not router.closed]
