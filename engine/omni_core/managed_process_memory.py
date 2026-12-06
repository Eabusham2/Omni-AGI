"""Bounded managed-family RSS sampling, not OS-enforced memory isolation.

Only the trusted desktop launcher sets OMNI_MEMORY_OWNER_PID and its optional
brain-worker-family scope. Standalone CLI defaults to its own PID and descendants,
never the parent terminal/SSH shell. Brain scope also measures the full app family.
RSS sums conservatively double-count pages shared by managed processes.
"""

from __future__ import annotations

import os
import errno
import subprocess
import sys
import threading
import time
import weakref
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional, Tuple


MAX_PROCESS_ROWS = 32768
MAX_TABLE_BYTES = 2 * 1024 * 1024
SAMPLE_INTERVAL_SECONDS = 1.0


class _CustodyObservationChanged(ValueError):
    """Only a compatible Main publication refresh permits one fresh OS read."""


_OBSERVATION_VALIDATION_MESSAGES = frozenset({
    "native process custody requires its current main-issued session/actor",
    "native process custody requires its trusted main root",
    "native process custody has no exact current main session",
    "native process custody exceeds its metadata envelope",
    "native process custody repeats an invalid actor",
    "native process custody repeats an invalid process",
    "native process actor was not explicitly prepared by main",
    "native process custody main/worker incarnation is absent or changed",
    "native process custody has no verified complete presence frame",
    "a published helper remains present outside its attributable family",
    "a published helper PID was reused; await current main custody",
    "native process custody repeats a shared process",
    "native worker was attributed to another actor",
    "native process custody descendant cycle",
    "native process custody overlaps two saved brain actors",
    "native process custody contains an outside process",
    "managed process observation is absent or exceeds its envelope",
    "managed process presence inventory is invalid",
    "managed process identity/residency is invalid",
    "managed process ancestry is cyclic",
    "managed process is outside the trusted main family",
    "managed process request identities are invalid",
    "managed process observation exceeded its bounded deadline",
    "managed process family changed during observation",
    "managed process incarnation changed during observation",
    "a required managed process is absent",
    "managed process presence inventory exceeds its envelope",
    "numeric process metadata exceeds its envelope",
    "Linux numeric process identity is invalid",
    "Linux numeric process metadata is incomplete",
    "Linux numeric process metadata is invalid",
    "Linux process presence inventory exceeds its envelope",
    "Linux managed child was reparented",
    "Linux managed thread inventory exceeds its envelope",
    "Linux managed child identity is invalid",
    "Linux managed family is cyclic or exceeds its envelope",
    "Darwin numeric process presence is unavailable",
    "Darwin numeric process presence is truncated",
    "Darwin numeric process presence is invalid",
    "Darwin managed identity/residency is unavailable",
    "Darwin managed process parent/incarnation changed",
    "Darwin managed family is cyclic or exceeds its envelope",
    "Windows numeric process inventory is unavailable",
    "Windows process inventory is repeated or exceeds its envelope",
    "Windows numeric process presence is incomplete",
    "Windows managed family is absent or cyclic",
    "Windows managed residency is unavailable",
    "Windows managed birth/residency is unavailable",
    "managed memory owner/worker is absent",
    "managed memory root is not the worker ancestor",
    "process memory ancestor cycle",
    "invalid process identity inventory",
    "managed process descendant cycle",
    "managed process residency is unavailable",
    "managed process memory owner is invalid",
    "managed process custody has a different main root",
    "managed process custody changed its launch identity",
    "managed process custody changed during observation",
})


def _sampling_failure(reason, error):
    kind = type(error).__name__
    if not kind.isascii() or not kind.isidentifier() or len(kind) > 48:
        kind = "Exception"
    args = error.args
    detail = args[0] if len(args) == 1 and type(args[0]) is str and len(args[0]) <= 160 else None
    suffix = ": " + detail if detail in _OBSERVATION_VALIDATION_MESSAGES else ""
    probe_type = getattr(sys.modules.get("managed_memory_inventory"), "_DarwinProcessProbeError", None)
    if probe_type is not None and type(error) is probe_type:
        pid, code, received, expected = error.failed_pid, error.probe_errno, error.received_bytes, error.expected_bytes
        if (type(pid) is int and 1 <= pid <= (1 << 31) - 1
                and all(type(value) is int and -(1 << 31) <= value <= (1 << 31) - 1 for value in (code, received))
                and type(expected) is int and 0 < expected <= (1 << 20)
                and type(error.is_root) is bool and type(error.is_required) is bool
                and type(error.present) is int and error.present in (-1, 0, 1)):
            suffix += " [pid=%d errno=%d received=%d expected=%d root=%d required=%d present=%d]" % (
                pid, code, received, expected, error.is_root, error.is_required, error.present)
    row_type = getattr(sys.modules.get("managed_memory_inventory"), "_InvalidProcessRow", None)
    if row_type is not None and type(error) is row_type:
        evidence = vars(error)
        pid, field, value_kind = (evidence.get(name) for name in ("failed_pid", "invalid_field", "value_kind"))
        value, size = (evidence.get(name, ()) for name in ("invalid_value", "value_size"))
        root, required = evidence.get("is_root"), evidence.get("is_required")
        # Revalidate the closed evidence before formatting; even a mutated
        # internal exception cannot expose raw text, arbitrary reprs or huge ints.
        if (type(pid) is int and 0 <= pid <= (1 << 31) - 1
                and type(field) is str and field in {"pid", "row_pid", "parent_pid", "rss_bytes",
                    "birth_token", "birth_seconds", "birth_microseconds"}
                and type(value_kind) is str and type(root) is bool and type(required) is bool):
            numeric = None
            if value_kind == "integer" and type(value) is int and -(1 << 63) <= value <= (1 << 64) - 1 and size is None:
                numeric = " value=%d" % value
            elif (value_kind in {"integer_size", "text"} and value is None
                    and type(size) is int and 0 <= size <= (1 << 63) - 1):
                numeric = (" value_bits=%d" if value_kind == "integer_size" else " value_chars=%d") % size
            elif value_kind == "type" and value is None and size is None:
                numeric = " value=type"
            if numeric is not None:
                suffix += " [pid=%d field=%s root=%d required=%d%s]" % (
                    pid, field, root, required, numeric)
    return ("managed process family residency unavailable (%s; %s%s); admission must pause" %
        (reason, kind, suffix))[:320]


def _retryable_measurement_failure(error):
    inventory = sys.modules.get("managed_memory_inventory")
    family_type = getattr(inventory, "_DarwinFamilyChanged", None)
    if family_type is not None and type(error) is family_type:
        return error.measurement_retryable is True
    probe_type = getattr(inventory, "_DarwinProcessProbeError", None)
    return bool(probe_type is not None and type(error) is probe_type
        and error.is_root is False and error.is_required is False
        and type(error.probe_errno) is int
        and type(error.received_bytes) is int and error.received_bytes == 0
        and (error.probe_errno == errno.EPERM
            or error.probe_errno == errno.ESRCH and type(error.present) is int and error.present == 1))


@dataclass(frozen=True)
class ProcessRow:
    pid: int
    parent_pid: int
    rss_bytes: Optional[int]
    birth_token: Optional[str] = None


@dataclass(frozen=True)
class ProcessTable:
    rows: Mapping[int, ProcessRow]
    rss_reader: Optional[Callable[[int], int]] = None
    present_pids: Optional[frozenset[int]] = None


@dataclass(frozen=True)
class ManagedMemorySample:
    rss_bytes: Optional[int]
    worker_rss_bytes: Optional[int]
    root_pid: int
    process_count: int
    verified: bool
    scope: str
    cached: bool = False
    error: Optional[str] = None
    sample_duration_ms: float = 0.0
    sample_age_seconds: float = 0.0
    sample_started_ns: Optional[int] = None
    owned_pids: Tuple[int, ...] = ()
    global_rss_bytes: Optional[int] = None
    global_root_pid: Optional[int] = None
    global_process_count: int = 0
    global_verified: Optional[bool] = None
    global_owned_pids: Tuple[int, ...] = ()
    owner_inventory_sequence: Optional[int] = None
    retired_helper_count: int = 0
    measurement_retryable: bool = False


def parse_posix_process_table(payload: bytes) -> ProcessTable:
    if len(payload) > MAX_TABLE_BYTES:
        raise ValueError("process table exceeds bounded metadata allowance")
    rows: dict[int, ProcessRow] = {}
    for line in payload.decode("ascii").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 3 or any(not value.isdecimal() for value in fields):
            raise ValueError("invalid numeric process memory table")
        pid, parent, kib = map(int, fields)
        if pid < 1 or pid in rows or len(rows) >= MAX_PROCESS_ROWS:
            raise ValueError("invalid/oversized process memory inventory")
        rows[pid] = ProcessRow(pid, parent, kib * 1024)
    return ProcessTable(rows)


def managed_family_sample(table: ProcessTable, root_pid: int, worker_pid: int, scope: str) -> ManagedMemorySample:
    if len(table.rows) > MAX_PROCESS_ROWS or root_pid not in table.rows or worker_pid not in table.rows:
        raise ValueError("managed memory owner/worker is absent")
    ancestor, seen = worker_pid, set()
    while ancestor not in seen:
        if ancestor == root_pid:
            break
        seen.add(ancestor)
        row = table.rows.get(ancestor)
        if row is None:
            raise ValueError("managed memory root is not the worker ancestor")
        ancestor = row.parent_pid
    else:
        raise ValueError("process memory ancestor cycle")
    children: dict[int, list[int]] = {}
    for pid, row in table.rows.items():
        if pid != row.pid or pid < 1 or row.parent_pid < 0:
            raise ValueError("invalid process identity inventory")
        children.setdefault(row.parent_pid, []).append(pid)
    pending, owned, total, worker_rss = [root_pid], set(), 0, None
    while pending:
        pid = pending.pop()
        if pid in owned:
            raise ValueError("managed process descendant cycle")
        owned.add(pid)
        row = table.rows[pid]
        rss = row.rss_bytes
        if rss is None and table.rss_reader is not None:
            rss = table.rss_reader(pid)
        if type(rss) is not int or rss < 0:
            raise ValueError("managed process residency is unavailable")
        total += rss
        if pid == worker_pid:
            worker_rss = rss
        pending.extend(children.get(pid, ()))
    return ManagedMemorySample(total, worker_rss, root_pid, len(owned), True, scope,
        owned_pids=tuple(sorted(owned)))


def _posix_table() -> ProcessTable:
    # Read only pid/ppid/RSS: no command lines, paths, usernames or credentials.
    child = subprocess.Popen(["ps", "-axo", "pid=,ppid=,rss="], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    timer = threading.Timer(1.0, child.kill)  # Only this privately spawned probe.
    timer.daemon = True
    timer.start()
    try:
        assert child.stdout is not None
        payload = child.stdout.read(MAX_TABLE_BYTES + 1)
        if len(payload) > MAX_TABLE_BYTES:
            child.kill()
            raise ValueError("process table exceeds bounded metadata allowance")
        if child.wait(timeout=1.0) != 0:
            raise ValueError("managed process memory sample failed")
        return parse_posix_process_table(payload)
    finally:
        timer.cancel()
        if child.poll() is None:
            child.kill()
            child.wait(timeout=1.0)
        if child.stdout is not None:
            child.stdout.close()


def _darwin_table(root_pid: int) -> ProcessTable:
    from .darwin_process_memory import family_rows

    return ProcessTable({pid: ProcessRow(pid, parent, rss)
                         for pid, (parent, rss) in
                         family_rows(root_pid, max_process_rows=MAX_PROCESS_ROWS).items()})


def _windows_table() -> ProcessTable:
    # Primary Toolhelp parent inventory + PSAPI working sets, no new package.
    # https://learn.microsoft.com/windows/win32/api/tlhelp32/ns-tlhelp32-processentry32w
    # https://learn.microsoft.com/windows/win32/api/psapi/nf-psapi-getprocessmemoryinfo
    import ctypes
    from ctypes import wintypes
    kernel, psapi = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("psapi", use_last_error=True)

    class Entry(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
            ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
            ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD), ("exe", wintypes.WCHAR * 260)]

    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD),
            *[(name, ctypes.c_size_t) for name in ("peak", "resident", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]]

    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    for name in ("Process32FirstW", "Process32NextW"):
        method = getattr(kernel, name)
        method.argtypes, method.restype = [wintypes.HANDLE, ctypes.POINTER(Entry)], wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    if snapshot in (None, ctypes.c_void_p(-1).value):
        raise OSError("managed process snapshot failed")
    rows = {}
    try:
        entry = Entry(); entry.size = ctypes.sizeof(entry)
        more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            if len(rows) >= MAX_PROCESS_ROWS:
                raise ValueError("process table exceeds bounded metadata allowance")
            if entry.pid:
                rows[int(entry.pid)] = ProcessRow(int(entry.pid), int(entry.parent), None)
            more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
        if ctypes.get_last_error() not in (0, 18):  # ERROR_NO_MORE_FILES
            raise OSError("managed process inventory failed")
    finally:
        kernel.CloseHandle(snapshot)

    def rss(pid):
        handle = kernel.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            raise OSError("managed process memory access failed")
        try:
            value = Counters(); value.size = ctypes.sizeof(value)
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(value), value.size):
                raise OSError("managed process memory sample failed")
            return int(value.resident)
        finally:
            kernel.CloseHandle(handle)
    return ProcessTable(rows, rss)


class ManagedProcessMemorySampler:
    def __init__(self, *, worker_pid: Optional[int] = None, owner_pid: Optional[str] = None,
                 owner_scope: Optional[str] = None, owner_worker_pid: Optional[str] = None,
                 provider: Optional[Callable[[], ProcessTable]] = None, now: Callable[[], float] = time.monotonic,
                 owner_inventory_provider: Optional[Callable[[], object]] = None):
        self.worker_pid = os.getpid() if worker_pid is None else worker_pid
        configured = os.environ.get("OMNI_MEMORY_OWNER_PID") if owner_pid is None else owner_pid
        valid = configured is None or (configured.isdecimal() and len(configured) <= 10 and 1 <= int(configured) <= (1 << 31) - 1)
        configured_scope = os.environ.get("OMNI_MEMORY_OWNER_SCOPE") if owner_scope is None else owner_scope
        scope_valid = configured_scope in (None, "app-family", "brain-worker-family")
        self.brain_scope = configured_scope == "brain-worker-family"
        self.global_root_pid = int(configured) if configured is not None and valid else self.worker_pid
        worker_root = os.environ.get("OMNI_MEMORY_BRAIN_WORKER_PID") if owner_worker_pid is None else owner_worker_pid
        worker_root_valid = worker_root is None or (worker_root.isdecimal() and len(worker_root) <= 10 and 1 <= int(worker_root) <= (1 << 31) - 1)
        self.root_pid = (int(worker_root) if worker_root is not None and worker_root_valid else self.worker_pid) if self.brain_scope else self.global_root_pid
        self.invalid_owner = (not valid or not scope_valid or self.brain_scope and
            (configured is None or not worker_root_valid or self.root_pid == self.global_root_pid))
        self.scope = ("managed-brain-worker-process-family" if self.brain_scope else
                      "managed-app-process-family" if configured is not None else "standalone-process-family")
        self.provider, self.now = provider, now
        self.owner_inventory_provider = owner_inventory_provider
        self._sample: Optional[ManagedMemorySample] = None
        self._at = float("-inf")
        self._lock = threading.Lock()

    def sample(self, *, force: bool = False) -> ManagedMemorySample:
        with self._lock:
            now = self.now()
            for attempt in range(2):
                sample_started_ns = time.time_ns()
                reason = "launch-owner"
                try:
                    if self.invalid_owner:
                        raise ValueError("managed process memory owner is invalid")
                    inventory = None
                    if self.brain_scope:
                        reason = "main-owner-inventory"
                        from .owner_process_inventory import read_owner_process_inventory
                        inventory_reader = self.owner_inventory_provider or read_owner_process_inventory
                        inventory = inventory_reader()
                        reason = "main-root-identity"
                        if inventory.root_pid != self.global_root_pid:
                            raise ValueError("managed process custody has a different main root")
                    if (attempt == 0 and not force and self._sample is not None and now - self._at < SAMPLE_INTERVAL_SECONDS
                            and (inventory is None or self._sample.owner_inventory_sequence == inventory.sequence)):
                        return ManagedMemorySample(**{**self._sample.__dict__, "cached": True, "sample_age_seconds": max(0.0, now - self._at)})
                    reason = "process-observation"
                    if self.provider is not None:
                        table = self.provider()
                    elif self.brain_scope:
                        from managed_memory_inventory import observe_managed_memory
                        frame = observe_managed_memory(self.global_root_pid, required_pids=(self.root_pid, self.worker_pid))
                        table = ProcessTable({pid: ProcessRow(pid, row.parent_pid, row.rss_bytes, row.birth_token)
                            for pid, row in frame.rows.items()}, present_pids=frame.present_pids)
                    elif os.name == "nt":
                        table = _windows_table()
                    elif sys.platform == "darwin":
                        table = _darwin_table(self.global_root_pid)
                    else:
                        table = _posix_table()
                    if self.brain_scope and table.rss_reader is not None:
                        reader, measured = table.rss_reader, {}
                        def read_once(pid):
                            if pid not in measured:
                                measured[pid] = reader(pid)
                            return measured[pid]
                        table = ProcessTable(table.rows, read_once, table.present_pids)
                    reason = "worker-process-family"
                    sample = managed_family_sample(table, self.root_pid, self.worker_pid, self.scope)
                    if self.brain_scope:
                        # Both roots must be proven from the same process inventory.
                        # The global family must actually contain this worker, not
                        # merely be another valid process with a plausible RSS.
                        reason = "global-process-family"
                        global_sample = managed_family_sample(table, self.global_root_pid, self.worker_pid, "managed-app-process-family")
                        reason = "owner-process-custody"
                        from .owner_process_inventory import combined_owner_pids
                        owned, retired = combined_owner_pids(inventory,
                            rows={pid: table.rows[pid] for pid in global_sample.owned_pids},
                            present_pids=table.present_pids, worker_root_pid=self.root_pid)
                        reason = "main-owner-inventory-refresh"
                        current = inventory_reader()
                        reason = "custody-identity-changed"
                        if (current.session, current.root_pid, current.root_birth_token, current.actor) != (
                                inventory.session, inventory.root_pid, inventory.root_birth_token, inventory.actor):
                            raise ValueError("managed process custody changed its launch identity")
                        reason = "custody-changed-during-observation"
                        if (current.sequence, current.payload_hash) != (inventory.sequence, inventory.payload_hash):
                            raise _CustodyObservationChanged("managed process custody changed during observation")
                        reason = "owner-residency"
                        own_rss = sum((table.rows[pid].rss_bytes if table.rows[pid].rss_bytes is not None else table.rss_reader(pid)) for pid in owned)
                        sample = ManagedMemorySample(**{**sample.__dict__,
                            "rss_bytes": own_rss, "process_count": len(owned), "owned_pids": owned,
                            "owner_inventory_sequence": inventory.sequence, "retired_helper_count": retired,
                            "global_rss_bytes": global_sample.rss_bytes,
                            "global_root_pid": global_sample.root_pid,
                            "global_process_count": global_sample.process_count,
                            "global_verified": global_sample.verified,
                            "global_owned_pids": global_sample.owned_pids})
                except _CustodyObservationChanged as error:
                    if attempt == 0:
                        continue  # Discard BOTH RSS/custody frames; no cached sample or model work is replayed.
                    failure = _sampling_failure(reason, error)
                    measurement_retryable = True  # Compatible seq/hash refresh exhausted; RSS remains unverified.
                except (OSError, ValueError, AttributeError, TypeError, sqlite3.Error, subprocess.SubprocessError) as error:
                    failure = _sampling_failure(reason, error)
                    measurement_retryable = _retryable_measurement_failure(error)
                else:
                    break
                sample = ManagedMemorySample(None, None, self.root_pid, 0, False, self.scope,
                    error=failure,
                    measurement_retryable=measurement_retryable,
                    global_root_pid=self.global_root_pid if self.brain_scope else None,
                    global_verified=False if self.brain_scope else None)
                break
            sample = ManagedMemorySample(**{**sample.__dict__, "sample_duration_ms": max(0.0, (self.now() - now) * 1000), "sample_started_ns": sample_started_ns})
            self._sample, self._at = sample, now
            return sample


_default_sampler: Optional[ManagedProcessMemorySampler] = None
_default_sampler_key = None
_default_lock = threading.Lock()
_default_sampler_pin = None


def default_managed_process_sampler() -> ManagedProcessMemorySampler:
    global _default_sampler, _default_sampler_key, _default_sampler_pin
    key = (os.getpid(), os.environ.get("OMNI_MEMORY_OWNER_PID"), os.environ.get("OMNI_MEMORY_OWNER_SCOPE"),
           os.environ.get("OMNI_MEMORY_BRAIN_WORKER_PID"), os.environ.get("OMNI_MEMORY_OWNER_SESSION"),
           os.environ.get("OMNI_MEMORY_BRAIN_OWNER_ID"), os.environ.get("OMNI_SHARED_RESOURCE_LEDGER"))
    with _default_lock:
        if key != _default_sampler_key:
            _default_sampler = ManagedProcessMemorySampler()
            _default_sampler_key = key
            _default_sampler_pin = (weakref.ref(_default_sampler), key)
        return _default_sampler


def native_family_memory_containment(
    selected_bytes: int, *, root_pid: int, worker_pid: int,
    member_pids: Tuple[int, ...] = (),
    platform_name: Optional[str] = None, proc_root: Path = Path("/proc"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> dict:
    """Report an *existing* whole-family kernel bound, never install one.

    cgroup v2 can already constrain an app launched inside a container or a
    delegated slice. We only credit it when both the trusted owner and worker
    are in the same group and its hard memory.max is no higher than the selected
    budget and all sampled family members are in it. This is not RSS
    isolation, nor permission to write a shared system cgroup or set RLIMIT_AS
    (which would break large file-backed mappings).
    A missing/changed descendant membership fails this optional proof closed.
    """
    platform = sys.platform if platform_name is None else platform_name
    result = {"mechanism": "none", "existingNativeBound": False,
              "selectedCeilingNativeBounded": False, "hardRssIsolation": False,
              "scope": "unavailable-or-unverified"}
    if not platform.startswith("linux") or type(selected_bytes) is not int or selected_bytes < 0:
        return result

    def group(pid):
        lines = (proc_root / str(pid) / "cgroup").read_text("ascii").splitlines()
        matches = [line[3:] for line in lines if line.startswith("0::")]
        if len(matches) != 1 or not matches[0].startswith("/") or ".." in Path(matches[0]).parts:
            raise ValueError("unverified cgroup v2 membership")
        return matches[0]

    try:
        members = set(member_pids)
        if root_pid not in members or worker_pid not in members:
            return result
        root_group = group(root_pid)
        if any(group(pid) != root_group for pid in members):
            return result
        # A cgroup namespace often mounts the process's own group at the
        # visible root, while a host mount exposes its path below that root.
        candidates = (cgroup_root / root_group.lstrip("/") / "memory.max",)
        for candidate in candidates:
            if not candidate.is_file() or candidate.is_symlink():
                continue
            raw = candidate.read_text("ascii").strip()
            if raw == "max":
                continue
            limit = int(raw)
            if limit <= 0:
                continue
            return {"mechanism": "existing-cgroup-v2-memory.max", "existingNativeBound": True,
                    "selectedCeilingNativeBounded": limit <= selected_bytes,
                    "hardRssIsolation": False, "scope": "sampled-managed-family-cgroup-v2",
                    "limitBytes": limit}
    except (OSError, ValueError):
        pass
    return result

_DIRECT_ACTIVITY_SAMPLER_CLOCK = ManagedProcessMemorySampler.__init__.__kwdefaults__["now"]
from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())

