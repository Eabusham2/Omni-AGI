"""Numeric process birth/RSS inventory. Stdlib only; never reads target memory.

Both the desktop probe and pooled native accounting use this one adapter.
Observations are bounded, two-pass conservative RSS sums, not atomic kernel
snapshots, uniquely physical memory, pinning, or an OS-enforced RAM limit.
"""
from __future__ import annotations

import ctypes
import errno
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, FrozenSet, Mapping

MAX_ROWS = 32768
MAX_REQUEST_BYTES = 512 * 1024
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_SAMPLE_SECONDS = 1.0
MAX_DARWIN_ATTEMPTS = 3
MAX_PID = (1 << 31) - 1
_BIRTH = re.compile(r"(?:linux:[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}:[1-9][0-9]{0,19}|darwin:[1-9][0-9]{0,19}:(?:0|[1-9][0-9]{0,5})|win32:[1-9][0-9]{0,19})\Z")
_DARWIN_NUMERIC_BIRTH = re.compile(r"darwin:([0-9]{1,20}):([0-9]{1,20})\Z")


def valid_birth(value: object) -> bool:
    return isinstance(value, str) and _BIRTH.fullmatch(value) is not None


def valid_pid(value: object) -> bool:
    return type(value) is int and 1 <= value <= MAX_PID


@dataclass(frozen=True)
class NumericProcessRow:
    pid: int
    parent_pid: int
    rss_bytes: int
    birth_token: str


@dataclass(frozen=True)
class ObservationPass:
    rows: Mapping[int, NumericProcessRow]
    present_pids: FrozenSet[int]


@dataclass(frozen=True)
class ManagedMemoryInventory:
    root_pid: int
    rows: Mapping[int, NumericProcessRow]
    # Union of both independently read numeric presence lists. Absence from
    # this set proves absence in BOTH passes, never a failed RSS read.
    present_pids: FrozenSet[int]


class _ProcessPresenceChanged(ValueError):
    """Valid numeric rows missing from the bounding presence observations."""
    def __init__(self, rows, missing_pids):
        super().__init__("managed process identity/residency is invalid")
        self.observed_rows, self.missing_pids = rows, frozenset(missing_pids)


class _InvalidProcessRow(ValueError):
    """Rejected numeric evidence only; never retain a row or arbitrary text."""
    def __init__(self, pid, field, value, root_pid):
        super().__init__("managed process identity/residency is invalid")
        self.failed_pid = pid if valid_pid(pid) else 0  # Invalid identity sentinel.
        self.is_root = self.failed_pid != 0 and self.failed_pid == root_pid
        self.is_required = None  # Bound to the caller's required set below.
        if field == "birth_token" and type(value) is str:
            numeric = _DARWIN_NUMERIC_BIRTH.fullmatch(value)
            if numeric is not None:
                seconds, microseconds = int(numeric[1]), int(numeric[2])
                if seconds == 0:
                    field, value = "birth_seconds", seconds
                elif microseconds >= 1_000_000:
                    field, value = "birth_microseconds", microseconds
        self.invalid_field = field
        self.invalid_value = self.value_size = None
        if type(value) is int:
            if -(1 << 63) <= value <= (1 << 64) - 1:
                self.value_kind, self.invalid_value = "integer", value
            else:
                self.value_kind, self.value_size = "integer_size", value.bit_length()
        elif type(value) is str:
            self.value_kind, self.value_size = "text", len(value)
        else:
            self.value_kind = "type"  # No repr, string conversion or type name.


def _validate_pass(observation: ObservationPass, root_pid: int) -> None:
    rows, present = observation.rows, observation.present_pids
    if not rows or len(rows) > MAX_ROWS or len(present) > MAX_ROWS or root_pid not in rows:
        raise ValueError("managed process observation is absent or exceeds its envelope")
    if any(not valid_pid(pid) for pid in present):
        raise ValueError("managed process presence inventory is invalid")
    children = {}
    for pid, row in rows.items():
        if not valid_pid(pid):
            raise _InvalidProcessRow(pid, "pid", pid, root_pid)
        if pid != row.pid:
            raise _InvalidProcessRow(pid, "row_pid", row.pid, root_pid)
        if type(row.parent_pid) is not int or not 0 <= row.parent_pid <= MAX_PID:
            raise _InvalidProcessRow(pid, "parent_pid", row.parent_pid, root_pid)
        if type(row.rss_bytes) is not int or not 0 <= row.rss_bytes <= (1 << 53) - 1:
            raise _InvalidProcessRow(pid, "rss_bytes", row.rss_bytes, root_pid)
        if not valid_birth(row.birth_token):
            raise _InvalidProcessRow(pid, "birth_token", row.birth_token, root_pid)
        if pid != root_pid: children.setdefault(row.parent_pid, []).append(pid)
    pending, seen = [root_pid], set()
    while pending:
        pid = pending.pop()
        if pid in seen: raise ValueError("managed process ancestry is cyclic")
        seen.add(pid); pending.extend(children.get(pid, ()))
    if seen != set(rows):
        raise ValueError("managed process is outside the trusted main family")
    missing = set(rows) - present
    if missing:
        raise _ProcessPresenceChanged(rows, missing)


class _DarwinFamilyChanged(ValueError):
    def __init__(self, *, missing_pid=None, observed_rows=None):
        super().__init__("managed process family changed during observation")
        self.missing_pid, self.observed_rows = missing_pid, observed_rows or {}
        self.measurement_retryable = False


class _DarwinProcessProbeError(OSError):
    """Closed numeric evidence from one failed native read; never an admission."""
    def __init__(self, pid, error, received, expected, root_pid, present=-1, *, observed_rows=None):
        super().__init__("Darwin managed identity/residency is unavailable")
        self.failed_pid, self.probe_errno = pid, error
        self.received_bytes, self.expected_bytes = received, expected
        self.is_root, self.is_required, self.present = pid == root_pid, None, present
        self.observed_rows = observed_rows or {}


def observe_managed_memory(root_pid: int, *, required_pids=(),
                           pass_provider: Callable[[int, Callable[[], None]], ObservationPass] | None = None,
                           now: Callable[[], float] = time.monotonic) -> ManagedMemoryInventory:
    if not valid_pid(root_pid) or len(required_pids) > MAX_ROWS or any(not valid_pid(pid) for pid in required_pids):
        raise ValueError("managed process request identities are invalid")
    deadline = now() + MAX_SAMPLE_SECONDS
    def within_window():
        if now() >= deadline:
            raise OSError("managed process observation exceeded its bounded deadline")
    provider = pass_provider or (_windows_pass if os.name == "nt" else _darwin_pass if sys.platform == "darwin" else _linux_pass)
    darwin = provider is _darwin_pass
    required, identities = set(required_pids) | {root_pid}, {}
    def same_required(rows, *, complete=True):
        if complete and any(pid not in rows for pid in required):
            raise ValueError("a required managed process is absent")
        for pid in required & rows.keys():
            row = rows[pid]; identity = row.parent_pid, row.birth_token
            if pid in identities and identities[pid] != identity:
                raise ValueError("managed process incarnation changed during observation")
            identities[pid] = identity  # Identity only; RSS is never reused across attempts.
    for attempt in range(MAX_DARWIN_ATTEMPTS if darwin else 1):
        try:
            within_window(); first = provider(root_pid, within_window); within_window()
            _validate_pass(first, root_pid); same_required(first.rows)
            second = provider(root_pid, within_window); within_window()
            _validate_pass(second, root_pid); same_required(second.rows)
            if set(first.rows) != set(second.rows):
                removed = set(first.rows) - set(second.rows)
                added = set(second.rows) - set(first.rows)
                if darwin and not (removed | added) & required:
                    # Both complete passes already proved the same required
                    # identities. Additions must be fully remeasured, not
                    # omitted. Presence unions can retain retired PIDs, so this
                    # only requests a new pair, never declares a PID retired.
                    # Known-owned outsiders still fail downstream custody checks.
                    changed = _DarwinFamilyChanged(observed_rows=first.rows)
                    changed.measurement_retryable = True
                    raise changed
                raise ValueError("managed process family changed during observation")
            result = {}
            for pid, previous in first.rows.items():
                current = second.rows[pid]
                if (previous.parent_pid, previous.birth_token) != (current.parent_pid, current.birth_token):
                    raise ValueError("managed process incarnation changed during observation")
                result[pid] = NumericProcessRow(pid, current.parent_pid,
                    max(previous.rss_bytes, current.rss_bytes), current.birth_token)
            presence = first.present_pids | second.present_pids
            if len(presence) > MAX_ROWS:
                raise ValueError("managed process presence inventory exceeds its envelope")
            return ManagedMemoryInventory(root_pid, result, presence)
        except _InvalidProcessRow as failed:
            failed.is_required = failed.failed_pid in required
            raise  # Malformed rows retain their veto, including optional children.
        except _ProcessPresenceChanged as changed:
            if not darwin:
                raise
            same_required(changed.observed_rows)
            if changed.missing_pids & required:
                raise ValueError("a required managed process is absent") from changed
            # A short-lived child can be born after the opening global PID
            # list, fully read during the family walk, then exit before the
            # closing list. Every row above passed numeric/ancestry validation,
            # but this frame is still unusable. Discard all its RSS and require
            # a complete new pair; never add the absent PID to presence.
            retry = _DarwinFamilyChanged(observed_rows=changed.observed_rows)
            retry.measurement_retryable = True
            if attempt + 1 >= MAX_DARWIN_ATTEMPTS:
                raise retry from changed
            within_window()
        except _DarwinProcessProbeError as failed:
            failed.is_required = failed.failed_pid in required
            if (darwin and not failed.is_required and not failed.is_root and failed.probe_errno == errno.ESRCH
                    and failed.received_bytes == 0 and failed.present == 1):
                # Darwin can enumerate an exited child until Main reaps it.
                # Preserve required identities, discard every RSS row, and give
                # that separate parent a short chance to reap before BOTH new
                # passes. No unread PID can enter an accepted frame.
                same_required(failed.observed_rows, complete=False)
                if attempt + 1 >= MAX_DARWIN_ATTEMPTS:
                    raise
                within_window()
                time.sleep(min(.005 * (attempt + 1), max(0., deadline - now())))
                within_window()
                continue
            raise  # errno0-present, denied, ABI and required failures retain their veto.
        except _DarwinFamilyChanged as changed:
            same_required(changed.observed_rows, complete=False)
            if changed.missing_pid in required:
                raise ValueError("a required managed process is absent") from changed
            if (darwin and type(changed) is _DarwinFamilyChanged and valid_pid(changed.missing_pid)
                    and root_pid in changed.observed_rows):
                # The native pass proved this unrequired child exited after
                # observing/pinning the root. A partial frame stays unusable;
                # only another complete verified frame can admit an allocation.
                changed.measurement_retryable = True
            if not darwin or attempt + 1 >= MAX_DARWIN_ATTEMPTS:
                raise
            within_window()  # Restart BOTH passes, retaining the original deadline and no prior RSS.


def _bounded_read(path: Path, maximum: int) -> bytes:
    with path.open("rb") as stream:
        raw = stream.read(maximum + 1)
    if len(raw) > maximum:
        raise ValueError("numeric process metadata exceeds its envelope")
    return raw


def parse_linux_stat(raw: bytes, pid: int, boot_id: str, page_size: int) -> NumericProcessRow:
    # comm can contain spaces, parentheses and non-ASCII bytes. Never decode it.
    close = raw.rfind(b")")
    if close < 0 or raw.split(b" ", 1)[0] != str(pid).encode("ascii"):
        raise ValueError("Linux numeric process identity is invalid")
    fields = raw[close + 1:].split()
    if len(fields) < 22 or page_size < 1:
        raise ValueError("Linux numeric process metadata is incomplete")
    parent, start, rss_pages = int(fields[1]), int(fields[19]), int(fields[21])
    birth = f"linux:{boot_id}:{start}"
    if not valid_birth(birth) or not 0 <= parent <= MAX_PID or rss_pages < 0:
        raise ValueError("Linux numeric process metadata is invalid")
    return NumericProcessRow(pid, parent, rss_pages * page_size, birth)


def _linux_pass(root_pid: int, within_window, *, proc_root=Path("/proc")) -> ObservationPass:
    def presence():
        values = set()
        with os.scandir(proc_root) as entries:
            for entry in entries:
                within_window()
                if entry.name.isdecimal():
                    pid = int(entry.name)
                    if not valid_pid(pid) or len(values) >= MAX_ROWS:
                        raise ValueError("Linux process presence inventory exceeds its envelope")
                    values.add(pid)
        return values
    present = presence()
    boot = _bounded_read(proc_root / "sys/kernel/random/boot_id", 64).decode("ascii").strip()
    page_size = int(os.sysconf("SC_PAGE_SIZE"))
    rows, pending, discovered = {}, [(root_pid, None)], {root_pid}
    while pending:
        within_window(); pid, expected_parent = pending.pop()
        row = parse_linux_stat(_bounded_read(proc_root / str(pid) / "stat", 65536), pid, boot, page_size)
        if expected_parent is not None and row.parent_pid != expected_parent:
            raise ValueError("Linux managed child was reparented")
        rows[pid] = row
        children, tasks = set(), 0
        # Children are per-thread, not just /task/<mainPID>/children.
        with os.scandir(proc_root / str(pid) / "task") as entries:
            for entry in entries:
                within_window()
                if not entry.name.isdecimal():
                    continue
                tasks += 1
                if tasks > MAX_ROWS:
                    raise ValueError("Linux managed thread inventory exceeds its envelope")
                raw = _bounded_read(Path(entry.path) / "children", MAX_REQUEST_BYTES)
                for value in raw.split():
                    child = int(value)
                    if not valid_pid(child) or child in children:
                        raise ValueError("Linux managed child identity is invalid")
                    children.add(child)
        for child in children:
            if child in discovered or len(discovered) >= MAX_ROWS:
                raise ValueError("Linux managed family is cyclic or exceeds its envelope")
            discovered.add(child); pending.append((child, pid))
    present |= presence(); within_window()
    return ObservationPass(rows, frozenset(present))


class _DarwinBsd(ctypes.Structure):
    _fields_ = [("_header", ctypes.c_uint32 * 3), ("pid", ctypes.c_uint32),
        ("parent_pid", ctypes.c_uint32), ("_unused", ctypes.c_ubyte * 100),
        ("start_seconds", ctypes.c_uint64), ("start_microseconds", ctypes.c_uint64)]


class _DarwinTask(ctypes.Structure):
    _fields_ = [("_virtual", ctypes.c_uint64), ("resident", ctypes.c_uint64), ("_unused", ctypes.c_ubyte * 80)]


class _DarwinInfo(ctypes.Structure):
    _fields_ = [("bsd", _DarwinBsd), ("task", _DarwinTask)]


@lru_cache(maxsize=1)
def _darwin_api():
    library = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    library.proc_listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    library.proc_listpids.restype = ctypes.c_int
    library.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    library.proc_pidinfo.restype = ctypes.c_int
    return library


def _darwin_pass(root_pid: int, within_window) -> ObservationPass:
    library, buffer = _darwin_api(), (ctypes.c_int * (MAX_ROWS + 1))()
    def pids(flavor, parent):
        within_window(); ctypes.set_errno(0)
        size = ctypes.sizeof(buffer)
        received = library.proc_listpids(flavor, parent, buffer, size)
        within_window()
        if received < 0 or received == 0 and ctypes.get_errno():
            raise OSError("Darwin numeric process presence is unavailable")
        if received >= size or received % ctypes.sizeof(ctypes.c_int):
            raise ValueError("Darwin numeric process presence is truncated")
        raw = [int(buffer[index]) for index in range(received // ctypes.sizeof(ctypes.c_int))]
        # PROC_ALL_PIDS may include kernel PID0; it is not a user process.
        values = [pid for pid in raw if pid != 0 or flavor != 1]
        if len(set(values)) != len(values) or any(not valid_pid(pid) for pid in values):
            raise ValueError("Darwin numeric process presence is invalid")
        return set(values)
    present = pids(1, 0)
    rows, pending, discovered = {}, [(root_pid, None)], {root_pid}
    while pending:
        within_window(); pid, expected_parent = pending.pop()
        info = _DarwinInfo(); size = ctypes.sizeof(info)
        ctypes.set_errno(0)
        received = library.proc_pidinfo(pid, 2, 0, ctypes.byref(info), size)
        error = ctypes.get_errno()
        if received != size:
            # An exited descendant is topology churn, not a zero-RSS row. Only
            # a fresh complete PID list can prove exit; present/denied/ABI reads
            # retain their original failure instead of silently dropping a PID.
            present = -1
            if received == 0 and expected_parent is not None and error in (0, errno.ESRCH):
                present = int(pid in pids(1, 0))
                if not present:
                    raise _DarwinFamilyChanged(missing_pid=pid, observed_rows=rows)
            raise _DarwinProcessProbeError(pid, error, received, size, root_pid, present, observed_rows=rows)
        within_window()
        if info.bsd.pid != pid or expected_parent is not None and info.bsd.parent_pid != expected_parent:
            raise ValueError("Darwin managed process parent/incarnation changed")
        rows[pid] = NumericProcessRow(pid, int(info.bsd.parent_pid), int(info.task.resident),
            f"darwin:{int(info.bsd.start_seconds)}:{int(info.bsd.start_microseconds)}")
        for child in pids(6, pid):
            if child in discovered or len(discovered) >= MAX_ROWS:
                raise ValueError("Darwin managed family is cyclic or exceeds its envelope")
            discovered.add(child); pending.append((child, pid))
    present |= pids(1, 0); within_window()
    return ObservationPass(rows, frozenset(present))


def _windows_pass(root_pid: int, within_window) -> ObservationPass:
    from ctypes import wintypes
    kernel, psapi = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("psapi", use_last_error=True)
    class Entry(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
            ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
            ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD), ("_exe", wintypes.WCHAR * 260)]
    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD),
            *[(name, ctypes.c_size_t) for name in ("peak", "resident", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]]
    kernel.CreateToolhelp32Snapshot.argtypes, kernel.CreateToolhelp32Snapshot.restype = [wintypes.DWORD, wintypes.DWORD], wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.OpenProcess.argtypes, kernel.OpenProcess.restype = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
    kernel.GetProcessTimes.restype = wintypes.BOOL
    for name in ("Process32FirstW", "Process32NextW"):
        method = getattr(kernel, name); method.argtypes, method.restype = [wintypes.HANDLE, ctypes.POINTER(Entry)], wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    if snapshot in (None, ctypes.c_void_p(-1).value):
        raise OSError("Windows numeric process inventory is unavailable")
    parents = {}
    try:
        entry = Entry(); entry.size = ctypes.sizeof(entry)
        more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            within_window(); pid = int(entry.pid)
            if pid:
                if pid in parents or len(parents) >= MAX_ROWS:
                    raise ValueError("Windows process inventory is repeated or exceeds its envelope")
                parents[pid] = int(entry.parent)
            more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
        if ctypes.get_last_error() not in (0, 18):
            raise OSError("Windows numeric process presence is incomplete")
    finally:
        kernel.CloseHandle(snapshot)
    children = {}
    for pid, parent in parents.items(): children.setdefault(parent, []).append(pid)
    rows, pending = {}, [root_pid]
    while pending:
        within_window(); pid = pending.pop()
        if pid in rows or pid not in parents:
            raise ValueError("Windows managed family is absent or cyclic")
        handle = kernel.OpenProcess(0x1000, False, pid)  # Query only, never VM_READ/WRITE.
        if not handle: raise OSError("Windows managed residency is unavailable")
        try:
            counters = Counters(); counters.size = ctypes.sizeof(counters)
            created, exited, kt, ut = (wintypes.FILETIME() for _ in range(4))
            if (not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.size)
                    or not kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kt), ctypes.byref(ut))):
                raise OSError("Windows managed birth/residency is unavailable")
            birth = (int(created.dwHighDateTime) << 32) | int(created.dwLowDateTime)
            rows[pid] = NumericProcessRow(pid, parents[pid], int(counters.resident), f"win32:{birth}")
        finally:
            kernel.CloseHandle(handle)
        pending.extend(children.get(pid, ()))
    within_window()
    return ObservationPass(rows, frozenset(parents))


def main(stdin=None, stdout=None, *, observer=observe_managed_memory) -> int:
    stdin, stdout = stdin or sys.stdin.buffer, stdout or sys.stdout
    try:
        raw = stdin.readline(MAX_REQUEST_BYTES + 1)
        if not raw or len(raw) > MAX_REQUEST_BYTES or not raw.endswith(b"\n"):
            raise ValueError("managed process request is absent or exceeds its envelope")
        request = json.loads(raw)
        if (not isinstance(request, dict) or set(request) != {"format", "version", "rootPid", "pids"}
                or request["format"] != "omni-managed-memory-inventory-request" or type(request["version"]) is not int
                or request["version"] != 1 or not isinstance(request["pids"], list) or not request["pids"]
                or len(set(request["pids"])) != len(request["pids"])):
            raise ValueError("managed process request is invalid")
        frame = observer(request["rootPid"], required_pids=request["pids"])
        document = {"format": "omni-managed-memory-inventory", "version": 1, "rootPid": frame.root_pid,
            "rows": [{"pid": row.pid, "parentPid": row.parent_pid, "rssBytes": row.rss_bytes, "birthToken": row.birth_token}
                for row in sorted(frame.rows.values(), key=lambda row: row.pid)]}
        payload = json.dumps(document, separators=(",", ":"))
        if len(payload.encode("utf8")) > MAX_RESPONSE_BYTES:
            raise ValueError("managed process response exceeds its envelope")
        stdout.write(payload + "\n"); stdout.flush()
        return 0
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        # Numeric protocol only; never leak paths or arbitrary OS diagnostics.
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

# Immutable native definition witnesses; not observations or allocation authority.
from types import FunctionType as _DirectFunction
_direct_symbols = tuple((name, value) for name, value in tuple(globals().items())
    if not name.startswith(("_DIRECT_ACTIVITY", "_register_direct", "_direct_"))
    and (type(value) is _DirectFunction and getattr(value, "__module__", "").startswith(__package__ or __name__)
        or isinstance(value, type) and getattr(value, "__module__", None) == __name__
        or type(value).__module__ == "functools" and hasattr(value, "__wrapped__")
            and getattr(value, "__module__", None) == __name__))
_direct_members = tuple((owner, name, value) for _field, owner in _direct_symbols if isinstance(owner, type)
    for name, value in tuple(vars(owner).items())
    if type(value) is _DirectFunction or isinstance(value, (property, staticmethod, classmethod)))
_direct_attributes = tuple((owner, name, vars(owner).get(name))
    for _field, owner in _direct_symbols if isinstance(owner, type)
    for name in ("__init__", "__new__", "__getattribute__", "__getattr__", "__dict__"))
_direct_functions = []
for _field, _value in _direct_symbols:
    if not isinstance(_value, type): _direct_functions.append(_value)
for _owner, _field, _value in _direct_members:
    if isinstance(_value, (staticmethod, classmethod)): _direct_functions.append(_value.__func__)
    elif type(_value) is property: _direct_functions.extend(value for value in (_value.fget, _value.fset, _value.fdel) if value is not None)
    else: _direct_functions.append(_value)
for _function in tuple(_direct_functions):
    _wrapped = getattr(_function, "__wrapped__", None)
    if _wrapped is not None: _direct_functions.append(_wrapped)
    _direct_functions.extend(value for value in (*(getattr(_function, "__defaults__", None) or ()),
        *(getattr(_function, "__kwdefaults__", None) or {}).values())
        if type(value) is _DirectFunction)
_DIRECT_ACTIVITY_DEFINITIONS = (_direct_symbols, _direct_members, _direct_attributes, tuple(
    (function, getattr(function, "__code__", None), getattr(function, "__defaults__", None),
     getattr(function, "__kwdefaults__", None),
     tuple((key, id(value)) for key, value in (getattr(function, "__kwdefaults__", None) or {}).items()),
     tuple((cell, id(cell.cell_contents)) for cell in getattr(function, "__closure__", None) or ()),
     getattr(function, "__wrapped__", None)) for function in _direct_functions))
del _direct_symbols, _direct_members, _direct_attributes, _direct_functions

