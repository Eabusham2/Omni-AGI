"""Exact tiled attention and bounded, measured-tier spill-backed activity.

These are ephemeral neural activations, never model weights or a saved-answer
lookup. Files are private raw tensor pages with checksums; no pickle or
unbounded accelerator KV tensor is used. CPU saved activations can expose a
private file-backed virtual tensor without a full anonymous restore allocation;
attention reads and transfers remain bounded. Context capacity and compute-tile
size are deliberately independent.
"""

from __future__ import annotations

import bisect
import contextvars
import errno
import functools
import gc
import hashlib
from itertools import islice
import math
import mmap
import os
import stat
import sys
import time
import threading
import uuid
from collections import OrderedDict
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import torch
from torch.autograd.function import once_differentiable
try:
    from torch.utils._python_dispatch import _get_current_dispatch_mode
    from torch.overrides import _get_current_function_mode
except ImportError:
    _get_current_dispatch_mode = _get_current_function_mode = None

from . import jsonl_span_runtime as _prefill_runtime
from .acceleration import acceleration_enabled
from .offload import NeuralStateResourcePause
from .regional_execution import canonical_device, current_regional_target
from .paged_read_session import ReadSession, activity_page_file, activity_file_identity
from .execution_instrumentation import callback_code_tree, python_callbacks_clear


_ACTIVE_PAGER: contextvars.ContextVar[Optional["WorkingAttentionPager"]] = (
    contextvars.ContextVar("omni_working_attention_pager", default=None)
)
_ACTIVE_CANCELLATION = contextvars.ContextVar("omni_working_attention_cancellation", default=None)
_ACTIVE_HOT_TAIL = contextvars.ContextVar("omni_prepaid_hot_kv_publication", default=None)
_ACTIVE_RESIDENT_SAVED_ACTIVATIONS = contextvars.ContextVar("omni_scoped_resident_saved_activations", default=None)
_SPLIT_COORDINATES_OWNED = object()
_FIXED_TAIL_PADDING = bytes(4096)
_FIXED_PROFILE = functools.partial(sys.getprofile)
_FIXED_TRACE = functools.partial(sys.gettrace)


def _pager_state_guard(method):
    """Serialize short page/accounting operations, never an entire forward."""
    @functools.wraps(method)
    def wrapped(owner, *args, **kwargs):
        pager = getattr(owner, "pager", owner)
        with pager._state_lock:
            return method(owner, *args, **kwargs)
    return wrapped


class WorkingAttentionCancelled(RuntimeError):
    """A cooperative cancellation at a query/key/page boundary."""


def current_working_attention_pager() -> Optional["WorkingAttentionPager"]:
    return _ACTIVE_PAGER.get()


class _ResidentSavedActivationScope:
    def __init__(self, pagers, policy, factory):
        self.tiles = {pager: pager.device_tile_budget_bytes for pager in pagers}
        self.policy, self.factory, self.thread = policy, factory, threading.get_ident()
        self.active, self.open = None, True

    @contextmanager
    def hooks(self, pager):
        if (not self.open or self.thread != threading.get_ident() or current_working_attention_pager() is not pager
                or pager not in self.tiles or pager._closed or pager._closing or pager.resource_policy is not self.policy
                or pager.compute_device.type != "cpu" or pager.scratch_budget_bytes != 0
                or self.tiles[pager] != pager.device_tile_budget_bytes):
            raise RuntimeError("resident saved activities need their original active CPU pager and policy")
        if self.active is not None:
            owner, pack, unpack = self.active
            if owner is not pager:
                raise RuntimeError("resident saved activities cannot nest a different pager")
            # Decoder.forward installs its own nested hooks. Use the same
            # already-open packer and accounting rather than a second pool.
            with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                yield
            return
        with self.factory(pager) as (pack, unpack):
            self.active = (pager, pack, unpack)
            try:
                yield
            finally:
                self.active = None


@contextmanager
def _scoped_resident_saved_activation_hooks(pagers, policy, factory):
    if (type(pagers) is not tuple or not pagers or not callable(factory)
            or _ACTIVE_RESIDENT_SAVED_ACTIVATIONS.get() is not None
            or any(type(pager) is not WorkingAttentionPager or pager.resource_policy is not policy
                   or pager.compute_device.type != "cpu" or pager.scratch_budget_bytes != 0 for pager in pagers)):
        raise ValueError("resident saved activity needs its exact scoped CPU owners")
    resident = _ResidentSavedActivationScope(pagers, policy, factory)
    token = _ACTIVE_RESIDENT_SAVED_ACTIVATIONS.set(resident)
    try:
        yield
    finally:
        resident.open = False
        _ACTIVE_RESIDENT_SAVED_ACTIVATIONS.reset(token)


def kv_context_bytes(
    tokens: int, batch: int, layers: int, width: int, element_bytes: int = 4
) -> int:
    """Exact raw K+V bytes, independent of query/key tile sizes."""
    return 2 * int(tokens) * int(batch) * int(layers) * int(width) * int(element_bytes)


def attention_tile_bytes(
    batch: int,
    heads: int,
    head_dim: int,
    query_tokens: int,
    key_tokens: int,
    element_bytes: int = 4,
    *,
    training: bool = False,
) -> int:
    """Conservative simultaneous tile working set, not a quadratic context.

    Float32/64 online-softmax accumulators, scores, probabilities, causal mask,
    and Q/K/V tiles are included. Backward needs extra probability/gradient
    tiles. Whole returned training gradients/outputs are admitted separately.
    """
    q, k, d = int(query_tokens), int(key_tokens), int(head_dim)
    scalar = max(4, int(element_bytes))
    vectors = (8 * q + 4 * k) * d * scalar
    scores = q * k * (7 * scalar + 1)
    statistics = 8 * q * scalar
    if training:
        vectors += (4 * q + 4 * k) * d * scalar
        scores += 3 * q * k * scalar
    return int(batch) * int(heads) * (vectors + scores + statistics)


@dataclass
class _ActivityPage:
    identifier: str
    shape: Tuple[int, ...]
    dtype: torch.dtype
    size: int
    tensor: Optional[torch.Tensor]
    path: Optional[Path] = None
    digest: Optional[str] = None
    verified_stat: Optional[Tuple[int, int, int, int, int]] = None
    allocated_size: int = 0
    quota_lease: Any = None
    references: int = 1
    unlink_confirmed: bool = False
    backing: Optional["_ActivitySpill"] = None
    retire_unreturned: bool = False
    retiring: bool = False
    # Only a newly provisioned cold page has a physical extent beyond its
    # committed tensor bytes. Legacy pages still have size == file EOF.
    capacity: Optional[int] = None
    verified_fixed_binding: Optional[tuple] = None
    split_predecessor: Optional[str] = None
    retained_context: bool = False


@dataclass(frozen=True)
class _ColdUnreturnedPage:
    page: _ActivityPage
    backing: "_ActivitySpill"
    receipt: object
    quota: object
    native_lease: object
    extent: tuple


class _CommittedActivityReader:
    """An already verified descriptor exposing only the committed prefix."""

    __slots__ = ("_handle", "_extent")

    def __init__(self, handle, extent):
        self._handle, self._extent = handle, extent

    def seek(self, offset):
        if type(offset) is not int or not 0 <= offset <= self._extent:
            raise ValueError("activity read escaped its committed extent")
        return self._handle.seek(offset)

    def readinto(self, buffer):
        offset = self._handle.tell()
        if not 0 <= offset <= self._extent:
            raise ValueError("activity read escaped its committed extent")
        if offset == self._extent:
            return 0
        return self._handle.readinto(memoryview(buffer).cast("B")[:self._extent - offset])


class _ActivitySpill:
    """Create-FD custody, including a failed spill of a still-hot page."""

    def __init__(self, path, identifier):
        from .native_core_paging import _NativeFileReceipt
        self.receipt = _NativeFileReceipt(path)
        self.local_parent = path.parent
        self.key = "activity-page:" + identifier
        self.quota = self.native_lease = None
        self.placed_open = None
        self.preissued = None
        self.descriptor = self.descriptor_identity = None
        self.close_attempted = self.open_attempted = self.finished = self.held = False

    def bind_quota(self, quota):
        self.quota = quota
        if quota is None:
            return
        from .drive_pool import PlacedSpillLease
        from .offload import _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease, SharedResourceLedger
        if type(quota) is PlacedSpillLease:
            self.placed_open = PlacedSpillLease.open
        native = (quota.quota if type(quota) is PlacedSpillLease else
                  quota._lease if type(quota) is _PolicyResourceLease else quota)
        if type(native) is SharedAllocationLease and type(native.ledger) is SharedResourceLedger:
            self.native_lease = native

    def require_drive(self):
        path = self.receipt.path
        owns_path = getattr(self.quota, "owns_path", None)
        if callable(owns_path):
            if not owns_path(path):
                raise OSError("activity spill lost its original selected drive")
        elif path.parent != self.local_parent:
            raise OSError("nonlocal activity spill has no original selected-drive proof")

    def close_fd(self):
        from errno import EBADF
        from .native_core_paging import _native_file_identity
        descriptor = self.descriptor
        if descriptor is None:
            return
        if self.close_attempted:
            try:
                observed = os.fstat(descriptor)
            except OSError as error:
                if error.errno != EBADF:
                    raise
                self.descriptor = None
                return
            if self.descriptor_identity is None:
                raise OSError("activity spill awaits its original descriptor retirement")
            if _native_file_identity(observed) != self.descriptor_identity:
                self.descriptor = None  # Previously closed; never touch its new occupant.
                return
        self.close_attempted = True
        os.close(descriptor)
        self.descriptor = None

    def unlink(self):
        from .native_core_paging import _native_file_identity, _native_open_file_proof, _native_parent
        receipt = self.receipt
        path = receipt.path
        if receipt.unlinked:
            return
        if receipt.identity is None or receipt.parent_identity is None:
            raise OSError("activity spill has no original create descriptor proof")
        self.require_drive()
        with _native_parent(path) as (parent, identity):
            if identity != receipt.parent_identity:
                raise OSError("activity spill parent was replaced")
            def named():
                return (os.stat(path.name, dir_fd=parent, follow_symlinks=False)
                        if parent is not None else path.lstat())
            if not receipt.matches(named()):
                raise OSError("activity spill pathname no longer names the original file")
            self.descriptor = _native_open_file_proof(path, parent=parent)
            self.descriptor_identity, self.close_attempted = None, False
            try:
                opened = os.fstat(self.descriptor)
                self.descriptor_identity = _native_file_identity(opened)
                if not receipt.matches(opened) or not receipt.matches(named()):
                    raise OSError("activity spill descriptor or pathname was replaced")
                if parent is None and _native_file_identity(path.parent.lstat()) != identity:
                    raise OSError("activity spill parent changed immediately before unlink")
                try:
                    if parent is not None:
                        os.unlink(path.name, dir_fd=parent)
                    else:
                        os.unlink(path)
                except BaseException as error:
                    # The actual unlink may have completed before its ACK.
                    # Observe the original open inode, not the missing name.
                    try:
                        current = os.fstat(self.descriptor)
                        if _native_file_identity(current) == receipt.identity and current.st_nlink == 0:
                            receipt.unlinked = True
                    except BaseException as observation:
                        error.cleanup_error = observation
                    raise
                else:
                    receipt.unlinked = True
            except BaseException as error:
                try:
                    self.close_fd()
                except BaseException as cleanup:
                    error.cleanup_error = cleanup
                raise
            else:
                self.close_fd()

    def retire(self):
        receipt, quota = self.receipt, self.quota
        if self.descriptor is not None and not self.close_attempted and not self.finished and receipt.identity is not None:
            # Failed writes can leave a shorter file. Only its still-held
            # create descriptor can establish that extent for rollback.
            receipt.resized(self.descriptor, os.fstat(self.descriptor).st_size)
        self.close_fd()
        if not self.open_attempted:
            if quota is not None:
                release = getattr(quota, "release_unopened_spill", None)
                if not callable(release) or release(receipt.path) is not True:
                    raise OSError("activity spill awaits its unopened quota release")
            return
        self.unlink()
        # This cannot supply deletion authority. Only the descriptor proof
        # above can; the fresh absence merely fences quota retirement.
        try:
            receipt.path.lstat()
        except FileNotFoundError:
            pass
        else:
            raise OSError("retired activity pathname is occupied by another entry")
        if quota is None:
            return
        # The native backing acknowledgement itself releases the quota.
        release = quota.backing_closed if self.held else quota.release
        if release() is False:
            raise OSError("activity spill quota release was not acknowledged")
        if self.native_lease is not None:
            # The ordinary ledger release can return normally but retain its
            # token on a detached drive or an unresolved backing. Do not
            # credit the pager in that case.
            with self.native_lease.ledger._transaction() as db:
                if db.execute("SELECT 1 FROM leases WHERE token=?", (self.native_lease.token,)).fetchone() is not None:
                    raise OSError("activity spill quota remains in its original ledger")


class _OwnedSpillLease:
    """Independent image lifetime; pager.close cannot credit a live backing."""
    def __init__(self, pager, size, shared):
        self.pager, self.shared = pager, shared
        self.key, self.path = uuid.uuid4().hex, getattr(shared, "path", None)
        pager._owned_spill_leases[self.key] = int(size)

    def bind_path(self, path):
        self.path = Path(path)
        if self.shared is not None:
            self.shared.bind_path(path)
        return self

    def open(self):
        return self.shared.open(os.O_WRONLY) if callable(getattr(self.shared, "open", None)) else os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)

    @_pager_state_guard
    def commit(self, actual_allocated_bytes=None, *, path=None, promised_bytes=0):
        self.bind_path(path)
        stat = self.path.stat()
        allocated = max(int(actual_allocated_bytes or 0), int(getattr(stat, "st_blocks", 0)) * 512, int(promised_bytes))
        others = sum(self.pager._owned_spill_leases.values()) - self.pager._owned_spill_leases[self.key]
        if self.pager._allocated_spill_bytes + others + allocated > self.pager.scratch_budget_bytes:
            self.pager._pause("owned saved activity image exceeds designated spill pool")
        if self.shared is not None:
            self.shared.commit(allocated, path=self.path, promised_bytes=promised_bytes)
        self.pager._owned_spill_leases[self.key] = allocated
        return self

    @_pager_state_guard
    def release(self):
        if self.shared is not None:
            self.shared.release()
        if self.path is None or not self.path.exists():
            self.pager._owned_spill_leases.pop(self.key, None)


class WorkingAttentionPager:
    """One shared hot pool and designated spill allowance across all layers.

    ``device_tile_budget_bytes`` is a compute reservation, separate from the
    resident activity pool. A caller's existing resource policy is consulted
    before admissions; configured capacity is never reduced under pressure.
    The optional policy is intentionally duck typed for small, pure fixtures.
    """

    def __init__(
        self,
        directory: Path,
        *,
        resident_budget_bytes: int,
        scratch_budget_bytes: int,
        device_tile_budget_bytes: int,
        resource_policy: Optional[Any] = None,
        page_tokens: int = 256,
        compute_device: Optional[torch.device] = None,
        retained_context_pools: Tuple[Dict[str, Any], ...] = (),
        retained_kv_spill_only: bool = False,
    ):
        self._state_lock = threading.RLock()
        self.directory = Path(directory).resolve()
        self.resident_budget_bytes = max(0, int(resident_budget_bytes))
        self.scratch_budget_bytes = max(0, int(scratch_budget_bytes))
        self.device_tile_budget_bytes = max(1, int(device_tile_budget_bytes))
        self.page_tokens = max(1, int(page_tokens))
        self.resource_policy = resource_policy
        self.compute_device = torch.device("cpu") if compute_device is None else compute_device
        self._pages: Dict[str, _ActivityPage] = {}
        self._cold_unreturned_pages: Dict[str, _ColdUnreturnedPage] = {}
        self._cold_reclaim_active = False
        self._owned_spill_leases: Dict[str, int] = {}
        self._hot: OrderedDict[str, None] = OrderedDict()
        self._resident_bytes = 0
        self._device_hot: Dict[str, OrderedDict[str, None]] = {}
        self._device_resident_bytes: Dict[str, int] = {}
        self._pressure_migration_active = False
        self._migration_pins = set()
        self._fixed_write_pins = set()
        self._fixed_read_pins: Dict[str, int] = {}
        self._deferred_activity_readers = None
        self._retained_kv_primary = None
        self._retained_context_pools: Tuple[Dict[str, Any], ...] = ()
        self.configure_retained_context_pools(retained_context_pools)
        self._spill_bytes = 0
        self._allocated_spill_bytes = 0
        probe = self.directory
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        try:
            self._allocation_unit = max(4096, int(os.statvfs(probe).f_frsize))
        except (AttributeError, OSError):
            # Without a measured filesystem unit, a conservative 64-KiB
            # cluster reservation cannot promote logical bytes to physical
            # capacity. Runtime disk-free policy remains the final gate.
            self._allocation_unit = 64 * 1024
        self._cancelled: Optional[Callable[[], bool]] = None
        self._policy_snapshot: Dict[str, Any] = {}
        self._policy_at = 0.0
        self._writes_since_policy = 0
        self._closed = False
        self._closing = False
        self._metrics: Dict[str, int] = {
            "peakResidentBytes": 0,
            "peakSpillBytes": 0,
            "bytesWritten": 0,
            "bytesRead": 0,
            "pageReads": 0,
            "pageWrites": 0,
            "largestPageBytes": 0,
            "largestReadBytes": 0,
            "peakHostTransferBytes": 0,
            "bytesTransferred": 0,
            "largestKeyTileTokens": 0,
            "largestQueryTileTokens": 0,
            "largestScoreElements": 0,
            "peakComputeTileBytes": 0,
            "largestPrefillBlockTokens": 0,
            "processedPrefillTokens": 0,
            "savedActivationBytes": 0,
            "cancellationChecks": 0,
        }
        if retained_kv_spill_only is not False:
            self.configure_retained_kv_spill_only(retained_kv_spill_only)

    @property
    def retained_kv_spill_only(self) -> bool:
        return self._retained_kv_primary is not None

    @property
    def retained_kv_storage_placement(self):
        return None if self._retained_kv_primary is None else ("selected-drives" if self._retained_kv_primary[3] else "primary-volume")

    def _selected_retained_kv_primary(self):
        from .native_core_paging import _native_file_identity
        from .mini_projection_preferences import selected_mini_storage_policy_sha256
        from .offload import ResourcePolicy

        policy = self.resource_policy
        if (type(policy) is not ResourcePolicy or self.compute_device.type != "cpu" or policy.execution_device != "cpu"
                or not 0 < self.scratch_budget_bytes <= policy.shared_storage_pool_bytes or self._retained_context_pools):
            raise ValueError("retained KV spill needs its admitted CPU and primary storage pool")
        manager = policy.device_resources
        selected_drives = None
        if manager is not None:
            settings = manager.settings
            selected_drives = selected_mini_storage_policy_sha256(settings)
            if (settings["allowStorageSpill"] is not True
                    or (settings.get("regionalExecution") or {}).get("enabled")
                    or any(row["enabled"] and row["deviceId"] != "ram:system" and
                           not (selected_drives and row["deviceId"].startswith("storage:")) for row in settings["allocations"])):
                raise ValueError("retained KV spill cannot use alternate compute grants")
        root = policy.probe_path.resolve(strict=True)
        if not self.directory.is_relative_to(root) or self.directory.resolve() != self.directory:
            raise ValueError("retained KV spill needs its owned primary activity directory")
        parent = self.directory
        while not parent.exists() and parent != root:
            parent = parent.parent
        original = root.lstat()
        if (not stat.S_ISDIR(original.st_mode) or not parent.is_dir()
                or parent.lstat().st_dev != original.st_dev):
            raise ValueError("retained KV spill cannot borrow a different filesystem")
        return policy, root, _native_file_identity(original), selected_drives

    @_pager_state_guard
    def configure_retained_kv_spill_only(self, enabled: bool) -> None:
        """Select an admitted retained-page storage scope only at an empty pager."""
        if type(enabled) is not bool or self._closed or self._closing:
            raise ValueError("retained KV spill requires an open pager and a boolean selection")
        selected = self._selected_retained_kv_primary() if enabled else None
        if selected == self._retained_kv_primary:
            return
        if (self._pages or self._owned_spill_leases or self._cold_unreturned_pages
                or self._deferred_activity_readers is not None):
            self._pause("retained KV spill policy change requires an empty activity pager")
        self._retained_kv_primary = selected

    def _require_retained_kv_page(self, page):
        if (type(page) is not _ActivityPage or page.retained_context is not True
                or self._pages.get(page.identifier) is not page):
            self._pause("activity remains resident: primary scratch is reserved for retained KV")
        if (self.resource_policy is not self._retained_kv_primary[0]
                or self.compute_device.type != "cpu" or page.capacity is not None
                or page.split_predecessor is not None):
            raise ValueError("retained KV spill lost its original ordinary CPU authority")

    def _require_retained_kv_primary(self):
        if self._selected_retained_kv_primary() != self._retained_kv_primary:
            raise ValueError("retained KV spill lost its original primary payer or filesystem")

    @_pager_state_guard
    def status(self) -> Dict[str, Any]:
        return {
            "mode": ("exact-query-key-tiled-measured-resident-tiers-activity-spill"
                     if self._measured_context_tiers() is not None else "exact-query-key-tiled-ram-first-activity-spill"),
            "residentBudgetBytes": self.resident_budget_bytes,
            "scratchBudgetBytes": self.scratch_budget_bytes,
            **({"retainedKvSpillOnly": True} if self.retained_kv_spill_only else {}),
            "deviceTileBudgetBytes": self.device_tile_budget_bytes,
            "residentBudgetExcludesBoundedTransfers": True,
            "residentBytes": self._resident_bytes,
            "retainedDeviceBytes": sum(self._device_resident_bytes.values()),
            "retainedContextPools": [{**pool, "residentBytes": self._device_resident_bytes.get(pool["executionDevice"], 0)}
                                     for pool in self._retained_context_pools],
            "retainedDeviceResidency": dict(self._device_resident_bytes),
            "retainedContextCapacityBytes": self.resident_budget_bytes + sum(pool["budgetBytes"] for pool in self._retained_context_pools),
            "retainedDeviceStorageIsPackedCompute": False,
            "spillBytes": self._allocated_spill_bytes + sum(self._owned_spill_leases.values()),
            "ownedSpillBytes": sum(self._owned_spill_leases.values()),
            "logicalSpillBytes": self._spill_bytes,
            "filesystemAllocationUnitBytes": self._allocation_unit,
            "livePages": len(self._pages),
            "pageMetadataEstimatedBytes": len(self._pages) * 2048,
            "pageMetadataEstimatePerTensorPageBytes": 2048,
            "spillDirectory": str(self.directory),
            "contextPagedToStorage": self._allocated_spill_bytes + sum(self._owned_spill_leases.values()) > 0,
            "exactCausalAttention": True,
            "trainingBackward": "exact-first-order-recomputed-tile-gradients",
            "trainingFullOutputs": "resource-admitted-bounded-windows",
            **self._metrics,
        }

    def _pause(self, message: str, **extra: Any) -> None:
        raise NeuralStateResourcePause(message, {**self.status(), **extra, "paused": True})

    @_pager_state_guard
    def configure_retained_context_pools(self, pools) -> None:
        """Bind current owner-derived partitions, never a renderer projection.

        Reconfiguration does not drop/migrate pages or shrink chosen context.
        Retired owners remain charged until their original pages are released.
        """
        if self.retained_kv_spill_only and pools:
            raise ValueError("retained KV spill cannot use alternate resident context pools")
        checked, groups, devices = [], set(), set()
        for raw in pools:
            pool = dict(raw)
            device, group = pool["executionDevice"], pool["memoryGroupId"]
            if (device in devices or group in groups or group == "ram:system"
                    or type(pool["budgetBytes"]) is not int or pool["budgetBytes"] < 0
                    or torch.device(device).type not in {"cuda", "mps", "xpu", "npu", "tpu", "lpu"}):
                raise ValueError("retained context pools must be distinct admitted device partitions")
            devices.add(device); groups.add(group); checked.append(pool)
        self._retained_context_pools = tuple(checked)

    @_pager_state_guard
    def retained_pool_policy(self):
        policies = []
        for pool in self._retained_context_pools:
            policy = {key: pool.get(key) for key in ("deviceId", "executionDevice", "memoryGroupId", "budgetBytes", "pageBytes",
                "partitionMode", "minimumPackedOwnerBytes", "controlReserveBytes", "transferReserveBytes")}
            if pool.get("coreResidencyUnit") == "ultra-packed-tile":
                policy.pop("minimumPackedOwnerBytes")
                policy.update(coreResidencyUnit="ultra-packed-tile",
                    minimumPackedTileBytes=pool["minimumPackedTileBytes"])
            if isinstance(pool.get("computeTiering"), dict):
                policy["computeTiering"] = dict(pool["computeTiering"])
            policies.append(policy)
        return policies

    def _measured_context_tiers(self):
        """Fast-to-slow measured resident tiers, or the unchanged fallback.

        CPU is a real tier with its own transfer cost to the compute target.
        No rate means unknown, not zero latency. Incomplete comparative data
        preserves the existing producer/RAM-first behavior.
        """
        regional = current_regional_target(self.resource_policy)
        if regional is not None and canonical_device(regional) != canonical_device(self.compute_device):
            return None  # Preserve explicitly armed region/producer placement.
        rows, host_rate = [], None
        for pool in self._retained_context_pools:
            evidence = pool.get("computeTiering")
            if not isinstance(evidence, dict) or evidence.get("computeDevice") != str(self.compute_device):
                return None
            host = evidence.get("hostEffectiveCopyBytesPerSecond")
            if type(host) not in (int, float) or not math.isfinite(host) or host <= 0:
                return None
            if host_rate is not None and host != host_rate:
                return None
            host_rate = host
            rate = evidence.get("effectiveCopyBytesPerSecond")
            measured = type(rate) in (int, float) and math.isfinite(rate) and rate > 0
            rows.append((float(rate) if measured else 0.0, pool["deviceId"], pool))
        if host_rate is None or not any(rate > 0 for rate, _identifier, _pool in rows):
            return None
        rows.append((host_rate, "ram:system", None))
        rows.sort(key=lambda item: (-item[0], item[1]))
        return [pool for _rate, _identifier, pool in rows]

    @staticmethod
    def _tier_device(pool):
        return "cpu" if pool is None else pool["executionDevice"]

    def _tier_bytes(self, device):
        return self._resident_bytes if device == "cpu" else self._device_resident_bytes.get(device, 0)

    def _make_context_room(self, target, size, tiers, *, replaces=None):
        """Move cold LRU pages down, keeping originals until copies succeed.

        Every movement is one existing bounded/admitted page. No extra model,
        unbounded background buffer, capacity increase or context truncation.
        """
        device = self._tier_device(target)
        capacity = self.resident_budget_bytes if target is None else target["budgetBytes"]
        credit = self._replacement_credit(replaces, device)
        if size > capacity + credit:
            self._pause("retained context page does not fit this resident tier")
        index = next(index for index, pool in enumerate(tiers) if self._tier_device(pool) == device)
        while self._tier_bytes(device) + size > capacity + credit:
            self.check_cancelled()
            self._guard_trial_residency()
            hot = self._hot if device == "cpu" else self._device_hot.get(device, {})
            identifier = next((key for key in hot if key != replaces and key not in self._migration_pins), None)
            if identifier is None:
                self._pause("retained context tier awaits its existing owners")
            page = self._pages[identifier]
            if page.retire_unreturned:
                self._retire_unreturned_page(page)
                continue
            moved = False
            for lower in tiers[index + 1:]:
                try:
                    self._make_context_room(lower, page.size, tiers)
                    value = self._copy(page.tensor, torch.device(self._tier_device(lower)), copy=True)
                except (NeuralStateResourcePause, torch.OutOfMemoryError):
                    continue
                self._forget_resident(page)
                page.tensor = value
                self._register_resident(page)
                moved = True
                break
            if not moved:
                self._spill(page)

    def _demote_for_pressure(self, page, *, excluded_devices=()):
        """Use an already-free selected resident slot before writing to disk.

        Unlike cache-capacity balancing, pressure reclaim never recursively
        evicts another tier or reclaims packed owners. Original page bytes and
        accounting stay authoritative until the one bounded copy succeeds.
        None preserves the legacy fallback when comparative rates are unknown.
        """
        tiers = self._measured_context_tiers()
        if tiers is None:
            return None
        if self._pressure_migration_active or page.tensor is None:
            return False
        source = page.tensor
        excluded = {str(value) for value in excluded_devices} | {str(source.device)}
        self._pressure_migration_active = True
        self._migration_pins.add(page.identifier)
        try:
            for pool in tiers:
                device = self._tier_device(pool)
                capacity = self.resident_budget_bytes if pool is None else pool["budgetBytes"]
                if device in excluded or self._tier_bytes(device) + page.size > capacity:
                    continue
                self.check_cancelled()
                try:
                    value = self._copy(source, torch.device(device), copy=True, allow_reclaim=False)
                except (NeuralStateResourcePause, torch.OutOfMemoryError):
                    continue
                # A resource observer may reenter this pager. It cannot retire
                # this pinned source; recheck the target's counters as well.
                if self._pages.get(page.identifier) is not page or page.tensor is not source:
                    self._pause("retained page changed during its bounded pressure migration")
                if self._tier_bytes(device) + page.size > capacity:
                    del value
                    continue
                self._forget_resident(page)
                page.tensor = value
                self._register_resident(page)
                return True
            return False
        finally:
            self._migration_pins.discard(page.identifier)
            self._pressure_migration_active = False

    def _touch(self, page: _ActivityPage) -> None:
        if page.tensor is None:
            return
        device = str(page.tensor.device)
        hot = self._hot if device == "cpu" else self._device_hot[device]
        hot.move_to_end(page.identifier)

    def _register_resident(self, page: _ActivityPage) -> None:
        device = str(page.tensor.device)
        if device == "cpu":
            self._hot[page.identifier] = None
            self._resident_bytes += page.size
            self._metrics["peakResidentBytes"] = max(self._metrics["peakResidentBytes"], self._resident_bytes)
        else:
            self._device_hot.setdefault(device, OrderedDict())[page.identifier] = None
            self._device_resident_bytes[device] = self._device_resident_bytes.get(device, 0) + page.size

    def _forget_resident(self, page: _ActivityPage) -> None:
        if page.tensor is None:
            return
        device = str(page.tensor.device)
        if device == "cpu":
            self._hot.pop(page.identifier, None); self._resident_bytes -= page.size
        else:
            self._device_hot[device].pop(page.identifier, None)
            self._device_resident_bytes[device] -= page.size

    def _copy(self, tensor: torch.Tensor, device: torch.device, *, copy=False, allow_reclaim=True,
              _cold_pair=None) -> torch.Tensor:
        """One bounded admitted transfer; no eager whole-cache migration."""
        self.check_cancelled()
        device = torch.device(device)
        size = tensor.numel() * tensor.element_size()
        if tensor.device == device and not copy:
            return tensor
        if size * 4 > self.device_tile_budget_bytes:
            self._pause("retained context transfer exceeds the bounded tile", pageBytes=size)
        optional_target = device.type in {"xpu", "npu", "tpu", "lpu"}
        # Optional copies enter their actual typed owner's atomic grant and
        # 90% admission below; a separate unowned preflight would incorrectly
        # reject that owner's verified lifetime-based accounting fallback.
        if device.type != "cpu" and not optional_target:
            require = getattr(self.resource_policy, "require_device", None)
            if not callable(require):
                self._pause("retained device context awaits its current owner policy")
            try:
                require(device, size, "retained context device transfer")
            except NeuralStateResourcePause as original:
                pending = original
                if _cold_pair is not None and _cold_pair.settle_before_device_retry(original, size):
                    # The optional host grant can make unified headroom look
                    # tighter. Move the original upload through the same
                    # admission path with no unused paired bytes held.
                    try:
                        require(device, size, "retained context device transfer")
                    except NeuralStateResourcePause as retry:
                        pending = retry
                    else:
                        pending = None
                if pending is not None:
                    reclaim = getattr(self, "reclaim_packed", None)
                    if not allow_reclaim or not callable(reclaim):
                        if pending is original:
                            raise
                        raise pending
                    reclaim(device, size)
                    require(device, size, "retained context device transfer after safe core reclaim")
        host_bytes = size * 2 if tensor.device.type != "cpu" and device.type != "cpu" and tensor.device != device else size if device.type == "cpu" else 0
        if optional_target and tensor.device.type != "cpu":
            # The restricted owner accepts only a canonical CPU byte source,
            # including an explicit clone already on the same optional device.
            host_bytes = max(host_bytes, size * 2)
        if optional_target and tensor.device.type == "cpu" and not tensor.is_contiguous():
            host_bytes = max(host_bytes, size)
        reserve = getattr(self.resource_policy, "reserve_ram", None)
        reservation = reserve(host_bytes, "bounded retained-context transfer") if host_bytes and callable(reserve) else nullcontext()
        with reservation as held:
            source = tensor.detach()
            # Unknown peer routing is not a permission to allocate an
            # unaccounted peer staging buffer. The supported path is bounded.
            if host_bytes and device.type != "cpu":
                source = source.to(device="cpu", copy=True)
            if optional_target:
                manager = getattr(self.resource_policy, "device_resources", None)
                allocator = manager.optional_storage_owner() if manager is not None else None
                if allocator is None:
                    self._pause("optional retained storage awaits its exact allocation owner")
                result = allocator.from_cpu_storage(source.contiguous(), device=str(device), purpose="bounded optional retained-context copy")
            else:
                result = source.to(device=device, copy=copy or source.device != device).contiguous()
            self.check_cancelled()
            if held is not None and device.type == "cpu":
                held.mark_allocated(size)
        if tensor.device != device:
            self._metrics["bytesTransferred"] += size
            if host_bytes:
                self._metrics["peakHostTransferBytes"] = max(self._metrics["peakHostTransferBytes"], host_bytes)
        return result

    def _replacement_credit(self, identifier, device) -> int:
        page = self._pages.get(identifier)
        return (page.size if page is not None and page.references == 1 and page.tensor is not None
                and str(page.tensor.device) == str(device) else 0)

    def _save_device_page(self, tensor: torch.Tensor, pool: Dict[str, Any], *, replaces=None) -> str:
        if self.retained_kv_spill_only:
            raise ValueError("retained KV spill has no alternate device placement")
        device = pool["executionDevice"]
        size = tensor.numel() * tensor.element_size()
        if self._device_resident_bytes.get(device, 0) + size > pool["budgetBytes"] + self._replacement_credit(replaces, device):
            self._pause("retained context device partition is full")
        value = self._copy(tensor, torch.device(device), copy=True)
        page = _ActivityPage(uuid.uuid4().hex, tuple(int(value) for value in tensor.shape), tensor.dtype, int(size), value,
            retained_context=True)
        self._pages[page.identifier] = page
        self._register_resident(page)
        self._metrics["largestPageBytes"] = max(self._metrics["largestPageBytes"], size)
        return page.identifier

    @_pager_state_guard
    def reclaim_device(self, device: torch.device, needed: int) -> None:
        """Demote cold retained pages only after a fresh failed allocation.

        Original storage remains authoritative until a successful CPU copy or
        fully verified spill publication. Stop/pressure never drops a page.
        """
        if self.retained_kv_spill_only or self._pressure_migration_active:
            return  # An observer cannot reclaim the source of its own copy.
        budget = getattr(self.resource_policy, "device_budget", None)
        if not callable(budget):
            return
        name = str(device)
        while self._device_hot.get(name):
            self.check_cancelled()
            status = budget(device, fresh=True)
            if status and status.get("enabled") and status.get("capacityMeasured") and status.get("remainingBytes", 0) >= needed:
                return
            page = self._pages[next(iter(self._device_hot[name]))]
            demoted = self._demote_for_pressure(page, excluded_devices=(name,))
            if demoted is not None:
                if not demoted:
                    self._spill(page)
                continue
            if self._resident_bytes + page.size <= self.resident_budget_bytes:
                try:
                    value = self._copy(page.tensor, torch.device("cpu"), copy=True)
                except NeuralStateResourcePause:
                    self._spill(page)
                else:
                    self._forget_resident(page); page.tensor = value; self._register_resident(page)
            else:
                self._spill(page)

    def check_cancelled(self) -> None:
        with self._state_lock:
            self._metrics["cancellationChecks"] += 1
            if self._closed:
                raise RuntimeError("working attention pager is closed")
            if self._closing:
                raise RuntimeError("working attention pager is closing")
        scoped = _ACTIVE_CANCELLATION.get()
        cancelled = scoped[1] if scoped is not None and scoped[0] is self else self._cancelled
        if cancelled is not None and cancelled():
            raise WorkingAttentionCancelled("working attention cancelled at a tile boundary")

    @contextmanager
    def activate(
        self, cancelled: Optional[Callable[[], bool]] = None
    ) -> Iterator["WorkingAttentionPager"]:
        previous = _ACTIVE_CANCELLATION.get()
        inherited = previous[1] if previous is not None and previous[0] is self else self._cancelled
        cancellation = _ACTIVE_CANCELLATION.set((self, cancelled if cancelled is not None else inherited))
        token = _ACTIVE_PAGER.set(self)
        try:
            self.check_cancelled()
            yield self
        finally:
            _ACTIVE_PAGER.reset(token)
            _ACTIVE_CANCELLATION.reset(cancellation)

    def activate_owned_child(self, child: "WorkingAttentionPager"):
        scoped = _ACTIVE_CANCELLATION.get()
        if (type(child) is not WorkingAttentionPager or child is self or _ACTIVE_PAGER.get() is not self
                or scoped is None or scoped[0] is not self or child.resource_policy is not self.resource_policy):
            raise ValueError("regional attention needs its active root and the same admitted resource owner")
        return child.activate(cancelled=scoped[1])

    @_pager_state_guard
    def _resource_status(self, estimated_ram_bytes: int = 0) -> Dict[str, Any]:
        if self.resource_policy is None:
            return {}
        # Disk reads/writes and thousands of tiny tiles cannot each spawn an
        # OS probe. Refresh the live policy at bounded intervals; track writes
        # since that measurement rather than reusing an unchanged free count.
        now = time.monotonic()
        if now - self._policy_at >= 0.25 or not self._policy_snapshot:
            self._policy_snapshot = dict(
                self.resource_policy.status(estimated_ram_bytes=int(estimated_ram_bytes))
            )
            self._policy_at = now
            self._writes_since_policy = 0
        status = dict(self._policy_snapshot)
        status["estimatedRamBytes"] = int(estimated_ram_bytes)
        available = status.get("availableMemoryBytes")
        reserve = int(status.get("ramReserveBytes", 0))
        resident = status.get("admissionResidentMemoryBytes", status.get("processMemoryBytes", 0))
        process = int(resident or 0)
        budget = status.get("systemRamBudgetBytes")
        status["memoryPressure"] = bool(
            status.get("ramAdmissionVerified") is False
            or
            (available is not None and int(available) - estimated_ram_bytes <= reserve)
            or (budget is not None and process + estimated_ram_bytes > int(budget))
        )
        return status

    @_pager_state_guard
    def admit_compute(
        self, estimated_bytes: int, operation: str = "attention tile", *, device: Optional[torch.device] = None
    ) -> None:
        self.check_cancelled()
        needed = max(0, int(estimated_bytes))
        if needed > self.device_tile_budget_bytes:
            self._pause(
                operation + " exceeds its live compute reservation",
                estimatedComputeBytes=needed,
            )
        target = self.compute_device if device is None else device
        regional = current_regional_target(self.resource_policy)
        if regional is not None and canonical_device(target) != canonical_device(regional):
            raise RuntimeError("regional attention requested a different device than its current admitted region")
        # Only the new explicitly armed regional path uses another device's
        # allocator reading. The original single-device path is unchanged.
        host_needed = 0 if regional is not None and target.type == "cuda" else needed
        status = self._resource_status(host_needed)
        if status.get("memoryPressure"):
            # The hot pool is expendable. Spill before making a live resource
            # pause, but never reduce requested context or discard KV pages.
            self._evict_to(0, excluded_devices=(str(target),))
            self._policy_at = 0.0
            status = self._resource_status(host_needed)
            if status.get("memoryPressure"):
                self._pause(operation + " paused at the live RAM reserve", resource=status)
        free = status.get("acceleratorFreeMemoryBytes")
        if regional is not None or self._device_resident_bytes.get(str(target), 0):
            try:
                self.resource_policy.require_device(target, needed, operation + " device allocation")
            except NeuralStateResourcePause:
                self.reclaim_device(target, needed)
                self.resource_policy.require_device(target, needed, operation + " device allocation")
        elif target.type != "cpu" and free is not None and needed > int(free):
            self._pause(operation + " paused at live accelerator headroom", resource=status)
        self._metrics["peakComputeTileBytes"] = max(
            self._metrics["peakComputeTileBytes"], needed
        )

    def _admit_write(self, size: int, *, check_disk=True, allocated_bytes=None) -> None:
        allocated = math.ceil(int(size) / self._allocation_unit) * self._allocation_unit if allocated_bytes is None else allocated_bytes
        full = self._allocated_spill_bytes + sum(self._owned_spill_leases.values()) + allocated > self.scratch_budget_bytes
        if full and check_disk and getattr(self, "_cold_unreturned_pages", None):
            self._reclaim_unreturned_cold(allocated)
            full = self._allocated_spill_bytes + sum(self._owned_spill_leases.values()) + allocated > self.scratch_budget_bytes
        if full:
            self._pause(
                "working activity spill pool is full; context was not truncated",
                requiredAdditionalSpillBytes=allocated,
            )
        if not check_disk:
            return  # The placed lease already checked its actual selected drive.
        status = self._resource_status()
        free = status.get("diskFreeBytes")
        reserve = int(status.get("diskReserveBytes", 0))
        if free is not None and int(free) - self._writes_since_policy - allocated <= reserve:
            self._pause("working activity spill paused at disk reserve", resource=status)

    @_pager_state_guard
    def reserve_owned_spill(self, size: int, operation: str = "saved activity image"):
        self.check_cancelled()
        if self.retained_kv_spill_only:
            self._pause("activity remains resident: primary scratch is reserved for retained KV")
        shared, allocated = self._reserve_page_spill(size, operation, ".saved-activation")
        return _OwnedSpillLease(self, allocated, shared)

    def _reserve_page_spill(self, size, operation, suffix, *, backing=None, _placed_only=False, _page=None):
        selected_drives = self.retained_kv_storage_placement == "selected-drives"
        if self.retained_kv_spill_only:
            self._require_retained_kv_page(_page)
            self._require_retained_kv_primary()
            if (_placed_only or backing is None or backing is not _page.backing or suffix != ".activity"
                    or backing.receipt.path.parent != self.directory):
                raise ValueError("retained KV spill needs its original primary page backing")
        place = (getattr(self.resource_policy, "allocate_retained_kv_spill_file", None) if selected_drives else
                 None if self.retained_kv_spill_only else getattr(self.resource_policy, "allocate_spill_file", None))
        placed = place(size, operation, suffix, cancelled=self.check_cancelled) if callable(place) else None
        if selected_drives and placed is None:
            self._pause("retained KV awaits its original selected drive; primary fallback is not authorized")
        if _placed_only and placed is None:
            self._pause("shared KV suffix awaits its authorized selected placement")
        if placed is not None and backing is not None:
            backing.quota = placed
            backing.receipt.path = Path(placed.path).absolute()
        allocated = placed.promised_bytes if placed is not None else math.ceil(int(size) / self._allocation_unit) * self._allocation_unit
        if placed is not None and backing is not None:
            self._owned_spill_leases[backing.key] = allocated
            backing.bind_quota(placed)
            # The just-issued promise is accounted without charging its own
            # admission twice. If admission fails, keep it for exact rollback.
            self._owned_spill_leases[backing.key] = 0
        try:
            self._admit_write(size, check_disk=placed is None, allocated_bytes=allocated)
        except BaseException:
            if placed is not None:
                if backing is None:
                    placed.release()
                else:
                    self._owned_spill_leases[backing.key] = allocated
            raise
        if placed is not None:
            if backing is not None:
                self._owned_spill_leases[backing.key] = allocated
            return placed, allocated
        reserve = getattr(self.resource_policy, "reserve_spill", None)
        quota = reserve(allocated, operation) if callable(reserve) else None
        if backing is not None:
            self._owned_spill_leases[backing.key] = allocated
            backing.bind_quota(quota)
        return quota, allocated

    def _retire_page_backing(self, page):
        backing = page.backing
        try:
            backing.retire()
        finally:
            if page.path is not None:
                page.unlink_confirmed = backing.receipt.unlinked
        self._owned_spill_leases.pop(backing.key, None)
        page.backing = None

    def _spill(self, page: _ActivityPage) -> None:
        if self.retained_kv_spill_only:
            self._require_retained_kv_page(page)
        if page.identifier in self._migration_pins:
            self._pause("retained activity page is pinned by its bounded pressure migration")
        if page.path is None:
            self.check_cancelled()
            self._migration_pins.add(page.identifier)
            try:
                if page.backing is not None:
                    self._retire_page_backing(page)
                backing = _ActivitySpill(self.directory / (page.identifier + ".activity"), page.identifier)
                self._owned_spill_leases[backing.key] = 0
                page.backing = backing
                try:
                    self._write_spill_page(page, backing)
                except BaseException as error:
                    try:
                        self._retire_page_backing(page)
                    except BaseException as cleanup:
                        error.cleanup_error, error.retirement_owner = cleanup, self
                        error.cleanup_retirement_owner = self
                    raise
            finally:
                self._migration_pins.discard(page.identifier)
        self._forget_resident(page)
        page.tensor = None

    def _write_spill_page(self, page, backing):
        from types import BuiltinFunctionType
        preissued = backing.preissued
        if self.retained_kv_spill_only:
            self._require_retained_kv_page(page)
            if preissued is not None:
                raise ValueError("retained KV spill cannot borrow a pending placed allocation")
        if preissued is None:
            quota, promised = self._reserve_page_spill(page.size, "working activity page", ".activity", backing=backing, _page=page)
        else:
            quota, promised = backing.quota, preissued
            self._require_preissued_activity(page)
        receipt = backing.receipt
        path = receipt.path
        if getattr(quota, "path", None) is None:
            self.directory.mkdir(parents=True, exist_ok=True)
        # Local pending loans remain unbound until an actual create-FD proof
        # exists. Placed loans were already bound by the selected drive.
        assert page.tensor is not None
        reserve = getattr(self.resource_policy, "reserve_ram", None)
        reservation = reserve(page.size * 2, "bounded activity spill transfer") if callable(reserve) else nullcontext()
        with reservation:
            flat = self._copy(page.tensor, torch.device("cpu")).contiguous().reshape(-1)
            if flat.numel() and flat.stride(0) != 1:
                flat = flat.clone(memory_format=torch.contiguous_format)
            payload = flat.view(torch.uint8).numpy().tobytes()
        self.check_cancelled()
        backing.require_drive()
        if self.retained_kv_spill_only:
            self._require_retained_kv_primary()
        if preissued is not None:
            self._require_preissued_activity(page)
            backing.preissued = None  # The exact pending reservation can open only once.
        backing.open_attempted = True
        opener = getattr(quota, "open", None)
        local_open = os.open
        try:
            backing.descriptor = (opener(os.O_WRONLY) if callable(opener) else local_open(
                path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) |
                    getattr(os, "O_BINARY", 0), 0o600))
        except FileExistsError:
            # Only the actual exclusive opener proves this call created
            # nothing. Never unlink an occupant or adopt it into the loan.
            if type(local_open) is BuiltinFunctionType and (not callable(opener) or
                    backing.placed_open is not None and getattr(opener, "__func__", None) is backing.placed_open):
                backing.open_attempted = False
            raise
        try:
            receipt.capture(backing.descriptor)
        finally:
            backing.descriptor_identity = receipt.identity
        if self.retained_kv_storage_placement == "primary-volume" and receipt.identity[0] != self._retained_kv_primary[2][0]:
            raise ValueError("created retained KV file is not on the selected primary filesystem")
        with os.fdopen(backing.descriptor, "wb", closefd=False) as handle:
            if handle.write(payload) != len(payload):
                raise OSError("working activity page had a short write")
        row_bytes = getattr(page, "_fixed_tail_row_bytes", None)
        capacity = None
        if (row_bytes is not None and backing.native_lease is not None
                and row_bytes <= promised - page.size <= 65535
                and (backing.placed_open is not None or path.parent == self.directory)
                and self._supports_fixed_kv_tail()):
            # The selected drive may round differently from local storage.
            # Only its already issued original promise supplies capacity.
            backing.require_drive()
            capacity = self._provision_tail_extent(backing.descriptor, page.size, promised)
        extent = page.size if capacity is None else capacity
        receipt.resized(backing.descriptor, extent)
        observed = os.fstat(backing.descriptor)
        if not receipt.matches(observed):
            raise OSError("activity spill descriptor changed before publication")
        backing.finished = True
        backing.close_fd()
        if not receipt.current():
            raise OSError("activity spill pathname changed before publication")
        blocks = getattr(observed, "st_blocks", None)
        allocated = (max(page.size, int(blocks) * 512) if blocks is not None else
                     math.ceil(page.size / self._allocation_unit) * self._allocation_unit)
        self._owned_spill_leases[backing.key] = max(promised, allocated)
        if self._allocated_spill_bytes + sum(self._owned_spill_leases.values()) > self.scratch_budget_bytes:
            self._pause("physical activity-page allocation exceeds the spill pool; context was not truncated")
        if quota is not None:
            quota.bind_path(path)
            if not receipt.current():
                raise OSError("activity spill pathname changed during quota binding")
            if backing.native_lease is not None:
                # Until the actual unlink is acknowledged, reconciliation
                # must not infer reclamation from disappearance of the name.
                backing.held = True
                # Establish identity at the observation that actually feeds
                # SQLite, not just on either side of the quota callback.
                quota.commit(allocated, path=path, retain_open_backing=True, _expected_file=receipt)
                observed_physical = backing.native_lease._physical
                if observed_physical is not None and observed_physical > allocated:
                    allocated = observed_physical
                    self._owned_spill_leases[backing.key] = max(promised, allocated)
                    if self._allocated_spill_bytes + sum(self._owned_spill_leases.values()) > self.scratch_budget_bytes:
                        self._pause("physical activity-page allocation exceeds the spill pool; context was not truncated")
            else:
                quota.commit(allocated, path=path)
        self.check_cancelled()
        if not receipt.current():
            raise OSError("activity spill pathname changed during quota publication")
        digest = hashlib.sha256(payload).hexdigest()
        page.path, page.quota_lease, page.digest, page.allocated_size = path, quota, digest, allocated
        page.capacity = capacity
        self._owned_spill_leases.pop(backing.key)
        self._spill_bytes += page.size
        self._allocated_spill_bytes += allocated
        self._writes_since_policy += allocated
        self._metrics["bytesWritten"] += extent
        self._metrics["pageWrites"] += 1
        self._metrics["peakSpillBytes"] = max(
            self._metrics["peakSpillBytes"], self._allocated_spill_bytes
        )

    def _supports_fixed_kv_tail(self):
        if self.retained_kv_spill_only or not acceleration_enabled():
            return False
        from .device_resources import DeviceResourceManager
        from .offload import ResourcePolicy
        from .trusted_backend_extensions import ordinary_native_observers_qualified
        if type(self) is not WorkingAttentionPager or type(self.resource_policy) is not ResourcePolicy:
            return False
        manager = self.resource_policy.device_resources
        if manager is not None and (type(manager) is not DeviceResourceManager
                or manager.settings["allowStorageSpill"] is not True):
            return False
        reuse = sys.modules.get(__package__ + ".exact_prefix_reuse")
        if reuse is not None and reuse.best_work_prefix_trial_active():
            return False
        device = self.compute_device.type
        if device == "mps" and current_regional_target(self.resource_policy) is not None:
            return False
        return (
            device in ("cpu", "mps") and not self._retained_context_pools
            and os.name == "posix" and 0 < self._allocation_unit <= 65536
            and callable(getattr(os, "pread", None)) and callable(getattr(os, "pwrite", None))
            and not gc.callbacks and getattr(sys, "monitoring", None) is None
            and _FIXED_PROFILE() is None and _FIXED_TRACE() is None
            and _get_current_dispatch_mode is not None and _get_current_dispatch_mode() is None
            and _get_current_function_mode is not None and _get_current_function_mode() is None
            and ordinary_native_observers_qualified())

    def _fixed_tail_row_bytes(self, chunk, page_tokens):
        if (type(chunk) is not torch.Tensor or chunk.device.type not in ("cpu", self.compute_device.type)
                or not self._supports_fixed_kv_tail()):
            return None
        if getattr(chunk.dtype, "itemsize", None) != chunk.element_size():
            return None  # Unknown typed-storage ABI remains raw.
        size = chunk.numel() * chunk.element_size()
        if size == 0 or not 0 < chunk.shape[0] < page_tokens:
            return None
        # Birth can only use capacity from its actual allocator. This hint
        # supplies the logical width, never a promise about disk allocation.
        return size // chunk.shape[0]

    def _provision_tail_extent(self, fd, size, capacity):
        """Optional birth-time padding; never redimension a live raw page."""
        try:
            offset = size
            padding = memoryview(_FIXED_TAIL_PADDING)
            while offset < capacity:
                piece = padding[:min(len(padding), capacity - offset)]
                count = os.pwrite(fd, piece, offset)
                if not 0 < count <= len(piece):
                    raise OSError("fixed KV capacity had a short padding write")
                offset += count
            os.fsync(fd)
            info = os.fstat(fd)
            if info.st_size == capacity and getattr(info, "st_blocks", -1) * 512 == capacity:
                return capacity
        except InterruptedError:
            raise
        except OSError as error:
            # Filesystems that cannot supply the optional padding continue
            # with the original prefix and raw physical format.
            if error.errno not in (errno.ENOSPC, getattr(errno, "EDQUOT", -1), getattr(errno, "EOPNOTSUPP", -1)):
                raise
        os.ftruncate(fd, size)
        return None

    def _retire_unreturned_page(self, page: _ActivityPage) -> None:
        self.check_cancelled()
        if self._pages.get(page.identifier) is not page or page.references != 1:
            self._pause("unreturned activity page has another or unknown source owner")
        self.release_page(page.identifier)

    def _note_unreturned_cold(self, identifier: str) -> None:
        # The shared suffix caller invokes this only for a staged, unpublished
        # reference. Keep its existing retirement marker even if the optional
        # pressure index cannot accept another entry.
        page = self._pages.get(identifier)
        if page is None:
            return
        page.retire_unreturned = True
        backing = page.backing
        if (page.tensor is None and page.path is not None and backing is not None
                and backing.finished and backing.held and backing.native_lease is not None
                and backing.placed_open is None and len(self._cold_unreturned_pages) < 8):
            try:
                receipt = backing.receipt
                self._cold_unreturned_pages[identifier] = _ColdUnreturnedPage(
                    page, backing, receipt, backing.quota, backing.native_lease,
                    (page.path, page.size, page.allocated_size, receipt.path,
                     receipt.identity, receipt.parent_identity, receipt.size))
            except MemoryError:
                pass

    def _unreturned_cold_current(self, identifier, owner):
        page, backing, receipt = owner.page, owner.backing, owner.receipt
        return (self._cold_unreturned_pages.get(identifier) is owner
            and self._pages.get(identifier) is page and page.retire_unreturned
            and (not self.retained_kv_spill_only or page.retained_context is True)
            and page.references == 1 and not page.retiring and page.tensor is None
            and page.path is not None and page.path.parent == self.directory
            and page.backing is backing and backing.receipt is receipt
            and page.quota_lease is owner.quota and backing.quota is owner.quota
            and backing.native_lease is owner.native_lease and backing.held and backing.finished
            and backing.placed_open is None
            and owner.extent == (page.path, page.size, page.allocated_size, receipt.path,
                receipt.identity, receipt.parent_identity, receipt.size)
            and identifier not in self._migration_pins and identifier not in self._fixed_write_pins
            and not self._fixed_read_pins.get(identifier))

    @_pager_state_guard
    def _reclaim_unreturned_cold(self, allocated: int) -> None:
        """Retry at most one failed pair, never scan or discard live cursors."""
        if self._closed or self._closing or self._cold_reclaim_active or self._in_best_work_trial():
            return
        self._cold_reclaim_active = True
        try:
            for identifier, owner in tuple(islice(self._cold_unreturned_pages.items(), 2)):
                if self._allocated_spill_bytes + sum(self._owned_spill_leases.values()) + allocated <= self.scratch_budget_bytes:
                    break
                if self._pages.get(identifier) is not owner.page:
                    self._cold_unreturned_pages.pop(identifier, None)
                    continue
                if not self._unreturned_cold_current(identifier, owner):
                    continue
                if self._in_best_work_trial():
                    return  # Keep the ordinary spill-pool refusal for private trials.
                self.check_cancelled()
                if self._in_best_work_trial() or not self._unreturned_cold_current(identifier, owner):
                    continue
                # The existing release path alone owns unlink, lease ACK and
                # physical byte credit. Propagate any exact Stop or refusal.
                self.release_page(identifier)
        finally:
            self._cold_reclaim_active = False

    def _in_best_work_trial(self):
        import sys
        prefix = sys.modules.get((globals().get("__package__") or "") + ".exact_prefix_reuse")
        return prefix is not None and prefix.best_work_prefix_trial_active()

    def _guard_trial_residency(self):
        # Trials borrow the ordinary pager but not the right to evict,
        # demote, or retry retirement of pages its live owners still hold.
        if self._in_best_work_trial():
            self.check_cancelled()
            self._pause("private Best Work prefix needs resident headroom without evicting live pages")

    def _evict_to(self, target: int, *, excluded_devices=(), _allow_protected=False) -> None:
        target = max(0, int(target))
        while self._resident_bytes > target and self._hot:
            self._guard_trial_residency()
            if self.retained_kv_spill_only:
                identifier = next((key for key in self._hot if key not in self._migration_pins
                    and (self._pages[key].retained_context is True or self._pages[key].retire_unreturned)), None)
                if identifier is None:
                    if _allow_protected:
                        return
                    self._pause("activity remains resident: primary scratch is reserved for retained KV")
            else:
                identifier = next((key for key in self._hot if key not in self._migration_pins), None)
            if identifier is None:
                self._pause("working activity reclaim awaits its bounded pressure migration")
            page = self._pages[identifier]
            if page.retire_unreturned:
                self._retire_unreturned_page(page)
                continue
            if not self._demote_for_pressure(page, excluded_devices=excluded_devices):
                self._spill(page)

    @_pager_state_guard
    def save_page(self, tensor: torch.Tensor, *, retained_context: bool = False, replaces=None, _fixed_tail_row_bytes=None) -> str:
        self.check_cancelled()
        if self.retained_kv_spill_only:
            if type(retained_context) is not bool or tensor.device.type != "cpu" or _fixed_tail_row_bytes is not None:
                raise ValueError("retained KV spill needs a typed ordinary CPU activity page")
            if replaces is not None:
                original = self._pages.get(replaces)
                if original is None or original.retained_context is not retained_context:
                    raise ValueError("retained KV spill cannot reclassify a replacement page")
        size = tensor.numel() * tensor.element_size()
        # Reserve before copying an accelerator tensor to host. The temporary
        # copy is bounded by page size even when the hot pool is zero bytes.
        if size * 4 > self.device_tile_budget_bytes:
            self._pause("activity page exceeds bounded transfer reservation", pageBytes=size)
        if retained_context and self._retained_context_pools:
            loan = _ACTIVE_HOT_TAIL.get()
            if loan is not None and loan.matches(self, tensor, replaces):
                loan.decline()
            # Keep RAM-first behavior for CPU producers. A producer already on
            # an admitted GPU avoids a needless host roundtrip; all other
            # devices are overflow, ordered by measured rates where known.
            measured_tiers = self._measured_context_tiers()
            pools = (measured_tiers if measured_tiers is not None else
                sorted(self._retained_context_pools, key=lambda item: item["executionDevice"] != str(tensor.device)))
            cpu_fits = self._resident_bytes + size <= self.resident_budget_bytes + self._replacement_credit(replaces, "cpu") and not self._resource_status(size).get("memoryPressure")
            for pool in pools:
                try:
                    if measured_tiers is not None:
                        self._make_context_room(pool, size, measured_tiers, replaces=replaces)
                        if pool is None:
                            return self._save_host_page(tensor, retained_context=retained_context, replaces=replaces)
                    elif cpu_fits and pool["executionDevice"] != str(tensor.device):
                        break
                    return self._save_device_page(tensor, pool, replaces=replaces)
                except (NeuralStateResourcePause, torch.OutOfMemoryError) as error:
                    # A failed placement can still own an issued loan. A
                    # later tier fitting does not settle that original ACK.
                    if (getattr(error, "retirement_owner", None) is not None
                            or getattr(error, "device_reservation_retirement_owner", None) is not None):
                        raise
                    continue  # Another selected tier may fit; never truncate.
        if _fixed_tail_row_bytes is not None:
            return self._save_host_page(tensor, retained_context=retained_context, replaces=replaces,
                _fixed_tail_row_bytes=_fixed_tail_row_bytes)
        return self._save_host_page(tensor, retained_context=retained_context, replaces=replaces)

    def _save_host_page(self, tensor, *, retained_context=False, replaces=None, _fixed_tail_row_bytes=None):
        size = tensor.numel() * tensor.element_size()
        loan = _ACTIVE_HOT_TAIL.get()
        if loan is not None and not loan.matches(self, tensor, replaces):
            loan = None
        replacement_credit = self._replacement_credit(replaces, "cpu")
        if self.retained_kv_spill_only and not retained_context:
            protected = sum(page.size for key in self._hot if (page := self._pages[key]).retained_context is not True
                            and not page.retire_unreturned)
            if protected + size > self.resident_budget_bytes + replacement_credit:
                self._pause("activity remains resident: primary scratch is reserved for retained KV")
        self._evict_to(max(0, self.resident_budget_bytes + replacement_credit - size),
                       _allow_protected=self.retained_kv_spill_only and retained_context)
        reclaim = getattr(self, "reclaim_packed", None)
        reclaimed = False
        status = self._resource_status(size)
        if status.get("memoryPressure") and loan is not None:
            # Recheck only after the unused prepaid page portion is removed;
            # it must never trigger reclaim or pressure-spill by itself.
            loan.decline()
            loan = None
            self._policy_at = 0.0
            status = self._resource_status(size)
        if status.get("memoryPressure"):
            if callable(reclaim):
                reclaim(torch.device("cpu"), size); reclaimed = True
            self._evict_to(0, _allow_protected=self.retained_kv_spill_only)
            self._policy_at = 0.0
            if self._resource_status(size).get("memoryPressure"):
                self._pause("activity page transfer paused at live RAM reserve")
        reserve_ram = getattr(self.resource_policy, "reserve_ram", None)
        reservation = None if loan is None else loan.borrow(size)
        if reservation is None:
            try:
                reservation = reserve_ram(size, "working activity hot page") if callable(reserve_ram) else nullcontext()
            except NeuralStateResourcePause:
                if reclaimed or not callable(reclaim):
                    raise
                reclaim(torch.device("cpu"), size)
                reservation = reserve_ram(size, "working activity hot page after safe core reclaim")
        with reservation as held:
            page = _ActivityPage(
                uuid.uuid4().hex, tuple(int(value) for value in tensor.shape), tensor.dtype, int(size),
                tensor.detach().to(device="cpu", copy=True).contiguous(),
                retained_context=retained_context,
            )
            if held is not None:
                held.mark_allocated(size)
        if tensor.device.type != "cpu":
            self._metrics["bytesTransferred"] += size
        if _fixed_tail_row_bytes is not None:
            page._fixed_tail_row_bytes = _fixed_tail_row_bytes
        self._pages[page.identifier] = page
        self._register_resident(page)
        self._metrics["largestPageBytes"] = max(self._metrics["largestPageBytes"], size)
        self._metrics["peakHostTransferBytes"] = max(self._metrics["peakHostTransferBytes"], size)
        try:
            self._evict_to(self.resident_budget_bytes + replacement_credit)
        except BaseException as error:
            # No cursor received this identifier. If a failed rollback must
            # remain reachable, reclaim retries that original retirement
            # instead of turning the abandoned bytes into a fresh cold page.
            # Do not immediately repeat an unresolved backing's failed rollback.
            page.retire_unreturned = page.backing is not None
            if not page.retire_unreturned:
                try:
                    self.release_page(page.identifier)
                except BaseException as cleanup:
                    page.retire_unreturned = True
                    error.cleanup_error, error.retirement_owner = cleanup, self
                    error.cleanup_retirement_owner = self
            raise
        self._metrics["peakResidentBytes"] = max(
            self._metrics["peakResidentBytes"], self._resident_bytes
        )
        return page.identifier

    def _activity_file_binding(self, page):
        if (self._closed or self._pages.get(page.identifier) is not page or page.tensor is not None or page.unlink_confirmed
                or page.path is None or page.digest is None):
            raise ValueError("cold working activity lost its current page owner")
        if self.retained_kv_spill_only:
            self._require_retained_kv_page(page)
            self._require_retained_kv_primary()
            placed = self.retained_kv_storage_placement == "selected-drives"
            if (page.backing is None or (page.backing.placed_open is not None) != placed
                    or not placed and page.path.parent != self.directory):
                raise ValueError("cold retained KV lost its original reviewed page backing")
            page.backing.require_drive()
        binding = (page.identifier, page.path, page.shape, page.dtype, page.size, page.digest)
        if page.capacity is None:
            return binding
        from .native_core_paging import _NativeFileReceipt
        from .shared_resource_ledger import SharedAllocationLease
        backing = page.backing
        native = backing.native_lease if type(backing) is _ActivitySpill else None
        itemsize = getattr(page.dtype, "itemsize", None) if type(page.dtype) is torch.dtype else None
        if (type(page) is not _ActivityPage or type(page.capacity) is not int or type(page.size) is not int
                or type(page.allocated_size) is not int or not 0 < page.size <= page.capacity <= page.allocated_size
                or page.retiring or page.retire_unreturned or page.references < 1
                or type(page.digest) is not str or len(page.digest) != 64
                or type(page.shape) is not tuple or not page.shape
                or any(type(length) is not int or length < 1 for length in page.shape)
                or type(itemsize) is not int or itemsize < 1 or math.prod(page.shape) * itemsize != page.size
                or type(backing) is not _ActivitySpill or backing.finished is not True or backing.held is not True
                or type(native) is not SharedAllocationLease or native.kind != "spill"
                or native.allocated is not True or native._held is not True or native._path != page.path
                or page.quota_lease is None or page.quota_lease is not backing.quota
                or type(backing.receipt) is not _NativeFileReceipt or backing.receipt.path != page.path
                or backing.receipt.size != page.capacity or backing.receipt.unlinked
                or backing.receipt.identity is None or backing.receipt.parent_identity is None):
            raise ValueError("fixed activity page lost its original backing or committed geometry")
        receipt = backing.receipt
        return (*binding, page.capacity, page.allocated_size, id(backing), id(receipt),
                receipt.identity, receipt.parent_identity, id(native))

    @contextmanager
    def _pin_fixed_activity_read(self, page):
        binding = self._activity_file_binding(page)
        identifier = binding[0]
        self._fixed_read_pins[identifier] = self._fixed_read_pins.get(identifier, 0) + 1
        try:
            yield binding
        finally:
            remaining = self._fixed_read_pins[identifier] - 1
            if remaining:
                self._fixed_read_pins[identifier] = remaining
            else:
                del self._fixed_read_pins[identifier]

    def _fixed_activity_open_identity(self, page, binding, descriptor):
        if binding != self._activity_file_binding(page):
            raise ValueError("working activity page source changed during read")
        opened = os.fstat(descriptor)
        named = binding[1].stat(follow_symlinks=False)
        observed = activity_file_identity(opened)
        receipt = page.backing.receipt
        blocks = getattr(opened, "st_blocks", None)
        if (not receipt.matches(opened) or not receipt.matches(named) or not receipt.current()
                or type(blocks) is not int or not binding[6] <= blocks * 512 <= binding[7]
                or activity_file_identity(named) != observed):
            raise ValueError("fixed activity page descriptor or path changed during read")
        return observed

    def _fixed_activity_digest(self, read, size, chunk_bytes, *, active_read=False):
        digest = hashlib.sha256()
        remaining = size
        while remaining:
            count = min(chunk_bytes, remaining)
            payload = read(count)
            got = len(payload)
            if not 0 < got <= count:
                raise ValueError("fixed activity page became shorter during committed-prefix validation")
            digest.update(payload)
            remaining -= got
            if active_read:
                self._metrics["bytesRead"] += got
                self._metrics["largestReadBytes"] = max(self._metrics["largestReadBytes"], got)
                self.check_cancelled()
        return digest.hexdigest()

    @contextmanager
    def _verified_fixed_page_file(self, page, *, verification_window_bytes):
        with self._pin_fixed_activity_read(page) as binding:
            def opener(*, retained=False, acquired=None):
                descriptor = os.open(binding[1], os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
                try:
                    if acquired is not None:
                        acquired(descriptor)
                    return os.fdopen(descriptor, "rb", buffering=0, closefd=not retained)
                except BaseException:
                    if not retained:
                        os.close(descriptor)
                    raise

            with activity_page_file(self, page, binding, opener) as entry:
                handle, signature = entry.handle, entry.identity

                def validate():
                    if self._fixed_activity_open_identity(page, binding, handle.fileno()) != signature:
                        raise ValueError("fixed activity page descriptor or path changed during read")

                self.check_cancelled()
                validate()
                if signature != page.verified_stat or binding != page.verified_fixed_binding:
                    block_bytes = max(1, min(256 * 1024, self.device_tile_budget_bytes // 8))
                    if verification_window_bytes is not None:
                        block_bytes = max(1, min(block_bytes, int(verification_window_bytes)))
                    handle.seek(0)
                    digest = self._fixed_activity_digest(handle.read, binding[4], block_bytes, active_read=True)
                    validate()
                    if digest != binding[5]:
                        raise ValueError("fixed activity page committed checksum mismatch")
                    page.verified_stat, page.verified_fixed_binding = signature, binding
                yield _CommittedActivityReader(handle, binding[4])
                self.check_cancelled()
                validate()
            if binding != self._activity_file_binding(page):
                raise ValueError("working activity page source changed while closing its reader")

    @contextmanager
    def _verified_page_file(self, page, *, verification_window_bytes=None):
        """Same digest proof, anchored to the descriptor actually read.

        ReadSession may retain two descriptors within ONE operation. It never
        supplies a checksum, data buffer or SQLite proof for these raw pages.
        Every fragment still pins descriptor AND path before/after its read.
        """
        if page.capacity is not None:
            with self._verified_fixed_page_file(page, verification_window_bytes=verification_window_bytes) as handle:
                yield handle
            return
        binding = self._activity_file_binding(page)
        def opener(*, retained=False, acquired=None):
            descriptor = os.open(page.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
            try:
                if acquired is not None:
                    acquired(descriptor)
                return os.fdopen(descriptor, "rb", buffering=0, closefd=not retained)
            except BaseException:
                if not retained:
                    os.close(descriptor)
                raise
        with activity_page_file(self, page, binding, opener) as entry:
            handle, signature = entry.handle, entry.identity
            def validate():
                if binding != self._activity_file_binding(page):
                    raise ValueError("working activity page source changed during read")
                opened, named = os.fstat(handle.fileno()), page.path.stat(follow_symlinks=False)
                if (not stat.S_ISREG(opened.st_mode) or not stat.S_ISREG(named.st_mode)
                        or opened.st_size != page.size or activity_file_identity(opened) != signature
                        or activity_file_identity(named) != signature):
                    raise ValueError("working activity page descriptor or path changed during read")
            self.check_cancelled()
            validate()
            if signature != page.verified_stat:
                digest = hashlib.sha256()
                block_bytes = max(1, min(256 * 1024, self.device_tile_budget_bytes // 8))
                if verification_window_bytes is not None:
                    block_bytes = max(1, min(block_bytes, int(verification_window_bytes)))
                handle.seek(0)
                while True:
                    payload = handle.read(block_bytes)
                    if not payload:
                        break
                    digest.update(payload)
                    self._metrics["bytesRead"] += len(payload)
                    self._metrics["largestReadBytes"] = max(self._metrics["largestReadBytes"], len(payload))
                    self.check_cancelled()
                validate()
                if digest.hexdigest() != page.digest:
                    raise ValueError("working activity page checksum or size mismatch")
                page.verified_stat = signature
            yield handle
            # A cancelled/failed read publishes nothing. Successful reads must
            # survive the final cancellation callback AND exact source pins.
            self.check_cancelled()
            validate()

    def _verified_file(self, page: _ActivityPage) -> Path:
        # Compatibility for explicit page-file inspection. Runtime data reads
        # use the held descriptor above, never reopen this returned path.
        if page.capacity is not None:
            raise ValueError("fixed activity pages expose only their committed tensor prefix")
        with self._verified_page_file(page):
            return page.path

    def _read_activity_bytes(self, handle, count):
        """One fresh bytearray, no read(count) bytes + bytearray copy."""
        payload = bytearray(count)
        view, offset = memoryview(payload), 0
        while offset < count:
            self.check_cancelled()
            got = handle.readinto(view[offset:])
            if got is None or not 0 < got <= count - offset:
                raise ValueError("activity page became shorter during a bounded read")
            offset += got
        return payload

    def _fixed_activity_content_signature(self, page, chunk_bytes):
        # Same callback-free source CAS as the legacy signature path, but
        # physical EOF and the extent whose bytes we may hash are different.
        with self._pin_fixed_activity_read(page) as binding:
            descriptor = os.open(binding[1], os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
            try:
                before = self._fixed_activity_open_identity(page, binding, descriptor)
                digest = self._fixed_activity_digest(lambda count: os.read(descriptor, count), binding[4], chunk_bytes)
                after = self._fixed_activity_open_identity(page, binding, descriptor)
                if before != after or digest != binding[5]:
                    raise ValueError("fixed activity page changed while validating its committed source bytes")
            finally:
                os.close(descriptor)
            if binding != self._activity_file_binding(page):
                raise ValueError("working activity page source changed while closing its reader")
            return binding[0], binding[2], str(binding[3]), binding[4], digest

    @_pager_state_guard
    def content_signatures(self, identifiers, *, chunk_bytes=8192, device_read=None):
        """Callback-free exact page bytes for an already admitted source CAS.

        The caller owns RAM for the returned page metadata and two byte chunks.
        This deliberately performs no reserve, reclaim, transfer, cancellation
        or read_page callback. CPU hot bytes are hashed directly in bounded
        views; cold files are descriptor-anchored and verified before/after the
        bounded scan. Non-CPU hot storage needs its explicit device adapter.
        """
        if (type(identifiers) not in (tuple, list) or type(chunk_bytes) is not int or
                not 1 <= chunk_bytes <= 65536 or any(type(value) is not str for value in identifiers)):
            raise ValueError("page content signatures need explicit owned identifiers and bounded scratch")
        if self._closed or self._closing: raise RuntimeError("working activity pager is closed or closing")
        result = []
        for identifier in identifiers:
            page = self._pages[identifier]
            if page.capacity is not None:
                result.append(self._fixed_activity_content_signature(page, chunk_bytes))
                continue
            digest = hashlib.sha256()
            prepared_digest = None
            if page.tensor is not None:
                value = page.tensor
                if (not value.is_contiguous() or
                        tuple(value.shape) != page.shape or value.dtype != page.dtype or
                        value.numel() * value.element_size() != page.size):
                    raise ValueError("exact page source validation needs its supported real CPU storage layout")
                if value.device.type != "cpu":
                    from .ultra_device_tensor_state import UltraDeviceTensorFamily
                    from .chat_finalization_tensor_reader import FinalizationSourceReader
                    if type(device_read) is FinalizationSourceReader and value.device.type in {"npu", "tpu", "lpu", "xpu"}:
                        prepared_digest = device_read.digest(value)
                    elif type(device_read) is not UltraDeviceTensorFamily:
                        raise ValueError("nonCPU hot page source requires its exact prepared GPU family")
                    else:
                        for chunk in device_read.chunks(value): digest.update(chunk)
                else:
                    raw = value.detach().reshape(-1).view(torch.uint8)
                    for offset in range(0, raw.numel(), chunk_bytes):
                        digest.update(raw[offset:offset + chunk_bytes].numpy().tobytes())
            else:
                if page.path is None or page.digest is None:
                    raise ValueError("cold activity page lost its exact file/content identity")
                descriptor = os.open(page.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
                try:
                    before = os.fstat(descriptor)
                    if not stat.S_ISREG(before.st_mode) or before.st_size != page.size:
                        raise ValueError("cold activity page changed type or size")
                    while True:
                        data = os.read(descriptor, chunk_bytes)
                        if not data: break
                        digest.update(data)
                    after = os.fstat(descriptor)
                    signature = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
                    if signature(before) != signature(after) or digest.hexdigest() != page.digest:
                        raise ValueError("cold activity page changed while validating its exact source bytes")
                    current = page.path.stat(follow_symlinks=False)
                    if signature(current) != signature(after):
                        raise ValueError("cold activity page path changed after descriptor validation")
                finally:
                    os.close(descriptor)
            result.append((identifier, page.shape, str(page.dtype), page.size,
                prepared_digest if prepared_digest is not None else digest.hexdigest()))
        return tuple(result)

    def _read_fixed_activity_page(self, page, start, end, device, *, fragment, _cold_pair=None):
        # Keep the logical prefix pinned even during RAM admission, its
        # release, and final copy callbacks, not just while the file is open.
        with self._pin_fixed_activity_read(page) as binding:
            shape, dtype, size = binding[2:5]
            if not fragment:
                start, end = 0, shape[0]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= shape[0]:
                raise ValueError("activity subpage range is invalid")
            row_bytes = size // shape[0]
            count = (end - start) * row_bytes
            reserve = getattr(self.resource_policy, "reserve_ram", None)
            purpose = "bounded cold activity fragment" if fragment else "bounded cold activity page"
            prepaid = _cold_pair is not None and _cold_pair.claim(self, page, start, end, count)
            reservation = reserve(count * 2, purpose) if not prepaid and callable(reserve) else nullcontext()
            with reservation as held:
                if binding != self._activity_file_binding(page):
                    raise ValueError("working activity page source changed during read admission")
                with self._verified_fixed_page_file(page, verification_window_bytes=count) as handle:
                    handle.seek(start * row_bytes)
                    payload = self._read_activity_bytes(handle, count)
                result = torch.frombuffer(payload, dtype=dtype).reshape(end - start, *shape[1:])
                if held is not None:
                    held.mark_allocated(count)
                if prepaid:
                    _cold_pair.materialized(count)
            self._metrics["pageReads"] += 1
            self._metrics["bytesRead"] += count
            self._metrics["largestReadBytes"] = max(self._metrics["largestReadBytes"], count)
            if device is not None:
                result = (_cold_pair.upload_if_owned(result, device, count)
                    if prepaid and device.type == "mps" else self._copy(result, device))
            if binding != self._activity_file_binding(page):
                raise ValueError("working activity page source changed before read delivery")
            return result

    @_pager_state_guard
    def read_page(self, identifier: str) -> torch.Tensor:
        """Canonical CPU page for checkpoint/training codecs; bounded copy."""
        self.check_cancelled()
        page = self._pages[identifier]
        if page.capacity is not None:
            return self._read_fixed_activity_page(page, 0, 0, None, fragment=False)
        if page.tensor is not None:
            self._touch(page)
            return self._copy(page.tensor, torch.device("cpu"))
        reserve = getattr(self.resource_policy, "reserve_ram", None)
        reservation = reserve(page.size * 2, "bounded cold activity page") if callable(reserve) else nullcontext()
        with reservation as held:
            with self._verified_page_file(page, verification_window_bytes=page.size) as handle:
                handle.seek(0)
                payload = self._read_activity_bytes(handle, page.size)
            result = torch.frombuffer(payload, dtype=page.dtype).reshape(page.shape)
            if held is not None:
                held.mark_allocated(page.size)
        self._metrics["pageReads"] += 1
        self._metrics["bytesRead"] += page.size
        self._metrics["largestReadBytes"] = max(self._metrics["largestReadBytes"], page.size)
        # Cold scans do not evict recently appended hot KV just to cache every
        # old key on the way through. Returned page lifetime is one key tile.
        return result

    @_pager_state_guard
    def read_page_range(self, identifier: str, start: int, end: int, *, device: Optional[torch.device] = None,
                        _cold_pair=None) -> torch.Tensor:
        """Read only a contiguous token range from a time-major activity page."""
        if self.retained_kv_spill_only and (_cold_pair is not None or device is not None and torch.device(device).type != "cpu"):
            raise ValueError("retained KV spill requires ordinary exact CPU readback")
        if _cold_pair is not None:
            from .cold_kv_pair import _Pair
            if type(_cold_pair) is not _Pair:
                raise TypeError("cold KV reservation needs its exact read-pair owner")
        self.check_cancelled()
        page = self._pages[identifier]
        if _cold_pair is not None and _cold_pair.fragment_sources is not None and not _cold_pair.before_fragment():
            _cold_pair = None
        if page.capacity is not None:
            if _cold_pair is None:
                return self._read_fixed_activity_page(page, start, end, device, fragment=True)
            return self._read_fixed_activity_page(page, start, end, device, fragment=True, _cold_pair=_cold_pair)
        if start < 0 or end <= start or end > page.shape[0]:
            raise ValueError("activity subpage range is invalid")
        if page.tensor is not None:
            paired_resident = False
            if _cold_pair is not None:
                paired_resident = _cold_pair.take_resident(self, page, start, end, device)
                if not paired_resident:
                    _cold_pair.stop_using()
            self._touch(page)
            if (paired_resident and _cold_pair.compact_host
                    and not _cold_pair.resident_fits_compact(page, page.tensor)):
                # A changed slice implementation can allocate before returning
                # its result. Return to the ordinary grant first.
                _cold_pair.stop_using(abandoned=True)
                paired_resident = False
            result = page.tensor[start:end]
            if paired_resident and device.type == "mps":
                if (type(result) is torch.Tensor and result.device.type == "cpu"
                        and (not _cold_pair.compact_host or _cold_pair.resident_fits_compact(page, result))):
                    # Use the same original MPS upload with the existing
                    # host-grant fallback. This host page is already owned
                    # by the pager, not a newly materialized cold fragment.
                    return _cold_pair.upload_if_owned(result, device, 0)
                if _cold_pair.compact_host or type(result) is not torch.Tensor or result.device != device:
                    _cold_pair.stop_using(abandoned=True)
            return self._copy(result, device if device is not None else torch.device("cpu"))
        row_bytes = page.size // page.shape[0]
        count = (end - start) * row_bytes
        reserve = getattr(self.resource_policy, "reserve_ram", None)
        prepaid = _cold_pair is not None and _cold_pair.claim(self, page, start, end, count)
        if prepaid and _cold_pair.compact_host:
            return self._read_compact_mps_fragment(page, start * row_bytes, end - start, count,
                device, reserve, _cold_pair)
        reservation = reserve(count * 2, "bounded cold activity fragment") if not prepaid and callable(reserve) else nullcontext()
        with reservation as held:
            with self._verified_page_file(page, verification_window_bytes=count) as handle:
                handle.seek(start * row_bytes)
                payload = self._read_activity_bytes(handle, count)
            result = torch.frombuffer(payload, dtype=page.dtype).reshape(end - start, *page.shape[1:])
            if held is not None:
                held.mark_allocated(count)
            if prepaid:
                _cold_pair.materialized(count)
        self._metrics["pageReads"] += 1
        self._metrics["bytesRead"] += count
        self._metrics["largestReadBytes"] = max(self._metrics["largestReadBytes"], count)
        if prepaid and device is not None and device.type == "mps":
            return _cold_pair.upload_if_owned(result, device, count)
        return self._copy(result, device) if device is not None else result

    def _read_compact_mps_fragment(self, page, offset, rows, count, device, reserve, hold):
        from .cold_kv_pair import _current_compact_host_readers
        paging = sys.modules[__name__]
        prepaid, held = True, None
        with ExitStack() as fallback:
            if not _current_compact_host_readers(paging, self):
                hold.stop_using()
                prepaid = False
                if callable(reserve):
                    held = fallback.enter_context(reserve(count * 2, "bounded cold activity fragment"))
            with self._verified_page_file(page, verification_window_bytes=count) as handle:
                handle.seek(offset)
                # A real descriptor/check_cancelled callback can replace a
                # reader after admission. Settle the smaller window before
                # the replacement runs; keep the original verified extent.
                if prepaid and not _current_compact_host_readers(paging, self):
                    hold.stop_using()
                    prepaid = False
                    if callable(reserve):
                        held = fallback.enter_context(reserve(count * 2, "bounded cold activity fragment"))
                payload = self._read_activity_bytes(handle, count)
            result = torch.frombuffer(payload, dtype=page.dtype).reshape(rows, *page.shape[1:])
            if held is not None:
                held.mark_allocated(count)
            if prepaid:
                hold.materialized(count)
        self._metrics["pageReads"] += 1
        self._metrics["bytesRead"] += count
        self._metrics["largestReadBytes"] = max(self._metrics["largestReadBytes"], count)
        return hold.upload_if_owned(result, device, count) if prepaid else self._copy(result, device)

    @_pager_state_guard
    def read_split_page_range(self, first: str, second: str, start: int, end: int, device, *, _cold_pair=None) -> torch.Tensor:
        """Fill one stock time-major range from two immutable cold extents."""
        self.check_cancelled()
        prefix, suffix = self._pages[first], self._pages[second]
        if (suffix.split_predecessor != first or prefix.tensor is not None or suffix.tensor is not None
                or prefix.dtype != suffix.dtype or prefix.shape[1:] != suffix.shape[1:]
                or not 0 <= start < prefix.shape[0] or not 0 < end <= suffix.shape[0]):
            raise ValueError("invalid shared KV logical page seam")
        rows = prefix.shape[0] - start + end
        per = prefix.size // prefix.shape[0]
        if per <= 0 or per * prefix.shape[0] != prefix.size or per * suffix.shape[0] != suffix.size:
            raise ValueError("shared KV page seam has another row extent")
        count = rows * per
        reserve = getattr(self.resource_policy, "reserve_ram", None)
        # Same one-range host promise as the ordinary cold reader, not two
        # materializations followed by a second GPU allocation/concatenate.
        with self._pin_fixed_activity_read(prefix) as left, self._pin_fixed_activity_read(suffix) as right:
            prepaid = False
            if _cold_pair is not None:
                from .cold_kv_pair import _Pair
                if type(_cold_pair) is not _Pair:
                    raise TypeError("invalid cold KV split-read owner")
                prepaid = _cold_pair.claim(self, prefix, start, end, count, suffix=suffix)
            reservation = (reserve(count * 2, "bounded cold activity fragment")
                if not prepaid and callable(reserve) else nullcontext())
            with reservation as held:
                payload = bytearray(count)
                cursor = 0
                stamps = []
                with ExitStack() as files:
                    for page, begin, length in ((prefix, start * per, (prefix.shape[0] - start) * per),
                            (suffix, 0, end * per)):
                        handle = files.enter_context(self._verified_page_file(page, verification_window_bytes=length))
                        stamps.append(activity_file_identity(page.path.lstat()))
                        handle.seek(begin)
                        stop = cursor + length
                        while cursor < stop:
                            self.check_cancelled()
                            got = handle.readinto(memoryview(payload)[cursor:stop])
                            if got is None or not 0 < got <= stop - cursor:
                                raise ValueError("shared KV extent became shorter during read")
                            cursor += got
                # Each descriptor exit may poll an observer. Validate both
                # again after the last such callback, before any device copy.
                for page, binding, stamp in zip((prefix, suffix), (left, right), stamps):
                    if (binding != self._activity_file_binding(page)
                            or stamp != activity_file_identity(page.path.lstat())):
                        raise ValueError("shared KV source changed while closing its logical read")
                result = torch.frombuffer(payload, dtype=prefix.dtype).reshape(rows, *prefix.shape[1:])
                if held is not None: held.mark_allocated(count)
                if prepaid: _cold_pair.materialized(count)
            self._metrics["pageReads"] += 2
            self._metrics["bytesRead"] += count
            self._metrics["largestReadBytes"] = max(self._metrics["largestReadBytes"], count)
            if prepaid and device.type == "mps":
                return _cold_pair.upload_if_owned(result, device, count)
            return self._copy(result, device)

    @_pager_state_guard
    def retain_page(self, identifier: str) -> None:
        """Serialized immutable activity sharing, not a second allocation."""
        self.check_cancelled()
        page = self._pages.get(identifier)
        if (page is None or page.references < 1 or page.unlink_confirmed or page.retiring
                or getattr(page, "retire_unreturned", False)
                or identifier in self._fixed_write_pins):
            raise ValueError("cannot retain a released activity page")
        page.references += 1

    @_pager_state_guard
    def release_page(self, identifier: str) -> None:
        page = self._pages.get(identifier)
        if page is None:
            return
        if identifier in self._migration_pins:
            self._pause("retained activity page cannot retire during its bounded pressure migration")
        if page.references > 1:
            page.references -= 1
            return
        if identifier in self._fixed_write_pins or getattr(self, "_fixed_read_pins", {}).get(identifier):
            self._pause("fixed activity page is pinned by its original reader or writer")
        if page.path is not None and (page.backing is None or page.path != page.backing.receipt.path
                or page.quota_lease is not page.backing.quota):
            raise OSError("activity page cannot retire without its original backing and quota")
        if page.backing is not None:
            self._migration_pins.add(identifier)
            # A release acknowledgement can call back under this RLock. It
            # cannot turn the last reference into a new owner during teardown.
            page.retiring = True
            try:
                self._retire_page_backing(page)
            except BaseException as error:
                error.retirement_owner = self
                raise
            finally:
                page.retiring = False
                self._migration_pins.discard(identifier)
            page.quota_lease = None
        self._pages.pop(identifier)
        if getattr(page, "retire_unreturned", False):
            self._cold_unreturned_pages.pop(identifier, None)
        self._forget_resident(page)
        if page.path is not None:
            self._spill_bytes -= page.size
            self._allocated_spill_bytes -= page.allocated_size
            # Resource free-space samples include existing files. Signed
            # allocation delta therefore credits a released/replaced page,
            # not every rewrite as if it accumulated another permanent file.
            self._writes_since_policy -= page.allocated_size
            self._rebuild_sparse_page_table()

    def _rebuild_sparse_page_table(self) -> None:
        # TensorFold's CUDA arena rehashes its live allocation map after frees
        # (zig/src/cuda/arena.zig, Arena.removed). Our file-per-page arena can
        # do the same without moving a live spill or changing its page ID.
        # Run only on cold retirement; bound temporary metadata, and leave
        # the existing table alone if an optional allocation is refused.
        pages = self._pages
        count = len(pages)
        if not acceleration_enabled() or self._closing or count > 256 or pages.__sizeof__() < max(4096, count * 128):
            return
        try:
            rebuilt = {key: value for key, value in pages.items()}
        except MemoryError:
            return
        if rebuilt.__sizeof__() < pages.__sizeof__():
            self._pages = rebuilt

    @_pager_state_guard
    def _defer_activity_reader(self, reader):
        # The original scope is already inactive. Link its exact holder
        # without retrying the failed close or reissuing its allocation.
        if reader._retirement_pending:
            return
        reader._retirement_pending = True
        reader._retirement_next = self._deferred_activity_readers
        self._deferred_activity_readers = reader

    @_pager_state_guard
    def close(self) -> None:
        # The pager registry does not own a distinct reference to each page.
        # Don't spend a sequence's reference and then mark a shared pager
        # closed. Pending readers/migrations retire through their real owners.
        pending_read = self._deferred_activity_readers
        if (self._closing or self._migration_pins or self._fixed_write_pins or getattr(self, "_fixed_read_pins", None)
                or pending_read is None and any(page.references > 1 for page in self._pages.values())):
            error = RuntimeError("working attention pager still owns shared or in-flight pages")
            error.retirement_owner = self
            raise error
        self._closing = True
        try:
            # A refused descriptor can still own the final page ref after
            # its working Stop was consumed and its sequence was released.
            while (reader := self._deferred_activity_readers) is not None:
                reader.close_activity_files()
                self._deferred_activity_readers = reader._retirement_next
                reader._retirement_next = None
                reader._retirement_pending = False
            if pending_read is not None and any(page.references > 1 for page in self._pages.values()):
                error = RuntimeError("working attention pager still owns shared or in-flight pages")
                error.retirement_owner = self
                raise error
            # The lock is reentrant: the closing fence also prevents a lease
            # callback from acquiring or sharing a page during this loop.
            for identifier in tuple(self._pages):
                self.release_page(identifier)
            self._closed = True
            manager = getattr(self.resource_policy, "device_resources", None)
            retire = getattr(manager, "retire_optional_storage", None)
            if callable(retire):
                retire()
        finally:
            self._closing = False

    def sequence(self, tensor: torch.Tensor, axis: int = -2, *, _fixed_tail=False, _retained_context=True) -> "PagedTensorSequence":
        sequence = PagedTensorSequence(self, tuple(tensor.shape), tensor.dtype, axis, _retained_context=_retained_context)
        if _fixed_tail and _retained_context:
            sequence._fixed_tail = self._supports_fixed_kv_tail()
        try:
            sequence.append(tensor)
        except BaseException as error:
            try: sequence.close()
            except BaseException as cleanup:
                try:
                    error.cleanup_error, error.retirement_owner = cleanup, sequence
                except BaseException: pass
            raise
        return sequence

    @_pager_state_guard
    def append_fixed_kv_pair(self, key, value, next_key, next_value):
        if self.retained_kv_spill_only or self._closed or self._closing:
            return False
        for cursor in (key, value):
            if (type(cursor) is not PagedTensorSequence or getattr(cursor, "_close_pending", False)
                    or not cursor._fixed_tail or not cursor.pages):
                return False
            page = self._pages.get(cursor.pages[-1])
            if page is None or page.capacity is None:
                return False  # The ordinary hot/raw path needs no native eligibility probes.
        if self._allocated_spill_bytes + sum(self._owned_spill_leases.values()) > self.scratch_budget_bytes:
            return False  # Let ordinary admission handle a smaller live allocation.
        if not self._supports_fixed_kv_tail(): return False
        from .fixed_kv_tail import append_kv_pair
        return append_kv_pair(self, key, value, next_key, next_value)

    @_pager_state_guard
    def append_shared_kv_pair(self, key, value, next_key, next_value):
        if self.retained_kv_spill_only or self._closed or self._closing or self.resident_budget_bytes != 0:
            return False
        for cursor, incoming in ((key, next_key), (value, next_value)):
            if type(cursor) is not PagedTensorSequence or getattr(cursor, "_close_pending", False) or not cursor.pages:
                return False
            page = self._pages.get(cursor.pages[-1])
            if page is None or page.path is None or page.references < 2 or page.split_predecessor is not None:
                return False
            if (type(incoming) is not torch.Tensor or cursor.axis >= incoming.ndim or not page.shape
                    or page.shape[0] + incoming.shape[cursor.axis] != self.page_tokens):
                return False  # A partial page needs no selected-placement probe.
        if not self._supports_fixed_kv_tail():
            return False
        from .shared_kv_tail import append_shared_pair
        return append_shared_pair(self, key, value, next_key, next_value)

    def append_hot_kv_pair(self, key, value, next_key, next_value):
        if (self.retained_kv_spill_only or not acceleration_enabled() or self._closed or self._closing or not self._resident_bytes
                or type(self.compute_device) is not torch.device or self.compute_device.type != "cpu"
                or type(next_key) is not torch.Tensor or tuple(next_key.shape) not in ((1, 4, 1, 64), (1, 8, 1, 64))
                or type(key) is not PagedTensorSequence or key.axis != 2 or key._closed or key._close_pending
                or not key.ends or not 16 <= key.length - (key.ends[-2] if len(key.ends) > 1 else 0) < 256):
            return False
        with self._state_lock:
            if self._closed or self._closing:
                return False
            from .hot_kv_append import maybe_append_pair
            return maybe_append_pair(self, key, value, next_key, next_value)

    def _make_preissued_activity(self, shape, dtype, size):
        if self.retained_kv_spill_only:
            raise ValueError("retained KV spill cannot stage a placed suffix")
        identifier = uuid.uuid4().hex
        page = _ActivityPage(identifier, shape, dtype, size, None, retained_context=True)
        page.backing = _ActivitySpill(self.directory / (identifier + ".activity"), identifier)
        return page

    def _reserve_preissued_activity(self, page, expected):
        if self.retained_kv_spill_only:
            raise ValueError("retained KV spill cannot reserve a placed suffix")
        backing = page.backing
        self._pages[page.identifier] = page
        self._owned_spill_leases[backing.key] = 0
        _, promised = self._reserve_page_spill(page.size, "shared KV suffix", ".activity",
            backing=backing, _placed_only=True)
        if promised not in expected:
            raise ValueError("selected KV suffix rounding changed before its write")
        backing.preissued = promised
        self._require_preissued_activity(page)

    def _require_preissued_activity(self, page):
        from .drive_pool import DrivePoolManager, PlacedSpillLease
        from .shared_resource_ledger import SharedQuotaPause
        backing = page.backing
        lease, amount = backing.quota, backing.preissued
        manager = self.resource_policy.device_resources
        if (self._pages.get(page.identifier) is not page or self._owned_spill_leases.get(backing.key) != amount
                or backing.open_attempted or backing.descriptor is not None or backing.finished
                or amount is None or amount < page.size or type(lease) is not PlacedSpillLease
                or backing.native_lease is not lease.quota or backing.receipt.path != lease.path
                or manager is None or manager._drive_pool is not lease.manager or type(lease.manager) is not DrivePoolManager
                or lease.manager.policy is not self.resource_policy or lease.manager.settings != manager.settings):
            raise ValueError("shared KV suffix lost its original unopened selected reservation")
        try:
            lease.manager.require_preissued_extent(lease, amount)
        except SharedQuotaPause as error:
            raise NeuralStateResourcePause(str(error), {**error.status, "recoverable": True}) from error

    def _write_preissued_activity(self, page, source):
        if type(source) is not torch.Tensor or source.device.type != "cpu" or source.dtype != page.dtype or tuple(source.shape) != page.shape:
            raise ValueError("selected KV suffix input changed its admitted geometry")
        self._require_preissued_activity(page)
        try:
            with self.resource_policy.reserve_ram(page.size, "working activity hot page") as held:
                page.tensor = source.detach().to(device="cpu", copy=True).contiguous()
                held.mark_allocated(page.size)
            self._write_spill_page(page, page.backing)
        finally:
            page.tensor = None  # Never registered as resident: do not debit the hot pool.
        self._metrics["largestPageBytes"] = max(self._metrics["largestPageBytes"], page.size)
        self._metrics["peakHostTransferBytes"] = max(self._metrics["peakHostTransferBytes"], page.size)

    @_pager_state_guard
    def save_activation(self, tensor: torch.Tensor) -> "SavedActivityTensor":
        saved = SavedActivityTensor(self, tensor)
        self._metrics["savedActivationBytes"] += tensor.numel() * tensor.element_size()
        return saved

    @contextmanager
    def saved_activation_hooks(self) -> Iterator[None]:
        if getattr(self.resource_policy, "_mini_training_spill_budget", None) is not None:
            from .mini_training_spill import current_mini_training_spill
            mini_spill = current_mini_training_spill(policy=self.resource_policy)
            if mini_spill is not None:
                with mini_spill.saved_hooks():
                    yield
                return
        resident = _ACTIVE_RESIDENT_SAVED_ACTIVATIONS.get()
        if resident is not None:
            with resident.hooks(self):
                yield
            return

        def pack(tensor: torch.Tensor) -> Any:
            # Packed learned synapses remain the core pager's responsibility.
            # A detached small tensor avoids hook reference cycles.
            if not (tensor.is_floating_point() or tensor.is_complex()) or tensor.numel() < 64:
                return tensor.detach()
            return self.save_activation(tensor)

        def unpack(value: Any) -> torch.Tensor:
            return value.restore() if isinstance(value, SavedActivityTensor) else value

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            yield

    @_pager_state_guard
    def note_attention_tile(self, query_tokens: int, key_tokens: int, score_elements: int) -> None:
        self._metrics["largestQueryTileTokens"] = max(self._metrics["largestQueryTileTokens"], int(query_tokens))
        self._metrics["largestKeyTileTokens"] = max(self._metrics["largestKeyTileTokens"], int(key_tokens))
        self._metrics["largestScoreElements"] = max(self._metrics["largestScoreElements"], int(score_elements))

    @_pager_state_guard
    def note_transfer(self, byte_count: int) -> None:
        self._metrics["bytesTransferred"] += int(byte_count)

    @_pager_state_guard
    def note_prefill(self, tokens: int) -> None:
        self._metrics["largestPrefillBlockTokens"] = max(
            self._metrics["largestPrefillBlockTokens"], int(tokens)
        )
        self._metrics["processedPrefillTokens"] += int(tokens)


class PagedTensorSequence:
    """Append-only exact tensor pages along one sequence axis."""

    def __init__(
        self, pager: WorkingAttentionPager, shape: Tuple[int, ...], dtype: torch.dtype, axis: int = -2, *, _retained_context=True,
    ):
        if type(_retained_context) is not bool:
            raise ValueError("paged activity needs its boolean retained-context lineage")
        self.pager = pager
        self._retained_context = _retained_context
        self.axis = int(axis) % len(shape)
        self._shape = list(int(value) for value in shape)
        self._shape[self.axis] = 0
        self.dtype = dtype
        self.pages: List[str] = []
        self.ends: List[int] = []
        self._closed = False
        self._close_active = self._close_pending = False
        self._page_tokens: Optional[int] = None
        self._fixed_tail = self._fixed_writer = False
        self._has_split_layout = False

    @property
    def shape(self) -> Tuple[int, ...]:
        if getattr(self, "_close_pending", False):
            raise self._close_retirement_error()
        return tuple(self._shape)

    @property
    def length(self) -> int:
        if getattr(self, "_close_pending", False):
            raise self._close_retirement_error()
        return self._shape[self.axis]

    def _close_retirement_error(self):
        error = RuntimeError("activity sequence awaits its exact page retirement")
        error.retirement_owner = self
        return error

    def _require_page_coordinates(self):
        if getattr(self, "_tail_retirement_pending", False):
            raise self._tail_retirement_error()
        if getattr(self, "_close_pending", False):
            raise self._close_retirement_error()
        if self._closed:
            raise RuntimeError("cannot use pages of a released activity sequence")

    def _tail_retirement_error(self):
        error = RuntimeError("activity sequence awaits its exact tail retirement")
        error.retirement_owner = self
        return error

    def _release_unpublished_pages(self):
        pending = getattr(self, "_unretired_staged", None)
        if not pending: return
        released = 0
        try:
            for identifier in pending:
                self.pager.release_page(identifier)
                released += 1
        finally:
            if released: del pending[:released]

    def _discard_unpublished(self, staged, prior_error):
        self._unretired_staged = staged
        try: self._release_unpublished_pages()
        except BaseException as cleanup:
            # Keep the first actual failure/Stop and the exact suffix of
            # unpublished pages whose retirement was not acknowledged.
            try:
                prior_error.cleanup_error = cleanup
                prior_error.retirement_owner = self
            except BaseException: pass

    @contextmanager
    def _borrow_split_coordinates(self):
        with self.pager._state_lock:
            self._split_readers = getattr(self, "_split_readers", 0) + 1
        try:
            yield
        finally:
            with self.pager._state_lock:
                self._split_readers -= 1

    @_pager_state_guard
    def _compact_owned_split_tail(self, append_bytes):
        """Replace an idle two-file logical page by one already affordable hot page."""
        from .operation_auto_registry import PRIVATE_OPERATION
        from .paged_read_session import _ACTIVITY_READ

        pager = self.pager
        if (type(self) is not PagedTensorSequence or type(pager) is not WorkingAttentionPager
                or len(self.pages) != 2 or len(self.ends) != 2 or not self._has_split_layout
                or self._closed or self._close_pending or self._fixed_writer
                or getattr(self, "_split_readers", 0) or getattr(self, "_unretired_staged", None)
                or pager._closed or pager._closing or pager._deferred_activity_readers is not None
                or _ACTIVITY_READ.get() is not None or _ACTIVE_HOT_TAIL.get() is not None or PRIVATE_OPERATION.get()
                or current_regional_target(pager.resource_policy) is not None
                or pager.compute_device.type != "cpu" or not pager._supports_fixed_kv_tail()):
            return False
        old_ids = list(self.pages)
        old_ends = tuple(self.ends)
        pages = tuple(pager._pages.get(identifier) for identifier in old_ids)
        prefix, suffix = pages
        policy = pager.resource_policy
        if (any(page is None or page.tensor is not None or page.references != 1 or page.retiring
                or page.retire_unreturned or page.unlink_confirmed or page.path is None
                or page.path.parent != pager.directory or page.backing is None
                or page.backing.placed_open is not None or not page.backing.finished
                or page.backing.native_lease is None or page.backing.native_lease.ledger is not policy._shared_ledger_instance
                or page.identifier in pager._migration_pins or page.identifier in pager._fixed_write_pins
                or pager._fixed_read_pins.get(page.identifier) for page in pages)
                or suffix.split_predecessor != prefix.identifier or prefix.split_predecessor is not None
                or old_ends != (prefix.shape[0], prefix.shape[0] + suffix.shape[0])
                or self.length != old_ends[-1]):
            return False
        size = prefix.size + suffix.size
        if (size * 4 > pager.device_tile_budget_bytes
                or pager._resident_bytes + size + append_bytes > pager.resident_budget_bytes
                or pager._resource_status(6 * size).get("memoryPressure")):
            return False
        # TensorFold Pool.share: prepare a new owned copy first, switch the
        # logical cursor under the same owner, then retire the old allocations.
        # Neither file ever provides replacement credit for the new RAM page.
        cpu = torch.device("cpu")
        planned_ends = [old_ends[-1]]
        staged = []
        ownership = tuple((page.backing, page.backing.receipt, page.quota_lease, page.backing.native_lease)
            for page in pages)
        self._fixed_writer = True
        try:
            try:
                with ExitStack() as pins:
                    bindings = tuple(pins.enter_context(pager._pin_fixed_activity_read(page)) for page in pages)
                    stamps = tuple(activity_file_identity(page.path.lstat()) for page in pages)
                    with policy.reserve_ram(size, "retained KV compact copy", _optional_coalesced=True) as hold:
                        value = pager.read_split_page_range(*old_ids, 0, suffix.shape[0], cpu)
                        hold.mark_allocated(size)
                        if (pager.resource_policy is not policy or pager._retained_context_pools
                                or pager._resident_bytes + size + append_bytes > pager.resident_budget_bytes
                                or pager._resource_status(size).get("memoryPressure")):
                            return False
                        staged.append(pager.save_page(value, retained_context=True, replaces=old_ids[0]))
                    pager.check_cancelled()
                    if (pager.resource_policy is not policy or self.pages != old_ids or tuple(self.ends) != old_ends
                            or getattr(self, "_split_readers", 0) or self.length != old_ends[-1]
                            or pager._retained_context_pools or pager._resident_bytes + append_bytes > pager.resident_budget_bytes
                            or any(page.references != 1 or pager._activity_file_binding(page) != binding
                                or page.backing is not owners[0] or page.backing.receipt is not owners[1]
                                or page.quota_lease is not owners[2] or page.backing.native_lease is not owners[3]
                                or activity_file_identity(page.path.lstat()) != stamp
                                for page, binding, stamp, owners in zip(pages, bindings, stamps, ownership))
                            or pager._pages[staged[0]].tensor is None):
                        raise ValueError("compact KV lost its original quiescent source")
            except BaseException as error:
                if staged: self._discard_unpublished(staged, error)
                if isinstance(error, NeuralStateResourcePause) and getattr(error, "retirement_owner", None) is None:
                    return False
                raise
            self.pages, self.ends, self._has_split_layout = staged, planned_ends, False
            self._unretired_staged = old_ids
            try: self._release_unpublished_pages()
            except BaseException as error:
                # Readers still see the same complete logical state. The
                # sequence owns retry of any unacknowledged replaced file.
                error.retirement_owner = self
                raise
            return True
        finally:
            self._fixed_writer = False

    def fork(self) -> "PagedTensorSequence":
        """Independent append cursor over the same immutable retained pages.

        Tail coalescing writes a NEW page. Refcounts keep the original tail
        alive while another cache needs it; no live sequence is edited.
        """
        if getattr(self, "_has_split_layout", False):
            with self._borrow_split_coordinates():
                return self._fork_pages()
        return self._fork_pages()

    def _fork_pages(self) -> "PagedTensorSequence":
        if self._closed:
            raise RuntimeError("cannot fork a released activity sequence")
        if getattr(self, "_fixed_writer", False): raise self._tail_retirement_error()
        self._require_page_coordinates()
        reserve = getattr(self.pager.resource_policy, "reserve_ram", None)
        size = 512 + len(self.pages) * 64
        result = object.__new__(PagedTensorSequence)
        result.pager, result.axis, result.dtype = self.pager, self.axis, self.dtype
        result._retained_context = self._retained_context
        result._shape, result.pages, result.ends = [], [], []
        result._closed, result._page_tokens, result._fork_meta_lease = False, self._page_tokens, None
        result._close_active = result._close_pending = False
        result._fixed_tail, result._fixed_writer = getattr(self, "_fixed_tail", False), False
        result._has_split_layout = getattr(self, "_has_split_layout", False)
        try:
            lease = reserve(size, "copy-on-write KV sequence metadata") if callable(reserve) else None
            result._fork_meta_lease = lease
            self._require_page_coordinates()
            result._shape = list(self._shape)
            for identifier in self.pages:
                # Reserve the ownership slot before retain can increment a
                # reference. A refusal before retain owns no parent reference.
                result.pages.append(identifier)
                try: self.pager.retain_page(identifier)
                except BaseException:
                    result.pages.pop()
                    raise
            self._require_page_coordinates()
            result.ends = list(self.ends)
            if lease is not None: lease.mark_allocated(size)
            self._require_page_coordinates()
            return result
        except BaseException as error:
            try: result.close()
            except BaseException as cleanup:
                try:
                    error.cleanup_error, error.retirement_owner = cleanup, result
                except BaseException: pass
            raise

    def append(self, tensor: torch.Tensor) -> None:
        if self._closed:
            raise RuntimeError("cannot append a released activity sequence")
        self._require_page_coordinates()
        if getattr(self, "_unretired_staged", None) or getattr(self, "_fixed_writer", False):
            raise self._tail_retirement_error()
        if tensor.dtype != self.dtype or tensor.ndim != len(self._shape) or any(
            int(size) != self._shape[index]
            for index, size in enumerate(tensor.shape) if index != self.axis
        ):
            raise ValueError("activity sequence shape or dtype changed")
        per_token = math.prod(
            int(size) for index, size in enumerate(tensor.shape) if index != self.axis
        ) * tensor.element_size()
        if (getattr(self, "_has_split_layout", False) and tensor.shape[self.axis]
                and self.pager.resident_budget_bytes and acceleration_enabled()):
            self._compact_owned_split_tail(int(tensor.shape[self.axis]) * per_token)
        page_tokens = min(
            self.pager.page_tokens,
            max(1, self.pager.device_tile_budget_bytes // max(1, 4 * per_token)),
        )
        self._page_tokens = page_tokens
        start = 0
        staged, ends, old_identifier = [], [], None
        length = self.length
        try:
            if (self.pages and tensor.shape[self.axis]
                    and not (getattr(self, "_has_split_layout", False) and self._split_predecessor(len(self.pages) - 1))):
                previous_start = 0 if len(self.ends) == 1 else self.ends[-2]
                previous_tokens = self.ends[-1] - previous_start
                if previous_tokens < page_tokens:
                    count = min(page_tokens - previous_tokens, int(tensor.shape[self.axis]))
                    size = (previous_tokens + count) * per_token
                    self.pager.admit_compute(size * 4, "bounded KV/activity tail coalescing", device=torch.device("cpu"))
                    old_identifier = self.pages[-1]
                    # One bounded canonical buffer, even if the tail lives on
                    # a different GPU. Keep the original until full admission.
                    scratch = _open_hot_append_scratch(self.pager, self, tensor, old_identifier, size, previous_tokens)
                    if scratch is None:
                        scratch = _saved_activity_scratch(self.pager, size * 3, "transactional KV tail buffer")
                    with scratch as prepaid:
                        old = self.pager.read_page(old_identifier)
                        incoming = self.pager._copy(tensor.narrow(self.axis, 0, count).movedim(self.axis, 0), torch.device("cpu"))
                        merged = torch.cat((old, incoming), dim=0)
                        with (prepaid.publish(merged) if prepaid is not None else nullcontext()):
                            if getattr(self, "_fixed_tail", False):
                                row_bytes = self.pager._fixed_tail_row_bytes(merged, page_tokens)
                                staged.append(self.pager.save_page(merged, retained_context=self._retained_context, replaces=old_identifier,
                                    _fixed_tail_row_bytes=row_bytes))
                            else:
                                staged.append(self.pager.save_page(merged, retained_context=self._retained_context, replaces=old_identifier))
                    length += count; ends.append(length); start = count
            for start in range(start, tensor.shape[self.axis], page_tokens):
                count = min(page_tokens, tensor.shape[self.axis] - start)
                if getattr(self, "_fixed_tail", False):
                    chunk = tensor.narrow(self.axis, start, count).movedim(self.axis, 0)
                    identifier = self.pager.save_page(chunk, retained_context=self._retained_context,
                        _fixed_tail_row_bytes=self.pager._fixed_tail_row_bytes(chunk, page_tokens))
                else:
                    identifier = self.pager.save_page(tensor.narrow(self.axis, start, count).movedim(self.axis, 0),
                                                      retained_context=self._retained_context)
                staged.append(identifier); length += int(count); ends.append(length)
            self.pager.check_cancelled()
            self._require_page_coordinates()
        except BaseException as error:
            if staged: self._discard_unpublished(staged, error)
            raise
        # Retire the old tail only after all new pages survived cancellation.
        # A refused unlink can roll back, but after the disk file is gone a
        # lost quota ACK leaves no readable old tail to roll back to.
        if old_identifier is not None:
            try:
                self.pager.release_page(old_identifier)
            except BaseException as error:
                old = self.pager._pages.get(old_identifier)
                if old is None or old.unlink_confirmed:
                    # Preserve both actual sides until the owning sequence
                    # can close them. Do not claim a rollback or advance the
                    # cursor behind a failed append's caller.
                    self._unretired_staged = staged
                    self._tail_retirement_pending = True
                    try: error.retirement_owner = self
                    except BaseException: pass
                else:
                    self._discard_unpublished(staged, error)
                raise
            self.pages[-1:], self.ends[-1:] = staged, ends
        else:
            self.pages.extend(staged); self.ends.extend(ends)
        self._shape[self.axis] = length

    def _split_predecessor(self, index):
        if index < 1: return False
        page = self.pager._pages.get(self.pages[index])
        return page is not None and page.split_predecessor == self.pages[index - 1]

    def _logical_page_groups(self):
        """Yield ordinary page spans even for an immutable two-file page."""
        if getattr(self, "_has_split_layout", False):
            with self._borrow_split_coordinates():
                yield from self._page_group_spans()
            return
        yield from self._page_group_spans()

    def _page_group_spans(self):
        self._require_page_coordinates()
        index, start = 0, 0
        while index < len(self.pages):
            split = index + 1 < len(self.pages) and self._split_predecessor(index + 1)
            last = index + int(split)
            end = self.ends[last]
            yield start, end, None if split else self.pages[index]
            self._require_page_coordinates()
            index, start = last + 1, end

    def read(self, start: int, end: int, device: torch.device, *, _cold_pair=None, _split_owner=None) -> torch.Tensor:
        grouped = getattr(self, "_has_split_layout", False)
        if grouped and _split_owner is not _SPLIT_COORDINATES_OWNED:
            with self._borrow_split_coordinates():
                return PagedTensorSequence.read(self, start, end, device, _cold_pair=_cold_pair,
                    _split_owner=_SPLIT_COORDINATES_OWNED)
        self._require_page_coordinates()
        if start < 0 or end <= start or end > self.length:
            raise ValueError("activity page read range is invalid")
        pieces: List[torch.Tensor] = []
        index = bisect.bisect_right(self.ends, int(start))
        position = int(start)
        while position < end:
            page_start = 0 if index == 0 else self.ends[index - 1]
            stop = min(end, self.ends[index])
            if (grouped and stop < end and index + 1 < len(self.pages)
                    and self._split_predecessor(index + 1)):
                seam = self.ends[index]
                stop = min(end, self.ends[index + 1])
                if _cold_pair is not None and _cold_pair.split_fragments and _cold_pair.before_fragment():
                    tensor = self.pager.read_split_page_range(self.pages[index], self.pages[index + 1],
                        position - page_start, stop - seam, device, _cold_pair=_cold_pair)
                else:
                    if _cold_pair is not None:
                        _cold_pair.stop_using()
                    tensor = self.pager.read_split_page_range(self.pages[index], self.pages[index + 1],
                        position - page_start, stop - seam, device)
                index += 1
            else:
                if _cold_pair is None or (_cold_pair.fragment_sources is not None and not _cold_pair.before_fragment()):
                    tensor = self.pager.read_page_range(self.pages[index], position - page_start, stop - page_start, device=device)
                else:
                    tensor = self.pager.read_page_range(self.pages[index], position - page_start, stop - page_start,
                        device=device, _cold_pair=_cold_pair)
            self._require_page_coordinates()
            pieces.append(tensor.movedim(0, self.axis))
            position = stop
            index += 1
        values = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=self.axis)
        # Each fragment is already on the requested target. Never concatenate
        # mixed-owner pages first or stage the complete context on host.
        return values

    def close(self) -> None:
        attempt = object()
        retiring = False
        try:
            with self.pager._state_lock:
                if self._closed:
                    return
                if getattr(self, "_close_active", False):
                    raise self._close_retirement_error()
                if getattr(self, "_fixed_writer", False):
                    raise self._tail_retirement_error()
                retiring = getattr(self, "_close_pending", False)
                self._close_active = attempt
                self._close_pending = True
            tail_retirement_pending = getattr(self, "_tail_retirement_pending", False)
            if not tail_retirement_pending:
                # A refusal here never starts retirement of committed pages.
                self._release_unpublished_pages()
            retiring = True
            released = 0
            try:
                for identifier in self.pages:
                    self.pager.release_page(identifier)
                    released += 1
            finally:
                # Keep only the exact unreleased suffix for retry. Its
                # offsets no longer start at zero and must not be consumed.
                if released:
                    del self.pages[:released]
                    del self.ends[:released]
            if tail_retirement_pending:
                self._release_unpublished_pages()
            lease = getattr(self, "_fork_meta_lease", None)
            if lease is not None:
                lease.release()
                self._fork_meta_lease = None
            self._closed = True
        finally:
            with self.pager._state_lock:
                if getattr(self, "_close_active", False) is attempt:
                    self._close_pending = retiring and not self._closed
                    self._close_active = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _open_hot_append_scratch(pager, cursor, incoming, identifier, size, previous_tokens):
    # Count the current tail, not the full history. Keep the ordinary path at
    # the earliest tails and beyond the qualified 256-token output page.
    if (not 16 <= previous_tokens < 256 or type(pager) is not WorkingAttentionPager
            or pager.retained_kv_spill_only or not acceleration_enabled()
            or type(pager.compute_device) is not torch.device or pager.compute_device.type != "cpu"):
        return None
    from .hot_kv_append import maybe_scratch
    return maybe_scratch(pager, cursor, incoming, identifier, size, previous_tokens)


@contextmanager
def _saved_activity_scratch(
    pager: WorkingAttentionPager, size: int, operation: str
) -> Iterator[None]:
    """Hold one bounded transfer, not the complete restored CPU activation."""
    pager.admit_compute(size, operation, device=torch.device("cpu"))
    reserve = getattr(pager.resource_policy, "reserve_ram", None)
    if callable(reserve):
        with reserve(size, operation):
            yield
    else:
        yield


class _SavedActivityImage:
    """An immutable private image kept alive by its exported tensor storage.

    It deliberately is not a normal pager page: pager.close() may retire the
    saved graph while a tensor/view from an unpack operation is still alive.
    The spill reservation is released only after the actual file is removed.
    """

    def __init__(
        self,
        pager: WorkingAttentionPager,
        path: Path,
        size: int,
        digest: str,
        lease: Any,
    ):
        self.pager = pager
        self.path = path
        self.size = int(size)
        self.digest = digest
        self.lease = lease
        self.verified_stat: Optional[Tuple[int, int, int, int]] = None
        self._closed = False

    def verify(self) -> None:
        self.pager.check_cancelled()
        stat = self.path.stat()
        signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if stat.st_size != self.size:
            raise ValueError("saved activation image checksum or size mismatch")
        if signature == self.verified_stat:
            return
        digest = hashlib.sha256()
        block_bytes = max(1, min(256 * 1024, self.pager.device_tile_budget_bytes // 8))
        with _saved_activity_scratch(self.pager, block_bytes * 2, "saved activation image verification"):
            with self.path.open("rb", buffering=0) as handle:
                while True:
                    self.pager.check_cancelled()
                    payload = handle.read(block_bytes)
                    if not payload:
                        break
                    digest.update(payload)
                    self.pager._metrics["bytesRead"] += len(payload)
                    self.pager._metrics["largestReadBytes"] = max(
                        self.pager._metrics["largestReadBytes"], len(payload)
                    )
        if digest.hexdigest() != self.digest:
            raise ValueError("saved activation image checksum or size mismatch")
        self.verified_stat = signature

    def close(self) -> None:
        if self._closed:
            return
        # Mappings own this object. Its final close therefore happens after
        # their OS mappings close, including on Windows where open mappings
        # can prevent unlink. Never credit quota merely for dropping a tensor.
        self.path.unlink(missing_ok=True)
        self.lease.release()
        self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            # A failed removal remains charged by the independent spill lease;
            # resource telemetry must not describe those bytes as free.
            self.pager._metrics["savedActivationImageCleanupFailures"] = (
                self.pager._metrics.get("savedActivationImageCleanupFailures", 0) + 1
            )


class _SavedActivityMapping(mmap.mmap):
    """Writable-private CPU storage: mutations never rewrite the saved image."""

    def __new__(cls, descriptor: int, size: int, owner: _SavedActivityImage):
        result = super().__new__(cls, descriptor, size, access=mmap.ACCESS_COPY)
        result._image_owner = owner
        return result

    def __init__(self, descriptor: int, size: int, owner: _SavedActivityImage):
        # mmap construction takes place in __new__; keep extra owner arguments
        # away from the platform mmap constructor.
        pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            # Tensor storage owns the buffer until its last view is released.
            # An explicit caller-owned exported buffer is not forcibly closed.
            pass
        finally:
            self._image_owner = None


class SavedActivityTensor:
    """Lossless bounded saved pages with file-backed CPU restoration.

    A restored CPU tensor owns a private virtual mapping, not a complete new
    anonymous allocation. Ordinary downstream tensor operators can still
    require full outputs/gradients or fault resident pages; their admissions
    remain the calling operator's responsibility. Accelerator restoration
    retains an explicit complete-device-tensor minimum.
    """

    def __init__(self, pager: WorkingAttentionPager, tensor: torch.Tensor):
        self.pager = pager
        self.shape = tuple(tensor.shape)
        self.dtype = tensor.dtype
        self.device = tensor.device
        self.numel = tensor.numel()
        self.element_size = tensor.element_size()
        self.pages: List[str] = []
        self._restore_image: Optional[_SavedActivityImage] = None
        self._closed = False
        # A noncontiguous reshape can allocate a complete accelerator copy.
        # Recursively slice in logical row-major order *before* flattening.
        max_elements = max(1, pager.device_tile_budget_bytes // (4 * tensor.element_size()))

        def flat_chunk(value: torch.Tensor) -> torch.Tensor:
            result = value.contiguous().reshape(-1)
            # PyTorch regards a singleton dimension as contiguous even when
            # its stride is not one. A raw dtype-byte view still requires unit
            # stride; normalize only this already bounded chunk.
            if result.numel() and result.stride(0) != 1:
                result = result.clone(memory_format=torch.contiguous_format)
            return result

        def bounded_chunks(value: torch.Tensor) -> Iterator[torch.Tensor]:
            if value.numel() <= max_elements:
                yield flat_chunk(value)
                return
            per_row = math.prod(value.shape[1:])
            if per_row <= max_elements:
                rows = max(1, max_elements // max(1, per_row))
                for start in range(0, value.shape[0], rows):
                    yield flat_chunk(value[start:start + rows])
            else:
                for index in range(value.shape[0]):
                    yield from bounded_chunks(value[index])

        try:
            for chunk in bounded_chunks(tensor):
                self.pages.append(pager.save_page(chunk))
        except BaseException:
            self.close()
            raise

    def fork(self) -> "SavedActivityTensor":
        """Share immutable activation pages; workspace containers stay private."""
        if self._closed:
            raise RuntimeError("cannot fork released saved activity")
        reserve = getattr(self.pager.resource_policy, "reserve_ram", None)
        size = 512 + len(self.pages) * 32
        result = object.__new__(SavedActivityTensor)
        result.pager, result.shape, result.dtype = self.pager, self.shape, self.dtype
        result.device, result.numel, result.element_size = self.device, self.numel, self.element_size
        result.pages, result._restore_image, result._closed = [], None, False
        result._fork_meta_lease = None
        try:
            lease = reserve(size, "copy-on-write workspace activity metadata") if callable(reserve) else None
            result._fork_meta_lease = lease
            result._restore_image = self._restore_image
            for identifier in self.pages:
                result.pages.append(identifier)
                try: self.pager.retain_page(identifier)
                except BaseException:
                    result.pages.pop()
                    raise
            if lease is not None: lease.mark_allocated(size)
            return result
        except BaseException as error:
            try: result.close()
            except BaseException as cleanup:
                try:
                    error.cleanup_error, error.retirement_owner = cleanup, result
                except BaseException: pass
            raise

    def _cpu_image(self) -> _SavedActivityImage:
        if self._restore_image is not None:
            self._restore_image.verify()
            return self._restore_image
        size = self.numel * self.element_size
        lease = self.pager.reserve_owned_spill(size, "saved activation CPU image")
        path = lease.path or self.pager.directory / (uuid.uuid4().hex + ".saved-activation")
        digest = hashlib.sha256()
        written = 0
        try:
            lease.bind_path(path)
            if path.parent == self.pager.directory:
                self.pager.directory.mkdir(parents=True, exist_ok=True)
            descriptor = lease.open()
            with os.fdopen(descriptor, "wb", buffering=0) as handle:
                for identifier in self.pages:
                    self.pager.check_cancelled()
                    page_metadata = self.pager._pages[identifier]
                    with _saved_activity_scratch(
                        self.pager, page_metadata.size * 4, "bounded saved activation CPU image transfer"
                    ):
                        page = self.pager.read_page(identifier).reshape(-1)
                        payload = memoryview(page.view(torch.uint8).numpy())
                        if written + payload.nbytes > size:
                            raise ValueError("saved activation pages exceed the exact tensor size")
                        count = handle.write(payload)
                        if count != payload.nbytes:
                            raise OSError("saved activation image had a short bounded write")
                        digest.update(payload)
                        written += count
                        self.pager._metrics["largestReadBytes"] = max(
                            self.pager._metrics["largestReadBytes"], count
                        )
                        del payload, page
                if written != size:
                    raise ValueError("saved activation pages do not cover the exact tensor size")
                handle.flush()
            stat = path.stat()
            blocks = getattr(stat, "st_blocks", None)
            allocated = (
                max(size, int(blocks) * 512)
                if blocks is not None
                else math.ceil(size / self.pager._allocation_unit) * self.pager._allocation_unit
            )
            lease.commit(actual_allocated_bytes=allocated, path=path)
            image = _SavedActivityImage(self.pager, path, size, digest.hexdigest(), lease)
            image.verified_stat = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            self._restore_image = image
            self.pager._metrics["savedActivationImageBytesWritten"] = (
                self.pager._metrics.get("savedActivationImageBytesWritten", 0) + size
            )
            return image
        except BaseException:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                self.pager._metrics["savedActivationImageCleanupFailures"] = (
                    self.pager._metrics.get("savedActivationImageCleanupFailures", 0) + 1
                )
            finally:
                # A bound spill lease adopts an existing failed-cleanup file,
                # rather than crediting its bytes as though unlink succeeded.
                lease.release()
            raise

    def restore(self, device: Optional[torch.device] = None) -> torch.Tensor:
        self.pager.check_cancelled()
        if self._closed:
            raise RuntimeError("cannot restore a released saved activation")
        target = torch.device(self.device if device is None else device)
        size = self.numel * self.element_size
        manager = getattr(self.pager.resource_policy, "device_resources", None)
        # An exact zero scratch grant is also a real no-spill policy when
        # there is no separate device resource manager (for example CPU Mini).
        ram_only = ((target.type == "cpu" and (self.pager.scratch_budget_bytes == 0 or self.pager.retained_kv_spill_only))
                    or (manager is not None and manager.settings.get("allowStorageSpill") is False))
        if target.type == "cpu" and not ram_only:
            if self.numel == 0:
                return torch.empty(self.shape, dtype=self.dtype, device=target)
            image = self._cpu_image()
            with image.path.open("rb") as handle:
                mapping = _SavedActivityMapping(handle.fileno(), size, image)
            # torch.frombuffer retains the actual mapping object through its
            # storage deleter, so all derived views also retain file ownership.
            # A byte storage view also preserves dtypes for which frombuffer's
            # scalar dispatch is unavailable (for example newer float8 types).
            result = torch.frombuffer(mapping, dtype=torch.uint8, count=size).view(self.dtype)
            self.pager._metrics["cpuSavedActivationMappingCount"] = (
                self.pager._metrics.get("cpuSavedActivationMappingCount", 0) + 1
            )
            return result.reshape(self.shape)
        self.pager.admit_compute(size, "saved activation complete resident tensor minimum", device=target)
        reserve = getattr(self.pager.resource_policy, "reserve_ram", None)
        reservation = reserve(size, "saved activation RAM-only restoration") if ram_only and callable(reserve) else nullcontext()
        with reservation as held:
            result = torch.empty(self.numel, dtype=self.dtype, device=target)
            offset = 0
            for identifier in self.pages:
                metadata = self.pager._pages[identifier]
                with _saved_activity_scratch(self.pager, metadata.size * 4, "bounded saved activation resident transfer"):
                    page = self.pager.read_page(identifier).reshape(-1)
                    if offset + page.numel() > self.numel:
                        raise ValueError("saved activation pages exceed the exact tensor size")
                    result[offset:offset + page.numel()].copy_(page.to(device=target))
                    if page.device != target:
                        self.pager.note_transfer(page.numel() * page.element_size())
                    offset += page.numel()
            if offset != self.numel:
                raise ValueError("saved activation pages do not cover the exact tensor size")
            if held is not None:
                held.mark_allocated(size)
            return result.reshape(self.shape)

    def close(self) -> None:
        if self._closed:
            return
        released = 0
        try:
            for identifier in self.pages:
                self.pager.release_page(identifier)
                released += 1
        finally:
            if released:
                del self.pages[:released]
        # Returned tensor storage, not this saved hook or pager, decides the
        # immutable image lifetime. Dropping this reference does not unmap it.
        self._restore_image = None
        lease = getattr(self, "_fork_meta_lease", None)
        if lease is not None:
            lease.release()
            self._fork_meta_lease = None
        self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def freeze_runtime_tensor(tensor: torch.Tensor) -> Union[torch.Tensor, SavedActivityTensor]:
    pager = current_working_attention_pager()
    return tensor if pager is None else pager.save_activation(tensor)


def materialize_runtime_tensor(value: Any, device: torch.device) -> torch.Tensor:
    return value.restore(device) if isinstance(value, SavedActivityTensor) else value.to(device=device)


TensorSource = Union[torch.Tensor, PagedTensorSequence]


def _read(source: TensorSource, start: int, end: int, device: torch.device) -> torch.Tensor:
    return source.read(start, end, device) if isinstance(source, PagedTensorSequence) else source[..., start:end, :]


_COLD_PAIR_METHODS = tuple((owner, name, fn, body, code, id(code), body_code, id(body_code))
    for owner, name in ((sys.modules[__name__], "_read"), (PagedTensorSequence, "read"),
        (WorkingAttentionPager, "read_page_range"), (WorkingAttentionPager, "_read_fixed_activity_page"))
    for fn in (getattr(owner, name),) for body in (getattr(fn, "__wrapped__", fn),)
    for code in (fn.__code__,) for body_code in (body.__code__,))
_COLD_PAIR_SPLIT_METHODS = tuple((owner, name, fn, body, code, id(code), body_code, id(body_code))
    for owner, name in ((PagedTensorSequence, "_split_predecessor"), (PagedTensorSequence, "_borrow_split_coordinates"),
        (WorkingAttentionPager, "read_split_page_range"))
    for fn in (getattr(owner, name),) for body in (getattr(fn, "__wrapped__", fn),)
    for code in (fn.__code__,) for body_code in (body.__code__,))
_COLD_PAIR_COPY = tuple((WorkingAttentionPager, "_copy", fn, fn, code, id(code), code, id(code))
    for fn in (WorkingAttentionPager._copy,) for code in (fn.__code__,))
_COLD_PAIR_HOST_READERS = tuple((WorkingAttentionPager, name, fn, body, id(fn.__code__), id(body.__code__))
    for name in ("_verified_page_file", "_activity_file_binding", "_read_activity_bytes",
                 "_read_compact_mps_fragment", "check_cancelled")
    for fn in (getattr(WorkingAttentionPager, name),) for body in (getattr(fn, "__wrapped__", fn),))
_HOT_PAIR_APPEND = (PagedTensorSequence.append, PagedTensorSequence.append.__code__)
_HOT_TAIL_METHODS = tuple((name, fn, body, code, id(code), body_code, id(body_code))
    for name in ("admit_compute", "save_page", "_save_host_page", "_copy", "read_page",
        "check_cancelled", "_resource_status", "_evict_to", "_replacement_credit")
    for fn in (getattr(WorkingAttentionPager, name),) for body in (getattr(fn, "__wrapped__", fn),)
    for code in (fn.__code__,) for body_code in (body.__code__,))


def _tile_shape(
    query: torch.Tensor, q_tokens: int, k_tokens: int, training: bool, pager: Optional[WorkingAttentionPager]
) -> Tuple[int, int]:
    q, k = max(1, int(q_tokens)), max(1, int(k_tokens))
    if pager is not None:
        while attention_tile_bytes(
            query.shape[0], query.shape[1], query.shape[-1], q, k, query.element_size(), training=training
        ) > pager.device_tile_budget_bytes:
            if q == k == 1:
                pager._pause("one exact attention cell exceeds live tile headroom")
            if q >= k and q > 1:
                q = max(1, q // 2)
            else:
                k = max(1, k // 2)
    return q, k


def _dropout_mask(
    shape: Tuple[int, ...], device: torch.device, seed: int, q_start: int, k_start: int, p: float, dtype: torch.dtype
) -> Union[float, torch.Tensor]:
    if p == 0.0:
        return 1.0
    generator = torch.Generator(device=device)
    generator.manual_seed((int(seed) + 1000003 * q_start + 1000033 * k_start) % (2 ** 63 - 1))
    return (torch.rand(shape, generator=generator, device=device) >= p).to(dtype) / (1.0 - p)


_ORIGINAL_DROPOUT_MASK, _ORIGINAL_DROPOUT_MASK_CODE = _dropout_mask, _dropout_mask.__code__


@contextmanager
def _attention_page_read_window(pager, key, value, key_tokens):
    # Measurements qualify heavily fragmented pages: smaller gains can lose
    # to descriptor/ownership bookkeeping. All-hot/page-sized reads incur no
    # metadata RAM reservation, and no path introduces a data cache.
    reusable = acceleration_enabled() and pager is not None and any(type(source) is PagedTensorSequence
        and source.pager is pager and int(source._page_tokens or 0) >= 8 * key_tokens for source in (key, value))
    if reusable and pager._deferred_activity_readers is None:
        with ReadSession((), activity_pagers=(pager,)):
            yield
    else:
        yield


def _forward_page_reads(function):
    @functools.wraps(function)
    def wrapped(query, key, value, offset, query_tokens, key_tokens, dropout, seed, pager, causal=True, *, training_tiles=False):
        with _attention_page_read_window(pager, key, value, key_tokens):
            return function(query, key, value, offset, query_tokens, key_tokens, dropout, seed, pager, causal,
                            training_tiles=training_tiles)
    return wrapped


def _backward_page_reads(function):
    @functools.wraps(function)
    def wrapped(ctx, grad_output):
        if ctx.sources is None:
            return function(ctx, grad_output)
        with _attention_page_read_window(ctx.settings[4], ctx.sources[1], ctx.sources[2], ctx.settings[2]):
            return function(ctx, grad_output)
    return wrapped


_DEFAULT_MASKED_FILL = torch.Tensor.masked_fill_
_MASK_ARANGE, _MASK_FLOAT, _MASK_TENSOR = torch.arange, float, torch.Tensor
_MASK_CALLBACK_QUERY, _MASK_CALLBACK_CODE = python_callbacks_clear, python_callbacks_clear.__code__
_MASK_TENSOR_FIELDS = tuple((name, getattr(torch.Tensor, name))
    for name in ("__getitem__", "__gt__", "device"))
try:
    _MASK_DISPATCH_KEYS = torch._C._dispatch_keys
    _MASK_MPS_KEY = torch._C.DispatchKey.MPS
except AttributeError:
    _MASK_DISPATCH_KEYS = _MASK_MPS_KEY = None


def _ordinary_attention_mask_elision(scores, backward=False):
    # An active extension mode can give even an all-False operator effects.
    # Unknown SDKs and replaced builtin methods keep the original dispatch.
    # Fresh observer checks erased the small CPU gain. Keep its original
    # mask operators; inspect backend keys without invoking Tensor overrides.
    if (not acceleration_enabled() or _MASK_DISPATCH_KEYS is None or _MASK_MPS_KEY is None
            or getattr(torch._C, "_dispatch_keys", None) is not _MASK_DISPATCH_KEYS
            or not _MASK_DISPATCH_KEYS(scores).has(_MASK_MPS_KEY)):
        return False
    return (_get_current_dispatch_mode is not None and _get_current_function_mode is not None
        and torch.Tensor.masked_fill_ is _DEFAULT_MASKED_FILL
        and torch.Tensor is _MASK_TENSOR and torch.arange is _MASK_ARANGE and float is _MASK_FLOAT
        and all(getattr(_MASK_TENSOR, name) is original for name, original in _MASK_TENSOR_FIELDS)
        and _get_current_dispatch_mode() is None and _get_current_function_mode() is None
        and python_callbacks_clear is _MASK_CALLBACK_QUERY and _MASK_CALLBACK_QUERY.__code__ is _MASK_CALLBACK_CODE
        and _mask_callers_current()
        and python_callbacks_clear(_MASK_BACKWARD_CODES if backward else _MASK_FORWARD_CODES))


# Complete measured B1 causal continuation shapes (device, heads, new query
# tokens, head width), using the existing ordinary 256-key tiling. These only
# select the exact read-window optimization, not the admitted context size.
_PAIRED_KV_PREFILL = frozenset((("cpu", 4, 2, 64), ("cpu", 4, 4, 64), ("cpu", 4, 8, 64), ("cpu", 4, 16, 64),
    ("cpu", 8, 4, 64), ("cpu", 8, 8, 64), ("cpu", 8, 16, 64), ("cpu", 8, 32, 64),
    ("mps", 4, 4, 64), ("mps", 4, 8, 64), ("mps", 8, 4, 64), ("mps", 8, 8, 64),
    ("mps", 8, 16, 64), ("mps", 8, 32, 64))) | frozenset(
    (device, 16, sequence, width) for device in ("cpu", "mps")
    for sequence, width in ((4, 64), (8, 64), (16, 64), (32, 64), (64, 64),
        (32, 96), (32, 128), (32, 192), (32, 256)))
# Existing lower compute budgets also select these measured 32/64/128-key
# layouts. The extra field records the actual unchanged key tile width.
_PAIRED_KV_PREFILL_SMALL_TILES = frozenset((device, heads, queries, 64, key_tile)
    for device, heads, supported in (("cpu", 4, (2, 4, 8, 16)), ("cpu", 8, (4, 8, 16, 32)),
        ("mps", 4, (4, 8)), ("mps", 8, (4, 8, 16, 32))) for queries in supported for key_tile in (64, 128)) | frozenset(
    (device, 16, sequence, width, key_tile) for device in ("cpu", "mps")
    for sequence, width, key_tile in ((8, 64, 64), (16, 64, 64), (32, 64, 64), (8, 64, 128), (32, 64, 128),
        (64, 64, 128),
        (32, 96, 128), (32, 128, 128), (32, 192, 128), (32, 256, 128), (32, 128, 64))) | frozenset(
    (device, heads, sequence, 64, 32) for device in ("cpu", "mps")
    for heads, sequence in ((4, 4), (4, 8), (8, 8), (8, 32)))
_PAIRED_KV_PREFILL_SHAPES = frozenset(shape[1:] for shape in _PAIRED_KV_PREFILL)
# For larger continuations record both actual query and key tile widths.
# A split query keeps its original q/k loops and each separate read window.
_PAIRED_KV_PREFILL_LARGE_QUERIES = frozenset((device, heads, sequence, 64, query_tile, key_tile)
    for device in ("cpu", "mps") for heads in (4, 8) for sequence in (128, 256)
    for query_tile, key_tile in ((256, 256), (128, 256), (128, 128))) | frozenset(
    (device, 16, sequence, 64, 128, key_tile) for device in ("cpu", "mps")
    for sequence, key_tile in ((128, 256), (128, 128), (256, 128)))
_PAIRED_KV_PREFILL_LARGE_LAYOUTS = frozenset(shape[1:] for shape in _PAIRED_KV_PREFILL_LARGE_QUERIES)
_PAIRED_KV_PREFILL_QUERY_FIELDS = tuple((name, getattr(_MASK_TENSOR, name))
    for name in ("device", "dtype", "requires_grad"))
_PAIRED_KV_PREFILL_CALLBACK_ADDRESS = id(_MASK_CALLBACK_CODE)


def _cold_pair_front(pager, key, value):
    # Only a hint to avoid planning for a wholly warm pair on a pager with
    # other spilled state. The canonical pair revalidates every actual page.
    if pager.retained_kv_spill_only or type(pager._pages) is not dict:
        return False
    for source in (key, value):
        if (type(source) is not PagedTensorSequence or source.pager is not pager or source._closed
                or source._close_pending or getattr(source, "_tail_retirement_pending", False)
                or type(source.pages) is not list or not source.pages or type(source.pages[0]) is not str):
            return False
        first = pager._pages.get(source.pages[0])
        if type(first) is not _ActivityPage or first.tensor is not None:
            return False
    return True


_TILE_MATMUL = torch.matmul
_TILE_OPS = _MASK_TENSOR_FIELDS + tuple((name, getattr(torch.Tensor, name)) for name in
                  ("__mul__", "__sub__", "mul_", "sub_", "exp", "exp_", "transpose"))


def _training_tiles_allowed(tensor, *, backward=False):
    # Only reuse fresh matmul outputs in the custom first-order autograd
    # function. Never overwrite Q/K/V, saved tensors or borrowed pager views.
    return (acceleration_enabled() and type(tensor) is _MASK_TENSOR
            and not torch.is_grad_enabled() and tensor.layout == torch.strided
            and tensor.device.type in ("cpu", "mps", "cuda", "xpu")
            and not torch.is_autocast_enabled(tensor.device.type)
            and _get_current_dispatch_mode is not None and _get_current_dispatch_mode() is None
            and _get_current_function_mode is not None and _get_current_function_mode() is None
            and torch.matmul is _TILE_MATMUL and torch.arange is _MASK_ARANGE
            and _dropout_mask is _ORIGINAL_DROPOUT_MASK and _dropout_mask.__code__ is _ORIGINAL_DROPOUT_MASK_CODE
            and torch.Tensor.masked_fill_ is _DEFAULT_MASKED_FILL
            and all(getattr(_MASK_TENSOR, name) is op for name, op in _TILE_OPS)
            and _mask_callers_current() and python_callbacks_clear(_MASK_BACKWARD_CODES if backward else _MASK_FORWARD_CODES))


def _mask_training_tile(scores, positions, first_query, start, end):
    if positions is None or end <= first_query + 1:
        return
    # On a diagonal tile both axes use exactly the same absolute indices.
    keys = positions if start == first_query and end - start == positions.numel() else torch.arange(
        start, end, device=scores.device)
    scores.masked_fill_(keys[None, :] > positions[:, None], -torch.inf)


@_forward_page_reads
def _attention_forward(
    query: torch.Tensor,
    key: TensorSource,
    value: TensorSource,
    offset: int,
    query_tokens: int,
    key_tokens: int,
    dropout: float,
    seed: int,
    pager: Optional[WorkingAttentionPager],
    causal: bool = True,
    *,
    training_tiles: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch, heads, sequence, dimensions = query.shape
    # Metal's in-place pointwise dispatch is slower for small tiles.
    reuse_scratch = training_tiles and query.device.type != "mps"
    compute_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    scale = 1.0 / math.sqrt(float(dimensions))
    output = torch.empty(query.shape, dtype=compute_dtype, device=query.device)
    log_norm = torch.empty((batch, heads, sequence, 1), dtype=compute_dtype, device=query.device)
    grouped_statistics = grouped_value = activity = None
    accelerated = acceleration_enabled()
    if accelerated and batch == 1 and sequence in (1, 4, 8, 16, 32) and heads in (4, 8, 16) and dropout == 0.0 and causal:
        activity_module = sys.modules.get(__package__ + ".ultra_device_activity")
        context = None if activity_module is None else vars(activity_module).get("_DIRECT_ACTIVITY_ACTIVE_CONTEXT")
        if type(context) is contextvars.ContextVar and (activity := context.get()) is not None:
            from .ultra_attention_tile import ATTENTION_GEOMETRIES, maybe_online_statistics
            if (sequence, heads, dimensions) in ATTENTION_GEOMETRIES:
                grouped_statistics = maybe_online_statistics
                if ((sequence, heads, dimensions, key_tokens) == (1, 8, 64, 256)
                        and type(pager) is WorkingAttentionPager and pager._spill_bytes == 0
                        and type(key) is PagedTensorSequence and type(value) is PagedTensorSequence
                        and key.pager is pager and value.pager is pager):
                    from .ultra_attention_tile import maybe_value_accumulation
                    grouped_value = maybe_value_accumulation
    paired_reader = None
    head_score = query_statistics = lookahead_tile = None
    if (accelerated and type(pager) is WorkingAttentionPager and pager._spill_bytes == 0 and pager.resource_policy is not None
            and batch == 1 and heads in (8, 16, 32) and sequence >= 64 and query_tokens >= 64
            and key_tokens >= 64 and dropout == 0.0 and type(query) is _MASK_TENSOR and query.device.type == "cpu"
            and not query.requires_grad and not getattr(value, "requires_grad", False)):
        from .prefill_head_lanes import maybe_resident_prefill_score, maybe_resident_prefill_statistics
        head_score = maybe_resident_prefill_score
        query_statistics = maybe_resident_prefill_statistics
    elif (accelerated and type(pager) is WorkingAttentionPager and pager._spill_bytes == 0 and pager.resource_policy is not None
            and grouped_statistics is None and grouped_value is None and batch == 1 and heads in (8, 16, 32)
            and sequence in (16, 32) and query_tokens >= sequence and key_tokens in (128, 256)
            and dropout == 0.0 and type(query) is _MASK_TENSOR and query.device.type == "cpu"
            and not query.requires_grad and not getattr(key, "requires_grad", False)
            and not getattr(value, "requires_grad", False)):
        from .resident_attention_decomposition import maybe_decompose_resident_tile
        lookahead_tile = maybe_decompose_resident_tile
    if (accelerated and sequence == 1 and type(pager) is WorkingAttentionPager
            and not pager.retained_kv_spill_only and pager._spill_bytes > 0
            and dropout == 0.0 and type(query) is torch.Tensor and query.device.type in ("cpu", "mps")
            and not query.requires_grad):
        from .cold_kv_pair import maybe_read_pair
        paired_reader = maybe_read_pair
    elif (accelerated and type(key_tokens) is int and type(query_tokens) is int and batch == 1
            and ((query_tokens >= sequence and (heads, sequence, dimensions) in _PAIRED_KV_PREFILL_SHAPES
                    and ((key_tokens == 256 and _PAIRED_KV_PREFILL)
                        or (key_tokens in (32, 64, 128) and _PAIRED_KV_PREFILL_SMALL_TILES)))
                or (_PAIRED_KV_PREFILL_LARGE_QUERIES
                    and (heads, sequence, dimensions, query_tokens, key_tokens) in _PAIRED_KV_PREFILL_LARGE_LAYOUTS))
            and causal is True and type(offset) is int and offset >= sequence
            and dropout == 0.0
            and type(query) is _MASK_TENSOR and torch.Tensor is _MASK_TENSOR
            and type(pager) is WorkingAttentionPager and not pager.retained_kv_spill_only and pager._spill_bytes > 0
            and type(key) is PagedTensorSequence and type(value) is PagedTensorSequence and key is not value
            and _get_current_dispatch_mode is not None and _get_current_function_mode is not None
            and _get_current_dispatch_mode() is None and _get_current_function_mode() is None
            and python_callbacks_clear is _MASK_CALLBACK_QUERY
            and _prefill_runtime.matches(_MASK_CALLBACK_QUERY, _PAIRED_KV_PREFILL_CALLBACK_ADDRESS)
            and python_callbacks_clear(_MASK_FORWARD_CODES)
            and all(getattr(_MASK_TENSOR, name) is original for name, original in _PAIRED_KV_PREFILL_QUERY_FIELDS)):
        from .cold_kv_pair import _qualified_runtime, _quiet, maybe_read_pair
        if _qualified_runtime() and _quiet() and query.dtype == torch.float32 and not query.requires_grad:
            read_shape = (query.device.type, heads, sequence, dimensions)
            supported = ((*read_shape, query_tokens, key_tokens) in _PAIRED_KV_PREFILL_LARGE_QUERIES if sequence in (128, 256)
                else (read_shape in _PAIRED_KV_PREFILL if key_tokens == 256
                    else (*read_shape, key_tokens) in _PAIRED_KV_PREFILL_SMALL_TILES))
            if supported and _cold_pair_front(pager, key, value):
                paired_reader = maybe_read_pair
    seed_first_tile = training_tiles and grouped_statistics is None and query_statistics is None and lookahead_tile is None
    for q_start in range(0, sequence, query_tokens):
        q_end = min(sequence, q_start + query_tokens)
        q = query[..., q_start:q_end, :].to(compute_dtype)
        if not seed_first_tile:
            maximum = torch.full((*q.shape[:-1], 1), -torch.inf, dtype=compute_dtype, device=query.device)
            mass = torch.zeros_like(maximum)
            numerator = torch.zeros_like(q)
        q_positions = torch.arange(offset + q_start, offset + q_end, device=query.device) if causal or not training_tiles else None
        key_limit = min(key.shape[-2], offset + q_end) if causal else key.shape[-2]
        for k_start in range(0, key_limit, key_tokens):
            k_end = min(key_limit, k_start + key_tokens)
            if pager is not None:
                estimate = attention_tile_bytes(batch, heads, dimensions, q_end - q_start, k_end - k_start, query.element_size())
                pager.admit_compute(estimate, device=query.device)
                pager.note_attention_tile(q_end - q_start, k_end - k_start,
                    batch * heads * (q_end - q_start) * (k_end - k_start))
            pair = None if paired_reader is None else paired_reader(pager, key, value, k_start, k_end, query.device, compute_dtype)
            if pair is None:
                k = _read(key, k_start, k_end, query.device).to(compute_dtype)
                v = _read(value, k_start, k_end, query.device).to(compute_dtype)
            else:
                k, v = pair
                del pair
            if head_score is None or pager._spill_bytes:
                scores = torch.matmul(q, k.transpose(-2, -1))
                scores = scores.mul_(scale) if reuse_scratch else scores * scale
            else:
                keys_for_score = k.transpose(-2, -1)
                staged_score = head_score(q, keys_for_score, pager.resource_policy)
                scores = (torch.matmul(q, keys_for_score) if staged_score is None else staged_score) * scale
                del keys_for_score, staged_score
            # Every entry of this mask is False for a wholly preceding tile.
            # Omit only that identity operation, never scores/softmax/KV reads
            # or their reduction/chunk boundaries. Custom tensor results keep
            # their original dispatch surface.
            if training_tiles:
                _mask_training_tile(scores, q_positions, offset + q_start, k_start, k_end)
            elif (not causal or k_end > offset + q_start + 1 or type(scores) is not torch.Tensor
                    or not _ordinary_attention_mask_elision(scores)):
                k_positions = torch.arange(k_start, k_end, device=query.device)
                if causal:
                    scores.masked_fill_(k_positions[None, :] > q_positions[:, None], -torch.inf)
            if (lookahead_tile is not None and pager._spill_bytes == 0 and _dropout_mask is _ORIGINAL_DROPOUT_MASK
                    and _dropout_mask.__code__ is _ORIGINAL_DROPOUT_MASK_CODE):
                decomposed = lookahead_tile(maximum, mass, numerator, scores, v, pager.resource_policy)
                if decomposed is not None:
                    maximum, mass, numerator = decomposed
                    del k, v, scores, decomposed
                    continue  # Both reductions joined before the original next key admission.
            if seed_first_tile and k_start == 0:
                # Starting the online reduction from its first real block
                # avoids allocating and rescaling three empty accumulators.
                # Keep the initial +0 for signed-zero parity after matmul.
                maximum = scores.amax(dim=-1, keepdim=True)
                weights = scores.sub_(maximum).exp_() if reuse_scratch else (scores - maximum).exp()
                mass = weights.sum(dim=-1, keepdim=True)
                if dropout:
                    weights = weights * _dropout_mask(tuple(weights.shape), query.device, seed, q_start, k_start, dropout, compute_dtype)
                numerator = torch.matmul(weights, v) + 0.0
                del k, v, scores, weights
                continue
            statistics = None if grouped_statistics is None else grouped_statistics(activity, maximum, mass, scores)
            if statistics is None and query_statistics is not None and pager._spill_bytes == 0:
                statistics = query_statistics(maximum, mass, scores, pager.resource_policy)
            if statistics is None:
                new_maximum = torch.maximum(maximum, scores.amax(dim=-1, keepdim=True))
                correction = (maximum - new_maximum).exp()
                weights = scores.sub_(new_maximum).exp_() if reuse_scratch else (scores - new_maximum).exp()
                mass = correction * mass + weights.sum(dim=-1, keepdim=True)
            else:
                new_maximum, correction, weights, mass = statistics
                del statistics
            drop = _dropout_mask(tuple(weights.shape), query.device, seed, q_start, k_start, dropout, compute_dtype)
            updated = None if grouped_value is None or k_end - k_start != 256 or pager._spill_bytes else grouped_value(
                activity, correction, numerator, weights, v, drop)
            if updated is None:
                numerator = correction * numerator + torch.matmul(weights if training_tiles and not dropout else weights * drop, v)
            else:
                numerator = updated
                del updated
            maximum = new_maximum
            # Only the online accumulators carry into the next key tile.
            # Drop borrowed views/temporaries before its fresh admission.
            del k, v, scores, correction, weights, drop
        output[..., q_start:q_end, :] = numerator / mass
        log_norm[..., q_start:q_end, :] = maximum + mass.log()
        if seed_first_tile:
            del maximum, mass, numerator
    return output, log_norm


class _ExactTiledCausalAttention(torch.autograd.Function):
    """Exact first-order gradients without retaining N-by-N probabilities."""

    @staticmethod
    def forward(ctx, query, key, value, offset, query_tokens, key_tokens, dropout, seed, pager, causal):
        ctx.training_tiles = (acceleration_enabled() and type(query) is _MASK_TENSOR
                              and type(key) is _MASK_TENSOR and type(value) is _MASK_TENSOR
                              and query.size(-2) >= (128 if query.device.type == "mps" else 64)
                              and _training_tiles_allowed(query))
        output, log_norm = _attention_forward(query, key, value, offset, query_tokens, key_tokens, dropout, seed, pager, causal,
                                             training_tiles=ctx.training_tiles)
        ctx.settings = (offset, query_tokens, key_tokens, dropout, seed, pager, causal)
        ctx.device, ctx.dtype = query.device, query.dtype
        ctx.shapes = (tuple(query.shape), tuple(key.shape), tuple(value.shape))
        if pager is None:
            ctx.save_for_backward(query, key, value, output, log_norm)
            ctx.sources = None
        else:
            sources: List[PagedTensorSequence] = []
            kv_only = type(pager) is WorkingAttentionPager and pager.retained_kv_spill_only
            try:
                for tensor in (query, key, value, output, log_norm):
                    sources.append(pager.sequence(tensor, _retained_context=False) if kv_only else pager.sequence(tensor))
            except BaseException:
                for source in sources:
                    source.close()
                raise
            ctx.sources = tuple(sources)
        return output.to(query.dtype)

    @staticmethod
    @once_differentiable
    @_backward_page_reads
    def backward(ctx, grad_output):
        offset, q_tokens, k_tokens, dropout, seed, pager, causal = ctx.settings
        fast = ctx.training_tiles and _training_tiles_allowed(grad_output, backward=True)
        reuse_scratch = fast and ctx.device.type != "mps"
        query, key, value, output, log_norm = ctx.saved_tensors if ctx.sources is None else ctx.sources
        compute_dtype = torch.float64 if ctx.dtype == torch.float64 else torch.float32
        scale = 1.0 / math.sqrt(float(ctx.shapes[0][-1]))
        if pager is not None:
            total = sum(math.prod(shape) for shape in ctx.shapes) * max(4, grad_output.element_size())
            pager.admit_compute(total, "bounded training QKV gradients", device=ctx.device)
        d_query = torch.zeros(ctx.shapes[0], dtype=compute_dtype, device=ctx.device)
        d_key = torch.zeros(ctx.shapes[1], dtype=compute_dtype, device=ctx.device)
        d_value = torch.zeros(ctx.shapes[2], dtype=compute_dtype, device=ctx.device)
        batch, heads, sequence, dimensions = ctx.shapes[0]
        for q_start in range(0, sequence, q_tokens):
            q_end = min(sequence, q_start + q_tokens)
            q = _read(query, q_start, q_end, ctx.device).to(compute_dtype)
            do = grad_output[..., q_start:q_end, :].to(compute_dtype)
            o = _read(output, q_start, q_end, ctx.device).to(compute_dtype)
            norm = _read(log_norm, q_start, q_end, ctx.device)
            delta = (do * o).sum(dim=-1, keepdim=True)
            q_positions = torch.arange(offset + q_start, offset + q_end, device=ctx.device) if causal or not fast else None
            key_limit = min(ctx.shapes[1][-2], offset + q_end) if causal else ctx.shapes[1][-2]
            for k_start in range(0, key_limit, k_tokens):
                k_end = min(key_limit, k_start + k_tokens)
                if pager is not None:
                    pager.admit_compute(attention_tile_bytes(batch, heads, dimensions, q_end - q_start, k_end - k_start, grad_output.element_size(), training=True), "attention backward tile", device=ctx.device)
                k = _read(key, k_start, k_end, ctx.device).to(compute_dtype)
                v = _read(value, k_start, k_end, ctx.device).to(compute_dtype)
                scores = torch.matmul(q, k.transpose(-2, -1))
                scores = scores.mul_(scale) if reuse_scratch else scores * scale
                if fast:
                    _mask_training_tile(scores, q_positions, offset + q_start, k_start, k_end)
                elif (not causal or k_end > offset + q_start + 1 or type(scores) is not torch.Tensor
                        or not _ordinary_attention_mask_elision(scores, backward=True)):
                    k_positions = torch.arange(k_start, k_end, device=ctx.device)
                    if causal:
                        scores.masked_fill_(k_positions[None, :] > q_positions[:, None], -torch.inf)
                probabilities = scores.sub_(norm).exp_() if reuse_scratch else (scores - norm).exp()
                drop = _dropout_mask(tuple(probabilities.shape), ctx.device, seed, q_start, k_start, dropout, compute_dtype)
                dp = torch.matmul(do, v.transpose(-2, -1))
                if not fast or dropout:
                    dp = dp * drop
                ds = probabilities * (dp.sub_(delta) if reuse_scratch else dp - delta)
                d_query[..., q_start:q_end, :].add_(torch.matmul(ds, k) * scale)
                d_key[..., k_start:k_end, :].add_(torch.matmul(ds.transpose(-2, -1), q) * scale)
                d_value[..., k_start:k_end, :].add_(torch.matmul(
                    (probabilities if fast and not dropout else probabilities * drop).transpose(-2, -1), do))
                del k, v, scores, probabilities, drop, dp, ds
        return d_query.to(ctx.dtype), d_key.to(ctx.dtype), d_value.to(ctx.dtype), None, None, None, None, None, None, None


def _mask_caller_chain(function):
    """Definition-owned wrappers only; no inputs, frames or cached clear flag."""
    result = []
    while function is not None:
        wrapped = vars(function).get("__wrapped__")
        result.append((function, function.__code__, wrapped, function.__defaults__, function.__kwdefaults__,
            tuple((cell, cell.cell_contents) for cell in function.__closure__ or ())))
        function = wrapped
    return tuple(result)


_MASK_FORWARD_CHAIN = _mask_caller_chain(_attention_forward)
_MASK_BACKWARD_CHAIN = _mask_caller_chain(_ExactTiledCausalAttention.backward)
# Only the leaf bodies contain the arange/index/compare/masked_fill calls
# being omitted. Their wrappers and closure links are separately pinned.
_MASK_FORWARD_CODES = callback_code_tree((_MASK_FORWARD_CHAIN[-1][1],))
_MASK_BACKWARD_CODES = callback_code_tree((_MASK_BACKWARD_CHAIN[-1][1],))


def _mask_callers_current():
    if (_attention_forward is not _MASK_FORWARD_CHAIN[0][0]
            or _ExactTiledCausalAttention.backward is not _MASK_BACKWARD_CHAIN[0][0]):
        return False
    for function, code, wrapped, defaults, keywords, cells in (*_MASK_FORWARD_CHAIN, *_MASK_BACKWARD_CHAIN):
        if (function.__code__ is not code or vars(function).get("__wrapped__") is not wrapped
                or function.__defaults__ is not defaults or function.__kwdefaults__ is not keywords
                or any(cell.cell_contents is not original for cell, original in cells)):
            return False
    return True


def exact_causal_attention(
    query: torch.Tensor,
    key: TensorSource,
    value: TensorSource,
    *,
    position_offset: int = 0,
    query_chunk_tokens: int = 256,
    key_chunk_tokens: int = 256,
    dropout: float = 0.0,
    training: bool = False,
    pager: Optional[WorkingAttentionPager] = None,
    causal: bool = True,
) -> torch.Tensor:
    """Online-softmax exact attention with bounded query *and* key tiles.

    Cold K/V are transferred one tile at a time. Training uses recomputed exact
    derivatives and deterministic dropout masks, not detached approximate
    attention. Higher-order gradients are explicitly unsupported.
    """
    pager = pager if pager is not None else current_working_attention_pager()
    if pager is None and isinstance(key, PagedTensorSequence):
        pager = key.pager
    if query.ndim != 4 or len(key.shape) != 4 or key.shape != value.shape:
        raise ValueError("attention needs matching [batch, heads, tokens, width] K/V")
    if tuple(query.shape[:2]) != tuple(key.shape[:2]) or query.shape[-1] != key.shape[-1]:
        raise ValueError("attention Q/K/V batch, heads or width differ")
    offset = int(position_offset)
    if offset < 0 or (causal and key.shape[-2] < offset + query.shape[-2]) or query.shape[-2] < 1 or key.shape[-2] < 1:
        raise ValueError("causal attention positions are outside the supplied keys")
    if not 0.0 <= float(dropout) < 1.0:
        raise ValueError("attention dropout must be in [0, 1)")
    use_grad = torch.is_grad_enabled() and any(
        isinstance(tensor, torch.Tensor) and tensor.requires_grad for tensor in (query, key, value)
    )
    if use_grad and (not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor)):
        raise RuntimeError("append-only inference KV pages cannot enter a training graph")
    q_tokens, k_tokens = _tile_shape(query, query_chunk_tokens, key_chunk_tokens, use_grad, pager)
    p = float(dropout) if training else 0.0
    seed = int(torch.randint(0, 2 ** 31 - 1, (), device=query.device).item()) if p else 0
    if use_grad:
        return _ExactTiledCausalAttention.apply(query, key, value, offset, q_tokens, k_tokens, p, seed, pager, causal)
    return _attention_forward(query, key, value, offset, q_tokens, k_tokens, p, seed, pager, causal)[0].to(query.dtype)


# Ordinary prefix reuse must not skip an extension's effectful cancellation
# observer. Record the native method at definition time, not at first lookup.
from .exact_prefix_reuse import _register_canonical_pure as _register_prefix_pager
_register_prefix_pager(WorkingAttentionPager)
from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
_register_pure_helpers(globals())
