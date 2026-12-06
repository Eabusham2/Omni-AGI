"""Atomic cooperating-process RAM/spill leases with durable file identities.

No OS RSS isolation or page pinning. RAM escrow closes the sampled-usage race
between cooperating allocations. File usage survives process death until the
backing path is proved absent; dev/inode identities deduplicate hardlinks.
"""

from __future__ import annotations

import os
import hashlib
import json
import re
import stat as stat_module
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional
from itertools import chain


_PROCESS_SESSION = uuid.uuid4().hex
_DEVICE_PROCESS_BIRTH = {}


class SharedQuotaPause(RuntimeError):
    def __init__(self, reason, status):
        super().__init__(reason)
        self.status = status


class SharedAllocationLease:
    def __init__(self, ledger, token, kind):
        self.ledger, self.token, self.kind = ledger, token, kind
        self.allocated = False
        self._path = None
        self._physical = None
        self._promised = 0
        self._held = False
        self._publication = None

    def mark_allocated(self, actual_bytes: Optional[int] = None):
        self.ledger.commit_ram(self.token, actual_bytes)
        self.allocated = True
        return self

    def commit(self, actual_allocated_bytes: Optional[int] = None, *, path: Optional[Path] = None, promised_bytes: int = 0, retain_open_backing: bool = False, _expected_file=None):
        if _expected_file is not None and (self.kind != "spill" or self._publication is not None):
            raise ValueError("an original mutable spill receipt cannot replace another allocation or publication")
        if self.kind == "ram":
            return self.mark_allocated(actual_allocated_bytes)
        if path is None:
            raise ValueError("spill lease requires an owned backing path")
        if self._publication is not None:
            if Path(path).absolute() != self._publication.path:
                raise ValueError("active file publication cannot retarget its original lease")
            return self.finish_file_publication(self._publication)
        if _expected_file is None:
            self.ledger.commit_spill(self.token, path, actual_allocated_bytes, promised_bytes, retain_open_backing)
            value = None
        else:
            value = self.ledger.commit_spill(self.token, path, actual_allocated_bytes, promised_bytes,
                retain_open_backing, _expected_file=_expected_file)
        self.allocated = True
        self._path, self._promised, self._held = Path(path), promised_bytes, retain_open_backing
        if value is None: value = self._path.stat()
        self._physical = int(value.st_blocks) * 512 if hasattr(value, "st_blocks") else value.st_size
        return self

    def refresh_physical(self):
        if self._publication is not None:
            return  # Preserve the prepaid full-write bound and both aliases.
        if self._path is None:
            return
        value = self._path.stat()
        physical = int(value.st_blocks) * 512 if hasattr(value, "st_blocks") else value.st_size
        if physical != self._physical:
            self.commit(path=self._path, promised_bytes=self._promised, retain_open_backing=self._held)

    def release(self):
        self.ledger.release(self.token)

    def release_unopened_spill(self, path):
        return self.ledger.release_unopened_spill(self.token, path)

    def shrink_pending(self, byte_count):
        self.ledger.shrink_pending_ram(self.token, byte_count)
        return self

    def bind_path(self, path: Path):
        self.ledger.bind_path(self.token, path)
        return self

    def backing_closed(self):
        if self._publication is not None and not self._publication.closed:
            raise ValueError("published backing cannot retire before its original file descriptors close")
        if self._publication is not None: self.ledger.retire_file_publication(self.token, self._publication)
        self.ledger.backing_closed(self.token)
        self._publication = None

    def begin_file_publication(self, publication):
        from .bounded_tensor_io import _OwnedTensorPublication
        if (self.kind != "spill" or type(publication) is not _OwnedTensorPublication
                or self._publication is not None and self._publication is not publication):
            raise ValueError("publication intent requires its original one-shot spill holder")
        # Intent precedes the lower SQL/return boundary: a committed marker
        # must remain retireable even if its return acknowledgement is lost.
        self._publication = publication
        self.ledger.begin_file_publication(self.token, publication)
        return self

    def prepare_file_publication(self, publication):
        promised = self.ledger.prepare_file_publication(self.token, publication)
        info = publication._original()
        self.allocated, self._path, self._promised, self._held = True, publication.temporary, promised, True
        self._physical = info.st_blocks * 512 if hasattr(info, "st_blocks") else info.st_size
        self._publication = publication
        return self

    def finish_file_publication(self, publication):
        physical = self.ledger.finish_file_publication(self.token, publication)
        self.allocated, self._path, self._promised, self._held = True, publication.path, 0, True
        self._physical, self._publication = physical, publication
        return self

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        # Marked RAM remains escrowed until a fresh verified sample observes
        # its allocation (including delayed allocator release). Disk survives
        # while its backing file exists, regardless of Python object lifetime.
        if not self.allocated:
            self.release()
        return False


_SHARED_ALLOCATION_LEASE_NATIVE_CLASS = SharedAllocationLease


class SharedDeviceAllocationLease:
    """One main-granted accelerator promise, retained through storage lifetime."""
    def __init__(self, ledger, token, grant):
        self.ledger, self.token, self.grant = ledger, token, dict(grant)
        self.bound, self.released = False, False
        self.observer = None
        self.allocator_envelope_bytes = 0

    def bind_allocated(self):
        if self.released: raise RuntimeError("released device promise cannot bind storage")
        self.ledger.bind_device(self.token, observe=self.observer)
        self.bound = True
        return self

    def release(self):
        if not self.released:
            self.ledger.release_device(self.token, observe=self.observer)
            self.released = True


class _DeviceReservationReceipt:
    """Owner-local custody for a committed lease whose return may be interrupted."""
    __slots__ = ("issued",)

    def __init__(self):
        self.issued = None


class SharedResourceLedger:
    def __init__(self, path: Path, *, pid: Optional[int] = None, session: str = _PROCESS_SESSION,
                 process_alive: Optional[Callable[[int], bool]] = None, now_ns: Callable[[], int] = time.time_ns):
        self.path = Path(path).absolute()
        self.pid, self.session = os.getpid() if pid is None else pid, session
        self.process_alive = process_alive or self._process_alive
        self.now_ns = now_ns
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.path.is_symlink():
            raise ValueError("resource ledger cannot be a symlink")
        with self._transaction() as db:
            schema = """
                CREATE TABLE IF NOT EXISTS owners(owner TEXT PRIMARY KEY, pool INTEGER NOT NULL, ram INTEGER, pid INTEGER NOT NULL, session TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS leases(token TEXT PRIMARY KEY, owner TEXT NOT NULL, kind TEXT NOT NULL, bytes INTEGER NOT NULL,
                    state TEXT NOT NULL, pid INTEGER NOT NULL, session TEXT NOT NULL, committed INTEGER, identity TEXT, path TEXT);
                CREATE TABLE IF NOT EXISTS files(identity TEXT PRIMARY KEY, bytes INTEGER NOT NULL, path TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS policy(key TEXT PRIMARY KEY, bytes INTEGER NOT NULL);
            """
            for statement in schema.split(";"):
                if statement.strip():
                    db.execute(statement)
            if "held" not in {row[1] for row in db.execute("PRAGMA table_info(leases)")}:
                db.execute("ALTER TABLE leases ADD COLUMN held INTEGER NOT NULL DEFAULT 0")
            for name in ("pool_id", "pool_group"):
                if name not in {row[1] for row in db.execute("PRAGMA table_info(leases)")}:
                    db.execute("ALTER TABLE leases ADD COLUMN %s TEXT" % name)
            if "publication" not in {row[1] for row in db.execute("PRAGMA table_info(leases)")}:
                db.execute("ALTER TABLE leases ADD COLUMN publication TEXT")
            file_columns = {row[1] for row in db.execute("PRAGMA table_info(files)")}
            if "pool_group" not in file_columns:
                db.execute("ALTER TABLE files ADD COLUMN pool_group TEXT")
            if "physical" not in file_columns:
                # Unknown historical sparse promises remain conservative until
                # the exact existing backing is observed again.
                db.execute("ALTER TABLE files ADD COLUMN physical INTEGER NOT NULL DEFAULT 0")
            db.execute("CREATE TABLE IF NOT EXISTS drive_pools(pool_id TEXT PRIMARY KEY, path TEXT UNIQUE NOT NULL, backing_path TEXT NOT NULL, device TEXT NOT NULL, inode TEXT NOT NULL, backing_device TEXT NOT NULL, backing_inode TEXT NOT NULL, physical_group TEXT NOT NULL, rate INTEGER NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS drive_access(owner TEXT NOT NULL,pool_id TEXT NOT NULL,PRIMARY KEY(owner,pool_id))")
            db.execute("CREATE TABLE IF NOT EXISTS drive_limits(owner TEXT NOT NULL,pool_id TEXT NOT NULL,ceiling INTEGER NOT NULL,signature TEXT NOT NULL,PRIMARY KEY(owner,pool_id))")
            db.execute("CREATE TABLE IF NOT EXISTS spill_volumes(device TEXT PRIMARY KEY,physical_group TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS file_pool_group ON files(pool_group)")
            db.execute("CREATE INDEX IF NOT EXISTS lease_pool_group ON leases(pool_group,state)")
            db.execute("CREATE INDEX IF NOT EXISTS lease_state_kind ON leases(kind,state,committed)")
            db.execute("CREATE INDEX IF NOT EXISTS lease_identity ON leases(identity)")
            db.execute("CREATE INDEX IF NOT EXISTS lease_held_spill_pid ON leases(kind,pid) WHERE kind='spill' AND held=1")
            db.execute("""CREATE TABLE IF NOT EXISTS native_media_data_retention(token TEXT PRIMARY KEY NOT NULL,
                owner TEXT NOT NULL,operation_id TEXT NOT NULL,intent_sha256 TEXT NOT NULL,namespace TEXT NOT NULL,
                ordinal INTEGER NOT NULL,role TEXT NOT NULL,pool_id TEXT,path TEXT NOT NULL,directory_dev TEXT NOT NULL,
                directory_ino TEXT NOT NULL,identity TEXT,state TEXT NOT NULL CHECK(state IN ('prepared','bound')))""")
            db.execute("CREATE INDEX IF NOT EXISTS native_media_retention_identity ON native_media_data_retention(identity)")
            db.execute("CREATE INDEX IF NOT EXISTS native_media_retention_owner_op ON native_media_data_retention(owner,operation_id)")
            # Main alone publishes active_runtime_devices/active_runtime_ram.
            # This table stores allocations, never creates a device allowance.
            db.execute("""CREATE TABLE IF NOT EXISTS ultra_device_leases(
                token TEXT PRIMARY KEY,owner TEXT NOT NULL,device_id TEXT NOT NULL,
                execution_device TEXT NOT NULL,memory_group_id TEXT NOT NULL,
                bytes INTEGER NOT NULL,state TEXT NOT NULL,pid INTEGER NOT NULL,
                session TEXT NOT NULL,epoch INTEGER NOT NULL,selection_sha256 TEXT NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS ultra_device_group ON ultra_device_leases(memory_group_id,state)")
            db.execute("CREATE INDEX IF NOT EXISTS ultra_device_owner ON ultra_device_leases(owner,memory_group_id)")
            if "promise_bytes" not in {row[1] for row in db.execute("PRAGMA table_info(ultra_device_leases)")}:
                db.execute("ALTER TABLE ultra_device_leases ADD COLUMN promise_bytes INTEGER")
            db.execute("""CREATE TABLE IF NOT EXISTS ultra_device_samples(
                pid INTEGER NOT NULL,session TEXT NOT NULL,memory_group_id TEXT NOT NULL,
                bytes INTEGER NOT NULL,observed_ns INTEGER NOT NULL,
                PRIMARY KEY(pid,session,memory_group_id)
            )""")
            db.execute("CREATE TABLE IF NOT EXISTS optional_device_read_envelopes(token TEXT PRIMARY KEY)")
            # A shared accelerator transport window may borrow one live RAM
            # growth promise. This is custody, not an additional RAM allowance.
            db.execute("CREATE TABLE IF NOT EXISTS projection_ram_escrows(ram_token TEXT PRIMARY KEY,device_token TEXT NOT NULL)")
            # Cooperative driver samples are distinct from retained native
            # storage leases. Main alone owns process and device grants.
            db.execute("""CREATE TABLE IF NOT EXISTS process_device_samples(
                main_session TEXT NOT NULL,owner TEXT NOT NULL,pid INTEGER NOT NULL,
                birth TEXT NOT NULL,device_id TEXT NOT NULL,execution_device TEXT NOT NULL,
                memory_group_id TEXT NOT NULL,bytes INTEGER NOT NULL,observed_ns INTEGER NOT NULL,
                inventory_sequence INTEGER NOT NULL,inventory_sha256 TEXT NOT NULL,
                membership_sha256 TEXT NOT NULL,epoch INTEGER NOT NULL,selection_sha256 TEXT NOT NULL,
                source_kind TEXT NOT NULL,
                PRIMARY KEY(main_session,owner,pid,device_id)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS process_device_reservation_counters(
                main_session TEXT NOT NULL,owner TEXT NOT NULL,pid INTEGER NOT NULL,device_id TEXT NOT NULL,
                observed_ns INTEGER NOT NULL,driver_bytes INTEGER NOT NULL,reservation_counter INTEGER NOT NULL,
                PRIMARY KEY(main_session,owner,pid,device_id)
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS process_device_counter_age ON process_device_reservation_counters(observed_ns)")
            db.execute("""CREATE TABLE IF NOT EXISTS native_device_module_tracking(
                pid INTEGER NOT NULL,session TEXT NOT NULL,memory_group_id TEXT NOT NULL,
                PRIMARY KEY(pid,session,memory_group_id)
            )""")
            db.execute("INSERT OR IGNORE INTO policy SELECT 'spill_used',COALESCE(SUM(bytes),0) FROM files")

    @staticmethod
    def _process_alive(pid):
        if type(pid) is not int or not 0 < pid <= 0xFFFFFFFF:
            return True  # Invalid/unverified identity cannot retire a lease.
        if pid == os.getpid():
            return True
        if os.name == "nt":
            # Python os.kill(pid, 0) calls TerminateProcess(..., 0) on Windows;
            # it is NOT the POSIX existence check. Open only a synchronizable
            # process handle, observe it without waiting, and always close it.
            # https://docs.python.org/3/library/os.html#os.kill
            # https://learn.microsoft.com/windows/win32/api/synchapi/nf-synchapi-waitforsingleobject
            try:
                import ctypes
                from ctypes import wintypes
                kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
                kernel.OpenProcess.restype = wintypes.HANDLE
                kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
                kernel.WaitForSingleObject.restype = wintypes.DWORD
                kernel.CloseHandle.argtypes = [wintypes.HANDLE]
                kernel.CloseHandle.restype = wintypes.BOOL
                handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE, never terminate/write access.
                if not handle:
                    # A valid nonzero PID with no process object is absent.
                    # Permission/API failures are uncertain: keep its leases.
                    return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER
                try:
                    return kernel.WaitForSingleObject(handle, 0) != 0  # Only WAIT_OBJECT_0 proves exit.
                finally:
                    kernel.CloseHandle(handle)
            except (AttributeError, OSError, OverflowError, ValueError):
                return True
        try:
            os.kill(pid, 0)  # POSIX existence check only.
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    @contextmanager
    def _transaction(self):
        db = sqlite3.connect(str(self.path), timeout=5.0)
        try:
            db.execute("PRAGMA busy_timeout=5000")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def register_owner(self, owner: str, configured_pool_bytes: int, ram_budget_bytes: Optional[int] = None, *, preserve_existing_pool: bool = False):
        if not owner or type(configured_pool_bytes) is not int or configured_pool_bytes < 0:
            raise ValueError("shared resource owner/pool is invalid")
        if ram_budget_bytes is not None and (type(ram_budget_bytes) is not int or ram_budget_bytes < 0):
            raise ValueError("shared RAM ceiling is invalid")
        with self._transaction() as db:
            previous = db.execute("SELECT pool,ram FROM owners WHERE owner=?", (owner,)).fetchone()
            if preserve_existing_pool and previous:
                configured_pool_bytes = previous[0]
            # Workers register disk custody without supplying a new RAM grant.
            # Never erase the main-issued per-owner ceiling with that omission.
            if ram_budget_bytes is None and previous:
                ram_budget_bytes = previous[1]
            # A newly registered process incarnation may retire old pending
            # leases at this reused PID, but never file-backed disk usage.
            db.execute("DELETE FROM leases WHERE kind='ram' AND pid=? AND session<>?", (self.pid, self.session))
            db.execute("INSERT OR REPLACE INTO owners VALUES(?,?,?,?,?)", (owner, configured_pool_bytes, ram_budget_bytes, self.pid, self.session))

    def remove_owner(self, owner: str):
        with self._transaction() as db:
            db.execute("DELETE FROM owners WHERE owner=?", (owner,))
            # Deregistration is not proof that an in-flight allocation or
            # backing stopped existing. Leases leave through explicit release
            # or dead-process/absent-file reconciliation, never registry edits.

    def set_ram_ceiling(self, byte_count: Optional[int]):
        """Trusted main-selected global epoch; never supplied by renderer data."""
        with self._transaction() as db:
            if byte_count is None:
                db.execute("DELETE FROM policy WHERE key='ram'")
            elif type(byte_count) is int and byte_count >= 0:
                db.execute("INSERT OR REPLACE INTO policy VALUES('ram',?)", (byte_count,))
            else:
                raise ValueError("shared RAM ceiling is invalid")

    @staticmethod
    def _retire_sampled_ram(db, observed_ns, verified, *, owner=None, pids=None):
        if not verified or type(observed_ns) is not int or observed_ns < 0:
            return
        where = "kind='ram' AND state='allocated' AND committed<=?"
        parameters = [observed_ns]
        if owner is not None:
            where += " AND owner=?"; parameters.append(owner)
        if pids is None:
            # Compatibility for an explicitly verified legacy whole-app sample.
            db.execute("DELETE FROM leases WHERE " + where, parameters)
            return
        if (not isinstance(pids, (tuple, list)) or len(pids) > 32768
                or any(type(pid) is not int or not 0 < pid <= 0xFFFFFFFF for pid in pids)):
            raise ValueError("sampled RAM process identities are invalid")
        # Bounded parameter batches avoid platform-specific SQLite IN limits.
        db.executemany("DELETE FROM leases WHERE " + where + " AND pid=?",
                       ((*parameters, pid) for pid in set(pids)))

    def _reconcile(self, db, *, observed_ns: Optional[int] = None, verified: bool = False, file_limit: int = 0, owner: Optional[str] = None, after_identity: str = "",
                   observed_pids=None, global_observed_ns=None, global_verified=False, global_observed_pids=None):
        self._retire_sampled_ram(db, observed_ns, verified, owner=owner, pids=observed_pids)
        if global_verified:
            # A local brain sample cannot retire another live owner's escrow.
            # Global retirement additionally requires its actual sampled PIDs.
            self._retire_sampled_ram(db, global_observed_ns, True,
                                     pids=() if global_observed_pids is None else global_observed_pids)
        for (pid,) in db.execute("SELECT DISTINCT pid FROM leases WHERE kind='ram'").fetchall():
            if not self.process_alive(pid):
                db.execute("DELETE FROM leases WHERE kind='ram' AND pid=?", (pid,))
        for (pid,) in db.execute("SELECT DISTINCT pid FROM leases WHERE kind='spill' AND held=1").fetchall():
            if not self.process_alive(pid):
                db.execute("UPDATE leases SET held=0 WHERE kind='spill' AND pid=?", (pid,))
        # Missing paths alone are not proof for a hardlinked identity: inspect
        # every registered alias before retiring the single charged backing.
        query = "SELECT identity,bytes,path FROM files WHERE identity>?"
        parameters = [after_identity]
        if owner is not None:
            query += " AND identity IN (SELECT identity FROM leases WHERE owner=?)"; parameters.append(owner)
        query += " ORDER BY identity LIMIT ?"; parameters.append(max(0, int(file_limit)))
        continuation = after_identity
        for identity, _bytes, path in db.execute(query, parameters):
            continuation = identity
            if self._native_media_protected(db, identity=identity): continue
            publications, invalid_publication = [], False
            for (raw,) in db.execute("SELECT publication FROM leases WHERE identity=? AND publication IS NOT NULL", (identity,)):
                try: binding = self._publication_data(raw)
                except ValueError:
                    invalid_publication = True
                    break
                if not self._publication_parent_current(binding):
                    invalid_publication = True
                    break
                publications.append(binding)
            if invalid_publication: continue  # Unknown/corrupt/moved parent is not deletion.
            aliases = chain((row[0] for row in db.execute("SELECT path FROM leases WHERE identity=?", (identity,))), (path,),
                (value for record in publications for value in (record["temporary"], record["target"]) if value))
            present, uncertain = None, False
            for candidate in aliases:
                if not candidate: continue
                state = self._alias_state(candidate, identity)
                if state == 1:
                    for record in publications:
                        if candidate in (record["temporary"], record["target"]) and not self._publication_file_current(record, candidate):
                            state = -1
                if state == 1:
                    present = candidate
                    break
                uncertain |= state < 0
            held = db.execute("SELECT 1 FROM leases WHERE identity=? AND held=1 LIMIT 1", (identity,)).fetchone()
            if present is None and not uncertain and not held and not self._drive_unavailable(db, identity=identity):
                self._bump_spill(db, -_bytes)
                db.execute("DELETE FROM files WHERE identity=?", (identity,))
                db.execute("DELETE FROM leases WHERE identity=?", (identity,))
            elif present is not None and not held:
                if present != path: db.execute("UPDATE files SET path=? WHERE identity=?", (present, identity))
                for token, pid, named in db.execute("SELECT token,pid,path FROM leases WHERE identity=?", (identity,)).fetchall():
                    if not self.process_alive(pid) and self._alias_state(named, identity) != 1:
                        # Dead publications no longer rename. Expose only the
                        # actual known inode to the existing orphan collector.
                        db.execute("UPDATE leases SET path=? WHERE token=?", (present, token))
        for token, pid, path, promised, pool_id, raw in db.execute("SELECT token,pid,path,bytes,pool_id,publication FROM leases WHERE kind='spill' AND state='pending'").fetchall():
            if self._native_media_protected(db, token=token): continue
            if not self.process_alive(pid):
                if raw is not None:
                    try: binding = self._publication_data(raw)
                    except ValueError: continue
                    # No payload byte is written before the created-inode
                    # transaction moves this row to allocated/prepared.
                    if (binding["phase"] == "uncreated" and self._publication_parent_current(binding)
                            and not Path(binding["target"]).exists()):
                        db.execute("DELETE FROM leases WHERE token=?", (token,))
                    continue  # A future target is never pending-file authority.
                if self._drive_unavailable(db, pool_id=pool_id):
                    continue
                if path and Path(path).exists():
                    self._adopt_pending_file(db, token, Path(path), promised)
                elif not self._drive_unavailable(db, pool_id=pool_id):
                    db.execute("DELETE FROM leases WHERE token=?", (token,))
        return continuation

    def reconcile_owner(self, owner: Optional[str] = None, *, max_entries: int = 256, after_identity: str = ""):
        with self._transaction() as db:
            continuation = self._reconcile(db, owner=owner, file_limit=max_entries, after_identity=after_identity)
            return {**self._status(db), "nextIdentity": continuation if continuation != after_identity else None}

    @staticmethod
    def _adopt_pending_file(db, token, path, promised, *, _publication=None):
        if _publication is None: stat = path.stat()
        else:
            _publication.require_created_temporary()
            if Path(path).absolute() != _publication.temporary:
                raise ValueError("publication cannot adopt an arbitrary backing name")
            stat = _publication._original()
        identity = "%d:%d" % (stat.st_dev, stat.st_ino)
        physical = int(stat.st_blocks) * 512 if hasattr(stat, "st_blocks") else stat.st_size
        allocated = max(stat.st_size, physical, promised)
        prior = db.execute("SELECT bytes,pool_group FROM files WHERE identity=?", (identity,)).fetchone()
        previous = prior[0] if prior else 0
        SharedResourceLedger._bump_spill(db, max(allocated, previous) - previous)
        pool = db.execute("SELECT pool_group FROM leases WHERE token=?", (token,)).fetchone()
        group = prior[1] if prior and prior[1] is not None else pool[0] if pool else None
        db.execute("INSERT OR REPLACE INTO files(identity,bytes,path,pool_group,physical) VALUES(?,?,?,?,?)",
                   (identity, max(allocated, previous), str(path), group, physical))
        db.execute("UPDATE leases SET state='allocated',bytes=0,identity=?,pool_group=? WHERE token=?", (identity, group, token))

    @staticmethod
    def _alias_state(path, identity):
        if not path: return 0
        try: info = Path(path).lstat()
        except FileNotFoundError: return 0
        except InterruptedError: raise
        except OSError: return -1
        if (not stat_module.S_ISREG(info.st_mode) or stat_module.S_ISLNK(info.st_mode)
                or info.st_nlink != 1
                or int(getattr(info, "st_file_attributes", 0)) & 0x400
                or "%d:%d" % (info.st_dev, info.st_ino) != identity): return -1
        return 1

    @staticmethod
    def _custody_identity(info):
        birth = getattr(info, "st_birthtime_ns", None)
        if birth is None and hasattr(info, "st_birthtime"): birth = int(info.st_birthtime * 1e9)
        return [info.st_dev, info.st_ino, birth]

    @staticmethod
    def _publication_data(raw):
        try:
            if type(raw) is not str or len(raw) > 262144: raise ValueError()
            value = json.loads(raw)
            if (type(value) is not dict or set(value) != {"version", "phase", "parent", "parentIdentity", "temporary", "target", "fileIdentity", "expectedBytes"}
                    or type(value["version"]) is not int or value["version"] != 1 or value["phase"] not in {"uncreated", "prepared", "complete"}
                    or type(value["expectedBytes"]) is not int or value["expectedBytes"] < 0): raise ValueError()
            for key in ("parent", "target"):
                if type(value[key]) is not str or not Path(value[key]).is_absolute(): raise ValueError()
            if Path(value["target"]).parent != Path(value["parent"]): raise ValueError()
            for key in ("parentIdentity", "fileIdentity"):
                data = value[key]
                if data is None and key == "fileIdentity" and value["phase"] == "uncreated": continue
                if (type(data) is not list or len(data) != 3 or any(type(item) is not int or item < 0 for item in data[:2])
                        or data[2] is not None and (type(data[2]) is not int or data[2] < 0)): raise ValueError()
            temporary = value["temporary"]
            if temporary is None:
                if value["phase"] != "uncreated": raise ValueError()
            elif (type(temporary) is not str or Path(temporary).parent != Path(value["parent"])
                    or not Path(temporary).name.startswith(Path(value["target"]).name + ".")
                    or not temporary.endswith(".tmp")): raise ValueError()
            return value
        except (ValueError, TypeError, OSError): raise ValueError("invalid private file publication custody") from None

    @classmethod
    def _publication_parent_current(cls, binding):
        try: info = Path(binding["parent"]).lstat()
        except InterruptedError: raise
        except OSError: return False
        return (stat_module.S_ISDIR(info.st_mode) and not stat_module.S_ISLNK(info.st_mode)
            and not int(getattr(info, "st_file_attributes", 0)) & 0x400
            and cls._custody_identity(info) == binding["parentIdentity"])

    @classmethod
    def _publication_file_current(cls, binding, path):
        try: info = Path(path).lstat()
        except InterruptedError: raise
        except OSError: return False
        return (binding["fileIdentity"] is not None and stat_module.S_ISREG(info.st_mode) and info.st_nlink == 1
            and not int(getattr(info, "st_file_attributes", 0)) & 0x400
            and cls._custody_identity(info) == binding["fileIdentity"] and info.st_size <= binding["expectedBytes"])

    @staticmethod
    def _publication_record(publication, phase):
        return dict(version=1, phase=phase, parent=str(publication.path.parent), parentIdentity=list(publication.parent_identity),
            temporary=None if publication.temporary is None else str(publication.temporary), target=str(publication.path),
            fileIdentity=None if publication.identity is None else list(publication.identity), expectedBytes=publication.expected_write_bytes)

    def begin_file_publication(self, token, publication):
        from .bounded_tensor_io import _OwnedTensorPublication
        if (type(publication) is not _OwnedTensorPublication or self.pid != os.getpid()
                or not publication.claimed or publication.create_attempted or publication.closed):
            raise ValueError("file publication requires its actual original pre-create holder")
        publication._parent_current()
        record = self._publication_record(publication, "uncreated")
        with self._transaction() as db:
            row = db.execute("SELECT kind,state,pid,session,path,publication,bytes FROM leases WHERE token=?", (token,)).fetchone()
            if (row is None or row[:4] != ("spill", "pending", self.pid, self.session)
                    or row[4] is not None and Path(row[4]).absolute() != publication.path
                    or self._native_media_protected(db, token=token)):
                raise ValueError("file publication cannot borrow another original reservation")
            record["expectedBytes"] = row[6]
            if row[5] is not None and self._publication_data(row[5]) != record:
                raise ValueError("file publication cannot replace another custody epoch")
            db.execute("UPDATE leases SET publication=? WHERE token=?", (json.dumps(record, separators=(",", ":")), token))

    def prepare_file_publication(self, token, publication):
        from .bounded_tensor_io import _OwnedTensorPublication
        if type(publication) is not _OwnedTensorPublication or self.pid != os.getpid():
            raise ValueError("file publication requires its actual live writer/token process")
        publication.require_created_temporary()
        info = publication._original(); identity = "%d:%d" % (info.st_dev, info.st_ino)
        with self._transaction() as db:
            row = db.execute("SELECT owner,kind,state,bytes,pid,session,path,identity,held,pool_group,publication FROM leases WHERE token=?", (token,)).fetchone()
            if (row is None or row[1] != "spill" or row[4:6] != (self.pid, self.session)
                    or self._native_media_protected(db, token=token)
                    or row[6] is not None and Path(row[6]).absolute() not in (publication.path, publication.temporary)):
                raise ValueError("file publication changed its original spill token/owner/binding")
            previous = self._publication_data(row[10])
            if (previous["parentIdentity"] != list(publication.parent_identity) or previous["target"] != str(publication.path)
                    or previous["expectedBytes"] < publication.expected_write_bytes):
                raise ValueError("created publication changed its original durable parent/target")
            if row[2] == "pending":
                if previous["phase"] != "uncreated" or previous["fileIdentity"] is not None or previous["temporary"] is not None:
                    raise ValueError("created publication changed its actual pre-create reservation epoch")
                if publication.expected_write_bytes > row[3]:
                    raise SharedQuotaPause("file publication exceeds its actual prepaid write bound", self._status(db))
                prior = db.execute("SELECT pool_group FROM files WHERE identity=?", (identity,)).fetchone()
                if prior and prior[0] is not None and row[9] is not None and prior[0] != row[9]:
                    raise ValueError("created file publication conflicts with its original physical pool")
                promised = row[3]
                self._adopt_pending_file(db, token, publication.temporary, promised, _publication=publication)
                record = self._publication_record(publication, "prepared")
                db.execute("UPDATE leases SET path=?,held=1,publication=? WHERE token=?",
                    (str(publication.path), json.dumps(record, separators=(",", ":")), token))
            else:
                stored = db.execute("SELECT bytes,path FROM files WHERE identity=?", (identity,)).fetchone()
                if (row[2] != "allocated" or row[7:9] != (identity, 1) or stored is None
                        or stored[0] < publication.expected_write_bytes or Path(stored[1]).absolute() != publication.temporary):
                    raise ValueError("file publication retry lost its original inode/promise/aliases")
                promised = stored[0]
        publication.require_created_temporary()
        return promised

    def finish_file_publication(self, token, publication):
        from .bounded_tensor_io import _OwnedTensorPublication
        if type(publication) is not _OwnedTensorPublication or self.pid != os.getpid():
            raise ValueError("file publication finish requires its actual live original writer")
        publication.require_published()
        info = publication._original(); identity = "%d:%d" % (info.st_dev, info.st_ino)
        physical = info.st_blocks * 512 if hasattr(info, "st_blocks") else info.st_size
        with self._transaction() as db:
            row = db.execute("SELECT kind,state,pid,session,identity,held,path,publication FROM leases WHERE token=?", (token,)).fetchone()
            prior = db.execute("SELECT bytes,pool_group FROM files WHERE identity=?", (identity,)).fetchone()
            if (row is None or row[:6] != ("spill", "allocated", self.pid, self.session, identity, 1)
                    or Path(row[6]).absolute() not in (publication.path, publication.temporary) or prior is None
                    or self._native_media_protected(db, token=token)):
                raise ValueError("file publication finish changed its original lease/inode")
            publication.require_published()
            binding = self._publication_data(row[7])
            if binding["fileIdentity"] != list(publication.identity) or not self._publication_parent_current(binding):
                raise ValueError("completed publication changed its durable actual parent/inode")
            other = db.execute("SELECT 1 FROM leases WHERE identity=? AND token<>? LIMIT 1", (identity, token)).fetchone()
            allocated = max(prior[0], physical) if other else physical
            additional = max(0, allocated - prior[0])
            if additional:
                status = self._status(db)
                if status["physicalSpillUsageBytes"] + status["pendingSpillBytes"] + additional > status["largestConfiguredPoolBytes"]:
                    raise SharedQuotaPause("actual publication allocation exceeds original shared pool", status)
                if prior[1] is not None:
                    drive = self._drive_status(db, prior[1])
                    if drive["chargedBytes"] + drive["pendingBytes"] + additional > drive["largestConfiguredPoolBytes"]:
                        raise SharedQuotaPause("actual publication allocation exceeds its selected physical pool", drive)
            self._bump_spill(db, allocated - prior[0])
            db.execute("UPDATE files SET bytes=?,physical=?,path=? WHERE identity=?", (allocated, physical, str(publication.path), identity))
            record = self._publication_record(publication, "complete")
            db.execute("UPDATE leases SET path=?,publication=? WHERE token=?",
                (str(publication.path), json.dumps(record, separators=(",", ":")), token))
        publication.require_published()
        return physical

    def retire_file_publication(self, token, publication):
        from .bounded_tensor_io import _OwnedTensorPublication
        if (type(publication) is not _OwnedTensorPublication or not publication.closed
                or not publication.data_retired or self.pid != os.getpid()):
            raise ValueError("file publication retirement requires its actual completed file-close fate")
        with self._transaction() as db:
            row = db.execute("SELECT kind,pid,session,publication FROM leases WHERE token=?", (token,)).fetchone()
            if row is None: return
            if row[:3] != ("spill", self.pid, self.session): raise ValueError("file retirement changed its actual reservation process")
            if row[3] is None: return
            binding = self._publication_data(row[3])
            if (binding["target"] != str(publication.path) or binding["parentIdentity"] != list(publication.parent_identity)
                    or binding["fileIdentity"] is not None and binding["fileIdentity"] != list(publication.identity)):
                raise ValueError("file retirement changed its durable original custody")
            db.execute("UPDATE leases SET publication=NULL WHERE token=?", (token,))

    def file_publication_cleanup_allowed(self, token, path, *, require_publication=False):
        with self._transaction() as db:
            row = db.execute("SELECT pid,identity,publication FROM leases WHERE token=?", (token,)).fetchone()
            if row is None: return False
            if row[2] is None: return not require_publication
            try: binding = self._publication_data(row[2])
            except ValueError: return False
            if (self.process_alive(row[0]) or binding["phase"] == "uncreated" or not self._publication_parent_current(binding)
                    or str(Path(path).absolute()) not in (binding["temporary"], binding["target"])
                    or not self._publication_file_current(binding, path)):
                return False
            for named in (binding["temporary"], binding["target"]):
                if named and Path(named) != Path(path):
                    try: Path(named).lstat()
                    except FileNotFoundError: pass
                    except InterruptedError: raise
                    except OSError: return False
                    else: return False
            return True

    @staticmethod
    def _drive_unavailable(db, *, identity=None, pool_id=None):
        ids = {pool_id} if pool_id is not None else set()
        if identity is not None:
            ids.update(row[0] for row in db.execute("SELECT DISTINCT pool_id FROM leases WHERE identity=? AND pool_id IS NOT NULL", (identity,)))
        for selected in ids:
            grant = db.execute("SELECT path,device,inode,backing_path,backing_device,backing_inode FROM drive_pools WHERE pool_id=?", (selected,)).fetchone()
            if grant is None:
                return True
            try:
                for path, device, inode in (grant[:3], grant[3:]):
                    value = Path(path).lstat()
                    if (not stat_module.S_ISDIR(value.st_mode) or stat_module.S_ISLNK(value.st_mode)
                            or int(getattr(value, "st_file_attributes", 0)) & 0x400
                            or (str(value.st_dev), str(value.st_ino)) != (device, inode)):
                        return True
            except OSError:
                return True
        return False

    def _status(self, db, owner=None):
        pool = int(db.execute("SELECT COALESCE(MAX(pool),0) FROM owners").fetchone()[0])
        disk = int(db.execute("SELECT bytes FROM policy WHERE key='spill_used'").fetchone()[0])
        pending_disk = int(db.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='spill' AND state='pending'").fetchone()[0])
        ram = int(db.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram'").fetchone()[0])
        root_ram = db.execute("SELECT bytes FROM policy WHERE key='ram'").fetchone()
        owner_ram = db.execute("SELECT ram FROM owners WHERE owner=?", (owner,)).fetchone() if owner is not None else None
        owner_escrow = int(db.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND owner=?", (owner,)).fetchone()[0]) if owner is not None else None
        return {"largestConfiguredPoolBytes": pool, "physicalSpillUsageBytes": disk, "pendingSpillBytes": pending_disk,
            "ramEscrowBytes": ram, "globalRamCeilingBytes": root_ram[0] if root_ram else None,
            "ownerRamEscrowBytes": owner_escrow, "ownerRamCeilingBytes": owner_ram[0] if owner_ram else None,
            "spillQuotaOvercommitted": disk + pending_disk > pool,
            "atomicReservations": True, "hardRssIsolation": False,
            "spillUsageBasis": "physical-blocks-or-larger-mutable-sparse-promise",
            "fileIdentityBasis": "device-inode; unverified-COW-sharing-counted-conservatively"}

    def status(self, *, observed_ns: Optional[int] = None, verified: bool = False, owner=None,
               observed_pids=None, global_observed_ns=None, global_verified=False, global_observed_pids=None):
        with self._transaction() as db:
            self._reconcile(db, observed_ns=observed_ns, verified=verified, owner=owner, observed_pids=observed_pids,
                global_observed_ns=global_observed_ns, global_verified=global_verified, global_observed_pids=global_observed_pids)
            return self._status(db, owner)

    def reserve(self, owner: str, kind: str, byte_count: int, *, ram_budget_bytes: Optional[int] = None,
                observed_ram_bytes: Optional[int] = None, observed_ns: Optional[int] = None, verified: bool = False,
                separate_ram_scopes: bool = False, observed_pids=None, global_observed_ram_bytes=None,
                global_observed_ns=None, global_verified=False, global_observed_pids=None):
        if kind not in {"ram", "spill"} or type(byte_count) is not int or byte_count < 0:
            raise ValueError("invalid shared resource reservation")
        token = uuid.uuid4().hex
        # The same return object must already exist before a transaction can
        # publish its token. A Python allocation failure cannot strand a new
        # committed escrow before the caller receives its original owner.
        lease = SharedAllocationLease(self, token, kind)
        with self._transaction() as db:
            self._reconcile(db, observed_ns=observed_ns, verified=verified, owner=owner if separate_ram_scopes else None,
                observed_pids=observed_pids, global_observed_ns=global_observed_ns,
                global_verified=global_verified, global_observed_pids=global_observed_pids)
            status = self._status(db, owner)
            if db.execute("SELECT 1 FROM owners WHERE owner=?", (owner,)).fetchone() is None:
                raise SharedQuotaPause("shared resource owner is not registered", status)
            if kind == "ram":
                if (not verified or type(observed_ram_bytes) is not int or observed_ram_bytes < 0
                        or type(ram_budget_bytes) is not int or ram_budget_bytes < 0):
                    raise SharedQuotaPause("shared RAM admission has no verified residency/ceiling", status)
                own_limit = status["ownerRamCeilingBytes"]
                limit = min(ram_budget_bytes, own_limit) if own_limit is not None else ram_budget_bytes
                if separate_ram_scopes:
                    global_limit = status["globalRamCeilingBytes"]
                    if (type(own_limit) is not int or type(global_limit) is not int or not global_verified
                            or type(global_observed_ram_bytes) is not int or global_observed_ram_bytes < observed_ram_bytes):
                        raise SharedQuotaPause("separate RAM admission requires registered owner and verified global scope/ceiling", status)
                    if observed_ram_bytes + status["ownerRamEscrowBytes"] + byte_count > limit:
                        raise SharedQuotaPause("atomic per-owner RAM reservation exceeds selected ceiling", status)
                    if global_observed_ram_bytes + status["ramEscrowBytes"] + byte_count > global_limit:
                        raise SharedQuotaPause("atomic global RAM reservation exceeds selected app ceiling", status)
                else:
                    if status["globalRamCeilingBytes"] is not None:
                        limit = min(limit, status["globalRamCeilingBytes"])
                    if observed_ram_bytes + status["ramEscrowBytes"] + byte_count > limit:
                        raise SharedQuotaPause("atomic shared RAM reservation exceeds selected ceiling", status)
            elif status["physicalSpillUsageBytes"] + status["pendingSpillBytes"] + byte_count > status["largestConfiguredPoolBytes"]:
                raise SharedQuotaPause("atomic shared spill reservation exceeds largest configured pool", status)
            db.execute("INSERT INTO leases(token,owner,kind,bytes,state,pid,session,committed,identity,path) VALUES(?,?,?,?,?,?,?,?,?,?)", (token, owner, kind, byte_count, "pending", self.pid, self.session, None, None, None))
        return lease

    @staticmethod
    def _device_tables(db):
        present = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name IN ('active_runtime_devices','active_runtime_ram')")}
        return present == {"active_runtime_devices", "active_runtime_ram"}

    @staticmethod
    def _valid_device_grant(grant):
        safe = (1 << 53) - 1
        identifier = lambda value: type(value) is str and 0 < len(value) <= 256 and not any(ord(char) < 32 for char in value)
        execution = grant.get("execution_device")
        vulkan = (type(execution) is str and re.fullmatch(r"vulkan:(?!0{32}$)[a-f0-9]{32}", execution) is not None
            and grant.get("device_id") == execution and grant.get("memory_group_id") in (execution, "ram:system"))
        graph_npu = (type(execution) is str and re.fullmatch(r"graphnpu:(?:intel|amd|qualcomm):(?:0|[1-9][0-9]*)", execution) is not None
            and grant.get("device_id") == execution and grant.get("memory_group_id") == "ram:system")
        valid_execution = (execution == "mps" or type(execution) is str
            and re.fullmatch(r"(?:cuda|xpu|npu|tpu|lpu):(?:0|[1-9][0-9]*)", execution) is not None or vulkan or graph_npu)
        digest = grant.get("selection_sha256")
        return (all(identifier(grant.get(name)) for name in ("owner", "device_id", "memory_group_id", "session"))
            and valid_execution and type(grant.get("ceiling")) is int and 0 <= grant["ceiling"] <= safe
            and type(grant.get("shared_with_ram")) is int and grant["shared_with_ram"] in (0, 1)
            and (grant["memory_group_id"] == "ram:system") == bool(grant["shared_with_ram"])
            and type(grant.get("epoch")) is int and grant["epoch"] > 0
            and type(grant.get("pid")) is int and 0 < grant["pid"] <= 0xffffffff
            and type(digest) is str and len(digest) == 64 and all(char in "0123456789abcdef" for char in digest))

    @staticmethod
    def _device_grants(db, *, owner=None, execution_device=None):
        if not SharedResourceLedger._device_tables(db): return ()
        sql = """SELECT d.owner,d.device_id,d.execution_device,d.memory_group_id,d.ceiling,
            d.shared_with_ram,d.epoch,d.pid,d.session,d.selection_sha256
            FROM active_runtime_devices d JOIN active_runtime_ram r
            ON r.owner=d.owner AND r.epoch=d.epoch AND r.pid=d.pid AND r.session=d.session"""
        parameters, filters = [], []
        if owner is not None: filters.append("d.owner=?"); parameters.append(owner)
        if execution_device is not None: filters.append("d.execution_device=?"); parameters.append(execution_device)
        if filters: sql += " WHERE " + " AND ".join(filters)
        names = ("owner", "device_id", "execution_device", "memory_group_id", "ceiling", "shared_with_ram",
            "epoch", "pid", "session", "selection_sha256")
        return tuple(dict(zip(names, row)) for row in db.execute(sql, parameters))

    def _reconcile_device_leases(self, db):
        # An epoch/selection change is not proof that old tensors disappeared.
        # Only actual process death retires foreign storage-lifetime custody.
        for pid, session in db.execute("SELECT DISTINCT pid,session FROM ultra_device_leases").fetchall():
            if not self.process_alive(pid):
                db.execute("DELETE FROM ultra_device_leases WHERE pid=? AND session=?", (pid, session))
        for pid, session in db.execute("SELECT DISTINCT pid,session FROM ultra_device_samples").fetchall():
            if not self.process_alive(pid):
                db.execute("DELETE FROM ultra_device_samples WHERE pid=? AND session=?", (pid, session))
                db.execute("DELETE FROM native_device_module_tracking WHERE pid=? AND session=?", (pid, session))
        db.execute("DELETE FROM optional_device_read_envelopes WHERE token NOT IN (SELECT token FROM ultra_device_leases)")

    @staticmethod
    def _device_usage(db, owner, group):
        total, pending = db.execute("SELECT COALESCE(SUM(bytes),0),COALESCE(SUM(CASE WHEN state='pending' THEN COALESCE(promise_bytes,bytes) ELSE 0 END),0) FROM ultra_device_leases WHERE memory_group_id=?", (group,)).fetchone()
        own = db.execute("SELECT COALESCE(SUM(bytes),0) FROM ultra_device_leases WHERE owner=? AND memory_group_id=?", (owner, group)).fetchone()[0]
        read_envelopes = db.execute("""SELECT COALESCE(SUM(COALESCE(l.promise_bytes,l.bytes)),0)
            FROM ultra_device_leases l JOIN optional_device_read_envelopes r ON r.token=l.token
            WHERE l.owner=? AND l.memory_group_id=? AND l.state='pending'""", (owner, group)).fetchone()[0]
        return {"memoryGroupId": group, "ownerDeviceBytes": own, "groupDeviceBytes": total,
            "ownerReadEnvelopeBytes": read_envelopes,
            "groupPendingDeviceBytes": pending, "atomicDeviceReservations": True,
            "deviceUsageBasis": "pending-promises-and-retained-storage-lifetimes", "osPhysicalReservation": False}

    def device_grant(self, owner, execution_device):
        """Read one exact main-issued selection; never mint or enlarge it."""
        with self._transaction() as db:
            grants = self._device_grants(db, owner=owner, execution_device=execution_device)
            if len(grants) != 1 or not self._valid_device_grant(grants[0]):
                raise SharedQuotaPause("device admission requires one current main-issued runtime grant",
                    {"owner": owner, "executionDevice": execution_device, "deviceGrantVerified": False})
            return dict(grants[0])

    def reserve_device(self, owner, execution_device, byte_count, *, observe):
        """Atomically admit from a main grant and an actual in-transaction probe.

        ``observe(grant)`` is a trusted host-only, ledger-free hardware probe.
        The fresh observation occurs while this transaction serializes pending
        promises. Old bound lifetimes stay charged across selection changes.
        """
        if (type(owner) is not str or not owner or type(byte_count) is not int
                or not 0 <= byte_count <= (1 << 53) - 1 or not callable(observe)):
            raise ValueError("invalid atomic device allocation request")
        token = uuid.uuid4().hex
        with self._transaction() as db:
            self._reconcile_device_leases(db)
            grants = self._device_grants(db, owner=owner, execution_device=execution_device)
            if len(grants) != 1 or not self._valid_device_grant(grants[0]):
                raise SharedQuotaPause("device allocation has no exact active main runtime grant",
                    {"owner": owner, "executionDevice": execution_device, "deviceGrantVerified": False})
            grant = grants[0]
            if db.execute("SELECT 1 FROM owners WHERE owner=?", (owner,)).fetchone() is None:
                raise SharedQuotaPause("device allocation owner is not registered", {"owner": owner})
            observation = observe(dict(grant))
            expected_backend = "mps" if execution_device == "mps" else execution_device.split(":", 1)[0]
            if (type(observation) is not dict or observation.get("deviceId") != grant["device_id"]
                    or observation.get("executionDevice") != execution_device
                    or observation.get("memoryGroupId") != grant["memory_group_id"]
                    or observation.get("backend") != expected_backend
                    or observation.get("sharedWithRam") is not bool(grant["shared_with_ram"])
                    or observation.get("enabled") is not True or observation.get("capacityMeasured") is not True
                    or observation.get("nativeComputeSupported") is not True
                    or any(type(observation.get(name)) is not int or observation[name] < 0
                        for name in ("ceilingBytes", "liveCeilingBytes", "remainingBytes"))):
                raise SharedQuotaPause("device allocation has no matching verified hardware observation",
                    {"owner": owner, "executionDevice": execution_device, "deviceGrantVerified": True})
            usage = self._device_usage(db, owner, grant["memory_group_id"])
            group_grants = self._device_grants(db)
            group_ceiling = max((entry["ceiling"] for entry in group_grants
                if self._valid_device_grant(entry) and entry["memory_group_id"] == grant["memory_group_id"]), default=0)
            own_ceiling = min(grant["ceiling"], observation["ceilingBytes"], observation["liveCeilingBytes"])
            status = {**observation, **usage, "mainDeviceCeilingBytes": grant["ceiling"],
                "groupDeviceCeilingBytes": group_ceiling, "deviceGrantVerified": True,
                "grantEpoch": grant["epoch"], "selectionSha256": grant["selection_sha256"]}
            if (usage["ownerDeviceBytes"] + byte_count > own_ceiling
                    or usage["groupDeviceBytes"] + byte_count > group_ceiling
                    or usage["groupPendingDeviceBytes"] + byte_count > observation["remainingBytes"]):
                raise SharedQuotaPause("atomic device reservation exceeds its selected owner/group/physical room", status)
            # Never commit a promise without a return owner. Construction can
            # fail under memory pressure; let the original transaction roll back.
            lease = SharedDeviceAllocationLease(self, token, grant)
            db.execute("INSERT INTO ultra_device_leases(token,owner,device_id,execution_device,memory_group_id,bytes,state,pid,session,epoch,selection_sha256) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (token, owner, grant["device_id"], execution_device, grant["memory_group_id"], byte_count,
                    "pending", self.pid, self.session, grant["epoch"], grant["selection_sha256"]))
        return lease

    @staticmethod
    def _sample_device_allocator(db, pid, session, group, observation):
        used = observation.get("allocatedBytes") if type(observation) is dict else None
        if (type(used) is not int or not 0 <= used <= (1 << 53) - 1
                or observation.get("capacityMeasured") is not True
                or observation.get("memoryGroupId") != group):
            raise SharedQuotaPause("actual device allocator residency is unavailable", {"memoryGroupId": group})
        db.execute("INSERT OR REPLACE INTO ultra_device_samples VALUES(?,?,?,?,?)",
            (pid, session, group, used, time.time_ns()))
        return used

    @staticmethod
    def _allocator_usage(db, group):
        samples = {(pid, session): count for pid, session, count in
            db.execute("SELECT pid,session,bytes FROM ultra_device_samples WHERE memory_group_id=?", (group,))}
        lifetimes = {(pid, session): (bound, pending) for pid, session, bound, pending in db.execute(
            "SELECT pid,session,COALESCE(SUM(CASE WHEN state='bound' THEN bytes ELSE 0 END),0),COALESCE(SUM(CASE WHEN state='pending' THEN COALESCE(promise_bytes,bytes) ELSE 0 END),0) FROM ultra_device_leases WHERE memory_group_id=? GROUP BY pid,session", (group,))}
        return sum(max(samples.get(key, 0), lifetimes.get(key, (0, 0))[0]) + lifetimes.get(key, (0, 0))[1]
            for key in samples.keys() | lifetimes.keys())

    def reserve_device_allocation(self, owner, execution_device, byte_count, *, observe, apply_limit,
                                  maximum_growth_bytes, byte_storage=False, read_only_envelope=False,
                                  shared_ram_escrow=None, _receipt=None):
        """Persist a full bounded allocator-growth envelope BEFORE allocation.

        A four-byte Tensor may allocate an allocator slab. The envelope and
        process allocator cap cover that possible growth until a fresh bind
        atomically replaces it with actual allocator residency. Lost binding
        acknowledgement retains the durable envelope, not a guessed overhead.
        Explicit byte-storage admission accepts a verified tensor-storage
        interface, never relabels it as native packed computation. Tagged
        zero-output optional read allowances remain fully charged but do not
        globally serialize another owner's otherwise-fitting allocation.
        """
        if (type(byte_count) is not int or not 0 <= byte_count <= (1 << 53) - 1
                or type(maximum_growth_bytes) is not int or not 0 <= maximum_growth_bytes <= (1 << 53) - 1
                or not callable(observe) or not callable(apply_limit) or type(byte_storage) is not bool
                or type(read_only_envelope) is not bool
                or shared_ram_escrow is not None and (not byte_storage or type(shared_ram_escrow) is not SharedAllocationLease
                    or shared_ram_escrow.ledger is not self or shared_ram_escrow.kind != "ram")
                or _receipt is not None and (type(_receipt) is not _DeviceReservationReceipt or _receipt.issued is not None)
                or read_only_envelope and (not byte_storage or byte_count != 0
                    or re.fullmatch(r"(?:xpu|npu|tpu|lpu):[0-9]+", execution_device) is None)):
            raise ValueError("invalid actual device allocator envelope request")
        token, pause, grant, envelope = uuid.uuid4().hex, None, None, 0
        with self._transaction() as db:
            self._reconcile_device_leases(db)
            grants = self._device_grants(db, owner=owner, execution_device=execution_device)
            if len(grants) != 1 or not self._valid_device_grant(grants[0]):
                raise SharedQuotaPause("actual device allocation requires its current main-issued grant", {"owner": owner})
            grant = grants[0]
            observation = observe(dict(grant))
            shared_transport = (byte_storage and shared_ram_escrow is not None
                and observation.get("backend") == execution_device.split(":", 1)[0]
                and observation.get("backend") in {"cuda", "xpu", "npu", "tpu", "lpu"}
                and observation.get("tensorStorageSupported") is True
                and observation.get("sharedWithRam") is True and bool(grant["shared_with_ram"])
                and grant["memory_group_id"] == "ram:system"
                and re.fullmatch(r"(?:cuda|xpu|npu|tpu|lpu):[0-9]+", execution_device) is not None)
            if shared_ram_escrow is not None and not shared_transport:
                raise SharedQuotaPause("RAM transport escrow cannot authorize an unverified/foreign shared GPU", {"owner": owner})
            if shared_transport:
                db.execute("DELETE FROM projection_ram_escrows WHERE ram_token NOT IN (SELECT token FROM leases)")
                escrow = db.execute("SELECT owner,kind,state,bytes,pid,session FROM leases WHERE token=?",
                    (shared_ram_escrow.token,)).fetchone()
                if (escrow != (owner, "ram", "pending", maximum_growth_bytes, self.pid, self.session)
                        or db.execute("SELECT 1 FROM projection_ram_escrows WHERE ram_token=?", (shared_ram_escrow.token,)).fetchone()):
                    raise SharedQuotaPause("shared accelerator transport needs its exact unused current RAM growth escrow", {"owner": owner})
            eligible = (shared_transport or observation.get("retainedStorageSupported") is True
                and observation.get("backend") == execution_device.split(":", 1)[0]
                and observation.get("sharedWithRam") is False
                and re.fullmatch(r"(?:cuda|xpu|npu|tpu|lpu):[0-9]+", execution_device) is not None) if byte_storage else observation.get("nativeComputeSupported") is True
            if (observation.get("deviceId") != grant["device_id"] or observation.get("executionDevice") != execution_device
                    or observation.get("memoryGroupId") != grant["memory_group_id"]
                    or observation.get("enabled") is not True or not eligible
                    or observation.get("sharedWithRam") is not bool(grant["shared_with_ram"])):
                raise SharedQuotaPause("actual device allocator observation differs from its main-issued grant", {"owner": owner})
            used = self._sample_device_allocator(db, self.pid, self.session, grant["memory_group_id"], observation)
            usage = self._device_usage(db, owner, grant["memory_group_id"])
            accounted = self._allocator_usage(db, grant["memory_group_id"])
            group_ceiling = max((entry["ceiling"] for entry in self._device_grants(db)
                if self._valid_device_grant(entry) and entry["memory_group_id"] == grant["memory_group_id"]), default=0)
            ceiling, remaining = observation.get("ceilingBytes"), observation.get("remainingBytes")
            if type(ceiling) is not int or type(remaining) is not int or min(ceiling, remaining) < 0:
                raise SharedQuotaPause("actual allocator ceiling/room is unverified", usage)
            own_pending = db.execute("""SELECT 1 FROM ultra_device_leases l
                WHERE l.pid=? AND l.session=? AND l.memory_group_id=? AND l.state='pending'
                AND NOT(EXISTS(SELECT 1 FROM optional_device_read_envelopes r WHERE r.token=l.token)
                    AND (l.owner<>? OR ?)) LIMIT 1""",
                (self.pid, self.session, grant["memory_group_id"], owner, int(read_only_envelope))).fetchone()
            retained_read = db.execute("""SELECT COALESCE(SUM(COALESCE(l.promise_bytes,l.bytes)),0)
                FROM ultra_device_leases l JOIN optional_device_read_envelopes r ON r.token=l.token
                WHERE l.pid=? AND l.session=? AND l.memory_group_id=? AND l.state='pending'""",
                (self.pid, self.session, grant["memory_group_id"])).fetchone()[0]
            envelope = max(0, min(maximum_growth_bytes, group_ceiling - accounted,
                min(grant["ceiling"], ceiling) - used, remaining - usage["groupPendingDeviceBytes"]))
            if read_only_envelope:
                envelope = min(envelope, max(0, min(grant["ceiling"], ceiling)
                    - usage["ownerDeviceBytes"] - usage["ownerReadEnvelopeBytes"]))
                if usage["ownerReadEnvelopeBytes"]:
                    # Same-owner bounded read windows serialize through the
                    # actual byte owner and reuse its already charged margin.
                    envelope = 0
            # Reusing an already-reserved pool may need no allocator growth.
            reusable = max(0, observation.get("reusableAllocatorBytes", 0))
            if (own_pending is not None or usage["ownerDeviceBytes"] + usage["ownerReadEnvelopeBytes"] + byte_count > min(grant["ceiling"], ceiling)
                    or byte_count > envelope + reusable):
                pause = SharedQuotaPause("actual device allocation awaits its main-granted allocator/RAM envelope",
                    {**observation, **usage, "groupAllocatorAccountedBytes": accounted, "groupDeviceCeilingBytes": group_ceiling})
            else:
                limit_grant = dict(grant)
                if retained_read:
                    limit_grant.update(process_allocator_ceiling=group_ceiling, retained_read_envelope_bytes=retained_read)
                try: apply_limit(limit_grant, used + retained_read + envelope)
                except BaseException as error: pause = error
                if pause is None:
                    # Prepare the exact return owner and probe before SQL
                    # publication, including the optional linked escrow rows.
                    lease = SharedDeviceAllocationLease(self, token, grant)
                    lease.observer = lambda: observe(dict(grant))
                    lease.allocator_envelope_bytes = envelope
                    db.execute("INSERT INTO ultra_device_leases VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                        (token, owner, grant["device_id"], execution_device, grant["memory_group_id"], byte_count,
                            "pending", self.pid, self.session, grant["epoch"], grant["selection_sha256"], envelope))
                    if shared_transport:
                        db.execute("INSERT INTO projection_ram_escrows VALUES(?,?)", (shared_ram_escrow.token, token))
                    if read_only_envelope:
                        db.execute("INSERT INTO optional_device_read_envelopes VALUES(?)", (token,))
        if pause is not None: raise pause
        if _receipt is not None:
            _receipt.issued = lease
        return lease

    def bind_device(self, token, *, observe=None):
        """Confirm actual storage exists; retain its full lifetime byte charge."""
        with self._transaction() as db:
            row = db.execute("SELECT pid,session,memory_group_id FROM ultra_device_leases WHERE token=?", (token,)).fetchone()
            if row is None or row[:2] != (self.pid, self.session):
                raise ValueError("device storage binding has no exact local lease owner")
            if observe is not None: self._sample_device_allocator(db, self.pid, self.session, row[2], observe())
            db.execute("UPDATE ultra_device_leases SET state='bound',promise_bytes=0 WHERE token=?", (token,))

    def release_device(self, token, *, observe=None):
        with self._transaction() as db:
            row = db.execute("SELECT pid,session,memory_group_id FROM ultra_device_leases WHERE token=?", (token,)).fetchone()
            if row is None: return
            if row[:2] != (self.pid, self.session):
                raise ValueError("device storage release has a foreign process/session")
            if observe is not None: self._sample_device_allocator(db, self.pid, self.session, row[2], observe())
            db.execute("DELETE FROM ultra_device_leases WHERE token=?", (token,))
            db.execute("DELETE FROM optional_device_read_envelopes WHERE token=?", (token,))

    def process_read_allocator_floor(self, owner, execution_device, *, observed_allocated_bytes):
        """Retained read headroom for process-wide SDK-cap restoration only."""
        if type(observed_allocated_bytes) is not int or observed_allocated_bytes < 0:
            raise ValueError("allocator read floor requires actual process usage")
        with self._transaction() as db:
            self._reconcile_device_leases(db)
            grants = self._device_grants(db, owner=owner, execution_device=execution_device)
            if len(grants) != 1 or not self._valid_device_grant(grants[0]):
                return None
            group = grants[0]["memory_group_id"]
            held = db.execute("""SELECT COALESCE(SUM(COALESCE(l.promise_bytes,l.bytes)),0)
                FROM ultra_device_leases l JOIN optional_device_read_envelopes r ON r.token=l.token
                WHERE l.pid=? AND l.session=? AND l.memory_group_id=? AND l.state='pending'""",
                (self.pid, self.session, group)).fetchone()[0]
            if not held:
                return None
            ceiling = max((entry["ceiling"] for entry in self._device_grants(db)
                if self._valid_device_grant(entry) and entry["memory_group_id"] == group), default=0)
            return {"minimumProcessCeilingBytes": observed_allocated_bytes + held,
                "mainProcessCeilingBytes": ceiling, "retainedReadEnvelopeBytes": held}

    def device_status(self, owner, memory_group_id):
        with self._transaction() as db:
            self._reconcile_device_leases(db)
            return {**self._device_usage(db, owner, memory_group_id),
                "groupAllocatorAccountedBytes": self._allocator_usage(db, memory_group_id)}

    def record_device_sample(self, memory_group_id, *, observe):
        """Refresh only this actual process's allocator custody, not a grant."""
        if not callable(observe): raise TypeError("actual allocator sample requires its host probe")
        with self._transaction() as db:
            return self._sample_device_allocator(db, self.pid, self.session, memory_group_id, observe())

    @staticmethod
    def _device_process_frame(db, owner):
        """Read Main's current custody atomically, never invent a member."""
        session = os.environ.get("OMNI_MEMORY_OWNER_SESSION")
        if (os.environ.get("OMNI_MEMORY_OWNER_SCOPE") != "brain-worker-family"
                or os.environ.get("OMNI_MEMORY_BRAIN_OWNER_ID") != owner
                or not isinstance(session, str) or not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", session)):
            raise ValueError("GPU family accounting requires its trusted Main session and actor")
        row = db.execute("SELECT main_pid,collection_sequence,payload_sha256 FROM managed_process_sessions WHERE session=?", (session,)).fetchone()
        if (row is None or type(row[0]) is not int or row[0] <= 0 or type(row[1]) is not int or row[1] <= 0
                or not isinstance(row[2], str) or not re.fullmatch(r"[0-9a-f]{64}", row[2])):
            raise ValueError("GPU family accounting has no current Main custody frame")
        if os.environ.get("OMNI_MEMORY_OWNER_PID") != str(row[0]):
            raise ValueError("GPU family accounting changed its trusted Main root")
        if db.execute("SELECT 1 FROM managed_process_owners WHERE session=? AND owner=?", (session, owner)).fetchone() is None:
            raise ValueError("GPU family actor was not explicitly prepared by Main")
        members = db.execute("SELECT pid,birth FROM managed_process_inventory WHERE session=? AND owner=? ORDER BY pid LIMIT 32769",
            (session, owner)).fetchall()
        from managed_memory_inventory import valid_birth, valid_pid
        if (not members or len(members) > 32768 or any(not valid_pid(pid) or not valid_birth(birth) for pid, birth in members)
                or len({pid for pid, _birth in members}) != len(members)):
            raise ValueError("GPU family process membership is missing, duplicated or invalid")
        signature = hashlib.sha256(json.dumps(members, separators=(",", ":")).encode("ascii")).hexdigest()
        return {"mainSession": session, "mainPid": row[0], "actor": owner,
            "inventorySequence": row[1], "inventorySha256": row[2], "membershipSha256": signature,
            "members": [{"pid": pid, "birthToken": birth} for pid, birth in members]}

    def _device_process_birth(self):
        # Capture the real current incarnation once. A recycled PID cannot
        # publish under an older Main row merely because its number matches.
        if self.pid != os.getpid():
            raise ValueError("GPU process reporting cannot impersonate another PID")
        cached = getattr(self, "_device_process_birth_cache", None)
        if cached is None:
            cached = _DEVICE_PROCESS_BIRTH.get((self.pid, self.session))
            if cached is None:
                from managed_memory_inventory import observe_managed_memory
                frame = observe_managed_memory(self.pid, required_pids=(self.pid,))
                cached = frame.rows[self.pid].birth_token
                # The daemon and ResourcePolicy hold separate ledger objects.
                # Share only this actual OS-issued process incarnation, never
                # a device grant/usage reading or a brain/model object.
                _DEVICE_PROCESS_BIRTH[self.pid, self.session] = cached
            self._device_process_birth_cache = cached
        return cached

    def process_device_grants(self, owner):
        """Existing grants for this actual reporter; not an allocation API."""
        birth = self._device_process_birth()
        with self._transaction() as db:
            frame = self._device_process_frame(db, owner)
            if {row["pid"]: row["birthToken"] for row in frame["members"]}.get(self.pid) != birth:
                raise ValueError("GPU reporter is not in its current Main-owned process incarnation")
            result = []
            for grant in self._device_grants(db, owner=owner):
                if not self._valid_device_grant(grant) or grant["session"] != frame["mainSession"] or grant["pid"] != frame["mainPid"]:
                    raise ValueError("GPU reporter found a foreign or stale Main device grant")
                uuid_match = re.fullmatch(r"cuda:(GPU-[0-9a-fA-F-]{36})", grant["device_id"])
                result.append({**grant, "deviceId": grant["device_id"], "executionDevice": grant["execution_device"],
                    "memoryGroupId": grant["memory_group_id"],
                    **({"physicalDeviceUuid": uuid_match[1]} if uuid_match else {})})
            return result

    def record_process_device_sample(self, owner, observation, *, expected_grant, native_reservation_counter=None):
        """Publish this process's exact-scope fresh sample under Main custody."""
        from device_usage_scope import device_usage_source_kind
        required = {"deviceId", "executionDevice", "memoryGroupId", "allocatedBytes", "observedNs", "usageScope", "measurementVerified"}
        if (type(observation) is not dict or set(observation) != required
                or observation["usageScope"] != device_usage_source_kind(observation["executionDevice"])
                or observation["measurementVerified"] is not True
                or type(observation["allocatedBytes"]) is not int or not 0 <= observation["allocatedBytes"] <= (1 << 53) - 1
                or type(observation["observedNs"]) is not int):
            raise ValueError("Device process report needs exact fresh scope-correct observations")
        if native_reservation_counter is not None and (type(native_reservation_counter) is not int
                or not 0 <= native_reservation_counter <= (1 << 53) - 1
                or observation["usageScope"] != "process-driver"
                or re.fullmatch(r"cuda:[0-9]+", observation["executionDevice"]) is None):
            raise ValueError("Native allocator reservation counter must match its actual CUDA/HIP driver report")
        birth, now = self._device_process_birth(), self.now_ns()
        if not 0 <= now - observation["observedNs"] <= 1_000_000_000:
            raise ValueError("GPU process report is stale or from a future clock")
        with self._transaction() as db:
            frame = self._device_process_frame(db, owner)
            if {row["pid"]: row["birthToken"] for row in frame["members"]}.get(self.pid) != birth:
                raise ValueError("GPU process report lost its exact Main-owned incarnation")
            grants = self._device_grants(db, owner=owner, execution_device=observation["executionDevice"])
            if len(grants) != 1 or not self._valid_device_grant(grants[0]):
                raise ValueError("GPU process report has no current Main device grant")
            grant = grants[0]
            if (type(expected_grant) is not dict or any(expected_grant.get(key) != value for key, value in grant.items())
                    or grant["session"] != frame["mainSession"] or grant["pid"] != frame["mainPid"]
                    or observation["deviceId"] != grant["device_id"] or observation["memoryGroupId"] != grant["memory_group_id"]):
                raise ValueError("GPU process report changed its captured device selection")
            prior = db.execute("SELECT observed_ns FROM process_device_samples WHERE main_session=? AND owner=? AND pid=? AND device_id=?",
                (frame["mainSession"], owner, self.pid, grant["device_id"])).fetchone()
            if prior is not None and observation["observedNs"] < prior[0]:
                raise ValueError("An older GPU process sample cannot replace a newer reading")
            db.execute("INSERT OR REPLACE INTO process_device_samples VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                frame["mainSession"], owner, self.pid, birth, grant["device_id"], grant["execution_device"], grant["memory_group_id"],
                observation["allocatedBytes"], observation["observedNs"], frame["inventorySequence"], frame["inventorySha256"],
                frame["membershipSha256"], grant["epoch"], grant["selection_sha256"], observation["usageScope"]))
            if native_reservation_counter is not None:
                db.execute("DELETE FROM process_device_reservation_counters WHERE observed_ns<?", (now - 1_000_000_000,))
                db.execute("INSERT OR REPLACE INTO process_device_reservation_counters VALUES(?,?,?,?,?,?,?)", (
                    frame["mainSession"], owner, self.pid, grant["device_id"], observation["observedNs"],
                    observation["allocatedBytes"], native_reservation_counter))
            # A loaded native module can outlive the brain's operation and
            # Torch cache. Fresh daemon driver samples reconcile that actual
            # process lifetime, including decreases after real cache release.
            # Do not change the pre-existing allocator-only path of processes
            # that never loaded an optional native module.
            if (observation["usageScope"] == "process-driver"
                    and db.execute("SELECT 1 FROM native_device_module_tracking WHERE pid=? AND session=? AND memory_group_id=?",
                        (self.pid, self.session, grant["memory_group_id"])).fetchone() is not None):
                prior = db.execute("SELECT observed_ns FROM ultra_device_samples WHERE pid=? AND session=? AND memory_group_id=?",
                    (self.pid, self.session, grant["memory_group_id"])).fetchone()
                if prior is None or prior[0] <= observation["observedNs"]:
                    db.execute("INSERT OR REPLACE INTO ultra_device_samples VALUES(?,?,?,?,?)",
                        (self.pid, self.session, grant["memory_group_id"], observation["allocatedBytes"], observation["observedNs"]))

    def mark_native_device_module(self, token, *, expected_grant, ram_token, minimum_ram_bytes):
        """Lifetime telemetry tag under an existing live allocation, no grant."""
        with self._transaction() as db:
            row = db.execute("SELECT owner,device_id,execution_device,memory_group_id,pid,session,epoch,selection_sha256 FROM ultra_device_leases WHERE token=?",
                (token,)).fetchone()
            fields = ("owner", "device_id", "execution_device", "memory_group_id", "pid", "session", "epoch", "selection_sha256")
            if (row is None or row[4:6] != (self.pid, self.session) or type(expected_grant) is not dict
                    or any(expected_grant.get(key) != value for key, value in zip(fields[:4] + fields[6:], row[:4] + row[6:]))
                    or re.fullmatch(r"(?:cuda:[0-9]+|mps)", row[2]) is None):
                raise ValueError("native module tracking requires its original actual process/device allocation")
            ram = db.execute("SELECT owner,kind,state,bytes,pid,session FROM leases WHERE token=?", (ram_token,)).fetchone()
            if (type(minimum_ram_bytes) is not int or minimum_ram_bytes <= 0 or ram is None
                    or ram[:3] != (row[0], "ram", "pending") or ram[3] < minimum_ram_bytes
                    or ram[4:] != (self.pid, self.session)):
                raise ValueError("native module mapping needs its original pending host-RAM envelope")
            linked = db.execute("SELECT device_token FROM projection_ram_escrows WHERE ram_token=?", (ram_token,)).fetchone()
            if linked is not None and linked != (token,):
                raise ValueError("native module host envelope belongs to another actual device allocation")
            db.execute("INSERT OR IGNORE INTO projection_ram_escrows VALUES(?,?)", (ram_token, token))
            db.execute("INSERT OR IGNORE INTO native_device_module_tracking VALUES(?,?,?)", (self.pid, self.session, row[3]))

    def process_device_reservation_sample(self, owner, execution_device, *, expected_grant=None, minimum_ns=0):
        """Bounded read-only access to a daemon-issued current-PID receipt.

        No driver/OS probe, write transaction or busy wait is performed. This
        may safely be used by an existing allocation transaction's observer:
        Readers see the last committed report; unavailable/busy is unknown.
        This is a current-process receipt, not complete-family coverage.
        """
        if (self.pid != os.getpid() or type(minimum_ns) is not int or minimum_ns < 0
                or type(execution_device) is not str or re.fullmatch(r"cuda:[0-9]+", execution_device) is None
                or expected_grant is not None and type(expected_grant) is not dict):
            raise ValueError("Native module receipt needs its actual current CUDA/HIP process")
        session = os.environ.get("OMNI_MEMORY_OWNER_SESSION")
        birth = getattr(self, "_device_process_birth_cache", None) or _DEVICE_PROCESS_BIRTH.get((self.pid, self.session))
        if (os.environ.get("OMNI_MEMORY_OWNER_SCOPE") != "brain-worker-family"
                or os.environ.get("OMNI_MEMORY_BRAIN_OWNER_ID") != owner
                or type(session) is not str or type(birth) is not str):
            raise ValueError("Native module receipt needs Main's actual actor/process custody")
        db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=0, isolation_level=None)
        try:
            db.execute("BEGIN")
            main = db.execute("SELECT main_pid,collection_sequence,payload_sha256 FROM managed_process_sessions WHERE session=?",
                (session,)).fetchone()
            member = db.execute("SELECT birth FROM managed_process_inventory WHERE session=? AND owner=? AND pid=? LIMIT 2",
                (session, owner, self.pid)).fetchall()
            if (main is None or type(main[0]) is not int or main[0] <= 0 or type(main[1]) is not int or main[1] <= 0
                    or type(main[2]) is not str or re.fullmatch(r"[0-9a-f]{64}", main[2]) is None
                    or os.environ.get("OMNI_MEMORY_OWNER_PID") != str(main[0])
                    or member != [(birth,)] or db.execute("SELECT 1 FROM managed_process_owners WHERE session=? AND owner=?",
                        (session, owner)).fetchone() is None):
                raise ValueError("Native module receipt lost its Main-owned PID/birth")
            grants = self._device_grants(db, owner=owner, execution_device=execution_device)
            if (len(grants) != 1 or not self._valid_device_grant(grants[0]) or grants[0]["session"] != session
                    or grants[0]["pid"] != main[0] or expected_grant is not None
                    and any(expected_grant.get(key) != value for key, value in grants[0].items())):
                raise ValueError("Native module receipt lost its captured Main device grant")
            grant = grants[0]
            row = db.execute("""SELECT s.birth,s.bytes,s.observed_ns,s.inventory_sequence,s.inventory_sha256,
                s.epoch,s.selection_sha256,s.source_kind,c.reservation_counter,s.execution_device,s.memory_group_id
                FROM process_device_samples s JOIN process_device_reservation_counters c
                ON c.main_session=s.main_session AND c.owner=s.owner AND c.pid=s.pid AND c.device_id=s.device_id
                AND c.observed_ns=s.observed_ns AND c.driver_bytes=s.bytes
                WHERE s.main_session=? AND s.owner=? AND s.pid=? AND s.device_id=?""",
                (session, owner, self.pid, grant["device_id"])).fetchone()
            now = self.now_ns()
            if (row is None or row[0] != birth or type(row[1]) is not int or not 0 <= row[1] <= (1 << 53) - 1
                    or type(row[2]) is not int or not minimum_ns <= row[2] <= now or now - row[2] > 1_000_000_000
                    or type(row[3]) is not int or not 0 < row[3] <= main[1] or row[3] == main[1] and row[4] != main[2]
                    or row[5] != grant["epoch"] or row[6] != grant["selection_sha256"] or row[7] != "process-driver"
                    or type(row[8]) is not int or not 0 <= row[8] <= (1 << 53) - 1
                    or row[9] != execution_device or row[10] != grant["memory_group_id"]):
                raise ValueError("Native module driver/counter receipt is absent, stale or incompatible")
            return {"grant": dict(grant), "deviceId": grant["device_id"], "executionDevice": execution_device,
                "memoryGroupId": grant["memory_group_id"], "allocatedBytes": row[1], "observedNs": row[2],
                "nativeReservationCounter": row[8], "usageScope": "process-driver"}
        finally:
            db.close()

    def device_family_usage(self, owner, execution_device, *, expected_grant, expected_inventory_sequence, expected_owned_pids):
        """Exact live-family coverage, outside allocator-ledger callbacks."""
        from .device_family_accounting import measure_family_device_usage
        with self._transaction() as db:
            frame = self._device_process_frame(db, owner)
            if (frame["inventorySequence"] != expected_inventory_sequence
                    or tuple(sorted(expected_owned_pids)) != tuple(row["pid"] for row in frame["members"])):
                raise ValueError("GPU family membership changed since the verified host observation")
            grants = self._device_grants(db, owner=owner, execution_device=execution_device)
            if len(grants) != 1 or not self._valid_device_grant(grants[0]) or grants[0] != expected_grant:
                raise ValueError("GPU family admission changed its captured Main grant")
            names = ("mainSession", "actor", "pid", "birthToken", "deviceId", "executionDevice", "memoryGroupId",
                "allocatedBytes", "observedNs", "inventorySequence", "inventorySha256", "membershipSha256",
                "grantEpoch", "selectionSha256", "sourceKind")
            rows = db.execute("""SELECT s.* FROM process_device_samples s JOIN managed_process_inventory m
                ON m.session=s.main_session AND m.owner=s.owner AND m.pid=s.pid
                WHERE s.main_session=? AND s.owner=? AND s.device_id=? LIMIT 32769""",
                (frame["mainSession"], owner, grants[0]["device_id"])).fetchall()
            reports = [dict(zip(names, row)) for row in rows]
            return measure_family_device_usage(frame, grants[0], reports, (), owner=owner,
                expected_inventory_sequence=expected_inventory_sequence, now_ns=self.now_ns())

    @staticmethod
    def _require_retired_projection_escrow(db, token):
        if db.execute("SELECT 1 FROM projection_ram_escrows r JOIN ultra_device_leases d ON d.token=r.device_token WHERE r.ram_token=?", (token,)).fetchone():
            raise SharedQuotaPause("shared accelerator storage still owns its original RAM growth escrow", {"recoverable": True})

    def shrink_pending_ram(self, token, byte_count):
        """Release only a proved-unused part of this process's RAM promise."""
        if type(byte_count) is not int or not 0 <= byte_count <= (1 << 53) - 1:
            raise ValueError("RAM promise shrink requires a nonnegative exact byte inventory")
        with self._transaction() as db:
            self._require_retired_projection_escrow(db, token)
            row = db.execute("SELECT kind,state,bytes,pid,session FROM leases WHERE token=?", (token,)).fetchone()
            if (row is None or row[:2] != ("ram", "pending") or row[3:] != (self.pid, self.session)
                    or byte_count > row[2]):
                raise ValueError("RAM promise shrink has no exact local pending allocation or would increase it")
            db.execute("UPDATE leases SET bytes=? WHERE token=?", (byte_count, token))

    def _partition_pending_ram(self, token, allocated_token, expected, materialized, pending):
        """Publish a completed sibling without releasing the original live scratch."""
        if (type(token) is not str or type(allocated_token) is not str or token == allocated_token
                or len(allocated_token) != 32 or any(c not in "0123456789abcdef" for c in allocated_token)
                or any(type(size) is not int or not 0 < size < (1 << 53) for size in (expected, materialized, pending))
                or materialized + pending > expected):
            raise ValueError("RAM reservation partition needs its exact local bounded allocation")
        with self._transaction() as db:
            self._require_retired_projection_escrow(db, token)
            row = db.execute("SELECT owner,kind,state,bytes,pid,session FROM leases WHERE token=?", (token,)).fetchone()
            if row is None or row[1:] != ("ram", "pending", expected, self.pid, self.session) or self.pid != os.getpid():
                raise ValueError("RAM reservation partition lost its original pending owner or size")
            db.execute("INSERT INTO leases(token,owner,kind,bytes,state,pid,session,committed,identity,path) "
                "VALUES(?,?, 'ram', ?, 'allocated', ?, ?, ?, NULL, NULL)",
                (allocated_token, row[0], materialized, self.pid, self.session, self.now_ns()))
            db.execute("UPDATE leases SET bytes=? WHERE token=?", (pending, token))

    def _split_pending_ram(self, token, child, parent_bytes, child_bytes):
        """Separate two original live storage lifetimes without new RAM admission."""
        if (type(token) is not str or type(child) is not str or token == child
                or len(child) != 32 or any(c not in "0123456789abcdef" for c in child)
                or any(type(size) is not int or size <= 0 for size in (parent_bytes, child_bytes))
                or parent_bytes + child_bytes >= (1 << 53)):
            raise ValueError("pending RAM split requires its exact bounded storage inventory")
        with self._transaction() as db:
            self._require_retired_projection_escrow(db, token)
            row = db.execute("SELECT owner,kind,state,bytes,pid,session FROM leases WHERE token=?", (token,)).fetchone()
            if (self.pid != os.getpid() or row is None
                    or row[1:] != ("ram", "pending", parent_bytes + child_bytes, self.pid, self.session)):
                raise ValueError("pending RAM split lost its original local peak grant")
            db.execute("INSERT INTO leases(token,owner,kind,bytes,state,pid,session,committed,identity,path) "
                "VALUES(?,?, 'ram', ?, 'pending', ?, ?, NULL, NULL, NULL)",
                (child, row[0], child_bytes, self.pid, self.session))
            db.execute("UPDATE leases SET bytes=? WHERE token=?", (parent_bytes, token))

    def authorized_drive_pools(self, owner: str):
        """Read main-issued local grants; config/imported strings are not grants."""
        with self._transaction() as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute("SELECT p.* FROM drive_pools p JOIN drive_access a USING(pool_id) WHERE a.owner=?", (owner,))]

    def drive_cleanup_candidates(self, owner, *, after_token="", limit=128):
        with self._transaction() as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute("SELECT l.token,l.pid,l.path,l.identity,l.pool_id FROM leases l JOIN drive_access a ON a.pool_id=l.pool_id WHERE a.owner=? AND l.kind='spill' AND l.path IS NOT NULL AND l.token>? "
                "AND NOT EXISTS(SELECT 1 FROM native_media_data_retention n WHERE n.token=l.token OR n.identity=l.identity) ORDER BY l.token LIMIT ?",
                (owner, after_token, max(1, min(128, int(limit)))))]

    def drive_backing_has_live_owner(self, token):
        with self._transaction() as db:
            row = db.execute("SELECT pid,identity FROM leases WHERE token=?", (token,)).fetchone()
            if row is None:
                return True
            pids = {row[0]}
            if row[1] is not None:
                pids.update(value[0] for value in db.execute("SELECT pid FROM leases WHERE identity=?", (row[1],)))
            # A reused live PID conservatively keeps the file. Never infer
            # process death from an observation timeout or lease age.
            return any(self.process_alive(pid) for pid in pids)

    @staticmethod
    def _native_media_protected(db, *, token=None, identity=None):
        # Protection is only deletion/accounting custody, never read/compute
        # permission or invented liveness. Malformed rows retain, not grant.
        return db.execute("SELECT 1 FROM native_media_data_retention n WHERE n.token=? OR n.identity=? OR n.token IN "
            "(SELECT token FROM leases WHERE identity=?) LIMIT 1", (token, identity, identity)).fetchone() is not None

    def native_media_data_protected(self, token):
        """Deletion-protection probe ONLY; not an owner/read/liveness grant."""
        with self._transaction() as db:
            identity = db.execute("SELECT identity FROM leases WHERE token=?", (token,)).fetchone()
            return self._native_media_protected(db, token=token, identity=None if identity is None else identity[0])

    def native_media_data_record(self, census, ordinal, *, expected=None, original=False):
        """Bounded DATA lookup; it issues no old lease, read or Source grant.

        The actual file-source census separately requires CURRENT local folder
        access and exact no-follow FD identity before consuming any bytes.
        """
        from .ultra_inherited_imagination_files import _PendingImaginationCensus, _PENDING_CENSUSES
        if type(census) is not _PendingImaginationCensus or census not in _PENDING_CENSUSES:
            raise TypeError("native retained DATA census needs its actual immutable file-source owner")
        record = census.require_external_context(self)
        if type(ordinal) is not int or ordinal not in census.storage_rows:
            raise ValueError("native retained DATA has no original declared ordinal")
        columns = ("token", "owner", "operation_id", "intent_sha256", "namespace", "ordinal", "role", "pool_id", "path", "directory_dev", "directory_ino", "identity", "state")
        sizes_sql = "SELECT " + ",".join("LENGTH(CAST(" + name + " AS BLOB))" for name in columns) + \
            " FROM native_media_data_retention WHERE owner=? AND operation_id=? AND ordinal=? LIMIT 2"
        arguments = record["rootBrainId"], record["operationId"], ordinal
        with self._transaction() as db:
            lengths = db.execute(sizes_sql, arguments).fetchall()
        if len(lengths) > 1: raise ValueError("native retained DATA has conflicting original ordinal custody")
        if not lengths:
            if not original and expected is not None: raise ValueError("native retained DATA lost its original accounting record")
            return None
        lengths = lengths[0]
        if not original:
            if expected is None or lengths != tuple(None if value is None else len(str(value).encode("utf-8")) for value in expected):
                raise ValueError("native retained DATA changed after its original census")
        else:
            census._admit(8192 + sum(value or 0 for value in lengths) * 24, "pending media original retained backing descriptor")
        census.require_external_context(self)
        with self._transaction() as db:
            if db.execute(sizes_sql, arguments).fetchall() != [lengths]:
                raise ValueError("native retained DATA descriptor changed across catalog admission")
            value = db.execute("SELECT " + ",".join(columns) + " FROM native_media_data_retention WHERE owner=? AND operation_id=? AND ordinal=?", arguments).fetchone()
        if not original and value != expected: raise ValueError("native retained DATA replaced its original accounting record")
        return value

    @staticmethod
    def _native_media_row(db, token, base, *, alternate_path=None):
        columns = ("token", "owner", "operation_id", "intent_sha256", "namespace", "ordinal", "role", "pool_id", "path", "directory_dev", "directory_ino", "identity", "state")
        sizes = db.execute("SELECT " + ",".join("LENGTH(CAST(" + name + " AS BLOB))" for name in columns)
            + " FROM native_media_data_retention WHERE token=?", (token,)).fetchone()
        if sizes is None: return None
        for index, expected in enumerate(base):
            allowed = {None if expected is None else len(str(expected).encode("utf-8"))}
            if index == 8 and alternate_path is not None: allowed.add(len(str(alternate_path).encode("utf-8")))
            if sizes[index] not in allowed: raise ValueError("native retained DATA row changed its bounded original descriptor")
        if sizes[11] is not None and not 3 <= sizes[11] <= 128 or sizes[12] not in (5, 8):
            raise ValueError("native retained DATA identity/fate has an unsupported extent")
        return db.execute("SELECT " + ",".join(columns) + " FROM native_media_data_retention WHERE token=?", (token,)).fetchone()

    def prepare_native_media_data(self, registration):
        from .ultra_inherited_imagination_job import require_native_media_storage_registration
        registration = require_native_media_storage_registration(registration)
        registration.effects.require_storage_context()
        quota, base = registration.accounting_binding()
        if quota.ledger is not self: raise ValueError("native DATA reservation belongs to another actual ledger")
        with self._transaction() as db:
            lease = db.execute("SELECT owner,kind,pid,session,pool_id,path FROM leases WHERE token=?", (quota.token,)).fetchone()
            if lease != (base[1], "spill", self.pid, self.session, base[7], base[8]):
                raise ValueError("native DATA reservation lost its exact original lease/current local owner")
            prior = self._native_media_row(db, quota.token, base)
            if prior is not None:
                if prior[:11] != base or prior[12] not in ("prepared", "bound"):
                    raise ValueError("native DATA reservation conflicts with its original retained row")
                return
            db.execute("INSERT INTO native_media_data_retention VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (*base, None, "prepared"))

    def bind_native_media_data(self, registration):
        from .ultra_inherited_imagination_job import require_native_media_storage_registration
        registration = require_native_media_storage_registration(registration)
        registration.effects.require_storage_context()
        quota, base = registration.accounting_binding()
        handle = registration.handle
        if quota.ledger is not self or handle is None or handle.closed or registration.file_identity is None:
            raise ValueError("native DATA bind has no actual opened original file")
        opened, named = os.fstat(handle.fileno()), registration.path.lstat()
        expected = "%d:%d" % registration.file_identity
        if (not stat_module.S_ISREG(named.st_mode) or stat_module.S_ISLNK(named.st_mode) or opened.st_nlink != 1
                or (opened.st_dev, opened.st_ino) != registration.file_identity
                or (named.st_dev, named.st_ino) != registration.file_identity):
            raise ValueError("native DATA bind changed its actual original FD/name identity")
        with self._transaction() as db:
            prior = self._native_media_row(db, quota.token, base)
            if prior is None or prior[:11] != base or prior[11] not in (None, expected):
                raise ValueError("native DATA bind has no matching original prepared reservation")
            db.execute("UPDATE native_media_data_retention SET identity=?,state='bound' WHERE token=?", (expected, quota.token))

    def rebind_native_media_data(self, registration, old_path):
        from .ultra_inherited_imagination_job import require_native_media_storage_registration
        registration = require_native_media_storage_registration(registration)
        quota, base = registration.accounting_binding()
        transition = registration._rename_origin
        if quota.ledger is not self or transition is None or transition[:2] != (Path(old_path), registration.path):
            raise ValueError("native DATA rename has no original typed metadata transition")
        old_base = (*base[:8], str(old_path), *base[9:])
        with self._transaction() as db:
            prior = self._native_media_row(db, quota.token, old_base, alternate_path=registration.path)
            if prior is None or prior[:11] not in (old_base, base) or prior[11] != "%d:%d" % registration.file_identity:
                raise ValueError("native DATA rename cannot rebaseline its original token/inode")
            db.execute("UPDATE native_media_data_retention SET path=? WHERE token=?", (str(registration.path), quota.token))

    def retire_native_media_data(self, registration, fate):
        from .ultra_inherited_imagination_job import require_native_media_storage_registration, require_native_media_storage_terminal
        registration = require_native_media_storage_registration(registration)
        terminal_kind = require_native_media_storage_terminal(registration, fate)
        quota, base = registration.accounting_binding()
        if quota.ledger is not self: raise ValueError("native DATA retirement belongs to another original ledger")
        if registration.role != "artifact" and not (registration.role == "descriptor" and terminal_kind == "discard") and registration.path.exists():
            raise ValueError("native DATA protection cannot retire before actual original backing removal")
        with self._transaction() as db:
            prior = self._native_media_row(db, quota.token, base)
            if prior is None: return  # SAME actual terminal return ACK, not a new quota/source grant.
            identity = None if registration.file_identity is None else "%d:%d" % registration.file_identity
            if prior[:11] != base or prior[11] not in (None, identity):
                raise ValueError("native DATA retirement changed its original retained identity")
            db.execute("DELETE FROM native_media_data_retention WHERE token=?", (quota.token,))

    @staticmethod
    def _drive_status(db, group):
        ceiling = int(db.execute("SELECT COALESCE(MAX(l.ceiling),0) FROM drive_limits l JOIN drive_pools p USING(pool_id) JOIN owners o ON o.owner=l.owner WHERE p.physical_group=?", (group,)).fetchone()[0])
        used, promised = db.execute("SELECT COALESCE(SUM(bytes),0),COALESCE(SUM(MAX(0,bytes-physical)),0) FROM files f WHERE pool_group=? OR (pool_group IS NULL AND EXISTS(SELECT 1 FROM spill_volumes v WHERE v.physical_group=? AND v.device=substr(f.identity,1,instr(f.identity,':')-1)))", (group, group)).fetchone()
        # Unbound old-path pending writes have not proved their physical group
        # yet; reserve them conservatively until bind_path observes a directory.
        pending = db.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE (pool_group=? OR pool_group IS NULL) AND kind='spill' AND state='pending'", (group,)).fetchone()[0]
        return {"physicalGroup": group, "largestConfiguredPoolBytes": ceiling,
                "chargedBytes": int(used), "observedAllocatedBytes": int(used) - int(promised),
                "unmaterializedPromiseBytes": int(promised), "pendingBytes": int(pending)}

    def drive_usage(self, owner):
        with self._transaction() as db:
            groups = [row[0] for row in db.execute("SELECT DISTINCT p.physical_group FROM drive_pools p JOIN drive_access a USING(pool_id) WHERE a.owner=? ORDER BY p.physical_group", (owner,))]
            return [self._drive_status(db, group) for group in groups]

    def spill_physical_group(self, device):
        """Read Main's measured identity for a mounted filesystem device."""
        with self._transaction() as db:
            row = db.execute("SELECT physical_group FROM spill_volumes WHERE device=?", (str(device),)).fetchone()
            return None if row is None else row[0]

    def reserve_drive(self, owner, pool_id, byte_count, *, proposed_ceiling, selection_signature,
                      auto_increase, free_bytes, reserve_bytes):
        for value in (byte_count, proposed_ceiling, free_bytes, reserve_bytes):
            if type(value) is not int or value < 0:
                raise ValueError("drive reservations require nonnegative integer bytes")
        token = uuid.uuid4().hex
        with self._transaction() as db:
            self._reconcile(db)
            row = db.execute("SELECT p.physical_group FROM drive_pools p JOIN drive_access a USING(pool_id) JOIN owners o ON o.owner=a.owner WHERE a.owner=? AND p.pool_id=?", (owner, pool_id)).fetchone()
            if row is None:
                raise SharedQuotaPause("selected drive has no local owner authorization", self._status(db))
            previous = db.execute("SELECT ceiling,signature FROM drive_limits WHERE owner=? AND pool_id=?", (owner, pool_id)).fetchone()
            ceiling = proposed_ceiling
            if previous and previous[1] == selection_signature:
                ceiling = max(previous[0], proposed_ceiling) if auto_increase else previous[0]
            db.execute("INSERT OR REPLACE INTO drive_limits VALUES(?,?,?,?)", (owner, pool_id, ceiling, selection_signature))
            group = row[0]
            drive = self._drive_status(db, group)
            global_status = self._status(db)
            if global_status["physicalSpillUsageBytes"] + global_status["pendingSpillBytes"] + byte_count > global_status["largestConfiguredPoolBytes"]:
                raise SharedQuotaPause("atomic shared spill reservation exceeds largest configured pool", global_status)
            if drive["chargedBytes"] + drive["pendingBytes"] + byte_count > drive["largestConfiguredPoolBytes"]:
                raise SharedQuotaPause("selected physical drive pool is full", drive)
            if free_bytes - drive["pendingBytes"] - drive["unmaterializedPromiseBytes"] - byte_count <= reserve_bytes:
                raise SharedQuotaPause("selected drive awaits its free-space reserve", drive)
            db.execute("INSERT INTO leases(token,owner,kind,bytes,state,pid,session,pool_id,pool_group) VALUES(?,?,'spill',?,'pending',?,?,?,?)",
                       (token, owner, byte_count, self.pid, self.session, pool_id, group))
        return SharedAllocationLease(self, token, "spill")

    def extend_open_drive_spill(self, token, owner, pool_id, byte_count, *, proposed_ceiling,
                               selection_signature, auto_increase, free_bytes, reserve_bytes):
        """Grow ONE already-held backing promise before its next writes.

        The original token/inode/owner stays unchanged. Fresh free space and
        other processes' unmaterialized promises are checked atomically with
        the new charge; a preflight followed by a separate commit could race.
        """
        for value in (byte_count, proposed_ceiling, free_bytes, reserve_bytes):
            if type(value) is not int or not 0 <= value <= (1 << 53) - 1:
                raise ValueError("drive promise growth needs exact nonnegative safe bytes")
        with self._transaction() as db:
            self._reconcile(db)
            row = db.execute("SELECT owner,kind,state,pid,session,pool_id,pool_group,identity,path,held "
                "FROM leases WHERE token=?", (token,)).fetchone()
            if (row is None or row[:6] != (owner, "spill", "allocated", self.pid, self.session, pool_id)
                    or not row[9] or row[7] is None or row[8] is None):
                raise ValueError("drive promise growth lost its original open backing lease")
            grant = db.execute("SELECT p.physical_group FROM drive_pools p JOIN drive_access a USING(pool_id) "
                "JOIN owners o ON o.owner=a.owner WHERE a.owner=? AND p.pool_id=?", (owner, pool_id)).fetchone()
            if grant is None or grant[0] != row[6]:
                raise SharedQuotaPause("selected drive no longer authorizes the original backing", self._status(db))
            path = Path(row[8]); observed = path.lstat()
            if path.is_symlink() or not path.is_file() or "%d:%d" % (observed.st_dev, observed.st_ino) != row[7]:
                raise ValueError("drive promise growth refuses a changed original backing inode")
            previous = db.execute("SELECT ceiling,signature FROM drive_limits WHERE owner=? AND pool_id=?", (owner, pool_id)).fetchone()
            ceiling = proposed_ceiling
            if previous and previous[1] == selection_signature:
                ceiling = max(previous[0], proposed_ceiling) if auto_increase else previous[0]
            db.execute("INSERT OR REPLACE INTO drive_limits VALUES(?,?,?,?)", (owner, pool_id, ceiling, selection_signature))
            original = db.execute("SELECT bytes,pool_group FROM files WHERE identity=?", (row[7],)).fetchone()
            if original is None or original[1] != row[6]:
                raise ValueError("drive promise growth lost its actual original file charge")
            physical = int(observed.st_blocks) * 512 if hasattr(observed, "st_blocks") else observed.st_size
            target = max(original[0], byte_count, physical); additional = target - original[0]
            drive, status = self._drive_status(db, row[6]), self._status(db)
            if status["physicalSpillUsageBytes"] + status["pendingSpillBytes"] + additional > status["largestConfiguredPoolBytes"]:
                raise SharedQuotaPause("extended journal exceeds atomic shared spill pool", status)
            if drive["chargedBytes"] + drive["pendingBytes"] + additional > drive["largestConfiguredPoolBytes"]:
                raise SharedQuotaPause("extended journal exceeds its selected physical drive pool", drive)
            if free_bytes - drive["pendingBytes"] - drive["unmaterializedPromiseBytes"] - additional <= reserve_bytes:
                raise SharedQuotaPause("extended journal awaits its selected drive free-space reserve", drive)
            self._bump_spill(db, additional)
            db.execute("UPDATE files SET bytes=?,physical=?,path=? WHERE identity=?", (target, physical, str(path), row[7]))
        return target

    def commit_ram(self, token: str, actual_bytes: Optional[int]):
        with self._transaction() as db:
            self._require_retired_projection_escrow(db, token)
            row = db.execute("SELECT bytes FROM leases WHERE token=? AND kind='ram'", (token,)).fetchone()
            if row is None:
                return
            if actual_bytes is not None and (type(actual_bytes) is not int or not 0 <= actual_bytes <= row[0]):
                raise ValueError("RAM allocation cannot exceed its atomic reservation")
            db.execute("UPDATE leases SET state='allocated',bytes=?,committed=? WHERE token=?", (row[0] if actual_bytes is None else actual_bytes, self.now_ns(), token))

    def bind_path(self, token: str, path: Path):
        with self._transaction() as db:
            db.execute("UPDATE leases SET path=? WHERE token=? AND kind='spill' AND state='pending'", (str(Path(path).absolute()), token))
            try:
                device = str(Path(path).parent.stat().st_dev)
                group = db.execute("SELECT physical_group FROM spill_volumes WHERE device=?", (device,)).fetchone()
                if group:
                    db.execute("UPDATE leases SET pool_group=? WHERE token=? AND pool_group IS NULL", (group[0], token))
            except OSError:
                pass  # Still charged as unbound pending, never treated as zero.

    def commit_spill(self, token: str, path: Path, actual_bytes: Optional[int], promised_bytes: int, retain_open_backing: bool = False, *, _expected_file=None):
        path = Path(path).absolute()
        if _expected_file is None:
            stat = path.stat()
            if path.is_symlink() or not path.is_file():
                raise ValueError("spill accounting requires a regular owned backing")
        else:
            from .native_core_paging import _NativeFileReceipt, _native_parent
            if type(_expected_file) is not _NativeFileReceipt or _expected_file.path != path:
                raise ValueError("spill accounting requires its exact creation receipt")
            with _native_parent(path) as (parent, identity):
                if identity != _expected_file.parent_identity or _expected_file.unlinked:
                    raise ValueError("spill accounting lost its original backing parent")
                stat = path.lstat() if parent is None else os.stat(path.name, dir_fd=parent, follow_symlinks=False)
                if not _expected_file.matches(stat):
                    raise ValueError("spill accounting lost its original backing inode")
            # SQL consumes this same checked stat. No second pathname read can
            # substitute a replacement inode or its allocation for this lease.
        identity = "%d:%d" % (stat.st_dev, stat.st_ino)
        measured = int(stat.st_blocks) * 512 if hasattr(stat, "st_blocks") else stat.st_size
        allocated = max(measured, int(actual_bytes or 0))
        allocated = max(allocated, int(promised_bytes))
        with self._transaction() as db:
            row = db.execute("SELECT bytes,pool_group FROM leases WHERE token=? AND kind='spill'", (token,)).fetchone()
            if row is None:
                raise ValueError("spill reservation is absent")
            previous = db.execute("SELECT bytes,pool_group FROM files WHERE identity=?", (identity,)).fetchone()
            old = previous[0] if previous else 0
            existing_group = previous[1] if previous else None
            group = row[1] if row[1] is not None else existing_group
            if existing_group is not None and row[1] is not None and existing_group != row[1]:
                raise ValueError("one backing identity cannot belong to different physical drive groups")
            status = self._status(db)
            total = status["physicalSpillUsageBytes"] + status["pendingSpillBytes"] - row[0] + max(old, allocated) - old
            if total > status["largestConfiguredPoolBytes"]:
                raise SharedQuotaPause("actual spill allocation exceeds atomic configured pool", status)
            if group is not None:
                drive = self._drive_status(db, group)
                pending_here = row[0] if row[1] in (None, group) else 0
                if drive["chargedBytes"] + drive["pendingBytes"] - pending_here + max(old, allocated) - old > drive["largestConfiguredPoolBytes"]:
                    raise SharedQuotaPause("actual spill allocation exceeds selected physical drive pool", drive)
            self._bump_spill(db, max(old, allocated) - old)
            db.execute("INSERT OR REPLACE INTO files(identity,bytes,path,pool_group,physical) VALUES(?,?,?,?,?)",
                       (identity, max(old, allocated), str(path), group, measured))
            db.execute("UPDATE leases SET state='allocated',bytes=0,identity=?,path=?,held=?,pool_group=? WHERE token=?", (identity, str(path), int(retain_open_backing), group, token))
            # An append journal can have millions of tile writes. Once the
            # SAME path/inode is proved, supersede only this process/session's
            # non-held aliases; preserve other paths, owners and mmap holders.
            db.execute("DELETE FROM leases WHERE kind='spill' AND state='allocated' AND identity=? AND path=? "
                "AND pid=? AND session=? AND owner=(SELECT owner FROM leases WHERE token=?) AND held=0 AND token<>? "
                "AND NOT EXISTS(SELECT 1 FROM native_media_data_retention n WHERE n.token=leases.token)",
                (identity, str(path), self.pid, self.session, token, token))
        if _expected_file is not None: return stat

    def backing_closed(self, token: str):
        with self._transaction() as db:
            if self._native_media_protected(db, token=token): return
            row = db.execute("SELECT pid,publication FROM leases WHERE token=?", (token,)).fetchone()
            if row and row[1] is not None:
                binding = self._publication_data(row[1])
                if (self.process_alive(row[0]) or not self._publication_parent_current(binding)
                        or any(named and Path(named).exists() for named in (binding["temporary"], binding["target"]))):
                    raise ValueError("original publication backing remains live, unknown or named")
                db.execute("UPDATE leases SET publication=NULL WHERE token=?", (token,))
            db.execute("UPDATE leases SET held=0 WHERE token=?", (token,))
        self.release(token)

    @staticmethod
    def _bump_spill(db, delta):
        db.execute("UPDATE policy SET bytes=bytes+? WHERE key='spill_used'", (int(delta),))

    def release(self, token: str):
        with self._transaction() as db:
            self._require_retired_projection_escrow(db, token)
            if self._native_media_protected(db, token=token): return
            row = db.execute("SELECT kind,state,path,identity,pool_id FROM leases WHERE token=?", (token,)).fetchone()
            if row is None:
                return
            if db.execute("SELECT 1 FROM leases WHERE token=? AND publication IS NOT NULL", (token,)).fetchone():
                return  # Only actual writer fate/dead exact cleanup retires this custody.
            if row[1] == "pending":
                if self._drive_unavailable(db, pool_id=row[4]):
                    return
                if row[0] == "spill" and row[2] and Path(row[2]).exists():
                    promised = db.execute("SELECT bytes FROM leases WHERE token=?", (token,)).fetchone()[0]
                    self._adopt_pending_file(db, token, Path(row[2]), promised)
                elif not self._drive_unavailable(db, pool_id=row[4]):
                    db.execute("DELETE FROM leases WHERE token=?", (token,))
            elif row[0] == "spill" and row[2] and not Path(row[2]).exists():
                # Keep aliases for extant hardlinks; reconcile removes usage
                # only after every registered backing name has disappeared.
                aliases = chain((item[0] for item in db.execute("SELECT path FROM leases WHERE identity=?", (row[3],))),
                    (item[0] for item in db.execute("SELECT path FROM files WHERE identity=?", (row[3],))))
                held = db.execute("SELECT 1 FROM leases WHERE identity=? AND held=1 LIMIT 1", (row[3],)).fetchone()
                if not held and not self._native_media_protected(db, identity=row[3]) and not any(path and Path(path).exists() for path in aliases) and not self._drive_unavailable(db, identity=row[3]):
                    count = db.execute("SELECT bytes FROM files WHERE identity=?", (row[3],)).fetchone()
                    if count:
                        self._bump_spill(db, -count[0])
                    db.execute("DELETE FROM files WHERE identity=?", (row[3],))
                    db.execute("DELETE FROM leases WHERE identity=?", (row[3],))

    def release_unopened_spill(self, token: str, path) -> bool:
        """Acknowledge a never-opened scratch promise, without adopting files."""
        path = Path(path).absolute()
        with self._transaction() as db:
            row = db.execute("SELECT kind,state,path,identity,held,publication,pool_id,pid,session FROM leases WHERE token=?",
                (token,)).fetchone()
            if row is None: return True  # The exact release may have lost its acknowledgement.
            kind, state, recorded, identity, held, publication, pool, pid, session = row
            if (kind != "spill" or state != "pending" or identity is not None or held or publication is not None
                    or self.pid != os.getpid() or (pid, session) != (self.pid, self.session)
                    or recorded is not None and Path(recorded).absolute() != path
                    or self._native_media_protected(db, token=token) or self._drive_unavailable(db, pool_id=pool)):
                return False
            try: path.lstat()
            except FileNotFoundError: pass
            except InterruptedError: raise
            except OSError: return False
            else: return False
            # The caller proved it did not start an opener. Do not fall into
            # release()'s pathname adoption even if a foreign file races in.
            db.execute("DELETE FROM leases WHERE token=?", (token,))
            return True


# Standalone ledger helpers stay stdlib-only and unregistered without a package.
_DIRECT_ACTIVITY_LEDGER_CLOCK = SharedResourceLedger.__init__.__kwdefaults__["now_ns"]
_DIRECT_ACTIVITY_LEDGER_ALIVE = SharedResourceLedger.__dict__["_process_alive"].__func__
_DIRECT_ACTIVITY_RESOURCE_METHODS = ("_adopt_pending_file", "_alias_state", "_allocator_usage", "_bump_spill", "_custody_identity", "_device_grants", "_device_usage", "_drive_unavailable", "_native_media_protected", "_publication_data", "_publication_file_current", "_publication_parent_current", "_reconcile", "_reconcile_device_leases", "_require_retired_projection_escrow", "_retire_sampled_ram", "_sample_device_allocator", "_status", "_transaction", "_valid_device_grant", "device_grant", "record_device_sample", "release", "reserve", "reserve_device_allocation", "status", "device_status", "bind_device", "release_device", "commit_ram")
if __package__:
    from .exact_prefix_reuse import _register_canonical_pure as _register_direct_activity_resource
    _register_direct_activity_resource(SharedResourceLedger, fields=_DIRECT_ACTIVITY_RESOURCE_METHODS)
    _register_direct_activity_resource(SharedAllocationLease, fields=("__init__", "mark_allocated", "release", "__enter__", "__exit__"))
    _register_direct_activity_resource(SharedDeviceAllocationLease, fields=("__init__", "bind_allocated", "release"))

if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
    _register_direct_native_helpers(globals())
else:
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


