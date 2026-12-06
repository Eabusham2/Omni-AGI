"""Explicit Ultra metadata/working-cache ownership, not saved authority.

One private SQLite generation contains ordered assembly metadata, neuron
controls, the existing Ultra vector rows, and sparse graph ID/control records.
Learned graph signs/strengths remain in the actual packed block authority.
Every cache is built from an explicit live source or verified Store pointer;
an existing arbitrary SQLite file is never adopted as a checkpoint.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import threading
from types import SimpleNamespace
import uuid

from .ultra_temporal import ResourceHooks
from .ultra_paged_vsa_vectors import UltraPagedVsaVectors
from .ultra_paged_vsa_vectors import _stats as _vector_stats
from .paged_neuron_metadata import PagedNeuronMetadata
from .paged_assembly_index import (PagedAssemblyIndex, PagedAssemblyBatch, _record_payload,
    _checkpoint_payload, _WRITE_OVERHEAD_BYTES)
from .paged_assembly_view import PagedAssemblyView
from .paged_assembly_vector_view import PagedAssemblyVectorView
from .paged_packed_vectors import PagedVectorBatch
from .paged_store_counts import ensure_assembly_vector_count, row_count
from .ultra_substrate_graph import UltraPackedSynapses, _Block, _Retirement
from .ultra_substrate_graph import _ChargedLease, _LEARNED, _FORWARD
from .ultra_substrate_graph import _metadata as _contact_metadata
from .ultra_connections import UltraConnectionMatrix
from .ultra_paged_connections import UltraPagedConnectionMatrix


FORMAT = "omni-ultra-derived-metadata-cache"
VERSION = 1
_DB = "working.sqlite3"
_FILES = (_DB, _DB + "-wal", _DB + "-shm")
_MISSING = object()
_MAX_WINDOW = 16 * 1024 * 1024


def _json(value):
    def default(item):
        if isinstance(item, Mapping): return dict(item)
        raise TypeError("Ultra metadata must be closed JSON")
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False, default=default).encode()
def _sha(value): return hashlib.sha256(value).hexdigest()
def _json_bound(value, depth=0):
    """Conservative encode scratch bound, without encoding a whole string."""
    if depth > 64: raise ValueError("Ultra metadata nesting exceeds its closed window")
    if value is None or type(value) in (bool, float): return 128
    if type(value) is int: return 128 + (value.bit_length() * 4 // 10 + 1) * 4
    if type(value) is str: return 16 + len(value) * 12
    if isinstance(value, Mapping):
        result = 64
        for key, item in value.items():
            if type(key) is not str: raise ValueError("Ultra metadata keys must be text")
            result += _json_bound(key, depth + 1) + _json_bound(item, depth + 1) + 16
        return result
    if isinstance(value, (tuple, list)):
        return 64 + sum(_json_bound(item, depth + 1) + 16 for item in value)
    raise ValueError("Ultra metadata is not closed JSON")
def _identity(path):
    info = Path(path).lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1: raise ValueError("Ultra cache file is not an owned regular file")
    return info.st_dev, info.st_ino
def _physical(path):
    info = Path(path).stat()
    return int(info.st_blocks) * 512 if hasattr(info, "st_blocks") else info.st_size


class UltraCacheCleanupError(RuntimeError):
    def __init__(self, owner, *, committed, cause=None):
        self.retirement_owner, self.committed = owner, committed
        self.pending_retirements = len(owner._retired) + len(owner._pending_disk)
        super().__init__(f"Ultra metadata cache awaits owned cleanup/accounting; committed={committed}")


def _binding(value, owner):
    fields = {"format", "version", "owner", "profile", "kind", "source", "signature", "contentSha256", "counts"}
    if (type(value) is not dict or set(value) != fields or value["format"] != "omni-ultra-metadata-source"
            or type(value["version"]) is not int or value["version"] != 1 or value["owner"] != owner
            or value["profile"] != "ultra-neural-substrate-1" or value["kind"] not in ("live", "checkpoint")
            or type(value["source"]) is not dict or type(value["signature"]) is not str
            or type(value["contentSha256"]) is not str or len(value["contentSha256"]) != 64
            or any(c not in "0123456789abcdef" for c in value["contentSha256"])
            or type(value["counts"]) is not dict or set(value["counts"]) != {"neurons", "assemblies", "vectors", "synapses"}
            or any(type(n) is not int or n < 0 for n in value["counts"].values())):
        raise ValueError("Ultra metadata source binding is incomplete/foreign")
    # Detach caller-owned objects before any resource callback can mutate them.
    return json.loads(_json(value))


def _exact_assembly(record):
    from .ultra_substrate_topology import COMPOSITION_FIELDS
    data = dict(record)
    for name in COMPOSITION_FIELDS:
        if isinstance(data.get(name), tuple): data[name] = list(data[name])
    for name in ("kind_provenance", "source_provenance", "settling_signals"):
        if isinstance(data.get(name), Mapping): data[name] = dict(data[name])
    # Native validation still enforces all structural/numeric/safe-label
    # rules. This explicit profile does not shorten a valid provenance label
    # or discard explicitly retained source text while moving owned records.
    source_text = data.pop("source_text", _MISSING)
    episode = data.pop("ultra_episode", _MISSING)
    identifier, fingerprint, _projected, _digest = _record_payload(data)
    if episode is not _MISSING:
        from .ultra_contextual_episodes import validate_episode_metadata
        data["ultra_episode"] = validate_episode_metadata(episode)
    if source_text is not _MISSING:
        if type(source_text) is not str: raise ValueError("Ultra retained source must be text")
        data["source_text"] = source_text
    payload = _json(data)
    if len(payload) > _MAX_WINDOW: raise ValueError("Ultra assembly exceeds its bounded metadata window")
    return identifier, fingerprint, payload, _sha(payload)


class _BoundBatch:
    def __enter__(self):
        if self._connection is not None: raise RuntimeError("Ultra cache batch is already active")
        self._cache_context = self._owner_cache.transaction(write=True)
        self._connection = self._cache_context.__enter__()
        if hasattr(self, "store"): self._revision = self.store.revision_in_connection(self._connection)
        return self
    def __exit__(self, kind, value, traceback):
        self._connection = None
        if self._aborted and kind is None:
            error = RuntimeError("Ultra bounded cache batch aborted")
            self._cache_context.__exit__(type(error), error, None)
            raise error
        result = self._cache_context.__exit__(kind, value, traceback)
        if kind is None:
            if hasattr(self, "store"): self.store.invalidate_all(self._revision)
            elif self.index._vectors is not None: self.index._vectors.invalidate_all()
        return result


class _VectorBatch(_BoundBatch, PagedVectorBatch):
    def __init__(self, store, **options):
        super().__init__(store, **options); self._owner_cache = store._owner_cache


class UltraCacheVectors(UltraPagedVsaVectors):
    def _transaction(self, *, write=False):
        return self._owner_cache.transaction(write=write)
    @property
    def revision(self):
        with self._transaction() as connection:
            return self.revision_in_connection(connection)
    def batch(self, *, max_rows=256, max_payload_bytes=8 * 1024 * 1024):
        return _VectorBatch(self, max_rows=max_rows, max_payload_bytes=max_payload_bytes)
    def append_row_payload(self, identifier, payload, updates=0):
        with self._transaction(write=True) as connection:
            if connection.execute("SELECT 1 FROM paged_vector_rows WHERE vector_id=?", (identifier,)).fetchone():
                raise ValueError("Ultra vector import repeats an independent row identity")
            self._reserve_memory(8192 + len(payload) * 8 + self.dimensions * 64, "Ultra packed row import")
            _changed, revision = self.write_packed_in_connection(connection, identifier, payload,
                dimensions=self.dimensions, updates=updates, reserve_disk=self._disk_reserve)
        self.invalidate(identifier, revision)


class UltraCacheNeurons(PagedNeuronMetadata):
    _storage_format = "omni-ultra-paged-neuron-metadata"
    def _transaction(self, *, write=False): return self._owner_cache.transaction(write=write)
    @staticmethod
    def _decode(row, state):
        value = PagedNeuronMetadata._decode(row, state)
        # With no logical decay, preserve the exact original numeric type as
        # well as its value. Real decay still uses the native numerical path.
        if (state[1], state[2], state[3]) == (row[4], row[5], row[6]):
            raw = json.loads(row[2])
            for field in ("activation", "uncertainty"):
                if field in raw: value[field] = raw[field]
        return value


class _AssemblyBatch(_BoundBatch, PagedAssemblyBatch):
    def __init__(self, index, **options):
        super().__init__(index, **options); self._owner_cache = index._owner_cache


class UltraCacheAssemblies(PagedAssemblyIndex):
    _storage_profile = "omni-ultra-paged-assembly-index"
    supports_retained_source_text = True
    def _record_encoder(self, record):
        self._owner_cache._reserve_memory(8192 + _json_bound(record) * 2, "Ultra exact assembly encode window")
        return _exact_assembly(record)
    def _transaction(self, *, write=False): return self._owner_cache.transaction(write=write)
    def batch(self, *, max_rows=256, max_payload_bytes=8 * 1024 * 1024):
        return _AssemblyBatch(self, max_rows=max_rows, max_payload_bytes=max_payload_bytes)
    def _upsert_in_connection(self, connection, identifier, fingerprint, payload, digest, vector, cursor):
        matches = connection.execute("SELECT sequence,assembly_id,fingerprint,record_json,record_sha256 FROM assembly_records WHERE assembly_id=? OR fingerprint=?", (identifier, fingerprint)).fetchall()
        if len(matches) > 1 or matches and (matches[0][1], matches[0][2]) != (identifier, fingerprint):
            raise ValueError("Ultra assembly ID/fingerprint collision")
        if matches: self._decode_record(matches[0])
        if not matches or matches[0][3] != payload:
            self._reserve_disk(65536 + len(payload) * 4, "Ultra assembly metadata upsert")
            if matches:
                connection.execute("UPDATE assembly_records SET record_json=?,record_sha256=?,updated_at=0 WHERE sequence=?", (payload, digest, matches[0][0]))
            else:
                connection.execute("INSERT INTO assembly_records(assembly_id,fingerprint,record_json,record_sha256,updated_at) VALUES(?,?,?,?,0)", (identifier, fingerprint, payload, digest))
            self._bump_index_revision(connection)
        revision = None
        if vector is not None:
            _changed, revision = self._vectors.write_packed_in_connection(connection, identifier, vector,
                dimensions=self.dimensions, reserve_disk=self._disk_reserve, preserve_counter_if_same=True)
        elif identifier in self._vectors:
            row = connection.execute("SELECT sequence,vector_id,packed,updates,row_sha256 FROM paged_vector_rows WHERE vector_id=?", (identifier,)).fetchone()
            self._vectors._decode_row(row)
        if cursor is not None:
            self._write_checkpoint(connection, cursor); self._bump_index_revision(connection)
        return not matches, revision
    def status(self):
        cache = self._owner_cache
        with cache.transaction() as connection:
            count = row_count(connection, "assembly_records")
            revision = self._index_revision(connection)
            vector_rows = connection.execute("SELECT COUNT(*) FROM assembly_records a JOIN paged_vector_rows v ON v.vector_id=a.assembly_id").fetchone()[0]
            vector_revision = self._vectors.revision_in_connection(connection)
        return dict(storeId=self._owner_cache.cache_id, count=count, indexRevision=revision,
            packedVectorRows=vector_rows, vectorRevision=vector_revision,
            committedGenerationSha256=None, dirtySinceCommit=True, vectorDimensions=self.dimensions,
            sourceBinding=cache.binding, authoritative=False)


class UltraMetadataCache:
    """Private, exactly bound SQLite generation with independent read pins."""
    def __init__(self, parent, owner_id, dimensions, seed, source_binding, *, resources=None,
                 reserve_spill=None, zero_deadband=.25, cancelled=None):
        self.owner_id, self.dimensions, self.seed = owner_id, dimensions, seed
        self.binding = _binding(source_binding, owner_id)
        if type(dimensions) is not int or dimensions < 16 or type(seed) is not int: raise ValueError("Ultra cache geometry invalid")
        self.resources, self.reserve_spill = resources or ResourceHooks(), reserve_spill
        self.cancelled = cancelled
        self._lock, self._depth, self._admitting = threading.RLock(), 0, False
        self._closed, self._retiring, self._published, self._ready, self._accounting_failed = False, False, False, False, False
        self._sql_removed = False
        self._retired, self._pending_disk, self._ram, self._readers = deque(), [], [], set()
        self._files, self._disk_roots, self._connection, self._metadata = {}, {}, None, None
        self._execution_io_read_bytes, self._execution_io_active = 0, False
        self._execution_io_retiring = False
        self._execution_io_start_changes, self._execution_io_connections = None, OrderedDict()
        self._execution_io_factory = self._measure_sql_row
        self._deferred_graph = deque()
        self._scratch_owners = {}
        self.cache_id = uuid.uuid4().hex
        raw_parent = Path(parent)
        if raw_parent.is_symlink(): raise ValueError("Ultra cache parent cannot be a symlink")
        raw_parent.mkdir(parents=True, exist_ok=True)
        parent = raw_parent.resolve()
        self.directory = parent / ("ultra-paged-" + self.cache_id)
        self.directory.mkdir(mode=0o700, exist_ok=False)
        self._directory_identity = (self.directory.stat().st_dev, self.directory.stat().st_ino)
        self.recall_directory = parent / ("ultra-recall-" + self.cache_id)
        self._recall_identity = None
        self.path = self.directory / _DB
        try:
            self._metadata = self._callback(self.resources.acquire, 384 * 1024, "Ultra metadata SQLite live cache and owner")
            self._reserve_disk(512 * 1024, "Ultra SQLite creation and WAL")
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600); os.close(descriptor)
            self._files[_DB] = _identity(self.path)
            self._connection = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA wal_autocheckpoint=0")
            self._connection.execute("PRAGMA synchronous=FULL")
            self._connection.execute("PRAGMA temp_store=FILE")
            self._connection.execute("PRAGMA cache_size=-256")
            self._connection.execute("PRAGMA mmap_size=0")
            from .paged_idle_selection import observe_idle_source_connection
            observe_idle_source_connection(self._connection, self.path)
            # No native weights are constructed here. The metadata-only
            # assembly schema is initialized first in this fresh empty file.
            options = dict(disk_reserve=self._reserve_disk, memory_reserve=self._reserve_memory)
            self.index = UltraCacheAssemblies(self.path, **options)
            # Derived recurrent scratch is not inside the exact closed SQL
            # authority directory. Its existing runtime owners retire their
            # files; this cache removes only its own verified empty directory.
            self.recall_directory.mkdir(mode=0o700, exist_ok=False)
            self._recall_identity = (self.recall_directory.stat().st_dev, self.recall_directory.stat().st_ino)
            self.index.recall_directory = self.recall_directory
            self.index.scratch_owner_factory = self.create_scratch
            self.vectors = UltraCacheVectors(self.path, dimensions, seed=seed, zero_deadband=zero_deadband, cache_bytes=0, **options)
            self._connection.create_function("ultra_vector_stat", 2, lambda payload, index: _vector_stats(payload, dimensions)[index], deterministic=True)
            self.neurons = UltraCacheNeurons(self.path, **options)
            for owner in (self.index, self.vectors, self.neurons): owner._owner_cache = self
            self.index._dimensions, self.index._vectors = dimensions, self.vectors
            self._connection.execute("BEGIN IMMEDIATE")
            ensure_assembly_vector_count(self._connection, self._reserve_disk)
            self._connection.execute("CREATE TABLE ultra_cache_meta(key TEXT PRIMARY KEY,value BLOB NOT NULL) WITHOUT ROWID")
            for key, value in (("format", FORMAT), ("version", VERSION), ("owner", owner_id),
                               ("cacheId", self.cache_id), ("source", self.binding), ("revision", 0)):
                self._connection.execute("INSERT INTO ultra_cache_meta VALUES(?,?)", (key, _json(value)))
            self._connection.execute("CREATE TABLE ultra_graph_contacts(contact_id TEXT PRIMARY KEY,slot INTEGER NOT NULL UNIQUE,control_json BLOB NOT NULL,control_sha256 TEXT NOT NULL) WITHOUT ROWID")
            self._connection.execute("CREATE TABLE ultra_graph_blocks(block_id INTEGER PRIMARY KEY,epoch INTEGER NOT NULL)")
            self._connection.commit()
            self._record_files(); self._commit_disk()
            self._retired.extend(_Retirement(lease) for lease in self._ram); self._ram.clear()
            self._cleanup(committed=False)
            self._ready = True
        except BaseException:
            self._retiring = True
            self.close()
            raise

    def _callback(self, call, *args, **kwargs):
        if self._admitting: raise RuntimeError("Ultra cache callbacks cannot recursively reenter")
        self._admitting = True
        try: return call(*args, **kwargs)
        finally: self._admitting = False

    def _measure_sql_row(self, _cursor, row):
        # Installed ONLY for an explicit complete-wave observation. Return
        # the original tuple, without copying a row/payload or issuing SQL.
        # These are logical materialized source bytes, never disk traffic.
        amount = 0
        for value in row:
            if type(value) is bytes: amount += len(value)
            elif type(value) is str:
                amount += len(value) if value.isascii() else sum(
                    1 if ord(char) < 128 else 2 if ord(char) < 2048 else 3 if ord(char) < 65536 else 4
                    for char in value)
            elif type(value) in (int, float): amount += 8
            elif value is not None:
                raise TypeError("Ultra logical SQL observation requires original closed SQLite scalar rows")
        with self._lock:
            self._execution_io_read_bytes += amount
        return row

    def _observe_sql_connection(self, connection):
        with self._lock:
            if not self._execution_io_active: return
            key = id(connection)
            if key in self._execution_io_connections: return
            original = connection.row_factory
            if original is not None:
                raise ValueError("Ultra wave cannot replace an existing SQLite row callback")
            self._execution_io_connections[key] = (connection, original)
            connection.row_factory = self._execution_io_factory

    def _unobserve_sql_connection(self, connection):
        with self._lock:
            entry = self._execution_io_connections.get(id(connection))
            if entry is None: return
            if entry[0] is not connection:
                raise ValueError("Ultra source SQL observation lost its original connection/callback")
            current = connection.row_factory
            if current is self._execution_io_factory:
                connection.row_factory = entry[1]
            elif current is not entry[1]:
                raise ValueError("Ultra source SQL observation cannot overwrite a foreign row callback")
            del self._execution_io_connections[id(connection)]

    def _retire_execution_io(self):
        with self._lock:
            for connection, _original in tuple(reversed(self._execution_io_connections.values())):
                self._unobserve_sql_connection(connection)
            self._execution_io_active, self._execution_io_retiring = False, False
            self._execution_io_start_changes = None

    @contextmanager
    def observe_execution_io(self):
        # No row wrappers or string accounting run in Acceleration Off or
        # outside this optional wave's actual measurement lifetime.
        with self._lock:
            if self._closed or self._retiring or self._depth or self._execution_io_active:
                raise RuntimeError("Ultra source SQL observation requires its real quiescent connection owner")
            self._execution_io_active = True
            self._execution_io_start_changes = self._connection.total_changes
        try:
            self._observe_sql_connection(self._connection)
            for reader in tuple(self._readers):
                if reader._connection is not None: self._observe_sql_connection(reader._connection)
            yield
        finally:
            with self._lock:
                self._execution_io_retiring = True
                try:
                    self._retire_execution_io()
                except BaseException as error:
                    raise UltraCacheCleanupError(self, committed=False, cause=error) from error

    def execution_io_counters(self):
        with self._lock:
            if not self._execution_io_active or self._connection is None:
                raise RuntimeError("Ultra SQL counters require their actual active whole-wave observation")
            # A pure source wave may read, but never change this authority.
            # An unexpected write is UNKNOWN traffic, not invented zeroes.
            return {"coreReadBytes": self._execution_io_read_bytes,
                "coreWriteBytes": 0 if self._connection.total_changes == self._execution_io_start_changes else None}
    def _source_admitting(self):
        source = getattr(getattr(self, "attention", None), "source", None)
        return source is not None and source._admitting
    def _reserve_memory(self, size, purpose):
        lease = self._callback(self.resources.acquire, max(1, int(size)), purpose)
        self._ram.append(lease)
        return True
    def _reserve_disk(self, size, purpose):
        if self.cancelled is not None and self._callback(self.cancelled): raise InterruptedError("Ultra metadata paging cancelled before write")
        if self.reserve_spill is None: return True
        # The native ledger deduplicates file identities. Independent main,
        # WAL and shared-memory files each receive actual bind+commit calls.
        for name, estimate in ((_DB, size + 65536), (_DB + "-wal", size * 2 + 65536), (_DB + "-shm", 65536)):
            lease = self._callback(self.reserve_spill, max(1, int(estimate)), purpose + ":" + name)
            try: self._callback(lease.bind_path, self.directory / name)
            except BaseException:
                self._retired.append(_Retirement(lease)); raise
            self._pending_disk.append((name, lease))
        return True
    def _record_files(self, *, require_main=True):
        info = self.directory.lstat()
        if (info.st_dev, info.st_ino) != self._directory_identity or not stat.S_ISDIR(info.st_mode):
            raise ValueError("Ultra cache owned directory was replaced or linked")
        actual = set()
        for path in self.directory.iterdir():
            if path.name not in _FILES: raise ValueError("unknown entry in the owned Ultra cache directory")
            identity = _identity(path)
            if path.name in self._files and self._files[path.name] != identity: raise ValueError("Ultra cache file was replaced")
            self._files[path.name] = identity; actual.add(path.name)
        if require_main and _DB not in actual: raise ValueError("Ultra cache main file is missing")
    def _verify(self, connection):
        self._record_files()
        rows = dict(connection.execute("SELECT key,value FROM ultra_cache_meta"))
        if set(rows) != {"format", "version", "owner", "cacheId", "source", "revision"}:
            raise ValueError("Ultra cache metadata closure differs")
        expected = dict(format=FORMAT, version=VERSION, owner=self.owner_id, cacheId=self.cache_id, source=self.binding)
        if any(rows[key] != _json(value) for key, value in expected.items()): raise ValueError("Ultra cache source/owner binding differs")
        revision = json.loads(rows["revision"])
        if type(revision) is not int or revision < 0 or _json(revision) != rows["revision"]: raise ValueError("Ultra cache revision malformed")
        return revision
    def _commit_disk(self):
        self._record_files()
        while self._pending_disk:
            name, lease = self._pending_disk[0]
            path = self.directory / name
            if path.exists():
                keep = name not in self._disk_roots
                self._callback(lease.commit, path=path, retain_open_backing=keep)
                if keep: self._disk_roots[name] = lease
            else: self._callback(lease.release)
            self._pending_disk.pop(0)
    def _cleanup(self, *, committed):
        while self._retired:
            try: self._callback(self._retired[0].release)
            except BaseException as cause: raise UltraCacheCleanupError(self, committed=committed) from cause
            self._retired.popleft()
    @contextmanager
    def transaction(self, *, write=False):
        with self._lock:
            if write and getattr(self, "_save_boundary", None) is not None:
                raise RuntimeError("Ultra memory checkpoint holds its metadata write fence")
            if self._closed or self._retiring or self._admitting or self._source_admitting() or self._retired or self._accounting_failed:
                raise RuntimeError("Ultra cache is closed, reentered, or awaiting owned accounting")
            top = self._depth == 0
            if top:
                self._connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                try:
                    baseline = self._verify(self._connection)
                    changed = self._connection.total_changes
                except BaseException:
                    self._connection.rollback()
                    self._retired.extend(_Retirement(lease) for lease in self._ram); self._ram.clear()
                    self._cleanup(committed=False)
                    raise
            else:
                name = "ultra_metadata_%d" % self._depth
                self._connection.execute("SAVEPOINT " + name)
            self._depth += 1; committed, persisted = False, False
            try:
                yield self._connection
                if top:
                    committed = self._connection.total_changes != changed
                    if committed:
                        self._connection.execute("UPDATE ultra_cache_meta SET value=? WHERE key='revision'", (_json(baseline + 1),))
                    self._connection.commit(); persisted = True
                    self._commit_disk()
                else: self._connection.execute("RELEASE SAVEPOINT " + name)
            except BaseException as error:
                if not persisted:
                    if top: self._connection.rollback()
                    else:
                        self._connection.execute("ROLLBACK TO SAVEPOINT " + name); self._connection.execute("RELEASE SAVEPOINT " + name)
                else:
                    self._accounting_failed = True
                    wrapped = UltraCacheCleanupError(self, committed=committed); wrapped.operation_error = error
                    raise wrapped from error
                raise
            finally:
                self._depth -= 1
                if top:
                    self._retired.extend(_Retirement(lease) for lease in self._ram); self._ram.clear()
                    self._cleanup(committed=committed)
    def retry_cleanup(self):
        with self._lock:
            if self._closed: return
            if self._depth or self._admitting or self._source_admitting(): raise RuntimeError("cannot retry an active Ultra cache")
            if self._execution_io_retiring:
                self._retire_execution_io()
            elif self._execution_io_active:
                raise RuntimeError("cannot retire another live Ultra source SQL observation")
            retiring = self._retiring
        if retiring: return self.close()
        with self._lock:
            self._retired.extend(_Retirement(lease) for lease in self._ram); self._ram.clear()
            self._commit_disk(); self._accounting_failed = False; self._cleanup(committed=self._published)
            scratch = tuple(self._scratch_owners.values())
        for owner in scratch: owner.retry_cleanup()
    def revision(self):
        with self.transaction() as connection: return self._verify(connection)
    def _assert_scratch_allowed(self):
        with self._lock:
            if self._closed or self._retiring or self._admitting or self._source_admitting() or self._depth:
                raise RuntimeError("Ultra scratch creation needs its quiescent live metadata owner")
    def _register_scratch(self, owner):
        from .ultra_sql_scratch import UltraSqlScratch
        if type(owner) is not UltraSqlScratch or owner.cache is not self: raise TypeError("foreign Ultra scratch owner")
        with self._lock:
            self._assert_scratch_allowed()
            if owner.identifier in self._scratch_owners: raise ValueError("duplicate Ultra scratch identity")
            self._scratch_owners[owner.identifier] = owner
    def _scratch_closed(self, owner):
        with self._lock:
            if self._scratch_owners.get(owner.identifier) is not owner or not owner._closed:
                raise ValueError("Ultra scratch retirement belongs to a foreign/live owner")
            del self._scratch_owners[owner.identifier]
            finish = self._retiring and not self._readers and not self._scratch_owners
        if finish: self.close()
    def create_scratch(self, kind, *, cancelled=None):
        from .ultra_sql_scratch import UltraSqlScratch
        return UltraSqlScratch(self, kind, cancelled=cancelled)
    def inventory(self):
        with self.transaction() as connection:
            revision = self._verify(connection)
            counts = dict(neurons=row_count(connection, "paged_neuron_records"), vectors=row_count(connection, "paged_vector_rows"),
                assemblies=row_count(connection, "assembly_records"), synapses=connection.execute("SELECT COUNT(*) FROM ultra_graph_contacts").fetchone()[0])
        return dict(format=FORMAT, version=VERSION, ownerId=self.owner_id, cacheId=self.cache_id,
            sourceBinding=json.loads(_json(self.binding)), revision=revision, counts=counts,
            derivedWorkingCache=True, committedRecoveryAuthority=False,
            metadataReserveBytes=384 * 1024 if self._metadata is not None else 0,
            databasePhysicalBytes=sum(_physical(self.directory / name) for name in self._files if (self.directory / name).exists()),
            nativeDiskHooksProvided=callable(self.reserve_spill), boundOpenFiles=len(self._disk_roots),
            pendingDiskAdmissions=len(self._pending_disk), independentReaders=len(self._readers),
            processRssMeasured=False, executionScratchOwners=len(self._scratch_owners),
            derivedRecallScratchAccountingIntegrated=True,
            hiddenTempSortPolicy="explicit main-database indexes and bounded admitted heap")
    def close(self):
        # Never acquire a scratch/graph lock while holding the cache lock.
        # Last-reader retirement takes the opposite (scratch -> cache) order.
        with self._lock:
            if self._closed: return True
            if self._depth or self._admitting or self._source_admitting() or self._execution_io_active:
                raise RuntimeError("cannot close active Ultra cache")
            self._retiring = True
            scratch = tuple(self._scratch_owners.values())
        for owner in scratch: owner.close()
        with self._lock:
            if self._closed: return
            if self._depth or self._admitting or self._source_admitting(): raise RuntimeError("cannot close active Ultra cache")
            self._retiring = True
            if self._readers or self._scratch_owners: return False
            if not self._sql_removed:
                self._record_files(require_main=self._connection is not None and _DB in self._files)
            if self._connection is not None:
                self._connection.close(); self._connection = None
            for name, lease in tuple(self._disk_roots.items()):
                self._retired.append(_Retirement(lease, "backing_closed")); del self._disk_roots[name]
            for _name, lease in self._pending_disk: self._retired.append(_Retirement(lease))
            self._pending_disk.clear()
            self._retired.extend(_Retirement(lease) for lease in self._ram); self._ram.clear()
            if self._metadata is not None:
                self._retired.append(_Retirement(self._metadata)); self._metadata = None
            # Preflight every entry before unlinking any. Missing SQLite WAL
            # sidecars after the last connection closes are normal; unknown or
            # replaced user files are preserved for explicit review.
            if not self._sql_removed:
                info = self.directory.lstat()
                if (info.st_dev, info.st_ino) != self._directory_identity or not stat.S_ISDIR(info.st_mode):
                    raise ValueError("Ultra cache owned directory was replaced")
                entries = list(self.directory.iterdir())
                for path in entries:
                    if path.name not in self._files or _identity(path) != self._files[path.name]: raise ValueError("Ultra cache cleanup found an unowned/replaced file")
                for path in entries: path.unlink()
            self._cleanup(committed=self._published)
            if self._recall_identity is not None:
                info = self.recall_directory.lstat()
                if (info.st_dev, info.st_ino) != self._recall_identity or not stat.S_ISDIR(info.st_mode):
                    raise ValueError("Ultra derived scratch directory was replaced")
                self.recall_directory.rmdir()
                self._recall_identity = None
            if not self._sql_removed:
                self.directory.rmdir(); self._sql_removed = True
            self._closed = True
            return True

    def pin_reader(self):
        with self._lock:
            if self._closed or self._retiring or self._admitting or self._source_admitting() or self._depth:
                raise RuntimeError("Ultra reader needs a quiescent live cache")
            return UltraMetadataReader(self)


class UltraReaderCleanupError(RuntimeError):
    def __init__(self, owner):
        self.retirement_owner, self.committed = owner, False
        self.pending_retirements = len(owner._after) + int(owner._lease is not None)
        super().__init__("Ultra held reader retains its cache reservation until explicit cleanup retry")


class UltraMetadataReader:
    """Independently held WAL snapshot; later writes/restores cannot alter it."""
    def __init__(self, cache):
        self.cache, self._connection, self._lease, self._closed = cache, None, None, False
        self._lock, self._closing, self._after = threading.RLock(), False, deque()
        try:
            self._lease = cache._callback(cache.resources.acquire, 320 * 1024, "Ultra held metadata/vector reader cache")
            self._connection = sqlite3.connect(cache.path.as_uri() + "?mode=ro", uri=True, isolation_level=None)
            cache._observe_sql_connection(self._connection)
            self._connection.execute("PRAGMA query_only=ON")
            self._connection.execute("PRAGMA cache_size=-256")
            self._connection.execute("PRAGMA mmap_size=0")
            self._connection.execute("BEGIN")
            self.revision = cache._verify(self._connection)
            self.binding = json.loads(_json(cache.binding))
            cache._readers.add(self)
        except BaseException:
            if self._connection is not None:
                cache._unobserve_sql_connection(self._connection)
                self._connection.close()
            if self._lease is not None:
                cache._retired.append(_Retirement(self._lease)); cache._cleanup(committed=False)
            raise
    def _open(self):
        if self._closed or self._connection is None: raise RuntimeError("Ultra held reader is closed")
        self.cache._verify(self._connection)
    @contextmanager
    def _temporary(self, size, label):
        lease = self.cache._callback(self.cache.resources.acquire, max(1, int(size)), label)
        try: yield
        finally:
            try: self.cache._callback(lease.release)
            except BaseException as cause:
                self.cache._retired.append(_Retirement(lease))
                raise UltraCacheCleanupError(self.cache, committed=True) from cause
    def neuron(self, identifier):
        self._open()
        size = self._connection.execute("SELECT LENGTH(record_json) FROM paged_neuron_records WHERE neuron_id=?", (identifier,)).fetchone()
        if size is None: raise KeyError(identifier)
        from .paged_neuron_metadata import _ROW_FIELDS, _freeze
        with self._temporary(4096 + int(size[0]) * 4, "Ultra held neuron row"):
            raw = self._connection.execute("SELECT " + _ROW_FIELDS + " FROM paged_neuron_records WHERE neuron_id=?", (identifier,)).fetchone()
            return _freeze(self.cache.neurons._decode(raw, self.cache.neurons._decay_state(self._connection)))
    def assembly(self, identifier):
        self._open()
        size = self._connection.execute("SELECT LENGTH(record_json) FROM assembly_records WHERE assembly_id=?", (identifier,)).fetchone()
        if size is None: raise KeyError(identifier)
        from .paged_assembly_view import _read_only
        with self._temporary(4096 + int(size[0]) * 4, "Ultra held assembly row"):
            row = self._connection.execute("SELECT sequence,assembly_id,fingerprint,record_json,record_sha256 FROM assembly_records WHERE assembly_id=?", (identifier,)).fetchone()
            return _read_only(self.cache.index._decode_record(row))
    def vector_payload(self, identifier):
        self._open()
        size = self._connection.execute("SELECT LENGTH(packed) FROM paged_vector_rows WHERE vector_id=?", (identifier,)).fetchone()
        if size is None: raise KeyError(identifier)
        with self._temporary(4096 + int(size[0]) * 8, "Ultra held packed vector row"):
            raw = self._connection.execute("SELECT sequence,vector_id,packed,updates,row_sha256 FROM paged_vector_rows WHERE vector_id=?", (identifier,)).fetchone()
            _sequence, _id, payload, counter = self.cache.vectors._decode_row(raw)
            return payload, counter
    def graph_record(self, identifier):
        self._open()
        graph = getattr(self.cache, "graph", None)
        if type(graph) is not UltraSqlSynapses: raise RuntimeError("Ultra reader has no exact packed graph owner")
        row = self._connection.execute("SELECT slot,LENGTH(control_json) FROM ultra_graph_contacts WHERE contact_id=?", (identifier,)).fetchone()
        if row is None: raise KeyError(identifier)
        with self._temporary(8192 + int(row[1]) * 8, "Ultra held graph control record"):
            raw = self._connection.execute("SELECT slot,control_json,control_sha256 FROM ultra_graph_contacts WHERE contact_id=?", (identifier,)).fetchone()
            slot, data = raw[0], _control(raw[1], raw[2])
            index, position = divmod(slot, graph.block_contacts)
            epoch = self._connection.execute("SELECT epoch FROM ultra_graph_blocks WHERE block_id=?", (index,)).fetchone()
            if epoch is None: raise ValueError("Ultra held contact has no packed block")
            matrix = graph._root_at(index, epoch[0]).matrix
            contact = matrix.contact(0, position)
            data.update(effective_weight=contact.sign, connection_strength=contact.strength)
            return data
    def assembly_ids(self, *, page_size=128):
        if type(page_size) is not int or not 1 <= page_size <= 4096: raise ValueError("Ultra held chronology page invalid")
        self._open(); count = self._connection.execute("SELECT COUNT(*) FROM assembly_records").fetchone()[0]
        after, seen = 0, 0
        while True:
            with self._temporary(4096 + page_size * 1024, "Ultra held assembly chronology"):
                rows = self._connection.execute("SELECT sequence,assembly_id FROM assembly_records WHERE sequence>? ORDER BY sequence LIMIT ?", (after, page_size)).fetchall()
            if not rows:
                if seen != count: raise ValueError("Ultra held assembly chronology has a gap")
                return
            for sequence, identifier in rows:
                if sequence != after + 1: raise ValueError("Ultra assembly ordinal was lost/reordered")
                after, seen = sequence, seen + 1
                yield identifier
    def attention_header(self):
        self._open()
        from .ultra_substrate_activity import UltraAttentionOverlay, KINDS, FORMAT, VERSION
        generation, epoch, legacy, _revision = UltraAttentionOverlay._meta(self._connection)
        counts = dict.fromkeys(KINDS, 0)
        for kind, count in self._connection.execute("SELECT kind,COUNT(*) FROM ultra_attention_ids WHERE generation=? GROUP BY kind", (generation,)):
            if kind not in KINDS: raise ValueError("held attention has an unknown kind")
            counts[kind] = count
        return dict(format=FORMAT, version=VERSION, epoch=epoch, legacyRawActive=legacy, counts=counts)
    def attention_ids(self, kind):
        self._open()
        from .ultra_substrate_activity import UltraAttentionOverlay, KINDS, _identifier
        if kind not in KINDS: raise ValueError("held attention has an unknown kind")
        generation = UltraAttentionOverlay._meta(self._connection)[0]
        after = ""
        while True:
            with self._temporary(4096 + 128 * 4096, "Ultra held attention membership page"):
                rows = self._connection.execute("SELECT identifier FROM ultra_attention_ids WHERE generation=? AND kind=? AND identifier>? ORDER BY identifier LIMIT 128", (generation, kind, after)).fetchall()
            if not rows: return
            for (identifier,) in rows:
                after = _identifier(identifier); yield identifier
    def close(self):
        with self._lock:
            if self._closed: return
            if self._closing or self.cache._admitting or self.cache._source_admitting():
                raise RuntimeError("Ultra reader cleanup cannot recursively reenter admission")
            self._closing = True
            try:
                with self.cache._lock:
                    if self._connection is not None:
                        self.cache._unobserve_sql_connection(self._connection)
                        self._connection.close(); self._connection = None
                    if self._lease is not None:
                        self.cache._callback(self._lease.release); self._lease = None
                        self.cache._readers.discard(self)
                        graph = getattr(self.cache, "graph", None)
                        if graph is not None: self._after.append(_Retirement(graph, "release_history"))
                        if not self.cache._readers:
                            while self.cache._deferred_graph: self._after.append(self.cache._deferred_graph.popleft())
                        if self.cache._retiring: self._after.append(_Retirement(self.cache, "close"))
                # Graph order is graph->cache. No graph lock is acquired
                # while holding the cache lock on another thread. Failed
                # actions stay on this explicit composite reader receipt.
                while self._after:
                    self._after[0].release(); self._after.popleft()
                self._closed = True
            except BaseException as cause: raise UltraReaderCleanupError(self) from cause
            finally: self._closing = False
    retry_cleanup = close
    def __enter__(self): self._open(); return self
    def __exit__(self, *_): self.close()


def _control(raw, digest):
    if type(raw) is not bytes or type(digest) is not str or _sha(raw) != digest: raise ValueError("Ultra graph control checksum differs")
    value = json.loads(raw)
    if type(value) is not dict or _json(value) != raw or {"effective_weight", "connection_strength", "latent_weight"}.intersection(value):
        raise ValueError("Ultra graph control record contains malformed/shadow learned state")
    return value


class _SqlSlots(MutableMapping):
    def __init__(self, graph): self.graph = graph
    def __getitem__(self, key):
        with self.graph.cache.transaction() as connection:
            row = connection.execute("SELECT slot FROM ultra_graph_contacts WHERE contact_id=?", (key,)).fetchone()
            if row is None: raise KeyError(key)
            return row[0]
    def __setitem__(self, key, value): raise RuntimeError("Ultra contact slots publish only with packed block/control CAS")
    def __delitem__(self, key): raise RuntimeError("Ultra contact slots delete only with packed block/control CAS")
    def __len__(self):
        with self.graph.cache.transaction() as connection: return connection.execute("SELECT COUNT(*) FROM ultra_graph_contacts").fetchone()[0]
    def __iter__(self):
        after = -1
        while True:
            with self.graph.cache.transaction() as connection:
                rows = connection.execute("SELECT slot,contact_id FROM ultra_graph_contacts WHERE slot>? ORDER BY slot LIMIT 256", (after,)).fetchall()
            if not rows: return
            for slot, identifier in rows:
                if slot <= after: raise ValueError("Ultra contact slots reordered")
                after = slot; yield identifier


class _SqlBlockRecords(Mapping):
    def __init__(self, graph, index): self.graph, self.index = graph, index
    def __getitem__(self, position):
        slot = self.index * self.graph.block_contacts + position
        with self.graph.cache.transaction() as connection:
            size = connection.execute("SELECT LENGTH(control_json) FROM ultra_graph_contacts WHERE slot=?", (slot,)).fetchone()
            if size is None: raise KeyError(position)
            self.graph.cache._reserve_memory(8192 + int(size[0]) * 8, "Ultra graph single control read")
            row = connection.execute("SELECT control_json,control_sha256 FROM ultra_graph_contacts WHERE slot=?", (slot,)).fetchone()
            return _control(*row)
    def __iter__(self): return iter(self.graph._load_block_records(self.index))
    def __len__(self):
        with self.graph.cache.transaction() as connection:
            return connection.execute("SELECT COUNT(*) FROM ultra_graph_contacts WHERE slot>=? AND slot<?",
                (self.index * self.graph.block_contacts, (self.index + 1) * self.graph.block_contacts)).fetchone()[0]


class UltraSqlSynapses(UltraPackedSynapses):
    """The same packed graph, with controls/ID lookup on the owned SQLite file."""
    def __init__(self, cache, *, resources=None, pool=None, block_contacts=256):
        super().__init__(resources=resources, pool=pool, block_contacts=block_contacts)
        self.cache, self._slots, self._epochs, self._history = cache, _SqlSlots(self), {}, {}
        self._sql_phase, self._block_undo, self._retire_after = False, {}, []
        self._epoch_counter = 0
        cache.graph = self
    def _copy_records(self, block):
        if type(block.records) is _SqlBlockRecords: return self._load_block_records(block.records.index)
        return super()._copy_records(block)
    def _load_block_records(self, index):
        start, stop = index * self.block_contacts, (index + 1) * self.block_contacts
        with self.cache.transaction() as connection:
            sizes = connection.execute("SELECT slot,LENGTH(control_json) FROM ultra_graph_contacts WHERE slot>=? AND slot<? ORDER BY slot", (start, stop)).fetchall()
            size = sum(row[1] for row in sizes)
            if len(sizes) > self.block_contacts or size > _MAX_WINDOW: raise ValueError("Ultra graph control tile exceeds its bounded window")
            self.cache._reserve_memory(8192 + size * 8 + len(sizes) * 256, "Ultra graph bounded control tile")
            rows = connection.execute("SELECT slot,control_json,control_sha256 FROM ultra_graph_contacts WHERE slot>=? AND slot<? ORDER BY slot", (start, stop)).fetchall()
            if [row[0] for row in rows] != [row[0] for row in sizes]: raise ValueError("Ultra graph control tile changed")
            return {slot - start: _control(raw, digest) for slot, raw, digest in rows}
    def _reserve_block(self, records):
        estimate = 8192 + self.block_contacts * 32
        if self.pool is None: estimate += sum((self.block_contacts * bits + 7) // 8 for bits in (2, 5, 4))
        return _ChargedLease(self.resources.acquire(estimate, "Ultra paged graph packed-root metadata"), estimate)
    def _edit(self, identifier, slot, key, value, *, delete=False):
        if type(key) is not str or key == "latent_weight": raise ValueError("Ultra contact field invalid/shadowed")
        if key in _LEARNED: return super()._edit(identifier, slot, key, value, delete=delete)
        # Controls live only in SQLite. A metadata edit needs no new packed
        # root/lease and must not decode or re-encode its neighboring rows.
        # The same composite phase retains admission, rollback and read pins.
        with self._phase():
            self._record(identifier, slot)
            connection = self.cache._connection
            size = connection.execute("SELECT LENGTH(control_json) FROM ultra_graph_contacts WHERE contact_id=? AND slot=?", (identifier, slot)).fetchone()
            if size is None: raise KeyError("Ultra contact view was removed/replaced")
            if size[0] > _MAX_WINDOW: raise ValueError("Ultra graph control exceeds its bounded window")
            self.cache._reserve_memory(8192 + size[0] * 8, "Ultra graph single control edit")
            row = connection.execute("SELECT control_json,control_sha256 FROM ultra_graph_contacts WHERE contact_id=? AND slot=?", (identifier, slot)).fetchone()
            if row is None or type(row[0]) is not bytes or len(row[0]) != size[0]: raise ValueError("Ultra graph control changed before edit")
            metadata = _contact_metadata(_control(*row), identifier)
            if delete: del metadata[key]
            else:
                if metadata.get(key, _MISSING) == value: return
                metadata[key] = value
            metadata = _contact_metadata(metadata, identifier)
            self.cache._reserve_memory(8192 + _json_bound(metadata) * 2, "Ultra graph single control encoding window")
            raw = _json(metadata)
            if len(raw) > _MAX_WINDOW: raise ValueError("Ultra graph control exceeds its bounded publication window")
            if len(raw) > len(row[0]):
                start = slot // self.block_contacts * self.block_contacts
                total = connection.execute("SELECT SUM(LENGTH(control_json)) FROM ultra_graph_contacts WHERE slot>=? AND slot<?", (start, start + self.block_contacts)).fetchone()[0]
                if total - len(row[0]) + len(raw) > _MAX_WINDOW:
                    raise ValueError("Ultra graph controls exceed their bounded publication window")
            self.cache._reserve_disk(65536 + len(raw) * 4, "Ultra graph single control publication")
            changed = connection.execute("UPDATE ultra_graph_contacts SET control_json=?,control_sha256=? WHERE contact_id=? AND slot=? AND control_json=? AND control_sha256=?",
                (raw, _sha(raw), identifier, slot, row[0], row[1])).rowcount
            if changed != 1: raise ValueError("Ultra graph control changed before publication")
            self._changed(identifier, key in _FORWARD)
    def _publish_block(self, index, candidate, old, *, identifier=None, slot=None, next_slot=None, forward=True):
        if not self._sql_phase: raise RuntimeError("Ultra graph publication requires its composite SQLite phase")
        if index not in self._block_undo: self._block_undo[index] = old, self._epochs.get(index)
        adopted = None
        try:
            records = dict(candidate.records)
            self.cache._reserve_memory(8192 + sum(_json_bound(value) for value in records.values()) * 2, "Ultra graph control encoding window")
            payload_size = sum(len(_json(value)) for value in records.values())
            if payload_size > _MAX_WINDOW: raise ValueError("Ultra graph controls exceed their bounded publication window")
            self.cache._reserve_disk(65536 + payload_size * 4, "Ultra graph control/slot publication")
            connection = self.cache._connection
            start = index * self.block_contacts
            previous = dict(connection.execute("SELECT slot,control_sha256 FROM ultra_graph_contacts WHERE slot>=? AND slot<?", (start, start + self.block_contacts)))
            for position, data in records.items():
                raw, current = _json(dict(data)), start + position
                digest = _sha(raw)
                if previous.pop(current, None) == digest: continue
                connection.execute("INSERT INTO ultra_graph_contacts VALUES(?,?,?,?) ON CONFLICT(slot) DO UPDATE SET contact_id=excluded.contact_id,control_json=excluded.control_json,control_sha256=excluded.control_sha256",
                    (data["id"], current, raw, digest))
            for current in previous: connection.execute("DELETE FROM ultra_graph_contacts WHERE slot=?", (current,))
            if old is None or old.matrix is not candidate.matrix:
                self._epoch_counter += 1; epoch = self._epoch_counter
            else: epoch = self._epochs[index]
            connection.execute("INSERT INTO ultra_graph_blocks VALUES(?,?) ON CONFLICT(block_id) DO UPDATE SET epoch=excluded.epoch", (index, epoch))
            adopted = _Block(candidate.matrix, _SqlBlockRecords(self, index), candidate.lease)
            self._blocks[index] = adopted
            self._epochs[index] = epoch
            if next_slot is not None: self._next_slot = next_slot
            if old is not None: self._retire_block(old, matrix=old.matrix is not candidate.matrix)
            self._changed(identifier, forward)
        except BaseException:
            if adopted is None or self._blocks.get(index) is not adopted:
                super()._retire_block(candidate, matrix=old is None or old.matrix is not candidate.matrix)
            raise
    def _retire_block(self, block, *, matrix=True):
        if self._sql_phase:
            self._retire_after.append((block, matrix)); return
        super()._retire_block(block, matrix=matrix)
    def _cleanup(self, *, committed):
        if not self._sql_phase: super()._cleanup(committed=committed)
    @contextmanager
    def _phase(self):
        with self._lock:
            self._open()
            if self._busy or self._retired: raise RuntimeError("Ultra paged graph is reentered/awaiting cleanup")
            self._busy, self._sql_phase, self._block_undo, self._retire_after = True, True, {}, []
            before = self._next_slot, self.graph_revision, self.state_revision, self._epoch_counter
            committed, error = False, None
            try:
                with self.cache.transaction(write=True): yield
                committed = True
            except BaseException as caught:
                error = caught; committed = bool(getattr(caught, "committed", False))
            finally:
                candidates = []
                if not committed:
                    for index, (old, epoch) in self._block_undo.items():
                        current = self._blocks.pop(index, None)
                        if current is not None and current is not old:
                            candidates.append((current, old is None or current.matrix is not old.matrix))
                        if old is not None: self._blocks[index] = old; self._epochs[index] = epoch
                        else: self._epochs.pop(index, None)
                    self._next_slot, self.graph_revision, self.state_revision, self._epoch_counter = before
                else:
                    for index, (old, epoch) in self._block_undo.items():
                        if old is not None and old.matrix is not self._blocks[index].matrix and self.cache._readers:
                            self._history[index, epoch] = old
                    for block, matrix in self._retire_after:
                        if matrix and any(value is block for value in self._history.values()): continue
                        candidates.append((block, matrix))
                self._sql_phase = False
                try:
                    for block, matrix in candidates: super()._retire_block(block, matrix=matrix)
                    super()._cleanup(committed=committed)
                finally: self._busy = False
            if error is not None: raise error
    def __delitem__(self, identifier):
        with self._phase():
            slot = self._slots[identifier]; old, position = self._record(identifier, slot)
            records = self._copy_records(old); del records[position]
            lease, matrix = self._reserve_block(records), None
            try:
                matrix = self._updated(old.matrix, position, 0, 1)
                self._publish_block(slot // self.block_contacts, _Block(matrix, records, lease), old, identifier=identifier)
            except BaseException:
                if matrix is not None and matrix is not old.matrix: self._retired.append(_Retirement(matrix, "close")) if callable(getattr(matrix, "close", None)) else None
                self._retired.append(_Retirement(lease)); raise
    def _root_at(self, index, epoch):
        if self._epochs.get(index) == epoch: return self._blocks[index]
        value = self._history.get((index, epoch))
        if value is None: raise ValueError("Ultra held graph root lost its independent generation")
        return value
    def release_history(self):
        with self._lock:
            if self.cache._readers: return
            prior, self._history = self._history, {}
            for block in prior.values(): super()._retire_block(block)
            super()._cleanup(committed=True)
    def adopt_block(self, index, matrix, records):
        """Candidate-only bounded migration; preserve actual immutable bytes."""
        with self._phase():
            if type(index) is not int or not 0 <= index <= ((1 << 63) - 1) // self.block_contacts:
                raise ValueError("Ultra imported graph block identity is invalid")
            if index in self._blocks: raise ValueError("Ultra packed graph block duplicated during import")
            expected_type = UltraConnectionMatrix if self.pool is None else UltraPagedConnectionMatrix
            if type(matrix) is not expected_type or self.pool is not None and matrix.pool is not self.pool:
                raise ValueError("Ultra imported packed graph does not use its exact authorized pool")
            if matrix.shape != (1, self.block_contacts): raise ValueError("Ultra imported graph block geometry differs")
            if len(matrix.parallel): raise ValueError("Ultra graph contacts require independent permanent graph slots, not hidden codec repeats")
            if not isinstance(records, Mapping) or len(records) > self.block_contacts:
                raise ValueError("Ultra imported graph metadata exceeds its block")
            prepared = {}
            for position, record in records.items():
                if type(position) is not int or not 0 <= position < self.block_contacts or not isinstance(record, Mapping):
                    raise ValueError("Ultra imported graph control position is invalid")
                if {"effective_weight", "connection_strength", "latent_weight"}.intersection(record):
                    raise ValueError("Ultra imported controls contain a learned-state shadow")
                prepared[position] = _contact_metadata(record, record.get("id"))
            # Admission must precede acquiring the independent page reader.
            # An unpublished reader is retained for explicit cleanup on error.
            lease, held = self._reserve_block(prepared), None
            try: held = matrix.pin() if callable(getattr(matrix, "pin", None)) else matrix
            except BaseException:
                self._retired.append(_Retirement(lease)); raise
            self._publish_block(index, _Block(held, prepared, lease), None, next_slot=self._next_slot)
    def restore_geometry(self, *, next_slot, allocated_blocks):
        if (type(next_slot) is not int or not self._next_slot <= next_slot <= (1 << 63) or type(allocated_blocks) is not list
                or allocated_blocks != sorted(set(allocated_blocks)) or not set(self._blocks) <= set(allocated_blocks)
                or any(type(index) is not int or not 0 <= index < (next_slot + self.block_contacts - 1) // self.block_contacts for index in allocated_blocks)):
            raise ValueError("Ultra SQL graph geometry differs")
        with self._phase():
            for index in allocated_blocks:
                if index in self._blocks: continue
                lease, matrix = self._reserve_block({}), None
                try:
                    matrix = self._new_matrix()
                    self._publish_block(index, _Block(matrix, {}, lease), None, next_slot=self._next_slot)
                except BaseException:
                    self._retired.append(_Retirement(lease)); raise
            self._next_slot = next_slot
    def close(self):
        with self._lock:
            if self._busy or self.cache._admitting or self.cache._source_admitting(): raise RuntimeError("cannot close active/reentered Ultra paged graph")
            if self.cache._readers:
                if not any(getattr(action, "value", None) is self for action in self.cache._deferred_graph):
                    self.cache._deferred_graph.append(_Retirement(self, "close"))
                return
            self.release_history()
            self._closed, self._busy = True, True
            try:
                blocks, self._blocks = self._blocks, {}
                for block in blocks.values(): super()._retire_block(block)
                super()._cleanup(committed=True)
            finally: self._busy = False


@dataclass(frozen=True)
class UltraPagingBundle:
    """One typed publication root, including the exact shared row views."""
    cache: UltraMetadataCache
    neurons: UltraCacheNeurons
    neuron_vectors: UltraCacheVectors
    assemblies: PagedAssemblyView
    assembly_vectors: PagedAssemblyVectorView
    synapses: UltraSqlSynapses
    attention: object

    @classmethod
    def create(cls, cache, *, source, resources=None, pool=None, block_contacts=256):
        from .ultra_substrate_activity import UltraAttentionOverlay
        graph = UltraSqlSynapses(cache, resources=resources, pool=pool, block_contacts=block_contacts)
        attention = UltraAttentionOverlay(source, cache=cache); cache.attention = attention
        return cls(cache, cache.neurons, cache.vectors, PagedAssemblyView(cache.index),
            PagedAssemblyVectorView(cache.index, cache.vectors), graph, attention)

    def validate(self):
        cache = self.cache
        if (type(cache) is not UltraMetadataCache or self.neurons is not cache.neurons
                or self.neuron_vectors is not cache.vectors or self.synapses.cache is not cache
                or self.assemblies.index is not cache.index or self.assembly_vectors.index is not cache.index
                or self.assembly_vectors.backing is not cache.vectors or cache.index._vectors is not cache.vectors):
            raise ValueError("Ultra metadata bundle lost its single exact authority")
        with cache.transaction() as connection:
            cache._verify(connection)
            nodes, vectors, assemblies = (row_count(connection, table) for table in
                ("paged_neuron_records", "paged_vector_rows", "assembly_records"))
            missing = connection.execute("SELECT 1 FROM paged_neuron_records n LEFT JOIN paged_vector_rows v ON v.vector_id=n.neuron_id WHERE v.vector_id IS NULL LIMIT 1").fetchone()
            broken = connection.execute("SELECT 1 FROM assembly_records a LEFT JOIN paged_neuron_records n ON n.neuron_id=a.assembly_id LEFT JOIN paged_vector_rows v ON v.vector_id=a.assembly_id WHERE n.neuron_id IS NULL OR v.vector_id IS NULL LIMIT 1").fetchone()
            if nodes != vectors or missing or broken or len(self.assemblies) != assemblies:
                raise ValueError("Ultra metadata/neuron/assembly row closure differs")
        from .vsa import NeuralSubstrate
        view = SimpleNamespace(synapses=self.synapses)
        for identifier, record in self.synapses.items():
            if record.get("id") != identifier or record["source_id"] not in self.neurons or record["target_id"] not in self.neurons:
                raise ValueError("Ultra graph metadata lost an endpoint/identity")
            for _contact in NeuralSubstrate._parallel_synapse_records(view, record): pass
        for kind, available in (("neuron", self.neurons), ("assembly", self.assembly_vectors), ("synapse", self.synapses)):
            if any(identifier not in available for identifier in self.attention.identifiers(kind)):
                raise ValueError("Ultra paged attention has an absent endpoint")
        return dict(neurons=nodes, vectors=vectors, assemblies=assemblies, synapses=len(self.synapses))

    def release(self):
        # Explicit reader pins keep this graph/cache alive independently.
        # Their last close performs the deferred retirement; no eager file
        # deletion invalidates a previously admitted observation.
        self.synapses.retry_cleanup(); self.synapses.close()
        self.attention.retry_cleanup(); self.attention.close()
        self.cache.retry_cleanup(); self.cache.close()


class _ResidentRetirement:
    """Only the known displaced native regions, never arbitrary closables."""
    def __init__(self, owner, regions, growth_leases, attention):
        self.owner, self.regions, self.growth_leases, self.step = owner, regions, list(growth_leases), 0
        self.attention = attention
    def release(self):
        from .ultra_vsa_vectors import UltraPackedTernaryVectors
        from .ultra_paged_vsa_vectors import UltraPagedVsaVectors
        from .ultra_substrate_topology import UltraAssemblyRecords
        nodes, vectors, assemblies, _aliases, graph = self.regions
        if self.step == 0:
            if type(graph) is not UltraPackedSynapses: raise ValueError("Ultra retirement has a foreign graph authority")
            graph.retry_cleanup(); graph.close(); self.step = 1
        if self.step == 1:
            if isinstance(vectors, UltraPackedTernaryVectors): vectors.retry_cleanup(); vectors.close()
            elif type(vectors) is UltraPagedVsaVectors: vectors.invalidate_all()
            else: raise ValueError("Ultra retirement has a foreign vector authority")
            self.step = 2
        if self.step == 2:
            if isinstance(nodes, dict): dict.clear(nodes)
            else: raise ValueError("Ultra resident metadata retirement has a foreign authority")
            if isinstance(assemblies, UltraAssemblyRecords): list.clear(assemblies)
            else: raise ValueError("Ultra resident chronology retirement has a foreign authority")
            self.step = 3
        if self.step == 3:
            if self.attention is not None: self.attention.retry_cleanup(); self.attention.close()
            self.attention = None; self.step = 4
        while self.growth_leases:
            self.growth_leases[0][0].release(); self.growth_leases.pop(0)
        self.regions = ()


def _full_digest(owner, bundle=None):
    """Full logical state for migration equality, NOT a parameter checksum."""
    from .ultra_substrate import _U64, _MAX_RECORD_BYTES
    nodes = owner.neurons if bundle is None else bundle.neurons
    vectors = owner.neuron_vectors if bundle is None else bundle.neuron_vectors
    assemblies = owner.assemblies if bundle is None else bundle.assemblies
    graph = owner.synapses if bundle is None else bundle.synapses
    digest = hashlib.sha256()
    def add(raw): digest.update(raw)
    add(_json(dict(owner=owner.owner_id, dimensions=owner.space.dimensions, seed=owner.space.seed,
        zeroDeadband=vectors.zero_deadband, growthEvents=owner.growth_events, growthPauses=owner.growth_pauses,
        stateRevision=owner.state_revision, attention=(owner._activity() if bundle is None else bundle.attention).header(),
        counts=dict(neurons=len(nodes), vectors=len(vectors), assemblies=len(assemblies), synapses=len(graph)),
        graphGeometry=dict(nextSlot=graph.next_slot, blockContacts=graph.block_contacts, allocatedBlocks=graph.allocated_blocks()))))
    for label, records in ((b"neurons", nodes.values()), (b"assemblies", assemblies)):
        add(label)
        for part in owner._record_parts(records): add(part)
    add(b"attention")
    for part in (owner._activity() if bundle is None else bundle.attention).parts(): add(part)
    add(b"vectors")
    for part in owner._vector_parts(vectors): add(part)
    add(b"contacts")
    for identifier, record in graph.items():
        with owner._snapshot_window(8192 + _json_bound(record) * 2, "Ultra exact migration contact window"):
            data = {key: value for key, value in record.items() if key not in ("effective_weight", "connection_strength")}
            data["_ultraSlot"] = graph.slot(identifier)
            raw = _json(data)
            if len(raw) > _MAX_RECORD_BYTES: raise ValueError("Ultra migration contact exceeds its admitted record window")
            add(_U64.pack(len(raw))); add(raw)
            contact = graph._blocks[graph.slot(identifier) // graph.block_contacts].matrix.contact(0, graph.slot(identifier) % graph.block_contacts)
            add(bytes((contact.sign + 1, contact.strength, contact.resistance)))
    add(b"graph-packed")
    for chunk in graph.iter_packed_chunks(): add(chunk)
    return digest.hexdigest()


def migrate_ultra_substrate_to_paged(source, parent, *, reserve_spill=None, cancelled=None):
    """Bounded candidate build + one root CAS; old authority survives refusal."""
    from .ultra_substrate import UltraNeuralSubstrate, UltraSubstrateCandidateError, _REGIONS, _MAX_RECORD_BYTES
    if type(source) is not UltraNeuralSubstrate: raise TypeError("Ultra metadata paging needs the exact native memory owner")
    if source._paged_authority is not None:
        source._paged_authority.validate()
        return dict(alreadyPaged=True, binding=source.paging_binding)
    from .vsa import _RevisionedNodes
    from .ultra_vsa_vectors import UltraPackedTernaryVectors
    from .ultra_substrate_topology import UltraAssemblyRecords
    from .packed_vsa_vectors import PackedTernaryVectorView
    if (type(source.neurons) is not _RevisionedNodes
            or type(source.neuron_vectors) not in (UltraPackedTernaryVectors, UltraPagedVsaVectors)
            or type(source.assemblies) is not UltraAssemblyRecords or type(source.synapses) is not UltraPackedSynapses
            or type(source.assembly_vectors) is not PackedTernaryVectorView
            or source.assembly_vectors.backing is not source.neuron_vectors):
        raise ValueError("Ultra metadata migration refuses foreign/partially replaced regions")
    bundle, cache, lease, published, error = None, None, None, False, None
    try:
        with source._learned_phase() as capability:
            regions = tuple(getattr(source, name) for name in _REGIONS)
            signature = source.generation_signature()
            lease = source._internal_resources.acquire(source._snapshot_scratch_bytes(),
                "Ultra bounded full metadata migration window")
            before = _full_digest(source)
            counts = dict(neurons=len(source.neurons), vectors=len(source.neuron_vectors),
                assemblies=len(source.assemblies), synapses=len(source.synapses))
            binding = dict(format="omni-ultra-metadata-source", version=1, owner=source.owner_id,
                profile=source.SCHEMA, kind="live", source=dict(sessionId=uuid.uuid4().hex, nativeOwner=source.owner_id),
                signature=_sha(_json(signature)), contentSha256=before, counts=counts)
            cache = UltraMetadataCache(parent, source.owner_id, source.space.dimensions, source.space.seed, binding,
                resources=source._internal_resources, reserve_spill=reserve_spill,
                zero_deadband=source.neuron_vectors.zero_deadband, cancelled=cancelled)
            bundle = UltraPagingBundle.create(cache, source=source, resources=source._internal_resources, pool=source.pool,
                block_contacts=source.synapses.block_contacts)
            # Every decode/copy is inside the pre-admitted fixed window;
            # SQLite writes hold only one record/row/block at a time.
            for identifier, record in source.neurons.items():
                if cancelled is not None and cancelled(): raise InterruptedError("Ultra metadata migration cancelled")
                if len(_json(dict(record))) > 65536: raise ValueError("Ultra neuron exceeds its exact metadata profile")
                cache.neurons.import_page([dict(record)], max_rows=1, max_payload_bytes=1024 * 1024)
            for identifier in source.neuron_vectors:
                payload = source.neuron_vectors.row_payload(identifier)
                if len(payload) > _MAX_RECORD_BYTES: raise ValueError("Ultra vector exceeds its admitted migration window")
                cache.vectors.append_row_payload(identifier, payload, source.neuron_vectors.update_count(identifier))
            for record in source.assemblies:
                if len(_json(dict(record))) > _MAX_RECORD_BYTES: raise ValueError("Ultra assembly exceeds its admitted metadata window")
                bundle.assemblies.append(record)
            for index in source.synapses.allocated_blocks():
                block = source.synapses._blocks[index]
                records = {position: dict(value) for position, value in block.records.items()}
                if sum(len(_json(value)) for value in records.values()) > _MAX_WINDOW:
                    raise ValueError("Ultra graph controls exceed their bounded import block")
                bundle.synapses.adopt_block(index, block.matrix, records)
            bundle.synapses.restore_geometry(next_slot=source.synapses.next_slot,
                allocated_blocks=list(source.synapses.allocated_blocks()))
            bundle.synapses.graph_revision = source.synapses.graph_revision
            bundle.synapses.state_revision = source.synapses.state_revision
            activity = source._activity()
            bundle.attention.restore(activity.header(), ((kind, identifier)
                for kind in ("neuron", "assembly", "synapse") for identifier in activity.identifiers(kind)), capability=capability)
            bundle.validate()
            if _full_digest(source, bundle) != before or _full_digest(source) != before:
                raise ValueError("Ultra metadata migration changed chronology/provenance/learned bytes")
            # No resource callback, file write or state decode follows this
            # final equality check before the one-pointer publication.
            source._install_paging_bundle(bundle, expected_regions=regions, expected_signature=signature, capability=capability)
            cache.cancelled = None  # completed build must not retain an old ingestion cancellation event
            published = True
    except BaseException as caught:
        error = caught
        failed_cache = getattr(caught, "retirement_owner", None)
        if cache is None and type(failed_cache) is UltraMetadataCache: cache = failed_cache
    if bundle is not None and not published: source._retired.append(bundle)
    elif cache is not None and not published: source._retired.append(_Retirement(cache, "close"))
    if lease is not None: source._retired.append(lease)
    try: source._cleanup(committed=published)
    except BaseException as cleanup:
        cleanup.operation_error = error
        raise
    if error is not None:
        if not published and getattr(error, "committed", False):
            raise UltraSubstrateCandidateError(source, error) from error
        raise error
    return dict(alreadyPaged=False, binding=source.paging_binding, counts=counts)


def ensure_ultra_paged_ingestion(host, source_bytes, *, force=False):
    """The actual brain ingestion entry, with ordinary native16 kept outside."""
    from .ultra_substrate import UltraNeuralSubstrate
    from .ultra_host_resources import UltraHostResources
    from .offload import NeuralStateResourcePause
    source = host.memory
    if type(source) is not UltraNeuralSubstrate: raise TypeError("Ultra paging dispatch needs its exact native memory owner")
    # This validates the real existing brain allocation policy; no independent
    # allowance or reserve watermark is manufactured by the memory adapter.
    binding = UltraHostResources(host.resource_policy)
    if source._paged_authority is not None:
        source._paged_authority.validate()
        host._paged_substrate_required = True
        return
    readings = host.resource_policy.status()
    if not host.config.disk_state_offload:
        if readings["memoryPressure"]:
            raise NeuralStateResourcePause("Ultra resident memory reached its RAM reserve and disk offload is disabled", readings)
        return
    if readings["diskPressure"]:
        raise NeuralStateResourcePause("Ultra metadata ingestion reached the allocated disk reserve", readings)
    budget = int(readings.get("systemRamBudgetBytes", 0) or 0)
    inventory = source.inventory()
    projection = (inventory["metadataReserveBytes"] + inventory["vectorState"]["allocatedStateBytes"]
        + inventory["graphState"]["metadataReserveBytes"] + inventory["graphState"]["packedLearnedBytes"])
    if not (force or readings["memoryPressure"] or budget > 0 and
            (projection > budget // 8 or max(0, int(source_bytes)) > budget // 4)):
        return
    migrate_ultra_substrate_to_paged(source, host._live_paging_cache_directory, reserve_spill=binding.reserve_spill)
    host._paged_substrate_required = True


from .exact_prefix_reuse import register_native_pure_helpers as _register_wave_sql_helpers
_register_wave_sql_helpers(globals())
