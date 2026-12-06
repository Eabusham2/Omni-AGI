"""Real inert SQLite files; no brain/model creation or dataset training."""
import importlib
import ast
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "ultra_metadata_paging_fixture"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
U = importlib.import_module(PACKAGE + ".ultra_substrate_paging")
N = importlib.import_module(PACKAGE + ".paged_neuron_metadata")
A = importlib.import_module(PACKAGE + ".paged_assembly_index")
M = importlib.import_module(PACKAGE + ".ultra_substrate")
S = importlib.import_module(PACKAGE + ".ultra_state_store")
H = importlib.import_module(PACKAGE + ".ultra_temporal")
C = importlib.import_module(PACKAGE + ".ultra_connections")
PC = importlib.import_module(PACKAGE + ".ultra_paged_connections")


def binding():
    return dict(format="omni-ultra-metadata-source", version=1, owner="fixture:memory",
        profile="ultra-neural-substrate-1", kind="live", source={"session": "inert"}, signature="fixture",
        contentSha256="0" * 64, counts={"neurons": 0, "assemblies": 0, "vectors": 0, "synapses": 0})


def node(key): return dict(id=key, neuron_id=key, region="semantic", activation=.4, uncertainty=.5, exposures=1)
def assembly(key, number):
    return dict(id=key, fingerprint="fingerprint-" + key, assembly_neuron_id=key, neuron_ids=[],
        kind="text", source="fixture", source_provenance={"fixture": 1}, created_at=number, rehearsals=1)


class Cases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-ultra-metadata-inert-"); self.addCleanup(self.temp.cleanup)
        self.caches = []; self.addCleanup(self.cleanup)
    def cleanup(self):
        for cache in self.caches:
            for reader in tuple(cache._readers): reader.close()
            cache.retry_cleanup(); cache.close()
    def cache(self, **options):
        cache = U.UltraMetadataCache(Path(self.temp.name).resolve(), "fixture:memory", 16, 7, binding(), **options)
        self.caches.append(cache); return cache
    def populate(self, cache):
        for index, key in enumerate(("a", "b", "c")):
            cache.neurons[key] = node(key); cache.vectors[key] = torch.ones(16)
            with cache.index.batch() as batch: batch.upsert(assembly(key, 100 - index))

    def graph(self, cache):
        graph = U.UltraSqlSynapses(cache, block_contacts=8)
        self.addCleanup(graph.close)
        return graph
    def contact(self, identifier, strength=1):
        return dict(id=identifier, source_id="a", target_id="b", kind="associates", effective_weight=1,
            connection_strength=strength, eligibility=0., plasticity=1., stability=0., uses=0, last_updated_at=0.)

    def test_one_explicit_cache_has_native_algorithm_views_but_rejects_native_profile_open(self):
        cache = self.cache(); self.populate(cache)
        self.assertEqual(cache.neurons["a"]["activation"], .4)
        self.assertEqual(cache.index.get_by_id("a")["source_provenance"], {"fixture": 1})
        self.assertEqual(cache.vectors.levels("a").tolist(), [1] * 16)
        with self.assertRaises(ValueError): N.PagedNeuronMetadata(cache.path)
        with self.assertRaises(ValueError): A.PagedAssemblyIndex(cache.path)

    def test_held_snapshot_survives_later_writes_and_cache_retirement(self):
        cache = self.cache(); self.populate(cache)
        reader = cache.pin_reader(); before = reader.vector_payload("a")
        cache.neurons.edit_by_id("a", lambda data: data.update(activation=.9))
        cache.vectors["a"] = -torch.ones(16)
        self.assertEqual(reader.neuron("a")["activation"], .4)
        self.assertEqual(reader.vector_payload("a"), before)
        self.assertEqual(cache.neurons["a"]["activation"], .9)
        self.assertFalse(cache.close()); self.assertTrue(cache.path.exists())
        self.assertEqual(list(reader.assembly_ids(page_size=1)), ["a", "b", "c"])
        reader.close(); self.assertFalse(cache.directory.exists())

    def test_source_binding_and_exact_chronology_cannot_be_relabelled(self):
        cache = self.cache(); self.populate(cache)
        self.assertEqual(list(cache.pin_reader().assembly_ids(page_size=2)), ["a", "b", "c"])
        with cache.transaction(write=True) as connection:
            connection.execute("UPDATE ultra_cache_meta SET value=? WHERE key='source'", (b"{}",))
        with self.assertRaises(ValueError): cache.neurons["a"]

    def test_graph_metadata_has_no_resident_id_or_control_dictionary_master(self):
        cache = self.cache(); graph = self.graph(cache)
        graph["first"] = self.contact("first", 26)
        graph["second"] = self.contact("second", 25)
        self.assertIsInstance(graph._slots, U._SqlSlots)
        self.assertIsInstance(graph._blocks[0].records, U._SqlBlockRecords)
        self.assertEqual(graph["first"]["connection_strength"], 26)
        graph["first"]["uses"] += 1
        self.assertEqual(graph["first"]["uses"], 1)
        del graph["first"]
        graph["third"] = self.contact("third", 24)
        self.assertEqual(graph.slot("second"), 1); self.assertEqual(graph.slot("third"), 2)
        self.assertEqual(graph["third"]["connection_strength"], 24)

    def test_held_graph_root_and_controls_are_independent_of_later_updates(self):
        cache = self.cache(); graph = self.graph(cache)
        graph["first"] = self.contact("first", 26)
        reader = cache.pin_reader()
        graph["first"]["connection_strength"] = 25
        graph["first"]["uses"] += 1
        self.assertEqual(reader.graph_record("first")["connection_strength"], 26)
        self.assertEqual(reader.graph_record("first")["uses"], 0)
        self.assertEqual(graph["first"]["connection_strength"], 25)
        self.assertTrue(graph._history)
        reader.close(); self.assertFalse(graph._history)

    def test_graph_control_edit_reads_one_row_without_republishing_packed_root(self):
        cache = self.cache(); graph = self.graph(cache)
        for number in range(8): graph[str(number)] = self.contact(str(number), 26)
        view = graph["0"]; root, epoch = graph._blocks[0], graph._epochs[0]
        reader = cache.pin_reader(); self.addCleanup(reader.close)
        revisions = graph.graph_revision, graph.state_revision, cache.revision()
        updates = (("uses", 3), ("stability", .625), ("eligibility", -.25), ("last_updated_at", 42.5))
        for field, value in updates:
            with self.subTest(field=field):
                read_rows, statements = [], []
                previous = cache._connection.row_factory
                def observe(cursor, row):
                    if "control_json" in [column[0] for column in cursor.description]: read_rows.append(row)
                    return row
                changes = cache._connection.total_changes
                cache._connection.row_factory = observe
                cache._connection.set_trace_callback(statements.append)
                try: view[field] = value
                finally:
                    cache._connection.row_factory = previous
                    cache._connection.set_trace_callback(None)
                self.assertEqual(len(read_rows), 1, "a single control edit must not decode its neighboring rows")
                self.assertEqual(cache._connection.total_changes - changes, 2, "only the control row and cache revision change")
                self.assertFalse(any("INSERT INTO ultra_graph_blocks" in statement for statement in statements))
                self.assertEqual(view[field], value)
        self.assertIs(graph._blocks[0], root); self.assertEqual(graph._epochs[0], epoch)
        self.assertEqual((graph.graph_revision, graph.state_revision, cache.revision()),
            (revisions[0], revisions[1] + 4, revisions[2] + 4))
        held = reader.graph_record("0")
        self.assertEqual((held["uses"], held["stability"], held["eligibility"], held["last_updated_at"]), (0, 0., 0., 0.))
        self.assertEqual((view["effective_weight"], view["connection_strength"]), (1, 26))
        self.assertEqual(graph["1"]["uses"], 0)
        self.assertFalse(graph._history)

    def test_graph_control_admission_refusal_rolls_back_and_fences_reentry(self):
        held, sequence, armed = {}, 0, [None]
        def fenced():
            for operation in (lambda: view.__setitem__("uses", 99), graph.close, cache.close, reader.close, cache.pin_reader):
                with self.assertRaises(RuntimeError): operation()
        def reserve(size, label):
            nonlocal sequence
            if armed[0] is not None:
                fenced()
                if armed[0] == "memory": raise MemoryError("control memory refused")
            sequence += 1; held[sequence] = (size, label); return sequence
        def spill(size, label):
            fenced(); raise MemoryError("control disk refused")
        cache = self.cache(resources=H.ResourceHooks(reserve, lambda token: held.pop(token)))
        graph = self.graph(cache); graph["first"] = self.contact("first", 26)
        view = graph["first"]; root = graph._blocks[0]
        reader = cache.pin_reader(); self.addCleanup(reader.close)
        before = graph.graph_revision, graph.state_revision, cache.revision()
        charged = dict(held)
        for refusal in ("memory", "disk"):
            with self.subTest(refusal=refusal):
                cache.reserve_spill = spill if refusal == "disk" else None
                armed[0] = refusal
                try:
                    with self.assertRaisesRegex(MemoryError, "control .* refused"): view["uses"] = 3
                finally: armed[0] = None; cache.reserve_spill = None
                self.assertEqual(held, charged)
                self.assertIs(graph._blocks[0], root)
                self.assertEqual((graph.graph_revision, graph.state_revision, cache.revision()), before)
                self.assertEqual(view["uses"], 0); self.assertEqual(reader.graph_record("first")["uses"], 0)
                self.assertFalse(graph._busy); self.assertEqual(cache._depth, 0)
        view["uses"] = 3
        self.assertEqual(view["uses"], 3); self.assertEqual(reader.graph_record("first")["uses"], 0)

    def test_graph_control_cas_rejects_changed_identity_slot_payload_or_digest(self):
        fault = [None]
        def reserve(size, label):
            if fault[0] is not None and label == "Ultra graph single control encoding window":
                column, value = fault[0]; fault[0] = None
                cache._connection.execute("UPDATE ultra_graph_contacts SET " + column + "=? WHERE contact_id='first'", (value,))
            return H._Lease()
        cache = self.cache(resources=H.ResourceHooks(reserve)); graph = self.graph(cache)
        graph["first"] = self.contact("first", 26); view = graph["first"]
        root = graph._blocks[0]; before = graph.graph_revision, graph.state_revision, cache.revision()
        raw, digest = cache._connection.execute("SELECT control_json,control_sha256 FROM ultra_graph_contacts WHERE contact_id='first'").fetchone()
        for column, value in (("contact_id", "other"), ("slot", 2), ("control_json", raw + b" "), ("control_sha256", "0" * 64)):
            with self.subTest(column=column):
                fault[0] = column, value
                with self.assertRaisesRegex(ValueError, "changed before publication"): view["uses"] = 3
                self.assertIsNone(fault[0]); self.assertIs(graph._blocks[0], root)
                self.assertEqual((graph.graph_revision, graph.state_revision, cache.revision()), before)
                self.assertEqual(cache._connection.execute("SELECT contact_id,slot,control_json,control_sha256 FROM ultra_graph_contacts").fetchone(), ("first", 0, raw, digest))
        view["uses"] = 3; self.assertEqual(view["uses"], 3)

    def test_graph_control_edit_preserves_noops_validation_and_forward_revisions(self):
        cache = self.cache(); graph = self.graph(cache)
        graph["first"] = self.contact("first", 26); view = graph["first"]
        before = graph.graph_revision, graph.state_revision, cache.revision()
        view["uses"] = 0
        for field, value in (("uses", True), ("stability", float("nan")), ("eligibility", float("inf")),
                ("plasticity", "bad"), ("last_updated_at", True), ("id", "other"), ("source_id", ""),
                ("target_id", 0), ("latent_weight", 1), ("connection_strength", 27), ("effective_weight", 2)):
            with self.subTest(field=field):
                with self.assertRaises(ValueError): view[field] = value
        self.assertEqual((graph.graph_revision, graph.state_revision, cache.revision()), before)
        notifications = []; graph._recall_graph_observer = lambda identifier, revision: notifications.append((identifier, revision))
        view["target_id"] = "c"
        self.assertEqual(notifications, [("first", before[0] + 1)])
        self.assertEqual((graph.graph_revision, graph.state_revision, cache.revision()), (before[0] + 1, before[1] + 1, before[2] + 1))
        view["note"] = {"retained": [1, True, None]}; del view["note"]
        with self.assertRaises(KeyError): view["note"]
        with self.assertRaises(ValueError): del view["target_id"]
        del graph["first"]
        with self.assertRaises(KeyError): view["uses"] = 3

    def test_graph_control_growth_cannot_exceed_the_existing_block_window(self):
        cache = self.cache(); graph = self.graph(cache)
        for key in ("first", "second"): graph[key] = self.contact(key, 26)
        before = graph.graph_revision, graph.state_revision, cache.revision()
        total = cache._connection.execute("SELECT SUM(LENGTH(control_json)) FROM ultra_graph_contacts").fetchone()[0]
        with patch.object(U, "_MAX_WINDOW", total):
            with self.assertRaisesRegex(ValueError, "bounded publication window"): graph["first"]["note"] = "growth"
        self.assertEqual((graph.graph_revision, graph.state_revision, cache.revision()), before)
        self.assertNotIn("note", graph["first"])

    def test_graph_control_edit_rejects_corrupt_or_foreign_single_row(self):
        cache = self.cache(); graph = self.graph(cache)
        graph["first"] = self.contact("first", 26); view = graph["first"]
        original = cache._connection.execute("SELECT control_json,control_sha256 FROM ultra_graph_contacts").fetchone()
        malformed = ((original[0], "0" * 64),
            (original[0] + b" ", hashlib.sha256(original[0] + b" ").hexdigest()),
            (b'{"id":"other","source_id":"a","target_id":"b"}', None),
            (b'{"effective_weight":1,"id":"first","source_id":"a","target_id":"b"}', None),
            (1, hashlib.sha256(b"1").hexdigest()))
        for raw, digest in malformed:
            with self.subTest(raw=raw):
                if digest is None: digest = hashlib.sha256(raw).hexdigest()
                with cache.transaction(write=True) as connection:
                    connection.execute("UPDATE ultra_graph_contacts SET control_json=?,control_sha256=?", (raw, digest))
                before = graph.graph_revision, graph.state_revision, cache.revision()
                with self.assertRaises(ValueError): view["uses"] = 3
                self.assertEqual((graph.graph_revision, graph.state_revision, cache.revision()), before)
        with cache.transaction(write=True) as connection:
            connection.execute("UPDATE ultra_graph_contacts SET control_json=?,control_sha256=?", original)
        self.assertEqual(view["uses"], 0)

    def test_graph_control_post_commit_accounting_fault_retains_joint_state(self):
        cache = self.cache(); graph = self.graph(cache)
        graph["first"] = self.contact("first", 26); view = graph["first"]
        reader = cache.pin_reader(); self.addCleanup(reader.close)
        root = graph._blocks[0]; before = graph.graph_revision, graph.state_revision, cache.revision()
        class Lease:
            def bind_path(self, path): pass
            def commit(self, **options):
                if fail[0]: fail[0] = False; raise OSError("control post-commit accounting fault")
            def release(self): pass
            def backing_closed(self): pass
        fail = [True]; cache.reserve_spill = lambda size, label: Lease()
        with self.assertRaises(U.UltraCacheCleanupError) as caught: view["uses"] = 3
        self.assertTrue(caught.exception.committed)
        with self.assertRaises(RuntimeError): view["uses"] = 4
        cache.retry_cleanup()
        self.assertIs(graph._blocks[0], root)
        self.assertEqual((graph.graph_revision, graph.state_revision, cache.revision()), (before[0], before[1] + 1, before[2] + 1))
        self.assertEqual(view["uses"], 3); self.assertEqual(reader.graph_record("first")["uses"], 0)

    def memory(self, **options):
        owner = M.UltraNeuralSubstrate(16, 19, owner_id="fixture:memory", **options)
        self.addCleanup(owner.close); self.addCleanup(owner.retry_cleanup)
        owner.learn("alpha beta gamma", source="fixture")
        owner.learn("beta gamma delta", source="fixture")
        return owner

    def test_actual_native_memory_moves_all_regions_with_full_logical_equality(self):
        owner = self.memory()
        before = U._full_digest(owner)
        originals = (owner.neurons, owner.neuron_vectors, owner.assemblies, owner.assembly_vectors, owner.synapses)
        result = U.migrate_ultra_substrate_to_paged(owner, Path(self.temp.name))
        self.assertFalse(result["alreadyPaged"])
        self.assertEqual(U._full_digest(owner), before)
        self.assertIs(type(owner.synapses), U.UltraSqlSynapses)
        self.assertIs(type(owner.neurons), U.UltraCacheNeurons)
        self.assertTrue(all(name not in owner.__dict__ for name in M._REGIONS))
        self.assertTrue(all(getattr(owner, name) is not prior for name, prior in zip(M._REGIONS, originals)))
        with self.assertRaisesRegex(RuntimeError, "complete root"): owner.neurons = {}
        owner.learn("delta alpha", source="after-paging")
        _activity, recalled = owner.recall_vector(torch.ones(16), workspace_slots=2)
        self.assertTrue(recalled)
        self.assertEqual(owner._growth_leases, [])
        owner._validate_closure()

    def test_exact_source_provenance_and_explicit_retained_text_are_not_shortened(self):
        owner = self.memory()
        text, label = "explicit owned text " * 8, "safe-" + "long-label" * 50
        owner.learn(text, source=label, retain_source_text=True)
        before = U._full_digest(owner)
        U.migrate_ultra_substrate_to_paged(owner, Path(self.temp.name))
        self.assertEqual(U._full_digest(owner), before)
        retained = [record for record in owner.assemblies if "source_text" in record]
        self.assertTrue(retained); self.assertEqual(retained[-1]["source"], label)
        owner.learn("next explicit text", source=label, retain_source_text=True)
        self.assertEqual(owner.assemblies[-1]["source_text"], "next explicit text")

    def test_actual_idle_selector_and_following_learning_use_separate_owned_scratch_path(self):
        owner = self.memory()
        U.migrate_ultra_substrate_to_paged(owner, Path(self.temp.name))
        selector = importlib.import_module(PACKAGE + ".paged_idle_selection")
        first = selector.select_paged_idle_workspace(owner, 2)
        self.assertTrue(first)
        cache = owner._paged_authority.cache
        self.assertEqual(set(path.name for path in cache.directory.iterdir()), set(U._FILES))
        owner.learn("new idle membership", source="fixture")
        self.assertTrue(selector.select_paged_idle_workspace(owner, 2))
        cache._record_files()

    def test_recall_cancellation_is_fenced_and_completed_results_outlive_old_scope(self):
        owner = self.memory()
        U.migrate_ultra_substrate_to_paged(owner, Path(self.temp.name))
        cache = owner._paged_authority.cache
        cue = owner.assembly_vectors[next(iter(owner.assembly_vectors))]
        before = U._full_digest(owner); attempts, stop = [], [False]
        def cancel():
            for action in (owner.close, lambda: owner.learn("forbidden callback", source="callback"),
                    lambda: owner.clear_attention_activity("forbidden"), cache.close):
                with self.assertRaises(RuntimeError): action()
                attempts.append(True)
            return stop[0]
        _signal, first = owner.recall_vector(cue, workspace_slots=2, record_activity=False, cancelled=cancel)
        self.addCleanup(first.close)
        self.assertTrue(first); self.assertTrue(attempts)
        self.assertEqual(U._full_digest(owner), before)
        old_graph = owner._paged_recall_graph[1]
        stop[0] = True
        self.assertTrue(first[0]["assembly_id"])
        _signal, second = owner.recall_vector(cue, workspace_slots=2, record_activity=False, cancelled=lambda: False)
        self.addCleanup(second.close)
        self.assertIs(owner._paged_recall_graph[1], old_graph)
        self.assertTrue(second)
        with self.assertRaises((InterruptedError, importlib.import_module(PACKAGE + ".paged_vector_scoring").PagedVectorScoringCancelled)):
            owner.recall_vector(cue, workspace_slots=2, record_activity=False, cancelled=cancel)
        self.assertEqual(U._full_digest(owner), before)
        self.assertTrue(first[0]["assembly_id"]); self.assertTrue(second[0]["assembly_id"])

    def test_disk_refusal_preserves_every_original_region_and_logical_state(self):
        owner = self.memory(); before = U._full_digest(owner)
        originals = tuple(getattr(owner, name) for name in M._REGIONS)
        def refuse(*_): raise MemoryError("inert disk admission refusal")
        with self.assertRaisesRegex(MemoryError, "disk admission"):
            U.migrate_ultra_substrate_to_paged(owner, Path(self.temp.name), reserve_spill=refuse)
        self.assertIsNone(owner._paged_authority)
        self.assertTrue(all(getattr(owner, name) is value for name, value in zip(M._REGIONS, originals)))
        self.assertEqual(U._full_digest(owner), before)
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    def test_cancellation_after_candidate_rows_keeps_original_closure(self):
        owner = self.memory(); before = U._full_digest(owner)
        calls = 0
        def cancel():
            nonlocal calls
            calls += 1
            return calls > 14
        with self.assertRaises(InterruptedError):
            U.migrate_ultra_substrate_to_paged(owner, Path(self.temp.name), cancelled=cancel)
        self.assertIsNone(owner._paged_authority)
        self.assertEqual(U._full_digest(owner), before)
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    def test_store_restore_streams_directly_to_all_paged_regions_and_preserves_old_reader(self):
        owner = self.memory(); before = U._full_digest(owner)
        store = S.UltraStateStore(Path(self.temp.name).resolve() / "store", owner.owner_id, chunk_bytes=128)
        self.addCleanup(store.close)
        pointer = owner.save(store, 4)
        U.migrate_ultra_substrate_to_paged(owner, Path(self.temp.name) / "old")
        reader = owner.pin_metadata_reader(); self.addCleanup(reader.close)
        identifier = next(iter(owner.neurons)); payload = reader.vector_payload(identifier)
        # A direct paged restore must not fill then export a resident vector
        # corpus; its per-row SQL append path is the actual authority.
        with patch.object(M.UltraPackedTernaryVectors, "append_row_payload", side_effect=AssertionError("resident restore forbidden")):
            restored = M.UltraNeuralSubstrate.load(store, pointer, paged_cache_parent=Path(self.temp.name) / "restored")
        self.addCleanup(restored.close); self.addCleanup(restored.retry_cleanup)
        self.assertIs(type(restored.neurons), U.UltraCacheNeurons)
        self.assertEqual(U._full_digest(restored), before)
        self.assertEqual(restored.paging_binding["source"], pointer.record())
        self.assertEqual(restored._growth_leases, [])
        old_path = owner._paged_authority.cache.path
        owner.close(); self.assertTrue(old_path.exists())
        self.assertEqual(reader.vector_payload(identifier), payload)
        reader.close(); self.assertFalse(old_path.exists())
        restored.learn("another observation", source="fixture")
        restored._validate_closure()

    def test_restored_sqlite_memory_can_be_saved_again_with_exact_vector_revision(self):
        owner = self.memory(); before = U._full_digest(owner)
        store = S.UltraStateStore(Path(self.temp.name).resolve() / "resaved-store", owner.owner_id, chunk_bytes=128)
        self.addCleanup(store.close)
        first = owner.save(store, 1)
        restored = M.UltraNeuralSubstrate.load(store, first, paged_cache_parent=Path(self.temp.name) / "resaved-cache")
        self.addCleanup(restored.close); self.addCleanup(restored.retry_cleanup)
        status = restored.assemblies.index.status()
        self.assertEqual(status["vectorRevision"], restored.neuron_vectors.revision)
        self.assertEqual(status["vectorRevision"], restored.neuron_vectors.status()["revision"])
        second = restored.save(store, 2)
        reloaded = M.UltraNeuralSubstrate.load(store, second, paged_cache_parent=Path(self.temp.name) / "second-cache")
        self.addCleanup(reloaded.close); self.addCleanup(reloaded.retry_cleanup)
        self.assertEqual(U._full_digest(restored), before)
        self.assertEqual(U._full_digest(reloaded), before)

    def test_store_v2_preserves_resistance_and_exact_tombstone_bytes_in_both_restore_modes(self):
        owner = self.memory()
        identifier = next(iter(owner.synapses)); slot = owner.synapses.slot(identifier)
        block_index, position = divmod(slot, 256)
        block = owner.synapses._blocks[block_index]
        owner.synapses.restore_packed_block(block_index, block.matrix.apply_local_updates([
            C.UltraConnectionUpdate(0, position, resistance=15)]))
        record = dict(owner.synapses[identifier]); record["id"] = "fixture:tombstone"; record.pop("parallel_count", None)
        owner.synapses.set_at_slot(record["id"], record, slot=256)
        del owner.synapses[record["id"]]
        owner.synapses.restore_packed_block(1, owner.synapses._blocks[1].matrix.apply_local_updates([
            C.UltraConnectionUpdate(0, 0, sign=-1, strength=26, resistance=7)]))
        exact = b"".join(owner.synapses.iter_packed_chunks(chunk_bytes=7))
        before = U._full_digest(owner)
        store = S.UltraStateStore(Path(self.temp.name).resolve() / "all-packed", owner.owner_id, chunk_bytes=31)
        self.addCleanup(store.close); pointer = owner.save(store, 2)
        pool = PC.UltraPagePool(Path(self.temp.name).resolve() / "same-pool", owner.owner_id, page_bytes=64)
        self.addCleanup(pool.close)
        for parent, selected_pool in ((None, None), (Path(self.temp.name) / "paged-all", pool)):
            restored = M.UltraNeuralSubstrate.load(store, pointer, pool=selected_pool, paged_cache_parent=parent)
            try:
                self.assertEqual(b"".join(restored.synapses.iter_packed_chunks(chunk_bytes=7)), exact)
                self.assertEqual(U._full_digest(restored), before)
                self.assertEqual(restored.synapses.next_slot, 257)
                self.assertEqual(restored.synapses._blocks[block_index].matrix.contact(0, position).resistance, 15)
                self.assertEqual(restored.synapses._blocks[1].matrix.contact(0, 0).weight, -26)
                if selected_pool is not None:
                    self.assertIs(restored.synapses._blocks[1].matrix.pool, pool)
            finally: restored.retry_cleanup(); restored.close()
        pool.collect()

    def test_store_v1_and_malformed_graph_packed_closure_are_explicitly_rejected(self):
        owner = self.memory(); before = U._full_digest(owner)
        for case in ("v1", "reserved", "disagreement", "extra"):
            state = owner._capture(64)
            raw = bytearray(b"".join(owner.synapses.iter_packed_chunks()))
            if case == "v1": state["version"] = 1
            elif case == "reserved": raw[16] = raw[16] & ~3 | 3
            elif case == "disagreement":
                code = raw[16] & 3
                raw[16] = raw[16] & ~3 | (0 if code != 0 else 2)
            else: raw.extend(b"unexpected")
            state["blobs"]["graphPacked"] = bytes(raw)
            store = S.UltraStateStore(Path(self.temp.name).resolve() / case, owner.owner_id, chunk_bytes=64)
            try:
                store.save(state, 1)
                with self.assertRaises(ValueError):
                    M.UltraNeuralSubstrate.load(store, paged_cache_parent=Path(self.temp.name) / (case + "-cache"))
            finally: store.close()
            self.assertEqual(U._full_digest(owner), before)

    def test_packed_restore_failure_retires_entire_private_candidate_not_live_input(self):
        owner = self.memory(); before = U._full_digest(owner)
        store = S.UltraStateStore(Path(self.temp.name).resolve() / "packed-fault", owner.owner_id, chunk_bytes=64)
        self.addCleanup(store.close); owner.save(store, 1)
        held, sequence = {}, 0
        def reserve(size, purpose):
            nonlocal sequence
            sequence += 1; held[sequence] = (size, purpose); return sequence
        parent = Path(self.temp.name) / "packed-fault-cache"
        with patch.object(U.UltraSqlSynapses, "restore_packed_block", side_effect=MemoryError("packed block staging denied")):
            with self.assertRaisesRegex(MemoryError, "packed block staging"):
                M.UltraNeuralSubstrate.load(store, resources=H.ResourceHooks(reserve, lambda token: held.pop(token)), paged_cache_parent=parent)
        self.assertEqual(held, {}); self.assertEqual(list(parent.iterdir()), [])
        self.assertEqual(U._full_digest(owner), before)

    def test_malformed_paged_restore_discards_only_candidate_and_its_leases(self):
        owner = self.memory(); before = U._full_digest(owner)
        state = owner._capture(128); state["counts"]["synapses"] += 1
        store = S.UltraStateStore(Path(self.temp.name).resolve() / "bad-store", owner.owner_id, chunk_bytes=128)
        self.addCleanup(store.close); store.save(state, 1)
        held, sequence = {}, 0
        def reserve(size, label):
            nonlocal sequence
            sequence += 1; held[sequence] = (size, label); return sequence
        resources = H.ResourceHooks(reserve, lambda token: held.pop(token))
        directory = Path(self.temp.name) / "failed-restore"
        with self.assertRaisesRegex(ValueError, "count"):
            M.UltraNeuralSubstrate.load(store, resources=resources, paged_cache_parent=directory)
        self.assertEqual(held, {})
        self.assertEqual(list(directory.iterdir()), [])
        self.assertEqual(U._full_digest(owner), before)

    def test_graph_disk_refusal_before_publish_keeps_canonical_old_block_and_charge(self):
        cache = self.cache(); graph = self.graph(cache)
        graph["first"] = self.contact("first", 26)
        old = graph._blocks[0]
        with patch.object(cache, "_reserve_disk", side_effect=MemoryError("graph admission denied")):
            with self.assertRaisesRegex(MemoryError, "graph admission"):
                graph["first"]["connection_strength"] = 25
        self.assertIs(graph._blocks[0], old)
        self.assertEqual(graph["first"]["connection_strength"], 26)
        graph["first"]["connection_strength"] = 24
        self.assertEqual(graph["first"]["connection_strength"], 24)

    def test_retirement_release_failure_keeps_owned_receipt_and_is_retryable_after_unlink(self):
        held, sequence, fail = {}, 0, False
        def reserve(size, label):
            nonlocal sequence
            sequence += 1; held[sequence] = label; return sequence
        def release(token):
            nonlocal fail
            if fail and held[token] == "Ultra metadata SQLite live cache and owner":
                fail = False; raise OSError("inert retirement fault")
            del held[token]
        cache = self.cache(resources=H.ResourceHooks(reserve, release))
        self.populate(cache); fail = True
        with self.assertRaises(U.UltraCacheCleanupError) as caught: cache.close()
        self.assertIs(caught.exception.retirement_owner, cache)
        self.assertTrue(held)
        cache.retry_cleanup()
        self.assertFalse(cache.directory.exists()); self.assertEqual(held, {})

    def test_unknown_or_replaced_cleanup_entry_is_preserved_without_deleting_owned_files(self):
        cache = self.cache(); self.populate(cache)
        intruder = cache.directory / "caller-evidence.txt"
        intruder.write_text("not owned by cache")
        with self.assertRaisesRegex(ValueError, "unknown"): cache.close()
        self.assertTrue(cache.path.exists()); self.assertEqual(intruder.read_text(), "not owned by cache")
        intruder.unlink()  # Fixture removes only its own deliberately added file.
        cache.retry_cleanup(); self.assertFalse(cache.directory.exists())

    def test_post_sql_commit_resource_failure_preserves_joint_graph_state_and_retry_receipt(self):
        cache = self.cache(); graph = self.graph(cache)
        graph["first"] = self.contact("first", 26)
        original = cache._commit_disk
        prior_epoch = graph._epochs[0]
        def fail():
            if graph._epochs[0] != prior_epoch: raise OSError("inert post-commit accounting fault")
            return original()
        with patch.object(cache, "_commit_disk", fail):
            with self.assertRaises(U.UltraCacheCleanupError) as caught:
                graph["first"]["connection_strength"] = 25
        self.assertTrue(caught.exception.committed)
        cache.retry_cleanup()
        self.assertEqual(graph["first"]["connection_strength"], 25)
        self.assertEqual(cache._connection.execute("SELECT epoch FROM ultra_graph_blocks WHERE block_id=0").fetchone()[0], graph._epochs[0])

    def test_last_reader_retains_composite_graph_and_cache_cleanup_after_fault(self):
        held, sequence, fail = {}, 0, False
        def reserve(size, label):
            nonlocal sequence
            sequence += 1; held[sequence] = label; return sequence
        def release(token):
            nonlocal fail
            if fail:
                fail = False; raise OSError("inert old-root retirement fault")
            del held[token]
        cache = self.cache()
        graph = U.UltraSqlSynapses(cache, resources=H.ResourceHooks(reserve, release), block_contacts=8)
        self.addCleanup(graph.close)
        graph["first"] = self.contact("first", 26)
        reader = cache.pin_reader(); graph["first"]["connection_strength"] = 25
        graph.close(); self.assertFalse(cache.close())
        fail = True
        with self.assertRaises(U.UltraReaderCleanupError) as caught: reader.close()
        self.assertIs(caught.exception.retirement_owner, reader)
        self.assertTrue(held); self.assertFalse(reader._closed)
        reader.retry_cleanup()
        self.assertTrue(reader._closed); self.assertTrue(cache._closed)
        self.assertEqual(held, {}); self.assertFalse(cache.directory.exists())

    def test_admission_callback_cannot_close_or_invalidate_a_held_reader(self):
        target, attempts = [None], []
        class Lease:
            def release(self): pass
        def reserve(size, label):
            if target[0] is not None:
                for operation in (target[0].close, target[0].cache.graph.close):
                    with self.assertRaises(RuntimeError): operation()
                    attempts.append(label)
            return Lease()
        cache = self.cache(resources=H.ResourceHooks(reserve)); self.populate(cache)
        graph = self.graph(cache); graph["first"] = self.contact("first", 26)
        reader = cache.pin_reader(); target[0] = reader
        payload = reader.vector_payload("a")
        self.assertTrue(attempts); self.assertIsNotNone(reader._connection)
        self.assertEqual(reader.vector_payload("a"), payload)
        self.assertFalse(cache._deferred_graph)
        target[0] = None; reader.close()

    def test_actual_brain_ingestion_dispatch_uses_real_native_ram_and_each_file_spill_lease(self):
        offload = importlib.import_module(PACKAGE + ".offload")
        ledger_module = importlib.import_module(PACKAGE + ".shared_resource_ledger")
        host_module = importlib.import_module(PACKAGE + ".ultra_host_resources")
        root = Path(self.temp.name)
        with patch.dict(os.environ, {}, clear=True):
            ledger = ledger_module.SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _pid: True)
            reading = offload.ResourceReading(256 * offload.MIB, 240 * offload.MIB, offload.MIB,
                128 * offload.GIB, 100 * offload.GIB)
            policy = offload.ResourcePolicy(root, hardware_tier="ultra-workstation", ram_reserve_bytes=offload.MIB,
                disk_reserve_bytes=offload.MIB, shared_resource_owner_id="brain/fixture", shared_storage_pool_bytes=128 * offload.MIB,
                shared_ledger=ledger, reading_provider=lambda: reading)
            bound = host_module.UltraHostResources(policy)
            owner = self.memory(resources=bound.hooks())
            host = types.SimpleNamespace(memory=owner, resource_policy=policy, config=types.SimpleNamespace(disk_state_offload=True),
                _live_paging_cache_directory=root / "actual-native-host", _paged_substrate_required=False)
            # Execute the real method body, not OmniCortex.__init__ or an app
            # brain. The default native branch imports, but must not run.
            tree = ast.parse((ROOT / "engine/omni_core/brain.py").read_text())
            function = next(item for item in ast.walk(tree) if isinstance(item, ast.FunctionDef) and item.name == "_ensure_paged_ingestion_substrate")
            namespace = {"__package__": PACKAGE}
            exec(compile(ast.Module(body=[function], type_ignores=[]), "actual-ingestion-dispatch", "exec"), namespace)
            namespace["_ensure_paged_ingestion_substrate"](host, 0, force=True)
            self.assertTrue(host._paged_substrate_required)
            cache = owner._paged_authority.cache
            self.assertEqual(set(cache._disk_roots), set(U._FILES))
            measured = sum(U._physical(cache.directory / name) for name in U._FILES)
            self.assertEqual(ledger.status()["pendingSpillBytes"], 0)
            self.assertEqual(ledger.status()["physicalSpillUsageBytes"], measured)
            cue = owner.assembly_vectors[next(iter(owner.assembly_vectors))]
            _signal, recalled = owner.recall_vector(cue, workspace_slots=2)
            self.addCleanup(recalled.close)
            self.assertTrue(recalled)
            self.assertGreaterEqual(len(cache._scratch_owners), 2)
            scratch_bytes = sum(path.stat().st_blocks * 512 for scratch in cache._scratch_owners.values()
                for path in scratch.directory.iterdir())
            metadata_bytes = sum(U._physical(cache.directory / name) for name in U._FILES)
            self.assertEqual(ledger.status()["physicalSpillUsageBytes"], metadata_bytes + scratch_bytes)
            reader = owner.pin_metadata_reader(); self.addCleanup(reader.close)
            identifier = next(iter(owner.neurons)); original = reader.vector_payload(identifier)
            owner.close()
            self.assertTrue(cache.path.exists()); self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
            self.assertEqual(reader.vector_payload(identifier), original)
            reader.close(); ledger.reconcile_owner("brain/fixture")
            self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
            self.assertTrue(recalled[0]["assembly_id"])
            recalled.close(); ledger.reconcile_owner("brain/fixture")
            self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)
            self.assertEqual(ledger.status()["pendingSpillBytes"], 0)
            self.assertEqual(ledger.status()["ramEscrowBytes"], 0)


if __name__ == "__main__": unittest.main()
