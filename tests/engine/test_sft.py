"""Real staged-file ingestion with a label recorder; no model or brain is constructed."""

from contextlib import contextmanager, nullcontext
import io
import json
from pathlib import Path
import sys
import tempfile
from threading import RLock
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from omni_core.brain import AdaptiveBrain, ChatGenerationCancelled, PackedOnlyOptimizer
from omni_core.datasets import DatasetCoverage
from omni_core.offload import NeuralStateResourcePause
from omni_core.tokenizer import ByteTokenizer


SELECTION = "sft-4d763a79-f9fb-40f5-b337-2afbfb85e2cd"


def pair(answer, question="UNLABELLED"):
    return json.dumps({"omniSft": SELECTION,
                       "messages": [{"role": "user", "content": question},
                                    {"role": "assistant", "content": answer}]})


class LabelRecorder:
    """Observe the learner's actual masked labels at the decoder boundary."""
    def __init__(self):
        self.labels, self.lengths, self.native = [], [], False
        self.loss = torch.tensor(2., requires_grad=True)

    def __call__(self, ids, *, memory_bias, labels):
        self.lengths.append(ids.shape[1])
        self.labels.extend(labels[labels != ByteTokenizer.pad_id].tolist())
        if hasattr(self, "_ultra_native_registry_domain") and not self.native:
            raise AssertionError("Ultra targets escaped the native training batch")
        return {"loss": self.loss}


class Fixture:
    # Exercise the actual ingest/target methods and schema checks. There is
    # deliberately no learn_experience or streaming transcript learner here.
    ingest = AdaptiveBrain.ingest
    _apply_supervised_dialogue = AdaptiveBrain._apply_supervised_dialogue
    _optimize_dialogue_pair = AdaptiveBrain._optimize_dialogue_pair
    _optimize_exact_dialogue_pair = AdaptiveBrain._optimize_exact_dialogue_pair
    _local_exact_dialogue_windows = AdaptiveBrain._local_exact_dialogue_windows
    _check_neural_learning_boundary = AdaptiveBrain._check_neural_learning_boundary
    _typed_dialogue_pairs = staticmethod(AdaptiveBrain._typed_dialogue_pairs)
    _media_result_from_accumulator = AdaptiveBrain._media_result_from_accumulator
    _empty_media_coverage = AdaptiveBrain._empty_media_coverage
    _empty_media_accumulator = staticmethod(AdaptiveBrain._empty_media_accumulator)
    _checkpoint_media_accumulator = AdaptiveBrain._checkpoint_media_accumulator
    _ingestion_v3_manifest_hashes = staticmethod(AdaptiveBrain._ingestion_v3_manifest_hashes)
    _record_prefix_digest = staticmethod(AdaptiveBrain._record_prefix_digest)
    _require_complete_ingestion_coverage = staticmethod(AdaptiveBrain._require_complete_ingestion_coverage)
    _validated_completed_ingestions = AdaptiveBrain._validated_completed_ingestions
    _validated_ingestion_checkpoints = AdaptiveBrain._validated_ingestion_checkpoints
    _v3_committed_substrate_generations = staticmethod(AdaptiveBrain._v3_committed_substrate_generations)
    _ingestion_checkpoint_records = 128
    brain_id = "fixture"
    device = "cpu"
    tokenizer = ByteTokenizer()
    _snapshot_slow_transaction_state = _named_slow_parameters = metrics = staticmethod(dict)
    _ensure_optimizer_resident = _maintain_neural_state_resources = _clear_allocator_recovery_pause = staticmethod(dict)
    _ensure_paged_ingestion_substrate = _restore_slow_transaction_state = lambda self, _: None
    _trainable_modules = staticmethod(tuple)
    _commit_slow_anchors = AdaptiveBrain._commit_slow_anchors
    _sync_stability_state = AdaptiveBrain._sync_stability_state
    _stability_penalty = AdaptiveBrain._stability_penalty
    _accumulate_slow_importance = AdaptiveBrain._accumulate_slow_importance
    _drain_packed_stability_events = AdaptiveBrain._drain_packed_stability_events
    idea_adapter = _idea_model_vector = lambda self, x: x

    def __init__(self):
        self.config = NS(hardware_tier="fixture", native_architecture=None, max_seq_len=64, grad_clip=1.,
                         video_frames=1, audio_samples=1, metaplasticity=True,
                         slow_stability_strength=.025, slow_importance_decay=.97)
        self.slow_anchors, self.slow_importance = {}, {}
        self.decoder = LabelRecorder()
        self._optimizer = NS(param_groups=[{"params": [self.decoder.loss]}], zero_grad=lambda **_: None, step=lambda: None)
        self.resource_policy = NS(status=lambda **_: {"memoryPressure": False, "diskPressure": False},
                                  reading_provider=True, reserve_ram=lambda size, name: nullcontext())
        self.memory = NS(ideas=[], concepts=[], neurons=[], synapses=[], assemblies=[], synaptic_use_count=lambda: 0,
                         vector_for_text=lambda x: x, persistence_manifest={"format": "omni-substrate-shards",
                         "formatVersion": 3, "activeGeneration": "d"*64, "contentSha256": "d"*64,
                         "counts": {"neurons": 0, "assemblies": 0, "synapses": 0}})
        self.router = NS(synapses=NS(plasticity_events=torch.tensor(0)))
        self.counters = {"training_steps": 0, "metaplastic_updates": 0}
        self.completed_ingestions, self.training_sources, self.ingestion_checkpoints = [], [], {}
        self.events = NS(append=lambda *args: None)
        self.window = 9
        self.engine_path = Path("fixture")
        self.mutable_state_manifest = {"activeGeneration": "e"*64}

    def parameter_checksum(self):
        return "%064x" % self.counters["training_steps"]

    def _experience_chunks(self, _transcript):
        raise AssertionError("SFT must not enter ordinary transcript training")

    def _training_resource_plan(self):
        return {"windowTokens": self.window, "pauseBeforeStep": False}

    def _streaming_neural_storage_plan(self, size):
        return {"trainingResourcePlan": self._training_resource_plan(), "projectedDetailedBytes": 1,
                "trainingSequenceTokens": self.window, "physicalBatchRecords": 2, "gradientAccumulation": 2,
                "resourceStatus": self.resource_policy.status()}

    def save(self):
        if self.ingestion_checkpoints:
            self.replay = self.paged_working_memory = NS(checkpoint=dict)
            self._fresh_attention_paged_clear_pending = False
            self._joint_artifact_cache, self.ingestion_joint_generation = {}, None
            with patch("omni_core.brain.stage_joint_generation", side_effect=lambda *a, **kw: kw):
                AdaptiveBrain._bind_ingestion_checkpoint_generation(self, self.mutable_state_manifest)
            self._validated_ingestion_checkpoints(self.ingestion_checkpoints)


class SftTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / (SELECTION + ".jsonl")
        self.fixture = Fixture()

    def apply(self, key="a", **kwargs):
        return self.fixture.ingest(path=str(self.path), supervised_fine_tuning=True, policy="encode",
                                   transaction_key=key*64, allow_replay=True, **kwargs)

    def test_v3_only_labels_assistant_bytes_and_one_eos_per_pair(self):
        self.path.write_text(pair("éabc") + "\n" + pair(" Z\n", "q"*70000))
        samples = []
        def observe(_value, _message, data=None):
            if data:
                samples.append(data["datasetProgress"]["coverage"])
        result = self.apply(progress=observe)
        self.assertEqual(samples[0]["tokenGoal"], 10)
        self.assertEqual(samples[1]["trainedTokens"], 6)
        self.assertEqual(result["coverage"]["trainedTokens"], 10)
        self.assertGreaterEqual(result["coverage"]["tokenTimeMs"], 0)
        self.assertEqual(self.fixture.decoder.labels, [198, 172, 100, 101, 102, 2, 35, 93, 13, 2])
        self.assertLessEqual(max(self.fixture.decoder.lengths), 9)
        self.assertEqual(result["parameterUpdateSteps"], 2)
        self.assertEqual(result["meanLoss"], 2.)
        self.assertEqual(result["source"]["completionReceipt"]["committedRecords"], 2)
        self.assertTrue(self.apply()["idempotentCompletion"])
        self.assertEqual(self.fixture.counters["training_steps"], 2)
        self.apply("b")
        self.assertEqual(self.fixture.counters["training_steps"], 4)

    def test_regular_text_counts_training_targets_not_file_or_padding_bytes(self):
        source = self.path.with_suffix(".txt")
        source.write_text("  café!  ", encoding="utf-8")
        f = self.fixture
        f.config.online_learning = True
        f._experience_chunks = AdaptiveBrain._experience_chunks
        f._reading_chunk_importances = lambda chunks: [1.] * len(chunks)
        f._integrate_reading_record = lambda *args, **kwargs: None
        f._can_retain_native_action_policy = lambda: False
        f.learn_experience = lambda *args, **kwargs: {"assembly_id": "sample", "training": {"loss": 1.}}
        f.memory.vector_for_text = lambda _: torch.zeros(1)
        f._optimize_streaming_experience_batch = lambda records, **kwargs: {
            "loss": 1., "records": len(records), "physical_batch_records": 2, "training_sequence_tokens": 9,
            "optimizer_steps": 1}
        result = f.ingest(path=str(source), policy="encode", transaction_key="b"*64)
        self.assertEqual(result["coverage"]["trainedTokens"], 7)  # Six UTF-8 bytes + EOS
        self.assertEqual(result["coverage"]["tokenGoal"], 7)

    def test_refuses_invalid_rows_even_after_a_valid_pair_before_learning(self):
        for row in ("", "{}", '{"text":"plain"}', "invalid", pair(" "), pair("a\x00b"),
                    pair("A").replace(SELECTION, SELECTION[:-1] + "f"),
                    pair("A").replace('"content":', '"content":"B","content":'),
                    pair("a").replace('"assistant"', '"user"')):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.path.write_text(pair("A") + "\n" + row if row else "")
                self.apply()
        self.assertEqual(self.fixture.decoder.labels, [])
        self.assertEqual(self.fixture.completed_ingestions, [])

    def test_shared_reader_preserves_exact_typed_pair_and_source_extent(self):
        from omni_core.sft import iter_sft_records
        raw = (pair(" A\n", " Q ") + "\n").encode()
        coverage = DatasetCoverage()
        record, = iter_sft_records(io.BytesIO(raw), "verified", coverage, policy=self.fixture.resource_policy,
                                   check=lambda: None, expected_id=SELECTION)
        self.assertEqual(record.text, "human:  Q \nbrain:  A\n")
        self.assertEqual(record.provenance["dialoguePairs"], [{"human": " Q ", "brain": " A\n"}])
        self.assertEqual(coverage.processed_bytes, len(raw))

    def test_pauses_instead_of_increasing_an_unadmitted_context(self):
        self.path.write_text(pair("A"))
        self.fixture.window = 7
        with self.assertRaises(NeuralStateResourcePause):
            self.apply()
        self.assertEqual(self.fixture.decoder.labels, [])

    def test_direct_exact_pair_needs_no_sft_cancellation_hook(self):
        # Existing Standard regional shells call the exact optimizer directly.
        self.fixture._check_neural_learning_boundary = None
        result = self.fixture._optimize_exact_dialogue_pair("q", "abcde", "cue", 1, False, 8)
        self.assertEqual(result["target_tokens"], 6)
        self.assertEqual(self.fixture.decoder.labels, [100, 101, 102, 103, 104, 2])

    def test_sft_cancellation_between_windows_stops_before_publication(self):
        self.path.write_text(pair("abcde"))
        self.fixture._learning_cancel_check = lambda: bool(self.fixture.decoder.labels)
        with self.assertRaises(ChatGenerationCancelled):
            self.apply()
        self.assertEqual(self.fixture.decoder.labels, [100, 101])
        self.assertEqual(self.fixture.counters["training_steps"], 0)
        self.assertEqual(self.fixture.completed_ingestions, [])

    def test_resume_from_v3_checkpoint_trains_only_pending_pairs(self):
        self.path.write_text(pair("A") + "\n" + pair("B"))
        self.fixture._ingestion_checkpoint_records = 1

        def interrupt(_value, _detail, data=None):
            if data and data["datasetProgress"]["checkpointCommitted"]:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.apply(progress=interrupt)
        generation = self.fixture.ingestion_joint_generation
        recovered = NS(manifest={"cursor": generation["cursor"], "coverage": generation["coverage"],
                                 "neuralState": {"generationId": "e"*64},
                                 "substrateState": {"generationId": "d"*64}})
        with patch("omni_core.brain.recover_joint_generation", return_value=recovered):
            result = self.apply()
        self.assertEqual(result["recordRecovery"]["resumedRecords"], 1)
        self.assertEqual(result["coverage"]["trainedTokens"], 4)
        self.assertEqual(result["parameterUpdateSteps"], 2)
        self.assertEqual(self.fixture.decoder.labels, [68, 2, 69, 2])

    def test_ultra_trains_inside_native_batch_and_drains_events_only_after_publication(self):
        from omni_core.ultra_torch import UltraTorchMatrixOwner
        self.path.write_text(pair("abc"))
        self.fixture.decoder._ultra_native_registry_domain = object()
        self.fixture.config.hardware_tier = "ultra-workstation"
        self.fixture._optimizer = PackedOnlyOptimizer()
        # Exercise the real mutation guard/drain without constructing a
        # projection, acquiring learned storage or running a neural module.
        packed = object.__new__(UltraTorchMatrixOwner)
        packed.__dict__.update(_lock=RLock(), _mutation_phase=None, _closed=False,
                               _retired_leases=[], _pending_stability_events=0)
        self.fixture._trainable_modules = lambda: (NS(modules=lambda: (packed,)),)

        @contextmanager
        def native(owner):
            owner.decoder.native = True
            packed.__dict__["_ultra_native_deferred_step"] = object()
            try:
                yield NS(set_gradient_scale=lambda scale: None)
                packed._pending_stability_events += 2
            finally:
                del packed.__dict__["_ultra_native_deferred_step"]
                owner.decoder.native = False

        with patch("omni_core.ultra_native_training.native_training_batch", native):
            self.apply()
        self.assertEqual(self.fixture.decoder.labels, [100, 101, 102, 2])
        self.assertFalse(self.fixture.decoder.native)
        self.assertEqual(self.fixture.counters["metaplastic_updates"], 2)
        self.assertEqual(packed._pending_stability_events, 0)

    def test_ultra_resume_requires_current_native_binding_not_legacy_shards(self):
        from omni_core import ultra_complete_state as native
        from omni_core.ultra_state_store import StatePointer
        self.path.write_text(pair("A") + "\n" + pair("B"))
        f = self.fixture
        f._ingestion_checkpoint_records = 1

        def interrupt(_value, _detail, data=None):
            if data and data["datasetProgress"]["checkpointCommitted"]:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.apply(progress=interrupt)
        f.config.hardware_tier = "ultra-workstation"
        f.ultra_state_manifest = {"pointer": "parent"}
        pointer = StatePointer("fixture", "gen-" + "1"*32, 1, "a"*64)
        f.mutable_state_manifest = native.neural_component(pointer)
        f.memory.persistence_manifest = native.memory_component(pointer, f.memory)
        history = dict(count=0, highWaterId=0, allocationSequence=0, rowSha256="d"*64)
        binding = dict(format=native.SOURCE_BINDING, version=1, neural=f.mutable_state_manifest,
                       memory=f.memory.persistence_manifest, parameterChecksum=f.parameter_checksum(),
                       replay=history, working=history)
        native.bind_ingestion(f, binding)
        body = {"ingestion_joint_generation": f.ingestion_joint_generation}
        state = {"brainId": f.brain_id, "metadata": body, "binding": binding}
        owner = NS(host_store=NS(load=lambda pointer, *, lazy: state), resources=None, _retain=None)
        with patch.object(native, "owned_complete_state", return_value=owner), \
                patch.object(native, "validate_parent", return_value=(pointer, body)), \
                patch("omni_core.whole_brain_catalog.read_owned_json",
                      return_value=({"ultra_state": f.ultra_state_manifest}, "e"*64)):
            f.counters["training_steps"] = 3
            with self.assertRaises(ValueError):
                self.apply()
            f.counters["training_steps"] = 1
            f._ingestion_checkpoint_records = 128
            f.save = lambda: None
            self.apply()
        self.assertEqual(f.decoder.labels, [68, 2, 69, 2])
