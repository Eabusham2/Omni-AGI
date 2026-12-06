"""Data/transaction checks only: never import or construct a neural brain."""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types
import unittest


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "_omni_final_replay_data"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
curriculum = importlib.import_module(PACKAGE + ".ground_up")


class Owner:
    """Only the non-neural transaction boundary used by the real replay."""
    def __init__(self):
        self.config = types.SimpleNamespace(origin_kind="ground-up", online_learning=True)
        self.ground_up_training_manifest = curriculum.current_ground_up_curriculum_manifest()
        self.ground_up_training_manifest["contentSha256"] = "a" * 64
        self.supplementary_capability_receipts = {}
        self.counters = {"training_steps": 8}
        self.selected_learning = ["selected dataset remains learned"]
        self.learned = []
        self.origin_valid = True
        self.commits = []

    def _verify_ground_up_action_origin(self):
        return self.origin_valid

    def parameter_checksum(self):
        return hashlib.sha256(json.dumps([self.learned, self.counters], sort_keys=True).encode()).hexdigest()

    def _train_starter_tool_curriculum(self, **options):
        if options["trajectories"] is not curriculum.GROUND_UP_TOOL_TRAJECTORIES:
            raise AssertionError("Replay substituted the canonical trajectories")
        if options["negative_examples"] is not curriculum.GROUND_UP_TOOL_NEGATIVE_EXAMPLES:
            raise AssertionError("Replay substituted the canonical negative records")
        self.learned.append("ordinary-memory-cortex-routes-arguments")
        self.counters["training_steps"] += 5
        return {"recordsVisited": 33, "perActionCoverage": True, "ready": False,
                "routeHeadTraining": {"steps": 2, "records": 33, "ready": False},
                "argumentSyntaxTraining": {"steps": 2, "records": 2, "ready": False,
                    "rejected": ["arguments-exceed-decode-budget"] * 25}}

    def _train_starter_action_policy(self):
        self.learned.append("original-action-policy")
        self.counters["training_steps"] += 16
        return {"examples": 34, "steps": 16, "applied": True,
                "rolledBack": False, "calibrated": False}

    def save(self, _receipt):
        self.commits.append(copy.deepcopy({"learned": self.learned,
            "receipts": self.supplementary_capability_receipts, "selected": self.selected_learning}))


class InitialCurriculumReplayTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT / "engine/omni_core/initial_curriculum_replay.py").is_file(),
                        "Exact built-in finishing replay is not implemented")
        self.replay = importlib.import_module(PACKAGE + ".initial_curriculum_replay")

    def test_declaration_binds_all_67_original_records_without_copying_the_corpus(self):
        pack = self.replay.declared_initial_curriculum_replay()
        inventory = json.loads((ROOT / "architecture/initial-origin-material-inventory-v1.json").read_text())
        self.assertEqual(pack["curriculumId"], inventory["curriculumId"])
        self.assertEqual(pack["curriculumSha256"], inventory["curriculumSha256"])
        self.assertEqual(pack["sourceGroups"], inventory["groups"])
        self.assertEqual(pack["recordsExpected"], 67)
        self.assertNotIn("records", pack)

    def test_full_tail_learning_and_receipt_commit_together_without_changing_origin(self):
        owner = Owner()
        original = copy.deepcopy(owner.ground_up_training_manifest)
        result = self.replay.teach_initial_curriculum_replay(owner,
            self.replay.declared_initial_curriculum_replay(), commit=owner.save)
        self.assertEqual(owner.learned, ["ordinary-memory-cortex-routes-arguments", "original-action-policy"])
        self.assertEqual(owner.ground_up_training_manifest, original)
        self.assertEqual(owner.selected_learning, ["selected dataset remains learned"])
        self.assertEqual(result["recordsVisited"], 67)
        self.assertEqual(result["recordGroupsVisited"], {"actionExamples": 34,
            "toolTrajectories": 27, "negativeToolExamples": 6})
        self.assertTrue(result["fullCurriculumReplay"])
        self.assertFalse(result["headOnlyMaintenance"])
        self.assertFalse(result["frozenOriginReplaced"])
        self.assertEqual(result["parameterSteps"], 21)
        self.assertFalse(result["toolCurriculum"]["ready"])
        self.assertFalse(result["toolCurriculum"]["routeHeadTraining"]["ready"])
        self.assertFalse(result["toolCurriculum"]["argumentSyntaxTraining"]["ready"])
        self.assertEqual(len(owner.commits), 1)
        self.assertEqual(owner.commits[0]["receipts"][result["packSha256"]]["sha256"], result["sha256"])

    def test_lost_acknowledgement_reuses_committed_receipt_without_retraining(self):
        owner = Owner()
        pack = self.replay.declared_initial_curriculum_replay()
        first = self.replay.teach_initial_curriculum_replay(owner, pack, commit=owner.save)
        retried = self.replay.teach_initial_curriculum_replay(owner, pack, commit=owner.save)
        self.assertEqual(retried["sha256"], first["sha256"])
        self.assertTrue(retried["duplicate"])
        self.assertEqual(len(owner.learned), 2)
        self.assertEqual(len(owner.commits), 1)

    def test_tampered_source_origin_or_saved_receipt_refuses_before_learning(self):
        pack = self.replay.declared_initial_curriculum_replay()
        for fault in ("source", "origin", "manifest", "manifest-proof", "receipt"):
            with self.subTest(fault=fault):
                owner, selected = Owner(), copy.deepcopy(pack)
                if fault == "source":
                    selected["sourceGroups"][0]["sha256"] = "0" * 64
                elif fault == "origin":
                    owner.origin_valid = False
                elif fault == "manifest":
                    owner.ground_up_training_manifest["sha256"] = "0" * 64
                elif fault == "manifest-proof":
                    owner.ground_up_training_manifest.pop("contentSha256")
                else:
                    owner.supplementary_capability_receipts[pack["sha256"]] = {"packId": pack["id"]}
                with self.assertRaises((ValueError, RuntimeError)):
                    self.replay.teach_initial_curriculum_replay(owner, selected, commit=owner.save)
                self.assertEqual(owner.learned, [])
                self.assertEqual(owner.commits, [])

    def test_interrupted_tail_has_no_completion_receipt_and_never_commits(self):
        owner = Owner()
        checks = iter((False, True))
        with self.assertRaises(InterruptedError):
            self.replay.teach_initial_curriculum_replay(owner,
                self.replay.declared_initial_curriculum_replay(),
                cancel_check=lambda: next(checks), commit=owner.save)
        self.assertEqual(owner.supplementary_capability_receipts, {})
        self.assertEqual(owner.commits, [])

    def test_failed_publication_does_not_leave_an_in_memory_completion_gate(self):
        owner = Owner()
        def fail(_receipt):
            raise OSError("publication refused before durable commit")
        with self.assertRaises(OSError):
            self.replay.teach_initial_curriculum_replay(owner,
                self.replay.declared_initial_curriculum_replay(), commit=fail)
        self.assertEqual(owner.supplementary_capability_receipts, {})
        self.assertEqual(owner.commits, [])

    def test_declined_or_failed_action_update_cannot_commit_completion(self):
        for changed in ({"steps": 0, "applied": False, "rolledBack": True,
                         "failureType": "RuntimeError", "failure": "declined"},
                        {"steps": 0}, {"applied": False}, {"rolledBack": True},
                        {"failureType": "RuntimeError"}, {"failure": "failed"}):
            with self.subTest(changed=changed):
                owner = Owner()
                action = {"examples": 34, "steps": 16, "applied": True,
                          "rolledBack": False, "calibrated": False, **changed}
                owner._train_starter_action_policy = lambda: action
                with self.assertRaisesRegex(RuntimeError, "action.*applied"):
                    self.replay.teach_initial_curriculum_replay(owner,
                        self.replay.declared_initial_curriculum_replay(), commit=owner.save)
                self.assertEqual(owner.supplementary_capability_receipts, {})
                self.assertEqual(owner.commits, [])

    def test_hash_valid_saved_false_complete_action_receipt_cannot_skip_retry(self):
        for changed in ({"steps": 0}, {"applied": False}, {"rolledBack": True},
                        {"failureType": "RuntimeError"}, {"failure": "failed"}):
            with self.subTest(changed=changed):
                owner, pack = Owner(), self.replay.declared_initial_curriculum_replay()
                self.replay.teach_initial_curriculum_replay(owner, pack, commit=owner.save)
                saved = owner.supplementary_capability_receipts[pack["sha256"]]
                saved["actionTraining"].update(changed)
                body = {key: value for key, value in saved.items() if key != "sha256"}
                saved["sha256"] = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True,
                    separators=(",", ":"), allow_nan=False).encode("utf8")).hexdigest()
                before = copy.deepcopy(owner.learned)
                with self.assertRaisesRegex(ValueError, "saved exact.*receipt"):
                    self.replay.teach_initial_curriculum_replay(owner, pack, commit=owner.save)
                self.assertEqual(owner.learned, before)
                self.assertEqual(len(owner.commits), 1)

    def test_unexecuted_tool_update_or_impossible_record_counts_cannot_commit_completion(self):
        failures = [("routeHeadTraining", {"ready": False, "steps": 0, "reason": reason})
            for reason in ("neural-state-unavailable", "no-typed-supervision", "learning-rate-zero")]
        failures += [("argumentSyntaxTraining", {"ready": False, "steps": 0, "reason": reason})
            for reason in ("neural-state-unavailable", "no-schema-valid-argument-records", "learning-rate-zero")]
        failures += [("routeHeadTraining", {"steps": 1, "records": 32}),
                     ("argumentSyntaxTraining", {"steps": 1, "records": 0}),
                     ("argumentSyntaxTraining", {"steps": 28, "records": 28})]
        for key, invalid in failures:
            with self.subTest(key=key, invalid=invalid):
                owner = Owner()
                original = owner._train_starter_tool_curriculum
                def tool(**options):
                    result = original(**options)
                    result[key] = invalid
                    return result
                owner._train_starter_tool_curriculum = tool
                with self.assertRaisesRegex(RuntimeError, "tool.*applied"):
                    self.replay.teach_initial_curriculum_replay(owner,
                        self.replay.declared_initial_curriculum_replay(), commit=owner.save)
                self.assertEqual(owner.supplementary_capability_receipts, {})
                self.assertEqual(owner.commits, [])

    def test_hash_valid_saved_false_complete_tool_receipt_cannot_skip_retry(self):
        for key, changed in (("routeHeadTraining", {"steps": 0}),
                             ("routeHeadTraining", {"records": 32}),
                             ("routeHeadTraining", {"reason": "learning-rate-zero"}),
                             ("argumentSyntaxTraining", {"steps": 0}),
                             ("argumentSyntaxTraining", {"records": 0}),
                             ("argumentSyntaxTraining", {"records": 28}),
                             ("argumentSyntaxTraining", {"failure": "failed"})):
            with self.subTest(key=key, changed=changed):
                owner, pack = Owner(), self.replay.declared_initial_curriculum_replay()
                self.replay.teach_initial_curriculum_replay(owner, pack, commit=owner.save)
                saved = owner.supplementary_capability_receipts[pack["sha256"]]
                saved["toolCurriculum"][key].update(changed)
                body = {name: value for name, value in saved.items() if name != "sha256"}
                saved["sha256"] = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True,
                    separators=(",", ":"), allow_nan=False).encode("utf8")).hexdigest()
                before = copy.deepcopy(owner.learned)
                with self.assertRaisesRegex(ValueError, "saved exact.*receipt"):
                    self.replay.teach_initial_curriculum_replay(owner, pack, commit=owner.save)
                self.assertEqual(owner.learned, before)
                self.assertEqual(len(owner.commits), 1)


if __name__ == "__main__":
    unittest.main()
