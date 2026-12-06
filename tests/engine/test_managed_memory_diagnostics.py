"""Inert numeric-row diagnostics; no real process, neural or device probes."""
import importlib
import sys
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch


ENGINE = Path(__file__).resolve().parents[2] / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))
PACKAGE = "_managed_memory_diagnostics_fixture"
namespace = types.ModuleType(PACKAGE)
namespace.__path__ = [str(ENGINE / "omni_core")]
sys.modules[PACKAGE] = namespace
inventory = importlib.import_module("managed_memory_inventory")
memory = importlib.import_module(PACKAGE + ".managed_process_memory")
OwnerProcessInventory = importlib.import_module(PACKAGE + ".owner_process_inventory").OwnerProcessInventory


class PrivateValue:
    def __str__(self):
        raise AssertionError("private values must never be formatted")

    __repr__ = __str__


class ManagedMemoryDiagnostics(unittest.TestCase):
    def rows(self):
        return {pid: inventory.NumericProcessRow(pid, 1 if pid == 10 else 10, 100,
                    f"darwin:{90 + pid}:1") for pid in (10, 11, 12)}

    def observe_failure(self, rows):
        calls = []
        def provider(_root, within_window):
            within_window()
            calls.append(None)
            return inventory.ObservationPass(rows, frozenset((10, 11, 12)))
        # Exercise Darwin's real retry dispatch too: malformed rows must not
        # become compatible topology churn, even for an unrequired helper.
        with patch.object(inventory, "_darwin_pass", provider):
            with self.assertRaisesRegex(ValueError, "managed process identity/residency is invalid") as failed:
                inventory.observe_managed_memory(10, required_pids=(10, 11), pass_provider=provider)
        self.assertEqual(len(calls), 1)
        return failed.exception

    def sample_rows(self, rows):
        calls = []
        def provider(_root, within_window):
            within_window()
            calls.append(None)
            return inventory.ObservationPass(rows, frozenset((10, 11, 12)))
        custody = OwnerProcessInventory("00000000-0000-0000-0000-000000000001", 10,
            "darwin:100:1", 1, "1" * 64, "jem", {"jem": {11: "darwin:101:1"}})
        sampler = memory.ManagedProcessMemorySampler(worker_pid=11, owner_pid="10",
            owner_scope="brain-worker-family", owner_worker_pid="11",
            owner_inventory_provider=lambda: custody)
        with patch.object(inventory, "_darwin_pass", provider):
            sample = sampler.sample(force=True)
        self.assertEqual(len(calls), 1)
        self.assertFalse(sample.verified)
        self.assertFalse(sample.global_verified)
        self.assertFalse(sample.measurement_retryable)
        self.assertIsNone(sample.rss_bytes)
        self.assertIsNone(sample.worker_rss_bytes)
        self.assertIsNone(sample.global_rss_bytes)
        self.assertEqual(sample.owned_pids, ())
        self.assertLessEqual(len(sample.error), 320)
        self.assertIn("admission must pause", sample.error)
        return sample

    def test_every_malformed_row_field_retains_typed_numeric_evidence_and_required_relation(self):
        # Removing any field classification or treating an optional invalid
        # helper as retryable loses the exact evidence or fails these vetoes.
        cases = (
            ("row-pid", "pid", 99, "row_pid", "integer", 99, None),
            ("parent-negative", "parent_pid", -1, "parent_pid", "integer", -1, None),
            ("parent-overflow", "parent_pid", 2147483648, "parent_pid", "integer", 2147483648, None),
            ("parent-type", "parent_pid", PrivateValue(), "parent_pid", "type", None, None),
            ("rss-negative", "rss_bytes", -1, "rss_bytes", "integer", -1, None),
            ("rss-overflow", "rss_bytes", 9007199254740992, "rss_bytes", "integer", 9007199254740992, None),
            ("rss-type", "rss_bytes", PrivateValue(), "rss_bytes", "type", None, None),
            ("birth-type", "birth_token", PrivateValue(), "birth_token", "type", None, None),
            ("birth-text", "birth_token", "/private/secret --argument", "birth_token", "text", None, 26),
            ("birth-zero", "birth_token", "darwin:0:1", "birth_seconds", "integer", 0, None),
            ("birth-microseconds", "birth_token", "darwin:100:1000000", "birth_microseconds", "integer", 1000000, None),
        )
        for pid in (10, 11, 12):
            for name, attribute, value, field, kind, number, size in cases:
                with self.subTest(pid=pid, case=name):
                    rows = self.rows()
                    rows[pid] = replace(rows[pid], **{attribute: value})
                    error = self.observe_failure(rows)
                    self.assertNotEqual(type(error), ValueError)
                    self.assertEqual(error.failed_pid, pid)
                    self.assertEqual(error.invalid_field, field)
                    self.assertEqual(error.value_kind, kind)
                    self.assertEqual(error.invalid_value, number)
                    self.assertEqual(error.value_size, size)
                    self.assertEqual(error.is_root, pid == 10)
                    self.assertEqual(error.is_required, pid in (10, 11))
                    self.assertFalse(getattr(error, "measurement_retryable", False))
                    sample = self.sample_rows(rows)
                    for detail in (f"pid={pid}", f"field={field}", f"root={int(pid == 10)}",
                                   f"required={int(pid in (10, 11))}"):
                        self.assertIn(detail, sample.error)

    def test_invalid_inventory_key_reports_numeric_sentinel_and_bounded_bad_value(self):
        for bad_pid in (0, -1, 2147483648, "private-pid"):
            with self.subTest(case=type(bad_pid).__name__):
                rows = self.rows()
                rows[bad_pid] = replace(rows.pop(12), pid=bad_pid)
                error = self.observe_failure(rows)
                self.assertNotEqual(type(error), ValueError)
                self.assertEqual((error.failed_pid, error.invalid_field), (0, "pid"))
                self.assertFalse(error.is_root)
                self.assertFalse(error.is_required)
                sample = self.sample_rows(rows)
                self.assertIn("pid=0 field=pid", sample.error)
                self.assertNotIn("private-pid", sample.error)

    def test_sampler_reports_safe_numeric_birth_detail_without_relaxing_any_veto(self):
        for pid in (10, 11, 12):
            with self.subTest(pid=pid):
                rows = self.rows()
                rows[pid] = replace(rows[pid], birth_token="darwin:100:1000000")
                sample = self.sample_rows(rows)
                for detail in (f"pid={pid}", "field=birth_microseconds", "value=1000000",
                        f"root={int(pid == 10)}", f"required={int(pid in (10, 11))}"):
                    self.assertIn(detail, sample.error)

    def test_private_invalid_text_and_type_are_replaced_with_sizes_or_fixed_enums(self):
        for value, expected in (("/private/secret --argument", "value_chars=26"),
                                (PrivateValue(), "value=type")):
            rows = self.rows()
            rows[12] = replace(rows[12], birth_token=value)
            sample = self.sample_rows(rows)
            self.assertIn(expected, sample.error)
            for private in ("private", "secret", "argument", "PrivateValue"):
                self.assertNotIn(private, sample.error)

    def test_oversized_integers_are_not_rendered_and_numeric_formatting_stays_bounded(self):
        rows = self.rows()
        rows[12] = replace(rows[12], rss_bytes=1 << 20000)
        error = self.observe_failure(rows)
        self.assertNotEqual(type(error), ValueError)
        self.assertEqual((error.invalid_value, error.value_kind, error.value_size), (None, "integer_size", 20001))
        sample = self.sample_rows(rows)
        self.assertIn("value_bits=20001", sample.error)
        self.assertLessEqual(len(memory._sampling_failure("x" * 500, error)), 320)

    def test_untyped_and_tampered_error_attributes_cannot_smuggle_private_format_data(self):
        rows = self.rows()
        rows[12] = replace(rows[12], rss_bytes=-1)
        original = self.observe_failure(rows)
        self.assertNotEqual(type(original), ValueError)
        untyped = ValueError("managed process identity/residency is invalid")
        untyped.__dict__.update(original.__dict__)
        untyped.invalid_field = "private-command"
        self.assertNotIn("field=", memory._sampling_failure("process-observation", untyped))
        for attribute, value in (("invalid_field", "/private/secret --argument"),
                ("invalid_value", "/private/secret --argument"), ("invalid_value", 1 << 20000),
                ("value_kind", PrivateValue()), ("failed_pid", PrivateValue()), ("is_required", "secret")):
            error = self.observe_failure(rows)
            setattr(error, attribute, value)
            detail = memory._sampling_failure("process-observation", error)
            self.assertLessEqual(len(detail), 320)
            self.assertNotIn("field=", detail)
            self.assertNotIn("private", detail)
            self.assertNotIn("secret", detail)
            self.assertNotIn("argument", detail)

    def test_missing_typed_evidence_is_omitted_instead_of_breaking_the_failure_report(self):
        rows = self.rows()
        rows[12] = replace(rows[12], rss_bytes=-1)
        for attribute in ("failed_pid", "invalid_field", "value_kind", "invalid_value",
                          "value_size", "is_root", "is_required"):
            with self.subTest(attribute=attribute):
                error = self.observe_failure(rows)
                delattr(error, attribute)
                try:
                    detail = memory._sampling_failure("process-observation", error)
                except Exception:
                    self.fail("missing numeric evidence must not break a closed failure report")
                self.assertNotIn("field=", detail)
                self.assertLessEqual(len(detail), 320)
                self.assertIn("admission must pause", detail)


if __name__ == "__main__":
    unittest.main()
