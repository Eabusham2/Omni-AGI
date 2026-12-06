"""Exercise only the real progress orchestration; never construct/train a brain."""
import ast
from pathlib import Path
import sys
import types
import unittest


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "initial_curriculum_progress_data"
package = types.ModuleType(PACKAGE)
package.__path__ = []
sys.modules[PACKAGE] = package
birth = types.ModuleType(PACKAGE + ".basic_origin")
birth.basic_birth_metadata = lambda _owner: {}
birth.INITIALIZATION = "inert-basic"
sys.modules[birth.__name__] = birth
mini = types.ModuleType(PACKAGE + ".mini_adaptive_application")
mini.MINI_INITIALIZATION = "inert-mini"
sys.modules[mini.__name__] = mini

tree = ast.parse((ROOT / "engine/omni_core/brain.py").read_text())
brain = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
method = next(node for node in brain.body if isinstance(node, ast.FunctionDef)
    and node.name == "_train_ground_up_curriculum")
namespace = {"__name__": PACKAGE + ".orchestration", "__package__": PACKAGE,
    "current_ground_up_curriculum_manifest": lambda: {"id": "inert-curriculum"},
    "GROUND_UP_TOOL_TRAJECTORIES": (None,) * 27,
    "GROUND_UP_TOOL_NEGATIVE_EXAMPLES": (None,) * 6}
module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method],
    type_ignores=[])
exec(compile(ast.fix_missing_locations(module), "actual-initial-curriculum-progress", "exec"), namespace)


class AtToolMemoryBoundary(Exception):
    pass


def owner(tier):
    value = types.SimpleNamespace(config=types.SimpleNamespace(hardware_tier=tier),
        memory=types.SimpleNamespace(neurons=[], assemblies=[], synapses=[]), _starter_records_visited=0)
    if tier == "mini":
        value._mini_native_host = object()
    value.parameter_checksum = lambda: "unchanged"
    value.parameter_accounting = lambda: {}
    value._modality_parameter_checksum = lambda: "unchanged"
    value._imagination_selector_checksum = lambda: "unchanged"
    value._native_core_parameter_checksums = lambda: {}
    value._build_progress_metrics = lambda **options: {
        "recordsVisited": value._starter_records_visited,
        "checkpointMetricsRequested": options.get("include_checkpoint_metrics", True)}
    return value


class InitialCurriculumProgressTests(unittest.TestCase):
    def test_each_completed_record_updates_progress_for_every_native_tier(self):
        for tier in ("mini", "basic", "standard", "ultra-workstation"):
            with self.subTest(tier=tier):
                value, events = owner(tier), []

                def record(**options):
                    self.assertIn("on_record", options)
                    for visited in (1, 2, 33):
                        options["on_record"](visited)
                    raise AtToolMemoryBoundary

                value._train_starter_tool_curriculum = record
                with self.assertRaises(AtToolMemoryBoundary):
                    namespace[method.name](value, progress=lambda *event: events.append(event))
                self.assertEqual([event[3]["recordsVisited"] for event in events], [0, 1, 2, 33])
                self.assertEqual(value._starter_records_visited, 33)
                self.assertEqual([event[3]["checkpointMetricsRequested"] for event in events],
                    [True, False, False, False])
                fractions = [event[1] for event in events]
                self.assertEqual(fractions, sorted(fractions))
                self.assertAlmostEqual(fractions[-1], .44)

    def test_no_progress_consumer_adds_no_record_telemetry(self):
        value = owner("ultra-workstation")

        def record(**options):
            self.assertNotIn("on_record", options)
            raise AtToolMemoryBoundary

        value._train_starter_tool_curriculum = record
        with self.assertRaises(AtToolMemoryBoundary):
            namespace[method.name](value)
        self.assertEqual(value._starter_records_visited, 0)


if __name__ == "__main__":
    unittest.main()
