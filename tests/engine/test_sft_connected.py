"""Constructor-free checks for the Connected Mini SFT checkpoint contract."""
import ast
from pathlib import Path
import unittest


class SftReceiptTests(unittest.TestCase):
    def test_only_answer_training_can_omit_reading_updates(self):
        file = Path(__file__).resolve().parents[2] / "engine/omni_core/mini_connected_file_text.py"
        functions = {"_valid_geometry", "_valid_dialogue_geometry", "_matches_dialogue_receipt"}
        tree = ast.parse(file.read_text(encoding="utf-8"))
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in functions]
        namespace = {"_SEEKABLE_KINDS": ("parquet", "arrow", "pdf", "sqlite"),
                     "_DIALOGUE_GEOMETRY": ("dialogueRecords", "dialoguePairs", "targetWindows", "targetTokens")}
        exec(compile(tree, str(file), "exec"), namespace)
        valid = namespace["_valid_geometry"]
        self.assertFalse(valid("jsonl", 400, 2, 0, 90))
        self.assertTrue(valid("jsonl", 400, 2, 0, 90, sft=True))
        self.assertFalse(valid("jsonl", 400, 2, 1, 90, sft=True))
        self.assertFalse(valid("csv", 400, 2, 0, 90, sft=True))
        matches = namespace["_matches_dialogue_receipt"]
        receipt = dict(records=2, normalizedBytes=90, windows=0, dialogueRecords=2,
                       dialoguePairs=2, targetWindows=3, targetTokens=33)
        self.assertTrue(matches(receipt, (2, 90, b"", 2, 2, 33), "jsonl", sft=True))
        receipt.update(dialogueRecords=1, dialoguePairs=1)
        self.assertFalse(matches(receipt, (2, 90, b"", 1, 1, 33), "jsonl", sft=True))
