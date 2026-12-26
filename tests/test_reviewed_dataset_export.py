"""An interrupted reviewed-dataset export must not replace a completed manifest."""
import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts import export_reviewed_dataset as export


class TestReviewedDatasetExport(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "result.jsonl"

    def row(self, name, visual=5):
        return SimpleNamespace(
            path=str(self.root / name), meta={"prompt": name},
            grade={"visual_quality": visual, "prompt_fidelity": 4},
        )

    def run_export(self, rows):
        with (
            patch.object(export, "ROOT", self.root),
            patch.object(export, "session") as session,
            patch.object(sys, "argv", ["export_reviewed_dataset", "--output", str(self.output)]),
            redirect_stdout(StringIO()),
        ):
            session.return_value.__enter__.return_value.exec.return_value = rows
            return export.main()

    def test_invalid_later_asset_preserves_previous_manifest(self):
        before = b'{"previous":"approved"}\n'
        self.output.write_bytes(before)
        with self.assertRaises(ValueError):
            self.run_export([self.row("good.png"), self.row("../outside.png")])
        self.assertEqual(self.output.read_bytes(), before)
        self.assertEqual(list(self.root.iterdir()), [self.output])

    def test_failed_first_export_leaves_no_partial_manifest(self):
        with self.assertRaises(ValueError):
            self.run_export([self.row("good.png"), self.row("../outside.png")])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_success_replaces_old_manifest_and_filters_low_grades(self):
        self.output.write_text("prior output", encoding="utf-8")
        self.assertEqual(self.run_export([self.row("skip.png", 3), self.row("kept.png")]), 0)
        value = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual((value["image"], value["prompt"]), ("kept.png", "kept.png"))
        self.assertEqual(list(self.root.iterdir()), [self.output])
