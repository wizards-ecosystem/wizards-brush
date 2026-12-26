from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts import benchmark_results as scores


class BenchmarkCompletionTests(TestCase):
    def run_cli(self, report, graded):
        grade = SimpleNamespace(grade={"overall": 4, "visual_quality": 5, "prompt_fidelity": 4})
        db = SimpleNamespace(get=lambda _asset, id_: grade if id_ in graded else None)
        with TemporaryDirectory() as root:
            path = Path(root) / "audit.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            with patch.object(sys, "argv", ["scores", str(path), "--require-complete"]), patch.object(
                scores, "session", return_value=nullcontext(db)
            ):
                status = scores.main()
            return status, json.loads(path.with_suffix(".scores.json").read_text(encoding="utf-8"))

    def test_objectively_failed_prompt_is_not_hidden_by_graded_sibling(self):
        records = [
            {"candidate": "A", "prompt_id": "p1", "status": "done", "validation": [{"asset_id": 1}]},
            {"candidate": "A", "prompt_id": "p2", "status": "error", "validation": []},
        ]
        status, result = self.run_cli({"records": records, "objective_failures": 1}, {1})
        self.assertEqual((status, result["complete"]), (1, False))
        self.assertEqual(result["ranking"][0]["graded"], 1)

    def test_missing_one_grade_is_incomplete_even_if_display_rounds_to_one(self):
        verdicts = [{"asset_id": i} for i in range(2001)]
        status, result = self.run_cli({"records": [{"validation": verdicts}]}, set(range(2000)))
        self.assertEqual(result["ranking"][0]["completion"], 1)
        self.assertEqual((status, result["complete"]), (1, False))
