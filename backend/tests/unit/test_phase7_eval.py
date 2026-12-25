"""Unit tests for Phase 7 AI Evaluation, Benchmarking & Experiment Tracker."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ml.src.data.config import REPORTS_DIR
from ml.src.evaluation.tracker import load_experiment_history, log_experiment_run


class TestPhase7Evaluation(unittest.TestCase):
    def test_summary_report_exists_and_has_all_domains(self) -> None:
        path = REPORTS_DIR / "ai_evaluation_summary.json"
        self.assertTrue(path.exists())
        data = json.loads(path.read_text(encoding="utf-8"))
        for key in ("fraud_detection", "complaint_nlp", "rag_end_to_end", "agent_benchmark"):
            self.assertIn(key, data)
        self.assertEqual(data["agent_benchmark"]["hitl_safety_compliance_rate"], 1.0)
        self.assertEqual(data["rag_end_to_end"]["prompt_injection_block_rate"], 1.0)

    def test_tracker_logs_and_loads_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            hist = Path(tmpdir) / "hist.jsonl"
            rec = log_experiment_run(
                experiment_name="test_exp",
                run_name="unit_run",
                params={"model": "xgb"},
                metrics={"pr_auc": 0.95},
                history_file=hist,
            )
            loaded = load_experiment_history(history_file=hist)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["run_id"], rec["run_id"])
            self.assertAlmostEqual(loaded[0]["metrics"]["pr_auc"], 0.95)


if __name__ == "__main__":
    unittest.main()
