"""Unit tests for Phase 3 Fraud Detection models, risk scoring, and SHAP explanations."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from ml.src.data.config import PROCESSED_DATA_DIR, PROJECT_ROOT, REPORTS_DIR
from ml.src.fraud.explainer import FraudPredictor, probability_to_risk_tier


class TestPhase3FraudDetection(unittest.TestCase):
    def test_artifacts_and_reports_exist(self) -> None:
        required = [
            PROJECT_ROOT / "models" / "artifacts" / "logistic_regression.joblib",
            PROJECT_ROOT / "models" / "artifacts" / "random_forest.joblib",
            PROJECT_ROOT / "models" / "artifacts" / "xgboost.joblib",
            PROJECT_ROOT / "models" / "artifacts" / "pytorch_ann.pt",
            PROJECT_ROOT / "models" / "artifacts" / "model_manifest.json",
            PROJECT_ROOT / "models" / "cards" / "fraud_detection_model_card.md",
            REPORTS_DIR / "fraud_model_comparison.json",
        ]
        for path in required:
            self.assertTrue(path.exists(), f"Missing artifact: {path}")

    def test_risk_tier_mapping(self) -> None:
        self.assertEqual(probability_to_risk_tier(0.10), "low")
        self.assertEqual(probability_to_risk_tier(0.45), "medium")
        self.assertEqual(probability_to_risk_tier(0.75), "high")
        self.assertEqual(probability_to_risk_tier(0.95), "critical")

    def test_single_and_batch_prediction_with_shap(self) -> None:
        sample_file = PROCESSED_DATA_DIR / "sample_transactions.json"
        payload = json.loads(sample_file.read_text(encoding="utf-8"))
        records = payload["records"][:5]

        predictor = FraudPredictor()
        single = predictor.predict_single(records[0], include_shap=True)
        self.assertGreaterEqual(single["fraud_probability"], 0.0)
        self.assertLessEqual(single["fraud_probability"], 1.0)
        self.assertGreaterEqual(single["risk_score"], 0)
        self.assertLessEqual(single["risk_score"], 100)
        self.assertIn(single["risk_tier"], {"low", "medium", "high", "critical"})
        self.assertGreater(len(single["shap_top_drivers"]), 0)
        self.assertIn("feature", single["shap_top_drivers"][0])
        self.assertIn("shap_value", single["shap_top_drivers"][0])

        batch = predictor.predict_batch(records, include_shap=True)
        self.assertEqual(len(batch), 5)


if __name__ == "__main__":
    unittest.main()
