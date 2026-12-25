"""Unit tests for Phase 2 data loading, feature engineering, and leakage-free preprocessing.

Compatible with both `pytest` and standard library `python -m unittest`.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from ml.src.data.features import engineer_features
from ml.src.data.loader import LoadedDataset, find_raw_dataset, generate_paysim_demo_dataset, validate_schema
from ml.src.data.preprocess import prepare_and_save_splits


class TestPhase2DataPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.df = generate_paysim_demo_dataset(n_rows=4_000, fraud_rate=0.025, seed=42)
        self.loaded = LoadedDataset(
            df=self.df,
            kind="paysim",
            source="synthetic_demo",
            path=None,
            target_col="isFraud",
        )

    def test_schema_validation_passes(self) -> None:
        validate_schema(self.df, "paysim")
        self.assertGreater(int(self.df["isFraud"].sum()), 0)

    def test_schema_validation_rejects_missing_col(self) -> None:
        bad_df = self.df.drop(columns=["amount"])
        with self.assertRaises(ValueError):
            validate_schema(bad_df, "paysim")

    def test_feature_engineering_adds_expected_columns(self) -> None:
        eng = engineer_features(self.df, "paysim")
        for col in [
            "hour_sin",
            "hour_cos",
            "log_amount",
            "orig_balance_error",
            "dest_balance_error",
            "orig_full_drain",
            "is_high_risk_type",
        ]:
            self.assertIn(col, eng.columns)
        self.assertFalse(eng["log_amount"].isna().any())

    def test_synthetic_demo_not_detected_as_public(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = Path(tmpdir)
            (raw_dir / "synthetic_paysim_demo.csv").write_text("step,type\n1,PAYMENT\n", encoding="utf-8")
            self.assertIsNone(find_raw_dataset("auto", raw_dir=raw_dir))

    def test_leakage_free_preprocessing_and_shapes(self) -> None:
        eng = engineer_features(self.df, "paysim")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            prepared = prepare_and_save_splits(
                loaded=self.loaded,
                engineered_df=eng,
                strategy="chronological",
                output_dir=out_dir,
            )
            total = len(prepared.y_train) + len(prepared.y_val) + len(prepared.y_test)
            self.assertEqual(total, len(self.df))
            self.assertFalse(np.isnan(prepared.X_train).any())
            self.assertFalse(np.isnan(prepared.X_val).any())
            self.assertFalse(np.isnan(prepared.X_test).any())
            # High-cardinality IDs and legacy flag must never appear in transformed features
            for forbidden in ("nameOrig", "nameDest", "isFlaggedFraud", "isFraud"):
                self.assertNotIn(forbidden, prepared.feature_names)
            self.assertTrue((out_dir / "splits.npz").exists())
            self.assertTrue((out_dir / "preprocessor.joblib").exists())
            self.assertTrue((out_dir / "metadata.json").exists())


if __name__ == "__main__":
    unittest.main()
