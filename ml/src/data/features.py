"""Domain-driven feature engineering for PaySim and Credit Card Fraud datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .loader import DatasetKind


def engineer_paysim_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create fraud-relevant behavioral, accounting, and cyclical temporal features.

    Note on leakage prevention:
    - Uses ONLY row-level features available for a given transaction record.
    - Drops high-cardinality identifiers (`nameOrig`, `nameDest`) and legacy rule
      flag (`isFlaggedFraud`) in the preprocessing step.
    - Global scaling / encoding happens strictly inside sklearn Pipelines fit on X_train.
    """
    out = df.copy()

    # 1. Cyclical temporal features from hourly step
    hour = out["step"] % 24
    out["hour_of_day"] = hour.astype(np.int16)
    out["day_index"] = (out["step"] // 24).astype(np.int16)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["is_night_tx"] = hour.isin([0, 1, 2, 3, 4, 5]).astype(np.int8)

    # 2. Skew-safe amount transforms
    out["log_amount"] = np.log1p(np.maximum(0.0, out["amount"]))
    out["log_oldbalanceOrg"] = np.log1p(np.maximum(0.0, out["oldbalanceOrg"]))
    out["log_oldbalanceDest"] = np.log1p(np.maximum(0.0, out["oldbalanceDest"]))

    # 3. Balance accounting discrepancy features (classic payment fraud signal)
    is_cash_in = out["type"] == "CASH_IN"
    expected_new_orig = np.where(
        is_cash_in,
        out["oldbalanceOrg"] + out["amount"],
        out["oldbalanceOrg"] - out["amount"],
    )
    out["orig_balance_error"] = out["newbalanceOrig"] - expected_new_orig
    out["orig_abs_balance_error"] = np.abs(out["orig_balance_error"])

    expected_new_dest = np.where(
        is_cash_in,
        out["oldbalanceDest"] - out["amount"],
        out["oldbalanceDest"] + out["amount"],
    )
    out["dest_balance_error"] = out["newbalanceDest"] - expected_new_dest
    out["dest_abs_balance_error"] = np.abs(out["dest_balance_error"])

    # 4. Account-drain & velocity indicators
    out["amount_to_old_orig_ratio"] = np.where(
        out["oldbalanceOrg"] > 0,
        out["amount"] / (out["oldbalanceOrg"] + 1.0),
        0.0,
    )
    out["amount_exceeds_orig_bal"] = (out["amount"] > out["oldbalanceOrg"]).astype(np.int8)
    out["orig_zero_after_tx"] = (
        (out["oldbalanceOrg"] > 0) & (out["newbalanceOrig"] == 0)
    ).astype(np.int8)
    out["orig_full_drain"] = (
        (out["oldbalanceOrg"] > 0)
        & (out["newbalanceOrig"] == 0)
        & (np.isclose(out["amount"], out["oldbalanceOrg"], atol=1.0))
    ).astype(np.int8)
    out["dest_was_zero_before"] = (out["oldbalanceDest"] == 0).astype(np.int8)
    out["dest_unchanged_after_tx"] = (
        (out["amount"] > 0) & (out["oldbalanceDest"] == out["newbalanceDest"])
    ).astype(np.int8)
    out["is_merchant_dest"] = out["nameDest"].astype(str).str.startswith("M").astype(np.int8)
    out["is_high_risk_type"] = out["type"].isin(["TRANSFER", "CASH_OUT"]).astype(np.int8)

    return out


def engineer_creditcard_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical time and log-amount features to Credit Card Fraud dataset."""
    out = df.copy()
    hour = (out["Time"] // 3600) % 24
    out["hour_of_day"] = hour.astype(np.int16)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["log_amount"] = np.log1p(np.maximum(0.0, out["Amount"]))
    return out


def engineer_features(df: pd.DataFrame, kind: DatasetKind) -> pd.DataFrame:
    """Dispatch feature engineering by dataset kind."""
    if kind == "paysim":
        return engineer_paysim_features(df)
    if kind == "creditcard":
        return engineer_creditcard_features(df)
    raise ValueError(f"Unsupported dataset kind: {kind}")
