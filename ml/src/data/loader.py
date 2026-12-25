"""Dataset discovery, validation, and optional clearly-labeled demo generator.

Priority order when dataset='auto':
1. Real PaySim CSV in data/raw/ (PS_*.csv or *paysim*.csv) -> source='paysim_public'
2. Real Credit Card Fraud CSV in data/raw/ (creditcard.csv) -> source='creditcard_public'
3. Only if --generate-demo is explicitly passed -> deterministic synthetic PaySim-schema
   dataset tagged strictly as source='synthetic_demo'.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .config import (
    CREDITCARD_REQUIRED_COLS,
    PAYSIM_REQUIRED_COLS,
    PAYSIM_VALID_TYPES,
    RANDOM_SEED,
    RAW_DATA_DIR,
)

DatasetKind = Literal["paysim", "creditcard"]
DataSourceTag = Literal["paysim_public", "creditcard_public", "synthetic_demo"]


@dataclass
class LoadedDataset:
    df: pd.DataFrame
    kind: DatasetKind
    source: DataSourceTag
    path: Path | None
    target_col: str


def find_raw_dataset(dataset: str = "auto", raw_dir: Path = RAW_DATA_DIR) -> tuple[DatasetKind, Path] | None:
    """Locate a real public CSV inside data/raw/ if present."""
    if not raw_dir.exists():
        return None

    paysim_matches = sorted(
        p for p in (list(raw_dir.glob("PS_*.csv")) + list(raw_dir.glob("*paysim*.csv")))
        if not p.name.startswith("synthetic_")
    )
    cc_match = raw_dir / "creditcard.csv"

    if dataset == "paysim":
        return ("paysim", paysim_matches[0]) if paysim_matches else None
    if dataset == "creditcard":
        return ("creditcard", cc_match) if cc_match.exists() else None

    # auto: prefer PaySim because it maps cleanly to multi-account transaction histories
    if paysim_matches:
        return ("paysim", paysim_matches[0])
    if cc_match.exists():
        return ("creditcard", cc_match)
    return None


def validate_schema(df: pd.DataFrame, kind: DatasetKind) -> None:
    """Validate that required columns exist and are non-empty."""
    if df.empty:
        raise ValueError(f"Loaded {kind} dataset is empty.")

    required = PAYSIM_REQUIRED_COLS if kind == "paysim" else CREDITCARD_REQUIRED_COLS
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset ({kind}) is missing required columns: {missing}")

    target_col = "isFraud" if kind == "paysim" else "Class"
    unique_targets = set(df[target_col].dropna().unique())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(f"Target column '{target_col}' must be binary {{0, 1}}, found: {unique_targets}")


def generate_paysim_demo_dataset(
    n_rows: int = 50_000,
    fraud_rate: float = 0.012,
    seed: int = RANDOM_SEED,
    save_path: Path | None = None,
) -> pd.DataFrame:
    """Generate a realistic PaySim-schema synthetic demo dataset.

    IMPORTANT: This dataset is strictly for offline development, UI previews,
    and pipeline verification when the real Kaggle CSV has not been downloaded yet.
    It is ALWAYS tagged as `synthetic_demo` and never passed off as real benchmark data.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(20, int(n_rows * fraud_rate))
    n_legit = n_rows - n_fraud

    # --- Legitimate transactions ---
    legit_types = rng.choice(
        PAYSIM_VALID_TYPES,
        size=n_legit,
        p=[0.34, 0.09, 0.34, 0.22, 0.01],
    )
    legit_steps = rng.integers(1, 745, size=n_legit)  # ~31 days of hourly steps
    legit_amounts = np.round(np.exp(rng.normal(loc=9.2, scale=1.35, size=n_legit)), 2)
    legit_amounts = np.clip(legit_amounts, 5.0, 450_000.0)

    legit_old_orig = np.round(
        np.where(
            rng.random(n_legit) < 0.30,
            0.0,
            legit_amounts * rng.uniform(1.05, 8.5, size=n_legit),
        ),
        2,
    )
    legit_new_orig = np.where(
        legit_types == "CASH_IN",
        np.round(legit_old_orig + legit_amounts, 2),
        np.round(np.maximum(0.0, legit_old_orig - legit_amounts), 2),
    )

    is_merchant_dest = (legit_types == "PAYMENT")
    legit_old_dest = np.where(
        is_merchant_dest,
        0.0,
        np.round(np.exp(rng.normal(loc=11.0, scale=1.8, size=n_legit)), 2),
    )
    legit_new_dest = np.where(
        is_merchant_dest,
        0.0,
        np.round(np.maximum(0.0, legit_old_dest + np.where(legit_types == "CASH_IN", -legit_amounts, legit_amounts)), 2),
    )

    # Inject mild realistic balance noise (legit accounting delays ~4%)
    noise_mask = rng.random(n_legit) < 0.04
    legit_new_orig = np.where(noise_mask, np.round(legit_old_orig * 0.98, 2), legit_new_orig)

    # --- Fraudulent transactions (TRANSFER & CASH_OUT account-drain patterns + subtle overlap) ---
    fraud_types = rng.choice(["TRANSFER", "CASH_OUT"], size=n_fraud, p=[0.48, 0.52])
    # Slightly higher activity during late-night hours while keeping overlap realistic
    hour_probs = np.array([
        0.065, 0.065, 0.060, 0.055, 0.050, 0.040,
        0.030, 0.025, 0.028, 0.030, 0.032, 0.034,
        0.035, 0.036, 0.036, 0.038, 0.040, 0.042,
        0.044, 0.044, 0.045, 0.048, 0.050, 0.028,
    ])
    hour_probs = hour_probs / hour_probs.sum()
    fraud_days = rng.integers(0, 31, size=n_fraud)
    fraud_hours = rng.choice(24, size=n_fraud, p=hour_probs)
    fraud_steps = np.clip(fraud_days * 24 + fraud_hours + 1, 1, 744)

    fraud_amounts = np.round(np.exp(rng.normal(loc=11.4, scale=1.15, size=n_fraud)), 2)
    fraud_amounts = np.clip(fraud_amounts, 250.0, 2_500_000.0)

    # 78% full-drain fraud pattern; 22% partial/stealthy fraud for realistic model challenge
    full_drain = rng.random(n_fraud) < 0.78
    fraud_old_orig = np.where(
        full_drain,
        fraud_amounts,
        np.round(fraud_amounts * rng.uniform(1.05, 3.2, size=n_fraud), 2),
    )
    fraud_new_orig = np.where(
        full_drain,
        0.0,
        np.round(fraud_old_orig - fraud_amounts, 2),
    )
    fraud_old_dest = np.where(
        rng.random(n_fraud) < 0.55,
        0.0,
        np.round(np.exp(rng.normal(loc=10.0, scale=1.6, size=n_fraud)), 2),
    )
    fraud_new_dest = np.where(
        fraud_types == "TRANSFER",
        # Classic PaySim anomaly: TRANSFER destination balance sometimes stays un-updated
        np.where(rng.random(n_fraud) < 0.55, fraud_old_dest, np.round(fraud_old_dest + fraud_amounts, 2)),
        np.round(fraud_old_dest + fraud_amounts, 2),
    )

    # Account pools (realistic repeat account histories for Transaction Agent!)
    n_orig_accounts = max(500, n_rows // 18)
    n_dest_accounts = max(400, n_rows // 22)

    orig_ids = np.concatenate([
        np.array([f"C{rng.integers(1_000_000, 1_000_000 + n_orig_accounts)}" for _ in range(n_legit)]),
        np.array([f"C{rng.integers(1_000_000, 1_000_000 + n_orig_accounts)}" for _ in range(n_fraud)]),
    ])
    dest_prefixes_legit = np.where(is_merchant_dest, "M", "C")
    dest_ids_legit = np.array([
        f"{p}{rng.integers(2_000_000, 2_000_000 + n_dest_accounts)}"
        for p in dest_prefixes_legit
    ])
    dest_ids_fraud = np.array([
        f"C{rng.integers(2_000_000, 2_000_000 + n_dest_accounts)}"
        for _ in range(n_fraud)
    ])

    df = pd.DataFrame({
        "step": np.concatenate([legit_steps, fraud_steps]),
        "type": np.concatenate([legit_types, fraud_types]),
        "amount": np.concatenate([legit_amounts, fraud_amounts]),
        "nameOrig": orig_ids,
        "oldbalanceOrg": np.concatenate([legit_old_orig, fraud_old_orig]),
        "newbalanceOrig": np.concatenate([legit_new_orig, fraud_new_orig]),
        "nameDest": np.concatenate([dest_ids_legit, dest_ids_fraud]),
        "oldbalanceDest": np.concatenate([legit_old_dest, fraud_old_dest]),
        "newbalanceDest": np.concatenate([legit_new_dest, fraud_new_dest]),
        "isFraud": np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)]),
        "isFlaggedFraud": np.concatenate([
            np.zeros(n_legit, dtype=int),
            ((fraud_types == "TRANSFER") & (fraud_amounts > 200_000)).astype(int),
        ]),
    })

    # Sort chronologically by step to mimic real transaction log arrival
    df = df.sort_values("step", kind="mergesort").reset_index(drop=True)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


def load_dataset(
    dataset: str = "auto",
    generate_demo: bool = False,
    demo_rows: int = 50_000,
    max_rows: int | None = None,
    raw_dir: Path = RAW_DATA_DIR,
) -> LoadedDataset:
    """Load real dataset from data/raw/ or fall back to synthetic demo if explicitly requested."""
    found = find_raw_dataset(dataset=dataset, raw_dir=raw_dir)
    if found is not None:
        kind, csv_path = found
        read_kwargs = {"nrows": max_rows} if max_rows else {}
        df = pd.read_csv(csv_path, **read_kwargs)
        validate_schema(df, kind)
        source: DataSourceTag = "paysim_public" if kind == "paysim" else "creditcard_public"
        target_col = "isFraud" if kind == "paysim" else "Class"
        return LoadedDataset(df=df, kind=kind, source=source, path=csv_path, target_col=target_col)

    if generate_demo:
        demo_path = raw_dir / "synthetic_paysim_demo.csv"
        df = generate_paysim_demo_dataset(n_rows=demo_rows, save_path=demo_path)
        validate_schema(df, "paysim")
        return LoadedDataset(
            df=df,
            kind="paysim",
            source="synthetic_demo",
            path=demo_path,
            target_col="isFraud",
        )

    raise FileNotFoundError(
        f"No real dataset found in '{raw_dir}'.\n"
        "Options:\n"
        "  1. Download PaySim CSV from Kaggle -> place in data/raw/PS_20174392719_1491204439457_log.csv\n"
        "  2. Download Credit Card Fraud CSV from Kaggle -> place in data/raw/creditcard.csv\n"
        "  3. Or run with `--generate-demo` to create a clearly labeled synthetic demo dataset."
    )
