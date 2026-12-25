"""Leakage-free train/val/test splitting and sklearn preprocessing pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from .config import (
    CREDITCARD_DROP_COLS,
    PAYSIM_DROP_COLS,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from .loader import DatasetKind, LoadedDataset

SplitStrategy = Literal["chronological", "stratified"]


@dataclass
class PreparedSplits:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    preprocessor: ColumnTransformer
    metadata: dict[str, Any]


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Build ColumnTransformer fitted strictly on training data.

    - Uses RobustScaler (median/IQR) because payment amounts have heavy right tails.
    - Uses OneHotEncoder(handle_unknown='ignore') to stay resilient to unseen types.
    """
    transformers: list[tuple[str, Any, list[str]]] = [
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
            ]),
            numeric_cols,
        )
    ]
    if categorical_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical_cols,
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def _split_indices(
    df: pd.DataFrame,
    target_col: str,
    kind: DatasetKind,
    strategy: SplitStrategy,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset chronologically (past -> future) or with stratification."""
    if strategy == "chronological":
        time_col = "step" if kind == "paysim" else "Time"
        ordered = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
        n = len(ordered)
        train_end = int(n * TRAIN_RATIO)
        val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
        train_df = ordered.iloc[:train_end].copy()
        val_df = ordered.iloc[train_end:val_end].copy()
        test_df = ordered.iloc[val_end:].copy()

        # Verify each split actually contains both classes; otherwise warn/fallback
        if any(part[target_col].nunique() < 2 for part in (train_df, val_df, test_df)):
            raise ValueError(
                "Chronological split produced a split with <2 classes. "
                "Use strategy='stratified' or provide a larger dataset."
            )
        return train_df, val_df, test_df

    # Stratified 70 / 15 / 15
    train_df, temp_df = train_test_split(
        df,
        test_size=(VAL_RATIO + TEST_RATIO),
        stratify=df[target_col],
        random_state=RANDOM_SEED,
    )
    relative_test = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        stratify=temp_df[target_col],
        random_state=RANDOM_SEED,
    )
    return train_df.copy(), val_df.copy(), test_df.copy()


def prepare_and_save_splits(
    loaded: LoadedDataset,
    engineered_df: pd.DataFrame,
    strategy: SplitStrategy = "chronological",
    output_dir: Path = PROCESSED_DATA_DIR,
) -> PreparedSplits:
    """Split, fit preprocessor ONLY on X_train, transform splits, and save artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target_col = loaded.target_col
    drop_cols = PAYSIM_DROP_COLS if loaded.kind == "paysim" else CREDITCARD_DROP_COLS

    train_df, val_df, test_df = _split_indices(engineered_df, target_col, loaded.kind, strategy)

    feature_cols = [c for c in engineered_df.columns if c not in drop_cols]
    numeric_cols = [
        c for c in feature_cols
        if pd.api.types.is_numeric_dtype(engineered_df[c])
    ]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    preprocessor = build_preprocessor(numeric_cols=numeric_cols, categorical_cols=categorical_cols)

    # STRICT LEAKAGE PREVENTION: fit_transform ONLY on train, transform on val & test
    X_train = np.asarray(preprocessor.fit_transform(train_df[feature_cols]), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(val_df[feature_cols]), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(test_df[feature_cols]), dtype=np.float32)

    y_train = train_df[target_col].to_numpy(dtype=np.int8)
    y_val = val_df[target_col].to_numpy(dtype=np.int8)
    y_test = test_df[target_col].to_numpy(dtype=np.int8)

    feature_names = list(preprocessor.get_feature_names_out())

    # Persist arrays + fitted preprocessor + raw test slice for SHAP/UI demo
    np.savez_compressed(
        output_dir / "splits.npz",
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")

    # Save a compact sample of raw test transactions for Phase 3 explainability & Phase 8 seeding
    sample_n = min(200, len(test_df))
    fraud_sample = test_df[test_df[target_col] == 1].head(min(40, int((test_df[target_col] == 1).sum())))
    legit_sample = test_df[test_df[target_col] == 0].head(sample_n - len(fraud_sample))
    sample_df = pd.concat([fraud_sample, legit_sample], ignore_index=True)
    sample_records = sample_df.to_dict(orient="records")
    (output_dir / "sample_transactions.json").write_text(
        json.dumps(
            {"data_source": loaded.source, "dataset_kind": loaded.kind, "records": sample_records},
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    metadata: dict[str, Any] = {
        "data_source": loaded.source,
        "dataset_kind": loaded.kind,
        "split_strategy": strategy,
        "random_seed": RANDOM_SEED,
        "target_col": target_col,
        "raw_feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "transformed_feature_names": feature_names,
        "n_features_transformed": len(feature_names),
        "splits": {
            "train": {
                "rows": int(len(y_train)),
                "fraud_count": int(y_train.sum()),
                "fraud_rate": round(float(y_train.mean()), 6),
            },
            "val": {
                "rows": int(len(y_val)),
                "fraud_count": int(y_val.sum()),
                "fraud_rate": round(float(y_val.mean()), 6),
            },
            "test": {
                "rows": int(len(y_test)),
                "fraud_count": int(y_test.sum()),
                "fraud_rate": round(float(y_test.mean()), 6),
            },
        },
        "dropped_columns": drop_cols,
        "leakage_guard": "Preprocessor (SimpleImputer + RobustScaler + OneHotEncoder) fit strictly on X_train.",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return PreparedSplits(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=feature_names,
        preprocessor=preprocessor,
        metadata=metadata,
    )
