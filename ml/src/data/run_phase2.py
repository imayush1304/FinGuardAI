"""CLI entrypoint for Phase 2: Data loading, feature engineering, EDA & leakage-free preprocessing.

Usage:
    python -m ml.src.data.run_phase2 --dataset auto --generate-demo --rows 50000
"""

from __future__ import annotations

import argparse
import json

from .eda import run_eda
from .features import engineer_features
from .loader import load_dataset
from .preprocess import prepare_and_save_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="FinGuard AI — Phase 2 EDA & Preprocessing")
    parser.add_argument("--dataset", choices=["auto", "paysim", "creditcard"], default="auto")
    parser.add_argument(
        "--generate-demo",
        action="store_true",
        help="Generate a clearly labeled synthetic_demo PaySim-schema CSV if no real CSV is in data/raw/.",
    )
    parser.add_argument("--rows", type=int, default=50_000, help="Row count for synthetic demo dataset.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap when reading very large CSVs.")
    parser.add_argument(
        "--split-strategy",
        choices=["chronological", "stratified"],
        default="chronological",
    )
    args = parser.parse_args()

    print("[1/4] Loading dataset...")
    loaded = load_dataset(
        dataset=args.dataset,
        generate_demo=args.generate_demo,
        demo_rows=args.rows,
        max_rows=args.max_rows,
    )
    print(f"      Loaded kind={loaded.kind}, source={loaded.source}, shape={loaded.df.shape}")
    if loaded.source == "synthetic_demo":
        print("      [NOTE] Running on synthetic_demo data. Replace with Kaggle PaySim/CreditCard CSV in data/raw/ for real benchmarks.")

    print("[2/4] Engineering features...")
    engineered_df = engineer_features(loaded.df, loaded.kind)
    print(f"      Engineered shape={engineered_df.shape}")

    print("[3/4] Running EDA & generating charts...")
    eda_summary = run_eda(loaded, engineered_df)
    print(f"      Fraud rate={eda_summary['fraud_rate'] * 100:.3f}% | Figures saved={len(eda_summary['figures'])}")

    print("[4/4] Building leakage-free splits & saving artifacts...")
    prepared = prepare_and_save_splits(
        loaded=loaded,
        engineered_df=engineered_df,
        strategy=args.split_strategy,
    )
    print("      Phase 2 complete! Summary:")
    print(json.dumps(prepared.metadata["splits"], indent=2))
    print(f"      Transformed features: {prepared.metadata['n_features_transformed']}")


if __name__ == "__main__":
    main()
