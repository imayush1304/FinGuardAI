"""CLI entrypoint for Phase 3: Train, compare, explain & persist fraud detection models."""

from __future__ import annotations

import json

from .train import run_training_pipeline


def main() -> None:
    comparison = run_training_pipeline()
    best = comparison["best_model"]
    print("\n=== Phase 3 Complete ===")
    print(f"Champion Model (by val PR-AUC): {best}")
    print(f"Data Source: {comparison['data_source']}")
    for name, info in comparison["models"].items():
        m = info["test_metrics"]
        print(
            f"  - {name:20s} | P={m['precision']:.4f} R={m['recall']:.4f} "
            f"F1={m['f1']:.4f} ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} "
            f"| p50={info['latency']['single_p50_ms']:.3f}ms"
        )
    print("\nTop 5 Global SHAP Drivers:")
    print(json.dumps(comparison["top_global_shap_features"][:5], indent=2))


if __name__ == "__main__":
    main()
