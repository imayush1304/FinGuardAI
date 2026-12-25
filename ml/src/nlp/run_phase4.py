"""CLI entrypoint for Phase 4: Complaint classification training & evaluation."""

from __future__ import annotations

import argparse
import json

from .train import run_nlp_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="FinGuard AI — Phase 4 Complaint NLP")
    parser.add_argument("--mode", choices=["auto", "baseline", "distilbert"], default="auto")
    parser.add_argument("--generate-demo", action="store_true", default=True)
    parser.add_argument("--rows", type=int, default=900)
    args = parser.parse_args()

    res = run_nlp_pipeline(mode=args.mode, generate_demo=args.generate_demo, demo_rows=args.rows)
    print("\n=== Phase 4 Complete ===")
    print(f"Active Model: {res['best_model']} | Data Source: {res['data_source']}")
    for name, info in res["models"].items():
        if info["status"] == "trained":
            m = info["test_metrics"]
            print(f"  - {name:14s} | Acc={m['accuracy']:.4f} MacroF1={m['macro_f1']:.4f} Conf={m['mean_confidence']:.4f}")
        else:
            print(f"  - {name:14s} | {info['status']} (smoke test: {json.dumps(info.get('offline_architecture_smoke_test'))})")


if __name__ == "__main__":
    main()
