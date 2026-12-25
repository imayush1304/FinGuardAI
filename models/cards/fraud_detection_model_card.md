# FinGuard AI — Fraud Detection Model Card

- **Selected Champion Model:** `pytorch_ann`
- **Selection Criterion:** Highest **validation PR-AUC** (primary metric for imbalanced fraud; test set untouched until final report)
- **Dataset Kind / Source:** `paysim` / **`synthetic_demo`**
- **Split Strategy:** `chronological` (`70%` train / `15%` val / `15%` test)
- **Generated At (UTC):** `2026-12-25T08:29:11.038959+00:00`

> **Integrity Notice:** If `data_source` is `synthetic_demo`, these metrics reflect the offline synthetic PaySim-schema dataset only and must be re-run on real Kaggle PaySim or Credit Card Fraud data before claiming production benchmark results.

## Test-Set Comparison (Actual Measured Results)

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Val-Tuned Threshold | Single Latency (p50) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.8250 | 0.9429 | 0.8800 | 0.9986 | 0.9624 | 0.950 | 0.039 ms |
| random_forest | 1.0000 | 0.9000 | 0.9474 | 0.9904 | 0.9557 | 0.693 | 44.498 ms |
| xgboost | 1.0000 | 0.9143 | 0.9552 | 0.9990 | 0.9596 | 0.950 | 0.276 ms |
| pytorch_ann **(Selected)** | 0.9849 | 0.9286 | 0.9559 | 0.9988 | 0.9638 | 0.544 | 0.268 ms |

## Top Global SHAP Drivers (`pytorch_ann`)
- `dest_was_zero_before`: 0.78366
- `type_PAYMENT`: 0.72351
- `log_oldbalanceDest`: 0.70182
- `is_merchant_dest`: 0.69948
- `amount`: 0.57000
- `newbalanceOrig`: 0.50100
- `step`: 0.49134
- `is_high_risk_type`: 0.43270

## Intended Use & Safety Boundaries
- Decision-support risk scoring for payment fraud analysts.
- **Never** automatically blocks payments or executes irreversible financial actions.
- Must be monitored for feature/concept drift as fraud patterns evolve.
