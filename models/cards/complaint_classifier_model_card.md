# FinGuard AI — Complaint Classification Model Card

- **Active Model:** `tfidf_logreg`
- **Data Source:** **`synthetic_demo`** (`900` complaints across `6` categories)
- **Generated At (UTC):** `2026-12-25T08:32:27.010671+00:00`

## Test-Set Metrics (Actual Measured Results)

| Model | Status | Accuracy | Precision (Macro) | Recall (Macro) | Macro F1 | Mean Confidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `tfidf_logreg` | trained | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8753 |
| `distilbert` | skipped_weights_unavailable | — | — | — | — | — |

> **Honesty Note:** DistilBERT metrics are NEVER fabricated. If weights were unavailable offline, re-run `python -m ml.src.nlp.run_phase4 --mode distilbert` on a network-connected machine (ideally GPU/Colab) to fine-tune and promote `distilbert-base-uncased`.
