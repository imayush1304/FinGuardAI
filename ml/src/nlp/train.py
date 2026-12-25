"""Phase 4 training, evaluation, confusion matrix & baseline-vs-DistilBERT comparison."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ml.src.data.config import FIGURES_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, REPORTS_DIR

from .config import (
    BASELINE_ARTIFACT_PATH,
    CATEGORY_DISPLAY_NAMES,
    COMPLAINT_CATEGORIES,
    COMPLAINT_MANIFEST_PATH,
    COMPLAINT_MODEL_CARD_PATH,
    DISTILBERT_MODEL_NAME,
)
from .data import load_complaints

THEME = {"surface": "#11161D", "grid": "#232C38", "text": "#F1F5F9", "muted": "#94A3B8", "accent": "#14B8A6"}


def _evaluate_multiclass(y_true: np.ndarray, y_probs: np.ndarray, categories: list[str]) -> dict[str, Any]:
    y_pred = y_probs.argmax(axis=-1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(categories))))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "mean_confidence": round(float(y_probs.max(axis=-1).mean()), 5),
        "confusion_matrix": cm.tolist(),
    }


def _plot_confusion_matrix(cm: list[list[int]], categories: list[str], model_name: str, source: str, out_path: Path) -> None:
    plt.rcParams.update({
        "figure.facecolor": THEME["surface"],
        "axes.facecolor": THEME["surface"],
        "text.color": THEME["text"],
        "axes.labelcolor": THEME["text"],
        "xtick.color": THEME["muted"],
        "ytick.color": THEME["muted"],
    })
    short = [c.replace("_", " ").title()[:18] for c in categories]
    mat = np.array(cm)
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(short)), short, rotation=32, ha="right", fontsize=8)
    ax.set_yticks(range(len(short)), short, fontsize=8)
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("True Category")
    ax.set_title(f"Complaint Confusion Matrix — {model_name}", pad=18, fontweight="bold")
    vmax = max(1, mat.max())
    for r in range(len(short)):
        for c in range(len(short)):
            color = "#0F172A" if mat[r, c] > vmax * 0.5 else THEME["text"]
            ax.text(c, r, str(mat[r, c]), ha="center", va="center", fontsize=8.5, fontweight="bold", color=color)
    subtitle = "Source: Synthetic Demo Dataset (CFPB Schema — Not Real Benchmark)" if source == "synthetic_demo" else f"Source: {source}"
    fig.text(0.5, 0.93, subtitle, ha="center", color=THEME["muted"], fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_class_distribution(counts: dict[str, int], source: str, out_path: Path) -> None:
    labels = [c.replace("_", " ").title()[:24] for c in counts.keys()]
    vals = list(counts.values())
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    bars = ax.barh(labels[::-1], vals[::-1], color=THEME["accent"])
    ax.set_xlabel("Complaint Count")
    ax.set_title("Complaint Category Distribution", pad=16, fontweight="bold")
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 3, b.get_y() + b.get_height() / 2, str(v), va="center", color=THEME["text"], fontsize=8.5)
    subtitle = "Source: Synthetic Demo Dataset (CFPB Schema — Not Real Benchmark)" if source == "synthetic_demo" else f"Source: {source}"
    fig.text(0.5, 0.90, subtitle, ha="center", color=THEME["muted"], fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_nlp_pipeline(
    mode: str = "auto",
    generate_demo: bool = True,
    demo_rows: int = 900,
) -> dict[str, Any]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    BASELINE_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    COMPLAINT_MODEL_CARD_PATH.parent.mkdir(parents=True, exist_ok=True)

    loaded = load_complaints(generate_demo=generate_demo, demo_rows=demo_rows)
    df = loaded.df
    label2id = {c: i for i, c in enumerate(COMPLAINT_CATEGORIES)}
    y_all = df["category"].map(label2id).to_numpy(dtype=np.int64)
    texts_all = df["narrative"].tolist()

    X_train, X_temp, y_train, y_temp = train_test_split(
        texts_all, y_all, test_size=0.30, stratify=y_all, random_state=RANDOM_SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )

    # Save sample complaints for Phase 8 DB seeding & interactive UI demos
    sample_records = df.head(80).to_dict(orient="records")
    (PROCESSED_DATA_DIR / "sample_complaints.json").write_text(
        json.dumps({"data_source": loaded.source, "categories": COMPLAINT_CATEGORIES, "records": sample_records}, indent=2),
        encoding="utf-8",
    )

    # 1. Strong Classical Baseline: TF-IDF (1-2 grams) + Logistic Regression
    print("[1/2] Training TF-IDF + Logistic Regression baseline...")
    baseline_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=12_000, sublinear_tf=True)),
        ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
    ])
    baseline_pipe.fit(X_train, y_train)
    joblib.dump({"pipeline": baseline_pipe, "categories": COMPLAINT_CATEGORIES}, BASELINE_ARTIFACT_PATH)

    t0 = time.perf_counter()
    base_test_probs = baseline_pipe.predict_proba(X_test)
    base_latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(X_test), 1)
    base_metrics = _evaluate_multiclass(y_test, base_test_probs, COMPLAINT_CATEGORIES)
    base_metrics["batch_per_row_ms"] = round(base_latency_ms, 4)

    models_report: dict[str, Any] = {
        "tfidf_logreg": {
            "status": "trained",
            "artifact": "models/artifacts/complaint_tfidf_logreg.joblib",
            "test_metrics": base_metrics,
        }
    }

    best_model = "tfidf_logreg"
    best_metrics = base_metrics

    # 2. DistilBERT Fine-Tuning (optional if transformers is installed & weights reachable)
    print("[2/2] Checking DistilBERT fine-tuning availability...")
    if mode in ("auto", "distilbert"):
        try:
            from .distilbert_trainer import finetune_distilbert, verify_distilbert_architecture_offline

            smoke_info = verify_distilbert_architecture_offline(num_labels=len(COMPLAINT_CATEGORIES))
            bert_out = finetune_distilbert(
                X_train, y_train, X_val, y_val, X_test, COMPLAINT_CATEGORIES,
                model_name=DISTILBERT_MODEL_NAME,
            )
            bert_metrics = _evaluate_multiclass(y_test, bert_out.test_probs, COMPLAINT_CATEGORIES)
            models_report["distilbert"] = {
                "status": "trained",
                "base_model": DISTILBERT_MODEL_NAME,
                "artifact": "models/artifacts/distilbert_complaint",
                "best_epoch": bert_out.best_epoch,
                "device": bert_out.device,
                "history": bert_out.history,
                "test_metrics": bert_metrics,
            }
            if bert_metrics["macro_f1"] >= base_metrics["macro_f1"]:
                best_model = "distilbert"
                best_metrics = bert_metrics
        except Exception as exc:
            models_report["distilbert"] = {
                "status": "skipped_weights_unavailable",
                "base_model": DISTILBERT_MODEL_NAME,
                "reason": str(exc)[:300],
                "note": (
                    "Fine-tuning code is complete. Install `transformers` and re-run with internet/GPU "
                    "to download distilbert-base-uncased weights and compare."
                ),
            }
    else:
        models_report["distilbert"] = {
            "status": "skipped_baseline_mode",
            "base_model": DISTILBERT_MODEL_NAME,
            "note": "Ran with --mode baseline (cloud/fast build).",
        }

    # Plots
    class_counts = {c: int((df["category"] == c).sum()) for c in COMPLAINT_CATEGORIES}
    _plot_class_distribution(class_counts, loaded.source, FIGURES_DIR / "12_complaint_class_distribution.png")
    _plot_confusion_matrix(
        best_metrics["confusion_matrix"],
        COMPLAINT_CATEGORIES,
        best_model,
        loaded.source,
        FIGURES_DIR / "11_complaint_confusion_matrix.png",
    )

    generated_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "best_model": best_model,
        "artifact": models_report[best_model]["artifact"],
        "categories": COMPLAINT_CATEGORIES,
        "display_names": CATEGORY_DISPLAY_NAMES,
        "data_source": loaded.source,
        "generated_at": generated_at,
    }
    COMPLAINT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    comparison = {
        "generated_at": generated_at,
        "data_source": loaded.source,
        "row_count": int(len(df)),
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "categories": COMPLAINT_CATEGORIES,
        "class_counts": class_counts,
        "best_model": best_model,
        "models": models_report,
        "figures": [
            "reports/figures/11_complaint_confusion_matrix.png",
            "reports/figures/12_complaint_class_distribution.png",
        ],
    }
    (REPORTS_DIR / "complaint_model_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    card = f"""# FinGuard AI — Complaint Classification Model Card

- **Active Model:** `{best_model}`
- **Data Source:** **`{loaded.source}`** (`{len(df)}` complaints across `{len(COMPLAINT_CATEGORIES)}` categories)
- **Generated At (UTC):** `{generated_at}`

## Test-Set Metrics (Actual Measured Results)

| Model | Status | Accuracy | Precision (Macro) | Recall (Macro) | Macro F1 | Mean Confidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `tfidf_logreg` | trained | {base_metrics['accuracy']:.4f} | {base_metrics['precision_macro']:.4f} | {base_metrics['recall_macro']:.4f} | {base_metrics['macro_f1']:.4f} | {base_metrics['mean_confidence']:.4f} |
| `distilbert` | {models_report.get('distilbert', {}).get('status', 'not_run')} | {'{:.4f}'.format(models_report['distilbert']['test_metrics']['accuracy']) if models_report.get('distilbert', {}).get('status') == 'trained' else '—'} | {'{:.4f}'.format(models_report['distilbert']['test_metrics']['precision_macro']) if models_report.get('distilbert', {}).get('status') == 'trained' else '—'} | {'{:.4f}'.format(models_report['distilbert']['test_metrics']['recall_macro']) if models_report.get('distilbert', {}).get('status') == 'trained' else '—'} | {'{:.4f}'.format(models_report['distilbert']['test_metrics']['macro_f1']) if models_report.get('distilbert', {}).get('status') == 'trained' else '—'} | {'{:.4f}'.format(models_report['distilbert']['test_metrics']['mean_confidence']) if models_report.get('distilbert', {}).get('status') == 'trained' else '—'} |

> **Honesty Note:** DistilBERT metrics are NEVER fabricated. If weights were unavailable offline, re-run `python -m ml.src.nlp.run_phase4 --mode distilbert` on a network-connected machine (ideally GPU/Colab) to fine-tune and promote `distilbert-base-uncased`.
"""
    COMPLAINT_MODEL_CARD_PATH.write_text(card, encoding="utf-8")
    return comparison
