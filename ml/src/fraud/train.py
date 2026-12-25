"""Model training, tuning, cross-validation, comparison, plots & SHAP summary."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from ml.src.data.config import FIGURES_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT, RANDOM_SEED, REPORTS_DIR

from .ann import predict_ann_proba, train_fraud_ann
from .metrics import benchmark_latency, evaluate_predictions, find_optimal_f1_threshold

ARTIFACTS_DIR = PROJECT_ROOT / "models" / "artifacts"
CARDS_DIR = PROJECT_ROOT / "models" / "cards"

THEME = {
    "surface": "#11161D",
    "grid": "#232C38",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "palette": ["#3B82F6", "#14B8A6", "#F59E0B", "#EF4444"],
}


def _style_mpl() -> None:
    plt.rcParams.update({
        "figure.facecolor": THEME["surface"],
        "axes.facecolor": THEME["surface"],
        "axes.edgecolor": THEME["grid"],
        "axes.labelcolor": THEME["text"],
        "xtick.color": THEME["muted"],
        "ytick.color": THEME["muted"],
        "text.color": THEME["text"],
        "grid.color": THEME["grid"],
        "grid.alpha": 0.5,
        "font.size": 9.5,
    })


def _source_note(data_source: str) -> str:
    if data_source == "synthetic_demo":
        return "Source: Synthetic Demo Dataset (PaySim Schema — Not Real Benchmark)"
    return f"Source: {data_source}"


def _plot_model_comparison(results: dict[str, Any], data_source: str, out_path: Path) -> None:
    _style_mpl()
    models = list(results.keys())
    metric_keys = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    metric_labels = ["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    x = np.arange(len(metric_labels))
    width = 0.19

    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    for i, name in enumerate(models):
        vals = [results[name]["test_metrics"][k] for k in metric_keys]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=name, color=THEME["palette"][i % 4])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (Held-out Test Set)")
    ax.set_title("Fraud Detection Model Comparison (Test Set)", pad=18, fontweight="bold")
    ax.legend(frameon=False, ncol=4, loc="upper center")
    fig.text(0.5, 0.90, _source_note(data_source), ha="center", color=THEME["muted"], fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_roc_pr_curves(results: dict[str, Any], data_source: str, out_path: Path) -> None:
    _style_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8))
    for i, (name, info) in enumerate(results.items()):
        color = THEME["palette"][i % 4]
        roc = info["test_metrics"]["roc_curve"]
        pr = info["test_metrics"]["pr_curve"]
        ax1.plot([p["x"] for p in roc], [p["y"] for p in roc], color=color, lw=2.0, label=f"{name} ({info['test_metrics']['roc_auc']:.4f})")
        ax2.plot([p["x"] for p in pr], [p["y"] for p in pr], color=color, lw=2.0, label=f"{name} ({info['test_metrics']['pr_auc']:.4f})")

    ax1.plot([0, 1], [0, 1], "--", color=THEME["muted"], lw=1)
    ax1.set_title("ROC Curves (Test Set)", fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(frameon=False, fontsize=8)

    ax2.set_title("Precision-Recall Curves (Primary Metric)", fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(frameon=False, fontsize=8)

    fig.suptitle("ROC & Precision-Recall Comparison", fontsize=12, fontweight="bold", y=0.98)
    fig.text(0.5, 0.92, _source_note(data_source), ha="center", color=THEME["muted"], fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrices(results: dict[str, Any], data_source: str, out_path: Path) -> None:
    _style_mpl()
    names = list(results.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(13.0, 3.6))
    for ax, name in zip(axes, names):
        cm = results[name]["test_metrics"]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap="Blues", aspect="auto")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["True 0", "True 1"])
        ax.set_title(f"{name}\n(thr={results[name]['threshold']:.3f})", fontsize=9.5, fontweight="bold")
        vmax = mat.max()
        for r in range(2):
            for c in range(2):
                txt_color = "#0F172A" if mat[r, c] > vmax * 0.5 else THEME["text"]
                ax.text(c, r, f"{mat[r, c]:,}", ha="center", va="center", fontweight="bold", color=txt_color)

    fig.suptitle("Confusion Matrices on Held-Out Test Set", fontsize=12, fontweight="bold", y=1.02)
    fig.text(0.5, 0.94, _source_note(data_source), ha="center", color=THEME["muted"], fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_ann_curve(history: dict[str, list[float]], data_source: str, out_path: Path) -> None:
    _style_mpl()
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2))
    ax1.plot(epochs, history["train_loss"], label="Train Loss", color=THEME["palette"][0], lw=2.0)
    ax1.plot(epochs, history["val_loss"], label="Val Loss", color=THEME["palette"][3], lw=2.0)
    ax1.set_title("PyTorch ANN Loss Curve", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Weighted BCE Loss")
    ax1.legend(frameon=False)

    ax2.plot(epochs, history["val_pr_auc"], label="Val PR-AUC", color=THEME["palette"][1], lw=2.2, marker="o", markersize=3.5)
    ax2.set_title("PyTorch ANN Validation PR-AUC", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("PR-AUC")
    ax2.legend(frameon=False)

    fig.text(0.5, 0.94, _source_note(data_source), ha="center", color=THEME["muted"], fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _compute_and_plot_shap(
    best_model_name: str,
    best_model_obj: Any,
    X_bg: np.ndarray,
    X_eval: np.ndarray,
    feature_names: list[str],
    data_source: str,
    out_path: Path,
) -> list[dict[str, Any]]:
    """Compute real SHAP global feature importance for the winning model."""
    sample = X_eval[: min(600, len(X_eval))]
    if best_model_name in ("xgboost", "random_forest"):
        explainer = shap.TreeExplainer(best_model_obj)
        sv = explainer.shap_values(sample)
        if isinstance(sv, list):
            sv = sv[1]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            sv = sv[:, :, 1]
    elif best_model_name == "logistic_regression":
        explainer = shap.LinearExplainer(best_model_obj, X_bg[: min(300, len(X_bg))])
        sv = explainer.shap_values(sample)
    else:
        # Fallback for PyTorch ANN: gradient * input approximation
        best_model_obj.eval()
        xt = torch.tensor(sample, dtype=torch.float32, requires_grad=True)
        out = best_model_obj(xt).sum()
        out.backward()
        sv = (xt.grad * xt).detach().numpy()

    mean_abs = np.abs(np.asarray(sv, dtype=float)).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    top_items = [
        {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs[i]), 5)}
        for i in order[:15]
    ]

    _style_mpl()
    top_plot = top_items[:12][::-1]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.barh([d["feature"] for d in top_plot], [d["mean_abs_shap"] for d in top_plot], color=THEME["palette"][1])
    ax.set_xlabel("Mean |SHAP Value| (Impact on Fraud Log-Odds / Score)")
    ax.set_title(f"Top 12 Global Fraud Drivers — {best_model_name} (SHAP)", pad=18, fontweight="bold")
    fig.text(0.5, 0.90, _source_note(data_source), ha="center", color=THEME["muted"], fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return top_items


def _write_model_card(
    best_name: str,
    comparison: dict[str, Any],
    metadata: dict[str, Any],
    top_shap: list[dict[str, Any]],
) -> Path:
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, info in comparison["models"].items():
        m = info["test_metrics"]
        lat = info["latency"]["single_p50_ms"]
        mark = " **(Selected)**" if name == best_name else ""
        rows.append(
            f"| {name}{mark} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | "
            f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {info['threshold']:.3f} | {lat:.3f} ms |"
        )

    shap_lines = "\n".join(f"- `{item['feature']}`: {item['mean_abs_shap']:.5f}" for item in top_shap[:8])
    card = f"""# FinGuard AI — Fraud Detection Model Card

- **Selected Champion Model:** `{best_name}`
- **Selection Criterion:** Highest **validation PR-AUC** (primary metric for imbalanced fraud; test set untouched until final report)
- **Dataset Kind / Source:** `{metadata['dataset_kind']}` / **`{metadata['data_source']}`**
- **Split Strategy:** `{metadata['split_strategy']}` (`70%` train / `15%` val / `15%` test)
- **Generated At (UTC):** `{comparison['generated_at']}`

> **Integrity Notice:** If `data_source` is `synthetic_demo`, these metrics reflect the offline synthetic PaySim-schema dataset only and must be re-run on real Kaggle PaySim or Credit Card Fraud data before claiming production benchmark results.

## Test-Set Comparison (Actual Measured Results)

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Val-Tuned Threshold | Single Latency (p50) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

## Top Global SHAP Drivers (`{best_name}`)
{shap_lines}

## Intended Use & Safety Boundaries
- Decision-support risk scoring for payment fraud analysts.
- **Never** automatically blocks payments or executes irreversible financial actions.
- Must be monitored for feature/concept drift as fraud patterns evolve.
"""
    card_path = CARDS_DIR / "fraud_detection_model_card.md"
    card_path.write_text(card, encoding="utf-8")
    return card_path


def run_training_pipeline(
    processed_dir: Path = PROCESSED_DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Train LogReg, RF, XGBoost, and PyTorch ANN; compare, explain, and persist artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((processed_dir / "metadata.json").read_text(encoding="utf-8"))
    data = np.load(processed_dir / "splits.npz")
    X_train, X_val, X_test = data["X_train"], data["X_val"], data["X_test"]
    y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]
    feature_names: list[str] = metadata["transformed_feature_names"]
    data_source: str = metadata["data_source"]

    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    scale_pos_weight = float(n_neg / max(n_pos, 1))
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)

    trained_objects: dict[str, Any] = {}
    results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Logistic Regression (Tuned C via 3-fold CV PR-AUC)
    # ------------------------------------------------------------------
    print("[1/4] Training & tuning Logistic Regression...")
    best_lr, best_lr_cv, best_c = None, -1.0, 1.0
    for c_val in (0.1, 1.0, 5.0):
        cand = LogisticRegression(
            C=c_val,
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_SEED,
        )
        scores = cross_val_score(cand, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
        mean_sc = float(scores.mean())
        if mean_sc > best_lr_cv:
            best_lr_cv, best_c = mean_sc, c_val
    best_lr = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED)
    best_lr.fit(X_train, y_train)
    joblib.dump(best_lr, artifacts_dir / "logistic_regression.joblib")
    val_p = best_lr.predict_proba(X_val)[:, 1]
    thr = find_optimal_f1_threshold(y_val, val_p)
    test_p = best_lr.predict_proba(X_test)[:, 1]
    trained_objects["logistic_regression"] = best_lr
    results["logistic_regression"] = {
        "algorithm": "LogisticRegression",
        "artifact": "models/artifacts/logistic_regression.joblib",
        "hyperparams": {"C": best_c, "class_weight": "balanced"},
        "cv_pr_auc_mean": round(best_lr_cv, 5),
        "threshold": round(thr, 4),
        "val_metrics": evaluate_predictions(y_val, val_p, thr),
        "test_metrics": evaluate_predictions(y_test, test_p, thr),
        "latency": benchmark_latency(lambda x: best_lr.predict_proba(x)[:, 1], X_test),
    }

    # ------------------------------------------------------------------
    # 2. Random Forest (Tuned max_depth via 3-fold CV PR-AUC)
    # ------------------------------------------------------------------
    print("[2/4] Training & tuning Random Forest...")
    best_rf_cv, best_rf_cfg = -1.0, (12, 2)
    for depth, min_leaf in ((10, 4), (16, 2)):
        cand = RandomForestClassifier(
            n_estimators=160,
            max_depth=depth,
            min_samples_leaf=min_leaf,
            class_weight="balanced_subsample",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        scores = cross_val_score(cand, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
        mean_sc = float(scores.mean())
        if mean_sc > best_rf_cv:
            best_rf_cv, best_rf_cfg = mean_sc, (depth, min_leaf)
    best_rf = RandomForestClassifier(
        n_estimators=220,
        max_depth=best_rf_cfg[0],
        min_samples_leaf=best_rf_cfg[1],
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    best_rf.fit(X_train, y_train)
    joblib.dump(best_rf, artifacts_dir / "random_forest.joblib")
    val_p = best_rf.predict_proba(X_val)[:, 1]
    thr = find_optimal_f1_threshold(y_val, val_p)
    test_p = best_rf.predict_proba(X_test)[:, 1]
    trained_objects["random_forest"] = best_rf
    results["random_forest"] = {
        "algorithm": "RandomForestClassifier",
        "artifact": "models/artifacts/random_forest.joblib",
        "hyperparams": {
            "n_estimators": 220,
            "max_depth": best_rf_cfg[0],
            "min_samples_leaf": best_rf_cfg[1],
            "class_weight": "balanced_subsample",
        },
        "cv_pr_auc_mean": round(best_rf_cv, 5),
        "threshold": round(thr, 4),
        "val_metrics": evaluate_predictions(y_val, val_p, thr),
        "test_metrics": evaluate_predictions(y_test, test_p, thr),
        "latency": benchmark_latency(lambda x: best_rf.predict_proba(x)[:, 1], X_test),
    }

    # ------------------------------------------------------------------
    # 3. XGBoost (Tuned depth/lr via validation PR-AUC + early stopping)
    # ------------------------------------------------------------------
    print("[3/4] Training & tuning XGBoost...")
    best_xgb_cv, best_xgb_cfg = -1.0, (4, 0.05)
    for depth, lr in ((3, 0.08), (5, 0.05), (6, 0.05)):
        cand = XGBClassifier(
            n_estimators=220,
            max_depth=depth,
            learning_rate=lr,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=RANDOM_SEED,
            n_jobs=4,
            tree_method="hist",
        )
        scores = cross_val_score(cand, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
        mean_sc = float(scores.mean())
        if mean_sc > best_xgb_cv:
            best_xgb_cv, best_xgb_cfg = mean_sc, (depth, lr)
    best_xgb = XGBClassifier(
        n_estimators=400,
        max_depth=best_xgb_cfg[0],
        learning_rate=best_xgb_cfg[1],
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=25,
        random_state=RANDOM_SEED,
        n_jobs=4,
        tree_method="hist",
    )
    best_xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    joblib.dump(best_xgb, artifacts_dir / "xgboost.joblib")
    val_p = best_xgb.predict_proba(X_val)[:, 1]
    thr = find_optimal_f1_threshold(y_val, val_p)
    test_p = best_xgb.predict_proba(X_test)[:, 1]
    trained_objects["xgboost"] = best_xgb
    results["xgboost"] = {
        "algorithm": "XGBClassifier",
        "artifact": "models/artifacts/xgboost.joblib",
        "hyperparams": {
            "max_depth": best_xgb_cfg[0],
            "learning_rate": best_xgb_cfg[1],
            "best_iteration": int(getattr(best_xgb, "best_iteration", 0)),
            "scale_pos_weight": round(scale_pos_weight, 3),
        },
        "cv_pr_auc_mean": round(best_xgb_cv, 5),
        "threshold": round(thr, 4),
        "val_metrics": evaluate_predictions(y_val, val_p, thr),
        "test_metrics": evaluate_predictions(y_test, test_p, thr),
        "latency": benchmark_latency(lambda x: best_xgb.predict_proba(x)[:, 1], X_test),
    }

    # ------------------------------------------------------------------
    # 4. PyTorch ANN (FraudMLP)
    # ------------------------------------------------------------------
    print("[4/4] Training PyTorch ANN (FraudMLP)...")
    ann_res = train_fraud_ann(X_train, y_train, X_val, y_val, seed=RANDOM_SEED)
    torch.save(
        {
            "state_dict": ann_res.model.state_dict(),
            "in_features": int(X_train.shape[1]),
            "hidden_dims": ann_res.hyperparams["hidden_dims"],
            "dropout": ann_res.hyperparams["dropout"],
            "history": ann_res.history,
            "best_epoch": ann_res.best_epoch,
        },
        artifacts_dir / "pytorch_ann.pt",
    )
    val_p = predict_ann_proba(ann_res.model, X_val)
    thr = find_optimal_f1_threshold(y_val, val_p)
    test_p = predict_ann_proba(ann_res.model, X_test)
    trained_objects["pytorch_ann"] = ann_res.model
    results["pytorch_ann"] = {
        "algorithm": "PyTorch FraudMLP",
        "artifact": "models/artifacts/pytorch_ann.pt",
        "hyperparams": ann_res.hyperparams,
        "best_epoch": ann_res.best_epoch,
        "device": ann_res.device_used,
        "history": ann_res.history,
        "threshold": round(thr, 4),
        "val_metrics": evaluate_predictions(y_val, val_p, thr),
        "test_metrics": evaluate_predictions(y_test, test_p, thr),
        "latency": benchmark_latency(lambda x: predict_ann_proba(ann_res.model, x), X_test),
    }

    # ------------------------------------------------------------------
    # Select Champion strictly by VALIDATION PR-AUC (tie-break ROC-AUC)
    # ------------------------------------------------------------------
    best_name = max(
        results.keys(),
        key=lambda k: (results[k]["val_metrics"]["pr_auc"], results[k]["val_metrics"]["roc_auc"]),
    )

    # Diagnostic Plots & SHAP Global Importance
    _plot_model_comparison(results, data_source, figures_dir / "06_model_comparison_metrics.png")
    _plot_roc_pr_curves(results, data_source, figures_dir / "07_roc_and_pr_curves.png")
    _plot_confusion_matrices(results, data_source, figures_dir / "08_confusion_matrices.png")
    _plot_ann_curve(ann_res.history, data_source, figures_dir / "09_pytorch_ann_learning_curve.png")
    top_shap = _compute_and_plot_shap(
        best_model_name=best_name,
        best_model_obj=trained_objects[best_name],
        X_bg=X_train,
        X_eval=X_test,
        feature_names=feature_names,
        data_source=data_source,
        out_path=figures_dir / "10_shap_summary_importance.png",
    )

    generated_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "best_model": best_name,
        "best_artifact": results[best_name]["artifact"],
        "best_threshold": results[best_name]["threshold"],
        "dataset_kind": metadata["dataset_kind"],
        "data_source": data_source,
        "transformed_feature_names": feature_names,
        "risk_tiers": {"medium": 0.35, "high": 0.70, "critical": 0.88},
        "top_global_shap_features": top_shap,
        "generated_at": generated_at,
    }
    (artifacts_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    comparison = {
        "generated_at": generated_at,
        "data_source": data_source,
        "dataset_kind": metadata["dataset_kind"],
        "selection_metric": "val_pr_auc",
        "best_model": best_name,
        "models": results,
        "top_global_shap_features": top_shap,
        "figures": [
            "reports/figures/06_model_comparison_metrics.png",
            "reports/figures/07_roc_and_pr_curves.png",
            "reports/figures/08_confusion_matrices.png",
            "reports/figures/09_pytorch_ann_learning_curve.png",
            "reports/figures/10_shap_summary_importance.png",
        ],
    }
    (reports_dir / "fraud_model_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    _write_model_card(best_name, comparison, metadata, top_shap)

    return comparison
