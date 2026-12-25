"""Evaluation metrics, threshold optimization, curve downsampling & latency benchmarking."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the probability threshold that maximizes F1 on the VALIDATION set only."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (2.0 * precisions[:-1] * recalls[:-1]) / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    best_idx = int(np.argmax(f1_scores))
    return float(np.clip(thresholds[best_idx], 0.05, 0.95))


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 120) -> list[dict[str, float]]:
    if len(x) <= max_points:
        idxs = np.arange(len(x))
    else:
        idxs = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [{"x": round(float(x[i]), 5), "y": round(float(y[i]), 5)} for i in idxs]


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute full imbalanced classification metrics and curve payloads."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec_c, rec_c, _ = precision_recall_curve(y_true, y_prob)

    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "roc_curve": _downsample_curve(fpr, tpr),
        "pr_curve": _downsample_curve(rec_c[::-1], prec_c[::-1]),
    }


def benchmark_latency(predict_fn: Callable[[np.ndarray], np.ndarray], X_sample: np.ndarray, n_single_runs: int = 80) -> dict[str, float]:
    """Measure real inference latency (batch total/per-row and single-transaction p50/p95 ms)."""
    # Warmup
    _ = predict_fn(X_sample[: min(16, len(X_sample))])

    t0 = time.perf_counter()
    _ = predict_fn(X_sample)
    batch_total_ms = (time.perf_counter() - t0) * 1000.0

    single_times: list[float] = []
    runs = min(n_single_runs, len(X_sample))
    for i in range(runs):
        row = X_sample[i : i + 1]
        s0 = time.perf_counter()
        _ = predict_fn(row)
        single_times.append((time.perf_counter() - s0) * 1000.0)

    arr = np.array(single_times, dtype=float)
    return {
        "single_p50_ms": round(float(np.percentile(arr, 50)), 4),
        "single_p95_ms": round(float(np.percentile(arr, 95)), 4),
        "single_mean_ms": round(float(np.mean(arr)), 4),
        "batch_size": int(len(X_sample)),
        "batch_total_ms": round(float(batch_total_ms), 4),
        "batch_per_row_ms": round(float(batch_total_ms / max(len(X_sample), 1)), 5),
    }
