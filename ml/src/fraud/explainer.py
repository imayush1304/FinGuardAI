"""Production-ready FraudPredictor with real SHAP explanations & risk scoring.

Supports both individual and batch predictions. Ready to be wired directly into
FastAPI endpoints (Phase 8) and the LangGraph Fraud Agent (Phase 6).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import torch

from ml.src.data.config import PROCESSED_DATA_DIR, PROJECT_ROOT
from ml.src.data.features import engineer_features

from .ann import FraudMLP, predict_ann_proba

DEFAULT_MANIFEST = PROJECT_ROOT / "models" / "artifacts" / "model_manifest.json"
DEFAULT_PREPROCESSOR = PROCESSED_DATA_DIR / "preprocessor.joblib"


def probability_to_risk_tier(
    prob: float,
    medium_thr: float = 0.35,
    high_thr: float = 0.70,
    critical_thr: float = 0.88,
) -> str:
    if prob >= critical_thr:
        return "critical"
    if prob >= high_thr:
        return "high"
    if prob >= medium_thr:
        return "medium"
    return "low"


class FraudPredictor:
    """Loads active fraud model + fitted preprocessor + SHAP explainer."""

    def __init__(
        self,
        manifest_path: Path = DEFAULT_MANIFEST,
        preprocessor_path: Path = DEFAULT_PREPROCESSOR,
    ) -> None:
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.model_name: str = self.manifest["best_model"]
        self.dataset_kind: str = self.manifest["dataset_kind"]
        self.data_source: str = self.manifest["data_source"]
        self.feature_names: list[str] = self.manifest["transformed_feature_names"]
        self.threshold: float = float(self.manifest["best_threshold"])
        self.risk_tiers: dict[str, float] = self.manifest.get(
            "risk_tiers", {"medium": 0.35, "high": 0.70, "critical": 0.88}
        )

        self.preprocessor = joblib.load(preprocessor_path)
        artifact_path = PROJECT_ROOT / self.manifest["best_artifact"]
        if self.model_name == "pytorch_ann":
            ckpt = torch.load(artifact_path, map_location="cpu", weights_only=True)
            model = FraudMLP(
                in_features=ckpt["in_features"],
                hidden_dims=tuple(ckpt["hidden_dims"]),
                dropout=ckpt["dropout"],
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self.model: Any = model
            self._explainer: Any = None
        else:
            self.model = joblib.load(artifact_path)
            if self.model_name in ("xgboost", "random_forest"):
                self._explainer = shap.TreeExplainer(self.model)
            else:
                self._explainer = None

    def _prepare_matrix(self, records: list[dict[str, Any]]) -> np.ndarray:
        df = pd.DataFrame(records)
        if self.dataset_kind == "paysim":
            # Ensure expected raw columns exist even for compact manual payloads
            for col, default in (
                ("nameOrig", "C0"),
                ("nameDest", "C0"),
                ("isFlaggedFraud", 0),
                ("isFraud", 0),
            ):
                if col not in df.columns:
                    df[col] = default
        eng = engineer_features(df, self.dataset_kind)
        return np.asarray(self.preprocessor.transform(eng), dtype=np.float32)

    def _predict_probs(self, X: np.ndarray) -> np.ndarray:
        if self.model_name == "pytorch_ann":
            return predict_ann_proba(self.model, X)
        return np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float32)

    def _compute_shap_matrix(self, X: np.ndarray) -> np.ndarray:
        if self._explainer is not None:
            sv = self._explainer.shap_values(X)
            if isinstance(sv, list):
                return np.asarray(sv[1], dtype=float)
            sv_arr = np.asarray(sv, dtype=float)
            return sv_arr[:, :, 1] if sv_arr.ndim == 3 else sv_arr
        if self.model_name == "logistic_regression":
            return X * self.model.coef_[0]
        # PyTorch ANN gradient * input attribution
        xt = torch.tensor(X, dtype=torch.float32, requires_grad=True)
        out = self.model(xt).sum()
        out.backward()
        return (xt.grad * xt).detach().numpy().astype(float)

    def _format_explanation(self, shap_row: np.ndarray, top_k: int = 6) -> list[dict[str, Any]]:
        order = np.argsort(np.abs(shap_row))[::-1][:top_k]
        return [
            {
                "feature": self.feature_names[i],
                "shap_value": round(float(shap_row[i]), 5),
                "direction": "increases_risk" if shap_row[i] >= 0 else "decreases_risk",
            }
            for i in order
        ]

    def predict_batch(self, records: list[dict[str, Any]], include_shap: bool = True) -> list[dict[str, Any]]:
        if not records:
            return []
        t0 = time.perf_counter()
        X = self._prepare_matrix(records)
        probs = self._predict_probs(X)
        shap_mat = self._compute_shap_matrix(X) if include_shap else None
        per_row_ms = ((time.perf_counter() - t0) * 1000.0) / len(records)

        if self._explainer is not None:
            self.explanation_method = "shap_tree"
        elif self.model_name == "logistic_regression":
            self.explanation_method = "shap_linear_coef"
        else:
            self.explanation_method = "gradient_x_input"

        outputs: list[dict[str, Any]] = []
        for idx, prob_raw in enumerate(probs):
            prob = float(np.clip(prob_raw, 0.0, 1.0))
            tier = probability_to_risk_tier(
                prob,
                medium_thr=self.risk_tiers["medium"],
                high_thr=self.risk_tiers["high"],
                critical_thr=self.risk_tiers["critical"],
            )
            drivers = self._format_explanation(shap_mat[idx]) if shap_mat is not None else []
            outputs.append({
                "fraud_probability": round(prob, 5),
                "risk_score": int(round(prob * 100)),
                "risk_tier": tier,
                "predicted_label": int(prob >= self.threshold),
                "threshold_used": round(self.threshold, 4),
                "model_name": self.model_name,
                "explanation_method": self.explanation_method,
                "data_source": self.data_source,
                "inference_latency_ms": round(per_row_ms, 4),
                "shap_top_drivers": drivers,
            })
        return outputs

    def predict_single(self, transaction: dict[str, Any], include_shap: bool = True) -> dict[str, Any]:
        return self.predict_batch([transaction], include_shap=include_shap)[0]
