"""Reusable ComplaintClassifier inference service for FastAPI & LangGraph Complaint Agent."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from ml.src.data.config import PROJECT_ROOT

from .config import CATEGORY_DISPLAY_NAMES, COMPLAINT_MANIFEST_PATH, LOW_CONFIDENCE_THRESHOLD
from .data import clean_complaint_text


class ComplaintClassifier:
    """Loads active complaint classifier (DistilBERT or TF-IDF+LogReg) with confidence scoring."""

    def __init__(self, manifest_path: Path = COMPLAINT_MANIFEST_PATH) -> None:
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.model_name: str = self.manifest["best_model"]
        self.data_source: str = self.manifest["data_source"]
        self.categories: list[str] = self.manifest["categories"]
        self.display_names: dict[str, str] = self.manifest.get("display_names", CATEGORY_DISPLAY_NAMES)

        artifact_path = PROJECT_ROOT / self.manifest["artifact"]
        if self.model_name == "distilbert":
            # Lazy-import transformers so non-DistilBERT cold starts stay sub-second
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(artifact_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(artifact_path)
            self.model.eval()
            self._pipeline = None
        else:
            bundle = joblib.load(artifact_path)
            self._pipeline = bundle["pipeline"]
            self.tokenizer = None
            self.model = None

    def _predict_probs(self, cleaned_texts: list[str]) -> np.ndarray:
        if self.model_name == "distilbert":
            enc = self.tokenizer(
                cleaned_texts,
                truncation=True,
                padding=True,
                max_length=192,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self.model(**enc).logits
                return torch.softmax(logits, dim=-1).numpy()
        return np.asarray(self._pipeline.predict_proba(cleaned_texts), dtype=float)

    def classify_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        if not texts:
            return []
        t0 = time.perf_counter()
        cleaned = [clean_complaint_text(t) for t in texts]
        probs_mat = self._predict_probs(cleaned)
        per_row_ms = ((time.perf_counter() - t0) * 1000.0) / len(texts)

        results: list[dict[str, Any]] = []
        for probs in probs_mat:
            idx = int(np.argmax(probs))
            cat = self.categories[idx]
            conf = float(probs[idx])
            dist = {
                self.categories[i]: round(float(probs[i]), 5)
                for i in np.argsort(probs)[::-1]
            }
            results.append({
                "predicted_category": cat,
                "display_name": self.display_names.get(cat, cat),
                "confidence_score": round(conf, 5),
                "needs_manual_triage": conf < LOW_CONFIDENCE_THRESHOLD,
                "class_probabilities": dist,
                "model_name": self.model_name,
                "data_source": self.data_source,
                "inference_latency_ms": round(per_row_ms, 4),
            })
        return results

    def classify(self, text: str) -> dict[str, Any]:
        return self.classify_batch([text])[0]
