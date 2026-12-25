"""Unit tests for Phase 4 Complaint NLP cleaning, DistilBERT architecture, and inference."""

from __future__ import annotations

import unittest

from ml.src.nlp.classifier import ComplaintClassifier
from ml.src.nlp.data import clean_complaint_text
from ml.src.nlp.distilbert_trainer import verify_distilbert_architecture_offline


class TestPhase4ComplaintNLP(unittest.TestCase):
    def test_clean_complaint_text_redacts_cfpb_tokens(self) -> None:
        raw = "On XX/XX/2026 account XXXX   had an\nunauthorized charge."
        cleaned = clean_complaint_text(raw)
        self.assertIn("[REDACTED]", cleaned)
        self.assertNotIn("XXXX", cleaned)
        self.assertNotIn("\n", cleaned)

    def test_distilbert_forward_backward_smoke(self) -> None:
        info = verify_distilbert_architecture_offline(num_labels=6)
        self.assertEqual(info["logits_shape"], [4, 6])
        self.assertAlmostEqual(info["prob_row_sum_mean"], 1.0, places=3)

    def test_classifier_single_and_batch(self) -> None:
        clf = ComplaintClassifier()
        res = clf.classify("Someone used my stolen card for unauthorized overseas purchases.")
        self.assertEqual(res["predicted_category"], "unauthorized_transaction_fraud")
        self.assertAlmostEqual(sum(res["class_probabilities"].values()), 1.0, places=3)
        self.assertGreaterEqual(res["confidence_score"], 0.0)
        self.assertLessEqual(res["confidence_score"], 1.0)

        batch = clf.classify_batch([
            "My mortgage escrow payment spiked unexpectedly.",
            "A debt collector keeps calling about a paid medical bill.",
        ])
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch[0]["predicted_category"], "loan_mortgage_servicing")
        self.assertEqual(batch[1]["predicted_category"], "debt_collection_credit_report")


if __name__ == "__main__":
    unittest.main()
