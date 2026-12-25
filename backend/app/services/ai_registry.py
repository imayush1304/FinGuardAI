"""Lazy singleton loader for AI services (fast sub-second API boot)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def get_fraud_predictor() -> Any:
    from ml.src.fraud.explainer import FraudPredictor

    return FraudPredictor()


@lru_cache(maxsize=1)
def get_complaint_classifier() -> Any:
    from ml.src.nlp.classifier import ComplaintClassifier

    return ComplaintClassifier()


@lru_cache(maxsize=1)
def get_rag_assistant() -> Any:
    from ml.src.rag.assistant import FinancialRAGAssistant

    return FinancialRAGAssistant()


@lru_cache(maxsize=1)
def get_orchestrator() -> Any:
    from ml.src.agents.sql_tool import ReadOnlySQLTool
    from ml.src.agents.workflow import InvestigationOrchestrator

    return InvestigationOrchestrator(
        sql_tool=ReadOnlySQLTool(),
        fraud_predictor=get_fraud_predictor(),
        complaint_classifier=get_complaint_classifier(),
        rag_assistant=get_rag_assistant(),
    )
