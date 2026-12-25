"""5-Agent LangGraph-Compatible Investigation Orchestrator with HITL Approval Gate.

Workflow:
  TransactionAgent (RO SQL)
        │
        ├──► FraudAgent (Phase 3 ML + SHAP/Attributions)
        ├──► ComplaintAgent (Phase 4 NLP — conditionally skipped if no complaint)
        └──► PolicyAgent (Phase 5 RAG + Citations)
                    │
                    ▼
           InvestigationAgent (Structured Evidence Report)
                    │
                    ▼
           Human-in-the-Loop Gate (status='awaiting_review'; NEVER auto-blocks)
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from ml.src.fraud.explainer import FraudPredictor
from ml.src.nlp.classifier import ComplaintClassifier
from ml.src.rag.assistant import FinancialRAGAssistant

from .sql_tool import ReadOnlySQLTool
from .state import (
    ALLOWED_HUMAN_DECISIONS,
    AgentTraceEvent,
    HumanDecisionType,
    InvestigationState,
    RecommendationType,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _select_recommendation(risk_tier: str, complaint_category: str | None) -> RecommendationType:
    if risk_tier == "critical":
        return "escalate_compliance"
    if risk_tier == "high":
        return "manual_hold_review"
    if risk_tier == "medium" or complaint_category == "unauthorized_transaction_fraud":
        return "request_verification"
    if complaint_category is not None:
        return "monitor"
    return "close_no_action"


class InvestigationOrchestrator:
    """Multi-agent orchestrator with retries, tracing, conditional routing & HITL safety."""

    def __init__(
        self,
        sql_tool: ReadOnlySQLTool | None = None,
        fraud_predictor: FraudPredictor | None = None,
        complaint_classifier: ComplaintClassifier | None = None,
        rag_assistant: FinancialRAGAssistant | None = None,
        max_retries: int = 2,
    ) -> None:
        self.sql_tool = sql_tool or ReadOnlySQLTool()
        self.fraud_predictor = fraud_predictor or FraudPredictor()
        self.complaint_classifier = complaint_classifier or ComplaintClassifier()
        self.rag_assistant = rag_assistant or FinancialRAGAssistant()
        self.max_retries = max_retries

    def _emit_and_record(
        self,
        state: InvestigationState,
        *,
        agent_name: str,
        tool_name: str | None,
        status: str,
        duration_ms: float,
        input_summary: dict[str, Any],
        output_summary: dict[str, Any],
        token_count: int = 0,
        error_message: str | None = None,
        on_event: Callable[[AgentTraceEvent], None] | None = None,
    ) -> None:
        event: AgentTraceEvent = {
            "step_order": len(state["trace"]) + 1,
            "agent_name": agent_name,
            "tool_name": tool_name,
            "status": status,  # type: ignore[typeddict-item]
            "duration_ms": round(duration_ms, 3),
            "token_count": token_count,
            "input_summary": input_summary,
            "output_summary": output_summary,
            "error_message": error_message,
            "timestamp": _utc_now(),
        }
        state["trace"].append(event)
        state["total_tokens"] += token_count
        if on_event is not None:
            on_event(event)

    def _run_with_retry(
        self,
        state: InvestigationState,
        *,
        agent_name: str,
        tool_name: str | None,
        fn: Callable[[], dict[str, Any]],
        input_summary: dict[str, Any],
        summarize_output: Callable[[dict[str, Any]], dict[str, Any]],
        on_event: Callable[[AgentTraceEvent], None] | None = None,
    ) -> dict[str, Any]:
        state["current_agent"] = agent_name
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            if attempt > 0:
                self._emit_and_record(
                    state,
                    agent_name=agent_name,
                    tool_name=tool_name,
                    status="retried",
                    duration_ms=0.0,
                    input_summary={"attempt": attempt + 1, **input_summary},
                    output_summary={},
                    error_message=str(last_exc) if last_exc else None,
                    on_event=on_event,
                )
            try:
                result = fn()
                dur = (time.perf_counter() - t0) * 1000.0
                toks = int(result.get("prompt_tokens", 0)) + int(result.get("completion_tokens", 0))
                self._emit_and_record(
                    state,
                    agent_name=agent_name,
                    tool_name=tool_name,
                    status="completed",
                    duration_ms=dur,
                    input_summary=input_summary,
                    output_summary=summarize_output(result),
                    token_count=toks,
                    on_event=on_event,
                )
                return result
            except Exception as exc:
                last_exc = exc
                dur = (time.perf_counter() - t0) * 1000.0
                if attempt == self.max_retries:
                    state["errors"].append(f"{agent_name}: {exc}")
                    self._emit_and_record(
                        state,
                        agent_name=agent_name,
                        tool_name=tool_name,
                        status="failed",
                        duration_ms=dur,
                        input_summary=input_summary,
                        output_summary={},
                        error_message=str(exc),
                        on_event=on_event,
                    )
                    raise
        raise RuntimeError(f"Unreachable retry exit in {agent_name}")

    # ------------------------------------------------------------------
    # Individual Agent Nodes
    # ------------------------------------------------------------------
    def _transaction_agent(
        self, state: InvestigationState, on_event: Callable[[AgentTraceEvent], None] | None
    ) -> dict[str, Any]:
        tx = state["transaction"]
        account_id = str(tx.get("nameOrig") or tx.get("account_id") or "UNKNOWN")

        def _work() -> dict[str, Any]:
            summary = self.sql_tool.get_account_summary(account_id)
            history = self.sql_tool.get_account_history(account_id, limit=8)
            avg_amt = float(summary.get("avg_amount") or 0.0)
            tx_amt = float(tx.get("amount") or 0.0)
            amount_ratio = round(tx_amt / avg_amt, 2) if avg_amt > 0 else 1.0
            return {
                "sql_backend": self.sql_tool.backend,
                "account_id": account_id,
                "summary": summary,
                "recent_history": history,
                "amount_vs_account_avg_ratio": amount_ratio,
            }

        return self._run_with_retry(
            state,
            agent_name="transaction_agent",
            tool_name="readonly_sql_tool",
            fn=_work,
            input_summary={"account_id": account_id, "sql_backend": self.sql_tool.backend},
            summarize_output=lambda r: {
                "tx_count": r["summary"]["tx_count"],
                "historical_fraud_flags": r["summary"]["historical_fraud_flags"],
                "amount_vs_avg_ratio": r["amount_vs_account_avg_ratio"],
            },
            on_event=on_event,
        )

    def _fraud_agent(
        self, state: InvestigationState, on_event: Callable[[AgentTraceEvent], None] | None
    ) -> dict[str, Any]:
        tx = state["transaction"]
        return self._run_with_retry(
            state,
            agent_name="fraud_agent",
            tool_name="fraud_predictor_shap",
            fn=lambda: self.fraud_predictor.predict_single(tx, include_shap=True),
            input_summary={"type": tx.get("type"), "amount": tx.get("amount")},
            summarize_output=lambda r: {
                "model_name": r["model_name"],
                "fraud_probability": r["fraud_probability"],
                "risk_score": r["risk_score"],
                "risk_tier": r["risk_tier"],
                "explanation_method": r.get("explanation_method"),
            },
            on_event=on_event,
        )

    def _complaint_agent(
        self, state: InvestigationState, on_event: Callable[[AgentTraceEvent], None] | None
    ) -> dict[str, Any] | None:
        text = (state.get("complaint_text") or "").strip()
        if not text:
            # Conditional routing: skip NLP agent cleanly when no complaint narrative is attached
            self._emit_and_record(
                state,
                agent_name="complaint_agent",
                tool_name="complaint_classifier",
                status="skipped",
                duration_ms=0.0,
                input_summary={"reason": "no_complaint_text"},
                output_summary={},
                on_event=on_event,
            )
            return None

        return self._run_with_retry(
            state,
            agent_name="complaint_agent",
            tool_name="complaint_classifier",
            fn=lambda: self.complaint_classifier.classify(text),
            input_summary={"narrative_length": len(text)},
            summarize_output=lambda r: {
                "predicted_category": r["predicted_category"],
                "confidence_score": r["confidence_score"],
                "needs_manual_triage": r["needs_manual_triage"],
            },
            on_event=on_event,
        )

    def _policy_agent(
        self, state: InvestigationState, on_event: Callable[[AgentTraceEvent], None] | None
    ) -> dict[str, Any]:
        risk_tier = state["fraud_result"]["risk_tier"]
        complaint = state.get("complaint_result")
        cmp_cat = complaint["predicted_category"] if complaint else None

        if risk_tier in ("high", "critical"):
            query = "What AML escalation SLA, SAR timeline, and HITL review policy apply to high or critical risk transactions?"
        elif cmp_cat == "unauthorized_transaction_fraud":
            query = "What Regulation E liability tiers and provisional credit timelines apply to unauthorized fraud transfers?"
        elif cmp_cat == "credit_card_billing_dispute":
            query = "What chargeback evidence and SLA rules apply to credit card billing disputes?"
        else:
            query = "What human-in-the-loop review and monitoring policy applies to low or medium risk transactions?"

        return self._run_with_retry(
            state,
            agent_name="policy_agent",
            tool_name="rag_policy_search",
            fn=lambda: self.rag_assistant.ask(query, top_k=3),
            input_summary={"query": query, "risk_tier": risk_tier, "complaint_category": cmp_cat},
            summarize_output=lambda r: {
                "citations_found": len(r["citations"]),
                "llm_provider": r["llm_provider"],
                "guardrail_blocked": r["guardrail_blocked"],
            },
            on_event=on_event,
        )

    def _investigation_agent(
        self, state: InvestigationState, on_event: Callable[[AgentTraceEvent], None] | None
    ) -> dict[str, Any]:
        def _synthesize() -> dict[str, Any]:
            tx_ctx = state["transaction_context"]
            fraud = state["fraud_result"]
            cmp_res = state.get("complaint_result")
            pol = state["policy_result"]
            cmp_cat = cmp_res["predicted_category"] if cmp_res else None
            rec = _select_recommendation(fraud["risk_tier"], cmp_cat)

            evidence_cards: list[dict[str, Any]] = [
                {
                    "type": "transaction_history",
                    "title": f"Account {tx_ctx['account_id']} SQL Summary",
                    "details": tx_ctx["summary"],
                },
                {
                    "type": "fraud_prediction",
                    "title": f"ML Risk Score: {fraud['risk_score']}/100 ({fraud['risk_tier'].upper()})",
                    "details": {
                        "model": fraud["model_name"],
                        "probability": fraud["fraud_probability"],
                        "explanation_method": fraud.get("explanation_method"),
                        "top_drivers": fraud["shap_top_drivers"][:5],
                    },
                },
            ]
            if cmp_res:
                evidence_cards.append({
                    "type": "complaint_classification",
                    "title": f"Complaint: {cmp_res['display_name']}",
                    "details": {
                        "category": cmp_res["predicted_category"],
                        "confidence": cmp_res["confidence_score"],
                        "needs_manual_triage": cmp_res["needs_manual_triage"],
                    },
                })
            for cit in pol["citations"]:
                evidence_cards.append({
                    "type": "policy_citation",
                    "title": f"[{cit['index']}] {cit['title']} — {cit['section_title']}",
                    "details": {"score": cit["score"], "page": cit["page_number"], "excerpt": cit["excerpt"]},
                })

            driver_bullets = "\n".join(
                f"- `{d['feature']}`: `{d['shap_value']:+.5f}` ({d['direction'].replace('_', ' ')})"
                for d in fraud["shap_top_drivers"][:5]
            )
            cite_bullets = "\n".join(
                f"- **[{c['index']}]** *{c['title']}* ({c['section_title']}, p.{c['page_number']} — sim `{c['score']:.3f}`)"
                for c in pol["citations"]
            )
            cmp_section = (
                f"- **Category:** `{cmp_res['predicted_category']}` ({cmp_res['display_name']})\n"
                f"- **Confidence:** `{cmp_res['confidence_score']:.2%}` | Manual Triage Flag: `{cmp_res['needs_manual_triage']}`"
                if cmp_res
                else "_No customer complaint narrative attached to this investigation (Complaint Agent skipped)._"
            )

            report_md = f"""# FinGuard AI — Investigation Report `{state['case_ref']}`

> **Safety Notice:** This report is **decision-support only**. FinGuard AI did **not** automatically block any payment or execute any irreversible action. Status: **`awaiting_review`**.

## 1. Executive Summary
- **Recommended Analyst Action:** **`{rec}`**
- **Fraud Probability / Risk Tier:** `{fraud['fraud_probability']:.4f}` (**{fraud['risk_score']}/100**, `{fraud['risk_tier'].upper()}`)
- **Scoring Model:** `{fraud['model_name']}` (`data_source={fraud['data_source']}`)
- **Transaction:** `{state['transaction'].get('type')}` of **`${float(state['transaction'].get('amount', 0)):,.2f}`** from `{tx_ctx['account_id']}`

## 2. Historical Account Evidence (Read-Only SQL)
- **Prior Recorded Transactions:** `{tx_ctx['summary']['tx_count']}` (backend: `{tx_ctx['sql_backend']}`)
- **Historical Average / Max:** `${tx_ctx['summary']['avg_amount']:,.2f}` / `${tx_ctx['summary']['max_amount']:,.2f}`
- **Historical Fraud Flags:** `{tx_ctx['summary']['historical_fraud_flags']}`
- **Amount vs Account Average Ratio:** `{tx_ctx['amount_vs_account_avg_ratio']}×`

## 3. Model Explanation (`{fraud.get('explanation_method', 'attribution')}`)
{driver_bullets}

## 4. Customer Complaint Assessment
{cmp_section}

## 5. Applicable Financial Policies & Guidance
{pol['answer']}

### Retrieved Source Citations
{cite_bullets}
"""
            report_json = {
                "case_ref": state["case_ref"],
                "recommendation": rec,
                "auto_blocked": False,
                "workflow_status": "awaiting_review",
                "risk_score": fraud["risk_score"],
                "risk_tier": fraud["risk_tier"],
                "fraud_probability": fraud["fraud_probability"],
                "complaint_category": cmp_cat,
                "policy_citation_count": len(pol["citations"]),
                "evidence_count": len(evidence_cards),
            }
            return {
                "recommendation": rec,
                "report_json": report_json,
                "report_markdown": report_md,
                "evidence_cards": evidence_cards,
            }

        return self._run_with_retry(
            state,
            agent_name="investigation_agent",
            tool_name="report_synthesizer",
            fn=_synthesize,
            input_summary={"risk_tier": state["fraud_result"]["risk_tier"]},
            summarize_output=lambda r: {
                "recommendation": r["recommendation"],
                "evidence_count": len(r["evidence_cards"]),
                "auto_blocked": False,
            },
            on_event=on_event,
        )

    # ------------------------------------------------------------------
    # Orchestrator Entrypoints
    # ------------------------------------------------------------------
    def run(
        self,
        transaction: dict[str, Any],
        complaint_text: str | None = None,
        *,
        case_ref: str | None = None,
        on_event: Callable[[AgentTraceEvent], None] | None = None,
    ) -> InvestigationState:
        """Execute the full 5-agent workflow and pause strictly at HITL `awaiting_review`."""
        t_start = time.perf_counter()
        state: InvestigationState = {
            "case_ref": case_ref or f"INV-{uuid.uuid4().hex[:8].upper()}",
            "transaction": dict(transaction),
            "complaint_text": complaint_text,
            "workflow_status": "running",
            "current_agent": None,
            "trace": [],
            "errors": [],
            "total_latency_ms": 0.0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "auto_blocked": False,
        }

        try:
            state["transaction_context"] = self._transaction_agent(state, on_event)
            state["fraud_result"] = self._fraud_agent(state, on_event)
            state["complaint_result"] = self._complaint_agent(state, on_event)
            state["policy_result"] = self._policy_agent(state, on_event)
            synthesis = self._investigation_agent(state, on_event)

            state["recommendation"] = synthesis["recommendation"]
            state["report_json"] = synthesis["report_json"]
            state["report_markdown"] = synthesis["report_markdown"]
            state["evidence_cards"] = synthesis["evidence_cards"]
            state["workflow_status"] = "awaiting_review"  # Mandatory HITL pause
            state["current_agent"] = "human_review_gate"
            state["estimated_cost_usd"] = float(state["policy_result"].get("estimated_cost_usd", 0.0))
        except Exception:
            state["workflow_status"] = "failed"

        state["total_latency_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
        return state

    @staticmethod
    def submit_human_decision(
        state: InvestigationState,
        decision: HumanDecisionType,
        *,
        reviewer_id: str,
        notes: str = "",
    ) -> InvestigationState:
        """Apply authenticated human analyst decision after HITL review."""
        if state.get("workflow_status") != "awaiting_review":
            raise ValueError(f"Cannot review investigation in status '{state.get('workflow_status')}'.")
        if decision not in ALLOWED_HUMAN_DECISIONS:
            raise ValueError(f"Invalid human decision '{decision}'. Allowed: {sorted(ALLOWED_HUMAN_DECISIONS)}")

        status_map = {
            "approved_recommendation": "approved",
            "escalated": "escalated",
            "overridden_dismissed": "dismissed",
        }
        updated: InvestigationState = dict(state)  # type: ignore[assignment]
        updated["human_decision"] = decision
        updated["human_notes"] = notes
        updated["reviewed_by"] = reviewer_id
        updated["reviewed_at"] = _utc_now()
        updated["workflow_status"] = status_map[decision]  # type: ignore[typeddict-item]
        updated["current_agent"] = None
        updated["auto_blocked"] = False
        return updated

    def has_native_langgraph(self) -> bool:
        try:
            import langgraph  # noqa: F401
            return True
        except ImportError:
            return False
