"""Shared typed state, trace events & safety enums for the multi-agent workflow."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

WorkflowStatus = Literal[
    "queued",
    "running",
    "awaiting_review",
    "approved",
    "escalated",
    "dismissed",
    "failed",
]

RecommendationType = Literal[
    "monitor",
    "request_verification",
    "manual_hold_review",
    "escalate_compliance",
    "close_no_action",
]

HumanDecisionType = Literal[
    "approved_recommendation",
    "escalated",
    "overridden_dismissed",
]

# Safety invariant: NO irreversible or auto-blocking actions exist in the enum.
ALLOWED_RECOMMENDATIONS = {
    "monitor",
    "request_verification",
    "manual_hold_review",
    "escalate_compliance",
    "close_no_action",
}

ALLOWED_HUMAN_DECISIONS = {
    "approved_recommendation",
    "escalated",
    "overridden_dismissed",
}


class AgentTraceEvent(TypedDict):
    step_order: int
    agent_name: str
    tool_name: str | None
    status: Literal["started", "completed", "retried", "failed", "skipped"]
    duration_ms: float
    token_count: int
    input_summary: dict[str, Any]
    output_summary: dict[str, Any]
    error_message: str | None
    timestamp: str


class InvestigationState(TypedDict, total=False):
    case_ref: str
    transaction: dict[str, Any]
    complaint_text: str | None
    workflow_status: WorkflowStatus
    current_agent: str | None

    # Agent outputs (shared memory)
    transaction_context: dict[str, Any]
    fraud_result: dict[str, Any]
    complaint_result: dict[str, Any] | None
    policy_result: dict[str, Any]

    # Synthesis & HITL
    recommendation: RecommendationType
    report_json: dict[str, Any]
    report_markdown: str
    evidence_cards: list[dict[str, Any]]
    human_decision: HumanDecisionType | None
    human_notes: str | None
    reviewed_by: str | None
    reviewed_at: str | None

    # Observability
    trace: list[AgentTraceEvent]
    errors: list[str]
    total_latency_ms: float
    total_tokens: int
    estimated_cost_usd: float
    auto_blocked: bool  # Always False by design
