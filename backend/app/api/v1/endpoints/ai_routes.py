"""Complaints NLP, RAG Assistant (SSE streaming), Policy Documents & Agentic Investigations."""

from __future__ import annotations

import base64
import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.core.security import get_current_user, require_roles
from backend.app.db.database import execute, fetch_all, fetch_one
from backend.app.services.ai_registry import (
    get_complaint_classifier,
    get_orchestrator,
    get_rag_assistant,
)
from backend.app.services.pdf_report import build_investigation_pdf
from backend.app.websockets.manager import ws_manager
from ml.src.rag.loader import ALLOWED_EXTENSIONS

router = APIRouter(tags=["Complaints, RAG, Documents & Investigations"])


# --- Pydantic Schemas ---
class ComplaintCreate(BaseModel):
    narrative: str = Field(..., min_length=12, max_length=5000)
    transaction_id: int | None = None


class ChatRequest(BaseModel):
    session_id: int | None = None
    query: str = Field(..., min_length=2, max_length=2000)
    doc_type: str | None = None
    effective_year: int | None = None


class FeedbackRequest(BaseModel):
    feedback: str = Field(..., pattern="^(up|down)$")


class DocumentUploadRequest(BaseModel):
    filename: str = Field(..., min_length=3, max_length=200)
    content_base64: str | None = None
    content_text: str | None = None
    title: str | None = None
    doc_type: str = Field(default="policy", max_length=80)
    source_org: str = Field(default="Uploaded Policy", max_length=120)
    effective_year: int | None = 2026


class DocumentSearchRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=5, ge=1, le=12)
    doc_type: str | None = None


class RunInvestigationRequest(BaseModel):
    transaction_id: int | None = None
    transaction_payload: dict[str, Any] | None = None
    complaint_text: str | None = None


class HumanReviewRequest(BaseModel):
    decision: str = Field(..., pattern="^(approved_recommendation|escalated|overridden_dismissed)$")
    notes: str = Field(default="", max_length=2000)


# ==============================================================================
# Complaints NLP
# ==============================================================================
@router.get("/complaints")
def list_complaints(
    search: str = Query(default=""),
    category: str = Query(default=""),
    user: dict[str, Any] = Depends(get_current_user),
) -> list[dict[str, Any]]:
    clauses = ["1=1"]
    params: list[Any] = []
    if search.strip():
        like = f"%{search.strip()}%"
        clauses.append("(narrative LIKE ? OR complaint_ref LIKE ?)")
        params.extend([like, like])
    if category.strip():
        clauses.append("predicted_category = ?")
        params.append(category.strip())
    rows = fetch_all(
        f"SELECT * FROM complaints WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT 100",
        tuple(params),
    )
    for r in rows:
        r["class_probabilities"] = json.loads(r["class_probabilities_json"]) if r.get("class_probabilities_json") else {}
        r.pop("class_probabilities_json", None)
    return rows


@router.get("/complaints/stats")
def complaint_stats(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    dist = fetch_all(
        "SELECT predicted_category AS category, display_name, COUNT(*) AS count, ROUND(AVG(confidence_score), 3) AS avg_confidence "
        "FROM complaints GROUP BY predicted_category, display_name ORDER BY count DESC"
    )
    totals = fetch_one(
        "SELECT COUNT(*) AS total, SUM(CASE WHEN needs_manual_triage = 1 THEN 1 ELSE 0 END) AS low_confidence, "
        "ROUND(AVG(confidence_score), 3) AS avg_confidence FROM complaints"
    ) or {}
    return {"totals": totals, "distribution": dist}


@router.post("/complaints")
def create_complaint(payload: ComplaintCreate, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    pred = get_complaint_classifier().classify(payload.narrative)
    ref = f"CMP-{uuid.uuid4().hex[:7].upper()}"
    cid = execute(
        """
        INSERT INTO complaints (
            complaint_ref, transaction_id, submitted_by, narrative, predicted_category,
            display_name, confidence_score, needs_manual_triage, class_probabilities_json,
            model_name, data_source, investigation_status, inference_latency_ms
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'manual_input', 'queued', ?)
        """,
        (
            ref, payload.transaction_id, user["id"], payload.narrative.strip(),
            pred["predicted_category"], pred["display_name"], pred["confidence_score"],
            int(pred["needs_manual_triage"]), json.dumps(pred["class_probabilities"]),
            pred["model_name"], pred["inference_latency_ms"],
        ),
    )
    return {"id": cid, "complaint_ref": ref, "narrative": payload.narrative.strip(), **pred}


# ==============================================================================
# Financial RAG Assistant & Streaming SSE
# ==============================================================================
@router.get("/assistant/sessions")
def list_sessions(user: dict[str, Any] = Depends(get_current_user)) -> list[dict[str, Any]]:
    return fetch_all(
        "SELECT s.*, (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count "
        "FROM chat_sessions s WHERE s.user_id = ? ORDER BY s.updated_at DESC",
        (user["id"],),
    )


@router.post("/assistant/sessions")
def create_session(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    sid = execute("INSERT INTO chat_sessions (user_id, title) VALUES (?, 'New Policy Chat')", (user["id"],))
    return fetch_one("SELECT * FROM chat_sessions WHERE id = ?", (sid,))  # type: ignore[return-value]


@router.get("/assistant/sessions/{session_id}")
def get_session(session_id: int, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    sess = fetch_one("SELECT * FROM chat_sessions WHERE id = ? AND user_id = ?", (session_id, user["id"]))
    if not sess:
        raise HTTPException(status_code=404, detail="Chat session not found.")
    msgs = fetch_all("SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id ASC", (session_id,))
    for m in msgs:
        m["citations"] = json.loads(m["citations_json"]) if m.get("citations_json") else []
        m.pop("citations_json", None)
    return {"session": sess, "messages": msgs}


@router.delete("/assistant/sessions/{session_id}")
def delete_session(session_id: int, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, str]:
    execute("DELETE FROM chat_sessions WHERE id = ? AND user_id = ?", (session_id, user["id"]))
    return {"message": "Session deleted."}


@router.post("/assistant/messages/{message_id}/feedback")
def save_message_feedback(message_id: int, payload: FeedbackRequest, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, str]:
    execute("UPDATE chat_messages SET feedback = ? WHERE id = ?", (payload.feedback, message_id))
    return {"message": "Feedback saved."}


def _prepare_chat_session(session_id: int | None, query: str, user_id: int) -> tuple[int, list[dict[str, str]]]:
    if session_id is None:
        title = query[:52].strip() + ("..." if len(query) > 52 else "")
        session_id = execute("INSERT INTO chat_sessions (user_id, title) VALUES (?, ?)", (user_id, title))
    else:
        sess = fetch_one("SELECT id, title FROM chat_sessions WHERE id = ? AND user_id = ?", (session_id, user_id))
        if not sess:
            raise HTTPException(status_code=404, detail="Chat session not found.")
        if sess["title"] == "New Policy Chat":
            execute("UPDATE chat_sessions SET title = ?, updated_at = datetime('now') WHERE id = ?", (query[:56], session_id))
    history = fetch_all(
        "SELECT role, content FROM chat_messages WHERE session_id = ? ORDER BY id DESC LIMIT 6",
        (session_id,),
    )
    history.reverse()
    execute("INSERT INTO chat_messages (session_id, role, content) VALUES (?, 'user', ?)", (session_id, query))
    execute("UPDATE chat_sessions SET updated_at = datetime('now') WHERE id = ?", (session_id,))
    return session_id, history


@router.post("/assistant/chat")
def assistant_chat(payload: ChatRequest, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    session_id, history = _prepare_chat_session(payload.session_id, payload.query, user["id"])
    filters = {k: v for k, v in {"doc_type": payload.doc_type, "effective_year": payload.effective_year}.items() if v}
    res = get_rag_assistant().ask(payload.query, filters=filters or None, history=history)
    msg_id = execute(
        """
        INSERT INTO chat_messages (
            session_id, role, content, citations_json, llm_provider,
            prompt_tokens, completion_tokens, estimated_cost_usd, latency_ms
        ) VALUES (?, 'assistant', ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id, res["answer"], json.dumps(res["citations"]), res["llm_provider"],
            res["prompt_tokens"], res["completion_tokens"], res["estimated_cost_usd"], res["latency_ms"],
        ),
    )
    return {"session_id": session_id, "message_id": msg_id, **res}


@router.post("/assistant/chat/stream")
def assistant_chat_stream(payload: ChatRequest, user: dict[str, Any] = Depends(get_current_user)) -> StreamingResponse:
    session_id, history = _prepare_chat_session(payload.session_id, payload.query, user["id"])
    filters = {k: v for k, v in {"doc_type": payload.doc_type, "effective_year": payload.effective_year}.items() if v}
    res = get_rag_assistant().ask(payload.query, filters=filters or None, history=history)
    msg_id = execute(
        """
        INSERT INTO chat_messages (
            session_id, role, content, citations_json, llm_provider,
            prompt_tokens, completion_tokens, estimated_cost_usd, latency_ms
        ) VALUES (?, 'assistant', ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id, res["answer"], json.dumps(res["citations"]), res["llm_provider"],
            res["prompt_tokens"], res["completion_tokens"], res["estimated_cost_usd"], res["latency_ms"],
        ),
    )

    def event_gen():
        yield f"data: {json.dumps({'event': 'meta', 'session_id': session_id, 'message_id': msg_id, 'citations': res['citations'], 'guardrail_blocked': res['guardrail_blocked']})}\n\n"
        for tok in get_rag_assistant().llm.stream_tokens(res["answer"], chunk_words=3):
            yield f"data: {json.dumps({'event': 'token', 'data': tok})}\n\n"
        yield f"data: {json.dumps({'event': 'done', 'llm_provider': res['llm_provider'], 'latency_ms': res['latency_ms'], 'prompt_tokens': res['prompt_tokens'], 'completion_tokens': res['completion_tokens'], 'estimated_cost_usd': res['estimated_cost_usd']})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# ==============================================================================
# Document Management & Retrieval Testing
# ==============================================================================
@router.get("/documents")
def list_documents(search: str = Query(default=""), user: dict[str, Any] = Depends(get_current_user)) -> list[dict[str, Any]]:
    if search.strip():
        like = f"%{search.strip()}%"
        return fetch_all(
            "SELECT * FROM documents WHERE title LIKE ? OR original_filename LIKE ? OR doc_type LIKE ? ORDER BY id DESC",
            (like, like, like),
        )
    return fetch_all("SELECT * FROM documents ORDER BY id DESC")


@router.get("/documents/stats")
def document_stats(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return get_rag_assistant().store.stats()


@router.post("/documents/search")
def search_documents(payload: DocumentSearchRequest, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    filters = {"doc_type": payload.doc_type} if payload.doc_type else None
    hits = get_rag_assistant().store.search(payload.query, top_k=payload.top_k, filters=filters)
    return {"query": payload.query, "count": len(hits), "results": hits}


@router.post("/documents/upload")
def upload_document(
    payload: DocumentUploadRequest,
    user: dict[str, Any] = Depends(require_roles("admin", "analyst")),
) -> dict[str, Any]:
    ext = Path(payload.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex}{ext}"
    dest = settings.upload_dir / safe_name

    if payload.content_base64:
        raw_bytes = base64.b64decode(payload.content_base64)
        if len(raw_bytes) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="File exceeds maximum allowed size.")
        dest.write_bytes(raw_bytes)
    elif payload.content_text:
        raw_bytes = payload.content_text.encode("utf-8")
        dest.write_bytes(raw_bytes)
    else:
        raise HTTPException(status_code=400, detail="Provide content_base64 or content_text.")

    info = get_rag_assistant().ingest_file(
        dest,
        extra_metadata={
            "title": payload.title or Path(payload.filename).stem.replace("_", " ").title(),
            "doc_type": payload.doc_type,
            "source_org": payload.source_org,
            "effective_year": payload.effective_year,
        },
    )
    doc_id = info["doc_id"]
    if doc_id:
        execute(
            """
            INSERT OR REPLACE INTO documents (
                doc_id, title, original_filename, storage_path, doc_type, source_org,
                effective_year, file_size_bytes, chunk_count, status, uploaded_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'indexed', ?)
            """,
            (
                doc_id,
                payload.title or Path(payload.filename).stem.replace("_", " ").title(),
                payload.filename,
                str(dest.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                payload.doc_type,
                payload.source_org,
                payload.effective_year,
                len(raw_bytes),
                info["chunks_added"],
                user["id"],
            ),
        )
    return info


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str, user: dict[str, Any] = Depends(require_roles("admin", "analyst"))) -> dict[str, Any]:
    res = get_rag_assistant().delete_document(doc_id)
    execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
    return res


# ==============================================================================
# Agentic AI Investigations & HITL
# ==============================================================================
@router.get("/investigations")
def list_investigations(user: dict[str, Any] = Depends(get_current_user)) -> list[dict[str, Any]]:
    return fetch_all(
        """
        SELECT i.id, i.case_ref, i.transaction_id, i.workflow_status, i.fraud_probability,
               i.risk_score, i.risk_tier, i.complaint_category, i.recommendation,
               i.auto_blocked, i.human_decision, i.total_latency_ms, i.total_tokens,
               i.estimated_cost_usd, i.created_at, t.transaction_ref, t.amount, t.account_id
        FROM investigations i
        LEFT JOIN transactions t ON t.id = i.transaction_id
        ORDER BY i.id DESC LIMIT 100
        """
    )


@router.post("/investigations/run")
def run_investigation(
    payload: RunInvestigationRequest,
    user: dict[str, Any] = Depends(require_roles("admin", "analyst")),
) -> dict[str, Any]:
    tx_row = None
    if payload.transaction_id is not None:
        tx_row = fetch_one("SELECT * FROM transactions WHERE id = ?", (payload.transaction_id,))
        if not tx_row:
            raise HTTPException(status_code=404, detail="Transaction not found.")
        tx_dict = {
            "nameOrig": tx_row["account_id"],
            "nameDest": tx_row["counterparty_id"] or "C0",
            "type": tx_row["transaction_type"],
            "amount": tx_row["amount"],
            "oldbalanceOrg": tx_row["old_balance_orig"],
            "newbalanceOrig": tx_row["new_balance_orig"],
            "oldbalanceDest": tx_row["old_balance_dest"],
            "newbalanceDest": tx_row["new_balance_dest"],
            "step": tx_row["step"],
        }
    elif payload.transaction_payload:
        tx_dict = payload.transaction_payload
    else:
        raise HTTPException(status_code=400, detail="Provide transaction_id or transaction_payload.")

    case_ref = f"INV-{uuid.uuid4().hex[:8].upper()}"

    def _on_event(ev):
        ws_manager.broadcast_sync("agent_event", {"case_ref": case_ref, **ev})

    state = get_orchestrator().run(tx_dict, complaint_text=payload.complaint_text, case_ref=case_ref, on_event=_on_event)

    inv_id = execute(
        """
        INSERT INTO investigations (
            case_ref, transaction_id, triggered_by, workflow_status, fraud_probability,
            risk_score, risk_tier, complaint_category, recommendation, report_markdown,
            report_json, evidence_json, auto_blocked, total_latency_ms, total_tokens, estimated_cost_usd
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
        """,
        (
            state["case_ref"],
            tx_row["id"] if tx_row else None,
            user["id"],
            state["workflow_status"],
            state.get("fraud_result", {}).get("fraud_probability"),
            state.get("fraud_result", {}).get("risk_score"),
            state.get("fraud_result", {}).get("risk_tier"),
            (state.get("complaint_result") or {}).get("predicted_category"),
            state.get("recommendation"),
            state.get("report_markdown"),
            json.dumps(state.get("report_json", {})),
            json.dumps(state.get("evidence_cards", [])),
            state.get("total_latency_ms", 0.0),
            state.get("total_tokens", 0),
            state.get("estimated_cost_usd", 0.0),
        ),
    )
    for ev in state["trace"]:
        execute(
            """
            INSERT INTO agent_execution_logs (
                investigation_id, step_order, agent_name, tool_name, status,
                duration_ms, token_count, input_json, output_json, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                inv_id, ev["step_order"], ev["agent_name"], ev.get("tool_name"), ev["status"],
                ev["duration_ms"], ev["token_count"], json.dumps(ev["input_summary"]),
                json.dumps(ev["output_summary"]), ev.get("error_message"),
            ),
        )
    execute(
        """
        INSERT INTO notifications (user_id, category, severity, title, message, link_path)
        VALUES (?, 'investigation', 'info', ?, ?, '/investigations')
        """,
        (user["id"], f"Investigation Ready: {case_ref}", f"Status: awaiting_review | Recommended: {state.get('recommendation')}"),
    )
    ws_manager.broadcast_sync(
        "investigation_complete",
        {"id": inv_id, "case_ref": case_ref, "status": state["workflow_status"], "risk_score": state.get("fraud_result", {}).get("risk_score")},
    )
    return {"id": inv_id, **state}


@router.get("/investigations/{inv_id}")
def get_investigation(inv_id: int, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    inv = fetch_one("SELECT * FROM investigations WHERE id = ?", (inv_id,))
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found.")
    logs = fetch_all("SELECT * FROM agent_execution_logs WHERE investigation_id = ? ORDER BY step_order ASC", (inv_id,))
    for lg in logs:
        lg["input_summary"] = json.loads(lg["input_json"]) if lg.get("input_json") else {}
        lg["output_summary"] = json.loads(lg["output_json"]) if lg.get("output_json") else {}
    inv["report"] = json.loads(inv["report_json"]) if inv.get("report_json") else {}
    inv["evidence_cards"] = json.loads(inv["evidence_json"]) if inv.get("evidence_json") else []
    inv["auto_blocked"] = bool(inv["auto_blocked"])
    return {"investigation": inv, "trace": logs}


@router.post("/investigations/{inv_id}/review")
def review_investigation(
    inv_id: int,
    payload: HumanReviewRequest,
    user: dict[str, Any] = Depends(require_roles("admin", "analyst")),
) -> dict[str, Any]:
    inv = fetch_one("SELECT * FROM investigations WHERE id = ?", (inv_id,))
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found.")
    if inv["workflow_status"] != "awaiting_review":
        raise HTTPException(status_code=409, detail=f"Investigation is already in status '{inv['workflow_status']}'.")
    status_map = {
        "approved_recommendation": "approved",
        "escalated": "escalated",
        "overridden_dismissed": "dismissed",
    }
    new_status = status_map[payload.decision]
    execute(
        """
        UPDATE investigations
        SET workflow_status = ?, human_decision = ?, human_notes = ?,
            reviewed_by = ?, reviewed_at = datetime('now'), auto_blocked = 0
        WHERE id = ?
        """,
        (new_status, payload.decision, payload.notes, user["id"], inv_id),
    )
    execute(
        "INSERT INTO audit_logs (user_id, action, resource_type, resource_id, metadata_json) VALUES (?, 'hitl_review', 'investigation', ?, ?)",
        (user["id"], str(inv_id), json.dumps({"decision": payload.decision, "new_status": new_status})),
    )
    return {"id": inv_id, "workflow_status": new_status, "human_decision": payload.decision, "auto_blocked": False}


@router.get("/investigations/{inv_id}/report.pdf")
def download_investigation_pdf(inv_id: int, user: dict[str, Any] = Depends(get_current_user)) -> Response:
    inv = fetch_one("SELECT * FROM investigations WHERE id = ?", (inv_id,))
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found.")
    logs = fetch_all("SELECT * FROM agent_execution_logs WHERE investigation_id = ? ORDER BY step_order ASC", (inv_id,))
    pdf_bytes = build_investigation_pdf(inv, logs)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={inv['case_ref']}_report.pdf"},
    )
