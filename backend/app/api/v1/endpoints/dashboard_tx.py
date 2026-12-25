"""Dashboard overview analytics, transactions CRUD/CSV, fraud scoring & live alerts."""

from __future__ import annotations

import csv
import io
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.app.core.cache import cache_get, cache_invalidate_prefix, cache_set
from backend.app.core.security import get_current_user, require_roles
from backend.app.db.database import execute, fetch_all, fetch_one
from backend.app.services.ai_registry import get_fraud_predictor
from backend.app.websockets.manager import ws_manager

router = APIRouter(tags=["Dashboard, Transactions & Fraud"])


class TransactionInput(BaseModel):
    account_id: str = Field(..., min_length=1, max_length=64)
    counterparty_id: str = Field(default="M_MERCHANT", max_length=64)
    type: str = Field(..., pattern="^(PAYMENT|TRANSFER|CASH_OUT|CASH_IN|DEBIT)$")
    amount: float = Field(..., gt=0)
    oldbalanceOrg: float = Field(default=0.0, ge=0)
    newbalanceOrig: float = Field(default=0.0, ge=0)
    oldbalanceDest: float = Field(default=0.0, ge=0)
    newbalanceDest: float = Field(default=0.0, ge=0)
    step: int = Field(default=12, ge=0)
    device_channel: str = Field(default="web", pattern="^(web|mobile|pos|atm|api)$")
    merchant_country: str = Field(default="US", min_length=2, max_length=2)
    persist: bool = True


class BatchPredictRequest(BaseModel):
    transactions: list[TransactionInput] = Field(..., min_length=1, max_length=50)


class AlertStatusUpdate(BaseModel):
    status: str = Field(..., pattern="^(open|acknowledged|investigating|resolved|dismissed)$")


class CsvImportRequest(BaseModel):
    csv_content: str = Field(..., min_length=10)


@router.get("/dashboard/overview")
def dashboard_overview(
    days: int = Query(default=7, ge=1, le=90),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    cache_key = f"dashboard:overview:{days}"
    cached = cache_get(cache_key)
    if cached is not None:
        return cached
    tx_stats = fetch_one(
        """
        SELECT COUNT(*) AS total_tx,
               SUM(CASE WHEN status IN ('flagged','under_review') THEN 1 ELSE 0 END) AS suspicious_tx,
               SUM(CASE WHEN ground_truth_fraud = 1 OR status = 'confirmed_fraud' THEN 1 ELSE 0 END) AS confirmed_fraud,
               ROUND(SUM(amount), 2) AS total_volume
        FROM transactions
        """
    ) or {}
    pred_stats = fetch_one(
        """
        SELECT ROUND(AVG(risk_score), 1) AS avg_risk_score,
               ROUND(AVG(inference_latency_ms), 3) AS avg_latency_ms
        FROM fraud_predictions
        """
    ) or {}
    inv_stats = fetch_one(
        """
        SELECT COUNT(*) AS total_investigations,
               SUM(CASE WHEN workflow_status = 'awaiting_review' THEN 1 ELSE 0 END) AS awaiting_review,
               SUM(CASE WHEN workflow_status IN ('approved','escalated','dismissed') THEN 1 ELSE 0 END) AS reviewed
        FROM investigations
        """
    ) or {}

    risk_dist = fetch_all(
        "SELECT risk_tier, COUNT(*) AS count FROM fraud_predictions GROUP BY risk_tier"
    )
    by_type = fetch_all(
        """
        SELECT t.transaction_type AS type,
               COUNT(*) AS count,
               ROUND(SUM(t.amount), 2) AS volume,
               SUM(CASE WHEN p.risk_tier IN ('high','critical') THEN 1 ELSE 0 END) AS high_risk
        FROM transactions t
        LEFT JOIN fraud_predictions p ON p.id = (
            SELECT MAX(id) FROM fraud_predictions fp WHERE fp.transaction_id = t.id
        )
        GROUP BY t.transaction_type
        ORDER BY count DESC
        """
    )
    trend = fetch_all(
        """
        SELECT substr(t.occurred_at, 1, 10) AS date,
               COUNT(*) AS transactions,
               SUM(CASE WHEN p.risk_tier IN ('high','critical') THEN 1 ELSE 0 END) AS flagged,
               ROUND(AVG(COALESCE(p.risk_score, 0)), 1) AS avg_risk
        FROM transactions t
        LEFT JOIN fraud_predictions p ON p.id = (
            SELECT MAX(id) FROM fraud_predictions fp WHERE fp.transaction_id = t.id
        )
        GROUP BY substr(t.occurred_at, 1, 10)
        ORDER BY date ASC
        """
    )
    recent_tx = fetch_all(
        """
        SELECT t.id, t.transaction_ref, t.account_id, t.transaction_type, t.amount, t.status,
               t.device_channel, t.merchant_country, t.data_source, t.occurred_at,
               p.risk_score, p.risk_tier, p.fraud_probability
        FROM transactions t
        LEFT JOIN fraud_predictions p ON p.id = (
            SELECT MAX(id) FROM fraud_predictions fp WHERE fp.transaction_id = t.id
        )
        ORDER BY t.id DESC LIMIT 10
        """
    )
    live_alerts = fetch_all(
        """
        SELECT a.id, a.severity, a.title, a.summary, a.status, a.created_at,
               t.transaction_ref, t.amount, t.account_id, p.risk_score
        FROM fraud_alerts a
        JOIN transactions t ON t.id = a.transaction_id
        JOIN fraud_predictions p ON p.id = a.prediction_id
        ORDER BY a.id DESC LIMIT 8
        """
    )
    total_tx = int(tx_stats.get("total_tx") or 0)
    suspicious_tx = int(tx_stats.get("suspicious_tx") or 0)
    confirmed_fraud = int(tx_stats.get("confirmed_fraud") or 0)
    detected_rate = round((suspicious_tx / max(total_tx, 1)) * 100, 2)

    result = {
        "data_source_label": "synthetic_demo",
        "window_days": days,
        "kpis": {
            "total_transactions": total_tx,
            "suspicious_transactions": suspicious_tx,
            "confirmed_fraud_cases": confirmed_fraud,
            "fraud_alert_rate_pct": detected_rate,
            "total_volume_usd": float(tx_stats.get("total_volume") or 0.0),
            "avg_risk_score": float(pred_stats.get("avg_risk_score") or 0.0),
            "avg_inference_latency_ms": float(pred_stats.get("avg_latency_ms") or 0.0),
            "total_investigations": int(inv_stats.get("total_investigations") or 0),
            "awaiting_review": int(inv_stats.get("awaiting_review") or 0),
            "reviewed_investigations": int(inv_stats.get("reviewed") or 0),
        },
        "risk_distribution": risk_dist,
        "category_breakdown": by_type,
        "trend": trend,
        "recent_transactions": recent_tx,
        "live_alerts": live_alerts,
    }
    return cache_set(cache_key, result, ttl_seconds=12.0)


@router.get("/transactions")
def list_transactions(
    search: str = Query(default=""),
    tx_type: str = Query(default=""),
    status_filter: str = Query(default="", alias="status"),
    risk_tier: str = Query(default=""),
    sort_by: str = Query(default="id"),
    sort_dir: str = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=15, ge=5, le=100),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    allowed_sort = {"id": "t.id", "amount": "t.amount", "occurred_at": "t.occurred_at", "risk_score": "p.risk_score"}
    order_col = allowed_sort.get(sort_by, "t.id")
    order_dir = "ASC" if sort_dir.lower() == "asc" else "DESC"

    clauses: list[str] = ["1=1"]
    params: list[Any] = []
    if search.strip():
        like = f"%{search.strip()}%"
        clauses.append("(t.transaction_ref LIKE ? OR t.account_id LIKE ? OR t.counterparty_id LIKE ?)")
        params.extend([like, like, like])
    if tx_type.strip():
        clauses.append("t.transaction_type = ?")
        params.append(tx_type.strip().upper())
    if status_filter.strip():
        clauses.append("t.status = ?")
        params.append(status_filter.strip().lower())
    if risk_tier.strip():
        clauses.append("p.risk_tier = ?")
        params.append(risk_tier.strip().lower())

    where_sql = " AND ".join(clauses)
    base_from = """
        FROM transactions t
        LEFT JOIN fraud_predictions p ON p.id = (
            SELECT MAX(id) FROM fraud_predictions fp WHERE fp.transaction_id = t.id
        )
    """
    total_row = fetch_one(f"SELECT COUNT(*) AS cnt {base_from} WHERE {where_sql}", tuple(params))
    total = int(total_row["cnt"]) if total_row else 0
    offset = (page - 1) * page_size

    rows = fetch_all(
        f"""
        SELECT t.*, p.fraud_probability, p.risk_score, p.risk_tier, p.model_name,
               p.explanation_method, p.shap_values_json, p.inference_latency_ms
        {base_from}
        WHERE {where_sql}
        ORDER BY {order_col} {order_dir}
        LIMIT ? OFFSET ?
        """,
        tuple(params + [page_size, offset]),
    )
    for r in rows:
        r["shap_top_drivers"] = json.loads(r["shap_values_json"]) if r.get("shap_values_json") else []
        r.pop("shap_values_json", None)

    return {
        "items": rows,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
    }


@router.get("/transactions/export-csv")
def export_transactions_csv(user: dict[str, Any] = Depends(get_current_user)) -> StreamingResponse:
    rows = fetch_all(
        """
        SELECT t.transaction_ref, t.account_id, t.transaction_type, t.amount, t.status,
               t.device_channel, t.merchant_country, t.data_source, t.occurred_at,
               COALESCE(p.risk_score, 0) AS risk_score, COALESCE(p.risk_tier, 'unscored') AS risk_tier
        FROM transactions t
        LEFT JOIN fraud_predictions p ON p.id = (
            SELECT MAX(id) FROM fraud_predictions fp WHERE fp.transaction_id = t.id
        )
        ORDER BY t.id DESC LIMIT 500
        """
    )
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=[
            "transaction_ref", "account_id", "transaction_type", "amount", "status",
            "device_channel", "merchant_country", "data_source", "occurred_at", "risk_score", "risk_tier",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=finguard_transactions.csv"},
    )


@router.post("/transactions/import-csv")
def import_transactions_csv(
    payload: CsvImportRequest,
    user: dict[str, Any] = Depends(require_roles("admin", "analyst")),
) -> dict[str, Any]:
    reader = csv.DictReader(io.StringIO(payload.csv_content.strip()))
    predictor = get_fraud_predictor()
    imported = 0
    flagged = 0
    for row in list(reader)[:50]:
        rec = {
            "nameOrig": row.get("account_id") or row.get("nameOrig") or f"C_IMP_{imported}",
            "nameDest": row.get("counterparty_id") or row.get("nameDest") or "C_DEST",
            "type": (row.get("type") or row.get("transaction_type") or "TRANSFER").upper(),
            "amount": float(row.get("amount") or 0),
            "oldbalanceOrg": float(row.get("oldbalanceOrg") or 0),
            "newbalanceOrig": float(row.get("newbalanceOrig") or 0),
            "oldbalanceDest": float(row.get("oldbalanceDest") or 0),
            "newbalanceDest": float(row.get("newbalanceDest") or 0),
            "step": int(row.get("step") or 12),
        }
        pred = predictor.predict_single(rec, include_shap=True)
        tx_ref = f"TXN-CSV-{uuid.uuid4().hex[:6].upper()}"
        status = "flagged" if pred["risk_tier"] in ("high", "critical") else ("under_review" if pred["risk_tier"] == "medium" else "cleared")
        if status == "flagged":
            flagged += 1
        tx_id = execute(
            """
            INSERT INTO transactions (
                transaction_ref, account_id, counterparty_id, transaction_type, amount,
                old_balance_orig, new_balance_orig, old_balance_dest, new_balance_dest,
                step, data_source, status, occurred_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'manual_input', ?, ?)
            """,
            (
                tx_ref, rec["nameOrig"], rec["nameDest"], rec["type"], rec["amount"],
                rec["oldbalanceOrg"], rec["newbalanceOrig"], rec["oldbalanceDest"], rec["newbalanceDest"],
                rec["step"], status, datetime.now(timezone.utc).isoformat(),
            ),
        )
        execute(
            """
            INSERT INTO fraud_predictions (
                transaction_id, model_name, explanation_method, fraud_probability,
                risk_score, risk_tier, predicted_label, threshold_used, shap_values_json, inference_latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tx_id, pred["model_name"], pred.get("explanation_method"), pred["fraud_probability"],
                pred["risk_score"], pred["risk_tier"], pred["predicted_label"], pred["threshold_used"],
                json.dumps(pred["shap_top_drivers"]), pred["inference_latency_ms"],
            ),
        )
        imported += 1
    return {"imported_count": imported, "flagged_count": flagged}


@router.get("/transactions/{tx_id}")
def get_transaction(tx_id: int, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    tx = fetch_one("SELECT * FROM transactions WHERE id = ?", (tx_id,))
    if not tx:
        raise HTTPException(status_code=404, detail="Transaction not found.")
    preds = fetch_all("SELECT * FROM fraud_predictions WHERE transaction_id = ? ORDER BY id DESC", (tx_id,))
    for p in preds:
        p["shap_top_drivers"] = json.loads(p["shap_values_json"]) if p.get("shap_values_json") else []
    history = fetch_all(
        "SELECT id, transaction_ref, transaction_type, amount, status, occurred_at FROM transactions WHERE account_id = ? ORDER BY id DESC LIMIT 8",
        (tx["account_id"],),
    )
    invs = fetch_all(
        "SELECT id, case_ref, workflow_status, risk_score, recommendation, created_at FROM investigations WHERE transaction_id = ? ORDER BY id DESC",
        (tx_id,),
    )
    return {"transaction": tx, "predictions": preds, "account_history": history, "investigations": invs}


def _score_and_optionally_persist(tx: TransactionInput, user_id: int) -> dict[str, Any]:
    rec = {
        "nameOrig": tx.account_id,
        "nameDest": tx.counterparty_id,
        "type": tx.type,
        "amount": tx.amount,
        "oldbalanceOrg": tx.oldbalanceOrg,
        "newbalanceOrig": tx.newbalanceOrig,
        "oldbalanceDest": tx.oldbalanceDest,
        "newbalanceDest": tx.newbalanceDest,
        "step": tx.step,
    }
    pred = get_fraud_predictor().predict_single(rec, include_shap=True)
    if not tx.persist:
        return {**pred, "transaction_ref": None}

    tx_ref = f"TXN-LIVE-{uuid.uuid4().hex[:6].upper()}"
    tx_status = "flagged" if pred["risk_tier"] in ("high", "critical") else ("under_review" if pred["risk_tier"] == "medium" else "cleared")
    tx_id = execute(
        """
        INSERT INTO transactions (
            transaction_ref, account_id, counterparty_id, transaction_type, amount,
            old_balance_orig, new_balance_orig, old_balance_dest, new_balance_dest,
            step, device_channel, merchant_country, data_source, status, occurred_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'manual_input', ?, ?)
        """,
        (
            tx_ref, tx.account_id, tx.counterparty_id, tx.type, tx.amount,
            tx.oldbalanceOrg, tx.newbalanceOrig, tx.oldbalanceDest, tx.newbalanceDest,
            tx.step, tx.device_channel, tx.merchant_country.upper(), tx_status,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    pred_id = execute(
        """
        INSERT INTO fraud_predictions (
            transaction_id, model_name, explanation_method, fraud_probability,
            risk_score, risk_tier, predicted_label, threshold_used, shap_values_json, inference_latency_ms
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            tx_id, pred["model_name"], pred.get("explanation_method"), pred["fraud_probability"],
            pred["risk_score"], pred["risk_tier"], pred["predicted_label"], pred["threshold_used"],
            json.dumps(pred["shap_top_drivers"]), pred["inference_latency_ms"],
        ),
    )
    alert_id = None
    if pred["risk_tier"] in ("high", "critical"):
        alert_id = execute(
            """
            INSERT INTO fraud_alerts (transaction_id, prediction_id, severity, title, summary, status, assigned_to)
            VALUES (?, ?, ?, ?, ?, 'open', ?)
            """,
            (
                tx_id, pred_id, pred["risk_tier"],
                f"{pred['risk_tier'].upper()} Risk {tx.type} — ${tx.amount:,.2f}",
                f"Live transaction {tx_ref} scored {pred['risk_score']}/100. Human review required (no auto-block).",
                user_id,
            ),
        )
        execute(
            """
            INSERT INTO notifications (user_id, category, severity, title, message, link_path)
            VALUES (?, 'fraud_alert', 'critical', ?, ?, '/fraud')
            """,
            (user_id, f"Fraud Alert: {tx_ref}", f"Scored {pred['risk_score']}/100 ({pred['risk_tier'].upper()}) for ${tx.amount:,.2f}"),
        )
        ws_manager.broadcast_sync(
            "fraud_alert",
            {
                "alert_id": alert_id,
                "transaction_ref": tx_ref,
                "risk_score": pred["risk_score"],
                "risk_tier": pred["risk_tier"],
                "amount": tx.amount,
                "type": tx.type,
            },
        )
    cache_invalidate_prefix("dashboard:")
    return {**pred, "transaction_id": tx_id, "transaction_ref": tx_ref, "alert_id": alert_id, "auto_blocked": False}


@router.post("/fraud/predict")
def predict_fraud(payload: TransactionInput, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return _score_and_optionally_persist(payload, user["id"])


@router.post("/fraud/predict-batch")
def predict_fraud_batch(payload: BatchPredictRequest, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    results = [_score_and_optionally_persist(tx, user["id"]) for tx in payload.transactions]
    return {"count": len(results), "results": results}


@router.get("/fraud/alerts")
def list_fraud_alerts(status_filter: str = Query(default="", alias="status"), user: dict[str, Any] = Depends(get_current_user)) -> list[dict[str, Any]]:
    if status_filter.strip():
        return fetch_all(
            """
            SELECT a.*, t.transaction_ref, t.account_id, t.transaction_type, t.amount, p.risk_score, p.fraud_probability
            FROM fraud_alerts a
            JOIN transactions t ON t.id = a.transaction_id
            JOIN fraud_predictions p ON p.id = a.prediction_id
            WHERE a.status = ?
            ORDER BY a.id DESC LIMIT 100
            """,
            (status_filter.strip().lower(),),
        )
    return fetch_all(
        """
        SELECT a.*, t.transaction_ref, t.account_id, t.transaction_type, t.amount, p.risk_score, p.fraud_probability
        FROM fraud_alerts a
        JOIN transactions t ON t.id = a.transaction_id
        JOIN fraud_predictions p ON p.id = a.prediction_id
        ORDER BY a.id DESC LIMIT 100
        """
    )


@router.patch("/fraud/alerts/{alert_id}")
def update_alert_status(
    alert_id: int,
    payload: AlertStatusUpdate,
    user: dict[str, Any] = Depends(require_roles("admin", "analyst")),
) -> dict[str, Any]:
    if not fetch_one("SELECT id FROM fraud_alerts WHERE id = ?", (alert_id,)):
        raise HTTPException(status_code=404, detail="Alert not found.")
    resolved = "datetime('now')" if payload.status in ("resolved", "dismissed") else "NULL"
    execute(f"UPDATE fraud_alerts SET status = ?, resolved_at = {resolved} WHERE id = ?", (payload.status, alert_id))
    return fetch_one("SELECT * FROM fraud_alerts WHERE id = ?", (alert_id,))  # type: ignore[return-value]
