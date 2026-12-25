"""Health, Model Evaluation, Notifications, Settings & Admin User Management endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.app.core.cache import cache_get, cache_invalidate_prefix, cache_set
from backend.app.core.config import settings
from backend.app.core.security import get_current_user, require_roles
from backend.app.db.database import execute, fetch_all, fetch_one
from backend.app.services.ai_registry import get_complaint_classifier, get_fraud_predictor, get_rag_assistant
from ml.src.evaluation.tracker import load_experiment_history

router = APIRouter(tags=["Health, Evaluation, Notifications & Settings"])


class SettingUpdateRequest(BaseModel):
    value: dict[str, Any]


class RoleUpdateRequest(BaseModel):
    role: str = Field(..., pattern="^(admin|analyst|viewer)$")


def _load_report(filename: str) -> dict[str, Any]:
    path: Path = settings.reports_dir / filename
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "healthy",
        "service": settings.app_name,
        "env": settings.app_env,
        "db_backend": "sqlite_wal_dev (MySQL 8.0 schema ready in database/schema.sql)",
        "fraud_model": get_fraud_predictor().model_name,
        "complaint_model": get_complaint_classifier().model_name,
        "rag_embedding_backend": get_rag_assistant().store.embedding_backend,
        "rag_index_backend": get_rag_assistant().store.index_backend,
    }


@router.get("/evaluation/summary")
def evaluation_summary(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    cached = cache_get("eval:summary")
    if cached is not None:
        return cached
    data = {
        "summary": _load_report("ai_evaluation_summary.json"),
        "fraud_curves": _load_report("fraud_model_comparison.json"),
        "complaint_details": _load_report("complaint_model_comparison.json"),
        "rag_benchmark": _load_report("rag_retrieval_benchmark.json"),
        "experiments": load_experiment_history(limit=30),
    }
    return cache_set("eval:summary", data, ttl_seconds=300.0)


@router.get("/notifications")
def list_notifications(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    items = fetch_all(
        "SELECT * FROM notifications WHERE user_id = ? ORDER BY id DESC LIMIT 40",
        (user["id"],),
    )
    unread = sum(1 for i in items if not i["is_read"])
    return {"unread_count": unread, "items": items}


@router.patch("/notifications/{notif_id}/read")
def mark_notification_read(notif_id: int, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, str]:
    execute("UPDATE notifications SET is_read = 1 WHERE id = ? AND user_id = ?", (notif_id, user["id"]))
    return {"message": "Marked as read."}


@router.post("/notifications/read-all")
def mark_all_notifications_read(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, str]:
    execute("UPDATE notifications SET is_read = 1 WHERE user_id = ?", (user["id"],))
    return {"message": "All notifications marked as read."}


@router.get("/settings")
def list_settings(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    rows = fetch_all("SELECT * FROM system_settings")
    return {
        r["setting_key"]: {
            "value": json.loads(r["setting_value_json"]),
            "description": r["description"],
            "updated_at": r["updated_at"],
        }
        for r in rows
    }


@router.patch("/settings/{key}")
def update_setting(
    key: str,
    payload: SettingUpdateRequest,
    user: dict[str, Any] = Depends(require_roles("admin")),
) -> dict[str, Any]:
    execute(
        "INSERT OR REPLACE INTO system_settings (setting_key, setting_value_json, updated_at) VALUES (?, ?, datetime('now'))",
        (key, json.dumps(payload.value)),
    )
    execute(
        "INSERT INTO audit_logs (user_id, action, resource_type, resource_id, metadata_json) VALUES (?, 'update_setting', 'system_settings', ?, ?)",
        (user["id"], key, json.dumps(payload.value)),
    )
    return {"setting_key": key, "value": payload.value}


@router.get("/users")
def list_users(user: dict[str, Any] = Depends(require_roles("admin"))) -> list[dict[str, Any]]:
    return fetch_all(
        "SELECT id, email, full_name, role, is_active, theme_preference, last_login_at, created_at FROM users ORDER BY id ASC"
    )


@router.patch("/users/{target_id}/role")
def update_user_role(
    target_id: int,
    payload: RoleUpdateRequest,
    user: dict[str, Any] = Depends(require_roles("admin")),
) -> dict[str, Any]:
    if not fetch_one("SELECT id FROM users WHERE id = ?", (target_id,)):
        raise HTTPException(status_code=404, detail="User not found.")
    execute("UPDATE users SET role = ?, updated_at = datetime('now') WHERE id = ?", (payload.role, target_id))
    cache_invalidate_prefix(f"user:{target_id}")
    return fetch_one("SELECT id, email, full_name, role FROM users WHERE id = ?", (target_id,))  # type: ignore[return-value]
