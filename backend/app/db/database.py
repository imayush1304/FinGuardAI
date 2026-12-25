"""Database layer (SQLite WAL dev store mirroring MySQL 8.0 database/schema.sql).

Automatically initializes all 16 relational tables and seeds real outputs from Phases 2–7
on first boot so every dashboard chart, table, and alert reflects actual persisted records.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.core.security import hash_password

_LOCK = threading.RLock()
_CONN: sqlite3.Connection | None = None
_PRAGMAS_INITIALIZED = False


def get_connection() -> sqlite3.Connection:
    """Return a fast, thread-safe pooled SQLite WAL connection.

    Sets `journal_mode=WAL` strictly ONCE to avoid intermittent write-lock
    errors (`sqlite3.OperationalError: database is locked`) under concurrent API traffic.
    """
    global _CONN, _PRAGMAS_INITIALIZED
    with _LOCK:
        if _CONN is None:
            settings.app_sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(settings.app_sqlite_path),
                timeout=30.0,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 30000;")
            conn.execute("PRAGMA foreign_keys = ON;")
            if not _PRAGMAS_INITIALIZED:
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA synchronous = NORMAL;")
                conn.execute("PRAGMA cache_size = -16000;")  # ~16 MB RAM cache
                conn.execute("PRAGMA temp_store = MEMORY;")
                _PRAGMAS_INITIALIZED = True
            _CONN = conn
        return _CONN


def _run_with_lock_retry(fn, retries: int = 4):
    for attempt in range(retries):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if ("locked" in msg or "busy" in msg) and attempt < retries - 1:
                time.sleep(0.05 * (2 ** attempt))
                continue
            raise


def execute(sql: str, params: tuple[Any, ...] = ()) -> int:
    def _work() -> int:
        with _LOCK:
            conn = get_connection()
            cur = conn.execute(sql, params)
            conn.commit()
            return int(cur.lastrowid or 0)

    return _run_with_lock_retry(_work)


def execute_many(sql: str, rows: list[tuple[Any, ...]]) -> None:
    def _work() -> None:
        with _LOCK:
            conn = get_connection()
            conn.executemany(sql, rows)
            conn.commit()

    _run_with_lock_retry(_work)


def fetch_all(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    def _work() -> list[dict[str, Any]]:
        with _LOCK:
            conn = get_connection()
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    return _run_with_lock_retry(_work)


def fetch_one(sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
    def _work() -> dict[str, Any] | None:
        with _LOCK:
            conn = get_connection()
            row = conn.execute(sql, params).fetchone()
            return dict(row) if row else None

    return _run_with_lock_retry(_work)


def init_db_schema() -> None:
    with _LOCK:
        conn = get_connection()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'analyst',
                is_active INTEGER NOT NULL DEFAULT 1,
                avatar_url TEXT,
                theme_preference TEXT NOT NULL DEFAULT 'dark',
                last_login_at TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS refresh_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                token_hash TEXT NOT NULL UNIQUE,
                expires_at TEXT NOT NULL,
                revoked_at TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS password_reset_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                token_hash TEXT NOT NULL UNIQUE,
                expires_at TEXT NOT NULL,
                used_at TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_ref TEXT NOT NULL UNIQUE,
                account_id TEXT NOT NULL,
                counterparty_id TEXT,
                transaction_type TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'transfer',
                amount REAL NOT NULL,
                currency TEXT NOT NULL DEFAULT 'USD',
                old_balance_orig REAL DEFAULT 0,
                new_balance_orig REAL DEFAULT 0,
                old_balance_dest REAL DEFAULT 0,
                new_balance_dest REAL DEFAULT 0,
                step INTEGER DEFAULT 1,
                device_channel TEXT NOT NULL DEFAULT 'web',
                merchant_country TEXT NOT NULL DEFAULT 'US',
                ground_truth_fraud INTEGER,
                data_source TEXT NOT NULL DEFAULT 'synthetic_demo',
                status TEXT NOT NULL DEFAULT 'cleared',
                occurred_at TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_tx_status ON transactions(status);
            CREATE INDEX IF NOT EXISTS idx_tx_type ON transactions(transaction_type);
            CREATE INDEX IF NOT EXISTS idx_tx_account ON transactions(account_id);

            CREATE TABLE IF NOT EXISTS fraud_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id INTEGER NOT NULL REFERENCES transactions(id) ON DELETE CASCADE,
                model_name TEXT NOT NULL,
                explanation_method TEXT,
                fraud_probability REAL NOT NULL,
                risk_score INTEGER NOT NULL,
                risk_tier TEXT NOT NULL,
                predicted_label INTEGER NOT NULL,
                threshold_used REAL NOT NULL,
                shap_values_json TEXT,
                inference_latency_ms REAL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_pred_tx ON fraud_predictions(transaction_id);
            CREATE INDEX IF NOT EXISTS idx_pred_tier ON fraud_predictions(risk_tier);

            CREATE TABLE IF NOT EXISTS fraud_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id INTEGER NOT NULL REFERENCES transactions(id) ON DELETE CASCADE,
                prediction_id INTEGER NOT NULL REFERENCES fraud_predictions(id) ON DELETE CASCADE,
                severity TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT,
                status TEXT NOT NULL DEFAULT 'open',
                assigned_to INTEGER REFERENCES users(id) ON DELETE SET NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                resolved_at TEXT
            );

            CREATE TABLE IF NOT EXISTS complaints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_ref TEXT NOT NULL UNIQUE,
                transaction_id INTEGER REFERENCES transactions(id) ON DELETE SET NULL,
                submitted_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
                narrative TEXT NOT NULL,
                predicted_category TEXT,
                display_name TEXT,
                confidence_score REAL,
                needs_manual_triage INTEGER DEFAULT 0,
                class_probabilities_json TEXT,
                model_name TEXT,
                data_source TEXT NOT NULL DEFAULT 'manual_input',
                investigation_status TEXT NOT NULL DEFAULT 'unassigned',
                inference_latency_ms REAL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                doc_type TEXT NOT NULL DEFAULT 'policy',
                source_org TEXT,
                effective_year INTEGER,
                file_size_bytes INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'indexed',
                uploaded_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS chat_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL DEFAULT 'New Policy Chat',
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                citations_json TEXT,
                llm_provider TEXT,
                prompt_tokens INTEGER DEFAULT 0,
                completion_tokens INTEGER DEFAULT 0,
                estimated_cost_usd REAL DEFAULT 0,
                latency_ms REAL DEFAULT 0,
                feedback TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS investigations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_ref TEXT NOT NULL UNIQUE,
                transaction_id INTEGER REFERENCES transactions(id) ON DELETE SET NULL,
                complaint_id INTEGER REFERENCES complaints(id) ON DELETE SET NULL,
                triggered_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
                workflow_status TEXT NOT NULL DEFAULT 'queued',
                fraud_probability REAL,
                risk_score INTEGER,
                risk_tier TEXT,
                complaint_category TEXT,
                recommendation TEXT,
                report_markdown TEXT,
                report_json TEXT,
                evidence_json TEXT,
                auto_blocked INTEGER NOT NULL DEFAULT 0,
                human_decision TEXT,
                human_notes TEXT,
                reviewed_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
                reviewed_at TEXT,
                total_latency_ms REAL,
                total_tokens INTEGER DEFAULT 0,
                estimated_cost_usd REAL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS agent_execution_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                investigation_id INTEGER NOT NULL REFERENCES investigations(id) ON DELETE CASCADE,
                step_order INTEGER NOT NULL,
                agent_name TEXT NOT NULL,
                tool_name TEXT,
                status TEXT NOT NULL,
                duration_ms REAL,
                token_count INTEGER DEFAULT 0,
                input_json TEXT,
                output_json TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                category TEXT NOT NULL,
                severity TEXT NOT NULL DEFAULT 'info',
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                link_path TEXT,
                is_read INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS system_settings (
                setting_key TEXT PRIMARY KEY,
                setting_value_json TEXT NOT NULL,
                description TEXT,
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
                action TEXT NOT NULL,
                resource_type TEXT NOT NULL,
                resource_id TEXT,
                metadata_json TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """
        )
        conn.commit()


def seed_demo_data_if_empty() -> None:
    """Seed users, settings, real Phase 2/3/4/5/6 artifacts into empty database."""
    init_db_schema()

    # 1. Seed Settings
    execute(
        "INSERT OR IGNORE INTO system_settings (setting_key, setting_value_json, description) VALUES (?, ?, ?)",
        ("risk_thresholds", json.dumps({"medium": 0.35, "high": 0.70, "critical": 0.88}), "Risk score tier thresholds"),
    )
    execute(
        "INSERT OR IGNORE INTO system_settings (setting_key, setting_value_json, description) VALUES (?, ?, ?)",
        ("active_rag_config", json.dumps({"chunk_strategy": "markdown_section", "chunk_size": 600, "top_k": 4}), "RAG retrieval defaults"),
    )

    # 2. Seed RBAC Users
    existing_users = fetch_one("SELECT COUNT(*) AS cnt FROM users")
    if existing_users and existing_users["cnt"] == 0:
        demo_users = [
            ("admin@finguard.ai", "Aarav Mehta (Admin)", hash_password("Admin@1234"), "admin"),
            ("analyst@finguard.ai", "Priya Sharma (Analyst)", hash_password("Analyst@1234"), "analyst"),
            ("viewer@finguard.ai", "Rohan Nair (Viewer)", hash_password("Viewer@1234"), "viewer"),
        ]
        execute_many(
            "INSERT INTO users (email, full_name, password_hash, role) VALUES (?, ?, ?, ?)",
            demo_users,
        )

    admin_row = fetch_one("SELECT id FROM users WHERE email = 'admin@finguard.ai'")
    analyst_row = fetch_one("SELECT id FROM users WHERE email = 'analyst@finguard.ai'")
    admin_id = admin_row["id"] if admin_row else 1
    analyst_id = analyst_row["id"] if analyst_row else admin_id

    # 3. Seed Transactions + Real Model Predictions + Alerts
    existing_tx = fetch_one("SELECT COUNT(*) AS cnt FROM transactions")
    tx_sample_file = PROJECT_ROOT / "data" / "processed" / "sample_transactions.json"
    if existing_tx and existing_tx["cnt"] == 0 and tx_sample_file.exists():
        payload = json.loads(tx_sample_file.read_text(encoding="utf-8"))
        records = payload.get("records", [])[:120]
        source_tag = payload.get("data_source", "synthetic_demo")

        from ml.src.fraud.explainer import FraudPredictor

        predictor = FraudPredictor()
        preds = predictor.predict_batch(records, include_shap=True)
        now = datetime.now(timezone.utc)
        channels = ["mobile", "web", "pos", "atm", "api"]
        countries = ["US", "US", "US", "GB", "SG", "IN", "DE"]
        cat_map = {
            "TRANSFER": "p2p_transfer",
            "CASH_OUT": "withdrawal",
            "PAYMENT": "merchant_purchase",
            "CASH_IN": "deposit",
            "DEBIT": "card_debit",
        }

        for idx, (rec, pred) in enumerate(zip(records, preds), start=1):
            tx_ref = f"TXN-{10000 + idx}"
            tx_type = str(rec.get("type", "PAYMENT"))
            occurred = (now - timedelta(hours=(idx % 72), minutes=(idx * 7) % 60)).isoformat()
            status = "cleared"
            if pred["risk_tier"] in ("high", "critical"):
                status = "flagged"
            elif pred["risk_tier"] == "medium":
                status = "under_review"

            tx_id = execute(
                """
                INSERT INTO transactions (
                    transaction_ref, account_id, counterparty_id, transaction_type, category,
                    amount, old_balance_orig, new_balance_orig, old_balance_dest, new_balance_dest,
                    step, device_channel, merchant_country, ground_truth_fraud, data_source, status, occurred_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tx_ref,
                    str(rec.get("nameOrig", f"C{idx}")),
                    str(rec.get("nameDest", "")),
                    tx_type,
                    cat_map.get(tx_type, "general"),
                    float(rec.get("amount", 0.0)),
                    float(rec.get("oldbalanceOrg", 0.0)),
                    float(rec.get("newbalanceOrig", 0.0)),
                    float(rec.get("oldbalanceDest", 0.0)),
                    float(rec.get("newbalanceDest", 0.0)),
                    int(rec.get("step", idx)),
                    channels[idx % len(channels)],
                    countries[idx % len(countries)],
                    int(rec.get("isFraud", 0)),
                    source_tag,
                    status,
                    occurred,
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
                    tx_id,
                    pred["model_name"],
                    pred.get("explanation_method"),
                    pred["fraud_probability"],
                    pred["risk_score"],
                    pred["risk_tier"],
                    pred["predicted_label"],
                    pred["threshold_used"],
                    json.dumps(pred["shap_top_drivers"]),
                    pred["inference_latency_ms"],
                ),
            )
            if pred["risk_tier"] in ("high", "critical") and idx <= 18:
                execute(
                    """
                    INSERT INTO fraud_alerts (transaction_id, prediction_id, severity, title, summary, status, assigned_to)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tx_id,
                        pred_id,
                        pred["risk_tier"],
                        f"{pred['risk_tier'].upper()} Risk {tx_type} — ${float(rec.get('amount', 0)):,.2f}",
                        f"Transaction {tx_ref} scored {pred['risk_score']}/100 by {pred['model_name']}. Human review required.",
                        "open",
                        analyst_id,
                    ),
                )

        # Seed initial notification for analyst/admin
        for uid in (admin_id, analyst_id):
            execute(
                """
                INSERT INTO notifications (user_id, category, severity, title, message, link_path)
                VALUES (?, 'fraud_alert', 'critical', 'High-Risk Alerts Ready for Review',
                        'Multiple seeded synthetic_demo transactions crossed the high/critical threshold and await human review.', '/fraud')
                """,
                (uid,),
            )

    # 4. Seed Complaints classified by real Phase 4 ComplaintClassifier
    existing_cmp = fetch_one("SELECT COUNT(*) AS cnt FROM complaints")
    cmp_sample_file = PROJECT_ROOT / "data" / "processed" / "sample_complaints.json"
    if existing_cmp and existing_cmp["cnt"] == 0 and cmp_sample_file.exists():
        payload = json.loads(cmp_sample_file.read_text(encoding="utf-8"))
        records = payload.get("records", [])[:30]
        source_tag = payload.get("data_source", "synthetic_demo")

        from ml.src.nlp.classifier import ComplaintClassifier

        clf = ComplaintClassifier()
        preds = clf.classify_batch([r["narrative"] for r in records])
        for rec, pred in zip(records, preds):
            execute(
                """
                INSERT INTO complaints (
                    complaint_ref, submitted_by, narrative, predicted_category, display_name,
                    confidence_score, needs_manual_triage, class_probabilities_json,
                    model_name, data_source, investigation_status, inference_latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(rec["complaint_ref"]),
                    analyst_id,
                    str(rec["narrative"]),
                    pred["predicted_category"],
                    pred["display_name"],
                    pred["confidence_score"],
                    int(pred["needs_manual_triage"]),
                    json.dumps(pred["class_probabilities"]),
                    pred["model_name"],
                    source_tag,
                    "unassigned",
                    pred["inference_latency_ms"],
                ),
            )

    # 5. Seed Policy Documents metadata from Phase 5 vector store
    existing_docs = fetch_one("SELECT COUNT(*) AS cnt FROM documents")
    if existing_docs and existing_docs["cnt"] == 0:
        from ml.src.rag.loader import POLICY_DIR, load_policy_directory

        for p in sorted(POLICY_DIR.glob("*.md")):
            docs = load_policy_directory(POLICY_DIR)
            for d in [x for x in docs if x.source_filename == p.name]:
                execute(
                    """
                    INSERT OR IGNORE INTO documents (
                        doc_id, title, original_filename, storage_path, doc_type, source_org,
                        effective_year, file_size_bytes, chunk_count, status, uploaded_by
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'indexed', ?)
                    """,
                    (
                        d.doc_id,
                        d.title,
                        d.source_filename,
                        str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                        str(d.metadata.get("doc_type", "policy")),
                        str(d.metadata.get("source_org", "FinGuard Reference")),
                        d.metadata.get("effective_year"),
                        int(d.metadata.get("file_size_bytes", 0)),
                        5,
                        admin_id,
                    ),
                )

    # 6. Seed 1 real completed investigation from Phase 6 report
    existing_inv = fetch_one("SELECT COUNT(*) AS cnt FROM investigations")
    inv_report = PROJECT_ROOT / "reports" / "sample_investigation_report.json"
    if existing_inv and existing_inv["cnt"] == 0 and inv_report.exists():
        rep = json.loads(inv_report.read_text(encoding="utf-8"))
        ca = rep.get("case_a", {})
        tx_row = fetch_one("SELECT id FROM transactions ORDER BY id ASC LIMIT 1")
        inv_id = execute(
            """
            INSERT OR IGNORE INTO investigations (
                case_ref, transaction_id, triggered_by, workflow_status, fraud_probability,
                risk_score, risk_tier, complaint_category, recommendation, report_markdown,
                report_json, evidence_json, auto_blocked, total_latency_ms, total_tokens, estimated_cost_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
            """,
            (
                ca.get("case_ref", "INV-DEMO-001"),
                tx_row["id"] if tx_row else None,
                analyst_id,
                ca.get("workflow_status", "awaiting_review"),
                ca.get("fraud_result", {}).get("fraud_probability"),
                ca.get("fraud_result", {}).get("risk_score"),
                ca.get("fraud_result", {}).get("risk_tier"),
                (ca.get("complaint_result") or {}).get("predicted_category"),
                ca.get("recommendation"),
                ca.get("report_markdown"),
                json.dumps(ca.get("report_json", {})),
                json.dumps(ca.get("evidence_cards", [])),
                ca.get("total_latency_ms", 0.0),
                ca.get("total_tokens", 0),
                ca.get("estimated_cost_usd", 0.0),
            ),
        )
        if inv_id:
            for ev in ca.get("trace", []):
                execute(
                    """
                    INSERT INTO agent_execution_logs (
                        investigation_id, step_order, agent_name, tool_name, status,
                        duration_ms, token_count, input_json, output_json, error_message
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        inv_id,
                        ev["step_order"],
                        ev["agent_name"],
                        ev.get("tool_name"),
                        ev["status"],
                        ev.get("duration_ms", 0.0),
                        ev.get("token_count", 0),
                        json.dumps(ev.get("input_summary", {})),
                        json.dumps(ev.get("output_summary", {})),
                        ev.get("error_message"),
                    ),
                )
