"""Restricted read-only SQL tool for the LangGraph Transaction Agent.

Defense-in-depth security:
1. AST/regex guard allows ONLY a single SELECT statement (no comments, no `;` chaining).
2. Blocks ALL write/DDL/admin keywords (INSERT, UPDATE, DELETE, DROP, ALTER, etc.).
3. Enforces strict table allow-list (`transactions`, `fraud_predictions`, `fraud_alerts`, `complaints`).
   Explicitly blocks `users`, `refresh_tokens`, `password_reset_tokens`, and `audit_logs`.
4. Connects via SQLite read-only URI (`?mode=ro`) in local/standalone mode, or accepts
   a restricted MySQL read-only query executor (`finguard_agent_ro`) in Phase 8.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ml.src.data.config import PROCESSED_DATA_DIR, PROJECT_ROOT

ALLOWED_TABLES = {"transactions", "fraud_predictions", "fraud_alerts", "complaints"}
FORBIDDEN_TABLES = {"users", "refresh_tokens", "password_reset_tokens", "audit_logs", "system_settings"}
MAX_ROW_LIMIT = 50

_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke|replace|exec|execute|attach|detach|pragma|outfile|dumpfile|load_file|union\s+all\s+select)\b",
    re.IGNORECASE,
)
_TABLE_REF_RE = re.compile(r"\b(?:from|join)\s+([`\"']?[a-zA-Z0-9_.]+[`\"']?)", re.IGNORECASE)
_COMMENT_RE = re.compile(r"(--|/\*|\*/)")

DEMO_SQLITE_PATH = PROJECT_ROOT / "data" / "processed" / "finguard_agent_demo.db"


class SQLSecurityError(ValueError):
    """Raised when a query violates the Transaction Agent's read-only SQL policy."""


def validate_readonly_sql(sql: str) -> str:
    """Validate that a SQL query is a single safe SELECT against allow-listed tables."""
    if not sql or not sql.strip():
        raise SQLSecurityError("Empty SQL query is not allowed.")

    cleaned = sql.strip()
    if _COMMENT_RE.search(cleaned):
        raise SQLSecurityError("SQL comments are forbidden.")

    # Reject multi-statement chaining (allow at most one trailing semicolon)
    stripped_no_trailing = cleaned[:-1].strip() if cleaned.endswith(";") else cleaned
    if ";" in stripped_no_trailing:
        raise SQLSecurityError("Multiple SQL statements are forbidden.")

    if not stripped_no_trailing.lower().startswith("select "):
        raise SQLSecurityError("Only SELECT statements are permitted for the Transaction Agent.")

    kw_match = _FORBIDDEN_KEYWORDS.search(stripped_no_trailing)
    if kw_match:
        raise SQLSecurityError(f"Forbidden SQL keyword detected: '{kw_match.group(1)}'.")

    refs = _TABLE_REF_RE.findall(stripped_no_trailing)
    if not refs:
        raise SQLSecurityError("SELECT query must reference an allow-listed table.")

    for raw_ref in refs:
        tbl = raw_ref.strip("`\"'").split(".")[-1].lower()
        if tbl in FORBIDDEN_TABLES:
            raise SQLSecurityError(f"Access to sensitive table '{tbl}' is strictly forbidden.")
        if tbl not in ALLOWED_TABLES:
            raise SQLSecurityError(f"Table '{tbl}' is not in the Transaction Agent allow-list: {sorted(ALLOWED_TABLES)}.")

    return stripped_no_trailing


def ensure_demo_sqlite_db(
    db_path: Path = DEMO_SQLITE_PATH,
    sample_tx_path: Path = PROCESSED_DATA_DIR / "sample_transactions.json",
    sample_cmp_path: Path = PROCESSED_DATA_DIR / "sample_complaints.json",
) -> Path:
    """Create a local SQLite snapshot from Phase 2/4 sample files for standalone SQL tool execution."""
    if db_path.exists():
        return db_path

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_ref TEXT UNIQUE NOT NULL,
                account_id TEXT NOT NULL,
                counterparty_id TEXT,
                transaction_type TEXT NOT NULL,
                amount REAL NOT NULL,
                old_balance_orig REAL,
                new_balance_orig REAL,
                old_balance_dest REAL,
                new_balance_dest REAL,
                step INTEGER,
                ground_truth_fraud INTEGER,
                data_source TEXT
            );
            CREATE TABLE complaints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_ref TEXT UNIQUE NOT NULL,
                transaction_ref TEXT,
                narrative TEXT NOT NULL,
                category TEXT,
                data_source TEXT
            );
            CREATE TABLE fraud_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_ref TEXT,
                fraud_probability REAL,
                risk_tier TEXT
            );
            CREATE TABLE fraud_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_ref TEXT,
                severity TEXT,
                status TEXT
            );
            -- Sensitive table intentionally present to verify security guard blocks it!
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT,
                password_hash TEXT
            );
            INSERT INTO users (email, password_hash) VALUES ('admin@example.local', '$2b$12$never_expose_this');
            """
        )

        if sample_tx_path.exists():
            tx_payload = json.loads(sample_tx_path.read_text(encoding="utf-8"))
            tx_source = tx_payload.get("data_source", "synthetic_demo")
            for idx, r in enumerate(tx_payload.get("records", []), start=1):
                conn.execute(
                    """
                    INSERT INTO transactions
                    (transaction_ref, account_id, counterparty_id, transaction_type, amount,
                     old_balance_orig, new_balance_orig, old_balance_dest, new_balance_dest,
                     step, ground_truth_fraud, data_source)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"TXN-{idx:05d}",
                        str(r.get("nameOrig", f"C{idx}")),
                        str(r.get("nameDest", "")),
                        str(r.get("type", "PAYMENT")),
                        float(r.get("amount", 0.0)),
                        float(r.get("oldbalanceOrg", 0.0)),
                        float(r.get("newbalanceOrig", 0.0)),
                        float(r.get("oldbalanceDest", 0.0)),
                        float(r.get("newbalanceDest", 0.0)),
                        int(r.get("step", 0)),
                        int(r.get("isFraud", 0)),
                        tx_source,
                    ),
                )

        if sample_cmp_path.exists():
            cmp_payload = json.loads(sample_cmp_path.read_text(encoding="utf-8"))
            cmp_source = cmp_payload.get("data_source", "synthetic_demo")
            for r in cmp_payload.get("records", [])[:40]:
                conn.execute(
                    """
                    INSERT INTO complaints (complaint_ref, transaction_ref, narrative, category, data_source)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        str(r.get("complaint_ref")),
                        None,
                        str(r.get("narrative", "")),
                        str(r.get("category", "")),
                        cmp_source,
                    ),
                )

        conn.commit()
    finally:
        conn.close()
    return db_path


class ReadOnlySQLTool:
    """Executes validated, parameterized read-only SQL queries on operational tables."""

    def __init__(
        self,
        sqlite_path: Path | None = None,
        external_executor: Callable[[str, tuple[Any, ...]], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.external_executor = external_executor
        self.sqlite_path = sqlite_path or ensure_demo_sqlite_db()
        self.backend = "mysql_readonly" if external_executor is not None else "sqlite_readonly_demo"

    def execute_query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        safe_sql = validate_readonly_sql(sql)
        if self.external_executor is not None:
            return self.external_executor(safe_sql, params)[:MAX_ROW_LIMIT]

        # Open SQLite explicitly in read-only URI mode (DB engine itself rejects writes!)
        uri = f"file:{self.sqlite_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.execute(safe_sql, params)
            rows = cur.fetchmany(MAX_ROW_LIMIT)
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_account_summary(self, account_id: str) -> dict[str, Any]:
        sql = (
            "SELECT account_id, COUNT(*) AS tx_count, "
            "ROUND(AVG(amount), 2) AS avg_amount, "
            "ROUND(MAX(amount), 2) AS max_amount, "
            "ROUND(SUM(amount), 2) AS total_volume, "
            "SUM(CASE WHEN ground_truth_fraud = 1 THEN 1 ELSE 0 END) AS historical_fraud_flags "
            "FROM transactions WHERE account_id = ? GROUP BY account_id LIMIT 1"
        )
        rows = self.execute_query(sql, (account_id,))
        if rows:
            return rows[0]
        return {
            "account_id": account_id,
            "tx_count": 0,
            "avg_amount": 0.0,
            "max_amount": 0.0,
            "total_volume": 0.0,
            "historical_fraud_flags": 0,
        }

    def get_account_history(self, account_id: str, limit: int = 10) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), MAX_ROW_LIMIT))
        sql = (
            "SELECT transaction_ref, transaction_type, amount, old_balance_orig, "
            "new_balance_orig, step, data_source "
            "FROM transactions WHERE account_id = ? ORDER BY step DESC LIMIT ?"
        )
        return self.execute_query(sql, (account_id, safe_limit))
