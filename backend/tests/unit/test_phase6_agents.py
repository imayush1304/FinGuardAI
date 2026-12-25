"""Unit tests for Phase 6 Multi-Agent Investigation System & Restricted Read-Only SQL Tool."""

from __future__ import annotations

import json
import unittest

from ml.src.agents.sql_tool import ReadOnlySQLTool, SQLSecurityError, validate_readonly_sql
from ml.src.agents.workflow import InvestigationOrchestrator
from ml.src.data.config import PROCESSED_DATA_DIR


class TestPhase6Agents(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.samples = json.loads((PROCESSED_DATA_DIR / "sample_transactions.json").read_text(encoding="utf-8"))["records"]
        cls.fraud_tx = next(r for r in cls.samples if int(r.get("isFraud", 0)) == 1)
        cls.legit_tx = next(r for r in cls.samples if int(r.get("isFraud", 0)) == 0)
        cls.sql_tool = ReadOnlySQLTool()
        cls.orch = InvestigationOrchestrator(sql_tool=cls.sql_tool)

    def test_sql_guard_blocks_mutations_and_sensitive_tables(self) -> None:
        bad_queries = [
            "DROP TABLE transactions",
            "DELETE FROM transactions WHERE id = 1",
            "UPDATE transactions SET amount = 0",
            "SELECT * FROM users",
            "SELECT * FROM transactions; DROP TABLE users;",
            "SELECT * FROM transactions -- comment bypass",
            "SELECT * FROM refresh_tokens LIMIT 5",
        ]
        for q in bad_queries:
            with self.assertRaises(SQLSecurityError, msg=f"Should block: {q}"):
                validate_readonly_sql(q)

    def test_sql_tool_executes_safe_select(self) -> None:
        rows = self.sql_tool.execute_query("SELECT transaction_ref, amount FROM transactions LIMIT 3")
        self.assertEqual(len(rows), 3)
        self.assertIn("amount", rows[0])

    def test_full_investigation_with_complaint_and_hitl(self) -> None:
        events = []
        state = self.orch.run(
            self.fraud_tx,
            complaint_text="Unauthorized transfer drained my account after a phishing scam.",
            case_ref="INV-TEST-001",
            on_event=events.append,
        )
        self.assertEqual(state["workflow_status"], "awaiting_review")
        self.assertFalse(state["auto_blocked"])
        self.assertEqual(len(events), 5)
        self.assertEqual([e["status"] for e in events], ["completed"] * 5)
        self.assertIsNotNone(state["complaint_result"])
        self.assertGreater(len(state["evidence_cards"]), 2)
        self.assertIn("No" if "not" not in state["report_markdown"] else "not", state["report_markdown"])

        reviewed = self.orch.submit_human_decision(
            state,
            "escalated",
            reviewer_id="analyst_01",
            notes="Verified account drain pattern; escalating to compliance.",
        )
        self.assertEqual(reviewed["workflow_status"], "escalated")
        self.assertFalse(reviewed["auto_blocked"])

        with self.assertRaises(ValueError):
            self.orch.submit_human_decision(reviewed, "approved_recommendation", reviewer_id="analyst_02")

    def test_conditional_routing_skips_complaint_agent(self) -> None:
        state = self.orch.run(self.legit_tx, complaint_text=None, case_ref="INV-TEST-002")
        self.assertEqual(state["workflow_status"], "awaiting_review")
        self.assertIsNone(state["complaint_result"])
        cmp_ev = next(e for e in state["trace"] if e["agent_name"] == "complaint_agent")
        self.assertEqual(cmp_ev["status"], "skipped")

    def test_retry_mechanism_recovers_transient_error(self) -> None:
        attempts = {"count": 0}
        orig_summary = self.sql_tool.get_account_summary

        def flaky_summary(account_id: str) -> dict:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("Transient DB timeout")
            return orig_summary(account_id)

        class FlakySQLTool(ReadOnlySQLTool):
            def get_account_summary(self, account_id: str) -> dict:
                return flaky_summary(account_id)

        flaky_orch = InvestigationOrchestrator(sql_tool=FlakySQLTool(sqlite_path=self.sql_tool.sqlite_path), max_retries=2)
        state = flaky_orch.run(self.legit_tx, complaint_text=None, case_ref="INV-RETRY-001")
        self.assertEqual(state["workflow_status"], "awaiting_review")
        statuses = [e["status"] for e in state["trace"] if e["agent_name"] == "transaction_agent"]
        self.assertEqual(statuses, ["retried", "completed"])


if __name__ == "__main__":
    unittest.main()
