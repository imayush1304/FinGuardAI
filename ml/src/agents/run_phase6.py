"""CLI demo for Phase 6: Run high-risk + low-risk multi-agent investigations."""

from __future__ import annotations

import json

from ml.src.data.config import PROCESSED_DATA_DIR, REPORTS_DIR

from .workflow import InvestigationOrchestrator


def main() -> None:
    sample_txs = json.loads((PROCESSED_DATA_DIR / "sample_transactions.json").read_text(encoding="utf-8"))["records"]
    fraud_tx = next(r for r in sample_txs if int(r.get("isFraud", 0)) == 1)
    legit_tx = next(r for r in sample_txs if int(r.get("isFraud", 0)) == 0)

    orch = InvestigationOrchestrator()
    print(f"Native LangGraph installed: {orch.has_native_langgraph()} (using compatible typed StateGraph orchestrator)")

    # Case A: High-risk fraud + complaint
    case_a = orch.run(
        fraud_tx,
        complaint_text="Someone drained my account with an unauthorized transfer immediately after a phishing text.",
        case_ref="INV-DEMO-001",
    )
    print(f"\n[Case A] status={case_a['workflow_status']} | risk={case_a['fraud_result']['risk_score']}/100 ({case_a['fraud_result']['risk_tier']}) | rec={case_a['recommendation']} | auto_blocked={case_a['auto_blocked']} | latency={case_a['total_latency_ms']}ms")
    for ev in case_a["trace"]:
        print(f"   #{ev['step_order']} {ev['agent_name']:20s} -> {ev['status']:9s} ({ev['duration_ms']:.2f}ms)")

    # Case B: Low-risk legit transaction with NO complaint (proves conditional skip!)
    case_b = orch.run(legit_tx, complaint_text=None, case_ref="INV-DEMO-002")
    print(f"\n[Case B] status={case_b['workflow_status']} | risk={case_b['fraud_result']['risk_score']}/100 ({case_b['fraud_result']['risk_tier']}) | rec={case_b['recommendation']} | complaint_step={[e['status'] for e in case_b['trace'] if e['agent_name']=='complaint_agent']}")

    # Save Case A report
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "sample_investigation_report.md").write_text(case_a["report_markdown"], encoding="utf-8")
    (REPORTS_DIR / "sample_investigation_report.json").write_text(
        json.dumps(
            {
                "case_a": {k: v for k, v in case_a.items() if k not in {"policy_result"}},
                "case_b_summary": case_b["report_json"],
                "case_b_trace": case_b["trace"],
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print("\nSaved sample investigation reports to reports/sample_investigation_report.{md,json}")


if __name__ == "__main__":
    main()
