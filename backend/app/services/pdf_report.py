"""PDF Investigation Report generator using ReportLab."""

from __future__ import annotations

import io
import json
from typing import Any

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def build_investigation_pdf(inv: dict[str, Any], logs: list[dict[str, Any]]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, title=f"FinGuard AI Report {inv['case_ref']}")
    styles = getSampleStyleSheet()
    story = [
        Paragraph(f"FinGuard AI — Investigation Report: {inv['case_ref']}", styles["Title"]),
        Spacer(1, 8),
        Paragraph(
            "<b>Safety Notice:</b> Decision-support report only. FinGuard AI did NOT automatically "
            "block any payment or execute any irreversible financial action.",
            styles["Italic"],
        ),
        Spacer(1, 12),
        Paragraph("Case Summary", styles["Heading2"]),
        Paragraph(f"Workflow Status: <b>{inv.get('workflow_status')}</b>", styles["Normal"]),
        Paragraph(f"Risk Score / Tier: <b>{inv.get('risk_score')}/100 ({str(inv.get('risk_tier')).upper()})</b>", styles["Normal"]),
        Paragraph(f"Fraud Probability: <b>{inv.get('fraud_probability')}</b>", styles["Normal"]),
        Paragraph(f"Recommended Action: <b>{inv.get('recommendation')}</b>", styles["Normal"]),
        Paragraph(f"Complaint Category: <b>{inv.get('complaint_category') or 'None attached'}</b>", styles["Normal"]),
        Paragraph(f"Human Decision: <b>{inv.get('human_decision') or 'Pending Review'}</b>", styles["Normal"]),
        Spacer(1, 10),
    ]

    if inv.get("human_notes"):
        story.append(Paragraph(f"Analyst Notes: {inv['human_notes']}", styles["Normal"]))
        story.append(Spacer(1, 10))

    story.append(Paragraph("Agent Execution Trace", styles["Heading2"]))
    for lg in logs:
        story.append(
            Paragraph(
                f"#{lg['step_order']} <b>{lg['agent_name']}</b> ({lg.get('tool_name')}) — "
                f"{lg['status']} in {lg.get('duration_ms', 0):.2f} ms",
                styles["Normal"],
            )
        )
    story.append(Spacer(1, 12))

    evidence = json.loads(inv["evidence_json"]) if isinstance(inv.get("evidence_json"), str) else (inv.get("evidence_json") or [])
    if evidence:
        story.append(Paragraph("Evidence Cards", styles["Heading2"]))
        for ev in evidence:
            story.append(Paragraph(f"• <b>{ev.get('title', ev.get('type'))}</b>", styles["Normal"]))

    doc.build(story)
    return buf.getvalue()
