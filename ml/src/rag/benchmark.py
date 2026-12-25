"""Real RAG retrieval benchmark comparing chunking strategies & sizes using Recall@K and MRR."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml.src.data.config import FIGURES_DIR, REPORTS_DIR

from .chunker import ChunkStrategy, chunk_documents
from .loader import POLICY_DIR, load_policy_directory
from .vectorstore import PolicyVectorStore

# Golden evaluation set mapped to exact ground-truth source policy filename
GOLDEN_QA: list[dict[str, str]] = [
    {"q": "What is the maximum consumer liability if a lost debit card is reported within 2 business days?", "expected_file": "reg_e_eft_dispute_policy.md"},
    {"q": "How many calendar days does an institution have to issue provisional credit or complete a Regulation E investigation?", "expected_file": "reg_e_eft_dispute_policy.md"},
    {"q": "What is consumer liability for card-not-present unauthorized fraud reported within 60 days?", "expected_file": "reg_e_eft_dispute_policy.md"},
    {"q": "Within how many calendar days must a Suspicious Activity Report SAR be escalated for AML monitoring?", "expected_file": "aml_kyc_monitoring_policy.md"},
    {"q": "What are the high-risk indicators for structuring and rapid account drain laundering?", "expected_file": "aml_kyc_monitoring_policy.md"},
    {"q": "How long must audit records, SHAP explanations, and transaction logs be retained?", "expected_file": "aml_kyc_monitoring_policy.md"},
    {"q": "What is the initial human triage SLA for a critical risk alert scored 88 or higher?", "expected_file": "chargeback_dispute_sla_guide.md"},
    {"q": "What evidence should analysts collect for card network chargeback disputes?", "expected_file": "chargeback_dispute_sla_guide.md"},
    {"q": "What database permissions are allowed for the AI Transaction Agent SQL user?", "expected_file": "pci_dss_ai_security_standard.md"},
    {"q": "What happens when the NLP complaint classifier confidence score falls below 0.55?", "expected_file": "complaint_hitl_escalation_policy.md"},
]


def run_retrieval_benchmark(
    policy_dir: Path = POLICY_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    docs = load_policy_directory(policy_dir)
    configs: list[tuple[ChunkStrategy, int, int]] = [
        ("fixed", 400, 80),
        ("fixed", 700, 100),
        ("recursive", 450, 80),
        ("recursive", 700, 100),
        ("markdown_section", 600, 100),
        ("markdown_section", 900, 120),
    ]

    rows: list[dict[str, Any]] = []
    for strategy, csize, overlap in configs:
        chunks = chunk_documents(docs, strategy=strategy, chunk_size=csize, chunk_overlap=overlap)
        store = PolicyVectorStore()
        store.build(chunks)

        r1 = r3 = r5 = mrr = 0.0
        for item in GOLDEN_QA:
            hits = store.search(item["q"], top_k=5)
            files = [h["source_filename"] for h in hits]
            target = item["expected_file"]
            if target in files[:1]:
                r1 += 1.0
            if target in files[:3]:
                r3 += 1.0
            if target in files[:5]:
                r5 += 1.0
            if target in files:
                mrr += 1.0 / (files.index(target) + 1)

        n = len(GOLDEN_QA)
        rows.append({
            "config": f"{strategy}_{csize}",
            "strategy": strategy,
            "chunk_size": csize,
            "chunk_overlap": overlap,
            "num_chunks": len(chunks),
            "recall_at_1": round(r1 / n, 4),
            "recall_at_3": round(r3 / n, 4),
            "recall_at_5": round(r5 / n, 4),
            "mrr": round(mrr / n, 4),
            "embedding_backend": store.embedding_backend,
            "index_backend": store.index_backend,
        })

    best = max(rows, key=lambda r: (r["mrr"], r["recall_at_1"], r["recall_at_3"]))

    # Plot benchmark chart
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "#11161D",
        "axes.facecolor": "#11161D",
        "text.color": "#F1F5F9",
        "axes.labelcolor": "#F1F5F9",
        "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8",
        "grid.color": "#232C38",
    })
    labels = [r["config"] for r in rows]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    ax.bar(x - w, [r["recall_at_1"] for r in rows], w, label="Recall@1", color="#3B82F6")
    ax.bar(x, [r["recall_at_3"] for r in rows], w, label="Recall@3", color="#14B8A6")
    ax.bar(x + w, [r["mrr"] for r in rows], w, label="MRR", color="#F59E0B")
    ax.set_xticks(x, labels, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("RAG Chunking Strategy Benchmark (10-Query Golden Set)", fontweight="bold", pad=16)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    fig.text(
        0.5, 0.90,
        f"Backend: {rows[0]['embedding_backend']} + {rows[0]['index_backend']}",
        ha="center", color="#94A3B8", fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(figures_dir / "13_rag_chunking_benchmark.png", dpi=150)
    plt.close(fig)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "golden_query_count": len(GOLDEN_QA),
        "best_config": best["config"],
        "results": rows,
        "figure": "reports/figures/13_rag_chunking_benchmark.png",
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "rag_retrieval_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
