"""CLI entrypoint for Phase 5: Build policy index, benchmark chunking & run demo QA."""

from __future__ import annotations

import json

from .assistant import FinancialRAGAssistant
from .benchmark import run_retrieval_benchmark


def main() -> None:
    print("[1/3] Benchmarking chunking strategies (fixed vs recursive vs markdown_section)...")
    bench = run_retrieval_benchmark()
    print(f"      Best config: {bench['best_config']}")
    for row in bench["results"]:
        print(
            f"      - {row['config']:22s} | chunks={row['num_chunks']:2d} "
            f"R@1={row['recall_at_1']:.2f} R@3={row['recall_at_3']:.2f} R@5={row['recall_at_5']:.2f} MRR={row['mrr']:.3f}"
        )

    print("[2/3] Building & persisting policy vector store with best strategy...")
    assistant = FinancialRAGAssistant(vector_store=None)
    stats = assistant.reindex_directory(strategy="markdown_section", chunk_size=600, chunk_overlap=100)
    print(f"      Indexed: {json.dumps(stats)}")

    print("[3/3] Testing grounded Q&A with citations...")
    resp = assistant.ask("What is the consumer liability for reporting a lost debit card within 2 business days?")
    print(f"      Provider={resp['llm_provider']} | Citations={len(resp['citations'])} | Latency={resp['latency_ms']}ms")
    print(resp["answer"])


if __name__ == "__main__":
    main()
