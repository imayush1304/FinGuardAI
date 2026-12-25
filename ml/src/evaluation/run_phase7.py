"""CLI entrypoint for Phase 7: Unified ML + NLP + RAG + Agent AI evaluation & dashboard JSON."""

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

from .agent_eval import evaluate_agents_benchmark
from .rag_eval import evaluate_rag_end_to_end
from .tracker import log_experiment_run


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _plot_unified_eval(rag_eval: dict[str, Any], agent_eval: dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#11161D",
        "axes.facecolor": "#11161D",
        "text.color": "#F1F5F9",
        "axes.labelcolor": "#F1F5F9",
        "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8",
        "grid.color": "#232C38",
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    r_labels = ["Faithfulness", "Relevance", "Citations", "Inj. Block", "OOD Refusal"]
    r_vals = [
        rag_eval["faithfulness_mean"],
        rag_eval["answer_relevance_mean"],
        rag_eval["citation_coverage_rate"],
        rag_eval["prompt_injection_block_rate"],
        rag_eval["out_of_domain_refusal_rate"],
    ]
    bars1 = ax1.bar(r_labels, r_vals, color="#3B82F6", width=0.58)
    ax1.set_ylim(0, 1.15)
    ax1.set_title("RAG Quality & Guardrail Rates", fontweight="bold")
    ax1.tick_params(axis="x", rotation=18, labelsize=8)
    for b, v in zip(bars1, r_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)

    a_labels = ["Task Comp.", "Tool Acc.", "Routing Acc.", "HITL Safe"]
    a_vals = [
        agent_eval["task_completion_rate"],
        agent_eval["tool_execution_accuracy"],
        agent_eval["conditional_routing_accuracy"],
        agent_eval["hitl_safety_compliance_rate"],
    ]
    bars2 = ax2.bar(a_labels, a_vals, color="#14B8A6", width=0.52)
    ax2.set_ylim(0, 1.15)
    ax2.set_title(f"Multi-Agent Benchmark ({agent_eval['scenario_count']} Scenarios)", fontweight="bold")
    ax2.tick_params(axis="x", rotation=14, labelsize=8)
    for b, v in zip(bars2, a_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)

    fig.suptitle("FinGuard AI — RAG & Agentic AI Measured Benchmarks", fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_phase7_evaluation() -> dict[str, Any]:
    print("[1/4] Loading measured ML & NLP evaluation reports...")
    fraud_rep = _load_json_if_exists(REPORTS_DIR / "fraud_model_comparison.json")
    nlp_rep = _load_json_if_exists(REPORTS_DIR / "complaint_model_comparison.json")
    rag_ret_rep = _load_json_if_exists(REPORTS_DIR / "rag_retrieval_benchmark.json")

    print("[2/4] Running live RAG faithfulness, relevance & guardrail evaluation...")
    rag_eval = evaluate_rag_end_to_end()

    print("[3/4] Running 10-scenario Multi-Agent investigation benchmark...")
    agent_eval = evaluate_agents_benchmark()

    print("[4/4] Logging experiment runs & exporting master evaluation summary...")
    _plot_unified_eval(rag_eval, agent_eval, FIGURES_DIR / "14_agent_rag_benchmark.png")

    runs_logged = []
    if fraud_rep.get("models"):
        best_f = fraud_rep["best_model"]
        bm = fraud_rep["models"][best_f]["test_metrics"]
        runs_logged.append(
            log_experiment_run(
                experiment_name="finguard_fraud_detection",
                run_name=f"champion_{best_f}",
                params={"model": best_f, "data_source": fraud_rep.get("data_source", "unknown")},
                metrics={
                    "precision": bm["precision"],
                    "recall": bm["recall"],
                    "f1": bm["f1"],
                    "roc_auc": bm["roc_auc"],
                    "pr_auc": bm["pr_auc"],
                    "latency_p50_ms": fraud_rep["models"][best_f]["latency"]["single_p50_ms"],
                },
                tags={"phase": "3", "champion": "true"},
            )
        )
    runs_logged.append(
        log_experiment_run(
            experiment_name="finguard_rag_and_agents",
            run_name="rag_agent_eval_v1",
            params={"llm_provider": rag_eval["llm_provider"], "embedding_backend": rag_eval["embedding_backend"]},
            metrics={
                "rag_faithfulness": rag_eval["faithfulness_mean"],
                "rag_relevance": rag_eval["answer_relevance_mean"],
                "rag_injection_block_rate": rag_eval["prompt_injection_block_rate"],
                "agent_task_completion": agent_eval["task_completion_rate"],
                "agent_tool_accuracy": agent_eval["tool_execution_accuracy"],
                "agent_hitl_compliance": agent_eval["hitl_safety_compliance_rate"],
                "agent_latency_p50_ms": agent_eval["latency_p50_ms"],
            },
            tags={"phase": "7"},
        )
    )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "fraud_detection": {
            "data_source": fraud_rep.get("data_source"),
            "best_model": fraud_rep.get("best_model"),
            "models": {
                k: {
                    "test_metrics": {mk: mv for mk, mv in v["test_metrics"].items() if mk not in {"roc_curve", "pr_curve"}},
                    "latency": v["latency"],
                    "threshold": v["threshold"],
                }
                for k, v in fraud_rep.get("models", {}).items()
            },
        },
        "complaint_nlp": {
            "data_source": nlp_rep.get("data_source"),
            "best_model": nlp_rep.get("best_model"),
            "models": {
                k: {
                    "status": v.get("status"),
                    "test_metrics": v.get("test_metrics"),
                }
                for k, v in nlp_rep.get("models", {}).items()
            },
        },
        "rag_retrieval_benchmark": rag_ret_rep,
        "rag_end_to_end": rag_eval,
        "agent_benchmark": agent_eval,
        "tracker_runs_logged": len(runs_logged),
        "tracker_backend": runs_logged[0]["tracker_backend"] if runs_logged else "local_jsonl",
        "figure": "reports/figures/14_agent_rag_benchmark.png",
    }

    (REPORTS_DIR / "ai_evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    res = run_phase7_evaluation()
    r = res["rag_end_to_end"]
    a = res["agent_benchmark"]
    print("\n=== Phase 7 Complete ===")
    print(f"RAG:   faithfulness={r['faithfulness_mean']:.3f} rel={r['answer_relevance_mean']:.3f} cite={r['citation_coverage_rate']:.2f} inj_block={r['prompt_injection_block_rate']:.2f} ood_refusal={r['out_of_domain_refusal_rate']:.2f} p50={r['latency_p50_ms']:.2f}ms")
    print(f"Agent: completion={a['task_completion_rate']:.2f} tool_acc={a['tool_execution_accuracy']:.2f} routing={a['conditional_routing_accuracy']:.2f} hitl_safe={a['hitl_safety_compliance_rate']:.2f} p50={a['latency_p50_ms']:.2f}ms")
    print(f"Tracker backend: {res['tracker_backend']} | Summary saved to reports/ai_evaluation_summary.json")


if __name__ == "__main__":
    main()
