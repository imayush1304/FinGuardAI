import React from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from 'recharts';
import { BarChart3 } from 'lucide-react';
import { apiRequest } from '../../services/api';
import { Card, Skeleton } from '../../components/ui';

interface EvalPayload {
  summary: {
    fraud_detection: { data_source: string; best_model: string };
    rag_end_to_end: Record<string, number | string>;
    agent_benchmark: Record<string, number>;
  };
  fraud_curves: {
    best_model: string;
    data_source: string;
    models: Record<string, {
      test_metrics: { precision: number; recall: number; f1: number; roc_auc: number; pr_auc: number; pr_curve: Array<{ x: number; y: number }>; roc_curve: Array<{ x: number; y: number }> };
      latency: { single_p50_ms: number; single_p95_ms: number };
      threshold: number;
      history?: { train_loss: number[]; val_loss: number[]; val_pr_auc: number[] };
    }>;
  };
  rag_benchmark: {
    results: Array<{ config: string; num_chunks: number; recall_at_1: number; recall_at_3: number; mrr: number }>;
  };
  experiments: Array<{ run_id: string; experiment_name: string; run_name: string; tracker_backend: string; timestamp: string; metrics: Record<string, number> }>;
}

const COLORS = ['#3B82F6', '#14B8A6', '#F59E0B', '#EF4444'];

export function EvaluationPage() {
  const { data, isLoading } = useQuery<EvalPayload>({
    queryKey: ['evaluation-summary'],
    queryFn: () => apiRequest<EvalPayload>('/evaluation/summary'),
  });

  if (isLoading || !data) return <Card className="p-6"><Skeleton className="h-72" /></Card>;

  const modelEntries = Object.entries(data.fraud_curves?.models || {});
  const barData = modelEntries.map(([name, info]) => ({
    model: name,
    Precision: info.test_metrics.precision,
    Recall: info.test_metrics.recall,
    F1: info.test_metrics.f1,
    PR_AUC: info.test_metrics.pr_auc,
    ROC_AUC: info.test_metrics.roc_auc,
  }));

  const annHist = data.fraud_curves?.models?.pytorch_ann?.history;
  const annCurve = annHist
    ? annHist.train_loss.map((tl, idx) => ({ epoch: idx + 1, train_loss: tl, val_loss: annHist.val_loss[idx], val_pr_auc: annHist.val_pr_auc[idx] }))
    : [];

  const rag = data.summary?.rag_end_to_end || {};
  const ag = data.summary?.agent_benchmark || {};

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <BarChart3 className="w-4 h-4 text-brand" />
          <h2 className="text-lg font-bold text-ink">AI Model Evaluation & Benchmarking</h2>
        </div>
        <span className="text-[11px] font-mono text-brand-accent">
          Actual Measured Results • Data Source: {data.fraud_curves?.data_source || 'synthetic_demo'}
        </span>
      </div>

      {/* Model Comparison Table */}
      <Card className="p-5 overflow-x-auto">
        <h3 className="text-sm font-semibold text-ink mb-3">Fraud Detection Benchmark (Champion: {data.fraud_curves?.best_model})</h3>
        <table className="w-full text-xs text-left">
          <thead className="text-muted border-b border-line">
            <tr>
              <th className="py-2 pr-3">Model</th>
              <th className="py-2 pr-3 text-right">Precision</th>
              <th className="py-2 pr-3 text-right">Recall</th>
              <th className="py-2 pr-3 text-right">F1</th>
              <th className="py-2 pr-3 text-right">ROC-AUC</th>
              <th className="py-2 pr-3 text-right">PR-AUC</th>
              <th className="py-2 pr-3 text-right">Threshold</th>
              <th className="py-2 text-right">p50 Latency</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line/60 font-mono">
            {modelEntries.map(([name, info]) => (
              <tr key={name} className={name === data.fraud_curves.best_model ? 'bg-brand/8' : ''}>
                <td className="py-2.5 pr-3 font-semibold text-ink">{name} {name === data.fraud_curves.best_model ? '★' : ''}</td>
                <td className="py-2.5 pr-3 text-right tabular-nums">{info.test_metrics.precision.toFixed(4)}</td>
                <td className="py-2.5 pr-3 text-right tabular-nums">{info.test_metrics.recall.toFixed(4)}</td>
                <td className="py-2.5 pr-3 text-right tabular-nums">{info.test_metrics.f1.toFixed(4)}</td>
                <td className="py-2.5 pr-3 text-right tabular-nums">{info.test_metrics.roc_auc.toFixed(4)}</td>
                <td className="py-2.5 pr-3 text-right tabular-nums font-bold text-brand-accent">{info.test_metrics.pr_auc.toFixed(4)}</td>
                <td className="py-2.5 pr-3 text-right tabular-nums">{info.threshold.toFixed(3)}</td>
                <td className="py-2.5 text-right tabular-nums">{info.latency.single_p50_ms.toFixed(3)}ms</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>

      <div className="grid lg:grid-cols-2 gap-4">
        <Card className="p-5">
          <h3 className="text-sm font-semibold text-ink mb-4">Model Metric Comparison</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="model" tick={{ fill: 'var(--text-secondary)', fontSize: 10 }} />
                <YAxis domain={[0.7, 1.02]} tick={{ fill: 'var(--text-secondary)', fontSize: 10 }} />
                <Tooltip contentStyle={{ background: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', borderRadius: 8 }} />
                <Legend />
                <Bar dataKey="Precision" fill={COLORS[0]} />
                <Bar dataKey="Recall" fill={COLORS[1]} />
                <Bar dataKey="F1" fill={COLORS[2]} />
                <Bar dataKey="PR_AUC" fill={COLORS[3]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h3 className="text-sm font-semibold text-ink mb-4">PyTorch ANN Training & Validation Loss</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={annCurve}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="epoch" tick={{ fill: 'var(--text-secondary)', fontSize: 10 }} />
                <YAxis tick={{ fill: 'var(--text-secondary)', fontSize: 10 }} />
                <Tooltip contentStyle={{ background: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', borderRadius: 8 }} />
                <Legend />
                <Line type="monotone" dataKey="train_loss" stroke="#3B82F6" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="val_loss" stroke="#EF4444" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="val_pr_auc" stroke="#14B8A6" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* RAG & Agent Benchmarks */}
      <div className="grid md:grid-cols-2 gap-4">
        <Card className="p-5 space-y-3">
          <h3 className="text-sm font-semibold text-ink">RAG Quality & Guardrails</h3>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 text-xs">
            {[
              ['Faithfulness', rag.faithfulness_mean],
              ['Relevance', rag.answer_relevance_mean],
              ['Citation Rate', rag.citation_coverage_rate],
              ['Inj. Block Rate', rag.prompt_injection_block_rate],
              ['OOD Refusal', rag.out_of_domain_refusal_rate],
              ['p50 Latency', `${rag.latency_p50_ms}ms`],
            ].map(([k, v]) => (
              <div key={String(k)} className="p-2.5 rounded-lg bg-elevated/60 border border-line">
                <p className="text-[10px] text-muted">{k}</p>
                <p className="text-base font-bold tabular-nums text-ink mt-0.5">{String(v ?? '—')}</p>
              </div>
            ))}
          </div>
        </Card>
        <Card className="p-5 space-y-3">
          <h3 className="text-sm font-semibold text-ink">Multi-Agent Benchmark ({ag.scenario_count || 10} Scenarios)</h3>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 text-xs">
            {[
              ['Task Completion', ag.task_completion_rate],
              ['Tool Accuracy', ag.tool_execution_accuracy],
              ['Routing Acc.', ag.conditional_routing_accuracy],
              ['HITL Safe Rate', ag.hitl_safety_compliance_rate],
              ['p50 Latency', `${ag.latency_p50_ms}ms`],
              ['Est. Cost', `$${ag.total_estimated_cost_usd ?? 0}`],
            ].map(([k, v]) => (
              <div key={String(k)} className="p-2.5 rounded-lg bg-elevated/60 border border-line">
                <p className="text-[10px] text-muted">{k}</p>
                <p className="text-base font-bold tabular-nums text-ink mt-0.5">{String(v ?? '—')}</p>
              </div>
            ))}
          </div>
        </Card>
      </div>

      {/* Experiment History */}
      <Card className="p-5 overflow-x-auto">
        <h3 className="text-sm font-semibold text-ink mb-3">Tracked Experiment History ({data.experiments.length})</h3>
        <table className="w-full text-xs text-left font-mono">
          <thead className="text-muted border-b border-line">
            <tr>
              <th className="py-2 pr-3">Run</th>
              <th className="py-2 pr-3">Experiment</th>
              <th className="py-2 pr-3">Backend</th>
              <th className="py-2">Metrics</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line/60">
            {data.experiments.map((ex) => (
              <tr key={ex.run_id}>
                <td className="py-2 pr-3 text-brand-accent">{ex.run_name}</td>
                <td className="py-2 pr-3 text-muted">{ex.experiment_name}</td>
                <td className="py-2 pr-3">{ex.tracker_backend}</td>
                <td className="py-2 text-[11px] text-ink">{JSON.stringify(ex.metrics)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </div>
  );
}
