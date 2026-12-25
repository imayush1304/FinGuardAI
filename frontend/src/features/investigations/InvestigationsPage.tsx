import React, { useEffect, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useSearchParams } from 'react-router-dom';
import {
  GitBranch,
  Play,
  Download,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Loader2,
  Database,
  ShieldAlert,
  MessageSquareText,
  BookOpen,
  FileCheck2,
  UserCheck,
} from 'lucide-react';
import { toast } from 'sonner';
import { apiRequest, downloadProtectedFile } from '../../services/api';
import { Button, Card, RiskBadge, StatusBadge } from '../../components/ui';
import type { AgentTraceStep } from '../../types';

interface InvSummary {
  id: number; case_ref: string; transaction_id: number | null; workflow_status: string;
  risk_score: number; risk_tier: string; recommendation: string; total_latency_ms: number;
  transaction_ref?: string; amount?: number; auto_blocked: number | boolean;
}

interface InvDetail {
  investigation: {
    id: number; case_ref: string; workflow_status: string; risk_score: number; risk_tier: string;
    fraud_probability: number; complaint_category: string | null; recommendation: string;
    report_markdown: string; auto_blocked: boolean; human_decision: string | null;
    human_notes: string | null; evidence_cards: Array<{ type: string; title: string; details: Record<string, unknown> }>;
  };
  trace: AgentTraceStep[];
}

const NODE_META: Record<string, { label: string; icon: React.ComponentType<{ className?: string }> }> = {
  transaction_agent: { label: 'Transaction Agent', icon: Database },
  fraud_agent: { label: 'Fraud Agent', icon: ShieldAlert },
  complaint_agent: { label: 'Complaint Agent', icon: MessageSquareText },
  policy_agent: { label: 'Policy Agent', icon: BookOpen },
  investigation_agent: { label: 'Investigation Agent', icon: FileCheck2 },
};

export function InvestigationsPage() {
  const qc = useQueryClient();
  const [params, setParams] = useSearchParams();
  const [selectedId, setSelectedId] = useState<number | null>(params.get('case') ? Number(params.get('case')) : null);
  const [txId, setTxId] = useState<string>('');
  const [complaintText, setComplaintText] = useState('');
  const [reviewNotes, setReviewNotes] = useState('');
  const [activeStep, setActiveStep] = useState<AgentTraceStep | null>(null);

  const { data: list = [] } = useQuery<InvSummary[]>({
    queryKey: ['investigations'],
    queryFn: () => apiRequest<InvSummary[]>('/investigations'),
  });

  const { data: txOptions } = useQuery<{ items: Array<{ id: number; transaction_ref: string; transaction_type: string; amount: number; risk_score: number }> }>({
    queryKey: ['tx-for-inv'],
    queryFn: () => apiRequest('/transactions?page=1&page_size=25&sort_by=risk_score&sort_dir=desc'),
  });

  useEffect(() => {
    if (!selectedId && list.length > 0) setSelectedId(list[0].id);
    if (!txId && txOptions?.items?.length) setTxId(String(txOptions.items[0].id));
  }, [list, selectedId, txOptions, txId]);

  const { data: detail } = useQuery<InvDetail>({
    queryKey: ['investigation-detail', selectedId],
    queryFn: () => apiRequest<InvDetail>(`/investigations/${selectedId}`),
    enabled: Boolean(selectedId),
  });

  const runMut = useMutation({
    mutationFn: () =>
      apiRequest<{ id: number; case_ref: string }>('/investigations/run', {
        method: 'POST',
        body: JSON.stringify({
          transaction_id: Number(txId),
          complaint_text: complaintText.trim() || null,
        }),
      }),
    onSuccess: (res) => {
      setComplaintText('');
      setSelectedId(res.id);
      setParams({ case: String(res.id) });
      toast.success(`Investigation ${res.case_ref} completed & awaiting review`);
      qc.invalidateQueries({ queryKey: ['investigations'] });
      qc.invalidateQueries({ queryKey: ['investigation-detail', res.id] });
    },
    onError: (err) => toast.error(err instanceof Error ? err.message : 'Run failed'),
  });

  const reviewMut = useMutation({
    mutationFn: (decision: 'approved_recommendation' | 'escalated' | 'overridden_dismissed') =>
      apiRequest(`/investigations/${selectedId}/review`, {
        method: 'POST',
        body: JSON.stringify({ decision, notes: reviewNotes }),
      }),
    onSuccess: () => {
      setReviewNotes('');
      toast.success('Human decision recorded with audit trail');
      qc.invalidateQueries({ queryKey: ['investigations'] });
      qc.invalidateQueries({ queryKey: ['investigation-detail', selectedId] });
      qc.invalidateQueries({ queryKey: ['dashboard-overview'] });
    },
    onError: (err) => toast.error(err instanceof Error ? err.message : 'Review failed'),
  });

  const inv = detail?.investigation;
  const trace = detail?.trace || [];

  return (
    <div className="space-y-5">
      {/* Launch Bar */}
      <Card className="p-4 flex flex-wrap gap-3 items-end">
        <div className="min-w-[240px]">
          <label className="text-[11px] font-medium text-muted block mb-1">Target Transaction</label>
          <select
            value={txId}
            onChange={(e) => setTxId(e.target.value)}
            className="w-full rounded-lg bg-canvas border border-line px-3 py-2 text-xs text-ink"
          >
            {(txOptions?.items || []).map((t) => (
              <option key={t.id} value={t.id}>
                {t.transaction_ref} • {t.transaction_type} ${t.amount.toLocaleString()} (Risk {t.risk_score})
              </option>
            ))}
          </select>
        </div>
        <div className="flex-1 min-w-[240px]">
          <label className="text-[11px] font-medium text-muted block mb-1">Optional Customer Complaint Narrative</label>
          <input
            value={complaintText}
            onChange={(e) => setComplaintText(e.target.value)}
            placeholder="Leave empty to watch conditional routing skip Complaint Agent..."
            className="w-full rounded-lg bg-canvas border border-line px-3 py-2 text-xs text-ink"
          />
        </div>
        <Button onClick={() => runMut.mutate()} disabled={runMut.isPending || !txId}>
          {runMut.isPending ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
          Run 5-Agent Investigation
        </Button>
      </Card>

      <div className="grid lg:grid-cols-12 gap-5">
        {/* History */}
        <Card className="lg:col-span-3 p-3 space-y-2 max-h-[640px] overflow-y-auto">
          <p className="text-xs font-semibold text-muted px-1">Case History ({list.length})</p>
          {list.map((c) => (
            <button
              key={c.id}
              onClick={() => { setSelectedId(c.id); setActiveStep(null); }}
              className={`w-full text-left p-3 rounded-lg border transition text-xs space-y-1 ${
                selectedId === c.id ? 'bg-brand/10 border-brand/30' : 'bg-elevated/40 border-line hover:bg-elevated'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-mono font-semibold text-ink">{c.case_ref}</span>
                <RiskBadge tier={c.risk_tier} />
              </div>
              <div className="flex items-center justify-between">
                <StatusBadge status={c.workflow_status} />
                <span className="font-mono text-[10px] text-muted">{c.total_latency_ms?.toFixed(0)}ms</span>
              </div>
            </button>
          ))}
        </Card>

        {/* Visual Workflow & HITL */}
        <div className="lg:col-span-9 space-y-4">
          {!inv ? (
            <Card className="p-10 text-center text-sm text-muted">Select or run an investigation to inspect its agent graph.</Card>
          ) : (
            <>
              <Card className="p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <GitBranch className="w-4 h-4 text-brand-accent" />
                      <h2 className="text-base font-bold font-mono text-ink">{inv.case_ref}</h2>
                      <StatusBadge status={inv.workflow_status} />
                      <RiskBadge tier={inv.risk_tier} />
                    </div>
                    <p className="text-xs text-muted mt-1">
                      Recommendation: <strong className="text-ink">{inv.recommendation}</strong> • Auto-Blocked:{' '}
                      <strong className="text-risk-low">FALSE (Human Approval Required)</strong>
                    </p>
                  </div>
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => downloadProtectedFile(`/investigations/${inv.id}/report.pdf`, `${inv.case_ref}_report.pdf`)}
                  >
                    <Download className="w-3.5 h-3.5" /> PDF Report
                  </Button>
                </div>

                {/* Interactive Multi-Agent Graph */}
                <div className="grid sm:grid-cols-3 lg:grid-cols-6 gap-2.5 pt-2">
                  {trace.map((step) => {
                    const meta = NODE_META[step.agent_name] || { label: step.agent_name, icon: GitBranch };
                    const Icon = meta.icon;
                    const color =
                      step.status === 'completed'
                        ? 'border-risk-low/40 bg-risk-low/8'
                        : step.status === 'skipped'
                        ? 'border-line bg-elevated/40 opacity-75'
                        : 'border-risk-high/40 bg-risk-high/8';
                    return (
                      <button
                        key={step.step_order}
                        onClick={() => setActiveStep(step)}
                        className={`p-3 rounded-lg border text-left transition hover:scale-[1.02] ${color} ${
                          activeStep?.step_order === step.step_order ? 'ring-2 ring-brand' : ''
                        }`}
                      >
                        <div className="flex items-center justify-between text-[10px] font-mono text-muted">
                          <span>#{step.step_order}</span>
                          <span>{step.duration_ms.toFixed(1)}ms</span>
                        </div>
                        <Icon className="w-4 h-4 text-ink mt-1.5" />
                        <p className="text-[11px] font-semibold text-ink mt-1 leading-tight">{meta.label}</p>
                        <p className="text-[10px] capitalize text-muted mt-0.5">{step.status}</p>
                      </button>
                    );
                  })}
                  <div className="p-3 rounded-lg border border-brand/40 bg-brand/8 text-left">
                    <span className="text-[10px] font-mono text-brand">GATE</span>
                    <UserCheck className="w-4 h-4 text-brand mt-1.5" />
                    <p className="text-[11px] font-semibold text-ink mt-1 leading-tight">Human Review</p>
                    <p className="text-[10px] text-muted mt-0.5 capitalize">{inv.human_decision || 'awaiting'}</p>
                  </div>
                </div>

                {activeStep && (
                  <div className="p-3 rounded-lg bg-canvas border border-line text-[11px] font-mono space-y-1">
                    <p className="text-brand-accent font-semibold">
                      Trace Step #{activeStep.step_order}: {activeStep.agent_name} ({activeStep.tool_name})
                    </p>
                    <p className="text-muted">Input: {JSON.stringify(activeStep.input_summary)}</p>
                    <p className="text-ink">Output: {JSON.stringify(activeStep.output_summary)}</p>
                  </div>
                )}

                {/* Human-in-the-Loop Controls */}
                {inv.workflow_status === 'awaiting_review' && (
                  <div className="pt-3 border-t border-line space-y-3">
                    <p className="text-xs font-semibold text-ink">Human-in-the-Loop Disposition</p>
                    <textarea
                      rows={2}
                      value={reviewNotes}
                      onChange={(e) => setReviewNotes(e.target.value)}
                      placeholder="Add analyst audit notes justifying your decision..."
                      className="w-full rounded-lg bg-canvas border border-line p-2.5 text-xs text-ink"
                    />
                    <div className="flex flex-wrap gap-2">
                      <Button size="sm" onClick={() => reviewMut.mutate('approved_recommendation')} disabled={reviewMut.isPending}>
                        <CheckCircle2 className="w-3.5 h-3.5" /> Approve Recommendation
                      </Button>
                      <Button size="sm" variant="danger" onClick={() => reviewMut.mutate('escalated')} disabled={reviewMut.isPending}>
                        <AlertTriangle className="w-3.5 h-3.5" /> Escalate to Compliance
                      </Button>
                      <Button size="sm" variant="secondary" onClick={() => reviewMut.mutate('overridden_dismissed')} disabled={reviewMut.isPending}>
                        <XCircle className="w-3.5 h-3.5" /> Dismiss False Positive
                      </Button>
                    </div>
                  </div>
                )}
              </Card>

              {/* Evidence + Report */}
              <div className="grid md:grid-cols-2 gap-4">
                <Card className="p-5 space-y-3">
                  <h3 className="text-sm font-bold text-ink">Collected Evidence Cards ({inv.evidence_cards?.length || 0})</h3>
                  <div className="space-y-2 max-h-80 overflow-y-auto text-xs">
                    {(inv.evidence_cards || []).map((ev, i) => (
                      <div key={i} className="p-3 rounded-lg bg-elevated/60 border border-line">
                        <span className="text-[10px] font-mono uppercase text-brand-accent">{ev.type}</span>
                        <p className="font-semibold text-ink mt-0.5">{ev.title}</p>
                      </div>
                    ))}
                  </div>
                </Card>
                <Card className="p-5 space-y-2">
                  <h3 className="text-sm font-bold text-ink">Structured Investigation Report</h3>
                  <pre className="text-[11px] font-mono text-muted whitespace-pre-wrap max-h-80 overflow-y-auto bg-canvas p-3 rounded-lg border border-line">
                    {inv.report_markdown}
                  </pre>
                </Card>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
