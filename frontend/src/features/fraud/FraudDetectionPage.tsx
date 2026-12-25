import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Cell } from 'recharts';
import { ShieldAlert, Loader2, CheckCircle2 } from 'lucide-react';
import { toast } from 'sonner';
import { apiRequest } from '../../services/api';
import { Button, Card, Input, RiskBadge, StatusBadge } from '../../components/ui';
import type { FraudPrediction } from '../../types';

interface AlertRow {
  id: number; severity: string; title: string; summary: string; status: string;
  transaction_ref: string; amount: number; risk_score: number;
}

export function FraudDetectionPage() {
  const qc = useQueryClient();
  const [form, setForm] = useState({
    account_id: 'C99881122',
    type: 'TRANSFER',
    amount: 185000,
    oldbalanceOrg: 185000,
    newbalanceOrig: 0,
    oldbalanceDest: 0,
    newbalanceDest: 0,
    step: 26,
    device_channel: 'mobile',
    merchant_country: 'US',
    persist: true,
  });
  const [result, setResult] = useState<FraudPrediction | null>(null);

  const { data: alerts = [] } = useQuery<AlertRow[]>({
    queryKey: ['fraud-alerts'],
    queryFn: () => apiRequest<AlertRow[]>('/fraud/alerts'),
  });

  const predictMut = useMutation({
    mutationFn: () => apiRequest<FraudPrediction>('/fraud/predict', { method: 'POST', body: JSON.stringify(form) }),
    onSuccess: (res) => {
      setResult(res);
      toast.success(`Scored ${res.risk_score}/100 (${res.risk_tier.toUpperCase()}) in ${res.inference_latency_ms}ms`);
      qc.invalidateQueries({ queryKey: ['fraud-alerts'] });
      qc.invalidateQueries({ queryKey: ['dashboard-overview'] });
    },
    onError: (err) => toast.error(err instanceof Error ? err.message : 'Prediction failed'),
  });

  const updateAlert = useMutation({
    mutationFn: ({ id, status }: { id: number; status: string }) =>
      apiRequest(`/fraud/alerts/${id}`, { method: 'PATCH', body: JSON.stringify({ status }) }),
    onSuccess: () => {
      toast.success('Alert updated');
      qc.invalidateQueries({ queryKey: ['fraud-alerts'] });
    },
  });

  return (
    <div className="space-y-5">
      <div className="grid lg:grid-cols-12 gap-5">
        {/* Live Submission Form */}
        <Card className="lg:col-span-5 p-5 space-y-4">
          <div className="flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-brand" />
            <h2 className="text-sm font-bold text-ink">Interactive Transaction Risk Scorer</h2>
          </div>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div><label className="text-muted">Account ID</label><Input value={form.account_id} onChange={(e) => setForm({ ...form, account_id: e.target.value })} /></div>
            <div>
              <label className="text-muted">Type</label>
              <select value={form.type} onChange={(e) => setForm({ ...form, type: e.target.value })} className="w-full rounded-lg bg-canvas border border-line px-3 py-2 text-sm">
                {['TRANSFER', 'CASH_OUT', 'PAYMENT', 'CASH_IN', 'DEBIT'].map((t) => <option key={t}>{t}</option>)}
              </select>
            </div>
            <div><label className="text-muted">Amount ($)</label><Input type="number" value={form.amount} onChange={(e) => setForm({ ...form, amount: Number(e.target.value) })} /></div>
            <div><label className="text-muted">Hour Step</label><Input type="number" value={form.step} onChange={(e) => setForm({ ...form, step: Number(e.target.value) })} /></div>
            <div><label className="text-muted">Old Bal Orig</label><Input type="number" value={form.oldbalanceOrg} onChange={(e) => setForm({ ...form, oldbalanceOrg: Number(e.target.value) })} /></div>
            <div><label className="text-muted">New Bal Orig</label><Input type="number" value={form.newbalanceOrig} onChange={(e) => setForm({ ...form, newbalanceOrig: Number(e.target.value) })} /></div>
            <div><label className="text-muted">Old Bal Dest</label><Input type="number" value={form.oldbalanceDest} onChange={(e) => setForm({ ...form, oldbalanceDest: Number(e.target.value) })} /></div>
            <div><label className="text-muted">New Bal Dest</label><Input type="number" value={form.newbalanceDest} onChange={(e) => setForm({ ...form, newbalanceDest: Number(e.target.value) })} /></div>
          </div>
          <Button className="w-full" onClick={() => predictMut.mutate()} disabled={predictMut.isPending}>
            {predictMut.isPending && <Loader2 className="w-4 h-4 animate-spin" />} Predict Fraud Risk & Explain
          </Button>
          <p className="text-[11px] text-muted">Predictions never auto-block payments; high/critical scores create an analyst alert.</p>
        </Card>

        {/* Probability Gauge & SHAP Chart */}
        <Card className="lg:col-span-7 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-ink">Explainable Risk Output</h2>
            {result && <span className="text-[11px] font-mono text-muted">{result.model_name} • {result.explanation_method} • {result.inference_latency_ms}ms</span>}
          </div>
          {!result ? (
            <div className="h-64 flex flex-col items-center justify-center text-muted text-sm border border-dashed border-line rounded-lg">
              Submit transaction details on the left to inspect risk probability and feature drivers.
            </div>
          ) : (
            <div className="space-y-4">
              <div className="grid grid-cols-3 gap-3 text-center">
                <div className="p-3 rounded-lg bg-elevated/70 border border-line">
                  <p className="text-[11px] text-muted">Risk Score</p>
                  <p className="text-3xl font-extrabold tabular-nums text-ink">{result.risk_score}</p>
                </div>
                <div className="p-3 rounded-lg bg-elevated/70 border border-line flex flex-col items-center justify-center gap-1">
                  <p className="text-[11px] text-muted">Risk Tier</p>
                  <RiskBadge tier={result.risk_tier} />
                </div>
                <div className="p-3 rounded-lg bg-elevated/70 border border-line">
                  <p className="text-[11px] text-muted">Fraud Probability</p>
                  <p className="text-2xl font-bold tabular-nums text-ink">{(result.fraud_probability * 100).toFixed(2)}%</p>
                </div>
              </div>
              <div className="h-52">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={result.shap_top_drivers} layout="vertical" margin={{ left: 30 }}>
                    <XAxis type="number" tick={{ fill: 'var(--text-secondary)', fontSize: 10 }} />
                    <YAxis type="category" dataKey="feature" width={135} tick={{ fill: 'var(--text-primary)', fontSize: 10 }} />
                    <Tooltip contentStyle={{ background: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', borderRadius: 8 }} />
                    <Bar dataKey="shap_value" radius={[0, 4, 4, 0]}>
                      {result.shap_top_drivers.map((d) => (
                        <Cell key={d.feature} fill={d.direction === 'increases_risk' ? '#EF4444' : '#22C55E'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </Card>
      </div>

      {/* Alerts Queue */}
      <Card className="p-5">
        <h3 className="text-sm font-bold text-ink mb-3">High-Risk Fraud Alerts Queue ({alerts.length})</h3>
        <div className="space-y-2.5">
          {alerts.slice(0, 12).map((a) => (
            <div key={a.id} className="p-3 rounded-lg bg-elevated/50 border border-line flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <RiskBadge tier={a.severity} />
                  <StatusBadge status={a.status} />
                  <span className="font-mono text-muted">{a.transaction_ref}</span>
                </div>
                <p className="font-medium text-ink">{a.title}</p>
              </div>
              <div className="flex items-center gap-2">
                <Button variant="secondary" size="sm" onClick={() => updateAlert.mutate({ id: a.id, status: 'acknowledged' })}>Ack</Button>
                <Button variant="ghost" size="sm" onClick={() => updateAlert.mutate({ id: a.id, status: 'resolved' })}>
                  <CheckCircle2 className="w-3.5 h-3.5 text-risk-low" /> Resolve
                </Button>
              </div>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
