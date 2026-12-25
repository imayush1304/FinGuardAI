import React, { useState } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { useNavigate } from 'react-router-dom';
import { Download, Search, X, GitBranch, ChevronLeft, ChevronRight } from 'lucide-react';
import { toast } from 'sonner';
import { apiRequest, downloadProtectedFile } from '../../services/api';
import { Button, Card, Input, RiskBadge, StatusBadge } from '../../components/ui';
import type { ShapDriver } from '../../types';

interface TxRow {
  id: number; transaction_ref: string; account_id: string; counterparty_id: string;
  transaction_type: string; amount: number; status: string; device_channel: string;
  merchant_country: string; data_source: string; occurred_at: string;
  risk_score: number; risk_tier: string; fraud_probability: number;
  explanation_method?: string; shap_top_drivers: ShapDriver[];
}

export function TransactionsPage() {
  const navigate = useNavigate();
  const [search, setSearch] = useState('');
  const [txType, setTxType] = useState('');
  const [riskTier, setRiskTier] = useState('');
  const [page, setPage] = useState(1);
  const [selected, setSelected] = useState<TxRow | null>(null);

  const query = new URLSearchParams({
    search, tx_type: txType, risk_tier: riskTier, page: String(page), page_size: '15',
  }).toString();

  const { data, isLoading } = useQuery<{ items: TxRow[]; total: number; total_pages: number }>({
    queryKey: ['transactions', query],
    queryFn: () => apiRequest(`/transactions?${query}`),
  });

  const launchInv = useMutation({
    mutationFn: (txId: number) =>
      apiRequest<{ id: number; case_ref: string }>('/investigations/run', {
        method: 'POST',
        body: JSON.stringify({ transaction_id: txId }),
      }),
    onSuccess: (res) => {
      toast.success(`Launched investigation ${res.case_ref}`);
      navigate(`/investigations?case=${res.id}`);
    },
    onError: (err) => toast.error(err instanceof Error ? err.message : 'Failed to start investigation'),
  });

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-bold text-ink">Transaction Explorer</h2>
          <p className="text-xs text-muted">{data?.total ?? 0} persisted records with ML risk scoring & SHAP attributions.</p>
        </div>
        <Button
          variant="secondary"
          size="sm"
          onClick={() => downloadProtectedFile('/transactions/export-csv', 'finguard_transactions.csv').then(() => toast.success('CSV exported'))}
        >
          <Download className="w-3.5 h-3.5" /> Export CSV
        </Button>
      </div>

      {/* Filters */}
      <Card className="p-3.5 flex flex-wrap gap-3 items-center">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="w-3.5 h-3.5 text-muted absolute left-3 top-2.5" />
          <Input
            placeholder="Search reference, account, counterparty..."
            value={search}
            onChange={(e) => { setSearch(e.target.value); setPage(1); }}
            className="pl-8"
          />
        </div>
        <select
          value={txType}
          onChange={(e) => { setTxType(e.target.value); setPage(1); }}
          className="rounded-lg bg-canvas border border-line px-3 py-2 text-xs text-ink"
        >
          <option value="">All Types</option>
          {['PAYMENT', 'TRANSFER', 'CASH_OUT', 'CASH_IN', 'DEBIT'].map((t) => (
            <option key={t} value={t}>{t}</option>
          ))}
        </select>
        <select
          value={riskTier}
          onChange={(e) => { setRiskTier(e.target.value); setPage(1); }}
          className="rounded-lg bg-canvas border border-line px-3 py-2 text-xs text-ink"
        >
          <option value="">All Risk Tiers</option>
          {['low', 'medium', 'high', 'critical'].map((t) => (
            <option key={t} value={t}>{t.toUpperCase()}</option>
          ))}
        </select>
      </Card>

      {/* Table */}
      <Card className="overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-elevated/60 text-muted border-b border-line">
              <tr>
                <th className="p-3">Reference</th>
                <th className="p-3">Account</th>
                <th className="p-3">Type</th>
                <th className="p-3 text-right">Amount</th>
                <th className="p-3">Channel</th>
                <th className="p-3">Risk Score</th>
                <th className="p-3">Status</th>
                <th className="p-3">Source</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line/60">
              {isLoading && <tr><td colSpan={8} className="p-8 text-center text-muted">Loading transactions...</td></tr>}
              {(data?.items || []).map((tx) => (
                <tr
                  key={tx.id}
                  onClick={() => setSelected(tx)}
                  className={`cursor-pointer transition hover:bg-elevated/50 ${
                    tx.risk_tier === 'critical' ? 'bg-risk-critical/5' : ''
                  }`}
                >
                  <td className="p-3 font-mono font-medium text-ink">{tx.transaction_ref}</td>
                  <td className="p-3 font-mono text-muted">{tx.account_id}</td>
                  <td className="p-3">{tx.transaction_type}</td>
                  <td className="p-3 text-right tabular-nums font-semibold">${tx.amount.toLocaleString()}</td>
                  <td className="p-3 uppercase text-muted">{tx.device_channel} • {tx.merchant_country}</td>
                  <td className="p-3">
                    <div className="flex items-center gap-2">
                      <span className="tabular-nums font-bold w-7">{tx.risk_score}</span>
                      <RiskBadge tier={tx.risk_tier} />
                    </div>
                  </td>
                  <td className="p-3"><StatusBadge status={tx.status} /></td>
                  <td className="p-3 font-mono text-[10px] text-muted">{tx.data_source}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="flex items-center justify-between px-4 py-3 border-t border-line text-xs text-muted">
          <span>Page {page} of {data?.total_pages ?? 1}</span>
          <div className="flex gap-2">
            <Button variant="secondary" size="sm" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>
              <ChevronLeft className="w-3.5 h-3.5" /> Prev
            </Button>
            <Button variant="secondary" size="sm" disabled={page >= (data?.total_pages ?? 1)} onClick={() => setPage((p) => p + 1)}>
              Next <ChevronRight className="w-3.5 h-3.5" />
            </Button>
          </div>
        </div>
      </Card>

      {/* Details Drawer */}
      {selected && (
        <div className="fixed inset-0 z-50 flex justify-end">
          <div className="fixed inset-0 bg-black/50" onClick={() => setSelected(null)} />
          <div className="relative z-10 w-full max-w-md bg-surface border-l border-line h-full p-6 overflow-y-auto space-y-5">
            <div className="flex items-center justify-between">
              <div>
                <p className="font-mono text-xs text-brand-accent">{selected.transaction_ref}</p>
                <h3 className="text-lg font-bold text-ink">${selected.amount.toLocaleString()} • {selected.transaction_type}</h3>
              </div>
              <button onClick={() => setSelected(null)} className="p-1.5 rounded-lg hover:bg-elevated text-muted"><X className="w-4 h-4" /></button>
            </div>
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="p-3 rounded-lg bg-elevated/60"><p className="text-muted">Risk Score</p><p className="text-xl font-bold tabular-nums mt-0.5">{selected.risk_score}/100</p></div>
              <div className="p-3 rounded-lg bg-elevated/60"><p className="text-muted">Probability</p><p className="text-xl font-bold tabular-nums mt-0.5">{(selected.fraud_probability * 100).toFixed(1)}%</p></div>
            </div>
            <div>
              <p className="text-xs font-semibold text-ink mb-2">Feature Attribution ({selected.explanation_method || 'attribution'})</p>
              <div className="space-y-2">
                {(selected.shap_top_drivers || []).map((d) => {
                  const pct = Math.min(100, Math.abs(d.shap_value) * 35);
                  return (
                    <div key={d.feature} className="text-xs">
                      <div className="flex justify-between font-mono mb-0.5">
                        <span className="text-ink truncate">{d.feature}</span>
                        <span className={d.direction === 'increases_risk' ? 'text-risk-critical' : 'text-risk-low'}>
                          {d.shap_value >= 0 ? '+' : ''}{d.shap_value.toFixed(4)}
                        </span>
                      </div>
                      <div className="h-1.5 rounded-full bg-elevated overflow-hidden">
                        <div className={`h-full rounded-full ${d.direction === 'increases_risk' ? 'bg-risk-critical' : 'bg-risk-low'}`} style={{ width: `${Math.max(6, pct)}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
            <Button className="w-full" onClick={() => launchInv.mutate(selected.id)} disabled={launchInv.isPending}>
              <GitBranch className="w-4 h-4" /> Launch 5-Agent Investigation
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
