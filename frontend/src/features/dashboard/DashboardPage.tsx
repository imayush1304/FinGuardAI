import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  BarChart,
  Bar,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { Activity, ShieldAlert, AlertTriangle, Clock, GitBranch, DollarSign, ArrowRight } from 'lucide-react';
import { apiRequest } from '../../services/api';
import { Card, RiskBadge, StatusBadge, Skeleton, Button } from '../../components/ui';

const TIER_COLORS: Record<string, string> = {
  low: '#22C55E',
  medium: '#F59E0B',
  high: '#FB923C',
  critical: '#EF4444',
};

interface OverviewData {
  data_source_label: string;
  kpis: Record<string, number>;
  risk_distribution: Array<{ risk_tier: string; count: number }>;
  category_breakdown: Array<{ type: string; count: number; volume: number; high_risk: number }>;
  trend: Array<{ date: string; transactions: number; flagged: number; avg_risk: number }>;
  recent_transactions: Array<{
    id: number; transaction_ref: string; account_id: string; transaction_type: string;
    amount: number; status: string; risk_score: number; risk_tier: string; occurred_at: string;
  }>;
  live_alerts: Array<{
    id: number; severity: string; title: string; summary: string; status: string; transaction_ref: string; risk_score: number;
  }>;
}

export function DashboardPage() {
  const [days, setDays] = useState(7);
  const { data, isLoading } = useQuery<OverviewData>({
    queryKey: ['dashboard-overview', days],
    queryFn: () => apiRequest<OverviewData>(`/dashboard/overview?days=${days}`),
  });

  if (isLoading || !data) {
    return (
      <div className="space-y-4">
        <div className="grid grid-cols-2 lg:grid-cols-6 gap-4">
          {Array.from({ length: 6 }).map((_, i) => (
            <Card key={i} className="p-4"><Skeleton className="h-14" /></Card>
          ))}
        </div>
        <div className="grid lg:grid-cols-3 gap-4">
          <Card className="lg:col-span-2 p-5"><Skeleton className="h-64" /></Card>
          <Card className="p-5"><Skeleton className="h-64" /></Card>
        </div>
      </div>
    );
  }

  const k = data.kpis;
  const kpiCards = [
    { label: 'Total Transactions', value: k.total_transactions.toLocaleString(), icon: Activity, color: 'text-brand' },
    { label: 'Suspicious Flagged', value: k.suspicious_transactions.toLocaleString(), icon: AlertTriangle, color: 'text-risk-high' },
    { label: 'Confirmed Fraud', value: k.confirmed_fraud_cases.toLocaleString(), icon: ShieldAlert, color: 'text-risk-critical' },
    { label: 'Avg Risk Score', value: `${k.avg_risk_score}/100`, icon: DollarSign, color: 'text-risk-medium' },
    { label: 'Model Latency', value: `${k.avg_inference_latency_ms}ms`, icon: Clock, color: 'text-brand-accent' },
    { label: 'HITL Queue', value: `${k.awaiting_review} pending`, icon: GitBranch, color: 'text-brand' },
  ];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-bold text-ink">Security Command Center</h2>
          <p className="text-xs text-muted">
            Live database metrics • Source: <span className="font-mono text-brand-accent">{data.data_source_label}</span>
          </p>
        </div>
        <div className="flex items-center gap-1.5 bg-surface border border-line rounded-lg p-1">
          {[7, 30, 90].map((d) => (
            <button
              key={d}
              onClick={() => setDays(d)}
              className={`px-2.5 py-1 text-xs rounded-md font-medium transition ${
                days === d ? 'bg-brand text-white' : 'text-muted hover:text-ink'
              }`}
            >
              {d}d
            </button>
          ))}
        </div>
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-4">
        {kpiCards.map(({ label, value, icon: Icon, color }) => (
          <Card key={label} className="p-4 hover:border-brand/35 transition">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-medium text-muted">{label}</span>
              <Icon className={`w-4 h-4 ${color}`} />
            </div>
            <p className="text-xl font-bold tabular-nums text-ink mt-2">{value}</p>
          </Card>
        ))}
      </div>

      {/* Charts Row */}
      <div className="grid lg:grid-cols-3 gap-4">
        <Card className="lg:col-span-2 p-5">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-sm font-semibold text-ink">Transaction Volume & Flagged Fraud Trend</h3>
            <span className="text-[11px] text-muted">Alert rate: {k.fraud_alert_rate_pct}%</span>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data.trend}>
                <defs>
                  <linearGradient id="txGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3B82F6" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#3B82F6" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="flGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#EF4444" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#EF4444" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="date" tick={{ fill: 'var(--text-secondary)', fontSize: 11 }} />
                <YAxis tick={{ fill: 'var(--text-secondary)', fontSize: 11 }} />
                <Tooltip contentStyle={{ background: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', borderRadius: 8 }} />
                <Area type="monotone" dataKey="transactions" stroke="#3B82F6" fill="url(#txGrad)" strokeWidth={2} name="Transactions" />
                <Area type="monotone" dataKey="flagged" stroke="#EF4444" fill="url(#flGrad)" strokeWidth={2} name="High/Critical" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h3 className="text-sm font-semibold text-ink mb-4">Risk Tier Distribution</h3>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={data.risk_distribution} dataKey="count" nameKey="risk_tier" innerRadius={52} outerRadius={78} paddingAngle={3}>
                  {data.risk_distribution.map((entry) => (
                    <Cell key={entry.risk_tier} fill={TIER_COLORS[entry.risk_tier] || '#64748B'} />
                  ))}
                </Pie>
                <Tooltip contentStyle={{ background: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', borderRadius: 8 }} />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div className="grid grid-cols-2 gap-2 mt-2 text-xs">
            {data.risk_distribution.map((r) => (
              <div key={r.risk_tier} className="flex items-center justify-between px-2 py-1 rounded bg-elevated/60">
                <span className="capitalize flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full" style={{ background: TIER_COLORS[r.risk_tier] }} />
                  {r.risk_tier}
                </span>
                <span className="font-semibold tabular-nums">{r.count}</span>
              </div>
            ))}
          </div>
        </Card>
      </div>

      {/* Category Breakdown + Live Alerts */}
      <div className="grid lg:grid-cols-2 gap-4">
        <Card className="p-5">
          <h3 className="text-sm font-semibold text-ink mb-4">Volume & Risk by Transaction Type</h3>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.category_breakdown}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="type" tick={{ fill: 'var(--text-secondary)', fontSize: 11 }} />
                <YAxis tick={{ fill: 'var(--text-secondary)', fontSize: 11 }} />
                <Tooltip contentStyle={{ background: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', borderRadius: 8 }} />
                <Bar dataKey="count" fill="#3B82F6" radius={[4, 4, 0, 0]} name="Total" />
                <Bar dataKey="high_risk" fill="#EF4444" radius={[4, 4, 0, 0]} name="High/Critical" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-ink">Live Fraud Alerts</h3>
            <Link to="/fraud" className="text-xs text-brand hover:underline inline-flex items-center gap-1">
              View queue <ArrowRight className="w-3 h-3" />
            </Link>
          </div>
          <div className="space-y-2.5 overflow-y-auto max-h-56 pr-1">
            {data.live_alerts.map((a) => (
              <div key={a.id} className="p-3 rounded-lg bg-elevated/60 border border-line/70 flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <RiskBadge tier={a.severity} />
                    <span className="text-xs font-mono text-muted">{a.transaction_ref}</span>
                  </div>
                  <p className="text-xs font-medium text-ink mt-1 truncate">{a.title}</p>
                </div>
                <span className="text-sm font-bold tabular-nums text-ink shrink-0">{a.risk_score}</span>
              </div>
            ))}
          </div>
        </Card>
      </div>

      {/* Recent Transactions */}
      <Card className="p-5">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-semibold text-ink">Recent Transaction Activity</h3>
          <Link to="/transactions"><Button variant="ghost" size="sm">Open Explorer <ArrowRight className="w-3 h-3" /></Button></Link>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="text-muted border-b border-line">
              <tr>
                <th className="py-2 pr-3">Reference</th>
                <th className="py-2 pr-3">Account</th>
                <th className="py-2 pr-3">Type</th>
                <th className="py-2 pr-3 text-right">Amount</th>
                <th className="py-2 pr-3">Risk</th>
                <th className="py-2">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line/60">
              {data.recent_transactions.map((tx) => (
                <tr key={tx.id} className="hover:bg-elevated/40">
                  <td className="py-2.5 pr-3 font-mono text-ink">{tx.transaction_ref}</td>
                  <td className="py-2.5 pr-3 font-mono text-muted">{tx.account_id}</td>
                  <td className="py-2.5 pr-3">{tx.transaction_type}</td>
                  <td className="py-2.5 pr-3 text-right tabular-nums font-medium">${tx.amount.toLocaleString()}</td>
                  <td className="py-2.5 pr-3"><div className="flex items-center gap-2"><span className="tabular-nums font-semibold w-6">{tx.risk_score}</span><RiskBadge tier={tx.risk_tier} /></div></td>
                  <td className="py-2.5"><StatusBadge status={tx.status} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
