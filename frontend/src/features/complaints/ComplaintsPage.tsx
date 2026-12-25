import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip } from 'recharts';
import { MessageSquareText, Loader2, AlertTriangle } from 'lucide-react';
import { toast } from 'sonner';
import { apiRequest } from '../../services/api';
import { Button, Card, StatusBadge } from '../../components/ui';

interface ComplaintItem {
  id: number; complaint_ref: string; narrative: string; predicted_category: string;
  display_name: string; confidence_score: number; needs_manual_triage: number | boolean;
  class_probabilities: Record<string, number>; model_name: string; data_source: string;
  investigation_status: string;
}

export function ComplaintsPage() {
  const qc = useQueryClient();
  const [narrative, setNarrative] = useState('');
  const [latest, setLatest] = useState<ComplaintItem | null>(null);

  const { data: items = [] } = useQuery<ComplaintItem[]>({
    queryKey: ['complaints'],
    queryFn: () => apiRequest<ComplaintItem[]>('/complaints'),
  });

  const { data: stats } = useQuery<{ distribution: Array<{ category: string; count: number; avg_confidence: number }> }>({
    queryKey: ['complaint-stats'],
    queryFn: () => apiRequest('/complaints/stats'),
  });

  const submitMut = useMutation({
    mutationFn: () => apiRequest<ComplaintItem>('/complaints', { method: 'POST', body: JSON.stringify({ narrative }) }),
    onSuccess: (res) => {
      setLatest(res);
      setNarrative('');
      toast.success(`Classified as ${res.display_name} (${(res.confidence_score * 100).toFixed(1)}%)`);
      qc.invalidateQueries({ queryKey: ['complaints'] });
      qc.invalidateQueries({ queryKey: ['complaint-stats'] });
    },
    onError: (err) => toast.error(err instanceof Error ? err.message : 'Classification failed'),
  });

  return (
    <div className="space-y-5">
      <div className="grid lg:grid-cols-12 gap-5">
        <Card className="lg:col-span-6 p-5 space-y-4">
          <div className="flex items-center gap-2">
            <MessageSquareText className="w-4 h-4 text-brand" />
            <h2 className="text-sm font-bold text-ink">Real-Time Complaint Classification</h2>
          </div>
          <textarea
            rows={4}
            value={narrative}
            onChange={(e) => setNarrative(e.target.value)}
            placeholder="Paste a consumer complaint narrative (e.g., 'Someone used my stolen card for unauthorized overseas purchases...')"
            className="w-full rounded-lg bg-canvas border border-line p-3 text-sm text-ink focus:outline-none focus:ring-2 focus:ring-brand/40"
          />
          <Button onClick={() => submitMut.mutate()} disabled={submitMut.isPending || narrative.trim().length < 12}>
            {submitMut.isPending && <Loader2 className="w-4 h-4 animate-spin" />} Classify Complaint
          </Button>
          {latest && (
            <div className="p-4 rounded-lg bg-elevated/70 border border-line space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <p className="text-xs text-muted">Predicted Category ({latest.model_name})</p>
                  <p className="text-sm font-bold text-ink">{latest.display_name}</p>
                </div>
                <span className="text-lg font-bold tabular-nums text-brand-accent">{(latest.confidence_score * 100).toFixed(1)}%</span>
              </div>
              {Boolean(latest.needs_manual_triage) && (
                <div className="flex items-center gap-2 text-xs text-risk-medium">
                  <AlertTriangle className="w-3.5 h-3.5" /> Low confidence (&lt; 55%) — routed for manual triage.
                </div>
              )}
              <div className="space-y-1.5">
                {Object.entries(latest.class_probabilities || {}).map(([cat, prob]) => (
                  <div key={cat} className="text-[11px]">
                    <div className="flex justify-between font-mono mb-0.5">
                      <span className="text-muted">{cat}</span>
                      <span className="tabular-nums">{(prob * 100).toFixed(1)}%</span>
                    </div>
                    <div className="h-1.5 rounded-full bg-canvas overflow-hidden">
                      <div className="h-full bg-brand rounded-full" style={{ width: `${Math.max(2, prob * 100)}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </Card>

        <Card className="lg:col-span-6 p-5">
          <h3 className="text-sm font-bold text-ink mb-4">Complaint Category Distribution</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={stats?.distribution || []}>
                <XAxis dataKey="category" hide />
                <YAxis tick={{ fill: 'var(--text-secondary)', fontSize: 11 }} />
                <Tooltip contentStyle={{ background: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', borderRadius: 8 }} />
                <Bar dataKey="count" fill="#14B8A6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="grid grid-cols-2 gap-2 mt-3 text-[11px]">
            {(stats?.distribution || []).map((d) => (
              <div key={d.category} className="flex justify-between px-2 py-1 rounded bg-elevated/60">
                <span className="truncate font-mono text-muted">{d.category}</span>
                <span className="font-semibold tabular-nums ml-2">{d.count}</span>
              </div>
            ))}
          </div>
        </Card>
      </div>

      <Card className="p-5">
        <h3 className="text-sm font-bold text-ink mb-3">Complaint History ({items.length})</h3>
        <div className="space-y-2.5 max-h-96 overflow-y-auto">
          {items.map((c) => (
            <div key={c.id} className="p-3 rounded-lg bg-elevated/40 border border-line text-xs space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="font-mono text-brand-accent">{c.complaint_ref}</span>
                  <span className="font-semibold text-ink">{c.display_name}</span>
                  <StatusBadge status={c.investigation_status} />
                </div>
                <span className="tabular-nums font-semibold">{(c.confidence_score * 100).toFixed(1)}% conf</span>
              </div>
              <p className="text-muted line-clamp-2">{c.narrative}</p>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
