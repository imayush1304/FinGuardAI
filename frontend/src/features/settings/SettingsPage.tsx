import React, { useEffect, useState } from 'react';
import { useDispatch, useSelector } from 'react-redux';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Settings as SettingsIcon, Save, ShieldCheck } from 'lucide-react';
import { toast } from 'sonner';
import { apiRequest } from '../../services/api';
import { RootState, setTheme, updateUser } from '../../store';
import { Button, Card, Input } from '../../components/ui';
import type { UserProfile } from '../../types';

export function SettingsPage() {
  const dispatch = useDispatch();
  const qc = useQueryClient();
  const user = useSelector((s: RootState) => s.auth.user);
  const theme = useSelector((s: RootState) => s.ui.theme);
  const [fullName, setFullName] = useState(user?.full_name || '');
  const [thresholds, setThresholds] = useState({ medium: 0.35, high: 0.7, critical: 0.88 });

  const { data: sysSettings } = useQuery<Record<string, { value: Record<string, number> }>>({
    queryKey: ['system-settings'],
    queryFn: () => apiRequest('/settings'),
  });

  const { data: users = [] } = useQuery<UserProfile[]>({
    queryKey: ['admin-users'],
    queryFn: () => apiRequest<UserProfile[]>('/users'),
    enabled: user?.role === 'admin',
  });

  useEffect(() => {
    const rt = sysSettings?.risk_thresholds?.value;
    if (rt) setThresholds({ medium: rt.medium ?? 0.35, high: rt.high ?? 0.7, critical: rt.critical ?? 0.88 });
  }, [sysSettings]);

  const saveProfile = useMutation({
    mutationFn: () => apiRequest<UserProfile>('/auth/me', { method: 'PATCH', body: JSON.stringify({ full_name: fullName, theme_preference: theme }) }),
    onSuccess: (u) => { dispatch(updateUser(u)); toast.success('Profile updated'); },
  });

  const saveThresholds = useMutation({
    mutationFn: () => apiRequest('/settings/risk_thresholds', { method: 'PATCH', body: JSON.stringify({ value: thresholds }) }),
    onSuccess: () => { toast.success('Risk thresholds updated'); qc.invalidateQueries({ queryKey: ['system-settings'] }); },
    onError: (err) => toast.error(err instanceof Error ? err.message : 'Admin permission required'),
  });

  return (
    <div className="space-y-5 max-w-4xl">
      <div className="flex items-center gap-2">
        <SettingsIcon className="w-4 h-4 text-brand" />
        <h2 className="text-lg font-bold text-ink">Settings, Thresholds & RBAC</h2>
      </div>

      <Card className="p-5 space-y-4">
        <h3 className="text-sm font-semibold text-ink">Profile & Theme Preference</h3>
        <div className="grid sm:grid-cols-2 gap-4 text-xs">
          <div>
            <label className="text-muted block mb-1">Full Name</label>
            <Input value={fullName} onChange={(e) => setFullName(e.target.value)} />
          </div>
          <div>
            <label className="text-muted block mb-1">Theme</label>
            <div className="flex gap-2">
              {(['dark', 'light'] as const).map((t) => (
                <Button key={t} variant={theme === t ? 'primary' : 'secondary'} size="sm" onClick={() => dispatch(setTheme(t))} className="capitalize">
                  {t} Mode
                </Button>
              ))}
            </div>
          </div>
        </div>
        <Button size="sm" onClick={() => saveProfile.mutate()}><Save className="w-3.5 h-3.5" /> Save Profile</Button>
      </Card>

      <Card className="p-5 space-y-4">
        <h3 className="text-sm font-semibold text-ink">Configurable Fraud Alert Thresholds</h3>
        <div className="grid grid-cols-3 gap-3 text-xs">
          {(['medium', 'high', 'critical'] as const).map((k) => (
            <div key={k}>
              <label className="text-muted capitalize block mb-1">{k} Tier</label>
              <Input
                type="number"
                step="0.01"
                min="0.05"
                max="0.99"
                value={thresholds[k]}
                onChange={(e) => setThresholds({ ...thresholds, [k]: Number(e.target.value) })}
                disabled={user?.role !== 'admin'}
              />
            </div>
          ))}
        </div>
        {user?.role === 'admin' ? (
          <Button size="sm" onClick={() => saveThresholds.mutate()}><Save className="w-3.5 h-3.5" /> Save Thresholds</Button>
        ) : (
          <p className="text-xs text-muted">Only Administrators can modify system alert thresholds.</p>
        )}
      </Card>

      {user?.role === 'admin' && (
        <Card className="p-5 space-y-3">
          <div className="flex items-center gap-2"><ShieldCheck className="w-4 h-4 text-brand-accent" /><h3 className="text-sm font-semibold text-ink">Role & User Management</h3></div>
          <div className="space-y-2 text-xs">
            {users.map((u) => (
              <div key={u.id} className="flex items-center justify-between p-3 rounded-lg bg-elevated/50 border border-line">
                <div>
                  <p className="font-semibold text-ink">{u.full_name}</p>
                  <p className="text-muted font-mono text-[11px]">{u.email}</p>
                </div>
                <span className="px-2 py-0.5 rounded uppercase font-semibold text-[10px] bg-brand/15 text-brand">{u.role}</span>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
