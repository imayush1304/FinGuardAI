import React from 'react';
import { ShieldCheck, AlertTriangle, AlertOctagon, CheckCircle2 } from 'lucide-react';
import type { RiskTier } from '../../types';

export function Button({
  variant = 'primary',
  size = 'md',
  className = '',
  children,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger';
  size?: 'sm' | 'md' | 'lg';
}) {
  const base =
    'inline-flex items-center justify-center gap-2 rounded-lg font-medium transition-all duration-150 focus:outline-none focus:ring-2 focus:ring-brand/40 disabled:opacity-50 disabled:cursor-not-allowed active:scale-[0.98]';
  const variants = {
    primary: 'bg-brand text-white hover:bg-brand-hover shadow-sm',
    secondary: 'bg-elevated text-ink border border-line hover:bg-surface',
    ghost: 'text-muted hover:text-ink hover:bg-elevated',
    danger: 'bg-risk-critical/15 text-risk-critical border border-risk-critical/30 hover:bg-risk-critical/25',
  };
  const sizes = {
    sm: 'px-3 py-1.5 text-xs',
    md: 'px-4 py-2 text-sm',
    lg: 'px-5 py-2.5 text-sm',
  };
  return (
    <button className={`${base} ${variants[variant]} ${sizes[size]} ${className}`} {...props}>
      {children}
    </button>
  );
}

export function Card({ className = '', children }: { className?: string; children: React.ReactNode }) {
  return (
    <div className={`rounded-xl bg-surface border border-line shadow-sm ${className}`}>
      {children}
    </div>
  );
}

export function RiskBadge({ tier }: { tier?: string | null }) {
  const t = (tier || 'low').toLowerCase() as RiskTier;
  const styles: Record<string, { cls: string; icon: React.ReactNode; label: string }> = {
    low: { cls: 'bg-risk-low/12 text-risk-low border-risk-low/25', icon: <CheckCircle2 className="w-3 h-3" />, label: 'Low' },
    medium: { cls: 'bg-risk-medium/12 text-risk-medium border-risk-medium/25', icon: <AlertTriangle className="w-3 h-3" />, label: 'Medium' },
    high: { cls: 'bg-risk-high/12 text-risk-high border-risk-high/25', icon: <AlertTriangle className="w-3 h-3" />, label: 'High' },
    critical: { cls: 'bg-risk-critical/12 text-risk-critical border-risk-critical/25', icon: <AlertOctagon className="w-3 h-3" />, label: 'Critical' },
  };
  const info = styles[t] || styles.low;
  return (
    <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium border ${info.cls}`}>
      {info.icon}
      {info.label}
    </span>
  );
}

export function StatusBadge({ status }: { status?: string | null }) {
  const s = (status || 'cleared').toLowerCase();
  const map: Record<string, string> = {
    cleared: 'bg-risk-low/12 text-risk-low border-risk-low/25',
    approved: 'bg-risk-low/12 text-risk-low border-risk-low/25',
    resolved: 'bg-risk-low/12 text-risk-low border-risk-low/25',
    completed: 'bg-risk-low/12 text-risk-low border-risk-low/25',
    indexed: 'bg-risk-low/12 text-risk-low border-risk-low/25',
    under_review: 'bg-risk-medium/12 text-risk-medium border-risk-medium/25',
    awaiting_review: 'bg-risk-medium/12 text-risk-medium border-risk-medium/25',
    investigating: 'bg-brand/15 text-brand border-brand/30',
    flagged: 'bg-risk-high/12 text-risk-high border-risk-high/25',
    open: 'bg-risk-high/12 text-risk-high border-risk-high/25',
    escalated: 'bg-risk-critical/12 text-risk-critical border-risk-critical/25',
    confirmed_fraud: 'bg-risk-critical/12 text-risk-critical border-risk-critical/25',
    dismissed: 'bg-elevated text-muted border-line',
    skipped: 'bg-elevated text-muted border-line',
  };
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium border capitalize ${map[s] || 'bg-elevated text-muted border-line'}`}>
      {s.replace(/_/g, ' ')}
    </span>
  );
}

export function Skeleton({ className = 'h-4 w-full' }: { className?: string }) {
  return <div className={`animate-pulse rounded-md bg-elevated ${className}`} />;
}

export function Input({ className = '', ...props }: React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={`w-full rounded-lg bg-canvas border border-line px-3 py-2 text-sm text-ink placeholder:text-muted/70 focus:outline-none focus:ring-2 focus:ring-brand/40 focus:border-brand transition ${className}`}
      {...props}
    />
  );
}

export function BrandMark({ size = 'md' }: { size?: 'sm' | 'md' }) {
  return (
    <div className="inline-flex items-center gap-2.5 select-none">
      <div className={`${size === 'sm' ? 'w-7 h-7' : 'w-8 h-8'} rounded-lg bg-gradient-to-br from-brand to-brand-accent flex items-center justify-center shadow-sm`}>
        <ShieldCheck className={`${size === 'sm' ? 'w-4 h-4' : 'w-4.5 h-4.5'} text-white`} />
      </div>
      <span className={`${size === 'sm' ? 'text-sm' : 'text-base'} font-bold tracking-tight text-ink`}>
        FinGuard <span className="text-brand-accent">AI</span>
      </span>
    </div>
  );
}
