import React, { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useDispatch } from 'react-redux';
import { Eye, EyeOff, Loader2, ShieldCheck } from 'lucide-react';
import { toast } from 'sonner';
import { BrandMark, Button, Card, Input } from '../../components/ui';
import { apiRequest, warmUpBackend } from '../../services/api';
import { setSession } from '../../store';
import type { AuthSessionResponse } from '../../types';

function AuthShell({ title, subtitle, children }: { title: string; subtitle: string; children: React.ReactNode }) {
  return (
    <div className="min-h-screen grid lg:grid-cols-2 bg-canvas">
      <div className="hidden lg:flex flex-col justify-between p-12 border-r border-line bg-surface subtle-grid-bg">
        <Link to="/"><BrandMark /></Link>
        <div className="space-y-4 max-w-md">
          <h2 className="text-3xl font-bold tracking-tight text-ink">
            Explainable fraud defense built for modern risk teams.
          </h2>
          <p className="text-sm text-muted leading-relaxed">
            Monitor anomalies in real time, classify consumer complaints with Transformers, query cited
            regulations, and review structured multi-agent evidence before taking action.
          </p>
          <div className="flex items-center gap-2 text-xs text-brand-accent pt-2">
            <ShieldCheck className="w-4 h-4" />
            <span>Zero irreversible auto-blocks • Full RBAC audit trails</span>
          </div>
        </div>
        <p className="text-xs text-muted">FinGuard AI • Demo Environment (Public/Synthetic Data)</p>
      </div>
      <div className="flex items-center justify-center p-6">
        <div className="w-full max-w-md space-y-6">
          <div className="lg:hidden flex justify-center"><Link to="/"><BrandMark /></Link></div>
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-ink">{title}</h1>
            <p className="text-sm text-muted mt-1">{subtitle}</p>
          </div>
          <Card className="p-6">{children}</Card>
        </div>
      </div>
    </div>
  );
}

export function LoginPage() {
  const dispatch = useDispatch();
  const navigate = useNavigate();
  const [email, setEmail] = useState('admin@finguard.ai');
  const [password, setPassword] = useState('Admin@1234');
  const [showPw, setShowPw] = useState(false);
  const [loading, setLoading] = useState(false);

  // Wake up Render free-tier backend silently as soon as user lands on Sign In
  useEffect(() => {
    warmUpBackend();
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    try {
      const data = await apiRequest<AuthSessionResponse>('/auth/login', {
        method: 'POST',
        body: JSON.stringify({ email, password }),
      });
      dispatch(setSession({ user: data.user, accessToken: data.access_token, refreshToken: data.refresh_token }));
      toast.success(`Welcome back, ${data.user.full_name}`);
      navigate('/dashboard');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Login failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <AuthShell title="Sign in to FinGuard AI" subtitle="Enter your credentials or pick a seeded demo role.">
      <form onSubmit={handleSubmit} className="space-y-4">
        <div className="space-y-1.5">
          <label className="text-xs font-medium text-muted">Email Address</label>
          <Input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required />
        </div>
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <label className="text-xs font-medium text-muted">Password</label>
            <Link to="/forgot-password" className="text-xs text-brand hover:underline">Forgot password?</Link>
          </div>
          <div className="relative">
            <Input type={showPw ? 'text' : 'password'} value={password} onChange={(e) => setPassword(e.target.value)} required />
            <button
              type="button"
              onClick={() => setShowPw((v) => !v)}
              className="absolute right-2.5 top-2 text-muted hover:text-ink"
              aria-label="Toggle password visibility"
            >
              {showPw ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
            </button>
          </div>
        </div>
        <Button type="submit" className="w-full" disabled={loading}>
          {loading && <Loader2 className="w-4 h-4 animate-spin" />} Sign In
        </Button>

        <div className="pt-2 border-t border-line">
          <p className="text-[11px] text-muted mb-2">Quick-fill seeded RBAC accounts:</p>
          <div className="grid grid-cols-3 gap-2">
            {[
              ['Admin', 'admin@finguard.ai', 'Admin@1234'],
              ['Analyst', 'analyst@finguard.ai', 'Analyst@1234'],
              ['Viewer', 'viewer@finguard.ai', 'Viewer@1234'],
            ].map(([label, em, pw]) => (
              <Button
                key={label}
                type="button"
                variant="secondary"
                size="sm"
                onClick={() => {
                  setEmail(em);
                  setPassword(pw);
                }}
              >
                {label}
              </Button>
            ))}
          </div>
        </div>
        <p className="text-center text-xs text-muted pt-1">
          Need an account? <Link to="/register" className="text-brand hover:underline">Create one</Link>
        </p>
      </form>
    </AuthShell>
  );
}

export function RegisterPage() {
  const dispatch = useDispatch();
  const navigate = useNavigate();
  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPw, setShowPw] = useState(false);
  const [loading, setLoading] = useState(false);

  // Wake up Render free-tier backend silently as soon as user lands on Sign In
  useEffect(() => {
    warmUpBackend();
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (password.length < 8) {
      toast.error('Password must be at least 8 characters.');
      return;
    }
    setLoading(true);
    try {
      const data = await apiRequest<AuthSessionResponse>('/auth/register', {
        method: 'POST',
        body: JSON.stringify({ full_name: fullName, email, password }),
      });
      dispatch(setSession({ user: data.user, accessToken: data.access_token, refreshToken: data.refresh_token }));
      toast.success('Account created successfully!');
      navigate('/dashboard');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Registration failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <AuthShell title="Create your workspace account" subtitle="New accounts start with the Analyst role.">
      <form onSubmit={handleSubmit} className="space-y-4">
        <div className="space-y-1.5">
          <label className="text-xs font-medium text-muted">Full Name</label>
          <Input value={fullName} onChange={(e) => setFullName(e.target.value)} placeholder="Priya Sharma" required />
        </div>
        <div className="space-y-1.5">
          <label className="text-xs font-medium text-muted">Work Email</label>
          <Input type="email" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@company.com" required />
        </div>
        <div className="space-y-1.5">
          <label className="text-xs font-medium text-muted">Password (min 8 characters)</label>
          <div className="relative">
            <Input type={showPw ? 'text' : 'password'} value={password} onChange={(e) => setPassword(e.target.value)} required minLength={8} />
            <button type="button" onClick={() => setShowPw((v) => !v)} className="absolute right-2.5 top-2 text-muted hover:text-ink">
              {showPw ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
            </button>
          </div>
        </div>
        <Button type="submit" className="w-full" disabled={loading}>
          {loading && <Loader2 className="w-4 h-4 animate-spin" />} Create Account
        </Button>
        <p className="text-center text-xs text-muted">
          Already registered? <Link to="/login" className="text-brand hover:underline">Sign in</Link>
        </p>
      </form>
    </AuthShell>
  );
}

export function ForgotPasswordPage() {
  const [email, setEmail] = useState('');
  const [token, setToken] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    try {
      const res = await apiRequest<{ message: string; dev_reset_token?: string | null }>('/auth/forgot-password', {
        method: 'POST',
        body: JSON.stringify({ email }),
      });
      toast.success(res.message);
      setToken(res.dev_reset_token || null);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Request failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <AuthShell title="Forgot password" subtitle="Issue a password reset token for your account.">
      <form onSubmit={handleSubmit} className="space-y-4">
        <div className="space-y-1.5">
          <label className="text-xs font-medium text-muted">Account Email</label>
          <Input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required />
        </div>
        <Button type="submit" className="w-full" disabled={loading}>
          {loading && <Loader2 className="w-4 h-4 animate-spin" />} Send Reset Token
        </Button>
        {token && (
          <div className="rounded-lg bg-elevated p-3 border border-line text-xs space-y-1">
            <p className="text-brand-accent font-medium">Dev Mode Reset Token:</p>
            <p className="font-mono break-all text-ink">{token}</p>
            <Link to={`/reset-password?token=${encodeURIComponent(token)}`} className="text-brand hover:underline inline-block mt-1">
              Proceed to Reset Password →
            </Link>
          </div>
        )}
        <p className="text-center text-xs text-muted">
          <Link to="/login" className="text-brand hover:underline">Back to Sign In</Link>
        </p>
      </form>
    </AuthShell>
  );
}

export function ResetPasswordPage() {
  const navigate = useNavigate();
  const params = new URLSearchParams(window.location.search);
  const [resetToken, setResetToken] = useState(params.get('token') || '');
  const [newPassword, setNewPassword] = useState('');
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    try {
      await apiRequest('/auth/reset-password', {
        method: 'POST',
        body: JSON.stringify({ reset_token: resetToken, new_password: newPassword }),
      });
      toast.success('Password updated! Please sign in.');
      navigate('/login');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Reset failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <AuthShell title="Reset your password" subtitle="Paste your reset token and choose a strong new password.">
      <form onSubmit={handleSubmit} className="space-y-4">
        <div className="space-y-1.5">
          <label className="text-xs font-medium text-muted">Reset Token</label>
          <Input value={resetToken} onChange={(e) => setResetToken(e.target.value)} required className="font-mono text-xs" />
        </div>
        <div className="space-y-1.5">
          <label className="text-xs font-medium text-muted">New Password (min 8 chars)</label>
          <Input type="password" value={newPassword} onChange={(e) => setNewPassword(e.target.value)} required minLength={8} />
        </div>
        <Button type="submit" className="w-full" disabled={loading}>
          {loading && <Loader2 className="w-4 h-4 animate-spin" />} Update Password
        </Button>
      </form>
    </AuthShell>
  );
}
