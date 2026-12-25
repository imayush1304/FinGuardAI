import React, { useEffect, useState } from 'react';
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
import { useDispatch, useSelector } from 'react-redux';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  LayoutDashboard,
  ArrowLeftRight,
  ShieldAlert,
  MessageSquareText,
  Bot,
  GitBranch,
  BarChart3,
  FileText,
  Settings,
  Sun,
  Moon,
  Bell,
  LogOut,
  PanelLeftClose,
  PanelLeft,
  Menu,
  X,
} from 'lucide-react';
import { toast } from 'sonner';
import { clearSession, RootState, setWsConnected, toggleSidebar, toggleTheme } from '../../store';
import { apiRequest } from '../../services/api';
import { BrandMark, Button } from '../ui';

const NAV_ITEMS = [
  { to: '/dashboard', label: 'Overview', icon: LayoutDashboard },
  { to: '/transactions', label: 'Transactions', icon: ArrowLeftRight },
  { to: '/fraud', label: 'Fraud Detection', icon: ShieldAlert },
  { to: '/complaints', label: 'Complaints NLP', icon: MessageSquareText },
  { to: '/assistant', label: 'AI Assistant', icon: Bot },
  { to: '/investigations', label: 'Investigations', icon: GitBranch },
  { to: '/evaluation', label: 'Model Evaluation', icon: BarChart3 },
  { to: '/documents', label: 'Documents', icon: FileText },
  { to: '/settings', label: 'Settings', icon: Settings },
];

interface NotifResponse {
  unread_count: number;
  items: Array<{ id: number; title: string; message: string; severity: string; is_read: number; link_path?: string; created_at: string }>;
}

export function AppShell() {
  const dispatch = useDispatch();
  const navigate = useNavigate();
  const location = useLocation();
  const qc = useQueryClient();
  const { user, refreshToken } = useSelector((s: RootState) => s.auth);
  const { theme, sidebarCollapsed, wsConnected } = useSelector((s: RootState) => s.ui);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);

  const { data: notifData } = useQuery<NotifResponse>({
    queryKey: ['notifications'],
    queryFn: () => apiRequest<NotifResponse>('/notifications'),
    refetchInterval: 30_000,
  });

  const markAllRead = useMutation({
    mutationFn: () => apiRequest('/notifications/read-all', { method: 'POST' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['notifications'] }),
  });

  // Live WebSocket feed for real-time fraud alerts & agent execution events
  useEffect(() => {
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const wsUrl = import.meta.env.VITE_WS_URL || `${proto}://${window.location.host}/ws`;
    let ws: WebSocket | null = null;
    let closed = false;
    try {
      ws = new WebSocket(wsUrl);
      ws.onopen = () => dispatch(setWsConnected(true));
      ws.onclose = () => {
        if (!closed) dispatch(setWsConnected(false));
      };
      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.event === 'fraud_alert') {
            toast.warning(`Fraud Alert: ${msg.data.transaction_ref}`, {
              description: `Risk score ${msg.data.risk_score}/100 (${String(msg.data.risk_tier).toUpperCase()})`,
            });
            qc.invalidateQueries({ queryKey: ['notifications'] });
            qc.invalidateQueries({ queryKey: ['dashboard-overview'] });
            qc.invalidateQueries({ queryKey: ['fraud-alerts'] });
          } else if (msg.event === 'investigation_complete') {
            toast.info(`Investigation Ready: ${msg.data.case_ref}`, {
              description: 'Paused at awaiting_review for human approval.',
            });
            qc.invalidateQueries({ queryKey: ['investigations'] });
            qc.invalidateQueries({ queryKey: ['notifications'] });
          }
        } catch {
          /* ignore malformed frames */
        }
      };
    } catch {
      dispatch(setWsConnected(false));
    }
    return () => {
      closed = true;
      ws?.close();
    };
  }, [dispatch, qc]);

  const handleLogout = async () => {
    try {
      if (refreshToken) {
        await apiRequest('/auth/logout', { method: 'POST', body: JSON.stringify({ refresh_token: refreshToken }) });
      }
    } catch {
      /* ignore */
    }
    dispatch(clearSession());
    navigate('/login');
  };

  const activeTitle = NAV_ITEMS.find((n) => location.pathname.startsWith(n.to))?.label || 'Workspace';

  const sidebarContent = (
    <div className="flex h-full flex-col">
      <div className={`h-14 flex items-center ${sidebarCollapsed ? 'justify-center px-2' : 'justify-between px-4'} border-b border-line`}>
        <Link to="/dashboard" className="overflow-hidden">
          {sidebarCollapsed ? <BrandMark size="sm" /> : <BrandMark />}
        </Link>
        <button
          onClick={() => dispatch(toggleSidebar())}
          className="hidden lg:inline-flex p-1.5 rounded-md text-muted hover:text-ink hover:bg-elevated"
          aria-label="Toggle sidebar"
        >
          {sidebarCollapsed ? <PanelLeft className="w-4 h-4" /> : <PanelLeftClose className="w-4 h-4" />}
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto p-3 space-y-1">
        {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            onClick={() => setMobileOpen(false)}
            className={({ isActive }) =>
              `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                isActive
                  ? 'bg-brand/12 text-brand border border-brand/20'
                  : 'text-muted hover:text-ink hover:bg-elevated border border-transparent'
              } ${sidebarCollapsed ? 'justify-center px-2' : ''}`
            }
            title={sidebarCollapsed ? label : undefined}
          >
            <Icon className="w-4 h-4 shrink-0" />
            {!sidebarCollapsed && <span className="truncate">{label}</span>}
          </NavLink>
        ))}
      </nav>

      <div className="p-3 border-t border-line space-y-2">
        {!sidebarCollapsed && (
          <div className="rounded-lg bg-elevated/70 p-2.5">
            <p className="text-xs font-semibold text-ink truncate">{user?.full_name}</p>
            <div className="flex items-center justify-between mt-1">
              <span className="text-[11px] text-muted truncate">{user?.email}</span>
              <span className="px-1.5 py-0.5 rounded text-[10px] font-semibold uppercase bg-brand/15 text-brand">
                {user?.role}
              </span>
            </div>
          </div>
        )}
        <button
          onClick={handleLogout}
          className={`w-full flex items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium text-muted hover:text-risk-critical hover:bg-risk-critical/10 transition ${
            sidebarCollapsed ? 'justify-center px-2' : ''
          }`}
        >
          <LogOut className="w-4 h-4" />
          {!sidebarCollapsed && <span>Sign Out</span>}
        </button>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-canvas text-ink">
      {/* Desktop Sidebar */}
      <aside
        className={`hidden lg:flex flex-col shrink-0 border-r border-line bg-surface transition-all duration-200 sticky top-0 h-screen ${
          sidebarCollapsed ? 'w-[72px]' : 'w-[244px]'
        }`}
      >
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="fixed inset-0 bg-black/60" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-10 w-[256px] h-full bg-surface border-r border-line">
            <button
              className="absolute top-3 right-3 p-1.5 rounded-md text-muted hover:text-ink"
              onClick={() => setMobileOpen(false)}
            >
              <X className="w-4 h-4" />
            </button>
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 flex flex-col">
        <header className="sticky top-0 z-30 h-14 bg-surface/85 backdrop-blur-md border-b border-line px-4 lg:px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              className="lg:hidden p-1.5 rounded-md text-muted hover:text-ink hover:bg-elevated"
            >
              <Menu className="w-5 h-5" />
            </button>
            <h1 className="text-sm font-semibold text-ink">{activeTitle}</h1>
            <span className="hidden sm:inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] bg-elevated border border-line text-muted">
              <span className={`w-1.5 h-1.5 rounded-full ${wsConnected ? 'bg-risk-low animate-pulse' : 'bg-risk-medium'}`} />
              {wsConnected ? 'Live' : 'Polling'}
            </span>
          </div>

          <div className="flex items-center gap-2">
            <span className="hidden md:inline-block px-2 py-0.5 rounded text-[10px] font-medium bg-brand-accent/12 text-brand-accent border border-brand-accent/25">
              Decision-Support • Synthetic Demo Data
            </span>
            <button
              onClick={() => dispatch(toggleTheme())}
              className="p-2 rounded-lg text-muted hover:text-ink hover:bg-elevated transition"
              aria-label="Toggle theme"
            >
              {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>

            <div className="relative">
              <button
                onClick={() => setNotifOpen((v) => !v)}
                className="relative p-2 rounded-lg text-muted hover:text-ink hover:bg-elevated transition"
                aria-label="Notifications"
              >
                <Bell className="w-4 h-4" />
                {(notifData?.unread_count || 0) > 0 && (
                  <span className="absolute top-1.5 right-1.5 w-2 h-2 rounded-full bg-risk-critical" />
                )}
              </button>
              {notifOpen && (
                <div className="absolute right-0 mt-2 w-80 rounded-xl bg-surface border border-line shadow-xl overflow-hidden z-40">
                  <div className="flex items-center justify-between px-3 py-2.5 border-b border-line">
                    <span className="text-xs font-semibold">Notifications ({notifData?.unread_count || 0})</span>
                    <Button variant="ghost" size="sm" onClick={() => markAllRead.mutate()}>
                      Mark all read
                    </Button>
                  </div>
                  <div className="max-h-72 overflow-y-auto divide-y divide-line">
                    {(notifData?.items || []).length === 0 && (
                      <p className="p-4 text-xs text-muted text-center">All caught up.</p>
                    )}
                    {(notifData?.items || []).slice(0, 8).map((n) => (
                      <div
                        key={n.id}
                        className={`p-3 text-xs hover:bg-elevated/50 cursor-pointer ${!n.is_read ? 'bg-brand/5' : ''}`}
                        onClick={() => {
                          setNotifOpen(false);
                          if (n.link_path) navigate(n.link_path);
                        }}
                      >
                        <p className="font-medium text-ink">{n.title}</p>
                        <p className="text-muted mt-0.5 line-clamp-2">{n.message}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </header>

        <main className="flex-1 p-4 lg:p-6 max-w-[1440px] w-full mx-auto">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
