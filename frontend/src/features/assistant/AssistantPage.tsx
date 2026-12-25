import React, { useRef, useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Bot,
  Send,
  Square,
  Plus,
  Copy,
  ThumbsUp,
  ThumbsDown,
  ChevronDown,
  ChevronUp,
  Trash2,
  ShieldAlert,
} from 'lucide-react';
import { toast } from 'sonner';
import { API_BASE, apiRequest } from '../../services/api';
import { store } from '../../store';
import { Button, Card, Input } from '../../components/ui';
import type { Citation } from '../../types';

const SUGGESTED_PROMPTS = [
  'What is consumer liability if a lost debit card is reported within 2 business days?',
  'When must a Suspicious Activity Report (SAR) be escalated?',
  'What database permissions can the AI Transaction Agent use?',
  'What happens when complaint classifier confidence is below 0.55?',
];

interface ChatMsg {
  id?: number;
  role: 'user' | 'assistant';
  content: string;
  citations?: Citation[];
  llm_provider?: string;
  latency_ms?: number;
  guardrail_blocked?: boolean;
}

interface SessionItem {
  id: number;
  title: string;
  message_count: number;
}

export function AssistantPage() {
  const qc = useQueryClient();
  const [sessionId, setSessionId] = useState<number | null>(null);
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [input, setInput] = useState('');
  const [docType, setDocType] = useState('');
  const [streaming, setStreaming] = useState(false);
  const [expandedCitations, setExpandedCitations] = useState<Record<string, boolean>>({});
  const abortRef = useRef<AbortController | null>(null);

  const { data: sessions = [] } = useQuery<SessionItem[]>({
    queryKey: ['chat-sessions'],
    queryFn: () => apiRequest<SessionItem[]>('/assistant/sessions'),
  });

  const loadSession = async (id: number) => {
    setSessionId(id);
    const data = await apiRequest<{ messages: ChatMsg[] }>(`/assistant/sessions/${id}`);
    setMessages(data.messages);
  };

  const deleteSess = useMutation({
    mutationFn: (id: number) => apiRequest(`/assistant/sessions/${id}`, { method: 'DELETE' }),
    onSuccess: (_, id) => {
      if (sessionId === id) { setSessionId(null); setMessages([]); }
      qc.invalidateQueries({ queryKey: ['chat-sessions'] });
    },
  });

  const sendFeedback = (msgId: number | undefined, feedback: 'up' | 'down') => {
    if (!msgId) return;
    apiRequest(`/assistant/messages/${msgId}/feedback`, { method: 'POST', body: JSON.stringify({ feedback }) })
      .then(() => toast.success('Feedback saved'));
  };

  const sendPrompt = async (promptText?: string) => {
    const query = (promptText ?? input).trim();
    if (!query || streaming) return;
    setInput('');
    setMessages((prev) => [...prev, { role: 'user', content: query }, { role: 'assistant', content: '', citations: [] }]);
    setStreaming(true);

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      const token = store.getState().auth.accessToken;
      const res = await fetch(`${API_BASE}/assistant/chat/stream`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: JSON.stringify({ session_id: sessionId, query, doc_type: docType || null }),
        signal: ctrl.signal,
      });
      if (!res.ok || !res.body) throw new Error('Streaming request failed');

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() || '';
        for (const ev of events) {
          if (!ev.startsWith('data: ')) continue;
          const payload = JSON.parse(ev.slice(6));
          if (payload.event === 'meta') {
            setSessionId(payload.session_id);
            setMessages((prev) => {
              const copy = [...prev];
              copy[copy.length - 1] = {
                ...copy[copy.length - 1],
                id: payload.message_id,
                citations: payload.citations,
                guardrail_blocked: payload.guardrail_blocked,
              };
              return copy;
            });
          } else if (payload.event === 'token') {
            setMessages((prev) => {
              const copy = [...prev];
              copy[copy.length - 1] = {
                ...copy[copy.length - 1],
                content: copy[copy.length - 1].content + payload.data,
              };
              return copy;
            });
          } else if (payload.event === 'done') {
            setMessages((prev) => {
              const copy = [...prev];
              copy[copy.length - 1] = {
                ...copy[copy.length - 1],
                llm_provider: payload.llm_provider,
                latency_ms: payload.latency_ms,
              };
              return copy;
            });
            qc.invalidateQueries({ queryKey: ['chat-sessions'] });
          }
        }
      }
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        toast.error(err instanceof Error ? err.message : 'Assistant error');
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  };

  return (
    <div className="grid lg:grid-cols-12 gap-4 h-[calc(100vh-8.5rem)] min-h-[540px]">
      {/* Session Sidebar */}
      <Card className="lg:col-span-3 p-3 flex flex-col overflow-hidden">
        <Button size="sm" className="w-full mb-3" onClick={() => { setSessionId(null); setMessages([]); }}>
          <Plus className="w-3.5 h-3.5" /> New Policy Chat
        </Button>
        <div className="flex-1 overflow-y-auto space-y-1.5">
          {sessions.map((s) => (
            <div
              key={s.id}
              onClick={() => loadSession(s.id)}
              className={`group flex items-center justify-between gap-2 p-2.5 rounded-lg text-xs cursor-pointer transition ${
                sessionId === s.id ? 'bg-brand/12 text-brand border border-brand/25' : 'hover:bg-elevated text-ink'
              }`}
            >
              <span className="truncate font-medium">{s.title}</span>
              <button
                onClick={(e) => { e.stopPropagation(); deleteSess.mutate(s.id); }}
                className="opacity-0 group-hover:opacity-100 text-muted hover:text-risk-critical"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          ))}
        </div>
      </Card>

      {/* Main Chat Panel */}
      <Card className="lg:col-span-9 flex flex-col overflow-hidden">
        <div className="px-4 py-3 border-b border-line flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Bot className="w-4 h-4 text-brand-accent" />
            <span className="text-sm font-bold text-ink">Financial Policy RAG Assistant</span>
          </div>
          <select
            value={docType}
            onChange={(e) => setDocType(e.target.value)}
            className="rounded-lg bg-canvas border border-line px-2.5 py-1 text-xs text-ink"
          >
            <option value="">All Policy Types</option>
            <option value="regulation">Regulation (Reg E)</option>
            <option value="compliance">Compliance (AML/KYC)</option>
            <option value="operations">Operations (Chargebacks)</option>
            <option value="security">Security (PCI-DSS)</option>
            <option value="policy">HITL Policy</option>
          </select>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-center max-w-xl mx-auto space-y-5">
              <div className="w-12 h-12 rounded-2xl bg-brand/12 text-brand flex items-center justify-center">
                <Bot className="w-6 h-6" />
              </div>
              <div>
                <h3 className="text-base font-bold text-ink">Ask grounded questions about financial policy</h3>
                <p className="text-xs text-muted mt-1">
                  Every response cites retrieved policy excerpts with prompt-injection & hallucination guardrails.
                </p>
              </div>
              <div className="grid sm:grid-cols-2 gap-2.5 w-full">
                {SUGGESTED_PROMPTS.map((p) => (
                  <button
                    key={p}
                    onClick={() => sendPrompt(p)}
                    className="text-left p-3 rounded-lg bg-elevated/60 hover:bg-elevated border border-line text-xs text-ink transition"
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m, idx) => (
              <div key={idx} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                <div
                  className={`max-w-[85%] rounded-xl px-4 py-3 text-xs leading-relaxed space-y-2.5 ${
                    m.role === 'user'
                      ? 'bg-brand text-white'
                      : m.guardrail_blocked
                      ? 'bg-risk-critical/10 border border-risk-critical/30 text-ink'
                      : 'bg-elevated/70 border border-line text-ink'
                  }`}
                >
                  {m.guardrail_blocked && (
                    <div className="flex items-center gap-1.5 text-risk-critical font-semibold">
                      <ShieldAlert className="w-3.5 h-3.5" /> Security Guardrail Triggered
                    </div>
                  )}
                  <div className="whitespace-pre-wrap">{m.content || (streaming && idx === messages.length - 1 ? 'Thinking...' : '')}</div>

                  {m.role === 'assistant' && m.citations && m.citations.length > 0 && (
                    <div className="pt-2 border-t border-line/70 space-y-1.5">
                      <p className="text-[10px] font-semibold uppercase tracking-wide text-muted">Source Citations</p>
                      {m.citations.map((c) => {
                        const key = `${idx}-${c.index}`;
                        const open = Boolean(expandedCitations[key]);
                        return (
                          <div key={key} className="rounded-lg bg-surface border border-line/80 px-2.5 py-1.5">
                            <button
                              onClick={() => setExpandedCitations((p) => ({ ...p, [key]: !open }))}
                              className="w-full flex items-center justify-between text-left gap-2"
                            >
                              <span className="font-medium text-ink truncate">
                                [{c.index}] {c.title} — <span className="text-muted">{c.section_title}</span>
                              </span>
                              <span className="flex items-center gap-1 text-[10px] font-mono text-brand-accent shrink-0">
                                {c.score.toFixed(2)} {open ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                              </span>
                            </button>
                            {open && <p className="text-[11px] text-muted mt-1.5 whitespace-pre-wrap">{c.excerpt}</p>}
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {m.role === 'assistant' && m.content && (
                    <div className="flex items-center justify-between pt-1 text-[10px] text-muted">
                      <span className="font-mono">{m.llm_provider || 'streaming'} {m.latency_ms ? `• ${m.latency_ms}ms` : ''}</span>
                      <div className="flex items-center gap-1.5">
                        <button onClick={() => { navigator.clipboard.writeText(m.content); toast.success('Copied'); }} className="hover:text-ink"><Copy className="w-3 h-3" /></button>
                        <button onClick={() => sendFeedback(m.id, 'up')} className="hover:text-risk-low"><ThumbsUp className="w-3 h-3" /></button>
                        <button onClick={() => sendFeedback(m.id, 'down')} className="hover:text-risk-critical"><ThumbsDown className="w-3 h-3" /></button>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            ))
          )}
        </div>

        <form
          onSubmit={(e) => { e.preventDefault(); sendPrompt(); }}
          className="p-3 border-t border-line flex items-center gap-2"
        >
          <Input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask about Regulation E, AML/SAR timelines, chargebacks, or security policy..."
            disabled={streaming}
          />
          {streaming ? (
            <Button type="button" variant="danger" onClick={() => abortRef.current?.abort()}>
              <Square className="w-3.5 h-3.5" /> Stop
            </Button>
          ) : (
            <Button type="submit" disabled={!input.trim()}>
              <Send className="w-3.5 h-3.5" /> Send
            </Button>
          )}
        </form>
      </Card>
    </div>
  );
}
