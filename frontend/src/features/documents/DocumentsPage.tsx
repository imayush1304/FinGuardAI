import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { FileText, Upload, Trash2, Search } from 'lucide-react';
import { toast } from 'sonner';
import { apiRequest } from '../../services/api';
import { Button, Card, Input, StatusBadge } from '../../components/ui';

interface DocItem {
  id: number; doc_id: string; title: string; original_filename: string;
  doc_type: string; source_org: string; effective_year: number | null;
  file_size_bytes: number; chunk_count: number; status: string;
}

export function DocumentsPage() {
  const qc = useQueryClient();
  const [title, setTitle] = useState('');
  const [docType, setDocType] = useState('policy');
  const [textContent, setTextContent] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [searchHits, setSearchHits] = useState<Array<{ title: string; section_title: string; score: number; content: string }>>([]);

  const { data: docs = [] } = useQuery<DocItem[]>({
    queryKey: ['documents'],
    queryFn: () => apiRequest<DocItem[]>('/documents'),
  });

  const { data: stats } = useQuery<{ document_count: number; chunk_count: number; embedding_backend: string; index_backend: string; embedding_dim: number }>({
    queryKey: ['document-stats'],
    queryFn: () => apiRequest('/documents/stats'),
  });

  const uploadMut = useMutation({
    mutationFn: () =>
      apiRequest('/documents/upload', {
        method: 'POST',
        body: JSON.stringify({
          filename: `${(title || 'policy').toLowerCase().replace(/[^a-z0-9]+/g, '_')}.md`,
          title: title || 'Custom Financial Policy',
          doc_type: docType,
          content_text: textContent,
        }),
      }),
    onSuccess: () => {
      setTitle(''); setTextContent('');
      toast.success('Document indexed into vector store');
      qc.invalidateQueries({ queryKey: ['documents'] });
      qc.invalidateQueries({ queryKey: ['document-stats'] });
    },
    onError: (err) => toast.error(err instanceof Error ? err.message : 'Upload failed'),
  });

  const deleteMut = useMutation({
    mutationFn: (docId: string) => apiRequest(`/documents/${docId}`, { method: 'DELETE' }),
    onSuccess: () => {
      toast.success('Document removed & index rebuilt');
      qc.invalidateQueries({ queryKey: ['documents'] });
      qc.invalidateQueries({ queryKey: ['document-stats'] });
    },
  });

  const runSearch = async () => {
    if (!searchQuery.trim()) return;
    const res = await apiRequest<{ results: Array<{ title: string; section_title: string; score: number; content: string }> }>('/documents/search', {
      method: 'POST',
      body: JSON.stringify({ query: searchQuery, top_k: 4 }),
    });
    setSearchHits(res.results);
  };

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          ['Indexed Documents', stats?.document_count ?? docs.length],
          ['Total Chunks', stats?.chunk_count ?? 0],
          ['Embedding Backend', stats?.embedding_backend ?? '—'],
          ['Index Backend', stats?.index_backend ?? '—'],
        ].map(([k, v]) => (
          <Card key={String(k)} className="p-4">
            <p className="text-[11px] text-muted">{k}</p>
            <p className="text-sm font-bold font-mono text-ink mt-1 truncate">{String(v)}</p>
          </Card>
        ))}
      </div>

      <div className="grid lg:grid-cols-2 gap-5">
        <Card className="p-5 space-y-3">
          <div className="flex items-center gap-2"><Upload className="w-4 h-4 text-brand" /><h3 className="text-sm font-bold">Add Policy Document to RAG</h3></div>
          <Input placeholder="Policy title (e.g., UPI Instant Refund Guidelines)" value={title} onChange={(e) => setTitle(e.target.value)} />
          <select value={docType} onChange={(e) => setDocType(e.target.value)} className="w-full rounded-lg bg-canvas border border-line px-3 py-2 text-xs">
            {['policy', 'regulation', 'compliance', 'operations', 'security'].map((t) => <option key={t}>{t}</option>)}
          </select>
          <textarea
            rows={4}
            placeholder="Paste Markdown or plain-text policy clauses here..."
            value={textContent}
            onChange={(e) => setTextContent(e.target.value)}
            className="w-full rounded-lg bg-canvas border border-line p-3 text-xs text-ink"
          />
          <Button onClick={() => uploadMut.mutate()} disabled={uploadMut.isPending || textContent.trim().length < 20}>
            <Upload className="w-3.5 h-3.5" /> Index Document
          </Button>
        </Card>

        <Card className="p-5 space-y-3">
          <div className="flex items-center gap-2"><Search className="w-4 h-4 text-brand-accent" /><h3 className="text-sm font-bold">Retrieval Testing Workbench</h3></div>
          <div className="flex gap-2">
            <Input placeholder="Test semantic query..." value={searchQuery} onChange={(e) => setSearchQuery(e.target.value)} />
            <Button variant="secondary" onClick={runSearch}>Search</Button>
          </div>
          <div className="space-y-2 max-h-60 overflow-y-auto">
            {searchHits.map((h, i) => (
              <div key={i} className="p-2.5 rounded-lg bg-elevated/60 border border-line text-xs">
                <div className="flex justify-between">
                  <span className="font-semibold text-ink truncate">{h.title} — {h.section_title}</span>
                  <span className="font-mono text-brand-accent ml-2">{h.score.toFixed(3)}</span>
                </div>
                <p className="text-muted text-[11px] mt-1 line-clamp-2">{h.content}</p>
              </div>
            ))}
          </div>
        </Card>
      </div>

      <Card className="p-5">
        <h3 className="text-sm font-bold mb-3">Knowledge Base Library ({docs.length})</h3>
        <div className="space-y-2">
          {docs.map((d) => (
            <div key={d.doc_id} className="p-3 rounded-lg bg-elevated/40 border border-line flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="flex items-center gap-3 min-w-0">
                <FileText className="w-4 h-4 text-brand shrink-0" />
                <div className="min-w-0">
                  <p className="font-semibold text-ink truncate">{d.title}</p>
                  <p className="text-muted font-mono text-[10px]">{d.original_filename} • {d.doc_type} • {d.chunk_count} chunks</p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <StatusBadge status={d.status} />
                <Button variant="ghost" size="sm" onClick={() => deleteMut.mutate(d.doc_id)}>
                  <Trash2 className="w-3.5 h-3.5 text-risk-critical" />
                </Button>
              </div>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
