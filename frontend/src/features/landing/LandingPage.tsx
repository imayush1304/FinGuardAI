import React from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { useDispatch, useSelector } from 'react-redux';
import {
  ShieldAlert,
  BrainCircuit,
  Bot,
  GitBranch,
  BarChart3,
  Lock,
  ArrowRight,
  CheckCircle2,
  Sun,
  Moon,
  Sparkles,
  Database,
} from 'lucide-react';
import { BrandMark, Button, Card } from '../../components/ui';
import { RootState, toggleTheme } from '../../store';

const FEATURES = [
  { icon: ShieldAlert, title: 'ML & Deep Learning Fraud Scoring', desc: 'Compares Logistic Regression, Random Forest, XGBoost & PyTorch ANN with real PR-AUC tuning and sub-ms scoring latency.' },
  { icon: BrainCircuit, title: 'Explainable AI (SHAP / Attribution)', desc: 'Decomposes every risk score into top fraud drivers and protective factors so analysts trust every alert.' },
  { icon: Bot, title: 'Guarded Financial Policy RAG', desc: 'Retrieves Reg E, AML/KYC, PCI-DSS & Chargeback clauses with inline citations, prompt-injection blocking & streaming answers.' },
  { icon: GitBranch, title: '5-Agent Investigation Graph', desc: 'Coordinates Transaction (read-only SQL), Fraud, Complaint, Policy & Investigation agents — stopping strictly at HITL approval.' },
  { icon: BarChart3, title: 'Honest Model Evaluation', desc: 'Tracks ROC/PR curves, confusion matrices, retrieval Recall@K / MRR, faithfulness, latency & experiment history.' },
  { icon: Lock, title: 'Least-Privilege Security', desc: 'JWT rotation, RBAC (`admin`/`analyst`/`viewer`), read-only SQL allow-lists, upload checks & zero auto-blocking.' },
];

const STACK = ['Python', 'FastAPI', 'PyTorch', 'XGBoost', 'DistilBERT', 'SHAP', 'FAISS', 'LangGraph', 'MySQL 8', 'Redis', 'React', 'TypeScript', 'Tailwind', 'Docker'];

export function LandingPage() {
  const dispatch = useDispatch();
  const theme = useSelector((s: RootState) => s.ui.theme);

  return (
    <div className="min-h-screen bg-canvas text-ink subtle-grid-bg">
      {/* Navbar */}
      <header className="sticky top-0 z-30 border-b border-line bg-surface/80 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
          <BrandMark />
          <nav className="hidden md:flex items-center gap-6 text-sm text-muted">
            <a href="#capabilities" className="hover:text-ink transition">Capabilities</a>
            <a href="#workflow" className="hover:text-ink transition">Agent Workflow</a>
            <a href="#stack" className="hover:text-ink transition">Tech Stack</a>
          </nav>
          <div className="flex items-center gap-2.5">
            <button onClick={() => dispatch(toggleTheme())} className="p-2 rounded-lg text-muted hover:text-ink hover:bg-elevated">
              {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
            <Link to="/login">
              <Button variant="ghost" size="sm">Sign In</Button>
            </Link>
            <Link to="/register">
              <Button size="sm">Get Started <ArrowRight className="w-3.5 h-3.5" /></Button>
            </Link>
          </div>
        </div>
      </header>

      {/* Hero */}
      <section className="max-w-7xl mx-auto px-6 pt-16 pb-20 lg:pt-24">
        <div className="grid lg:grid-cols-12 gap-12 items-center">
          <motion.div
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45 }}
            className="lg:col-span-6 space-y-6"
          >
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-brand/12 text-brand border border-brand/25">
              <Sparkles className="w-3.5 h-3.5" /> Decision-Support Fintech AI Platform
            </span>
            <h1 className="text-4xl sm:text-5xl font-extrabold tracking-tight leading-[1.08]">
              Detect payment fraud with{' '}
              <span className="bg-gradient-to-r from-brand to-brand-accent bg-clip-text text-transparent">
                explainable multi-agent AI.
              </span>
            </h1>
            <p className="text-base text-muted leading-relaxed max-w-xl">
              FinGuard AI unifies imbalanced ML/DL fraud scoring, Transformer complaint triage, cited
              financial policy RAG, and a 5-agent investigation graph with mandatory human-in-the-loop review.
            </p>
            <div className="flex flex-wrap gap-3">
              <Link to="/login">
                <Button size="lg">
                  Launch Live Dashboard <ArrowRight className="w-4 h-4" />
                </Button>
              </Link>
              <a href="#workflow">
                <Button variant="secondary" size="lg">Explore Architecture</Button>
              </a>
            </div>
            <div className="flex flex-wrap gap-5 pt-2 text-xs text-muted">
              <span className="inline-flex items-center gap-1.5"><CheckCircle2 className="w-3.5 h-3.5 text-risk-low" /> Read-only SQL agent isolation</span>
              <span className="inline-flex items-center gap-1.5"><CheckCircle2 className="w-3.5 h-3.5 text-risk-low" /> No automatic payment blocks</span>
              <span className="inline-flex items-center gap-1.5"><CheckCircle2 className="w-3.5 h-3.5 text-risk-low" /> Actual measured metrics</span>
            </div>
          </motion.div>

          {/* Interactive Preview Card */}
          <motion.div
            initial={{ opacity: 0, scale: 0.97 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.5, delay: 0.1 }}
            className="lg:col-span-6"
          >
            <Card className="p-5 shadow-glow border-line/80 space-y-4">
              <div className="flex items-center justify-between border-b border-line pb-3">
                <div className="flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-risk-low animate-pulse" />
                  <span className="text-xs font-mono text-muted">CASE INV-DEMO-001 • AWAITING_REVIEW</span>
                </div>
                <span className="px-2 py-0.5 rounded-full text-[11px] font-semibold bg-risk-critical/15 text-risk-critical border border-risk-critical/30">
                  Risk 100 / 100
                </span>
              </div>
              <div className="grid grid-cols-3 gap-3 text-center">
                {[
                  { k: 'Champion PR-AUC', v: '0.9638', sub: 'PyTorch ANN (demo)' },
                  { k: 'Single p50 Latency', v: '0.268ms', sub: 'Real-time scoring' },
                  { k: 'HITL Safe Rate', v: '100%', sub: '10/10 scenarios' },
                ].map((m) => (
                  <div key={m.k} className="rounded-lg bg-elevated/70 p-3 border border-line/60">
                    <p className="text-[11px] text-muted">{m.k}</p>
                    <p className="text-lg font-bold tabular-nums text-ink mt-0.5">{m.v}</p>
                    <p className="text-[10px] text-brand-accent mt-0.5">{m.sub}</p>
                  </div>
                ))}
              </div>
              <div className="space-y-2 text-xs font-mono">
                {[
                  ['1. Transaction Agent', 'RO SQL • tx_count fetched', '3.9ms'],
                  ['2. Fraud Agent', 'PyTorch ANN • gradient_x_input', '24.9ms'],
                  ['3. Complaint Agent', 'Unauthorized Fraud (87% conf)', '2.3ms'],
                  ['4. Policy Agent', 'RAG • Reg E & AML cited', '2.0ms'],
                  ['5. Investigation Agent', 'escalate_compliance (HITL)', '0.1ms'],
                ].map(([agent, desc, lat]) => (
                  <div key={agent} className="flex items-center justify-between px-3 py-2 rounded-lg bg-canvas border border-line/70">
                    <div>
                      <span className="text-ink font-medium">{agent}</span>
                      <span className="text-muted ml-2 hidden sm:inline">{desc}</span>
                    </div>
                    <span className="text-risk-low">{lat}</span>
                  </div>
                ))}
              </div>
            </Card>
          </motion.div>
        </div>
      </section>

      {/* Capabilities */}
      <section id="capabilities" className="max-w-7xl mx-auto px-6 py-16">
        <div className="max-w-2xl mb-10">
          <h2 className="text-2xl sm:text-3xl font-bold tracking-tight">Full-stack AI engineered for financial risk</h2>
          <p className="text-sm text-muted mt-2">Every module connects end-to-end with verified APIs, real evaluation reports, and zero fake placeholders.</p>
        </div>
        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-5">
          {FEATURES.map(({ icon: Icon, title, desc }) => (
            <Card key={title} className="p-5 hover:border-brand/40 transition-colors">
              <div className="w-9 h-9 rounded-lg bg-brand/12 text-brand flex items-center justify-center mb-4">
                <Icon className="w-5 h-5" />
              </div>
              <h3 className="font-semibold text-sm text-ink">{title}</h3>
              <p className="text-xs text-muted leading-relaxed mt-1.5">{desc}</p>
            </Card>
          ))}
        </div>
      </section>

      {/* Workflow */}
      <section id="workflow" className="max-w-7xl mx-auto px-6 py-16">
        <Card className="p-6 lg:p-8">
          <div className="flex items-center gap-2 mb-4">
            <Database className="w-4 h-4 text-brand-accent" />
            <h2 className="text-lg font-bold">Human-in-the-Loop Investigation Pipeline</h2>
          </div>
          <div className="grid md:grid-cols-6 gap-3 text-center text-xs">
            {[
              ['Transaction Agent', 'Restricted SELECT'],
              ['Fraud Agent', 'ML/DL + SHAP'],
              ['Complaint Agent', 'Conditional NLP'],
              ['Policy Agent', 'RAG + Citations'],
              ['Investigation Agent', 'Evidence Report'],
              ['Human Review', 'Approve / Escalate'],
            ].map(([name, role], idx) => (
              <div key={name} className="rounded-lg bg-elevated p-3 border border-line relative">
                <span className="text-[10px] font-mono text-brand-accent">STEP 0{idx + 1}</span>
                <p className="font-semibold text-ink mt-1">{name}</p>
                <p className="text-[11px] text-muted mt-0.5">{role}</p>
              </div>
            ))}
          </div>
        </Card>
      </section>

      {/* Tech Stack */}
      <section id="stack" className="max-w-7xl mx-auto px-6 py-12 text-center">
        <p className="text-xs uppercase tracking-widest text-muted mb-5">Powered By Production Technologies</p>
        <div className="flex flex-wrap justify-center gap-2.5">
          {STACK.map((t) => (
            <span key={t} className="px-3 py-1.5 rounded-full text-xs font-medium bg-surface border border-line text-muted">
              {t}
            </span>
          ))}
        </div>
      </section>

      <footer className="border-t border-line py-8 px-6 mt-12">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-muted">
          <BrandMark size="sm" />
          <p>Educational & portfolio platform using public/synthetic data only. Never auto-blocks payments.</p>
          <div className="flex gap-4">
            <Link to="/login" className="hover:text-ink">Sign In</Link>
            <Link to="/register" className="hover:text-ink">Register</Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
