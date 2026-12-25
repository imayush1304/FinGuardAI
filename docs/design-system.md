# FinGuard AI — UI/UX Design System

## 1. Visual Direction

Inspired by the precision and restraint of **Stripe**, **Linear**, and **Vercel**, FinGuard AI pairs high-density fintech clarity with calm visual hierarchy.

- **No generic neon-cyber clichés:** Clean surfaces, crisp `1px` borders, subtle shadows, and color reserved strictly for **meaning** (risk severity, AI status, active navigation).
- **Theme Support:** First-class **Dark Mode** (default for analyst command center feel) and **Light Mode** (clean daylight executive mode), toggled seamlessly via CSS custom properties and persisted in `localStorage` + user preferences API.

---

## 2. Color Tokens

| Token | Light Mode | Dark Mode | Purpose |
| --- | --- | --- | --- |
| `--bg-canvas` | `#F8FAFC` | `#090C10` | Global page background |
| `--bg-surface` | `#FFFFFF` | `#11161D` | Cards, panels, tables |
| `--bg-elevated` | `#F1F5F9` | `#171E28` | Drawers, popovers, hover rows |
| `--border-subtle` | `#E2E8F0` | `#232C38` | Hairline dividers & card borders |
| `--text-primary` | `#0F172A` | `#F1F5F9` | Headings, KPI figures |
| `--text-secondary` | `#475569` | `#94A3B8` | Labels, metadata, body copy |
| `--brand-primary` | `#2563EB` | `#3B82F6` | Primary CTAs, active indicators |
| `--brand-accent` | `#0D9488` | `#14B8A6` | AI/Agent verified highlights |
| `--risk-low` | `#16A34A` | `#22C55E` | Safe / approved transactions |
| `--risk-medium` | `#D97706` | `#F59E0B` | Elevated risk / review queue |
| `--risk-high` | `#EA580C` | `#FB923C` | High fraud probability |
| `--risk-critical` | `#DC2626` | `#EF4444` | Critical fraud alert |

> **Accessibility:** All primary/secondary text pairs target WCAG 2.1 AA contrast (`≥ 4.5:1`), and risk status always combines **color + icon + label** (never color alone).

---

## 3. Typography & Spacing

- **UI Font:** `Inter` (weights 400, 500, 600, 700)
- **Numeric / Tabular Data:** `font-variant-numeric: tabular-nums` on all KPI counters, risk scores, amounts, timestamps, and table columns so numbers align cleanly during live updates.
- **Monospace (Code, IDs, SQL Logs):** `JetBrains Mono`
- **Spacing Scale:** Strict 4px base grid (`4, 8, 12, 16, 20, 24, 32, 48, 64px`)
- **Radii:** Cards `12px`, buttons/inputs `8px`, badges `9999px` (pill)

---

## 4. Layout Blueprint

### Public Experience
- **Landing Page (`/`):** Sticky minimal navbar → Animated hero with interactive live dashboard preview → Capabilities bento grid → Interactive fraud-flow diagram → System architecture snapshot → Tech stack strip → Login/Register CTAs → Footer.
- **Auth Pages (`/login`, `/register`, `/forgot-password`, `/reset-password`):** Split layout with branded left panel (subtle grid + live metric motif) and crisp centered auth card with validation, show/hide password, and toast feedback.

### Authenticated Workspace
- **Collapsible Left Sidebar (`248px` expanded / `72px` collapsed):**
  - Brand mark (`FinGuard AI`)
  - Overview, Transactions, Fraud Detection, Complaints, AI Assistant, Investigations, Model Evaluation, Documents, Settings
  - Role badge (`Admin` / `Analyst` / `Viewer`) + profile menu
- **Top Header (`56px`):** Breadcrumb/page title, global command search (`Ctrl+K`), WebSocket connection indicator (`Live`), theme toggle, notification bell drawer.
- **Content Grid:** Max-width fluid container with responsive 12-column grid (desktop → tablet → mobile drawer).

---

## 5. Signature Interactive Experiences

1. **SHAP Waterfall / Bar Explanation Panel:** Visually decomposes why a specific transaction scored high risk (positive fraud drivers in coral-red, protective factors in emerald).
2. **Live Agentic Workflow Graph:** Interactive node graph displaying `Transaction Agent → Fraud / Complaint / Policy Agents → Investigation Agent → HITL Approval` with live animated pulse states, clickable nodes to inspect SQL queries, tool latency, and retrieved policy snippets.
3. **Evidence-Backed AI Chat:** Streaming markdown responses with inline numbered citations (`[1]`, `[2]`) that open expandable policy excerpt cards showing document name, page, chunk score, and metadata tags.
4. **Honest Benchmark Badges:** Every chart displays dataset source (`PaySim` / `CreditCard` / `CFPB` / `Synthetic Demo`) and actual MLflow run ID — never fabricated numbers.
