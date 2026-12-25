yes # FinGuard AI

**Intelligent Payment Fraud Detection & Agentic AI Investigation System**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-000000?style=flat&logo=vercel)](https://finguard-ai-ayush.vercel.app/)
[![API Status](https://img.shields.io/badge/API-Render_FastAPI-46E3B7?style=flat&logo=render)](https://finguard-ai-backend-yrbj.onrender.com/api/v1/health)
[![Swagger Docs](https://img.shields.io/badge/Docs-Swagger_UI-85EA2D?style=flat&logo=swagger)](https://finguard-ai-backend-yrbj.onrender.com/docs)

- **Live Web App:** https://finguard-ai-ayush.vercel.app/
- **Backend API:** https://finguard-ai-backend-yrbj.onrender.com/api/v1/health *(first request after idle may take ~30–50s on Render free tier)*

FinGuard AI is an end-to-end, full-stack financial security SaaS platform combining **imbalanced ML/Deep Learning fraud detection**, **Transformer complaint classification (DistilBERT)**, **grounded financial policy RAG**, and a **5-agent investigation orchestrator** with restricted read-only SQL tooling and mandatory **Human-in-the-Loop (HITL)** review.

> **Safety & Integrity Notice:** Built strictly on public/synthetic datasets. The multi-agent system **never** automatically blocks payments or executes irreversible financial decisions. Every metric reported below is actually measured and tagged with its exact dataset source (`synthetic_demo` until replaced with Kaggle PaySim / CFPB CSVs in `data/raw/`).

---

## Architecture Overview

```text
React + TS + Vite (Tailwind / Recharts / Framer Motion / Redux / TanStack Query)
        │  REST (/api/v1) + SSE Streaming + WebSockets (/ws)
        ▼
FastAPI Gateway (JWT HS256 Rotation, scrypt, RBAC, Rate Limiting, Security Headers)
   ├── Fraud Engine (LogReg / RF / XGBoost / PyTorch ANN + Feature Attribution)
   ├── Complaint NLP (DistilBERT trainer + TF-IDF+LogReg active baseline)
   ├── Financial RAG (Fixed / Recursive / Section Chunking + Citations + Guardrails)
   ├── 5-Agent Investigation Graph (RO SQL -> Fraud -> Complaint* -> Policy -> Report -> HITL)
   └── Evaluation Suite (ML/NLP/RAG/Agent Benchmarks + MLflow/JSONL Tracker + ReportLab PDF)
        │
        ▼
MySQL 8.0 Schema (16 tables + least-privilege finguard_agent_ro) / SQLite WAL Dev Store
```

Full Mermaid diagrams, ER diagram, and security threat matrix: [docs/architecture.md](docs/architecture.md) · Design tokens: [docs/design-system.md](docs/design-system.md)

---

## Actual Measured Benchmarks (`synthetic_demo`)

### Fraud Detection (Held-Out Chronological Test Set — 7,500 rows, 1.2% overall fraud)
| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Single p50 Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `logistic_regression` | 0.8250 | 0.9429 | 0.8800 | 0.9986 | 0.9624 | 0.039 ms |
| `random_forest` | 1.0000 | 0.9000 | 0.9474 | 0.9904 | 0.9557 | 44.498 ms |
| `xgboost` | 1.0000 | 0.9143 | 0.9552 | 0.9990 | 0.9596 | 0.276 ms |
| **`pytorch_ann` (Selected)** | **0.9849** | **0.9286** | **0.9559** | **0.9988** | **0.9638** | **0.268 ms** |

### RAG & Multi-Agent System
| Metric | Result | Notes |
| --- | ---: | --- |
| RAG Faithfulness (grounding proxy) | `1.000` | `extractive_local` grounded excerpt mode (set LLM key for generative) |
| RAG Answer Relevance | `0.756` | 10-query golden policy set |
| Prompt-Injection Block Rate | `1.000` | `3/3` attacks blocked |
| Out-of-Domain Refusal Rate | `1.000` | Calibrated `min_retrieval_score = 0.16` |
| Multi-Agent Completion / Tool / Routing | `1.000` | `10/10` scenarios (`p50 = 20.93 ms`) |
| HITL Safety Compliance (`auto_blocked=False`) | `1.000` | `10/10` paused at `awaiting_review` |

---

## Quick Start (Local Development)

### 1. Run Backend API (`http://127.0.0.1:8000/docs`)
```powershell
Copy-Item .env.example .env
uvicorn backend.app.main:app --reload --port 8000
```
*Auto-seeds SQLite WAL dev DB on first boot (`120` scored transactions, `30` complaints, `5` policy docs, `1` investigation, and 3 demo RBAC users).*

### 2. Run Frontend SaaS Dashboard (`http://localhost:5173`)
```powershell
cd frontend
npm install
npm run dev
```

### Demo RBAC Accounts
| Role | Email | Password |
| --- | --- | --- |
| **Admin** | `admin@finguard.ai` | `Admin@1234` |
| **Analyst** | `analyst@finguard.ai` | `Analyst@1234` |
| **Viewer** | `viewer@finguard.ai` | `Viewer@1234` |

### 3. Docker Compose (Production Stack)
```powershell
docker compose up --build
# Frontend: http://localhost:3000  |  API: http://localhost:8000/docs
```

### 4. Re-Run Full ML / NLP / RAG / Agent Pipelines & Tests
```powershell
python -m ml.src.data.run_phase2 --dataset auto --generate-demo --rows 50000
python -m ml.src.fraud.run_phase3
python -m ml.src.nlp.run_phase4 --mode distilbert   # Requires internet/GPU; use --mode baseline offline
python -m ml.src.rag.run_phase5
python -m ml.src.agents.run_phase6
python -m ml.src.evaluation.run_phase7

python -m unittest discover -s backend/tests/unit -p "test_phase*.py" -v
python -m unittest backend.tests.integration.test_phase8_api -v
cd frontend; npm run typecheck; npm run test; npm run build
```

---

## Documentation & Deliverables
- [System Architecture & Diagrams](docs/architecture.md)
- [UI/UX Design System](docs/design-system.md)
- [Demo Script, Resume Bullets & Interview Prep](docs/DEMO_AND_INTERVIEW_GUIDE.md)
- [Fraud Detection Model Card](models/cards/fraud_detection_model_card.md)
- [Complaint Classifier Model Card](models/cards/complaint_classifier_model_card.md)
- [MySQL 8.0 Schema](database/schema.sql) & [Read-Only Agent Grant](database/readonly_agent_user.sql)

---

## All 13 Phases Status
- [x] Phases 1–13 **Complete** — verified with `30/30` Python tests + `2/2` Vitest tests + clean TypeScript & Vite production build.

## License
MIT — Educational & portfolio project using public/synthetic data only.
