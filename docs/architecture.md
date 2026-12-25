# FinGuard AI — System Architecture & Data Flow

## 1. Architectural Principles

FinGuard AI follows **Clean Architecture** with clear separation of concerns across four layers:

1. **Presentation Layer (`frontend/`)** — React 18 + TypeScript + Vite SaaS application communicating via REST (TanStack Query), WebSockets (live alerts, agent traces, streaming chat), and Redux Toolkit (UI/auth/session state).
2. **API & Real-Time Layer (`backend/app/api/`, `backend/app/core/`)** — FastAPI versioned REST API (`/api/v1`), WebSocket connection manager, JWT RBAC middleware, rate limiting, and centralized error handling.
3. **Domain & AI Services Layer (`backend/app/services/`, `ml/`, `nlp/`, `rag/`, `agents/`, `evaluation/`)** — Independent, testable Python modules for fraud ML + SHAP, DistilBERT complaint classification, FAISS RAG retrieval, LangGraph multi-agent orchestration, and MLflow/Ragas evaluation.
4. **Data & Infrastructure Layer (`database/`, Redis, FAISS, MLflow)** — MySQL 8.0 for relational operational state and audit trails, FAISS for dense vector search over policy documents, Redis for caching/rate limiting/Celery task queues, and MLflow for experiment tracking.

---

## 2. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Client["Frontend (React + TS + Vite)"]
        UI["Fintech SaaS UI<br/>Tailwind + shadcn/ui + ECharts"]
        State["TanStack Query + Redux Toolkit"]
        WSClient["WebSocket Client<br/>(Alerts / Agent Trace / Stream)"]
    end

    subgraph Edge["API & Security Layer (FastAPI)"]
        REST["REST API v1<br/>JWT RBAC + Rate Limiting"]
        WSM["WebSocket Manager"]
        Val["Pydantic Validation &<br/>Prompt/SQL Injection Guards"]
    end

    subgraph Workers["Async Processing"]
        Celery["Celery Worker<br/>(Batch ML, PDF Indexing, PDF Reports)"]
        Redis[("Redis 7<br/>Cache / Broker / PubSub")]
    end

    subgraph AI["AI & ML Modules"]
        FraudML["Fraud Detection Engine<br/>LogReg / RF / XGBoost / PyTorch ANN<br/>+ SHAP Explainer"]
        NLP["Complaint Classifier<br/>Fine-tuned DistilBERT"]
        RAG["Financial RAG Assistant<br/>Chunker + Embeddings + LLM<br/>+ Citation Builder"]
        Agent["LangGraph Investigation System<br/>5-Agent Orchestrator + HITL"]
    end

    subgraph Data["Persistence & Tracking"]
        MySQL[("MySQL 8.0<br/>App RW Pool")]
        MySQLRO[("MySQL 8.0<br/>Agent Read-Only User")]
        FAISS[("FAISS Vector Index<br/>+ Doc Metadata")]
        MLflow[("MLflow Registry<br/>Metrics & Artifacts")]
    end

    UI --> State --> REST
    UI --> WSClient --> WSM
    REST --> Val
    Val --> FraudML & NLP & RAG & Agent
    Val --> Celery
    Celery <--> Redis
    WSM <--> Redis
    FraudML & NLP --> MLflow
    RAG <--> FAISS
    Agent --> FraudML & NLP & RAG
    Agent -->|"Restricted SELECT only"| MySQLRO
    REST --> MySQL
    Celery --> MySQL
    Celery --> FAISS
```

---

## 3. Agentic AI Multi-Agent Workflow (LangGraph)

The investigation workflow uses a **typed shared state (`InvestigationState`)**, conditional routing, retry policies, execution tracing, and a mandatory **human-in-the-loop (HITL)** pause before any resolution action is finalized.

```mermaid
flowchart LR
    Start(["Investigation Triggered<br/>(Txn ID + Optional Complaint)"]) --> TxnAgent["Transaction Agent<br/>(Read-Only SQL Tool)"]
    TxnAgent -->|"History Retrieved"| Router{"Parallel / Conditional<br/>Evidence Gathering"}
    Router --> FraudAgent["Fraud Agent<br/>(ML Model + SHAP)"]
    Router -->|"If complaint text"| ComplaintAgent["Complaint Agent<br/>(DistilBERT NLP)"]
    Router --> PolicyAgent["Policy Agent<br/>(FAISS RAG + Citations)"]
    FraudAgent --> InvAgent["Investigation Agent<br/>(Synthesize Report)"]
    ComplaintAgent --> InvAgent
    PolicyAgent --> InvAgent
    InvAgent --> Trace["Persist Trace & Draft Report<br/>(Status: awaiting_review)"]
    Trace --> HITL["Human-in-the-Loop Gate<br/>(Analyst Approve / Escalate / Dismiss)"]
    HITL --> End(["Finalized Audit Record<br/>(No Auto-Block)"])
```

**Critical Safety Boundary:**
- The `Transaction Agent` connects via a **dedicated MySQL user (`finguard_agent_ro`)** granted `SELECT` only on safe operational views/tables (`transactions`, `accounts` non-PII summary, `complaints`, `fraud_predictions`). It has **zero** access to `users`, password hashes, refresh tokens, `INSERT`, `UPDATE`, `DELETE`, or `DDL`.
- No agent can mutate transaction status or block a payment. Final status transitions require an authenticated analyst/admin action via the HITL endpoint.

---

## 4. Database Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    users ||--o{ refresh_tokens : has
    users ||--o{ investigations : assigned_to
    users ||--o{ investigations : reviews
    users ||--o{ chat_sessions : owns
    users ||--o{ documents : uploads
    users ||--o{ notifications : receives
    users ||--o{ audit_logs : performs

    transactions ||--o{ fraud_predictions : scored_by
    transactions ||--o{ complaints : relates_to
    transactions ||--o{ investigations : subject_of

    complaints ||--o{ investigations : linked_to
    fraud_predictions ||--o{ fraud_alerts : triggers

    investigations ||--o{ agent_execution_logs : records
    investigations ||--o{ notifications : emits

    documents ||--o{ document_chunks : split_into
    chat_sessions ||--o{ chat_messages : contains

    ml_models ||--o{ fraud_predictions : generates
    ml_models ||--o{ evaluation_runs : benchmarked_in
```

---

## 5. End-to-End Request Flows

### A. Real-Time Fraud Prediction Flow
1. Analyst (or batch import) submits transaction features to `POST /api/v1/fraud/predict`.
2. FastAPI validates schema via Pydantic and checks JWT permissions.
3. Fraud service loads the active model version (cached in memory, tracked by `ml_models`), computes `fraud_probability`, maps it to a risk tier (`low`, `medium`, `high`, `critical`), and generates top SHAP feature contributions.
4. Prediction is saved in `fraud_predictions`. If risk ≥ configured threshold, a `fraud_alerts` record and `notifications` row are created, and a JSON event is published to Redis Pub/Sub → WebSocket Manager → connected dashboards.

### B. Streaming Financial Policy RAG Flow
1. User sends a question in `POST /api/v1/assistant/chat/stream` with optional metadata filters (`doc_type`, `year`, `source`).
2. Prompt injection sanitizer checks input length/patterns.
3. Query is embedded with the active sentence-transformer model and searched against FAISS (`top_k`), returning excerpts + metadata + similarity scores.
4. Grounded system prompt enforces strict citation formatting (`[Source: <doc>, p.<page>]`) and refuses unsupported claims.
5. LLM streams tokens over Server-Sent Events (SSE) / WebSocket; final citations, token counts, latency, and estimated cost are stored in `chat_messages`.

### C. Security Architecture Matrix

| Threat | Mitigation |
| --- | --- |
| SQL Injection (API & Agent) | Parameterized SQLAlchemy ORM queries; Transaction Agent uses AST/regex query allow-list (`SELECT` only) + read-only MySQL user |
| Prompt Injection (RAG & Agent) | Delimited untrusted document/complaint blocks, strict system instructions, output schema validation (Pydantic), no destructive tool execution |
| Broken Auth / Privilege Escalation | bcrypt/argon2 password hashing, short-lived JWT access tokens + rotating refresh tokens (hashed in DB), RBAC (`admin`, `analyst`, `viewer`) |
| Malicious File Uploads | Extension + MIME allow-list (`.pdf`, `.txt`, `.md`), size cap, random UUID storage filenames, no executable serving |
| Data Leakage (ML) | Strict chronological/stratified split *before* scaling, imputation, SMOTE/resampling, or feature encoding (Scikit-learn `Pipeline`) |
| DoS / Abuse | Redis-backed sliding-window rate limiting on auth, LLM, and batch prediction endpoints |
