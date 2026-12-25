# PCI-DSS & Payment AI Security Standard Summary
Source Organization: Security Engineering Governance Reference
Effective Year: 2025
Document Type: security

## 1. Sensitive Data Handling & Tokenization
Primary Account Numbers (PANs), CVV/CVC security codes, PIN blocks, and raw authentication credentials must never be logged, embedded into vector stores, or sent to external Large Language Models (LLMs). Development and AI benchmarking environments must strictly use anonymized, public, or synthetic data.

## 2. Role-Based Access Control (RBAC)
Access to transaction data, fraud alerts, and AI investigation reports must follow least privilege:
- **Admin:** User management, role assignments, threshold tuning, and full audit review.
- **Analyst:** Transaction inspection, complaint classification, RAG policy queries, launching investigations, and human-in-the-loop decisions.
- **Viewer:** Read-only access to dashboards, aggregated metrics, and finalized reports.

## 3. AI Agent Database & Prompt Security
- Multi-agent tools querying SQL databases must use a **dedicated read-only database user** restricted strictly to approved operational tables (never `users`, `refresh_tokens`, or `password_reset_tokens`).
- External text inputs (customer complaints, uploaded PDFs, chat queries) must be treated as **untrusted data**, delimited in prompts, and sanitized against prompt injection attacks.
- Uploaded knowledge-base documents must pass MIME/extension validation (`.pdf`, `.txt`, `.md`), size limits (≤ 15 MB), and UUID-based storage naming.
