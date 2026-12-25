# FinGuard AI — Investigation Report `INV-DEMO-001`

> **Safety Notice:** This report is **decision-support only**. FinGuard AI did **not** automatically block any payment or execute any irreversible action. Status: **`awaiting_review`**.

## 1. Executive Summary
- **Recommended Analyst Action:** **`escalate_compliance`**
- **Fraud Probability / Risk Tier:** `0.9990` (**100/100**, `CRITICAL`)
- **Scoring Model:** `pytorch_ann` (`data_source=synthetic_demo`)
- **Transaction:** `TRANSFER` of **`$174,287.02`** from `C1000636`

## 2. Historical Account Evidence (Read-Only SQL)
- **Prior Recorded Transactions:** `1` (backend: `sqlite_readonly_demo`)
- **Historical Average / Max:** `$174,287.02` / `$174,287.02`
- **Historical Fraud Flags:** `1`
- **Amount vs Account Average Ratio:** `1.0×`

## 3. Model Explanation (`gradient_x_input`)
- `orig_zero_after_tx`: `+2.79351` (increases risk)
- `orig_full_drain`: `+2.09820` (increases risk)
- `is_high_risk_type`: `+1.31122` (increases risk)
- `amount_to_old_orig_ratio`: `+0.90823` (increases risk)
- `type_TRANSFER`: `+0.66067` (increases risk)

## 4. Customer Complaint Assessment
- **Category:** `unauthorized_transaction_fraud` (Unauthorized Transaction / Fraud)
- **Confidence:** `87.24%` | Manual Triage Flag: `False`

## 5. Applicable Financial Policies & Guidance
Based on the indexed FinGuard AI policy documents, here are the most relevant findings:

- - **escalate_compliance:** Critical risk (≥ 88), potential AML/SAR indicator, or repeated fraud across linked accounts. - **close_no_action:** Verified false positive after inspecting history and policy guidance. **[1]** *(Source: Consumer Complaint Handling & HITL Escalation Policy — 3. Human-in-the-Loop (HITL) Decision Matrix, p.1)*
- - **escalate_compliance:** Critical risk (≥ 88), potential AML/SAR indicator, or repeated fraud acr - **manual_hold_review:** High risk (70–87) with strong fraud drivers; recommend temporary manual analyst review. **[2]** *(Source: Consumer Complaint Handling & HITL Escalation Policy — 3. Human-in-the-Loop (HITL) Decision Matrix, p.1)*
- Source Organization: Customer Trust & Risk Operations Document Type: policy **[3]** *(Source: Consumer Complaint Handling & HITL Escalation Policy — Consumer Complaint Handling & HITL Escalation Policy, p.1)*

*Mode: `extractive_local` (set `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `GROQ_API_KEY` in `.env` for generative LLM synthesis).* 

### Retrieved Source Citations
- **[1]** *Consumer Complaint Handling & HITL Escalation Policy* (3. Human-in-the-Loop (HITL) Decision Matrix, p.1 — sim `0.223`)
- **[2]** *Consumer Complaint Handling & HITL Escalation Policy* (3. Human-in-the-Loop (HITL) Decision Matrix, p.1 — sim `0.206`)
- **[3]** *Consumer Complaint Handling & HITL Escalation Policy* (Consumer Complaint Handling & HITL Escalation Policy, p.1 — sim `0.147`)
