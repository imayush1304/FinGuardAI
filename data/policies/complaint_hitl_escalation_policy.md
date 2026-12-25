# Consumer Complaint Handling & HITL Escalation Policy
Source Organization: Customer Trust & Risk Operations
Effective Year: 2026
Document Type: policy

## 1. Complaint Triage Categories
Incoming consumer complaints are classified into six routing queues using NLP/Transformer models:
- `unauthorized_transaction_fraud` — routed to **Fraud Investigations** (priority P1).
- `credit_card_billing_dispute` — routed to **Card Dispute Ops** (priority P2).
- `money_transfer_payment_issue` — routed to **Payments Settlement Team** (priority P2).
- `bank_account_checking_issue` — routed to **Deposit Account Servicing** (priority P3).
- `loan_mortgage_servicing` — routed to **Lending Servicing** (priority P3).
- `debt_collection_credit_report` — routed to **Credit & Compliance Disputes** (priority P2).

## 2. Low-Confidence Model Escalation Rule
When the NLP classifier's confidence score falls **below 0.55**, the complaint must be flagged with `needs_manual_triage = true` and reviewed manually before automated queue routing.

## 3. Human-in-the-Loop (HITL) Decision Matrix
Every completed multi-agent investigation report concludes in status `awaiting_review` with one recommended option:
- **monitor:** Low risk score (< 35), no policy violation, continue passive monitoring.
- **request_verification:** Medium risk (35–69) or conflicting complaint evidence; request step-up identity verification from customer.
- **manual_hold_review:** High risk (70–87) with strong fraud drivers; recommend temporary manual analyst review.
- **escalate_compliance:** Critical risk (≥ 88), potential AML/SAR indicator, or repeated fraud across linked accounts.
- **close_no_action:** Verified false positive after inspecting history and policy guidance.

Final disposition requires an authenticated analyst or admin to click Approve, Escalate, or Dismiss with audit notes.
