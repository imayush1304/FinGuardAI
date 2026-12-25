# AML & KYC Transaction Monitoring Policy
Source Organization: Financial Crime Compliance Reference
Effective Year: 2026
Document Type: compliance

## 1. Risk-Based Monitoring Objectives
Financial institutions must maintain a risk-based Anti-Money Laundering (AML) and Know Your Customer (KYC) monitoring program to detect structuring, rapid account draining, mule-account pass-through transfers, and anomalous cross-border activity.

## 2. High-Risk Transaction Indicators
Transactions exhibiting one or more of the following require heightened analyst scrutiny:
- Full-balance account drain via `TRANSFER` or `CASH_OUT` immediately after credential or device change.
- Sudden spike in transaction amount exceeding 3× the account's 90-day baseline or P95 volume.
- Sequential cash-in/transfer-out layering across newly opened or previously zero-balance destination accounts.
- Structuring patterns consisting of repeated transfers just below mandatory reporting thresholds ($10,000 cash equivalent).
- Off-hours high-value transfers occurring between 00:00 and 05:00 local time from unrecognized devices.

## 3. Suspicious Activity Escalation & SAR Filing
When an analyst determines reasonable suspicion of money laundering or fraud:
- Open a formal investigation case linking transaction history, risk model attribution, and customer complaint narrative.
- Escalate confirmed suspicious activity to the Compliance Officer for potential **Suspicious Activity Report (SAR)** filing within **30 calendar days** of initial detection.
- Never disclose SAR deliberations or internal alert thresholds to the customer ("no tipping-off" rule).

## 4. Record Retention
All transaction logs, SHAP/model risk explanations, agent execution traces, and analyst decisions must be retained securely for a minimum of **5 years** in immutable audit storage.
