# Payment Card Chargeback & Dispute SLA Guide
Source Organization: Payment Operations Handbook (Educational Reference)
Effective Year: 2025
Document Type: operations

## 1. Common Chargeback Reason Categories
Card network disputes generally fall into four groups:
- **Fraud / Unauthorized Transaction:** Cardholder denies authorizing the purchase or reports stolen credentials.
- **Consumer Dispute (Item Not Received / Not as Described):** Goods or services failed to arrive or materially differed from description.
- **Processing Error:** Duplicate billing, incorrect transaction amount, or credit/refund never posted.
- **Authorization Issue:** Transaction settled without valid authorization or after card cancellation.

## 2. Evidence Required for Dispute Assessment
Analysts investigating merchant or cardholder disputes should collect:
- Transaction authorization timestamp, amount, currency, channel (`web`/`mobile`/`pos`), and device/IP metadata.
- Delivery confirmation, tracking proof, signed receipt, or digital access log.
- Customer communication records and refund/cancellation policy disclosures.
- Machine learning fraud probability score and top feature drivers explaining anomalous signals.

## 3. Service Level Agreements (SLAs)
- **Critical Risk Alert (score ≥ 88):** Initial human triage within **1 hour**.
- **High Risk Alert (score 70–87):** Initial human triage within **4 business hours**.
- **Medium Risk Alert (score 35–69):** Review queue within **1 business day**.
- **Representment Submission Window:** Typically **20 to 45 calendar days** depending on card network rules.

## 4. No Automatic Blocking Guardrail
FinGuard AI assists analysts with risk scoring and evidence synthesis only. Automated permanent card closures, fund freezes, or irreversible chargeback rejections are **prohibited without authorized human sign-off**.
