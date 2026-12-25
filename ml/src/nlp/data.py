"""CFPB complaint text cleaning, real CSV discovery & clearly-labeled demo generator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from ml.src.data.config import RANDOM_SEED, RAW_DATA_DIR

from .config import CFPB_PRODUCT_MAP, COMPLAINT_CATEGORIES

ComplaintSourceTag = Literal["cfpb_public", "synthetic_demo"]

_REDACT_RE = re.compile(r"\bX{2,}(?:/X{2,})*\b", flags=re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


@dataclass
class LoadedComplaints:
    df: pd.DataFrame
    source: ComplaintSourceTag
    path: Path | None


def clean_complaint_text(text: str) -> str:
    """Normalize CFPB complaint narratives without destroying financial terminology."""
    if not isinstance(text, str):
        return ""
    cleaned = _REDACT_RE.sub("[REDACTED]", text)
    cleaned = cleaned.replace("\r", " ").replace("\n", " ")
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


def find_cfpb_csv(raw_dir: Path = RAW_DATA_DIR) -> Path | None:
    if not raw_dir.exists():
        return None
    matches = sorted(
        p for p in (list(raw_dir.glob("*complaint*.csv")) + list(raw_dir.glob("*cfpb*.csv")))
        if not p.name.startswith("synthetic_")
    )
    return matches[0] if matches else None


def _templates_by_category() -> dict[str, list[str]]:
    return {
        "unauthorized_transaction_fraud": [
            "I noticed an unauthorized charge on my account that I never approved or initiated.",
            "Someone gained access to my card credentials and made rapid overseas purchases.",
            "My account was drained through a fraudulent transfer immediately after a phishing text.",
            "I lost my debit card and several contactless payments went through before I froze it.",
            "There is suspicious activity on my digital wallet from an unrecognized device and location.",
            "Multiple unauthorized ATM cash withdrawals occurred in a city I have never visited.",
            "A scammer impersonated support staff and stole funds via an instant payout.",
            "Unrecognized recurring merchant charges started appearing after a data breach.",
        ],
        "credit_card_billing_dispute": [
            "The merchant double charged my credit card and has refused to issue a refund.",
            "I returned the defective item weeks ago with tracking proof, yet the charge remains on my statement.",
            "My monthly credit card statement includes unexpected late fees despite autopay being enabled.",
            "The promotional zero-APR offer was not applied and interest was billed retroactively.",
            "I cancelled my annual subscription before renewal but the billing cycle charged my card anyway.",
            "The dispute resolution team closed my chargeback case without reviewing the receipt evidence.",
            "My credit limit was reduced unexpectedly while a pending refund was still processing.",
            "My rewards cashback percentage on grocery purchases was billed incorrectly on my statement.",
        ],
        "money_transfer_payment_issue": [
            "My peer-to-peer wire transfer left my balance but never arrived in the recipient bank account.",
            "An international remittance has been stuck in pending status beyond the promised delivery window.",
            "The mobile payment app timed out during checkout and deducted funds twice from my wallet.",
            "I sent funds using an instant transfer option and experienced a multi-day settlement delay.",
            "My cross-border currency exchange rate differed significantly from the quote shown before confirming.",
            "A failed ACH transfer triggered a reversal delay and my recipient never received the money.",
            "My wallet transfer was placed under extended compliance review with no timeline provided.",
            "Funds sent to a merchant invoice were deducted but the payment confirmation never updated.",
        ],
        "bank_account_checking_issue": [
            "My checking account was locked without advance notice and I cannot withdraw rent money.",
            "A mobile check deposit has been placed on an extended hold longer than the disclosed policy.",
            "I was charged multiple overdraft fees even though I opted out of overdraft protection.",
            "My direct deposit paycheck arrived two days late causing my utility bill to bounce.",
            "The bank closed my savings account unexpectedly and has not mailed the remaining balance check.",
            "Monthly maintenance fees were deducted even though I met the minimum average daily balance.",
            "Updating my mailing address and debit PIN on the banking portal repeatedly fails.",
            "An error occurred when linking my external savings account for recurring transfers.",
        ],
        "loan_mortgage_servicing": [
            "My mortgage escrow analysis miscalculated property taxes and spiked my monthly payment.",
            "Extra principal payments on my auto loan were mistakenly applied to next month's interest.",
            "I applied for loan forbearance assistance and my servicer never responded to submitted documents.",
            "My student loan payoff quote expired early and additional accrued interest was billed.",
            "The home refinancing closing costs exceeded the original loan estimate without explanation.",
            "My loan servicing company lost proof of homeowner insurance and charged force-placed coverage.",
            "My personal loan repayment schedule shifted the due date without sending a written notification.",
            "I requested PMI removal after hitting the equity threshold but servicing denied the review.",
        ],
        "debt_collection_credit_report": [
            "A third-party debt collector keeps calling me about an old medical bill that was already paid.",
            "An inaccurate late payment mark appears on my credit report and lowers my score.",
            "I mailed a written debt validation request and the collection agency continued reporting anyway.",
            "My credit bureau file contains an account belonging to someone else with a similar name.",
            "A discharged bankruptcy account still shows an active balance on my consumer credit report.",
            "Harassing collection calls at my workplace continued after I requested written communication only.",
            "I submitted a formal dispute to remove an expired collection item but received a generic denial.",
            "A hard credit inquiry appeared on my report from a lender I never applied with.",
        ],
    }


def _shared_context_phrases() -> list[str]:
    return [
        "I contacted customer support twice and still have no clear resolution.",
        "Case reference XXXX was opened last week after I uploaded supporting documents.",
        "I am requesting a prompt written review and fair adjustment under consumer protection rules.",
        "The online chat agent advised me to wait five business days, which have now passed.",
        "This issue started around XX/XX/2026 and has caused significant inconvenience.",
        "I have saved screenshots, confirmation emails, and monthly statements for verification.",
    ]


def generate_demo_complaints(
    n_rows: int = 900,
    seed: int = RANDOM_SEED,
    save_path: Path | None = None,
) -> pd.DataFrame:
    """Generate varied, clearly-labeled synthetic CFPB-style complaints for offline development."""
    rng = np.random.default_rng(seed)
    templates = _templates_by_category()
    contexts = _shared_context_phrases()
    categories = COMPLAINT_CATEGORIES
    # Mildly realistic non-uniform class distribution
    probs = np.array([0.20, 0.21, 0.16, 0.15, 0.13, 0.15])

    rows = []
    for i in range(n_rows):
        cat = str(rng.choice(categories, p=probs))
        main_sentence = str(rng.choice(templates[cat]))
        # 20% chance of subtle secondary mention from another domain to mimic real ambiguous complaints
        if rng.random() < 0.20:
            other_cat = str(rng.choice([c for c in categories if c != cat]))
            sub_clause = f" I also checked my online portal regarding a prior {other_cat.replace('_', ' ')} question."
        else:
            sub_clause = ""
        ctx = str(rng.choice(contexts))
        amount_clause = f" The disputed amount is approximately ${int(rng.integers(25, 4800)):,}." if rng.random() < 0.65 else ""
        narrative = f"{main_sentence}{amount_clause}{sub_clause} {ctx}"
        rows.append({
            "complaint_ref": f"CMP-DEMO-{i + 1:05d}",
            "raw_narrative": narrative,
            "narrative": clean_complaint_text(narrative),
            "category": cat,
        })

    df = pd.DataFrame(rows)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
    return df


def load_complaints(
    generate_demo: bool = False,
    demo_rows: int = 900,
    max_rows: int = 12_000,
    raw_dir: Path = RAW_DATA_DIR,
) -> LoadedComplaints:
    """Load real CFPB CSV from data/raw/ or generate clearly-labeled synthetic demo data."""
    csv_path = find_cfpb_csv(raw_dir)
    if csv_path is not None:
        raw_df = pd.read_csv(csv_path, usecols=lambda c: c in {"Product", "Consumer complaint narrative", "Complaint ID"})
        raw_df = raw_df.dropna(subset=["Product", "Consumer complaint narrative"]).copy()
        raw_df["category"] = raw_df["Product"].map(CFPB_PRODUCT_MAP)
        # Heuristic refinement: fraud keywords inside card/transfer complaints
        fraud_kw = raw_df["Consumer complaint narrative"].str.contains(
            r"unauthorized|identity theft|stolen card|fraudulent|phishing|scammer",
            case=False,
            regex=True,
            na=False,
        )
        raw_df.loc[fraud_kw & raw_df["category"].isin(["credit_card_billing_dispute", "money_transfer_payment_issue"]), "category"] = "unauthorized_transaction_fraud"
        raw_df = raw_df.dropna(subset=["category"]).copy()
        raw_df["narrative"] = raw_df["Consumer complaint narrative"].apply(clean_complaint_text)
        raw_df = raw_df[raw_df["narrative"].str.len() >= 25].copy()
        if max_rows and len(raw_df) > max_rows:
            raw_df = raw_df.sample(n=max_rows, random_state=RANDOM_SEED)
        raw_df["complaint_ref"] = raw_df.get("Complaint ID", pd.Series(range(len(raw_df)))).astype(str)
        return LoadedComplaints(
            df=raw_df[["complaint_ref", "narrative", "category"]].reset_index(drop=True),
            source="cfpb_public",
            path=csv_path,
        )

    if generate_demo:
        demo_path = raw_dir / "synthetic_cfpb_complaints_demo.csv"
        df = generate_demo_complaints(n_rows=demo_rows, save_path=demo_path)
        return LoadedComplaints(df=df[["complaint_ref", "narrative", "category"]], source="synthetic_demo", path=demo_path)

    raise FileNotFoundError(
        f"No CFPB CSV found in '{raw_dir}'. Download CFPB complaints CSV and save as "
        "`data/raw/cfpb_complaints.csv`, or pass `--generate-demo`."
    )
