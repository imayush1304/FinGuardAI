"""Configuration & CFPB label taxonomy for Phase 4 complaint classification."""

from ml.src.data.config import PROJECT_ROOT

COMPLAINT_CATEGORIES = [
    "unauthorized_transaction_fraud",
    "credit_card_billing_dispute",
    "money_transfer_payment_issue",
    "bank_account_checking_issue",
    "loan_mortgage_servicing",
    "debt_collection_credit_report",
]

CATEGORY_DISPLAY_NAMES = {
    "unauthorized_transaction_fraud": "Unauthorized Transaction / Fraud",
    "credit_card_billing_dispute": "Credit Card Billing & Dispute",
    "money_transfer_payment_issue": "Money Transfer & Payment Issue",
    "bank_account_checking_issue": "Bank Account & Checking Issue",
    "loan_mortgage_servicing": "Loan & Mortgage Servicing",
    "debt_collection_credit_report": "Debt Collection & Credit Report",
}

# Mapping from official CFPB "Product" column strings -> FinGuard AI categories
CFPB_PRODUCT_MAP = {
    "Credit card": "credit_card_billing_dispute",
    "Credit card or prepaid card": "credit_card_billing_dispute",
    "Prepaid card": "unauthorized_transaction_fraud",
    "Money transfer, virtual currency, or money service": "money_transfer_payment_issue",
    "Money transfers": "money_transfer_payment_issue",
    "Checking or savings account": "bank_account_checking_issue",
    "Bank account or service": "bank_account_checking_issue",
    "Mortgage": "loan_mortgage_servicing",
    "Student loan": "loan_mortgage_servicing",
    "Vehicle loan or lease": "loan_mortgage_servicing",
    "Payday loan, title loan, or personal loan": "loan_mortgage_servicing",
    "Debt collection": "debt_collection_credit_report",
    "Credit reporting": "debt_collection_credit_report",
    "Credit reporting, credit repair services, or other personal consumer reports": "debt_collection_credit_report",
}

DISTILBERT_MODEL_NAME = "distilbert-base-uncased"
DISTILBERT_ARTIFACT_DIR = PROJECT_ROOT / "models" / "artifacts" / "distilbert_complaint"
BASELINE_ARTIFACT_PATH = PROJECT_ROOT / "models" / "artifacts" / "complaint_tfidf_logreg.joblib"
COMPLAINT_MANIFEST_PATH = PROJECT_ROOT / "models" / "artifacts" / "complaint_manifest.json"
COMPLAINT_MODEL_CARD_PATH = PROJECT_ROOT / "models" / "cards" / "complaint_classifier_model_card.md"
LOW_CONFIDENCE_THRESHOLD = 0.55
