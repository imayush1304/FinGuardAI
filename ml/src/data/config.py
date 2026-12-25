"""Central configuration for Phase 2 data preprocessing & EDA."""

from pathlib import Path

# Project root: .../project2
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_SEED = 42

# Expected column schemas
PAYSIM_REQUIRED_COLS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
]

PAYSIM_VALID_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]

CREDITCARD_REQUIRED_COLS = ["Time", "Amount", "Class"] + [f"V{i}" for i in range(1, 29)]

# Columns dropped before ML modeling to prevent overfitting or target leakage
PAYSIM_DROP_COLS = ["nameOrig", "nameDest", "isFlaggedFraud", "isFraud"]
CREDITCARD_DROP_COLS = ["Class"]

# Default train/val/test ratios (70 / 15 / 15)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
