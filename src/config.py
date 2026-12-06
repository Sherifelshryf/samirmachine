"""
Central configuration for the RFM Customer Segment Studio.

Every module imports paths and constants from here, so the whole application
(dashboard, notebook, command-line pipeline and tests) uses exactly the same
settings. Changing a value here changes it everywhere.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
DATASET_FILENAME = "Online Retail.xlsx"
DATASET_PATH = DATA_DIR / DATASET_FILENAME
DATASET_URL = "https://archive.ics.uci.edu/dataset/352/online+retail"

# A fast binary copy of the Excel file is cached here (the Excel file itself
# is never modified). Reading .xlsx takes ~20 s; the parquet cache < 1 s.
CACHE_DIR = DATA_DIR / ".cache"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "saved_model.joblib"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# --------------------------------------------------------------------------- #
# Dataset schema
# --------------------------------------------------------------------------- #
REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]

# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
# Stock codes that are fees, adjustments or postage rather than merchandise.
# They do not describe what a customer *buys*, so they are excluded from RFM.
NON_PRODUCT_STOCK_CODES = {
    "POST": "Postage charge",
    "DOT": "Dotcom postage charge",
    "C2": "Carriage charge",
    "M": "Manual adjustment",
    "D": "Discount",
    "S": "Samples",
    "B": "Bad-debt adjustment",
    "CRUK": "CRUK charity commission",
    "BANK CHARGES": "Bank charges",
    "AMAZONFEE": "Amazon fee",
    "PADS": "Pads to match cushions (price ~0)",
}

# Bump this whenever the cleaning logic changes, so saved models trained on
# an older pipeline are detected as stale and retrained automatically.
PIPELINE_VERSION = "1.0"

# --------------------------------------------------------------------------- #
# RFM / Machine learning
# --------------------------------------------------------------------------- #
RFM_FEATURES = ["Recency", "Frequency", "Monetary"]
N_SCORE_BINS = 5            # RFM scores range from 1 to 5
RANDOM_STATE = 42           # fixed seed -> reproducible K-Means results
N_INIT = 10                 # K-Means restarts; the best (lowest inertia) is kept
K_MIN = 2
K_MAX = 10
STABILITY_SEEDS = (0, 1, 2, 3, 4)
