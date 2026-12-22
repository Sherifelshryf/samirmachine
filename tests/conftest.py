"""
Shared pytest fixtures.

* `tiny_transactions` - a hand-written table of a few transactions whose correct
  cleaning and RFM results are known exactly. It is a TEST FIXTURE used to check
  the logic; it is never used by the application.
* `real_data` - the real Online Retail dataset (tests using it are skipped if the
  file is not present).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DATASET_PATH  # noqa: E402


def _row(inv, code, qty, date, price, cust, country="United Kingdom", desc="ITEM"):
    return {"InvoiceNo": inv, "StockCode": code, "Description": desc, "Quantity": qty,
            "InvoiceDate": pd.Timestamp(date), "UnitPrice": price, "CustomerID": cust, "Country": country}


@pytest.fixture
def tiny_transactions() -> pd.DataFrame:
    rows = [
        # Customer 1: two valid invoices -> F=2, M = 2*5 + 1*10 + 3*2 = 26, last 2011-12-08
        _row("1001", "A1", 2, "2011-12-01 10:00", 5.0, 1.0),
        _row("1001", "B2", 1, "2011-12-01 10:00", 10.0, 1.0),
        _row("1002", "A1", 3, "2011-12-08 09:00", 2.0, 1.0),
        _row("1002", "A1", 3, "2011-12-08 09:00", 2.0, 1.0),          # exact duplicate -> removed
        # Customer 2: one purchase fully cancelled + one valid purchase
        _row("2001", "C3", 10, "2011-11-01 12:00", 4.0, 2.0),          # reversed by C2002 -> removed
        _row("C2002", "C3", -10, "2011-11-01 12:30", 4.0, 2.0),        # cancellation -> removed
        _row("2003", "C3", 1, "2011-11-10 08:00", 4.0, 2.0),           # valid, F=1, M=4
        # Customer 3: partial cancellation (different qty) -> original kept
        _row("3001", "D4", 5, "2011-06-01 08:00", 1.0, 3.0),
        _row("C3002", "D4", -2, "2011-06-02 08:00", 1.0, 3.0),
        # Invalid rows
        _row("4001", "E5", 1, "2011-12-09 12:00", 3.0, np.nan),        # no customer
        _row("4002", "E5", 1, "2011-12-09 12:00", 0.0, 4.0),           # zero price
        _row("4003", "POST", 1, "2011-12-09 12:00", 18.0, 1.0),        # postage, not a product
        _row("A4004", "B", 1, "2011-12-09 12:00", 100.0, 5.0),         # adjustment invoice
        _row("4005", "E5", -3, "2011-12-09 12:00", 3.0, 5.0),          # negative qty, no 'C'
    ]
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def real_data():
    if not DATASET_PATH.is_file():
        pytest.skip("Real dataset not available at data/Online Retail.xlsx")
    from src.pipeline import prepare_data
    return prepare_data(DATASET_PATH)


def blobs(n_per=60, seed=0) -> pd.DataFrame:
    """Three well-separated groups of RFM-like customers (for clustering tests)."""
    rng = np.random.default_rng(seed)
    groups = [(5, 30, 8000), (60, 5, 900), (300, 1, 80)]
    frames = []
    for r, f, m in groups:
        frames.append(pd.DataFrame({
            "Recency": np.maximum(1, rng.normal(r, r * 0.1, n_per)).round(),
            "Frequency": np.maximum(1, rng.normal(f, f * 0.1, n_per)).round(),
            "Monetary": np.maximum(1, rng.normal(m, m * 0.1, n_per)),
        }))
    out = pd.concat(frames, ignore_index=True)
    out.index = pd.Index(range(10000, 10000 + len(out)), name="CustomerID")
    return out


@pytest.fixture
def blob_rfm() -> pd.DataFrame:
    return blobs()
