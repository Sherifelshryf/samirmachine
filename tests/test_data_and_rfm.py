"""Tests for data loading, preprocessing and RFM feature engineering."""

from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import (
    DatasetNotFoundError,
    DatasetValidationError,
    check_dataset,
    load_dataset,
    validate_columns,
)
from src.preprocessing import clean_transactions, find_reversed_purchases, standardise_types
from src.rfm_analysis import compute_rfm, reference_date, score_rfm


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def test_missing_dataset_is_detected_with_instructions(tmp_path: Path):
    missing = tmp_path / "Online Retail.xlsx"
    status = check_dataset(missing)
    assert not status.exists
    assert "archive.ics.uci.edu" in status.message
    assert "data" in status.message
    with pytest.raises(DatasetNotFoundError):
        load_dataset(missing)


def test_validate_columns_rejects_wrong_file():
    with pytest.raises(DatasetValidationError, match="Missing column"):
        validate_columns(pd.DataFrame({"a": [1]}))


def test_invalid_excel_file_raises_validation_error(tmp_path: Path):
    bad = tmp_path / "Online Retail.xlsx"
    bad.write_text("this is not an excel file")
    with pytest.raises(DatasetValidationError):
        load_dataset(bad, use_cache=False)


def test_real_dataset_loads(real_data):
    raw = real_data.raw
    # The UCI page documents 541,909 instances and 8 attributes.
    assert raw.shape == (541_909, 8)
    assert pd.api.types.is_datetime64_any_dtype(raw["InvoiceDate"])


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def test_cleaning_rules(tiny_transactions):
    original = tiny_transactions.copy()
    clean, report = clean_transactions(tiny_transactions)

    # Raw data is not modified
    pd.testing.assert_frame_equal(tiny_transactions, original)

    assert report.raw_rows == len(tiny_transactions)
    assert report.clean_rows == len(clean)
    assert set(clean["CustomerID"]) == {1, 2, 3}
    assert not clean["InvoiceNo"].str.startswith("C").any()
    assert "2001" not in clean["InvoiceNo"].values          # fully cancelled purchase removed
    assert "3001" in clean["InvoiceNo"].values              # partial cancellation keeps original
    assert "POST" not in clean["StockCode"].values
    assert (clean["Quantity"] > 0).all() and (clean["UnitPrice"] > 0).all()
    assert not clean.duplicated().any()
    assert (clean["TotalPrice"] == clean["Quantity"] * clean["UnitPrice"]).all()
    assert report.matched_cancellation_pairs == 1
    # Audit trail is consistent
    steps = report.to_frame()
    assert steps["Rows removed"].sum() == report.total_removed


def test_reversed_purchase_matching_requires_same_customer_and_quantity(tiny_transactions):
    df = standardise_types(tiny_transactions).dropna(subset=["CustomerID"])
    idx = find_reversed_purchases(df)
    matched = df.loc[idx, "InvoiceNo"].tolist()
    assert matched == ["2001"]


def test_real_data_cleaning(real_data):
    clean, report = real_data.clean, real_data.report
    assert report.raw_rows == len(real_data.raw)
    assert 0 < report.clean_rows < report.raw_rows
    assert clean["CustomerID"].notna().all()
    assert (clean["Quantity"] > 0).all() and (clean["UnitPrice"] > 0).all()
    assert not clean["InvoiceNo"].str.startswith("C").any()
    assert not clean.duplicated().any()
    # Customer 12346 placed one huge order that was fully cancelled -> no valid purchases.
    assert 12346 not in set(clean["CustomerID"])


# --------------------------------------------------------------------------- #
# RFM
# --------------------------------------------------------------------------- #
def test_rfm_values(tiny_transactions):
    clean, _ = clean_transactions(tiny_transactions)
    ref = reference_date(clean)
    assert ref == pd.Timestamp("2011-12-09")      # last valid purchase 2011-12-08 + 1 day
    rfm = compute_rfm(clean)
    assert rfm.loc[1, "Frequency"] == 2
    assert rfm.loc[1, "Monetary"] == pytest.approx(26.0)
    assert rfm.loc[1, "Recency"] == 1
    assert rfm.loc[2, "Frequency"] == 1
    assert rfm.loc[2, "Monetary"] == pytest.approx(4.0)
    assert rfm.loc[2, "Recency"] == (pd.Timestamp("2011-12-09") - pd.Timestamp("2011-11-10")).days


def test_rfm_rejects_empty_input(tiny_transactions):
    clean, _ = clean_transactions(tiny_transactions)
    with pytest.raises(ValueError):
        compute_rfm(clean.iloc[0:0])


def test_scoring_direction_and_ties():
    rfm = pd.DataFrame({
        "Recency": [1, 10, 50, 100, 300, 300],
        "Frequency": [20, 10, 5, 1, 1, 1],
        "Monetary": [5000, 2000, 800, 200, 100, 50],
    }, index=pd.Index(range(6), name="CustomerID"))
    scored = score_rfm(rfm)
    assert scored[["R_Score", "F_Score", "M_Score"]].isin(range(1, 6)).all().all()
    # Lower recency -> higher R score
    assert scored.loc[0, "R_Score"] == 5 and scored.loc[5, "R_Score"] == 1
    # Higher frequency / monetary -> higher score
    assert scored.loc[0, "F_Score"] == 5 and scored.loc[0, "M_Score"] == 5
    # Ties share the same score
    assert scored.loc[3, "F_Score"] == scored.loc[4, "F_Score"] == scored.loc[5, "F_Score"]
    assert scored.loc[4, "R_Score"] == scored.loc[5, "R_Score"]
    assert scored.loc[0, "RFM_Code"] == "555"
    assert (scored["RFM_Score"] == scored[["R_Score", "F_Score", "M_Score"]].sum(axis=1)).all()


def test_real_rfm(real_data):
    rfm, clean = real_data.rfm, real_data.clean
    assert rfm.index.is_unique
    assert len(rfm) == clean["CustomerID"].nunique()
    assert rfm["Recency"].min() >= 1
    assert rfm["Frequency"].min() >= 1
    assert (rfm["Monetary"] > 0).all()
    assert rfm["Monetary"].sum() == pytest.approx(clean["TotalPrice"].sum())
    assert rfm["Frequency"].sum() == clean["InvoiceNo"].nunique()
