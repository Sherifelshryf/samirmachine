"""
RFM feature engineering and 1-5 scoring.

Definitions (one row per customer)
----------------------------------
Recency   : days between the customer's latest purchase and the reference date.
            Lower = better (bought more recently).
Frequency : number of distinct valid invoices (shopping trips / orders).
Monetary  : total spend = sum of Quantity x UnitPrice over all valid lines.

Reference date
--------------
The dataset ends on 2011-12-09. If we measured recency against *today*, every
customer would look inactive for years. Instead we "stand" on the day after the
last transaction in the data (max date + 1 day). This simulates running the
analysis right after the data was extracted, and guarantees that the most
recent customers get Recency = 1 instead of 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import N_SCORE_BINS, RFM_FEATURES


def reference_date(transactions: pd.DataFrame) -> pd.Timestamp:
    """Return the analysis date: the day after the last transaction (at midnight)."""
    if transactions.empty:
        raise ValueError("Cannot compute a reference date from an empty table.")
    return pd.Timestamp(transactions["InvoiceDate"].max()).normalize() + pd.Timedelta(days=1)


def compute_rfm(transactions: pd.DataFrame, ref_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """
    Aggregate cleaned transactions into one RFM row per customer.

    Parameters
    ----------
    transactions : cleaned transactions with CustomerID, InvoiceNo, InvoiceDate, TotalPrice.
    ref_date     : analysis date; defaults to `reference_date(transactions)`.

    Returns
    -------
    DataFrame indexed by CustomerID with Recency, Frequency, Monetary and
    supporting columns (first/last purchase, items, country).
    """
    required = {"CustomerID", "InvoiceNo", "InvoiceDate", "TotalPrice", "Quantity", "Country"}
    missing = required - set(transactions.columns)
    if missing:
        raise ValueError(f"Transactions are missing columns: {sorted(missing)}")
    if transactions.empty:
        raise ValueError("No transactions available to compute RFM.")

    ref_date = reference_date(transactions) if ref_date is None else pd.Timestamp(ref_date)

    rfm = transactions.groupby("CustomerID").agg(
        LastPurchase=("InvoiceDate", "max"),
        FirstPurchase=("InvoiceDate", "min"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
        TotalItems=("Quantity", "sum"),
        # The most common country of a customer's purchases
        Country=("Country", lambda s: s.mode().iloc[0]),
    )
    # Calendar-day difference: a purchase on the last day of data -> Recency 1.
    rfm["Recency"] = (ref_date - rfm["LastPurchase"].dt.normalize()).dt.days.astype("int64")
    rfm["Tenure"] = (ref_date - rfm["FirstPurchase"].dt.normalize()).dt.days.astype("int64")
    rfm["AvgOrderValue"] = rfm["Monetary"] / rfm["Frequency"]

    cols = [*RFM_FEATURES, "AvgOrderValue", "TotalItems", "Tenure",
            "FirstPurchase", "LastPurchase", "Country"]
    return rfm[cols].sort_index()


def _quantile_score(values: pd.Series, higher_is_better: bool, n_bins: int = N_SCORE_BINS) -> pd.Series:
    """
    Convert values into 1..n_bins scores using percentile ranks.

    * `rank(pct=True, method='average')` gives each customer their percentile
      (0-1]. Tied customers share the same average rank, so customers with
      identical behaviour always get the *same* score.
    * The percentile is mapped to 1..n_bins (each score ~ one quintile).
    * For Recency, lower values are better, so the score is reversed.

    Because Frequency has heavy ties (many customers ordered exactly once),
    some score levels may be empty for Frequency - this is expected and more
    honest than splitting identical customers into different scores.
    """
    pct = values.rank(pct=True, method="average")
    score = np.ceil(pct * n_bins).clip(1, n_bins).astype("int64")
    if not higher_is_better:
        score = (n_bins + 1) - score
    return score


def score_rfm(rfm: pd.DataFrame, n_bins: int = N_SCORE_BINS) -> pd.DataFrame:
    """
    Add R/F/M scores (1 = worst, 5 = best), a 3-digit RFM code and a total score.

    R_Score 5 = bought most recently;   1 = longest time since last purchase.
    F_Score 5 = most frequent orders;   1 = fewest orders.
    M_Score 5 = highest total spend;    1 = lowest spend.
    """
    if rfm.empty:
        raise ValueError("RFM table is empty.")
    out = rfm.copy()
    out["R_Score"] = _quantile_score(out["Recency"], higher_is_better=False, n_bins=n_bins)
    out["F_Score"] = _quantile_score(out["Frequency"], higher_is_better=True, n_bins=n_bins)
    out["M_Score"] = _quantile_score(out["Monetary"], higher_is_better=True, n_bins=n_bins)
    out["RFM_Code"] = (
        out["R_Score"].astype(str) + out["F_Score"].astype(str) + out["M_Score"].astype(str)
    )
    out["RFM_Score"] = out[["R_Score", "F_Score", "M_Score"]].sum(axis=1)
    return out


def score_value_ranges(scored: pd.DataFrame) -> pd.DataFrame:
    """Actual Recency/Frequency/Monetary value range covered by each score level."""
    rows = []
    for feature, score_col in [("Recency", "R_Score"), ("Frequency", "F_Score"),
                               ("Monetary", "M_Score")]:
        grp = scored.groupby(score_col)[feature].agg(["min", "max", "median", "count"])
        for score, r in grp.iterrows():
            rows.append({
                "Feature": feature,
                "Score": int(score),
                "Min": r["min"],
                "Max": r["max"],
                "Median": r["median"],
                "Customers": int(r["count"]),
            })
    return pd.DataFrame(rows)


def rfm_descriptive_stats(rfm: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics (plus skewness) of the three RFM features."""
    stats = rfm[RFM_FEATURES].describe().T
    stats["skewness"] = rfm[RFM_FEATURES].skew()
    return stats.round(2)
