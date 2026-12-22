"""
Data cleaning pipeline for the Online Retail transactions.

Every rule removes rows for a documented reason and is recorded in a
`CleaningReport`, so the dashboard and notebook can show exactly how many
records were removed at each step and why. The raw DataFrame passed in is
never modified: the function works on a copy.

Cleaning steps (in order)
-------------------------
1. Standardise data types (text identifiers, datetimes, numerics).
2. Remove exact duplicate rows (the same line recorded twice).
3. Remove rows without a CustomerID (RFM is a per-customer analysis).
4. Remove cancellation lines ('C' invoices) *and* the original purchase lines
   they exactly reverse (otherwise refunded orders would still count as spend).
5. Remove other non-standard invoices (e.g. 'A' bad-debt adjustments).
6. Remove remaining lines with zero or negative quantity.
7. Remove lines with zero or negative unit price.
8. Remove non-product stock codes (postage, fees, manual adjustments).
9. Compute TotalPrice = Quantity x UnitPrice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.config import NON_PRODUCT_STOCK_CODES


@dataclass
class CleaningStep:
    """One row of the cleaning audit trail."""

    step: str
    reason: str
    rows_before: int
    rows_after: int

    @property
    def rows_removed(self) -> int:
        return self.rows_before - self.rows_after


@dataclass
class CleaningReport:
    """Audit trail of the full cleaning pipeline."""

    raw_rows: int
    steps: list[CleaningStep] = field(default_factory=list)
    matched_cancellation_pairs: int = 0

    @property
    def clean_rows(self) -> int:
        return self.steps[-1].rows_after if self.steps else self.raw_rows

    @property
    def total_removed(self) -> int:
        return self.raw_rows - self.clean_rows

    def to_frame(self) -> pd.DataFrame:
        """Return the audit trail as a table (one row per step)."""
        rows = [
            {
                "Step": s.step,
                "Rows before": s.rows_before,
                "Rows removed": s.rows_removed,
                "Rows after": s.rows_after,
                "% of raw removed": round(100 * s.rows_removed / self.raw_rows, 2)
                if self.raw_rows
                else 0.0,
                "Reason": s.reason,
            }
            for s in self.steps
        ]
        return pd.DataFrame(rows)


def standardise_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix incorrect or inconsistent data types.

    * InvoiceNo / StockCode: text, trimmed; StockCode upper-cased so that
      'm' and 'M' are treated as the same code.
    * Description / Country: trimmed text.
    * InvoiceDate: datetime. Quantity / UnitPrice / CustomerID: numeric.
    Values that cannot be converted become missing (NaN/NaT).
    """
    out = df.copy()
    out["InvoiceNo"] = out["InvoiceNo"].astype(str).str.strip().str.upper()
    out["StockCode"] = out["StockCode"].astype(str).str.strip().str.upper()
    out["Description"] = out["Description"].astype("string").str.strip()
    out["Country"] = out["Country"].astype("string").str.strip()
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"], errors="coerce")
    out["Quantity"] = pd.to_numeric(out["Quantity"], errors="coerce")
    out["UnitPrice"] = pd.to_numeric(out["UnitPrice"], errors="coerce")
    out["CustomerID"] = pd.to_numeric(out["CustomerID"], errors="coerce")
    return out


def find_reversed_purchases(df: pd.DataFrame) -> pd.Index:
    """
    Find purchase lines that were later cancelled by an exact reversal.

    A cancellation line (InvoiceNo starting with 'C', negative quantity) is
    matched to the most recent earlier purchase line of the *same customer*,
    *same product* and *same absolute quantity*. Matching is done with
    `pd.merge_asof`, which looks backwards in time.

    Partial cancellations (different quantity) are not matched; their
    original purchase remains in the data. This is a documented limitation.

    Returns
    -------
    pd.Index
        Index labels (from `df`) of the purchase lines to remove.
    """
    is_cancel = df["InvoiceNo"].str.startswith("C")
    cancels = df.loc[is_cancel & (df["Quantity"] < 0)].copy()
    purchases = df.loc[~is_cancel & (df["Quantity"] > 0)].copy()
    if cancels.empty or purchases.empty:
        return pd.Index([])

    cancels["MatchQty"] = -cancels["Quantity"]
    purchases["MatchQty"] = purchases["Quantity"]
    purchases["PurchaseIndex"] = purchases.index

    keys = ["CustomerID", "StockCode", "MatchQty"]
    matched = pd.merge_asof(
        cancels[["InvoiceDate", *keys]].sort_values("InvoiceDate"),
        purchases[["InvoiceDate", *keys, "PurchaseIndex"]].sort_values("InvoiceDate"),
        on="InvoiceDate",
        by=keys,
        direction="backward",
    )
    return pd.Index(matched["PurchaseIndex"].dropna().astype(int).unique())


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """
    Run the full cleaning pipeline.

    Parameters
    ----------
    raw : pd.DataFrame
        Raw transactions as returned by `data_loader.load_dataset`.

    Returns
    -------
    (clean_df, report)
        clean_df : one row per valid purchased product line, with a TotalPrice column.
        report   : CleaningReport describing every step.
    """
    report = CleaningReport(raw_rows=len(raw))

    def record(step: str, reason: str, before: int, after: pd.DataFrame) -> None:
        report.steps.append(CleaningStep(step, reason, before, len(after)))

    # 1. Data types ----------------------------------------------------------
    n = len(raw)
    df = standardise_types(raw)
    df = df.dropna(subset=["InvoiceDate", "Quantity", "UnitPrice"])
    record(
        "1. Standardise data types",
        "Identifiers stored as trimmed text, dates as datetime, quantities and "
        "prices as numbers. Rows whose date/quantity/price could not be parsed are removed.",
        n,
        df,
    )

    # 2. Exact duplicates ------------------------------------------------------
    n = len(df)
    df = df.drop_duplicates()
    record(
        "2. Remove exact duplicates",
        "Identical rows (same invoice, product, quantity, time, price, customer) are "
        "data-entry repeats and would double-count spending.",
        n,
        df,
    )

    # 3. Missing CustomerID ----------------------------------------------------
    n = len(df)
    df = df.dropna(subset=["CustomerID"])
    record(
        "3. Remove missing CustomerID",
        "RFM describes individual customers. A transaction without a customer "
        "cannot be attributed to anyone, so it cannot contribute to any RFM profile.",
        n,
        df,
    )

    # 4. Cancellations + the purchases they reverse ---------------------------
    n = len(df)
    reversed_idx = find_reversed_purchases(df)
    report.matched_cancellation_pairs = len(reversed_idx)
    is_cancel = df["InvoiceNo"].str.startswith("C")
    df = df.loc[~is_cancel & ~df.index.isin(reversed_idx)]
    record(
        "4. Remove cancellations and reversed purchases",
        f"Cancellation invoices (prefix 'C') are refunds, not purchases. "
        f"{len(reversed_idx):,} original purchase lines that were exactly cancelled "
        "(same customer, product and quantity) are removed too, so refunded orders "
        "are not counted as spending.",
        n,
        df,
    )

    # 5. Other non-standard invoices -------------------------------------------
    n = len(df)
    df = df.loc[df["InvoiceNo"].str.fullmatch(r"\d+")]
    record(
        "5. Remove non-standard invoices",
        "Invoice numbers that are not purely numeric (e.g. 'A' bad-debt adjustments) "
        "are accounting entries rather than sales.",
        n,
        df,
    )

    # 6. Non-positive quantity -------------------------------------------------
    n = len(df)
    df = df.loc[df["Quantity"] > 0]
    record(
        "6. Remove zero/negative quantity",
        "A sale must contain at least one item. Remaining negative quantities are "
        "stock corrections or returns without a 'C' invoice.",
        n,
        df,
    )

    # 7. Non-positive unit price ----------------------------------------------
    n = len(df)
    df = df.loc[df["UnitPrice"] > 0]
    record(
        "7. Remove zero/negative unit price",
        "Items with a price of 0 are free samples or system adjustments; they carry "
        "no monetary value and would distort average-price statistics.",
        n,
        df,
    )

    # 8. Non-product stock codes ----------------------------------------------
    n = len(df)
    df = df.loc[~df["StockCode"].isin(NON_PRODUCT_STOCK_CODES.keys())]
    record(
        "8. Remove non-product stock codes",
        "Codes such as POST (postage), M (manual), D (discount), BANK CHARGES and "
        "AMAZONFEE are fees or adjustments, not products the customer chose to buy.",
        n,
        df,
    )

    # 9. Final types + TotalPrice ---------------------------------------------
    df = df.copy()
    df["CustomerID"] = df["CustomerID"].astype("int64")
    df["Quantity"] = df["Quantity"].astype("int64")
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    df = df.sort_values("InvoiceDate").reset_index(drop=True)

    return df, report
