"""
Exploratory data analysis helpers.

All functions are pure: they take a DataFrame and return summary tables or
numbers computed from it. Nothing is hard-coded, so the numbers shown in the
dashboard always come from the actual data.
"""

from __future__ import annotations

import pandas as pd


def dataset_overview(df: pd.DataFrame) -> dict:
    """High-level facts about a transactions table (raw or clean)."""
    dates = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    revenue = df["Quantity"] * df["UnitPrice"]
    return {
        "records": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "unique_customers": int(df["CustomerID"].nunique()),
        "unique_invoices": int(df["InvoiceNo"].nunique()),
        "unique_products": int(df["StockCode"].nunique()),
        "countries": int(df["Country"].nunique()),
        "date_min": dates.min(),
        "date_max": dates.max(),
        "total_revenue": float(revenue.sum()),
        "cancellation_lines": int(df["InvoiceNo"].astype(str).str.startswith("C").sum()),
    }


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Column names, data types, missing values and unique counts."""
    return pd.DataFrame(
        {
            "Column": df.columns,
            "Data type": [str(t) for t in df.dtypes],
            "Missing values": df.isna().sum().values,
            "Missing %": (100 * df.isna().mean()).round(2).values,
            "Unique values": df.nunique().values,
        }
    )


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for Quantity, UnitPrice and line revenue."""
    tmp = pd.DataFrame(
        {
            "Quantity": df["Quantity"],
            "UnitPrice": df["UnitPrice"],
            "LineRevenue": df["Quantity"] * df["UnitPrice"],
        }
    )
    return tmp.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T.round(2)


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue, invoices, line items and active customers per calendar month."""
    tmp = df.assign(
        Month=pd.to_datetime(df["InvoiceDate"]).dt.to_period("M").dt.to_timestamp(),
        LineRevenue=df["Quantity"] * df["UnitPrice"],
    )
    out = (
        tmp.groupby("Month")
        .agg(
            Revenue=("LineRevenue", "sum"),
            Invoices=("InvoiceNo", "nunique"),
            LineItems=("InvoiceNo", "size"),
            ActiveCustomers=("CustomerID", "nunique"),
        )
        .reset_index()
    )
    return out


def country_summary(df: pd.DataFrame, top_n: int | None = 10) -> pd.DataFrame:
    """Revenue, customers and invoices per country, sorted by revenue."""
    tmp = df.assign(LineRevenue=df["Quantity"] * df["UnitPrice"])
    out = (
        tmp.groupby("Country")
        .agg(
            Revenue=("LineRevenue", "sum"),
            Customers=("CustomerID", "nunique"),
            Invoices=("InvoiceNo", "nunique"),
            LineItems=("InvoiceNo", "size"),
        )
        .sort_values("Revenue", ascending=False)
        .reset_index()
    )
    total = out["Revenue"].sum()
    out["Revenue share %"] = (100 * out["Revenue"] / total).round(2) if total else 0.0
    return out.head(top_n) if top_n else out


def top_products(df: pd.DataFrame, top_n: int = 10, by: str = "Quantity") -> pd.DataFrame:
    """Best-selling products, ranked by units sold ('Quantity') or 'Revenue'."""
    if by not in {"Quantity", "Revenue"}:
        raise ValueError("by must be 'Quantity' or 'Revenue'")
    tmp = df.assign(Revenue=df["Quantity"] * df["UnitPrice"])
    # A stock code can have slightly different descriptions; use the most common.
    names = (
        tmp.dropna(subset=["Description"])
        .groupby("StockCode")["Description"]
        .agg(lambda s: s.value_counts().index[0])
    )
    out = (
        tmp.groupby("StockCode")
        .agg(Quantity=("Quantity", "sum"), Revenue=("Revenue", "sum"),
             Invoices=("InvoiceNo", "nunique"))
        .sort_values(by, ascending=False)
        .head(top_n)
        .reset_index()
    )
    out.insert(1, "Description", out["StockCode"].map(names).fillna("(no description)"))
    return out


def pareto_share(values: pd.Series, top_fraction: float = 0.2) -> float:
    """Share (0-1) of the total contributed by the top `top_fraction` of values."""
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")
    values = values.sort_values(ascending=False)
    total = values.sum()
    if total == 0 or len(values) == 0:
        return 0.0
    n_top = max(1, int(round(len(values) * top_fraction)))
    return float(values.iloc[:n_top].sum() / total)
