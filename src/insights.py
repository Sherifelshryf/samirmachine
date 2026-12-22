"""
Business insights and plain-language findings.

Every sentence produced here is built from numbers computed on the actual
data at run time - nothing is hard-coded - so the text stays correct if the
dataset, the cleaning rules or the chosen number of clusters change.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.eda import country_summary, monthly_trend, pareto_share
from src.evaluation import interpret_silhouette


@dataclass
class Insight:
    """A single finding: short title, explanation and a headline value."""

    title: str
    text: str
    value: str = ""
    category: str = "Business"


def _money(x: float) -> str:
    if abs(x) >= 1_000_000:
        return f"£{x / 1_000_000:.2f}M"
    if abs(x) >= 1_000:
        return f"£{x / 1_000:.1f}K"
    return f"£{x:,.0f}"


def business_insights(clean: pd.DataFrame, rfm: pd.DataFrame) -> list[Insight]:
    """Findings about revenue concentration, geography, seasonality and retention."""
    insights: list[Insight] = []

    # Revenue concentration (Pareto principle)
    top20 = pareto_share(rfm["Monetary"], 0.20)
    insights.append(Insight(
        "Revenue is highly concentrated",
        f"The top 20% of customers generate {top20:.0%} of revenue. Protecting this small "
        "group matters more than any broad campaign.",
        f"{top20:.0%}",
    ))

    # One-time buyers
    one_time = (rfm["Frequency"] == 1).mean()
    insights.append(Insight(
        "Many customers buy only once",
        f"{one_time:.0%} of customers placed a single order. Converting first-time buyers into "
        "repeat buyers is the biggest growth lever.",
        f"{one_time:.0%}",
        "Behaviour",
    ))

    # Inactivity
    inactive = (rfm["Recency"] > 90).mean()
    insights.append(Insight(
        "A large share of customers is inactive",
        f"{inactive:.0%} of customers have not purchased in the last 90 days "
        f"(median recency: {rfm['Recency'].median():.0f} days).",
        f"{inactive:.0%}",
        "Behaviour",
    ))

    # Geography
    countries = country_summary(clean, top_n=None)
    top_country = countries.iloc[0]
    insights.append(Insight(
        f"{top_country['Country']} dominates revenue",
        f"{top_country['Country']} accounts for {top_country['Revenue share %']:.1f}% of revenue "
        f"across {len(countries)} countries. The international customer base is small but "
        "a potential growth area.",
        f"{top_country['Revenue share %']:.0f}%",
        "Geography",
    ))

    # Seasonality - only use complete months for the peak
    trend = monthly_trend(clean)
    last_date = pd.Timestamp(clean["InvoiceDate"].max())
    month_end = last_date + pd.offsets.MonthEnd(0)
    complete = trend if last_date.normalize() >= month_end.normalize() else trend.iloc[:-1]
    if not complete.empty:
        peak = complete.loc[complete["Revenue"].idxmax()]
        insights.append(Insight(
            "Strong pre-Christmas seasonality",
            f"The best complete month is {peak['Month']:%B %Y} with {_money(peak['Revenue'])} revenue. "
            f"Note: the data ends on {last_date:%d %B %Y}, so the final month is partial "
            "and should not be read as a drop in sales.",
            f"{peak['Month']:%b %Y}",
            "Seasonality",
        ))

    # Average order value
    aov = rfm["Monetary"].sum() / rfm["Frequency"].sum()
    insights.append(Insight(
        "Wholesale-sized orders",
        f"The average order is worth {_money(aov)}, and the median customer spent "
        f"{_money(rfm['Monetary'].median())} in total - consistent with many customers "
        "being small businesses / wholesalers.",
        _money(aov),
        "Behaviour",
    ))
    return insights


def segment_insights(summary: pd.DataFrame) -> list[Insight]:
    """Findings that compare segments (customer share vs revenue share)."""
    if summary.empty:
        return []
    insights: list[Insight] = []
    top = summary.sort_values("RevenueShare", ascending=False).iloc[0]
    insights.append(Insight(
        f"{top['Segment']} drive the business",
        f"{top['Segment']} are {top['CustomerShare']:.1f}% of customers but produce "
        f"{top['RevenueShare']:.1f}% of revenue (average spend {_money(top['AvgMonetary'])}).",
        f"{top['RevenueShare']:.0f}%",
        "Segments",
    ))
    largest = summary.sort_values("Customers", ascending=False).iloc[0]
    insights.append(Insight(
        f"Largest group: {largest['Segment']}",
        f"{largest['Customers']:,} customers ({largest['CustomerShare']:.1f}%) with an average "
        f"of {largest['AvgFrequency']:.1f} orders and {largest['AvgRecency']:.0f} days since "
        f"the last purchase, generating {largest['RevenueShare']:.1f}% of revenue.",
        f"{largest['CustomerShare']:.0f}%",
        "Segments",
    ))
    at_risk = summary[summary["BaseSegment"].isin(["At-Risk Customers", "Needs Attention"])]
    if not at_risk.empty:
        insights.append(Insight(
            "Revenue at risk",
            f"{at_risk['Customers'].sum():,} customers in "
            f"{', '.join(at_risk['Segment'])} generated {_money(at_risk['Revenue'].sum())} "
            f"({at_risk['RevenueShare'].sum():.1f}% of revenue) but are drifting away - "
            "a priority for retention campaigns.",
            _money(at_risk["Revenue"].sum()),
            "Segments",
        ))
    return insights


def model_insights(quality: dict, recommendation: dict, k: int, stability: pd.DataFrame | None = None
                   ) -> list[Insight]:
    """Plain-language summary of model quality for the selected k."""
    sil = quality["silhouette"]
    out = [
        Insight(
            "Cluster separation",
            f"Silhouette score {sil:.3f} for k={k}: {interpret_silhouette(sil)}. "
            f"{quality['negative_silhouette_pct']:.1f}% of customers sit closer to another "
            "cluster than to their own, showing that segment borders are soft.",
            f"{sil:.3f}",
            "Model",
        ),
        Insight(
            "Choice of k",
            f"The elbow method suggests k={recommendation['elbow_k']}; the silhouette score is "
            f"highest at k={recommendation['best_silhouette_k']} (and at "
            f"k={recommendation['best_silhouette_k_business']} among k>=3). "
            f"The selected model uses k={k}.",
            f"k={k}",
            "Model",
        ),
    ]
    if stability is not None and not stability.empty:
        out.append(Insight(
            "Reproducibility",
            f"Re-training with {len(stability)} different random seeds gives an average "
            f"Adjusted Rand Index of {stability['ARI'].mean():.3f} (min {stability['ARI'].min():.3f}); "
            "values near 1 mean the same customers are grouped together every time.",
            f"{stability['ARI'].mean():.2f}",
            "Model",
        ))
    return out
