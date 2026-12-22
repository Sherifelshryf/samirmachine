"""Executive Dashboard: headline KPIs, revenue trends and segment contribution."""

import streamlit as st

from src.eda import monthly_trend
from src.insights import business_insights, segment_insights
from src.visualization import ACCENT_2, line_over_time, revenue_by_segment_bar, segment_color_map, \
    segment_donut, share_comparison
from ui.state import active_result, require_data
from ui.theme import callout, fmt_int, fmt_money, insight_cards, kpi_row, page_header, page_link, plot, \
    section

page_header(
    "Executive overview",
    "Executive Dashboard",
    "The state of the customer base at a glance: who buys, how much, and which segments drive revenue.",
)

data = require_data()
result = active_result()
rfm, summary = data.rfm, result.summary
colors = segment_color_map(summary["Segment"].tolist())


@st.cache_data(show_spinner=False)
def monthly(fingerprint: str):
    return monthly_trend(require_data().clean)


trend = monthly(data.fingerprint)
total_revenue = rfm["Monetary"].sum()
n_invoices = int(rfm["Frequency"].sum())

kpi_row([
    {"label": "Total customers", "value": fmt_int(len(rfm)), "sub": "with at least one valid purchase"},
    {"label": "Total revenue", "value": fmt_money(total_revenue),
     "sub": f"{data.clean['InvoiceDate'].min():%b %Y} – {data.clean['InvoiceDate'].max():%b %Y}"},
    {"label": "Total transactions", "value": fmt_int(n_invoices), "sub": "valid invoices (orders)",
     "help": "Number of distinct invoices after cleaning."},
    {"label": "Avg customer value", "value": fmt_money(rfm["Monetary"].mean()),
     "sub": f"median {fmt_money(rfm['Monetary'].median())}",
     "help": "Mean Monetary value per customer. The median is much lower because spend is skewed."},
    {"label": "Avg order value", "value": fmt_money(total_revenue / n_invoices),
     "sub": f"{rfm['Frequency'].mean():.1f} orders per customer"},
])

section("Revenue trends", "Monthly totals from the cleaned transactions. The final month is partial.")
c1, c2 = st.columns(2)
with c1:
    plot(line_over_time(trend, "Month", "Revenue", "Monthly revenue", "Revenue", money=True))
with c2:
    plot(line_over_time(trend, "Month", "ActiveCustomers", "Active customers per month",
                        "Active customers", color=ACCENT_2))

section("Customer segments",
        f"Produced by the active K-Means model (k = {result.model.k}); labels are derived from each "
        "cluster's real Recency, Frequency and Monetary values.")
c1, c2 = st.columns(2)
with c1:
    plot(segment_donut(summary, "Customers", colors, "Customer distribution by segment"))
with c2:
    plot(revenue_by_segment_bar(summary, colors))
plot(share_comparison(summary))

top = summary.sort_values("RevenueShare", ascending=False).iloc[0]
callout(
    f"<b>{top['Segment']}</b> represent only {top['CustomerShare']:.1f}% of customers but "
    f"{top['RevenueShare']:.1f}% of revenue. Bars where revenue share exceeds customer share mark the "
    "segments that are worth more than their size suggests.", "violet",
)

section("Key business insights")
insight_cards(segment_insights(summary) + business_insights(data.clean, rfm), columns=3)
page_link("pages/4_Customer_Segments.py", "See segment details and recommendations")
