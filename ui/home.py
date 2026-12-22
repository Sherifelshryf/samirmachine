"""Home page: project overview, workflow and navigation."""

from __future__ import annotations

import streamlit as st

from ui.state import active_result, require_data
from ui.theme import callout, esc, fmt_int, fmt_money, kpi_row, page_header, page_link, section

WORKFLOW = [
    ("1 · Data", "Load the real UCI Online Retail transactions (541K lines, 2010-2011)."),
    ("2 · Cleaning", "Remove duplicates, missing customers, cancellations, invalid prices and fees."),
    ("3 · RFM features", "One row per customer: Recency, Frequency, Monetary + 1-5 scores."),
    ("4 · Transform", "log1p to reduce skew, StandardScaler to equalise feature scales."),
    ("5 · K-Means", "Choose k with Elbow + Silhouette, train with a fixed random_state."),
    ("6 · Segments", "Name clusters from their real behaviour and recommend actions."),
]

PAGE_GUIDE = [
    ("pages/0_Data_Overview.py", "Data Overview & Cleaning",
     "Dataset profile, exploratory analysis and the documented cleaning steps."),
    ("pages/1_Executive_Dashboard.py", "Executive Dashboard",
     "Headline KPIs, revenue trends and segment contribution."),
    ("pages/2_RFM_Analysis.py", "RFM Analysis",
     "Distributions, 1-5 scoring and comparisons of Recency, Frequency and Monetary."),
    ("pages/3_ML_Clustering_Studio.py", "ML Clustering Studio",
     "Elbow, silhouette, PCA view, cluster profiles - choose and activate k."),
    ("pages/4_Customer_Segments.py", "Customer Segments",
     "Segment sizes, characteristics, revenue and marketing recommendations."),
    ("pages/5_Customer_Explorer.py", "Customer Explorer",
     "Search, filter, sort and export individual customers."),
    ("pages/6_Reports_Insights.py", "Reports & Insights",
     "Findings, model performance and downloadable CSV reports."),
]


def home() -> None:
    page_header(
        "RFM Customer Segment Studio",
        "Customer Intelligence & Behavioral Analytics Platform",
        "Understand who your customers are, how they buy, and where to focus marketing - "
        "using RFM analysis and K-Means clustering on real retail transactions.",
    )

    data = require_data()
    result = active_result()

    kpi_row([
        {"label": "Raw transactions", "value": fmt_int(data.report.raw_rows),
         "sub": "rows in Online Retail.xlsx"},
        {"label": "Clean transactions", "value": fmt_int(data.report.clean_rows),
         "sub": f"{data.report.total_removed / data.report.raw_rows:.1%} removed with documented rules"},
        {"label": "Customers", "value": fmt_int(len(data.rfm)), "sub": "one RFM profile each"},
        {"label": "Revenue analysed", "value": fmt_money(data.rfm["Monetary"].sum()),
         "sub": "valid purchases only"},
        {"label": "Active segments", "value": str(result.summary.shape[0]),
         "sub": f"K-Means with k = {result.model.k}",
         "help": "The number of clusters can be changed in the ML Clustering Studio."},
    ])

    section("What is RFM?", "Three simple behavioural signals that describe every customer.")
    c1, c2, c3 = st.columns(3)
    for col, (name, text) in zip((c1, c2, c3), [
        ("Recency", "How many days since the customer's last purchase. "
                    "Fewer days = more engaged."),
        ("Frequency", "How many separate orders (invoices) the customer placed. "
                      "More orders = more loyal."),
        ("Monetary", "How much money the customer spent in total. "
                     "Higher = more valuable."),
    ]):
        col.markdown(f'<div class="insight-card"><div class="insight-cat">{esc(name[0])}</div>'
                     f'<div class="insight-title">{esc(name)}</div>'
                     f'<div class="insight-text">{esc(text)}</div></div>', unsafe_allow_html=True)

    section("Machine learning workflow", "From raw transactions to actionable customer segments.")
    cols = st.columns(3)
    for i, (title, text) in enumerate(WORKFLOW):
        with cols[i % 3]:
            st.markdown(f'<div class="insight-card" style="margin-bottom:14px">'
                        f'<div class="insight-title">{esc(title)}</div>'
                        f'<div class="insight-text">{esc(text)}</div></div>', unsafe_allow_html=True)

    callout(
        "<b>Why unsupervised learning?</b> There is no column telling us which customers are "
        "'Champions' or 'At-Risk'. K-Means discovers groups of customers with similar behaviour "
        "on its own; we then interpret each group using its actual Recency, Frequency and "
        "Monetary values.", "violet",
    )

    section("Explore the platform")
    cols = st.columns(2)
    for i, (path, title, text) in enumerate(PAGE_GUIDE):
        with cols[i % 2]:
            page_link(path, title)
            st.caption(text)
