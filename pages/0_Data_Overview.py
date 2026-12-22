"""Data Overview & Cleaning: dataset profile, exploratory analysis and preprocessing audit."""

import plotly.graph_objects as go
import streamlit as st

from src import eda
from src.config import NON_PRODUCT_STOCK_CODES
from src.visualization import ACCENT, ACCENT_2, SERIES, SURFACE, TEXT_MUTED, _finish, histogram, \
    horizontal_bar, line_over_time
from ui.state import require_data
from ui.theme import callout, fmt_int, fmt_money, kpi_row, page_header, plot, section

page_header(
    "Data foundation",
    "Data Overview & Cleaning",
    "Profile of the raw UCI Online Retail dataset, exploratory analysis, and every cleaning "
    "decision with the number of records it affected.",
)

data = require_data()


@st.cache_data(show_spinner="Computing EDA tables ...")
def eda_tables(fingerprint: str, version: str) -> dict:
    """EDA summaries for the raw or cleaned table (cached per dataset version)."""
    d = require_data()
    df = d.raw if version == "Raw" else d.clean
    return {
        "overview": eda.dataset_overview(df),
        "columns": eda.column_summary(df),
        "numeric": eda.numeric_summary(df),
        "monthly": eda.monthly_trend(df),
        "countries": eda.country_summary(df, top_n=10),
        "products_qty": eda.top_products(df, 10, "Quantity"),
        "products_rev": eda.top_products(df, 10, "Revenue"),
    }


raw_t = eda_tables(data.fingerprint, "Raw")
raw_ov = raw_t["overview"]

tab_profile, tab_eda, tab_clean = st.tabs(["Dataset profile", "Exploratory analysis", "Data cleaning"])

# --------------------------------------------------------------------------- #
with tab_profile:
    missing_cust = int(data.raw["CustomerID"].isna().sum())
    kpi_row([
        {"label": "Records", "value": fmt_int(raw_ov["records"]), "sub": f"{raw_ov['columns']} columns"},
        {"label": "Unique customers", "value": fmt_int(raw_ov["unique_customers"]),
         "sub": "non-missing CustomerID"},
        {"label": "Unique invoices", "value": fmt_int(raw_ov["unique_invoices"]),
         "sub": f"{fmt_int(raw_ov['cancellation_lines'])} cancellation lines"},
        {"label": "Date range", "value": f"{raw_ov['date_min']:%d %b %Y}",
         "sub": f"to {raw_ov['date_max']:%d %b %Y}"},
    ])
    kpi_row([
        {"label": "Missing CustomerID", "value": fmt_int(missing_cust),
         "sub": f"{missing_cust / raw_ov['records']:.1%} of rows"},
        {"label": "Duplicate rows", "value": fmt_int(raw_ov["duplicates"]), "sub": "exact copies"},
        {"label": "Products", "value": fmt_int(raw_ov["unique_products"]), "sub": "distinct stock codes"},
        {"label": "Countries", "value": fmt_int(raw_ov["countries"]), "sub": "customer locations"},
    ])

    section("Columns, data types and missing values",
            "As read from the Excel file (identifier columns read as text because they mix digits and letters).")
    st.dataframe(raw_t["columns"], hide_index=True)

    section("Transaction and revenue statistics (raw)",
            "LineRevenue = Quantity × UnitPrice for each row, before any cleaning.")
    st.dataframe(raw_t["numeric"])

    neg_qty = int((data.raw["Quantity"] <= 0).sum())
    bad_price = int((data.raw["UnitPrice"] <= 0).sum())
    callout(
        f"<b>Key observations.</b> {missing_cust / raw_ov['records']:.0%} of rows have no CustomerID, "
        f"so they cannot be used for customer-level analysis. {fmt_int(neg_qty)} rows have zero or "
        f"negative quantity (mostly cancellations, invoice numbers starting with 'C') and "
        f"{fmt_int(bad_price)} rows have a zero or negative price. The minimum and maximum quantities "
        f"({raw_t['numeric'].loc['Quantity', 'min']:,.0f} / {raw_t['numeric'].loc['Quantity', 'max']:,.0f}) "
        "show extreme order-and-cancel pairs. All of this must be cleaned before RFM is meaningful."
    )

    section("Sample of raw records")
    st.dataframe(data.raw.head(200), hide_index=True, height=320)

# --------------------------------------------------------------------------- #
with tab_eda:
    version = st.radio(
        "Data version", ["Cleaned", "Raw"], horizontal=True,
        help="Cleaned = the data used for RFM and clustering. Raw = the file exactly as provided.",
    )
    t = eda_tables(data.fingerprint, version)
    monthly = t["monthly"]
    last_date = t["overview"]["date_max"]

    c1, c2 = st.columns(2)
    with c1:
        plot(line_over_time(monthly, "Month", "Invoices", "Transactions (invoices) per month", "Invoices"))
    with c2:
        plot(line_over_time(monthly, "Month", "Revenue", "Revenue per month", "Revenue", money=True,
                            color=ACCENT_2))
    # Peak / lowest are computed on complete months only (the final month is partial).
    complete = monthly.iloc[:-1] if len(monthly) > 1 else monthly
    peak = complete.loc[complete["Revenue"].idxmax()]
    low = complete.loc[complete["Revenue"].idxmin()]
    callout(
        f"Among complete months, revenue peaks in <b>{peak['Month']:%B %Y}</b> "
        f"({fmt_money(peak['Revenue'])}, {fmt_int(peak['Invoices'])} invoices) and is lowest in "
        f"{low['Month']:%B %Y} ({fmt_money(low['Revenue'])}), showing strong seasonality ahead of the "
        f"holiday period. <b>The last month is partial</b> - the data stops on "
        f"{last_date:%d %B %Y} - so its lower value is not a real decline."
    )

    c1, c2 = st.columns(2)
    with c1:
        plot(horizontal_bar(t["countries"], "Revenue", "Country", "Top 10 countries by revenue",
                            "Revenue (£)", money=True, hover_cols=["Customers", "Revenue share %"]))
    with c2:
        by = st.segmented_control("Rank products by", ["Quantity", "Revenue"], default="Quantity",
                                  key="prod_rank") or "Quantity"
        prod = t["products_qty"] if by == "Quantity" else t["products_rev"]
        prod = prod.assign(Label=prod["Description"].str.slice(0, 32))
        plot(horizontal_bar(prod, by, "Label", f"Top 10 products by {by.lower()}",
                            "Units sold" if by == "Quantity" else "Revenue (£)",
                            money=by == "Revenue", color=SERIES[2], hover_cols=["StockCode"]))
    top_country = t["countries"].iloc[0]
    others = t["countries"].iloc[1:4]
    runners_up = ", ".join(
        f"{name} ({share:.1f}%)" for name, share in zip(others["Country"], others["Revenue share %"])
    )
    callout(
        f"<b>{top_country['Country']}</b> generates {top_country['Revenue share %']:.1f}% of "
        f"{version.lower()} revenue. The next largest markets are {runners_up} - "
        "the international business is a long tail of much smaller countries."
    )

    df = data.clean if version == "Cleaned" else data.raw
    c1, c2 = st.columns(2)
    with c1:
        plot(histogram(df["Quantity"], "Distribution of quantity per line", "Quantity",
                       log_y=True, clip_quantile=0.99))
    with c2:
        plot(histogram(df["UnitPrice"], "Distribution of unit price", "Unit price (£)",
                       log_y=True, clip_quantile=0.99, color=SERIES[6]))
    callout(
        "Both distributions are strongly <b>right-skewed</b>: most lines contain a few cheap items, "
        "while a small number of wholesale orders are very large. The charts show the central 98% of "
        "values on a log-scaled count axis so the shape is visible; extreme values still exist in the data. "
        "The same skew appears in customer spending, which is why the model later applies a log transform."
    )

# --------------------------------------------------------------------------- #
with tab_clean:
    rep = data.report
    kpi_row([
        {"label": "Before cleaning", "value": fmt_int(rep.raw_rows), "sub": "raw rows"},
        {"label": "After cleaning", "value": fmt_int(rep.clean_rows), "sub": "valid purchase lines"},
        {"label": "Removed", "value": fmt_int(rep.total_removed),
         "sub": f"{rep.total_removed / rep.raw_rows:.1%} of raw rows"},
        {"label": "Revenue kept", "value": fmt_money(data.clean["TotalPrice"].sum()),
         "sub": "sum of Quantity × UnitPrice"},
    ])
    callout(
        "<b>The original Excel file is never modified.</b> Cleaning runs on an in-memory copy, and the same "
        "cleaned table feeds every page, the notebook and the saved model. Each rule below states why the "
        "rows were removed."
    )

    steps = rep.to_frame()
    section("Cleaning audit trail")
    st.dataframe(
        steps, hide_index=True,
        column_config={
            "Reason": st.column_config.TextColumn(width="large"),
            "% of raw removed": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )

    labels = ["Raw data"] + [s.split(". ", 1)[1] for s in steps["Step"]]
    values = [rep.raw_rows] + steps["Rows after"].tolist()
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=ACCENT,
        marker_line=dict(color=SURFACE, width=2),
        text=[f"{v:,}" for v in values], textposition="outside", cliponaxis=False,
        textfont=dict(color=TEXT_MUTED, size=11),
        hovertemplate="%{y}<br>Rows remaining: %{x:,}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="Rows remaining")
    plot(_finish(fig, "Rows remaining after each cleaning step", 420))

    section("Why these rules?")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
- **Missing CustomerID** - RFM is calculated per customer; anonymous rows cannot be attributed.
- **Duplicates** - identical rows would double-count orders and spend.
- **Cancellations** - invoices starting with **C** are refunds. We also remove the
  **{rep.matched_cancellation_pairs:,} original purchase lines** that were exactly cancelled
  (same customer, product and quantity); otherwise a refunded order would still count as spending.
- **Zero / negative quantity or price** - not valid sales (adjustments, free samples).
"""
        )
    with c2:
        st.markdown("**Non-product stock codes removed** (fees and adjustments, not merchandise):")
        st.dataframe(
            {"Stock code": list(NON_PRODUCT_STOCK_CODES), "Meaning": list(NON_PRODUCT_STOCK_CODES.values())},
            hide_index=True, height=250,
        )
    callout(
        "<b>New feature:</b> <code>TotalPrice = Quantity × UnitPrice</code> is computed for every clean "
        "line and summed per customer to obtain the Monetary value. "
        "<b>Limitation:</b> partial cancellations (a different quantity from the original line) cannot be "
        "matched exactly, so a small amount of refunded value may remain.", "violet",
    )
    section("Sample of cleaned records")
    st.dataframe(data.clean.head(200), hide_index=True, height=320)
