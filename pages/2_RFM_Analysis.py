"""RFM Analysis: distributions, 1-5 scoring, comparisons and the customer RFM table."""

import plotly.graph_objects as go
import streamlit as st

from src.rfm_analysis import reference_date, rfm_descriptive_stats, score_value_ranges
from src.visualization import SEQUENTIAL, TEXT, _finish, rf_heatmap, rfm_distributions, rfm_scatter, \
    score_distribution, segment_color_map
from ui.state import active_result, require_data
from ui.theme import callout, fmt_money, kpi_row, page_header, plot, section

page_header(
    "Feature engineering",
    "RFM Analysis",
    "Each customer is summarised by three behavioural features - Recency, Frequency and Monetary - "
    "and scored from 1 (worst) to 5 (best).",
)

data = require_data()
result = active_result()
rfm = result.segmented  # scored RFM table + active segment labels
ref = reference_date(data.clean)

kpi_row([
    {"label": "Reference date", "value": f"{ref:%d %b %Y}",
     "sub": f"last transaction + 1 day ({data.clean['InvoiceDate'].max():%d %b %Y})",
     "help": "Recency is measured from this date."},
    {"label": "Median recency", "value": f"{rfm['Recency'].median():.0f} days",
     "sub": f"mean {rfm['Recency'].mean():.0f} days"},
    {"label": "Median frequency", "value": f"{rfm['Frequency'].median():.0f} orders",
     "sub": f"mean {rfm['Frequency'].mean():.1f} orders"},
    {"label": "Median monetary", "value": fmt_money(rfm["Monetary"].median()),
     "sub": f"mean {fmt_money(rfm['Monetary'].mean())}"},
])

callout(
    f"<b>Why this reference date?</b> The data ends on {data.clean['InvoiceDate'].max():%d %B %Y}. "
    "Measuring recency from today would make every customer look inactive for years. Using the day "
    "after the last transaction simulates running the analysis right after the data was extracted, "
    "and the most recent customers get Recency = 1 day rather than 0."
)

tab_dist, tab_score, tab_compare, tab_table = st.tabs(
    ["Distributions", "RFM scoring", "Comparisons", "Customer RFM table"])

# --------------------------------------------------------------------------- #
with tab_dist:
    log_scale = st.toggle("Show log1p-transformed values", value=False,
                          help="log(1 + x) is the transformation used before clustering.")
    plot(rfm_distributions(rfm, log_scale=log_scale))
    section("Descriptive statistics")
    stats = rfm_descriptive_stats(rfm)
    st.dataframe(stats)
    callout(
        f"All three features are <b>right-skewed</b> (skewness: Recency {stats.loc['Recency', 'skewness']:.1f}, "
        f"Frequency {stats.loc['Frequency', 'skewness']:.1f}, Monetary {stats.loc['Monetary', 'skewness']:.1f}). "
        "Most customers buy a few times and spend modestly, while a handful of wholesale customers "
        "place hundreds of orders. Toggle the log view to see how log1p makes the distributions far more "
        "symmetric - this is why the clustering model uses it."
    )
    c1, c2 = st.columns(2)
    cols = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "Country"]
    with c1:
        section("Top 10 customers by monetary value")
        st.dataframe(rfm.nlargest(10, "Monetary")[cols], column_config={
            "Monetary": st.column_config.NumberColumn(format="£%.2f"),
            "AvgOrderValue": st.column_config.NumberColumn("Avg order", format="£%.2f")})
    with c2:
        section("Top 10 customers by purchase frequency")
        st.dataframe(rfm.nlargest(10, "Frequency")[cols], column_config={
            "Monetary": st.column_config.NumberColumn(format="£%.2f"),
            "AvgOrderValue": st.column_config.NumberColumn("Avg order", format="£%.2f")})

# --------------------------------------------------------------------------- #
with tab_score:
    st.markdown(
        """
**How scores are calculated.** Each customer's percentile rank is computed for every feature and
mapped to 1–5 (roughly one quintile per score).

| Score | Recency (R) | Frequency (F) | Monetary (M) |
|---|---|---|---|
| **5** | bought most recently (fewest days) | most orders | highest spend |
| **1** | longest time since last purchase | fewest orders | lowest spend |

For **Recency the scale is reversed**: a *low* number of days is *good*, so it receives a *high* score.
Customers with identical values always receive the same score (ties share an average rank).
"""
    )
    plot(score_distribution(rfm))
    ranges = score_value_ranges(rfm)
    missing_f = sorted(set(range(1, 6)) - set(rfm["F_Score"].unique()))
    if missing_f:
        callout(
            f"<b>Why is F score {', '.join(map(str, missing_f))} empty?</b> "
            f"{(rfm['Frequency'] == 1).mean():.0%} of customers ordered exactly once. They are tied, so they "
            "all receive the same score instead of being split arbitrarily - the next score level starts at "
            "the next distinct frequency.", "warn",
        )
    section("Value range covered by each score")
    st.dataframe(ranges, hide_index=True, column_config={
        "Min": st.column_config.NumberColumn(format="%.2f"),
        "Max": st.column_config.NumberColumn(format="%.2f"),
        "Median": st.column_config.NumberColumn(format="%.2f")})
    section("Most common RFM codes", "A code such as 555 means R=5, F=5, M=5.")
    codes = rfm["RFM_Code"].value_counts().head(15).rename_axis("RFM code").reset_index(name="Customers")
    st.dataframe(codes, hide_index=True)

# --------------------------------------------------------------------------- #
with tab_compare:
    plot(rf_heatmap(rfm, "Monetary"))
    best = rfm.loc[(rfm["R_Score"] == 5) & (rfm["F_Score"] == 5), "Monetary"]
    worst = rfm.loc[(rfm["R_Score"] == 1) & (rfm["F_Score"] == rfm["F_Score"].min()), "Monetary"]
    if not best.empty and not worst.empty:
        callout(
            f"Customers who are both recent and frequent (R5·F5, {len(best):,} customers) spend on average "
            f"<b>{fmt_money(best.mean())}</b>, versus {fmt_money(worst.mean())} for the least recent one-time "
            f"buyers (R1·F{rfm['F_Score'].min()}, {len(worst):,} customers). The three dimensions are "
            "related but not identical, so all three are kept as model features."
        )

    c1, c2, c3 = st.columns(3)
    options = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "Tenure"]
    x = c1.selectbox("X axis", options, index=0)
    y = c2.selectbox("Y axis", options, index=2)
    color_by = c3.selectbox("Colour by", ["Segment", "RFM_Score", "R_Score", "F_Score", "M_Score"])
    if x == y:
        st.warning("Choose two different features for the X and Y axes.")
    else:
        plot_df = rfm.copy()
        cmap = segment_color_map(plot_df["Segment"].unique().tolist()) if color_by == "Segment" else None
        if color_by != "Segment":
            plot_df[color_by] = plot_df[color_by].astype(str)
        plot(rfm_scatter(plot_df, x, y, color_by, log_axes=True, color_map=cmap,
                         title=f"{y} vs {x} (log scale where useful)"))

    section("Correlation between RFM features",
            "Spearman rank correlation (robust to skew). -1 = opposite, +1 = move together.")
    corr = rfm[["Recency", "Frequency", "Monetary"]].corr(method="spearman")
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
        colorscale=[[0, "#eb6263"], [0.5, "#2a3858"], [1, SEQUENTIAL[4]]],
        text=corr.round(2).values, texttemplate="%{text}", textfont=dict(color=TEXT, size=14),
        xgap=3, ygap=3, hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>"))
    plot(_finish(fig, None, 330))
    callout(
        f"Frequency and Monetary are strongly correlated ({corr.loc['Frequency', 'Monetary']:.2f}): customers "
        f"who order more also spend more. Recency correlates negatively with both "
        f"({corr.loc['Recency', 'Frequency']:.2f} with Frequency) - frequent buyers tend to have bought recently."
    )

# --------------------------------------------------------------------------- #
with tab_table:
    st.caption(f"{len(rfm):,} customers · use the column headers to sort · "
               "the Customer Explorer page offers search, filters and CSV export.")
    st.dataframe(
        rfm[["Recency", "Frequency", "Monetary", "R_Score", "F_Score", "M_Score", "RFM_Code",
             "RFM_Score", "Segment", "Country"]],
        height=520,
        column_config={
            "Monetary": st.column_config.NumberColumn(format="£%.2f"),
            "RFM_Score": st.column_config.ProgressColumn("RFM score", min_value=3, max_value=15,
                                                         format="%d"),
        },
    )
