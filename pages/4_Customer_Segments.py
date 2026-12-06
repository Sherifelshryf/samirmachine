"""Customer Segments: sizes, characteristics, revenue contribution and marketing recommendations."""

import streamlit as st

from src.eda import pareto_share
from src.segmentation import playbook_for
from src.visualization import cluster_size_chart, profile_bars, revenue_by_segment_bar, rfm_scatter, \
    segment_color_map, share_comparison
from ui.state import active_result, require_data
from ui.theme import callout, esc, fmt_int, fmt_money, kpi_row, page_header, plot, section

page_header(
    "Segmentation",
    "Customer Segments",
    "Who is in each segment, how they behave, how much they are worth and what to do about them.",
)

data = require_data()
result = active_result()
summary = result.summary
colors = segment_color_map(summary["Segment"].tolist())

largest = summary.loc[summary["Customers"].idxmax()]
richest = summary.loc[summary["RevenueShare"].idxmax()]
kpi_row([
    {"label": "Segments", "value": str(len(summary)), "sub": f"K-Means, k = {result.model.k}"},
    {"label": "Largest segment", "value": f"{largest['CustomerShare']:.1f}%", "sub": largest["Segment"]},
    {"label": "Top revenue segment", "value": f"{richest['RevenueShare']:.1f}%", "sub": richest["Segment"]},
    {"label": "Top 20% customers", "value": f"{pareto_share(data.rfm['Monetary'], 0.2):.0%}",
     "sub": "of total revenue", "help": "Revenue concentration (Pareto principle)."},
])

section("Segment summary",
        "Averages describe the typical size of values; medians (in the CSV report) are more robust to outliers.")
table = summary[["Segment", "Cluster", "Customers", "CustomerShare", "AvgRecency", "AvgFrequency",
                 "AvgMonetary", "Revenue", "RevenueShare"]]
st.dataframe(
    table, hide_index=True,
    column_config={
        "CustomerShare": st.column_config.ProgressColumn("% of customers", format="%.1f%%",
                                                         min_value=0, max_value=100),
        "AvgRecency": st.column_config.NumberColumn("Avg recency (days)", format="%.0f"),
        "AvgFrequency": st.column_config.NumberColumn("Avg frequency", format="%.1f"),
        "AvgMonetary": st.column_config.NumberColumn("Avg monetary", format="£%.0f"),
        "Revenue": st.column_config.NumberColumn("Revenue", format="£%.0f"),
        "RevenueShare": st.column_config.ProgressColumn("% of revenue", format="%.1f%%",
                                                        min_value=0, max_value=100),
    },
)

c1, c2 = st.columns(2)
with c1:
    plot(cluster_size_chart(summary, colors))
with c2:
    plot(revenue_by_segment_bar(summary, colors))
plot(share_comparison(summary))

section("Segment characteristics", "Average Recency, Frequency and Monetary per segment.")
plot(profile_bars(summary, colors))
plot(rfm_scatter(result.segmented, "Recency", "Monetary", "Segment", log_axes=True, color_map=colors,
                 title="Every customer: recency vs total spend"))

section("Segment playbook", "Interpretation and marketing recommendations derived from each segment's behaviour.")
focus = st.multiselect("Show segments", summary["Segment"].tolist(), default=summary["Segment"].tolist())
if not focus:
    st.info("Select at least one segment to display its playbook.")

cols = st.columns(2)
for i, (_, seg) in enumerate(summary[summary["Segment"].isin(focus)].iterrows()):
    book = playbook_for(seg["Segment"])
    actions = "".join(f"<li>{esc(a)}</li>" for a in book["actions"])
    with cols[i % 2]:
        st.markdown(
            f"""<div class="seg-card">
<div class="seg-head"><div class="seg-dot" style="background:{colors[seg['Segment']]}"></div>
<div class="seg-name">{esc(seg['Segment'])}</div>
<div class="seg-meta">{fmt_int(seg['Customers'])} customers · cluster {int(seg['Cluster'])}</div></div>
<div class="seg-text">{esc(book['description'])}</div>
<div class="seg-stats">
<div class="seg-stat"><span>Avg recency</span><b>{seg['AvgRecency']:.0f} days</b></div>
<div class="seg-stat"><span>Avg orders</span><b>{seg['AvgFrequency']:.1f}</b></div>
<div class="seg-stat"><span>Avg spend</span><b>{esc(fmt_money(seg['AvgMonetary']))}</b></div>
<div class="seg-stat"><span>Revenue share</span><b>{seg['RevenueShare']:.1f}%</b></div>
</div>
<div class="seg-text"><b style="color:#e6eaf2">Interpretation:</b> {esc(book['interpretation'])}</div>
<ul class="seg-actions">{actions}</ul></div>""",
            unsafe_allow_html=True,
        )

callout(
    "Segment names come from each cluster's <b>actual median behaviour</b> compared with the whole "
    "customer base - not from cluster numbers, which K-Means assigns arbitrarily. Changing k in the "
    "ML Clustering Studio re-derives all names, so segments the data does not support are never forced.",
    "violet",
)
