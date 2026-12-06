"""Reports & Insights: findings, recommendations, model performance and downloadable reports."""

import pandas as pd
import streamlit as st

from src.config import CHARTS_DIR, PROJECT_ROOT, REPORTS_DIR
from src.evaluation import METRIC_LIMITATIONS
from src.insights import business_insights, model_insights, segment_insights
from src.pipeline import customer_export_table, export_reports, segment_report_table
from src.segmentation import playbook_for
from src.visualization import save_static_charts
from ui.state import active_result, k_evaluation, require_data, stability_for_k
from ui.theme import callout, insight_cards, kpi_row, page_header, section

page_header(
    "Reporting",
    "Reports & Insights",
    "Business findings, segment recommendations and model performance - with every table available "
    "as a CSV download.",
)

data = require_data()
result = active_result()
metrics, rec = k_evaluation()
k = result.model.k
stab = stability_for_k(k)
summary = result.summary

tab_insights, tab_recs, tab_model, tab_downloads = st.tabs(
    ["Business insights", "Segment recommendations", "Model performance", "Downloads"])

with tab_insights:
    all_business = business_insights(data.clean, data.rfm)
    section("Overall business insights")
    insight_cards([i for i in all_business if i.category != "Behaviour"], columns=3)
    section("Customer behaviour findings")
    insight_cards([i for i in all_business if i.category == "Behaviour"], columns=3)
    section("Segment findings")
    insight_cards(segment_insights(summary), columns=3)

with tab_recs:
    rows = []
    for _, seg in summary.iterrows():
        book = playbook_for(seg["Segment"])
        rows.append({
            "Segment": seg["Segment"],
            "Customers": int(seg["Customers"]),
            "% of revenue": round(seg["RevenueShare"], 1),
            "Profile": book["description"],
            "Priority actions": " • ".join(book["actions"]),
        })
    recs = pd.DataFrame(rows)
    st.dataframe(recs, hide_index=True, column_config={
        "Profile": st.column_config.TextColumn(width="medium"),
        "Priority actions": st.column_config.TextColumn(width="large"),
        "% of revenue": st.column_config.NumberColumn(format="%.1f%%")})
    callout(
        "<b>Where to invest first:</b> protect the segments with the highest revenue share, win back "
        "high-value customers whose recency is slipping (At-Risk / Needs Attention), and convert recent "
        "one-time buyers into repeat customers. Keep spending on low-value inactive customers to cheap, "
        "automated channels.", "violet",
    )

with tab_model:
    q = result.quality
    kpi_row([
        {"label": "Active k", "value": str(k), "sub": f"recommended k = {rec['recommended_k']} ({rec['reason']})"},
        {"label": "Silhouette", "value": f"{q['silhouette']:.3f}", "sub": "higher is better (max 1)"},
        {"label": "Davies–Bouldin", "value": f"{q['davies_bouldin']:.3f}", "sub": "lower is better"},
        {"label": "Calinski–Harabasz", "value": f"{q['calinski_harabasz']:,.0f}", "sub": "higher is better"},
        {"label": "Stability (ARI)", "value": f"{stab['ARI'].mean():.3f}", "sub": f"{len(stab)} random seeds"},
    ])
    insight_cards(model_insights(q, rec, k, stab), columns=3)
    section("Evaluation across candidate k")
    st.dataframe(metrics.round(4), hide_index=True)
    section("Evaluation methodology")
    st.markdown(
        """
- **No ground truth** - customer segments are not labelled in advance, so supervised metrics such as
  accuracy, precision, recall and F1-score cannot be computed and would be meaningless.
- **Internal metrics** - inertia (elbow), silhouette, Davies–Bouldin and Calinski–Harabasz describe how
  compact and well separated the clusters are.
- **Stability** - the model is retrained with several random seeds; the Adjusted Rand Index shows whether
  the same customers end up together.
- **Interpretability** - each cluster is checked against its real Recency, Frequency and Monetary values
  to confirm that it describes a distinct, actionable behaviour.
"""
    )
    with st.expander("Limitations of each metric and of K-Means"):
        for name, text in METRIC_LIMITATIONS.items():
            st.markdown(f"- **{name}** - {text}")
        st.markdown(
            "- **K-Means** is sensitive to outliers and to feature scaling, needs k chosen in advance, and "
            "assumes roughly spherical clusters of similar spread. Customer behaviour is a continuum, so "
            "segment borders are soft."
        )

with tab_downloads:
    st.markdown("Download the current results (active model, k = %d):" % k)
    downloads = [
        ("Customer segments", "customer_segments.csv", customer_export_table(result.segmented),
         "Every customer with RFM values, scores, cluster and segment."),
        ("Segment summary", "segment_summary.csv", segment_report_table(summary),
         "Size, average/median RFM and revenue contribution per segment."),
        ("Cluster evaluation", "cluster_evaluation.csv", metrics.round(4),
         "Inertia, silhouette, Davies–Bouldin, Calinski–Harabasz for each k."),
        ("Data cleaning log", "data_cleaning_log.csv", data.report.to_frame(),
         "Rows removed at each preprocessing step and why."),
        ("Cluster labelling", "cluster_labelling.csv", result.cluster_labels.round(3),
         "Population positions and rule-based segment label per cluster."),
        ("Segment recommendations", "segment_recommendations.csv", recs,
         "Profile and priority marketing actions per segment."),
    ]
    for i in range(0, len(downloads), 3):
        cols = st.columns(3)
        for col, (title, fname, table, desc) in zip(cols, downloads[i:i + 3]):
            with col.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(f"{desc} · {len(table):,} rows")
                st.download_button("Download CSV", table.to_csv(index=False).encode("utf-8"),
                                   file_name=fname, mime="text/csv", key=f"dl_{fname}",
                                   icon=":material/download:", width="stretch")

    section("Save reports to the project folder",
            "Writes all CSV reports to outputs/reports and static PNG charts to outputs/charts.")
    if st.button("Save reports and charts", type="primary", icon=":material/save:"):
        try:
            with st.spinner("Writing files ..."):
                paths = export_reports(data, result, metrics, REPORTS_DIR)
                recs.to_csv(REPORTS_DIR / "segment_recommendations.csv", index=False)
                paths.append(REPORTS_DIR / "segment_recommendations.csv")
                paths += save_static_charts(data.clean, result.segmented, metrics, summary, CHARTS_DIR)
            st.success(f"Saved {len(paths)} files.")
            st.code("\n".join(str(p.relative_to(PROJECT_ROOT)) for p in paths), language=None)
        except OSError as exc:
            st.error(f"Could not write the report files: {exc}")
