"""ML Clustering Studio: K-Means explanation, k selection, evaluation, PCA view and cluster profiles."""

import numpy as np
import pandas as pd
import streamlit as st

from src.clustering import pca_projection, scaled_features, valid_k_range
from src.config import K_MAX, K_MIN, N_INIT, RANDOM_STATE, RFM_FEATURES
from src.evaluation import METRIC_LIMITATIONS, MIN_BUSINESS_K, interpret_silhouette
from src.segmentation import SEGMENT_ORDER
from src.visualization import cluster_size_chart, elbow_chart, pca_scatter, profile_bars, profile_heatmap, \
    scatter_3d, secondary_metrics_chart, segment_color_map, silhouette_by_cluster, silhouette_chart
from ui.state import activate_k, active_result, k_evaluation, require_data, result_for_k, stability_for_k
from ui.theme import callout, fmt_int, kpi_row, page_header, plot, section

page_header(
    "Machine learning",
    "ML Clustering Studio",
    "Train, compare and inspect K-Means models. Choose the number of clusters with evidence from the "
    "Elbow method, Silhouette score and stability checks, then activate the model used across the app.",
)

data = require_data()
active = active_result()
metrics, rec = k_evaluation()
rfm = data.rfm


@st.cache_data(show_spinner=False)
def pca_coords(fingerprint: str):
    """2-D PCA of the scaled RFM features (identical for every k, so computed once)."""
    return pca_projection(scaled_features(require_data().rfm))


# --------------------------------------------------------------------------- #
with st.expander("How K-Means works (and why we transform the features first)", expanded=False):
    st.markdown(
        """
**K-Means** is an unsupervised algorithm that splits customers into *k* groups:

1. Place *k* centroids (starting points) in the feature space - scikit-learn uses the smart
   *k-means++* initialisation.
2. **Assign** every customer to the nearest centroid (Euclidean distance).
3. **Update** each centroid to the mean of the customers assigned to it.
4. Repeat steps 2-3 until assignments stop changing. The algorithm minimises the
   **inertia** = sum of squared distances between customers and their centroid.

Because the result depends on the starting points, K-Means is run `n_init = 10` times and the
solution with the lowest inertia is kept. A fixed `random_state = 42` makes the result reproducible.

**Feature preparation (inside the saved model pipeline):**
- **log1p** - `log(1 + x)` compresses the long right tail of Frequency and Monetary so a few huge
  wholesale customers do not dominate the distances.
- **StandardScaler** - rescales each feature to mean 0 and standard deviation 1. Without it, Monetary
  (thousands of pounds) would outweigh Frequency (a few orders) simply because of its units.

PCA is used **only to draw** the clusters in 2-D. The model itself is trained on the three scaled RFM features.
"""
    )
    skew = pd.DataFrame({
        "Skewness (raw)": rfm[RFM_FEATURES].skew(),
        "Skewness (after log1p)": np.log1p(rfm[RFM_FEATURES]).skew(),
    }).round(2)
    st.dataframe(skew)

# --------------------------------------------------------------------------- #
section("Model configuration")
c1, c2 = st.columns([1.2, 1])
with c1:
    config = pd.DataFrame({
        "Setting": ["Algorithm", "Features", "Transformation", "Scaling", "Initialisation",
                    "n_init (restarts)", "random_state", "Candidate k", "Customers"],
        "Value": ["sklearn.cluster.KMeans", ", ".join(RFM_FEATURES), "log1p", "StandardScaler",
                  "k-means++", str(N_INIT), str(RANDOM_STATE), f"{K_MIN} – {K_MAX}", f"{len(rfm):,}"],
    })
    st.dataframe(config, hide_index=True)
with c2:
    callout(
        f"<b>Recommendation: k = {rec['recommended_k']}</b> ({rec['reason']}).<br>"
        f"• Elbow of the inertia curve: k = {rec['elbow_k']}<br>"
        f"• Highest silhouette overall: k = {rec['best_silhouette_k']}<br>"
        f"• Highest silhouette with k ≥ {MIN_BUSINESS_K}: k = {rec['best_silhouette_k_business']}<br><br>"
        f"k = 2 often wins on silhouette because it simply separates 'active/valuable' from "
        f"'inactive' customers - too coarse for differentiated marketing. No single metric decides; "
        f"compare them below.", "violet",
    )
    st.markdown(f"**Active model:** k = {active.model.k} · trained {active.model.trained_at}")

# --------------------------------------------------------------------------- #
section("Choosing the number of clusters",
        "Every candidate k is trained with the same features, preprocessing and random_state.")
c1, c2 = st.columns(2)
with c1:
    plot(elbow_chart(metrics, rec["elbow_k"], st.session_state.get("studio_k", active.model.k)))
with c2:
    plot(silhouette_chart(metrics, st.session_state.get("studio_k", active.model.k)))
plot(secondary_metrics_chart(metrics, st.session_state.get("studio_k", active.model.k)))

with st.expander("Evaluation table and metric limitations"):
    st.dataframe(metrics.round(4), hide_index=True, column_config={
        "smallest_cluster_pct": st.column_config.NumberColumn("smallest cluster %", format="%.1f%%")})
    for name, text in METRIC_LIMITATIONS.items():
        st.markdown(f"- **{name}** - {text}")

# --------------------------------------------------------------------------- #
section("Interactive model selection",
        "Preview any k. Previews never change the rest of the app until you activate them.")
allowed = valid_k_range(K_MIN, K_MAX, len(rfm))  # guards against invalid k for small datasets
if "studio_k" not in st.session_state or st.session_state["studio_k"] not in allowed:
    st.session_state["studio_k"] = active.model.k if active.model.k in allowed else rec["recommended_k"]

c1, c2 = st.columns([3, 1])
with c1:
    k = st.select_slider("Number of clusters (k)", options=allowed, key="studio_k",
                         help=f"Valid range for {len(rfm):,} customers: {allowed[0]} – {allowed[-1]}.")
with c2:
    st.write("")
    is_active = k == active.model.k
    if st.button("Set as active model", type="primary", disabled=is_active, width="stretch",
                 help="Retrain with this k, save to models/saved_model.joblib and use it on every page."):
        with st.spinner(f"Training and saving K-Means with k = {k} ..."):
            activate_k(k)
        st.toast(f"Active model updated: k = {k}")
        st.rerun()

result = result_for_k(k)
quality = result.quality
row = metrics.loc[metrics["k"] == k].iloc[0]
if is_active:
    st.success(f"Showing the **active model** (k = {k}). All pages use this model.")
else:
    st.info(f"Previewing k = {k}. The rest of the app still uses the active model (k = {active.model.k}).")

stab = stability_for_k(k)
kpi_row([
    {"label": "Silhouette", "value": f"{quality['silhouette']:.3f}", "sub": interpret_silhouette(quality['silhouette']),
     "help": "Mean of (b - a) / max(a, b) per customer; a = distance to own cluster, b = nearest other cluster."},
    {"label": "Davies–Bouldin", "value": f"{quality['davies_bouldin']:.3f}", "sub": "lower is better"},
    {"label": "Calinski–Harabasz", "value": f"{quality['calinski_harabasz']:,.0f}", "sub": "higher is better"},
    {"label": "Inertia", "value": f"{row['inertia']:,.0f}", "sub": "within-cluster SSE"},
    {"label": "Stability (ARI)", "value": f"{stab['ARI'].mean():.3f}",
     "sub": f"min {stab['ARI'].min():.3f} over {len(stab)} seeds",
     "help": "Adjusted Rand Index between this model and models trained with other random seeds. 1 = identical."},
])
if quality["negative_silhouette_pct"] > 0:
    st.caption(f"{quality['negative_silhouette_pct']:.1f}% of customers have a negative silhouette "
               "(closer to another cluster than their own) - boundaries between segments are soft.")
if stab["ARI"].min() < 0.8:
    st.warning(f"With k = {k}, some random seeds produce noticeably different clusters (min ARI "
               f"{stab['ARI'].min():.2f}). Prefer a more stable k for business decisions.")

colors = segment_color_map(result.summary["Segment"].tolist())
tab_pca, tab_3d, tab_profile, tab_sil = st.tabs(
    ["PCA 2-D view", "3-D RFM view", "Cluster profiles", "Silhouette by segment"])

with tab_pca:
    coords, explained = pca_coords(data.fingerprint)
    seg = result.segmented
    centroids = pd.DataFrame(coords, columns=["PC1", "PC2"]).groupby(seg["Cluster"].values).mean()
    names = seg.groupby("Cluster")["Segment"].first().loc[centroids.index]
    plot(pca_scatter(coords, explained, seg, colors, centroids.values, names.tolist()))
    callout(
        f"PCA compresses the three scaled features into two axes that keep "
        f"<b>{explained.sum():.1%}</b> of the variance. Overlap in this picture does not necessarily mean "
        "overlap in the full 3-D space. Click legend entries to hide/show segments."
    )
with tab_3d:
    plot(scatter_3d(result.segmented, colors))
with tab_profile:
    plot(cluster_size_chart(result.summary, colors))
    section("Median profile per segment", "Darker = better relative to the other segments "
            "(fewer days, more orders, more money).")
    plot(profile_heatmap(result.summary))
    plot(profile_bars(result.summary, colors))
    section("How each cluster was labelled",
            "Positions show where the cluster's median customer ranks among all customers (0 = lowest, "
            "1 = highest; recency reversed so 1 = most recent).")
    st.dataframe(
        result.cluster_labels[["Cluster", "Segment", "Median Recency", "Median Frequency", "Median Monetary",
                               "r_pos", "f_pos", "m_pos", "value_pos"]],
        hide_index=True,
        column_config={"Median Monetary": st.column_config.NumberColumn(format="£%.2f"),
                       **{c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.2f")
                          for c in ["r_pos", "f_pos", "m_pos", "value_pos"]}},
    )
    with st.expander("Labelling rules"):
        st.markdown(
            """
| Rule | Condition (value = mean of f_pos and m_pos) | Segment |
|---|---|---|
| 1 | value ≥ 0.80 and r_pos ≥ 0.70 | Champions |
| 2 | value ≥ 0.55 and r_pos ≥ 0.40 | Loyal Customers |
| 3 | value ≥ 0.55 and r_pos < 0.40 | At-Risk Customers |
| 4 | r_pos ≥ 0.50 and f_pos < 0.35 (one-time buyers) | New Customers |
| 5 | r_pos ≥ 0.40 and f_pos ≥ 0.35 | Potential Loyalists |
| 6 | value < 0.35 and r_pos < 0.35 | Hibernating Customers |
| 7 | otherwise | Needs Attention |

Cluster numbers are arbitrary, so they are never used for naming. When two clusters receive the same
label they are distinguished as *Higher / Lower Value*. Labels that the data does not support simply
do not appear.
"""
        )
    cent = result.model.centroids_original_units()
    cent.insert(0, "Segment", result.cluster_labels.set_index("Cluster").loc[cent.index, "Segment"])
    section("Cluster centres converted back to original units",
            "Centres live in log-scaled space; inverting the scaler and log1p gives a 'typical' customer "
            "(a geometric-mean-like value, so it is lower than the arithmetic mean).")
    st.dataframe(cent.round(1).sort_values("Monetary", ascending=False),
                 column_config={"Monetary": st.column_config.NumberColumn(format="£%.2f")})
with tab_sil:
    plot(silhouette_by_cluster(quality["sample_silhouette"], result.segmented, colors))
    st.dataframe(
        quality["per_cluster"].assign(
            Segment=lambda d: d["Cluster"].map(result.cluster_labels.set_index("Cluster")["Segment"])
        )[["Cluster", "Segment", "customers", "mean_silhouette", "negative_silhouette_pct"]].round(3),
        hide_index=True,
    )

# --------------------------------------------------------------------------- #
section("Evaluating an unsupervised model")
c1, c2 = st.columns(2)
with c1:
    callout(
        "<b>Why not accuracy, precision, recall or F1?</b> These metrics compare predictions with known "
        "correct labels. Nobody has labelled customers as 'Champions' or 'At-Risk' in advance - there is "
        "<b>no ground truth</b>. Clustering is therefore evaluated with internal geometry metrics "
        "(inertia, silhouette, Davies–Bouldin, Calinski–Harabasz), stability across random seeds, and "
        "whether the segments are interpretable and useful for the business."
    )
with c2:
    callout(
        "<b>Limitations of K-Means</b><br>"
        "• <b>Outliers</b> pull centroids towards them (reduced, not removed, by log1p).<br>"
        "• <b>Feature scaling</b> changes the result - hence StandardScaler.<br>"
        "• <b>k must be chosen</b> in advance; different k give different segmentations.<br>"
        "• Assumes roughly <b>spherical, similar-sized</b> clusters; real customer behaviour is a "
        "continuum, so boundaries are soft.<br>"
        "• A single metric (e.g. silhouette) never proves a model is 'correct'.", "warn",
    )
st.caption(f"Segment naming order: {' → '.join(SEGMENT_ORDER)}. "
           f"{fmt_int(len(rfm))} customers clustered.")
