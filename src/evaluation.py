"""
Evaluation of K-Means clustering (unsupervised - there are no true labels).

Why not accuracy / precision / recall / F1?
-------------------------------------------
Those metrics compare predictions with known correct answers. In customer
segmentation nobody has labelled customers as "Champion" or "At-Risk" in
advance, so there is no ground truth to compare against. Instead we use
*internal* metrics that measure the geometry of the clusters themselves,
plus stability and business interpretability checks.

Metrics used
------------
* Inertia (Elbow method)   - within-cluster sum of squares. Always decreases
                             as k grows, so we look for the "elbow" where
                             adding clusters stops helping much.
* Silhouette score [-1, 1] - how much closer each customer is to its own
                             cluster than to the nearest other cluster. Higher is better.
* Davies-Bouldin [0, inf)  - average similarity between each cluster and its most
                             similar one. Lower is better.
* Calinski-Harabasz        - ratio of between- to within-cluster dispersion.
                             Higher is better.
* Stability (ARI)          - Adjusted Rand Index between runs with different random
                             seeds. Close to 1 means the solution is reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)

from src.clustering import valid_k_range, validate_k
from src.config import K_MAX, K_MIN, N_INIT, RANDOM_STATE, STABILITY_SEEDS

# k = 2 normally just splits "good" from "bad" customers, which is too coarse
# to drive different marketing actions. Recommendations therefore start at 3.
MIN_BUSINESS_K = 3

METRIC_LIMITATIONS = {
    "Inertia / Elbow": (
        "Inertia always falls as k increases, so it can never pick k on its own. "
        "The elbow is often gradual and its position is partly subjective."
    ),
    "Silhouette score": (
        "Favours compact, well-separated, roughly spherical clusters and often "
        "prefers small k (e.g. k=2) even when more segments are useful for the business. "
        "Real customer data forms a continuum, so values of 0.25-0.5 are typical."
    ),
    "Davies-Bouldin index": (
        "Also assumes convex, centroid-based clusters; sensitive to outliers that "
        "stretch cluster spread."
    ),
    "Calinski-Harabasz index": (
        "Tends to increase for larger, denser clusters and is biased towards "
        "K-Means-shaped (spherical) solutions; it has no fixed scale for comparison."
    ),
    "Stability (ARI)": (
        "A stable solution is reproducible, but stability does not prove the "
        "clusters are meaningful - a bad split can be stable too."
    ),
}


def evaluate_k_range(
    X_scaled: np.ndarray,
    k_min: int = K_MIN,
    k_max: int = K_MAX,
    random_state: int = RANDOM_STATE,
    n_init: int = N_INIT,
) -> pd.DataFrame:
    """
    Fit K-Means for every k in [k_min, k_max] and compute all internal metrics.

    Returns a DataFrame with one row per k.
    """
    rows = []
    for k in valid_k_range(k_min, k_max, len(X_scaled)):
        km = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        sizes = np.bincount(labels, minlength=k)
        rows.append(
            {
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(X_scaled, labels)),
                "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
                "smallest_cluster_pct": float(100 * sizes.min() / len(labels)),
            }
        )
    return pd.DataFrame(rows)


def find_elbow(ks: list[int] | np.ndarray, inertias: list[float] | np.ndarray) -> int:
    """
    Locate the elbow of the inertia curve with the "kneedle" idea.

    Both axes are normalised to [0, 1]; the elbow is the k whose point lies
    furthest below the straight line joining the first and last points
    (i.e. where the curve bends the most).
    """
    ks = np.asarray(ks, dtype=float)
    y = np.asarray(inertias, dtype=float)
    if len(ks) != len(y) or len(ks) == 0:
        raise ValueError("ks and inertias must be non-empty and the same length.")
    if len(ks) < 3 or y.max() == y.min():
        return int(ks[0])
    x_norm = (ks - ks.min()) / (ks.max() - ks.min())
    y_norm = (y - y.min()) / (y.max() - y.min())
    # Line from (0, 1) to (1, 0) is y = 1 - x; distance below it:
    distance = (1 - x_norm) - y_norm
    return int(ks[int(np.argmax(distance))])


def recommend_k(metrics: pd.DataFrame) -> dict:
    """
    Combine the evaluation results into a transparent recommendation.

    Rule: use the elbow of the inertia curve (balance between compactness and
    number of segments). If the elbow is below MIN_BUSINESS_K, fall back to the
    best silhouette among k >= MIN_BUSINESS_K. The best-silhouette k overall
    and among k >= 3 are reported alongside so the user can compare.
    """
    if metrics.empty:
        raise ValueError("No evaluation results to recommend from.")
    elbow_k = find_elbow(metrics["k"].values, metrics["inertia"].values)
    best_sil_k = int(metrics.loc[metrics["silhouette"].idxmax(), "k"])
    business = metrics[metrics["k"] >= MIN_BUSINESS_K]
    best_sil_business_k = (
        int(business.loc[business["silhouette"].idxmax(), "k"]) if not business.empty else best_sil_k
    )
    if elbow_k >= MIN_BUSINESS_K or business.empty:
        recommended, reason = elbow_k, "elbow of the inertia curve"
    else:
        recommended, reason = best_sil_business_k, f"best silhouette with k >= {MIN_BUSINESS_K}"
    return {
        "recommended_k": int(recommended),
        "reason": reason,
        "elbow_k": int(elbow_k),
        "best_silhouette_k": best_sil_k,
        "best_silhouette_k_business": best_sil_business_k,
    }


def cluster_quality(X_scaled: np.ndarray, labels: np.ndarray) -> dict:
    """Overall and per-cluster quality metrics for one fitted solution."""
    labels = np.asarray(labels)
    k = len(np.unique(labels))
    if k < 2 or k >= len(labels):
        raise ValueError("Quality metrics need 2 <= number of clusters < number of samples.")
    sample_sil = silhouette_samples(X_scaled, labels)
    per_cluster = (
        pd.DataFrame({"Cluster": labels, "silhouette": sample_sil})
        .groupby("Cluster")
        .agg(
            customers=("silhouette", "size"),
            mean_silhouette=("silhouette", "mean"),
            negative_silhouette_pct=("silhouette", lambda s: 100 * (s < 0).mean()),
        )
        .reset_index()
    )
    return {
        "silhouette": float(sample_sil.mean()),
        "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
        "negative_silhouette_pct": float(100 * (sample_sil < 0).mean()),
        "per_cluster": per_cluster,
        "sample_silhouette": sample_sil,
    }


def stability_check(
    X_scaled: np.ndarray,
    k: int,
    reference_labels: np.ndarray,
    seeds: tuple[int, ...] = STABILITY_SEEDS,
    n_init: int = N_INIT,
) -> pd.DataFrame:
    """
    Re-train K-Means with different random seeds and compare each result with
    the reference labels using the Adjusted Rand Index (1 = identical grouping,
    ~0 = random agreement). ARI ignores the arbitrary cluster numbering.
    """
    k = validate_k(k, len(X_scaled))
    rows = []
    for seed in seeds:
        labels = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(X_scaled)
        rows.append({"seed": seed, "ARI": float(adjusted_rand_score(reference_labels, labels))})
    return pd.DataFrame(rows)


def interpret_silhouette(score: float) -> str:
    """Plain-language reading of a silhouette value (common rule of thumb)."""
    if score >= 0.70:
        return "strong structure"
    if score >= 0.50:
        return "reasonable structure"
    if score >= 0.25:
        return "weak-to-moderate structure (typical for real customer data)"
    return "little clear structure"
