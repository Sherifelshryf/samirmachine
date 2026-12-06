"""Tests for clustering, evaluation, segmentation and the end-to-end pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.clustering import (
    ModelLoadError,
    load_model,
    pca_projection,
    save_model,
    scaled_features,
    train_kmeans,
    valid_k_range,
    validate_k,
)
from src.evaluation import cluster_quality, evaluate_k_range, find_elbow, recommend_k, stability_check
from src.pipeline import customer_export_table, export_reports, get_model, segment_customers
from src.segmentation import label_clusters, label_from_positions


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad_k", [0, 1, -3, 100, 2.5, "5", True, None])
def test_validate_k_rejects_invalid_values(bad_k):
    with pytest.raises(ValueError):
        validate_k(bad_k, n_samples=50)


def test_validate_k_accepts_valid_values():
    assert validate_k(2, 50) == 2
    assert validate_k(np.int64(49), 50) == 49


def test_small_datasets_are_handled():
    with pytest.raises(ValueError, match="At least 3"):
        validate_k(2, n_samples=2)
    assert valid_k_range(2, 10, n_samples=5) == [2, 3, 4]
    with pytest.raises(ValueError):
        valid_k_range(2, 10, n_samples=2)


def test_features_must_be_valid(blob_rfm):
    bad = blob_rfm.copy()
    bad.iloc[0, 0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        train_kmeans(bad, 3)
    with pytest.raises(ValueError, match="missing feature"):
        train_kmeans(blob_rfm.drop(columns="Monetary"), 3)


# --------------------------------------------------------------------------- #
# Training, persistence
# --------------------------------------------------------------------------- #
def test_training_is_reproducible_and_finds_blobs(blob_rfm):
    m1 = train_kmeans(blob_rfm, 3)
    m2 = train_kmeans(blob_rfm, 3)
    l1, l2 = m1.predict(blob_rfm), m2.predict(blob_rfm)
    assert (l1 == l2).all()
    # each generated group ends up in exactly one cluster
    groups = np.repeat([0, 1, 2], len(blob_rfm) // 3)
    assert pd.crosstab(groups, l1).gt(0).sum(axis=1).eq(1).all()


def test_save_and_load_roundtrip(blob_rfm, tmp_path):
    model = train_kmeans(blob_rfm, 3, data_fingerprint="abc")
    path = save_model(model, tmp_path / "m.joblib")
    loaded = load_model(path)
    assert (loaded.predict(blob_rfm) == model.predict(blob_rfm)).all()
    assert loaded.k == 3 and loaded.is_compatible("abc") and not loaded.is_compatible("other")
    # centroids converted back to original units are positive and ordered sensibly
    cent = loaded.centroids_original_units()
    assert (cent > 0).all().all() and len(cent) == 3


def test_load_model_errors(tmp_path):
    with pytest.raises(ModelLoadError):
        load_model(tmp_path / "missing.joblib")
    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"not a model")
    with pytest.raises(ModelLoadError):
        load_model(corrupt)


def test_pca_is_two_dimensional(blob_rfm):
    coords, explained = pca_projection(scaled_features(blob_rfm))
    assert coords.shape == (len(blob_rfm), 2)
    assert 0 < explained.sum() <= 1


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def test_find_elbow():
    ks = [2, 3, 4, 5, 6, 7, 8]
    inertia = [1000, 400, 150, 130, 115, 105, 100]
    assert find_elbow(ks, inertia) == 4
    with pytest.raises(ValueError):
        find_elbow([], [])


def test_evaluation_metrics_on_blobs(blob_rfm):
    X = scaled_features(blob_rfm)
    metrics = evaluate_k_range(X, 2, 6)
    assert list(metrics["k"]) == [2, 3, 4, 5, 6]
    assert metrics["inertia"].is_monotonic_decreasing
    assert metrics["silhouette"].between(-1, 1).all()
    rec = recommend_k(metrics)
    assert rec["recommended_k"] == 3          # three generated groups
    assert rec["best_silhouette_k"] == 3


def test_quality_and_stability(blob_rfm):
    model = train_kmeans(blob_rfm, 3)
    X, labels = model.transform(blob_rfm), model.predict(blob_rfm)
    q = cluster_quality(X, labels)
    assert q["silhouette"] > 0.5
    assert len(q["per_cluster"]) == 3
    stab = stability_check(X, 3, labels, seeds=(0, 1, 2))
    assert (stab["ARI"] > 0.99).all()
    with pytest.raises(ValueError):
        cluster_quality(X, np.zeros(len(X), dtype=int))


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("positions, expected", [
    ((0.9, 0.9, 0.9), "Champions"),
    ((0.5, 0.7, 0.7), "Loyal Customers"),
    ((0.2, 0.7, 0.7), "At-Risk Customers"),
    ((0.7, 0.17, 0.3), "New Customers"),
    ((0.7, 0.45, 0.35), "Potential Loyalists"),
    ((0.1, 0.17, 0.2), "Hibernating Customers"),
    ((0.3, 0.45, 0.5), "Needs Attention"),
])
def test_label_rules(positions, expected):
    assert label_from_positions(*positions) == expected


def test_labels_do_not_depend_on_cluster_numbers(blob_rfm):
    labels = train_kmeans(blob_rfm, 3).predict(blob_rfm)
    permuted = (labels + 1) % 3                       # rename clusters 0->1, 1->2, 2->0
    seg_a = label_clusters(blob_rfm, labels).set_index("Cluster")["Segment"]
    seg_b = label_clusters(blob_rfm, permuted).set_index("Cluster")["Segment"]
    assert (seg_a.loc[labels].values == seg_b.loc[permuted].values).all()
    # The recent, frequent, high-spend blob must be the Champions
    best = blob_rfm["Monetary"].idxmax()
    assert seg_a.loc[labels[blob_rfm.index.get_loc(best)]] == "Champions"


def test_duplicate_labels_get_qualifiers(blob_rfm):
    labels = train_kmeans(blob_rfm, 6).predict(blob_rfm)
    table = label_clusters(blob_rfm, labels)
    assert table["Segment"].is_unique


# --------------------------------------------------------------------------- #
# End-to-end on the real dataset
# --------------------------------------------------------------------------- #
def test_real_pipeline_end_to_end(real_data, tmp_path):
    model_path = tmp_path / "model.joblib"
    model, trained = get_model(real_data.rfm, real_data.fingerprint, k=4, model_path=model_path)
    assert trained and model_path.exists()

    # Asking again for the same k reuses the saved model instead of retraining
    again, trained_again = get_model(real_data.rfm, real_data.fingerprint, k=None, model_path=model_path)
    assert not trained_again and again.k == 4

    # A different fingerprint (different data) forces retraining
    _, retrained = get_model(real_data.rfm, "different-data", k=4, model_path=model_path, save=False)
    assert retrained

    result = segment_customers(real_data.rfm, again)
    assert len(result.segmented) == len(real_data.rfm)
    assert result.summary["Customers"].sum() == len(real_data.rfm)
    assert result.summary["RevenueShare"].sum() == pytest.approx(100)
    assert result.summary["Segment"].is_unique
    assert 0 < result.quality["silhouette"] < 1


def test_csv_exports(real_data, tmp_path):
    model = train_kmeans(real_data.rfm, 5)
    result = segment_customers(real_data.rfm, model)
    metrics = evaluate_k_range(scaled_features(real_data.rfm), 2, 4)
    paths = export_reports(real_data, result, metrics, tmp_path)
    assert {p.name for p in paths} >= {"customer_segments.csv", "segment_summary.csv",
                                       "cluster_evaluation.csv", "data_cleaning_log.csv"}
    customers = pd.read_csv(tmp_path / "customer_segments.csv")
    assert len(customers) == len(real_data.rfm)
    assert customers["CustomerID"].is_unique
    assert {"Segment", "Recency", "Frequency", "Monetary"} <= set(customers.columns)
    table = customer_export_table(result.segmented)
    assert len(table) == len(real_data.rfm)
