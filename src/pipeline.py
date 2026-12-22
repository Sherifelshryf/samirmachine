"""
End-to-end pipeline that connects all modules.

    load -> clean -> RFM -> score -> evaluate k -> train / load model
         -> label segments -> summaries -> reports

The dashboard, the command-line script (run_pipeline.py) and the tests all
call these functions, so every part of the project uses the same cleaned
data, the same RFM table and the same trained model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.clustering import (
    ClusterModel,
    ModelLoadError,
    load_model,
    save_model,
    scaled_features,
    train_kmeans,
)
from src.config import DATASET_PATH, K_MAX, K_MIN, MODEL_PATH, REPORTS_DIR
from src.data_loader import file_fingerprint, load_dataset
from src.evaluation import cluster_quality, evaluate_k_range, recommend_k
from src.preprocessing import CleaningReport, clean_transactions
from src.rfm_analysis import compute_rfm, score_rfm
from src.segmentation import assign_segments, label_clusters, segment_summary

logger = logging.getLogger(__name__)


@dataclass
class PreparedData:
    raw: pd.DataFrame
    clean: pd.DataFrame
    report: CleaningReport
    rfm: pd.DataFrame          # scored RFM table, one row per customer
    fingerprint: str


@dataclass
class SegmentationResult:
    model: ClusterModel
    segmented: pd.DataFrame       # RFM + Cluster + Segment for every customer
    cluster_labels: pd.DataFrame  # one row per cluster with positions and label
    summary: pd.DataFrame         # one row per segment
    quality: dict


def prepare_data(path: Path = DATASET_PATH) -> PreparedData:
    """Load the real dataset, clean it and build the scored RFM table."""
    raw = load_dataset(path)
    clean, report = clean_transactions(raw)
    rfm = score_rfm(compute_rfm(clean))
    return PreparedData(raw=raw, clean=clean, report=report, rfm=rfm,
                        fingerprint=file_fingerprint(path))


def evaluate_candidates(rfm: pd.DataFrame, k_min: int = K_MIN, k_max: int = K_MAX
                        ) -> tuple[pd.DataFrame, dict]:
    """Elbow / silhouette / DB / CH for each candidate k plus the recommendation."""
    metrics = evaluate_k_range(scaled_features(rfm), k_min, k_max)
    return metrics, recommend_k(metrics)


def get_model(rfm: pd.DataFrame, fingerprint: str, k: int | None = None,
              default_k: int | None = None, model_path: Path = MODEL_PATH,
              save: bool = True) -> tuple[ClusterModel, bool]:
    """
    Return the active model, reusing the saved one when it is still valid.

    * If a saved model exists, was trained on the same data/pipeline and has
      the requested k (or no k was requested), it is loaded - no retraining.
    * Otherwise a new model is trained with k (or `default_k`) and saved.

    Returns (model, was_trained).
    """
    try:
        saved = load_model(model_path)
        if saved.is_compatible(fingerprint) and (k is None or saved.k == k):
            return saved, False
    except ModelLoadError as exc:
        logger.info("Training a new model: %s", exc)

    target_k = k if k is not None else default_k
    if target_k is None:
        raise ValueError("No compatible saved model; a value for k is required to train one.")
    model = train_kmeans(rfm, target_k, data_fingerprint=fingerprint)
    _attach_metrics(model, rfm)
    if save:
        save_model(model, model_path)
    return model, True


def _attach_metrics(model: ClusterModel, rfm: pd.DataFrame) -> None:
    """Store headline metrics and the segment mapping inside the model file."""
    labels = model.predict(rfm)
    quality = cluster_quality(model.transform(rfm), labels)
    cluster_labels = label_clusters(rfm, labels)
    model.metrics = {
        "inertia": float(model.kmeans.inertia_),
        "silhouette": quality["silhouette"],
        "davies_bouldin": quality["davies_bouldin"],
        "calinski_harabasz": quality["calinski_harabasz"],
        "segment_map": dict(zip(cluster_labels["Cluster"].astype(int), cluster_labels["Segment"])),
    }


def segment_customers(rfm: pd.DataFrame, model: ClusterModel) -> SegmentationResult:
    """Assign every customer to a cluster and derive behaviour-based segments."""
    labels = model.predict(rfm)
    cluster_labels = label_clusters(rfm, labels)
    segmented = assign_segments(rfm, labels, cluster_labels)
    summary = segment_summary(segmented)
    quality = cluster_quality(model.transform(rfm), labels)
    return SegmentationResult(model, segmented, cluster_labels, summary, quality)


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def customer_export_table(segmented: pd.DataFrame) -> pd.DataFrame:
    """Customer-level table formatted for CSV export."""
    cols = ["Segment", "Cluster", "Recency", "Frequency", "Monetary", "AvgOrderValue",
            "R_Score", "F_Score", "M_Score", "RFM_Code", "RFM_Score", "TotalItems",
            "Tenure", "FirstPurchase", "LastPurchase", "Country"]
    out = segmented[[c for c in cols if c in segmented.columns]].copy()
    for col in ["Monetary", "AvgOrderValue"]:
        if col in out:
            out[col] = out[col].round(2)
    return out.reset_index()


def segment_report_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Segment summary rounded and renamed for reports."""
    out = summary.copy()
    num = out.select_dtypes(include=[np.number]).columns.drop(["Cluster", "Customers"], errors="ignore")
    out[num] = out[num].round(2)
    return out.rename(columns={
        "AvgRecency": "Avg Recency (days)", "AvgFrequency": "Avg Frequency (orders)",
        "AvgMonetary": "Avg Monetary (GBP)", "MedianRecency": "Median Recency (days)",
        "MedianFrequency": "Median Frequency", "MedianMonetary": "Median Monetary (GBP)",
        "Revenue": "Revenue (GBP)", "CustomerShare": "% of Customers", "RevenueShare": "% of Revenue",
    })


def export_reports(prepared: PreparedData, result: SegmentationResult, metrics: pd.DataFrame,
                   out_dir: Path = REPORTS_DIR) -> list[Path]:
    """Write all CSV reports to `out_dir` and return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "customer_segments.csv": customer_export_table(result.segmented),
        "segment_summary.csv": segment_report_table(result.summary),
        "cluster_evaluation.csv": metrics.round(4),
        "data_cleaning_log.csv": prepared.report.to_frame(),
        "cluster_labelling.csv": result.cluster_labels.round(3),
    }
    paths = []
    for name, table in files.items():
        path = out_dir / name
        table.to_csv(path, index=False)
        paths.append(path)
    return paths
