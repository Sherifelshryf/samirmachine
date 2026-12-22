"""
Shared, cached application state.

Consistency guarantee
---------------------
* The dataset is loaded and cleaned ONCE (cached) and every page reads the
  same cleaned table and the same RFM table.
* There is exactly one ACTIVE model: the file models/saved_model.joblib.
  Every page (dashboard, segments, explorer, reports) uses that model.
* The ML Clustering Studio can *preview* other values of k without changing
  anything; only the "Set as active model" button retrains, saves the model
  and switches the whole app to it.

Heavy objects use `st.cache_resource` (shared, not copied). Pages must treat
returned DataFrames as read-only and `.copy()` before modifying them.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.clustering import train_kmeans
from src.config import DATASET_PATH, K_MAX, K_MIN, MODEL_PATH, STABILITY_SEEDS
from src.data_loader import DatasetValidationError, check_dataset, missing_dataset_instructions
from src.evaluation import stability_check
from src.pipeline import (
    PreparedData,
    SegmentationResult,
    evaluate_candidates,
    get_model,
    prepare_data,
    segment_customers,
)
from ui.theme import page_header


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading and cleaning the Online Retail dataset ...")
def _prepared(path: str, size: int, mtime: float) -> PreparedData:
    # size/mtime are part of the cache key so a replaced file is reloaded.
    return prepare_data(Path(path))


def require_data() -> PreparedData:
    """
    Return the prepared data, or show clear instructions and stop the page
    if the real dataset is missing or invalid. No fallback data is ever used.
    """
    status = check_dataset(DATASET_PATH)
    if not status.exists:
        page_header("Setup required", "Dataset not found",
                    "This application only works with the real UCI Online Retail dataset.")
        st.error("The dataset file `data/Online Retail.xlsx` is missing.")
        st.code(missing_dataset_instructions(DATASET_PATH), language=None)
        st.stop()
    stat = DATASET_PATH.stat()
    try:
        return _prepared(str(DATASET_PATH), stat.st_size, stat.st_mtime)
    except DatasetValidationError as exc:
        page_header("Setup required", "The dataset could not be read")
        st.error(str(exc))
        st.stop()


# --------------------------------------------------------------------------- #
# Model selection / evaluation
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Evaluating K-Means for k = 2 ... 10 ...")
def _k_evaluation(fingerprint: str, k_min: int, k_max: int):
    data = require_data()
    return evaluate_candidates(data.rfm, k_min, k_max)


def k_evaluation():
    """(metrics table, recommendation dict) for the candidate k range."""
    data = require_data()
    return _k_evaluation(data.fingerprint, K_MIN, K_MAX)


def _model_mtime() -> float:
    return MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0


@st.cache_resource(show_spinner="Loading the active K-Means model ...")
def _active_result(fingerprint: str, model_mtime: float) -> SegmentationResult:
    data = require_data()
    _, rec = k_evaluation()
    # Reuse the saved model if compatible; otherwise train with the recommended k and save it.
    model, _ = get_model(data.rfm, fingerprint, k=None, default_k=rec["recommended_k"])
    return segment_customers(data.rfm, model)


def active_result() -> SegmentationResult:
    """Segmentation produced by the ACTIVE (saved) model - used by every page."""
    data = require_data()
    # The model file's modification time is part of the cache key, so saving a
    # new active model automatically invalidates the cached segmentation.
    return _active_result(data.fingerprint, _model_mtime())


@st.cache_resource(show_spinner="Training a preview model ...", max_entries=12)
def _preview_result(fingerprint: str, k: int) -> SegmentationResult:
    data = require_data()
    model = train_kmeans(data.rfm, k, data_fingerprint=fingerprint)
    return segment_customers(data.rfm, model)


def result_for_k(k: int) -> SegmentationResult:
    """Segmentation for any k (the active model if k matches, otherwise a cached preview)."""
    active = active_result()
    if active.model.k == k:
        return active
    data = require_data()
    return _preview_result(data.fingerprint, int(k))


def activate_k(k: int) -> SegmentationResult:
    """Retrain with k, save it as the active model and refresh dependent caches."""
    data = require_data()
    get_model(data.rfm, data.fingerprint, k=int(k), save=True)
    _active_result.clear()
    return active_result()


@st.cache_resource(show_spinner="Checking stability across random seeds ...", max_entries=12)
def _stability(fingerprint: str, k: int):
    result = result_for_k(k)
    X = result.model.transform(require_data().rfm)
    return stability_check(X, k, result.model.predict(require_data().rfm), STABILITY_SEEDS)


def stability_for_k(k: int):
    return _stability(require_data().fingerprint, int(k))


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_sidebar_status() -> None:
    """Small dataset + active model status card shown in the sidebar on every page."""
    status = check_dataset(DATASET_PATH)
    with st.sidebar:
        if not status.exists:
            st.markdown('<div class="sidebar-card"><b>Dataset:</b> missing<br>'
                        'Place <b>Online Retail.xlsx</b> in the <b>data/</b> folder.</div>',
                        unsafe_allow_html=True)
            return
        try:
            data = require_data()
            result = active_result()
        except Exception as exc:  # never let the sidebar break a page
            st.caption(f"Status unavailable: {exc}")
            return
        m = result.model
        st.markdown(
            f'<div class="sidebar-card">'
            f'<b>Dataset</b> · {len(data.rfm):,} customers<br>'
            f'<b>Active model</b> · K-Means, k = {m.k}<br>'
            f'<b>Silhouette</b> · {result.quality["silhouette"]:.3f}<br>'
            f'<b>Features</b> · log1p + scaled R, F, M<br>'
            f'<b>Trained</b> · {m.trained_at}</div>',
            unsafe_allow_html=True,
        )
