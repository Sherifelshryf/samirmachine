"""
K-Means clustering of customers on their RFM features.

Model pipeline (scikit-learn `Pipeline`)
----------------------------------------
1. log1p transform  - Recency, Frequency and Monetary are strongly right-skewed
                      (a few customers spend 100x the median). log(1 + x)
                      compresses large values so they do not dominate distances.
2. StandardScaler   - puts the three features on the same scale (mean 0, std 1).
                      K-Means uses Euclidean distance, so without scaling the
                      Monetary feature (thousands) would outweigh Frequency (units).
3. KMeans           - groups customers into k clusters by minimising the
                      within-cluster sum of squared distances (inertia).
                      A fixed random_state makes results reproducible.

Keeping all three steps in one Pipeline guarantees that the exact same
transformation is applied at training time and whenever the saved model is
reused (e.g. to score a new customer).
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import (
    MODEL_PATH,
    N_INIT,
    PIPELINE_VERSION,
    RANDOM_STATE,
    RFM_FEATURES,
)

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when a saved model file cannot be used."""


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def max_valid_k(n_samples: int) -> int:
    """Largest k for which K-Means and the silhouette score are defined (n - 1)."""
    return n_samples - 1


def validate_k(k: int, n_samples: int) -> int:
    """
    Check that k is a valid number of clusters for `n_samples` customers.

    The silhouette score needs 2 <= k <= n_samples - 1, so we enforce the same
    bounds for training. Returns k as an int, or raises ValueError.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"Number of clusters must be an integer, got {k!r}.")
    k = int(k)
    if n_samples < 3:
        raise ValueError(
            f"At least 3 customers are needed for clustering; only {n_samples} available."
        )
    if k < 2:
        raise ValueError("Number of clusters must be at least 2.")
    if k > max_valid_k(n_samples):
        raise ValueError(
            f"Number of clusters ({k}) must be smaller than the number of customers "
            f"({n_samples})."
        )
    return k


def valid_k_range(k_min: int, k_max: int, n_samples: int) -> list[int]:
    """Clip a requested k range to what the data size allows."""
    upper = min(k_max, max_valid_k(n_samples))
    lower = max(2, k_min)
    if upper < lower:
        raise ValueError(
            f"Not enough customers ({n_samples}) to evaluate k between {k_min} and {k_max}."
        )
    return list(range(lower, upper + 1))


# --------------------------------------------------------------------------- #
# Feature preparation
# --------------------------------------------------------------------------- #
def feature_matrix(rfm: pd.DataFrame) -> pd.DataFrame:
    """Select the RFM features and check they are usable for log1p + scaling."""
    missing = [c for c in RFM_FEATURES if c not in rfm.columns]
    if missing:
        raise ValueError(f"RFM table is missing feature columns: {missing}")
    X = rfm[RFM_FEATURES].astype(float)
    if X.isna().any().any():
        raise ValueError("RFM features contain missing values.")
    if (X < 0).any().any():
        raise ValueError("RFM features must be non-negative for the log1p transform.")
    return X


def build_preprocessor() -> Pipeline:
    """log1p followed by standard scaling (the part of the model before K-Means)."""
    return Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )


def build_pipeline(k: int, random_state: int = RANDOM_STATE, n_init: int = N_INIT) -> Pipeline:
    """Full model: log1p -> StandardScaler -> KMeans(k)."""
    return Pipeline(
        steps=[
            *build_preprocessor().steps,
            ("kmeans", KMeans(n_clusters=k, n_init=n_init, random_state=random_state)),
        ]
    )


def scaled_features(rfm: pd.DataFrame) -> np.ndarray:
    """Return the log-transformed, standardised RFM matrix used by K-Means."""
    return build_preprocessor().fit_transform(feature_matrix(rfm))


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
@dataclass
class ClusterModel:
    """A trained model plus the metadata needed to reuse it safely."""

    pipeline: Pipeline
    k: int
    features: list[str]
    random_state: int
    n_init: int
    n_customers: int
    data_fingerprint: str
    reference_date: str
    pipeline_version: str = PIPELINE_VERSION
    sklearn_version: str = sklearn.__version__
    trained_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    )
    metrics: dict = field(default_factory=dict)

    @property
    def kmeans(self) -> KMeans:
        return self.pipeline.named_steps["kmeans"]

    @property
    def scaler(self) -> StandardScaler:
        return self.pipeline.named_steps["scaler"]

    def predict(self, rfm: pd.DataFrame) -> np.ndarray:
        """Assign clusters to customers using the fitted preprocessing + K-Means."""
        return self.pipeline.predict(feature_matrix(rfm))

    def transform(self, rfm: pd.DataFrame) -> np.ndarray:
        """Return the scaled feature matrix produced by the *fitted* preprocessing."""
        return self.pipeline[:-1].transform(feature_matrix(rfm))

    def centroids_original_units(self) -> pd.DataFrame:
        """Cluster centres converted back from scaled log space to days / orders / money."""
        log_space = self.scaler.inverse_transform(self.kmeans.cluster_centers_)
        return pd.DataFrame(np.expm1(log_space), columns=self.features).rename_axis("Cluster")

    def is_compatible(self, fingerprint: str) -> bool:
        """True if this model was trained on the same data with the same pipeline."""
        return (
            self.data_fingerprint == fingerprint
            and self.pipeline_version == PIPELINE_VERSION
            and self.features == list(RFM_FEATURES)
        )


def train_kmeans(
    rfm: pd.DataFrame,
    k: int,
    data_fingerprint: str = "unknown",
    random_state: int = RANDOM_STATE,
    n_init: int = N_INIT,
) -> ClusterModel:
    """Fit the log1p -> scaler -> K-Means pipeline on the RFM table."""
    X = feature_matrix(rfm)
    k = validate_k(k, len(X))
    pipeline = build_pipeline(k, random_state=random_state, n_init=n_init)
    pipeline.fit(X)
    ref = rfm["LastPurchase"].max() if "LastPurchase" in rfm else None
    return ClusterModel(
        pipeline=pipeline,
        k=k,
        features=list(RFM_FEATURES),
        random_state=random_state,
        n_init=n_init,
        n_customers=len(X),
        data_fingerprint=data_fingerprint,
        reference_date=(
            str((pd.Timestamp(ref).normalize() + pd.Timedelta(days=1)).date()) if ref is not None else ""
        ),
    )


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_model(model: ClusterModel, path: Path = MODEL_PATH) -> Path:
    """Save the model (pipeline + metadata) with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: Path = MODEL_PATH) -> ClusterModel:
    """
    Load a saved model, raising ModelLoadError if the file is missing,
    corrupted, or was produced by a different scikit-learn version.
    """
    path = Path(path)
    if not path.is_file():
        raise ModelLoadError(f"No saved model at {path}.")
    try:
        # scikit-learn warns when unpickling across versions; we check the
        # version ourselves below and retrain instead of using such a model.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = joblib.load(path)
    except Exception as exc:
        raise ModelLoadError(f"Could not read saved model: {exc}") from exc
    if not isinstance(model, ClusterModel):
        raise ModelLoadError("Saved file does not contain a ClusterModel.")
    if model.sklearn_version != sklearn.__version__:
        raise ModelLoadError(
            f"Model was saved with scikit-learn {model.sklearn_version}, "
            f"but {sklearn.__version__} is installed."
        )
    return model


# --------------------------------------------------------------------------- #
# Visualisation helper
# --------------------------------------------------------------------------- #
def pca_projection(X_scaled: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """
    Project the scaled RFM features to 2-D with PCA *for plotting only*.

    The clustering itself always uses all three scaled RFM features; PCA just
    gives us a flat picture of the 3-D space. Returns (coordinates,
    explained_variance_ratio).
    """
    n_components = min(n_components, X_scaled.shape[1], X_scaled.shape[0])
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    return coords, pca.explained_variance_ratio_
