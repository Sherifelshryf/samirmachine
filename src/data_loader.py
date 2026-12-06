"""
Data loading for the UCI Online Retail dataset.

Responsibilities
----------------
* Detect whether the real dataset file exists (and explain where to put it
  if it does not). The application never invents replacement data.
* Read the Excel file and validate that it has the expected columns.
* Keep a fast parquet cache of the raw table. The original Excel file is
  only ever *read*, never modified.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import (
    CACHE_DIR,
    DATASET_FILENAME,
    DATASET_PATH,
    DATASET_URL,
    REQUIRED_COLUMNS,
)

logger = logging.getLogger(__name__)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the Online Retail Excel file is not where we expect it."""


class DatasetValidationError(ValueError):
    """Raised when the file exists but does not look like the Online Retail data."""


@dataclass(frozen=True)
class DatasetStatus:
    """Summary of whether the dataset is available."""

    exists: bool
    path: Path
    size_mb: float | None
    message: str


def missing_dataset_instructions(path: Path = DATASET_PATH) -> str:
    """Return human-readable instructions for obtaining the dataset."""
    return (
        f"The dataset file was not found at:\n\n    {path}\n\n"
        "How to fix it:\n"
        f"  1. Download the 'Online Retail' dataset from {DATASET_URL}\n"
        "  2. Unzip the download. It contains a file named "
        f"'{DATASET_FILENAME}'.\n"
        f"  3. Copy that file into the project's 'data' folder so the path is:\n"
        f"     {path}\n"
        "  4. Restart the application (or press 'R' in the browser to rerun).\n\n"
        "No sample or synthetic data is substituted: all results come from the real file."
    )


def check_dataset(path: Path = DATASET_PATH) -> DatasetStatus:
    """Check whether the dataset file exists and return a status object."""
    path = Path(path)
    if path.is_file():
        size_mb = path.stat().st_size / (1024 * 1024)
        return DatasetStatus(True, path, round(size_mb, 1), f"Dataset found ({size_mb:.1f} MB).")
    return DatasetStatus(False, path, None, missing_dataset_instructions(path))


def file_fingerprint(path: Path = DATASET_PATH) -> str:
    """
    Return a short SHA-256 hash of the file contents.

    The fingerprint is stored with the trained model so we can detect when a
    saved model was trained on a different version of the data.
    """
    path = Path(path)
    if not path.is_file():
        raise DatasetNotFoundError(missing_dataset_instructions(path))
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()[:16]


def validate_columns(df: pd.DataFrame) -> None:
    """Raise DatasetValidationError if any required column is missing."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DatasetValidationError(
            "The file does not look like the UCI Online Retail dataset. "
            f"Missing column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )
    if df.empty:
        raise DatasetValidationError("The dataset file contains no rows.")


def _read_excel(path: Path) -> pd.DataFrame:
    """Read the raw Excel file.

    InvoiceNo, StockCode and Description mix numbers and letters
    (e.g. 'C536379', '85123A'), so they are read as text. Missing cells stay
    missing (NaN). Everything else keeps the type stored in Excel.
    """
    return pd.read_excel(
        path,
        engine="openpyxl",
        dtype={"InvoiceNo": str, "StockCode": str, "Description": str},
    )


def _cache_path(path: Path) -> Path:
    stat = path.stat()
    key = f"{path.name}-{stat.st_size}-{int(stat.st_mtime)}"
    digest = hashlib.md5(key.encode()).hexdigest()[:12]
    return CACHE_DIR / f"raw_{digest}.parquet"


def load_dataset(path: Path = DATASET_PATH, use_cache: bool = True) -> pd.DataFrame:
    """
    Load the raw Online Retail transactions.

    Parameters
    ----------
    path : Path
        Location of 'Online Retail.xlsx'.
    use_cache : bool
        If True, reuse/create a parquet copy for much faster reloads. The cache
        is keyed on the file's size and modification time, so replacing the
        Excel file automatically invalidates it.

    Returns
    -------
    pd.DataFrame
        The raw, *uncleaned* transactions exactly as in the file.
    """
    path = Path(path)
    if not path.is_file():
        raise DatasetNotFoundError(missing_dataset_instructions(path))

    cache_file = _cache_path(path)
    if use_cache and cache_file.is_file():
        try:
            df = pd.read_parquet(cache_file)
            validate_columns(df)
            return df
        except Exception as exc:  # corrupted/incompatible cache -> rebuild
            logger.warning("Ignoring unreadable cache %s: %s", cache_file, exc)

    try:
        df = _read_excel(path)
    except Exception as exc:
        raise DatasetValidationError(f"Could not read the Excel file: {exc}") from exc

    validate_columns(df)

    if use_cache:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            for old in CACHE_DIR.glob("raw_*.parquet"):
                old.unlink(missing_ok=True)
            df.to_parquet(cache_file, index=False)
        except Exception as exc:  # caching is an optimisation only
            logger.warning("Could not write parquet cache: %s", exc)

    return df
