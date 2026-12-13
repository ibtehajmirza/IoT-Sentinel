from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings


class DatasetNotFoundError(FileNotFoundError):
    """No dataset CSV files were found."""


class UploadValidationError(ValueError):
    """An uploaded file failed validation."""


# ----------------------------------------------------------------------------
# Discovery
# ----------------------------------------------------------------------------
def find_dataset_files(dataset_dir: Path | None = None) -> list[Path]:
    d = Path(dataset_dir or settings.DATASET_DIR)
    if not d.exists():
        return []
    return sorted(p for p in d.rglob("*.csv") if p.is_file())


def dataset_status(dataset_dir: Path | None = None) -> dict:
    files = find_dataset_files(dataset_dir)
    size = sum(p.stat().st_size for p in files)
    return {
        "available": bool(files),
        "n_files": len(files),
        "size_mb": round(size / 1e6, 2),
        "files": [p.name for p in files],
    }


def detect_label_column(columns, configured: str | None = None) -> str:
    """Use the configured label column, else look for a known candidate name."""
    cols = [str(c).strip() for c in columns]
    if configured:
        if configured in cols:
            return configured
        raise KeyError(f"Configured label column '{configured}' not found in data.")
    lowered = {c.lower(): c for c in cols}
    for cand in settings.LABEL_CANDIDATES:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    raise KeyError(
        "Could not detect the label column. Set LABEL_COLUMN in config/settings.py. "
        f"Columns seen: {cols[:10]}..."
    )


# ----------------------------------------------------------------------------
# Training-data loading
# ----------------------------------------------------------------------------
def _read_header(path: Path) -> list[str]:
    return [str(c).strip() for c in pd.read_csv(path, nrows=0).columns]


def _class_counts(files: list[Path], label_col: str) -> pd.Series:
    total = pd.Series(dtype="int64")
    for f in files:
        for chunk in pd.read_csv(f, usecols=lambda c: str(c).strip() == label_col,
                                 chunksize=settings.CHUNK_SIZE):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            total = total.add(chunk[label_col].astype(str).str.strip().value_counts(), fill_value=0)
    return total.astype("int64")


def quick_mode_fractions(counts: pd.Series, target_rows: int, min_per_class: int) -> pd.Series:
    """Per-class keep fraction: proportional, but never fewer than min_per_class rows."""
    total = int(counts.sum())
    if total <= target_rows:
        return pd.Series(1.0, index=counts.index)
    base = counts * (target_rows / total)
    keep = np.maximum(base, np.minimum(counts, min_per_class))
    return (keep / counts).clip(upper=1.0)


