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


def load_training_data(mode: str = "quick", dataset_dir: Path | None = None,
                       quick_rows: int | None = None, files: list[Path] | None = None,
                       progress=None):
    """
    Load raw rows (not yet cleaned) for model training.

    Returns (df, label_col, load_info). ``progress`` is an optional callable
    taking a float in [0, 1].
    """
    mode = mode.lower()
    if mode not in {"quick", "full"}:
        raise ValueError("mode must be 'quick' or 'full'")
    files = files or find_dataset_files(dataset_dir)
    if not files:
        raise DatasetNotFoundError(
            "No CSV files found in the dataset folder. Download CICIoT2023 from "
            f"{settings.DATASET_URL} and place the CSV files in: {settings.DATASET_DIR}"
        )

    label_col = detect_label_column(_read_header(files[0]), settings.LABEL_COLUMN)
    rng = np.random.default_rng(settings.RANDOM_STATE)

    fractions = None
    total_available = None
    if mode == "quick":
        counts = _class_counts(files, label_col)
        total_available = int(counts.sum())
        fractions = quick_mode_fractions(
            counts, quick_rows or settings.QUICK_MODE_ROWS, settings.QUICK_MODE_MIN_PER_CLASS)

    parts, rows_read = [], 0
    for i, f in enumerate(files):
        for chunk in pd.read_csv(f, chunksize=settings.CHUNK_SIZE, low_memory=False):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            if label_col not in chunk.columns:
                raise KeyError(f"File {f.name} has no '{label_col}' column; files must share a schema.")
            chunk[label_col] = chunk[label_col].astype(str).str.strip()
            rows_read += len(chunk)
            if fractions is not None:
                frac = chunk[label_col].map(fractions).fillna(1.0).to_numpy()
                chunk = chunk[rng.random(len(chunk)) < frac]
            parts.append(chunk)
        if progress:
            progress((i + 1) / len(files))

    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if df.empty:
        raise ValueError("The dataset files contain no rows.")
    info = {
        "mode": mode,
        "files": [p.name for p in files],
        "rows_available": total_available if total_available is not None else rows_read,
        "rows_loaded": int(len(df)),
    }
    return df, label_col, info


# ----------------------------------------------------------------------------
# Uploads (Dataset Explorer / Traffic Analysis)
# ----------------------------------------------------------------------------
def read_uploaded_csv(uploaded, max_mb: int | None = None, max_rows: int | None = None) -> pd.DataFrame:
    """
    Validate and parse an uploaded CSV (Streamlit UploadedFile or any object with
    .name and .getvalue()). The file is parsed as plain data only; nothing in it
    is ever executed.
    """
    max_mb = settings.MAX_UPLOAD_MB if max_mb is None else max_mb
    max_rows = settings.MAX_UPLOAD_ROWS if max_rows is None else max_rows
    name = getattr(uploaded, "name", "upload")
    if Path(name).suffix.lower() not in settings.ALLOWED_UPLOAD_EXTENSIONS:
        raise UploadValidationError(f"'{name}': only .csv files are accepted.")
    raw = uploaded.getvalue()
    if len(raw) == 0:
        raise UploadValidationError(f"'{name}' is empty.")
    if len(raw) > max_mb * 1024 * 1024:
        raise UploadValidationError(f"'{name}' is larger than the {max_mb} MB limit.")
    if b"\x00" in raw[:4096]:
        raise UploadValidationError(f"'{name}' looks like a binary file, not a CSV.")
    try:
        df = pd.read_csv(io.BytesIO(raw), nrows=max_rows + 1, low_memory=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise UploadValidationError(f"'{name}' could not be parsed as CSV: {exc}") from exc
    if df.empty or df.shape[1] < 2:
        raise UploadValidationError(f"'{name}' has no usable rows/columns.")
    if len(df) > max_rows:
        raise UploadValidationError(f"'{name}' has more than {max_rows:,} rows.")
    df.columns = [str(c).strip() for c in df.columns]
    return df
