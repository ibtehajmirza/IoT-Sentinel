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


def _norm(name) -> str:
    return str(name).strip().lower().replace(" ", "").replace("_", "").replace("-", "")


def detect_label_column(columns, configured: str | None = None) -> str:
    """Use the configured label column, else look for a known candidate name (spelling-tolerant)."""
    cols = [str(c).strip() for c in columns]
    if configured:
        if configured in cols:
            return configured
        raise KeyError(f"Configured label column '{configured}' not found in data.")
    normalised = {_norm(c): c for c in cols}
    for cand in settings.LABEL_CANDIDATES:
        if _norm(cand) in normalised:
            return normalised[_norm(cand)]
    raise KeyError(
        "Could not detect the label column. Set LABEL_COLUMN in config/settings.py. "
        f"First columns: {cols[:5]} ... last columns: {cols[-5:]} ({len(cols)} columns in total)")


def guess_label_from_data(path: Path) -> str | None:
    """
    Fallback when no column has a known label name: in CICIoT2023 every feature is numeric and the
    label is the only text column. If exactly one column of a small sample is non-numeric, use it.
    """
    sample = pd.read_csv(path, nrows=2000, low_memory=False)
    sample.columns = [str(c).strip() for c in sample.columns]
    text_cols = [c for c in sample.columns if not pd.api.types.is_numeric_dtype(sample[c])]
    return text_cols[0] if len(text_cols) == 1 else None


FOLDER_LABEL_COLUMN = "label"       # name given to the label column created from folder names


def folder_label(path: Path, dataset_dir: Path | None = None) -> str | None:
    """Label implied by the file's parent folder (None if the file sits directly in the dataset folder)."""
    root = Path(dataset_dir or settings.DATASET_DIR)
    try:
        rel = Path(path).resolve().relative_to(root.resolve())
    except ValueError:
        return None
    if len(rel.parts) < 2:
        return None
    name = rel.parts[-2].strip()
    return "BenignTraffic" if _norm(name).startswith("benign") else name


def resolve_label_source(files: list[Path], dataset_dir: Path | None = None) -> tuple[str, str]:
    """
    Decide where the labels come from. Returns ("column", column_name) or ("folder", "label").
    Order: known/configured column name -> the only text column -> one sub-folder per class.
    """
    header = _read_header(files[0])
    try:
        return "column", detect_label_column(header, settings.LABEL_COLUMN)
    except KeyError as exc:
        if settings.LABEL_COLUMN:
            raise
        guess = guess_label_from_data(files[0])
        if guess:
            return "column", guess
        labels = {folder_label(f, dataset_dir) for f in files}
        if None not in labels and len(labels) >= 2:
            return "folder", FOLDER_LABEL_COLUMN
        raise KeyError(f"{exc} File checked: '{files[0].name}'. This CSV has no label column and the files are not "
                       "organised in one sub-folder per attack. Either set LABEL_COLUMN in config/settings.py to the "
                       "column that holds attack names, or use the labelled CICIoT2023 CSV files.") from None


def _count_rows_fast(path: Path) -> int:
    """Data rows in a CSV (header excluded) by counting newlines; much faster than parsing."""
    n, last = 0, b"\n"
    with open(path, "rb") as fh:
        while True:
            block = fh.read(1 << 24)
            if not block:
                break
            n += block.count(b"\n")
            last = block[-1:]
    if last != b"\n":
        n += 1
    return max(n - 1, 0)


# ----------------------------------------------------------------------------
# Training-data loading
# ----------------------------------------------------------------------------
def _read_header(path: Path) -> list[str]:
    return [str(c).strip() for c in pd.read_csv(path, nrows=0).columns]


def _class_counts(files: list[Path], label_col: str, label_source: str = "column",
                  dataset_dir: Path | None = None) -> pd.Series:
    total = pd.Series(dtype="int64")
    if label_source == "folder":
        for f in files:
            lab = folder_label(f, dataset_dir)
            total = total.add(pd.Series({lab: _count_rows_fast(f)}), fill_value=0)
        return total.astype("int64")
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

    root = Path(dataset_dir or settings.DATASET_DIR)
    label_source, label_col = resolve_label_source(files, root)
    rng = np.random.default_rng(settings.RANDOM_STATE)

    fractions = None
    total_available = None
    if mode == "quick":
        counts = _class_counts(files, label_col, label_source, root)
        total_available = int(counts.sum())
        fractions = quick_mode_fractions(
            counts, quick_rows or settings.QUICK_MODE_ROWS, settings.QUICK_MODE_MIN_PER_CLASS)

    parts, rows_read = [], 0
    for i, f in enumerate(files):
        for chunk in pd.read_csv(f, chunksize=settings.CHUNK_SIZE, low_memory=False):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            if label_source == "folder":
                chunk[label_col] = folder_label(f, root)
            elif label_col not in chunk.columns:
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
        "label_source": label_source,
        "files": [p.name for p in files],
        "rows_available": total_available if total_available is not None else rows_read,
        "rows_loaded": int(len(df)),
    }
    return df, label_col, info


def read_folder_sample(files: list[Path], rows_per_file: int, dataset_dir: Path | None = None) -> pd.DataFrame:
    """First rows of every dataset file, with the label column added when labels come from folder names."""
    root = Path(dataset_dir or settings.DATASET_DIR)
    try:
        label_source, label_col = resolve_label_source(list(files), root)
    except KeyError:
        label_source, label_col = None, None
    parts = []
    for f in files:
        d = pd.read_csv(f, nrows=rows_per_file, low_memory=False)
        d.columns = [str(c).strip() for c in d.columns]
        if label_source == "folder":
            d[label_col] = folder_label(f, root)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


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
