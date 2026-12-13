from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from config import settings
from src.feature_engineering import attack_category, is_benign_label
from src.preprocessing import Preprocessor
from src.threat_assessment import recommended_action, severity_for


class ModelsNotFoundError(FileNotFoundError):
    """Trained model files are missing."""


def models_status() -> dict:
    d = settings.MODELS_DIR
    present = {k: (d / f"{k}.joblib").exists() for k in settings.MODEL_KEYS}
    return {
        "preprocessor": (d / "preprocessor.joblib").exists(),
        "metrics": (d / "metrics.json").exists(),
        "models": present,
        "ready": (d / "preprocessor.joblib").exists() and all(present.values()),
    }


def load_metrics() -> dict | None:
    p = settings.MODELS_DIR / "metrics.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def load_preprocessor() -> Preprocessor:
    p = settings.MODELS_DIR / "preprocessor.joblib"
    if not p.exists():
        raise ModelsNotFoundError("Preprocessor not found. Train the models first.")
    return joblib.load(p)


def load_model(key: str):
    p = settings.MODELS_DIR / f"{key}.joblib"
    if key not in settings.MODEL_KEYS:
        raise ValueError(f"Unknown model '{key}'")
    if not p.exists():
        raise ModelsNotFoundError(f"Model file for {settings.MODEL_NAMES[key]} not found. Train the models first.")
    return joblib.load(p)


def load_explain_sample():
    p = settings.MODELS_DIR / "explain_sample.joblib"
    if not p.exists():
        raise ModelsNotFoundError("Explainability sample not found. Train the models first.")
    return joblib.load(p)


def _split_label(df: pd.DataFrame, label_column: str):
    """Keep any label column separate from the features (used only for optional evaluation)."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lab = None
    for c in df.columns:
        if c.lower() == label_column.lower():
            lab = df[c].astype(str).str.strip()
            df = df.drop(columns=[c])
            break
    return df, lab