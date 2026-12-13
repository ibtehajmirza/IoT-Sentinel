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


def predict_dataframe(df: pd.DataFrame, model_key: str, preprocessor: Preprocessor | None = None,
                      model=None, allow_missing: bool = False, batch_size: int = 20_000,
                      progress=None) -> dict:
    """
    Predict every row of ``df``.

    Returns dict(results=DataFrame, X=imputed features, true_labels=Series|None,
    column_report=dict). Raises FeatureMismatchError if required columns are missing
    (unless allow_missing) and ModelsNotFoundError if training has not been done.
    """
    pre = preprocessor or load_preprocessor()
    model = model or load_model(model_key)
    features, true_labels = _split_label(df, pre.label_column)
    uses_scaled = model_key == "knn"
    X, Xs, report = pre.transform_frame(features, allow_missing=allow_missing)
    M = Xs if uses_scaled else X

    classes = np.array(pre.classes)
    preds, confs = [], []
    n = len(M)
    for start in range(0, n, batch_size):
        chunk = M.iloc[start:start + batch_size]
        proba = model.predict_proba(chunk)
        idx = proba.argmax(axis=1)
        preds.append(model.classes_[idx])
        confs.append(proba.max(axis=1))
        if progress:
            progress(min(1.0, (start + batch_size) / n))
    pred_idx = np.concatenate(preds)
    conf = np.concatenate(confs)
    pred_names = classes[pred_idx.astype(int)]

    category = [attack_category(p) for p in pred_names]
    malicious = [not is_benign_label(p) for p in pred_names]
    sev, status, action = [], [], []
    for c, m, p in zip(category, malicious, conf):
        s, _ = severity_for(c, m, float(p))
        sev.append(s)
        low_conf = m and p < settings.LOW_CONFIDENCE_THRESHOLD
        status.append("No malicious activity detected" if not m
                      else ("Malicious - low confidence, review" if low_conf else "Malicious"))
        action.append(recommended_action(c, m))

    results = pd.DataFrame({
        "Record": np.arange(1, n + 1),
        "Predicted Class": pred_names,
        "Attack Category": category,
        "Confidence": np.round(conf, 4),
        "Severity": sev,
        "Status": status,
        "Recommended Action": action,
    })
    return {"results": results, "X": X, "true_labels": true_labels,
            "column_report": report, "model_key": model_key}


def optional_evaluation(results: pd.DataFrame, true_labels: pd.Series | None) -> dict | None:
    """If the upload carried labels, compare them with predictions (never used for prediction)."""
    if true_labels is None or len(true_labels) != len(results):
        return None
    t = true_labels.reset_index(drop=True)
    p = results["Predicted Class"].reset_index(drop=True)
    acc = float((t == p).mean())
    tb = t.map(lambda x: not is_benign_label(x))
    pb = p.map(lambda x: not is_benign_label(x))
    return {"exact_label_accuracy": acc,
            "malicious_vs_benign_accuracy": float((tb == pb).mean()),
            "labelled_rows": int(len(t))}
