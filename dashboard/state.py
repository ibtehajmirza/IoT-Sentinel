"""
IoT Sentinel | Developed by Ibtehaj Ali Mirza

Session state and cached loaders shared by all pages.
Statistics shown in the UI come only from (a) saved training metrics and
(b) analyses the user actually ran in this session.
"""
from __future__ import annotations

from datetime import datetime

import streamlit as st

from config import settings
from src import data_loader, prediction


def init_state():
    ss = st.session_state
    ss.setdefault("page", "Dashboard")
    ss.setdefault("selected_model", None)
    ss.setdefault("analysis", None)            # latest completed analysis
    ss.setdefault("history", [])               # list of analysis summaries


def navigate(page: str):
    st.session_state["page"] = page


@st.cache_data(show_spinner=False)
def _metrics_cached(mtime: float):
    return prediction.load_metrics()


def get_metrics() -> dict | None:
    p = settings.MODELS_DIR / "metrics.json"
    return _metrics_cached(p.stat().st_mtime) if p.exists() else None


@st.cache_resource(show_spinner=False)
def _preprocessor_cached(mtime: float):
    return prediction.load_preprocessor()


def get_preprocessor():
    p = settings.MODELS_DIR / "preprocessor.joblib"
    return _preprocessor_cached(p.stat().st_mtime)


@st.cache_resource(show_spinner=False)
def _model_cached(key: str, mtime: float):
    return prediction.load_model(key)


def get_model(key: str):
    p = settings.MODELS_DIR / f"{key}.joblib"
    if not p.exists():
        raise prediction.ModelsNotFoundError(f"{settings.MODEL_NAMES[key]} has not been trained yet.")
    return _model_cached(key, p.stat().st_mtime)


def selected_model() -> str:
    """Selected model key; defaults to the best model from training, else Random Forest."""
    ss = st.session_state
    if ss.get("selected_model") not in settings.MODEL_KEYS:
        m = get_metrics()
        ss["selected_model"] = m["best_model"] if m else "random_forest"
    return ss["selected_model"]


def models_ready() -> bool:
    return prediction.models_status()["ready"]


def dataset_status() -> dict:
    return data_loader.dataset_status()


def record_analysis(results, model_key, source_name, X, true_labels, column_report, optional_eval, summary):
    st.session_state["analysis"] = {
        "results": results, "model_key": model_key, "source": source_name, "X": X,
        "true_labels": true_labels, "column_report": column_report,
        "optional_eval": optional_eval, "summary": summary,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    st.session_state["history"].append({
        "Time": st.session_state["analysis"]["time"], "File": source_name,
        "Model": settings.MODEL_NAMES[model_key], "Records": summary["total"],
        "Malicious": summary["malicious"], "Critical/High": summary["critical_high"],
    })
