import streamlit as st

from config import settings
from src import data_loader, train_models


def render(key: str = "train"):
    ds = data_loader.dataset_status()
    if not ds["available"]:
        st.warning(
            "**CICIoT2023 dataset not found.** Download the CSV files from "
            f"[{settings.DATASET_URL}]({settings.DATASET_URL}) and copy them into "
            f"`{settings.DATASET_DIR}`, then come back here. No synthetic data is ever substituted.")
        return
    st.success(f"Found {ds['n_files']} CSV file(s), {ds['size_mb']:,} MB, in the dataset folder.")
    mode = st.radio("Processing mode", ["Quick", "Full"], horizontal=True, key=f"{key}_mode",
                    help="Quick: representative subset (rare classes kept). Full: every row (needs lots of RAM and time).")
    rows = settings.QUICK_MODE_ROWS
    if mode == "Quick":
        rows = st.number_input("Quick-mode target rows", 10_000, 2_000_000, settings.QUICK_MODE_ROWS, 10_000,
                               key=f"{key}_rows")
    else:
        st.info("Full mode loads every row into memory and can take a long time, especially for K-Nearest Neighbors.")
    skip = st.checkbox("Skip unseen-attack generalisation check (faster)", key=f"{key}_skip")
    if st.button("🚀 Train all three models", key=f"{key}_go", type="primary"):
        bar = st.progress(0.0, text="Starting...")

        def cb(frac, msg=""):
            bar.progress(min(max(frac, 0.0), 1.0), text=msg or "Working...")

        try:
            payload = train_models.run_training(mode.lower(), int(rows), skip, progress=cb, log=lambda *_: None)
        except Exception as exc:     # surfaced to the user, never replaced with fake results
            bar.empty()
            st.error(f"Training failed: {exc}")
            return
        st.cache_data.clear()
        st.cache_resource.clear()
        st.session_state["selected_model"] = payload["best_model"]
        st.success(f"Training complete. {payload['load_info']['rows_loaded']:,} rows used "
                   f"({mode} mode). Best model by {payload['best_model_metric']}: "
                   f"{settings.MODEL_NAMES[payload['best_model']]}.")
        st.rerun()
