import io

import numpy as np
import pandas as pd
import streamlit as st

from config import settings
from dashboard.components import charts, metric_cards, theme
from src import data_loader
from src.feature_engineering import clean_features

SAMPLE_ROWS = 50_000


@st.cache_data(show_spinner=False)
def _load_folder_sample(files: tuple, rows_per_file: int) -> pd.DataFrame:
    parts = []
    for f in files:
        parts.append(pd.read_csv(f, nrows=rows_per_file, low_memory=False))
    df = pd.concat(parts, ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def render():
    theme.page_header("Dataset Explorer", "Inspect CICIoT2023 CSV data: structure, quality, class balance and feature relationships.")

    source = st.radio("Data source", ["Upload CSV file(s)", "Dataset folder"], horizontal=True,
                      help="Upload one or more CSVs, or read a sample of the files in the dataset folder.")
    df, name, note = None, None, ""
    if source == "Upload CSV file(s)":
        ups = st.file_uploader("CICIoT2023 CSV file(s)", type=["csv"], accept_multiple_files=True,
                               help=f"Max {settings.MAX_UPLOAD_MB} MB per file. Files are parsed as plain data only.")
        if not ups:
            theme.empty_state("🗂️", "Upload a CSV to begin", "Drop one or more CICIoT2023 CSV files above.")
            return
        frames = []
        for u in ups:
            try:
                frames.append(data_loader.read_uploaded_csv(u))
            except data_loader.UploadValidationError as exc:
                st.error(str(exc))
        if not frames:
            return
        df = pd.concat(frames, ignore_index=True)
        name = ", ".join(u.name for u in ups)
        st.success(f"Loaded {len(df):,} rows from {len(frames)} file(s).")
    else:
        files = data_loader.find_dataset_files()
        if not files:
            theme.empty_state("📂", "Dataset folder is empty",
                              f"Download CICIoT2023 from {settings.DATASET_URL} and place the CSV files in "
                              f"<code>{settings.DATASET_DIR}</code>.")
            return
        per = max(1000, SAMPLE_ROWS // len(files))
        with st.spinner("Reading a sample from the dataset folder..."):
            df = _load_folder_sample(tuple(str(f) for f in files), per)
        name = f"{len(files)} file(s) in dataset folder"
        note = (f"Showing the first {per:,} rows of each file ({len(df):,} rows) to keep memory low. "
                "Training can use all rows (Full Mode).")
        st.info(note)

    if df.empty:
        st.error("The data contains no rows.")
        return

    try:
        label_col = data_loader.detect_label_column(df.columns, settings.LABEL_COLUMN)
    except KeyError:
        label_col = None
        st.warning("No label column detected (set LABEL_COLUMN in config/settings.py). Class views are unavailable.")

    # ---- overview ----------------------------------------------------------
    mem_mb = df.memory_usage(deep=True).sum() / 1e6
    dup = int(df.duplicated().sum())
    miss = int(df.isna().sum().sum())
    metric_cards.kpis([
        {"label": "Dataset", "value": "CICIoT2023" if label_col else "Uploaded data", "sub": name[:40], "tone": "blue"},
        {"label": "Records", "value": f"{len(df):,}", "tone": "cyan"},
        {"label": "Columns", "value": df.shape[1], "sub": f"{mem_mb:,.1f} MB in memory", "tone": "blue"},
        {"label": "Missing cells", "value": f"{miss:,}", "tone": "amber" if miss else "green"},
        {"label": "Duplicate rows", "value": f"{dup:,}", "tone": "amber" if dup else "green"},
    ])

    t1, t2, t3, t4, t5 = st.tabs(["Overview", "Class distribution", "Feature distributions", "Correlation", "Quality & export"])

    with t1:
        st.markdown("**Sample records**")
        st.dataframe(df.head(100), width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Feature names & data types**")
            st.dataframe(pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values,
                                       "non-null": df.notna().sum().values}), width="stretch", hide_index=True, height=320)
        with c2:
            st.markdown("**Statistical summary (numeric)**")
            st.dataframe(df.describe().T.round(4), width="stretch", height=320)

    with t2:
        if label_col:
            counts = df[label_col].astype(str).str.strip().value_counts()
            st.plotly_chart(charts.hbar(counts, f"Class distribution ('{label_col}')", "#22d3ee"), width="stretch")
            st.dataframe(counts.rename("records").to_frame(), width="stretch")
            ratio = counts.max() / max(counts.min(), 1)
            st.caption(f"{len(counts)} classes. Largest/smallest class ratio: {ratio:,.0f}x — "
                       "strongly imbalanced data is why macro-averaged metrics and class weighting are used.")
        else:
            st.info("Label column not found.")

    with t3:
        feats = [c for c in df.select_dtypes(include=[np.number]).columns if c != label_col]
        if feats:
            pick = st.selectbox("Feature", feats, help="Histogram of the selected feature (inf values removed).")
            st.plotly_chart(charts.feature_hist(df[pick], f"Distribution of {pick}"), width="stretch")
        else:
            st.info("No numeric features found.")

    with t4:
        fig = charts.corr_heatmap(df.drop(columns=[label_col]) if label_col else df)
        if fig is None:
            st.info("Not enough numeric columns for a correlation heatmap.")
        else:
            st.plotly_chart(fig, width="stretch")
            st.caption("Computed on up to 20,000 sampled rows and the 25 highest-variance features.")

    with t5:
        fig = charts.missing_bar(df)
        if fig is None:
            st.success("No missing values in any column.")
        else:
            st.plotly_chart(fig, width="stretch")
        num = df.select_dtypes(include=[np.number])
        inf_count = int(np.isinf(num.to_numpy(dtype="float64")).sum()) if not num.empty else 0
        st.write(f"Infinite values: **{inf_count:,}** · Duplicate rows: **{dup:,}**")
        st.markdown("**Processed dataset**")
        st.caption("Applies the same cleaning used for training: strips names, drops identifier columns, "
                   "turns infinite values into missing, removes duplicates. (Imputation/scaling are fitted on training data only.)")
        if st.button("Prepare processed CSV", key="prep_csv"):
            clean, info = clean_features(df, label_col=label_col)
            st.session_state["_processed_csv"] = clean.to_csv(index=False).encode("utf-8")
            st.session_state["_processed_info"] = info
        if "_processed_csv" in st.session_state:
            info = st.session_state["_processed_info"]
            st.success(f"Processed: {info['rows_in']:,} → {info['rows_out']:,} rows "
                       f"({info['duplicates_removed']:,} duplicates removed, {info['infinite_values']:,} infinite values flagged).")
            st.download_button("⬇️ Download processed dataset (CSV)", st.session_state["_processed_csv"],
                               file_name="iot_sentinel_processed.csv", mime="text/csv")
