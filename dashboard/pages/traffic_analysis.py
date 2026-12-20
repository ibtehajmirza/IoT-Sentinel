import streamlit as st

from config import settings
from dashboard import state
from dashboard.components import metric_cards, tables, theme
from dashboard.pages import _common
from src import data_loader, prediction
from src.preprocessing import FeatureMismatchError
from src.report_generator import results_to_csv_bytes, summarize_analysis


def render():
    
    theme.page_header("Traffic Analysis", "Upload network-flow features, classify every record and assess its threat level. "
                                          "This is offline CSV analysis, not live monitoring.")
    if not _common.ensure_models("ta_train"):
        return
    pre = state.get_preprocessor()

    c1, c2 = st.columns([2, 1])
    with c2:
        model_key = _common.model_selector("ta_model")
        allow_missing = st.checkbox("Fill missing feature columns with training medians", value=False,
                                    help="Off by default: files lacking required columns are rejected. "
                                         "Turning this on gives less reliable predictions.")
    with c1:
        up = st.file_uploader("Network traffic CSV (CICIoT2023 feature format)", type=["csv"],
                              help=f"Max {settings.MAX_UPLOAD_MB} MB. A label column is optional and is never used for prediction.")

    if up is None:
        theme.empty_state("📡", "Upload a CSV to analyse",
                          f"The file needs the {len(pre.feature_names)} feature columns the models were trained on. "
                          "A label column is optional (used only for an extra accuracy check).")
        _show_existing()
        return

    try:
        df = data_loader.read_uploaded_csv(up)
    except data_loader.UploadValidationError as exc:
        st.error(f"Upload rejected: {exc}")
        return

    rep = pre.check_columns(df)
    has_label = any(str(c).lower() == pre.label_column.lower() for c in df.columns)
    st.success(f"File accepted: **{up.name}** — {len(df):,} rows × {df.shape[1]} columns "
               f"{'(label column found; kept separate)' if has_label else ''}")
    v1, v2, v3 = st.columns(3)
    v1.metric("Required features matched", f"{rep['matched']} / {len(pre.feature_names)}")
    v2.metric("Missing required", len(rep["missing"]))
    v3.metric("Extra columns ignored", len([c for c in rep["extra"] if c.lower() != pre.label_column.lower()]))
    if rep["missing"]:
        msg = f"Missing feature columns (first 8): {rep['missing'][:8]}"
        (st.warning if allow_missing else st.error)(msg + (" — will be median-filled." if allow_missing else
                                                          " — analysis is blocked. Fix the file or enable the median-fill option."))
        if not allow_missing:
            return
    if model_key == "knn" and len(df) > 50_000:
        st.warning("K-Nearest Neighbors is slow on large files (it compares each record with the training set).")

    if st.button("🔎 Analyze traffic", type="primary", key="ta_go"):
        bar = st.progress(0.0, text="Preprocessing and predicting...")
        try:
            out = prediction.predict_dataframe(
                df, model_key, preprocessor=pre, model=state.get_model(model_key),
                allow_missing=allow_missing, progress=lambda f: bar.progress(min(f, 1.0), text="Predicting..."))
        except FeatureMismatchError as exc:
            bar.empty()
            st.error(str(exc))
            return
        except Exception as exc:
            bar.empty()
            st.error(f"Analysis failed: {exc}")
            return
        bar.empty()
        results = out["results"]
        summary = summarize_analysis(results)
        opt = prediction.optional_evaluation(results, out["true_labels"])
        state.record_analysis(results, model_key, up.name, out["X"], out["true_labels"],
                              out["column_report"], opt, summary)
        st.success(f"Analysis complete: {summary['total']:,} records classified with {settings.MODEL_NAMES[model_key]}.")

    _show_existing()


def _show_existing():
    a = st.session_state.get("analysis")
    if not a:
        return
    s, r = a["summary"], a["results"]
    st.markdown(f"#### Results — {a['source']} · {settings.MODEL_NAMES[a['model_key']]}")
    metric_cards.kpis([
        {"label": "Records", "value": f"{s['total']:,}", "tone": "blue"},
        {"label": "Benign", "value": f"{s['benign']:,}", "tone": "green"},
        {"label": "Malicious", "value": f"{s['malicious']:,}", "tone": "red"},
        {"label": "Critical + High", "value": f"{s['critical_high']:,}", "tone": "amber"},
        {"label": "Mean confidence", "value": f"{s['mean_confidence']:.1%}", "tone": "cyan"},
    ])
    if s["malicious"] == 0:
        st.success("No malicious activity was detected by the selected model.")
    if a["optional_eval"]:
        o = a["optional_eval"]
        st.info(f"Labels were present in the file ({o['labelled_rows']:,} rows). Exact-label agreement: "
                f"**{o['exact_label_accuracy']:.1%}** · malicious-vs-benign agreement: "
                f"**{o['malicious_vs_benign_accuracy']:.1%}**. (Labels were not used for prediction.)")
    filtered = tables.show_results(r, key="ta")
    st.download_button("⬇️ Download predictions (CSV)", results_to_csv_bytes(filtered),
                       file_name="iot_sentinel_predictions.csv", mime="text/csv",
                       help="Downloads the rows matching the current filters.")
