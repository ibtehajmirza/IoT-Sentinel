import pandas as pd
import streamlit as st

from config import settings
from dashboard import state
from dashboard.components import charts, metric_cards, theme, training_panel
from dashboard.pages import _common
from src.evaluation import METRIC_EXPLANATIONS, comparison_discussion, comparison_table


def _fmt_table(df: pd.DataFrame) -> pd.DataFrame:
    """Readable strings: 4 decimals for scores, thousands separators for row counts, n/a for missing."""
    def one(row_name, v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "n/a"
        return f"{int(v):,}" if row_name == "Train rows used" else f"{v:.4f}"
    return pd.DataFrame({c: {r: one(r, df.loc[r, c]) for r in df.index} for c in df.columns})


def _split_box(m: dict, names: dict):
    """Show the evidence that all algorithms share one train/test split (requirement: same split)."""
    si = m.get("split_info")
    if not si:
        st.caption("Split details are not stored in this training run. Re-train to record them.")
        return
    capped = [k for k, d in si["models"].items() if d["train_rows_used"] < si["train_rows"]]
    test_pct = round(si["test_size"] * 100)
    msg = (f"**Same split for every algorithm.** One stratified {100 - test_pct}/{test_pct} "
           f"train/test split (random seed {si['random_state']}): {si['train_rows']:,} training and {si['test_rows']:,} test records. "
           f"All {len(si['models'])} models were scored on the identical test set (fingerprint `{si['test_set_fingerprint'][:12]}`).")
    for k in capped:
        used = si["models"][k]["train_rows_used"]
        msg += (f" {names[k]} was trained on a capped sample of the training rows ({used:,} of {si['train_rows']:,}) "
                "because its prediction cost grows with training size.")
    st.info(msg)


def render():
    theme.page_header("Model Comparison", "Random Forest, Decision Tree and K-Nearest Neighbors, each trained and evaluated "
                                          "independently on the same held-out test set.")
    if not _common.ensure_models("mc_train"):
        return
    m = state.get_metrics()
    if not m:
        st.error("Model files exist but metrics.json is missing. Re-run training.")
        return
    models, names = m["models"], settings.MODEL_NAMES
    best = m["best_model"]
    di, li = m["data_info"], m["load_info"]

    st.caption(f"Trained {m['trained_at']} · **{m['mode'].title()} mode**: {li['rows_loaded']:,} of {li['rows_available']:,} rows loaded · "
               f"{di['train_rows']:,} training / {di['test_rows']:,} test rows · {di['n_features']} features · {di['n_classes']} classes")

    cols = st.columns(3)
    for col, k in zip(cols, settings.MODEL_KEYS):
        with col:
            metric_cards.model_card(k, models[k], best=(k == best))
    st.write("")
    st.success(f"🏆 Best model by **{m['best_model_metric']}** (macro F1, ties broken by macro recall): **{names[best]}**. "
               "Accuracy alone is not used because rare attack classes would hardly affect it.")

    _split_box(m, names)

    labels = {"accuracy": "Accuracy", "precision_macro": "Precision (macro)", "recall_macro": "Recall (macro)", "f1_macro": "F1 (macro)"}
    st.plotly_chart(charts.grouped_metric_bars(models, names, list(labels), labels, "Test-set performance"), width="stretch")
    t1, t2 = st.columns(2)
    t1.plotly_chart(charts.time_bars(models, names, "train_seconds", "Training time", "#a78bfa"), width="stretch")
    t2.plotly_chart(charts.time_bars(models, names, "predict_seconds", f"Prediction time ({models[best]['test_rows']:,} test records)", "#f59e0b"),
                    width="stretch")

    tab_disc, tab_rank, tab_cm, tab_rep, tab_gen, tab_def = st.tabs(
        ["Discussion", "Ranking", "Confusion matrices", "Classification reports", "Generalisation check", "Metric guide"])

    with tab_disc:
        st.markdown("##### Which algorithm performed better, and why?")
        for line in comparison_discussion(m):
            st.markdown(f"- {line}")
        st.caption("Generated from the saved test-set metrics of this training run; it changes when the models are re-trained.")

    with tab_rank:
        rank = pd.DataFrame(m["ranking"])[["rank", "name", "score", "recall_macro"]]
        rank.columns = ["Rank", "Model", m["best_model_metric"], "Recall (macro)"]
        st.dataframe(rank, hide_index=True, width="stretch")
        full = comparison_table(models, names)
        st.dataframe(_fmt_table(full), width="stretch")
        st.download_button("Download comparison table (CSV)", full.to_csv().encode("utf-8"),
                           file_name="model_comparison.csv", mime="text/csv", key="mc_dl_table")

    with tab_cm:
        k = st.selectbox("Model", settings.MODEL_KEYS, format_func=lambda x: names[x], key="mc_cm_model")
        norm = st.toggle("Normalise rows (show recall per class)", value=True)
        st.plotly_chart(charts.confusion_heatmap(models[k]["confusion_matrix"], models[k]["class_names"], norm,
                                                 f"{names[k]} — confusion matrix"), width="stretch")

    with tab_rep:
        k = st.selectbox("Model", settings.MODEL_KEYS, format_func=lambda x: names[x], key="mc_rep_model")
        rep = pd.DataFrame(models[k]["classification_report"]).T
        st.dataframe(rep.round(4), width="stretch")
        st.caption("Rows with low recall are attack types the model tends to miss.")

    with tab_gen:
        g = m.get("generalisation")
        if not g:
            st.info("The unseen-attack-family check was skipped or not applicable for this training run.")
        else:
            st.markdown(f"One whole attack family — **{g['held_out_family']}** ({g['held_out_test_rows']:,} test rows) — was removed from "
                        "training. The table shows how often each model still flagged those unseen attacks as malicious (not Benign).")
            gdf = pd.DataFrame({names[k]: {"Unseen family flagged malicious": v["unseen_family_flagged_malicious"],
                                           "Benign false-alarm rate": v.get("benign_false_alarm_rate")}
                                for k, v in g["models"].items()})
            st.dataframe(gdf.style.format("{:.1%}", na_rep="n/a"), width="stretch")
            st.caption("Limitations: only one family is held out; the held-out label cannot be predicted by definition, so only the "
                       "malicious-vs-benign outcome is judged; training uses a capped sample for speed. A random split (used for the main results) "
                       "can be optimistic because near-identical flows land in both train and test.")

    with tab_def:
        for key, text in METRIC_EXPLANATIONS.items():
            st.markdown(f"**{key.replace('_', ' ').title()}** — {text}")
        st.markdown("**Training time / prediction time** — wall-clock seconds on this machine; KNN trains instantly but predicts slowly.")

    st.markdown("#### Choose a model for traffic analysis")
    c1, c2 = st.columns([2, 1])
    with c1:
        _common.model_selector("mc_model", "Active model")
    with c2:
        st.write("")
        st.write("")
        if st.button("Analyze traffic with this model →", type="primary", key="mc_go"):
            state.navigate("Traffic Analysis")
            st.rerun()

    with st.expander("Retrain models"):
        training_panel.render("mc_retrain")
