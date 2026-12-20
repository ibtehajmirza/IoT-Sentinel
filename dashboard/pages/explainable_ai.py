import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from config import settings
from dashboard import state
from dashboard.components import charts, theme
from dashboard.pages import _common
from src import explainability as xai
from src import prediction
from src.feature_engineering import attack_category, is_benign_label
from src.threat_assessment import recommended_action, severity_for

CAVEAT = ("**Explanation is not proof.** These charts show how the *model* weighed the input features. "
          "They do not establish what caused the traffic or confirm that an attack really took place.")


def _scaled(pre, X):
    return pre.transform_frame(X)[1]


@st.cache_data(show_spinner=False)
def _shap_cached(model_key: str, mtime: float, n_rows: int):
    model = state.get_model(model_key)
    samp = prediction.load_explain_sample()
    sv, xs = xai.shap_values_for(model, samp["X"], n_rows)
    return sv, xs


def render():
    theme.page_header("Explainable AI", "Understand why a model classified traffic the way it did.")
    if not _common.ensure_models("xai_train"):
        return
    st.info(CAVEAT)
    pre = state.get_preprocessor()
    samp = prediction.load_explain_sample()
    X, y = samp["X"], samp["y"]
    classes = pre.classes

    model_key = _common.model_selector("xai_model", "Model to explain")
    model = state.get_model(model_key)
    is_tree = model_key in xai.TREE_MODELS
    mtime = (settings.MODELS_DIR / f"{model_key}.joblib").stat().st_mtime

    tabs = st.tabs(["Global feature importance", "SHAP summary", "Individual prediction"] +
                   (["Decision rules"] if model_key == "decision_tree" else []))

    # ------------------------------------------------------------------ global
    with tabs[0]:
        if is_tree:
            imp = xai.global_importance(model_key, model, pre.feature_names)
        else:
            st.caption("KNN has no built-in importances, so permutation importance is used: shuffle one feature and "
                       "measure how much macro-F1 drops on a held-out sample.")
            ck = f"knn_imp_{mtime}"
            if ck not in st.session_state:
                if st.button("Compute permutation importance (may take a minute)", key="xai_knn_imp"):
                    with st.spinner("Computing..."):
                        st.session_state[ck] = xai.global_importance(
                            model_key, model, pre.feature_names, y_sample=y, scorer_X=_scaled(pre, X))
            imp = st.session_state.get(ck)
        if imp is not None:
            st.plotly_chart(charts.importance_bar(imp, f"{settings.MODEL_NAMES[model_key]} — top features ({imp['method'].iloc[0]})"),
                            width="stretch")
            st.dataframe(imp.head(30), hide_index=True, width="stretch")
            top3 = ", ".join(f"`{f}`" for f in imp["feature"].head(3))
            st.markdown(f"The most influential traffic features for this model overall are {top3}.")

    # ------------------------------------------------------------------ SHAP summary
    with tabs[1]:
        if not is_tree:
            st.info("SHAP's exact TreeExplainer applies to Random Forest and Decision Tree only. For KNN use the permutation "
                    "importance and the occlusion-based individual explanation (model-specific alternatives).")
        else:
            n_rows = st.slider("Sample size (held-out records)", 50, min(500, len(X)), min(200, len(X)), 50,
                               help="More rows = smoother plot but slower.")
            with st.spinner("Computing SHAP values..."):
                sv, xs = _shap_cached(model_key, mtime, n_rows)
            mean_abs = np.abs(sv).mean(axis=(0, 2))
            g = pd.DataFrame({"feature": pre.feature_names, "importance": mean_abs}).sort_values("importance", ascending=False)
            st.plotly_chart(charts.importance_bar(g, "Mean |SHAP| across all classes", color="#a78bfa"), width="stretch")
            present = [int(c) for c in model.classes_]
            ci_name = st.selectbox("Show SHAP summary for class", [classes[c] for c in present])
            ci = present.index(classes.index(ci_name))
            plt.close("all")
            with plt.style.context("dark_background"):
                fig = plt.figure(figsize=(8, 6), facecolor="#0b1220")
                shap.summary_plot(sv[:, :, ci], xs, show=False, max_display=15, plot_size=None)
                fig = plt.gcf()
                fig.patch.set_facecolor("#0b1220")
                for ax in fig.axes:
                    ax.set_facecolor("#0b1220")
                st.pyplot(fig, clear_figure=True)
            st.caption("Each dot is a record. Position = effect on the class score; colour = feature value (red high, blue low).")

    # ------------------------------------------------------------------ individual
    with tabs[2]:
        a = st.session_state.get("analysis")
        sources = ["Held-out test sample"] + (["Latest traffic analysis"] if a else [])
        src_choice = st.radio("Record source", sources, horizontal=True, key="xai_src")
        if src_choice == "Latest traffic analysis":
            data_X = a["X"]
            st.caption(f"Records from {a['source']}.")
        else:
            data_X = X
            st.caption("Records from the held-out test sample saved during training (true labels known).")
        rec = st.number_input("Record number", 1, len(data_X), 1, key="xai_rec") - 1
        row = data_X.iloc[[rec]]
        M = _scaled(pre, row) if model_key == "knn" else row
        proba = model.predict_proba(M)[0]
        pred_pos = int(proba.argmax())
        pred_label = int(model.classes_[pred_pos])
        pred_name, conf = classes[pred_label], float(proba[pred_pos])
        cat = attack_category(pred_name)
        mal = not is_benign_label(pred_name)
        sev, why = severity_for(cat, mal, conf)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Predicted class", pred_name)
        k2.metric("Attack category", cat)
        k3.metric("Confidence", f"{conf:.1%}", help="Model confidence is not the same as threat severity.")
        k4.metric("Severity", sev, help=why)
        if src_choice == "Held-out test sample":
            st.caption(f"True label of this sample record: **{classes[int(y[rec])]}**")
        st.markdown(f"**Recommended defensive action:** {recommended_action(cat, mal)}")

        with st.spinner("Computing explanation..."):
            if is_tree:
                contrib = xai.local_contributions_tree(model, row, pred_pos)
                method = "SHAP TreeExplainer"
            else:
                base = _scaled(pre, pd.DataFrame([pre.medians])).iloc[0]
                contrib = xai.local_contributions_occlusion(model, M, base, pred_label)
                method = "Feature occlusion (replace with training median, measure probability drop)"
        st.plotly_chart(charts.contribution_bar(contrib, f"Top feature contributions — {method}"), width="stretch")
        st.markdown(xai.narrative(pred_name, cat, contrib))
        with st.expander("Full contribution table"):
            st.dataframe(contrib, hide_index=True, width="stretch")
        if model_key == "decision_tree":
            st.markdown("**Rule path followed by this record**")
            for step in xai.decision_path_text(model, row, pre.feature_names, classes):
                st.markdown(f"- {step}")

    # ------------------------------------------------------------------ DT rules
    if model_key == "decision_tree":
        with tabs[3]:
            depth = st.slider("Rules depth shown", 1, 8, 4)
            st.caption(f"Actual tree depth: {model.get_depth()}, leaves: {model.get_n_leaves()}. Only the top levels are shown.")
            st.code(xai.decision_tree_rules(model, pre.feature_names, depth), language="text")
