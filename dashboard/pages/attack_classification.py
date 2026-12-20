import pandas as pd
import streamlit as st

from dashboard import state
from dashboard.components import charts, theme
from src.threat_assessment import ATTACK_INFO, SEVERITY_COLORS, severity_for


def render():
    theme.page_header("Attack Classification", "Attack families, how they behave and how to defend against them. "
                                               "Counts come from the training dataset and from your latest analysis.")
    metrics = state.get_metrics()
    a = st.session_state.get("analysis")

    train_counts, cat_of = {}, {}
    if metrics:
        train_counts = metrics["data_info"]["class_counts_total"]
        cat_of = metrics["class_categories"]
    detected = a["results"]["Predicted Class"].value_counts().to_dict() if a else {}
    detected_cat = a["results"]["Attack Category"].value_counts().to_dict() if a else {}

    if not metrics and not a:
        st.info("Train the models and/or analyse traffic to see real record counts. Category descriptions are shown below.")

    # ---- chart ------------------------------------------------------------
    c1, c2 = st.columns(2)
    if train_counts:
        by_cat = pd.Series(train_counts).groupby(lambda c: cat_of.get(c, "Other Attack")).sum()
        c1.plotly_chart(charts.hbar(by_cat, "Training dataset: records per category (after cleaning)", "#22d3ee"), width="stretch")
    if detected_cat:
        c2.plotly_chart(charts.hbar(pd.Series(detected_cat), "Latest analysis: predicted records per category", "#3b82f6"),
                        width="stretch")
    elif a:
        c2.info("No records in the latest analysis fall into any category.")

    # ---- category cards ------------------------------------------------------
    present = list(dict.fromkeys(cat_of.values())) if cat_of else []
    cats = [c for c in ATTACK_INFO if c != "Benign" and (not present or c in present)]
    if present:
        st.caption("Showing categories that exist in the trained dataset's labels.")
    for cat in cats:
        info = ATTACK_INFO[cat]
        sev, _ = severity_for(cat, True, None)
        n_train = sum(v for k, v in train_counts.items() if cat_of.get(k) == cat)
        n_det = detected_cat.get(cat, 0)
        with st.expander(f"{cat}  ·  severity rule: {sev}  ·  in dataset: {n_train:,}  ·  detected: {n_det:,}"):
            st.markdown(f"<span class='badge sev-{sev}'>{sev}</span>", unsafe_allow_html=True)
            st.markdown(f"**What it is:** {info['summary']}")
            st.markdown(f"**Typical behaviour:** {info['behavior']}")
            st.markdown(f"**Security implications:** {info['implications']}")
            st.markdown("**Recommended defensive measures:**\n" + "\n".join(f"- {d}" for d in info["defenses"]))
            classes = [k for k in train_counts if cat_of.get(k) == cat]
            if classes:
                st.markdown("**Specific labels in the dataset:** " + ", ".join(
                    f"`{k}` ({train_counts[k]:,}{'; detected ' + str(detected.get(k, 0)) if a else ''})" for k in classes))
    st.caption("Severity colours: " + " · ".join(f"{k}" for k in SEVERITY_COLORS))
