import pandas as pd
import streamlit as st

from config import settings
from dashboard import state
from dashboard.components import charts, metric_cards, theme
from src.threat_assessment import SEVERITY_COLORS, SEVERITY_ORDER


def render():
    theme.page_header(f"Welcome to {settings.APP_NAME}", settings.APP_SUBTITLE)
    metrics = state.get_metrics()
    ds = state.dataset_status()
    a = st.session_state.get("analysis")

    # ---- status row ------------------------------------------------------
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="card"><h4>Dataset status</h4><span class="muted">'
                    f'{"✅ " + str(ds["n_files"]) + " CSV file(s), " + str(ds["size_mb"]) + " MB in dataset folder" if ds["available"] else "⚠️ CICIoT2023 not found in the dataset folder"}'
                    f'</span></div>', unsafe_allow_html=True)
    with c2:
        if metrics:
            di = metrics["data_info"]
            txt = (f'✅ Trained ({metrics["mode"].title()} mode) on {metrics["load_info"]["rows_loaded"]:,} rows · '
                   f'{di["n_classes"]} classes · {di["n_features"]} features')
        else:
            txt = "⚠️ Models not trained yet"
        st.markdown(f'<div class="card"><h4>Models</h4><span class="muted">{txt}</span></div>', unsafe_allow_html=True)
    with c3:
        name = settings.MODEL_NAMES[state.selected_model()] if metrics else "—"
        st.markdown(f'<div class="card"><h4>Selected model</h4><span class="muted">{name}</span></div>',
                    unsafe_allow_html=True)

    # ---- quick navigation -----------------------------------------------
    st.markdown("##### Quick navigation")
    n1, n2, n3, n4 = st.columns(4)
    for col, (label, page) in zip([n1, n2, n3, n4], [("📡 Analyse traffic", "Traffic Analysis"),
                                                     ("🗂️ Explore dataset", "Dataset Explorer"),
                                                     ("⚖️ Compare models", "Model Comparison"),
                                                     ("🛰️ Reports", "Threat Intelligence")]):
        if col.button(label, key=f"qn_{page}", width="stretch"):
            state.navigate(page)
            st.rerun()

    if not metrics and not a:
        st.write("")
        theme.empty_state("🛡️", "Nothing to show yet",
                          "Add the CICIoT2023 CSV files to the dataset folder, train the models "
                          "(Model Comparison page), then analyse a CSV. Every number on this dashboard comes from real data and results.")
        return

    # ---- KPIs from the latest real analysis ------------------------------
    st.markdown("##### Latest traffic analysis")
    if a:
        s = a["summary"]
        st.caption(f"File: {a['source']} · Model: {settings.MODEL_NAMES[a['model_key']]} · {a['time']}")
        metric_cards.kpis([
            {"label": "Analyzed records", "value": f"{s['total']:,}", "tone": "blue"},
            {"label": "Benign", "value": f"{s['benign']:,}", "tone": "green",
             "sub": f"{s['benign'] / max(s['total'], 1):.1%}"},
            {"label": "Malicious", "value": f"{s['malicious']:,}", "tone": "red",
             "sub": f"{s['malicious'] / max(s['total'], 1):.1%}"},
            {"label": "Attack categories", "value": len(s["categories"]), "tone": "cyan"},
            {"label": "Critical + High", "value": f"{s['critical_high']:,}", "tone": "amber"},
        ])
        g1, g2, g3 = st.columns(3)
        g1.plotly_chart(charts.donut(["Benign", "Malicious"], [s["benign"], s["malicious"]],
                                     "Benign vs malicious", colors=["#22c55e", "#ef4444"]), width="stretch")
        if s["categories"]:
            g2.plotly_chart(charts.hbar(pd.Series(s["categories"]), "Attack category distribution", "#3b82f6"),
                            width="stretch")
        else:
            g2.info("No attack categories were predicted.")
        g3.plotly_chart(charts.severity_bar(s["severity"]), width="stretch")

        st.markdown("##### Recent detections (highest severity first)")
        r = a["results"]
        mal = r[r["Attack Category"] != "Benign"].copy()
        if mal.empty:
            st.success("No malicious activity was detected by the selected model in the latest analysis.")
        else:
            mal["_o"] = mal["Severity"].map({k: i for i, k in enumerate(SEVERITY_ORDER)})
            top = mal.sort_values(["_o", "Confidence"], ascending=[True, False]).head(10).drop(columns=["_o", "Recommended Action"])
            st.dataframe(top, hide_index=True, width="stretch")
    else:
        st.info("No traffic has been analysed in this session yet. Use **Traffic Analysis** to upload a CSV.")

    # ---- model performance overview (real, from training) ------------------
    if metrics:
        st.markdown("##### Model performance overview")
        labels = {"accuracy": "Accuracy", "recall_macro": "Recall (macro)", "f1_macro": "F1 (macro)"}
        names = settings.MODEL_NAMES
        st.plotly_chart(charts.grouped_metric_bars(metrics["models"], names, list(labels), labels,
                                                   "Held-out test results from training"), width="stretch")
        best = metrics["ranking"][0]
        st.caption(f"Best model by {metrics['best_model_metric']}: **{best['name']}**.")

    # ---- history ------------------------------------------------------------
    st.markdown("##### Recent analysis history (this session)")
    if st.session_state["history"]:
        st.dataframe(pd.DataFrame(st.session_state["history"][::-1]), hide_index=True, width="stretch")
    else:
        st.caption("No analyses run yet in this session.")
