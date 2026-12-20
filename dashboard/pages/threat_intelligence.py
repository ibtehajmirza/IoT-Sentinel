import pandas as pd
import streamlit as st

from config import settings
from dashboard import state
from dashboard.components import charts, metric_cards, theme
from dashboard.pages import _common
from src.report_generator import build_pdf, findings_text, results_to_csv_bytes
from src.threat_assessment import recommendations_for


def render():
    theme.page_header("Threat Intelligence & Reports", "Summary of your latest analysis, findings, defensive recommendations and downloadable reports.")
    a = _common.require_analysis()
    if a is None:
        return
    s, r, mk = a["summary"], a["results"], a["model_key"]
    metrics = state.get_metrics()
    st.caption(f"Source: **{a['source']}** · Model: **{settings.MODEL_NAMES[mk]}** · Analysed {a['time']}")

    metric_cards.kpis([
        {"label": "Analysed", "value": f"{s['total']:,}", "tone": "blue"},
        {"label": "Benign", "value": f"{s['benign']:,}", "tone": "green"},
        {"label": "Malicious", "value": f"{s['malicious']:,}", "tone": "red"},
        {"label": "Critical + High", "value": f"{s['critical_high']:,}", "tone": "amber"},
        {"label": "Low-confidence malicious", "value": f"{s['low_confidence_malicious']:,}", "tone": "cyan",
         "help": "Malicious predictions below the confidence threshold; review manually."},
    ])

    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(charts.donut(["Benign", "Malicious"], [s["benign"], s["malicious"]], "Traffic mix",
                                 colors=["#22c55e", "#ef4444"]), width="stretch")
    if s["categories"]:
        c2.plotly_chart(charts.hbar(pd.Series(s["categories"]), "Attack category breakdown", "#3b82f6"), width="stretch")
    else:
        c2.success("No attack categories predicted.")
    c3.plotly_chart(charts.severity_bar(s["severity"]), width="stretch")

    st.markdown("#### Key findings")
    for line in findings_text(s):
        st.markdown(f"- {line}")

    st.markdown("#### Model information")
    if metrics and mk in metrics["models"]:
        m = metrics["models"][mk]
        st.markdown(f"{settings.MODEL_NAMES[mk]} — held-out test accuracy **{m['accuracy']:.4f}**, macro precision **{m['precision_macro']:.4f}**, "
                    f"macro recall **{m['recall_macro']:.4f}**, macro F1 **{m['f1_macro']:.4f}** "
                    f"(trained in {metrics['mode'].title()} mode on {metrics['load_info']['rows_loaded']:,} rows).")
    if a["optional_eval"]:
        o = a["optional_eval"]
        st.markdown(f"Uploaded labels agreed with predictions on **{o['exact_label_accuracy']:.1%}** of records "
                    f"(malicious-vs-benign: {o['malicious_vs_benign_accuracy']:.1%}).")

    st.markdown("#### Defensive recommendations")
    recs = recommendations_for(s["categories"].keys())
    if not recs:
        st.success("No malicious categories detected; no category-specific actions. Continue routine monitoring.")
    for cat, items in recs:
        with st.expander(f"{cat} ({s['categories'][cat]:,} records)"):
            for it in items:
                st.markdown(f"- {it}")
    st.caption("IoT Sentinel only recommends actions. It never blocks devices or changes network settings.")

    st.markdown("#### Download reports")
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ CSV prediction report", results_to_csv_bytes(r), file_name="iot_sentinel_report.csv",
                       mime="text/csv", width="stretch")
    if d2.button("📄 Generate PDF security report", key="gen_pdf", width="stretch", type="primary"):
        try:
            with st.spinner("Building PDF..."):
                st.session_state["_pdf"] = build_pdf(s, mk, a["source"], metrics, a["optional_eval"], a["column_report"])
            st.success("PDF ready — use the download button below.")
        except Exception as exc:
            st.error(f"Could not build the PDF: {exc}")
    if st.session_state.get("_pdf"):
        st.download_button("⬇️ Download PDF report", st.session_state["_pdf"], file_name="iot_sentinel_security_report.pdf",
                           mime="application/pdf", width="stretch")
