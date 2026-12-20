import pandas as pd
import streamlit as st

from src.threat_assessment import SEVERITY_COLORS, SEVERITY_ORDER


def _sev_style(v):
    c = SEVERITY_COLORS.get(v)
    return f"color:{c}; font-weight:600" if c else ""


def show_results(results: pd.DataFrame, key: str = "res", height: int = 420, show_action=False):
    """Filterable/searchable prediction table. Returns the filtered frame."""
    c1, c2, c3 = st.columns([2, 2, 3])
    cats = sorted(results["Attack Category"].unique())
    sel_cat = c1.multiselect("Attack category", cats, key=f"{key}_cat", help="Filter by predicted attack category.")
    sev = [s for s in SEVERITY_ORDER if s in set(results["Severity"])]
    sel_sev = c2.multiselect("Severity", sev, key=f"{key}_sev", help="Filter by rule-based threat severity.")
    q = c3.text_input("Search", key=f"{key}_q", placeholder="Search record number, class, status...")

    f = results
    if sel_cat:
        f = f[f["Attack Category"].isin(sel_cat)]
    if sel_sev:
        f = f[f["Severity"].isin(sel_sev)]
    if q.strip():
        mask = f.astype(str).apply(lambda col: col.str.contains(q.strip(), case=False, regex=False)).any(axis=1)
        f = f[mask]

    cols = [c for c in f.columns if show_action or c != "Recommended Action"]
    view = f[cols]
    st.caption(f"Showing {len(view):,} of {len(results):,} records")
    shown = view.head(5000)
    styled = shown.style.map(_sev_style, subset=["Severity"])
    st.dataframe(
        styled, height=height, width="stretch", hide_index=True,
        column_config={"Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
                       "Record": st.column_config.NumberColumn("Record", format="%d")})
    if len(view) > 5000:
        st.caption("Table preview is limited to 5,000 rows; the CSV download contains all matching rows.")
    return f
