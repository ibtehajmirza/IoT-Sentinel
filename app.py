import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from config import settings

__author__ = settings.AUTHOR
__app__ = settings.OWNER_ID

st.set_page_config(page_title=f"{settings.APP_NAME} - {settings.APP_DESCRIPTION}", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded",
                   menu_items={"About": f"{settings.OWNER_ID}\n\n{settings.APP_DESCRIPTION}"})

from dashboard import state
from dashboard.components import navbar, sidebar, theme
from dashboard.pages import (about, attack_classification, dataset_explorer, explainable_ai,
                             model_comparison, threat_intelligence, traffic_analysis)
from dashboard.pages import dashboard as dashboard_page

PAGES = {
    "Dashboard": dashboard_page.render,
    "Dataset Explorer": dataset_explorer.render,
    "Traffic Analysis": traffic_analysis.render,
    "Attack Classification": attack_classification.render,
    "Model Comparison": model_comparison.render,
    "Explainable AI": explainable_ai.render,
    "Threat Intelligence": threat_intelligence.render,
    "About": about.render,
}


def main():
    state.init_state()
    theme.apply_theme()
    sidebar.render()
    page = st.session_state["page"]
    navbar.render(page)
    try:
        PAGES.get(page, dashboard_page.render)()
    except Exception as exc:   # show the real error; never substitute fake output
        st.error(f"Something went wrong on this page: {exc}")
        with st.expander("Technical details"):
            st.exception(exc)
    theme.footer()


main()
