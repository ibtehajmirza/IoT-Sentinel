import streamlit as st

from config import settings
from dashboard import state


def render(page_title: str):
    ds = state.dataset_status()
    ready = state.models_ready()
    if ds["available"]:
        ds_pill = f'<span class="pill ok"><span class="dot"></span>Dataset: {ds["n_files"]} file(s), {ds["size_mb"]:,} MB</span>'
    else:
        ds_pill = '<span class="pill warn"><span class="dot"></span>Dataset: not found</span>'
    if ready:
        m = settings.MODEL_NAMES[state.selected_model()]
        model_pill = f'<span class="pill ok"><span class="dot"></span>Model: {m}</span>'
    else:
        model_pill = '<span class="pill bad"><span class="dot"></span>Models: not trained</span>'
    st.markdown(
        f"""<div class="topbar"><div class="left"><div class="brand" style="padding:0">
        <div class="logo">🛡️</div><div><div class="title">{settings.APP_NAME}</div>
        <div class="sub">{page_title}</div></div></div></div>
        <div>{ds_pill} {model_pill}</div></div>""", unsafe_allow_html=True)
