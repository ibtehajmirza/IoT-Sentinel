import streamlit as st

from config import settings

NAV = [
    ("Dashboard", "📊"), ("Dataset Explorer", "🗂️"), ("Traffic Analysis", "📡"),
    ("Attack Classification", "🎯"), ("Model Comparison", "⚖️"), ("Explainable AI", "🔍"),
    ("Threat Intelligence", "🛰️"), ("About", "ℹ️"),
]


def render():
    with st.sidebar:
        st.markdown(
            f'<div class="brand"><div class="logo">🛡️</div><div><div class="name">{settings.APP_NAME}</div>'
            f'<div class="tag">AI-based NIDS</div></div></div>', unsafe_allow_html=True)
        for name, icon in NAV:
            active = st.session_state.get("page") == name
            if st.button(f"{icon}  {name}", key=f"nav_{name}", type="primary" if active else "secondary",
                         width="stretch"):
                st.session_state["page"] = name
                st.rerun()
        st.markdown(
            f'<div class="side-credit">v{settings.APP_VERSION} · Offline CSV analysis<br>'
            f'Developed by {settings.AUTHOR}<br><span class="wm">{settings.AUTHOR.upper()}</span></div>',
            unsafe_allow_html=True)
