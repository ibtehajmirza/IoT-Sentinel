"""IoT Sentinel | Developed by Ibtehaj Ali Mirza - helpers shared by pages."""
import streamlit as st

from config import settings
from dashboard import state
from dashboard.components import theme, training_panel


def ensure_models(key: str) -> bool:
    """If models are not trained, show setup guidance + training panel and return False."""
    if state.models_ready():
        return True
    theme.empty_state("🧠", "Models are not trained yet",
                      "Train Random Forest, Decision Tree and KNN on CICIoT2023 first. "
                      "Nothing is shown until real results exist.")
    st.write("")
    with st.expander("Train the models", expanded=True):
        training_panel.render(key=key)
    return False


def require_analysis(go_to_label="Go to Traffic Analysis") -> dict | None:
    a = st.session_state.get("analysis")
    if a is None:
        theme.empty_state("📡", "No traffic analysed yet",
                          "Upload a CICIoT2023-style CSV on the Traffic Analysis page. "
                          "Statistics here are built only from analyses you run.")
        st.write("")
        if st.button(go_to_label, key=f"goto_ta_{st.session_state.get('page')}", type="primary"):
            state.navigate("Traffic Analysis")
            st.rerun()
    return a


def model_selector(key: str, label="Model used for analysis") -> str:
    keys = settings.MODEL_KEYS
    cur = state.selected_model()
    choice = st.selectbox(label, keys, index=keys.index(cur), format_func=lambda k: settings.MODEL_NAMES[k], key=key,
                          help="Each model is a separately trained classifier.")
    st.session_state["selected_model"] = choice
    return choice
