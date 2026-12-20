import streamlit as st

from config import settings
from dashboard.components import theme


def render():
    theme.page_header(f"About {settings.APP_NAME}", settings.APP_SUBTITLE)
    st.warning("**Scope:** IoT Sentinel performs dataset-based and uploaded-CSV analysis. It is **not** a live network monitor: "
               "it does not capture packets or watch a network in real time.")

    st.markdown("#### Project description")
    st.write("IoT Sentinel is an AI-based Network Intrusion Detection System (NIDS) for IoT traffic. It classifies pre-extracted "
             "network-flow records as benign or as one of the attack classes in CICIoT2023, rates the threat, and explains the decision.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Objectives")
        st.markdown("- Detect malicious IoT traffic and classify the attack type\n- Compare three ML algorithms fairly (macro-F1, recall)\n"
                    "- Explain predictions with SHAP / model-specific methods\n- Assess threat severity with documented rules\n"
                    "- Produce downloadable CSV and PDF analysis reports")
        st.markdown("#### Machine-learning algorithms")
        st.markdown("1. **Random Forest** — ensemble of decision trees (class-weighted)\n2. **Decision Tree** — interpretable learned rules\n"
                    "3. **K-Nearest Neighbors** — distance-weighted vote on scaled features")
        st.markdown("#### Technology stack")
        st.markdown("Python 3 · Streamlit · scikit-learn · pandas · NumPy · Plotly · Matplotlib · Seaborn · SHAP · joblib · ReportLab")
    with c2:
        st.markdown("#### Dataset")
        st.markdown(f"**{settings.DATASET_NAME}**, Canadian Institute for Cybersecurity, University of New Brunswick — "
                    f"[{settings.DATASET_URL}]({settings.DATASET_URL}). Attack families: DDoS, DoS, Reconnaissance, Web-based, "
                    "Brute Force, Spoofing, Mirai, plus benign traffic. The dataset belongs to its authors and is not redistributed here; "
                    "please cite it when you use it.")
        st.markdown("#### System architecture")
        st.code("CSV files ─► data_loader ─► feature_engineering (clean) ─► preprocessing (fit on train only)\n"
                "                                   │\n"
                "                      train_models (RF · DT · KNN) ─► evaluation ─► models/*.joblib + metrics.json\n"
                "                                   │\n"
                "Upload CSV ─► prediction ─► threat_assessment ─► explainability ─► Streamlit dashboard ─► CSV / PDF reports",
                language="text")

    st.markdown("#### Limitations")
    st.markdown(
        "- Offline analysis only; no packet capture or live monitoring.\n"
        "- Models know only the attack types in CICIoT2023 and can miss new or modified attacks.\n"
        "- Random train/test splits can overstate real-world accuracy because similar flows appear on both sides; "
        "the unseen-family check gives a partial, limited view.\n"
        "- Quick Mode trains on a subset; KNN is trained on a capped sample and is slow on large files.\n"
        "- SHAP/occlusion explain model behaviour, not causes. Predictions are decision support, not proof of an attack.\n"
        "- Severity is rule-based and configurable in `config/settings.py`; it is separate from model confidence.")

    st.markdown("#### Course project")
    ci = settings.COURSE_INFO
    members = "".join(f"<li>{m['name']}" + (f" &middot; {m['roll_no']}" if m.get("roll_no") else "") + "</li>"
                      for m in settings.GROUP_MEMBERS)
    st.markdown(f'<div class="card"><b>{ci["course"]}</b> &middot; {ci["term"]}<br>'
                f'<span class="muted">{ci["department"]}, {ci["university"]}</span><br>'
                f'<span class="muted">Instructor: {ci["instructor"]}</span><br><br>'
                f'<b>Group members</b><ul>{members}</ul></div>', unsafe_allow_html=True)

    st.markdown("#### Developer information")
    st.markdown(f'<div class="card"><b>{settings.AUTHOR}</b><br><span class="muted">Original developer of {settings.APP_NAME} · '
                f'BS Cyber Security · AI semester project</span><br><span class="muted">Version {settings.APP_VERSION}</span></div>',
                unsafe_allow_html=True)
    st.caption("Original application code © its developer. CICIoT2023 and third-party libraries remain the property of their respective owners and licences.")
