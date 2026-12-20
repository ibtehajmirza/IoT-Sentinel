import streamlit as st

from config import settings

COLORS = {
    "bg": "#0b1220", "panel": "#111a2e", "panel2": "#16213a", "border": "#223152",
    "blue": "#3b82f6", "cyan": "#22d3ee", "green": "#22c55e", "amber": "#f59e0b",
    "red": "#ef4444", "text": "#e6edf7", "muted": "#8b9bb8",
}

CSS = f"""
<style>
:root {{
  --bg:{COLORS['bg']}; --panel:{COLORS['panel']}; --panel2:{COLORS['panel2']}; --border:{COLORS['border']};
  --blue:{COLORS['blue']}; --cyan:{COLORS['cyan']}; --green:{COLORS['green']};
  --amber:{COLORS['amber']}; --red:{COLORS['red']}; --text:{COLORS['text']}; --muted:{COLORS['muted']};
}}
.stApp {{ background: var(--bg); color: var(--text);
  font-family: -apple-system, "Segoe UI", Roboto, Inter, "Helvetica Neue", Arial, sans-serif; }}
#MainMenu, footer, .stDeployButton {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3.5rem; max-width: 1400px; }}
section[data-testid="stSidebar"] {{ background: #0a101d; border-right: 1px solid var(--border); }}
section[data-testid="stSidebar"] .stButton > button {{
  width: 100%; justify-content: flex-start; text-align: left; background: transparent;
  border: 1px solid transparent; color: #b8c4dc; padding: .55rem .8rem; border-radius: 10px; font-weight: 500; }}
section[data-testid="stSidebar"] .stButton > button:hover {{ background: var(--panel2); color: #fff; border-color: var(--border); }}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
  background: linear-gradient(90deg, rgba(59,130,246,.22), rgba(34,211,238,.08));
  border-color: rgba(59,130,246,.55); color: #fff; }}
.brand {{ display:flex; align-items:center; gap:.6rem; padding:.3rem .2rem 1rem .2rem; }}
.brand .logo {{ width:38px; height:38px; border-radius:10px; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(135deg, var(--blue), var(--cyan)); font-size:20px; }}
.brand .name {{ font-weight:700; font-size:1.1rem; letter-spacing:.2px; }}
.brand .tag {{ color: var(--muted); font-size:.72rem; }}
.topbar {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:.6rem;
  background: var(--panel); border:1px solid var(--border); border-radius:14px; padding:.7rem 1rem; margin-bottom:1rem; }}
.topbar .left {{ display:flex; align-items:center; gap:.7rem; }}
.topbar .title {{ font-weight:700; font-size:1.05rem; }}
.topbar .sub {{ color:var(--muted); font-size:.78rem; }}
.pill {{ display:inline-flex; align-items:center; gap:.4rem; padding:.25rem .65rem; border-radius:999px;
  font-size:.75rem; border:1px solid var(--border); background: var(--panel2); color:#cbd5e8; white-space:nowrap; }}
.pill .dot {{ width:8px; height:8px; border-radius:50%; background: var(--muted); }}
.pill.ok .dot {{ background: var(--green); }} .pill.warn .dot {{ background: var(--amber); }} .pill.bad .dot {{ background: var(--red); }}
.page-head h1 {{ font-size:1.6rem; margin:.2rem 0 .1rem 0; }}
.page-head p {{ color: var(--muted); margin:0 0 1rem 0; }}
.kpis {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap:.8rem; margin:.4rem 0 1.1rem 0; }}
.kpi {{ background: var(--panel); border:1px solid var(--border); border-radius:14px; padding:.9rem 1rem; position:relative; overflow:hidden; }}
.kpi::before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:3px; background: var(--accent, var(--blue)); }}
.kpi .label {{ color: var(--muted); font-size:.74rem; text-transform:uppercase; letter-spacing:.6px; }}
.kpi .value {{ font-size:1.7rem; font-weight:700; margin-top:.15rem; }}
.kpi .sub {{ color: var(--muted); font-size:.74rem; margin-top:.1rem; }}
.card {{ background: var(--panel); border:1px solid var(--border); border-radius:14px; padding:1rem 1.1rem; margin-bottom:.8rem; }}
.card h4 {{ margin:0 0 .4rem 0; }}
.card .muted, .muted {{ color: var(--muted); }}
.model-card {{ background: var(--panel); border:1px solid var(--border); border-radius:14px; padding:1rem; height:100%; }}
.model-card.best {{ border-color: var(--cyan); box-shadow: 0 0 0 1px rgba(34,211,238,.25); }}
.model-card .nm {{ font-weight:700; font-size:1.05rem; }}
.model-card .row {{ display:flex; justify-content:space-between; padding:.18rem 0; border-bottom:1px dashed var(--border); font-size:.86rem; }}
.model-card .row span:first-child {{ color: var(--muted); }}
.badge {{ display:inline-block; padding:.1rem .5rem; border-radius:6px; font-size:.7rem; font-weight:600; }}
.sev-Critical {{ background: rgba(239,68,68,.18); color:#fca5a5; }} .sev-High {{ background: rgba(249,115,22,.18); color:#fdba74; }}
.sev-Medium {{ background: rgba(245,158,11,.18); color:#fcd34d; }} .sev-Low {{ background: rgba(34,197,94,.18); color:#86efac; }}
.empty {{ text-align:center; padding:2rem 1rem; border:1px dashed var(--border); border-radius:14px; color: var(--muted); background: var(--panel); }}
.empty .big {{ font-size:2rem; }}
.app-footer {{ position:fixed; left:0; right:0; bottom:0; z-index:50; text-align:center; font-size:.72rem; color:#64748b;
  background: linear-gradient(0deg, var(--bg) 60%, rgba(11,18,32,0)); padding:.7rem 0 .45rem 0; pointer-events:none; }}
.app-footer .wm {{ opacity:.35; letter-spacing:2px; margin-left:.8rem; font-size:.62rem; }}
.side-credit {{ color:#64748b; font-size:.7rem; padding:1rem .3rem 0 .3rem; }}
.side-credit .wm {{ opacity:.45; letter-spacing:1.5px; font-size:.6rem; }}
div[data-testid="stDataFrame"] {{ border:1px solid var(--border); border-radius:12px; }}
.stTabs [data-baseweb="tab-list"] {{ gap:.3rem; }}
.stTabs [data-baseweb="tab"] {{ background: var(--panel); border-radius:10px 10px 0 0; padding:.4rem .9rem; }}
@media (max-width: 768px) {{
  .block-container {{ padding-left:.8rem; padding-right:.8rem; }}
  .kpi .value {{ font-size:1.35rem; }} .topbar {{ padding:.6rem .7rem; }}
}}
</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)
    # Best-effort page metadata (local DOM edit only; static string, no network requests).
    st.html(
        f"""<script>
        (function () {{
          var add = function (n, c) {{ if (!document.head.querySelector('meta[name="' + n + '"]')) {{
              var m = document.createElement('meta'); m.name = n; m.content = c; document.head.appendChild(m); }} }};
          add('author', '{settings.AUTHOR}'); add('application-name', '{settings.APP_NAME}');
          add('description', '{settings.APP_DESCRIPTION}');
        }})();
        </script>""", unsafe_allow_javascript=True)


def page_header(title: str, subtitle: str = ""):
    st.markdown(f'<div class="page-head"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def empty_state(icon: str, title: str, message: str):
    st.markdown(f'<div class="empty"><div class="big">{icon}</div><h4>{title}</h4><div>{message}</div></div>',
                unsafe_allow_html=True)


def footer():
    st.markdown(
        f'<div class="app-footer">Developed by {settings.AUTHOR}'
        f'<span class="wm">{settings.AUTHOR.upper()}</span></div>', unsafe_allow_html=True)
