import html

import streamlit as st

from config import settings

ACCENTS = {"blue": "#3b82f6", "cyan": "#22d3ee", "green": "#22c55e", "amber": "#f59e0b", "red": "#ef4444"}


def kpis(items: list[dict]):
    """items: [{label, value, sub?, tone?, help?}] rendered as a responsive grid."""
    cards = []
    for it in items:
        accent = ACCENTS.get(it.get("tone", "blue"), ACCENTS["blue"])
        tip = f' title="{html.escape(it["help"])}"' if it.get("help") else ""
        cards.append(
            f'<div class="kpi" style="--accent:{accent}"{tip}><div class="label">{html.escape(str(it["label"]))}</div>'
            f'<div class="value">{html.escape(str(it["value"]))}</div>'
            f'<div class="sub">{html.escape(str(it.get("sub", "")))}</div></div>')
    st.markdown(f'<div class="kpis">{"".join(cards)}</div>', unsafe_allow_html=True)


def model_card(key: str, m: dict, best: bool = False):
    name = settings.MODEL_NAMES[key]
    star = " 🏆 Best" if best else ""
    rows = [("Accuracy", f"{m['accuracy']:.4f}"), ("Precision (macro)", f"{m['precision_macro']:.4f}"),
            ("Recall (macro)", f"{m['recall_macro']:.4f}"), ("F1 (macro)", f"{m['f1_macro']:.4f}"),
            ("Training time", f"{m['train_seconds']:.2f} s"), ("Prediction time", f"{m['predict_seconds']:.2f} s")]
    body = "".join(f'<div class="row"><span>{a}</span><span>{b}</span></div>' for a, b in rows)
    st.markdown(f'<div class="model-card {"best" if best else ""}"><div class="nm">{name}{star}</div>{body}</div>',
                unsafe_allow_html=True)
