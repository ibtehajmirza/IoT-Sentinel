from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.threat_assessment import SEVERITY_COLORS, SEVERITY_ORDER

PALETTE = ["#3b82f6", "#22d3ee", "#22c55e", "#f59e0b", "#a78bfa", "#f472b6", "#ef4444", "#94a3b8"]
BG = "rgba(0,0,0,0)"


def _style(fig, height=340, legend=True):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=height,
        margin=dict(l=10, r=10, t=40, b=10), showlegend=legend,
        font=dict(color="#cbd5e8"), title_font=dict(size=14),
        legend=dict(orientation="h", y=-0.15))
    fig.update_xaxes(gridcolor="#1c2a47", zerolinecolor="#1c2a47")
    fig.update_yaxes(gridcolor="#1c2a47", zerolinecolor="#1c2a47")
    return fig


def donut(labels, values, title, colors=None, height=320):
    fig = go.Figure(go.Pie(labels=list(labels), values=list(values), hole=0.62, sort=False,
                           marker=dict(colors=colors or PALETTE, line=dict(color="#0b1220", width=2)),
                           textinfo="percent"))
    fig.update_layout(title=title)
    return _style(fig, height)


def hbar(series: pd.Series, title: str, color="#3b82f6", height=None, xlabel="Records"):
    s = series.sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index.astype(str), orientation="h", marker_color=color,
                           hovertemplate="%{y}: %{x:,}<extra></extra>"))
    fig.update_layout(title=title, xaxis_title=xlabel)
    return _style(fig, height or max(260, 22 * len(s) + 90), legend=False)


def severity_bar(counts: dict, title="Threat severity distribution"):
    vals = [counts.get(s, 0) for s in SEVERITY_ORDER]
    fig = go.Figure(go.Bar(x=SEVERITY_ORDER, y=vals, marker_color=[SEVERITY_COLORS[s] for s in SEVERITY_ORDER],
                           hovertemplate="%{x}: %{y:,}<extra></extra>"))
    fig.update_layout(title=title, yaxis_title="Records")
    return _style(fig, 320, legend=False)


def grouped_metric_bars(metrics: dict, names: dict, metric_keys: list[str], labels: dict, title: str):
    fig = go.Figure()
    for i, mk in enumerate(metric_keys):
        fig.add_bar(name=labels[mk], x=[names[k] for k in metrics],
                    y=[metrics[k][mk] for k in metrics], marker_color=PALETTE[i % len(PALETTE)],
                    hovertemplate="%{x}<br>%{y:.4f}<extra>" + labels[mk] + "</extra>")
    fig.update_layout(title=title, barmode="group", yaxis=dict(range=[0, 1.02]))
    return _style(fig, 360)


def time_bars(metrics: dict, names: dict, key: str, title: str, color: str):
    fig = go.Figure(go.Bar(x=[names[k] for k in metrics], y=[metrics[k][key] for k in metrics],
                           marker_color=color, hovertemplate="%{x}: %{y:.3f} s<extra></extra>"))
    fig.update_layout(title=title, yaxis_title="seconds")
    return _style(fig, 300, legend=False)


def confusion_heatmap(cm, class_names, normalize=True, title="Confusion matrix"):
    cm = np.array(cm, dtype=float)
    shown = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    fig = go.Figure(go.Heatmap(
        z=shown, x=class_names, y=class_names, colorscale="Blues", zmin=0,
        hovertemplate="True: %{y}<br>Predicted: %{x}<br>" + ("Share" if normalize else "Count") + ": %{z:.3f}<extra></extra>"))
    fig.update_layout(title=title, xaxis_title="Predicted", yaxis_title="True", yaxis_autorange="reversed")
    side = max(480, 18 * len(class_names) + 160)
    return _style(fig, min(side, 900), legend=False)


def importance_bar(df: pd.DataFrame, title: str, top=20, value_col="importance", color="#22d3ee"):
    d = df.head(top).iloc[::-1]
    fig = go.Figure(go.Bar(x=d[value_col], y=d["feature"], orientation="h", marker_color=color))
    fig.update_layout(title=title, xaxis_title=value_col.title())
    return _style(fig, max(320, 22 * len(d) + 100), legend=False)


def contribution_bar(df: pd.DataFrame, title: str, top=15):
    d = df.head(top).iloc[::-1]
    colors = ["#22c55e" if v > 0 else "#ef4444" for v in d["contribution"]]
    fig = go.Figure(go.Bar(x=d["contribution"], y=d["feature"], orientation="h", marker_color=colors,
                           customdata=d["value"], hovertemplate="%{y}<br>contribution %{x:.4f}<br>value %{customdata:.4g}<extra></extra>"))
    fig.update_layout(title=title, xaxis_title="Contribution to predicted class (green supports, red opposes)")
    return _style(fig, max(320, 24 * len(d) + 100), legend=False)


def missing_bar(df: pd.DataFrame, top=25):
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False).head(top)
    if miss.empty:
        return None
    return hbar(miss, "Missing values per column", color="#f59e0b", xlabel="Missing cells")


def corr_heatmap(df: pd.DataFrame, max_features=25, sample=20000):
    num = df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    if num.shape[1] < 2:
        return None
    if len(num) > sample:
        num = num.sample(sample, random_state=42)
    var = num.var().sort_values(ascending=False)
    cols = [c for c in var.index if var[c] > 0][:max_features]
    corr = num[cols].corr()
    fig = go.Figure(go.Heatmap(z=corr.values, x=cols, y=cols, colorscale="RdBu", zmid=0, zmin=-1, zmax=1))
    fig.update_layout(title=f"Correlation heatmap (top {len(cols)} features by variance)", yaxis_autorange="reversed")
    return _style(fig, 620, legend=False)


def feature_hist(series: pd.Series, title: str):
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    fig = px.histogram(s, nbins=50, color_discrete_sequence=["#3b82f6"])
    fig.update_layout(title=title, xaxis_title=series.name, yaxis_title="Count")
    return _style(fig, 300, legend=False)
