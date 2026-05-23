"""
visualization.py
================
Plotly chart builders themed to the velvet-purple aesthetic.

All charts are size-bounded and use transparent backgrounds so they sit
cleanly on top of the glassmorphism panels. No chart depends on
external state; every value passed in is rendered live.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import plotly.graph_objects as go

# --- shared palette ---------------------------------------------------- #
COLORS = {
    "bg":          "rgba(0,0,0,0)",
    "panel":       "rgba(28,18,54,0.0)",
    "text":        "#E9DDFF",
    "text_dim":    "#B7A6D8",
    "text_mute":   "#8A7AAE",
    "primary":     "#B07AFF",
    "primary_alt": "#7A3CFF",
    "accent":      "#FF4FD8",
    "ok":          "#52E5A4",
    "danger":      "#FF6B81",
    "grid":        "rgba(176,122,255,0.10)",
}

_FONT = dict(family="Outfit, sans-serif", color=COLORS["text"])


def _base_layout(height: int = 320, top: int = 28, bottom: int = 36) -> dict:
    return dict(
        height=height,
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["bg"],
        font=_FONT,
        margin=dict(l=18, r=18, t=top, b=bottom),
        hoverlabel=dict(
            bgcolor="#1B0F38",
            bordercolor=COLORS["primary"],
            font=dict(color=COLORS["text"], family="Outfit"),
        ),
    )


# --------------------------------------------------------------------- #
# 1. Confidence gauge
# --------------------------------------------------------------------- #
def confidence_gauge(confidence: float, label: str) -> go.Figure:
    """Half-circle gauge for prediction confidence (0..1)."""
    val = round(float(confidence) * 100, 2)
    bar_color = COLORS["danger"] if label == "Fake News" else COLORS["ok"]

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=val,
        number=dict(suffix="%", font=dict(size=34, color=COLORS["text"])),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=1, tickcolor=COLORS["text_mute"],
                      tickfont=dict(color=COLORS["text_mute"], size=11)),
            bar=dict(color=bar_color, thickness=0.32),
            bgcolor="rgba(255,255,255,0.04)",
            borderwidth=0,
            steps=[
                dict(range=[0, 50],  color="rgba(176,122,255,0.10)"),
                dict(range=[50, 80], color="rgba(176,122,255,0.22)"),
                dict(range=[80, 100], color="rgba(176,122,255,0.38)"),
            ],
        ),
        domain=dict(x=[0, 1], y=[0, 1]),
    ))
    fig.update_layout(**_base_layout(height=260, top=10, bottom=10))
    return fig


# --------------------------------------------------------------------- #
# 2. Probability bar (Fake vs Real for the current prediction)
# --------------------------------------------------------------------- #
def probability_bar(probabilities: Dict[str, float]) -> go.Figure:
    """Horizontal bar of class probabilities for the single prediction."""
    classes = list(probabilities.keys())
    values = [round(probabilities[c] * 100, 2) for c in classes]
    bar_colors = [COLORS["danger"] if c == "Fake News" else COLORS["ok"]
                  for c in classes]

    fig = go.Figure(go.Bar(
        x=values, y=classes, orientation="h",
        marker=dict(color=bar_colors, line=dict(width=0)),
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
        textfont=dict(color=COLORS["text"], size=12),
        hovertemplate="<b>%{y}</b><br>%{x:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        **_base_layout(height=200, top=20, bottom=30),
        xaxis=dict(range=[0, 109], showgrid=True, gridcolor=COLORS["grid"],
                   zeroline=False, tickfont=dict(color=COLORS["text_dim"], size=11),
                   ticksuffix="%"),
        yaxis=dict(showgrid=False, tickfont=dict(color=COLORS["text"], size=13)),
        showlegend=False,
        bargap=0.45,
    )
    return fig


# --------------------------------------------------------------------- #
# 3. Live session — confidence by prediction index
# --------------------------------------------------------------------- #
def session_history_chart(history: Sequence[dict]) -> go.Figure:
    """Per-prediction confidence line, coloured by verdict."""
    if not history:
        fig = go.Figure()
        fig.add_annotation(text="No predictions yet in this session.",
                           showarrow=False,
                           font=dict(color=COLORS["text_mute"], size=13))
        fig.update_layout(**_base_layout(height=260))
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        return fig

    idx = list(range(1, len(history) + 1))
    conf = [round(h["confidence"] * 100, 2) for h in history]
    labels = [h["label"] for h in history]
    point_colors = [COLORS["danger"] if l == "Fake News" else COLORS["ok"]
                    for l in labels]
    models = [h.get("model", "") for h in history]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=idx, y=conf, mode="lines",
        line=dict(color=COLORS["primary"], width=2),
        hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=idx, y=conf, mode="markers",
        marker=dict(color=point_colors, size=12,
                    line=dict(color="#1B0F38", width=2)),
        customdata=list(zip(labels, models)),
        hovertemplate=("Prediction #%{x}<br>Verdict: %{customdata[0]}"
                       "<br>Model: %{customdata[1]}"
                       "<br>Confidence: %{y:.2f}%<extra></extra>"),
        showlegend=False,
    ))
    fig.update_layout(
        **_base_layout(height=280),
        xaxis=dict(title="Prediction #", showgrid=False,
                   tickfont=dict(color=COLORS["text_dim"], size=11),
                   titlefont=dict(color=COLORS["text_mute"], size=11),
                   dtick=1),
        yaxis=dict(title="Confidence (%)", range=[0, 105],
                   showgrid=True, gridcolor=COLORS["grid"],
                   tickfont=dict(color=COLORS["text_dim"], size=11),
                   titlefont=dict(color=COLORS["text_mute"], size=11),
                   ticksuffix="%"),
    )
    return fig


# --------------------------------------------------------------------- #
# 4. Session — fake vs real counts
# --------------------------------------------------------------------- #
def session_class_counts(history: Sequence[dict]) -> go.Figure:
    """Donut of verdicts seen so far in the live session."""
    fake_n = sum(1 for h in history if h["label"] == "Fake News")
    real_n = sum(1 for h in history if h["label"] == "Real News")

    if fake_n + real_n == 0:
        fig = go.Figure()
        fig.add_annotation(text="Awaiting first prediction.",
                           showarrow=False,
                           font=dict(color=COLORS["text_mute"], size=13))
        fig.update_layout(**_base_layout(height=260))
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        return fig

    fig = go.Figure(go.Pie(
        labels=["Fake News", "Real News"],
        values=[fake_n, real_n],
        hole=0.62,
        marker=dict(colors=[COLORS["danger"], COLORS["ok"]],
                    line=dict(color="#0B0517", width=2)),
        textinfo="label+percent",
        textfont=dict(color=COLORS["text"], size=12),
        hovertemplate="<b>%{label}</b><br>%{value} predictions<br>%{percent}<extra></extra>",
    ))
    fig.update_layout(
        **_base_layout(height=260, top=10, bottom=10),
        showlegend=False,
        annotations=[dict(text=f"{fake_n+real_n}<br><span style='font-size:11px;color:{COLORS['text_mute']}'>Predictions</span>",
                          x=0.5, y=0.5, showarrow=False,
                          font=dict(size=18, color=COLORS["text"]))],
    )
    return fig


# --------------------------------------------------------------------- #
# 5. Model accuracy comparison (from training metrics)
# --------------------------------------------------------------------- #
def model_accuracy_bars(metrics: Dict[str, dict],
                        active_model: str | None = None) -> go.Figure:
    """Grouped accuracy/F1 chart with the active model highlighted."""
    names = [k for k in metrics.keys() if not k.startswith("_")]
    acc = [round(metrics[n]["accuracy"]  * 100, 2) for n in names]
    f1  = [round(metrics[n]["f1"]        * 100, 2) for n in names]

    def _bar_colors(values, base, highlight):
        return [highlight if (active_model and n == active_model) else base
                for n in names]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Accuracy", x=names, y=acc,
        marker=dict(color=_bar_colors(acc, COLORS["primary"], COLORS["accent"]),
                    line=dict(width=0)),
        text=[f"{v:.2f}%" for v in acc],
        textposition="outside",
        textfont=dict(color=COLORS["text"], size=11),
        hovertemplate="<b>%{x}</b><br>Accuracy: %{y:.2f}%<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="F1 Score", x=names, y=f1,
        marker=dict(color=_bar_colors(f1, "rgba(122,60,255,0.55)", "rgba(255,79,216,0.85)"),
                    line=dict(width=0)),
        text=[f"{v:.2f}%" for v in f1],
        textposition="outside",
        textfont=dict(color=COLORS["text_dim"], size=11),
        hovertemplate="<b>%{x}</b><br>F1: %{y:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        **_base_layout(height=340, top=40),
        barmode="group",
        bargap=0.28, bargroupgap=0.08,
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1,
                    font=dict(color=COLORS["text_dim"], size=11)),
        xaxis=dict(showgrid=False,
                   tickfont=dict(color=COLORS["text"], size=11)),
        yaxis=dict(range=[90, 101], showgrid=True, gridcolor=COLORS["grid"],
                   tickfont=dict(color=COLORS["text_dim"], size=11),
                   ticksuffix="%"),
    )
    return fig


# --------------------------------------------------------------------- #
# 6. Confusion matrix — professional, responsive, no clipping
# --------------------------------------------------------------------- #
def confusion_matrix_heatmap(cm: List[List[int]],
                             title: str = "") -> go.Figure:
    """Single confusion matrix, fixed compact size, on-cell annotations."""
    labels = ["Fake News", "Real News"]
    z = [[int(v) for v in row] for row in cm]
    total = sum(sum(r) for r in z) or 1

    # Build text annotations with both count and percent
    text = [[f"<b>{z[i][j]}</b><br><span style='font-size:10px;opacity:0.75'>"
             f"{(z[i][j] / total * 100):.1f}%</span>"
             for j in range(len(z[i]))]
            for i in range(len(z))]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=labels, y=labels,
        text=text, texttemplate="%{text}",
        textfont=dict(color="white", size=14, family="Outfit"),
        colorscale=[
            [0.0, "rgba(122,60,255,0.10)"],
            [0.5, "rgba(176,122,255,0.55)"],
            [1.0, "rgba(255,79,216,0.95)"],
        ],
        showscale=False,
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        xgap=4, ygap=4,
    ))
    fig.update_layout(
        **_base_layout(height=300, top=44, bottom=44),
        title=dict(text=title, x=0.5, xanchor="center",
                   font=dict(color=COLORS["text"], size=13)),
        xaxis=dict(title="Predicted", side="bottom",
                   tickfont=dict(color=COLORS["text"], size=11),
                   titlefont=dict(color=COLORS["text_mute"], size=11),
                   showgrid=False, zeroline=False,
                   constrain="domain"),
        yaxis=dict(title="Actual", autorange="reversed",
                   tickfont=dict(color=COLORS["text"], size=11),
                   titlefont=dict(color=COLORS["text_mute"], size=11),
                   showgrid=False, zeroline=False,
                   scaleanchor="x", scaleratio=1, constrain="domain"),
    )
    return fig


# --------------------------------------------------------------------- #
# 7. Top influential keywords for the current prediction
# --------------------------------------------------------------------- #
def keyword_importance_bar(keywords: List[dict], label: str) -> go.Figure:
    """Horizontal bar chart of the top features driving this prediction."""
    if not keywords:
        fig = go.Figure()
        fig.add_annotation(text="No significant keywords identified.",
                           showarrow=False,
                           font=dict(color=COLORS["text_mute"], size=12))
        fig.update_layout(**_base_layout(height=220))
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        return fig

    terms = [k["term"]  for k in keywords][::-1]
    scores = [round(k["score"], 4) for k in keywords][::-1]
    base = COLORS["danger"] if label == "Fake News" else COLORS["ok"]

    fig = go.Figure(go.Bar(
        x=scores, y=terms, orientation="h",
        marker=dict(color=base, opacity=0.85, line=dict(width=0)),
        text=[f"{s:+.3f}" for s in scores],
        textposition="outside",
        textfont=dict(color=COLORS["text_dim"], size=11),
        hovertemplate="<b>%{y}</b><br>Score: %{x:+.4f}<extra></extra>",
    ))
    fig.update_layout(
        **_base_layout(height=max(220, 28 * len(terms) + 60),
                       top=20, bottom=30),
        xaxis=dict(showgrid=True, gridcolor=COLORS["grid"],
                   zeroline=True, zerolinecolor=COLORS["text_mute"],
                   tickfont=dict(color=COLORS["text_dim"], size=11)),
        yaxis=dict(showgrid=False,
                   tickfont=dict(color=COLORS["text"], size=12)),
        showlegend=False,
        bargap=0.32,
    )
    return fig
