"""
app.py
======
Fake News Detection Using NLP — Streamlit interface.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from predictor import (  # noqa: E402
    PredictionResult, artifacts_ready, available_models,
    get_metrics, load_artifacts, predict,
)
from visualization import (  # noqa: E402
    confidence_gauge, confusion_matrix_heatmap, keyword_importance_bar,
    model_accuracy_bars, probability_bar, session_class_counts,
    session_history_chart,
)

logging.basicConfig(level=logging.WARNING)

BASE_DIR = Path(__file__).resolve().parent
CSS_FILE = BASE_DIR / "assets" / "styles.css"


# ====================================================================
#  Page config + CSS
# ====================================================================
st.set_page_config(
    page_title="Fake News Detection Using NLP",
    page_icon="🜲",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    if CSS_FILE.exists():
        st.markdown(f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>",
                    unsafe_allow_html=True)


_load_css()


# ====================================================================
#  Session state
# ====================================================================
if "history" not in st.session_state:
    st.session_state.history: list[dict] = []
if "last_result" not in st.session_state:
    st.session_state.last_result: PredictionResult | None = None
if "input_text" not in st.session_state:
    st.session_state.input_text = ""


# ====================================================================
#  Cached loaders (real values only — no placeholders)
# ====================================================================
@st.cache_resource(show_spinner=False)
def _bootstrap():
    load_artifacts()
    return get_metrics()


# ====================================================================
#  Sidebar
# ====================================================================
def render_sidebar(metrics: dict) -> str:
    st.sidebar.markdown(
        """
        <div class="sb-brand">
            <div class="logo">FN</div>
            <div>
                <div class="name">Fake News Detection</div>
                <div class="tag">Using NLP</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown('<div class="sb-pill">Model</div>',
                        unsafe_allow_html=True)
    model_name = st.sidebar.selectbox(
        "Classifier",
        options=available_models(),
        label_visibility="collapsed",
    )

    ds = metrics.get("_dataset", {})
    m = metrics.get(model_name, {})

    st.sidebar.markdown(
        f"""
        <div class="sb-pill" style="margin-top:1rem">Active Model Metrics</div>
        <div class="metric-card" style="margin-bottom:0.5rem">
            <div class="label">Accuracy</div>
            <div class="value">{(m.get('accuracy', 0) * 100):.2f}%</div>
        </div>
        <div class="metric-card" style="margin-bottom:0.5rem">
            <div class="label">F1 Score</div>
            <div class="value">{(m.get('f1', 0) * 100):.2f}%</div>
        </div>
        <div class="metric-card" style="margin-bottom:0.5rem">
            <div class="label">Precision</div>
            <div class="value">{(m.get('precision', 0) * 100):.2f}%</div>
        </div>
        <div class="metric-card">
            <div class="label">Recall</div>
            <div class="value">{(m.get('recall', 0) * 100):.2f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        f"""
        <div class="sb-pill" style="margin-top:1.2rem">Training Dataset</div>
        <div style="color:var(--text-dim); font-size:0.86rem; line-height:1.7">
            Total rows: <b>{ds.get('total_rows', 0):,}</b><br>
            Fake / Real: <b>{ds.get('fake_count', 0):,}</b> / <b>{ds.get('real_count', 0):,}</b><br>
            Test split: <b>{int(ds.get('test_size', 0) * 100)}%</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("---")
    if st.sidebar.button("Clear session", use_container_width=True,
                         type="secondary"):
        st.session_state.history = []
        st.session_state.last_result = None
        st.session_state.input_text = ""
        st.rerun()

    return model_name


# ====================================================================
#  Hero
# ====================================================================
def render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-eyebrow">AI · NLP · Misinformation Analysis</div>
            <h1 class="hero-title">Fake News Detection Using NLP</h1>
            <p class="hero-sub">
                Paste any news article, headline, or paragraph below.
                The system cleans the text, vectorises it with TF-IDF, runs the
                selected machine learning model, and returns a verdict with a
                confidence score and the keywords that drove the decision.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ====================================================================
#  Input panel
# ====================================================================
def render_input_panel(model_name: str) -> tuple[str, bool]:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">News Text</p>',
                unsafe_allow_html=True)

    text = st.text_area(
        "News content",
        value=st.session_state.input_text,
        placeholder="Paste the news article or headline here…",
        height=200,
        label_visibility="collapsed",
        key="text_area_input",
    )

    col_a, col_b = st.columns([1, 4])
    with col_a:
        run = st.button(f"Analyse with {model_name}",
                        use_container_width=True)
    with col_b:
        st.caption(f"Pipeline: text cleaning → TF-IDF → {model_name} → "
                   "probability + explainability")

    st.markdown('</div>', unsafe_allow_html=True)
    return text, run


# ====================================================================
#  Verdict + live charts (per-prediction)
# ====================================================================
def render_verdict(result: PredictionResult) -> None:
    css_class = "fake" if result.label_index == 0 else "real"
    icon = "🛑" if result.label_index == 0 else "✅"
    st.markdown(
        f"""
        <div class="verdict {css_class}">
            <div class="label">Verdict · {result.model}</div>
            <div class="value">{icon} {result.label}</div>
            <div class="meta">
                Model confidence: <b>{result.confidence * 100:.2f}%</b>
                &nbsp;·&nbsp; Fake: <b>{result.probabilities['Fake News'] * 100:.2f}%</b>
                &nbsp;·&nbsp; Real: <b>{result.probabilities['Real News'] * 100:.2f}%</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">Confidence</p>',
                    unsafe_allow_html=True)
        st.plotly_chart(confidence_gauge(result.confidence, result.label),
                        use_container_width=True,
                        config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">Class Probabilities</p>',
                    unsafe_allow_html=True)
        st.plotly_chart(probability_bar(result.probabilities),
                        use_container_width=True,
                        config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)


# ====================================================================
#  Explainability
# ====================================================================
def render_explainability(result: PredictionResult) -> None:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">Explainability · '
                'Most Influential Keywords</p>',
                unsafe_allow_html=True)

    if not result.top_keywords:
        st.info("The model could not isolate clearly influential terms in "
                "this text — the prediction came from many small features "
                "rather than a few dominant ones.")
    else:
        st.plotly_chart(
            keyword_importance_bar(result.top_keywords, result.label),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.caption("Score = TF-IDF weight × model contribution toward the "
                   "predicted class. Higher means the term pushed the "
                   "decision more strongly in that direction.")

    st.markdown('</div>', unsafe_allow_html=True)


# ====================================================================
#  Real-time session analytics
# ====================================================================
def render_session_analytics() -> None:
    history = st.session_state.history
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">Real-Time Session Analytics</p>',
                unsafe_allow_html=True)

    c1, c2 = st.columns([2, 1])
    with c1:
        st.plotly_chart(session_history_chart(history),
                        use_container_width=True,
                        config={"displayModeBar": False})
    with c2:
        st.plotly_chart(session_class_counts(history),
                        use_container_width=True,
                        config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)


# ====================================================================
#  Model performance dashboard (from real training metrics)
# ====================================================================
def render_performance(metrics: dict, active_model: str) -> None:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">Model Performance · '
                'Trained on Fake.csv + True.csv</p>',
                unsafe_allow_html=True)

    st.plotly_chart(model_accuracy_bars(metrics, active_model),
                    use_container_width=True,
                    config={"displayModeBar": False})

    st.markdown('<p class="section-title" style="margin-top:0.8rem">'
                'Confusion Matrices · Held-Out Test Set</p>',
                unsafe_allow_html=True)

    names = [k for k in metrics.keys() if not k.startswith("_")]
    cols = st.columns(2)
    for i, name in enumerate(names):
        cm = metrics[name].get("confusion_matrix")
        if not cm:
            continue
        with cols[i % 2]:
            st.plotly_chart(
                confusion_matrix_heatmap(cm, title=name),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    st.markdown('</div>', unsafe_allow_html=True)


# ====================================================================
#  Main
# ====================================================================
def main() -> None:
    if not artifacts_ready():
        st.error(
            "Trained models were not found in `./models/`. Run "
            "`python train_model.py` once before launching the app."
        )
        st.stop()

    metrics = _bootstrap()
    model_name = render_sidebar(metrics)

    render_hero()
    text, run = render_input_panel(model_name)

    if run:
        try:
            with st.spinner(f"Running {model_name}…"):
                result = predict(text, model_name)
            st.session_state.last_result = result
            st.session_state.input_text = text
            st.session_state.history.append({
                "ts": datetime.now().strftime("%H:%M:%S"),
                "model": result.model,
                "label": result.label,
                "label_index": result.label_index,
                "confidence": result.confidence,
                "probabilities": result.probabilities,
                "snippet": text[:140] + ("…" if len(text) > 140 else ""),
            })
        except ValueError as exc:
            st.warning(str(exc))
        except Exception as exc:                       # pragma: no cover
            st.error(f"Prediction failed: {exc}")

    if st.session_state.last_result is not None:
        render_verdict(st.session_state.last_result)
        render_explainability(st.session_state.last_result)

    render_session_analytics()
    render_performance(metrics, model_name)


if __name__ == "__main__":
    main()
