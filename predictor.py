"""
predictor.py
============
Inference engine for the Fake News Detection app.

Loads the TF-IDF vectorizer and the four classical classifiers once,
caches them, and exposes a single ``predict()`` function returning
both the verdict and the feature attributions that drove it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np

from preprocessing import clean_text

# --------------------------------------------------------------------- #
BASE_DIR    = Path(__file__).resolve().parent
MODELS_DIR  = BASE_DIR / "models"
METRICS_FILE = MODELS_DIR / "model_metrics.json"

MODEL_FILES: Dict[str, str] = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree":       "decision_tree.pkl",
    "Random Forest":       "random_forest.pkl",
    "Gradient Boosting":   "gradient_boosting.pkl",
}

LABEL_MAP = {0: "Fake News", 1: "Real News"}


@dataclass
class PredictionResult:
    model: str
    label: str
    label_index: int
    confidence: float
    probabilities: Dict[str, float]
    cleaned_text: str
    top_keywords: List[Dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------- #
# Artifact loading (cached at module level)
# --------------------------------------------------------------------- #
_vectorizer = None
_models: Dict[str, object] = {}
_metrics: Optional[dict] = None


def artifacts_ready() -> bool:
    return (MODELS_DIR / "vectorizer.pkl").exists() and all(
        (MODELS_DIR / fname).exists() for fname in MODEL_FILES.values()
    )


def load_artifacts() -> None:
    """Load vectorizer, all models and metrics into module-level caches."""
    global _vectorizer, _models, _metrics
    if _vectorizer is None:
        _vectorizer = joblib.load(MODELS_DIR / "vectorizer.pkl")
    if not _models:
        _models = {name: joblib.load(MODELS_DIR / fname)
                   for name, fname in MODEL_FILES.items()}
    if _metrics is None and METRICS_FILE.exists():
        with METRICS_FILE.open("r", encoding="utf-8") as fh:
            _metrics = json.load(fh)


def get_metrics() -> dict:
    load_artifacts()
    return _metrics or {}


def available_models() -> List[str]:
    return list(MODEL_FILES.keys())


# --------------------------------------------------------------------- #
# Explainability — top weighted TF-IDF features for the prediction
# --------------------------------------------------------------------- #
def _top_keywords(model, vector, label_index: int, k: int = 8
                  ) -> List[Dict[str, float]]:
    """
    Return up to k of the most influential terms for the current
    prediction. For linear models we use the signed coefficient *
    feature value; for tree models we fall back to feature_importances_
    masked by the non-zero TF-IDF features in this example.
    """
    feature_names = _vectorizer.get_feature_names_out()
    arr = vector.toarray()[0]
    nz = np.where(arr > 0)[0]
    if nz.size == 0:
        return []

    if hasattr(model, "coef_"):
        # Linear (Logistic Regression): coef points toward class 1.
        coef = model.coef_[0]                    # weights for label==1
        contrib = coef[nz] * arr[nz]
        # If predicted class is 0 ("Fake News"), most damning features
        # are the most negative contributions; flip sign so "score"
        # always means "supports the predicted class".
        if label_index == 0:
            contrib = -contrib
    elif hasattr(model, "feature_importances_"):
        # Tree-based: positive impurity-based importance scaled by TF-IDF.
        imp = model.feature_importances_
        contrib = imp[nz] * arr[nz]
    else:
        return []

    top_idx = np.argsort(contrib)[::-1][:k]
    out: List[Dict[str, float]] = []
    for i in top_idx:
        s = float(contrib[i])
        if s <= 0:
            continue
        out.append({"term": str(feature_names[nz[i]]), "score": round(s, 4)})
    return out


# --------------------------------------------------------------------- #
# Public predict()
# --------------------------------------------------------------------- #
def _probabilities(model, vector) -> Dict[str, float]:
    """Return {'Fake News': p, 'Real News': p} regardless of class order."""
    proba = model.predict_proba(vector)[0]
    classes = list(model.classes_)
    out = {LABEL_MAP[0]: 0.0, LABEL_MAP[1]: 0.0}
    for cls, p in zip(classes, proba):
        out[LABEL_MAP[int(cls)]] = float(p)
    return out


def predict(text: str, model_name: str) -> PredictionResult:
    """Run one prediction with the requested model."""
    if model_name not in MODEL_FILES:
        raise ValueError(f"Unknown model '{model_name}'. "
                         f"Choose from {list(MODEL_FILES)}.")
    if not text or not text.strip():
        raise ValueError("Please enter some news text before predicting.")

    load_artifacts()

    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Text contained no usable content after cleaning. "
                         "Please paste more substantive news content.")

    vec = _vectorizer.transform([cleaned])
    model = _models[model_name]

    pred = int(model.predict(vec)[0])
    probs = _probabilities(model, vec)
    label = LABEL_MAP[pred]
    confidence = float(probs[label])

    keywords = _top_keywords(model, vec, pred, k=8)

    return PredictionResult(
        model=model_name,
        label=label,
        label_index=pred,
        confidence=confidence,
        probabilities=probs,
        cleaned_text=cleaned,
        top_keywords=keywords,
    )
