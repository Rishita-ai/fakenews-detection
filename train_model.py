"""
train_model.py
==============
Train the four classical fake-news classifiers on Fake.csv + True.csv.

Outputs (written to ./models/):
    vectorizer.pkl
    logistic_regression.pkl
    decision_tree.pkl
    random_forest.pkl
    gradient_boosting.pkl
    model_metrics.json     -> consumed by the Streamlit dashboard

Run:
    $ python train_model.py
    $ python train_model.py --sample 8000     # quick smoke test
    $ python train_model.py --test-size 0.25  # default
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Make the project root importable when run as a script from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocessing import clean_batch  # noqa: E402

# --------------------------------------------------------------------- #
BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree":       "decision_tree.pkl",
    "Random Forest":       "random_forest.pkl",
    "Gradient Boosting":   "gradient_boosting.pkl",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("train")


# --------------------------------------------------------------------- #
def load_dataset(sample: int | None = None) -> pd.DataFrame:
    fake_path = DATA_DIR / "Fake.csv"
    true_path = DATA_DIR / "True.csv"
    if not (fake_path.exists() and true_path.exists()):
        raise FileNotFoundError(
            f"Place Fake.csv and True.csv inside: {DATA_DIR}"
        )

    log.info("Loading Fake.csv + True.csv ...")
    fake = pd.read_csv(fake_path, on_bad_lines="skip", engine="python")
    true = pd.read_csv(true_path, on_bad_lines="skip", engine="python")
    fake["label"] = 0
    true["label"] = 1

    df = pd.concat([fake, true], axis=0, ignore_index=True)
    if "text" not in df.columns:
        raise ValueError("Datasets must contain a 'text' column.")

    df = df[["text", "label"]].dropna().reset_index(drop=True)
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    if sample is not None and sample < len(df):
        df = df.head(sample).reset_index(drop=True)
        log.info("Reduced to %d sample rows.", sample)

    log.info("Loaded %d rows | balance: %s",
             len(df), df["label"].value_counts().to_dict())
    return df


def build_models(random_state: int = 42) -> Dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, solver="liblinear", random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=40, min_samples_split=4, random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=140, n_jobs=-1, random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=4,
            random_state=random_state,
        ),
    }


def evaluate(model, X_test, y_test) -> Dict:
    y_pred = model.predict(X_test)
    return {
        "accuracy":  float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_test, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Fake News", "Real News"],
            zero_division=0,
        ),
    }


def run(sample: int | None, test_size: float) -> None:
    t_start = time.perf_counter()

    df = load_dataset(sample=sample)

    log.info("Cleaning text ...")
    df["clean"] = clean_batch(df["text"].tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"],
        test_size=test_size, stratify=df["label"], random_state=42,
    )

    log.info("Fitting TF-IDF (1-2 grams, max 30k features) ...")
    vectorizer = TfidfVectorizer(
        max_df=0.95, min_df=2, max_features=30_000, ngram_range=(1, 2),
    )
    Xv_train = vectorizer.fit_transform(X_train)
    Xv_test  = vectorizer.transform(X_test)
    log.info("Vectorizer matrix: train=%s test=%s",
             Xv_train.shape, Xv_test.shape)

    joblib.dump(vectorizer, MODELS_DIR / "vectorizer.pkl", compress=3)

    metrics: Dict[str, Dict] = {}
    for name, model in build_models().items():
        t0 = time.perf_counter()
        log.info("Training %s ...", name)
        model.fit(Xv_train, y_train)
        train_time = time.perf_counter() - t0

        scores = evaluate(model, Xv_test, y_test)
        scores["train_time_sec"] = round(train_time, 2)
        metrics[name] = scores
        log.info(
            "  -> acc=%.4f  prec=%.4f  rec=%.4f  f1=%.4f  (%.1fs)",
            scores["accuracy"], scores["precision"],
            scores["recall"], scores["f1"], train_time,
        )
        joblib.dump(model, MODELS_DIR / MODEL_FILES[name], compress=3)

    metrics["_dataset"] = {
        "total_rows": int(len(df)),
        "train_rows": int(Xv_train.shape[0]),
        "test_rows":  int(Xv_test.shape[0]),
        "fake_count": int((df["label"] == 0).sum()),
        "real_count": int((df["label"] == 1).sum()),
        "features":   int(Xv_train.shape[1]),
        "test_size":  float(test_size),
    }

    with (MODELS_DIR / "model_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    log.info("Metrics written: models/model_metrics.json")
    log.info("Done in %.1fs", time.perf_counter() - t_start)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train fake news classifiers.")
    p.add_argument("--sample", type=int, default=None,
                   help="Use only N rows for a fast run.")
    p.add_argument("--test-size", type=float, default=0.25,
                   help="Held-out test fraction (default 0.25).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(sample=args.sample, test_size=args.test_size)
