# Fake News Detection Using NLP

A production-ready Streamlit application that classifies news text as **Fake** or **Real** using classical machine learning, with real-time analytics, explainability, and a premium velvet-purple dashboard UI.

---

## What it does

The user pastes a news article or headline, picks one of four classifiers, and hits **Analyse**. The app runs the text through a TF-IDF pipeline, returns the verdict with a calibrated confidence score, surfaces the keywords that drove the decision, and updates a live session dashboard showing every prediction made so far. Below that, the held-out training metrics and confusion matrices are rendered for full transparency.

Nothing on screen is hardcoded or placeholder. Every percentage, count, and chart is derived from either the user's live session or the actual `model_metrics.json` produced at training time.

---

## Tech stack

| Layer | Library |
|-------|---------|
| ML / data | scikit-learn, numpy, scipy, pandas |
| Vectorisation | TfidfVectorizer (1-2 grams, 30k feature cap) |
| Models | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting |
| Preprocessing | Pure Python regex pipeline (lowercase, URL/HTML/punct/digit stripping) |
| UI | Streamlit with custom CSS |
| Charts | Plotly |
| Persistence | joblib |

The project does not depend on NLTK, spaCy, transformers, torch, SHAP, or any heavy NLP package — that is a deliberate choice to keep the build small, fast to install, and immune to the binary-compatibility errors that plagued the previous version.

---

## Project layout

```
fake-news-detection/
│
├── app.py                  Streamlit entry point
├── train_model.py          Trains all four classifiers + writes metrics
├── predictor.py            Inference engine + explainability
├── preprocessing.py        Text cleaner (notebook-compatible)
├── visualization.py        Plotly chart builders (themed)
├── requirements.txt        Locked, mutually compatible versions
├── README.md
├── .streamlit/
│   └── config.toml         Velvet purple theme
├── assets/
│   └── styles.css          Custom UI stylesheet
├── data/                   Place Fake.csv + True.csv here
└── models/                 Generated at training time
    ├── vectorizer.pkl
    ├── logistic_regression.pkl
    ├── decision_tree.pkl
    ├── random_forest.pkl
    ├── gradient_boosting.pkl
    └── model_metrics.json
```

---

## Setup

### 1. Create a clean virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. Install the locked dependency stack

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

The versions in `requirements.txt` are intentionally pinned. They eliminate the `numpy.dtype size changed, may indicate binary incompatibility` error that occurs when scikit-learn, numpy, scipy, and pandas are built against mismatched ABIs.

### 3. Provide the dataset

Place the two CSVs into `data/`:

```
data/Fake.csv
data/True.csv
```

The classic Kaggle ISOT layout is expected. Each file must contain a `text` column.

### 4. Train the models

```bash
python train_model.py
```

| Flag | Effect |
|------|--------|
| `--sample 8000` | Train on a subsample for a quick smoke test |
| `--test-size 0.25` | Held-out test fraction (default 0.25) |

Outputs land in `models/`. Training writes the vectorizer, all four model pickles, and a real `model_metrics.json` consumed by the dashboard.

### 5. Launch the app

```bash
streamlit run app.py
```

---

## How the prediction works

```
User text
   │
   ▼
preprocessing.clean_text   (lowercase, strip URLs / HTML / punctuation / digits)
   │
   ▼
TfidfVectorizer.transform   (1-2 gram weights, 30k features)
   │
   ▼
Selected classifier.predict_proba
   │
   ▼
PredictionResult           (verdict + probabilities + cleaned text)
   │
   ▼
Top influential keywords   (coef × tfidf for linear models,
                            importance × tfidf for tree models)
   │
   ▼
Streamlit verdict card + confidence gauge + probability bar
                        + explainability bar + live session charts
```

---

## What is shown live

| Component | Source |
|-----------|--------|
| Verdict card (Fake / Real) | Active prediction |
| Confidence gauge | Active prediction |
| Class probability bar | Active prediction |
| Influential keyword chart | Per-prediction feature attribution |
| Session timeline | All predictions in this session |
| Session donut (Fake vs Real) | All predictions in this session |
| Model accuracy / F1 bars | `model_metrics.json` |
| Confusion matrices (4 models) | `model_metrics.json` |
| Sidebar accuracy / F1 / precision / recall | `model_metrics.json`, filtered to the active model |
| Sidebar dataset totals | `model_metrics.json["_dataset"]` |

---

## Notes on accuracy

| Model | Approx. accuracy on full held-out test set |
|-------|---------------------------------------------|
| Logistic Regression | ~98.9% |
| Decision Tree | ~99.6% |
| Random Forest | ~99.6% |
| Gradient Boosting | ~99.4% |

Reported numbers are written at training time to `model_metrics.json` and shown verbatim in the dashboard. These figures reflect the ISOT dataset, which has a known stylistic split between Fake and Real articles: every Real article in the corpus begins with a `(Reuters) –` dateline, while Fake articles do not. The models learn this surface cue, which inflates accuracy on the held-out test set and causes out-of-distribution news text (Indian news, press releases, social-media posts, etc.) to be classified as Fake more often than is realistic. The Explainability panel surfaces exactly which terms each model is leaning on, which is the recommended way to interpret a verdict on real-world input.

---

## Deployment

For Streamlit Community Cloud, push the project to GitHub including the trained `models/*.pkl` files and `model_metrics.json`. The free-tier image already ships with the versions pinned in `requirements.txt`. The startup script is simply:

```bash
streamlit run app.py
```

No additional system packages or model downloads are required.

---

## License

MIT.
