# Multilingual Company Reputation & Sentiment Analysis

A binary sentiment classification system (`+1` positive / `-1` negative) for evaluating company reputation from customer and employee reviews in **Arabic**, **French**, and **English**.

It combines a leak-free data preparation pipeline, a lightweight TF-IDF + Logistic Regression model (`1.90 MB`), and a FastAPI web application with a live token-level explainer, batch CSV company reputation analytics, OpenAPI docs, and an integrated notebook viewer.

**Live Demo:** https://company-review-analysis-production.up.railway.app/  
Try the [Interactive Dashboard](https://company-review-analysis-production.up.railway.app/), [Notebooks Viewer](https://company-review-analysis-production.up.railway.app/notebooks), and [Swagger API Docs](https://company-review-analysis-production.up.railway.app/docs).

---

## Features

* **Multilingual Polarity Classifier (`AR · FR · EN`)**: Shared preprocessing module (`src/preprocess.py`) handling Arabic letter and diacritic normalization, contraction expansion, negation preservation, and emoji tokenization.
* **Leakage Prevention & Global Deduplication**: Strips automatic Booking.com rating prefixes (`استثنائي.`, `ضعيف جداً.`, etc.) from the HARD hotel corpus and drops conflicting or duplicate texts prior to splitting (`487,163` clean rows across the full prepared dataset; `486,449` across the 3 main languages).
* **Interactive Web Interface (Bundled Local Assets)**:
  * **Testeur en direct (`/`)**: Real-time prediction, confidence meter, adjustable `"À vérifier"` uncertainty threshold, normalized text preview, and per-token feature weights (`coef_ * tfidf`).
  * **Analyse CSV (`/?tab=reputation`)**: Upload any review CSV (`text` + optional `company`) or run the built-in 252-review multi-company sample (`data/sample_reviews.csv`) to aggregate reputation scores (`-1.00` to `+1.00`), flag low-sample companies (`< 30` reviews), filter predictions, and export results.
  * **Méthodologie (`/?tab=metrics`)**: Model comparison charts, per-language and per-source F1 breakdowns, and top positive/negative feature weights loaded from `models/evaluation_report.json`.
  * **NoteBooks (`/notebooks`)**: Dual-pane viewer for `01_data_preparation.ipynb` and `02_model_training.ipynb` with section outline, code toggle, tables, and embedded plots.
  * **API Docs (`/docs`)**: Interactive OpenAPI / Swagger documentation.

---

## Project Structure

```text
├── app.py                              # FastAPI application & routes (UI, API, Notebooks, Docs)
├── Dockerfile                          # Production container (Python 3.13-slim, non-root, $PORT)
├── requirements.txt                    # Full development, notebook & test dependencies
├── requirements-prod.txt               # Slim runtime dependencies for serving
├── .gitignore / .dockerignore          # Excludes heavy raw/processed datasets from Git & Docker builds
├── src/
│   ├── preprocess.py                   # Text cleaning, Arabic normalization & HARD prefix stripping
│   ├── predict.py                      # Model loading, token-level explainability & batch aggregation
│   └── notebook_viewer.py              # .ipynb renderer with section TOC & sanitized HTML outputs
├── notebooks/
│   ├── 01_data_preparation.ipynb       # Raw dataset ingestion, leakage audit, EDA & split export
│   └── 02_model_training.ipynb         # 3-fold CV, hyperparameter tuning, test evaluation & model export
├── models/
│   ├── model.joblib                    # Serialized TF-IDF + Logistic Regression pipeline (1.90 MB)
│   └── evaluation_report.json          # CV, test, per-language, per-source & manual benchmark metrics
├── data/
│   ├── sample_reviews.csv              # Held-out 252-review multi-company sample (19 companies)
│   ├── test_manual.csv                 # Curated 60-review company benchmark (20 per language)
│   └── processed/                      # (Gitignored) Train/val/test Parquet & CSV exports
├── data_sets/                          # (Gitignored) Raw gathered datasets
├── templates/
│   ├── index.html                      # Main 3-tab analytics dashboard
│   └── notebooks.html                  # Dual-pane notebook explorer
├── static/
│   ├── css/styles.css                  # Dashboard & notebook viewer styles
│   └── js/chart.umd.min.js             # Local Chart.js v4.4.7 bundle
└── tests/
    ├── test_preprocess.py              # Unit tests for normalization & leakage stripping
    └── test_api.py                     # FastAPI integration tests (UI, batch CSV, notebooks, endpoints)
```

---

## Data & Model Results

### Dataset Summary
Prepared in [notebooks/01_data_preparation.ipynb](notebooks/01_data_preparation.ipynb) from `HARD` (`balanced-reviews.txt`), `original_dataset.xlsx` (Arabic company & app reviews), `Amazon_EN`, `Amazon_FR`, `Glassdoor_2024`, and `ohidaoui/darija-reviews`:
* **Clean deduplicated corpus:** `487,163` reviews (`243,949` negative / `243,214` positive).
* **Training scope (3 main languages):** `389,158` train / `48,644` validation / `48,647` held-out test (`arabic`, `french`, `english`). Darija (`714` binary rows) was excluded from model training in [notebooks/02_model_training.ipynb](notebooks/02_model_training.ipynb) due to low sample count.

### Model Comparison (Held-Out Test Set, `n = 48,647`)

| Model | 3-Fold CV F1 | Test Accuracy | Test Macro F1 | Test ROC AUC | Fit Time |
|---|---:|---:|---:|---:|---:|
| Multinomial NB (`alpha=0.3`) | 0.8969 | 0.8969 | 0.8969 | 0.9615 | 0.18 s |
| **Logistic Regression (`alpha=0.25`)** *(selected)* | **0.9182** | **0.9206** | **0.9205** | **0.9743** | 13.66 s |
| Linear SVM (`C=0.3`) | 0.9186 | 0.9211 | 0.9211 | 0.9743 | 10.72 s |

Logistic Regression was selected for calibrated probability estimates (`predict_proba`) and direct linear token explainability at nearly identical F1 and ROC AUC to Linear SVM.

* **Per-Language Test Macro F1:** French **0.9399**, English **0.9326**, Arabic **0.8833** (`original_dataset` company/app reviews: **0.9151**, `HARD` hotels: **0.8701**, `Glassdoor_2024`: **0.8654**)
* **Manual Company-Review Benchmark (`data/test_manual.csv`, `n = 60`):** **91.67%** accuracy (`0.9165` macro F1: Arabic 95.0%, English 95.0%, French 85.0%)

---

## Running Locally

**Requirements:** Python `3.13` (matches the `scikit-learn==1.10.0` serialization used in `models/model.joblib`).

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   To run inference only without notebooks or tests, use `pip install -r requirements-prod.txt`.

2. **Start the web application:**
   ```bash
   uvicorn app:app --reload
   ```

3. **Open in your browser:**
   * Dashboard: http://127.0.0.1:8000/
   * Notebooks Explorer: http://127.0.0.1:8000/notebooks
   * Swagger API Docs: http://127.0.0.1:8000/docs

4. **Run tests:**
   ```bash
   pytest -v
   ```

To re-run the notebooks from scratch locally, place the raw datasets under `data_sets/` and execute `notebooks/01_data_preparation.ipynb` followed by `notebooks/02_model_training.ipynb`.

---

## Docker & Cloud Deployment

1. **Run locally with Docker:**
   ```bash
   docker build -t sentiment-analysis .
   docker run -p 8000:7860 -e PORT=7860 sentiment-analysis
   ```

2. **Deployed on Railway:**
   * Live URL: https://company-review-analysis-production.up.railway.app/
   * Connected to the GitHub repository; the included `Dockerfile` installs `requirements-prod.txt` and binds to `$PORT` automatically.

---

## Known Limitations

* **Dialect scope:** Trained on Arabic (MSA/Egyptian), French, and English; Moroccan Darija/Arabizi (`714` samples) was excluded due to insufficient training volume.
* **Domain shift:** Product (`Amazon_EN`/`FR`) and hotel (`HARD`) reviews differ slightly in phrasing from corporate or employee feedback, though `original_dataset`, `Glassdoor_2024`, and `test_manual.csv` provide direct company-domain evaluation.
* **Linear model boundaries:** Word unigrams and bigrams handle short negations well (`not good`, `pas mal`, `لا انصح`), while sarcasm and long-range negations across clauses remain harder.
* **Dependency matching:** `models/model.joblib` was serialized with `scikit-learn==1.10.0` on Python `3.13`; keep those versions matched when deploying.
