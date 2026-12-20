# 🛡️ IoT Sentinel

**An Intelligent and Explainable AI-Based Network Intrusion Detection and Attack Classification System**

_IoT Sentinel | Developed by Ibtehaj Ali Mirza_

IoT Sentinel is a Streamlit web application that classifies IoT network-flow records from the **CICIoT2023** dataset as benign or as one of many attack classes, rates the threat, explains each decision (SHAP and model-specific methods) and produces CSV/PDF reports. It compares three independently trained machine-learning algorithms: **Random Forest, Decision Tree and K-Nearest Neighbors**.

> **Scope:** IoT Sentinel analyses the CICIoT2023 dataset and CSV files you upload. It is **not** a live network monitor and does not capture packets.

---

## 1. Problem statement

IoT devices are numerous, weakly secured and frequent targets of DDoS, botnet, brute-force and spoofing attacks. Analysts need tools that flag malicious flows, say what kind of attack it is, how serious it is, and _why_ the model thinks so.

## 2. Objectives

- Detect malicious IoT traffic and classify the attack type (multiclass).
- Compare three ML algorithms fairly, emphasising macro recall/F1 (missing rare attacks is the costly error).
- Explain predictions (global and per-record).
- Assess severity with documented, configurable rules — separate from model confidence.
- Generate downloadable CSV and PDF analysis reports.

## 3. Dataset

**CICIoT2023** — Canadian Institute for Cybersecurity, University of New Brunswick. Benign traffic plus many attacks grouped into DDoS, DoS, Reconnaissance, Web-based, Brute Force, Spoofing and Mirai, provided as pre-extracted flow features in CSV files.

**Download:** <https://www.unb.ca/cic/datasets/iotdataset-2023.html> — get the **CSV feature files** (not PCAPs) and copy them into `dataset/` (sub-folders are searched). The dataset is **not** included in this repository and belongs to its authors; please cite it when you use it.

The app does not hard-code feature or label names: it reads them from your files (label column auto-detected, or set `LABEL_COLUMN` in `config/settings.py`). If no dataset is found, the app shows setup instructions — it never substitutes synthetic data.

## 4. Features

| Page                      | What it does                                                                                                                                                                                                                                                                                              |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Dashboard**             | KPIs, benign/malicious, category and severity charts, recent detections, model overview, session history — only from real analyses/training results                                                                                                                                                       |
| **Dataset Explorer**      | Upload or sample the dataset folder; size, dtypes, missing/duplicate/infinite values, class distribution, feature histograms, correlation heatmap, processed-CSV download                                                                                                                                 |
| **Traffic Analysis**      | Validate an uploaded CSV, choose a model, predict every record (class, category, confidence, severity, status), filter/search, download CSV. Labels in the file are kept separate and used only for an optional accuracy check                                                                            |
| **Attack Classification** | Description, behaviour, implications and defences per attack family, with real counts from the dataset and your analysis                                                                                                                                                                                  |
| **Model Comparison**      | Three model cards, a **same-split evidence box**, metric charts, a generated **written discussion of which algorithm performed better and why**, rankings, full comparison table (CSV download), confusion matrices, classification reports, unseen-attack-family check, model selection, in-app training |
| **Explainable AI**        | Global importance, SHAP summary, per-record contribution chart + narrative, Decision Tree rules and rule path                                                                                                                                                                                             |
| **Threat Intelligence**   | Findings, recommendations for detected categories, CSV and PDF reports                                                                                                                                                                                                                                    |
| **About**                 | Project, stack, architecture, limitations, course/group details, developer information                                                                                                                                                                                                                    |

## 5. Algorithms (each trained, evaluated and saved separately)

1. **Random Forest** — 100 trees, `class_weight="balanced_subsample"`; probabilities and impurity importances; SHAP TreeExplainer.
2. **Decision Tree** — Gini, `max_depth=20`, balanced class weights; readable rules and rule path; SHAP TreeExplainer.
3. **K-Nearest Neighbors** — k=5, distance-weighted voting on **standardised** features; training sample capped (`KNN_MAX_TRAIN_ROWS`) because prediction cost grows with training size. SHAP has no fast exact method for KNN, so permutation importance (global) and feature occlusion (local) are used instead.

Hyper-parameters live in `config/settings.py`.

## 6. Technology stack

Python 3 · Streamlit · scikit-learn · pandas · NumPy · Plotly · Matplotlib · Seaborn · SHAP · joblib · ReportLab.

## 7. Architecture

```
CSV files ─► data_loader ─► feature_engineering (clean) ─► preprocessing (fit on TRAIN only)
                                   │
                    train_models (RF · DT · KNN) ─► evaluation ─► models/*.joblib + metrics.json
                                   │
Upload CSV ─► prediction ─► threat_assessment ─► explainability ─► dashboard/ (Streamlit) ─► report_generator (CSV/PDF)
```

```
app.py                  entry point (wiring only)
config/settings.py      paths, hyper-parameters, severity rules, upload limits
src/                    data_loader · feature_engineering · preprocessing · train_models ·
                        evaluation · prediction · threat_assessment · explainability · report_generator
dashboard/              components/ (theme, sidebar, navbar, cards, charts, tables, training panel) · pages/ (8 pages) · state.py
tests/                  pytest suite (uses an artificial schema-compatible fixture, test-only)
dataset/ models/ reports/ notebooks/ screenshots/
```

## 8. Installation

```bash
git clone https://github.com/ibtehajmirza/IoT-Sentinel.git && cd IoT-Sentinel
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 9. Run

```bash
streamlit run app.py
```

## 10. Train the models

Put CICIoT2023 CSVs in `dataset/`, then either use **Model Comparison → Train** in the app, or:

```bash
python -m src.train_models --mode quick            # representative subset (default 100k rows, rare classes kept)
python -m src.train_models --mode quick --rows 300000
python -m src.train_models --mode full             # every row; needs lots of RAM and time (KNN is the slowest to predict)
python -m src.train_models --skip-generalisation   # skip the extra robustness check
```

The app reads the saved files and never retrains on page load. Models are written to `models/` (git-ignored). The number of rows used is shown in the app.

Optional: set `IOT_SENTINEL_HOME` to keep `dataset/`, `models/` and `reports/` on another drive.

## 11. Example usage

1. Train (above) → open **Model Comparison**, review metrics and pick a model.
2. **Traffic Analysis** → upload a CSV with the trained feature columns → _Analyze traffic_.
3. Filter by category/severity, download predictions.
4. **Explainable AI** → choose a record to see which features drove its class.
5. **Threat Intelligence** → _Generate PDF security report_.

## 12. Evaluation methodology

- Cleaning: strip names, drop identifier columns, infinite → missing, drop duplicates, drop constant columns.
- **One stratified 80/20 split shared by all algorithms** (seed in `config/settings.py`); the split settings, row counts and a test-set fingerprint are saved in `metrics.json` (`split_info`) and shown on the Model Comparison page. Imputation medians, scaler and label encoder are **fitted on training rows only** and stored with the feature order; the label is never a feature.
- Imbalance handled with class weights (RF/DT) and distance-weighted voting (KNN), inside training only; test data is never resampled.
- Metrics on the held-out set: accuracy, macro and weighted precision/recall/F1, confusion matrix, classification report, training and prediction time, plus malicious-detection and false-alarm rates.
- **Best model = highest macro-F1** (ties → macro recall), not accuracy.
- **Unseen-family check:** one whole attack family is held out of training; we report how often it is still flagged malicious. Limits: one family only, only malicious-vs-benign is judged, capped training sample.

### Severity rules (`config/settings.py`, `src/threat_assessment.py`)

Critical = DDoS, DoS, Mirai · High = Brute Force, Web-based, Spoofing · Medium = Reconnaissance, or any malicious call with confidence < 60 % (flagged for review) · Low = benign. Severity ≠ confidence. The app only recommends actions; it never blocks devices or changes networks.

## 13. Security of the app itself

CSV-only uploads with extension, size (200 MB) and row limits; binary detection; files parsed as data only (never executed); models are loaded only from `models/` (never from uploads, since joblib files are pickles); errors are shown, never replaced by fake results; no credentials, telemetry or network calls in project code. _(Streamlit itself may look up your public IP at startup to print an "External URL".)_

## 14. Testing

```bash
python -m pytest -q tests
```

Covers cleaning, quick-mode sampling, leakage-safe preprocessing, training/prediction round trip for all three models, the shared train/test split record, the written comparison discussion, severity rules, upload validation, missing models/dataset, and a headless render of all pages (including Model Comparison and About after training). The tests use a small **artificial** schema-compatible fixture (`tests/fixture_data.py`) to verify code correctness only; it is never used by the app and says nothing about real accuracy.

## 15. Screenshots

Add screenshots taken after training on the real dataset to `screenshots/` and link them here.

## 16. Limitations

- Offline analysis only; no live capture.
- Only attack types present in CICIoT2023 are known; novel attacks may be missed or mislabelled.
- Random splits can overstate real-world accuracy (near-duplicate flows on both sides).
- Quick Mode trains on a subset; KNN uses a capped sample and is slow on big files.
- SHAP/occlusion explain model behaviour, not causes.
- Severity rules are heuristic and editable.

## 17. Future improvements

Time-/device-grouped cross-validation, hyper-parameter search, more algorithms, live flow-feature extraction from PCAP/NetFlow, drift monitoring.

## 18. Course project requirements (AI Lab, Fall 2026)

| Requirement in the project brief                                                | Where it is in this project                                                                                                                                                                                                                                                                                |
| ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Problem and dataset (classification or regression; credible source)          | Multiclass **classification** of IoT network flows; CICIoT2023 (CIC, UNB). Sections 1-3 above, About page, `config/settings.py` (`DATASET_NAME`, `DATASET_URL`)                                                                                                                                            |
| 2. Data preprocessing (missing values, scaling, ...)                            | `src/feature_engineering.py` (identifiers, inf to NaN, duplicates), `src/preprocessing.py` (median imputation, `StandardScaler`, label encoding, constant columns; fitted on training rows only). Dataset Explorer page shows missing/duplicate/infinite counts                                            |
| 3. At least two algorithms on the **same** train/test split                     | Random Forest, Decision Tree, KNN in `src/train_models.py`, all trained on one stratified split and evaluated on one test set. Proof saved as `split_info` in `models/metrics.json` and displayed on **Model Comparison**. KNN may use a capped sample of the _same_ training rows (disclosed on the page) |
| 4. Evaluation with appropriate metrics                                          | `src/evaluation.py`: accuracy, macro/weighted precision, recall, F1, confusion matrix, per-class report, malicious-detection and false-alarm rates, timing                                                                                                                                                 |
| 5. Results comparison with tables/graphs, discussion, which algorithm is better | **Model Comparison** page: metric and time charts, ranking and full table (CSV download), confusion matrices, and a **Discussion** tab generated from the saved results (`evaluation.comparison_discussion`)                                                                                               |
| Group details                                                                   | `COURSE_INFO` and `GROUP_MEMBERS` in `config/settings.py` (add every member and roll number); shown on the About page                                                                                                                                                                                      |

After upgrading from an older version, **re-train once** (`python -m src.train_models --mode quick`) so `metrics.json` contains `split_info`; everything else works with old results.

## 19. Licence and attribution

Original application code © **Ibtehaj Ali Mirza** — add a `LICENSE` file of your choice (e.g. MIT) before publishing. **CICIoT2023** belongs to the Canadian Institute for Cybersecurity / University of New Brunswick; third-party libraries remain under their own licences. See `project_metadata.json`.

---

_IoT Sentinel | Developed by Ibtehaj Ali Mirza_
