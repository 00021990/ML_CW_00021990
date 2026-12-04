# Chicago Crash Injury Predictor

End-to-end machine learning project for **6COSC017C Machine Learning and Data Analytics (CW1)**.
It predicts whether a traffic crash in Chicago involves at least one injury, using only information available when the crash is reported.

**Live app:** _add your Streamlit Cloud link here_

## Repository structure
```
├── crash_injury_analysis.ipynb   # main notebook: load & join, EDA, preparation, training, evaluation
├── app.py                        # Streamlit home page
├── app_utils.py                  # shared loading / pipeline helpers for the app
├── pages/                        # Streamlit pages: Data Exploration, Preprocessing, Model Training, Predict, Evaluation
├── data/
│   ├── *.csv                     # the two portal CSV exports (not in git, see "Data" below)
│   └── processed/                # crashes_model_ready.parquet, written by the notebook, used by the app
├── models/                       # final_preprocessor.joblib + final_xgb_model.json, model_meta.json, test results, predictions, importances
├── reports/figures/              # figures exported by the notebook (used in the report)
├── requirements.txt              # pinned dependencies
├── Dockerfile                    # full containerisation of the app
└── LICENSE                       # MIT
```

## Data
Two open datasets from the City of Chicago Data Portal (Terms of Use: https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html):

| Table | Link | Filter used |
|---|---|---|
| Traffic Crashes – Crashes | https://data.cityofchicago.org/Transportation/Traffic-Crashes-Crashes/85ca-t3if | `CRASH_DATE` ≥ 2025-01-01 |
| Traffic Crashes – People | https://data.cityofchicago.org/Transportation/Traffic-Crashes-People/u6pd-qa9d | none (filtered by the join) |

Export both as CSV (**Export → CSV**) and save them in `data/` as
`Traffic_Crashes_-_Crashes_20261203_since2025.csv` and `Traffic_Crashes_-_People_20261203.csv`
(the files used for the coursework were downloaded on 3 December 2026).

## Setup
Requires Python 3.12 or 3.13.

```bash
git clone <this-repo-url>
cd <repo-folder>
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the notebook
```bash
jupyter notebook crash_injury_analysis.ipynb
```
Run all cells (about 10–20 minutes on a laptop; the grid searches take most of the time). The notebook rewrites `data/processed/`, `models/` and `reports/figures/`.

## Run the app
```bash
streamlit run app.py
```
The app only needs `data/processed/` and `models/`, which are committed, so it runs without the raw data.

### With Docker
```bash
docker build -t crash-injury .
docker run -p 8501:8501 crash-injury
```
Then open http://localhost:8501.

### Deploy on Streamlit Community Cloud
1. Push this repository to GitHub (public).
2. Go to https://share.streamlit.io and sign in with GitHub, then click **Create app**.
3. Select the repository, branch `main`, main file `app.py`, and Python 3.12 under **Advanced settings**. Click **Deploy**.

## Method summary
* **Join:** People (525k rows) aggregated to crash level, then left-joined to Crashes (211k rows) on `CRASH_RECORD_ID`.
* **Leakage audit:** removed `CRASH_TYPE`, `REPORT_TYPE`, `DAMAGE`, injury counts, and EMS, hospital, airbag and ejection fields.
* **Preparation:** corrected impossible speed limits, ages and coordinates; recoded Y/blank flags; treated "UNKNOWN" levels as missing; engineered time, distance and vulnerable-user features; median/mode imputation; StandardScaler + one-hot encoding for the linear model; ordinal encoding for trees.
* **Split:** temporal. Train Jan 2025 – Jun 2026, validation Jul – Aug 2026, test Sep – Dec 2026.
* **Models:** Logistic Regression, Decision Tree, Random Forest and XGBoost, tuned with `GridSearchCV` + `PredefinedSplit` on PR-AUC, with class weighting for the imbalance (~17% injuries).
* **Evaluation:** recall, specificity, precision, F1, G-mean, ROC-AUC, PR-AUC and Brier score on the untouched test period, with the decision threshold chosen on validation.

## Licence
Code: MIT (see `LICENSE`). Data: City of Chicago Data Portal Terms of Use.
