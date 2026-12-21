# Group 17 · Student Dropout Early-Warning App

**Live app:** https://group17-student-dropout.streamlit.app

Streamlit app for the MSc ML Week 4 deliverable. It loads the Week 3 best model
(tuned Gradient Boosting inside the Week 2 pipeline), takes one student's data,
predicts Dropout / Enrolled / Graduate and explains the dropout probability with
a SHAP waterfall plot.

| File | Purpose |
|---|---|
| `app.py` | Streamlit app (input form → prediction → SHAP waterfall + plain-language summary) |
| `pipeline_utils.py` | Week 2 pipeline (feature engineering, preprocessing, SelectKBest k=25) |
| `train_model.py` | Re-runs the Week 3 Gradient Boosting search and saves `model.joblib` |
| `model.joblib` | Saved pipeline + SHAP background + demo students (CV macro-F1 0.7164, test 0.7066) |
| `data.csv` | UCI dataset 697 (*Predict Students' Dropout and Academic Success*, CC BY 4.0) |

## Notebooks

| Notebook | Content |
|---|---|
| `Group17_Week2_FeatureEngineering.ipynb` | Week 2: variance & correlation analysis, feature engineering, feature selection (SelectKBest k=25), PCA / t-SNE, final sklearn pipeline |
| `Group17_Week3_Modelling.ipynb` | Week 3: Logistic Regression baseline, tuned Random Forest, Gradient Boosting, XGBoost with early stopping; model comparison, confusion matrix, SHAP |

To reproduce: `pip install -r requirements.txt xgboost shap`, open the Week 3 notebook and run all cells (`data.csv` must be in the same folder).

## Run locally

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python train_model.py        # only if model.joblib must be rebuilt (~1–3 min)
.venv/bin/streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a **public** GitHub repository and push the contents of this folder
   (`app.py`, `pipeline_utils.py`, `model.joblib`, `requirements.txt`; `data.csv` and
   `train_model.py` are optional but useful for reproducibility). `.venv/` is ignored.
2. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app →
   Deploy a public app from GitHub**.
3. Repository: your repo, Branch: `main`, Main file path: `app.py`.
4. **Advanced settings → Python version: 3.12 or 3.13.**
5. Deploy. The URL looks like `https://<name>.streamlit.app`; you can set a custom
   subdomain in the deploy form (e.g. `group17-dropout`).
6. Open the URL from a phone on mobile data (another device + another network),
   as required by the checklist, then submit it on the course platform.

`requirements.txt` pins `scikit-learn==1.9.1`: the saved pipeline must be loaded
with the same scikit-learn version it was trained with.

## Demo script for the presentation

Use the sidebar **Demo students** menu:

1. **High-risk student** → P(Dropout) ≈ 0.99. SHAP: passed 0 of 6 units in the
   2nd semester (+0.20) and tuition fees not paid (+0.16) drive the risk.
2. **Successful-looking student who dropped out** → P(Dropout) ≈ 0.03, a model
   error. Every academic/financial signal looks good, so the reason for leaving is
   outside the data (links to Error Analysis).
3. Live edit: take student 1, set *Tuition fees up to date = Yes* and raise
   2nd-semester approved units, and show the risk falling.

Backup for the demo: record a short screen video of these three steps in case
the live app fails.
