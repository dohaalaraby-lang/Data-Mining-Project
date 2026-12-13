# 🎓 Student Academic Performance & Risk Analysis

**Data Mining (AIE323) – Final Project, Project 3** · Dataset: UCI *Student Performance* (Cortez & Silva, 2008)

An end-to-end data-mining application that explores student data, predicts a **risk category** (At Risk / Moderate / Good)
and the **final grade**, discovers **behaviour groups** with clustering, and serves everything through an interactive Streamlit web app.

> ⚠️ **Risk estimates are statistical indications, not definitive judgments.** They are learned from two Portuguese schools (2005-06)
> and must never be used alone to label, grade or make decisions about a student.

**Live app:** https://data-mining-project-x87twrf4wurd8eu2nbqqjb.streamlit.app/  
**GitHub repository:** https://github.com/dohaalaraby-lang/Data-Mining-Project

**Team**

| Name | ID | GitHub |
|---|---|---|
| Shaimaa Kotit | 24100570 | [Shaimaakotit-29](https://github.com/Shaimaakotit-29) |
| Doha Elaraby | 24100571 | [dohaalaraby-lang](https://github.com/dohaalaraby-lang) |
| Rohima Ahmed | 24100546 | [rohimaahmed101-sys](https://github.com/rohimaahmed101-sys) |
| Jasmine Beshir | 24100515 | [jasminebeshir3-pixel](https://github.com/jasminebeshir3-pixel) |
| Sarah Ahmed | 24100558 | [sarahmoukhtar3-a11y](https://github.com/sarahmoukhtar3-a11y) |
| Lara Hatem | 24100605 | [laraalkilany9-hub](https://github.com/laraalkilany9-hub) |

---

## 1. Headline results (hold-out, 208 enrolments never used for training/tuning)

| Scenario | Inputs | Best classifier (chosen by CV) | Macro-F1 (baseline 0.22) | At-Risk recall | Best regressor | RMSE (baseline 3.46) |
|---|---|---|---|---|---|---|
| **A – early warning** | background + behaviour | SVM (RBF) | **0.59** [0.53, 0.66] | 0.65 | Random Forest | 2.93 (R² 0.28) |
| **B – mid-term** | A + grades G1, G2 | Random Forest | **0.89** [0.84, 0.93] | 0.93 | Random Forest | 1.45 (R² 0.82) |

Risk classes (from final grade G3, 0-20 scale): **At Risk** ≤ 9 (fail) · **Moderate** 10-13 · **Good** ≥ 14.
Clustering (K-Means, k = 4, grades excluded) finds four behaviour groups whose At-Risk rate ranges from **14 %** (Focused & stable) to **31 %** (Social & high-alcohol).

## 2. Repository layout

```
├── streamlit_app.py            # the web app (entry point for Streamlit Cloud)
├── requirements.txt
├── demo/demo.mp4               # recorded demonstration
├── data/                       # student-mat.csv, student-por.csv, student.txt (UCI)
├── src/
│   ├── common.py               # loading, validation, feature engineering (shared by notebook + app)
│   ├── modeling.py             # model zoo, hyper-parameter grids, metrics
│   ├── assistant.py · whatif.py · inference.py   # bonus features + shared inference
│   ├── train.py                # trains / tunes / evaluates everything, writes models/
│   └── clusters.py             # naming of K-Means groups
├── models/                     # *.joblib (deployed pipelines), metrics.json, results/*.csv
├── tests/test_bonus.py         # verification of the bonus features
├── bonus/                      # bonus_results.md, whatif_scenarios.csv
├── notebooks/student_performance_analysis.ipynb   # complete executed workflow (EDA → insights → future work)
├── figures/                    # all report/EDA figures (PNG)
├── report/Student_Risk_Report.pdf
├── presentation/               # slide deck (.pptx)
└── run_app.bat                 # one-click local start on Windows
```

## 3. Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py                         # opens http://localhost:8501
```

On Windows you can also double-click `run_app.bat`, which creates the virtual environment, installs the requirements and starts the app.

*Re-train everything (≈ 8 min on one CPU; optional – trained models are already in `models/`):*
```bash
python src/train.py
```
*Open the notebook:* `jupyter notebook notebooks/student_performance_analysis.ipynb`
(set `RERUN = True` in section 7 to recompute all tuning live).

If a model file is missing or was saved with an incompatible scikit-learn version, the app **automatically re-trains** with the same code on first start (~2 min).

## 4. Live deployment

The app is deployed on Streamlit Community Cloud and can be opened without installing anything:

**https://data-mining-project-x87twrf4wurd8eu2nbqqjb.streamlit.app/**

The source code is in this repository (https://github.com/dohaalaraby-lang/Data-Mining-Project); the deployment reads `streamlit_app.py` from the `main` branch, so changes pushed to `main` are picked up automatically.
The first load can take a minute if the app was asleep.

## 5. What the app does (meets the deployment standards)

| Page | Real model/analysis used | Interaction |
|---|---|---|
| 🔀 What-if simulator *(bonus)* | same pipelines, original vs modified student | sliders/selectors/quick scenarios; metric deltas, grouped probability bars, one-input sensitivity sweep; causation warning |
| 🤖 Data-mining assistant *(bonus)* | live pandas analyses, saved results, trained models | chat + example questions; grounded answers with tables; refuses unsupported questions; optional Claude rewording |
| 🔮 Predict a student | `clf_A/B.joblib` (risk), `reg_A/B.joblib` (grade), `cluster.joblib` | form with all 30 attributes (+ optional G1/G2); probabilities chart; per-feature explanation (occlusion); supportive-action hints |
| 📂 Batch CSV scoring | same pipelines | upload CSV (`,` or `;`), schema + value validation with readable errors, risk chart, sortable table, download scored file, template download |
| 👥 Student groups | K-Means + PCA | interactive scatter, group profile table & heat-map, group interpretation |
| 📊 Data explorer | dataset | filters, distributions, factor-vs-grade box plots, correlation matrix (Plotly) |
| 🧪 Model performance | result tables from training | model comparison, confusion matrix, permutation importance, feature-selection study |
| ℹ️ About & limitations | – | grade thresholds, method, limitations, disclaimer |

Inference uses exactly the same `engineer()` function and fitted sklearn `Pipeline`s (scaler/one-hot inside) as training → no train/serve skew.
Inputs are range- and category-validated (`validate_input`); errors are shown, never crash the app.

## 5b. Bonus tasks (assistant + what-if)

* **Assistant** (`src/assistant.py`, page 🤖): answers only from project evidence - dataset statistics, mined patterns, model metrics, permutation importance, clusters and live predictions
  (e.g. *"Predict a student with failures=2, studytime=1, higher=no"*). Unsupported questions are refused. Optional: add `ANTHROPIC_API_KEY` to Streamlit secrets
  (`.streamlit/secrets.toml` locally or *Settings → Secrets* on Streamlit Cloud) to let Claude rephrase the computed evidence; the app works fully without it.
* **What-if** (`src/whatif.py`, page 🔀): `simulate()` runs the real pipelines on the original and modified student; `sweep()` varies one input.
* **Testing:** `python tests/test_bonus.py` verifies 7 assistant questions and 4 what-if scenarios against independent computations (21 checks) and writes `bonus/bonus_results.md` and `bonus/whatif_scenarios.csv`.

## 6. Where each requirement is covered

| Brief requirement | Location |
|---|---|
| Dataset understanding | Notebook §1 · Report §1 |
| ≥ 10 EDA visualisations with interpretation | Notebook §3-4 (14 figures: `figures/01…15`) · Report §3 |
| Missing values, duplicates, outliers, encoding, scaling, leakage | Notebook §2, §6 · `src/common.py` |
| Grade categories + threshold justification | Notebook §3 |
| Feature engineering + selection/reduction comparison | Notebook §5, §10 |
| ≥ 3 classifiers + baseline, tuning, metrics | Notebook §7 (6 models incl. baseline) · `src/modeling.py`, `src/train.py` |
| Regression baseline/model | Notebook §8 |
| Clustering of behaviour groups | Notebook §9 (K-Means + Ward, 4 internal indices, stability) |
| Errors / limitations / important factors | Notebook §7, §11 |
| ≥ 5 insights | Notebook §12 · Report §7 |
| Limitations & future work (≥ 3 + ≥ 3, with plan/metric/priority) | Notebook §13 · Report §8 |
| **Bonus 1** assistant · **Bonus 2** what-if · tests | `src/assistant.py`, `src/whatif.py`, `tests/test_bonus.py`, `bonus/bonus_results.md` · Report §9 |
| Deployment with real models, validation, explanations, disclaimer | `streamlit_app.py` |

## 7. Reproducibility & leakage control

* Fixed seeds (`RANDOM_STATE = 42`); group-aware stratified split (the 382 students present in both course files never straddle train/test).
* All tuning inside training folds (`StratifiedGroupKFold`), model selection by CV only; the hold-out is used once for reporting.
* Scalers and encoders live inside `Pipeline`s; engineered features are deterministic row-wise (no learned statistics).
* Grades G1/G2 are only used in the explicitly labelled mid-term scenario B.

## 8. Data citation

P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance.* In A. Brito and J. Teixeira (Eds.), Proceedings of 5th Future Business Technology Conference (FUBUTEC 2008), pp. 5-12, Porto, Portugal, April 2008. Dataset: <https://archive.ics.uci.edu/dataset/320/student+performance>
