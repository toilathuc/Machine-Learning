# MALLORN Astronomical Classification

Binary classification pipeline for the MALLORN astronomical challenge. The project converts raw light-curve style data into tabular features and trains multiple models (LightGBM, ensembles, CatBoost) with cross-validation and threshold optimization.

## Highlights

- End-to-end workflow: **EDA → feature generation → training → submission**
- Uses **cross-validation** and **PR-curve threshold selection** to optimize F1-score
- Includes multiple training strategies: baseline LightGBM, 3-model ensemble, refined ensemble, CatBoost (best)

## Repository Structure

Key files and folders:

- `data/`
  - `parquets/`
    - `train_features.parquet` – precomputed training features (must include `target`)
    - `test_features.parquet` – precomputed test features
- Notebooks (main workflow)
  - `discover_data.ipynb` – data exploration (EDA)
  - `process_data.ipynb` – build `train_features.parquet` / `test_features.parquet` from raw data
  - `train_lightgbm.ipynb` – LightGBM training using the precomputed parquet features
  - `ensemble.ipynb` – ensemble v1 (LightGBM + XGBoost + CatBoost)
  - `final_ensemble.ipynb` – refined ensemble (optional LightGBM gain-based feature pruning)
  - `train_catboost.ipynb` – CatBoost-only CV pipeline (best F1 in our experiments)
  - `train_catboost_v2.ipynb` – CatBoost v2 with random hyperparameter search
- `requirements.txt` – Python dependencies
- `report.md` – detailed project report (methodology + experiments + conclusions)

## Environment Setup

### 1) Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

If your environment does not have a parquet engine, install one:

```powershell
pip install pyarrow
```

## How to Run (Recommended Order)

### Step 1 — Exploratory Data Analysis (EDA)

Open and run:

- `discover_data.ipynb`

Goal:

- Understand label distribution (`target` imbalance), data quality, and examples of light-curve behavior.

### Step 2 — Build training/test features

Open and run:

- `process_data.ipynb`

Output:

- `data/parquets/train_features.parquet`
- `data/parquets/test_features.parquet`

After this step, all model notebooks train **directly from these parquet files** and do not rebuild features.

### Step 3 — Train models and generate submissions

You can run any training notebook after Step 2, for example:

1) Baseline:
- `train_lightgbm.ipynb`

2) Ensemble approaches:
- `ensemble.ipynb`
- `final_ensemble.ipynb`

3) Best-performing approach (in our experiments):
- `train_catboost.ipynb`

4) Additional tuning attempt:
- `train_catboost_v2.ipynb`

Each notebook typically:

- Trains using **StratifiedKFold cross-validation**
- Finds a **best decision threshold** using PR-curve (maximize F1)
- Writes one or multiple submission files (`*.csv`)

## Why Multiple Submission Files?

Some notebooks generate multiple submissions around the best threshold (e.g. `*_thr1_0.219.csv`, `*_thr2_0.229.csv`, ...). This is intentional:

- The best threshold on CV is not always the best threshold on the hidden test set.
- A small sweep helps pick a more robust decision threshold for final submission.

## Training Approaches (Summary)

### 1) LightGBM baseline

- Fast strong baseline for tabular features.
- Uses class imbalance handling (`scale_pos_weight`), early stopping, and CV.

Notebook: `train_lightgbm.ipynb`

### 2) 3-model ensemble

- Average probabilities from LightGBM + XGBoost + CatBoost.
- Improves stability and often increases F1 compared to a single model.

Notebooks:

- `ensemble.ipynb` (v1)
- `final_ensemble.ipynb` (v2 with optional pruning)

### 3) CatBoost-only (best)

- CatBoost often performs very well on engineered tabular features.
- Uses CV + PR-threshold optimization; optionally adds lightweight interaction features.

Notebook: `train_catboost.ipynb`

### 4) CatBoost v2 (random search)

- Adds a lightweight random hyperparameter search (budget-controlled).
- Useful when you have time to explore parameter space, but may require larger budgets to outperform a strong manual baseline.

Notebook: `train_catboost_v2.ipynb`

## Outputs

You will see generated submission files in the project root, for example:

- `submission_lgbm_thr*.csv`
- `ensemble_thr*.csv`
- `final_ensemble_thr*.csv`
- `submission_catboost_f1_*.csv`
- `submission_catboost_v2_f1_*.csv`

The exact filenames depend on each notebook’s configuration.

## Report

For a detailed write-up (EDA → processing → model iterations → results and rationale), see:

- `report.md`

## Notes / Troubleshooting

- If `lightgbm` fails to install on Windows, ensure you are using a compatible Python version and have a working compiler toolchain (or use prebuilt wheels via pip).
- Parquet read errors usually mean `pyarrow` is missing: `pip install pyarrow`.
- If you modify feature generation, regenerate both parquet files to keep train/test schemas aligned.

