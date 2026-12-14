# Pricing the Invisible: A Machine Learning Prototype for Algorithmic Credit Scoring Beyond Formal Collateral

## Overview
This repository hosts the empirical prototypes for the independent research paper *"Pricing the Invisible: A Machine Learning Prototype for Algorithmic Credit Scoring Beyond Formal Collateral"* and its methodological addendum addressing severe class imbalance (`91.92%` non-default vs. `8.08%` default).

Both implementations are preserved in this repository for full reproducibility:
- **`paper2_baseline_rf.py`**: Original standalone Random Forest baseline from Paper 2 (`91.70%` accuracy, `0.6136` ROC-AUC).
- **`main.py`**: Upgraded, leakage-free benchmark pipeline comparing Baseline RF, RF + SMOTE, Cost-Sensitive XGBoost (`scale_pos_weight`), and XGBoost + SMOTE on identical `80/20` splits (`n_train = 246,008`, `n_test = 61,503`), plus full support for `sample_data.csv` and arbitrary unseen CSV datasets.

---

## Benchmark Results (Home Credit Dataset — 307,511 Samples)

| Model | Accuracy | ROC-AUC | PR-AUC | Default Precision | Default Recall | Default F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RF (Paper 2 Baseline)** | 0.9170 | 0.6136 | 0.1147 | 0.1244 | 0.0053 | 0.0101 |
| **RF + SMOTE** | 0.9195 | 0.6038 | 0.1193 | 0.6000 | 0.0006 | 0.0012 |
| **XGBoost (Weighted)** | 0.6513 | **0.6684** | **0.1576** | 0.1308 | **0.5904** | **0.2142** |
| **XGBoost + SMOTE** | 0.9156 | 0.6188 | 0.1247 | 0.2340 | 0.0214 | 0.0392 |

### Key Empirical Findings
1. **The Accuracy Paradox:** The Paper 2 Random Forest achieved `91.70%` accuracy by predicting the majority class almost exclusively, catching just `0.53%` of actual defaults (`F1 = 0.0101`).
2. **Cost-Sensitive Learning Outperforms SMOTE:** Standard SMOTE degraded Random Forest ROC-AUC (`0.6038`) and yielded `2.14%` recall under XGBoost due to noisy interpolation across sparse one-hot categorical encodings. Directly penalizing minority errors via **Cost-Sensitive XGBoost** lifted ROC-AUC to **`0.6684`**, PR-AUC by **37.4%** (`0.1576`), and default recall over **110×** to **`59.04%`** (`F1 = 0.2142`).
3. **Feature-Importance Contrast:** While baseline Random Forest favored continuous variables (`DAYS_BIRTH`, `DAYS_EMPLOYED`), Cost-Sensitive XGBoost surfaced structural socioeconomic predictors (`NAME_EDUCATION_TYPE_Higher education`, `NAME_INCOME_TYPE_Pensioner`, `NAME_INCOME_TYPE_Working`) alongside loan goods value and temporal stability.

### ROC & Precision-Recall Comparison
![ROC and PR Curve Comparison](roc_pr_comparison.png)

### Feature Importance: Cost-Sensitive XGBoost (Addendum) vs. Baseline Random Forest (Paper 2)
![XGBoost Feature Importance](feature_importance.png)
![Baseline RF Feature Importance](feature_importance_rf_baseline.png)

---

## Repository Contents
- `main.py`: Updated 4-model benchmark (`RF`, `RF+SMOTE`, `XGBoost Weighted`, `XGBoost+SMOTE`) and schema-agnostic CLI/inference pipeline.
- `paper2_baseline_rf.py`: Preserved standalone Paper 2 Random Forest implementation.
- `model_comparison.csv`: Full numerical output summary from the 307,511-sample run.
- `sample_data.csv`: 50-row toy dataset matching the benchmark schema for instant testing. *(The full `application_train.csv` dataset is hosted on Kaggle due to file size limits).*
- `requirements.txt`: Required Python dependencies.

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run a Quick Verification Test (Uses `sample_data.csv`)
```bash
python main.py
```

### 3. Reproduce Full 4-Model Benchmark (Requires Kaggle's `application_train.csv`)
```bash
python main.py --data application_train.csv
```

### 4. Reproduce Original Paper 2 Baseline Only
```bash
python paper2_baseline_rf.py --data application_train.csv
```

### 5. Test on Any Unseen CSV Dataset (or Score Unlabeled Data)
```bash
python main.py --data your_dataset.csv --target your_target_column
python main.py --data application_train.csv --predict unseen_test.csv
```
