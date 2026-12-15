# Pricing the Invisible: A Machine Learning Prototype for Algorithmic Credit Scoring Beyond Formal Collateral

## Overview
This repository hosts the empirical prototypes for *"Pricing the Invisible: A Machine Learning Prototype for Algorithmic Credit Scoring Beyond Formal Collateral"* and its leak-free methodological addendum addressing severe class imbalance (`91.92%` non-default vs. `8.08%` default).

Both versions are preserved for full reproducibility:
- **`paper2_baseline_rf.py`**: Original standalone Paper 2 Random Forest implementation (`91.70%` accuracy, `0.6136` ROC-AUC).
- **`main.py`**: Leak-free v4 benchmark pipeline featuring post-split training-only imputation and encoding, stratified `60/20/20` splitting (`n_train = 184,506`, `n_val = 61,502`, `n_test = 61,503`), mixed-type `SMOTENC` resampling, matched Random Forest hyperparameters (`max_depth=16`, `min_samples_leaf=5`), and validation-set threshold optimization—plus full support for `sample_data.csv` and arbitrary unseen CSV datasets.

---

## Leak-Free Benchmark Results (Home Credit Dataset — 307,511 Samples)
Evaluated on the untouched test split (`n = 61,503`; 9 non-bureau proxy features excluding formal credit scores `EXT_SOURCE_*`, sourced from Kaggle's [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) competition):

| Model | Val Threshold | Accuracy | ROC-AUC | PR-AUC | Brier | Default Precision | Default Recall | Default F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RF (Controlled Baseline)** | 0.109 | **0.7735** | 0.6547 | 0.1483 | **0.0722** | 0.1510 | 0.3905 | 0.2178 |
| **RF + SMOTENC** | 0.549 | 0.7505 | 0.6359 | 0.1420 | 0.2065 | 0.1388 | 0.4018 | 0.2064 |
| **XGBoost (Weighted)** | 0.564 | 0.7613 | **0.6687** | **0.1607** | 0.2198 | **0.1542** | **0.4363** | **0.2279** |
| **XGBoost + SMOTENC** | 0.569 | 0.7679 | 0.6434 | 0.1475 | 0.2064 | 0.1462 | 0.3873 | 0.2123 |

### Key Empirical Findings
1. **Regularization & Validation Threshold Tuning Matter:** Matching RF capacity (`max_depth=16`, `min_samples_leaf=5`) and tuning the cutoff on validation data (`t = 0.109`) lifted baseline RF from `0.6136` to `0.6547` ROC-AUC (`39.05%` recall, `0.2178` F1) while maintaining the lowest calibration error (`Brier = 0.0722`).
2. **Cost-Sensitive XGBoost Outperformed `SMOTENC`:** Even using mixed-type `SMOTENC` prior to one-hot encoding, resampling degraded ROC-AUC, PR-AUC, and F1 for both RF and XGBoost while degrading probability calibration (`Brier` ~ `0.2065`). Cost-sensitive XGBoost (`scale_pos_weight = 11.39`) achieved the top **ROC-AUC (`0.6687`)**, **PR-AUC (`0.1607`)**, and **Default F1 (`0.2279`)**.
3. **Ranking vs. Calibration Trade-Off:** Cost-sensitive weighting improved discrimination at the expense of probability calibration (`Brier = 0.2198` vs. RF's `0.0722`), motivating post-hoc calibration alongside SHAP stability and fairness audits in follow-up work.

### ROC & Precision-Recall Comparison
![ROC and PR Curve Comparison](roc_pr_comparison.png)

### Feature Importance: Cost-Sensitive XGBoost (v4) vs. Baseline Random Forest (Paper 2)
![XGBoost Feature Importance](feature_importance.png)
![Baseline RF Feature Importance](feature_importance_rf_baseline.png)

---

## Repository Contents
- `main.py`: Leak-free v4 benchmark (`RF`, `RF+SMOTENC`, `XGBoost Weighted`, `XGBoost+SMOTENC`) and schema-agnostic CLI/inference pipeline.
- `paper2_baseline_rf.py`: Preserved standalone Paper 2 Random Forest implementation.
- `model_comparison.csv`: Exact numerical metrics from the 307,511-sample leak-free run.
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

### 3. Reproduce Full Leak-Free Benchmark (Requires Kaggle's `application_train.csv`)
Place `application_train.csv` in the root directory and run:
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


## License

This Project is licensed under the MIT License. Check the Licence file for more info.
