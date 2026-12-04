# Pricing the Invisible: A Machine Learning Prototype for Algorithmic Credit Scoring Beyond Formal Collateral

## Overview
This repository hosts the empirical prototype for the independent research paper *"Pricing the Invisible: A Machine Learning Prototype for Algorithmic Credit Scoring Beyond Formal Collateral."*

The project evaluates whether non-traditional behavioral and demographic proxies can predict creditworthiness for "credit-invisible" borrowers who lack formal banking histories.

## Benchmark Results (Home Credit Dataset — 307,511 Samples)
- Model: Random Forest Classifier (`n_estimators=100`, `random_state=42`)
- Accuracy: 91.70%
- AUC-ROC: 0.6136
- Key Predictors: Temporal stability features (`DAYS_BIRTH`, DAYS_EMPLOYED`) and loan structure (`AMT_ANNUITY, `AMT_CREDIT`) emerged as the strongest predictors of repayment.

![Feature Importance](feature_importance.png)

## Repository Contents
- main.py: Schema-agnostic training, evaluation, and inference pipeline (preserves exact benchmark preprocessing on Home Credit data while supporting arbitrary unseen CSV datasets).
- sample_data.csv: A 50-row synthetic toy dataset matching the benchmark schema for quick execution testing. *(Note: The full application_train.csv dataset is hosted on Kaggle due to file size limits).*
- requirements.txt: Required Python dependencies.

## Quick Start

### 1. Install Dependencies
pip install -r requirements.txt

### 2. Run a Quick Verification Test (Uses `sample_data.csv`)
python main.py

### 3. Reproduce Exact Paper Benchmark (Requires Kaggle's `application_train.csv`)
Place application_train.csv in the root directory and run:
python main.py --data application_train.csv

### 4. Test on Any Unseen CSV Dataset
python main.py --data your_dataset.csv --target your_target_column

*(Optional)* Score an unlabeled test file and export predictions.csv:
python main.py --data application_train.csv --predict unseen_test.csv

## Citation

If you reference this code or research paper, please cite:

@misc{rahan2026creditinvisibility,
  author = {Rahan, Md. Rakibul Islam},
  title = {Pricing the Invisible: A Machine Learning Prototype for Algorithmic Credit Scoring Beyond Formal Collateral},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/MdRahan/Credit-Invisibility-Analysis.git}
}

## License

This project is licensed under the MIT License - see the LICENSE file for details.
