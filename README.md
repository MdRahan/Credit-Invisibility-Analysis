# Pricing the Invisible: A Machine Learning Prototype for Algorithmic Credit Scoring Beyond Formal Collateral

## Overview
This repository hosts the empirical prototype for the independent research paper *"Pricing the Invisible: A Machine Learning Prototype for Algorithmic Credit Scoring Beyond Formal Collateral."* 

The project evaluates whether non-traditional behavioral and demographic proxies can predict creditworthiness for "credit-invisible" borrowers who lack formal banking histories.

## Benchmark Results (Home Credit Dataset — 307,511 Samples)
- Model: Random Forest Classifier (`n_estimators=100`, `random_state=42`)
- Accuracy: 91.70%
- AUC-ROC: 0.6136
- Key Predictors: Temporal stability features (`DAYS_BIRTH`, DAYS_EMPLOYED`) and loan structure (`AMT_ANNUITY, `AMT_CREDIT`) emerged as the strongest predictors of repayment.

!Feature Importance

## Repository Contents
- main.py: Schema-agnostic training, evaluation, and inference pipeline (preserves exact benchmark preprocessing on Home Credit data while supporting arbitrary unseen CSV datasets).
- sample_data.csv: A 50-row synthetic toy dataset matching the benchmark schema for quick execution testing. *(Note: The full application_train.csv dataset is hosted on Kaggle due to file size limits).*
- requirements.txt: Required Python dependencies.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
