# The Architecture of Credit Invisibility: Alternative Credit Scoring Model

## Project Overview
This repository contains the technical implementation of the research paper "The Architecture of Credit Invisibility." The goal of this project is to demonstrate how "alternative data"—such as mobile financial service (MFS) patterns and demographic stability—can be used to predict the creditworthiness of "invisible" borrowers who lack formal banking documentation.

## Methodology
The model utilizes a Random Forest Classifier to analyze a dataset of 307,511 samples. By synthesizing non-traditional features (Alternative Data), the model seeks to identify patterns of repayment that traditional collateral-based systems ignore.

### Technical Stack:
- Language: Python 3.x
- Libraries: Pandas (Data Manipulation), Scikit-Learn (Machine Learning), Matplotlib/Seaborn (Data Visualization)
- Model: Random Forest Classifier
- Metric: AUC-ROC and Accuracy Score

## Results
- Accuracy: 91.70%
- AUC-ROC: 0.6136
- Key Findings: The model identified 'Days since birth' and 'Days of employment' as the most significant predictors of repayment, validating the hypothesis that stability is a reliable proxy for trust.

## How to Run
1. Clone this repository.
2. Upload the application_train.csv dataset to the root directory.
3. Run the main.py script.

### 🚀 Quick Start Guide
To verify the model's functionality without downloading the full 300k-row dataset:
1. Download the sample_data.csv provided in this repository.
2. In the main.py script, change the data loading line to: 
   df = pd.read_csv('sample_data.csv')
3. Run the script to see the model generate predictions and the Feature Importance grapresult.
4. Make sure to change the file name in the code and match it with the actual file name you want to test(i.e. sample_data.csv) to get the result

   
