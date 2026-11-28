import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

# 1. LOAD DATA
try:
    df = pd.read_csv('application_train.csv')
    print("--- DATASET LOADED SUCCESSFULLY ---")
except FileNotFoundError:
    print("ERROR: Please upload 'application_train.csv' to the folder on the left!")
    raise

# 2. FEATURE SELECTION
potential_features = [
    'AMT_CREDIT', 'AMT_ANNUITY', 'DAYS_BIRTH', 'DAYS_EMPLOYED', 
    'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'CNT_CHILDS', 'AMT_GOODS_PRICE', 
    'AMT_AGE_CLIENT', 'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE'
]
existing_features = [feat for feat in potential_features if feat in df.columns]

# 3. CLEANING
df = df.fillna(df.median(numeric_only=True))
df = df.fillna('Unknown')
df_final = pd.get_dummies(df[existing_features + ['TARGET']], drop_first=True)
X = df_final.drop('TARGET', axis=1)
y = df_final['TARGET']

# 4. TRAINING
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 5. EVALUATION
predictions = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, probs)
acc = accuracy_score(y_test, predictions)

print("\n--- FINAL MODEL PERFORMANCE ---")
print(f"Accuracy Score: {acc:.4f}")
print(f"AUC-ROC Score: {auc:.4f}") 
print("\nClassification Report:\n", classification_report(y_test, predictions))

# 6. VISUALIZATION
importances = model.feature_importances_
feat_names = X.columns
feature_importance_df = pd.DataFrame({'Feature': feat_names, 'Importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df.head(10))
plt.title('Key Drivers of Creditworthiness (Alternative Data)')
plt.savefig('feature_importance.png')
plt.show()
