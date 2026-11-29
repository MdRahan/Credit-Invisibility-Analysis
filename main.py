"""Alternative-data credit scoring prototype with schema-agnostic fallback."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

BENCHMARK_FEATURES: list[str] = [
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "CNT_CHILDS",
    "AMT_GOODS_PRICE",
    "AMT_AGE_CLIENT",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
]

COMMON_TARGET_NAMES: list[str] = [
    "target",
    "default",
    "is_default",
    "seriousdlqin2yrs",
    "default.payment.next.month",
    "loan_status",
    "credit_risk",
    "risk",
    "label",
    "class",
    "y",
]


@dataclass
class PreprocessingArtifacts:
    """Stores fitted schema details so unseen inference data matches training."""

    raw_features: list[str]
    encoded_columns: list[str]
    numeric_medians: dict[str, float]
    categorical_top_values: dict[str, set[str]]
    target_encoder: LabelEncoder | None


def resolve_dataset_path(cli_path: str | None) -> Path:
    """Resolve the input CSV path from CLI arguments or working directory."""
    if cli_path:
        path = Path(cli_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: '{path}'")
        return path

    for default_name in ("application_train.csv", "sample_data.csv"):
        candidate = Path(default_name)
        if candidate.is_file():
            return candidate

    ignored = {"predictions.csv"}
    csv_files = [p for p in sorted(Path(".").glob("*.csv")) if p.name.lower() not in ignored]
    if csv_files:
        return csv_files[0]

    raise FileNotFoundError(
        "No CSV dataset found. Upload 'application_train.csv', 'sample_data.csv', "
        "or pass a file path via '--data your_file.csv'."
    )


def detect_target_column(df: pd.DataFrame, requested_target: str | None) -> str:
    """Identify the target column explicitly or by common naming conventions."""
    lower_map = {str(col).strip().lower(): col for col in df.columns}

    if requested_target:
        if requested_target in df.columns:
            return requested_target
        key = requested_target.strip().lower()
        if key in lower_map:
            return lower_map[key]
        raise ValueError(f"Target column '{requested_target}' not found in dataset.")

    if "TARGET" in df.columns:
        return "TARGET"

    for candidate in COMMON_TARGET_NAMES:
        if candidate in lower_map:
            return lower_map[candidate]

    for col in reversed(list(df.columns)):
        col_lower = str(col).strip().lower()
        if col_lower in {"id", "index", "sk_id_curr", "unnamed: 0"}:
            continue
        nunique = df[col].dropna().nunique()
        if 2 <= nunique <= 10:
            return col

    raise ValueError(
        "Could not auto-detect a target column. Specify it with '--target COLUMN_NAME'."
    )


def is_benchmark_schema(df: pd.DataFrame, target_col: str) -> bool:
    """Check whether the dataset follows the Home Credit / sample benchmark schema."""
    if target_col != "TARGET":
        return False
    matched = sum(1 for col in BENCHMARK_FEATURES if col in df.columns)
    return matched >= 2


def prepare_benchmark_data(
    df: pd.DataFrame, target_col: str
) -> tuple[pd.DataFrame, pd.Series, PreprocessingArtifacts]:
    """Run the exact preprocessing used for the Home Credit benchmark results."""
    existing_features = [feat for feat in BENCHMARK_FEATURES if feat in df.columns]
    print(f"Mode: Benchmark Schema | Features ({len(existing_features)}): {existing_features}")

    work_df = df[existing_features + [target_col]].dropna(subset=[target_col]).copy()
    medians = work_df.median(numeric_only=True).fillna(0.0).to_dict()
    work_df = work_df.fillna(medians)
    work_df = work_df.fillna("Unknown")

    target_encoder: LabelEncoder | None = None
    if not pd.api.types.is_numeric_dtype(work_df[target_col]):
        target_encoder = LabelEncoder()
        y_encoded = pd.Series(
            target_encoder.fit_transform(work_df[target_col].astype(str)),
            index=work_df.index,
            name=target_col,
        )
        X = pd.get_dummies(work_df[existing_features], drop_first=True)
        y = y_encoded
    else:
        df_final = pd.get_dummies(work_df, drop_first=True)
        X = df_final.drop(columns=[target_col])
        y = df_final[target_col]

    artifacts = PreprocessingArtifacts(
        raw_features=existing_features,
        encoded_columns=list(X.columns),
        numeric_medians={k: float(v) for k, v in medians.items() if k != target_col},
        categorical_top_values={},
        target_encoder=target_encoder,
    )
    return X, y, artifacts


def prepare_unseen_data(
    df: pd.DataFrame, target_col: str, max_categories: int = 30
) -> tuple[pd.DataFrame, pd.Series, PreprocessingArtifacts]:
    """Clean and encode an arbitrary tabular dataset safely."""
    work_df = df.dropna(subset=[target_col]).copy()
    raw_y = work_df[target_col]
    X_raw = work_df.drop(columns=[target_col])

    # Drop empty, constant, or ID-like columns that harm generalization or explode memory.
    usable_cols: list[str] = []
    n_rows = len(X_raw)
    for col in X_raw.columns:
        col_lower = str(col).strip().lower()
        if col_lower in {"id", "index", "unnamed: 0"} or col_lower.endswith("_id"):
            continue
        series = X_raw[col].replace([np.inf, -np.inf], np.nan)
        nunique = series.dropna().nunique()
        if nunique <= 1:
            continue
        if not pd.api.types.is_numeric_dtype(series) and n_rows > 50 and nunique > 0.9 * n_rows:
            continue
        usable_cols.append(col)

    if not usable_cols:
        raise ValueError("No usable feature columns remained after filtering ID/constant columns.")

    X_raw = X_raw[usable_cols].replace([np.inf, -np.inf], np.nan).copy()
    print(f"Mode: Unseen/Generic Schema | Target: '{target_col}' | Features: {len(usable_cols)}")

    numeric_medians: dict[str, float] = {}
    categorical_top_values: dict[str, set[str]] = {}

    for col in usable_cols:
        if pd.api.types.is_numeric_dtype(X_raw[col]):
            median_val = float(X_raw[col].median())
            if np.isnan(median_val):
                median_val = 0.0
            numeric_medians[col] = median_val
            X_raw[col] = X_raw[col].fillna(median_val)
        else:
            X_raw[col] = X_raw[col].fillna("Unknown").astype(str)
            if X_raw[col].nunique() > max_categories:
                top_vals = set(X_raw[col].value_counts().nlargest(max_categories - 1).index)
                categorical_top_values[col] = top_vals
                X_raw[col] = X_raw[col].where(X_raw[col].isin(top_vals), "Other")

    X = pd.get_dummies(X_raw, drop_first=True)

    target_encoder: LabelEncoder | None = None
    if pd.api.types.is_numeric_dtype(raw_y) and set(raw_y.dropna().unique()).issubset({0, 1}):
        y = raw_y.astype(int)
    else:
        target_encoder = LabelEncoder()
        y = pd.Series(
            target_encoder.fit_transform(raw_y.astype(str)),
            index=raw_y.index,
            name=target_col,
        )
        mapping = dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))
        print(f"Encoded Target Classes: {mapping}")

    artifacts = PreprocessingArtifacts(
        raw_features=usable_cols,
        encoded_columns=list(X.columns),
        numeric_medians=numeric_medians,
        categorical_top_values=categorical_top_values,
        target_encoder=target_encoder,
    )
    return X, y, artifacts


def preprocess_inference_data(
    df: pd.DataFrame, artifacts: PreprocessingArtifacts
) -> pd.DataFrame:
    """Align an unseen unlabeled CSV to the exact training feature schema."""
    inf_df = pd.DataFrame(index=df.index)
    for col in artifacts.raw_features:
        if col in df.columns:
            inf_df[col] = df[col].replace([np.inf, -np.inf], np.nan)
        elif col in artifacts.numeric_medians:
            inf_df[col] = artifacts.numeric_medians[col]
        else:
            inf_df[col] = "Unknown"

        if col in artifacts.numeric_medians:
            inf_df[col] = pd.to_numeric(inf_df[col], errors="coerce").fillna(
                artifacts.numeric_medians[col]
            )
        else:
            inf_df[col] = inf_df[col].fillna("Unknown").astype(str)
            if col in artifacts.categorical_top_values:
                top_vals = artifacts.categorical_top_values[col]
                inf_df[col] = inf_df[col].where(inf_df[col].isin(top_vals), "Other")

    encoded = pd.get_dummies(inf_df, drop_first=True)
    return encoded.reindex(columns=artifacts.encoded_columns, fill_value=0)


def train_and_evaluate(
    X: pd.DataFrame, y: pd.Series
) -> tuple[RandomForestClassifier, float, float | None]:
    """Train RandomForestClassifier and print evaluation metrics."""
    if len(X) < 5:
        raise ValueError(f"Dataset too small to split ({len(X)} rows). Need at least 5 rows.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Retry with stratification only if a tiny/imbalanced unseen dataset leaves 1 class in y_test.
    if len(np.unique(y_test)) < 2 and pd.Series(y).value_counts().min() >= 2:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probs = model.predict_proba(X_test)
    acc = float(accuracy_score(y_test, predictions))

    auc: float | None = None
    unique_test_classes = np.unique(y_test)
    if probs.shape[1] == 2 and len(unique_test_classes) == 2:
        auc = float(roc_auc_score(y_test, probs[:, 1]))
    elif probs.shape[1] > 2 and len(unique_test_classes) == probs.shape[1]:
        auc = float(roc_auc_score(y_test, probs, multi_class="ovr"))

    print("\n--- FINAL MODEL PERFORMANCE ---")
    print(f"Accuracy Score: {acc:.4f}")
    if auc is not None:
        print(f"AUC-ROC Score: {auc:.4f}")
    else:
        print("AUC-ROC Score: N/A (insufficient class diversity in test split)")

    print("\nClassification Report:\n", classification_report(y_test, predictions, zero_division=0))
    return model, acc, auc


def plot_feature_importance(model: RandomForestClassifier, feature_names: list[str]) -> None:
    """Save and display top 10 feature importances."""
    importance_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": model.feature_importances_})
        .sort_values(by="Importance", ascending=False)
        .head(10)
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(x="Importance", y="Feature", data=importance_df)
    plt.title("Key Drivers of Creditworthiness (Alternative Data)")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.show()
    plt.close()


def run_pipeline(
    data_path: str | None = None,
    target: str | None = None,
    predict_path: str | None = None,
) -> None:
    """Execute end-to-end training, evaluation, plotting, and optional inference."""
    resolved_path = resolve_dataset_path(data_path)
    df = pd.read_csv(resolved_path)
    print("--- DATASET LOADED SUCCESSFULLY ---")
    print(f"File: {resolved_path} | Total Samples: {df.shape[0]} | Total Features: {df.shape[1]}")

    target_col = detect_target_column(df, target)
    if is_benchmark_schema(df, target_col):
        X, y, artifacts = prepare_benchmark_data(df, target_col)
    else:
        X, y, artifacts = prepare_unseen_data(df, target_col)

    model, _, _ = train_and_evaluate(X, y)
    plot_feature_importance(model, list(X.columns))

    if predict_path:
        unseen_path = Path(predict_path)
        if not unseen_path.is_file():
            raise FileNotFoundError(f"Inference dataset not found: '{unseen_path}'")
        unseen_df = pd.read_csv(unseen_path)
        X_unseen = preprocess_inference_data(unseen_df, artifacts)
        preds = model.predict(X_unseen)
        probs = model.predict_proba(X_unseen)

        out_df = unseen_df.copy()
        if artifacts.target_encoder is not None:
            out_df["PREDICTED_CLASS"] = artifacts.target_encoder.inverse_transform(preds)
        else:
            out_df["PREDICTED_CLASS"] = preds

        if probs.shape[1] == 2:
            out_df["DEFAULT_PROBABILITY"] = np.round(probs[:, 1], 4)

        out_df.to_csv("predictions.csv", index=False)
        print(f"\nSaved {len(out_df)} predictions to 'predictions.csv'.")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments safely (ignores Jupyter/Colab kernel flags)."""
    parser = argparse.ArgumentParser(description="Alternative-Data Credit Scoring Prototype")
    parser.add_argument("--data", type=str, default=None, help="Path to labeled training CSV")
    parser.add_argument("--target", type=str, default=None, help="Target column name")
    parser.add_argument("--predict", type=str, default=None, help="Optional unlabeled CSV to score")
    args, _ = parser.parse_known_args()
    return args


if __name__ == "__main__":
    cli_args = parse_args()
    run_pipeline(
        data_path=cli_args.data,
        target=cli_args.target,
        predict_path=cli_args.predict,
        )
