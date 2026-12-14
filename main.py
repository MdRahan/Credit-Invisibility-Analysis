"""Alternative-data credit scoring benchmark: Random Forest vs. SMOTE + XGBoost."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re

from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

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


@dataclass
class ModelResult:
    """Stores evaluation metrics and test-set probabilities for one model."""

    name: str
    model: RandomForestClassifier | XGBClassifier
    accuracy: float
    roc_auc: float | None
    pr_auc: float | None
    minority_precision: float | None
    minority_recall: float | None
    minority_f1: float | None
    probs: np.ndarray
    preds: np.ndarray


def sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Replace characters disallowed by XGBoost ([, ], <) and ensure unique names."""
    cleaned: list[str] = []
    seen: dict[str, int] = {}
    for col in df.columns:
        safe = re.sub(r"[\[\]<>]", "_", str(col))
        if safe in seen:
            seen[safe] += 1
            safe = f"{safe}_{seen[safe]}"
        else:
            seen[safe] = 0
        cleaned.append(safe)
    out = df.copy()
    out.columns = cleaned
    return out


def resolve_dataset_path(cli_path: str | None) -> Path:
    """Resolve input CSV path from CLI arguments or current directory."""
    if cli_path:
        path = Path(cli_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: '{path}'")
        return path

    for default_name in ("application_train.csv", "sample_data.csv"):
        candidate = Path(default_name)
        if candidate.is_file():
            return candidate

    ignored = {"predictions.csv", "model_comparison.csv"}
    csv_files = [p for p in sorted(Path(".").glob("*.csv")) if p.name.lower() not in ignored]
    if csv_files:
        return csv_files[0]

    raise FileNotFoundError(
        "No CSV dataset found. Upload 'application_train.csv', 'sample_data.csv', "
        "or pass a file path via '--data your_file.csv'."
    )


def detect_target_column(df: pd.DataFrame, requested_target: str | None) -> str:
    """Identify the target column explicitly or via common naming conventions."""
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


def is_benchmark_schema(df: pd.DataFrame, target_col: str, feature_set: str) -> bool:
    """Use exact Paper 2 feature subset unless 'full' mode or unseen schema is requested."""
    if feature_set == "full" or target_col != "TARGET":
        return False
    matched = sum(1 for col in BENCHMARK_FEATURES if col in df.columns)
    return matched >= 2


def prepare_benchmark_data(
    df: pd.DataFrame, target_col: str
) -> tuple[pd.DataFrame, pd.Series, PreprocessingArtifacts]:
    """Run exact Paper 2 preprocessing to guarantee baseline reproducibility."""
    existing_features = [feat for feat in BENCHMARK_FEATURES if feat in df.columns]
    print(f"Mode: Benchmark Schema | Features ({len(existing_features)}): {existing_features}")

    work_df = df[existing_features + [target_col]].dropna(subset=[target_col]).copy()
    medians = work_df.median(numeric_only=True).fillna(0.0).to_dict()
    work_df = work_df.fillna(medians)
    work_df = work_df.fillna("Unknown")

    target_encoder: LabelEncoder | None = None
    if not pd.api.types.is_numeric_dtype(work_df[target_col]):
        target_encoder = LabelEncoder()
        y = pd.Series(
            target_encoder.fit_transform(work_df[target_col].astype(str)),
            index=work_df.index,
            name=target_col,
        )
        X = pd.get_dummies(work_df[existing_features], drop_first=True)
    else:
        df_final = pd.get_dummies(work_df, drop_first=True)
        X = df_final.drop(columns=[target_col])
        y = df_final[target_col]

    X = sanitize_columns(X)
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
    """Clean and encode an arbitrary tabular dataset or full Home Credit schema safely."""
    work_df = df.dropna(subset=[target_col]).copy()
    raw_y = work_df[target_col]
    X_raw = work_df.drop(columns=[target_col])

    usable_cols: list[str] = []
    n_rows = len(X_raw)
    for col in X_raw.columns:
        col_lower = str(col).strip().lower()
        if col_lower in {"id", "index", "sk_id_curr", "unnamed: 0"} or col_lower.endswith("_id"):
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
    print(f"Mode: Full / Unseen Schema | Target: '{target_col}' | Features: {len(usable_cols)}")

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

    X = sanitize_columns(pd.get_dummies(X_raw, drop_first=True))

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

    encoded = sanitize_columns(pd.get_dummies(inf_df, drop_first=True))
    return encoded.reindex(columns=artifacts.encoded_columns, fill_value=0)


def apply_smote_safely(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[pd.DataFrame, pd.Series, bool]:
    """Apply SMOTE strictly to training data with dynamic k_neighbors for small datasets."""
    counts = pd.Series(y_train).value_counts()
    if len(counts) < 2 or counts.min() == counts.max():
        return X_train, y_train, False

    min_count = int(counts.min())
    if min_count < 2:
        print("Warning: Minority class has <2 training samples; skipping SMOTE.")
        return X_train, y_train, False

    k_neighbors = min(5, min_count - 1)
    smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
    X_res, y_res = smote.fit_resample(X_train.astype(np.float32), y_train)
    X_res_df = pd.DataFrame(X_res, columns=X_train.columns)
    return X_res_df, pd.Series(y_res, name=y_train.name), True


def evaluate_model(
    name: str,
    model: RandomForestClassifier | XGBClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> ModelResult:
    """Compute Accuracy, ROC-AUC, PR-AUC, and minority class metrics."""
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)
    acc = float(accuracy_score(y_test, preds))

    unique_test = np.unique(y_test)
    roc_auc: float | None = None
    pr_auc: float | None = None
    min_prec: float | None = None
    min_rec: float | None = None
    min_f1: float | None = None

    if probs.shape[1] == 2 and len(unique_test) == 2:
        roc_auc = float(roc_auc_score(y_test, probs[:, 1]))
        pr_auc = float(average_precision_score(y_test, probs[:, 1]))
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, preds, labels=[1], zero_division=0
        )
        min_prec, min_rec, min_f1 = float(p[0]), float(r[0]), float(f1[0])
    elif probs.shape[1] > 2 and len(unique_test) == probs.shape[1]:
        roc_auc = float(roc_auc_score(y_test, probs, multi_class="ovr"))
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, preds, average="macro", zero_division=0
        )
        min_prec, min_rec, min_f1 = float(p), float(r), float(f1)

    return ModelResult(
        name=name,
        model=model,
        accuracy=acc,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        minority_precision=min_prec,
        minority_recall=min_rec,
        minority_f1=min_f1,
        probs=probs,
        preds=preds,
    )


def build_xgb_model(y_train: pd.Series, use_class_weight: bool) -> XGBClassifier:
    """Configure XGBoost for binary or multiclass datasets."""
    n_classes = int(pd.Series(y_train).nunique())
    if n_classes <= 2:
        scale_pos_weight = 1.0
        if use_class_weight:
            counts = pd.Series(y_train).value_counts()
            neg = float(counts.get(0, 0))
            pos = float(counts.get(1, 0))
            if pos > 0:
                scale_pos_weight = neg / pos
        return XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            eval_metric="auc",
            random_state=42,
            n_jobs=-1,
        )

    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )


def train_and_compare(
    X: pd.DataFrame, y: pd.Series
) -> tuple[list[ModelResult], pd.Series]:
    """Train Baseline RF, RF+SMOTE, Weighted XGBoost, and XGBoost+SMOTE."""
    if len(X) < 5:
        raise ValueError(f"Dataset too small to split ({len(X)} rows). Need at least 5 rows.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    if len(np.unique(y_test)) < 2 and pd.Series(y).value_counts().min() >= 2:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

    print(
        f"\nTrain samples: {len(X_train)} | Test samples: {len(X_test)} | "
        f"Train class balance: {pd.Series(y_train).value_counts().to_dict()}"
    )

    results: list[ModelResult] = []

    # 1. Exact Paper 2 Baseline Random Forest
    print("Training [1/4] Random Forest (Paper 2 Baseline)...")
    rf_base = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_base.fit(X_train, y_train)
    results.append(evaluate_model("RF (Baseline)", rf_base, X_test, y_test))

    # Float32 matrices for SMOTE and XGBoost speed/compatibility
    X_train_f = X_train.astype(np.float32)
    X_test_f = X_test.astype(np.float32)

    # Resample training split only (prevents data leakage)
    X_train_smote, y_train_smote, smote_applied = apply_smote_safely(X_train_f, y_train)
    if smote_applied:
        print(
            f"SMOTE applied to training set -> Resampled balance: "
            f"{pd.Series(y_train_smote).value_counts().to_dict()}"
        )

    # 2. Random Forest + SMOTE
    if smote_applied:
        print("Training [2/4] Random Forest + SMOTE...")
        rf_smote = RandomForestClassifier(
            n_estimators=100, max_depth=16, random_state=42, n_jobs=-1
        )
        rf_smote.fit(X_train_smote, y_train_smote)
        results.append(evaluate_model("RF + SMOTE", rf_smote, X_test_f, y_test))

    # 3. Class-Weighted XGBoost
    print("Training [3/4] XGBoost (Cost-Sensitive)...")
    xgb_weighted = build_xgb_model(y_train, use_class_weight=True)
    xgb_weighted.fit(X_train_f, y_train)
    results.append(evaluate_model("XGBoost (Weighted)", xgb_weighted, X_test_f, y_test))

    # 4. XGBoost + SMOTE
    if smote_applied:
        print("Training [4/4] XGBoost + SMOTE...")
        xgb_smote = build_xgb_model(y_train_smote, use_class_weight=False)
        xgb_smote.fit(X_train_smote, y_train_smote)
        results.append(evaluate_model("XGBoost + SMOTE", xgb_smote, X_test_f, y_test))

    # Print comparison summary
    summary_rows = [
        {
            "Model": r.name,
            "Accuracy": round(r.accuracy, 4),
            "ROC_AUC": round(r.roc_auc, 4) if r.roc_auc is not None else np.nan,
            "PR_AUC": round(r.pr_auc, 4) if r.pr_auc is not None else np.nan,
            "Default_Precision": round(r.minority_precision, 4)
            if r.minority_precision is not None
            else np.nan,
            "Default_Recall": round(r.minority_recall, 4)
            if r.minority_recall is not None
            else np.nan,
            "Default_F1": round(r.minority_f1, 4) if r.minority_f1 is not None else np.nan,
        }
        for r in results
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv("model_comparison.csv", index=False)

    print("\n=== MODEL COMPARISON SUMMARY ===")
    print(summary_df.to_string(index=False))

    best = max(results, key=lambda r: (r.roc_auc if r.roc_auc is not None else r.accuracy))
    print(f"\n=== CLASSIFICATION REPORT: {best.name} ===")
    print(classification_report(y_test, best.preds, zero_division=0))

    return results, y_test


def plot_curves_and_importance(
    results: list[ModelResult], y_test: pd.Series, feature_names: list[str]
) -> ModelResult:
    """Save ROC/PR comparison plot (binary) and top-10 feature importance plot."""
    best = max(results, key=lambda r: (r.roc_auc if r.roc_auc is not None else r.accuracy))

    if results[0].probs.shape[1] == 2 and len(np.unique(y_test)) == 2:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for r in results:
            fpr, tpr, _ = roc_curve(y_test, r.probs[:, 1])
            roc_label = f"{r.name} (AUC={r.roc_auc:.4f})" if r.roc_auc is not None else r.name
            axes[0].plot(fpr, tpr, lw=2, label=roc_label)

            prec, rec, _ = precision_recall_curve(y_test, r.probs[:, 1])
            pr_label = f"{r.name} (AP={r.pr_auc:.4f})" if r.pr_auc is not None else r.name
            axes[1].plot(rec, prec, lw=2, label=pr_label)

        axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
        axes[0].set_title("ROC Curve Comparison")
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate")
        axes[0].legend(loc="lower right", fontsize=8)

        axes[1].set_title("Precision-Recall Curve Comparison")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].legend(loc="upper right", fontsize=8)

        plt.tight_layout()
        plt.savefig("roc_pr_comparison.png", dpi=150)
        plt.show()
        plt.close(fig)

    importance_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": best.model.feature_importances_})
        .sort_values(by="Importance", ascending=False)
        .head(10)
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(x="Importance", y="Feature", data=importance_df)
    plt.title(f"Top 10 Creditworthiness Predictors ({best.name})")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.show()
    plt.close()

    return best


def run_pipeline(
    data_path: str | None = None,
    target: str | None = None,
    predict_path: str | None = None,
    feature_set: str = "benchmark",
) -> None:
    """Execute training, SMOTE/XGBoost benchmarking, plotting, and optional inference."""
    resolved_path = resolve_dataset_path(data_path)
    df = pd.read_csv(resolved_path)
    print("--- DATASET LOADED SUCCESSFULLY ---")
    print(f"File: {resolved_path} | Total Samples: {df.shape[0]} | Total Features: {df.shape[1]}")

    target_col = detect_target_column(df, target)
    if is_benchmark_schema(df, target_col, feature_set):
        X, y, artifacts = prepare_benchmark_data(df, target_col)
    else:
        X, y, artifacts = prepare_unseen_data(df, target_col)

    results, y_test = train_and_compare(X, y)
    best = plot_curves_and_importance(results, y_test, list(X.columns))

    if predict_path:
        unseen_path = Path(predict_path)
        if not unseen_path.is_file():
            raise FileNotFoundError(f"Inference dataset not found: '{unseen_path}'")
        unseen_df = pd.read_csv(unseen_path)
        X_unseen = preprocess_inference_data(unseen_df, artifacts)
        if isinstance(best.model, XGBClassifier) or "SMOTE" in best.name:
            X_unseen = X_unseen.astype(np.float32)

        preds = best.model.predict(X_unseen)
        probs = best.model.predict_proba(X_unseen)

        out_df = unseen_df.copy()
        if artifacts.target_encoder is not None:
            out_df["PREDICTED_CLASS"] = artifacts.target_encoder.inverse_transform(preds)
        else:
            out_df["PREDICTED_CLASS"] = preds

        if probs.shape[1] == 2:
            out_df["DEFAULT_PROBABILITY"] = np.round(probs[:, 1], 4)

        out_df.to_csv("predictions.csv", index=False)
        print(f"\nSaved {len(out_df)} predictions using {best.name} to 'predictions.csv'.")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments safely (ignores Jupyter/Colab kernel flags)."""
    parser = argparse.ArgumentParser(description="Credit Scoring Benchmark: RF vs. SMOTE + XGBoost")
    parser.add_argument("--data", type=str, default=None, help="Path to labeled training CSV")
    parser.add_argument("--target", type=str, default=None, help="Target column name")
    parser.add_argument("--predict", type=str, default=None, help="Optional unlabeled CSV to score")
    parser.add_argument(
        "--feature-set",
        type=str,
        choices=["benchmark", "full"],
        default="benchmark",
        help="'benchmark' preserves exact Paper 2 9-feature baseline; 'full' uses all valid columns.",
    )
    args, _ = parser.parse_known_args()
    return args


if __name__ == "__main__":
    cli_args = parse_args()
    run_pipeline(
        data_path=cli_args.data,
        target=cli_args.target,
        predict_path=cli_args.predict,
        feature_set=cli_args.feature_set,
    )
