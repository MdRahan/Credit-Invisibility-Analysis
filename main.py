"""Leak-free credit scoring benchmark: RF vs. SMOTENC + XGBoost with validation threshold tuning."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re

from imblearn.over_sampling import SMOTE, SMOTEN, SMOTENC
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder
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
class FittedPreprocessor:
    """Stores preprocessing transformers fitted strictly on the training split."""

    num_cols: list[str]
    cat_cols: list[str]
    numeric_medians: dict[str, float]
    categorical_top_values: dict[str, set[str]]
    ordinal_encoder: OrdinalEncoder | None
    onehot_encoder: OneHotEncoder | None
    encoded_columns: list[str]
    target_encoder: LabelEncoder | None


@dataclass
class ModelResult:
    """Stores test-set evaluation metrics and optimal validation threshold."""

    name: str
    model: RandomForestClassifier | XGBClassifier
    threshold: float | None
    accuracy: float
    roc_auc: float | None
    pr_auc: float | None
    brier: float | None
    minority_precision: float | None
    minority_recall: float | None
    minority_f1: float | None
    probs: np.ndarray
    preds: np.ndarray


def sanitize_column_names(names: list[str]) -> list[str]:
    """Replace characters disallowed by XGBoost ([, ], <) and ensure uniqueness."""
    cleaned: list[str] = []
    seen: dict[str, int] = {}
    for name in names:
        safe = re.sub(r"[\[\]<>]", "_", str(name))
        if safe in seen:
            seen[safe] += 1
            safe = f"{safe}_{seen[safe]}"
        else:
            seen[safe] = 0
        cleaned.append(safe)
    return cleaned


def get_readable_ohe_names(
    cat_cols: list[str],
    ordinal_encoder: OrdinalEncoder,
    onehot_encoder: OneHotEncoder,
) -> list[str]:
    """Map ordinal codes back to original category strings for readable feature names."""
    names: list[str] = []
    for col, ord_cats, ohe_cats in zip(
        cat_cols, ordinal_encoder.categories_, onehot_encoder.categories_
    ):
        for code in ohe_cats:
            idx = int(round(float(code)))
            label = ord_cats[idx] if 0 <= idx < len(ord_cats) else "Unknown"
            names.append(f"{col}_{label}")
    return sanitize_column_names(names)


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
        "or pass '--data your_file.csv'."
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


def select_raw_features(
    df: pd.DataFrame, target_col: str, feature_set: str
) -> tuple[pd.DataFrame, pd.Series, LabelEncoder | None]:
    """Select raw feature columns before splitting (no statistics computed here)."""
    work_df = df.dropna(subset=[target_col]).copy()
    raw_y = work_df[target_col]

    if feature_set == "benchmark" and target_col == "TARGET":
        matched = [feat for feat in BENCHMARK_FEATURES if feat in work_df.columns]
        if len(matched) >= 2:
            print(f"Mode: Leak-Free Benchmark Schema | Raw Features ({len(matched)}): {matched}")
            X_raw = work_df[matched].copy()
        else:
            X_raw = work_df.drop(columns=[target_col]).copy()
            print(f"Mode: Unseen Schema | Target: '{target_col}'")
    else:
        X_raw = work_df.drop(columns=[target_col]).copy()
        print(f"Mode: Full / Unseen Schema | Target: '{target_col}'")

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
        mapping = dict(
            zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_))
        )
        print(f"Encoded Target Classes: {mapping}")

    return X_raw, y, target_encoder


def fit_preprocessor(
    X_train: pd.DataFrame,
    target_encoder: LabelEncoder | None,
    max_categories: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, FittedPreprocessor]:
    """Fit imputers, category caps, ordinal encoder, and one-hot encoder on X_train ONLY."""
    num_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    numeric_medians: dict[str, float] = {}
    categorical_top_values: dict[str, set[str]] = {}
    train_ord = pd.DataFrame(index=X_train.index)

    for col in num_cols:
        med = float(X_train[col].median())
        if np.isnan(med):
            med = 0.0
        numeric_medians[col] = med
        train_ord[col] = X_train[col].fillna(med).astype(np.float32)

    cat_clean_df = pd.DataFrame(index=X_train.index)
    for col in cat_cols:
        col_str = X_train[col].fillna("Unknown").astype(str)
        if col_str.nunique() > max_categories:
            top_vals = set(col_str.value_counts().nlargest(max_categories - 1).index)
            categorical_top_values[col] = top_vals
            col_str = col_str.where(col_str.isin(top_vals), "Other")
        cat_clean_df[col] = col_str

    ordinal_encoder: OrdinalEncoder | None = None
    onehot_encoder: OneHotEncoder | None = None
    encoded_parts: list[pd.DataFrame] = []
    if num_cols:
        encoded_parts.append(train_ord[num_cols])

    if cat_cols:
        ordinal_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
        ord_vals = ordinal_encoder.fit_transform(cat_clean_df[cat_cols])
        for i, col in enumerate(cat_cols):
            train_ord[col] = ord_vals[:, i]

        onehot_encoder = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32
        )
        ohe_vals = onehot_encoder.fit_transform(train_ord[cat_cols])
        ohe_names = get_readable_ohe_names(cat_cols, ordinal_encoder, onehot_encoder)
        encoded_parts.append(pd.DataFrame(ohe_vals, columns=ohe_names, index=X_train.index))

    train_enc = pd.concat(encoded_parts, axis=1)
    train_enc.columns = sanitize_column_names(list(train_enc.columns))

    prep = FittedPreprocessor(
        num_cols=num_cols,
        cat_cols=cat_cols,
        numeric_medians=numeric_medians,
        categorical_top_values=categorical_top_values,
        ordinal_encoder=ordinal_encoder,
        onehot_encoder=onehot_encoder,
        encoded_columns=list(train_enc.columns),
        target_encoder=target_encoder,
    )
    return train_ord, train_enc, prep


def transform_with_preprocessor(
    X_split: pd.DataFrame, prep: FittedPreprocessor
) -> pd.DataFrame:
    """Transform validation, test, or unseen inference data using X_train-fitted state."""
    parts: list[pd.DataFrame] = []

    if prep.num_cols:
        num_df = pd.DataFrame(index=X_split.index)
        for col in prep.num_cols:
            if col in X_split.columns:
                series = pd.to_numeric(
                    X_split[col].replace([np.inf, -np.inf], np.nan), errors="coerce"
                )
                num_df[col] = series.fillna(prep.numeric_medians[col]).astype(np.float32)
            else:
                num_df[col] = np.float32(prep.numeric_medians[col])
        parts.append(num_df)

    if prep.cat_cols and prep.ordinal_encoder is not None and prep.onehot_encoder is not None:
        cat_df = pd.DataFrame(index=X_split.index)
        for col in prep.cat_cols:
            if col in X_split.columns:
                col_str = X_split[col].fillna("Unknown").astype(str)
            else:
                col_str = pd.Series("Unknown", index=X_split.index)
            if col in prep.categorical_top_values:
                top_vals = prep.categorical_top_values[col]
                col_str = col_str.where(col_str.isin(top_vals), "Other")
            cat_df[col] = col_str

        ord_vals = prep.ordinal_encoder.transform(cat_df[prep.cat_cols])
        ord_df = pd.DataFrame(ord_vals, columns=prep.cat_cols, index=X_split.index)
        ohe_vals = prep.onehot_encoder.transform(ord_df)
        ohe_names = get_readable_ohe_names(
            prep.cat_cols, prep.ordinal_encoder, prep.onehot_encoder
        )
        parts.append(pd.DataFrame(ohe_vals, columns=ohe_names, index=X_split.index))

    out_df = pd.concat(parts, axis=1)
    out_df.columns = prep.encoded_columns
    return out_df


def encode_ordinal_to_onehot(
    X_ord: pd.DataFrame, prep: FittedPreprocessor
) -> pd.DataFrame:
    """One-hot encode SMOTENC-resampled ordinal data using X_train-fitted encoder."""
    parts: list[pd.DataFrame] = []
    if prep.num_cols:
        parts.append(X_ord[prep.num_cols].astype(np.float32))
    if prep.cat_cols and prep.ordinal_encoder is not None and prep.onehot_encoder is not None:
        ohe_vals = prep.onehot_encoder.transform(X_ord[prep.cat_cols])
        ohe_names = get_readable_ohe_names(
            prep.cat_cols, prep.ordinal_encoder, prep.onehot_encoder
        )
        parts.append(pd.DataFrame(ohe_vals, columns=ohe_names, index=X_ord.index))
    out_df = pd.concat(parts, axis=1)
    out_df.columns = prep.encoded_columns
    return out_df


def apply_smotenc_safely(
    X_train_ord: pd.DataFrame, y_train: pd.Series, prep: FittedPreprocessor
) -> tuple[pd.DataFrame, pd.Series, str | None]:
    """Apply SMOTENC (or SMOTE/SMOTEN fallback) strictly on training data."""
    counts = pd.Series(y_train).value_counts()
    if len(counts) < 2 or counts.min() == counts.max():
        return pd.DataFrame(), y_train, None

    min_count = int(counts.min())
    if min_count < 2:
        print("Warning: Minority class has <2 training samples; skipping resampling.")
        return pd.DataFrame(), y_train, None

    k_neighbors = min(5, min_count - 1)
    if prep.cat_cols and prep.num_cols:
        cat_indices = [X_train_ord.columns.get_loc(c) for c in prep.cat_cols]
        sampler = SMOTENC(
            categorical_features=cat_indices, random_state=42, k_neighbors=k_neighbors
        )
        method_name = "SMOTENC"
    elif prep.cat_cols:
        sampler = SMOTEN(random_state=42, k_neighbors=k_neighbors)
        method_name = "SMOTEN"
    else:
        sampler = SMOTE(random_state=42, k_neighbors=k_neighbors)
        method_name = "SMOTE"

    X_res_ord, y_res = sampler.fit_resample(X_train_ord, y_train)
    X_res_ord_df = pd.DataFrame(X_res_ord, columns=X_train_ord.columns)
    X_res_enc = encode_ordinal_to_onehot(X_res_ord_df, prep)
    return X_res_enc, pd.Series(y_res, name=y_train.name), method_name


def tune_threshold_on_validation(y_val: pd.Series, val_probs: np.ndarray) -> float:
    """Find probability threshold maximizing F1 on the validation split (never test)."""
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)
    best_idx = int(np.argmax(f1_scores))
    return float(np.clip(thresholds[best_idx], 0.01, 0.99))


def evaluate_on_test(
    name: str,
    model: RandomForestClassifier | XGBClassifier,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> ModelResult:
    """Tune threshold on X_val (binary), then evaluate once on untouched X_test."""
    test_probs = model.predict_proba(X_test)
    unique_test = np.unique(y_test)

    threshold: float | None = None
    roc_auc: float | None = None
    pr_auc: float | None = None
    brier: float | None = None
    min_prec: float | None = None
    min_rec: float | None = None
    min_f1: float | None = None

    if test_probs.shape[1] == 2 and len(unique_test) == 2 and len(np.unique(y_val)) == 2:
        val_probs = model.predict_proba(X_val)[:, 1]
        threshold = tune_threshold_on_validation(y_val, val_probs)
        preds = (test_probs[:, 1] >= threshold).astype(int)

        roc_auc = float(roc_auc_score(y_test, test_probs[:, 1]))
        pr_auc = float(average_precision_score(y_test, test_probs[:, 1]))
        brier = float(brier_score_loss(y_test, test_probs[:, 1]))
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, preds, labels=[1], zero_division=0
        )
        min_prec, min_rec, min_f1 = float(p[0]), float(r[0]), float(f1[0])
    else:
        preds = model.predict(X_test)
        if test_probs.shape[1] > 2 and len(unique_test) == test_probs.shape[1]:
            roc_auc = float(roc_auc_score(y_test, test_probs, multi_class="ovr"))
            p, r, f1, _ = precision_recall_fscore_support(
                y_test, preds, average="macro", zero_division=0
            )
            min_prec, min_rec, min_f1 = float(p), float(r), float(f1)

    acc = float(accuracy_score(y_test, preds))
    return ModelResult(
        name=name,
        model=model,
        threshold=threshold,
        accuracy=acc,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        brier=brier,
        minority_precision=min_prec,
        minority_recall=min_rec,
        minority_f1=min_f1,
        probs=test_probs,
        preds=preds,
    )


def build_xgb_model(y_train: pd.Series, use_class_weight: bool) -> XGBClassifier:
    """Configure XGBoost for binary or multiclass classification."""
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
    X_raw: pd.DataFrame, y: pd.Series, target_encoder: LabelEncoder | None
) -> tuple[list[ModelResult], pd.Series, FittedPreprocessor]:
    """Run stratified 60/20/20 split, leak-free preprocessing, SMOTENC, and controlled models."""
    if len(X_raw) < 10:
        raise ValueError(f"Dataset too small for train/val/test split ({len(X_raw)} rows).")

    can_stratify = pd.Series(y).value_counts().min() >= 3
    X_trainval, X_test_raw, y_trainval, y_test = train_test_split(
        X_raw,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if can_stratify else None,
    )
    can_stratify_val = pd.Series(y_trainval).value_counts().min() >= 2
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=0.25,
        random_state=42,
        stratify=y_trainval if can_stratify_val else None,
    )

    print(
        f"\nStratified Split -> Train: {len(X_train_raw)} | Val: {len(X_val_raw)} | "
        f"Test: {len(X_test_raw)}"
    )
    print(f"Train class balance: {pd.Series(y_train).value_counts().to_dict()}")

    X_train_ord, X_train_enc, prep = fit_preprocessor(X_train_raw, target_encoder)
    X_val_enc = transform_with_preprocessor(X_val_raw, prep)
    X_test_enc = transform_with_preprocessor(X_test_raw, prep)

    rf_params = {
        "n_estimators": 100,
        "max_depth": 16,
        "min_samples_leaf": 5,
        "random_state": 42,
        "n_jobs": -1,
    }

    results: list[ModelResult] = []

    print("Training [1/4] Random Forest (Controlled Baseline)...")
    rf_base = RandomForestClassifier(**rf_params)
    rf_base.fit(X_train_enc, y_train)
    results.append(
        evaluate_on_test("RF (Baseline)", rf_base, X_val_enc, y_val, X_test_enc, y_test)
    )

    X_train_smote_enc, y_train_smote, sampler_name = apply_smotenc_safely(
        X_train_ord, y_train, prep
    )
    if sampler_name is not None:
        print(
            f"{sampler_name} applied to training set -> Resampled balance: "
            f"{pd.Series(y_train_smote).value_counts().to_dict()}"
        )
        print(f"Training [2/4] Random Forest + {sampler_name}...")
        rf_smote = RandomForestClassifier(**rf_params)
        rf_smote.fit(X_train_smote_enc, y_train_smote)
        results.append(
            evaluate_on_test(
                f"RF + {sampler_name}", rf_smote, X_val_enc, y_val, X_test_enc, y_test
            )
        )

    print("Training [3/4] XGBoost (Cost-Sensitive)...")
    xgb_weighted = build_xgb_model(y_train, use_class_weight=True)
    xgb_weighted.fit(X_train_enc, y_train)
    results.append(
        evaluate_on_test(
            "XGBoost (Weighted)", xgb_weighted, X_val_enc, y_val, X_test_enc, y_test
        )
    )

    if sampler_name is not None:
        print(f"Training [4/4] XGBoost + {sampler_name}...")
        xgb_smote = build_xgb_model(y_train_smote, use_class_weight=False)
        xgb_smote.fit(X_train_smote_enc, y_train_smote)
        results.append(
            evaluate_on_test(
                f"XGBoost + {sampler_name}",
                xgb_smote,
                X_val_enc,
                y_val,
                X_test_enc,
                y_test,
            )
        )

    summary_rows = [
        {
            "Model": r.name,
            "Val_Threshold": round(r.threshold, 3) if r.threshold is not None else np.nan,
            "Accuracy": round(r.accuracy, 4),
            "ROC_AUC": round(r.roc_auc, 4) if r.roc_auc is not None else np.nan,
            "PR_AUC": round(r.pr_auc, 4) if r.pr_auc is not None else np.nan,
            "Brier": round(r.brier, 4) if r.brier is not None else np.nan,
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
    print("\nSaved metrics: 'model_comparison.csv'")
    print("\n=== LEAK-FREE MODEL COMPARISON SUMMARY (TEST SPLIT) ===")
    print(summary_df.to_string(index=False))

    best = max(results, key=lambda r: (r.roc_auc if r.roc_auc is not None else r.accuracy))
    print(f"\n=== CLASSIFICATION REPORT: {best.name} ===")
    print(classification_report(y_test, best.preds, zero_division=0))

    return results, y_test, prep


def plot_curves_and_importance(
    results: list[ModelResult], y_test: pd.Series, feature_names: list[str]
) -> ModelResult:
    """Save ROC/PR comparison plot (binary) and top-10 feature importance plot."""
    best = max(results, key=lambda r: (r.roc_auc if r.roc_auc is not None else r.accuracy))
    is_interactive = plt.get_backend().lower() != "agg"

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
        axes[0].set_title("ROC Curve Comparison (Leak-Free Pipeline)")
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate")
        axes[0].legend(loc="lower right", fontsize=8)

        axes[1].set_title("Precision-Recall Curve Comparison")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].legend(loc="upper right", fontsize=8)

        plt.tight_layout()
        plt.savefig("roc_pr_comparison.png", dpi=150)
        print("Saved plot: 'roc_pr_comparison.png'")
        if is_interactive:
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
    print("Saved plot: 'feature_importance.png'")
    if is_interactive:
        plt.show()
    plt.close()

    return best


def run_pipeline(
    data_path: str | None = None,
    target: str | None = None,
    predict_path: str | None = None,
    feature_set: str = "benchmark",
) -> None:
    """Execute leak-free training, SMOTENC/XGBoost benchmarking, plotting, and inference."""
    resolved_path = resolve_dataset_path(data_path)
    df = pd.read_csv(resolved_path)
    print("--- DATASET LOADED SUCCESSFULLY ---")
    print(f"File: {resolved_path} | Total Samples: {df.shape[0]} | Total Features: {df.shape[1]}")

    target_col = detect_target_column(df, target)
    X_raw, y, target_encoder = select_raw_features(df, target_col, feature_set)
    results, y_test, prep = train_and_compare(X_raw, y, target_encoder)
    best = plot_curves_and_importance(results, y_test, prep.encoded_columns)

    if predict_path:
        unseen_path = Path(predict_path)
        if not unseen_path.is_file():
            raise FileNotFoundError(f"Inference dataset not found: '{unseen_path}'")
        unseen_df = pd.read_csv(unseen_path)
        X_unseen = transform_with_preprocessor(unseen_df, prep)
        probs = best.model.predict_proba(X_unseen)

        if best.threshold is not None and probs.shape[1] == 2:
            preds = (probs[:, 1] >= best.threshold).astype(int)
        else:
            preds = best.model.predict(X_unseen)

        out_df = unseen_df.copy()
        if prep.target_encoder is not None:
            out_df["PREDICTED_CLASS"] = prep.target_encoder.inverse_transform(preds)
        else:
            out_df["PREDICTED_CLASS"] = preds

        if probs.shape[1] == 2:
            out_df["DEFAULT_PROBABILITY"] = np.round(probs[:, 1], 4)

        out_df.to_csv("predictions.csv", index=False)
        print(f"\nSaved {len(out_df)} predictions using {best.name} to 'predictions.csv'.")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments safely (ignores Jupyter/Colab kernel flags)."""
    parser = argparse.ArgumentParser(description="Leak-Free Credit Scoring Benchmark (v4)")
    parser.add_argument("--data", type=str, default=None, help="Path to labeled training CSV")
    parser.add_argument("--target", type=str, default=None, help="Target column name")
    parser.add_argument("--predict", type=str, default=None, help="Optional unlabeled CSV to score")
    parser.add_argument(
        "--feature-set",
        type=str,
        choices=["benchmark", "full"],
        default="benchmark",
        help="'benchmark' uses the 9 non-bureau proxy features; 'full' uses all valid columns.",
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
